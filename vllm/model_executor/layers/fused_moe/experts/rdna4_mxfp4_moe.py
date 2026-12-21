# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native RDNA4 (gfx12) MXFP4 fused-MoE experts backend.

A modular `FusedMoEExperts` that drives the `moe_mxfp4_gemm_rdna4` HIP kernels
(E2M1 weights + E8M0 group-32 scale, no zero point) with FP8 activations:
weights are decoded on the fly to E5M2 with the group scale folded into the
exponent, activations are quantized per token to E4M3, and the matrix engine
runs the fp8_bf8 WMMA / SWMMAC forms. Standard activation format: `apply`
receives the full hidden states + topk ids/weights and does its own expert
routing (moe_align_block_size), the two GEMMs, the activation, the per-expert
bias and the weighted reduction, so it covers both the compressed-tensors MXFP4
MoE (no bias, SiLU) and GPT-OSS native MXFP4 (per-expert bias + clamped
SwiGLU-OAI).

Weights are stored fragment-major ([E, K/32, N, 4] uint32, see
`repack_experts_rdna4`) with scales [E, K/32, N] uint8; the per-column fold
base ([E, N] uint8) is derived from the scales once per layer.

The checkpoint is weight-only MXFP4 (activation key None); the FP8 activation
quantization is performed inside the experts, so the backend uses the
weight-only MXFP4 weight-loading contract.

Registered as `Mxfp4MoeBackend.RDNA4_MXFP4` in the oracle and gated on gfx12.
"""

import dataclasses

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    apply_moe_activation,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Static,
)
from vllm.triton_utils import tl, tldevice, triton


@triton.jit
def _swiglu_quant(
    gate_up,
    output,
    scales,
    n: tl.constexpr,
    block: tl.constexpr,
    limit: tl.constexpr,
    alpha: tl.constexpr,
    beta: tl.constexpr,
):
    row = tl.program_id(0)
    j = tl.arange(0, block)
    gate = tl.load(gate_up + row * 2 * n + j, j < n, 0).to(tl.float32)
    up = tl.load(gate_up + row * 2 * n + n + j, j < n, 0).to(tl.float32)
    gate = tl.minimum(gate, limit).to(gate_up.dtype.element_ty).to(tl.float32)
    up = tl.minimum(tl.maximum(up, -limit), limit)
    act = tl.div_rn(gate, 1.0 + tldevice.exp(-gate * alpha))
    act = act.to(gate_up.dtype.element_ty).to(tl.float32)
    value = (act * (up + beta)).to(gate_up.dtype.element_ty).to(tl.float32)
    absmax = tl.max(tl.where(j < n, tl.abs(value), 0.0), axis=0)
    scale = tl.maximum(tl.div_rn(absmax, 448.0), 1.0 / (448.0 * 512.0))
    quantized = tl.minimum(tl.maximum(tl.div_rn(value, scale), -448.0), 448.0)
    tl.store(output + row * n + j, quantized, j < n)
    tl.store(scales + row, scale)


@triton.jit
def _weighted_reduce(
    output,
    values,
    weights,
    hidden: tl.constexpr,
    topk: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    column = tl.program_id(1) * block + tl.arange(0, block)
    acc = tl.full((block,), 0, tl.float32)
    for slot in tl.static_range(topk):
        offset = row * topk + slot
        value = tl.load(values + offset * hidden + column, column < hidden, 0)
        weight = tl.load(weights + offset).to(values.dtype.element_ty)
        scaled = (value.to(tl.float32) * weight.to(tl.float32)).to(
            values.dtype.element_ty
        )
        acc += scaled.to(tl.float32)
    tl.store(output + row * hidden + column, acc, column < hidden)


def _rocm_ops():
    return torch.ops._rocm_C


def repack_experts_rdna4(
    packed: torch.Tensor, scale: torch.Tensor, deinterleave: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """[E, N, K/2] u8 + [E, N, K/32] u8 -> [E, K/32, N, 4] u32 + [E, K/32, N] u8.

    Four consecutive packed bytes along K (low nibble = even k) form one
    uint32 of 8 E2M1 codes; the kernel wants them fragment-major so one lane's
    32-K fragment is a single 16-byte load. Per-expert so a multi-GB repack
    fits next to the loaded weights. `deinterleave` splits GPT-OSS's gate/up
    rows ([g0,u0,...] -> [g...,u...]).
    """
    E, N, kh = packed.shape
    dev = packed.device
    k8 = kh // 4
    b_q = torch.empty(E, k8 // 4, N, 4, dtype=torch.uint32, device=dev)
    b_scale = torch.empty(E, scale.shape[2], N, dtype=torch.uint8, device=dev)
    for e in range(E):
        pe = packed[e]
        se = scale[e]
        if deinterleave:
            pe = torch.cat([pe[::2], pe[1::2]], dim=0)
            se = torch.cat([se[::2], se[1::2]], dim=0)
        kn = pe.contiguous().view(torch.uint32).view(N, k8).t().contiguous()
        b_q[e] = kn.view(k8 // 4, 4, N).permute(0, 2, 1)
        b_scale[e] = se.t()
    return b_q, b_scale


def _fold_base(scales: torch.Tensor) -> torch.Tensor:
    if scales.ndim != 3 or scales.dtype != torch.uint8:
        raise RuntimeError("expected uint8 MXFP4 scales with shape [E, K/32, N]")

    scales = scales.to(torch.int32)
    base = (scales.amax(1) - 13).clamp_min(1)
    # All group exponents must fit within 13 steps of the column's E5M2 base.
    if not (scales.amin(1) - base >= -13).all().item():
        raise RuntimeError(
            "An E8M0 column span exceeds the E5M2 fold range (26 steps). "
            "This checkpoint is unsupported by the RDNA4 MXFP4 MoE kernels."
        )
    return base.to(torch.uint8).contiguous()


def _first_set(*values: float | None) -> float:
    return next(v for v in values if v is not None)


class RDNA4Mxfp4Experts(mk.FusedMoEExpertsModular):
    """MXFP4 (W4A8) MoE experts on the native RDNA4 HIP kernels (gfx12 only)."""

    kept_constants = ("w1_base", "w2_base")

    @staticmethod
    def prepare_mxfp4_weights(
        layer: torch.nn.Module,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        w13_bias: torch.Tensor | None,
        w2_bias: torch.Tensor | None,
        activation_key: QuantKey | None,
    ) -> mk.Mxfp4MoEWeights:
        deinterleave = layer.moe_config.activation == MoEActivation.SWIGLUOAI
        w13, w13_scale = repack_experts_rdna4(w13, w13_scale, deinterleave)
        w2, w2_scale = repack_experts_rdna4(w2, w2_scale, deinterleave=False)
        if deinterleave and w13_bias is not None:
            w13_bias = torch.cat([w13_bias[:, ::2], w13_bias[:, 1::2]], dim=1)
        return w13, w2, w13_scale, w2_scale, w13_bias, w2_bias

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int | None = None,
        num_dispatchers: int | None = None,
    ):
        super().__init__(moe_config, quant_config, max_num_tokens, num_dispatchers)
        # The repack de-interleaves GPT-OSS's gate/up rows, so SWIGLUOAI runs as
        # the packed SWIGLUOAI_UNINTERLEAVE. Not every quant path forwards the
        # SwiGLU constants (gpt_oss.py does not), so fall back to the values
        # swigluoai_and_mul hardcodes.
        self.swigluoai_config = dataclasses.replace(
            self.activation_config,
            clamp_limit=_first_set(
                quant_config.gemm1_clamp_limit, moe_config.swiglu_limit, 7.0
            ),
            alpha=_first_set(quant_config.gemm1_alpha, moe_config.swiglu_alpha, 1.702),
            beta=_first_set(quant_config.gemm1_beta, moe_config.swiglu_beta, 1.0),
        )
        from vllm.platforms.rocm import on_gfx1201

        self._use_skinny_decode = on_gfx1201()
        # Fold validation synchronizes with the device, so do it before capture.
        assert quant_config.w1_scale is not None and quant_config.w2_scale is not None
        self.w1_base = _fold_base(quant_config.w1_scale)
        self.w2_base = _fold_base(quant_config.w2_scale)

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        from vllm.platforms import current_platform

        if not current_platform.is_rocm():
            return False
        from vllm.platforms.rocm import on_rdna4

        return on_rdna4() and hasattr(_rocm_ops(), "moe_mxfp4_gemm_rdna4")

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False  # gated MLP only (gate_up -> act -> down)

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        # Weight-only MXFP4 checkpoints; the per-token FP8 activation
        # quantization is done inside `apply`.
        return (weight_key, activation_key) == (kMxfp4Static, None)

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation in (MoEActivation.SILU, MoEActivation.SWIGLUOAI)

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return not moe_parallel_config.use_ep

    @staticmethod
    def _supports_expert_bias() -> bool:
        return True

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        # The router weights are applied and the top-k rows reduced here, so
        # the prepare/finalize step must not reduce again.
        return TopKWeightAndReduceNoOP()

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        # Fragment-major weights: w1 is [E, K/32, 2N, 4], w2 is [E, N/32, K, 4].
        assert w1.dim() == 4 and w2.dim() == 4
        assert a1.dim() == 2
        assert topk_ids.size(0) == a1.size(0), f"{topk_ids.size(0)} != {a1.size(0)}"
        return w1.size(0), a1.size(0), w1.size(2) // 2, a1.size(-1), topk_ids.size(1)

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        # The modular kernel provisions `output` out of workspace13, so every
        # buffer a GEMM reads while another writes `output` has to come out of
        # workspace2: the activation output stays live across the down GEMM.
        # The gate/up GEMM output is dead once the activation has run, so the
        # down GEMM reuses that region.
        scratch = M * topk * (N + max(2 * N, K))
        return ((M, K), (scratch,), (M, K))

    @staticmethod
    def _quant_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q, s = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
        return q.view(torch.uint8), s.reshape(-1).to(torch.float32)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        qc = self.quant_config
        rocm = _rocm_ops()
        E, M, N, K, top_k = self.moe_problem_size(hidden_states, w1, w2, topk_ids)
        n_gate_up = 2 * N
        total = M * top_k
        dtype = hidden_states.dtype
        device = hidden_states.device

        gne = global_num_experts if global_num_experts > 0 else E
        cfg = self.swigluoai_config
        decode = (
            self._use_skinny_decode
            and 1 <= M <= 8
            and E == gne == 32
            and top_k == 4
            and N == K == 2880
            and dtype == torch.bfloat16
            and expert_map is None
            and activation == MoEActivation.SWIGLUOAI
            and (cfg.clamp_limit, cfg.alpha, cfg.beta) == (7.0, 1.702, 1.0)
        )
        block_size_m = (
            8 if decode else int(rocm.mxfp4_moe_block_size_rdna4(M, top_k, gne))
        )
        direct = decode and M == 1
        if direct:
            sti = torch.empty(0, device=device, dtype=torch.int32)
            ntp = sti
            eid = topk_ids.reshape(-1).to(dtype=torch.int32).contiguous()
        else:
            sti, eid, ntp = moe_align_block_size(
                topk_ids, block_size_m, gne, expert_map
            )

        scratch = workspace2.view(-1)
        act_out = scratch[: total * N].view(total, N)
        gemm_out = scratch[total * N :]
        w1_out = gemm_out[: total * n_gate_up].view(total, n_gate_up)

        topk_w_f32 = topk_weights.reshape(-1).to(torch.float32).contiguous()
        empty_tw = torch.empty(0, device=device, dtype=torch.float32)
        w1_bias = qc.w1_bias
        w2_bias = qc.w2_bias
        fused_w1_bias = None if w1_bias is None else w1_bias.to(dtype).contiguous()
        fused_w2_bias = None if w2_bias is None else w2_bias.to(dtype).contiguous()

        # Modular prepare already scales the activations when requested.
        a_fp8, a_sc = self._quant_rows(hidden_states)
        rocm.moe_mxfp4_gemm_rdna4(
            a_fp8,
            a_sc,
            w1_out,
            w1,
            qc.w1_scale,
            empty_tw,
            sti,
            eid,
            ntp,
            top_k,
            block_size_m,
            False,
            fused_w1_bias,
            self.w1_base,
            direct,
        )

        if decode:
            a2_fp8 = torch.empty((total, N), device=device, dtype=torch.float8_e4m3fn)
            a2_sc = torch.empty(total, device=device, dtype=torch.float32)
            _swiglu_quant[(total,)](
                w1_out,
                a2_fp8,
                a2_sc,
                N,
                triton.next_power_of_2(N),
                cfg.clamp_limit,
                cfg.alpha,
                cfg.beta,
                num_warps=8,
            )
            a2_fp8 = a2_fp8.view(torch.uint8)
        else:
            if activation == MoEActivation.SWIGLUOAI:
                apply_moe_activation(
                    MoEActivation.SWIGLUOAI_UNINTERLEAVE,
                    act_out,
                    w1_out,
                    activation_config=self.swigluoai_config,
                )
            else:
                self.activation(activation, act_out, w1_out)
            a2_fp8, a2_sc = self._quant_rows(act_out)

        if direct and not apply_router_weight_on_input and fused_w2_bias is not None:
            rocm.moe_mxfp4_gemm_rdna4(
                a2_fp8,
                a2_sc,
                output,
                w2,
                qc.w2_scale,
                topk_w_f32,
                sti,
                eid,
                ntp,
                1,
                block_size_m,
                True,
                fused_w2_bias,
                self.w2_base,
                True,
                True,
            )
            return
        w2_out = gemm_out[: total * K].view(total, K)
        kernel_weights = not apply_router_weight_on_input and fused_w2_bias is None
        rocm.moe_mxfp4_gemm_rdna4(
            a2_fp8,
            a2_sc,
            w2_out,
            w2,
            qc.w2_scale,
            topk_w_f32 if kernel_weights else empty_tw,
            sti,
            eid,
            ntp,
            1,
            block_size_m,
            kernel_weights,
            fused_w2_bias,
            self.w2_base,
            direct,
        )
        if decode and not apply_router_weight_on_input and not kernel_weights:
            _weighted_reduce[(M, triton.cdiv(K, 256))](
                output,
                w2_out,
                topk_w_f32,
                K,
                top_k,
                256,
                num_warps=4,
            )
        else:
            if not apply_router_weight_on_input and not kernel_weights:
                w2_out.mul_(topk_weights.reshape(-1, 1).to(dtype))
            torch.sum(w2_out.view(M, top_k, K), dim=1, out=output)
