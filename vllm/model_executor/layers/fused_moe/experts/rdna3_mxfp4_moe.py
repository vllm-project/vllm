# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native RDNA3 (gfx1100) MXFP4 fused-MoE experts backend.

A modular `FusedMoEExperts` that drives the `moe_mxfp4_gemm_rdna3` HIP kernel
(E2M1 weights + E8M0 group-32 scale, no zero point). Standard activation format:
`apply` receives the full hidden states + topk ids/weights and does its own
expert routing (moe_align_block_size), the two GEMMs, the activation, the
per-expert bias and the weighted reduction — so it covers both the
compressed-tensors MXFP4 MoE (no bias, SiLU) and GPT-OSS native-mxfp4 (per-expert
bias + clamped SwiGLU-OAI) by reading everything from `quant_config`.

Registered as `Mxfp4MoeBackend.RDNA3_MXFP4` in the oracle and gated on gfx1100.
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

# Average tokens per expert from which the tiled kernels win (gpt-oss-20b
# layer on a 7900 XTX: 32-token tiles from ~64 tokens, 64 from ~384).
_TILED_32_MIN = 8
_TILED_64_MIN = 48


def _select_block_size_m(num_tokens: int, top_k: int, num_experts: int) -> int:
    """Pick the GEMM tile from expected occupancy (avg tokens/expert).

    Batches that give each expert a few dozen rows run on the tiled WMMA
    kernels; smaller ones use a scalar tile sized to occupancy (bsm=1 beats
    bsm=4 at low concurrency).
    """
    if num_experts <= 0 or top_k <= 0:
        return 1
    tokens_per_expert = num_tokens * top_k / num_experts
    if tokens_per_expert >= _TILED_64_MIN:
        return 64
    if tokens_per_expert >= _TILED_32_MIN:
        return 32
    return 4 if tokens_per_expert >= 1.5 else 1


def repack_experts_rdna3(
    packed: torch.Tensor, scale: torch.Tensor, deinterleave: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """[E, N, K/2] u8 + [E, N, K/32] u8 -> [E, K/8, N] int32 + [E, K/32, N] u8.

    The kernel reads weights as [E, K/8, N] uint32 (4 consecutive packed bytes
    little-endian = a uint32 of 8 E2M1 codes along K). Per-expert into
    pre-allocated outputs so a multi-GB repack fits next to the loaded weights.
    `deinterleave` splits GPT-OSS's gate/up rows ([g0,u0,...] -> [g...,u...]).
    """
    E, N, kh = packed.shape
    dev = packed.device
    b_q = torch.empty(E, kh // 4, N, dtype=torch.int32, device=dev)
    b_scale = torch.empty(E, scale.shape[2], N, dtype=torch.uint8, device=dev)
    for e in range(E):
        pe = packed[e]
        se = scale[e]
        if deinterleave:
            pe = torch.cat([pe[::2], pe[1::2]], dim=0)
            se = torch.cat([se[::2], se[1::2]], dim=0)
        b_q[e] = pe.contiguous().view(torch.int32).t()
        b_scale[e] = se.t()
    return b_q, b_scale


def _first_set(*values: float | None) -> float:
    return next(v for v in values if v is not None)


class RDNA3Mxfp4Experts(mk.FusedMoEExpertsModular):
    """MXFP4 MoE experts on the native RDNA3 HIP kernel (gfx1100 only)."""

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

    @staticmethod
    def prepare_mxfp4_weights(
        layer: torch.nn.Module,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        w13_bias: torch.Tensor | None,
        w2_bias: torch.Tensor | None,
        activation_key: QuantKey | None,
    ) -> mk.Mxfp4MoEWeights:
        deinterleave = layer.moe_config.activation == MoEActivation.SWIGLUOAI
        w13, w13_scale = repack_experts_rdna3(
            w13_weight.data, w13_weight_scale.data, deinterleave=deinterleave
        )
        w2, w2_scale = repack_experts_rdna3(
            w2_weight.data, w2_weight_scale.data, deinterleave=False
        )
        if deinterleave and w13_bias is not None:
            w13_bias = torch.cat(
                [w13_bias.data[:, ::2], w13_bias.data[:, 1::2]], dim=1
            ).contiguous()
        return w13, w2, w13_scale, w2_scale, w13_bias, w2_bias

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        from vllm.platforms import current_platform

        if not current_platform.is_rocm():
            return False
        from vllm.platforms.rocm import on_gfx1100

        return on_gfx1100()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False  # gated MLP only (gate_up -> act -> down)

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        # MXFP4 weight-only (W4A16); no activation quantization.
        return (weight_key, activation_key) == (kMxfp4Static, None)

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation in (MoEActivation.SILU, MoEActivation.SWIGLUOAI)

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return True

    @staticmethod
    def _supports_expert_bias() -> bool:
        return True

    def router_weight_application(self) -> mk.RouterWeightApplication:
        return mk.RouterWeightApplication.GEMM1

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        # The kernel/epilogue applies the topk weights and reduces, so the
        # prepare/finalize step must not reduce again.
        return TopKWeightAndReduceNoOP()

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        # Weights are packed along the reduction dim -- w1 is
        # [E, K // 8, 2 * N] and w2 is [E, N // 8, K] -- so neither N nor K can
        # be read off a trailing dimension the way the base implementation does.
        assert w1.dim() == 3 and w2.dim() == 3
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
        # unfused down GEMM reuses that region.
        scratch = M * topk * (N + max(2 * N, K))
        return ((M, K), (scratch,), (M, K))

    def _expert_bias_rows(
        self,
        bias: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Per-row expert bias, [M * top_k, N].

        `topk_ids` are global expert ids; the bias is stored per *local*
        expert, so under EP they have to go through `expert_map` first. Rows
        routed to another rank map to -1: the GEMM skips them, so their bias
        must be zero rather than a wrapped-around lookup.
        """
        ids = topk_ids if expert_map is None else expert_map[topk_ids]
        ids = ids.reshape(-1)
        rows = bias[ids.clamp_min(0).long()].to(dtype)
        if expert_map is not None:
            rows = rows * (ids >= 0).unsqueeze(1).to(dtype)
        return rows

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
        E, M, N, K, top_k = self.moe_problem_size(hidden_states, w1, w2, topk_ids)
        n_gate_up = 2 * N
        total = M * top_k
        dtype = hidden_states.dtype
        device = hidden_states.device

        gne = global_num_experts if global_num_experts > 0 else E
        block_size_m = _select_block_size_m(M, top_k, gne)
        sti, eid, ntp = moe_align_block_size(topk_ids, block_size_m, gne, expert_map)

        # workspace2 holds the activation output (live across the down GEMM)
        # followed by the GEMM output region, which the two GEMMs share.
        scratch = workspace2.view(-1)
        act_out = scratch[: total * N].view(total, N)
        gemm_out = scratch[total * N :]
        w1_out = gemm_out[: total * n_gate_up].view(total, n_gate_up)

        topk_w_f32 = topk_weights.reshape(-1).float()
        empty_tw = torch.empty(0, device=device)
        w1_bias = qc.w1_bias
        w2_bias = qc.w2_bias

        # The tiled kernels store every routed row instead of accumulating
        # into it; only rows routed to another EP rank are left unwritten.
        # They also add the expert bias before scaling by the router weight.
        tiled = block_size_m >= 32
        stores_rows = tiled and expert_map is None
        fused_w1_bias = None
        if tiled and w1_bias is not None and not apply_router_weight_on_input:
            fused_w1_bias = w1_bias.to(dtype).contiguous()
        fused_w2_bias = None
        if tiled and w2_bias is not None:
            fused_w2_bias = w2_bias.to(dtype).contiguous()

        # gate_up GEMM (no reduction); router weight optionally folded in here.
        if not stores_rows:
            w1_out.zero_()
        ops.moe_mxfp4_gemm_rdna3(
            hidden_states,
            w1_out,
            w1,
            qc.w1_scale,
            topk_w_f32 if apply_router_weight_on_input else empty_tw,
            sti,
            eid,
            ntp,
            top_k,
            block_size_m,
            apply_router_weight_on_input,
            0,
            fused_w1_bias,
        )
        if w1_bias is not None and fused_w1_bias is None:
            w1_out.add_(self._expert_bias_rows(w1_bias, topk_ids, expert_map, dtype))

        if activation == MoEActivation.SWIGLUOAI:
            apply_moe_activation(
                MoEActivation.SWIGLUOAI_UNINTERLEAVE,
                act_out,
                w1_out,
                activation_config=self.swigluoai_config,
            )
        else:
            self.activation(activation, act_out, w1_out)

        # down GEMM. A per-expert bias has to be added before the top-k
        # reduction, so that case writes unreduced rows and reduces here. TP>1
        # takes the same path until the fused reduce is validated there.
        unfused = w2_bias is not None or self.moe_config.moe_parallel_config.tp_size > 1
        if unfused:
            w2_out = gemm_out[: total * K].view(total, K)
            if not stores_rows:
                w2_out.zero_()
            weigh_rows = fused_w2_bias is not None and not apply_router_weight_on_input
            ops.moe_mxfp4_gemm_rdna3(
                act_out,
                w2_out,
                w2,
                qc.w2_scale,
                topk_w_f32 if weigh_rows else empty_tw,
                sti,
                eid,
                ntp,
                1,
                block_size_m,
                weigh_rows,
                0,
                fused_w2_bias,
            )
            if w2_bias is not None and fused_w2_bias is None:
                w2_out.add_(
                    self._expert_bias_rows(w2_bias, topk_ids, expert_map, dtype)
                )
            if not apply_router_weight_on_input and not weigh_rows:
                w2_out.mul_(topk_weights.reshape(-1, 1).to(dtype))
            torch.sum(w2_out.view(M, top_k, K), dim=1, out=output)
        else:
            output.zero_()
            ops.moe_mxfp4_gemm_rdna3(
                act_out,
                output,
                w2,
                qc.w2_scale,
                empty_tw if apply_router_weight_on_input else topk_w_f32,
                sti,
                eid,
                ntp,
                1,
                block_size_m,
                not apply_router_weight_on_input,
                top_k,
            )
