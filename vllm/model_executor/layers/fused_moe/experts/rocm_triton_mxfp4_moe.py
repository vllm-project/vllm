# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed MXFP4 experts using gfx950's native microscaling MFMA."""

import torch

import vllm.envs as envs
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.layers.quantization.utils.ocp_mx_utils import OCP_MX_BLOCK_SIZE
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Static,
    kMxfp8Dynamic,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["NUM_ROUTES"])
def _expert_gemm(
    A,
    A_SCALE,
    W,
    W_SCALE,
    OUT,
    SORTED_IDS,
    EXPERT_IDS,
    NUM_PADDED,
    ROUTE_IDS,
    ROUTE_WEIGHTS,
    NUM_ROUTES,
    STRIDE_ASM,
    STRIDE_ASK,
    N: tl.constexpr,
    K: tl.constexpr,
    A_DIV: tl.constexpr,
    APPLY_WEIGHTS: tl.constexpr,
    CLAMP_SCALE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pm, pn = tl.program_id(0), tl.program_id(1)
    if pm * BM >= tl.load(NUM_PADDED):
        return
    r = tl.load(SORTED_IDS + pm * BM + tl.arange(0, BM)).to(tl.int64)
    live = r < NUM_ROUTES
    e = tl.load(EXPERT_IDS + pm).to(tl.int64)
    n = pn * BN + tl.arange(0, BN)
    ak = tl.arange(0, BK)
    wk = tl.arange(0, BK // 2)
    sk = tl.arange(0, BK // 32)
    ar = r // A_DIV
    wr = e * N + n
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(tl.cdiv(K, BK)):
        ka = k * BK + ak
        kw = k * (BK // 2) + wk
        ks = k * (BK // 32) + sk
        a = tl.load(
            A + ar[:, None] * K + ka[None, :],
            live[:, None] & (ka[None, :] < K),
            other=0,
        )
        a_s = tl.load(
            A_SCALE + ar[:, None] * STRIDE_ASM + ks[None, :] * STRIDE_ASK,
            live[:, None] & (ks[None, :] < K // 32),
            other=127,
        )
        w = tl.load(
            W + wr[:, None] * (K // 2) + kw[None, :],
            (n[:, None] < N) & (kw[None, :] < K // 2),
            other=0,
        )
        w_s = tl.load(
            W_SCALE + wr[:, None] * (K // 32) + ks[None, :],
            (n[:, None] < N) & (ks[None, :] < K // 32),
            other=127,
        )
        acc = tl.dot_scaled(a, a_s, "e4m3", w.T, w_s, "e2m1", acc=acc)

    if APPLY_WEIGHTS:
        p = tl.load(ROUTE_WEIGHTS + r, live, other=0.0)
        route = tl.load(ROUTE_IDS + r, live, other=-1)
        acc = tl.where(route[:, None] >= 0, acc * p[:, None], 0.0)
    else:
        # Preserve both BF16 rounding points of the eager activation.
        gate = acc.to(tl.bfloat16).to(tl.float32)
        clamped = CLAMP_SCALE * tl.extra.hip.libdevice.tanh(gate / CLAMP_SCALE)
        clamped = clamped.to(tl.bfloat16).to(tl.float32)
        positive = tl.where(clamped < 0.0, 0.0, clamped)
        acc = positive * positive
    tl.store(OUT + r[:, None] * N + n[None, :], acc, live[:, None] & (n[None, :] < N))


@triton.jit
def _reduce_expert_output(
    DOWN,
    OUT,
    STRIDE_OM: tl.constexpr,
    STRIDE_ON: tl.constexpr,
    HIDDEN: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    r = tl.arange(0, BLOCK_R)
    values = tl.load(
        DOWN + (token * TOPK + r[:, None]) * HIDDEN + h[None, :],
        (r[:, None] < TOPK) & (h[None, :] < HIDDEN),
        other=0.0,
    )
    tl.store(OUT + token * STRIDE_OM + h * STRIDE_ON, tl.sum(values, 0), h < HIDDEN)


def _validate_pair(
    weight: torch.Tensor, scale: torch.Tensor, experts: int, n: int, k: int
) -> None:
    if (
        k % OCP_MX_BLOCK_SIZE
        or weight.shape != (experts, n, k // 2)
        or scale.shape != (experts, n, k // OCP_MX_BLOCK_SIZE)
        or weight.dtype != torch.uint8
        or scale.dtype != torch.uint8
        or weight.device != scale.device
        or weight.is_meta
        or not weight.is_contiguous()
        or not scale.is_contiguous()
    ):
        raise ValueError(
            "Expected paired contiguous MXFP4 bytes (E, N, K/2) and "
            "E8M0 scale bytes (E, N, K/32)"
        )


def _expert_gemm_config(
    tokens: int, num_experts: int, topk: int, hidden: int, intermediate: int
) -> tuple[int, int, int, int]:
    """Return the M, N, K tiles and number of warps for both projections."""
    if envs.VLLM_BATCH_INVARIANT:
        return 16, 64, 128, 4

    # Both Nano TP1 reductions are multiples of 256. Use half as many K
    # iterations and expose more thread blocks at small token counts.
    if (num_experts, topk, hidden, intermediate) == (
        512,
        10,
        768,
        4096,
    ) and tokens <= 8192:
        return (16, 32, 256, 2) if tokens <= 64 else (32, 128, 256, 4)

    return (16 if tokens <= 64 else 32), 64, 128, 4


def fused_mxfp4_experts(
    output: torch.Tensor,
    x: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    workspace13: torch.Tensor,
    workspace2: torch.Tensor,
    clamp_scale: float,
) -> None:
    """Run one TP shard. Only the caller reduces across TP ranks."""
    tokens, hidden = x.shape
    num_experts, intermediate, _ = w1.shape
    if not tokens:
        return
    topk = topk_ids.shape[1]
    routes = tokens * topk
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.contiguous()
    block_m, block_n, block_k, num_warps = _expert_gemm_config(
        tokens, num_experts, topk, hidden, intermediate
    )
    # The aligner expects valid expert IDs. Send masked routes to expert zero,
    # but emit an explicit zero for them in GEMM2, even if its accumulator is NaN.
    sorted_ids, expert_ids, num_padded = moe_align_block_size(
        topk_ids.clamp_min(0), block_m, num_experts, pad_sorted_ids=True
    )

    def gemm(a, w, scale, out, a_div, apply_weights):
        q, a_scale = mxfp8_e4m3_quantize(a.contiguous())
        n, k = out.size(1), a.size(1)
        _expert_gemm[(expert_ids.numel(), triton.cdiv(n, block_n))](
            q.view(torch.uint8),
            a_scale.view(torch.uint8),
            w,
            scale,
            out,
            sorted_ids,
            expert_ids,
            num_padded,
            topk_ids,
            topk_weights,
            routes,
            *a_scale.stride(),
            n,
            k,
            a_div,
            apply_weights,
            None if apply_weights else clamp_scale,
            block_m,
            block_n,
            block_k,
            num_warps=num_warps,
        )

    act = workspace13.view(routes, intermediate)
    gemm(x, w1, s1, act, topk, False)
    # Keep GEMM2 rows separate from the final output, which can alias workspace13.
    down = workspace2.view(torch.float32)
    gemm(act, w2, s2, down, 1, True)
    block_h = 64
    block_r = triton.next_power_of_2(topk)
    _reduce_expert_output[(tokens, triton.cdiv(hidden, block_h))](
        down, output, *output.stride(), hidden, topk, block_r, block_h
    )


class RocmTritonMxfp4Mxfp8Experts(mk.FusedMoEExpertsModular):
    """Non-gated clamped ReLU² experts with native MXFP8 activation quantization."""

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        return (weight_key, activation_key) == (kMxfp4Static, kMxfp8Dynamic)

    @staticmethod
    def _supports_current_device() -> bool:
        if not current_platform.is_rocm():
            return False
        from vllm.platforms.rocm import on_gfx950

        return on_gfx950()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_batch_invariance() -> bool:
        return True

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.CLAMPED_RELU2_NO_MUL

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        config = moe_parallel_config
        return (
            config.dp_size == config.pcp_size == 1
            and not config.is_sequence_parallel
            and not config.use_ep
            and not config.enable_eplb
        )

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        supported, reason = mk.FusedMoEExperts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )
        if not supported:
            return supported, reason
        if moe_config.in_dtype != torch.bfloat16:
            return False, "kernel requires BF16 inputs"
        if moe_config.activation_clamped_relu2_limit is None:
            return False, "kernel requires a clamped ReLU² limit"
        if (
            moe_config.hidden_dim % OCP_MX_BLOCK_SIZE
            or moe_config.intermediate_size_per_partition % OCP_MX_BLOCK_SIZE
        ):
            return False, "kernel requires 32-element MX blocks on both GEMM K axes"
        return True, None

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
        assert w13_bias is None and w2_bias is None
        assert activation_key == kMxfp8Dynamic
        moe = layer.moe_config
        e, h, i = layer.num_experts, moe.hidden_dim, moe.intermediate_size_per_partition
        _validate_pair(w13, w13_scale, e, i, h)
        _validate_pair(w2, w2_scale, e, h, i)
        return w13, w2, w13_scale, w2_scale, None, None

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    def workspace_shapes(
        self,
        M,
        N,
        K,
        topk,
        global_num_experts,
        local_num_experts,
        expert_tokens_meta,
        activation,
    ):
        # Both workspaces are BF16; GEMM2 needs two BF16 slots per FP32 value.
        return (M * topk, N), (M * topk, 2 * K), (M, K)

    def finalize_weight_and_reduce_impl(self) -> TopKWeightAndReduceNoOP:
        return TopKWeightAndReduceNoOP()

    def apply(
        self,
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation,
        global_num_experts,
        expert_map,
        a1q_scale,
        a2_scale,
        workspace13,
        workspace2,
        expert_tokens_meta,
        apply_router_weight_on_input,
    ):
        assert expert_map is None and not apply_router_weight_on_input
        clamp = self.activation_config.activation_clamped_relu2_limit
        assert clamp is not None
        s1, s2 = self.w1_scale, self.w2_scale
        assert s1 is not None and s2 is not None
        fused_mxfp4_experts(
            output,
            hidden_states,
            w1,
            s1,
            w2,
            s2,
            topk_ids,
            topk_weights,
            workspace13,
            workspace2,
            clamp,
        )
