# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused input and intermediate quantization for Flash's gfx950 experts."""

import torch

import vllm.envs as envs
from vllm.model_executor.layers.fused_moe.experts.rocm_triton_mxfp4_moe import (
    RocmTritonMxfp4Mxfp8Experts,
    _expert_gemm,
    _reduce_expert_output,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    MXFP8_VALUE_DTYPE,
)
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["NUM_ROUTES"])
def _fused_gate(
    A,
    W,
    W_SCALE,
    OUT,
    OUT_SCALE,
    SORTED_IDS,
    EXPERT_IDS,
    NUM_PADDED,
    NUM_ROUTES,
    N: tl.constexpr,
    K: tl.constexpr,
    A_DIV: tl.constexpr,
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
        a, a_s = _quantize_blocks(a, BM, BK)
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

    # Match the shared kernel's BF16 rounding before quantizing the result.
    gate = acc.to(tl.bfloat16).to(tl.float32)
    clamped = CLAMP_SCALE * tl.extra.hip.libdevice.tanh(gate / CLAMP_SCALE)
    clamped = clamped.to(tl.bfloat16).to(tl.float32)
    positive = tl.where(clamped < 0.0, 0.0, clamped)
    values, scales = _quantize_blocks((positive * positive).to(tl.bfloat16), BM, BN)
    tl.store(
        OUT + r[:, None] * N + n[None, :], values, live[:, None] & (n[None, :] < N)
    )
    scale_n = pn * (BN // 32) + tl.arange(0, BN // 32)
    tl.store(
        OUT_SCALE + r[:, None] * (N // 32) + scale_n[None, :],
        scales,
        live[:, None] & (scale_n[None, :] < N // 32),
    )


@triton.jit
def _quantize_blocks(a, M: tl.constexpr, N: tl.constexpr):
    blocks = tl.reshape(a.to(tl.float32), (M, N // 32, 32))
    amax = tl.maximum(tl.max(tl.abs(blocks), axis=2), 1.1754943508222875e-38)
    scale = tl.ceil(tl.log2(amax / 448.0)) + 127.0
    scale = tl.minimum(tl.maximum(scale, 0.0), 254.0)
    blocks *= tl.exp2(127.0 - scale)[:, :, None]
    return tl.reshape(blocks, (M, N)).to(tl.float8e4nv), scale.to(tl.uint8)


def _run_fused_experts(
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
    # Keep the MFMA tile independent of batch size in batch-invariant mode.
    block_m = 16 if envs.VLLM_BATCH_INVARIANT or tokens <= 64 else 32
    # The aligner expects valid expert IDs. Send masked routes to expert zero,
    # but emit an explicit zero for them in GEMM2, even if its accumulator is NaN.
    sorted_ids, expert_ids, num_padded = moe_align_block_size(
        topk_ids.clamp_min(0), block_m, num_experts, pad_sorted_ids=True
    )

    # Reduction may overwrite this scratch only after GEMM2 has consumed it.
    scratch = workspace13.view(torch.uint8).reshape(-1)
    act_size = routes * intermediate
    scale_size = routes * (intermediate // MXFP8_BLOCK_SIZE)
    act_q = scratch[:act_size].view(MXFP8_VALUE_DTYPE).view(routes, intermediate)
    act_scale = scratch[act_size : act_size + scale_size].view(
        routes, intermediate // MXFP8_BLOCK_SIZE
    )
    _fused_gate[(expert_ids.numel(), triton.cdiv(intermediate, 128))](
        x.contiguous(),
        w1,
        s1,
        act_q,
        act_scale,
        sorted_ids,
        expert_ids,
        num_padded,
        routes,
        intermediate,
        hidden,
        topk,
        clamp_scale,
        block_m,
        128,
        128,
        num_warps=4,
    )
    # Keep GEMM2 rows separate from the final output, which can alias workspace13.
    down = workspace2.view(torch.float32)
    _expert_gemm[(expert_ids.numel(), triton.cdiv(hidden, 64))](
        act_q.view(torch.uint8),
        act_scale,
        w2,
        s2,
        down,
        sorted_ids,
        expert_ids,
        num_padded,
        topk_ids,
        topk_weights,
        routes,
        *act_scale.stride(),
        hidden,
        intermediate,
        1,
        True,
        None,
        block_m,
        64,
        128,
        num_warps=4,
    )
    block_h = 64
    block_r = triton.next_power_of_2(topk)
    _reduce_expert_output[(tokens, triton.cdiv(hidden, block_h))](
        down, output, *output.stride(), hidden, topk, block_r, block_h
    )


class MistralFlashFusedExperts(RocmTritonMxfp4Mxfp8Experts):
    """Flash TP4 experts with fused MXFP8 activation quantization."""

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
        _run_fused_experts(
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
