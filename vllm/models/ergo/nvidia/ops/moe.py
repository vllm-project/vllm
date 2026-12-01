# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo MoE finalize: RMS-normalize each route with its expert's scale, then
take the weighted top-k sum."""

import torch

from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.triton_utils import tl, triton


@triton.jit
def _expert_rmsnorm_weighted_sum_kernel(
    rows_ptr,
    rows_stride,
    permuted_idx_ptr,
    topk_ids_ptr,
    expert_map_ptr,
    weights_ptr,
    scales_ptr,
    scales_stride,
    out_ptr,
    out_stride,
    hidden_size,
    eps,
    TOP_K: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden_size
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for slot in range(TOP_K):
        row = tl.load(permuted_idx_ptr + token * TOP_K + slot)
        if row >= 0:
            expert = tl.load(topk_ids_ptr + token * TOP_K + slot)
            if HAS_EXPERT_MAP:
                expert = tl.load(expert_map_ptr + expert)
            expert = expert.to(tl.int64)
            x = tl.load(
                rows_ptr + row.to(tl.int64) * rows_stride + cols, mask=mask, other=0.0
            ).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden_size + eps)
            scale = tl.load(scales_ptr + expert * scales_stride + cols, mask=mask)
            normed = (x * rstd * scale).to(tl.bfloat16).to(tl.float32)
            weight = tl.load(weights_ptr + token * TOP_K + slot).to(tl.float32)
            acc += normed * weight
    tl.store(
        out_ptr + token * out_stride + cols,
        acc.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def expert_rmsnorm_weighted_sum(
    unfinalized: UnfinalizedMoEOutput,
    scales: torch.Tensor,
    expert_map: torch.Tensor | None,
    eps: float,
    output: torch.Tensor,
) -> None:
    """`output[t] = sum_k w[t,k] * bf16(rms_norm(row(t,k), scales[s(t,k)]))`,
    accumulated in fp32 over the local routes of token `t`, where `s` is the
    local expert slot of route `(t, k)`.

    Args:
        unfinalized: GEMM2 rows with the permute map (-1 = remote route),
            route weights and global physical expert ids.
        scales: `[num_local_experts, hidden]` fp32 per-expert norm scales.
        expert_map: global physical expert id -> local slot; None when every expert
            is local.
        eps: RMSNorm epsilon.
        output: `[num_tokens, hidden]` destination.

    """
    rows = unfinalized.gemm2_permuted
    permuted_idx = unfinalized.expanded_idx_to_permuted_idx
    topk_ids = unfinalized.topk_ids
    assert topk_ids is not None
    num_tokens, top_k = permuted_idx.shape
    hidden_size = rows.shape[-1]
    if num_tokens == 0:
        return
    assert rows.stride(-1) == 1 and scales.stride(-1) == 1 and output.stride(-1) == 1
    weights = unfinalized.expert_weights
    assert permuted_idx.is_contiguous() and topk_ids.is_contiguous()
    assert weights.is_contiguous()
    _expert_rmsnorm_weighted_sum_kernel[(num_tokens,)](
        rows,
        rows.stride(0),
        permuted_idx,
        topk_ids,
        topk_ids if expert_map is None else expert_map,
        weights,
        scales,
        scales.stride(0),
        output,
        output.stride(0),
        hidden_size,
        eps,
        TOP_K=top_k,
        HAS_EXPERT_MAP=expert_map is not None,
        BLOCK=triton.next_power_of_2(hidden_size),
        num_warps=8,
    )
