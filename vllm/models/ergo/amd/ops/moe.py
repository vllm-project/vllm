# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo MoE ops: the per-route GEMM2 rows from AITER's ReLU² MXFP4 stages, and,
under TP, packing each token's partial route rows and shared-expert row densely
so one all-reduce yields whole rows for the per-expert norm."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _pack_routes_kernel(
    rows_ptr,
    idx_ptr,
    shared_ptr,
    out_ptr,
    num_tokens,
    K,
    H,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    if k < K:
        row = tl.load(idx_ptr + t * K + k).to(tl.int64)
        x = tl.load(rows_ptr + row * H + offs, mask=mask & (row >= 0), other=0.0)
    else:
        x = tl.load(shared_ptr + t * H + offs, mask=mask)
    tl.store(out_ptr + (k * num_tokens + t) * H + offs, x, mask=mask)


def pack_routes(
    rows: torch.Tensor, permuted_idx: torch.Tensor, shared: torch.Tensor
) -> torch.Tensor:
    """`[K + 1, T, H]`: `rows[permuted_idx[t, k]]` (zero for `-1`) for each
    route, then `shared[t]`."""
    num_tokens, K = permuted_idx.shape
    H = shared.shape[-1]
    assert rows.stride(-1) == 1 and rows.stride(0) == H
    assert permuted_idx.is_contiguous() and shared.is_contiguous()
    out = shared.new_empty(K + 1, num_tokens, H)
    if num_tokens:
        _pack_routes_kernel[(num_tokens, K + 1)](
            rows,
            permuted_idx,
            shared,
            out,
            num_tokens,
            K,
            H,
            BLOCK_H=triton.next_power_of_2(H),
            num_warps=8,
        )
    return out


def _relu2_routes_block_m(num_routes: int) -> int:
    # Fastest CK-Tile block_m at Ergo's per-rank shapes on gfx950 (32 of 256
    # experts, hidden 8192, intermediate 4096); block_m 128 is not supported.
    return 16 if num_routes < 2048 else 32 if num_routes < 8192 else 64


def rocm_aiter_relu2_mxfp4_routes(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_mask: torch.Tensor | None,
) -> torch.Tensor:
    """One unweighted GEMM2 row per route, `[num_tokens * top_k, hidden]`, for
    gate-only ReLU² MXFP4 experts with bf16 activations.

    Stage 1 runs on the unexpanded input with the top-k sort and writes the
    `[num_tokens, top_k, intermediate]` activations. Stage 2 runs on them
    re-sorted as top-1 rows, so it writes each route's row instead of summing
    the routes. Rows of routes to experts on other ranks stay zero.
    """
    from aiter import ActivationType
    from aiter.fused_moe import (
        cktile_moe_stage1,
        cktile_moe_stage2,
        get_inter_dim,
        moe_sorting,
    )

    num_tokens, top_k = topk_ids.shape
    _, hidden_size, inter_dim = get_inter_dim(w1.shape, w2.shape)
    num_experts = w1.shape[0] if expert_mask is None else expert_mask.numel()
    block_m = _relu2_routes_block_m(num_tokens * top_k)
    topk_ids = topk_ids.to(torch.int32)
    ones = torch.ones(
        num_tokens, top_k, dtype=torch.float32, device=hidden_states.device
    )

    sorted_ids, _, sorted_expert_ids, num_valid_ids, _ = moe_sorting(
        topk_ids,
        ones,
        num_experts,
        hidden_size,
        hidden_states.dtype,
        block_size=block_m,
        expert_mask=expert_mask,
        accumulate=False,
    )
    act = torch.empty(
        num_tokens,
        top_k,
        inter_dim,
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    cktile_moe_stage1(
        hidden_states,
        w1,
        w2,
        sorted_ids,
        sorted_expert_ids,
        num_valid_ids,
        act,
        top_k,
        block_m,
        None,
        w1_scale,
        activation=ActivationType.Relu2,
        dtype=hidden_states.dtype,
    )
    # The second sort zeroes `routes`, which stage 2 accumulates into.
    sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, routes = moe_sorting(
        topk_ids.view(-1, 1),
        ones.view(-1, 1),
        num_experts,
        hidden_size,
        hidden_states.dtype,
        block_size=block_m,
        expert_mask=expert_mask,
    )
    cktile_moe_stage2(
        act.view(num_tokens * top_k, 1, inter_dim),
        w1,
        w2,
        sorted_ids,
        sorted_expert_ids,
        num_valid_ids,
        routes,
        1,
        w2_scale,
        None,
        block_m,
        activation=ActivationType.Relu2,
        sorted_weights=sorted_weights,
    )
    return routes
