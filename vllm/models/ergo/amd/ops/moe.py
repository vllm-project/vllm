# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo MoE ops: the per-route GEMM2 rows from AITER's ReLU² MXFP4 stages and
their route-major permute map, and, under TP, packing each token's partial route
rows and shared-expert row densely so one all-reduce yields whole rows for the
per-expert norm."""

from functools import cache
from typing import Any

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


_ROUTE_BLOCK = 1024


@triton.jit(do_not_specialize=["num_routes", "topk_ids_stride_m"])
def _route_major_permuted_idx_kernel(
    topk_ids,
    expert_mask,
    permuted_idx,
    num_routes,
    topk_ids_stride_m,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    route = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = route < num_routes
    ids = tl.load(
        topk_ids + (route // TOP_K) * topk_ids_stride_m + route % TOP_K,
        mask=valid,
        other=-1,
    )
    local = ids >= 0
    if expert_mask is not None:
        local = tl.load(expert_mask + ids, mask=local, other=0) != 0
    tl.store(permuted_idx + route, tl.where(local, route, -1), mask=valid)


def route_major_permuted_idx(
    topk_ids: torch.Tensor, expert_mask: torch.Tensor | None
) -> torch.Tensor:
    """`[num_tokens, top_k]` int32: `t * top_k + k` for route (t, k), `-1` for
    padding (`topk_ids < 0`) and for experts AITER's 0/1 mask puts elsewhere."""
    num_tokens, top_k = topk_ids.shape
    assert topk_ids.stride(1) == 1
    num_routes = num_tokens * top_k
    permuted_idx = torch.empty(
        num_tokens, top_k, dtype=torch.int32, device=topk_ids.device
    )
    if num_routes:
        _route_major_permuted_idx_kernel[(triton.cdiv(num_routes, _ROUTE_BLOCK),)](
            topk_ids,
            expert_mask,
            permuted_idx,
            num_routes,
            topk_ids.stride(0),
            TOP_K=top_k,
            BLOCK=_ROUTE_BLOCK,
        )
    return permuted_idx


@cache
def _has_relu2_routes_table() -> bool:
    """Whether AITER has the FlyDSL ReLU² route stages and their tuned configs
    (https://github.com/ROCm/aiter/pull/9594)."""
    try:
        import aiter.ops.flydsl.moe_relu2_routes  # noqa: F401
    except ImportError:
        return False
    return True


def relu2_routes_config(
    num_tokens: int,
    hidden_size: int,
    inter_dim: int,
    num_local_experts: int,
    top_k: int,
    a_dtypes: tuple[str, ...],
) -> Any | None:
    """AITER's tuned FlyDSL route config for these experts and token count, out
    of the activation types in `a_dtypes` ("bf16", "fp8"), or None."""
    if not _has_relu2_routes_table():
        return None
    from aiter.ops.flydsl.moe_relu2_routes import relu2_routes_config

    return relu2_routes_config(
        num_tokens, hidden_size, inter_dim, num_local_experts, top_k, a_dtypes=a_dtypes
    )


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
    ones: torch.Tensor,
    a_dtypes: tuple[str, ...] = ("bf16",),
) -> torch.Tensor:
    """One unweighted GEMM2 row per route, `[num_tokens * top_k, hidden]`, for
    gate-only ReLU² MXFP4 experts with bf16 inputs. `ones` holds the
    `num_tokens * top_k` unit sort weights. Rows of routes to experts on other
    ranks are unspecified.

    Shapes with a tuned config in AITER run on FlyDSL: both stages on the top-k
    sort, stage 2 writing each route's row, with the config's tiles and
    activation type out of `a_dtypes` ("bf16" and/or "fp8", MXFP8). Other
    shapes run on CK-Tile with bf16 activations: stage 1 on the top-k sort and
    stage 2 on its output re-sorted as top-1 rows, so that it writes each
    route's row instead of summing the routes.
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
    config = relu2_routes_config(
        num_tokens, hidden_size, inter_dim, w1.shape[0], top_k, a_dtypes
    )
    if config is None and "bf16" not in a_dtypes:
        raise NotImplementedError(
            "MXFP8 ReLU² routes need AITER's tuned FlyDSL route configs "
            f"(ROCm/aiter#9594) for hidden {hidden_size}, intermediate {inter_dim}."
        )
    block_m = (
        _relu2_routes_block_m(num_tokens * top_k) if config is None else config.block_m
    )
    topk_ids = topk_ids.to(torch.int32)
    # Stage 1 reads the sort, not its output buffer: skip its zero pass.
    sorted_ids, _, sorted_expert_ids, num_valid_ids, _ = moe_sorting(
        topk_ids,
        ones.view(num_tokens, top_k),
        num_experts,
        hidden_size,
        hidden_states.dtype,
        block_size=block_m,
        expert_mask=expert_mask,
        accumulate=False,
        output=hidden_states.new_empty(0, 0),
    )
    if config is not None:
        from aiter.ops.flydsl.moe_kernels import flydsl_moe_stage1, flydsl_moe_stage2

        a_dtype = config.a_dtype
        a, a1_quant = hidden_states, {}
        if a_dtype == "fp8":
            from aiter.ops.quant import fused_dynamic_mxfp8_quant_moe_sort

            a, a1_scale = fused_dynamic_mxfp8_quant_moe_sort(
                hidden_states,
                sorted_ids,
                num_valid_ids,
                num_tokens,
                top_k,
                block_size=block_m,
            )
            # Stage 1 quantizes its output with the scale rule of vLLM's MXFP8.
            a1_quant = {"a1_scale": a1_scale, "fp8_scale_rule": "ceil448"}
        act = flydsl_moe_stage1(
            a,
            w1,
            sorted_ids,
            sorted_expert_ids,
            num_valid_ids,
            topk=top_k,
            tile_m=block_m,
            a_dtype=a_dtype,
            b_dtype="fp4",
            out_dtype=a_dtype,
            act="relu2",
            gate_mode="gate_only",
            w1_scale=w1_scale,
            **a1_quant,
            **config.stage1,
        )
        act, a2_scale = act if a_dtype == "fp8" else (act, None)
        # Stage 2 writes every row that is read.
        routes = hidden_states.new_empty(num_tokens * top_k, hidden_size)
        flydsl_moe_stage2(
            act,
            w2,
            sorted_ids,
            sorted_expert_ids,
            num_valid_ids,
            routes,
            top_k,
            tile_m=block_m,
            a_dtype=a_dtype,
            b_dtype="fp4",
            mode="reduce",
            w2_scale=w2_scale,
            a2_scale=a2_scale,
            return_per_slot=True,
            **config.stage2,
        )
        return routes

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
        ones,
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
