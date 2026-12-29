# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused post-expert RMSNorm, route weighting and top-k sum."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _post_expert_finalize_kernel(
    x_ptr,
    w_ptr,
    tw_ptr,
    out_ptr,
    idx_ptr,
    PERMUTED: tl.constexpr,
    stride_idx,
    K,
    H,
    eps,
    gain_center,
    stride_xt,
    stride_xk,
    stride_twt,
    stride_out,
    BLOCK_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    WEIGHT_FIRST: tl.constexpr,
    expert_ids_ptr,
    expert_map_ptr,
    stride_ids,
    HAS_EXPERT_MAP: tl.constexpr,
):
    t = tl.program_id(0)
    k = tl.arange(0, BLOCK_K)
    offs = tl.arange(0, BLOCK_H)
    k_mask = k < K
    h_mask = offs < H
    tw = tl.load(tw_ptr + t * stride_twt + k, mask=k_mask, other=0.0).to(tl.float32)
    local = k_mask
    if HAS_EXPERT_MAP:
        expert = tl.load(expert_ids_ptr + t * stride_ids + k, mask=k_mask, other=-1)
        local = k_mask & (
            tl.load(expert_map_ptr + expert, mask=k_mask & (expert >= 0), other=-1) >= 0
        )
    if PERMUTED:
        row = tl.load(idx_ptr + t * stride_idx + k, mask=k_mask, other=-1)
        local = local & (row >= 0)
        x_ptrs = x_ptr + row.to(tl.int64)[:, None] * stride_xt + offs[None, :]
    else:
        x_ptrs = x_ptr + t * stride_xt + k[:, None] * stride_xk + offs[None, :]
    x = tl.load(
        x_ptrs,
        mask=local[:, None] & h_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    if HAS_WEIGHT:
        w = tl.load(w_ptr + offs, mask=h_mask, other=0.0).to(tl.float32) + gain_center
        if WEIGHT_FIRST:
            x = x * w[None, :]
    scale = tl.rsqrt(tl.sum(x * x, axis=1) / H + eps) * tw
    acc = tl.sum(x * scale[:, None], axis=0)
    if HAS_WEIGHT and not WEIGHT_FIRST:
        acc = acc * w
    tl.store(
        out_ptr + t * stride_out + offs, acc.to(out_ptr.dtype.element_ty), mask=h_mask
    )


@triton.jit
def _post_expert_finalize_loop_kernel(
    x_ptr,
    w_ptr,
    tw_ptr,
    out_ptr,
    idx_ptr,
    PERMUTED: tl.constexpr,
    stride_idx,
    K: tl.constexpr,
    H,
    eps,
    gain_center,
    stride_xt,
    stride_xk,
    stride_twt,
    stride_out,
    BLOCK_H: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    WEIGHT_FIRST: tl.constexpr,
    stride_w,
    PER_EXPERT_WEIGHT: tl.constexpr,
    ROUND_ROUTES: tl.constexpr,
    expert_ids_ptr,
    expert_map_ptr,
    stride_ids,
    HAS_EXPERT_MAP: tl.constexpr,
):
    t = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    if HAS_WEIGHT and not PER_EXPERT_WEIGHT:
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32) + gain_center
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    x_row = x_ptr + t * stride_xt
    for k in tl.static_range(K):
        local = tl.full((), True, tl.int1)
        if HAS_EXPERT_MAP or PER_EXPERT_WEIGHT:
            slot = tl.load(expert_ids_ptr + t * stride_ids + k)
            if HAS_EXPERT_MAP:
                slot = tl.load(expert_map_ptr + slot, mask=slot >= 0, other=-1)
            local = slot >= 0
        if PERMUTED:
            row = tl.load(idx_ptr + t * stride_idx + k)
            local = local & (row >= 0)
            x_k = x_ptr + row.to(tl.int64) * stride_xt
        else:
            x_k = x_row + k * stride_xk
        # A scalar branch: unwritten routes cost neither a read nor a norm.
        if local:
            x = tl.load(x_k + offs, mask=mask, other=0.0).to(tl.float32)
            if PER_EXPERT_WEIGHT:
                w_k = w_ptr + slot.to(tl.int64) * stride_w + offs
                w = tl.load(w_k, mask=mask, other=0.0).to(tl.float32) + gain_center
            if HAS_WEIGHT and WEIGHT_FIRST:
                x = x * w
            var = tl.sum(x * x, axis=0) / H
            y = x * tl.rsqrt(var + eps)
            if HAS_WEIGHT and not WEIGHT_FIRST:
                y = y * w
            if ROUND_ROUTES:
                y = y.to(out_ptr.dtype.element_ty).to(tl.float32)
            tw = tl.load(tw_ptr + t * stride_twt + k).to(tl.float32)
            acc += y * tw
    tl.store(
        out_ptr + t * stride_out + offs, acc.to(out_ptr.dtype.element_ty), mask=mask
    )


def _warp_size(routed: torch.Tensor, expert_map: torch.Tensor | None) -> int:
    # Only expert-map calls depend on the warp size.
    if expert_map is None:
        return 32
    return torch.cuda.get_device_properties(routed.device).warp_size


def _launch_finalize(
    routed: torch.Tensor,
    weight: torch.Tensor | None,
    topk_weights: torch.Tensor,
    eps: float,
    gain_center: float,
    weight_first: bool,
    out: torch.Tensor,
    topk_ids: torch.Tensor | None,
    expert_map: torch.Tensor | None,
    permuted_idx: torch.Tensor | None,
    round_routes: bool,
    tiled: bool,
) -> torch.Tensor:
    """Launch the tiled (`tiled`) or the loop finalize kernel."""
    per_expert_weight = weight is not None and weight.dim() == 2
    assert not (tiled and (per_expert_weight or round_routes))
    if permuted_idx is not None:
        T, K = permuted_idx.shape
        H = routed.shape[-1]
        stride_xt, stride_xk = routed.stride(0), 0
    else:
        T, K, H = routed.shape
        stride_xt, stride_xk = routed.stride(0), routed.stride(1)
    block_h = triton.next_power_of_2(H)
    block_k = triton.next_power_of_2(K)
    warp_size = _warp_size(routed, expert_map)
    extra = {
        "expert_ids_ptr": topk_weights if topk_ids is None else topk_ids,
        "expert_map_ptr": topk_weights if expert_map is None else expert_map,
        "stride_ids": 0 if topk_ids is None else topk_ids.stride(0),
        "HAS_EXPERT_MAP": expert_map is not None,
    }
    if tiled:
        kernel = _post_expert_finalize_kernel
        extra["BLOCK_K"] = block_k
    else:
        assert weight is None or weight.stride(-1) == 1
        kernel = _post_expert_finalize_loop_kernel
        extra["stride_w"] = 0 if weight is None else weight.stride(0)
        extra["PER_EXPERT_WEIGHT"] = per_expert_weight
        extra["ROUND_ROUTES"] = round_routes
    width = block_k * block_h if tiled else block_h
    if width < 4096:
        num_warps = 4
    elif expert_map is None:
        num_warps = 8
    else:
        # Expert-map calls run 256 threads a row.
        num_warps = 256 // warp_size
    kernel[(T,)](
        routed,
        weight if weight is not None else routed,
        topk_weights,
        out,
        permuted_idx if permuted_idx is not None else topk_weights,
        permuted_idx is not None,
        permuted_idx.stride(0) if permuted_idx is not None else 0,
        K,
        H,
        eps,
        gain_center,
        stride_xt,
        stride_xk,
        topk_weights.stride(0),
        out.stride(0),
        BLOCK_H=block_h,
        HAS_WEIGHT=weight is not None,
        WEIGHT_FIRST=weight_first,
        num_warps=num_warps,
        **extra,
    )
    return out


def fused_post_expert_finalize(
    routed: torch.Tensor,
    weight: torch.Tensor | None,
    topk_weights: torch.Tensor,
    eps: float,
    gain_center: float,
    weight_first: bool,
    out: torch.Tensor,
    *,
    topk_ids: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
    permuted_idx: torch.Tensor | None = None,
    round_routes: bool = False,
) -> torch.Tensor:
    """`out[t] = sum_k tw[t, k] * norm(routed[t, k])` written in `out.dtype`.

    Routes with a negative `topk_ids` or `expert_map` entry or
    `permuted_idx == -1` were never written and are masked before the read.
    A 2D `weight` holds one row per local expert slot (`expert_map[topk_ids]`,
    or `topk_ids` without a map). `round_routes` rounds each normalized route
    to `out.dtype` before weighting. The shape picks the tiled or the loop
    kernel, and 64-lane wavefronts take the loop kernel whenever there is an
    expert map.
    """
    per_expert_weight = weight is not None and weight.dim() == 2
    if expert_map is not None or per_expert_weight:
        assert topk_ids is not None and topk_ids.stride(1) == 1
    if permuted_idx is not None:
        assert permuted_idx.dtype == torch.int32 and permuted_idx.stride(1) == 1
        T, K = permuted_idx.shape
        H = routed.shape[-1]
    else:
        T, K, H = routed.shape
    assert routed.stride(-1) == 1 and out.stride(1) == 1
    assert topk_weights.stride(1) == 1
    assert out.shape == (T, H) and topk_weights.shape == (T, K)
    if T == 0:
        return out
    warp_size = _warp_size(routed, expert_map)
    block_h = triton.next_power_of_2(H)
    assert block_h <= 16384, "row too wide for the single-tile finalize"
    block_k = triton.next_power_of_2(K)
    tiled = not (per_expert_weight or round_routes) and block_k * block_h <= 65536
    # With 64-lane wavefronts, the loop kernel skips other ranks' routes one at
    # a time instead of masking them inside a tile.
    tiled = tiled and (expert_map is None or warp_size != 64)
    return _launch_finalize(
        routed,
        weight,
        topk_weights,
        eps,
        gain_center,
        weight_first,
        out,
        topk_ids,
        expert_map,
        permuted_idx,
        round_routes,
        tiled,
    )
