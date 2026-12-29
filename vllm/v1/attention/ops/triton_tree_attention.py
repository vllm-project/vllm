# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dual-Plane Triton tree attention and deferred path-only KV commit.

Architectural summary:
  - Plane 1 (Committed Paged Prefix): Each tree node attends to all committed
    prefix tokens `[0, prefix_len)` directly from paged `kv_cache` via
    `block_table` without modifying paged KV during tree verification.
  - Plane 2 (Contiguous Tree Scratch Plane): In the exact same online-softmax
    loop, each tree node `u` attends to local tree candidates `v in [0, qlen)`
    from contiguous `(k_tree, v_tree)` masked by the int64 ancestor bitmask
    `(ancestor_masks[b, u] >> v) & 1 != 0`.
  - Deferred Path-Only Commit: After `TreeRejectionSampler` selects the exact
    winning root-to-leaf path `spec_tree_path[b, 0..path_len-1]`,
    `commit_accepted_tree_kv` writes ONLY the winning path's `(K, V)` directly
    into contiguous logical paged slots `[prefix_len, prefix_len + path_len)`
    across arbitrary `block_size` page boundaries. Rejected sibling branches
    never enter paged `kv_cache`.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv, next_power_of_2
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.ops.triton_attention_helpers import (
    apply_softcap,
    find_seq_idx,
    resolve_seq_and_query_len,
    softmax_step,
    store_segm_reduce_scalars,
)
from vllm.v1.kv_cache_interface import is_quantized_kv_cache

if TYPE_CHECKING:
    from vllm.config import VllmConfig

MIN_TREE_LAUNCH_GRID_SIZE_2D = 128
NUM_TREE_PAR_SOFTMAX_SEGMENTS = 16
MIN_TREE_3D_SPLIT_KV_TOKENS = 512


@triton.jit
def _popcount64(x):
    """64-bit SWAR popcount returning tl.int32 in [0, 64]."""
    u = x.to(tl.uint64)
    u = u - ((u >> 1) & 0x5555555555555555)
    u = (u & 0x3333333333333333) + ((u >> 2) & 0x3333333333333333)
    u = (u + (u >> 4)) & 0x0F0F0F0F0F0F0F0F
    return ((u * 0x0101010101010101) >> 56).to(tl.int32)


def tree_3d_token_cap(
    seq_threshold_3d: int,
    num_kv_heads: int,
    num_q_heads: int,
    head_dim_p: int,
    num_segments: int = 16,
) -> int:
    """Uniform FP32 split-KV scratch token cap across GQA/MQA, head_dim, segments."""
    return (seq_threshold_3d * num_kv_heads * 64 * 16 * 128) // max(
        1, num_q_heads * num_segments * head_dim_p
    )


@functools.lru_cache(maxsize=16)
def _device_max_shared_mem_bytes(device_index: int) -> int | None:
    """Return per-block opt-in shared memory limit, or None if CUDA is absent."""
    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(device_index)
    limit = int(
        getattr(props, "shared_memory_per_block_optin", 0)
        or getattr(props, "shared_memory_per_block", 0)
    )
    return limit if limit > 0 else None


def _tree_attn_tile_geometry(
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[int, int, int, int, int]:
    """Compute `(gqa_ratio, gqa_p, head_dim_p, block_q, block_m)`."""
    gqa_ratio = num_q_heads // num_kv_heads
    gqa_p = next_power_of_2(gqa_ratio)
    head_dim_p = max(16, next_power_of_2(head_dim))
    # Cap BLOCK_M at 64 (32 for head_dim >= 256) when GQA permits, keeping
    # register pressure low on standard GQA shapes.
    max_block_m = 32 if head_dim_p >= 256 else 64
    block_q = min(16, max(1, max_block_m // gqa_p))
    block_m = max(16, block_q * gqa_p)
    return gqa_ratio, gqa_p, head_dim_p, block_q, block_m


def _estimate_tree_attn_smem_bytes(
    block_m: int,
    block_kv: int,
    head_dim_p: int,
    elem_bytes: int,
    num_stages: int,
) -> int:
    """Empirical shared-memory estimate for `_triton_dual_plane_tree_attn_kernel`.

    Models both Triton's `(Q, P, K/V)` live footprint and the full `num_stages`
    `cp.async` KV ring buffer (`2 * num_stages` tiles for `num_stages >= 2`) so
    99 KiB GPUs (e.g. SM86/SM89/SM120) do not launch 3-stage pipelines over
    hardware shared memory limits.
    """
    q_bytes = block_m * head_dim_p * elem_bytes
    p_bytes = block_m * block_kv * elem_bytes
    kv_tile_bytes = block_kv * head_dim_p * elem_bytes
    kv_tiles = 1 if num_stages <= 1 else 2 * (num_stages - 1)
    ring_kv_tiles = 2 if num_stages <= 1 else 2 * num_stages
    return max(
        q_bytes + p_bytes + kv_tiles * kv_tile_bytes,
        ring_kv_tiles * kv_tile_bytes,
    )


def _select_tree_attn_tile_and_stages(
    block_m: int,
    head_dim_p: int,
    elem_bytes: int,
    max_shared_mem_bytes: int | None,
) -> tuple[int, int | None] | None:
    """Select `(block_kv, num_stages)` fitting inside `max_shared_mem_bytes`.

    Returns `(default_bkv, None)` when Triton's default 3-stage launch fits
    (preserving unmodified launch parameters on high-SMEM GPUs), or `None` if
    no valid `(block_kv >= 16, num_stages >= 1)` fits within the budget.
    """
    default_bkv = 16 if head_dim_p >= 512 else (32 if head_dim_p >= 256 else 64)
    if max_shared_mem_bytes is None:
        return default_bkv, None
    # Reserve 4 KiB headroom for Triton compiler metadata / barrier scratch;
    # never inflate the budget above the reported per-block hardware limit.
    budget = max(0, max_shared_mem_bytes - 4096)
    if (
        _estimate_tree_attn_smem_bytes(block_m, default_bkv, head_dim_p, elem_bytes, 3)
        <= budget
    ):
        return default_bkv, None

    bkv = default_bkv
    while bkv >= 16:
        for stages in (2, 1):
            if (
                _estimate_tree_attn_smem_bytes(
                    block_m, bkv, head_dim_p, elem_bytes, stages
                )
                <= budget
            ):
                return bkv, stages
        bkv //= 2
    return None


def select_tree_attn_smem_config(
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    elem_bytes: int,
    max_shared_mem_bytes: int | None,
) -> tuple[int, int | None] | None:
    """Resolve `(block_kv, num_stages)` for a layer geometry, or `None`."""
    _, _, head_dim_p, _, block_m = _tree_attn_tile_geometry(
        num_q_heads, num_kv_heads, head_dim
    )
    return _select_tree_attn_tile_and_stages(
        block_m, head_dim_p, elem_bytes, max_shared_mem_bytes
    )


@triton.jit
def _attend_tile(
    q_tile,
    k_tile,
    v_tile,
    allowed,
    m_i,
    l_i,
    acc,
    softmax_scale,
    softcap,
    USE_SOFTCAP: tl.constexpr,
):
    qk = tl.dot(q_tile, tl.trans(k_tile)).to(tl.float32) * softmax_scale
    if USE_SOFTCAP:
        qk = apply_softcap(qk, softcap)
    qk = tl.where(allowed, qk, -float("inf"))
    m_i, l_i, p, alpha = softmax_step(qk, m_i, l_i)
    acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile).to(tl.float32)
    return m_i, l_i, acc


@triton.jit
def _tree_split_k_layout(
    prefix_len,
    sliding_window,
    USE_SLIDING_WINDOW: tl.constexpr,
    NUM_SEGMENTS: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    MIN_TILES_PER_SEG: tl.constexpr,
):
    """Split-KV layout over Plane-1 committed prefix tiles.

    Requires at least `MIN_TILES_PER_SEG` prefix tiles per segment so short
    contexts (`effective_prefix <= MIN_TREE_3D_SPLIT_KV_TOKENS`) collapse to
    `act_num_seg == 1` and store directly to `out_ptr` without FP32 scratch
    round-trips, while long contexts utilize all `NUM_SEGMENTS` segments.
    """
    kv_begin = tl.maximum(prefix_len - sliding_window, 0) if USE_SLIDING_WINDOW else 0
    effective_prefix = tl.maximum(prefix_len - kv_begin, 0)
    num_tiles = (effective_prefix + BLOCK_KV - 1) // BLOCK_KV
    tiles_per_seg = tl.maximum(
        MIN_TILES_PER_SEG,
        (num_tiles + NUM_SEGMENTS - 1) // NUM_SEGMENTS,
    )
    act_num_seg = tl.maximum(1, (num_tiles + tiles_per_seg - 1) // tiles_per_seg)
    return kv_begin, tiles_per_seg, act_num_seg


@triton.jit(do_not_specialize=["num_seqs", "sliding_window"])
def _triton_dual_plane_tree_attn_kernel(
    q_ptr,  # [num_tokens, num_q_heads, head_dim]
    q_stride_t,
    q_stride_h,
    k_tree_ptr,  # [num_tokens, num_kv_heads, head_dim]
    kt_stride_t,
    kt_stride_h,
    v_tree_ptr,  # [num_tokens, num_kv_heads, head_dim]
    vt_stride_t,
    vt_stride_h,
    k_cache_ptr,  # [num_blocks, block_size, num_kv_heads, head_dim]
    kc_stride_b,
    kc_stride_s,
    kc_stride_h,
    v_cache_ptr,  # [num_blocks, block_size, num_kv_heads, head_dim]
    vc_stride_b,
    vc_stride_s,
    vc_stride_h,
    out_ptr,  # [num_tokens, num_q_heads, head_dim]
    out_stride_t,
    out_stride_h,
    segm_output_ptr,  # [num_tokens, num_q_heads, NUM_SEGMENTS, HEAD_DIM_P] or None
    segm_max_ptr,  # [num_tokens, num_q_heads, NUM_SEGMENTS] or None
    segm_expsum_ptr,  # [num_tokens, num_q_heads, NUM_SEGMENTS] or None
    block_table_ptr,  # [num_reqs_padded, max_blocks] int32
    bt_stride_r,
    qsl_ptr,  # [num_reqs_padded + 1] int32
    seq_lens_ptr,  # [num_reqs_padded] int32
    ancestor_masks_ptr,  # [num_reqs_padded, MAX_TREE_NODES] int64
    am_stride_r,
    softmax_scale,
    softcap,
    sliding_window,
    num_seqs,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GQA_RATIO: tl.constexpr,
    GQA_P: tl.constexpr,
    BLOCK_SIZE_KV_PAGE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_P: tl.constexpr,
    MAX_TREE_NODES: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    MIN_TILES_PER_SEG: tl.constexpr,
    USE_SOFTCAP: tl.constexpr,
    USE_SLIDING_WINDOW: tl.constexpr,
    IS_3D: tl.constexpr,
    NUM_SEGMENTS: tl.constexpr,
    FLAT_Q_GRID: tl.constexpr,
):
    if FLAT_Q_GRID:
        # Flattened (seq, q_block) grid avoids launching empty CTAs across
        # short decode rows when mixed with long chunked-prefill requests.
        q_block_global_idx = tl.program_id(0)
        h_kv = tl.program_id(1)
        segm_idx = tl.program_id(2)
        b, q_blk, bos, qlen, seq_len = resolve_seq_and_query_len(
            qsl_ptr, seq_lens_ptr, q_block_global_idx, num_seqs, BLOCK_Q
        )
    else:
        # Place b on the slowest grid axis (pid 2) so all active requests'
        # KV-head and split-KV CTAs launch contiguously in Wave 0 before
        # padded requests.
        pid0 = tl.program_id(0)
        q_blk = pid0 // NUM_KV_HEADS
        h_kv = pid0 % NUM_KV_HEADS
        segm_idx = tl.program_id(1)
        b = tl.program_id(2)
        bos = tl.load(qsl_ptr + b).to(tl.int32)
        eos = tl.load(qsl_ptr + b + 1).to(tl.int32)
        qlen = eos - bos
        seq_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    q_start = q_blk * BLOCK_Q
    if qlen <= 0 or q_start >= qlen or seq_len <= 0:
        return
    prefix_len = tl.maximum(seq_len - qlen, 0)

    tiles_per_seg = 0
    act_num_seg = 1
    if IS_3D:
        kv_begin, tiles_per_seg, act_num_seg = _tree_split_k_layout(
            prefix_len,
            sliding_window,
            USE_SLIDING_WINDOW,
            NUM_SEGMENTS,
            BLOCK_KV,
            MIN_TILES_PER_SEG,
        )
        if segm_idx >= act_num_seg:
            return
    else:
        kv_begin = (
            tl.maximum(prefix_len - sliding_window, 0) if USE_SLIDING_WINDOW else 0
        )

    # Pack GQA_RATIO query heads per KV head into BLOCK_M so each KV tile is
    # read from HBM once per KV head rather than once per Q head.
    m_offs = tl.arange(0, BLOCK_M)
    q_offs = q_start + (m_offs // GQA_P)
    g_offs = m_offs % GQA_P
    h_q = h_kv * GQA_RATIO + g_offs
    q_valid = q_offs < qlen
    g_valid = g_offs < GQA_RATIO
    q_mask = q_valid & g_valid
    d_offs = tl.arange(0, HEAD_DIM_P)
    d_mask = d_offs < HEAD_DIM
    tok_offs = bos + q_offs

    # Load Q tile [BLOCK_M, HEAD_DIM_P].
    q_ptrs = (
        q_ptr
        + tok_offs[:, None].to(tl.int64) * q_stride_t
        + h_q[:, None].to(tl.int64) * q_stride_h
        + d_offs[None, :]
    )
    q_tile = tl.load(q_ptrs, mask=q_mask[:, None] & d_mask[None, :], other=0.0)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM_P], dtype=tl.float32)

    # Compute exact per-node tree depth from ancestor bitmask popcount - 1
    # so sliding-window bounds match each node's logical RoPE position.
    is_tree = qlen <= MAX_TREE_NODES
    ancestor_mask = tl.load(
        ancestor_masks_ptr + b * am_stride_r + q_offs,
        mask=q_mask & is_tree,
        other=0,
    ).to(tl.int64)

    node_depth = tl.zeros([BLOCK_M], dtype=tl.int32)
    node_win_min = tl.zeros([BLOCK_M], dtype=tl.int32)
    if USE_SLIDING_WINDOW:
        popc = _popcount64(ancestor_mask)
        node_depth = tl.where(is_tree, tl.maximum(popc - 1, 0), q_offs)
        # sliding_window == window_size - 1 (vLLM Triton convention; 0 = self-only).
        node_win_min = tl.maximum(prefix_len + node_depth - sliding_window, 0)

    # ------------------------------------------------------------------
    # Plane 1: Committed Paged Prefix [kv_lo, kv_hi)
    # ------------------------------------------------------------------
    if IS_3D:
        kv_lo = kv_begin + segm_idx * tiles_per_seg * BLOCK_KV
        kv_hi = tl.minimum(prefix_len, kv_lo + tiles_per_seg * BLOCK_KV)
    else:
        kv_lo = kv_begin
        kv_hi = prefix_len

    kv_offs_base = tl.arange(0, BLOCK_KV)
    for kv_start in range(kv_lo, kv_hi, BLOCK_KV):
        kv_pos = kv_start + kv_offs_base
        kv_valid = kv_pos < kv_hi
        blk_idx = kv_pos // BLOCK_SIZE_KV_PAGE
        blk_off = kv_pos % BLOCK_SIZE_KV_PAGE
        phys_blk = tl.load(
            block_table_ptr + b * bt_stride_r + blk_idx,
            mask=kv_valid,
            other=0,
        ).to(tl.int64)

        k_ptrs = (
            k_cache_ptr
            + phys_blk[:, None] * kc_stride_b
            + blk_off[:, None].to(tl.int64) * kc_stride_s
            + h_kv.to(tl.int64) * kc_stride_h
            + d_offs[None, :]
        )
        v_ptrs = (
            v_cache_ptr
            + phys_blk[:, None] * vc_stride_b
            + blk_off[:, None].to(tl.int64) * vc_stride_s
            + h_kv.to(tl.int64) * vc_stride_h
            + d_offs[None, :]
        )
        k_tile = tl.load(k_ptrs, mask=kv_valid[:, None] & d_mask[None, :], other=0.0)
        v_tile = tl.load(v_ptrs, mask=kv_valid[:, None] & d_mask[None, :], other=0.0)

        prefix_allowed = (
            kv_valid[None, :] & (kv_pos[None, :] >= node_win_min[:, None])
            if USE_SLIDING_WINDOW
            else kv_valid[None, :]
        )
        m_i, l_i, acc = _attend_tile(
            q_tile,
            k_tile,
            v_tile,
            prefix_allowed,
            m_i,
            l_i,
            acc,
            softmax_scale,
            softcap,
            USE_SOFTCAP,
        )

    # ------------------------------------------------------------------
    # Plane 2: Contiguous Tree Scratch Plane [0, qlen) with Ancestor Mask
    # In 3D split-KV mode, only segment 0 processes Plane 2 so tree tokens
    # are counted exactly once before reduce_segments merges all segments.
    # ------------------------------------------------------------------
    if (not IS_3D) or (segm_idx == 0):
        if is_tree:
            v_lo = 0
            v_hi = qlen
        else:
            v_lo = tl.maximum(0, q_start - sliding_window) if USE_SLIDING_WINDOW else 0
            v_hi = tl.minimum(qlen, q_start + BLOCK_Q)
        for v_start in range(v_lo, v_hi, BLOCK_KV):
            v_offs = v_start + kv_offs_base
            v_valid = v_offs < v_hi
            kt_ptrs = (
                k_tree_ptr
                + (bos + v_offs[:, None]).to(tl.int64) * kt_stride_t
                + h_kv * kt_stride_h
                + d_offs[None, :]
            )
            vt_ptrs = (
                v_tree_ptr
                + (bos + v_offs[:, None]).to(tl.int64) * vt_stride_t
                + h_kv * vt_stride_h
                + d_offs[None, :]
            )
            kt_tile = tl.load(
                kt_ptrs, mask=v_valid[:, None] & d_mask[None, :], other=0.0
            )
            vt_tile = tl.load(
                vt_ptrs, mask=v_valid[:, None] & d_mask[None, :], other=0.0
            )

            if is_tree:
                bit = tl.full([1, BLOCK_KV], 1, dtype=tl.int64) << tl.minimum(
                    v_offs[None, :].to(tl.int64), 62
                )
                allowed = ((ancestor_mask[:, None] & bit) != 0) & v_valid[None, :]
                if USE_SLIDING_WINDOW:
                    v_ancestor_mask = tl.load(
                        ancestor_masks_ptr + b * am_stride_r + v_offs,
                        mask=v_valid,
                        other=0,
                    ).to(tl.int64)
                    v_depth = tl.maximum(_popcount64(v_ancestor_mask) - 1, 0)
                    allowed = allowed & (
                        v_depth[None, :] >= node_depth[:, None] - sliding_window
                    )
            else:
                allowed = (v_offs[None, :] <= q_offs[:, None]) & v_valid[None, :]
                if USE_SLIDING_WINDOW:
                    allowed = allowed & (
                        v_offs[None, :] >= q_offs[:, None] - sliding_window
                    )

            m_i, l_i, acc = _attend_tile(
                q_tile,
                kt_tile,
                vt_tile,
                allowed,
                m_i,
                l_i,
                acc,
                softmax_scale,
                softcap,
                USE_SOFTCAP,
            )

    if IS_3D and act_num_seg > 1:
        segm_out_ptrs = (
            segm_output_ptr
            + tok_offs[:, None].to(tl.int64) * (NUM_Q_HEADS * NUM_SEGMENTS * HEAD_DIM_P)
            + h_q[:, None].to(tl.int64) * (NUM_SEGMENTS * HEAD_DIM_P)
            + segm_idx * HEAD_DIM_P
            + d_offs[None, :]
        )
        tl.store(segm_out_ptrs, acc, mask=q_mask[:, None] & d_mask[None, :])
        store_segm_reduce_scalars(
            segm_max_ptr,
            segm_expsum_ptr,
            tok_offs,
            h_q,
            segm_idx,
            m_i,
            l_i,
            q_valid,
            g_valid,
            NUM_Q_HEADS,
            NUM_SEGMENTS,
        )
    else:
        out_tile = (acc / tl.maximum(l_i[:, None], 1.0e-12)).to(
            out_ptr.dtype.element_ty
        )
        out_ptrs = (
            out_ptr
            + tok_offs[:, None].to(tl.int64) * out_stride_t
            + h_q[:, None].to(tl.int64) * out_stride_h
            + d_offs[None, :]
        )
        tl.store(out_ptrs, out_tile, mask=q_mask[:, None] & d_mask[None, :])


@triton.jit(do_not_specialize=["num_seqs", "sliding_window"])
def reduce_segments(
    output_ptr,
    segm_output_ptr,
    segm_max_ptr,
    segm_expsum_ptr,
    seq_lens_ptr,
    query_start_len_ptr,
    num_seqs,
    sliding_window,
    output_stride_0: tl.int64,
    output_stride_1: tl.int64,
    NUM_QUERY_HEADS: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    MIN_TILES_PER_SEG: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
    USE_SLIDING_WINDOW: tl.constexpr,
):
    """Merge multi-segment 3D tree softmax outputs; no-op when `act_num_seg <= 1`."""
    query_token_idx = tl.program_id(0)
    query_head_idx = tl.program_id(1)

    if query_token_idx >= tl.load(query_start_len_ptr + num_seqs):
        return

    seq_idx = find_seq_idx(
        query_start_len_ptr, query_token_idx, num_seqs, BLOCK_Q, False
    )
    bos = tl.load(query_start_len_ptr + seq_idx).to(tl.int32)
    eos = tl.load(query_start_len_ptr + seq_idx + 1).to(tl.int32)
    qlen = eos - bos
    seq_len = tl.load(seq_lens_ptr + seq_idx).to(tl.int32)
    if qlen <= 0 or seq_len <= 0:
        return
    prefix_len = tl.maximum(seq_len - qlen, 0)

    _, _, act_num_segments = _tree_split_k_layout(
        prefix_len,
        sliding_window,
        USE_SLIDING_WINDOW,
        NUM_SEGMENTS_PER_SEQ,
        TILE_SIZE,
        MIN_TILES_PER_SEG,
    )
    if act_num_segments <= 1:
        return

    segm_mask = tl.arange(0, NUM_SEGMENTS_PER_SEQ) < act_num_segments
    dim_mask = tl.arange(0, HEAD_SIZE_PADDED) < HEAD_SIZE

    segm_offset = (
        query_token_idx.to(tl.int64) * (NUM_QUERY_HEADS * NUM_SEGMENTS_PER_SEQ)
        + query_head_idx * NUM_SEGMENTS_PER_SEQ
        + tl.arange(0, NUM_SEGMENTS_PER_SEQ)
    )
    segm_max = tl.load(segm_max_ptr + segm_offset, mask=segm_mask, other=float("-inf"))
    segm_expsum = tl.load(segm_expsum_ptr + segm_offset, mask=segm_mask, other=0.0)
    valid_segment = segm_mask & (segm_expsum > 0.0) & (segm_max != float("-inf"))
    segm_max = tl.where(valid_segment, segm_max, float("-inf"))
    overall_max = tl.max(segm_max)
    overall_max = tl.where(overall_max > float("-inf"), overall_max, 0.0)

    segment_scale = tl.where(valid_segment, tl.exp(segm_max - overall_max), 0.0)
    overall_expsum = tl.sum(segm_expsum * segment_scale)

    segm_output_offset = (
        query_token_idx.to(tl.int64)
        * (NUM_QUERY_HEADS * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
        + query_head_idx * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
        + tl.arange(0, NUM_SEGMENTS_PER_SEQ)[:, None] * HEAD_SIZE_PADDED
        + tl.arange(0, HEAD_SIZE_PADDED)[None, :]
    )
    segm_output = tl.load(
        segm_output_ptr + segm_output_offset,
        mask=segm_mask[:, None] & dim_mask[None, :],
        other=0.0,
    )
    acc_sum = tl.sum(segm_output * segment_scale[:, None], axis=0)
    acc = tl.where(overall_expsum == 0.0, 0.0, acc_sum / overall_expsum)

    output_offset = (
        query_token_idx.to(tl.int64) * output_stride_0
        + query_head_idx.to(tl.int64) * output_stride_1
        + tl.arange(0, HEAD_SIZE_PADDED)
    )
    tl.store(
        output_ptr + output_offset,
        acc.to(output_ptr.dtype.element_ty),
        mask=dim_mask,
    )


def _resolve_tensor_max_smem_bytes(t: torch.Tensor) -> int | None:
    return _device_max_shared_mem_bytes(t.device.index or 0) if t.is_cuda else None


def triton_dual_plane_tree_attention(
    q: torch.Tensor,
    k_tree: torch.Tensor,
    v_tree: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    out: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    ancestor_masks: torch.Tensor,
    max_query_len: int,
    softmax_scale: float,
    softcap: float = 0.0,
    sliding_window: tuple[int, int] = (-1, -1),
    seq_threshold_3D: int | None = None,
    num_par_softmax_segments: int | None = None,
    softmax_segm_output: torch.Tensor | None = None,
    softmax_segm_max: torch.Tensor | None = None,
    softmax_segm_expsum: torch.Tensor | None = None,
) -> None:
    """Launch the Dual-Plane tree verification attention kernel."""
    num_reqs_padded = seq_lens.shape[0]
    num_q_heads = q.shape[1]
    num_kv_heads = k_tree.shape[1]
    head_dim = q.shape[2]
    block_size_kv_page = key_cache.shape[1]
    max_tree_nodes = ancestor_masks.shape[1]

    gqa_ratio, gqa_p, head_dim_p, block_q, block_m = _tree_attn_tile_geometry(
        num_q_heads, num_kv_heads, head_dim
    )
    max_smem = _resolve_tensor_max_smem_bytes(q)
    smem_cfg = _select_tree_attn_tile_and_stages(
        block_m, head_dim_p, q.element_size(), max_smem
    )
    if smem_cfg is None:
        raise ValueError(
            "Triton dual-plane tree attention geometry "
            f"(num_q_heads={num_q_heads}, num_kv_heads={num_kv_heads}, "
            f"head_dim={head_dim}, block_m={block_m}, "
            f"elem_bytes={q.element_size()}) exceeds the device shared-memory "
            f"budget ({max_smem} B)."
        )
    block_kv, launch_num_stages = smem_cfg
    num_q_blks = triton.cdiv(max_query_len, block_q)
    win_left = sliding_window[0]

    use_3d = (
        not envs.VLLM_BATCH_INVARIANT
        and seq_threshold_3D is not None
        and num_par_softmax_segments is not None
        and num_par_softmax_segments > 1
        and softmax_segm_output is not None
        and softmax_segm_max is not None
        and softmax_segm_expsum is not None
        and triton.cdiv(q.shape[0], block_q) <= seq_threshold_3D
        and q.shape[0]
        <= tree_3d_token_cap(
            seq_threshold_3D,
            num_kv_heads,
            num_q_heads,
            head_dim_p,
            num_par_softmax_segments,
        )
        and q.shape[0] <= softmax_segm_output.shape[0]
        and q.shape[0] <= softmax_segm_max.shape[0]
        and q.shape[0] <= softmax_segm_expsum.shape[0]
        and head_dim_p <= softmax_segm_output.shape[-1]
    )
    num_segments = num_par_softmax_segments if use_3d else 1
    assert num_segments is not None
    flat_q_grid = not use_3d and num_q_blks > 4
    if flat_q_grid:
        total_num_q_blocks = q.shape[0] // block_q + num_reqs_padded
        grid = (total_num_q_blocks, num_kv_heads, 1)
    else:
        grid = (num_kv_heads * num_q_blks, num_segments, num_reqs_padded)

    min_tiles_per_seg = max(1, MIN_TREE_3D_SPLIT_KV_TOKENS // block_kv)
    use_sliding_window = win_left >= 0
    launch_kwargs: dict[str, int] = {}
    if launch_num_stages is not None:
        launch_kwargs["num_stages"] = launch_num_stages

    _triton_dual_plane_tree_attn_kernel[grid](
        q,
        q.stride(0),
        q.stride(1),
        k_tree,
        k_tree.stride(0),
        k_tree.stride(1),
        v_tree,
        v_tree.stride(0),
        v_tree.stride(1),
        key_cache,
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        value_cache,
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        out,
        out.stride(0),
        out.stride(1),
        softmax_segm_output if use_3d else None,
        softmax_segm_max if use_3d else None,
        softmax_segm_expsum if use_3d else None,
        block_table,
        block_table.stride(0),
        query_start_loc,
        seq_lens,
        ancestor_masks,
        ancestor_masks.stride(0),
        softmax_scale,
        float(softcap),
        int(win_left),
        num_reqs_padded,
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        GQA_RATIO=gqa_ratio,
        GQA_P=gqa_p,
        BLOCK_SIZE_KV_PAGE=block_size_kv_page,
        HEAD_DIM=head_dim,
        HEAD_DIM_P=head_dim_p,
        MAX_TREE_NODES=max_tree_nodes,
        BLOCK_Q=block_q,
        BLOCK_M=block_m,
        BLOCK_KV=block_kv,
        MIN_TILES_PER_SEG=min_tiles_per_seg,
        USE_SOFTCAP=softcap > 0.0,
        USE_SLIDING_WINDOW=use_sliding_window,
        IS_3D=use_3d,
        NUM_SEGMENTS=num_segments,
        FLAT_Q_GRID=flat_q_grid,
        **launch_kwargs,
    )
    if use_3d:
        reduce_segments[(q.shape[0], num_q_heads)](
            output_ptr=out,
            segm_output_ptr=softmax_segm_output,
            segm_max_ptr=softmax_segm_max,
            segm_expsum_ptr=softmax_segm_expsum,
            seq_lens_ptr=seq_lens,
            query_start_len_ptr=query_start_loc,
            num_seqs=num_reqs_padded,
            sliding_window=int(win_left),
            output_stride_0=out.stride(0),
            output_stride_1=out.stride(1),
            NUM_QUERY_HEADS=num_q_heads,
            TILE_SIZE=block_kv,
            MIN_TILES_PER_SEG=min_tiles_per_seg,
            HEAD_SIZE=head_dim,
            HEAD_SIZE_PADDED=head_dim_p,
            BLOCK_Q=block_q,
            NUM_SEGMENTS_PER_SEQ=num_segments,
            USE_SLIDING_WINDOW=use_sliding_window,
        )


@triton.jit
def _commit_accepted_tree_kv_kernel(
    k_tree_ptr,  # [num_tokens, num_kv_heads, head_dim]
    kt_stride_t,
    kt_stride_h,
    v_tree_ptr,  # [num_tokens, num_kv_heads, head_dim]
    vt_stride_t,
    vt_stride_h,
    k_cache_ptr,  # [num_blocks, block_size, num_kv_heads, head_dim]
    kc_stride_b,
    kc_stride_s,
    kc_stride_h,
    v_cache_ptr,  # [num_blocks, block_size, num_kv_heads, head_dim]
    vc_stride_b,
    vc_stride_s,
    vc_stride_h,
    block_table_ptr,  # [num_reqs_padded, max_blocks] int32
    bt_stride_r,
    qsl_ptr,  # [num_reqs_padded + 1] int32
    seq_lens_ptr,  # [num_reqs_padded] int32
    path_ptr,  # [num_reqs, max_path_len] int32
    path_stride_r,
    path_len_ptr,  # [num_reqs] int32
    BLOCK_SIZE_KV_PAGE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_P: tl.constexpr,
):
    """Commit ONLY the accepted root-to-leaf path from scratch KV into paged cache."""
    b = tl.program_id(0)
    step = tl.program_id(1)
    h_kv = tl.program_id(2).to(tl.int64)

    acc_len = tl.load(path_len_ptr + b).to(tl.int32)
    if step >= acc_len:
        return

    bos = tl.load(qsl_ptr + b).to(tl.int32)
    eos = tl.load(qsl_ptr + b + 1).to(tl.int32)
    qlen = eos - bos
    if qlen <= 0:
        return
    seq_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    prefix_len = tl.maximum(seq_len - qlen, 0)

    node_u = tl.load(path_ptr + b * path_stride_r + step).to(tl.int32)
    if node_u < 0 or node_u >= qlen:
        return
    src_tok = (bos + node_u).to(tl.int64)
    dst_pos = prefix_len + step
    blk_idx = dst_pos // BLOCK_SIZE_KV_PAGE
    blk_off = (dst_pos % BLOCK_SIZE_KV_PAGE).to(tl.int64)
    phys_blk = tl.load(block_table_ptr + b * bt_stride_r + blk_idx).to(tl.int64)
    if phys_blk < 0:
        return

    d_offs = tl.arange(0, HEAD_DIM_P)
    d_mask = d_offs < HEAD_DIM

    k_val = tl.load(
        k_tree_ptr + src_tok * kt_stride_t + h_kv * kt_stride_h + d_offs,
        mask=d_mask,
        other=0.0,
    )
    v_val = tl.load(
        v_tree_ptr + src_tok * vt_stride_t + h_kv * vt_stride_h + d_offs,
        mask=d_mask,
        other=0.0,
    )
    tl.store(
        k_cache_ptr
        + phys_blk * kc_stride_b
        + blk_off * kc_stride_s
        + h_kv * kc_stride_h
        + d_offs,
        k_val.to(k_cache_ptr.dtype.element_ty),
        mask=d_mask,
    )
    tl.store(
        v_cache_ptr
        + phys_blk * vc_stride_b
        + blk_off * vc_stride_s
        + h_kv * vc_stride_h
        + d_offs,
        v_val.to(v_cache_ptr.dtype.element_ty),
        mask=d_mask,
    )


def commit_accepted_tree_kv(
    k_tree: torch.Tensor,
    v_tree: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    accepted_path: torch.Tensor,
    accepted_path_len: torch.Tensor,
) -> None:
    """Scatter ONLY accepted tree path K/V into contiguous logical paged KV slots."""
    num_reqs = accepted_path.shape[0]
    max_path_len = accepted_path.shape[1]
    num_kv_heads = k_tree.shape[1]
    head_dim = k_tree.shape[2]
    block_size_kv_page = key_cache.shape[1]

    grid = (num_reqs, max_path_len, num_kv_heads)
    _commit_accepted_tree_kv_kernel[grid](
        k_tree,
        k_tree.stride(0),
        k_tree.stride(1),
        v_tree,
        v_tree.stride(0),
        v_tree.stride(1),
        key_cache,
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        value_cache,
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        block_table,
        block_table.stride(0),
        query_start_loc,
        seq_lens,
        accepted_path,
        accepted_path.stride(0),
        accepted_path_len,
        BLOCK_SIZE_KV_PAGE=block_size_kv_page,
        HEAD_DIM=head_dim,
        HEAD_DIM_P=max(16, triton.next_power_of_2(head_dim)),
    )


@triton.jit(do_not_specialize=["num_layers"])
def _commit_accepted_tree_kv_batched_kernel(
    k_tree_ref,  # dtype-only reference for k_tree/v_tree element type
    k_cache_ref,  # dtype-only reference for k_cache/v_cache element type
    k_tree_ptrs,  # [num_layers] int64
    v_tree_ptrs,  # [num_layers] int64
    k_cache_ptrs,  # [num_layers] int64
    v_cache_ptrs,  # [num_layers] int64
    num_layers,
    kt_stride_t,
    kt_stride_h,
    vt_stride_t,
    vt_stride_h,
    kc_stride_b,
    kc_stride_s,
    kc_stride_h,
    vc_stride_b,
    vc_stride_s,
    vc_stride_h,
    block_table_ptr,  # [num_reqs_padded, max_blocks] int32
    bt_stride_r,
    qsl_ptr,  # [num_reqs_padded + 1] int32
    seq_lens_ptr,  # [num_reqs_padded] int32
    path_ptr,  # [num_reqs, max_path_len] int32
    path_stride_r,
    path_len_ptr,  # [num_reqs] int32
    BLOCK_SIZE_KV_PAGE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_P: tl.constexpr,
):
    """Commit accepted tree path K/V across a homogeneous layer group in 1 launch."""
    pid0 = tl.program_id(0)
    b = pid0 // num_layers
    layer_idx = pid0 - b * num_layers
    step = tl.program_id(1)
    h_kv = tl.program_id(2).to(tl.int64)

    acc_len = tl.load(path_len_ptr + b).to(tl.int32)
    if step >= acc_len:
        return

    bos = tl.load(qsl_ptr + b).to(tl.int32)
    eos = tl.load(qsl_ptr + b + 1).to(tl.int32)
    qlen = eos - bos
    if qlen <= 0:
        return
    seq_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    prefix_len = tl.maximum(seq_len - qlen, 0)

    node_u = tl.load(path_ptr + b * path_stride_r + step).to(tl.int32)
    if node_u < 0 or node_u >= qlen:
        return
    src_tok = (bos + node_u).to(tl.int64)
    dst_pos = prefix_len + step
    blk_idx = dst_pos // BLOCK_SIZE_KV_PAGE
    blk_off = (dst_pos % BLOCK_SIZE_KV_PAGE).to(tl.int64)
    phys_blk = tl.load(block_table_ptr + b * bt_stride_r + blk_idx).to(tl.int64)
    if phys_blk < 0:
        return

    k_tree_ptr = tl.load(k_tree_ptrs + layer_idx).to(
        tl.pointer_type(k_tree_ref.dtype.element_ty)
    )
    v_tree_ptr = tl.load(v_tree_ptrs + layer_idx).to(
        tl.pointer_type(k_tree_ref.dtype.element_ty)
    )
    k_cache_ptr = tl.load(k_cache_ptrs + layer_idx).to(
        tl.pointer_type(k_cache_ref.dtype.element_ty)
    )
    v_cache_ptr = tl.load(v_cache_ptrs + layer_idx).to(
        tl.pointer_type(k_cache_ref.dtype.element_ty)
    )

    d_offs = tl.arange(0, HEAD_DIM_P)
    d_mask = d_offs < HEAD_DIM

    k_val = tl.load(
        k_tree_ptr + src_tok * kt_stride_t + h_kv * kt_stride_h + d_offs,
        mask=d_mask,
        other=0.0,
    )
    v_val = tl.load(
        v_tree_ptr + src_tok * vt_stride_t + h_kv * vt_stride_h + d_offs,
        mask=d_mask,
        other=0.0,
    )
    tl.store(
        k_cache_ptr
        + phys_blk * kc_stride_b
        + blk_off * kc_stride_s
        + h_kv * kc_stride_h
        + d_offs,
        k_val.to(k_cache_ptr.dtype.element_ty),
        mask=d_mask,
    )
    tl.store(
        v_cache_ptr
        + phys_blk * vc_stride_b
        + blk_off * vc_stride_s
        + h_kv * vc_stride_h
        + d_offs,
        v_val.to(v_cache_ptr.dtype.element_ty),
        mask=d_mask,
    )


def commit_accepted_tree_kv_batched(
    k_tree_ref: torch.Tensor,
    v_tree_ref: torch.Tensor,
    key_cache_ref: torch.Tensor,
    value_cache_ref: torch.Tensor,
    ptr_table: torch.Tensor,  # [4, L] int64: (k_tree, v_tree, k_cache, v_cache)
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    accepted_path: torch.Tensor,
    accepted_path_len: torch.Tensor,
) -> None:
    """Scatter accepted tree path K/V across homogeneous layers in one launch."""
    num_reqs = accepted_path.shape[0]
    max_path_len = accepted_path.shape[1]
    num_layers = ptr_table.shape[1]
    if num_reqs <= 0 or max_path_len <= 0 or num_layers <= 0:
        return
    num_kv_heads = k_tree_ref.shape[1]
    head_dim = k_tree_ref.shape[2]
    block_size_kv_page = key_cache_ref.shape[1]

    grid = (num_reqs * num_layers, max_path_len, num_kv_heads)
    _commit_accepted_tree_kv_batched_kernel[grid](
        k_tree_ref,
        key_cache_ref,
        ptr_table[0],
        ptr_table[1],
        ptr_table[2],
        ptr_table[3],
        num_layers,
        k_tree_ref.stride(0),
        k_tree_ref.stride(1),
        v_tree_ref.stride(0),
        v_tree_ref.stride(1),
        key_cache_ref.stride(0),
        key_cache_ref.stride(1),
        key_cache_ref.stride(2),
        value_cache_ref.stride(0),
        value_cache_ref.stride(1),
        value_cache_ref.stride(2),
        block_table,
        block_table.stride(0),
        query_start_loc,
        seq_lens,
        accepted_path,
        accepted_path.stride(0),
        accepted_path_len,
        BLOCK_SIZE_KV_PAGE=block_size_kv_page,
        HEAD_DIM=head_dim,
        HEAD_DIM_P=max(16, triton.next_power_of_2(head_dim)),
    )


def allocate_tree_3d_softmax_scratch(
    *,
    vllm_config: VllmConfig,
    num_heads_q: int,
    num_heads_kv: int,
    headdim: int,
    device: torch.device,
    decode_cudagraph_enabled: bool,
) -> tuple[int, int, int, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate persistent 3D split-KV softmax scratch sized for tree verification."""
    seq_threshold_3d = MIN_TREE_LAUNCH_GRID_SIZE_2D // num_heads_kv
    if decode_cudagraph_enabled:
        capture_sizes = vllm_config.compilation_config.cudagraph_capture_sizes
        assert capture_sizes, "CUDA Graphs enabled but no capture sizes specified."
        seq_threshold_3d = min(
            capture_sizes,
            key=lambda x: abs(x - seq_threshold_3d),
        )

    num_par_softmax_segments = NUM_TREE_PAR_SOFTMAX_SEGMENTS
    max_seqs_64_segments = 0
    if current_platform.is_cuda() and current_platform.is_device_capability((12, 0)):
        max_seqs_64_segments = (current_platform.num_compute_units() - 1) // (
            NUM_TREE_PAR_SOFTMAX_SEGMENTS * num_heads_kv
        )
    elif current_platform.is_rocm():
        from vllm.platforms.rocm import get_cdna_version

        if get_cdna_version() == 3:
            max_seqs_64_segments = (2 * current_platform.num_compute_units() - 1) // (
                NUM_TREE_PAR_SOFTMAX_SEGMENTS * num_heads_kv
            )

    headdim_padded = max(16, next_power_of_2(headdim))
    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    assert speculative_config.tree_num_drafts is not None
    tree_qlen = 1 + int(speculative_config.tree_num_drafts)
    cap = tree_3d_token_cap(
        seq_threshold_3d,
        num_heads_kv,
        num_heads_q,
        headdim_padded,
    )
    max_num_seqs_3d = min(seq_threshold_3d, vllm_config.scheduler_config.max_num_seqs)
    max_num_tokens_3d = max(
        max_num_seqs_3d,
        min(vllm_config.scheduler_config.max_num_seqs * tree_qlen, cap),
    )
    if max_seqs_64_segments > 0:
        num_par_softmax_segments = 64
        max_num_tokens_3d = max(
            min(max_seqs_64_segments, max_num_seqs_3d),
            cdiv(
                max_num_tokens_3d,
                num_par_softmax_segments // NUM_TREE_PAR_SOFTMAX_SEGMENTS,
            ),
        )
    softmax_segm_output = torch.empty(
        (max_num_tokens_3d, num_heads_q, num_par_softmax_segments, headdim_padded),
        dtype=torch.float32,
        device=device,
    )
    softmax_segm_max = torch.empty(
        (max_num_tokens_3d, num_heads_q, num_par_softmax_segments),
        dtype=torch.float32,
        device=device,
    )
    softmax_segm_expsum = torch.empty(
        (max_num_tokens_3d, num_heads_q, num_par_softmax_segments),
        dtype=torch.float32,
        device=device,
    )
    return (
        seq_threshold_3d,
        num_par_softmax_segments,
        max_seqs_64_segments,
        softmax_segm_output,
        softmax_segm_max,
        softmax_segm_expsum,
    )


def select_tree_3d_softmax_views(
    *,
    num_heads_q: int,
    num_actual_tokens: int,
    num_seqs: int,
    num_par_softmax_segments: int,
    max_seqs_64_segments: int,
    softmax_segm_output: torch.Tensor,
    softmax_segm_max: torch.Tensor,
    softmax_segm_expsum: torch.Tensor,
) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select 64- or 16-segment views over persistent 3D tree softmax scratch."""
    if max_seqs_64_segments > 0 and (
        max_seqs_64_segments < num_seqs or softmax_segm_max.shape[0] < num_actual_tokens
    ):
        segments = NUM_TREE_PAR_SOFTMAX_SEGMENTS
        return (
            segments,
            softmax_segm_output.view(
                -1, num_heads_q, segments, softmax_segm_output.shape[-1]
            ),
            softmax_segm_max.view(-1, num_heads_q, segments),
            softmax_segm_expsum.view(-1, num_heads_q, segments),
        )
    return (
        num_par_softmax_segments,
        softmax_segm_output,
        softmax_segm_max,
        softmax_segm_expsum,
    )


class DualPlaneTreeVerifyMixin:
    """Shared Dual-Plane Triton tree-verify, scratch, and commit hooks."""

    num_heads: int
    num_kv_heads: int
    head_size: int
    scale: float
    logits_soft_cap: float | None
    sliding_window: tuple[int, int]
    attn_type: AttentionType
    kv_cache_dtype: str
    kv_sharing_target_layer_name: Any
    sinks: torch.Tensor | None
    alibi_slopes: torch.Tensor | None

    _tree_k_scratch: torch.Tensor | None = None
    _tree_v_scratch: torch.Tensor | None = None
    _tree_key_cache_ref: torch.Tensor | None = None
    _tree_value_cache_ref: torch.Tensor | None = None

    def _extra_tree_verify_unsupported_reasons(
        self, layer: torch.nn.Module
    ) -> tuple[tuple[bool, str], ...]:
        return ()

    def validate_spec_tree_verify(
        self,
        layer: torch.nn.Module,
        model_dtype: torch.dtype,
        *,
        is_mm_prefix_lm: bool = False,
    ) -> None:
        """Fail-closed capability check for speculative tree verification."""
        expected_cache = "float16" if model_dtype == torch.float16 else "bfloat16"
        checks: tuple[tuple[bool, str], ...] = (
            (self.attn_type != AttentionType.DECODER, f"attn_type={self.attn_type}"),
            (
                is_quantized_kv_cache(self.kv_cache_dtype),
                f"quantized kv_cache_dtype={self.kv_cache_dtype!r}",
            ),
            (
                model_dtype not in (torch.float16, torch.bfloat16),
                f"model_dtype={model_dtype}",
            ),
            (
                self.kv_cache_dtype not in ("auto", expected_cache),
                f"kv_cache_dtype={self.kv_cache_dtype!r} != {expected_cache}",
            ),
            (
                self.kv_sharing_target_layer_name is not None
                or layer.kv_sharing_target_layer_name is not None,
                "KV-sharing attention layers",
            ),
            (
                is_mm_prefix_lm and bool(layer.use_mm_prefix),
                "use_mm_prefix (bidirectional multimodal prefix attention)",
            ),
            (self.sinks is not None, "attention sinks"),
            (self.alibi_slopes is not None, "ALiBi slopes"),
            *self._extra_tree_verify_unsupported_reasons(layer),
        )
        for bad, reason in checks:
            if bad:
                raise ValueError(
                    f"Speculative tree verification does not support {reason}."
                )

        device_idx = (
            torch.accelerator.current_device_index() if torch.cuda.is_available() else 0
        )
        max_smem = _device_max_shared_mem_bytes(device_idx)
        if (
            max_smem is not None
            and select_tree_attn_smem_config(
                self.num_heads,
                self.num_kv_heads,
                self.head_size,
                get_dtype_size(model_dtype),
                max_smem,
            )
            is None
        ):
            raise ValueError(
                "Speculative tree verification does not support geometry "
                f"(num_heads={self.num_heads}, num_kv_heads={self.num_kv_heads}, "
                f"head_size={self.head_size}, dtype={model_dtype}) within the "
                f"device shared-memory budget ({max_smem} B)."
            )

    def tree_scratch_bytes(self, max_num_tokens: int, dtype: torch.dtype) -> int:
        return (
            2
            * max_num_tokens
            * self.num_kv_heads
            * self.head_size
            * get_dtype_size(dtype)
        )

    def allocate_tree_scratch(
        self, max_num_tokens: int, dtype: torch.dtype, device: torch.device
    ) -> None:
        shape = (max_num_tokens, self.num_kv_heads, self.head_size)
        if (
            self._tree_k_scratch is not None
            and self._tree_v_scratch is not None
            and self._tree_k_scratch.shape == shape
            and self._tree_k_scratch.dtype == dtype
            and self._tree_k_scratch.device == device
        ):
            return
        self._tree_k_scratch = torch.empty(shape, dtype=dtype, device=device)
        self._tree_v_scratch = torch.empty_like(self._tree_k_scratch)

    def clear_tree_scratch(self) -> None:
        self._tree_k_scratch = self._tree_v_scratch = None
        self._tree_key_cache_ref = self._tree_value_cache_ref = None

    def tree_kv_commit_tensors(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Return `(k_tree, v_tree, key_cache, value_cache)` if bound."""
        if (
            self._tree_k_scratch is None
            or self._tree_v_scratch is None
            or self._tree_key_cache_ref is None
            or self._tree_value_cache_ref is None
        ):
            return None
        return (
            self._tree_k_scratch,
            self._tree_v_scratch,
            self._tree_key_cache_ref,
            self._tree_value_cache_ref,
        )

    def commit_accepted_tree_kv(
        self,
        block_table: torch.Tensor,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        accepted_path: torch.Tensor,
        accepted_path_len: torch.Tensor,
    ) -> None:
        tensors = self.tree_kv_commit_tensors()
        if tensors is None:
            raise RuntimeError(
                "commit_accepted_tree_kv called with uninitialized bindings."
            )
        k_tree, v_tree, key_cache, value_cache = tensors
        commit_accepted_tree_kv(
            k_tree=k_tree,
            v_tree=v_tree,
            key_cache=key_cache,
            value_cache=value_cache,
            block_table=block_table,
            query_start_loc=query_start_loc,
            seq_lens=seq_lens,
            accepted_path=accepted_path,
            accepted_path_len=accepted_path_len,
        )

    def _forward_spec_tree_verify(
        self,
        *,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: Any,
    ) -> torch.Tensor:
        assert key is not None and value is not None
        assert self._tree_k_scratch is not None and self._tree_v_scratch is not None
        num_actual_tokens = attn_metadata.num_actual_tokens
        k_act = key[:num_actual_tokens]
        v_act = value[:num_actual_tokens]
        triton_dual_plane_tree_attention(
            q=query[:num_actual_tokens],
            k_tree=k_act,
            v_tree=v_act,
            key_cache=key_cache,
            value_cache=value_cache,
            out=output[:num_actual_tokens],
            block_table=attn_metadata.block_table,
            query_start_loc=attn_metadata.query_start_loc,
            seq_lens=attn_metadata.seq_lens,
            ancestor_masks=attn_metadata.spec_tree_ancestor_masks,
            max_query_len=attn_metadata.max_query_len,
            softmax_scale=self.scale,
            softcap=float(self.logits_soft_cap or 0.0),
            sliding_window=self.sliding_window,
            seq_threshold_3D=attn_metadata.seq_threshold_3D,
            num_par_softmax_segments=attn_metadata.num_par_softmax_segments,
            softmax_segm_output=attn_metadata.softmax_segm_output,
            softmax_segm_max=attn_metadata.softmax_segm_max,
            softmax_segm_expsum=attn_metadata.softmax_segm_expsum,
        )
        self._tree_k_scratch[:num_actual_tokens].copy_(k_act)
        self._tree_v_scratch[:num_actual_tokens].copy_(v_act)
        self._tree_key_cache_ref = key_cache
        self._tree_value_cache_ref = value_cache
        return output
