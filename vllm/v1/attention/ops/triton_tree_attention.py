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

import torch

import vllm.envs as envs
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.triton_attention_helpers import (
    apply_softcap,
    resolve_seq_and_query_len,
    softmax_step,
    split_k_segment_layout,
    store_segm_reduce_scalars,
)
from vllm.v1.attention.ops.triton_unified_attention import reduce_segments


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
    return (seq_threshold_3d * num_kv_heads * 16 * 16 * 128) // max(
        1, num_q_heads * num_segments * head_dim_p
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
    if IS_3D:
        _, tiles_per_seg, act_num_seg = split_k_segment_layout(
            seq_len, NUM_SEGMENTS, 0, BLOCK_KV, False
        )
        if segm_idx >= act_num_seg:
            return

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
    anc_masks = tl.load(
        ancestor_masks_ptr + b * am_stride_r + q_offs,
        mask=q_mask & is_tree,
        other=0,
    ).to(tl.int64)

    kv_begin = 0
    node_depth = tl.zeros([BLOCK_M], dtype=tl.int32)
    node_win_min = tl.zeros([BLOCK_M], dtype=tl.int32)
    if USE_SLIDING_WINDOW:
        popc = _popcount64(anc_masks)
        node_depth = tl.where(is_tree, tl.maximum(popc - 1, 0), q_offs)
        # sliding_window == window_size - 1 (vLLM Triton convention; 0 = self-only).
        node_win_min = tl.maximum(prefix_len + node_depth - sliding_window, 0)
        kv_begin = tl.maximum(prefix_len - sliding_window, 0)

    # ------------------------------------------------------------------
    # Plane 1: Committed Paged Prefix [kv_lo, kv_hi)
    # ------------------------------------------------------------------
    if IS_3D:
        kv_lo = tl.maximum(kv_begin, segm_idx * tiles_per_seg * BLOCK_KV)
        kv_hi = tl.minimum(prefix_len, (segm_idx + 1) * tiles_per_seg * BLOCK_KV)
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
            + h_kv * kc_stride_h
            + d_offs[None, :]
        )
        v_ptrs = (
            v_cache_ptr
            + phys_blk[:, None] * vc_stride_b
            + blk_off[:, None].to(tl.int64) * vc_stride_s
            + h_kv * vc_stride_h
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
                allowed = ((anc_masks[:, None] & bit) != 0) & v_valid[None, :]
                if USE_SLIDING_WINDOW:
                    v_anc_masks = tl.load(
                        ancestor_masks_ptr + b * am_stride_r + v_offs,
                        mask=v_valid,
                        other=0,
                    ).to(tl.int64)
                    v_depth = tl.maximum(_popcount64(v_anc_masks) - 1, 0)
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

    if IS_3D:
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

    gqa_ratio = num_q_heads // num_kv_heads
    gqa_p = triton.next_power_of_2(gqa_ratio)
    head_dim_p = max(16, triton.next_power_of_2(head_dim))
    # Cap BLOCK_M at 64 (32 for head_dim >= 256) to stay spill-free at 2 CTAs/SM
    # within 64K regs/SM. Backends targeting high-GQA or MLA (where q_len * gqa
    # exceeds this tile) should plug in a warp-specialized or folded-MLA kernel
    # via AttentionImplBase's tree-verify interface.
    max_block_m = 32 if head_dim_p >= 256 else 64
    block_q = min(16, max(1, max_block_m // gqa_p))
    block_m = max(16, block_q * gqa_p)
    block_kv = 16 if head_dim_p >= 512 else (32 if head_dim_p >= 256 else 64)
    num_q_blks = triton.cdiv(max_query_len, block_q)
    win_left = sliding_window[0] if sliding_window is not None else -1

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
    )
    num_segments = num_par_softmax_segments if use_3d else 1
    assert num_segments is not None
    flat_q_grid = not use_3d and num_q_blks > 4
    if flat_q_grid:
        total_num_q_blocks = q.shape[0] // block_q + num_reqs_padded
        grid = (total_num_q_blocks, num_kv_heads, 1)
    else:
        grid = (num_kv_heads * num_q_blks, num_segments, num_reqs_padded)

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
        USE_SOFTCAP=softcap > 0.0,
        USE_SLIDING_WINDOW=win_left >= 0,
        IS_3D=use_3d,
        NUM_SEGMENTS=num_segments,
        FLAT_Q_GRID=flat_q_grid,
    )
    if use_3d:
        reduce_segments[(q.shape[0], num_q_heads)](
            output_ptr=out,
            segm_output_ptr=softmax_segm_output,
            segm_max_ptr=softmax_segm_max,
            segm_expsum_ptr=softmax_segm_expsum,
            seq_lens_ptr=seq_lens,
            num_seqs=num_reqs_padded,
            num_query_heads=num_q_heads,
            out_scale_inv=1.0,
            output_stride_0=out.stride(0),
            output_stride_1=out.stride(1),
            block_table_stride=block_table.stride(0),
            TILE_SIZE=block_kv,
            HEAD_SIZE=head_dim,
            HEAD_SIZE_PADDED=head_dim_p,
            query_start_len_ptr=query_start_loc,
            BLOCK_Q=block_q,
            NUM_SEGMENTS_PER_SEQ=num_segments,
            WINDOW_SEGMENTS=False,
            SLIDING_WINDOW=0,
            USE_FP8=False,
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
    h_kv = tl.program_id(2)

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
