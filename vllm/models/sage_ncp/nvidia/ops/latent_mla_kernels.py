# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels for paged latent Multi-head Latent Attention (MLA).

Purpose and Design
------------------
Each MLA cache row stores one token's ``LATENT``-wide compressed KV vector, its
``POS``-wide shared RoPE key, and ``HEADS`` float32 inverse-RMS content scales.
Storing those per-head content scales alongside the latent allows decode steps
to score absorbed queries directly in latent space without expanding cached keys,
while prefill steps expand keys and apply the identical per-head RMS reduction
before calling FlashAttention.

Public Kernels
--------------
- ``store_rows``: Writes one scheduled step's ``latent``, ``key_pos``, and
  float32 ``scales`` into paged KV cache slots (skipping negative padding slots).
- ``store_rows_with_scales``: Computes per-head float32 inverse-RMS content
  scales directly from projected key slices and writes ``latent``, ``key_pos``,
  and ``scales`` into paged KV cache slots in a single kernel launch.
- ``gather_rows``: Gathers cached ``latent`` and ``key_pos`` rows out of paged
  KV cache blocks into contiguous prefill group buffers.
- ``content_scales``: Computes per-head float32 ``rsqrt(mean(k_c^2) + eps)``
  from projected key content slices of stride ``STRIDE``.
- ``kcontent_and_pos``: Normalizes projected key content with ``gamma`` and
  writes both normalized content ``[..., :CONTENT]`` and shared RoPE key
  ``[..., CONTENT:CONTENT + POS]`` into the FlashAttention key tensor in one
  launch.
- ``decode_stage1``: Split-K absorbed latent decode attention kernel accumulating
  per-split values in latent space alongside log-sum-exp statistics.
- ``decode_combine``: Reduces active splits per request using log-sum-exp,
  projects out of latent space via ``v_absorb`` (``W_UV``), and writes the
  attention output directly.

Usage
-----
::

    content_scales[grid](k_proj, scales, rows * heads, eps, STRIDE=content, ...)
    store_rows[(rows,)](latent, key_pos, scales, page_rows, page_scales, slots, ...)
    decode_stage1[(rows, splits)](absorbed_q, query_pos, page_rows, page_scales, ...)
    decode_combine[(cdiv(rows, BLOCK_M), heads)](partials, v_absorb, seq_lens, ...)
"""

from vllm.triton_utils import tl, triton
from vllm.triton_utils import tldevice as libdevice


@triton.jit
def store_rows(
    latent_ptr,
    pos_ptr,
    scale_ptr,
    page_ptr,
    page_scale_ptr,
    slots_ptr,
    stride_block,
    stride_row,
    stride_scale_block,
    stride_scale_row,
    page_rows,
    scale_offset,
    LATENT: tl.constexpr,
    POS: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    if slot >= 0:
        block = slot // page_rows
        within = slot % page_rows
        base = block * stride_block + within * stride_row
        d = tl.arange(0, LATENT)
        tl.store(page_ptr + base + d, tl.load(latent_ptr + row * LATENT + d))
        p = tl.arange(0, POS)
        tl.store(
            page_ptr + base + LATENT + p, tl.load(pos_ptr + row * POS + p)
        )
        h = tl.arange(0, BLOCK_H)
        mask = h < HEADS
        tl.store(
            page_scale_ptr
            + block * stride_scale_block
            + within * stride_scale_row
            + scale_offset
            + h,
            tl.load(scale_ptr + row * HEADS + h, mask=mask, other=0.0),
            mask=mask,
        )


@triton.jit
def store_rows_with_scales(
    k_proj_ptr,
    latent_ptr,
    pos_ptr,
    page_ptr,
    page_scale_ptr,
    slots_ptr,
    k_row_stride,
    stride_block,
    stride_row,
    stride_scale_block,
    stride_scale_row,
    page_rows,
    scale_offset,
    eps,
    LATENT: tl.constexpr,
    POS: tl.constexpr,
    HEADS: tl.constexpr,
    CONTENT: tl.constexpr,
    HEAD_STRIDE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    CONTENT_BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    if slot >= 0:
        block = slot // page_rows
        within = slot % page_rows
        base = block * stride_block + within * stride_row
        d = tl.arange(0, LATENT)
        tl.store(page_ptr + base + d, tl.load(latent_ptr + row * LATENT + d))
        p = tl.arange(0, POS)
        tl.store(
            page_ptr + base + LATENT + p, tl.load(pos_ptr + row * POS + p)
        )
        h = tl.arange(0, BLOCK_H).to(tl.int64)
        c = tl.arange(0, CONTENT_BLOCK).to(tl.int64)
        mask_h = h < HEADS
        mask_hc = mask_h[:, None] & (c[None, :] < CONTENT)
        val = tl.load(
            k_proj_ptr + row * k_row_stride + h[:, None] * HEAD_STRIDE + c[None, :],
            mask=mask_hc,
            other=0.0,
        ).to(tl.float32)
        mean_sq = tl.sum(val * val, axis=1) / CONTENT
        scales = libdevice.rsqrt(mean_sq + eps)
        tl.store(
            page_scale_ptr
            + block * stride_scale_block
            + within * stride_scale_row
            + scale_offset
            + h,
            scales,
            mask=mask_h,
        )


@triton.jit
def gather_rows(
    page_ptr,
    block_of_row_ptr,
    offset_of_row_ptr,
    latent_ptr,
    pos_ptr,
    tokens,
    stride_block,
    stride_row,
    LATENT: tl.constexpr,
    POS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row < tokens:
        block = tl.load(block_of_row_ptr + row).to(tl.int64)
        offset = tl.load(offset_of_row_ptr + row).to(tl.int64)
        base = block * stride_block + offset * stride_row
        d = tl.arange(0, LATENT)
        tl.store(latent_ptr + row * LATENT + d, tl.load(page_ptr + base + d))
        p = tl.arange(0, POS)
        tl.store(
            pos_ptr + row * POS + p, tl.load(page_ptr + base + LATENT + p)
        )


@triton.jit
def content_scales(
    in_ptr,
    out_ptr,
    xnumel,
    eps,
    CONTENT: tl.constexpr,
    STRIDE: tl.constexpr,
    XBLOCK: tl.constexpr,
    R0_BLOCK: tl.constexpr,
):
    xoffset = tl.program_id(0).to(tl.int64) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None].to(tl.int64)
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :].to(tl.int64)
    acc = tl.full([XBLOCK, R0_BLOCK], 0.0, tl.float32)
    for r0_offset in range(0, CONTENT, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < CONTENT
        val = tl.load(
            in_ptr + (r0_index + STRIDE * xindex),
            r0_mask & xmask,
            eviction_policy="evict_last",
            other=0.0,
        ).to(tl.float32)
        acc = tl.where(r0_mask & xmask, acc + val * val, acc)
    mean_sq = tl.sum(acc, 1)[:, None] / CONTENT
    tl.store(out_ptr + xindex, libdevice.rsqrt(mean_sq + eps), xmask)


@triton.jit
def kcontent_and_pos(
    in_ptr,
    gamma_ptr,
    pos_ptr,
    out_ptr,
    xnumel,
    pos_row_stride,
    eps,
    HEADS: tl.constexpr,
    CONTENT: tl.constexpr,
    POS: tl.constexpr,
    IN_STRIDE: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    XBLOCK: tl.constexpr,
    R0_BLOCK: tl.constexpr,
    POS_BLOCK: tl.constexpr,
):
    xoffset = tl.program_id(0).to(tl.int64) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None].to(tl.int64)
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :].to(tl.int64)
    acc = tl.full([XBLOCK, R0_BLOCK], 0.0, tl.float32)
    for r0_offset in range(0, CONTENT, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < CONTENT
        val = tl.load(
            in_ptr + (r0_index + IN_STRIDE * xindex),
            r0_mask & xmask,
            eviction_policy="evict_last",
            other=0.0,
        ).to(tl.float32)
        acc = tl.where(r0_mask & xmask, acc + val * val, acc)
    inv = libdevice.rsqrt(tl.sum(acc, 1)[:, None] / CONTENT + eps)
    for r0_offset in range(0, CONTENT, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < CONTENT
        val = tl.load(
            in_ptr + (r0_index + IN_STRIDE * xindex),
            r0_mask & xmask,
            eviction_policy="evict_first",
            other=0.0,
        ).to(tl.float32)
        gamma = tl.load(
            gamma_ptr + r0_index,
            r0_mask,
            eviction_policy="evict_last",
            other=0.0,
        ).to(tl.float32)
        tl.store(
            out_ptr + (r0_index + OUT_STRIDE * xindex),
            (val * inv * gamma).to(out_ptr.dtype.element_ty),
            r0_mask & xmask,
        )
    token = xindex // HEADS
    p_index = tl.arange(0, POS_BLOCK)[None, :].to(tl.int64)
    p_mask = (p_index < POS) & xmask
    pos_val = tl.load(
        pos_ptr + token * pos_row_stride + p_index, mask=p_mask, other=0.0
    )
    tl.store(
        out_ptr + CONTENT + p_index + OUT_STRIDE * xindex,
        pos_val,
        mask=p_mask,
    )


@triton.jit
def decode_stage1(
    q_ptr,
    qpos_ptr,
    page_ptr,
    page_scale_ptr,
    blocks_ptr,
    seq_ptr,
    batch_rows_ptr,
    token_rows_ptr,
    partial_ptr,
    stride_q_head,
    stride_q_row,
    stride_qpos_row,
    stride_qpos_head,
    stride_block,
    stride_row,
    stride_scale_block,
    stride_scale_row,
    stride_blocks,
    stride_partial,
    stride_partial_head,
    sm_scale,
    scale_offset,
    page_rows,
    LATENT: tl.constexpr,
    POS: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    H_GROUPS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MIN_SPLIT_TOKENS: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    IDENTITY: tl.constexpr,
    PAGE_ALIGNED: tl.constexpr,
):
    pid0 = tl.program_id(0).to(tl.int64)
    index = pid0 // H_GROUPS
    hg = pid0 % H_GROUPS
    split = tl.program_id(1).to(tl.int64)
    if IDENTITY:
        row = index
        token = index
    else:
        row = tl.load(batch_rows_ptr + index).to(tl.int64)
        token = tl.load(token_rows_ptr + index).to(tl.int64)
    seq = tl.load(seq_ptr + row)
    mine = tl.minimum(tl.cdiv(seq, MIN_SPLIT_TOKENS), MAX_SPLITS)
    if split >= mine:
        return
    per_split = tl.cdiv(tl.cdiv(seq, mine), BLOCK_N) * BLOCK_N
    start = per_split * split
    end = tl.minimum(start + per_split, seq)
    head = hg * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = head < HEADS
    d = tl.arange(0, LATENT)
    p = tl.arange(0, POS)
    lane = tl.arange(0, BLOCK_N).to(tl.int64)
    q = tl.load(
        q_ptr + head[:, None] * stride_q_head + index * stride_q_row + d[None, :],
        mask=mask_h[:, None],
        other=0.0,
        cache_modifier=".ca",
    )
    qpos = tl.load(
        qpos_ptr
        + token * stride_qpos_row
        + head[:, None] * stride_qpos_head
        + p[None, :],
        mask=mask_h[:, None],
        other=0.0,
        cache_modifier=".ca",
    )
    e_max = tl.zeros([BLOCK_H], dtype=tl.float32) - float("inf")
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, LATENT], dtype=tl.float32)
    if end > start:
        for first in tl.range(start, end, BLOCK_N):
            offs = first + lane
            live = offs < end
            page = first // page_rows
            if PAGE_ALIGNED:
                within_base = first - page * page_rows
                block = tl.load(
                    blocks_ptr + row * stride_blocks + page,
                    cache_modifier=".ca",
                ).to(tl.int64)
                row_base = (
                    page_ptr
                    + block * stride_block
                    + (within_base + lane[:, None]) * stride_row
                )
                scale_base = (
                    page_scale_ptr
                    + block * stride_scale_block
                    + (within_base + lane[:, None]) * stride_scale_row
                    + scale_offset
                )
            else:
                page_vec = offs // page_rows
                within = offs - page_vec * page_rows
                block = tl.load(
                    blocks_ptr + row * stride_blocks + page_vec,
                    mask=live,
                    other=0,
                    cache_modifier=".ca",
                ).to(tl.int64)
                row_base = page_ptr + (
                    block * stride_block + within * stride_row
                )[:, None]
                scale_base = (
                    page_scale_ptr
                    + (block * stride_scale_block + within * stride_scale_row)[
                        :, None
                    ]
                    + scale_offset
                )
            kv_t = tl.load(
                row_base + d[None, :],
                mask=live[:, None],
                other=0.0,
                cache_modifier=".cg",
            )
            kpos_t = tl.load(
                row_base + LATENT + p[None, :],
                mask=live[:, None],
                other=0.0,
                cache_modifier=".cg",
            )
            scales_t = tl.load(
                scale_base + head[None, :],
                mask=live[:, None] & mask_h[None, :],
                other=0.0,
                cache_modifier=".cg",
            )
            qk = tl.dot(q, tl.trans(kv_t)) * tl.trans(scales_t) + tl.dot(
                qpos, tl.trans(kpos_t)
            )
            qk *= sm_scale
            qk = tl.where(mask_h[:, None] & live[None, :], qk, float("-inf"))
            top = tl.maximum(tl.max(qk, 1), e_max)
            rescale = tl.exp(e_max - top)
            weights = tl.exp(qk - top[:, None])
            acc = acc * rescale[:, None] + tl.dot(weights.to(kv_t.dtype), kv_t)
            e_sum = e_sum * rescale + tl.sum(weights, 1)
            e_max = top
        out = partial_ptr + (index * MAX_SPLITS + split) * stride_partial
        tl.store(
            out + head[:, None] * stride_partial_head + d[None, :],
            acc / e_sum[:, None],
            mask=mask_h[:, None],
        )
        tl.store(
            out + head * stride_partial_head + LATENT,
            e_max + tl.log(e_sum),
            mask=mask_h,
        )


@triton.jit
def decode_combine(
    partial_ptr,
    weight_ptr,
    seq_ptr,
    batch_rows_ptr,
    token_rows_ptr,
    out_ptr,
    rows,
    stride_partial,
    stride_partial_head,
    stride_weight_head,
    stride_weight_row,
    stride_out_row,
    LATENT: tl.constexpr,
    VALUE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_V: tl.constexpr,
    V_TILES: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MIN_SPLIT_TOKENS: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    IDENTITY: tl.constexpr,
):
    pid1 = tl.program_id(1).to(tl.int64)
    head = pid1 // V_TILES
    first = (pid1 % V_TILES) * BLOCK_V
    index = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    live = index < rows
    index = tl.where(live, index, 0)
    row = (
        index
        if IDENTITY
        else tl.load(batch_rows_ptr + index, mask=live, other=0).to(tl.int64)
    )
    seq = tl.load(seq_ptr + row, mask=live, other=1)
    mine = tl.maximum(tl.minimum(tl.cdiv(seq, MIN_SPLIT_TOKENS), MAX_SPLITS), 1)
    per_split = tl.cdiv(tl.cdiv(seq, mine), BLOCK_N) * BLOCK_N
    d = tl.arange(0, LATENT)
    e_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    e_sum = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, LATENT], dtype=tl.float32)
    for split in range(tl.max(mine)):
        start = per_split * split
        take = live & (split < mine) & (tl.minimum(start + per_split, seq) > start)
        base = (
            partial_ptr
            + (index * MAX_SPLITS + split) * stride_partial
            + head * stride_partial_head
        )
        value = tl.load(base[:, None] + d[None, :], mask=take[:, None], other=0.0)
        lse = tl.load(base + LATENT, mask=take, other=-float("inf"))
        top = tl.maximum(e_max, lse)
        rescale = tl.where(e_max > -float("inf"), tl.exp(e_max - top), 0.0)
        weight = tl.where(take, tl.exp(lse - top), 0.0)
        acc = acc * rescale[:, None] + value * weight[:, None]
        e_sum = e_sum * rescale + weight
        e_max = top
    total = tl.where(e_sum > 0.0, e_sum, 1.0)[:, None]
    combined = (acc / total).to(weight_ptr.dtype.element_ty)
    token = (
        index
        if IDENTITY
        else tl.load(token_rows_ptr + index, mask=live, other=0).to(tl.int64)
    )
    stripe = first + tl.arange(0, BLOCK_V)
    v_mask = stripe < VALUE
    projected = tl.dot(
        combined,
        tl.load(
            weight_ptr
            + head * stride_weight_head
            + d[:, None] * stride_weight_row
            + stripe[None, :],
            mask=v_mask[None, :],
            other=0.0,
        ),
    )
    tl.store(
        out_ptr
        + token[:, None] * stride_out_row
        + head * VALUE
        + stripe[None, :],
        projected.to(out_ptr.dtype.element_ty),
        mask=live[:, None] & v_mask[None, :],
    )


@triton.jit
def _paged_decode_split_params(
    length,
    tile_size: tl.constexpr,
    num_splits,
    base_splits,
    max_tiles_per_split,
):
    tiles = (length + tile_size - 1) // tile_size
    tps = tl.maximum((tiles + base_splits - 1) // base_splits, 4)
    tps = tl.minimum(tps, max_tiles_per_split)
    min_tps = (tiles + num_splits - 1) // num_splits
    tps = tl.maximum(tps, min_tps)
    split_size = tps * tile_size
    active = tl.where(length > 0, (length + split_size - 1) // split_size, 0)
    return split_size, active


@triton.jit(do_not_specialize=["base_splits", "max_tps", "num_splits"])
def hopper_decode_stage1(
    q_ptr,
    qpos_ptr,
    page_ptr,
    page_scale_ptr,
    blocks_ptr,
    seq_ptr,
    batch_rows_ptr,
    token_rows_ptr,
    partial_ptr,
    split_lse_ptr,
    content_desc,
    pos_desc,
    stride_q_head,
    stride_q_row,
    stride_qpos_row,
    stride_qpos_head: tl.constexpr,
    stride_block: tl.constexpr,
    stride_row: tl.constexpr,
    stride_scale_block: tl.constexpr,
    stride_scale_row: tl.constexpr,
    stride_blocks,
    page_rows: tl.constexpr,
    scale_offset: tl.constexpr,
    log2_scale: tl.constexpr,
    base_splits,
    max_tps,
    num_splits,
    USE_TMA: tl.constexpr,
    IDENTITY: tl.constexpr,
):
    split = tl.program_id(0)
    index = tl.program_id(1)
    if IDENTITY:
        row = index
        token = index
    else:
        row = tl.load(batch_rows_ptr + index)
        token = tl.load(token_rows_ptr + index)
    length = tl.load(seq_ptr + row)
    split_size, active_splits = _paged_decode_split_params(
        length, 64, num_splits, base_splits, max_tps
    )
    if split >= active_splits:
        return

    start = split * split_size
    end = tl.minimum(start + split_size, length)
    heads = tl.arange(0, 32)
    mask_h = heads < 24
    content = tl.arange(0, 512)
    position = tl.arange(0, 64)
    slots = tl.arange(0, 64)

    q_content = tl.load(
        q_ptr
        + heads[:, None].to(tl.int64) * stride_q_head
        + index.to(tl.int64) * stride_q_row
        + content[None, :],
        mask_h[:, None],
        0.0,
    )
    q_position = tl.load(
        qpos_ptr
        + token.to(tl.int64) * stride_qpos_row
        + heads[:, None] * stride_qpos_head
        + position[None, :],
        mask_h[:, None],
        0.0,
    )
    maximum = tl.full((32,), -float("inf"), tl.float32)
    denominator = tl.full((32,), 0.0, tl.float32)
    accum = tl.full((512, 32), 0.0, tl.float32)

    full_end = end - (end % 64)
    for base in range(start, full_end, 64):
        page_idx = base // page_rows
        within = base - page_idx * page_rows
        block = tl.load(blocks_ptr + row.to(tl.int64) * stride_blocks + page_idx)
        if USE_TMA:
            k_content = tl.reshape(
                content_desc.load([block, within, 0]), (64, 512)
            )
            k_position = tl.reshape(
                pos_desc.load([block, within, 512]), (64, 64)
            )
        else:
            k_row = (
                page_ptr
                + block.to(tl.int64) * stride_block
                + (within + slots[:, None]).to(tl.int64) * stride_row
            )
            k_content = tl.load(k_row + content[None, :])
            k_position = tl.load(k_row + 512 + position[None, :])
        s_ptr = (
            page_scale_ptr
            + block.to(tl.int64) * stride_scale_block
            + scale_offset
            + (within + slots[None, :]).to(tl.int64) * stride_scale_row
            + heads[:, None]
        )
        scale = tl.load(s_ptr, mask_h[:, None], 0.0)
        score = tl.dot(k_content, tl.trans(q_content))
        score = (
            tl.dot(k_position, tl.trans(q_position), score * tl.trans(scale))
            * log2_scale
        )
        next_max = tl.maximum(maximum, tl.max(score, 0))
        p = tl.exp2(score - next_max[None, :])
        correction = tl.exp2(maximum - next_max)
        denominator = denominator * correction + tl.sum(p, 0)
        accum = tl.dot(
            tl.trans(k_content), p.to(tl.bfloat16), accum * correction[None, :]
        )
        maximum = next_max

    if full_end < end:
        valid = (full_end + slots) < end
        page_idx = full_end // page_rows
        within = full_end - page_idx * page_rows
        block = tl.load(
            blocks_ptr + row.to(tl.int64) * stride_blocks + page_idx
        ).to(tl.int64)
        k_row = (
            page_ptr
            + block * stride_block
            + (within + slots[:, None]) * stride_row
        )
        k_content = tl.load(k_row + content[None, :], valid[:, None], 0.0)
        k_position = tl.load(
            k_row + 512 + position[None, :], valid[:, None], 0.0
        )
        s_ptr = (
            page_scale_ptr
            + block * stride_scale_block
            + scale_offset
            + (within + slots[None, :]) * stride_scale_row
            + heads[:, None]
        )
        scale = tl.load(s_ptr, valid[None, :] & mask_h[:, None], 0.0)
        score = tl.dot(q_content, tl.trans(k_content)) * scale
        score = (
            tl.trans(tl.dot(q_position, tl.trans(k_position), score))
            * log2_scale
        )
        score = tl.where(valid[:, None], score, -float("inf"))
        next_max = tl.maximum(maximum, tl.max(score, 0))
        p = tl.exp2(score - next_max[None, :])
        correction = tl.exp2(maximum - next_max)
        denominator = denominator * correction + tl.sum(p, 0)
        tail = tl.dot(tl.trans(p).to(tl.bfloat16), k_content)
        accum = accum * correction[None, :] + tl.trans(tail)
        maximum = next_max

    accum_out = tl.trans(accum)
    output_row = (index.to(tl.int64) * num_splits + split) * 24 + heads
    tl.store(
        partial_ptr + output_row[:, None] * 512 + content[None, :],
        accum_out,
        mask_h[:, None],
    )
    tl.store(split_lse_ptr + output_row, maximum + tl.log2(denominator), mask_h)
    tl.store(
        split_lse_ptr
        + tl.num_programs(1).to(tl.int64) * num_splits * 24
        + output_row,
        denominator,
        mask_h,
    )


@triton.jit(
    do_not_specialize=["rows", "sum_base", "base_splits", "max_tps", "num_splits"]
)
def hopper_decode_merge(
    partial_ptr,
    split_lse_ptr,
    seq_ptr,
    batch_rows_ptr,
    out_latent_ptr,
    rows,
    sum_base,
    base_splits,
    max_tps,
    num_splits,
    CHUNK: tl.constexpr,
    IDENTITY: tl.constexpr,
):
    bh = tl.program_id(0)
    index = bh // 24
    head = bh % 24
    ft = tl.program_id(1)
    feat = ft * 64 + tl.arange(0, 64)
    row = index if IDENTITY else tl.load(batch_rows_ptr + index)
    length = tl.load(seq_ptr + row)
    _, active_splits = _paged_decode_split_params(
        length, 64, num_splits, base_splits, max_tps
    )
    dst = out_latent_ptr + (head * rows + index).to(tl.int64) * 512 + feat
    if active_splits <= 0:
        tl.store(dst, tl.zeros((64,), tl.bfloat16))
        return
    if active_splits == 1:
        r0 = (index.to(tl.int64) * num_splits) * 24 + head
        s0 = tl.load(split_lse_ptr + sum_base + r0)
        v0 = tl.load(partial_ptr + r0 * 512 + feat)
        tl.store(
            dst,
            (v0 / tl.where(s0 > 0.0, s0, 1.0)).to(tl.bfloat16),
        )
        return
    offs = tl.arange(0, CHUNK)
    acc_max = -float("inf")
    acc_den = 0.0
    acc_val = tl.zeros((64,), tl.float32)
    for s0 in range(0, active_splits, CHUNK):
        sp = s0 + offs
        live = sp < active_splits
        p_row = (index.to(tl.int64) * num_splits + sp) * 24 + head
        z = tl.load(split_lse_ptr + p_row, live, -float("inf"))
        local_sum = tl.load(split_lse_ptr + sum_base + p_row, live, 0.0)
        c_max = tl.max(z, 0)
        next_max = tl.maximum(acc_max, c_max)
        pivot = tl.where(next_max == -float("inf"), 0.0, next_max)
        prev_scale = tl.where(
            acc_max == -float("inf"), 0.0, tl.exp2(acc_max - pivot)
        )
        weights = tl.exp2(z - pivot)
        vals = tl.load(
            partial_ptr + p_row[:, None] * 512 + feat[None, :],
            live[:, None],
            0.0,
        )
        sc = weights / tl.where(local_sum > 0.0, local_sum, 1.0)
        acc_val = acc_val * prev_scale + tl.sum(vals * sc[:, None], 0)
        acc_den = acc_den * prev_scale + tl.sum(weights, 0)
        acc_max = next_max
    combined = (acc_val / tl.where(acc_den > 0.0, acc_den, 1.0)).to(tl.bfloat16)
    tl.store(dst, combined)


@triton.jit
def restore_decode_value_kernel(
    latent_ptr,
    weight_ptr,
    token_rows_ptr,
    out_ptr,
    rows,
    stride_lat_head,
    stride_lat_row: tl.constexpr,
    stride_w_head: tl.constexpr,
    stride_w_row: tl.constexpr,
    stride_out_row,
    HEADS: tl.constexpr,
    RANK: tl.constexpr,
    VALUE: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    IDENTITY: tl.constexpr,
):
    head = tl.program_id(0)
    idx = tl.program_id(1) * 16 + tl.arange(0, 16)
    col = tl.program_id(2) * BN + tl.arange(0, BN)
    live = idx < rows
    k0 = tl.arange(0, BK)
    acc = tl.full((16, BN), 0.0, tl.float32)
    for tile in range(tl.cdiv(RANK, BK)):
        k = tile * BK + k0
        x = tl.load(
            latent_ptr
            + head.to(tl.int64) * stride_lat_head
            + idx.to(tl.int64)[:, None] * stride_lat_row
            + k[None, :],
            live[:, None] & (k[None, :] < RANK),
            0.0,
        )
        w = tl.load(
            weight_ptr
            + head.to(tl.int64) * stride_w_head
            + k.to(tl.int64)[:, None] * stride_w_row
            + col[None, :],
            (k[:, None] < RANK) & (col[None, :] < VALUE),
            0.0,
        )
        acc = tl.dot(x, w, acc)
    tok = (
        idx
        if IDENTITY
        else tl.load(token_rows_ptr + idx, mask=live, other=0)
    )
    tl.store(
        out_ptr
        + (tok.to(tl.int64)[:, None] * stride_out_row + head * VALUE)
        + col[None, :],
        acc.to(out_ptr.dtype.element_ty),
        live[:, None] & (col[None, :] < VALUE),
    )
