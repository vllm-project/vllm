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
    BLOCK_N: tl.constexpr,
    MIN_SPLIT_TOKENS: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    IDENTITY: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64)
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
    per_split = tl.cdiv(seq, mine)
    start = per_split * split
    end = tl.minimum(start + per_split, seq)
    head = tl.arange(0, BLOCK_H)
    mask_h = head < HEADS
    d = tl.arange(0, LATENT)
    p = tl.arange(0, POS)
    lane = tl.arange(0, BLOCK_N)
    q = tl.load(
        q_ptr + head[:, None] * stride_q_head + token * stride_q_row + d[None, :],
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
    acc = tl.zeros([LATENT, BLOCK_H], dtype=tl.float32)
    if end > start:
        for first in tl.range(start, end, BLOCK_N):
            offs = first + lane
            live = offs < end
            page = first // page_rows
            within = offs - page * page_rows
            over = within >= page_rows
            block = tl.load(
                blocks_ptr
                + row * stride_blocks
                + page
                + tl.where(over, 1, 0),
                mask=live,
                other=0,
                cache_modifier=".ca",
            ).to(tl.int64)
            within = within - tl.where(over, page_rows, 0)
            base = block * stride_block + within * stride_row
            kv = tl.load(
                page_ptr + base[None, :] + d[:, None],
                mask=live[None, :],
                other=0.0,
                cache_modifier=".cg",
            )
            kpos = tl.load(
                page_ptr + base[None, :] + LATENT + p[:, None],
                mask=live[None, :],
                other=0.0,
                cache_modifier=".cg",
            )
            scales = tl.load(
                page_scale_ptr
                + (block * stride_scale_block + within * stride_scale_row)[None, :]
                + scale_offset
                + head[:, None],
                mask=live[None, :] & mask_h[:, None],
                other=0.0,
                cache_modifier=".cg",
            )
            qk = tl.dot(q, kv) * scales + tl.dot(qpos, kpos)
            qk *= sm_scale
            qk = tl.where(mask_h[:, None] & live[None, :], qk, float("-inf"))
            top = tl.maximum(tl.max(qk, 1), e_max)
            rescale = tl.exp(e_max - top)
            weights = tl.exp(qk - top[:, None])
            acc *= rescale[None, :]
            acc += tl.dot(kv, tl.trans(weights.to(kv.dtype)))
            e_sum = e_sum * rescale + tl.sum(weights, 1)
            e_max = top
        out = partial_ptr + (index * MAX_SPLITS + split) * stride_partial
        tl.store(
            out + head[None, :] * stride_partial_head + d[:, None],
            acc / e_sum[None, :],
            mask=mask_h[None, :],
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
    MIN_SPLIT_TOKENS: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    IDENTITY: tl.constexpr,
):
    head = tl.program_id(1).to(tl.int64)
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
    per_split = tl.cdiv(seq, mine)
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
    stripe = tl.arange(0, BLOCK_V)
    for first in tl.static_range(0, VALUE, BLOCK_V):
        projected = tl.dot(
            combined,
            tl.load(
                weight_ptr
                + head * stride_weight_head
                + d[:, None] * stride_weight_row
                + first
                + stripe[None, :]
            ),
        )
        tl.store(
            out_ptr
            + token[:, None] * stride_out_row
            + head * VALUE
            + first
            + stripe[None, :],
            projected.to(out_ptr.dtype.element_ty),
            mask=live[:, None],
        )
