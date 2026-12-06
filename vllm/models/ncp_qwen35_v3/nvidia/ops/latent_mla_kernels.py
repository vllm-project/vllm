# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The kernels that write and read a latent MLA page.

A page row holds what the architecture stores: the 512-wide latent, the
64-wide positional key every head shares, and the 24 per-head RMS scales of
the key's content, which is the one part of a key that the up-projection
cannot absorb into a query. The decode kernel follows the shape of vLLM's own
grouped MLA decode (``vllm/v1/attention/ops/triton_decode_attention.py``):
the heads are the M of the score GEMM so a latent tile is loaded once for all
of them, the context is split across programs, and an LSE pass combines the
splits. The combine is also the output: it projects what it reduced with
`W_UV` and stores it where the layer's output wants it, so a decode core
costs three launches rather than six.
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
    """Write one step's rows into the pages their slots name.

    A slot of -1 is a row no request owns; it is skipped rather than clamped,
    so padding can never land in a page another request reads.
    """
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    if slot >= 0:
        block = slot // page_rows
        within = slot % page_rows
        base = block * stride_block + within * stride_row
        d = tl.arange(0, LATENT)
        tl.store(page_ptr + base + d, tl.load(latent_ptr + row * LATENT + d))
        p = tl.arange(0, POS)
        tl.store(page_ptr + base + LATENT + p, tl.load(pos_ptr + row * POS + p))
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
    """Read a whole attention group's context back out of its pages.

    The prefill path needs the latent of every position the group attends to,
    in order, so that the up-projection and the norm it feeds run exactly as
    they ran when the row was written.

    Every destination row carries its own page and its own offset within that
    page, so one launch covers the group however many requests it holds. The
    alternative is a launch per request per layer, which at a batch of 128 is
    a hundred and twenty-eight launches where one would do, and which leaves
    the rows of a request that joins no group holding whatever the allocator
    had.
    """
    row = tl.program_id(0).to(tl.int64)
    if row < tokens:
        block = tl.load(block_of_row_ptr + row).to(tl.int64)
        offset = tl.load(offset_of_row_ptr + row).to(tl.int64)
        base = block * stride_block + offset * stride_row
        d = tl.arange(0, LATENT)
        tl.store(latent_ptr + row * LATENT + d, tl.load(page_ptr + base + d))
        p = tl.arange(0, POS)
        tl.store(pos_ptr + row * POS + p, tl.load(page_ptr + base + LATENT + p))


@triton.jit
def content_scales(
    in_ptr0,
    out_ptr0,
    xnumel,
    eps,
    STRIDE: tl.constexpr,
    XBLOCK: tl.constexpr,
    R0_BLOCK: tl.constexpr,
):
    """The per-head RMS of a key's content, which the page stores beside it.

    The reduction is `kcontent`'s own first pass over the same memory, so a
    stored scale is the scale that kernel would have applied.
    """
    r0_numel = 192
    xoffset = tl.program_id(0).to(tl.int64) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None].to(tl.int64)
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :].to(tl.int64)
    x0 = xindex
    _tmp4 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        tmp0 = tl.load(
            in_ptr0 + (r0_index + STRIDE * x0),
            r0_mask & xmask,
            eviction_policy="evict_last",
            other=0.0,
        ).to(tl.float32)
        tmp2 = tmp0 * tmp0
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        _tmp4 = tl.where(r0_mask & xmask, _tmp4 + tmp3, _tmp4)
    tmp4 = tl.sum(_tmp4, 1)[:, None]
    tmp9 = tmp4 / 192.0
    tl.store(out_ptr0 + x0, libdevice.rsqrt(tmp9 + eps), xmask)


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
    """One decode row's attention over one split of its context, all heads.

    The content score is the absorbed one - `qa . latent` - times the key's
    own per-head scale, and the positional score is the 64-wide dot the page
    stores once per token. The value accumulation is against the same latent
    tile the score read, in the orientation the tile is already in: the tile
    is the B of the score GEMM and the A of the value GEMM, so the only thing
    transposed is the 32-wide block of weights, and the accumulator that comes
    out is `[latent, heads]`. Reading the tile twice, or transposing it, both
    cost about a fifth of the call (`opt_latent_shape.py`).
    """
    index = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1).to(tl.int64)
    if IDENTITY:
        row = index
        token = index
    else:
        row = tl.load(batch_rows_ptr + index).to(tl.int64)
        token = tl.load(token_rows_ptr + index).to(tl.int64)
    seq = tl.load(seq_ptr + row)
    # This request's own cut, from its own length: see `NCPLatentWorkspace`.
    mine = tl.minimum(tl.cdiv(seq, MIN_SPLIT_TOKENS), MAX_SPLITS)
    if split >= mine:
        # Past this row's own count. The grid is the maximum, because a grid is
        # static and a captured graph would freeze anything else, so most
        # programs of a short context land here. Returning rather than falling
        # through to the store at the end saves writing a latent vector of
        # nothing -- which at a batch of 128 and sixteen layers is a hundred
        # megabytes a step -- and keeps the division by an empty split's weight
        # out of the buffer the combine reads.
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
            # A tile is no longer than a page (`decode` sizes it so), so it
            # lies in one page or straddles two: one scalar division and a
            # select, where dividing the whole tile cost a fifth of the call.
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
    """Combine a row's splits, project with `W_UV`, and write the output.

    One program takes `BLOCK_M` rows of one head. It reduces their splits in
    the latent basis, which is what the splits are partial sums of, and then
    projects the result out of that basis a `BLOCK_V`-wide stripe at a time -
    so the stripe of `W_UV` it reads fits beside the accumulator, and the
    program stores where the layer's output wants it instead of handing a
    second layout to a copy.
    """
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
    # At least one, so that the division below is a division. A row the engine
    # padded can carry a length of zero, and while nothing it computes is ever
    # taken -- `split < mine` is false for every split -- the arithmetic still
    # runs on every lane.
    mine = tl.maximum(tl.minimum(tl.cdiv(seq, MIN_SPLIT_TOKENS), MAX_SPLITS), 1)
    per_split = tl.cdiv(seq, mine)
    d = tl.arange(0, LATENT)
    e_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    e_sum = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, LATENT], dtype=tl.float32)
    # As many splits as the longest row in this program needs, worked out from
    # the lengths on the device. A host count cannot be used here: it reaches
    # the kernel as an argument, and a captured graph freezes arguments, so the
    # count a capture saw would be the count every replay used -- which is how
    # this path came to read a quarter of a real context. Nor can it be the
    # maximum, which costs fifteen iterations of this loop for every one a
    # short context needs, and the loop body is a rescale over
    # `[BLOCK_M, LATENT]` registers.
    for split in range(tl.max(mine)):
        start = per_split * split
        # A split past a row's own count, and an empty one, contribute a zero
        # weight and leave the accumulator and its scale exactly as they were.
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
