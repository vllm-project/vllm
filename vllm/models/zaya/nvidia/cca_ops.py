# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused Compressed Convolutional Attention (ZAYA1) projection epilogue.

`cca_qkv` turns the packed `[q | k | v_current | v_delayed]` projection into
attention-ready q/k/v in one launch: the two-stage causal conv over each token
and the two before it, the q/k residuals, L2 QK-norm, partial NeoX RoPE and the
delayed value. Tokens before a request's first scheduled token read its saved
state.

Tokens follow the Mamba layout: `num_decodes` decode requests (one token each,
or delimited by `query_start_loc_d` when speculating), then the prefill requests
delimited by `query_start_loc_p`.

State, per request slot, is a ring indexed by token position:
`conv_state[slot]` is `[2 + num_spec, channels]` raw q/k inputs, the input at
position `p` in row `p % (2 + num_spec)`, and `delayed_state[slot]` is
`[1 + num_spec, delayed_dim]` delayed values, position `p`'s in row
`p % (1 + num_spec)`. A step starting at position `P` reads the inputs at
`P - 2, P - 1` and the delayed value at `P - 1`, so whatever prefix of a
speculative step was accepted, the next one finds its history without
compaction; rejected rows are overwritten later. Decode requests store every
token's input and delayed value, prefill requests their last two and last one.
"""

import torch

from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointMetadata
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

# Programmatic dependent launch: kernels start during their predecessor's tail
# and wait for it (gdc_wait) before reading their inputs
_PDL = current_platform.is_arch_support_pdl()
_LAUNCH_PDL = {"launch_pdl": True} if _PDL else {}


@triton.jit
def _search(qsl_ptr, n, x, SEARCH: tl.constexpr):
    """Index i of the segment with qsl[i] <= x < qsl[i + 1], over n segments."""
    lo = tl.zeros_like(x)
    hi = tl.zeros_like(x) + n - 1
    for _ in tl.static_range(SEARCH):
        mid = (lo + hi + 1) // 2
        go = lo < hi
        upper = tl.load(qsl_ptr + mid, mask=go, other=0) <= x
        lo = tl.where(go & upper, mid, lo)
        hi = tl.where(go & ~upper, mid - 1, hi)
    return lo


@triton.jit
def _token_request(
    t,
    num_decodes,
    num_decode_tokens,
    qsl_d_ptr,
    qsl_p_ptr,
    num_prefills,
    canvas_start,
    SPEC: tl.constexpr,
    DECODE_ROWS: tl.constexpr,
    CANVAS: tl.constexpr,
    SEARCH: tl.constexpr,
):
    """Request index, first token and anchor of each token's request.

    Canvas tokens (from `canvas_start`, CANVAS per request) belong to the
    request whose anchor they follow: a decode's first token, a prefill
    chunk's last.
    """
    is_canvas = t < 0
    canvas_req = t
    if CANVAS:
        is_canvas = t >= canvas_start
        canvas_req = (t - canvas_start) // CANVAS
    is_decode = tl.where(is_canvas, canvas_req < num_decodes, t < num_decode_tokens)
    if SPEC and DECODE_ROWS == 0:
        d_req = _search(qsl_d_ptr, num_decodes, t, SEARCH)
        d_req = tl.where(is_canvas, canvas_req, d_req)
        d_start = tl.load(qsl_d_ptr + d_req, mask=is_decode, other=0)
    else:
        # Decode requests of DECODE_ROWS tokens each
        d_req = tl.where(is_canvas, canvas_req, t // DECODE_ROWS)
        d_start = d_req * DECODE_ROWS
    p_req = tl.zeros_like(t)
    if num_prefills > 0:
        p_req = _search(qsl_p_ptr, num_prefills, t - num_decode_tokens, SEARCH)
    p_req = tl.where(is_canvas, canvas_req - num_decodes, p_req)
    p_start = tl.load(qsl_p_ptr + p_req, mask=~is_decode, other=0) + num_decode_tokens
    req = tl.where(is_decode, d_req, num_decodes + p_req)
    start = tl.where(is_decode, d_start, p_start)
    anchor = start
    if CANVAS:
        p_end = tl.load(qsl_p_ptr + p_req + 1, mask=~is_decode, other=1)
        anchor = tl.where(is_decode, start, p_end + num_decode_tokens - 1)
    return req, start, anchor, is_decode, is_canvas


@triton.jit
def _prev_rows(
    proj_ptr,
    stride_proj,
    state_ptr,
    src,
    start,
    start_pos,
    has_hist,
    cols,
    mask_t,
    STATE_W: tl.constexpr,
    CHANNELS: tl.constexpr,
):
    """Projection rows `src`: from the batch, else from the saved history.

    `state_ptr` points at each token's request slot, whose first token is at
    position `start_pos`.
    """
    in_batch = src >= start
    x = tl.load(
        proj_ptr + src.to(tl.int64)[:, None] * stride_proj + cols[None, :],
        mask=(mask_t & in_batch)[:, None],
        other=0.0,
    )
    ring = (start_pos + STATE_W - (start - src)) % STATE_W
    h = tl.load(
        state_ptr + ring[:, None] * CHANNELS + cols[None, :],
        mask=(mask_t & ~in_batch & has_hist)[:, None],
        other=0.0,
    )
    return tl.where(in_batch[:, None], x.to(tl.float32), h.to(tl.float32))


@triton.jit
def _residual_cols(
    row_ptr,
    x0,
    mask_t,
    head,
    cols,
    NUM_Q: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BLOCK_T: tl.constexpr,
    N: tl.constexpr,
):
    """Q heads: (q + k) / 2; kv heads: mean over their group of (q + k) / 2.

    `x0` is the head's own input (its q or k), which the conv has loaded.
    """
    m = mask_t[:, None]
    if head < NUM_Q:
        k_off = (NUM_Q + head // GROUP) * D
        k = tl.load(row_ptr + k_off + cols[None, :], mask=m).to(tl.float32)
        return 0.5 * (x0 + k)
    acc = tl.zeros([BLOCK_T, N], tl.float32)
    for g in tl.static_range(GROUP):
        q_off = ((head - NUM_Q) * GROUP + g) * D
        acc += tl.load(row_ptr + q_off + cols[None, :], mask=m).to(tl.float32)
    return 0.5 * (acc / GROUP + x0)


@triton.jit
def _store_kv_cache(
    cache_ptr,
    scale_ptr,
    slot,
    cols,
    x,
    mask,
    stride_block,
    stride_pos,
    stride_head,
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Store `x[t, c]`, columns `c` over heads of `D`, at the paged cache's `slot[t]`
    (quantizing with `scale` for an FP8 cache)."""
    cache_dtype = cache_ptr.dtype.element_ty
    if cache_dtype == tl.float8e4nv:
        x = x.to(tl.float32) / tl.load(scale_ptr)
    address = ((slot // BLOCK_SIZE) * stride_block + (slot % BLOCK_SIZE) * stride_pos)[
        :, None
    ] + ((cols // D) * stride_head + cols % D)[None, :]
    tl.store(cache_ptr + address, x.to(cache_dtype), mask=mask & (slot >= 0)[:, None])


# The batch counts are not specialized on (== 1, divisible by 16): each new mix
# of decodes and prefill chunks would compile a variant, a ~1 s serving stall
# that no warmup can enumerate. Nothing in the kernel benefits from the hints.
@triton.jit(
    do_not_specialize=[
        "num_decodes",
        "num_decode_tokens",
        "num_prefills",
        "num_tokens",
        "canvas_start",
    ]
)
def _cca_qkv_kernel(
    proj_ptr,
    stride_proj,
    out_ptr,
    stride_out,
    q_out_ptr,
    stride_q_out,
    q_rows_ptr,
    q_scale_ptr,
    positions_ptr,
    cos_sin_ptr,
    stride_cos_sin,
    wd_ptr,
    bd_ptr,
    wg_ptr,
    bg_ptr,
    temp_ptr,
    delayed_init_ptr,
    conv_state_ptr,
    stride_conv_state,
    delayed_state_ptr,
    stride_delayed_state,
    slot_d_ptr,
    stride_slot_d,
    qsl_d_ptr,
    slot_p_ptr,
    stride_slot_p,
    has_state_p_ptr,
    qsl_p_ptr,
    num_decodes,
    num_decode_tokens,
    num_prefills,
    num_tokens,
    canvas_start,
    scale,
    key_cache_ptr,
    value_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    slot_mapping_ptr,
    stride_cache_block,
    stride_cache_pos,
    stride_cache_head,
    counts_ptr,
    NUM_Q: tl.constexpr,
    NUM_KV: tl.constexpr,
    D: tl.constexpr,
    ROT: tl.constexpr,
    STATE_W: tl.constexpr,
    BLOCK_T: tl.constexpr,
    SEARCH: tl.constexpr,
    HAS_STATE: tl.constexpr,
    SPEC: tl.constexpr,
    DECODE_ROWS: tl.constexpr,
    WRITE_DECODE: tl.constexpr,
    CANVAS: tl.constexpr,
    PACK_Q: tl.constexpr,
    KV_CACHE: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
    DEV_COUNTS: tl.constexpr = False,
):
    head = tl.program_id(1)
    QK_HEADS: tl.constexpr = NUM_Q + NUM_KV
    # The head's grouped conv weights (none for the value program), before
    # waiting for the inputs
    o = tl.arange(0, D)
    w = wg_ptr + head * 2 * D * D + o[:, None] * D + o[None, :]
    w_prev_tap = tl.load(w, mask=head < QK_HEADS, other=0.0)
    w_cur_tap = tl.load(w + D * D, mask=head < QK_HEADS, other=0.0)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    if DEV_COUNTS:
        # A CUDA graph sized for the largest step: the step's counts are read
        # from the device (`counts`: decodes, decode tokens, prefills, tokens,
        # canvas start) and programs past its rows return
        num_decodes = tl.load(counts_ptr)
        num_decode_tokens = tl.load(counts_ptr + 1)
        num_prefills = tl.load(counts_ptr + 2)
        num_tokens = tl.load(counts_ptr + 3)
        canvas_start = tl.load(counts_ptr + 4)
        rows_end = num_tokens
        if CANVAS:
            rows_end = canvas_start + (num_decodes + num_prefills) * CANVAS
        if tl.program_id(0) * BLOCK_T >= rows_end:
            return
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    mask_t = t < num_tokens
    if CANVAS:
        # Rows between the scheduled tokens and the canvas are padding
        canvas_end = canvas_start + (num_decodes + num_prefills) * CANVAS
        mask_t = mask_t | ((t >= canvas_start) & (t < canvas_end))
    t = tl.where(mask_t, t, 0)
    req, start, anchor, is_decode, is_canvas = _token_request(
        t,
        num_decodes,
        num_decode_tokens,
        qsl_d_ptr,
        qsl_p_ptr,
        num_prefills,
        canvas_start,
        SPEC,
        DECODE_ROWS,
        CANVAS,
        SEARCH,
    )
    # The rows before each token; a canvas continues from its anchor
    src_1 = t - 1
    src_2 = t - 2
    if CANVAS:
        canvas_row = (t - canvas_start) % CANVAS
        src_1 = tl.where(is_canvas & (canvas_row < 1), anchor, src_1)
        src_2 = tl.where(is_canvas & (canvas_row < 2), anchor - 1 + canvas_row, src_2)
    if HAS_STATE:
        slot_d = tl.load(slot_d_ptr + req * stride_slot_d, mask=is_decode, other=0)
        slot_p = tl.load(
            slot_p_ptr + (req - num_decodes) * stride_slot_p, mask=~is_decode, other=0
        )
        slot = tl.maximum(tl.where(is_decode, slot_d, slot_p), 0).to(tl.int64)
        init_p = tl.load(has_state_p_ptr + req - num_decodes, mask=~is_decode, other=0)
        has_hist = is_decode | (init_p != 0)
        start_pos = tl.load(positions_ptr + start, mask=mask_t, other=0).to(tl.int32)
    else:
        slot = tl.zeros_like(t).to(tl.int64)
        has_hist = t < 0
        start_pos = tl.zeros_like(t)
    # Decode requests advance their own state in place (WRITE_DECODE only when
    # each one's rows are in a single program, which orders reads before writes)
    write = mask_t & is_decode & ~is_canvas & WRITE_DECODE
    write_pos = start_pos + (t - start)

    GROUP: tl.constexpr = NUM_Q // NUM_KV
    row_ptr = proj_ptr + t.to(tl.int64)[:, None] * stride_proj
    out_row = out_ptr + t.to(tl.int64)[:, None] * stride_out
    dtype = proj_ptr.dtype.element_ty
    m = mask_t[:, None]
    if KV_CACHE:
        # Scheduled tokens' keys and values also go to the paged KV cache
        cache_slot = tl.load(slot_mapping_ptr + t, mask=t < num_tokens, other=-1)
        cache_slot = cache_slot.to(tl.int64)

    if head == QK_HEADS:
        # Value heads: the current half, then the previous token's delayed half
        HALF_V: tl.constexpr = NUM_KV * D // 2
        cols = tl.arange(0, HALF_V)
        v_cur = tl.load(row_ptr + QK_HEADS * D + cols[None, :], mask=m)
        prev_in_batch = src_1 >= start
        v_prev = tl.load(
            proj_ptr
            + src_1.to(tl.int64)[:, None] * stride_proj
            + QK_HEADS * D
            + HALF_V
            + cols[None, :],
            mask=(mask_t & prev_in_batch)[:, None],
            other=0.0,
        )
        delayed = (
            delayed_state_ptr
            + slot[:, None] * stride_delayed_state
            + ((start_pos + STATE_W - 2) % (STATE_W - 1))[:, None] * HALF_V
            + cols[None, :]
        )
        v_saved = tl.load(delayed, mask=(mask_t & has_hist)[:, None], other=0.0)
        v_init = tl.load(delayed_init_ptr + cols).to(dtype)
        v_first = tl.where(has_hist[:, None], v_saved.to(dtype), v_init[None, :])
        v_prev = tl.where(prev_in_batch[:, None], v_prev, v_first)
        tl.store(out_row + QK_HEADS * D + cols[None, :], v_cur, mask=m)
        tl.store(out_row + QK_HEADS * D + HALF_V + cols[None, :], v_prev, mask=m)
        if KV_CACHE:
            _store_kv_cache(
                value_cache_ptr,
                v_scale_ptr,
                cache_slot,
                cols,
                v_cur,
                m,
                stride_cache_block,
                stride_cache_pos,
                stride_cache_head,
                D,
                CACHE_BLOCK,
            )
            _store_kv_cache(
                value_cache_ptr,
                v_scale_ptr,
                cache_slot,
                HALF_V + cols,
                v_prev,
                m,
                stride_cache_block,
                stride_cache_pos,
                stride_cache_head,
                D,
                CACHE_BLOCK,
            )
        if HAS_STATE and WRITE_DECODE:
            v_del = tl.load(row_ptr + QK_HEADS * D + HALF_V + cols[None, :], mask=m)
            tl.debug_barrier()
            tl.store(
                delayed_state_ptr
                + slot[:, None] * stride_delayed_state
                + (write_pos % (STATE_W - 1))[:, None] * HALF_V
                + cols[None, :],
                v_del.to(delayed_state_ptr.dtype.element_ty),
                mask=write[:, None],
            )
        return

    # Depthwise conv of this head's channels at t - 1 and t
    ch = head * D + tl.arange(0, D)
    state = conv_state_ptr + slot[:, None] * stride_conv_state
    x0 = tl.load(row_ptr + ch[None, :], mask=m).to(tl.float32)
    x1 = _prev_rows(
        proj_ptr,
        stride_proj,
        state,
        src_1,
        start,
        start_pos,
        has_hist,
        ch,
        mask_t,
        STATE_W,
        QK_HEADS * D,
    )
    x2 = _prev_rows(
        proj_ptr,
        stride_proj,
        state,
        src_2,
        start,
        start_pos,
        has_hist,
        ch,
        mask_t,
        STATE_W,
        QK_HEADS * D,
    )
    if HAS_STATE and WRITE_DECODE:
        # The last row's input overwrites the first row's oldest history
        tl.debug_barrier()
        cell = state + (write_pos % STATE_W)[:, None] * (QK_HEADS * D) + ch[None, :]
        tl.store(cell, x0.to(conv_state_ptr.dtype.element_ty), mask=write[:, None])
    w_prev = tl.load(wd_ptr + ch * 2)[None, :]
    w_cur = tl.load(wd_ptr + ch * 2 + 1)[None, :]
    bd = tl.load(bd_ptr + ch)[None, :]
    d_cur = (w_prev * x1 + w_cur * x0 + bd).to(dtype)
    d_prev = (w_prev * x2 + w_cur * x1 + bd).to(dtype)

    # Grouped conv over the head's channels, bias and residual
    if d_prev.dtype == tl.float32:
        y = tl.dot(d_prev, w_prev_tap, input_precision="ieee")
        y = tl.dot(d_cur, w_cur_tap, y, input_precision="ieee")
    else:
        y = tl.dot(d_prev, w_prev_tap)
        y = tl.dot(d_cur, w_cur_tap, y)
    y += tl.load(bg_ptr + head * D + o).to(tl.float32)[None, :]
    y += _residual_cols(row_ptr, x0, mask_t, head, o, NUM_Q, GROUP, D, BLOCK_T, D)

    # L2 QK-norm (k heads also scale by their temperature)
    temp = 1.0
    if head >= NUM_Q:
        temp = tl.load(temp_ptr + head - NUM_Q).to(tl.float32)
    inv = scale / tl.maximum(tl.sqrt(tl.sum(y * y, 1)), 1e-12)
    y = y * (inv[:, None] * temp)

    # Partial NeoX RoPE: rotary column c pairs with c +- ROT / 2
    HALF: tl.constexpr = ROT // 2
    rot = o < ROT
    lower = o < HALF
    partner = tl.where(rot, tl.where(lower, o + HALF, o - HALF), o)
    y_partner = tl.gather(y, tl.broadcast_to(partner[None, :], (BLOCK_T, D)), 1)
    pos = tl.load(positions_ptr + t).to(tl.int64)
    cs = cos_sin_ptr + pos[:, None] * stride_cos_sin + (o % HALF)[None, :]
    cos = tl.load(cs, mask=rot[None, :], other=1.0).to(tl.float32)
    sin = tl.load(cs + HALF, mask=rot[None, :], other=0.0).to(tl.float32)
    sin = tl.where(lower[None, :], -sin, sin)
    y = y * cos + y_partner * sin
    if PACK_Q and head < NUM_Q:
        # Query heads go to their row of the packed query buffer
        q_row = tl.load(q_rows_ptr + t).to(tl.int64)
        q_out = q_out_ptr + q_row[:, None] * stride_q_out + head * D
        if q_out_ptr.dtype.element_ty == tl.float8e4nv:
            # Static per-tensor FP8 queries for an FP8 KV cache, as QuantFP8
            # (from the BF16-rounded value, as QuantFP8 reads the BF16 query)
            y = y.to(out_ptr.dtype.element_ty).to(tl.float32)
            y = tl.clamp(y * (1.0 / tl.load(q_scale_ptr)), -448.0, 448.0)
        tl.store(q_out + o[None, :], y.to(q_out_ptr.dtype.element_ty), mask=m)
    else:
        out_y = y.to(out_ptr.dtype.element_ty)
        tl.store(out_row + head * D + o[None, :], out_y, mask=m)
        if KV_CACHE and head >= NUM_Q:
            _store_kv_cache(
                key_cache_ptr,
                k_scale_ptr,
                cache_slot,
                (head - NUM_Q) * D + o,
                out_y,
                m,
                stride_cache_block,
                stride_cache_pos,
                stride_cache_head,
                D,
                CACHE_BLOCK,
            )


@triton.jit
def _store_state(
    proj_ptr,
    stride_proj,
    positions_ptr,
    conv_state_ptr,
    stride_conv_state,
    delayed_state_ptr,
    stride_delayed_state,
    slot,
    start,
    first,
    end,
    block,
    CHANNELS: tl.constexpr,
    DELAYED: tl.constexpr,
    DELAYED_OFF: tl.constexpr,
    STATE_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Write tokens [first, end)'s delayed values and the inputs a later step
    reads (from `start`) into `slot`'s state."""
    slot = slot.to(tl.int64)
    if block * BLOCK_C >= CHANNELS:
        # The last program stores the delayed values
        delayed = delayed_state_ptr + slot * stride_delayed_state
        ddt = delayed_state_ptr.dtype.element_ty
        dc = tl.arange(0, DELAYED)
        first_pos = tl.load(positions_ptr + first).to(tl.int32)
        for j in range(end - first):
            row = proj_ptr + (first + j).to(tl.int64) * stride_proj + DELAYED_OFF
            ring = (first_pos + j) % (STATE_W - 1)
            tl.store(delayed + ring * DELAYED + dc, tl.load(row + dc).to(ddt))
    else:
        state = conv_state_ptr + slot * stride_conv_state
        sdt = conv_state_ptr.dtype.element_ty
        c = block * BLOCK_C + tl.arange(0, BLOCK_C)
        cm = c < CHANNELS
        # From the first token whose input a later step reads
        first = tl.maximum(tl.minimum(first, end - 2), start)
        first_pos = tl.load(positions_ptr + first).to(tl.int32)
        for j in range(end - first):
            x = tl.load(proj_ptr + (first + j).to(tl.int64) * stride_proj + c, mask=cm)
            ring = (first_pos + j) % STATE_W
            tl.store(state + ring * CHANNELS + c, x.to(sdt), mask=cm)


@triton.jit(do_not_specialize=["num_decodes", "num_decode_tokens"])
def _cca_update_state_kernel(
    proj_ptr,
    stride_proj,
    positions_ptr,
    conv_state_ptr,
    stride_conv_state,
    delayed_state_ptr,
    stride_delayed_state,
    slot_d_ptr,
    stride_slot_d,
    qsl_d_ptr,
    slot_p_ptr,
    stride_slot_p,
    qsl_p_ptr,
    ckpt_offset_ptr,
    ckpt_slot_ptr,
    num_decodes,
    num_decode_tokens,
    counts_ptr,
    CHANNELS: tl.constexpr,
    DELAYED: tl.constexpr,
    DELAYED_OFF: tl.constexpr,
    STATE_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
    USE_PDL: tl.constexpr,
    CHECKPOINTS: tl.constexpr,
    DEV_COUNTS: tl.constexpr = False,
):
    """Advance one request's state: all of a decode request's inputs and delayed
    values, a prefill request's last two inputs and last delayed value. With
    CHECKPOINTS, also store in a prefill's checkpoint slot its state at the
    checkpoint's offset (none at offset 0); a checkpoint lies at least a block
    into its prefill, so its inputs are all the prefill's."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    p = tl.program_id(0)
    block = tl.program_id(1)
    if DEV_COUNTS:
        # Graph-sized grid: decode tokens and prefills from the device
        num_decode_tokens = tl.load(counts_ptr + 1)
        if p >= num_decodes + tl.load(counts_ptr + 2):
            return
    if p < num_decodes:
        start = tl.load(qsl_d_ptr + p)
        end = tl.load(qsl_d_ptr + p + 1)
        slot = tl.load(slot_d_ptr + p * stride_slot_d)
        first = start
    else:
        q = p - num_decodes
        start = tl.load(qsl_p_ptr + q) + num_decode_tokens
        end = tl.load(qsl_p_ptr + q + 1) + num_decode_tokens
        slot = tl.load(slot_p_ptr + q * stride_slot_p)
        first = end - 1
    _store_state(
        proj_ptr,
        stride_proj,
        positions_ptr,
        conv_state_ptr,
        stride_conv_state,
        delayed_state_ptr,
        stride_delayed_state,
        tl.maximum(slot, 0),
        start,
        first,
        end,
        block,
        CHANNELS,
        DELAYED,
        DELAYED_OFF,
        STATE_W,
        BLOCK_C,
    )
    if CHECKPOINTS:
        q = p - num_decodes
        offset = tl.load(ckpt_offset_ptr + q, mask=q >= 0, other=0)
        if offset > 0:
            _store_state(
                proj_ptr,
                stride_proj,
                positions_ptr,
                conv_state_ptr,
                stride_conv_state,
                delayed_state_ptr,
                stride_delayed_state,
                tl.load(ckpt_slot_ptr + q),
                start,
                start + offset - 1,
                start + offset,
                block,
                CHANNELS,
                DELAYED,
                DELAYED_OFF,
                STATE_W,
                BLOCK_C,
            )


def _fill_unused(*tensors: torch.Tensor | None) -> list[torch.Tensor]:
    """Triton needs a tensor for every pointer, even those a batch never reads."""
    dummy = next(x for x in tensors if x is not None)
    return [dummy if x is None else x for x in tensors]


def cca_qkv(
    proj: torch.Tensor,
    out: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    depthwise_weight: torch.Tensor,
    depthwise_bias: torch.Tensor,
    grouped_weight: torch.Tensor,
    grouped_bias: torch.Tensor,
    k_temperature: torch.Tensor,
    delayed_init: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    num_tokens: int,
    conv_state: torch.Tensor | None = None,
    delayed_state: torch.Tensor | None = None,
    num_decodes: int = 0,
    num_decode_tokens: int | None = None,
    state_indices_d: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    query_start_loc_d: torch.Tensor | None = None,
    state_indices_p: torch.Tensor | None = None,
    has_initial_state_p: torch.Tensor | None = None,
    query_start_loc_p: torch.Tensor | None = None,
    decode_rows: int = 0,
    canvas_start: int = 0,
    canvas_rows: int = 0,
    q_out: torch.Tensor | None = None,
    q_rows: torch.Tensor | None = None,
    q_scale: torch.Tensor | None = None,
    kv_cache: tuple[torch.Tensor, ...] | None = None,
    commit: bool = True,
    block_t: int | None = None,
    num_warps: int | None = None,
    counts: torch.Tensor | None = None,
    max_reqs: int = 0,
) -> bool:
    """Write attention-ready `[q | k | v]` rows of `proj` into `out`.

    `grouped_weight` is `[heads, 2, head_dim_in, head_dim_out]` (tap 0 is the
    earlier token); `depthwise_weight` is `[channels, 2]`. Without
    `num_accepted_tokens`, decode requests are one token each. Without state,
    the whole batch is one request with no history. `decode_rows`, when every
    speculative decode request has that many tokens, spares searching for each
    token's request. With `commit`, decode requests advance their state here
    when their rows allow it; returns whether they did, else `cca_update_state`
    must. With `canvas_rows`, each request (decodes, then prefills)
    also has that many canvas tokens from row `canvas_start` on, which continue
    from its anchor (a decode's first token, a prefill chunk's last) without
    changing its state. Given `q_out`, token `t`'s query heads go to row
    `q_rows[t]` of it instead of `out` (an FP8 `q_out` is quantized with the
    per-tensor `q_scale`). Given `counts` (int32 on the device: decodes,
    decode tokens, prefills, scheduled tokens, canvas start), the batch counts
    are read from it, for CUDA graphs that replay steps of any composition:
    `num_tokens` is then the rows the grid covers and the request tensors hold
    up to `max_reqs` entries. Given `kv_cache = (key_cache,
    value_cache, k_scale, v_scale, slot_mapping)`, paged `[blocks, block_size,
    heads, head_dim]` views, the scheduled tokens' keys and values are also
    stored at their slots (none for a negative slot).
    """
    if num_tokens == 0:
        return True
    spec = num_accepted_tokens is not None
    decode_rows = decode_rows if spec else 1
    if num_decode_tokens is None:
        num_decode_tokens = num_decodes
    has_state = conv_state is not None
    num_prefills = 0
    if conv_state is not None:
        assert delayed_state is not None
        if query_start_loc_p is not None:
            num_prefills = query_start_loc_p.shape[0] - 1
    else:
        conv_state = delayed_state = proj.new_empty(1, 2)
        query_start_loc_p = torch.zeros(2, dtype=torch.int32, device=proj.device)
        num_prefills = 1
    (
        state_indices_d,
        query_start_loc_d,
        state_indices_p,
        has_initial_state_p,
        query_start_loc_p,
    ) = _fill_unused(
        state_indices_d,
        query_start_loc_d,
        state_indices_p,
        has_initial_state_p,
        query_start_loc_p,
    )
    end = num_tokens
    if counts is not None:
        assert block_t is not None and num_warps is not None
    elif canvas_rows:
        end = canvas_start + (num_decodes + num_prefills) * canvas_rows
    else:
        canvas_start = num_tokens
    if block_t is None:
        # Measured on Blackwell for single-forward decode (24 rows per request): 8-row
        # tiles up to 288 rows, 32-row tiles from 768; prefill keeps 16
        block_t = 16
        # Tuned tiles only for decode-only canvas steps: with prefill rows the
        # tile must not depend on the step's rows (a prompt's rows then round
        # the same in any chunk, so a prefix hit reproduces a cold prefill)
        if canvas_rows and num_prefills == 0:
            block_t = 8 if end <= 288 else 32 if end >= 768 else 16
            if end >= 1536 and current_platform.is_rocm():
                # On MI355X, 64-row tiles of 4 warps are faster from 1536 rows
                block_t = 64
        elif end <= 4 and current_platform.is_rocm():
            # On MI355X, 2-row tiles are fastest for single-request AR decode
            block_t = 2
    if num_warps is None:
        # From 1536 rows every SM is full of programs (two per SM, by registers)
        # and 8 warps per 32-row tile finish sooner. The QK-norm sum then adds in
        # another order, so a few outputs per million round to the next value
        num_warps = (
            8
            if canvas_rows and num_prefills == 0 and end >= 1536 and block_t == 32
            else 4
        )
    # A request's reads must precede its writes: all its rows in one program
    commit = commit and decode_rows > 0 and block_t % decode_rows == 0
    grid = (triton.cdiv(end, block_t), num_q_heads + num_kv_heads + 1)
    key_cache, value_cache, k_scale, v_scale, slot_mapping = kv_cache or (
        (out,) * 4 + (positions,)
    )
    assert kv_cache is None or key_cache.stride() == value_cache.stride()
    _cca_qkv_kernel[grid](
        proj,
        proj.stride(0),
        out,
        out.stride(0),
        out if q_out is None else q_out,
        0 if q_out is None else q_out.stride(0),
        positions if q_rows is None else q_rows,
        out if q_scale is None else q_scale,
        positions,
        cos_sin_cache,
        cos_sin_cache.stride(0),
        depthwise_weight,
        depthwise_bias,
        grouped_weight,
        grouped_bias,
        k_temperature,
        delayed_init,
        conv_state,
        conv_state.stride(0),
        delayed_state,
        delayed_state.stride(0),
        state_indices_d,
        state_indices_d.stride(0),
        query_start_loc_d,
        state_indices_p,
        state_indices_p.stride(0),
        has_initial_state_p,
        query_start_loc_p,
        num_decodes,
        num_decode_tokens,
        num_prefills,
        num_tokens,
        canvas_start,
        head_dim**0.5,
        key_cache,
        value_cache,
        k_scale,
        v_scale,
        slot_mapping,
        key_cache.stride(0) if kv_cache else 0,
        key_cache.stride(1) if kv_cache else 0,
        key_cache.stride(2) if kv_cache else 0,
        positions if counts is None else counts,
        NUM_Q=num_q_heads,
        NUM_KV=num_kv_heads,
        D=head_dim,
        ROT=rotary_dim,
        STATE_W=conv_state.shape[-2] if has_state else 2,
        BLOCK_T=block_t,
        # Fixed for up to 255 requests so batch composition never recompiles
        SEARCH=max(8, max(num_prefills, num_decodes, max_reqs).bit_length()),
        HAS_STATE=has_state,
        SPEC=spec,
        DECODE_ROWS=decode_rows,
        WRITE_DECODE=commit,
        CANVAS=canvas_rows,
        PACK_Q=q_out is not None,
        KV_CACHE=kv_cache is not None,
        CACHE_BLOCK=key_cache.shape[1] if kv_cache else 1,
        USE_PDL=_PDL,
        DEV_COUNTS=counts is not None,
        num_warps=num_warps,
        **_LAUNCH_PDL,
    )
    return commit


def cca_update_state(
    proj: torch.Tensor,
    positions: torch.Tensor,
    conv_state: torch.Tensor,
    delayed_state: torch.Tensor,
    num_qk_channels: int,
    delayed_offset: int,
    decodes_committed: bool,
    num_decodes: int,
    num_decode_tokens: int,
    state_indices_d: torch.Tensor | None,
    query_start_loc_d: torch.Tensor | None,
    state_indices_p: torch.Tensor | None,
    has_initial_state_p: torch.Tensor | None,
    query_start_loc_p: torch.Tensor | None,
    counts: torch.Tensor | None = None,
    checkpoint: MambaPrefillCheckpointMetadata | None = None,
) -> None:
    """Advance state once `cca_qkv` has read it: of the prefill requests, and of
    the decode requests unless `cca_qkv` committed them. With `counts` (see
    `cca_qkv`), the prefill count is read from the device and the grid covers
    `query_start_loc_p`'s capacity. With `checkpoint`, also store each prefill's
    state at its checkpoint offset (none at 0) in the checkpoint's slot."""
    num_upd_decodes = 0 if decodes_committed else num_decodes
    num_prefills = 0 if query_start_loc_p is None else query_start_loc_p.shape[0] - 1
    assert counts is None or decodes_committed
    if num_upd_decodes + num_prefills == 0:
        return
    if query_start_loc_d is None:
        # One token per decode request
        query_start_loc_d = torch.arange(
            num_decodes + 1, dtype=torch.int32, device=proj.device
        )
    (state_indices_d, state_indices_p, query_start_loc_p) = _fill_unused(
        state_indices_d, state_indices_p, query_start_loc_p
    )
    block_c = 128
    grid = (num_upd_decodes + num_prefills, triton.cdiv(num_qk_channels, block_c) + 1)
    _cca_update_state_kernel[grid](
        proj,
        proj.stride(0),
        positions,
        conv_state,
        conv_state.stride(0),
        delayed_state,
        delayed_state.stride(0),
        state_indices_d,
        state_indices_d.stride(0),
        query_start_loc_d,
        state_indices_p,
        state_indices_p.stride(0),
        query_start_loc_p,
        query_start_loc_p if checkpoint is None else checkpoint.checkpoint_offsets,
        query_start_loc_p if checkpoint is None else checkpoint.state_indices,
        num_upd_decodes,
        num_decode_tokens,
        positions if counts is None else counts,
        CHANNELS=num_qk_channels,
        DELAYED=delayed_state.shape[-1],
        DELAYED_OFF=delayed_offset,
        STATE_W=conv_state.shape[-2],
        BLOCK_C=block_c,
        USE_PDL=_PDL,
        CHECKPOINTS=checkpoint is not None,
        DEV_COUNTS=counts is not None,
        num_warps=4,
        **_LAUNCH_PDL,
    )
