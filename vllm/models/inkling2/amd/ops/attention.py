# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 attention kernels: paged relative attention (and the DSpark
draft's block attention), gate/sink, log-scaling.

A relative attention program owns `BLOCK_Q` query tokens of one request and
the query heads of one KV head (rows token-major), and walks the request's
keys from its first query's window (local layers) or the start (full layers)
to its last query. Decode and verify batches split those keys over several
programs (split-KV) and merge the partial outputs in a second launch.
"""

import functools
import heapq
import math

import torch

from vllm._aiter_ops import rocm_aiter_ops
from vllm.platforms.rocm import on_gfx942
from vllm.triton_utils import tl, tldevice, triton
from vllm.utils.platform_utils import num_compute_units

_LOG2E = 1.4426950408889634
_BLOCK_N = 64
# Query rows (tokens x GQA group, padded to a power of two) of a split-KV
# program, which holds all queries of a request.
_DECODE_BLOCK_M = 64
# Split-KV programs per compute unit that a decode batch launches, and the
# most splits of a request and KV head (fitted on MI355X at TP4, for 1 to
# 256 requests of 1 and 8 queries over 1K to 100K keys).
_SPLIT_PROGRAMS_PER_CU = 2
_MAX_SPLITS = 128


@triton.jit(do_not_specialize=["num_splits", "num_tokens"])
def _rel_attention_kernel(
    Q,
    K,
    V,
    Bias,
    Out,
    Lse,
    BlockTable,
    SeqLens,
    CuSeqlensQ,
    scale_log2,
    num_splits,
    num_tokens,
    stride_qt,
    stride_qh,
    stride_kb,
    stride_kp,
    stride_kh,
    stride_vb,
    stride_vp,
    stride_vh,
    stride_bt,
    stride_bh,
    stride_ot,
    stride_oh,
    stride_lh,
    stride_table,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    E_PAD: tl.constexpr,
    WINDOW: tl.constexpr,
    DRAFT: tl.constexpr,
    SPLIT: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # `WINDOW` (or -1) is the largest visible query-key distance. `DRAFT`:
    # no relative logits, and every query sits at its request's last key.
    # `SPLIT`: program `s` of `num_splits` holds all queries of the request,
    # takes key blocks `s, s + num_splits, ...` and writes row
    # `s * num_tokens + token` of the partial output and its log2 LSE
    # (-inf without keys). Otherwise programs tile the queries, and write the
    # output and (unless `DRAFT`) the natural-log LSE.
    BLOCK_M: tl.constexpr = BLOCK_Q * BLOCK_H
    kv_head = tl.program_id(1)
    req = tl.program_id(2)
    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    if SPLIT:
        split = tl.program_id(0)
        step = num_splits
        q0 = 0
    else:
        split = 0
        step = 1
        q0 = tl.program_id(0) * BLOCK_Q
    if q0 >= q_len:
        return
    seq_len = tl.load(SeqLens + req)
    past = seq_len - q_len

    rows = tl.arange(0, BLOCK_M)
    q_idx = q0 + rows // BLOCK_H
    head = kv_head * GROUP + rows % BLOCK_H
    row_valid = (q_idx < q_len) & (rows % BLOCK_H < GROUP)
    token = (q_start + q_idx).to(tl.int64)
    d = tl.arange(0, D)
    q = tl.load(
        Q + token[:, None] * stride_qt + head[:, None] * stride_qh + d[None, :],
        row_valid[:, None],
        other=0.0,
    )
    if DRAFT:
        pos = tl.full([BLOCK_M], 0, tl.int32) + (seq_len - 1)
        first_pos = seq_len - 1
        hi = seq_len
    else:
        pos = past + q_idx
        first_pos = past + q0
        hi = tl.minimum(past + q0 + BLOCK_Q, seq_len)
        # Sheared column of key j is j - key0: key0 starts the E_PAD keys
        # ending at the key blocks of the token's 128-token query tile.
        tile_end = tl.minimum((q_idx // 128 + 1) * 128, q_len)
        key0 = tl.cdiv(past + tile_end, 128) * 128 - E_PAD
        bias_rows = Bias + token * stride_bt + head * stride_bh - key0
    # No query of the tile sees a key before `lo`, its first query's window.
    # Those keys are not loaded: their pages may have been freed and reused
    # (or be the null block), and a zero weight times a NaN value is NaN.
    lo = 0
    if WINDOW >= 0:
        lo = tl.maximum(first_pos - WINDOW, 0)
    table = BlockTable + req * stride_table
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    n_first = lo // BLOCK_N + split
    num_iters = tl.maximum(tl.cdiv(tl.cdiv(hi, BLOCK_N) - n_first, step), 0)
    for i in range(num_iters):
        keys = (n_first + i * step) * BLOCK_N + tl.arange(0, BLOCK_N)
        key_valid = (keys >= lo) & (keys < hi)
        page = tl.load(table + keys // PAGE, key_valid, other=0).to(tl.int64)
        slot = keys % PAGE
        k = tl.load(
            K
            + page[:, None] * stride_kb
            + slot[:, None] * stride_kp
            + kv_head * stride_kh
            + d[None, :],
            key_valid[:, None],
            other=0.0,
        )
        s = tl.dot(q, tl.trans(k)) * scale_log2
        dist = pos[:, None] - keys[None, :]
        valid = row_valid[:, None] & key_valid[None, :] & (dist >= 0)
        if WINDOW >= 0:
            valid &= dist <= WINDOW
        if not DRAFT:
            # Keys before key0 are past the extent: no bias (full layers) or
            # out of the window.
            in_table = valid & (keys[None, :] >= key0[:, None])
            bias = tl.load(bias_rows[:, None] + keys[None, :], in_table, other=0.0)
            s = s + bias.to(tl.float32) * 1.4426950408889634
        s = tl.where(valid, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        # Rows without a live key so far keep m = -inf: no -inf - -inf.
        m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.math.exp2(m_i - m_ref)
        p = tl.math.exp2(s - m_ref[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            V
            + page[:, None] * stride_vb
            + slot[:, None] * stride_vp
            + kv_head * stride_vh
            + d[None, :],
            key_valid[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    has_keys = l_i > 0.0
    out = acc / tl.where(has_keys, l_i, 1.0)[:, None]
    out_token = token + split * num_tokens
    tl.store(
        Out + out_token[:, None] * stride_ot + head[:, None] * stride_oh + d[None, :],
        out.to(Out.dtype.element_ty),
        row_valid[:, None],
    )
    if SPLIT or not DRAFT:
        lse = tl.where(has_keys, m_i + tl.math.log2(l_i), float("-inf"))
        if not SPLIT:
            lse *= 0.6931471805599453
        tl.store(Lse + head * stride_lh + out_token, lse, row_valid)


# Prefill launches (query tiles): key-block width per layer kind and query
# rows per program, fitted on MI300X (gfx942) for 2k-16k-token chunks over
# 5k-59k keys.
_PREFILL_BLOCK_N = 64
_PREFILL_LOCAL_BLOCK_N = 32
_PREFILL_BLOCK_M = 128
# Full-layer prefill splits each query tile's keys into up to
# `_PREFILL_MAX_SPLITS` chunks of at least `_PREFILL_MIN_SPLIT_KEYS` keys, so
# that the launch fills the `_PREFILL_RESIDENT_PER_CU` programs a compute
# unit holds (4 warps, `waves_per_eu` 2) in whole waves: a 4,096-token chunk
# has 98 tiles x 8 KV heads, 1.3 waves unsplit on 304 compute units. Each
# split costs about `_PREFILL_SPLIT_COST` of the launch (its partials, the
# merge). Fitted on MI300X (gfx942) for 106-16,384-token chunks over
# 20k-163k keys.
_PREFILL_RESIDENT_PER_CU = 2
_PREFILL_MAX_SPLITS = 16
_PREFILL_MIN_SPLIT_KEYS = 1024
_PREFILL_SPLIT_COST = 0.03


# Not specialized: the LSE's head stride (the launch's token count), the
# per-request metadata (slices at the batch's decode count) and the split
# count and partial row stride, or each %16 (or == 1) variant would compile
# its own kernel mid-serving.
@triton.jit(
    do_not_specialize=[
        "BlockTable",
        "SeqLens",
        "CuSeqlensQ",
        "num_reqs",
        "num_splits",
        "num_tokens",
        "stride_lh",
    ]
)
def _rel_prefill_kernel(
    Q,
    K,
    V,
    Bias,
    Out,
    Lse,
    BlockTable,
    SeqLens,
    CuSeqlensQ,
    Gate,
    Sink,
    Res,
    scale_log2,
    num_reqs,
    num_splits,
    num_tokens,
    stride_qt,
    stride_qh,
    stride_kb,
    stride_kp,
    stride_kh,
    stride_vb,
    stride_vp,
    stride_vh,
    stride_bt,
    stride_bh,
    stride_ot,
    stride_oh,
    stride_lh,
    stride_table,
    stride_gate,
    stride_sink,
    stride_res,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    E_PAD: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BAND: tl.constexpr = False,
    FAST: tl.constexpr = False,
    GATED: tl.constexpr = False,
):
    # Query tiles of `_rel_attention_kernel` for prefill chunks: the output
    # and natural-log LSE, or with `num_splits` > 1 program `tile *
    # num_splits + s` takes chunk `s` of the tile's key blocks and writes row
    # `s * num_tokens + token` of the fp32 partials and their log2 LSE (-inf
    # without keys), merged by `_split_combine_kernel`. Rows pack the GQA group without
    # padding: row `r` is query `q0 + r // GROUP` of head `r % GROUP` of the
    # KV head. The sheared table's padding is the mask: -inf right of the
    # diagonal and (window layers) past the extent. Keys before a row's
    # table start are out of the window, or visible without a relative
    # logit (full layers); keys after it are right of the diagonal. Full
    # layers run the key blocks that every row sees before the first row's
    # table start without masks or bias loads. `BAND`: a full layer's table
    # read as a window (`far_band_attention`): keys past the window are
    # masked here, the table holds 0 for them. `FAST` (window and band
    # launches): the bias tile is the QK MFMA's accumulator, in units of the
    # unscaled logits, and the probabilities are rounded to bf16 without a
    # NaN check (they are never NaN). `GATED` (one split): write
    # `gate_sink`'s bf16 `(T, H * D)` output to `Res` instead of `Out` and
    # `Lse`.
    BLOCK_Q: tl.constexpr = BLOCK_M // GROUP
    PAGED_SCALAR: tl.constexpr = PAGE % BLOCK_N == 0
    kv_head = tl.program_id(1)
    req = tl.program_id(2)
    split = tl.program_id(0) % num_splits
    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    q0 = (tl.program_id(0) // num_splits) * BLOCK_Q
    if q0 >= q_len:
        return
    seq_len = tl.load(SeqLens + req)
    past = seq_len - q_len
    tok0 = (q_start + q0).to(tl.int64)

    rows = tl.arange(0, BLOCK_M)
    r_tok = rows // GROUP
    q_idx = q0 + r_tok
    head = kv_head * GROUP + rows % GROUP
    row_valid = (rows < BLOCK_Q * GROUP) & (q_idx < q_len)
    d = tl.arange(0, D)
    # 64-bit tile bases, 32-bit offsets within the tile.
    q = tl.load(
        Q
        + tok0 * stride_qt
        + (r_tok * stride_qt + head * stride_qh)[:, None]
        + d[None, :],
        row_valid[:, None],
        other=0.0,
    )
    first_pos = past + q0
    hi = tl.minimum(past + q0 + BLOCK_Q, seq_len)
    # Sheared column of key j is j - key0 (see `_rel_attention_kernel`).
    tile_end = tl.minimum((q_idx // 128 + 1) * 128, q_len)
    key0 = tl.cdiv(past + tile_end, 128) * 128 - E_PAD
    bias_base = Bias + tok0 * stride_bt
    bias_off = r_tok * stride_bt + head * stride_bh - key0
    lo = 0
    if WINDOW >= 0:
        lo = tl.maximum(first_pos - WINDOW, 0)
    table = BlockTable + req * stride_table
    k_head = K + kv_head * stride_kh
    v_head = V + kv_head * stride_vh
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    n_lo = lo // BLOCK_N
    n_hi = tl.cdiv(hi, BLOCK_N)
    n_inner = n_lo
    if WINDOW < 0:
        first_end = tl.minimum((q0 // 128 + 1) * 128, q_len)
        inner_end = tl.minimum(
            tl.cdiv(past + first_end, 128) * 128 - E_PAD, first_pos + 1
        )
        n_inner = tl.maximum(tl.minimum(inner_end // BLOCK_N, n_hi), n_lo)
    # This program's chunk of the key blocks.
    chunk = tl.cdiv(n_hi - n_lo, num_splits)
    n_a = n_lo + split * chunk
    n_b = tl.minimum(n_a + chunk, n_hi)
    for n in range(n_a, tl.minimum(n_inner, n_b)):
        if PAGED_SCALAR:
            page = tl.load(table + (n * BLOCK_N) // PAGE).to(tl.int64)
            slot = (n * BLOCK_N) % PAGE + tl.arange(0, BLOCK_N)
            kv_off = slot[:, None] * stride_kp + d[None, :]
            k = tl.load(k_head + page * stride_kb + kv_off)
        else:
            keys = n * BLOCK_N + tl.arange(0, BLOCK_N)
            page = tl.load(table + keys // PAGE).to(tl.int64)
            slot = keys % PAGE
            k = tl.load(
                k_head
                + page[:, None] * stride_kb
                + slot[:, None] * stride_kp
                + d[None, :]
            )
        s = tl.dot(q, tl.trans(k)) * scale_log2
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        if PAGED_SCALAR:
            v = tl.load(v_head + page * stride_vb + kv_off)
        else:
            v = tl.load(
                v_head
                + page[:, None] * stride_vb
                + slot[:, None] * stride_vp
                + d[None, :]
            )
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    for n in range(tl.maximum(n_inner, n_a), n_b):
        keys = n * BLOCK_N + tl.arange(0, BLOCK_N)
        # Unwritten or freed slots must not be read: a zero weight times a
        # NaN value is NaN.
        key_valid = (keys >= lo) & (keys < hi)
        if PAGED_SCALAR:
            page = tl.load(table + (n * BLOCK_N) // PAGE).to(tl.int64)
            slot = (n * BLOCK_N) % PAGE + tl.arange(0, BLOCK_N)
            kv_off = slot[:, None] * stride_kp + d[None, :]
            k = tl.load(
                k_head + page * stride_kb + kv_off, key_valid[:, None], other=0.0
            )
        else:
            page = tl.load(table + keys // PAGE, key_valid, other=0).to(tl.int64)
            slot = keys % PAGE
            k = tl.load(
                k_head
                + page[:, None] * stride_kb
                + slot[:, None] * stride_kp
                + d[None, :],
                key_valid[:, None],
                other=0.0,
            )
        if not FAST:
            s = tl.dot(q, tl.trans(k)) * scale_log2
        col = keys[None, :] - key0[:, None]
        bias = tl.load(
            bias_base + (bias_off[:, None] + keys[None, :]),
            (col >= 0) & (col < E_PAD),
            other=float("-inf"),
        ).to(tl.float32)
        if WINDOW < 0:
            bias = tl.where(col < 0, 0.0, bias)
        if BAND:
            dist = (past + q_idx)[:, None] - keys[None, :]
            bias = tl.where(dist > WINDOW, float("-inf"), bias)
        if FAST:
            s = tl.dot(q, tl.trans(k), bias * (1.4426950408889634 / scale_log2))
            s = s * scale_log2
        else:
            s = s + bias * 1.4426950408889634
        m_new = tl.maximum(m_i, tl.max(s, 1))
        # Rows without a live key so far keep m = -inf: no -inf - -inf.
        m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.math.exp2(m_i - m_ref)
        p = tl.math.exp2(s - m_ref[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        if PAGED_SCALAR:
            v = tl.load(
                v_head + page * stride_vb + kv_off, key_valid[:, None], other=0.0
            )
        else:
            v = tl.load(
                v_head
                + page[:, None] * stride_vb
                + slot[:, None] * stride_vp
                + d[None, :],
                key_valid[:, None],
                other=0.0,
            )
        if FAST:
            pv = _bf16_rne(p)
        else:
            pv = p.to(v.dtype)
        acc = acc * alpha[:, None] + tl.dot(pv, v)
        m_i = m_new

    has_keys = l_i > 0.0
    out = acc / tl.where(has_keys, l_i, 1.0)[:, None]
    lse = tl.where(has_keys, m_i + tl.math.log2(l_i), float("-inf"))
    if GATED:
        # `_gate_sink_kernel`'s arithmetic on the same fp32 values; the select
        # keeps the natural-log LSE rounded before the sink is subtracted.
        lse_n = tl.where(row_valid, lse * 0.6931471805599453, 0.0)
        gate = tl.load(
            Gate
            + tok0 * stride_gate
            + (r_tok * stride_gate + head * D)[:, None]
            + d[None, :],
            row_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        sink = tl.load(
            Sink + tok0 * stride_sink + r_tok * stride_sink + head, row_valid, other=0.0
        ).to(tl.float32)
        out = out * _sigmoid(gate)
        out = out * _sigmoid(lse_n - sink)[:, None]
        tl.store(
            Res
            + tok0 * stride_res
            + (r_tok * stride_res + head * D)[:, None]
            + d[None, :],
            out.to(Res.dtype.element_ty),
            row_valid[:, None],
        )
    else:
        row0 = tok0 + split * num_tokens
        tl.store(
            Out
            + row0 * stride_ot
            + (r_tok * stride_ot + head * stride_oh)[:, None]
            + d[None, :],
            out.to(Out.dtype.element_ty),
            row_valid[:, None],
        )
        lse_scale = tl.where(num_splits > 1, 1.0, 0.6931471805599453)
        tl.store(Lse + row0 + (head * stride_lh + r_tok), lse * lse_scale, row_valid)


@triton.jit
def _bf16_rne(x):
    # fp32 to bf16, round to nearest even, for values that are not NaN: the
    # same bits as `.to(tl.bfloat16)` without its NaN select.
    bits = x.to(tl.uint32, bitcast=True)
    bits = bits + 0x7FFF + ((bits >> 16) & 1)
    return (bits >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)


def rel_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    softmax_scale: float,
    window: int,
    sheared_bias: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
) -> None:
    """Write the fp32 relative attention `out` `(T, H, D)` and its
    natural-log LSE `lse` `(H, T)` of the tokens of each request.

    Each query sees the request's keys up to its own, at most `window`
    positions back (`window` -1: all). `sheared_bias` holds the relative
    logits in the layout of `attention_prologue`; `max_seqlen_q` bounds the
    query lengths. Rows of tokens outside the requests are not written.
    """
    assert lse.stride(1) == 1
    _check_sheared_bias(sheared_bias, q)
    _launch(
        q,
        key_cache,
        value_cache,
        sheared_bias,
        out,
        lse,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        max_seqlen_q,
        softmax_scale,
        window,
        draft=False,
    )


def gated_rel_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    sheared_bias: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    result: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    num_actual_tokens: int,
    softmax_scale: float,
    window: int,
    max_seqlen_k: int = 0,
    max_split_tokens: int = 0,
    far_keys: int = 0,
    far_lens_cpu: torch.Tensor | None = None,
    query_start_cpu: torch.Tensor | None = None,
) -> None:
    """Write the gated bf16 `(T, H * D)` attention output (`gate_sink` of
    `rel_attention`) to `result`. Tokens after the last request's are
    zeroed: `gate_sink` reads their count from `cu_seqlens_q`.

    Full layers given the longest request `max_seqlen_k` split each query
    tile's keys (`plan_prefill_splits`) into fp32 partials of at most
    `max_split_tokens` rows in all, merged with the gate and sink. With
    `far_keys` (see `far_band_attention`) they run as far and band parts,
    given the prefills' host-side far lengths and query starts with key
    splits."""
    num_tokens, num_heads = q.shape[:2]
    nt = num_actual_tokens
    if window < 0 and far_keys > 0 and nt > 0:
        far_band_attention(
            q,
            key_cache,
            value_cache,
            sheared_bias,
            gate,
            sinks,
            result,
            block_table=block_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            far_keys=far_keys,
            num_actual_tokens=nt,
            softmax_scale=softmax_scale,
            extent=sheared_bias.shape[2] - 256,
            far_lens_cpu=far_lens_cpu,
            query_start_cpu=query_start_cpu,
        )
        return
    num_splits = 1
    if window < 0 and max_seqlen_k > 0 and num_tokens > 0:
        num_splits = plan_prefill_splits(
            cache_seqlens.shape[0],
            max_seqlen_q,
            max_seqlen_k,
            num_heads,
            key_cache.shape[2],
            max_split_tokens // num_tokens,
        )
    if num_splits > 1:
        _check_sheared_bias(sheared_bias, q)
        o_part = q.new_empty(
            (num_splits * num_tokens, *q.shape[1:]), dtype=torch.float32
        )
        lse_part = q.new_empty(
            (num_heads, num_splits * num_tokens), dtype=torch.float32
        )
        if nt:
            _launch_prefill(
                q[:nt],
                key_cache,
                value_cache,
                sheared_bias[: nt + 128],
                o_part,
                lse_part,
                block_table,
                cache_seqlens,
                cu_seqlens_q,
                max_seqlen_q,
                softmax_scale,
                window,
                num_splits=num_splits,
                num_tokens=num_tokens,
            )
        _combine(
            o_part,
            lse_part,
            gate,
            sinks,
            result,
            cu_seqlens_q,
            num_splits,
            True,
            block_s=_PREFILL_MAX_SPLITS,
        )
        return
    if window >= 0:
        # Window layers: the gate and sink in the kernel's epilogue.
        if nt:
            _check_sheared_bias(sheared_bias, q)
            _launch_prefill(
                q[:nt],
                key_cache,
                value_cache,
                sheared_bias[: nt + 128],
                result,
                result,
                block_table,
                cache_seqlens,
                cu_seqlens_q,
                max_seqlen_q,
                softmax_scale,
                window,
                gate=gate,
                sinks=sinks,
                result=result,
            )
        if nt < num_tokens:
            result[nt:].zero_()
        return
    out = q.new_empty(q.shape, dtype=torch.float32)
    lse = q.new_empty((num_heads, num_tokens), dtype=torch.float32)
    rel_attention(
        q[:nt],
        key_cache,
        value_cache,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max_seqlen_q,
        softmax_scale=softmax_scale,
        window=window,
        sheared_bias=sheared_bias[: nt + 128],
        out=out[:nt],
        lse=lse[:, :nt],
    )
    gate_sink(out, gate, lse.t(), sinks, result, cu_seqlens_q=cu_seqlens_q)


def plan_prefill_splits(
    num_reqs: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    num_heads: int,
    num_kv_heads: int,
    max_splits: int,
) -> int:
    """Return the key splits of a full-layer prefill launch (see
    `_PREFILL_RESIDENT_PER_CU`): the count, at most `max_splits`, whose
    programs fill the resident slots in the fewest waves for the least
    split cost, from the batch's longest query and key lengths."""
    group = num_heads // num_kv_heads
    units = (
        triton.cdiv(max_seqlen_q, _PREFILL_BLOCK_M // group) * num_kv_heads * num_reqs
    )
    slots = _PREFILL_RESIDENT_PER_CU * num_compute_units()
    cap = min(_PREFILL_MAX_SPLITS, max_splits, max_seqlen_k // _PREFILL_MIN_SPLIT_KEYS)
    best, best_cost = 1, math.inf
    for splits in range(1, max(cap, 1) + 1):
        waves = units * splits / slots
        cost = math.ceil(waves) / waves * (1 + _PREFILL_SPLIT_COST * splits)
        if cost < best_cost:
            best, best_cost = splits, cost
    return best


# Full-layer prefill of long chunks splits each query's keys at the relative
# extent: the keys at least `extent` positions back carry no
# relative logit and run in AITER's asm flash attention (gfx942
# `fwd_hd128_bf16_causal_rtna_group`, 62-65% of the BF16 peak on 4,096-token
# chunks on MI300X, against `_rel_prefill_kernel`'s 51%) over a bf16 copy of them, the
# last `extent` keys of each query as a window of `_rel_prefill_kernel`
# (`BAND`), and `_far_band_combine_kernel` merges both with the gate and
# sink. Queries less than `extent` into their request have no far keys: the
# asm kernel writes them 0 with LSE -inf, which the merge weighs 0. Without
# key splits the asm kernel fills the GPU only from about
# `FAR_MIN_QUERY_LEN` query tokens of one request; with them shorter chunks
# take the route too (`far_route`).
FAR_MIN_QUERY_LEN = 3584
_FAR_GATHER_KEYS = 16
# Key splits of the far part. The asm kernel runs one workgroup of
# `_FAR_TILE` query rows (causal: a head and a tail tile) per head, request
# and tile on one compute unit at a time, so a 4,096-token chunk fills 192 of
# 304 MI300X compute units and a short chunk over many keys a few dozen,
# which walk all its keys. A request's far keys `[0, F)` split instead into
# a rectangle `[0, F - q)` that every query sees (no mask) and the causal
# q x q triangle after it: the rectangle runs in near-equal key slices on
# the non-causal kernel (`fwd_hd128_bf16_rtna_group`, the request's query
# rows replicated per slice), the triangles in one causal call, and
# `_far_band_combine_kernel` merges the slices by LSE with the band. The
# slice count per request comes from a list-scheduling estimate of both
# launches (`_far_run`) over a few target workgroup counts; requests
# with less than `_FAR_MIN_SLICE` rectangle keys run whole in the causal
# call. The replicated query rows and the slices' outputs take at most the
# memory of `_FAR_SPLIT_MAX_KEYS` gathered far keys with the gather itself.
_FAR_SPLIT_MAX_KEYS = 1 << 19
_FAR_TILE = 256
_FAR_MIN_SLICE = 1024
_FAR_MAX_SLICES = 16
_FAR_WAVE_TARGETS = (2, 3, 4, 5, 6, 8)
# Fixed cost of a workgroup in keys of its walk (its Q tile and epilogue),
# and of a split (the second launch, the query replicas, the slices' merge),
# fitted on 128 MI300X shapes (6 wrong choices, 137 us of 187 ms left).
_FAR_WG_KEYS = 512
_FAR_SPLIT_KEYS = 2048
_FAR_BALANCED = 1.25
# The rectangle slices run on AITER's MHA v4 BF16 forward where it exists
# (`far_v4`, gfx942 since ROCm/aiter#7394 and #9603) instead of the v3
# non-causal group kernel: 1.10-1.23x per call over 20-120k keys on MI300X
# (85-94% of the BF16 peak on single 4,096-token chunks). v4 has no causal
# mask (the rectangles need none) and takes power-of-two GQA ratios only,
# so the query heads of a KV head fold into the row axis (`(token, group)`
# rows, the KV head as the head) and a request's slices are its batch
# (per-slice key counts): one launch per split request, its slices of
# equal length but the last. Its keys cost `_FAR_V4_KEY_COST` of v3's in
# the plan, and balanced steps split too (1.10-1.11x on four 4,096-token
# chunks at 20k and 60k keys).
_FAR_V4_KEY_COST = 0.86
# Steps whose chunks are all under `FAR_MIN_QUERY_LEN` take the far/band
# route with key splits when they hold `_FAR_ROUTE_MIN_PAIRS` far
# query-key pairs, `_FAR_ROUTE_SHARE` of them in requests of at least
# `_FAR_ROUTE_MIN_QUERY` query tokens: shorter chunks waste most of the asm
# kernel's 256-row tiles, and fewer pairs its fixed costs (1.03-1.53x over
# the key-split Triton path on such steps, 0.43-0.99x outside the rule).
_FAR_ROUTE_MIN_QUERY = 768
_FAR_ROUTE_MIN_PAIRS = 12 << 20
_FAR_ROUTE_SHARE = 0.8


def far_route(query_lens: list[int], far_lens: list[int]) -> bool:
    """Whether the full layers run a prefill batch with these query lengths
    and far key counts (`max(seq_len - extent, 0)`) as far and band parts."""
    if max(query_lens, default=0) >= FAR_MIN_QUERY_LEN:
        return True
    # Half the split's key budget leaves room for its query replicas
    # (`far_band_attention`).
    if sum(far_lens) > _FAR_SPLIT_MAX_KEYS // 2:
        return False
    total = long = 0
    for ql, fl in zip(query_lens, far_lens):
        # Bottom-right causal pairs of `ql` queries over `fl` far keys.
        pairs = ql * (fl - ql) + ql * (ql + 1) // 2 if fl >= ql else fl * (fl + 1) // 2
        total += pairs
        long += pairs if ql >= _FAR_ROUTE_MIN_QUERY else 0
    return total >= _FAR_ROUTE_MIN_PAIRS and long >= _FAR_ROUTE_SHARE * total


def _far_run(wgs: list[float], slots: int) -> float:
    """Makespan of workgroups taken in order by the first free of `slots`
    compute units."""
    heap = [0.0] * min(slots, len(wgs))
    for w in wgs:
        heapq.heappush(heap, heapq.heappop(heap) + w)
    return max(heap, default=0.0)


def _far_causal_wgs(
    qlens: tuple[int, ...], keys: list[int], num_heads: int
) -> list[float]:
    """The workgroups (keys of their walk) of a causal (bottom-right) group
    launch of `keys[r]` keys per request in dispatch order: one per head,
    request and pair of a head and a tail query tile, head first, then
    request, then tile pair."""
    tiles = [-(-ql // _FAR_TILE) for ql in qlens]
    wgs = []
    for z in range((max(tiles) + 1) // 2):
        for ql, nt, k in zip(qlens, tiles, keys):
            if z >= (nt + 1) // 2:
                continue
            pair = (z,) if nt - 1 - z == z else (z, nt - 1 - z)
            walk = sum(min(k, max(0, k - ql + (i + 1) * _FAR_TILE)) for i in pair)
            wgs += [walk + _FAR_WG_KEYS] * num_heads
    return wgs


def _far_rect_makespan(
    qlens: tuple[int, ...],
    rect: list[int],
    counts: list[int],
    num_heads: int,
    slots: int,
    v4: bool = False,
) -> float:
    """Estimated length in keys of the non-causal launch of the rectangle
    slices: a workgroup per head, slice and query tile, dispatched head
    first, then slice, then tile; with `v4` one launch per request in v3's
    keys (see `_FAR_V4_KEY_COST`)."""
    if v4:
        total = 0.0
        for ql, r_keys, n in zip(qlens, rect, counts):
            if n:
                n, walk = _far_v4_slices(r_keys, n)
                wgs = [walk + _FAR_WG_KEYS] * (-(-ql // _FAR_TILE) * num_heads * n)
                total += _far_run(wgs, slots)
        return total * _FAR_V4_KEY_COST
    ents = []
    for ql, r_keys, n in zip(qlens, rect, counts):
        ents += [
            (-(-ql // _FAR_TILE), r_keys * (j + 1) // n - r_keys * j // n)
            for j in range(n)
        ]
    wgs = [
        keys + _FAR_WG_KEYS
        for z in range(max((t for t, _ in ents), default=0))
        for t, keys in ents
        if z < t
    ]
    return _far_run([w for w in wgs for _ in range(num_heads)], slots)


def _far_v4_slices(r_keys: int, n: int) -> tuple[int, int]:
    """`(slices, keys per slice but the last)` of `r_keys` rectangle keys
    cut into about `n` slices of equal length (see `_FAR_V4_KEY_COST`)."""
    length = -(-r_keys // n)
    return -(-r_keys // length), length


@functools.lru_cache(maxsize=16)
def _far_split_plan(
    qlens: tuple[int, ...],
    flens: tuple[int, ...],
    num_heads: int,
    max_rows: int,
    v4: bool = False,
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """`(slices per request, causal keys per request)` of the far part's key
    split (see `_FAR_SPLIT_MAX_KEYS`), or None to run it in one causal call: no
    request has `_FAR_MIN_SLICE` rectangle keys, no plan replicates at most
    `max_rows` query rows, or none is estimated faster than one call. With
    `v4` the slices run on MHA v4 (see `_FAR_V4_KEY_COST`)."""
    rect = [F - ql if F - ql >= _FAR_MIN_SLICE else 0 for ql, F in zip(qlens, flens)]
    work = sum(-(-ql // _FAR_TILE) * r for ql, r in zip(qlens, rect)) * num_heads
    if not work:
        return None
    tail_k = [F - r for F, r in zip(flens, rect)]
    slots = num_compute_units()
    whole = _far_causal_wgs(qlens, list(flens), num_heads)
    # Two resident workgroups per compute unit hide each other's latency:
    # a single call of at least that many near-equal walks runs at 70-75% of
    # the BF16 peak (three or four 4,096-token chunks at equal context),
    # which no v3 split beat on MI300X (0.94-1.00x); v4 slices do.
    mean = sum(whole) / len(whole)
    if not v4 and len(whole) >= 2 * slots and max(whole) <= _FAR_BALANCED * mean:
        return None
    causal = _far_run(_far_causal_wgs(qlens, tail_k, num_heads), slots)
    best = (_far_run(whole, slots), None)
    for waves in _FAR_WAVE_TARGETS:
        length = max(work / (waves * slots), _FAR_MIN_SLICE)
        counts = [
            min(_FAR_MAX_SLICES, max(1, round(r / length))) if r else 0 for r in rect
        ]
        if v4:
            counts = [_far_v4_slices(r, n)[0] if n else 0 for r, n in zip(rect, counts)]
        if sum(n * ql for n, ql in zip(counts, qlens)) > max_rows:
            continue
        cost = causal + _far_rect_makespan(qlens, rect, counts, num_heads, slots, v4)
        if cost + _FAR_SPLIT_KEYS < best[0]:
            best = (cost + _FAR_SPLIT_KEYS, tuple(counts))
    return None if best[1] is None else (best[1], tuple(tail_k))


@functools.lru_cache(maxsize=16)
def _far_split_meta(
    qlens: tuple[int, ...],
    flens: tuple[int, ...],
    counts: tuple[int, ...],
    tail_k: tuple[int, ...],
    device: torch.device,
    v4: bool = False,
) -> dict:
    """Device metadata of a key-split plan (one pinned upload per step; the
    full layers reuse it). With `v4` the slices are of equal length but the
    last (`_far_v4_slices`), and `v4` lists `(request, slices, slice length,
    offset of its key counts)` of each split request."""
    qs = [0]
    fs = [0]
    for ql, F in zip(qlens, flens):
        qs.append(qs[-1] + ql)
        fs.append(fs[-1] + F)
    rect_q, rect_k, rect_kp, base, row = [0], [0], [], [], 0
    v4_reqs, v4_lens = [], []
    for r, (ql, F, n, tk) in enumerate(zip(qlens, flens, counts, tail_k)):
        base.append(row)
        r_keys = F - tk
        if v4 and n:
            n, length = _far_v4_slices(r_keys, n)
            v4_reqs.append((r, n, length, len(v4_lens)))
            bounds = [min(j * length, r_keys) for j in range(n + 1)]
        else:
            bounds = [r_keys * j // n for j in range(n + 1)] if n else [0]
        for j in range(n):
            lo, hi = bounds[j], bounds[j + 1]
            rect_q.append(rect_q[-1] + ql)
            rect_k.append(rect_k[-1] + hi - lo)
            rect_kp.append(fs[r] + lo)
            if v4:
                v4_lens.append(hi - lo)
        row += n * ql
    if v4:
        counts = list(counts)
        for r, n, _, _ in v4_reqs:
            counts[r] = n
        counts = tuple(counts)
    rect_kp.append(fs[-1])
    tail_c, tail_kp = [0], []
    for r, tk in enumerate(tail_k):
        tail_c.append(tail_c[-1] + tk)
        tail_kp.append(fs[r + 1] - tk)
    tail_kp.append(fs[-1])
    parts = [rect_q, rect_k, rect_kp, tail_c, tail_kp, base, list(counts), v4_lens]
    flat = torch.tensor([x for p in parts for x in p], dtype=torch.int32).pin_memory()
    flat = flat.to(device, non_blocking=True)
    views, off = [], 0
    for p in parts:
        views.append(flat[off : off + len(p)])
        off += len(p)
    return dict(
        rect_cu_q=views[0],
        rect_cu_k=views[1],
        rect_cu_kp=views[2],
        tail_cu_k=views[3],
        tail_cu_kp=views[4],
        rect_base=views[5],
        rect_n=views[6],
        v4_lens=views[7],
        v4=v4_reqs,
        rows=row,
        counts=counts,
        base=base,
        max_rect_k=max(b - a for a, b in zip(rect_k, rect_k[1:])),
        max_tail_k=max(tail_k),
        qs=qs,
        fs=fs,
    )


@functools.cache
def far_v4() -> bool:
    """Whether the far part's rectangle slices run on AITER's MHA v4 BF16
    forward (`_FAR_V4_KEY_COST`): an AITER with `aiter.ops.mha_v4` whose
    dense BF16 row takes per-batch key lengths and exports the LSE on this
    GPU. A small call loads it now, not in the first long prefill."""
    try:
        from aiter.ops.mha_v4 import AttentionFormat, mha_v4
    except ImportError:
        return False
    bf16 = AttentionFormat.BF16
    q = torch.zeros((1, 256, 1, 128), dtype=torch.bfloat16, device="cuda")
    k = torch.zeros((1, 256, 1, 128), dtype=torch.bfloat16, device="cuda")
    lens = torch.full((1,), 256, dtype=torch.int32, device="cuda")
    try:
        mha_v4(q, k, k, bf16, bf16, bf16, return_lse=True, seqlens_k=lens)
    except (NotImplementedError, RuntimeError, ValueError):
        return False
    return True


@functools.cache
def far_band_supported() -> bool:
    """gfx942 with AITER's flash attention enabled (`VLLM_ROCM_USE_AITER=1`,
    `VLLM_ROCM_USE_AITER_MHA` on)."""
    if not (on_gfx942() and rocm_aiter_ops.is_mha_enabled()):
        return False
    # Build (AITER JIT, ~35 s on a fresh cache) and load the asm kernel now,
    # not in the first long prefill.
    q = torch.zeros((128, 3, 128), dtype=torch.bfloat16, device="cuda")
    k = torch.zeros((256, 1, 128), dtype=torch.bfloat16, device="cuda")
    cu_q = torch.tensor([0, 128], dtype=torch.int32, device="cuda")
    cu_k = torch.tensor([0, 256], dtype=torch.int32, device="cuda")
    rocm_aiter_ops.flash_attn_varlen_func(
        q,
        k,
        k,
        cu_q,
        cu_k,
        128,
        256,
        min_seqlen_q=0,
        causal=True,
        window_size=(-1, -1),
        return_lse=True,
    )
    far_v4()
    return True


# Not specialized: the per-request metadata (slices at the batch's decode
# count) and the extent.
@triton.jit(do_not_specialize=["BlockTable", "SeqLens", "extent"])
def _gather_far_kv_kernel(
    K,
    V,
    BlockTable,
    SeqLens,
    CuFar,
    KOut,
    VOut,
    extent,
    stride_kb,
    stride_kp,
    stride_kh,
    stride_vb,
    stride_vp,
    stride_vh,
    stride_table,
    HKV: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Copy keys `[0, seq_len - extent)` (if any) of request `program_id(1)`
    from the paged cache to rows `CuFar[req] + key` of the bf16 `(keys, HKV, D)`
    `KOut` and `VOut`."""
    req = tl.program_id(1)
    keys = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    far = tl.load(SeqLens + req) - extent
    if tl.program_id(0) * BLOCK_N >= far:
        return
    valid = keys < far
    page = tl.load(BlockTable + req * stride_table + keys // PAGE, valid, other=0)
    page = page.to(tl.int64)
    slot = (keys % PAGE)[:, None]
    hd = tl.arange(0, HKV * D)[None, :]
    head = hd // D
    d = hd % D
    k = tl.load(
        K + page[:, None] * stride_kb + slot * stride_kp + head * stride_kh + d,
        valid[:, None],
    )
    v = tl.load(
        V + page[:, None] * stride_vb + slot * stride_vp + head * stride_vh + d,
        valid[:, None],
    )
    row = (tl.load(CuFar + req) + keys).to(tl.int64)[:, None] * (HKV * D) + hd
    tl.store(KOut + row, k.to(KOut.dtype.element_ty), valid[:, None])
    tl.store(VOut + row, v.to(VOut.dtype.element_ty), valid[:, None])


# Not specialized: the LSE head strides (the launch's token count).
@triton.jit(do_not_specialize=["num_reqs", "stride_lf", "stride_lb", "stride_lr"])
def _far_band_combine_kernel(
    OFar,
    LseFar,
    OBand,
    LseBand,
    Gate,
    Sink,
    Y,
    CuSeqlensQ,
    num_reqs,
    stride_lf,
    stride_lb,
    stride_gate,
    stride_sink,
    ORect,
    LseRect,
    RectBase,
    RectN,
    stride_lr,
    H: tl.constexpr,
    D: tl.constexpr,
    RECT: tl.constexpr = False,
    RB: tl.constexpr = 16,
    V4: tl.constexpr = False,
    G: tl.constexpr = 1,
):
    """Merge the far part (bf16 output, natural-log LSE, -inf without keys)
    and the band part (fp32, natural-log LSE; it always has the diagonal
    key) of one token and head, then apply the output gate and attention
    sink. With `RECT` the far part of a request is its causal part `OFar`
    and `RectN[req]` key slices at rows `RectBase[req] + j * query_len` of
    `ORect` (see `_FAR_SPLIT_MAX_KEYS`); with `V4` in MHA v4's folded layout
    (see `_FAR_V4_KEY_COST`): a slice's rows hold the `G` query heads of a KV
    head as `(group, KV head)` and its LSE `(KV head, token, group)`."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    offs_d = tl.arange(0, D)
    y_ptrs = Y + row * H * D + head * D + offs_d
    # Tokens of no request (padding) have no partials.
    if row >= tl.load(CuSeqlensQ + num_reqs):
        tl.store(y_ptrs, tl.zeros([D], Y.dtype.element_ty))
        return
    lf = tl.load(LseFar + head * stride_lf + row)
    of = tl.load(OFar + (row * H + head) * D + offs_d).to(tl.float32)
    if RECT:
        offs_r = tl.arange(0, RB)
        ends = tl.load(CuSeqlensQ + 1 + offs_r, offs_r < num_reqs, other=2**31 - 1)
        req = tl.sum((ends <= row).to(tl.int32))
        t0 = tl.load(CuSeqlensQ + req)
        ql = tl.load(CuSeqlensQ + req + 1) - t0
        rb = tl.load(RectBase + req).to(tl.int64)
        r = rb + row - t0
        if V4:
            o_head = (head % G) * (H // G) + head // G
            l_off = rb * H + (head // G) * G * ql + (row - t0) * G + head % G
            l_step = H * ql
        else:
            o_head = head
            l_off = head * stride_lr + r
            l_step = ql
        for _ in range(tl.load(RectN + req)):
            # Every query of a split request sees its slices' keys.
            lj = tl.load(LseRect + l_off)
            oj = tl.load(ORect + (r * H + o_head) * D + offs_d).to(tl.float32)
            mj = tl.maximum(lf, lj)
            wf = tl.math.exp2((lf - mj) * 1.4426950408889634)
            wj = tl.math.exp2((lj - mj) * 1.4426950408889634)
            of = (of * wf + oj * wj) / (wf + wj)
            lf = mj + tl.math.log2(wf + wj) * 0.6931471805599453
            r += ql
            l_off += l_step
    lb = tl.load(LseBand + head * stride_lb + row)
    m = tl.maximum(lf, lb)
    wf = tl.math.exp2((lf - m) * 1.4426950408889634)
    wb = tl.math.exp2((lb - m) * 1.4426950408889634)
    ob = tl.load(OBand + (row * H + head) * D + offs_d)
    l_sum = wf + wb
    y = (of * wf + ob * wb) / l_sum
    lse = m + tl.math.log2(l_sum) * 0.6931471805599453
    gate = tl.load(Gate + row * stride_gate + head * D + offs_d).to(tl.float32)
    sink = tl.load(Sink + row * stride_sink + head).to(tl.float32)
    y = y * _sigmoid(gate)
    y = y * _sigmoid(lse - sink)
    tl.store(y_ptrs, y.to(Y.dtype.element_ty))


def _far_rect_v4(
    q: torch.Tensor,
    k_far: torch.Tensor,
    v_far: torch.Tensor,
    split: dict,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The rectangle slices of a key-split plan on MHA v4 (see
    `_FAR_V4_KEY_COST`): one launch per split request, its query heads
    folded into rows and its slices as the batch. Returns the output
    `(rows, H, D)` and the flat LSE in the folded layout
    `_far_band_combine_kernel` reads with `V4`."""
    from aiter.ops.mha_v4 import AttentionFormat, mha_v4

    bf16 = AttentionFormat.BF16
    num_tokens, num_heads, head_dim = q.shape
    num_kv_heads = k_far.shape[1]
    g = num_heads // num_kv_heads
    out = q.new_empty((split["rows"], num_heads, head_dim))
    lse = torch.empty(split["rows"] * num_heads, dtype=torch.float32, device=q.device)
    qs, fs = split["qs"], split["fs"]
    kv_row = num_kv_heads * head_dim
    for r, n, length, off in split["v4"]:
        ql = qs[r + 1] - qs[r]
        base = split["base"][r]
        rows = g * ql
        # Row (token, group) and head h of the fold is query head h * g + group;
        # the slices' keys are consecutive `length`-key runs of the gather.
        q_fold = q[qs[r] : qs[r + 1]].unflatten(1, (num_kv_heads, g)).transpose(1, 2)
        q_rep = q_fold.reshape(1, rows, num_kv_heads, head_dim).expand(n, -1, -1, -1)
        shape = (n, length, num_kv_heads, head_dim)
        strides = (length * kv_row, kv_row, head_dim, 1)
        o, lse_r = mha_v4(
            q_rep.contiguous(),
            k_far[fs[r] :].as_strided(shape, strides),
            v_far[fs[r] :].as_strided(shape, strides),
            bf16,
            bf16,
            bf16,
            softmax_scale=softmax_scale,
            out=out[base : base + n * ql].view(n, rows, num_kv_heads, head_dim),
            return_lse=True,
            seqlens_k=split["v4_lens"][off : off + n],
        )
        lse[base * num_heads : (base + n * ql) * num_heads].copy_(lse_r.flatten())
    return out, lse


def far_band_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    sheared_bias: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    result: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    far_keys: int,
    num_actual_tokens: int,
    softmax_scale: float,
    extent: int,
    far_lens_cpu: torch.Tensor | None = None,
    query_start_cpu: torch.Tensor | None = None,
) -> None:
    """`gated_rel_attention` of a full layer as far and band parts (see
    `FAR_MIN_QUERY_LEN`): `far_keys` is the sum over the requests of
    `max(seq_len - extent, 0)`, at least 1. Given the requests' host-side
    far lengths and query starts, the far part runs in key splits
    (`_far_split_plan`)."""
    num_tokens, num_heads, head_dim = q.shape
    nt = num_actual_tokens
    page, num_kv_heads = key_cache.shape[1:3]
    num_reqs = cache_seqlens.shape[0]
    _check_sheared_bias(sheared_bias, q)
    far_lens = (cache_seqlens - extent).clamp_(min=0)
    cu_far = torch.zeros(num_reqs + 1, dtype=torch.int32, device=q.device)
    torch.cumsum(far_lens, 0, dtype=torch.int32, out=cu_far[1:])
    host = far_lens_cpu is not None and query_start_cpu is not None
    v4 = host and far_v4()
    # MHA v4's last slice of a request may cover a few keys past it (equal
    # slice strides); its key count keeps them unread, the padding in bounds.
    pad = _FAR_TILE if v4 else 0
    k_far = q.new_empty((far_keys + pad, num_kv_heads, head_dim))
    v_far = q.new_empty((far_keys + pad, num_kv_heads, head_dim))
    max_far = max_seqlen_k - extent
    _gather_far_kv_kernel[(triton.cdiv(max_far, _FAR_GATHER_KEYS), num_reqs)](
        key_cache,
        value_cache,
        block_table,
        cache_seqlens,
        cu_far,
        k_far,
        v_far,
        extent,
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        block_table.stride(0),
        HKV=num_kv_heads,
        D=head_dim,
        PAGE=page,
        BLOCK_N=_FAR_GATHER_KEYS,
        num_warps=4,
    )
    split = None
    if host:
        qs = query_start_cpu.tolist()
        qlens = tuple(b - a for a, b in zip(qs, qs[1:]))
        flens = tuple(far_lens_cpu.tolist())
        # The replicated query rows and slice outputs stay within the split's
        # memory budget (bf16 Q and output rows against K/V keys).
        kv_bytes = 4 * num_kv_heads * head_dim
        max_rows = (
            (_FAR_SPLIT_MAX_KEYS - far_keys)
            * kv_bytes
            // (4 * num_heads * (head_dim + 1))
        )
        plan = _far_split_plan(qlens, flens, num_heads, max_rows, v4)
        if plan is not None:
            split = _far_split_meta(qlens, flens, *plan, q.device, v4)
    rect = None
    if split is None:
        out_far, lse_far = rocm_aiter_ops.flash_attn_varlen_func(
            q[:nt],
            k_far,
            v_far,
            cu_seqlens_q,
            cu_far,
            max_seqlen_q,
            max_far,
            min_seqlen_q=0,
            softmax_scale=softmax_scale,
            causal=True,
            window_size=(-1, -1),
            return_lse=True,
        )[:2]
    else:
        # The slices and causal parts address the gathered keys through
        # `cu_seqlens_k_padded` (their starts), their lengths through
        # `cu_seqlens_k`.
        out_far, lse_far = rocm_aiter_ops.flash_attn_varlen_func(
            q[:nt],
            k_far,
            v_far,
            cu_seqlens_q,
            split["tail_cu_k"],
            max_seqlen_q,
            split["max_tail_k"],
            min_seqlen_q=0,
            softmax_scale=softmax_scale,
            causal=True,
            window_size=(-1, -1),
            return_lse=True,
            cu_seqlens_k_padded=split["tail_cu_kp"],
        )[:2]
    if split is not None and split["v4"]:
        rect = _far_rect_v4(q, k_far, v_far, split, softmax_scale)
    elif split is not None:
        q_rep = q.new_empty((split["rows"], *q.shape[1:]))
        qs = split["qs"]
        for r, n in enumerate(split["counts"]):
            if n:
                ql = qs[r + 1] - qs[r]
                base = split["base"][r]
                q_rep[base : base + n * ql].view(n, ql, *q.shape[1:]).copy_(
                    q[qs[r] : qs[r + 1]].unsqueeze(0).expand(n, -1, -1, -1)
                )
        rect = rocm_aiter_ops.flash_attn_varlen_func(
            q_rep,
            k_far,
            v_far,
            split["rect_cu_q"],
            split["rect_cu_k"],
            max_seqlen_q,
            split["max_rect_k"],
            min_seqlen_q=0,
            softmax_scale=softmax_scale,
            causal=False,
            window_size=(-1, -1),
            return_lse=True,
            cu_seqlens_k_padded=split["rect_cu_kp"],
        )[:2]
    out_band = q.new_empty((nt, num_heads, head_dim), dtype=torch.float32)
    lse_band = q.new_empty((num_heads, nt), dtype=torch.float32)
    _launch_prefill(
        q[:nt],
        key_cache,
        value_cache,
        sheared_bias[: nt + 128],
        out_band,
        lse_band,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        max_seqlen_q,
        softmax_scale,
        extent - 1,
        band=True,
    )
    _far_band_combine_kernel[(num_tokens, num_heads)](
        out_far,
        lse_far,
        out_band,
        lse_band,
        gate,
        sinks,
        result,
        cu_seqlens_q,
        num_reqs,
        lse_far.stride(0),
        lse_band.stride(0),
        gate.stride(0),
        sinks.stride(0),
        *(
            (lse_far, lse_far, lse_far, lse_far, 0)
            if rect is None
            else (
                rect[0],
                rect[1],
                split["rect_base"],
                split["rect_n"],
                rect[1].stride(0),
            )
        ),
        H=num_heads,
        D=head_dim,
        RECT=rect is not None,
        V4=rect is not None and bool(split["v4"]),
        G=num_heads // num_kv_heads,
        RB=16 if rect is None else max(16, triton.next_power_of_2(num_reqs)),
        num_warps=1,
        enable_fp_fusion=False,
    )


def max_split_query_len(num_heads: int, num_kv_heads: int) -> int:
    """Return the most query tokens per request that split-KV decode takes;
    batches with longer requests run `gated_rel_attention` (unsplit)."""
    return _DECODE_BLOCK_M // triton.next_power_of_2(num_heads // num_kv_heads)


def plan_decode_attention(
    is_local: bool,
    num_reqs: int,
    max_query_len: int,
    num_heads: int,
    num_kv_heads: int,
    rel_extent: int,
) -> int:
    """Return the split count of `rel_decode_attention` (or
    `block_decode_attention`), or 0 to use `gated_rel_attention`.

    A split-KV program holds all queries of one request for one KV head.
    Local layers (`rel_extent`: the window) split the key blocks of the
    window, full layers the whole context, so that the batch launches two
    programs per compute unit. The count depends only on the batch, not the
    KV lengths, so it holds for every replay of a CUDA graph.
    """
    if max_query_len > max_split_query_len(num_heads, num_kv_heads):
        return 0
    work = max(1, num_reqs * num_kv_heads)
    num_cus = num_compute_units()
    max_splits = _MAX_SPLITS
    if is_local:
        # One key block of the window per split, at most.
        max_splits = triton.cdiv(rel_extent - 1, _BLOCK_N) + 1
    return max(1, min(max_splits, _SPLIT_PROGRAMS_PER_CU * num_cus // work))


def rel_decode_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    rel_logits: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    out: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    num_actual_tokens: int,
    softmax_scale: float,
    is_local: bool,
    num_splits: int,
) -> None:
    """Write the gated bf16 `(T, H * D)` attention output for small batches.

    Split-KV relative attention (see `plan_decode_attention`) reading the
    sheared relative logits; a second launch merges the fp32 partials and
    applies the output gate and attention sink. Tokens after the last
    request's are zeroed: the merge reads their count from `cu_seqlens_q`,
    so this also holds when a CUDA graph is replayed on a smaller batch.
    """
    num_tokens = q.shape[0]
    assert num_actual_tokens <= num_tokens
    assert gate.stride(1) == sinks.stride(1) == 1
    assert out.shape == gate.shape and out.is_contiguous()
    _check_sheared_bias(rel_logits, q)
    extent = rel_logits.shape[2] - 256
    o_part, lse_part = _launch(
        q,
        key_cache,
        value_cache,
        rel_logits,
        None,
        None,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        max_query_len,
        softmax_scale,
        extent - 1 if is_local else -1,
        draft=False,
        num_splits=num_splits,
    )
    _combine(o_part, lse_part, gate, sinks, out, cu_seqlens_q, num_splits, True)


def block_decode_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    out: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    block: int,
    window: int,
    num_splits: int,
) -> None:
    """Write the bf16 `(T, H * D)` attention of each `block`-token request
    to `out`: every query sees the request's keys up to its last one, or the
    last `window` of them if `window` (the DSpark draft block attention).

    Split-KV like `rel_decode_attention`, without the relative logits, gate
    and sink; a single split writes `out` directly.
    """
    num_tokens, num_heads, head_dim = q.shape
    assert out.is_contiguous()
    single = num_splits == 1
    out_3d = out.view(num_tokens, num_heads, head_dim)
    # Draft launches read no bias, so `q` stands in for it. A single split
    # writes `out` directly; as a draft launch it stores no LSE, so `out_3d`
    # stands in for the LSE buffer too.
    o_part, lse_part = _launch(
        q,
        key_cache,
        value_cache,
        q,
        out_3d if single else None,
        out_3d if single else None,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        block,
        head_dim**-0.5,
        window - 1 if window > 0 else -1,
        draft=True,
        num_splits=num_splits,
    )
    if not single:
        # Ungated: `out` stands in for the gate and sinks.
        _combine(o_part, lse_part, out, out, out, cu_seqlens_q, num_splits, False)


def _check_sheared_bias(sheared_bias: torch.Tensor, q: torch.Tensor) -> None:
    assert sheared_bias.shape[1] == q.shape[1] and sheared_bias.stride(2) == 1
    assert sheared_bias.shape[2] % 128 == 0


def _launch(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    bias: torch.Tensor,
    out: torch.Tensor | None,
    lse: torch.Tensor | None,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    softmax_scale: float,
    window: int,
    draft: bool,
    num_splits: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch `_rel_attention_kernel` and return `(out, lse)`.

    Without `out` and `lse` this is split-KV over `num_splits` programs:
    the fp32 partial outputs `(num_splits * T, H, D)` and their log2 LSEs
    `(H, num_splits * T)` are allocated here.
    """
    num_tokens, num_heads, head_dim = q.shape
    page, num_kv_heads = key_cache.shape[1:3]
    group = num_heads // num_kv_heads
    assert q.stride(2) == key_cache.stride(3) == value_cache.stride(3) == 1
    block_h = triton.next_power_of_2(group)
    # Rows (tokens x heads) per program: at least one 16-row MFMA tile.
    block_m = min(128, max(16, triton.next_power_of_2(max_seqlen_q * block_h)))
    block_q = max(1, block_m // block_h)
    num_reqs = cache_seqlens.shape[0]
    split = out is None or lse is None
    # Only draft launches store no LSE, so only they may pass `out` for it.
    assert split or draft or lse is not out
    if split:
        assert max_seqlen_q <= block_q and num_splits > 0
        out = q.new_empty((num_splits * num_tokens, *q.shape[1:]), dtype=torch.float32)
        lse = q.new_empty((num_heads, num_splits * num_tokens), dtype=torch.float32)
        grid = (num_splits, num_kv_heads, num_reqs)
    else:
        grid = (triton.cdiv(max_seqlen_q, block_q), num_kv_heads, num_reqs)
    assert out is not None and lse is not None
    assert out.stride(2) == 1
    if num_tokens == 0:
        return out, lse
    if not split and not draft:
        _launch_prefill(
            q,
            key_cache,
            value_cache,
            bias,
            out,
            lse,
            block_table,
            cache_seqlens,
            cu_seqlens_q,
            max_seqlen_q,
            softmax_scale,
            window,
        )
        return out, lse
    _rel_attention_kernel[grid](
        q,
        key_cache,
        value_cache,
        bias,
        out,
        lse,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        softmax_scale * _LOG2E,
        num_splits,
        num_tokens,
        q.stride(0),
        q.stride(1),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        bias.stride(0),
        bias.stride(1),
        out.stride(0),
        out.stride(1),
        lse.stride(0),
        block_table.stride(0),
        GROUP=group,
        D=head_dim,
        PAGE=page,
        E_PAD=bias.shape[2],
        WINDOW=window,
        DRAFT=draft,
        SPLIT=split,
        BLOCK_Q=block_q,
        BLOCK_H=block_h,
        BLOCK_N=_BLOCK_N,
        num_warps=4 if block_m <= 64 else 8,
        num_stages=1,
    )
    return out, lse


def _launch_prefill(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    bias: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    softmax_scale: float,
    window: int,
    num_splits: int = 1,
    num_tokens: int = 0,
    band: bool = False,
    gate: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    result: torch.Tensor | None = None,
) -> None:
    """Launch `_rel_prefill_kernel` over query tiles of `BLOCK_M // group`
    tokens, each with `num_splits` programs over chunks of its keys (the
    partials' rows per split: `num_tokens`). One tile size for every query
    length: a shorter one for short queries would be a kernel variant first
    compiled mid-serving. With `result` (window layers, one split) the
    kernel writes `gate_sink`'s output there; `out` and `lse` are unused."""
    num_heads, head_dim = q.shape[1:]
    gated = result is not None
    assert not gated or (window >= 0 and num_splits == 1 and not band)
    if gated:
        assert gate is not None and sinks is not None and result.is_contiguous()
        assert gate.stride(1) == sinks.stride(1) == 1
    page, num_kv_heads = key_cache.shape[1:3]
    group = num_heads // num_kv_heads
    block_m = _PREFILL_BLOCK_M
    block_n = _PREFILL_LOCAL_BLOCK_N if window >= 0 else _PREFILL_BLOCK_N
    grid = (
        triton.cdiv(max_seqlen_q, block_m // group) * num_splits,
        num_kv_heads,
        cache_seqlens.shape[0],
    )
    _rel_prefill_kernel[grid](
        q,
        key_cache,
        value_cache,
        bias,
        out,
        lse,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        gate if gated else q,
        sinks if gated else q,
        result if gated else q,
        softmax_scale * _LOG2E,
        cache_seqlens.shape[0],
        num_splits,
        num_tokens,
        q.stride(0),
        q.stride(1),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        bias.stride(0),
        bias.stride(1),
        out.stride(0),
        out.stride(1),
        lse.stride(0),
        block_table.stride(0),
        gate.stride(0) if gated else 0,
        sinks.stride(0) if gated else 0,
        result.stride(0) if gated else 0,
        GROUP=group,
        D=head_dim,
        PAGE=page,
        E_PAD=bias.shape[2],
        WINDOW=window,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BAND=band,
        FAST=window >= 0,
        GATED=gated,
        num_warps=4,
        num_stages=1,
        waves_per_eu=2,
    )


# Not specialized: the partials' LSE head stride (a prefill launch's split
# count x token count) is any number.
@triton.jit(do_not_specialize=["num_reqs", "num_splits", "num_tokens", "stride_lh"])
def _split_combine_kernel(
    OPart,
    LsePart,
    Gate,
    Sink,
    Y,
    CuSeqlensQ,
    num_reqs,
    num_splits,
    num_tokens,
    stride_lh,
    stride_gate,
    stride_sink,
    H: tl.constexpr,
    D: tl.constexpr,
    GATED: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Merge the split partials of one token and head, then apply the output
    gate and attention sink if `GATED`."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    offs_d = tl.arange(0, D)
    y_ptrs = Y + row * H * D + head * D + offs_d
    # Tokens of no request (padding) have no partials.
    if row >= tl.load(CuSeqlensQ + num_reqs):
        tl.store(y_ptrs, tl.zeros([D], Y.dtype.element_ty))
        return
    m_i = tl.full([1], float("-inf"), tl.float32)
    l_i = tl.zeros([1], tl.float32)
    acc = tl.zeros([D], tl.float32)
    for first in range(0, num_splits, BLOCK_S):
        splits = first + tl.arange(0, BLOCK_S)
        part = splits * num_tokens + row
        lse = tl.load(
            LsePart + head * stride_lh + part, splits < num_splits, other=float("-inf")
        )
        m_new = tl.maximum(m_i, tl.max(lse, 0))
        # Splits without keys have LSE -inf and weight 0: no -inf - -inf.
        m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.math.exp2(m_i - m_ref)
        w = tl.math.exp2(lse - m_ref)
        o = tl.load(
            OPart + (part * H + head)[:, None] * D + offs_d[None, :],
            (w > 0.0)[:, None],
            other=0.0,
        )
        acc = acc * alpha + tl.sum(o * w[:, None], 0)
        l_i = l_i * alpha + tl.sum(w, 0)
        m_i = m_new
    # Requests without keys come out zero.
    has_keys = l_i > 0.0
    y = acc / tl.where(has_keys, l_i, 1.0)
    if GATED:
        gate = tl.load(Gate + row * stride_gate + head * D + offs_d).to(tl.float32)
        sink = tl.load(Sink + row * stride_sink + head).to(tl.float32)
        lse_e = tl.where(
            has_keys, (m_i + tl.math.log2(l_i)) * 0.6931471805599453, float("-inf")
        )
        y = y * _sigmoid(gate)
        y = y * _sigmoid(lse_e - sink)
    tl.store(y_ptrs, y.to(Y.dtype.element_ty))


def _combine(
    o_part: torch.Tensor,
    lse_part: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    num_splits: int,
    gated: bool,
    block_s: int = 0,
) -> None:
    num_heads, head_dim = o_part.shape[1:]
    num_tokens = o_part.shape[0] // num_splits
    if num_tokens == 0:
        return
    _split_combine_kernel[(num_tokens, num_heads)](
        o_part,
        lse_part,
        gate,
        sinks,
        out,
        cu_seqlens_q,
        # The last entry counts the tokens of all requests.
        cu_seqlens_q.shape[0] - 1,
        num_splits,
        num_tokens,
        lse_part.stride(0),
        gate.stride(0),
        sinks.stride(0),
        H=num_heads,
        D=head_dim,
        GATED=gated,
        # Splits merged per iteration: few splits come with large batches.
        # Prefill passes its most splits: one variant for every count.
        BLOCK_S=block_s or (4 if num_splits <= 4 else 64),
        num_warps=1,
        enable_fp_fusion=False,
    )


@triton.jit
def _sigmoid(x):
    return 1.0 / (1.0 + tl.math.exp2(-x * 1.4426950408889634))


@triton.jit(do_not_specialize=["num_reqs"])
def _gate_sink_kernel(
    X,
    Gate,
    LSE,
    Sink,
    Y,
    CuSeqlensQ,
    num_reqs,
    stride_x,
    stride_gate,
    stride_lse_t,
    stride_lse_h,
    stride_sink,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    PADDED: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < H * D
    # Tokens of no request (padding) come out zero, whatever their gate.
    if PADDED:
        num_tokens = tl.load(CuSeqlensQ + num_reqs)
        if row >= num_tokens:
            zeros = tl.zeros([BLOCK], Y.dtype.element_ty)
            tl.store(Y + row * H * D + col, zeros, mask)
            return
    head = col // D
    x = tl.load(X + row * stride_x + col, mask, other=0)
    gate = tl.load(Gate + row * stride_gate + col, mask, other=0).to(tl.float32)
    lse = tl.load(LSE + row * stride_lse_t + head * stride_lse_h, mask, other=0)
    sink = tl.load(Sink + row * stride_sink + head, mask, other=0).to(tl.float32)
    result = x.to(tl.float32) * _sigmoid(gate)
    result = result * _sigmoid(lse.to(tl.float32) - sink)
    tl.store(Y + row * H * D + col, result, mask)


def gate_sink(
    output: torch.Tensor,
    gate: torch.Tensor,
    lse: torch.Tensor,
    sinks: torch.Tensor,
    result: torch.Tensor,
    cu_seqlens_q: torch.Tensor | None = None,
) -> None:
    """Write bf16 `output * sigmoid(gate) * sigmoid(lse - sink)` per head to
    `result`.

    `gate` and `result` are `(T, H * D)`, `sinks` and `lse` are
    `(T, H)` and `output` is `(T, H, D)`. With `cu_seqlens_q`, the tokens
    after its last entry are zeroed without reading their inputs, so this
    also holds when a CUDA graph is replayed on a smaller batch.
    """
    num_tokens, num_heads = sinks.shape
    assert lse.shape == (num_tokens, num_heads)
    assert output.shape[1] == num_heads and output.is_contiguous()
    assert gate.stride(1) == sinks.stride(1) == 1
    assert result.shape == gate.shape and result.is_contiguous()
    width = gate.shape[1]
    padded = cu_seqlens_q is not None
    num_reqs = 0 if cu_seqlens_q is None else cu_seqlens_q.shape[0] - 1
    _gate_sink_kernel[(num_tokens, triton.cdiv(width, 512))](
        output,
        gate,
        lse,
        sinks,
        result,
        # Read only if `padded`; `sinks` stands in otherwise.
        sinks if cu_seqlens_q is None else cu_seqlens_q,
        num_reqs,
        output.stride(0),
        gate.stride(0),
        lse.stride(0),
        lse.stride(1),
        sinks.stride(0),
        num_heads,
        width // num_heads,
        512,
        padded,
        enable_fp_fusion=False,
    )


@triton.jit
def _log_scaling_tau_kernel(
    Pos,
    Out,
    n,
    FLOOR: tl.constexpr,
    ALPHA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pos = tl.load(Pos + i, i < n, other=0)
    ratio = tl.maximum((pos + 1).to(tl.float32) * (1.0 / FLOOR), 1.0)
    tau = 1.0 + ALPHA * tldevice.log(ratio)
    tl.store(Out + i, tau, i < n)


def compute_log_scaling_tau(
    positions: torch.Tensor, n_floor: int, alpha: float
) -> torch.Tensor:
    """Return fp32 `1 + alpha * log(max((positions + 1) / n_floor, 1))`."""
    output = torch.empty(positions.shape, device=positions.device, dtype=torch.float32)
    n = positions.numel()
    _log_scaling_tau_kernel[(triton.cdiv(n, 256),)](
        positions, output, n, n_floor, alpha, 256, enable_fp_fusion=False
    )
    return output
