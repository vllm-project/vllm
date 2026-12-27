# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton canvas-context attention for single- and double-forward drafting on
AMD (gfx942 / MI300X).

Same semantics as the CUDA path's non-causal `flash_attn_varlen_func`: each
request's `rows` canvas queries attend non-causally to its cached keys
[lower, context_len), returning out [R*rows, Hq, D] in the query dtype and
lse [Hq, R*rows] in fp32 (natural log). With a sliding window W, row i sees
keys >= context_len + i - (W - 1). Split-K over the key range, partials merged
by LSE; static grid and buffers, so it is graph-capturable. One program is
(request, kv head, split), with all GROUP*rows query rows of that kv head as
one tl.dot tile."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _canvas_ctx_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    bt_ptr,
    ctx_ptr,
    out_ptr,
    lse_ptr,
    stride_qt,
    stride_qh,
    stride_kb,
    stride_kp,
    stride_kh,
    stride_vb,
    stride_vp,
    stride_vh,
    stride_bt,
    stride_os,
    stride_ot,
    stride_oh,
    stride_ls,
    stride_lh,
    scale,
    window,
    ROWS: tl.constexpr,
    GROUP: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    BS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLITS: tl.constexpr,
):
    r = tl.program_id(0)
    kvh = tl.program_id(1)
    sp = tl.program_id(2)
    m = tl.arange(0, M)
    valid_m = m < GROUP * ROWS
    gi = m // ROWS
    row = m % ROWS
    head = kvh * GROUP + gi
    tok = r * ROWS + row
    d = tl.arange(0, D)
    ctx = tl.load(ctx_ptr + r)
    q = tl.load(
        q_ptr + tok[:, None] * stride_qt + head[:, None] * stride_qh + d[None, :],
        mask=valid_m[:, None],
        other=0.0,
    )
    # Per-row lower bound on visible keys
    if window > 0:
        lower = ctx + row - (window - 1)
        lo = tl.maximum(ctx - window - ROWS, 0)  # earliest key any row can see
    else:
        lower = tl.zeros([M], dtype=tl.int32)
        lo = 0
    span = ctx - lo
    chunk = tl.cdiv(tl.cdiv(span, SPLITS), BLOCK_N) * BLOCK_N
    start = lo + sp * chunk
    end = tl.minimum(start + chunk, ctx)
    m_i = tl.zeros([M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([M], dtype=tl.float32)
    acc = tl.zeros([M, D], dtype=tl.float32)
    n_off = tl.arange(0, BLOCK_N)
    for n0 in range(start, end, BLOCK_N):
        n = n0 + n_off
        in_n = n < end
        blk = tl.load(bt_ptr + r * stride_bt + n // BS, mask=in_n, other=0).to(tl.int64)
        pos = n % BS
        k = tl.load(
            k_ptr
            + blk[:, None] * stride_kb
            + pos[:, None] * stride_kp
            + kvh * stride_kh
            + d[None, :],
            mask=in_n[:, None],
            other=0.0,
        )
        v = tl.load(
            v_ptr
            + blk[:, None] * stride_vb
            + pos[:, None] * stride_vp
            + kvh * stride_vh
            + d[None, :],
            mask=in_n[:, None],
            other=0.0,
        )
        s = tl.dot(q, tl.trans(k)) * scale
        vis = in_n[None, :] & (n[None, :] >= lower[:, None]) & valid_m[:, None]
        s = tl.where(vis, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new > float("-inf"), m_new, 0.0)
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    has = l_i > 0
    lse = tl.where(has, m_i + tl.log(tl.where(has, l_i, 1.0)), float("-inf"))
    out = acc / tl.where(has, l_i, 1.0)[:, None]
    tl.store(
        out_ptr
        + sp * stride_os
        + tok[:, None] * stride_ot
        + head[:, None] * stride_oh
        + d[None, :],
        out,
        mask=valid_m[:, None],
    )
    tl.store(lse_ptr + sp * stride_ls + head * stride_lh + tok, lse, mask=valid_m)


@triton.jit
def _canvas_combine_kernel(
    po_ptr,
    pl_ptr,
    out_ptr,
    lse_ptr,
    stride_ps,
    stride_pt,
    stride_ph,
    stride_ls,
    stride_lh,
    stride_ot,
    stride_oh,
    T,
    SPLITS: tl.constexpr,
    SPLITS_P: tl.constexpr,
    D: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    s = tl.arange(0, SPLITS_P)
    d = tl.arange(0, D)
    ls = tl.load(
        pl_ptr + s * stride_ls + h * stride_lh + t, mask=s < SPLITS, other=float("-inf")
    )
    mx = tl.max(ls, 0)
    mx_safe = tl.where(mx > float("-inf"), mx, 0.0)
    w = tl.exp(ls - mx_safe)
    tot = tl.sum(w, 0)
    po = tl.load(
        po_ptr + s[:, None] * stride_ps + t * stride_pt + h * stride_ph + d[None, :],
        mask=(s < SPLITS)[:, None],
        other=0.0,
    )
    o = tl.sum(po * w[:, None], 0) / tl.where(tot > 0, tot, 1.0)
    tl.store(
        out_ptr + t * stride_ot + h * stride_oh + d, o.to(out_ptr.dtype.element_ty)
    )
    tl.store(
        lse_ptr + h * T + t,
        tl.where(tot > 0, mx_safe + tl.log(tl.where(tot > 0, tot, 1.0)), float("-inf")),
    )


_BUFFERS = {}
_OUTS = {}


def canvas_context_triton(
    q,
    key_cache,
    value_cache,
    seqused_k,
    block_table,
    scale,
    rows,
    window=None,
    splits=8,
    block_n=64,
    num_warps=4,
    num_stages=1,
):
    """`flash_attn_varlen_func(causal=False)` semantics. key_cache and
    value_cache are [blocks, block, kv_heads, D] views."""
    T, Hq, D = q.shape
    R = block_table.shape[0]
    Hkv = key_cache.shape[2]
    g = Hq // Hkv
    M = triton.next_power_of_2(g * rows)
    key = (q.device, splits, T, Hq, D)
    if key not in _BUFFERS:  # static buffers keep graph replays valid
        _BUFFERS[key] = (
            torch.empty(splits, T, Hq, D, device=q.device, dtype=torch.float32),
            torch.empty(splits, Hq, T, device=q.device, dtype=torch.float32),
        )
    po, pl = _BUFFERS[key]
    _canvas_ctx_kernel[(R, Hkv, splits)](
        q,
        key_cache,
        value_cache,
        block_table,
        seqused_k,
        po,
        pl,
        q.stride(0),
        q.stride(1),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        block_table.stride(0),
        po.stride(0),
        po.stride(1),
        po.stride(2),
        pl.stride(0),
        pl.stride(1),
        scale,
        int(window or 0),
        ROWS=rows,
        GROUP=g,
        M=M,
        D=D,
        BS=key_cache.shape[1],
        BLOCK_N=block_n,
        SPLITS=splits,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    out_key = (q.device, T, Hq, D, q.dtype)
    if out_key not in _OUTS:
        _OUTS[out_key] = (
            torch.empty(T, Hq, D, device=q.device, dtype=q.dtype),
            torch.empty(Hq, T, device=q.device, dtype=torch.float32),
        )
    out, lse = _OUTS[out_key]
    _canvas_combine_kernel[(T, Hq)](
        po,
        pl,
        out,
        lse,
        po.stride(0),
        po.stride(1),
        po.stride(2),
        pl.stride(0),
        pl.stride(1),
        out.stride(0),
        out.stride(1),
        T,
        SPLITS=splits,
        SPLITS_P=triton.next_power_of_2(splits),
        D=D,
        num_warps=2,
    )
    return out, lse
