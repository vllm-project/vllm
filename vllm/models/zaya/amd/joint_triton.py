# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Joint single-forward decode attention for AMD (gfx942 / MI300X): each
request's verify rows and canvas-context rows in one pass over its paged KV,
so the cache is read once per step instead of twice.

Per request (uniform decode, V scheduled rows, anchor = the first scheduled
row's position, ctx = anchor + 1):
- verify row j (position anchor + j): causal over keys [lo_j, anchor + j],
  output final (normalised);
- canvas row i: non-causal over cached keys [lo_i, ctx), output plus
  natural-log LSE for the canvas self-attention merge.
With a sliding window W, lo_j = pos_j - (W - 1) and lo_i = ctx + i - (W - 1);
otherwise 0. Split-K over the key range, partials merged by the canvas combine
kernel; static grid and buffers, so it is graph-capturable.
"""

import torch

from vllm.triton_utils import tl, triton

from .canvas_triton import _canvas_combine_kernel


@triton.jit
def _joint_kernel(
    qv_ptr,
    qc_ptr,
    k_ptr,
    v_ptr,
    bt_ptr,
    anchor_ptr,
    out_ptr,
    lse_ptr,
    stride_qvt,
    stride_qvh,
    stride_qct,
    stride_qch,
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
    NV,
    scale,
    window,
    V: tl.constexpr,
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
    VQ: tl.constexpr = GROUP * V
    is_v = m < VQ
    is_c = (m >= VQ) & (m < VQ + GROUP * ROWS)
    valid_m = is_v | is_c
    mv = tl.minimum(m, VQ - 1)
    mc = tl.maximum(m - VQ, 0)
    gi = tl.where(is_v, mv // V, mc // ROWS)
    j = mv % V
    i = mc % ROWS
    head = kvh * GROUP + gi
    anchor = tl.load(anchor_ptr + r)
    ctx = anchor + 1
    d = tl.arange(0, D)
    qv = tl.load(
        qv_ptr
        + (r * V + j)[:, None] * stride_qvt
        + head[:, None] * stride_qvh
        + d[None, :],
        mask=is_v[:, None],
        other=0.0,
    )
    qc = tl.load(
        qc_ptr
        + (r * ROWS + i)[:, None] * stride_qct
        + head[:, None] * stride_qch
        + d[None, :],
        mask=is_c[:, None],
        other=0.0,
    )
    q = qv + qc
    upper = tl.where(is_v, anchor + j + 1, ctx)  # exclusive
    if window > 0:
        lower_c = ctx + i - (window - 1)
        lower = tl.where(is_v, anchor + j - (window - 1), lower_c)
        lo = tl.maximum(ctx - window - ROWS, 0)
    else:
        lower = tl.zeros([M], dtype=tl.int32)
        lo = 0
    hi = anchor + V  # = seq_len
    span = hi - lo
    chunk = tl.cdiv(tl.cdiv(span, SPLITS), BLOCK_N) * BLOCK_N
    start = lo + sp * chunk
    end = tl.minimum(start + chunk, hi)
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
        vis = (
            in_n[None, :]
            & (n[None, :] >= lower[:, None])
            & (n[None, :] < upper[:, None])
            & valid_m[:, None]
        )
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
    row = tl.where(
        is_v, r * V + j, NV + r * ROWS + i
    )  # joint row: verify rows first, then canvas rows
    tl.store(
        out_ptr
        + sp * stride_os
        + row[:, None] * stride_ot
        + head[:, None] * stride_oh
        + d[None, :],
        out,
        mask=valid_m[:, None],
    )
    tl.store(lse_ptr + sp * stride_ls + head * stride_lh + row, lse, mask=valid_m)


_BUF = {}


def joint_attention_triton(
    q_verify,
    q_canvas,
    key_cache,
    value_cache,
    block_table,
    anchors,
    scale,
    verify_rows,
    canvas_rows,
    window=None,
    splits=None,
    block_n=32,
    num_warps=4,
):
    """Returns out_verify [Nv, Hq, D], canvas_context [Nc, Hq, D] and a
    canvas_lse [Hq, Nc] view."""
    Nv, Hq, D = q_verify.shape
    Nc = q_canvas.shape[0]
    R = block_table.shape[0]
    Hkv = key_cache.shape[2]
    if splits is None:
        # About 256 programs, whatever the batch (tuned on MI300X). R is fixed
        # per captured graph, so this is too.
        splits = min(32, max(8, triton.next_power_of_2(max(1, 256 // (R * Hkv)))))
    g = Hq // Hkv
    M = triton.next_power_of_2(g * (verify_rows + canvas_rows))
    T = Nv + Nc
    key = (q_verify.device, splits, T, Hq, D, q_verify.dtype)
    if key not in _BUF:
        _BUF[key] = (
            torch.empty(splits, T, Hq, D, device=q_verify.device, dtype=torch.float32),
            torch.empty(splits, Hq, T, device=q_verify.device, dtype=torch.float32),
            torch.empty(T, Hq, D, device=q_verify.device, dtype=q_verify.dtype),
            torch.empty(Hq, T, device=q_verify.device, dtype=torch.float32),
        )
    po, pl, out, lse = _BUF[key]
    _joint_kernel[(R, Hkv, splits)](
        q_verify,
        q_canvas,
        key_cache,
        value_cache,
        block_table,
        anchors,
        po,
        pl,
        q_verify.stride(0),
        q_verify.stride(1),
        q_canvas.stride(0),
        q_canvas.stride(1),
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
        Nv,
        scale,
        int(window or 0),
        V=verify_rows,
        ROWS=canvas_rows,
        GROUP=g,
        M=M,
        D=D,
        BS=key_cache.shape[1],
        BLOCK_N=block_n,
        SPLITS=splits,
        num_warps=num_warps,
        num_stages=1,
    )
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
    return out[:Nv], out[Nv:], lse[:, Nv:]
