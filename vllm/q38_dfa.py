"""r22 S3-2 (2026-12-01): split-KV attention for the DFlash2 drafter's query blocks
(Triton).

The drafter attends an 8-token non-causal query block per request to a sliding window
(2048) of paged KV. FA2's varlen path only splits KV for max_seqlen_q == 1, so at 8
queries it runs one CTA per (request, q-head) streaming the whole window (V8 ledger:
5 x ~46 us per step at 32k). Here one program owns (request, kv-head, KV split): the
G = 4 q-heads of the kv-head x QMAX query rows are packed into one 32-row tile (each
K / V byte read once per kv-head), the window is split into NS chunks, and a second
kernel merges the NS partials (log-sum-exp) into bf16. fp32 accumulation, P in bf16
for the PV product (as FA2); only the summation order differs from FA2.

Semantics (= FA2 with window (left, left) bottom-right aligned, non-causal): query
row i of a request with q_len queries and seqused_k = sk sees keys j in [max(0, sk -
q_len + i - left), sk) (left < 0: from 0).

Flag: Q38_DFA=1 (FlashAttentionImpl.forward routes eligible calls here); Q38_DFA_NS =
number of KV splits (default 16).
"""

import os

import torch

from vllm.triton_utils import tl, triton

NS_DEFAULT = int(os.environ.get("Q38_DFA_NS", "16"))
ENABLED = os.environ.get("Q38_DFA", "0") == "1"


@triton.jit
def _dfa_split_kernel(
    q_ptr,
    kc_ptr,
    vc_ptr,
    bt_ptr,
    cuq_ptr,
    sk_ptr,
    po_ptr,
    pm_ptr,
    pl_ptr,
    s_qt,
    s_qh,
    s_kb,
    s_kp,
    s_kh,
    s_vb,
    s_vp,
    s_vh,
    s_bt,
    bs,
    left,
    scale_log2,
    NKV: tl.constexpr,
    G: tl.constexpr,
    QMAX: tl.constexpr,
    D: tl.constexpr,
    NS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    r = tl.program_id(0)
    kvh = tl.program_id(1)
    sp = tl.program_id(2)
    ROWS: tl.constexpr = G * QMAX
    q0 = tl.load(cuq_ptr + r)
    qlen = tl.load(cuq_ptr + r + 1) - q0
    sk = tl.load(sk_ptr + r)
    rows = tl.arange(0, ROWS)
    gi = rows // QMAX
    ti = rows % QMAX
    rvalid = ti < qlen
    d = tl.arange(0, D)
    qp = q_ptr + (q0 + ti)[:, None] * s_qt + (kvh * G + gi)[:, None] * s_qh + d[None, :]
    q = tl.load(qp, mask=rvalid[:, None], other=0.0)
    # per-row lower key bound (no window: left = 2^30)
    lo_row = tl.maximum(sk - qlen + ti - left, 0)
    lo_all = tl.maximum(sk - qlen - left, 0)
    nk = sk - lo_all
    chunk = (tl.cdiv(nk, NS) + BLOCK_N - 1) // BLOCK_N * BLOCK_N
    start = lo_all + sp * chunk
    end = tl.minimum(start + chunk, sk)
    m_i = tl.full([ROWS], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([ROWS], dtype=tl.float32)
    acc = tl.zeros([ROWS, D], dtype=tl.float32)
    n_off = tl.arange(0, BLOCK_N)
    for blk in range(start, end, BLOCK_N):
        pos = blk + n_off
        pv = pos < end
        page = tl.load(bt_ptr + r * s_bt + pos // bs, mask=pv, other=0)
        off = pos % bs
        kp = (
            kc_ptr
            + page[:, None].to(tl.int64) * s_kb
            + off[:, None] * s_kp
            + kvh * s_kh
            + d[None, :]
        )
        k = tl.load(kp, mask=pv[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale_log2
        ok = pv[None, :] & (pos[None, :] >= lo_row[:, None]) & rvalid[:, None]
        s = tl.where(ok, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        vp = (
            vc_ptr
            + page[:, None].to(tl.int64) * s_vb
            + off[:, None] * s_vp
            + kvh * s_vh
            + d[None, :]
        )
        v = tl.load(vp, mask=pv[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    base = ((r * NKV + kvh) * NS + sp) * ROWS
    tl.store(po_ptr + (base + rows)[:, None] * D + d[None, :], acc)
    tl.store(pm_ptr + base + rows, m_i)
    tl.store(pl_ptr + base + rows, l_i)


@triton.jit
def _dfa_merge_kernel(
    po_ptr,
    pm_ptr,
    pl_ptr,
    cuq_ptr,
    o_ptr,
    s_ot,
    s_oh,
    NKV: tl.constexpr,
    G: tl.constexpr,
    QMAX: tl.constexpr,
    D: tl.constexpr,
    NS: tl.constexpr,
):
    r = tl.program_id(0)
    h = tl.program_id(1)
    i = tl.program_id(2)
    q0 = tl.load(cuq_ptr + r)
    qlen = tl.load(cuq_ptr + r + 1) - q0
    if i < qlen:
        ROWS: tl.constexpr = G * QMAX
        kvh = h // G
        row = (h % G) * QMAX + i
        sp = tl.arange(0, NS)
        base = ((r * NKV + kvh) * NS + sp) * ROWS + row
        m = tl.load(pm_ptr + base)
        partial_sum = tl.load(pl_ptr + base)
        mx = tl.max(m, 0)
        w = tl.where(m == float("-inf"), 0.0, tl.exp2(m - mx))
        den = tl.sum(w * partial_sum, 0)
        d = tl.arange(0, D)
        o = tl.load(po_ptr + base[:, None] * D + d[None, :])
        out = tl.sum(o * w[:, None], 0) / den
        tl.store(o_ptr + (q0 + i) * s_ot + h * s_oh + d, out.to(o_ptr.dtype.element_ty))


def eligible(
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    max_query_len: int,
    kv_dtype: torch.dtype,
) -> bool:
    return (
        ENABLED
        and head_size in (64, 128)
        and num_heads % num_kv_heads == 0
        and 1 <= max_query_len <= 16
        and kv_dtype in (torch.bfloat16, torch.float16)
    )


def dfa(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    max_query_len: int,
    left: int,
    scale: float,
    out: torch.Tensor,
    ns: int | None = None,
) -> torch.Tensor:
    """Use query [T, H, D]; left = window left size (< 0: none); key_cache / value_cache
    [blocks, block_size, H_kv, D] (any strides, last dim contiguous); out [T, H, D]
    written for the T = cu_seqlens_q[-1] query tokens.
    """
    T, H, D = query.shape
    nb, bs, HK, _ = key_cache.shape
    G = H // HK
    qmax = 8 if max_query_len <= 8 else 16
    B = cu_seqlens_q.shape[0] - 1
    NS = ns or NS_DEFAULT
    left = left if left >= 0 else 1 << 30
    rows = G * qmax
    po = torch.empty((B * HK * NS * rows, D), dtype=torch.float32, device=query.device)
    pm = torch.empty((B * HK * NS * rows,), dtype=torch.float32, device=query.device)
    pl = torch.empty_like(pm)
    _dfa_split_kernel[(B, HK, NS)](
        query,
        key_cache,
        value_cache,
        block_table,
        cu_seqlens_q,
        seqused_k,
        po,
        pm,
        pl,
        query.stride(0),
        query.stride(1),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        block_table.stride(0),
        bs,
        left,
        scale * 1.4426950408889634,
        NKV=HK,
        G=G,
        QMAX=qmax,
        D=D,
        NS=NS,
        BLOCK_N=64,
        num_warps=4,
        num_stages=2,
    )
    _dfa_merge_kernel[(B, H, qmax)](
        po,
        pm,
        pl,
        cu_seqlens_q,
        out,
        out.stride(0),
        out.stride(1),
        NKV=HK,
        G=G,
        QMAX=qmax,
        D=D,
        NS=NS,
        num_warps=4,
    )
    return out
