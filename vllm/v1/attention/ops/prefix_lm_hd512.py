# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Non-causal PrefixLM attention at head_dim 512 on SM80, in two passes.

FlashAttention-2 stops at head_dim 256. A one-pass kernel at head_dim 512 keeps
a BLOCK_M x 512 fp32 accumulator in registers, which pins BLOCK_M at 32 and
leaves it bound by L2 bandwidth. Here the work is split so both passes are
GEMM-shaped:

  A: S = Q K^T in 128 x 128 tiles. The epilogue writes P = exp2(S - tile_max)
     in the query dtype and each tile's (max, sum) in fp32. The query heads that
     share a KV head are rows of one GEMM.
  B: per row, m = max_t m_t and l = sum_t l_t * exp2(m_t - m), then
     O = sum_t (P_t @ V_t) * exp2(m_t - m) / l.

P is relative to its tile's max, so storing it in bf16/fp16 keeps the relative
precision of FlashAttention's P. K and V are read from the paged KV cache
through the request's block table. Queries are processed in chunks so the P
workspace stays under _P_BUDGET_BYTES; reserve_prefix_lm_hd512_workspace()
allocates it once per device at model construction, so memory profiling counts
it before the KV cache is sized.
"""

import math
from typing import TYPE_CHECKING

import torch

from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm.v1.attention.backend import CommonAttentionMetadata

_LOG2E = 1.4426950408889634
_P_BUDGET_BYTES = 512 << 20
# (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages) for pass A and
# (BLOCK_M, BLOCK_D, num_warps, num_stages) for pass B, tuned on A100 80GB.
# Segments with fewer than _B_LONG_ROWS rows (query tokens x query heads per KV
# head) keep the smaller pass-B tile so there are enough programs.
_CFG_A = (128, 128, 32, 4, 4)
_CFG_B_LONG = (128, 128, 8, 3)
_CFG_B_SHORT = (64, 128, 4, 3)
_B_LONG_ROWS = 4096
# P takes H * chunk * padded_keys * 2 bytes and each tile-stat array 1/64 of that
# (one fp32 per 128 bf16 entries); 256-byte aligned sub-buffers.
_STATS_BYTES = _P_BUDGET_BYTES // 64
_WORKSPACE_BYTES = _P_BUDGET_BYTES + 2 * _STATS_BYTES + 3 * 256
_workspaces: dict[torch.device, torch.Tensor] = {}


def reserve_prefix_lm_hd512_workspace(device: torch.device) -> None:
    if device not in _workspaces:
        _workspaces[device] = torch.empty(
            _WORKSPACE_BYTES, dtype=torch.uint8, device=device
        )


def _buffers(q, num_kv_heads, M, padded_keys, num_tiles):
    p_bytes = num_kv_heads * M * padded_keys * q.element_size()
    s_bytes = num_kv_heads * M * num_tiles * 4
    ws = _workspaces.get(q.device)
    if ws is None or p_bytes > _P_BUDGET_BYTES or s_bytes > _STATS_BYTES:
        P = q.new_empty(num_kv_heads, M, padded_keys)
        MT = q.new_empty(num_kv_heads, M, num_tiles, dtype=torch.float32)
        return P, MT, torch.empty_like(MT)
    o1 = (p_bytes + 255) // 256 * 256
    o2 = o1 + (s_bytes + 255) // 256 * 256
    P = ws[:p_bytes].view(q.dtype).view(num_kv_heads, M, padded_keys)
    MT = ws[o1 : o1 + s_bytes].view(torch.float32).view(num_kv_heads, M, num_tiles)
    LT = ws[o2 : o2 + s_bytes].view(torch.float32).view(num_kv_heads, M, num_tiles)
    return P, MT, LT


@triton.jit
def _kv_offsets(keys, k_ok, g, BT, BS: tl.constexpr, s_blk, s_tok, s_head):
    blk = tl.load(BT + keys // BS, mask=k_ok, other=0).to(tl.int64)
    return blk * s_blk + (keys % BS) * s_tok + g * s_head


@triton.jit
def _prefix_lm_hd512_qk(
    Q, K, BT, P, MT, LT, SQ, SK, M, scale,
    s_qh, s_qs, s_blk, s_tok, s_head, s_pg, s_pm, s_tg, s_tm,
    GROUP: tl.constexpr, D: tl.constexpr, BS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):  # fmt: skip
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    g = tl.program_id(2)
    rows = pid_m * BM + tl.arange(0, BM)  # row = local query head * SQ + token
    r_ok = rows < M
    head = g * GROUP + rows // SQ
    tok = rows % SQ
    keys = pid_n * BN + tl.arange(0, BN)
    k_ok = keys < SK
    offs_k = tl.arange(0, BK)
    kv = _kv_offsets(keys, k_ok, g, BT, BS, s_blk, s_tok, s_head)
    q_ptr = (
        Q
        + head[:, None].to(tl.int64) * s_qh
        + tok[:, None].to(tl.int64) * s_qs
        + offs_k[None, :]
    )
    k_ptr = K + kv[None, :] + offs_k[:, None]
    acc = tl.zeros([BM, BN], tl.float32)
    for d0 in range(0, D, BK):
        q = tl.load(q_ptr + d0, mask=r_ok[:, None], other=0.0)
        k = tl.load(k_ptr + d0, mask=k_ok[None, :], other=0.0)
        acc = tl.dot(q, k, acc)
    s = tl.where(k_ok[None, :], acc * scale, float("-inf"))
    m = tl.max(s, 1)
    p = tl.math.exp2(s - m[:, None])
    p_off = g * s_pg + rows[:, None].to(tl.int64) * s_pm + keys[None, :]
    tl.store(P + p_off, p.to(P.dtype.element_ty), mask=r_ok[:, None])
    tl.store(MT + g * s_tg + rows * s_tm + pid_n, m, mask=r_ok)
    tl.store(LT + g * s_tg + rows * s_tm + pid_n, tl.sum(p, 1), mask=r_ok)


@triton.jit
def _prefix_lm_hd512_pv(
    P, MT, LT, V, BT, Out, SQ, SK, M, NT,
    s_pg, s_pm, s_tg, s_tm, s_blk, s_tok, s_head, s_oh, s_os,
    GROUP: tl.constexpr, BS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
):  # fmt: skip
    # Axis 0 (fastest) is the D block, so the programs reading the same rows of
    # P run together and share them in L2.
    pid_d = tl.program_id(0)
    pid_m = tl.program_id(1)
    g = tl.program_id(2)
    rows = pid_m * BM + tl.arange(0, BM)
    r_ok = rows < M
    head = g * GROUP + rows // SQ
    tok = rows % SQ
    t_ptr = MT + g * s_tg + rows * s_tm
    l_ptr = LT + g * s_tg + rows * s_tm
    m_row = tl.full([BM], float("-inf"), tl.float32)
    l_row = tl.zeros([BM], tl.float32)
    for t in range(0, NT):
        mt = tl.load(t_ptr + t, mask=r_ok, other=0.0)
        lt = tl.load(l_ptr + t, mask=r_ok, other=1.0)
        m_new = tl.maximum(m_row, mt)
        l_row = l_row * tl.math.exp2(m_row - m_new) + lt * tl.math.exp2(mt - m_new)
        m_row = m_new
    inv_l = 1.0 / l_row
    offs_n = tl.arange(0, BN)
    offs_d = pid_d * BD + tl.arange(0, BD)
    acc = tl.zeros([BM, BD], tl.float32)
    p_ptr = P + g * s_pg + rows[:, None].to(tl.int64) * s_pm + offs_n[None, :]
    for t in range(0, NT):
        n0 = t * BN
        keys = n0 + offs_n
        k_ok = keys < SK
        kv = _kv_offsets(keys, k_ok, g, BT, BS, s_blk, s_tok, s_head)
        p = tl.load(p_ptr + n0, mask=r_ok[:, None], other=0.0)
        v = tl.load(V + kv[:, None] + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        f = tl.math.exp2(tl.load(t_ptr + t, mask=r_ok, other=0.0) - m_row) * inv_l
        acc += tl.dot(p, v) * f[:, None]
    o_off = (
        head[:, None].to(tl.int64) * s_oh
        + tok[:, None].to(tl.int64) * s_os
        + offs_d[None, :]
    )
    tl.store(Out + o_off, acc.to(Out.dtype.element_ty), mask=r_ok[:, None])


def prefix_lm_hd512_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    key_len: int,
    out: torch.Tensor,
    scale: float | None = None,
) -> None:
    """Non-causal attention of one PrefixLM segment over keys [0, key_len).

    q, out: [num_heads, q_len, 512] views (last dim contiguous).
    key_cache, value_cache: [num_blocks, block_size, num_kv_heads, 512] views
    with equal strides. block_table: the request's block ids (int32).
    """
    H, SQ, D = q.shape
    _, block_size, num_kv_heads, _ = key_cache.shape
    assert D == 512 and q.stride(-1) == 1 and out.stride(-1) == 1
    assert key_cache.stride() == value_cache.stride() and key_cache.stride(-1) == 1
    group = H // num_kv_heads
    scale = (scale if scale is not None else 1.0 / math.sqrt(D)) * _LOG2E
    s_blk, s_tok, s_head = key_cache.stride()[:3]
    bm_a, bn, bk, warps_a, stages_a = _CFG_A
    num_tiles = triton.cdiv(key_len, bn)
    padded_keys = num_tiles * bn
    chunk = _P_BUDGET_BYTES // (H * padded_keys * q.element_size()) // bm_a * bm_a
    chunk = max(bm_a, chunk)
    for c0 in range(0, SQ, chunk):
        qc, oc = q[:, c0 : c0 + chunk], out[:, c0 : c0 + chunk]
        sq = qc.shape[1]
        M = group * sq
        P, MT, LT = _buffers(q, num_kv_heads, M, padded_keys, num_tiles)
        bm_b, bd, warps_b, stages_b = _CFG_B_LONG if M >= _B_LONG_ROWS else _CFG_B_SHORT
        _prefix_lm_hd512_qk[(num_tiles, triton.cdiv(M, bm_a), num_kv_heads)](
            qc, key_cache, block_table, P, MT, LT, sq, key_len, M, scale,
            qc.stride(0), qc.stride(1), s_blk, s_tok, s_head,
            P.stride(0), P.stride(1), MT.stride(0), MT.stride(1),
            GROUP=group, D=D, BS=block_size, BM=bm_a, BN=bn, BK=bk,
            num_warps=warps_a, num_stages=stages_a,
        )  # fmt: skip
        _prefix_lm_hd512_pv[(D // bd, triton.cdiv(M, bm_b), num_kv_heads)](
            P, MT, LT, value_cache, block_table, oc, sq, key_len, M, num_tiles,
            P.stride(0), P.stride(1), MT.stride(0), MT.stride(1),
            s_blk, s_tok, s_head, oc.stride(0), oc.stride(1),
            GROUP=group, BS=block_size, BM=bm_b, BN=bn, BD=bd,
            num_warps=warps_b, num_stages=stages_b,
        )  # fmt: skip


def prefix_lm_hd512_segments(
    common_attn_metadata: "CommonAttentionMetadata",
) -> list[tuple[int, int, int, int]] | None:
    """(q_start, q_end, request, key_len) per PrefixLM block, or None unless the
    blocks tile every scheduled token of the step. A block (s, t) attends
    non-causally to keys [0, t + 1)."""
    ranges = common_attn_metadata.mm_req_doc_ranges
    seq_lens = common_attn_metadata.seq_lens_cpu_upper_bound
    if not ranges or seq_lens is None:
        return None
    qsl = common_attn_metadata.query_start_loc_cpu.tolist()
    seq_lens = seq_lens.tolist()
    segments = []
    for i in range(common_attn_metadata.num_reqs):
        q0, q1 = qsl[i], qsl[i + 1]
        if q0 == q1:
            continue
        end = int(seq_lens[i])
        begin = end - (q1 - q0)
        covered = q0
        for s, t in ranges.get(i, ()):
            if begin <= t and s < end:
                a = q0 + max(s, begin) - begin
                b = q0 + min(t + 1, end) - begin
                if a != covered:
                    return None
                segments.append((a, b, i, min(t + 1, end)))
                covered = b
        if covered != q1:
            return None
    return segments or None
