# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native Triton kernels for Packed Q4 KV-cache attention (write, prefill, decode).

Each KV head vector of dimension `D` (64, 128, or 256) is quantized in groups
of 32 elements using affine unsigned 4-bit codes with FP16 per-group scale and
offset:

    x ~= (q + offset) * scale,    q in {0, ..., 15}

Per-token, per-KV-head cache slot layout (`(5 * D) // 4` bytes = `(5 * D) // 8`
int16 elements), stored in vLLM's `[num_blocks, num_kv_heads, block_size, C]`
LBNHC layout:

    K half (offset 0):
      [0 .. D//4 - 1]                      : D//4 int16 (4 uint4 nibbles each)
      [D//4 .. D//4 + D//32 - 1]           : D//32 fp16 scales
      [D//4 + D//32 .. D//4 + 2*(D//32)-1] : D//32 fp16 offsets
    V half (offset HALF_SLOT = D//4 + 2*(D//32)):
      identical layout for V

Key kernel properties:
- Zero temporary BF16/FP16 KV gather buffer during prefill (reads packed pages
  directly into SRAM with GQA-grouped tiling).
- Single scalar page-table load per KV tile (`block_size % BLOCK_N == 0`).
- Split inner loop: unmasked vectorized loads for fully causal blocks, masked
  only on the diagonal/tail blocks.
- Dedicated split-K decode path for pure decode (CUDA-graph safe) and for
  `q_len == 1` sequences inside mixed chunked-prefill batches.
"""

import torch

from vllm.triton_utils import tl, tldevice, triton

_LOG2E: float = 1.4426950408889634
_GROUP_SIZE: int = 32
SUPPORTED_HEAD_SIZES: tuple[int, ...] = (64, 128, 256)


def packed_q4_slot_bytes(head_size: int) -> int:
    """Return packed K+V byte width per (token, kv_head) slot."""
    if head_size not in SUPPORTED_HEAD_SIZES:
        raise ValueError(
            f"packed_q4 supports head_size in {SUPPORTED_HEAD_SIZES}, "
            f"got {head_size}."
        )
    return (5 * head_size) // 4


@triton.jit
def _quantize_groups(x):
    """Quantize `[NUM_GROUPS, 32]` FP32 values into uint4 codes + FP16 scale/offset."""
    lo = tl.min(x, 1)
    hi = tl.max(x, 1)
    span = tl.where(hi > lo, hi - lo, tl.abs(hi))
    s = tl.maximum(span / 15.0, 5.960464477539063e-8).to(tl.float16).to(tl.float32)
    o = tldevice.div_rn(lo, s).to(tl.float16).to(tl.float32)
    q = tldevice.rint(tldevice.div_rn(x, s[:, None]) - o[:, None])
    return tl.minimum(15.0, tl.maximum(0.0, q)), s, o


@triton.jit
def _write_kernel(
    X,
    C,
    Slots,
    BS: tl.constexpr,
    ST: tl.constexpr,
    SXH: tl.constexpr,
    SB: tl.constexpr,
    SH: tl.constexpr,
    SN: tl.constexpr,
    OFF: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    NUM_PACKED: tl.constexpr,
):
    i = tl.program_id(0)
    slot = tl.load(Slots + i)
    if slot < 0:
        return
    h = tl.program_id(1)
    x = tl.load(X + i * ST + h * SXH + tl.arange(0, HEAD_DIM)).to(tl.float32)
    q, s, o = _quantize_groups(tl.reshape(x, (NUM_GROUPS, 32)))
    base = C + (slot // BS) * SB + h * SH + (slot % BS) * SN + OFF
    bits = tl.reshape(q.to(tl.int32), (NUM_PACKED, 4)) << (
        4 * tl.arange(0, 4)[None, :]
    )
    tl.store(base + tl.arange(0, NUM_PACKED), tl.sum(bits, 1).to(tl.int16))
    g_idx = tl.arange(0, NUM_GROUPS)
    tl.store(
        base + NUM_PACKED + g_idx,
        s.to(tl.float16).to(tl.int16, bitcast=True),
    )
    tl.store(
        base + NUM_PACKED + NUM_GROUPS + g_idx,
        o.to(tl.float16).to(tl.int16, bitcast=True),
    )


@triton.jit
def _read_contig(
    C_base,
    valid,
    SN: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    NUM_PACKED: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    MASKED: tl.constexpr,
):
    """Coalesced Q4 unpack for a contiguous `[BLOCK_N, HALF_SLOT]` int16 tile."""
    t = tl.arange(0, BLOCK_N)[:, None]
    c_idx = tl.arange(0, NUM_PACKED)[None, :]
    g_idx = tl.arange(0, NUM_GROUPS)[None, :]
    if MASKED:
        v = valid[:, None]
        codes = tl.load(C_base + t * SN + c_idx, mask=v, other=0).to(tl.int32)
        s = (
            tl.load(C_base + t * SN + NUM_PACKED + g_idx, mask=v, other=0)
            .to(tl.float16, bitcast=True)
            .to(tl.float32)
        )
        o = (
            tl.load(
                C_base + t * SN + NUM_PACKED + NUM_GROUPS + g_idx,
                mask=v,
                other=0,
            )
            .to(tl.float16, bitcast=True)
            .to(tl.float32)
        )
    else:
        codes = tl.load(C_base + t * SN + c_idx).to(tl.int32)
        s = (
            tl.load(C_base + t * SN + NUM_PACKED + g_idx)
            .to(tl.float16, bitcast=True)
            .to(tl.float32)
        )
        o = (
            tl.load(C_base + t * SN + NUM_PACKED + NUM_GROUPS + g_idx)
            .to(tl.float16, bitcast=True)
            .to(tl.float32)
        )
    os_ = o * s
    codes4 = tl.reshape(codes, (BLOCK_N, NUM_GROUPS, 8, 1))
    shifts = (tl.arange(0, 4) * 4)[None, None, None, :]
    nib = ((codes4 >> shifts) & 15).to(tl.float32)
    s4 = tl.reshape(s, (BLOCK_N, NUM_GROUPS, 1, 1))
    os4 = tl.reshape(os_, (BLOCK_N, NUM_GROUPS, 1, 1))
    return tl.reshape(tl.fma(nib, s4, os4).to(OUT_DTYPE), (BLOCK_N, HEAD_DIM))


@triton.jit
def _decode_kernel(
    Q,
    C,
    Out,
    Stats,
    Starts,
    Lens,
    Table,
    R,
    SQ: tl.constexpr,
    SO: tl.constexpr,
    BS: tl.constexpr,
    SB: tl.constexpr,
    SH: tl.constexpr,
    SN: tl.constexpr,
    TB: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    G_PAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    NUM_PACKED: tl.constexpr,
    HALF_SLOT: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    S: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MAX_REQS: tl.constexpr,
):
    i = tl.program_id(0)
    h = tl.program_id(1)
    r_idx = tl.arange(0, MAX_REQS)
    seq = tl.sum(
        (tl.load(Starts + r_idx + 1, r_idx < R, 2147483647) <= i).to(tl.int32), 0
    )
    # CUDA graph padding rows must still initialize every partial result.
    length = (
        tl.load(Lens + seq, seq < R, 0)
        - tl.load(Starts + seq + 1, seq < R, i + 1)
        + i
        + 1
    )
    r = tl.arange(0, G_PAD)
    h_valid = r < GQA_GROUP
    d_idx = tl.arange(0, HEAD_DIM)[None, :]
    hd = (h * GQA_GROUP + r[:, None]) * HEAD_DIM + d_idx
    q = tl.load(Q + i * SQ + hd, mask=h_valid[:, None], other=0.0)

    acc = tl.zeros((G_PAD, HEAD_DIM), dtype=tl.float32)
    mx = tl.full((G_PAD,), -float("inf"), dtype=tl.float32)
    den = tl.zeros((G_PAD,), dtype=tl.float32)
    t_off = tl.arange(0, BLOCK_N)
    n_blocks = tl.cdiv(length, BLOCK_N)

    for j in range(tl.program_id(2), n_blocks, S):
        kv_start = j * BLOCK_N
        page_id = kv_start // BS
        in_page = kv_start % BS
        b = tl.load(Table + seq * TB + page_id).to(tl.int64)
        c_base = C + b * SB + h * SH + in_page * SN
        t = kv_start + t_off
        valid = t < length
        k = _read_contig(
            c_base,
            valid,
            SN,
            BLOCK_N,
            HEAD_DIM,
            NUM_GROUPS,
            NUM_PACKED,
            OUT_DTYPE,
            True,
        )
        score = tl.where(
            valid[None, :], tl.dot(q, tl.trans(k)) * SCALE_LOG2, -float("inf")
        )
        new_mx = tl.maximum(mx, tl.max(score, 1))
        alpha = tl.math.exp2(mx - new_mx)
        p = tl.math.exp2(score - new_mx[:, None])
        den = den * alpha + tl.sum(p, 1)
        v = _read_contig(
            c_base + HALF_SLOT,
            valid,
            SN,
            BLOCK_N,
            HEAD_DIM,
            NUM_GROUPS,
            NUM_PACKED,
            OUT_DTYPE,
            True,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(OUT_DTYPE), v)
        mx = new_mx

    if length <= 0:
        mx = tl.zeros((G_PAD,), dtype=tl.float32)
        den = tl.full((G_PAD,), 1.0, dtype=tl.float32)
    if S == 1:
        tl.store(
            Out + i * SO + hd,
            (acc / den[:, None]).to(OUT_DTYPE),
            mask=h_valid[:, None],
        )
    else:
        base = (i * NUM_HEADS + h * GQA_GROUP + r) * S + tl.program_id(2)
        tl.store(
            Out + base[:, None] * HEAD_DIM + d_idx,
            acc,
            mask=h_valid[:, None],
        )
        tl.store(Stats + base * 2, tl.where(den == 0.0, -1e20, mx), mask=h_valid)
        tl.store(Stats + base * 2 + 1, den, mask=h_valid)


@triton.jit
def _decode_mixed_kernel(
    Q,
    C,
    Part,
    Stats,
    Starts,
    Lens,
    Table,
    SQ: tl.constexpr,
    BS: tl.constexpr,
    SB: tl.constexpr,
    SH: tl.constexpr,
    SN: tl.constexpr,
    TB: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    G_PAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    NUM_PACKED: tl.constexpr,
    HALF_SLOT: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    S: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Split-K decode pass for `q_len == 1` sequences inside a mixed batch."""
    seq = tl.program_id(0)
    h = tl.program_id(1)
    split_id = tl.program_id(2)
    q_start = tl.load(Starts + seq)
    q_end = tl.load(Starts + seq + 1)
    if q_end - q_start != 1:
        return
    length = tl.load(Lens + seq)
    r = tl.arange(0, G_PAD)
    h_valid = r < GQA_GROUP
    d_idx = tl.arange(0, HEAD_DIM)[None, :]
    hd = (h * GQA_GROUP + r[:, None]) * HEAD_DIM + d_idx
    q = tl.load(Q + q_start * SQ + hd, mask=h_valid[:, None], other=0.0)

    acc = tl.zeros((G_PAD, HEAD_DIM), dtype=tl.float32)
    mx = tl.full((G_PAD,), -float("inf"), dtype=tl.float32)
    den = tl.zeros((G_PAD,), dtype=tl.float32)
    t_off = tl.arange(0, BLOCK_N)
    n_blocks = tl.cdiv(length, BLOCK_N)

    for j in range(split_id, n_blocks, S):
        kv_start = j * BLOCK_N
        page_id = kv_start // BS
        in_page = kv_start % BS
        b = tl.load(Table + seq * TB + page_id).to(tl.int64)
        c_base = C + b * SB + h * SH + in_page * SN
        t = kv_start + t_off
        valid = t < length
        k = _read_contig(
            c_base,
            valid,
            SN,
            BLOCK_N,
            HEAD_DIM,
            NUM_GROUPS,
            NUM_PACKED,
            OUT_DTYPE,
            True,
        )
        score = tl.where(
            valid[None, :], tl.dot(q, tl.trans(k)) * SCALE_LOG2, -float("inf")
        )
        new_mx = tl.maximum(mx, tl.max(score, 1))
        alpha = tl.math.exp2(mx - new_mx)
        p = tl.math.exp2(score - new_mx[:, None])
        den = den * alpha + tl.sum(p, 1)
        v = _read_contig(
            c_base + HALF_SLOT,
            valid,
            SN,
            BLOCK_N,
            HEAD_DIM,
            NUM_GROUPS,
            NUM_PACKED,
            OUT_DTYPE,
            True,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(OUT_DTYPE), v)
        mx = new_mx

    if length <= 0:
        mx = tl.zeros((G_PAD,), dtype=tl.float32)
        den = tl.full((G_PAD,), 1.0, dtype=tl.float32)
    base = (seq * NUM_HEADS + h * GQA_GROUP + r) * S + split_id
    tl.store(
        Part + base[:, None] * HEAD_DIM + d_idx,
        acc,
        mask=h_valid[:, None],
    )
    tl.store(Stats + base * 2, tl.where(den == 0.0, -1e20, mx), mask=h_valid)
    tl.store(Stats + base * 2 + 1, den, mask=h_valid)


@triton.jit
def _merge_decode_mixed_kernel(
    Part,
    Stats,
    Out,
    Starts,
    SO: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    S: tl.constexpr,
):
    pid = tl.program_id(0)
    seq = pid // NUM_HEADS
    head = pid % NUM_HEADS
    q_start = tl.load(Starts + seq)
    q_end = tl.load(Starts + seq + 1)
    if q_end - q_start != 1:
        return
    i = tl.arange(0, S)
    d = tl.arange(0, HEAD_DIM)
    base = pid * S + i
    mx = tl.load(Stats + base * 2)
    den = tl.load(Stats + base * 2 + 1)
    scale = tl.math.exp2(mx - tl.max(mx, 0))
    acc = tl.load(Part + base[:, None] * HEAD_DIM + d[None, :])
    tl.store(
        Out + q_start * SO + head * HEAD_DIM + d,
        (tl.sum(acc * scale[:, None], 0) / tl.sum(scale * den, 0)).to(OUT_DTYPE),
    )


@triton.jit
def _prefill_kernel(
    Q,
    C,
    Out,
    Stats,
    Starts,
    Lens,
    Table,
    SQ: tl.constexpr,
    SO: tl.constexpr,
    BS: tl.constexpr,
    SB: tl.constexpr,
    SH: tl.constexpr,
    SN: tl.constexpr,
    TB: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    G_TILE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    NUM_PACKED: tl.constexpr,
    HALF_SLOT: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    BLOCK_M_TOK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLITS: tl.constexpr,
    SKIP_DECODE: tl.constexpr,
):
    """Native GQA-grouped tiled Packed Q4 prefill kernel (zero KV gather buffer)."""
    tile_m = tl.program_id(0)
    seq = tl.program_id(1)
    pid_hs = tl.program_id(2)
    h = pid_hs % NUM_KV_HEADS
    split_id = pid_hs // NUM_KV_HEADS

    q_start = tl.load(Starts + seq)
    q_end = tl.load(Starts + seq + 1)
    q_len = q_end - q_start
    if SKIP_DECODE:
        if q_len <= 1:
            return
    else:
        if q_len <= 0:
            return

    m_start = tile_m * BLOCK_M_TOK
    if m_start >= q_len:
        return

    seq_len = tl.load(Lens + seq)
    base_pos = seq_len - q_len

    M_ROWS: tl.constexpr = BLOCK_M_TOK * G_TILE
    row_id = tl.arange(0, M_ROWS)
    tok_off = row_id // G_TILE
    head_off = row_id % G_TILE
    local_m = m_start + tok_off
    row_valid = (local_m < q_len) & (head_off < GQA_GROUP)
    d_idx = tl.arange(0, HEAD_DIM)[None, :]

    q_ptrs = (
        Q
        + (q_start + local_m[:, None]) * SQ
        + (h * GQA_GROUP + head_off[:, None]) * HEAD_DIM
        + d_idx
    )
    q = tl.load(q_ptrs, mask=row_valid[:, None], other=0.0)

    q_pos = base_pos + local_m
    min_q_pos = base_pos + m_start
    max_local_m = tl.minimum(q_len - 1, m_start + BLOCK_M_TOK - 1)
    max_kv_len = base_pos + max_local_m + 1

    n_total = tl.cdiv(max_kv_len, BLOCK_N)
    n_full = (min_q_pos + 1) // BLOCK_N
    if SPLITS == 1:
        b_start = 0
        b_end = n_total
    else:
        per_split = tl.cdiv(n_total, SPLITS)
        b_start = split_id * per_split
        b_end = tl.minimum(n_total, b_start + per_split)

    acc = tl.zeros((M_ROWS, HEAD_DIM), dtype=tl.float32)
    mx = tl.full((M_ROWS,), -float("inf"), dtype=tl.float32)
    den = tl.zeros((M_ROWS,), dtype=tl.float32)

    t_off = tl.arange(0, BLOCK_N)
    dummy_valid = t_off >= 0
    full_end = tl.minimum(b_end, n_full)

    # Full unmasked causal blocks (unpredicated coalesced loads)
    for j in range(b_start, full_end):
        kv_start = j * BLOCK_N
        page_id = kv_start // BS
        in_page = kv_start % BS
        b = tl.load(Table + seq * TB + page_id).to(tl.int64)
        c_base = C + b * SB + h * SH + in_page * SN
        k = _read_contig(
            c_base,
            dummy_valid,
            SN,
            BLOCK_N,
            HEAD_DIM,
            NUM_GROUPS,
            NUM_PACKED,
            OUT_DTYPE,
            False,
        )
        score = tl.dot(q, tl.trans(k)) * SCALE_LOG2
        new_mx = tl.maximum(mx, tl.max(score, 1))
        alpha = tl.math.exp2(mx - new_mx)
        p = tl.math.exp2(score - new_mx[:, None])
        den = den * alpha + tl.sum(p, 1)
        v = _read_contig(
            c_base + HALF_SLOT,
            dummy_valid,
            SN,
            BLOCK_N,
            HEAD_DIM,
            NUM_GROUPS,
            NUM_PACKED,
            OUT_DTYPE,
            False,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(OUT_DTYPE), v)
        mx = new_mx

    # Diagonal / boundary causal-masked blocks
    tail_start = tl.maximum(b_start, n_full)
    for j in range(tail_start, b_end):
        kv_start = j * BLOCK_N
        page_id = kv_start // BS
        in_page = kv_start % BS
        b = tl.load(Table + seq * TB + page_id).to(tl.int64)
        c_base = C + b * SB + h * SH + in_page * SN
        t = kv_start + t_off
        valid = t < max_kv_len
        k = _read_contig(
            c_base,
            valid,
            SN,
            BLOCK_N,
            HEAD_DIM,
            NUM_GROUPS,
            NUM_PACKED,
            OUT_DTYPE,
            True,
        )
        causal = t[None, :] <= q_pos[:, None]
        score = tl.where(
            causal, tl.dot(q, tl.trans(k)) * SCALE_LOG2, -float("inf")
        )
        new_mx = tl.maximum(mx, tl.max(score, 1))
        safe_mx = tl.where(new_mx == -float("inf"), 0.0, new_mx)
        alpha = tl.math.exp2(mx - safe_mx)
        p = tl.where(causal, tl.math.exp2(score - safe_mx[:, None]), 0.0)
        den = den * alpha + tl.sum(p, 1)
        v = _read_contig(
            c_base + HALF_SLOT,
            valid,
            SN,
            BLOCK_N,
            HEAD_DIM,
            NUM_GROUPS,
            NUM_PACKED,
            OUT_DTYPE,
            True,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(OUT_DTYPE), v)
        mx = new_mx

    if SPLITS == 1:
        out_ptrs = (
            Out
            + (q_start + local_m[:, None]) * SO
            + (h * GQA_GROUP + head_off[:, None]) * HEAD_DIM
            + d_idx
        )
        tl.store(
            out_ptrs,
            (acc / den[:, None]).to(OUT_DTYPE),
            mask=row_valid[:, None],
        )
    else:
        out_row = (q_start + local_m) * NUM_HEADS + h * GQA_GROUP + head_off
        base = out_row * SPLITS + split_id
        tl.store(
            Out + base[:, None] * HEAD_DIM + d_idx,
            acc,
            mask=row_valid[:, None],
        )
        tl.store(Stats + base * 2, tl.where(den == 0.0, -1e20, mx), mask=row_valid)
        tl.store(Stats + base * 2 + 1, den, mask=row_valid)


@triton.jit
def _merge_prefill_kernel(
    Part,
    Stats,
    Out,
    Starts,
    SO: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    S: tl.constexpr,
    SKIP_DECODE: tl.constexpr,
):
    local_m = tl.program_id(0)
    seq = tl.program_id(1)
    head = tl.program_id(2)
    q_start = tl.load(Starts + seq)
    q_end = tl.load(Starts + seq + 1)
    q_len = q_end - q_start
    if SKIP_DECODE:
        if q_len <= 1:
            return
    if local_m >= q_len:
        return
    tok = q_start + local_m
    row = tok * NUM_HEADS + head
    i = tl.arange(0, S)
    d = tl.arange(0, HEAD_DIM)
    base = row * S + i
    mx = tl.load(Stats + base * 2)
    den = tl.load(Stats + base * 2 + 1)
    scale = tl.math.exp2(mx - tl.max(mx, 0))
    acc = tl.load(Part + base[:, None] * HEAD_DIM + d[None, :])
    tl.store(
        Out + tok * SO + head * HEAD_DIM + d,
        (tl.sum(acc * scale[:, None], 0) / tl.sum(scale * den, 0)).to(OUT_DTYPE),
    )


@triton.jit
def _merge_decode_kernel(
    Part,
    Stats,
    Out,
    HEAD_DIM: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    S: tl.constexpr,
):
    row = tl.program_id(0)
    i = tl.arange(0, S)
    d = tl.arange(0, HEAD_DIM)
    base = row * S + i
    mx = tl.load(Stats + base * 2)
    den = tl.load(Stats + base * 2 + 1)
    scale = tl.math.exp2(mx - tl.max(mx, 0))
    acc = tl.load(Part + base[:, None] * HEAD_DIM + d[None, :])
    tl.store(
        Out + row * HEAD_DIM + d,
        (tl.sum(acc * scale[:, None], 0) / tl.sum(scale * den, 0)).to(OUT_DTYPE),
    )


def _tl_dtype(dtype: torch.dtype):
    if dtype == torch.bfloat16:
        return tl.bfloat16
    if dtype == torch.float16:
        return tl.float16
    raise ValueError(f"packed_q4 supports bfloat16 and float16, got {dtype}.")


def _geometry(head_size: int) -> tuple[int, int, int, int]:
    if head_size not in SUPPORTED_HEAD_SIZES:
        raise ValueError(
            f"packed_q4 supports head_size in {SUPPORTED_HEAD_SIZES}, "
            f"got {head_size}."
        )
    num_groups = head_size // _GROUP_SIZE
    num_packed = head_size // 4
    half_slot = num_packed + 2 * num_groups
    slot_i16 = 2 * half_slot
    return num_groups, num_packed, half_slot, slot_i16


def triton_packed_q4_write(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Quantize and store K and V into packed Q4 LBNHC cache `[B, H_kv, BS, C]`."""
    num_tokens = slot_mapping.numel()
    if num_tokens == 0:
        return
    num_kv_heads = key.shape[1]
    head_size = key.shape[2]
    num_groups, num_packed, half_slot, slot_i16 = _geometry(head_size)

    c = kv_cache.view(torch.int16)
    assert c.shape[1] == num_kv_heads and c.shape[-1] == slot_i16
    assert c.stride(-1) == 1
    block_size = c.size(2)

    for off, x in ((0, key), (half_slot, value)):
        assert x.stride(-1) == 1
        _write_kernel[(num_tokens, num_kv_heads)](
            x,
            c,
            slot_mapping,
            block_size,
            x.stride(0),
            x.stride(1),
            *c.stride()[:3],
            off,
            head_size,
            num_groups,
            num_packed,
        )


def triton_packed_q4_decode(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    output: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    scale: float,
    max_num_splits: int = 128,
) -> torch.Tensor:
    """CUDA-graph-safe split-K Packed Q4 decode attention."""
    m, num_heads, head_size = query.shape
    c = kv_cache.view(torch.int16)
    num_kv_heads = c.size(1)
    block_size = c.size(2)
    assert num_heads % num_kv_heads == 0
    gqa_group = num_heads // num_kv_heads
    num_groups, num_packed, half_slot, slot_i16 = _geometry(head_size)
    assert c.shape[-1] == slot_i16 and output.is_contiguous()
    assert query.stride(1) == head_size and query.stride(2) == 1

    r = seq_lens.numel()
    g_pad = max(16, triton.next_power_of_2(gqa_group))
    max_reqs = triton.next_power_of_2(max(16, r))
    bn = 64 if (m == 1 and block_size % 64 == 0 and head_size <= 128) else 32
    assert block_size % bn == 0, f"block_size={block_size} must be divisible by {bn}"

    splits = triton.next_power_of_2(max(1, max_num_splits // max(1, m)))
    out_tl = _tl_dtype(query.dtype)
    scale_log2 = scale * _LOG2E

    if splits > 1:
        part = torch.empty(
            (m * num_heads, splits, head_size), device=c.device, dtype=torch.float32
        )
        stats = torch.empty(
            (m * num_heads, splits, 2), device=c.device, dtype=torch.float32
        )
    else:
        part = output
        stats = None

    _decode_kernel[(m, num_kv_heads, splits)](
        query,
        c,
        part,
        stats,
        query_start_loc,
        seq_lens,
        block_table,
        r,
        query.stride(0),
        output.stride(0),
        block_size,
        *c.stride()[:3],
        block_table.stride(0),
        scale_log2,
        num_heads,
        gqa_group,
        g_pad,
        head_size,
        num_groups,
        num_packed,
        half_slot,
        out_tl,
        splits,
        bn,
        max_reqs,
        num_warps=4,
        num_stages=2,
    )
    if splits > 1:
        _merge_decode_kernel[(m * num_heads,)](
            part, stats, output, head_size, out_tl, splits
        )
    return output


def triton_packed_q4_prefill(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    output: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    scale: float,
    max_query_len: int,
    max_seq_len: int,
    num_actual_tokens: int,
    has_decodes: bool = True,
    max_num_splits: int = 128,
) -> torch.Tensor:
    """Zero-BF16-buffer native Packed Q4 prefill (and optional mixed decode)."""
    _, num_heads, head_size = query.shape
    c = kv_cache.view(torch.int16)
    num_kv_heads = c.size(1)
    block_size = c.size(2)
    assert num_heads % num_kv_heads == 0
    gqa_group = num_heads // num_kv_heads
    num_groups, num_packed, half_slot, slot_i16 = _geometry(head_size)
    assert c.shape[-1] == slot_i16 and output.is_contiguous()
    assert query.stride(1) == head_size and query.stride(2) == 1

    r = seq_lens.numel()
    out_tl = _tl_dtype(query.dtype)
    scale_log2 = scale * _LOG2E

    bn = 64 if (block_size % 64 == 0 and head_size <= 128) else 32
    assert block_size % bn == 0, f"block_size={block_size} must be divisible by {bn}"

    skip_decode = has_decodes and r > 1
    if skip_decode:
        g_pad = max(16, triton.next_power_of_2(gqa_group))
        splits_d = triton.next_power_of_2(max(1, max_num_splits // max(1, r)))
        bn_d = 32 if block_size % 32 == 0 else bn
        part_d = torch.empty(
            (r * num_heads, splits_d, head_size), device=c.device, dtype=torch.float32
        )
        stats_d = torch.empty(
            (r * num_heads, splits_d, 2), device=c.device, dtype=torch.float32
        )
        _decode_mixed_kernel[(r, num_kv_heads, splits_d)](
            query,
            c,
            part_d,
            stats_d,
            query_start_loc,
            seq_lens,
            block_table,
            query.stride(0),
            block_size,
            *c.stride()[:3],
            block_table.stride(0),
            scale_log2,
            num_heads,
            gqa_group,
            g_pad,
            head_size,
            num_groups,
            num_packed,
            half_slot,
            out_tl,
            splits_d,
            bn_d,
            num_warps=4,
            num_stages=2,
        )
        _merge_decode_mixed_kernel[(r * num_heads,)](
            part_d,
            stats_d,
            output,
            query_start_loc,
            output.stride(0),
            num_heads,
            head_size,
            out_tl,
            splits_d,
        )

    g_tile = triton.next_power_of_2(gqa_group)
    if head_size == 256:
        target_m = 64
        nw, ns = 4, 1
    elif max_query_len >= 512 and g_tile <= 16:
        target_m = 256 if g_tile == 16 else 128
        nw, ns = 8, 1
    else:
        target_m = 128
        nw, ns = 8 if g_tile >= 8 else 4, 2

    bm = max(1, target_m // g_tile)
    # tl.dot requires M_ROWS >= 16
    while bm * g_tile < 16:
        bm *= 2

    est_tiles = triton.cdiv(max_query_len, bm) * num_kv_heads
    if max_query_len < 512 and max_seq_len >= 1024 and est_tiles < 128:
        splits_p = triton.next_power_of_2(min(32, max(1, 128 // max(1, est_tiles))))
    else:
        splits_p = 1

    if splits_p == 1:
        _prefill_kernel[(triton.cdiv(max_query_len, bm), r, num_kv_heads)](
            query,
            c,
            output,
            None,
            query_start_loc,
            seq_lens,
            block_table,
            query.stride(0),
            output.stride(0),
            block_size,
            *c.stride()[:3],
            block_table.stride(0),
            scale_log2,
            num_heads,
            num_kv_heads,
            gqa_group,
            g_tile,
            head_size,
            num_groups,
            num_packed,
            half_slot,
            out_tl,
            bm,
            bn,
            1,
            skip_decode,
            num_warps=nw,
            num_stages=ns,
        )
    else:
        part_p = torch.empty(
            (num_actual_tokens * num_heads, splits_p, head_size),
            device=c.device,
            dtype=torch.float32,
        )
        stats_p = torch.empty(
            (num_actual_tokens * num_heads, splits_p, 2),
            device=c.device,
            dtype=torch.float32,
        )
        _prefill_kernel[
            (triton.cdiv(max_query_len, bm), r, num_kv_heads * splits_p)
        ](
            query,
            c,
            part_p,
            stats_p,
            query_start_loc,
            seq_lens,
            block_table,
            query.stride(0),
            output.stride(0),
            block_size,
            *c.stride()[:3],
            block_table.stride(0),
            scale_log2,
            num_heads,
            num_kv_heads,
            gqa_group,
            g_tile,
            head_size,
            num_groups,
            num_packed,
            half_slot,
            out_tl,
            bm,
            bn,
            splits_p,
            skip_decode,
            num_warps=nw,
            num_stages=ns,
        )
        _merge_prefill_kernel[(max_query_len, r, num_heads)](
            part_p,
            stats_p,
            output,
            query_start_loc,
            output.stride(0),
            num_heads,
            head_size,
            out_tl,
            splits_p,
            skip_decode,
        )
    return output
