# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paired sparse GQA prefill for a single request on SM80."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _mark(
    Indices,
    Bits,
    Requests,
    Positions,
    Table,
    Pages,
    LIMIT: tl.constexpr,
    WORDS: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, 512)
    pos = tl.load(Positions + row)
    ok = (tl.load(Requests + row) == 0) & (pos >= 2047) & (pos < LIMIT)
    length = tl.where(ok, pos + 1, 0).to(tl.int32)
    ids = tl.load(Indices + row * 512 + col)
    valid = (ids >= 0) & (ids < length // 4)
    page = tl.load(Table + (length - 1) // 16, length % 4 != 0, 0)
    ok &= (page >= 0) & (page < Pages)
    tl.atomic_or(
        Bits + row * WORDS + (ids >> 5),
        1 << (ids & 31),
        mask=valid & ok,
        sem="relaxed",
    )


@triton.jit
def _compact(Bits, Blocks, Counts, Table, pages, width, WORDS: tl.constexpr):
    pair = tl.program_id(0)
    block = tl.arange(0, WORDS * 32)
    word = pair * 2 * WORDS + block // 32
    a = tl.load(Bits + word)
    b = tl.load(Bits + word + WORDS)
    # Low bits select the first row, the second row or both.
    tag = ((a >> (block % 32)) & 1) | (((b >> (block % 32)) & 1) << 1)
    # Resolve a shared block once for all heads and splits.
    page = tl.load(Table + block // 4, block // 4 < width, -1)
    tag = tl.where((page >= 0) & (page < pages), tag, 0)
    physical = page * 16 + (block % 4) * 4
    keep = (tag != 0).to(tl.int32)
    rank = tl.cumsum(keep, 0)
    tl.store(Blocks + pair * 1024 + rank - 1, physical + tag, tag != 0)
    # Missing, invalid and repeated blocks all reduce the bitmap cardinality.
    complete = (tl.sum(tag & 1, 0) == 512) & (tl.sum(tag & 2, 0) == 1024)
    tl.store(Counts + pair, tl.where(complete, tl.sum(keep, 0), -1))


@triton.jit
def _attend(
    Q,
    K,
    V,
    Indices,
    Blocks,
    Counts,
    Partial,
    Stats,
    Table,
    Pages: tl.constexpr,
    Positions,
    LIMIT: tl.constexpr,
    SPLITS: tl.constexpr,
):
    pair = tl.program_id(0)
    head = tl.program_id(1)
    split = tl.program_id(2)
    d = tl.arange(0, 256)
    m = tl.arange(0, 16)
    # One pair of queries fills a 16-row MMA tile for each KV head.
    row = pair * 2 + m // 8
    qhead = row * 16 + head * 8 + m % 8
    q = tl.load(Q + qhead[:, None] * 256 + d[None, :])
    mx = tl.full((16,), -float("inf"), tl.float32)
    z = tl.full((16,), 0.0, tl.float32)
    acc = tl.full((16, 256), 0.0, tl.float32)
    # A rejected pair runs no tiles, including the two partial tails.
    count_blocks = tl.load(Counts + pair)
    end = tl.where(count_blocks < 0, -64, count_blocks * 4)
    tail = (tl.arange(0, 64) - end) & 63
    # A partial final block belongs only to its source row.
    use_tail = (tail >= 0) & (tail < 6)
    pos = tl.load(Positions + pair * 2 + tail // 3, use_tail, -1).to(tl.int32) + 1
    rest = tl.where(tail % 3 < pos % 4, pos // 4 * 4 + tail % 3, -1)
    page = tl.load(Table + rest // 16, (rest >= 0) & (rest < LIMIT), -1)
    rest = tl.where((page >= 0) & (page < Pages), page * 16 + rest % 16, -1)
    for start in range(split * 64, end + 6, SPLITS * 64):
        x = start + tl.arange(0, 64)
        packed = tl.load(Blocks + pair * 1024 + x // 4, x < end, 0)
        token = tl.where(x < end, (packed & -4) + x % 4, rest)
        tag = tl.where(x < end, packed & 3, tl.where(x - end < 3, 1, 2))
        valid = (token >= 0) & (x < end + 6)
        selected = ((tag[None, :] & (1 << (m[:, None] // 8))) != 0) & valid[None, :]
        offset = token[:, None] * 512 + head * 256 + d[None, :]
        k = tl.load(K + offset, valid[:, None], 0.0)
        v = tl.load(V + offset, valid[:, None], 0.0)
        scores = tl.dot(q, tl.trans(k)) * (1.4426950408889634 / 16)
        dot = tl.where(selected, scores, -float("inf"))
        new = tl.maximum(mx, tl.max(dot, 1))
        safe = tl.where(new == -float("inf"), 0.0, new)
        alpha = tl.exp2(mx - safe)
        prob = tl.exp2(dot - safe[:, None])
        acc = tl.dot(prob.to(v.dtype), v, acc * alpha[:, None])
        z = z * alpha + tl.sum(prob, 1)
        mx = new
    idx = qhead * SPLITS + split
    tl.store(Partial + idx[:, None] * 256 + d[None, :], acc)
    tl.store(Stats + idx * 2, mx)
    tl.store(Stats + idx * 2 + 1, z)


@triton.jit
def _merge(Partial, Stats, Out, Gate, Requests):
    i = tl.program_id(0)
    a = tl.arange(0, 4) + i * 4
    d = tl.arange(0, 256)
    m = tl.load(Stats + a * 2)
    z = tl.load(Stats + a * 2 + 1)
    peak = tl.max(m, 0)
    w = tl.exp2(m - tl.where(peak == -float("inf"), 0.0, peak))
    acc = tl.load(Partial + a[:, None] * 256 + d[None, :])
    denom = tl.sum(z * w, 0)
    value = tl.sum(acc * w[:, None], 0) / tl.where(denom > 0, denom, 1.0)
    gate = tl.load(Gate + i * 256 + d).to(tl.float32)
    value = value.to(tl.bfloat16).to(tl.float32) * tl.sigmoid(gate)
    tl.store(Out + i * 256 + d, tl.where(tl.load(Requests + i // 16) == 0, value, 0.0))


def paired_prefill(q, k, v, indices, table, requests, gate, out, positions):
    """Run gated BF16 prefill on one 16-token NHD page table.
    Each row must contain 512 distinct complete four-token blocks. The caller
    guarantees the selected positions are causal and belong to one request.
    """
    n = q.shape[0]
    if not q.is_cuda or torch.cuda.get_device_capability(q.device) != (8, 0):
        raise ValueError("Paired QSA requires SM80")
    if n == 0 or n % 2 or q.shape != (n, 16, 256):
        raise ValueError(
            "Expected an even number of rows and 16 query heads of size 256"
        )
    if k.ndim != 4 or table.ndim != 2:
        raise ValueError("Expected rank-4 caches and a rank-2 page table")
    if k.shape[0] > 262144:
        raise ValueError("Paired QSA uses 32-bit cache offsets")
    limit = table.shape[-1] * 16
    if table.shape != (1, limit // 16) or requests.shape != (n,):
        raise ValueError("Expected exactly one request")
    if k.shape[1:] != (16, 2, 256) or v.shape != k.shape or k.shape[0] == 0:
        raise ValueError("Expected nonempty NHD caches with 16-token pages")
    if gate is None or gate.shape != q.shape or out.shape != q.shape:
        raise ValueError("Output and gate must match the query shape")
    if table.dtype != torch.int32 or requests.dtype != torch.int32:
        raise ValueError("Expected int32 page and request metadata")
    data = (q, k, v, gate, out)
    tensors = (*data, indices, table, requests, positions)
    if positions.dtype != torch.int64 or positions.shape != (n,):
        raise ValueError("Expected one int64 position per row")
    if not 2048 <= limit <= 16384 or indices.shape != (n, 512):
        raise ValueError("Unsupported paired QSA context or index layout")
    if any(x.device != q.device or not x.is_contiguous() for x in tensors):
        raise ValueError("Paired QSA requires contiguous tensors on the query device")
    if any(x.dtype != torch.bfloat16 for x in data) or indices.dtype != torch.int32:
        raise ValueError("Unexpected QSA data or index dtype")
    words = triton.next_power_of_2(triton.cdiv(limit, 128))
    splits = 4
    with torch.accelerator.device_index(q.device.index):
        bits = torch.zeros((n, words), dtype=torch.int32, device=q.device)
        blocks = torch.empty((n // 2, 1024), dtype=torch.int32, device=q.device)
        counts = torch.empty((n // 2,), dtype=torch.int32, device=q.device)
        partial = torch.empty((n, 16, 4, 256), dtype=torch.float32, device=q.device)
        stats = torch.empty((n, 16, 4, 2), dtype=torch.float32, device=q.device)
        _mark[(n,)](indices, bits, requests, positions, table, k.shape[0], limit, words)
        _compact[(n // 2,)](
            bits, blocks, counts, table, k.shape[0], table.shape[1], words
        )
        if not torch.cuda.is_current_stream_capturing() and (counts < 0).any().item():
            raise ValueError("Invalid paired QSA selection or request metadata")
        _attend[(n // 2, 2, splits)](
            q,
            k,
            v,
            indices,
            blocks,
            counts,
            partial,
            stats,
            table,
            k.shape[0],
            positions,
            limit,
            splits,
            num_warps=4,
            num_stages=3,
        )
        _merge[(n * 16,)](partial, stats, out, gate, requests, num_warps=1)
    return out
