# SPDX-License-Identifier: Apache-2.0
"""Rank-major argmax messages for equally spaced BF16 or FP16 shards."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _sender(x, out, width: tl.constexpr, BLOCK: tl.constexpr, INF: tl.constexpr):
    row = tl.program_id(0)
    base = x + row.to(tl.int64) * width
    best = tl.full((), -2147483648, tl.int32)
    for start in range(0, width, BLOCK):
        col = start + tl.arange(0, BLOCK)
        v = tl.load(base + col, mask=col < width, other=-float("inf"))
        bits = v.to(tl.uint16, bitcast=True).to(tl.int32)
        mag = bits & 32767
        score = tl.where(bits >= 32768, -mag, mag)
        # Both formats order finite magnitudes by bits, but NaNs start
        # immediately above the format-specific infinity.
        score = tl.where(mag > INF, 32767, score)
        key = (score << 16) | (65535 - col)
        best = tl.maximum(best, tl.max(key, 0))
    tl.store(out + row, best)


@triton.jit
def _receiver(words, ids, batch, width, TP: tl.constexpr):
    B: tl.constexpr = 32
    rows = tl.program_id(0) * B + tl.arange(0, B)
    best = tl.full((B,), -32768, tl.int32)
    token = tl.full((B,), 0, tl.int32)
    for rank in tl.range(TP, loop_unroll_factor=TP if TP <= 8 else 1):
        key = tl.load(words + rank * batch + rows, rows < batch, other=0)
        # Compare only high halves. A later rank can have a smaller local ID.
        score = key >> 16
        token = tl.where(score > best, rank * width + (65535 - (key & 65535)), token)
        best = tl.maximum(best, score)
    tl.store(ids + rows, token.to(tl.int64), rows < batch)


def pack(x):
    n, width = x.shape
    out = torch.empty((n, 1), device=x.device, dtype=torch.int32)
    if n:
        _sender[(n,)](
            x,
            out,
            width,
            min(16384, triton.next_power_of_2(width)),
            0x7C00 if x.dtype == torch.float16 else 0x7F80,
            num_warps=8,
        )
    return out


def select(words, tp, width):
    n = words.shape[0] // tp
    ids = torch.empty(n, device=words.device, dtype=torch.int64)
    if n:
        _receiver[((n + 31) // 32,)](words, ids, n, width, tp, num_warps=1)
    return ids
