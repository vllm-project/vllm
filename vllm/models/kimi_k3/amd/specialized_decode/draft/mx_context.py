# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reductions of the local FC of the five packed hidden snapshots in Kimi DSpark.

``store_parts`` writes a 16-row tile's eight wave sums as two FP32 columns of
one K-part; ``reduce`` sums a row's FP32 K-parts in increasing order and rounds
once to BF16.
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr.typing import T

from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ops import (
    bf16_pair,
    row_sum,
    rsrc,
)


def store_parts(red, out, bid, tid):
    tok = tid // 8
    col = (tid % 8) * 2
    a = row_sum(red, col, tok)
    b = row_sum(red, col + 1, tok)
    dst = (bid // 56) * 7168 + tok * 896 + (bid % 56) * 16 + col
    v = fx.Vector.from_elements([a, b], fx.Float32)
    bo.buffer_store(v.bitcast(fx.Int32), rsrc(out), dst)


def reduce(src, dst, i, parts):
    p = rsrc(src)
    rows = [
        fx.Vector(
            bo.buffer_load(p, j * 7168 + 4 * i, vec_width=4, dtype=T.i32)
        ).bitcast(fx.Float32)
        for j in range(parts)
    ]
    acc = rows[0]
    for j in range(1, parts):
        acc = acc + rows[j]
    words = fx.Vector.from_elements(
        [bf16_pair(acc[j], acc[j + 1]) for j in (0, 2)], fx.Float32
    )
    bo.buffer_store(words.bitcast(fx.Int32), rsrc(dst), i * 2)
