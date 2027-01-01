# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Four native BF16 products over five eight-row DSpark snapshots."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import T

from vllm.models.kimi_k3.amd.specialized_decode.draft.mx_context import store_parts
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ops import (
    CM_NT,
    mfma_bf16,
    rsrc,
    traced,
)


def _load(ptr, word, cm=0):
    v = bo.buffer_load(ptr, word, vec_width=4, dtype=T.i32, cache_modifier=cm)
    return fx.Vector(v).bitcast(fx.BFloat16)


def _tile(weight, a, b, tid, panel, red, late, second):
    # Each CTA owns 16 outputs. Each wave covers 32 of 256 channels.
    # 91 reads snapshots 76 and 80 plus half of 84. 92 uses the packed
    # rows written by 91, beginning at the other half of 84.
    lane = tid % 64
    offset = (lane % 8) * (17920 if late else 3584) + tid // 64 * 16 + lane // 16 * 4
    start = (70 if late else 0) + (28 if second else 0)
    w, x, y = rsrc(weight), rsrc(a), rsrc(b)

    def issue(j):
        ww = _load(w, (panel * 140 + j + start) * 2048 + tid * 4, CM_NT)
        if late:
            xx = _load(x, offset + (j + start) * 128)
        elif j < 28:
            xx = _load(x, offset + j * 128)
        else:
            xx = _load(y, offset + (j - 28) * 128)
        return ww, xx

    n, depth = (42 if second else 28), 9
    slots = [issue(j) for j in range(depth)]
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for j in range(n):
        if j + depth < n:
            slots.append(issue(j + depth))
        rocdl.sched_barrier(0)
        acc = mfma_bf16(slots[j][0], slots[j][1], acc)
        rocdl.sched_barrier(0)
    fx.ptr_store(acc, red + tid * 4)


@traced
def fuse(weight, parts, a, b, c, red, tid, bid, late):
    if bid < 56:
        _tile(weight, a, a, tid, bid, red, late, False)
    else:
        _tile(weight, b, c, tid, bid - 56, red, late, True)
    gpu.barrier()
    if tid < 64:
        # This helper only reduces eight FP32 wave sums into two FP32 columns.
        store_parts(red, parts, bid + 112 * late, tid)
    gpu.barrier()
