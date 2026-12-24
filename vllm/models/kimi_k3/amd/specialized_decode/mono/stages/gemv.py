# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""bf16 GEMV pieces the K3 mono kernels share: 16 weight rows a task against up
to 16 token rows in LDS, one ``mfma_f32_16x16x32_bf16`` per 32 K.

K is walked in 128-wide chunks, wave w taking chunks w, w + 8, ...; a lane reads
64 contiguous bytes of its row a chunk (4 dwordx4 at q 32 + g 8 elements: lane
group g = lane / 16), and the token rows are read at the same K. The K order
inside a chunk is a permutation both operands share, so the dot is unchanged.
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import T

from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ops import (
    CM_DEV,
    CM_NT,
    mfma_bf16,
    rsrc,
    traced,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import THREADS, WAVES

ROWS = 16
KCH = 128
LDS_PAD = 8  # bf16 a padded token row
TILE = 16  # token rows an MFMA's B operand holds
XTILE_BYTES = 116 * 1024  # a tile of x rows in LDS at most


def tile_rows(k):
    """Token rows an LDS tile of K = ``k`` (padded) bf16 rows holds: 16, or 8
    for the 7168-wide rows (16 of them are 229 KB)."""
    n = TILE
    while n > 1 and n * (k + LDS_PAD) * 2 > XTILE_BYTES:
        n //= 2
    return n


def token_tiles(s, n=TILE):
    """(first token, rows) of each tile of ``n`` rows over S = ``s``."""
    return [(t0, min(n, s - t0)) for t0 in range(0, s, n)]


def chunks(k):
    """A wave's K chunks for K = ``k``: (count a wave, total)."""
    n = k // KCH
    return (n + WAVES - 1) // WAVES, n


def tiled_loads(lane, wave, w, row0, k, steps=None):
    """BF16 weights from runtime.tiled.pack, in the order consumed by mfmas."""
    per, n = chunks(k)
    r_w = rsrc(w)
    # Dwords. Each chunk of 16 x 128 elements has four 1 KiB tiles.
    head = row0 * (k // 2) + lane * 4
    out = []
    for i in range(per) if steps is None else steps:
        ch = wave + WAVES * i
        if per * WAVES != n:
            ch = fx.min(ch, n - 1)
        start = head + ch * 1024
        out.append(
            [
                fx.Vector(
                    bo.buffer_load(
                        r_w,
                        start + q * 256,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_NT,
                    )
                )
                for q in range(4)
            ]
        )
    return out


def loads(lane, wave, w, row0, k, nt=True, ldk=None, k0=0):
    """This wave's operands of weight rows ``row0`` .. + 16 (row-major, ``ldk``
    bf16 a row at ``w``, K columns ``k0`` .. ``k0 + k``): a list a chunk
    (clamped into K: ``mfmas`` zeroes the extra)."""
    per, n = chunks(k)
    ldk = k if ldk is None else ldk
    r_w = rsrc(w)
    row = row0 + lane % ROWS
    g = lane // ROWS
    out = []
    for i in range(per):
        ch = fx.min(wave + WAVES * i, n - 1)
        base = (row * ldk + k0 + ch * KCH + g * 8) // 2
        out.append(
            [
                fx.Vector(
                    bo.buffer_load(
                        r_w,
                        base + 16 * q,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_NT if nt else 0,
                    )
                )
                for q in range(4)
            ]
        )
    return out


def mfmas(lane, wave, xl, xrow, k, s, ops):
    """``loads``' operands against token rows 0 .. s - 1 of the LDS rows ``xl``
    (``xrow`` bf16 a row) -> this wave's 16x16 accumulator."""
    per, n = chunks(k)
    g = lane // ROWS
    t = fx.min(lane % ROWS, s - 1)
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for i in range_constexpr(per):
        ch = wave + WAVES * i
        live = ch < n
        kk = fx.min(ch, n - 1) * KCH + g * 8
        for q in range_constexpr(4):
            xb = fx.Vector(
                fx.ptr_load(
                    xl + (t * xrow + kk + 32 * q) // 2,
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
            )
            if const_live(per, n):
                xb = fx.Vector.from_elements(
                    [live.select(xb[d], fx.Int32(0)) for d in range(4)], fx.Int32
                )
            acc = mfma_bf16(
                ops[i][q].bitcast(fx.BFloat16), xb.bitcast(fx.BFloat16), acc
            )
    return acc


def const_live(per, n):
    """Whether some wave's last chunk is past K (its MFMA must add zero)."""
    return per * WAVES != n


def x_regs(lane, wave, src, k, s, i, cm=0, ldk=None, k0=0, t0=0):
    """Chunk i of this wave's ``mfmas`` token operands straight from the bf16
    [S, ldk] rows at ``src`` (columns k0 .., rows t0 .. t0 + s - 1, a lane's
    token clamped as ``mfmas``'): the 4 dwordx4 an LDS row would give it.
    A wave reads only its own chunks, so no LDS tile is needed."""
    _, n = chunks(k)
    ldk = k if ldk is None else ldk
    t = t0 + fx.min(lane % ROWS, s - 1)
    ch = fx.min(wave + WAVES * i, n - 1)
    base = (t * ldk + k0 + ch * KCH + (lane // ROWS) * 8) // 2
    r = rsrc(src)
    return [
        fx.Vector(
            bo.buffer_load(
                r, base + 16 * q, vec_width=4, dtype=T.i32, cache_modifier=cm
            )
        )
        for q in range(4)
    ]


def mfmas_regs(lane, wave, src, k, s, ops, cm=0, ldk=None, k0=0, t0=0, depth=None):
    """``mfmas`` with the token operands from ``x_regs``: the same MFMAs in the
    same order. A chunk's loads are issued ``depth`` chunks ahead of its
    MFMAs (all of them before the first: one memory latency)."""
    per, n = chunks(k)
    depth = per if depth is None else depth
    get = lambda i: x_regs(lane, wave, src, k, s, i, cm, ldk, k0, t0)  # noqa: E731
    xs = [get(i) for i in range(min(depth, per))]
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for i in range_constexpr(per):
        if i + depth < per:
            xs.append(get(i + depth))
        live = wave + WAVES * i < n
        for q in range_constexpr(4):
            xb = xs[i][q]
            if const_live(per, n):
                xb = fx.Vector.from_elements(
                    [live.select(xb[d], fx.Int32(0)) for d in range(4)], fx.Int32
                )
            acc = mfma_bf16(
                ops[i][q].bitcast(fx.BFloat16), xb.bitcast(fx.BFloat16), acc
            )
    return acc


@traced
def rows_to_lds(tid, src, k, s, xl, xrow, cm=0, ldk=None, k0=0, t0=0):
    """Columns k0 .. k0 + k of token rows t0 .. t0 + s - 1 of the bf16 [S, ldk]
    at ``src`` -> LDS rows 0 .. s - 1 (``xrow`` a row), 16 B a lane."""
    ldk = k if ldk is None else ldk
    words = s * k // 8
    for i in range_constexpr((words + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, words - 1)
        t = e // (k // 8)
        kk = e % (k // 8) * 8
        v = fx.Vector(
            bo.buffer_load(
                rsrc(src),
                ((t0 + t) * ldk + k0 + kk) // 2,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=cm,
            )
        )
        if tid + THREADS * i < words:
            fx.ptr_store(v, xl + (t * xrow + kk) // 2)
    gpu.barrier()


@traced
def rows_to_lds_first(tid, src, k, s, xl, xrow, cm=0, ldk=None, k0=0, t0=0, batch=0):
    """``rows_to_lds``, written loads-first: the copy's loads issued (``batch``
    at a time, 0: all), then their LDS stores. In a kernel that holds more than
    one body the compiler turns ``rows_to_lds``'s loop (a load, then a store
    under the thread's range test) into load / wait / store a chunk, and each
    wait also waits for the weight loads in flight (the KDA run kernel,
    ``mono/run.py``)."""
    ldk = k if ldk is None else ldk
    words = s * k // 8
    per = (words + THREADS - 1) // THREADS
    step = batch if batch else per
    for b0 in range_constexpr(0, per, step):
        ii = list(range(b0, min(per, b0 + step)))
        es = [fx.min(tid + THREADS * i, words - 1) for i in ii]
        tk = [(e // (k // 8), e % (k // 8) * 8) for e in es]
        vs = [
            fx.Vector(
                bo.buffer_load(
                    rsrc(src),
                    ((t0 + t) * ldk + k0 + kk) // 2,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=cm,
                )
            )
            for t, kk in tk
        ]
        for j in range_constexpr(len(ii)):
            t, kk = tk[j]
            if tid + THREADS * ii[j] < words:
                fx.ptr_store(vs[j], xl + (t * xrow + kk) // 2)
    gpu.barrier()


def dev_rows_to_lds(tid, src, k, s, xl, xrow, t0=0):
    """``rows_to_lds`` at device scope: rows another CTA of this launch wrote."""
    rows_to_lds(tid, src, k, s, xl, xrow, CM_DEV, t0=t0)
