# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vllm-project/vllm#67421 at 28f094565b (Apache-2.0):
# vllm/models/qwen3_5/amd/specialized_decode/mono/stages/gemv.py
"""bf16 GEMV pieces the kernels share: 16 weight rows a task against up
to 16 token rows in LDS, one `mfma_f32_16x16x32_bf16` per 32 K.

K is walked in 128-wide chunks, wave w taking chunks w, w + 8, ...; a lane reads
64 contiguous bytes of its row a chunk (4 dwordx4 at q 32 + g 8 elements: lane
group g = lane / 16), and the token rows are read at the same K. The K order
inside a chunk is a permutation both operands share, so the dot is unchanged.

A weight may instead hold amd_kernels' load-time GEMM layout (`pack_weight`):
[rows / 16, K / 32, 4 lane groups, 16 rows, 8 K], so each 16-row, 32-K block is
1 KB in exactly the lanes' operand order. `loads(packed=True)` reads the same
operands from it: each dwordx4 of the wave is 1 KB contiguous.
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from vllm.models.ergo.amd.mono.base import THREADS, WAVES
from vllm.models.ergo.amd.mono.common import gfx942 as G942
from vllm.models.ergo.amd.mono.common.arch import GFX942
from vllm.models.ergo.amd.mono.ops import (
    CM_DEV,
    CM_NT,
    mfma_bf16,
    rsrc,
    traced,
)

ROWS = 16
KCH = 128
LDS_PAD = 8  # bf16 a padded token row


def chunks(k):
    """A wave's K chunks for K = `k`: (count a wave, total)."""
    n = k // KCH
    return (n + WAVES - 1) // WAVES, n


def pack_weight(w):
    """The `[N, K]` bf16 weight `w` in the layout `loads(packed=True)` reads
    (amd_kernels' `gemm.bf16_skinny_common.pack_weight`)."""
    n, k = w.shape
    return w.view(n // 16, 16, k // 32, 4, 8).permute(0, 2, 3, 1, 4).reshape(n, k)


def loads(lane, wave, w, row0, k, nt=True, ldk=None, k0=0, packed=False):
    """This wave's operands of weight rows `row0` .. + 16 (`ldk` bf16 a row
    at `w`, row-major or `packed`, K columns `k0` .. `k0 + k`): a list a chunk
    (clamped into K: `mfmas` zeroes the extra). `row0` is a multiple of 16."""
    per, n = chunks(k)
    ldk = k if ldk is None else ldk
    r_w = rsrc(w)
    row = row0 + lane % ROWS
    g = lane // ROWS
    out = []
    for i in range(per):
        ch = fx.min(wave + WAVES * i, n - 1)
        if packed:
            # block (row0 / 16, K / 32) at 1 KB a block, lane l's 16 B at 16 l
            base = (row0 * ldk + (k0 + ch * KCH) * ROWS) // 2 + lane * 4
            step = 256
        else:
            base = (row * ldk + k0 + ch * KCH + g * 8) // 2
            step = 16
        out.append(
            [
                fx.Vector(
                    bo.buffer_load(
                        r_w,
                        base + step * q,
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
    """`loads`' operands against token rows 0 .. s - 1 of the LDS rows `xl`
    (`xrow` bf16 a row) -> this wave's 16x16 accumulator."""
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


@traced
def rows_to_lds(tid, src, k, s, xl, xrow, cm=0, ldk=None, k0=0):
    """Columns k0 .. k0 + k of token rows 0 .. s - 1 of the bf16 [s, ldk] at
    `src` -> LDS (`xrow` a row), 16 B a lane."""
    ldk = k if ldk is None else ldk
    words = s * k // 8
    for i in range_constexpr((words + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, words - 1)
        t = e // (k // 8)
        kk = e % (k // 8) * 8
        v = fx.Vector(
            bo.buffer_load(
                rsrc(src),
                (t * ldk + k0 + kk) // 2,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=cm,
            )
        )
        if tid + THREADS * i < words:
            fx.ptr_store(v, xl + (t * xrow + kk) // 2)
    gpu.barrier()


def mfmas_global(lane, wave, x, ldk, k0, k, s, ops):
    """`mfmas` with the token rows read from global memory at device scope
    (bf16 `[s, ldk]` at `x`, columns k0 .. k0 + k): rows another CTA of the
    launch wrote. A wave reads only its own chunks, so the rows pass no LDS."""
    per, n = chunks(k)
    g = lane // ROWS
    t = fx.min(lane % ROWS, s - 1)
    r_x = rsrc(x)
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    xs = []
    for i in range_constexpr(per):
        kk = fx.min(wave + WAVES * i, n - 1) * KCH + g * 8
        xs.append(
            [
                fx.Vector(
                    bo.buffer_load(
                        r_x,
                        (t * ldk + k0 + kk + 32 * q) // 2,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
                for q in range(4)
            ]
        )
    for i in range_constexpr(per):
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


def mfmas_global_tiles(lane, wave, x, ldk, k0, k, s, ops):
    """`mfmas_global` for `nt = (s + 15) // 16` 16-token tiles, reusing the
    weight operands `ops` across every tile."""
    nt = (s + ROWS - 1) // ROWS
    if nt == 1:
        return [mfmas_global(lane, wave, x, ldk, k0, k, s, ops)]
    per, n = chunks(k)
    g = lane // ROWS
    r_x = rsrc(x)
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(nt)]
    for i in range_constexpr(per):
        live = wave + WAVES * i < n
        kk = fx.min(wave + WAVES * i, n - 1) * KCH + g * 8
        for q in range_constexpr(4):
            w_bf = ops[i][q].bitcast(fx.BFloat16)
            for tm in range_constexpr(nt):
                t = fx.min(tm * ROWS + lane % ROWS, s - 1)
                xb = fx.Vector(
                    bo.buffer_load(
                        r_x,
                        (t * ldk + k0 + kk + 32 * q) // 2,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
                if const_live(per, n):
                    xb = fx.Vector.from_elements(
                        [live.select(xb[d], fx.Int32(0)) for d in range(4)], fx.Int32
                    )
                accs[tm] = mfma_bf16(w_bf, xb.bitcast(fx.BFloat16), accs[tm])
    return accs


# ---------------------------------------------------------------- MXFP8 weights
# A weight packed by `shared.pack_mxfp8`: e4m3 codes `[rows, K]` with each 128-K
# chunk's bytes permuted so lane group g's 32 bytes (K 32 q + 8 g .. + 7 of
# q = 0 .. 3, `loads`' order) are contiguous, then the e8m0 codes
# `[rows, K / 32]` at byte rows K. A lane's chunk is 2 dwordx4 + 1 scale dword.


def loads_mx(lane, wave, w, rows, row0, k, ldk=None, k0=0):
    """`loads` of an MXFP8-packed weight (`rows` x `ldk` codes at `w`): a list
    a chunk of (8 code dwords, the chunk's 4 scale bytes)."""
    per, n = chunks(k)
    ldk = k if ldk is None else ldk
    r_w = rsrc(w)
    row = row0 + lane % ROWS
    g = lane // ROWS
    sbase = rows * ldk // 4
    out = []
    for i in range(per):
        ch = fx.min(wave + WAVES * i, n - 1)
        base = (row * ldk + k0 + ch * KCH + g * 32) // 4
        codes = [
            fx.Vector(
                bo.buffer_load(
                    r_w, base + 4 * h, vec_width=4, dtype=T.i32, cache_modifier=CM_NT
                )
            )
            for h in range(2)
        ]
        sc = bo.buffer_load(
            r_w,
            sbase + (row * ldk + k0 + ch * KCH) // 128,
            vec_width=1,
            dtype=T.i32,
            cache_modifier=CM_NT,
        )
        out.append((codes, sc))
    return out


def deq_mx(ops):
    """`loads_mx`' operands -> `loads`' bf16 operands (a chunk: 4 x 4 dwords)."""
    out = []
    for codes, sc in ops:
        sc = fx.Int32(sc)
        q4 = []
        for q in range(4):
            scale = (((sc >> (8 * q)) & 255) << 23).bitcast(fx.Float32)
            d0 = codes[q // 2][2 * (q % 2)]
            d1 = codes[q // 2][2 * (q % 2) + 1]
            q4.append(
                fx.Vector.from_elements(
                    [
                        _fp8x2_bf16(d, scale, hi)
                        for d in (d0, d1)
                        for hi in (False, True)
                    ],
                    fx.Int32,
                )
            )
        out.append(q4)
    return out


def _fp8x2_bf16(word, scale, hi):
    """Two e4m3 codes (`word`'s low / high 16 bits) x `scale` -> a bf16 pair."""
    if GFX942:
        return G942.ocp2_bf16(word, scale, hi)
    v = rocdl.cvt_scalef32_pk_bf16_fp8(
        T.vec(2, T.bf16), fx.Int32(word).ir_value(), fx.Float32(scale).ir_value(), hi
    )
    return fx.Vector(v).bitcast(fx.Int32)[0]
