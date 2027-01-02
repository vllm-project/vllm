# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routed MoE of large prefill steps on gfx942 (MI300X, MI325X): wide tiles of
128 picks of one expert, FP4 weights expanded to FP8 in LDS, FP8 MFMA.

A step of at least `MIN_ROWS` rows (prefill chunks, mixed batches) runs:
1. Pick sort on the GPU into tiles of up to 128 picks of one expert
   (`build_tile_sort`, three launches, no host step).
2. x to FP8 e4m3 (FNUZ) with one scale a token (`build_quant_rows`).
3. Stage 1 (`build_stage1`): gate and up of every pick, SwiGLU, h in bf16.
4. h to FP8 with one scale a pick.
5. Stage 2 (`build_stage2`): down projection of every pick, times its router
   weight, a bf16 row a pick.
6. The 6 picks of a token summed (`moe_small.build_combine`).

The routed weights are the mono decode layer's gfx942 copies (`mono942`,
`weights942.moe_copies`): no extra weight copy. A stage unit is one tile
times 256 weight rows. The CTA's 512 threads load the unit's 256 rows of
one K round (128 values, 64 FP4 bytes a row), expand them once to FP8 with
the row's folded scales, and write them to LDS. Then 8 waves read them
for 4 x 4 MFMA tiles each. The weight scales are folded into the FP8 bytes:
block code c of a row whose smallest code is rmin becomes
e2m1 x 2^(c - rmin + 1 - 7), through a byte table (v_perm_b32). That is
exact while c - rmin <= 10. The model's experts have at most 5, and `build`
checks every row. So the MFMA chains over all of K, and the epilogue applies
the scales once: acc x scale(x row) x 2^(rmin - 121).

Measured on MI325X (TP4 share, one layer, own runs, 25 Nov 2026), against
the stock routed MoE: 1K rows 0.76x, 4K 0.64x, 16K 0.74x of its time.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.models.deepseek_v41.amd.mono.attention.device import kernel_symbol
from vllm.models.deepseek_v41.amd.mono.common.gfx942 import mfma_fp8, pair_i64
from vllm.models.deepseek_v41.amd.mono.common.ops import (
    fp8_pack4,
    hw_exp2,
    hw_rcp,
    rsrc,
    traced,
)
from vllm.models.deepseek_v41.amd.mono.stages.dims import MOE_INTER
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from .moe_small import build_combine
from .shapes import EXPERTS, HIDDEN, LIMIT, TOPK

logger = init_logger(__name__)

H = HIDDEN
TM = 128  # picks a tile
TW = 4 + TM  # table words a tile: expert, 0, count, 0, then TM picks (-1 past count)
THREADS = 512
GRID = 304  # one CTA a CU (48 KB of LDS a CTA)
RT = PT = 4  # a wave's row tiles and pick tiles of 16
NACC = RT * PT
NLD = 5  # load items a thread a round
ROW_DW = 32  # dwords a staged LDS row (128 bytes)
LOG2E = 1.4426950408889634
FP8_MAX = 224.0  # the gfx942 FNUZ bound the mono kernels use
MAX_SPREAD = 10  # largest code - row minimum the byte table keeps exact
MIN_ROWS = envs.VLLM_DSV41_GFX942_PREFILL_WS_MIN_ROWS
_STREAM = fx.Stream(None)


def enabled() -> bool:
    return envs.VLLM_DSV41_GFX942_PREFILL_WS


# ----------------------------------------------------------------- helpers
@traced
def _lut(code, rmin):
    """FNUZ bytes of the e2m1 magnitudes 0..7 times 2^(s - 7), s = code - rmin
    + 1, as (lo, hi) dwords for v_perm_b32."""
    s8 = (code - rmin + 1) << 3
    return s8 * 0x01010100 + 0x0C080000, s8 * 0x01010101 + 0x1C181410


def _expand_dw(w, lo, hi):
    """8 e2m1 nibbles (nibble i = K i) -> two dwords of FNUZ bytes: K 0, 2,
    4, 6 and K 1, 3, 5, 7. Needs no nibble 8 (-0), which moe_copies drops."""
    w = fx.Int32(w)
    ev = fx.Int32(rocdl.perm_b32(hi, lo, w & 0x07070707)) | ((w << 4) & -0x7F7F7F80)
    od = fx.Int32(rocdl.perm_b32(hi, lo, (w >> 4) & 0x07070707)) | (w & -0x7F7F7F80)
    return ev, od


def _pow2(rmin):
    """2^(rmin - 121) as f32: a row's folded weight scale."""
    return ((rmin + 6) << 23).bitcast(fx.Float32)


def _sw(row, chunk):
    """Dword offset of 16-byte chunk `chunk` (0..7) of LDS row `row`: XOR
    swizzle by row % 8, so a wave's 16-byte reads hit distinct banks."""
    return row * ROW_DW + ((chunk ^ (row % 8)) * 4)


def _units(count, n_blocks):
    n = fx.Int32(bo.buffer_load(rsrc(count), 0, vec_width=1, dtype=T.i32)) * n_blocks
    per = (n + GRID - 1) // GRID
    u0 = fx.block_idx.x * per
    return u0, fx.min(u0 + per, n)


def _ld_i32(addr, at):
    return fx.Int32(bo.buffer_load(rsrc(addr), at, vec_width=1, dtype=T.i32))


@fx.struct
class _Lds:
    w: fx.Array[fx.Int32, 2 * TM * ROW_DW, 16]
    a: fx.Array[fx.Int32, TM * ROW_DW, 16]


def _act_load(act, arow, k, quarter, a_dw):
    """Activation row arow, bytes 32 quarter .. + 31 of K round k."""
    ab = arow * a_dw + k * 32 + 8 * quarter
    return [
        fx.Vector(bo.buffer_load(rsrc(act), ab, vec_width=4, dtype=T.i32)),
        fx.Vector(bo.buffer_load(rsrc(act), ab + 4, vec_width=4, dtype=T.i32)),
    ]


def _put(ld, wbuf, abuf, wrow_l, hh, arow_l, quarter, rmin, rmin_ok=True):
    """Expand the thread's weight dwords and write weights and activations of
    the round to LDS. ld[0], ld[1]: dwords q = 2 hh, 2 hh + 1 (K 8 q .. + 7)
    of blocks 0..3 of the round, ld[2] the 4 block codes. Chunk 2 b + hh of
    the LDS row holds block b's K 16 hh .. + 15 in MFMA operand order."""
    code = fx.Int32(ld[2])
    for b in range_constexpr(4):
        lo, hi = _lut((code >> (8 * b)) & 0xFF, rmin)
        e0, o0 = _expand_dw(fx.Vector(ld[0])[b], lo, hi)
        e1, o1 = _expand_dw(fx.Vector(ld[1])[b], lo, hi)
        quad = fx.Vector.from_elements([e0, o0, e1, o1], fx.Int32)
        fx.ptr_store(quad, wbuf + _sw(wrow_l, 2 * b + hh))
    for i in range_constexpr(2):
        fx.ptr_store(fx.Vector(ld[3 + i]), abuf + _sw(arow_l, 2 * quarter + i))


def _mma(accs, wbuf, abuf, wr, wc, lane, g):
    """The wave's operands of the round from LDS and its 64 MFMAs."""
    vt = fx.Vector.make_type(4, fx.Int32)
    l16 = lane % 16

    def ops(buf, r):
        lo = fx.Vector(fx.ptr_load(buf + _sw(r, 2 * g), result_type=vt))
        hi = fx.Vector(fx.ptr_load(buf + _sw(r, 2 * g + 1), result_type=vt))
        return [
            pair_i64(lo[0], lo[1]),
            pair_i64(lo[2], lo[3]),
            pair_i64(hi[0], hi[1]),
            pair_i64(hi[2], hi[3]),
        ]

    a_ops = [ops(wbuf, 64 * wr + 16 * rt + l16) for rt in range_constexpr(RT)]
    b_ops = [ops(abuf, 64 * wc + 16 * p + l16) for p in range_constexpr(PT)]
    accs = list(accs)
    for rt in range_constexpr(RT):
        for q in range_constexpr(4):
            for p in range_constexpr(PT):
                accs[rt * PT + p] = mfma_fp8(
                    a_ops[rt][q], b_ops[p][q], accs[rt * PT + p]
                )
    return accs


@traced
def _mma_if(live, acc, wbuf, abuf, wr, wc, lane, g):
    """_mma when the wave's 64 picks are not all padding (wave-uniform)."""
    out = acc
    if live != 0:
        out = _mma(acc, wbuf, abuf, wr, wc, lane, g)
    return out


@traced
def _kloop(ld, put, rounds, wbuf, abuf, wr, wc, lane, g, live):
    """The K loop: two load sets in a ring, one round ahead. Per round: a
    barrier (the last round's LDS reads are done), expand and write, a
    barrier, the MFMAs, the next loads."""
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range_constexpr(NACC)]

    def step(acc, cur):
        gpu.barrier()
        put(cur)
        gpu.barrier()
        return _mma_if(live, acc, wbuf, abuf, wr, wc, lane, g)

    rocdl.sched_barrier(0)
    sa = ld(fx.Int32(0))
    rocdl.sched_barrier(0)
    sb = ld(fx.Int32(1))
    rocdl.sched_barrier(0)
    trips = (rounds - 2) // 2
    # FlyDSL traces range(..., init=...) into a loop-carried device loop, which mypy
    # checks as the Python builtin.
    for i2, st in range(fx.Int32(0), fx.Int32(trips), fx.Int32(1), init=accs + sa + sb):  # type: ignore[call-overload]  # ty: ignore[no-matching-overload, not-iterable]  # noqa: E501
        acc = [fx.Vector(st[i]) for i in range_constexpr(NACC)]
        a_ = [st[NACC + i] for i in range_constexpr(NLD)]
        b_ = [st[NACC + NLD + i] for i in range_constexpr(NLD)]
        k0 = fx.Int32(i2) * 2
        acc = step(acc, a_)
        rocdl.sched_barrier(0)
        a_ = ld(k0 + 2)
        rocdl.sched_barrier(0)
        acc = step(acc, b_)
        rocdl.sched_barrier(0)
        b_ = ld(k0 + 3)
        rocdl.sched_barrier(0)
        res = yield acc + a_ + b_
    acc = [fx.Vector(res[i]) for i in range_constexpr(NACC)]
    a_ = [res[NACC + i] for i in range_constexpr(NLD)]
    b_ = [res[NACC + NLD + i] for i in range_constexpr(NLD)]
    acc = step(acc, a_)
    if const_expr(rounds % 2 == 1):
        a_ = ld(fx.Int32(rounds - 1))
    acc = step(acc, b_)
    if const_expr(rounds % 2 == 1):
        acc = step(acc, a_)
    return acc


# ----------------------------------------------------------------- stage 1
@functools.cache
def build_stage1(inter: int):
    """H [P, inter] bf16 = SwiGLU(x w13) of every pick. w13 the mono copy
    [E, 2 inter, H / 2] (gate column c at row 2 c, up at 2 c + 1,
    `fp4_tile_major`), codes [E, 2 inter, H / 32] (`codes_tile_rounds`),
    rowmin int32 [E * 2 inter]. A unit is 128 columns: mono rows 256 j ..
    256 j + 255 of the expert (clamped past 2 inter, those columns are not
    stored). Thread tid loads mono row L = tid // 2, dwords 2 hh, 2 hh + 1
    (hh = tid % 2) of each block, contiguous across a 16-row tile. LDS row of
    mono row L: wave row 2 (col // 64) + (col % 64) // 32, row tile
    2 up + (col % 32) // 16, lane row col % 16 (col = L // 2, up = L % 2),
    so gate and up of a column land in row tiles rt and rt + 2 of one wave."""
    rows2 = 2 * inter
    n_blocks = -(-inter // 64)
    n_pairs = -(-n_blocks // 2)
    kb_dw = H // 8  # dwords a w13 row
    kc = H // 32  # code bytes a row
    rounds = H // 128

    @flyc.kernel(
        name=kernel_symbol("dsv41_ls_pws_s1", i=inter), known_block_size=[THREADS, 1, 1]
    )
    def kernel(
        w13: Int64,
        codes: Int64,
        rowmin: Int64,
        xb: Int64,
        xs: Int64,
        table: Int64,
        count: Int64,
        h: Int64,
    ):
        tid = fx.thread_idx.x
        lane = tid % 64
        wave = tid // 64
        # Waves w and w + 4 share a SIMD and are the two wave columns, so a
        # skipped column idles half of every SIMD, not two SIMDs.
        wr = wave % 4
        wc = wave // 4
        g = lane // 16
        lds = fx.SharedAllocator().allocate(_Lds).peek()
        wbuf, abuf = lds.w.ptr, lds.a.ptr
        L = tid // 2
        hh = tid % 2
        col = L // 2
        rem = col % 32
        wrow_l = (
            64 * (2 * (col // 64) + (col % 64) // 32)
            + 16 * (2 * (L % 2) + rem // 16)
            + rem % 16
        )
        arow_l = tid // 4
        quarter = tid % 4
        u0, u1 = _units(count, n_pairs)
        for u in range(u0, u1, 1):
            t = u // n_pairs
            pair = u % n_pairs
            e = _ld_i32(table, t * TW)
            grow = e * rows2 + fx.min(256 * pair + L, fx.Int32(rows2 - 1))
            tile = grow // 16
            r = grow % 16
            wb0 = tile * 16 * kb_dw + (16 * (2 * hh) + r) * 4
            cb0 = tile * 16 * kc // 4 + r * 2
            cp = _ld_i32(table, t * TW + 4 + arow_l)
            arow = fx.max(cp, fx.Int32(0)) // TOPK
            rmin = _ld_i32(rowmin, grow)
            live = fx.Int32(_ld_i32(table, t * TW + 2) > 64 * wc)

            # ld and put are traced inside this unit's iteration, so they
            # read this iteration's values (ruff B023 does not apply).
            def ld(k):
                wb = wb0 + k * 256  # noqa: B023
                return [
                    fx.Vector(bo.buffer_load(rsrc(w13), wb, vec_width=4, dtype=T.i32)),
                    fx.Vector(
                        bo.buffer_load(rsrc(w13), wb + 64, vec_width=4, dtype=T.i32)
                    ),
                    _ld_i32(codes, cb0 + (k // 2) * 32 + k % 2),  # noqa: B023
                ] + _act_load(xb, arow, k, quarter, H // 4)  # noqa: B023

            def put(cur):
                _put(cur, wbuf, abuf, wrow_l, hh, arow_l, quarter, rmin)  # noqa: B023

            accs = _kloop(ld, put, rounds, wbuf, abuf, wr, wc, lane, g, live)
            # Wave row wr: columns cb .. cb + 31 of block 2 pair + wr // 2.
            cb = (2 * pair + wr // 2) * 64 + 32 * (wr % 2)
            picks = [
                _ld_i32(table, t * TW + 4 + 64 * wc + 16 * p + lane % 16)
                for p in range_constexpr(PT)
            ]
            toks = [fx.max(pk, fx.Int32(0)) // TOPK for pk in picks]
            for rt in range_constexpr(2):
                c0 = cb + 16 * rt + 4 * g
                cs = fx.min(c0, fx.Int32(inter - 4))  # in bounds for a clamped block
                sg = [
                    _pow2(_ld_i32(rowmin, e * rows2 + 2 * (cs + q)))
                    for q in range_constexpr(4)
                ]
                su = [
                    _pow2(_ld_i32(rowmin, e * rows2 + 2 * (cs + q) + 1))
                    for q in range_constexpr(4)
                ]
                for p in range_constexpr(PT):
                    sx = fx.Float32(
                        bo.buffer_load(rsrc(xs), toks[p], vec_width=1, dtype=T.f32)
                    )
                    ag = fx.Vector(accs[rt * PT + p])
                    au = fx.Vector(accs[(rt + 2) * PT + p])
                    vals = []
                    for q in range_constexpr(4):
                        gq = fx.min(fx.Float32(ag[q]) * sx * sg[q], fx.Float32(LIMIT))
                        uq = fx.max(
                            fx.min(fx.Float32(au[q]) * sx * su[q], fx.Float32(LIMIT)),
                            fx.Float32(-LIMIT),
                        )
                        vals.append(
                            gq
                            * hw_rcp(fx.Float32(1.0) + hw_exp2(gq * fx.Float32(-LOG2E)))
                            * uq
                        )
                    packed = (
                        fx.Vector.from_elements(vals, fx.Float32)
                        .to(fx.BFloat16)
                        .bitcast(fx.Int32)
                    )
                    if (picks[p] >= 0) & (c0 < inter):
                        bo.buffer_store(packed, rsrc(h), (picks[p] * inter + c0) // 2)

    @flyc.jit
    def launch(
        w13: Int64,
        codes: Int64,
        rowmin: Int64,
        xb: Int64,
        xs: Int64,
        table: Int64,
        count: Int64,
        h: Int64,
        stream: fx.Stream = _STREAM,
    ):
        kernel(w13, codes, rowmin, xb, xs, table, count, h).launch(
            grid=(GRID,), block=(THREADS,), stream=stream
        )

    return launch


# ----------------------------------------------------------------- stage 2
@functools.cache
def build_stage2(inter: int):
    """Y [P, H] bf16 = (hq w2) x router weight of every pick. w2 the mono
    copy [E, H, inter / 2] (`fp4_tile_major`, a last short step of 2 blocks
    at TP4 and 1 at TP8), codes [E, H, inter / 32] row-major, rowmin int32
    [E * H]. hq [P, NP] FP8 with zero columns past inter. A unit is 256
    hidden rows. K rounds NP / 128; the short last step's missing blocks are
    zero weights."""
    np_ = -(-inter // 128) * 128
    kb = inter // 2  # bytes a w2 row
    full = kb // 64
    rest = kb % 64
    kc = inter // 32
    rounds = np_ // 128
    assert rounds == full + (1 if rest else 0)
    n_pairs = H // 256
    w_bytes = EXPERTS * H * kb
    c_dw_last = EXPERTS * H * kc // 4 - 1

    @flyc.kernel(
        name=kernel_symbol("dsv41_ls_pws_s2", i=inter), known_block_size=[THREADS, 1, 1]
    )
    def kernel(
        w2: Int64,
        codes: Int64,
        rowmin: Int64,
        hq: Int64,
        hs: Int64,
        wts: Int64,
        table: Int64,
        count: Int64,
        y: Int64,
    ):
        tid = fx.thread_idx.x
        lane = tid % 64
        wave = tid // 64
        wr = wave % 4
        wc = wave // 4
        g = lane // 16
        lds = fx.SharedAllocator().allocate(_Lds).peek()
        wbuf, abuf = lds.w.ptr, lds.a.ptr
        L = tid // 2
        hh = tid % 2
        arow_l = tid // 4
        quarter = tid % 4
        u0, u1 = _units(count, n_pairs)
        for u in range(u0, u1, 1):
            t = u // n_pairs
            pair = u % n_pairs
            e = _ld_i32(table, t * TW)
            grow = e * H + pair * 256 + L
            tile = grow // 16
            r = grow % 16
            tbase = tile * 4 * kb  # dwords
            cp = _ld_i32(table, t * TW + 4 + arow_l)
            arow = fx.max(cp, fx.Int32(0))
            rmin = _ld_i32(rowmin, grow)
            live = fx.Int32(_ld_i32(table, t * TW + 2) > 64 * wc)
            cbyte = grow * kc

            # ld and put are traced inside this unit's iteration, so they
            # read this iteration's values (ruff B023 does not apply).
            def ld(k):
                tail = k >= full
                nb = tail.select(fx.Int32(rest // 16), fx.Int32(4))
                out = []
                for jj in range_constexpr(2):
                    j = 2 * hh + jj
                    a = tail.select(
                        tbase + full * 256 + (16 * j + r) * (rest // 16),  # noqa: B023
                        tbase + k * 256 + (16 * j + r) * 4,  # noqa: B023
                    )
                    v = fx.Vector(
                        bo.buffer_load(rsrc(w2, w_bytes), a, vec_width=4, dtype=T.i32)
                    )
                    out.append(
                        fx.Vector.from_elements(
                            [
                                (fx.Int32(i) < nb).select(fx.Int32(v[i]), fx.Int32(0))
                                for i in range(4)
                            ],
                            fx.Int32,
                        )
                    )
                # Codes 4 k .. 4 k + 3 of the row, kc bytes a row (not dword aligned).
                b = cbyte + 4 * k  # noqa: B023
                d = b // 4
                sh = (b % 4) * 8
                v0 = _ld_i32(codes, d)
                v1 = _ld_i32(codes, fx.min(d + 1, fx.Int32(c_dw_last)))
                code = (sh == 0).select(v0, v0.shrui(sh) | (v1 << (32 - sh)))
                out.append(code)
                return out + _act_load(hq, arow, k, quarter, np_ // 4)  # noqa: B023

            def put(cur):
                _put(cur, wbuf, abuf, L, hh, arow_l, quarter, rmin)  # noqa: B023

            accs = _kloop(ld, put, rounds, wbuf, abuf, wr, wc, lane, g, live)
            picks = [
                _ld_i32(table, t * TW + 4 + 64 * wc + 16 * p + lane % 16)
                for p in range_constexpr(PT)
            ]
            prow = [fx.max(pk, fx.Int32(0)) for pk in picks]
            nb0 = pair * 256 + 64 * wr
            for rt in range_constexpr(RT):
                n0 = nb0 + 16 * rt + 4 * g
                sw = [
                    _pow2(_ld_i32(rowmin, e * H + n0 + q)) for q in range_constexpr(4)
                ]
                for p in range_constexpr(PT):
                    f = fx.Float32(
                        bo.buffer_load(rsrc(hs), prow[p], vec_width=1, dtype=T.f32)
                    ) * fx.Float32(
                        bo.buffer_load(rsrc(wts), prow[p], vec_width=1, dtype=T.f32)
                    )
                    a = fx.Vector(accs[rt * PT + p])
                    vals = [fx.Float32(a[q]) * f * sw[q] for q in range_constexpr(4)]
                    packed = (
                        fx.Vector.from_elements(vals, fx.Float32)
                        .to(fx.BFloat16)
                        .bitcast(fx.Int32)
                    )
                    if picks[p] >= 0:
                        bo.buffer_store(packed, rsrc(y), (picks[p] * H + n0) // 2)

    @flyc.jit
    def launch(
        w2: Int64,
        codes: Int64,
        rowmin: Int64,
        hq: Int64,
        hs: Int64,
        wts: Int64,
        table: Int64,
        count: Int64,
        y: Int64,
        stream: fx.Stream = _STREAM,
    ):
        kernel(w2, codes, rowmin, hq, hs, wts, table, count, y).launch(
            grid=(GRID,), block=(THREADS,), stream=stream
        )

    return launch


# ----------------------------------------------------------------- quantization
@functools.cache
def build_quant_rows(k: int, k_out: int):
    """bf16 [R, k] -> FNUZ e4m3 [R, k_out] (columns past k untouched: keep them
    zero) with even K first in each 8 (the order of the weight expansion),
    and f32 scales [R] (amax / 224). One CTA a row."""
    chunks = k // 8
    nt = 256

    @fx.struct
    class _Red:
        red: fx.Array[fx.Float32, nt, 16]

    @flyc.kernel(
        name=kernel_symbol("dsv41_ls_pws_quant", k=k, o=k_out),
        known_block_size=[nt, 1, 1],
    )
    def kernel(src: Int64, dst: Int64, scales: Int64):
        red = fx.SharedAllocator().allocate(_Red).peek().red.ptr
        tid = fx.thread_idx.x
        r = fx.block_idx.x
        amax = fx.Float32(0.0)
        # A loop-carried FlyDSL loop, see the main loop above.
        for c, st in range(fx.Int32(tid), fx.Int32(chunks), fx.Int32(nt), init=[amax]):  # type: ignore[call-overload]  # ty: ignore[no-matching-overload, not-iterable]  # noqa: E501
            v = fx.Vector(
                bo.buffer_load(
                    rsrc(src), (r * k + c * 8) // 2, vec_width=4, dtype=T.i32
                )
            ).bitcast(fx.BFloat16)
            m = fx.Float32(st[0])
            for i in range_constexpr(8):
                m = fx.max(m, abs(fx.Float32(v[i])))
            res = yield [m]
        # A loop with one carried value returns it bare (FlyDSL 0.3.4.1).
        fx.ptr_store(fx.Float32(res), red + tid)
        gpu.barrier()
        for off in (128, 64, 32, 16, 8, 4, 2, 1):
            if tid < off:
                fx.ptr_store(
                    fx.max(fx.ptr_load(red + tid), fx.ptr_load(red + tid + off)),
                    red + tid,
                )
            gpu.barrier()
        top = fx.max(fx.ptr_load(red), fx.Float32(1e-30))
        inv = fx.Float32(FP8_MAX) / top
        if tid == 0:
            bo.buffer_store(top * fx.Float32(1.0 / FP8_MAX), rsrc(scales), r)
        for c in range(tid, chunks, nt):
            v = fx.Vector(
                bo.buffer_load(
                    rsrc(src), (r * k + c * 8) // 2, vec_width=4, dtype=T.i32
                )
            ).bitcast(fx.BFloat16)
            q = [
                fx.max(
                    fx.min(fx.Float32(v[i]) * inv, fx.Float32(FP8_MAX)),
                    fx.Float32(-FP8_MAX),
                )
                for i in range_constexpr(8)
            ]
            at = (r * k_out + c * 8) // 4
            bo.buffer_store(fp8_pack4(q[0], q[2], q[4], q[6]), rsrc(dst), at)
            bo.buffer_store(fp8_pack4(q[1], q[3], q[5], q[7]), rsrc(dst), at + 1)

    @flyc.jit
    def launch(
        src: Int64, dst: Int64, scales: Int64, rows: Int32, stream: fx.Stream = _STREAM
    ):
        kernel(src, dst, scales).launch(grid=(rows,), block=(nt,), stream=stream)

    return launch


# ----------------------------------------------------------------- tile sort
def max_tiles(max_rows: int) -> int:
    return max_rows * TOPK // TM + EXPERTS


@functools.cache
def build_tile_sort(max_rows: int):
    """topk_ids int32 [S, 6] -> table int32 [T, 4 + 128] and count [1] = T:
    an expert's picks in tiles of up to 128, -1 past the last, every tile's
    slots 0 .. count - 1 filled (the stages' padding skip needs that). Three
    launches: count picks an expert (global atomics), tiles (each CTA scans
    the 384 counts, writes its share of the table and CTA 0 the tile bases),
    scatter (an atomic slot an expert). Picks with expert < 0 (CUDA graph
    padding) are left out. The order within an expert's tiles is the order of
    the atomics; each pick's result does not depend on it. `ctr` int32
    [2 E] (counts, cursors) must be zero at the call: the caller zeroes it."""
    maxt = max_tiles(max_rows)
    assert EXPERTS <= THREADS
    # The tiles kernel's LDS holds maxt tiles. FlyDSL keys its compile cache
    # on the launcher's source and the scalar values the kernels capture, not
    # on the kernel name or a captured struct. So k_tiles uses maxt as a
    # scalar (the bound of its LDS writes): otherwise a second build for more
    # rows reuses the first build's smaller LDS and drops tiles (measured:
    # 3000 skewed rows after a 1024-row build, 33 bad tiles).

    def gptr(base, i):
        return fx.inttoptr(
            fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4),
            fx.Int64(base) + fx.Int64(i) * 4,
        )

    @flyc.kernel(
        name=kernel_symbol("dsv41_ls_pws_count", e=EXPERTS, t=maxt),
        known_block_size=[THREADS, 1, 1],
    )
    def k_count(ids: Int64, picks: Int32, ctr: Int64):
        i = fx.block_idx.x * THREADS + fx.thread_idx.x
        if i < picks:
            e = _ld_i32(ids, i)
            if (e >= 0) & (e < EXPERTS):
                fx.llvm.atomic_add(gptr(ctr, e), fx.Int32(1), syncscope="agent")

    @fx.struct
    class _Scan:
        scan: fx.Array[fx.Int32, 2 * THREADS, 16]
        te: fx.Array[fx.Int32, maxt, 16]
        tc: fx.Array[fx.Int32, maxt, 16]

    @flyc.kernel(
        name=kernel_symbol("dsv41_ls_pws_tiles", e=EXPERTS, t=maxt),
        known_block_size=[THREADS, 1, 1],
    )
    def k_tiles(ctr: Int64, tbase: Int64, table: Int64, count: Int64):
        lds = fx.SharedAllocator().allocate(_Scan).peek()
        scan, te, tc = lds.scan.ptr, lds.te.ptr, lds.tc.ptr
        tid = fx.thread_idx.x
        n = (tid < EXPERTS).select(
            _ld_i32(ctr, fx.min(tid, fx.Int32(EXPERTS - 1))), fx.Int32(0)
        )
        ng = (n + TM - 1) // TM
        fx.ptr_store(ng, scan + tid)
        gpu.barrier()
        src = 0
        off = 1
        while off < THREADS:
            v = fx.ptr_load(scan + src * THREADS + tid)
            if tid >= off:
                v = v + fx.ptr_load(scan + src * THREADS + tid - off)
            fx.ptr_store(v, scan + (1 - src) * THREADS + tid)
            gpu.barrier()
            src = 1 - src
            off = off * 2
        incl = fx.ptr_load(scan + src * THREADS + tid)
        total = fx.ptr_load(scan + src * THREADS + THREADS - 1)
        first = incl - ng
        if fx.block_idx.x == 0:
            if tid < EXPERTS:
                bo.buffer_store(first, rsrc(tbase), tid)
            if tid == 0:
                bo.buffer_store(total, rsrc(count), 0)
        for gi in range(0, ng, 1):
            if first + gi < maxt:
                fx.ptr_store(tid, te + first + gi)
                fx.ptr_store(fx.min(n - gi * TM, fx.Int32(TM)), tc + first + gi)
        gpu.barrier()
        for idx in range(fx.block_idx.x * THREADS + tid, total * TW, GRID * THREADS):
            t = idx // TW
            w = idx % TW
            # w is a traced Int32, so the compares are device values with select(),
            # not Python bools as mypy reads them.
            v = (w == 0).select(  # type: ignore[attr-defined]  # ty: ignore[missing-attribute]
                fx.ptr_load(te + t),
                (w == 2).select(fx.ptr_load(tc + t), fx.Int32(-1)),  # type: ignore[attr-defined]  # ty: ignore[missing-attribute]
            )
            v = ((w == 1) | (w == 3)).select(fx.Int32(0), v)  # type: ignore[attr-defined]  # ty: ignore[missing-attribute]
            bo.buffer_store(v, rsrc(table), idx)

    @flyc.kernel(
        name=kernel_symbol("dsv41_ls_pws_scatter", e=EXPERTS, t=maxt),
        known_block_size=[THREADS, 1, 1],
    )
    def k_scatter(ids: Int64, picks: Int32, ctr: Int64, tbase: Int64, table: Int64):
        i = fx.block_idx.x * THREADS + fx.thread_idx.x
        if i < picks:
            e = _ld_i32(ids, i)
            if (e >= 0) & (e < EXPERTS):
                slot = fx.Int32(
                    fx.llvm.atomic_add(
                        gptr(ctr, EXPERTS + e), fx.Int32(1), syncscope="agent"
                    )
                )
                t = _ld_i32(tbase, e) + slot // TM
                bo.buffer_store(i, rsrc(table), t * TW + 4 + slot % TM)

    @flyc.jit
    def launch(
        ids: Int64,
        picks: Int32,
        ctr: Int64,
        tbase: Int64,
        table: Int64,
        count: Int64,
        stream: fx.Stream = _STREAM,
    ):
        grid = (picks + THREADS - 1) // THREADS
        k_count(ids, picks, ctr).launch(grid=(grid,), block=(THREADS,), stream=stream)
        k_tiles(ctr, tbase, table, count).launch(
            grid=(GRID,), block=(THREADS,), stream=stream
        )
        k_scatter(ids, picks, ctr, tbase, table).launch(
            grid=(grid,), block=(THREADS,), stream=stream
        )

    return launch


# ----------------------------------------------------------------- host side
def row_codes(c13: torch.Tensor, c2: torch.Tensor):
    """(min, max) code a row of the mono copies' w13 codes (`codes_tile_rounds`
    order: tile, round of 8 blocks, row, block) and w2 codes (row-major)."""
    kc = c13.shape[-1]
    v = c13.reshape(-1, kc // 8, 16, 8).permute(0, 2, 1, 3).reshape(-1, kc)
    w = c2.reshape(-1, c2.shape[-1])
    return (v.amin(-1).int(), v.amax(-1).int()), (w.amin(-1).int(), w.amax(-1).int())


class _Scratch:
    """One set a rank for the largest step, shared by the 40 layers as in
    `largestep.moe`: a call's result is consumed before the next layer's."""

    def __init__(self, tp: int, max_rows: int, device: torch.device):
        inter = MOE_INTER // tp
        np_ = -(-inter // 128) * 128
        m, p = max_rows, max_rows * TOPK

        def z(*shape, dtype):
            return torch.zeros(*shape, dtype=dtype, device=device)

        self.ctr = z(2 * EXPERTS, dtype=torch.int32)
        self.tbase = z(EXPERTS, dtype=torch.int32)
        self.table = z(max_tiles(max_rows), TW, dtype=torch.int32)
        self.count = z(1, dtype=torch.int32)
        self.xb = z(m, H, dtype=torch.uint8)
        self.xs = z(m, dtype=torch.float32)
        self.h = z(p, inter, dtype=torch.bfloat16)
        self.hq = z(p, np_, dtype=torch.uint8)  # columns past inter stay zero
        self.hs = z(p, dtype=torch.float32)
        self.y = z(p, H, dtype=torch.bfloat16)
        self.routed = z(m, H, dtype=torch.bfloat16)


@functools.cache
def _scratch(tp: int, max_rows: int, device: torch.device) -> _Scratch:
    return _Scratch(tp, max_rows, device)


class PrefillWsMoE:
    def __init__(self, experts, tp: int, max_rows: int, device: torch.device):
        self.tp, self.max_rows = tp, max_rows
        self.inter = MOE_INTER // tp
        np_ = -(-self.inter // 128) * 128
        self.w13, self.c13, self.w2, self.c2 = experts.mono942
        (m13, x13), (m2, x2) = row_codes(self.c13, self.c2)
        spread = max(int((x13 - m13).max()), int((x2 - m2).max()))
        if spread > MAX_SPREAD:
            raise ValueError(
                f"a routed expert row's code spread is {spread} > {MAX_SPREAD}"
            )
        self.rmin13, self.rmin2 = m13.contiguous(), m2.contiguous()
        self.sort = build_tile_sort(max_rows)
        self.qx = build_quant_rows(H, H)
        self.qh = build_quant_rows(self.inter, np_)
        self.s1 = build_stage1(self.inter)
        self.s2 = build_stage2(self.inter)
        self.combine = build_combine()
        self.scratch = _scratch(tp, max_rows, torch.device(device))

    def __call__(self, x, topk_ids, topk_weights):
        s = x.shape[0]
        if not 1 <= s <= self.max_rows:
            raise ValueError(f"prefill MoE takes 1 to {self.max_rows} rows, got {s}")
        p = s * TOPK
        st = torch.cuda.current_stream()
        ids = topk_ids.to(torch.int32).contiguous()
        wts = topk_weights.float().reshape(-1).contiguous()
        x = x.contiguous()
        b = self.scratch
        b.ctr.zero_()
        tab, cnt = b.table.data_ptr(), b.count.data_ptr()
        # Reuse each launcher's compiled callable via _run_compiled so eager
        # prefill steps do not recompile on every call.
        _run_compiled(
            self.sort,
            ids.data_ptr(),
            p,
            b.ctr.data_ptr(),
            b.tbase.data_ptr(),
            tab,
            cnt,
            st,
        )
        _run_compiled(self.qx, x.data_ptr(), b.xb.data_ptr(), b.xs.data_ptr(), s, st)
        _run_compiled(
            self.s1,
            self.w13.data_ptr(),
            self.c13.data_ptr(),
            self.rmin13.data_ptr(),
            b.xb.data_ptr(),
            b.xs.data_ptr(),
            tab,
            cnt,
            b.h.data_ptr(),
            st,
        )
        _run_compiled(self.qh, b.h.data_ptr(), b.hq.data_ptr(), b.hs.data_ptr(), p, st)
        _run_compiled(
            self.s2,
            self.w2.data_ptr(),
            self.c2.data_ptr(),
            self.rmin2.data_ptr(),
            b.hq.data_ptr(),
            b.hs.data_ptr(),
            wts.data_ptr(),
            tab,
            cnt,
            b.y.data_ptr(),
            st,
        )
        # Padding picks (expert -1) are never written in y, so the combine
        # sums stale finite rows for them; the model discards padding rows.
        _run_compiled(self.combine, b.y.data_ptr(), b.routed.data_ptr(), s, st)
        return b.routed[:s]


class PrefillWsHook:
    """`DeepseekV4MoE.prefill_ws`: steps of MIN_ROWS to max_rows rows that the
    large-step hook does not take. Router, shared expert and all-reduce as
    `largestep.moe.LargeStepHook`."""

    def __init__(self, layer, moe_layer, tp: int, max_rows: int, device):
        # The layer keeps no reference to this hook's owner: `takes` decides from
        # the step's shape alone, unlike the large-step hook, which also reads
        # the layer's attention metadata.
        self.max_rows = max_rows
        self.block = PrefillWsMoE(
            moe_layer.experts.routed_experts, tp, max_rows, device
        )

    def takes(self, x: torch.Tensor) -> bool:
        return (
            x.dtype == torch.bfloat16
            and x.dim() == 2
            and MIN_ROWS <= x.shape[0] <= self.max_rows
        )

    def forward(self, moe_layer, x: torch.Tensor, input_ids) -> torch.Tensor:
        from vllm.distributed import tensor_model_parallel_all_reduce

        logits, _ = moe_layer.gate(x)
        topk_w, topk_ids = moe_layer.experts.router.select_experts(
            x, logits, input_ids=input_ids
        )
        out = self.block(x, topk_ids, topk_w) + moe_layer.shared_experts(x)
        return tensor_model_parallel_all_reduce(out)


def plain_w13_codes(w13: torch.Tensor, codes: torch.Tensor) -> bool:
    """Whether a routed expert's gfx942 w13 copy is the plain encoding.

    A plain copy's codes are HIDDEN // 32 bytes a row: w13's row is HIDDEN // 2
    bytes, so the width is `w13.shape[-1] // 16`. One vllm#74922 head stored the
    fold-encoded copy with FOLD_TAIL columns added to the codes (this check
    rejects it); the merged form keeps the codes' width and appends the fold
    bases as a fifth element of `mono942`, which `build_hook` checks (len > 4).
    This kernel reads the plain copy only."""
    return codes.shape[-1] == w13.shape[-1] // 16


def plain_w13_mono_copy(mono) -> bool:
    """Whether a layer's gfx942 routed-expert copy (`mono942`) is the plain one.

    vllm#74922's TP8 fast build stores a folded w13 copy either by widening the
    codes (older head: extra FOLD_TAIL columns) or, in the merged form, by
    keeping the codes' width and appending the fold bases as a fifth element of
    `mono942` (`weights942.fold_copy`). This kernel reads the plain copy only."""
    return mono is not None and len(mono) <= 4 and plain_w13_codes(mono[0], mono[1])


def build_hook(layer, tp: int, device):
    """The hook for a layer that already passed `gate.build`'s checks, when
    VLLM_DSV41_GFX942_PREFILL_WS=1. max rows: the scheduler's token budget."""
    if not enabled():
        return None
    experts = getattr(getattr(layer.ffn, "experts", None), "routed_experts", None)
    mono = getattr(experts, "mono942", None)
    if not plain_w13_mono_copy(mono):
        logger.warning_once(
            "VLLM_DSV41_GFX942_PREFILL_WS: a layer's w13 mono copy is fold-encoded "
            "(vllm#74922 fast build); the prefill MoE stays off"
        )
        return None
    from vllm.config import get_current_vllm_config_or_none

    cfg = get_current_vllm_config_or_none()
    max_rows = cfg.scheduler_config.max_num_batched_tokens if cfg is not None else 16384
    max_rows = min(int(max_rows), envs.VLLM_DSV41_GFX942_PREFILL_WS_MAX_ROWS)
    if max_rows < MIN_ROWS:
        return None
    return PrefillWsHook(layer, layer.ffn, tp, max_rows, device)
