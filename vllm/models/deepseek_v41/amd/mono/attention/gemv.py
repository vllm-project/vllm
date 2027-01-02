# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP8 GEMV of the mega kernel: 16 rows of a row-major e4m3 weight [N, K]
(vLLM's loaded layout, E8M0 scales in 32x32 blocks [N / 32, K / 32]) against
every token of a tile, its MXFP8 rows in LDS, on the gfx950 scaled MFMA.

A task may cover a window of K (`kbeg` .. `kbeg + nsteps` 128-steps): a
split-K part, its activations in LDS holding just that window. The weight
operands are loaded first (all in flight, before the task waits on its
activations); wave w takes the window's steps w, w + 8, ... (or, `split`, a
contiguous range of waves 0 .. split - 1), its 16 x 16 partial in `red`,
summed in wave order by `row_sum`. Adapted from ATOM's
`attn_pre.gemv_fp8_*`, which reads aiter's (16, 16)-preshuffled layout.
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import T

from ..common.arch import GFX942
from ..common.gfx942 import mfma_fp8_scaled, pair_i64, pin_acc
from .device import THREADS, WAVES, fresh, mfma_scaled, rsrc, tile_map, traced

# a token's LDS row of MXFP8 words / E8M0 codes, padded by 16 B so 16 rows read
# by one MFMA operand do not share a bank group
LDS_PAD = 4
RED = WAVES * 64 * 4  # one task's accumulators in ``red`` (f32)


def lds_row(words):
    return words + LDS_PAD


def lds_at(u, row):
    """Element u of a span of rows `row` wide, at the `lds_row` stride."""
    return u + u // row * LDS_PAD


def _steps(c, nsteps, split, tiled):
    """This wave's steps of the window: [(local step, live)]."""
    wave = c["wave"]
    if const_expr(split is None):
        per = (nsteps + WAVES - 1) // WAVES
        ragged = nsteps % WAVES != 0
        return [
            (wave + WAVES * i, (wave + WAVES * i < nsteps) if ragged else None)
            for i in range(per)
        ]
    assert split <= WAVES and nsteps % split == 0
    per = nsteps // split
    part = wave % split if tiled else fx.min(wave, split - 1)
    return [(part * per + i, None) for i in range(per)]


def _step_load(c, r_w, r_ws, k, row0, st, pred=None, vscale=False, cm=None):
    """Global step `st`'s weight operand of rows row0 .. +16: two 16 B chunks a
    lane (K bytes 16 j .. and 64 + 16 j .. of the step, row row0 + lane % 16)
    and the E8M0 byte of its K block. `pred` false: masked (out of range: no
    memory traffic, zeros)."""
    lane = c["lane"]
    j = lane // 16
    row = row0 + lane % 16
    if const_expr(GFX942):
        return _step_load_942(r_w, r_ws, k, row0, lane, st, vscale, cm)
    cm_kw = {} if cm is None else {"cache_modifier": cm}
    base = row * k + 128 * st + 16 * j
    lo = fx.Vector(bo.buffer_load(r_w, base // 4, vec_width=4, dtype=T.i32, **cm_kw))
    hi = fx.Vector(
        bo.buffer_load(r_w, (base + 64) // 4, vec_width=4, dtype=T.i32, **cm_kw)
    )
    kg = k // 32
    wsi = (row0 // 32) * kg + st * 4 + j
    word = fx.Int32(bo.buffer_load(r_ws, wsi // 4, vec_width=1, dtype=T.i32, **cm_kw))
    return lo, hi, (word >> (wsi % 4 * 8)) & 0xFF


def _step_load_942(r_w, r_ws, k, row0, lane, st, vscale=False, cm=None):
    """gfx942: step `st` of rows row0 .. + 16 of the runner's tile-major FP8
    copy of the weight (`weights942.dense_copy`). Lane 16 j + r takes row
    r's four 8-byte chunks of lane group j (K 32 b + 8 j .. + 8 for blocks
    b = 0 .. 3) with two 16-byte loads, blocks 0 and 1, then blocks 2 and 3.
    Each load of the wave reads 1 KB that is contiguous. The scale codes are
    the FNUZ codes (e8m0 + 1) in 32 x 32 blocks. The step's four codes are
    one dword, as K / 32 is a multiple of 4. `vscale`: that dword loaded
    into a VGPR (an opaque per-lane offset) -- a wave-uniform load result is
    moved to an SGPR by a v_readfirstlane, which waits for the load (and
    every load before it) right at its issue."""
    # A step of the 16 rows is 2 KB, the first halves of the lanes and then
    # the second halves.
    cm_kw = {} if cm is None else {"cache_modifier": cm}
    base = (row0 * k + 2048 * st) // 4 + 4 * lane
    lo = fx.Vector(bo.buffer_load(r_w, base, vec_width=4, dtype=T.i32, **cm_kw))
    hi = fx.Vector(bo.buffer_load(r_w, base + 256, vec_width=4, dtype=T.i32, **cm_kw))
    wsi = (row0 // 32) * (k // 32) + st * 4
    at = fresh(wsi // 4) if const_expr(vscale) else wsi // 4
    word = fx.Int32(bo.buffer_load(r_ws, at, vec_width=1, dtype=T.i32, **cm_kw))
    return lo, hi, word


def gemv_loads(
    c,
    w,
    ws,
    k,
    row0,
    split=None,
    tiled=False,
    kbeg=0,
    nsteps=None,
    pred=None,
    vscale=False,
    cm=None,
):
    """The weight operands of rows row0 .. +16 (`tiled`: row0 + 16 (wave //
    split)) over steps kbeg .. kbeg + nsteps for this wave, all in flight
    (`pred` false: masked off, no memory traffic; `vscale`: gfx942, the scale
    words in VGPRs, `_step_load_942`)."""
    nsteps = k // 128 if nsteps is None else nsteps
    if const_expr(pred is None):
        r_w, r_ws = rsrc(w), rsrc(ws)
    else:
        # a masked-off CTA reads through a zero-size buffer: zeros, no traffic
        nb = pred.select(fx.Int64(0xFFFFFFFF), fx.Int64(0))
        r_w, r_ws = rsrc(w, nb), rsrc(ws, nb)
    if const_expr(tiled):
        row0 = row0 + 16 * (c["wave"] // split)
    return [
        _step_load(
            c,
            r_w,
            r_ws,
            k,
            row0,
            kbeg + (st if live is None else fx.min(st, nsteps - 1)),
            pred,
            vscale,
            cm,
        )
        for st, live in _steps(c, nsteps, split, tiled)
    ]


def _step_mfma(c, nsteps, xl, xsl, st, ops, acc, live, rows, xs=None):
    lane = c["lane"]
    lo, hi, sa = ops
    x_row, s_row = lds_row(nsteps * 32), lds_row(nsteps * 4)
    j = lane // 16
    col = fx.min(lane % 16, rows - 1)
    if const_expr(live is not None):
        st = fx.min(st, nsteps - 1)
    if const_expr(GFX942):
        return _step_mfma_942(xl, xsl, x_row, s_row, st, col, j, ops, acc, live, xs)
    av = fx.Vector.from_elements(
        [lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32
    )
    xlo = fx.Vector(
        fx.ptr_load(
            xl + (col * x_row + st * 32 + j * 4),
            result_type=fx.Vector.make_type(4, fx.Int32),
        )
    )
    xhi = fx.Vector(
        fx.ptr_load(
            xl + (col * x_row + st * 32 + 16 + j * 4),
            result_type=fx.Vector.make_type(4, fx.Int32),
        )
    )
    xv = fx.Vector.from_elements(
        [xlo[d] for d in range(4)] + [xhi[d] for d in range(4)], fx.Int32
    )
    sb = fx.ptr_load(xsl + (col * s_row + st * 4 + j))
    if const_expr(live is not None):
        # a step past the end adds zero at unit scale
        av = fx.Vector.from_elements(
            [live.select(av[d], fx.Int32(0)) for d in range(8)], fx.Int32
        )
        sa = live.select(sa, fx.Int32(127))
        sb = live.select(sb, fx.Int32(127))
    return mfma_scaled(av, xv, acc, sa, sb)


def _step_x_942(xl, xsl, x_row, s_row, st, col, j):
    """gfx942: step `st`'s activation operands from LDS: the lane's 8 bytes
    of each 32-wide block (K 32 b + 8 j ..) of its token and the step's four
    codes."""
    xw = [
        fx.Vector(
            fx.ptr_load(
                xl + (col * x_row + st * 32 + 8 * b + 2 * j),
                result_type=fx.Vector.make_type(2, fx.Int32),
            )
        )
        for b in range(4)
    ]
    sx = fx.Vector(
        fx.ptr_load(
            xsl + (col * s_row + st * 4),
            result_type=fx.Vector.make_type(4, fx.Int32),
        )
    )
    return xw, sx


def _step_mfma_942(xl, xsl, x_row, s_row, st, col, j, ops, acc, live, xs=None):
    """gfx942: one K step as four FP8 MFMAs, one a 32-wide scale block, each
    added to `acc` times its block's scale factor. Block b takes the lane's
    weight chunk b (`_step_load_942`) and the activation bytes K 32 b + 8 j
    .. + 8 of its token, read from the natural LDS row (`xs`: already read,
    `_step_x_942`). A step past the end (`live` false) gets the code sum 127,
    whose factor is 0."""
    lo, hi, sw = ops
    xw, sx = _step_x_942(xl, xsl, x_row, s_row, st, col, j) if xs is None else xs
    for b in range_constexpr(4):
        w = lo if b < 2 else hi
        a = pair_i64(w[2 * (b % 2)], w[2 * (b % 2) + 1])
        code = ((sw >> (8 * b)) & 0xFF) + sx[b]
        if const_expr(live is not None):
            code = live.select(code, fx.Int32(127))
        acc = mfma_fp8_scaled(acc, a, pair_i64(xw[b][0], xw[b][1]), code)
    return pin_acc(acc)


def gemv_mfmas(
    c,
    k,
    xl,
    xsl,
    red,
    ops,
    split=None,
    tiled=False,
    rows=16,
    nsteps=None,
    prefetch=False,
):
    """`gemv_loads`' operands against `rows` tokens' MXFP8 rows of the
    window in LDS (`xl` words, `xsl` codes, rows `lds_row` of the window)
    -> `red[wave][lane]` (a 16 x 16 C: row 4 (lane // 16) + i, token lane % 16).
    `prefetch` (gfx942): a step's LDS operands read before the previous
    step's MFMAs, so their latency hides behind them (12 more VGPRs)."""
    lane, wave = c["lane"], c["wave"]
    nsteps = k // 128 if nsteps is None else nsteps
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    steps = _steps(c, nsteps, split, tiled)
    if const_expr(prefetch and GFX942):
        x_row, s_row = lds_row(nsteps * 32), lds_row(nsteps * 4)
        j = lane // 16
        col = fx.min(lane % 16, rows - 1)

        def x_of(i):
            st, live = steps[i]
            if const_expr(live is not None):
                st = fx.min(st, nsteps - 1)
            return _step_x_942(xl, xsl, x_row, s_row, st, col, j)

        nxt = x_of(0)
        for i in range_constexpr(len(steps)):
            cur = nxt
            if const_expr(i + 1 < len(steps)):
                nxt = x_of(i + 1)
            st, live = steps[i]
            acc = _step_mfma(c, nsteps, xl, xsl, st, ops[i], acc, live, rows, xs=cur)
    else:
        for i, (st, live) in enumerate(steps):
            acc = _step_mfma(c, nsteps, xl, xsl, st, ops[i], acc, live, rows)
    if const_expr(split is not None and not tiled):
        acc = fx.Vector.from_elements(
            [(wave < split).select(acc[e], fx.Float32(0.0)) for e in range(4)],
            fx.Float32,
        )
    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)


def row_sum(red, r, t, waves=None):
    """Row r, token t of the waves' accumulators, summed in wave order."""
    tot = fx.Float32(0.0)
    for w in waves if waves is not None else range(WAVES):
        tot = tot + fx.ptr_load(red + ((w * 64 + 16 * (r // 4) + t) * 4 + r % 4))
    return tot


def span_items(width, n):
    """A [n, width] span of 16 B items: rows a round of THREADS threads, rounds."""
    wq = width // 4
    rpr = THREADS // wq
    assert rpr >= 1, width
    return wq, rpr, (n + rpr - 1) // rpr


def rows_loads(
    c,
    words_base,
    codes_base,
    stride_w,
    off_w,
    words,
    stride_g,
    off_g,
    groups,
    t0,
    n,
    pred=None,
):
    """Tokens t0 .. t0 + n's published MXFP8 row slices -- `words` i32 from
    `off_w` and `groups` codes (an i32 each) from `off_g`, rows
    `stride_w` / `stride_g` i32 apart -- loaded (issued, not waited on),
    16 B a lane-item: a thread one column, rows a round apart. Plain loads:
    their flags are seen, and nothing in the launch read these lines before.
    `pred` false: masked off (zeros, no memory traffic)."""
    tid = c["tid"]
    nb = None if pred is None else pred.select(fx.Int64(0xFFFFFFFF), fx.Int64(0))
    out = []
    for base, stride, off, width in (
        (words_base, stride_w, off_w, words),
        (codes_base, stride_g, off_g, groups),
    ):
        wq, rpr, rounds = span_items(width, n)
        row0, col = tile_map(tid, wq)
        a0 = col * 4 + off + t0 * stride
        r = rsrc(base, nb)
        regs = []
        for i in range(rounds):
            row = row0 + rpr * i
            if (i + 1) * rpr > n or rpr * wq < THREADS:
                row = fx.min(row, n - 1)
            regs.append(
                fx.Vector(
                    bo.buffer_load(r, row * stride + a0, vec_width=4, dtype=T.i32)
                )
            )
        out.append(regs)
    return out


@traced
def _store_span(c, regs, width, dst, n):
    tid = c["tid"]
    wq, rpr, _ = span_items(width, n)
    row0, col = tile_map(tid, wq)
    lrow = lds_row(width)
    base = dst + (row0 * lrow + col * 4)
    for i in range_constexpr(len(regs)):
        if const_expr((i + 1) * rpr <= n and rpr * wq == THREADS):
            fx.ptr_store(regs[i], base + i * rpr * lrow)
        else:
            if (row0 + rpr * i < n) & (tid < rpr * wq):
                fx.ptr_store(regs[i], base + i * rpr * lrow)


def rows_store(c, regs, words, groups, xl, xsl, n, codes_first=False):
    """`rows_loads`' registers into LDS rows 0 .. n (`lds_row` strides).
    `codes_first`: the codes' span stored first. A span stored under a branch
    has its load sunk into that branch, so stored after the words it would
    issue only once the words landed (two round trips, not one)."""
    if const_expr(codes_first):
        _store_span(c, regs[1], groups, xsl, n)
    _store_span(c, regs[0], words, xl, n)
    if const_expr(not codes_first):
        _store_span(c, regs[1], groups, xsl, n)
    gpu.barrier()
