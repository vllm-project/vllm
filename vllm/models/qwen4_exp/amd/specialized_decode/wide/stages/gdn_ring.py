# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gated delta net (`gdn`) as `one` runs it: TP1, on 256 CTAs, with bf16
projections.

- `proj` cuts the input projection into 192 rows by a quarter of K, one unit on
  every CTA, and stores the partials; the `[b | a]` chunks ride on the units of
  the first groups.
- `recur` sums the partials of a unit (a row's key head) as it stages it, and
  runs the causal conv there. The state streams through two heads' registers: a
  head's loads are issued two heads ahead, into the registers whose values have
  just been decayed into others.
- `out` leaves the output projection's partials for `direct.combine`.
"""

import math

import flydsl.expr as fx
from flydsl.expr import range_constexpr

from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.grid import TraceInvariant
from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.ops import (
    CM_DEV,
    CM_NT,
    bf16_round,
    bf_hi,
    bf_lo,
    exp,
    ld,
    lds_ld,
    lds_st,
    pack_bf16,
    rsqrt,
    sched_barrier,
    sigmoid,
    silu,
    softplus,
    st,
    traced,
    uniform,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import (
    BLOCKS,
    GDN_DK,
    GDN_DV,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import gdn, tiled

PROJ_SPLITS, PROJ_TILES = 4, 3  # K slices, and 64-row weight tiles a unit
PROJ_AHEAD = 2  # chunks of a unit's weights issued before the unit


def i32(v):
    return fx.Int32(v)


# --------------------------------------------------------------------------
# input projection
# --------------------------------------------------------------------------


def proj_plan(sh):
    return tiled.SplitK(sh.QKVZ, sh.HIDDEN, PROJ_SPLITS, mtiles=PROJ_TILES)


class _Weights(TraceInvariant):
    """The projection's rows, and as a row `(row, chunk)` the `[b | a]` rows of
    one chunk (zeros in the others)."""

    def __init__(self, w):
        self.main = tiled.Bf16Weights(w.qkvz, w.QKVZ, w.HIDDEN)
        self.ba = gdn.ba_weights(w)
        self.koff = self.main.koff

    def issue(self, row, chunk, g, mask=None):
        if isinstance(row, tuple):
            return self.ba.issue(row[0], chunk, g, chunk == row[1])
        return self.main.issue(row, chunk, g, mask)

    @staticmethod
    def operands(loaded):
        return tiled.Bf16Weights.operands(loaded)


def _unit(g, plan):
    """(row group, first chunk, slice, the lane's row in each weight tile) of the
    CTA's unit."""
    group, split = g.bid % i32(plan.groups), g.bid // i32(plan.groups)
    first = split * i32(plan.per)
    mine = g.wave * i32(16) + g.lane % i32(16)
    rows = [
        group * i32(plan.unit_rows) + i32(64 * mt) + mine for mt in range(PROJ_TILES)
    ]
    chunk = (group < i32(plan.per)).select(first + group, i32(-1))
    return group, first, split, [*rows, (mine, chunk)]


def proj_loads(g, w):
    """The weights of the CTA's first `PROJ_AHEAD` chunks, in flight."""
    plan, weights = proj_plan(w), _Weights(w)
    assert plan.units == BLOCKS, plan.units
    _, first, _, rows = _unit(g, plan)
    return [
        [weights.issue(r, first + i32(c), g.lane // i32(16)) for r in rows]
        for c in range(PROJ_AHEAD)
    ]


@traced
def proj(g, gemm, w, b, rows: int, pending):
    """The CTA's unit of the projection to `b.part` and its `[b | a]` chunk to
    `b.ba`. `pending`: its `proj_loads`."""
    plan, bplan = proj_plan(b), gdn.ba_plan(b)
    group, first, split, tiles = _unit(g, plan)
    four = tiled.Gemm(gemm.page, rows, g.tid, mtiles=PROJ_TILES + 1, stream=True)
    source = tiled.Source(b.x, g.sh.HIDDEN)
    acc = four.run(source, _Weights(w), tiles, first, plan.per, pending)
    quad = g.wave * 16 + g.lane // 16 * 4
    for t in range_constexpr(four.tiles):
        token = i32(t * 16) + g.lane % 16
        if token < rows:
            for mt in range_constexpr(PROJ_TILES):
                row = group * plan.unit_rows + 64 * mt + quad
                at = (split * rows + token) * plan.padded + row
                st(b.part, at, acc[mt][t], CM_DEV)
            if group < plan.per:
                at = ((first + group) * rows + token) * bplan.padded + quad
                st(b.ba, at, acc[PROJ_TILES][t], CM_DEV)


# --------------------------------------------------------------------------
# staging a unit: a row's key head and its value heads
# --------------------------------------------------------------------------


def slot_words(sh) -> int:
    """Units a CTA takes at the widest step."""
    return -(-sh.MAX_TOKENS * sh.NK // BLOCKS)


@traced
def load_slots(g, b, slots, rows: int):
    """The state slots of the CTA's units to the LDS words `slots`."""
    if g.wave == 0:
        j = fx.min(g.lane, i32(slot_words(g.sh) - 1))
        row = fx.min(g.bid // i32(b.NK) + j * i32(BLOCKS // b.NK), i32(rows - 1))
        lds_st(slots + j, ld(b.st_idx, row, fx.Int32))


def _slot(slots, n):
    """The state slot of the CTA's `n`-th unit."""
    return uniform(lds_ld(slots + i32(n)))


def _quad(sh, t, kh):
    """The first of the four projection columns thread `t` (< 192) stages of key
    head `kh`: q, k, its v, its z."""
    qk = kh * i32(GDN_DK)
    vz = kh * i32(sh.HEADS_PER_K * GDN_DV)
    return (t < 32).select(
        qk + t * i32(4),
        (t < 64).select(
            i32(sh.KEY_DIM) + qk + (t - i32(32)) * i32(4),
            vz
            + (t < 128).select(
                i32(2 * sh.KEY_DIM) + (t - i32(64)) * i32(4),
                i32(sh.CONV_DIM) + (t - i32(128)) * i32(4),
            ),
        ),
    )


def _stage_loads(g, w, b, rows: int, unit, slot, live=None):
    """Every load `_stage` needs of `unit`, flat: a quad's partials, conv taps and
    conv state, the last wave's gate partials, and on the first threads the
    gates' constants. With `live` false no request."""
    sh, t, plan, bplan = g.sh, g.tid, proj_plan(b), gdn.ba_plan(b)
    row, kh = unit // i32(b.NK), unit % i32(b.NK)
    column = _quad(sh, t, kh)

    def on(mask):
        return mask if live is None else mask & live

    quad, conv, gates, first = (
        on(t < 192),
        on(t < 128),
        on(t >= 192),
        on(t < 2 * sh.HEADS_PER_K),
    )
    out = [
        ld(
            b.part,
            (i32(s * rows) + row) * i32(plan.padded) + column,
            fx.Float32,
            4,
            cm=CM_DEV,
            nbytes=plan.partial_words(rows) * 4,
            mask=quad,
        )
        for s in range(PROJ_SPLITS)
    ]
    out += [
        ld(
            w.conv,
            column * i32(2) + i32(4 * h),
            fx.Int32,
            4,
            nbytes=b.CONV_DIM * 8,
            mask=conv,
        )
        for h in range(2)
    ]
    base = _conv_state(b, (slot > 0).select(slot, i32(0)))
    out += [
        ld(
            base,
            (i32(j * b.CONV_DIM) + column) // i32(2),
            fx.Int32,
            2,
            nbytes=3 * b.CONV_DIM * 2,
            mask=conv,
        )
        for j in range(3)
    ]
    gate, s = (t - i32(192)) // i32(bplan.splits), (t - i32(192)) % i32(bplan.splits)
    head = kh * i32(sh.HEADS_PER_K)
    r = (gate < sh.HEADS_PER_K).select(
        head + gate, i32(b.NV) + head + gate - i32(sh.HEADS_PER_K)
    )
    out.append(
        ld(
            b.ba,
            (s * i32(rows) + row) * i32(bplan.padded) + r,
            fx.Float32,
            cm=CM_DEV,
            nbytes=bplan.partial_words(rows) * 4,
            mask=gates,
        )
    )
    vh = head + t % i32(sh.HEADS_PER_K)
    out.append(ld(w.a_log, vh, fx.Float32, nbytes=b.NV * 4, mask=first))
    out.append(ld(w.dt_bias, vh // i32(2), fx.Int32, nbytes=b.NV * 2, mask=first))
    return out


def _conv_state(b, slot):
    return b.conv_state + fx.Int64(slot) * b.conv_stride * fx.Int64(2)


@traced
def _stage(g, b, lds, unit, slot, raw):
    """The unit's q, k (L2-normalized, q scaled), v, z and gates into LDS, from its
    `_stage_loads`: the values are summed over the slices and rounded, then q, k
    and v go through the causal conv, whose state moves on."""
    sh, t, bplan = g.sh, g.tid, gdn.ba_plan(b)
    kh = unit % b.NK
    if g.wave < 3:
        vals = [
            bf16_round(raw[0][e] + raw[1][e] + raw[2][e] + raw[3][e]) for e in range(4)
        ]
        if g.wave < 2:
            column, live, xs, out = _quad(sh, t, kh), slot > 0, vals, []
            for e in range_constexpr(4):
                taps = raw[4 + e // 2]
                w0, w1 = _halves(taps[2 * (e % 2)])
                w2, w3 = _halves(taps[2 * (e % 2) + 1])
                s0, s1, s2 = [
                    live.select(_halves(raw[6 + j][e // 2])[e % 2], fx.Float32(0.0))
                    for j in range(3)
                ]
                out.append(bf16_round(silu(w0 * s0 + w1 * s1 + w2 * s2 + w3 * xs[e])))
            if live:
                base = _conv_state(b, slot)
                new = [pack_bf16(xs[0], xs[1]), pack_bf16(xs[2], xs[3])]
                st(base, column // 2, fx.Vector(raw[7]))
                st(base, (i32(b.CONV_DIM) + column) // 2, fx.Vector(raw[8]))
                st(
                    base,
                    (i32(2 * b.CONV_DIM) + column) // 2,
                    fx.Vector.from_elements(new, fx.Int32),
                )
            vals = out
        if g.wave == 0:  # q, k
            ss = gdn._row_sum(
                vals[0] * vals[0]
                + vals[1] * vals[1]
                + vals[2] * vals[2]
                + vals[3] * vals[3]
            )
            scale = (t < 32).select(
                fx.Float32(1.0 / math.sqrt(GDN_DK)), fx.Float32(1.0)
            )
            r = rsqrt(ss + fx.Float32(gdn.L2_EPS)) * scale
            normed = fx.Vector.from_elements([v * r for v in vals], fx.Float32)
            lds_st(lds + gdn.Q_AT + t * 4, normed)
        else:
            at = (g.wave == 1).select(gdn.V_AT + (t - 64) * 4, gdn.Z_AT + (t - 128) * 4)
            lds_st(lds + at, fx.Vector.from_elements(vals, fx.Float32))
    else:
        lds_st(lds + gdn.P_AT + (t - 192), raw[-3])
    fx.barrier()
    if t < 2 * sh.HEADS_PER_K:
        tot = lds_ld(lds + gdn.P_AT + t * bplan.splits)
        for s in range_constexpr(1, bplan.splits):
            tot = tot + lds_ld(lds + gdn.P_AT + t * bplan.splits + s)
        tot = bf16_round(tot)
        dt = bf_lo(raw[-1] >> ((t % 2) * 16))  # two value heads a word
        decay = exp(-exp(raw[-2]) * softplus(tot + dt))
        lds_st(lds + gdn.G_AT + t, (t < sh.HEADS_PER_K).select(sigmoid(tot), decay))
    fx.barrier()


def _halves(word):
    return bf_lo(word), bf_hi(word)


# --------------------------------------------------------------------------
# recurrence
# --------------------------------------------------------------------------


def _norm_row(g):
    """The row of a head's output whose norm the lane stores (`gdn.head`)."""
    kq, half = g.lane % i32(32), g.lane // i32(32)
    return (kq // i32(2)) * i32(8) + g.wave * i32(2) + half


def norm_load(g, w):
    """The word of `_norm_row`'s norm weight, in flight."""
    return ld(w.norm, _norm_row(g) // i32(2), fx.Int32)


def _extent(live):
    """A head's descriptor extent: none with `live` false, so that every access is
    past it and makes no request."""
    return live.select(fx.Int64(gdn.HEAD_BYTES), fx.Int64(0))


def _head_loads(b, at, unit, slot, i: int, live):
    """The thread's 16 state quads of value head `i` of `unit`."""
    base = gdn.state_base(b, slot, unit % i32(b.NK)) + fx.Int64(i * gdn.HEAD_BYTES)
    return [ld(base, a, fx.Float32, 4, CM_NT, _extent(live)) for a in at]


def _decayed(sh, lds, quads, i: int):
    decay = lds_ld(lds + gdn.G_AT + sh.HEADS_PER_K + i)
    return [[q[e] * decay for e in range(4)] for q in quads]


def _head(g, b, norm, x, at, lds, unit, slot, i: int, eps: float):
    """`gdn.head` of value head `i` of a staged unit on its decayed state `x`."""
    kq, half = g.lane % i32(32), g.lane // i32(32)
    row, kh = unit // i32(b.NK), unit % i32(b.NK)
    q = lds_ld(lds + gdn.Q_AT + kq * i32(4), 4, fx.Float32)
    k = lds_ld(lds + gdn.K_AT + kq * i32(4), 4, fx.Float32)
    base = gdn.state_base(b, slot, kh) + fx.Int64(i * gdn.HEAD_BYTES)
    vh = kh * i32(g.sh.HEADS_PER_K) + i32(i)
    gdn.head(
        g, b, norm, x, base, at, q, k, lds, i, row, vh, half, kq, eps, live=slot > 0
    )


@traced
def recur(g, w, b, lds, slots, rows: int, eps: float, norm):
    """`gdn.recur` of a model with two value heads a key head. `norm`: the CTA's
    `norm_load`; `slots`: `load_slots`' words. A unit past the step's loads
    nothing."""
    sh = g.sh
    assert sh.HEADS_PER_K == 2, sh.HEADS_PER_K
    at, units = gdn._state_offsets(g), rows * b.NK
    s0, no = _slot(slots, 0), i32(1) < 0
    # below 16 rows the last CTAs have no unit
    mine = g.bid < units if units < BLOCKS else None
    yes = i32(1) > 0 if mine is None else mine
    norm = bf_lo(norm >> ((_norm_row(g) % 2) * 16))

    def as_stores():
        """Sixteen stores past a descriptor's end. A wait for a load counts the
        operations issued behind it, and the compiler takes the smaller count of
        the loop's two ways in: the loop issues a head's stores there, so
        without these it would wait for all but the last sixteen."""
        for a in at:
            zeros = fx.Vector.from_elements([fx.Float32(0.0)] * 4, fx.Float32)
            st(b.core, a, zeros, cm=CM_NT, nbytes=_extent(no))

    raw = _stage_loads(g, w, b, rows, g.bid, s0, mine)
    sched_barrier()  # loads return in order: a unit's inputs before its heads
    h0 = _head_loads(b, at, g.bid, s0, 0, yes)
    sched_barrier()
    as_stores()
    sched_barrier()
    h1 = _head_loads(b, at, g.bid, s0, 1, yes)
    sched_barrier()
    as_stores()
    for unit in range(g.bid, units, BLOCKS):
        nxt = i32(unit) + BLOCKS
        more = nxt < units
        nxt = more.select(nxt, i32(unit))
        s, sn = _slot(slots, unit // BLOCKS), _slot(slots, nxt // BLOCKS)
        _stage(g, b, lds, unit, s, raw)
        raw = _stage_loads(g, w, b, rows, nxt, sn, more)
        sched_barrier()
        x0 = _decayed(sh, lds, h0, 0)
        sched_barrier()
        h0 = _head_loads(b, at, nxt, sn, 0, more)
        sched_barrier()
        _head(g, b, norm, x0, at, lds, unit, s, 0, eps)
        x1 = _decayed(sh, lds, h1, 1)
        sched_barrier()
        h1 = _head_loads(b, at, nxt, sn, 1, more)
        sched_barrier()
        _head(g, b, norm, x1, at, lds, unit, s, 1, eps)
        fx.barrier()


# --------------------------------------------------------------------------
# output projection
# --------------------------------------------------------------------------


def out(g, gemm, weights, source, part, k: int, pending=None):
    """`source @ weights.T` (K = `k`) as `gdn.out_plan`'s partials in `part`.
    `pending`: the CTA's `tiled.unit_preload` of `weights`."""
    plan = gdn.out_plan(g.sh, k)
    epilogue = tiled.partial_epilogue(gemm, plan, part)
    tiled.gemm_units(
        g.bid, BLOCKS, gemm, source, weights, plan, epilogue, pending=pending
    )
