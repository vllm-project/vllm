# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The mixture of experts (`moe`) as `one` runs it: the same schedule and the
same arithmetic, with the experts' weights further ahead and less code.

- `route` picks the top experts in a loop.
- `unit` runs gate / up as a loop of four turns of four K steps with three steps'
  weights in flight (`_gate_up`), and down with the next block's in flight
  (`_down_blocks`). The loops copy no load in flight at their ends, where a copy
  would wait for all of them.
- `experts` reads an expert's tensors through the launch's table, which holds the
  shared expert's four addresses beside the routed experts'.
- `combine` adds the weighted partials to the state (`direct.add_block`).
"""

import flydsl.expr as fx
from flydsl.expr import range_constexpr

from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.grid import TraceInvariant
from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.ops import (
    CM_DEV,
    CM_NT,
    bf16_round,
    exp,
    ld,
    lds_ld,
    mfma_f4,
    sched_barrier,
    sigmoid,
    sld64,
    st,
    traced,
    uniform,
    wave_max,
    zeros,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import BLOCKS, WAVES
from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import direct, moe
from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import exchange as ex_
from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages.moe import (
    DOWN_BLOCK,
    NEG_INF,
    TILE,
    i32,
)

TURNS, STEPS = 4, 4  # gate / up's loop: turns, and K steps a turn


# --------------------------------------------------------------------------
# routing
# --------------------------------------------------------------------------


@traced
def route(g, part, route_buf, rows: int):
    """`moe.route` with its picks in a loop. Lane `j` keeps pick `j`, the lane
    behind them the shared expert."""
    sh = g.sh
    per = moe.route_per(sh)
    first = g.lane * per
    index = [first + i32(p) for p in range(per)]
    for row in range(g.mirror, rows, BLOCKS * WAVES):
        values, shared = moe.row_logits(g, part, rows, row, first)
        top, norm = fx.Float32(0.0), fx.Float32(0.0)
        my_id, my_ex = i32(sh.EXPERTS), fx.Float32(0.0)
        v0, v1, v2, v3 = values
        for j in range(i32(0), i32(sh.TOPK), i32(1)):
            now = (v0, v1, v2, v3)
            best_v, best_i = now[0], index[0]
            for p in range_constexpr(1, per):
                take = now[p] > best_v
                best_v = take.select(now[p], best_v)
                best_i = take.select(index[p], best_i)
            win_v = wave_max(best_v)
            cand = (best_v == win_v).select(best_i, i32(1 << 30))
            win_i = -wave_max(-cand)  # ties: the lowest expert
            # a row of NaNs has no largest logit: take any distinct experts, whose
            # numbers stay inside the schedule's tables
            win_i = (win_i < i32(sh.EXPERTS)).select(win_i, j)
            v0, v1, v2, v3 = [
                (index[p] == win_i).select(fx.Float32(NEG_INF), now[p])
                for p in range(per)
            ]
            top = (j == 0).select(win_v, top)  # ty: ignore[missing-attribute]
            ex = exp(win_v - top)
            norm = norm + ex
            my_id = (g.lane == j).select(win_i, my_id)
            my_ex = (g.lane == j).select(ex, my_ex)
        is_shared = g.lane == sh.TOPK
        weight = my_ex * (fx.Float32(1.0) / norm)
        weight = is_shared.select(sigmoid(bf16_round(shared)), weight)
        if g.lane <= sh.TOPK:
            at = row * sh.SLOTS + g.lane
            st(route_buf, at, my_id, CM_DEV)
            at = (rows + row) * sh.SLOTS + g.lane
            st(route_buf, at, weight.bitcast(fx.Int32), CM_DEV)


# --------------------------------------------------------------------------
# experts
# --------------------------------------------------------------------------


class Tensors(TraceInvariant):
    """The experts' tensors as entries of the launch's table (`one.TABLE`): from
    `routed` on the addresses of the routed experts' gate / up codes, their
    scales, the down codes and their scales, from `shared` on the shared
    expert's own four."""

    def __init__(self, table, routed: int, shared: int):
        self.table, self.routed, self.shared = table, routed, shared

    def of(self, s, expert):
        """The four addresses of `expert` (CTA-uniform)."""
        own = expert == i32(s.sh.EXPERTS)
        entry = own.select(i32(self.shared), i32(self.routed))
        at = self.table + fx.Int64(entry) * fx.Int64(8)
        place = fx.Int64(own.select(i32(0), expert))
        sizes = (s.w13_bytes, s.w13_scale_bytes, s.w2_bytes, s.w2_scale_bytes)
        return [sld64(at, i) + place * fx.Int64(n) for i, n in enumerate(sizes)]


@traced
def experts(g, s, lds, b, tensors, tag):
    """`moe.experts`: `b` its scratch (`moe.Bufs`), `tensors` the experts'."""
    moe.build_schedule(g.tid, s, lds.index, lds.units, lds.scan, b.route)
    whole, split = moe.pieces(lds_ld(lds.index + 2 * g.sh.E_ALL))
    for p in range(moe.unit_slot(g.bid), whole + 2 * split, BLOCKS):
        expert, start, count, half = moe.piece(lds, p, whole)
        unit(g, s, lds, b, tensors.of(s, expert), start, count, tag, half)


@traced
def unit(g, s, lds, b, tensors, start, count, tag, half):
    """`moe.unit` with the token rows, the first gate / up weights and the first
    down weights in flight together."""
    wave, lane = g.wave, g.lane
    w13, w13s, w2, w2s = tensors
    whole, hh = half == 0, half - 1
    per = s.half_tiles // WAVES
    tiles = whole.select(i32(s.up_tiles), i32(per))
    base_tile = whole.select(wave * s.up_tiles, hh * s.half_tiles + wave * per)

    def group_live(q):
        return whole | (q // s.half_groups == hh)

    def gather(between):
        moe.gather_rows(g, s, lds, b.x4, b.x4s, start, count, between)

    accs = _gate_up(g, s, lds, w13, w13s, uniform(base_tile), whole, gather)
    first = _down_loads(s, w2, w2s, wave, lane, i32(0), group_live)
    fx.barrier()
    xb, xc, dest = moe.activations(
        g, s, lds, accs, base_tile, tiles, group_live, start, count
    )
    out = (half == 2).select(fx.Int64(b.mpart2), fx.Int64(b.mpart))
    _down_blocks(g, s, lds, w2, w2s, out, dest, xb, xc, group_live, first)
    fx.barrier()
    if (half == 2) & (g.tid < count):
        st(b.split, moe._assignment(lds.index, s, start, count, g.tid), tag, CM_DEV)


def fits(sh, rip: int) -> bool:
    """`_gate_up`'s shapes: its K steps, and an even first tile for every wave of
    a whole unit and of a half."""
    s = moe.Shape(1, rip, sh)
    per, extra = divmod(s.half_tiles, WAVES)
    steps = sh.HIDDEN // 128 == TURNS * STEPS
    return steps and not extra and per % 2 == 0 and s.up_tiles % 2 == 0


@traced
def _gate_up(g, s, lds, w13, w13s, base_tile, whole, gather):
    """The unit's gate and up accumulators. What does not change in the loop stays
    out of it: a tile's address is a scalar offset, a turn adds one to the lane's,
    and a scale word's byte is the instruction's operand select (`fits`: the first
    tile is even). A step's weights take the registers of the step computed before
    them. `gather(issue)`: the unit's rows into LDS, `issue()` behind their
    loads."""
    sh = g.sh
    up, scale_tiles = s.up_tiles, s.w13_scale_cols // 8
    per, proj = s.half_tiles // WAVES, s.rip // TILE
    row, group = g.lane % i32(TILE), g.lane // i32(TILE)
    none = i32(0x7FFFFF00 // 4)  # words, past every extent: no request
    tiles = [
        (base_tile + i32(t % up + t // up * proj)) * i32(TILE * s.w13_row_bytes)
        for t in range(2 * up)
    ]
    pairs = [
        (base_tile // i32(2) + i32(p + q * (proj // 2))) * i32(scale_tiles * 256)
        for q in range(2)
        for p in range(up // 2)
    ]

    def in_half(word):  # a half has the first `per` tiles
        return whole.select(word, none)

    def weights(at, k: int):
        """K step `k` of the turn at word `at[0]`, or `at[1]` in a tile a half does
        not have."""
        return [
            ld(
                w13,
                (at[0] if t % up < per else at[1]) + i32(256 * k),
                fx.Int32,
                4,
                CM_NT,
                s.w13_bytes,
                base=tiles[t],
            )
            for t in range(2 * up)
        ]

    def scales(at, pair: int):
        return [
            ld(
                w13s,
                (at[0] if p % (up // 2) < per // 2 else at[1]) + i32(64 * pair),
                fx.Int32,
                1,
                CM_NT,
                s.w13_scale_bytes,
                base=pairs[p],
            )
            for p in range(up)
        ]

    def acts(turn, k: int):
        q = i32(4) * (turn * i32(STEPS) + i32(k)) + group
        x = lds_ld(lds.x + row * i32(sh.HIDDEN // 8) + q * i32(4), 4)
        return x, lds_ld(lds.xs + row * i32(moe.xgroups(sh)) + q) & 0xFF

    def compute(acc, k: int, w, x, code):
        return [
            mfma_f4(
                w[t],
                x[0],
                acc[t],
                code[t // up * (up // 2) + t % up // 2],
                x[1],
                opsel_a=2 * (k % 2) + t % 2,
            )
            for t in range(2 * up)
        ]

    w_at, s_at = g.lane * i32(4), g.lane
    a, sa = (w_at, in_half(w_at)), (s_at, in_half(s_at))
    first = []

    def issue():
        # in the loop's order: a wait there counts the loads behind the one it waits
        # for, on either way in
        for load in (
            lambda: weights(a, 0),
            lambda: scales(sa, 0),
            lambda: weights(a, 1),
            lambda: weights(a, 2),
            lambda: scales(sa, 1),
        ):
            sched_barrier()
            first.append(load())
        sched_barrier()

    gather(issue)
    fx.barrier()
    w0, c0, w1, w2, c1 = first
    x0 = acts(i32(0), 0)
    acc = [zeros(4) for _ in range(2 * up)]
    for turn in range(i32(0), i32(TURNS), i32(1)):
        last = turn == TURNS - 1
        at, sat = w_at + turn * i32(256 * STEPS), s_at + turn * i32(64 * STEPS // 2)
        nat = last.select(none, at + i32(256 * STEPS))  # ty: ignore[missing-attribute]
        nsat = last.select(none, sat + i32(64 * STEPS // 2))  # ty: ignore[missing-attribute]
        a, n, sn = (at, in_half(at)), (nat, in_half(nat)), (nsat, in_half(nsat))
        w3 = weights(a, 3)
        sched_barrier()
        x1 = acts(turn, 1)
        acc = compute(acc, 0, w0, x0, c0)
        sched_barrier()
        w0 = weights(n, 0)
        sched_barrier()
        x2 = acts(turn, 2)
        acc = compute(acc, 1, w1, x1, c0)
        sched_barrier()
        c0 = scales(sn, 0)
        sched_barrier()
        w1 = weights(n, 1)
        sched_barrier()
        x3 = acts(turn, 3)
        acc = compute(acc, 2, w2, x2, c1)
        sched_barrier()
        w2 = weights(n, 2)
        sched_barrier()
        x0 = acts(turn, 4)
        acc = compute(acc, 3, w3, x3, c1)
        sched_barrier()
        c1 = scales(sn, 1)
    return acc


def _down_loads(s, w2, w2s, wave, lane, blk, group_live, live=None):
    """Every load of a wave's down block `blk`, flat: the weights `[step][tile]`,
    then the scale words `[step pair][tile pair]`. With `live` false no request."""
    first = wave * moe.down_tiles(s.sh) + blk * DOWN_BLOCK
    scale_tiles, out = s.w2_scale_cols // 8, []
    for k in range(s.down_steps):
        q = 4 * k + lane // TILE
        on = (q < s.agroups) & group_live(q)
        on = on if live is None else on & live
        for t in range(DOWN_BLOCK):
            at = ((first + t) * (TILE * s.w2_row_bytes) + 1024 * k + 16 * lane) // 4
            out.append(ld(w2, at, fx.Int32, 4, CM_NT, s.w2_bytes, on))
    bound = {} if live is None else dict(nbytes=s.w2_scale_bytes, mask=live)
    for pair in range(-(-s.down_steps // 2)):
        for p in range(DOWN_BLOCK // 2):
            at = ((first // 2 + p) * scale_tiles + pair) * 64 + lane
            out.append(ld(w2s, at, fx.Int32, cm=CM_NT, **bound))
    return out


@traced
def _down_blocks(g, s, lds, w2, w2s, part, dest, xb, xc, group_live, loaded):
    """The wave's down blocks (`moe.down_block`), the next one's loads in flight
    while one computes; `loaded`: the first one's. The body holds two blocks, each
    with registers of its own for its loads."""
    wave, lane = g.wave, g.lane
    blocks = moe.down_tiles(g.sh) // DOWN_BLOCK

    def compute(blk, loads):
        partials, steps = [zeros(4) for _ in range(DOWN_BLOCK)], s.down_steps
        for k in range_constexpr(steps):
            for t in range_constexpr(DOWN_BLOCK):
                scale = steps * DOWN_BLOCK + k // 2 * (DOWN_BLOCK // 2) + t // 2
                partials[t] = mfma_f4(
                    loads[k * DOWN_BLOCK + t],
                    xb[k],
                    partials[t],
                    loads[scale],
                    xc[k],
                    opsel_a=2 * (k % 2) + t % 2,
                )
        first = wave * moe.down_tiles(g.sh) + blk * DOWN_BLOCK
        moe.store_partials(g, lds, part, dest, first, partials)

    for blk in range(i32(0), i32(blocks), i32(2)):
        other = _down_loads(s, w2, w2s, wave, lane, blk + 1, group_live)
        compute(blk, loaded)
        more = blk + 2 < blocks
        loaded = _down_loads(s, w2, w2s, wave, lane, blk + 2, group_live, more)
        compute(blk + 1, other)


# --------------------------------------------------------------------------
# into the state
# --------------------------------------------------------------------------


def _partials(sh, part, token, j: int, col, **bound):
    """Eight columns from `col` on of the token's slot `j`, as two loads."""
    at = (token * sh.SLOTS + j) * sh.HIDDEN + col
    return [ld(part, at + 4 * h, fx.Float32, 4, cm=CM_DEV, **bound) for h in range(2)]


@traced
def combine(g, b, tag, state, inj, rsq, rows: int):
    """`moe.combine`'s sums straight into the state, a wave eight tokens of 64
    columns, a lane eight columns of one."""
    sh = g.sh
    lpg = ex_.lines_per_group(rows)
    slots = range(sh.SLOTS)
    for line in range(g.spread, ex_.groups(sh) * lpg, BLOCKS * WAVES):
        group, block = line // lpg, line % lpg
        token = block * ex_.TOKENS + g.lane // 8
        tk = (token < rows).select(token, i32(rows - 1))
        col = group * ex_.COLS + (g.lane % 8) * 8

        weights = [
            ld(b.route, (rows + tk) * sh.SLOTS + j, fx.Float32, cm=CM_DEV)
            for j in slots
        ]
        ps = [_partials(sh, b.mpart, tk, j, col) for j in slots]
        loaded = direct.block_loads(sh, state, inj, tk, col)
        halves = [
            ld(b.split, tk * sh.SLOTS + j, fx.Int32, cm=CM_DEV) == tag for j in slots
        ]
        nbytes = rows * sh.SLOTS * sh.HIDDEN * 4
        ps2 = [
            _partials(sh, b.mpart2, tk, j, col, nbytes=nbytes, mask=halves[j])
            for j in slots
        ]
        y = [fx.Float32(0.0)] * 8
        for j in range_constexpr(sh.SLOTS):
            y = [
                y[e] + weights[j] * (ps[j][e // 4][e % 4] + ps2[j][e // 4][e % 4])
                for e in range(8)
            ]
        y = [bf16_round(v) for v in y]
        direct.add_block(g, state, rsq, tk, col, y, token < rows, loaded)
