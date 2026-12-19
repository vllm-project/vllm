# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The ring placement of the routed experts (`LayerBuild.ring`, host side in
`mono.ring`): rank r holds its own block of experts and copies of up to H
experts of rank r - 1's block, in `ring` copy slots past its own experts in
every expert tensor (one layout). Each step, a min-max plan on the picked
experts' counts per block decides which holder runs each picked expert that
has a copy, so the busiest rank streams fewer experts. The plan is a function
of the step's routing and the tables, both the same on every rank, so every
rank and CTA places every pick on exactly one holder.

With `ring` == the rank's expert count every expert has its copy at its own
index past the own experts: no tables. Otherwise the host's tables (`ring_tables`,
laid out in `ring_policy`) give each block's copied experts and their copy slots,
in two halves: the host fills the half not in force and moves the step at
which the halves swap (`mono.ring.RingPool.install`); a graph node sets the
step's half (`T_PHASE`) before the step's first launch."""

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.base import THREADS
from vllm.models.ergo.amd.mono.ops import (
    CM_SYS,
    atomic_add,
    ballot,
    ld,
    readlane,
    traced,
    uniform,
    wave_incl_scan,
    wave_max,
    xred,
)
from vllm.models.ergo.amd.ring_policy import LAYERS, T_COUNT, T_MASK, T_PHASE, T_SLOT

E, TOPK = L.EXPERTS, L.TOPK
# ceil(2^16 / d) for d = 2 .. 8: floor(x M_d / 2^16) = floor(x / d) for the
# arc sums here (x < 2^13)
_RCP16 = {d: -(-(1 << 16) // d) for d in range(2, 9)}


def static(c) -> bool:
    """Every expert of rank r - 1 has its copy (H = all): no tables."""
    return c["ring"] == c["local"]


def nx(c) -> int:
    """Experts a rank's expert tensors hold: its own, then the copy slots."""
    return c["local"] + c["ring"]


def _ctpop64(v):
    return fx.Int32(
        fx.Int64(
            llvm.call_intrinsic(
                T.i64, "llvm.ctpop.i64", [fx.Int64(v).ir_value()], [], []
            )
        )
    )


def _bpermute(src_lane, v):
    """Lane `src_lane`'s Int32 v (ds_bpermute)."""
    return fx.Int32(rocdl.ds_bpermute(T.i32, fx.Int32(src_lane) * 4, fx.Int32(v)))


def table_loads(c):
    """This launch's table words, both halves (the step's half picks one once
    they are in): issued ahead of the waits before the route, so their
    uncached latency hides there. None without tables."""
    if const_expr(static(c)):
        return None
    lane, local, nb = c["lane"], c["local"], c["tp"]

    def word(i):
        return ld(c["ring_tables"], i, fx.Int32, 1, CM_SYS)

    return {
        "phase": word(T_PHASE),
        "mask": [
            word(T_MASK + (q * LAYERS + c["layer"]) * nb + lane % nb) for q in range(2)
        ],  # fmt: skip
        "slot": [
            word(T_SLOT + (q * LAYERS + c["layer"]) * local + lane % local)
            for q in range(2)
        ],  # fmt: skip
    }


def _half(c, pair):
    return (uniform(c["ring_pre"]["phase"]) == 1).select(pair[1], pair[0])


@traced
def plan(c):
    """The step's placement, in one wave, from the picked-expert flags
    (`rt["flag"]` 0 / 1 by global expert). Of block b's picked experts with a
    copy, the `moved[b]` highest-indexed run on rank b + 1, the rest of the
    block's picks on rank b. `moved` is the smallest flow on the ring whose
    busiest rank reaches the min-max bound: the smallest T from Tm (the largest
    of ceil(arc / min(n + 1, ranks)) over every arc of n consecutive blocks,
    n = ranks: ceil(D / ranks)) whose minimal flow (the largest arc excess over
    n T, at least 0) fits each block's copied picks; none within 8: nothing
    moves. Lane l + 8 (n - 1) takes the arc of n blocks ending at block l.
    Returns (this rank's and block r - 1's picked experts, those with a copy,
    moved out of the own block, moved in from block r - 1), wave-uniform."""
    lane, rt, local, rank = c["lane"], c["rt"], c["local"], c["rank"]
    nb = c["tp"]
    words = [
        ballot(fx.ptr_load(rt["flag"] + (lane + 64 * j)) != 0)
        for j in range_constexpr(E // 64)
    ]

    def block_mask(b):
        w = words[0]
        for j in range_constexpr(1, E // 64):
            w = ((b // 2) == j).select(words[j], w)
        return (w >> fx.Int64((b % 2) * local)) & fx.Int64((1 << local) - 1)

    prev = (rank + (nb - 1)) % nb
    own_m, prev_m = block_mask(rank), block_mask(prev)
    if const_expr(static(c)):
        hmask = own_h = prev_h = fx.Int64((1 << local) - 1)
    else:
        mw = _half(c, c["ring_pre"]["mask"])
        hmask = fx.Int64(fx.Uint32(mw))
        own_h = fx.Int64(fx.Uint32(readlane(mw, rank)))
        prev_h = fx.Int64(fx.Uint32(readlane(mw, prev)))
    # lane k < 16: the picked experts of blocks 0 .. k (mod 8), summed
    bm = block_mask(lane % nb)
    cap = _ctpop64(bm & hmask)
    pinc = wave_incl_scan((lane < 2 * nb).select(_ctpop64(bm), fx.Int32(0)), lane)
    blk, n = lane % nb, lane // nb + 1
    arc = _bpermute(blk + nb, pinc) - _bpermute(blk + nb - n, pinc)
    rcp = fx.Int32(_RCP16[nb])
    for d in range_constexpr(2, nb):
        rcp = (n + 1 == d).select(fx.Int32(_RCP16[d]), rcp)
    reach = fx.min(n + 1, nb)
    tm = wave_max(((arc + reach - 1) * rcp) >> 16)
    moved = fx.Int32(0)
    # every expert with a copy: Tm itself fits
    for t in range_constexpr(0 if static(c) else 7, -1, -1):
        v = arc - n * (tm + t)
        for off in range_constexpr(3, 6):
            v = xred(v, 1 << off, fx.max)
        v = fx.max(v, fx.Int32(0))
        ok = ballot(v > cap) == fx.Int64(0)
        moved = ok.select(v, moved)
    own_mv, prev_mv = readlane(moved, rank), readlane(moved, prev)
    return own_m, prev_m, own_m & own_h, prev_m & prev_h, own_mv, prev_mv


def exec_slot(c, e):
    """(row x of the rank's expert tensors, whether this rank holds global
    expert e): its own block's index, or past the own experts its copy's
    slot. Whether this rank runs it: `rt["flag"][E + x]` >= 0."""
    local = c["local"]
    d = (c["rank"] - e // local + c["tp"]) % c["tp"]
    if const_expr(static(c)):
        return fx.min(d * local + e % local, nx(c) - 1), d < 2
    xs = fx.ptr_load(c["rt"]["flag"] + (E + nx(c) + e % local))
    x = (d == 1).select(xs, e % local)
    return fx.min(fx.max(x, 0), nx(c) - 1), (d == 0) | ((d == 1) & (xs >= 0))


def pick_slot(c, e):
    """(tensor row, union slot, whether this rank runs global expert e)."""
    x, ok = exec_slot(c, e)
    u = fx.ptr_load(c["rt"]["flag"] + (E + fx.max(x, 0)))
    return x, u, ok & (u >= 0)


@traced
def load_union(c):
    """`route.load_union` for the ring: the step's picked experts (`flag[e]`),
    then in wave 0 the plan and U = the tensor rows this rank runs, own block
    then copies (one lane an expert of the two blocks): `expert[slot]` = row,
    `flag[E + row]` = its union slot or -1, |U| -> `scan[0]`; CTA 0 counts the
    experts this rank runs (`T_COUNT`); then `kof[slot][t]` (int8, as
    `route.pick_index` reads it). The plan keeps every rank's count at or
    below the busiest block's, so U fits the EP slots."""
    s, tid, lane, wave, rt, local, sp = (
        c["S"], c["tid"], c["lane"], c["wave"], c["rt"], c["local"], c["s_pad"],
    )  # fmt: skip
    for i in range_constexpr((local * sp + THREADS - 1) // THREADS):
        j = tid + THREADS * i
        if j < local * sp:
            fx.ptr_store(fx.Int8(-1), rt["kof"] + j)
    if tid < E:
        fx.ptr_store(fx.Int32(0), rt["flag"] + tid)
    gpu.barrier()
    if tid < s * TOPK:
        e = fx.ptr_load(rt["route"] + ((tid // TOPK) * 2 * TOPK + tid % TOPK))
        fx.ptr_store(fx.Int32(1), rt["flag"] + e)
    gpu.barrier()
    if wave == 0:
        own_m, prev_m, own_hm, prev_hm, own_mv, prev_mv = plan(c)
        is_own = lane < local
        i = lane % local
        m = is_own.select(own_m, prev_m)
        hm = is_own.select(own_hm, prev_hm)
        present = ((m >> fx.Int64(i)) & fx.Int64(1)) != fx.Int64(0)
        movable = ((hm >> fx.Int64(i)) & fx.Int64(1)) != fx.Int64(0)
        above = _ctpop64(hm >> fx.Int64(i + 1))  # picked movable experts above i
        moves = movable & is_own.select(above < own_mv, above < prev_mv)
        f = (present & is_own.select(~moves, moves)).select(fx.Int32(1), fx.Int32(0))
        x = lane
        if const_expr(not static(c)):
            sl = _half(c, c["ring_pre"]["slot"])
            xs = (sl >= 0).select(local + sl, fx.Int32(-1))
            if ~is_own:
                fx.ptr_store(xs, rt["flag"] + (E + nx(c) + i))
            x = is_own.select(lane, fx.max(xs, 0))
            if (c["bid"] == 0) & (f == 1):
                # the experts this rank runs: summed over the ranks, the picks
                blk = is_own.select(c["rank"], (c["rank"] + c["tp"] - 1) % c["tp"])
                cnt = c["ring_tables"] + fx.Int64(4 * (T_COUNT + c["layer"] * E))
                atomic_add(cnt + fx.Int64(4) * fx.Int64(blk * local + i), 1)
        incl = wave_incl_scan(f, lane)
        slot = incl - f
        us = (f == 1).select(slot, fx.Int32(-1))
        if const_expr(static(c)):
            fx.ptr_store(us, rt["flag"] + (E + lane))
        else:
            # the copy slots default to -1, then each running copy's union
            # slot (one wave: its LDS stores land in program order)
            for j in range_constexpr(-(-c["ring"] // 64)):
                q = lane + 64 * j
                if q < c["ring"]:
                    fx.ptr_store(fx.Int32(-1), rt["flag"] + (E + local + q))
            if is_own:
                fx.ptr_store(us, rt["flag"] + (E + lane))
            if (~is_own) & (f == 1):
                fx.ptr_store(us, rt["flag"] + (E + x))
        if f == 1:
            fx.ptr_store(x, rt["expert"] + fx.min(slot, local - 1))
        if lane == 63:
            fx.ptr_store(incl, rt["scan"] + 0)
    gpu.barrier()
    if tid < s * TOPK:
        t, k = tid // TOPK, tid % TOPK
        e = fx.ptr_load(rt["route"] + (t * 2 * TOPK + k))
        _, sl, mine = pick_slot(c, e)
        if mine:
            fx.ptr_store(
                fx.Int32(k).to(fx.Int8), rt["kof"] + (fx.min(sl, local - 1) * sp + t)
            )
    tot = fx.ptr_load(rt["scan"] + 0)
    gpu.barrier()
    return uniform(tot)
