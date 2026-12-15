# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP-sharded routed experts (TPX): every rank works every picked expert on
its slices, so every rank streams |U| / TP experts' bytes. Rank r holds, for
all experts, w1 rows r I/TP .. (its intermediate columns) and w2 rows
r H/TP .. (its hidden columns), both whole along K:

    ug      (|U| x I/TP/32 tasks): as `experts.ug_task`, its MXFP8 INTER
            columns pushed to every rank's INTER (its own ready tag)
    down    (CTA b: hidden row groups 2 (b % P), +1 of this rank's columns,
            slot group b // P of the union, P = H / TP / 32): every rank's
            INTER of a slot (polled until written) x w2 -> bf16 y in LDS;
            the pick's partial sum of squares -> every rank's SSQE
    enorm   (a CTA a pick, every pick): the 256 partials (rank, row pair
            order) -> RSTD
    combine (the CTA's rows, its slot group's picks): bf16(y rstd scale_e)
            x the route weight in top-k order -> the AR3 partial of slot
            group b // P (the reduce sums the TP groups' partials)

The per-pick norm needs only the partial sums of squares across ranks."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import T

from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.base import BLOCKS, THREADS, WAVES
from vllm.models.ergo.amd.mono.common.ops import sfresh64, sload64
from vllm.models.ergo.amd.mono.common.sync import Addr, _spin
from vllm.models.ergo.amd.mono.ops import (
    CM_NT,
    CM_SYS,
    bf2_f32,
    bf16_round,
    hw_rsq,
    rsrc,
    traced,
    uniform,
    wave_sum,
    xred,
    xshfl,
)
from vllm.models.ergo.amd.mono.stages import allreduce as AR
from vllm.models.ergo.amd.mono.stages import experts as X
from vllm.models.ergo.amd.mono.stages import front as F
from vllm.models.ergo.amd.mono.stages.boundary import e8m0, fp8x2
from vllm.models.ergo.amd.mono.stages.route import pick_weight

H, I, E, TOPK = L.HIDDEN, L.INTER, L.EXPERTS, L.TOPK  # noqa: E741
ROWS, TILE_M = L.ROWS, L.TILE_M
UG_COLS = X.UG_COLS
INTERS_WORDS = X.INTERS_WORDS


def islice(tp):
    return I // tp


def hslice(tp):
    return H // tp


def ug_groups(tp):
    """Ug tasks a slot on one rank (16 at TP8)."""
    return islice(tp) // UG_COLS


def pairs(tp):
    """Hidden row-group pairs a rank owns (32 at TP8): CTA b takes pair
    b % pairs, slot group b // pairs (TP slot groups)."""
    return hslice(tp) // (2 * ROWS)


def slots_max(s):
    return min(E, s * TOPK)


def slots_cta(s, tp):
    """Union slots one CTA's down holds in LDS at most."""
    return -(-slots_max(s) // tp)


def w1_bytes(tp):
    return islice(tp) * H // 2


def w2_bytes(tp):
    return hslice(tp) * I // 2


def _treg(c, region):
    """Every rank's TPX peer region `region` (tinter / tinters: addresses,
    tssqe: a mailbox), re-loaded from the peers table where used (one
    opaque base a call, so neither hoisted nor kept live across stages)."""
    base = sfresh64(c["peers_tab"])
    off = fx.Int64(c["tpx_offs"][region]) + c["par_half"]
    vals = [sload64(base + fx.Int64(8 * p)) + off for p in range(c["tp"])]
    if region in ("tinter", "tinters"):
        return vals
    return [Addr(a.region, a.space, v) for a, v in zip(c[region], vals)]


def _expert(rt, u, s):
    u = fx.min(fx.max(u, 0), slots_max(s) - 1)
    return uniform(fx.min(fx.max(fx.ptr_load(rt["expert"] + u), 0), E - 1))


# ---------------------------------------------------------------- ug
def ug_loads(c, task, live=None):
    """Task `task`'s w1 tiles and scale words for this wave (none read unless
    `live`)."""
    lane, wave, a, rt, tp = c["lane"], c["wave"], c["args"], c["rt"], c["tp"]
    gn = ug_groups(tp)
    u, g = task // gn, task % gn
    e = _expert(rt, u, c["S"])
    nw = w1_bytes(tp)
    r_w = rsrc(a["w13"] + fx.Int64(e) * nw, nw)
    r_s = rsrc(a["w13s"], E * islice(tp) * (H // 32))
    rg = 2 * g + wave % 2
    st0 = (wave // 2) * X.UG_STEPS
    tiles = [
        X._ld4(r_w, L.fp4_tile_dword(rg, H, st0 + i, lane), CM_NT, live)
        for i in range(X.UG_STEPS)
    ]
    words = [
        X._ld1(r_s, L.scale_dword(e, islice(tp), H, rg, st0 + 2 * i, lane), 0, live)
        for i in range(X.UG_STEPS // 2)
    ]
    return tiles, words


@traced
def ug_task(c, task, ops, half, close):
    """One ug task: MFMAs, ReLU², MXFP8 INTER pushed to every rank. It reduces
    in `red` half `half` (the CTA's next task uses the other, so only the
    CTA's last task, `close`, needs a closing barrier before `red` is reused)."""
    s, tid, lane, wave, red, rt, sp, tp = (
        c["S"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["red"],
        c["rt"],
        c["s_pad"],
        c["tp"],
    )
    assert s <= TILE_M
    red = red + half * (WAVES * 64 * 4)
    gn = ug_groups(tp)
    tiles, words = ops
    u, g = task // gn, task % gn
    gi = c["rank"] * gn + g  # the global 32-column group
    gg = lane // 16
    st0 = (wave // 2) * X.UG_STEPS
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    t = fx.min(lane % 16, s - 1)
    xl = c["xq_lds"]
    sbase = s * X.XQ_PITCH // 4
    for i in range_constexpr(X.UG_STEPS):
        st = st0 + i
        at = (t * X.XQ_PITCH + st * 128 + 16 * gg) // 4
        lo = fx.Vector(
            fx.ptr_load(xl + at, result_type=fx.Vector.make_type(4, fx.Int32))
        )
        hi = fx.Vector(
            fx.ptr_load(xl + (at + 16), result_type=fx.Vector.make_type(4, fx.Int32))
        )
        xb = fx.Vector.from_elements(
            [lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32
        )
        sb = X._code(fx.ptr_load(xl + (sbase + t * (H // 128) + st)), gg)
        sa = X._code(words[i // 2], L.scale_byte(wave % 2, i % 2))
        acc = X.mfma_a4b8(tiles[i], xb, acc, sa, sb)
    ti = tid // 32
    col = tid % 32
    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
    gpu.barrier()
    v = fx.Float32(0.0)
    for kq in range_constexpr(4):
        v = v + X._red_at(red, 2 * kq + col // 16, col % 16, fx.min(ti, s - 1))
    v = fx.max(v, fx.Float32(0.0))
    v = v * v
    amax = v
    for off in range_constexpr(5):
        amax = xred(amax, 1 << off, fx.max)
    code = e8m0(amax)
    pair = fp8x2(v, xshfl(v, 1), code)
    # sign bits clear even for a NaN, so a written word never reads as pending
    word = (pair | (xshfl(pair, 2) << 16)) & 0x7F7F7F7F
    k = fx.ptr_load(rt["kof"] + (fx.min(u, slots_max(s) - 1) * sp + fx.min(ti, s - 1)))
    tinter, tinters = _treg(c, "tinter"), _treg(c, "tinters")
    if (ti < s) & (k >= 0):
        pick = ti * TOPK + k
        if col % 4 == 0:
            for p in range_constexpr(tp):
                bo.buffer_store(
                    word,
                    rsrc(tinter[p], s * TOPK * I),
                    (pick * I + gi * UG_COLS + col) // 4,
                    cache_modifier=CM_SYS,
                )
        if col == 0:
            for p in range_constexpr(tp):
                bo.buffer_store(
                    code,
                    rsrc(tinters[p], s * TOPK * INTERS_WORDS * 4),
                    pick * INTERS_WORDS + gi,
                    cache_modifier=CM_SYS,
                )
    # no ready flag: INTER is its own (`inter_ready`)
    if const_expr(close):
        gpu.barrier()


TAG_DATA = -0x7F7F7F80  # 0x80808080: every e4m3 byte's sign bit (clear in INTER)
TAG_SENT = -1  # a re-armed INTER / INTERS word


def _inter_flat(xs):
    w = []
    for lo, hi, sb in xs:
        w += [lo[d] for d in range(4)] + [hi[d] for d in range(4)] + [sb]
    return fx.Vector.from_elements(w, fx.Int32)


def _inter_unflat(v, n):
    return [
        (
            fx.Vector.from_elements([v[9 * i + d] for d in range(4)], fx.Int32),
            fx.Vector.from_elements([v[9 * i + 4 + d] for d in range(4)], fx.Int32),
            v[9 * i + 8],
        )
        for i in range(n)
    ]


@traced
def inter_ready(c, u, ops):
    """Slot u's INTER operands of `ops` (`down_loads`) re-loaded until no byte
    carries the sentinel's sign bit and no scale word has bits above its e8m0
    code: this wave's K eighth is one rank's ug output, so the wave waits on
    that rank's tasks only."""
    xs = ops[-1]
    n = len(xs)

    def load_all():
        return _inter_flat(X._load_inter_tile(c, u, 0))

    def pending(v):
        d = v[0]
        sbs = v[8]
        for i in range_constexpr(n):
            for e in range_constexpr(8):
                if const_expr(i or e):
                    d = d | v[9 * i + e]
            if const_expr(i):
                sbs = sbs | v[9 * i + 8]
        return ((d & fx.Int32(TAG_DATA)) != 0) | ((sbs & fx.Int32(-256)) != 0)

    v = _spin(load_all, pending, first=_inter_flat(xs))
    return (*ops[:-1], _inter_unflat(v, n))


@traced
def stage_inter_rearm(c, k, n):
    """This rank's INTER / INTERS of the launch's picks := the sentinel, on CTA
    k of n, once `out` is complete on this rank (every down on this rank has read
    its INTER by then). A peer writes them again only in a later launch, after
    this rank's next AR1 push."""
    s, tid = c["S"], c["tid"]
    F.wait_out(c)
    sent = fx.Vector.filled(4, TAG_SENT, fx.Int32)
    for base, nbytes in (
        (c["inter"], s * TOPK * I),
        (c["inters"], s * TOPK * INTERS_WORDS * 4),
    ):
        n16 = nbytes // 16
        r = rsrc(base, nbytes)
        for q in range_constexpr(-(-n16 // (n * THREADS))):
            e = (q * n + k) * THREADS + tid
            if e < n16:
                bo.buffer_store(sent, r, e * 4, cache_modifier=CM_SYS)


@traced
def run_ug(c, nu):
    """The CTA's ug tasks, the next task's weights in flight under this
    one's MFMAs, and under its last task the w2 of its first down slot
    instead (returned for `run_down`)."""
    total = nu * ug_groups(c["tp"])
    last = total - 1
    task = c["bid"]
    ops = ug_loads(c, fx.max(fx.min(task, last), 0), task < total)
    X.xq_to_lds(c)
    half = fx.Int32(0)
    while task + BLOCKS < total:
        nxt = ug_loads(c, task + BLOCKS)
        ug_task(c, task, ops, half, close=False)
        half = 1 - half
        ops = nxt
        task = task + BLOCKS
    sg = c["bid"] // pairs(c["tp"])
    w0 = down_wloads(c, sg, sg < nu)
    if task < total:
        ug_task(c, task, ops, half, close=True)
    return w0


# ---------------------------------------------------------------- down
def _rgs(c):
    rp = c["bid"] % pairs(c["tp"])
    return 2 * rp, 2 * rp + 1


def down_loads(c, u, live=None):
    """Slot u's w2 tiles / scale words on this CTA's row groups and its INTER
    tile (none read unless `live`)."""
    return (*down_wloads(c, u, live), X._load_inter_tile(c, u, 0, live))


def down_wloads(c, u, live=None):
    """`down_loads`' w2 part (it waits on nothing)."""
    s, lane, wave, a, rt, tp = (
        c["S"],
        c["lane"],
        c["wave"],
        c["args"],
        c["rt"],
        c["tp"],
    )
    e = _expert(rt, u, s)
    nw = w2_bytes(tp)
    r_w = rsrc(a["w2"] + fx.Int64(e) * nw, nw)
    r_s = rsrc(a["w2s"], E * hslice(tp) * (I // 32))
    st0 = wave * X.DN_STEPS
    rgs = _rgs(c)

    def m(o):  # masked: out of bounds unless `live`
        return o if live is None else live.select(o, fx.Int32(0x1FFFFFFF))

    toff = [
        [m(L.fp4_tile_dword(rg, I, st0 + i, lane)) for i in range(X.DN_STEPS)]
        for rg in rgs
    ]
    woff = [
        [
            m(L.scale_dword(e, hslice(tp), I, rg, st0 + 2 * i, lane))
            for i in range(X.DN_STEPS // 2)
        ]
        for rg in rgs
    ]
    tiles0, tiles1 = ([X._ld4(r_w, o, CM_NT) for o in offs] for offs in toff)
    words0, words1 = ([X._ld1(r_s, o) for o in offs] for offs in woff)
    return tiles0, tiles1, words0, words1


@traced
def _down_slots(c, nu, w0):
    """`run_down`'s slots: the first slot's w2 from `w0`, each next slot's
    operands in flight under this one's MFMAs, nothing past the last."""
    tp = c["tp"]
    sg = c["bid"] // pairs(tp)
    rgs = _rgs(c)
    live = sg < nu
    ops = (*w0, X._load_inter_tile(c, sg, 0, live))
    u = sg
    j = fx.Int32(0)
    while u + tp < nu:
        # slot u's INTER checked before the next slot's loads issue, so a
        # re-poll queues behind nothing newer than slot u's loads
        ops = inter_ready(c, u, ops)
        nxt = down_loads(c, u + tp)
        X.down_slot(c, u, ops, rgs=rgs, j=j)
        ops = nxt
        u = u + tp
        j = j + 1
    if sg < nu:
        ops = inter_ready(c, u, ops)
        X.down_slot(c, u, ops, rgs=rgs, j=j)


@traced
def run_down(c, nu, w0, fin=None):
    """This CTA's slots u = sg, sg + TP, ... (sg = its slot group) on its two
    row groups; each pick's partial sum of squares -> every rank's SSQE at
    (rank, row pair). Returns `fin()`'s loads, issued last."""
    s, tid, rt, sp, tp = c["S"], c["tid"], c["rt"], c["s_pad"], c["tp"]
    np_ = pairs(tp)
    sg = c["bid"] // np_
    _down_slots(c, nu, w0)
    gpu.barrier()
    part = c["rank"] * np_ + c["bid"] % np_
    n = slots_cta(s, tp) * sp
    tssqe = _treg(c, "tssqe")
    for q in range_constexpr(-(-n // THREADS)):
        jj = tid + THREADS * q
        jl, tt = jj // sp, jj % sp
        u = sg + tp * jl
        if (jj < n) & (u < nu) & (tt < s):
            k = fx.ptr_load(rt["kof"] + (u * sp + tt))
            if k >= 0:
                v = fx.ptr_load(c["ssq_lds"] + (jl * sp + tt))
                for p in range_constexpr(tp):
                    c["put"](tssqe[p], (tt * TOPK + k) * BLOCKS + part, v)
    return fin() if fin is not None else None


@traced
def stage_enorm(c):
    """Pick p < S TOPK on CTA BLOCKS - 1 - p (one of the last slot groups,
    which finish down first): its 256 partials -> its rstd -> RSTD p."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    p = BLOCKS - 1 - c["bid"]
    if p < s * TOPK:
        v = fx.Float32(0.0)
        if tid < BLOCKS:
            v = c["poll"]([(c["ssqe"], p * BLOCKS + tid, 1)])[0][0].bitcast(fx.Float32)
        v = wave_sum(v)
        if lane == 0:
            fx.ptr_store(v, red + wave)
        gpu.barrier()
        if tid == 0:
            tot = fx.ptr_load(red + 0)
            for w in range_constexpr(1, BLOCKS // 64):
                tot = tot + fx.ptr_load(red + w)
            c["put"](
                c["rstd"], p, hw_rsq(tot * fx.Float32(1.0 / H) + fx.Float32(c["eps"]))
            )
        gpu.barrier()


@traced
def stage_combine(c):
    """The CTA's rows of its slot group's picks -> AR3 partial (src = the
    slot group)."""
    s, tid, bid, rt, sp, tp = (
        c["S"],
        c["tid"],
        c["bid"],
        c["rt"],
        c["s_pad"],
        c["tp"],
    )
    a = c["args"]
    np_ = pairs(tp)
    sg = bid // np_
    rp0 = bid % np_
    half_thr = (ROWS // 2) * s
    act = tid < 2 * half_thr
    tc = fx.min(tid, 2 * half_thr - 1)
    part = tc // half_thr
    rem = tc % half_thr
    t, rp = rem // (ROWS // 2), rem % (ROWS // 2)
    rgd = 2 * rp0 + part
    col0 = c["rank"] * hslice(tp) + rgd * ROWS
    r_en = rsrc(a["enorm"], E * H * 4)
    # every (pick, row) norm scale this thread needs, in flight before the
    # RSTD poll (out of range, so not read, for another slot group's picks)
    scs = []
    for k in range_constexpr(TOPK):
        e = fx.ptr_load(rt["route"] + (t * 2 * TOPK + k))
        mine = act & (fx.ptr_load(rt["flag"] + e) % tp == sg)
        scs.append(
            [
                fx.Float32(
                    bo.buffer_load(
                        r_en,
                        mine.select(e * H + col0 + 2 * rp + d, fx.Int32(0x1FFFFFFF)),
                        vec_width=1,
                        dtype=T.f32,
                    )
                )
                for d in range(2)
            ]
        )
    if tid < s * TOPK:
        r = c["poll"]([(c["rstd"], tid, 1)])[0][0]
        fx.ptr_store(r.bitcast(fx.Float32), c["rstd_lds"] + tid)
    gpu.barrier()
    if act:
        acc = [fx.Float32(0.0), fx.Float32(0.0)]
        for k in range_constexpr(TOPK):
            e = fx.ptr_load(rt["route"] + (t * 2 * TOPK + k))
            u = fx.ptr_load(rt["flag"] + e)
            if u % tp == sg:
                jl = u // tp
                r = fx.ptr_load(c["rstd_lds"] + (t * TOPK + k))
                wt = pick_weight(c, t, k)
                yw = fx.ptr_load(
                    c["y_lds"] + (((jl * 2 + part) * (ROWS // 2) + rp) * sp + t)
                )
                ys = bf2_f32(yw)
                for d in range_constexpr(2):
                    acc[d] = acc[d] + bf16_round(ys[d] * r * scs[k][d]) * wt
        v0, v1 = bf16_round(acc[0]), bf16_round(acc[1])
        AR.push(c, "ar3", t, col0 + 2 * rp, [v0, v1], src=sg)
    gpu.barrier()
