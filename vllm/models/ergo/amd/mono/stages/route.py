# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The router and the route: the 256 fp32 logits (bf16 x . bf16 gate_kernel,
fp32 accumulation, K split 4), then on every CTA the sigmoid top-8 with the
score correction bias (the biased score picks, the unbiased scores weigh,
renormalized and scaled by the routed scaling factor) and the union U of this
rank's picked experts. Every rank computes the same logits from the same x,
so every rank routes alike."""

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import T

from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.base import THREADS, WAVES, block_excl_scan, row_sum
from vllm.models.ergo.amd.mono.ops import (
    ballot,
    butterfly,
    ld,
    readlane,
    sigmoid,
    traced,
    uniform,
    wave_max,
)
from vllm.models.ergo.amd.mono.stages import gemv

E, TOPK = L.EXPERTS, L.TOPK
H, ROWS = L.HIDDEN, L.ROWS
R_PARTS = 4
R_K = H // R_PARTS
R_TASKS = E // ROWS * R_PARTS  # 64
NEG = -3.0e38


def router_loads(c, task):
    """Router task (row group i, K part q): this wave's gate rows."""
    i, q = task // R_PARTS, task % R_PARTS
    return gemv.loads(
        c["lane"], c["wave"], c["args"]["w_gate"], i * ROWS, R_K, ldk=H, k0=q * R_K
    )


@traced
def stage_router(c, task, ops):
    """Router task (i, q) on x's K part q (XBUF, device scope): parts q > 0
    put fp32 partials to RPART; part 0 adds them in part order -> RLOG."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    i, q = task // R_PARTS, task % R_PARTS
    accs = gemv.mfmas_global_tiles(lane, wave, c["xbuf"], H, q * R_K, R_K, s, ops)
    for tm in range_constexpr(len(accs)):
        fx.ptr_store(accs[tm], red + (wave * 64 + lane) * 4)
        gpu.barrier()
        t_cnt = min(L.TILE_M, s - tm * L.TILE_M)
        if q > 0:  # noqa: SIM102
            if tid < ROWS * t_cnt:
                r, ti = tid % ROWS, tid // ROWS
                t = tm * L.TILE_M + ti
                c["put"](
                    c["rpart"],
                    ((i * R_PARTS + q) * s + t) * ROWS + r,
                    row_sum(red, r, ti),
                )
        if q == 0:  # noqa: SIM102
            if tid < ROWS * t_cnt:
                r, ti = tid % ROWS, tid // ROWS
                t = tm * L.TILE_M + ti
                got = c["poll"](
                    [
                        (c["rpart"], ((i * R_PARTS + qq) * s + t) * ROWS + r, 1)
                        for qq in range(1, R_PARTS)
                    ]
                )
                v = row_sum(red, r, ti)
                for qq in range_constexpr(R_PARTS - 1):
                    v = v + got[qq][0].bitcast(fx.Float32)
                c["put"](c["rlog"], t * E + i * ROWS + r, v)
        gpu.barrier()


def _cttz64(v):
    return fx.Int32(
        fx.Int64(
            llvm.call_intrinsic(
                T.i64,
                "llvm.cttz.i64",
                [fx.Int64(v).ir_value(), fx.Boolean(True).ir_value()],
                [],
                [],
            )
        )
    )


def _better(a, b):
    """Candidate a = (score, expert, weight) ahead of b: the higher score,
    the lower expert on a tie."""
    return (a[0] > b[0]) | ((a[0] == b[0]) & (a[1] < b[1]))


def _sorted4(cands):
    """A lane's candidates best first (`_better`), a 4-input network."""
    cs = list(cands)

    def cx(i, j):
        sw = _better(cs[j], cs[i])
        a, b = cs[i], cs[j]
        cs[i] = tuple(sw.select(y, x) for x, y in zip(a, b))
        cs[j] = tuple(sw.select(x, y) for x, y in zip(a, b))

    for i, j in ((0, 1), (2, 3), (0, 2), (1, 3), (1, 2)):
        cx(i, j)
    return cs


@traced
def _top8_round(lane, cs):
    """One top-8 round on a token's lane-sorted candidates `cs`: the wave's
    best head (one wave max; the lowest expert among tied heads only when
    the max is tied) -> (expert, weight); the winning lane pops its head."""
    h, he, hw = cs[0]
    m = wave_max(h)
    ball = ballot(h == m)
    e = readlane(he, _cttz64(ball))
    if (ball & (ball - 1)) != 0:
        e = uniform(
            butterfly((h == m).select(he, fx.Int32(E)), (32, 16, 8, 4, 2, 1), fx.min)
        )
    g = readlane(hw, e % 64)
    pop = lane == e % 64
    nxt = cs[1:] + [(fx.Float32(NEG), fx.Int32(E), fx.Float32(0.0))]
    new = [tuple(pop.select(y, x) for x, y in zip(a, b)) for a, b in zip(cs, nxt)]
    return e, g, new


@traced
def local_route(c):
    """Every CTA routes the step's tokens itself: the top-8 of the biased
    scores (the higher score first, the lower expert on a tie) -> LDS route
    (`rt["route"]`: token t's experts at 2 TOPK t, its weights after them).
    Each lane sorts its 4 candidates once, a round is one wave max and a
    ballot; a wave's tokens (ceil(s / WAVES)) are polled together and their
    rounds interleaved."""
    s, lane, wave, rt = c["S"], c["lane"], c["wave"], c["rt"]
    per = E // 64
    bias = [ld(c["args"]["router_bias"], lane + 64 * i, fx.Float32) for i in range(per)]
    np_ = -(-s // WAVES)
    tts = [wave + WAVES * p for p in range(np_)]
    ts = [fx.min(tt, s - 1) for tt in tts]
    got = c["poll"](
        [(c["rlog"], t * E + lane + 64 * i, 1) for t in ts for i in range(per)]
    )
    css = []
    for p in range_constexpr(np_):
        cands = []
        for i in range_constexpr(per):
            g = sigmoid(got[p * per + i][0].bitcast(fx.Float32))
            sc = g + bias[i]
            # a NaN score ranks below every real one, so the picks are valid
            # experts in the tie order and every expert hand-off completes
            sc = (sc == sc).select(sc, fx.Float32(NEG))
            cands.append((sc, fx.Int32(lane + 64 * i), g))
        css.append(_sorted4(cands))
    mine_e = [fx.Int32(0) for _ in range(np_)]
    mine_w = [fx.Float32(0.0) for _ in range(np_)]
    total = [fx.Float32(0.0) for _ in range(np_)]
    for j in range_constexpr(TOPK):
        for p in range_constexpr(np_):
            e, g, css[p] = _top8_round(lane, css[p])
            total[p] = total[p] + g
            sel = lane == j
            mine_e[p] = sel.select(e, mine_e[p])
            mine_w[p] = sel.select(g, mine_w[p])
    for p in range_constexpr(np_):
        w = mine_w[p] / total[p] * fx.Float32(L.ROUTED_SCALE)
        if (lane < TOPK) & (tts[p] < s):
            fx.ptr_store(mine_e[p], rt["route"] + (ts[p] * 2 * TOPK + lane))
            fx.ptr_store(
                w.bitcast(fx.Int32), rt["route"] + (ts[p] * 2 * TOPK + TOPK + lane)
            )
    gpu.barrier()


@traced
def load_union(c, tpx=False):
    """The LDS route -> U, the union of this rank's picked experts in expert
    order: `expert[slot]` (local id), `kof[slot][t]` (int8, `pick_index`:
    token t's pick index of that expert, -1 if none). Returns |U|. `tpx`: the
    union of every picked expert (global ids)."""
    s, tid, lane, wave, rt, local, sp = (
        c["S"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["rt"],
        c["local"],
        c["s_pad"],
    )
    off = c["rank"] * local
    slots = local
    if const_expr(tpx):
        local, off, slots = E, 0, min(E, s * TOPK)
    for i in range_constexpr((slots * sp + THREADS - 1) // THREADS):
        j = tid + THREADS * i
        if j < slots * sp:
            fx.ptr_store(fx.Int8(-1), rt["kof"] + j)
    if tid < local:
        fx.ptr_store(fx.Int32(0), rt["flag"] + tid)
    gpu.barrier()
    if tid < s * TOPK:
        le = fx.ptr_load(rt["route"] + ((tid // TOPK) * 2 * TOPK + tid % TOPK)) - off
        if (le >= 0) & (le < local):
            fx.ptr_store(fx.Int32(1), rt["flag"] + le)
    gpu.barrier()
    f = fx.Int32(0)
    if tid < local:
        f = fx.ptr_load(rt["flag"] + tid)
    slot, tot = block_excl_scan(f, lane, wave, rt["scan"])
    gpu.barrier()
    if (tid < local) & (f == 1):
        fx.ptr_store(slot, rt["flag"] + tid)
        fx.ptr_store(fx.Int32(tid), rt["expert"] + slot)
    gpu.barrier()
    if tid < s * TOPK:
        t, k = tid // TOPK, tid % TOPK
        le = fx.ptr_load(rt["route"] + (t * 2 * TOPK + k)) - off
        if (le >= 0) & (le < local):
            sl = fx.ptr_load(rt["flag"] + le)
            fx.ptr_store(fx.Int32(k).to(fx.Int8), rt["kof"] + (sl * sp + t))
    gpu.barrier()
    return uniform(tot)


def pick_index(rt, j):
    """`load_union`'s kof entry `j` (slot `j // s_pad`, token `j % s_pad`):
    the token's pick index of the slot's expert, -1 if none."""
    return fx.ptr_load(rt["kof"] + j).to(fx.Int32)


def pick_weight(c, t, k):
    """Route (t, k)'s weight from the LDS route."""
    return fx.ptr_load(c["rt"]["route"] + (t * 2 * TOPK + TOPK + k)).bitcast(fx.Float32)
