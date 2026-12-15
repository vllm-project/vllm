# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The router and the route: the 256 fp32 logits (bf16 x . bf16 gate_kernel,
fp32 accumulation, K split 4), then on every CTA the sigmoid top-8 with the
score correction bias (the biased score picks, the unbiased scores weigh,
renormalized and scaled by the routed scaling factor) and the union U of this
rank's picked experts. Every rank computes the same logits from the same x,
so every rank routes alike."""

import flydsl.expr as fx
from flydsl.expr import gpu, range_constexpr

from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.base import THREADS, WAVES, block_excl_scan, row_sum
from vllm.models.ergo.amd.mono.ops import (
    butterfly,
    ld,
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


@traced
def local_route(c):
    """Every CTA routes the step's tokens itself, a wave a token: the top-8
    of the biased scores (the higher score first, the lower expert on a tie)
    -> LDS route (`rt["route"]`: token t's experts at 2 TOPK t, its weights
    after them)."""
    s, lane, wave, rt = c["S"], c["lane"], c["wave"], c["rt"]
    per = E // 64
    bias = [ld(c["args"]["router_bias"], lane + 64 * i, fx.Float32) for i in range(per)]
    for p in range_constexpr(-(-s // WAVES)):
        t = wave + WAVES * p
        if t < s:
            got = c["poll"]([(c["rlog"], t * E + lane + 64 * i, 1) for i in range(per)])
            sc, ch = [], []
            for i in range_constexpr(per):
                g = sigmoid(got[i][0].bitcast(fx.Float32))
                sc.append(g)
                ch.append(g + bias[i])
            mine_e = fx.Int32(0)
            mine_w = fx.Float32(0.0)
            total = fx.Float32(0.0)
            for j in range_constexpr(TOPK):
                m = ch[0]
                for i in range_constexpr(1, per):
                    m = fx.max(m, ch[i])
                m = wave_max(m)
                # the lowest expert holding the max
                cand = fx.Int32(E)
                for i in range_constexpr(per - 1, -1, -1):
                    cand = (ch[i] == m).select(fx.Int32(lane + 64 * i), cand)
                e = butterfly(cand, (32, 16, 8, 4, 2, 1), fx.min)
                g = fx.Float32(0.0)
                for i in range_constexpr(per):
                    hit = fx.Int32(lane + 64 * i) == e
                    g = hit.select(sc[i], g)
                    ch[i] = hit.select(fx.Float32(NEG), ch[i])
                g = butterfly(g, (32, 16, 8, 4, 2, 1), fx.max)
                total = total + g
                sel = lane == j
                mine_e = sel.select(e, mine_e)
                mine_w = sel.select(g, mine_w)
            w = mine_w / total * fx.Float32(L.ROUTED_SCALE)
            if lane < TOPK:
                fx.ptr_store(mine_e, rt["route"] + (t * 2 * TOPK + lane))
                fx.ptr_store(
                    w.bitcast(fx.Int32), rt["route"] + (t * 2 * TOPK + TOPK + lane)
                )
    gpu.barrier()


@traced
def load_union(c):
    """The LDS route -> U, the union of this rank's picked experts in expert
    order: `expert[slot]` (local id), `kof[slot][t]` (token t's pick index of
    that expert, -1 if none). Returns |U|."""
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
    for i in range_constexpr((local * sp + THREADS - 1) // THREADS):
        j = tid + THREADS * i
        if j < local * sp:
            fx.ptr_store(fx.Int32(-1), rt["kof"] + j)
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
            fx.ptr_store(fx.Int32(k), rt["kof"] + (sl * sp + t))
    gpu.barrier()
    return uniform(tot)


def pick_weight(c, t, k):
    """Route (t, k)'s weight from the LDS route."""
    return fx.ptr_load(c["rt"]["route"] + (t * 2 * TOPK + TOPK + k)).bitcast(fx.Float32)
