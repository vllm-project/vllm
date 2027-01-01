# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: B023, SIM102
# The arithmetic stages are adapted from kernel.py in this package.

"""The FFN half of a wide launch of the Flash layer kernel: an MTP verify step
(`tpr` rows a request) with block-FP8 experts, the MoE expert-major. `moe_wide`
is traced inside the kernel body of `kernel.py`, which hands it the names it
uses from there (`c`).

The experts are block FP8 in AITER's (16, 16) layout with f32 128 x 128
block scales, this rank's 1/TP slice of each. The rows of a group (`CAP`
at most: `wide_plan`) are the columns of an MFMA tile, so an expert's
weights are read once for every row of the group that picks it, and the
shared expert's once a group. Every product, scale and K segment is the
one `run_ug_gfx942` and the down stage of `kernel.py` compute for a row; only
the order of a row's expert terms in the down sum is this path's own.

Every CTA builds the same route table from the routing it computed:
wave w lists, in order, the experts 8 l + w a row of the group picks (a
unit: the expert, its rows' mask and each row's slot).

- up/gate: one task a (unit, 16 intermediate values), computed by one
  wave: its gate rows, then its up rows against the group's FP8 input
  rows, a K segment (4 blocks from zero) a step and the segments in
  order; the clamped SwiGLU of a picked column -> `mid` (bf16). The
  tasks (a group's shared unit, then its units by wave list) are counted
  at run time; every CTA takes an equal share of them in order and its
  waves take them in turn, asking for a step's weights two steps ahead.
- mid quant: one task a (row, slot): FP8 with one f32 scale a 128 block.
- down: one task a 16-row tile of the output. Wave w adds, from zero and
  in list order, its units' products with the rows' FP8 mid, a K block
  at a time, each times the row's route weight and the blocks' scales,
  asking for a unit's weights two units ahead; the last wave then the
  shared expert's. A row's sum is the waves' in wave
  order, so it depends on the row's own picks only; then the TP reduce
  of the tile.
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from vllm.models.glm5next.amd.specialized_decode.mono.config import (
    FNUZ_FP8_MAX,
    HIDDEN,
    MOE_SLOTS,
    N_EXPERTS,
    SWIGLU_LIMIT,
    TOP_K,
)
from vllm.models.glm5next.amd.specialized_decode.mono.ffn.layout import dn_tile
from vllm.models.glm5next.amd.specialized_decode.mono.ffn.verify_layout import (
    ACT_BLOCK,
    UNIT_LIST,
    UNIT_ROWS,
    route_words,
    row_groups,
)
from vllm.models.glm5next.amd.specialized_decode.mono.layout import (
    BLOCKS,
    THREADS,
    UG_TILE,
    WAVES,
)
from vllm.models.glm5next.amd.specialized_decode.mono.ops import (
    bpermute_i32,
    clamp_med3,
    fp8_pack4,
    traced,
)
from vllm.models.glm5next.amd.specialized_decode.mono.ops import exp as _exp
from vllm.models.glm5next.amd.specialized_decode.mono.ops import rcp as _rcp
from vllm.models.glm5next.amd.specialized_decode.mono.ops import rsrc as _rsrc
from vllm.models.glm5next.amd.specialized_decode.mono.ops import uniform as _uniform
from vllm.models.glm5next.amd.specialized_decode.mono.ops import xred as _xred

# the kernel-body names `moe_wide` takes from `c`
MOE_NAMES = (
    "RED_OFF S bf2_f32 div dnw expert_inter keys lane layer lds_ld lds_st load_bias "
    "mb misc mma_units n_sel outs peer_reduce poll put put_bf red s_dn s_sh_dn "
    "s_sh_ug s_ug stamp start tid w_dn w_sh_dn w_sh_ug w_ug wave x_out xs"
)
# a step reads an expert's weights once: non-temporal loads, which leave the
# GPU's cache to what is read again
CM_NT = 2


def expert_tile(w, s, rg, u, K, scale, lane):
    """128-K tile `u` of rows `rg` of an AITER-shuffled FP8 expert weight `w`
    (the two 64-K chunks of the kernel body's `unit_f8f8`), then its f32 block
    scale, element `scale` of `s`."""
    return [
        fx.Vector(
            bo.buffer_load(
                w,
                ((rg * (K // 64) + u * 2 + h) * 64 + lane) * 4,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_NT,
            )
        )
        for h in range(2)
    ] + [
        fx.Float32(
            bo.buffer_load(s, scale, vec_width=1, dtype=T.f32, cache_modifier=CM_NT)
        )
    ]


def swiglu(gate, up):
    """An expert's clamped SwiGLU of a gate and an up value."""
    g = fx.min(gate, SWIGLU_LIMIT)
    v = clamp_med3(up, SWIGLU_LIMIT)
    return g * _rcp(1.0 + _exp(-g)) * v


def rsrc_if(live, addr, size):
    """A buffer of `size` bytes at `addr`; loads read nothing unless `live`."""
    return bo.create_buffer_resource_from_addr(
        addr, num_records_bytes=live.select(fx.Int32(size), fx.Int32(0))
    )


@traced
def moe_wide(c, dn_route, PLAN, RT_OFF):
    """Routing (the kernel body's `dn_route`), expert up/gate, mid quant, expert
    down and the MoE TP reduce of every row of the step; `PLAN` is the launch's
    `wide_plan`, the route table sits at LDS word `RT_OFF`."""
    S, expert_inter, RED_OFF = c["S"], c["expert_inter"], c["RED_OFF"]
    tid, lane, wave, layer = c["tid"], c["lane"], c["wave"], c["layer"]
    xs, misc, keys, dnw, red, outs = (
        c[n] for n in ("xs", "misc", "keys", "dnw", "red", "outs")
    )
    w_ug, s_ug, w_dn, s_dn = (c[n] for n in ("w_ug", "s_ug", "w_dn", "s_dn"))
    w_sh_ug, s_sh_ug, w_sh_dn, s_sh_dn = (
        c[n] for n in ("w_sh_ug", "s_sh_ug", "w_sh_dn", "s_sh_dn")
    )
    x_out = c["x_out"]
    mb, put, put_bf, poll = c["mb"], c["put"], c["put_bf"], c["poll"]
    lds_ld, lds_st, mma_units = c["lds_ld"], c["lds_st"], c["mma_units"]
    bf2_f32, div, n_sel = c["bf2_f32"], c["div"], c["n_sel"]
    stamp, start = c["stamp"], c["start"]
    load_bias, peer_reduce = c["load_bias"], c["peer_reduce"]
    DN_TILE = dn_tile(S)
    R_TILES = expert_inter // UG_TILE
    NBLK = expert_inter // ACT_BLOCK
    MQW = expert_inter // 4  # FP8 words of a (row, slot)'s mid
    XQW = HIDDEN // 4  # FP8 words of an input row
    XQB = HIDDEN // ACT_BLOCK
    UG_W = 2 * expert_inter * HIDDEN
    UG_S = (2 * expert_inter // 128) * (HIDDEN // 128) * 4
    DN_W = HIDDEN * expert_inter
    DN_S = (HIDDEN // 128) * NBLK * 4
    CAP = PLAN["cap"]
    SEG = XQB // WAVES  # K blocks a wave sums from zero in `run_ug_gfx942`
    STEPS = 2 * WAVES  # of a task: its gate rows' K segments, then its up rows'
    GROUPS = row_groups(S, CAP)
    # a wave's list in the route table: its units, then 2 words a unit
    LIST = 2 * UNIT_LIST + 1
    # more rows than a group holds: one table of the step, packed (the waves'
    # counts, their first records, then the records 2 words each). A record is an
    # expert with REC of the rows that pick it: its index in its wave, its part,
    # the step's row mask; then the slots of those rows, 3 bits each
    ONE = len(GROUPS) > 1
    REC = 10
    PARTS = -(-S // REC)
    # one read an expert: a K half of every row is in X at a time
    HALF = WAVES // 2  # K segments
    XH, XBH = XQW // 2, XQB // 2  # FP8 words and K blocks of a row's K half
    SH_UNITS = -(-S // 16)  # the shared expert's units, 16 columns each
    assert CAP <= UNIT_ROWS and route_words(len(GROUPS), CAP) == PLAN["rt"]
    assert S * MOE_SLOTS <= BLOCKS and MQW <= THREADS
    # a thread a (row, slot, block) scale when a group's mid is staged
    assert CAP * MOE_SLOTS * NBLK <= THREADS
    # red also holds 16-byte B operands (a group's shared-expert mid)
    assert RED_OFF % 4 == 0
    assert not ONE or (
        S % 2 == 0
        and S <= 24
        and max(S * XH, (1 + PARTS) * N_EXPERTS) <= PLAN["x"]
        and PLAN["misc"] >= 8 + S * XBH
        and PLAN["rt"] >= 2 * (WAVES + S * TOP_K)
    )
    rti = fx.recast_iter(fx.Int32, xs)
    rt = fx.recast_iter(fx.Int32, xs + RT_OFF)

    def n_units(g, w):
        """Wave `w`'s number of units of group `g` (of records of the step)."""
        return _uniform(lds_ld(rt, w if ONE else (g * WAVES + w) * LIST))

    def bits(v):
        """How many of a row mask's bits are set."""
        v = v - ((v >> 1) & 0x55555555)
        v = (v & 0x33333333) + ((v >> 2) & 0x33333333)
        v = (v + (v >> 4)) & 0x0F0F0F0F
        return (v * 0x01010101) >> 24

    def rec_at(u):
        """Record `u`: (its expert's index in its wave, its part, the rows that
        pick the expert, its rows' slots)."""
        r0 = _uniform(lds_ld(rt, 2 * (WAVES + u)))
        r1 = _uniform(lds_ld(rt, 2 * (WAVES + u) + 1))
        return r0 & 63, (r0 >> 6) & 3, (r0 >> 8) & 0xFFFFFF, r1

    def unit_at(at, full, col, rows):
        """The unit record at route-table word `at` for column `col` of a
        group of `rows` rows: (expert, whether the column's row picks it,
        the row's slot). `full`: the shared expert's unit instead (every
        row, slot 0)."""
        rec = _uniform(lds_ld(rt, at))
        rec1 = _uniform(lds_ld(rt, at + 1))
        low = rec1 >> (fx.min(col, fx.Int32(9)) * 3)
        high = rec >> (fx.max(col - 10, fx.Int32(0)) * 3 + 21)
        slot = ((col < 10).select(low, high) & 7) + 1
        picked = ((rec >> (fx.min(col, fx.Int32(rows - 1)) + 9)) & 1) != 0
        return (
            rec & 511,
            (col < rows) & (full | picked),
            full.select(fx.Int32(0), slot),
        )

    # ---- the route table. Each expert's rows of a group, in X for now:
    # word 0 the row mask and the slots of rows 10 .., word 1 the slots of
    # rows 0 .. 9 (3 bits a row); cleared before the routing barrier
    stamp("ug")
    if tid < N_EXPERTS:
        for q in range_constexpr(1 + PARTS if ONE else 2 * len(GROUPS)):
            lds_st(rti, q * N_EXPERTS + tid, fx.Int32(0))
    dn_route(load_bias())
    gpu.barrier()
    pk = fx.min(tid, S * MOE_SLOTS - 1)
    pe = fx.min(lds_ld(keys, pk), fx.Int32(N_EXPERTS - 1))
    pslot = pk % MOE_SLOTS - 1
    if const_expr(ONE):
        # X for now: an expert's row mask, then its rows' slots a part
        prow = pk // MOE_SLOTS
        mine = (tid < S * MOE_SLOTS) & (pslot >= 0)
        if mine:
            fx.llvm.atomic_or(rti + pe, fx.Int32(1) << prow, syncscope="workgroup")
        gpu.barrier()
        # a row's slot goes where the row stands among its expert's rows
        if mine:
            rank = bits(lds_ld(rti, pe) & ((fx.Int32(1) << prow) - 1))
            part = (rank >= REC).select(fx.Int32(1), fx.Int32(0)) + (
                rank >= 2 * REC
            ).select(fx.Int32(1), fx.Int32(0))
            fx.llvm.atomic_or(
                rti + ((1 + part) * N_EXPERTS + pe),
                pslot << ((rank - part * REC) * 3),
                syncscope="workgroup",
            )
        gpu.barrier()
        # wave w, lane l holds expert 8 l + w: a wave's inclusive scan counts
        # its picked experts' records
        le = fx.min(lane, fx.Int32(UNIT_LIST - 1)) * WAVES + wave
        picks = (lane < UNIT_LIST).select(bits(lds_ld(rti, le)), fx.Int32(0))
        recs = (picks + (REC - 1)) // REC
        inc = recs
        for d in range_constexpr(6):
            o = bpermute_i32(fx.max(lane - (1 << d), fx.Int32(0)) * 4, inc)
            inc = inc + (lane >= (1 << d)).select(o, fx.Int32(0))
        if lane == 63:
            lds_st(rt, wave, inc)
        # every wave's count is there: a wave's records follow the waves before it
        gpu.barrier()
        before = fx.Int32(0)
        for w in range_constexpr(WAVES - 1):
            before = before + (wave > w).select(n_units(0, w), fx.Int32(0))
        if lane == 0:
            # a wave without records still points into the table
            lds_st(rt, WAVES + wave, fx.min(before, fx.Int32(S * TOP_K - 1)))
        rows_of = lds_ld(rti, le)
        for q in range_constexpr(PARTS):
            if recs > q:
                at = 2 * (WAVES + before + inc - recs + q)
                lds_st(
                    rt,
                    at,
                    fx.min(lane, fx.Int32(UNIT_LIST - 1)) | (q << 6) | (rows_of << 8),
                )
                lds_st(rt, at + 1, lds_ld(rti, (1 + q) * N_EXPERTS + le))
    else:
        pg = (pk // MOE_SLOTS) // CAP
        pr = (pk // MOE_SLOTS) % CAP
        if (tid < S * MOE_SLOTS) & (pslot >= 0):
            high = (pr >= 10).select(
                pslot << (fx.max(pr - 10, fx.Int32(0)) * 3 + 12), fx.Int32(0)
            )
            low = (pr < 10).select(pslot << (fx.min(pr, fx.Int32(9)) * 3), fx.Int32(0))
            fx.llvm.atomic_or(
                rti + (2 * pg * N_EXPERTS + pe),
                (fx.Int32(1) << pr) | high,
                syncscope="workgroup",
            )
            fx.llvm.atomic_or(
                rti + ((2 * pg + 1) * N_EXPERTS + pe), low, syncscope="workgroup"
            )
        gpu.barrier()
        # wave w, lane l holds expert 8 l + w: a wave's inclusive scan places
        # its picked experts in its list
        le = fx.min(lane, fx.Int32(UNIT_LIST - 1)) * WAVES + wave
        for g in range_constexpr(len(GROUPS)):
            w0 = lds_ld(rti, 2 * g * N_EXPERTS + le)
            w1 = lds_ld(rti, (2 * g + 1) * N_EXPERTS + le)
            live = (lane < UNIT_LIST) & (w0 != 0)
            inc = live.select(fx.Int32(1), fx.Int32(0))
            for d in range_constexpr(6):
                o = bpermute_i32(fx.max(lane - (1 << d), fx.Int32(0)) * 4, inc)
                inc = inc + (lane >= (1 << d)).select(o, fx.Int32(0))
            at = (g * WAVES + wave) * LIST
            if live:
                lds_st(rt, at + 2 * inc - 1, le | (w0 << 9))
                lds_st(rt, at + 2 * inc, w1)
            if lane == 63:
                lds_st(rt, at, inc)
    gpu.barrier()
    if start("ug") == 0:
        # the routing, for the checks
        if tid < S * MOE_SLOTS:
            put(mb("sel"), tid, lds_ld(keys, tid))
            put(mb("prob"), tid, lds_ld(dnw, tid))

    # ---- up/gate: this CTA's share of the step's tasks; its wave w takes
    # the w-th, (w + 8)-th, .. of them and computes each alone, 16 steps a
    # task (the 8 K segments of its gate rows, then of its up rows), the
    # sums in its registers as `run_ug_gfx942` sums them: a segment's 4
    # blocks from zero, the segments in order. A task's steps are straight-line
    # code, so the next two steps' weights stay in flight while a step is
    # summed (loads asked for across a loop's back edge are waited for at once).
    if const_expr(ONE):
        # one read an expert: a task is a record (or one of the shared expert's
        # units) and a tile, its MFMA columns the record's rows. A K half of
        # every row is in X at a time: a wave runs the gate and the up
        # segments of the first K half for SLOTS tasks, then of the second;
        # each of a task's two sums takes its K segments in order
        SLOTS = 2
        cum = [fx.Int32(0)]
        for w in range_constexpr(WAVES):
            cum.append(cum[w] + n_units(0, w))
        total = (SH_UNITS + cum[WAVES]) * R_TILES
        lo = (start("ug") * total) // BLOCKS
        hi = ((start("ug") + 1) * total) // BLOCKS
        # this wave's tasks; the workgroup's passes
        n_t = _uniform(fx.max(hi - lo - wave + (WAVES - 1), fx.Int32(0))) // WAVES
        n_pass = _uniform(((hi - lo + (WAVES - 1)) // WAVES + (SLOTS - 1)) // SLOTS)

        def one_place(k):
            """Task `k` of this wave: its record, whether it is one of the
            shared expert's units, which unit, its tile."""
            ti = fx.min(lo + wave + WAVES * k, total - 1)
            ui = ti // R_TILES
            return (
                fx.max(ui - SH_UNITS, fx.Int32(0)),
                ui < SH_UNITS,
                ui,
                ti % R_TILES,
            )

        def one_issue(k, h, chain, q):
            """The loads of a step of this wave's task `k`, K segment h * HALF
            + q of its gate (chain 0) or up rows: each K block's two weight
            vectors and its scale; a task past the wave's last reads nothing."""
            u, is_sh, _, tile = one_place(k)
            # the record's wave: its list holds the experts 8 l + w
            wl = fx.Int32(0)
            for w in range_constexpr(1, WAVES):
                wl = (u >= cum[w]).select(fx.Int32(w), wl)
            e_id = rec_at(u)[0] * WAVES + wl
            rw = rsrc_if(
                k < n_t,
                is_sh.select(w_sh_ug, w_ug + fx.Int64(e_id) * fx.Int64(UG_W)),
                UG_W,
            )
            rs = rsrc_if(
                k < n_t,
                is_sh.select(s_sh_ug, s_ug + fx.Int64(e_id) * fx.Int64(UG_S)),
                UG_S,
            )
            rg = chain * R_TILES + tile
            held = []
            for kb in range_constexpr(SEG):
                kc = (h * HALF + q) * SEG + kb
                held += expert_tile(rw, rs, rg, kc, HIDDEN, (rg // 8) * XQB + kc, lane)
            return held

        def one_columns(k):
            """Task `k`'s MFMA columns: (the row at a lane's column, whether
            there is one, its slot)."""
            u, is_sh, ui, _ = one_place(k)
            _, part, rows_of, slots = rec_at(u)
            col = lane % 16
            want = part * REC + col
            row, seen = fx.Int32(0), fx.Int32(0)
            for b in range_constexpr(S):
                bit = (rows_of >> b) & 1
                row = ((bit != 0) & (seen == want)).select(fx.Int32(b), row)
                seen = seen + bit
            slot = ((slots >> (fx.min(col, fx.Int32(REC - 1)) * 3)) & 7) + 1
            at = ui * 16 + col
            return (
                is_sh.select(fx.min(at, fx.Int32(S - 1)), row),
                is_sh.select(at < S, (col < REC) & (want < seen)),
                is_sh.select(fx.Int32(0), slot),
            )

        def one_units(held, q, row):
            return [
                (
                    "f8f8",
                    held[3 * kb : 3 * kb + 2],
                    held[3 * kb + 2] * lds_ld(misc, 8 + row * XBH + q * SEG + kb),
                    row * XH + (q * SEG + kb) * 32,
                )
                for kb in range(SEG)
            ]

        def one_stage(h, v):
            """K half `h` of every row's FP8 input -> LDS words j * XH .., its
            block scales -> misc words 8 + j * XBH .."""
            odd, pw = tid // (XH // 2), tid % (XH // 2)
            fs = fx.min(tid, S * XBH - 1)
            # the offsets below depend on the thread only, so the compiler lifts
            # them out of the pass loop and keeps them in registers across it.
            # z is zero for every v (w * (w + 1) is even), in a form it does not
            # fold; made of a word this pass read, and of another w for each K
            # half, it has the offsets made where a half uses them
            w = v + 5 * h
            z = (w * (w + 1)) & 1
            odd, fs = odd + z, fs + z
            got = poll(
                [
                    (mb("xq"), (2 * j + odd) * XQW + h * XH + 2 * pw, 2)
                    for j in range(S // 2)
                ]
                + [(mb("xqs"), (fs // XBH) * XQB + h * XBH + fs % XBH, 1)]
            )
            for j in range_constexpr(S // 2):
                for e in range_constexpr(2):
                    lds_st(
                        xs,
                        (2 * j + odd) * XH + 2 * pw + e,
                        got[j][e].bitcast(fx.Float32),
                    )
            if tid < S * XBH:
                lds_st(misc, 8 + tid, got[S // 2][0].bitcast(fx.Float32))

        # a pass's steps in order: (task slot, K half, chain, K segment of the
        # half); then the next pass's first two, for the loads issued ahead
        order = [
            (j, h, n // HALF, n % HALF)
            for h in range(2)
            for j in range(SLOTS)
            for n in range(2 * HALF)
        ] + [(SLOTS, 0, 0, 0), (SLOTS, 0, 0, 1)]

        def one_steps(k0, i0, row, tg, tu, h0, h1):
            """Steps i0 .. i0 + 2 HALF - 1 of a pass: a task's gate segments of
            a K half, then its up segments, each summed from zero."""
            for n in range_constexpr(2 * HALF):
                dj, dh, dchain, dq = order[i0 + n + 2]
                # two steps ahead
                ahead = one_issue(k0 + dj, dh, dchain, dq)
                # a branch the compiler cannot fold makes the step a block of
                # its own: the loads above stay above it
                if k0 + order[i0][0] < n_t:
                    acc = mma_units(
                        [fx.Float32(0.0) for _ in range(4)],
                        one_units(h0, n % HALF, row),
                    )
                    if const_expr(n < HALF):
                        tg = [tg[e] + acc[e] for e in range(4)]
                    else:
                        tu = [tu[e] + acc[e] for e in range(4)]
                h0, h1 = h1, ahead
            return tg, tu, h0, h1

        def one_post(k, row, picked, slot, tg, tu):
            tile = one_place(k)[3]
            if (k < n_t) & picked:
                # C[r][n] sits in lane n + 16 (r // 4), element r % 4
                for pair in range_constexpr(2):
                    put_bf(
                        mb("mid"),
                        (row * MOE_SLOTS + slot) * expert_inter
                        + tile * UG_TILE
                        + 4 * (lane // 16)
                        + 2 * pair,
                        [swiglu(tg[2 * pair + i], tu[2 * pair + i]) for i in range(2)],
                    )

        def one_pass(p, h0, h1):
            """A pass: SLOTS tasks, their sums in registers between the K halves."""
            k0 = fx.Int32(p) * SLOTS
            cols = [one_columns(k0 + j) for j in range(SLOTS)]
            tg = [[fx.Float32(0.0) for _ in range(4)] for _ in range(SLOTS)]
            tu = [[fx.Float32(0.0) for _ in range(4)] for _ in range(SLOTS)]
            v = rec_at(one_place(k0)[0])[3]
            for h in range_constexpr(2):
                one_stage(h, v)
                gpu.barrier()
                for j in range_constexpr(SLOTS):
                    tg[j], tu[j], h0, h1 = one_steps(
                        k0, (h * SLOTS + j) * 2 * HALF, cols[j][0], tg[j], tu[j], h0, h1
                    )
                if const_expr(h == 1):
                    for j in range_constexpr(SLOTS):
                        one_post(
                            k0 + j, cols[j][0], cols[j][1], cols[j][2], tg[j], tu[j]
                        )
                # every wave is done with this K half of the rows in LDS
                gpu.barrier()
            return h0, h1

        # the first steps' weights are in flight while the rows are staged
        h0 = one_issue(fx.Int32(0), 0, 0, 0)
        h1 = one_issue(fx.Int32(0), 0, 0, 1)
        for p in range(fx.Int32(0), n_pass, fx.Int32(1)):
            h0, h1 = one_pass(p, h0, h1)
    else:
        starts, n_ug = [], fx.Int32(0)
        for g in range_constexpr(len(GROUPS)):
            cum = [fx.Int32(0)]
            for w in range_constexpr(WAVES):
                cum.append(cum[w] + n_units(g, w))
            starts.append((n_ug, cum))
            n_ug = n_ug + (1 + cum[WAVES]) * R_TILES
        ug_lo = (start("ug") * n_ug) // BLOCKS
        ug_hi = ((start("ug") + 1) * n_ug) // BLOCKS
        for g in range_constexpr(len(GROUPS)):
            first, count = GROUPS[g]
            t0, cum = starts[g]
            total = (1 + cum[WAVES]) * R_TILES
            lo = fx.max(ug_lo - t0, fx.Int32(0))
            hi = fx.min(ug_hi - t0, total)
            # this wave's tasks
            n_t = _uniform(fx.max(hi - lo - wave + (WAVES - 1), fx.Int32(0))) // WAVES

            def ug_place(ti):
                """Task `ti` of the group: the route-table word of its unit,
                whether that is the shared expert's, its tile."""
                is_sh = ti < R_TILES
                u = fx.max(ti - R_TILES, fx.Int32(0)) // R_TILES
                # the unit's wave list and its place there
                wl, place = fx.Int32(0), u
                for w in range_constexpr(1, WAVES):
                    past = u >= cum[w]
                    wl = past.select(fx.Int32(w), wl)
                    place = past.select(u - cum[w], place)
                at = (g * WAVES + wl) * LIST + 1 + 2 * place
                return at, is_sh, ti % R_TILES

            def ug_issue(k, step):
                """The loads of step `step` of this wave's task `k`: each K
                block's two weight vectors and its scale; a task past the
                wave's last reads nothing."""
                at, is_sh, tile = ug_place(fx.min(lo + wave + WAVES * k, total - 1))
                e_id, _, _ = unit_at(at, is_sh, lane % 16, count)
                rw = rsrc_if(
                    k < n_t,
                    is_sh.select(w_sh_ug, w_ug + fx.Int64(e_id) * fx.Int64(UG_W)),
                    UG_W,
                )
                rs = rsrc_if(
                    k < n_t,
                    is_sh.select(s_sh_ug, s_ug + fx.Int64(e_id) * fx.Int64(UG_S)),
                    UG_S,
                )
                # gate rows, then the same up rows half the row groups on
                rg = (step // WAVES) * R_TILES + tile
                held = []
                for kb in range_constexpr(SEG):
                    kc = (step % WAVES) * SEG + kb
                    held += expert_tile(
                        rw, rs, rg, kc, HIDDEN, (rg // 8) * XQB + kc, lane
                    )
                return held

            def ug_units(held, step):
                seg = step % WAVES
                col = n_sel(count)
                return [
                    (
                        "f8f8",
                        held[3 * kb : 3 * kb + 2],
                        held[3 * kb + 2] * lds_ld(misc, 8 + col * XQB + seg * SEG + kb),
                        col * XQW + (seg * SEG + kb) * 32,
                    )
                    for kb in range(SEG)
                ]

            # the first steps' weights are in flight while the rows are staged
            h0, h1 = ug_issue(fx.Int32(0), 0), ug_issue(fx.Int32(0), 1)
            if lo < hi:
                # the group's rows' FP8 input -> LDS words j * XQW .., its
                # block scales -> misc words 8 + j * XQB ..
                fs = fx.min(tid, count * XQB - 1)
                got = poll(
                    [(mb("xq"), (first + j) * XQW + 2 * tid, 2) for j in range(count)]
                    + [(mb("xqs"), first * XQB + fs, 1)]
                )
                for j in range_constexpr(count):
                    for e in range_constexpr(2):
                        lds_st(
                            xs,
                            j * XQW + 2 * tid + e,
                            got[j][e].bitcast(fx.Float32),
                        )
                if tid < count * XQB:
                    lds_st(misc, 8 + tid, got[count][0].bitcast(fx.Float32))
            gpu.barrier()
            for k in range(fx.Int32(0), n_t, fx.Int32(1)):
                k = fx.Int32(k)
                tg = [fx.Float32(0.0) for _ in range(4)]
                tu = [fx.Float32(0.0) for _ in range(4)]
                for step in range_constexpr(STEPS):
                    # two steps ahead: the task's own, then the wave's next task's
                    ahead = ug_issue(k + (step + 2) // STEPS, (step + 2) % STEPS)
                    # a branch the compiler cannot fold (a layer is never
                    # negative) makes the step a block of its own: the loads
                    # above stay above it
                    if layer >= 0:
                        acc = mma_units(
                            [fx.Float32(0.0) for _ in range(4)], ug_units(h0, step)
                        )
                        # the segment's sum joins its tile's: gate rows, then up
                        if const_expr(step < WAVES):
                            tg = [tg[e] + acc[e] for e in range(4)]
                        else:
                            tu = [tu[e] + acc[e] for e in range(4)]
                    h0, h1 = h1, ahead
                at, is_sh, tile = ug_place(lo + wave + WAVES * k)
                _, picked, slot = unit_at(at, is_sh, lane % 16, count)
                if picked:
                    # C[r][n] sits in lane n + 16 (r // 4), element r % 4
                    for pair in range_constexpr(2):
                        put_bf(
                            mb("mid"),
                            ((first + lane % 16) * MOE_SLOTS + slot) * expert_inter
                            + tile * UG_TILE
                            + 4 * (lane // 16)
                            + 2 * pair,
                            [
                                swiglu(tg[2 * pair + i], tu[2 * pair + i])
                                for i in range(2)
                            ],
                        )
            # every wave is done with the group's rows in LDS
            gpu.barrier()

    # ---- mid quant: a thread takes 4 values, a block is 32 threads
    for t in range(start("midq"), S * MOE_SLOTS, BLOCKS):
        t = fx.Int32(t)
        stamp("midq")
        w = poll([(mb("mid"), t * (MQW * 2) + fx.min(tid, MQW - 1) * 2, 2)])[0]
        xv = [v for e in range(2) for v in bf2_f32(w[e])]
        # AITER's per_1x128 quant, as `quant_fp8_16x8`
        amax = fx.Float32(1.0e-10)
        for v in xv:
            amax = fx.maxnumf(amax, fmath.absf(v))
        for offset in (1, 2, 4, 8, 16):
            amax = _xred(amax, offset, fx.maxnumf)
        scale = amax * fx.Float32(1.0 / FNUZ_FP8_MAX)
        inverse = div(fx.Float32(1.0), scale)
        if tid < MQW:
            put(
                mb("midq"),
                t * MQW + tid,
                fp8_pack4(*[clamp_med3(v * inverse, FNUZ_FP8_MAX) for v in xv]),
            )
            if tid % 32 == 0:
                put(mb("midqs"), t * NBLK + tid // 32, scale)

    # ---- down
    def store_x(s, row, v0, v1):
        bo.buffer_store(
            fx.Vector.from_elements([v0, v1], fx.Float32).to(fx.BFloat16),
            _rsrc(x_out),
            s * HIDDEN + row,
        )

    DN_UNROLL = 4
    SH_PAIRS = expert_inter // 8  # two-word loads of a row's shared mid
    RT_PAIRS = TOP_K * SH_PAIRS  # and of its routed slots' mid
    rt_loads = (RT_PAIRS + THREADS - 1) // THREADS
    for t in range(start("down"), HIDDEN // DN_TILE, BLOCKS):
        t = fx.Int32(t)
        stamp("down")
        gpu.barrier()
        for g in range_constexpr(len(GROUPS)):
            first, count = GROUPS[g]
            if const_expr(ONE):
                # the wave's first record of the step's table, how many it has
                base = _uniform(lds_ld(rt, WAVES + _uniform(wave)))
                n_w = n_units(0, _uniform(wave))
            else:
                # the word before the wave's first unit, its number of units
                base = (g * WAVES + _uniform(wave)) * LIST
                n_w = _uniform(lds_ld(rt, base))
            # the last wave runs the shared expert's unit after its own
            n_it = _uniform(n_w + (wave == WAVES - 1).select(fx.Int32(1), fx.Int32(0)))
            col = lane % 16
            row = n_sel(count)

            def dn_unit(i):
                """This wave's unit `i`: its route-table word (its record),
                whether it is the shared expert's."""
                if const_expr(ONE):
                    return base + fx.min(i, fx.max(n_w - 1, fx.Int32(0))), i >= n_w
                at = base + 1 + 2 * fx.min(i, fx.max(n_w - 1, fx.Int32(0)))
                return at, i >= n_w

            def dn_rec(u, full):
                """Record `u` for the group's columns: (expert, whether the
                column's row is one of the record's, its slot, whether a row
                of the group picks the expert). `full`: the shared expert's
                unit instead."""
                idx, part, rows_of, slots = rec_at(u)
                at = first + fx.min(col, fx.Int32(count - 1))
                rank = bits(rows_of & ((fx.Int32(1) << at) - 1))
                rpart = (rank >= REC).select(fx.Int32(1), fx.Int32(0)) + (
                    rank >= 2 * REC
                ).select(fx.Int32(1), fx.Int32(0))
                mine = (((rows_of >> at) & 1) != 0) & (rpart == part)
                slot = ((slots >> ((rank - rpart * REC) * 3)) & 7) + 1
                here = ((rows_of >> first) & ((1 << count) - 1)) != 0
                return (
                    idx * WAVES + _uniform(wave),
                    (col < count) & (full | mine),
                    full.select(fx.Int32(0), slot),
                    full | here,
                )

            def dn_issue(i):
                """The loads of this wave's unit `i`; a unit past the
                wave's last, or of no row of the group, reads nothing."""
                at, is_sh = dn_unit(i)
                if const_expr(ONE):
                    e_id, _, _, here = dn_rec(at, is_sh)
                    wb = rsrc_if(
                        (i < n_it) & here,
                        is_sh.select(w_sh_dn, w_dn + fx.Int64(e_id) * fx.Int64(DN_W)),
                        DN_W,
                    )
                    sb = rsrc_if(
                        (i < n_it) & here,
                        is_sh.select(s_sh_dn, s_dn + fx.Int64(e_id) * fx.Int64(DN_S)),
                        DN_S,
                    )
                else:
                    e_id, _, _ = unit_at(at, is_sh, col, count)
                    wb = rsrc_if(
                        i < n_it,
                        is_sh.select(w_sh_dn, w_dn + fx.Int64(e_id) * fx.Int64(DN_W)),
                        DN_W,
                    )
                    sb = rsrc_if(
                        i < n_it,
                        is_sh.select(s_sh_dn, s_dn + fx.Int64(e_id) * fx.Int64(DN_S)),
                        DN_S,
                    )
                held = []
                for kc in range_constexpr(NBLK):
                    held += expert_tile(
                        wb, sb, t, kc, expert_inter, (t // 8) * NBLK + kc, lane
                    )
                return held

            # the wave's first units are in flight while the mid is staged
            held, ahead = dn_issue(fx.Int32(0)), dn_issue(fx.Int32(1))
            # the group's FP8 mid: the routed slots -> LDS words (j * 8 +
            # slot - 1) * MQW .., the shared expert's -> red words j * MQW
            # .., the blocks' scales -> misc words 8 + (j * 9 + slot) * NBLK
            sh_loads = (count * SH_PAIRS + THREADS - 1) // THREADS
            specs = []
            for j in range_constexpr(count):
                for i in range_constexpr(rt_loads):
                    f = tid
                    if const_expr(RT_PAIRS != THREADS):
                        f = fx.min(tid + i * THREADS, RT_PAIRS - 1)
                    specs.append(
                        (
                            mb("midq"),
                            ((first + j) * MOE_SLOTS + 1) * MQW + 2 * f,
                            2,
                        )
                    )
            for i in range_constexpr(sh_loads):
                f = fx.min(tid + i * THREADS, count * SH_PAIRS - 1)
                specs.append(
                    (
                        mb("midq"),
                        (first + f // SH_PAIRS) * MOE_SLOTS * MQW + 2 * (f % SH_PAIRS),
                        2,
                    )
                )
            fs = fx.min(tid, count * MOE_SLOTS * NBLK - 1)
            specs.append((mb("midqs"), first * MOE_SLOTS * NBLK + fs, 1))
            got = poll(specs)
            for j in range_constexpr(count):
                for i in range_constexpr(rt_loads):
                    f = tid + i * THREADS
                    v = got[j * rt_loads + i]
                    if const_expr(RT_PAIRS == THREADS):
                        for e in range_constexpr(2):
                            lds_st(
                                xs,
                                j * TOP_K * MQW + 2 * f + e,
                                v[e].bitcast(fx.Float32),
                            )
                    else:
                        if f < RT_PAIRS:
                            for e in range_constexpr(2):
                                lds_st(
                                    xs,
                                    j * TOP_K * MQW + 2 * f + e,
                                    v[e].bitcast(fx.Float32),
                                )
            for i in range_constexpr(sh_loads):
                f = tid + i * THREADS
                if f < count * SH_PAIRS:
                    for e in range_constexpr(2):
                        lds_st(
                            red,
                            2 * f + e,
                            got[count * rt_loads + i][e].bitcast(fx.Float32),
                        )
            if tid < count * MOE_SLOTS * NBLK:
                lds_st(
                    misc,
                    8 + tid,
                    got[count * rt_loads + sh_loads][0].bitcast(fx.Float32),
                )
            gpu.barrier()

            def dn_sum(acc, held, is_sh, picked, slot):
                """`acc` and a unit's products with its rows' FP8 mid."""
                pair = row * MOE_SLOTS + slot
                b_word = is_sh.select(
                    RED_OFF + row * MQW, (row * TOP_K + slot - 1) * MQW
                )
                wk = lds_ld(dnw, first * MOE_SLOTS + pair)
                # as the narrow down stage: a K block's product times
                # (route weight x weight scale x mid scale), block by block
                return mma_units(
                    acc,
                    [
                        (
                            "f8f8",
                            held[3 * kc : 3 * kc + 2],
                            (
                                picked,
                                wk
                                * held[3 * kc + 2]
                                * lds_ld(misc, 8 + pair * NBLK + kc),
                            ),
                            b_word + kc * 32,
                        )
                        for kc in range(NBLK)
                    ],
                )

            acc = [fx.Float32(0.0) for _ in range(4)]
            # DN_UNROLL units a turn of the loop, each a block of its own (loads
            # asked for across the loop's back edge are waited for at once, and
            # inside one block the compiler sinks them to their use): the next
            # two units' weights stay in flight while a unit is summed
            for j in range(fx.Int32(0), (n_it + (DN_UNROLL - 1)) // DN_UNROLL, 1):
                j = fx.Int32(j)
                for u in range_constexpr(DN_UNROLL):
                    i = j * DN_UNROLL + u
                    later = dn_issue(i + 2)
                    if const_expr(ONE):
                        # names of its own: the other arm assigns its names
                        # inside its runtime `if` only
                        rec_u, sh_u = dn_unit(i)
                        _, picked_u, slot_u, here_u = dn_rec(rec_u, sh_u)
                        # a record of no row of the group is passed over
                        if (i < n_it) & here_u:
                            acc = dn_sum(acc, held, sh_u, picked_u, slot_u)
                    else:
                        if i < n_it:
                            at, is_sh = dn_unit(i)
                            _, picked, slot = unit_at(at, is_sh, col, count)
                            acc = dn_sum(acc, held, is_sh, picked, slot)
                    held, ahead = ahead, later
            # every wave is done with the staged mid (red held the shared
            # expert's): the waves' tiles, then a row's sum in wave order
            gpu.barrier()
            fx.ptr_store(
                fx.Vector.from_elements(acc, fx.Float32),
                red + (wave * 64 + lane) * 4,
            )
            gpu.barrier()
            if tid < count * DN_TILE:
                n = tid // DN_TILE
                rl = tid % DN_TILE
                y = fx.Float32(0.0)
                for w in range_constexpr(WAVES):
                    y = y + lds_ld(red, (w * 64 + n + 16 * (rl // 4)) * 4 + rl % 4)
                lds_st(outs, (first + n) * DN_TILE + rl, y)
            gpu.barrier()
        peer_reduce("ffn", t, store_x, DN_TILE)
        gpu.barrier()
