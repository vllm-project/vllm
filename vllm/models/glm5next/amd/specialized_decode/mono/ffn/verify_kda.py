# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: B023, SIM102
# Adapted from the stage closures of kernel.py in this package.

"""The KDA attention half of a wide launch of the Flash layer kernel (an MTP
verify step, `tpr` rows a request, with block-FP8 experts): the projections of
`kernel.py` with the step's rows in groups (`verify_rows`) and its recurrence
with every row's inputs in LDS before the walk, around the seam and the gate
of `verify_seam`. Traced inside the kernel body, which hands the stages the
names they use from there (`c`)."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import T

from vllm.models.glm5next.amd.specialized_decode.mono.config import (
    HIDDEN,
    KDA_DIM,
    KDA_LOWER_BOUND,
    L2_EPS,
    O_NORM_EPS,
)
from vllm.models.glm5next.amd.specialized_decode.mono.ffn.layout import (
    FGB_TILE,
    IN_TILE,
    in_task_tiles,
)
from vllm.models.glm5next.amd.specialized_decode.mono.ffn.verify_layout import (
    row_groups,
)
from vllm.models.glm5next.amd.specialized_decode.mono.ffn.verify_rows import (
    oproj,
    row_of,
    rows_at_once,
    stage_rows,
)
from vllm.models.glm5next.amd.specialized_decode.mono.layout import (
    BLOCKS,
    THREADS,
    WAVES,
)
from vllm.models.glm5next.amd.specialized_decode.mono.ops import exp as _exp
from vllm.models.glm5next.amd.specialized_decode.mono.ops import mfma_bf16, traced
from vllm.models.glm5next.amd.specialized_decode.mono.ops import rsq as _rsq
from vllm.models.glm5next.amd.specialized_decode.mono.ops import rsrc as _rsrc
from vllm.models.glm5next.amd.specialized_decode.mono.ops import uniform as _uniform
from vllm.models.glm5next.amd.specialized_decode.mono.ops import xred as _xred

# the kernel-body names these stages take from `c`
KDA_NAMES = (
    "CONV_TAPS H KPL KSPLIT LANE_OFFS LPV N_IN P S VS W X_WORDS a_log bf16_pair "
    "bf16_round conv_at conv_state conv_stride conv_w div dt_bias get2_many "
    "getf_many lane ld_bf16 ld_f32 lds_ld lds_st mb misc mma_units n_sel poll put "
    "rec_state rec_stride reduce_rows run_gate run_seam sigmoid stamp start "
    "state_idx tid tpr unit_rm w_fb w_gb w_in w_on wave wave_sum xs"
)
KD = KDA_DIM
XW = HIDDEN // 2
IN_CPW = HIDDEN // 64 // WAVES


@traced
def inproj(c):
    """The merged q | k | v | beta | f_a | g_a projection: one task `TILES`
    16-row tiles of this rank's row-major bf16 weight, their units all issued
    before the rows arrive. A tile's sums are those of a task of its own.
    A step of more rows than X holds takes them 16 at a time (an MFMA's columns)
    from their mailbox as the B operands: the products and their order are those
    of the rows staged in X."""
    S, N_IN, FRONT_ROWS = c["S"], c["N_IN"], rows_at_once(c, HIDDEN)
    DIRECT = S > FRONT_ROWS
    TILES = in_task_tiles(c["W"], True)
    lane, wave, w_in, poll = c["lane"], c["wave"], c["w_in"], c["poll"]
    mb, put, stamp, start = c["mb"], c["put"], c["stamp"], c["start"]
    n_sel, unit_rm, bf16_round = c["n_sel"], c["unit_rm"], c["bf16_round"]
    mma_units, reduce_rows = c["mma_units"], c["reduce_rows"]
    r_w = _rsrc(w_in)
    TASK_ROWS = TILES * IN_TILE
    for t in range(start("inproj"), (N_IN + TASK_ROWS - 1) // TASK_ROWS, BLOCKS):
        t = fx.Int32(t)
        stamp("inproj")
        units = [
            [
                unit_rm(
                    r_w,
                    t * TASK_ROWS + i * IN_TILE,
                    wave * IN_CPW + kb,
                    HIDDEN,
                    N_IN,
                    n_sel(FRONT_ROWS) * XW + (wave * IN_CPW + kb) * 32,
                )
                for kb in range(IN_CPW)
            ]
            for i in range(TILES)
        ]
        groups = row_groups(S, 16 if DIRECT else FRONT_ROWS)
        for gi in range_constexpr(len(groups)):
            first, count = groups[gi]
            if const_expr(DIRECT):
                # a lane's column is a row of the group; its 8 K of an MFMA are 4
                # pairs of the row in the mailbox
                at = (
                    row_of(first, n_sel(count)) * XW
                    + wave * IN_CPW * 32
                    + (lane // 16) * 4
                )
                sums = [[fx.Float32(0.0) for _ in range(4)] for _ in range(TILES)]
                for kb in range_constexpr(IN_CPW):
                    got = poll(
                        [
                            (mb("a_in"), at + kb * 32 + sp * 16 + 2 * h, 2)
                            for sp in range(2)
                            for h in range(2)
                        ]
                    )
                    for i in range_constexpr(TILES):
                        part = fx.Vector.filled(4, 0.0, fx.Float32)
                        for sp in range_constexpr(2):
                            b = fx.Vector.from_elements(
                                got[2 * sp] + got[2 * sp + 1], fx.Int32
                            ).bitcast(fx.BFloat16)
                            part = mfma_bf16(
                                units[i][kb][1][sp].bitcast(fx.BFloat16), b, part
                            )
                        sums[i] = [sums[i][e] + part[e] for e in range(4)]
            else:
                stage_rows(c, mb("a_in"), HIDDEN, first, count)
                gpu.barrier()
            for i in range_constexpr(TILES):
                row0 = t * TASK_ROWS + i * IN_TILE

                def emit(rl, n, v):
                    row = row0 + rl
                    if row < N_IN:
                        put(mb("proj"), row_of(first, n) * N_IN + row, bf16_round(v))

                if const_expr(DIRECT):
                    acc = sums[i]
                else:
                    acc = mma_units([fx.Float32(0.0) for _ in range(4)], units[i])
                reduce_rows(1, acc, emit, count)
                # the next tile's sums, or the next rows, overwrite these
                gpu.barrier()


@traced
def fgb(c):
    """f_b / g_b, the per-channel decay and output gates: one task 128 rows (a
    16-row tile a wave, K = 128) of either."""
    S, P, N_IN = c["S"], c["P"], c["N_IN"]
    tid, lane, wave, xs = c["tid"], c["lane"], c["wave"], c["xs"]
    w_fb, w_gb = c["w_fb"], c["w_gb"]
    mb, put, stamp, start = c["mb"], c["put"], c["stamp"], c["start"]
    lds_st, get2_many = c["lds_st"], c["get2_many"]
    n_sel, unit_rm, mma_units = c["n_sel"], c["unit_rm"], c["mma_units"]
    bf16_round, bf16_pair = c["bf16_round"], c["bf16_pair"]
    FA = 3 * P + c["H"]
    FGB_ROWS = min(S, THREADS // (KD // 2))
    for t in range(start("fgb"), 2 * P // FGB_TILE, BLOCKS):
        t = fx.Int32(t)
        stamp("fgb")
        half = t >= P // FGB_TILE
        src = FA + half.select(fx.Int32(KD), fx.Int32(0))
        # FGB_ROWS rows at a time (a thread stages a row's gate pair); the
        # task's weights stay in registers for the later groups
        groups = row_groups(S, FGB_ROWS)
        for gi in range_constexpr(len(groups)):
            first, count = groups[gi]
            if tid < count * KD // 2:
                n = tid // (KD // 2)
                w = tid % (KD // 2)
                row = n
                if const_expr(first > 0):
                    row = first + n
                v0, v1 = get2_many([(mb("proj"), row * N_IN + src + 2 * w)])[0]
                lds_st(xs, n * (KD // 2) + w, bf16_pair(v0, v1))
            gpu.barrier()
            if const_expr(gi == 0):
                row0 = t * FGB_TILE + wave * 16
                r_w = _rsrc(half.select(w_gb, w_fb))
                lr = row0 - half.select(fx.Int32(P), fx.Int32(0))
                units = [
                    unit_rm(
                        r_w,
                        lr,
                        kc,
                        KD,
                        P,
                        n_sel(FGB_ROWS) * (KD // 2) + kc * 32,
                    )
                    for kc in range(KD // 64)
                ]
            acc = mma_units([fx.Float32(0.0) for _ in range(4)], units)
            # C[r][n] sits in lane n + 16 (r // 4), element r % 4
            if lane % 16 < count:
                col = lane % 16
                if const_expr(first > 0):
                    col = first + lane % 16
                for e in range_constexpr(4):
                    put(
                        mb("gates"),
                        col * 2 * P + row0 + 4 * (lane // 16) + e,
                        bf16_round(acc[e]),
                    )
            gpu.barrier()


@traced
def recurrence(c):
    """The short conv, the gated delta rule and the gated RMSNorm of a request's
    rows, one task a (request, head, part of the head's value rows): the kernel
    body's verify-step recurrence with what a row takes from the earlier stages
    in LDS before the walk, a row its own words. The conv and the norms are done
    while the gates are still on their way; the walk is a row's chain and a
    barrier. Every value is computed as the kernel body computes it."""
    S, tpr, H, P, N_IN = (c[n] for n in ("S", "tpr", "H", "P", "N_IN"))
    KSPLIT, VS, LPV, KPL = (c[n] for n in ("KSPLIT", "VS", "LPV", "KPL"))
    LANE_OFFS, TAPS, conv_at = c["LANE_OFFS"], c["CONV_TAPS"], c["conv_at"]
    tid, lane, wave, xs, misc = (c[n] for n in ("tid", "lane", "wave", "xs", "misc"))
    mb, put, stamp, start = (c[n] for n in ("mb", "put", "stamp", "start"))
    getf_many, get2_many, wave_sum = c["getf_many"], c["get2_many"], c["wave_sum"]
    ld_bf16, ld_f32, lds_ld, lds_st = (
        c[n] for n in ("ld_bf16", "ld_f32", "lds_ld", "lds_st")
    )
    bf16_round, bf16_pair, div, sigmoid = (
        c[n] for n in ("bf16_round", "bf16_pair", "div", "sigmoid")
    )
    r_cw, r_a_log, r_dtb, r_won, r_idx = (
        _rsrc(c[n]) for n in ("conv_w", "a_log", "dt_bias", "w_on", "state_idx")
    )
    # a row's words of X (q, k, v after the conv, then its k's decays) and of
    # misc (beta, 1 / |q|, 1 / |k|, its state slot)
    ROW, QO, KO, VO, DO = 4 * KD, 0, KD, 2 * KD, 3 * KD
    MR = 4
    assert KSPLIT > 1 and tpr * ROW <= c["X_WORDS"] and tpr * MR <= 64

    def row_idx(row):
        return fx.Int32(bo.buffer_load(r_idx, row, vec_width=1, dtype=T.i32))

    def norm_out(h, s, e0, ov, gv):
        """Gated RMSNorm of row `s`'s head `h` outputs, two a lane of one wave
        (values `e0`, `e0 + 1`) -> o_in."""
        (o0, o1), (g0, g1) = ov, gv
        rstd = _rsq(wave_sum(o0 * o0 + o1 * o1) * (1.0 / KD) + O_NORM_EPS)
        y0 = o0 * rstd * ld_f32(r_won, e0) * sigmoid(g0)
        y1 = o1 * rstd * ld_f32(r_won, e0 + 1) * sigmoid(g1)
        put(mb("o_in"), (s * P + h * KD + e0) // 2, bf16_pair(y0, y1))

    for t in range(start("kda"), (S // tpr) * H * KSPLIT, BLOCKS):
        t = fx.Int32(t)
        stamp("kda")
        th, sp = t // KSPLIT, t % KSPLIT
        s0 = (th // H) * tpr
        h = th % H
        # the window starts at the request's last accepted token: column
        # (accepted - 1) of the conv state, recurrent slot of that row
        acc_n = _uniform(row_idx(S + th // H))
        off = fx.min(fx.max(acc_n - 1, fx.Int32(0)), fx.Int32(tpr - 1))
        cidx = _uniform(row_idx(s0))
        cvalid = cidx > 0
        r_cs = _rsrc(
            c["conv_state"]
            + fx.Int64(fx.max(cidx, fx.Int32(0))) * c["conv_stride"] * fx.Int64(2)
        )
        # every thread loads (the last conv channel past 3 * KD) so the window
        # values exist outside the stores' branches
        tc = fx.min(tid, fx.Int32(3 * KD - 1))
        ch = (tc // KD) * P + h * KD + tc % KD
        win = [ld_bf16(r_cs, conv_at(ch, off + j)) for j in range(3)]
        keep = [win[1], win[2]]
        cw = [ld_f32(r_cw, ch * TAPS + j) for j in range(TAPS)]
        amp = _exp(ld_f32(r_a_log, h))
        vr = sp * VS + tid // LPV
        # the LPV lanes of a v row own interleaved 4-wide k chunks, so their
        # 16-byte stores cover 16 LPV contiguous bytes of the row
        k0 = (tid % LPV) * 4

        def kof(i):
            return k0 + 4 * LPV * (i // 4) + i % 4

        rd = fx.Int64(fx.max(_uniform(row_idx(s0 + off)), fx.Int32(0)))
        r_rd = _rsrc(
            c["rec_state"]
            + (rd * c["rec_stride"] + fx.Int64(h * KD * KD)) * fx.Int64(4)
        )
        hv = []
        for q in range_constexpr(KPL // 4):
            w4 = fx.Vector(
                bo.buffer_load(
                    r_rd, vr * KD + k0 + 4 * LPV * q, vec_width=4, dtype=T.f32
                )
            )
            hv += [w4[e] for e in range(4)]
        slot = [row_idx(s0 + j) for j in range(tpr)]
        # what the rows take from the in-projection: the conv of every row, its
        # beta; its state slot goes to LDS with them
        pre = getf_many(
            [(mb("proj"), (s0 + j) * N_IN + ch) for j in range(tpr)]
            + [(mb("proj"), (s0 + j) * N_IN + 3 * P + h) for j in range(tpr)]
        )
        xin = []
        for j in range_constexpr(tpr):
            x = pre[j]
            a = cw[TAPS - 1] * x
            for i in range_constexpr(TAPS - 1):
                a = a + cw[i] * win[i]
            act = bf16_round(div(a, 1.0 + _exp(-a)))
            if tid < 3 * KD:
                lds_st(xs, j * ROW + tid, act)
            win = [win[1], win[2], x]
            xin.append(x)
            if tid == 0:
                lds_st(misc, j * MR, sigmoid(pre[tpr + j]))
                lds_st(misc, j * MR + 3, slot[j].bitcast(fx.Float32))
        gpu.barrier()
        # the rows' q and k norms, a wave each: its sum over the wave's lanes
        for n0 in range_constexpr(0, 2 * tpr, WAVES):
            if n0 + wave < 2 * tpr:
                nj = (n0 + wave) // 2
                nq = (n0 + wave) % 2 == 0
                na = nj * ROW + nq.select(fx.Int32(QO), fx.Int32(KO)) + lane
                a0, a1 = lds_ld(xs, na), lds_ld(xs, na + 64)
                rn = _rsq(wave_sum(a0 * a0 + a1 * a1) + L2_EPS)
                if lane == 0:
                    lds_st(
                        misc,
                        nj * MR + nq.select(fx.Int32(1), fx.Int32(2)),
                        nq.select(rn * (KD**-0.5), rn),
                    )
        gpu.barrier()
        # the rows' decays, a k a thread and pass: f_b's dt bias, then its gates
        dn = [
            fx.min(i * THREADS + tid, fx.Int32(tpr * KD - 1))
            for i in range(-(-tpr * KD // THREADS))
        ]
        dtb = [ld_f32(r_dtb, h * KD + n % KD) for n in dn]
        gs = getf_many(
            [(mb("gates"), (s0 + n // KD) * 2 * P + h * KD + n % KD) for n in dn]
        )
        for n, b, g in zip(dn, dtb, gs):
            dec = _exp(div(KDA_LOWER_BOUND, 1.0 + _exp(-(amp * (g + b)))))
            lds_st(xs, (n // KD) * ROW + DO + n % KD, dec)
        gpu.barrier()
        for j in range_constexpr(tpr):
            s = s0 + j
            idx = _uniform(lds_ld(misc, j * MR + 3).bitcast(fx.Int32))
            valid = idx > 0
            beta, rq, rk = (lds_ld(misc, j * MR + i) for i in range(3))
            kk = [lds_ld(xs, j * ROW + KO + kof(i)) * rk for i in range(KPL)]
            dot = fx.Float32(0.0)
            for i in range_constexpr(KPL):
                hv[i] = hv[i] * lds_ld(xs, j * ROW + DO + kof(i))
                dot = dot + hv[i] * kk[i]
            for o_ in LANE_OFFS:
                dot = _xred(dot, o_, lambda a_, b_: a_ + b_)
            vn = beta * (lds_ld(xs, j * ROW + VO + vr) - dot)
            o = fx.Float32(0.0)
            for i in range_constexpr(KPL):
                hv[i] = hv[i] + vn * kk[i]
                o = o + hv[i] * (lds_ld(xs, j * ROW + QO + kof(i)) * rq)
            for o_ in LANE_OFFS:
                o = _xred(o, o_, lambda a_, b_: a_ + b_)
            if valid:
                r_rs = _rsrc(
                    c["rec_state"]
                    + (fx.Int64(idx) * c["rec_stride"] + fx.Int64(h * KD * KD))
                    * fx.Int64(4)
                )
                for q in range_constexpr(KPL // 4):
                    bo.buffer_store(
                        fx.Vector.from_elements(hv[4 * q : 4 * q + 4], fx.Float32),
                        r_rs,
                        vr * KD + k0 + 4 * LPV * q,
                    )
            o = valid.select(bf16_round(o), fx.Float32(0.0))
            if tid % LPV == 0:
                # the norm spans the head's other value rows
                put(mb("o_kda"), s * P + h * KD + vr, o)
            # the next row's LDS reads are not issued before this barrier: asked
            # for all at once, the rows' words take more registers than a wave has
            gpu.barrier()
        # the head's first task gathers every row from all KSPLIT tasks (one wait
        # a request, a wave a row) for the norm
        if sp == 0:
            if wave < tpr:
                sr = s0 + wave
                er = 2 * lane
                ov, gv = get2_many(
                    [
                        (mb("o_kda"), sr * P + h * KD + er),
                        (mb("gates"), sr * 2 * P + P + h * KD + er),
                    ]
                )
                norm_out(h, sr, er, ov, gv)
            gpu.barrier()
        # the others read the window before posting any output, so the first task
        # may now rewrite it: the two newest history columns, then every row's
        # input (vLLM keeps the drafts until acceptance is known)
        cvalid = cvalid & (sp == 0)
        if cvalid:
            if tid < 3 * KD:
                for j, v in enumerate(keep + xin):
                    bo.buffer_store(fx.Float32(v).to(fx.BFloat16), r_cs, conv_at(ch, j))


def attention(c, r_wo):
    """The attention half: seam, gate, projections, recurrence, then the o_proj
    of its output from the weight buffer `r_wo`."""
    P, unit_rm, n_sel = c["P"], c["unit_rm"], c["n_sel"]
    cpw = P // 64 // WAVES
    rows = rows_at_once(c, P)
    c["run_seam"]("aseam", "attn")
    c["run_gate"]("agate", "attn")
    inproj(c)
    fgb(c)
    recurrence(c)
    oproj(
        c,
        lambda row0, kc: unit_rm(
            r_wo, row0, kc, P, HIDDEN, n_sel(rows) * (P // 2) + kc * 32
        ),
        P,
        cpw,
        min(4, cpw),
    )
