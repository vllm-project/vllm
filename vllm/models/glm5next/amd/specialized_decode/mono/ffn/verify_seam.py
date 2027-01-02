# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from the stage closures of kernel.py in this package.

"""The seam and the mHC gate of a wide launch of the Flash layer kernel (an MTP
verify step, `tpr` rows a request, with block-FP8 experts): the kernel body's
stages with less of a row's path on one CTA. A seam task is a 32-column tile
of half the step's rows, every CTA one task; the gate sends a row's layer
input before its Sinkhorn, whose `comb` only the next seam reads. Every value
is the kernel body's. Traced inside the kernel body of `kernel.py`, which
hands the stages the names they use from there (`c`)."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import T

from vllm.models.glm5next.amd.specialized_decode.mono.config import (
    EPS,
    HC_EPS,
    HC_MULT,
    HC_POST_MULT,
    HIDDEN,
    SINKHORN_ITERS,
)
from vllm.models.glm5next.amd.specialized_decode.mono.ffn.layout import (
    N_MIX,
    N_ROW_TILES,
    PMIX,
    seam_parts,
)
from vllm.models.glm5next.amd.specialized_decode.mono.layout import (
    BLOCKS,
    CM_SYS,
    ROW_TILE,
    THREADS,
)
from vllm.models.glm5next.amd.specialized_decode.mono.ops import exp as _exp
from vllm.models.glm5next.amd.specialized_decode.mono.ops import rcp as _rcp
from vllm.models.glm5next.amd.specialized_decode.mono.ops import rsq as _rsq
from vllm.models.glm5next.amd.specialized_decode.mono.ops import rsrc as _rsrc
from vllm.models.glm5next.amd.specialized_decode.mono.ops import traced
from vllm.models.glm5next.amd.specialized_decode.mono.ops import xshfl as _xshfl

# the kernel-body names these stages take from `c`
SEAM_NAMES = (
    "S SY W attn_part bf16_pair bf16_round bf2_f32 block_sum comb_in comb_out div "
    "g_in g_norm get getf_many hc_a_base hc_a_fn hc_a_scale hc_base hc_fn hc_scale "
    "lane ld_bf16 ld_f32 ld_pair lds_ld lds_st mb misc peer_dst peer_slot poll "
    "post_in post_out put rank red res_in res_out sigmoid stamp start sym tag tid "
    "wave xs"
)
MIX_A = HC_MULT * (1 + HC_MULT)
# the gate: partial sums of a mix, the seam tiles of one, a thread's values of a row
NP = 16
TPP = N_ROW_TILES // NP
CPT = HIDDEN // THREADS


@traced
def seam(c, stage, mode):
    """Attention TP reduce + mHC post -> R' and the partial mixes of one
    32-column tile for one part of the step's rows (`seam_parts`): `mode` "ffn"
    (vLLM's attention partials), "attn" (the previous layer's output,
    attention-side mHC) or "ffn_own" (this launch's o_proj partials, R / post /
    comb from its attention-side mHC)."""
    S, W, SY, rank = c["S"], c["W"], c["SY"], c["rank"]
    tid, lane, wave, xs, misc = c["tid"], c["lane"], c["wave"], c["xs"], c["misc"]
    mb, put, poll, get, getf_many = (
        c[n] for n in ("mb", "put", "poll", "get", "getf_many")
    )
    lds_ld, lds_st, ld_f32, ld_pair = (
        c[n] for n in ("lds_ld", "lds_st", "ld_f32", "ld_pair")
    )
    bf16_round, bf16_pair, bf2_f32 = c["bf16_round"], c["bf16_pair"], c["bf2_f32"]
    stamp, start, tag = c["stamp"], c["start"], c["tag"]
    r_attn = _rsrc(c["attn_part"])
    r_res = _rsrc(c["res_in"])
    r_fn = _rsrc(c["hc_a_fn" if mode == "attn" else "hc_fn"])
    r_post = _rsrc(c["post_in"])
    r_comb = _rsrc(c["comb_in"])
    rnew = mb("rnew_a" if mode == "attn" else "rnew")
    pmix = mb("pmix_a" if mode == "attn" else "pmix")
    # a task's rows r0 .. r0 + R - 1 in X: x, R', then R of an own attention
    PARTS = seam_parts(S, True)
    R = S // PARTS
    XA = 0
    RN = R * ROW_TILE
    RA = RN + R * HC_MULT * ROW_TILE
    NPAIR = R * ROW_TILE // 2

    def own_r(q, r0, col0):
        """R of one (row, stream, column pair) of an own attention -> X."""
        sj = q // (ROW_TILE // 2)
        cc = (q % (ROW_TILE // 2)) * 2
        a0, a1 = bf2_f32(
            get(mb("rnew_a"), ((r0 * HC_MULT + sj) * HIDDEN + col0 + cc) // 2)
        )
        lds_st(xs, RA + sj * ROW_TILE + cc, a0)
        lds_st(xs, RA + sj * ROW_TILE + cc + 1, a1)

    def post(item, r0, col0):
        """R'[j] of one (row, stream, column pair)."""
        s = item // (HC_MULT * (ROW_TILE // 2))
        j = (item // (ROW_TILE // 2)) % HC_MULT
        cc = (item % (ROW_TILE // 2)) * 2
        row = r0 + s
        if const_expr(mode == "ffn_own"):
            pj = lds_ld(misc, s * MIX_A + j)
        else:
            pj = ld_f32(r_post, row * HC_MULT + j)
        acc0 = fx.Float32(0.0)
        acc1 = fx.Float32(0.0)
        for i in range_constexpr(HC_MULT):
            if const_expr(mode == "ffn_own"):
                cij = lds_ld(misc, s * MIX_A + HC_MULT + i * HC_MULT + j)
                ra = RA + (s * HC_MULT + i) * ROW_TILE + cc
                x0, x1 = lds_ld(xs, ra), lds_ld(xs, ra + 1)
            else:
                cij = ld_f32(r_comb, (row * HC_MULT + i) * HC_MULT + j)
                x0, x1 = ld_pair(r_res, (row * HC_MULT + i) * HIDDEN + col0 + cc)
            acc0 = acc0 + cij * x0
            acc1 = acc1 + cij * x1
        n0 = bf16_round(acc0 + pj * lds_ld(xs, XA + s * ROW_TILE + cc))
        n1 = bf16_round(acc1 + pj * lds_ld(xs, XA + s * ROW_TILE + cc + 1))
        elem = (row * HC_MULT + j) * HIDDEN + col0 + cc
        if const_expr(mode != "attn"):
            bo.buffer_store(
                fx.Vector.from_elements([n0, n1], fx.Float32).to(fx.BFloat16),
                _rsrc(c["res_out"]),
                elem,
            )
        put(rnew, elem // 2, bf16_pair(n0, n1))
        lds_st(xs, RN + (s * HC_MULT + j) * ROW_TILE + cc, n0)
        lds_st(xs, RN + (s * HC_MULT + j) * ROW_TILE + cc + 1, n1)

    def mix(item, r0, col0):
        """The tile's share of one of a row's mix projections (fn . R'), or of
        its sum(R'^2)."""
        s = item // PMIX
        k = item % PMIX
        is_mix = k < N_MIX
        krow = fx.min(k, N_MIX - 1) * (HC_MULT * HIDDEN)
        acc = fx.Float32(0.0)
        for j in range_constexpr(HC_MULT):
            for c4 in range_constexpr(0, ROW_TILE, 4):
                w = fx.Vector(
                    bo.buffer_load(
                        r_fn, krow + j * HIDDEN + col0 + c4, vec_width=4, dtype=T.f32
                    )
                )
                for e in range_constexpr(4):
                    v = lds_ld(xs, RN + (s * HC_MULT + j) * ROW_TILE + c4 + e)
                    acc = acc + v * is_mix.select(w[e], v)
        put(pmix, ((r0 + s) * N_ROW_TILES + col0 // ROW_TILE) * PMIX + k, acc)

    for tt in range(start(stage), PARTS * N_ROW_TILES, BLOCKS):
        tt = fx.Int32(tt)
        stamp(stage)
        r0 = (tt // N_ROW_TILES) * R
        col0 = (tt % N_ROW_TILES) * ROW_TILE
        attn_base = fx.Int64(SY["attn"]) + fx.Int64(c["peer_slot"]) * fx.Int64(
            SY["_part_stride"]
        )
        if const_expr(mode == "ffn" and W > 1):
            if wave < W:
                for batch in range_constexpr((NPAIR + 63) // 64):
                    pair = lane + batch * 64
                    if pair < NPAIR:
                        si = r0 + pair // (ROW_TILE // 2)
                        ci = (pair % (ROW_TILE // 2)) * 2
                        word = fx.Int32(
                            bo.buffer_load(
                                r_attn,
                                (si * HIDDEN + col0 + ci) // 2,
                                vec_width=1,
                                dtype=T.i32,
                            )
                        )
                        bo.buffer_store(
                            fx.Vector.from_elements([word, tag], fx.Int32),
                            _rsrc(c["peer_dst"] + attn_base),
                            (rank * S + si) * HIDDEN + col0 + ci,
                            cache_modifier=CM_SYS,
                        )
            gpu.barrier()
        if const_expr(mode == "ffn_own"):
            NRA = R * HC_MULT * ROW_TILE // 2
            for ra_i in range_constexpr((NRA + THREADS - 1) // THREADS):
                if tid + ra_i * THREADS < NRA:
                    own_r(tid + ra_i * THREADS, r0, col0)
            if tid < R * MIX_A:
                lds_st(misc, tid, getf_many([(mb("mix_a"), r0 * MIX_A + tid)])[0])
        if tid < NPAIR:
            s = tid // (ROW_TILE // 2)
            cc = (tid % (ROW_TILE // 2)) * 2
            if const_expr(mode == "attn" or (mode == "ffn" and W == 1)):
                v0, v1 = ld_pair(r_attn, (r0 + s) * HIDDEN + col0 + cc)
            else:
                got = poll(
                    [
                        (
                            c["sym"] + attn_base,
                            ((src * S + r0 + s) * HIDDEN + col0 + cc) // 2,
                            1,
                        )
                        for src in range(W)
                    ],
                    "one-as",
                )
                v0 = fx.Float32(0.0)
                v1 = fx.Float32(0.0)
                for src in range_constexpr(W):
                    a0, a1 = bf2_f32(got[src][0])
                    v0 = v0 + a0
                    v1 = v1 + a1
                v0, v1 = bf16_round(v0), bf16_round(v1)
            lds_st(xs, XA + s * ROW_TILE + cc, v0)
            lds_st(xs, XA + s * ROW_TILE + cc + 1, v1)
        gpu.barrier()
        RN_ITEMS = R * HC_MULT * (ROW_TILE // 2)
        for rn_i in range_constexpr((RN_ITEMS + THREADS - 1) // THREADS):
            if tid + rn_i * THREADS < RN_ITEMS:
                post(tid + rn_i * THREADS, r0, col0)
        gpu.barrier()
        for pm_i in range_constexpr((R * PMIX + THREADS - 1) // THREADS):
            if tid + pm_i * THREADS < R * PMIX:
                mix(tid + pm_i * THREADS, r0, col0)
        gpu.barrier()


def group_sum(v, stride):
    """Sum over the 4 lanes `stride` apart in this lane's group, the same
    rounding on each."""
    v = v + _xshfl(v, stride)
    return v + _xshfl(v, 2 * stride)


@traced
def gate(c, stage, mode):
    """One CTA a row: the seam tiles' mixes -> pre / post / comb and the row's
    layer input. `mode` "attn" writes post / comb to mailbox `mix_a` and the
    input to `a_in`; "ffn" writes them out and the input to `a`. The tile
    partials are summed in the kernel body's order; wave 0 runs the Sinkhorn
    after the input has left."""
    attn = mode == "attn"
    S, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    misc, red = c["misc"], c["red"]
    mb, poll, put, stamp, start = (
        c[n] for n in ("mb", "poll", "put", "stamp", "start")
    )
    lds_ld, lds_st, ld_f32, ld_bf16 = (
        c[n] for n in ("lds_ld", "lds_st", "ld_f32", "ld_bf16")
    )
    sigmoid, div, block_sum = c["sigmoid"], c["div"], c["block_sum"]
    bf16_round, bf16_pair, bf2_f32 = c["bf16_round"], c["bf16_pair"], c["bf2_f32"]
    r_scale = _rsrc(c["hc_a_scale" if attn else "hc_scale"])
    r_base = _rsrc(c["hc_a_base" if attn else "hc_base"])
    r_g = _rsrc(c["g_in" if attn else "g_norm"])
    pmix = mb("pmix_a" if attn else "pmix")
    rnew = mb("rnew_a" if attn else "rnew")
    a_out = mb("a_in" if attn else "a")
    for t in range(start(stage), S, BLOCKS):
        s = fx.Int32(t)
        stamp(stage)
        gamma = [ld_bf16(r_g, tid * CPT + q) for q in range(CPT)]
        # this lane's scales and biases of the mixes, loaded early
        q16 = lane % 16
        sc = [ld_f32(r_scale, k) for k in range(3)]
        hb = [ld_f32(r_base, o + lane % HC_MULT) for o in (0, HC_MULT)]
        hb.append(ld_f32(r_base, 2 * HC_MULT + q16))
        # one round trip for the tile partials and this row's R'
        mk = fx.min(tid // NP, PMIX - 1)
        mp = tid % NP
        got = poll(
            [
                (pmix, (s * N_ROW_TILES + mp * TPP + q) * PMIX + mk, 1)
                for q in range(TPP)
            ]
            + [
                (rnew, ((s * HC_MULT + i) * HIDDEN + tid * CPT + 4 * q) // 2, 2)
                for i in range(HC_MULT)
                for q in range(CPT // 4)
            ],
            batch=TPP + HC_MULT * (CPT // 4),
        )
        if tid < PMIX * NP:
            tot = got[0][0].bitcast(fx.Float32)
            for q in range_constexpr(1, TPP):
                tot = tot + got[q][0].bitcast(fx.Float32)
            lds_st(red, mk * NP + mp, tot)
        got = got[TPP:]
        gpu.barrier()
        if tid < PMIX:
            tot = lds_ld(red, tid * NP)
            for p in range_constexpr(1, NP):
                tot = tot + lds_ld(red, tid * NP + p)
            lds_st(misc, tid, tot)
        gpu.barrier()
        if tid < HC_MULT:
            rinv = _rsq(lds_ld(misc, N_MIX) * (1.0 / (HC_MULT * HIDDEN)) + EPS)
            pre_i = sigmoid(lds_ld(misc, lane) * rinv * sc[0] + hb[0]) + HC_EPS
            lds_st(misc, 32 + lane, pre_i)
            post_i = (
                sigmoid(lds_ld(misc, HC_MULT + lane) * rinv * sc[1] + hb[1])
                * HC_POST_MULT
            )
            if const_expr(attn):
                put(mb("mix_a"), s * MIX_A + lane, post_i)
            else:
                bo.buffer_store(post_i, _rsrc(c["post_out"]), s * HC_MULT + lane)
        gpu.barrier()
        pre = [lds_ld(misc, 32 + i) for i in range(HC_MULT)]
        li = []
        for q in range_constexpr(CPT // 4):
            for h in range_constexpr(2):
                for e in range_constexpr(2):
                    x = fx.Float32(0.0)
                    for i in range_constexpr(HC_MULT):
                        word = got[i * (CPT // 4) + q][h]
                        x = x + pre[i] * bf2_f32(word)[e]
                    li.append(bf16_round(x))
        ss = fx.Float32(0.0)
        for x in li:
            ss = ss + x * x
        rstd = _rsq(block_sum(ss) * (1.0 / HIDDEN) + EPS)
        for q in range_constexpr(CPT // 2):
            put(
                a_out,
                (s * HIDDEN + tid * CPT + 2 * q) // 2,
                bf16_pair(
                    li[2 * q] * rstd * gamma[2 * q],
                    li[2 * q + 1] * rstd * gamma[2 * q + 1],
                ),
            )
        # comb, one entry a lane of wave 0
        if wave == 0:
            rn = _rsq(lds_ld(misc, N_MIX) * (1.0 / (HC_MULT * HIDDEN)) + EPS)
            cv = lds_ld(misc, 2 * HC_MULT + q16) * rn * sc[2] + hb[2]
            mx = fx.max(cv, _xshfl(cv, 1))
            mx = fx.max(mx, _xshfl(mx, 2))
            ex = _exp(cv - mx)
            cm = div(ex, group_sum(ex, 1)) + HC_EPS
            cm = cm * _rcp(group_sum(cm, HC_MULT) + HC_EPS)
            for _ in range_constexpr(SINKHORN_ITERS - 1):
                cm = cm * _rcp(group_sum(cm, 1) + HC_EPS)
                cm = cm * _rcp(group_sum(cm, HC_MULT) + HC_EPS)
            if lane < 16:
                if const_expr(attn):
                    put(mb("mix_a"), s * MIX_A + HC_MULT + q16, cm)
                else:
                    bo.buffer_store(
                        cm, _rsrc(c["comb_out"]), s * HC_MULT * HC_MULT + q16
                    )
