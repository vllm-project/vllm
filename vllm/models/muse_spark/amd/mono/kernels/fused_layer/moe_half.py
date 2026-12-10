# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
# ruff: noqa: B007, B023, E501, F821, F841, SIM102, SIM108, SIM300
"""Phase A + MoE of the `run_full` launch (`layer.run_full`).

Phase A: the post-attention boundary (norm, gated residual), the pre-FFN norm,
the router and pooler GEMVs, the pre-expert norm, sigmoid top-8 routing and the
MXFP4 quantization of the expert input. Each rank computes its 32
pooler tiles and 32 router experts over the full K (its weights streamed into
LDS before the statistics poll) and all-gathers them through a table in the
peer buffer. MoE: the rank's W4A4 experts (gate-up, SwiGLU, down) on the 64
routes, written as 64 route rows for phase F. The LDS waits between the MoE
waves end after 200 us of spin when the rank's health word is set.
"""

import functools
import types

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.communication_ops_utils import _to_ptr_global
from aiter.ops.flydsl.kernels.kernels_common import create_llvm_ptr
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from vllm.models.muse_spark.amd.mono.kernels.dev import (
    CM_DEV,
    CM_NT,
    _xpartner,
    bf16_pair,
    hw_exp2,
    hw_rsq,
    memrealtime,
    readlane,
    traced,
    uniform,
    wave_sum,
    xred,
    xshfl,
)

from .moe import (
    DCH,
    GRID,
    IR,
    L2E,
    NR,
    OOB,
    PH,
    S13_E,
    TIMEOUT_TICKS,
    W2_E,
    W13_E,
    WAVE,
    E,
    M,
    MoEWorkspace,
    _addr,
    _rs,
    fabs,
    hw_max,
    hw_rcp,
    ld_tagged,
    mfma4,
    pow2_up,
    st_tagged,
)
from .moe_lds import (
    MAXP,
    MAXR,
    MAXU,
    NAQ,
    NS,
    NWT,
    W_POL,
    W_RED,
    acq_wg,
    lds_ld,
    lds_st,
    rel_wg,
)
from .phase_a import (
    CH,
    CHB,
    CPR,
    HLT_WORDS,
    HROW,
    IPC,
    KC,
    KW,
    MMAX,
    NW,
    PWW,
    ROWS,
    SENT32,
    STEPS_C,
    TOPK,
    A1Workspace,
    K,
    _dma,
    _waitvm,
    asm_ld4,
    bf2f,
    fma,
    fmax64,
    health_rec,
    hw_exp,
    ld_i64,
    raw_bar,
    readlane64,
    st_i64,
    tword,
    w_tag,
    w_val,
    wg_sync,
    xshfl64,
)

_addr_raw = _addr


def _addr(p):
    return p.addr() if hasattr(p, "addr") else _addr_raw(p)


A_DBG = 16
ST_SLOTS = 64  # i64 stamp slots a wave (LDS)
A_LDS = 157824
LDS_TOT = A_LDS + NWT * ST_SLOTS * 8 + 256
# MoE areas in the union (int32 offsets)
O_ETAB, O_TMT, O_FLG, O_NL, O_XA, O_XS = 0, 640, 1280, 1536, 1552, 5648
O_GP = 6672
O_AQ = O_GP + MAXU * NS * 2 * M * 16
O_ASC = O_AQ + NAQ * 16 * M * 4
O_END = O_ASC + NAQ * 16 * M
O_BM = O_END
assert O_END * 4 <= A_LDS
O_ST = A_LDS // 4
P1_AB = (
    O_ST + 32
)  # P1.12: CTA abort flag (dword; past the layer's 16-dword peer table at O_ST)


@functools.lru_cache(maxsize=64)
def make_amoe_phase(route_scale):
    ST = 3
    O_RING = 0
    O_RT = NW * ST * CHB
    O_H = O_RT + NW * CHB
    O_AB = O_H + MMAX * HROW * 2
    LDS_BYTES = O_AB + KW * 10
    assert LDS_BYTES <= A_LDS, LDS_BYTES
    E_RS, E_PB, E_SS, E_LG, E_RW, E_PN = 0, 8704, 9216, 9472, 24576, 10496
    OCM = CM_DEV
    LA = 1
    F_GU, F_PUB, F_RDY = 0, 160, 176
    # barriers inside A's body (waves 0..7), mirrored by waves 8, 9
    NBAR_A = 5 + (0) + (1)

    @traced
    def phase(
        Y: fx.Pointer,
        S: fx.Pointer,
        AL: fx.Pointer,
        BE: fx.Pointer,
        PW: fx.Pointer,
        WP: fx.Pointer,
        WR: fx.Pointer,
        EW: fx.Pointer,
        EB: fx.Pointer,
        SOUT: fx.Pointer,
        P64: fx.Pointer,
        IDS: fx.Pointer,
        TW: fx.Pointer,
        STW: fx.Pointer,
        PWB: fx.Pointer,
        TB: fx.Pointer,
        LC: fx.Pointer,
        HLT: fx.Pointer,
        DBG: fx.Pointer,
        W13: fx.Pointer,
        S13: fx.Pointer,
        W2: fx.Pointer,
        S2: fx.Pointer,
        OUT: fx.Pointer,
        H: fx.Pointer,
        IDT: fx.Pointer,
        AMX: fx.Pointer,
        XQ: fx.Pointer,
        XS: fx.Pointer,
        OVR: fx.Pointer,
        m: fx.Int32,
        buf,
        push=None,
        p5_hooks=None,
    ):
        k_tid = fx.Int32(fx.Index(fx.thread_idx.x))
        k_bid = fx.Int32(fx.Index(fx.block_idx.x))
        k_wid = uniform(k_tid // WAVE)
        ibuf = fx.recast_iter(fx.Int32, buf)
        fbuf_m = fx.recast_iter(fx.Float32, buf)
        ldm = types.SimpleNamespace(
            etab=types.SimpleNamespace(ptr=ibuf + O_ETAB),
            tmt=types.SimpleNamespace(ptr=ibuf + O_TMT),
            flg=types.SimpleNamespace(ptr=ibuf + O_FLG),
            nl=types.SimpleNamespace(ptr=ibuf + O_NL),
            xa=types.SimpleNamespace(ptr=ibuf + O_XA),
            xs=types.SimpleNamespace(ptr=ibuf + O_XS),
            gp=types.SimpleNamespace(ptr=fbuf_m + O_GP),
            aq=types.SimpleNamespace(ptr=ibuf + O_AQ),
            asc=types.SimpleNamespace(ptr=ibuf + O_ASC),
        )
        lc = fx.Int32(
            bo.buffer_load(_rs(_addr(LC), GRID * 4), k_bid, vec_width=1, is_scalar=True)
        )

        def pst(idx):
            """prof: lane 0 of the wave keeps s_memrealtime in the LDS stamp area (slot idx, i64); +64 dw past p1_pt/P1_AB."""

        pst(0)

        def a_body():
            tid = fx.Index(fx.thread_idx.x)
            tid_i = fx.Int32(tid)
            lane_i = tid_i % WAVE
            wid_i = uniform(tid_i // WAVE)
            ln = lane_i % 16
            lg = lane_i // 16
            bid_i = fx.Int32(fx.Index(fx.block_idx.x))
            m_i = fx.Int32(m)
            hlt_a = _addr(HLT)

            fbuf = fx.recast_iter(fx.Float32, buf)
            buf_i64 = fx.Int64(fx.ptrtoint(buf))
            lds_base = create_llvm_ptr(buf_i64, fx.AddressSpace.Shared)

            def lds_at(byte_off_uniform, static=0):
                p = bo.get_element_ptr(
                    lds_base,
                    rocdl.readfirstlane(T.i64, fx.Int64(byte_off_uniform).ir_value()),
                )
                return bo.get_element_ptr(p, static_byte_offset=static) if static else p

            lc = fx.Int32(
                bo.buffer_load(
                    _rs(_addr(LC), GRID * 4), bid_i, vec_width=1, is_scalar=True
                )
            )
            par = lc & 1
            tag = lc + 1
            xg = bid_i % 8
            jg = bid_i // 8
            rg = xg * 4 + jg // 8
            kr = jg % 8
            c_own = rg * 8 + kr
            if tid_i == 0:  # P1.12: the CTA's abort flag of this launch
                fx.ptr_store(fx.Int32(0), ibuf + P1_AB)
            p1_pt, p1_rk, _p1_frs, p1_off = push  # ty: ignore[not-iterable]
            p1_t = p1_rk * 32 + rg
            p1_own = kr == 0

            def p1_base(rp):  # peer rp's IPC base (LDS table, 8 x i64), per lane
                v_ = fx.Vector(
                    fx.ptr_load(
                        ibuf + p1_pt + rp * 2,
                        result_type=fx.Vector.make_type(2, fx.Int32),
                    )
                )
                return (fx.Int64(fx.Int32(v_[1])) << fx.Int64(32)) | (
                    fx.Int64(fx.Int32(v_[0])) & fx.Int64(0xFFFFFFFF)
                )

            t_prod = fx.Int64(0)
            t_rt = fx.Int64(0)
            # ================================================================
            # activations of this K range (first in queue)
            t = wid_i
            live = t < m_i
            e = kr * KW + 16 * lane_i
            y_rs = _rs(_addr(Y), m_i * (K * 2))
            s_rs = _rs(_addr(S), m_i * (K * 4))
            OOBB = 0x7FFFFFF0
            yv = [
                asm_ld4(y_rs, live.select((t * K + e) * 2 + 16 * q, fx.Int32(OOBB)))
                for q in range(2)
            ]
            sv = [
                asm_ld4(
                    s_rs, live.select((t * K + e) * 4 + 16 * q, fx.Int32(OOBB))
                ).bitcast(fx.Float32)
                for q in range(4)
            ]
            e_ab = kr * KW + 128 * wid_i + 4 * (lane_i % 32)
            ab_al = asm_ld4(
                _rs(_addr(AL), K * 4),
                (lane_i < 32).select(e_ab * 4, fx.Int32(OOBB)),
            ).bitcast(fx.Float32)
            ab_be = asm_ld4(
                _rs(_addr(BE), K * 4),
                (lane_i >= 32).select(e_ab * 4, fx.Int32(OOBB)),
            ).bitcast(fx.Float32)
            ab_w = asm_ld4(
                _rs(_addr(PW), K * 2),
                (lane_i < 16).select(
                    (kr * KW + 128 * wid_i + 8 * lane_i) * 2, fx.Int32(OOBB)
                ),
            )
            # ================================================================ ring:
            # router chunk, pooler prologue
            w_base = _addr(WP) + fx.Int64(((p1_t // 8) * 8 + kr) * NW + p1_t % 8) * (
                CH * CHB
            )
            w_rs = _rs(w_base, CH * CHB)
            vofs = []
            for i in range_constexpr(IPC):
                p = lane_i + i * WAVE
                r = p // CPR
                c = (p % CPR) ^ (r % CPR)
                vofs.append(fx.Int32(r * (KC * 2) + c * 16))

            r_rs = _rs(
                _addr(WR) + fx.Int64(p1_t) * (K * 4) + fx.Int64(kr * KW * 4), KW * 4
            )

            rocdl.sched_barrier(0)
            _waitvm(0)  # activations landed (the router chunk may still fly)
            rocdl.sched_barrier(0)
            pst(1)
            if wid_i < 4:
                _dma(
                    lds_at(O_RT + CHB + wid_i * 1024),
                    fx.Int32(16 * lane_i) + wid_i * 1024,
                    r_rs,
                    fx.Int32(0),
                    nt=True,
                )
            for i in range_constexpr(IPC):
                _dma(
                    lds_at(O_RING + wid_i * CHB, i * 1024),
                    vofs[i],
                    w_rs,
                    wid_i * CHB,
                    nt=True,
                )
            # ================================================================
            # statistics partials of K range kr
            o_ab = O_AB // 4 + 128 * wid_i + 4 * (lane_i % 32)
            if lane_i < 32:
                fx.ptr_store(ab_al, fbuf + fx.Int64(o_ab))
            else:
                fx.ptr_store(ab_be, fbuf + fx.Int64(o_ab + KW))
            if lane_i < 16:
                fx.ptr_store(
                    ab_w,
                    fbuf + fx.Int64(O_AB // 4 + 2 * KW + 64 * wid_i + 4 * lane_i),
                )
            wg_sync()
            av = [
                fx.Vector(
                    fx.ptr_load(
                        fbuf + fx.Int64(O_AB // 4 + 16 * lane_i + 4 * q),
                        result_type=fx.Vector.make_type(4, fx.Float32),
                    )
                )
                for q in range(4)
            ]
            bv = [
                fx.Vector(
                    fx.ptr_load(
                        fbuf + fx.Int64(O_AB // 4 + KW + 16 * lane_i + 4 * q),
                        result_type=fx.Vector.make_type(4, fx.Float32),
                    )
                )
                for q in range(4)
            ]
            wv = [
                fx.Vector(
                    fx.ptr_load(
                        fbuf + fx.Int64(O_AB // 4 + 2 * KW + 8 * lane_i + 4 * q),
                        result_type=fx.Vector.make_type(4, fx.Int32),
                    )
                )
                for q in range(2)
            ]
            xs, ss_, alphas, bes, ws_ = [], [], [], [], []
            for i in range_constexpr(16):
                xs.append(bf2f(fx.Int32(yv[i // 8][(i % 8) // 2]), i % 2 == 1))
                ss_.append(fx.Float32(sv[i // 4][i % 4]))
                alphas.append(fx.Float32(av[i // 4][i % 4]))
                bes.append(fx.Float32(bv[i // 4][i % 4]))
                ws_.append(bf2f(fx.Int32(wv[i // 8][(i % 8) // 2]), i % 2 == 1))
            sy = xs[0] * xs[0]
            for i in range_constexpr(1, 16):
                sy = sy + xs[i] * xs[i]
            sA = fx.Float32(0.0)
            sB = fx.Float32(0.0)
            sC = fx.Float32(0.0)
            for i in range_constexpr(16):
                a_ = alphas[i] * ss_[i]
                b_ = bes[i] * xs[i]
                sA = fma(a_, a_, sA)
                sB = fma(b_, b_, sB)
                sC = fma(a_, b_, sC)
            sy = wave_sum(sy)
            sA = wave_sum(sA)
            sB = wave_sum(sB)
            sC = wave_sum(sC)
            stw_a = _addr(STW)
            base_v = stw_a + fx.Int64((((rg * 8 + kr) * MMAX + t) * 8) * 8)
            det_ok = lane_i == 0
            if (lane_i == 0) & det_ok:
                for f, v4 in enumerate((sy, sA, sB, sC)):
                    st_i64(base_v + fx.Int64(8 * f), tword(v4, tag))
            # ================================================================ exchange:
            # wave t polls token t of 8 partners
            pp_ = (lane_i % 32) // 4
            ff_ = lane_i % 4
            pw_addr = stw_a + fx.Int64((((rg * 8 + pp_) * MMAX + t) * 8 + ff_) * 8)
            wd = ld_i64(pw_addr)
            nre = fx.Int32(0)
            failed = fx.Int32(
                bo.buffer_load(
                    _rs(hlt_a, HLT_WORDS * 4),
                    fx.Int32(0),
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            late = fx.Int32(0)
            th0 = memrealtime()
            while live & (w_tag(wd) != tag) & (late == 0) & (failed == 0):
                rocdl.s_sleep(1)
                wd = ld_i64(pw_addr)
                nre = nre + 1
                late = (memrealtime() - th0 > TIMEOUT_TICKS).select(
                    fx.Int32(1), fx.Int32(0)
                )
            if late != 0:
                health_rec(hlt_a, bid_i, nre, 1)
            dsum = w_val(wd).to(fx.Float64)
            for off in (4, 8, 16):
                dsum = dsum + xshfl64(
                    dsum, off, lane_i
                )  # over the 8 partners (fixed order)
            sy_t = readlane64(dsum, 0).to(fx.Float32)
            A_t = readlane64(dsum, 1)
            B_t = readlane64(dsum, 2)
            C_t = readlane64(dsum, 3)
            r1 = hw_rsq(sy_t * fx.Float32(1.0 / K) + fx.Float32(1e-8))
            r1d = r1.to(fx.Float64)
            S_t = A_t + fx.Float64(2.0) * r1d * C_t + r1d * r1d * B_t
            r2 = hw_rsq(S_t.to(fx.Float32) * fx.Float32(1.0 / K) + fx.Float32(1e-5))
            ns = [alphas[i] * ss_[i] + bes[i] * (xs[i] * r1) for i in range(16)]
            hv = [(ns[i] * r2) * (ws_[i] + 1.0) for i in range(16)]
            hb = [live.select(x, fx.Float32(0.0)) for x in hv]
            for q in range_constexpr(2):
                fx.ptr_store(
                    fx.Vector.from_elements(hb[8 * q : 8 * q + 8], fx.Float32).to(
                        fx.BFloat16
                    ),
                    buf + fx.Int64(O_H // 2 + t * HROW + 16 * lane_i + 8 * q),
                )
            # wait for the WP + WR DMAs after the r1/r2/ns/hv/h LDS stores, before
            # the SOUT VMEM stores
            _waitvm(0)
            if live & (((t * WAVE + lane_i) % 32) == rg):
                for q in range_constexpr(4):
                    bo.buffer_store(
                        fx.Vector.from_elements(ns[4 * q : 4 * q + 4], fx.Float32),
                        _rs(_addr(SOUT), m_i * (K * 4)),
                        t * K + e + 4 * q,
                        cache_modifier=OCM,
                    )
            wg_sync()  # h slice of all tokens in LDS
            pst(2)

            def hfrag(S_):
                return fx.Vector(
                    fx.ptr_load(
                        buf + fx.Int64(O_H // 2 + (ln % 8) * HROW + 32 * S_ + 8 * lg),
                        result_type=fx.Vector.make_type(8, fx.BFloat16),
                    )
                ).bitcast(fx.Int32)

            acc = fx.Vector.filled(4, 0.0, fx.Float32)
            racc = fx.Float32(0.0)

            # all 8 waves run their own chunk (4 MFMAs + 4 router steps) in
            # parallel, then one LDS reduce
            def wfrag_w(s):
                c = s * 4 + lg
                slot = ln * CPR + (c ^ ln)
                return fx.ptr_load(
                    buf + fx.Int64((O_RING + wid_i * CHB) // 2 + slot * 8),
                    result_type=fx.Vector.make_type(8, fx.BFloat16),
                )

            fr8 = [wfrag_w(s) for s in range(STEPS_C)]
            hfj8 = [hfrag(STEPS_C * wid_i + s) for s in range(STEPS_C)]
            for s in range_constexpr(STEPS_C):
                acc = fx.Vector(
                    rocdl.mfma_f32_16x16x32_bf16(
                        T.f32x4,
                        [fr8[s], hfj8[s].bitcast(fx.BFloat16), acc, 0, 0, 0],
                    )
                )
            rt_b1 = O_RT + CHB
            for s in range_constexpr(STEPS_C):
                S_ = STEPS_C * wid_i + s
                hw4 = hfj8[s]
                wv = [
                    fx.Vector(
                        fx.ptr_load(
                            fbuf + fx.Int64(rt_b1 // 4 + 32 * S_ + 8 * lg + 4 * q),
                            result_type=fx.Vector.make_type(4, fx.Float32),
                        )
                    )
                    for q in range(2)
                ]
                for e in range_constexpr(8):
                    hx = bf2f(fx.Int32(hw4[e // 2]), e % 2 == 1)
                    racc = racc + hx * fx.Float32(wv[e // 4][e % 4])
            racc = racc + xshfl(racc, 16)
            racc = racc + xshfl(racc, 32)
            # O_AB (10240 B) is free after h is built: store [8 waves][32 lanes
            # (ln<8)][4 f32] = 4096 B + [8][8] f32 = 256 B
            if ln < 8:
                fx.ptr_store(
                    acc, fbuf + fx.Int64(O_AB // 4 + (wid_i * 32 + lg * 8 + ln) * 4)
                )
                if lg == 0:
                    fx.ptr_store(
                        racc, fbuf + fx.Int64(O_AB // 4 + 1024 + wid_i * 8 + ln)
                    )
            wg_sync()
            if (wid_i == 0) & (ln < 8):
                a0_ = fx.Vector(
                    fx.ptr_load(
                        fbuf + fx.Int64(O_AB // 4 + (lg * 8 + ln) * 4),
                        result_type=fx.Vector.make_type(4, fx.Float32),
                    )
                )
                asum = [fx.Float32(a0_[i]) for i in range(4)]
                for w_ in range_constexpr(1, NW):
                    aw_ = fx.Vector(
                        fx.ptr_load(
                            fbuf + fx.Int64(O_AB // 4 + (w_ * 32 + lg * 8 + ln) * 4),
                            result_type=fx.Vector.make_type(4, fx.Float32),
                        )
                    )
                    asum = [asum[i] + fx.Float32(aw_[i]) for i in range(4)]
                acc = fx.Vector.from_elements(asum, fx.Float32)
            if (wid_i == 1) & (ln < 8) & (lg == 0):
                rsum = fx.Float32(fx.ptr_load(fbuf + fx.Int64(O_AB // 4 + 1024 + ln)))
                for w_ in range_constexpr(1, NW):
                    rsum = rsum + fx.Float32(
                        fx.ptr_load(fbuf + fx.Int64(O_AB // 4 + 1024 + w_ * 8 + ln))
                    )
                racc = rsum
            pst(3)
            # ================================================================
            # reduce-scatter of the K partials (row group)
            pwb_a = _addr(PWB)
            pub_b = pwb_a + fx.Int64(((rg * 8 + kr) * PWW) * 8)  # [rg][src kr][136]
            if (ln < 8) & (wid_i == 0):
                for i in range_constexpr(4):
                    st_i64(
                        pub_b + fx.Int64(((4 * lg + i) * 8 + ln) * 8),
                        tword(fx.Float32(acc[i]), tag),
                    )
            if (ln < 8) & (lg == 0) & (wid_i == 1):
                st_i64(pub_b + fx.Int64((128 + ln) * 8), tword(racc, tag))
            wg_sync()  # every wave past its K loop: ring area free
            # wave p reads source p's words of the owned tile kr: words l, l + 64, l +
            # 128 (l < 8)
            src_b = pwb_a + fx.Int64(((rg * 8 + wid_i) * PWW) * 8)  # Source kr = wave
            ok3 = lane_i < (PWW - 128)
            a3 = ok3.select(lane_i + 128, lane_i)

            def load_rs():
                return [
                    ld_i64(src_b + fx.Int64(lane_i * 8)),
                    ld_i64(src_b + fx.Int64((lane_i + 64) * 8)),
                    ld_i64(src_b + fx.Int64(a3 * 8)),
                ]

            def rs_bad(ws3):
                b = (
                    (w_tag(ws3[0]) != tag)
                    | (w_tag(ws3[1]) != tag)
                    | (w_tag(ws3[2]) != tag)
                )
                return b.select(fx.Int32(1), fx.Int32(0))

            def rs_recv():
                rw = load_rs()
                nrs = fx.Int32(0)
                failed3 = fx.Int32(
                    bo.buffer_load(
                        _rs(hlt_a, HLT_WORDS * 4),
                        fx.Int32(0),
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
                late3 = fx.Int32(0)
                tr0 = memrealtime()
                bad3 = rs_bad(rw)
                while (bad3 != 0) & (late3 == 0) & (failed3 == 0):
                    rocdl.s_sleep(1)
                    rw = load_rs()
                    bad3 = rs_bad(rw)
                    nrs = nrs + 1
                    late3 = (memrealtime() - tr0 > TIMEOUT_TICKS).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                if late3 != 0:
                    health_rec(hlt_a, bid_i, nrs, 3)
                fx.ptr_store(
                    w_val(rw[0]), fbuf + fx.Int64(E_RS // 4 + wid_i * PWW + lane_i)
                )
                fx.ptr_store(
                    w_val(rw[1]), fbuf + fx.Int64(E_RS // 4 + wid_i * PWW + lane_i + 64)
                )
                if ok3:
                    fx.ptr_store(
                        w_val(rw[2]),
                        fbuf + fx.Int64(E_RS // 4 + wid_i * PWW + lane_i + 128),
                    )

            if p1_own:
                rs_recv()
            wg_sync()

            def do_route(xv, ebv, tr):
                """sigmoid, top-8 of (sigmoid + bias), weights (stock _routing_kernel semantics) of token tr; wave-uniform."""
                sg = [
                    fx.Float32(1.0)
                    / (fx.Float32(1.0) + hw_exp(fx.Float32(0.0) - xv[i]))
                    for i in range(4)
                ]
                sc = [sg[i] + ebv[i] for i in range(4)]
                ids_k = []
                sig_k = []
                ssum = fx.Float32(0.0)
                keys = []
                for i in range_constexpr(4):
                    b_ = sc[i].bitcast(fx.Int32)
                    u = b_ ^ ((b_ >> 31) | fx.Int32(-2147483648))
                    lo_ = (u << 8) | (fx.Int32(255) - (lane_i + 64 * i))
                    hi_ = ((u >> 24) & fx.Int32(0xFF)) | fx.Int32(0x43300000)
                    keys.append(
                        (
                            (fx.Int64(hi_) << 32)
                            | (fx.Int64(lo_) & fx.Int64(0xFFFFFFFF))
                        ).bitcast(fx.Float64)
                    )
                for k in range_constexpr(TOPK):
                    best = fmax64(fmax64(keys[0], keys[1]), fmax64(keys[2], keys[3]))
                    for off in (32, 16, 8, 4, 2, 1):
                        bw = best.bitcast(fx.Int64)
                        blo = fx.Int32(bw)
                        bhi = fx.Int32(bw >> 32)
                        if const_expr(off >= 16):
                            plo = _xpartner(blo, off, lane_i)
                            phi = _xpartner(bhi, off, lane_i)
                        else:
                            plo = xshfl(blo, off)
                            phi = xshfl(bhi, off)
                        pw_ = (
                            (fx.Int64(phi) << 32)
                            | (fx.Int64(plo) & fx.Int64(0xFFFFFFFF))
                        ).bitcast(fx.Float64)
                        best = fmax64(best, pw_)
                    bi = uniform(
                        fx.Int32(255)
                        - (fx.Int32(best.bitcast(fx.Int64)) & fx.Int32(255))
                    )
                    own = lane_i == (bi % 64)
                    q4 = bi // 64
                    sv_ = sg[0]
                    for i in range_constexpr(1, 4):
                        sv_ = (q4 == i).select(sg[i], sv_)
                    for i in range_constexpr(4):
                        keys[i] = (own & (q4 == i)).select(fx.Float64(0.0), keys[i])
                    sgk = readlane(sv_, bi % 64)
                    ids_k.append(bi)
                    sig_k.append(sgk)
                    ssum = ssum + sgk
                ssum = ssum + fx.Float32(1e-15)
                inv = fx.Float32(route_scale) / ssum
                myid = ids_k[0]
                mys = sig_k[0]
                for k in range_constexpr(1, TOPK):
                    myid = (lane_i == k).select(ids_k[k], myid)
                    mys = (lane_i == k).select(sig_k[k], mys)
                if lane_i < TOPK:
                    bo.buffer_store(
                        myid,
                        _rs(_addr(IDS), m_i * TOPK * 4),
                        tr * TOPK + lane_i,
                        cache_modifier=OCM,
                    )
                    pid = myid
                    st_i64(
                        _addr(IDT) + fx.Int64((tr * TOPK + lane_i) * 8),
                        (fx.Int64(tag) << fx.Int64(32))
                        | (fx.Int64(pid) & fx.Int64(0xFFFFFFFF)),
                    )
                    pst(20)
                    bo.buffer_store(
                        mys * inv,
                        _rs(_addr(TW), m_i * TOPK * 4),
                        tr * TOPK + lane_i,
                        cache_modifier=OCM,
                    )
                    if const_expr(
                        push is not None
                    ):  # Tw as tagged words for the F phase
                        st_i64(
                            _addr(IDT) + fx.Int64((NR + tr * TOPK + lane_i) * 8),
                            (fx.Int64(tag) << fx.Int64(32))
                            | (
                                fx.Int64((mys * inv).bitcast(fx.Int32))
                                & fx.Int64(0xFFFFFFFF)
                            ),
                        )

            def p1fast_body():
                # 1. Parallel 8-wave P1 push (32 p1_own CTAs): each wave w computes p1_v
                # in private LDS E_RW+w*512
                # and pushes 40 words to ONE rotated destination rank (p1_rk + w) & 7
                # (8x fewer stores/wave!)
                if p1_own:
                    n_ = lane_i % 8
                    rq = lane_i // 8
                    pb_b = E_RW + wid_i * 512
                    sq = fx.Float32(0.0)
                    for h2 in range_constexpr(2):
                        r_ = 2 * rq + h2
                        p = fx.Float32(
                            fx.ptr_load(fbuf + fx.Int64(E_RS // 4 + r_ * 8 + n_))
                        )
                        for w2 in range_constexpr(1, NW):
                            p = p + fx.Float32(
                                fx.ptr_load(
                                    fbuf + fx.Int64(E_RS // 4 + w2 * PWW + r_ * 8 + n_)
                                )
                            )
                        pb = p.to(fx.BFloat16).to(fx.Float32)
                        fx.ptr_store(pb, fbuf + fx.Int64(pb_b // 4 + n_ * 16 + r_))
                        sq = sq + pb * pb
                    sq = sq + xshfl(sq, 8)
                    sq = sq + xshfl(sq, 16)
                    sq = sq + xshfl(sq, 32)
                    lgt = fx.Float32(fx.ptr_load(fbuf + fx.Int64(E_RS // 4 + 128 + n_)))
                    for w2 in range_constexpr(1, NW):
                        lgt = lgt + fx.Float32(
                            fx.ptr_load(
                                fbuf + fx.Int64(E_RS // 4 + w2 * PWW + 128 + n_)
                            )
                        )
                    p1_tq = lane_i // 4
                    p1_r0 = 8 * ((lane_i // 2) % 2) + 4 * (lane_i % 2)
                    p1_f = [
                        fx.Float32(
                            fx.ptr_load(
                                fbuf + fx.Int64(pb_b // 4 + p1_tq * 16 + p1_r0 + i)
                            )
                        )
                        for i in range(4)
                    ]
                    p1_w = [bf16_pair(p1_f[0], p1_f[1]), bf16_pair(p1_f[2], p1_f[3])]
                    p1_w = [(w_ == -1).select(fx.Int32(0x7FFFFFFF), w_) for w_ in p1_w]
                    p1_isp = lane_i < 32
                    p1_lo = p1_isp.select(p1_w[0], sq.bitcast(fx.Int32))
                    p1_hi = p1_isp.select(p1_w[1], lgt.bitcast(fx.Int32))
                    p1_v = (fx.Int64(p1_hi) << fx.Int64(32)) | (
                        fx.Int64(p1_lo) & fx.Int64(0xFFFFFFFF)
                    )
                    p1_dw = p1_isp.select(
                        16 + 8 * p1_tq + 2 * ((lane_i // 2) % 2) * 2 + 2 * (lane_i % 2),
                        2 * (lane_i % 8),
                    )
                    p1_e = fx.Int64(p1_off + ((par * GRID + p1_t) * 80 + p1_dw)) * 4
                    if lane_i < 40:
                        rp_r = (p1_rk + wid_i) & 7
                        fx.generic_store(
                            _to_ptr_global(p1_base(rp_r) + p1_e, fx.Int64, 8),
                            p1_v,
                            memory_order=fx.AtomicOrdering.Monotonic,
                            syncscope="",
                        )
                # Parallel 8-wave re-arm of previous parity (1 - par) for c_own (5
                # lanes/wave = 40 words)
                p1_me = fx.Int64(rocdl.readfirstlane(T.i64, p1_base(p1_rk).ir_value()))
                if lane_i < 5:
                    l_ra = wid_i * 5 + lane_i
                    fx.generic_store(
                        _to_ptr_global(
                            p1_me
                            + fx.Int64(
                                p1_off + (((1 - par) * GRID + c_own) * 80 + 2 * l_ra)
                            )
                            * 4,
                            fx.Int64,
                            8,
                        ),
                        fx.Int64(-1),
                        memory_order=fx.AtomicOrdering.Monotonic,
                        syncscope="",
                    )
                # Preload EW (for p1_even wave 0 lanes 0..31) and EB (for is_rt wave 7)
                is_rt = (bid_i >= 8) & (bid_i < 8 + m_i)
                tr = bid_i - 8
                rt_ok = is_rt & (wid_i == 7)
                p1_even = (c_own % 2) == 0
                p1_h16 = (lane_i // 16) & 1
                p1_lt = lane_i % 16
                p1_t2 = p1_lt // 2
                p1_h2 = p1_lt % 2
                p1_pa = p1_even & (wid_i == 0) & (lane_i < 32)
                p1_pn = p1_pa & (p1_t2 < m_i)
                wev = fx.Vector(
                    bo.buffer_load(
                        _rs(_addr(EW), PH * 2),
                        p1_pa.select(
                            ((c_own + p1_h16) * ROWS + 8 * p1_h2) // 2, fx.Int32(OOB)
                        ),
                        vec_width=4,
                        dtype=T.i32,
                    )
                )
                ebv = [
                    fx.Float32(
                        bo.buffer_load(
                            _rs(_addr(EB), E * 4),
                            rt_ok.select(lane_i + 64 * i, fx.Int32(OOB)),
                            vec_width=1,
                            dtype=T.f32,
                        )
                    )
                    for i in range(4)
                ]
                pst(4)
                p1_rs = _rs(p1_me + fx.Int64(p1_off) * 4, 2 * GRID * 80 * 4)
                p1_hrs = _rs(p1_me, 4)

                def p1_gword_s():
                    return readlane(
                        fx.Int32(
                            bo.buffer_load(
                                p1_hrs,
                                (lane_i == 0).select(fx.Int32(0), fx.Int32(OOB)),
                                vec_width=1,
                                dtype=T.i32,
                                cache_modifier=17,
                            )
                        ),
                        0,
                    )

                def p1_bcast(code):
                    for rp in range_constexpr(8):
                        fx.generic_store(
                            _to_ptr_global(p1_base(rp), fx.Int32, 4),
                            fx.Int32(code * 256) + p1_rk + 1,
                            memory_order=fx.AtomicOrdering.Monotonic,
                            syncscope="",
                        )

                # 2. Disjoint 2-track P1 gather (85x less uncached sc0 sc1 traffic; ZERO
                # thint barrier!):
                # - 8 routing CTAs (bid 8..15, odd c_own): poll 256 (sq, lg) for token
                # tr ONLY (16 KB GPU-wide!)
                # - 128 even CTAs (p1_even): wave 0 lanes 0..31 poll (c_own, c_own+1) p
                # ONLY (32 KB GPU-wide!)
                #    - 120 odd non-routing CTAs: ZERO P1 polling!
                if is_rt:
                    c_rt = wid_i * 32 + lane_i
                    rt_l = lane_i < 32

                    def ld_rt():
                        return fx.Vector(
                            bo.buffer_load(
                                p1_rs,
                                rt_l.select(
                                    (par * GRID + c_rt) * 80 + 2 * tr, fx.Int32(OOB)
                                ),
                                vec_width=2,
                                dtype=T.i32,
                                cache_modifier=17,
                            )
                        )

                    def rt_bad(v2):
                        b = rt_l & (
                            (fx.Int32(v2[0]) == fx.Int32(SENT32))
                            | (fx.Int32(v2[1]) == fx.Int32(SENT32))
                        )
                        return fx.Int64(rocdl.ballot(T.i64, as_ir_value(b)))

                    rtv = ld_rt()
                    fl_r = fx.Int32(
                        bo.buffer_load(
                            _rs(hlt_a, HLT_WORDS * 4),
                            fx.Int32(0),
                            vec_width=1,
                            dtype=T.i32,
                            cache_modifier=CM_DEV,
                        )
                    )
                    gw_r = fx.Int32(0)
                    late_r = fx.Int32(0)
                    t0_r = memrealtime()
                    br_ = rt_bad(rtv)
                    while (br_ != 0) & (late_r == 0) & (fl_r == 0) & (gw_r == 0):
                        rocdl.s_sleep(1)
                        rtv = ld_rt()
                        br_ = rt_bad(rtv)
                        late_r = (memrealtime() - t0_r > TIMEOUT_TICKS).select(
                            fx.Int32(1), fx.Int32(0)
                        )
                        gw_r = p1_gword_s()
                    if (late_r != 0) & (lane_i == 0):
                        health_rec(hlt_a, bid_i, fx.Int32(0), 2)
                        p1_bcast(22)
                    if (gw_r != 0) & (late_r == 0) & (lane_i == 0):
                        health_rec(hlt_a, bid_i, gw_r, 23)
                    if ((gw_r != 0) | (late_r != 0)) & (lane_i == 0):
                        _waitvm(0)
                        fx.ptr_store(fx.Int32(1), ibuf + P1_AB)
                    sq_r = fx.Int32(rtv[0]).bitcast(fx.Float32)
                    for off in (1, 2, 4, 8, 16):
                        sq_r = sq_r + xshfl(sq_r, off)
                    if lane_i == 0:
                        fx.ptr_store(sq_r, fbuf + fx.Int64(E_SS // 4 + wid_i))
                    if rt_l:
                        fx.ptr_store(
                            fx.Int32(rtv[1]).bitcast(fx.Float32),
                            fbuf + fx.Int64(E_LG // 4 + c_rt),
                        )
                if p1_even:
                    if wid_i == 0:
                        p_off = (par * GRID + c_own + p1_h16) * 80 + 16 + 4 * p1_lt

                        def ld_p():
                            return fx.Vector(
                                bo.buffer_load(
                                    p1_rs,
                                    p1_pn.select(p_off, fx.Int32(OOB)),
                                    vec_width=4,
                                    dtype=T.i32,
                                    cache_modifier=17,
                                )
                            )

                        def p_bad(v4):
                            b = fx.Int32(0)
                            for d_ in range_constexpr(4):
                                b = b | (
                                    p1_pn & (fx.Int32(v4[d_]) == fx.Int32(SENT32))
                                ).select(fx.Int32(1), fx.Int32(0))
                            return fx.Int64(rocdl.ballot(T.i64, as_ir_value(b != 0)))

                        pv4 = ld_p()
                        fl_p = fx.Int32(
                            bo.buffer_load(
                                _rs(hlt_a, HLT_WORDS * 4),
                                fx.Int32(0),
                                vec_width=1,
                                dtype=T.i32,
                                cache_modifier=CM_DEV,
                            )
                        )
                        gw_p = fx.Int32(0)
                        late_p = fx.Int32(0)
                        t0_p = memrealtime()
                        bp_ = p_bad(pv4)
                        while (bp_ != 0) & (late_p == 0) & (fl_p == 0) & (gw_p == 0):
                            rocdl.s_sleep(1)
                            pv4 = ld_p()
                            bp_ = p_bad(pv4)
                            late_p = (memrealtime() - t0_p > TIMEOUT_TICKS).select(
                                fx.Int32(1), fx.Int32(0)
                            )
                            gw_p = p1_gword_s()
                        if (late_p != 0) & (lane_i == 0):
                            health_rec(hlt_a, bid_i, fx.Int32(0), 2)
                            p1_bcast(22)
                        if (gw_p != 0) & (late_p == 0) & (lane_i == 0):
                            health_rec(hlt_a, bid_i, gw_p, 23)
                        if ((gw_p != 0) | (late_p != 0)) & (lane_i == 0):
                            _waitvm(0)
                            fx.ptr_store(fx.Int32(1), ibuf + P1_AB)
                        if p1_pn:
                            r3_a = _addr(AMX) + fx.Int64(p1_t2 * 8 * 8)
                            r3w = ld_i64(r3_a)
                            lx = fx.Int32(0)
                            tx0 = memrealtime()
                            fl_x = fx.Int32(
                                bo.buffer_load(
                                    _rs(hlt_a, HLT_WORDS * 4),
                                    fx.Int32(0),
                                    vec_width=1,
                                    dtype=T.i32,
                                    cache_modifier=CM_DEV,
                                )
                            )
                            while (w_tag(r3w) != tag) & (lx == 0) & (fl_x == 0):
                                rocdl.s_sleep(1)
                                r3w = ld_i64(r3_a)
                                fl_x = fx.Int32(
                                    bo.buffer_load(
                                        _rs(hlt_a, HLT_WORDS * 4),
                                        fx.Int32(0),
                                        vec_width=1,
                                        dtype=T.i32,
                                        cache_modifier=CM_DEV,
                                    )
                                )
                                lx = (memrealtime() - tx0 > TIMEOUT_TICKS).select(
                                    fx.Int32(1), fx.Int32(0)
                                )
                            if lx != 0:
                                health_rec(hlt_a, bid_i, c_own, 18)
                            r3 = fx.Int32(r3w).bitcast(fx.Float32)
                            pbv = []
                            for d_ in range_constexpr(4):
                                w_ = fx.Int32(pv4[d_])
                                pbv += [
                                    (w_ << 16).bitcast(fx.Float32),
                                    (w_ & fx.Int32(-65536)).bitcast(fx.Float32),
                                ]
                            pns = []
                            for i in range_constexpr(8):
                                we = bf2f(fx.Int32(wev[i // 2]), i % 2 == 1)
                                pns.append((fx.Float32(pbv[i]) * r3) * (we + 1.0))
                            pv = (
                                fx.Vector.from_elements(pns, fx.Float32)
                                .to(fx.BFloat16)
                                .bitcast(fx.Float32)
                            )
                            pvi = pv.bitcast(fx.Int32)
                            am = fx.Int32(0)
                            for d_ in range_constexpr(4):
                                m2 = fx.Int32(pvi[d_]) & fx.Int32(0x7FFF7FFF)
                                am = fx.max(
                                    am,
                                    fx.max(
                                        m2 & fx.Int32(0xFFFF), m2.shrui(fx.Int32(16))
                                    ),
                                )
                            am = fx.max(am, xshfl(am, 1))
                            amb = fx.max(am, xshfl(am, 16))
                            sb = pow2_up((amb << 16).bitcast(fx.Float32))
                            pk = as_ir_value(fx.Int32(0))
                            for d_ in range_constexpr(4):
                                pk = rocdl.cvt_scalef32_pk_fp4_bf16(
                                    T.i32,
                                    pk,
                                    as_ir_value(
                                        fx.Vector.from_elements(
                                            [fx.Int32(pvi[d_])], fx.Int32
                                        ).bitcast(fx.BFloat16)
                                    ),
                                    as_ir_value(sb.bitcast(fx.Float32)),
                                    d_,
                                )
                            qb = c_own // 2
                            for xr_ in range_constexpr(8):
                                st_i64(
                                    _addr(XQ)
                                    + fx.Int64(
                                        (
                                            xr_ * 4096
                                            + (qb * MMAX + p1_t2) * 4
                                            + p1_h16 * 2
                                            + p1_h2
                                        )
                                        * 8
                                    ),
                                    (fx.Int64(tag) << fx.Int64(32))
                                    | (fx.Int64(fx.Int32(pk)) & fx.Int64(0xFFFFFFFF)),
                                )
                            if (p1_h16 == 0) & (p1_h2 == 0):
                                for xr_ in range_constexpr(8):
                                    st_i64(
                                        _addr(XS)
                                        + fx.Int64(
                                            (xr_ * 1024 + qb * MMAX + p1_t2) * 8
                                        ),
                                        (fx.Int64(tag) << fx.Int64(32))
                                        | (
                                            fx.Int64(sb.shrui(fx.Int32(23)))
                                            & fx.Int64(0xFFFFFFFF)
                                        ),
                                    )
                wg_sync()
                pst(5)
                if is_rt:
                    if (wid_i == 0) & (lane_i == 0):
                        tot = fx.Float32(fx.ptr_load(fbuf + fx.Int64(E_SS // 4)))
                        for w2 in range_constexpr(1, NW):
                            tot = tot + fx.Float32(
                                fx.ptr_load(fbuf + fx.Int64(E_SS // 4 + w2))
                            )
                        r3_t = hw_rsq(tot * fx.Float32(1.0 / PH) + fx.Float32(1e-5))
                        st_i64(
                            _addr(AMX) + fx.Int64(tr * 8 * 8),
                            (fx.Int64(tag) << fx.Int64(32))
                            | (fx.Int64(r3_t.bitcast(fx.Int32)) & fx.Int64(0xFFFFFFFF)),
                        )
                    if wid_i == 7:
                        xv = [
                            fx.Float32(
                                fx.ptr_load(
                                    fbuf + fx.Int64(E_LG // 4 + lane_i + 64 * i)
                                )
                            )
                            for i in range(4)
                        ]
                        do_route(xv, ebv, tr)

            p1fast_body()

        def moe_body():
            tid_i = fx.Int32(fx.Index(fx.thread_idx.x))
            bid_i = fx.Int32(fx.Index(fx.block_idx.x))
            lane = tid_i % WAVE
            wid = uniform(tid_i // WAVE)
            is_st = tid_i < NS * WAVE
            r16 = lane % 16
            kb = lane // 16

            def pstore(idx):
                pst(32 + idx)

            nst = [0]

            def stamp():
                pstore(nst[0])
                nst[0] += 1

            stamp()
            L = (bid_i % 8) * 32 + bid_i // 8
            tag = lc + 1
            hlt_rs = _rs(_addr(HLT), HLT_WORDS * 4)

            def fail(which, a1, a2):
                rec = [
                    fx.Int32(1),
                    fx.Int32(which + 10),
                    tag,
                    bid_i,
                    fx.Int32(memrealtime() & 0x7FFFFFFF),
                    wid,
                    a1,
                    a2,
                ]
                for hh in range_constexpr(2):
                    bo.buffer_store(
                        fx.Vector.from_elements(rec[4 * hh : 4 * hh + 4], fx.Int32),
                        hlt_rs,
                        fx.Int32(8 + 8 * bid_i + 4 * hh),
                        cache_modifier=CM_DEV,
                    )
                bo.buffer_store(fx.Int32(1), hlt_rs, fx.Int32(0), cache_modifier=CM_DEV)

            # ---------------- entry loads, LDS init
            idv = fx.Int32(0)
            ti_ = fx.min(tid_i, fx.Int32(NS * WAVE - 1))
            xcp = (bid_i % 8) % 8  # this CTA's XCD copy
            xq_rs = _rs(_addr(XQ) + fx.Int64(xcp * 4096 * 8), 4096 * 8)
            xs_rs = _rs(_addr(XS) + fx.Int64(xcp * 1024 * 8), 1024 * 8)

            def ldx():
                ok_x = wid < NS
                return [
                    fx.Vector(
                        bo.buffer_load(
                            xq_rs,
                            ok_x.select((8 * ti_ + 2 * v) * 2, fx.Int32(OOB)),
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CM_DEV,
                        )
                    )
                    for v in range(4)
                ] + [
                    fx.Vector(
                        bo.buffer_load(
                            xs_rs,
                            ok_x.select((2 * ti_) * 2, fx.Int32(OOB)),
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CM_DEV,
                        )
                    )
                ]
                return [
                    fx.Vector(
                        bo.buffer_load(
                            xq_rs,
                            (8 * ti_ + 2 * v) * 2,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CM_DEV,
                        )
                    )
                    for v in range(4)
                ] + [
                    fx.Vector(
                        bo.buffer_load(
                            xs_rs,
                            (2 * ti_) * 2,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CM_DEV,
                        )
                    )
                ]

            xv0 = None
            ida = _addr(IDT) + fx.Int64(lane * 8)
            idw = ld_tagged(ida)
            # x_q words: issued right after the ids (before any weight load:
            # in-order memory service), checked later
            fl0 = fx.Int32(
                bo.buffer_load(
                    hlt_rs,
                    fx.Int32(0),
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            ti0 = memrealtime()
            li = fx.Int32(0)
            while (
                (
                    fx.Int64(
                        rocdl.ballot(
                            T.i64,
                            as_ir_value(fx.Int32(idw >> fx.Int64(32)) != tag),
                        )
                    )
                    != 0
                )
                & (li == 0)
                & (fl0 == 0)
            ):
                rocdl.s_sleep(1)
                idw = ld_tagged(ida)
                li = (memrealtime() - ti0 > TIMEOUT_TICKS).select(
                    fx.Int32(1), fx.Int32(0)
                )
            if (li != 0) & (lane == 0):
                fail(6, fx.Int32(0), fx.Int32(0))
            idv = fx.Int32(idw) & fx.Int32(255)  # lane = route
            # issue XQ/XS after IDT lands (120 odd CTAs enter the MoE before XQ/XS
            # is written)
            xv0 = ldx()
            pst(21)
            z4 = fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32)
            if wid == W_RED:
                for i in range_constexpr(
                    NAQ * 2
                ):  # aq: NAQ * 512 int32 = 64 lanes x 8 x vec4 ... (NAQ * 2) x 256
                    fx.ptr_store(z4, ldm.aq.ptr + (i * 64 + lane) * 4)
            if wid == W_POL:
                for i in range_constexpr(NAQ // 2):
                    fx.ptr_store(
                        fx.Vector.from_elements([fx.Int32(127)] * 4, fx.Int32),
                        ldm.asc.ptr + (i * 64 + lane) * 4,
                    )
                fx.ptr_store(z4, ldm.flg.ptr + 4 * lane)

            def x_quant():
                # 4096 data words XQ[(q * 8 + t) * 4 + w] and 1024 scale words XS[q * 8
                # + t] (tagged); stream thread i:
                # data words 8 i .. 8 i + 7 (4 x 16 B), scale words 2 i, 2 i + 1 (16 B);
                # CM_DEV loads, every tag checked
                def xbad(vs):
                    b = fx.Int32(0)
                    for v4 in vs:
                        b = b | (
                            (fx.Int32(v4[1]) != tag) | (fx.Int32(v4[3]) != tag)
                        ).select(fx.Int32(1), fx.Int32(0))
                    return b & is_st.select(fx.Int32(1), fx.Int32(0))

                xv = xv0
                if xbad(xv) != 0:
                    fl1 = fx.Int32(
                        bo.buffer_load(
                            hlt_rs,
                            fx.Int32(0),
                            vec_width=1,
                            dtype=T.i32,
                            cache_modifier=CM_DEV,
                        )
                    )
                    tx0 = memrealtime()
                    lx = fx.Int32(0)
                    while (xbad(xv) != 0) & (lx == 0) & (fl1 == 0):
                        rocdl.s_sleep(1)
                        xv = ldx()
                        lx = (memrealtime() - tx0 > TIMEOUT_TICKS).select(
                            fx.Int32(1), fx.Int32(0)
                        )
                    if lx != 0:
                        fail(7, ti_, fx.Int32(0))
                if is_st:
                    fx.ptr_store(
                        fx.Vector.from_elements(
                            [
                                fx.Int32(xv[v][2 * k_])
                                for v in range(4)
                                for k_ in range(2)
                            ][0:4],
                            fx.Int32,
                        ),
                        ldm.xa.ptr + 8 * ti_,
                    )
                    fx.ptr_store(
                        fx.Vector.from_elements(
                            [
                                fx.Int32(xv[v][2 * k_])
                                for v in range(4)
                                for k_ in range(2)
                            ][4:8],
                            fx.Int32,
                        ),
                        ldm.xa.ptr + 8 * ti_ + 4,
                    )
                    fx.ptr_store(fx.Int32(xv[4][0]), ldm.xs.ptr + 2 * ti_)
                    fx.ptr_store(fx.Int32(xv[4][2]), ldm.xs.ptr + 2 * ti_ + 1)

            # ---------------- routing tables, per wave, no barrier: 256-bit presence
            # bitmap by wave OR reductions
            D = fx.Int32(0)
            et = ldm.etab.ptr + fx.min(wid, fx.Int32(9)) * 64
            tt_ = ldm.tmt.ptr + fx.min(wid, fx.Int32(9)) * 64
            if wid < NS:
                bmp = ibuf + O_BM + wid * 8
                if lane < 8:
                    fx.ptr_store(fx.Int32(0), bmp + lane)
                llvm.InlineAsmOp(
                    None, [], "s_waitcnt lgkmcnt(0)", "~{memory}", has_side_effects=True
                )
                fx.atomic_or(
                    bmp + idv.shrui(fx.Int32(5)),
                    fx.Int32(1) << (idv & 31),
                    ordering=fx.AtomicOrdering.Monotonic,
                    syncscope="workgroup",
                )
                llvm.InlineAsmOp(
                    None, [], "s_waitcnt lgkmcnt(0)", "~{memory}", has_side_effects=True
                )
                b4a = fx.Vector(
                    fx.ptr_load(bmp, result_type=fx.Vector.make_type(4, fx.Int32))
                )
                b4b = fx.Vector(
                    fx.ptr_load(bmp + 4, result_type=fx.Vector.make_type(4, fx.Int32))
                )
                pw = [uniform(fx.Int32(b4a[i])) for i in range(4)] + [
                    uniform(fx.Int32(b4b[i])) for i in range(4)
                ]
                pre = [fx.Int32(0)]
                for w_ in range_constexpr(8):
                    pre.append(pre[-1] + fx.Int32(fx.ctpop(pw[w_])))
                D = uniform(pre[8])
                if (wid == 0) & (lane == 0):
                    fx.ptr_store(D, ibuf + P1_AB + 1)
                hw_ = idv.shrui(fx.Int32(5))
                word = pw[0]
                base_ = pre[0]
                for w_ in range_constexpr(1, 8):
                    word = (hw_ == w_).select(pw[w_], word)
                    base_ = (hw_ == w_).select(pre[w_], base_)
                slot_l = base_ + fx.Int32(
                    fx.ctpop(word & ((fx.Int32(1) << (idv & 31)) - 1))
                )
                fx.ptr_store(fx.Int32(0), tt_ + lane)
                llvm.InlineAsmOp(
                    None, [], "s_waitcnt lgkmcnt(0)", "~{memory}", has_side_effects=True
                )
                fx.ptr_store(idv, et + slot_l)  # duplicates write the same value
                fx.atomic_or(
                    tt_ + slot_l,
                    fx.Int32(1) << (lane // 8),
                    ordering=fx.AtomicOrdering.Monotonic,
                    syncscope="workgroup",
                )
                llvm.InlineAsmOp(
                    None, [], "s_waitcnt lgkmcnt(0)", "~{memory}", has_side_effects=True
                )
            stamp()

            # ---------------- geometry (uniform)
            k_g = L // 32
            j_g = L % 32
            PF = D // 8
            RR = D % 8
            ru_lo = (L * RR) // 8
            has_ru = (((L + 1) * RR) // 8) > ru_lo
            n_units = PF + has_ru.select(fx.Int32(1), fx.Int32(0))
            big_r = RR >= 6
            a_t = big_r.select(3 * RR - 16, fx.Int32(0))
            b_t = 3 * RR
            nu_L = L - ru_lo
            NN = fx.max(256 - 32 * RR, fx.Int32(1))
            rt_lo = big_r.select(ru_lo * a_t + nu_L * b_t, (nu_L * (256 * RR)) // NN)
            rt_cnt = big_r.select(
                has_ru.select(a_t, b_t),
                has_ru.select(fx.Int32(0), (((nu_L + 1) * (256 * RR)) // NN) - rt_lo),
            )
            rt_cnt = (RR > 0).select(rt_cnt, fx.Int32(0))
            rs0 = 8 * PF + rt_lo // 256  # first remainder slot of the CTA's tiles
            wsl = fx.min(wid, fx.Int32(NS - 1))

            def wsl_of(w):
                return fx.min(w, fx.Int32(NS - 1))

            def unit_of(u):  # u constexpr: (valid, slot, column group)
                if const_expr(u < MAXP):
                    return u < PF, fx.Int32(8 * u) + k_g, j_g
                return has_ru, 8 * PF + ru_lo // 32, ru_lo % 32

            units = [unit_of(u) for u in range_constexpr(MAXU)]

            def ex_of(s):
                return uniform(
                    fx.Int32(
                        fx.ptr_load(et + fx.min(fx.max(s, fx.Int32(0)), fx.Int32(63)))
                    )
                )

            # stream-wave items (all of one shape: 4 weight chunks of 1 KB + 2 scale
            # dwords):
            # n < 2 n_units: GU unit n // 2 (full positions in order, then the remainder
            # unit), chain n % 2 (gate|up),
            #                  this wave's K slice (chunks 4 w .. 4 w + 3)
            #   n < 2 n_units + PF: down tile 8 j + w of position n - 2 n_units
            #   else: remainder tile rt_lo + w + 8 m
            n_items = (
                2 * n_units + PF + (fx.max(rt_cnt - wsl_of(wid), fx.Int32(0)) + 7) // 8
            )
            a13 = _addr(W13)
            a2_ = _addr(W2)
            s13a = _addr(S13)
            s2a = _addr(S2)

            n_items_w = (wid < NS).select(n_items, fx.Int32(0))

            def geo(n):
                """Item n (runtime Int32) of this wave."""
                nu2 = 2 * n_units
                is_gu = n < nu2
                ok = n < n_items_w
                uu = n // 2
                gu_full = uu < PF
                g_slot = gu_full.select(8 * uu + k_g, 8 * PF + ru_lo // 32)
                g_jc = gu_full.select(j_g, ru_lo % 32)
                g_u = gu_full.select(uu, fx.Int32(MAXP))
                ch = n % 2
                pdn = n - nu2
                is_dn = (~is_gu) & (pdn < PF)
                d_slot = 8 * pdn + k_g
                d_tile = 8 * j_g + wsl
                mr = pdn - PF
                ri = rt_lo + wsl + 8 * fx.max(mr, fx.Int32(0))
                r_slot = 8 * PF + ri // 256
                r_tile = ri % 256
                slot = is_gu.select(g_slot, is_dn.select(d_slot, r_slot))
                tile = is_dn.select(d_tile, r_tile)
                e = ok.select(ex_of(slot), fx.Int32(0))
                r0_ = ch * IR + 16 * g_jc
                wb = is_gu.select(
                    (e * W13_E + r0_ * (PH // 2)) // 4 + 4 * lane + 256 * 4 * wsl,
                    (e * W2_E + tile * 4096) // 4 + 4 * lane,
                )
                sb_ = is_gu.select(
                    ((e * (2 * IR) + r0_) // 32) * 1024 + lane + 128 * wsl,
                    ((e * PH + 16 * tile) // 32) * 128 + lane,
                )
                h2 = is_gu.select(g_jc % 2, tile % 2)
                a_dn = is_dn.select(
                    fx.max(pdn, fx.Int32(0)),
                    MAXP + fx.min(fx.max(r_slot - rs0, fx.Int32(0)), fx.Int32(1)),
                )
                return dict(
                    ok=ok,
                    is_gu=is_gu,
                    wb=wb,
                    sb=sb_,
                    h2=h2,
                    slot=slot,
                    tile=tile,
                    e=e,
                    g_u=g_u,
                    ch=ch,
                    g_jc=g_jc,
                    a=a_dn,
                )

            def issue(G):
                wrs = bo.create_buffer_resource_from_addr(
                    G["is_gu"].select(a13, a2_), num_records_bytes=E * W13_E
                )
                srs = bo.create_buffer_resource_from_addr(
                    G["is_gu"].select(s13a, s2a), num_records_bytes=E * S13_E
                )
                wv = [
                    fx.Vector(
                        bo.buffer_load(
                            wrs,
                            G["ok"].select(G["wb"] + 256 * c, fx.Int32(OOB)),
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CM_NT,
                        )
                    )
                    for c in range_constexpr(4)
                ]
                sv = [
                    fx.Int32(
                        bo.buffer_load(
                            srs,
                            G["ok"].select(G["sb"] + 64 * g, fx.Int32(OOB)),
                            vec_width=1,
                            dtype=T.i32,
                            cache_modifier=CM_NT,
                        )
                    )
                    for g in range_constexpr(2)
                ]
                return wv + sv

            zv = fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32)
            win = [zv, zv, zv, zv, fx.Int32(0), fx.Int32(0)] * LA
            if wid < NS:
                win2 = []
                for i in range_constexpr(LA):
                    win2 += issue(geo(fx.Int32(i))) if i < 1 else win[6 * i : 6 * i + 6]
                win = win2
            if wid < NS:
                x_quant()
            pstore(29)
            if wid < NS:  # roles 8..11 issue no window loads
                win2 = []
                for i in range_constexpr(LA):
                    win2 += win[6 * i : 6 * i + 6] if i < 1 else issue(geo(fx.Int32(i)))
                win = win2
            pstore(28)
            wg_sync()  # X_q in LDS (last s_barrier)
            stamp()
            D_m12 = uniform(fx.Int32(fx.ptr_load(ibuf + P1_AB + 1)))
            PF_r = D_m12 // 8
            RR_r = D_m12 % 8
            ru_lo_r = (L * RR_r) // 8
            has_ru_r = (((L + 1) * RR_r) // 8) > ru_lo_r
            big_r_r = RR_r >= 6
            a_t_r = big_r_r.select(3 * RR_r - 16, fx.Int32(0))
            b_t_r = 3 * RR_r
            nu_L_r = L - ru_lo_r
            NN_r = fx.max(256 - 32 * RR_r, fx.Int32(1))
            rt_lo_r = big_r_r.select(
                ru_lo_r * a_t_r + nu_L_r * b_t_r, (nu_L_r * (256 * RR_r)) // NN_r
            )
            rt_cnt_r = big_r_r.select(
                has_ru_r.select(a_t_r, b_t_r),
                has_ru_r.select(
                    fx.Int32(0), (((nu_L_r + 1) * (256 * RR_r)) // NN_r) - rt_lo_r
                ),
            )
            rt_cnt_r = (RR_r > 0).select(rt_cnt_r, fx.Int32(0))
            rs0_r = 8 * PF_r + rt_lo_r // 256
            units_r = [
                (
                    (u < PF_r, fx.Int32(8 * u) + k_g, j_g)
                    if u < MAXP
                    else (has_ru_r, 8 * PF_r + ru_lo_r // 32, ru_lo_r % 32)
                )
                for u in range_constexpr(MAXU)
            ]
            tt_sh = ldm.tmt.ptr

            tq = fx.min(r16, fx.Int32(M - 1))
            h_a = _addr(H)
            out_rs = _rs(_addr(OUT), NR * PH * 2)
            fl = fx.Int32(0)

            def spin_lds(ptr_fn, n, which, a1):
                """Wait (this wave) until all n LDS flags at ptr_fn(i) are != 0; bounded."""

                def vals():
                    v = fx.Int32(1)
                    for i in range(n):
                        v = v & (lds_ld(ptr_fn(i)) != 0).select(
                            fx.Int32(1), fx.Int32(0)
                        )
                    return v

                t0 = memrealtime()
                late = fx.Int32(0)
                v = vals()
                fst = fx.Int32(0)
                while (v == 0) & (fst == 0):
                    rocdl.s_sleep(1)
                    v = vals()
                    fst = (memrealtime() - t0 > 20000).select(fx.Int32(1), fx.Int32(0))
                hs = fx.Int32(
                    0
                    # past 200 us, this rank's A health word (any fail / abort)
                    # ends it
                )
                while (v == 0) & (late == 0) & (hs == 0):
                    rocdl.s_sleep(1)
                    v = vals()
                    late = (memrealtime() - t0 > TIMEOUT_TICKS).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                    hs = fx.Int32(
                        bo.buffer_load(
                            hlt_rs,
                            fx.Int32(0),
                            vec_width=1,
                            dtype=T.i32,
                            cache_modifier=CM_DEV,
                        )
                    )
                if (late != 0) & (lane == 0):
                    fail(which, a1, fx.Int32(0))
                acq_wg()

            # ================= reducer wave (8): unit partials -> h -> tagged words
            is_red_w = wid == W_RED
            red_id = (wid == 10).select(fx.Int32(1), fx.Int32(0))
            if is_red_w:
                for u in range_constexpr(MAXU):
                    ok, s, jc = units_r[u]
                    if ok:
                        spin_lds(
                            lambda i: ldm.flg.ptr + F_GU + u * NS * 2 + i,
                            NS * 2,
                            3,
                            fx.Int32(u),
                        )
                        tmv = fx.Int32(fx.ptr_load(tt_sh + fx.min(s, fx.Int32(63))))
                        for jj in range_constexpr(2):
                            pid = lane + 64 * jj
                            t = pid // 16
                            r = pid % 16
                            gs = []
                            for ch in range_constexpr(2):
                                v = fx.Float32(0.0)
                                for w_ in range_constexpr(NS):
                                    pv = fx.Float32(
                                        fx.ptr_load(
                                            ldm.gp.ptr
                                            + (((u * NS + w_) * 2 + ch) * M + t) * 16
                                            + r
                                        )
                                    )
                                    v = pv if w_ == 0 else v + pv
                                gs.append(v)
                            g, uu = gs
                            exv = hw_exp2((fx.Float32(0.0) - g) * fx.Float32(L2E))
                            h = (g * hw_rcp(exv + fx.Float32(1.0))) * uu
                            if ((tmv >> t) & 1) != 0:
                                st_tagged(
                                    h_a
                                    + fx.Int64(((s * M + t) * IR + 16 * jc + r) * 8),
                                    h,
                                    tag,
                                )
                        if lane == 0:
                            lds_st(ldm.flg.ptr + F_PUB + u, fx.Int32(1))
                pstore(30)

            # ================= poller wave (9)
            is_pol_w = wid == W_POL
            pol_id = (wid == (W_RED)).select(fx.Int32(1), fx.Int32(0))
            nl_p = ldm.nl.ptr + (fx.Int32(0))
            if is_pol_w:
                h_rs = _rs(h_a, 64 * M * IR * 8)

                def poll_slot(s, a, gate_u):
                    """Quantize h rows (routed tokens) of slot s into aq[a]; gate_u: LDS pub flag index to wait first
                    (or None)."""
                    tmv = fx.Int32(fx.ptr_load(tt_sh + fx.min(s, fx.Int32(63))))
                    # sticky health word re-read per slot: after a timeout every later
                    # poll of the CTA exits at once
                    fl_s = fl
                    p8 = fx.min(lane, fx.Int32(7))
                    need = (lane < 8) & (((tmv >> p8) & 1) != 0)
                    nb = fx.Int64(rocdl.ballot(T.i64, as_ir_value(need)))
                    n_need = fx.Int32(fx.ctpop(nb))
                    pos = fx.Int32(fx.ctpop(nb & ((fx.Int64(1) << fx.Int64(lane)) - 1)))
                    if need:
                        fx.ptr_store(p8, nl_p + pos)

                    # rows pipelined two deep (row i's loads are issued before row i - 1
                    # is checked and quantized):
                    # one queue wait a slot instead of one a batch (the poller's loads
                    # queue behind the stream's
                    # window in the CU's in-order memory path, ~2.5 us a round)
                    def ld_row(t):
                        base = ((s * M + t) * IR + 8 * lane) * 2
                        return [
                            fx.Vector(
                                bo.buffer_load(
                                    h_rs,
                                    base + 4 * v,
                                    vec_width=4,
                                    dtype=T.i32,
                                    cache_modifier=CM_DEV,
                                )
                            )
                            for v in range(4)
                        ]

                    def bad(vs):
                        bb = fx.Int32(0)
                        for v4 in vs:
                            bb = bb | (
                                (fx.Int32(v4[1]) != tag) | (fx.Int32(v4[3]) != tag)
                            ).select(fx.Int32(1), fx.Int32(0))
                        return fx.Int64(rocdl.ballot(T.i64, as_ir_value(bb != 0)))

                    def quant_row(t, vs):
                        vals = []
                        for v in range_constexpr(4):
                            vals += [
                                fx.Int32(vs[v][0]).bitcast(fx.Float32),
                                fx.Int32(vs[v][2]).bitcast(fx.Float32),
                            ]
                        am = fx.Float32(1e-6)
                        for x_ in vals:
                            am = hw_max(am, fabs(x_))
                        am = xred(am, 1, hw_max)
                        am = xred(am, 2, hw_max)
                        sb = pow2_up(am)
                        sf = sb.bitcast(fx.Float32)
                        pk = as_ir_value(fx.Int32(0))
                        for s4 in range_constexpr(4):
                            pk = rocdl.cvt_scalef32_pk_fp4_f32(
                                T.i32,
                                pk,
                                as_ir_value(vals[2 * s4]),
                                as_ir_value(vals[2 * s4 + 1]),
                                as_ir_value(sf),
                                s4,
                            )
                        q = lane // 4
                        fx.ptr_store(
                            fx.Int32(pk),
                            ldm.aq.ptr + ((a * 16 + q) * M + t) * 4 + lane % 4,
                        )
                        if lane % 4 == 0:
                            fx.ptr_store(
                                sb.shrui(fx.Int32(23)),
                                ldm.asc.ptr + (a * 16 + q) * M + t,
                            )

                    for b in range_constexpr(4):
                        if n_need > 2 * b:
                            ts = [
                                uniform(
                                    fx.Int32(
                                        fx.ptr_load(
                                            nl_p
                                            + fx.min(fx.Int32(2 * b + i), n_need - 1)
                                        )
                                    )
                                )
                                for i in range(2)
                            ]

                            def ld_b():
                                return [x for i in range(2) for x in ld_row(ts[i])]

                            vs = ld_b()
                            t0 = memrealtime()
                            late = fx.Int32(0)
                            fl_l = fl_s
                            while (bad(vs) != 0) & (late == 0) & (fl_l == 0):
                                rocdl.s_sleep(1)
                                vs = ld_b()
                                fl_l = fx.Int32(
                                    bo.buffer_load(
                                        hlt_rs,
                                        fx.Int32(0),
                                        vec_width=1,
                                        dtype=T.i32,
                                        cache_modifier=CM_DEV,
                                    )
                                )
                                late = (memrealtime() - t0 > TIMEOUT_TICKS).select(
                                    fx.Int32(1), fx.Int32(0)
                                )
                            if (late != 0) & (lane == 0):
                                fail(1, s, fx.Int32(b))
                            for i in range_constexpr(2):
                                quant_row(ts[i], vs[4 * i : 4 * i + 4])
                    rel_wg()
                    if lane == 0:
                        lds_st(
                            ldm.flg.ptr + F_RDY + a,
                            fx.Int32(1),
                        )

                for p in range_constexpr(MAXP):
                    if p < PF_r:
                        # wait until this CTA published unit p + plag (or its last
                        # unit): a hint that the group's
                        # position p is done; the tags decide
                        g_ = fx.Int32(p + 1)
                        gate = (g_ < PF_r).select(
                            g_, has_ru_r.select(fx.Int32(MAXP), PF_r - 1)
                        )
                        spin_lds(
                            lambda i: ldm.flg.ptr + F_PUB + gate, 1, 4, fx.Int32(p)
                        )
                        poll_slot(fx.Int32(8 * p) + k_g, p, None)
                if rt_cnt_r > 0:
                    last_s = 8 * PF_r + (rt_lo_r + rt_cnt_r - 1) // 256
                    poll_slot(rs0_r, MAXP, None)
                    if last_s > rs0_r:
                        poll_slot(last_s, MAXP + 1, None)
                pstore(31)

            # ================= stream waves (0..7): a runtime loop over the wave's
            # items with a window of LA items in
            # flight (loop-carried registers); the reducer / poller run it after their
            # roles with 0 items.
            # Items as NESTED uniform ifs generated by Python recursion (step n's region
            # contains steps n + 1 ...):
            # straight-line code for the waitcnt pass (precise vmcnt for the window), no
            # loop-carried registers, and no
            # instructions at all for items past n_items (a runtime loop with a window
            # made the compiler wait for the
            # whole window every iteration; a flat unroll issued OOB loads for every
            # unused item: ~0.35 us each).
            MAXI = 2 * MAXU + MAXP + MAXR

            def compute(n, G, wv, sv):
                tok_ok = r16 < M
                if G["ok"]:
                    if G["is_gu"]:
                        acc = fx.Vector.filled(4, 0.0, fx.Float32)
                        for c in range_constexpr(4):
                            q = 4 * (4 * wsl + c) + kb
                            xv = fx.Vector(
                                fx.ptr_load(
                                    ldm.xa.ptr + (q * M + tq) * 4,
                                    result_type=fx.Vector.make_type(4, fx.Int32),
                                )
                            )
                            xsv = fx.Int32(fx.ptr_load(ldm.xs.ptr + q * M + tq))
                            xv4 = [
                                tok_ok.select(fx.Int32(xv[i]), fx.Int32(0))
                                for i in range(4)
                            ]
                            sa = sv[c // 2].shrui(fx.Int32(16 * (c % 2)) + 8 * G["h2"])
                            acc = mfma4([wv[c][i] for i in range(4)], xv4, acc, sa, xsv)
                        if tok_ok:
                            fx.ptr_store(
                                acc,
                                ldm.gp.ptr
                                + (
                                    (((G["g_u"] * NS + wsl) * 2 + G["ch"]) * M + tq)
                                    * 16
                                    + 4 * kb
                                ),
                            )
                        rel_wg()
                        if lane == 0:
                            lds_st(
                                ldm.flg.ptr
                                + F_GU
                                + (G["g_u"] * NS + wsl) * 2
                                + G["ch"],
                                fx.Int32(1),
                            )
                    else:
                        a = G["a"]
                        spin_lds(lambda i: ldm.flg.ptr + F_RDY + a, 1, 2, a)
                        acc = fx.Vector.filled(4, 0.0, fx.Float32)
                        for c in range_constexpr(DCH):
                            q = 4 * c + kb
                            av = fx.Vector(
                                fx.ptr_load(
                                    ldm.aq.ptr + ((a * 16 + q) * M + tq) * 4,
                                    result_type=fx.Vector.make_type(4, fx.Int32),
                                )
                            )
                            asv = fx.Int32(
                                fx.ptr_load(ldm.asc.ptr + (a * 16 + q) * M + tq)
                            )
                            av4 = [
                                tok_ok.select(fx.Int32(av[i]), fx.Int32(0))
                                for i in range(4)
                            ]
                            sa = sv[c // 2].shrui(fx.Int32(16 * (c % 2)) + 8 * G["h2"])
                            acc = mfma4([wv[c][i] for i in range(4)], av4, acc, sa, asv)
                        rm = fx.Int64(
                            rocdl.ballot(T.i64, as_ir_value(idv == G["e"]))
                        )  # routes of expert e
                        byte = fx.Int32((rm >> fx.Int64(8 * tq)) & fx.Int64(0xFF))
                        okw = tok_ok & (byte != 0)
                        kk_ = fx.Int32(
                            fx.ctpop((byte & (fx.Int32(0) - byte)) - 1)
                        )  # ctz(byte)
                        yw = fx.Vector.from_elements(
                            [bf16_pair(acc[0], acc[1]), bf16_pair(acc[2], acc[3])],
                            fx.Int32,
                        )
                        if const_expr(
                            push is not None
                        ):  # Straight into the AR#2 RS inbox
                            pt_, prk_, poff_ = push[  # ty: ignore[not-subscriptable]
                                :3
                                # LDS dword offset of the peer table (8 x i64), rank, RS off
                            ]
                            c_ = (
                                16 * G["tile"] + 4 * kb
                            )  # first of this lane's 4 columns
                            ow_ = (
                                c_ // 512
                            )  # owner rank (the same for a tile's 16 columns)
                            fb_ = tq * 8 + (c_ % 512) // 64  # F CTA (token, slice)
                            fa_ = (
                                kk_ * 8 + (c_ % 64) // 8
                            )  # atom in the F CTA's slot (route, 8 columns)
                            dw_ = (
                                poff_
                                + ((((lc & 1) * 8 + prk_) * (64 * 64)) + fb_ * 64 + fa_)
                                * 4
                                + (c_ % 8) // 2
                            )
                            yc0 = (fx.Int32(yw[0]) == -1).select(
                                fx.Int32(0x7FFFFFFF), fx.Int32(yw[0])
                            )
                            yc1 = (fx.Int32(yw[1]) == -1).select(
                                fx.Int32(0x7FFFFFFF), fx.Int32(yw[1])
                            )
                            pv_ = fx.Vector(
                                fx.ptr_load(
                                    ibuf + pt_ + ow_ * 2,
                                    result_type=fx.Vector.make_type(2, fx.Int32),
                                )
                            )
                            pb_ = (fx.Int64(fx.Int32(pv_[1])) << fx.Int64(32)) | (
                                fx.Int64(fx.Int32(pv_[0])) & fx.Int64(0xFFFFFFFF)
                            )
                            plo_ = fx.Int32(
                                rocdl.readfirstlane(T.i32, fx.Int32(pv_[0]).ir_value())
                            )
                            phi_ = fx.Int32(
                                rocdl.readfirstlane(T.i32, fx.Int32(pv_[1]).ir_value())
                            )
                            prs_ = bo.create_buffer_resource_from_addr(
                                (fx.Int64(phi_) << fx.Int64(32))
                                | (fx.Int64(plo_) & fx.Int64(0xFFFFFFFF)),
                                num_records_bytes=0x40000000,
                            )
                            bo.buffer_store(
                                fx.Vector.from_elements([yc0, yc1], fx.Int32),
                                prs_,
                                okw.select(dw_, fx.Int32(OOB)),
                                cache_modifier=17,
                            )

            def step(n, win):
                if const_expr(n < MAXI):
                    if fx.Int32(n) < n_items_w:
                        nw = issue(geo(fx.Int32(n + LA))) if n + LA < MAXI else []
                        G = geo(fx.Int32(n))
                        cur = win[0:6]
                        compute(
                            fx.Int32(n),
                            G,
                            [fx.Vector(cur[c]) for c in range(4)],
                            [fx.Int32(cur[4]), fx.Int32(cur[5])],
                        )
                        step(n + 1, win[6:] + nw)

            step(0, win)
            pstore(3)

        if k_wid < NW:
            a_body()
        else:
            for _ in range_constexpr(NBAR_A):
                raw_bar()
        raw_bar()  # A -> MoE in this CTA: A's LDS areas are free
        pst(6)
        if fx.Int32(fx.ptr_load(ibuf + P1_AB)) == 0:
            moe_body()
        else:
            wg_sync()
        raw_bar()

    return phase, NBAR_A + 3  # barriers of the phase (A, A -> MoE, MoE P5, end)


class AMoEWorkspace:
    """A's tagged buffers (STW, PWB, TB parity) + the MoE hop buffer H + IDT (64), AMX (256 x 8), XQ (4096), XS (1024)
    tagged words; one LC (epoch) and one health area for both parts. Tag 0 = 'launch -1' at LC 0."""

    def __init__(self, dev):
        import torch

        self.a = A1Workspace(dev)
        self.m = MoEWorkspace(dev)
        self.IDT = torch.zeros(NR, dtype=torch.int64, device=dev)
        self.AMX = torch.zeros(GRID * MMAX, dtype=torch.int64, device=dev)
        self.XQ = torch.zeros(
            8 * 4096, dtype=torch.int64, device=dev
        )  # up to 8 per-XCD copies
        self.XS = torch.zeros(8 * 1024, dtype=torch.int64, device=dev)
        self.lc = self.a.lc
        self.hlt = self.a.hlt
        self.dbg = torch.zeros(GRID * 16 * ST_SLOTS * 2, dtype=torch.int32, device=dev)

    def nbytes(self):
        return self.a.nbytes() + sum(
            t.numel() * t.element_size()
            for t in (self.m.H, self.IDT, self.AMX, self.XQ, self.XS)
        )

    def health(self):
        return self.a.health()
