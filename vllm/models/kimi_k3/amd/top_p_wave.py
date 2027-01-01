# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi's 32-slice top-p mask on gfx950.

Adapted from amd-kernels sampling/top_p_mask_f32_v163840/kernel.py in
the K3.1 ROCm image. See akr_sampling._prepare_wave for the source digest.
The original reduces eight pivots on one wave and handles two normalizers.
Here four waves reduce two pivots each, using contiguous workspace rows.
At S=32 both normalizers are identical. A single state preserves all five
rounds of Triton's ladder. The final tie prefix contains only exact integer
counts and can be reduced in parallel. Masked columns retain token order.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from amd_kernels.common import buffer_ops
from amd_kernels.sampling.top_p_mask_f32_v163840.kernel import (
    C_COLLAPSE,
    C_UNIFORM,
    CNT_WORDS,
    EPS,
    FIELDS,
    I64,
    INF,
    MAX_ROWS,
    NF,
    NSTATE,
    NT,
    PARTS_AT,
    ROUNDS,
    ROW_WORDS,
    SC1,
    TINY,
    F,
    V,
    _atomic,
    _bf,
    _bi,
    _exp,
    _fmax,
    _fmin,
    _gptr_i32,
    _ladder,
    _lane_val,
    _launder,
    _popc,
    _uni,
    _wmax,
    _wmin,
    _wsum,
    _wtree,
    _xred,
    _xsum,
)
from amd_kernels.sampling.top_p_mask_f32_v163840.kernel import (
    I as I32,
)
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec


def prepare(device: torch.device):
    """Own a separate persistent workspace for serialized sampler calls."""
    from amd_kernels.sampling.top_p_mask_f32_v163840.host import _run_compiled

    exe = build()
    words = MAX_ROWS * (ROW_WORDS + CNT_WORDS)
    ws = torch.zeros(words, dtype=torch.int32, device=device)

    def mask(logits: torch.Tensor, p: torch.Tensor) -> None:
        _run_compiled(
            exe,
            logits.data_ptr(),
            logits.stride(0),
            p.data_ptr(),
            ws.data_ptr(),
            logits.shape[0],
            256,
            torch.cuda.current_stream(),
        )

    # Compile before capture. The output is private, and a uniform row
    # exercises the last-workgroup counter reset without a search.
    x = torch.zeros((8, V), dtype=torch.float32, device=device)
    mask(x, torch.full((8,), 0.95, dtype=torch.float32, device=device))
    torch.accelerator.synchronize(device)
    return mask


def _poll(addr):
    return I32(
        _llvm.LoadOp(
            T.i32,
            _gptr_i32(addr).llvm_ptr,
            alignment=4,
            ordering=_llvm.AtomicOrdering.monotonic,
            syncscope="agent",
        ).result
    )


def build():
    S = 32
    L = V // S
    NQ = 3
    NCH = 1
    NW = NQ * NF * 8
    name = "k31_top_p_wave_s32"
    COMB = (4, 2, 1, 16, 8)

    @fx.struct
    class Shared:
        rr: fx.Array[fx.Int32, 3 * NF]
        tr: fx.Array[fx.Int32, NQ * 2048]
        red: fx.Array[fx.Int32, 8 * 4]
        wm: fx.Array[fx.Int32, NW]
        wn: fx.Array[fx.Int32, NW]
        wc: fx.Array[fx.Int32, NW]
        cm: fx.Array[fx.Int32, NQ * NF]
        cn: fx.Array[fx.Int32, NQ * NF]
        rk: fx.Array[fx.Int32, NQ * 8]
        st: fx.Array[fx.Int32, NSTATE + 1]

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        arg_x: fx.Int64,  # fp32 [n, >= V] logits, masked in place
        i32_sx: fx.Int32,  # row stride (elements)
        arg_p: fx.Int64,  # fp32 [n] top-p
        arg_ws: fx.Int64,  # workspace, zeroed once
        i32_n: fx.Int32,
    ):
        tx = fx.thread_idx.x
        lane = tx % 64
        wave = I32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        smem = fx.SharedAllocator().allocate(Shared).peek()
        wg = fx.block_idx.x
        row = wg % 8 + (wg // 8 // S) * 8
        sl = wg // 8 % S
        row_ok = row < i32_n
        row_c = row_ok.select(row, I32(0))
        pres = buffer_ops.create_buffer_resource_from_addr(
            arg_p + I64(row_c) * 4, num_records_bytes=4
        )
        p = _uni(
            row_ok.select(
                I32(buffer_ops.buffer_load(pres, 0, vec_width=1, dtype=I32)).bitcast(F),
                F(1.0),
            )
        )
        wsr = arg_ws + I64(row_c) * (ROW_WORDS * 4)
        cnt_addr = arg_ws + MAX_ROWS * ROW_WORDS * 4 + I64(row_c) * (CNT_WORDS * 4)
        ws = buffer_ops.create_buffer_resource_from_addr(
            wsr, num_records_bytes=ROW_WORDS * 4
        )
        is_t0 = tx == 0

        def read_state():
            state = {k: _bf(I32(smem.st.ptr[i])) for i, k in enumerate(FIELDS)}
            return state, I32(smem.st.ptr[NSTATE])

        if p < F(1.0):
            xr = buffer_ops.create_buffer_resource_from_addr(
                arg_x + (I64(row_c) * I64(i32_sx) + I64(sl * L)) * 4,
                num_records_bytes=L * 4,
            )
            x = []
            for q in range_constexpr(NQ):
                v = Vec(
                    buffer_ops.buffer_load(
                        xr, q * 2048 + tx * 4, vec_width=4, dtype=I32
                    )
                )
                for j in range_constexpr(4):
                    x.append(
                        ((tx * 4 + (q * 2048 + j)) < L).select(
                            I32(v[j]).bitcast(F), F(-INF)
                        )
                    )

            # ---- 1. slice stats over 8192-column chunks (the 4-column load layout is
            # Triton's stats layout)
            m = F(-INF)
            es = F(0.0)
            mn = F(INF)
            cnt = I32(0)
            for k in range_constexpr(NCH):
                regs = [
                    (rp, j)
                    for rp in range_constexpr(4)
                    for j in range_constexpr(4)
                    if 4 * k + rp < NQ
                ]
                cm = F(-INF)
                for rp, j in regs:
                    cm = _fmax(cm, x[(4 * k + rp) * 4 + j])
                cm = _wmax(cm)
                if lane == 0:
                    smem.red.ptr[wave] = _bi(cm)
                fx.gpu.barrier()
                for w in range_constexpr(8):
                    cm = _fmax(cm, _bf(I32(smem.red.ptr[w])))
                nm = _uni(_fmax(m, cm))
                rescale = (m == F(-INF)).select(F(0.0), _exp(m - nm))
                e = {}
                for rp, j in regs:
                    xv = x[(4 * k + rp) * 4 + j]
                    e[(rp, j)] = (xv > F(-INF)).select(_exp(xv - nm), F(0.0))

                def ev(rp, j):
                    return e.get((rp, j), F(0.0))  # noqa: B023

                def half(j0):
                    return (ev(0, j0) + ev(0, j0 + 2) + (ev(1, j0) + ev(1, j0 + 2))) + (
                        ev(2, j0) + ev(2, j0 + 2) + (ev(3, j0) + ev(3, j0 + 2))
                    )

                part = _wsum(half(0) + half(1))
                tm = F(INF)
                tc = I32(0)
                for rp, j in regs:
                    xv = x[(4 * k + rp) * 4 + j]
                    tm = _fmin(tm, (xv > F(-INF)).select(xv, F(INF)))
                    tc = tc + _popc(xv > F(-INF))
                tm = _wmin(tm)
                if lane == 0:
                    smem.red.ptr[8 + wave] = _bi(part)
                    smem.red.ptr[16 + wave] = _bi(tm)
                    smem.red.ptr[24 + wave] = tc
                fx.gpu.barrier()
                csum = _wtree(
                    [_bf(I32(smem.red.ptr[8 + w])) for w in range_constexpr(8)]
                )
                for w in range_constexpr(8):
                    tm = _fmin(tm, _bf(I32(smem.red.ptr[16 + w])))
                tcs = I32(0)
                for w in range_constexpr(8):
                    tcs = tcs + I32(smem.red.ptr[24 + w])
                es = _uni(es * rescale) + _uni(csum)
                m = nm
                mn = _fmin(mn, _uni(tm))
                cnt = cnt + _uni(tcs)
            if is_t0:
                buffer_ops.buffer_store(
                    Vec.from_elements([_bi(m), _bi(es), _bi(mn), _bi(cnt.to(F))], I32),
                    ws,
                    sl * 4,
                    cache_modifier=SC1,
                )
            fx.rocdl.s_waitcnt(vmcnt=0)
            fx.gpu.barrier()
            if is_t0:
                _atomic(cnt_addr, _llvm.AtomicBinOp.add, 1)
                seen = _poll(cnt_addr)
                while seen < S:
                    seen = _poll(cnt_addr)
            fx.gpu.barrier()

            # ---- 2. row stats: lane l holds slice l % S (every wave)
            sv = Vec(
                buffer_ops.buffer_load(
                    ws, (lane % S) * 4, vec_width=4, dtype=I32, cache_modifier=SC1
                )
            )
            m_s, es_s, mn_s, c_s = (
                I32(sv[0]).bitcast(F),
                I32(sv[1]).bitcast(F),
                I32(sv[2]).bitcast(F),
                I32(sv[3]).bitcast(F),
            )
            M = _uni(_xred(m_s, _fmax, lane))
            w_s = (m_s == F(-INF)).select(F(0.0), _exp(m_s - M))
            prod = es_s * w_s
            zl = _xsum(_launder(prod), (16, 8, 4, 2, 1), lane)
            z = _lane_val(zl, 0)
            mnr = _uni(_xred(mn_s, _fmin, lane))
            cr = _uni(_xred((lane < S).select(c_s, F(0.0)), lambda a, b: a + b, lane))
            hi = F(1.0) / z
            lo = _fmax(_exp(mnr - M) / z, F(TINY))
            run = ~((z <= F(0.0)) | (cr < F(1.0))) & ~(hi <= lo * F(C_UNIFORM))

            # Transpose the probabilities from stats layout to round layout.
            for q in range_constexpr(NQ):
                for j in range_constexpr(4):
                    smem.tr.ptr[q * 2048 + tx * 4 + j] = _bi(_exp(x[q * 4 + j] - M) / z)
            if is_t0:
                init = dict(
                    lo=lo,
                    hi=hi,
                    best=F(-1.0),
                    best_mass=F(0.0),
                    best_minl=F(1.0),
                    best_nmin=F(0.0),
                    best_fin=F(-1.0),
                    done=F(0.0),
                    nomask=F(0.0),
                    pivot=F(0.0),
                    dup=F(1.0),
                    numdup=F(1.0),
                    numkeep=F(1.0),
                    fin=F(-1.0),
                )
                for i, k in enumerate(FIELDS):
                    smem.st.ptr[i] = _bi(init[k])
                smem.st.ptr[NSTATE] = I32(1)
            fx.gpu.barrier()
            pr = [
                I32(smem.tr.ptr[q * 2048 + tx + 512 * r]).bitcast(F)
                for q in range_constexpr(NQ)
                for r in range_constexpr(4)
            ]

            # ---- 4. rounds
            for jr in range_constexpr(ROUNDS):
                stv, nbar = read_state()
                live = run & (stv["done"] == F(0.0))
                if live:
                    pv = _ladder(stv["lo"], stv["hi"])
                    for i in range_constexpr(-(-NW // NT)):
                        if tx + i * NT < NW:
                            smem.wm.ptr[tx + i * NT] = I32(0)
                            smem.wn.ptr[tx + i * NT] = _bi(F(INF))
                            smem.wc.ptr[tx + i * NT] = I32(0)
                    fx.gpu.barrier()
                    # per (chunk, pivot): this wave's mass and minimum above the
                    # pivot, skipped when no lane has any
                    for q in range_constexpr(NQ):
                        prq = [pr[q * 4 + r] for r in range_constexpr(4)]
                        pmax = _fmax(_fmax(prq[0], prq[1]), _fmax(prq[2], prq[3]))
                        for f in range_constexpr(NF):
                            if _popc(pmax > pv[f]) > 0:
                                ab = [prq[r] > pv[f] for r in range_constexpr(4)]
                                lf = [
                                    ab[r].select(prq[r], F(0.0))
                                    for r in range_constexpr(4)
                                ]
                                msum = _wsum((lf[0] + lf[2]) + (lf[1] + lf[3]))
                                mf = [
                                    ab[r].select(prq[r], F(INF))
                                    for r in range_constexpr(4)
                                ]
                                mmin = _wmin(
                                    _fmin(_fmin(mf[0], mf[1]), _fmin(mf[2], mf[3]))
                                )
                                if lane == 0:
                                    smem.wm.ptr[(q * NF + f) * 8 + wave] = _bi(msum)
                                    smem.wn.ptr[(q * NF + f) * 8 + wave] = _bi(mmin)
                    fx.gpu.barrier()
                    if tx < NQ * NF:
                        smem.cm.ptr[tx] = _bi(
                            _wtree(
                                [
                                    _bf(I32(smem.wm.ptr[tx * 8 + w]))
                                    for w in range_constexpr(8)
                                ]
                            )
                        )
                        tmn = F(INF)
                        for w in range_constexpr(8):
                            tmn = _fmin(tmn, _bf(I32(smem.wn.ptr[tx * 8 + w])))
                        smem.cn.ptr[tx] = _bi(tmn)
                    fx.gpu.barrier()
                    # per (chunk, pivot): the count within 1e-9 of the chunk's minimum
                    for q in range_constexpr(NQ):
                        prq = [pr[q * 4 + r] for r in range_constexpr(4)]
                        for f in range_constexpr(NF):
                            tmn = _bf(I32(smem.cn.ptr[q * NF + f]))
                            if tmn < F(INF):
                                c = I32(0)
                                for r in range_constexpr(4):
                                    c = c + _popc(
                                        (prq[r] > pv[f])
                                        & (fx.math.absf(prq[r] - tmn) < F(EPS))
                                    )
                                if lane == 0:
                                    smem.wc.ptr[(q * NF + f) * 8 + wave] = c
                    fx.gpu.barrier()
                    if tx < NF:
                        mass = F(0.0)
                        minl = F(1.0)
                        nmin = F(0.0)
                        for q in range_constexpr(NQ):
                            tc = I32(0)
                            for w in range_constexpr(8):
                                tc = tc + I32(smem.wc.ptr[(q * NF + tx) * 8 + w])
                            tcf = tc.to(F)
                            tmn = _bf(I32(smem.cn.ptr[q * NF + tx]))
                            mass = mass + _bf(I32(smem.cm.ptr[q * NF + tx]))
                            is_new = tmn < minl
                            is_same = fx.math.absf(tmn - minl) < F(EPS)
                            nmin = is_new.select(
                                tcf, nmin + is_same.select(tcf, F(0.0))
                            )
                            minl = _fmin(minl, tmn)
                        buffer_ops.buffer_store(
                            Vec.from_elements(
                                [_bi(mass), _bi(minl), _bi(nmin), I32(0)], I32
                            ),
                            ws,
                            PARTS_AT + ((jr * NF + tx) * S + sl) * 4,
                            cache_modifier=SC1,
                        )
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    fx.gpu.barrier()
                    if is_t0:
                        _atomic(cnt_addr, _llvm.AtomicBinOp.add, 1)
                        seen = _poll(cnt_addr)
                        while seen < (nbar + 1) * S:
                            seen = _poll(cnt_addr)
                    fx.gpu.barrier()
                    # Each of four waves combines two independent pivots.
                    if wave < 4:
                        pvv = Vec(
                            buffer_ops.buffer_load(
                                ws,
                                PARTS_AT + (jr * S * NF + tx) * 4,
                                vec_width=4,
                                dtype=I32,
                                cache_modifier=SC1,
                            )
                        )
                        ms_, mls, nms = (
                            I32(pvv[0]).bitcast(F),
                            I32(pvv[1]).bitcast(F),
                            I32(pvv[2]).bitcast(F),
                        )
                        msum = _xsum(ms_, COMB, lane)
                        gmn = _xred(mls, _fmin, lane, S)
                        nsum = _xred(
                            (fx.math.absf(mls - gmn) < F(EPS)).select(nms, F(0.0)),
                            lambda a, b: a + b,
                            lane,
                            S,
                        )
                        if lane % S == 0:
                            smem.rr.ptr[tx // S] = _bi(msum)
                            smem.rr.ptr[NF + tx // S] = _bi(gmn)
                            smem.rr.ptr[2 * NF + tx // S] = _bi(nsum)
                    fx.gpu.barrier()
                    if wave == 0:
                        cmass = [_bf(I32(smem.rr.ptr[f])) for f in range_constexpr(NF)]
                        cgmin = [
                            _bf(I32(smem.rr.ptr[f + NF])) for f in range_constexpr(NF)
                        ]
                        cnmin = [
                            _bf(I32(smem.rr.ptr[f + 2 * NF]))
                            for f in range_constexpr(NF)
                        ]
                        ge = [cmass[f] >= p for f in range_constexpr(NF)]
                        okf = [
                            ge[f]
                            & (fx.math.fma(cgmin[f] * F(-1.0), cnmin[f], cmass[f]) < p)
                            for f in range_constexpr(NF)
                        ]
                        ok_idx = I32(-1)
                        ge_idx = I32(-1)
                        for f in range_constexpr(NF):
                            ok_idx = okf[f].select(I32(f), ok_idx)
                            ge_idx = ge[f].select(I32(f), ge_idx)

                        def pick(vals, idx, default):
                            out = default
                            for f in range_constexpr(NF):
                                out = (idx == f).select(vals[f], out)
                            return out

                        hit_any = ok_idx >= 0
                        s_ = dict(stv)
                        pg = pv
                        bp = pick(pg, ge_idx, F(0.0))
                        upd = live & (ge_idx >= 0) & (bp > s_["best"])
                        s_["best"] = upd.select(bp, s_["best"])
                        s_["best_mass"] = upd.select(
                            pick(cmass, ge_idx, F(0.0)), s_["best_mass"]
                        )
                        s_["best_minl"] = upd.select(
                            pick(cgmin, ge_idx, F(0.0)), s_["best_minl"]
                        )
                        s_["best_nmin"] = upd.select(
                            pick(cnmin, ge_idx, F(0.0)), s_["best_nmin"]
                        )
                        s_["best_fin"] = upd.select(
                            (ge_idx + jr * NF).to(F), s_["best_fin"]
                        )
                        hit = live & hit_any
                        nlo = s_["lo"]
                        nhi = s_["hi"]
                        for f in range_constexpr(NF):
                            nlo = _fmax(nlo, ge[f].select(pg[f], F(-INF)))
                            nhi = _fmin(nhi, ge[f].select(F(INF), pg[f]))
                        if const_expr(jr == ROUNDS - 1):
                            stop = live & ~hit_any
                        else:
                            stop = live & ~hit_any & ~(nhi > nlo * F(C_COLLAPSE))
                        fall = stop & (s_["best"] > F(0.0))
                        pivot = hit.select(
                            pick(pg, ok_idx, F(0.0)), fall.select(s_["best"], F(0.0))
                        )
                        sel_mass = hit.select(
                            pick(cmass, ok_idx, F(0.0)),
                            fall.select(s_["best_mass"], F(0.0)),
                        )
                        dup = hit.select(
                            pick(cgmin, ok_idx, F(1.0)),
                            fall.select(s_["best_minl"], F(1.0)),
                        )
                        numdup = hit.select(
                            pick(cnmin, ok_idx, F(1.0)),
                            fall.select(s_["best_nmin"], F(1.0)),
                        )
                        chosen = hit | fall
                        nomask = chosen.select(
                            (pivot * z >= F(1.0)).select(F(1.0), F(0.0)),
                            (stop & ~fall).select(F(1.0), F(0.0)),
                        )
                        qv = _fmax(sel_mass - p, F(0.0)) / dup
                        numkeep = chosen.select(
                            _fmin(
                                _fmax(numdup - qv.to(fx.Uint32).to(F), F(1.0)), numdup
                            ),
                            F(1.0),
                        )
                        adv = live & ~hit
                        s_["lo"] = adv.select(nlo, s_["lo"])
                        s_["hi"] = adv.select(nhi, s_["hi"])
                        s_["fin"] = hit.select((ok_idx + jr * NF).to(F), s_["fin"])
                        s_["done"] = live.select(
                            (hit | stop).select(F(1.0), F(0.0)), s_["done"]
                        )
                        for k_, v_ in (
                            ("nomask", nomask),
                            ("pivot", pivot),
                            ("dup", dup),
                            ("numdup", numdup),
                            ("numkeep", numkeep),
                        ):
                            s_[k_] = live.select(v_, s_[k_])
                        if lane == 0:
                            for i, k in enumerate(FIELDS):
                                smem.st.ptr[i] = _bi(s_[k])
                            smem.st.ptr[NSTATE] = nbar + 1
                    fx.gpu.barrier()

            # ---- 5. mask
            stv, _ = read_state()
            masked = run & (stv["nomask"] == F(0.0))
            ties_t = masked & (stv["numkeep"] < stv["numdup"])
            simple_t = masked & ~ties_t & (stv["pivot"] < hi)
            if simple_t:
                piv5 = stv["pivot"]
                for q in range_constexpr(NQ):
                    for r in range_constexpr(4):
                        col = tx + (q * 2048 + 512 * r)
                        drop = simple_t & ~(pr[q * 4 + r] > piv5)
                        buffer_ops.buffer_store(
                            _bi(F(-INF)), xr, drop.select(col, I32(L))
                        )
            # the rest (ties, or a pivot at the max probability): Triton's mask on the
            # 4-column layout
            cplx_t = masked & ~simple_t
            if cplx_t:
                pivot_t = stv["pivot"]
                dup_t = stv["dup"]
                numkeep_t = stv["numkeep"]
                fin_t = stv["fin"]
                fin_t = (fin_t < F(0.0)).select(stv["best_fin"], fin_t)
                fr = (fin_t / F(8.0)).to(I32)
                fsl = (fin_t - fr.to(F) * F(8.0)).to(I32)
                # Exact integers up to 163840. Sum counts before this slice.
                s2 = lane % S
                pvv = Vec(
                    buffer_ops.buffer_load(
                        ws,
                        PARTS_AT + ((fr * NF + fsl) * S + s2) * 4,
                        vec_width=4,
                        dtype=I32,
                        cache_modifier=SC1,
                    )
                )
                same = fx.math.absf(I32(pvv[1]).bitcast(F) - dup_t) < F(EPS)
                dc = ((s2 < sl) & same).select(I32(pvv[2]).bitcast(F), F(0.0))
                prec = _xsum(dc, COMB, lane)
                xc = []
                for q in range_constexpr(NQ):
                    v = Vec(
                        buffer_ops.buffer_load(
                            xr, q * 2048 + tx * 4, vec_width=4, dtype=I32
                        )
                    )
                    for j in range_constexpr(4):
                        xc.append(
                            ((tx * 4 + (q * 2048 + j)) < L).select(
                                I32(v[j]).bitcast(F), F(-INF)
                            )
                        )
                prob = [_exp(xc[i] - M) / z for i in range_constexpr(NQ * 4)]
                dm = [ties_t & (prob[i] == dup_t) for i in range_constexpr(NQ * 4)]
                for q in range_constexpr(NQ):
                    cq = I32(0)
                    for j in range_constexpr(4):
                        cq = cq + _popc(dm[q * 4 + j])
                    if lane == 0:
                        smem.rk.ptr[q * 8 + wave] = cq
                fx.gpu.barrier()
                chunk_base = I32(0)
                for q in range_constexpr(NQ):
                    before = I32(0)
                    tot = I32(0)
                    for w in range_constexpr(8):
                        cw = I32(smem.rk.ptr[q * 8 + w])
                        before = before + (wave > w).select(cw, I32(0))
                        tot = tot + cw
                    lanes_before = I32(0)
                    for j in range_constexpr(4):
                        bal = I64(fx.rocdl.ballot(T.i64, dm[q * 4 + j]))
                        mb = I32(
                            _llvm.call_intrinsic(
                                T.i32,
                                "llvm.amdgcn.mbcnt.lo",
                                [bal.to(I32).ir_value(), I32(0).ir_value()],
                                [],
                                [],
                            )
                        )
                        mb = I32(
                            _llvm.call_intrinsic(
                                T.i32,
                                "llvm.amdgcn.mbcnt.hi",
                                [(bal >> I64(32)).to(I32).ir_value(), mb.ir_value()],
                                [],
                                [],
                            )
                        )
                        lanes_before = lanes_before + mb
                    own = I32(0)
                    outv = []
                    for j in range_constexpr(4):
                        k_i = q * 4 + j
                        own = own + dm[k_i].select(I32(1), I32(0))
                        rank = (chunk_base + before + lanes_before + own).to(F) + prec
                        kd = ((prob[k_i] > pivot_t) | (xc[k_i] == M)) & (
                            ~dm[k_i] | (rank <= numkeep_t)
                        )
                        outv.append(kd.select(_bi(xc[k_i]), _bi(F(-INF))))
                    chunk_base = chunk_base + tot
                    buffer_ops.buffer_store(
                        Vec.from_elements(outv, I32),
                        xr,
                        cplx_t.select(q * 2048 + tx * 4, I32(L)),
                    )

            # ---- the last workgroup of the row out resets the counters (every
            # workgroup passed its last poll)
            if is_t0:
                t = _atomic(cnt_addr + 4, _llvm.AtomicBinOp.add, 1)
                if t == S - 1:
                    _atomic(cnt_addr, _llvm.AtomicBinOp.xchg, 0)
                    _atomic(cnt_addr + 4, _llvm.AtomicBinOp.xchg, 0)

    @flyc.jit
    def launch_top_p_mask(
        arg_x: fx.Int64,
        i32_sx: fx.Int32,
        arg_p: fx.Int64,
        arg_ws: fx.Int64,
        i32_n: fx.Int32,
        i32_grid: fx.Int32,
        stream: fx.Stream,
    ):
        # Up to eight rows, with all 32 slices of each row co-resident.
        kernel(
            arg_x,
            i32_sx,
            arg_p,
            arg_ws,
            i32_n,
            value_attrs={
                "rocdl.waves_per_eu": 4,
                "rocdl.flat_work_group_size": f"{NT},{NT}",
            },
        ).launch(grid=(fx.Int64(i32_grid), 1, 1), block=(NT, 1, 1), stream=stream)

    return launch_top_p_mask
