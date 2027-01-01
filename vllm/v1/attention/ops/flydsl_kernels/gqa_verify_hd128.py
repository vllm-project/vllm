# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlyDSL length-balanced split-KV verify attention for gfx950 on GQA=8,
HEAD_DIM=128 full-attention layers with FP8 e4m3 paged KV and BF16 Q/O.

100% BF16-Q compliant (exact FP8->BF16 upcast via cvt_scalef32_pk_bf16_fp8,
BF16 16x16x32 MFMAs). Uses 1 wave per KV head (NT=ceil(8*ql/16) <= 5 tiles for
ql <= 9, zero s_barrier(), wave-private LDS), length-balanced across 4*num_cus
workgroups via a device-side Triton balance_map computed once per step.
"""

import functools

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units
from vllm.v1.attention.ops.flydsl_kernels import is_flydsl_available

QL_MAX = 9  # up to K=8 spec decode (9 query tokens)
GQA = 8
HD = 128
HALF_HD = 64
CHUNK = 32
NS = 2
LOG2E = 1.4426950408889634
RESCALE = 8.0
M_INIT = -1.0e30
LDS_CU = 160 * 1024
PAGE_SIZES = (16, 32, 64, 128)


def supports_layer(
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    sliding_window: tuple[int, int],
    alibi_slopes: torch.Tensor | None,
    sinks: torch.Tensor | None,
    logits_soft_cap: float,
    kv_cache_dtype: str,
) -> bool:
    if not (
        head_size == HD
        and num_heads == GQA * num_kv_heads
        and num_kv_heads <= 16
        and sliding_window == (-1, -1)
        and alibi_slopes is None
        and sinks is None
        and not logits_soft_cap
        and kv_cache_dtype in ("fp8", "fp8_e4m3")
    ):
        return False
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return False
    return is_flydsl_available()


def _build_launcher(
    kvh: int,
    kv_s0: int,
    kv_s1: int,
    kv_s2: int,
    scale: float,
    wg_per_cu: int,
    addr64: bool,
    ql: int,
    page: int,
):
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import llvm
    from flydsl._mlir.dialects import rocdl as _rocdl
    from flydsl.expr import arith, range_constexpr
    from flydsl.expr import math as fmath
    from flydsl.expr.typing import T

    from vllm.v1.attention.ops.flydsl_kernels.buffer_utils import (
        buffer_view,
        load_vec,
        store_vec,
    )

    def _raw(v):
        return v if isinstance(v, ir.Value) else v.ir_value()

    def _f32(v):
        return arith.constant(float(v), type=T.f32)

    def _fence():
        fx.rocdl.sched_barrier(0x78F)

    def _swap(op_name, x):
        i32 = ir.IntegerType.get_signless(32)
        pair = ir.Type.parse("!llvm.struct<(i32, i32)>")
        raw = _raw(x)
        sw = getattr(_rocdl, op_name)(pair, raw, raw, False, True)
        return llvm.extractvalue(i32, sw, [0]), llvm.extractvalue(i32, sw, [1])

    def _allreduce_groups(x_f32, use_max):
        v = _raw(x_f32)
        for op in ("permlane32_swap", "permlane16_swap"):
            bits = arith.bitcast(T.i32, v)
            a, b = _swap(op, bits)
            fa = arith.bitcast(T.f32, a)
            fb = arith.bitcast(T.f32, b)
            v = arith.maximumf(fa, fb) if use_max else arith.addf(fa, fb)
        return v

    def _cvt8(lo_word, hi_word):
        one = _f32(1.0)
        parts = []
        for w in (lo_word, hi_word):
            for sel in (False, True):
                pr = _rocdl.cvt_scalef32_pk_bf16_fp8(
                    T.vec(2, T.bf16), _raw(w), one, sel
                )
                parts.append(fx.Vector(pr).bitcast(fx.Int32)[0])
        return _raw(fx.Vector.from_elements(parts, fx.Int32).bitcast(fx.BFloat16))

    def _global_load16(addr):
        ptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), _raw(addr)).result
        return llvm.LoadOp(T.vec(4, T.i32), ptr, alignment=16).result

    def _sload(view, index):
        return fx.rocdl.s_buffer_load(fx.get_iter(view), index)

    def _v2(x):
        return fx.Vector.from_elements([fx.Float32(x), fx.Float32(x)], fx.Float32)

    def _half(vec4, hi):
        return fx.Vector(vec4, shape=4, dtype=fx.Float32).shuffle(
            fx.Vector(vec4, shape=4, dtype=fx.Float32), [2, 3] if hi else [0, 1]
        )

    def _max4(vec):
        return arith.maximumf(
            arith.maximumf(_raw(vec[0]), _raw(vec[1])),
            arith.maximumf(_raw(vec[2]), _raw(vec[3])),
        )

    assert 1 <= ql <= QL_MAX
    assert page in PAGE_SIZES
    NT = (GQA * ql + 15) // 16
    O_END = 8 * NT
    N_END = O_END + NT
    T_END = N_END + NT
    L_END = T_END + NT
    LOADS_PER_SLOT = 8
    PIDS_PER_SLOT = 2 if page == 16 else 1
    heads = GQA * kvh
    lds_wave = 2 * CHUNK * HD
    exp_scale = float(scale) * LOG2E
    s0w, s1w = kv_s0 // 4, kv_s1 // 4

    @fx.struct
    class Lds:
        v: fx.Array[
            fx.Int8,
            max(kvh * lds_wave, LDS_CU // wg_per_cu - 1024)
            if wg_per_cu > 0
            else kvh * lds_wave,
            16,
        ]

    @flyc.kernel(name="gqa_verify_hd128_fly")
    def kernel(
        q: fx.Tensor,
        k: fx.Tensor,
        v: fx.Tensor,
        table: fx.Tensor,
        seqlens: fx.Tensor,
        cu_q: fx.Tensor,
        kd: fx.Tensor,
        part: fx.Tensor,
        maxi: fx.Tensor,
        den: fx.Tensor,
        wgmap: fx.Tensor,
        splits: fx.Int32,
        t_stride: fx.Int32,
        q_s0: fx.Int32,
        max_q_row: fx.Int32,
    ):
        work = fx.block_idx.x
        tid = fx.thread_idx.x
        h = tid // 64
        lane = tid % 64
        g = lane // 16
        li = lane % 16

        wm_v = buffer_view(wgmap, fx.Int32)
        seq = _sload(wm_v, work * 4)
        bal_begin = _sload(wm_v, work * 4 + 1)
        bal_end = _sload(wm_v, work * 4 + 2)

        q_v = buffer_view(q, fx.BFloat16, 8)
        tb_v = buffer_view(table, fx.Int32)
        if fx.const_expr(addr64):
            k_addr = fx.Int64(fx.ptrtoint(fx.get_iter(k)))
            v_addr = fx.Int64(fx.ptrtoint(fx.get_iter(v)))
        else:
            k_v = buffer_view(k, fx.Int32, 4)
            v_v = buffer_view(v, fx.Int32, 4)
        p_v = buffer_view(part, fx.Float32, 4)
        m_v = buffer_view(maxi, fx.Float32)
        d_v = buffer_view(den, fx.Float32)

        kvlen = _sload(buffer_view(seqlens, fx.Int32), seq)
        cu_q_v = buffer_view(cu_q, fx.Int32)
        q_start = _sload(cu_q_v, seq)
        q_end = _sload(cu_q_v, seq + 1)
        row_ql = q_end - q_start
        row_ql = (row_ql > 0).select(row_ql, fx.Int32(0))
        row_ql = (row_ql < ql).select(row_ql, fx.Int32(ql))
        max_t = (row_ql > 1).select(row_ql - 1, fx.Int32(0))
        kd_bits = _sload(buffer_view(kd, fx.Int32), fx.Int32(0))
        c_scale = arith.mulf(arith.bitcast(T.f32, _raw(kd_bits)), _f32(exp_scale))
        ctx = kvlen - row_ql
        last_page = (kvlen - 1) // page
        last_page = (last_page > 0).select(last_page, fx.Int32(0))
        nchunks = (kvlen + CHUNK - 1) // CHUNK
        last_chunk = (nchunks > 0).select(nchunks - 1, fx.Int32(0))

        begin = bal_begin
        end = (bal_end < nchunks).select(bal_end, nchunks)
        begin = (begin < end).select(begin, end)
        start = begin
        interior = (ctx + 1) // CHUNK
        interior = (interior < end).select(interior, end)
        interior = (interior > start).select(interior, start)
        row_base = seq * t_stride

        def col_tok(n):
            t = n // GQA
            t = (t < max_t).select(t, max_t)
            return t

        qf = []
        for nt in range_constexpr(NT):
            n = li + 16 * nt
            qrow = q_start + col_tok(n)
            qrow = (qrow < max_q_row).select(qrow, max_q_row)
            qrow = (qrow > 0).select(qrow, fx.Int32(0))
            qhead = h * GQA + (n % GQA)
            for hd_half in range_constexpr(2):
                for ks in range_constexpr(2):
                    qf.append(
                        _raw(
                            load_vec(
                                q_v,
                                qrow * q_s0
                                + qhead * HD
                                + hd_half * HALF_HD
                                + g * 16
                                + ks * 8,
                                8,
                            )
                        )
                    )
        c_pair = _v2(c_scale)
        inv_c = arith.divf(_f32(1.0), c_scale)

        lds = fx.SharedAllocator().allocate(Lds).peek()
        vptr = lds.v.ptr
        lds_base = h * lds_wave

        def page_ids(chunk):
            if fx.const_expr(page == 16):
                p0 = chunk * 2
                p1 = p0 + 1
                p0 = (p0 < last_page).select(p0, last_page)
                p1 = (p1 < last_page).select(p1, last_page)
                return [fx.Int32(tb_v[row_base + p0]), fx.Int32(tb_v[row_base + p1])]
            p0 = chunk // (page // CHUNK)
            p0 = (p0 < last_page).select(p0, last_page)
            return [fx.Int32(tb_v[row_base + p0])]

        def clamp(chunk):
            return (chunk < last_chunk).select(chunk, last_chunk)

        k_offs = [
            li * s1w + h * (kv_s2 // 4) + hd_half * (HALF_HD // 4) + g * 4
            for hd_half in range_constexpr(2)
        ]
        v_keys = []
        v_offs = []
        for u in range_constexpr(2):
            kp = lane // 4 + 16 * u
            gp = kp // 8
            ip = kp % 8
            key = (ip < 4).select(gp * 4 + ip, gp * 4 + ip + 12)
            v_keys.append(key)
        for hh in range_constexpr(2):
            for u in range_constexpr(2):
                kp = lane // 4 + 16 * u
                logical = fx.Int32(arith.xori(_raw(lane % 4), _raw((kp // 4) % 4)))
                v_offs.append(
                    (v_keys[u] % (16 if page == 16 else CHUNK)) * s1w
                    + h * (kv_s2 // 4)
                    + hh * (HALF_HD // 4)
                    + logical * 4
                )

        if fx.const_expr(addr64):
            k_lanes = [k_addr + fx.Int64(k_offs[hh] * 4) for hh in range_constexpr(2)]
            v_lanes = [v_addr + fx.Int64(v_offs[i] * 4) for i in range_constexpr(4)]

        def issue(chunk_clamped, pids):
            loads = []
            if fx.const_expr(page == 16):
                p0, p1 = pids[0], pids[1]
                for mt in range_constexpr(2):
                    pid = p0 if mt == 0 else p1
                    for hh in range_constexpr(2):
                        if fx.const_expr(addr64):
                            loads.append(
                                _global_load16(k_lanes[hh] + fx.Int64(pid) * kv_s0)
                            )
                        else:
                            loads.append(_raw(load_vec(k_v, pid * s0w + k_offs[hh], 4)))
                for hh in range_constexpr(2):
                    for u in range_constexpr(2):
                        pid = (v_keys[u] < 16).select(p0, p1)
                        idx = hh * 2 + u
                        if fx.const_expr(addr64):
                            loads.append(
                                _global_load16(v_lanes[idx] + fx.Int64(pid) * kv_s0)
                            )
                        else:
                            loads.append(
                                _raw(load_vec(v_v, pid * s0w + v_offs[idx], 4))
                            )
            else:
                p0 = pids[0]
                sub_row = (chunk_clamped % (page // CHUNK)) * CHUNK
                sub_w = sub_row * s1w
                for mt in range_constexpr(2):
                    row_w = sub_w + (16 * mt) * s1w
                    for hh in range_constexpr(2):
                        if fx.const_expr(addr64):
                            loads.append(
                                _global_load16(
                                    k_lanes[hh]
                                    + fx.Int64(p0) * kv_s0
                                    + fx.Int64(row_w) * 4
                                )
                            )
                        else:
                            loads.append(
                                _raw(load_vec(k_v, p0 * s0w + row_w + k_offs[hh], 4))
                            )
                for idx in range_constexpr(4):
                    if fx.const_expr(addr64):
                        loads.append(
                            _global_load16(
                                v_lanes[idx]
                                + fx.Int64(p0) * kv_s0
                                + fx.Int64(sub_w) * 4
                            )
                        )
                    else:
                        loads.append(
                            _raw(load_vec(v_v, p0 * s0w + sub_w + v_offs[idx], 4))
                        )
            return loads

        def prepare(chunk, loaded, stage, masked):
            kraw = loaded[:4]
            vraw = loaded[4:]
            if fx.const_expr(masked):
                zero = fx.full(4, 0, fx.Int32)
                vraw_new = []
                for hh in range_constexpr(2):
                    for u in range_constexpr(2):
                        key = chunk * CHUNK + v_keys[u]
                        keep = key < kvlen
                        vraw_new.append(
                            _raw(
                                keep.select(
                                    fx.Vector(
                                        vraw[hh * 2 + u], shape=4, dtype=fx.Int32
                                    ),
                                    zero,
                                )
                            )
                        )
                vraw = vraw_new
            vbase = lds_base + stage * (CHUNK * HD)
            for hh in range_constexpr(2):
                for u in range_constexpr(2):
                    fx.ptr_store(
                        fx.Vector(vraw[hh * 2 + u], shape=4, dtype=fx.Int32),
                        vptr
                        + fx.Int64(
                            vbase + hh * (CHUNK * HALF_HD) + u * 1024 + lane * 16
                        ),
                    )
            return kraw, vbase

        def scores(chunk, kraw, masked):
            ninf = fx.Float32(float("-inf"))
            accs = [_raw(fx.full(4, 0.0, fx.Float32)) for _ in range(2 * NT)]
            for mt in range_constexpr(2):
                for hh in range_constexpr(2):
                    words = fx.Vector(kraw[mt * 2 + hh], shape=4, dtype=fx.Int32)
                    ka0 = _cvt8(words[0], words[1])
                    ka1 = _cvt8(words[2], words[3])
                    ks0 = hh * 2
                    ks1 = hh * 2 + 1
                    for nt in range_constexpr(NT):
                        accs[mt * NT + nt] = fx.rocdl.mfma_f32_16x16x32_bf16(
                            T.f32x4,
                            [ka0, qf[nt * 4 + ks0], accs[mt * NT + nt], 0, 0, 0],
                        )
                    for nt in range_constexpr(NT):
                        accs[mt * NT + nt] = fx.rocdl.mfma_f32_16x16x32_bf16(
                            T.f32x4,
                            [ka1, qf[nt * 4 + ks1], accs[mt * NT + nt], 0, 0, 0],
                        )
            s = []
            for mt in range_constexpr(2):
                for nt in range_constexpr(NT):
                    sv = fx.Vector(accs[mt * NT + nt], shape=4, dtype=fx.Float32)
                    if fx.const_expr(masked):
                        qpos = ctx + col_tok(li + 16 * nt)
                        elems = []
                        for j in range_constexpr(4):
                            key = chunk * CHUNK + mt * 16 + g * 4 + j
                            ok = (key <= qpos) & (chunk < end)
                            elems.append(ok.select(sv[j], ninf))
                        sv = fx.Vector.from_elements(elems, fx.Float32)
                    s.append(sv)
            return s

        def finish(chunk, kraw, vbase, o_acc, negm, thr, l_run, masked):
            s = scores(chunk, kraw, masked)
            lmax = []
            need = None
            for nt in range_constexpr(NT):
                mx = arith.maximumf(_max4(s[nt]), _max4(s[NT + nt]))
                lmax.append(mx)
                hit = arith.cmpf(arith.CmpFPredicate.OGT, mx, _raw(thr[nt]))
                need = hit if need is None else arith.ori(need, hit)
            vote = fx.Int64(_rocdl.ballot(T.i64, need))
            if vote != fx.Int64(0):
                negm_new, thr_new, l_new = [], [], []
                o_new = list(o_acc)
                for nt in range_constexpr(NT):
                    mx = _allreduce_groups(lmax[nt], True)
                    m_old = arith.subf(
                        _f32(0.0),
                        _raw(fx.Vector(negm[nt], shape=2, dtype=fx.Float32)[0]),
                    )
                    mn = arith.maximumf(m_old, arith.mulf(mx, c_scale))
                    alpha = fx.rocdl.exp2(T.f32, arith.subf(m_old, mn))
                    negm_new.append(_raw(_v2(arith.subf(_f32(0.0), mn))))
                    thr_new.append(arith.mulf(arith.addf(mn, _f32(RESCALE)), inv_c))
                    l_new.append(
                        _raw(
                            fx.Vector(l_run[nt], shape=2, dtype=fx.Float32)
                            * fx.Float32(alpha)
                        )
                    )
                    for mt in range_constexpr(8):
                        o_new[mt * NT + nt] = _raw(
                            fx.Vector(o_acc[mt * NT + nt], shape=4, dtype=fx.Float32)
                            * fx.Float32(alpha)
                        )
                negm, thr, l_run, o_acc = negm_new, thr_new, l_new, o_new

            pf = []
            l_out = []
            for nt in range_constexpr(NT):
                nm = fx.Vector(negm[nt], shape=2, dtype=fx.Float32)
                ps = []
                for mt in range_constexpr(2):
                    for hi in range_constexpr(2):
                        z = fx.Vector(
                            fmath.fma(
                                _raw(_half(s[mt * NT + nt], hi)), _raw(c_pair), _raw(nm)
                            ),
                            shape=2,
                            dtype=fx.Float32,
                        )
                        ps.extend(
                            fx.Float32(fx.rocdl.exp2(T.f32, _raw(z[j])))
                            for j in range(2)
                        )
                t = fx.Vector.from_elements(
                    ps[:4], fx.Float32
                ) + fx.Vector.from_elements(ps[4:], fx.Float32)
                l_out.append(
                    _raw(
                        fx.Vector(l_run[nt], shape=2, dtype=fx.Float32)
                        + (_half(t, False) + _half(t, True))
                    )
                )
                pf.append(_raw(fx.Vector.from_elements(ps, fx.Float32).to(fx.BFloat16)))

            out = [_raw(x) for x in o_acc]
            kp = g * 8 + li // 2
            swz = (kp // 4) % 4
            for hh in range_constexpr(2):
                hbase = vbase + hh * (CHUNK * HALF_HD)
                for mt4 in range_constexpr(4):
                    mt = hh * 4 + mt4
                    phys = fx.Int32(arith.xori(_raw(fx.Int32(mt4)), _raw(swz)))
                    addr = hbase + kp * HALF_HD + phys * 16 + (li % 2) * 8
                    raw = _rocdl.ds_read_tr8_b64(
                        T.vec(2, T.i32), fx.to_llvm_ptr(vptr + fx.Int64(addr))
                    ).result
                    pair = fx.Vector(raw, shape=2, dtype=fx.Int32)
                    vf = _cvt8(pair[0], pair[1])
                    for nt in range_constexpr(NT):
                        out[mt * NT + nt] = fx.rocdl.mfma_f32_16x16x32_bf16(
                            T.f32x4, [vf, pf[nt], out[mt * NT + nt], 0, 0, 0]
                        )
            return out, [_raw(x) for x in negm], [_raw(x) for x in thr], l_out

        def group_step(c0, st, masked):
            o_a = list(st[:O_END])
            n_a = list(st[O_END:N_END])
            t_a = list(st[N_END:T_END])
            l_a = list(st[T_END:L_END])
            pids_start = L_END + LOADS_PER_SLOT * NS
            pids = [
                fx.Int32(x) for x in st[pids_start : pids_start + PIDS_PER_SLOT * NS]
            ]
            nxt = []
            for j in range_constexpr(NS):
                nxt.extend(page_ids(clamp(c0 + 2 * NS + j)))
            refill = []
            for j in range_constexpr(NS):
                kraw, vb = prepare(
                    c0 + j,
                    list(
                        st[
                            L_END + LOADS_PER_SLOT * j : L_END
                            + LOADS_PER_SLOT * (j + 1)
                        ]
                    ),
                    j % 2,
                    masked,
                )
                slot_pids = pids[PIDS_PER_SLOT * j : PIDS_PER_SLOT * (j + 1)]
                refill.extend(issue(clamp(c0 + NS + j), slot_pids))
                _fence()
                o_a, n_a, t_a, l_a = finish(
                    c0 + j, kraw, vb, o_a, n_a, t_a, l_a, masked
                )
                _fence()
            return o_a + n_a + t_a + l_a + refill + [_raw(x) for x in nxt]

        o0 = [_raw(fx.full(4, 0.0, fx.Float32)) for _ in range(8 * NT)]
        n0 = [_raw(_v2(_f32(-M_INIT))) for _ in range(NT)]
        t0 = [arith.mulf(_f32(M_INIT + RESCALE), inv_c) for _ in range(NT)]
        l0 = [_raw(fx.full(2, 0.0, fx.Float32)) for _ in range(NT)]

        ngroups = (interior - start) // NS
        mid = start + ngroups * NS
        tail_groups = (end - mid + NS - 1) // NS
        slots0 = []
        ids0 = []
        for j in range_constexpr(NS):
            cj = clamp(begin + j)
            slots0.extend(issue(cj, page_ids(cj)))
        for j in range_constexpr(NS):
            ids0.extend(_raw(x) for x in page_ids(clamp(begin + NS + j)))
        init = o0 + n0 + t0 + l0 + slots0 + ids0

        for gi, st in range(0, ngroups, 1, init=init):  # type: ignore[call-overload]  # ty: ignore[no-matching-overload, not-iterable]
            c0 = start + fx.Int32(arith.index_cast(T.i32, _raw(gi))) * NS
            fin = yield group_step(c0, st, False)
        for gi, st in range(0, tail_groups, 1, init=list(fin)):  # type: ignore[call-overload]  # ty: ignore[no-matching-overload, not-iterable]
            c0 = mid + fx.Int32(arith.index_cast(T.i32, _raw(gi))) * NS
            fin2 = yield group_step(c0, st, True)

        o_acc = list(fin2[:O_END])
        n_run = list(fin2[O_END:N_END])
        l_run = list(fin2[T_END:L_END])

        for nt in range_constexpr(NT):
            n = li + 16 * nt
            t = col_tok(n)
            qh = n % GQA
            state = (work * ql + t) * heads + h * GQA + qh
            l2 = fx.Vector(l_run[nt], shape=2, dtype=fx.Float32)
            l_tot = _allreduce_groups(arith.addf(_raw(l2[0]), _raw(l2[1])), False)
            m_fin = arith.subf(
                _f32(0.0), _raw(fx.Vector(n_run[nt], shape=2, dtype=fx.Float32)[0])
            )
            m_v[state] = fx.Float32(m_fin)
            d_v[state] = fx.Float32(l_tot)
            for mt in range_constexpr(8):
                store_vec(
                    p_v,
                    state * HD + mt * 16 + g * 4,
                    fx.Vector(o_acc[mt * NT + nt], shape=4, dtype=fx.Float32),
                    4,
                )

    @flyc.jit
    def launch(
        q: fx.Tensor,
        k: fx.Tensor,
        v: fx.Tensor,
        table: fx.Tensor,
        seqlens: fx.Tensor,
        cu_q: fx.Tensor,
        kd: fx.Tensor,
        part: fx.Tensor,
        maxi: fx.Tensor,
        den: fx.Tensor,
        wgmap: fx.Tensor,
        splits: fx.Int32,
        t_stride: fx.Int32,
        q_s0: fx.Int32,
        max_q_row: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            q,
            k,
            v,
            table,
            seqlens,
            cu_q,
            kd,
            part,
            maxi,
            den,
            wgmap,
            splits,
            t_stride,
            q_s0,
            max_q_row,
        ).launch(grid=(fx.Int64(grid), 1, 1), block=(kvh * 64, 1, 1), stream=stream)

    return launch


_launcher = functools.lru_cache(maxsize=64)(_build_launcher)


@triton.jit
def _balance_map(
    SEQLENS,
    CU_Q,
    WGMAP,
    WGSTART,
    n,
    G: tl.constexpr,
    NS: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_G: tl.constexpr,
    HAS_CU_Q: tl.constexpr,
):
    r = tl.arange(0, BLOCK_N)
    rm = r < n
    seqlen = tl.load(SEQLENS + r, mask=rm, other=0)
    if HAS_CU_Q:
        q_start = tl.load(CU_Q + r, mask=rm, other=0)
        q_end = tl.load(CU_Q + r + 1, mask=rm, other=0)
        seqlen = tl.where(q_end > q_start, seqlen, 0)
    chunks = (seqlen + 31) // 32
    units = (chunks + (NS - 1)) // NS
    lo = tl.full((), 1, tl.int32)
    hi = tl.maximum(tl.max(units, axis=0), 1)
    uf = units.to(tl.float32)
    while lo < hi:
        mid = (lo + hi) // 2
        cnt = tl.sum(
            tl.minimum(tl.math.ceil(uf / mid.to(tl.float32)).to(tl.int32), MAX_SPLITS),
            axis=0,
        )
        ok = cnt <= G
        hi = tl.where(ok, mid, hi)
        lo = tl.where(ok, lo, mid + 1)
    w = tl.minimum((units + hi - 1) // hi, MAX_SPLITS)
    per = (units // tl.maximum(w, 1)) * NS
    remainder = units % tl.maximum(w, 1)
    end_incl = tl.cumsum(w, axis=0)
    start = end_incl - w
    pid = tl.program_id(0)
    if pid == 0:
        tl.store(WGSTART + r, start, mask=rm)
        tl.store(WGSTART + n + r, tl.zeros_like(start) + tl.sum(w, axis=0), mask=r == 0)
    p = pid * BLOCK_G + tl.arange(0, BLOCK_G)
    pm = p < G
    own = (p[:, None] >= start[None, :]) & (p[:, None] < end_incl[None, :])
    seq = tl.sum(tl.where(own, r[None, :], 0), axis=1)
    st = tl.sum(tl.where(own, start[None, :], 0), axis=1)
    pr = tl.sum(tl.where(own, per[None, :], 0), axis=1)
    ch = tl.sum(tl.where(own, chunks[None, :], 0), axis=1)
    rem = tl.sum(tl.where(own, remainder[None, :], 0), axis=1)
    idx = p - st
    b = idx * pr + tl.minimum(idx, rem) * NS
    e = tl.minimum(b + pr + tl.where(idx < rem, NS, 0), ch)
    e = tl.maximum(e, b)
    tl.store(WGMAP + p * 4, seq, mask=pm)
    tl.store(WGMAP + p * 4 + 1, b, mask=pm)
    tl.store(WGMAP + p * 4 + 2, e, mask=pm)


@triton.jit
def _reduce_balanced_hd128(
    PARTIAL,
    MAXIMUM,
    DENOM,
    OUT,
    V_SCALE,
    WGSTART,
    CU_Q,
    num_seqs,
    HEADS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    o_stride_0,
    o_stride_1,
    QLEN: tl.constexpr,
):
    token, head = tl.program_id(0), tl.program_id(1)
    total_toks = tl.load(CU_Q + num_seqs)
    if token >= total_toks:
        return
    lo = 0
    hi = num_seqs
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        if tl.load(CU_Q + mid) <= token:
            lo = mid
        else:
            hi = mid
    seq = lo
    t = token - tl.load(CU_Q + seq)
    if t >= QLEN:
        return
    s0 = tl.load(WGSTART + seq)
    s1 = tl.load(WGSTART + seq + 1)
    d = tl.arange(0, 128)
    m_run = tl.full((), -1.0e30, tl.float32)
    total = tl.zeros((), tl.float32)
    accum = tl.zeros((128,), tl.float32)
    for s in range(s0, s1, BLOCK_S):
        slot = s + tl.arange(0, BLOCK_S)
        sm = slot < s1
        index = (slot * QLEN + t) * HEADS + head
        maximum = tl.load(MAXIMUM + index, mask=sm, other=-1.0e30)
        denom = tl.load(DENOM + index, mask=sm, other=0.0)
        valid = denom > 0
        m_new = tl.maximum(m_run, tl.max(tl.where(valid, maximum, -1.0e30), axis=0))
        alpha = tl.exp2(m_run - m_new)
        weights = tl.where(valid, tl.exp2(maximum - m_new), 0.0)
        partial = tl.load(
            PARTIAL + index[:, None] * 128 + d[None, :],
            mask=sm[:, None],
            other=0.0,
        )
        accum = accum * alpha + tl.sum(partial * weights[:, None], axis=0)
        total = total * alpha + tl.sum(denom * weights, axis=0)
        m_run = m_new
    inverse = tl.where(total > 0, 1.0 / total, 0.0) * tl.load(V_SCALE)
    tl.store(OUT + token * o_stride_0 + head * o_stride_1 + d, accum * inverse)


# Cap splits per sequence so small batches (e.g. c1/c4) do not over-split
# into a 1024-way FP32 partial reduction; n == 1 needs no cross-sequence
# balancing and stays on the single-sequence path.
_MAX_SPLITS_PER_SEQ = 128


def balance_grid(n: int, kvh: int, num_cus: int) -> tuple[int, int] | None:
    """(groups, wg_per_cu) of the balanced grid for `n` requests, or None."""
    if n < 2:
        return None
    wg_per_cu = 4 if kvh <= 2 else 2
    groups = min(wg_per_cu * num_cus, triton.next_power_of_2(n * _MAX_SPLITS_PER_SEQ))
    if n >= groups:
        return None
    return groups, wg_per_cu


def compute_balance_map(
    seq_lens: torch.Tensor,
    kvh: int,
    cu_seqlens_q: torch.Tensor | None = None,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[int, int, torch.Tensor, torch.Tensor] | None:
    """`out` optionally gives persistent buffers of at least `[groups, 4]` and
    `[n + 1]` int32 to fill (full CUDA graphs keep reading them)."""
    n = seq_lens.numel()
    grid = balance_grid(n, kvh, num_compute_units(seq_lens.device.index))
    if grid is None:
        return None
    groups, wg_per_cu = grid
    if out is None:
        wgmap = torch.empty((groups, 4), dtype=torch.int32, device=seq_lens.device)
        wgstart = torch.empty(n + 1, dtype=torch.int32, device=seq_lens.device)
    else:
        wgmap, wgstart = out[0][:groups], out[1][: n + 1]
    has_cu_q = cu_seqlens_q is not None
    _balance_map[(triton.cdiv(groups, 16),)](
        seq_lens,
        cu_seqlens_q if has_cu_q else seq_lens,
        wgmap,
        wgstart,
        n,
        groups,
        NS,
        _MAX_SPLITS_PER_SEQ,
        max(16, triton.next_power_of_2(n)),
        16,
        HAS_CU_Q=has_cu_q,
        num_warps=4,
    )
    return groups, wg_per_cu, wgmap, wgstart


def _span(t: torch.Tensor) -> int:
    return 1 + sum((s - 1) * st for s, st in zip(t.shape, t.stride()))


def layout_supported(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor | None = None,
) -> bool:
    if not (
        q.dim() == 3
        and out.dim() == 3
        and k.dim() == 4
        and v.dim() == 4
        and seq_lens.dim() == 1
        and block_table.dim() == 2
    ):
        return False
    ks = k.stride()
    return (
        k.dtype == torch.float8_e4m3fn
        and v.dtype == torch.float8_e4m3fn
        and k.shape == v.shape
        and k.shape[1] in PAGE_SIZES
        and k.shape[3] == HD
        and ks == v.stride()
        and ks[3] == 1
        and ks[0] % 16 == 0
        and ks[1] % 16 == 0
        and ks[2] % 16 == 0
        and q.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and q.shape == out.shape
        and q.shape[0] > 0
        and q.shape[2] == HD
        and q.shape[1] == GQA * k.shape[2]
        and q.stride(2) == 1
        and q.stride(1) == HD
        and out.stride(2) == 1
        and out.stride(1) >= HD
        and seq_lens.dtype == torch.int32
        and seq_lens.is_contiguous()
        and block_table.dtype == torch.int32
        and block_table.shape[0] == seq_lens.shape[0]
        and block_table.stride(1) == 1
        and (
            cu_seqlens_q is None
            or (
                cu_seqlens_q.dim() == 1
                and cu_seqlens_q.dtype == torch.int32
                and cu_seqlens_q.is_contiguous()
                and cu_seqlens_q.shape[0] == seq_lens.shape[0] + 1
            )
        )
    )


def fast_verify_hd128(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    scale: float,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    query_len: int,
    cached_map: tuple[int, int, torch.Tensor, torch.Tensor] | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
) -> tuple[int, int, torch.Tensor, torch.Tensor] | None:
    """Run FlyDSL HD=128 verify attention.

    Returns the (groups, wg_per_cu, wgmap, wgstart) tuple to reuse across
    subsequent full-attention layers in the same step, or None if unsupported.
    """
    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    n = seq_lens.numel()
    if not (
        1 <= query_len <= QL_MAX
        and (cu_seqlens_q is not None or q.shape[0] == n * query_len)
        and k_scale.numel() == 1
        and v_scale.numel() == 1
        and layout_supported(
            q, k, v, out, seq_lens, block_table, cu_seqlens_q=cu_seqlens_q
        )
    ):
        return None
    if cu_seqlens_q is None:
        cu_seqlens_q = torch.arange(
            0, (n + 1) * query_len, query_len, dtype=torch.int32, device=q.device
        )
    heads, kvh = q.shape[1], k.shape[2]
    if cached_map is None:
        cached_map = compute_balance_map(seq_lens, kvh, cu_seqlens_q=cu_seqlens_q)
        if cached_map is None:
            return None
    groups, wg_per_cu, wgmap, wgstart = cached_map
    addr64 = max(_span(k), _span(v)) * k.element_size() >= 2**31
    st = (groups, query_len, heads)
    part = torch.empty((*st, HD), dtype=torch.float32, device=q.device)
    maxi = torch.empty(st, dtype=torch.float32, device=q.device)
    den = torch.empty(st, dtype=torch.float32, device=q.device)
    fn = _launcher(
        kvh,
        k.stride(0),
        k.stride(1),
        k.stride(2),
        float(scale),
        wg_per_cu,
        addr64,
        int(query_len),
        int(k.shape[1]),
    )
    _run_compiled(
        fn,
        q,
        k.view(torch.uint8),
        v.view(torch.uint8),
        block_table,
        seq_lens,
        cu_seqlens_q,
        k_scale.reshape(1),
        part,
        maxi,
        den,
        wgmap,
        int(groups),
        int(block_table.stride(0)),
        int(q.stride(0)),
        int(q.shape[0] - 1),
        int(groups),
        torch.cuda.current_stream(),
    )
    _reduce_balanced_hd128[(q.shape[0], heads)](
        part,
        maxi,
        den,
        out,
        v_scale.reshape(1),
        wgstart,
        cu_seqlens_q,
        n,
        heads,
        16,
        out.stride(0),
        out.stride(1),
        query_len,
        num_warps=2,
    )
    return cached_map
