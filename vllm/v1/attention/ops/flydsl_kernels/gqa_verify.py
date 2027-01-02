# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/sgl-project/sglang/pull/47371
"""Speculative-decode verify (full or sliding-window attention) on gfx950 in FlyDSL.

Up to 8 verify tokens x GQA 8 (64 query columns) per KV head (for fewer tokens the
unused columns duplicate the last token and their tiles are trimmed), one wave per KV
head, one workgroup per (request, split); BF16 Q, FP8 e4m3 paged KV
`[pages, 16 or 32, kv_heads, head size]`, split-KV FP16 partials. QK and PV run on BF16
MFMAs (K and V upcast exactly from FP8). Head size is 64; a draft's query block, whose
tokens see each other, has head size 128 and a sliding window, and takes two waves per
KV head: both score all 128 dims, each sums 64 of the V dims.

Transposed form per wave: S^T = K Q^T (keys x query columns) and O^T = V^T P^T on
16x16x32 BF16 MFMAs.
  * K is the A operand straight from HBM: lane (g, i) loads 16 contiguous bytes (dims
    16g..16g+15) of key i of a 16-key half chunk; dims are permuted consistently in Q
    (k-step ks holds dims 16g + 8ks + 0..7).
  * Softmax runs along keys = MFMA rows: in-thread over the 8 rows of a lane, across the
    four 16-lane groups with two permlane swaps, and only when some score clears the
    running max by 2^8 (lazy rescale, exact: P <= 256).
  * P^T's accumulator registers are the PV B operand once the 32 keys of a chunk are
    relabelled (k-position 8g + i <-> key i < 4 ? 4g + i : 12 + 4g + i); V is written to
    wave-private LDS in that order with contiguous ds_write_b128 and read back as the
    V^T A operand with ds_read_b64_tr_b8 (16-byte chunks XOR-swizzled by row so the
    transposed reads are bank-conflict free).
  * Page ids are loaded one chunk group ahead of use, as vector loads in order with K
    and V.
  * K / V go through buffer loads (32-bit byte offsets), or 64-bit global loads when a
    layer's pool reaches 2^31 bytes.
  * NS register load slots refilled right after use keep ~NS chunks in flight per wave.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as _rocdl
from flydsl.expr import arith, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled
from vllm.v1.attention.ops.flydsl_kernels.buffer_utils import (
    buffer_view,
    load_vec,
    store_vec,
)

QL = 8
GQA = 8
HD = 64
CHUNK = 32
NS = 2  # load slots per wave
LOG2E = 1.4426950408889634
# Lazy rescale threshold (log2 domain): P = exp2(s - m_used) <= 2^8, exact in FP32
# accumulators.
RESCALE = 8.0
# Finite "minus infinity" for the running max so fully masked chunks give exp2(-inf - m)
# = 0, never NaN.
M_INIT = -1.0e30
LDS_CU = 160 * 1024  # gfx950 LDS per CU
# LDS row of the sliding-window epilogue's transpose (64 FP16 dims + 16 bytes of
# padding, so the 16 columns of a tile start in different banks)
XROW = 144


def _raw(v):
    return v if isinstance(v, ir.Value) else v.ir_value()


def _f32(v):
    return arith.constant(float(v), type=T.f32)


def _fence():
    # keep the K / V / page-id loads in issue order (their vmcnt waits depend on it)
    # but let ALU, MFMA and LDS work move across chunk boundaries
    fx.rocdl.sched_barrier(0x78F)


def _swap(op_name, x):
    """Partner values across lane groups.

    permlane{32,16}_swap of x with itself -> (vdst, vsrc) pair, i32.
    """
    i32 = ir.IntegerType.get_signless(32)
    pair = ir.Type.parse("!llvm.struct<(i32, i32)>")
    raw = _raw(x)
    sw = getattr(_rocdl, op_name)(pair, raw, raw, False, True)
    return llvm.extractvalue(i32, sw, [0]), llvm.extractvalue(i32, sw, [1])


def _allreduce_groups(x_f32, use_max):
    """Reduce an f32 across lanes l, l^16, l^32, l^48 (the four 16-lane groups)."""
    v = _raw(x_f32)
    for op in ("permlane32_swap", "permlane16_swap"):
        bits = arith.bitcast(T.i32, v)
        a, b = _swap(op, bits)
        fa = arith.bitcast(T.f32, a)
        fb = arith.bitcast(T.f32, b)
        v = arith.maximumf(fa, fb) if use_max else arith.addf(fa, fb)
    return v


def _cvt8(lo_word, hi_word):
    """8 FP8 e4m3 bytes (two i32) -> v8bf16 in byte order (exact upcast, scale 1)."""
    one = _f32(1.0)
    parts = []
    for w in (lo_word, hi_word):
        for sel in (False, True):
            pr = _rocdl.cvt_scalef32_pk_bf16_fp8(T.vec(2, T.bf16), _raw(w), one, sel)
            parts.append(fx.Vector(pr).bitcast(fx.Int32)[0])
    return _raw(fx.Vector.from_elements(parts, fx.Int32).bitcast(fx.BFloat16))


def _global_load16(addr):
    """16 bytes (vector<4 x i32>) at the 64-bit global byte address `addr`."""
    ptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), _raw(addr)).result
    return llvm.LoadOp(T.vec(4, T.i32), ptr, alignment=16).result


def _sload(view, index):
    """Wave-uniform i32 element of a buffer view (scalar load into an SGPR)."""
    return fx.rocdl.s_buffer_load(fx.get_iter(view), index)


def _v2(x):
    return fx.Vector.from_elements([fx.Float32(x), fx.Float32(x)], fx.Float32)


def _half(vec4, hi):
    return fx.Vector(vec4, shape=4, dtype=fx.Float32).shuffle(
        fx.Vector(vec4, shape=4, dtype=fx.Float32), [2, 3] if hi else [0, 1]
    )


def _pair_sum(pair, acc):
    """Add both BF16 values of the i32 `pair` to `acc`, in FP32."""
    a, ones = (
        _raw(fx.Vector.from_elements([x], fx.Int32).bitcast(fx.BFloat16))
        for x in (pair, fx.Int32(0x3F803F80))
    )
    return fx.Float32(
        _rocdl.fdot2_f32_bf16(T.f32, a, ones, _raw(acc), clamp=False).result
    )


def _max4(vec):
    return arith.maximumf(
        arith.maximumf(_raw(vec[0]), _raw(vec[1])),
        arith.maximumf(_raw(vec[2]), _raw(vec[3])),
    )


@functools.lru_cache(maxsize=64)
def _launcher(
    kvh,
    kv_s0,
    kv_s1,
    kv_s2,
    scale,
    waves_per_eu,
    wg_per_cu,
    addr64,
    balanced,
    ql,
    window,
    page,
    splits,
    block,
):
    # block: a draft's query block (head size 128, a query token also sees the
    # request's later ones), else causal attention at head size 64.
    # window > 0: sliding-window layer, query position p sees keys (p - window, p],
    # split `splits` ways per request.
    # ql query tokens per request: column n = li + 16 nt holds token n // 8, tokens
    # >= ql clamped to ql - 1 (duplicate columns: same loads and mask, identical
    # values). Only the NT = ceil(ql / 2) column tiles holding real tokens are computed.
    assert 1 <= ql <= QL
    NT = (ql + 1) // 2
    # loop-carried state: O accumulators (4 x NT), negm / thr / l (NT each), then the
    # load slots and page ids
    O_END, N_END, T_END, L_END = 4 * NT, 5 * NT, 6 * NT, 7 * NT
    heads = GQA * kvh
    halves = 2 if block else 1  # 64-dim halves of a head, one wave each
    waves = kvh * halves
    KS = 2 * halves  # MFMA k-steps over a key
    LOADS = halves + 1  # 16-byte loads per 16 keys: K's halves, and this wave's V
    head_dim = HD * halves
    lds_wave = 2 * CHUNK * HD  # two V stages of 32 rows x 64 bytes per wave
    exp_scale = float(scale) * LOG2E
    s0w, s1w = kv_s0 // 4, kv_s1 // 4  # dword strides
    attrs = {"rocdl.waves_per_eu": waves_per_eu} if waves_per_eu else {}
    if waves_per_eu == 2:
        # packed FP32 ops wait while any wave's MFMA is in flight on the SIMD: with
        # two waves per SIMD, scalar FP32 issues sooner
        attrs["llvm.passthrough"] = [["target-features", "-packed-fp32-ops"]]
    # The masked loops: keys of the tail chunks are inside every query token's window;
    # with a window longer than NS + 1 chunks, keys of the head chunks also precede
    # every query token, so each loop applies only its own bound.
    both_bounds = 0 < window <= (NS + 1) * CHUNK

    @fx.struct
    class Lds:
        # occupancy pin: V stages padded so at most wg_per_cu workgroups share a CU (the
        # grid is sized for exactly that; when registers allow 2 waves / SIMD the
        # dispatcher otherwise stacks workgroups unevenly)
        v: fx.Array[
            fx.Int8, max(waves * (lds_wave + 16 * XROW), LDS_CU // wg_per_cu - 1024), 16
        ]

    @flyc.kernel(name="gqa_verify_fly")
    def kernel(
        q: fx.Tensor,
        k: fx.Tensor,
        v: fx.Tensor,
        table: fx.Tensor,
        seqlens: fx.Tensor,
        kd: fx.Tensor,
        part: fx.Tensor,
        maxi: fx.Tensor,
        den: fx.Tensor,
        wgmap: fx.Tensor,
        t_stride: fx.Int32,
        q_s0: fx.Int32,
    ):
        work = fx.block_idx.x
        tid = fx.thread_idx.x
        wave = tid // 64
        h = wave
        half = 0  # the V dims this wave sums: 64 half .. 64 half + 63
        if fx.const_expr(block):
            h = wave // halves
            half = wave % halves
        lane = tid % 64
        g = lane // 16
        li = lane % 16
        if fx.const_expr(balanced):
            # length-balanced: workgroup `work` takes chunks [begin, end) of request seq
            # from the per-step map (balance_map: every request owns ceil(units / T)
            # workgroups of <= T chunk groups); idle workgroups get begin == end and
            # write a slot nobody reads. Partials are indexed by workgroup: [work,
            # token, head].
            wm_v = buffer_view(wgmap, fx.Int32)
            seq = _sload(wm_v, work * 4)
            bal_begin = _sload(wm_v, work * 4 + 1)
            bal_end = _sload(wm_v, work * 4 + 2)
            kvlen = _sload(wm_v, work * 4 + 3)
            split = work
        else:
            seq = work // splits
            split = work % splits

        q_v = buffer_view(q, fx.BFloat16, 8)
        tb_v = buffer_view(table, fx.Int32)
        if fx.const_expr(addr64):
            k_addr = fx.Int64(fx.ptrtoint(fx.get_iter(k)))
            v_addr = fx.Int64(fx.ptrtoint(fx.get_iter(v)))
        else:
            k_v = buffer_view(k, fx.Int32, 4)
            v_v = buffer_view(v, fx.Int32, 4)
        # FP16 partials, 4 (p8_v) or 8 (p16_v) per access
        p8_v = buffer_view(part, fx.Int32, 2)
        p16_v = buffer_view(part, fx.Int32, 4)
        m_v = buffer_view(maxi, fx.Float32)
        d_v = buffer_view(den, fx.Float32)

        if fx.const_expr(not balanced):
            kvlen = _sload(buffer_view(seqlens, fx.Int32), seq)
        kd_bits = _sload(buffer_view(kd, fx.Int32), fx.Int32(0))
        c_scale = arith.mulf(arith.bitcast(T.f32, _raw(kd_bits)), _f32(exp_scale))
        ctx = kvlen - ql
        # clamped at 0 so zero-length (padding) requests stay inside their own row
        last_page = (kvlen - 1) // page
        last_page = (last_page > 0).select(last_page, fx.Int32(0))
        nchunks = (kvlen + CHUNK - 1) // CHUNK
        last_chunk = (nchunks > 0).select(nchunks - 1, fx.Int32(0))
        if fx.const_expr(window):
            # lowest key the first query token sees, and the first chunk every query
            # token sees whole
            low = ctx - (window - 1)
            low = (low > 0).select(low, fx.Int32(0))
            first = low // CHUNK
            whole = (kvlen - window + CHUNK - 1) // CHUNK
        if fx.const_expr(balanced):
            begin = bal_begin
            end = (bal_end < nchunks).select(bal_end, nchunks)
        else:
            # in whole slot groups: split 0 takes the window's first group (its
            # masked head), the others the rest evenly; only the last busy split
            # runs dummy chunks
            rest = (nchunks - first + NS - 1) // NS - 1
            rest = (rest > 0).select(rest, fx.Int32(0))
            per = (rest + splits - 2) // (splits - 1)
            g0 = (split > 0).select(1 + (split - 1) * per, fx.Int32(0))
            begin = first + g0 * NS
            end = begin + (split > 0).select(per, fx.Int32(1)) * NS
            end = (end < nchunks).select(end, nchunks)
        begin = (begin < end).select(begin, end)
        start = begin
        if fx.const_expr(window):
            # chunk groups below `whole` are masked by the window
            lim = (whole < end).select(whole, end)
            head_groups = (lim - begin + NS - 1) // NS
            head_groups = (head_groups > 0).select(head_groups, fx.Int32(0))
            start = begin + head_groups * NS
        # chunks below `interior` are visible to every query position: no masks
        interior = (kvlen if block else ctx + 1) // CHUNK
        interior = (interior < end).select(interior, end)
        interior = (interior > start).select(interior, start)
        row_base = seq * t_stride

        def col_tok(n):
            # query token of column n, clamped to the last real token when ql < 8
            t = n // GQA
            if fx.const_expr(ql < QL):
                t = (t < ql - 1).select(t, fx.Int32(ql - 1))
            return t

        # Q^T fragments (B operand): column n = li + 16 nt -> token n // 8, head h * 8 +
        # n % 8; k-step ks holds dims 64 (ks // 2) + 16 g + 8 (ks % 2) + 0..7
        qf = []
        for nt in range_constexpr(NT):
            n = li + 16 * nt
            qrow = seq * ql + col_tok(n)
            qhead = h * GQA + n % GQA
            for ks in range_constexpr(KS):
                dim = (ks // 2) * HD + (ks % 2) * 8
                at = qrow * q_s0 + qhead * head_dim + g * 16 + dim
                qf.append(_raw(load_vec(q_v, at, 8)))
        c_pair = _v2(c_scale)
        inv_c = arith.divf(_f32(1.0), c_scale)

        lds = fx.SharedAllocator().allocate(Lds).peek()
        vptr = lds.v.ptr
        lds_base = wave * lds_wave

        def page_ids(chunk):
            # the pages of the chunk's two 16-key halves (one 32-token page holds
            # both), clamped to the request's last page; vector loads, in order with the
            # K / V loads, so the vmcnt wait for an older chunk covers them
            p0 = chunk * (CHUNK // page)
            p1 = p0 + (CHUNK // page - 1)
            p0 = (p0 < last_page).select(p0, last_page)
            p1 = (p1 < last_page).select(p1, last_page)
            return fx.Int32(tb_v[row_base + p0]), fx.Int32(tb_v[row_base + p1])

        def clamp(chunk):
            return (chunk < last_chunk).select(chunk, last_chunk)

        # per-lane dword offsets inside a page: K row li, dims 16 g..; V load u fills
        # LDS row kp = 16 u + lane // 4 (k-position order) at physical 16-byte chunk
        # lane % 4
        k_off = li * s1w + h * (kv_s2 // 4) + g * 4
        v_keys = []
        v_offs = []
        for u in range_constexpr(2):
            kp = lane // 4 + 16 * u
            gp = kp // 8
            ip = kp % 8
            key = (ip < 4).select(gp * 4 + ip, gp * 4 + ip + 12)
            logical = fx.Int32(arith.xori(_raw(lane % 4), _raw((kp // 4) % 4)))
            v_keys.append(key)
            v_off = (key % page) * s1w + h * (kv_s2 // 4) + logical * 4
            v_offs.append(v_off + half * (HD // 4) if block else v_off)

        if fx.const_expr(addr64):
            # per-lane 64-bit base addresses; a load adds its page's 64-bit byte offset
            k_lane = k_addr + fx.Int64(k_off * 4)
            v_lane = [v_addr + fx.Int64(v_offs[u] * 4) for u in range_constexpr(2)]

        def issue(pids):
            p0, p1 = pids
            loads = []
            for mt in range_constexpr(2):
                pid = p0 if mt == 0 else p1
                row = (16 * mt % page) * s1w  # second half of a 32-token page
                for hk in range_constexpr(halves):
                    off = row + hk * (HD // 4)
                    if fx.const_expr(addr64):
                        loads.append(
                            _global_load16(k_lane + fx.Int64(pid) * kv_s0 + off * 4)
                        )
                    else:
                        loads.append(_raw(load_vec(k_v, pid * s0w + k_off + off, 4)))
            for u in range_constexpr(2):
                pid = (v_keys[u] < 16).select(p0, p1)
                if fx.const_expr(addr64):
                    loads.append(_global_load16(v_lane[u] + fx.Int64(pid) * kv_s0))
                else:
                    loads.append(_raw(load_vec(v_v, pid * s0w + v_offs[u], 4)))
            return loads

        def bounds(mask):
            # (upper, lower): whether the masked loop `mask` ("head" of the window
            # or "tail") checks the causal / window bound
            upper = mask == "tail" or both_bounds
            return upper, bool(window) and (mask == "head" or both_bounds)

        def prepare(chunk, loaded, stage, mask):
            # consume a load slot: V rows to wave-private LDS (k-position order,
            # swizzled), K to A fragments
            kraw = loaded[: 2 * halves]
            vraw = loaded[2 * halves :]
            if fx.const_expr(mask):
                # zero V rows outside the request (or below the window) so stale FP8
                # bytes (NaN encodings) cannot reach P.V
                upper, lower = bounds(mask)
                zero = fx.full(4, 0, fx.Int32)
                vraw_new = []
                for u in range_constexpr(2):
                    key = chunk * CHUNK + v_keys[u]
                    if fx.const_expr(upper and lower):
                        keep = (key < kvlen) & (key >= low)
                    elif fx.const_expr(upper):
                        keep = key < kvlen
                    else:
                        keep = key >= low
                    vraw_new.append(
                        _raw(
                            keep.select(
                                fx.Vector(vraw[u], shape=4, dtype=fx.Int32), zero
                            )
                        )
                    )
                vraw = vraw_new
            vbase = lds_base + stage * (CHUNK * HD)
            for u in range_constexpr(2):
                fx.ptr_store(
                    fx.Vector(vraw[u], shape=4, dtype=fx.Int32),
                    vptr + fx.Int64(vbase + u * 1024 + lane * 16),
                )
            ka = []
            for i in range_constexpr(2 * halves):
                words = fx.Vector(kraw[i], shape=4, dtype=fx.Int32)
                ka.append(_cvt8(words[0], words[1]))
                ka.append(_cvt8(words[2], words[3]))
            return ka, vbase

        def scores(chunk, ka, mask):
            # S^T = K Q^T: tile (mt, nt) rows = keys 16 mt + 4 g + j, column li + 16 nt
            ninf = fx.Float32(float("-inf"))
            # k-step outer: the 8 tiles' first MFMAs are independent, so the dependent
            # second ones never stall
            accs = [_raw(fx.full(4, 0.0, fx.Float32)) for _ in range(2 * NT)]
            for ks in range_constexpr(KS):
                for mt in range_constexpr(2):
                    for nt in range_constexpr(NT):
                        accs[mt * NT + nt] = fx.rocdl.mfma_f32_16x16x32_bf16(
                            T.f32x4,
                            [
                                ka[mt * KS + ks],
                                qf[nt * KS + ks],
                                accs[mt * NT + nt],
                                0,
                                0,
                                0,
                            ],
                        )
            if fx.const_expr(mask):
                # key chunk * CHUNK + 4 g + kl (kl = 16 mt + j) against per-column
                # thresholds on kl; chunks past `end` take an offset that masks all
                upper, lower = bounds(mask)
                key0 = chunk * CHUNK + g * 4
                live = chunk < end
                hi = []
                lo = []
                for nt in range_constexpr(NT):
                    qpos = ctx + col_tok(li + 16 * nt)
                    if fx.const_expr(upper):
                        newest = kvlen - 1 if block else qpos
                        hi.append(newest - live.select(key0, fx.Int32(1 << 30)))
                    if fx.const_expr(lower):
                        lo.append(
                            qpos - window - live.select(key0, fx.Int32(-(1 << 30)))
                        )
            s = []
            for mt in range_constexpr(2):
                for nt in range_constexpr(NT):
                    sv = fx.Vector(accs[mt * NT + nt], shape=4, dtype=fx.Float32)
                    if fx.const_expr(mask):
                        elems = []
                        for j in range_constexpr(4):
                            kl = fx.Int32(mt * 16 + j)
                            if fx.const_expr(upper and lower):
                                ok = (kl <= hi[nt]) & (kl > lo[nt])
                            elif fx.const_expr(upper):
                                ok = kl <= hi[nt]
                            else:
                                ok = kl > lo[nt]
                            elems.append(ok.select(sv[j], ninf))
                        sv = fx.Vector.from_elements(elems, fx.Float32)
                    s.append(sv)
            return s

        def finish(chunk, ka, vbase, o_acc, negm, thr, l_run, mask):
            # running state per column tile nt: negm = -m_used as an f32 pair (the exp
            # fma operand), thr = (m_used + RESCALE) / c (lazy-rescale trigger in raw
            # score units), l = f32 pair of partial denominators
            s = scores(chunk, ka, mask)
            lmax = []
            need = None
            for nt in range_constexpr(NT):
                mx = arith.maximumf(_max4(s[nt]), _max4(s[NT + nt]))
                lmax.append(mx)
                hit = arith.cmpf(arith.CmpFPredicate.OGT, mx, _raw(thr[nt]))
                need = hit if need is None else arith.ori(need, hit)
            vote = fx.Int64(_rocdl.ballot(T.i64, need))
            if vote != fx.Int64(0):
                negm_new = []
                thr_new = []
                l_new = []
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
                    for mt in range_constexpr(4):
                        o_new[mt * NT + nt] = _raw(
                            fx.Vector(o_acc[mt * NT + nt], shape=4, dtype=fx.Float32)
                            * fx.Float32(alpha)
                        )
                negm = negm_new
                thr = thr_new
                l_run = l_new
                o_acc = o_new
            # P = exp2(s * c - m_used); P^T B fragment of column tile nt = (tile
            # (0, nt), tile (1, nt))
            pf = []
            l_out = []
            for nt in range_constexpr(NT):
                nm = fx.Vector(negm[nt], shape=2, dtype=fx.Float32)
                ps: list = []
                for mt in range_constexpr(2):
                    for hi in range_constexpr(2):
                        z = fx.Vector(
                            fmath.fma(
                                _raw(_half(s[mt * NT + nt], hi)),
                                _raw(c_pair),
                                _raw(nm),
                            ),
                            shape=2,
                            dtype=fx.Float32,
                        )
                        ps.extend(
                            fx.Float32(fx.rocdl.exp2(T.f32, _raw(z[j])))
                            for j in range(2)
                        )
                p16 = fx.Vector.from_elements(ps, fx.Float32).to(fx.BFloat16)
                pf.append(_raw(p16))
                # l sums the rounded P: where one key holds most of the weight, its
                # rounding error cancels in O / l
                pairs = p16.bitcast(fx.Int32)
                l_prev = fx.Vector(l_run[nt], shape=2, dtype=fx.Float32)
                l_pair = [
                    _pair_sum(pairs[i + 2], _pair_sum(pairs[i], l_prev[i]))
                    for i in range_constexpr(2)
                ]
                l_out.append(_raw(fx.Vector.from_elements(l_pair, fx.Float32)))
            # O^T += V^T P^T, V^T fragments read transposed from LDS just in time
            out = [_raw(x) for x in o_acc]
            kp = g * 8 + li // 2
            swz = (kp // 4) % 4
            for mt in range_constexpr(4):
                phys = fx.Int32(arith.xori(_raw(fx.Int32(mt)), _raw(swz)))
                addr = vbase + kp * HD + phys * 16 + (li % 2) * 8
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

        def group_step(c0, st, mask):
            # chunks c0 .. c0 + NS - 1 from load slots 0 .. NS - 1; slot j is refilled
            # with chunk c0 + NS + j right after use, with page ids loaded one group
            # earlier (carried)
            o_a, n_a, t_a, l_a = (
                list(st[:O_END]),
                list(st[O_END:N_END]),
                list(st[N_END:T_END]),
                list(st[T_END:L_END]),
            )
            slots, ids = L_END, L_END + 2 * LOADS * NS
            pids = [fx.Int32(x) for x in st[ids : ids + 2 * NS]]
            nxt = []
            for j in range_constexpr(NS):
                nxt.extend(page_ids(clamp(c0 + 2 * NS + j)))
            refill = []
            for j in range_constexpr(NS):
                slot = slots + 2 * LOADS * j
                ka, vb = prepare(c0 + j, list(st[slot : slot + 2 * LOADS]), j % 2, mask)
                refill.extend(issue((pids[2 * j], pids[2 * j + 1])))
                _fence()
                o_a, n_a, t_a, l_a = finish(c0 + j, ka, vb, o_a, n_a, t_a, l_a, mask)
                _fence()
            return o_a + n_a + t_a + l_a + refill + [_raw(x) for x in nxt]

        o0 = [_raw(fx.full(4, 0.0, fx.Float32)) for _ in range(4 * NT)]
        n0 = [_raw(_v2(_f32(-M_INIT))) for _ in range(NT)]
        t0 = [arith.mulf(_f32(M_INIT + RESCALE), inv_c) for _ in range(NT)]
        l0 = [_raw(fx.full(2, 0.0, fx.Float32)) for _ in range(NT)]

        # unmasked chunk groups, then the rest masked (chunks past the split end are
        # fully masked dummies); every group prefetches the next one, so the masked loop
        # starts from the interior loop's slots
        ngroups = (interior - start) // NS
        mid = start + ngroups * NS
        tail_groups = (end - mid + NS - 1) // NS
        slots0 = []
        ids0: list = []
        for j in range_constexpr(NS):
            slots0.extend(issue(page_ids(clamp(begin + j))))
        for j in range_constexpr(NS):
            ids0.extend(_raw(x) for x in page_ids(clamp(begin + NS + j)))
        init = o0 + n0 + t0 + l0 + slots0 + ids0
        if fx.const_expr(window):
            for gi, st in range(0, head_groups, 1, init=init):  # type: ignore[call-overload]
                c0 = begin + fx.Int32(arith.index_cast(T.i32, _raw(gi))) * NS
                fin0 = yield group_step(c0, st, "head")
            init = list(fin0)
        for gi, st in range(0, ngroups, 1, init=init):  # type: ignore[call-overload]
            c0 = start + fx.Int32(arith.index_cast(T.i32, _raw(gi))) * NS
            fin = yield group_step(c0, st, None)
        for gi, st in range(0, tail_groups, 1, init=list(fin)):  # type: ignore[call-overload]
            c0 = mid + fx.Int32(arith.index_cast(T.i32, _raw(gi))) * NS
            fin2 = yield group_step(c0, st, "tail")
        o_acc, n_run, l_run = (
            list(fin2[:O_END]),
            list(fin2[O_END:N_END]),
            list(fin2[T_END:L_END]),
        )

        # epilogue: denominators summed over the four lane groups; all four groups hold
        # the same max / denom and store them unmasked (buffer stores here have no OOB
        # check)
        for nt in range_constexpr(NT):
            n = li + 16 * nt
            t = col_tok(n)
            qh = n % GQA
            # partial row (workgroup, token, head); for sliding windows the workgroup
            # is request * splits + split
            state = (work * ql + t) * heads + h * GQA + qh
            l2 = fx.Vector(l_run[nt], shape=2, dtype=fx.Float32)
            l_tot = _allreduce_groups(arith.addf(_raw(l2[0]), _raw(l2[1])), False)
            m_fin = arith.subf(
                _f32(0.0), _raw(fx.Vector(n_run[nt], shape=2, dtype=fx.Float32)[0])
            )
            m_v[state] = fx.Float32(m_fin)
            d_v[state] = fx.Float32(l_tot)
            # partials are FP16 O / l: a convex combination of V rows
            lt = fx.Float32(l_tot)
            inv_l = (lt > fx.Float32(0.0)).select(fx.Float32(1.0) / lt, fx.Float32(0.0))
            if fx.const_expr(balanced):
                for mt in range_constexpr(4):
                    o16 = (
                        fx.Vector(o_acc[mt * NT + nt], shape=4, dtype=fx.Float32)
                        * inv_l
                    ).to(fx.Float16)
                    store_vec(
                        p8_v,
                        state * (HD // 2) + mt * 8 + g * 2,
                        o16.bitcast(fx.Int32),
                        2,
                    )
            else:
                # short splits: the partial stores are a large part of the call. The
                # column tile goes through wave-private LDS ([column][dim] rows) so
                # each store instruction writes 1 KB of consecutive rows instead of
                # pieces of 16 rows. Lanes read rows other lanes wrote: no barrier, as
                # one wave's LDS accesses execute in issue order (as for the V stages)
                xbase = waves * lds_wave + wave * (16 * XROW)
                for mt in range_constexpr(4):
                    o16 = (
                        fx.Vector(o_acc[mt * NT + nt], shape=4, dtype=fx.Float32)
                        * inv_l
                    ).to(fx.Float16)
                    fx.ptr_store(
                        o16.bitcast(fx.Int32),
                        vptr + fx.Int64(xbase + li * XROW + mt * 32 + g * 8),
                    )
                for i in range_constexpr(2):
                    c = 8 * i + lane // 8
                    n_c = c + 16 * nt
                    row = (work * ql + col_tok(n_c)) * heads + h * GQA + n_c % GQA
                    raw = fx.ptr_load(
                        vptr + fx.Int64(xbase + c * XROW + (lane % 8) * 16),
                        T.vec(4, T.i32),
                    )
                    store_vec(
                        p16_v,
                        row * (head_dim // 2) + half * (HD // 2) + (lane % 8) * 4,
                        fx.Vector(raw, shape=4, dtype=fx.Int32),
                        4,
                    )

    @flyc.jit
    def launch(
        q: fx.Tensor,
        k: fx.Tensor,
        v: fx.Tensor,
        table: fx.Tensor,
        seqlens: fx.Tensor,
        kd: fx.Tensor,
        part: fx.Tensor,
        maxi: fx.Tensor,
        den: fx.Tensor,
        wgmap: fx.Tensor,
        t_stride: fx.Int32,
        q_s0: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            q,
            k,
            v,
            table,
            seqlens,
            kd,
            part,
            maxi,
            den,
            wgmap,
            t_stride,
            q_s0,
            value_attrs=attrs,
        ).launch(grid=(fx.Int64(grid), 1, 1), block=(waves * 64, 1, 1), stream=stream)

    return launch


def _partials(
    q,
    k,
    v,
    seq_lens,
    block_table,
    scale,
    k_scale,
    splits,
    *,
    waves_per_eu,
    wg_per_cu,
    query_len,
    wgmap=None,
    window=0,
):
    """Split-KV partials (FP16, normalized by their denominators) plus FP32 max /
    denom (log2 domain).

    Sliding window (`wgmap` None): `pick_window_splits`, partials `[requests,
    splits, query_len, heads(, head size)]`. Full attention (`wgmap` from
    `balance_map`): `splits` is the workgroup count G and the partials are
    `[G, query_len, heads(, 64)]`, indexed by workgroup.
    """
    import torch

    n = seq_lens.numel()
    heads, kvh = q.shape[1], k.shape[2]
    balanced = wgmap is not None
    block = q.shape[2] != HD
    assert balanced != bool(window) and not (balanced and block)

    # buffer offsets are 32-bit byte offsets: a pool past them takes the 64-bit loads
    def _span(t):  # strided-view span in elements
        return 1 + sum((n - 1) * st for n, st in zip(t.shape, t.stride()))

    addr64 = max(_span(k), _span(v)) * k.element_size() >= 2**31
    st = (splits, query_len, heads) if balanced else (n, splits, query_len, heads)
    part = torch.empty((*st, q.shape[2]), dtype=torch.float16, device=q.device)
    maxi = torch.empty(st, dtype=torch.float32, device=q.device)
    den = torch.empty(st, dtype=torch.float32, device=q.device)
    _run_compiled(
        _launcher(
            kvh,
            k.stride(0),
            k.stride(1),
            k.stride(2),
            float(scale),
            waves_per_eu,
            wg_per_cu,
            addr64,
            balanced,
            int(query_len),
            int(window),
            int(k.shape[1]),
            0 if balanced else int(splits),
            block,
        ),
        q,
        k.view(torch.uint8),
        v.view(torch.uint8),
        block_table,
        seq_lens,
        k_scale,
        part,
        maxi,
        den,
        wgmap if balanced else seq_lens,
        int(block_table.stride(0)),
        int(q.stride(0)),
        int(splits if balanced else n * splits),
        fx.Stream(torch.cuda.current_stream(q.device).cuda_stream),
    )
    return part, maxi, den


@triton.jit
def _store_output(
    OUT,
    o,
    token,
    head,
    o_stride_0,
    o_stride_1,
    GATE,
    g_stride_0,
    g_stride_1,
    EPS,
    GATED: tl.constexpr,
    DIM: tl.constexpr,
):
    # a row's dims, optionally through RMSNorm (no weight) x sigmoid(gate)
    d = tl.arange(0, DIM)
    if GATED:
        # the norm sees the attention output in the output dtype, as unfused
        o = o.to(OUT.dtype.element_ty).to(tl.float32)
        gate = tl.load(GATE + token * g_stride_0 + head * g_stride_1 + d)
        gate = gate.to(tl.float32)
        o = o * (1 / tl.sqrt(tl.sum(o * o, axis=0) / DIM + EPS)) * tl.sigmoid(gate)
    tl.store(OUT + token * o_stride_0 + head * o_stride_1 + d, o)


@triton.jit
def _reduce_splits(
    PARTIAL,
    MAXIMUM,
    DENOM,
    OUT,
    V_SCALE,
    HEADS: tl.constexpr,
    SPLITS: tl.constexpr,
    o_stride_0,
    o_stride_1,
    GATE,
    g_stride_0,
    g_stride_1,
    EPS,
    GATED: tl.constexpr,
    QLEN: tl.constexpr,
    BLOCK_S: tl.constexpr,
    DIM: tl.constexpr,
):
    # log2-domain merge of a row's splits
    token, head = tl.program_id(0), tl.program_id(1)
    segments = tl.arange(0, BLOCK_S)
    valid_s = segments < SPLITS
    d = tl.arange(0, DIM)
    index = ((token // QLEN * SPLITS + segments) * QLEN + token % QLEN) * HEADS + head
    maximum = tl.load(MAXIMUM + index, mask=valid_s, other=float("-inf"))
    denom = tl.load(DENOM + index, mask=valid_s, other=0.0)
    global_max = tl.max(tl.where(denom > 0, maximum, float("-inf")), axis=0)
    global_max = tl.where(global_max > float("-inf"), global_max, 0.0)
    weights = tl.where(denom > 0, tl.exp2(maximum - global_max), 0.0)
    total = tl.sum(denom * weights, axis=0)
    # the partials are O / denom
    partial = tl.load(
        PARTIAL + index[:, None] * DIM + d[None, :], mask=valid_s[:, None], other=0.0
    ).to(tl.float32)
    accum = tl.sum(partial * (denom * weights)[:, None], axis=0)
    inverse = tl.where(total > 0, 1.0 / total, 0.0) * tl.load(V_SCALE)
    _store_output(
        OUT,
        accum * inverse,
        token,
        head,
        o_stride_0,
        o_stride_1,
        GATE,
        g_stride_0,
        g_stride_1,
        EPS,
        GATED,
        DIM,
    )


def pick_window_splits(
    num_seqs: int, kv_heads: int, num_cus: int, window: int, query_len: int
) -> int:
    """Splits per request of the sliding-window verify: the first split takes the
    window's first slot group, the others `g` slot groups each: one group for up to
    4 requests, then three up to 16 (two up to 8 with 2 or fewer KV heads), then the
    fewest groups from five up that keep the grid within one workgroup per CU (two
    with 2 or fewer KV heads). The partial stores and the merge grow with the grid,
    so medium batches take longer splits than the CUs would allow.
    """
    groups = ((window + query_len + CHUNK - 1) // CHUNK + NS) // NS
    few = kv_heads <= 2
    if num_seqs <= 4:
        g = 1
    elif num_seqs <= 16:
        g = 2 if few and num_seqs <= 8 else 3
    else:
        slots = num_cus * (2 if few else 1)
        g = 5
        while num_seqs * (1 + -(-(groups - 1) // g)) > slots and g < groups:
            g += 1
    return 1 + max(1, -(-(groups - 1) // g))


def gqa_verify_window(
    q,
    k,
    v,
    out,
    seq_lens,
    block_table,
    scale,
    k_scale,
    v_scale,
    *,
    query_len,
    window,
    num_cus,
    gate=None,
    eps=0.0,
):
    """Sliding-window verify split per request (`pick_window_splits`), merged into
    `out` (with a `gate`: through RMSNorm (no weight, `eps`) x sigmoid(gate) per
    head)."""
    waves = k.shape[2] * (q.shape[2] // HD)  # as many as that many KV heads of 64
    splits = pick_window_splits(seq_lens.numel(), waves, num_cus, window, query_len)
    partial, maximum, denom = _partials(
        q,
        k,
        v,
        seq_lens,
        block_table,
        scale,
        k_scale,
        splits,
        waves_per_eu=0,
        wg_per_cu=2,
        query_len=query_len,
        window=window,
    )
    _reduce_splits[(q.shape[0], q.shape[1])](
        partial,
        maximum,
        denom,
        out,
        v_scale,
        q.shape[1],
        splits,
        out.stride(0),
        out.stride(1),
        out if gate is None else gate,
        0 if gate is None else gate.stride(0),
        0 if gate is None else gate.stride(1),
        eps,
        gate is not None,
        query_len,
        triton.next_power_of_2(splits),
        q.shape[2],
        num_warps=2,
    )


# -------------------------------------------------------------------------------------
# Length-balanced grid for full attention: a fixed grid of G workgroups (one or two per
# CU) shares the step's total KV chunks evenly instead of giving every request the
# same number of splits. Request r (u_r = ceil(chunks_r / NS) chunk groups) owns w_r =
# ceil(u_r / T) consecutive workgroups, T = the smallest per-workgroup load with sum_r
# w_r <= G (bisection on device); a request never shares a workgroup, so the slowest
# workgroup carries T groups <= ideal + (rounding: at most one partially filled
# workgroup per request). The map and the per-request workgroup offsets are computed on
# device from seq_lens by a small Triton kernel (no host sync; grid fixed = G), the
# partials are indexed by workgroup and the reduce walks each request's variable
# workgroup range.
# -------------------------------------------------------------------------------------


@triton.jit
def _balance_map(
    SEQLENS,
    WGMAP,
    WGSTART,
    n,
    G: tl.constexpr,
    NS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    # grid cdiv(G, BLOCK_G) programs: each recomputes the (tiny) per-request split and
    # fills BLOCK_G map rows
    r = tl.arange(0, BLOCK_N)
    rm = r < n
    seqlen = tl.load(SEQLENS + r, mask=rm, other=0)
    chunks = (seqlen + 31) // 32
    units = (chunks + (NS - 1)) // NS
    total = tl.sum(units, axis=0)
    lo = tl.maximum((total + (G - 1)) // G, 1)
    # T = ceil(total / (G - n)) always fits (sum ceil(u / T) <= total / T + n <= G), so
    # the bisection range is ~total * n / G^2 wide: a handful of iterations. Float
    # quotients are exact here (units < 2^22).
    hi = tl.maximum(
        tl.minimum((total + (G - n - 1)) // (G - n), tl.max(units, axis=0)), lo
    )
    uf = units.to(tl.float32)
    while lo < hi:
        mid = (lo + hi) // 2
        cnt = tl.sum(tl.math.ceil(uf / mid.to(tl.float32)).to(tl.int32), axis=0)
        ok = cnt <= G
        hi = tl.where(ok, mid, hi)
        lo = tl.where(ok, lo, mid + 1)
    w = (units + hi - 1) // hi
    # chunks per workgroup of this request (spread evenly)
    per = ((units + w - 1) // tl.maximum(w, 1)) * NS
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
    sl = tl.sum(tl.where(own, seqlen[None, :], 0), axis=1)
    b = (p - st) * pr
    e = tl.minimum(b + pr, ch)
    e = tl.maximum(e, b)
    tl.store(WGMAP + p * 4, seq, mask=pm)
    tl.store(WGMAP + p * 4 + 1, b, mask=pm)
    tl.store(WGMAP + p * 4 + 2, e, mask=pm)
    tl.store(WGMAP + p * 4 + 3, sl, mask=pm)


@triton.jit
def _reduce_balanced(
    PARTIAL,
    MAXIMUM,
    DENOM,
    OUT,
    V_SCALE,
    WGSTART,
    HEADS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    o_stride_0,
    o_stride_1,
    QLEN: tl.constexpr,
    GATE,
    g_stride_0,
    g_stride_1,
    EPS,
    GATED: tl.constexpr,
):
    # log2-domain merge, online over the request's variable workgroup range
    token, head = tl.program_id(0), tl.program_id(1)
    seq = token // QLEN
    t = token % QLEN
    s0 = tl.load(WGSTART + seq)
    s1 = tl.load(WGSTART + seq + 1)
    d = tl.arange(0, 64)
    m_run = tl.full((), -1.0e30, tl.float32)
    total = tl.zeros((), tl.float32)
    accum = tl.zeros((64,), tl.float32)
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
        # the partials are O / denom
        partial = tl.load(
            PARTIAL + index[:, None] * 64 + d[None, :], mask=sm[:, None], other=0.0
        ).to(tl.float32)
        accum = accum * alpha + tl.sum(partial * (denom * weights)[:, None], axis=0)
        total = total * alpha + tl.sum(denom * weights, axis=0)
        m_run = m_new
    inverse = tl.where(total > 0, 1.0 / total, 0.0) * tl.load(V_SCALE)
    _store_output(
        OUT,
        accum * inverse,
        token,
        head,
        o_stride_0,
        o_stride_1,
        GATE,
        g_stride_0,
        g_stride_1,
        EPS,
        GATED,
        64,
    )


MAP_BLOCK_G = 16
MAP_WARPS = 4
TWO_WG_PER_CU_MIN_REQUESTS = 24
# with 2 or fewer KV heads (one wave each) a single workgroup per CU leaves SIMDs idle
TWO_WG_PER_CU_MIN_REQUESTS_FEW_HEADS = 3


def reduce_block(groups: int, num_seqs: int) -> int:
    """Partials the balanced merge reads per step: a request owns about groups /
    num_seqs workgroups, so few requests mean long rows (one owns them all)."""
    return min(128, max(32, triton.next_power_of_2(-(-groups // num_seqs))))


def pick_balanced(
    num_seqs: int, kv_heads: int, num_cus: int
) -> tuple[int, int, int] | None:
    """(groups, wg_per_cu, waves_per_eu) of the balanced grid for a batch, or None
    when the batch has too many requests for it (each needs its own workgroup).

    Fixed per batch size: CUDA-graph safe. A workgroup runs one wave per KV head. One
    workgroup per CU suits 4 or more KV heads below 24 requests; two per CU
    (waves_per_eu 2: twice the loads in flight) from 24 requests up, and from 3
    requests up with 2 or fewer KV heads (no waves_per_eu hint: the LDS pin already
    allows only one wave per SIMD).
    """
    if kv_heads <= 2:
        two = num_seqs >= TWO_WG_PER_CU_MIN_REQUESTS_FEW_HEADS
        pick = (2, 0) if two else (1, 1)
    else:
        pick = (2, 2) if num_seqs >= TWO_WG_PER_CU_MIN_REQUESTS else (1, 1)
    groups = pick[0] * num_cus
    return (groups, *pick) if num_seqs < groups else None


def balance_map(seq_lens, groups, out=None):
    """Balanced-grid map, computed on device: `wgmap` `[G, 4]` int32 = (request, first
    chunk, end chunk, sequence length) and `wgstart` `[n + 1]` int32. `out`
    optionally gives buffers of at least those sizes to fill.
    """
    import torch

    n = seq_lens.numel()
    assert n < groups
    if out is None:
        wgmap = torch.empty((groups, 4), dtype=torch.int32, device=seq_lens.device)
        wgstart = torch.empty(n + 1, dtype=torch.int32, device=seq_lens.device)
    else:
        wgmap, wgstart = out[0][:groups], out[1][: n + 1]
    _balance_map[(triton.cdiv(groups, MAP_BLOCK_G),)](
        seq_lens,
        wgmap,
        wgstart,
        n,
        groups,
        NS,
        max(16, triton.next_power_of_2(n)),
        MAP_BLOCK_G,
        num_warps=MAP_WARPS,
    )
    return wgmap, wgstart


def gqa_verify_balanced(
    q,
    k,
    v,
    out,
    seq_lens,
    block_table,
    scale,
    k_scale,
    v_scale,
    *,
    query_len,
    grid,
    maps,
    gate=None,
    eps=0.0,
):
    """Full-attention verify on the length-balanced grid, merged into `out` (with
    a `gate`: through RMSNorm (no weight, `eps`) x sigmoid(gate) per head).

    `grid` is `pick_balanced`'s (groups, wg_per_cu, waves_per_eu); `maps` the
    `balance_map` of `seq_lens` for those groups.
    """
    groups, wg_per_cu, waves_per_eu = grid
    wgmap, wgstart = maps
    partial, maximum, denom = _partials(
        q,
        k,
        v,
        seq_lens,
        block_table,
        scale,
        k_scale,
        groups,
        waves_per_eu=waves_per_eu,
        wg_per_cu=wg_per_cu,
        query_len=query_len,
        wgmap=wgmap,
    )
    _reduce_balanced[(q.shape[0], q.shape[1])](
        partial,
        maximum,
        denom,
        out,
        v_scale,
        wgstart,
        q.shape[1],
        reduce_block(groups, seq_lens.numel()),
        out.stride(0),
        out.stride(1),
        query_len,
        out if gate is None else gate,
        0 if gate is None else gate.stride(0),
        0 if gate is None else gate.stride(1),
        eps,
        gate is not None,
        num_warps=2,
    )
