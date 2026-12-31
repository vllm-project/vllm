# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm

from ..common import (
    GROUP,
    _at,
    _base,
    _fma,
    _gep,
    _lds_barrier,
    _load,
    _min,
    _raw,
    _stream,
    _ty,
    _uniform,
    _vec,
)
from ..types import BurstM32Config
from .burst_ops import (
    _buf_load_v4,
    _buf_ptr,
    _buf_rsrc,
    _buf_store_v4,
    _burst_builders,
    _burst_tensors,
    _load_v4_list,
    _load_words8,
    _load_x_bf16_v4,
    _pack_two_v4_to_v16i16,
    _permlanex16_i32,
    _run_compiled,
    _save_v4_list,
    _save_words8,
    _segment_ends,
    _select_f16_from_word,
    _sload_f_pair,
    _strix_extra_smem,
    _sum8_bf16_v4,
    _uniform_i32,
    _unpack_2words_bf16_v16i16,
    _wmma_bf16_wx,
    _zeros_v8_f32_fresh,
)


def _build_burst_m32_k128(
    k: int,
    waves_n: int,
    seg_parts: int,
    w_hint: int,
):
    key = (
        "gfx11_w4a16_burst_m32_k128",
        k,
        waves_n,
        seg_parts,
        w_hint,
    )
    if key in _burst_builders:
        return _burst_builders[key]

    assert waves_n in (2, 4, 6, 7, 8)
    assert seg_parts in (1, 4)

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    R = 32
    THREADS = 32 * waves_n
    HALF_WAVES = 2 * waves_n  # each 16-lane half-wave loads 1 row's K=128 half.
    ROW_ITERS = (R + HALF_WAVES - 1) // HALF_WAVES
    ROW_EXACT = ROW_ITERS * HALF_WAVES == R  # noqa: F841

    # Double-buffered X_half: 2 * (32 * 256 B) = 16,384 B
    # Double-buffered sx_lo + sx_hi: 4 * (32 * 4 B) = 512 B -> ZERO WAR races.
    # Total = 16,896 B (16.5 KiB -> 3 WGs/CU!), union with epilogue (<= 8,192 B).
    X_HALF_BYTES = R * 256  # 8,192 B
    SX_LO_BASE = 2 * X_HALF_BYTES  # 16,384 B (2 slots of 128 B)
    SX_HI_BASE = SX_LO_BASE + 2 * (R * 4)  # 16,640 B (2 slots of 128 B)
    TOTAL_K_LDS = SX_HI_BASE + 2 * (R * 4)  # 16,896 B
    EP_BYTES = waves_n * R * 32
    LDS_BYTES = max(TOTAL_K_LDS, EP_BYTES)
    LDS_DW = LDS_BYTES // 4

    kname = (
        f"gfx11_w4a16_burst_m32_bk128_k{k}"
        f"_bn{16 * waves_n}_w{waves_n}_s{seg_parts}_h{w_hint}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _rdna3_w4a16_burst_m32_k128(
        x: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        x_ptr = _base(x)
        qw_rsrc = _buf_rsrc(qw)
        ws_ptr = _buf_ptr(ws)
        of_ptr = _buf_ptr(off)
        y_rsrc = _buf_rsrc(y)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = fx.Uint32(_raw(m))
        n_u = fx.Uint32(_raw(n))
        last_row = m_u - 1
        max_tiles16 = n_u >> 4

        tid = fx.Uint32(fx.thread_idx.x)
        lane = tid & 31
        sub = lane & 15
        half = lane >> 4
        is_half0 = _raw(half == 0)
        odd = _raw(half == 1)
        wave_n = _uniform(tid >> 5)
        hw_id = wave_n * 2 + half  # 0 .. 2*waves_n - 1

        raw_tile16 = fx.Uint32(fx.block_idx.x) * waves_n + wave_n
        tile_ok = raw_tile16 < max_tiles16
        tile16 = _min(raw_tile16, max_tiles16 - 1)
        strip32 = tile16 >> 1
        sub16 = tile16 & 1
        row0 = fx.Uint32(fx.block_idx.y) * R

        w_soff_base = _uniform(strip32 * (16 * k) + sub16 * 256)
        w_voff = half * 512 + sub * 16
        f_dw_base = _uniform_i32(strip32 * (groups * 16) + sub16 * 8)

        # Cooperative half-wave-per-row X offsets (`sub = 0..15` covers 128 BF16s!).
        # CRITICAL: since R=32 and HALF_WAVES=2*waves_n are both even, row validity
        # `(wave_n * 2 + half) + it * (2*waves_n) < 32` is IDENTICAL to the wave-
        # uniform scalar predicate `(wave_n + it * waves_n) < 16`! Using the uniform
        # scalar predicate avoids AMDGPU StructurizeCFG exec-mask divergence before
        # s_barrier on wn=6/7 AND recomputing when ROW_ITERS > 2 cuts 40+ VGPRs.
        PRECOMP_X = ROW_ITERS <= 2
        sub_hi = sub & 8
        sub_lo = sub & 7
        x_row_byte_offs = []
        x_lds_offs = []
        x_row_ids = []
        if fx.const_expr(PRECOMP_X):
            for it in fx.range_constexpr(ROW_ITERS):
                r_raw = hw_id + it * HALF_WAVES
                r_safe = (
                    r_raw
                    if fx.const_expr((it + 1) * HALF_WAVES <= R)
                    else _min(r_raw, fx.Uint32(R - 1))
                )
                src_r = _min(row0 + r_safe, last_row)
                x_row_byte_offs.append((src_r * k + sub * 8) * 2)
                swiz_c = sub_hi | (sub_lo ^ (r_safe & 7))
                x_lds_offs.append(r_safe * 256 + swiz_c * 16)
                x_row_ids.append(r_safe)

        def fetch_x_half(g_u, half_k: int):
            g_bytes = g_u * (GROUP * 2) + half_k * 256
            if fx.const_expr(PRECOMP_X):
                return [_load_x_bf16_v4(x_ptr, bo + g_bytes) for bo in x_row_byte_offs]
            out = []
            for it in fx.range_constexpr(ROW_ITERS):
                r_raw = hw_id + it * HALF_WAVES
                r_safe = (
                    r_raw
                    if fx.const_expr((it + 1) * HALF_WAVES <= R)
                    else _min(r_raw, fx.Uint32(R - 1))
                )
                src_r = _min(row0 + r_safe, last_row)
                out.append(_load_x_bf16_v4(x_ptr, (src_r * k + sub * 8) * 2 + g_bytes))
            return out

        def commit_x_half_and_sx(x_buf_b, sx_slot_b, x_vecs):
            for it in fx.range_constexpr(ROW_ITERS):
                xv = x_vecs[it]
                # 4-stage butterfly inside 16-lane half-wave (matches shifts 1,2,4,8
                # of `_group_sums`; adding lo + hi matches shift 16 bit-for-bit!).
                s_val = _sum8_bf16_v4(xv)
                for shift in fx.range_constexpr(4):
                    s_val = s_val + fx.gpu.shuffle_xor(s_val, 1 << shift, 32)
                if fx.const_expr(PRECOMP_X):
                    r_safe = x_row_ids[it]
                    lds_o = x_lds_offs[it]
                else:
                    r_raw = hw_id + it * HALF_WAVES
                    r_safe = (
                        r_raw
                        if fx.const_expr((it + 1) * HALF_WAVES <= R)
                        else _min(r_raw, fx.Uint32(R - 1))
                    )
                    swiz_c = sub_hi | (sub_lo ^ (r_safe & 7))
                    lds_o = r_safe * 256 + swiz_c * 16
                if fx.const_expr((it + 1) * HALF_WAVES <= R):
                    llvm.store(xv, _gep(lds_ptr, x_buf_b + lds_o), alignment=16)
                    if sub == 0:
                        llvm.store(
                            _raw(s_val),
                            _gep(lds_ptr, sx_slot_b + r_safe * 4),
                            alignment=4,
                        )
                else:
                    # Two flat non-nested guards: avoids AMDGPU StructurizeCFG
                    # miscompile
                    # on nested `if (scalar) { if (sub==0) {} }` right before
                    # `s_barrier`.
                    w_ok = (wave_n + it * waves_n) < fx.Uint32(16)
                    if w_ok:
                        llvm.store(xv, _gep(lds_ptr, x_buf_b + lds_o), alignment=16)
                    if w_ok & (sub == 0):
                        llvm.store(
                            _raw(s_val),
                            _gep(lds_ptr, sx_slot_b + r_safe * 4),
                            alignment=4,
                        )

        def fetch_w_half(g_u, half_k: int):
            soff = w_soff_base + g_u * 4096
            p0 = half_k * 2
            return [
                _buf_load_v4(qw_rsrc, w_voff + p0 * 1024, soff, w_hint),
                _buf_load_v4(qw_rsrc, w_voff + (p0 + 1) * 1024, soff, w_hint),
            ]

        def fetch_f(g_u):
            return _sload_f_pair(
                ws_ptr, of_ptr, _uniform_i32(f_dw_base + fx.Int32(_raw(g_u)) * 16)
            )

        part = fx.make_rmem_tensor(16, fx.Float32)
        total = fx.make_rmem_tensor(16 if seg_parts > 1 else 1, fx.Float32)
        dots_r = fx.make_rmem_tensor(16, fx.Float32)
        part.fill(0)
        total.fill(0)

        w_q = fx.make_rmem_tensor(8, fx.Int32)
        ws_q = fx.make_rmem_tensor(8, fx.Int32)
        of_q = fx.make_rmem_tensor(8, fx.Int32)

        # Prologue: load x(0, lo), w(0, lo) 1 KiB half-burst + SMEM factors(0), stage
        # x(0, lo).
        # 1-half lookahead (`w_lo` loop-carried = 8 VGPRs, `w_hi` pure SSA inside loop)
        # cuts 16 VGPRs vs 2-half buffering AND lets `w_lo_nxt` coalesce directly into
        # `w_q` in Half 1 (`w_lo` is dead since Half 0) -> ZERO backedge copy & kVM0=0.
        x0_lo = fetch_x_half(fx.Uint32(0), 0)
        _save_v4_list(w_q, 0, fetch_w_half(fx.Uint32(0), 0))
        ws0, of0 = fetch_f(fx.Uint32(0))
        _save_words8(ws_q, 0, ws0)
        _save_words8(of_q, 0, of0)
        commit_x_half_and_sx(fx.Uint32(0), fx.Uint32(SX_LO_BASE), x0_lo)
        _lds_barrier()

        g_last = fx.Uint32(groups - 1)
        sub_swiz = sub & 7
        c_75 = fx.Float32(7.5)

        def load_xb_half(x_buf_b, rm: int, k_in_half: int):
            c0 = 2 * k_in_half
            c1 = c0 + 1
            sw0 = fx.Uint32(c0 & 8) | (fx.Uint32(c0 & 7) ^ sub_swiz)
            sw1 = fx.Uint32(c1 & 8) | (fx.Uint32(c1 & 7) ^ sub_swiz)
            r_base = (rm * 16 + sub) * 256
            v0 = _load(_gep(lds_ptr, x_buf_b + r_base + sw0 * 16), _vec(4, "i32"), 16)
            v1 = _load(_gep(lds_ptr, x_buf_b + r_base + sw1 * 16), _vec(4, "i32"), 16)
            return _pack_two_v4_to_v16i16(v0, v1)

        def run_half_wmma(w_half_vecs, x_buf_b, d0, d1):
            for p in fx.range_constexpr(2):
                wp = w_half_vecs[p]
                m0, m1, m2, m3 = _at(wp, 0), _at(wp, 1), _at(wp, 2), _at(wp, 3)
                o0 = _permlanex16_i32(m0)
                o1 = _permlanex16_i32(m1)
                o2 = _permlanex16_i32(m2)
                o3 = _permlanex16_i32(m3)

                w_k0 = _unpack_2words_bf16_v16i16(
                    llvm.select(is_half0, m0, o0), llvm.select(is_half0, m1, o1)
                )
                d0 = _wmma_bf16_wx(w_k0, load_xb_half(x_buf_b, 0, 4 * p + 0), d0)
                d1 = _wmma_bf16_wx(w_k0, load_xb_half(x_buf_b, 1, 4 * p + 0), d1)

                w_k1 = _unpack_2words_bf16_v16i16(
                    llvm.select(is_half0, m2, o2), llvm.select(is_half0, m3, o3)
                )
                d0 = _wmma_bf16_wx(w_k1, load_xb_half(x_buf_b, 0, 4 * p + 1), d0)
                d1 = _wmma_bf16_wx(w_k1, load_xb_half(x_buf_b, 1, 4 * p + 1), d1)

                w_k2 = _unpack_2words_bf16_v16i16(
                    llvm.select(is_half0, o0, m0), llvm.select(is_half0, o1, m1)
                )
                d0 = _wmma_bf16_wx(w_k2, load_xb_half(x_buf_b, 0, 4 * p + 2), d0)
                d1 = _wmma_bf16_wx(w_k2, load_xb_half(x_buf_b, 1, 4 * p + 2), d1)

                w_k3 = _unpack_2words_bf16_v16i16(
                    llvm.select(is_half0, o2, m2), llvm.select(is_half0, o3, m3)
                )
                d0 = _wmma_bf16_wx(w_k3, load_xb_half(x_buf_b, 0, 4 * p + 3), d0)
                d1 = _wmma_bf16_wx(w_k3, load_xb_half(x_buf_b, 1, 4 * p + 3), d1)
            return d0, d1

        for step in range(groups):
            g_u = fx.Uint32(_raw(step))
            g_bit = g_u & 1
            nxt_bit = g_bit ^ 1
            g_nxt = _min(g_u + 1, g_last)

            # ---- Half 0 (K=0..127): prefetch x(g, hi) + w(g, hi) while consuming w(g,
            # lo) ----
            x_hi = fetch_x_half(g_u, 1)
            fx.rocdl.sched_barrier(0)
            w_hi = fetch_w_half(g_u, 1)
            fx.rocdl.sched_barrier(0)

            w_lo = _load_v4_list(w_q, 0, 2)

            d0 = _zeros_v8_f32_fresh()
            d1 = _zeros_v8_f32_fresh()
            d0, d1 = run_half_wmma(w_lo, fx.Uint32(0), d0, d1)
            for v in fx.range_constexpr(8):
                dots_r[v] = fx.Float32(_at(d0, v))
                dots_r[8 + v] = fx.Float32(_at(d1, v))

            commit_x_half_and_sx(
                fx.Uint32(X_HALF_BYTES), fx.Uint32(SX_HI_BASE) + g_bit * 128, x_hi
            )
            _lds_barrier()

            # ---- Half 1 (K=128..255): prefetch x(g+1, lo) + w(g+1, lo) + f(g+1) while
            # consuming w(g, hi) ----
            # `w_lo` is already dead here, so `w_lo_nxt` coalesces directly into `w_q`.
            x_lo_nxt = fetch_x_half(g_nxt, 0)
            fx.rocdl.sched_barrier(0)
            w_lo_nxt = fetch_w_half(g_nxt, 0)
            ws_n, of_n = fetch_f(g_nxt)
            fx.rocdl.sched_barrier(0)

            ws_cur = _load_words8(ws_q, 0)
            of_cur = _load_words8(of_q, 0)

            d0_in = llvm.mlir_undef(_vec(8, "f32"))
            d1_in = llvm.mlir_undef(_vec(8, "f32"))
            for v in fx.range_constexpr(8):
                d0_in = llvm.insertelement(d0_in, _raw(dots_r[v]), _raw(fx.Int32(v)))
                d1_in = llvm.insertelement(
                    d1_in, _raw(dots_r[8 + v]), _raw(fx.Int32(v))
                )
            d0_f, d1_f = run_half_wmma(w_hi, fx.Uint32(X_HALF_BYTES), d0_in, d1_in)

            # Bit-exact `sx[row, g] = sx_lo + sx_hi` (matches `_group_sums` shift 16!).
            sx_lo_slot = fx.Uint32(SX_LO_BASE) + g_bit * 128
            sx_hi_slot = fx.Uint32(SX_HI_BASE) + g_bit * 128
            sx0 = fx.Float32(
                _load(_gep(lds_ptr, sx_lo_slot + sub * 4), _ty("f32"), 4)
            ) + fx.Float32(_load(_gep(lds_ptr, sx_hi_slot + sub * 4), _ty("f32"), 4))
            sx1 = fx.Float32(
                _load(_gep(lds_ptr, sx_lo_slot + (16 + sub) * 4), _ty("f32"), 4)
            ) + fx.Float32(
                _load(_gep(lds_ptr, sx_hi_slot + (16 + sub) * 4), _ty("f32"), 4)
            )

            for v in fx.range_constexpr(8):
                w_sc = _select_f16_from_word(ws_cur[v], odd)
                z_of = _select_f16_from_word(of_cur[v], odd) + c_75
                part[v] = _fma(
                    w_sc, _fma(z_of, sx0, fx.Float32(_at(d0_f, v))), fx.Float32(part[v])
                )
                part[8 + v] = _fma(
                    w_sc,
                    _fma(z_of, sx1, fx.Float32(_at(d1_f, v))),
                    fx.Float32(part[8 + v]),
                )

            if fx.const_expr(len(ends) > 1):
                if g_u == ends[0]:
                    for cell in fx.range_constexpr(16):
                        total[cell] = fx.Float32(part[cell])
                        part[cell] = fx.Float32(0.0)
                else:
                    is_end = g_u == ends[1]
                    for e_i in fx.range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == ends[e_i])
                    if is_end:
                        for cell in fx.range_constexpr(16):
                            total[cell] = fx.Float32(total[cell]) + fx.Float32(
                                part[cell]
                            )
                            part[cell] = fx.Float32(0.0)

            _save_v4_list(w_q, 0, w_lo_nxt)
            _save_words8(ws_q, 0, ws_n)
            _save_words8(of_q, 0, of_n)
            commit_x_half_and_sx(
                fx.Uint32(0), fx.Uint32(SX_LO_BASE) + nxt_bit * 128, x_lo_nxt
            )
            _lds_barrier()

        # Union-LDS coalesced 16-byte `buffer_store_b128` BF16 epilogue.
        result = total if seg_parts > 1 else part
        wave_lds = wave_n * (R * 32)
        for rm in fx.range_constexpr(2):
            row_lds = wave_lds + (rm * 16 + sub) * 32
            for v in fx.range_constexpr(8):
                bf16_v = llvm.fptrunc(_ty("bf16"), _raw(fx.Float32(result[rm * 8 + v])))
                col_in_tile = fx.Uint32(2 * v) + half
                llvm.store(
                    bf16_v, _gep(lds_ptr, row_lds + col_in_tile * 2), alignment=2
                )
        _lds_barrier()

        ep_row = lane >> 1
        ep_hc = lane & 1
        col_b = (tile16 * 16 + ep_hc * 8) * 2
        row_stride_b = n_u * 2
        for rm in fx.range_constexpr(2):
            r_in_wg = rm * 16 + ep_row
            out_row = row0 + r_in_wg
            v4_bf16 = _load(
                _gep(lds_ptr, wave_lds + r_in_wg * 32 + ep_hc * 16), _vec(4, "i32"), 16
            )
            if (out_row < m_u) & tile_ok:
                _buf_store_v4(
                    v4_bf16, y_rsrc, out_row * row_stride_b + col_b, fx.Int32(0)
                )

    @flyc.jit
    def _launch_w4a16_burst_m32_k128(
        x: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
        grid_m: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _rdna3_w4a16_burst_m32_k128(x, qw, ws, off, y, m, n).launch(
            grid=(grid_n, grid_m, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _burst_builders[key] = (_launch_w4a16_burst_m32_k128, LDS_BYTES)
    return _launch_w4a16_burst_m32_k128, LDS_BYTES


def w4a16_burst_m32_k128(
    x: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: BurstM32Config,
) -> torch.Tensor:
    """Stage half a group at a time with 1 KiB weight bursts."""
    m, k = x.shape
    n = ws.shape[0]
    out = x.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return out
    segments = 1 if n > 16384 else 4
    jit, static_lds = _build_burst_m32_k128(k, config.waves_n, segments, config.w_hint)
    key = (_build_burst_m32_k128, x.device, k, config.waves_n, segments, config.w_hint)
    extra_smem = _strix_extra_smem(static_lds, config.lds_cap_kb)
    grid_n = (n + config.bn - 1) // config.bn
    grid_m = (m + config.bm - 1) // config.bm
    tensors = _burst_tensors(x, qw, ws, off, out)
    _run_compiled(
        key,
        jit,
        tensors,
        range(len(tensors)),
        (m, n, grid_n, grid_m, extra_smem, _stream(x)),
    )
    return out
