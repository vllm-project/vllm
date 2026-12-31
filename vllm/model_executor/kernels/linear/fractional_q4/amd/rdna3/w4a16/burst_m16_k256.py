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
from ..types import BurstM16Config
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


def _build_burst_m16_k256(
    k: int,
    waves_n: int,
    seg_parts: int,
    w_hint: int,
):
    key = (
        "gfx11_w4a16_burst_m16_k256",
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
    R = 16
    THREADS = 32 * waves_n
    ROW_ITERS = (R + waves_n - 1) // waves_n
    ROW_EXACT = ROW_ITERS * waves_n == R  # noqa: F841

    # Double-buffered LDS: each slot holds X [16, 256] BF16 (8192 B) + sx [16] F32 (64
    # B).
    # Total = 2 * 8256 = 16,512 B (3 WGs/CU on 64 KiB CU!), union with epilogue (<= 4096
    # B).
    X_SLOT_BYTES = R * 512
    BUF_STRIDE_BYTES = X_SLOT_BYTES + R * 4  # 8256 B (16-byte aligned!)
    EP_BYTES = waves_n * R * 32
    LDS_BYTES = max(2 * BUF_STRIDE_BYTES, EP_BYTES)
    LDS_DW = LDS_BYTES // 4

    kname = (
        f"gfx11_w4a16_burst_m16_bk256_k{k}"
        f"_bn{16 * waves_n}_w{waves_n}_s{seg_parts}_h{w_hint}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _rdna3_w4a16_burst_m16_k256(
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

        raw_tile16 = fx.Uint32(fx.block_idx.x) * waves_n + wave_n
        tile_ok = raw_tile16 < max_tiles16
        tile16 = _min(raw_tile16, max_tiles16 - 1)
        strip32 = tile16 >> 1
        sub16 = tile16 & 1
        row0 = fx.Uint32(fx.block_idx.y) * R

        # Weight 2 KiB contiguous burst base (uniform SGPR) + 512B coalesced wave32
        # voff.
        w_soff_base = _uniform(strip32 * (16 * k) + sub16 * 256)
        w_voff = half * 512 + sub * 16
        f_dw_base = _uniform_i32(strip32 * (groups * 16) + sub16 * 8)

        # Cooperative wave-per-row X offsets (32 lanes x 8 BF16 = full 256-elem group!).
        # Precompute when ROW_ITERS <= 2; recompute on the fly for larger ROW_ITERS
        # to cut 16-32 VGPRs on wn=2/4/6/7 and boost occupancy to 12-16 w/SIMD.
        PRECOMP_X = ROW_ITERS <= 2
        lane_hi = lane & 24
        lane_lo = lane & 7
        x_row_byte_offs = []
        x_lds_offs = []
        x_row_ids = []
        x_row_valids = []
        if fx.const_expr(PRECOMP_X):
            for it in fx.range_constexpr(ROW_ITERS):
                r_raw = wave_n + it * waves_n
                if fx.const_expr((it + 1) * waves_n <= R):
                    r_safe = r_raw
                    valid = None
                else:
                    valid = r_raw < R
                    r_safe = _min(r_raw, fx.Uint32(R - 1))
                src_r = _min(row0 + r_safe, last_row)
                x_row_byte_offs.append((src_r * k + lane * 8) * 2)
                swiz_c = lane_hi | (lane_lo ^ (r_safe & 7))
                x_lds_offs.append(r_safe * 512 + swiz_c * 16)
                x_row_ids.append(r_safe)
                x_row_valids.append(valid)

        def fetch_x(g_u):
            g_bytes = g_u * (GROUP * 2)
            if fx.const_expr(PRECOMP_X):
                return [_load_x_bf16_v4(x_ptr, bo + g_bytes) for bo in x_row_byte_offs]
            out = []
            for it in fx.range_constexpr(ROW_ITERS):
                r_raw = wave_n + it * waves_n
                r_safe = (
                    r_raw
                    if fx.const_expr((it + 1) * waves_n <= R)
                    else _min(r_raw, fx.Uint32(R - 1))
                )
                src_r = _min(row0 + r_safe, last_row)
                out.append(_load_x_bf16_v4(x_ptr, (src_r * k + lane * 8) * 2 + g_bytes))
            return out

        def commit_x_and_sx(buf_b, x_vecs):
            for it in fx.range_constexpr(ROW_ITERS):
                xv = x_vecs[it]
                # Exact `_group_sums(x)` tree: 8 sequential FP32 adds + 5-stage xor
                # shuffle.
                s_val = _sum8_bf16_v4(xv)
                for shift in fx.range_constexpr(5):
                    s_val = s_val + fx.gpu.shuffle_xor(s_val, 1 << shift, 32)
                if fx.const_expr(PRECOMP_X):
                    valid = x_row_valids[it]
                    r_safe = x_row_ids[it]
                    lds_o = x_lds_offs[it]
                else:
                    r_raw = wave_n + it * waves_n
                    if fx.const_expr((it + 1) * waves_n <= R):
                        valid = None
                        r_safe = r_raw
                    else:
                        valid = r_raw < R
                        r_safe = _min(r_raw, fx.Uint32(R - 1))
                    swiz_c = lane_hi | (lane_lo ^ (r_safe & 7))
                    lds_o = r_safe * 512 + swiz_c * 16
                if fx.const_expr(valid is None):
                    llvm.store(xv, _gep(lds_ptr, buf_b + lds_o), alignment=16)
                    if lane == 0:
                        llvm.store(
                            _raw(s_val),
                            _gep(lds_ptr, buf_b + X_SLOT_BYTES + r_safe * 4),
                            alignment=4,
                        )
                else:
                    # Two flat non-nested guards avoid AMDGPU StructurizeCFG bloat
                    # before s_barrier.
                    if valid:
                        llvm.store(xv, _gep(lds_ptr, buf_b + lds_o), alignment=16)
                    if valid & (lane == 0):
                        llvm.store(
                            _raw(s_val),
                            _gep(lds_ptr, buf_b + X_SLOT_BYTES + r_safe * 4),
                            alignment=4,
                        )

        def fetch_w(g_u):
            soff = w_soff_base + g_u * 4096
            return [
                _buf_load_v4(qw_rsrc, w_voff + p * 1024, soff, w_hint)
                for p in fx.range_constexpr(4)
            ]

        def fetch_f(g_u):
            return _sload_f_pair(
                ws_ptr, of_ptr, _uniform_i32(f_dw_base + fx.Int32(_raw(g_u)) * 16)
            )

        part = fx.make_rmem_tensor(8, fx.Float32)
        total = fx.make_rmem_tensor(8 if seg_parts > 1 else 1, fx.Float32)
        part.fill(0)
        total.fill(0)

        w_q = fx.make_rmem_tensor(16, fx.Int32)
        ws_q = fx.make_rmem_tensor(8, fx.Int32)
        of_q = fx.make_rmem_tensor(8, fx.Int32)

        # Prologue: load x(0), w(0) 2 KiB burst + SMEM factors(0), stage x(0)+sx(0) ->
        # LDS[0].
        x0 = fetch_x(fx.Uint32(0))
        _save_v4_list(w_q, 0, fetch_w(fx.Uint32(0)))
        ws0, of0 = fetch_f(fx.Uint32(0))
        _save_words8(ws_q, 0, ws0)
        _save_words8(of_q, 0, of0)
        commit_x_and_sx(fx.Uint32(0), x0)
        _lds_barrier()

        g_last = fx.Uint32(groups - 1)
        sub_swiz = sub & 7
        row_lds_base = sub * 512
        c_75 = fx.Float32(7.5)

        def load_xb(buf_b, k_step: int):
            c0 = 2 * k_step
            c1 = c0 + 1
            sw0 = fx.Uint32(c0 & 24) | (fx.Uint32(c0 & 7) ^ sub_swiz)
            sw1 = fx.Uint32(c1 & 24) | (fx.Uint32(c1 & 7) ^ sub_swiz)
            v0 = _load(
                _gep(lds_ptr, buf_b + row_lds_base + sw0 * 16), _vec(4, "i32"), 16
            )
            v1 = _load(
                _gep(lds_ptr, buf_b + row_lds_base + sw1 * 16), _vec(4, "i32"), 16
            )
            return _pack_two_v4_to_v16i16(v0, v1)

        def run_group_body(g_u, buf_b, w_cur, ws_cur, of_cur, part_r, total_r):
            sx_val = fx.Float32(
                _load(_gep(lds_ptr, buf_b + X_SLOT_BYTES + sub * 4), _ty("f32"), 4)
            )
            dots = _zeros_v8_f32_fresh()

            # Strict ascending K order `k = 0..15` -> bit-exact with `_group_wmma`.
            for p in fx.range_constexpr(4):
                wp = w_cur[p]
                m0, m1, m2, m3 = _at(wp, 0), _at(wp, 1), _at(wp, 2), _at(wp, 3)
                o0 = _permlanex16_i32(m0)
                o1 = _permlanex16_i32(m1)
                w_k0 = _unpack_2words_bf16_v16i16(
                    llvm.select(is_half0, m0, o0), llvm.select(is_half0, m1, o1)
                )
                dots = _wmma_bf16_wx(w_k0, load_xb(buf_b, 4 * p + 0), dots)

                o2 = _permlanex16_i32(m2)
                o3 = _permlanex16_i32(m3)
                w_k1 = _unpack_2words_bf16_v16i16(
                    llvm.select(is_half0, m2, o2), llvm.select(is_half0, m3, o3)
                )
                dots = _wmma_bf16_wx(w_k1, load_xb(buf_b, 4 * p + 1), dots)

                w_k2 = _unpack_2words_bf16_v16i16(
                    llvm.select(is_half0, o0, m0), llvm.select(is_half0, o1, m1)
                )
                dots = _wmma_bf16_wx(w_k2, load_xb(buf_b, 4 * p + 2), dots)

                w_k3 = _unpack_2words_bf16_v16i16(
                    llvm.select(is_half0, o2, m2), llvm.select(is_half0, o3, m3)
                )
                dots = _wmma_bf16_wx(w_k3, load_xb(buf_b, 4 * p + 3), dots)

            for v in fx.range_constexpr(8):
                w_sc = _select_f16_from_word(ws_cur[v], odd)
                z_of = _select_f16_from_word(of_cur[v], odd) + c_75
                val = _fma(z_of, sx_val, fx.Float32(_at(dots, v)))
                part_r[v] = _fma(w_sc, val, fx.Float32(part_r[v]))

            if fx.const_expr(len(ends) > 1):
                if g_u == ends[0]:
                    for v in fx.range_constexpr(8):
                        total_r[v] = fx.Float32(part_r[v])
                        part_r[v] = fx.Float32(0.0)
                else:
                    is_end = g_u == ends[1]
                    for e_i in fx.range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == ends[e_i])
                    if is_end:
                        for v in fx.range_constexpr(8):
                            total_r[v] = fx.Float32(total_r[v]) + fx.Float32(part_r[v])
                            part_r[v] = fx.Float32(0.0)

        if fx.const_expr(groups % 2 == 0):
            # 2-group ping-pong: `w_even` is loop-carried, `w_odd` is pure SSA ->
            # ZERO PHI-elimination copies, compile-time constant LDS[0]/LDS[1],
            # single `s_clause 0x3` 2 KiB burst per group, and kVM0=0 for ALL K.
            for pair in range(groups // 2):
                g0 = fx.Uint32(_raw(pair)) * 2
                g1 = g0 + 1
                g2 = _min(g0 + 2, g_last)

                # Phase 0 (even group g0, LDS[0]): prefetch x(g1) + w_odd(g1) + f(g1)
                x1 = fetch_x(g1)
                fx.rocdl.sched_barrier(0)
                w_odd = fetch_w(g1)
                ws1, of1 = fetch_f(g1)
                fx.rocdl.sched_barrier(0)

                w_even = _load_v4_list(w_q, 0, 4)
                ws0_c = _load_words8(ws_q, 0)
                of0_c = _load_words8(of_q, 0)
                run_group_body(g0, fx.Uint32(0), w_even, ws0_c, of0_c, part, total)

                commit_x_and_sx(fx.Uint32(BUF_STRIDE_BYTES), x1)
                _lds_barrier()

                # Phase 1 (odd group g1, LDS[1]): `w_even` is dead -> `w_even_nxt`
                # coalesces directly into `w_q` with ZERO copy and kVM0=0.
                x2 = fetch_x(g2)
                fx.rocdl.sched_barrier(0)
                w_even_nxt = fetch_w(g2)
                ws2, of2 = fetch_f(g2)
                fx.rocdl.sched_barrier(0)

                run_group_body(
                    g1, fx.Uint32(BUF_STRIDE_BYTES), w_odd, ws1, of1, part, total
                )

                _save_v4_list(w_q, 0, w_even_nxt)
                _save_words8(ws_q, 0, ws2)
                _save_words8(of_q, 0, of2)
                commit_x_and_sx(fx.Uint32(0), x2)
                _lds_barrier()
        else:
            for step in range(groups):
                g_u = fx.Uint32(_raw(step))
                buf_bit = g_u & 1
                buf_b = buf_bit * BUF_STRIDE_BYTES
                nxt_b = (buf_bit ^ 1) * BUF_STRIDE_BYTES
                g_nxt = _min(g_u + 1, g_last)

                x_nxt = fetch_x(g_nxt)
                fx.rocdl.sched_barrier(0)
                w_nxt = fetch_w(g_nxt)
                ws_n, of_n = fetch_f(g_nxt)
                fx.rocdl.sched_barrier(0)

                w_cur = _load_v4_list(w_q, 0, 4)
                ws_cur = _load_words8(ws_q, 0)
                of_cur = _load_words8(of_q, 0)
                run_group_body(g_u, buf_b, w_cur, ws_cur, of_cur, part, total)

                _save_v4_list(w_q, 0, w_nxt)
                _save_words8(ws_q, 0, ws_n)
                _save_words8(of_q, 0, of_n)
                commit_x_and_sx(nxt_b, x_nxt)
                _lds_barrier()

        # Union-LDS coalesced 16-byte `buffer_store_b128` BF16 epilogue.
        result = total if seg_parts > 1 else part
        wave_lds = wave_n * (R * 32)
        row_lds = wave_lds + sub * 32
        for v in fx.range_constexpr(8):
            bf16_v = llvm.fptrunc(_ty("bf16"), _raw(fx.Float32(result[v])))
            col_in_tile = fx.Uint32(2 * v) + half
            llvm.store(bf16_v, _gep(lds_ptr, row_lds + col_in_tile * 2), alignment=2)
        _lds_barrier()

        ep_row = lane >> 1
        ep_hc = lane & 1
        out_row = row0 + ep_row
        v4_bf16 = _load(
            _gep(lds_ptr, wave_lds + ep_row * 32 + ep_hc * 16), _vec(4, "i32"), 16
        )
        if (out_row < m_u) & tile_ok:
            col_b = (tile16 * 16 + ep_hc * 8) * 2
            _buf_store_v4(v4_bf16, y_rsrc, out_row * (n_u * 2) + col_b, fx.Int32(0))

    @flyc.jit
    def _launch_w4a16_burst_m16_k256(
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
        _rdna3_w4a16_burst_m16_k256(x, qw, ws, off, y, m, n).launch(
            grid=(grid_n, grid_m, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _burst_builders[key] = (_launch_w4a16_burst_m16_k256, LDS_BYTES)
    return _launch_w4a16_burst_m16_k256, LDS_BYTES


def w4a16_burst_m16_k256(
    x: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: BurstM16Config,
) -> torch.Tensor:
    """Load a full 256-column group per stage with 2 KiB weight bursts."""
    m, k = x.shape
    n = ws.shape[0]
    out = x.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return out
    segments = 1 if n > 16384 else 4
    jit, static_lds = _build_burst_m16_k256(k, config.waves_n, segments, config.w_hint)
    key = (_build_burst_m16_k256, x.device, k, config.waves_n, segments, config.w_hint)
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
