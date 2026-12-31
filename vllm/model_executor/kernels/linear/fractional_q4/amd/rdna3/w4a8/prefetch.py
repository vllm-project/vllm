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
    _constant_space,
    _fma,
    _gep,
    _lds_barrier,
    _load,
    _min,
    _raw,
    _stream,
    _strix_extra_smem,
    _ty,
    _uniform,
    _vec,
)
from .buffer_ops import (
    _buf_load_i32,
    _buf_load_v4,
    _buf_ptr,
    _buf_rsrc,
    _buf_store_v4,
    _builders,
    _load_v4,
    _load_v4_list,
    _permlanex16_i32,
    _run_compiled,
    _save_v4,
    _save_v4_list,
    _seg_parts_for_n,
    _segment_ends,
    _select_f16_from_word,
    _sload_f_pair,
    _uniform_i32,
    _unpack_2words,
    _wmma_iu8_wx,
    _zeros_v8_i32,
)


def _save_v8(rmem, offset, vec8):
    for j in fx.range_constexpr(8):
        rmem[offset + j] = fx.Int32(_at(vec8, j))


def _load_v8(rmem, offset):
    vec = llvm.mlir_undef(_vec(8, "i32"))
    for j in fx.range_constexpr(8):
        w = fx.Int32(rmem[offset + j])
        vec = llvm.insertelement(vec, _raw(w), _raw(fx.Int32(j)))
    return vec


def _get_lds_x_launcher(
    k: int,
    tiles_m: int,
    waves_n: int,
    seg_parts: int,
    w_hint: int,
    rolling: bool,
):
    key = ("lds_x", rolling, k, tiles_m, waves_n, seg_parts, w_hint)
    if key in _builders:
        return _builders[key]

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    R = 16 * tiles_m
    THREADS = 32 * waves_n
    N_X_CHUNKS = R * 16  # 16 uint4s per row per K=256 group
    X_ITERS = (N_X_CHUNKS + THREADS - 1) // THREADS
    # LDS: double-buffered s_x [2][R][16] uint4 = 2*R*16*4 dwords, union with
    # epilogue bf16 staging [waves_n][R][16] bf16 = waves_n*R*8 dwords.
    SX_BUF_BYTES = R * 256
    LDS_BYTES = max(2 * SX_BUF_BYTES, waves_n * R * 32)
    LDS_DW = LDS_BYTES // 4
    kname = (
        f"gfx11_w4a8_prefetch_r{int(rolling)}_k{k}"
        f"_m{R}_bn{16 * waves_n}_s{seg_parts}_h{w_hint}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _rdna3_w4a8_prefetch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        qx_rsrc = _buf_rsrc(qx)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        y_rsrc = _buf_rsrc(y)
        xs_rsrc = _buf_rsrc(xs)
        ws_base_c = _constant_space(_base(ws))
        off_base_c = _constant_space(_base(off))
        xs_base_c = _constant_space(_base(xs))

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

        f_dw_base = _uniform_i32((tile16 >> 1) * (groups * 16) + (tile16 & 1) * 8)
        # Weight base (uniform SGPR) + static voffset (512B coalesced wave32).
        w_soff_base = strip32 * (16 * k) + sub16 * 256
        w_voff = half * 512 + sub * 16
        # Uniform SMEM pointers for ws & off (32 bytes = 16 fp16 per group).
        f_byte_base = strip32 * (groups * 64) + sub16 * 32
        ws_ptr = _gep(ws_base_c, f_byte_base)
        off_ptr = _gep(off_base_c, f_byte_base)

        # Cooperative qx load offsets (static voffsets + uniform group*256).
        x_voffs = []
        x_lds_offs = []
        x_guards = []
        for it in fx.range_constexpr(X_ITERS):
            idx = tid + it * THREADS
            if fx.const_expr(X_ITERS * THREADS == N_X_CHUNKS):
                valid = None
                c_idx = idx
            else:
                valid = idx < N_X_CHUNKS
                c_idx = _min(idx, fx.Uint32(N_X_CHUNKS - 1))
            xr = c_idx >> 4
            xk = c_idx & 15
            src_r = _min(row0 + xr, last_row)
            x_voffs.append(src_r * k + xk * 16)
            swiz_k = xk ^ (xr & 7)
            x_lds_offs.append((xr * 16 + swiz_k) * 16)
            x_guards.append(valid)

        # Per-lane sx static byte offsets (one per row tile, L0 cached).
        sx_voffs = [
            _min(row0 + rm * 16 + sub, last_row) * (groups * 4)
            for rm in fx.range_constexpr(tiles_m)
        ]

        def fetch_x(g):
            soff = g * GROUP
            return [_buf_load_v4(qx_rsrc, vo, soff, 0) for vo in x_voffs]

        def commit_x(base_b, x_vecs):
            for it in fx.range_constexpr(X_ITERS):
                if fx.const_expr(x_guards[it] is None):
                    llvm.store(
                        x_vecs[it], _gep(lds_ptr, x_lds_offs[it] + base_b), alignment=16
                    )
                else:
                    if x_guards[it]:
                        llvm.store(
                            x_vecs[it],
                            _gep(lds_ptr, x_lds_offs[it] + base_b),
                            alignment=16,
                        )

        def fetch_w_p(g, p: int):
            return _buf_load_v4(
                qw_rsrc, w_voff + p * 1024, w_soff_base + g * 4096, w_hint
            )

        def fetch_w(g):
            soff = w_soff_base + g * 4096
            return [
                _buf_load_v4(qw_rsrc, w_voff + p * 1024, soff, w_hint)
                for p in fx.range_constexpr(4)
            ]

        def fetch_f(g):
            if fx.const_expr(rolling):
                return _sload_f_pair(
                    _buf_ptr(ws),
                    _buf_ptr(off),
                    _uniform_i32(f_dw_base + fx.Int32(_raw(g)) * 16),
                )
            off_b = g * 64
            ws_v = _load(_gep(ws_ptr, off_b), _vec(8, "i32"), 32)
            of_v = _load(_gep(off_ptr, off_b), _vec(8, "i32"), 32)
            return ws_v, of_v

        def fetch_sx(g):
            soff = g * 4
            return [_buf_load_i32(sx_rsrc, vo, soff, 0) for vo in sx_voffs]

        # Accumulators: part (current FP32 segment) + total (sum across segments).
        CELLS = tiles_m * 8
        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(CELLS, fx.Float32)
        part.fill(0)
        total.fill(0)

        # Software-pipelined rmem queues (compile-time indexed -> SROA to VGPR/SGPR).
        g_last = fx.Uint32(groups - 1)
        w_q = fx.make_rmem_tensor(8 if rolling else 16, fx.Int32)
        ws_q = fx.make_rmem_tensor(8, fx.Int32)
        of_q = fx.make_rmem_tensor(8, fx.Int32)
        x_q = fx.make_rmem_tensor(X_ITERS * 4, fx.Int32)
        sx_q = fx.make_rmem_tensor(tiles_m, fx.Int32)

        # Stage group zero and prefetch the next activation before the barrier.
        x0 = fetch_x(fx.Uint32(0))
        if fx.const_expr(not rolling):
            _save_v4_list(w_q, 0, fetch_w(fx.Uint32(0)))
            ws0, of0 = fetch_f(fx.Uint32(0))
            _save_v8(ws_q, 0, ws0)
            _save_v8(of_q, 0, of0)
        sx0 = fetch_sx(fx.Uint32(0))
        for rm in fx.range_constexpr(tiles_m):
            sx_q[rm] = fx.Int32(sx0[rm])
        if fx.const_expr(rolling):
            _save_v4(w_q, 0, fetch_w_p(fx.Uint32(0), 0))
            _save_v4(w_q, 4, fetch_w_p(fx.Uint32(0), 1))
        commit_x(fx.Uint32(0), x0)
        if fx.const_expr(not rolling):
            _save_v4_list(x_q, 0, fetch_x(_min(fx.Uint32(1), g_last)))
        _lds_barrier()

        sub_swiz = sub & 7
        # Single-step K-loop (one WMMA chain per tile_m -> immune to LLVM 2-chain
        # zero-coalescer bug, 2x smaller I-cache footprint, works for any groups).
        for step in range(groups):
            g_u = fx.Uint32(_raw(step))
            buf_bit = g_u & 1
            buf_b = buf_bit * SX_BUF_BYTES
            nxt_b = (buf_bit ^ 1) * SX_BUF_BYTES

            g_next = _min(g_u + 1, g_last)
            sx_cur = [_raw(fx.Int32(sx_q[rm])) for rm in fx.range_constexpr(tiles_m)]
            # A rolling K64 queue holds two loads. Whole-group prefetch
            # stages all four loads and the following activation in registers.
            if fx.const_expr(rolling):
                ws_cur, of_cur = fetch_f(g_u)
                x_pending = fetch_x(g_next)
            else:
                w_cur = _load_v4_list(w_q, 0, 4)
                ws_cur = _load_v8(ws_q, 0)
                of_cur = _load_v8(of_q, 0)
                x_pending = _load_v4_list(x_q, 0, X_ITERS)

                _save_v4_list(w_q, 0, fetch_w(g_next))
                ws_n, of_n = fetch_f(g_next)
                _save_v8(ws_q, 0, ws_n)
                _save_v8(of_q, 0, of_n)
            sx_n = fetch_sx(g_next)
            for rm in fx.range_constexpr(tiles_m):
                sx_q[rm] = fx.Int32(sx_n[rm])

            fx.rocdl.sched_barrier(0)

            dots = [_zeros_v8_i32() for _ in fx.range_constexpr(tiles_m)]
            for p in fx.range_constexpr(4):
                if fx.const_expr(rolling):
                    slot = (p & 1) * 4
                    w_pair = _load_v4(w_q, slot)
                    if fx.const_expr(p < 2):
                        _save_v4(w_q, slot, fetch_w_p(g_u, p + 2))
                    else:
                        _save_v4(w_q, slot, fetch_w_p(g_next, p - 2))
                    fx.rocdl.sched_barrier(0)
                else:
                    w_pair = w_cur[p]
                for h in fx.range_constexpr(2):
                    m0 = _at(w_pair, 2 * h)
                    m1 = _at(w_pair, 2 * h + 1)
                    o0 = _permlanex16_i32(m0)
                    o1 = _permlanex16_i32(m1)
                    w_even = _unpack_2words(
                        llvm.select(is_half0, m0, o0),
                        llvm.select(is_half0, m1, o1),
                    )
                    k_even = 4 * p + h
                    sw_e = (fx.Uint32(k_even & 7) ^ sub_swiz) * 16
                    hi_e = 128 if (k_even & 8) else 0
                    for rm in fx.range_constexpr(tiles_m):
                        x_off = (rm * 16 + sub) * 256 + sw_e + buf_b
                        xb = _load(_gep(_gep(lds_ptr, x_off), hi_e), _vec(4, "i32"), 16)
                        dots[rm] = _wmma_iu8_wx(w_even, xb, dots[rm])
                    w_odd = _unpack_2words(
                        llvm.select(is_half0, o0, m0),
                        llvm.select(is_half0, o1, m1),
                    )
                    k_odd = 4 * p + 2 + h
                    sw_o = (fx.Uint32(k_odd & 7) ^ sub_swiz) * 16
                    hi_o = 128 if (k_odd & 8) else 0
                    for rm in fx.range_constexpr(tiles_m):
                        x_off = (rm * 16 + sub) * 256 + sw_o + buf_b
                        xb = _load(_gep(_gep(lds_ptr, x_off), hi_o), _vec(4, "i32"), 16)
                        dots[rm] = _wmma_iu8_wx(w_odd, xb, dots[rm])

                    if fx.const_expr(rolling):
                        fx.rocdl.sched_barrier(0)
            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[rm]))
                for rm in fx.range_constexpr(tiles_m)
            ]
            for v in fx.range_constexpr(8):
                if fx.const_expr(rolling):
                    w_sc = _select_f16_from_word(ws_cur[v], odd)
                    z_of = _select_f16_from_word(of_cur[v], odd)
                else:
                    w_sc = _select_f16_from_word(_at(ws_cur, v), odd)
                    z_of = _select_f16_from_word(_at(of_cur, v), odd)
                for rm in fx.range_constexpr(tiles_m):
                    dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(dots[rm], v)))
                    val = _fma(z_of, sx_f[rm], dot_f)
                    cell = rm * 8 + v
                    part[cell] = _fma(w_sc, val, fx.Float32(part[cell]))

            if fx.const_expr(len(ends) > 1):
                if g_u == ends[0]:
                    for cell in fx.range_constexpr(CELLS):
                        total[cell] = fx.Float32(part[cell])
                        part[cell] = fx.Float32(0)
                else:
                    is_end = g_u == ends[1]
                    for e_i in fx.range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == ends[e_i])
                    if is_end:
                        for cell in fx.range_constexpr(CELLS):
                            total[cell] = fx.Float32(total[cell]) + fx.Float32(
                                part[cell]
                            )
                            part[cell] = fx.Float32(0)

            commit_x(nxt_b, x_pending)
            if fx.const_expr(not rolling):
                _save_v4_list(x_q, 0, fetch_x(_min(g_u + 2, g_last)))
            _lds_barrier()

        # Coalesced 16-byte BF16 epilogue reusing LDS (already barrier-synced!).
        result = total if len(ends) > 1 else part
        wave_lds_base = wave_n * (R * 32)
        for rm in fx.range_constexpr(tiles_m):
            r_in_wg = rm * 16 + sub
            if fx.const_expr(rolling):
                xs_v = fx.Float32(
                    llvm.bitcast(
                        _ty("f32"),
                        _buf_load_i32(
                            xs_rsrc, _min(row0 + r_in_wg, last_row) * 4, fx.Int32(0), 0
                        ),
                    )
                )
            else:
                xs_v = fx.Float32(
                    _load(
                        _gep(xs_base_c, _min(row0 + r_in_wg, last_row) * 4),
                        _ty("f32"),
                        4,
                    )
                )
            row_lds = wave_lds_base + r_in_wg * 32
            for v in fx.range_constexpr(8):
                val = fx.Float32(result[rm * 8 + v]) * xs_v
                bf16_v = llvm.fptrunc(_ty("bf16"), _raw(val))
                col_in_tile = fx.Uint32(2 * v) + half
                llvm.store(
                    bf16_v, _gep(lds_ptr, row_lds + col_in_tile * 2), alignment=2
                )
        _lds_barrier()

        # Each lane reads 8 contiguous BF16s (16 B) and emits coalesced store_b128.
        ep_row_in_tile = lane >> 1  # 0..15
        ep_half_col = lane & 1  # 0 or 1 (cols 0..7 or 8..15)
        col_byte_base = (tile16 * 16 + ep_half_col * 8) * 2
        row_stride_b = n_u * 2
        for rm in fx.range_constexpr(tiles_m):
            r_in_wg = rm * 16 + ep_row_in_tile
            out_row = row0 + r_in_wg
            v4_bf16 = _load(
                _gep(lds_ptr, wave_lds_base + r_in_wg * 32 + ep_half_col * 16),
                _vec(4, "i32"),
                16,
            )
            if (out_row < m_u) & tile_ok:
                _buf_store_v4(
                    v4_bf16, y_rsrc, out_row * row_stride_b + col_byte_base, fx.Int32(0)
                )

    @flyc.jit
    def _launch_w4a8_prefetch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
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
        _rdna3_w4a8_prefetch(qx, xs, sx, qw, ws, off, y, m, n).launch(
            grid=(grid_n, grid_m, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _builders[key] = (_launch_w4a8_prefetch, LDS_BYTES)
    return _launch_w4a8_prefetch, LDS_BYTES


def w4a8_prefetch(qx, xs, sx, qw, ws, off, cfg):
    (m, k), n = qx.shape, ws.shape[0]
    y = torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
    if m == 0:
        return y
    sp = _seg_parts_for_n(n)
    bm = 16 * cfg.tiles_m
    bn = 16 * cfg.waves_n
    grid_n = (n + bn - 1) // bn
    grid_m = (m + bm - 1) // bm
    rolling = cfg.rolling
    launch, static_lds = _get_lds_x_launcher(
        k, cfg.tiles_m, cfg.waves_n, sp, cfg.w_hint, rolling
    )
    extra = _strix_extra_smem(static_lds, cfg.lds_cap_kb)
    ckey = (
        "lds_x",
        rolling,
        qx.device,
        k,
        cfg.tiles_m,
        cfg.waves_n,
        sp,
        cfg.w_hint,
    )
    tensors = (
        qx.reshape(-1).view(torch.int32),
        xs.reshape(-1).view(torch.int32),
        sx.reshape(-1),
        qw.reshape(-1).view(torch.int32),
        ws.reshape(-1).view(torch.int32),
        off.reshape(-1).view(torch.int32),
        y.view(-1).view(torch.int32),
    )
    _run_compiled(
        ckey,
        launch,
        tensors,
        range(len(tensors)),
        (m, n, grid_n, grid_m, extra, _stream(qx)),
    )
    return y
