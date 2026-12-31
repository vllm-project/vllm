# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm

from ..buffer_ops import (
    _buf_load_i32,
    _buf_load_v4,
    _buf_ptr,
    _buf_rsrc,
    _buf_store_v4,
    _load_v4,
    _load_v4_list,
    _save_v4,
    _save_v4_list,
    _select_f16_from_word,
    _sload_f_pair,
)
from ..common import (
    GROUP,
    _accumulate_segment,
    _at,
    _at_segment_end,
    _base,
    _constant_space,
    _fma,
    _gep,
    _jit_per_device,
    _lds_barrier,
    _load,
    _min,
    _permlanex16_i32,
    _raw,
    _run,
    _seg_parts_for_n,
    _segment_ends,
    _share,
    _stream,
    _strix_extra_smem,
    _ty,
    _uniform,
    _uniform_i32,
    _vec,
)
from ..types import Iu8ActivationConfig
from .common import (
    _unpack_2words,
    _wmma_iu8_wx,
    _zeros_v8_i32,
)


@functools.cache
def _build_iu8_activation(
    k: int,
    tiles_m: int,
    waves_n: int,
    seg_parts: int,
    w_hint: int,
    stage_x: bool,
    rolling: bool,
):
    """IU8 WMMA with a shared K64 loop and a 16-column tile per wave.

    Direct loads split K at FP32 segment boundaries and prefetch one weight
    vector. Staging X in LDS frees registers for two rolling vectors or a
    full K256 group. Both paths reuse LDS for coalesced BF16 stores.
    """
    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    split = 1 if stage_x else min(seg_parts, groups)
    R = 16 * tiles_m
    THREADS = 32 * waves_n * split
    CELLS = 8 * tiles_m
    X_BYTES = R * GROUP
    X_ITERS = X_BYTES // (16 * THREADS)
    RED_BYTES = THREADS * CELLS * 4 if split > 1 else 0
    EP_BYTES = waves_n * R * 32
    # Holding both FP32 totals and two WMMA chains in registers can cause
    # LLVM to reuse a live register as the second chain's initial zero.
    SEGMENTED = stage_x and seg_parts > 1
    TOTAL_IN_LDS = SEGMENTED and tiles_m == 2
    TOTAL_BYTES = THREADS * CELLS * 4 if TOTAL_IN_LDS else 0
    LDS_BYTES = max(2 * X_BYTES + TOTAL_BYTES if stage_x else RED_BYTES, EP_BYTES)
    LDS_DW = LDS_BYTES // 4
    depth = (2 if stage_x else 1) if rolling else 4
    kname = (
        f"gfx11_w4a8_iu8_activation_k{k}_m{R}_bn{16 * waves_n}_lds{int(stage_x)}"
        f"_d{depth}_sp{split}_s{seg_parts}_h{w_hint}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _rdna3_w4a8_iu8_activation(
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
        xs_rsrc = _buf_rsrc(xs)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        y_rsrc = _buf_rsrc(y)
        if fx.const_expr(not stage_x):
            ws_ptr, of_ptr = _buf_ptr(ws), _buf_ptr(off)
        elif fx.const_expr(not rolling):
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
        wave = _uniform(tid >> 5)
        sp = _uniform(wave % split) if fx.const_expr(split > 1) else fx.Uint32(0)
        wave_n = _uniform(wave // split) if fx.const_expr(split > 1) else wave

        raw_tile16 = fx.Uint32(fx.block_idx.x) * waves_n + wave_n
        tile_ok = raw_tile16 < max_tiles16
        tile16 = _min(raw_tile16, max_tiles16 - 1)
        strip32 = tile16 >> 1
        sub16 = tile16 & 1
        row0 = fx.Uint32(fx.block_idx.y) * R

        w_soff_base = strip32 * (16 * k) + sub16 * 256
        if fx.const_expr(not stage_x):
            w_soff_base = _uniform(w_soff_base)
        w_voff = half * 512 + sub * 16
        if fx.const_expr(rolling):
            f_dw_base = _uniform_i32(strip32 * (groups * 16) + sub16 * 8)
        else:
            f_byte_base = strip32 * (groups * 64) + sub16 * 32
            ws_ptr = _gep(ws_base_c, f_byte_base)
            of_ptr = _gep(off_base_c, f_byte_base)

        if fx.const_expr(stage_x):
            # One 16-byte vector per lane and iteration. Both wave grids
            # divide the tile exactly. XOR the K index to spread LDS reads.
            x_voffs, x_lds_offs = [], []
            for it in fx.range_constexpr(X_ITERS):
                idx = tid + it * THREADS
                xr, xk = idx >> 4, idx & 15
                src_r = _min(row0 + xr, last_row)
                x_voffs.append(src_r * k + xk * 16)
                swiz_k = xk ^ (xr & 7)
                x_lds_offs.append((xr * 16 + swiz_k) * 16)

            def fetch_x(g):
                soff = g * GROUP
                return [_buf_load_v4(qx_rsrc, vo, soff, 0) for vo in x_voffs]

            def commit_x(base_b, x_vecs):
                for it in fx.range_constexpr(X_ITERS):
                    llvm.store(
                        x_vecs[it], _gep(lds_ptr, x_lds_offs[it] + base_b), alignment=16
                    )

            def read_x(buf_b, rm: int, k16: int):
                sw = (fx.Uint32(k16 & 7) ^ (sub & 7)) * 16
                x_off = (rm * 16 + sub) * GROUP + sw + buf_b
                hi = 128 if (k16 & 8) else 0
                return _load(_gep(_gep(lds_ptr, x_off), hi), _vec(4, "i32"), 16)

        else:
            # Both halves of the wave load the same rows directly.
            qx_voffs = [
                _min(row0 + rm * 16 + sub, last_row) * k
                for rm in fx.range_constexpr(tiles_m)
            ]

            def fetch_qx_k16(g, k16: int):
                soff = _uniform(g * GROUP + k16 * 16)
                return [
                    _buf_load_v4(qx_rsrc, qx_voffs[rm], soff, 0)
                    for rm in fx.range_constexpr(tiles_m)
                ]

        sx_voffs = [
            _min(row0 + rm * 16 + sub, last_row) * (groups * 4)
            for rm in fx.range_constexpr(tiles_m)
        ]

        def fetch_sx(g):
            soff = g * 4
            if fx.const_expr(not stage_x):
                soff = _uniform(soff)
            return [_buf_load_i32(sx_rsrc, vo, soff, 0) for vo in sx_voffs]

        def fetch_w(g, p: int):
            soff = w_soff_base + g * 4096
            if fx.const_expr(not stage_x):
                soff = _uniform(soff)
            return _buf_load_v4(qw_rsrc, w_voff + p * 1024, soff, w_hint)

        first, count = _share(groups, sp, split)
        g_last = first + count - 1
        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        part.fill(0)
        if fx.const_expr(SEGMENTED):
            total = fx.make_rmem_tensor(1 if TOTAL_IN_LDS else CELLS, fx.Float32)
            total.fill(0)
            tot_base = fx.Uint32(0)
            if fx.const_expr(TOTAL_IN_LDS):
                tot_base = 2 * X_BYTES + wave * (CELLS * 128) + lane * 4

        w_q = fx.make_rmem_tensor(4 * depth, fx.Int32)
        if fx.const_expr(stage_x):
            sx_q = fx.make_rmem_tensor(tiles_m, fx.Int32)
            x0 = fetch_x(first)
            if fx.const_expr(not rolling):
                x_q = fx.make_rmem_tensor(X_ITERS * 4, fx.Int32)
                ws_q = fx.make_rmem_tensor(8, fx.Int32)
                of_q = fx.make_rmem_tensor(8, fx.Int32)

                def prefetch_group(g):
                    weights = [fetch_w(g, p) for p in fx.range_constexpr(4)]
                    _save_v4_list(w_q, 0, weights)
                    off_b = g * 64
                    ws_v = _load(_gep(ws_ptr, off_b), _vec(8, "i32"), 32)
                    of_v = _load(_gep(of_ptr, off_b), _vec(8, "i32"), 32)
                    for v in fx.range_constexpr(8):
                        ws_q[v] = fx.Int32(_at(ws_v, v))
                        of_q[v] = fx.Int32(_at(of_v, v))

                prefetch_group(first)
            sx0 = fetch_sx(first)
            for rm in fx.range_constexpr(tiles_m):
                sx_q[rm] = fx.Int32(sx0[rm])
            if fx.const_expr(rolling):
                _save_v4(w_q, 0, fetch_w(first, 0))
                _save_v4(w_q, 4, fetch_w(first, 1))
            commit_x(fx.Uint32(0), x0)
            if fx.const_expr(not rolling):
                _save_v4_list(x_q, 0, fetch_x(_min(fx.Uint32(1), g_last)))
            _lds_barrier()
        else:
            _save_v4(w_q, 0, fetch_w(first, 0))

        for step in range(fx.Int32(_raw(count))):
            g_u = first + fx.Uint32(_raw(step))
            if fx.const_expr(stage_x):
                buf_bit = g_u & 1
                buf_b = buf_bit * X_BYTES
                nxt_b = (buf_bit ^ 1) * X_BYTES
            g_next = _min(g_u + 1, g_last)
            if fx.const_expr(rolling):
                # Keep the scalar descriptors local to the staged load to
                # preserve register allocation in the rolling pipeline.
                factors = (
                    (_buf_ptr(ws), _buf_ptr(off))
                    if fx.const_expr(stage_x)
                    else (ws_ptr, of_ptr)
                )
                ws_cur, of_cur = _sload_f_pair(
                    factors[0],
                    factors[1],
                    _uniform_i32(f_dw_base + fx.Int32(_raw(g_u)) * 16),
                )
            if fx.const_expr(stage_x):
                sx_cur = [
                    _raw(fx.Int32(sx_q[rm])) for rm in fx.range_constexpr(tiles_m)
                ]
                if fx.const_expr(rolling):
                    x_pending = fetch_x(g_next)
                else:
                    w_cur = _load_v4_list(w_q, 0, 4)
                    ws_cur = [fx.Int32(ws_q[v]) for v in fx.range_constexpr(8)]
                    of_cur = [fx.Int32(of_q[v]) for v in fx.range_constexpr(8)]
                    x_pending = _load_v4_list(x_q, 0, X_ITERS)
                    prefetch_group(g_next)
                sx_n = fetch_sx(g_next)
                for rm in fx.range_constexpr(tiles_m):
                    sx_q[rm] = fx.Int32(sx_n[rm])
                fx.rocdl.sched_barrier(0)
            else:
                sx_cur = []

            dots = [_zeros_v8_i32() for _ in fx.range_constexpr(tiles_m)]
            for p in fx.range_constexpr(4):
                if fx.const_expr(rolling):
                    slot = (p % depth) * 4
                    w_pair = _load_v4(w_q, slot)
                    if fx.const_expr(not stage_x):
                        # Issue X before the next weight so the WMMA chain
                        # need not wait for that weight to arrive.
                        direct = [
                            fetch_qx_k16(g_u, 4 * p + t) for t in fx.range_constexpr(4)
                        ]
                        if fx.const_expr(p == 3):
                            sx_cur = fetch_sx(g_u)
                    ahead = p + depth
                    if fx.const_expr(ahead < 4):
                        w_next = fetch_w(g_u, ahead)
                    else:
                        w_next = fetch_w(g_next, ahead - 4)
                    if fx.const_expr(stage_x):
                        _save_v4(w_q, slot, w_next)
                    fx.rocdl.sched_barrier(0)
                else:
                    w_pair = w_cur[p]

                for h in fx.range_constexpr(2):
                    m0 = _at(w_pair, 2 * h)
                    m1 = _at(w_pair, 2 * h + 1)
                    o0 = _permlanex16_i32(m0)
                    o1 = _permlanex16_i32(m1)
                    for side in fx.range_constexpr(2):
                        if fx.const_expr(side == 0):
                            w0, w1 = (
                                llvm.select(is_half0, m0, o0),
                                llvm.select(is_half0, m1, o1),
                            )
                        else:
                            w0, w1 = (
                                llvm.select(is_half0, o0, m0),
                                llvm.select(is_half0, o1, m1),
                            )
                        weight = _unpack_2words(w0, w1)
                        t = 2 * side + h
                        for rm in fx.range_constexpr(tiles_m):
                            if fx.const_expr(stage_x):
                                x = read_x(buf_b, rm, 4 * p + t)
                            else:
                                x = direct[t][rm]
                            dots[rm] = _wmma_iu8_wx(weight, x, dots[rm])
                    if fx.const_expr(stage_x and rolling):
                        fx.rocdl.sched_barrier(0)
                if fx.const_expr(not stage_x):
                    fx.rocdl.sched_barrier(0)
                    _save_v4(w_q, 0, w_next)

            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[rm]))
                for rm in fx.range_constexpr(tiles_m)
            ]
            for v in fx.range_constexpr(8):
                w_sc = _select_f16_from_word(ws_cur[v], odd)
                z_of = _select_f16_from_word(of_cur[v], odd)
                for rm in fx.range_constexpr(tiles_m):
                    dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(dots[rm], v)))
                    cell = rm * 8 + v
                    part[cell] = _fma(
                        w_sc, _fma(z_of, sx_f[rm], dot_f), fx.Float32(part[cell])
                    )

            if fx.const_expr(SEGMENTED):
                storage = lds_ptr if fx.const_expr(TOTAL_IN_LDS) else None
                if g_u == ends[0]:
                    _accumulate_segment(
                        part, total, storage, tot_base, CELLS, first=True
                    )
                elif _at_segment_end(g_u, ends[1:]):
                    _accumulate_segment(
                        part, total, storage, tot_base, CELLS, first=False
                    )

            if fx.const_expr(stage_x):
                commit_x(nxt_b, x_pending)
                if fx.const_expr(not rolling):
                    _save_v4_list(x_q, 0, fetch_x(_min(g_u + 2, g_last)))
                _lds_barrier()

        # The first K wave sums all segments in order, then reuses LDS for Y.
        if fx.const_expr(split > 1):
            stride_sp = CELLS * 32 * 4
            stride_wn = split * stride_sp
            my_base = wave_n * stride_wn + sp * stride_sp + lane * 4
            for cell in fx.range_constexpr(CELLS):
                llvm.store(
                    _raw(fx.Float32(part[cell])),
                    _gep(lds_ptr, my_base + cell * 128),
                    alignment=4,
                )
            _lds_barrier()
            if sp == 0:
                wn_base = wave_n * stride_wn + lane * 4
                for cell in fx.range_constexpr(CELLS):
                    val = fx.Float32(part[cell])
                    for p_i in fx.range_constexpr(1, split):
                        other = fx.Float32(
                            _load(
                                _gep(lds_ptr, wn_base + p_i * stride_sp + cell * 128),
                                _ty("f32"),
                                4,
                            )
                        )
                        val = val + other
                    part[cell] = val
            _lds_barrier()

        if fx.const_expr(TOTAL_IN_LDS):
            for cell in fx.range_constexpr(CELLS):
                part[cell] = fx.Float32(
                    _load(_gep(lds_ptr, tot_base + cell * 128), _ty("f32"), 4)
                )
        result = total if fx.const_expr(SEGMENTED and not TOTAL_IN_LDS) else part
        wave_lds_base = wave_n * (R * 32)
        if sp == 0:
            for rm in fx.range_constexpr(tiles_m):
                r_in_wg = rm * 16 + sub
                if fx.const_expr(rolling):
                    xs_v = fx.Float32(
                        llvm.bitcast(
                            _ty("f32"),
                            _buf_load_i32(
                                xs_rsrc,
                                _min(row0 + r_in_wg, last_row) * 4,
                                fx.Int32(0),
                                0,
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

        if sp == 0:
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
                        v4_bf16,
                        y_rsrc,
                        out_row * row_stride_b + col_byte_base,
                        fx.Int32(0),
                    )

    @_jit_per_device
    def _launch_w4a8_iu8_activation(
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
        _rdna3_w4a8_iu8_activation(qx, xs, sx, qw, ws, off, y, m, n).launch(
            grid=(grid_n, grid_m, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    return _launch_w4a8_iu8_activation, LDS_BYTES


def w4a8_iu8_activation(qx, xs, sx, qw, ws, off, cfg: Iu8ActivationConfig):
    (m, k), n = qx.shape, ws.shape[0]
    y = torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
    if m == 0:
        return y
    sp = _seg_parts_for_n(n)
    bm = 16 * cfg.tiles_m
    bn = 16 * cfg.waves_n
    grid_n = (n + bn - 1) // bn
    grid_m = (m + bm - 1) // bm
    launch, static_lds = _build_iu8_activation(
        k,
        cfg.tiles_m,
        cfg.waves_n,
        sp,
        cfg.w_hint,
        cfg.stage_x,
        cfg.weight_load == "rolling",
    )
    extra = _strix_extra_smem(static_lds, cfg.lds_cap_kb)
    tensors = (
        qx.reshape(-1).view(torch.int32),
        xs.reshape(-1).view(torch.int32),
        sx.reshape(-1),
        qw.reshape(-1).view(torch.int32),
        ws.reshape(-1).view(torch.int32),
        off.reshape(-1).view(torch.int32),
        y.view(-1).view(torch.int32),
    )
    _run(
        launch,
        tensors,
        (m, n, grid_n, grid_m, extra, _stream(qx)),
    )
    return y
