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
    _fma,
    _gep,
    _lds_barrier,
    _load,
    _min,
    _raw,
    _share,
    _stream,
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
    _permlanex16_i32,
    _run_compiled,
    _save_v4,
    _seg_parts_for_n,
    _segment_ends,
    _select_f16_from_word,
    _sload_f_pair,
    _uniform_i32,
    _unpack_2words,
    _wmma_iu8_wx,
    _zeros_v8_i32,
)


def _get_w4a8_reg_split_launcher(
    k: int,
    tiles_m: int,
    waves_n: int,
    split: int,
    seg_parts: int,
    w_hint: int,
):
    """Split K across waves and keep partial sums in registers.

    Load activations directly for each 64-column step while prefetching the
    next weight block. This keeps the inner loop free of barriers.
    """
    key = (
        "gfx11_w4a8_register_split",
        k,
        tiles_m,
        waves_n,
        split,
        seg_parts,
        w_hint,
    )
    if key in _builders:
        return _builders[key]

    assert tiles_m in (1, 2)
    assert split in (1, 4)
    assert not (split > 1 and seg_parts == 1)
    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    R = 16 * tiles_m
    THREADS = 32 * waves_n * split
    CELLS = tiles_m * 8
    RED_BYTES = (waves_n * split * CELLS * 32 * 4) if split > 1 else 0
    EP_BYTES = waves_n * R * 32
    LDS_BYTES = max(RED_BYTES, EP_BYTES)
    LDS_DW = LDS_BYTES // 4

    kname = (
        f"gfx11_w4a8_register_split_k{k}_m{R}_bn{16 * waves_n}_wn{waves_n}"
        f"_sp{split}_s{seg_parts}_h{w_hint}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _rdna3_w4a8_register_split(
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
        wave = _uniform(tid >> 5)
        sp = _uniform(wave % split) if fx.const_expr(split > 1) else fx.Uint32(0)
        wave_n = _uniform(wave // split) if fx.const_expr(split > 1) else wave

        raw_tile16 = fx.Uint32(fx.block_idx.x) * waves_n + wave_n
        tile_ok = raw_tile16 < max_tiles16
        tile16 = _min(raw_tile16, max_tiles16 - 1)
        strip32 = tile16 >> 1
        sub16 = tile16 & 1
        row0 = fx.Uint32(fx.block_idx.y) * R

        w_soff_base = _uniform(strip32 * (16 * k) + sub16 * 256)
        w_voff = half * 512 + sub * 16
        f_dw_base = _uniform_i32(strip32 * (groups * 16) + sub16 * 8)

        # Direct L0-broadcast `qx` offsets: lanes 0..15 and 16..31 load identical rows
        # -> ZERO `qx` `permlanex16`, ZERO `qx` `cndmask`, ZERO 32-VGPR `qx_cur` bloat.
        qx_voffs = [
            _min(row0 + rm * 16 + sub, last_row) * k
            for rm in fx.range_constexpr(tiles_m)
        ]
        sx_voffs = [
            _min(row0 + rm * 16 + sub, last_row) * (groups * 4)
            for rm in fx.range_constexpr(tiles_m)
        ]

        def fetch_w_p(g_u, p_const: int):
            soff = _uniform(w_soff_base + g_u * 4096)
            return _buf_load_v4(qw_rsrc, w_voff + p_const * 1024, soff, w_hint)

        def fetch_qx_k16(g_u, k16_const: int):
            soff = _uniform(g_u * GROUP + k16_const * 16)
            return [
                _buf_load_v4(qx_rsrc, qx_voffs[rm], soff, 0)
                for rm in fx.range_constexpr(tiles_m)
            ]

        first, count = _share(groups, sp, split)
        g_end = first + count - 1

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(
            CELLS if (split == 1 and seg_parts > 1) else 1, fx.Float32
        )
        part.fill(0)
        total.fill(0)

        w_q = fx.make_rmem_tensor(4, fx.Int32)
        _save_v4(w_q, 0, fetch_w_p(first, 0))

        for step in range(fx.Int32(_raw(count))):
            g_u = first + fx.Uint32(_raw(step))
            g_nxt = _min(g_u + 1, g_end)
            ws_cur, of_cur = _sload_f_pair(
                ws_ptr, of_ptr, _uniform_i32(f_dw_base + fx.Int32(_raw(g_u)) * 16)
            )
            dots = [_zeros_v8_i32() for _ in fx.range_constexpr(tiles_m)]
            sx_cur = None

            for p in fx.range_constexpr(4):
                w_pair = _load_v4(w_q, 0)
                # Issue `qx` (and on p==3, `sx`) BEFORE `fetch_w_p(next)` so
                # `w_next` sits at the tail of VMEM FIFO -> `vmcnt >= 1`, 0 `vmcnt(0)`.
                qx_e0 = fetch_qx_k16(g_u, 4 * p + 0)
                qx_e1 = fetch_qx_k16(g_u, 4 * p + 1)
                qx_o0 = fetch_qx_k16(g_u, 4 * p + 2)
                qx_o1 = fetch_qx_k16(g_u, 4 * p + 3)
                if fx.const_expr(p == 3):
                    sx_cur = [
                        _buf_load_i32(sx_rsrc, sx_voffs[rm], _uniform(g_u * 4), 0)
                        for rm in fx.range_constexpr(tiles_m)
                    ]
                    w_n = fetch_w_p(g_nxt, 0)
                else:
                    w_n = fetch_w_p(g_u, p + 1)
                fx.rocdl.sched_barrier(0)

                for h in fx.range_constexpr(2):
                    m0 = _at(w_pair, 2 * h)
                    m1 = _at(w_pair, 2 * h + 1)
                    o0 = _permlanex16_i32(m0)
                    o1 = _permlanex16_i32(m1)
                    w_even = _unpack_2words(
                        llvm.select(is_half0, m0, o0), llvm.select(is_half0, m1, o1)
                    )
                    xe = qx_e0 if fx.const_expr(h == 0) else qx_e1
                    for rm in fx.range_constexpr(tiles_m):
                        dots[rm] = _wmma_iu8_wx(w_even, xe[rm], dots[rm])
                    w_odd = _unpack_2words(
                        llvm.select(is_half0, o0, m0), llvm.select(is_half0, o1, m1)
                    )
                    xo = qx_o0 if fx.const_expr(h == 0) else qx_o1
                    for rm in fx.range_constexpr(tiles_m):
                        dots[rm] = _wmma_iu8_wx(w_odd, xo[rm], dots[rm])
                fx.rocdl.sched_barrier(0)
                _save_v4(w_q, 0, w_n)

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

            if fx.const_expr(split == 1 and len(ends) > 1):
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

        if fx.const_expr(split == 4):
            stride_sp = CELLS * 32 * 4
            stride_wn = 4 * stride_sp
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
                    for p_i in fx.range_constexpr(1, 4):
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
        # Coalesced 16-byte BF16 epilogue via union LDS (reusing reduction LDS!)
        res_arr = total if (split == 1 and len(ends) > 1) else part
        wave_ep_base = wave_n * (R * 32)
        if sp == 0:
            for rm in fx.range_constexpr(tiles_m):
                r_in_wg = rm * 16 + sub
                xs_v = fx.Float32(
                    llvm.bitcast(
                        _ty("f32"),
                        _buf_load_i32(
                            xs_rsrc, _min(row0 + r_in_wg, last_row) * 4, fx.Int32(0), 0
                        ),
                    )
                )
                row_lds = wave_ep_base + r_in_wg * 32
                for v in fx.range_constexpr(8):
                    val = fx.Float32(res_arr[rm * 8 + v]) * xs_v
                    bf16_v = llvm.fptrunc(_ty("bf16"), _raw(val))
                    col_in_tile = fx.Uint32(2 * v) + half
                    llvm.store(
                        bf16_v, _gep(lds_ptr, row_lds + col_in_tile * 2), alignment=2
                    )
        _lds_barrier()
        if sp == 0:
            ep_row = lane >> 1
            ep_hc = lane & 1
            col_byte_base = (tile16 * 16 + ep_hc * 8) * 2
            row_stride_b = n_u * 2
            for rm in fx.range_constexpr(tiles_m):
                r_in_wg = rm * 16 + ep_row
                out_row = row0 + r_in_wg
                v4_bf16 = _load(
                    _gep(lds_ptr, wave_ep_base + r_in_wg * 32 + ep_hc * 16),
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

    @flyc.jit
    def _launch_w4a8_register_split(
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
        stream: fx.Stream,
    ):
        _rdna3_w4a8_register_split(qx, xs, sx, qw, ws, off, y, m, n).launch(
            grid=(grid_n, grid_m, 1), block=(THREADS, 1, 1), stream=stream
        )

    _builders[key] = _launch_w4a8_register_split
    return _launch_w4a8_register_split


def w4a8_register_split(qx, xs, sx, qw, ws, off, cfg):
    (m, k), n = qx.shape, ws.shape[0]
    y = torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
    if m == 0:
        return y
    sp = _seg_parts_for_n(n)
    split = 1 if sp == 1 else cfg.split
    bm = 16 * cfg.tiles_m
    bn = 16 * cfg.waves_n
    grid_n = (n + bn - 1) // bn
    grid_m = (m + bm - 1) // bm
    launch = _get_w4a8_reg_split_launcher(
        k, cfg.tiles_m, cfg.waves_n, split, sp, cfg.w_hint
    )
    ckey = (
        "gfx11_w4a8_register_split",
        qx.device,
        k,
        cfg.tiles_m,
        cfg.waves_n,
        split,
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
        (m, n, grid_n, grid_m, _stream(qx)),
    )
    return y
