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
    _stream,
    _ty,
    _uniform,
    _vec,
)
from .buffer_ops import (
    _buf_load_i32,
    _buf_load_v2,
    _buf_load_v4,
    _buf_ptr,
    _buf_rsrc,
    _buf_store_v4,
    _builders,
    _run_compiled,
    _seg_parts_for_n,
    _segment_ends,
    _select_f16_from_word,
    _sload_f_pair,
    _uniform_i32,
    _unpack_2words,
    _wmma_iu8_wx,
    _zeros_v8_i32,
)


def _get_w4a8_unpacked_lds_launcher(
    k: int,
    bm: int,
    bn: int,
    waves_m: int,
    waves_n: int,
    k_stage: int,
    group_n: int,
    seg_parts: int,
    w_hint: int,
):
    """Unpacked-in-LDS `iu8` W4A8 (`<= 96-118` VGPRs, `0` inner unpack, `0`
    permlanex16)."""
    key = (
        "gfx11_w4a8_unpacked_lds",
        k,
        bm,
        bn,
        waves_m,
        waves_n,
        k_stage,
        group_n,
        seg_parts,
        w_hint,
    )
    if key in _builders:
        return _builders[key]

    assert k_stage in (64, 128)
    assert bm % (16 * waves_m) == 0
    assert bn % (16 * waves_n) == 0

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    TM = bm // (16 * waves_m)
    BN_TILES = bn // 16
    TN = BN_TILES // waves_n

    STAGES_PER_G = GROUP // k_stage
    K_BLK32 = k_stage // 32
    B_UNITS = K_BLK32 * BN_TILES
    assert B_UNITS % WAVES == 0
    B_PER_WAVE = B_UNITS // WAVES
    B_HALF = B_PER_WAVE // 2

    PANEL_BYTES = 512
    STAGE_BYTES = K_BLK32 * BN_TILES * PANEL_BYTES
    HOLD_DW = B_PER_WAVE * 2
    CELLS = TM * TN * 8

    # Keep `total` in LDS for `seg_parts > 1` and `TM * TN >= 4` so VGPRs stay <= 118.
    TOTAL_IN_LDS = (
        seg_parts > 1
        and (TM * TN >= 4)
        and (2 * STAGE_BYTES + WAVES * CELLS * 32 * 4 <= 64 * 1024)
    )
    USE_TOTAL_RMEM = seg_parts > 1 and not TOTAL_IN_LDS
    TOTAL_LDS_OFF = 2 * STAGE_BYTES
    TOTAL_LDS_BYTES = (WAVES * CELLS * 32 * 4) if TOTAL_IN_LDS else 0
    LDS_BYTES = max(2 * STAGE_BYTES + TOTAL_LDS_BYTES, WAVES * 512)
    LDS_DW = LDS_BYTES // 4

    kname = (
        f"gfx11_w4a8_unpacked_lds_k{k}_{bm}x{bn}_w{waves_m}x{waves_n}"
        f"_ks{k_stage}_gn{group_n}_s{seg_parts}_h{w_hint}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _rdna3_w4a8_unpacked_lds(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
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
        gm_u = fx.Uint32(_raw(grid_m))
        gn_u = fx.Uint32(_raw(grid_n))
        last_row = m_u - 1
        max_tiles16 = n_u >> 4

        pid = fx.Uint32(fx.block_idx.x)
        if fx.const_expr(group_n > 1):
            strip_size = gm_u * group_n
            strip = pid // strip_size
            first_n = strip * group_n
            gsz_n = _min(fx.Uint32(group_n), gn_u - first_n)
            in_strip = pid - first_n * gm_u
            blk_m = _uniform(in_strip // gsz_n)
            blk_n = _uniform(first_n + in_strip % gsz_n)
        else:
            blk_m = _uniform(pid % gm_u)
            blk_n = _uniform(pid // gm_u)

        tid = fx.Uint32(fx.thread_idx.x)
        wave = _uniform(tid >> 5)
        lane = tid & 31
        sub = lane & 15
        half = lane >> 4
        odd = _raw(half == 1)
        wm = _uniform(wave // waves_n) if fx.const_expr(waves_m > 1) else fx.Uint32(0)
        wn = _uniform(wave % waves_n)

        row0 = blk_m * bm
        tile0 = blk_n * BN_TILES
        band0 = wm * TM
        wtile0 = wn * TN

        x_voffs = [
            _min(row0 + (band0 + b) * 16 + sub, last_row) * k
            for b in fx.range_constexpr(TM)
        ]
        sx_voffs = [
            _min(row0 + (band0 + b) * 16 + sub, last_row) * (groups * 4)
            for b in fx.range_constexpr(TM)
        ]

        w_voff = sub * 16 + half * 8
        w_unit_soffs = []
        w_lds_panel_offs = []
        for c in fx.range_constexpr(B_PER_WAVE):
            u = (
                _uniform(wave * B_PER_WAVE + c)
                if fx.const_expr(B_PER_WAVE > 1)
                else wave
            )
            u_k32 = _uniform(u // BN_TILES)
            u_t = _uniform(u % BN_TILES)
            tl = _min(tile0 + u_t, max_tiles16 - 1)
            w_unit_soffs.append(
                _uniform((tl >> 1) * (16 * k) + u_k32 * 512 + (tl & 1) * 256)
            )
            w_lds_panel_offs.append(_uniform((u_k32 * BN_TILES + u_t) * PANEL_BYTES))

        w_rd_voff = wtile0 * PANEL_BYTES + sub * 16
        hold = fx.make_rmem_tensor(HOLD_DW, fx.Int32)

        def wfetch_range(g_u, s_idx_u, c_lo: int, c_hi: int):
            stage_soff = _uniform(g_u * 4096 + s_idx_u * (K_BLK32 * 512))
            for c in fx.range_constexpr(c_lo, c_hi):
                v2 = _buf_load_v2(
                    qw_rsrc, w_voff, _uniform(w_unit_soffs[c] + stage_soff), w_hint
                )
                hold[c * 2 + 0] = fx.Int32(_at(v2, 0))
                hold[c * 2 + 1] = fx.Int32(_at(v2, 1))

        def wfetch_all(g_u, s_idx_u):
            wfetch_range(g_u, s_idx_u, 0, B_PER_WAVE)

        def wstore(buf_b):
            l16 = lane * 16
            for c in fx.range_constexpr(B_PER_WAVE):
                w0 = _raw(fx.Int32(hold[c * 2 + 0]))
                w1 = _raw(fx.Int32(hold[c * 2 + 1]))
                unpacked = _unpack_2words(w0, w1)
                llvm.store(
                    unpacked,
                    _gep(lds_ptr, buf_b + w_lds_panel_offs[c] + l16),
                    alignment=16,
                )

        def load_x_band(g_u, k16_byte_off: int, b: int):
            return _buf_load_v4(
                qx_rsrc, x_voffs[b], _uniform(g_u * GROUP + k16_byte_off), 0
            )

        def load_sx_band(g_u, b: int):
            return _buf_load_i32(sx_rsrc, sx_voffs[b], _uniform(g_u * 4), 0)

        def pf_target(g_u, g_nxt, s_idx: int):
            if fx.const_expr(s_idx + 2 < STAGES_PER_G):
                return g_u, fx.Uint32(s_idx + 2)
            return g_nxt, fx.Uint32((s_idx + 2) - STAGES_PER_G)

        def dequant_group(g_u, acc, sx_raw, part):
            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_raw[b]))
                for b in fx.range_constexpr(TM)
            ]
            g_f_dw = _uniform_i32(fx.Int32(_raw(g_u)) * 16)
            for j in fx.range_constexpr(TN):
                tl = _min(tile0 + wtile0 + j, max_tiles16 - 1)
                f_dw = _uniform_i32(
                    fx.Int32(_raw(tl >> 1)) * (groups * 16)
                    + g_f_dw
                    + fx.Int32(_raw(tl & 1)) * 8
                )
                ws_s, of_s = _sload_f_pair(ws_ptr, of_ptr, f_dw)
                for v in fx.range_constexpr(8):
                    w_sc = _select_f16_from_word(ws_s[v], odd)
                    z_of = _select_f16_from_word(of_s[v], odd)
                    for b in fx.range_constexpr(TM):
                        c_idx = b * TN + j
                        dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(acc[c_idx], v)))
                        part[c_idx * 8 + v] = _fma(
                            w_sc,
                            _fma(z_of, sx_f[b], dot_f),
                            fx.Float32(part[c_idx * 8 + v]),
                        )
                fx.rocdl.sched_barrier(0)

        def run_stage(g_u, g_nxt, s_idx: int, cur_b, nxt_b, acc, is_last: bool):
            k_base_b = s_idx * k_stage
            rx = [load_x_band(g_u, k_base_b, b) for b in fx.range_constexpr(TM)]
            fx.rocdl.sched_barrier(0)
            wstore(nxt_b)
            fx.rocdl.sched_barrier(0)
            sx_raw = [None] * TM
            g_pf, s_pf = pf_target(g_u, g_nxt, s_idx)

            N_K16 = K_BLK32 * 2
            if fx.const_expr(TM == 2 and TN == 1):
                for k16_i in fx.range_constexpr(N_K16):
                    k32 = k16_i // 2
                    k16 = k16_i % 2
                    p_off = cur_b + k32 * BN_TILES * PANEL_BYTES + k16 * 256
                    bw = _load(_gep(lds_ptr, p_off + w_rd_voff), _vec(4, "i32"), 16)
                    fx.rocdl.sched_barrier(0)

                    acc[0] = _wmma_iu8_wx(bw, rx[0], acc[0])
                    if fx.const_expr(k16_i + 1 < N_K16):
                        rx[0] = load_x_band(g_u, k_base_b + (k16_i + 1) * 16, 0)
                    else:
                        if fx.const_expr(is_last):
                            sx_raw[0] = load_sx_band(g_u, 0)
                        if fx.const_expr(B_PER_WAVE == 1):
                            if fx.const_expr(not is_last):
                                wfetch_all(g_pf, s_pf)
                        else:
                            wfetch_range(g_pf, s_pf, 0, B_HALF)
                    fx.rocdl.sched_barrier(0)

                    acc[1] = _wmma_iu8_wx(bw, rx[1], acc[1])
                    if fx.const_expr(k16_i + 1 < N_K16):
                        rx[1] = load_x_band(g_u, k_base_b + (k16_i + 1) * 16, 1)
                    else:
                        if fx.const_expr(is_last):
                            sx_raw[1] = load_sx_band(g_u, 1)
                        if fx.const_expr(B_PER_WAVE == 1):
                            if fx.const_expr(is_last):
                                wfetch_all(g_pf, s_pf)
                        else:
                            wfetch_range(g_pf, s_pf, B_HALF, B_PER_WAVE)
                    fx.rocdl.sched_barrier(0)
            else:
                for k16_i in fx.range_constexpr(N_K16):
                    k32 = k16_i // 2
                    k16 = k16_i % 2
                    p_off = cur_b + k32 * BN_TILES * PANEL_BYTES + k16 * 256
                    rx_nxt = None
                    for j in fx.range_constexpr(TN):
                        bw = _load(
                            _gep(lds_ptr, p_off + w_rd_voff + j * PANEL_BYTES),
                            _vec(4, "i32"),
                            16,
                        )
                        if fx.const_expr(j == 0):
                            if fx.const_expr(k16_i + 1 < N_K16):
                                rx_nxt = [
                                    load_x_band(g_u, k_base_b + (k16_i + 1) * 16, b)
                                    for b in fx.range_constexpr(TM)
                                ]
                            else:
                                if fx.const_expr(is_last):
                                    sx_raw = [
                                        load_sx_band(g_u, b)
                                        for b in fx.range_constexpr(TM)
                                    ]
                                wfetch_all(g_pf, s_pf)
                        fx.rocdl.sched_barrier(0)
                        for b in fx.range_constexpr(TM):
                            c_idx = b * TN + j
                            acc[c_idx] = _wmma_iu8_wx(bw, rx[b], acc[c_idx])
                        fx.rocdl.sched_barrier(0)
                    if fx.const_expr(k16_i + 1 < N_K16):
                        rx = rx_nxt
            return acc, sx_raw

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(CELLS if USE_TOTAL_RMEM else 1, fx.Float32)
        part.fill(0)
        total.fill(0)
        tot_lds_base = fx.Uint32(0)
        if fx.const_expr(TOTAL_IN_LDS):
            tot_lds_base = fx.Uint32(TOTAL_LDS_OFF) + wave * (CELLS * 128) + lane * 4

        wfetch_all(fx.Uint32(0), fx.Uint32(0))
        wstore(fx.Uint32(0))
        _lds_barrier()
        wfetch_all(fx.Uint32(0), fx.Uint32(1))

        g_last = fx.Uint32(groups - 1)
        for step in range(groups):
            g_u = fx.Uint32(_raw(step))
            g_nxt = _min(g_u + 1, g_last)
            acc = [_zeros_v8_i32() for _ in fx.range_constexpr(TM * TN)]

            for s_idx in fx.range_constexpr(STAGES_PER_G):
                cur_b = fx.Uint32(0 if (s_idx % 2 == 0) else STAGE_BYTES)
                nxt_b = fx.Uint32(STAGE_BYTES if (s_idx % 2 == 0) else 0)
                is_last = s_idx == STAGES_PER_G - 1
                acc, sx_raw = run_stage(g_u, g_nxt, s_idx, cur_b, nxt_b, acc, is_last)
                if fx.const_expr(is_last):
                    dequant_group(g_u, acc, sx_raw, part)
                _lds_barrier()
            if fx.const_expr(len(ends) > 1):
                if fx.const_expr(TOTAL_IN_LDS):
                    if g_u == ends[0]:
                        for cell in fx.range_constexpr(CELLS):
                            llvm.store(
                                _raw(fx.Float32(part[cell])),
                                _gep(lds_ptr, tot_lds_base + cell * 128),
                                alignment=4,
                            )
                            part[cell] = fx.Float32(0)
                    else:
                        is_end = g_u == ends[1]
                        for e_i in fx.range_constexpr(2, len(ends)):
                            is_end = is_end | (g_u == ends[e_i])
                        if is_end:
                            for cell in fx.range_constexpr(CELLS):
                                prev = fx.Float32(
                                    _load(
                                        _gep(lds_ptr, tot_lds_base + cell * 128),
                                        _ty("f32"),
                                        4,
                                    )
                                )
                                llvm.store(
                                    _raw(prev + fx.Float32(part[cell])),
                                    _gep(lds_ptr, tot_lds_base + cell * 128),
                                    alignment=4,
                                )
                                part[cell] = fx.Float32(0)
                else:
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

        if fx.const_expr(TOTAL_IN_LDS):
            for cell in fx.range_constexpr(CELLS):
                part[cell] = fx.Float32(
                    _load(_gep(lds_ptr, tot_lds_base + cell * 128), _ty("f32"), 4)
                )
            _lds_barrier()
            res_arr = part
        else:
            res_arr = total if USE_TOTAL_RMEM else part

        wave_ep_base = wave * 512
        ep_row = lane >> 1
        ep_hc = lane & 1
        row_stride_b = n_u * 2
        for b in fx.range_constexpr(TM):
            r_base = row0 + (band0 + b) * 16
            xs_v = fx.Float32(
                llvm.bitcast(
                    _ty("f32"),
                    _buf_load_i32(
                        xs_rsrc, _min(r_base + sub, last_row) * 4, fx.Int32(0), 0
                    ),
                )
            )
            for j in fx.range_constexpr(TN):
                raw_t = tile0 + wtile0 + j
                t_ok = raw_t < max_tiles16
                row_lds = wave_ep_base + sub * 32
                for v in fx.range_constexpr(8):
                    cell = (b * TN + j) * 8 + v
                    val = fx.Float32(res_arr[cell]) * xs_v
                    bf16_v = llvm.fptrunc(_ty("bf16"), _raw(val))
                    col_in_tile = fx.Uint32(2 * v) + half
                    llvm.store(
                        bf16_v, _gep(lds_ptr, row_lds + col_in_tile * 2), alignment=2
                    )
                _lds_barrier()
                v4_bf16 = _load(
                    _gep(lds_ptr, wave_ep_base + ep_row * 32 + ep_hc * 16),
                    _vec(4, "i32"),
                    16,
                )
                out_row = r_base + ep_row
                if (out_row < m_u) & t_ok:
                    col_b = (raw_t * 16 + ep_hc * 8) * 2
                    _buf_store_v4(
                        v4_bf16, y_rsrc, out_row * row_stride_b + col_b, fx.Int32(0)
                    )
                if fx.const_expr(j + 1 < TN or b + 1 < TM):  # noqa: SIM102
                    _lds_barrier()

    @flyc.jit
    def _launch_w4a8_unpacked_lds(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        stream: fx.Stream,
    ):
        _rdna3_w4a8_unpacked_lds(
            qx, xs, sx, qw, ws, off, y, m, n, grid_m, grid_n
        ).launch(grid=(grid_m * grid_n, 1, 1), block=(THREADS, 1, 1), stream=stream)

    _builders[key] = _launch_w4a8_unpacked_lds
    return _launch_w4a8_unpacked_lds


def w4a8_unpacked_lds(qx, xs, sx, qw, ws, off, cfg):
    (m, k), n = qx.shape, ws.shape[0]
    y = torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
    if m == 0:
        return y
    sp = _seg_parts_for_n(n)
    grid_m = (m + cfg.bm - 1) // cfg.bm
    grid_n = (n + cfg.bn - 1) // cfg.bn
    launch = _get_w4a8_unpacked_lds_launcher(
        k,
        cfg.bm,
        cfg.bn,
        cfg.waves_m,
        cfg.waves_n,
        cfg.k_stage,
        cfg.group_n,
        sp,
        cfg.w_hint,
    )
    ckey = (
        "gfx11_w4a8_unpacked_lds",
        qx.device,
        k,
        cfg.bm,
        cfg.bn,
        cfg.waves_m,
        cfg.waves_n,
        cfg.k_stage,
        cfg.group_n,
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
        (m, n, grid_m, grid_n, _stream(qx)),
    )
    return y
