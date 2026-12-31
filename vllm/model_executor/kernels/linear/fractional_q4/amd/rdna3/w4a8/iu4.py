# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Register IU4 WMMA over signed high and unsigned low INT8 planes.

A wave either owns 32 columns and reads packed sums and scales alongside
the activation planes, or swaps WMMA operands to broadcast weight factors
and coalesce the output through LDS. Both use the same K32 prefetch queue.
"""

from __future__ import annotations

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm

from ..common import (
    GROUP,
    _at,
    _base,
    _f32,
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
from ..types import Iu4Config
from .buffer_ops import (
    _MAGIC,
    _MAGIC_BITS,
    _accumulate_segment,
    _buf_load_i32,
    _buf_load_v4,
    _buf_ptr,
    _buf_rsrc,
    _buf_store_v4,
    _load_v4_list,
    _map8_i32,
    _pair_v2,
    _run_compiled,
    _save_v4_list,
    _seg_parts_for_n,
    _segment_ends,
    _select_f16_from_word,
    _sload_f_pair,
    _uniform_i32,
    _wmma_iu4_wx,
    _zeros_v8_i32,
)
from .planes import planes


def _iu4(a, b, acc, signed):
    op = fx.rocdl.wmma_i32_16x16x16_iu4_
    return op(_vec(8, "i32"), a, b, acc, sign_a=signed, sign_b=False, clamp=False)


@functools.cache
def _build_iu4(k: int, cfg: Iu4Config, seg_parts: int, packed_n: int):
    packed = cfg.packed_metadata
    tiles_m, waves_n, lead = cfg.tiles_m, cfg.waves_n, cfg.lead
    tiles_n = 2
    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    WAVES = waves_n
    THREADS = 32 * WAVES
    BM = 16 * tiles_m
    BLOCKS = 8
    STAGES = 2 * BLOCKS
    CELLS = tiles_m * tiles_n * 8

    EP_LDS_BYTES = WAVES * 512
    TOTAL_IN_LDS = (
        (not packed or tiles_m == 4)
        and seg_parts > 1
        and (tiles_m * tiles_n >= 6)
        and (WAVES * CELLS * 32 * 4 <= 64 * 1024)
    )
    USE_TOTAL_RMEM = seg_parts > 1 and not TOTAL_IN_LDS
    TOTAL_LDS_BYTES = (WAVES * CELLS * 32 * 4) if TOTAL_IN_LDS else 0
    assert TOTAL_LDS_BYTES <= 64 * 1024
    LDS_BYTES = max(EP_LDS_BYTES, TOTAL_LDS_BYTES)
    LDS_DW = LDS_BYTES // 4

    kname = (
        f"gfx11_w4a8_iu4_k{k}_tm{tiles_m}_tn{tiles_n}_w{waves_n}"
        f"_packed{packed_n}_l{lead}_s{seg_parts}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _rdna3_w4a8_iu4(
        qp: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        bands: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
        if fx.const_expr(not packed or TOTAL_IN_LDS):
            shared = fx.SharedAllocator()
            lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
            lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        if fx.const_expr(packed):
            # A=X, B=W. Each lane owns a column, so the packed FP32
            # metadata supplies eight row sums to each half-wave.
            R = tiles_m * 16
            n = packed_n
            m = fx.Uint32(_raw(m))
            bands = fx.Uint32(_raw(bands))
            rows = (m + (R - 1)) // R
            cols = fx.ceildiv(n, 32 * waves_n).value
            block = fx.Uint32(fx.block_idx.x)
            band = block // (bands * cols)
            first = band * bands
            # The last band can be narrower.
            width = _min(bands, rows - first)
            rest = block - first * cols
            row_block = first + rest % width
            wave = _uniform(fx.Uint32(fx.thread_idx.x) // 32)
            tile = rest // width * waves_n + wave
            tile_ok = tile < n // 32
            tile = _min(tile, fx.Uint32(n // 32 - 1))
            lane = fx.Uint32(fx.thread_idx.x) % 32
            line, half = lane % 16, lane // 16

            codes = [
                _gep(_gep(_base(qw), tile * (16 * k)), line * 16 + col * 256)
                for col in fx.range_constexpr(2)
            ]
            # Clamp incomplete workgroups to the last activation tile.
            last_tile = (m + 15) // 16 - 1
            row_tiles = [
                _min(row_block * tiles_m + row, last_tile)
                for row in fx.range_constexpr(tiles_m)
            ]
            acts = [
                _gep(_gep(_base(qp), row * (16 * k)), line * 16) for row in row_tiles
            ]
            sums = [
                _gep(_gep(_base(xs), row * ((groups + 1) * 64)), half * 32)
                for row in row_tiles
            ]
            factors = [
                _gep(_gep(_base(t), tile * (groups * 64)), line * 2 + col * 32)
                for t in (ws, off)
                for col in fx.range_constexpr(2)
            ]

            def fetch_stage(group, stage):
                """Act tiles, then weight tiles, of one K32 block and plane.

                One group is 4,096 bytes per 16-row tile and per 32-column strip.
                """
                plane, index = stage // BLOCKS, stage % BLOCKS
                at = group * 4096
                return [
                    _load(
                        _gep(_gep(p, at), index * 512 + plane * 256), _vec(4, "i32"), 16
                    )
                    for p in acts
                ] + [
                    _load(_gep(_gep(p, at), index * 512), _vec(4, "i32"), 16)
                    for p in codes
                ]

        else:
            # A=W, B=X. Each lane owns a row and reads its INT32 sum directly.
            qp_rsrc = _buf_rsrc(qp)
            xs_rsrc = _buf_rsrc(xs)
            sx_rsrc = _buf_rsrc(sx)
            qw_rsrc = _buf_rsrc(qw)
            ws_ptr = _buf_ptr(ws)
            of_ptr = _buf_ptr(off)
            y_rsrc = _buf_rsrc(y)

            m_u = fx.Uint32(_raw(m))
            n_u = fx.Uint32(_raw(n))
            bands_u = fx.Uint32(_raw(bands))
            gm_u = fx.Uint32(_raw(grid_m))
            gn_u = fx.Uint32(_raw(grid_n))
            last_row = m_u - 1
            last_tile16 = ((m_u + 15) >> 4) - 1
            max_tiles16 = n_u >> 4

            pid = fx.Uint32(fx.block_idx.x)
            band_id = pid // (bands_u * gn_u)
            first_m = band_id * bands_u
            width_m = _min(bands_u, gm_u - first_m)
            rest = pid - first_m * gn_u
            blk_m = _uniform(first_m + rest % width_m)
            blk_n = _uniform(rest // width_m)

            tid = fx.Uint32(fx.thread_idx.x)
            lane = tid & 31
            sub = lane & 15
            half = lane >> 4
            odd = _raw(half == 1)
            wave = _uniform(tid >> 5)
            row0_wave = blk_m * BM
            row_tile_0 = blk_m * tiles_m
            col_tile_0 = (blk_n * waves_n + wave) * tiles_n

            qp_soffs = [
                _uniform(_min(row_tile_0 + r, last_tile16) * (16 * k))
                for r in fx.range_constexpr(tiles_m)
            ]
            w_soffs = []
            f_dws = []
            out_tiles = []
            tile_oks = []
            for j in fx.range_constexpr(tiles_n):
                raw_t = col_tile_0 + j
                tile_oks.append(raw_t < max_tiles16)
                safe_t = _min(raw_t, max_tiles16 - 1)
                out_tiles.append(safe_t)
                st32 = safe_t >> 1
                sb16 = safe_t & 1
                w_soffs.append(_uniform(st32 * (16 * k) + sb16 * 256))
                f_dws.append(_uniform_i32(st32 * (groups * 16) + sb16 * 8))

            voff16 = sub * 16
            sx_voffs = [
                _min(row0_wave + r * 16 + sub, last_row) * (groups * 4)
                for r in fx.range_constexpr(tiles_m)
            ]

            def fetch_stage(g_u, stage_idx: int):
                plane = stage_idx // BLOCKS
                b32 = stage_idx % BLOCKS
                x_stage = _uniform(g_u * 4096 + (b32 * 512 + plane * 256))
                w_stage = _uniform(g_u * 4096 + b32 * 512)
                a_vecs = [
                    _buf_load_v4(qp_rsrc, voff16, qp_soffs[r] + x_stage, 0)
                    for r in fx.range_constexpr(tiles_m)
                ]
                w_vecs = [
                    _buf_load_v4(qw_rsrc, voff16, w_soffs[j] + w_stage, 0)
                    for j in fx.range_constexpr(tiles_n)
                ]
                return a_vecs + w_vecs

            def fetch_f(g_u):
                g_dw = fx.Int32(_raw(g_u)) * 16
                ws_list, of_list = [], []
                for j in fx.range_constexpr(tiles_n):
                    ws_j, of_j = _sload_f_pair(
                        ws_ptr, of_ptr, _uniform_i32(f_dws[j] + g_dw)
                    )
                    ws_list.append(ws_j)
                    of_list.append(of_j)
                return ws_list, of_list

            def fetch_sx(g_u):
                soff = g_u * 4
                return [
                    _buf_load_i32(sx_rsrc, sx_voffs[r], soff, 0)
                    for r in fx.range_constexpr(tiles_m)
                ]

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(CELLS if USE_TOTAL_RMEM else 1, fx.Float32)
        part.fill(0)
        total.fill(0)

        N_VECS = tiles_m + tiles_n
        WORDS = N_VECS * 4
        queue = fx.make_rmem_tensor(lead * WORDS, fx.Int32)

        for slot in fx.range_constexpr(lead):
            _save_v4_list(queue, slot * WORDS, fetch_stage(fx.Uint32(0), slot))

        g_last = fx.Uint32(groups - 1)
        tot_lds_base = fx.Uint32(0)
        if fx.const_expr(TOTAL_IN_LDS):
            tot_lds_base = wave * (CELLS * 32 * 4) + lane * 4

        for step in range(groups):
            g_u = fx.Uint32(_raw(step))
            g_nxt = _min(g_u + 1, g_last)
            waiting = [
                _load_v4_list(queue, slot * WORDS, N_VECS) for slot in range(lead)
            ]
            if fx.const_expr(packed):
                fs = [_f32(_load(_gep(p, g_u * 64), _ty("f16"), 2)) for p in factors]
            else:
                ws_cur, of_cur = fetch_f(g_u)

            acc = [
                [_zeros_v8_i32() for _ in fx.range_constexpr(tiles_n)]
                for _ in fx.range_constexpr(tiles_m)
            ]
            sx_cur = None

            for stage in fx.range_constexpr(STAGES):
                if fx.const_expr(stage == BLOCKS):
                    for r in fx.range_constexpr(tiles_m):
                        for j in fx.range_constexpr(tiles_n):
                            acc[r][j] = _map8_i32(
                                acc[r][j], lambda v: (v << 4) + fx.Uint32(_MAGIC_BITS)
                            )

                if fx.const_expr(not packed and stage == STAGES - 2):
                    sx_cur = fetch_sx(g_u)

                ahead = stage + lead
                if fx.const_expr(ahead < STAGES):
                    waiting.append(fetch_stage(g_u, ahead))
                else:
                    waiting.append(fetch_stage(g_nxt, ahead - STAGES))
                if fx.const_expr(packed):
                    if fx.const_expr(stage == STAGES - 2):
                        xsums = [
                            [
                                _load(_gep(p, g_u * 64 + 16 * i), _vec(4, "f32"), 16)
                                for i in fx.range_constexpr(2)
                            ]
                            for p in sums
                        ]
                else:
                    fx.rocdl.sched_barrier(0)
                now = waiting.pop(0)
                a_now = now[:tiles_m]
                w_now = now[tiles_m:]
                signed_x = stage < BLOCKS
                for t in fx.range_constexpr(2):
                    w_ps = [_pair_v2(w_now[j], t) for j in fx.range_constexpr(tiles_n)]
                    for r in fx.range_constexpr(tiles_m):
                        xb_p = _pair_v2(a_now[r], t)
                        for j in fx.range_constexpr(tiles_n):
                            if fx.const_expr(packed):
                                acc[r][j] = _iu4(xb_p, w_ps[j], acc[r][j], signed_x)
                            else:
                                acc[r][j] = _wmma_iu4_wx(
                                    w_ps[j], xb_p, acc[r][j], signed_x
                                )
                fx.rocdl.sched_barrier(0)

            for slot in fx.range_constexpr(lead):
                _save_v4_list(queue, slot * WORDS, waiting[slot])

            if fx.const_expr(packed):
                for row in fx.range_constexpr(tiles_m):
                    for col in fx.range_constexpr(2):
                        scale, offset = fs[col], fs[2 + col]
                        for v in fx.range_constexpr(8):
                            word = llvm.bitcast(_ty("f32"), _at(acc[row][col], v))
                            dot = fx.Float32(word) - fx.Float32(_MAGIC)
                            sum_x = fx.Float32(_at(xsums[row][v // 4], v % 4))
                            cell = (row * 2 + col) * 8 + v
                            part[cell] = _fma(
                                scale, _fma(offset, sum_x, dot), part[cell]
                            )
            else:
                sx_f = [
                    fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[r]))
                    for r in fx.range_constexpr(tiles_m)
                ]
                for j in fx.range_constexpr(tiles_n):
                    for v in fx.range_constexpr(8):
                        w_sc = _select_f16_from_word(ws_cur[j][v], odd)
                        z_of = _select_f16_from_word(of_cur[j][v], odd)
                        for r in fx.range_constexpr(tiles_m):
                            cell = (r * tiles_n + j) * 8 + v
                            dot_f = fx.Float32(
                                llvm.bitcast(_ty("f32"), _at(acc[r][j], v))
                            ) - fx.Float32(_MAGIC)
                            part[cell] = _fma(
                                w_sc, _fma(z_of, sx_f[r], dot_f), fx.Float32(part[cell])
                            )

            if fx.const_expr(len(ends) > 1):
                storage = lds_ptr if fx.const_expr(TOTAL_IN_LDS) else None
                if g_u == ends[0]:
                    _accumulate_segment(
                        part, total, storage, tot_lds_base, CELLS, first=True
                    )
                else:
                    is_end = g_u == ends[1]
                    for e_i in fx.range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == ends[e_i])
                    if is_end:
                        _accumulate_segment(
                            part, total, storage, tot_lds_base, CELLS, first=False
                        )

        if fx.const_expr(TOTAL_IN_LDS):
            for cell in fx.range_constexpr(CELLS):
                part[cell] = fx.Float32(
                    _load(_gep(lds_ptr, tot_lds_base + cell * 128), _ty("f32"), 4)
                )
            _lds_barrier()
            res_arr = part
        else:
            res_arr = total if USE_TOTAL_RMEM else part

        if fx.const_expr(packed):
            y_ptr = _gep(_base(y), (tile * 32 + line) * 2)
            for row in fx.range_constexpr(tiles_m):
                scales = [
                    _load(_gep(sums[row], groups * 64 + 16 * i), _vec(4, "f32"), 16)
                    for i in fx.range_constexpr(2)
                ]
                for v in fx.range_constexpr(8):
                    inside = half + 2 * v
                    target = row_block * R + row * 16 + inside
                    if (target < m) & tile_ok:
                        row_ptr = _gep(y_ptr, target * (n * 2))
                        for col in fx.range_constexpr(2):
                            value = fx.Float32(res_arr[(row * 2 + col) * 8 + v])
                            value = value * fx.Float32(_at(scales[v // 4], v % 4))
                            llvm.store(
                                llvm.fptrunc(_ty("bf16"), _raw(value)),
                                _gep(row_ptr, col * 32),
                                alignment=2,
                            )
        else:
            # Coalesced `buffer_store_b128` epilogue via tiny union LDS (512 B/wave).
            wave_ep_base = wave * 512
            ep_row = lane >> 1
            ep_hc = lane & 1
            row_stride_b = n_u * 2
            for r in fx.range_constexpr(tiles_m):
                r_base = row0_wave + r * 16
                xs_v = fx.Float32(
                    llvm.bitcast(
                        _ty("f32"),
                        _buf_load_i32(
                            xs_rsrc, _min(r_base + sub, last_row) * 4, fx.Int32(0), 0
                        ),
                    )
                )
                for j in fx.range_constexpr(tiles_n):
                    row_lds = wave_ep_base + sub * 32
                    for v in fx.range_constexpr(8):
                        cell = (r * tiles_n + j) * 8 + v
                        val = fx.Float32(res_arr[cell]) * xs_v
                        bf16_v = llvm.fptrunc(_ty("bf16"), _raw(val))
                        col_in_tile = fx.Uint32(2 * v) + half
                        llvm.store(
                            bf16_v,
                            _gep(lds_ptr, row_lds + col_in_tile * 2),
                            alignment=2,
                        )
                    _lds_barrier()
                    v4_bf16 = _load(
                        _gep(lds_ptr, wave_ep_base + ep_row * 32 + ep_hc * 16),
                        _vec(4, "i32"),
                        16,
                    )
                    out_row = r_base + ep_row
                    if (out_row < m_u) & tile_oks[j]:
                        col_b = (out_tiles[j] * 16 + ep_hc * 8) * 2
                        _buf_store_v4(
                            v4_bf16, y_rsrc, out_row * row_stride_b + col_b, fx.Int32(0)
                        )
                    if fx.const_expr(j + 1 < tiles_n or r + 1 < tiles_m):  # noqa: SIM102
                        _lds_barrier()

    @flyc.jit
    def _launch_w4a8_iu4(
        qp: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        bands: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _rdna3_w4a8_iu4(qp, xs, sx, qw, ws, off, y, m, n, bands, grid_m, grid_n).launch(
            grid=(grid_m * grid_n, 1, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    return _launch_w4a8_iu4


def w4a8_iu4(qx, xs, sx, qw, ws, off, cfg):
    (m, k), n = qx.shape, ws.shape[0]
    y = torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
    if m == 0:
        return y
    sp = _seg_parts_for_n(n)
    bm, bn = 16 * cfg.tiles_m, 32 * cfg.waves_n
    grid_m = (m + bm - 1) // bm
    grid_n = (n + bn - 1) // bn
    bands = max(1, 256 // bm)
    qp, sf = planes(qx, xs, sx, metadata=cfg.packed_metadata)
    # Only the packed path specializes the column stride at compile time.
    launch = _build_iu4(k, cfg, sp, n if cfg.packed_metadata else 0)
    tensors = (
        qp.view(-1).view(torch.int32),
        (xs if sf is None else sf).reshape(-1).view(torch.int32),
        sx.reshape(-1),
        qw.reshape(-1).view(torch.int32),
        ws.reshape(-1).view(torch.int32),
        off.reshape(-1).view(torch.int32),
        y.view(-1).view(torch.int32),
    )
    _run_compiled(
        (launch, qx.device),
        launch,
        tensors,
        range(len(tensors)),
        (m, n, bands, grid_m, grid_n, cfg.extra_smem, _stream(qx)),
    )
    return y
