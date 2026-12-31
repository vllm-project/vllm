# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from ..types import MultiWaveConfig
from .common import (
    _CODE_BYTES,
    GROUP,
    _at,
    _base,
    _buf_load_v4,
    _buf_ptr,
    _buf_rsrc,
    _fifo_tensors,
    _fma,
    _gep32,
    _lds_barrier,
    _load_v4,
    _load_x_bf16_v4_64,
    _min_u32,
    _pack_two_v4_to_v16i16,
    _raw,
    _save_v4,
    _seg_parts_for_n,
    _segment_ends,
    _select_f16_from_word,
    _sload_f_pair,
    _store_y_bf16_v4_64,
    _strix_extra_smem,
    _sum8_bf16_v4,
    _ty,
    _uniform_i32,
    _uniform_u32,
    _unpack_2words_v16i16,
    _vec,
    _wmma_bf16_wx,
    _zeros_v8_f32,
)


@functools.cache
def _build_weight_fifo_multi_wave_k64(
    _device,
    k: int,
    tm: int,
    tn: int,
    waves_m: int,
    waves_n: int,
    seg_parts: int,
    w_hint: int,
):
    assert tm in (1, 2, 4) and tn in (1, 2)
    assert waves_m in (1, 2) and waves_n in (2, 4, 8)
    assert seg_parts in (1, 4)

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    BM = 16 * tm * waves_m
    BN = 16 * tn * waves_n
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    QWAVES = THREADS // 8
    Q_ITERS = BM // QWAVES
    assert BM % QWAVES == 0

    # Double-buffered X_q64: 2 * (BM * 128 B) = 8,192 B (BM=32) or 16,384 B (BM=64)
    # Double-buffered sx_lo + sx_hi: 4 * (BM * 4 B) = 512 B (BM=32) or 1,024 B (BM=64)
    # Cold per-wave `total` LDS when seg_parts > 1: WAVES * 32 * (tm*tn*8) * 4 B
    X_Q_BYTES = BM * 128
    SX_LO_BASE = 2 * X_Q_BYTES
    SX_HI_BASE = SX_LO_BASE + 2 * (BM * 4)
    TOTAL_LDS_BASE = SX_HI_BASE + 2 * (BM * 4)
    ACC_N = tm * tn * 8
    TOTAL_LDS_BYTES = (WAVES * 32 * ACC_N * 4) if seg_parts > 1 else 0
    K_LDS_BYTES = TOTAL_LDS_BASE + TOTAL_LDS_BYTES
    # Epilogue: each wave stages 16*tm rows x 16*tn cols BF16 (`tm * tn * 512 B`).
    EP_WAVE_BYTES = tm * tn * 512
    EP_BYTES = WAVES * EP_WAVE_BYTES
    LDS_BYTES = max(K_LDS_BYTES, EP_BYTES)
    LDS_DW = LDS_BYTES // 4

    kname = (
        f"gfx11_w4a16_weight_fifo_multi_wave_bk64_k{k}"
        f"_{BM}x{BN}_tm{tm}tn{tn}_s{seg_parts}_h{w_hint}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _rdna3_w4a16_weight_fifo_multi_wave_k64(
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
        y_ptr = _base(y)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = fx.Uint32(_raw(m))
        n_u = fx.Uint32(_raw(n))
        last_row = m_u - fx.Uint32(1)
        max_tiles16 = n_u >> fx.Uint32(4)

        tid = fx.Uint32(fx.thread_idx.x)
        lane = tid & fx.Uint32(31)
        sub = lane & fx.Uint32(15)
        half = lane >> fx.Uint32(4)
        odd = _raw(half == fx.Uint32(1))
        wave = _uniform_u32(tid >> fx.Uint32(5))
        wave_n = _uniform_u32(wave & fx.Uint32(waves_n - 1))
        wave_m = _uniform_u32(wave // fx.Uint32(waves_n))

        # 8-lane quarter-wave cooperative X loader (`q_id = 0..31`, `q_lane = 0..7`)
        q_id = tid >> fx.Uint32(3)
        q_lane = tid & fx.Uint32(7)

        row0 = fx.Uint32(fx.block_idx.y) * fx.Uint32(BM)
        w_row0 = wave_m * fx.Uint32(16 * tm)

        # Output tiles owned by this wave (`tn = 1` or `2` contiguous 16-col tiles).
        # When `tn == 2`, `tile_base` is even -> `jt=0` is sub16=0 and `jt=1` is
        # sub16=1 of the SAME contiguous 512 B `strip32`.
        tile_base = fx.Uint32(fx.block_idx.x) * fx.Uint32(waves_n * tn)
        tile_base = tile_base + wave_n * fx.Uint32(tn)
        t_ok = []
        t_idx = []
        w_soff_bases = []
        w_voffs = []
        f_dw_bases = []
        for jt in range_constexpr(tn):
            raw_t = tile_base + fx.Uint32(jt)
            t_ok.append(raw_t < (n_u >> fx.Uint32(4)))
            t_c = _min_u32(raw_t, max_tiles16 - fx.Uint32(1))
            t_idx.append(t_c)
            s32 = t_c >> fx.Uint32(1)
            s16 = t_c & fx.Uint32(1)
            w_soff_bases.append(_uniform_u32(s32 * fx.Uint32(16 * k)))
            w_voffs.append(sub * fx.Uint32(16) + s16 * fx.Uint32(256))
            f_dw_bases.append(
                _uniform_i32(
                    fx.Int32(_raw(s32 * fx.Uint32(groups * 16) + s16 * fx.Uint32(8)))
                )
            )

        k_i64 = fx.Int64(k)

        def fetch_x_q(g_u, q_idx: int):
            vecs = []
            for it in range_constexpr(Q_ITERS):
                r_loc = q_id + fx.Uint32(it * QWAVES)
                src_r = _min_u32(row0 + r_loc, last_row)
                off_b = (
                    fx.Int64(_raw(src_r)) * k_i64
                    + fx.Int64(
                        _raw(
                            g_u * fx.Uint32(GROUP)
                            + fx.Uint32(q_idx * 64)
                            + q_lane * fx.Uint32(8)
                        )
                    )
                ) * fx.Int64(2)
                vecs.append(_load_x_bf16_v4_64(x_ptr, off_b))
            return vecs

        def commit_x_q(x_buf_b, sx_slot_b, q_idx: int, vecs):
            # Quarter-tree bit-exact `_group_sums`:
            # q=0 -> store sq0 into sx_lo; q=1 -> sx_lo = sq0 + sq1;
            # q=2 -> store sq2 into sx_hi; q=3 -> sx_hi = sq2 + sq3;
            # final sx = sx_lo + sx_hi -> 100% bit-identical to 5-stage butterfly.
            for it in range_constexpr(Q_ITERS):
                xv = vecs[it]
                r_loc = q_id + fx.Uint32(it * QWAVES)
                swiz_c = q_lane ^ (r_loc & fx.Uint32(7))
                llvm.store(
                    xv,
                    _gep32(
                        lds_ptr,
                        x_buf_b + r_loc * fx.Uint32(128) + swiz_c * fx.Uint32(16),
                    ),
                    alignment=16,
                )
                s_val = _sum8_bf16_v4(xv)
                for shift in range_constexpr(3):
                    s_val = s_val + fx.gpu.shuffle_xor(s_val, 1 << shift, 32)
                if q_lane == fx.Uint32(0):
                    sx_p = _gep32(lds_ptr, sx_slot_b + r_loc * fx.Uint32(4))
                    if const_expr(q_idx in (0, 2)):
                        llvm.store(_raw(s_val), sx_p, alignment=4)
                    else:
                        prev = fx.Float32(llvm.load(_ty("f32"), sx_p, alignment=4))
                        llvm.store(_raw(prev + s_val), sx_p, alignment=4)

        def fetch_w_blk_all(g_u, blk_idx: int):
            g_off = g_u * fx.Uint32(_CODE_BYTES) + fx.Uint32(blk_idx * 512)
            return [
                _buf_load_v4(
                    qw_rsrc,
                    w_voffs[jt],
                    _uniform_u32(w_soff_bases[jt] + g_off),
                    w_hint,
                )
                for jt in range_constexpr(tn)
            ]

        sub_swiz = sub & fx.Uint32(7)

        def load_xb_q(x_buf_b, rm: int, k16_in_q: int):
            r_loc = w_row0 + fx.Uint32(rm * 16) + sub
            r_base = r_loc * fx.Uint32(128)
            c0 = 2 * k16_in_q
            c1 = c0 + 1
            sw0 = fx.Uint32(c0) ^ sub_swiz
            sw1 = fx.Uint32(c1) ^ sub_swiz
            v0 = llvm.load(
                _vec(4, "i32"),
                _gep32(lds_ptr, x_buf_b + r_base + sw0 * fx.Uint32(16)),
                alignment=16,
            )
            v1 = llvm.load(
                _vec(4, "i32"),
                _gep32(lds_ptr, x_buf_b + r_base + sw1 * fx.Uint32(16)),
                alignment=16,
            )
            return _pack_two_v4_to_v16i16(v0, v1)

        def wmma_blk_multi_wave(w_vecs, x_buf_b, blk_in_q: int, d_grid):
            # Pre-load A-LDS once per K16 step and reuse across all `tn` W tiles.
            for ks in range_constexpr(2):
                k16 = 2 * blk_in_q + ks
                xs_tile = [load_xb_q(x_buf_b, rm, k16) for rm in range_constexpr(tm)]
                for jt in range_constexpr(tn):
                    wv = w_vecs[jt]
                    w_lo = _at(wv, 2 * ks + 0)
                    w_hi = _at(wv, 2 * ks + 1)
                    wa = _unpack_2words_v16i16(w_lo, w_hi)
                    for rm in range_constexpr(tm):
                        idx = rm * tn + jt
                        d_grid[idx] = _wmma_bf16_wx(wa, xs_tile[rm], d_grid[idx])
            return d_grid

        part = fx.make_rmem_tensor(ACC_N, fx.Float32)
        part.fill(0)
        # 2-deep FIFO over `tn` weight tiles: `2 * tn * 4` = 8 or 16 VGPRs.
        w_fifo = fx.make_rmem_tensor(2 * tn * 4, fx.Int32)
        tot_wave_base = fx.Uint32(TOTAL_LDS_BASE) + wave * fx.Uint32(32 * ACC_N * 4)

        # Prologue: load q0 of g=0 into X_LDS[0] + prime depth=2 weight FIFO (`b=0, 1`).
        x0_q0 = fetch_x_q(fx.Uint32(0), 0)
        w_b0 = fetch_w_blk_all(fx.Uint32(0), 0)
        w_b1 = fetch_w_blk_all(fx.Uint32(0), 1)
        for jt in range_constexpr(tn):
            _save_v4(w_fifo, (0 * tn + jt) * 4, w_b0[jt])
            _save_v4(w_fifo, (1 * tn + jt) * 4, w_b1[jt])
        commit_x_q(fx.Uint32(0), fx.Uint32(SX_LO_BASE), 0, x0_q0)
        _lds_barrier()

        g_last = fx.Uint32(groups - 1)
        c_75 = fx.Float32(7.5)

        for step in range(fx.Int32(groups)):
            g_u = fx.Uint32(_raw(step))
            g_bit = g_u & fx.Uint32(1)
            nxt_bit = g_bit ^ fx.Uint32(1)
            g_nxt = _min_u32(g_u + fx.Uint32(1), g_last)

            sx_lo_cur = fx.Uint32(SX_LO_BASE) + g_bit * fx.Uint32(BM * 4)
            sx_hi_cur = fx.Uint32(SX_HI_BASE) + g_bit * fx.Uint32(BM * 4)
            sx_lo_nxt = fx.Uint32(SX_LO_BASE) + nxt_bit * fx.Uint32(BM * 4)

            d_grid = [_zeros_v8_f32() for _ in range_constexpr(tm * tn)]

            for q in range_constexpr(4):
                cur_x_buf = fx.Uint32((q & 1) * X_Q_BYTES)
                nxt_x_buf = fx.Uint32(((q + 1) & 1) * X_Q_BYTES)
                q_nxt = (q + 1) & 3
                g_for_q_nxt = g_nxt if const_expr(q == 3) else g_u

                # Prefetch next quarter's X tile while running block 0 of current
                # quarter.
                x_nxt_vecs = fetch_x_q(g_for_q_nxt, q_nxt)

                # Block 0 of quarter `q` (`blk = 2*q + 0`)
                blk0 = 2 * q
                w_cur0 = [
                    _load_v4(w_fifo, (0 * tn + jt) * 4) for jt in range_constexpr(tn)
                ]
                pf0_b = blk0 + 2
                w_pf0 = (
                    fetch_w_blk_all(g_u, pf0_b)
                    if const_expr(pf0_b < 8)
                    else fetch_w_blk_all(g_nxt, pf0_b - 8)
                )
                for jt in range_constexpr(tn):
                    _save_v4(w_fifo, (0 * tn + jt) * 4, w_pf0[jt])
                fx.rocdl.sched_barrier(0)

                d_grid = wmma_blk_multi_wave(w_cur0, cur_x_buf, 0, d_grid)
                fx.rocdl.sched_barrier(0)

                # Issue SMEM factors at q == 3, blk0 (independent SMEM pipe!).
                if const_expr(q == 3):
                    ws_list, of_list = [], []
                    g_dw = fx.Int32(_raw(g_u)) * fx.Int32(16)
                    for jt in range_constexpr(tn):
                        ws_t, of_t = _sload_f_pair(
                            ws_ptr, of_ptr, _uniform_i32(f_dw_bases[jt] + g_dw)
                        )
                        ws_list.append(ws_t)
                        of_list.append(of_t)

                # Block 1 of quarter `q` (`blk = 2*q + 1`)
                blk1 = 2 * q + 1
                w_cur1 = [
                    _load_v4(w_fifo, (1 * tn + jt) * 4) for jt in range_constexpr(tn)
                ]
                pf1_b = blk1 + 2
                w_pf1 = (
                    fetch_w_blk_all(g_u, pf1_b)
                    if const_expr(pf1_b < 8)
                    else fetch_w_blk_all(g_nxt, pf1_b - 8)
                )
                for jt in range_constexpr(tn):
                    _save_v4(w_fifo, (1 * tn + jt) * 4, w_pf1[jt])
                fx.rocdl.sched_barrier(0)

                # Commit next quarter's X + quarter sx BEFORE final WMMA of this quarter
                # (`x_nxt_vecs` sits behind 2 newer weight waves -> `kloop_lc0 == 0`!).
                nxt_sx_slot = (
                    sx_lo_cur
                    if const_expr(q_nxt == 1)
                    else (sx_hi_cur if const_expr(q_nxt in (2, 3)) else sx_lo_nxt)
                )
                commit_x_q(nxt_x_buf, nxt_sx_slot, q_nxt, x_nxt_vecs)

                d_grid = wmma_blk_multi_wave(w_cur1, cur_x_buf, 1, d_grid)
                fx.rocdl.sched_barrier(0)

                _lds_barrier()

            # Group dequant using bit-exact `sx[r] = sx_lo + sx_hi`
            sx_rows = []
            for rm in range_constexpr(tm):
                r_loc = w_row0 + fx.Uint32(rm * 16) + sub
                sx_r = fx.Float32(
                    llvm.load(
                        _ty("f32"),
                        _gep32(lds_ptr, sx_lo_cur + r_loc * fx.Uint32(4)),
                        alignment=4,
                    )
                ) + fx.Float32(
                    llvm.load(
                        _ty("f32"),
                        _gep32(lds_ptr, sx_hi_cur + r_loc * fx.Uint32(4)),
                        alignment=4,
                    )
                )
                sx_rows.append(sx_r)

            for jt in range_constexpr(tn):
                ws_cur, of_cur = ws_list[jt], of_list[jt]
                for v in range_constexpr(8):
                    w_sc = _select_f16_from_word(ws_cur[v], odd)
                    z_of = _select_f16_from_word(of_cur[v], odd) + c_75
                    for rm in range_constexpr(tm):
                        idx = rm * tn + jt
                        base_p = idx * 8
                        part[base_p + v] = _fma(
                            w_sc,
                            _fma(z_of, sx_rows[rm], fx.Float32(_at(d_grid[idx], v))),
                            fx.Float32(part[base_p + v]),
                        )

            if const_expr(len(ends) > 1):
                if g_u == fx.Uint32(ends[0]):
                    for v in range_constexpr(ACC_N):
                        llvm.store(
                            _raw(fx.Float32(part[v])),
                            _gep32(
                                lds_ptr,
                                tot_wave_base
                                + (fx.Uint32(v * 32) + lane) * fx.Uint32(4),
                            ),
                            alignment=4,
                        )
                        part[v] = fx.Float32(0.0)
                else:
                    is_end = g_u == fx.Uint32(ends[1])
                    for e_i in range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == fx.Uint32(ends[e_i]))
                    if is_end:
                        for v in range_constexpr(ACC_N):
                            slot_p = _gep32(
                                lds_ptr,
                                tot_wave_base
                                + (fx.Uint32(v * 32) + lane) * fx.Uint32(4),
                            )
                            prev = fx.Float32(
                                llvm.load(_ty("f32"), slot_p, alignment=4)
                            )
                            llvm.store(
                                _raw(prev + fx.Float32(part[v])), slot_p, alignment=4
                            )
                            part[v] = fx.Float32(0.0)

        if const_expr(seg_parts > 1):
            for v in range_constexpr(ACC_N):
                part[v] = fx.Float32(
                    llvm.load(
                        _ty("f32"),
                        _gep32(
                            lds_ptr,
                            tot_wave_base + (fx.Uint32(v * 32) + lane) * fx.Uint32(4),
                        ),
                        alignment=4,
                    )
                )
            _lds_barrier()

        # Union-LDS coalesced 16-byte BF16 epilogue store.
        wave_lds = wave * fx.Uint32(EP_WAVE_BYTES)
        for rm in range_constexpr(tm):
            for jt in range_constexpr(tn):
                tile_lds = wave_lds + fx.Uint32((rm * tn + jt) * 512)
                row_lds = tile_lds + sub * fx.Uint32(32)
                base_p = (rm * tn + jt) * 8
                for v in range_constexpr(8):
                    bf16_v = llvm.fptrunc(
                        _ty("bf16"), _raw(fx.Float32(part[base_p + v]))
                    )
                    col_in_tile = fx.Uint32(2 * v) + half
                    llvm.store(
                        bf16_v,
                        _gep32(lds_ptr, row_lds + col_in_tile * fx.Uint32(2)),
                        alignment=2,
                    )
        _lds_barrier()

        ep_r = lane >> fx.Uint32(1)
        ep_hc = lane & fx.Uint32(1)
        for rm in range_constexpr(tm):
            out_row = row0 + w_row0 + fx.Uint32(rm * 16) + ep_r
            for jt in range_constexpr(tn):
                tile_lds = wave_lds + fx.Uint32((rm * tn + jt) * 512)
                v4_bf16 = llvm.load(
                    _vec(4, "i32"),
                    _gep32(
                        lds_ptr, tile_lds + ep_r * fx.Uint32(32) + ep_hc * fx.Uint32(16)
                    ),
                    alignment=16,
                )
                if (out_row < m_u) & t_ok[jt]:
                    col_elem = t_idx[jt] * fx.Uint32(16) + ep_hc * fx.Uint32(8)
                    out_off_b = (
                        fx.Int64(_raw(out_row)) * fx.Int64(_raw(n_u))
                        + fx.Int64(_raw(col_elem))
                    ) * fx.Int64(2)
                    _store_y_bf16_v4_64(v4_bf16, y_ptr, out_off_b)

    @flyc.jit
    def _launch_w4a16_weight_fifo_multi_wave_k64(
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
        _rdna3_w4a16_weight_fifo_multi_wave_k64(x, qw, ws, off, y, m, n).launch(
            grid=(grid_n, grid_m, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    return functools.partial(
        _run_compiled, _launch_w4a16_weight_fifo_multi_wave_k64
    ), LDS_BYTES


def w4a16_weight_fifo_multi_wave_k64(
    x: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: MultiWaveConfig,
    is_strix: bool,
) -> torch.Tensor:
    """Share 64-column activation tiles across a 2D wave grid using swizzled LDS."""
    m, k = x.shape
    n = ws.shape[0]
    out = x.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return out
    segments = _seg_parts_for_n(n)
    run, static_lds = _build_weight_fifo_multi_wave_k64(
        x.device,
        k,
        config.tm,
        config.tn,
        config.waves_m,
        config.waves_n,
        segments,
        config.w_hint,
    )
    extra_smem = _strix_extra_smem(static_lds, config.lds_cap_kb) if is_strix else 0
    grid_n = (n + config.bn - 1) // config.bn
    grid_m = (m + config.bm - 1) // config.bm
    run(
        *_fifo_tensors(x, qw, ws, off, out),
        m,
        n,
        grid_n,
        grid_m,
        extra_smem,
        torch.cuda.current_stream(),
    )
    return out
