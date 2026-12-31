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

from ..types import TiledM32Config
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
def _build_weight_fifo_m32_k128(
    _device,
    k: int,
    waves_n: int,
    seg_parts: int,
    w_hint: int,
):
    assert waves_n in (4, 6, 7, 8)
    assert seg_parts in (1, 4)

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    R = 32
    THREADS = 32 * waves_n
    HALF_WAVES = 2 * waves_n
    ROW_ITERS = (R + HALF_WAVES - 1) // HALF_WAVES  # <= 4 for waves_n >= 4.

    # Double-buffered X_half: 2 * (32 * 256 B) = 16,384 B
    # Double-buffered sx_lo + sx_hi: 4 * (32 * 4 B) = 512 B
    # Cold per-wave `total` LDS when seg_parts > 1: waves_n * 32 * 16 * 4 B
    # (keeps VGPRs <= 96 = 16 w/SIMD across ALL 3 arches!).
    X_HALF_BYTES = R * 256  # 8,192 B
    SX_LO_BASE = 2 * X_HALF_BYTES  # 16,384 B
    SX_HI_BASE = SX_LO_BASE + 2 * (R * 4)  # 16,640 B
    TOTAL_LDS_BASE = SX_HI_BASE + 2 * (R * 4)  # 16,896 B
    TOTAL_LDS_BYTES = (waves_n * 32 * 16 * 4) if seg_parts > 1 else 0
    K_LDS_BYTES = TOTAL_LDS_BASE + TOTAL_LDS_BYTES
    EP_BYTES = waves_n * R * 32
    LDS_BYTES = max(K_LDS_BYTES, EP_BYTES)
    LDS_DW = LDS_BYTES // 4

    kname = (
        f"gfx11_w4a16_weight_fifo_m32_bk128_k{k}"
        f"_bn{16 * waves_n}_w{waves_n}_s{seg_parts}_h{w_hint}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _rdna3_w4a16_weight_fifo_m32_k128(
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
        wave_n = _uniform_u32(tid >> fx.Uint32(5))
        hw_id = wave_n * fx.Uint32(2) + half

        raw_tile16 = fx.Uint32(fx.block_idx.x) * fx.Uint32(waves_n) + wave_n
        tile_ok = raw_tile16 < max_tiles16
        tile16 = _min_u32(raw_tile16, max_tiles16 - fx.Uint32(1))
        strip32 = tile16 >> fx.Uint32(1)
        sub16 = tile16 & fx.Uint32(1)
        row0 = fx.Uint32(fx.block_idx.y) * fx.Uint32(R)

        w_soff_base = _uniform_u32(strip32 * fx.Uint32(16 * k))
        w_voff = sub * fx.Uint32(16) + sub16 * fx.Uint32(256)
        f_dw_base = _uniform_i32(
            fx.Int32(_raw(strip32 * fx.Uint32(groups * 16) + sub16 * fx.Uint32(8)))
        )

        sub_hi = sub & fx.Uint32(8)
        sub_lo = sub & fx.Uint32(7)
        k_i64 = fx.Int64(k)

        def fetch_x_half_one(g_u, half_k: int, it: int):
            r_raw = hw_id + fx.Uint32(it * HALF_WAVES)
            r_safe = (
                r_raw
                if const_expr((it + 1) * HALF_WAVES <= R)
                else _min_u32(r_raw, fx.Uint32(R - 1))
            )
            src_r = _min_u32(row0 + r_safe, last_row)
            off_b = (
                fx.Int64(_raw(src_r)) * k_i64
                + fx.Int64(
                    _raw(
                        g_u * fx.Uint32(GROUP)
                        + fx.Uint32(half_k * 128)
                        + sub * fx.Uint32(8)
                    )
                )
            ) * fx.Int64(2)
            return _load_x_bf16_v4_64(x_ptr, off_b)

        def commit_x_half_one(x_buf_b, sx_slot_b, it: int, xv):
            # 4-stage half-wave butterfly (shifts 1,2,4,8); sx_lo + sx_hi = shift 16.
            s_val = _sum8_bf16_v4(xv)
            for shift in range_constexpr(4):
                s_val = s_val + fx.gpu.shuffle_xor(s_val, 1 << shift, 32)
            r_raw = hw_id + fx.Uint32(it * HALF_WAVES)
            if const_expr((it + 1) * HALF_WAVES <= R):
                r_safe = r_raw
                swiz_c = sub_hi | (sub_lo ^ (r_safe & fx.Uint32(7)))
                lds_o = r_safe * fx.Uint32(256) + swiz_c * fx.Uint32(16)
                llvm.store(xv, _gep32(lds_ptr, x_buf_b + lds_o), alignment=16)
                if sub == fx.Uint32(0):
                    llvm.store(
                        _raw(s_val),
                        _gep32(lds_ptr, sx_slot_b + r_safe * fx.Uint32(4)),
                        alignment=4,
                    )
            else:
                w_ok = (wave_n + fx.Uint32(it * waves_n)) < fx.Uint32(16)
                r_safe = _min_u32(r_raw, fx.Uint32(R - 1))
                swiz_c = sub_hi | (sub_lo ^ (r_safe & fx.Uint32(7)))
                lds_o = r_safe * fx.Uint32(256) + swiz_c * fx.Uint32(16)
                if w_ok:
                    llvm.store(xv, _gep32(lds_ptr, x_buf_b + lds_o), alignment=16)
                if w_ok & (sub == fx.Uint32(0)):
                    llvm.store(
                        _raw(s_val),
                        _gep32(lds_ptr, sx_slot_b + r_safe * fx.Uint32(4)),
                        alignment=4,
                    )

        def fetch_w_blk(g_u, blk_idx: int):
            soff = _uniform_u32(
                w_soff_base + g_u * fx.Uint32(_CODE_BYTES) + fx.Uint32(blk_idx * 512)
            )
            return _buf_load_v4(qw_rsrc, w_voff, soff, w_hint)

        sub_swiz = sub & fx.Uint32(7)

        def load_xb_half(x_buf_b, rm: int, k16_in_half: int):
            r_base = (fx.Uint32(rm * 16) + sub) * fx.Uint32(256)
            c0 = 2 * k16_in_half
            c1 = c0 + 1
            sw0 = fx.Uint32(c0 & 8) | (fx.Uint32(c0 & 7) ^ sub_swiz)
            sw1 = fx.Uint32(c1 & 8) | (fx.Uint32(c1 & 7) ^ sub_swiz)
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

        def wmma_blk_m32(w_vec, x_buf_b, blk_in_half: int, d0, d1):
            w0, w1, w2, w3 = _at(w_vec, 0), _at(w_vec, 1), _at(w_vec, 2), _at(w_vec, 3)
            wa0 = _unpack_2words_v16i16(w0, w1)
            d0 = _wmma_bf16_wx(wa0, load_xb_half(x_buf_b, 0, 2 * blk_in_half + 0), d0)
            fx.rocdl.sched_barrier(0)
            d1 = _wmma_bf16_wx(wa0, load_xb_half(x_buf_b, 1, 2 * blk_in_half + 0), d1)
            fx.rocdl.sched_barrier(0)
            wa1 = _unpack_2words_v16i16(w2, w3)
            d0 = _wmma_bf16_wx(wa1, load_xb_half(x_buf_b, 0, 2 * blk_in_half + 1), d0)
            fx.rocdl.sched_barrier(0)
            d1 = _wmma_bf16_wx(wa1, load_xb_half(x_buf_b, 1, 2 * blk_in_half + 1), d1)
            return d0, d1

        part = fx.make_rmem_tensor(16, fx.Float32)
        part.fill(0)
        w_fifo = fx.make_rmem_tensor(8, fx.Int32)  # depth=2 -> 8 VGPRs.
        tot_wave_base = fx.Uint32(TOTAL_LDS_BASE) + wave_n * fx.Uint32(32 * 16 * 4)

        # Prologue: load x(0, lo) + prime depth=2 weight FIFO (`b=0, 1`).
        x0_vecs = [
            fetch_x_half_one(fx.Uint32(0), 0, it) for it in range_constexpr(ROW_ITERS)
        ]
        _save_v4(w_fifo, 0, fetch_w_blk(fx.Uint32(0), 0))
        _save_v4(w_fifo, 4, fetch_w_blk(fx.Uint32(0), 1))
        for it in range_constexpr(ROW_ITERS):
            commit_x_half_one(fx.Uint32(0), fx.Uint32(SX_LO_BASE), it, x0_vecs[it])
        _lds_barrier()

        g_last = fx.Uint32(groups - 1)
        c_75 = fx.Float32(7.5)

        for step in range(fx.Int32(groups)):
            g_u = fx.Uint32(_raw(step))
            g_bit = g_u & fx.Uint32(1)
            nxt_bit = g_bit ^ fx.Uint32(1)
            g_nxt = _min_u32(g_u + fx.Uint32(1), g_last)

            d0 = _zeros_v8_f32()
            d1 = _zeros_v8_f32()

            # ---- Half 0 (b=0..3, K=0..127): 1-in-flight rolling X pipeline ----
            # Peak live X drops from 16 -> 8 VGPRs (hits <= 96 VGPR = 16 w/SIMD on
            # gfx1100/gfx1151 too!) while every committed X sits behind >= 1 newer
            # `w_pf` load -> `kloop_lc0 == 0`.
            sx_hi_cur = fx.Uint32(SX_HI_BASE) + g_bit * fx.Uint32(128)
            x_prev = None
            for b in range_constexpr(4):
                x_cur = (
                    fetch_x_half_one(g_u, 1, b) if const_expr(b < ROW_ITERS) else None
                )

                slot_idx = b & 1
                w_cur = _load_v4(w_fifo, slot_idx * 4)
                w_pf = fetch_w_blk(g_u, b + 2)
                _save_v4(w_fifo, slot_idx * 4, w_pf)
                fx.rocdl.sched_barrier(0)

                if const_expr(b > 0 and (b - 1) < ROW_ITERS):
                    commit_x_half_one(fx.Uint32(X_HALF_BYTES), sx_hi_cur, b - 1, x_prev)
                    fx.rocdl.sched_barrier(0)

                d0, d1 = wmma_blk_m32(w_cur, fx.Uint32(0), b, d0, d1)
                fx.rocdl.sched_barrier(0)
                x_prev = x_cur

            if const_expr(ROW_ITERS == 4):
                commit_x_half_one(fx.Uint32(X_HALF_BYTES), sx_hi_cur, 3, x_prev)
                fx.rocdl.sched_barrier(0)

            _lds_barrier()

            # ---- Half 1 (b=4..7, K=128..255): 1-in-flight rolling X pipeline ----
            sx_lo_nxt = fx.Uint32(SX_LO_BASE) + nxt_bit * fx.Uint32(128)
            x_prev = None
            for bh in range_constexpr(4):
                b = 4 + bh
                x_cur = (
                    fetch_x_half_one(g_nxt, 0, bh)
                    if const_expr(bh < ROW_ITERS)
                    else None
                )

                if const_expr(bh == 2):
                    ws_cur, of_cur = _sload_f_pair(
                        ws_ptr,
                        of_ptr,
                        _uniform_i32(f_dw_base + fx.Int32(_raw(g_u)) * fx.Int32(16)),
                    )

                slot_idx = bh & 1
                w_cur = _load_v4(w_fifo, slot_idx * 4)
                pf_b = b + 2
                if const_expr(pf_b < 8):
                    w_pf = fetch_w_blk(g_u, pf_b)
                else:
                    w_pf = fetch_w_blk(g_nxt, pf_b - 8)
                _save_v4(w_fifo, slot_idx * 4, w_pf)
                fx.rocdl.sched_barrier(0)

                if const_expr(bh > 0 and (bh - 1) < ROW_ITERS):
                    commit_x_half_one(fx.Uint32(0), sx_lo_nxt, bh - 1, x_prev)
                    fx.rocdl.sched_barrier(0)

                d0, d1 = wmma_blk_m32(w_cur, fx.Uint32(X_HALF_BYTES), bh, d0, d1)
                fx.rocdl.sched_barrier(0)
                x_prev = x_cur

            if const_expr(ROW_ITERS == 4):
                commit_x_half_one(fx.Uint32(0), sx_lo_nxt, 3, x_prev)
                fx.rocdl.sched_barrier(0)

            # Bit-exact `sx[row, g] = sx_lo + sx_hi`
            sx_lo_cur = fx.Uint32(SX_LO_BASE) + g_bit * fx.Uint32(128)
            sx0 = fx.Float32(
                llvm.load(
                    _ty("f32"),
                    _gep32(lds_ptr, sx_lo_cur + sub * fx.Uint32(4)),
                    alignment=4,
                )
            ) + fx.Float32(
                llvm.load(
                    _ty("f32"),
                    _gep32(lds_ptr, sx_hi_cur + sub * fx.Uint32(4)),
                    alignment=4,
                )
            )
            sx1 = fx.Float32(
                llvm.load(
                    _ty("f32"),
                    _gep32(lds_ptr, sx_lo_cur + (fx.Uint32(16) + sub) * fx.Uint32(4)),
                    alignment=4,
                )
            ) + fx.Float32(
                llvm.load(
                    _ty("f32"),
                    _gep32(lds_ptr, sx_hi_cur + (fx.Uint32(16) + sub) * fx.Uint32(4)),
                    alignment=4,
                )
            )

            for v in range_constexpr(8):
                w_sc = _select_f16_from_word(ws_cur[v], odd)
                z_of = _select_f16_from_word(of_cur[v], odd) + c_75
                part[v] = _fma(
                    w_sc,
                    _fma(z_of, sx0, fx.Float32(_at(d0, v))),
                    fx.Float32(part[v]),
                )
                part[8 + v] = _fma(
                    w_sc,
                    _fma(z_of, sx1, fx.Float32(_at(d1, v))),
                    fx.Float32(part[8 + v]),
                )

            if const_expr(len(ends) > 1):
                if g_u == fx.Uint32(ends[0]):
                    for v in range_constexpr(16):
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
                        for v in range_constexpr(16):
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

            _lds_barrier()

        # Load final segment total into `part` before reusing LDS for epilogue.
        if const_expr(seg_parts > 1):
            for v in range_constexpr(16):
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
        wave_lds = wave_n * fx.Uint32(R * 32)
        for rm in range_constexpr(2):
            row_lds = wave_lds + (fx.Uint32(rm * 16) + sub) * fx.Uint32(32)
            for v in range_constexpr(8):
                bf16_v = llvm.fptrunc(_ty("bf16"), _raw(fx.Float32(part[rm * 8 + v])))
                col_in_tile = fx.Uint32(2 * v) + half
                llvm.store(
                    bf16_v,
                    _gep32(lds_ptr, row_lds + col_in_tile * fx.Uint32(2)),
                    alignment=2,
                )
        _lds_barrier()

        for rm in range_constexpr(2):
            ep_row = fx.Uint32(rm * 16) + (lane >> fx.Uint32(1))
            ep_hc = lane & fx.Uint32(1)
            out_row = row0 + ep_row
            v4_bf16 = llvm.load(
                _vec(4, "i32"),
                _gep32(
                    lds_ptr, wave_lds + ep_row * fx.Uint32(32) + ep_hc * fx.Uint32(16)
                ),
                alignment=16,
            )
            if (out_row < m_u) & tile_ok:
                col_elem = tile16 * fx.Uint32(16) + ep_hc * fx.Uint32(8)
                out_off_b = (
                    fx.Int64(_raw(out_row)) * fx.Int64(_raw(n_u))
                    + fx.Int64(_raw(col_elem))
                ) * fx.Int64(2)
                _store_y_bf16_v4_64(v4_bf16, y_ptr, out_off_b)

    @flyc.jit
    def _launch_w4a16_weight_fifo_m32_k128(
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
        _rdna3_w4a16_weight_fifo_m32_k128(x, qw, ws, off, y, m, n).launch(
            grid=(grid_n, grid_m, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    return functools.partial(
        _run_compiled, _launch_w4a16_weight_fifo_m32_k128
    ), LDS_BYTES


def w4a16_weight_fifo_m32_k128(
    x: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: TiledM32Config,
    is_strix: bool,
) -> torch.Tensor:
    """Stage half-groups of activations and use a two-entry weight FIFO."""
    m, k = x.shape
    n = ws.shape[0]
    out = x.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return out
    segments = _seg_parts_for_n(n)
    run, static_lds = _build_weight_fifo_m32_k128(
        x.device, k, config.waves_n, segments, config.w_hint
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
