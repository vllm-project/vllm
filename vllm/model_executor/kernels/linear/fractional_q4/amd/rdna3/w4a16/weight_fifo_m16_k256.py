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

from ..types import TiledM16Config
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
def _build_weight_fifo_m16_k256(
    _device,
    k: int,
    waves_n: int,
    seg_parts: int,
    depth: int,
    w_hint: int,
):
    assert waves_n in (4, 6, 7, 8)
    assert seg_parts in (1, 4)
    assert depth in (2, 3)

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    R = 16
    THREADS = 32 * waves_n
    ROW_ITERS = (R + waves_n - 1) // waves_n  # <= 4 for waves_n >= 4.

    # Double-buffered LDS-X: 2 * (16 * 512 B + 16 * 8 B sx_lo/sx_hi) = 16,640 B (3
    # WGs/CU!).
    X_SLOT_BYTES = R * 512
    SX_HI_OFF = X_SLOT_BYTES + R * 4
    BUF_STRIDE_BYTES = X_SLOT_BYTES + R * 8  # 8,320 B (16-byte aligned)
    EP_BYTES = waves_n * R * 32
    LDS_BYTES = max(2 * BUF_STRIDE_BYTES, EP_BYTES)
    LDS_DW = LDS_BYTES // 4

    kname = (
        f"gfx11_w4a16_weight_fifo_m16_bk256_k{k}_bn{16 * waves_n}"
        f"_w{waves_n}_s{seg_parts}_d{depth}_h{w_hint}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _rdna3_w4a16_weight_fifo_m16_k256(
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

        raw_tile16 = fx.Uint32(fx.block_idx.x) * fx.Uint32(waves_n) + wave_n
        tile_ok = raw_tile16 < max_tiles16
        tile16 = _min_u32(raw_tile16, max_tiles16 - fx.Uint32(1))
        strip32 = tile16 >> fx.Uint32(1)
        sub16 = tile16 & fx.Uint32(1)
        row0 = fx.Uint32(fx.block_idx.y) * fx.Uint32(R)

        # Direct zero-permlanex16 weight address: both halves load identical
        # 256 B sub16 block (`sub * 16 + sub16 * 256`), coalesced in L0/TA to
        # 2 contiguous 128 B cache lines; adjacent even/odd waves cover the
        # entire 512 B block contiguously -> 0 v_permlanex16.
        w_soff_base = _uniform_u32(strip32 * fx.Uint32(16 * k))
        w_voff = sub * fx.Uint32(16) + sub16 * fx.Uint32(256)
        f_dw_base = _uniform_i32(
            fx.Int32(_raw(strip32 * fx.Uint32(groups * 16) + sub16 * fx.Uint32(8)))
        )

        lane_hi = lane & fx.Uint32(24)
        lane_lo = lane & fx.Uint32(7)
        k_i64 = fx.Int64(k)

        def fetch_x_one(g_u, it: int):
            r_raw = wave_n + fx.Uint32(it * waves_n)
            r_safe = (
                r_raw
                if const_expr((it + 1) * waves_n <= R)
                else _min_u32(r_raw, fx.Uint32(R - 1))
            )
            src_r = _min_u32(row0 + r_safe, last_row)
            off_b = (
                fx.Int64(_raw(src_r)) * k_i64
                + fx.Int64(_raw(g_u * fx.Uint32(GROUP) + lane * fx.Uint32(8)))
            ) * fx.Int64(2)
            return _load_x_bf16_v4_64(x_ptr, off_b)

        def commit_x_one(buf_b, it: int, xv):
            # 4-stage half-wave butterfly (shifts 1,2,4,8 -> ZERO v_permlanex16!).
            # Half 0 writes sx_lo, half 1 writes sx_hi; consumer adds sx_lo + sx_hi
            # which is 100% bit-identical to 5-stage `_group_sums(x)`.
            s_val = _sum8_bf16_v4(xv)
            for shift in range_constexpr(4):
                s_val = s_val + fx.gpu.shuffle_xor(s_val, 1 << shift, 32)
            sx_off_base = fx.Uint32(X_SLOT_BYTES) + half * fx.Uint32(R * 4)
            r_raw = wave_n + fx.Uint32(it * waves_n)
            if const_expr((it + 1) * waves_n <= R):
                r_safe = r_raw
                swiz_c = lane_hi | (lane_lo ^ (r_safe & fx.Uint32(7)))
                lds_o = r_safe * fx.Uint32(512) + swiz_c * fx.Uint32(16)
                llvm.store(xv, _gep32(lds_ptr, buf_b + lds_o), alignment=16)
                if sub == fx.Uint32(0):
                    llvm.store(
                        _raw(s_val),
                        _gep32(lds_ptr, buf_b + sx_off_base + r_safe * fx.Uint32(4)),
                        alignment=4,
                    )
            else:
                valid = r_raw < fx.Uint32(R)
                r_safe = _min_u32(r_raw, fx.Uint32(R - 1))
                swiz_c = lane_hi | (lane_lo ^ (r_safe & fx.Uint32(7)))
                lds_o = r_safe * fx.Uint32(512) + swiz_c * fx.Uint32(16)
                if valid:
                    llvm.store(xv, _gep32(lds_ptr, buf_b + lds_o), alignment=16)
                if valid & (sub == fx.Uint32(0)):
                    llvm.store(
                        _raw(s_val),
                        _gep32(lds_ptr, buf_b + sx_off_base + r_safe * fx.Uint32(4)),
                        alignment=4,
                    )

        def fetch_w_blk(g_u, blk_idx: int):
            soff = _uniform_u32(
                w_soff_base + g_u * fx.Uint32(_CODE_BYTES) + fx.Uint32(blk_idx * 512)
            )
            return _buf_load_v4(qw_rsrc, w_voff, soff, w_hint)

        sub_swiz = sub & fx.Uint32(7)
        row_lds_base = sub * fx.Uint32(512)

        def load_xb(buf_b, k16_step: int):
            c0 = 2 * k16_step
            c1 = c0 + 1
            sw0 = fx.Uint32(c0 & 24) | (fx.Uint32(c0 & 7) ^ sub_swiz)
            sw1 = fx.Uint32(c1 & 24) | (fx.Uint32(c1 & 7) ^ sub_swiz)
            v0 = llvm.load(
                _vec(4, "i32"),
                _gep32(lds_ptr, buf_b + row_lds_base + sw0 * fx.Uint32(16)),
                alignment=16,
            )
            v1 = llvm.load(
                _vec(4, "i32"),
                _gep32(lds_ptr, buf_b + row_lds_base + sw1 * fx.Uint32(16)),
                alignment=16,
            )
            return _pack_two_v4_to_v16i16(v0, v1)

        def wmma_blk(w_vec, buf_b, blk_idx: int, dots):
            w0, w1, w2, w3 = _at(w_vec, 0), _at(w_vec, 1), _at(w_vec, 2), _at(w_vec, 3)
            wa0 = _unpack_2words_v16i16(w0, w1)
            dots = _wmma_bf16_wx(wa0, load_xb(buf_b, 2 * blk_idx + 0), dots)
            wa1 = _unpack_2words_v16i16(w2, w3)
            dots = _wmma_bf16_wx(wa1, load_xb(buf_b, 2 * blk_idx + 1), dots)
            return dots

        part = fx.make_rmem_tensor(8, fx.Float32)
        total = fx.make_rmem_tensor(8 if seg_parts > 1 else 1, fx.Float32)
        part.fill(0)
        total.fill(0)

        # Compact `depth`-deep b128 weight FIFO (`depth * 4` = 8 or 12 VGPRs!)
        w_fifo = fx.make_rmem_tensor(depth * 4, fx.Int32)

        # Prologue: load x(0) rows into LDS[0] + prime `depth` b128 weight loads.
        x0_vecs = [fetch_x_one(fx.Uint32(0), it) for it in range_constexpr(ROW_ITERS)]
        for d in range_constexpr(depth):
            _save_v4(w_fifo, d * 4, fetch_w_blk(fx.Uint32(0), d))
        for it in range_constexpr(ROW_ITERS):
            commit_x_one(fx.Uint32(0), it, x0_vecs[it])
        _lds_barrier()

        g_last = fx.Uint32(groups - 1)
        c_75 = fx.Float32(7.5)

        for step in range(fx.Int32(groups)):
            g_u = fx.Uint32(_raw(step))
            buf_bit = g_u & fx.Uint32(1)
            buf_b = buf_bit * fx.Uint32(BUF_STRIDE_BYTES)
            nxt_b = (buf_bit ^ fx.Uint32(1)) * fx.Uint32(BUF_STRIDE_BYTES)
            g_nxt = _min_u32(g_u + fx.Uint32(1), g_last)

            sx_val = fx.Float32(
                llvm.load(
                    _ty("f32"),
                    _gep32(
                        lds_ptr, buf_b + fx.Uint32(X_SLOT_BYTES) + sub * fx.Uint32(4)
                    ),
                    alignment=4,
                )
            ) + fx.Float32(
                llvm.load(
                    _ty("f32"),
                    _gep32(lds_ptr, buf_b + fx.Uint32(SX_HI_OFF) + sub * fx.Uint32(4)),
                    alignment=4,
                )
            )
            dots = _zeros_v8_f32()
            x_inflight = None
            w_ring = [_load_v4(w_fifo, d * 4) for d in range_constexpr(depth)]

            for b in range_constexpr(8):
                # Staggered 1-row/block next-group X prefetch (`<= 4` VGPRs live!).
                # Issue `x_new` BEFORE `w_pf`, pin with `sched_barrier(0)`, then
                # commit `x_prev` -> `x_prev` sits behind >= 2 newer `w_pf` loads
                # so `s_wait_loadcnt >= 2` ALWAYS (`kloop_lc0 == 0`!).
                x_new = fetch_x_one(g_nxt, b) if const_expr(b < ROW_ITERS) else None

                # Issue SMEM factors at b == 6 (independent SMEM pipe, 0 VMEM slots).
                if const_expr(b == 6):
                    ws_cur, of_cur = _sload_f_pair(
                        ws_ptr,
                        of_ptr,
                        _uniform_i32(f_dw_base + fx.Int32(_raw(g_u)) * fx.Int32(16)),
                    )

                w_cur = w_ring[0]
                pf_b = b + depth
                if const_expr(pf_b < 8):
                    w_pf = fetch_w_blk(g_u, pf_b)
                else:
                    w_pf = fetch_w_blk(g_nxt, pf_b - 8)
                w_ring = w_ring[1:] + [w_pf]
                fx.rocdl.sched_barrier(0)

                if const_expr(b > 0 and b <= ROW_ITERS):
                    commit_x_one(nxt_b, b - 1, x_inflight)
                if const_expr(b < ROW_ITERS):
                    x_inflight = x_new

                dots = wmma_blk(w_cur, buf_b, b, dots)
                fx.rocdl.sched_barrier(0)

            for d in range_constexpr(depth):
                _save_v4(w_fifo, d * 4, w_ring[d])

            # Group dequant & exact per-segment FP32 accumulation.
            for v in range_constexpr(8):
                w_sc = _select_f16_from_word(ws_cur[v], odd)
                z_of = _select_f16_from_word(of_cur[v], odd) + c_75
                val = _fma(z_of, sx_val, fx.Float32(_at(dots, v)))
                part[v] = _fma(w_sc, val, fx.Float32(part[v]))

            if const_expr(len(ends) > 1):
                if g_u == fx.Uint32(ends[0]):
                    for v in range_constexpr(8):
                        total[v] = fx.Float32(part[v])
                        part[v] = fx.Float32(0.0)
                else:
                    is_end = g_u == fx.Uint32(ends[1])
                    for e_i in range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == fx.Uint32(ends[e_i]))
                    if is_end:
                        for v in range_constexpr(8):
                            total[v] = fx.Float32(total[v]) + fx.Float32(part[v])
                            part[v] = fx.Float32(0.0)

            _lds_barrier()

        # Union-LDS coalesced 16-byte BF16 epilogue store.
        result = total if const_expr(seg_parts > 1) else part
        wave_lds = wave_n * fx.Uint32(R * 32)
        row_lds = wave_lds + sub * fx.Uint32(32)
        for v in range_constexpr(8):
            bf16_v = llvm.fptrunc(_ty("bf16"), _raw(fx.Float32(result[v])))
            col_in_tile = fx.Uint32(2 * v) + half
            llvm.store(
                bf16_v,
                _gep32(lds_ptr, row_lds + col_in_tile * fx.Uint32(2)),
                alignment=2,
            )
        _lds_barrier()

        ep_row = lane >> fx.Uint32(1)
        ep_hc = lane & fx.Uint32(1)
        out_row = row0 + ep_row
        v4_bf16 = llvm.load(
            _vec(4, "i32"),
            _gep32(lds_ptr, wave_lds + ep_row * fx.Uint32(32) + ep_hc * fx.Uint32(16)),
            alignment=16,
        )
        if (out_row < m_u) & tile_ok:
            col_elem = tile16 * fx.Uint32(16) + ep_hc * fx.Uint32(8)
            out_off_b = (
                fx.Int64(_raw(out_row)) * fx.Int64(_raw(n_u)) + fx.Int64(_raw(col_elem))
            ) * fx.Int64(2)
            _store_y_bf16_v4_64(v4_bf16, y_ptr, out_off_b)

    @flyc.jit
    def _launch_w4a16_weight_fifo_m16_k256(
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
        _rdna3_w4a16_weight_fifo_m16_k256(x, qw, ws, off, y, m, n).launch(
            grid=(grid_n, grid_m, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    return functools.partial(
        _run_compiled, _launch_w4a16_weight_fifo_m16_k256
    ), LDS_BYTES


def w4a16_weight_fifo_m16_k256(
    x: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: TiledM16Config,
    is_strix: bool,
) -> torch.Tensor:
    """Stage full activation groups and prefetch weights into a variable-depth FIFO."""
    m, k = x.shape
    n = ws.shape[0]
    out = x.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return out
    segments = _seg_parts_for_n(n)
    run, static_lds = _build_weight_fifo_m16_k256(
        x.device, k, config.waves_n, segments, config.depth, config.w_hint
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
