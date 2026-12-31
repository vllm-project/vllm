# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from ..common import (
    _CODE_BYTES,
    _barrier,
    _bf16_pair,
    _buffers,
    _code_offset,
    _fma,
    _lane_id,
    _lds,
    _load,
    _nibbles,
    _sload4,
    _uniform,
    _unpack_f16_pair,
    _wmma_iu4_ab,
)
from ..types import GROUP, DecodeLdsConfig, segment_groups


@functools.cache
def _build_m16_lds_x(
    _device,
    K: int,
    cfg: DecodeLdsConfig,
):
    """Double-buffer a 16-row activation tile in LDS and stream weights directly."""
    bn = cfg.bn
    depth = cfg.depth
    hint = cfg.hint
    assert bn in (32, 64, 128) and depth in (2, 3)

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG

    WAVES_N = bn // 16  # 2, 4, or 8 waves (1 tile = 16 cols per wave)
    WAVES = WAVES_N
    THREADS = 32 * WAVES
    assert 8 % WAVES_N == 0
    A_CHUNKS_PER_WAVE = 8 // WAVES_N  # 4 (bn=32), 2 (bn=64), 1 (bn=128)
    HAS_TOTAL = SEGS > 1

    # Double-buffered 4 KiB (1024 dwords) LDS-X:
    # [buf (0..1), chunk (0..7 = sub_i*2 + k32_part), lane (0..31), 4 dw
    # (hi0,hi1,lo0,lo1)]
    X_BUF_DW = 1024  # 4,096 bytes
    LDS_DW = 2 * X_BUF_DW

    kname = f"glimmer_v4_m16ldsx_k{K}_bn{bn}_d{depth}_h{hint}"

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_v4_m16_lds_x(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        op = fx.get_iter(out)
        shared = fx.SharedAllocator()
        lds_i32, _ = _lds(shared, LDS_DW, fx.Int32)

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = tid & 31
        pos = lane & 15
        half = lane >> 4
        wn = _uniform(wave % WAVES_N)

        tile0 = _uniform(fx.block_idx.x * WAVES_N)
        n_tiles = _uniform(n // 16)
        tile_idx = _uniform(tile0 + wn)
        tile_ok = tile_idx < n_tiles
        tile_safe = _uniform(tile_ok.select(tile_idx, fx.Int32(0)))

        g_start = fx.Int32(0)
        g_end = fx.Int32(G)
        X_BUF_Q = X_BUF_DW // 4

        row_safe = (pos < m).select(pos, fx.Int32(0))
        x_voff = row_safe * K + (half << 5)
        sx_voff = row_safe * (G * 4)

        w_voff = _code_offset(tile_safe, K, half, pos)
        f_dw_base = _uniform((tile_safe // 2) * (G * 16) + (tile_safe % 2) * 8)

        # Cooperative A-chunk indices owned by wave `wn`:
        # `c = wn * A_CHUNKS_PER_WAVE + ci`, where `sub_i = c // 2`, `k32_p = c % 2`.
        a_chunk_soffs = []
        a_lds_chunk_q = []
        for ci in range_constexpr(A_CHUNKS_PER_WAVE):
            c_idx = _uniform(wn * A_CHUNKS_PER_WAVE + ci)
            c_sub = _uniform(c_idx >> 1)
            c_k32 = _uniform(c_idx & 1)
            a_chunk_soffs.append(_uniform(c_sub * 64 + c_k32 * 16))
            a_lds_chunk_q.append(_uniform(c_idx * 32))

        a_hold = fx.make_rmem_tensor(A_CHUNKS_PER_WAVE * 4, fx.Int32)
        w_ring = fx.make_rmem_tensor(depth * 4, fx.Int32)

        def fetch_a(g_val):
            g_soff = _uniform(g_val * GROUP)
            for ci in range_constexpr(A_CHUNKS_PER_WAVE):
                v = _load(
                    xp, x_voff, width=4, soffset=_uniform(g_soff + a_chunk_soffs[ci])
                )
                for e in range_constexpr(4):
                    a_hold[ci * 4 + e] = v[e]

        def store_a(buf_q):
            l_id = _lane_id()
            for ci in range_constexpr(A_CHUNKS_PER_WAVE):
                words = [fx.Int32(a_hold[ci * 4 + e]) for e in range_constexpr(4)]
                hi2, lo2 = _nibbles(words)
                off_dw = (_uniform(buf_q + a_lds_chunk_q[ci]) + l_id) << 2
                fx.ptr_store(
                    fx.Vector.from_elements(hi2 + lo2, fx.Int32),
                    lds_i32 + off_dw,
                )

        def fetch_w(slot: int, g_val, sub_val: int):
            w_soff = _uniform(g_val * _CODE_BYTES + sub_val * 1024)
            v = _load(wp, w_voff, width=4, hint=hint, soffset=w_soff)
            for e in range_constexpr(4):
                w_ring[slot * 4 + e] = v[e]

        def pop_and_fetch_w(g_val, sub_val: int):
            w_cur = [fx.Int32(w_ring[e]) for e in range_constexpr(4)]
            for d in range_constexpr(depth - 1):
                for e in range_constexpr(4):
                    w_ring[d * 4 + e] = w_ring[(d + 1) * 4 + e]
            fetch_w(depth - 1, g_val, sub_val)
            return w_cur

        v4i32 = fx.Vector.make_type(4, fx.Int32)
        zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)

        part = fx.make_rmem_tensor(8, fx.Float32)
        if const_expr(HAS_TOTAL):
            total = fx.make_rmem_tensor(8, fx.Float32)
            total.fill(0)

        # Prologue: load & store g_start's A into buf 0, prefetch `depth` W sub-steps,
        # barrier.
        fetch_a(g_start)
        store_a(fx.Int32(0))
        for d in range_constexpr(depth):
            fetch_w(d, g_start, d)
        _barrier()

        for seg_i in range(SEGS):
            seg_abs = _uniform(seg_i)
            part.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_abs * SEG + step)
                g_nxt = _uniform((g_val + 1 < g_end).select(g_val + 1, g_start))
                rel_g = _uniform(g_val - g_start)
                parity = _uniform(rel_g & 1)
                cur_buf_q = _uniform(
                    (parity == 0).select(fx.Int32(0), fx.Int32(X_BUF_Q))
                )
                nxt_buf_q = _uniform(
                    (parity == 0).select(fx.Int32(X_BUF_Q), fx.Int32(0))
                )

                acc_hi = zero_v8
                acc_lo = zero_v8
                sx_raw = None
                ws_lo = ws_hi = off_lo = off_hi = None

                for sub_i in range_constexpr(4):
                    if const_expr(sub_i == 0):
                        # Fetch next group's A strictly BEFORE w_pf so a_hold finishes
                        # well ahead of `depth` weight loads (0 kloop_vm0!).
                        fetch_a(g_nxt)
                    if const_expr(sub_i == 2):
                        # Issue sx (VMEM) + ws/off (SMEM <= 128b) BEFORE w_pf!
                        sx_raw = _load(
                            sp, sx_voff, width=1, soffset=_uniform(g_val * 4)
                        )
                        f_dw = _uniform(f_dw_base + g_val * 16)
                        ws_lo = _sload4(fp, f_dw)
                        ws_hi = _sload4(fp, _uniform(f_dw + 4))
                        off_lo = _sload4(zp, f_dw)
                        off_hi = _sload4(zp, _uniform(f_dw + 4))

                    pf_sub = sub_i + depth
                    if const_expr(pf_sub < 4):
                        w_cur = pop_and_fetch_w(g_val, pf_sub)
                    else:
                        w_cur = pop_and_fetch_w(g_nxt, pf_sub - 4)
                    fx.rocdl.sched_barrier(0)

                    # Read pre-split [hi0, hi1, lo0, lo1] from LDS-X (`ds_load_b128`)
                    # and execute 4 hardware `iu4` WMMAs (0 weight unpack, 0 plx!).
                    a0 = fx.ptr_load(
                        lds_i32
                        + ((_uniform(cur_buf_q + (sub_i * 2) * 32) + lane) << 2),
                        result_type=v4i32,
                    )
                    a1 = fx.ptr_load(
                        lds_i32
                        + ((_uniform(cur_buf_q + (sub_i * 2 + 1) * 32) + lane) << 2),
                        result_type=v4i32,
                    )
                    if const_expr(sub_i == 3):
                        # Store next group's A into nxt_buf (`a_hold` waits behind
                        # `depth` weight loads -> s_wait_loadcnt >= depth!).
                        store_a(nxt_buf_q)
                    fx.rocdl.sched_barrier(0)

                    acc_hi = _wmma_iu4_ab(
                        [w_cur[0], w_cur[1]],
                        [fx.Int32(a0[0]), fx.Int32(a0[1])],
                        acc_hi,
                        True,
                    )
                    acc_lo = _wmma_iu4_ab(
                        [w_cur[0], w_cur[1]],
                        [fx.Int32(a0[2]), fx.Int32(a0[3])],
                        acc_lo,
                        False,
                    )
                    acc_hi = _wmma_iu4_ab(
                        [w_cur[2], w_cur[3]],
                        [fx.Int32(a1[0]), fx.Int32(a1[1])],
                        acc_hi,
                        True,
                    )
                    acc_lo = _wmma_iu4_ab(
                        [w_cur[2], w_cur[3]],
                        [fx.Int32(a1[2]), fx.Int32(a1[3])],
                        acc_lo,
                        False,
                    )
                    fx.rocdl.sched_barrier(0)

                # Exact dequant: `dot = (acc_hi << 4) + acc_lo` -> FP32 FMA chain.
                is_h0 = (_lane_id() >> 4) == 0
                sx_f = fx.Int32(sx_raw).to(fx.Float32)
                for e in range_constexpr(4):
                    ww = is_h0.select(ws_lo[e], ws_hi[e])
                    ow = is_h0.select(off_lo[e], off_hi[e])
                    w0, w1 = _unpack_f16_pair(ww)
                    o0, o1 = _unpack_f16_pair(ow)
                    i0, i1 = 2 * e, 2 * e + 1
                    d0 = ((fx.Int32(acc_hi[i0]) << 4) + fx.Int32(acc_lo[i0])).to(
                        fx.Float32
                    )
                    d1 = ((fx.Int32(acc_hi[i1]) << 4) + fx.Int32(acc_lo[i1])).to(
                        fx.Float32
                    )
                    v0_f = _fma(o0, sx_f, d0)
                    v1_f = _fma(o1, sx_f, d1)
                    part[i0] = _fma(w0, v0_f, part[i0])
                    part[i1] = _fma(w1, v1_f, part[i1])

                _barrier()

            if const_expr(HAS_TOTAL):
                for e in range_constexpr(8):
                    total[e] = fx.Float32(total[e]) + fx.Float32(part[e])

        # Epilogue: coalesced 16-byte `global_store_b128` BF16 (8 contiguous
        # cols/lane!).
        ep_lane = _lane_id()
        ep_pos = ep_lane & 15
        ep_half = ep_lane >> 4
        n_dw = fx.Int64(n // 2)

        src = total if const_expr(HAS_TOTAL) else part
        if (ep_pos < m) & tile_ok:
            scale = fx.Float32(xs[ep_pos])
            col0 = tile_idx * 16 + ep_half * 8
            words = []
            for e in range_constexpr(4):
                v0_f = fx.Float32(src[2 * e])
                v1_f = fx.Float32(src[2 * e + 1])
                if const_expr(not HAS_TOTAL):
                    v0_f = fx.Float32(0.0) + v0_f
                    v1_f = fx.Float32(0.0) + v1_f
                words.append(_bf16_pair(v0_f * scale, v1_f * scale))
            fx.ptr_store(
                fx.Vector.from_elements(words, fx.Int32),
                op + (fx.Int64(ep_pos) * n_dw + fx.Int64(col0 // 2)),
            )

    @flyc.jit
    def launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_v4_m16_lds_x(qx, xs, sx, qw, ws, off, out, m, n).launch(
            grid=(grid_n,), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, launch)
