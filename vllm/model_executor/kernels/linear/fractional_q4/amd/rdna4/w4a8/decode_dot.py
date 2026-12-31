# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, range_constexpr

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from ..common import (
    _CODE_BYTES,
    _FACTOR_BYTES,
    _LOW,
    _buffers,
    _dot4,
    _f16_to_f32,
    _fma,
    _load,
    _load_f16_raw,
    _sload1,
    _sload4,
    _uniform,
    _w4a8_args,
)
from ..types import GROUP, DecodeDotConfig, segment_groups


@functools.cache
def _build_decode_dot(
    _device,
    K: int,
    cfg: DecodeDotConfig,
):
    """Ultra-BW M=1..2 `v_dot4_i32_iu8` kernel: 32 lanes = 32 contiguous cols.

    Zero `half` split -> zero `shuffle_xor(16)` -> zero `v_permlanex16`!
    `qx` and `sx` load strictly via 128-bit/32-bit `s_buffer_load` on SMEM
    (ZERO VMEM activation loads!). 2–3-deep `b128` GDDR6 weight prefetch keeps
    `s_wait_loadcnt >= 2` across the entire K-loop (`kloop_vm0 == 0`).
    """
    rows = cfg.rows
    bn = cfg.bn
    depth = cfg.depth
    hint = cfg.hint
    assert rows in (1, 2) and bn in (32, 64) and depth in (2, 3)

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    STRIPS = bn // 32
    WAVES = 1
    THREADS = 32 * WAVES
    HAS_TOTAL = SEGS > 1
    CELLS = STRIPS * rows
    kname = f"gfx12_w4a8_decode_dot_k{K}_r{rows}_bn{bn}_d{depth}_h{hint}"

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _rdna4_w4a8_decode_dot(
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
        tid = fx.thread_idx.x
        lane = tid & 31

        strip0 = _uniform(fx.block_idx.x * STRIPS)
        n_strips = _uniform(n // 32)
        g_start = fx.Int32(0)
        g_end = fx.Int32(G)

        def clamp_m(r):
            return _uniform((r < m).select(r, fx.Int32(0)))

        def clamp_strip(s):
            return _uniform((s < n_strips).select(s, fx.Int32(0)))

        x_row_dw = [
            _uniform(clamp_m(fx.Int32(r)) * (K // 4)) for r in range_constexpr(rows)
        ]
        s_row_dw = [_uniform(clamp_m(fx.Int32(r)) * G) for r in range_constexpr(rows)]

        strip_safes = [clamp_strip(strip0 + st) for st in range_constexpr(STRIPS)]
        w_strip_soffs = [
            _uniform(strip_safes[st] * (K * 16)) for st in range_constexpr(STRIPS)
        ]
        f_strip_soffs = [
            _uniform(strip_safes[st] * (G * _FACTOR_BYTES))
            for st in range_constexpr(STRIPS)
        ]
        w_voff = lane << 4
        f_voff = lane << 1

        # FIFO `depth`-slot b128 weight prefetch queue: `depth * STRIPS * 4` VGPRs.
        # Slot 0 always holds the current `(g_val, k32)` block; shifting slots
        # `0 <- 1 <- ... <- depth-1` avoids phase drift when `8 % depth != 0`.
        RING_W = depth * STRIPS * 4
        w_ring = fx.make_rmem_tensor(RING_W, fx.Int32)

        def fetch_w_slot(slot: int, g_val, k32_val: int):
            k_soff = _uniform(g_val * _CODE_BYTES + k32_val * 512)
            for st in range_constexpr(STRIPS):
                v = _load(
                    wp,
                    w_voff,
                    width=4,
                    hint=hint,
                    soffset=_uniform(w_strip_soffs[st] + k_soff),
                )
                base = (slot * STRIPS + st) * 4
                for e in range_constexpr(4):
                    w_ring[base + e] = v[e]

        def pop_and_fetch_w(g_val, k32_val: int):
            w_cur = [fx.Int32(w_ring[i]) for i in range_constexpr(STRIPS * 4)]
            for d in range_constexpr(depth - 1):
                dst_b = d * STRIPS * 4
                src_b = (d + 1) * STRIPS * 4
                for i in range_constexpr(STRIPS * 4):
                    w_ring[dst_b + i] = w_ring[src_b + i]
            fetch_w_slot(depth - 1, g_val, k32_val)
            return w_cur

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        if const_expr(HAS_TOTAL):
            total = fx.make_rmem_tensor(CELLS, fx.Float32)
            total.fill(0)
        acc = fx.make_rmem_tensor(CELLS, fx.Int32)

        # Prologue: fill `depth` contiguous 512B weight loads into ring.
        for d in range_constexpr(depth):
            fetch_w_slot(d, g_start, d)
        fx.rocdl.sched_barrier(0)

        for seg_i in range(SEGS):
            seg_abs = _uniform(seg_i)
            part.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_abs * SEG + step)
                g_nxt = _uniform((g_val + 1 < g_end).select(g_val + 1, g_start))
                acc.fill(0)

                sx_s = [
                    _sload1(sp, _uniform(s_row_dw[r] + g_val))
                    for r in range_constexpr(rows)
                ]
                ws_raw = []
                off_raw = []

                for k32 in range_constexpr(8):
                    # Wave-uniform SMEM activation loads (`<= 128`-bit ONLY,
                    # separated with sched_barrier so LLVM never merges two
                    # adjacent `s_buffer_load_b128` into `s_buffer_load_b256`).
                    x_k_dw = _uniform(g_val * 64 + k32 * 8)
                    x_lo = [
                        _sload4(xp, _uniform(x_row_dw[r] + x_k_dw))
                        for r in range_constexpr(rows)
                    ]

                    # Issue ws/off at k32==6 BEFORE prefetching next weights so ws/off
                    # complete strictly ahead of `depth` weight loads (`kloop_vm0 ==
                    # 0`!).
                    if const_expr(k32 == 6):
                        f_soff = _uniform(g_val * _FACTOR_BYTES)
                        ws_raw = [
                            _load_f16_raw(
                                fp, f_voff, soffset=_uniform(f_strip_soffs[st] + f_soff)
                            )
                            for st in range_constexpr(STRIPS)
                        ]
                        off_raw = [
                            _load_f16_raw(
                                zp, f_voff, soffset=_uniform(f_strip_soffs[st] + f_soff)
                            )
                            for st in range_constexpr(STRIPS)
                        ]

                    pf_k32 = k32 + depth
                    if const_expr(pf_k32 < 8):
                        w_cur = pop_and_fetch_w(g_val, pf_k32)
                    else:
                        w_cur = pop_and_fetch_w(g_nxt, pf_k32 - 8)
                    fx.rocdl.sched_barrier(0)

                    x_hi = [
                        _sload4(xp, _uniform(x_row_dw[r] + x_k_dw + 4))
                        for r in range_constexpr(rows)
                    ]
                    for st in range_constexpr(STRIPS):
                        for r in range_constexpr(rows):
                            c = st * rows + r
                            a = fx.Int32(acc[c])
                            xr0 = x_lo[r]
                            for i in range_constexpr(2):
                                ww = w_cur[st * 4 + i]
                                a = _dot4(xr0[2 * i], ww & _LOW, a)
                                a = _dot4(xr0[2 * i + 1], (ww >> 4) & _LOW, a)
                            acc[c] = a
                    fx.rocdl.sched_barrier(0)
                    for st in range_constexpr(STRIPS):
                        for r in range_constexpr(rows):
                            c = st * rows + r
                            a = fx.Int32(acc[c])
                            xr1 = x_hi[r]
                            for i in range_constexpr(2):
                                ww = w_cur[st * 4 + 2 + i]
                                a = _dot4(xr1[2 * i], ww & _LOW, a)
                                a = _dot4(xr1[2 * i + 1], (ww >> 4) & _LOW, a)
                            acc[c] = a
                    fx.rocdl.sched_barrier(0)

                # Group dequant: ws/off wait on loadcnt(>= depth * STRIPS), NEVER 0!
                s_f32 = [
                    fx.Int32(sx_s[r]).to(fx.Float32) for r in range_constexpr(rows)
                ]
                for st in range_constexpr(STRIPS):
                    scale = _f16_to_f32(ws_raw[st])
                    offset = _f16_to_f32(off_raw[st])
                    for r in range_constexpr(rows):
                        c = st * rows + r
                        dot_f = fx.Int32(acc[c]).to(fx.Float32)
                        val = _fma(offset, s_f32[r], dot_f)
                        part[c] = _fma(scale, val, part[c])

            if const_expr(HAS_TOTAL):
                for c in range_constexpr(CELLS):
                    total[c] = fx.Float32(total[c]) + fx.Float32(part[c])

        src = total if const_expr(HAS_TOTAL) else part
        n_i64 = fx.Int64(n)
        for r in range_constexpr(rows):
            if fx.Int32(r) < m:
                scale_r = fx.Float32(xs[r])
                row_off = fx.Int64(r) * n_i64
                for st in range_constexpr(STRIPS):
                    col = (strip0 + st) * 32 + lane
                    if col < n:
                        val = fx.Float32(src[st * rows + r])
                        if const_expr(not HAS_TOTAL):
                            val = fx.Float32(0.0) + val
                        fx.ptr_store(
                            (val * scale_r).to(fx.BFloat16),
                            op + (row_off + fx.Int64(col)),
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
        _rdna4_w4a8_decode_dot(qx, xs, sx, qw, ws, off, out, m, n).launch(
            grid=(grid_n,), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


def w4a8_decode_dot(qx, xs, sx, qw, ws, off, out, cfg: DecodeDotConfig):
    k, n = qx.shape[1], ws.shape[0]
    launch = _build_decode_dot(qx.device, k, cfg)
    launch(
        *_w4a8_args(qx, xs, sx, qw, ws, off, out),
        -(-n // cfg.bn),
        torch.cuda.current_stream(qx.device),
    )
