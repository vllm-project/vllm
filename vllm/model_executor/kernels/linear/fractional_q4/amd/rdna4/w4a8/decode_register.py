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
    _bf16_pair,
    _buffers,
    _code_offset,
    _fma,
    _lane_id,
    _load,
    _nibbles,
    _sload4,
    _uniform,
    _unpack_f16_pair,
    _wmma_iu4_ab,
)
from ..types import GROUP, DecodeRegConfig, segment_groups


@functools.cache
def _build_m16_reg(
    _device,
    K: int,
    cfg: DecodeRegConfig,
):
    """Zero-barrier K-loop direct-register `iu4` streaming (`M = 1..16`, `sk = 1`).

    Each wave owns `WT = 2` tiles (1 full contiguous 512-byte `pack()` strip =
    32 cols), sharing its direct L1/L2 `qx` loads + `_nibbles(qx)` across both
    tiles, with rolling `b128` weight prefetch (`s_wait_loadcnt >= 2`, 0 `lc0`),
    0 K-loop LDS, 0 K-loop barriers, 0 `v_permlanex16`, `<= 96` VGPRs (`16` w/SIMD).
    """
    bn = cfg.bn
    hint = cfg.hint
    assert bn in (32, 64)

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG

    WT = 2  # 32 cols = 1 full 512B strip per wave
    WAVES_N = bn // (16 * WT)  # 1 (bn=32) or 2 (bn=64)
    WAVES = WAVES_N
    THREADS = 32 * WAVES
    HAS_TOTAL = SEGS > 1
    kname = f"glimmer_v4_m16reg_k{K}_bn{bn}_h{hint}"

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_v4_m16_reg(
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
        wave = _uniform(tid >> 5)
        lane = tid & 31
        pos = lane & 15
        half = lane >> 4
        wn = _uniform(wave % WAVES_N) if const_expr(WAVES_N > 1) else fx.Int32(0)

        strip0 = _uniform(fx.block_idx.x * WAVES_N)
        n_strips = _uniform(n // 32)
        strip_idx = _uniform(strip0 + wn)
        strip_ok = strip_idx < n_strips
        strip_safe = _uniform(strip_ok.select(strip_idx, fx.Int32(0)))

        g_start = fx.Int32(0)
        g_end = fx.Int32(G)

        row_safe = (pos < m).select(pos, fx.Int32(0))
        x_voff = row_safe * K + (half << 5)
        sx_voff = row_safe * (G * 4)

        w_voff0 = _code_offset(strip_safe * 2, K, half, pos)
        w_voff1 = _code_offset(strip_safe * 2 + 1, K, half, pos)
        f_dw_base0 = _uniform(strip_safe * (G * 16))
        f_dw_base1 = _uniform(f_dw_base0 + 8)

        # Rolling 1-step-ahead weight buffer: 2 tiles x 4 dwords = 8 VGPRs!
        w_buf = fx.make_rmem_tensor(8, fx.Int32)

        def fetch_w_pair(g_val, sub_val: int):
            w_soff = _uniform(g_val * _CODE_BYTES + sub_val * 1024)
            v0 = _load(wp, w_voff0, width=4, hint=hint, soffset=w_soff)
            v1 = _load(wp, w_voff1, width=4, hint=hint, soffset=w_soff)
            for e in range_constexpr(4):
                w_buf[e] = v0[e]
                w_buf[4 + e] = v1[e]

        zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)
        part = fx.make_rmem_tensor(16, fx.Float32)
        if const_expr(HAS_TOTAL):
            total = fx.make_rmem_tensor(16, fx.Float32)
            total.fill(0)

        fetch_w_pair(g_start, 0)
        fx.rocdl.sched_barrier(0)

        for seg_i in range(SEGS):
            seg_abs = _uniform(seg_i)
            part.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_abs * SEG + step)
                g_nxt = _uniform((g_val + 1 < g_end).select(g_val + 1, g_start))

                acc_hi0 = zero_v8
                acc_lo0 = zero_v8
                acc_hi1 = zero_v8
                acc_lo1 = zero_v8
                sx_raw = None
                f0 = f1 = None

                for sub_i in range_constexpr(4):
                    w_cur = [fx.Int32(w_buf[e]) for e in range_constexpr(8)]
                    x_soff = _uniform(g_val * GROUP + sub_i * 64)
                    xv0 = _load(xp, x_voff, width=4, soffset=x_soff)
                    xv1 = _load(xp, x_voff, width=4, soffset=_uniform(x_soff + 16))
                    if const_expr(sub_i == 3):
                        # Issue sx + SMEM factors BEFORE fetch_w_pair(g_nxt, 0) -> 0
                        # lc0!
                        sx_raw = _load(
                            sp, sx_voff, width=1, soffset=_uniform(g_val * 4)
                        )
                        g_fdw = _uniform(g_val * 16)
                        fdw0 = _uniform(f_dw_base0 + g_fdw)
                        fdw1 = _uniform(f_dw_base1 + g_fdw)
                        f0 = (
                            _sload4(fp, fdw0),
                            _sload4(fp, _uniform(fdw0 + 4)),
                            _sload4(zp, fdw0),
                            _sload4(zp, _uniform(fdw0 + 4)),
                        )
                        f1 = (
                            _sload4(fp, fdw1),
                            _sload4(fp, _uniform(fdw1 + 4)),
                            _sload4(zp, fdw1),
                            _sload4(zp, _uniform(fdw1 + 4)),
                        )
                        fx.rocdl.sched_barrier(0)
                        fetch_w_pair(g_nxt, 0)
                    else:
                        fx.rocdl.sched_barrier(0)
                        fetch_w_pair(g_val, sub_i + 1)
                    fx.rocdl.sched_barrier(0)

                    hi0, lo0 = _nibbles([fx.Int32(xv0[e]) for e in range_constexpr(4)])
                    acc_hi0 = _wmma_iu4_ab([w_cur[0], w_cur[1]], hi0, acc_hi0, True)
                    acc_lo0 = _wmma_iu4_ab([w_cur[0], w_cur[1]], lo0, acc_lo0, False)
                    acc_hi1 = _wmma_iu4_ab([w_cur[4], w_cur[5]], hi0, acc_hi1, True)
                    acc_lo1 = _wmma_iu4_ab([w_cur[4], w_cur[5]], lo0, acc_lo1, False)
                    fx.rocdl.sched_barrier(0)

                    hi1, lo1 = _nibbles([fx.Int32(xv1[e]) for e in range_constexpr(4)])
                    acc_hi0 = _wmma_iu4_ab([w_cur[2], w_cur[3]], hi1, acc_hi0, True)
                    acc_lo0 = _wmma_iu4_ab([w_cur[2], w_cur[3]], lo1, acc_lo0, False)
                    acc_hi1 = _wmma_iu4_ab([w_cur[6], w_cur[7]], hi1, acc_hi1, True)
                    acc_lo1 = _wmma_iu4_ab([w_cur[6], w_cur[7]], lo1, acc_lo1, False)
                    fx.rocdl.sched_barrier(0)

                is_h0 = (_lane_id() >> 4) == 0
                sx_f = fx.Int32(sx_raw).to(fx.Float32)
                for jt, (ah, al, f_tup) in enumerate(
                    ((acc_hi0, acc_lo0, f0), (acc_hi1, acc_lo1, f1))
                ):
                    ws_lo, ws_hi, off_lo, off_hi = f_tup
                    for e in range_constexpr(4):
                        ww = is_h0.select(ws_lo[e], ws_hi[e])
                        ow = is_h0.select(off_lo[e], off_hi[e])
                        w0, w1 = _unpack_f16_pair(ww)
                        o0, o1 = _unpack_f16_pair(ow)
                        i0, i1 = 2 * e, 2 * e + 1
                        d0 = ((fx.Int32(ah[i0]) << 4) + fx.Int32(al[i0])).to(fx.Float32)
                        d1 = ((fx.Int32(ah[i1]) << 4) + fx.Int32(al[i1])).to(fx.Float32)
                        v0_f = _fma(o0, sx_f, d0)
                        v1_f = _fma(o1, sx_f, d1)
                        part[jt * 8 + i0] = _fma(w0, v0_f, part[jt * 8 + i0])
                        part[jt * 8 + i1] = _fma(w1, v1_f, part[jt * 8 + i1])

            if const_expr(HAS_TOTAL):
                for e in range_constexpr(16):
                    total[e] = fx.Float32(total[e]) + fx.Float32(part[e])

        ep_lane = _lane_id()
        ep_pos = ep_lane & 15
        ep_half = ep_lane >> 4
        n_dw = fx.Int64(n // 2)

        src = total if const_expr(HAS_TOTAL) else part
        if (ep_pos < m) & strip_ok:
            scale = fx.Float32(xs[ep_pos])
            row_dw = fx.Int64(ep_pos) * n_dw
            for jt in range_constexpr(2):
                col0 = (strip_idx * 2 + jt) * 16 + ep_half * 8
                words = []
                for e in range_constexpr(4):
                    v0_f = fx.Float32(src[jt * 8 + 2 * e])
                    v1_f = fx.Float32(src[jt * 8 + 2 * e + 1])
                    if const_expr(not HAS_TOTAL):
                        v0_f = fx.Float32(0.0) + v0_f
                        v1_f = fx.Float32(0.0) + v1_f
                    words.append(_bf16_pair(v0_f * scale, v1_f * scale))
                fx.ptr_store(
                    fx.Vector.from_elements(words, fx.Int32),
                    op + (row_dw + fx.Int64(col0 // 2)),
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
        glimmer_v4_m16_reg(qx, xs, sx, qw, ws, off, out, m, n).launch(
            grid=(grid_n,), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, launch)
