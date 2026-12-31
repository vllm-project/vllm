# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
    _barrier,
    _bf16_pair,
    _buffers,
    _code_offset,
    _f16_to_f32,
    _factor_offset,
    _fma,
    _lane_id,
    _load,
    _load_f16_raw,
    _nibbles,
    _uniform,
    _w4a8_args,
    _wmma_iu4_ab,
    _wmma_iu8,
)
from ..types import GROUP, WeightLdsConfig, segment_groups


@functools.cache
def _build_weight_lds(_device, K: int, cfg: WeightLdsConfig):
    """Zero-scratch A-direct (weights-only LDS) W4A8 GEMM for RDNA 4 (gfx1201).

    Design inspired by TensorFold's Apache-2.0 RDNA 4 A-direct prefill and
    CU-matched tiling kernels (weights-only double-buffered LDS, A/B-swapped
    `v_wmma_i32_16x16x16_iu8`, `mbcnt_lo` lane re-materialization, and
    `BN=112`/`144` exact-CU-fill tiles), implemented natively in FlyDSL for
    vLLM's exact `GROUP=256` `pack()` layout and segmented FP32 reduction order
    with zero weight repacking and bit-exact parity (`diff_elems == 0`).

    Key microarchitectural properties:
    - Activations (`qx`) stream directly from global/L1 into wave registers
      (`buffer_load_b64` ping-pong for `iu8`, `buffer_load_b128` for `iu4`);
      ONLY weights (and 4*BN bytes of per-group `ws`/`off`) occupy LDS
      (`14.4-19.0 KiB` for `k_stage=64`, eliminating `_build_staged`'s 64 KiB
      LDS cap and 256-VGPR / 664-B scratch spill).
    - A/B-swapped WMMA (`wmma(W, X, acc)`) maps each lane to 1 row x 8
      contiguous outputs: `sx` requires only `TM` scalar loads per group,
      `ws`/`off` load in vectorized 128-bit LDS chunks (`v_fma_mix_f32`), and
      the epilogue writes coalesced 16-byte `global_store_b128` (8 BF16s).
    - 512-byte-strided (`stride64`) LDS panel layout + unconditional clamped
      weight prefetch keep `wfetch` at the tail of `gfx1201`'s `loadcnt` FIFO
      (`s_wait_loadcnt >= 1` across WMMAs and dequant) with 0 spills and
      <=119 VGPRs (`12` w/SIMD) on `128x128`/`256x128_32w`/`128x112` and
      <=94 VGPRs (`16` w/SIMD) on `96x144`/`128x144`.
    """
    bm, bn = cfg.bm, cfg.bn
    waves_m, waves_n = cfg.waves_m, cfg.waves_n
    k_stage, mode, group_n = cfg.k_stage, cfg.mode, cfg.group_n
    db_b, hint = cfg.db_b, cfg.hint

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    BN_TILES = bn // 16
    assert bn % 16 == 0 and bm % (16 * waves_m) == 0
    TM = bm // (16 * waves_m)
    TN = (BN_TILES + waves_n - 1) // waves_n
    EVEN_WN = BN_TILES % waves_n == 0
    assert bn <= THREADS

    IS_IU8 = mode == "iu8"
    assert mode in ("iu8", "iu4") and k_stage in (64, 128)
    K_UNIT = 32 if IS_IU8 else 64
    STAGES_PER_G = GROUP // k_stage
    K_STEPS = k_stage // K_UNIT
    assert STAGES_PER_G >= 2 and STAGES_PER_G % 2 == 0

    B_UNITS = K_STEPS * BN_TILES
    # 128 dwords (512 bytes) per [k_step, tile] panel in both modes:
    # - iu8: t=0 at [0..63] (lane*2), t=1 at [64..127] (64 + lane*2) -> every
    #   (k_step, tile) and p0/p1 offset is a multiple of 512 B (stride64).
    # - iu4: [k64, tile, lane] of v4i32 (128 dwords -> ds_load_b128).
    STAGE_DW = B_UNITS * 128
    B_PER_WAVE = (B_UNITS + WAVES - 1) // WAVES
    B_EXACT = B_UNITS == B_PER_WAVE * WAVES
    DW_PER_UNIT = 2 if IS_IU8 else 4
    HOLD_DW = B_PER_WAVE * DW_PER_UNIT
    CELLS = TM * TN * 8
    F_WAVES = (bn + 31) // 32
    F_EXACT = bn % 32 == 0

    @fx.struct
    class Smem:
        p0: fx.Array[fx.Int32, STAGE_DW, 16]
        p1: fx.Array[fx.Int32, STAGE_DW, 16]
        ws: fx.Array[fx.Float16, bn, 16]
        off: fx.Array[fx.Float16, bn, 16]

    kname = (
        f"gfx12_w4a8_weight_lds_{mode}_k{K}_{bm}x{bn}_w{waves_m}x{waves_n}"
        f"_ks{k_stage}_gn{group_n}_{'db' if db_b else 'sb'}_h{hint}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def gfx12_w4a8_weight_lds(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        op = fx.get_iter(out)
        lds = fx.SharedAllocator().allocate(Smem).peek()
        panels = (lds.p0.ptr, lds.p1.ptr)
        ws_ptr, off_ptr = lds.ws.ptr, lds.off.ptr

        tid = fx.thread_idx.x
        wave = _uniform(tid // 32)
        lane = tid % 32
        pos, half = lane % 16, lane // 16

        pid = _uniform(fx.block_idx.x)
        if const_expr(group_n > 1):
            strip_size = _uniform(grid_m * group_n)
            strip = _uniform(pid // strip_size)
            first_n = _uniform(strip * group_n)
            rem_n_blk = _uniform(grid_n - first_n)
            gsz_n = _uniform((rem_n_blk < group_n).select(rem_n_blk, fx.Int32(group_n)))
            in_strip = _uniform(pid % strip_size)
            m_block = _uniform(in_strip // gsz_n)
            n_block = _uniform(first_n + in_strip % gsz_n)
        else:
            m_block = _uniform(pid % grid_m)
            n_block = _uniform(pid // grid_m)

        row0 = _uniform(m_block * bm)
        tile0 = _uniform(n_block * BN_TILES)
        n_tiles = _uniform(n // 16)
        wm = _uniform(wave // waves_n)
        wn = _uniform(wave % waves_n)
        band0 = _uniform(wm * TM)
        wtile0 = _uniform(wn * TN)

        def clamp_m(r):
            return (r < m).select(r, fx.Int32(0))

        def clamp_t(t):
            return (t < n_tiles).select(t, fx.Int32(0))

        # Direct global offsets for activations A (qx). sx and ws/off offsets
        # are computed lazily once per K=256 group to keep VGPRs minimal.
        x_voffs = []
        for b in range_constexpr(TM):
            r = clamp_m(row0 + (band0 + b) * 16 + pos)
            x_voffs.append(r * K + half * 16)

        # Weight staging offsets (weights-only in LDS).
        w_voffs, w_lds_offs = [], []
        for c in range_constexpr(B_PER_WAVE):
            u = _uniform(wave * B_PER_WAVE + c) if const_expr(B_PER_WAVE > 1) else wave
            u_safe = _uniform((u < B_UNITS).select(u, fx.Int32(0)))
            u_k = _uniform(u_safe // BN_TILES)
            u_t = _uniform(u_safe % BN_TILES)
            t = clamp_t(tile0 + u_t)
            blk = u_k if const_expr(IS_IU8) else u_k * 2
            w_voffs.append(_code_offset(t, K, blk, pos) + half * 8)
            if const_expr(IS_IU8):
                w_lds_offs.append(u_safe * 128 + lane * 2)
            else:
                w_lds_offs.append(u_safe * 128 + lane * 4)

        if const_expr(IS_IU8):
            w_rd_base_t0 = wtile0 * 128 + lane * 2
            w_rd_base_t1 = w_rd_base_t0 + 64
        else:
            w_rd_base = wtile0 * 128 + lane * 4

        f_wave_ok = wave < F_WAVES
        hold = fx.make_rmem_tensor(HOLD_DW, fx.Int32)

        def _wfetch_unit(hold, idx: int, b_soff):
            v0 = _load(wp, w_voffs[idx], width=2, hint=hint, soffset=b_soff)
            if const_expr(IS_IU8):
                hold[idx * 2 + 0] = v0[0]
                hold[idx * 2 + 1] = v0[1]
            else:
                v1 = _load(wp, w_voffs[idx] + 512, width=2, hint=hint, soffset=b_soff)
                hold[idx * 4 + 0] = v0[0]
                hold[idx * 4 + 1] = v0[1]
                hold[idx * 4 + 2] = v1[0]
                hold[idx * 4 + 3] = v1[1]

        def wfetch(hold, g, s_idx: int):
            b_soff = _uniform(
                g * _CODE_BYTES + s_idx * (K_STEPS * (512 if IS_IU8 else 1024))
            )
            for c in range_constexpr(B_PER_WAVE):
                if const_expr(B_EXACT):
                    _wfetch_unit(hold, c, b_soff)
                else:
                    u = (
                        _uniform(wave * B_PER_WAVE + c)
                        if const_expr(B_PER_WAVE > 1)
                        else wave
                    )
                    if u < B_UNITS:
                        _wfetch_unit(hold, c, b_soff)

        def wstore(hold, buf_idx: int):
            p = panels[buf_idx]
            for c in range_constexpr(B_PER_WAVE):
                if const_expr(IS_IU8):
                    w0 = fx.Int32(hold[c * 2 + 0])
                    w1 = fx.Int32(hold[c * 2 + 1])
                    v_t0 = fx.Vector.from_elements(
                        [w0 & _LOW, (w0 >> 4) & _LOW], fx.Int32
                    )
                    v_t1 = fx.Vector.from_elements(
                        [w1 & _LOW, (w1 >> 4) & _LOW], fx.Int32
                    )
                    if const_expr(B_EXACT):
                        fx.ptr_store(v_t0, p + w_lds_offs[c])
                        fx.ptr_store(v_t1, p + (w_lds_offs[c] + 64))
                    else:
                        u = (
                            _uniform(wave * B_PER_WAVE + c)
                            if const_expr(B_PER_WAVE > 1)
                            else wave
                        )
                        if u < B_UNITS:
                            fx.ptr_store(v_t0, p + w_lds_offs[c])
                            fx.ptr_store(v_t1, p + (w_lds_offs[c] + 64))
                else:
                    words = [fx.Int32(hold[c * 4 + i]) for i in range_constexpr(4)]
                    vec = fx.Vector.from_elements(words, fx.Int32)
                    if const_expr(B_EXACT):
                        fx.ptr_store(vec, p + w_lds_offs[c])
                    else:
                        u = (
                            _uniform(wave * B_PER_WAVE + c)
                            if const_expr(B_PER_WAVE > 1)
                            else wave
                        )
                        if u < B_UNITS:
                            fx.ptr_store(vec, p + w_lds_offs[c])

        v2i32 = fx.Vector.make_type(2, fx.Int32)
        v4i32 = fx.Vector.make_type(4, fx.Int32)
        zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)

        def _load_factors_raw(g):
            ws_raw = fx.Float16(0.0)
            off_raw = fx.Float16(0.0)
            f_tid = wave * 32 + _lane_id()
            f_ok = (f_tid < bn) if const_expr(not F_EXACT) else f_wave_ok
            f_tid0 = f_ok.select(f_tid, fx.Int32(0))
            f_tile = clamp_t(tile0 + f_tid0 // 16)
            f_voff = _factor_offset(f_tile, G, f_tid0 % 16)
            f_soff = _uniform(g * _FACTOR_BYTES)
            if f_ok:
                ws_raw = _load_f16_raw(fp, f_voff, f_soff)
                off_raw = _load_f16_raw(zp, f_voff, f_soff)
            return ws_raw, off_raw

        def _store_factors_lds(ws_raw, off_raw):
            f_tid = wave * 32 + _lane_id()
            f_ok = (f_tid < bn) if const_expr(not F_EXACT) else f_wave_ok
            if f_ok:
                fx.ptr_store(ws_raw, ws_ptr + f_tid)
                fx.ptr_store(off_raw, off_ptr + f_tid)

        def _load_sx_raw(g):
            sx_pos = _lane_id() % 16
            sx_soff = _uniform(g * 4)
            return [
                _load(
                    sp,
                    clamp_m(row0 + (band0 + b) * 16 + sx_pos) * (G * 4),
                    width=1,
                    soffset=sx_soff,
                )
                for b in range_constexpr(TM)
            ]

        def _issue_wfetch_next(hold, g, g_nxt, s_idx: int):
            if const_expr(s_idx + 2 < STAGES_PER_G):
                wfetch(hold, g, s_idx + 2)
            elif const_expr(s_idx + 2 == STAGES_PER_G):
                wfetch(hold, g_nxt, 0)
            else:
                wfetch(hold, g_nxt, 1)

        def _load_x_k_iu8(g, s_idx: int, k: int):
            # Two independent v2i32 loads (t=0, t=1) so t=0's 2*TM VGPRs are
            # reclaimed immediately after t=0 WMMAs before next K=32 prefetch.
            soff0 = _uniform(g * GROUP + s_idx * k_stage + k * 32)
            soff1 = _uniform(g * GROUP + s_idx * k_stage + k * 32 + 8)
            x_t0 = [
                _load(xp, x_voffs[b], width=2, soffset=soff0)
                for b in range_constexpr(TM)
            ]
            x_t1 = [
                _load(xp, x_voffs[b], width=2, soffset=soff1)
                for b in range_constexpr(TM)
            ]
            return x_t0, x_t1

        def _load_b_one_iu8(p, rd_base, k_off: int, j: int, t: int):
            if const_expr(EVEN_WN or j < TN - 1):
                return fx.ptr_load(p + (rd_base + k_off + j * 128), result_type=v2i32)
            tl = _uniform(wtile0 + j)
            tl_s = _uniform((tl < BN_TILES).select(tl, fx.Int32(0)))
            return fx.ptr_load(
                p + (tl_s * 128 + lane * 2 + (k_off + (64 if t else 0))),
                result_type=v2i32,
            )

        def _wmma_pair_iu8(b_pair, x_slice, j0: int, count: int, acc):
            for b in range_constexpr(TM):
                xv = x_slice[b]
                x2 = [fx.Int32(xv[0]), fx.Int32(xv[1])]
                for ji in range_constexpr(count):
                    j = j0 + ji
                    c = b * TN + j
                    bv = b_pair[ji]
                    acc[c] = _wmma_iu8(
                        [fx.Int32(bv[0]), fx.Int32(bv[1])], x2, acc[c], False, True
                    )
            return acc

        def _wmma_t_slice_iu8(p, x_slice, k_off: int, t: int, acc):
            rd_base = w_rd_base_t0 if const_expr(t == 0) else w_rd_base_t1
            if const_expr(db_b and TN >= 3):
                b_cur = [
                    _load_b_one_iu8(p, rd_base, k_off, j, t)
                    for j in range_constexpr(0, min(2, TN))
                ]
                for j0 in range_constexpr(0, TN, 2):
                    j_end = min(j0 + 2, TN)
                    b_nxt = None
                    if const_expr(j0 + 2 < TN):
                        b_nxt = [
                            _load_b_one_iu8(p, rd_base, k_off, j, t)
                            for j in range_constexpr(j0 + 2, min(j0 + 4, TN))
                        ]
                    acc = _wmma_pair_iu8(b_cur, x_slice, j0, j_end - j0, acc)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(j0 + 2 < TN):
                        b_cur = b_nxt
            else:
                for j0 in range_constexpr(0, TN, 2):
                    j_end = min(j0 + 2, TN)
                    b_pair = [
                        _load_b_one_iu8(p, rd_base, k_off, j, t)
                        for j in range_constexpr(j0, j_end)
                    ]
                    acc = _wmma_pair_iu8(b_pair, x_slice, j0, j_end - j0, acc)
                    fx.rocdl.sched_barrier(0)
            return acc

        def run_stage_iu8(hold, g, g_nxt, s_idx: int, cur_buf: int, nxt_buf: int, acc):
            p = panels[cur_buf]
            is_first = s_idx == 0
            is_last = s_idx == STAGES_PER_G - 1

            # Commit older wfetch(st+1) -> p[nxt_buf] first so unpacked VGPRs
            # die before rx / wfetch(st+2) allocate.
            wstore(hold, nxt_buf)

            rx_t0, rx_t1 = _load_x_k_iu8(g, s_idx, 0)
            ws_raw, off_raw = (
                _load_factors_raw(g)
                if const_expr(is_first)
                else (fx.Float16(0.0), fx.Float16(0.0))
            )

            fx.rocdl.sched_barrier(0)
            sx_raw = None

            for k in range_constexpr(K_STEPS):
                k_off = k * BN_TILES * 128
                acc = _wmma_t_slice_iu8(p, rx_t0, k_off, 0, acc)

                nxt_t0, nxt_t1 = None, None
                if const_expr(k + 1 < K_STEPS):
                    nxt_t0, nxt_t1 = _load_x_k_iu8(g, s_idx, k + 1)
                if const_expr(k == K_STEPS - 2):
                    if const_expr(is_last):
                        sx_raw = _load_sx_raw(g)
                    _issue_wfetch_next(hold, g, g_nxt, s_idx)
                    fx.rocdl.sched_barrier(0)

                acc = _wmma_t_slice_iu8(p, rx_t1, k_off, 1, acc)
                if const_expr(k + 1 < K_STEPS):
                    rx_t0, rx_t1 = nxt_t0, nxt_t1

            if const_expr(is_first):
                _store_factors_lds(ws_raw, off_raw)
            return acc, sx_raw

        def load_x_stage_iu4(g, s_idx: int):
            rx = []
            for k in range_constexpr(K_STEPS):
                s0 = _uniform(g * GROUP + s_idx * k_stage + k * 64)
                s1 = _uniform(g * GROUP + s_idx * k_stage + k * 64 + 32)
                r0 = [
                    _load(xp, x_voffs[b], width=4, soffset=s0)
                    for b in range_constexpr(TM)
                ]
                r1 = [
                    _load(xp, x_voffs[b], width=4, soffset=s1)
                    for b in range_constexpr(TM)
                ]
                rx.append((r0, r1))
            return rx

        def compute_iu4(buf_idx: int, rx, acc_hi, acc_lo):
            p = panels[buf_idx]
            for k in range_constexpr(K_STEPS):
                k_off = k * BN_TILES * 128
                r0, r1 = rx[k]
                p0 = [
                    _nibbles([fx.Int32(r0[b][i]) for i in range_constexpr(4)])
                    for b in range_constexpr(TM)
                ]
                p1 = [
                    _nibbles([fx.Int32(r1[b][i]) for i in range_constexpr(4)])
                    for b in range_constexpr(TM)
                ]
                for j in range_constexpr(TN):
                    if const_expr(EVEN_WN or j < TN - 1):
                        bw = fx.ptr_load(
                            p + (w_rd_base + k_off + j * 128), result_type=v4i32
                        )
                    else:
                        tl = _uniform(wtile0 + j)
                        tl_s = _uniform((tl < BN_TILES).select(tl, fx.Int32(0)))
                        bw = fx.ptr_load(
                            p + (tl_s * 128 + lane * 4 + k_off), result_type=v4i32
                        )
                    b0 = [fx.Int32(bw[0]), fx.Int32(bw[1])]
                    b1 = [fx.Int32(bw[2]), fx.Int32(bw[3])]
                    for b in range_constexpr(TM):
                        c = b * TN + j
                        acc_hi[c] = _wmma_iu4_ab(b0, p0[b][0], acc_hi[c], True)
                        acc_lo[c] = _wmma_iu4_ab(b0, p0[b][1], acc_lo[c], False)
                        acc_hi[c] = _wmma_iu4_ab(b1, p1[b][0], acc_hi[c], True)
                        acc_lo[c] = _wmma_iu4_ab(b1, p1[b][1], acc_lo[c], False)
                    fx.rocdl.sched_barrier(0)
            return acc_hi, acc_lo

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(CELLS, fx.Float32)
        total.fill(0)

        # Prologue: fill p0 with (g=0, s=0), then prefetch (g=0, s=1) into hold.
        wfetch(hold, fx.Int32(0), 0)
        wstore(hold, 0)
        _barrier()
        wfetch(hold, fx.Int32(0), 1)

        for seg in range(SEGS):
            part.fill(0)
            for step in range(SEG):
                g = _uniform(seg * SEG + step)
                # Clamped next-group index keeps wfetch 100% unconditional so
                # LLVM keeps loadcnt >= 1 across WMMAs and dequant.
                g_nxt = _uniform((g + 1 < G).select(g + 1, fx.Int32(0)))
                if const_expr(IS_IU8):
                    acc = [zero_v8] * (TM * TN)
                else:
                    acc_hi = [zero_v8] * (TM * TN)
                    acc_lo = [zero_v8] * (TM * TN)

                for s_idx in range_constexpr(STAGES_PER_G):
                    cur_buf = s_idx % 2
                    nxt_buf = 1 - cur_buf
                    is_first = s_idx == 0
                    is_last = s_idx == STAGES_PER_G - 1

                    if const_expr(IS_IU8):
                        acc, sx_raw = run_stage_iu8(
                            hold, g, g_nxt, s_idx, cur_buf, nxt_buf, acc
                        )
                    else:
                        wstore(hold, nxt_buf)
                        rx = load_x_stage_iu4(g, s_idx)
                        ws_raw, off_raw = (
                            _load_factors_raw(g)
                            if const_expr(is_first)
                            else (fx.Float16(0.0), fx.Float16(0.0))
                        )
                        if const_expr(is_last):
                            sx_raw = _load_sx_raw(g)
                        _issue_wfetch_next(hold, g, g_nxt, s_idx)
                        fx.rocdl.sched_barrier(0)
                        acc_hi, acc_lo = compute_iu4(cur_buf, rx, acc_hi, acc_lo)
                        fx.rocdl.sched_barrier(0)
                        if const_expr(is_first):
                            _store_factors_lds(ws_raw, off_raw)

                    # Exact per-group FP32 reduction in the last stage of group g.
                    if const_expr(is_last):
                        dq_half = _lane_id() // 16
                        f_rd_base = wtile0 * 16 + dq_half * 8
                        sx_f = [sx_raw[b].to(fx.Float32) for b in range_constexpr(TM)]
                        for j in range_constexpr(TN):
                            if const_expr(EVEN_WN or j < TN - 1):
                                f_base_j = f_rd_base + j * 16
                            else:
                                tl = _uniform(wtile0 + j)
                                tl_s = _uniform((tl < BN_TILES).select(tl, fx.Int32(0)))
                                f_base_j = tl_s * 16 + dq_half * 8
                            ws_v = [
                                _f16_to_f32(
                                    fx.ptr_load(
                                        ws_ptr + (f_base_j + i), result_type=fx.Float16
                                    )
                                )
                                for i in range_constexpr(8)
                            ]
                            off_v = [
                                _f16_to_f32(
                                    fx.ptr_load(
                                        off_ptr + (f_base_j + i), result_type=fx.Float16
                                    )
                                )
                                for i in range_constexpr(8)
                            ]
                            for b in range_constexpr(TM):
                                c = b * TN + j
                                s_b = sx_f[b]
                                for i in range_constexpr(8):
                                    if const_expr(IS_IU8):
                                        dot = fx.Int32(acc[c][i]).to(fx.Float32)
                                    else:
                                        dot = (
                                            (fx.Int32(acc_hi[c][i]) << 4)
                                            + fx.Int32(acc_lo[c][i])
                                        ).to(fx.Float32)
                                    val = _fma(off_v[i], s_b, dot)
                                    part[c * 8 + i] = _fma(
                                        ws_v[i], val, part[c * 8 + i]
                                    )
                            fx.rocdl.sched_barrier(0)
                    _barrier()

            for c in range_constexpr(CELLS):
                total[c] = fx.Float32(total[c]) + fx.Float32(part[c])

        # Coalesced 16-byte (8 BF16) epilogue stores; re-materialize lane via
        # mbcnt_lo so prologue row/half VGPRs do not cross the K-loop.
        ep_lane = _lane_id()
        ep_pos, ep_half = ep_lane % 16, ep_lane // 16
        n_i32 = fx.Int64(n // 2)
        for b in range_constexpr(TM):
            row = row0 + (band0 + b) * 16 + ep_pos
            if row < m:
                scale = fx.Float32(xs[row])
                row_off = fx.Int64(row) * n_i32
                for j in range_constexpr(TN):
                    tl = _uniform(wtile0 + j)
                    col0 = (tile0 + tl) * 16 + ep_half * 8
                    col_ok = (
                        (col0 < n)
                        if const_expr(EVEN_WN or j < TN - 1)
                        else ((tl < BN_TILES) & (col0 < n))
                    )
                    if col_ok:
                        c = b * TN + j
                        words = [
                            _bf16_pair(
                                fx.Float32(total[c * 8 + 2 * e]) * scale,
                                fx.Float32(total[c * 8 + 2 * e + 1]) * scale,
                            )
                            for e in range_constexpr(4)
                        ]
                        fx.ptr_store(
                            fx.Vector.from_elements(words, fx.Int32),
                            op + (row_off + fx.Int64(col0 // 2)),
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
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        stream: fx.Stream,
    ):
        gfx12_w4a8_weight_lds(
            qx, xs, sx, qw, ws, off, out, m, n, grid_m, grid_n
        ).launch(grid=(grid_m * grid_n,), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, launch)


def w4a8_weight_lds(qx, xs, sx, qw, ws, off, out, cfg: WeightLdsConfig):
    (m, k), n = qx.shape, ws.shape[0]
    launch = _build_weight_lds(qx.device, k, cfg)
    launch(
        *_w4a8_args(qx, xs, sx, qw, ws, off, out.view(torch.int32)),
        -(-m // cfg.bm),
        -(-n // cfg.bn),
        torch.cuda.current_stream(qx.device),
    )
