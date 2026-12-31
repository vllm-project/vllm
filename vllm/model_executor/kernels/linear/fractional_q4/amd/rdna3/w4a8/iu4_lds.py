# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections.abc import Callable

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr

from ...types import GROUP as GROUP
from .panel_ops import (
    _at,
    _base,
    _buf_load_v4,
    _buf_rsrc,
    _extra_smem_bytes,
    _f32,
    _fma,
    _gep,
    _lds_barrier,
    _load,
    _load_v4_list,
    _min_u32,
    _raw,
    _run_panel,
    _save_v4_list,
    _seg_parts_for_n,
    _segment_ends,
    _stream,
    _ty,
    _uniform,
    _vec,
    _zeros_v8_i32,
)
from .planes import planes

_MAGIC = 12582912.0
_MAGIC_BITS = 0x4B400000

_builders: dict[tuple, tuple[Callable, int]] = {}


def _gep64(ptr, byte_off_i64):
    flags = llvm.GEPNoWrapFlags.none
    if isinstance(byte_off_i64, int):
        return llvm.getelementptr(ptr.type, ptr, [], [byte_off_i64], _ty("i8"), flags)
    return llvm.getelementptr(
        ptr.type, ptr, [_raw(byte_off_i64)], [-(2**31)], _ty("i8"), flags
    )


def _buf_load_f16(rsrc, voffset, soffset, hint: int = 0):
    return llvm.call_intrinsic(
        _ty("f16"),
        "llvm.amdgcn.raw.ptr.buffer.load.f16",
        [rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(hint))],
        [],
        [],
    )


def _wmma_iu4(a, b, acc, signed_a: bool):
    """GFX11 native 16x16x16 IU4 WMMA (0 weight unpack, 0 permlanex16!)."""
    return fx.rocdl.wmma_i32_16x16x16_iu4_(
        _vec(8, "i32"), a, b, acc, sign_a=signed_a, sign_b=False, clamp=False
    )


def _pair_v2(v4, idx: int):
    return llvm.shufflevector(_vec(2, "i32"), v4, v4, [2 * idx, 2 * idx + 1])


def _build_iu4_lds(
    k: int,
    bm: int,
    bn: int,
    waves_m: int,
    waves_n: int,
    seg_parts: int,
    both_planes: bool,
    group_n: int,
    w_hint: int,
) -> tuple[Callable, int]:
    """2D wave-tiled double-buffered A+B LDS `v_wmma_i32_16x16x16_iu4` W4A8.

    - Consumes `(qp, sf)` from `planes` + raw `pack()` `(qw, ws,
    off)`.
    - Zero weight unpack, zero `permlanex16`, zero `s_load_b256`, zero K-loop
    `vmcnt(0)`.
    - 0-bank-conflict `ds_store_b128` / broadcast `ds_load_b128` for both `A` and `B`.
    - ROCm/plasm PR #144 N-panel MALL swizzle (`group_n`) keeps each `~1.7-3.4 MB`
      weight panel hot in Strix Halo's 32 MB MALL across ALL M-blocks.
    """
    key = (
        "iu4_lds",
        k,
        bm,
        bn,
        waves_m,
        waves_n,
        seg_parts,
        both_planes,
        group_n,
        w_hint,
    )
    if key in _builders:
        return _builders[key]

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    TM = bm // (16 * waves_m)
    TN = bn // (16 * waves_n)
    CELLS = TM * TN * 8
    N_A_TILES = bm // 16
    N_B_TILES = bn // 16

    # K_STAGE = 64 (= 2 K32 blocks = 4 K16 steps).
    # Each 16-row tile x 2 K32 blocks = 32 uint4 chunks (512 B) per plane.
    A_CHUNKS_1P = N_A_TILES * 32
    A_CHUNKS = (2 * A_CHUNKS_1P) if both_planes else A_CHUNKS_1P
    B_CHUNKS = N_B_TILES * 32
    A_ITERS = (A_CHUNKS + THREADS - 1) // THREADS
    B_ITERS = (B_CHUNKS + THREADS - 1) // THREADS

    A_BUF_BYTES = A_CHUNKS * 16
    B_BUF_BYTES = B_CHUNKS * 16
    STAGE_BYTES = A_BUF_BYTES + B_BUF_BYTES

    # Keep VGPRs <= 124 (12-16 w/SIMD) by parking `total` in LDS when seg_parts > 1 &
    # CELLS >= 32.
    SPILL_TOTAL_LDS = seg_parts > 1 and CELLS >= 32
    TOTAL_LDS_OFF = 2 * STAGE_BYTES
    TOTAL_LDS_BYTES = (WAVES * CELLS * 32 * 4) if SPILL_TOTAL_LDS else 0
    LDS_BYTES = 2 * STAGE_BYTES + TOTAL_LDS_BYTES
    assert LDS_BYTES <= 64 * 1024, f"LDS overflow: {LDS_BYTES}"
    LDS_DW = LDS_BYTES // 4

    kname = (
        f"gfx11_w4a8_iu4_lds_k{k}_bm{bm}_bn{bn}_w{waves_m}x{waves_n}"
        f"_bp{int(both_planes)}_s{seg_parts}_gn{group_n}_h{w_hint}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _rdna3_w4a8_iu4_lds(
        qp: fx.Tensor,
        sf: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
    ):
        u32 = fx.Uint32
        qp_rsrc = _buf_rsrc(qp)
        qw_rsrc = _buf_rsrc(qw)
        sf_base = _base(sf)
        ws_rsrc = _buf_rsrc(ws)
        off_rsrc = _buf_rsrc(off)
        y_base = _base(y)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = u32(_raw(m))
        n_u = u32(_raw(n))
        bm_cnt = u32(_raw(blocks_m))
        bn_cnt = u32(_raw(blocks_n))
        last_tile_m = (m_u + u32(15)) // u32(16) - u32(1)
        max_tiles_n = n_u >> u32(4)

        # ROCm/plasm PR #144 N-panel MALL swizzle:
        # Walk all M-blocks inside each contiguous `group_n`-wide N-panel so
        # weights (~1.7-3.4 MB) stay pinned in the 32 MB MALL across all M.
        blk = u32(fx.block_idx.x)
        gn_u = u32(group_n)
        panel_id = blk // (bm_cnt * gn_u)
        first_n = panel_id * gn_u
        width_n = _min_u32(gn_u, bn_cnt - first_n)
        rem = blk - first_n * bm_cnt
        bn_idx = first_n + rem % width_n
        bm_idx = rem // width_n

        row_tile0 = bm_idx * u32(N_A_TILES)
        col_tile0 = bn_idx * u32(N_B_TILES)

        tid = u32(fx.thread_idx.x)
        lane = tid & u32(31)
        line = lane & u32(15)
        half = lane >> u32(4)
        wave = _uniform(tid >> u32(5))
        wave_m = wave // u32(waves_n)
        wave_n = wave % u32(waves_n)

        # Cooperative A loader coords (`qp` layout: [rt, g, b(0..7), plane(0..1), 16,
        # 16B]).
        a_voffs = []
        a_lds_offs = []
        a_guards = []
        for it in range_constexpr(A_ITERS):
            idx = tid + u32(it * THREADS)
            if const_expr(A_ITERS * THREADS == A_CHUNKS):
                valid = None
                c = idx
            else:
                valid = idx < u32(A_CHUNKS)
                c = _min_u32(idx, u32(A_CHUNKS - 1))
            if const_expr(both_planes):
                # c in 0..(2*N_A_TILES*32 - 1): [plane(0..1), rt_loc, b_loc(0..1),
                # line(0..15)]
                ln = c & u32(15)
                b_loc = (c >> u32(4)) & u32(1)
                rt_pl = c >> u32(5)
                rt_loc = rt_pl % u32(N_A_TILES)
                pl_i = rt_pl // u32(N_A_TILES)
                rt_g = _min_u32(row_tile0 + rt_loc, last_tile_m)
                a_voffs.append(
                    rt_g * u32(16 * k)
                    + b_loc * u32(512)
                    + pl_i * u32(256)
                    + ln * u32(16)
                )
                a_lds_offs.append(
                    (((pl_i * u32(N_A_TILES) + rt_loc) * u32(2) + b_loc) * u32(16) + ln)
                    * u32(16)
                )
            else:
                ln = c & u32(15)
                b_loc = (c >> u32(4)) & u32(1)
                rt_loc = c >> u32(5)
                rt_g = _min_u32(row_tile0 + rt_loc, last_tile_m)
                a_voffs.append(rt_g * u32(16 * k) + b_loc * u32(512) + ln * u32(16))
                a_lds_offs.append(((rt_loc * u32(2) + b_loc) * u32(16) + ln) * u32(16))
            a_guards.append(valid)

        # Cooperative B loader coords (`qw` layout: [strip32, g, b(0..7), sub16, 16,
        # 16B]).
        b_soffs = []
        b_voffs = []
        b_lds_offs = []
        b_guards = []
        for it in range_constexpr(B_ITERS):
            idx = tid + u32(it * THREADS)
            if const_expr(B_ITERS * THREADS == B_CHUNKS):
                valid = None
                c = idx
            else:
                valid = idx < u32(B_CHUNKS)
                c = _min_u32(idx, u32(B_CHUNKS - 1))
            ln = c & u32(15)
            b_loc = (c >> u32(4)) & u32(1)
            ct_loc = c >> u32(5)
            ct_g = _min_u32(col_tile0 + ct_loc, max_tiles_n - u32(1))
            st32 = ct_g >> u32(1)
            sb16 = ct_g & u32(1)
            b_soffs.append(st32 * u32(16 * k) + sb16 * u32(256))
            b_voffs.append(b_loc * u32(512) + ln * u32(16))
            b_lds_offs.append(
                u32(A_BUF_BYTES) + ((ct_loc * u32(2) + b_loc) * u32(16) + ln) * u32(16)
            )
            b_guards.append(valid)

        # Per-wave factor & sf addresses (0 `s_load_b256`!).
        f_voffs = []
        tile_oks = []
        out_tiles = []
        for tn_i in range_constexpr(TN):
            raw_ct = col_tile0 + wave_n * u32(TN) + u32(tn_i)
            tile_oks.append(raw_ct < max_tiles_n)
            safe_ct = _min_u32(raw_ct, max_tiles_n - u32(1))
            out_tiles.append(safe_ct)
            st32 = safe_ct >> u32(1)
            sb16 = safe_ct & u32(1)
            f_voffs.append(st32 * u32(groups * 64) + sb16 * u32(32) + line * u32(2))

        sf_ptrs = []
        for tm_i in range_constexpr(TM):
            rt_g = _min_u32(row_tile0 + wave_m * u32(TM) + u32(tm_i), last_tile_m)
            sf_ptrs.append(
                _gep(sf_base, rt_g * u32((groups + 1) * 64) + half * u32(32))
            )

        # Per-wave LDS read bases (broadcast across half=0/1 -> 0 bank conflicts!).
        a_rd_bases = [
            ((wave_m * u32(TM) + u32(tm_i)) * u32(2) * u32(16) + line) * u32(16)
            for tm_i in range_constexpr(TM)
        ]
        b_rd_bases = [
            u32(A_BUF_BYTES)
            + ((wave_n * u32(TN) + u32(tn_i)) * u32(2) * u32(16) + line) * u32(16)
            for tn_i in range_constexpr(TN)
        ]

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        part.fill(0.0)
        total = fx.make_rmem_tensor(
            CELLS if (len(ends) > 1 and not SPILL_TOTAL_LDS) else 1, fx.Float32
        )
        total.fill(0.0)

        a_qa = fx.make_rmem_tensor(A_ITERS * 4, fx.Int32)
        b_qa = fx.make_rmem_tensor(B_ITERS * 4, fx.Int32)
        a_qb = fx.make_rmem_tensor(A_ITERS * 4, fx.Int32)
        b_qb = fx.make_rmem_tensor(B_ITERS * 4, fx.Int32)

        def fetch_stage(g_u, ks_const: int, pl_const: int):
            a_soff = g_u * u32(4096) + u32(ks_const * 1024 + pl_const * 256)
            b_soff_add = g_u * u32(4096) + u32(ks_const * 1024)
            av = [
                _buf_load_v4(qp_rsrc, a_voffs[it], a_soff, 0)
                for it in range_constexpr(A_ITERS)
            ]
            bv = [
                _buf_load_v4(qw_rsrc, b_voffs[it], b_soffs[it] + b_soff_add, w_hint)
                for it in range_constexpr(B_ITERS)
            ]
            return av, bv

        def commit_stage(slot_const: int, av, bv):
            sb = u32(slot_const * STAGE_BYTES)
            for it in range_constexpr(A_ITERS):
                if a_guards[it] is None:
                    llvm.store(av[it], _gep(lds_ptr, sb + a_lds_offs[it]), alignment=16)
                else:
                    if a_guards[it]:
                        llvm.store(
                            av[it], _gep(lds_ptr, sb + a_lds_offs[it]), alignment=16
                        )
            for it in range_constexpr(B_ITERS):
                if b_guards[it] is None:
                    llvm.store(bv[it], _gep(lds_ptr, sb + b_lds_offs[it]), alignment=16)
                else:
                    if b_guards[it]:
                        llvm.store(
                            bv[it], _gep(lds_ptr, sb + b_lds_offs[it]), alignment=16
                        )

        g_eff = groups
        g_last = u32(g_eff - 1)

        # Prologue: load stage 0 -> LDS[0], issue stage 1 into (a_qa, b_qa).
        av0, bv0 = fetch_stage(u32(0), 0, 0)
        av1, bv1 = fetch_stage(u32(0), 1, 0)
        fx.rocdl.sched_barrier(0)
        commit_stage(0, av0, bv0)
        _save_v4_list(a_qa, 0, av1)
        _save_v4_list(b_qa, 0, bv1)
        _lds_barrier()

        def compute_slot_2p(slot_const: int, acc_hi, acc_lo):
            sb = u32(slot_const * STAGE_BYTES)
            for b_loc in range_constexpr(2):
                b_off = u32(b_loc * 256)
                a_h = [
                    _load(
                        _gep(lds_ptr, sb + a_rd_bases[tm_i] + b_off), _vec(4, "i32"), 16
                    )
                    for tm_i in range_constexpr(TM)
                ]
                a_l = [
                    _load(
                        _gep(
                            lds_ptr,
                            sb + u32(A_CHUNKS_1P * 16) + a_rd_bases[tm_i] + b_off,
                        ),
                        _vec(4, "i32"),
                        16,
                    )
                    for tm_i in range_constexpr(TM)
                ]
                b_v = [
                    _load(
                        _gep(lds_ptr, sb + b_rd_bases[tn_i] + b_off), _vec(4, "i32"), 16
                    )
                    for tn_i in range_constexpr(TN)
                ]
                for t_k16 in range_constexpr(2):
                    for tm_i in range_constexpr(TM):
                        for tn_i in range_constexpr(TN):
                            acc_hi[tm_i][tn_i] = _wmma_iu4(
                                _pair_v2(a_h[tm_i], t_k16),
                                _pair_v2(b_v[tn_i], t_k16),
                                acc_hi[tm_i][tn_i],
                                True,
                            )
                            acc_lo[tm_i][tn_i] = _wmma_iu4(
                                _pair_v2(a_l[tm_i], t_k16),
                                _pair_v2(b_v[tn_i], t_k16),
                                acc_lo[tm_i][tn_i],
                                False,
                            )

        def compute_slot_1p(slot_const: int, signed_a: bool, acc):
            sb = u32(slot_const * STAGE_BYTES)
            for b_loc in range_constexpr(2):
                b_off = u32(b_loc * 256)
                a_v = [
                    _load(
                        _gep(lds_ptr, sb + a_rd_bases[tm_i] + b_off), _vec(4, "i32"), 16
                    )
                    for tm_i in range_constexpr(TM)
                ]
                b_v = [
                    _load(
                        _gep(lds_ptr, sb + b_rd_bases[tn_i] + b_off), _vec(4, "i32"), 16
                    )
                    for tn_i in range_constexpr(TN)
                ]
                for t_k16 in range_constexpr(2):
                    for tm_i in range_constexpr(TM):
                        for tn_i in range_constexpr(TN):
                            acc[tm_i][tn_i] = _wmma_iu4(
                                _pair_v2(a_v[tm_i], t_k16),
                                _pair_v2(b_v[tn_i], t_k16),
                                acc[tm_i][tn_i],
                                signed_a,
                            )

        for step in range(g_eff):
            g_u = u32(_raw(step))
            g_nxt = _min_u32(g_u + u32(1), g_last)

            if const_expr(both_planes):
                acc_hi = [[_zeros_v8_i32() for _ in range(TN)] for _ in range(TM)]
                acc_lo = [[_zeros_v8_i32() for _ in range(TN)] for _ in range(TM)]

                for ks in range_constexpr(4):
                    cur_slot = ks & 1
                    nxt_slot = cur_slot ^ 1
                    a_p_buf = a_qa if cur_slot == 0 else a_qb
                    b_p_buf = b_qa if cur_slot == 0 else b_qb
                    a_n_buf = a_qb if cur_slot == 0 else a_qa
                    b_n_buf = b_qb if cur_slot == 0 else b_qa
                    av_pend = _load_v4_list(a_p_buf, 0, A_ITERS)
                    bv_pend = _load_v4_list(b_p_buf, 0, B_ITERS)
                    if const_expr(ks + 2 < 4):
                        av_new, bv_new = fetch_stage(g_u, ks + 2, 0)
                    else:
                        av_new, bv_new = fetch_stage(g_nxt, ks - 2, 0)
                    fx.rocdl.sched_barrier(0)
                    compute_slot_2p(cur_slot, acc_hi, acc_lo)
                    fx.rocdl.sched_barrier(0)
                    commit_stage(nxt_slot, av_pend, bv_pend)
                    _save_v4_list(a_n_buf, 0, av_new)
                    _save_v4_list(b_n_buf, 0, bv_new)
                    _lds_barrier()
                # Exact dequant: ((acc_hi << 4) + _MAGIC_BITS) + acc_lo -> f32 - _MAGIC.
                ws_f = [
                    _f32(_buf_load_f16(ws_rsrc, f_voffs[tn_i], g_u * u32(64), 0))
                    for tn_i in range_constexpr(TN)
                ]
                of_f = [
                    _f32(_buf_load_f16(off_rsrc, f_voffs[tn_i], g_u * u32(64), 0))
                    for tn_i in range_constexpr(TN)
                ]
                xsums = [
                    [
                        _load(
                            _gep(sf_ptrs[tm_i], g_u * u32(64) + u32(16 * q)),
                            _vec(4, "f32"),
                            16,
                        )
                        for q in range_constexpr(2)
                    ]
                    for tm_i in range_constexpr(TM)
                ]
                for tm_i in range_constexpr(TM):
                    for tn_i in range_constexpr(TN):
                        sc, zo = ws_f[tn_i], of_f[tn_i]
                        for v in range_constexpr(8):
                            hi_v = u32(_at(acc_hi[tm_i][tn_i], v))
                            lo_v = u32(_at(acc_lo[tm_i][tn_i], v))
                            comb = (hi_v << u32(4)) + u32(_MAGIC_BITS) + lo_v
                            dot = fx.Float32(
                                llvm.bitcast(_ty("f32"), _raw(comb))
                            ) - fx.Float32(_MAGIC)
                            sx_v = fx.Float32(_at(xsums[tm_i][v // 4], v % 4))
                            cell = (tm_i * TN + tn_i) * 8 + v
                            part[cell] = _fma(
                                sc, _fma(zo, sx_v, dot), fx.Float32(part[cell])
                            )
            else:
                acc = [[_zeros_v8_i32() for _ in range(TN)] for _ in range(TM)]

                for st in range_constexpr(8):
                    if const_expr(st == 4):
                        for tm_i in range_constexpr(TM):
                            for tn_i in range_constexpr(TN):
                                tmp = llvm.mlir_undef(_vec(8, "i32"))
                                for v in range_constexpr(8):
                                    val = (
                                        u32(_at(acc[tm_i][tn_i], v)) << u32(4)
                                    ) + u32(_MAGIC_BITS)
                                    tmp = llvm.insertelement(
                                        tmp, _raw(val), _raw(fx.Int32(v))
                                    )
                                acc[tm_i][tn_i] = tmp

                    cur_slot = st & 1
                    nxt_slot = cur_slot ^ 1
                    a_p_buf = a_qa if cur_slot == 0 else a_qb
                    b_p_buf = b_qa if cur_slot == 0 else b_qb
                    a_n_buf = a_qb if cur_slot == 0 else a_qa
                    b_n_buf = b_qb if cur_slot == 0 else b_qa
                    av_pend = _load_v4_list(a_p_buf, 0, A_ITERS)
                    bv_pend = _load_v4_list(b_p_buf, 0, B_ITERS)
                    if const_expr(st + 2 < 8):
                        nx_st = st + 2
                        av_new, bv_new = fetch_stage(g_u, nx_st & 3, nx_st >> 2)
                    else:
                        nx_st = st - 6
                        av_new, bv_new = fetch_stage(g_nxt, nx_st & 3, nx_st >> 2)
                    fx.rocdl.sched_barrier(0)
                    compute_slot_1p(cur_slot, st < 4, acc)
                    fx.rocdl.sched_barrier(0)
                    commit_stage(nxt_slot, av_pend, bv_pend)
                    _save_v4_list(a_n_buf, 0, av_new)
                    _save_v4_list(b_n_buf, 0, bv_new)
                    _lds_barrier()
                ws_f = [
                    _f32(_buf_load_f16(ws_rsrc, f_voffs[tn_i], g_u * u32(64), 0))
                    for tn_i in range_constexpr(TN)
                ]
                of_f = [
                    _f32(_buf_load_f16(off_rsrc, f_voffs[tn_i], g_u * u32(64), 0))
                    for tn_i in range_constexpr(TN)
                ]
                xsums = [
                    [
                        _load(
                            _gep(sf_ptrs[tm_i], g_u * u32(64) + u32(16 * q)),
                            _vec(4, "f32"),
                            16,
                        )
                        for q in range_constexpr(2)
                    ]
                    for tm_i in range_constexpr(TM)
                ]
                for tm_i in range_constexpr(TM):
                    for tn_i in range_constexpr(TN):
                        sc, zo = ws_f[tn_i], of_f[tn_i]
                        for v in range_constexpr(8):
                            word = llvm.bitcast(_ty("f32"), _at(acc[tm_i][tn_i], v))
                            dot = fx.Float32(word) - fx.Float32(_MAGIC)
                            sx_v = fx.Float32(_at(xsums[tm_i][v // 4], v % 4))
                            cell = (tm_i * TN + tn_i) * 8 + v
                            part[cell] = _fma(
                                sc, _fma(zo, sx_v, dot), fx.Float32(part[cell])
                            )

            if const_expr(len(ends) > 1):
                if const_expr(SPILL_TOTAL_LDS):
                    t_base = u32(TOTAL_LDS_OFF) + (wave * u32(CELLS * 32) + lane) * u32(
                        4
                    )
                    if g_u == u32(ends[0]):
                        for cell in range_constexpr(CELLS):
                            llvm.store(
                                _raw(fx.Float32(part[cell])),
                                _gep(lds_ptr, t_base + u32(cell * 128)),
                                alignment=4,
                            )
                            part[cell] = fx.Float32(0.0)
                    else:
                        is_end = g_u == u32(ends[1])
                        for e_i in range_constexpr(2, len(ends)):
                            is_end = is_end | (g_u == u32(ends[e_i]))
                        if is_end:
                            for cell in range_constexpr(CELLS):
                                prev = fx.Float32(
                                    _load(
                                        _gep(lds_ptr, t_base + u32(cell * 128)),
                                        _ty("f32"),
                                        4,
                                    )
                                )
                                llvm.store(
                                    _raw(prev + fx.Float32(part[cell])),
                                    _gep(lds_ptr, t_base + u32(cell * 128)),
                                    alignment=4,
                                )
                                part[cell] = fx.Float32(0.0)
                else:
                    if g_u == u32(ends[0]):
                        for cell in range_constexpr(CELLS):
                            total[cell] = fx.Float32(part[cell])
                            part[cell] = fx.Float32(0.0)
                    else:
                        is_end = g_u == u32(ends[1])
                        for e_i in range_constexpr(2, len(ends)):
                            is_end = is_end | (g_u == u32(ends[e_i]))
                        if is_end:
                            for cell in range_constexpr(CELLS):
                                total[cell] = fx.Float32(total[cell]) + fx.Float32(
                                    part[cell]
                                )
                                part[cell] = fx.Float32(0.0)

        # Epilogue: write exact BF16 outputs (100% coalesced across lanes 0..15!).
        if const_expr(len(ends) > 1 and SPILL_TOTAL_LDS):
            t_base = u32(TOTAL_LDS_OFF) + (wave * u32(CELLS * 32) + lane) * u32(4)
        for tm_i in range_constexpr(TM):
            xs_vecs = [
                _load(
                    _gep(sf_ptrs[tm_i], u32(groups * 64 + 16 * q)), _vec(4, "f32"), 16
                )
                for q in range_constexpr(2)
            ]
            for v in range_constexpr(8):
                out_row = (
                    (row_tile0 + wave_m * u32(TM) + u32(tm_i)) * u32(16)
                    + u32(2 * v)
                    + half
                )
                if out_row < m_u:
                    xs_s = fx.Float32(_at(xs_vecs[v // 4], v % 4))
                    for tn_i in range_constexpr(TN):
                        if tile_oks[tn_i]:
                            cell = (tm_i * TN + tn_i) * 8 + v
                            if const_expr(len(ends) > 1 and SPILL_TOTAL_LDS):
                                val = fx.Float32(
                                    _load(
                                        _gep(lds_ptr, t_base + u32(cell * 128)),
                                        _ty("f32"),
                                        4,
                                    )
                                )
                            elif const_expr(len(ends) > 1):
                                val = fx.Float32(total[cell])
                            else:
                                val = fx.Float32(part[cell])
                            out_col = out_tiles[tn_i] * u32(16) + line
                            llvm.store(
                                llvm.fptrunc(_ty("bf16"), _raw(val * xs_s)),
                                _gep64(
                                    y_base,
                                    (
                                        fx.Int64(out_row) * fx.Int64(n_u)
                                        + fx.Int64(out_col)
                                    )
                                    * fx.Int64(2),
                                ),
                                alignment=2,
                            )

    @flyc.jit
    def _launch_w4a8_iu4_lds(
        qp: fx.Tensor,
        sf: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
        grid_x: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _rdna3_w4a8_iu4_lds(qp, sf, qw, ws, off, y, m, n, blocks_m, blocks_n).launch(
            grid=(grid_x, 1, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _builders[key] = (_launch_w4a8_iu4_lds, LDS_BYTES)
    return _launch_w4a8_iu4_lds, LDS_BYTES


def w4a8_iu4_lds(qx, xs, sx, qw, ws, off, cfg):
    (m, k), n = qx.shape, ws.shape[0]
    y = torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
    seg_parts = _seg_parts_for_n(n)
    arch = qx.device
    qp, sf = planes(qx, xs, sx)
    launch, static_lds = _build_iu4_lds(
        k,
        cfg.bm,
        cfg.bn,
        cfg.waves_m,
        cfg.waves_n,
        seg_parts,
        cfg.both_planes,
        cfg.group_n,
        cfg.w_hint,
    )
    blocks_m = (m + cfg.bm - 1) // cfg.bm
    blocks_n = (n + cfg.bn - 1) // cfg.bn
    cap = cfg.lds_cap_kb
    extra_smem = _extra_smem_bytes(static_lds, cap)
    key = (
        "iu4_lds",
        arch,
        k,
        cfg.bm,
        cfg.bn,
        cfg.waves_m,
        cfg.waves_n,
        seg_parts,
        cfg.both_planes,
        cfg.group_n,
        cfg.w_hint,
    )
    _run_panel(
        key,
        launch,
        (
            qp.reshape(-1).view(torch.int32),
            sf.reshape(-1),
            qw.reshape(-1).view(torch.int32),
            ws.reshape(-1),
            off.reshape(-1),
            y.reshape(-1),
        ),
        (
            int(m),
            int(n),
            int(blocks_m),
            int(blocks_n),
            int(blocks_m * blocks_n),
            int(extra_smem),
            _stream(qx),
        ),
    )
    return y
