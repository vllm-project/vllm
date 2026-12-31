# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections.abc import Callable

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import arith, llvm
from flydsl.expr import const_expr, range_constexpr

from ..types import Iu8KSplitConfig
from .iu8_ops import (
    GROUP,
    _at,
    _base,
    _buf_load_i32,
    _buf_load_v4,
    _buf_ptr,
    _buf_rsrc,
    _buf_store_v4,
    _builders,
    _fma,
    _gep,
    _lds_barrier,
    _load,
    _load_v4_list,
    _min_u32,
    _prefill_zeros,
    _raw,
    _rmem_set,
    _run_compiled,
    _save_v4_list,
    _segment_count,
    _segment_ends,
    _select_f16_from_word,
    _sload_f_pair,
    _sload_prefill_pair,
    _stream,
    _ty,
    _uniform_i32,
    _uniform_u32,
    _unpack_2words,
    _vec,
    _wmma_iu8_wx,
    _zeros_v8_i32,
)


def _build_split_k(
    k: int,
    tiles_m: int,
    tiles_n: int,
    waves_m: int,
    waves_n: int,
    k_stage: int,
    split_k: int,
    group_n: int,
    seg_parts: int,
    w_hint: int,
    w_depth: int = 1,
) -> tuple[Callable, int]:
    key = (
        "gfx11_w4a8_split_k",
        k,
        tiles_m,
        tiles_n,
        waves_m,
        waves_n,
        k_stage,
        split_k,
        group_n,
        seg_parts,
        w_hint,
        w_depth,
    )
    if key in _builders:
        return _builders[key]

    assert k % GROUP == 0 and k >= GROUP
    assert w_depth in (1, 4)
    assert k_stage in (64, 128)
    assert tiles_m in (2, 3, 4) or (tiles_m in (5, 7) and tiles_n == 1)
    assert tiles_n in (1, 2)
    assert waves_m in (1, 2, 4) and waves_n in (2, 4, 8)
    assert seg_parts in (1, 4)
    assert split_k in (1, 4)
    if split_k > 1:
        assert seg_parts == 4 and (k // GROUP) >= 4

    large_prefill = seg_parts == 1 and tiles_n == 2 and k_stage == 128
    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    short_sk, extra_sk = divmod(groups, 4)
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    BM_WAVE = 16 * tiles_m
    BM = BM_WAVE * waves_m
    CELLS = tiles_m * tiles_n * 8

    K16_PER_STAGE = k_stage // 16
    K16_SHIFT = 2 if k_stage == 64 else 3
    ROW_SHIFT = 6 if k_stage == 64 else 7
    B32_PER_STAGE = k_stage // 32
    STAGES_PER_G = GROUP // k_stage

    SLOT_BYTES = BM * k_stage
    A_LDS_BYTES = 2 * SLOT_BYTES
    EP_LDS_BYTES = WAVES * (1024 if split_k > 1 else 512)
    TOTAL_IN_LDS = (split_k == 1) and (seg_parts > 1) and (CELLS >= 64)
    TOT_LDS_BYTES = (WAVES * CELLS * 128) if TOTAL_IN_LDS else 0
    if TOTAL_IN_LDS:
        assert EP_LDS_BYTES <= A_LDS_BYTES
    LDS_BYTES = max(A_LDS_BYTES + TOT_LDS_BYTES, EP_LDS_BYTES)
    assert LDS_BYTES <= 48 * 1024, f"LDS={LDS_BYTES} exceeds 48 KiB Strix cap"
    LDS_DW = LDS_BYTES // 4

    depth_tag = f"_d{w_depth}" if w_depth > 1 else ""
    kname = (
        f"gfx11_w4a8_split_k_stage{k_stage}_k{k}_tm{tiles_m}_tn{tiles_n}_w{waves_m}x{waves_n}"
        f"_sk{split_k}_gn{group_n}_s{seg_parts}_h{w_hint}{depth_tag}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _rdna3_w4a8_split_k(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
    ):
        u32 = fx.Uint32
        qx_rsrc = _buf_rsrc(qx)
        xs_base = _base(xs)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_ptr = _buf_ptr(ws)
        of_ptr = _buf_ptr(off)
        out_rsrc = _buf_rsrc(out)

        shared = fx.SharedAllocator()
        lds = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds.ptr)

        m_u = u32(_raw(m))
        n_u = u32(_raw(n))
        last_row = m_u - u32(1)
        bm_tot = u32(_raw(blocks_m))
        bn_tot = u32(_raw(blocks_n))
        n_tiles16 = n_u >> u32(4)

        pid = u32(fx.block_idx.x)
        grp_sz = bm_tot * u32(group_n)
        grp_id = pid // grp_sz
        rem = pid - grp_id * grp_sz
        first_n = grp_id * u32(group_n)
        gn_eff = _min_u32(u32(group_n), bn_tot - first_n)
        blk_m = _uniform_u32(rem // gn_eff)
        blk_n = _uniform_u32(first_n + (rem - blk_m * gn_eff))

        tid = u32(fx.thread_idx.x)
        wave = _uniform_u32(tid >> u32(5))
        lane = tid & u32(31)
        sub = lane & u32(15)
        half = lane >> u32(4)
        odd = arith.cmpi(arith.CmpIPredicate.ne, _raw(half), _raw(u32(0)))

        wm = _uniform_u32(wave // u32(waves_n))
        wn = _uniform_u32(wave - wm * u32(waves_n))

        row0_wg = blk_m * u32(BM)
        row0_wave = row0_wg + wm * u32(BM_WAVE)

        w_soffs, f_dws, tile_oks, out_tiles = [], [], [], []
        for j in range_constexpr(tiles_n):
            raw_t16 = (blk_n * u32(waves_n) + wn) * u32(tiles_n) + u32(j)
            tile_oks.append(raw_t16 < n_tiles16)
            t16 = _min_u32(raw_t16, n_tiles16 - u32(1))
            out_tiles.append(t16)
            strip32 = t16 >> u32(1)
            sub16 = t16 & u32(1)
            w_soffs.append(_uniform_u32(strip32 * u32(16 * k) + sub16 * u32(256)))
            f_dws.append(_uniform_i32(strip32 * u32(groups * 16) + sub16 * u32(8)))

        voff16 = sub * u32(16)
        sx_voffs = [
            _min_u32(row0_wave + u32(r * 16) + sub, last_row) * u32(groups * 4)
            for r in range_constexpr(tiles_m)
        ]

        a_k16 = tid & u32(K16_PER_STAGE - 1)
        a_r0 = tid >> u32(K16_SHIFT)
        ROWS_PER_STEP = THREADS // K16_PER_STAGE
        A_STEPS = (BM + ROWS_PER_STEP - 1) // ROWS_PER_STEP
        EXACT_A = (A_STEPS * ROWS_PER_STEP) == BM

        a_row_g_offs = []
        a_lds_wr_offs = []
        a_step_valid = []
        for ri in range_constexpr(A_STEPS):
            rl = a_r0 + u32(ri * ROWS_PER_STEP)
            rl_c = rl if EXACT_A else _min_u32(rl, u32(BM - 1))
            a_step_valid.append(
                None if (EXACT_A or ri < A_STEPS - 1) else (rl < u32(BM))
            )
            a_row_g_offs.append(
                _min_u32(row0_wg + rl_c, last_row) * u32(k) + a_k16 * u32(16)
            )
            if const_expr(k_stage == 64):
                sw_w = (rl_c >> u32(1)) & u32(3)
            else:
                sw_w = rl_c & u32(7)
            a_lds_wr_offs.append((rl_c << u32(ROW_SHIFT)) + ((a_k16 ^ sw_w) << u32(4)))

        a_rd_row_bases = [
            ((wm * u32(BM_WAVE) + u32(r * 16) + sub) << u32(ROW_SHIFT))
            for r in range_constexpr(tiles_m)
        ]
        if const_expr(k_stage == 64):
            a_rd_swiz = ((wm * u32(BM_WAVE) + sub) >> u32(1)) & u32(3)
        else:
            a_rd_swiz = (wm * u32(BM_WAVE) + sub) & u32(7)

        mask_s = _uniform_u32(u32(0x0F0F0F0F))

        def fetch_a_stage(g_u: fx.Uint32, s_const: int):
            g_off = _uniform_u32(g_u * u32(GROUP) + u32(s_const * k_stage))
            return [
                _buf_load_v4(qx_rsrc, a_row_g_offs[ri], g_off, 0)
                for ri in range_constexpr(A_STEPS)
            ]

        def stage_a_stage(vecs, slot: int):
            s_b = slot * SLOT_BYTES
            for ri in range_constexpr(A_STEPS):
                woff = a_lds_wr_offs[ri] + u32(s_b)
                if a_step_valid[ri] is None:
                    llvm.store(vecs[ri], _gep(lds_ptr, woff), alignment=16)
                else:
                    if a_step_valid[ri]:
                        llvm.store(vecs[ri], _gep(lds_ptr, woff), alignment=16)

        def load_a_k16(stage: int, r: int, k16_loc: int):
            slot = stage & 1
            s_b = slot * SLOT_BYTES
            col_sw = (a_rd_swiz ^ u32(k16_loc)) << u32(4)
            return _load(
                _gep(lds_ptr, a_rd_row_bases[r] + col_sw + u32(s_b)),
                _vec(4, "i32"),
                16,
            )

        def fetch_w(g_u: fx.Uint32, b32: int):
            w_st = _uniform_u32(g_u * u32(4096) + u32(b32 * 512))
            return [
                _buf_load_v4(qw_rsrc, voff16, w_soffs[j] + w_st, w_hint)
                for j in range_constexpr(tiles_n)
            ]

        def fetch_f(g_u: fx.Uint32):
            g_dw = fx.Int32(_raw(g_u)) * fx.Int32(16)
            ws_l, of_l = [], []
            for j in range_constexpr(tiles_n):
                if const_expr(large_prefill):
                    wv, ov = _sload_prefill_pair(ws_ptr, of_ptr, f_dws[j] + g_dw)
                else:
                    wv, ov = _sload_f_pair(ws_ptr, of_ptr, f_dws[j] + g_dw)
                ws_l.append(wv)
                of_l.append(ov)
            return ws_l, of_l

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(
            CELLS if (split_k == 1 and seg_parts > 1 and not TOTAL_IN_LDS) else 1,
            fx.Float32,
        )
        w_buf = fx.make_rmem_tensor(w_depth * tiles_n * 4, fx.Int32)
        tot_wave_base = (
            u32(A_LDS_BYTES) + wave * u32(CELLS * 128) + lane * u32(4)
            if TOTAL_IN_LDS
            else u32(0)
        )

        def run_k_range(g_beg: fx.Uint32, g_cnt: fx.Int32):
            g_cnt_u = u32(_raw(g_cnt))
            g_last = g_beg + g_cnt_u - u32(1)
            a0 = fetch_a_stage(g_beg, 0)
            for d in range_constexpr(w_depth):
                _save_v4_list(w_buf, d * tiles_n * 4, fetch_w(g_beg, d))
            stage_a_stage(a0, 0)
            _lds_barrier()

            for step in range(g_cnt):
                g_u = g_beg + u32(_raw(step))
                g_nxt = _min_u32(g_u + u32(1), g_last)
                ws_cur, of_cur = None, None
                sx_cur = None
                acc = [
                    [
                        _prefill_zeros()
                        if const_expr(large_prefill)
                        else _zeros_v8_i32()
                        for _ in range_constexpr(tiles_n)
                    ]
                    for _ in range_constexpr(tiles_m)
                ]

                for s_idx in range_constexpr(STAGES_PER_G):
                    slot_cur = s_idx & 1
                    slot_nxt = slot_cur ^ 1
                    g_pf = g_u if (s_idx + 1 < STAGES_PER_G) else g_nxt
                    s_pf = (s_idx + 1) if (s_idx + 1 < STAGES_PER_G) else 0
                    a_nxt_regs = fetch_a_stage(g_pf, s_pf)

                    for b32_loc in range_constexpr(B32_PER_STAGE):
                        b32 = s_idx * B32_PER_STAGE + b32_loc
                        slot = (b32 % w_depth) * tiles_n * 4
                        w_cur = _load_v4_list(w_buf, slot, tiles_n)
                        pf = b32 + w_depth
                        w_nxt = fetch_w(g_u if const_expr(pf < 8) else g_nxt, pf % 8)
                        _save_v4_list(w_buf, slot, w_nxt)
                        if const_expr(b32 == 8 - w_depth):
                            ws_cur, of_cur = fetch_f(g_u)
                            sx_cur = [
                                _buf_load_i32(
                                    sx_rsrc,
                                    sx_voffs[r],
                                    _uniform_u32(g_u * u32(4)),
                                    0,
                                )
                                for r in range_constexpr(tiles_m)
                            ]
                        fx.rocdl.sched_barrier(0)

                        for t in range_constexpr(2):
                            a_ts = [
                                load_a_k16(s_idx, r, b32_loc * 2 + t)
                                for r in range_constexpr(tiles_m)
                            ]
                            for j in range_constexpr(tiles_n):
                                w_u8 = _unpack_2words(
                                    _at(w_cur[j], 2 * t),
                                    _at(w_cur[j], 2 * t + 1),
                                    mask_s,
                                )
                                for r in range_constexpr(tiles_m):
                                    acc[r][j] = _wmma_iu8_wx(w_u8, a_ts[r], acc[r][j])
                        fx.rocdl.sched_barrier(0)

                    stage_a_stage(a_nxt_regs, slot_nxt)
                    _lds_barrier()

                sx_f = [
                    fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[r]))
                    for r in range_constexpr(tiles_m)
                ]
                for j in range_constexpr(tiles_n):
                    ws_j, of_j = ws_cur[j], of_cur[j]
                    for v in range_constexpr(8):
                        w_sc = _select_f16_from_word(ws_j[v], odd)
                        z_of = _select_f16_from_word(of_j[v], odd)
                        for r in range_constexpr(tiles_m):
                            cell = (r * tiles_n + j) * 8 + v
                            dot_f = fx.Float32(
                                llvm.sitofp(_ty("f32"), _at(acc[r][j], v))
                            )
                            _rmem_set(
                                part,
                                cell,
                                _fma(
                                    w_sc,
                                    _fma(z_of, sx_f[r], dot_f),
                                    fx.Float32(part[cell]),
                                ),
                            )

                if const_expr(split_k == 1 and len(ends) > 1):
                    if g_u == u32(ends[0]):
                        for cell in range_constexpr(CELLS):
                            if const_expr(TOTAL_IN_LDS):
                                llvm.store(
                                    _raw(fx.Float32(part[cell])),
                                    _gep(lds_ptr, tot_wave_base + u32(cell * 128)),
                                    alignment=4,
                                )
                            else:
                                _rmem_set(total, cell, fx.Float32(part[cell]))
                            _rmem_set(part, cell, fx.Float32(0.0))
                    else:
                        is_end = g_u == u32(ends[1])
                        for e_i in range_constexpr(2, len(ends)):
                            is_end = is_end | (g_u == u32(ends[e_i]))
                        if is_end:
                            for cell in range_constexpr(CELLS):
                                if const_expr(TOTAL_IN_LDS):
                                    t_addr = _gep(
                                        lds_ptr, tot_wave_base + u32(cell * 128)
                                    )
                                    prev_t = fx.Float32(_load(t_addr, _ty("f32"), 4))
                                    llvm.store(
                                        _raw(prev_t + fx.Float32(part[cell])),
                                        t_addr,
                                        alignment=4,
                                    )
                                else:
                                    _rmem_set(
                                        total,
                                        cell,
                                        fx.Float32(total[cell])
                                        + fx.Float32(part[cell]),
                                    )
                                _rmem_set(part, cell, fx.Float32(0.0))

        def store_partial_f32(seg_slot: fx.Uint32):
            wave_ep_base = wave * u32(1024)
            ep_r0 = lane >> u32(2)
            ep_c4 = lane & u32(3)
            row_stride_f32_b = n_u * u32(4)
            slot_soff = _uniform_u32(seg_slot * m_u * row_stride_f32_b)

            for rm in range_constexpr(tiles_m):
                for j in range_constexpr(tiles_n):
                    tile_lds = wave_ep_base + sub * u32(64)
                    for v in range_constexpr(8):
                        cell = (rm * tiles_n + j) * 8 + v
                        col_t = u32(2 * v) + half
                        llvm.store(
                            _raw(fx.Float32(part[cell])),
                            _gep(lds_ptr, tile_lds + col_t * u32(4)),
                            alignment=4,
                        )
                    fx.rocdl.sched_barrier(0)
                    for p in range_constexpr(2):
                        ep_row = ep_r0 + u32(p * 8)
                        out_row = row0_wave + u32(rm * 16) + ep_row
                        v4_f = _load(
                            _gep(
                                lds_ptr,
                                wave_ep_base + ep_row * u32(64) + ep_c4 * u32(16),
                            ),
                            _vec(4, "i32"),
                            16,
                        )
                        if (out_row < m_u) & tile_oks[j]:
                            col_b = (out_tiles[j] * u32(16) + ep_c4 * u32(4)) * u32(4)
                            _buf_store_v4(
                                v4_f,
                                out_rsrc,
                                out_row * row_stride_f32_b + col_b,
                                slot_soff,
                            )

        if const_expr(split_k == 1):
            part.fill(0.0)
            total.fill(0.0)
            g_eff = groups
            run_k_range(u32(0), fx.Int32(g_eff))

            res_arr = total if seg_parts > 1 else part
            wave_ep_base = wave * u32(512)
            ep_row = lane >> u32(1)
            ep_hc = lane & u32(1)
            row_stride_b = n_u * u32(2)

            for rm in range_constexpr(tiles_m):
                row_r = _min_u32(row0_wave + u32(rm * 16) + sub, last_row)
                xs_v = fx.Float32(_load(_gep(xs_base, row_r * u32(4)), _ty("f32"), 4))
                out_row = row0_wave + u32(rm * 16) + ep_row
                for j in range_constexpr(tiles_n):
                    tile_lds = wave_ep_base + sub * u32(32)
                    for v in range_constexpr(8):
                        cell = (rm * tiles_n + j) * 8 + v
                        if const_expr(TOTAL_IN_LDS):
                            val_f = fx.Float32(
                                _load(
                                    _gep(lds_ptr, tot_wave_base + u32(cell * 128)),
                                    _ty("f32"),
                                    4,
                                )
                            )
                        else:
                            val_f = fx.Float32(res_arr[cell])
                        y_bf = llvm.fptrunc(_ty("bf16"), _raw(val_f * xs_v))
                        col_t = u32(2 * v) + half
                        llvm.store(
                            y_bf, _gep(lds_ptr, tile_lds + col_t * u32(2)), alignment=2
                        )
                    fx.rocdl.sched_barrier(0)
                    v4_bf = _load(
                        _gep(
                            lds_ptr,
                            wave_ep_base + ep_row * u32(32) + ep_hc * u32(16),
                        ),
                        _vec(4, "i32"),
                        16,
                    )
                    if (out_row < m_u) & tile_oks[j]:
                        col_b = (out_tiles[j] * u32(16) + ep_hc * u32(8)) * u32(2)
                        _buf_store_v4(
                            v4_bf, out_rsrc, out_row * row_stride_b + col_b, fx.Int32(0)
                        )
        else:
            sk_id = _uniform_u32(u32(fx.block_idx.y))
            part.fill(0.0)
            g_beg = sk_id * u32(short_sk) + _min_u32(sk_id, u32(extra_sk))
            extra_flag = u32(llvm.zext(_ty("i32"), _raw(sk_id < u32(extra_sk))))
            g_cnt_u = u32(short_sk) + extra_flag
            run_k_range(g_beg, fx.Int32(_raw(g_cnt_u)))
            store_partial_f32(sk_id)

    @flyc.jit
    def _launch_w4a8_split_k(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
        grid_total: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _rdna3_w4a8_split_k(
            qx, xs, sx, qw, ws, off, out, m, n, blocks_m, blocks_n
        ).launch(
            grid=(grid_total, split_k, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _builders[key] = (_launch_w4a8_split_k, LDS_BYTES)
    return _launch_w4a8_split_k, LDS_BYTES


def _effective_split_k(cfg: Iu8KSplitConfig, k: int, seg_parts: int) -> int:
    """Resolve effective split_k preserving zero-spill / <=48 KiB LDS invariants."""
    if seg_parts != 4 or (k // GROUP) < 4:
        return 1
    if cfg.split_k > 1:
        return cfg.split_k
    cells = cfg.tiles_m * cfg.tiles_n * 8
    if cells < 64:
        return 1
    waves = cfg.waves_m * cfg.waves_n
    base_lds = 2 * cfg.bm * cfg.k_stage
    tot_lds = waves * cells * 128
    if base_lds + tot_lds > 48 * 1024:
        return 4
    return 1


def w4a8_split_k(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: Iu8KSplitConfig,
) -> torch.Tensor:
    m, k = qx.shape
    n = ws.shape[0]
    if m == 0:
        return torch.empty((0, n), dtype=torch.bfloat16, device=qx.device)
    cfg = config
    sp = 1 if cfg.single_segment else _segment_count(n)
    sk = _effective_split_k(cfg, k, sp)

    launch, _ = _build_split_k(
        k,
        cfg.tiles_m,
        cfg.tiles_n,
        cfg.waves_m,
        cfg.waves_n,
        cfg.k_stage,
        sk,
        cfg.group_n,
        sp,
        cfg.w_hint,
        w_depth=cfg.w_depth,
    )
    blocks_m = (m + cfg.bm - 1) // cfg.bm
    blocks_n = (n + cfg.bn - 1) // cfg.bn
    ckey = ("w4a8_split_k", qx.device, k, cfg, sk, sp)
    out = (
        torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
        if sk == 1
        else torch.empty((4, m, n), dtype=torch.float32, device=qx.device)
    )
    _run_compiled(
        ckey,
        launch,
        (qx, xs, sx, qw, ws, off, out),
        (
            fx.Int32(m),
            fx.Int32(n),
            fx.Int32(blocks_m),
            fx.Int32(blocks_n),
            fx.Int32(blocks_m * blocks_n),
            fx.Int32(0),
            _stream(qx),
        ),
    )
    if sk == 1:
        return out

    from .reduce import reduce_split_k

    return reduce_split_k(out, xs)
