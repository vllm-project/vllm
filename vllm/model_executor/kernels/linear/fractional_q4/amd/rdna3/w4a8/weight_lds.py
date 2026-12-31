# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections.abc import Callable

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import arith, llvm
from flydsl.expr import const_expr, range_constexpr

from ...types import GROUP
from ..types import PrefillWeightLdsConfig
from .iu8_ops import (
    _at,
    _base,
    _buf_load_i32,
    _buf_load_v2,
    _buf_load_v4,
    _buf_ptr,
    _buf_rsrc,
    _buf_store_v4,
    _builders,
    _fma,
    _gep,
    _lds_barrier,
    _load,
    _min_u32,
    _prefill_zeros,
    _raw,
    _rmem_set,
    _run_compiled,
    _segment_ends,
    _select_f16_from_word,
    _sload_prefill_pair,
    _stream,
    _ty,
    _uniform_i32,
    _uniform_u32,
    _unpack_2words,
    _vec,
    _wmma_iu8_wx,
)


def _build_weight_lds(
    k: int,
    tiles_m: int,
    tiles_n: int,
    waves_m: int,
    waves_n: int,
    k_stage: int,
    group_n: int,
    seg_parts: int,
    w_hint: int,
) -> tuple[Callable, int]:
    """Ping-pong `k_stage in {64, 128}` DB unpacked W-in-LDS W4A8 (`iu8_wlds`, `<= 48
    KiB` LDS).
    """
    key = (
        "gfx11_w4a8_weight_lds",
        k,
        tiles_m,
        tiles_n,
        waves_m,
        waves_n,
        k_stage,
        group_n,
        seg_parts,
        w_hint,
    )
    if key in _builders:
        return _builders[key]

    assert k % GROUP == 0 and k >= GROUP
    assert k_stage in (64, 128)
    assert tiles_m in (2, 3, 4) and tiles_n in (2, 3, 4)
    assert waves_m in (2, 4) and waves_n in (2, 4)
    assert seg_parts in (1, 4)

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    BM_WAVE = 16 * tiles_m
    BM = BM_WAVE * waves_m
    TOTAL_TILES = waves_n * tiles_n
    CELLS = tiles_m * tiles_n * 8

    STAGES_PER_G = GROUP // k_stage
    K_BLK32 = k_stage // 32
    N_K16 = K_BLK32 * 2
    B_UNITS = K_BLK32 * TOTAL_TILES
    assert B_UNITS % WAVES == 0
    B_PER_WAVE = B_UNITS // WAVES
    PANEL_BYTES = 512
    STAGE_BYTES = B_UNITS * PANEL_BYTES
    W_LDS_BYTES = 2 * STAGE_BYTES
    EP_LDS_BYTES = WAVES * 512
    LDS_BYTES = max(W_LDS_BYTES, EP_LDS_BYTES)
    assert LDS_BYTES <= 48 * 1024, f"W-LDS={LDS_BYTES} exceeds 48 KiB Strix cap"
    LDS_DW = LDS_BYTES // 4

    kname = (
        f"gfx11_w4a8_weight_lds{k_stage}_k{k}_tm{tiles_m}_tn{tiles_n}_w{waves_m}x{waves_n}"
        f"_gn{group_n}_s{seg_parts}_h{w_hint}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _rdna3_w4a8_weight_lds(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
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
        qx_rsrc = _buf_rsrc(qx)
        xs_base = _base(xs)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_ptr = _buf_ptr(ws)
        of_ptr = _buf_ptr(off)
        y_rsrc = _buf_rsrc(y)

        shared = fx.SharedAllocator()
        lds = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds.ptr)

        m_u = u32(_raw(m))
        n_u = u32(_raw(n))
        last_row = m_u - u32(1)
        max_tiles16 = n_u >> u32(4)
        bm_tot = u32(_raw(blocks_m))
        bn_tot = u32(_raw(blocks_n))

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
        col_tile_0 = blk_n * u32(TOTAL_TILES) + wn * u32(tiles_n)

        x_voffs = [
            _min_u32(row0_wave + u32(r * 16) + sub, last_row) * u32(k)
            for r in range_constexpr(tiles_m)
        ]
        sx_voffs = [
            _min_u32(row0_wave + u32(r * 16) + sub, last_row) * u32(groups * 4)
            for r in range_constexpr(tiles_m)
        ]

        f_dws, out_tiles, tile_oks = [], [], []
        for j in range_constexpr(tiles_n):
            raw_t = col_tile_0 + u32(j)
            tile_oks.append(raw_t < max_tiles16)
            safe_t = _min_u32(raw_t, max_tiles16 - u32(1))
            out_tiles.append(safe_t)
            st32 = safe_t >> u32(1)
            sb16 = safe_t & u32(1)
            f_dws.append(
                _uniform_i32(
                    fx.Int32(_raw(st32)) * fx.Int32(groups * 16)
                    + fx.Int32(_raw(sb16)) * fx.Int32(8)
                )
            )

        w_voff = sub * u32(16) + half * u32(8)
        w_unit_soffs, w_lds_panel_offs = [], []
        for c in range_constexpr(B_PER_WAVE):
            u = _uniform_u32(wave * u32(B_PER_WAVE) + u32(c))
            u_k32 = _uniform_u32(u // u32(TOTAL_TILES))
            u_ltile = _uniform_u32(u - u_k32 * u32(TOTAL_TILES))
            tl_glob = _min_u32(blk_n * u32(TOTAL_TILES) + u_ltile, max_tiles16 - u32(1))
            w_unit_soffs.append(
                _uniform_u32(
                    (tl_glob >> u32(1)) * u32(16 * k)
                    + u_k32 * u32(512)
                    + (tl_glob & u32(1)) * u32(256)
                )
            )
            w_lds_panel_offs.append(_uniform_u32(u * u32(PANEL_BYTES)))

        w_rd_voffs = [
            (wn * u32(tiles_n) + u32(j)) * u32(PANEL_BYTES) + sub * u32(16)
            for j in range_constexpr(tiles_n)
        ]

        mask_s = _uniform_u32(u32(0x0F0F0F0F))
        hold = fx.make_rmem_tensor(B_PER_WAVE * 2, fx.Int32)

        def wfetch_all(g_u, s_idx: int):
            stage_soff = _uniform_u32(g_u * u32(4096) + u32(s_idx * K_BLK32 * 512))
            for c in range_constexpr(B_PER_WAVE):
                v2 = _buf_load_v2(
                    qw_rsrc, w_voff, _uniform_u32(w_unit_soffs[c] + stage_soff), w_hint
                )
                hold[c * 2 + 0] = fx.Int32(_at(v2, 0))
                hold[c * 2 + 1] = fx.Int32(_at(v2, 1))

        def wstore(slot: int):
            buf_b = u32(slot * STAGE_BYTES)
            l16 = lane * u32(16)
            for c in range_constexpr(B_PER_WAVE):
                unp = _unpack_2words(
                    _raw(fx.Int32(hold[c * 2 + 0])),
                    _raw(fx.Int32(hold[c * 2 + 1])),
                    mask_s,
                )
                llvm.store(
                    unp, _gep(lds_ptr, buf_b + w_lds_panel_offs[c] + l16), alignment=16
                )

        def load_x_k16(g_u, k_byte: int):
            soff = _uniform_u32(g_u * u32(GROUP) + u32(k_byte))
            return [
                _buf_load_v4(qx_rsrc, x_voffs[r], soff, 0)
                for r in range_constexpr(tiles_m)
            ]

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        part.fill(0.0)
        total = fx.make_rmem_tensor(CELLS if seg_parts > 1 else 1, fx.Float32)
        total.fill(0.0)

        wfetch_all(u32(0), 0)
        wstore(0)
        _lds_barrier()
        wfetch_all(u32(0), 1)

        eff_groups = groups
        for step in range(eff_groups):
            g_u = u32(_raw(step))
            g_nxt = _min_u32(g_u + u32(1), u32(groups - 1))
            acc = [
                [_prefill_zeros() for _ in range_constexpr(tiles_n)]
                for _ in range_constexpr(tiles_m)
            ]

            for s_idx in range_constexpr(STAGES_PER_G):
                slot_cur = s_idx & 1
                slot_nxt = slot_cur ^ 1
                k_base_b = s_idx * k_stage
                if const_expr(s_idx + 2 < STAGES_PER_G):
                    g_pf, s_pf = g_u, s_idx + 2
                else:
                    g_pf, s_pf = g_nxt, (s_idx + 2) - STAGES_PER_G

                rx_cur = load_x_k16(g_u, k_base_b)
                wstore(slot_nxt)
                fx.rocdl.sched_barrier(0)
                wfetch_all(g_pf, s_pf)

                for k16_i in range_constexpr(N_K16):
                    k32 = k16_i // 2
                    k16 = k16_i % 2
                    p_off = u32(slot_cur * STAGE_BYTES) + u32(
                        k32 * TOTAL_TILES * PANEL_BYTES + k16 * 256
                    )
                    if const_expr(k16_i + 1 < N_K16):
                        rx_nxt = load_x_k16(g_u, k_base_b + (k16_i + 1) * 16)
                    elif const_expr(s_idx == STAGES_PER_G - 1):
                        sx_cur = [
                            _buf_load_i32(
                                sx_rsrc, sx_voffs[r], _uniform_u32(g_u * u32(4)), 0
                            )
                            for r in range_constexpr(tiles_m)
                        ]
                    fx.rocdl.sched_barrier(0)

                    for j in range_constexpr(tiles_n):
                        bw = _load(
                            _gep(lds_ptr, p_off + w_rd_voffs[j]), _vec(4, "i32"), 16
                        )
                        for r in range_constexpr(tiles_m):
                            acc[r][j] = _wmma_iu8_wx(bw, rx_cur[r], acc[r][j])
                    if const_expr(k16_i + 1 < N_K16):
                        rx_cur = rx_nxt
                    fx.rocdl.sched_barrier(0)

                _lds_barrier()

            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[r]))
                for r in range_constexpr(tiles_m)
            ]
            g_dw_cur = fx.Int32(_raw(g_u)) * fx.Int32(16)
            for j in range_constexpr(tiles_n):
                ws_j, of_j = _sload_prefill_pair(ws_ptr, of_ptr, f_dws[j] + g_dw_cur)
                for v in range_constexpr(8):
                    w_sc = _select_f16_from_word(ws_j[v], odd)
                    z_of = _select_f16_from_word(of_j[v], odd)
                    for r in range_constexpr(tiles_m):
                        cell = (r * tiles_n + j) * 8 + v
                        dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(acc[r][j], v)))
                        part[cell] = _fma(
                            w_sc, _fma(z_of, sx_f[r], dot_f), fx.Float32(part[cell])
                        )

            if const_expr(len(ends) > 1):
                if g_u == u32(ends[0]):
                    for cell in range_constexpr(CELLS):
                        _rmem_set(total, cell, fx.Float32(part[cell]))
                        _rmem_set(part, cell, fx.Float32(0.0))
                else:
                    is_end = g_u == u32(ends[1])
                    for e_i in range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == u32(ends[e_i]))
                    if is_end:
                        for cell in range_constexpr(CELLS):
                            _rmem_set(
                                total,
                                cell,
                                fx.Float32(total[cell]) + fx.Float32(part[cell]),
                            )
                            _rmem_set(part, cell, fx.Float32(0.0))

        # Wave-Private 512B BF16 Transpose + Coalesced `buffer_store_b128` Epilogue
        res_arr = total if seg_parts > 1 else part
        wave_ep_base = wave * u32(512)
        ep_row = lane >> u32(1)
        ep_hc = lane & u32(1)
        row_stride_b = u32(_raw(n)) * u32(2)

        for rm in range_constexpr(tiles_m):
            row_r = _min_u32(row0_wave + u32(rm * 16) + sub, last_row)
            xs_v = fx.Float32(_load(_gep(xs_base, row_r * u32(4)), _ty("f32"), 4))
            out_row = row0_wave + u32(rm * 16) + ep_row
            for j in range_constexpr(tiles_n):
                tile_lds = wave_ep_base + sub * u32(32)
                for v in range_constexpr(8):
                    cell = (rm * tiles_n + j) * 8 + v
                    y_bf = llvm.fptrunc(
                        _ty("bf16"), _raw(fx.Float32(res_arr[cell]) * xs_v)
                    )
                    col_t = u32(2 * v) + half
                    llvm.store(
                        y_bf, _gep(lds_ptr, tile_lds + col_t * u32(2)), alignment=2
                    )
                fx.rocdl.sched_barrier(0)
                v4_bf = _load(
                    _gep(lds_ptr, wave_ep_base + ep_row * u32(32) + ep_hc * u32(16)),
                    _vec(4, "i32"),
                    16,
                )
                if (out_row < m_u) & tile_oks[j]:
                    col_b = (out_tiles[j] * u32(16) + ep_hc * u32(8)) * u32(2)
                    _buf_store_v4(
                        v4_bf, y_rsrc, out_row * row_stride_b + col_b, fx.Int32(0)
                    )

    @flyc.jit
    def _launch_w4a8_weight_lds(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
        grid_total: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _rdna3_w4a8_weight_lds(
            qx, xs, sx, qw, ws, off, y, m, n, blocks_m, blocks_n
        ).launch(
            grid=(grid_total, 1, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _builders[key] = (_launch_w4a8_weight_lds, LDS_BYTES)
    return _launch_w4a8_weight_lds, LDS_BYTES


def w4a8_weight_lds(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: PrefillWeightLdsConfig,
) -> torch.Tensor:
    m, k = qx.shape
    n = ws.shape[0]
    if m == 0:
        return torch.empty((0, n), dtype=torch.bfloat16, device=qx.device)
    cfg = config
    sp = 1
    launch, _ = _build_weight_lds(
        k,
        cfg.tiles_m,
        cfg.tiles_n,
        cfg.waves_m,
        cfg.waves_n,
        cfg.k_stage,
        cfg.group_n,
        sp,
        cfg.w_hint,
    )

    blocks_m = (m + cfg.bm - 1) // cfg.bm
    blocks_n = (n + cfg.bn - 1) // cfg.bn
    ckey = ("w4a8_weight_lds", qx.device, k, cfg, sp)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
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
    return out
