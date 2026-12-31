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
from ..types import PersistentPanelConfig
from .panel_ops import (
    _at,
    _base,
    _buf_load_i32,
    _buf_load_v4,
    _buf_rsrc,
    _buf_store_v4,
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

_PERMLANE_LO = 0x76543210

_PERMLANE_HI = 0xFEDCBA98 - (1 << 32)

_builders: dict[tuple, tuple[Callable, int]] = {}


def _sbuf_load_v4(rsrc, byte_off):
    """Coalesced broadcast 128-bit `buffer_load_b128` (GUARANTEED 0 `s_load_b256`)."""
    u = _uniform(byte_off)
    return _buf_load_v4(rsrc, fx.Uint32(0), u, 0)


def _permlanex16_i32(val):
    return fx.rocdl.permlanex16(
        _ty("i32"),
        val,
        val,
        _raw(fx.Int32(_PERMLANE_LO)),
        _raw(fx.Int32(_PERMLANE_HI)),
        True,
        False,
    )


def _wmma_iu8_wx(w_a, x_b, acc):
    """GFX11 A/B-swapped 16x16x16 IU8 WMMA: unsigned A=W cols, signed B=X rows."""
    return fx.rocdl.wmma_i32_16x16x16_iu8_(
        _vec(8, "i32"), w_a, x_b, acc, sign_a=False, sign_b=True, clamp=False
    )


def _unpack_2words(w0, w1):
    mask = fx.Uint32(0x0F0F0F0F)
    u0, u1 = fx.Uint32(w0), fx.Uint32(w1)
    out = llvm.mlir_undef(_vec(4, "i32"))
    out = llvm.insertelement(out, _raw(u0 & mask), _raw(fx.Int32(0)))
    out = llvm.insertelement(out, _raw((u0 >> 4) & mask), _raw(fx.Int32(1)))
    out = llvm.insertelement(out, _raw(u1 & mask), _raw(fx.Int32(2)))
    out = llvm.insertelement(out, _raw((u1 >> 4) & mask), _raw(fx.Int32(3)))
    return out


def _select_f16_from_v4pair(lo_v4, hi_v4, idx: int, odd):
    v = lo_v4 if idx < 4 else hi_v4
    slot = idx if idx < 4 else (idx - 4)
    pair = llvm.bitcast(_vec(2, "f16"), _at(v, slot))
    return _f32(llvm.select(odd, _at(pair, 1), _at(pair, 0)))


def _build_persistent_panel(
    k: int,
    waves_n: int,
    seg_parts: int,
    w_hint: int,
) -> tuple[Callable, int]:
    """ROCm/plasm PR #144 anti-bandwidth-collapse persistent N-panel W4A8 (`M<=16`).

    - Persistent grid (`min(n_panels, persistent_wgs)`) walks contiguous N-panels
      so `X` (`<= 106 KB`) remains 100% L1/MALL-hot across panels while weights
      stream non-allocating (`w_hint=2` on Strix Halo).
    - Double-buffered XOR-swizzled `qx` LDS (`8 KiB`), 2-buffer ping-pong
      weight prefetch (`0` K-loop `vmcnt(0)`), TWO `s_buffer_load_b128` for
      scales/offsets (`0` `s_load_b256`), `<= 96` VGPRs (`16 w/SIMD`).
    """
    key = ("persistent_panel", k, waves_n, seg_parts, w_hint)
    if key in _builders:
        return _builders[key]

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    THREADS = 32 * waves_n
    X_CHUNKS = 256  # 16 rows * 16 uint4s (256 B/row) = 4096 B per group
    assert X_CHUNKS % THREADS == 0
    X_ITERS = X_CHUNKS // THREADS
    X_BUF_BYTES = 4096
    LDS_BYTES = max(2 * X_BUF_BYTES, waves_n * 512)
    LDS_DW = LDS_BYTES // 4

    kname = f"gfx11_w4a8_persistent_panel_k{k}_bn{16 * waves_n}_s{seg_parts}_h{w_hint}"

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _rdna3_w4a8_persistent_panel(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        n_panels: fx.Int32,
        num_wgs: fx.Int32,
    ):
        u32 = fx.Uint32
        qx_rsrc = _buf_rsrc(qx)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_rsrc = _buf_rsrc(ws)
        off_rsrc = _buf_rsrc(off)
        y_rsrc = _buf_rsrc(y)
        xs_base = _base(xs)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = u32(_raw(m))
        n_u = u32(_raw(n))
        np_u = u32(_raw(n_panels))
        nw_u = u32(_raw(num_wgs))
        last_row = m_u - u32(1)
        max_tiles16 = n_u >> u32(4)

        tid = u32(fx.thread_idx.x)
        lane = tid & u32(31)
        sub = lane & u32(15)
        half = lane >> u32(4)
        is_half0 = _raw(half == u32(0))
        odd = _raw(half == u32(1))
        wave_n = _uniform(tid >> u32(5))

        # Contiguous N-panel slice owned by this persistent WG:
        # `p_start = wg * base + min(wg, rem)`, `p_cnt = base + (wg < rem)`
        wg_id = u32(fx.block_idx.x)
        base_p = np_u // nw_u
        rem_p = np_u % nw_u
        extra_before = _min_u32(wg_id, rem_p)
        p_start = wg_id * base_p + extra_before
        p_cnt = base_p + (wg_id < rem_p).select(u32(1), u32(0))

        # Cooperative XOR-swizzled X loader coordinates (invariant across panels!).
        x_voffs = []
        x_lds_offs = []
        for it in range_constexpr(X_ITERS):
            cid = tid + u32(it * THREADS)
            xr = cid >> u32(4)
            xc = cid & u32(15)
            src_r = _min_u32(xr, last_row)
            x_voffs.append(src_r * u32(k) + xc * u32(16))
            swiz_c = xc ^ (xr & u32(15))
            x_lds_offs.append((xr * u32(16) + swiz_c) * u32(16))

        sx_voff = _min_u32(sub, last_row) * u32(groups * 4)
        xs_v = fx.Float32(
            _load(_gep(xs_base, _min_u32(sub, last_row) * u32(4)), _ty("f32"), 4)
        )
        w_voff = half * u32(512) + sub * u32(16)

        def fetch_x(g_u):
            soff = g_u * u32(GROUP)
            return [
                _buf_load_v4(qx_rsrc, x_voffs[it], soff, 0)
                for it in range_constexpr(X_ITERS)
            ]

        def commit_x(buf_b: int, vecs):
            for it in range_constexpr(X_ITERS):
                llvm.store(
                    vecs[it], _gep(lds_ptr, u32(buf_b) + x_lds_offs[it]), alignment=16
                )

        g_eff = groups
        g_last = u32(g_eff - 1)

        part = fx.make_rmem_tensor(8, fx.Float32)
        total = fx.make_rmem_tensor(8 if len(ends) > 1 else 1, fx.Float32)
        w_q = fx.make_rmem_tensor(16, fx.Int32)
        x_q = fx.make_rmem_tensor(X_ITERS * 4, fx.Int32)

        def fetch_w(w_soff_base, g_u):
            soff = w_soff_base + g_u * u32(4096)
            return [
                _buf_load_v4(qw_rsrc, w_voff + u32(p * 1024), soff, w_hint)
                for p in range_constexpr(4)
            ]

        def fetch_f(f_byte_base, g_u):
            ob = f_byte_base + g_u * u32(64)
            ws_lo = _sbuf_load_v4(ws_rsrc, ob)
            ws_hi = _sbuf_load_v4(ws_rsrc, ob + u32(16))
            of_lo = _sbuf_load_v4(off_rsrc, ob)
            of_hi = _sbuf_load_v4(off_rsrc, ob + u32(16))
            return ws_lo, ws_hi, of_lo, of_hi

        def run_group_step(w_soff_base, f_byte_base, g_u, lds_slot: int, part, total):
            g_nxt1 = _min_u32(g_u + u32(1), g_last)
            g_nxt2 = _min_u32(g_u + u32(2), g_last)
            w_cur = _load_v4_list(w_q, 0, 4)
            x_pend = _load_v4_list(x_q, 0, X_ITERS)
            ws_lo, ws_hi, of_lo, of_hi = fetch_f(f_byte_base, g_u)
            sx_cur = _buf_load_i32(sx_rsrc, sx_voff, g_u * u32(4), 0)
            fx.rocdl.sched_barrier(0)
            # Issue next-group W + X(g+2) at FIFO tail BEFORE WMMAs.
            w_new = fetch_w(w_soff_base, g_nxt1)
            fx.rocdl.sched_barrier(0)

            dots = _zeros_v8_i32()
            base_lds = u32(lds_slot * X_BUF_BYTES) + sub * u32(256)
            for p in range_constexpr(4):
                wp = w_cur[p]
                m0, m1 = _at(wp, 0), _at(wp, 1)
                m2, m3 = _at(wp, 2), _at(wp, 3)
                o0, o1 = _permlanex16_i32(m0), _permlanex16_i32(m1)
                o2, o3 = _permlanex16_i32(m2), _permlanex16_i32(m3)

                c0 = u32(4 * p + 0) ^ (sub & u32(15))
                c1 = u32(4 * p + 1) ^ (sub & u32(15))
                c2 = u32(4 * p + 2) ^ (sub & u32(15))
                c3 = u32(4 * p + 3) ^ (sub & u32(15))
                x_k0 = _load(_gep(lds_ptr, base_lds + c0 * u32(16)), _vec(4, "i32"), 16)
                x_k1 = _load(_gep(lds_ptr, base_lds + c1 * u32(16)), _vec(4, "i32"), 16)
                w_k0 = _unpack_2words(
                    llvm.select(is_half0, m0, o0), llvm.select(is_half0, m1, o1)
                )
                w_k1 = _unpack_2words(
                    llvm.select(is_half0, m2, o2), llvm.select(is_half0, m3, o3)
                )
                dots = _wmma_iu8_wx(w_k0, x_k0, dots)
                dots = _wmma_iu8_wx(w_k1, x_k1, dots)

                x_k2 = _load(_gep(lds_ptr, base_lds + c2 * u32(16)), _vec(4, "i32"), 16)
                x_k3 = _load(_gep(lds_ptr, base_lds + c3 * u32(16)), _vec(4, "i32"), 16)
                w_k2 = _unpack_2words(
                    llvm.select(is_half0, o0, m0), llvm.select(is_half0, o1, m1)
                )
                w_k3 = _unpack_2words(
                    llvm.select(is_half0, o2, m2), llvm.select(is_half0, o3, m3)
                )
                dots = _wmma_iu8_wx(w_k2, x_k2, dots)
                dots = _wmma_iu8_wx(w_k3, x_k3, dots)
                if const_expr(p == 1):
                    fx.rocdl.sched_barrier(0)

            sx_f = fx.Float32(llvm.sitofp(_ty("f32"), sx_cur))
            for v in range_constexpr(8):
                w_sc = _select_f16_from_v4pair(ws_lo, ws_hi, v, odd)
                z_of = _select_f16_from_v4pair(of_lo, of_hi, v, odd)
                dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(dots, v)))
                part[v] = _fma(w_sc, _fma(z_of, sx_f, dot_f), fx.Float32(part[v]))

            if const_expr(len(ends) > 1):
                if g_u == u32(ends[0]):
                    for cell in range_constexpr(8):
                        total[cell] = fx.Float32(part[cell])
                        part[cell] = fx.Float32(0.0)
                else:
                    is_end = g_u == u32(ends[1])
                    for e_i in range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == u32(ends[e_i]))
                    if is_end:
                        for cell in range_constexpr(8):
                            total[cell] = fx.Float32(total[cell]) + fx.Float32(
                                part[cell]
                            )
                            part[cell] = fx.Float32(0.0)

            fx.rocdl.sched_barrier(0)
            commit_x((lds_slot ^ 1) * X_BUF_BYTES, x_pend)
            x_new = fetch_x(g_nxt2)
            _save_v4_list(x_q, 0, x_new)
            _save_v4_list(w_q, 0, w_new)
            _lds_barrier()

        # Persistent loop over contiguous N-panels (zero wave-tail, X hot in L1/MALL!).
        for p_i in range(fx.Int32(_raw(p_cnt))):
            panel = p_start + u32(_raw(p_i))
            raw_t16 = panel * u32(waves_n) + wave_n
            tile_ok = raw_t16 < max_tiles16
            tile16 = _min_u32(raw_t16, max_tiles16 - u32(1))
            strip32 = tile16 >> u32(1)
            sub16 = tile16 & u32(1)

            w_soff_base = strip32 * u32(16 * k) + sub16 * u32(256)
            f_byte_base = strip32 * u32(groups * 64) + sub16 * u32(32)

            part.fill(0.0)
            total.fill(0.0)

            # Prologue: g=0 into LDS[0] + w_q, g=1 into x_q.
            x0 = fetch_x(u32(0))
            w0 = fetch_w(w_soff_base, u32(0))
            g1 = _min_u32(u32(1), g_last)
            x1 = fetch_x(g1)
            fx.rocdl.sched_barrier(0)
            commit_x(0, x0)
            _save_v4_list(w_q, 0, w0)
            _save_v4_list(x_q, 0, x1)
            _lds_barrier()

            pairs = g_eff // 2
            for p_step in range(pairs):
                g0 = u32(_raw(p_step)) * u32(2)
                run_group_step(w_soff_base, f_byte_base, g0, 0, part, total)
                run_group_step(w_soff_base, f_byte_base, g0 + u32(1), 1, part, total)
            if const_expr((g_eff & 1) != 0):
                run_group_step(w_soff_base, f_byte_base, u32(g_eff - 1), 0, part, total)

            # Coalesced 16-byte BF16 epilogue reusing LDS.
            res = total if len(ends) > 1 else part
            wave_lds = wave_n * u32(512)
            row_lds = wave_lds + sub * u32(32)
            for v in range_constexpr(8):
                val = fx.Float32(res[v]) * xs_v
                bf = llvm.fptrunc(_ty("bf16"), _raw(val))
                col_t = u32(2 * v) + half
                llvm.store(bf, _gep(lds_ptr, row_lds + col_t * u32(2)), alignment=2)
            _lds_barrier()

            ep_row = lane >> u32(1)
            ep_hc = lane & u32(1)
            v4_bf = _load(
                _gep(lds_ptr, wave_lds + ep_row * u32(32) + ep_hc * u32(16)),
                _vec(4, "i32"),
                16,
            )
            if (ep_row < m_u) & tile_ok:
                _buf_store_v4(
                    v4_bf,
                    y_rsrc,
                    ep_row * (n_u * u32(2))
                    + (tile16 * u32(16) + ep_hc * u32(8)) * u32(2),
                    fx.Int32(0),
                )
            _lds_barrier()

    @flyc.jit
    def _launch_w4a8_persistent_panel(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        n_panels: fx.Int32,
        num_wgs: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _rdna3_w4a8_persistent_panel(
            qx, xs, sx, qw, ws, off, y, m, n, n_panels, num_wgs
        ).launch(
            grid=(num_wgs, 1, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _builders[key] = (_launch_w4a8_persistent_panel, LDS_BYTES)
    return _launch_w4a8_persistent_panel, LDS_BYTES


def w4a8_persistent_panel(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: PersistentPanelConfig,
    lds_cap_kb: int | None = None,
) -> torch.Tensor:
    """Stream N panels across persistent workgroups on gfx11."""
    (m, k), n = qx.shape, ws.shape[0]
    y = torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
    if m == 0:
        return y

    cfg = config
    seg_parts = _seg_parts_for_n(n)
    arch = qx.device

    if isinstance(cfg, PersistentPanelConfig):
        assert m <= 16, f"PersistentPanelConfig requires M <= 16, got {m}"
        launch, static_lds = _build_persistent_panel(
            k, cfg.waves_n, seg_parts, cfg.w_hint
        )
        n_panels = (n + cfg.bn - 1) // cfg.bn
        num_wgs = min(n_panels, cfg.persistent_wgs)
        cap = cfg.lds_cap_kb if lds_cap_kb is None else int(lds_cap_kb)
        extra_smem = _extra_smem_bytes(static_lds, cap)
        key = ("persistent_panel", arch, k, cfg.waves_n, seg_parts, cfg.w_hint)
        _run_panel(
            key,
            launch,
            (
                qx.reshape(-1).view(torch.int32),
                xs.reshape(-1),
                sx.reshape(-1),
                qw.reshape(-1).view(torch.int32),
                ws.reshape(-1).view(torch.int32),
                off.reshape(-1).view(torch.int32),
                y.reshape(-1),
            ),
            (int(m), int(n), int(n_panels), int(num_wgs), int(extra_smem), _stream(qx)),
        )
        return y
