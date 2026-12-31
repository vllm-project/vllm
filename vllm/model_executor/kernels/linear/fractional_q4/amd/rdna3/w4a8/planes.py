# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr

from ..common import GROUP, _at, _base, _gep, _load, _raw, _stream, _ty, _vec
from ..common import _min as _min_u32
from .buffer_ops import (
    _buf_load_i32,
    _buf_load_v4,
    _buf_rsrc,
    _buf_store_v4,
    _run_compiled,
)

_builders = {}


def _get_planes_launcher(k: int, metadata: bool):
    key = ("planes", k, metadata)
    if key in _builders:
        return _builders[key]

    if k % GROUP != 0:
        raise ValueError(f"RDNA3 plane packing requires k % {GROUP} == 0, got k={k}")
    groups = k // GROUP
    k_steps = k // 512
    g_steps = (groups + 15) // 16
    threads = 256 if metadata else 128
    kname = f"gfx11_w4a8_planes_k{k}_meta{int(metadata)}"

    @flyc.kernel(name=kname, known_block_size=[threads, 1, 1])
    def _rdna3_w4a8_planes(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qp: fx.Tensor,
        sf: fx.Tensor,
        m: fx.Int32,
    ):
        u32 = fx.Uint32
        m_u = u32(_raw(m))
        last_r = m_u - u32(1)
        band = u32(fx.block_idx.x)
        tid = u32(fx.thread_idx.x)
        line = tid & u32(15)
        grp_w = tid >> u32(4)

        row = _min_u32(band * u32(16) + line, last_r)
        qx_rsrc = _buf_rsrc(qx)
        qp_rsrc = _buf_rsrc(qp)
        sx_rsrc = _buf_rsrc(sx)
        xs_base = _base(xs)
        sf_base = _base(sf)

        src_voff = row * u32(k) + grp_w * u32(32)
        dst_voff = band * u32(16 * k) + grp_w * u32(512) + line * u32(16)
        mask = u32(0x0F0F0F0F)
        flip = u32(0xF0F0F0F0)

        def _split_and_store(s_off, d_off):
            d_lo = _buf_load_v4(qx_rsrc, src_voff, s_off, 0)
            d_hi = _buf_load_v4(qx_rsrc, src_voff + u32(16), s_off, 0)
            high = llvm.mlir_undef(_vec(4, "i32"))
            low = llvm.mlir_undef(_vec(4, "i32"))
            for half_i in range_constexpr(2):
                data = d_lo if half_i == 0 else d_hi
                for pair in range_constexpr(2):
                    a0 = u32(_at(data, 2 * pair))
                    a1 = u32(_at(data, 2 * pair + 1))
                    sl = _raw(fx.Int32(2 * half_i + pair))
                    w_hi = ((a0 >> u32(4)) & mask) | (a1 & flip)
                    w_lo = (a0 & mask) | ((a1 << u32(4)) & flip)
                    high = llvm.insertelement(high, _raw(w_hi), sl)
                    low = llvm.insertelement(low, _raw(w_lo), sl)
            _buf_store_v4(high, qp_rsrc, dst_voff, d_off)
            _buf_store_v4(low, qp_rsrc, dst_voff + u32(256), d_off)

        if const_expr(metadata):
            for step in range(k_steps):
                st_u = u32(_raw(step))
                _split_and_store(st_u * u32(512), st_u * u32(8192))
            if const_expr(k % 512 != 0):
                # k is a multiple of GROUP (256); odd group counts (e.g., TP2
                # down_proj k=9984 = 39 * 256) leave 256 trailing columns handled
                # by threads 0..127 (grp_w in 0..7).
                tail_s = u32(k_steps * 512)
                tail_d = u32(k_steps * 8192)
                if tid < u32(128):
                    _split_and_store(tail_s, tail_d)

            # GFX11 WMMA result slot mapping: row r -> place = (r % 2) * 8 + r // 2.
            place = (line & u32(1)) * u32(8) + (line >> u32(1))
            sf_tile = _gep(sf_base, band * u32((groups + 1) * 64) + place * u32(4))
            sx_row_off = row * u32(groups * 4)
            for step in range_constexpr(g_steps):
                g_idx = u32(step * 16) + grp_w
                if g_idx < u32(groups):
                    sv = _buf_load_i32(sx_rsrc, sx_row_off, g_idx * u32(4), 0)
                    llvm.store(
                        llvm.sitofp(_ty("f32"), sv),
                        _gep(sf_tile, g_idx * u32(64)),
                        alignment=4,
                    )
            if tid < u32(16):
                xv = _load(_gep(xs_base, row * u32(4)), _ty("f32"), 4)
                llvm.store(xv, _gep(sf_tile, u32(groups * 64)), alignment=4)

        else:
            for step in range(groups):
                st_u = u32(_raw(step))
                _split_and_store(st_u * u32(256), st_u * u32(4096))

    @flyc.jit
    def _launch_w4a8_planes(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qp: fx.Tensor,
        sf: fx.Tensor,
        m: fx.Int32,
        grid_m: fx.Int32,
        stream: fx.Stream,
    ):
        _rdna3_w4a8_planes(qx, xs, sx, qp, sf, m).launch(
            grid=(grid_m, 1, 1), block=(threads, 1, 1), stream=stream
        )

    _builders[key] = _launch_w4a8_planes
    return _launch_w4a8_planes


def planes(
    qx: torch.Tensor, xs: torch.Tensor, sx: torch.Tensor, *, metadata: bool = True
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Split INT8 activations `[M, K]` into GFX11 IU4 nibble planes `(qp, sf)`."""
    m, k = qx.shape
    tiles = (m + 15) // 16
    qp = torch.empty((tiles, 16 * k), dtype=torch.int8, device=qx.device)
    sf = (
        torch.empty(
            (tiles, (k // GROUP + 1) * 16), dtype=torch.float32, device=qx.device
        )
        if metadata
        else None
    )
    if m == 0:
        return qp, sf
    launch = _get_planes_launcher(k, metadata)
    key = ("planes", qx.device, k, metadata)
    _run_compiled(
        key,
        launch,
        (
            qx.reshape(-1).view(torch.int32),
            xs.reshape(-1),
            sx.reshape(-1),
            qp.reshape(-1).view(torch.int32),
            # The metadata-free specialization never touches this argument.
            (xs if sf is None else sf).reshape(-1),
        ),
        range(5),
        (int(m), int(tiles), _stream(qx)),
    )
    return qp, sf
