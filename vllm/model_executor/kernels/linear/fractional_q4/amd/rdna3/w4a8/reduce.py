# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections.abc import Callable

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm
from flydsl.expr import range_constexpr

from .iu8_ops import (
    _at,
    _base,
    _buf_load_v4f,
    _buf_rsrc,
    _buf_store_v2,
    _builders,
    _gep,
    _load,
    _raw,
    _run_compiled,
    _stream,
    _ty,
    _uniform_u32,
    _vec,
)


def _get_sk4_reduce_launcher() -> Callable:
    """Exact 4-segment FP32 -> BF16 split-K reducer (`(((p0+p1)+p2)+p3)*xs`)."""
    key = ("gfx11_w4a8_reduce_split_k",)
    if key in _builders:
        return _builders[key][0]

    @flyc.kernel(name="gfx11_w4a8_reduce_split_k", known_block_size=[256, 1, 1])
    def _rdna3_w4a8_reduce(
        partials: fx.Tensor,
        xs: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        u32 = fx.Uint32
        p_rsrc = _buf_rsrc(partials)
        xs_base = _base(xs)
        y_rsrc = _buf_rsrc(y)

        n_u = u32(_raw(n))
        m_u = u32(_raw(m))
        n4 = n_u >> u32(2)
        total_v4 = m_u * n4
        idx = u32(fx.block_idx.x) * u32(256) + u32(fx.thread_idx.x)
        if idx < total_v4:
            row = idx // n4
            col4 = idx - row * n4
            plane_b = m_u * n_u * u32(4)
            voff = (row * n4 + col4) * u32(16)
            p0 = _buf_load_v4f(p_rsrc, voff, fx.Int32(0), 0)
            p1 = _buf_load_v4f(p_rsrc, voff, _uniform_u32(plane_b), 0)
            p2 = _buf_load_v4f(p_rsrc, voff, _uniform_u32(plane_b * u32(2)), 0)
            p3 = _buf_load_v4f(p_rsrc, voff, _uniform_u32(plane_b * u32(3)), 0)
            xs_v = fx.Float32(_load(_gep(xs_base, row * u32(4)), _ty("f32"), 4))
            out_bf4 = llvm.mlir_undef(_vec(4, "bf16"))
            for c in range_constexpr(4):
                s01 = fx.Float32(_at(p0, c)) + fx.Float32(_at(p1, c))
                s012 = s01 + fx.Float32(_at(p2, c))
                s0123 = s012 + fx.Float32(_at(p3, c))
                bf = llvm.fptrunc(_ty("bf16"), _raw(s0123 * xs_v))
                out_bf4 = llvm.insertelement(out_bf4, bf, _raw(fx.Int32(c)))
            out_v2 = llvm.bitcast(_vec(2, "i32"), out_bf4)
            _buf_store_v2(out_v2, y_rsrc, (row * n4 + col4) * u32(8), fx.Int32(0))

    @flyc.jit
    def _launch_w4a8_reduce(
        partials: fx.Tensor,
        xs: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        _rdna3_w4a8_reduce(partials, xs, y, m, n).launch(
            grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream
        )

    _builders[key] = (_launch_w4a8_reduce, 0)
    return _launch_w4a8_reduce


def reduce_split_k(partials: torch.Tensor, xs: torch.Tensor) -> torch.Tensor:
    _, m, n = partials.shape
    y = torch.empty((m, n), dtype=torch.bfloat16, device=partials.device)
    if m == 0:
        return y
    launch = _get_sk4_reduce_launcher()
    grid_x = (m * (n // 4) + 255) // 256
    _run_compiled(
        ("gfx11_w4a8_reduce_split_k", partials.device),
        launch,
        (partials, xs, y),
        (fx.Int32(m), fx.Int32(n), fx.Int32(grid_x), _stream(partials)),
    )
    return y
