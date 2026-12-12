# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
# ruff: noqa: E501
"""Tagged-word helpers of the attention -> merge -> o_proj hops."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels.communication_ops_utils import _to_ptr_global
from flydsl._mlir.dialects import llvm
from flydsl.expr.typing import T


def st_tagged(addr_i64, val_f32, tag):
    """One 8-B atomic monotonic agent-scope store of (f32 bits | tag << 32): single-copy atomic, store-available."""
    w = (fx.Int64(tag) << fx.Int64(32)) | (
        fx.Int64(val_f32.bitcast(fx.Int32)) & fx.Int64(0xFFFFFFFF)
    )
    fx.generic_store(
        _to_ptr_global(addr_i64, fx.Int64, 8),
        w,
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope="agent",
    )


def hw_max(a, b):
    return fx.Float32(
        llvm.call_intrinsic(
            T.f32,
            "llvm.maxnum.f32",
            [fx.Float32(a).ir_value(), fx.Float32(b).ir_value()],
            [],
            [],
        )
    )


def fma(a, b, c):
    return fx.Float32(
        llvm.call_intrinsic(
            T.f32,
            "llvm.fma.f32",
            [
                fx.Float32(a).ir_value(),
                fx.Float32(b).ir_value(),
                fx.Float32(c).ir_value(),
            ],
            [],
            [],
        )
    )


def hw_rcp(x):
    return fx.Float32(
        llvm.call_intrinsic(
            T.f32, "llvm.amdgcn.rcp.f32", [fx.Float32(x).ir_value()], [], []
        )
    )


def st_i64(addr_i64, w):
    fx.generic_store(
        _to_ptr_global(addr_i64, fx.Int64, 8),
        fx.Int64(w),
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope="agent",
    )


def ld_tagged(addr_i64):
    """8-B atomic monotonic agent-scope load (load-visible); returns the i64 word."""
    return fx.Int64(
        fx.generic_load(
            _to_ptr_global(addr_i64, fx.Int64, 8),
            memory_order=fx.AtomicOrdering.Monotonic,
            syncscope="agent",
        )
    )


def w_val(w):
    return fx.Int32(w).bitcast(fx.Float32)


def w_tag(w):
    return fx.Int32(w >> fx.Int64(32))
