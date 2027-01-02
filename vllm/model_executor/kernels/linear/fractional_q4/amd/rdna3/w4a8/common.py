# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm

from ..common import (
    _at,
    _raw,
    _ty,
    _vec,
)

# 1.5 * 2^23: adding to a small signed INT32 produces exact IEEE-754 FP32 bits.
_MAGIC = 12582912.0
_MAGIC_BITS = 0x4B400000


def _wmma_iu8_wx(w_a, x_b, acc):
    """A/B-swapped GFX11 `iu8` WMMA (16x16x16): unsigned A=W cols, signed B=X rows.

    Lane `l` (`sub = l % 16`, `half = l // 16`) holds activation row `sub` and,
    in slot `v` (`0..7`), output column `2 * v + half`.
    """
    return fx.rocdl.wmma_i32_16x16x16_iu8_(
        _vec(8, "i32"), w_a, x_b, acc, sign_a=False, sign_b=True, clamp=False
    )


def _wmma_iu4_wx(w_a, x_b, acc, signed_x: bool):
    """A/B-swapped GFX11 `iu4` WMMA (16x16x16): unsigned A=W u4, B=X nibble."""
    return fx.rocdl.wmma_i32_16x16x16_iu4_(
        _vec(8, "i32"), w_a, x_b, acc, sign_a=False, sign_b=signed_x, clamp=False
    )


def _wmma_iu4(a, b, acc, signed_a: bool):
    """IU4 WMMA with activation nibbles in A and weight codes in B."""
    return fx.rocdl.wmma_i32_16x16x16_iu4_(
        _vec(8, "i32"), a, b, acc, sign_a=signed_a, sign_b=False, clamp=False
    )


def _pair_v2(v4_i32, index: int):
    return llvm.shufflevector(
        _vec(2, "i32"), v4_i32, v4_i32, [2 * index, 2 * index + 1]
    )


def _map8_i32(v8_i32, fn):
    out = llvm.mlir_undef(_vec(8, "i32"))
    for i in range(8):
        val = _raw(fn(fx.Uint32(_at(v8_i32, i))))
        out = llvm.insertelement(out, val, _raw(fx.Int32(i)))
    return out


def _unpack_2words(w0, w1, mask=None):
    """Two packed u4 words -> `v4i32` of 16 u8 codes (K ascending)."""
    if mask is None:
        mask = fx.Uint32(0x0F0F0F0F)
    u0, u1 = fx.Uint32(w0), fx.Uint32(w1)
    out = llvm.mlir_undef(_vec(4, "i32"))
    out = llvm.insertelement(out, _raw(u0 & mask), _raw(fx.Int32(0)))
    out = llvm.insertelement(out, _raw((u0 >> 4) & mask), _raw(fx.Int32(1)))
    out = llvm.insertelement(out, _raw(u1 & mask), _raw(fx.Int32(2)))
    out = llvm.insertelement(out, _raw((u1 >> 4) & mask), _raw(fx.Int32(3)))
    return out


def _zeros_v8_i32():
    return llvm.mlir_constant(
        ir.DenseElementsAttr.get_splat(
            _vec(8, "i32"), ir.IntegerAttr.get(_ty("i32"), 0)
        )
    )
