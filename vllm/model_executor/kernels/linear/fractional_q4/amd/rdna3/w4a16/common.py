# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import range_constexpr

from ..common import (
    _at,
    _f32,
    _gep,
    _gep64,
    _raw,
    _ty,
    _vec,
)

_CODE_BYTES = 4096


def _i32(value):
    return fx.Int32(value).ir_value()


def _load_x_bf16_v4(x_ptr, byte_offset):
    """128-bit global load of 8 BF16 elements (alignment=2 safe for odd BF16 ptrs)."""
    return llvm.load(_vec(4, "i32"), _gep(x_ptr, byte_offset), alignment=2)


def _load_x_bf16_v4_64(x_ptr, byte_off_i64):
    """128-bit 64-bit-indexed global load of 8 BF16s (align=2 safe for odd ptrs)."""
    return llvm.load(_vec(4, "i32"), _gep64(x_ptr, byte_off_i64), alignment=2)


def _store_y_bf16_v4_64(vec4, y_ptr, byte_off_i64):
    """128-bit 64-bit-indexed coalesced BF16 store (8 BF16s = 16 bytes)."""
    llvm.store(vec4, _gep64(y_ptr, byte_off_i64), alignment=16)


def _perm(high, low, select: int) -> fx.Uint32:
    return fx.Uint32(
        fx.rocdl.perm_b32(fx.Uint32(high), fx.Uint32(low), fx.Uint32(select))
    )


def _unpack_nibble_quad_bf16(nibbles: fx.Uint32):
    """Unpack 4 uint4 codes in low nibbles of 4 bytes -> two BF16-pair dwords
    holding exact `q - 7.5` in ascending K order."""
    index = nibbles & fx.Uint32(0x07070707)
    low = _perm(0xF0D0B090, 0x6020C000, index)
    high = _perm(0x40404040, 0x40403F3F, index)
    high = high ^ ((nibbles << fx.Uint32(4)) & fx.Uint32(0x80808080))
    p0 = _perm(high, low, 0x05010400)
    p1 = _perm(high, low, 0x07030602)
    return _raw(p0), _raw(p1)


def _unpack_2words_v16i16(w0_i32, w1_i32):
    """2 packed dwords (16 uint4 codes) -> `vector<16xi16>` exact BF16 `q - 7.5`
    (`gfx11`).
    """
    out = llvm.mlir_undef(_vec(8, "i32"))
    for i, word_i32 in enumerate((w0_i32, w1_i32)):
        w = fx.Uint32(word_i32)
        d0, d1 = _unpack_nibble_quad_bf16(w)
        d2, d3 = _unpack_nibble_quad_bf16(w >> fx.Uint32(4))
        out = llvm.insertelement(out, d0, _i32(4 * i + 0))
        out = llvm.insertelement(out, d1, _i32(4 * i + 1))
        out = llvm.insertelement(out, d2, _i32(4 * i + 2))
        out = llvm.insertelement(out, d3, _i32(4 * i + 3))
    return llvm.bitcast(_vec(16, "i16"), out)


def _pack_two_v4_to_v16i16(v_lo, v_hi):
    out = llvm.mlir_undef(_vec(8, "i32"))
    for i in range_constexpr(4):
        out = llvm.insertelement(out, _at(v_lo, i), _i32(i))
        out = llvm.insertelement(out, _at(v_hi, i), _i32(4 + i))
    return llvm.bitcast(_vec(16, "i16"), out)


def _wmma_bf16_wx(w_a, x_b, acc):
    return fx.rocdl.wmma_f32_16x16x16_bf16_(_vec(8, "f32"), w_a, x_b, acc)


def _zeros_v8_f32():
    return llvm.mlir_constant(
        ir.DenseElementsAttr.get_splat(
            _vec(8, "f32"), ir.FloatAttr.get(_ty("f32"), 0.0)
        )
    )


def _sum8_bf16_v4(v4_i32) -> fx.Float32:
    """Exact sequential FP32 sum of 8 BF16 elements matching `_group_sums(x)`."""
    chunk = llvm.bitcast(_vec(8, "bf16"), v4_i32)
    total = fx.Float32(0.0)
    for e in range_constexpr(8):
        total = total + _f32(_at(chunk, e))
    return total


def _prepare_bf16_x(x: torch.Tensor) -> torch.Tensor:
    """Normalize BF16 activation stride for M=1 without cloning odd pointers."""
    m, k = x.shape
    if x.stride(1) == 1 and (m == 1 or x.stride(0) == k):
        return x.as_strided((m * k,), (1,))
    return x.contiguous().reshape(-1)


def _wmma_tensors(x, qw, ws, off, out):
    """Staged WMMA kernels read packed words through flat int32 views."""
    return (
        _prepare_bf16_x(x),
        qw.view(-1).view(torch.int32),
        ws.view(-1).view(torch.int32),
        off.view(-1).view(torch.int32),
        out.view(-1),
    )
