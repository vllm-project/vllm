# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections.abc import Callable

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm

from ..common import (
    _at,
    _f32,
    _gep,
    _load,
    _raw,
    _ty,
    _vec,
)

_PERMLANE_LO = 0x76543210
_PERMLANE_HI = 0xFEDCBA98 - (1 << 32)
# 1.5 * 2^23: adding to a small signed INT32 produces exact IEEE-754 FP32 bits.
_MAGIC = 12582912.0
_MAGIC_BITS = 0x4B400000

_builders: dict[tuple, Callable] = {}
_compiled: dict[tuple, Callable[..., None]] = {}


def _seg_parts_for_n(n: int) -> int:
    """Exact `gfx1100` FP32 reduction segment count."""
    return 1 if n > 16384 else 4


def _segment_ends(seg_parts: int, groups: int) -> tuple[int, ...]:
    """Exact group end indices matching `_share(groups, part, seg_parts)`."""
    if seg_parts <= 1:
        return (groups - 1,)
    short, extra = divmod(groups, seg_parts)
    ends, last = [], -1
    for part in range(seg_parts):
        last += short + (part < extra)
        ends.append(last)
    return tuple(ends)


def _uniform_i32(value) -> fx.Int32:
    return fx.Int32(fx.rocdl.readfirstlane(_ty("i32"), _raw(value)))


def _buf_ptr(tensor):
    return fx.get_iter(fx.rocdl.make_buffer_tensor(tensor))


def _buf_rsrc(tensor):
    return fx.rocdl.get_buffer_rsrc(_buf_ptr(tensor))


def _sload4(ptr, dw_offset):
    """FlyDSL 0.5.5 strictly <= 4-dword (128-bit) scalar buffer load."""
    return fx.rocdl.s_buffer_load(ptr, _uniform_i32(dw_offset), count=4)


def _sload_f_pair(ws_ptr, of_ptr, dw_offset):
    """Load 16 FP16 `ws` + 16 FP16 `off` via interleaved 128-bit scalar loads.

    Interleaving `ws_lo`, `of_lo`, `ws_hi`, `of_hi` keeps every FlyDSL IR op
    strictly `count=4` AND prevents LLVM from merging adjacent loads into
    `s_buffer_load_b256`.
    """
    off_lo = _uniform_i32(dw_offset)
    off_hi = _uniform_i32(off_lo + 4)
    ws_lo = _sload4(ws_ptr, off_lo)
    of_lo = _sload4(of_ptr, off_lo)
    ws_hi = _sload4(ws_ptr, off_hi)
    of_hi = _sload4(of_ptr, off_hi)
    ws_v = (
        fx.Int32(ws_lo[0]),
        fx.Int32(ws_lo[1]),
        fx.Int32(ws_lo[2]),
        fx.Int32(ws_lo[3]),
        fx.Int32(ws_hi[0]),
        fx.Int32(ws_hi[1]),
        fx.Int32(ws_hi[2]),
        fx.Int32(ws_hi[3]),
    )
    of_v = (
        fx.Int32(of_lo[0]),
        fx.Int32(of_lo[1]),
        fx.Int32(of_lo[2]),
        fx.Int32(of_lo[3]),
        fx.Int32(of_hi[0]),
        fx.Int32(of_hi[1]),
        fx.Int32(of_hi[2]),
        fx.Int32(of_hi[3]),
    )
    return ws_v, of_v


def _buf_load_v4(rsrc, voffset, soffset, hint=0):
    return llvm.call_intrinsic(
        _vec(4, "i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
        [rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(hint))],
        [],
        [],
    )


def _buf_load_v2(rsrc, voffset, soffset, hint=0):
    return llvm.call_intrinsic(
        _vec(2, "i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.v2i32",
        [rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(hint))],
        [],
        [],
    )


def _buf_load_i32(rsrc, voffset, soffset, hint=0):
    return llvm.call_intrinsic(
        _ty("i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.i32",
        [rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(hint))],
        [],
        [],
    )


def _buf_store_v4(vec4, rsrc, voffset, soffset):
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v4i32",
        [vec4, rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(0))],
        [],
        [],
    )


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


def _unpack_2words(w0, w1):
    """Two packed u4 words -> `v4i32` of 16 u8 codes (K ascending)."""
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


def _select_f16_from_word(word_i32, odd):
    pair = llvm.bitcast(_vec(2, "f16"), _raw(word_i32))
    return _f32(llvm.select(odd, _at(pair, 1), _at(pair, 0)))


def _save_v4(rmem, offset, vec4):
    for j in fx.range_constexpr(4):
        rmem[offset + j] = fx.Int32(_at(vec4, j))


def _load_v4(rmem, offset):
    vec = llvm.mlir_undef(_vec(4, "i32"))
    for j in fx.range_constexpr(4):
        w = fx.Int32(rmem[offset + j])
        vec = llvm.insertelement(vec, _raw(w), _raw(fx.Int32(j)))
    return vec


def _save_v4_list(rmem, offset, vecs):
    for i, vec in enumerate(vecs):
        _save_v4(rmem, offset + i * 4, vec)


def _load_v4_list(rmem, offset, count):
    return [_load_v4(rmem, offset + i * 4) for i in fx.range_constexpr(count)]


def _run_compiled(key, launch, tensors, dynamic_dims, runtime_args):
    compiled = _compiled.get(key)
    if compiled is not None:
        compiled(*tensors, *runtime_args)
        return
    wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    for index in dynamic_dims:
        wrapped[index].mark_shape_dynamic(0)
    compiled = flyc.compile(launch, *wrapped, *runtime_args)
    if compiled is not None:
        _compiled[key] = compiled


def _accumulate_segment(part, total, lds_ptr, base, cells, *, first):
    """Fold one FP32 segment in order, keeping cold totals in LDS on large tiles."""
    for cell in range(cells):
        value = fx.Float32(part[cell])
        if lds_ptr is not None:
            ptr = _gep(lds_ptr, base + cell * 128)
            if not first:
                value = fx.Float32(_load(ptr, _ty("f32"), 4)) + value
            llvm.store(_raw(value), ptr, alignment=4)
        else:
            if not first:
                value = fx.Float32(total[cell]) + value
            total[cell] = value
        part[cell] = fx.Float32(0)
