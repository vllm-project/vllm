# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm

from .common import (
    _at,
    _f32,
    _raw,
    _ty,
    _uniform_i32,
    _vec,
)


def _buf_ptr(tensor):
    return fx.get_iter(fx.rocdl.make_buffer_tensor(tensor))


def _buf_rsrc(tensor):
    return fx.rocdl.get_buffer_rsrc(_buf_ptr(tensor))


def _sload_f_pair(ws_ptr, of_ptr, dw_offset, *, interleave=True, barrier=False):
    """Load 16 scales and offsets in four 128-bit scalar loads.

    The rolling pipelines separate the two halves with a scheduling
    barrier to prevent LLVM from merging adjacent scalar loads.
    """
    lo = _uniform_i32(dw_offset)
    hi = _uniform_i32(lo + 4)
    ws_lo = fx.rocdl.s_buffer_load(ws_ptr, lo, count=4)
    if interleave:
        of_lo = fx.rocdl.s_buffer_load(of_ptr, lo, count=4)
        if barrier:
            fx.rocdl.sched_barrier(0)
        ws_hi = fx.rocdl.s_buffer_load(ws_ptr, hi, count=4)
    else:
        ws_hi = fx.rocdl.s_buffer_load(ws_ptr, hi, count=4)
        of_lo = fx.rocdl.s_buffer_load(of_ptr, lo, count=4)
    of_hi = fx.rocdl.s_buffer_load(of_ptr, hi, count=4)
    return (
        tuple(fx.Int32(v[i]) for v in (ws_lo, ws_hi) for i in range(4)),
        tuple(fx.Int32(v[i]) for v in (of_lo, of_hi) for i in range(4)),
    )


def _buf_load(rsrc, voffset, soffset, hint, kind, width=1):
    ty = _ty(kind) if width == 1 else _vec(width, kind)
    suffix = kind if width == 1 else f"v{width}{kind}"
    return llvm.call_intrinsic(
        ty,
        f"llvm.amdgcn.raw.ptr.buffer.load.{suffix}",
        [rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(hint))],
        [],
        [],
    )


def _buf_load_v4(rsrc, voffset, soffset, hint=0):
    return _buf_load(rsrc, voffset, soffset, hint, "i32", 4)


def _buf_load_v2(rsrc, voffset, soffset, hint=0):
    return _buf_load(rsrc, voffset, soffset, hint, "i32", 2)


def _buf_load_i32(rsrc, voffset, soffset, hint=0):
    return _buf_load(rsrc, voffset, soffset, hint, "i32")


def _buf_load_v4f(rsrc, voffset, soffset, hint=0):
    return _buf_load(rsrc, voffset, soffset, hint, "f32", 4)


def _buf_load_f16(rsrc, voffset, soffset, hint=0):
    return _f32(_buf_load(rsrc, voffset, soffset, hint, "f16"))


def _buf_store(vec, rsrc, voffset, soffset, width):
    llvm.call_intrinsic(
        None,
        f"llvm.amdgcn.raw.ptr.buffer.store.v{width}i32",
        [vec, rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(0))],
        [],
        [],
    )


def _buf_store_v4(vec4, rsrc, voffset, soffset):
    _buf_store(vec4, rsrc, voffset, soffset, 4)


def _buf_store_v2(vec2, rsrc, voffset, soffset):
    _buf_store(vec2, rsrc, voffset, soffset, 2)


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
