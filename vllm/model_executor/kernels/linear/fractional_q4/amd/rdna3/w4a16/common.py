# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl._mlir.dialects import math as fmath
from flydsl.expr import range_constexpr

from ...types import GROUP as GROUP

_CODE_BYTES = 4096


def _ty(name: str):
    return {
        "i16": lambda: ir.IntegerType.get_signless(16),
        "i32": lambda: ir.IntegerType.get_signless(32),
        "i64": lambda: ir.IntegerType.get_signless(64),
        "f16": ir.F16Type.get,
        "bf16": ir.BF16Type.get,
        "f32": ir.F32Type.get,
    }[name]()


def _vec(n: int, name: str):
    return ir.VectorType.get([n], _ty(name))


def _raw(value):
    return value.ir_value() if hasattr(value, "ir_value") else value


def _i32(value):
    return fx.Int32(value).ir_value()


def _base(tensor):
    return fx.to_llvm_ptr(fx.get_iter(tensor))


def _gep32(ptr, byte_offset_u32):
    flags = llvm.GEPNoWrapFlags.none
    if isinstance(byte_offset_u32, int):
        return llvm.getelementptr(
            ptr.type, ptr, [], [byte_offset_u32], ir.IntegerType.get_signless(8), flags
        )
    wide = llvm.zext(_ty("i64"), _raw(byte_offset_u32))
    return llvm.getelementptr(
        ptr.type, ptr, [wide], [-(2**31)], ir.IntegerType.get_signless(8), flags
    )


def _gep64(ptr, byte_offset_i64):
    flags = llvm.GEPNoWrapFlags.none
    if isinstance(byte_offset_i64, int):
        return llvm.getelementptr(
            ptr.type, ptr, [], [byte_offset_i64], ir.IntegerType.get_signless(8), flags
        )
    return llvm.getelementptr(
        ptr.type,
        ptr,
        [_raw(byte_offset_i64)],
        [-(2**31)],
        ir.IntegerType.get_signless(8),
        flags,
    )


def _at(vector, index: int):
    return llvm.extractelement(vector, _i32(index))


def _fma(a, b, c) -> fx.Float32:
    return fx.Float32(
        fmath.fma(
            fx.Float32(a).ir_value(),
            fx.Float32(b).ir_value(),
            fx.Float32(c).ir_value(),
        )
    )


def _min_u32(a, b) -> fx.Uint32:
    return fx.Uint32(fx.arith.minui(_raw(fx.Uint32(a)), _raw(fx.Uint32(b))))


def _uniform_u32(value) -> fx.Uint32:
    return fx.Uint32(fx.rocdl.readfirstlane(_ty("i32"), _raw(value)))


def _uniform_i32(value) -> fx.Int32:
    return fx.Int32(fx.rocdl.readfirstlane(_ty("i32"), _raw(value)))


def _buf_ptr(tensor):
    return fx.get_iter(fx.rocdl.make_buffer_tensor(tensor))


def _buf_rsrc(tensor):
    return fx.rocdl.get_buffer_rsrc(_buf_ptr(tensor))


def _buf_load_v4(rsrc, voffset, soffset, hint: int = 0):
    return llvm.call_intrinsic(
        _vec(4, "i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
        [rsrc, _raw(voffset), _raw(soffset), _i32(hint)],
        [],
        [],
    )


def _load_x_bf16_v4_64(x_ptr, byte_off_i64):
    """128-bit 64-bit-indexed global load of 8 BF16s (align=2 safe for odd ptrs)."""
    return llvm.load(_vec(4, "i32"), _gep64(x_ptr, byte_off_i64), alignment=2)


def _store_y_bf16_v4_64(vec4, y_ptr, byte_off_i64):
    """128-bit 64-bit-indexed coalesced BF16 store (8 BF16s = 16 bytes)."""
    llvm.store(vec4, _gep64(y_ptr, byte_off_i64), alignment=16)


def _sload4(ptr, dw_offset):
    """FlyDSL 0.5.5 128-bit scalar buffer load (`count=4`, strictly `sMax <= 128`)."""
    return fx.rocdl.s_buffer_load(ptr, _uniform_i32(dw_offset), count=4)


def _sload_f_pair(ws_ptr, of_ptr, dw_offset, *, interleave):
    """Load 16 FP16 scales + 16 FP16 offsets via four `count=4` scalar loads.

    Interleaving `ws_lo`, `of_lo`, `ws_hi`, `of_hi` with a `sched_barrier` prevents
    LLVM from merging two adjacent `s_buffer_load_b128` into `s_buffer_load_b256`.
    """
    off_lo = _uniform_i32(dw_offset)
    off_hi = _uniform_i32(off_lo + fx.Int32(4))
    ws_lo = _sload4(ws_ptr, off_lo)
    of_lo = _sload4(of_ptr, off_lo)
    if interleave:
        fx.rocdl.sched_barrier(0)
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


def _lds_barrier():
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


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


def _f32_from_bf16(val) -> fx.Float32:
    return fx.Float32(llvm.fpext(_ty("f32"), _raw(val)))


def _f32_from_f16(val) -> fx.Float32:
    return fx.Float32(llvm.fpext(_ty("f32"), _raw(val)))


def _select_f16_from_word(word_i32, odd) -> fx.Float32:
    pair = llvm.bitcast(_vec(2, "f16"), _raw(word_i32))
    return _f32_from_f16(llvm.select(odd, _at(pair, 1), _at(pair, 0)))


def _sum8_bf16_v4(v4_i32) -> fx.Float32:
    """Exact sequential FP32 sum of 8 BF16 elements matching `_group_sums(x)`."""
    chunk = llvm.bitcast(_vec(8, "bf16"), v4_i32)
    total = fx.Float32(0.0)
    for e in range_constexpr(8):
        total = total + _f32_from_bf16(_at(chunk, e))
    return total


def _save_v4(rmem, offset: int, vec4):
    for j in range_constexpr(4):
        rmem[offset + j] = fx.Int32(_at(vec4, j))


def _load_v4(rmem, offset: int):
    vec = llvm.mlir_undef(_vec(4, "i32"))
    for j in range_constexpr(4):
        vec = llvm.insertelement(vec, _raw(fx.Int32(rmem[offset + j])), _i32(j))
    return vec


def _segment_ends(seg_parts: int, groups: int) -> tuple[int, ...]:
    """Exact group end indices matching `int4_rdna3_kernels._share(groups, p,
    seg_parts)`.
    """
    if seg_parts <= 1:
        return (groups - 1,)
    short, extra = divmod(groups, seg_parts)
    ends, last = [], -1
    for part in range(seg_parts):
        last += short + (part < extra)
        ends.append(last)
    return tuple(ends)


def _seg_parts_for_n(n: int) -> int:
    """Fixed per-N FP32 segment count (`1 if N > 16384 else 4`), independent of M."""
    return 1 if n > 16384 else 4


def _strix_extra_smem(static_lds_bytes: int, lds_cap_kb: int) -> int:
    if lds_cap_kb <= 0:
        return 0
    cap_bytes = min(int(lds_cap_kb), 64) * 1024
    return max(0, cap_bytes - static_lds_bytes)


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
