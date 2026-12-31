# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W4A8 and W4A16 kernels for fractional_q4 weights on RDNA 4.

A signed INT8 activation is `16 * high + low`, with a signed and an unsigned
nibble. Both nibbles meet the packed UINT4 weights in
`v_wmma_i32_16x16x32_iu4`, so weights go from memory to the instruction without
unpacking. The high nibbles of a K256 group run first; shifting the accumulator
left by four bits before the low nibbles run gives the exact INT32 dot product.
One or two rows use `v_dot4_i32_iu8` on the same weight layout instead.

Every path rounds in the same order, so a row does not depend on how many other
rows run with it:

    part = fma(ws, fma(off, sx, dot), part)     over the groups of a segment
    y = bf16(xs * (0 + part_0 + part_1 + ...))  over the segments, in order
"""

import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl._mlir.dialects import math as fmath

# `pack` keeps 32 outputs together. One K256 group of such a strip has 4,096
# bytes of codes, 64 of scales and 64 of offsets.
_CODE_BYTES, _FACTOR_BYTES = 4096, 64
_LOW, _HIGH = 0x0F0F0F0F, 0xF0F0F0F0 - (1 << 32)


def _i32(value):
    return fx.Int32(value).ir_value()


def _uniform(value):
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(i32, "llvm.amdgcn.readfirstlane.i32", [_i32(value)], [], [])
    )


def _flag(value: bool):
    i1 = ir.IntegerType.get_signless(1)
    return llvm.mlir_constant(ir.IntegerAttr.get(i1, int(value)))


def _lane_id():
    i32 = ir.IntegerType.get_signless(32)
    raw = llvm.call_intrinsic(i32, "llvm.amdgcn.mbcnt.lo", [_i32(-1), _i32(0)], [], [])
    # Prevent LLVM from CSE'ing mbcnt_lo back to prologue threadIdx.x (v0),
    # which would keep v0 live across the entire K-loop.
    res = llvm.inline_asm(i32, [raw], "", "=v,0", has_side_effects=True)
    return fx.Int32(res[0] if isinstance(res, (list, tuple)) else res)


def _bf16_pair(v0, v1):
    i16 = ir.IntegerType.get_signless(16)
    i32 = ir.IntegerType.get_signless(32)
    b0 = llvm.zext(i32, llvm.bitcast(i16, v0.to(fx.BFloat16).ir_value()))
    b1 = llvm.zext(i32, llvm.bitcast(i16, v1.to(fx.BFloat16).ir_value()))
    return fx.Int32(b0) | (fx.Int32(b1) << 16)


def _load_f16_raw(ptr, offset, soffset=0):
    """One FP16 value kept raw so the load stays asynchronous across WMMAs."""
    args = [fx.rocdl.get_buffer_rsrc(ptr), _i32(offset), _i32(soffset), _i32(0)]
    return fx.Float16(
        llvm.call_intrinsic(
            ir.F16Type.get(), "llvm.amdgcn.raw.ptr.buffer.load.f16", args, [], []
        )
    )


def _f16_to_f32(value):
    return fx.Float32(llvm.fpext(fx.Float32.ir_type, value.ir_value()))


def _wmma_iu8(a, b, acc, sign_a: bool, sign_b: bool):
    v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))
    a, b = [fx.Vector.from_elements(v, fx.Int32).ir_value() for v in (a, b)]
    res = fx.rocdl.wmma_i32_16x16x16_iu8_(
        v8, a, b, acc.ir_value(), sign_a=sign_a, sign_b=sign_b, clamp=False
    )
    return fx.Vector(res, shape=8, dtype=fx.Int32)


def _load(ptr, offset, width: int = 4, hint: int = 0, soffset=0):
    i32 = ir.IntegerType.get_signless(32)
    ty = i32 if width == 1 else ir.VectorType.get([width], i32)
    name = "i32" if width == 1 else f"v{width}i32"
    args = [fx.rocdl.get_buffer_rsrc(ptr), _i32(offset), _i32(soffset), _i32(hint)]
    res = llvm.call_intrinsic(
        ty, f"llvm.amdgcn.raw.ptr.buffer.load.{name}", args, [], []
    )
    return fx.Int32(res) if width == 1 else fx.Vector(res, shape=width, dtype=fx.Int32)


def _store4(ptr, offset, words):
    vec = fx.Vector.from_elements(words, fx.Int32)
    args = [
        vec.ir_value(),
        fx.rocdl.get_buffer_rsrc(ptr),
        _i32(offset),
        _i32(0),
        _i32(0),
    ]
    llvm.call_intrinsic(None, "llvm.amdgcn.raw.ptr.buffer.store.v4i32", args, [], [])


def _fma(a, b, c):
    return fx.Float32(
        fmath.fma(
            fx.Float32(a).ir_value(), fx.Float32(b).ir_value(), fx.Float32(c).ir_value()
        )
    )


def _bits_f32(word):
    return fx.Int32(word).bitcast(fx.Float32)


def _load_f16(ptr, offset):
    """One FP16 value as FP32."""
    args = [fx.rocdl.get_buffer_rsrc(ptr), _i32(offset), _i32(0), _i32(0)]
    name = "llvm.amdgcn.raw.ptr.buffer.load.f16"
    half = llvm.call_intrinsic(ir.F16Type.get(), name, args, [], [])
    return fx.Float32(llvm.fpext(fx.Float32.ir_type, half))


def _code_offset(tile, k: int, block, pos):
    """Byte offset of 16 bytes: 32 codes of output `16 * tile + pos`."""
    return tile // 2 * (k * 16) + block * 512 + (tile % 2 * 16 + pos) * 16


def _factor_offset(tile, groups: int, pos):
    return tile // 2 * (groups * _FACTOR_BYTES) + (tile % 2 * 16 + pos) * 2


def _wmma_iu4(a, b, acc, signed: bool):
    v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))
    a, b = [fx.Vector.from_elements(v, fx.Int32).ir_value() for v in (a, b)]
    res = fx.rocdl.wmma_i32_16x16x32_iu4_(
        v8, a, b, acc.ir_value(), sign_a=signed, sign_b=False, clamp=False
    )
    return fx.Vector(res, shape=8, dtype=fx.Int32)


def _dot4(a, b, acc):
    """INT8 a times UINT8 b, four at a time."""
    args = [_flag(True), _i32(a), _flag(False), _i32(b), _i32(acc), _flag(False)]
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(llvm.call_intrinsic(i32, "llvm.amdgcn.sudot4", args, [], []))


def _nibbles(words):
    """16 INT8 values -> their high and low nibbles, in the weights' order."""
    high, low = [], []
    for d0, d1 in (words[:2], words[2:]):
        high.append(((d0 >> 4) & _LOW) | (d1 & _HIGH))
        low.append((d0 & _LOW) | ((d1 << 4) & _HIGH))
    return high, low


def _lds(shared, count: int, dtype):
    arr = shared.allocate(fx.Array[dtype, count, 16]).peek()
    return arr.ptr, arr.view(fx.make_layout((count,), (1,)))


def _barrier():
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _buffers(*tensors):
    return [fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in tensors]


def _sload4(ptr, offset):
    """FlyDSL 0.5.5 native 128-bit scalar load (`count=4` ONLY -> `sMax <= 128`)."""
    vec = fx.rocdl.s_buffer_load(ptr, _uniform(offset), count=4)
    return (fx.Int32(vec[0]), fx.Int32(vec[1]), fx.Int32(vec[2]), fx.Int32(vec[3]))


def _sload1(ptr, offset):
    """FlyDSL 0.5.5 native 32-bit scalar load (`count=1`)."""
    return fx.Int32(fx.rocdl.s_buffer_load(ptr, _uniform(offset), count=1))


def _unpack_f16_pair(word):
    v2f16 = ir.VectorType.get([2], ir.F16Type.get())
    pair = llvm.bitcast(v2f16, _i32(word))
    f0 = fx.Float32(llvm.fpext(fx.Float32.ir_type, llvm.extractelement(pair, _i32(0))))
    f1 = fx.Float32(llvm.fpext(fx.Float32.ir_type, llvm.extractelement(pair, _i32(1))))
    return f0, f1


def _wmma_iu4_ab(w2, x2, acc, signed_x: bool):
    """A/B-swapped `v_wmma_i32_16x16x32_iu4`: A_hw=W (uint4), B_hw=X (int4/uint4).

    Each lane `(half = lane // 16, pos = lane % 16)` accumulates 1 output row
    (`row = pos`) x 8 contiguous output columns (`col = half*8 .. half*8 + 7`).
    """
    v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))
    a_v = fx.Vector.from_elements(w2, fx.Int32).ir_value()
    b_v = fx.Vector.from_elements(x2, fx.Int32).ir_value()
    res = fx.rocdl.wmma_i32_16x16x32_iu4_(
        v8, a_v, b_v, acc.ir_value(), sign_a=False, sign_b=signed_x, clamp=False
    )
    return fx.Vector(res, shape=8, dtype=fx.Int32)


def _w4a8_args(qx, xs, sx, qw, ws, off, out):
    """Flat buffers shared by the W4A8 launchers. Out uses the kernel's store type."""
    return (
        qx.view(-1).view(torch.int32),
        xs,
        sx.view(-1),
        qw.view(-1).view(torch.int32),
        ws.view(-1),
        off.view(-1),
        out.view(-1),
        qx.shape[0],
        ws.shape[0],
    )
