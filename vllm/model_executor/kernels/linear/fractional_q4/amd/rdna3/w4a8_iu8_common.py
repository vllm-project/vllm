# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections.abc import Callable

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, llvm
from flydsl.expr import range_constexpr

from ..types import GROUP as GROUP

_builders: dict[tuple, tuple[Callable, int]] = {}

_compiled: dict[tuple, Callable[..., None]] = {}


def _ty(name: str):
    if name == "i8":
        return ir.IntegerType.get_signless(8)
    if name == "i16":
        return ir.IntegerType.get_signless(16)
    if name == "i32":
        return ir.IntegerType.get_signless(32)
    if name == "i64":
        return ir.IntegerType.get_signless(64)
    if name == "f32":
        return ir.F32Type.get()
    if name == "f16":
        return ir.F16Type.get()
    if name == "bf16":
        return ir.BF16Type.get()
    raise ValueError(f"Unknown MLIR type {name!r}")


def _vec(n: int, name: str):
    return ir.VectorType.get([n], _ty(name))


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _at(vec, index: int):
    return llvm.extractelement(vec, _raw(fx.Int32(index)))


def _f32(v) -> fx.Float32:
    return fx.Float32(llvm.fpext(_ty("f32"), _raw(v)))


def _fma(a: fx.Float32, b: fx.Float32, c: fx.Float32) -> fx.Float32:
    return fx.Float32(llvm.intr_fma(_raw(a), _raw(b), _raw(c)))


def _min_u32(a, b) -> fx.Uint32:
    return fx.Uint32(arith.minui(_raw(a), _raw(b)))


def _uniform_u32(v) -> fx.Uint32:
    return fx.Uint32(fx.rocdl.readfirstlane(_ty("i32"), _raw(v)))


def _uniform_i32(v) -> fx.Int32:
    return fx.Int32(fx.rocdl.readfirstlane(_ty("i32"), _raw(v)))


def _lds_barrier() -> None:
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _base(tensor):
    return fx.to_llvm_ptr(fx.get_iter(tensor))


def _gep(ptr, byte_off):
    flags = llvm.GEPNoWrapFlags.none
    if isinstance(byte_off, int):
        return llvm.getelementptr(ptr.type, ptr, [], [byte_off], _ty("i8"), flags)
    wide = llvm.zext(_ty("i64"), _raw(byte_off))
    return llvm.getelementptr(ptr.type, ptr, [wide], [-(2**31)], _ty("i8"), flags)


def _load(ptr, ty, align: int):
    return llvm.load(ty, ptr, alignment=align)


def _buf_ptr(tensor):
    return fx.get_iter(fx.rocdl.make_buffer_tensor(tensor))


def _buf_rsrc(tensor):
    return fx.rocdl.get_buffer_rsrc(_buf_ptr(tensor))


def _buf_load_v4(rsrc, voffset, soffset, hint: int = 0):
    return llvm.call_intrinsic(
        _vec(4, "i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
        [rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(hint))],
        [],
        [],
    )


def _buf_load_v4f(rsrc, voffset, soffset, hint: int = 0):
    return llvm.call_intrinsic(
        _vec(4, "f32"),
        "llvm.amdgcn.raw.ptr.buffer.load.v4f32",
        [rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(hint))],
        [],
        [],
    )


def _buf_load_v2(rsrc, voffset, soffset, hint: int = 0):
    return llvm.call_intrinsic(
        _vec(2, "i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.v2i32",
        [rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(hint))],
        [],
        [],
    )


def _buf_load_i32(rsrc, voffset, soffset, hint: int = 0):
    return llvm.call_intrinsic(
        _ty("i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.i32",
        [rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(hint))],
        [],
        [],
    )


def _buf_store_v4(vec4, rsrc, voffset, soffset) -> None:
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v4i32",
        [vec4, rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(0))],
        [],
        [],
    )


def _buf_store_v2(vec2, rsrc, voffset, soffset) -> None:
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v2i32",
        [vec2, rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(0))],
        [],
        [],
    )


def _sload_f_pair(ws_ptr, of_ptr, dw_off):
    """Load 16 FP16 scales and offsets via four scalar loads."""
    off = _uniform_i32(dw_off)
    off4 = _uniform_i32(off + fx.Int32(4))
    wlo = fx.rocdl.s_buffer_load(ws_ptr, off, count=4)
    whi = fx.rocdl.s_buffer_load(ws_ptr, off4, count=4)
    olo = fx.rocdl.s_buffer_load(of_ptr, off, count=4)
    ohi = fx.rocdl.s_buffer_load(of_ptr, off4, count=4)
    ws8 = (
        fx.Int32(wlo[0]),
        fx.Int32(wlo[1]),
        fx.Int32(wlo[2]),
        fx.Int32(wlo[3]),
        fx.Int32(whi[0]),
        fx.Int32(whi[1]),
        fx.Int32(whi[2]),
        fx.Int32(whi[3]),
    )
    of8 = (
        fx.Int32(olo[0]),
        fx.Int32(olo[1]),
        fx.Int32(olo[2]),
        fx.Int32(olo[3]),
        fx.Int32(ohi[0]),
        fx.Int32(ohi[1]),
        fx.Int32(ohi[2]),
        fx.Int32(ohi[3]),
    )
    return ws8, of8


def _wmma_iu8_wx(w_a, x_b, acc):
    """A/B-swapped GFX11 `iu8` WMMA (16x16x16): unsigned A=W u8, signed B=X i8."""
    return fx.rocdl.wmma_i32_16x16x16_iu8_(
        _vec(8, "i32"), w_a, x_b, acc, sign_a=False, sign_b=True, clamp=False
    )


def _unpack_2words(w0, w1, mask_s=None):
    """Two packed u4 words -> `v4i32` of 16 u8 codes (K ascending)."""
    mask = mask_s if mask_s is not None else fx.Uint32(0x0F0F0F0F)
    u0, u1 = fx.Uint32(w0), fx.Uint32(w1)
    out = llvm.mlir_undef(_vec(4, "i32"))
    out = llvm.insertelement(out, _raw(u0 & mask), _raw(fx.Int32(0)))
    out = llvm.insertelement(out, _raw((u0 >> fx.Uint32(4)) & mask), _raw(fx.Int32(1)))
    out = llvm.insertelement(out, _raw(u1 & mask), _raw(fx.Int32(2)))
    out = llvm.insertelement(out, _raw((u1 >> fx.Uint32(4)) & mask), _raw(fx.Int32(3)))
    return out


def _zeros_v8_i32():
    return llvm.mlir_constant(
        ir.DenseElementsAttr.get_splat(
            _vec(8, "i32"), ir.IntegerAttr.get(_ty("i32"), 0)
        )
    )


def _select_f16_from_word(word_i32, odd) -> fx.Float32:
    pair = llvm.bitcast(_vec(2, "f16"), _raw(word_i32))
    return _f32(llvm.select(odd, _at(pair, 1), _at(pair, 0)))


def _save_v4(rmem, offset: int, vec) -> None:
    for j in range_constexpr(4):
        rmem[offset + j] = fx.Int32(_at(vec, j))


def _load_v4(rmem, offset: int):
    vec = llvm.mlir_undef(_vec(4, "i32"))
    for j in range_constexpr(4):
        vec = llvm.insertelement(
            vec, _raw(fx.Int32(rmem[offset + j])), _raw(fx.Int32(j))
        )
    return vec


def _save_v4_list(rmem, offset: int, vecs) -> None:
    for i, vec in enumerate(vecs):
        _save_v4(rmem, offset + i * 4, vec)


def _rmem_set(rmem, idx: int, val) -> None:
    rmem[idx] = val


def _load_v4_list(rmem, offset: int, count: int):
    return [_load_v4(rmem, offset + i * 4) for i in range_constexpr(count)]


def _stream(t: torch.Tensor) -> fx.Stream:
    return fx.Stream(torch.cuda.current_stream(t.device))


def _strix_seg_parts(n: int) -> int:
    """Exact `int4_rdna3.w4a8()` mid-M (`M <= 256`) FP32 segment count."""
    return 1 if n > 16384 else 4


def _segment_ends(seg_parts: int, groups: int) -> tuple[int, ...]:
    if seg_parts <= 1:
        return (groups - 1,)
    short, extra = divmod(groups, seg_parts)
    ends, last = [], -1
    for part in range(seg_parts):
        last += short + (part < extra)
        ends.append(last)
    return tuple(ends)


def _run_compiled(
    key,
    launch,
    tensors,
    runtime_args,
) -> None:
    """Pointer-only FlyDSL compile/launch."""
    compiled = _compiled.get(key)
    if compiled is not None:
        compiled(*tensors, *runtime_args)
        return
    wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    compiled = flyc.compile(launch, *wrapped, *runtime_args)

    if compiled is not None:
        _compiled[key] = compiled


def _sload_prefill_pair(ws_ptr, of_ptr, dw_off):
    """Load 16 FP16 `ws` + 16 FP16 `off` via 4x `s_buffer_load_b128` (0 b256)."""
    off0 = _uniform_i32(dw_off)
    off4 = _uniform_i32(off0 + fx.Int32(4))
    w_lo = fx.rocdl.s_buffer_load(ws_ptr, off0, count=4)
    o_lo = fx.rocdl.s_buffer_load(of_ptr, off0, count=4)
    fx.rocdl.sched_barrier(0)
    w_hi = fx.rocdl.s_buffer_load(ws_ptr, off4, count=4)
    o_hi = fx.rocdl.s_buffer_load(of_ptr, off4, count=4)
    ws_v = tuple(fx.Int32(w_lo[i]) for i in range(4)) + tuple(
        fx.Int32(w_hi[i]) for i in range(4)
    )
    of_v = tuple(fx.Int32(o_lo[i]) for i in range(4)) + tuple(
        fx.Int32(o_hi[i]) for i in range(4)
    )
    return ws_v, of_v


def _prefill_zeros():
    """Runtime-opaque zero `<8 x i32>` preventing LLVM `V_WMMA_twoaddr` bug."""
    # The selected prefill grids have fewer than 2**30 workgroups.
    z = _uniform_i32(fx.Int32(_raw(fx.Uint32(fx.block_idx.x) >> fx.Uint32(30))))
    vec = llvm.mlir_undef(_vec(8, "i32"))
    for i in range_constexpr(8):
        vec = llvm.insertelement(vec, _raw(z), _raw(fx.Int32(i)))
    return vec
