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

from ...types import GROUP as GROUP

_compiled: dict[tuple, Callable[..., None]] = {}


def _ty(name: str):
    return {
        "i8": lambda: ir.IntegerType.get_signless(8),
        "i16": lambda: ir.IntegerType.get_signless(16),
        "i32": lambda: ir.IntegerType.get_signless(32),
        "i64": lambda: ir.IntegerType.get_signless(64),
        "f16": ir.F16Type.get,
        "bf16": ir.BF16Type.get,
        "f32": ir.F32Type.get,
    }[name]()


def _vec(n: int, name: str):
    return ir.VectorType.get([n], _ty(name))


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _base(tensor):
    return fx.to_llvm_ptr(fx.get_iter(tensor))


def _gep(ptr, offset):
    flags = llvm.GEPNoWrapFlags.none
    if isinstance(offset, int):
        return llvm.getelementptr(ptr.type, ptr, [], [offset], _ty("i8"), flags)
    wide = llvm.zext(_ty("i64"), _raw(offset))
    return llvm.getelementptr(ptr.type, ptr, [wide], [-(2**31)], _ty("i8"), flags)


def _load(ptr, ty, align: int):
    return llvm.load(ty, ptr, alignment=align)


def _at(vec, idx: int):
    return llvm.extractelement(vec, _raw(fx.Int32(idx)))


def _f32(val):
    return fx.Float32(llvm.fpext(_ty("f32"), _raw(val)))


def _fma(a, b, c):
    return fx.Float32(llvm.intr_fma(_raw(a), _raw(b), _raw(c)))


def _min_u32(a, b):
    return fx.Uint32(arith.minui(_raw(fx.Uint32(a)), _raw(fx.Uint32(b))))


def _uniform(v):
    return fx.Uint32(
        llvm.call_intrinsic(
            _ty("i32"), "llvm.amdgcn.readfirstlane.i32", [_raw(fx.Uint32(v))], [], []
        )
    )


def _buf_rsrc(tensor):
    return fx.rocdl.get_buffer_rsrc(fx.get_iter(fx.rocdl.make_buffer_tensor(tensor)))


def _buf_load_v4(rsrc, voffset, soffset, hint: int = 0):
    return llvm.call_intrinsic(
        _vec(4, "i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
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


def _buf_store_v4(vec4, rsrc, voffset, soffset):
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v4i32",
        [vec4, rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(0))],
        [],
        [],
    )


def _lds_barrier():
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _zeros_v8_i32():
    return llvm.mlir_constant(
        ir.DenseElementsAttr.get_splat(
            _vec(8, "i32"), ir.IntegerAttr.get(_ty("i32"), 0)
        )
    )


def _save_v4_list(rmem, offset: int, vecs):
    for i, vec in enumerate(vecs):
        for j in range_constexpr(4):
            rmem[offset + i * 4 + j] = fx.Int32(_at(vec, j))


def _load_v4_list(rmem, offset: int, count: int):
    vecs = []
    for i in range_constexpr(count):
        vec = llvm.mlir_undef(_vec(4, "i32"))
        for j in range_constexpr(4):
            vec = llvm.insertelement(
                vec, _raw(fx.Int32(rmem[offset + i * 4 + j])), _raw(fx.Int32(j))
            )
        vecs.append(vec)
    return vecs


def _seg_parts_for_n(n: int) -> int:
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


def _extra_smem_bytes(static_lds_bytes: int, lds_cap_kb: int) -> int:
    if lds_cap_kb <= 0:
        return 0
    target = int(lds_cap_kb) * 1024
    return max(0, target - static_lds_bytes)


def _stream(t: torch.Tensor) -> fx.Stream:
    return fx.Stream(torch.cuda.current_stream(t.device))


def _run_panel(
    key: tuple,
    launch: Callable,
    tensors: tuple[torch.Tensor, ...],
    runtime_args: tuple,
) -> None:
    """Compile once and dispatch via cached `CompiledFunction` (`retraces == 0`)."""
    from flydsl.utils import env as fly_env

    if fly_env.compile.compile_only:
        wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
        for w in wrapped:
            w.mark_shape_dynamic(0)
        flyc.compile(launch, *wrapped, *runtime_args)
        return

    compiled = _compiled.get(key)
    if compiled is not None:
        compiled(*tensors, *runtime_args)
        return

    wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    for w in wrapped:
        w.mark_shape_dynamic(0)
    compiled = flyc.compile(launch, *wrapped, *runtime_args)
    if compiled is not None:
        _compiled[key] = compiled
