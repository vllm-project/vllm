# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm

from ..types import GROUP as GROUP

_compiled: dict[tuple, Callable[..., None]] = {}


def _ty(name):
    return {
        "i8": lambda: ir.IntegerType.get_signless(8),
        "i32": lambda: ir.IntegerType.get_signless(32),
        "i64": lambda: ir.IntegerType.get_signless(64),
        "f16": ir.F16Type.get,
        "bf16": ir.BF16Type.get,
        "f32": ir.F32Type.get,
    }[name]()


def _vec(n, name):
    return ir.VectorType.get([n], _ty(name))


def _raw(value):
    return value.ir_value() if hasattr(value, "ir_value") else value


def _base(tensor):
    return fx.to_llvm_ptr(fx.get_iter(tensor))


def _constant_space(ptr):
    # Kernel inputs never change while the kernel runs, so uniform loads can
    # use the scalar cache (SMEM).
    return llvm.addrspacecast(llvm.PointerType.get(address_space=4), ptr)


def _gep(ptr, offset):
    """Advance by bytes: a Python int or an unsigned 32-bit value."""
    flags = llvm.GEPNoWrapFlags.none
    if isinstance(offset, int):
        return llvm.getelementptr(ptr.type, ptr, [], [offset], _ty("i8"), flags)
    wide = llvm.zext(_ty("i64"), _raw(offset))
    return llvm.getelementptr(ptr.type, ptr, [wide], [-(2**31)], _ty("i8"), flags)


def _load(ptr, kind, align):
    return llvm.load(kind, ptr, alignment=align)


def _at(vector, index):
    return llvm.extractelement(vector, _raw(fx.Int32(index)))


def _fma(a, b, c):
    return fx.Float32(llvm.intr_fma(_raw(a), _raw(b), _raw(c)))


def _min(a, b):
    return fx.Uint32(fx.arith.minui(_raw(a), _raw(b)))


def _uniform(value):
    return fx.Uint32(fx.rocdl.readfirstlane(_ty("i32"), _raw(value)))


def _f32(half):
    return fx.Float32(llvm.fpext(_ty("f32"), half))


def _dot4(weight, act, acc):
    """Acc + sum of four u8 weight codes times four i8 activations."""
    return fx.rocdl.sudot4_(
        _ty("i32"), weight, act, acc, sign_a=False, sign_b=True, clamp=False
    )


def _lds_barrier():
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _share(groups, part, parts):
    """(first group, count) of one of `parts` waves."""
    if parts == 1:
        return fx.Uint32(0), fx.Uint32(groups)
    short, extra = divmod(groups, parts)
    first = part * short + _min(part, fx.Uint32(extra))
    more = llvm.zext(_ty("i32"), _raw(part < extra))
    return first, fx.Uint32(short) + fx.Uint32(more)


def _shared_parts(elements, cap_kb):
    shared = fx.SharedAllocator()
    size = max(elements, cap_kb * 256)
    return shared.allocate(fx.Array[fx.Float32, size, 16]).peek()


def _pin_lds(allocation, size):
    # A volatile store pins the last dword, retaining the entire reservation.
    llvm.store(
        _raw(fx.Float32(0.0)),
        _gep(fx.to_llvm_ptr(allocation.ptr), (size - 1) * 4),
        alignment=4,
        volatile_=True,
    )


def _run(name, launch, tensors, dynamic, args, options, runtime=1):
    """Launch, compiling once per (device, constants). `dynamic` tensors have M rows."""
    key = (name, tensors[0].device, args[runtime:-1], tuple(options.items()))
    compiled = _compiled.get(key)
    if compiled is not None:
        compiled(*tensors, *args)
        return
    wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    for index in dynamic:
        wrapped[index].mark_shape_dynamic(0)
    compiled = flyc.compile(launch, *wrapped, *args, **options)
    if compiled is not None:
        _compiled[key] = compiled


def _stream(tensor):
    return fx.Stream(torch.cuda.current_stream(tensor.device))


def _strix_extra_smem(static_lds_bytes: int, lds_cap_kb: int) -> int:
    """Dynamic LDS padding to raise total group_segment_size to lds_cap_kb KiB.

    Used for Strix Halo (gfx1151) CU residency capping (0/16/32/64 KiB) without
    recompiling or altering any arithmetic.
    """
    if lds_cap_kb <= 0:
        return 0
    cap_bytes = min(lds_cap_kb, 64) * 1024
    return max(0, cap_bytes - static_lds_bytes)


def _gemm(name, launch, qx, xs, sx, qw, ws, off, options, extra_smem=0):
    (m, k), n = qx.shape, ws.shape[0]
    y = torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
    tensors = (qx, xs, sx, qw, ws, off, y)
    _run(
        name,
        launch,
        tensors,
        (0, 1, 2, 6),
        (m, extra_smem, n, k, _stream(qx)),
        options,
        runtime=2,
    )
    return y
