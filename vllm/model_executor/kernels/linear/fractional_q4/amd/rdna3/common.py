# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.utils import env as fly_env

from ..types import GROUP as GROUP

_PERMLANE_LO = 0x76543210
_PERMLANE_HI = 0xFEDCBA98 - (1 << 32)

_compiled: dict[tuple, Callable[..., None]] = {}


def _ty(name):
    return {
        "i8": lambda: ir.IntegerType.get_signless(8),
        "i16": lambda: ir.IntegerType.get_signless(16),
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


def _gep64(ptr, byte_off_i64):
    flags = llvm.GEPNoWrapFlags.none
    if isinstance(byte_off_i64, int):
        return llvm.getelementptr(ptr.type, ptr, [], [byte_off_i64], _ty("i8"), flags)
    return llvm.getelementptr(
        ptr.type, ptr, [_raw(byte_off_i64)], [-(2**31)], _ty("i8"), flags
    )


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


def _uniform_i32(value) -> fx.Int32:
    return fx.Int32(fx.rocdl.readfirstlane(_ty("i32"), _raw(value)))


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


def _f32(half):
    return fx.Float32(llvm.fpext(_ty("f32"), _raw(half)))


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


def _seg_parts_for_n(n: int) -> int:
    """FP32 reduction segment count shared by both activation precisions."""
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


def _at_segment_end(group, ends):
    match = group == ends[0]
    for end in ends[1:]:
        match = match | (group == end)
    return match


def _accumulate_segment(part, total, lds_ptr, base, cells, *, first, lane=0):
    """Fold one FP32 segment in order, keeping cold totals in LDS on large tiles."""
    for cell in range(cells):
        value = fx.Float32(part[cell])
        if lds_ptr is not None:
            # Staged BF16 keeps the base uniform and indexes by lane here.
            ptr = _gep(lds_ptr, base + (cell * 32 + lane) * 4)
            if not first:
                value = fx.Float32(_load(ptr, _ty("f32"), 4)) + value
            llvm.store(_raw(value), ptr, alignment=4)
        else:
            if not first:
                value = fx.Float32(total[cell]) + value
            total[cell] = value
        part[cell] = fx.Float32(0)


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


def _jit_per_device(launch):
    """Keep FlyDSL's in-memory HIP module handles local to their device.

    A JIT function caches artifacts by target architecture. Even with
    separate compiled callables, reusing it on a second GPU of the same
    architecture can launch a module loaded on the first GPU.
    """

    @cache
    def on_device(_device):
        return flyc.jit(launch)

    return on_device


def _run(launch, tensors, args, *, dynamic=None, runtime=None, **options):
    """Cache a factory launcher by device, or a generic launcher by its constants.

    Flat tensor arguments have dynamic length by default. Generic launchers
    place constants after the runtime arguments and before the stream.
    """
    device = tensors[0].device
    key = (launch, device)
    if runtime is not None:
        key += (args[runtime:-1], tuple(options.items()))
    compiled = _compiled.get(key)
    if compiled is not None and not fly_env.compile.compile_only:
        compiled(*tensors, *args)
        return
    wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    if dynamic is None:
        dynamic = range(len(tensors))
    for index in dynamic:
        wrapped[index].mark_shape_dynamic(0)
    compiled = flyc.compile(launch(device), *wrapped, *args, **options)
    if compiled is not None and not fly_env.compile.compile_only:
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


def _gemm(launch, qx, xs, sx, qw, ws, off, options, extra_smem=0):
    (m, k), n = qx.shape, ws.shape[0]
    y = torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
    tensors = (qx, xs, sx, qw, ws, off, y)
    _run(
        launch,
        tensors,
        (m, extra_smem, n, k, _stream(qx)),
        dynamic=(0, 1, 2, 6),
        runtime=2,
        **options,
    )
    return y
