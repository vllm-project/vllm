# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections.abc import Callable

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm

from ..common import (
    _at,
    _f32,
    _gep,
    _raw,
    _ty,
    _vec,
)

_PERMLANE_LO = 0x76543210

_PERMLANE_HI = 0xFEDCBA98 - (1 << 32)

_compiled_burst: dict[tuple, Callable[..., None]] = {}

_burst_builders: dict[tuple, tuple[Callable, int]] = {}


def _strix_extra_smem(static_lds_bytes: int, lds_cap_kb: int) -> int:
    """Dynamic LDS padding to raise total group_segment_size to `lds_cap_kb` KiB."""
    if lds_cap_kb <= 0:
        return 0
    cap_bytes = min(int(lds_cap_kb), 64) * 1024
    return max(0, cap_bytes - static_lds_bytes)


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


def _i16_ty():
    return ir.IntegerType.get_signless(16)


def _uniform_i32(value) -> fx.Int32:
    return fx.Int32(fx.rocdl.readfirstlane(_ty("i32"), _raw(value)))


def _buf_ptr(tensor):
    return fx.get_iter(fx.rocdl.make_buffer_tensor(tensor))


def _buf_rsrc(tensor):
    return fx.rocdl.get_buffer_rsrc(_buf_ptr(tensor))


def _sload4(ptr, dw_offset):
    """FlyDSL 0.5.5 compatible 128-bit scalar buffer load (`count=4`, `<= b128`)."""
    return fx.rocdl.s_buffer_load(ptr, _uniform_i32(dw_offset), count=4)


def _sload_f_pair(ws_ptr, of_ptr, dw_offset):
    """Load 16 FP16 scales + 16 FP16 offsets via four `count=4` scalar loads."""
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


def _buf_load_v4(rsrc, voffset, soffset, hint: int = 0):
    return llvm.call_intrinsic(
        _vec(4, "i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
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


def _load_x_bf16_v4(x_ptr, byte_offset):
    """128-bit global load of 8 BF16 elements (alignment=2 safe for odd BF16 ptrs)."""
    return llvm.load(_vec(4, "i32"), _gep(x_ptr, byte_offset), alignment=2)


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


def _perm(high, low, select: int):
    return fx.Uint32(
        fx.rocdl.perm_b32(fx.Uint32(high), fx.Uint32(low), fx.Uint32(select))
    )


def _unpack_nibble_quad_bf16_centered(nibbles: fx.Uint32):
    """Exact `q - 7.5` BF16 LUT unpack for 4 centered sign-mag nibbles in 4 bytes."""
    index = nibbles & fx.Uint32(0x07070707)
    low = _perm(0xF0D0B090, 0x6020C000, index)
    high = _perm(0x40404040, 0x40403F3F, index)
    high = high ^ ((nibbles << fx.Uint32(4)) & fx.Uint32(0x80808080))
    p0 = _perm(high, low, 0x05010400)
    p1 = _perm(high, low, 0x07030602)
    return _raw(p0), _raw(p1)


def _unpack_2words_bf16_v16i16(w0_i32, w1_i32):
    """2 packed centered u4 words (16 codes) ->
    `vector<16xi16>` exact BF16 `q - 7.5`.
    """
    out = llvm.mlir_undef(_vec(8, "i32"))
    for i, word_i32 in enumerate((w0_i32, w1_i32)):
        w = fx.Uint32(word_i32)
        d0, d1 = _unpack_nibble_quad_bf16_centered(w)
        d2, d3 = _unpack_nibble_quad_bf16_centered(w >> fx.Uint32(4))
        out = llvm.insertelement(out, d0, _raw(fx.Int32(4 * i + 0)))
        out = llvm.insertelement(out, d1, _raw(fx.Int32(4 * i + 1)))
        out = llvm.insertelement(out, d2, _raw(fx.Int32(4 * i + 2)))
        out = llvm.insertelement(out, d3, _raw(fx.Int32(4 * i + 3)))
    return llvm.bitcast(ir.VectorType.get([16], _i16_ty()), out)


def _pack_two_v4_to_v16i16(v_lo, v_hi):
    """Combine two `v4i32` (8+8 BF16s) into `vector<16xi16>` for GFX11 BF16 WMMA."""
    out = llvm.mlir_undef(_vec(8, "i32"))
    for i in fx.range_constexpr(4):
        out = llvm.insertelement(out, _at(v_lo, i), _raw(fx.Int32(i)))
        out = llvm.insertelement(out, _at(v_hi, i), _raw(fx.Int32(4 + i)))
    return llvm.bitcast(ir.VectorType.get([16], _i16_ty()), out)


def _wmma_bf16_wx(w_a, x_b, acc):
    """A/B-swapped GFX11 `bf16` WMMA (16x16x16): A=W cols, B=X rows.

    Lane `l` (`sub = l & 15`, `half = l >> 4`) holds activation row `sub` and,
    in slot `v` (`0..7`), output column `2 * v + half`.
    """
    return fx.rocdl.wmma_f32_16x16x16_bf16_(_vec(8, "f32"), w_a, x_b, acc)


def _zeros_v8_i32_fresh():
    """Coalescer-proof zero `v8i32` (4x `v_dual_mov_b32`, guards gfx1151 LLVM bug)."""
    out = llvm.mlir_undef(_vec(8, "i32"))
    for i in range(8):
        z = llvm.inline_asm(
            _ty("i32"),
            [],
            "v_mov_b32 $0, 0",
            "=v",
            has_side_effects=True,
            is_align_stack=False,
        )
        out = llvm.insertelement(out, z, _raw(fx.Int32(i)))
    return out


def _zeros_v8_f32_fresh():
    """Coalescer-proof zero `v8f32` for GFX11 `v_wmma_f32_16x16x16_bf16`."""
    return llvm.bitcast(_vec(8, "f32"), _zeros_v8_i32_fresh())


def _select_f16_from_word(word_i32, odd):
    """Extract even (`odd=False`) or odd (`odd=True`) FP16 from an i32 as FP32."""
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


def _save_words8(rmem, offset, words8):
    for j in fx.range_constexpr(8):
        rmem[offset + j] = fx.Int32(words8[j])


def _load_words8(rmem, offset):
    return tuple(fx.Int32(rmem[offset + j]) for j in fx.range_constexpr(8))


def _sum8_bf16_v4(v4_i32) -> fx.Float32:
    """Exact sequential FP32 sum of 8 BF16 elements matching `_group_sums(x)`."""
    chunk = llvm.bitcast(_vec(8, "bf16"), v4_i32)
    total = fx.Float32(0.0)
    for e in fx.range_constexpr(8):
        total = total + _f32(_at(chunk, e))
    return total


def _prepare_bf16_x(x: torch.Tensor) -> torch.Tensor:
    """Normalize BF16 activation stride for M=1 without cloning odd pointers."""
    m, k = x.shape
    if x.stride(1) == 1 and (m == 1 or x.stride(0) == k):
        return x.as_strided((m, k), (k, 1))
    return x.contiguous()


def _run_compiled(key, launch, tensors, dynamic_dims, runtime_args):
    from flydsl.utils import env as fly_env

    if fly_env.compile.compile_only:
        wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
        for index in dynamic_dims:
            wrapped[index].mark_shape_dynamic(0)
        flyc.compile(launch, *wrapped, *runtime_args)
        return

    compiled = _compiled_burst.get(key)
    if compiled is not None:
        compiled(*tensors, *runtime_args)
        return
    wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    for index in dynamic_dims:
        wrapped[index].mark_shape_dynamic(0)
    compiled = flyc.compile(launch, *wrapped, *runtime_args)
    if compiled is not None:
        _compiled_burst[key] = compiled


def _burst_tensors(x, qw, ws, off, out):
    """Burst kernels also write the BF16 output in pairs."""
    return (
        _prepare_bf16_x(x).reshape(-1),
        qw.reshape(-1).view(torch.int32),
        ws.reshape(-1).view(torch.int32),
        off.reshape(-1).view(torch.int32),
        out.view(-1).view(torch.int32),
    )
