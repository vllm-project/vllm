# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/mono/device/ops.py
# atom/mono/device/ranks.py
# atom/mono/device/stamps.py
# Shared GLM helpers adapted from ROCm/aiter#6173 at 56d6390def and
# vllm-project/vllm at ca328e297b (Apache-2.0), originally
# aiter/ops/flydsl/kernels/glm5_mono/ops.py:
# Copyright (c) 2025 FlyDSL Project Contributors
# (``global_load`` and ``ld_i32`` from ATOM at 454d0e3023, by way of
# sgl-project/sglang#43984)
# ruff: noqa: E501, E741
"""Device primitives of the mono kernels: wave ops, hardware math, packing and buffer access."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from .arch import GFX942
from .plan import THREADS

# gfx94x / gfx95x cache policy bits: SC1 = device scope, SC0 | SC1 = system scope
# (peers over XGMI)
CM_DEV = 16


CM_SYS = 17


# NT = 2: nontemporal, for weights a layer reads once
CM_NT = 2


def rsrc(addr, nbytes=None):
    return bo.create_buffer_resource_from_addr(addr, num_records_bytes=nbytes)


def permlane_swap(off, x, y):
    """v_permlane{32,16}_swap on registers (x, y); returns (x', y')."""
    swap = rocdl.permlane32_swap if off == 32 else rocdl.permlane16_swap
    pr = swap(
        llvm.StructType.get_literal([T.i32, T.i32]),
        as_ir_value(fx.Int32(x)),
        as_ir_value(fx.Int32(y)),
        False,
        False,
    )
    return tuple(fx.Int32(llvm.extractvalue(T.i32, pr, [j])) for j in range(2))


def fresh(v):
    """Pass `v` through an opaque move, so LLVM does not hoist lane math into long-lived registers."""
    return fx.Int32(
        llvm.inline_asm(
            T.i32,
            [fx.Int32(v).ir_value()],
            "v_mov_b32 $0, $1",
            "=v,v",
            has_side_effects=True,
        )
    )


def uniform(v):
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v)))


def hw_rsq(x):
    """v_rsq_f32 (~1 ulp, no libm range fixups)."""
    return fx.Float32(rocdl.rsq(T.f32, fx.Float32(x).ir_value()))


def hw_rcp(x):
    return fx.Float32(rocdl.rcp(T.f32, fx.Float32(x)))


def hw_exp2(x):
    return fx.Float32(rocdl.exp2(T.f32, fx.Float32(x).ir_value()))


def xshfl(v, off):
    """Return the value of lane `lane ^ off` (power-of-two offsets only)."""
    assert off in (1, 2, 4, 8, 16, 32), off
    if off >= 16:
        return v.shuffle_xor(off, 64)
    is_f = isinstance(v, fx.Float32)
    x = v.bitcast(fx.Int32) if is_f else fx.Int32(v)
    if off == 8:
        y = fx.Int32(update_dpp_i32(x, x, 0x118, 0xF, 0xC, False))
        y = fx.Int32(update_dpp_i32(y, x, 0x108, 0xF, 0x3, False))
    elif off == 4:
        y = fx.Int32(update_dpp_i32(x, x, 0x114, 0xF, 0xA, False))
        y = fx.Int32(update_dpp_i32(y, x, 0x104, 0xF, 0x5, False))
    elif off == 2:
        y = fx.Int32(update_dpp_i32(x, x, 0x4E, 0xF, 0xF, False))
    else:
        y = fx.Int32(update_dpp_i32(x, x, 0xB1, 0xF, 0xF, False))
    return y.bitcast(fx.Float32) if is_f else y


def xred(v, off, op):
    """op(v, lane ^ off) for a symmetric op; 32 / 16 take both halves of one swap.
    gfx942 has no permlane swap: it reads lane ^ off with a shuffle instead (the
    lanes then see op(a, b) or op(b, a): the same value for the commutative ops
    used here, add and max)."""
    if off < 16 or GFX942:
        return op(v, xshfl(v, off))
    is_f = isinstance(v, fx.Float32)
    x = v.bitcast(fx.Int32) if is_f else fx.Int32(v)
    a, b = permlane_swap(off, x, x)
    if is_f:
        return op(a.bitcast(fx.Float32), b.bitcast(fx.Float32))
    return op(type(v)(a), type(v)(b))


def _add(a, b):
    return a + b


def butterfly(v, offsets, op=_add):
    """Butterfly reduction over the xor offsets in the given order (the order sets the result bits)."""
    for off in offsets:
        v = xred(v, off, op)
    return v


def wave_umax(v):
    """Unsigned wave maximum, returned as i32 bits for packed routing keys."""
    return fx.Int32(fx.coop.warp_reduce(fx.Uint32(v), fx.ReductionOp.MAX, width=64))


def global_ptr(addr, words=1):
    """An i32 global pointer with the alignment promised by a word access."""
    return fx.inttoptr(
        fx.Pointer[fx.Int32, fx.AddressSpace.Global, 4 * words].ir_type,
        fx.Int64(addr),
    )


def wave_sum(v):
    return butterfly(v, (32, 16, 8, 4, 2, 1))


def global_load(addr, words=1, nt=False):
    """`words` i32 (1, 2 or 4) at the 64-bit global address `addr`: a pool past
    4 GiB is reached only this way (a buffer load's offset is 32 bits). `nt`:
    nontemporal."""
    return fx.generic_load(global_ptr(addr, words), count=words, nontemporal=nt)


def ld_i32(ptr, i, cm=0):
    """Word `i` of a buffer, an Int32 load (cache policy `cm`)."""
    return fx.Int32(
        bo.buffer_load(rsrc(ptr), i, vec_width=1, dtype=T.i32, cache_modifier=cm)
    )


LOAD_BATCH = 4  # rounds of a strided loop whose loads go out together


def first_rounds(tid, n, load, batch=LOAD_BATCH):
    """`batched_rounds`' first batch of loads, issued ahead of a wait they do not
    depend on (pass them as its `first`)."""
    rounds = -(-n // THREADS)
    return [load(fx.min(tid + THREADS * i, n - 1)) for i in range(min(batch, rounds))]


@flyc.jit
def batched_rounds(tid, n, load, use, batch=LOAD_BATCH, first=None):
    """Strided CTA loop over v < n: `batch` rounds of `load(v)` issued before each
    `use`. `first`: the first batch's loads, already issued (`first_rounds`)."""
    rounds = -(-n // THREADS)
    assert first is None or len(first) == min(batch, rounds), (len(first), n)
    for b0 in range_constexpr(0, rounds, batch):
        idx = range(b0, min(b0 + batch, rounds))
        if const_expr(b0 == 0 and first is not None):
            got = first
        else:
            got = [load(fx.min(tid + THREADS * i, n - 1)) for i in idx]
        for i, g in zip(idx, got):
            v = tid + THREADS * i
            if v < n:
                use(v, g)


def ballot(pred):
    """The wave's lanes where `pred` holds, a bit a lane."""
    return fx.Int64(rocdl.ballot(T.i64, pred))


def load_ptr64(table, i):
    """Load entry `i` of an i64 table, wave-uniform."""
    pw = fx.Vector(bo.buffer_load(rsrc(table), i * 2, vec_width=2, dtype=T.i32))
    return (fx.Int64(uniform(pw[1])) << 32) | fx.Int64(fx.Uint32(uniform(pw[0])))


def bf16_round(a):
    return fx.Float32(fx.Float32(a).to(fx.BFloat16))


def bf16_pair(a, b):
    """Two f32 -> one f32-typed word holding (bf16(a), bf16(b))."""
    return (
        fx.Vector.from_elements([a, b], fx.Float32)
        .to(fx.BFloat16)
        .bitcast(fx.Float32)[0]
    )


def bf_lo(w):
    """The f32 of a packed bf16 pair word's low half."""
    return (w << 16).bitcast(fx.Float32)


def bf_hi(w):
    """The f32 of a packed bf16 pair word's high half."""
    return (w & fx.Int32(-65536)).bitcast(fx.Float32)


def bf2_f32(w):
    """Packed bf16 pair word -> (f32 low, f32 high)."""
    return bf_lo(w), bf_hi(w)


def clock():
    """Read the device-wide 64-bit realtime counter."""
    return fx.Int64(llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], []))


def mxfp4_to_bf16x8(word, scale):
    """Convert one packed dword of eight scaled E2M1 values to BF16."""
    parts = []
    for select in range_constexpr(4):
        pair = fx.Vector(
            rocdl.cvt_scalef32_pk_bf16_fp4(
                T.vec(2, T.bf16),
                word,
                scale,
                select,
            )
        )
        parts += [pair[0], pair[1]]
    return fx.Vector.from_elements(parts, fx.BFloat16)


def hw_exp(value):
    """e^x as the hardware exp2 of x * log2(e)."""
    return hw_exp2(fx.Float32(value) * 1.4426950408889634)


def fp8_roundtrip(lhs, rhs):
    """Round an f32 pair through E4M3FN and return the f32 pair."""
    word = rocdl.cvt_pk_fp8_f32(T.i32, lhs, rhs, fx.Int32(0), False)
    pair_type = fx.Vector.make_type(2, fx.Float32)
    pair = fx.Vector(rocdl.cvt_pk_f32_fp8(res=pair_type, src=word, word_sel=False))
    return pair[0], pair[1]
