# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from the GLM-5 MonoKernel of ROCm/FlyDSL#1204 (@coderfeli),
# kernels/monokernel/ops.py, and ROCm/ATOM#2435 (@XiaobingSuper),
# atom/model_ops/monokernel/ops.py (Apache-2.0 License),
# Copyright (c) 2025 FlyDSL Project Contributors.
# The gfx942 paths follow the Mistral Large 4 port (vllm#68982,
# mono/common/device/ops.py) and vllm/models/deepseek_v41/amd/mono/common/gfx942.py.

"""Common AMD expression primitives for fused model-layer kernels."""

from __future__ import annotations

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl._mlir.dialects import llvm
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from vllm.models.glm5next.amd.specialized_decode.mono.arch import GFX942

_UMAX_DPP_ASM = "\n".join(
    [
        "s_nop 1\nv_max_u32_dpp $0, $0, $0 " + control
        for control in (
            "row_shr:1 bound_ctrl:0",
            "row_shr:2 bound_ctrl:0",
            "row_shr:4 bound_ctrl:0",
            "row_shr:8 bound_ctrl:0",
            "row_bcast:15 row_mask:0xa",
            "row_bcast:31 row_mask:0xc",
        )
    ]
)


def rsrc(addr):
    return bo.create_buffer_resource_from_addr(addr)


def uniform(value):
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(value).ir_value()))


def uniform_f32(value):
    return uniform(fx.Float32(value).bitcast(fx.Int32)).bitcast(fx.Float32)


def traced(fn):
    """Apply flydsl's AST rewriting to a helper, so its `while` / `if` over
    traced values lower to scf ops. Kernels rewrite only their own body."""
    return ASTRewriter.transform(fn)


def spin_pause(sleep: int = 0) -> None:
    """Keep tagged-mailbox polling loads inside the retry loop; with `sleep` the
    wave first sleeps about 64 * sleep clocks."""
    asm = f"s_sleep {sleep}" if sleep else "s_nop 0"
    llvm.InlineAsmOp(None, [], asm, "", has_side_effects=True)


def read_lane_i32(value, lane):
    """Read one i32 from `lane` while keeping IR conversion local."""
    return fx.Int32(rocdl.readlane(T.i32, fx.Int32(value), fx.Int32(lane)))


def write_lane_i32(value, lane, vector):
    """Write one i32 into `lane` of a wave-distributed value."""
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32,
            "llvm.amdgcn.writelane.i32",
            [as_ir_value(fx.Int32(item)) for item in (value, lane, vector)],
            [],
            [],
        )
    )


def bpermute_i32(byte_offset, value):
    """Read an i32 VGPR value from the lane selected by a byte offset."""
    return fx.Int32(rocdl.ds_bpermute(T.i32, fx.Int32(byte_offset), fx.Int32(value)))


# ticks of ``mem_realtime`` a microsecond (its constant 100 MHz clock)
REALTIME_PER_US = 100


def mem_realtime():
    """Read the device-wide 64-bit realtime counter."""
    return fx.Int64(llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], []))


def _hardware_f32(name, value):
    return fx.Float32(
        llvm.call_intrinsic(T.f32, name, [fx.Float32(value).ir_value()], [], [])
    )


def rsq(value):
    return _hardware_f32("llvm.amdgcn.rsq.f32", value)


def rcp(value):
    return _hardware_f32("llvm.amdgcn.rcp.f32", value)


def exp(value):
    return _hardware_f32("llvm.amdgcn.exp2.f32", fx.Float32(value) * 1.4426950408889634)


def xshfl(value, offset):
    """Return the value from `lane ^ offset` using VALU/DPP operations."""
    if offset >= 16:
        return value.shuffle_xor(offset, 64)
    is_float = isinstance(value, fx.Float32)
    source = value.bitcast(fx.Int32) if is_float else fx.Int32(value)
    if offset == 8:
        result = fx.Int32(update_dpp_i32(source, source, 0x118, 0xF, 0xC, False))
        result = fx.Int32(update_dpp_i32(result, source, 0x108, 0xF, 0x3, False))
    elif offset == 4:
        result = fx.Int32(update_dpp_i32(source, source, 0x114, 0xF, 0xA, False))
        result = fx.Int32(update_dpp_i32(result, source, 0x104, 0xF, 0x5, False))
    elif offset == 2:
        result = fx.Int32(update_dpp_i32(source, source, 0x4E, 0xF, 0xF, False))
    else:
        result = fx.Int32(update_dpp_i32(source, source, 0xB1, 0xF, 0xF, False))
    return result.bitcast(fx.Float32) if is_float else result


def wave_umax_dpp(value):
    """Return a wave maximum through the tuned GLM/TileRT DPP schedule."""
    result = llvm.InlineAsmOp(
        T.i32, [as_ir_value(fx.Int32(value))], _UMAX_DPP_ASM, "=v,0"
    ).result
    return read_lane_i32(result, 63)


def xred(value, offset, op):
    """Combine a value with `lane ^ offset` using a symmetric operation. gfx942
    has no permlane swap and shuffles instead."""
    if offset < 16 or GFX942:
        return op(value, xshfl(value, offset))
    is_float = isinstance(value, fx.Float32)
    source = as_ir_value(value.bitcast(fx.Int32) if is_float else fx.Int32(value))
    swap = rocdl.permlane32_swap if offset == 32 else rocdl.permlane16_swap
    pair = swap(
        llvm.StructType.get_literal([T.i32, T.i32]), source, source, False, False
    )
    lhs, rhs = (fx.Int32(llvm.extractvalue(T.i32, pair, [index])) for index in range(2))
    if is_float:
        return op(lhs.bitcast(fx.Float32), rhs.bitcast(fx.Float32))
    return op(type(value)(lhs), type(value)(rhs))


def clamp_med3(value, bound):
    """min(max(value, -bound), bound) of a finite value in one v_med3_f32."""
    return fx.Float32(
        llvm.call_intrinsic(
            T.f32,
            "llvm.amdgcn.fmed3.f32",
            [as_ir_value(fx.Float32(v)) for v in (value, -bound, bound)],
            [],
            [],
        )
    )


def fp8_roundtrip(lhs, rhs):
    """Round an f32 pair through E4M3FN and return the f32 pair."""
    word = rocdl.cvt_pk_fp8_f32(T.i32, lhs, rhs, fx.Int32(0), False)
    pair_type = fx.Vector.make_type(2, fx.Float32)
    pair = fx.Vector(rocdl.cvt_pk_f32_fp8(res=pair_type, src=word, word_sel=False))
    return pair[0], pair[1]


def div_rn(value, divisor, reciprocal):
    """IEEE-rounded quotient from one exact reciprocal using Markstein refinement.

    For an infinite divisor the reciprocal is 0 and the refinement gives NaN
    (inf * 0), so the unrefined quotient (0) is kept there.
    """
    quotient = value * reciprocal
    residual = fmath.fma(-quotient, divisor, value)
    refined = fx.Float32(fmath.fma(fx.Float32(residual), reciprocal, quotient))
    bits = fx.Float32(reciprocal).bitcast(fx.Int32)
    zero = (bits & fx.Int32(0x7FFFFFFF)) == fx.Int32(0)
    return zero.select(fx.Float32(quotient), refined)


def fp8_pack4(a, b, c, d):
    """Pack four in-range FP32 values as E4M3 bytes."""
    lo = fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, a, b, fx.Int32(0), False))
    return fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, c, d, lo, True))


def f8_word(k):
    """Map an FP8 activation index to the packed LDS word order."""
    return (k // 64) * 16 + ((k % 32) // 8) * 4 + ((k % 64) // 32) * 2 + (k % 8) // 4


def mfma_bf16(a, b, c):
    """16x16x32 bf16 MFMA: lane l holds K 8 (l // 16) .. + 8 of its row in `a`
    and of its column in `b`. gfx942 runs two 16x16x16 ones, on elements 0 .. 3
    and 4 .. 7 of every lane."""
    if GFX942:
        a16 = fx.Vector(a).bitcast(fx.Int16)
        b16 = fx.Vector(b).bitcast(fx.Int16)
        for h in range(2):
            ah = fx.Vector.from_elements([a16[4 * h + i] for i in range(4)], fx.Int16)
            bh = fx.Vector.from_elements([b16[4 * h + i] for i in range(4)], fx.Int16)
            c = fx.Vector(
                rocdl.mfma_f32_16x16x16bf16_1k(T.vec(4, T.f32), [ah, bh, c, 0, 0, 0])
            )
        return c
    return fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [a, b, c]))


def _pair_i64(lo, hi):
    return fx.Vector.from_elements([fx.Int32(lo), fx.Int32(hi)], fx.Int32).bitcast(
        fx.Int64
    )[0]


def mfma_f8f8_k128(a, b, c):
    """One unscaled 16x16x128 FP8 product: `a` and `b` are a lane's 8 dwords of
    its row and column in the same K order. gfx942 runs four 16x16x32 FP8
    MFMAs on dword pairs; gfx950 one scaled MFMA with unit scales."""
    if GFX942:
        for j in range(4):
            c = fx.Vector(
                rocdl.mfma_f32_16x16x32_fp8_fp8(
                    T.vec(4, T.f32),
                    [
                        _pair_i64(a[2 * j], a[2 * j + 1]),
                        _pair_i64(b[2 * j], b[2 * j + 1]),
                        c,
                        0,
                        0,
                        0,
                    ],
                )
            )
        return c
    one = fx.Int32(127)
    return fx.Vector(
        rocdl.mfma_scale_f32_16x16x128_f8f6f4(
            T.vec(4, T.f32), [a, b, c, 0, 0, 0, one, 0, one]
        )
    )


def _fp8x2_bf16_word(word, hi):
    """Two FP8 bytes of a dword (2, 3 when `hi`) -> one dword of their bf16 on
    gfx942; exact, as bf16 holds every FNUZ e4m3 value."""
    p = fx.Vector(rocdl.cvt_pk_f32_fp8(T.vec(2, T.f32), fx.Int32(word), hi))
    return fx.Int32(
        rocdl.perm_b32(
            p[1].bitcast(fx.Int32), p[0].bitcast(fx.Int32), fx.Int32(0x07060302)
        )
    )


def fp8_to_bf16x8(word0, word1, scale=None):
    """Convert two dwords of eight FP8 values to a BF16 vector, times `scale`
    (an f32 value; 1 when omitted)."""
    if GFX942:
        assert scale is None, "gfx942 has no scaled FP8 conversion"
        words = [
            _fp8x2_bf16_word(w, hi) for w in (word0, word1) for hi in (False, True)
        ]
        return fx.Vector.from_elements(words, fx.Int32).bitcast(fx.BFloat16)
    one = as_ir_value(fx.Float32(1.0) if scale is None else scale)
    parts = []
    for word in (word0, word1):
        for half in range_constexpr(2):
            pair = fx.Vector(
                rocdl.cvt_scalef32_pk_bf16_fp8(
                    T.vec(2, T.bf16), as_ir_value(word), one, bool(half)
                )
            )
            parts += [pair[0], pair[1]]
    return fx.Vector.from_elements(parts, fx.BFloat16)


def mxfp4_to_bf16x8(word, scale):
    """Convert one packed dword of eight scaled E2M1 values to BF16."""
    assert not GFX942, "MXFP4 needs gfx950's scaled conversions"
    parts = []
    for select in range_constexpr(4):
        pair = fx.Vector(
            rocdl.cvt_scalef32_pk_bf16_fp4(
                T.vec(2, T.bf16),
                as_ir_value(word),
                as_ir_value(scale),
                select,
            )
        )
        parts += [pair[0], pair[1]]
    return fx.Vector.from_elements(parts, fx.BFloat16)
