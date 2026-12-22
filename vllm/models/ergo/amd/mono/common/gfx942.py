# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx942 (MI300X, MI325X) replacements for the gfx950 instructions the Ergo
mono kernels use, after `deepseek_v41.amd.mono.common.gfx942`.

FP8 on gfx942 is FNUZ: a byte stands for half the value the same bits stand
for in OCP e4m3, and 0x80 is NaN instead of -0. The launch keeps its MXFP8
activations as on gfx950, OCP bit patterns with OCP scale codes, except that
no byte is 0x80: `fp8x2` converts half the scaled value with the FNUZ
conversion, which gives the OCP bit pattern and no negative zero. The factor
of two is made up where the bytes are multiplied (`fp4_block`).

gfx942 has no scaled MFMA. The routed experts run one
`v_mfma_f32_16x16x32_fp8_fp8` a 32-wide K block (one MX scale block) with a
zero accumulator, and add the result times the block's scale factors. A lane
holds 8 bytes of each block: K 8 (lane / 16) .. + 8 of the block, for its row
(A) or column (B).
"""

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import math as fmath
from flydsl.expr import rocdl
from flydsl.expr.typing import T

# 0x80808080 and 0x7F7F7F7F as signed 32-bit constants.
SIGN_BYTES = -0x7F7F7F80
MAG_BYTES = 0x7F7F7F7F
# The largest FNUZ e4m3 magnitude with the bit pattern of an OCP e4m3 number
# (0x7E, OCP 448): 0x7F is 240 in FNUZ and NaN in OCP.
FNUZ_OCP_MAX = 224.0
FNUZ_MAX = 240.0


def mfma_bf16_k32(a, b, c):
    """The 16x16x32 bf16 product of gfx950's `mfma_f32_16x16x32_bf16` as two
    16x16x16 bf16 MFMAs: lane l holds K 8 (l // 16) .. + 8 in `a` and
    `b` (8 bf16 each). The first MFMA takes elements 0 .. 3 of every lane,
    the second elements 4 .. 7, so together they cover all 32 K."""
    a16 = fx.Vector(a).bitcast(fx.Int16)
    b16 = fx.Vector(b).bitcast(fx.Int16)
    for h in range(2):
        ah = fx.Vector.from_elements([a16[4 * h + i] for i in range(4)], fx.Int16)
        bh = fx.Vector.from_elements([b16[4 * h + i] for i in range(4)], fx.Int16)
        c = fx.Vector(
            rocdl.mfma_f32_16x16x16bf16_1k(T.vec(4, T.f32), [ah, bh, c, 0, 0, 0])
        )
    return c


def pair_i64(lo, hi):
    """Two dwords as the 64-bit operand of an FP8 MFMA, lo in the low half."""
    return fx.Vector.from_elements([fx.Int32(lo), fx.Int32(hi)], fx.Int32).bitcast(
        fx.Int64
    )[0]


def mfma_fp8(a, b, c):
    """One v_mfma_f32_16x16x32_fp8_fp8: A and B are a lane's 8 FNUZ bytes as
    an i64 (`pair_i64`), C a Vector of 4 f32."""
    return fx.Vector(
        rocdl.mfma_f32_16x16x32_fp8_fp8(T.vec(4, T.f32), [a, b, c, 0, 0, 0])
    )


def pin_acc(acc):
    """The 4 accumulator values of a lane through opaque moves with side
    effects. An unrolled GEMV loop pins its accumulators after each step: the
    step's FMAs must then finish before the moves, and the next step's MFMAs
    cannot move above them. Without it LLVM runs every MFMA of the loop first
    and the scaling FMAs at the end, which needs a register for each MFMA
    result and spills them all."""
    return fx.Vector.from_elements(
        [
            fx.Float32(
                llvm.inline_asm(
                    T.f32,
                    [fx.Float32(acc[i]).ir_value()],
                    "v_mov_b32 $0, $1",
                    "=v,v",
                    has_side_effects=True,
                )
            )
            for i in range(4)
        ],
        fx.Float32,
    )


def ocp_to_fnuz(w):
    """Four e4m3 bytes with every 0x80 (OCP's -0, the FNUZ NaN) cleared to
    0x00. A byte's magnitude plus 0x7F carries into its sign bit exactly when
    the magnitude is not zero, without reaching the next byte, so the sign
    survives only on nonzero bytes."""
    w = fx.Int32(w)
    nonzero = ((w & MAG_BYTES) + MAG_BYTES) & SIGN_BYTES
    return w & (nonzero | MAG_BYTES)


def fp4x8_fnuz(w):
    """Eight e2m1 values in a dword (value i in bits 4 i .. 4 i + 3: four
    checkpoint bytes) -> two dwords of FNUZ e4m3 bytes: (values 0, 2, 4, 6)
    and (values 1, 3, 5, 7).

    Each byte is the e2m1 value times 2^-7, exactly, the subnormal 0.5
    included: the e2m1 sign goes to bit 7 and its exponent and mantissa bits
    to bits 4 .. 2, which are the low two exponent bits and the top mantissa
    bit of e4m3 with bias 8. A negative zero nibble (0x8) would give 0x80, the
    FNUZ NaN, so the weights must not hold one (`weights942.fp4_in_place`
    rewrites them to +0, which changes no product)."""
    w = fx.Int32(w)
    even = ((w << 2) & 0x1C1C1C1C) | ((w << 4) & SIGN_BYTES)
    odd = ((w >> 2) & 0x1C1C1C1C) | (w & SIGN_BYTES)
    return even, odd


def code_f32(word, i):
    """2^(c - 127) as f32 for the e8m0 code c in byte i of the dword `word`:
    its f32 bits are c << 23, one SDWA shift that reads the byte."""
    return fx.Float32(
        llvm.inline_asm(
            T.f32,
            [fx.Int32(word).ir_value()],
            "v_lshlrev_b32_sdwa $0, 23, $1 dst_sel:DWORD dst_unused:UNUSED_PAD"
            f" src0_sel:DWORD src1_sel:BYTE_{i}",
            "=v,v",
        )
    )


# An FP4 byte is its e2m1 value times 2^-7 and an activation byte half its OCP
# value: a block's MFMA result is the product of the two values times 2^-8.
# `fp4_block` leaves that factor out of every block; a GEMV multiplies its sum
# by `BLOCK_GAIN` once (a power of two: the same bits as a gain a block).
BLOCK_GAIN = 256.0


def fp4_block(acc, wword, bx, fa, fb):
    """`acc` plus one 32-wide K block of an MXFP4 weight tile against MXFP8
    activations, over `BLOCK_GAIN`: the lane's e2m1 dword `wword` (its row's
    8-K chunk of the block, as the checkpoint packs it) to FNUZ bytes, the
    chunk's even K then its odd K, the FP8 MFMA against the B operand `bx`
    (`pair_i64`; the activation's bytes in the same order, `step_byte`) with
    a zero accumulator, then each of the lane's 4 values (rows
    4 (lane / 16) + q) times `fb` and `fa[q]`: `fa[q]` is 2^(code - 127) of
    row q's e8m0 code of the block, `fb` that of the column's activation code.
    The product with `fb` is exact (a power of two times a sum of 32 products
    of two 4-bit significands), so the FMA rounds once, as one factor would."""
    even, odd = fp4x8_fnuz(wword)
    d = mfma_fp8(pair_i64(even, odd), bx, fx.Vector.filled(4, 0.0, fx.Float32))
    return fx.Vector.from_elements(
        [fx.Float32(fmath.fma(d[q] * fb, fa[q], acc[q])) for q in range(4)],
        fx.Float32,
    )


def fp8x2_fnuz(a, b, limit):
    """Two f32 clamped to +-`limit` as two FNUZ e4m3 bytes in the low 16 bits
    (RNE). A NaN takes the limit: v_min / v_max return the number."""
    lim = fx.Float32(limit)
    a = fx.max(fx.min(fx.Float32(a), lim), -lim)
    b = fx.max(fx.min(fx.Float32(b), lim), -lim)
    return fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, a, b, fx.Int32(0), False)) & 0xFFFF


def fp8x2_ocp(a, b, code):
    """(a, b) / 2^(code - 127) as two OCP e4m3 bit patterns in the low 16 bits
    (RNE, saturating at 448), a zero always 0x00: half the scaled value
    through the FNUZ conversion. The scaling is exact (a power of two), so the
    value rounds once. A code past 253 (an amax that is not finite) scales by
    zero."""
    inv = (fx.max(253 - fx.Int32(code), 0) << 23).bitcast(fx.Float32)
    return fp8x2_fnuz(fx.Float32(a) * inv, fx.Float32(b) * inv, FNUZ_OCP_MAX)


def fp8x2_f32(word, hi):
    """Two FNUZ bytes of a dword as f32: bytes 0 and 1, or 2 and 3 when `hi`."""
    v = fx.Vector(rocdl.cvt_pk_f32_fp8(T.vec(2, T.f32), fx.Int32(word), hi))
    return v[0], v[1]


def ocp2_bf16(word, scale, hi):
    """Two OCP e4m3 bytes of a dword (bytes 0 and 1, or 2 and 3 when `hi`)
    times `scale` (a power of two) as a packed bf16 pair, exact: the bytes
    decoded as FNUZ (a -0 as +0 first) are half their OCP values."""
    a, b = fp8x2_f32(ocp_to_fnuz(word), hi)
    s2 = fx.Float32(scale) * fx.Float32(2.0)
    return (
        fx.Vector.from_elements([a * s2, b * s2], fx.Float32)
        .to(fx.BFloat16)
        .bitcast(fx.Int32)[0]
    )


# ---------------------------------------------------------------- activations
# An activation row's 128-K step holds its bytes lane group first, and an 8-K
# chunk's even K before its odd K (`fp4x8_fnuz`'s order): byte
# 32 g + 8 b + 4 (i % 2) + i / 2 is K 32 b + 8 g + i (block b, chunk g). Lane
# group g then reads its B operands of the step's four blocks as 32 contiguous
# bytes.


def step_byte(k):
    """The byte of K offset `k` (0 .. 127, an int or a traced value) within a
    128-K step of a gfx942 activation row."""
    return 32 * ((k % 32) // 8) + 8 * (k // 32) + 4 * (k % 2) + (k % 8) // 2
