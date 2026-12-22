# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BF16 x MXFP4 (A16W4) MFMA operands over AITER's post-load layouts.

Weights are `shuffle_weight(layout=(16, 16))` fp4x2 `[E, N, K / 2]`: a
16-row group's 128-wide K step is 1 KiB, and lane `l`'s 16 bytes hold row
`l % 16`, K `32 (l / 16) ..` -- one E8M0 group. Scales are
`e8m0_shuffle` `[E N, K / 32]`; lane `l`'s dword at
`(r32 C8 + st / 2) 64 + l` holds its row's codes of steps `st` (even, odd)
for both 16-row halves of the 32-row block. A dequantized dword is one
`16x16x32` BF16 MFMA A operand; the B operand is the same 8 K values of the
lane's token (column `l % 16`).

gfx942 (MI300X) has no `v_cvt_scalef32_pk_bf16_fp4`. There `dequant` goes
through FNUZ e4m3 bytes (`common.gfx942.fp4x8_fnuz`): each byte is the e2m1
value times 2^-7, so the scale carries `FNUZ_SHIFT` more in its exponent
(`scale_f32`), and every product is the same bf16 as on gfx950 for E8M0 codes
in `GFX942_SCALE_CODES`. A -0 nibble would become the FNUZ NaN: the weights the
gfx942 kernel reads hold none (`runtime/weights.py` rewrites them to +0 in its
copy, which changes no product).
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T

from vllm.models.deepseek_v41.amd.mono.common.arch import GFX942
from vllm.models.deepseek_v41.amd.mono.common.gfx942 import (
    bf16_hi_pair,
    byte_exp2,
    fp4x8_fnuz,
    fp8x2_f32,
)
from vllm.models.deepseek_v41.amd.mono.common.ops import CM_NT, mfma_bf16, rsrc

STEP = 128  # K a lane group covers in one 16-byte weight load
STEP_DWORDS = 256  # a 16-row group's dwords per step
# gfx942: the FNUZ bytes of `fp4x8_fnuz` are the e2m1 values times 2^-7
FNUZ_SHIFT = 7
# gfx942: the E8M0 codes (first, last) whose products `dequant` gives exactly
# as gfx950's conversion does. Code 0 reads as the scale 0.0 on gfx950 and as
# 2^-127 here; a code past 247 overflows the f32 exponent once shifted.
GFX942_SCALE_CODES = (1, 254 - FNUZ_SHIFT)


def weight_loads(w, row_group, k, st0, steps, cm=CM_NT):
    """Lane's 16-byte weight words of 16-row group `row_group` (counted over
    the flattened `[E N]` rows) for steps `st0 ..`; loads only."""
    lane = fx.thread_idx.x % 64
    base = row_group * (2 * k) + lane * 4
    return [
        fx.Vector(
            bo.buffer_load(
                rsrc(w),
                base + (st0 + i) * STEP_DWORDS,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=cm,
            )
        )
        for i in range(steps)
    ]


def scale_loads(ws, row_group, k, st0, steps, cm=CM_NT):
    """Lane's scale dwords for steps `st0 .. st0 + steps` (st0, steps even)."""
    lane = fx.thread_idx.x % 64
    c8 = k // 256
    base = row_group // 2 * c8 * 64 + lane
    return [
        fx.Int32(
            bo.buffer_load(
                rsrc(ws),
                base + (st0 // 2 + i) * 64,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=cm,
            )
        )
        for i in range(steps // 2)
    ]


def scale_f32(words, row_group, st):
    """The lane's E8M0 scale of step `st` (relative to the first loaded
    word) as an f32 power of two."""
    byte = (st % 2) * 2 + row_group % 2
    word = words[st // 2]
    if GFX942:
        # times 2^FNUZ_SHIFT, for `dequant`'s FNUZ bytes
        return byte_exp2(word, byte, FNUZ_SHIFT)
    return (((word >> (8 * byte)) & 0xFF) << 23).bitcast(fx.Float32)


def dequant(word, scale):
    """One fp4x2 dword (8 values, low nibble first) -> 8 BF16 (as 4 i32)."""
    if GFX942:
        return _dequant_gfx942(word, scale)
    pairs = [
        fx.Vector(
            rocdl.cvt_scalef32_pk_bf16_fp4(
                T.vec(2, T.bf16), word.ir_value(), scale.ir_value(), j
            )
        ).bitcast(fx.Int32)[0]
        for j in range(4)
    ]
    return fx.Vector.from_elements(pairs, fx.Int32)


def _dequant_gfx942(word, scale):
    """`dequant` without the gfx950 conversion: the 8 e2m1 values as FNUZ
    bytes (times 2^-7), each to f32 and times `scale` (`scale_f32`, which
    holds the 2^7 back), then the top half of each f32, which is its bf16
    exactly (an e2m1 value has two significant bits). Pair j holds values
    2 j and 2 j + 1, as the gfx950 conversion's byte j does."""
    even, odd = fp4x8_fnuz(word)
    pairs = []
    for hi in (False, True):
        e0, e1 = fp8x2_f32(even, hi)
        o0, o1 = fp8x2_f32(odd, hi)
        pairs.append(bf16_hi_pair(e0 * scale, o0 * scale))
        pairs.append(bf16_hi_pair(e1 * scale, o1 * scale))
    return fx.Vector.from_elements(pairs, fx.Int32)


def step_mfma(acc, wv, scale, xs):
    """`acc` += one step: weight words `wv` (scale `scale`) times the
    lane's four B operands `xs` (vector<4xi32> each)."""
    for d in range_constexpr(4):
        a = dequant(fx.Int32(wv[d]), scale).bitcast(fx.BFloat16)
        acc = mfma_bf16(a, xs[d].bitcast(fx.BFloat16), acc)
    return acc
