# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared QSA row decoding."""

from vllm.triton_utils import tl, triton


@triton.jit
def _e2m1_to_fp16(packed):
    """fp16 of the low (even-dim) and high (odd-dim) E2M1 nibble of each byte."""
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b8 b0, b1, b2, b3;
        .reg .b32 p0, p1, p2, p3;
        mov.b32 {b0, b1, b2, b3}, $4;
        cvt.rn.f16x2.e2m1x2 p0, b0;
        cvt.rn.f16x2.e2m1x2 p1, b1;
        cvt.rn.f16x2.e2m1x2 p2, b2;
        cvt.rn.f16x2.e2m1x2 p3, b3;
        prmt.b32 $0, p0, p1, 0x5410;
        prmt.b32 $1, p2, p3, 0x5410;
        prmt.b32 $2, p0, p1, 0x7632;
        prmt.b32 $3, p2, p3, 0x7632;
        }
        """,
        constraints="=r,=r,=r,=r,r",
        args=[packed],
        dtype=(tl.float16, tl.float16),
        is_pure=True,
        pack=4,
    )


@triton.jit
def _e2m1_nibble_to_fp16(nibble):
    exponent = (nibble >> 1) & 3
    half_mantissa = (nibble & 1).to(tl.float16) * 0.5
    magnitude = tl.where(
        exponent == 0,
        half_mantissa,
        (1 << tl.maximum(exponent - 1, 0)).to(tl.float16) * (1.0 + half_mantissa),
    )
    return tl.where((nibble & 8) != 0, -magnitude, magnitude)


@triton.jit
def _load_qat_rows(rows, valid, HEAD_DIM: tl.constexpr, NATIVE_E2M1: tl.constexpr):
    """Even- and odd-dim FP16 halves of the `_store_qat_row` rows at `rows`,
    zeros where not `valid`. E2M1 times E4M3 is exact in FP16."""
    pairs = tl.arange(0, HEAD_DIM // 2)
    packed = tl.load(rows[:, None] + pairs[None, :], mask=valid[:, None], other=0)
    # One 16-byte load of the row's scales, broadcast to the 8 pairs each covers.
    scales = tl.load(
        rows[:, None] + HEAD_DIM // 2 + tl.arange(0, HEAD_DIM // 16)[None, :],
        mask=valid[:, None],
        other=0,
    ).to(tl.float8e4nv, bitcast=True)
    scales = tl.reshape(
        tl.broadcast_to(
            scales.to(tl.float16)[:, :, None], (rows.shape[0], HEAD_DIM // 16, 8)
        ),
        (rows.shape[0], HEAD_DIM // 2),
    )
    if NATIVE_E2M1:
        even, odd = _e2m1_to_fp16(packed)
    else:
        even = _e2m1_nibble_to_fp16(packed & 0xF)
        odd = _e2m1_nibble_to_fp16(packed >> 4)
    return even * scales, odd * scales
