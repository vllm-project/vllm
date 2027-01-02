# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QSA-specific groupwise E2M1 quantization. No extra cache fields."""

from vllm.triton_utils import tl, triton


@triton.jit
def _encode(x, amax, factor: tl.constexpr):
    scale = tl.clamp(amax * factor, 2.0**-9, 448.0).to(tl.float8e4nv)
    s = scale.to(tl.float32)[:, None]
    # Nearest representable value in units of the rounded scale, ties to even.
    m0 = x > s * 0.25
    m1 = x >= s * 0.75
    m2 = x > s * 1.25
    m3 = x >= s * 1.75
    m4 = x > s * 2.5
    m5 = x >= s * 3.5
    m6 = x > s * 5.0
    code = (
        m0.to(tl.int32)
        + m1.to(tl.int32)
        + m2.to(tl.int32)
        + m3.to(tl.int32)
        + m4.to(tl.int32)
        + m5.to(tl.int32)
        + m6.to(tl.int32)
    )
    mag = tl.where(
        m5, tl.where(m6, 6.0, 4.0), tl.where(m4, 3.0, code.to(tl.float32) * 0.5)
    )
    delta = mag * s - x
    return code, scale.to(tl.uint8, bitcast=True), tl.sum(delta * delta, axis=1)


@triton.jit
def _store_index_row(dst, row, COUNT: tl.constexpr):
    groups = tl.reshape(row, (8, 16))
    x = tl.abs(groups)
    amax = tl.max(tl.where(x == x, x, float("inf")), axis=1)
    code, scale, err = _encode(x, amax, 1.0 / 6.0)
    for j in tl.static_range(1, COUNT):
        alt, s, e = _encode(
            x,
            amax,
            0.25
            if j == 4
            else (0.8 / 6.0 if j == 1 else (0.9 / 6.0 if j == 2 else 1.1 / 6.0)),
        )
        take = e < err
        code = tl.where(take[:, None], alt, code)
        scale = tl.where(take, s, scale)
        err = tl.minimum(e, err)
    unsigned = code | ((groups.to(tl.int32, bitcast=True) >> 28) & 8)
    lo, hi = tl.split(tl.reshape(unsigned, (64, 2)))
    tl.store(dst + tl.arange(0, 64), lo | (hi << 4))
    tl.store(dst + 64 + tl.arange(0, 8), tl.where(amax < float("inf"), scale, 127))
