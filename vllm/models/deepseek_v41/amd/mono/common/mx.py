# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/mono/device/mx.py
"""FP8 / MX arithmetic the mono kernels share: the E4M3 range, E8M0 scale
codes, the byte of a scale in aiter's `shuffle_scale` layout, an FP4 weight
tile's operand loads and the scaled MFMA that takes them.

An E8M0 code is a biased exponent; `pow2(code)` is the scale it stands for."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import rocdl
from flydsl.expr.typing import T

from vllm.models.deepseek_v41.amd.mono.common.arch import GFX942
from vllm.models.deepseek_v41.amd.mono.common.ops import CM_NT, fmax, fmin, rsrc

# gfx942 quantizes to FNUZ with 224: the same bytes as OCP with 448 and a scale
# code one higher (common/gfx942.py).
FP8_MAX = 224.0 if GFX942 else 448.0
# the f8f6f4 MFMA's operand formats (cbsz / blgp)
FP8, FP4 = 0, 4
UNIT_SCALE = 127  # the E8M0 code of 1.0


def clamp_fp8(v):
    """`v` clamped to the E4M3 range."""
    return fmax(fmin(v, fx.Float32(FP8_MAX)), fx.Float32(-FP8_MAX))


def code_ceil(v):
    """Biased exponent of the smallest power of two >= `v` (v >= 0, finite),
    clamped to [1, 254]: the codes a scale may take."""
    bits = v.bitcast(fx.Int32)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).select(
        fx.Int32(1), fx.Int32(0)
    )
    return fx.max(fx.min(e, fx.Int32(254)), fx.Int32(1))


def rcp_pow2(code):
    """1 / `pow2(code)`, exact (code in [1, 253]): x times it is x / scale
    bit for bit, a multiply where the division is a dozen instructions."""
    return ((254 - code) << 23).bitcast(fx.Float32)


def scale_index(row, col, cols, sm=False):
    """Byte of e8m0 scale (row, col) in aiter's `shuffle_scale` layout:
    `view(rows/32, 2, 16, cols/8, 2, 4).permute(0, 3, 5, 2, 4, 1)` (`sm`:
    in shifts and masks, `udiv`)."""
    r32, a, b = udiv(row, 32, sm), umod(udiv(row, 16, sm), 2, sm), umod(row, 16, sm)
    c8, d, e = udiv(col, 8, sm), umod(udiv(col, 4, sm), 2, sm), umod(col, 4, sm)
    return ((((r32 * (cols // 8) + c8) * 4 + e) * 16 + b) * 2 + d) * 2 + a


def udiv(x, d, unsigned=True):
    """`x // d` by a constant `d > 0` as a shift (`d` a power of two) or an
    unsigned division, for the non-negative traced indices every caller passes
    (a traced `//` would be a signed floor division with its fix-ups).
    `unsigned` is kept for the call sites' build flag but no longer selects the
    signed path: every caller's x is an index."""
    if isinstance(x, int):
        return x // d
    if d & (d - 1) == 0:
        return x >> (d.bit_length() - 1)
    return fx.Int32(fx.Uint32(x) // d)


def umod(x, d, unsigned=True):
    """`x % d` as a mask or an unsigned remainder (`udiv`), non-negative x."""
    if isinstance(x, int):
        return x % d
    if d & (d - 1) == 0:
        return x & (d - 1)
    return fx.Int32(fx.Uint32(x) % d)


# a load with ``live`` false (``oob``) reads past this many bytes of its buffer
# (``oob_rsrc``): out of range, no memory traffic, zeros never used
OOB_RECORDS = 0x60000000
OOB_DWORD = 0x1C000000


def oob(live, i):
    return i if live is None else live.select(i, fx.Int32(OOB_DWORD))


def oob_rsrc(addr, live):
    return rsrc(addr) if live is None else rsrc(addr, OOB_RECORDS)


def fp4_tile_load(r_w, base, rg, k, st, at, live=None):
    """A lane's 16 B of an FP4 weight's (16, 16)-shuffled 16-row group `rg`
    (K = `k`) at 128-k step `st`: dword `base` + the group's 2 k + 256 a
    step + `at` (`lane * 4`: 32 fp4, K block lane / 16 of row lane % 16).
    Nontemporal: a weight a step reads once. `live`: `oob`."""
    return fx.Vector(
        bo.buffer_load(
            r_w,
            oob(live, base + rg * (2 * k) + st * 256 + at),
            vec_width=4,
            dtype=T.i32,
            cache_modifier=CM_NT,
        )
    )


def mfma_scaled(a, b, c, sa, sb, a_fmt=FP8, b_fmt=FP8, sa_byte=0, sb_byte=0):
    """One 16x16x128 scaled MFMA (gfx950 f8f6f4): A `a` (`a_fmt`) with E8M0
    `sa` (its byte `sa_byte`), B `b` (`b_fmt`) with E8M0 `sb` (its
    byte `sb_byte`)."""
    return fx.Vector(
        rocdl.mfma_scale_f32_16x16x128_f8f6f4(
            T.vec(4, T.f32), [a, b, c, a_fmt, b_fmt, sa_byte, sa, sb_byte, sb]
        )
    )
