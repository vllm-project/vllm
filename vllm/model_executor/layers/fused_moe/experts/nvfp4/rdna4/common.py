# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Shared RDNA 4 NVFP4 configuration, geometry and FlyDSL operations."""

import math
from dataclasses import astuple, dataclass
from functools import cached_property
from math import isqrt
from typing import TYPE_CHECKING

from vllm.utils.import_utils import LazyLoader

if TYPE_CHECKING:
    import flydsl.expr as fx
    from flydsl._mlir.dialects import llvm
else:
    # The oracle can inspect schedules before FlyDSL availability is known.
    fx = LazyLoader("fx", globals(), "flydsl.expr")
    llvm = LazyLoader("llvm", globals(), "flydsl._mlir.dialects.llvm")

# Hidden width, intermediate width per rank, expert count and top-k.
Geometry = tuple[int, int, int, int]

EP_SIZES = (2, 4)
MAX_TOKENS = 8192
# The log-space midpoint between 2**p and 2**(p+1) is sqrt(2 * 4**p).
BUCKET_ENDS = (
    *(isqrt(2 << (2 * p)) for p in range(MAX_TOKENS.bit_length() - 1)),
    MAX_TOKENS,
)


def max_tiles(routes: int, experts: int, height: int) -> int:
    # One short tile per active expert, then only whole tiles.
    active = min(experts, routes)
    return active + (routes - active) // height


@dataclass(frozen=True)
class Rdna4Nvfp4W4a8Config:
    """Kernel fields follow the positional constexpr layout of the FlyDSL launcher."""

    @cached_property
    def kernel_args(self) -> tuple:
        return astuple(self)


DOWN = ("down", 0.0, 0.0)
WAVE = 32


def _softcap(x, beta):
    # Compute beta * tanh(x / beta) without a tanhf libcall or exp overflow.
    z = fx.absf(x) * (1.0 / beta)
    decay = fx.exp2(z * (-2.0 * math.log2(math.e)))
    capped = fx.copysign((1.0 - decay) / (1.0 + decay) * beta, x)
    # Avoid cancellation near zero, where tanh(z) rounds to z in FP32.
    return (z < 2.0**-12).select(x, capped)


def _lookup(word):
    low, high = fx.Uint32(0x3C383000), fx.Uint32(0x4C484440)
    selectors = word & 0x07070707
    first = fx.Uint32(fx.rocdl.perm_b32(high, low, selectors)) | (
        (word & 0x08080808) << 4
    )
    second = fx.Uint32(fx.rocdl.perm_b32(high, low, (word >> 4) & 0x07070707)) | (
        word & fx.Uint32(0x80808080)
    )
    return first, second


def _scale_value(byte):
    return fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type,
            "llvm.amdgcn.cvt.f32.fp8",
            [byte.ir_value(), fx.Int32(0).ir_value()],
            [],
            [],
        )
    )


def _fma(a, b, c):
    return fx.Float32(llvm.intr_fma(a.ir_value(), b.ir_value(), c.ir_value()))


def _insert_sign(source, magnitude):
    mask = fx.Uint32(0x80808080)
    return fx.Uint32(
        llvm.inline_asm(
            fx.Uint32.ir_type,
            [mask.ir_value(), source.ir_value(), magnitude.ir_value()],
            "v_bfi_b32 $0, $1, $2, $3",
            "=v,v,v,v",
            has_side_effects=False,
        )
    )


def _weight_codes(word, method):
    # Codes 0/3 use byte permutations. Codes 1/2 restore the exponent
    # after scaling each dot, while 5/6 fold the shift into the expert factor.
    # With the binary point moved by six places the eight magnitudes
    # 0, 1/2, 1, 3/2, 2, 3, 4, 6 map to 0x00, 0x04, ..., 0x1c.
    # Preserve the sign bit (including signed zero) and restore the six
    # exponent bits in FP32 only after accumulating the K16 partials.
    if method == 0:
        return _lookup(word)
    if method == 3:
        low, high = fx.Uint32(0x3C383000), fx.Uint32(0x4C484440)
        even = fx.Uint32(fx.rocdl.perm_b32(high, low, word & 0x07070707))
        odd = fx.Uint32(fx.rocdl.perm_b32(high, low, (word >> 4) & 0x07070707))
        return _insert_sign(word << 4, even), _insert_sign(word, odd)
    even = (word << 2) & 0x1C1C1C1C
    odd = (word >> 2) & 0x1C1C1C1C
    if method in (2, 6):
        return _insert_sign(word << 4, even), _insert_sign(word, odd)
    return even | ((word << 4) & fx.Uint32(0x80808080)), odd | (
        word & fx.Uint32(0x80808080)
    )


def _restore_value(val, method):
    if method in (1, 2):
        return val * 64.0
    return val


def _peak_pair(x, y):
    return fx.Uint32(
        llvm.inline_asm(
            fx.Uint32.ir_type,
            [x.ir_value(), y.ir_value()],
            "v_pk_max_u16 $0, $1, $2",
            "=v,v,v",
            has_side_effects=False,
        )
    )


def _reciprocal(value):
    return fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type, "llvm.amdgcn.rcp.f32", [value.ir_value()], [], []
        )
    )


def _rne_bits(value):
    bits = value.bitcast(fx.Uint32)
    return bits + 0x7FFF + ((bits >> 16) & 1)


def _rounded(value, short):
    if short:
        return (_rne_bits(value) & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32)
    return value.to(fx.BFloat16).to(fx.Float32)


def _store_bf16(value, short):
    if short:
        return (_rne_bits(value) >> 16).to(fx.Uint16).bitcast(fx.BFloat16)
    return value.to(fx.BFloat16)


def _fast_cap(x, beta):
    z = fx.absf(x) * (1.0 / beta)
    v = fx.exp2(z * (-2.0 * math.log2(math.e)))
    capped = fx.copysign((1.0 - v) * _reciprocal(1.0 + v) * beta, x)
    return (z < 2.0**-12).select(x, capped)


def _optimized_activation(gate, up, act, fast, short, store):
    activation, beta, linear = act
    gate = _rounded(gate, short)
    up = _rounded(up, short)
    if activation == "situ":
        denom = 1.0 + fx.exp2(gate * -math.log2(math.e))
        sigmoid = _reciprocal(denom) if fast else 1.0 / denom
        if linear > 0:
            up = _fast_cap(up, linear) if fast else _softcap(up, linear)
        g = _fast_cap(gate, beta) if fast else _softcap(gate, beta)
        return _store_bf16(g * sigmoid * up, store)
    if activation == "silu":
        # For a positive gate, SiLU(g) = g - g * sigmoid(-g). This keeps
        # the small tail when sigmoid(g) is close to one and SiLU(g) is
        # within a float32 ulp of a BF16 rounding boundary.
        decay = fx.exp2(fx.absf(gate) * -math.log2(math.e))
        denom = 1.0 + decay
        tail = gate * (decay * _reciprocal(denom) if fast else decay / denom)
        value = (gate > 0.0).select(gate - tail, tail)
        return _store_bf16(_rounded(value, short) * up, store)
    # Approximate GELU using (1 + tanh(x)) / 2 = sigmoid(2x).
    arg = (gate + gate * gate * gate * 0.044715) * math.sqrt(8.0 / math.pi)
    denom = 1.0 + fx.exp2(arg * -math.log2(math.e))
    value = gate * _reciprocal(denom) if fast else gate / denom
    return _store_bf16(_rounded(value, short) * up, store)


def _rescale(val, expert, scale, policy):
    if policy & 1:
        return val * (expert * scale)
    return val * expert * scale


def _weighted(val, expert, scale, wt, policy):
    if policy < 2:
        return _rescale(val, expert, scale, policy) * wt
    if policy == 2:
        return val * (expert * scale * wt)
    if policy == 3:
        return (val * expert) * (scale * wt)
    return val * (expert * (scale * wt))


def _capped(x, beta, positive):
    # beta*tanh(x/beta) = beta*(2*sigmoid(2*x/beta)-1).
    # At small x the linear term avoids cancellation.
    a = fx.absf(x) if positive else x
    denom = 1.0 + fx.exp2(a * (-2.0 * math.log2(math.e) / beta))
    value = _fma(_reciprocal(denom), fx.Float32(2.0 * beta), fx.Float32(-beta))
    if positive:
        value = fx.copysign(value, x)
    return (fx.absf(x) < beta * (2.0**-12)).select(x, value)


def _output_pair(g, u, act, fast, short, store, policy):
    kind, beta, linear = act
    mode = policy >> 1
    if mode == 0 or kind == "silu":
        return _optimized_activation(g, u, act, fast, short, store)
    gate = _rounded(g, short)
    up = _rounded(u, short)
    if kind == "situ":
        if not (2.0**-60 <= beta <= 2.0**60) or (
            linear > 0 and not (2.0**-60 <= linear <= 2.0**60)
        ):
            return _optimized_activation(g, u, act, fast, short, store)
        denom = 1.0 + fx.exp2(gate * (-math.log2(math.e)))
        clipped = _capped(gate, beta, mode == 2)
        if linear > 0:
            up = _capped(up, linear, mode == 2)
        return _store_bf16(clipped * _reciprocal(denom) * up, store)
    constant = -math.log2(math.e) * math.sqrt(8.0 / math.pi)
    if mode == 1:
        arg = gate * _fma(
            gate * gate, fx.Float32(constant * 0.044715), fx.Float32(constant)
        )
    else:
        arg = (gate * constant) * _fma(
            gate * gate, fx.Float32(0.044715), fx.Float32(1.0)
        )
    result = gate * _reciprocal(1.0 + fx.exp2(arg))
    return _store_bf16(_rounded(result, short) * up, store)


def _slab_view(tensor, K, width):
    rows = fx.get_scalar(tensor.shape[0])
    return fx.make_view(
        fx.get_iter(tensor), fx.make_layout((rows * (K // width), width), (width, 1))
    )


def _slab_pos(row, col, rows, K, lanes, width):
    n = width // lanes
    # Group 16 contiguous rows. Pack the final partial group without padding.
    first = row // 16 * 16
    batch = fx.min(rows - first, fx.Int32(16))
    return first * (K // width) + col // n * batch + row % 16, col % n


def _wave_max(v):
    for bit in fx.range_constexpr(5):
        v = fx.maximumf(v, fx.shuffle_xor(v, 1 << bit, WAVE))
    return v


def _pack_fp8(a, b, c, d):
    pair = fx.Uint32(
        fx.rocdl.cvt_pk_fp8_f32(fx.Uint32.ir_type, a, b, fx.Uint32(0), False)
    )
    return fx.Uint32(fx.rocdl.cvt_pk_fp8_f32(fx.Uint32.ir_type, c, d, pair, True))


def _scale_lane(word, index):
    return fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type,
            "llvm.amdgcn.cvt.f32.fp8",
            [word.ir_value(), fx.Int32(index).ir_value()],
            [],
            [],
        )
    )
