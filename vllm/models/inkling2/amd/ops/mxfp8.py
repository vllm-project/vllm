# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP8 (e4m3 values, ue8m0 scales per 32 elements) activation quantization,
and MXFP4 (e2m1 values packed two per byte, element 2i in the low nibble).

Activations of the expert GEMMs (`triton_bmm`) store their block scales in
tiles of 4 columns and 128 rows (R128c4, for token tiles of 128 rows and
more) or 8 rows (R8c4), so a GEMM tile reads its scales in 512- or 32-byte
runs: scale `(r, c)` lives at `[r // 128, c // 4, r % 32, r % 128 // 32,
c % 4]` or `[r // 8, c // 4, r % 8, c % 4]`.
"""

import math

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _scale_offsets(row, cols, COLS: tl.constexpr, TILE: tl.constexpr):
    """Offsets of scales `(row, cols)` of a `COLS`-column scale matrix for
    GEMM token tiles of `TILE` rows (0: row-major)."""
    if TILE >= 128:
        tile = (row // 128) * (COLS // 4) + cols // 4
        return tile * 512 + (row % 32) * 16 + (row // 32 % 4) * 4 + cols % 4
    if TILE > 0:
        tile = (row // 8) * (COLS // 4) + cols // 4
        return tile * 32 + (row % 8) * 4 + cols % 4
    return row * COLS + cols


@triton.jit
def _e2m1_codes(values):
    """e2m1 codes (round to nearest even) of fp32 `values` in [-6, 6]."""
    a = tl.abs(values)
    code = (
        (a > 0.25).to(tl.uint8)
        + (a >= 0.75).to(tl.uint8)
        + (a > 1.25).to(tl.uint8)
        + (a >= 1.75).to(tl.uint8)
        + (a > 2.5).to(tl.uint8)
        + (a >= 3.5).to(tl.uint8)
        + (a > 5.0).to(tl.uint8)
    )
    return code | ((values < 0).to(tl.uint8) << 3)


@triton.jit
def _mxfp8_block(groups, FP4: tl.constexpr = False):
    """Values and ue8m0 scale exponents of 32-element `groups`: e4m3, or
    with `FP4` e2m1 packed two per byte (uint8 [groups, 16])."""
    MAX: tl.constexpr = 6.0 if FP4 else 448.0
    amax = tl.max(tl.abs(groups), 1)
    raw_scale = amax * (1.0 / MAX)
    min_scale = tl.full((), 2.0**-127, tl.float32)
    exponent = ((raw_scale.to(tl.int32, bitcast=True) + 0x007FFFFF) & 0x7F800000) >> 23
    exponent = tl.where(raw_scale <= min_scale, 0, tl.minimum(exponent, 254))
    exponent = tl.where(raw_scale != raw_scale, 255, exponent)
    scale = tl.maximum((exponent << 23).to(tl.float32, bitcast=True), min_scale)
    scale = tl.where(exponent == 255, float("nan"), scale)
    inverse = tl.where(exponent == 0, 2.0**127, tl.div_rn(1.0, scale))
    inverse = tl.where(exponent == 255, 0.0, inverse)
    values = groups * inverse[:, None]
    values = tl.minimum(
        tl.maximum(values, -MAX), MAX, propagate_nan=tl.PropagateNan.ALL
    )
    if FP4:
        lo, hi = tl.split(tl.reshape(_e2m1_codes(values), (groups.shape[0], 16, 2)))
        values = lo | (hi << 4)
    else:
        values = values.to(tl.float8e4nv)
    return values, exponent


@triton.jit
def _store_mxfp8_block(
    Values,
    Scales,
    row,
    start,
    values,
    exponent,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE: tl.constexpr,
):
    # Stores the block at column ``start`` of output row ``row``.
    groups = start // 32 + tl.arange(0, BLOCK // 32)
    tl.store(Scales + _scale_offsets(row, groups, N // 32, TILE), exponent)
    if values.dtype == tl.uint8:
        cols = start // 2 + tl.arange(0, BLOCK // 2)
        tl.store(Values + row * (N // 2) + cols, tl.reshape(values, (BLOCK // 2,)))
    else:
        cols = start + tl.arange(0, BLOCK)
        tl.store(Values + row * N + cols, tl.reshape(values, (BLOCK,)))


@triton.jit
def _mxfp8_quantize_kernel(X, Y, S, M, N: tl.constexpr, BLOCK: tl.constexpr):
    for r in range(tl.program_id(0), M, tl.num_programs(0)):
        row = tl.cast(r, tl.int64)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + row * N + cols, cols < N, other=0).to(tl.float32)
        values, exponent = _mxfp8_block(tl.reshape(x, (BLOCK // 32, 32)))
        _store_mxfp8_block(
            Y, S, row, tl.program_id(1) * BLOCK, values, exponent, N, BLOCK, 0
        )


def mxfp8_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize rows of bf16 `x` [M, N] to MXFP8 with round-up power-of-two scales.

    Returns e4m3 values and row-major ue8m0 scale exponents [M, N/32].
    """
    assert x.ndim == 2 and x.is_contiguous() and x.shape[1] % 32 == 0
    rows, n = x.shape
    values = torch.empty((rows, n), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((rows, n // 32), dtype=torch.uint8, device=x.device)
    block = math.gcd(n, 1024)
    _mxfp8_quantize_kernel[(min(rows, 8192), n // block)](
        x,
        values,
        scales,
        rows,
        N=n,
        BLOCK=block,
        enable_fp_fusion=False,
    )
    return values, scales
