# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load-time NVFP4 -> MXFP4 requantization of the ROCm experts (CPU)."""

import torch

from vllm.models.inkling2.amd.ops.mxfp4 import (
    mx_scale_view,
    nvfp4_to_mxfp4,
    quantize_mxfp4,
    unpack_nvfp4,
)

_E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


def _dequant_mxfp4(packed: torch.Tensor, exponents: torch.Tensor) -> torch.Tensor:
    values = torch.stack((_E2M1[(packed & 15).long()], _E2M1[(packed >> 4).long()]))
    values = values.movedim(0, -1).flatten(-2)
    return values * torch.exp2(exponents.float() - 127).repeat_interleave(32, -1)


def _raw(packed, scales, amax, denominator):
    return torch.stack(
        [unpack_nvfp4(packed[e], scales[e]) * (amax[e] / denominator) for e in range(3)]
    )


def test_nvfp4_to_mxfp4_is_exact_when_representable():
    """Power-of-two NVFP4 scales equal within each 32-block, a power-of-two
    outer scale and a 6.0 in every block: MXFP4 represents the experts exactly."""
    g = torch.Generator().manual_seed(0)
    codes = torch.randint(0, 16, (3, 8, 128), generator=g, dtype=torch.uint8)
    codes[..., ::32] = 7
    block_exp = torch.randint(-4, 4, (3, 8, 4), generator=g)
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous()
    scale_exp = block_exp.repeat_interleave(2, -1).float()
    scales = torch.exp2(scale_exp).to(torch.float8_e4m3fn)
    denominator = 2688.0
    amax = torch.tensor([2.0, 1.0, 0.25]) * denominator
    raw = _raw(packed, scales, amax, denominator)

    nvfp4_to_mxfp4(packed, scales, amax, denominator)
    exponents = mx_scale_view(scales)
    assert exponents.shape == (3, 8, 4) and exponents.dtype == torch.uint8
    assert torch.equal(_dequant_mxfp4(packed, exponents), raw)


def test_nvfp4_to_mxfp4_scale_is_round_up_or_one_below():
    """Arbitrary NVFP4 scales: each block's MX scale is 2^ceil(log2(amax / 6))
    or half that, and the result stays within the e2m1 step of the values."""
    g = torch.Generator().manual_seed(1)
    codes = torch.randint(0, 16, (3, 8, 128), generator=g, dtype=torch.uint8)
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous()
    scales = (torch.rand(3, 8, 8, generator=g) * 4 + 0.25).to(torch.float8_e4m3fn)
    denominator = 2688.0
    amax = torch.tensor([1.0, 3.0, 0.5]) * denominator
    raw = _raw(packed, scales, amax, denominator)

    nvfp4_to_mxfp4(packed, scales, amax, denominator)
    exponents = mx_scale_view(scales)
    blocks = raw.view(3, 8, 4, 32).abs().amax(-1)
    ceil_exp = torch.ceil(torch.log2(blocks / 6.0)) + 127
    assert ((exponents == ceil_exp) | (exponents == ceil_exp - 1)).all()
    step = torch.exp2(exponents.float() - 127).repeat_interleave(32, -1)
    error = (_dequant_mxfp4(packed, exponents) - raw).abs()
    # Half the widest e2m1 step (2), or the excess over 6 when saturated.
    assert (error <= torch.maximum(step, raw.abs() - 6 * step)).all()


def test_quantize_mxfp4_takes_lower_exponent_when_better():
    """6.5 with small values: scale 1 (saturating 6.5 to 6) has lower L1 error
    than the round-up scale 2, which flushes the small values to 0."""
    raw = torch.full((1, 32), 0.3)
    raw[0, 0] = 6.5
    packed, exponents = quantize_mxfp4(raw)
    assert exponents.tolist() == [[127]]
    assert _dequant_mxfp4(packed, exponents)[0, :2].tolist() == [6.0, 0.5]


def test_quantize_mxfp4_rounds_ties_to_even():
    raw = torch.zeros(1, 32)
    raw[0, :8] = torch.tensor([6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    packed, exponents = quantize_mxfp4(raw)
    assert exponents.tolist() == [[127]]
    expected = [6.0, 0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0]
    assert _dequant_mxfp4(packed, exponents)[0, :8].tolist() == expected
