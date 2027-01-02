# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the OCP MX E8M0 to float32 upcast of block-scaled FP8 paths.

Run `pytest tests/kernels/quantization/test_fp8_e8m0_upcast.py`.
"""

import pytest
import torch

from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    _upcast_e8m0_to_fp32,
)

pytestmark = pytest.mark.cpu_test

E8M0_DTYPES = [torch.uint8, torch.float8_e8m0fnu]
TRANSPOSED = [
    pytest.param(False, id="contiguous"),
    pytest.param(True, id="transposed"),
]


def _codes_2d(dtype: torch.dtype, transposed: bool) -> torch.Tensor:
    """The 256 codes as a [16, 16] grid, optionally transposed so the input is
    a strided (non-contiguous) tensor."""
    codes = torch.arange(256, dtype=torch.uint8).view(dtype).reshape(16, 16)
    return codes.t() if transposed else codes


def _mx_value(code: int) -> float:
    """The OCP MX E8M0 value of a code point, written out independently of
    the kernel under test."""
    if code == 0:
        return 2.0**-127
    if code == 0xFF:
        return float("nan")
    return 2.0 ** (code - 127)


@pytest.mark.parametrize("dtype", E8M0_DTYPES)
@pytest.mark.parametrize("transposed", TRANSPOSED)
def test_upcast_all_codes(dtype, transposed):
    codes = _codes_2d(dtype, transposed)
    expected = torch.tensor(
        [[_mx_value(c) for c in row] for row in codes.view(torch.uint8).tolist()],
        dtype=torch.float32,
    )

    out = _upcast_e8m0_to_fp32(codes)

    assert out.shape == codes.shape
    assert out.device == codes.device
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, expected, rtol=0, atol=0, equal_nan=True)


def test_upcast_matches_e8m0fnu_cast():
    codes = torch.arange(256, dtype=torch.uint8)
    # torch's own E8M0 cast is the reference for the whole code space.
    ref = codes.view(torch.float8_e8m0fnu).to(torch.float32)

    for scale in (codes, codes.view(torch.float8_e8m0fnu)):
        out = _upcast_e8m0_to_fp32(scale)
        # Codes 0..254 are finite and must match bit for bit.
        assert torch.equal(out[:255].view(torch.int32), ref[:255].view(torch.int32))
        assert torch.isnan(out[255]) and torch.isnan(ref[255])


@pytest.mark.parametrize("dtype", E8M0_DTYPES)
def test_upcast_endpoints_zero_and_nan(dtype):
    # The bug this guards: `0 << 23` decodes code 0 to 0.0 and code 255 to
    # +inf, whereas the MX spec defines them as 2**-127 and NaN.
    out = _upcast_e8m0_to_fp32(torch.tensor([0, 255], dtype=torch.uint8).view(dtype))

    assert out.view(torch.int32).tolist() == [0x00400000, 0x7FC00000]
    assert out[0].item() == _mx_value(0) == 2.0**-127
    assert torch.isnan(out[1])
