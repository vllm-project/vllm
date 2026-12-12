# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import torch

from tests.models.common.specialized_decode.reference import e8m0


def test_e8m0_decodes_all_scale_bytes() -> None:
    codes = torch.arange(256, dtype=torch.uint8)
    expected = torch.tensor(
        [math.ldexp(1.0, exponent) for exponent in range(-127, 128)] + [math.nan],
        dtype=torch.float64,
    )
    torch.testing.assert_close(e8m0(codes), expected, rtol=0, atol=0, equal_nan=True)
