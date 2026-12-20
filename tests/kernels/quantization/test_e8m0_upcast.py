# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    _upcast_e8m0_to_fp32,
)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float8_e8m0fnu])
def test_upcast_e8m0_all_codes(dtype: torch.dtype):
    codes = torch.arange(256, dtype=torch.uint8, device="cpu")
    actual = _upcast_e8m0_to_fp32(codes.view(dtype))
    expected = codes.view(torch.float8_e8m0fnu).float()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
