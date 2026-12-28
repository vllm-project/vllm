# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.layers.quantization.utils.w8a8_utils import (
    normalize_e4m3fn_to_e4m3fnuz,
)


@pytest.mark.skipif(
    not hasattr(torch, "float8_e8m0fnu"),
    reason="torch.float8_e8m0fnu is unavailable in this PyTorch build.",
)
def test_normalize_e4m3fn_to_e4m3fnuz_handles_e8m0fnu_scales():
    e8m0fnu_dtype = getattr(torch, "float8_e8m0fnu", None)
    assert e8m0fnu_dtype is not None

    weight = torch.tensor([1.0], dtype=torch.float32).to(torch.float8_e4m3fn)
    weight_scale = torch.tensor([1.0, 2.0], dtype=torch.float32).to(e8m0fnu_dtype)
    input_scale = torch.tensor([4.0], dtype=torch.float32).to(e8m0fnu_dtype)

    _, normalized_weight_scale, normalized_input_scale = normalize_e4m3fn_to_e4m3fnuz(
        weight,
        weight_scale,
        input_scale,
    )

    assert normalized_weight_scale.dtype == e8m0fnu_dtype
    assert normalized_input_scale is not None
    assert normalized_input_scale.dtype == e8m0fnu_dtype
    torch.testing.assert_close(
        normalized_weight_scale.float(),
        torch.tensor([2.0, 4.0], dtype=torch.float32),
    )
    torch.testing.assert_close(
        normalized_input_scale.float(),
        torch.tensor([8.0], dtype=torch.float32),
    )
