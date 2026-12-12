# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import pytest
import torch


def test_tiled_qkv_preserves_all_raw_fp8_bytes_and_kernel_view():
    from vllm.models.minicpm5_moe.xpu.specialized_decode.weights import tiled_qkv_weight

    raw = torch.arange(1024, dtype=torch.int32).remainder(256).byte().reshape(32, 32)
    weight = raw.view(torch.float8_e4m3fn).t()
    packed = tiled_qkv_weight(weight)
    expected = torch.cat(
        [
            raw[:16, :16].flatten(),
            raw[:16, 16:].flatten(),
            raw[16:, :16].flatten(),
            raw[16:, 16:].flatten(),
        ]
    )
    assert packed.dtype == weight.dtype and packed.shape == weight.shape
    assert packed.stride() == weight.stride()
    assert torch.equal(packed.t().view(torch.uint8).flatten(), expected)
    assert torch.equal(weight.t().view(torch.uint8), raw)


@pytest.mark.skipif(
    os.environ.get("VLLM_TARGET_DEVICE") == "cpu" or not torch.xpu.is_available(),
    reason="Requires the XPU FP8 weight check",
)
@pytest.mark.parametrize("nan_code", [0x7F, 0xFF])
def test_fp8_weights_reject_nan_in_either_sign(nan_code):
    from vllm.models.minicpm5_moe.xpu.specialized_decode.weights import (
        check_finite_fp8,
    )

    data = torch.arange(256, dtype=torch.int32, device="xpu").to(torch.uint8)
    data[0x7F] = data[0xFF] = 0
    weights = data.view(torch.float8_e4m3fn).view(16, 16).T
    check_finite_fp8([weights])
    data[0] = nan_code
    with pytest.raises(ValueError, match="contain a NaN encoding"):
        check_finite_fp8([weights])
