# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression for #74130: the fused Triton MXFP8 quantizer must use int64 row
offsets, since `row * stride(0)` passes 2**31 elements at (262145, 8192)."""

import pytest
import torch

from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    _mxfp8_e4m3_quantize_triton,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not (
        current_platform.is_rocm()
        or (current_platform.is_cuda() and current_platform.has_device_capability(89))
    ),
    reason="Triton FP8 conversions need ROCm or SM89+",
)

HIDDEN = 8192
NUM_ROWS = 2**31 // HIDDEN + 1  # the last row starts at element 2**31


@torch.inference_mode()
def test_mxfp8_triton_quant_int64_row_offset():
    needed = NUM_ROWS * HIDDEN * 3 + (1 << 30)  # bf16 in, fp8 out
    if torch.accelerator.get_memory_info()[0] < needed:
        pytest.skip(f"needs ~{needed / 2**30:.0f} GiB of free device memory")
    torch.manual_seed(0)
    x = torch.zeros(NUM_ROWS, HIDDEN, dtype=torch.bfloat16, device="cuda")
    x[0].normal_()
    x[-1] = x[0]  # same data, so the last row must quantize exactly like row 0
    q, s = _mxfp8_e4m3_quantize_triton(x)
    torch.accelerator.synchronize()  # surface an async illegal memory access
    assert s[0].any()
    torch.testing.assert_close(s[-1], s[0], rtol=0, atol=0)
    torch.testing.assert_close(
        q[-1].view(torch.uint8), q[0].view(torch.uint8), rtol=0, atol=0
    )
