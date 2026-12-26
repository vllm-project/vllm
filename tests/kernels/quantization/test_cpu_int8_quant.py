# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the CPU dynamic per-token INT8 quant op."""

import pytest
import torch

from vllm import _cpu_ops as ops
from vllm.platforms import current_platform

if not current_platform.is_cpu():
    pytest.skip("skipping CPU-only tests", allow_module_level=True)

DTYPES = [torch.bfloat16, torch.float16, torch.float32]
HIDDEN_SIZES = [256, 1025]


@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_dynamic_scaled_int8_azp_quant_constant_rows(
    hidden_size: int, dtype: torch.dtype
) -> None:
    constant_values = [0.0, 5.0, -5.0]
    num_constants = len(constant_values)
    x = torch.empty((num_constants + 1, hidden_size), dtype=dtype)
    for row, value in enumerate(constant_values):
        x[row].fill_(value)
    x[-1] = torch.linspace(-10.0, 20.0, hidden_size, dtype=dtype)

    ops_out, scales_out, azp_out = ops.onednn_scaled_int8_quant(x, symmetric=False)

    assert torch.isfinite(scales_out).all()
    assert (scales_out > 0).all()
    dequant = (ops_out.float() - azp_out.float()) * scales_out
    torch.testing.assert_close(
        dequant[:num_constants], x[:num_constants].float(), atol=0.0, rtol=0.0
    )
    torch.testing.assert_close(dequant[-1:], x[-1:].float(), atol=0.25, rtol=0.0)


@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@torch.inference_mode()
def test_dynamic_scaled_int8_azp_quant_adjacent_fp32(hidden_size: int) -> None:
    values = torch.tensor([5.0, 7.5, -1.5, -5.0, 1.0], dtype=torch.float32)
    x = values[:, None].repeat(1, hidden_size)
    x[:, -1] = torch.nextafter(values, torch.full_like(values, torch.inf))

    q, scale, azp = ops.onednn_scaled_int8_quant(x, symmetric=False)

    assert azp is not None
    assert (azp[:-1] == 0).all()
    # The adjacent pair at 1.0 still has a representable zero point.
    assert azp[-1].item() == -2139095040
    torch.testing.assert_close(
        (q.float() - azp.float()) * scale, x, atol=0, rtol=torch.finfo(x.dtype).eps
    )


@torch.inference_mode()
def test_dynamic_scaled_int8_azp_quant_reciprocal_overflow() -> None:
    tiny = torch.finfo(torch.float32).tiny / 4
    values = torch.tensor([tiny, -tiny, -255 * tiny], dtype=torch.float32)
    x = values[:, None].repeat(1, 16)
    x[-1, 0] = 0.0

    q, scale, azp = ops.onednn_scaled_int8_quant(x, symmetric=False)

    assert azp is not None
    torch.testing.assert_close((q.float() - azp.float()) * scale, x, atol=0, rtol=0)
