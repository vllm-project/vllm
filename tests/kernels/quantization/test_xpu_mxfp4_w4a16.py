# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP4 W4A16 linear on XPU."""

import pytest
import torch

import vllm._xpu_ops  # noqa: F401, registers the XPU custom ops
from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.kernels.linear import init_mxfp4_linear_kernel
from vllm.model_executor.kernels.linear.mxfp4.base import MxFp4LinearLayerConfig
from vllm.model_executor.kernels.linear.mxfp4.xpu import (
    XPUMxFp4LinearKernel,
    XPUMxFp4W4A16LinearKernel,
)
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
    dequantize_mxfp4_e8m0,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp4Dynamic

pytestmark = pytest.mark.skipif(
    not XPUMxFp4W4A16LinearKernel.is_supported()[0],
    reason="Needs an XPU with mxfp4_gemm_w4a16.",
)

N, K = 192, 1280


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("tokens", [1, 128, 512])
@pytest.mark.parametrize("use_bias", [False, True])
def test_apply_matches_dequantized_linear(dtype, tokens, use_bias):
    torch.manual_seed(0)
    weight = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device="xpu")
    scale = torch.randint(118, 130, (N, K // 32), dtype=torch.uint8, device="xpu")
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(weight.clone(), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scale.clone(), requires_grad=False)
    kernel = XPUMxFp4W4A16LinearKernel(MxFp4LinearLayerConfig(None))
    kernel.process_weights_after_loading(layer)

    x = torch.randn(2, tokens, K, dtype=dtype, device="xpu")
    bias = torch.randn(N, dtype=dtype, device="xpu") if use_bias else None
    expected = torch.nn.functional.linear(
        x, dequantize_mxfp4_e8m0(weight, scale, dtype), bias
    )
    actual = kernel.apply_weights(layer, x, bias)
    assert actual.shape == (2, tokens, N)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize(
    "linear_backend, activation_key, expected",
    [
        ("auto", kMxfp4Dynamic, XPUMxFp4LinearKernel),
        ("auto", None, XPUMxFp4W4A16LinearKernel),
        ("xpu_woq", kMxfp4Dynamic, XPUMxFp4W4A16LinearKernel),
    ],
)
def test_kernel_selection(linear_backend, activation_key, expected):
    vllm_config = VllmConfig(kernel_config=KernelConfig(linear_backend=linear_backend))
    with set_current_vllm_config(vllm_config):
        kernel = init_mxfp4_linear_kernel(activation_key)
    assert type(kernel) is expected
