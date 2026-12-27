# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.kernels.triton.fused_add_layer_norm import fused_add_layer_norm
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Triton test requires CUDA")
@pytest.mark.parametrize("add_residual", [False, True])
def test_triton_fused_add_layer_norm_large_values(add_residual: bool):
    set_random_seed(0)
    x = torch.randn(4, 257, device="cuda") * 1e20
    x[0].zero_()
    x[1].fill_(1e37)
    x[3].mul_(1e17).add_(1e37)
    residual = x * 0.25 if add_residual else torch.zeros_like(x)
    eps = 1e-5

    out, res = fused_add_layer_norm(x, residual, None, None, eps)
    expected_res = x + residual
    centered = expected_res.double() - expected_res.double().mean(-1, keepdim=True)
    ref = centered * torch.rsqrt(centered.square().mean(-1, keepdim=True) + eps)
    torch.testing.assert_close(res, expected_res, rtol=0, atol=0)
    torch.testing.assert_close(out, ref.float(), rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Triton test requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_triton_fused_add_layer_norm_with_scale(dtype: torch.dtype):
    set_random_seed(0)
    x = torch.randn(4, 257, dtype=dtype, device="cuda")
    residual = torch.randn_like(x)
    weight = torch.randn(257, dtype=dtype, device="cuda")
    bias = torch.randn_like(weight)
    scale = torch.randn_like(weight)
    eps = 1e-5

    out, res = fused_add_layer_norm(x, residual, weight, bias, eps, scale)
    expected_res = torch.addcmul(residual.float(), x.float(), scale.float()).to(dtype)
    ref = torch.nn.functional.layer_norm(
        expected_res.double(), (257,), weight.double(), bias.double(), eps
    )
    torch.testing.assert_close(res, expected_res)
    torch.testing.assert_close(out, ref.to(dtype))
