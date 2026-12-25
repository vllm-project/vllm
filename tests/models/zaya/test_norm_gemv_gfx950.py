# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gfx950 fused residual scaling + RMSNorm + GEMV against the same math in
PyTorch: the new fp32 residual exactly, the projection to BF16 rounding."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm gfx950 only"
)

H, N = 2048, 1536


def reference(x, residual, params, eps, weight, bias):
    x_bias, x_scale, r_bias, r_scale, norm_weight = (p.float() for p in params)
    new_residual = (x.float() + x_bias) * x_scale + (residual + r_bias) * r_scale
    rows = new_residual.bfloat16().float()
    inv = torch.rsqrt(rows.pow(2).mean(-1, keepdim=True) + eps)
    normed = ((rows * inv).bfloat16().float() * norm_weight).bfloat16()
    out = normed.float() @ weight.float().T
    if bias is not None:
        out = out + bias.float()
    return out, new_residual, normed


@pytest.mark.parametrize("num_rows", [1, 2, 3, 4])
@pytest.mark.parametrize("with_bias,n", [(False, N), (True, 256)])
@torch.inference_mode()
def test_matches_reference(num_rows, with_bias, n):
    """The CCA projection (1536 columns, no bias) and the router down_proj
    (256 columns, bias; it also needs the normed rows)."""
    from vllm.models.zaya.amd import norm_gemv
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("gfx950 only")
    torch.manual_seed(num_rows)
    x = torch.randn(num_rows, H, device="cuda").bfloat16()
    residual = torch.randn(num_rows, H, device="cuda") * 4
    params = [
        (torch.randn(H, device="cuda") * 0.1).bfloat16(),
        (1 + torch.randn(H, device="cuda") * 0.1).bfloat16(),
        (torch.randn(H, device="cuda") * 0.1).bfloat16(),
        (1 + torch.randn(H, device="cuda") * 0.1).bfloat16(),
        (1 + torch.randn(H, device="cuda") * 0.1).bfloat16(),
    ]
    weight = (torch.randn(n, H, device="cuda") * H**-0.5).bfloat16()
    bias = (torch.randn(n, device="cuda") * 0.1).bfloat16() if with_bias else None
    assert norm_gemv.supports(params, weight)
    out, new_residual, normed = norm_gemv.norm_gemv(
        x, residual, params, 1e-6, weight, bias, store_normed=True
    )
    expected, expected_residual, expected_normed = reference(
        x, residual, params, 1e-6, weight, bias
    )
    torch.testing.assert_close(normed, expected_normed, atol=0, rtol=0)
    torch.testing.assert_close(new_residual, expected_residual, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out.float(), expected, atol=2e-2, rtol=2e-2)
