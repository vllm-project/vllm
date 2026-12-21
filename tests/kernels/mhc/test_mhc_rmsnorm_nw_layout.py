# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.model_executor.kernels.mhc.triton import rmsnorm_nw


def _ref_rmsnorm_nw(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


@pytest.mark.parametrize("shape", [(8, 256), (2, 3, 128)])
def test_rmsnorm_nw_noncontiguous_views(shape):
    torch.manual_seed(0)
    eps = 1e-6
    x = torch.randn(shape, dtype=torch.float32, device="cuda") * 2
    expected = _ref_rmsnorm_nw(x, eps)

    pad = torch.empty(*shape[:-1], 2 * shape[-1], dtype=x.dtype, device="cuda")
    pad[..., ::2] = x
    x_inner = pad[..., ::2]
    assert not x_inner.is_contiguous()

    x_t = x.transpose(-1, -2).contiguous().transpose(-1, -2)
    assert not x_t.is_contiguous()

    for view in (x, x_inner, x_t):
        out = rmsnorm_nw(view, eps)
        assert out.shape == x.shape
        torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)
