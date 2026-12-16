# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.model_executor.kernels.mhc.triton import rmsnorm_nw


def _ref_rmsnorm_nw(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    return xf * torch.rsqrt(var + eps)


@pytest.mark.parametrize("shape", [(4, 64), (2, 3, 128)])
def test_rmsnorm_nw_matches_reference(shape):
    torch.manual_seed(0)
    x = torch.randn(shape, device="cuda", dtype=torch.float32)
    expected = _ref_rmsnorm_nw(x, 1e-6).to(x.dtype)
    actual = rmsnorm_nw(x, 1e-6)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_rmsnorm_nw_large_row_offset():
    # row * stride_row overflows signed int32 at this shape.
    num_rows, hidden = 524289, 4096
    x = torch.ones((num_rows, hidden), device="cuda", dtype=torch.bfloat16)
    out = rmsnorm_nw(x, 1e-6)
    assert out.shape == x.shape
    assert bool(torch.isfinite(out[-1]).all())
    assert out[-1, 0].item() == pytest.approx(1.0, abs=1e-2)
