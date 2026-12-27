# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.models.ergo.nvidia.ops.norm import residual_norm
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Ergo requires CUDA")
@pytest.mark.parametrize("with_shared", [False, True])
@pytest.mark.parametrize(
    ("dtype", "scale"),
    [
        (torch.float32, 1e20),
        (torch.float32, 1.0),
        (torch.float16, 1.0),
        (torch.bfloat16, 1.0),
    ],
)
def test_ergo_residual_norm(dtype: torch.dtype, scale: float, with_shared: bool):
    set_random_seed(0)
    branch = (torch.randn(4, 257, device="cuda") * scale).to(dtype)
    residual = torch.randn(branch.shape, device="cuda") * scale
    shared = (torch.randn(branch.shape, device="cuda") * scale).to(dtype)
    branch[0].zero_()
    residual[0].zero_()
    shared[0].zero_()
    # Exercise the shared normalization independently of the large branch rows.
    branch[1].zero_()
    residual[2].zero_()
    weight = torch.ones(branch.shape[-1], device="cuda")
    eps = 1e-5

    res, out = residual_norm(
        branch,
        residual,
        weight,
        weight,
        weight,
        weight,
        eps,
        shared if with_shared else None,
        weight if with_shared else None,
    )

    def rms(x: torch.Tensor) -> torch.Tensor:
        x = x.double()
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)

    branch_ref = branch.double()
    if with_shared:
        branch_ref = (branch_ref + rms(shared).bfloat16().double()).bfloat16()
    res_ref = (residual.double() + rms(branch_ref)).float()
    out_ref = rms(res_ref).to(dtype)
    torch.testing.assert_close(res, res_ref, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(out, out_ref, rtol=1e-5, atol=1e-5)
