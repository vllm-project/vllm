# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest import mock

import pytest
import torch

import vllm.model_executor.layers.logits_processor as lp
from vllm.platforms import current_platform


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize(
    "rows,vocab,pad",
    [(1, 1000, 64), (16, 262144, 64), (24, 201024, 3), (128, 201024, 64)],
)
@pytest.mark.parametrize("cap", [30.0, 50.0, 0.1])
def test_soft_cap_matches_torch_chain(rows, vocab, pad, cap):
    torch.manual_seed(0)
    x = torch.randn(rows, vocab + pad, device="cuda") * 2 * cap
    x[0, :6] = torch.tensor([0.0, -0.0, float("inf"), -float("inf"), 1e-40, -1e-38])
    x[0, 6] = float("nan")

    # A view with a row stride, as `logits[..., :org_vocab_size]`.
    out = x.clone()
    with mock.patch.object(lp, "_soft_cap_triton_", wraps=lp._soft_cap_triton_) as k:
        lp.soft_cap_(out[:, :vocab], cap)
    assert k.called == (rows * vocab >= lp._SOFT_CAP_MIN_NUMEL)
    ref = x[:, :vocab].clone().div_(cap).tanh_().mul_(cap)

    assert torch.equal(out[:, :vocab].view(torch.int32), ref.view(torch.int32))
    assert torch.equal(out[:, vocab:], x[:, vocab:])


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
def test_soft_cap_3d():
    torch.manual_seed(0)
    x = torch.randn(4, 8, 201024, device="cuda") * 60
    out = lp.soft_cap_(x.clone(), 30.0)
    assert torch.equal(out, x.clone().div_(30.0).tanh_().mul_(30.0))
