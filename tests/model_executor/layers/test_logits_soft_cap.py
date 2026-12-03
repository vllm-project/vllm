# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.layers.logits_processor import soft_cap_
from vllm.platforms import current_platform


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize("rows,vocab", [(1, 1000), (7, 32769), (128, 201024)])
@pytest.mark.parametrize("cap", [30.0, 50.0])
def test_soft_cap_matches_torch_chain(rows, vocab, cap):
    torch.manual_seed(0)
    x = torch.randn(rows, vocab + 64, device="cuda") * 2 * cap
    x[0, :6] = torch.tensor([0.0, -0.0, float("inf"), -float("inf"), 1e-40, -1e-38])
    x[0, 6] = float("nan")

    # A view with a row stride, as `logits[..., :org_vocab_size]`.
    out = x.clone()
    soft_cap_(out[:, :vocab], cap)
    ref = x[:, :vocab].clone().div_(cap).tanh_().mul_(cap)

    assert torch.equal(out[:, :vocab].view(torch.int32), ref.view(torch.int32))
    assert torch.equal(out[:, vocab:], x[:, vocab:])
