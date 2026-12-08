# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The mixed steps' host-time levers give the plain path's bits: the GDP
prefill gates kernel against PyTorch's eager ops."""

import pytest
import torch
import torch.nn.functional as F

from vllm.models.nemotron_shortcut.nvidia import mixed_fast
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA")


@pytest.mark.parametrize("num_tokens", [1, 7, 300])
@pytest.mark.parametrize("heads,num_householder", [(4, 1), (6, 3)])
@pytest.mark.parametrize("strided", [False, True])
def test_gdp_gates_match_eager(num_tokens, heads, num_householder, strided):
    gen = torch.Generator(device="cuda").manual_seed(num_tokens * heads)
    width = heads * (1 + num_householder) + (5 if strided else 0)
    ab = torch.randn(num_tokens, width, device="cuda", generator=gen) * 4
    ab = ab.to(torch.bfloat16)
    a = ab[:, :heads]
    b = ab[:, heads : heads * (1 + num_householder)]
    if not strided:
        a, b = a.contiguous(), b.contiguous()
    dt_bias = torch.randn(heads, device="cuda", generator=gen)
    neg_exp_a = -torch.rand(heads, device="cuda", generator=gen).exp()

    gates = mixed_fast.gdp_gates(a, b, dt_bias, neg_exp_a, num_householder)
    assert gates is not None
    g, beta = gates
    ref_g = (neg_exp_a * F.softplus(a + dt_bias)).exp()
    ref_beta = b.reshape(num_tokens, num_householder, heads).sigmoid().float()
    assert torch.equal(g, ref_g)
    assert torch.equal(beta, ref_beta)


def test_gdp_gates_decline_other_layouts():
    a = torch.zeros(4, 4, device="cuda", dtype=torch.float32)
    b = torch.zeros(4, 4, device="cuda", dtype=torch.bfloat16)
    dt_bias = torch.zeros(4, device="cuda")
    assert mixed_fast.gdp_gates(a, b, dt_bias, dt_bias, 1) is None
