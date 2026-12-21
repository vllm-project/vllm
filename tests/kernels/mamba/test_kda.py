# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared KDA kernels with strided projections and paged state."""

import pytest
import torch
import torch.nn.functional as F

from vllm.model_executor.layers.mamba.ops import kda
from vllm.platforms import current_platform


def test_empty_packed_decode():
    state = torch.ones(2, 4, 128, 128)
    out = torch.empty(1, 0, 4, 128)
    result, updated = kda.fused_recurrent_kda_packed_decode(
        torch.empty(0, 3 * 512),
        torch.empty_like(out),
        torch.empty(1, 0, 4),
        torch.zeros(4),
        torch.zeros(512),
        -5.0,
        state,
        torch.empty(0, dtype=torch.int32),
        out=out,
    )
    assert result is out and updated is state
    torch.testing.assert_close(updated, torch.ones_like(state))


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="Triton KDA kernels")
@pytest.mark.parametrize("lower_bound", [-5.0, None])
@torch.inference_mode()
def test_strided_kda_decode(lower_bound):
    torch.manual_seed(42)
    with torch.device("cuda"):
        packed = torch.randn(3, 3 * 256 + 2, dtype=torch.bfloat16)
        mixed, beta = packed.split([3 * 256, 2], dim=-1)
        g = torch.randn(1, 3, 2, 128, dtype=torch.bfloat16)
        a, bias = torch.randn(2), torch.randn(2, 128)
        state = torch.randn(4, 2, 128, 128) * 0.1
        slots = torch.tensor([3, 0, 1], dtype=torch.int32)
        loc = torch.arange(4, dtype=torch.int32)

    q, k, v = [x.view_as(g) for x in mixed.chunk(3, dim=-1)]
    qf, kf = F.normalize(q.float(), dim=-1), F.normalize(k.float(), dim=-1)
    logits = g.float() + bias
    scale = a[:, None].exp()
    if lower_bound is None:
        gate = -scale * F.softplus(logits)
    else:
        gate = lower_bound * torch.sigmoid(scale * logits)
    h = state[slots] * gate[0].exp().unsqueeze(-2)
    delta = v[0].float() - (h * kf[0].unsqueeze(-2)).sum(-1)
    delta *= beta.float().sigmoid().unsqueeze(-1)
    h += delta.unsqueeze(-1) * kf[0].unsqueeze(-2)
    expected = (h * qf[0].unsqueeze(-2)).sum(-1) * 128**-0.5
    expected[1].zero_()
    expected_state = state.clone()
    expected_state[3], expected_state[1] = h[0], h[2]

    for packed_decode in (True, False):
        buf = torch.full_like(g, torch.nan)
        args = (g, beta.unsqueeze(0), a, bias, lower_bound, state.clone())
        if packed_decode:
            out, cache = kda.fused_recurrent_kda_packed_decode(
                mixed, *args, slots, out=buf
            )
        else:
            out, cache = kda.fused_recurrent_kda(q, k, v, *args, loc, slots, out=buf)
        assert out is buf
        torch.testing.assert_close(out[0].float(), expected, atol=1e-5, rtol=0.005)
        torch.testing.assert_close(cache, expected_state, atol=1e-6, rtol=1e-5)
