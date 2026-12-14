# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gfx950 HIP router tail against `_router_tail_kernel`'s math in PyTorch
(FP32 between layers, BF16 matmul inputs): router_hidden matches, and the
picked expert matches except where the two best biased scores nearly tie."""

import pytest
import torch
import torch.nn.functional as F

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm gfx950 only"
)

R, CLASSES = 256, 17


def reference(
    hidden, states, scale, norm, fc1_w, fc1_b, fc2_w, fc2_b, out_w, bias, eps
):
    x = hidden.float()
    if states is not None:
        x = x + states.float() * scale.float()
    router_hidden = x.to(hidden.dtype)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * norm.float()
    h = F.gelu(x.bfloat16().float() @ fc1_w.float().T + fc1_b.float())
    h = F.gelu(h.bfloat16().float() @ fc2_w.float().T + fc2_b.float())
    probs = (h.bfloat16().float() @ out_w.float().T).softmax(-1)
    return router_hidden, probs, probs + bias


@pytest.mark.parametrize("rows_per_workgroup", [None, 4, 16])
@pytest.mark.parametrize("num_tokens", [1, 2, 3, 24, 384, 768, 1024, 3000])
@pytest.mark.parametrize("use_eda", [False, True])
@torch.inference_mode()
def test_matches_reference(num_tokens, use_eda, rows_per_workgroup):
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("gfx950 only")
    from vllm.models.zaya.amd.router_tail import router_tail
    from vllm.models.zaya.nvidia.routing import _new_routing

    g = torch.Generator(device="cuda").manual_seed(num_tokens)

    def rand(*shape, std=1.0, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=g, device="cuda") * std).to(dtype)

    hidden, states, scale = rand(num_tokens, R), rand(num_tokens, R), rand(R)
    if not use_eda:
        states = scale = None
    weights = (
        1.0 + rand(R, std=0.1),
        rand(R, R, std=R**-0.5),
        rand(R, std=0.1),
        rand(R, R, std=R**-0.5),
        rand(R, std=0.1),
        rand(CLASSES, R, std=R**-0.5),
        rand(CLASSES, std=0.01, dtype=torch.float32),
        1e-5,
    )
    routing = _new_routing(hidden, 1)
    router_hidden = torch.empty_like(hidden)
    router_tail(
        hidden, states, scale, *weights, routing, router_hidden, rows_per_workgroup
    )
    # A second call gives the same result
    again = _new_routing(hidden, 1)
    router_tail(
        hidden,
        states,
        scale,
        *weights,
        again,
        torch.empty_like(hidden),
        rows_per_workgroup,
    )
    torch.testing.assert_close(again, routing, atol=0, rtol=0)
    expected_hidden, probs, biased = reference(hidden, states, scale, *weights)
    torch.testing.assert_close(router_hidden, expected_hidden, atol=0, rtol=2**-7)

    ids = routing[:, 1].contiguous().view(torch.int32).long()
    top2 = biased.topk(2, -1).values
    expected = biased.argmax(-1)
    near_tie = (top2[:, 0] - top2[:, 1]) < 2e-3
    expected_weight = probs.gather(1, expected[:, None])[:, 0]
    skip = expected == CLASSES - 1
    expected_ids = expected.masked_fill(skip, 0)
    expected_weight = expected_weight.masked_fill(skip, 0)
    agree = ids == expected_ids
    assert bool((agree | near_tie).all())
    torch.testing.assert_close(
        routing[:, 0][agree], expected_weight[agree], atol=2e-3, rtol=0
    )
