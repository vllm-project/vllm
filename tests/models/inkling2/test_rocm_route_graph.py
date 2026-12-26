# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm Inkling2 fused MoE routing replayed from a captured graph."""

import pytest
import torch

from vllm.models.inkling2.amd import is_supported_rocm_arch
from vllm.platforms import current_platform

if not (current_platform.is_rocm() and is_supported_rocm_arch()):
    pytest.skip("ROCm Inkling2 requires gfx942 or gfx950", allow_module_level=True)

import vllm.models.inkling2.amd.ops.moe as route_module  # noqa: E402
from vllm.models.inkling2.amd.ops.triton_bmm import expert_plan  # noqa: E402

DEVICE = "cuda"
EXPERTS, HIDDEN, TOPK = 16, 512, 8


def _router(tokens: int, quantize: bool):
    g = torch.Generator().manual_seed(1009 + tokens)
    x = torch.randn(tokens, HIDDEN, generator=g).bfloat16().to(DEVICE)
    gate_weight = (torch.randn(EXPERTS, HIDDEN, generator=g) * 0.05).bfloat16()
    bias = torch.randn(EXPERTS, generator=g) * 0.01
    counters = torch.zeros(route_module.NUM_COUNTERS, dtype=torch.int32)
    counts = torch.zeros(EXPERTS, dtype=torch.int32)
    bounds = torch.tensor([0, EXPERTS], dtype=torch.int32).to(DEVICE)
    plan = expert_plan(tokens, TOPK, EXPERTS)
    args = [t.to(DEVICE) for t in (gate_weight, bias, counters, counts)]

    def run():
        (src2dst, gammas, _, tiles), _ = route_module.route(
            x,
            *args,
            TOPK,
            8.0,
            bounds,
            plan,
            quantize=quantize,
        )
        # Rows are placed within their experts by atomics: compare each
        # (token, slot)'s expert and weight, not the row order.
        return tiles[src2dst.long() // plan.tile], gammas[src2dst.long()]

    return run


@pytest.mark.parametrize("tokens", [1, 5, route_module.FUSED_ROUTING_MAX_TOKENS])
@pytest.mark.parametrize("quantize", [False, True])
def test_fused_routing_replays_in_a_graph(monkeypatch, tokens: int, quantize: bool):
    """The fused routing kernel is launched without a cooperative grid (no
    cross-queue waits in a captured decode graph): its token programs rely on
    in-order dispatch to find the router programs' partials. Replayed 1,000
    times from a captured graph, it selects the experts and weights of the
    eager run, which match the separate routing kernels'."""
    run = _router(tokens, quantize)
    expected = run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    for _ in range(20):
        for _ in range(50):
            graph.replay()
        torch.accelerator.synchronize()
        for a, b in zip(captured, expected):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    monkeypatch.setattr(route_module, "FUSED_ROUTING_MAX_TOKENS", 0)
    for a, b in zip(run(), expected):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
