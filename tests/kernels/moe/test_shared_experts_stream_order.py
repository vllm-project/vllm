# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Aux-stream shared experts are issued after the routed chain on gfx950 (so graph
replay keeps the routed chain on the launch stream) and before it elsewhere; the
output is the same either way, eager and under graph capture."""

import pytest
import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts
from vllm.platforms import current_platform

if not current_platform.is_cuda_alike():
    pytest.skip("needs a GPU", allow_module_level=True)


class _Shared(torch.nn.Module):
    def __init__(self, log: list[str]):
        super().__init__()
        self.w = torch.nn.Parameter(torch.randn(64, 64, device="cuda") / 8)
        self.log = log

    def forward(self, x):
        self.log.append("shared")
        return x @ self.w


@pytest.mark.parametrize("graph", [False, True])
def test_issue_order_and_output(graph: bool):
    routed_first = False
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx950

        routed_first = on_gfx950()
    torch.manual_seed(0)
    log: list[str] = []
    moe_config = FusedMoEConfig(
        num_experts=2,
        experts_per_token=1,
        hidden_dim=64,
        intermediate_size=64,
        num_local_experts=2,
        num_logical_experts=2,
        activation=MoEActivation.SILU,
        device="cuda",
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.float32,
        routing_method=RoutingMethodType.TopK,
    )
    shared = _Shared(log)
    se = SharedExperts(shared, moe_config, False, lambda: False)
    x = torch.randn(8, 64, device="cuda")
    w_r = torch.randn(64, 64, device="cuda") / 8

    def step():
        assert se.maybe_forward_async(x)
        log.append("routed")
        r = x @ w_r
        se.wait()
        return r + se.output

    ref = x @ w_r + x @ shared.w
    if graph:
        step()  # warm up outside capture
        torch.accelerator.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = step()
        g.replay()
    else:
        out = step()
    torch.accelerator.synchronize()
    assert log[-2:] == (["routed", "shared"] if routed_first else ["shared", "routed"])
    torch.testing.assert_close(out, ref)
