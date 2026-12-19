# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.model_executor.layers.fused_moe.router.custom_routing_router import (
    CustomRoutingRouter,
)


def test_base_router_skips_eplb_mapping_when_fused() -> None:
    fused = True
    calls = 0

    def _route(hidden_states, gating_output, topk, renormalize):
        if fused:
            router._eplb_applied_in_routing = True
        ids = torch.zeros((hidden_states.shape[0], topk), dtype=torch.int32)
        return torch.ones_like(ids, dtype=torch.float32), ids

    router = CustomRoutingRouter(
        top_k=2, global_num_experts=4, custom_routing_function=_route
    )

    def _track_apply(topk_ids):
        nonlocal calls
        calls += 1
        return topk_ids

    router._apply_eplb_mapping = _track_apply  # type: ignore[method-assign]
    x = torch.zeros((3, 4))
    router.select_experts(x, x)
    assert calls == 0
    fused = False
    router.select_experts(x, x)
    assert calls == 1
