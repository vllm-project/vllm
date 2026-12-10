# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests the route-major permute map of `route_major_moe_output`."""

import pytest
import torch

from vllm.model_executor.layers.fused_moe.moe_output import route_major_moe_output
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Triton kernel needs CUDA/ROCm."
)

NUM_EXPERTS = 64
LOCAL_EXPERTS = slice(16, 32)


@pytest.mark.parametrize("num_tokens", [1, 7, 64, 130, 1000])
@pytest.mark.parametrize("top_k", [1, 6, 8])
@pytest.mark.parametrize("mode", ["none", "map", "mask"])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
def test_route_major_permuted_idx(num_tokens, top_k, mode, ids_dtype):
    """Local routes map to `t * top_k + k`; padding (`-1`) and remote routes
    map to `-1`, whether the caller passes an expert map or AITER's 0/1 mask."""
    torch.manual_seed(num_tokens * top_k)
    device = torch.device(current_platform.device_type)
    scores = torch.rand(num_tokens, NUM_EXPERTS, device=device)
    topk_ids = scores.topk(top_k, dim=-1).indices.to(ids_dtype)
    topk_ids[::3] = -1
    routes = torch.empty(num_tokens * top_k, 8, device=device)
    weights = torch.empty(num_tokens, top_k, device=device)

    local = topk_ids >= 0
    if mode == "none":
        out = route_major_moe_output(routes, weights, topk_ids, None)
    else:
        expert_map = torch.full((NUM_EXPERTS,), -1, dtype=torch.int32, device=device)
        expert_map[LOCAL_EXPERTS] = torch.arange(16, dtype=torch.int32, device=device)
        local &= expert_map[topk_ids.clamp(min=0)] >= 0
        if mode == "map":
            out = route_major_moe_output(routes, weights, topk_ids, expert_map)
        else:
            mask = torch.zeros(NUM_EXPERTS + 1, dtype=torch.int32, device=device)
            mask[:NUM_EXPERTS] = expert_map >= 0
            out = route_major_moe_output(
                routes, weights, topk_ids, None, expert_mask=mask
            )

    idx = torch.arange(num_tokens * top_k, device=device).view(num_tokens, top_k)
    expected = torch.where(local, idx, -1).to(torch.int32)
    assert out.expanded_idx_to_permuted_idx.dtype == torch.int32
    torch.testing.assert_close(
        out.expanded_idx_to_permuted_idx, expected, atol=0, rtol=0
    )


def test_route_major_permuted_idx_row_slice():
    """A row slice of a larger `topk_ids` (chunked callers) indexes by stride."""
    device = torch.device(current_platform.device_type)
    topk_ids = torch.arange(40, dtype=torch.int32, device=device).view(10, 4)
    topk_ids[3, 1] = -1
    routes = torch.empty(16, 8, device=device)
    weights = torch.empty(4, 4, device=device)
    out = route_major_moe_output(routes, weights, topk_ids[2:6], None)
    expected = torch.arange(16, dtype=torch.int32, device=device).view(4, 4)
    expected[1, 1] = -1
    torch.testing.assert_close(out.expanded_idx_to_permuted_idx, expected)
