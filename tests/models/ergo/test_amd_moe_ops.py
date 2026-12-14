# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's AMD MoE ops: the route-major permute map handed to the per-expert
norm hook."""

import pytest
import torch

from vllm.models.ergo.amd.ops.moe import route_major_permuted_idx

# Each token routes to local experts 1 and 2, remote experts 5 and 6, and
# padding (-1).
_ROUTE_ROW = [1, 5, -1, 2, 6, -1, 1, 5]
_LOCAL_MASK = [0, 1, 1, 0, 0, 0, 0, 0]


@pytest.mark.parametrize("num_tokens", [1, 130])
@pytest.mark.parametrize("use_mask", [False, True])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
def test_route_major_permuted_idx(num_tokens, use_mask, ids_dtype):
    """Route (t, k) maps to `t * top_k + k`; padding routes and routes to
    experts outside AITER's 0/1 mask map to `-1`. 130 tokens leave a partial
    last block; `topk_ids` is a view with a padded row stride."""
    top_k = len(_ROUTE_ROW)
    row = torch.tensor(_ROUTE_ROW, dtype=ids_dtype, device="cuda")
    padded = torch.full((num_tokens, top_k + 3), 7, dtype=ids_dtype, device="cuda")
    padded[:, :top_k] = row
    topk_ids = padded[:, :top_k]
    mask = (
        torch.tensor(_LOCAL_MASK, dtype=torch.int32, device="cuda")
        if use_mask
        else None
    )

    local = [e >= 0 and (not use_mask or _LOCAL_MASK[e]) for e in _ROUTE_ROW]
    expected = torch.tensor(
        [
            [t * top_k + k if local[k] else -1 for k in range(top_k)]
            for t in range(num_tokens)
        ],
        dtype=torch.int32,
        device="cuda",
    )
    torch.testing.assert_close(
        route_major_permuted_idx(topk_ids, mask), expected, atol=0, rtol=0
    )
