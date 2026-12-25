# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

import tests.kernels.moe.test_moe_weight_loading_padded as loading
from vllm.models.ergo.nvidia.moe import _nvfp4_expert_rows

Loader = loading.TestLoadWeightsExpertMapping


@pytest.mark.parametrize("bounds,shape", [("15:17", (2,)), ("1:3", (1,))])
def test_nvfp4_invalid_slab(bounds, shape):
    """Out-of-range and shape-mismatched slabs must not load silently."""
    with pytest.raises(ValueError, match="Invalid expert range"):
        list(_nvfp4_expert_rows(f"up_proj[{bounds}]", torch.empty(shape), 16))


@pytest.mark.parametrize("proj,shard", [("up_proj", "w1"), ("down_proj", "w2")])
@pytest.mark.parametrize(
    "field", ["weight", "weight_scale", "weight_scale_2", "input_scale"]
)
def test_nvfp4_slab(proj, shard, field):
    mapping = Loader._mapping(
        ("up_proj", "down_proj", None), num_redundant_experts=2, is_gated=False
    )
    suffix = "" if field == "weight" else f"_{field}"
    if field in ("weight", "weight_scale"):
        slab = torch.arange(24, dtype=torch.uint8).reshape(2, 4, 3)
    else:
        slab = torch.tensor([0.5, 1.5])
    rows = _nvfp4_expert_rows(f"{proj}{suffix}[1:3]", slab, 16)
    calls = Loader._load(mapping, rows, field, is_gated=False, num_redundant_experts=2)
    # Physical slot 17 replicates logical expert 1.
    assert [c[2] for c in calls] == [1, 17, 2]
    for _, shard_id, expert, value in calls:
        assert shard_id == shard
        torch.testing.assert_close(value, slab[int(expert == 2)], rtol=0, atol=0)
