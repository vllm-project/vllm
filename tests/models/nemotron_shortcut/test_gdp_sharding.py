# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused GDP in_proj, a MergedColumnParallelLinear with one slice per
householder, gives every TP rank the same heads from every householder."""

import pytest
import torch

from vllm.model_executor import parameter
from vllm.model_executor.layers import linear
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.models.nemotron_shortcut.nvidia.gdp import (
    _make_gdp_sharded_weight_loader,
    gdp_in_proj_output_sizes,
)

pytestmark = pytest.mark.usefixtures("dist_init")

K = 64

# The NemotronShortcutGDPMixer packing, [gate, value, key, query, beta, decay], for two
# householders and small dimensions: (rows, num_householder) per block.
BLOCKS = [(32, 1), (64, 2), (32, 2), (16, 1), (16, 2), (8, 1)]
ROWS = sum(rows for rows, _ in BLOCKS)


@pytest.mark.parametrize("tp_size", [2, 4])
def test_in_proj_shards_by_head(monkeypatch, tp_size):
    # Every element of row i holds i, so a loaded row says which source row it is.
    weight = torch.arange(ROWS, dtype=torch.float32).unsqueeze(1).expand(ROWS, K)
    for tp_rank in range(tp_size):
        for module in (linear, parameter):
            monkeypatch.setattr(
                module, "get_tensor_model_parallel_rank", lambda r=tp_rank: r
            )
            monkeypatch.setattr(
                module, "get_tensor_model_parallel_world_size", lambda: tp_size
            )
        in_proj = MergedColumnParallelLinear(
            K, gdp_in_proj_output_sizes(BLOCKS), bias=False, params_dtype=torch.float32
        )
        # The fused checkpoint tensor, loaded without a shard id.
        in_proj.weight.weight_loader(in_proj.weight, weight.contiguous())

        expected = torch.empty_like(in_proj.weight)
        _make_gdp_sharded_weight_loader(BLOCKS, tp_size, tp_rank)(expected, weight)
        torch.testing.assert_close(in_proj.weight.data, expected, rtol=0, atol=0)
