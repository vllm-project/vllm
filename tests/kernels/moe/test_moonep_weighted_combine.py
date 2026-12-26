# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contract test for source weighting with a CPU MoonEP transport."""

import sys
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.prepare_finalize.moonep import (
    MoonEPBufferPool,
    MoonEPExpertWeightLayout,
    MoonEPPrepareAndFinalize,
    MoonEPWeightedCombineMetadata,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)


class WeightedBuffer:
    """Keep distinct outputs for two routes to the same destination rank."""

    def __init__(self, S):
        self.capacity = S

    def dispatch(self, x, weights, ids, counts, *, zero_copy=False):
        assert zero_copy and weights is None
        order = ids.flatten().argsort(stable=True)
        self.shard = x[order // 2]
        return self.shard, None, counts.cumsum(0).int(), order

    def prefetch_weight(self, **kwargs):
        pass

    def combine(self, *, zero_copy=False, **kwargs):
        raise AssertionError("Ordinary combine would lose the source weights")

    def combine_weighted(
        self, *, plan, hidden_nvsh, source_topk_weights_sk, num_tokens, zero_copy
    ):
        assert source_topk_weights_sk.dtype == torch.float32
        assert zero_copy == (hidden_nvsh is self.shard)
        assert num_tokens == 2 and self.capacity == 128
        rows = hidden_nvsh[plan.argsort()].view(self.capacity, 2, -1)
        out = (rows.float() * source_topk_weights_sk.unsqueeze(-1)).sum(1)
        return out.bfloat16(), None, None


@pytest.mark.parametrize("alias", [True, False])
@torch.inference_mode()
def test_moonep_source_weighting(monkeypatch, alias):
    monkeypatch.setitem(sys.modules, "moonep", SimpleNamespace(Buffer=WeightedBuffer))
    pool = MoonEPBufferPool({}, 128)
    x = torch.ones(2, 8, dtype=torch.bfloat16, device="cpu")
    layout = MoonEPExpertWeightLayout(x, x, x, 1)
    pf = MoonEPPrepareAndFinalize(pool, 128, 1, 2, layout, use_shard_views=True)
    ids = torch.tensor([[0, 1], [-1, 1]], dtype=torch.int32, device="cpu")
    weights = torch.tensor([[0.125, 0.875], [0.5, 0.25]], device="cpu")
    hidden, _, meta, _, routes = pf.prepare(
        x, weights, ids, 2, None, False, FusedMoEQuantConfig.make(quant_dtype=None)
    )
    assert isinstance(meta, MoonEPWeightedCombineMetadata)
    assert routes is None
    noop = TopKWeightAndReduceNoOP()
    output = pf.allocate_fused_expert_output(
        tuple(hidden.shape), hidden.dtype, hidden.device, noop
    )
    assert output is hidden
    if not alias:
        output = torch.empty_like(hidden)
    # Expert 0 returns 2, expert 1 returns 6. The invalid route must contribute 0.
    output[: pf.cu_seqlens[0]].fill_(2)
    output[pf.cu_seqlens[0] :].fill_(6)
    combined = torch.empty_like(x)
    pf.finalize(combined, output, weights, ids, False, noop)
    expected = x.new_tensor([5.5, 1.5])[:, None].expand_as(x)
    torch.testing.assert_close(combined, expected, atol=0, rtol=0)
    assert (
        pf.allocate_fused_expert_output(
            tuple(hidden.shape), hidden.dtype, hidden.device, noop
        )
        is None
    )
