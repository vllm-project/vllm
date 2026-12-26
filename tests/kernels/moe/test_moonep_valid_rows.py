# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check both MoonEP dispatch contracts with a single-rank CPU transport."""

import sys
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.prepare_finalize.moonep import (
    MoonEPBufferPool,
    MoonEPPrepareAndFinalize,
    make_moonep_weight_layout,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)

E, K, H, S = 8, 6, 128, 1024


class FixedBuffer:
    def __init__(self, S):
        self.capacity = S

    def group(self, x, weights, ids):
        order = ids.flatten().argsort(stable=True)
        counts = torch.bincount(ids.flatten().long(), minlength=E + 1)
        plan = SimpleNamespace(order=order, local_counts=counts)
        # Poison the unused allocation so accidental tail consumption is visible.
        rows = x.new_full((self.capacity * K, H), float("nan"))
        rows[: order.numel()] = x[order // K]
        routes = weights.new_zeros(len(rows))
        routes[: order.numel()] = weights.flatten()[order]
        return rows, routes, plan

    def dispatch(self, x, weights, ids, counts):
        assert len(x) == self.capacity
        rows, routes, plan = self.group(x, weights, ids)
        torch.testing.assert_close(counts, plan.local_counts[:E].int())
        return rows, routes, plan.local_counts.cumsum(0).int(), plan

    def prefetch_weight(self, **kwargs):
        pass

    def combine(self, plan, hidden_nvsh, route_weights_nvs):
        restored = hidden_nvsh[plan.order.argsort()]
        return restored.reshape(-1, K, H).sum(1), None, None


class ValidBuffer(FixedBuffer):
    def dispatch_valid_rows(self, x, weights, ids):
        return self.group(x, weights, ids)


@pytest.mark.parametrize("buffer", [FixedBuffer, ValidBuffer])
@pytest.mark.parametrize("tokens", [0, 37, 700, 1024])
def test_moonep_valid_rows(monkeypatch, buffer, tokens):
    monkeypatch.setitem(sys.modules, "moonep", SimpleNamespace(Buffer=buffer))
    pool = MoonEPBufferPool({}, S)
    layout = make_moonep_weight_layout(
        torch.zeros(E, 2 * H, H, dtype=torch.bfloat16),
        torch.zeros(E, H, H, dtype=torch.bfloat16),
        num_prefetch_slots=1,
    )
    pf = MoonEPPrepareAndFinalize(pool, S, 1, E, layout)
    x = torch.arange(tokens).remainder(5).bfloat16()[:, None].expand(-1, H)
    ids = torch.arange(tokens * K).reshape(tokens, K).remainder(E)
    weights = torch.full((tokens, K), 0.125)
    rows, _, meta, _, routes = pf.prepare(
        x, weights, ids, E, None, False, FusedMoEQuantConfig.make(quant_dtype=None)
    )
    expected = (tokens if buffer is ValidBuffer else pool.capacity_for(tokens)) * K
    assert meta is not None and meta.expert_num_tokens is not None
    assert meta.expert_num_tokens.sum().item() == expected
    assert pf.cu_seqlens[-1].item() == expected
    assert routes is not None
    result = torch.full_like(rows, float("nan"))
    start = 0
    for expert, end in enumerate(pf.cu_seqlens.tolist()):
        result[start:end] = rows[start:end] * (expert + 1) * routes[start:end, None]
        start = end
    out = torch.empty_like(x)
    pf.finalize(out, result, weights, ids, False, TopKWeightAndReduceNoOP())
    reference = x * ((ids + 1) * weights).sum(1, keepdim=True)
    torch.testing.assert_close(out, reference.bfloat16(), rtol=0, atol=0)
