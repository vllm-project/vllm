# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MoonEP BF16 source prefixes and physical destination segments on CPU."""

import sys
from types import SimpleNamespace

import pytest
import torch

from vllm.forward_context import DPMetadata, ForwardContext, override_forward_context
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

    def group(self, x, weights, ids, counts, n):
        assert x.shape == (self.capacity, H)
        assert ids.shape == weights.shape == (self.capacity, K)
        flat = ids[:n].flatten().long()
        torch.testing.assert_close(counts, torch.bincount(flat, minlength=E).int())
        order = flat.argsort(stable=True)
        rows = x.new_full((self.capacity * K, H), float("nan"))
        rows[: order.numel()] = x[order // K]
        routes = weights.new_zeros(len(rows))
        routes[: order.numel()] = weights.flatten()[order]
        ends = torch.nn.functional.pad(counts, (0, E // 2)).cumsum(0, dtype=torch.int32)
        return rows, routes, ends, order

    def dispatch(self, x, weights, ids, counts):
        return self.group(x, weights, ids, counts, self.capacity)

    def prefetch_weight(self, **kwargs):
        pass

    def combine(self, plan, hidden_nvsh, route_weights_nvs):
        restored = hidden_nvsh[plan.argsort()].reshape(-1, K, H).sum(1)
        out = hidden_nvsh.new_full((self.capacity, H), float("nan"))
        out[: len(restored)] = restored
        return out, None, None


class ValidBuffer(FixedBuffer):
    supports_valid_tokens = True

    def dispatch(self, x, weights, ids, counts, *, num_valid_tokens=None):
        n = self.capacity if num_valid_tokens is None else num_valid_tokens
        return self.group(x, weights, ids, counts, n)


def make_prepare(monkeypatch, buffer, ranks=1):
    monkeypatch.setitem(sys.modules, "moonep", SimpleNamespace(Buffer=buffer))
    pool = MoonEPBufferPool({}, S)
    layout = make_moonep_weight_layout(
        torch.zeros(E, 2 * H, H, dtype=torch.bfloat16),
        torch.zeros(E, H, H, dtype=torch.bfloat16),
        num_prefetch_slots=E // 2,
    )
    return MoonEPPrepareAndFinalize(pool, S, ranks, E, layout)


def prepare(pf, tokens):
    x = torch.arange(tokens).remainder(5).bfloat16()[:, None].expand(-1, H)
    ids = torch.arange(tokens * K).reshape(tokens, K).remainder(E)
    weights = torch.full((tokens, K), 0.125)
    rows, _, meta, _, routes = pf.prepare(
        x, weights, ids, E, None, False, FusedMoEQuantConfig.make(quant_dtype=None)
    )
    assert meta is not None and meta.expert_num_tokens is not None
    assert routes is not None
    return x, weights, ids, rows, routes, meta.expert_num_tokens


@pytest.mark.parametrize("buffer", [FixedBuffer, ValidBuffer])
@pytest.mark.parametrize("tokens", [0, 37, 700, 1024])
def test_moonep_valid_rows(monkeypatch, buffer, tokens):
    pf = make_prepare(monkeypatch, buffer)
    x, weights, ids, rows, routes, sizes = prepare(pf, tokens)
    expected = tokens if buffer is ValidBuffer else pf.buffer_pool.capacity_for(tokens)
    assert sizes.sum().item() == pf.cu_seqlens[-1].item() == expected * K
    result = torch.full_like(rows, float("nan"))
    start = 0
    for expert, end in enumerate(pf.cu_seqlens.tolist()):
        result[start:end] = rows[start:end] * (expert + 1) * routes[start:end, None]
        start = end
    out = torch.empty_like(x)
    pf.finalize(out, result, weights, ids, False, TopKWeightAndReduceNoOP())
    reference = x * ((ids + 1) * weights).sum(1, keepdim=True)
    torch.testing.assert_close(out, reference.bfloat16(), rtol=0, atol=0)


def test_idle_source_receives_aligned_segments(monkeypatch):
    # The peer has 129 tokens. We receive 387 routes and execute four
    # segments padded to 128 rows, including a nonempty replica slot.
    sizes = torch.tensor(
        [128, 128, 128, 0, 0, 0, 0, 0, 128, 0, 0, 0], dtype=torch.int32
    )

    class Receiver(ValidBuffer):
        def dispatch(self, x, weights, ids, counts, *, num_valid_tokens=None):
            assert num_valid_tokens == 0 and counts.sum() == 0
            assert self.capacity == len(x) == 256
            rows = x.new_zeros((self.capacity * K, H))
            routes = weights.new_zeros(len(rows))
            for start, n in enumerate([127, 127, 127, 6]):
                routes[start * 128 : start * 128 + n] = 1
            return rows, routes, sizes.cumsum(0, dtype=torch.int32), object()

        def combine(self, plan, hidden_nvsh, route_weights_nvs):
            return hidden_nvsh.new_zeros((self.capacity, H)), None, None

    pf = make_prepare(monkeypatch, Receiver, ranks=2)
    dp = DPMetadata(torch.tensor([0, 129], dtype=torch.int32))
    with override_forward_context(ForwardContext({}, {}, {}, dp_metadata=dp)):
        x, weights, ids, rows, routes, actual = prepare(pf, 0)
    torch.testing.assert_close(actual, sizes)
    assert routes.sum() == 387
    out = torch.empty_like(x)
    pf.finalize(out, rows, weights, ids, False, TopKWeightAndReduceNoOP())
    assert out.shape == (0, H)


@pytest.mark.parametrize("failure", ["dtype", "length", "device"])
def test_reject_invalid_segment_metadata(monkeypatch, failure):
    class Broken(FixedBuffer):
        def dispatch(self, x, weights, ids, counts):
            x, weights, ends, plan = super().dispatch(x, weights, ids, counts)
            if failure == "length":
                ends = ends[:-1]
            elif failure == "device":
                ends = ends.to("meta")
            else:
                ends = ends.float()
            return x, weights, ends, plan

    with pytest.raises(ValueError, match="offset per MoonEP weight row"):
        prepare(make_prepare(monkeypatch, Broken), 3)


def test_short_combine_cannot_broadcast(monkeypatch):
    class Short(ValidBuffer):
        def combine(self, plan, hidden_nvsh, route_weights_nvs):
            return hidden_nvsh[:1], None, None

    pf = make_prepare(monkeypatch, Short)
    x, weights, ids, rows, _, _ = prepare(pf, 3)
    with pytest.raises(ValueError, match="combine output"):
        pf.finalize(
            torch.empty_like(x), rows, weights, ids, False, TopKWeightAndReduceNoOP()
        )
