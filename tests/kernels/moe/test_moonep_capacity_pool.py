# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contract tests for the optional MoonEP capacity-pool extension."""

import sys
from types import ModuleType

import pytest
import torch

from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.prepare_finalize.moonep import (
    MoonEPBufferPool,
    MoonEPExpertWeightLayout,
    MoonEPPrepareAndFinalize,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)


class Buffer:
    """External BF16 transport with actual CPU storage and an identity combine."""

    def __init__(self, *, S, H, events, storage=None):
        self.events = events
        self.storage = (
            torch.empty(S, H, dtype=torch.bfloat16, device="cpu")
            if storage is None
            else storage[:S]
        )
        self.output = torch.empty_like(self.storage)
        self.plan = object()
        events.append(S)

    def dispatch(self, x, weights, ids, counts):
        self.storage.copy_(x)
        return self.storage, weights, counts.cumsum(0), self.plan

    def prefetch_weight(self, *, plan, **kwargs):
        assert plan is self.plan

    def combine(self, *, plan, hidden_nvsh, route_weights_nvs):
        assert plan is self.plan
        return self.output.copy_(hidden_nvsh), None, None

    def destroy(self):
        self.events.append(-len(self.storage))


class SharedBuffer(Buffer):
    @classmethod
    def create_capacity_pool(cls, *, capacities, **kwargs):
        owner = cls(S=capacities[-1], **kwargs)
        views = {s: cls(S=s, storage=owner.storage, **kwargs) for s in capacities[:-1]}
        return {capacities[-1]: owner, **views}


def make_pool(monkeypatch, backend, events):
    sdk = ModuleType("moonep")
    monkeypatch.setattr(sdk, "Buffer", backend, raising=False)
    monkeypatch.setitem(sys.modules, "moonep", sdk)
    return MoonEPBufferPool(dict(H=8, S=384, events=events), max_tokens_per_rank=384)


def test_shared_capacity_storage(monkeypatch):
    events = []
    pool = make_pool(monkeypatch, SharedBuffer, events)
    assert not events
    buffers = []
    for n in (129, 1, 384, 128):
        _, buffer = pool.get(n)
        buffers.append(buffer)
        pool.release()
    assert events == [384, 128, 256]
    assert [len(b.storage) for b in buffers] == [256, 128, 384, 128]
    assert buffers[1] is buffers[-1]
    assert len({b.storage.data_ptr() for b in buffers}) == 1
    assert len({b.output.data_ptr() for b in buffers}) == 3
    assert len({b.plan for b in buffers}) == 3
    with pytest.raises(RuntimeError, match="single stream"):
        pool.get(1, stream=torch.Stream(device="cpu"))
    pool.destroy()
    pool.destroy()
    assert events[3:] == [-128, -256, -384]
    with pytest.raises(RuntimeError, match="destroyed"):
        pool.get(1)


def test_legacy_lazy_buffers(monkeypatch):
    events = []
    pool = make_pool(monkeypatch, Buffer, events)
    assert not events
    _, small = pool.get(1)
    assert events == [128]
    _, large = pool.get(257)
    assert pool.get(128)[1] is small
    assert small.storage.data_ptr() != large.storage.data_ptr()
    pool.destroy()
    assert events == [128, 384, -128, -384]


def test_shared_capacity_layer_lease(monkeypatch):
    pool = make_pool(monkeypatch, SharedBuffer, [])
    x = torch.ones(7, 8, dtype=torch.bfloat16, device="cpu")
    ids = torch.zeros(7, 1, dtype=torch.int32, device="cpu")
    weights = torch.ones(7, 1, device="cpu")
    layout = MoonEPExpertWeightLayout(x, x, x, 1)
    first, second = [
        MoonEPPrepareAndFinalize(pool, 384, 1, 1, layout) for _ in range(2)
    ]
    config = FusedMoEQuantConfig.make(quant_dtype=None)
    args = (x, weights, ids, 1, None, False, config)
    with pytest.raises(ValueError, match="capacity exceeded"):
        first.prepare(x.expand(55, -1, -1).reshape(-1, 8), *args[1:])
    hidden = first.prepare(*args)[0]
    with pytest.raises(RuntimeError, match="already in use"):
        second.prepare(*args)
    with pytest.raises(RuntimeError, match="still in use"):
        pool.destroy()
    out = torch.empty_like(x)
    first.finalize(out, hidden, weights, ids, False, TopKWeightAndReduceNoOP())
    assert torch.equal(out, x)
    hidden = second.prepare(*args)[0]
    second.finalize(out, hidden, weights, ids, False, TopKWeightAndReduceNoOP())
    pool.destroy()


def test_invalid_capacity_pool_disposes_owner_once(monkeypatch):
    class AliasedBuffer(Buffer):
        @classmethod
        def create_capacity_pool(cls, *, capacities, **kwargs):
            owner = cls(S=capacities[-1], **kwargs)
            return dict.fromkeys(capacities, owner)

    events = []
    pool = make_pool(monkeypatch, AliasedBuffer, events)
    with pytest.raises(ValueError, match="distinct MoonEP view"):
        pool.get(1)
    pool.destroy()
    assert events == [384, -384]
