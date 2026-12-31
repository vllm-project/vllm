# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contract tests for the optional MoonEP capacity-pool extension."""

import sys
from types import MappingProxyType, ModuleType, SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEKernelModularImpl,
)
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
        sizes = torch.nn.functional.pad(counts, (0, 1))
        return self.storage, weights, sizes.cumsum(0, dtype=torch.int32), self.plan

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
    layout = MoonEPExpertWeightLayout(x[:2], x[:2], x[:2], 1)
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


@pytest.mark.parametrize("fail", [False, True])
def test_read_only_mapping_cleanup(monkeypatch, fail):
    class ReadOnly(SharedBuffer):
        @classmethod
        def create_capacity_pool(cls, **kwargs):
            return MappingProxyType(super().create_capacity_pool(**kwargs))

        def destroy(self):
            super().destroy()
            if fail and len(self.storage) == 128:
                raise RuntimeError("view teardown")

    events = []
    pool = make_pool(monkeypatch, ReadOnly, events)
    pool.get(1)
    pool.release()
    if fail:
        with pytest.raises(RuntimeError, match="view teardown"):
            pool.destroy()
    pool.destroy()
    assert events == [384, 128, 256, -128, -256, -384]


@pytest.mark.parametrize("tokens", [1, 129])
def test_multi_rank_without_dp_metadata(monkeypatch, tokens):
    pool = make_pool(monkeypatch, SharedBuffer, [])
    x = torch.ones(tokens, 8, dtype=torch.bfloat16, device="cpu")
    w = x.new_ones((2, 8, 8))
    pf = MoonEPPrepareAndFinalize(pool, 384, 2, 1, MoonEPExpertWeightLayout(w, w, w, 1))
    args = (x, x.new_ones((tokens, 1)), x.new_zeros((tokens, 1), dtype=torch.int32))
    config = FusedMoEQuantConfig.make(quant_dtype=None)
    hidden = pf.prepare(*args, 1, None, False, config)[0]
    assert hidden.size(0) == 384
    pf.finalize(
        torch.empty_like(x), hidden, args[1], args[2], False, TopKWeightAndReduceNoOP()
    )
    pool.destroy()


def test_expert_failure_releases_only_its_own_step(monkeypatch):
    pool = make_pool(monkeypatch, SharedBuffer, [])
    x = torch.ones(3, 8, dtype=torch.bfloat16, device="cpu")
    ids = x.new_zeros((3, 1), dtype=torch.int32)
    weights = x.new_ones((3, 1), dtype=torch.float32)
    w = x.new_ones((2, 8, 8))
    layout = MoonEPExpertWeightLayout(w, w, w, 1)
    pf, other = [MoonEPPrepareAndFinalize(pool, 384, 1, 1, layout) for _ in range(2)]
    config = FusedMoEQuantConfig.make(quant_dtype=None)

    def fail(**kwargs):
        raise RuntimeError("injected expert error")

    # Exercise the production prepare -> experts -> finalize exception boundary.
    impl = SimpleNamespace(
        prepare_finalize=pf,
        fused_experts=SimpleNamespace(output_hidden_dim=lambda n: n),
        _prepare=lambda *args: pf.prepare(*args, config),
        _fused_experts=fail,
    )
    with pytest.raises(RuntimeError, match="injected expert error"):
        FusedMoEKernelModularImpl.apply(
            impl, x, w, w, ids, weights, global_num_experts=1
        )
    args = (x, weights, ids, 1, None, False, config)
    for holder in (other, pf):
        hidden = holder.prepare(*args)[0]
        if holder is other:
            pf.abort()
            with pytest.raises(RuntimeError, match="already in use"):
                pf.prepare(*args)
        holder.finalize(
            torch.empty_like(x), hidden, weights, ids, False, TopKWeightAndReduceNoOP()
        )
    pool.destroy()


def test_failed_device_step_blocks_reuse(monkeypatch):
    pool = make_pool(monkeypatch, SharedBuffer, [])
    stream = torch.Stream(device="cpu")
    pool.get(1, stream=stream)
    pool.release(failed=True)
    with pytest.raises(RuntimeError, match="retired"):
        pool.get(1, stream=stream)
    pool.destroy()


@pytest.mark.parametrize("shared", [True, False])
def test_v01_replicated_experts(monkeypatch, shared):
    # Rank 1 owns experts 3,4,5 and also processes replicas 0,2. Slot -1
    # is empty. The last physical row is outside all padded groups.
    x = torch.arange(8, device="cpu").bfloat16()[:, None].expand(8, 8).contiguous()
    routes = torch.arange(1, 9, device="cpu").float()
    copies = torch.tensor([[-1, -1, -1], [0, 2, -1]], dtype=torch.int32, device="cpu")
    plan = SimpleNamespace(experts_to_copy=copies)
    events = []

    class ModernBuffer:
        def __init__(self, *, S, group, E, num_ep_ranks, weight, grad):
            assert E == 6 and num_ep_ranks == 2 and group.rank() == 1
            assert weight == (8, 8) and grad is None
            self.capacity = S
            events.append(S)

        def dispatch(self, *args):
            ends = copies.new_tensor([2, 2, 3, 5, 7, 7])
            return x, routes, ends, plan

        def combine(self, *, plan, hidden_nvsh, route_weights_nvs):
            assert plan.experts_to_copy is copies
            restored = hidden_nvsh.new_zeros((self.capacity, hidden_nvsh.size(-1)))
            restored[: len(hidden_nvsh)] = hidden_nvsh
            return restored, None, None

        def destroy(self):
            pass

    if shared:

        def create(*, capacities, **kwargs):
            return {s: ModernBuffer(S=s, **kwargs) for s in capacities}

        monkeypatch.setattr(ModernBuffer, "create_capacity_pool", create, raising=False)
    spec = SimpleNamespace(from_tensors=lambda gate, up, down: gate.shape[1:])
    sdk = SimpleNamespace(Buffer=ModernBuffer, ExpertSpec=spec, ExpertPool=object)
    monkeypatch.setitem(sys.modules, "moonep", sdk)
    pool = MoonEPBufferPool(
        dict(E=6, B=1, num_ep_ranks=2, group=SimpleNamespace(rank=lambda: 1)), 384
    )
    w = x.new_ones((7, 8, 8))
    pf = MoonEPPrepareAndFinalize(pool, 384, 2, 6, MoonEPExpertWeightLayout(w, w, w, 1))
    ids = copies.new_zeros((8, 1))
    weights = routes[:, None]
    config = FusedMoEQuantConfig.make(quant_dtype=None)
    hidden, _, meta, _, routed = pf.prepare(x, weights, ids, 6, None, False, config)
    assert events == ([128, 256, 384] if shared else [384])
    assert meta.expert_num_tokens.tolist() == [2, 0, 2, 2, 0, 1, 0]
    assert routed.tolist() == [4, 5, 6, 7, 1, 2, 3, 8]
    factors = routes.new_tensor([1, 1, 3, 3, 4, 4, 6, 0])
    computed = hidden * (routed * factors).bfloat16()[:, None]
    out = torch.empty_like(x)
    pf.finalize(out, computed, weights, ids, False, TopKWeightAndReduceNoOP())
    expected = (
        x * (routes * routes.new_tensor([4, 4, 6, 1, 1, 3, 3, 0])).bfloat16()[:, None]
    )
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    pool.destroy()
