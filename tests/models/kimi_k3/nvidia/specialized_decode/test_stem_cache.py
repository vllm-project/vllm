# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Graph ownership, shape guards and fallback for the KDA stem cache."""

from collections import namedtuple
from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import stem_cache

Descriptor = namedtuple("Descriptor", "uniform_token_count num_tokens num_ubatches")


class Manager:
    def __init__(self):
        self._capture_mem_samples = None
        self._capture_descs = {
            "full": [
                Descriptor(6, 6, 1),
                Descriptor(6, 12, 1),
                Descriptor(6, 18, 1),
                Descriptor(6, 12, 2),
                Descriptor(1, 12, 1),
            ]
        }
        self.graphs = {d: object() for d in self._capture_descs["full"]}


@pytest.fixture
def cache(monkeypatch):
    monkeypatch.setattr(stem_cache, "signature", lambda rt, widths: 123)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    obj = object.__new__(stem_cache.Cache)
    obj.ready = True
    obj.capturing = False
    obj.widths = stem_cache.WIDTHS
    obj.owner = None
    obj.table = torch.zeros(1)
    obj.source = 123
    obj.addresses = stem_cache.ptr(obj.table)
    return obj


def test_graph_ownership_and_reload_fallback(cache):
    manager = Manager()
    old = manager.graphs.copy()
    target = Descriptor(6, 12, 1)
    alternate = object()

    def capture():
        assert manager._capture_descs == {"full": [target]}
        assert cache.capturing
        manager.graphs[target] = alternate

    manager._capture_mem_samples = []
    cache.capture_alternates(manager, "full", capture)
    assert manager._extra_stem_graph_count == 1
    assert manager.graphs == old and not cache.bound()
    manager._capture_mem_samples = None
    cache.capture_alternates(manager, "full", capture)
    assert manager.graphs == {**old, target: alternate}
    assert cache.bound() and not cache.capturing
    cache.invalidate()
    cache.invalidate()
    assert manager.graphs == old and not cache.ready


@pytest.mark.parametrize("incomplete", [True, False])
def test_capture_failure_restores_stock(cache, incomplete):
    manager = Manager()
    stock = manager.graphs
    original = stock.copy()
    plan = manager._capture_descs

    def capture():
        if not incomplete:
            raise RuntimeError("failed capture")

    with pytest.raises(RuntimeError, match="failed capture|incomplete stem capture"):
        cache.capture_alternates(manager, "full", capture)
    assert manager.graphs is stock and stock == original
    assert manager._capture_descs is plan
    assert not cache.bound() and not cache.capturing


def test_automatic_dispatch(cache):
    ids = torch.arange(12, dtype=torch.int32)
    step = SimpleNamespace(q=6, wide=False)
    rt = SimpleNamespace(kv_prepared=True, device=ids.device)
    assert not cache.select(rt, step, ids, None)
    cache.capturing = True
    assert cache.select(rt, step, ids, None)
    for n in (6, 8, 16, 18, 24, 30, 36):
        assert not cache.select(rt, step, torch.arange(n, dtype=ids.dtype), None)
    assert not cache.select(rt, step, ids.long(), None)
    assert not cache.select(rt, step, ids, ids)
    assert not cache.select(rt, step, ids.view(2, 6), None)
    assert not cache.select(rt, step, ids.repeat(2)[::2], None)
    step.wide = True
    assert not cache.select(rt, step, ids, None)
    step.wide = False
    rt.kv_prepared = False
    assert not cache.select(rt, step, ids, None)
    rt.kv_prepared = True
    cache.source = 999
    with pytest.raises(RuntimeError, match="stale cache capture"):
        cache.select(rt, step, ids, None)


def test_gather_uses_history_depth(cache):
    calls = []
    cache.lib = SimpleNamespace(lookup_prefix=lambda *args: calls.append(args) or 0)
    ids = torch.arange(12, dtype=torch.int32)
    blocks = torch.empty((12, 8, stem_cache.H), dtype=torch.bfloat16)
    data = torch.empty(1)
    cache.gather(0, ids, data, data, blocks, None, data)
    assert len(calls) == 1
    assert calls[0][1] == 12
    assert calls[0][-1] == 8


def test_admission_respects_reserved_memory(monkeypatch):
    total = 256 << 30
    rt = SimpleNamespace(device=0)
    cfg = SimpleNamespace(
        cache_config=SimpleNamespace(resolved_gpu_memory_utilization=0.875)
    )
    free = total // 8 + stem_cache.MIN_FREE + stem_cache.SIZE
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free, total))
    assert stem_cache.admission_room(rt, cfg)
    free -= 1
    assert not stem_cache.admission_room(rt, cfg)


@pytest.mark.parametrize("veto", [1, 2, 3, None])
def test_peer_veto_during_reload(cache, monkeypatch, veto):
    from contextlib import nullcontext

    manager = Manager()
    stock = manager.graphs.copy()
    alternate = object()
    target = Descriptor(6, 12, 1)

    def capture():
        manager.graphs[target] = alternate

    cache.capture_alternates(manager, "full", capture)
    rt = SimpleNamespace(device="cpu", group=object())
    votes = []

    def vote(ballot, op, group):
        assert op == torch.distributed.ReduceOp.MIN
        assert group is rt.group
        assert ballot.item() == 1
        assert manager.graphs == stock and not cache.ready
        votes.append(True)
        if len(votes) == veto:
            ballot.fill_(0)

    monkeypatch.setattr(torch.distributed, "all_reduce", vote)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (32 << 30, 32 << 30))
    monkeypatch.setattr(cache, "valid", lambda: True)
    monkeypatch.setattr(stem_cache, "geometry", lambda rt, widths: True)
    monkeypatch.setattr(stem_cache, "build", lambda rt, cache: True)
    if veto == 1:
        with pytest.raises(RuntimeError, match="replaced captured operands"):
            cache.refresh(rt)
    else:
        cache.refresh(rt)
    assert len(votes) == (veto or 3)
    assert cache.ready == (veto is None)
    expected = {**stock, target: alternate} if veto is None else stock
    assert manager.graphs == expected
