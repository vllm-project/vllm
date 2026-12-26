# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for native B2 packed KDA and its extra target graph."""

from collections import namedtuple
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm import moon_pack
from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import moon_kda, stem_cache
from vllm.v1.worker.gpu import cudagraph_utils as cg

Descriptor = namedtuple(
    "Descriptor",
    "uniform_token_count num_tokens num_reqs num_ubatches num_active_loras cg_mode",
)


@pytest.mark.parametrize("groups", [331, 392])
def test_exact_carrier(groups):
    # Non-contiguous raw groups, both signs and all 12 payload bits.
    words = torch.empty((6288, 7168), device="cpu", dtype=torch.int16)
    words.random_(4096, generator=torch.Generator().manual_seed(74))
    words.bitwise_or_(0x3000)
    words[::3].bitwise_or_(-32768)
    words[: (392 - groups) * 32 : 32, 0] = -32768  # BF16 negative zero
    words[-4:].zero_()
    w = words.view(torch.bfloat16)
    wire, count = moon_pack.pack(w)
    assert count == groups
    assert torch.equal(moon_pack.restore(wire, count).view(torch.int16), words)
    wire.flatten()[(6288 - 3 * count) * 7168] = 200
    with pytest.raises(ValueError, match="bad index"):
        moon_pack.restore(wire, count)
    for bad in (float("nan"), -0.0):
        w[-1, 0] = bad
        with pytest.raises(ValueError):
            moon_pack.pack(w)


@pytest.mark.parametrize("extra", [0, moon_kda.STORAGE + (256 << 20)])
def test_room(monkeypatch, extra):
    rt = SimpleNamespace(device=0)
    cfg = SimpleNamespace(
        cache_config=SimpleNamespace(resolved_gpu_memory_utilization=0.875)
    )
    total = 256 << 30
    free = (32 << 30) + (9 << 30) + extra
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free, total))
    moon_kda.room(rt, cfg, extra)
    free -= 1
    with pytest.raises(ValueError, match="headroom"):
        moon_kda.room(rt, cfg, extra)


@pytest.mark.parametrize("veto", [1, 2])
def test_peer_veto(monkeypatch, veto):
    calls = []

    def reduce(ballot, op, group):
        calls.append((op, group))
        if len(calls) == veto:
            ballot.zero_()

    monkeypatch.setattr(moon_kda, "eligible", lambda rt, cfg: True)
    monkeypatch.setattr(moon_kda, "room", lambda *args: None)
    monkeypatch.setattr(moon_kda, "stage", lambda rt, typ: object())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: None)
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    rt = SimpleNamespace(device="cpu", group="tp")
    assert moon_kda.prepare(rt, None, None) is None
    assert calls == [(torch.distributed.ReduceOp.MIN, "tp")] * veto


class Manager:
    pass


@pytest.mark.parametrize("reject", ["none", "shape", "lora", "capture"])
def test_graph_selection(monkeypatch, reject):
    full = cg.CUDAGraphMode.FULL
    d = Descriptor(6, 12, 1 if reject == "shape" else 2, 1, int(reject == "lora"), full)
    native, stem, packed = object(), object(), object()
    m = Manager()
    m._capture_descs = {full: [d]}
    m.graphs = {d: native}
    cache = object.__new__(stem_cache.Cache)
    cache.table = torch.zeros(1, device="cpu")
    cache.capturing, cache.owner, cache.ready = False, None, True
    cache.widths = (12,)
    active = False

    @contextmanager
    def bind():
        nonlocal active
        active = True
        try:
            yield
        finally:
            active = False

    def capture():
        if active and reject == "capture":
            raise RuntimeError("injected failure")
        assert cache.capturing
        m.graphs[d] = packed if active else stem

    cache.moon = SimpleNamespace(bound=bind)
    m._capture_mem_samples = []
    cache.capture_alternates(m, full, capture)
    assert m._extra_stem_graph_count == 1 + int(reject in ("none", "capture"))
    assert m.graphs[d] is native
    m._capture_mem_samples = None
    if reject == "capture":
        with pytest.raises(RuntimeError, match="injected failure"):
            cache.capture_alternates(m, full, capture)
        assert not active and not cache.capturing and m.graphs[d] is native
        return
    cache.capture_alternates(m, full, capture)
    assert m.graphs[d] is stem
    replayed = []
    monkeypatch.setattr(cg.k31_ab, "ENABLED", False)
    monkeypatch.setattr(cg, "drs_replay_or_splice", replayed.append)
    monkeypatch.setattr(cg, "drs_splicing", lambda: splice)
    monkeypatch.setattr(
        cg, "get_offloader", lambda: SimpleNamespace(sync_prev_onload=lambda: None)
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: None)
    batch = dict(num_reqs=2, num_tokens=12, num_draft_tokens=10, has_prefill=False)

    def run(**changes):
        b = SimpleNamespace(**{**batch, **changes})
        cg.CudaGraphManager.run_fullgraph(m, d, input_batch=b)
        return replayed.pop()

    splice = True
    assert run() is stem
    splice = False
    assert run() is (packed if reject == "none" else stem)
    assert run(num_reqs=1) is stem
    assert run(num_tokens=11) is stem
    assert run(has_prefill=True) is stem
    assert run(num_draft_tokens=9) is stem
    cache.invalidate()
    assert run() is native and cache.moon is None
    assert getattr(m, "_moon_graph", None) is None
