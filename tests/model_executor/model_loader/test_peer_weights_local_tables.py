# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram tables the peer_weights loader allocates the way the model does."""

import pytest
import torch
from torch import nn

import vllm.models.deepseek_v41.common.engram as engram
from vllm.model_executor.model_loader.peer_weights_loader import (
    PeerWeightsModelLoader,
    _index_shared,
)


class _Table(nn.Module):
    def __init__(self, **attrs):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(0), requires_grad=False)
        self.calls = 0
        for key, value in attrs.items():
            setattr(self, key, value)


class _PeerTable(_Table):
    def __init__(self, nbytes: int):
        super().__init__(peer_rows=4, cpu_offload=False)
        self.nbytes = nbytes

    def allocate_peer_buffer(self) -> torch.Tensor:
        self.calls += 1
        return torch.zeros(self.nbytes, dtype=torch.uint8)


def _model(**tables: nn.Module) -> nn.Module:
    model = nn.Module()
    for name, table in tables.items():
        model.add_module(name, table)
    return model


def _manifest(sizes: dict[str, int]) -> dict:
    return {
        "storages": [{"device": "cuda", "nbytes": n} for n in sizes.values()],
        "tensors": {f"{name}.weight": {"storage": i} for i, name in enumerate(sizes)},
    }


def test_peer_tables_are_allocated_by_the_module():
    peer = _PeerTable(nbytes=96)
    model = _model(peer=peer, gpu=_Table(cpu_offload=False, peer_rows=0))
    manifest = _manifest({"peer": 96, "gpu": 64})
    tables = PeerWeightsModelLoader._local_tables(model, manifest)
    assert list(tables) == ["peer.weight"]
    buffer, module, kind = tables["peer.weight"]
    assert (module, kind, buffer.numel(), peer.calls) == (peer, "symmetric", 96, 1)
    assert list(_index_shared(tables, manifest)) == [0]


def test_thp_tables_use_huge_pages_or_fall_back(monkeypatch):
    thp = _Table(cpu_offload=True, use_thp=True, dp_shared_memory=False)
    shared = _Table(cpu_offload=True, use_thp=False, dp_shared_memory=True)
    model = _model(thp=thp, shared=shared)
    manifest = _manifest({"thp": 128, "shared": 128})
    monkeypatch.setattr(
        engram,
        "_allocate_huge_page_storage",
        lambda n: torch.zeros(n, dtype=torch.uint8),
    )
    tables = PeerWeightsModelLoader._local_tables(model, manifest)
    assert list(tables) == ["thp.weight"]
    assert tables["thp.weight"][2] == "thp"
    assert isinstance(thp._packed, torch.Tensor)
    assert thp._packed.numel() == 128

    monkeypatch.setattr(engram, "_allocate_huge_page_storage", lambda n: None)
    assert PeerWeightsModelLoader._local_tables(model, manifest) == {}


def test_a_table_smaller_than_the_source_is_refused():
    model = _model(peer=_PeerTable(nbytes=64))
    with pytest.raises(RuntimeError, match="does not match the peer"):
        PeerWeightsModelLoader._local_tables(model, _manifest({"peer": 96}))
