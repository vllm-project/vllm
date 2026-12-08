# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""peer_weights `overlap`: which storages follow during warmup, and the wait."""

import threading
from types import SimpleNamespace

import pytest
import torch

import vllm.config
from vllm.model_executor.model_loader.peer_weights_loader import (
    _OVERLAP_MIN_BYTES,
    PeerWeightsModelLoader,
)
from vllm.preload.peer_weights.session import EPLB_PREFIX
from vllm.preload.weight_seed.core import MOONCAKE_BACKEND, VMM_FABRIC_BACKEND
from vllm.preload.weight_seed.mooncake import MooncakeMover, PendingMooncakeCopy

BIG, SMALL = _OVERLAP_MIN_BYTES, _OVERLAP_MIN_BYTES - 1
MANIFEST = {
    "storages": [
        {"device": "cuda", "nbytes": BIG},  # 0: experts
        {"device": "cuda", "nbytes": BIG},  # 1: their block scales
        {"device": "cuda", "nbytes": SMALL},  # 2: a small weight
        {"device": "cuda", "nbytes": BIG},  # 3: the EPLB map
        {"device": "cpu", "nbytes": BIG},  # 4: shared table
        {"device": "cuda", "nbytes": BIG},  # 5: activation scales
        {"device": "cpu", "nbytes": BIG},  # 6: private table
    ],
    "tensors": {
        "layers.0.mlp.experts.w13_weight": {"storage": 0},
        "layers.0.mlp.experts.w13_weight_scale": {"storage": 1},
        "layers.0.input_layernorm.weight": {"storage": 2},
        f"{EPLB_PREFIX}physical_to_logical_map": {"storage": 3},
        "layers.0.engram.embed_tokens.weight": {"storage": 4},
        "layers.0.engram.embed_tokens.weight_scale_inv": {"storage": 4},
        "layers.0.mlp.experts.w2_input_scale": {"storage": 5},
        "layers.2.engram.embed_tokens.weight": {"storage": 6},
        "layers.2.engram.embed_tokens.weight_scale_inv": {"storage": 6},
    },
}


@pytest.fixture
def engram(monkeypatch: pytest.MonkeyPatch):
    config = SimpleNamespace(engram_config=SimpleNamespace(use_thp=False))
    monkeypatch.setattr(vllm.config, "get_current_vllm_config", lambda: config)
    return config.engram_config


def defer(backend: str, on_host: list[int]):
    return PeerWeightsModelLoader._defer(
        None, MANIFEST, backend, [0, 1, 2, 3, 5], on_host
    )


def test_only_large_weights_and_their_scales_follow(engram):
    assert defer(MOONCAKE_BACKEND, on_host=[4]) == [4, 0, 1]
    assert defer(MOONCAKE_BACKEND, on_host=[]) == [0, 1]
    assert defer(VMM_FABRIC_BACKEND, on_host=[4]) == [4]


def test_huge_page_tables_arrive_first(engram):
    assert defer(MOONCAKE_BACKEND, on_host=[6]) == [6, 0, 1]
    engram.use_thp = True
    assert defer(MOONCAKE_BACKEND, on_host=[4]) == [0, 1]
    assert defer(MOONCAKE_BACKEND, on_host=[6]) == [0, 1]


def _agree(error: Exception | None) -> None:
    if error is not None:
        raise RuntimeError(f"peer copy failed on rank(s) 0: {error!r}")


@pytest.fixture
def rdma():
    calls: list[list[int]] = []
    mover = MooncakeMover()
    mover.register_buffers = lambda *a, **k: ([7], [(0, 0, 4)])  # type: ignore[method-assign]
    mover.unregister_buffers = lambda bases: calls.append(list(bases))  # type: ignore[method-assign]
    return mover, calls


def pending(mover: MooncakeMover, acks: list[str] | None = None) -> PendingMooncakeCopy:
    def on_complete() -> None:
        if acks is not None:
            acks.append("acked")

    return PendingMooncakeCopy(
        mover,
        {"session": "s", "regions": [[0, 4]]},
        [torch.zeros(4, dtype=torch.uint8)],
        [0],
        rdma_gbps=20.0,
        on_transfer_complete=on_complete,
        agree=_agree,
    )


def test_wait_returns_once_the_copy_landed(rdma):
    mover, calls = rdma
    mover.transfer = lambda *a, **k: None  # type: ignore[method-assign]
    acks: list[str] = []
    pending(mover, acks).wait()
    assert acks == ["acked"] and calls == [[7]]


def test_the_source_is_freed_when_the_bytes_land(rdma):
    mover, _ = rdma
    mover.transfer = lambda *a, **k: None  # type: ignore[method-assign]
    acks: list[str] = []
    copy = pending(mover, acks)
    copy.thread.join()
    assert acks == ["acked"]
    copy.wait()
    assert acks == ["acked"]


def test_a_failed_copy_stops_the_engine(rdma):
    mover, calls = rdma

    def fail(*args, **kwargs):
        raise RuntimeError("source died")

    mover.transfer = fail  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="source died"):
        pending(mover).wait()
    assert calls == [[7]]


def test_registration_runs_on_the_copy_thread(rdma):
    mover, calls = rdma
    gate, seen = threading.Event(), []

    def register(*args, **kwargs):
        seen.append(threading.current_thread().name)
        gate.wait(5)
        return [7], [(0, 0, 4)]

    mover.register_buffers = register  # type: ignore[method-assign]
    mover.transfer = lambda *a, **k: None  # type: ignore[method-assign]
    copy = pending(mover)
    assert not copy._registered.wait(0.2)
    gate.set()
    copy.wait_registered()
    copy.wait()
    assert seen == ["peer-weights-copy"] and calls == [[7]]


def test_a_failed_registration_stops_the_engine(rdma):
    mover, calls = rdma

    def fail(*args, **kwargs):
        raise RuntimeError("register failed")

    mover.register_buffers = fail  # type: ignore[method-assign]
    copy = pending(mover)
    copy.wait_registered()
    with pytest.raises(RuntimeError, match="register failed"):
        copy.wait()
    assert calls == []
