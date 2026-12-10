# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sync EPLB rearrangement fast path (CPU only):
- the layer-vectorized balanced packing equals the per-layer loop exactly, alone
  and inside the hierarchical policy;
- `EPLBConfig.sync_path` defaults to "gpu_ordered" and only takes the GPU-ordered
  transfer on a sync EPLB with the symm_mem communicator;
- the one-slot-per-expert check that selects the all-layer planner."""

import numpy as np
import pytest

from vllm.config.parallel import EPLBConfig
from vllm.distributed.eplb import eplb_state
from vllm.distributed.eplb.policy import default as policy_default
from vllm.distributed.eplb.policy.default import DefaultEplbPolicy
from vllm.distributed.eplb.rebalance_execute import _one_slot_per_expert

pytestmark = pytest.mark.cpu_test


def _weights(rng, layers, experts, kind):
    if kind == "ties":  # integer counts: many zeros and equal values
        return rng.integers(0, 4, size=(layers, experts)).astype(np.int64)
    if kind == "zipf":
        return (rng.zipf(1.3, size=(layers, experts)) % 5000).astype(np.int64)
    if kind == "float":
        return rng.random((layers, experts)).astype(np.float32)
    return rng.integers(0, 10**6, size=(layers, experts)).astype(np.int64)


def _both(fn):
    out = []
    for ref in (True, False):
        prev = policy_default.REFERENCE_PACKING
        policy_default.REFERENCE_PACKING = ref
        try:
            out.append(fn())
        finally:
            policy_default.REFERENCE_PACKING = prev
    return out


def test_vectorized_packing_is_the_default():
    assert policy_default.REFERENCE_PACKING is False


@pytest.mark.parametrize("kind", ["ties", "zipf", "wide", "float"])
@pytest.mark.parametrize(
    "layers,items,packs", [(92, 896, 16), (23, 896, 4), (7, 64, 8), (5, 48, 3)]
)
def test_packing_vectorized_equals_loop(kind, layers, items, packs):
    rng = np.random.default_rng(layers * 7 + items + len(kind))
    w = _weights(rng, layers, items, kind)
    (pi_r, rk_r), (pi_v, rk_v) = _both(
        lambda: DefaultEplbPolicy.balanced_packing(w, packs)
    )
    assert np.array_equal(pi_r, pi_v) and np.array_equal(rk_r, rk_v)


@pytest.mark.parametrize("kind", ["ties", "zipf", "wide", "float"])
@pytest.mark.parametrize(
    "layers,experts,phys,ranks,groups,nodes",
    [
        (92, 896, 896, 16, 1, 1),
        (92, 896, 896, 16, 8, 4),
        (92, 896, 912, 16, 1, 1),
        (23, 896, 896, 4, 1, 1),
        (5, 48, 64, 4, 4, 2),
    ],
)
def test_hierarchical_policy_vectorized_equals_loop(
    kind, layers, experts, phys, ranks, groups, nodes
):
    rng = np.random.default_rng(layers + experts + ranks + len(kind))
    w = _weights(rng, layers, experts, kind).astype(np.float32)
    ref, vec = _both(
        lambda: DefaultEplbPolicy.rebalance_experts_hierarchical(
            w, phys, groups, nodes, ranks
        )
    )
    assert np.array_equal(ref, vec)


def test_sync_path_field():
    assert EPLBConfig().sync_path == "gpu_ordered"
    assert EPLBConfig(sync_path="per_layer").sync_path == "per_layer"
    with pytest.raises(Exception):
        EPLBConfig(sync_path="nope")


class _FakeSymm:
    pass


@pytest.mark.parametrize(
    "path,use_async,symm,want",
    [
        ("gpu_ordered", False, True, True),
        ("gpu_ordered", True, True, False),
        ("gpu_ordered", False, False, False),
        ("per_layer", False, True, False),
    ],
)
def test_gpu_ordered_wanted(monkeypatch, path, use_async, symm, want):
    from vllm.distributed.eplb import eplb_communicator

    monkeypatch.setattr(eplb_communicator, "SymmMemEplbCommunicator", _FakeSymm)
    cfg = EPLBConfig(sync_path=path, use_async=use_async)
    comm = _FakeSymm() if symm else object()
    assert eplb_state._gpu_ordered_wanted(cfg, comm) is want


def test_one_slot_per_expert():
    perm = np.stack([np.random.default_rng(i).permutation(8) for i in range(3)])
    assert _one_slot_per_expert(perm, perm[::-1].copy())
    redundant = perm.copy()
    redundant[1, 0] = redundant[1, 1]  # an expert in two slots
    assert not _one_slot_per_expert(perm, redundant)
    assert not _one_slot_per_expert(redundant, perm)
