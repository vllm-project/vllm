# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The vectorized balanced packing equals the per-layer loop
exactly, alone and inside the full default policy (CPU only)."""

import numpy as np
import pytest
import torch

from vllm.distributed.eplb.policy import default as policy_default
from vllm.distributed.eplb.policy.default import DefaultEplbPolicy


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


@pytest.mark.parametrize("kind", ["ties", "zipf", "wide", "float"])
@pytest.mark.parametrize("layers,items,packs", [(92, 896, 16), (23, 896, 4), (7, 64, 8), (5, 48, 3)])
def test_packing_vectorized_equals_loop(kind, layers, items, packs):
    rng = np.random.default_rng(layers * 7 + items + len(kind))
    w = _weights(rng, layers, items, kind)
    (pi_r, rk_r), (pi_v, rk_v) = _both(lambda: DefaultEplbPolicy.balanced_packing(w, packs))
    assert np.array_equal(pi_r, pi_v) and np.array_equal(rk_r, rk_v)


@pytest.mark.parametrize("kind", ["ties", "zipf", "wide"])
@pytest.mark.parametrize(
    "layers,experts,ranks,groups,nodes",
    [(92, 896, 16, 1, 4), (92, 896, 16, 8, 4), (23, 896, 4, 1, 1), (5, 48, 4, 4, 2)],
)
def test_policy_vectorized_equals_loop(kind, layers, experts, ranks, groups, nodes):
    rng = np.random.default_rng(layers + experts + ranks + len(kind))
    w = torch.from_numpy(_weights(rng, layers, experts, kind))
    old = torch.from_numpy(np.stack([rng.permutation(experts) for _ in range(layers)]))
    ref, vec = _both(
        lambda: DefaultEplbPolicy.rebalance_experts(w, experts, groups, nodes, ranks, old, 0)
    )
    assert torch.equal(ref, vec)
