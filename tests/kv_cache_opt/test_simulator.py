"""Simulator lifecycle and invariant tests (CPU only)."""

from __future__ import annotations

import pytest

from kv_cache_opt.simulator import SimPool, run_trace
from kv_cache_opt.workloads import WORKLOADS, generate


@pytest.mark.parametrize("name", sorted(WORKLOADS))
@pytest.mark.parametrize("policy", ["native_lru", "lru", "2q", "arc",
                                    "prefix_cost_2q"])
def test_all_workloads_keep_invariants(name, policy):
    specs = generate(name, seed=7, n_requests=120, capacity=24)
    pool = SimPool(capacity=24, policy=policy)
    m = run_trace(pool, specs, max_active=4)
    assert pool.invariant_errors == []
    assert 0.0 <= m["block_hit_rate"] <= 1.0
    assert m["recomputed_tokens"] >= 0
    assert m["evictions"] >= 0


def test_native_lru_and_policy_lru_match_without_pinned_hits():
    """With max_active=1 there are no concurrent hits; behaviour is identical."""
    specs = generate("shared", seed=3, n_requests=60, capacity=16)
    native = SimPool(16, policy="native_lru")
    policy = SimPool(16, policy="lru")
    a = run_trace(native, specs, max_active=1)
    b = run_trace(policy, specs, max_active=1)
    assert a["block_hits"] == b["block_hits"]
    assert a["recomputed_tokens"] == b["recomputed_tokens"]
    assert a["evictions"] == b["evictions"]


def test_concurrent_shared_workload_generates_pinned_hits():
    # 12-block requests need >= 48 blocks for two concurrent requests.
    specs = generate("shared", seed=1, n_requests=80, capacity=64)
    pool = SimPool(64, policy="prefix_cost_2q")
    m = run_trace(pool, specs, max_active=4)
    assert m["pinned_hits"] > 0, "workload should exercise the correctness fix"


def test_simulator_rejects_bad_capacity():
    with pytest.raises(ValueError):
        SimPool(0)
