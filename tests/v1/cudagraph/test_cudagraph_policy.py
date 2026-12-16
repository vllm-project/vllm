# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime CUDA graph policies: when they capture, and what they evict."""

import random
from unittest.mock import Mock

import pytest

from vllm.v1.worker.gpu import cudagraph_policy
from vllm.v1.worker.gpu.cudagraph_policy import (
    CapPolicy,
    Capture,
    Evict,
    FrequencyPolicy,
    make_runtime_graph_policy,
)


def _miss(policy, desc, times):
    for _ in range(times):
        policy.observe(desc, hit=False)


def test_cap_captures_after_min_misses_and_stops_at_cap():
    policy: CapPolicy[str] = CapPolicy(max_graphs=1, min_misses=2)
    _miss(policy, "a", 1)
    assert policy.actions(frozenset()) == []
    _miss(policy, "a", 1)
    assert policy.actions(frozenset()) == [Capture("a")]
    _miss(policy, "b", 5)
    assert policy.actions(frozenset({"a"})) == []


def test_full_cap_policy_does_not_scan(monkeypatch):
    policy: CapPolicy[str] = CapPolicy(max_graphs=1, min_misses=1)
    _miss(policy, "b", 5)
    monkeypatch.setattr(cudagraph_policy, "_top", Mock(side_effect=AssertionError))
    assert policy.actions(frozenset({"a"})) == []


def test_full_frequency_policy_looks_once_per_interval():
    """A look that finds nothing uses up the interval too."""
    policy: FrequencyPolicy[str] = FrequencyPolicy(
        max_graphs=1, min_misses=2, evict_interval=100
    )
    _miss(policy, "a", 10)
    assert policy.actions(frozenset({"a"})) == []
    _miss(policy, "b", 30)
    assert policy.actions(frozenset({"a"})) == []
    _miss(policy, "b", 70)
    assert policy.actions(frozenset({"a"})) == [Evict("a"), Capture("b")]


def test_frequency_keeps_recurring_graphs_over_transient_ones():
    policy: FrequencyPolicy[str] = FrequencyPolicy(
        max_graphs=1,
        min_misses=2,
        decay_steps=8,
        admission_threshold=1.5,
        evict_interval=0,
    )
    _miss(policy, "steady", 2)
    assert policy.actions(frozenset()) == [Capture("steady")]
    for _ in range(3):
        policy.observe("steady", hit=True)
    _miss(policy, "transient", 3)
    assert policy.actions(frozenset({"steady"})) == []
    _miss(policy, "transient", 5)
    assert policy.actions(frozenset({"steady"})) == [
        Evict("steady"),
        Capture("transient"),
    ]


def _replay(policy, sizes):
    live: set[int] = set()
    evictions = 0
    for size in sizes:
        policy.observe(size, hit=size in live)
        for action in policy.actions(frozenset(live)):
            if isinstance(action, Evict):
                live.discard(action.desc)
                evictions += 1
            else:
                live.add(action.desc)
    return live, evictions


def test_frequency_bounds_churn_when_more_shapes_recur_than_fit():
    """Decode sizes that random-walk over more values than there are slots must
    not cause a capture/evict cycle every few steps."""
    rng = random.Random(0)
    size, sizes = 150, []
    for _ in range(8000):
        size = min(156, max(110, size + rng.choice([-2, -1, 0, 0, 1, 2])))
        sizes.append(size)
    interval = 512
    live, evictions = _replay(
        FrequencyPolicy(max_graphs=8, evict_interval=interval), sizes
    )
    assert len(live) == 8
    assert evictions <= 1 + len(sizes) // interval
    _, unguarded = _replay(FrequencyPolicy(max_graphs=8, evict_interval=0), sizes)
    assert unguarded > 2 * evictions


def test_ready_descriptor_choice_is_order_independent():
    """Ranks observing the same counts must agree on what to capture."""
    first: CapPolicy[str] = CapPolicy(4, min_misses=1)
    second: CapPolicy[str] = CapPolicy(4, min_misses=1)
    for policy, order in ((first, ("x", "y")), (second, ("y", "x"))):
        for desc in order:
            _miss(policy, desc, 2)
    assert first.actions(frozenset()) == second.actions(frozenset())


def test_policy_resolves_by_name_or_qualname():
    assert isinstance(make_runtime_graph_policy("cap", 4, {}), CapPolicy)
    qualname = "vllm.v1.worker.gpu.cudagraph_policy.FrequencyPolicy"
    policy = make_runtime_graph_policy(qualname, 4, {"min_misses": 2})
    assert isinstance(policy, FrequencyPolicy) and policy.min_misses == 2
    with pytest.raises(ValueError):
        make_runtime_graph_policy("vllm.v1.worker.gpu.cudagraph_policy.Capture", 4, {})
