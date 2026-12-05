# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for --scheduling-policy peek-lpm (longest-prefix-match reorder).

The reorder reads cached-prefix depth from kv_cache_manager.get_num_cached_tokens;
the tests stub it with known values so they assert ordering deterministically
without having to populate the KV cache. Tests needing the native radix tree are
skipped without the optional peek-kv package.
"""

import sys
from unittest import mock

import pytest

from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy

from .utils import create_requests, create_scheduler

try:
    import peek_kv._core  # noqa: F401

    HAS_PEEK = True
except ImportError:
    HAS_PEEK = False

requires_peek = pytest.mark.skipif(not HAS_PEEK, reason="peek-kv not installed")


def _peek_scheduler(**kw):
    return create_scheduler(
        scheduling_policy="peek-lpm", enable_prefix_caching=True, **kw
    )


def _order(scheduler):
    return [r.request_id for r in scheduler.waiting]


def _stub_hits(scheduler, hits_by_id):
    """Make get_num_cached_tokens return a fixed per-request hit."""
    scheduler.kv_cache_manager.get_num_cached_tokens = (
        lambda req: hits_by_id.get(req.request_id, 0)
    )


def test_policy_registered_and_queue_is_fcfs_style():
    assert SchedulingPolicy("peek-lpm") is SchedulingPolicy.PEEK_LPM
    scheduler = _peek_scheduler()
    assert scheduler.peek_lpm is True
    assert isinstance(scheduler.waiting, FCFSRequestQueue)


def test_disabled_without_prefix_caching():
    # No prefix cache to consult -> peek-lpm is inert (arrival order).
    scheduler = create_scheduler(
        scheduling_policy="peek-lpm", enable_prefix_caching=False
    )
    assert scheduler.peek_lpm is False


@requires_peek
def test_deepest_cached_prefix_first():
    scheduler = _peek_scheduler()
    reqs = create_requests(num_requests=4, num_tokens=40)
    for r in reqs:
        scheduler.add_request(r)
    ids = [r.request_id for r in reqs]
    # Arrival order ids[0..3]; cached depths make the LPM order 2,0,3,1.
    _stub_hits(scheduler, {ids[0]: 20, ids[1]: 0, ids[2]: 39, ids[3]: 5})
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == [ids[2], ids[0], ids[3], ids[1]]


@requires_peek
def test_ties_keep_arrival_order():
    scheduler = _peek_scheduler()
    reqs = create_requests(num_requests=3, num_tokens=40)
    for r in reqs:
        scheduler.add_request(r)
    ids = [r.request_id for r in reqs]
    _stub_hits(scheduler, {i: 10 for i in ids})  # all equal
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == ids  # stable: unchanged


@requires_peek
def test_in_batch_dedup_defers_cold_siblings():
    # Three requests share a 40-token cold prefix; one distinct cold request.
    # The shared group keeps its pioneer; the two siblings defer to the tail.
    scheduler = _peek_scheduler()
    # Three identical cold prompts (share their whole 48-token head) + one with
    # a genuinely different prompt.
    shared = create_requests(
        num_requests=3, num_tokens=48, same_prompt=True, req_ids=["s0", "s1", "s2"]
    )
    (distinct,) = create_requests(num_requests=1, num_tokens=48, req_ids=["d0"])
    distinct.prompt_token_ids = [7] * 48  # not the [0]*48 the group shares
    for r in [shared[0], shared[1], shared[2], distinct]:
        scheduler.add_request(r)
    _stub_hits(scheduler, {i: 0 for i in ["s0", "s1", "s2", "d0"]})  # all cold
    scheduler._reorder_waiting_peek_lpm()
    # Pioneer s0 and the distinct d0 keep arrival order up front; the two
    # siblings s1, s2 defer to the tail.
    assert _order(scheduler) == ["s0", "d0", "s1", "s2"]


@requires_peek
def test_matches_cached_prefix_sort_reference():
    # peek-lpm (no dedup case) == sorted by (-hit, arrival), vLLM's own
    # cache-aware ordering.
    scheduler = _peek_scheduler()
    reqs = create_requests(num_requests=6, num_tokens=20)
    for r in reqs:
        scheduler.add_request(r)
    ids = [r.request_id for r in reqs]
    hits = {ids[0]: 3, ids[1]: 19, ids[2]: 0, ids[3]: 19, ids[4]: 7, ids[5]: 0}
    _stub_hits(scheduler, hits)
    scheduler._reorder_waiting_peek_lpm()
    ref = sorted(range(len(ids)), key=lambda i: (-hits[ids[i]], i))
    assert _order(scheduler) == [ids[i] for i in ref]


@requires_peek
def test_multi_tier_adds_connector_hit_to_rank():
    # A KV connector (CPU offload / remote tier) contributes cache hits beyond
    # the GPU prefix; peek-lpm must rank by the combined GPU+external depth.
    scheduler = _peek_scheduler()
    reqs = create_requests(num_requests=3, num_tokens=40)
    for r in reqs:
        scheduler.add_request(r)
    ids = [r.request_id for r in reqs]
    # GPU hits say r0 is deepest; the connector says r2 is actually deepest
    # once its offloaded tier is counted.
    gpu = {ids[0]: 16, ids[1]: 0, ids[2]: 8}
    _stub_hits(scheduler, gpu)
    ext = {ids[0]: 0, ids[1]: 4, ids[2]: 32}  # external beyond GPU

    class _Connector:
        def get_num_new_matched_tokens(self, request, num_computed_tokens):
            return ext[request.request_id], False

    scheduler.connector = _Connector()
    scheduler._reorder_waiting_peek_lpm()
    # Totals: r0=16, r1=4, r2=40 -> order r2, r0, r1.
    assert _order(scheduler) == [ids[2], ids[0], ids[1]]


@requires_peek
def test_connector_none_hit_is_treated_as_zero():
    scheduler = _peek_scheduler()
    reqs = create_requests(num_requests=2, num_tokens=40)
    for r in reqs:
        scheduler.add_request(r)
    ids = [r.request_id for r in reqs]
    _stub_hits(scheduler, {ids[0]: 5, ids[1]: 9})

    class _Connector:
        def get_num_new_matched_tokens(self, request, num_computed_tokens):
            return None, False  # connector not ready yet

    scheduler.connector = _Connector()
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == [ids[1], ids[0]]  # ranks by GPU hit alone


def test_missing_peek_kv_falls_back_to_arrival_order():
    # peek-kv is resolved at construction; without it, peek_lpm degrades to
    # fcfs (no reorder) rather than failing.
    with mock.patch.dict(sys.modules, {"peek_kv._core": None}):
        scheduler = _peek_scheduler()
    assert scheduler.peek_lpm is False
    reqs = create_requests(num_requests=3, num_tokens=40)
    for r in reqs:
        scheduler.add_request(r)
    ids = [r.request_id for r in reqs]
    _stub_hits(scheduler, {ids[0]: 0, ids[1]: 30, ids[2]: 10})
    scheduler._reorder_waiting_peek_lpm()  # safe no-op when peek-kv is absent
    assert _order(scheduler) == ids  # unchanged
