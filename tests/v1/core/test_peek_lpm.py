# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for --scheduling-policy peek-lpm (longest-prefix-match reorder).

The reorder reads cached-prefix depth from kv_cache_manager.get_num_cached_tokens;
the tests stub it with known values so they assert ordering deterministically
without having to populate the KV cache.
"""

from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy

from .utils import create_requests, create_scheduler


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


def test_ties_keep_arrival_order():
    scheduler = _peek_scheduler()
    reqs = create_requests(num_requests=3, num_tokens=40)
    for r in reqs:
        scheduler.add_request(r)
    ids = [r.request_id for r in reqs]
    _stub_hits(scheduler, {i: 10 for i in ids})  # all equal
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == ids  # stable: unchanged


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


def test_connector_error_falls_back_to_gpu_hit():
    # A connector that raises must not crash the reorder; the request ranks by
    # its GPU hit alone (the external tier simply does not contribute).
    scheduler = _peek_scheduler()
    reqs = create_requests(num_requests=2, num_tokens=40)
    for r in reqs:
        scheduler.add_request(r)
    ids = [r.request_id for r in reqs]
    _stub_hits(scheduler, {ids[0]: 5, ids[1]: 9})

    class _Connector:
        def get_num_new_matched_tokens(self, request, num_computed_tokens):
            raise RuntimeError("connector unavailable")

    scheduler.connector = _Connector()
    scheduler._reorder_waiting_peek_lpm()  # must not raise
    assert _order(scheduler) == [ids[1], ids[0]]  # GPU hit alone


def test_live_connector_contributes_to_depth():
    # Live wiring: a real KV connector built through vLLM's own factory (not a
    # hand-rolled stub) is attached as scheduler.connector, and peek-lpm's depth
    # helper adds its external hit to the GPU prefix.
    from tests.v1.kv_connector.unit.utils import MockKVConfig

    scheduler = create_scheduler(
        scheduling_policy="peek-lpm",
        enable_prefix_caching=True,
        use_kv_connector=MockKVConfig(matched_tokens=32),
    )
    assert scheduler.connector is not None
    assert type(scheduler.connector).__name__ == "MockKVConnector"
    (req,) = create_requests(num_requests=1, num_tokens=40)
    _stub_hits(scheduler, {req.request_id: 8})  # GPU prefix = 8
    # Depth = GPU(8) + external(32), via the live connector call.
    assert scheduler._peek_cached_tokens(req) == 40


def test_live_connector_not_ready_contributes_zero():
    # A live connector that needs more time (returns None) contributes 0, so the
    # depth falls back to the GPU prefix; once it is ready, the tier is counted.
    from tests.v1.kv_connector.unit.utils import MockKVConfig

    scheduler = create_scheduler(
        scheduling_policy="peek-lpm",
        enable_prefix_caching=True,
        use_kv_connector=MockKVConfig(
            matched_tokens=32, num_defers_before_matching=1
        ),
    )
    (req,) = create_requests(num_requests=1, num_tokens=40)
    _stub_hits(scheduler, {req.request_id: 8})
    assert scheduler._peek_cached_tokens(req) == 8  # first query defers (None)
    assert scheduler._peek_cached_tokens(req) == 40  # now the tier is counted
