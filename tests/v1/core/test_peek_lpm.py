# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for --scheduling-policy peek-lpm (longest-prefix-match reorder).

The reorder reads cached-prefix depth from kv_cache_manager.get_num_cached_tokens;
the tests stub it with known values so they assert ordering deterministically
without having to populate the KV cache.
"""

import time

from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.request import RequestStatus

from .utils import create_requests, create_scheduler


def _peek_scheduler(**kw):
    # Reorder at any KV usage: these tests start from an empty cache.
    kw.setdefault("cache_aware_admission_threshold", 0.0)
    return create_scheduler(
        scheduling_policy="peek-lpm", enable_prefix_caching=True, **kw
    )


def _order(scheduler):
    return [r.request_id for r in scheduler.waiting]


def _record_probes(scheduler):
    """Record every get_num_cached_tokens call (each returns 0)."""
    probed = []

    def probe(request):
        probed.append(request)
        return 0

    scheduler.kv_cache_manager.get_num_cached_tokens = probe
    return probed


def _stub_hits(scheduler, hits_by_id):
    """Make get_num_cached_tokens return a fixed per-request hit."""
    scheduler.kv_cache_manager.get_num_cached_tokens = lambda req: hits_by_id.get(
        req.request_id, 0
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


def test_matches_windowed_cache_aware_reorder():
    # On a fresh queue, peek-lpm orders like vLLM's windowed cache-aware
    # reorder with the window spanning the whole queue.
    hits_by_index = [3, 19, 0, 19, 7, 0]
    orders = []
    for policy, extra in [
        ("peek-lpm", {}),
        ("fcfs", {"cache_aware_admission_window": len(hits_by_index)}),
    ]:
        scheduler = create_scheduler(
            scheduling_policy=policy,
            enable_prefix_caching=True,
            cache_aware_admission_threshold=0.0,
            **extra,
        )
        reqs = create_requests(num_requests=len(hits_by_index), num_tokens=20)
        for r in reqs:
            scheduler.add_request(r)
        _stub_hits(scheduler, {r.request_id: h for r, h in zip(reqs, hits_by_index)})
        if policy == "peek-lpm":
            scheduler._reorder_waiting_peek_lpm()
        else:
            scheduler._reorder_waiting_by_cached_prefix()
        orders.append(_order(scheduler))
    assert orders[0] == orders[1]
    assert orders[0] == ["1", "3", "4", "0", "2", "5"]


def test_reorder_does_not_query_kv_connector():
    # Connector lookups are not side-effect-free (pins, RPCs, per-request
    # state), so ranking must not call them; admission does that once.
    from tests.v1.kv_connector.unit.utils import MockKVConfig

    scheduler = _peek_scheduler(use_kv_connector=MockKVConfig(matched_tokens=32))
    calls = []
    scheduler.connector.get_num_new_matched_tokens = lambda *a: calls.append(a)
    for r in create_requests(num_requests=3, num_tokens=40):
        scheduler.add_request(r)
    ids = [r.request_id for r in scheduler.waiting]
    _stub_hits(scheduler, {ids[2]: 16})
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler)[0] == ids[2]  # the reorder did run
    assert calls == []


def test_skipped_below_usage_threshold():
    # Below the cache-aware usage threshold the reorder (and its per-request
    # cache probe) is skipped and arrival order stands.
    scheduler = _peek_scheduler(cache_aware_admission_threshold=0.5)
    reqs = create_requests(num_requests=3, num_tokens=40)
    for r in reqs:
        scheduler.add_request(r)
    ids = [r.request_id for r in reqs]
    probed = _record_probes(scheduler)
    scheduler._reorder_waiting_peek_lpm()
    assert probed == []
    assert _order(scheduler) == ids


def test_overdue_requests_go_first_oldest_first():
    # A request past peek_lpm_max_wait_s is not passed over by warmer ones.
    scheduler = _peek_scheduler()
    scheduler.peek_lpm_max_wait_s = 5.0
    reqs = create_requests(num_requests=4, num_tokens=40)
    now = time.time()
    for r, age in zip(reqs, [1.0, 9.0, 0.5, 6.0]):
        r.arrival_time = now - age
        scheduler.add_request(r)
    ids = [r.request_id for r in reqs]
    _stub_hits(scheduler, {ids[0]: 16, ids[2]: 32})
    scheduler._reorder_waiting_peek_lpm()
    # Overdue: ids[1] (9 s) then ids[3] (6 s); then by hit: ids[2], ids[0].
    assert _order(scheduler) == [ids[1], ids[3], ids[2], ids[0]]


def test_max_wait_zero_disables_bound():
    scheduler = _peek_scheduler()
    scheduler.peek_lpm_max_wait_s = 0.0
    reqs = create_requests(num_requests=2, num_tokens=40)
    reqs[0].arrival_time = time.time() - 3600
    for r in reqs:
        scheduler.add_request(r)
    ids = [r.request_id for r in reqs]
    _stub_hits(scheduler, {ids[1]: 16})
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == [ids[1], ids[0]]


def test_ties_follow_arrival_not_a_previous_reorder():
    # A request moved ahead by an earlier hit does not keep its place once the
    # hit is gone: equal hits fall back to arrival order.
    scheduler = _peek_scheduler()
    old, new = create_requests(num_requests=2, num_tokens=40)
    old.arrival_time, new.arrival_time = 1.0, 2.0
    scheduler.peek_lpm_max_wait_s = 0.0
    for r in (old, new):
        scheduler.add_request(r)
    _stub_hits(scheduler, {new.request_id: 16})
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == [new.request_id, old.request_id]
    _stub_hits(scheduler, {})  # the hit was evicted
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == [old.request_id, new.request_id]


def test_blocked_and_partial_requests_keep_their_slots():
    scheduler = _peek_scheduler()
    reqs = create_requests(num_requests=5, num_tokens=40)
    for r in reqs:
        scheduler.add_request(r)
    ids = [r.request_id for r in reqs]
    reqs[1].status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    reqs[3].num_computed_tokens = 16
    _stub_hits(scheduler, {ids[4]: 32, ids[2]: 16})
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == [ids[4], ids[1], ids[2], ids[3], ids[0]]


def test_schedule_admits_deepest_prefix_first():
    # Through schedule(): with room for one request, the deepest hit is
    # admitted even though it arrived last.
    scheduler = _peek_scheduler(max_num_seqs=1)
    reqs = create_requests(num_requests=3, num_tokens=40)
    for r in reqs:
        scheduler.add_request(r)
    _stub_hits(scheduler, {reqs[2].request_id: 16})
    output = scheduler.schedule()
    assert [r.req_id for r in output.scheduled_new_reqs] == [reqs[2].request_id]


def test_schedule_skips_reorder_when_nothing_can_be_admitted():
    scheduler = _peek_scheduler(max_num_seqs=1)
    first, *rest = create_requests(num_requests=3, num_tokens=40)
    scheduler.add_request(first)
    scheduler.schedule()  # first now runs and fills the only slot
    for r in rest:
        scheduler.add_request(r)
    probed = _record_probes(scheduler)
    scheduler.schedule()
    assert probed == []


def test_schedule_skips_reorder_while_paused_for_new_requests():
    # Under PAUSED_NEW only block-holding requests are admitted, so the plain
    # waiting queue is not ranked.
    scheduler = _peek_scheduler()
    for r in create_requests(num_requests=3, num_tokens=40):
        scheduler.add_request(r)
    scheduler._pause_state = PauseState.PAUSED_NEW
    probed = _record_probes(scheduler)
    scheduler.schedule()
    assert probed == []
