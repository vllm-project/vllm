# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for --scheduling-policy peek-lpm (longest-prefix-match reorder).

Most tests stub kv_cache_manager.get_num_cached_tokens with known values, and
turn off the pending tree's walk so the stub is used, to assert ordering
deterministically without populating the KV cache. The walk itself is checked
against get_num_cached_tokens on a populated cache.
"""

import random

import pytest

from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher
from vllm.v1.core.sched import pending_tree
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.request import Request, RequestStatus

from .utils import create_requests, create_scheduler


def _peek_scheduler(**kw):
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
    scheduler.pending_tree_hits = False
    return probed


def _stub_hits(scheduler, hits_by_id):
    """Make get_num_cached_tokens return a fixed per-request hit."""
    scheduler.kv_cache_manager.get_num_cached_tokens = lambda req: hits_by_id.get(
        req.request_id, 0
    )
    scheduler.pending_tree_hits = False


def _prompt_requests(prompts, block_size=16):
    """Requests with the given prompts and real block hashes, in order."""
    params = create_requests(num_requests=1)[0].sampling_params
    hasher = get_request_block_hasher(block_size, sha256)
    return [
        Request(
            request_id=f"p{i}",
            prompt_token_ids=prompt,
            sampling_params=params,
            pooling_params=None,
            block_hasher=hasher,
        )
        for i, prompt in enumerate(prompts)
    ]


def _cache(scheduler, requests):
    """Compute and free `requests`, leaving their full blocks cached."""
    manager = scheduler.kv_cache_manager
    for request in requests:
        assert manager.allocate_slots(request, request.num_tokens) is not None
        request.num_computed_tokens = request.num_tokens
        manager.free(request)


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


def test_tree_not_kept_outside_the_walk_scope():
    # Without the walk, hits come from per-request probes and the pending
    # tree is not maintained.
    scheduler = _peek_scheduler()
    _stub_hits(scheduler, {"p1": 32})
    for r in _prompt_requests([[i] * 40 for i in range(3)]):
        scheduler.add_request(r)
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler)[0] == "p1"
    assert len(scheduler.pending_tree.tree) == 0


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


def test_ignores_usage_threshold():
    # The cache-aware usage threshold gates only the windowed reorder:
    # peek-lpm reorders even on an empty cache under the default threshold.
    scheduler = _peek_scheduler(cache_aware_admission_threshold=0.5)
    assert scheduler.kv_cache_manager.usage < 0.5
    reqs = create_requests(num_requests=3, num_tokens=40)
    for r in reqs:
        scheduler.add_request(r)
    _stub_hits(
        scheduler,
        {reqs[0].request_id: 0, reqs[1].request_id: 0, reqs[2].request_id: 16},
    )
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler)[0] == reqs[2].request_id


def test_ties_follow_arrival_not_a_previous_reorder():
    # A request moved ahead by an earlier hit does not keep its place once the
    # hit is gone: equal hits fall back to arrival order.
    scheduler = _peek_scheduler()
    old, new = create_requests(num_requests=2, num_tokens=40)
    old.arrival_time, new.arrival_time = 1.0, 2.0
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


def test_requires_peek_kv(monkeypatch):
    monkeypatch.setattr(pending_tree, "_PendingTree", None)
    with pytest.raises(ImportError, match="peek-kv"):
        _peek_scheduler()


def test_pending_tree_walk_matches_get_num_cached_tokens():
    # One walk of the pending tree gives every waiting request exactly the
    # cached prefix get_num_cached_tokens finds for it.
    scheduler = _peek_scheduler()
    assert scheduler.pending_tree_hits
    rng = random.Random(0)
    bases = [[rng.randrange(1000) for _ in range(96)] for _ in range(4)]
    _cache(scheduler, _prompt_requests([b[:64] for b in bases[:3]]))
    prompts = [
        rng.choice(bases)[: rng.randrange(1, 96)] + [rng.randrange(1000)] * 5
        for _ in range(40)
    ]
    # Fully cached prompts: the last token is still recomputed.
    prompts += [bases[0][:64], bases[1][:70], bases[2][:70]]
    waiting = _prompt_requests(prompts)
    waiting[-1].prefix_cache_hit_limit = 0  # lookup disabled
    for r in waiting:
        scheduler.add_request(r)
    expected = [scheduler.kv_cache_manager.get_num_cached_tokens(r) for r in waiting]
    assert any(expected) and not all(expected)
    scheduler.pending_tree.sync(waiting)
    assert scheduler._peek_cached_tokens(waiting) == expected
    scheduler._reorder_waiting_peek_lpm()
    order = _order(scheduler)
    hit_of = {r.request_id: h for r, h in zip(waiting, expected)}
    assert [hit_of[i] for i in order] == sorted(expected, reverse=True)


def test_pending_tree_follows_the_waiting_queue():
    # Requests leave the tree, and their interned block hashes are freed,
    # once they leave the waiting queue, down to the last one.
    scheduler = _peek_scheduler()
    shared = list(range(48))
    reqs = _prompt_requests([shared + [i] * 20 for i in range(4)])
    for r in reqs:
        scheduler.add_request(r)
    scheduler._reorder_waiting_peek_lpm()
    tree = scheduler.pending_tree
    assert len(tree.tree) == 4
    scheduler.finish_requests(["p0", "p1"], RequestStatus.FINISHED_ABORTED)
    scheduler._reorder_waiting_peek_lpm()
    assert len(tree.tree) == 2
    scheduler.finish_requests(["p2"], RequestStatus.FINISHED_ABORTED)
    scheduler._reorder_waiting_peek_lpm()
    assert len(tree.tree) == 1
    scheduler.finish_requests(["p3"], RequestStatus.FINISHED_ABORTED)
    scheduler._reorder_waiting_peek_lpm()
    assert len(tree.tree) == 0 and not tree._block_id


def test_pending_tree_walk_only_with_shared_prefixes():
    # With no prefix shared between waiting requests the walk would check as
    # many paths as there are requests, so each request is probed instead.
    scheduler = _peek_scheduler()
    manager = scheduler.kv_cache_manager
    probed = []
    real_probe = manager.get_num_cached_tokens

    def probe(request):
        probed.append(request)
        return real_probe(request)

    manager.get_num_cached_tokens = probe
    distinct = _prompt_requests([[i] * 40 for i in range(3)])
    for r in distinct:
        scheduler.add_request(r)
    scheduler._reorder_waiting_peek_lpm()
    assert len(probed) == 3
    probed.clear()
    (shared,) = _prompt_requests([[0] * 40 + [9] * 8])
    shared.request_id = "shared"
    scheduler.add_request(shared)
    scheduler._reorder_waiting_peek_lpm()
    assert probed == []
