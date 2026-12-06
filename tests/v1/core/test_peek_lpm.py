# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for --scheduling-policy peek-lpm (longest-prefix-match reorder).

The reorder reads cached-prefix depth from kv_cache_manager.get_num_cached_tokens;
the tests stub it with known values so they assert ordering deterministically
without having to populate the KV cache.
"""

import time

import torch

from vllm.multimodal.inputs import PlaceholderRange
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_utils import get_request_block_hasher
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.request import Request

from .utils import EOS_TOKEN_ID, create_requests, create_scheduler


def _peek_scheduler(**kw):
    # Reorder at any KV usage: these tests start from an empty cache.
    kw.setdefault("cache_aware_admission_threshold", 0.0)
    return create_scheduler(
        scheduling_policy="peek-lpm", enable_prefix_caching=True, **kw
    )


def _order(scheduler):
    return [r.request_id for r in scheduler.waiting]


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


def _cold_group_and_distinct():
    """Three requests with one prompt (s0..s2) and one with another (d0)."""
    shared = create_requests(
        num_requests=3, num_tokens=48, same_prompt=True, req_ids=["s0", "s1", "s2"]
    )
    # create_requests gives request i the prompt [i] * num_tokens.
    distinct = create_requests(num_requests=2, num_tokens=48, req_ids=["x", "d0"])[1]
    return shared, distinct


def test_in_batch_dedup_defers_cold_siblings():
    # Cold requests sharing a prefix keep their first (the pioneer) in place;
    # the siblings defer to the tail, behind the distinct cold request.
    scheduler = _peek_scheduler()
    shared, distinct = _cold_group_and_distinct()
    for r in [*shared, distinct]:
        scheduler.add_request(r)
    _stub_hits(scheduler, {})  # all cold
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == ["s0", "d0", "s1", "s2"]


def test_in_batch_dedup_skips_warm_requests():
    # A request whose shared prefix is already cached is not a sibling to
    # defer: it ranks by its hit like any other.
    scheduler = _peek_scheduler()
    shared, distinct = _cold_group_and_distinct()
    for r in [*shared, distinct]:
        scheduler.add_request(r)
    _stub_hits(scheduler, {"s0": 32, "s1": 32, "s2": 32})
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == ["s0", "s1", "s2", "d0"]


def test_in_batch_dedup_respects_multimodal_inputs():
    # Same placeholder tokens but different images share no KV, so none of
    # them is a sibling to defer.
    scheduler = _peek_scheduler()
    reqs = create_requests(
        num_requests=3,
        num_tokens=48,
        same_prompt=True,
        mm_hashes_list=[["imgA"], ["imgB"], ["imgC"]],
        mm_positions=[[PlaceholderRange(offset=0, length=40)]] * 3,
    )
    _, distinct = _cold_group_and_distinct()
    for r in [*reqs, distinct]:
        scheduler.add_request(r)
    _stub_hits(scheduler, {})
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == ["0", "1", "2", "d0"]


def test_reorder_handles_prompt_embeds_request():
    # A request without prompt token ids must not break the reorder.
    scheduler = _peek_scheduler()
    a, b = create_requests(num_requests=2, num_tokens=40)
    params = SamplingParams(max_tokens=4)
    params.update_from_generation_config({}, EOS_TOKEN_ID)
    embeds = Request(
        request_id="embeds",
        prompt_token_ids=None,
        prompt_embeds=torch.zeros(40, 8),
        sampling_params=params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(16, lambda x: repr(x).encode()),
    )
    for r in (a, embeds, b):
        scheduler.add_request(r)
    _stub_hits(scheduler, {b.request_id: 16})
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == [b.request_id, a.request_id, "embeds"]


def test_reorder_does_not_query_kv_connector():
    # Connector lookups are not side-effect-free (pins, RPCs, per-request
    # state), so ranking must not call them; admission does that once.
    from tests.v1.kv_connector.unit.utils import MockKVConfig

    scheduler = create_scheduler(
        scheduling_policy="peek-lpm",
        enable_prefix_caching=True,
        use_kv_connector=MockKVConfig(matched_tokens=32),
    )
    calls = []
    scheduler.connector.get_num_new_matched_tokens = lambda *a: calls.append(a)
    for r in create_requests(num_requests=3, num_tokens=40):
        scheduler.add_request(r)
    scheduler._reorder_waiting_peek_lpm()
    assert calls == []


def test_skipped_below_usage_threshold():
    # Below the cache-aware usage threshold the reorder (and its per-request
    # cache probe) is skipped and arrival order stands.
    scheduler = _peek_scheduler(cache_aware_admission_threshold=0.5)
    reqs = create_requests(num_requests=3, num_tokens=40)
    for r in reqs:
        scheduler.add_request(r)
    ids = [r.request_id for r in reqs]
    probed = []
    scheduler.kv_cache_manager.get_num_cached_tokens = lambda r: probed.append(r)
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
