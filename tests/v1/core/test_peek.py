# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for --scheduling-policy peek (PEEK's cluster order).

Requests carry real block hashes, so the pending tree's clusters are the
prefix cache's; cached prefixes come from computing and freeing requests.
"""

import time

import pytest

from vllm.distributed.kv_events import BlockStored
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher
from vllm.v1.core.sched import pending_tree
from vllm.v1.core.sched.pending_tree import INITIAL_FAIRNESS_SHARE
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.request import Request

from .utils import create_requests, create_scheduler

pytest.importorskip("peek_kv")

# A 64-token prefix shared by the cluster's members.
SHARED = list(range(100, 164))


def _peek_scheduler(**kw):
    return create_scheduler(scheduling_policy="peek", enable_prefix_caching=True, **kw)


def _requests(spec, block_size=16, **kw):
    """Requests from (request_id, prompt), 10 ms apart in arrival."""
    params = create_requests(num_requests=1)[0].sampling_params
    hasher = get_request_block_hasher(block_size, sha256)
    now = time.time()
    reqs = []
    for i, (request_id, prompt) in enumerate(spec):
        request = Request(
            request_id=request_id,
            prompt_token_ids=prompt,
            sampling_params=params,
            pooling_params=None,
            block_hasher=hasher,
            **kw.get(request_id, {}),
        )
        request.arrival_time = now - 1.0 + i * 0.01
        reqs.append(request)
    return reqs


def _mixed(block_size=16, **kw):
    # Singletons s1..s4 interleaved with a 3-request cluster a1..a3.
    return _requests(
        [
            ("s1", [1] * 64),
            ("a1", SHARED + [1] * 20),
            ("s2", [2] * 64),
            ("a2", SHARED + [2] * 20),
            ("s3", [3] * 64),
            ("a3", SHARED + [3] * 20),
            ("s4", [4] * 64),
        ],
        block_size,
        **kw,
    )


def _add(scheduler, reqs):
    for r in reqs:
        scheduler.add_request(r)


def _order(scheduler):
    return [r.request_id for r in scheduler.waiting]


def test_policy_registered_and_queue_is_fcfs_style():
    assert SchedulingPolicy("peek") is SchedulingPolicy.PEEK
    scheduler = _peek_scheduler()
    assert scheduler.peek_lpm
    assert scheduler.peek_fairness_share == INITIAL_FAIRNESS_SHARE
    assert isinstance(scheduler.waiting, FCFSRequestQueue)


def test_disabled_without_prefix_caching():
    scheduler = create_scheduler(scheduling_policy="peek", enable_prefix_caching=False)
    assert not scheduler.peek_lpm
    assert scheduler.pending_tree is None
    assert scheduler.peek_fairness_share is None


def test_cluster_order_with_fairness_lane():
    # The cluster lane leads with the cluster's members; the fairness lane
    # (at the initial share, 0.3) slots in the oldest request second; the
    # singletons follow in arrival order. With 4 of 7 requests singletons,
    # the share for the next step rises.
    scheduler = _peek_scheduler()
    _add(scheduler, _mixed())
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == ["a1", "s1", "a2", "a3", "s2", "s3", "s4"]
    assert scheduler.peek_fairness_share > INITIAL_FAIRNESS_SHARE


def test_cached_requests_go_before_cold_clusters():
    scheduler = _peek_scheduler()
    (seed,) = _requests([("seed", [3] * 64)])
    manager = scheduler.kv_cache_manager
    assert manager.allocate_slots(seed, seed.num_tokens) is not None
    seed.num_computed_tokens = seed.num_tokens
    manager.free(seed)
    _add(scheduler, _mixed())
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler)[0] == "s3"


def test_clusters_follow_the_cache_key():
    # Same tokens under another cache salt is another prefix: a3 is not in
    # the cluster.
    scheduler = _peek_scheduler()
    _add(scheduler, _mixed(a3={"cache_salt": "other"}))
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == ["a1", "s1", "a2", "s2", "s3", "a3", "s4"]


def test_schedule_admits_cluster_first():
    # Through schedule(): with one free slot, a cluster member is admitted.
    scheduler = _peek_scheduler(max_num_seqs=1)
    _add(scheduler, _mixed())
    output = scheduler.schedule()
    assert [r.req_id for r in output.scheduled_new_reqs] == ["a1"]


def test_clusters_outside_the_walk_scope():
    # Where the walk does not apply, hits come from per-request probes, but
    # the tree is still kept for the clusters.
    scheduler = _peek_scheduler()
    scheduler.pending_tree_hits = False
    _add(scheduler, _mixed())
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == ["a1", "s1", "a2", "a3", "s2", "s3", "s4"]


def test_requires_peek_kv_with_min_cluster_depth(monkeypatch):
    # peek needs peek-kv 0.3.0's clpm_order; it fails at startup without it.
    class OldTree:
        def clpm_order(self, rids, main_hits):
            raise AssertionError("not reached")

    monkeypatch.setattr(pending_tree, "_PendingTree", OldTree)
    with pytest.raises(ImportError, match="peek-kv>=0.3.0"):
        _peek_scheduler()
    create_scheduler(scheduling_policy="peek-lpm", enable_prefix_caching=True)


def test_falls_back_to_lpm_without_a_cluster_order(monkeypatch):
    # If peek-kv gives no usable order, the step uses peek-lpm's order and
    # keeps the fairness share.
    scheduler = _peek_scheduler()
    monkeypatch.setattr(scheduler.pending_tree, "cluster_order", lambda *a, **k: None)
    reqs = _mixed()
    _add(scheduler, reqs)
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == [r.request_id for r in reqs]
    assert scheduler.peek_fairness_share == INITIAL_FAIRNESS_SHARE


def test_clusters_with_larger_blocks():
    # With 64-token blocks the 32-token thresholds round to one block.
    scheduler = _peek_scheduler(block_size=64)
    _add(scheduler, _mixed(block_size=64))
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == ["a1", "s1", "a2", "a3", "s2", "s3", "s4"]


def test_fairness_share_rises_with_waiting_singletons():
    # All singletons, waiting past the age budget: the share carried from
    # step to step rises toward its 0.6 cap.
    scheduler = _peek_scheduler()
    reqs = _requests([(f"s{i}", [i] * 64) for i in range(6)])
    for r in reqs:
        r.arrival_time -= 10.0
    _add(scheduler, reqs)
    shares = []
    for _ in range(4):
        scheduler._reorder_waiting_peek_lpm()
        shares.append(scheduler.peek_fairness_share)
    assert INITIAL_FAIRNESS_SHARE < shares[0] < shares[1] < shares[2] < shares[3]
    assert shares[3] <= 0.6


# --- KV connector tiers (e.g. LMCache's CPU tier), mirrored from KV events ---


def _tier(scheduler, *prefixes, medium="CPU"):
    """Mirror each prefix as one 64-token chunk held on the connector's
    `medium`, as LMCache's KV events report it."""
    mirror = scheduler.tier_mirror = pending_tree.TierMirror(16, sha256)
    for i, prefix in enumerate(prefixes):
        event = BlockStored(
            block_hashes=[hash((i, tuple(prefix)))],
            parent_block_hash=None,
            token_ids=prefix,
            block_size=len(prefix),
            lora_id=None,
            medium=medium,
            lora_name=None,
        )
        mirror.apply([event])


def test_cpu_tier_requests_go_before_cold_clusters():
    # A prefix on the connector's CPU tier makes its request warm, as a GPU
    # prefix-cache hit does (test_cached_requests_go_before_cold_clusters).
    scheduler = _peek_scheduler()
    _tier(scheduler, [3] * 64)
    _add(scheduler, _mixed())
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler)[0] == "s3"


def test_cpu_tier_prefix_makes_its_cluster_warm():
    # The cluster's shared prefix on the CPU tier: the whole cluster is warm,
    # so it leads, contiguous, ahead of the cold singletons.
    scheduler = _peek_scheduler()
    _tier(scheduler, SHARED)
    _add(scheduler, _mixed())
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == ["a1", "a2", "a3", "s1", "s2", "s3", "s4"]


def test_slower_tiers_do_not_count():
    # As for peek-lpm, only the CPU medium counts: a prefix on disk (or a
    # remote store) counts once the connector has brought it to CPU.
    scheduler = _peek_scheduler()
    _tier(scheduler, [3] * 64, medium="DISK")
    assert not scheduler.tier_mirror
    _add(scheduler, _mixed())
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == ["a1", "s1", "a2", "a3", "s2", "s3", "s4"]


def test_tier_mirror_built_with_kv_events_and_a_connector():
    from tests.v1.kv_connector.unit.utils import MockKVConfig

    assert _peek_scheduler().tier_mirror is None  # no connector
    scheduler = _peek_scheduler(use_kv_connector=MockKVConfig(matched_tokens=0))
    assert scheduler.tier_mirror is None  # KV cache events are off
    scheduler.enable_kv_cache_events = True
    assert scheduler._make_tier_mirror() is None  # not a tier it follows
    transfer = scheduler.vllm_config.kv_transfer_config
    transfer.kv_connector = "LMCacheMPConnector"
    assert scheduler._make_tier_mirror() is not None


def test_gpu_warm_goes_ahead_of_cpu_tier_warm():
    # Two warm singletons, one on GPU and one only on the CPU tier, which
    # arrived first: the GPU-warm one takes the first warm slot.
    from .test_peek_lpm import _cache

    scheduler = _peek_scheduler()
    _cache(scheduler, _requests([("seed", [6] * 70)]))
    _tier(scheduler, [5] * 64)
    _add(
        scheduler, _requests([("cpu", [5] * 70), ("gpu", [6] * 70), ("cold", [7] * 70)])
    )
    scheduler._reorder_waiting_peek_lpm()
    assert _order(scheduler) == ["gpu", "cpu", "cold"]


@pytest.mark.parametrize("where", ["sync", "cluster_order"])
def test_peek_kv_failure_falls_back_to_lpm(where, monkeypatch):
    # A failing peek-kv (an error or a Rust panic) costs the cluster order,
    # not the step: peek-lpm's order from then on.
    class PanicException(BaseException):  # as pyo3 raises a Rust panic
        pass

    def fail(*args, **kwargs):
        raise PanicException("peek-kv panicked")

    scheduler = _peek_scheduler()
    monkeypatch.setattr(scheduler.pending_tree, where, fail)
    reqs = _mixed()
    _add(scheduler, reqs)
    scheduler._reorder_waiting_peek_lpm()
    assert scheduler.pending_tree is None
    assert _order(scheduler) == [r.request_id for r in reqs]
    scheduler.schedule()
