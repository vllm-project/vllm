# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""lazy_store and lazy_load of the tiering manager, for a small primary tier."""

import threading

import pytest

from tests.v1.kv_offload.conftest import make_offloading_config
from tests.v1.kv_offload.tiering.test_tiering_offloading import (
    _MOCK_OFFLOADING_SPEC,
    MetricsSecondaryTierManager,
    _mock_mmap_region,
    to_keys,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    validate_extra_config,
)
from vllm.v1.kv_offload.base import (
    LookupResult,
    ReqContext,
    ScheduleEndContext,
    StoreTrigger,
)
from vllm.v1.kv_offload.tiering.base import JobResult, ParentContext
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    LazyLoadSpec,
    LazyStoreSpec,
    TieringOffloadingManager,
)

ON_COMPUTE = StoreTrigger.ON_COMPUTE
CHUNK_TOKENS = 64
PRIMARY_CHUNKS = 4


def _ctx(req_id: str, n: int = 8) -> ReqContext:
    ctx = ReqContext(req_id)
    for i, key in enumerate(to_keys(range(n))):
        ctx._offload_key_positions[key] = (i + 1) * CHUNK_TOKENS
    return ctx


def _manager(**cfg):
    lock = threading.Lock()
    primary = CPUPrimaryTierOffloadingManager(
        PRIMARY_CHUNKS, _mock_mmap_region(PRIMARY_CHUNKS)
    )
    tier = MetricsSecondaryTierManager(
        offloading_spec=_MOCK_OFFLOADING_SPEC,
        parent_ctx=ParentContext(lock, primary.get_kv_memoryview()),
        tier_type="test",
    )
    manager = TieringOffloadingManager(lock, primary, [tier], **cfg)
    return manager, tier


def test_lazy_keys_are_accepted_in_extra_config():
    validate_extra_config(
        make_offloading_config(
            spec_name="TieringOffloadingSpec",
            extra_config={
                "lazy_store": True,
                "lazy_load": True,
                "lazy_load_max_slots": 4,
            },
        )
    )


def test_lazy_store_takes_primary_chunks_only_when_the_copy_runs():
    manager, _ = _manager(lazy_store=True)
    ctx = _ctx("r")
    manager.on_new_request(ctx)
    keys = to_keys(range(3))

    out = manager.prepare_store(keys, ctx, trigger=ON_COMPUTE)
    assert out is not None
    assert isinstance(out.store_spec, LazyStoreSpec)
    assert out.keys_to_store == keys
    # Nothing is taken yet: the primary tier is still empty.
    assert manager.primary_tier._get_num_free_chunks() == PRIMARY_CHUNKS

    # The pipeline takes chunks piece by piece, then publishes each piece.
    first = manager.allocate_lazy(out.store_spec, keys[:2])
    assert first is not None and first.keys_to_store == keys[:2]
    assert manager.primary_tier._get_num_free_chunks() == PRIMARY_CHUNKS - 2
    manager.complete_lazy_sub(out.store_spec, keys[:2], True)
    rest = manager.allocate_lazy(out.store_spec, keys[2:])
    assert rest is not None
    manager.complete_lazy_sub(out.store_spec, keys[2:], True)
    # The job's end only settles the request's bookkeeping.
    manager.complete_store(keys, ctx, trigger=ON_COMPUTE, success=True)
    for key in keys:
        assert manager.lookup(key, ctx) is LookupResult.HIT
    manager.on_request_finished(ctx)
    assert not manager._lazy_inflight and not manager._lazy_parents


def test_lazy_store_does_not_offer_a_key_that_is_already_in_flight():
    manager, _ = _manager(lazy_store=True)
    ctx = _ctx("r")
    manager.on_new_request(ctx)
    keys = to_keys(range(2))
    assert manager.prepare_store(keys, ctx, trigger=ON_COMPUTE).keys_to_store == keys
    again = manager.prepare_store(keys, ctx, trigger=ON_COMPUTE)
    assert again is not None and again.keys_to_store == []


def test_lazy_off_keeps_the_scheduler_driven_store():
    manager, _ = _manager()
    ctx = _ctx("r")
    manager.on_new_request(ctx)
    out = manager.prepare_store(to_keys(range(2)), ctx, trigger=ON_COMPUTE)
    assert out is not None and not isinstance(out.store_spec, LazyStoreSpec)
    assert manager.primary_tier._get_num_free_chunks() == PRIMARY_CHUNKS - 2


def test_lazy_load_commits_a_hit_larger_than_the_primary_tier():
    manager, tier = _manager(lazy_load=True)
    ctx = _ctx("r", 10)
    manager.on_new_request(ctx)
    tier.lookup_result = LookupResult.HIT
    keys = to_keys(range(10))  # more chunks than the primary tier holds

    # Every key is readable (the worker fetches it), and nothing is promoted.
    assert all(manager.lookup(key, ctx) is LookupResult.HIT for key in keys)
    sources = manager.commit_hits(keys, ctx)
    assert sources is not None and set(sources) == set(keys)
    assert not tier.submitted_loads
    assert manager.primary_tier._get_num_free_chunks() == PRIMARY_CHUNKS

    spec = manager.prepare_load(keys, ctx)
    assert isinstance(spec, LazyLoadSpec)
    assert spec.chunk_ids == [-1] * 10
    assert spec.tier_idx == [0] * 10


def test_lazy_load_off_cannot_commit_a_hit_larger_than_the_primary_tier():
    manager, tier = _manager()
    ctx = _ctx("r", 10)
    manager.on_new_request(ctx)
    tier.lookup_result = LookupResult.HIT
    keys = to_keys(range(10))
    assert all(manager.lookup(k, ctx) is LookupResult.HIT_PENDING for k in keys[:4])
    assert manager.commit_hits(keys, ctx) is None


@pytest.mark.parametrize("success", [True, False])
def test_lazy_fetch_goes_through_one_recycled_slot(success):
    manager, tier = _manager(lazy_load=True)
    ctx = _ctx("r")
    manager.on_new_request(ctx)
    tier.lookup_result = LookupResult.HIT
    keys = to_keys(range(2))
    manager.commit_hits(keys, ctx)
    spec = manager.prepare_load(keys, ctx)
    assert isinstance(spec, LazyLoadSpec)

    assert manager.lazy_start(keys[0], 0, ctx) == "started"
    assert manager.lazy_start(keys[0], 0, ctx) == "wait"
    assert manager.lazy_take(keys[0]) == ("pending", -1)
    job = tier.submitted_loads[0]
    assert job.materialize()  # a real tier does this when it starts the load
    assert manager.primary_tier._get_num_free_chunks() == PRIMARY_CHUNKS - 1
    tier.finished_jobs = [JobResult(job.job_id, success=success)]
    # The tier is polled once per step: the step that ran the lookups ends, and
    # the next step's poll sees the finished job.
    manager.on_schedule_end(ScheduleEndContext([], (), ()))
    manager.on_schedule_end(ScheduleEndContext([], (), ()))

    state, chunk_id = manager.lazy_take(keys[0])
    if success:
        assert state == "ready" and chunk_id >= 0
        # The worker is done with the chunk: release it for the next key.
        manager.lazy_release([keys[0]], ctx)
        assert manager.lazy_start(keys[1], 0, ctx) == "started"
    else:
        assert state == "failed"
    # The load's own completion skips the keys the worker released itself.
    manager.complete_load(keys, ctx)


def test_lazy_start_reports_a_full_primary_tier():
    manager, tier = _manager(lazy_load=True)
    ctx = _ctx("r", 8)
    manager.on_new_request(ctx)
    tier.lookup_result = LookupResult.HIT
    keys = to_keys(range(8))
    results = [manager.lazy_start(k, 0, ctx) for k in keys]
    assert results[:PRIMARY_CHUNKS] == ["started"] * PRIMARY_CHUNKS
    assert results[PRIMARY_CHUNKS] == "full"


def test_prepare_load_mixes_resident_and_fetched_keys():
    manager, tier = _manager(lazy_load=True)
    ctx = _ctx("r")
    manager.on_new_request(ctx)
    keys = to_keys(range(2))
    # keys[0] is resident in the primary tier; keys[1] only on the secondary tier.
    out = manager.prepare_store(keys[:1], ctx, trigger=ON_COMPUTE)
    assert out is not None
    manager.complete_store(keys[:1], ctx, trigger=ON_COMPUTE, success=True)
    tier.lookup_result = LookupResult.HIT
    assert manager.commit_hits(keys, ctx) is not None
    spec = manager.prepare_load(keys, ctx)
    assert isinstance(spec, LazyLoadSpec)
    assert spec.chunk_ids[0] >= 0 and spec.chunk_ids[1] == -1
