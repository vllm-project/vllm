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
from vllm.v1.kv_offload.tiering.lazy import LazyLoadSpec, LazyStoreSpec
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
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
    # A key whose store is in flight is not offered again.
    again = manager.prepare_store(keys, ctx, trigger=ON_COMPUTE)
    assert again is not None and again.keys_to_store == []
    # Nothing is taken yet: the primary tier is still empty.
    assert manager.primary_tier._get_num_free_chunks() == PRIMARY_CHUNKS

    # The pipeline takes chunks piece by piece, then publishes each piece.
    first = manager.lazy.allocate(out.store_spec, keys[:2])
    assert first is not None and first.keys_to_store == keys[:2]
    assert manager.primary_tier._get_num_free_chunks() == PRIMARY_CHUNKS - 2
    manager.lazy.complete_sub(out.store_spec, keys[:2], True)
    rest = manager.lazy.allocate(out.store_spec, keys[2:])
    assert rest is not None
    manager.lazy.complete_sub(out.store_spec, keys[2:], True)
    # The job's end only settles the request's bookkeeping.
    manager.complete_store(keys, ctx, trigger=ON_COMPUTE, success=True)
    for key in keys:
        assert manager.lookup(key, ctx) is LookupResult.HIT
    manager.on_request_finished(ctx)
    assert not manager.lazy._inflight and not manager.lazy._parents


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

    assert manager.lazy.start(keys[0], 0, ctx) == "started"
    assert manager.lazy.start(keys[0], 0, ctx) == "wait"
    assert manager.lazy.take(keys[0]) == ("pending", -1)
    job = tier.submitted_loads[0]
    assert job.materialize()  # a real tier does this when it starts the load
    assert manager.primary_tier._get_num_free_chunks() == PRIMARY_CHUNKS - 1
    tier.finished_jobs = [JobResult(job.job_id, success=success)]
    # The tier is polled once per step: the step that ran the lookups ends, and
    # the next step's poll sees the finished job.
    manager.on_schedule_end(ScheduleEndContext([], (), ()))
    manager.on_schedule_end(ScheduleEndContext([], (), ()))

    state, chunk_id = manager.lazy.take(keys[0])
    if success:
        assert state == "ready" and chunk_id >= 0
        # The worker is done with the chunk: release it for the next key.
        manager.lazy.release([keys[0]], ctx)
        assert manager.lazy.start(keys[1], 0, ctx) == "started"
    else:
        assert state == "failed"
    # The load's own completion skips the keys the worker released itself.
    manager.complete_load(keys, ctx)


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
