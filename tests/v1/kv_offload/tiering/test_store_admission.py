# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading

import pytest

from tests.v1.kv_offload.tiering.test_tiering_offloading import (
    _MOCK_OFFLOADING_SPEC,
    MetricsSecondaryTierManager,
    _mock_mmap_region,
    to_keys,
)
from vllm.v1.kv_offload.base import ReqContext, ScheduleEndContext, StoreTrigger
from vllm.v1.kv_offload.tiering.admission import (
    BoundedStoreAdmissionPolicy,
    StoreCapacity,
)
from vllm.v1.kv_offload.tiering.base import JobResult, ParentContext
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)

CHUNK_TOKENS = 64
ON_COMPUTE = StoreTrigger.ON_COMPUTE


def _cap(**kw) -> StoreCapacity:
    base = dict(
        total=8,
        free=8,
        evictable=0,
        write_pending=0,
        staging_held=0,
        request_staged=0,
        unit_chunks=1,
    )
    return StoreCapacity(**{**base, **kw})


def _bounded(num_chunks=8, unit_chunks=1, **cfg) -> BoundedStoreAdmissionPolicy:
    cfg.setdefault("store_read_reserve_chunks", 0)
    return BoundedStoreAdmissionPolicy(cfg, num_chunks, unit_chunks)


def _ctx(req_id: str, n: int) -> ReqContext:
    ctx = ReqContext(req_id)
    for i, key in enumerate(to_keys(range(n))):
        ctx.set_offload_key_position(key, (i + 1) * CHUNK_TOKENS)
    return ctx


def _manager(
    *,
    unit_tokens=CHUNK_TOKENS,
    unit_chunks=1,
    tier_cls=None,
    **cfg,
):
    lock = threading.Lock()
    primary = CPUPrimaryTierOffloadingManager(8, _mock_mmap_region(8))
    tiers = []
    if tier_cls is not None:
        tiers.append(
            tier_cls(
                offloading_spec=_MOCK_OFFLOADING_SPEC,
                parent_ctx=ParentContext(lock, primary.get_kv_memoryview()),
                tier_type="test",
            )
        )
    policy = BoundedStoreAdmissionPolicy(cfg, 8, unit_chunks)
    manager = TieringOffloadingManager(
        lock,
        primary,
        tiers,
        store_admission=policy,
        store_unit_tokens=unit_tokens,
        store_unit_chunks=unit_chunks,
    )
    return manager, tiers[0] if tiers else None


# --- policy ---------------------------------------------------------------


def test_bounded_limits_apply_while_reads_starve():
    p = _bounded(
        store_batch_chunks=4, store_max_inflight_chunks=6, store_read_reserve_chunks=3
    )
    assert p.limit(_cap(reads_starved=True), 10, drain=False) == 4  # batch
    assert p.limit(_cap(staging_held=5, reads_starved=True), 10, drain=False) == 1
    assert p.limit(_cap(free=5, reads_starved=True), 10, drain=False) == 2
    assert p.limit(_cap(free=2, evictable=1, reads_starved=True), 10, drain=False) == 0


def test_bounded_drain_takes_what_the_allocator_has():
    p = _bounded(
        store_batch_chunks=1, store_max_inflight_chunks=1, store_read_reserve_chunks=7
    )
    cap = _cap(free=3, evictable=1, staging_held=1)
    assert p.limit(cap, 10, drain=True) == 4
    assert p.limit(cap, 2, drain=True) == 2


# --- manager --------------------------------------------------------------


def test_manager_admits_the_lowest_positions_and_retries_the_rest():
    manager, _ = _manager(
        store_batch_chunks=2, store_max_inflight_chunks=4, store_read_reserve_chunks=2
    )
    ctx = _ctx("r", 4)
    manager.on_new_request(ctx)
    manager._read_starved_steps = 1  # a promotion was refused this step
    out = manager.prepare_store(to_keys(range(4)), ctx, trigger=ON_COMPUTE)
    assert out is not None
    assert out.keys_to_store == to_keys([0, 1])
    assert out.keys_to_retry == to_keys([2, 3])


def test_manager_everything_held_back_is_not_an_allocation_failure():
    manager, _ = _manager(
        store_batch_chunks=4, store_max_inflight_chunks=4, store_read_reserve_chunks=0
    )
    a, b = _ctx("a", 4), _ctx("b", 8)
    manager.on_new_request(a)
    manager.on_new_request(b)
    assert manager.prepare_store(to_keys(range(4)), a, trigger=ON_COMPUTE) is not None
    out = manager.prepare_store(to_keys(range(10, 14)), b, trigger=ON_COMPUTE)
    # b has no positions for these keys, so only a's staging bounds nothing.
    assert out is not None and out.keys_to_store == to_keys(range(10, 14))
    c = ReqContext("c")
    for i, key in enumerate(to_keys(range(20, 24))):
        c.set_offload_key_position(key, (i + 1) * CHUNK_TOKENS)
    manager.on_new_request(c)
    manager._read_starved_steps = 1  # a promotion was refused this step
    out = manager.prepare_store(to_keys(range(20, 24)), c, trigger=ON_COMPUTE)
    assert out is not None
    assert out.keys_to_store == []
    assert out.keys_to_retry == to_keys(range(20, 24))


def test_manager_stores_keep_room_for_loads_only_while_a_promotion_starved():
    manager, _ = _manager(
        store_batch_chunks=8, store_max_inflight_chunks=8, store_read_reserve_chunks=4
    )
    ctx, other = _ctx("r", 8), _ctx("o", 8)
    manager.on_new_request(ctx)
    manager.on_new_request(other)
    # Nobody was refused: the store takes the whole pool, despite the reserve.
    out = manager.prepare_store(to_keys(range(8)), ctx, trigger=ON_COMPUTE)
    assert out is not None and out.keys_to_store == to_keys(range(8))
    # With the pool full, a promotion is refused ...
    assert not manager._initiate_promotion(0, to_keys([99])[0], other)
    assert manager._store_capacity(other).reads_starved
    # ... which lasts for this step and the next, and then ends.
    manager.on_schedule_end(ScheduleEndContext([], (), ()))
    assert manager._store_capacity(other).reads_starved
    manager.on_schedule_end(ScheduleEndContext([], (), ()))
    assert not manager._store_capacity(other).reads_starved


def test_manager_final_ignores_the_reserve_and_inflight_cap():
    manager, _ = _manager(
        store_batch_chunks=1, store_max_inflight_chunks=1, store_read_reserve_chunks=7
    )
    ctx = _ctx("r", 4)
    manager.on_new_request(ctx)
    out = manager.prepare_store(to_keys(range(4)), ctx, trigger=ON_COMPUTE, drain=True)
    assert out is not None
    assert out.keys_to_store == to_keys(range(4))
    assert out.keys_to_retry == []


@pytest.mark.parametrize("success", [False, True])
def test_manager_staging_lasts_until_writes_cascades_and_readers_are_done(success):
    manager, tier = _manager(
        tier_cls=MetricsSecondaryTierManager,
        store_batch_chunks=4,
        store_max_inflight_chunks=4,
        store_read_reserve_chunks=0,
    )
    ctx, other = _ctx("r", 4), _ctx("o", 4)
    manager.on_new_request(ctx)
    manager.on_new_request(other)
    keys = to_keys(range(4))

    def held_back() -> bool:
        manager._read_starved_steps = 1  # a promotion was refused this step
        out = manager.prepare_store(to_keys(range(10, 14)), probe, trigger=ON_COMPUTE)
        assert out is not None
        return not out.keys_to_store

    probe = ReqContext("p")
    for i, key in enumerate(to_keys(range(10, 14))):
        probe.set_offload_key_position(key, (i + 1) * CHUNK_TOKENS)
    manager.on_new_request(probe)

    assert manager.prepare_store(keys, ctx, trigger=ON_COMPUTE) is not None
    assert held_back()
    manager.complete_store(keys, ctx, trigger=ON_COMPUTE, success=success)
    if success:
        manager.prepare_load(keys, ctx)  # a reader keeps the charge
        assert held_back()
        manager.complete_load(keys, ctx)
        tier.finished_jobs = [
            JobResult(job.job_id, success=True) for job in tier.submitted_stores
        ]
        manager.on_schedule_end(ScheduleEndContext([], (), ()))
    assert not held_back()
