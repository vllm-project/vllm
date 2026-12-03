# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from tests.v1.kv_offload.conftest import make_offloading_config
from tests.v1.kv_offload.tiering.test_tiering_offloading import (
    _MOCK_OFFLOADING_SPEC,
    MetricsSecondaryTierManager,
    _mock_mmap_region,
    to_keys,
)
from vllm.v1.kv_offload.base import ReqContext, ScheduleEndContext, StoreTrigger
from vllm.v1.kv_offload.config import OffloadingGroupConfig
from vllm.v1.kv_offload.tiering.admission import (
    BoundedStoreAdmissionPolicy,
    StoreAdmissionPolicy,
    StoreCapacity,
    create_store_admission_policy,
)
from vllm.v1.kv_offload.tiering.base import JobResult
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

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
    primary = CPUPrimaryTierOffloadingManager(8, _mock_mmap_region(8))
    tiers = []
    if tier_cls is not None:
        tiers.append(
            tier_cls(
                offloading_spec=_MOCK_OFFLOADING_SPEC,
                primary_kv_view=primary.get_kv_memoryview(),
                tier_type="test",
            )
        )
    policy = BoundedStoreAdmissionPolicy(cfg, 8, unit_chunks)
    manager = TieringOffloadingManager(
        primary,
        tiers,
        store_admission=policy,
        store_unit_tokens=unit_tokens,
        store_unit_chunks=unit_chunks,
    )
    return manager, tiers[0] if tiers else None


# --- policy ---------------------------------------------------------------


def test_bounded_takes_what_the_allocator_has_unless_reads_starve():
    p = _bounded(
        store_batch_chunks=4, store_max_inflight_chunks=6, store_read_reserve_chunks=3
    )
    assert p.limit(_cap(), 10, final=False) == 8  # no batch, bound or reserve
    assert p.limit(_cap(), 2, final=False) == 2  # offer
    assert p.limit(_cap(staging_held=5), 10, final=False) == 8
    assert p.limit(_cap(free=2, evictable=1), 10, final=False) == 3
    assert p.limit(_cap(free=0), 10, final=False) == 0


def test_bounded_limits_apply_while_reads_starve():
    p = _bounded(
        store_batch_chunks=4, store_max_inflight_chunks=6, store_read_reserve_chunks=3
    )
    assert p.limit(_cap(reads_starved=True), 10, final=False) == 4  # batch
    assert p.limit(_cap(staging_held=5, reads_starved=True), 10, final=False) == 1
    assert p.limit(_cap(free=5, reads_starved=True), 10, final=False) == 2
    assert p.limit(_cap(free=2, evictable=1, reads_starved=True), 10, final=False) == 0


def test_bounded_batch_is_never_smaller_than_one_unit():
    p = _bounded(unit_chunks=3, store_batch_chunks=2, store_max_inflight_chunks=4)
    assert p.limit(_cap(unit_chunks=3, reads_starved=True), 10, final=False) == 3


def test_bounded_request_cap():
    p = _bounded(store_batch_chunks=4, store_max_request_chunks=3)
    assert p.limit(_cap(request_staged=2), 10, final=False) == 1


def test_bounded_final_takes_what_the_allocator_has():
    p = _bounded(
        store_batch_chunks=1, store_max_inflight_chunks=1, store_read_reserve_chunks=7
    )
    cap = _cap(free=3, evictable=1, staging_held=1)
    assert p.limit(cap, 10, final=True) == 4
    assert p.limit(cap, 2, final=True) == 2


@pytest.mark.parametrize(
    "cfg",
    [
        {},
        {"store_batch_chunks": 0},
        {"store_batch_chunks": 4, "store_max_inflight_chunks": 2},
        {"store_batch_chunks": 4, "store_read_reserve_chunks": -1},
        {"store_batch_chunks": 4, "store_max_request_chunks": 0},
        {"store_batch_chunks": 4, "store_read_reserve_chunks": 8},  # no room
        {"store_batch_chunks": 4},  # the default reserve exceeds the pool
    ],
)
def test_bounded_rejects_invalid_or_unusable_limits(cfg):
    with pytest.raises(ValueError):
        BoundedStoreAdmissionPolicy(cfg, 8, 1)


class _OutOfTreePolicy(StoreAdmissionPolicy):
    def limit(self, cap, n_offered_new, *, final):
        return 0


def test_factory():
    assert create_store_admission_policy({}, 8, 1) is None
    bounded = create_store_admission_policy(
        {
            "store_admission_policy": "bounded",
            "store_batch_chunks": 2,
            "store_read_reserve_chunks": 0,
        },
        8,
        1,
    )
    assert isinstance(bounded, BoundedStoreAdmissionPolicy)
    oot = create_store_admission_policy(
        {
            "store_admission_policy": "_OutOfTreePolicy",
            "store_admission_policy_module_path": __name__,
        },
        8,
        1,
    )
    assert isinstance(oot, _OutOfTreePolicy)
    with pytest.raises(ValueError, match="Unknown store admission policy"):
        create_store_admission_policy({"store_admission_policy": "nope"}, 8, 1)
    with pytest.raises(ValueError, match="not a StoreAdmissionPolicy"):
        create_store_admission_policy(
            {
                "store_admission_policy": "ReqContext",
                "store_admission_policy_module_path": __name__,
            },
            8,
            1,
        )


def test_spec_store_unit_spans_full_attention_and_sparse_groups():
    config = make_offloading_config(
        spec_name="TieringOffloadingSpec",
        groups=(
            OffloadingGroupConfig(16, ("full",), 0),
            OffloadingGroupConfig(64, ("swa",), 1, sliding_window_size_in_chunks=4),
        ),
        blocks_per_chunk=2,
    )
    # full-attention chunks span 32 tokens, the sparse group's 128
    assert TieringOffloadingSpec(config)._store_unit() == (128, 4)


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


def test_manager_admits_whole_units_only():
    manager, _ = _manager(
        unit_tokens=2 * CHUNK_TOKENS,
        unit_chunks=2,
        store_batch_chunks=3,
        store_max_inflight_chunks=8,
        store_read_reserve_chunks=0,
    )
    ctx = _ctx("r", 6)
    manager.on_new_request(ctx)
    manager._read_starved_steps = 1  # a promotion was refused this step
    out = manager.prepare_store(to_keys(range(6)), ctx, trigger=ON_COMPUTE)
    assert out is not None
    assert out.keys_to_store == to_keys([0, 1])  # 3 chunks fit, 1 unit is 2
    assert out.keys_to_retry == to_keys([2, 3, 4, 5])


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
    manager.on_schedule_end(ScheduleEndContext([], ()))
    assert manager._store_capacity(other).reads_starved
    manager.on_schedule_end(ScheduleEndContext([], ()))
    assert not manager._store_capacity(other).reads_starved


def test_manager_final_ignores_the_reserve_and_inflight_cap():
    manager, _ = _manager(
        store_batch_chunks=1, store_max_inflight_chunks=1, store_read_reserve_chunks=7
    )
    ctx = _ctx("r", 4)
    manager.on_new_request(ctx)
    out = manager.prepare_store(to_keys(range(4)), ctx, trigger=ON_COMPUTE, final=True)
    assert out is not None
    assert out.keys_to_store == to_keys(range(4))
    assert out.keys_to_retry == []


def test_manager_resident_keys_cost_nothing():
    manager, _ = _manager(
        store_batch_chunks=2, store_max_inflight_chunks=2, store_read_reserve_chunks=0
    )
    ctx = _ctx("r", 4)
    manager.on_new_request(ctx)
    first = manager.prepare_store(to_keys([0, 1]), ctx, trigger=ON_COMPUTE)
    assert first is not None
    manager.complete_store(to_keys([0, 1]), ctx, trigger=ON_COMPUTE, success=True)
    # 0 and 1 stay resident; only 2 and 3 are new, and they fit one batch.
    out = manager.prepare_store(to_keys(range(4)), ctx, trigger=ON_COMPUTE)
    assert out is not None
    assert out.keys_to_store == to_keys([2, 3])
    assert out.keys_to_retry == []


def test_manager_per_request_cap():
    manager, _ = _manager(
        store_batch_chunks=2,
        store_max_inflight_chunks=8,
        store_read_reserve_chunks=0,
        store_max_request_chunks=2,
    )
    ctx = _ctx("r", 4)
    manager.on_new_request(ctx)
    assert manager.prepare_store(to_keys([0, 1]), ctx, trigger=ON_COMPUTE) is not None
    out = manager.prepare_store(to_keys([2, 3]), ctx, trigger=ON_COMPUTE)
    assert out is not None
    assert out.keys_to_store == [] and out.keys_to_retry == to_keys([2, 3])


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
        manager.on_schedule_end(ScheduleEndContext([], ()))
    assert not held_back()


def test_manager_released_charge_counts_as_new_again():
    manager, _ = _manager(
        store_batch_chunks=1, store_max_inflight_chunks=1, store_read_reserve_chunks=0
    )
    ctx = _ctx("r", 8)
    manager.on_new_request(ctx)
    manager._read_starved_steps = 1  # a promotion was refused this step
    k5, k6 = to_keys([5, 6])
    # A stale charge: its chunk is gone from the primary tier.
    manager._staging_keys[k5] = "other"
    out = manager.prepare_store([k5, k6], ctx, trigger=ON_COMPUTE)
    assert out is not None
    assert out.keys_to_store == [k5]
    assert out.keys_to_retry == [k6]


def test_manager_shared_key_stays_charged_to_its_first_request():
    manager, _ = _manager(store_batch_chunks=4, store_read_reserve_chunks=0)
    a, b = _ctx("a", 4), _ctx("b", 4)
    keys = to_keys(range(3))
    manager._charge_staging(keys[:2], a)
    manager._charge_staging(keys[1:], b)
    assert manager._staging_keys == {keys[0]: "a", keys[1]: "a", keys[2]: "b"}


def test_manager_admits_a_long_offer_in_one_pass():
    num_chunks = 4096
    primary = CPUPrimaryTierOffloadingManager(num_chunks, _mock_mmap_region(num_chunks))
    manager = TieringOffloadingManager(
        primary,
        [],
        store_admission=BoundedStoreAdmissionPolicy(
            {"store_batch_chunks": 256, "store_read_reserve_chunks": 0},
            num_chunks,
            1,
        ),
        store_unit_tokens=CHUNK_TOKENS,
        store_unit_chunks=1,
    )
    ctx = _ctx("r", num_chunks)
    manager.on_new_request(ctx)
    manager._read_starved_steps = 1  # a promotion was refused this step
    keys = to_keys(range(num_chunks))
    out = manager.prepare_store(keys, ctx, trigger=ON_COMPUTE)
    assert out is not None
    assert out.keys_to_store == keys[:256]
    assert out.keys_to_retry == keys[256:]
