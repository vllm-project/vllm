# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial

import numpy as np
import pytest

from tests.v1.kv_offload.conftest import flatten_stats, positions_for
from tests.v1.kv_offload.cpu.helpers import slot_layouts
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.kv_offload.base import (
    CompletedTransfer,
    LoadStoreSpec,
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    ScheduleEndContext,
    StepEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu import manager as manager_module
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec, CPUOffloadingMetrics
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.policies.arc import ARCCachePolicy
from vllm.v1.kv_offload.cpu.policies.base import CachePolicy, ChunkStatus
from vllm.v1.kv_offload.cpu.policies.factory import CachePolicyFactory
from vllm.v1.kv_offload.cpu.policies.lru import LRUCachePolicy
from vllm.v1.kv_offload.tiering.manager import CPUPrimaryTierOffloadingManager
from vllm.v1.metrics.cache_hit_source import CacheHitSource


def make_req_context(
    req_id: str = "",
    kv_transfer_params: dict | None = None,
) -> ReqContext:
    """Create a ReqContext as production code would, from a request's params."""
    return ReqContext(
        req_id=req_id,
        kv_transfer_params=kv_transfer_params,
    )


_EMPTY_REQ_CTX = make_req_context()


def make_cpu_manager(
    num_chunks: int = 4,
    cache_policy: str = "lru",
    cache_policy_module_path: str | None = None,
    enable_events: bool = False,
    store_threshold: int = 0,
    max_tracker_size: int = 64_000,
) -> CPUOffloadingManager:
    return CPUOffloadingManager(
        num_chunks=num_chunks,
        cache_policy=cache_policy,
        cache_policy_module_path=cache_policy_module_path,
        enable_events=enable_events,
        store_threshold=store_threshold,
        max_tracker_size=max_tracker_size,
    )


@dataclass(slots=True)
class ExpectedPrepareStoreOutput:
    keys_to_store: list[int]
    store_chunk_ids: list[int]
    evicted_keys: list[int]


class _CountingEvictionIndex:
    def __init__(self, wrapped):
        self._wrapped = wrapped
        self.items_yielded = 0

    def __iter__(self):
        for item in self._wrapped:
            self.items_yielded += 1
            yield item

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)


def to_key(int_hash: int) -> OffloadKey:
    return make_offload_key(str(int_hash).encode(), 0)


def to_keys(int_hashes: list[int]) -> list[OffloadKey]:
    return [to_key(i) for i in int_hashes]


def store_independent_keys(
    manager: CPUOffloadingManager, keys: list[OffloadKey]
) -> None:
    """Seed oldest to newest, with one finished request per key."""
    trigger = StoreTrigger.ON_COMPUTE
    for key in keys:
        ctx = make_req_context(f"seed-{key!r}")
        out = manager.prepare_store([key], [16], ctx, trigger=trigger)
        assert out is not None and out.keys_to_store == [key]
        manager.complete_store([key], [16], ctx, trigger=trigger)
        manager.on_request_finished(ctx)


def reuse_keys(manager: CPUOffloadingManager, keys: list[OffloadKey]) -> None:
    """Load ready keys in one finished request, recording a single access."""
    ctx = make_req_context("reuse")
    manager.prepare_load(keys, positions_for(keys), ctx)
    manager.complete_load(keys, ctx)
    manager.on_request_finished(ctx)


def verify_store_output(
    prepare_store_output: PrepareStoreOutput | None,
    expected_prepare_store_output: ExpectedPrepareStoreOutput,
):
    assert prepare_store_output is not None
    assert prepare_store_output.keys_to_store == to_keys(
        expected_prepare_store_output.keys_to_store
    )
    assert prepare_store_output.evicted_keys == to_keys(
        expected_prepare_store_output.evicted_keys
    )
    store_spec = prepare_store_output.store_spec
    assert isinstance(store_spec, CPULoadStoreSpec)
    expected_array = np.array(
        expected_prepare_store_output.store_chunk_ids, dtype=np.int64
    )
    assert np.array_equal(expected_array, store_spec.chunk_ids)


def verify_load_output(
    prepare_load_output: LoadStoreSpec, expected_prepare_load_output: list[int]
):
    assert isinstance(prepare_load_output, CPULoadStoreSpec)
    expected_array = np.array(expected_prepare_load_output, dtype=np.int64)
    assert np.array_equal(expected_array, prepare_load_output.chunk_ids)


def check_split_usage_stats(
    manager: CPUOffloadingManager,
    write: float,
    read: float,
    total: float,
    resident: float | None = None,
):
    stats = manager.get_stats()
    assert stats is not None
    reduced = flatten_stats(stats)
    assert reduced[CPUOffloadingMetrics.CPU_CACHE_WRITE_USAGE_PERC] == pytest.approx(
        write
    )
    assert reduced[CPUOffloadingMetrics.CPU_CACHE_READ_USAGE_PERC] == pytest.approx(
        read
    )
    assert reduced[CPUOffloadingMetrics.CPU_CACHE_USAGE_PERC] == pytest.approx(total)
    if resident is not None:
        assert reduced[CPUOffloadingMetrics.CPU_CACHE_RESIDENT_PERC] == pytest.approx(
            resident
        )


def verify_events(
    events: Iterable[OffloadingEvent],
    expected_stores: tuple[set[int], ...] = (),
    expected_evictions: tuple[set[int], ...] = (),
):
    stores: list[set[OffloadKey]] = []
    evictions: list[set[OffloadKey]] = []
    for event in events:
        assert event.medium == Medium.CPU
        if event.removed:
            evictions.append(set(event.keys))
        else:
            stores.append(set(event.keys))

    def to_key_sets(
        int_sets: tuple[set[int], ...],
    ) -> tuple[set[OffloadKey], ...]:
        return tuple([set(to_keys(list(int_set))) for int_set in int_sets])

    assert tuple(evictions) == to_key_sets(expected_evictions)
    assert tuple(stores) == to_key_sets(expected_stores)


def test_cpu_stored_event_carries_req_id_and_positions():
    manager = CPUOffloadingManager(
        num_chunks=2,
        enable_events=True,
    )
    keys = to_keys([1, 2])
    req_context = make_req_context("writer")
    positions = [16, 32]
    assert (
        manager.prepare_store(
            keys, positions, req_context, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    manager.complete_store(
        keys, positions, req_context, trigger=StoreTrigger.ON_COMPUTE
    )

    [event] = manager.take_events()
    assert event.req_id == "writer"
    assert event.positions == [16, 32]


def test_peer_write_event_without_positions():
    manager = CPUPrimaryTierOffloadingManager(
        num_chunks=1, mmap_region=None, enable_events=True
    )
    ctx = make_req_context("peer")
    keys = to_keys([3])
    assert manager.prepare_write(keys, {}, ctx) is not None
    manager.complete_write(keys, {}, ctx)

    [stored] = manager.take_events()
    assert stored.req_id == "peer"
    assert stored.positions == [None]


def test_store_completed_after_finish_keeps_its_positions():
    """A store that completes after its request finished still reports the
    positions it was transferred with."""
    manager = CPUOffloadingManager(num_chunks=2, enable_events=True)
    req_context = make_req_context("writer")
    keys = to_keys([1, 2])
    manager.prepare_store(keys, [16, 32], req_context, trigger=StoreTrigger.ON_COMPUTE)
    manager.on_request_finished(req_context)

    result = manager.on_step_end(
        StepEndContext(
            [
                CompletedTransfer(
                    keys, [16, 32], req_context, trigger=StoreTrigger.ON_COMPUTE
                )
            ]
        )
    )

    [event] = result.events
    assert event.positions == [16, 32]


def test_on_step_end_reports_the_stored_events_and_stats():
    manager = CPUOffloadingManager(num_chunks=2, enable_events=True)
    req_context = make_req_context("writer")
    keys = to_keys([1])
    manager.prepare_store(keys, [16], req_context, trigger=StoreTrigger.ON_COMPUTE)

    result = manager.on_step_end(
        StepEndContext(
            [
                CompletedTransfer(
                    keys, [16], req_context, trigger=StoreTrigger.ON_COMPUTE
                )
            ]
        )
    )

    assert manager.lookup([keys[0]], req_context)[0] == LookupResult.HIT
    [event] = result.events
    assert event.keys == keys
    assert not event.removed
    assert result.stats is not None
    assert not result.pending
    assert manager.on_step_end(StepEndContext()).events == []


@pytest.mark.parametrize("num_slots", [1, 2, 4])
def test_on_step_end_quarantines_a_fatal_store(num_slots):
    manager = CPUOffloadingManager(4, group_slot_layouts=slot_layouts({0: num_slots}))
    stored = to_keys([1])
    manager.prepare_store(stored, [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE)
    stored_chunk_id = manager._policy.get(stored[0]).chunk_id

    manager.on_step_end(
        StepEndContext(
            [
                CompletedTransfer(
                    stored,
                    [16],
                    _EMPTY_REQ_CTX,
                    trigger=StoreTrigger.ON_COMPUTE,
                    success=False,
                    fatal=True,
                )
            ]
        )
    )

    # The failed write left the index but its chunk stays out of the pool.
    assert manager.lookup([stored[0]], _EMPTY_REQ_CTX)[0] is LookupResult.MISS
    assert stored_chunk_id in manager._quarantined_chunk_ids
    assert stored_chunk_id not in manager._free_list
    assert manager.get_num_available_chunks() == 4 - num_slots
    assert len(manager._quarantined_chunk_ids) == num_slots
    stats = manager.get_stats()
    assert stats is not None
    assert flatten_stats(stats)[CPUOffloadingMetrics.CPU_CACHE_WRITE_USAGE_PERC] == 0
    replacement = manager.prepare_store(
        to_keys([2]), [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    if num_slots == 4:
        assert replacement is not None and not replacement.keys_to_store
    else:
        assert replacement is not None and replacement.keys_to_store == to_keys([2])
        assert isinstance(replacement.store_spec, CPULoadStoreSpec)
        ids = replacement.store_spec.rank_chunk_ids
        assert manager._quarantined_chunk_ids.isdisjoint(
            ids.flat if ids is not None else replacement.store_spec.block_ids
        )


def test_reset_cache_keeps_quarantined_chunks_out_of_the_pool():
    manager = make_cpu_manager(num_chunks=4)
    trigger = StoreTrigger.ON_COMPUTE
    fatal, stored = to_keys([1]), to_keys([2])
    manager.prepare_store(fatal + stored, [16, 32], _EMPTY_REQ_CTX, trigger=trigger)
    quarantined_chunk_id = manager._policy.get(fatal[0]).chunk_id
    manager.complete_store(stored, [32], _EMPTY_REQ_CTX, trigger=trigger)
    manager.quarantine_store(fatal)

    manager.reset_cache()

    assert manager.lookup([stored[0]], _EMPTY_REQ_CTX)[0] is LookupResult.MISS
    new_keys = to_keys([3, 4, 5])
    assert (
        manager.prepare_store(new_keys, [16, 32, 48], _EMPTY_REQ_CTX, trigger=trigger)
        is not None
    )
    chunk_ids = {manager._policy.get(key).chunk_id for key in new_keys}
    assert len(chunk_ids) == 3
    assert quarantined_chunk_id not in chunk_ids
    assert manager._get_num_free_chunks() == 0


def test_reset_cache_holds_flushed_chunks_until_flushed():
    manager = make_cpu_manager(num_chunks=4)
    trigger = StoreTrigger.ON_COMPUTE
    loaded, idle, storing = to_keys([1]), to_keys([2]), to_keys([3])
    initial = manager.prepare_store(
        loaded + idle + storing, [16, 32, 48], _EMPTY_REQ_CTX, trigger=trigger
    )
    assert initial is not None and isinstance(initial.store_spec, CPULoadStoreSpec)
    held_ids = {
        int(initial.store_spec.chunk_ids[0]),
        int(initial.store_spec.chunk_ids[2]),
    }
    manager.complete_store(loaded + idle, [16, 32], _EMPTY_REQ_CTX, trigger=trigger)
    manager.prepare_load(loaded, [16], _EMPTY_REQ_CTX)

    manager.reset_cache(loaded + storing, reset_id=1)
    assert all(
        r is LookupResult.MISS
        for r in manager.lookup(loaded + idle + storing, _EMPTY_REQ_CTX)
    )
    assert manager.get_num_available_chunks() == 2
    check_split_usage_stats(manager, write=0.0, read=0.0, total=0.0, resident=0.0)

    # New stores may allocate the 2 unheld chunks, but never the held ones.
    after_keys = to_keys([10, 11, 12])
    out = manager.prepare_store(
        after_keys, [16, 32, 48], _EMPTY_REQ_CTX, trigger=trigger
    )
    assert out is not None and isinstance(out.store_spec, CPULoadStoreSpec)
    assert out.keys_to_store == after_keys[:2]
    assert out.keys_to_retry == after_keys[2:]
    assert set(out.store_spec.chunk_ids.tolist()).isdisjoint(held_ids)
    check_split_usage_stats(manager, write=0.5, read=0.0, total=0.5, resident=0.5)

    # A second reset accumulates newly flushed chunks under its own reset_id.
    manager.reset_cache(out.keys_to_store, reset_id=2)
    assert manager.get_num_available_chunks() == 0

    # Once workers report each reset, its held chunks return (idempotently).
    manager.on_reset_flushed(reset_id=1)
    manager.on_reset_flushed(reset_id=1)
    assert manager.get_num_available_chunks() == 2
    manager.on_reset_flushed(reset_id=2)
    assert manager.get_num_available_chunks() == 4
    all_keys = to_keys([20, 21, 22, 23])
    refill = manager.prepare_store(
        all_keys, [16, 32, 48, 64], _EMPTY_REQ_CTX, trigger=trigger
    )
    assert refill is not None and isinstance(refill.store_spec, CPULoadStoreSpec)
    assert set(refill.store_spec.chunk_ids.tolist()) == {0, 1, 2, 3}


def test_reset_cache_fatal_flush_quarantines_only_fatal_keys():
    manager = make_cpu_manager(num_chunks=5)
    trigger = StoreTrigger.ON_COMPUTE
    pre_fatal, fatal_keys, loaded = to_keys([1]), to_keys([2]), to_keys([3])
    first = manager.prepare_store(
        pre_fatal + fatal_keys + loaded, [16, 32, 48], _EMPTY_REQ_CTX, trigger=trigger
    )
    assert first is not None and isinstance(first.store_spec, CPULoadStoreSpec)
    quarantined_ids = set(first.store_spec.chunk_ids[:2].tolist())
    loaded_id = int(first.store_spec.chunk_ids[2])
    manager.quarantine_store(pre_fatal)
    manager.complete_store(loaded, [48], _EMPTY_REQ_CTX, trigger=trigger)
    manager.prepare_load(loaded, [48], _EMPTY_REQ_CTX)

    manager.reset_cache(fatal_keys + loaded, reset_id=1)
    # An overlapping reset re-stores the same fatal key into a fresh chunk.
    re_store = manager.prepare_store(fatal_keys, [16], _EMPTY_REQ_CTX, trigger=trigger)
    assert re_store is not None and isinstance(re_store.store_spec, CPULoadStoreSpec)
    re_store_id = int(re_store.store_spec.chunk_ids[0])
    assert re_store_id not in quarantined_ids
    manager.reset_cache(fatal_keys, reset_id=2)

    # Flushing reset 1 quarantines only reset 1's fatal chunk; loaded returns
    # immediately while reset 2's same-key chunk stays reserved until reset 2.
    manager.on_reset_flushed(fatal_keys, reset_id=1)
    assert manager.get_num_available_chunks() == 2
    assert manager._quarantined_chunk_ids == quarantined_ids
    check_split_usage_stats(manager, write=0.0, read=0.0, total=0.0, resident=0.0)

    manager.on_reset_flushed(reset_id=2)
    assert manager.get_num_available_chunks() == 3
    assert manager._quarantined_chunk_ids == quarantined_ids

    # A later independent reset on the 3 healthy chunks returns all 3,
    # including the returned loaded and re-stored chunks.
    healthy = to_keys([5, 6, 7])
    out = manager.prepare_store(healthy, [16, 32, 48], _EMPTY_REQ_CTX, trigger=trigger)
    assert out is not None and isinstance(out.store_spec, CPULoadStoreSpec)
    healthy_ids = set(out.store_spec.chunk_ids.tolist())
    assert healthy_ids.isdisjoint(quarantined_ids)
    assert {loaded_id, re_store_id} <= healthy_ids

    manager.reset_cache(healthy)
    assert manager.get_num_available_chunks() == 0
    manager.on_reset_flushed()
    assert manager.get_num_available_chunks() == 3

    reused = manager.prepare_store(
        to_keys([8, 9, 10]), [16, 32, 48], _EMPTY_REQ_CTX, trigger=trigger
    )
    assert reused is not None and isinstance(reused.store_spec, CPULoadStoreSpec)
    assert set(reused.store_spec.chunk_ids.tolist()) == healthy_ids


def test_reset_cache_holds_invalidated_in_flight_chunks():
    manager = make_cpu_manager(num_chunks=2)
    trigger = StoreTrigger.ON_COMPUTE
    ctx = ReqContext(
        req_id="invalidate-me",
        kv_hints=KvHintsEnvelope(
            protocol_version="0.1",
            message_id="m1",
            actions=[KvHintAction("a1", "cpu.invalidate", "1.0", {"scope": "request"})],
        ),
    )
    key = to_keys([1])
    manager.on_new_request(ctx)
    first = manager.prepare_store(key, [16], ctx, trigger=trigger)
    assert first is not None and isinstance(first.store_spec, CPULoadStoreSpec)
    held_id = int(first.store_spec.chunk_ids[0])
    # Finishing while the store is in flight marks the chunk invalidated.
    manager.on_request_finished(ctx)
    assert manager.is_invalidated(key[0])

    manager.reset_cache(key)
    assert manager.get_num_available_chunks() == 1
    other = manager.prepare_store(to_keys([2]), [16], _EMPTY_REQ_CTX, trigger=trigger)
    assert other is not None and isinstance(other.store_spec, CPULoadStoreSpec)
    assert int(other.store_spec.chunk_ids[0]) != held_id

    manager.on_reset_flushed()
    assert manager.get_num_available_chunks() == 1


def test_reset_cache_holds_and_quarantines_multi_slot_chunks():
    manager = CPUOffloadingManager(
        4, "lru", group_slot_layouts=slot_layouts({0: 1, 1: 2})
    )
    trigger = StoreTrigger.ON_COMPUTE
    healthy_split = make_offload_key(b"healthy-split", 1)
    fatal_split = make_offload_key(b"fatal-split", 1)
    out = manager.prepare_store(
        [healthy_split, fatal_split], [16, 32], _EMPTY_REQ_CTX, trigger=trigger
    )
    assert out is not None and isinstance(out.store_spec, CPULoadStoreSpec)
    assert out.store_spec.rank_chunk_ids is not None
    healthy_slots = set(out.store_spec.rank_chunk_ids[:, 0].tolist())
    fatal_slots = set(out.store_spec.rank_chunk_ids[:, 1].tolist())
    assert len(healthy_slots) == 2 and len(fatal_slots) == 2
    assert healthy_slots.isdisjoint(fatal_slots)

    manager.reset_cache([healthy_split, fatal_split], reset_id=1)
    assert manager.get_num_available_chunks() == 0
    check_split_usage_stats(manager, write=0.0, read=0.0, total=0.0, resident=0.0)

    manager.on_reset_flushed([fatal_split], reset_id=1)
    assert manager.get_num_available_chunks() == 2
    assert manager._quarantined_chunk_ids == fatal_slots
    check_split_usage_stats(manager, write=0.0, read=0.0, total=0.0, resident=0.0)

    reused = manager.prepare_store(
        [make_offload_key(b"after-reset", 1)], [16], _EMPTY_REQ_CTX, trigger=trigger
    )
    assert reused is not None and isinstance(reused.store_spec, CPULoadStoreSpec)
    assert reused.store_spec.rank_chunk_ids is not None
    assert set(reused.store_spec.rank_chunk_ids[:, 0].tolist()) == healthy_slots


def test_on_step_end_completes_loads_and_failed_stores():
    manager = make_cpu_manager(num_chunks=4)
    loaded, failed = to_keys([1]), to_keys([2])
    manager.prepare_store(loaded, [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE)
    manager.complete_store(
        loaded, [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    manager.prepare_load(loaded, [16], _EMPTY_REQ_CTX)
    manager.prepare_store(failed, [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE)
    check_split_usage_stats(manager, write=0.25, read=0.25, total=0.5)

    manager.on_step_end(
        StepEndContext(
            [
                CompletedTransfer(loaded, [16], _EMPTY_REQ_CTX, trigger=None),
                CompletedTransfer(
                    failed,
                    [16],
                    _EMPTY_REQ_CTX,
                    trigger=StoreTrigger.ON_COMPUTE,
                    success=False,
                ),
            ]
        )
    )

    check_split_usage_stats(manager, write=0.0, read=0.0, total=0.0)
    assert manager.lookup([failed[0]], _EMPTY_REQ_CTX)[0] is LookupResult.MISS


def test_cpu_eviction_removed_precedes_stored():
    """An eviction is announced before the store that reuses its capacity."""
    manager = make_cpu_manager(num_chunks=2, enable_events=True)

    manager.prepare_store(
        to_keys([1, 2]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    manager.complete_store(
        to_keys([1, 2]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    list(manager.take_events())

    manager.prepare_store(
        to_keys([3]), [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    manager.complete_store(
        to_keys([3]), [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )

    events = list(manager.take_events())
    removed_idx = [i for i, event in enumerate(events) if event.removed]
    stored_idx = [i for i, event in enumerate(events) if not event.removed]
    assert removed_idx and stored_idx, events
    assert max(removed_idx) < min(stored_idx)
    assert all(event.medium == manager.medium for event in events)


@pytest.mark.parametrize("eviction_policy", ["lru", "arc"])
def test_already_stored_chunk_not_evicted_during_prepare_store(eviction_policy):
    """Regression test: a chunk that is already stored must not be evicted
    by prepare_store() when it needs to make room for new chunks.
    Applies to both lru and arc policies.

    Scenario:
        - Store chunks [1, 2] and complete.
        - Reusing [1] makes chunk 2 the LRU candidate.
        - prepare_store([2, 3, 4, 5]):
            * chunk 2 is filtered out as "already stored"
            * but without the fix, chunk 2 would be evicted as the LRU
              candidate to make room for [3, 4, 5]
        - After complete_store([2, 3, 4, 5]), chunk 2 must still be present.
    """
    manager = make_cpu_manager(
        num_chunks=4,
        cache_policy=eviction_policy,
        enable_events=True,
    )

    # store [1, 2] and complete
    manager.prepare_store(
        to_keys([1, 2]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    manager.complete_store(
        to_keys([1, 2]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )

    # reuse [1] to make chunk 2 the LRU candidate
    reuse_keys(manager, to_keys([1]))

    # prepare_store([2, 3, 4, 5]):
    #   - chunk 2 is already stored -> filtered out of keys_to_store
    #   - chunk 2 must NOT be evicted even though it is the LRU candidate
    #   - chunk 1 (ID 0) is evicted instead; new chunks [3,4,5] get IDs 2,3,0
    prepare_store_output = manager.prepare_store(
        to_keys([2, 3, 4, 5]),
        [32, 48, 64, 80],
        _EMPTY_REQ_CTX,
        trigger=StoreTrigger.ON_COMPUTE,
    )
    verify_store_output(
        prepare_store_output,
        ExpectedPrepareStoreOutput(
            keys_to_store=[3, 4, 5],
            store_chunk_ids=[2, 3, 0],
            evicted_keys=[1],  # chunk 1 evicted, not chunk 2
        ),
    )

    # complete_store must not silently drop chunk 2
    manager.complete_store(
        to_keys([2, 3, 4, 5]),
        [32, 48, 64, 80],
        _EMPTY_REQ_CTX,
        trigger=StoreTrigger.ON_COMPUTE,
    )

    # chunk 2 must still be present in the cache
    assert manager.lookup([to_key(2)], _EMPTY_REQ_CTX)[0] is LookupResult.HIT


@pytest.mark.parametrize("num_slots", [1, 2])
def test_drain_store_does_not_evict_the_requests_own_prefix(num_slots):
    """A drain extends the request's stored prefix, so it must not evict that
    prefix to make room: without it the stored suffix cannot be hit. It stores
    what fits and retries the rest."""
    manager = CPUOffloadingManager(
        3 * num_slots, "lru", group_slot_layouts=slot_layouts({0: num_slots})
    )
    ctx = make_req_context("drain")

    manager.prepare_store(
        to_keys([1, 2]), [16, 32], ctx, trigger=StoreTrigger.ON_COMPUTE, drain=True
    )
    manager.complete_store(
        to_keys([1, 2]), [16, 32], ctx, trigger=StoreTrigger.ON_COMPUTE
    )

    # One chunk is free, and the only evictable chunks are this request's own
    # prefix.
    output = manager.prepare_store(
        to_keys([3, 4]), [48, 64], ctx, trigger=StoreTrigger.ON_COMPUTE, drain=True
    )
    assert output is not None
    assert output.keys_to_store == to_keys([3])
    assert output.keys_to_retry == to_keys([4])
    assert output.evicted_keys == []
    manager.complete_store(to_keys([3]), [48], ctx, trigger=StoreTrigger.ON_COMPUTE)
    assert manager.lookup([to_key(1)], ctx)[0] is LookupResult.HIT
    assert manager.lookup([to_key(2)], ctx)[0] is LookupResult.HIT

    # Outside a drain, chunk 3 is offered so chunk 2 is the last eligible key.
    output = manager.prepare_store(
        to_keys([3, 4]), [48, 64], ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    assert output is not None
    assert output.evicted_keys == to_keys([2])
    assert manager.lookup([to_key(2)], ctx)[0] is LookupResult.MISS


@pytest.mark.parametrize("num_slots,spare_slots", [(1, 0), (3, 2)])
@pytest.mark.parametrize("cache_policy", ["lru", "arc"])
def test_store_keeps_the_requests_own_prefix(cache_policy, num_slots, spare_slots):
    """With keep_request_prefix, a request larger than the cache evicts what
    other requests stored, but not its own leading chunks. The chunks after them
    can't be hit, so they are neither stored nor offered again."""
    manager = CPUOffloadingManager(
        4 * num_slots + spare_slots,
        cache_policy,
        group_slot_layouts=slot_layouts({0: num_slots}),
        keep_request_prefix=True,
    )
    store_independent_keys(manager, to_keys([9]))

    ctx = make_req_context("large")
    for chunks, stored, evicted in (
        ([1, 2], [1, 2], []),
        ([3, 4, 5], [3, 4], [9]),
        ([6, 7], [], []),
    ):
        positions = [16 * chunk for chunk in chunks]
        output = manager.prepare_store(
            to_keys(chunks), positions, ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        assert output is not None
        assert output.keys_to_store == to_keys(stored)
        assert output.evicted_keys == to_keys(evicted)
        assert output.keys_to_retry == []
        manager.complete_store(
            to_keys(stored), positions, ctx, trigger=StoreTrigger.ON_COMPUTE
        )

    prefix = to_keys([1, 2, 3, 4])
    assert manager.lookup(prefix, ctx) == [LookupResult.HIT] * 4


@pytest.mark.parametrize("cache_policy", ["lru", "arc"])
@pytest.mark.parametrize("window_group", [0, 1])
def test_store_keeps_the_requests_own_window(cache_policy, window_group):
    """A hit on a hybrid model also needs the last window or Mamba state, which
    the request would give up first."""
    manager = CPUOffloadingManager(3, cache_policy, keep_request_prefix=True)
    ctx, trigger = make_req_context("large"), StoreTrigger.ON_COMPUTE
    first, second, third = (
        make_offload_key(chunk, 1 - window_group) for chunk in (b"1", b"2", b"3")
    )
    keys = [first, second, make_offload_key(b"2", window_group)]
    positions = [16, 32, 32]
    manager.prepare_store(keys, positions, ctx, trigger=trigger)
    manager.complete_store(keys, positions, ctx, trigger=trigger)

    output = manager.prepare_store([third], [48], ctx, trigger=trigger)
    assert output is not None
    assert (output.keys_to_store, output.evicted_keys) == ([], [])
    assert manager.lookup(keys, ctx) == [LookupResult.HIT] * 3


def test_store_ends_before_it_evicts_reused_chunks_with_arc():
    """ARC gives up a request's own recent chunks before chunks that others have
    reused. A store that ends there keeps both."""
    manager = CPUOffloadingManager(3, "arc", keep_request_prefix=True)
    store_independent_keys(manager, to_keys([9]))
    reuse_keys(manager, to_keys([9]))

    ctx, trigger = make_req_context("large"), StoreTrigger.ON_COMPUTE
    manager.prepare_store(to_keys([1, 2]), [16, 32], ctx, trigger=trigger)
    manager.complete_store(to_keys([1, 2]), [16, 32], ctx, trigger=trigger)
    output = manager.prepare_store(to_keys([3]), [48], ctx, trigger=trigger)
    assert output is not None
    assert (output.keys_to_store, output.keys_to_retry) == ([], [])
    assert manager.lookup(to_keys([1, 2, 9]), ctx) == [LookupResult.HIT] * 3


@pytest.mark.parametrize("cache_policy", ["lru", "arc"])
def test_store_passes_its_own_chunks_of_the_same_offer(cache_policy):
    """An offer can hold chunks that the request has stored before. They are not
    evicted for it, so the store goes on with the chunks of other requests."""
    manager = CPUOffloadingManager(3, cache_policy, keep_request_prefix=True)
    ctx, trigger = make_req_context("large"), StoreTrigger.ON_COMPUTE
    manager.prepare_store(to_keys([1]), [16], ctx, trigger=trigger)
    manager.complete_store(to_keys([1]), [16], ctx, trigger=trigger)
    store_independent_keys(manager, to_keys([9]))

    output = manager.prepare_store(
        to_keys([1, 2, 3]), [16, 32, 48], ctx, trigger=trigger
    )
    assert output is not None
    assert output.keys_to_store == to_keys([2, 3])
    assert output.evicted_keys == to_keys([9])


def test_store_is_retried_while_another_request_stores():
    """With keep_request_prefix, a store that is cut because of another
    request's transfer is offered again, as that room comes back."""
    manager = CPUOffloadingManager(3, "lru", keep_request_prefix=True)
    other, ctx = make_req_context("other"), make_req_context("large")
    trigger = StoreTrigger.ON_COMPUTE
    manager.prepare_store(to_keys([9]), [16], other, trigger=trigger)

    output = manager.prepare_store(
        to_keys([1, 2, 3]), [16, 32, 48], ctx, trigger=trigger
    )
    assert output is not None
    assert output.keys_to_store == to_keys([1, 2])
    assert output.keys_to_retry == to_keys([3])

    manager.complete_store(to_keys([9]), [16], other, trigger=trigger)
    output = manager.prepare_store(to_keys([3]), [48], ctx, trigger=trigger)
    assert output is not None
    assert output.keys_to_store == to_keys([3])
    assert output.evicted_keys == to_keys([9])


def test_preempted_request_stores_again():
    """A request whose stores have ended starts again after a preemption, as its
    next run offers the whole prefix and there may be room by then."""
    manager = CPUOffloadingManager(2, "lru", keep_request_prefix=True)
    store_independent_keys(manager, to_keys([9]))
    reader, ctx = make_req_context("reader"), make_req_context("large")
    trigger = StoreTrigger.ON_COMPUTE
    # A load pins chunk 9, so chunk 2 could only replace chunk 1.
    manager.prepare_load(to_keys([9]), [16], reader)
    manager.prepare_store(to_keys([1]), [16], ctx, trigger=trigger)
    manager.complete_store(to_keys([1]), [16], ctx, trigger=trigger)
    output = manager.prepare_store(to_keys([2]), [32], ctx, trigger=trigger)
    assert output is not None
    assert (output.keys_to_store, output.keys_to_retry) == ([], [])
    manager.complete_load(to_keys([9]), reader)
    output = manager.prepare_store(to_keys([3]), [48], ctx, trigger=trigger)
    assert output is not None and output.keys_to_store == []

    manager.on_schedule_end(
        ScheduleEndContext(
            new_req_ids=(), preempted_req_ids=("large",), live_plan_req_ids=set()
        )
    )
    output = manager.prepare_store(to_keys([1, 2]), [16, 32], ctx, trigger=trigger)
    assert output is not None
    assert output.keys_to_store == to_keys([2])
    assert output.evicted_keys == to_keys([9])


@pytest.mark.parametrize("cache_policy", ["lru", "arc"])
@pytest.mark.parametrize("num_slots,fits", [(3, False), (4, True)])
def test_store_evicts_only_what_it_can_use(cache_policy, num_slots, fits):
    """A chunk of another request stays if evicting it leaves too little room
    for the next chunk, which takes two slots here."""
    manager = CPUOffloadingManager(
        num_slots,
        cache_policy,
        group_slot_layouts=slot_layouts({0: 1, 1: 2}),
        keep_request_prefix=True,
    )
    store_independent_keys(manager, to_keys([9]))
    ctx, trigger = make_req_context("large"), StoreTrigger.ON_COMPUTE
    first, second = make_offload_key(b"1", 1), make_offload_key(b"2", 1)
    manager.prepare_store([first], [16], ctx, trigger=trigger)
    manager.complete_store([first], [16], ctx, trigger=trigger)

    output = manager.prepare_store([second], [32], ctx, trigger=trigger)
    assert output is not None
    assert output.keys_to_store == ([second] if fits else [])
    assert output.evicted_keys == (to_keys([9]) if fits else [])


@pytest.mark.parametrize("cache_policy", ["lru", "arc"])
def test_num_evictable_before_follows_evict(cache_policy):
    """num_evictable_before() counts the chunks that evict() takes ahead of the
    given ones, for chunks of finished, reused and running requests."""
    manager = make_cpu_manager(num_chunks=9, cache_policy=cache_policy)
    store_independent_keys(manager, to_keys([1, 2, 3]))
    reuse_keys(manager, to_keys([2]))
    for req_id, chunks in (("a", [4, 5, 6]), ("b", [7, 8])):
        keys, ctx = to_keys(chunks), make_req_context(req_id)
        positions, trigger = positions_for(keys), StoreTrigger.ON_COMPUTE
        manager.prepare_store(keys, positions, ctx, trigger=trigger)
        manager.complete_store(keys, positions, ctx, trigger=trigger)

    policy, protected = manager._policy, {to_key(3)}
    evicted = [key for key, _ in copy.deepcopy(policy).evict(7, protected) or []]
    assert len(evicted) == 7
    for end in range(8):
        assert policy.num_evictable_before(evicted[end:], 9, protected) == end


@pytest.mark.parametrize("reused_by", ["prepare_load", "prepare_store"])
def test_drain_store_does_not_evict_the_requests_reused_prefix(reused_by: str):
    """A drained request's prefix may be chunks it reused from the cache, by
    loading them or by offering chunks another request stored, as well as
    chunks it stored. The drain keeps both, but not another request's reused
    chunk, and retries what does not fit."""
    manager = make_cpu_manager(num_chunks=5, cache_policy="lru")
    for req_id, stored in (("writer", [1, 2]), ("other", [9])):
        writer = make_req_context(req_id)
        positions = positions_for(stored)
        manager.prepare_store(
            to_keys(stored), positions, writer, trigger=StoreTrigger.ON_COMPUTE
        )
        manager.complete_store(
            to_keys(stored), positions, writer, trigger=StoreTrigger.ON_COMPUTE
        )
        manager.on_request_finished(writer)
    # A live request reuses chunk 9; that does not protect it from this drain.
    reader = make_req_context("reader")
    manager.prepare_load(to_keys([9]), [16], reader)
    manager.complete_load(to_keys([9]), reader)

    # The request reuses chunks 1 and 2, then stores chunk 3 itself.
    ctx = make_req_context("drain")
    if reused_by == "prepare_load":
        manager.prepare_load(to_keys([1, 2]), [16, 32], ctx)
        manager.complete_load(to_keys([1, 2]), ctx)
    else:
        output = manager.prepare_store(
            to_keys([1, 2]), [16, 32], ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        assert output is not None
        assert output.keys_to_store == []
    manager.prepare_store(to_keys([3]), [48], ctx, trigger=StoreTrigger.ON_COMPUTE)
    manager.complete_store(to_keys([3]), [48], ctx, trigger=StoreTrigger.ON_COMPUTE)

    # One chunk is free and four are evictable, but only chunk 9 is not the
    # request's prefix, so two of the three offered chunks fit.
    output = manager.prepare_store(
        to_keys([4, 5, 6]),
        [64, 80, 96],
        ctx,
        trigger=StoreTrigger.ON_COMPUTE,
        drain=True,
    )
    assert output is not None
    assert output.keys_to_store == to_keys([4, 5])
    assert output.keys_to_retry == to_keys([6])
    assert output.evicted_keys == to_keys([9])
    manager.complete_store(
        to_keys([4, 5]), [64, 80], ctx, trigger=StoreTrigger.ON_COMPUTE
    )

    # Nothing is free and every evictable chunk is the request's prefix.
    # Re-offer the stored suffix so only the reused prefix can make room.
    suffix = to_keys([3, 4, 5, 6])
    positions = [48, 64, 80, 96]
    output = manager.prepare_store(
        suffix, positions, ctx, trigger=StoreTrigger.ON_COMPUTE, drain=True
    )
    assert output is not None
    assert output.keys_to_store == []
    assert output.keys_to_retry == to_keys([6])
    assert output.evicted_keys == []
    for key in to_keys([1, 2, 3, 4, 5]):
        assert manager.lookup([key], ctx)[0] is LookupResult.HIT

    # Outside a drain the same store may evict the reused prefix.
    output = manager.prepare_store(
        suffix, positions, ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    assert output is not None
    assert output.keys_to_store == to_keys([6])
    assert output.evicted_keys == to_keys([2])
    assert manager.lookup([to_key(2)], ctx)[0] is LookupResult.MISS


@pytest.mark.parametrize("eviction_policy", ["lru", "arc"])
def test_drain_keeps_prefix_pending_during_store_offer(eviction_policy: str):
    manager = make_cpu_manager(num_chunks=2, cache_policy=eviction_policy)
    prefix, suffix, other = to_keys([1, 2, 9])
    writer = make_req_context("writer")
    unrelated = make_req_context("other")
    ctx = make_req_context("drain")
    trigger = StoreTrigger.ON_COMPUTE
    manager.prepare_store([prefix], [16], writer, trigger=trigger)
    manager.prepare_store([other], [16], unrelated, trigger=trigger)

    offer = manager.prepare_store([prefix, suffix], [16, 32], ctx, trigger=trigger)
    assert offer is not None and offer.keys_to_retry == [suffix]
    manager.complete_store([prefix], [16], writer, trigger=trigger)
    manager.complete_store([other], [16], unrelated, trigger=trigger)

    drain = manager.prepare_store(
        offer.keys_to_retry, [32], ctx, trigger=trigger, drain=True
    )
    assert drain is not None and drain.evicted_keys == [other]
    manager.complete_store(drain.keys_to_store, [32], ctx, trigger=trigger)
    assert manager.lookup([prefix], ctx)[0] is LookupResult.HIT
    assert manager.lookup([suffix], ctx)[0] is LookupResult.HIT


def test_commit_hits_refuses_a_missing_key_and_reports_host():
    """The CPU manager refuses a set with a missing key and reports every
    committed key as a host hit."""
    manager = make_cpu_manager()
    stored, missing = to_keys([1, 2])
    manager.prepare_store(
        [stored], [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    manager.complete_store(
        [stored], [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )

    assert manager.commit_hits([stored], [16], _EMPTY_REQ_CTX).sources == {
        stored: CacheHitSource.HOST
    }
    assert manager.commit_hits([stored, missing], [16, 32], _EMPTY_REQ_CTX) is None
    assert manager.commit_hits([], (), _EMPTY_REQ_CTX) is None


def test_commit_hits_is_readable_once_every_store_completes():
    manager = make_cpu_manager()
    keys = to_keys([1, 2])
    trigger = StoreTrigger.ON_COMPUTE
    positions = positions_for(keys)
    manager.prepare_store(keys, positions, _EMPTY_REQ_CTX, trigger=trigger)
    manager.complete_store(keys[:1], positions[:1], _EMPTY_REQ_CTX, trigger=trigger)
    pending = manager.commit_hits(keys, positions, _EMPTY_REQ_CTX)
    assert pending is not None and not pending.readable

    manager.complete_store(keys[1:], positions[1:], _EMPTY_REQ_CTX, trigger=trigger)
    committed = manager.commit_hits(keys, positions, _EMPTY_REQ_CTX)
    assert committed is not None and committed.readable


def _store_ready(manager: CPUOffloadingManager, keys: list[OffloadKey]) -> None:
    positions = positions_for(keys)
    manager.prepare_store(
        keys, positions, _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    manager.complete_store(
        keys, positions, _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )


def _end_schedule(manager: CPUOffloadingManager, *live_req_ids: str) -> None:
    manager.on_schedule_end(
        ScheduleEndContext(
            new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=set(live_req_ids)
        )
    )


def test_commit_pin_keeps_a_chunk_through_store_pressure():
    """A store that needs room between the commit and prepare_load evicts
    around the committed chunk, which is otherwise the LRU victim."""
    manager = make_cpu_manager(num_chunks=4)
    committed = to_key(1)
    _store_ready(manager, to_keys([1, 2]))
    ctx = make_req_context("reader")
    committed_hits = manager.commit_hits([committed], [16], ctx)
    assert committed_hits is not None
    assert committed_hits.sources == {committed: CacheHitSource.HOST}

    output = manager.prepare_store(
        to_keys([2, 3, 4, 5]),
        [32, 48, 64, 80],
        _EMPTY_REQ_CTX,
        trigger=StoreTrigger.ON_COMPUTE,
    )

    assert output is not None
    assert committed not in output.evicted_keys
    verify_load_output(manager.prepare_load([committed], [16], ctx), [0])


def _load(manager: CPUOffloadingManager, ctx: ReqContext) -> None:
    manager.prepare_load([to_key(1)], [16], ctx)
    manager.complete_load([to_key(1)], ctx)


def _reset_and_store_again(manager: CPUOffloadingManager, ctx: ReqContext) -> None:
    manager.reset_cache()
    _store_ready(manager, [to_key(1)])


@pytest.mark.parametrize(
    "end_plan",
    [
        pytest.param(_load, id="load"),
        pytest.param(lambda manager, ctx: _end_schedule(manager), id="unscheduled"),
        pytest.param(
            lambda manager, ctx: manager.on_request_finished(ctx), id="finished"
        ),
        pytest.param(
            lambda manager, ctx: manager.commit_hits([], (), ctx), id="empty_commit"
        ),
        pytest.param(
            lambda manager, ctx: manager.commit_hits(to_keys([1, 9]), [16, 32], ctx),
            id="refused_commit",
        ),
        pytest.param(_reset_and_store_again, id="reset"),
    ],
)
def test_commit_pins_last_until_the_plan_ends(end_plan):
    """A commit pins its ready chunks and a live plan keeps them past the end
    of the step; each way the plan ends releases every pin once."""
    manager = make_cpu_manager()
    key = to_key(1)
    _store_ready(manager, [key])
    ctx = make_req_context("reader")
    available = manager.get_num_available_chunks()

    assert manager.commit_hits([key], [16], ctx) is not None
    _end_schedule(manager, ctx.req_id)
    assert manager.is_evictable(key) is False
    assert manager.get_num_available_chunks() == available - 1

    end_plan(manager, ctx)
    assert manager.is_evictable(key) is True
    assert manager.get_num_available_chunks() == available

    # A pin left behind would be released again here, from a chunk that holds
    # no reference.
    _end_schedule(manager)
    assert manager.is_evictable(key) is True


@pytest.mark.parametrize("policy", ["lru", "arc"])
def test_commit_builds_no_load_spec(policy):
    """`specs` pins that a commit builds no spec."""

    class CountingManager(CPUOffloadingManager):
        specs = 0

        def _get_load_store_spec(self, keys, chunks):
            self.specs += 1
            return super()._get_load_store_spec(keys, chunks)

    manager = CountingManager(num_chunks=4, cache_policy=policy)
    keys = to_keys([1, 2])
    _store_ready(manager, keys)
    before = manager.specs
    assert manager.commit_hits(keys, [16, 32], make_req_context("reader")) is not None
    assert not any(manager.is_evictable(key) for key in keys)
    assert manager.specs == before


def test_commit_pins_follow_a_repeat_commit():
    """A repeat commit releases the keys it drops and pins a kept key once; a
    chunk still being stored is pinned by the first commit after it lands."""
    manager = make_cpu_manager()
    kept, dropped, pending = to_keys([1, 2, 3])
    _store_ready(manager, [kept, dropped])
    manager.prepare_store(
        [pending], [48], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    ctx = make_req_context("reader")

    assert manager.commit_hits([kept, dropped], [16, 32], ctx) is not None
    assert manager.commit_hits([kept, pending], [16, 32], ctx) is not None
    assert manager.is_evictable(kept) is False
    assert manager.is_evictable(dropped) is True

    manager.complete_store(
        [pending], [48], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    assert manager.is_evictable(pending) is True
    assert manager.commit_hits([kept, pending], [16, 32], ctx) is not None
    assert manager.is_evictable(pending) is False

    manager.on_request_finished(ctx)
    assert manager.is_evictable(kept) is True
    assert manager.is_evictable(pending) is True


def test_filter_reused_manager_reports_stores_skipped_counter():
    manager = make_cpu_manager(
        num_chunks=4,
        cache_policy="lru",
        store_threshold=2,
    )

    prepare_store_output = manager.prepare_store(
        to_keys([1, 2, 3]),
        [16, 32, 48],
        _EMPTY_REQ_CTX,
        trigger=StoreTrigger.ON_COMPUTE,
    )

    verify_store_output(
        prepare_store_output,
        ExpectedPrepareStoreOutput(
            keys_to_store=[],
            store_chunk_ids=[],
            evicted_keys=[],
        ),
    )
    stats = manager.get_stats()
    assert stats is not None
    assert flatten_stats(stats)[CPUOffloadingMetrics.STORES_SKIPPED] == 3
    stats = manager.get_stats()
    assert stats is not None
    assert flatten_stats(stats)[CPUOffloadingMetrics.STORES_SKIPPED] == 0


def test_cpu_manager_reports_no_config_info_without_info():
    """A caller that passes no info keeps the empty default.

    The scheduler still sends an info payload, so the metric appears with the
    engine labels alone. Tests in tests/v1/kv_offload/test_factory.py cover the
    published labels, because a real spec supplies the info.
    """
    manager = make_cpu_manager(num_chunks=4)

    assert manager.config_info() == [{}]


def test_cpu_manager_reports_cache_usage_gauge():
    def check_usage_stats(manager: CPUOffloadingManager, value: float):
        stats = manager.get_stats()
        assert stats is not None
        assert flatten_stats(stats)[
            CPUOffloadingMetrics.CPU_CACHE_USAGE_PERC
        ] == pytest.approx(value)

    # Zero-capacity manager always reports 0.0
    manager = make_cpu_manager(num_chunks=0)
    check_usage_stats(manager, 0.0)

    # Empty manager (4 chunks, none allocated): usage = 0.0
    manager = make_cpu_manager(num_chunks=4)
    check_usage_stats(manager, 0.0)

    # After allocating 2 of 4 chunks: usage = 0.5
    manager.prepare_store(
        to_keys([1, 2]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    check_usage_stats(manager, 0.5)

    # After filling all 4 chunks: usage = 1.0
    manager.prepare_store(
        to_keys([3, 4]), [48, 64], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    check_usage_stats(manager, 1.0)

    # After completing store, the chunks become evictable as not actively used
    # and usage drops.
    manager.complete_store(
        to_keys([1, 2]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    check_usage_stats(manager, 0.5)

    # After completing store, the chunks become evictable as not actively used
    # and usage drops.
    manager.complete_store(
        to_keys([3, 4]), [48, 64], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    check_usage_stats(manager, 0.0)


def test_cpu_manager_reports_allocation_size_histogram():
    manager = make_cpu_manager(num_chunks=4, cache_policy="lru")

    manager.prepare_store(
        to_keys([1, 2]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    manager.complete_store(
        to_keys([1, 2]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    manager.prepare_store(
        to_keys([1, 2, 3]),
        [16, 32, 48],
        _EMPTY_REQ_CTX,
        trigger=StoreTrigger.ON_COMPUTE,
    )

    stats = manager.get_stats()

    assert stats is not None
    reduced = flatten_stats(stats)
    assert reduced[f"{CPUOffloadingMetrics.CPU_ALLOCATION_SIZE}_count"] == 2
    assert reduced[f"{CPUOffloadingMetrics.CPU_ALLOCATION_SIZE}_sum"] == 3

    # The cache-usage gauge is always reported, so get_stats() never returns
    # None, but the histogram has nothing new once its samples are consumed.
    second_stats = manager.get_stats()
    assert second_stats is not None
    assert f"{CPUOffloadingMetrics.CPU_ALLOCATION_SIZE}_count" not in (
        flatten_stats(second_stats)
    )


def test_cpu_manager_reports_chunk_eviction_metrics(monkeypatch):
    clock = 10.0
    monkeypatch.setattr(manager_module, "monotonic", lambda: clock)
    manager = make_cpu_manager(num_chunks=1)
    trigger = StoreTrigger.ON_COMPUTE
    offer = partial(manager.prepare_store, trigger=trigger)

    def store(key: int, success: bool = True) -> None:
        keys = to_keys([key])
        assert offer(keys, [16], _EMPTY_REQ_CTX)
        manager.complete_store(
            keys, [16], _EMPTY_REQ_CTX, trigger=trigger, success=success
        )

    # Chunk 1 is never demanded.
    store(1)
    clock = 30.0
    store(2)
    # Chunk 2 is loaded; an earlier peer demand does not move its last demand
    # back, and offering it is not a demand.
    clock = 40.0
    reuse_keys(manager, to_keys([2]))
    manager.on_demand(to_keys([2]), 35.0)
    clock = 45.0
    offer(to_keys([2]), [16], _EMPTY_REQ_CTX)
    clock = 100.0
    store(3)
    # A failed store evicts chunk 3 and is not an eviction itself.
    clock = 150.0
    store(4, success=False)
    # The same key in the same slot starts unused; a demand that predates it,
    # or names a key that is gone, is skipped.
    store(3)
    manager.on_demand(to_keys([3, 1]), 120.0)
    clock = 180.0
    store(5)
    manager.reset_cache()

    stats = manager.get_stats()
    assert stats is not None
    values = stats.data["data"]
    assert values[CPUOffloadingMetrics.CPU_CHUNK_LIFETIME] == {
        ("eviction",): [20, 70, 50, 30]
    }
    assert values[CPUOffloadingMetrics.CPU_CHUNK_IDLE_BEFORE_EVICT][()] == [60]
    assert values[CPUOffloadingMetrics.CPU_CHUNK_TIME_TO_FIRST_DEMAND][()] == [10]
    assert values[CPUOffloadingMetrics.CPU_CHUNK_EVICTIONS] == {
        ("false",): 3,
        ("true",): 1,
    }


@pytest.mark.parametrize("num_slots", [1, 2])
def test_eviction_batch_counts_used_and_unused_slots(monkeypatch, num_slots):
    clock = 10.0
    monkeypatch.setattr(manager_module, "monotonic", lambda: clock)
    manager = CPUOffloadingManager(
        5 * num_slots, group_slot_layouts=slot_layouts({0: num_slots})
    )
    _store_ready(manager, to_keys([1, 2, 3, 4, 5]))
    clock = 20.0
    reuse_keys(manager, to_keys([2, 4]))
    clock = 50.0
    _store_ready(manager, to_keys([6, 7, 8, 9, 10]))

    stats = manager.get_stats()
    assert stats is not None
    values = stats.data["data"]
    assert values[CPUOffloadingMetrics.CPU_CHUNK_LIFETIME][("eviction",)] == [40] * 5
    assert values[CPUOffloadingMetrics.CPU_CHUNK_IDLE_BEFORE_EVICT][()] == [30] * 2
    assert values[CPUOffloadingMetrics.CPU_CHUNK_EVICTIONS] == {
        ("false",): 3 * num_slots,
        ("true",): 2 * num_slots,
    }


def test_mixed_cpu_eviction_metric_counts_physical_slots():
    manager = CPUOffloadingManager(5, group_slot_layouts=slot_layouts({0: 1, 1: 4}))
    trigger = StoreTrigger.ON_COMPUTE
    replica = make_offload_key(b"replica", 0)
    split = make_offload_key(b"split", 1)
    replacement = make_offload_key(b"replacement", 1)
    first = [replica, split]
    assert manager.prepare_store(first, [16, 16], _EMPTY_REQ_CTX, trigger=trigger)
    manager.complete_store(first, [16, 16], _EMPTY_REQ_CTX, trigger=trigger)
    assert manager.prepare_store([replacement], [32], _EMPTY_REQ_CTX, trigger=trigger)

    stats = manager.get_stats()

    assert stats is not None
    assert stats.data["data"][CPUOffloadingMetrics.CPU_CHUNK_EVICTIONS] == {
        ("false",): 5
    }


def test_cpu_manager_reports_allocation_size_on_allocation_failure(monkeypatch):
    manager = make_cpu_manager(num_chunks=4, cache_policy="lru")

    def fail_allocate_chunks(keys):
        raise RuntimeError("allocation failed")

    monkeypatch.setattr(manager, "_allocate_chunks", fail_allocate_chunks)

    with pytest.raises(RuntimeError, match="allocation failed"):
        manager.prepare_store(
            to_keys([1, 2, 3]),
            [16, 32, 48],
            _EMPTY_REQ_CTX,
            trigger=StoreTrigger.ON_COMPUTE,
        )

    stats = manager.get_stats()

    assert stats is not None
    reduced = flatten_stats(stats)
    assert reduced[f"{CPUOffloadingMetrics.CPU_ALLOCATION_SIZE}_count"] == 1
    assert reduced[f"{CPUOffloadingMetrics.CPU_ALLOCATION_SIZE}_sum"] == 3


def nothing_stored(output: PrepareStoreOutput | None) -> bool:
    """Whether the manager had no room for any new key of a store offer."""
    return (
        output is not None and not output.keys_to_store and bool(output.keys_to_retry)
    )


def test_cpu_manager_reports_allocation_size_of_a_trimmed_store():
    manager = make_cpu_manager(num_chunks=2, cache_policy="lru")

    manager.prepare_store(
        to_keys([1]), [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    manager.get_stats()

    for keys in ([2, 3], [3]):
        manager.prepare_store(
            to_keys(keys),
            positions_for(keys),
            _EMPTY_REQ_CTX,
            trigger=StoreTrigger.ON_COMPUTE,
        )

    stats = manager.get_stats()

    assert stats is not None
    reduced = flatten_stats(stats)
    assert reduced[f"{CPUOffloadingMetrics.CPU_ALLOCATION_SIZE}_count"] == 1
    assert reduced[f"{CPUOffloadingMetrics.CPU_ALLOCATION_SIZE}_sum"] == 1


def test_cpu_manager_stores_the_leading_keys_that_fit():
    """An offer larger than the room is trimmed, not rejected.

    Pinned, write-pending and offered chunks cannot make room for the offer.
    """
    manager = make_cpu_manager(num_chunks=5, cache_policy="lru")
    store = partial(manager.prepare_store, trigger=StoreTrigger.ON_COMPUTE)
    store(to_keys([1, 2, 3]), [16, 32, 48], _EMPTY_REQ_CTX)
    manager.complete_store(
        to_keys([1, 2]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    manager.prepare_load(to_keys([1]), [16], _EMPTY_REQ_CTX)

    # 2 free chunks. Key 1 is pinned, key 3 is pending and key 2 is offered.
    output = store(to_keys([2, 4, 5, 6]), [32, 64, 80, 96], _EMPTY_REQ_CTX)
    assert output is not None
    assert output.keys_to_store == to_keys([4, 5])
    assert output.evicted_keys == []
    assert output.keys_to_retry == to_keys([6])

    # Key 2 is no longer offered, so it is evicted for key 6.
    output = store(to_keys([6, 7]), [96, 112], _EMPTY_REQ_CTX)
    assert output is not None
    assert output.keys_to_store == to_keys([6])
    assert output.evicted_keys == to_keys([2])
    assert output.keys_to_retry == to_keys([7])

    output = store(to_keys([7]), [112], _EMPTY_REQ_CTX)
    assert output is not None
    assert output.keys_to_store == []
    assert output.keys_to_retry == to_keys([7])


def test_cpu_manager_trims_a_store_by_key_position():
    """The keys of the lowest positions are stored, whatever the offer order,
    so that a trimmed store covers the same tokens in every group."""
    manager = make_cpu_manager(num_chunks=4, cache_policy="lru")
    keys = to_keys(range(6))
    ctx = make_req_context("two-groups")

    output = manager.prepare_store(
        keys, [16, 32, 48, 16, 32, 48], ctx, trigger=StoreTrigger.ON_COMPUTE
    )

    assert output is not None
    assert output.keys_to_store == to_keys([0, 1, 3, 4])
    assert output.keys_to_retry == to_keys([2, 5])


def test_prepare_store_drain_respects_exact_protected_capacity_boundary():
    """drain=True with allow_partial=True accounts for evictable protected prefix."""
    manager = make_cpu_manager(num_chunks=4, cache_policy="lru")
    prefix = to_keys([1, 2])
    other = to_keys([3, 4])
    suffix = to_keys([5, 6, 7])
    ctx = make_req_context("drain-req")
    other_ctx = make_req_context("other-req")

    assert (
        manager.prepare_store(prefix, [16, 32], ctx, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store(prefix, [16, 32], ctx, trigger=StoreTrigger.ON_COMPUTE)
    assert (
        manager.prepare_store(
            other, [16, 32], other_ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    manager.complete_store(other, [16, 32], other_ctx, trigger=StoreTrigger.ON_COMPUTE)

    # Pool has 4 evictable chunks, 2 belong to ctx's protected prefix.
    # Only 2 chunks from `other` can be evicted, so 3 suffix keys trim to 2.
    output = manager.prepare_store(
        suffix, [48, 64, 80], ctx, trigger=StoreTrigger.ON_COMPUTE, drain=True
    )
    assert output is not None
    assert output.keys_to_store == suffix[:2]
    assert output.keys_to_retry == suffix[2:]
    assert set(output.evicted_keys) == set(other)
    for key in prefix:
        assert manager.lookup([key], ctx) == [LookupResult.HIT]


def test_prepare_store_drain_passes_copy_of_seen_keys_to_evict(monkeypatch):
    manager = make_cpu_manager(num_chunks=2, cache_policy="lru")
    prefix, other, suffix = to_keys([1, 2, 3])
    ctx = make_req_context("drain-copy")
    other_ctx = make_req_context("other-copy")

    assert (
        manager.prepare_store([prefix], [16], ctx, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store([prefix], [16], ctx, trigger=StoreTrigger.ON_COMPUTE)
    assert (
        manager.prepare_store([other], [16], other_ctx, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store([other], [16], other_ctx, trigger=StoreTrigger.ON_COMPUTE)

    orig_evict = manager._policy.evict

    def mutating_evict(n, protected):
        result = orig_evict(n, protected)
        protected.clear()
        return result

    monkeypatch.setattr(manager._policy, "evict", mutating_evict)
    output = manager.prepare_store(
        [suffix], [32], ctx, trigger=StoreTrigger.ON_COMPUTE, drain=True
    )
    assert output is not None
    assert output.evicted_keys == [other]
    assert prefix in manager._request_accesses[ctx.req_id].seen_keys


def test_complete_store_without_events_drops_invalidated_pending_chunk():
    manager = make_cpu_manager(num_chunks=2, cache_policy="lru", enable_events=False)
    keys = to_keys([1, 2])
    ctx = make_req_context("inv-pending")
    out = manager.prepare_store(keys, [16, 32], ctx, trigger=StoreTrigger.ON_COMPUTE)
    assert out is not None
    chunk0 = manager._policy.get(keys[0])
    assert chunk0 is not None
    chunk0.invalidated = True

    removed = manager.complete_store(
        keys, [16, 32], ctx, trigger=StoreTrigger.ON_COMPUTE, success=True
    )
    assert removed == [keys[0]]
    assert manager.lookup([keys[0]], ctx) == [LookupResult.MISS]
    assert manager.lookup([keys[1]], ctx) == [LookupResult.HIT]
    assert manager.get_num_available_chunks() == 2


def test_finalize_request_access_sorts_multi_group_keys_by_position(monkeypatch):
    manager = make_cpu_manager(num_chunks=8, cache_policy="lru")
    finished_keys: list[list[OffloadKey]] = []
    orig_finish = manager._policy.on_request_finished

    def spy_finish(keys, reused_keys, req_context):
        finished_keys.append(list(keys))
        return orig_finish(keys, reused_keys, req_context)

    monkeypatch.setattr(manager._policy, "on_request_finished", spy_finish)

    g0_k1 = make_offload_key(b"a" * 8, 0)
    g0_k2 = make_offload_key(b"b" * 8, 0)
    g1_k1 = make_offload_key(b"c" * 8, 1)
    g1_k2 = make_offload_key(b"d" * 8, 1)
    ctx = make_req_context("multi-group")
    keys = [g1_k2, g0_k2, g1_k1, g0_k1]
    positions = [32, 32, 16, 16]
    assert (
        manager.prepare_store(keys, positions, ctx, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store(keys, positions, ctx, trigger=StoreTrigger.ON_COMPUTE)
    manager.on_request_finished(ctx)

    assert finished_keys == [[g0_k1, g1_k1, g0_k2, g1_k2]]


def test_cpu_manager_reports_cache_write_and_read_usage_gauges():
    manager = make_cpu_manager(num_chunks=4)

    # Store path: pins write usage until complete_store.
    manager.prepare_store(
        to_keys([1, 2]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    check_split_usage_stats(manager, write=0.5, read=0.0, total=0.5)

    manager.complete_store(
        to_keys([1, 2]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    check_split_usage_stats(manager, write=0.0, read=0.0, total=0.0)

    # Load path: pins read usage until complete_load.
    assert manager.lookup([to_key(1)], _EMPTY_REQ_CTX)[0] is LookupResult.HIT
    manager.prepare_load(to_keys([1]), [16], _EMPTY_REQ_CTX)
    check_split_usage_stats(manager, write=0.0, read=0.25, total=0.25)

    manager.complete_load(to_keys([1]), _EMPTY_REQ_CTX)
    check_split_usage_stats(manager, write=0.0, read=0.0, total=0.0)

    # Concurrent write + read pins are both reflected and additive.
    manager.prepare_store(
        to_keys([3, 4]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    manager.prepare_load(to_keys([2]), [16], _EMPTY_REQ_CTX)
    check_split_usage_stats(manager, write=0.5, read=0.25, total=0.75)


def test_cpu_manager_clears_write_usage_after_failed_store():
    manager = make_cpu_manager(num_chunks=4)

    manager.prepare_store(
        to_keys([1, 2]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    check_split_usage_stats(manager, write=0.5, read=0.0, total=0.5)

    manager.complete_store(
        to_keys([1, 2]),
        [16, 32],
        _EMPTY_REQ_CTX,
        trigger=StoreTrigger.ON_COMPUTE,
        success=False,
    )
    check_split_usage_stats(manager, write=0.0, read=0.0, total=0.0)


def test_batched_lookup_returns_one_result_per_key_in_order():
    """`lookup` is total: a slice yields one result per key, in order."""
    manager = make_cpu_manager(num_chunks=4, cache_policy="lru")
    manager.prepare_store(
        to_keys([1, 2]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    manager.complete_store(
        to_keys([1, 2]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    manager.prepare_store(
        to_keys([3]), [48], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )

    results = manager.lookup(to_keys([1, 9, 3, 2]), _EMPTY_REQ_CTX)

    assert list(results) == [
        LookupResult.HIT,
        LookupResult.MISS,
        LookupResult.HIT_PENDING,
        LookupResult.HIT,
    ]


def test_cpu_manager():
    """Tests CPUOffloadingManager with lru policy."""
    # initialize a CPU manager with a capacity of 4 chunks
    cpu_manager = make_cpu_manager(num_chunks=4, cache_policy="lru", enable_events=True)

    # prepare store [1, 2]
    prepare_store_output = cpu_manager.prepare_store(
        to_keys([1, 2]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    verify_store_output(
        prepare_store_output,
        ExpectedPrepareStoreOutput(
            keys_to_store=[1, 2],
            store_chunk_ids=[0, 1],
            evicted_keys=[],
        ),
    )

    # lookup [1, 2] -> write in-flight, not yet ready
    assert (
        cpu_manager.lookup([to_key(1)], _EMPTY_REQ_CTX)[0] is LookupResult.HIT_PENDING
    )
    assert (
        cpu_manager.lookup([to_key(2)], _EMPTY_REQ_CTX)[0] is LookupResult.HIT_PENDING
    )

    # no events so far
    assert list(cpu_manager.take_events()) == []

    # complete store [1, 2]
    cpu_manager.complete_store(
        to_keys([1, 2]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    verify_events(cpu_manager.take_events(), expected_stores=({1, 2},))

    # lookup [1, 2]
    assert cpu_manager.lookup([to_key(1)], _EMPTY_REQ_CTX)[0] is LookupResult.HIT
    assert cpu_manager.lookup([to_key(2)], _EMPTY_REQ_CTX)[0] is LookupResult.HIT
    assert cpu_manager.lookup([to_key(3)], _EMPTY_REQ_CTX)[0] is LookupResult.MISS

    # prepare store [2, 3, 4, 5] -> evicts [1]
    prepare_store_output = cpu_manager.prepare_store(
        to_keys([2, 3, 4, 5]),
        [32, 48, 64, 80],
        _EMPTY_REQ_CTX,
        trigger=StoreTrigger.ON_COMPUTE,
    )
    verify_store_output(
        prepare_store_output,
        ExpectedPrepareStoreOutput(
            keys_to_store=[3, 4, 5],
            store_chunk_ids=[2, 3, 0],
            evicted_keys=[1],
        ),
    )

    # verify eviction event
    verify_events(cpu_manager.take_events(), expected_evictions=({1},))

    # prepare store with no space (the offered [2] is not evicted)
    prepare_store_output = cpu_manager.prepare_store(
        to_keys([2, 6]), [32, 96], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    assert prepare_store_output is not None
    assert prepare_store_output.keys_to_store == []
    assert prepare_store_output.keys_to_retry == to_keys([6])

    # complete store [2, 3, 4, 5]
    cpu_manager.complete_store(
        to_keys([2, 3, 4, 5]),
        [32, 48, 64, 80],
        _EMPTY_REQ_CTX,
        trigger=StoreTrigger.ON_COMPUTE,
    )

    # lookup (now that we have [2, 3, 4, 5])
    assert cpu_manager.lookup([to_key(1)], _EMPTY_REQ_CTX)[0] is LookupResult.MISS
    assert cpu_manager.lookup([to_key(2)], _EMPTY_REQ_CTX)[0] is LookupResult.HIT
    assert cpu_manager.lookup([to_key(3)], _EMPTY_REQ_CTX)[0] is LookupResult.HIT
    assert cpu_manager.lookup([to_key(4)], _EMPTY_REQ_CTX)[0] is LookupResult.HIT
    assert cpu_manager.lookup([to_key(5)], _EMPTY_REQ_CTX)[0] is LookupResult.HIT
    assert cpu_manager.lookup([to_key(0)], _EMPTY_REQ_CTX)[0] is LookupResult.MISS

    # prepare load [2, 3]
    load_ctx = make_req_context("load-2-3")
    prepare_load_output = cpu_manager.prepare_load(to_keys([2, 3]), [32, 48], load_ctx)
    verify_load_output(prepare_load_output, [1, 2])

    # prepare store with no space ([2, 3] is being loaded, [4, 5] is offered)
    prepare_store_output = cpu_manager.prepare_store(
        to_keys([4, 5, 6, 7, 8]),
        [64, 80, 96, 112, 128],
        _EMPTY_REQ_CTX,
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert prepare_store_output is not None
    assert prepare_store_output.keys_to_store == []
    assert prepare_store_output.keys_to_retry == to_keys([6, 7, 8])

    # complete load [2, 3]. Load changes the eviction list, making 2, 3 recent.
    cpu_manager.complete_load(to_keys([2, 3]), load_ctx)
    cpu_manager.on_request_finished(load_ctx)

    # prepare store [6, 7, 8] -> evicts [5, 4, 3], tail first. Within
    # the accessed prefix [2, 3], the tail is less valuable than the head.
    prepare_store_output = cpu_manager.prepare_store(
        to_keys([6, 7, 8]),
        [96, 112, 128],
        _EMPTY_REQ_CTX,
        trigger=StoreTrigger.ON_COMPUTE,
    )
    verify_store_output(
        prepare_store_output,
        ExpectedPrepareStoreOutput(
            keys_to_store=[6, 7, 8],
            store_chunk_ids=[2, 3, 0],
            evicted_keys=[5, 4, 3],
        ),
    )

    # complete store [6, 7, 8]
    cpu_manager.complete_store(
        to_keys([6, 7, 8]),
        [96, 112, 128],
        _EMPTY_REQ_CTX,
        trigger=StoreTrigger.ON_COMPUTE,
    )

    # reuse [2, 6, 7] (move to end of LRU order)
    reuse_keys(cpu_manager, to_keys([2, 6, 7]))

    # prepare store [7, 9] -> evicts [8] (oldest following previous reuse)
    prepare_store_output = cpu_manager.prepare_store(
        to_keys([9]), [144], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    verify_store_output(
        prepare_store_output,
        ExpectedPrepareStoreOutput(
            keys_to_store=[9],
            store_chunk_ids=[0],
            evicted_keys=[8],
        ),
    )

    # complete store [7, 9] with failure
    cpu_manager.complete_store(
        to_keys([7, 9]),
        [112, 144],
        _EMPTY_REQ_CTX,
        trigger=StoreTrigger.ON_COMPUTE,
        success=False,
    )

    # assert [7] is still stored, but [9] is not
    assert cpu_manager.lookup([to_key(7)], _EMPTY_REQ_CTX)[0] is LookupResult.HIT
    assert cpu_manager.lookup([to_key(9)], _EMPTY_REQ_CTX)[0] is LookupResult.MISS

    verify_events(
        cpu_manager.take_events(),
        expected_stores=({3, 4, 5}, {6, 7, 8}),
        expected_evictions=({4, 5, 3}, {8}, {9}),
    )


def test_prepare_load_preserves_key_order():
    """chunk_ids[i] must correspond to keys[i] (co-indexed invariant)."""
    manager = make_cpu_manager(num_chunks=4, cache_policy="lru")

    key_a, key_b, key_c = to_key(0), to_key(1), to_key(2)

    # Store all three keys and learn their chunk ID assignments
    store_output = manager.prepare_store(
        [key_a, key_b, key_c],
        [16, 32, 48],
        _EMPTY_REQ_CTX,
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert store_output is not None
    assert isinstance(store_output.store_spec, CPULoadStoreSpec)
    key_to_chunk_id = {
        k: int(cid)
        for k, cid in zip(store_output.keys_to_store, store_output.store_spec.chunk_ids)
    }
    manager.complete_store(
        [key_a, key_b, key_c],
        [16, 32, 48],
        _EMPTY_REQ_CTX,
        trigger=StoreTrigger.ON_COMPUTE,
    )

    # Forward order: [a, b, c]
    spec_fwd = manager.prepare_load([key_a, key_b, key_c], [16, 32, 48], _EMPTY_REQ_CTX)
    assert isinstance(spec_fwd, CPULoadStoreSpec)
    assert [int(x) for x in spec_fwd.chunk_ids] == [
        key_to_chunk_id[key_a],
        key_to_chunk_id[key_b],
        key_to_chunk_id[key_c],
    ]
    manager.complete_load([key_a, key_b, key_c], _EMPTY_REQ_CTX)  # order irrelevant

    # Arbitrary permutation: [b, c, a]
    spec_perm = manager.prepare_load(
        [key_b, key_c, key_a], [32, 48, 16], _EMPTY_REQ_CTX
    )
    assert isinstance(spec_perm, CPULoadStoreSpec)
    assert [int(x) for x in spec_perm.chunk_ids] == [
        key_to_chunk_id[key_b],
        key_to_chunk_id[key_c],
        key_to_chunk_id[key_a],
    ]
    manager.complete_load([key_a, key_b, key_c], _EMPTY_REQ_CTX)  # order irrelevant


@pytest.fixture(params=("lru", "arc"))
def retention_policy_name(request):
    return request.param


@pytest.fixture
def retention_policy(retention_policy_name):
    return CachePolicyFactory.get_cache_policy_cls(retention_policy_name)(6)


def set_lease_count(policy: CachePolicy, key: OffloadKey, count: int) -> None:
    chunk = policy.get(key)
    assert chunk is not None
    was_retained = chunk.retained
    chunk.lease_cnt = count
    if was_retained != chunk.retained:
        policy.on_retention_changed(key, chunk.retained)


def test_retained_chunks_are_evicted_last(retention_policy):
    policy = retention_policy
    old, ordinary, pinned, pending, protected, new = to_keys(list(range(6)))
    for i, key in enumerate((old, ordinary, pinned, pending, protected, new)):
        chunk = ChunkStatus(i)
        assert chunk.lease_cnt == 0
        assert not chunk.retained
        if key != pending:
            chunk.ref_cnt = 1 if key == pinned else 0
        policy.insert(key, chunk, None, _EMPTY_REQ_CTX)

    set_lease_count(policy, old, 1)
    set_lease_count(policy, new, 1)
    assert policy.evict(4, {protected}) is None

    # The failed batch leaves both eviction classes available in policy order.
    evicted = policy.evict(3, {protected})
    assert evicted is not None
    assert [key for key, _ in evicted] == [ordinary, old, new]
    assert all(policy.get(key) is not None for key in (pinned, pending, protected))


@pytest.mark.parametrize("in_flight", [False, True])
def test_releasing_last_lease_restores_eviction_order(retention_policy, in_flight):
    policy = retention_policy
    old, new = to_keys([1, 2])
    for i, key in enumerate((old, new)):
        chunk = ChunkStatus(i)
        chunk.ref_cnt = 0
        policy.insert(key, chunk, None, _EMPTY_REQ_CTX)

    set_lease_count(policy, old, 2)
    set_lease_count(policy, old, 1)
    chunk = policy.get(old)
    assert chunk is not None and chunk.retained and chunk.is_ready
    if in_flight:
        chunk.ref_cnt = 1
        policy.mark_non_evictable(old)
    set_lease_count(policy, old, 0)
    if in_flight:
        chunk.ref_cnt = 0
        policy.mark_evictable([old])

    evicted = policy.evict(2, set())
    assert evicted is not None
    assert [key for key, _ in evicted] == [old, new]


def test_retention_preserves_tail_first_order_within_class(retention_policy):
    policy = retention_policy
    head, middle, tail = to_keys([1, 2, 3])
    ctx = make_req_context("running")
    for i, key in enumerate((head, middle, tail)):
        chunk = ChunkStatus(i)
        chunk.ref_cnt = 0
        if key != middle:
            chunk.lease_cnt = 1
        policy.insert(key, chunk, (i + 1) * 16, ctx)

    evicted = policy.evict(3, set())
    assert evicted is not None
    assert [key for key, _ in evicted] == [middle, tail, head]


def test_store_makes_room_when_every_chunk_is_retained(retention_policy_name):
    manager = make_cpu_manager(num_chunks=2, cache_policy=retention_policy_name)
    old_keys = to_keys([1, 2])
    trigger = StoreTrigger.ON_COMPUTE
    store_independent_keys(manager, old_keys)
    for key in old_keys:
        set_lease_count(manager._policy, key, 1)

    new_keys = to_keys([3, 4])
    output = manager.prepare_store(new_keys, [16, 32], _EMPTY_REQ_CTX, trigger=trigger)
    assert output is not None
    assert output.keys_to_store == new_keys
    assert output.evicted_keys == old_keys
    manager.complete_store(new_keys, [16, 32], _EMPTY_REQ_CTX, trigger=trigger)
    assert all(
        manager.lookup([key], _EMPTY_REQ_CTX)[0] is LookupResult.HIT for key in new_keys
    )


def test_arc_prefers_non_retained_t2_chunk_over_retained_t1_chunk():
    policy = ARCCachePolicy(2)
    recent, frequent = to_keys([1, 2])
    for i, key in enumerate((recent, frequent)):
        chunk = ChunkStatus(i)
        chunk.ref_cnt = 0
        policy.insert(key, chunk, None, _EMPTY_REQ_CTX)
    policy.on_request_finished([frequent], {frequent}, _EMPTY_REQ_CTX)
    set_lease_count(policy, recent, 1)

    evicted = policy.evict(2, set())
    assert evicted is not None
    assert [key for key, _ in evicted] == [frequent, recent]


def test_lru_stored_chunks_enter_the_ordered_tail():
    """Pins the O(1) tail placement. The sorted index evicts in the same order."""
    manager = make_cpu_manager()
    keys = to_keys([1, 2, 3, 4])
    _store_ready(manager, keys)

    policy = manager._policy
    assert isinstance(policy, LRUCachePolicy)
    assert list(policy._indexes[False].tail) == list(reversed(keys))
    assert not policy._indexes[False].sorted_ranks


@pytest.mark.parametrize("reused_by", ["prepare_load", "prepare_store"])
def test_lru_reused_prefix_stays_in_the_ordered_tail(reused_by: str):
    """Pins the O(1) tail placement. The sorted index evicts in the same order."""
    manager = make_cpu_manager()
    keys = to_keys([1, 2, 3, 4])
    _store_ready(manager, keys)
    manager.on_request_finished(_EMPTY_REQ_CTX)
    ctx = make_req_context("reader")
    positions = positions_for(keys)
    if reused_by == "prepare_load":
        manager.prepare_load(keys, positions, ctx)
        manager.complete_load(keys, ctx)
    else:
        manager.prepare_store(keys, positions, ctx, trigger=StoreTrigger.ON_COMPUTE)

    policy = manager._policy
    assert isinstance(policy, LRUCachePolicy)
    assert list(policy._indexes[False].tail) == list(reversed(keys))
    assert not policy._indexes[False].sorted_ranks


def test_lru_batch_eviction_failure_is_atomic():
    manager = make_cpu_manager(num_chunks=4, cache_policy="lru")
    policy = manager._policy
    assert isinstance(policy, LRUCachePolicy)
    keys = to_keys([1, 2, 3, 4])
    assert (
        manager.prepare_store(
            keys, positions_for(keys), _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    manager.complete_store(
        keys, positions_for(keys), _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )

    protected = set(keys[1:])
    assert policy.evict(2, protected) is None
    assert all(
        manager.lookup([key], _EMPTY_REQ_CTX)[0] is LookupResult.HIT for key in keys
    )

    evicted = policy.evict(1, protected)
    assert evicted is not None
    assert [key for key, _ in evicted] == [keys[0]]


def test_lru_repeated_pin_cycles_keep_one_index_entry():
    manager = make_cpu_manager(num_chunks=1, cache_policy="lru")
    policy = manager._policy
    assert isinstance(policy, LRUCachePolicy)
    key = to_key(1)
    assert (
        manager.prepare_store(
            [key], [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    manager.complete_store([key], [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE)

    for _ in range(128):
        manager.prepare_load([key], [16], _EMPTY_REQ_CTX)
        manager.complete_load([key], _EMPTY_REQ_CTX)

    assert len(list(policy._iter_evictable())) == 1
    evicted = policy.evict(1, set())
    assert evicted is not None
    assert [evicted_key for evicted_key, _ in evicted] == [key]


def test_reset_discards_stale_request_access_classification():
    manager = make_cpu_manager(num_chunks=1, cache_policy="arc")
    policy = manager._policy
    assert isinstance(policy, ARCCachePolicy)
    key = to_key(1)
    resumed_ctx = make_req_context("resumed")

    assert (
        manager.prepare_store([key], [16], resumed_ctx, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store([key], [16], resumed_ctx, trigger=StoreTrigger.ON_COMPUTE)
    manager.reset_cache()

    replacement_ctx = make_req_context("replacement")
    assert (
        manager.prepare_store(
            [key], [16], replacement_ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    manager.complete_store(
        [key], [16], replacement_ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    manager.on_request_finished(replacement_ctx)
    assert key in policy.t1

    manager.prepare_load([key], [16], resumed_ctx)
    manager.complete_load([key], resumed_ctx)
    manager.on_request_finished(resumed_ctx)

    assert key in policy.t2


class TestARCPolicy:
    """Unit tests for CPUOffloadingManager with ARC eviction policy."""

    def _make_manager(
        self, num_chunks: int = 4, enable_events: bool = True
    ) -> tuple[CPUOffloadingManager, ARCCachePolicy]:
        manager = make_cpu_manager(
            num_chunks=num_chunks,
            cache_policy="arc",
            enable_events=enable_events,
        )
        policy = manager._policy
        assert isinstance(policy, ARCCachePolicy)
        return manager, policy

    def test_basic(self):
        """Tests CPUOffloadingManager with arc policy.
        Verifies that ARC handles store, load, and lookup operations correctly.
        """
        cpu_manager, arc_policy = self._make_manager()

        # prepare store [1, 2]
        prepare_store_output = cpu_manager.prepare_store(
            to_keys([1, 2]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        verify_store_output(
            prepare_store_output,
            ExpectedPrepareStoreOutput(
                keys_to_store=[1, 2],
                store_chunk_ids=[0, 1],
                evicted_keys=[],
            ),
        )

        # lookup [1, 2] -> write in-flight, not yet ready
        assert (
            cpu_manager.lookup([to_key(1)], _EMPTY_REQ_CTX)[0]
            is LookupResult.HIT_PENDING
        )
        assert (
            cpu_manager.lookup([to_key(2)], _EMPTY_REQ_CTX)[0]
            is LookupResult.HIT_PENDING
        )

        # no events so far
        assert list(cpu_manager.take_events()) == []

        # complete store [1, 2]
        cpu_manager.complete_store(
            to_keys([1, 2]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        verify_events(cpu_manager.take_events(), expected_stores=({1, 2},))

        # lookup [1, 2]
        assert cpu_manager.lookup([to_key(1)], _EMPTY_REQ_CTX)[0] is LookupResult.HIT
        assert cpu_manager.lookup([to_key(2)], _EMPTY_REQ_CTX)[0] is LookupResult.HIT
        assert cpu_manager.lookup([to_key(3)], _EMPTY_REQ_CTX)[0] is LookupResult.MISS

        # chunks should be in T1 (recent)
        assert len(arc_policy.t1) == 2
        assert len(arc_policy.t2) == 0

    def test_t1_to_t2_promotion(self):
        """Tests that accessing a chunk in T1 promotes it to T2 (frequent).
        This is a key feature of ARC's adaptive behavior.
        """
        cpu_manager, arc_policy = self._make_manager(enable_events=False)

        # store and complete chunk 1
        cpu_manager.prepare_store(
            to_keys([1]), [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        cpu_manager.complete_store(
            to_keys([1]), [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
        )

        # chunk 1 starts in T1 (recent)
        assert to_keys([1])[0] in arc_policy.t1
        assert to_keys([1])[0] not in arc_policy.t2

        # reuse chunk 1 (second access)
        reuse_keys(cpu_manager, to_keys([1]))

        # chunk 1 should now be in T2 (frequent)
        assert to_keys([1])[0] not in arc_policy.t1
        assert to_keys([1])[0] in arc_policy.t2

    def test_eviction_with_load(self):
        """Tests ARC eviction behavior similar to LRU test.
        Verifies that chunks being loaded (ref_cnt > 0) cannot be evicted.
        """
        cpu_manager, _ = self._make_manager()

        # prepare and complete store [1, 2, 3, 4]
        prepare_store_output = cpu_manager.prepare_store(
            to_keys([1, 2, 3, 4]),
            [16, 32, 48, 64],
            _EMPTY_REQ_CTX,
            trigger=StoreTrigger.ON_COMPUTE,
        )
        verify_store_output(
            prepare_store_output,
            ExpectedPrepareStoreOutput(
                keys_to_store=[1, 2, 3, 4],
                store_chunk_ids=[0, 1, 2, 3],
                evicted_keys=[],
            ),
        )
        cpu_manager.complete_store(
            to_keys([1, 2, 3, 4]),
            [16, 32, 48, 64],
            _EMPTY_REQ_CTX,
            trigger=StoreTrigger.ON_COMPUTE,
        )

        # prepare load [2, 3] (increases ref_cnt)
        prepare_load_output = cpu_manager.prepare_load(
            to_keys([2, 3]), [16, 32], _EMPTY_REQ_CTX
        )
        verify_load_output(prepare_load_output, [1, 2])

        # prepare store [5, 6, 7] with [2, 3] being loaded
        # stores only [5, 6] because [2, 3] have ref_cnt > 0
        prepare_store_output = cpu_manager.prepare_store(
            to_keys([5, 6, 7]),
            [16, 32, 48],
            _EMPTY_REQ_CTX,
            trigger=StoreTrigger.ON_COMPUTE,
        )
        assert prepare_store_output is not None
        assert prepare_store_output.keys_to_store == to_keys([5, 6])
        assert prepare_store_output.keys_to_retry == to_keys([7])

        # complete load [2, 3]
        cpu_manager.complete_load(to_keys([2, 3]), _EMPTY_REQ_CTX)

        # now prepare store [5, 6, 7] should store [7]
        # ARC will evict chunks one at a time from T1 as needed
        prepare_store_output = cpu_manager.prepare_store(
            to_keys([5, 6, 7]),
            [16, 32, 48],
            _EMPTY_REQ_CTX,
            trigger=StoreTrigger.ON_COMPUTE,
        )
        assert prepare_store_output is not None
        # Should successfully evict enough chunks to make room (at least 1)
        assert len(prepare_store_output.evicted_keys) >= 1

    def test_adaptive_target(self):
        """Tests ARC's adaptive target adjustment via ghost lists.
        When a chunk in B1 (ghost list) is accessed, target_t1_size increases.
        When a chunk in B2 is accessed, target_t1_size decreases.
        """
        cpu_manager, arc_policy = self._make_manager(num_chunks=2, enable_events=False)

        # store chunks 1, 2 (fills cache)
        store_independent_keys(cpu_manager, to_keys([1, 2]))

        initial_target = arc_policy.target_t1_size

        # store chunk 3, evicting chunk 1 (moves to B1 ghost list)
        cpu_manager.prepare_store(
            to_keys([3]), [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        cpu_manager.complete_store(
            to_keys([3]), [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
        )

        # chunk 1 should be in B1 (ghost list)
        assert to_keys([1])[0] in arc_policy.b1

        # store chunk 1 again (cache miss, but in B1)
        # this should increase target_t1_size (favor recency)
        cpu_manager.prepare_store(
            to_keys([1]),
            [16],
            make_req_context("ghost-hit"),
            trigger=StoreTrigger.ON_COMPUTE,
        )

        # target should have increased
        assert arc_policy.target_t1_size > initial_target

    @pytest.mark.parametrize("ghost_list", ["b1", "b2"])
    def test_ghost_hit_moves_to_t2(self, ghost_list: str):
        """A chunk stored again after its eviction was accessed before."""
        cpu_manager, arc_policy = self._make_manager(num_chunks=1, enable_events=False)
        key, other = to_keys([1, 2])
        store_independent_keys(cpu_manager, [key])
        if ghost_list == "b2":
            reuse_keys(cpu_manager, [key])
        store_independent_keys(cpu_manager, [other])
        assert key in getattr(arc_policy, ghost_list)

        ctx = make_req_context("ghost-hit")
        trigger = StoreTrigger.ON_COMPUTE
        assert cpu_manager.prepare_store([key], [16], ctx, trigger=trigger) is not None
        cpu_manager.complete_store([key], [16], ctx, trigger=trigger)
        # like any reuse, it counts when the request finishes
        assert key in arc_policy.t1

        cpu_manager.on_request_finished(ctx)
        assert key in arc_policy.t2
        assert key not in arc_policy.t1

    def test_returning_chunk_outlives_one_off_chunks(self):
        cpu_manager, arc_policy = self._make_manager(num_chunks=2, enable_events=False)
        returning, *one_off = to_keys(range(1, 8))
        store_independent_keys(cpu_manager, [returning, *one_off[:2]])
        assert returning in arc_policy.b1

        store_independent_keys(cpu_manager, [returning, *one_off[2:]])
        assert arc_policy.get(returning) is not None

    def test_t1_t2_eviction_policy(self):
        """Tests that ARC evicts from T1 or T2 based on target_t1_size.
        If |T1| >= target_t1_size, evict from T1, otherwise from T2.
        """
        cpu_manager, arc_policy = self._make_manager(enable_events=False)

        # store chunks 1, 2, 3, 4
        store_independent_keys(cpu_manager, to_keys([1, 2, 3, 4]))

        # promote chunks 3, 4 to T2 by reusing them
        reuse_keys(cpu_manager, to_keys([3, 4]))

        # now: T1 = {1, 2}, T2 = {3, 4}
        assert len(arc_policy.t1) == 2
        assert len(arc_policy.t2) == 2

        # set target_t1_size to prefer evicting from T1
        # (when |T1| >= target, evict from T1)
        arc_policy.target_t1_size = 1

        # store chunk 5, should evict from T1 (chunk 1, LRU in T1)
        output = cpu_manager.prepare_store(
            to_keys([5]), [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        assert output is not None
        assert to_keys([1]) == output.evicted_keys

        cpu_manager.complete_store(
            to_keys([5]), [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
        )

        # chunk 1 should be in B1 (ghost list)
        assert to_keys([1])[0] in arc_policy.b1
        # chunk 5 should be in T1
        assert to_keys([5])[0] in arc_policy.t1

    def test_batch_eviction_scans_t1_and_t2_once(self):
        """ARC batch eviction must preserve order without restarting scans."""
        cpu_manager, arc_policy = self._make_manager(
            num_chunks=256, enable_events=False
        )
        keys = to_keys(list(range(256)))
        store_independent_keys(cpu_manager, keys)

        reuse_keys(cpu_manager, keys[128:])
        arc_policy.target_t1_size = 64

        protected = {keys[0], keys[2], keys[255]}
        cpu_manager.prepare_load([keys[1], keys[254]], [16, 32], _EMPTY_REQ_CTX)

        num_evictions = 124
        num_t1_evictions = len(arc_policy.t1) - int(arc_policy.target_t1_size) + 1
        num_t2_evictions = num_evictions - num_t1_evictions
        expected_t1 = [
            key
            for key, chunk in arc_policy.t1.items()
            if chunk.ref_cnt == 0 and key not in protected
        ][:num_t1_evictions]
        expected_t2 = [
            key
            for key, chunk in arc_policy.t2.items()
            if chunk.ref_cnt == 0 and key not in protected
        ][:num_t2_evictions]
        # Pinned keys are absent from the evictable indexes; only protected
        # evictable keys preceding the last selected key are skipped.
        expected_t1_scans = num_t1_evictions + 2
        expected_t2_scans = num_t2_evictions + 1

        counting_t1 = _CountingEvictionIndex(arc_policy._indexes[False][False])
        counting_t2 = _CountingEvictionIndex(arc_policy._indexes[True][False])
        arc_policy._indexes = (
            (counting_t1, arc_policy._indexes[False][True]),
            (counting_t2, arc_policy._indexes[True][True]),
        )

        evicted = arc_policy.evict(num_evictions, protected)

        assert evicted is not None
        assert [key for key, _ in evicted] == expected_t1 + expected_t2
        assert counting_t1.items_yielded == expected_t1_scans
        assert counting_t2.items_yielded == expected_t2_scans

    def test_batch_eviction_falls_back_after_t1_iterator_exhausted(self):
        """An exhausted T1 scan must keep falling back to T2."""
        cpu_manager, arc_policy = self._make_manager(num_chunks=8, enable_events=False)
        keys = to_keys(list(range(8)))
        store_independent_keys(cpu_manager, keys)

        reuse_keys(cpu_manager, keys[6:])
        arc_policy.target_t1_size = 4

        t1_order = list(arc_policy.t1)
        t2_order = list(arc_policy.t2)
        protected = set(t1_order[1:3])
        cpu_manager.prepare_load(
            t1_order[3:], positions_for(t1_order[3:]), _EMPTY_REQ_CTX
        )

        # Selecting the sole eligible T1 entry leaves virtual_t1_size above
        # the target, so each remaining selection must retry T1 then use T2.
        eligible_t1 = [
            key
            for key, chunk in arc_policy.t1.items()
            if chunk.ref_cnt == 0 and key not in protected
        ]
        assert eligible_t1 == t1_order[:1]
        assert len(t1_order) - 1 >= int(arc_policy.target_t1_size)

        counting_t1 = _CountingEvictionIndex(arc_policy._indexes[False][False])
        counting_t2 = _CountingEvictionIndex(arc_policy._indexes[True][False])
        arc_policy._indexes = (
            (counting_t1, arc_policy._indexes[False][True]),
            (counting_t2, arc_policy._indexes[True][True]),
        )

        evicted = arc_policy.evict(3, protected)

        assert evicted is not None
        assert [key for key, _ in evicted] == [t1_order[0], *t2_order]
        # Only the 3 evictable T1 entries are indexed; the 3 pinned entries are
        # never scanned.
        assert counting_t1.items_yielded == 3
        assert counting_t2.items_yielded == len(t2_order)

    @pytest.mark.parametrize(
        "pinned, protected, new_keys, expected_evicted",
        [
            ([], [], [7, 8, 9], [6, 5, 3]),
            ([], [], [7, 8, 9, 10], [6, 5, 3, 4]),
            ([5, 6], [], [7, 8], [3, 4]),
            ([], [5, 6], [7, 8], [3, 4]),
            ([5, 6], [3], [7], [4]),
            ([5, 6], [3], [7, 8], [4]),
        ],
    )
    def test_store_falls_back_to_t1_when_t2_cannot_satisfy_eviction(
        self, pinned, protected, new_keys, expected_evicted
    ):
        """A preference for T2 must not reject stores that can reclaim T1."""
        manager, policy = self._make_manager(enable_events=False)
        store_independent_keys(manager, to_keys([1, 2, 3, 4, 5, 6]))

        # Ghost hits raise the target to 3; promotion leaves only 2 entries in T1.
        policy.on_store_miss(to_keys([1, 2]), make_req_context("ghost-1"))
        policy.on_store_miss(to_keys([1]), make_req_context("ghost-2"))
        reuse_keys(manager, to_keys([5, 6]))
        assert policy.target_t1_size == 3
        assert list(policy.t1) == to_keys([3, 4])
        assert list(policy.t2) == to_keys([6, 5])
        pin_ctx = make_req_context("pin")
        manager.prepare_load(to_keys(pinned), positions_for(pinned), pin_ctx)

        counting_t1 = _CountingEvictionIndex(policy._indexes[False][False])
        counting_t2 = _CountingEvictionIndex(policy._indexes[True][False])
        policy._indexes = (
            (counting_t1, policy._indexes[False][True]),
            (counting_t2, policy._indexes[True][True]),
        )
        t1_evictable_before = len(counting_t1.tail) + len(counting_t1.sorted_ranks)
        t2_evictable_before = len(counting_t2.tail) + len(counting_t2.sorted_ranks)
        offered = to_keys(protected + new_keys)
        positions = positions_for(offered)
        output = manager.prepare_store(
            offered, positions, _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        assert counting_t1.items_yielded <= t1_evictable_before
        assert counting_t2.items_yielded <= t2_evictable_before

        # Each eviction makes room for one new key. The rest is not consumed.
        stored_keys = new_keys[: len(expected_evicted)]
        assert output is not None
        assert output.keys_to_store == to_keys(stored_keys)
        assert output.evicted_keys == to_keys(expected_evicted)
        manager.complete_store(
            to_keys(stored_keys),
            positions[len(protected) : len(protected) + len(stored_keys)],
            _EMPTY_REQ_CTX,
            trigger=StoreTrigger.ON_COMPUTE,
        )
        for key in stored_keys:
            assert manager.lookup([to_key(key)], _EMPTY_REQ_CTX)[0] is LookupResult.HIT
        for key in pinned + protected:
            assert manager.lookup([to_key(key)], _EMPTY_REQ_CTX)[0] is LookupResult.HIT
        manager.complete_load(to_keys(pinned), pin_ctx)

    def test_batch_eviction_failure_is_atomic(self):
        """Finding only some candidates must not partially evict the cache."""
        cpu_manager, arc_policy = self._make_manager(num_chunks=4, enable_events=False)
        keys = to_keys(list(range(4)))
        cpu_manager.prepare_store(
            keys, positions_for(keys), _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        cpu_manager.complete_store(
            keys, positions_for(keys), _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
        )

        before_t1 = list(arc_policy.t1.items())
        protected = set(keys[1:])

        assert arc_policy.evict(2, protected) is None
        assert list(arc_policy.t1.items()) == before_t1
        assert not arc_policy.t2
        assert not arc_policy.b1
        assert not arc_policy.b2

    def test_ghost_list_bounds(self):
        """Tests that ghost lists (B1, B2) don't grow unbounded.
        They should be capped at cache_capacity.
        """
        cpu_manager, arc_policy = self._make_manager(num_chunks=2, enable_events=False)

        # fill cache with chunks 1, 2
        cpu_manager.prepare_store(
            to_keys([1, 2]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        cpu_manager.complete_store(
            to_keys([1, 2]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
        )

        # store many chunks to fill ghost lists
        for i in range(3, 20):
            cpu_manager.prepare_store(
                to_keys([i]), [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
            )
            cpu_manager.complete_store(
                to_keys([i]), [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
            )

        # ghost lists should not exceed cache_capacity
        assert len(arc_policy.b1) <= arc_policy.cache_capacity
        assert len(arc_policy.b2) <= arc_policy.cache_capacity

    def test_reuse_ordering(self):
        """Tests that request reuse correctly updates access patterns.
        Similar to LRU test but verifies T1/T2 ordering.
        """
        cpu_manager, arc_policy = self._make_manager()

        # store chunks 1, 2, 3, 4
        cpu_manager.prepare_store(
            to_keys([1, 2, 3, 4]),
            [16, 32, 48, 64],
            _EMPTY_REQ_CTX,
            trigger=StoreTrigger.ON_COMPUTE,
        )
        cpu_manager.complete_store(
            to_keys([1, 2, 3, 4]),
            [16, 32, 48, 64],
            _EMPTY_REQ_CTX,
            trigger=StoreTrigger.ON_COMPUTE,
        )

        # promote 3, 4 to T2
        reuse_keys(cpu_manager, to_keys([3, 4]))

        # T1 = {1, 2}, T2 = {3, 4}
        # reuse [1, 3, 4] - should promote 1 to T2, and move 3,4 to end of T2
        reuse_keys(cpu_manager, to_keys([1, 3, 4]))

        # T1 = {2}, T2 = {1, 3, 4} (in that order, with 4 most recent)
        assert len(arc_policy.t1) == 1
        assert len(arc_policy.t2) == 3

        # store chunk 5, should evict from T1 (chunk 2, only one in T1)
        prepare_store_output = cpu_manager.prepare_store(
            to_keys([5]), [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        verify_store_output(
            prepare_store_output,
            ExpectedPrepareStoreOutput(
                keys_to_store=[5],
                store_chunk_ids=[1],  # reuses chunk 2's storage
                evicted_keys=[2],
            ),
        )

    def test_failed_store(self):
        """Tests that failed store operations clean up correctly.
        Similar to LRU test but for ARC.
        """
        cpu_manager, arc_policy = self._make_manager()

        # store chunks 1, 2, 3, 4
        store_independent_keys(cpu_manager, to_keys([1, 2, 3, 4]))

        # prepare store chunk 5 (will evict chunk 1)
        prepare_store_output = cpu_manager.prepare_store(
            to_keys([5]), [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        assert prepare_store_output is not None
        assert len(prepare_store_output.evicted_keys) == 1

        # complete store with failure
        cpu_manager.complete_store(
            to_keys([5]),
            [16],
            _EMPTY_REQ_CTX,
            trigger=StoreTrigger.ON_COMPUTE,
            success=False,
        )

        # chunk 5 should not be in cache
        assert cpu_manager.lookup([to_key(5)], _EMPTY_REQ_CTX)[0] is LookupResult.MISS
        # chunk 5 should not be in T1 or T2
        assert to_keys([5])[0] not in arc_policy.t1
        assert to_keys([5])[0] not in arc_policy.t2

        # evicted chunk should still be gone (in B1 ghost list)
        evicted_hash = prepare_store_output.evicted_keys[0]
        assert evicted_hash in arc_policy.b1

    def test_full_scenario(self):
        """Comprehensive test covering multiple ARC operations in sequence.
        Similar to the full LRU test but adapted for ARC behavior.
        """
        cpu_manager, arc_policy = self._make_manager()

        store_independent_keys(cpu_manager, to_keys([1, 2]))

        # Store one prefix under pressure from the two older requests.
        ctx = make_req_context("prefix")
        keys = to_keys([3, 4, 5])
        positions = positions_for(keys)
        trigger = StoreTrigger.ON_COMPUTE
        output = cpu_manager.prepare_store(keys, positions, ctx, trigger=trigger)
        assert output is not None and output.evicted_keys == to_keys([1])
        cpu_manager.complete_store(keys, positions, ctx, trigger=trigger)
        cpu_manager.on_request_finished(ctx)

        # promote some chunks to T2
        reuse_keys(cpu_manager, to_keys([2, 3]))

        # T1 has {4, 5}, T2 has {2, 3}
        assert len(arc_policy.t1) == 2
        assert len(arc_policy.t2) == 2

        # store [6] -> should evict from T1 (5 is the tail)
        prepare_store_output = cpu_manager.prepare_store(
            to_keys([6]), [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        assert prepare_store_output is not None
        assert prepare_store_output.evicted_keys == to_keys([5])
        cpu_manager.complete_store(
            to_keys([6]), [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
        )

        # verify chunks 2, 3 (in T2) are still present
        assert cpu_manager.lookup([to_key(2)], _EMPTY_REQ_CTX)[0] is LookupResult.HIT
        assert cpu_manager.lookup([to_key(3)], _EMPTY_REQ_CTX)[0] is LookupResult.HIT

        # verify events
        events = list(cpu_manager.take_events())
        assert len(events) > 0  # should have store and eviction events


def test_take_events_prunes_retried_cleanup_and_drains_once():
    """Failed-write cleanup must not outlive a retry that re-owns the key, and a
    partially consumed drain must not replay it."""
    manager = make_cpu_manager(num_chunks=4, cache_policy="lru", enable_events=True)

    assert (
        manager.prepare_store(
            to_keys([1, 2]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    manager.complete_store(
        to_keys([1, 2]),
        [16, 32],
        _EMPTY_REQ_CTX,
        trigger=StoreTrigger.ON_COMPUTE,
        success=False,
    )
    # A retry re-allocates key 1 before the cleanup is drained.
    assert (
        manager.prepare_store(
            to_keys([1]), [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    assert (
        manager.prepare_store(
            to_keys([3]), [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    manager.complete_store(
        to_keys([3]), [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )

    drain = iter(manager.take_events())
    cleanup = next(drain)
    assert cleanup.removed and cleanup.metadata_only
    assert cleanup.keys == to_keys([2])
    # Stopping early must not leave the batch queued for the next drain.
    assert list(manager.take_events()) == []
    assert [event.keys for event in drain] == [to_keys([3])]


def test_filter_reused_manager():
    """Tests CPUOffloadingManager reuse filtering (store_threshold=2)."""
    manager = make_cpu_manager(
        num_chunks=4,
        cache_policy="lru",
        enable_events=True,
        store_threshold=2,
        max_tracker_size=3,
    )

    # lookup() does not count towards store admission
    assert manager.lookup([to_key(1)], _EMPTY_REQ_CTX)[0] is LookupResult.MISS
    assert manager.lookup([to_key(2)], _EMPTY_REQ_CTX)[0] is LookupResult.MISS
    # store_threshold > 1 means the reuse tracker is enabled, so counts exists.
    assert manager.counts is not None
    assert not manager.counts

    # 1st offer of [1, 2] -> tracked at count 1, not eligible yet
    prepare_store_output = manager.prepare_store(
        to_keys([1, 2]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    assert prepare_store_output is not None
    assert prepare_store_output.keys_to_store == []
    assert manager.counts[to_keys([1])[0]] == 1
    assert manager.counts[to_keys([2])[0]] == 1

    # 2nd offer, by another request -> the whole repeated prefix becomes
    # eligible at once
    prepare_store_output = manager.prepare_store(
        to_keys([1, 2]),
        [16, 32],
        make_req_context("second"),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert prepare_store_output is not None
    assert prepare_store_output.keys_to_store == to_keys([1, 2])
    manager.complete_store(
        to_keys([1, 2]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )

    # Offer [3, 4] -> 1st time, evicting the tracker's LRU entry [1]
    prepare_store_output = manager.prepare_store(
        to_keys([3, 4]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    assert prepare_store_output is not None
    assert prepare_store_output.keys_to_store == []
    assert to_keys([1])[0] not in manager.counts
    assert manager.counts[to_keys([3])[0]] == 1
    assert manager.counts[to_keys([4])[0]] == 1

    # [1] re-enters the tracker at count 1, so it is filtered again
    prepare_store_output = manager.prepare_store(
        to_keys([1]), [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    assert prepare_store_output is not None
    assert prepare_store_output.keys_to_store == []
    assert manager.counts.get(to_keys([1])[0]) == 1


def test_filter_reused_manager_oversized_offer_makes_progress():
    """An offer larger than the tracker capacity must not churn forever."""
    manager = make_cpu_manager(
        num_chunks=4,
        cache_policy="lru",
        store_threshold=2,
        max_tracker_size=3,
    )
    keys = to_keys([1, 2, 3, 4])
    position_of = dict(zip(keys, positions_for(keys), strict=True))
    stored_keys: set[OffloadKey] = set()

    for i in range(4):
        ctx = make_req_context(f"req-{i}")
        remaining_keys = [key for key in keys if key not in stored_keys]
        output = manager.prepare_store(
            remaining_keys,
            [position_of[key] for key in remaining_keys],
            ctx,
            trigger=StoreTrigger.ON_COMPUTE,
        )
        assert output is not None
        if output.keys_to_store:
            manager.complete_store(
                output.keys_to_store,
                [position_of[key] for key in output.keys_to_store],
                ctx,
                trigger=StoreTrigger.ON_COMPUTE,
            )
            stored_keys.update(output.keys_to_store)

    assert stored_keys == set(keys)


def test_store_threshold_does_not_hide_ready_reuse():
    manager = make_cpu_manager(
        num_chunks=2,
        cache_policy="lru",
        store_threshold=2,
        max_tracker_size=2,
    )
    head, tail, noise_1, noise_2, replacement = to_keys(list(range(5)))

    output = manager.prepare_store(
        [head, tail],
        [16, 32],
        make_req_context("seed-first"),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert output is not None
    assert not output.keys_to_store
    seed_ctx = make_req_context("seed")
    output = manager.prepare_store(
        [head, tail], [16, 32], seed_ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    assert output is not None
    assert output.keys_to_store == [head, tail]
    manager.complete_store(
        [head, tail], [16, 32], seed_ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    manager.on_request_finished(seed_ctx)

    # Age both resident keys out of the admission tracker without storing the
    # noise keys. Reusing the tail recreates its counter at one, below the
    # threshold, but must still refresh its cache recency.
    output = manager.prepare_store(
        [noise_1, noise_2],
        [16, 32],
        make_req_context("noise"),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert output is not None
    assert not output.keys_to_store
    reuse_ctx = make_req_context("reuse")
    skipped_before_reuse = manager.stores_skipped_in_current_batch
    output = manager.prepare_store(
        [tail], [32], reuse_ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    assert output is not None
    assert not output.keys_to_store
    assert manager.stores_skipped_in_current_batch == skipped_before_reuse
    manager.on_request_finished(reuse_ctx)

    output = manager.prepare_store(
        [replacement],
        [16],
        make_req_context("replacement-first"),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert output is not None
    assert not output.keys_to_store
    replacement_ctx = make_req_context("replacement")
    output = manager.prepare_store(
        [replacement], [16], replacement_ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    assert output is not None
    assert output.evicted_keys == [head]


@pytest.mark.parametrize("store_threshold", [2, 3])
def test_store_threshold_does_not_count_retries_of_a_failed_offer(
    store_threshold: int,
):
    """After prepare_store() consumes nothing, the scheduler offers the same keys
    again. A retry must not admit a key that only one request offered, nor
    count that key's skip again."""
    manager = make_cpu_manager(num_chunks=2, store_threshold=store_threshold)
    pinned = to_keys([100, 101])
    warm, cold = to_keys([1, 2])

    # Other requests offer `pinned` and `warm`, so one more offer admits them.
    for i in range(store_threshold - 1):
        manager.prepare_store(
            [*pinned, warm],
            [16, 32, 48],
            make_req_context(f"warmup-{i}"),
            trigger=StoreTrigger.ON_COMPUTE,
        )
    # Fill both chunks with stores that stay in flight.
    pin_ctx = make_req_context("pin")
    output = manager.prepare_store(
        pinned, [16, 32], pin_ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    assert output is not None
    assert output.keys_to_store == pinned
    manager.get_stats()  # drop the warm-up skips

    ctx = make_req_context("req")
    for _ in range(2):
        assert nothing_stored(
            manager.prepare_store(
                [warm, cold], [16, 32], ctx, trigger=StoreTrigger.ON_COMPUTE
            )
        )
    # The stores complete, so both chunks become evictable.
    manager.complete_store(pinned, [16, 32], pin_ctx, trigger=StoreTrigger.ON_COMPUTE)
    output = manager.prepare_store(
        [warm, cold], [16, 32], ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    assert output is not None
    assert output.keys_to_store == [warm]
    assert manager.counts is not None
    assert manager.counts[cold] == 1
    stats = manager.get_stats()
    assert stats is not None
    assert flatten_stats(stats)[CPUOffloadingMetrics.STORES_SKIPPED] == 1


@pytest.mark.parametrize("store_threshold", [2, 3])
def test_store_threshold_counts_a_key_once_per_request(store_threshold: int):
    """A preempted request restarts its stores from chunk 0 and offers its keys
    again through the same context. Each key counts once per request, so the
    re-offers must not admit a key that only this request offered, nor count
    its skip again. Another request's offer still counts."""
    manager = make_cpu_manager(num_chunks=4, store_threshold=store_threshold)
    warm, cold = to_keys([1, 2])

    # Other requests offer `warm`, so one more offer admits it.
    for i in range(store_threshold - 1):
        manager.prepare_store(
            [warm],
            [16],
            make_req_context(f"warmup-{i}"),
            trigger=StoreTrigger.ON_COMPUTE,
        )
    manager.get_stats()  # drop the warm-up skips

    ctx = make_req_context("req")
    output = manager.prepare_store(
        [warm, cold], [16, 32], ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    assert output is not None
    assert output.keys_to_store == [warm]
    manager.complete_store([warm], [16], ctx, trigger=StoreTrigger.ON_COMPUTE)

    # Preempted and rescheduled, as often as it takes to reach the threshold.
    for _ in range(store_threshold - 1):
        output = manager.prepare_store(
            [warm, cold], [16, 32], ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        assert output is not None
        assert output.keys_to_store == []
    assert manager.counts is not None
    assert manager.counts[cold] == 1
    stats = manager.get_stats()
    assert stats is not None
    assert flatten_stats(stats)[CPUOffloadingMetrics.STORES_SKIPPED] == 1

    manager.prepare_store(
        [cold], [16], make_req_context("other"), trigger=StoreTrigger.ON_COMPUTE
    )
    assert manager.counts[cold] == 2


def test_store_threshold_counts_again_for_a_reused_request_id():
    """A finished request's per-request state is gone, so a later request
    with the same id counts its offers again."""
    manager = make_cpu_manager(num_chunks=4, store_threshold=2)
    key = to_key(1)
    first = make_req_context("req")
    manager.prepare_store([key], [16], first, trigger=StoreTrigger.ON_COMPUTE)
    manager.on_request_finished(first)

    output = manager.prepare_store(
        [key], [16], make_req_context("req"), trigger=StoreTrigger.ON_COMPUTE
    )
    assert output is not None
    assert output.keys_to_store == [key]


def test_reset_cache_preserves_store_threshold_counts_and_deduplicates_live_request():
    """Admission history survives reset_cache, while a live request spanning the
    reset still counts each key at most once."""
    manager = make_cpu_manager(num_chunks=4, store_threshold=2)
    key = to_key(1)
    live_req = make_req_context("req-1")

    first = manager.prepare_store(
        [key], [16], live_req, trigger=StoreTrigger.ON_COMPUTE
    )
    assert first is not None
    assert first.keys_to_store == []
    assert manager.counts == {key: 1}

    manager.reset_cache()
    assert manager.counts == {key: 1}

    # Re-offering from the same in-flight request must not double-count.
    same_req_after_reset = manager.prepare_store(
        [key], [16], live_req, trigger=StoreTrigger.ON_COMPUTE
    )
    assert same_req_after_reset is not None
    assert same_req_after_reset.keys_to_store == []
    assert manager.counts == {key: 1}
    stats = manager.get_stats()
    assert stats is not None
    assert flatten_stats(stats)[CPUOffloadingMetrics.STORES_SKIPPED] == 1

    # A distinct request after reset still benefits from the preserved history.
    other_req_after_reset = manager.prepare_store(
        [key], [16], make_req_context("req-2"), trigger=StoreTrigger.ON_COMPUTE
    )
    assert other_req_after_reset is not None
    assert other_req_after_reset.keys_to_store == [key]
    assert manager.counts == {key: 2}


@pytest.mark.parametrize("cache_policy", ["lru", "arc"])
def test_request_with_only_counted_keys_can_finish_after_reset(cache_policy: str):
    manager = make_cpu_manager(
        num_chunks=2, cache_policy=cache_policy, store_threshold=2
    )
    ctx = make_req_context("req")
    key = to_key(1)

    output = manager.prepare_store([key], [16], ctx, trigger=StoreTrigger.ON_COMPUTE)
    assert output is not None
    assert output.keys_to_store == []
    assert manager.counts == {key: 1}

    manager.reset_cache()
    manager.on_request_finished(ctx)

    assert manager.counts == {key: 1}
    assert ctx.req_id not in manager._request_accesses


@pytest.mark.parametrize("restarted", [False, True])
def test_finished_request_id_used_again_warns_unless_restarted(
    caplog_vllm, restarted: bool
):
    """A finished req_id used again without on_new_request is logged."""
    manager = make_cpu_manager(num_chunks=4)
    first = make_req_context("req")
    manager.prepare_store([to_key(1)], [16], first, trigger=StoreTrigger.ON_COMPUTE)
    manager.on_request_finished(first)

    second = make_req_context("req")
    if restarted:
        manager.on_new_request(second)
    manager.prepare_store([to_key(2)], [16], second, trigger=StoreTrigger.ON_COMPUTE)

    warned = any("after it finished" in r.getMessage() for r in caplog_vllm.records)
    assert warned is not restarted


def test_evictable_cache_chunk_count(monkeypatch):
    """Verifies _num_evictable_cache_chunks is maintained correctly through the
    full store/load lifecycle, eviction, failed stores, concurrent loads,
    reset_cache, and the early-exit fast path in prepare_store.
    """
    manager = make_cpu_manager(num_chunks=4, cache_policy="lru")

    # Initially no chunks allocated.
    assert manager._num_evictable_cache_chunks == 0

    # Initial cache state [x, x, x, x]

    # We get 3 chunks from the cache.
    manager.prepare_store(
        to_keys([1, 2, 3]),
        [16, 32, 48],
        _EMPTY_REQ_CTX,
        trigger=StoreTrigger.ON_COMPUTE,
    )
    # cache state [1', 2', 3', x] <- 1', 2', 3' are actively being used.
    assert manager._num_evictable_cache_chunks == 0

    # Completing stores makes them idle.
    manager.complete_store(
        to_keys([1, 2, 3]),
        [16, 32, 48],
        _EMPTY_REQ_CTX,
        trigger=StoreTrigger.ON_COMPUTE,
    )
    # cache state [1, 2, 3, x] <- 1, 2, 3 chunks are idle.
    assert manager._num_evictable_cache_chunks == 3

    # prepare_load pins a chunk: idle count decrements once even if the
    # same chunk is loaded by two concurrent callers.
    manager.prepare_load(to_keys([1]), [16], _EMPTY_REQ_CTX)
    # cache state [1', 2, 3, x] <- 2, 3 chunks are idle.
    assert manager._num_evictable_cache_chunks == 2
    manager.prepare_load(to_keys([1]), [16], _EMPTY_REQ_CTX)  # 2nd concurrent load
    # cache state [1', 2, 3, x] <- 2, 3 chunks are idle.
    assert manager._num_evictable_cache_chunks == 2  # no double-decrement

    # First complete_load does not restore idle (ref_cnt still 1).
    manager.complete_load(to_keys([1]), _EMPTY_REQ_CTX)
    # cache state [1', 2, 3, x] <- 2, 3 chunks are idle.
    assert manager._num_evictable_cache_chunks == 2
    # Second complete_load drops ref_cnt to 0 -> chunk becomes idle again.
    manager.complete_load(to_keys([1]), _EMPTY_REQ_CTX)
    # cache state [1, 2, 3, x] <- 1, 2, 3 chunks are idle.
    assert manager._num_evictable_cache_chunks == 3

    # Eviction decrements idle count.
    # Cache has 3 stored chunks and 1 free slot. Storing 3 new keys needs 2 eviction.
    manager.prepare_store(
        to_keys([4, 5, 6]),
        [16, 32, 48],
        _EMPTY_REQ_CTX,
        trigger=StoreTrigger.ON_COMPUTE,
    )
    # cache state [1, 4', 5', 6'] <- chunk 1 is idle
    assert manager._num_evictable_cache_chunks == 1

    # Failed store does not increment idle count (chunk discarded from cache).
    manager.complete_store(
        to_keys([4, 5, 6]),
        [16, 32, 48],
        _EMPTY_REQ_CTX,
        trigger=StoreTrigger.ON_COMPUTE,
        success=False,
    )
    # cache state [1, x, x, x] <- chunk 1 is idle. Other returned to cache.
    assert manager._num_evictable_cache_chunks == 1

    # reset_cache zeroes the count unconditionally.
    manager.reset_cache()
    # cache state [x, x, x, x]
    assert manager._num_evictable_cache_chunks == 0

    # setup 3 chunks with loads so idle count drops to 0.
    manager.prepare_store(
        to_keys([10, 11, 12]),
        [16, 32, 48],
        _EMPTY_REQ_CTX,
        trigger=StoreTrigger.ON_COMPUTE,
    )
    manager.complete_store(
        to_keys([10, 11, 12]),
        [16, 32, 48],
        _EMPTY_REQ_CTX,
        trigger=StoreTrigger.ON_COMPUTE,
    )
    manager.prepare_load(to_keys([10, 11, 12]), [16, 32, 48], _EMPTY_REQ_CTX)
    # cache state [10', 11', 12', x]
    assert manager._num_evictable_cache_chunks == 0

    # prepare_store must use only the free chunk, without calling policy.evict.
    evict_called = False
    original_evict = manager._policy.evict

    def spy_evict(*args, **kwargs):
        nonlocal evict_called
        evict_called = True
        return original_evict(*args, **kwargs)

    monkeypatch.setattr(manager._policy, "evict", spy_evict)
    # cache state [10', 11', 12', x] <- cannot evict anything
    output = manager.prepare_store(
        to_keys([14, 15]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    assert output is not None
    assert output.keys_to_store == to_keys([14])
    assert output.keys_to_retry == to_keys([15])
    assert not evict_called, (
        "_num_evictable_cache_chunks==0 should short-circuit before evict()"
    )

    # After releasing the loads, eviction becomes possible again.
    manager.complete_load(to_keys([10, 11, 12]), _EMPTY_REQ_CTX)
    # cache state [10, 11, 12, x] <- 10, 11, 12 are idle
    assert manager._num_evictable_cache_chunks == 3
    assert (
        manager.prepare_store(
            to_keys([14, 15]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    # cache state [10, 11, 14', 15'] <- 10, 11 are idle
    assert manager._num_evictable_cache_chunks == 2
    manager.complete_store(
        to_keys([14, 15]), [16, 32], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    # cache state [10, 11, 14, 15] <- all chunks idle
    assert manager._num_evictable_cache_chunks == 4


@pytest.mark.parametrize("finish_before_completion", [False, True])
def test_request_finish_orders_lru_prefix_independent_of_store_completion(
    finish_before_completion: bool,
):
    """A transfer's completion order must not make the prefix head LRU."""
    manager = make_cpu_manager(num_chunks=4, cache_policy="lru")
    prefix = to_keys([1, 2, 3, 4])
    ctx = make_req_context("prefix")

    positions = positions_for(prefix)
    output = manager.prepare_store(
        prefix, positions, ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    assert output is not None
    if finish_before_completion:
        manager.on_request_finished(ctx)
    manager.complete_store(
        prefix[::-1], positions[::-1], ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    if not finish_before_completion:
        manager.on_request_finished(ctx)

    output = manager.prepare_store(
        to_keys([5]), [16], make_req_context("evict"), trigger=StoreTrigger.ON_COMPUTE
    )
    assert output is not None
    assert output.evicted_keys == to_keys([4])


@pytest.mark.parametrize("finish_before_completion", [False, True])
def test_request_finish_orders_lru_prefix_independent_of_load_completion(
    finish_before_completion: bool,
):
    manager = make_cpu_manager(num_chunks=4, cache_policy="lru")
    prefix = to_keys([1, 2, 3, 4])

    positions = positions_for(prefix)
    seed_ctx = make_req_context("seed")
    output = manager.prepare_store(
        prefix, positions, seed_ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    assert output is not None
    manager.complete_store(prefix, positions, seed_ctx, trigger=StoreTrigger.ON_COMPUTE)

    reuse_ctx = make_req_context("reuse")
    manager.prepare_load(prefix, positions, reuse_ctx)
    if finish_before_completion:
        manager.on_request_finished(reuse_ctx)
    manager.complete_load(set(prefix), reuse_ctx)
    if not finish_before_completion:
        manager.on_request_finished(reuse_ctx)

    output = manager.prepare_store(
        to_keys([5]), [16], make_req_context("evict"), trigger=StoreTrigger.ON_COMPUTE
    )
    assert output is not None
    assert output.evicted_keys == to_keys([4])


def test_late_old_completion_does_not_override_newer_request_recency():
    manager = make_cpu_manager(num_chunks=4, cache_policy="lru")
    old_keys = to_keys([1, 2])
    new_keys = to_keys([3, 4])

    old_ctx = make_req_context("old")
    assert (
        manager.prepare_store(
            old_keys, [16, 32], old_ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    manager.on_request_finished(old_ctx)

    new_ctx = make_req_context("new")
    assert (
        manager.prepare_store(
            new_keys, [16, 32], new_ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    manager.complete_store(new_keys, [16, 32], new_ctx, trigger=StoreTrigger.ON_COMPUTE)
    manager.on_request_finished(new_ctx)

    # Physical completion is late, but the logical access is still older.
    manager.complete_store(old_keys, [16, 32], old_ctx, trigger=StoreTrigger.ON_COMPUTE)

    output = manager.prepare_store(
        to_keys([5]), [16], make_req_context("evict"), trigger=StoreTrigger.ON_COMPUTE
    )
    assert output is not None
    assert output.evicted_keys == [old_keys[-1]]


def test_arc_counts_reuse_once_and_keeps_insertions_in_t1():
    manager = make_cpu_manager(num_chunks=4, cache_policy="arc")
    policy = manager._policy
    assert isinstance(policy, ARCCachePolicy)
    prefix = to_keys([1, 2, 3, 4])

    positions = positions_for(prefix)
    seed_ctx = make_req_context("seed")
    assert (
        manager.prepare_store(
            prefix, positions, seed_ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    manager.complete_store(prefix, positions, seed_ctx, trigger=StoreTrigger.ON_COMPUTE)
    # Repeated store offers from the same request must not become ARC hits.
    assert (
        manager.prepare_store(
            prefix, positions, seed_ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    # Nor should an internal read used to cascade the new chunks to a tier.
    manager.prepare_load(prefix, positions, seed_ctx)
    manager.complete_load(prefix, seed_ctx)
    manager.on_request_finished(seed_ctx)

    assert list(policy.t1) == list(reversed(prefix))
    assert not policy.t2

    reuse_ctx = make_req_context("reuse")
    manager.prepare_load(prefix, positions, reuse_ctx)
    manager.complete_load(prefix, reuse_ctx)
    # A duplicate internal pin, as used by tiering cascades, is deduplicated.
    manager.prepare_load(prefix, positions, reuse_ctx)
    manager.complete_load(prefix, reuse_ctx)
    manager.on_request_finished(reuse_ctx)

    assert not policy.t1
    assert list(policy.t2) == list(reversed(prefix))


def test_arc_reuse_wins_if_same_request_later_reinserts_key():
    manager = make_cpu_manager(num_chunks=1, cache_policy="arc")
    policy = manager._policy
    assert isinstance(policy, ARCCachePolicy)
    key_1, key_2 = to_keys([1, 2])

    seed_ctx = make_req_context("seed")
    assert (
        manager.prepare_store([key_1], [16], seed_ctx, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store([key_1], [16], seed_ctx, trigger=StoreTrigger.ON_COMPUTE)
    manager.on_request_finished(seed_ctx)

    reuse_ctx = make_req_context("reuse-and-reinsert")
    manager.prepare_load([key_1], [16], reuse_ctx)
    manager.complete_load([key_1], reuse_ctx)

    other_ctx = make_req_context("evict-reused-key")
    assert (
        manager.prepare_store([key_2], [16], other_ctx, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store([key_2], [16], other_ctx, trigger=StoreTrigger.ON_COMPUTE)
    manager.on_request_finished(other_ctx)

    assert (
        manager.prepare_store([key_1], [16], reuse_ctx, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store([key_1], [16], reuse_ctx, trigger=StoreTrigger.ON_COMPUTE)
    manager.on_request_finished(reuse_ctx)

    assert key_1 not in policy.t1
    assert list(policy.t2) == [key_1]


def test_request_finish_forwards_grouped_deduplicated_accesses(monkeypatch):
    manager = CPUPrimaryTierOffloadingManager(num_chunks=5, mmap_region=None)
    existing = make_offload_key(b"existing", 0)
    group_0_new = make_offload_key(b"group-0-new", 0)
    group_1_head = make_offload_key(b"group-1-head", 1)
    group_1_tail = make_offload_key(b"group-1-tail", 1)

    seed_ctx = make_req_context("seed")
    assert (
        manager.prepare_store(
            [existing], [16], seed_ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    manager.complete_store([existing], [16], seed_ctx, trigger=StoreTrigger.ON_COMPUTE)

    ctx = make_req_context("grouped")
    # Group 1 is observed first, but policy finalization follows group index.
    offered = [group_1_head, existing, group_0_new]
    assert manager.prepare_write(offered, {}, ctx) is not None
    # Later offers extend a group's prefix and may repeat earlier keys.
    offered = [group_0_new, group_1_head, group_1_tail]
    assert manager.prepare_write(offered, {}, ctx) is not None

    received = []

    def on_request_finished(keys, reused_keys, req_context):
        received.append((keys, reused_keys, req_context))

    monkeypatch.setattr(manager._policy, "on_request_finished", on_request_finished)
    manager.on_request_finished(ctx)
    manager.on_request_finished(ctx)

    assert received == [
        (
            [existing, group_0_new, group_1_head, group_1_tail],
            {existing},
            ctx,
        )
    ]


def test_failed_store_records_access_once_and_uses_store_miss_hook(monkeypatch):
    manager = make_cpu_manager(num_chunks=1)
    resident, candidate = to_keys([1, 2])

    seed_ctx = make_req_context("seed")
    assert (
        manager.prepare_store(
            [resident], [16], seed_ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    manager.complete_store([resident], [16], seed_ctx, trigger=StoreTrigger.ON_COMPUTE)

    pin_ctx = make_req_context("pin")
    manager.prepare_load([resident], [16], pin_ctx)

    record_calls = 0
    original_record = manager._record_request_cache_access

    def record_access(*args, **kwargs):
        nonlocal record_calls
        record_calls += 1
        return original_record(*args, **kwargs)

    store_miss_calls = []

    def on_store_miss(keys, req_context):
        store_miss_calls.append((list(keys), req_context))

    finalized = []

    def on_request_finished(keys, reused_keys, req_context):
        finalized.append((keys, reused_keys, req_context))

    monkeypatch.setattr(manager, "_record_request_cache_access", record_access)
    monkeypatch.setattr(manager._policy, "on_store_miss", on_store_miss)
    monkeypatch.setattr(manager._policy, "on_request_finished", on_request_finished)

    ctx = make_req_context("failed-store")
    assert nothing_stored(
        manager.prepare_store(
            [candidate, resident], [16, 32], ctx, trigger=StoreTrigger.ON_COMPUTE
        )
    )
    assert record_calls == 1
    assert store_miss_calls == [([candidate], ctx)]

    manager.on_request_finished(ctx)
    assert finalized == [
        ([candidate, resident], {resident}, ctx),
    ]

    manager.complete_load([resident], pin_ctx)


def test_arc_ghost_hit_adapts_once_per_request_before_insertion():
    manager = make_cpu_manager(num_chunks=2, cache_policy="arc")
    policy = manager._policy
    assert isinstance(policy, ARCCachePolicy)
    keys = to_keys([1, 2, 3])

    seed_ctx = make_req_context("seed")
    assert (
        manager.prepare_store(
            keys[:2], [16, 32], seed_ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    manager.complete_store(
        keys[:2], [16, 32], seed_ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    manager.on_request_finished(seed_ctx)

    evict_ctx = make_req_context("create-ghost")
    output = manager.prepare_store(
        [keys[2]], [16], evict_ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    assert output is not None
    [ghost_key] = output.evicted_keys
    manager.complete_store([keys[2]], [16], evict_ctx, trigger=StoreTrigger.ON_COMPUTE)
    manager.on_request_finished(evict_ctx)
    assert ghost_key in policy.b1

    resident_keys = [key for key in keys if key != ghost_key]
    pin_ctx = make_req_context("pin-residents")
    manager.prepare_load(resident_keys, positions_for(resident_keys), pin_ctx)

    ghost_ctx = make_req_context("ghost-hit")
    target_before = policy.target_t1_size
    assert nothing_stored(
        manager.prepare_store(
            [ghost_key], [16], ghost_ctx, trigger=StoreTrigger.ON_COMPUTE
        )
    )
    target_after_first_offer = policy.target_t1_size
    assert target_after_first_offer > target_before
    assert nothing_stored(
        manager.prepare_store(
            [ghost_key], [16], ghost_ctx, trigger=StoreTrigger.ON_COMPUTE
        )
    )
    assert policy.target_t1_size == target_after_first_offer

    manager.complete_load(resident_keys, pin_ctx)
    output = manager.prepare_store(
        [ghost_key], [16], ghost_ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    assert output is not None
    assert policy.target_t1_size == target_after_first_offer
    manager.complete_store(
        [ghost_key], [16], ghost_ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    manager.on_request_finished(ghost_ctx)
    assert ghost_key in policy.t2
    assert ghost_key not in policy.t1


def test_arc_pending_chunk_is_not_a_frequency_hit():
    manager = make_cpu_manager(num_chunks=2, cache_policy="arc")
    policy = manager._policy
    assert isinstance(policy, ARCCachePolicy)
    key = to_key(1)

    writer_ctx = make_req_context("writer")
    assert (
        manager.prepare_store([key], [16], writer_ctx, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )

    observer_ctx = make_req_context("pending-observer")
    output = manager.prepare_store(
        [key], [16], observer_ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    assert output is not None and not output.keys_to_store
    manager.on_request_finished(observer_ctx)

    chunk = policy.get(key)
    assert chunk is not None and not chunk.is_ready
    assert key in policy.t1
    assert key not in policy.t2


def test_request_key_positions_override_store_observation_order():
    manager = make_cpu_manager(num_chunks=2, cache_policy="lru")
    head, tail = to_keys([1, 2])
    ctx = make_req_context("out-of-order-store")

    # A backfill or partial-tail path may offer a later key first.
    assert (
        manager.prepare_store([tail], [32], ctx, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    assert (
        manager.prepare_store([head], [16], ctx, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.on_request_finished(ctx)
    manager.complete_store([head, tail], [16, 32], ctx, trigger=StoreTrigger.ON_COMPUTE)

    output = manager.prepare_store(
        [to_key(3)],
        [16],
        make_req_context("evict-tail"),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert output is not None
    assert output.evicted_keys == [tail]


def test_request_finish_orders_known_group_when_another_has_no_positions():
    """An unpositioned group precludes global sorting, not the first group's order."""
    manager = CPUPrimaryTierOffloadingManager(num_chunks=3, mmap_region=None)
    head, tail = to_keys([1, 2])
    other = make_offload_key(b"other", 1)
    ctx = make_req_context("backfill")
    trigger = StoreTrigger.ON_COMPUTE
    for key, positions in [(tail, {tail: 32}), (head, {head: 16}), (other, {})]:
        assert manager.prepare_write([key], positions, ctx) is not None
        manager.complete_write([key], positions, ctx)
    manager.on_request_finished(ctx)

    out = manager.prepare_store(
        to_keys([3, 4]), [16, 32], make_req_context("new"), trigger=trigger
    )
    assert out is not None
    assert out.evicted_keys == [other, tail]


def test_request_key_positions_order_tails_across_kv_groups():
    manager = make_cpu_manager(num_chunks=4, cache_policy="lru")
    group_0_head = make_offload_key(b"group-0-head", 0)
    group_0_tail = make_offload_key(b"group-0-tail", 0)
    group_1_head = make_offload_key(b"group-1-head", 1)
    group_1_tail = make_offload_key(b"group-1-tail", 1)
    keys = [group_0_head, group_0_tail, group_1_head, group_1_tail]
    positions = [16, 32, 16, 32]
    ctx = make_req_context("hybrid-groups")

    assert (
        manager.prepare_store(keys, positions, ctx, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store(keys, positions, ctx, trigger=StoreTrigger.ON_COMPUTE)
    manager.on_request_finished(ctx)

    output = manager.prepare_store(
        to_keys([10, 11]),
        [16, 32],
        make_req_context("evict"),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert output is not None
    assert set(output.evicted_keys) == {group_0_tail, group_1_tail}


@pytest.mark.parametrize("cache_policy", ["lru", "arc"])
@pytest.mark.parametrize("batch_size", [1, 2, 3])
@pytest.mark.parametrize("reverse_completion", [False, True])
def test_unfinished_prefix_survives_pressure_across_store_batches(
    cache_policy, batch_size, reverse_completion
):
    """Keep a contiguous prefix while its owner is still generating."""
    manager = make_cpu_manager(num_chunks=8, cache_policy=cache_policy)
    ctx = make_req_context("unfinished")
    groups = [
        [make_offload_key(str(position).encode(), group) for position in range(3)]
        for group in range(2)
    ]
    batches = []
    for start in range(0, 3, batch_size):
        batch = [key for group in groups for key in group[start : start + batch_size]]
        positions = [16, 32, 48][start : start + batch_size] * len(groups)
        assert (
            manager.prepare_store(
                batch, positions, ctx, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        batches.append((batch, positions))
        if not reverse_completion:
            manager.complete_store(
                batch, positions, ctx, trigger=StoreTrigger.ON_COMPUTE
            )
    if reverse_completion:
        for batch, positions in reversed(batches):
            manager.complete_store(
                batch, positions, ctx, trigger=StoreTrigger.ON_COMPUTE
            )

    output = manager.prepare_store(
        to_keys([10, 11, 12, 13]),
        [16, 32, 48, 64],
        make_req_context("B"),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert output is not None
    assert set(output.evicted_keys) == {group[-1] for group in groups}
    for group in groups:
        assert all(
            manager.lookup([key], ctx)[0] is LookupResult.HIT for key in group[:-1]
        )


@pytest.mark.parametrize("cache_policy", ["lru", "arc"])
@pytest.mark.parametrize("writer_ready_first", [True, False])
@pytest.mark.parametrize("sharer_finishes", [False, True])
def test_prefix_offered_while_pending_outlives_new_tail(
    sharer_finishes, writer_ready_first, cache_policy
):
    manager = make_cpu_manager(num_chunks=3, cache_policy=cache_policy)
    head, middle, tail = to_keys([1, 2, 3])
    writer = make_req_context("writer")
    sharer = make_req_context("sharer")
    prefix, prefix_positions = [head, middle], [16, 32]
    trigger = StoreTrigger.ON_COMPUTE

    assert (
        manager.prepare_store(prefix, prefix_positions, writer, trigger=trigger)
        is not None
    )
    if writer_ready_first:
        manager.complete_store(prefix, prefix_positions, writer, trigger=trigger)
    offer = manager.prepare_store(prefix, prefix_positions, sharer, trigger=trigger)
    assert offer is not None and not offer.keys_to_store
    if not writer_ready_first:
        manager.complete_store(prefix, prefix_positions, writer, trigger=trigger)
    manager.on_request_finished(writer)
    assert manager.prepare_store([tail], [48], sharer, trigger=trigger) is not None
    manager.complete_store([tail], [48], sharer, trigger=trigger)
    if sharer_finishes:
        manager.on_request_finished(sharer)

    output = manager.prepare_store(
        [to_key(10)], [16], make_req_context("B"), trigger=trigger
    )
    assert output is not None
    assert output.evicted_keys == [tail]


@pytest.mark.parametrize("cache_policy", ["lru", "arc"])
@pytest.mark.parametrize("reuse_method", ["load", "store"])
def test_unfinished_reused_prefix_outlives_new_tail(reuse_method, cache_policy):
    manager = make_cpu_manager(num_chunks=4, cache_policy=cache_policy)
    head, middle, tail = to_keys([1, 2, 3])
    seed = make_req_context("seed")
    assert (
        manager.prepare_store(
            [head, middle], [16, 32], seed, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    manager.complete_store(
        [head, middle], [16, 32], seed, trigger=StoreTrigger.ON_COMPUTE
    )
    manager.on_request_finished(seed)

    ctx = make_req_context("reuse")
    if reuse_method == "load":
        manager.prepare_load([head, middle], [16, 32], ctx)
        manager.complete_load([middle, head], ctx)
    else:
        assert (
            manager.prepare_store(
                [head, middle], [16, 32], ctx, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
    assert (
        manager.prepare_store([tail], [48], ctx, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store([tail], [48], ctx, trigger=StoreTrigger.ON_COMPUTE)

    output = manager.prepare_store(
        to_keys([10, 11, 12]),
        [16, 32, 48],
        make_req_context("B"),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert output is not None
    assert set(output.evicted_keys) == {middle, tail}
    assert manager.lookup([head], ctx)[0] is LookupResult.HIT


@pytest.mark.parametrize("cache_policy", ["lru", "arc"])
@pytest.mark.parametrize("reuse_method", ["load", "store"])
def test_unfinished_concurrent_reused_prefix_survives_after_writer_finishes(
    cache_policy, reuse_method
):
    """A shared prefix stays head-protected for a sharer after writer finishes."""
    manager = make_cpu_manager(num_chunks=4, cache_policy=cache_policy)
    head, middle, tail = to_keys([1, 2, 3])

    writer = make_req_context("writer")
    assert (
        manager.prepare_store(
            [head, middle], [16, 32], writer, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    manager.complete_store(
        [head, middle], [16, 32], writer, trigger=StoreTrigger.ON_COMPUTE
    )

    sharer = make_req_context("sharer")
    if reuse_method == "load":
        manager.prepare_load([head, middle], [16, 32], sharer)
        manager.complete_load([head, middle], sharer)
    else:
        assert (
            manager.prepare_store(
                [head, middle], [16, 32], sharer, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )

    # Writer only inserted [head, middle], so finishing leaves them in T1.
    manager.on_request_finished(writer)

    assert (
        manager.prepare_store([tail], [48], sharer, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store([tail], [48], sharer, trigger=StoreTrigger.ON_COMPUTE)

    output = manager.prepare_store(
        to_keys([10, 11, 12]),
        [16, 32, 48],
        make_req_context("pressure"),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert output is not None
    assert set(output.evicted_keys) == {middle, tail}
    assert manager.lookup([head], sharer)[0] is LookupResult.HIT


@pytest.mark.parametrize("cache_policy", ["lru", "arc"])
@pytest.mark.parametrize("reuse_method", ["load", "store"])
def test_unfinished_concurrent_shared_prefix_evicts_all_tails_first(
    cache_policy, reuse_method
):
    """While writer and sharer both run, sharer's tail evicts before shared head."""
    manager = make_cpu_manager(num_chunks=2, cache_policy=cache_policy)
    head, tail = to_keys([1, 2])

    writer = make_req_context("writer")
    assert (
        manager.prepare_store([head], [16], writer, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store([head], [16], writer, trigger=StoreTrigger.ON_COMPUTE)

    sharer = make_req_context("sharer")
    if reuse_method == "load":
        manager.prepare_load([head], [16], sharer)
        manager.complete_load([head], sharer)
    else:
        assert (
            manager.prepare_store([head], [16], sharer, trigger=StoreTrigger.ON_COMPUTE)
            is not None
        )

    assert (
        manager.prepare_store([tail], [32], sharer, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store([tail], [32], sharer, trigger=StoreTrigger.ON_COMPUTE)

    output = manager.prepare_store(
        [to_key(10)],
        [16],
        make_req_context("pressure"),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert output is not None
    assert output.evicted_keys == [tail]
    assert manager.lookup([head], sharer)[0] is LookupResult.HIT


@pytest.mark.parametrize("cache_policy", ["lru", "arc"])
def test_unfinished_backfill_orders_by_token_position(cache_policy):
    manager = make_cpu_manager(num_chunks=3, cache_policy=cache_policy)
    head, middle, tail = to_keys([1, 2, 3])
    ctx = make_req_context("backfill")
    for key, position in [(head, 16), (tail, 48), (middle, 32)]:
        assert (
            manager.prepare_store(
                [key], [position], ctx, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        manager.complete_store([key], [position], ctx, trigger=StoreTrigger.ON_COMPUTE)

    output = manager.prepare_store(
        [to_key(4)], [16], make_req_context("B"), trigger=StoreTrigger.ON_COMPUTE
    )
    assert output is not None
    assert output.evicted_keys == [tail]


def test_arc_running_request_ages_as_its_oldest_t1_chunk():
    """Tail-first applies within a running request; requests stay in T1 order."""
    manager = make_cpu_manager(num_chunks=5, cache_policy="arc")
    old_key = to_key(1)
    old = make_req_context("old")
    assert (
        manager.prepare_store([old_key], [16], old, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store([old_key], [16], old, trigger=StoreTrigger.ON_COMPUTE)

    head, middle, tail = to_keys([2, 3, 4])
    running = make_req_context("running")
    for batch, positions in [([head], [16]), ([middle, tail], [32, 48])]:
        assert (
            manager.prepare_store(
                batch, positions, running, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        manager.complete_store(
            batch, positions, running, trigger=StoreTrigger.ON_COMPUTE
        )

    newer_key = to_key(5)
    newer = make_req_context("newer")
    assert (
        manager.prepare_store([newer_key], [16], newer, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store([newer_key], [16], newer, trigger=StoreTrigger.ON_COMPUTE)

    output = manager.prepare_store(
        to_keys([10, 11, 12]),
        [16, 32, 48],
        make_req_context("B"),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert output is not None
    assert output.evicted_keys == [old_key, tail, middle]
    assert manager.lookup([head], running)[0] is LookupResult.HIT
    assert manager.lookup([newer_key], newer)[0] is LookupResult.HIT


def test_arc_running_request_can_be_evicted_entirely():
    manager = make_cpu_manager(num_chunks=2, cache_policy="arc")
    head, tail = to_keys([1, 2])
    running = make_req_context("running")
    assert (
        manager.prepare_store(
            [head, tail], [16, 32], running, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    manager.complete_store(
        [head, tail], [16, 32], running, trigger=StoreTrigger.ON_COMPUTE
    )

    output = manager.prepare_store(
        to_keys([10, 11]),
        [16, 32],
        make_req_context("B"),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert output is not None
    assert output.evicted_keys == [tail, head]


@pytest.mark.parametrize("pin_tail", [False, True])
def test_arc_repeated_pressure_does_not_rescan_evicted_chunks(pin_tail):
    class CountingList(list):
        reads = 0

        def __getitem__(self, index):
            CountingList.reads += 1
            return super().__getitem__(index)

    num_keys = 128
    manager = make_cpu_manager(num_chunks=num_keys, cache_policy="arc")
    policy = manager._policy
    assert isinstance(policy, ARCCachePolicy)
    keys = to_keys(list(range(num_keys)))
    positions = [16 * i for i in range(1, num_keys + 1)]
    running = make_req_context("running")
    manager.prepare_store(
        keys[:1], positions[:1], running, trigger=StoreTrigger.ON_COMPUTE
    )
    state = policy._running_by_request[running.req_id]
    state.entries = CountingList(state.entries)
    assert (
        manager.prepare_store(
            keys[1:], positions[1:], running, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    manager.complete_store(keys, positions, running, trigger=StoreTrigger.ON_COMPUTE)
    evictable = keys
    if pin_tail:
        manager.prepare_load(keys[-1:], positions[-1:], make_req_context("pin"))
        evictable = keys[:-1]

    for i in range(len(evictable) - 1):
        output = manager.prepare_store(
            [to_key(1000 + i)],
            [16],
            make_req_context(f"{i}"),
            trigger=StoreTrigger.ON_COMPUTE,
        )
        assert output is not None
        assert output.evicted_keys == [evictable[-1 - i]]
    assert CountingList.reads <= 16 * num_keys


def test_arc_running_request_chunk_promoted_to_t2_leaves_its_t1_order():
    manager = make_cpu_manager(num_chunks=3, cache_policy="arc")
    policy = manager._policy
    assert isinstance(policy, ARCCachePolicy)
    head, middle, tail = to_keys([1, 2, 3])
    running = make_req_context("running")
    assert (
        manager.prepare_store(
            [head, middle, tail], [16, 32, 48], running, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    manager.complete_store(
        [head, middle, tail], [16, 32, 48], running, trigger=StoreTrigger.ON_COMPUTE
    )

    reader = make_req_context("reader")
    manager.prepare_load([middle], [32], reader)
    manager.complete_load([middle], reader)
    manager.on_request_finished(reader)
    assert middle in policy.t2
    pin = make_req_context("pin")
    manager.prepare_load([tail], [48], pin)

    output = manager.prepare_store(
        [to_key(10)], [16], make_req_context("B"), trigger=StoreTrigger.ON_COMPUTE
    )
    assert output is not None
    assert output.evicted_keys == [head]
    manager.complete_load([tail], pin)


def test_arc_request_finishing_after_reset_ignores_pre_reset_chunks():
    manager = make_cpu_manager(num_chunks=1, cache_policy="arc")
    head, tail = to_keys([1, 2])
    running = make_req_context("running")
    assert (
        manager.prepare_store([head], [16], running, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store([head], [16], running, trigger=StoreTrigger.ON_COMPUTE)
    manager.reset_cache()

    other = make_req_context("other")
    other_key = to_key(9)
    assert (
        manager.prepare_store([other_key], [16], other, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store([other_key], [16], other, trigger=StoreTrigger.ON_COMPUTE)
    manager.prepare_load([other_key], [16], other)
    assert nothing_stored(
        manager.prepare_store([tail], [32], running, trigger=StoreTrigger.ON_COMPUTE)
    )
    manager.on_request_finished(running)
    manager.complete_load([other_key], other)
    assert manager.lookup([other_key], other)[0] is LookupResult.HIT


def test_arc_reused_request_id_starts_with_clean_running_state():
    manager = make_cpu_manager(num_chunks=2, cache_policy="arc")
    first_key, second_key = to_keys([1, 2])
    first = make_req_context("req")
    assert (
        manager.prepare_store([first_key], [16], first, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store([first_key], [16], first, trigger=StoreTrigger.ON_COMPUTE)
    manager.on_request_finished(first)

    second = make_req_context("req")
    assert (
        manager.prepare_store(
            [second_key], [32], second, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    manager.complete_store([second_key], [32], second, trigger=StoreTrigger.ON_COMPUTE)
    manager.on_request_finished(second)
    assert manager.lookup([second_key], second)[0] is LookupResult.HIT


@pytest.mark.parametrize("req_c_loads_k1", [True, False])
def test_arc_shared_prefix_tree_drains_all_running_branches_before_prefix(
    req_c_loads_k1: bool,
):
    """Evicting a shared T1 prefix drains every running branch tail-first."""
    k1, k_a, k_b, k_c, k_newer = to_keys([1, 2, 3, 4, 5])

    def build_manager():
        manager = make_cpu_manager(num_chunks=5, cache_policy="arc")
        req_a = make_req_context("req_a")
        assert (
            manager.prepare_store(
                [k1, k_a], [16, 32], req_a, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        manager.complete_store(
            [k1, k_a], [16, 32], req_a, trigger=StoreTrigger.ON_COMPUTE
        )

        req_b = make_req_context("req_b")
        manager.prepare_load([k1], [16], req_b)
        manager.complete_load([k1], req_b)
        assert (
            manager.prepare_store([k_b], [32], req_b, trigger=StoreTrigger.ON_COMPUTE)
            is not None
        )
        manager.complete_store([k_b], [32], req_b, trigger=StoreTrigger.ON_COMPUTE)

        req_c = make_req_context("req_c")
        req_c_load_keys = [k1, k_b] if req_c_loads_k1 else [k_b]
        req_c_load_positions = [16, 32] if req_c_loads_k1 else [32]
        manager.prepare_load(req_c_load_keys, req_c_load_positions, req_c)
        manager.complete_load(req_c_load_keys, req_c)
        assert (
            manager.prepare_store([k_c], [48], req_c, trigger=StoreTrigger.ON_COMPUTE)
            is not None
        )
        manager.complete_store([k_c], [48], req_c, trigger=StoreTrigger.ON_COMPUTE)

        req_newer = make_req_context("req_newer")
        assert (
            manager.prepare_store(
                [k_newer], [16], req_newer, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        manager.complete_store(
            [k_newer], [16], req_newer, trigger=StoreTrigger.ON_COMPUTE
        )
        return manager, req_a, req_b, req_c, req_newer

    # Evict 3 chunks: all branch suffixes (k_a, k_c, k_b) leave before k1.
    manager, req_a, _, _, req_newer = build_manager()
    output = manager.prepare_store(
        to_keys([10, 11, 12]),
        [16, 32, 48],
        make_req_context("pressure-3"),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert output is not None
    assert output.evicted_keys == [k_a, k_c, k_b]
    assert manager.lookup([k1], req_a)[0] is LookupResult.HIT
    assert manager.lookup([k_newer], req_newer)[0] is LookupResult.HIT

    # Evict 4 chunks: k1 leaves only after all branches; req_newer survives.
    manager, _, _, _, req_newer = build_manager()
    output = manager.prepare_store(
        to_keys([10, 11, 12, 13]),
        [16, 32, 48, 64],
        make_req_context("pressure-4"),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert output is not None
    assert output.evicted_keys == [k_a, k_c, k_b, k1]
    assert manager.lookup([k_newer], req_newer)[0] is LookupResult.HIT

    # Pinned intermediate k_b is skipped while draining k_a, k_c, then k1.
    manager, _, _, _, _ = build_manager()
    pin = make_req_context("pin")
    manager.prepare_load([k_b], [32], pin)
    output = manager.prepare_store(
        to_keys([10, 11, 12]),
        [16, 32, 48],
        make_req_context("pressure-pin"),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert output is not None
    assert output.evicted_keys == [k_a, k_c, k1]

    # Protected intermediate k_b (in the store offer) still drains k_c before k1.
    manager, _, _, _, _ = build_manager()
    output = manager.prepare_store(
        [k_b, *to_keys([10, 11, 12])],
        [32, 48, 64, 80],
        make_req_context("pressure-protected"),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert output is not None
    assert output.evicted_keys == [k_a, k_c, k1]

    # Retained intermediate k_b (lease_cnt > 0) still drains non-retained k_c before k1.
    manager, _, _, _, _ = build_manager()
    set_lease_count(manager._policy, k_b, 1)
    output = manager.prepare_store(
        to_keys([10, 11, 12]),
        [16, 32, 48],
        make_req_context("pressure-retained"),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert output is not None
    assert output.evicted_keys == [k_a, k_c, k1]

    # Second pass: retained=True clears owners_scanned and drains k_c before k_b.
    manager, _, _, _, _ = build_manager()
    set_lease_count(manager._policy, k_b, 1)
    set_lease_count(manager._policy, k_c, 1)
    output = manager.prepare_store(
        to_keys([10, 11, 12, 13]),
        [16, 32, 48, 64],
        make_req_context("pressure-retained-pass"),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert output is not None
    assert output.evicted_keys == [k_a, k1, k_newer, k_c]


def test_arc_shared_prefix_tree_does_not_treat_queued_siblings_as_cycles():
    """Pushing one owner at a time keeps active_states to the DFS ancestor chain."""
    k_a, k_b, k_e, k_c, k_d, k_newer = to_keys([1, 2, 3, 4, 5, 6])

    def build_manager():
        manager = make_cpu_manager(num_chunks=6, cache_policy="arc")
        r1 = make_req_context("r1")
        assert (
            manager.prepare_store(
                [k_a, k_b], [16, 32], r1, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        manager.complete_store(
            [k_a, k_b], [16, 32], r1, trigger=StoreTrigger.ON_COMPUTE
        )

        r2 = make_req_context("r2")
        manager.prepare_load([k_a], [16], r2)
        manager.complete_load([k_a], r2)
        assert (
            manager.prepare_store(
                [k_e, k_c], [32, 48], r2, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        manager.complete_store(
            [k_e, k_c], [32, 48], r2, trigger=StoreTrigger.ON_COMPUTE
        )

        r3 = make_req_context("r3")
        manager.prepare_load([k_a, k_e], [16, 32], r3)
        manager.complete_load([k_a, k_e], r3)
        assert (
            manager.prepare_store([k_d], [48], r3, trigger=StoreTrigger.ON_COMPUTE)
            is not None
        )
        manager.complete_store([k_d], [48], r3, trigger=StoreTrigger.ON_COMPUTE)

        r_newer = make_req_context("r_newer")
        assert (
            manager.prepare_store(
                [k_newer], [16], r_newer, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        manager.complete_store(
            [k_newer], [16], r_newer, trigger=StoreTrigger.ON_COMPUTE
        )
        return manager, r1, r2, r_newer

    manager, r1, r2, r_newer = build_manager()
    output = manager.prepare_store(
        to_keys([10, 11, 12]),
        [16, 32, 48],
        make_req_context("pressure-3"),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert output is not None
    assert output.evicted_keys == [k_b, k_c, k_d]
    assert manager.lookup([k_e], r2)[0] is LookupResult.HIT
    assert manager.lookup([k_a], r1)[0] is LookupResult.HIT
    assert manager.lookup([k_newer], r_newer)[0] is LookupResult.HIT

    manager, _, _, r_newer = build_manager()
    output = manager.prepare_store(
        to_keys([10, 11, 12, 13, 14]),
        [16, 32, 48, 64, 80],
        make_req_context("pressure-5"),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert output is not None
    assert output.evicted_keys == [k_b, k_c, k_d, k_e, k_a]
    assert manager.lookup([k_newer], r_newer)[0] is LookupResult.HIT


class _CountingOwners(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = 0
        self.steps = 0

    def items(self):
        self.calls += 1
        for item in super().items():
            self.steps += 1
            yield item


def test_arc_shared_prefix_does_not_rescan_owners():
    """Resuming a shared T1 key advances its owner scan without restarting."""
    num_sharers = 64
    manager = make_cpu_manager(num_chunks=num_sharers + 2, cache_policy="arc")
    policy = manager._policy
    assert isinstance(policy, ARCCachePolicy)

    k_shared = to_key(0)
    k_tails = to_keys(list(range(1, num_sharers + 1)))
    k_newer = to_key(num_sharers + 1)

    r0 = make_req_context("r0")
    assert (
        manager.prepare_store(
            [k_shared, k_tails[0]], [16, 32], r0, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    manager.complete_store(
        [k_shared, k_tails[0]], [16, 32], r0, trigger=StoreTrigger.ON_COMPUTE
    )

    for i in range(1, num_sharers):
        sharer = make_req_context(f"r{i}")
        manager.prepare_load([k_shared], [16], sharer)
        manager.complete_load([k_shared], sharer)
        assert (
            manager.prepare_store(
                [k_tails[i]], [32], sharer, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        manager.complete_store(
            [k_tails[i]], [32], sharer, trigger=StoreTrigger.ON_COMPUTE
        )

    r_newer = make_req_context("r_newer")
    assert (
        manager.prepare_store([k_newer], [16], r_newer, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store([k_newer], [16], r_newer, trigger=StoreTrigger.ON_COMPUTE)

    counted = _CountingOwners(policy._running[k_shared])
    policy._running[k_shared] = counted

    pressure = to_keys(list(range(1000, 1000 + num_sharers + 1)))
    output = manager.prepare_store(
        pressure,
        positions_for(pressure),
        make_req_context("pressure"),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert output is not None
    assert output.evicted_keys == [*k_tails, k_shared]
    assert manager.lookup([k_newer], r_newer)[0] is LookupResult.HIT
    # Once in take_tail() (resumed via owner_iters) and once in _release_running().
    assert counted.calls == 2
    assert counted.steps == 2 * num_sharers


def test_arc_ineligible_shared_prefix_does_not_rescan_owners():
    """An ineligible shared intermediate scans its owner list once per pass."""
    num_sharers = 16
    manager = make_cpu_manager(num_chunks=num_sharers + 3, cache_policy="arc")
    policy = manager._policy
    assert isinstance(policy, ARCCachePolicy)

    k1 = to_key(0)
    k_b = to_key(1)
    k_tails = to_keys(list(range(2, num_sharers + 2)))
    k_newer = to_key(num_sharers + 2)

    r0 = make_req_context("r0")
    assert (
        manager.prepare_store(
            [k1, k_b, k_tails[0]], [16, 32, 48], r0, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    manager.complete_store(
        [k1, k_b, k_tails[0]], [16, 32, 48], r0, trigger=StoreTrigger.ON_COMPUTE
    )

    for i in range(1, num_sharers):
        sharer = make_req_context(f"r{i}")
        manager.prepare_load([k1, k_b], [16, 32], sharer)
        manager.complete_load([k1, k_b], sharer)
        assert (
            manager.prepare_store(
                [k_tails[i]], [48], sharer, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        manager.complete_store(
            [k_tails[i]], [48], sharer, trigger=StoreTrigger.ON_COMPUTE
        )

    r_newer = make_req_context("r_newer")
    assert (
        manager.prepare_store([k_newer], [16], r_newer, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store([k_newer], [16], r_newer, trigger=StoreTrigger.ON_COMPUTE)

    # Pin through an existing owner to keep exactly num_sharers owners.
    manager.prepare_load([k_b], [32], r0)
    counted = _CountingOwners(policy._running[k_b])
    policy._running[k_b] = counted

    pressure = to_keys(list(range(1000, 1000 + num_sharers + 1)))
    output = manager.prepare_store(
        pressure,
        positions_for(pressure),
        make_req_context("pressure"),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert output is not None
    assert output.evicted_keys == [*k_tails, k1]
    assert manager.lookup([k_newer], r_newer)[0] is LookupResult.HIT
    assert counted.calls == 1
    assert counted.steps == num_sharers


def test_arc_sharer_finishing_promotes_shared_t1_without_corrupting_writer():
    """Sharer promoting a shared T1 key cleans all remaining running owners."""
    manager = make_cpu_manager(num_chunks=3, cache_policy="arc")
    policy = manager._policy
    assert isinstance(policy, ARCCachePolicy)
    k1, k2, k_new = to_keys([1, 2, 3])

    writer = make_req_context("writer")
    assert (
        manager.prepare_store(
            [k1, k2], [16, 32], writer, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    manager.complete_store([k1, k2], [16, 32], writer, trigger=StoreTrigger.ON_COMPUTE)

    sharer = make_req_context("sharer")
    manager.prepare_load([k1], [16], sharer)
    manager.complete_load([k1], sharer)
    manager.on_request_finished(sharer)

    assert k1 in policy.t2
    assert k1 not in policy._running

    # Fill remaining free slot, then force eviction of writer's T1 chunk k2.
    fill = make_req_context("fill")
    assert (
        manager.prepare_store([k_new], [16], fill, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store([k_new], [16], fill, trigger=StoreTrigger.ON_COMPUTE)
    output = manager.prepare_store(
        [to_key(10)],
        [16],
        make_req_context("pressure"),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert output is not None
    assert output.evicted_keys == [k2]
    manager.on_request_finished(writer)


def test_lru_failed_store_retry_preserves_prefix_order():
    manager = make_cpu_manager(num_chunks=2)
    head, tail = to_keys([1, 2])
    ctx = make_req_context("retry")
    assert (
        manager.prepare_store([head], [16], ctx, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store(
        [head], [16], ctx, trigger=StoreTrigger.ON_COMPUTE, success=False
    )
    for key, position in [(head, 16), (tail, 32)]:
        assert (
            manager.prepare_store(
                [key], [position], ctx, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        manager.complete_store([key], [position], ctx, trigger=StoreTrigger.ON_COMPUTE)

    output = manager.prepare_store(
        [to_key(3)], [16], make_req_context("B"), trigger=StoreTrigger.ON_COMPUTE
    )
    assert output is not None
    assert output.evicted_keys == [tail]


def test_lru_reset_discards_unfinished_request_recency():
    manager = make_cpu_manager(num_chunks=2)
    head = to_key(1)
    ctx = make_req_context("resumed")
    assert (
        manager.prepare_store([head], [16], ctx, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store([head], [16], ctx, trigger=StoreTrigger.ON_COMPUTE)
    manager.reset_cache()

    other_key = to_key(9)
    other = make_req_context("other")
    assert (
        manager.prepare_store([other_key], [16], other, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store([other_key], [16], other, trigger=StoreTrigger.ON_COMPUTE)
    assert (
        manager.prepare_store([head], [16], ctx, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store([head], [16], ctx, trigger=StoreTrigger.ON_COMPUTE)

    output = manager.prepare_store(
        [to_key(10)], [16], make_req_context("B"), trigger=StoreTrigger.ON_COMPUTE
    )
    assert output is not None
    assert output.evicted_keys == [other_key]


def test_lru_reused_request_id_gets_a_new_rank():
    manager = make_cpu_manager(num_chunks=2)
    old_key, finished_key, running_key = to_keys([1, 2, 3])
    first = make_req_context("req")
    other = make_req_context("other")
    for ctx, key in ((first, old_key), (other, finished_key)):
        assert (
            manager.prepare_store([key], [16], ctx, trigger=StoreTrigger.ON_COMPUTE)
            is not None
        )
        manager.complete_store([key], [16], ctx, trigger=StoreTrigger.ON_COMPUTE)
        manager.on_request_finished(ctx)

    # Still running, so it ranks newer than the finished request.
    running = make_req_context("req")
    output = manager.prepare_store(
        [running_key], [16], running, trigger=StoreTrigger.ON_COMPUTE
    )
    assert output is not None
    assert output.evicted_keys == [old_key]
    manager.complete_store(
        [running_key], [16], running, trigger=StoreTrigger.ON_COMPUTE
    )

    output = manager.prepare_store(
        [to_key(4)], [16], make_req_context("new"), trigger=StoreTrigger.ON_COMPUTE
    )
    assert output is not None
    assert output.evicted_keys == [finished_key]


def test_older_lru_request_does_not_demote_a_newer_shared_access():
    manager = make_cpu_manager(num_chunks=3)
    pinned, cold, shared = to_keys([1, 2, 3])
    old = make_req_context("old")
    for context, key, position in [
        (old, pinned, 16),
        (make_req_context("cold"), cold, 16),
        (make_req_context("newer"), shared, 32),
    ]:
        assert (
            manager.prepare_store(
                [key], [position], context, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        manager.complete_store(
            [key], [position], context, trigger=StoreTrigger.ON_COMPUTE
        )
    manager.prepare_load([pinned], [16], old)
    manager.prepare_load([shared], [32], old)
    manager.complete_load([shared], old)
    output = manager.prepare_store(
        [to_key(4)], [16], make_req_context("pressure"), trigger=StoreTrigger.ON_COMPUTE
    )
    assert output is not None
    assert output.evicted_keys == [cold]
    manager.complete_load([pinned], old)


@pytest.mark.parametrize("ready_on_insert", [False, True])
def test_lru_insert_orders_positioned_chunks_without_followup_access(ready_on_insert):
    """Insertion alone orders new chunks, including out-of-order backfills."""
    policy = LRUCachePolicy(cache_capacity=3)
    head, middle, tail = to_keys([1, 2, 3])
    ctx = make_req_context("insert")
    positions = {head: 16, middle: 32, tail: 48}
    for chunk_id, key in enumerate([head, tail, middle]):
        chunk = ChunkStatus(chunk_id)
        if ready_on_insert:
            chunk.ref_cnt = 0
        policy.insert(key, chunk, positions[key], ctx)
        if not ready_on_insert:
            chunk.ref_cnt = 0
            policy.mark_evictable([key])

    evicted = policy.evict(2, set())
    assert evicted is not None
    assert [key for key, _ in evicted] == [tail, middle]
    assert policy.get(head) is not None


def test_store_trigger_and_success_are_keyword_only():
    manager = CPUOffloadingManager(num_chunks=4)
    keys = to_keys([1])
    with pytest.raises(TypeError):
        manager.prepare_store(  # type: ignore[misc]  # ty: ignore[missing-argument]
            keys,
            [16],
            _EMPTY_REQ_CTX,
            StoreTrigger.ON_COMPUTE,  # ty: ignore[too-many-positional-arguments]
        )
    assert manager.prepare_store(
        keys, [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE
    )
    with pytest.raises(TypeError):
        manager.complete_store(  # type: ignore[misc]  # ty: ignore[missing-argument]
            keys,
            [16],
            _EMPTY_REQ_CTX,
            StoreTrigger.ON_COMPUTE,  # ty: ignore[too-many-positional-arguments]
        )
    manager.complete_store(keys, [16], _EMPTY_REQ_CTX, trigger=StoreTrigger.ON_COMPUTE)


@pytest.mark.parametrize("cache_policy", ["lru", "arc"])
def test_mixed_keys_free_every_rank_slot_on_eviction(cache_policy):
    manager = CPUOffloadingManager(
        3,
        cache_policy,
        group_slot_layouts=slot_layouts({0: 1, 9: 2}, {9: (0, 0, 0, 1)}),
    )
    ctx = make_req_context("initial")
    trigger = StoreTrigger.ON_COMPUTE
    replicated = make_offload_key(b"replica", 0)
    split = make_offload_key(b"split", 9)
    out = manager.prepare_store([replicated, split], [16, 16], ctx, trigger=trigger)
    assert out is not None and out.keys_to_store == [replicated, split]
    assert isinstance(out.store_spec, CPULoadStoreSpec)
    slots = out.store_spec.rank_chunk_ids
    assert slots is not None
    assert slots.shape == (4, 2)
    assert len(set(slots[:, 0])) == 1
    assert len(set(slots[:, 1])) == 2
    assert len(set(slots.flatten())) == 3
    assert manager.get_num_available_chunks() == 0
    stats = manager.get_stats()
    assert flatten_stats(stats)[CPUOffloadingMetrics.CPU_CACHE_WRITE_USAGE_PERC] == 1
    manager.complete_store([replicated, split], [16, 16], ctx, trigger=trigger)
    manager.on_request_finished(ctx)

    # Pin the replica, so replacing a single slot must evict the split key.
    load = manager.prepare_load([replicated], [16], ctx)
    replacement = make_offload_key(b"new", 0)
    out = manager.prepare_store(
        [replacement], [32], make_req_context("new"), trigger=trigger
    )
    assert out is not None and out.evicted_keys == [split]
    assert isinstance(out.store_spec, CPULoadStoreSpec)
    # The replica has one slot, so every rank reads its block id.
    assert isinstance(load, CPULoadStoreSpec) and load.rank_chunk_ids is None
    assert manager.lookup([split], ctx)[0] is LookupResult.MISS
    assert out.store_spec.block_ids[0] in slots[:, 1]
    assert manager.get_num_available_chunks() == 1
    assert load.block_ids.tolist() == [slots[0, 0]]
    manager.complete_load([replicated], ctx)
    manager.complete_store([replacement], [32], ctx, trigger=trigger)
    manager.reset_cache()
    assert manager.get_num_available_chunks() == 3
    out = manager.prepare_store(
        [split, replicated], [16, 16], make_req_context("reset"), trigger=trigger
    )
    assert out is not None and out.keys_to_store == [split, replicated]
    assert isinstance(out.store_spec, CPULoadStoreSpec)
    assert out.store_spec.rank_chunk_ids is not None
    assert len(set(out.store_spec.rank_chunk_ids.flatten())) == 3


@pytest.mark.parametrize("cache_policy", ["lru", "arc"])
def test_mixed_partial_admission_preserves_each_groups_retry_cut(cache_policy):
    manager = CPUOffloadingManager(
        4, cache_policy, group_slot_layouts=slot_layouts({0: 1, 1: 2})
    )
    trigger = StoreTrigger.ON_COMPUTE
    replica = [make_offload_key(bytes([i]), 0) for i in range(3)]
    split = [make_offload_key(bytes([i]), 1) for i in range(2)]
    keys = replica + split
    positions = [16, 32, 48, 16, 32]
    ctx = make_req_context("partial")
    out = manager.prepare_store(keys, positions, ctx, trigger=trigger)
    assert out is not None
    assert out.keys_to_store == replica[:2] + split[:1]
    assert out.keys_to_retry == replica[2:] + split[1:]
    assert isinstance(out.store_spec, CPULoadStoreSpec)
    assert out.store_spec.rank_chunk_ids is not None
    assert len(set(out.store_spec.rank_chunk_ids.flatten())) == 4
    # A pending key protects every slot; a failed store releases every slot.
    retry = manager.prepare_store([split[1]], [32], ctx, trigger=trigger)
    assert retry is not None and retry.keys_to_retry == [split[1]]
    manager.complete_store(
        out.keys_to_store, [16, 32, 16], ctx, trigger=trigger, success=False
    )
    assert manager.get_num_available_chunks() == 4
    retry = manager.prepare_store(split, [16, 32], ctx, trigger=trigger)
    assert retry is not None and retry.keys_to_store == split
    assert isinstance(retry.store_spec, CPULoadStoreSpec)
    assert retry.store_spec.rank_chunk_ids is not None
    assert len(set(retry.store_spec.rank_chunk_ids.flatten())) == 4


@pytest.mark.parametrize("cache_policy", ["lru", "arc"])
def test_weighted_policy_eviction_is_atomic_when_slots_are_protected(cache_policy):
    policy = {"lru": LRUCachePolicy, "arc": ARCCachePolicy}[cache_policy](5)
    keys = to_keys([1, 2])
    for key, count in zip(keys, (1, 4)):
        chunk = ChunkStatus(count, num_slots=count)
        policy.insert(key, chunk, None, _EMPTY_REQ_CTX)
        chunk.ref_cnt = 0
        policy.mark_evictable([key])
    assert policy.evict(2, {keys[1]}) is None
    assert all(policy.get(key) is not None for key in keys)
    evicted = policy.evict(2, set())
    assert evicted is not None
    assert sum(chunk.num_slots for _, chunk in evicted) >= 2
    assert keys[1] in [key for key, _ in evicted]


def test_arc_partition_target_counts_physical_slots():
    policy = ARCCachePolicy(5)
    split, replica = to_keys([1, 2])
    split_chunk = ChunkStatus(0, num_slots=4)
    replica_chunk = ChunkStatus(4)
    split_chunk.ref_cnt = replica_chunk.ref_cnt = 0
    ctx = make_req_context("arc-slots")
    policy.insert(split, split_chunk, None, ctx)
    policy.insert(replica, replica_chunk, None, ctx)
    policy.on_request_finished([split, replica], {replica}, ctx)
    policy.target_t1_size = 4

    evicted = policy.evict(1, set())

    assert evicted == [(split, split_chunk)]


def test_on_new_request_lazily_allocates_request_access_state(monkeypatch):
    """Miss-only requests avoid allocating _RequestCacheAccess on arrival."""
    manager = CPUOffloadingManager(num_chunks=4)
    policy_finishes: list[str] = []
    orig_finish = manager._policy.on_request_finished

    def spy_finish(keys, reused_keys, req_context):
        policy_finishes.append(req_context.req_id)
        return orig_finish(keys, reused_keys, req_context)

    monkeypatch.setattr(manager._policy, "on_request_finished", spy_finish)

    miss_ctx = make_req_context("miss-only")
    manager.on_new_request(miss_ctx)
    assert "miss-only" not in manager._request_accesses
    assert manager.lookup(to_keys([1]), miss_ctx) == [LookupResult.MISS]
    manager.on_request_finished(miss_ctx)
    assert "miss-only" not in manager._request_accesses
    assert policy_finishes == []

    # A request that stores still allocates lazily and finalizes via the policy.
    store_ctx = make_req_context("writer")
    manager.on_new_request(store_ctx)
    assert "writer" not in manager._request_accesses
    output = manager.prepare_store(
        to_keys([1]), [16], store_ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    assert output is not None
    assert "writer" in manager._request_accesses
    manager.complete_store(
        to_keys([1]), [16], store_ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    manager.on_request_finished(store_ctx)
    assert "writer" not in manager._request_accesses
    assert policy_finishes == ["writer"]


def test_prepare_load_transfers_full_commit_pins_without_drop_refs(monkeypatch):
    manager = make_cpu_manager(num_chunks=4)
    keys = to_keys([1, 2, 3])
    positions = [16, 32, 48]
    _store_ready(manager, keys)
    stored_ids = [manager._policy.get(k).chunk_id for k in keys]
    ctx = make_req_context("reader")

    committed = manager.commit_hits(keys, positions, ctx)
    assert committed is not None and committed.readable
    assert ctx.req_id in manager._commit_pins

    drop_calls: list[list[OffloadKey]] = []
    pin_calls: list[OffloadKey] = []
    orig_drop_refs = manager._drop_refs
    orig_pin = manager._pin

    def spy_drop_refs(dropped):
        drop_calls.append(list(dropped))
        return orig_drop_refs(dropped)

    def spy_pin(key, chunk):
        pin_calls.append(key)
        return orig_pin(key, chunk)

    monkeypatch.setattr(manager, "_drop_refs", spy_drop_refs)
    monkeypatch.setattr(manager, "_pin", spy_pin)

    spec = manager.prepare_load(keys, positions, ctx)
    verify_load_output(spec, stored_ids)
    assert drop_calls == []
    assert pin_calls == []
    assert ctx.req_id not in manager._commit_pins
    for key in keys:
        chunk = manager._policy.get(key)
        assert chunk is not None and chunk.ref_cnt == 1
        assert manager.is_evictable(key) is False

    manager.complete_load(keys, ctx)
    for key in keys:
        chunk = manager._policy.get(key)
        assert chunk is not None and chunk.ref_cnt == 0
        assert manager.is_evictable(key) is True


def test_prepare_load_subset_releases_unclaimed_commit_pins(monkeypatch):
    manager = make_cpu_manager(num_chunks=4)
    k1, k2, k3 = to_keys([1, 2, 3])
    _store_ready(manager, [k1, k2, k3])
    ctx = make_req_context("subset")

    committed = manager.commit_hits([k1, k2, k3], [16, 32, 48], ctx)
    assert committed is not None and committed.readable

    drop_calls: list[set[OffloadKey]] = []
    orig_drop_refs = manager._drop_refs

    def spy_drop_refs(dropped):
        drop_calls.append(set(dropped))
        return orig_drop_refs(dropped)

    monkeypatch.setattr(manager, "_drop_refs", spy_drop_refs)

    manager.prepare_load([k1, k2], [16, 32], ctx)
    assert drop_calls == [{k3}]
    assert ctx.req_id not in manager._commit_pins
    assert manager._policy.get(k1).ref_cnt == 1
    assert manager._policy.get(k2).ref_cnt == 1
    assert manager._policy.get(k3).ref_cnt == 0
    assert manager.is_evictable(k1) is False
    assert manager.is_evictable(k2) is False
    assert manager.is_evictable(k3) is True

    manager.complete_load([k1, k2], ctx)
    assert manager.is_evictable(k1) is True
    assert manager.is_evictable(k2) is True


def test_prepare_load_duplicate_keys_pin_extra_references(monkeypatch):
    manager = make_cpu_manager(num_chunks=2)
    [key] = to_keys([1])
    _store_ready(manager, [key])
    ctx = make_req_context("dup")
    assert manager.commit_hits([key], [16], ctx) is not None

    drop_calls: list[list[OffloadKey]] = []
    orig_drop_refs = manager._drop_refs

    def spy_drop_refs(dropped):
        drop_calls.append(list(dropped))
        return orig_drop_refs(dropped)

    monkeypatch.setattr(manager, "_drop_refs", spy_drop_refs)

    manager.prepare_load([key, key], [16, 16], ctx)
    assert drop_calls == []
    assert manager._policy.get(key).ref_cnt == 2
    assert manager.is_evictable(key) is False

    manager.complete_load([key], ctx)
    assert manager._policy.get(key).ref_cnt == 1
    assert manager.is_evictable(key) is False

    manager.complete_load([key], ctx)
    assert manager._policy.get(key).ref_cnt == 0
    assert manager.is_evictable(key) is True


def test_prepare_load_without_commit_and_concurrent_shared_key():
    manager = make_cpu_manager(num_chunks=4)
    k1, k2 = to_keys([1, 2])
    _store_ready(manager, [k1, k2])

    no_commit_ctx = make_req_context("no-commit")
    manager.prepare_load([k1, k2], [16, 32], no_commit_ctx)
    assert manager._policy.get(k1).ref_cnt == 1
    assert manager._policy.get(k2).ref_cnt == 1
    manager.complete_load([k1, k2], no_commit_ctx)
    assert manager.is_evictable(k1) is True
    assert manager.is_evictable(k2) is True

    req_a = make_req_context("req-a")
    req_b = make_req_context("req-b")
    assert manager.commit_hits([k1, k2], [16, 32], req_a) is not None
    assert manager.commit_hits([k1], [16], req_b) is not None
    assert manager._policy.get(k1).ref_cnt == 2
    assert manager._policy.get(k2).ref_cnt == 1

    manager.prepare_load([k1, k2], [16, 32], req_a)
    assert manager._policy.get(k1).ref_cnt == 2
    assert manager._policy.get(k2).ref_cnt == 1

    manager.prepare_load([k1], [16], req_b)
    assert manager._policy.get(k1).ref_cnt == 2

    manager.complete_load([k1, k2], req_a)
    assert manager._policy.get(k1).ref_cnt == 1
    assert manager.is_evictable(k1) is False
    assert manager._policy.get(k2).ref_cnt == 0
    assert manager.is_evictable(k2) is True

    manager.complete_load([k1], req_b)
    assert manager._policy.get(k1).ref_cnt == 0
    assert manager.is_evictable(k1) is True


def test_prepare_load_transfers_pin_for_invalidated_key_until_complete(monkeypatch):
    manager = make_cpu_manager(num_chunks=2, enable_events=True)
    [key] = to_keys([1])
    writer = ReqContext(
        req_id="writer",
        kv_hints=KvHintsEnvelope(
            protocol_version="0.1",
            message_id="m1",
            actions=[KvHintAction("a1", "cpu.invalidate", "1.0", {"scope": "request"})],
        ),
    )
    manager.on_new_request(writer)
    assert (
        manager.prepare_store([key], [16], writer, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store([key], [16], writer, trigger=StoreTrigger.ON_COMPUTE)
    list(manager.take_events())

    reader = make_req_context("reader")
    assert manager.commit_hits([key], [16], reader) is not None
    manager.on_request_finished(writer)
    assert manager.is_invalidated(key)
    assert manager.invalidation_epoch == 1
    assert manager.lookup([key], reader) == [LookupResult.MISS]
    assert manager._policy.get(key).ref_cnt == 1

    drop_calls: list[list[OffloadKey]] = []
    pin_calls: list[OffloadKey] = []
    orig_drop_refs = manager._drop_refs
    orig_pin = manager._pin

    def spy_drop_refs(dropped):
        drop_calls.append(list(dropped))
        return orig_drop_refs(dropped)

    def spy_pin(k, chunk):
        pin_calls.append(k)
        return orig_pin(k, chunk)

    monkeypatch.setattr(manager, "_drop_refs", spy_drop_refs)
    monkeypatch.setattr(manager, "_pin", spy_pin)

    manager.prepare_load([key], [16], reader)
    assert drop_calls == []
    assert pin_calls == []
    assert manager.is_invalidated(key)
    assert manager._policy.get(key).ref_cnt == 1

    manager.complete_load([key], reader)
    assert manager._policy.get(key) is None
    assert not manager.is_invalidated(key)
    assert manager.get_num_available_chunks() == 2
    [event] = list(manager.take_events())
    assert event.removed and event.keys == [key]


def test_prepare_load_and_on_demand_batch_first_demand_metrics(monkeypatch):
    clock = 0.0
    monotonic_calls = 0

    def fake_monotonic() -> float:
        nonlocal monotonic_calls
        monotonic_calls += 1
        return clock

    monkeypatch.setattr(manager_module, "monotonic", fake_monotonic)
    manager = make_cpu_manager(num_chunks=5)
    k1, k2, k3, k4, k5 = to_keys([1, 2, 3, 4, 5])
    for idx, key in enumerate((k1, k2, k3, k4, k5), start=1):
        clock = idx * 10.0
        _store_ready(manager, [key])

    monotonic_calls = 0
    reader1 = make_req_context("r1")
    reader2 = make_req_context("r2")
    manager.prepare_load([], [], reader1)
    assert monotonic_calls == 0

    clock = 60.0
    manager.prepare_load([k1, k2, k1], [16, 32, 16], reader1)
    assert monotonic_calls == 1
    assert manager._policy.get(k1).last_demand_time == 60.0
    assert manager._policy.get(k2).last_demand_time == 60.0

    clock = 70.0
    manager.prepare_load([k1], [16], reader2)
    assert manager._policy.get(k1).last_demand_time == 70.0

    manager.on_demand([k3, k4, k3, k1], 80.0)
    manager.on_demand([k1], 65.0)
    manager.on_demand([k5], 45.0)
    assert manager._policy.get(k3).last_demand_time == 80.0
    assert manager._policy.get(k4).last_demand_time == 80.0
    assert manager._policy.get(k1).last_demand_time == 80.0
    assert manager._policy.get(k5).last_demand_time == 50.0
    assert manager._policy.get(k5).ever_used is False

    manager.on_demand([k5], 90.0)
    assert manager._policy.get(k5).ever_used is True
    assert manager._policy.get(k5).last_demand_time == 90.0

    stats = manager.get_stats()
    assert stats is not None
    assert stats.data["data"][CPUOffloadingMetrics.CPU_CHUNK_TIME_TO_FIRST_DEMAND] == {
        (): [50.0, 40.0, 50.0, 40.0, 40.0]
    }


def test_prepare_load_multi_slot_spec_preserves_rank_chunk_ids():
    manager = CPUOffloadingManager(
        6, "lru", group_slot_layouts=slot_layouts({0: 1, 1: 2})
    )
    replicated = make_offload_key(b"replica", 0)
    split1 = make_offload_key(b"split-1", 1)
    split2 = make_offload_key(b"split-2", 1)
    keys = [replicated, split1, split2]
    positions = [16, 16, 32]
    writer = make_req_context("writer")
    out = manager.prepare_store(
        keys, positions, writer, trigger=StoreTrigger.ON_COMPUTE
    )
    assert out is not None and isinstance(out.store_spec, CPULoadStoreSpec)
    assert out.store_spec.rank_chunk_ids is not None
    stored_rank_ids = out.store_spec.rank_chunk_ids
    manager.complete_store(keys, positions, writer, trigger=StoreTrigger.ON_COMPUTE)

    reader = make_req_context("reader")
    load_keys = [split2, replicated, split1]
    load_positions = [32, 16, 16]
    assert manager.commit_hits(load_keys, load_positions, reader) is not None
    load_spec = manager.prepare_load(load_keys, load_positions, reader)
    assert isinstance(load_spec, CPULoadStoreSpec)
    assert load_spec.rank_chunk_ids is not None
    assert np.array_equal(
        load_spec.rank_chunk_ids,
        stored_rank_ids[:, [2, 0, 1]],
    )
    assert np.array_equal(
        load_spec.chunk_ids,
        out.store_spec.chunk_ids[[2, 0, 1]],
    )
    manager.complete_load(load_keys, reader)
    assert all(manager.is_evictable(k) is True for k in load_keys)
