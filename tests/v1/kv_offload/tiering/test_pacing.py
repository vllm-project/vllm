# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paced stores to storage tiers: they yield to loads, are claimed lazily, and
hold back request finalization until they are sent."""

from collections.abc import Iterable
from typing import ClassVar
from unittest.mock import MagicMock

import pytest
import torch

from vllm.v1.kv_offload.base import (
    LookupResult,
    Medium,
    OffloadKey,
    ReqContext,
    ScheduleEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.tiering import pacing
from vllm.v1.kv_offload.tiering.base import (
    JobResult,
    ParentContext,
    TieringOffloadingMetrics,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.example.manager import ExampleSecondaryTierManager
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)

_TRIGGER = StoreTrigger.ON_COMPUTE


def to_keys(int_ids: Iterable[int]) -> list[OffloadKey]:
    return [make_offload_key(str(i).encode(), 0) for i in int_ids]


class _StorageTier(ExampleSecondaryTierManager):
    """Example tier on a storage medium whose completions can be held back,
    and which records the order of stores and request finalization."""

    medium: ClassVar[Medium] = Medium.STORAGE

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hold_completions = False
        self.retry_keys: set[OffloadKey] = set()
        self.events: list[tuple[str, object]] = []

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        if key in self.retry_keys:
            return LookupResult.RETRY
        return super().lookup(key, req_context)

    def submit_store(self, job_metadata: TransferJob) -> None:
        self.events.append(("store", tuple(job_metadata.keys)))
        super().submit_store(job_metadata)

    def get_finished_jobs(self) -> Iterable[JobResult]:
        return [] if self.hold_completions else super().get_finished_jobs()

    def on_request_finished(self, req_context: ReqContext) -> None:
        self.events.append(("finish", req_context.req_id))
        super().on_request_finished(req_context)


def _make_paced(manager_lock, num_chunks: int = 3):
    """A manager over a small primary and one paced storage tier."""
    view = memoryview(torch.zeros((num_chunks, 16), dtype=torch.int8).numpy())
    region = MagicMock()
    region.create_kv_memoryview.return_value = view
    tier = _StorageTier(
        offloading_spec=MagicMock(),
        parent_ctx=ParentContext(manager_lock, view),
        tier_type="storage",
    )
    manager = TieringOffloadingManager(
        lock=manager_lock,
        primary_tier=CPUPrimaryTierOffloadingManager(
            num_chunks=num_chunks, mmap_region=region
        ),
        secondary_tiers=[tier],
        store_pacing=True,
    )
    return manager, tier


@pytest.fixture
def paced(manager_lock):
    return _make_paced(manager_lock)


def _end_step(manager: TieringOffloadingManager) -> None:
    manager.on_schedule_end(
        ScheduleEndContext(new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=())
    )


def _store(manager, keys, ctx) -> None:
    assert manager.prepare_store(keys, ctx, trigger=_TRIGGER) is not None
    manager.complete_store(keys, ctx, trigger=_TRIGGER)


def _start_held_load(manager, tier) -> None:
    """Leave one load from the tier in flight until completions are let out."""
    loader = ReqContext(req_id="loader")
    key = to_keys([0])[0]
    tier.chunks[key] = True
    tier.hold_completions = True
    manager.on_new_request(loader)
    assert manager.lookup(key, loader) is LookupResult.HIT_PENDING
    _end_step(manager)


def _finish_load(manager, tier) -> None:
    """Let the held load complete. A step whose prepare_store() already polled
    does not poll again, so the completion is seen a step later."""
    tier.hold_completions = False
    _end_step(manager)
    _end_step(manager)


def test_store_waits_for_a_load_from_the_same_tier(paced):
    manager, tier = paced
    _start_held_load(manager, tier)
    ctx = ReqContext(req_id="writer")
    manager.on_new_request(ctx)
    keys = to_keys([1, 2])

    _store(manager, keys, ctx)
    _end_step(manager)
    assert not any(key in tier.chunks for key in keys)

    _finish_load(manager, tier)
    assert all(key in tier.chunks for key in keys)


def test_store_waits_while_a_lookup_on_the_tier_retries(paced):
    """A lookup the tier has not answered yet is a read waiting on it."""
    manager, tier = paced
    reader, writer = ReqContext(req_id="reader"), ReqContext(req_id="writer")
    manager.on_new_request(reader)
    manager.on_new_request(writer)
    probe, keys = to_keys([0])[0], to_keys([1, 2])
    tier.retry_keys.add(probe)

    _store(manager, keys, writer)
    assert manager.lookup(probe, reader) is LookupResult.RETRY
    _end_step(manager)
    assert not any(key in tier.chunks for key in keys)

    _end_step(manager)
    assert all(key in tier.chunks for key in keys)


def test_store_waits_for_a_lookup_that_retried_earlier_in_the_same_step(
    manager_lock, monkeypatch
):
    """A lookup retries during schedule(), while stores are released again by
    the prepare_store() later in that same step."""
    monkeypatch.setattr(pacing, "STORE_CATCH_UP_MAX_KEYS", 1)
    monkeypatch.setattr(pacing, "STORE_YIELD_MAX_QUEUED_FRAC", 0.0)
    monkeypatch.setattr(pacing, "STORE_YIELD_MIN_QUEUED_KEYS", 2)
    manager, tier = _make_paced(manager_lock, num_chunks=32)
    writer, reader, late = (
        ReqContext(req_id="writer"),
        ReqContext(req_id="reader"),
        ReqContext(req_id="late"),
    )
    for ctx in (writer, reader, late):
        manager.on_new_request(ctx)
    probe = to_keys([0])[0]
    tier.retry_keys.add(probe)

    _store(manager, to_keys(range(1, 21)), writer)
    _end_step(manager)

    assert manager.lookup(probe, reader) is LookupResult.RETRY
    sent = len(tier.events)
    _store(manager, to_keys([21]), late)

    assert len(tier.events) - sent == 1


def test_store_past_the_yield_limit_trickles_while_a_load_waits(
    manager_lock, monkeypatch
):
    """Past the yield limit a waiting load still goes first, but one store
    stays in flight so the queue keeps draining."""
    monkeypatch.setattr(pacing, "STORE_CATCH_UP_MAX_KEYS", 1)
    monkeypatch.setattr(pacing, "STORE_YIELD_MIN_QUEUED_KEYS", 0)
    manager, tier = _make_paced(manager_lock)
    _start_held_load(manager, tier)
    first, second = ReqContext(req_id="first"), ReqContext(req_id="second")
    manager.on_new_request(first)
    manager.on_new_request(second)
    keys = to_keys([1, 2])

    _store(manager, keys[:1], first)
    _store(manager, keys[1:], second)
    _end_step(manager)
    assert [key in tier.chunks for key in keys] == [True, False]

    _finish_load(manager, tier)
    assert all(key in tier.chunks for key in keys)


def test_store_of_evicted_chunks_is_dropped_and_counted(paced):
    """A queued store pins nothing, so its chunks stay evictable; once evicted
    the store is dropped, and the drop shows in the tier's metrics."""
    manager, tier = paced
    _start_held_load(manager, tier)
    first, second = ReqContext(req_id="first"), ReqContext(req_id="second")
    manager.on_new_request(first)
    manager.on_new_request(second)
    evicted, kept = to_keys([1, 2]), to_keys([3, 4])

    _store(manager, evicted, first)
    _store(manager, kept, second)
    _finish_load(manager, tier)

    assert not any(key in tier.chunks for key in evicted)
    assert all(key in tier.chunks for key in kept)
    stats = manager.get_stats()
    assert stats is not None
    counter = stats.data["data"][TieringOffloadingMetrics.PACED_BLOCKS_EVICTED]
    assert counter[("1:storage",)] == len(evicted)


def test_request_finalizes_only_after_its_queued_stores_are_sent(paced):
    """A tier is told a request finished only once no store for it can
    follow."""
    manager, tier = paced
    _start_held_load(manager, tier)
    ctx = ReqContext(req_id="writer")
    manager.on_new_request(ctx)
    keys = to_keys([1, 2])

    _store(manager, keys, ctx)
    manager.on_request_finished(ctx)
    assert ("finish", "writer") not in tier.events

    _finish_load(manager, tier)
    writer_events = [e for e in tier.events if e[0] == "finish" or e[1] == tuple(keys)]
    assert writer_events == [("store", tuple(keys)), ("finish", "writer")]


def test_clean_chunks_evict_before_queued_dirty_chunks(manager_lock):
    """Primary eviction drops chunks already stored to the tier before chunks
    still waiting in the pace queue, whether or not they were read since."""
    manager, tier = _make_paced(manager_lock, num_chunks=4)
    clean_ctx, dirty_ctx = ReqContext(req_id="clean"), ReqContext(req_id="dirty")
    manager.on_new_request(clean_ctx)
    manager.on_new_request(dirty_ctx)
    clean, dirty, incoming = to_keys([1]), to_keys([2, 3]), to_keys([4])

    # Store `clean` all the way to the tier.
    _store(manager, clean, clean_ctx)
    _end_step(manager)
    _end_step(manager)
    assert clean[0] in tier.chunks

    # Hold `dirty` in the pace queue, then read one dirty chunk and `clean`,
    # `clean` last so it is the newest chunk in LRU.
    _start_held_load(manager, tier)
    _store(manager, dirty, dirty_ctx)
    for i, key in enumerate(dirty[:1] + clean):
        reader = ReqContext(req_id=f"reader{i}")
        manager.on_new_request(reader)
        assert manager.lookup(key, reader) is LookupResult.HIT
        manager.prepare_load([key], reader)
        manager.complete_load([key], reader)
        manager.on_request_finished(reader)

    # Storing one more chunk into the full 4-chunk primary (1 pinned by the
    # held load) must evict `clean` rather than a dirty chunk.
    fresh_ctx = ReqContext(req_id="fresh")
    manager.on_new_request(fresh_ctx)
    _store(manager, incoming, fresh_ctx)
    _finish_load(manager, tier)
    assert all(key in tier.chunks for key in dirty)


def test_catch_up_stores_in_flight_stay_bounded(manager_lock, monkeypatch):
    """However long the queue, catch-up stops adding stores once those in
    flight would pin twice the yield limit in the primary tier."""
    monkeypatch.setattr(pacing, "STORE_CATCH_UP_MAX_KEYS", 1)
    monkeypatch.setattr(pacing, "STORE_YIELD_MAX_QUEUED_FRAC", 0.0)
    monkeypatch.setattr(pacing, "STORE_YIELD_MIN_QUEUED_KEYS", 2)
    manager, tier = _make_paced(manager_lock, num_chunks=32)
    ctx = ReqContext(req_id="backlog")
    manager.on_new_request(ctx)
    tier.hold_completions = True

    _store(manager, to_keys(range(1, 21)), ctx)
    _end_step(manager)

    assert len(tier.events) == 4


def test_window_grows_across_batched_completions(manager_lock, monkeypatch):
    """Batch-polled slice completions grow StoreWindow past 2 when parallel
    slices finish in the same step time as one."""
    monkeypatch.setattr(pacing, "STORE_SLICE_MAX_KEYS", 1)
    manager, tier = _make_paced(manager_lock, num_chunks=32)
    t = [0.0]
    monkeypatch.setattr("time.monotonic", lambda: t[0])

    ctx = ReqContext(req_id="burst")
    manager.on_new_request(ctx)
    tier.hold_completions = True
    _store(manager, to_keys(range(1, 29)), ctx)

    # Each step completes the slices in flight after 0.1 s and refills the
    # window; skipping a refill round or misjudging batched slices as unfull
    # keeps it below 4 slices for longer than 7 steps.
    _end_step(manager)
    in_flight_batches = [len(tier.events)]
    for _ in range(7):
        t[0] += 0.1
        before = len(tier.events)
        tier.hold_completions = False
        _end_step(manager)
        tier.hold_completions = True
        in_flight_batches.append(len(tier.events) - before)

    assert max(in_flight_batches) >= 4
