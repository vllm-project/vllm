# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
from concurrent.futures import Future
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace

import pytest
import regex as re
from prometheus_client import REGISTRY, Counter, Gauge, Histogram

from tests.v1.kv_connector.umbp_test_utils import (
    _kv_cache_config,
    _SchedulerHandle,
    _vllm_config,
    _WorkerHandle,
    complete_store,
    make_kv_cache_manager,
    make_request,
    make_scheduler_output,
)
from vllm.distributed.kv_events import BlockRemoved, BlockStored
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.connector import (
    UMBPStoreConnector,
    UMBPStoreKVEvents,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import (
    BlockIdentityCodec,
    BlockTransferPlan,
    RankTopology,
    StoreEventResult,
    UMBPConnectorMetadata,
    UMBPConnectorWorkerMetadata,
    UMBPNamespace,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.scheduler import (
    UMBPStoreConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.stats import (
    KV_EVENT_OPERATION,
    UMBPStoreConnectorStats,
    UMBPStorePromMetrics,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.worker import (
    UMBPStoreConnectorWorker,
)
from vllm.platforms import current_platform
from vllm.v1.core.kv_cache_utils import (
    maybe_convert_block_hash,
)
from vllm.v1.metrics.prometheus import unregister_vllm_metrics
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

TEST_MODEL = "test-model"
RUST_EXPORTER = (
    Path(__file__).resolve().parents[4]
    / "rust/src/metrics/src/scheduler/kv_connector/umbp.rs"
)

mori_available = importlib.util.find_spec("mori") is not None

pytestmark = pytest.mark.skipif(
    not (current_platform.is_rocm() and mori_available),
    reason="UMBP is only available on ROCm with the mori package installed",
)


def _finish_event_checks(scheduler):
    events = []
    while scheduler._event_lookup is not None:
        with suppress(RuntimeError):
            scheduler._event_lookup.future.result(timeout=5)
        events.extend(scheduler.take_events())
    return events


def _event_scheduler(*, ranks=1, enabled=True, limit=16):
    config = _vllm_config(
        {"kv_event_max_objects": limit},
        tensor_parallel_size=ranks,
        world_size=ranks,
    )
    config.kv_events_config = SimpleNamespace(enable_kv_cache_events=enabled)
    handle = _SchedulerHandle({})
    scheduler = UMBPStoreConnectorScheduler(
        config,
        _kv_cache_config(),
        handle,
        BlockIdentityCodec(UMBPNamespace("event-residency")),
        RankTopology(tp_size=ranks),
    )
    scheduler.bind_kv_cache_manager(
        make_kv_cache_manager(num_gpu_blocks=8, hash_block_size=16)
    )
    return scheduler, handle


def _schedule_store(scheduler, block_hash=b"a"):
    request = make_request(
        f"store-{scheduler._store_event_counter}",
        num_tokens=17,
        block_hashes=[block_hash],
        block_ids=([1],),
    )
    scheduler.update_state_after_alloc(
        request,
        SimpleNamespace(get_block_ids=lambda group_ids: request.block_ids),
        0,
    )
    return scheduler.build_connector_meta(
        make_scheduler_output(new_reqs=[request], scheduled_tokens={request.req_id: 16})
    )


def test_worker_events_publish_removal_from_any_rank_once():
    from vllm.distributed.kv_events import BlockRemoved
    from vllm.distributed.kv_transfer.kv_connector.v1.umbp.connector import (
        UMBPStoreKVEvents,
    )

    def removed(block_hash):
        return BlockRemoved(
            block_hashes=[block_hash],
            medium="CPU",
        )

    def step(rank_events):
        # As KVOutputAggregator combines one container per worker.
        combined = UMBPStoreKVEvents(rank_events[0])
        for events in rank_events[1:]:
            combined.add_events(events)
            combined.increment_workers(1)
        connector.update_connector_output(SimpleNamespace(kv_cache_events=combined))
        return list(connector.take_events())

    connector = object.__new__(UMBPStoreConnector)
    connector.connector_scheduler = SimpleNamespace(
        update_connector_output=lambda output: None,
        take_events=lambda: [],
    )
    connector._kv_cache_events = None
    a, b = removed(b"a"), removed(b"b")

    assert step([[a, b], [a]]) == [a, b]
    assert step([[], [b]]) == [b]
    assert step([[], []]) == []


def test_kv_events_preserve_repeated_events_across_steps():
    from vllm.distributed.kv_events import BlockRemoved
    from vllm.distributed.kv_transfer.kv_connector.v1.umbp.connector import (
        UMBPStoreKVEvents,
    )

    connector = object.__new__(UMBPStoreConnector)
    connector.connector_scheduler = SimpleNamespace(
        update_connector_output=lambda output: None,
        take_events=lambda: [],
    )
    connector._kv_cache_events = None
    removed = BlockRemoved(block_hashes=[b"a"], medium="CPU")
    other = BlockRemoved(block_hashes=[b"b"], medium="CPU")

    for event in (removed, other, removed):
        connector.update_connector_output(
            SimpleNamespace(kv_cache_events=UMBPStoreKVEvents([event]))
        )

    assert list(connector.take_events()) == [removed, other, removed]


@pytest.mark.parametrize("enable_events", [False, True])
def test_worker_reports_store_barrier_without_block_stored(enable_events):
    worker = UMBPStoreConnectorWorker(
        _WorkerHandle(), enable_kv_cache_events=enable_events
    )
    plan = BlockTransferPlan(
        key="event-key",
        block_id=3,
        block_hash=b"event-hash",
        parent_block_hash=b"parent",
        token_ids=(1, 2, 3, 4),
        block_size=4,
        group_id=0,
    )
    metadata = UMBPConnectorMetadata(
        store_plans=[plan],
        store_requests={"req": [plan]},
        store_event=7,
    )

    worker.enqueue_stores(metadata)
    worker.wait_for_save()
    result = worker.build_connector_worker_meta()

    assert result.store_events == {7: StoreEventResult(1)}
    assert worker.get_kv_events() == []


def test_store_event_failure_identity_aggregates_across_workers():
    first = StoreEventResult(1, {(0, b"failed-a")})
    second = StoreEventResult(1, {(1, b"failed-b")})

    metadata = UMBPConnectorWorkerMetadata(store_events={7: first})
    metadata.aggregate(UMBPConnectorWorkerMetadata(store_events={7: second}))

    assert metadata.store_events[7] == StoreEventResult(
        2,
        {(0, b"failed-a"), (1, b"failed-b")},
    )


def test_scheduler_emits_only_objects_stored_by_every_worker():
    config = _vllm_config(
        {"mode": "embedded"},
        tensor_parallel_size=2,
        world_size=2,
    )
    config.kv_events_config = SimpleNamespace(enable_kv_cache_events=True)
    codec = BlockIdentityCodec(UMBPNamespace("store-quorum"))
    topology = RankTopology(tp_size=2)
    stored = {
        key
        for block_hash in (b"a", b"b")
        for key in codec.keys_for_topology(block_hash, topology, (0,))
    }
    scheduler = UMBPStoreConnectorScheduler(
        config,
        _kv_cache_config(),
        _SchedulerHandle(dict.fromkeys(stored, True)),
        codec,
        topology,
    )
    try:
        request = SimpleNamespace(
            request_id="r",
            req_id="r",
            num_tokens=32,
            num_prompt_tokens=32,
            num_computed_tokens=0,
            block_hashes=[b"a", b"b"],
            block_ids=([1, 2],),
            all_token_ids=list(range(32)),
        )
        scheduler.update_state_after_alloc(
            request,
            SimpleNamespace(get_block_ids=lambda group_ids: request.block_ids),
            0,
        )
        metadata = scheduler.build_connector_meta(
            make_scheduler_output(new_reqs=[request], scheduled_tokens={"r": 32})
        )

        assert isinstance(metadata, UMBPConnectorMetadata)
        complete_store(scheduler, metadata.store_event)
        assert scheduler.take_events() == []

        complete_store(scheduler, metadata.store_event, failed={(0, b"a")})
        events = scheduler.take_events() + _finish_event_checks(scheduler)
        [event] = events
        assert event.block_hashes == [maybe_convert_block_hash(b"b")]
        assert event.token_ids == list(range(16, 32))
    finally:
        scheduler.close()


def test_store_quorum_rechecks_eviction_from_an_earlier_step():
    scheduler, handle = _event_scheduler(ranks=2)
    try:
        metadata = _schedule_store(scheduler)
        keys = scheduler.codec.keys_for_topology(b"a", scheduler.topology, (0,))
        handle.hits.update(dict.fromkeys(keys, True))

        complete_store(scheduler, metadata.store_event)
        assert scheduler.take_events() == []
        assert scheduler._kv_cache_manager.block_pool.blocks[1].ref_cnt == 1
        handle.hits[keys[0]] = False
        complete_store(scheduler, metadata.store_event)

        assert scheduler._kv_cache_manager.block_pool.blocks[1].ref_cnt == 0
        assert scheduler.take_events() + _finish_event_checks(scheduler) == []
        assert scheduler._event_objects == {}
    finally:
        scheduler.close()


def test_old_residency_result_cannot_invalidate_a_new_store(monkeypatch):
    scheduler, _ = _event_scheduler()
    try:
        futures = []

        def submit(*args):
            future: Future[list[bool]] = Future()
            futures.append(future)
            return future

        monkeypatch.setattr(scheduler._lookup_executor, "submit", submit)
        first = _schedule_store(scheduler)
        complete_store(scheduler, first.store_event)
        second = _schedule_store(scheduler)
        complete_store(scheduler, second.store_event)
        futures[0].set_result([False])
        assert scheduler.take_events() == []
        futures[1].set_result([True])

        [event] = scheduler.take_events()
        assert event.block_hashes == [maybe_convert_block_hash(b"a")]
        assert scheduler._event_objects[(0, b"a")].published
    finally:
        scheduler.close()


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize(
    "failure", ["exception", "short-result", "long-result", "reset"]
)
def test_failed_or_reset_residency_check_cannot_publish_block_stored(
    failure, ranks, monkeypatch
):
    """A failed residency check or one outliving reset_store() emits nothing."""
    scheduler, _ = _event_scheduler(ranks=ranks)
    try:
        futures = []

        def submit(*args):
            future: Future[list[bool]] = Future()
            futures.append(future)
            return future

        monkeypatch.setattr(scheduler._lookup_executor, "submit", submit)
        metadata = _schedule_store(scheduler)
        complete_store(scheduler, metadata.store_event, workers=ranks)

        # Transfer pins are released when the store completes, before residency.
        assert scheduler._kv_cache_manager.block_pool.blocks[1].ref_cnt == 0
        [future] = futures
        if failure == "exception":
            future.set_exception(RuntimeError("injected residency failure"))
        elif failure == "short-result":
            future.set_result([True] * (ranks - 1))
        elif failure == "long-result":
            future.set_result([True] * (ranks + 1))
        else:
            # The lookup is already running, so reset cannot cancel it.
            assert future.set_running_or_notify_cancel()
            assert scheduler.reset_store()
            future.set_result([True] * ranks)

        assert scheduler.take_events() == []
        assert scheduler._event_lookup is None
        assert scheduler._event_objects == {}
        assert scheduler._pending_event_objects == {}
        assert not scheduler.has_pending_push_work()
        assert len(futures) == 1
        assert scheduler._kv_cache_manager.block_pool.blocks[1].ref_cnt == 0
        if failure == "reset":
            # A store after reset publishes only from its own residency check.
            metadata = _schedule_store(scheduler)
            complete_store(scheduler, metadata.store_event, workers=ranks)
            futures[1].set_result([True] * ranks)
            [event] = scheduler.take_events()
            assert isinstance(event, BlockStored)
            assert event.block_hashes == [maybe_convert_block_hash(b"a")]
    finally:
        scheduler.close()


def test_worker_removal_invalidates_an_older_residency_success(monkeypatch):
    scheduler, _ = _event_scheduler()
    try:
        futures = []

        def submit(*args):
            future: Future[list[bool]] = Future()
            futures.append(future)
            return future

        monkeypatch.setattr(scheduler._lookup_executor, "submit", submit)
        metadata = _schedule_store(scheduler)
        complete_store(scheduler, metadata.store_event)
        futures[0].set_result([True])
        connector = object.__new__(UMBPStoreConnector)
        connector.connector_scheduler = scheduler
        connector._kv_cache_events = None
        removed = BlockRemoved(
            block_hashes=[maybe_convert_block_hash(b"a")], medium="CPU", group_idx=0
        )

        connector.update_connector_output(
            SimpleNamespace(
                kv_cache_events=UMBPStoreKVEvents([removed]),
                kv_connector_worker_meta=UMBPConnectorWorkerMetadata(),
            )
        )

        assert list(connector.take_events()) == [removed]
        new_store = _schedule_store(scheduler)
        complete_store(scheduler, new_store.store_event)
        futures[1].set_result([True])
        assert len(scheduler.take_events()) == 1
    finally:
        scheduler.close()


def test_published_objects_are_rechecked_while_new_stores_arrive():
    scheduler, handle = _event_scheduler()
    try:
        first = _schedule_store(scheduler)
        handle.hits[scheduler.codec.key(b"a")] = True
        complete_store(scheduler, first.store_event)
        assert len(scheduler.take_events() + _finish_event_checks(scheduler)) == 1
        handle.hits.clear()
        handle.hits[scheduler.codec.key(b"b")] = True
        scheduler._next_event_reconcile = 0
        second = _schedule_store(scheduler, b"b")
        complete_store(scheduler, second.store_event)

        events = scheduler.take_events() + _finish_event_checks(scheduler)

        assert any(isinstance(event, BlockRemoved) for event in events)
        assert (0, b"a") not in scheduler._event_objects
        assert scheduler._event_objects[(0, b"b")].published
    finally:
        scheduler.close()


@pytest.mark.parametrize("enabled", [False, True])
def test_kv_event_tracking_is_bounded_under_unique_stores(enabled):
    scheduler, handle = _event_scheduler(enabled=enabled, limit=2)
    try:
        events = []
        for index in range(10):
            block_hash = bytes([index + 1])
            metadata = _schedule_store(scheduler, block_hash)
            handle.hits[scheduler.codec.key(block_hash)] = True
            complete_store(scheduler, metadata.store_event)
            events.extend(scheduler.take_events() + _finish_event_checks(scheduler))

        assert len(scheduler._event_objects) == (2 if enabled else 0)
        assert len(events) == (2 if enabled else 0)
        assert scheduler._event_publications_suppressed == (8 if enabled else 0)
        assert all(record.plan is None for record in scheduler._event_objects.values())
        if not enabled:
            assert handle.queries == []
    finally:
        scheduler.close()


def _recheck_published(scheduler, handle, resident):
    """Publish `a`, then recheck it with the pool answering `resident`."""
    metadata = _schedule_store(scheduler)
    handle.hits[scheduler.codec.key(b"a")] = True
    complete_store(scheduler, metadata.store_event)
    assert len(scheduler.take_events() + _finish_event_checks(scheduler)) == 1
    handle.hits[scheduler.codec.key(b"a")] = resident
    scheduler._next_event_reconcile = 0
    return scheduler.take_events() + _finish_event_checks(scheduler)


def test_published_objects_are_removed_after_authoritative_miss():
    scheduler, handle = _event_scheduler()
    try:
        events = _recheck_published(scheduler, handle, False)

        assert len(events) == 1 and isinstance(events[0], BlockRemoved)
        assert events[0].block_hashes == [maybe_convert_block_hash(b"a")]
        assert scheduler._event_objects == {}
    finally:
        scheduler.close()


def test_published_objects_survive_an_unanswered_recheck():
    """A recheck the pool cannot answer (`None`) keeps the published object."""
    scheduler, handle = _event_scheduler()
    try:
        assert _recheck_published(scheduler, handle, None) == []
        assert scheduler._event_objects[(0, b"a")].published
    finally:
        scheduler.close()


@pytest.mark.parametrize("enable_events", [False, True])
def test_worker_emits_block_removed_for_runtime_eviction(enable_events):
    class _EvictingWorkerHandle(_WorkerHandle):
        evicted_keys = ["umbp:vllm:v1:test:tp0:pcp0:dcp0:pp0:g2:65766963746564"]

        def take_evicted_keys(self):
            keys, self.evicted_keys = self.evicted_keys, []
            return keys

    handle = _EvictingWorkerHandle()
    worker = UMBPStoreConnectorWorker(handle, enable_kv_cache_events=enable_events)

    events = worker.get_kv_events()
    assert handle.evicted_keys == []
    if not enable_events:
        assert events == []
        return
    [event] = events

    assert event.block_hashes == [maybe_convert_block_hash(b"evicted")]
    assert event.group_idx == 2
    assert event.medium == "CPU"


def test_umbp_stats_aggregate_and_reduce():
    first = UMBPStoreConnectorStats()
    first.record("load", submitted=2, completed=1, failed=1, num_bytes=64)
    second = UMBPStoreConnectorStats(
        {"load": {"completed": 1, "num_bytes": 32, "unknown": 7}, "store": {}}
    )

    merged = first.aggregate(second)

    assert merged.reduce() == {
        "load_submitted": 2,
        "load_completed": 2,
        "load_failed": 1,
        "load_num_bytes": 96,
        "store_submitted": 0,
        "store_completed": 0,
        "store_failed": 0,
        "store_num_bytes": 0,
    }
    assert first.data["load"]["completed"] == 1
    assert second.data["load"] == {"completed": 1, "num_bytes": 32, "unknown": 7}


# Scheduler-side KV event tracking metrics. The event behaviour each state
# reaches is covered above; these pin the telemetry read off those states.


def _event_payload(scheduler):
    """The reserved key of one scheduler collection, or None when quiet."""
    stats = scheduler.get_kv_connector_stats()
    if stats is None:
        return None
    assert not stats.is_empty()
    return stats.to_dict()[KV_EVENT_OPERATION]


def _sizes(scheduler):
    """(tracked, pending) of one collection, or None when quiet."""
    payload = _event_payload(scheduler)
    return None if payload is None else (payload["tracked"], payload["pending"])


def _publish_one(scheduler, handle, block_hash=b"a"):
    """Store and publish one object, leaving it tracked and published."""
    metadata = _schedule_store(scheduler, block_hash)
    handle.hits[scheduler.codec.key(block_hash)] = True
    complete_store(scheduler, metadata.store_event)
    return metadata


def test_event_stats_separate_tracked_from_awaiting_publication():
    """A stored object is tracked and pending until its residency check
    confirms it; publication clears pending but keeps it tracked for
    eviction. A store completing is not an event being published."""
    scheduler, handle = _event_scheduler()
    try:
        assert _sizes(scheduler) is None
        _publish_one(scheduler, handle)

        assert _sizes(scheduler) == (1, 1)

        _finish_event_checks(scheduler)

        assert _sizes(scheduler) == (1, 0)
    finally:
        scheduler.close()


def test_an_unreachable_rank_keeps_the_object_tracked_and_pending():
    """A residency answer of None is not an eviction, so the object stays
    counted and keeps waiting rather than being dropped unpublished."""
    scheduler, handle = _event_scheduler()
    try:
        metadata = _schedule_store(scheduler)
        handle.hits[scheduler.codec.key(b"a")] = None
        complete_store(scheduler, metadata.store_event)

        # One residency round only: the object stays pending, so the
        # scheduler keeps submitting checks and draining them never ends.
        scheduler._event_lookup.future.result(timeout=5)

        assert scheduler.take_events() == []
        assert _sizes(scheduler) == (1, 1)
    finally:
        scheduler.close()


def test_event_stats_report_zero_once_then_go_quiet_when_tracking_drains():
    """The gauges must not keep their last non-zero value after tracking
    empties, and an idle scheduler must not ship a payload every step."""
    scheduler, handle = _event_scheduler()
    try:
        _publish_one(scheduler, handle)
        _finish_event_checks(scheduler)
        assert _sizes(scheduler) == (1, 0)

        # An authoritative miss drops the published object from tracking.
        handle.hits[scheduler.codec.key(b"a")] = False
        scheduler._next_event_reconcile = 0
        scheduler.take_events()
        _finish_event_checks(scheduler)
        assert scheduler._event_objects == {}

        assert _sizes(scheduler) == (0, 0)
        assert _sizes(scheduler) is None
    finally:
        scheduler.close()


@pytest.mark.parametrize("clear", ["invalidate", "reset"])
def test_event_stats_zero_after_invalidation_and_reset(clear):
    scheduler, handle = _event_scheduler()
    try:
        _publish_one(scheduler, handle)
        _finish_event_checks(scheduler)
        assert _sizes(scheduler) == (1, 0)

        if clear == "invalidate":
            scheduler.invalidate_kv_events(
                [
                    BlockRemoved(
                        block_hashes=[maybe_convert_block_hash(b"a")],
                        medium="CPU",
                        group_idx=0,
                        locality="LOCAL",
                    )
                ]
            )
        else:
            assert scheduler.reset_store()

        assert _sizes(scheduler) == (0, 0)
    finally:
        scheduler.close()


def test_events_disabled_reports_nothing_without_touching_tracking():
    """The fast path stays as it was: no payload, no residency queries."""
    scheduler, handle = _event_scheduler(enabled=False)
    try:
        _publish_one(scheduler, handle)

        assert scheduler.get_kv_connector_stats() is None
        assert handle.queries == []
    finally:
        scheduler.close()


def test_suppressed_publications_are_reported_as_an_interval_delta():
    """Prometheus increments by the payload, so repeated collection of a
    cumulative suppression count would make the counter drift upward."""
    scheduler, handle = _event_scheduler(limit=2)
    try:
        for index in range(10):
            block_hash = bytes([index + 1])
            metadata = _schedule_store(scheduler, block_hash)
            handle.hits[scheduler.codec.key(block_hash)] = True
            complete_store(scheduler, metadata.store_event)
            _finish_event_checks(scheduler)
        assert scheduler._event_publications_suppressed == 8

        first = _event_payload(scheduler)
        second = _event_payload(scheduler)

        assert first["suppressed"] == 8
        assert second["suppressed"] == 0
        assert second["tracked"] == first["tracked"] == 2
    finally:
        scheduler.close()


def test_suppression_does_not_count_as_a_failed_store():
    """A suppressed notification means the store succeeded and only the event
    was dropped, so it must not reach any transfer failure counter."""
    scheduler, handle = _event_scheduler(limit=1)
    try:
        for block_hash in (b"a", b"b"):
            metadata = _schedule_store(scheduler, block_hash)
            handle.hits[scheduler.codec.key(block_hash)] = True
            complete_store(scheduler, metadata.store_event)
            _finish_event_checks(scheduler)

        payload = scheduler.get_kv_connector_stats().to_dict()

        assert payload[KV_EVENT_OPERATION]["suppressed"] == 1
        assert set(payload) == {KV_EVENT_OPERATION}
        assert payload[KV_EVENT_OPERATION].get("failed", 0) == 0
    finally:
        scheduler.close()


def test_failed_objects_are_never_tracked_or_reported():
    scheduler, handle = _event_scheduler()
    try:
        metadata = _schedule_store(scheduler)
        handle.hits[scheduler.codec.key(b"a")] = True
        complete_store(scheduler, metadata.store_event, failed={(0, b"a")})

        assert scheduler._event_objects == {}
        assert _sizes(scheduler) is None
    finally:
        scheduler.close()


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_scheduler_event_stats_do_not_scale_with_tensor_parallel_size(ranks):
    """The executor sums each rank's payload, so a scheduler count merged in
    before that sum would be multiplied by the rank count. It is merged after,
    exactly once, and no worker path reports the reserved key."""
    aggregator = KVOutputAggregator(expected_finished_count=ranks)
    worker = UMBPStoreConnectorStats()
    worker.record("store", submitted=1, completed=1)
    merged = aggregator.aggregate(
        [
            ModelRunnerOutput(
                req_ids=[],
                kv_connector_output=KVConnectorOutput(
                    kv_connector_stats=UMBPStoreConnectorStats(
                        data={k: dict(v) for k, v in worker.data.items()}
                    )
                ),
            )
            for _ in range(ranks)
        ]
    ).kv_connector_output.kv_connector_stats

    scheduler_stats = UMBPStoreConnectorStats()
    scheduler_stats.record(KV_EVENT_OPERATION, tracked=3, pending=2, suppressed=1)
    combined = merged.aggregate(scheduler_stats).data

    assert combined[KV_EVENT_OPERATION]["tracked"] == 3
    assert combined[KV_EVENT_OPERATION]["pending"] == 2
    assert combined[KV_EVENT_OPERATION]["suppressed"] == 1
    assert combined["store"]["submitted"] == ranks


def test_event_fields_stay_off_the_periodic_log_line():
    """reduce() sums over a logging interval, which a live gauge must not
    enter, and the suppression count already has the scheduler's warning. The
    reserved key carries nothing else, so the log line keeps its old shape."""
    stats = UMBPStoreConnectorStats()
    stats.record(KV_EVENT_OPERATION, tracked=3, pending=2, suppressed=1)
    stats.record("store", submitted=1)

    assert stats.reduce() == {
        "store_submitted": 1,
        "store_completed": 0,
        "store_failed": 0,
        "store_num_bytes": 0,
    }


# Prometheus export.


@pytest.fixture
def clean_registry():
    """VLLM metrics share the process-wide registry, so drop them per test."""
    unregister_vllm_metrics()
    yield
    unregister_vllm_metrics()


def _prom_metrics(engines: int = 1) -> UMBPStorePromMetrics:
    metrics = UMBPStoreConnector.build_prom_metrics(
        vllm_config=SimpleNamespace(kv_transfer_config=SimpleNamespace()),
        metric_types={Gauge: Gauge, Counter: Counter, Histogram: Histogram},
        labelnames=["model_name", "engine"],
        per_engine_labelvalues={i: [TEST_MODEL, str(i)] for i in range(engines)},
    )
    assert isinstance(metrics, UMBPStorePromMetrics)
    return metrics


def _event_stats_payload(tracked: int, pending: int, suppressed: int):
    """Drive the real container, so the keys observed are the ones the
    scheduler produces rather than keys restated here."""
    stats = UMBPStoreConnectorStats()
    stats.record(
        KV_EVENT_OPERATION, tracked=tracked, pending=pending, suppressed=suppressed
    )
    return stats.to_dict()


def _sample(series: str, engine_idx: int = 0):
    return REGISTRY.get_sample_value(
        series, {"model_name": TEST_MODEL, "engine": str(engine_idx)}
    )


def test_event_gauges_are_replaced_and_suppression_accumulates(clean_registry):
    """Repeated collection must not drift: the gauges take each payload's
    value, while the suppression deltas add up."""
    metrics = _prom_metrics()

    metrics.observe(_event_stats_payload(5, 3, 1))
    metrics.observe(_event_stats_payload(2, 0, 2))

    assert _sample("vllm:umbp_kv_event_tracked_objects") == 2
    assert _sample("vllm:umbp_kv_event_pending_objects") == 0
    assert _sample("vllm:umbp_kv_event_publications_suppressed_total") == 3


def test_event_metrics_are_isolated_per_engine(clean_registry):
    metrics = _prom_metrics(engines=2)

    metrics.observe(_event_stats_payload(4, 1, 1), engine_idx=1)

    assert _sample("vllm:umbp_kv_event_tracked_objects", engine_idx=1) == 4
    assert _sample("vllm:umbp_kv_event_tracked_objects", engine_idx=0) is None


def test_transfer_payloads_leave_the_event_metrics_unreported(clean_registry):
    """A worker payload carries no reserved key, so a connector with KV events
    disabled exposes no event series at all."""
    metrics = _prom_metrics()
    stats = UMBPStoreConnectorStats()
    stats.record("store", submitted=1, completed=1)

    metrics.observe(stats.to_dict())

    assert _sample("vllm:umbp_kv_event_tracked_objects") is None
    assert _sample("vllm:umbp_kv_event_publications_suppressed_total") is None


def test_the_rust_exporter_covers_the_same_event_metrics_and_fields(clean_registry):
    """The Rust frontend decodes the same payload and serves the same series,
    so both sides must move together."""
    _prom_metrics().observe(_event_stats_payload(1, 1, 1))
    exported = {
        metric.name
        for metric in REGISTRY.collect()
        if metric.name.startswith("vllm:umbp_kv_event")
    }
    source = RUST_EXPORTER.read_text()
    registered = set(re.findall(r'registry\.register\(\s*"([^"]+)"', source))
    counts = source[source.index("pub struct UmbpOperationCounts") :]
    fields = set(re.findall(r"pub (\w+): u64", counts[: counts.index("\n}")]))

    assert exported, "the event series are not exported at all"
    assert exported <= registered, (
        f"missing from {RUST_EXPORTER.name}: {exported - registered}"
    )
    assert set(_event_stats_payload(1, 1, 1)[KV_EVENT_OPERATION]) == fields
