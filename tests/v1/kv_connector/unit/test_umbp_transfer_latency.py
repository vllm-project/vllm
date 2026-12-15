# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Queueing and execution timing of UMBP transfer jobs, from the job
lifecycle through the interval payload to the Prometheus histograms."""

import threading
from concurrent.futures import Executor, Future
from types import SimpleNamespace
from typing import Any

import pytest
from prometheus_client import REGISTRY, Counter, Gauge, Histogram

from vllm.distributed.kv_transfer.kv_connector.v1.umbp.connector import (
    UMBPStoreConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import (
    BlockTransferPlan,
    KVRange,
    RankTopology,
    TransferJobState,
    TransferJobStatus,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime import embedded
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.embedded import (
    _MoriWorkerHandle,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.stats import (
    UMBPStoreConnectorStats,
    UMBPStorePromMetrics,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.worker import (
    UMBPStoreConnectorWorker,
)
from vllm.v1.metrics.prometheus import unregister_vllm_metrics

TEST_MODEL = "test-model"


@pytest.fixture
def clock(monkeypatch):
    """A monotonic clock the test moves, so durations are exact."""
    state = SimpleNamespace(now=100.0)
    monkeypatch.setattr(embedded.time, "monotonic", lambda: state.now)
    return state


def _plans(*keys: str) -> list[BlockTransferPlan]:
    return [BlockTransferPlan(key, index) for index, key in enumerate(keys)]


def _sized_plans(size: int, *keys: str) -> list[BlockTransferPlan]:
    """Plans carrying one range each, so completed bytes are non-zero."""
    return [
        BlockTransferPlan(
            key, index, ranges=(KVRange("layer0", 0, index, 0, size, size, 0),)
        )
        for index, key in enumerate(keys)
    ]


def _client(**overrides: Any) -> Any:
    """The MORI client is the external service these tests stand in for."""
    client = {
        "batch_get_ranges_into_ptr": lambda keys, *args: [True] * len(keys),
        "batch_put_ranges_from_ptr": lambda keys, *args: [True] * len(keys),
        "batch_exists": lambda keys: [True] * len(keys),
        "flush": lambda: True,
        "close": lambda: None,
    }
    return SimpleNamespace(**(client | overrides))


def _handle(tmp_path, client: Any, max_workers: int = 1) -> _MoriWorkerHandle:
    return _MoriWorkerHandle(
        client, "latency", RankTopology(), str(tmp_path), max_workers, 30
    )


# --------------------------------------------------------------------------
# Job lifecycle
# --------------------------------------------------------------------------


def test_queueing_and_execution_split_the_job_lifecycle(clock):
    """Queueing ends exactly where execution begins: no gap, no overlap."""
    job = TransferJobState(tuple(_plans("a")))
    clock.now = 102.5
    job.start()
    job.started_at = clock.now
    clock.now = 103.25

    job.complete()

    queued, executed = job.queued_seconds, job.execution_seconds
    assert queued is not None and executed is not None
    assert job.finished_at is not None
    assert job.status is TransferJobStatus.COMPLETED
    assert (queued, executed) == (2.5, 0.75)
    # The two spans tile the interval from construction to completion.
    assert queued + executed == job.finished_at - job.created_at


def test_durations_are_unset_until_the_job_starts_and_finishes(clock):
    """A job refused before it reaches a transfer thread carries no duration."""
    job = TransferJobState(tuple(_plans("a")))

    assert job.queued_seconds is None
    assert job.execution_seconds is None

    # A refused transfer (standalone's _refuse_while_blocked) starts and fails
    # without ever being handed to a transfer thread.
    job.start()
    job.fail(job.keys, "transfer not attempted")

    assert job.queued_seconds is None
    assert job.execution_seconds is None


def test_cancelled_job_carries_no_duration(clock):
    job = TransferJobState(tuple(_plans("a")))
    job.start()
    job.started_at = clock.now

    job.cancel("preempted")

    assert job.status is TransferJobStatus.CANCELLED
    assert job.execution_seconds is None


# --------------------------------------------------------------------------
# Runtime observation points
# --------------------------------------------------------------------------


class _QueueingExecutor(Executor):
    """Runs the job inline, charging a fixed wait for a transfer thread."""

    def __init__(self, clock, queue_seconds: float) -> None:
        self._clock = clock
        self._queue_seconds = queue_seconds

    def submit(self, fn, /, *args: Any, **kwargs: Any) -> Future:
        future: Future = Future()
        self._clock.now += self._queue_seconds
        future.set_result(fn(*args, **kwargs))
        return future


def test_created_at_precedes_the_transfer_thread_and_excludes_plan_building(
    clock, tmp_path
):
    """The queueing clock starts when the job is built, after the caller has
    prepared its plans and before the executor sees it, so neither plan
    building nor the backend call can inflate the reported wait."""

    class _ClockedHandle(_MoriWorkerHandle):
        def _create_executor(self, max_workers: int) -> Executor:
            return _QueueingExecutor(clock, queue_seconds=2.0)

    # The caller spends time building plans before submitting them.
    plans = _plans("a", "b")
    clock.now += 5.0

    def get(keys, *args):
        clock.now += 0.5
        return [True] * len(keys)

    handle = _ClockedHandle(
        _client(batch_get_ranges_into_ptr=get),
        "latency",
        RankTopology(),
        str(tmp_path),
        1,
        30,
    )
    try:
        job = handle.wait(handle.load(plans))
    finally:
        handle.close()

    assert job.created_at == 105.0, "created_at is taken after plan building"
    assert job.started_at == 107.0, "started_at is taken by the transfer thread"
    # The 5s of plan building is charged to neither span.
    assert job.queued_seconds == 2.0
    assert job.execution_seconds == 0.5


def test_a_job_queued_behind_another_reports_the_wait(clock, tmp_path):
    """With one transfer thread, the second job's wait is real queueing."""
    running = threading.Event()
    release = threading.Event()

    def get(keys, *args):
        if keys == ["first"]:
            running.set()
            assert release.wait(5)
        return [True] * len(keys)

    handle = _handle(tmp_path, _client(batch_get_ranges_into_ptr=get), max_workers=1)
    try:
        first = handle.load(_plans("first"))
        assert running.wait(5)
        second = handle.load(_plans("second"))
        # The second job is queued behind the first; charge it 3 seconds.
        clock.now += 3.0
        release.set()
        handle.wait(first)
        handle.wait(second)
    finally:
        handle.close()

    assert first.queued_seconds == 0.0
    assert second.queued_seconds == 3.0
    assert second.execution_seconds == 0.0


# --------------------------------------------------------------------------
# Worker-side recording
# --------------------------------------------------------------------------


def _worker_stats(
    tmp_path,
    clock,
    results: list[bool],
    plans: list[BlockTransferPlan] | None = None,
) -> dict[str, Any]:
    """Run one load job through the real worker and return its payload."""

    def get(keys, *args):
        clock.now += 0.25
        return results

    handle = _handle(tmp_path, _client(batch_get_ranges_into_ptr=get))
    worker = UMBPStoreConnectorWorker(handle)
    try:
        worker._submit_loads("req", plans if plans is not None else _plans("a", "b"))
        worker._drain_load_jobs(wait=True)
    finally:
        handle.close()
    stats = worker.get_kv_connector_stats()
    assert stats is not None
    return stats.to_dict()


def test_worker_times_a_job_that_completed_every_object(tmp_path, clock):
    data = _worker_stats(tmp_path, clock, [True, True])

    assert data["load"]["execution_seconds"] == [0.25]
    assert data["load"]["queue_seconds"] == [0.0]
    assert data["load"]["num_bytes"] == 0


def test_worker_does_not_time_a_partly_failed_job(tmp_path, clock):
    """A job that lost an object reports its failure but no duration."""
    data = _worker_stats(tmp_path, clock, [True, False])

    assert data["load"]["failed"] == 1
    assert "execution_seconds" not in data["load"]
    assert "queue_seconds" not in data["load"]


def test_bytes_outlive_the_duration_population_on_a_partly_failed_job(tmp_path, clock):
    """The byte counter and the histograms do not share a population. A job
    that lost one object still reports the bytes it delivered, so bytes
    divided by the execution sum overstates the achieved bandwidth."""
    data = _worker_stats(
        tmp_path, clock, [True, False], plans=_sized_plans(4096, "a", "b")
    )

    assert data["load"]["num_bytes"] == 4096
    assert data["load"]["completed"] == 1
    assert data["load"]["failed"] == 1
    assert "queue_seconds" not in data["load"]
    assert "execution_seconds" not in data["load"]


# --------------------------------------------------------------------------
# Interval payload: aggregation, reduction and snapshots
# --------------------------------------------------------------------------


def test_reduce_summarizes_duration_samples():
    """The log line gets a summary, never the raw sample list."""
    stats = UMBPStoreConnectorStats()
    stats.record(
        "load", completed=1, queue_seconds=(0.001,), execution_seconds=(0.002,)
    )
    stats.record(
        "load", completed=1, queue_seconds=(0.003,), execution_seconds=(0.010,)
    )

    reduced = stats.reduce()

    assert reduced["load_queue_count"] == 2
    assert reduced["load_queue_avg_ms"] == 2.0
    assert reduced["load_execution_avg_ms"] == 6.0
    assert reduced["load_execution_p90_ms"] == 10.0
    assert all(isinstance(value, (int, float)) for value in reduced.values())


def test_aggregate_concatenates_duration_samples():
    one = UMBPStoreConnectorStats()
    one.record("load", queue_seconds=(0.001,))
    other = UMBPStoreConnectorStats()
    other.record("load", queue_seconds=(0.002, 0.003))
    other.record("store", execution_seconds=(0.004,))

    merged = one.aggregate(other)

    assert merged.data["load"]["queue_seconds"] == [0.001, 0.002, 0.003]
    assert merged.data["store"]["execution_seconds"] == [0.004]
    # The inputs keep their own samples.
    assert one.data["load"]["queue_seconds"] == [0.001]


def test_snapshot_hands_off_the_sample_lists(tmp_path, clock):
    """The worker keeps reporting into a fresh list after a snapshot, so an
    interval cannot pick up the next interval's samples."""
    handle = _handle(tmp_path, _client())
    worker = UMBPStoreConnectorWorker(handle)
    try:
        worker._submit_loads("req", _plans("a"))
        worker._drain_load_jobs(wait=True)
        first = worker.get_kv_connector_stats()
        assert first is not None
        clock.now += 1.0
        worker._submit_loads("req2", _plans("b"))
        worker._drain_load_jobs(wait=True)
        second = worker.get_kv_connector_stats()
    finally:
        handle.close()

    assert second is not None
    assert first.data["load"]["queue_seconds"] == [0.0]
    assert second.data["load"]["queue_seconds"] == [0.0]
    assert (
        first.data["load"]["queue_seconds"] is not second.data["load"]["queue_seconds"]
    )


# --------------------------------------------------------------------------
# Prometheus export
# --------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clean_registry():
    """VLLM metrics share the process-wide registry, so drop them per test."""
    unregister_vllm_metrics()
    yield
    unregister_vllm_metrics()


def _labels(operation: str = "load", engine_idx: int = 0) -> dict[str, str]:
    return {
        "model_name": TEST_MODEL,
        "engine": str(engine_idx),
        "operation": operation,
    }


def _sample(series: str, operation: str = "load", engine_idx: int = 0) -> float | None:
    return REGISTRY.get_sample_value(series, _labels(operation, engine_idx))


def _build_prom_metrics(
    per_engine_labelvalues: dict[int, list[object]],
) -> UMBPStorePromMetrics:
    prom_metrics = UMBPStoreConnector.build_prom_metrics(
        vllm_config=SimpleNamespace(kv_transfer_config=SimpleNamespace()),
        metric_types={Gauge: Gauge, Counter: Counter, Histogram: Histogram},
        labelnames=["model_name", "engine"],
        per_engine_labelvalues=per_engine_labelvalues,
    )
    assert isinstance(prom_metrics, UMBPStorePromMetrics)
    return prom_metrics


def _recorded_stats() -> dict[str, Any]:
    """Drive the real stats container, so the payload keys observed here are
    the ones the connector produces rather than keys restated in this test."""
    stats = UMBPStoreConnectorStats()
    stats.record(
        "load",
        submitted=2,
        completed=2,
        num_bytes=8192,
        queue_seconds=(0.0002,),
        execution_seconds=(0.003,),
    )
    stats.record("load", completed=1, queue_seconds=(0.5,), execution_seconds=(2.0,))
    stats.record("store", submitted=1, completed=1, num_bytes=4096)
    return stats.to_dict()


def test_timing_histograms_are_exported():
    _build_prom_metrics({0: [TEST_MODEL, "0"]}).observe(_recorded_stats(), engine_idx=0)

    # One distinct sum per histogram, so a series fed by the wrong payload key
    # cannot pass.
    assert _sample("vllm:umbp_transfer_queue_time_seconds_count") == 2
    assert _sample("vllm:umbp_transfer_queue_time_seconds_sum") == 0.0002 + 0.5
    assert _sample("vllm:umbp_transfer_execution_time_seconds_count") == 2
    assert _sample("vllm:umbp_transfer_execution_time_seconds_sum") == 0.003 + 2.0
    # 0.2ms falls in the lowest bucket, 0.5s past it.
    assert (
        REGISTRY.get_sample_value(
            "vllm:umbp_transfer_queue_time_seconds_bucket",
            {**_labels(), "le": "0.00025"},
        )
        == 1
    )


def test_counters_without_durations_export_no_timing_series():
    """Collection off, or a worker that reports counters alone, must leave the
    histograms absent rather than exporting an empty series."""
    _build_prom_metrics({0: [TEST_MODEL, "0"]}).observe(_recorded_stats(), engine_idx=0)

    assert _sample("vllm:umbp_transfer_bytes_total", operation="store") == 4096
    assert _sample("vllm:umbp_transfer_queue_time_seconds_count", "store") is None
    assert _sample("vllm:umbp_transfer_execution_time_seconds_count", "store") is None


def test_samples_are_routed_to_the_reported_engine():
    metrics = _build_prom_metrics({0: [TEST_MODEL, "0"], 1: [TEST_MODEL, "1"]})

    metrics.observe(_recorded_stats(), engine_idx=1)

    assert _sample("vllm:umbp_transfer_queue_time_seconds_count", engine_idx=0) is None
    assert _sample("vllm:umbp_transfer_queue_time_seconds_count", engine_idx=1) == 2


def test_empty_payload_is_ignored():
    metrics = _build_prom_metrics({0: [TEST_MODEL, "0"]})

    metrics.observe(None, engine_idx=0)

    assert _sample("vllm:umbp_transfer_queue_time_seconds_count") is None


def test_payload_round_trips_through_the_connector_entry_point():
    """The payload the worker serializes rebuilds into the same samples."""
    stats = UMBPStoreConnector.build_kv_connector_stats(_recorded_stats())

    assert stats is not None
    assert stats.data["load"]["execution_seconds"] == [0.003, 2.0]
    assert not stats.is_empty()


def test_time_is_not_read_when_a_job_has_no_timestamps():
    """A payload built outside the runtime stays usable: reduce() must not
    assume the duration keys are present."""
    stats = UMBPStoreConnectorStats()
    stats.record("load", submitted=1, completed=1, num_bytes=16)

    assert stats.reduce() == {
        "load_submitted": 1,
        "load_completed": 1,
        "load_failed": 0,
        "load_num_bytes": 16,
    }
