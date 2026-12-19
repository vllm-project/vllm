# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Queueing and execution timing of UMBP transfer jobs, from the job
lifecycle through the interval payload to the Prometheus histograms."""

import threading
from concurrent.futures import Executor, Future
from copy import deepcopy
from types import SimpleNamespace
from typing import Any

import pytest
from prometheus_client import REGISTRY, Counter, Gauge, Histogram

from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorLogging
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiKVConnectorStats,
)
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


# --------------------------------------------------------------------------
# Merging payloads across intervals
# --------------------------------------------------------------------------


def _step_payload(step: int, samples: int = 2) -> dict[str, Any]:
    """One engine step's payload, with distinguishable sample values."""
    stats = UMBPStoreConnectorStats()
    stats.record(
        "load",
        submitted=samples,
        completed=samples,
        num_bytes=16 * samples,
        queue_seconds=tuple(step + i / 1000 for i in range(samples)),
        execution_seconds=tuple(step + 0.5 + i / 1000 for i in range(samples)),
    )
    stats.record("store", submitted=1, completed=1, num_bytes=32)
    return stats.to_dict()


def _one_sample(tag: float) -> UMBPStoreConnectorStats:
    """Stats carrying a single, identifiable queueing sample."""
    stats = UMBPStoreConnectorStats()
    stats.record("load", submitted=1, completed=1, num_bytes=1, queue_seconds=(tag,))
    return stats


def _logging(connector: str = "UMBPStoreConnector") -> KVConnectorLogging:
    return KVConnectorLogging(
        KVTransferConfig(kv_connector=connector, kv_role="kv_both")
    )


def test_repeated_aggregation_keeps_counters_and_samples_exact():
    """Merging step by step must total the same as merging the steps at once."""
    payloads = [_step_payload(step) for step in range(50)]

    accumulator = UMBPStoreConnector.build_kv_connector_stats(payloads[0])
    assert accumulator is not None
    for payload in payloads[1:]:
        stats = UMBPStoreConnector.build_kv_connector_stats(payload)
        assert stats is not None
        accumulator = accumulator.aggregate(stats)

    expected = UMBPStoreConnectorStats()
    for payload in payloads:
        for operation, values in payload.items():
            expected.record(operation, **values)

    assert accumulator.data == expected.data
    assert accumulator.reduce() == expected.reduce()
    assert accumulator.data["load"]["completed"] == 100
    assert len(accumulator.data["load"]["queue_seconds"]) == 100


def test_aggregate_does_not_share_sample_lists_with_either_operand():
    left = UMBPStoreConnectorStats()
    left.record("load", completed=1, queue_seconds=(0.1,))
    right = UMBPStoreConnectorStats()
    right.record("load", completed=1, queue_seconds=(0.2,))

    merged = left.aggregate(right)
    merged.record("load", completed=1, queue_seconds=(0.3,))

    assert merged.data["load"]["queue_seconds"] == [0.1, 0.2, 0.3]
    assert left.data["load"]["queue_seconds"] == [0.1]
    assert right.data["load"]["queue_seconds"] == [0.2]
    assert merged.data["load"] is not left.data["load"]
    assert merged.data["load"] is not right.data["load"]


def test_the_histogram_and_the_log_line_agree_on_the_samples():
    """`LoggingStatLogger` observes a step's payload before
    `PrometheusStatLogger` does, and the payload outlives both; neither may
    lose or duplicate a sample because of the other."""
    unregister_vllm_metrics()
    prom_metrics = _build_prom_metrics({0: [TEST_MODEL, "0"]})
    logging = _logging()

    payloads = []
    for step in range(8):
        payload = _step_payload(step)
        payloads.append(payload)
        logging.observe(payload)
        prom_metrics.observe(payload, engine_idx=0)

    assert _sample("vllm:umbp_transfer_queue_time_seconds_count") == 16
    assert logging.transfer_stats_accumulator is not None
    assert logging.transfer_stats_accumulator.reduce()["load_queue_count"] == 16

    # A consumer that kept the payloads, as `last_scheduler_stats` does, still
    # sees each step exactly once after the interval has been accumulated.
    unregister_vllm_metrics()
    replay = _build_prom_metrics({0: [TEST_MODEL, "0"]})
    for payload in payloads:
        replay.observe(payload, engine_idx=0)

    assert _sample("vllm:umbp_transfer_queue_time_seconds_count") == 16


def test_each_logging_interval_starts_from_empty():
    logging = _logging()
    for step in range(5):
        logging.observe(_step_payload(step))
    logging.log(log_fn=lambda *args: None)

    assert logging.transfer_stats_accumulator is None

    logging.observe(_step_payload(99))

    accumulator = logging.transfer_stats_accumulator
    assert accumulator is not None
    assert accumulator.reduce()["load_queue_count"] == 2


def test_aggregate_accepts_payloads_without_duration_fields():
    """A payload from a worker that predates the timing keys still merges."""
    legacy = UMBPStoreConnectorStats(
        {"load": {"submitted": 2, "completed": 2, "num_bytes": 64}}
    )
    timed = UMBPStoreConnectorStats()
    timed.record("load", completed=1, queue_seconds=(0.25,))

    merged = legacy.aggregate(timed).aggregate(
        UMBPStoreConnectorStats({"store": {"completed": 1}})
    )

    assert merged.reduce() == {
        "load_submitted": 2,
        "load_completed": 3,
        "load_failed": 0,
        "load_num_bytes": 64,
        "load_queue_count": 1,
        "load_queue_avg_ms": 250.0,
        "load_queue_p90_ms": 250.0,
        "store_submitted": 0,
        "store_completed": 1,
        "store_failed": 0,
        "store_num_bytes": 0,
    }
    assert legacy.data == {"load": {"submitted": 2, "completed": 2, "num_bytes": 64}}


def test_multi_connector_aggregation_accumulates_the_nested_stats():
    """UMBP stats nested under a MultiConnector go through the same path, and
    the per-connector isinstance check there must keep holding."""
    stats = [
        MultiKVConnectorStats(
            data={"UMBPStoreConnector": UMBPStoreConnectorStats(_step_payload(step))}
        )
        for step in range(6)
    ]

    merged = stats[0]
    for other in stats[1:]:
        merged = merged.aggregate(other)

    assert isinstance(merged, MultiKVConnectorStats)
    nested = merged["UMBPStoreConnector"]
    assert type(nested) is UMBPStoreConnectorStats
    assert nested.reduce()["load_queue_count"] == 12
    assert nested.reduce()["load_completed"] == 12
    assert merged.reduce() == {"UMBPStoreConnector": nested.reduce()}


def test_aggregate_never_modifies_a_merge_result():
    """`aggregate` is non-destructive whatever its operands are, so a merge
    result stays usable as the left operand of two independent merges. The
    result is also what `to_dict()` publishes, uncopied, to the exporter."""
    first, second = _one_sample(1), _one_sample(2)
    merged = first.aggregate(second)
    merged_before = deepcopy(merged.data)

    result_a = merged.aggregate(_one_sample(3))
    result_b = merged.aggregate(_one_sample(4))

    assert merged.data == merged_before
    assert result_a is not result_b
    assert result_a.data["load"]["queue_seconds"] == [1.0, 2.0, 3.0]
    assert result_b.data["load"]["queue_seconds"] == [1.0, 2.0, 4.0]
