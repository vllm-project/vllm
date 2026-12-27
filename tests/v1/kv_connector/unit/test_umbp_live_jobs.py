# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Live UMBP job counts: in-flight transfers, the store backlog and the jobs
still waiting for a transfer thread, from the worker through the interval
payload to the Prometheus gauges."""

import re
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from prometheus_client import REGISTRY, Counter, Gauge, Histogram

from tests.v1.kv_connector.umbp_test_utils import _WorkerHandle
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.connector import (
    UMBPStoreConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import (
    BlockTransferPlan,
    RankTopology,
    TransferJobState,
    UMBPConnectorMetadata,
)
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
RUST_EXPORTER = (
    Path(__file__).resolve().parents[4]
    / "rust/src/metrics/src/scheduler/kv_connector/umbp.rs"
)


def _plans(*keys: str) -> list[BlockTransferPlan]:
    """One plan per key, each its own request, so each becomes its own job."""
    return [
        BlockTransferPlan(key, index, request_id=key) for index, key in enumerate(keys)
    ]


class _PendingHandle(_WorkerHandle):
    """A runtime whose jobs stay in flight until the test releases them."""

    def __init__(self) -> None:
        self.jobs: list[TransferJobState] = []
        self.live_count_reads = 0

    def _submit(self, plans) -> TransferJobState:
        job = TransferJobState(tuple(plans))
        job.start()
        self.jobs.append(job)
        return job

    load = store = _submit

    def poll(self, job: TransferJobState) -> TransferJobState | None:
        return job if job.completed_keys else None

    def running_transfers(self) -> tuple[int, int]:
        self.live_count_reads += 1
        return (0, 0)

    def release(self) -> None:
        for job in self.jobs:
            job.complete()


def _payload_fields() -> set[str]:
    """Every key one recorded operation carries, taken from the container
    itself rather than restated here."""
    stats = UMBPStoreConnectorStats()
    stats.record("load")
    return set(stats.data["load"])


def _live(worker: UMBPStoreConnectorWorker) -> dict[str, Any]:
    stats = worker.get_kv_connector_stats()
    return {} if stats is None else stats.data


# --------------------------------------------------------------------------
# Worker-side live counts
# --------------------------------------------------------------------------


def test_in_flight_counts_rise_with_submission_and_fall_on_completion():
    handle = _PendingHandle()
    worker = UMBPStoreConnectorWorker(handle)

    worker.start_load_kv(
        None, UMBPConnectorMetadata(async_load=True, load_requests={"a": _plans("l1")})
    )
    worker.enqueue_stores(UMBPConnectorMetadata(store_plans=_plans("s1", "s2")))
    worker.wait_for_save()
    submitted = _live(worker)

    handle.release()
    worker.get_finished(set())
    worker.build_connector_worker_meta()
    drained = _live(worker)

    assert submitted["load"]["in_flight"] == 1
    assert submitted["store"]["in_flight"] == 2
    assert drained["load"]["in_flight"] == 0
    assert drained["store"]["in_flight"] == 0
    # The completion that emptied the queues is still reported beside the zero.
    assert drained["load"]["completed"] == 1


def test_an_idle_worker_reports_the_drop_to_zero_once():
    """The zero must reach Prometheus, but a quiet worker must not pay for a
    payload on every engine step."""
    handle = _PendingHandle()
    worker = UMBPStoreConnectorWorker(handle)

    assert worker.get_kv_connector_stats() is None

    worker.enqueue_stores(UMBPConnectorMetadata(store_plans=_plans("s1")))
    worker.wait_for_save()
    assert _live(worker)["store"]["in_flight"] == 1

    handle.release()
    worker.build_connector_worker_meta()
    assert _live(worker)["store"]["in_flight"] == 0
    assert worker.get_kv_connector_stats() is None


def test_a_cancelled_load_returns_the_gauge_to_zero():
    """Preemption drops a load without recording any counter, so the payload
    cannot rely on a completion to carry the new count."""
    handle = _PendingHandle()
    worker = UMBPStoreConnectorWorker(handle)
    worker.start_load_kv(
        None, UMBPConnectorMetadata(async_load=True, load_requests={"a": _plans("l1")})
    )
    assert _live(worker)["load"]["in_flight"] == 1

    worker.handle_preemptions(UMBPConnectorMetadata(preempted_request_ids={"a"}))

    # Stores were never live here, so they get no series of their own.
    assert _live(worker) == {"load": dict.fromkeys(_payload_fields(), 0)}


def test_store_backlog_counts_the_batches_awaiting_completion():
    handle = _PendingHandle()
    worker = UMBPStoreConnectorWorker(handle)

    for step, key in enumerate(("s1", "s2")):
        worker.enqueue_stores(
            UMBPConnectorMetadata(store_plans=_plans(key), store_event=step)
        )
        worker.wait_for_save()
    backlogged = _live(worker)

    handle.release()
    worker.build_connector_worker_meta()
    cleared = _live(worker)

    assert (backlogged["store"]["in_flight"], backlogged["store"]["backlog"]) == (2, 2)
    assert (cleared["store"]["in_flight"], cleared["store"]["backlog"]) == (0, 0)


def test_a_job_queued_behind_a_busy_pool_is_in_flight_but_not_running(tmp_path):
    """One transfer thread, two stores: the second is submitted and counted as
    in flight, but no thread has picked it up."""
    started, release = threading.Event(), threading.Event()

    def blocking_put(keys, *args):
        started.set()
        release.wait(30)
        return [True] * len(keys)

    client = SimpleNamespace(
        batch_put_ranges_from_ptr=blocking_put, flush=lambda: True, close=lambda: None
    )
    handle = _MoriWorkerHandle(client, "live", RankTopology(), str(tmp_path), 1, 30)
    worker = UMBPStoreConnectorWorker(handle)
    try:
        worker.enqueue_stores(UMBPConnectorMetadata(store_plans=_plans("s1")))
        assert started.wait(30)
        worker.enqueue_stores(UMBPConnectorMetadata(store_plans=_plans("s2")))
        worker.wait_for_save()
        queued = _live(worker)
    finally:
        release.set()
        handle.close()

    assert queued["store"]["in_flight"] == 2
    assert queued["store"]["running"] == 1


def test_reading_live_counts_leaves_an_idle_runtime_untouched():
    """The runtime's job lock guards the submit and poll path, so an idle
    worker must not reach for it at all."""
    handle = _PendingHandle()
    worker = UMBPStoreConnectorWorker(handle)

    assert worker.get_kv_connector_stats() is None
    assert handle.live_count_reads == 0

    worker.enqueue_stores(UMBPConnectorMetadata(store_plans=_plans("s1")))
    worker.get_kv_connector_stats()

    assert handle.live_count_reads == 1


# --------------------------------------------------------------------------
# Interval payload
# --------------------------------------------------------------------------


def test_aggregate_sums_live_counts_across_ranks():
    """Two ranks each holding jobs hold that many jobs between them."""
    ranks = []
    for in_flight in (3, 2):
        stats = UMBPStoreConnectorStats()
        stats.record("store", submitted=in_flight, in_flight=in_flight, running=1)
        ranks.append(stats)

    merged = ranks[0].aggregate(ranks[1])

    assert merged.data["store"]["in_flight"] == 5
    assert merged.data["store"]["running"] == 2
    assert merged.data["store"]["submitted"] == 5


def test_reduce_keeps_counters_and_drops_live_counts():
    """A logging interval merges payloads from several steps, where summing a
    live count is meaningless, so the log line reports the counters alone."""
    stats = UMBPStoreConnectorStats()
    stats.record(
        "store", submitted=1, completed=1, num_bytes=16, in_flight=4, running=2
    )

    assert stats.reduce() == {
        "store_submitted": 1,
        "store_completed": 1,
        "store_failed": 0,
        "store_num_bytes": 16,
    }


def test_a_payload_without_live_counts_still_merges():
    stats = UMBPStoreConnectorStats()
    stats.record("load", in_flight=2)

    merged = stats.aggregate(UMBPStoreConnector.build_kv_connector_stats({"load": {}}))

    assert merged.data["load"]["in_flight"] == 2


# --------------------------------------------------------------------------
# Prometheus export
# --------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clean_registry():
    """VLLM metrics share the process-wide registry, so drop them per test."""
    unregister_vllm_metrics()
    yield
    unregister_vllm_metrics()


def _sample(series: str, engine_idx: int = 0, **labels: str) -> float | None:
    return REGISTRY.get_sample_value(
        series, {"model_name": TEST_MODEL, "engine": str(engine_idx), **labels}
    )


def _prom_metrics(engines: int = 1) -> UMBPStorePromMetrics:
    metrics = UMBPStoreConnector.build_prom_metrics(
        vllm_config=SimpleNamespace(kv_transfer_config=SimpleNamespace()),
        metric_types={Gauge: Gauge, Counter: Counter, Histogram: Histogram},
        labelnames=["model_name", "engine"],
        per_engine_labelvalues={i: [TEST_MODEL, str(i)] for i in range(engines)},
    )
    assert isinstance(metrics, UMBPStorePromMetrics)
    return metrics


def _payload(in_flight: int, running: int, backlog: int) -> dict[str, Any]:
    """Drive the real container, so the keys observed are the ones a worker
    produces rather than keys restated here."""
    stats = UMBPStoreConnectorStats()
    stats.record("load", submitted=1, completed=1, in_flight=in_flight, running=running)
    stats.record("store", in_flight=in_flight, running=running, backlog=backlog)
    return stats.to_dict()


def test_live_counts_are_set_by_each_payload_rather_than_accumulated():
    metrics = _prom_metrics()

    metrics.observe(_payload(4, 2, 3))
    metrics.observe(_payload(1, 0, 0))

    assert _sample("vllm:umbp_transfer_jobs_in_flight", operation="load") == 1
    assert _sample("vllm:umbp_transfer_jobs_running", operation="store") == 0
    assert _sample("vllm:umbp_store_backlog_batches") == 0
    # The counters beside them still accumulate.
    assert _sample("vllm:umbp_transfer_submitted_total", operation="load") == 2


def test_live_counts_are_routed_to_the_reported_engine():
    metrics = _prom_metrics(engines=2)

    metrics.observe(_payload(4, 2, 3), engine_idx=1)

    assert _sample("vllm:umbp_transfer_jobs_in_flight", 0, operation="load") is None
    assert _sample("vllm:umbp_transfer_jobs_in_flight", 1, operation="load") == 4
    assert _sample("vllm:umbp_store_backlog_batches", 1) == 3


def test_a_payload_without_a_store_entry_leaves_the_backlog_absent():
    stats = UMBPStoreConnectorStats()
    stats.record("load", submitted=1)

    _prom_metrics().observe(stats.to_dict())

    assert _sample("vllm:umbp_transfer_jobs_in_flight", operation="load") == 0
    assert _sample("vllm:umbp_store_backlog_batches") is None


def test_the_rust_exporter_covers_the_same_metrics_and_payload_fields():
    """The Rust frontend decodes the same payload and serves the same series,
    so both sides must move together."""
    _prom_metrics().observe(_payload(4, 2, 3))
    exported = {
        metric.name
        for metric in REGISTRY.collect()
        if metric.name.startswith("vllm:umbp")
    }
    source = RUST_EXPORTER.read_text()
    registered = set(re.findall(r'registry\.register\(\s*"([^"]+)"', source))
    counts = source[source.index("pub struct UmbpOperationCounts") :]
    fields = set(re.findall(r"pub (\w+): u64", counts[: counts.index("\n}")]))

    assert exported <= registered, (
        f"missing from {RUST_EXPORTER.name}: {exported - registered}"
    )
    assert _payload_fields() == fields
