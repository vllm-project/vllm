# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Live UMBP job counts: in-flight transfers, the store backlog and the jobs
still waiting for a transfer thread, from the worker through the interval
payload to the Prometheus gauges."""

import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import regex as re
from prometheus_client import REGISTRY, Counter, Gauge, Histogram

from tests.v1.kv_connector.umbp_test_utils import _WorkerHandle
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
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
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.standalone import (
    _SharedPoolWorkerHandle,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.stats import (
    UMBPStoreConnectorStats,
    UMBPStorePromMetrics,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.worker import (
    UMBPStoreConnectorWorker,
)
from vllm.v1.metrics.prometheus import unregister_vllm_metrics
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

TEST_MODEL = "test-model"
RUST_EXPORTER = (
    Path(__file__).resolve().parents[4]
    / "rust/src/metrics/src/scheduler/kv_connector/umbp.rs"
)
# Long enough that a loaded CI host cannot turn a wait into a flake, and only
# ever waited on when the condition under test has already failed.
WAIT_S = 30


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

    def queued_transfers(self) -> tuple[int, int]:
        self.live_count_reads += 1
        return (0, 0)

    def release(self) -> None:
        for job in self.jobs:
            job.complete()


class _GatedClient:
    """A MORI client whose transfers block until the test releases them.

    One transfer thread picks the jobs up in submission order, so the test
    addresses them by that order rather than by racing on wall-clock time.
    """

    def __init__(self, jobs: int, *, succeed: bool = True) -> None:
        self.started = [threading.Event() for _ in range(jobs)]
        self.gates = [threading.Event() for _ in range(jobs)]
        self._succeed = succeed
        self._next = 0

    def _transfer(self, keys, *args):
        index, self._next = self._next, self._next + 1
        if index < len(self.gates):
            self.started[index].set()
            assert self.gates[index].wait(WAIT_S)
        # Past that, the runtime is retrying objects of a job already counted.
        return [self._succeed] * len(keys)

    batch_put_ranges_from_ptr = _transfer
    batch_get_ranges_into_ptr = _transfer

    def flush(self) -> bool:
        return True

    def close(self) -> None:
        pass

    def release_all(self) -> None:
        for gate in self.gates:
            gate.set()


def _handle(cls, client, tmp_path, *, timeout_s: float = WAIT_S):
    """A one-thread transfer pool, so queueing is deterministic."""
    return cls(client, "live", RankTopology(), str(tmp_path), 1, timeout_s)


def _payload_fields() -> set[str]:
    """Every key one recorded operation carries, taken from the container
    itself rather than restated here."""
    stats = UMBPStoreConnectorStats()
    stats.record("load")
    return set(stats.data["load"])


def _live(worker: UMBPStoreConnectorWorker) -> dict[str, Any]:
    stats = worker.get_kv_connector_stats()
    return {} if stats is None else stats.data


def _store_counts(worker: UMBPStoreConnectorWorker) -> tuple[int, int]:
    store = _live(worker)["store"]
    return store["in_flight"], store["queued"]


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

    # Two steps, three jobs: the backlog counts batches, not the jobs in them.
    for step, keys in enumerate((("s1", "s2"), ("s3",))):
        worker.enqueue_stores(
            UMBPConnectorMetadata(store_plans=_plans(*keys), store_event=step)
        )
        worker.wait_for_save()
    backlogged = _live(worker)

    handle.release()
    worker.build_connector_worker_meta()
    cleared = _live(worker)

    assert (backlogged["store"]["in_flight"], backlogged["store"]["backlog"]) == (3, 2)
    assert (cleared["store"]["in_flight"], cleared["store"]["backlog"]) == (0, 0)


def test_reading_live_counts_leaves_an_idle_runtime_untouched():
    """The runtime is asked for its queue only while the worker holds jobs."""
    handle = _PendingHandle()
    worker = UMBPStoreConnectorWorker(handle)

    assert worker.get_kv_connector_stats() is None
    assert handle.live_count_reads == 0

    worker.enqueue_stores(UMBPConnectorMetadata(store_plans=_plans("s1")))
    worker.get_kv_connector_stats()

    assert handle.live_count_reads == 1


# --------------------------------------------------------------------------
# Queued jobs, against a real transfer pool
# --------------------------------------------------------------------------

RUNTIMES = pytest.mark.parametrize(
    "handle_cls",
    [_MoriWorkerHandle, _SharedPoolWorkerHandle],
    ids=["embedded", "standalone"],
)


@RUNTIMES
def test_a_store_waiting_for_a_busy_pool_is_queued(handle_cls, tmp_path):
    """One transfer thread, two stores: the second is in flight and queued,
    the first is in flight and running."""
    client = _GatedClient(2)
    handle = _handle(handle_cls, client, tmp_path)
    worker = UMBPStoreConnectorWorker(handle)
    try:
        worker.enqueue_stores(UMBPConnectorMetadata(store_plans=_plans("s1")))
        assert client.started[0].wait(WAIT_S)
        worker.enqueue_stores(UMBPConnectorMetadata(store_plans=_plans("s2")))
        worker.wait_for_save()

        assert _store_counts(worker) == (2, 1)
    finally:
        client.release_all()
        handle.close()


@RUNTIMES
def test_a_load_waiting_for_a_busy_pool_is_queued(handle_cls, tmp_path):
    client = _GatedClient(2)
    handle = _handle(handle_cls, client, tmp_path)
    worker = UMBPStoreConnectorWorker(handle)
    try:
        for request, key in (("a", "l1"), ("b", "l2")):
            worker.start_load_kv(
                None,
                UMBPConnectorMetadata(
                    async_load=True, load_requests={request: _plans(key)}
                ),
            )
            if key == "l1":
                assert client.started[0].wait(WAIT_S)
        load = _live(worker)["load"]

        assert (load["in_flight"], load["queued"]) == (2, 1)
    finally:
        client.release_all()
        handle.close()


@RUNTIMES
def test_a_finished_store_the_worker_has_not_reaped_is_not_queued(handle_cls, tmp_path):
    """The runtime keeps a finished job's bookkeeping until the worker reaps
    it, so a finished job must not be reported as waiting for a thread."""
    client = _GatedClient(1)
    handle = _handle(handle_cls, client, tmp_path)
    worker = UMBPStoreConnectorWorker(handle)
    try:
        worker.enqueue_stores(UMBPConnectorMetadata(store_plans=_plans("s1")))
        assert client.started[0].wait(WAIT_S)
        client.gates[0].set()
        job = handle._futures[next(iter(handle._futures))]
        assert job.result(WAIT_S) is not None

        # Still in flight: the worker has not polled. Not queued: it ran.
        assert _store_counts(worker) == (1, 0)
    finally:
        handle.close()


@RUNTIMES
def test_every_finished_store_stays_in_flight_until_it_is_reaped(handle_cls, tmp_path):
    client = _GatedClient(3)
    handle = _handle(handle_cls, client, tmp_path)
    worker = UMBPStoreConnectorWorker(handle)
    try:
        worker.enqueue_stores(
            UMBPConnectorMetadata(store_plans=_plans("s1", "s2", "s3"))
        )
        client.release_all()
        for started in client.started:
            assert started.wait(WAIT_S)
        for future in list(handle._futures.values()):
            assert future.result(WAIT_S) is not None

        assert _store_counts(worker) == (3, 0)

        worker.wait_for_save()
        worker.build_connector_worker_meta()

        assert _store_counts(worker) == (0, 0)
    finally:
        handle.close()


@RUNTIMES
def test_queued_running_and_finished_stores_are_counted_apart(handle_cls, tmp_path):
    """Three stores behind one thread: release the first, and the payload must
    separate the finished one, the running one and the queued one."""
    client = _GatedClient(3)
    handle = _handle(handle_cls, client, tmp_path)
    worker = UMBPStoreConnectorWorker(handle)
    try:
        worker.enqueue_stores(
            UMBPConnectorMetadata(store_plans=_plans("s1", "s2", "s3"))
        )
        assert client.started[0].wait(WAIT_S)
        client.gates[0].set()
        assert client.started[1].wait(WAIT_S)

        # s1 finished but unreaped, s2 running, s3 waiting for the thread.
        assert _store_counts(worker) == (3, 1)
    finally:
        client.release_all()
        handle.close()


@RUNTIMES
def test_preempting_a_queued_store_takes_it_out_of_the_queue(handle_cls, tmp_path):
    client = _GatedClient(2)
    handle = _handle(handle_cls, client, tmp_path)
    worker = UMBPStoreConnectorWorker(handle)
    try:
        worker.enqueue_stores(UMBPConnectorMetadata(store_plans=_plans("s1")))
        assert client.started[0].wait(WAIT_S)
        worker.enqueue_stores(UMBPConnectorMetadata(store_plans=_plans("s2")))
        assert _store_counts(worker) == (2, 1)

        worker.handle_preemptions(UMBPConnectorMetadata(preempted_request_ids={"s2"}))

        assert _store_counts(worker)[1] == 0
    finally:
        client.release_all()
        handle.close()


@RUNTIMES
def test_a_failed_store_the_worker_has_not_reaped_is_not_queued(handle_cls, tmp_path):
    client = _GatedClient(1, succeed=False)
    handle = _handle(handle_cls, client, tmp_path)
    worker = UMBPStoreConnectorWorker(handle)
    try:
        worker.enqueue_stores(UMBPConnectorMetadata(store_plans=_plans("s1")))
        assert client.started[0].wait(WAIT_S)
        client.gates[0].set()
        for future in list(handle._futures.values()):
            assert future.result(WAIT_S).failed_keys

        assert _store_counts(worker) == (1, 0)
    finally:
        handle.close()


def test_a_store_failed_behind_a_blocked_transfer_leaves_the_queue(tmp_path):
    """The shared pool fails a job still waiting for a thread once an earlier
    transfer is stuck. That job holds no buffers and is no longer queued."""
    client = _GatedClient(2)
    handle = _handle(_SharedPoolWorkerHandle, client, tmp_path, timeout_s=0.5)
    worker = UMBPStoreConnectorWorker(handle)
    try:
        worker.enqueue_stores(UMBPConnectorMetadata(store_plans=_plans("s1")))
        assert client.started[0].wait(WAIT_S)
        worker.enqueue_stores(UMBPConnectorMetadata(store_plans=_plans("s2")))
        worker.wait_for_save()
        assert _store_counts(worker) == (2, 1)

        # Wait for the blocked transfer to pass its deadline, not for a sleep.
        tick = threading.Event()
        while not handle._blocked_transfers():
            assert not tick.wait(0.01)
        worker.build_connector_worker_meta()

        assert _store_counts(worker) == (1, 0)
    finally:
        client.release_all()
        handle.close()


def test_a_refused_store_is_in_flight_but_not_queued(tmp_path):
    """The shared pool refuses new transfers while an earlier one is blocked.
    A refused job never reaches a thread, but it is not waiting for one."""
    client = _GatedClient(2)
    handle = _handle(_SharedPoolWorkerHandle, client, tmp_path, timeout_s=0.05)
    worker = UMBPStoreConnectorWorker(handle)
    try:
        worker.enqueue_stores(UMBPConnectorMetadata(store_plans=_plans("s1")))
        assert client.started[0].wait(WAIT_S)
        # Wait for the blocked transfer to pass its deadline, not for a sleep.
        deadline = threading.Event()
        while not handle._blocked_transfers():
            assert not deadline.wait(0.01)

        worker.enqueue_stores(UMBPConnectorMetadata(store_plans=_plans("s2")))

        assert _store_counts(worker) == (2, 0)
    finally:
        client.release_all()
        handle.close()


# --------------------------------------------------------------------------
# Interval payload
# --------------------------------------------------------------------------


def test_aggregate_sums_live_counts_across_ranks():
    """Two ranks each holding jobs hold that many jobs between them."""
    ranks = []
    for in_flight in (3, 2):
        stats = UMBPStoreConnectorStats()
        stats.record("store", submitted=in_flight, in_flight=in_flight, queued=1)
        ranks.append(stats)

    merged = ranks[0].aggregate(ranks[1])

    assert merged.data["store"]["in_flight"] == 5
    assert merged.data["store"]["queued"] == 2
    assert merged.data["store"]["submitted"] == 5


def test_aggregate_sums_a_busy_rank_with_an_idle_one():
    """Ranks finish asynchronously, so an idle rank must contribute zero
    rather than hold the merged value at its own reading."""
    busy = UMBPStoreConnectorStats()
    busy.record("store", in_flight=4, queued=2, backlog=1)
    idle = UMBPStoreConnectorStats()
    idle.record("store", in_flight=0, queued=0, backlog=0)

    assert busy.aggregate(idle).data["store"] == idle.aggregate(busy).data["store"]
    assert busy.aggregate(idle).data["store"]["in_flight"] == 4
    assert busy.aggregate(idle).data["store"]["backlog"] == 1


def _merge_ranks(ranks: list[dict[str, int] | None]) -> dict[str, int]:
    """Merge one step's payloads the way the executor merges its workers'."""
    aggregator = KVOutputAggregator(expected_finished_count=len(ranks))
    outputs = []
    for counts in ranks:
        stats = None
        if counts is not None:
            stats = UMBPStoreConnectorStats()
            stats.record("store", **counts)
        outputs.append(
            ModelRunnerOutput(
                req_ids=[],
                kv_connector_output=KVConnectorOutput(kv_connector_stats=stats),
            )
        )
    merged = aggregator.aggregate(outputs).kv_connector_output.kv_connector_stats
    return merged.data["store"]


def test_the_output_aggregator_sums_live_counts_over_tensor_parallel_ranks():
    """The executor merges each rank's payload before the scheduler sees it."""
    merged = _merge_ranks(
        [
            {"submitted": 3, "in_flight": 3, "queued": 1, "backlog": 1},
            {"submitted": 2, "in_flight": 2, "queued": 0, "backlog": 1},
        ]
    )

    assert merged["in_flight"] == 5
    assert merged["queued"] == 1
    assert merged["backlog"] == 2
    assert merged["submitted"] == 5


def test_a_rank_that_reports_nothing_contributes_zero_to_the_merge():
    """A rank only goes quiet once its own counts are zero, so the merge must
    read a missing payload as zero rather than hold the last reading."""
    busy = {"submitted": 3, "in_flight": 3, "queued": 1, "backlog": 1}
    drained = {"submitted": 0, "in_flight": 0, "queued": 0, "backlog": 0}

    assert _merge_ranks([busy, None]) == _merge_ranks([busy, drained])


def test_the_backlog_counts_one_batch_per_rank_for_one_store_event():
    """A scheduler store event becomes a worker-local batch on every rank, so
    four ranks saving one event report four batches, not one."""
    rank = {"submitted": 2, "in_flight": 2, "queued": 0, "backlog": 1}

    assert _merge_ranks([rank] * 4)["backlog"] == 4


def test_reduce_keeps_counters_and_drops_live_counts():
    """A logging interval merges payloads from several steps, where summing a
    live count is meaningless, so the log line reports the counters alone."""
    stats = UMBPStoreConnectorStats()
    stats.record("store", submitted=1, completed=1, num_bytes=16, in_flight=4, queued=2)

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


def _payload(in_flight: int, queued: int, backlog: int) -> dict[str, Any]:
    """Drive the real container, so the keys observed are the ones a worker
    produces rather than keys restated here."""
    stats = UMBPStoreConnectorStats()
    stats.record("load", submitted=1, completed=1, in_flight=in_flight, queued=queued)
    stats.record("store", in_flight=in_flight, queued=queued, backlog=backlog)
    return stats.to_dict()


def test_live_counts_are_set_by_each_payload_rather_than_accumulated():
    metrics = _prom_metrics()

    metrics.observe(_payload(4, 2, 3))
    metrics.observe(_payload(1, 0, 0))

    assert _sample("vllm:umbp_transfer_jobs_in_flight", operation="load") == 1
    assert _sample("vllm:umbp_transfer_jobs_queued", operation="store") == 0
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
