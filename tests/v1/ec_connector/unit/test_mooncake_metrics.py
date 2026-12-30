# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for ECMooncakeConnector native metrics and collect_stats gating."""

from __future__ import annotations

import threading
from concurrent.futures import Future
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from vllm.distributed.ec_transfer.ec_connector.metrics import ECConnectorLogging
from vllm.distributed.ec_transfer.ec_connector.mooncake.connector import (
    ECMooncakeConnector,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.metadata import (
    ECMooncakeConnectorMetadata,
    ECMooncakeLoadSpec,
    ECMooncakePushSpec,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.metrics import (
    ECMooncakeConnectorProm,
    ECMooncakeConnectorStats,
    ECMooncakeMetricName,
    _MetricType,
    _StatsKey,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.producer import (
    ProducerPushManager,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.scheduler import (
    ECMooncakeScheduler,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.state import (
    SchedulerTransferState,
    SchedulerTransferTable,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.worker import (
    ECMooncakeWorker,
)

pytestmark = pytest.mark.cpu_test


class _FakeMetric:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.observed: list[int | float] = []
        self.increments: list[int | float] = []
        self.labelvalues: tuple[object, ...] = ()

    def labels(self, *labelvalues):
        child = _FakeMetric(**self.kwargs)
        child.labelvalues = labelvalues
        return child

    def observe(self, value):
        self.observed.append(value)

    def inc(self, value):
        self.increments.append(value)


def _make_prom(
    per_engine_labelvalues=None, counter_cls=_FakeMetric
) -> ECMooncakeConnectorProm:
    prom = ECMooncakeConnector.build_prom_metrics(
        vllm_config=Mock(),
        metric_types={Gauge: _FakeMetric, Counter: counter_cls, Histogram: _FakeMetric},
        labelnames=["model_name", "engine"],
        per_engine_labelvalues=per_engine_labelvalues or {0: ["model", "0"]},
    )
    assert isinstance(prom, ECMooncakeConnectorProm)
    return prom


def _make_minimal_worker(*, is_producer: bool = True, is_consumer: bool = True):
    worker = object.__new__(ECMooncakeWorker)
    worker.is_producer = is_producer
    worker.is_consumer = is_consumer
    worker._buffer_device = "cpu"
    worker._consumer_rank_resolved = True
    worker._is_receiving_rank = True
    worker._collecting_sources = False
    worker._output_store = None
    worker._store_loader = None
    worker._store_read_results = {}
    worker._store_copy_done = set()
    worker._failed_saves = set()
    worker._completed_loads = set()
    worker._failed_loads = set()
    worker._collect_stats = True
    worker._stats = ECMooncakeConnectorStats()
    worker._push_ready = Mock()
    worker._producer_pushes = ProducerPushManager(lambda: None)
    worker._consumer_memory = Mock()
    worker._consumer_memory.drain_reclaimed.return_value = set()
    worker._reservations = Mock()
    worker._transfer = Mock()
    worker._transfer.acquire_sources.return_value = []
    worker._producer_memory = Mock()
    worker._producer_memory.stage.return_value = None
    worker._control_executor = Mock()
    worker._shard_pool = None
    worker._shard_pool_lock = threading.Lock()
    return worker


def _make_minimal_scheduler():
    scheduler = object.__new__(ECMooncakeScheduler)
    scheduler._is_producer = True
    scheduler._is_consumer = True
    scheduler._collect_stats = True
    scheduler._stats = ECMooncakeConnectorStats()
    scheduler._failed_saves = set()
    scheduler._local_cache = set()
    scheduler._dropped = []
    scheduler._needed_by = {}
    scheduler._store_candidates = []
    scheduler._store_loading = None
    scheduler._pushes_to_prepare = {}
    scheduler._pending_cancels = {}
    scheduler._drain_pending = False
    scheduler._transfers = Mock()
    scheduler._transfers.take_unavailable_requests.return_value = set()
    scheduler._transfers.expire.return_value = []
    scheduler._transfers.drain_orphaned.return_value = []
    scheduler._transfers.take_loads_to_dispatch.return_value = []
    scheduler._queue_cancel = Mock()
    return scheduler


def test_stats_container_aggregate_reduce_and_state():
    s1 = ECMooncakeConnectorStats()
    assert s1.is_empty()

    s1.increase_counter(ECMooncakeMetricName.PUSH_BYTES, 1024)
    s1.increase_counter(ECMooncakeMetricName.PUSH_BYTES, 512)
    s1.observe_histogram(ECMooncakeMetricName.PUSH_DURATION, 0.01)

    s2 = ECMooncakeConnectorStats()
    s2.increase_counter(ECMooncakeMetricName.PUSH_BYTES, 256)
    s2.observe_histogram(ECMooncakeMetricName.PUSH_DURATION, 0.03)
    s2.increase_counter(ECMooncakeMetricName.LOAD_FAILURES, 2)

    s1.aggregate(s2)
    reduced = s1.reduce()
    assert reduced[ECMooncakeMetricName.PUSH_BYTES] == 1792
    assert reduced[f"{ECMooncakeMetricName.PUSH_DURATION}_count"] == 2
    assert reduced[f"{ECMooncakeMetricName.PUSH_DURATION}_sum"] == pytest.approx(0.04)
    assert reduced[ECMooncakeMetricName.LOAD_FAILURES] == 2

    state = s1.__getstate__()
    assert "_lock" not in state
    restored = object.__new__(ECMooncakeConnectorStats)
    restored.__setstate__(state)
    assert isinstance(restored, ECMooncakeConnectorStats)
    restored.increase_counter(ECMooncakeMetricName.LOAD_FAILURES, 1)
    assert restored.reduce()[ECMooncakeMetricName.LOAD_FAILURES] == 3

    snap = restored.clone_and_reset()
    assert snap is not None
    assert restored.is_empty()
    assert restored.clone_and_reset() is None

    restored.record_completed_push_batch(4096, 0.02)
    batch_snap = restored.clone_and_reset()
    assert batch_snap is not None
    assert batch_snap.reduce() == {
        ECMooncakeMetricName.PUSH_BYTES: 4096,
        ECMooncakeMetricName.PUSH_TIME: pytest.approx(0.02),
        f"{ECMooncakeMetricName.PUSH_DURATION}_count": 1,
        f"{ECMooncakeMetricName.PUSH_DURATION}_sum": pytest.approx(0.02),
        f"{ECMooncakeMetricName.PUSH_SIZE}_count": 1,
        f"{ECMooncakeMetricName.PUSH_SIZE}_sum": 4096,
    }


def test_prom_registration_and_engine_isolation():
    prom = _make_prom({0: ["model", "0"], 1: ["model", "1"]})
    registered = {name for _, name in prom._bound}
    assert registered == {
        ECMooncakeMetricName.PUSH_BYTES,
        ECMooncakeMetricName.PUSH_TIME,
        ECMooncakeMetricName.PUSH_DURATION,
        ECMooncakeMetricName.PUSH_SIZE,
        ECMooncakeMetricName.PUSH_FAILURES,
        ECMooncakeMetricName.LOAD_BYTES,
        ECMooncakeMetricName.LOAD_FAILURES,
        ECMooncakeMetricName.EXPIRED_TRANSFERS,
        ECMooncakeMetricName.UNAVAILABLE_REQUESTS,
        ECMooncakeMetricName.STORE_LOOKUPS,
        ECMooncakeMetricName.STORE_HITS,
        ECMooncakeMetricName.STORE_LOOKUP_FAILURES,
    }

    prom.observe(
        {
            _StatsKey.TYPES: {
                ECMooncakeMetricName.PUSH_BYTES: _MetricType.COUNTER,
                ECMooncakeMetricName.PUSH_DURATION: _MetricType.HISTOGRAM,
            },
            _StatsKey.DATA: {
                ECMooncakeMetricName.PUSH_BYTES: 4096,
                ECMooncakeMetricName.PUSH_DURATION: [0.005, 0.015],
            },
        },
        engine_idx=1,
    )

    assert prom._bound[(0, ECMooncakeMetricName.PUSH_BYTES)].increments == []
    assert prom._bound[(1, ECMooncakeMetricName.PUSH_BYTES)].increments == [4096]
    assert prom._bound[(1, ECMooncakeMetricName.PUSH_DURATION)].observed == [
        0.005,
        0.015,
    ]


def test_store_counters_export_per_engine():
    counts = {
        ECMooncakeMetricName.STORE_LOOKUPS: 5,
        ECMooncakeMetricName.STORE_HITS: 2,
        ECMooncakeMetricName.STORE_LOOKUP_FAILURES: 1,
    }
    stats = ECMooncakeConnectorStats()
    for name, value in counts.items():
        stats.increase_counter(name, value)

    registry = CollectorRegistry()
    prom = _make_prom(
        {0: ["model", "0"], 1: ["model", "1"]}, partial(Counter, registry=registry)
    )
    prom.observe(stats.data, engine_idx=1)
    for name, value in counts.items():
        for engine, expected in [("0", 0), ("1", value)]:
            labels = {"model_name": "model", "engine": engine}
            assert registry.get_sample_value(f"{name}_total", labels) == expected


def test_ec_connector_logging_with_mooncake_stats():
    ec_config = Mock()
    ec_config.ec_connector = "ECMooncakeConnector"
    ec_config.ec_connector_module_path = None
    ec_logging = ECConnectorLogging(ec_transfer_config=ec_config)

    stats = ECMooncakeConnector.build_ec_connector_stats()
    assert isinstance(stats, ECMooncakeConnectorStats)
    stats.increase_counter(ECMooncakeMetricName.PUSH_BYTES, 2048)
    ec_logging.observe(stats.data)

    logged: list[tuple] = []
    ec_logging.log(log_fn=lambda *args: logged.append(args))
    assert len(logged) == 1
    assert f"{ECMooncakeMetricName.PUSH_BYTES}=2048" in logged[0][1]


def test_worker_producer_push_metrics_and_failures():
    worker = _make_minimal_worker(is_producer=True, is_consumer=False)
    worker._notify_completions = Mock()

    tensor = torch.ones((4, 8), dtype=torch.float32)
    spec = ECMooncakePushSpec(
        mm_hash="h1",
        nbytes=tensor.nbytes,
        shape=tuple(tensor.shape),
        dtype="float32",
        consumer_zmq="tcp://127.0.0.1:9000",
        transfer_id="t1",
        request_id="req1",
    )
    record, _ = worker._producer_pushes.reserve(spec, Future)
    record.reservation_future.set_result(
        [
            {
                "reservation_id": "r1",
                "dst_session": "s0",
                "dst_ptr": 1234,
                "nbytes": tensor.nbytes,
                "write": True,
                "ready": False,
                "cached": False,
                "cancelled": False,
            },
            {
                "reservation_id": "r2",
                "dst_session": "s1",
                "dst_ptr": 5678,
                "nbytes": tensor.nbytes,
                "write": True,
                "ready": False,
                "cached": False,
                "cancelled": False,
            },
        ]
    )
    worker._producer_pushes.bind_source("h1", tensor, None)

    try:
        worker._push_batch([record])
    finally:
        if worker._shard_pool is not None:
            worker._shard_pool.shutdown(wait=True)
    stats = worker.get_ec_connector_stats()
    assert stats is not None
    reduced = stats.reduce()
    assert reduced[ECMooncakeMetricName.PUSH_BYTES] == 2 * tensor.nbytes
    assert reduced[ECMooncakeMetricName.PUSH_TIME] >= 0.0
    assert reduced[f"{ECMooncakeMetricName.PUSH_DURATION}_count"] == 1
    assert reduced[f"{ECMooncakeMetricName.PUSH_SIZE}_count"] == 1
    assert reduced[f"{ECMooncakeMetricName.PUSH_SIZE}_sum"] == 2 * tensor.nbytes
    assert worker.get_ec_connector_stats() is None

    # Failed push reported via poll() increments PUSH_FAILURES.
    fail_spec = ECMooncakePushSpec(
        mm_hash="h2",
        nbytes=tensor.nbytes,
        shape=tuple(tensor.shape),
        dtype="float32",
        consumer_zmq="tcp://127.0.0.1:9000",
        transfer_id="t2",
        request_id="req2",
    )
    fail_rec, _ = worker._producer_pushes.reserve(fail_spec, Future)
    worker._producer_pushes.fail([fail_rec], RuntimeError("boom"))
    worker._flush_pending_pushes = Mock()
    worker.build_connector_worker_meta()

    fail_stats = worker.get_ec_connector_stats()
    assert fail_stats is not None
    assert fail_stats.reduce() == {ECMooncakeMetricName.PUSH_FAILURES: 1}


def test_worker_consumer_load_metrics_and_collect_stats_false():
    worker = _make_minimal_worker(is_producer=False, is_consumer=True)
    ok_tensor = torch.zeros((2, 4), dtype=torch.float32)
    worker._reservations.take.side_effect = [
        SimpleNamespace(tensor=ok_tensor),
        RuntimeError("missing reservation"),
    ]

    encoder_cache: dict[str, torch.Tensor] = {"already_cached": ok_tensor}
    meta = ECMooncakeConnectorMetadata(
        loads=[
            ECMooncakeLoadSpec("already_cached", 32, (2, 4), "float32", "t0"),
            ECMooncakeLoadSpec("h_ok", ok_tensor.nbytes, (2, 4), "float32", "t1"),
            ECMooncakeLoadSpec("h_fail", 64, (2, 8), "float32", "t2"),
        ],
        collect_stats=True,
    )
    worker.start_load_caches(meta, encoder_cache)

    stats = worker.get_ec_connector_stats()
    assert stats is not None
    assert stats.reduce() == {
        ECMooncakeMetricName.LOAD_BYTES: ok_tensor.nbytes,
        ECMooncakeMetricName.LOAD_FAILURES: 1,
    }

    # Disable stats via metadata: neither loads nor failures are recorded.
    worker._reservations.take.side_effect = [RuntimeError("still failing")]
    meta_disabled = ECMooncakeConnectorMetadata(
        loads=[ECMooncakeLoadSpec("h_fail2", 64, (2, 8), "float32", "t3")],
        collect_stats=False,
    )
    worker.start_load_caches(meta_disabled, encoder_cache)
    assert worker.get_ec_connector_stats() is None


def test_scheduler_metrics_and_collect_stats_toggle():
    scheduler = _make_minimal_scheduler()
    scheduler._transfers.expire.return_value = [
        SimpleNamespace(transfer_id="t1"),
        SimpleNamespace(transfer_id="t2"),
    ]
    scheduler._failed_saves = {"req1"}
    scheduler._transfers.take_unavailable_requests.return_value = {"req2"}

    scheduler._expire_transfers()
    assert scheduler.take_unavailable_requests() == {"req1", "req2"}

    stats = scheduler.get_ec_connector_stats()
    assert stats is not None
    assert stats.reduce() == {
        ECMooncakeMetricName.EXPIRED_TRANSFERS: 2,
        ECMooncakeMetricName.UNAVAILABLE_REQUESTS: 2,
    }
    assert scheduler.get_ec_connector_stats() is None

    # Turn off collect_stats: scheduler skips recording and propagates False.
    scheduler.set_collect_stats(False)
    scheduler._failed_saves = {"req3"}
    scheduler._expire_transfers()
    assert scheduler.take_unavailable_requests() == {"req2", "req3"}
    assert scheduler.get_ec_connector_stats() is None

    sched_out = SimpleNamespace(
        free_encoder_mm_hashes=[],
        preempted_req_ids=set(),
    )
    meta = scheduler.build_connector_meta(sched_out)
    assert isinstance(meta, ECMooncakeConnectorMetadata)
    assert meta.collect_stats is False


def test_collect_stats_false_avoids_redundant_reset_and_push_timing(monkeypatch):
    worker = _make_minimal_worker(is_producer=True, is_consumer=False)
    worker._notify_completions = Mock()

    # Transition True -> False resets once; repeated False calls are lock-free no-ops.
    worker._sync_collect_stats(False)
    reset_spy = Mock(wraps=worker._stats.reset)
    monkeypatch.setattr(worker._stats, "reset", reset_spy)
    worker._sync_collect_stats(False)
    assert worker.get_ec_connector_stats() is None
    assert reset_spy.call_count == 0

    # Push still completes while collect_stats is False, without emitting stats.
    tensor = torch.ones((4, 8), dtype=torch.float32)
    spec = ECMooncakePushSpec(
        mm_hash="h_disabled",
        nbytes=tensor.nbytes,
        shape=tuple(tensor.shape),
        dtype="float32",
        consumer_zmq="tcp://127.0.0.1:9000",
        transfer_id="t_disabled",
        request_id="req_disabled",
    )
    record, _ = worker._producer_pushes.reserve(spec, Future)
    record.reservation_future.set_result(
        [
            {
                "reservation_id": "r1",
                "dst_session": "s0",
                "dst_ptr": 1234,
                "nbytes": tensor.nbytes,
                "write": True,
                "ready": False,
                "cached": False,
                "cancelled": False,
            }
        ]
    )
    worker._producer_pushes.bind_source("h_disabled", tensor, None)

    try:
        worker._push_batch([record])
    finally:
        if worker._shard_pool is not None:
            worker._shard_pool.shutdown(wait=True)

    assert worker._transfer.write.call_count == 1
    assert worker._notify_completions.call_count == 1
    assert worker.get_ec_connector_stats() is None
    assert worker._stats.is_empty()


def test_push_stats_recorded_before_complete_and_not_on_notify_failure(monkeypatch):
    worker = _make_minimal_worker(is_producer=True, is_consumer=False)
    worker._notify_completions = Mock()

    stats_present_on_complete: list[bool] = []
    orig_complete = worker._producer_pushes.complete

    def wrapped_complete(pushes):
        stats_present_on_complete.append(not worker._stats.is_empty())
        return orig_complete(pushes)

    monkeypatch.setattr(worker._producer_pushes, "complete", wrapped_complete)

    tensor = torch.ones((2, 8), dtype=torch.float32)
    spec = ECMooncakePushSpec(
        mm_hash="h_order",
        nbytes=tensor.nbytes,
        shape=tuple(tensor.shape),
        dtype="float32",
        consumer_zmq="tcp://127.0.0.1:9000",
        transfer_id="t_order",
        request_id="req_order",
    )
    record, _ = worker._producer_pushes.reserve(spec, Future)
    record.reservation_future.set_result(
        [
            {
                "reservation_id": "r1",
                "dst_session": "s0",
                "dst_ptr": 1234,
                "nbytes": tensor.nbytes,
                "write": True,
                "ready": False,
                "cached": False,
                "cancelled": False,
            }
        ]
    )
    worker._producer_pushes.bind_source("h_order", tensor, None)

    try:
        worker._push_batch([record])
    finally:
        if worker._shard_pool is not None:
            worker._shard_pool.shutdown(wait=True)
            worker._shard_pool = None

    assert stats_present_on_complete == [True]
    snap = worker.get_ec_connector_stats()
    assert snap is not None
    assert snap.reduce()[ECMooncakeMetricName.PUSH_BYTES] == tensor.nbytes

    # If completion notification fails after data write, do not record push bytes;
    # count only the failure when polled.
    worker._notify_completions = Mock(side_effect=RuntimeError("notify failed"))
    worker._abandon_pushes = Mock()
    spec_fail = ECMooncakePushSpec(
        mm_hash="h_notify_fail",
        nbytes=tensor.nbytes,
        shape=tuple(tensor.shape),
        dtype="float32",
        consumer_zmq="tcp://127.0.0.1:9000",
        transfer_id="t_notify_fail",
        request_id="req_notify_fail",
    )
    rec_fail, _ = worker._producer_pushes.reserve(spec_fail, Future)
    rec_fail.reservation_future.set_result(
        [
            {
                "reservation_id": "r2",
                "dst_session": "s0",
                "dst_ptr": 5678,
                "nbytes": tensor.nbytes,
                "write": True,
                "ready": False,
                "cached": False,
                "cancelled": False,
            }
        ]
    )
    worker._producer_pushes.bind_source("h_notify_fail", tensor, None)

    try:
        worker._push_batch([rec_fail])
    finally:
        if worker._shard_pool is not None:
            worker._shard_pool.shutdown(wait=True)

    assert worker.get_ec_connector_stats() is None
    worker._flush_pending_pushes = Mock()
    worker.build_connector_worker_meta()
    fail_snap = worker.get_ec_connector_stats()
    assert fail_snap is not None
    assert fail_snap.reduce() == {ECMooncakeMetricName.PUSH_FAILURES: 1}


def test_partial_fanout_write_failure_reports_failed_push_and_zero_bytes():
    worker = _make_minimal_worker(is_producer=True, is_consumer=False)
    worker._notify_completions = Mock()
    worker._abandon_pushes = Mock()

    written_sessions: list[str] = []

    def partial_write(session, srcs, dsts, lengths):
        written_sessions.append(session)
        if session == "s1":
            raise RuntimeError("shard s1 write failed")

    worker._transfer.write.side_effect = partial_write

    tensor = torch.ones((4, 8), dtype=torch.float32)
    spec = ECMooncakePushSpec(
        mm_hash="h_partial",
        nbytes=tensor.nbytes,
        shape=tuple(tensor.shape),
        dtype="float32",
        consumer_zmq="tcp://127.0.0.1:9000",
        transfer_id="t_partial",
        request_id="req_partial",
    )
    record, _ = worker._producer_pushes.reserve(spec, Future)
    record.reservation_future.set_result(
        [
            {
                "reservation_id": "r0",
                "dst_session": "s0",
                "dst_ptr": 1234,
                "nbytes": tensor.nbytes,
                "write": True,
                "ready": False,
                "cached": False,
                "cancelled": False,
            },
            {
                "reservation_id": "r1",
                "dst_session": "s1",
                "dst_ptr": 5678,
                "nbytes": tensor.nbytes,
                "write": True,
                "ready": False,
                "cached": False,
                "cancelled": False,
            },
        ]
    )
    worker._producer_pushes.bind_source("h_partial", tensor, None)

    try:
        worker._push_batch([record])
    finally:
        if worker._shard_pool is not None:
            worker._shard_pool.shutdown(wait=True)

    assert sorted(written_sessions) == ["s0", "s1"]
    worker._notify_completions.assert_not_called()
    assert worker.get_ec_connector_stats() is None

    worker._flush_pending_pushes = Mock()
    worker.build_connector_worker_meta()
    final_snap = worker.get_ec_connector_stats()
    assert final_snap is not None
    assert final_snap.reduce() == {ECMooncakeMetricName.PUSH_FAILURES: 1}
    assert worker.get_ec_connector_stats() is None


def test_scheduler_expire_counts_loading_to_unavailable_timeout():
    scheduler = _make_minimal_scheduler()
    table = SchedulerTransferTable(1024, 60.0)
    spec = ECMooncakeLoadSpec("h_load", 64, (2, 8), "float32", "t_load")
    table.observe_ready(spec, deadline=100.0)
    record = table.begin_load("h_load", "t_load", request_id="req_load", deadline=0.0)
    assert record is not None
    assert record.state is SchedulerTransferState.LOADING

    scheduler._transfers = table
    scheduler._expire_transfers()

    assert record.state is SchedulerTransferState.UNAVAILABLE
    assert scheduler.take_unavailable_requests() == {"req_load"}

    stats = scheduler.get_ec_connector_stats()
    assert stats is not None
    assert stats.reduce() == {
        ECMooncakeMetricName.EXPIRED_TRANSFERS: 1,
        ECMooncakeMetricName.UNAVAILABLE_REQUESTS: 1,
    }
    assert scheduler.get_ec_connector_stats() is None
