# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import closing
from threading import Event
from unittest.mock import Mock

import pytest
from prometheus_client import REGISTRY, Counter, Gauge, Histogram

from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import (
    BlockTransferPlan,
    RankTopology,
    UMBPConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.embedded import (
    _MoriClient,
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


@pytest.fixture
def restore():
    client = Mock(spec=_MoriClient)
    worker = UMBPStoreConnectorWorker(
        _MoriWorkerHandle(client, "test", RankTopology(), "", 1, 5)
    )
    with closing(worker):
        yield worker, client.batch_get_ranges_into_ptr


def test_partial_restore_counts_one_failed_job(restore, default_vllm_config, request):
    worker, read = restore
    read.return_value = [True, False, False]
    plans = [BlockTransferPlan(str(i), i) for i in range(3)]
    worker.start_load_kv(None, UMBPConnectorMetadata(load_requests={"req": plans}))
    assert worker.get_block_ids_with_load_errors() == {1, 2}
    stats = worker.get_kv_connector_stats()
    assert stats is not None
    assert worker.get_kv_connector_stats() is None

    legacy = UMBPStoreConnectorStats()
    legacy.record("load", submitted=1, completed=1, num_bytes=32)
    combined = legacy.aggregate(stats).aggregate(stats)
    assert combined.reduce() == {
        "load_submitted": 7,
        "load_completed": 3,
        "load_failed": 4,
        "load_num_bytes": 32,
        "load_failed_jobs_backend_failure": 2,
    }
    unregister_vllm_metrics()
    request.addfinalizer(unregister_vllm_metrics)
    prom = UMBPStorePromMetrics(
        default_vllm_config,
        {Counter: Counter, Gauge: Gauge, Histogram: Histogram},
        ["model_name", "engine"],
        {0: ["model", "0"]},
    )
    metric = "vllm:umbp_restore_failed_jobs_total"
    labels = {"model_name": "model", "engine": "0", "reason": "backend_failure"}
    prom.observe(legacy.data)
    assert REGISTRY.get_sample_value(metric, labels) is None
    prom.observe(combined.data)
    assert REGISTRY.get_sample_value(metric, labels) == 2


@pytest.mark.parametrize("preempt", [False, True])
def test_active_deadline_count_survives_interval_reset(preempt):
    entered, release = Event(), Event()

    def read(*args):
        entered.set()
        assert release.wait(timeout=10)
        return [True]

    client = Mock(spec=_MoriClient)
    client.batch_get_ranges_into_ptr.side_effect = read
    handle = _MoriWorkerHandle(client, "test", RankTopology(), "", 1, 0)
    with closing(UMBPStoreConnectorWorker(handle)) as worker:
        try:
            worker.start_load_kv(
                None,
                UMBPConnectorMetadata(
                    async_load=True,
                    load_requests={"req": [BlockTransferPlan("key", 0)]},
                ),
            )
            assert entered.wait(timeout=10)
            with pytest.raises(TimeoutError):
                if preempt:
                    worker.handle_preemptions(
                        UMBPConnectorMetadata(preempted_request_ids={"req"})
                    )
                else:
                    worker.get_finished(set())
            stats = worker.get_kv_connector_stats()
            assert stats is not None
            snapshot = stats.reduce()
            assert snapshot["load_deadline_exceeded_jobs"] == 1
            assert snapshot["load_failed"] == 0
            if not preempt:
                with pytest.raises(TimeoutError):
                    worker.get_finished(set())
            assert worker.get_kv_connector_stats() is None
            assert worker.get_block_ids_with_load_errors() == set()
        finally:
            release.set()


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        (TimeoutError("backend already stopped"), "backend_timeout"),
        (ValueError("unexpected"), "other"),
        ([], "invalid_response"),
        ([True, False], "invalid_response"),
    ],
)
def test_restore_failure_is_terminal_without_a_wait_deadline(restore, response, reason):
    worker, read = restore
    if isinstance(response, Exception):
        read.side_effect = response
    else:
        read.return_value = response
    worker.start_load_kv(
        None,
        UMBPConnectorMetadata(load_requests={"req": [BlockTransferPlan("key", 0)]}),
    )
    assert worker.get_block_ids_with_load_errors() == {0}
    snapshot = worker.get_kv_connector_stats().reduce()
    assert snapshot["load_failed"] == 1
    assert snapshot[f"load_failed_jobs_{reason}"] == 1
    assert snapshot.get("load_deadline_exceeded_jobs", 0) == 0
    assert worker.get_finished(set()) == (None, None)
    assert worker.get_kv_connector_stats() is None


@pytest.mark.parametrize("done_at_check", [False, True])
def test_wait_recovers_actual_result_when_transfer_finishes_at_deadline(
    monkeypatch, done_at_check
):
    """Force the backend to finish on either side of wait's final done check."""
    entered, release, finished = Event(), Event(), Event()

    def read(*args):
        entered.set()
        assert release.wait(timeout=10)
        if not done_at_check:
            raise ValueError("backend stopped")
        return [True]

    client = Mock(spec=_MoriClient)
    client.batch_get_ranges_into_ptr.side_effect = read
    with closing(_MoriWorkerHandle(client, "test", RankTopology(), "", 1, 0)) as handle:
        job = handle.load([BlockTransferPlan("key", 0)])
        try:
            assert entered.wait(timeout=10)
            future = handle._futures[id(job)]
            future.add_done_callback(lambda _: finished.set())
            is_done = future.done

            def finish_at_check():
                previously_done = is_done()
                release.set()
                assert finished.wait(timeout=10)
                return is_done() if done_at_check else previously_done

            monkeypatch.setattr(future, "done", finish_at_check)
            if done_at_check:
                assert handle.wait(job).completed_keys == {"key"}
                assert not job.failed_keys
            else:
                with pytest.raises(TimeoutError, match="buffers still in use"):
                    handle.wait(job)
                result = handle.poll(job)
                assert result is not None
                assert result.failed_keys == {"key"}
                assert job.error == "backend stopped"
        finally:
            release.set()
