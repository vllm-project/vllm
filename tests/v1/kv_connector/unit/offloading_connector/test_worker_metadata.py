# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingWorkerMetadata,
)

pytestmark = pytest.mark.cpu_test


def test_aggregate_sums_counts():
    meta1 = OffloadingWorkerMetadata(completed_jobs={42: 1, 7: 1})
    meta2 = OffloadingWorkerMetadata(completed_jobs={42: 1, 7: 1})
    result = meta1.aggregate(meta2)
    assert isinstance(result, OffloadingWorkerMetadata)
    assert result.completed_jobs == {42: 2, 7: 2}


def test_aggregate_disjoint_jobs():
    meta1 = OffloadingWorkerMetadata(completed_jobs={42: 1, 7: 1})
    meta2 = OffloadingWorkerMetadata(completed_jobs={43: 1, 8: 1})
    result = meta1.aggregate(meta2)
    assert isinstance(result, OffloadingWorkerMetadata)
    assert result.completed_jobs == {42: 1, 7: 1, 43: 1, 8: 1}


def test_aggregate_multiple_workers():
    meta1 = OffloadingWorkerMetadata(completed_jobs={42: 1, 43: 1, 7: 1})
    meta2 = OffloadingWorkerMetadata(completed_jobs={42: 1, 7: 1, 8: 1})
    meta3 = OffloadingWorkerMetadata(completed_jobs={42: 1, 43: 1, 8: 1})
    result = meta1.aggregate(meta2).aggregate(meta3)
    assert isinstance(result, OffloadingWorkerMetadata)
    assert result.completed_jobs == {42: 3, 43: 2, 7: 2, 8: 2}


def test_aggregate_keeps_a_failure_reported_by_any_worker():
    ok = OffloadingWorkerMetadata(completed_jobs={1: 1})
    failed = OffloadingWorkerMetadata(completed_jobs={1: 1}, failed_jobs={1})
    ok_then_failed = ok.aggregate(failed)
    assert isinstance(ok_then_failed, OffloadingWorkerMetadata)
    assert ok_then_failed.failed_jobs == {1}
    failed_then_ok = failed.aggregate(ok)
    assert isinstance(failed_then_ok, OffloadingWorkerMetadata)
    assert failed_then_ok.failed_jobs == {1}


def test_aggregate_transfer_stats():
    meta1 = OffloadingWorkerMetadata()
    meta2 = OffloadingWorkerMetadata()
    for meta, size in ((meta1, 10), (meta2, 20)):
        meta.transfer_stats.increase_counter("bytes", size)
        meta.transfer_stats.observe_histogram("size", size)

    result = meta1.aggregate(meta2)

    assert isinstance(result, OffloadingWorkerMetadata)
    _, values = result.transfer_stats.metric_sections()
    assert values == {"bytes": {(): 30}, "size": {(): [10, 20]}}
    for meta, size in ((meta1, 10), (meta2, 20)):
        _, original = meta.transfer_stats.metric_sections()
        assert original == {"bytes": {(): size}, "size": {(): [size]}}
