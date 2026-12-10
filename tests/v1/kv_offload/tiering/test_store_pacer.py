# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""StorePacer holds a tier's stores while reads wait on it, and sends them
back in slices."""

import numpy as np

from vllm.v1.kv_offload.base import ReqContext, make_offload_key
from vllm.v1.kv_offload.tiering import store_pacer
from vllm.v1.kv_offload.tiering.manager import TieringTransferJob
from vllm.v1.kv_offload.tiering.store_pacer import StorePacer, StoreSlice

_BLOCK_BYTES = 16


def _job(job_id: int, num_keys: int) -> TieringTransferJob:
    keys = [make_offload_key(f"{job_id}-{i}".encode(), 0) for i in range(num_keys)]
    return TieringTransferJob(
        job_id=job_id,
        req_context=ReqContext(req_id=f"req{job_id}"),
        keys=keys,
        is_promotion=False,
        chunk_ids=np.arange(num_keys, dtype=np.int64),
    )


def _pacer(num_primary_chunks: int = 64) -> tuple[StorePacer, list[StoreSlice]]:
    sent: list[StoreSlice] = []
    return StorePacer(sent.append, num_primary_chunks, _BLOCK_BYTES), sent


def _finish(pacer: StorePacer, slices: list[StoreSlice], success: bool = True):
    for store_slice in slices:
        pacer.on_slice_finished(
            store_slice, success, 0.01, len(store_slice.keys) * _BLOCK_BYTES
        )


def test_store_waits_until_loads_on_the_tier_finish():
    pacer, sent = _pacer()
    pacer.on_load_submitted(1)
    pacer.submit_store(_job(2, 4))

    pacer.release_stores()
    assert not sent

    pacer.on_load_finished(1)
    pacer.release_stores()
    assert [len(s.keys) for s in sent] == [4]


def test_stores_go_out_only_from_release_stores():
    """Mid-step, the pacer cannot see loads the tier is about to get, so taking
    results sends nothing."""
    pacer, sent = _pacer()
    pacer.submit_store(_job(1, 4))

    pacer.take_finished()
    assert not sent


def test_store_waits_for_a_lookup_retried_in_the_same_step():
    pacer, sent = _pacer()
    pacer.submit_store(_job(1, 4))

    pacer.on_lookup_retry()
    pacer.release_stores()
    assert not sent

    pacer.release_stores()
    assert len(sent) == 1


def test_job_result_waits_for_all_its_slices():
    """A job is split into slices; its one result sums them and fails if any
    slice failed."""
    pacer, sent = _pacer()
    job = _job(1, 6)
    pacer.submit_store(job)

    pacer.release_stores()
    _finish(pacer, sent)
    assert not pacer.take_finished()

    pacer.release_stores()
    assert [list(s.chunk_ids) for s in sent] == [[0, 1, 2, 3], [4, 5]]
    _finish(pacer, sent[1:], success=False)
    [result] = pacer.take_finished()
    assert result.job_id == job.job_id
    assert not result.success
    assert result.transfer_bytes == 6 * _BLOCK_BYTES


def test_catch_up_keeps_one_slice_in_flight_while_reads_wait(monkeypatch):
    """Past the yield limit a waiting load still goes first, but one slice
    stays in flight so the queue keeps draining."""
    monkeypatch.setattr(store_pacer, "STORE_CATCH_UP_MAX_KEYS", 1)
    pacer, sent = _pacer()
    pacer.on_load_submitted(1)
    pacer.submit_store(_job(2, 40))

    pacer.release_stores()
    pacer.release_stores()
    assert [len(s.keys) for s in sent] == [1]

    _finish(pacer, sent)
    pacer.release_stores()
    assert [len(s.keys) for s in sent] == [1, 1]


def test_catch_up_slices_in_flight_stay_bounded(monkeypatch):
    """However long the queue, catch-up stops adding slices once those in
    flight hold twice the yield limit."""
    monkeypatch.setattr(store_pacer, "STORE_YIELD_MAX_QUEUED_FRAC", 0.0)
    monkeypatch.setattr(store_pacer, "STORE_YIELD_MIN_QUEUED_KEYS", 2)
    monkeypatch.setattr(store_pacer, "STORE_CATCH_UP_MAX_KEYS", 1)
    pacer, sent = _pacer()
    pacer.submit_store(_job(1, 20))

    pacer.release_stores()

    assert len(sent) == 4


def test_cancel_queued_fails_unsent_stores():
    """An unsent job fails at once; a partly sent one fails once its slices in
    flight finish."""
    pacer, sent = _pacer()
    partly_sent, unsent = _job(1, 6), _job(2, 4)
    pacer.submit_store(partly_sent)
    pacer.submit_store(unsent)
    pacer.release_stores()

    pacer.cancel_queued()
    assert [(r.job_id, r.success) for r in pacer.take_finished()] == [(2, False)]

    _finish(pacer, sent)
    assert [(r.job_id, r.success) for r in pacer.take_finished()] == [(1, False)]
    pacer.release_stores()
    assert len(sent) == 1


def test_window_grows_while_parallel_slices_raise_throughput(monkeypatch):
    """Slices that finish together in the time one takes grow the window past
    2 within a few steps."""
    monkeypatch.setattr(store_pacer, "STORE_SLICE_MAX_KEYS", 1)
    now = [0.0]
    monkeypatch.setattr(store_pacer.time, "monotonic", lambda: now[0])
    pacer, sent = _pacer()
    pacer.submit_store(_job(1, 28))

    pacer.release_stores()
    batches = [len(sent)]
    for _ in range(7):
        now[0] += 0.1
        in_flight = len(sent)
        _finish(pacer, sent[-batches[-1] :])
        pacer.release_stores()
        batches.append(len(sent) - in_flight)

    assert max(batches) >= 4


def test_empty_store_finishes_without_a_slice():
    pacer, sent = _pacer()
    pacer.submit_store(_job(1, 0))

    [result] = pacer.take_finished()
    assert result.success and not sent
