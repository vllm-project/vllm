# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest

from vllm.v1.kv_offload.base import ReqContext, make_offload_key
from vllm.v1.kv_offload.tiering.base import JobResult
from vllm.v1.kv_offload.tiering.manager import JobKind, TieringTransferJob
from vllm.v1.kv_offload.tiering.obj.store_pacer import StorePacer, StoreSlice


def make_store(job_id: int, size: int) -> TieringTransferJob:
    return TieringTransferJob(
        job_id=job_id,
        req_context=ReqContext(req_id=str(job_id)),
        keys=[make_offload_key(f"{job_id}-{i}".encode(), 0) for i in range(size)],
        kind=JobKind.STORE,
        chunk_ids=np.arange(size, dtype=np.int32)[::-1],
    )


@pytest.mark.parametrize("tail_time,expected", [(0.125, 0.875), (None, None)])
def test_idle_slicing_and_out_of_order_completions(tail_time, expected):
    sent: list[StoreSlice] = []
    pacer = StorePacer(sent.append, 200)
    job = make_store(1, 10)
    pacer.submit_store(job)
    assert not sent
    pacer.release_stores()
    pacer.release_stores()
    assert [len(s.keys) for s in sent] == [4, 4]

    pacer.on_slice_finished(sent[1], True, 0.25)
    pacer.release_stores()
    assert [len(s.keys) for s in sent] == [4, 4, 2]
    assert [k for s in sent for k in s.keys] == list(job.keys)
    np.testing.assert_array_equal(
        np.concatenate([s.chunk_ids for s in sent]), job.chunk_ids
    )
    pacer.on_slice_finished(sent[2], True, tail_time)
    assert not pacer.take_finished()
    pacer.on_slice_finished(sent[0], True, 0.5)
    assert pacer.take_finished() == [JobResult(1, True, transfer_time=expected)]
    assert not pacer.take_finished()


@pytest.mark.parametrize("read", ["load", "retry"])
def test_yield_four_steps_per_backlog(read):
    sent: list[StoreSlice] = []
    pacer = StorePacer(sent.append, 200)
    if read == "load":
        pacer.on_load_submitted(0)

    def step():
        if read == "retry":
            pacer.on_lookup_retry()
        pacer.release_stores()

    for first in (1, 3):
        pacer.submit_store(make_store(first, 1))
        pacer.submit_store(make_store(first + 1, 1))
        for _ in range(4):
            step()
            assert not sent
        for job_id in (first, first + 1):
            step()
            [store_slice] = sent
            assert store_slice.job.job_id == job_id
            pacer.on_slice_finished(sent.pop(), True, None)
            assert pacer.take_finished() == [JobResult(job_id, True)]


@pytest.mark.parametrize(
    "chunks,held,idle,reading",
    [
        (200, 30, 2, 0),
        (200, 31, 8, 0),
        (200, 60, 12, 0),
        (200, 61, 12, 1),
        (200, 90, 12, 3),
        (200, 119, 12, 6),
        (200, 120, 12, 12),
        (80, 32, 8, 0),
        (80, 33, 9, 1),
    ],
)
def test_held_chunk_ramp(chunks, held, idle, reading):
    for has_reads, expected in [(False, idle), (True, reading)]:
        sent: list[StoreSlice] = []
        pacer = StorePacer(sent.append, chunks)
        pacer.submit_store(make_store(1, held))
        if has_reads:
            pacer.on_lookup_retry()
        pacer.release_stores()
        assert len(sent) == expected


def test_held_keys_count_until_the_last_slice_finishes():
    sent: list[StoreSlice] = []
    pacer = StorePacer(sent.append, 200)
    pacer.submit_store(make_store(1, 8))
    pacer.release_stores()
    pacer.on_slice_finished(sent[0], True, None)
    pacer.submit_store(make_store(2, 63))
    pacer.on_load_submitted(0)
    pacer.release_stores()  # 71 held keys allow two slices, one already in flight.
    assert [s.job.job_id for s in sent] == [1, 1, 2]
    pacer.on_slice_finished(sent[1], True, None)
    pacer.release_stores()  # 63 held keys allow only the outstanding slice.
    assert len(sent) == 3


def test_synchronous_failures_consume_slots_and_skip_unsent_keys():
    sent: list[StoreSlice] = []

    def reject(store_slice: StoreSlice) -> None:
        sent.append(store_slice)
        pacer.on_slice_finished(store_slice, False, None)

    pacer = StorePacer(reject, 200)
    for job_id, size in enumerate([120, 9, 9, 9]):
        pacer.submit_store(make_store(job_id, size))
    pacer.release_stores()
    # The first failure drops the cap from twelve to two.
    assert [s.job.job_id for s in sent] == [0, 1]
    assert pacer.take_finished() == [JobResult(0, False), JobResult(1, False)]
    pacer.release_stores()
    assert pacer.take_finished() == [JobResult(2, False), JobResult(3, False)]


@pytest.mark.parametrize("size", [8, 12])
def test_failure_skips_only_its_own_unsent_tail(size):
    sent: list[StoreSlice] = []
    pacer = StorePacer(sent.append, 200)
    pacer.submit_store(make_store(1, size))
    pacer.submit_store(make_store(2, 1))
    pacer.release_stores()
    pacer.on_slice_finished(sent[0], False, None)
    assert not pacer.take_finished()
    pacer.release_stores()
    assert [s.job.job_id for s in sent] == [1, 1, 2]
    pacer.on_slice_finished(sent[2], True, None)
    assert pacer.take_finished() == [JobResult(2, True)]
    pacer.on_slice_finished(sent[1], True, 0.5)
    assert pacer.take_finished() == [JobResult(1, False)]
    assert not pacer.take_finished()


def test_failed_dispatched_job_leaves_next_job_at_queue_head():
    sent: list[StoreSlice] = []
    pacer = StorePacer(sent.append, 200)
    pacer.submit_store(make_store(1, 4))
    pacer.submit_store(make_store(2, 8))
    pacer.release_stores()
    assert [s.job.job_id for s in sent] == [1, 2]

    pacer.on_slice_finished(sent[0], False, None)
    assert pacer.take_finished() == [JobResult(1, False)]
    pacer.release_stores()
    assert [s.job.job_id for s in sent] == [1, 2, 2]
    pacer.on_slice_finished(sent[1], True, None)
    assert not pacer.take_finished()
    pacer.on_slice_finished(sent[2], True, None)
    assert pacer.take_finished() == [JobResult(2, True)]
    assert not pacer.take_finished()


def test_raising_submit_fails_job_and_propagates():
    def fail(store_slice: StoreSlice) -> None:
        raise OSError("submit failed")

    pacer = StorePacer(fail, 200)
    pacer.submit_store(make_store(1, 9))
    with pytest.raises(OSError, match="submit failed"):
        pacer.release_stores()
    pacer.release_stores()
    assert pacer.take_finished() == [JobResult(1, False)]


def test_empty_store_finishes_immediately():
    sent: list[StoreSlice] = []
    pacer = StorePacer(sent.append, 0)
    pacer.submit_store(make_store(1, 0))
    assert pacer.take_finished() == [JobResult(1, True)]
    pacer.release_stores()
    assert not sent


def test_cancel_waits_for_in_flight_slices_and_preserves_loads():
    sent: list[StoreSlice] = []
    pacer = StorePacer(sent.append, 200)
    pacer.submit_store(make_store(1, 9))
    pacer.submit_store(make_store(2, 1))
    pacer.release_stores()
    first, second = sent
    pacer.on_load_submitted(0)
    for _ in range(4):
        pacer.release_stores()
    pacer.cancel_queued()
    pacer.cancel_queued()
    assert pacer.take_finished() == [JobResult(2, False)]
    pacer.on_slice_finished(first, True, 0.25)
    assert not pacer.take_finished()
    pacer.on_slice_finished(second, True, 0.5)
    assert pacer.take_finished() == [JobResult(1, False)]

    pacer.submit_store(make_store(3, 1))
    pacer.release_stores()
    assert sent == [first, second]
    pacer.on_load_finished(0)
    pacer.on_lookup_retry()
    pacer.cancel_queued()
    assert pacer.take_finished() == [JobResult(3, False)]
    pacer.submit_store(make_store(4, 1))
    pacer.release_stores()
    assert [s.job.job_id for s in sent] == [1, 1, 4]
