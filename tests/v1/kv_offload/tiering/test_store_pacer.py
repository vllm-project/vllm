# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Store pacing and adaptive window tests."""

import pytest

from tests.v1.kv_offload.tiering.conftest import make_store_job
from vllm.v1.kv_offload.tiering import store_pacer
from vllm.v1.kv_offload.tiering.store_pacer import StorePacer, StoreSlice, StoreWindow

_BLOCK_BYTES = 16


def _pacer(
    num_primary_chunks: int = 256, max_slices: int = 8, dedicated_readers: int = 0
) -> tuple[StorePacer, list[StoreSlice]]:
    sent: list[StoreSlice] = []
    pacer = StorePacer(
        sent.append,
        num_primary_chunks,
        _BLOCK_BYTES,
        max_slices=max_slices,
        dedicated_readers=dedicated_readers,
    )
    return pacer, sent


def _finish(pacer: StorePacer, slices: list[StoreSlice], success: bool = True):
    for store_slice in slices:
        pacer.on_slice_finished(
            store_slice, success, 0.01, len(store_slice.keys) * _BLOCK_BYTES
        )


def test_refill_starts_as_soon_as_the_last_load_finishes():
    pacer, sent = _pacer()
    pacer.on_load_submitted(1)
    pacer.on_load_submitted(2)
    pacer.submit_store(make_store_job(3, 4))
    pacer.release_stores()
    assert not sent

    pacer.on_load_finished(1)
    pacer.refill_stores()
    assert not sent

    pacer.on_load_finished(2)
    pacer.refill_stores()
    assert [len(s.keys) for s in sent] == [4]


@pytest.mark.parametrize("action", ["submit", "poll"])
def test_refill_continues_released_jobs_between_schedules(action):
    """An async output update need not be followed by another schedule."""
    pacer, sent = _pacer()
    pacer.submit_store(make_store_job(1, 12))
    pacer.refill_stores()
    assert not sent
    pacer.release_stores()
    assert len(sent) == 1

    if action == "submit":
        # Even a large new job must not trigger catch-up on released work.
        pacer.submit_store(make_store_job(2, 64))
    else:
        assert not pacer.take_finished()
    for i in range(3):
        _finish(pacer, [sent[i]])
        pacer.refill_stores()
        assert len(sent) == min(i + 2, 3)
    assert [(s.job.job_id, len(s.keys)) for s in sent] == [(1, 4)] * 3
    assert [r.job_id for r in pacer.take_finished()] == [1]
    if action == "submit":
        pacer.release_stores()
        assert sent[3].job.job_id == 2


def test_failed_tail_does_not_force_catch_up_on_the_next_job():
    pacer, sent = _pacer(max_slices=2)
    pacer.submit_store(make_store_job(1, 96))
    pacer.submit_store(make_store_job(2, 8))
    pacer.release_stores()
    assert len(sent) == 2
    _finish(pacer, sent, success=False)
    assert [(r.job_id, r.success) for r in pacer.take_finished()] == [(1, False)]
    pacer.refill_stores()
    assert [(s.job.job_id, len(s.keys)) for s in sent[2:]] == [(2, 4)]


def test_continuous_reads_yield_four_steps_per_backlog():
    """A stream of short jobs gets one continuous slice after the fourth step.
    A fresh arrival after the queue empties gets a new yield period."""
    pacer, sent = _pacer()
    pacer.on_load_submitted(0)
    for start in (1, 6):
        for i in range(start, start + 4):
            pacer.submit_store(make_store_job(i, 1))
            pacer.release_stores()
            for _ in range(5):
                pacer.refill_stores()
            assert not sent

        pacer.submit_store(make_store_job(start + 4, 6))
        pacer.release_stores()
        for size in [1, 1, 1, 1, 4, 2]:
            pacer.refill_stores()
            assert [len(s.keys) for s in sent] == [size]
            _finish(pacer, sent)
            sent.clear()
            pacer.refill_stores()
        assert not sent
        assert [r.job_id for r in pacer.take_finished()] == list(
            range(start, start + 5)
        )


def test_job_result_waits_for_all_its_slices():
    """A job's one result sums its slices and fails if any slice failed."""
    pacer, sent = _pacer()
    job = make_store_job(1, 6)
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
    assert result.transfer_time == 0.02


def test_out_of_order_completions_keep_the_last_timestamp_and_actual_bytes():
    pacer, sent = _pacer(max_slices=2)
    pacer.submit_store(make_store_job(1, 96))
    pacer.release_stores()
    # Failure drops the unsent tail but the first slice still owns its chunks.
    assert len(sent) == 2
    pacer.on_slice_finished(sent[1], False, None, 0, 10.0)
    assert not pacer.take_finished()
    pacer.on_slice_finished(sent[0], True, 0.5, 3 * _BLOCK_BYTES, 9.0)
    [result] = pacer.take_finished()
    assert not result.success
    assert result.finished_at == 10.0
    assert result.transfer_time == 0.5
    assert result.transfer_bytes == 3 * _BLOCK_BYTES


@pytest.mark.parametrize(
    ("chunks", "held", "idle", "reading"),
    [
        (64, 16, 1, 0),
        (64, 23, 2, 0),
        (64, 32, 3, 0),
        (64, 33, 3, 1),
        (64, 48, 6, 2),
        (64, 63, 8, 4),
        (64, 64, 8, 8),
        (1000, 150, 1, 0),
        (1000, 300, 3, 0),
        (1000, 301, 3, 1),
        (1000, 450, 6, 2),
        (1000, 599, 8, 4),
        (1000, 600, 8, 8),
    ],
)
def test_catch_up_grows_more_slowly_during_reads(chunks, held, idle, reading):
    """The cap rises from half the threshold without reads and doubles at the top
    during reads. Sending a slice alone releases no primary chunks."""
    for loads, expected in ((0, idle), (1, reading)):
        pacer, sent = _pacer(chunks)
        if loads:
            pacer.on_load_submitted(1)
        pacer.submit_store(make_store_job(2, held))
        pacer.release_stores()
        pacer.refill_stores()
        assert [len(s.keys) for s in sent] == [4] * expected


@pytest.mark.parametrize(
    ("readers", "expected"),
    [
        (1, [0, 0]),
        (2, [0, 16]),
        (16, [0] * 8 + [2, 4, 6, 8, 10, 12, 14, 16, 16]),
    ],
)
def test_dedicated_writers_ramp_up_above_half_read_capacity(readers, expected):
    pacer, sent = _pacer(max_slices=16, dedicated_readers=readers)
    pacer.submit_store(make_store_job(0, 64))
    for job_id, cap in enumerate(expected, 1):
        pacer.on_load_submitted(job_id)
        if job_id == 1:
            pacer.release_stores()
        else:
            pacer.refill_stores()
        assert [len(s.keys) for s in sent] == [4] * cap


def test_catch_up_refills_until_the_queue_can_yield():
    """Only completion of the first job lets the second job yield to reads."""
    pacer, sent = _pacer(num_primary_chunks=64)
    pacer.on_load_submitted(1)
    pacer.submit_store(make_store_job(2, 33))
    pacer.submit_store(make_store_job(3, 7))
    pacer.release_stores()
    for i in range(9):
        assert len(sent) == i + 1
        _finish(pacer, sent[i:])
        pacer.refill_stores()
    assert [len(s.keys) for s in sent] == [4] * 8 + [1]
    assert [r.job_id for r in pacer.take_finished()] == [2]
    pacer.on_load_finished(1)
    for i in (9, 10):
        pacer.refill_stores()
        _finish(pacer, sent[i:])
    assert [len(s.keys) for s in sent[9:]] == [4, 3]
    assert [r.job_id for r in pacer.take_finished()] == [3]


def test_catch_up_tail_cannot_train_the_window():
    """A full slice sent alone at the end of catch-up cannot start a probe."""
    pacer, sent = _pacer(num_primary_chunks=64)
    # Leave the window one sample short of doubling.
    pacer.submit_store(make_store_job(1, 12))
    for _ in range(3):
        pacer.release_stores()
        _finish(pacer, sent)
        sent.clear()

    pacer.submit_store(make_store_job(2, 28))
    pacer.release_stores()
    for count in (2, 2, 2, 1):
        assert len(sent) == count
        _finish(pacer, sent)
        sent.clear()
        pacer.refill_stores()

    pacer.submit_store(make_store_job(3, 8))
    pacer.release_stores()
    assert len(sent) == 1


def test_writes_beside_a_short_catch_up_slice_cannot_train_the_window(monkeypatch):
    now = 0.0
    monkeypatch.setattr(store_pacer.time, "monotonic", lambda: now)
    pacer, sent = _pacer(num_primary_chunks=64)

    def send_four_slices(job_id: int):
        nonlocal now
        pacer.submit_store(make_store_job(job_id, 16))
        for _ in range(4):
            pacer.release_stores()
            assert len(sent) == 1
            now += 0.1
            _finish(pacer, sent)
            sent.clear()

    send_four_slices(1)  # Grow the window to two.
    pacer.submit_store(make_store_job(2, 60))
    pacer.submit_store(make_store_job(3, 3))
    pacer.release_stores()
    _finish(pacer, sent)
    pacer.refill_stores()
    assert [len(s.keys) for s in sent[8:]] == [4] * 7 + [3]
    tail = sent.pop()
    _finish(pacer, sent[8:])
    sent.clear()

    # The short tail occupies the other slot throughout this round.
    send_four_slices(4)
    _finish(pacer, [tail])
    pacer.submit_store(make_store_job(5, 16))
    pacer.release_stores()
    assert len(sent) == 2


def test_cancel_queued_fails_unsent_stores():
    """A partly sent job fails only when its last active slice finishes."""
    pacer, sent = _pacer(num_primary_chunks=64, max_slices=2)
    pacer.submit_store(make_store_job(1, 32))
    pacer.submit_store(make_store_job(2, 4))
    pacer.release_stores()
    pacer.cancel_queued()
    assert [(r.job_id, r.success) for r in pacer.take_finished()] == [(2, False)]

    # Job 1 still holds all 32 chunks. With a load, the second writer
    # starts at exactly 64 held chunks.
    pacer.on_load_submitted(0)
    pacer.submit_store(make_store_job(3, 31))
    pacer.release_stores()
    assert [s.job.job_id for s in sent] == [1]
    pacer.submit_store(make_store_job(4, 1))
    pacer.release_stores()
    assert [s.job.job_id for s in sent] == [1, 3]

    # Once job 1 drains, the remaining 32 chunks yield to the load.
    _finish(pacer, sent)
    assert [(r.job_id, r.success) for r in pacer.take_finished()] == [(1, False)]
    pacer.refill_stores()
    assert len(sent) == 2
    pacer.on_load_finished(0)
    pacer.refill_stores()
    assert [s.job.job_id for s in sent] == [1, 3, 3]


def test_cancel_resets_yield_and_retry_but_preserves_active_loads():
    pacer, sent = _pacer()
    pacer.on_load_submitted(1)
    pacer.submit_store(make_store_job(2, 4))
    for _ in range(4):
        pacer.release_stores()
    pacer.on_lookup_retry()
    pacer.cancel_queued()
    pacer.submit_store(make_store_job(3, 4))
    pacer.release_stores()
    assert not sent
    pacer.on_load_finished(1)
    pacer.refill_stores()
    assert [s.job.job_id for s in sent] == [3]


@pytest.mark.parametrize("sample", ["idle", "trickle", "skipped", "failed", "short"])
def test_only_successful_full_idle_slices_grow_the_window(sample):
    pacer, sent = _pacer()
    if sample == "trickle":
        pacer.on_load_submitted(0)
    for i in range(4):
        pacer.submit_store(make_store_job(i + 1, 2 if sample == "short" else 4))
        if sample == "trickle":
            for _ in range(4):
                pacer.release_stores()
        pacer.release_stores()
        [s] = sent
        size = (len(s.keys) - int(sample == "skipped")) * _BLOCK_BYTES
        pacer.on_slice_finished(s, sample != "failed", 0.01, size)
        sent.clear()

    pacer.on_load_finished(0)
    pacer.submit_store(make_store_job(5, 8))
    pacer.release_stores()
    assert len(sent) == (2 if sample == "idle" else 1)


def test_rejected_submission_cannot_end_an_idle_restart():
    sent: list[StoreSlice] = []

    def submit(s: StoreSlice):
        if s.job.job_id == 2:
            pacer.on_slice_finished(s, False, None, 0)
        else:
            sent.append(s)

    pacer = StorePacer(submit, 64, _BLOCK_BYTES)
    pacer.submit_store(make_store_job(1, 16))
    for _ in range(4):
        pacer.release_stores()
        _finish(pacer, sent)
        sent.clear()
    pacer.release_stores()  # Idle with a learned window of two.
    pacer.submit_store(make_store_job(2, 6))
    pacer.submit_store(make_store_job(3, 12))
    pacer.release_stores()
    assert not sent
    assert [(r.job_id, r.success) for r in pacer.take_finished()] == [
        (1, True),
        (2, False),
    ]
    pacer.release_stores()
    assert len(sent) == 1
    _finish(pacer, sent)
    pacer.refill_stores()
    assert len(sent) == 3
    _finish(pacer, sent[1:])
    assert [(r.job_id, r.success) for r in pacer.take_finished()] == [(3, True)]


@pytest.mark.parametrize(
    ("max_slices", "batches"),
    [(2, (1, 1, 1, 1, 2, 2, 2, 2)), (3, (1, 1, 1, 1, 2, 2, 3, 3, 3, 3))],
)
def test_window_grows_to_the_writer_cap_and_stays(monkeypatch, max_slices, batches):
    now = 0.0
    monkeypatch.setattr(store_pacer.time, "monotonic", lambda: now)
    pacer, sent = _pacer(num_primary_chunks=1000, max_slices=max_slices)
    pacer.submit_store(make_store_job(1, 4 * sum(batches)))
    for expected in batches:
        pacer.release_stores()
        assert len(sent) == expected
        now += 0.1
        _finish(pacer, sent)
        sent.clear()
    assert [r.job_id for r in pacer.take_finished()] == [1]


def test_raising_submission_fails_its_job():
    def submit(store_slice: StoreSlice):
        raise OSError

    pacer = StorePacer(submit, 64, _BLOCK_BYTES)
    pacer.submit_store(make_store_job(1, 8))
    with pytest.raises(OSError):
        pacer.release_stores()
    assert [(r.job_id, r.success) for r in pacer.take_finished()] == [(1, False)]


def test_window_halves_after_two_congested_rounds():
    window = StoreWindow()
    for elapsed, expected in [(1, 2), (1, 4), (1, 8), (1, 8), (1.5, 8), (1.5, 4)]:
        for _ in range(window.round_size):
            window.on_slice_done(elapsed, _BLOCK_BYTES, window.limit)
        window.on_store_done(0)
        assert window.limit == expected


def test_window_reverts_an_unproductive_probe_and_holds():
    window = StoreWindow()

    def round_at(elapsed: float):
        for _ in range(window.round_size):
            window.on_slice_done(elapsed, _BLOCK_BYTES, window.limit)
        window.on_store_done(0)

    round_at(1.0)
    assert window.limit == 2
    round_at(2.0)
    assert window.limit == 1
    for _ in range(4):
        round_at(1.0)
        assert window.limit == 1
    round_at(1.0)
    assert window.limit == 2


def test_window_grows_while_parallel_slices_raise_throughput(monkeypatch):
    """Slices that finish together in the time one takes grow the window past
    2 within a few steps."""
    now = [0.0]
    monkeypatch.setattr(store_pacer.time, "monotonic", lambda: now[0])
    pacer, sent = _pacer(num_primary_chunks=1000)
    pacer.submit_store(make_store_job(1, 4 * 28))

    pacer.release_stores()
    batches = [len(sent)]
    for _ in range(7):
        now[0] += 0.1
        in_flight = len(sent)
        _finish(pacer, sent[-batches[-1] :])
        pacer.release_stores()
        batches.append(len(sent) - in_flight)

    assert max(batches) >= 4


def test_refill_after_the_last_slice_keeps_the_window(monkeypatch):
    """A tier whose slices all finish mid-step keeps its learned window; only a
    release with nothing to send restarts it at one slice."""
    now = [0.0]
    monkeypatch.setattr(store_pacer.time, "monotonic", lambda: now[0])
    pacer, sent = _pacer(num_primary_chunks=1000)
    pacer.submit_store(make_store_job(1, 4 * 28))
    pacer.release_stores()
    finished = 0
    while finished < 28:
        assert len(sent) > finished
        now[0] += 0.1
        _finish(pacer, sent[finished:])
        finished = len(sent)
        pacer.refill_stores()
        if finished < 28:
            pacer.release_stores()

    pacer.submit_store(make_store_job(2, 8))
    pacer.release_stores()
    assert len(sent) - 28 == 2


def test_empty_store_finishes_without_a_slice():
    pacer, sent = _pacer()
    pacer.submit_store(make_store_job(1, 0))

    [result] = pacer.take_finished()
    assert result.success and not sent
