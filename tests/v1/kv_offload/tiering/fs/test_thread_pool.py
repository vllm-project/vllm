# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import mmap
import threading
import time
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from itertools import chain
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest
import torch

from tests.v1.kv_offload.tiering.fs.utils import (
    make_fs_tier,
    make_offloading_spec,
    page_aligned_zero_tensor,
    run_in_background,
)
from vllm.v1.kv_offload.base import OffloadKey, ReqContext, make_offload_key
from vllm.v1.kv_offload.tiering.base import ParentContext
from vllm.v1.kv_offload.tiering.fs import manager as fs_manager
from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager
from vllm.v1.kv_offload.tiering.manager import JobKind, TieringTransferJob

_TIMEOUT = 5.0
_CTX = ReqContext(req_id="thread-pool-test")
_NUM_BLOCKS = 8
_BLOCK_ELEMENTS = 128 * mmap.PAGESIZE
_MOCK_OFFLOADING_SPEC = make_offloading_spec(enable_kv_cache_events=False)


class _JobSpec(NamedTuple):
    keys: tuple[int, ...]
    expected_batches: tuple[tuple[int, ...], ...] | None
    is_promotion: bool = False
    failed_key_ids: tuple[int, ...] = ()

    @property
    def chunk_ids(self) -> tuple[int, ...] | None:
        # same as keys for simplicity
        if self.expected_batches is None:
            return None
        return tuple(chain.from_iterable(self.expected_batches))


def key(n: int) -> OffloadKey:
    return make_offload_key(n.to_bytes(8, "big"), 0)


def make_job(
    job_id: int,
    keys: list[OffloadKey],
    chunk_ids: Sequence[int] | None,
    *,
    is_promotion: bool = False,
) -> TieringTransferJob:
    if is_promotion:
        slots = np.array(chunk_ids, dtype=np.int32) if chunk_ids is not None else None

        def allocate(keys, _positions, _ctx):
            return (list(keys), slots) if slots is not None else None

        return TieringTransferJob(
            kind=JobKind.PROMOTION,
            job_id=job_id,
            req_context=_CTX,
            keys=keys,
            alloc_fn=allocate,
        )
    assert chunk_ids is not None
    return TieringTransferJob(
        kind=JobKind.STORE,
        job_id=job_id,
        req_context=_CTX,
        keys=keys,
        chunk_ids=np.array(chunk_ids, dtype=np.int64),
    )


def _wait_for(condition: Callable[[], bool], failure: str) -> None:
    deadline = time.monotonic() + _TIMEOUT
    while not condition():
        assert time.monotonic() < deadline, failure
        time.sleep(0.01)


class _Gate:
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()

    def wait(self) -> None:
        self.entered.set()
        assert self.release.wait(2 * _TIMEOUT), "Worker gate was not released"


def _seed_block(tier: FileSystemTierManager, block_key: OffloadKey, value: int) -> None:
    path = Path(tier.file_mapper.get_file_name(block_key))
    path.parent.mkdir(parents=True, exist_ok=True)
    element = np.float32(value)
    path.write_bytes(element.tobytes() * (tier.block_size_bytes // element.itemsize))


@pytest.fixture
def fs_tier(tmp_path, request):
    n_read_threads, n_write_threads, num_blocks = getattr(
        request, "param", (1, 0, _NUM_BLOCKS)
    )
    blocks = page_aligned_zero_tensor(num_blocks, _BLOCK_ELEMENTS)
    parent_ctx = ParentContext(threading.Lock(), memoryview(blocks.numpy()))
    tier = make_fs_tier(
        tmp_path,
        parent_ctx,
        offloading_spec=_MOCK_OFFLOADING_SPEC,
        n_read_threads=n_read_threads,
        n_write_threads=n_write_threads,
    )
    try:
        yield tier, blocks
    finally:
        run_in_background(tier.shutdown).result(timeout=_TIMEOUT)


@pytest.mark.parametrize("fs_tier", [(3, 3, 32)], indirect=True)
@pytest.mark.parametrize(
    "jobs",
    [
        pytest.param(
            (
                # Split a five-key load across three batches of sizes 2, 2, 1.
                _JobSpec((0, 1, 2, 3, 4), ((0, 1), (2, 3), (4,)), is_promotion=True),
                # Store two new keys in separate batches.
                _JobSpec((5, 6), ((5,), (6,))),
                # Refuse the load's CPU allocation without issuing any I/O.
                _JobSpec((7, 8, 9), None, is_promotion=True),
                # Split a four-key load across three batches of sizes 2, 1, 1.
                _JobSpec((10, 11, 12, 13), ((10, 11), (12,), (13,)), is_promotion=True),
                # Key 15 is missing. Keep the successful reads from all three batches.
                _JobSpec(
                    (14, 15, 16, 17, 18),
                    ((14, 15), (16, 17), (18,)),
                    is_promotion=True,
                    failed_key_ids=(15,),
                ),
                # Split a five-key store across three batches of sizes 2, 2, 1.
                _JobSpec((19, 20, 21, 22, 23), ((19, 20), (21, 22), (23,))),
                # Read three keys in one batch per key.
                _JobSpec((24, 25, 26), ((24,), (25,), (26,)), is_promotion=True),
                # Store a single new key in a one-block batch.
                _JobSpec((27,), ((28,),)),
            ),
            id="mixed-transfers",
        ),
    ],
)
def test_mixed_jobs_complete(fs_tier, jobs: tuple[_JobSpec, ...], monkeypatch):
    """Check I/O batches, transfer results, and data for interleaved jobs."""
    tier, blocks = fs_tier
    for chunk_id in range(len(blocks)):
        blocks[chunk_id].fill_(chunk_id)

    # Store keys to files so they can be used in promotion tests.
    seed_keys = []
    seed_chunks = []
    for j in jobs:
        if not j.is_promotion or j.expected_batches is None:
            continue
        assert j.chunk_ids is not None
        keys_chunks = zip(j.keys, j.chunk_ids)
        keys_chunks = [(k, c) for k, c in keys_chunks if k not in j.failed_key_ids]
        seed_keys.extend([key(k) for k, _ in keys_chunks])
        seed_chunks.extend([c for _, c in keys_chunks])
    tier.submit_store(make_job(0, seed_keys, seed_chunks))
    tier._pool.wait_idle()
    assert [(r.job_id, r.success) for r in tier.get_finished_jobs()] == [(0, True)]
    blocks[seed_chunks] = -1

    load_batches: list[tuple[str, ...]] = []
    store_batches: list[tuple[str, ...]] = []

    def record_batches(transfer, batches):
        def run(paths, view, offsets, block_size, use_o_direct):
            batches.append(tuple(offset // block_size for offset in offsets))
            return transfer(paths, view, offsets, block_size, use_o_direct)

        return run

    monkeypatch.setattr(
        fs_manager,
        "batch_load_block",
        record_batches(fs_manager.batch_load_block, load_batches),
    )
    monkeypatch.setattr(
        fs_manager,
        "batch_store_block",
        record_batches(fs_manager.batch_store_block, store_batches),
    )

    for job_id, spec in enumerate(jobs, start=1):
        job = make_job(
            job_id,
            [key(n) for n in spec.keys],
            spec.chunk_ids,
            is_promotion=spec.is_promotion,
        )
        submit = tier.submit_load if spec.is_promotion else tier.submit_store
        submit(job)

    tier._pool.wait_idle()

    expected_load_batches = list(
        chain.from_iterable([j.expected_batches or () for j in jobs if j.is_promotion])
    )
    assert sorted(expected_load_batches) == sorted(load_batches)
    expected_store_batches = list(
        chain.from_iterable(
            [j.expected_batches or () for j in jobs if not j.is_promotion]
        )
    )
    assert sorted(expected_store_batches) == sorted(store_batches)

    results = sorted(tier.get_finished_jobs(), key=lambda result: result.job_id)
    assert [result.job_id for result in results] == list(range(1, len(jobs) + 1))
    for spec, result in zip(jobs, results, strict=True):
        assert result.success == (not spec.failed_key_ids)
        chunk_ids = spec.chunk_ids
        if chunk_ids is None:
            assert result.transfer_bytes is None
            continue

        transferred_blocks = len(chunk_ids) - len(spec.failed_key_ids)
        assert result.transfer_bytes == transferred_blocks * tier.block_size_bytes
        if spec.failed_key_ids:
            assert set(result.successful_keys or ()) == {
                key(i) for i in spec.keys if i not in spec.failed_key_ids
            }
        if spec.is_promotion:
            for key_id, chunk_id in zip(spec.keys, chunk_ids, strict=True):
                if key_id not in spec.failed_key_ids:
                    assert torch.all(blocks[chunk_id] == key_id)


@pytest.mark.parametrize("fs_tier", [(1, 1, 32)], indirect=True)
class TestBatchingThreadPoolDeadLock:
    @staticmethod
    @contextmanager
    def _gate_transfer(
        monkeypatch: pytest.MonkeyPatch, chunk_id: int, is_load: bool
    ) -> Generator[_Gate]:
        gate = _Gate()
        real_transfer = (
            fs_manager.batch_load_block if is_load else fs_manager.batch_store_block
        )

        def gated_transfer(paths, view, offsets, block_size, use_o_direct):
            assert len(offsets) == 1
            if offsets[0] // block_size == chunk_id:
                gate.wait()
            return real_transfer(paths, view, offsets, block_size, use_o_direct)

        monkeypatch.setattr(
            fs_manager,
            "batch_load_block" if is_load else "batch_store_block",
            gated_transfer,
        )
        try:
            yield gate
        finally:
            gate.release.set()

    @contextmanager
    def _gated_populated_tier(
        self, tier: FileSystemTierManager, monkeypatch: pytest.MonkeyPatch
    ) -> Generator[tuple[_Gate, _Gate]]:
        """Submit tasks to the tier such that the tier has,
        * One load job in progress (gated)
        * One store job in progress (gated)
        * One load job in DualQueueThreadPool queue
        * One store job in DualQueueThreadPool queue
        * One load job in BatchingDualQueueThreadPool job queue
        * One store job in BatchingDualQueueThreadPool job queue
        """
        pool = tier._pool
        work_pool = pool._work_pool

        store_chunk_id = 0
        load_chunk_id = 1
        with (
            self._gate_transfer(monkeypatch, store_chunk_id, False) as store_gate,
            self._gate_transfer(monkeypatch, load_chunk_id, True) as load_gate,
        ):
            # seed promotion job data
            _seed_block(tier, key(2), 0)
            _seed_block(tier, key(4), 0)
            _seed_block(tier, key(6), 0)

            # Gated store
            tier.submit_store(make_job(1, [key(1)], [store_chunk_id]))
            assert store_gate.entered.wait(_TIMEOUT), "The first store did not start"
            # Gated load in materialization
            tier.submit_load(make_job(2, [key(2)], [load_chunk_id], is_promotion=True))
            assert load_gate.entered.wait(_TIMEOUT), "The first load did not start"
            # store to wait in work_pool _store_q
            tier.submit_store(make_job(3, [key(3)], [2]))
            # load to wait in work_pool _load_q
            tier.submit_load(make_job(4, [key(4)], [3], is_promotion=True))
            # store job to wait in pool's store_job_q
            tier.submit_store(make_job(5, [key(5)], [4]))
            # load job to wait in pool's load_job_q
            tier.submit_load(make_job(6, [key(6)], [5], is_promotion=True))

            _wait_for(
                lambda: (
                    bool(work_pool._store_q)
                    and bool(work_pool._load_q)
                    and bool(pool._load_job_q)
                    and bool(pool._store_job_q)
                ),
                "Expected work to be queued",
            )
            yield store_gate, load_gate

    def test_wait_idle_deadlock(self, monkeypatch, fs_tier):
        tier, _ = fs_tier
        pool = tier._pool

        # Test wait-idle completes all jobs
        with self._gated_populated_tier(tier, monkeypatch) as (store_gate, load_gate):
            wait = run_in_background(pool.wait_idle)
            # Verify that wait_idle doesn't early-return.
            with pytest.raises(TimeoutError):
                wait.result(timeout=0.5)
            assert not wait.done()
            store_gate.release.set()
            load_gate.release.set()
            wait.result(timeout=_TIMEOUT)

        assert not pool._load_job_q and not pool._store_job_q
        assert pool._work_pool.num_pending_work() == (0, 0)
        results = sorted(tier.get_finished_jobs(), key=lambda result: result.job_id)
        assert [r.job_id for r in results] == [1, 2, 3, 4, 5, 6]
        assert all(r.success for r in results)

    def test_shutdown(self, monkeypatch, fs_tier):
        tier, _ = fs_tier
        pool = tier._pool
        work_pool = pool._work_pool
        with self._gated_populated_tier(tier, monkeypatch) as (store_gate, load_gate):
            stopped = run_in_background(tier.shutdown)
            store_gate.release.set()
            load_gate.release.set()
            stopped.result(timeout=_TIMEOUT)

        assert not pool._load_job_q and not pool._store_job_q
        assert work_pool.num_pending_work() == (0, 0)
        assert all(
            not thread.is_alive() for thread in pool._threads + work_pool._threads
        )
        # At least 2 jobs that were already in progress must have finished successfully.
        results = sorted(tier.get_finished_jobs(), key=lambda result: result.job_id)
        assert [r.job_id for r in results][:2] == [1, 2]
        assert all([r.success for r in results][:2])
