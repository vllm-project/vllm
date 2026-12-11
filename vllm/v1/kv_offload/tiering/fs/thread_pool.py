# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Thread pool:
Two queues (load, store) and two sets of threads:
- Load-priority threads: drain the load queue first, then the store queue.
- Store-priority threads: drain the store queue first, then the load queue.
Load jobs are enqueued to the load queue; store jobs to the store queue.
"""

import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from math import inf
from typing import NamedTuple

from vllm.logger import init_logger
from vllm.v1.kv_offload.tiering.base import JobId, TransferJob

logger = init_logger(__name__)


class FinishedJob(NamedTuple):
    job_id: JobId
    success: bool
    transfer_time: float
    # `time.monotonic()` when the job's last task finished.
    finished_at: float


class JobState:
    """Thread-safe completion tracker for a set of per-block I/O tasks.

    Each task calls task_done(success) when it finishes.
    """

    __slots__ = (
        "_job_id",
        "_n_tasks",
        "_completed",
        "_success",
        "_start_time",
        "_finish_time",
        "_lock",
    )

    def __init__(self, job_id: JobId, n_tasks: int) -> None:
        assert n_tasks > 0
        self._job_id: JobId = job_id
        self._n_tasks = n_tasks
        self._completed = 0
        self._success = True
        self._start_time = inf
        self._finish_time = -inf
        self._lock = threading.Lock()

    @property
    def job_id(self) -> JobId:
        return self._job_id

    def _is_job_completed(self) -> bool:
        return self._completed == self._n_tasks

    def task_done(self, success: bool, start_time: float, finish_time: float) -> bool:
        """Returns if job completed and success flag."""
        assert finish_time >= start_time
        with self._lock:
            self._completed += 1
            self._success = self._success and success
            self._start_time = min(self._start_time, start_time)
            self._finish_time = max(self._finish_time, finish_time)
            return self._is_job_completed()

    def as_finished_job(self) -> FinishedJob:
        assert self._is_job_completed()
        assert self._start_time <= self._finish_time
        transfer_time = self._finish_time - self._start_time
        return FinishedJob(self.job_id, self._success, transfer_time, self._finish_time)


class DualQueueThreadPool:
    """Thread pool with two task queues (load and store) and two thread groups.

    Load-priority threads drain the load queue first, then fall back to the
    store queue.  Store-priority threads do the reverse.  Both queues share
    a condition variable. Idle waiters have a separate condition under the
    same lock so job completion does not wake workers looking for tasks.
    """

    # Registered callback that is invoked when work popped to be processed
    # by the load/store threads. The Callback is invoked with the current
    # size of the load and store queues, indicating the pending work.
    WorkPopCallback = Callable[[int, int], None]

    def __init__(
        self,
        n_read_threads: int,
        n_write_threads: int,
        thread_name_prefix: str = "fs_secondary_tier",
        work_pop_callback: WorkPopCallback | None = None,
    ) -> None:
        self._load_q: deque = deque()
        self._store_q: deque = deque()
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._idle = threading.Condition(self._lock)
        self._stop = False
        self._threads: list[threading.Thread] = []
        self._finished_q: deque[FinishedJob] = deque()
        self._inflight_jobs = 0  # guarded by _condition
        self._work_pop_callback = work_pop_callback

        for i in range(n_read_threads):
            t = threading.Thread(
                target=self._worker,
                args=(True,),
                name=f"{thread_name_prefix}_l{i}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)

        for i in range(n_write_threads):
            t = threading.Thread(
                target=self._worker,
                args=(False,),
                name=f"{thread_name_prefix}_s{i}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)

    def enqueue_load(
        self,
        job_id: JobId,
        n_tasks: int,
        tasks: Iterable[Callable],
    ) -> None:
        """Enqueue load tasks for a job (high-priority for load-priority threads)."""
        state = JobState(job_id, n_tasks)
        with self._condition:
            self._inflight_jobs += 1
            for fn in tasks:
                self._load_q.append((fn, state))
            self._condition.notify(n_tasks)

    def enqueue_store(
        self,
        job_id: JobId,
        n_tasks: int,
        tasks: Iterable[Callable],
    ) -> None:
        """Enqueue store tasks for a job (high-priority for store-priority threads)."""
        state = JobState(job_id, n_tasks)
        with self._condition:
            self._inflight_jobs += 1
            for fn in tasks:
                self._store_q.append((fn, state))
            self._condition.notify(n_tasks)

    def get_finished(self) -> list[FinishedJob]:
        # No lock needed: deque is thread-safe for concurrent append/popleft,
        # and the manager is the sole popper.
        jobs = []
        while self._finished_q:
            jobs.append(self._finished_q.popleft())
        return jobs

    def wait_idle(self) -> None:
        """Block until there are no in-flight jobs.

        After this returns, every submitted job has had its last task
        finish, so no worker thread is still copying data. Note:
        completed jobs may still be sitting in `_finished_q` waiting
        for `get_finished()` to drain them.

        If shutdown has started, use shutdown(wait=True) to join workers
        instead; queued tasks may have been discarded.
        """
        with self._idle:
            self._idle.wait_for(lambda: self._stop or self._inflight_jobs == 0)

    def shutdown(self, wait: bool = True) -> None:
        with self._condition:
            self._stop = True
            self._load_q.clear()
            self._store_q.clear()
            self._condition.notify_all()
            self._idle.notify_all()
        if wait:
            for t in self._threads:
                t.join()

    def num_pending_work(self) -> tuple[int, int]:
        return len(self._load_q), len(self._store_q)

    def _worker(self, load_priority: bool) -> None:
        # Wait for tasks, process from primary queue first, fall back to secondary.
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._stop or self._load_q or self._store_q
                )
                if self._stop:
                    return
                primary = self._load_q if load_priority else self._store_q
                secondary = self._store_q if load_priority else self._load_q
                task, state = primary.popleft() if primary else secondary.popleft()
                if self._work_pop_callback:
                    self._work_pop_callback(*self.num_pending_work())
            try:
                start_time = time.monotonic()
                task()
                finish_time = time.monotonic()
                task_success = True
            except Exception as exc:
                task_success = False
                finish_time = time.monotonic()
                logger.error(
                    "Job %s block I/O failed: %s",
                    state.job_id,
                    exc,
                )

            if state.task_done(task_success, start_time, finish_time):
                finished = state.as_finished_job()
                with self._condition:
                    self._finished_q.append(finished)
                    self._inflight_jobs -= 1
                    if self._inflight_jobs == 0:
                        self._idle.notify_all()


class BatchingDualQueueThreadPool:
    """Receives a prepare_batch_fn from the caller that inputs a TransferJob
    and returns a set of Callables that is eventually submitted to the
    DualQueueThreadPool. The submission to DualQueueThreadPool is throttled
    to achieve on demand
    """

    BatchId = int
    BatchFn = Callable[[], None]
    PrepareBatchesFn = Callable[[TransferJob, int], list[BatchFn] | None]

    def __init__(
        self,
        n_read_threads: int,
        n_write_threads: int,
        prepare_batches_fn: PrepareBatchesFn,
        thread_name_prefix: str = "fs_secondary_tier",
    ) -> None:
        self._work_pool = DualQueueThreadPool(
            n_read_threads,
            n_write_threads,
            thread_name_prefix,
            work_pop_callback=self.on_work_pop,
        )
        self._prepare_batches_fn = prepare_batches_fn

        self._stop = False
        self._load_job_q: deque[TransferJob] = deque()
        self._store_job_q: deque[TransferJob] = deque()
        self._inflight_jobs: int = 0
        self._finished_q: deque[FinishedJob] = deque()
        # Lock protects _load_job_q, _store_job_q and _inflight_jobs
        self._lock = threading.Lock()
        self._idle = threading.Condition(self._lock)
        # Work-pool shutdown lock. Protects work submission to a
        # shutdown workpool.
        self._wp_shutdown_lock = threading.Lock()

        self._n_read_threads = n_read_threads
        self._n_write_threads = n_write_threads
        self._n_read_batch_threads = n_read_threads if n_read_threads else 1
        self._n_write_batch_threads = 1

        self._load_waker: threading.Event = threading.Event()
        self._store_waker: threading.Event = threading.Event()

        # Refill whenever available cannot feed demand.
        self._load_refill_threshold = (
            self._n_read_threads if self._n_read_threads else self._n_write_threads
        )
        self._store_refill_threshold = (
            self._n_write_threads if self._n_write_threads else self._n_read_threads
        )

        self._threads: list[threading.Thread] = []
        # Spawn work population
        for is_load in [True, False]:
            name = f"{thread_name_prefix}_p{'l' if is_load else 's'}"
            t = threading.Thread(
                target=self._populate_work, args=(is_load,), name=name, daemon=True
            )
            t.start()
            self._threads.append(t)

    def on_work_pop(self, pending_load_work: int, pending_store_work: int):
        """Callback called from the I/O worker threads. This fn needs to be quick."""
        if pending_load_work < self._load_refill_threshold and bool(self._load_job_q):
            self._load_waker.set()
        if pending_store_work < self._store_refill_threshold and bool(
            self._store_job_q
        ):
            self._store_waker.set()

    def enqueue(self, job: TransferJob) -> None:
        with self._lock:
            self._inflight_jobs += 1
            if job.is_promotion:
                self._load_job_q.append(job)
                self._load_waker.set()
            else:
                self._store_job_q.append(job)
                self._store_waker.set()

    def wait_idle(self) -> None:
        with self._idle:
            self._idle.wait_for(lambda: self._stop or self._inflight_jobs == 0)
        self._work_pool.wait_idle()

    def shutdown(self, wait: bool = True) -> None:
        with self._lock:
            self._stop = True
            self._load_job_q.clear()
            self._store_job_q.clear()
            self._idle.notify_all()
            self._load_waker.set()
            self._store_waker.set()
        if wait:
            for t in self._threads:
                t.join()

        with self._wp_shutdown_lock:
            self._work_pool.shutdown(wait)

    def get_finished(self) -> list[FinishedJob]:
        # No lock needed: deque is thread-safe for concurrent append/popleft,
        # and the manager is the sole popper.
        jobs = []
        while self._finished_q:
            jobs.append(self._finished_q.popleft())
        for finished in self._work_pool.get_finished():
            jobs.append(finished)
        return jobs

    def _populate_work(self, is_load: bool) -> None:
        # Responsible for populating the work queues from the job queues.
        if is_load:
            job_q = self._load_job_q
            batch_threads = self._n_read_batch_threads
            refill_threshold = self._load_refill_threshold
            waker = self._load_waker
        else:
            job_q = self._store_job_q
            batch_threads = self._n_write_batch_threads
            refill_threshold = self._store_refill_threshold
            waker = self._store_waker

        def should_refill():
            num_load, num_store = self._work_pool.num_pending_work()
            num_work = num_load if is_load else num_store
            return num_work < refill_threshold and bool(job_q)

        while True:
            waker.wait()
            waker.clear()

            if self._stop:
                return

            while should_refill():
                with self._lock:
                    if self._stop:
                        return
                    job = job_q.popleft()

                # job setup happens outside any thread_pool lock.
                work_items = None
                try:
                    work_items = self._prepare_batches_fn(job, batch_threads)
                except Exception as exc:
                    logger.error(
                        "Job %s preparation failed: %s",
                        job.job_id,
                        exc,
                    )

                if work_items is None:
                    # prepare batches failed.
                    self._finished_q.append(
                        FinishedJob(job.job_id, False, 0, time.monotonic())
                    )
                elif len(work_items) == 0:
                    # no work to do.
                    self._finished_q.append(
                        FinishedJob(job.job_id, True, 0, time.monotonic())
                    )
                else:
                    with self._wp_shutdown_lock:
                        if self._stop:
                            return
                        if is_load:
                            self._work_pool.enqueue_load(
                                job.job_id, len(work_items), work_items
                            )
                        else:
                            self._work_pool.enqueue_store(
                                job.job_id, len(work_items), work_items
                            )

                with self._lock:
                    self._inflight_jobs -= 1
                    self._idle.notify_all()
