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
from typing import NamedTuple

from vllm.logger import init_logger
from vllm.v1.kv_offload.tiering.base import JobId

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
        "_task_times",
        "_lock",
    )

    def __init__(self, job_id: JobId, n_tasks: int) -> None:
        self._job_id: JobId = job_id
        self._n_tasks = n_tasks
        self._completed = 0
        self._success = True
        self._task_times: list[tuple[float, float]] = []
        self._lock = threading.Lock()

    @property
    def job_id(self) -> JobId:
        return self._job_id

    def is_job_completed(self) -> bool:
        return self._completed == self._n_tasks

    def task_done(self, success: bool, start_time: float, finish_time: float) -> bool:
        """Returns if job completed and success flag."""
        with self._lock:
            self._completed += 1
            self._success = self._success and success
            self._task_times.append((start_time, finish_time))
            return self.is_job_completed()

    def _transfer_time(self) -> tuple[float, float]:
        if not self._task_times:
            return 0, time.monotonic()

        transfer_time: float = 0.0
        intervals = iter(sorted(self._task_times, key=lambda se: se[0]))
        start, end = next(intervals)
        for next_start, next_end in intervals:
            if next_start > end:
                transfer_time += end - start
                start, end = next_start, next_end
            else:
                end = max(end, next_end)
        transfer_time += end - start
        return transfer_time, end

    def as_finished_job(self) -> FinishedJob:
        assert self.is_job_completed()
        transfer_time, finished_at = self._transfer_time()
        return FinishedJob(self.job_id, self._success, transfer_time, finished_at)


class DualQueueThreadPool:
    """Thread pool with two task queues (load and store) and two thread groups.

    Load-priority threads drain the load queue first, then fall back to the
    store queue.  Store-priority threads do the reverse.  Both queues share
    a condition variable. Idle waiters have a separate condition under the
    same lock so job completion does not wake workers looking for tasks.
    """

    def __init__(
        self,
        n_read_threads: int,
        n_write_threads: int,
        thread_name_prefix: str = "fs_secondary_tier",
    ) -> None:
        self._load_q: deque = deque()
        self._store_q: deque = deque()
        lock = threading.Lock()
        self._condition = threading.Condition(lock)
        self._idle = threading.Condition(lock)
        self._stop = False
        self._threads: list[threading.Thread] = []
        self._finished_q: deque[FinishedJob] = deque()
        self._inflight_jobs = 0  # guarded by _condition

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
            try:
                start_time = time.monotonic()
                task()
                finish_time = time.monotonic()
                job_finished = state.task_done(True, start_time, finish_time)
            except Exception as exc:
                finish_time = time.monotonic()
                logger.error(
                    "Job %s block I/O failed: %s",
                    state.job_id,
                    exc,
                )
                job_finished = state.task_done(False, start_time, finish_time)

            if job_finished:
                finished_job = state.as_finished_job()
                with self._condition:
                    self._finished_q.append(finished_job)
                    self._inflight_jobs -= 1
                    if self._inflight_jobs == 0:
                        self._idle.notify_all()
