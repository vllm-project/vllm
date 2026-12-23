# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Thread pool:
Two queues (load, store) and two sets of threads:
- Load-priority threads: drain the load queue first, then the store queue.
- Store-priority threads: drain the store queue first, then the load queue.
Load jobs are enqueued to the load queue; store jobs to the store queue.

Hung storage
------------
A task blocked on storage that stopped responding never returns, and its thread
cannot be interrupted. A pool given a HangWatchdog reports every get_finished()
to it. Once the watchdog declares the storage stalled, the pool fails every
unfinished job, and every job enqueued afterwards, without running it.
"""

import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable
from math import inf
from typing import Generic, NamedTuple, TypeVar

from vllm.logger import init_logger
from vllm.v1.kv_offload.hang_watchdog import HangWatchdog

logger = init_logger(__name__)

_JobIdT = TypeVar("_JobIdT")


class FinishedJob(NamedTuple, Generic[_JobIdT]):
    job_id: _JobIdT
    success: bool
    transfer_time: float
    # `time.monotonic()` when the job's last task finished.
    finished_at: float
    # Only for a job failed by a storage stall while one of its tasks was
    # running: set when the last such task returns. Until then the task may
    # still touch the buffers it was given.
    io_returned: threading.Event | None = None


class JobState(Generic[_JobIdT]):
    """Thread-safe completion tracker for a set of per-block I/O tasks.

    Each task calls task_done(success, start_time, finish_time) when it finishes.
    """

    __slots__ = (
        "_job_id",
        "_n_tasks",
        "_completed",
        "_success",
        "_start_time",
        "_finish_time",
        "_lock",
        "io_returned",
    )

    def __init__(self, job_id: _JobIdT, n_tasks: int) -> None:
        self._job_id: _JobIdT = job_id
        self._n_tasks = n_tasks
        self._completed = 0
        self._success = True
        self._start_time = inf
        self._finish_time = -inf
        self._lock = threading.Lock()
        # See FinishedJob.io_returned. Guarded by the pool's lock.
        self.io_returned: threading.Event | None = None

    @property
    def job_id(self) -> _JobIdT:
        return self._job_id

    def _is_job_completed(self) -> bool:
        return self._completed == self._n_tasks

    def task_done(self, success: bool, start_time: float, finish_time: float) -> bool:
        """Returns if job completed."""
        assert finish_time >= start_time
        with self._lock:
            self._completed += 1
            self._success = self._success and success
            self._start_time = min(self._start_time, start_time)
            self._finish_time = max(self._finish_time, finish_time)
            return self._is_job_completed()

    def as_finished_job(self) -> FinishedJob[_JobIdT]:
        assert self._is_job_completed()
        transfer_time = self._finish_time - self._start_time
        return FinishedJob(self.job_id, self._success, transfer_time, self._finish_time)

    def fail_unstarted(self, n_unstarted: int) -> bool:
        """Fail the job and forget `n_unstarted` tasks that will never run.

        Returns whether a task of the job is still running.
        """
        with self._lock:
            self._n_tasks -= n_unstarted
            self._success = False
            return self._completed < self._n_tasks


class DualQueueThreadPool(Generic[_JobIdT]):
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
        hang_watchdog: HangWatchdog | None = None,
    ) -> None:
        """Args:
        n_read_threads: Number of load-priority threads.
        n_write_threads: Number of store-priority threads.
        thread_name_prefix: Prefix of the worker thread names.
        hang_watchdog: Decides whether the storage the tasks run on has
            stalled. None waits for every task indefinitely.

        """
        self._hang_watchdog = hang_watchdog
        # Whether the unfinished jobs were failed because the storage stalled.
        self._failed_unfinished = False
        self._load_q: deque[tuple[Callable, JobState[_JobIdT]]] = deque()
        self._store_q: deque[tuple[Callable, JobState[_JobIdT]]] = deque()
        lock = threading.Lock()
        self._condition = threading.Condition(lock)
        self._idle = threading.Condition(lock)
        self._stop = False
        self._threads: list[threading.Thread] = []
        self._finished_q: deque[FinishedJob[_JobIdT]] = deque()
        # Jobs with a task queued or running; guarded by _condition.
        self._unfinished: set[JobState[_JobIdT]] = set()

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
        job_id: _JobIdT,
        n_tasks: int,
        tasks: Iterable[Callable],
    ) -> None:
        """Enqueue load tasks for a job (high-priority for load-priority threads)."""
        if self._fail_if_stalled(job_id):
            return
        state = JobState(job_id, n_tasks)
        with self._condition:
            self._unfinished.add(state)
            for fn in tasks:
                self._load_q.append((fn, state))
            self._condition.notify(n_tasks)

    def enqueue_store(
        self,
        job_id: _JobIdT,
        n_tasks: int,
        tasks: Iterable[Callable],
    ) -> None:
        """Enqueue store tasks for a job (high-priority for store-priority threads)."""
        if self._fail_if_stalled(job_id):
            return
        state = JobState(job_id, n_tasks)
        with self._condition:
            self._unfinished.add(state)
            for fn in tasks:
                self._store_q.append((fn, state))
            self._condition.notify(n_tasks)

    def get_finished(self) -> list[FinishedJob[_JobIdT]]:
        jobs = self._pop_finished()
        watchdog = self._hang_watchdog
        if watchdog is not None and not self._failed_unfinished:
            # Unlocked read of _unfinished: the next call sees a job that
            # finishes or is enqueued concurrently.
            watchdog.observe_drain("transfer jobs", len(jobs), len(self._unfinished))
            if watchdog.stalled:
                self._fail_unfinished()
                jobs.extend(self._pop_finished())
        return jobs

    def wait_idle(self) -> None:
        """Block until there are no in-flight jobs.

        After this returns, every submitted job has had its last task
        finish, so no worker thread is still copying data. Note:
        completed jobs may still be sitting in `_finished_q` waiting
        for `get_finished()` to drain them.

        That holds for a job failed by a storage stall too: this waits for a
        task still blocked in I/O, however long the storage takes to return.

        If shutdown has started, use shutdown(wait=True) to join workers
        instead; queued tasks may have been discarded.
        """
        with self._idle:
            self._idle.wait_for(lambda: self._stop or not self._unfinished)

    def shutdown(self, wait: bool = True) -> None:
        """Discard queued tasks and stop the workers.

        With `wait`, joins them; given a HangWatchdog, a worker blocked in a
        task is left behind once the watchdog gives up on it.
        """
        with self._condition:
            self._stop = True
            self._load_q.clear()
            self._store_q.clear()
            self._condition.notify_all()
            self._idle.notify_all()
        if not wait:
            return
        if self._hang_watchdog is None:
            for t in self._threads:
                t.join()
        else:
            self._hang_watchdog.join(self._threads)

    def _pop_finished(self) -> list[FinishedJob[_JobIdT]]:
        # No lock needed: deque is thread-safe for concurrent append/popleft,
        # and the manager is the sole popper.
        jobs = []
        while self._finished_q:
            jobs.append(self._finished_q.popleft())
        return jobs

    def _fail_if_stalled(self, job_id: _JobIdT) -> bool:
        """Fail `job_id` without running it if the storage has stalled."""
        watchdog = self._hang_watchdog
        if watchdog is None or not watchdog.stalled:
            return False
        self._finished_q.append(FinishedJob(job_id, False, 0.0, time.monotonic()))
        return True

    def _fail_unfinished(self) -> None:
        """Fail every unfinished job once the storage has stalled.

        Queued tasks are discarded. A running task cannot be interrupted: its
        job is failed now and stays in `_unfinished` until the task returns,
        which sets the job's `io_returned`.
        """
        with self._condition:
            self._failed_unfinished = True
            n_unstarted = Counter(state for _, state in (*self._load_q, *self._store_q))
            self._load_q.clear()
            self._store_q.clear()
            now = time.monotonic()
            for state in list(self._unfinished):
                if state.fail_unstarted(n_unstarted[state]):
                    state.io_returned = threading.Event()
                else:
                    self._unfinished.remove(state)
                self._finished_q.append(
                    FinishedJob(state.job_id, False, 0.0, now, state.io_returned)
                )
            if not self._unfinished:
                self._idle.notify_all()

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
                task_success = True
                finish_time = time.monotonic()
            except Exception as exc:
                task_success = False
                finish_time = time.monotonic()
                logger.error(
                    "Job %s block I/O failed: %s",
                    state.job_id,
                    exc,
                )

            if state.task_done(task_success, start_time, finish_time):
                finished_job = state.as_finished_job()
                with self._condition:
                    # Absent: failed by a storage stall with no task running,
                    # and reported then.
                    if state in self._unfinished:
                        self._unfinished.remove(state)
                        if state.io_returned is None:
                            self._finished_q.append(finished_job)
                        else:
                            state.io_returned.set()
                        if not self._unfinished:
                            self._idle.notify_all()
