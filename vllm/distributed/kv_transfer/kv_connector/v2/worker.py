# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The worker end of V2 connectors.

Two core threads per worker, neither of them the model thread:

- the step waiter waits, in order, for the CUDA event the model thread
  records after each step's GPU work, and publishes the last completed step;
- the connector thread receives jobs, cancels and connector messages, holds
  each job until the worker's completed step reaches its `after_step`, routes
  each command to the owning connector, and sends results.

The connector thread holds no model-runner state: its inputs are channel
messages and the completed step number. Errors in helper waiter threads are
forwarded through the thread-safe outbox as `WorkerFailed` so the engine fails
fast instead of hanging.
"""

import contextlib
import os
import queue
import threading
from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import TYPE_CHECKING, Generic, TypeVar

import torch
import zmq

from vllm.distributed.kv_transfer.kv_connector.v2 import factory
from vllm.distributed.kv_transfer.kv_connector.v2.base import KVConnectorWorker
from vllm.distributed.kv_transfer.kv_connector.v2.channel import WorkerChannel
from vllm.distributed.kv_transfer.kv_connector.v2.messages import (
    CancelJobs,
    Command,
    JobResult,
    JobResults,
    Report,
    SubmitJobs,
    TransferJob,
    WorkerFailed,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheViews

logger = init_logger(__name__)

T = TypeVar("T")


class EventWaiter(Generic[T]):
    """A thread that waits, in order and without spinning, for CUDA events
    created with `blocking=True`, and calls `done(event, value)` after each.
    Any exception is forwarded to `on_error` instead of silently killing the
    daemon thread."""

    def __init__(
        self,
        name: str,
        done: Callable[[torch.Event, T], None],
        on_error: Callable[[Exception], None],
    ):
        self._device = torch.accelerator.current_device_index()
        self._done = done
        self._on_error = on_error
        self._queue = queue.SimpleQueue[tuple[torch.Event, T] | None]()
        self._thread = threading.Thread(target=self._run, daemon=True, name=name)
        self._thread.start()

    def put(self, event: torch.Event, value: T) -> None:
        self._queue.put((event, value))

    def close(self) -> bool:
        """Stop the waiter thread. Returns True if it exited before timeout."""
        self._queue.put(None)
        self._thread.join(timeout=5)
        return not self._thread.is_alive()

    def _run(self) -> None:
        try:
            torch.accelerator.set_device_index(self._device)
            while (item := self._queue.get()) is not None:
                event, value = item
                event.synchronize()
                self._done(event, value)
        except Exception as e:
            logger.exception("KV connector event waiter failed")
            self._on_error(e)


class KVConnectorWorkerRuntime:
    @classmethod
    def from_config(
        cls,
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
        kv_caches: "KVCacheViews",
    ) -> "KVConnectorWorkerRuntime":
        return cls(
            factory.worker_classes(vllm_config),
            vllm_config,
            kv_cache_config,
            kv_caches,
        )

    def __init__(
        self,
        connector_classes: Mapping[str, type[KVConnectorWorker]],
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
        kv_caches: "KVCacheViews",
    ):
        self._device = torch.accelerator.current_device_index()
        self._rank = vllm_config.parallel_config.rank
        self._outbox: deque[Report] = deque()
        self._wake_r, self._wake_w = os.pipe()
        os.set_blocking(self._wake_r, False)
        os.set_blocking(self._wake_w, False)
        self._poll_lock = threading.Lock()
        self._poll_requested: set[str] = set()
        self._error_lock = threading.Lock()
        self._fatal_error: Exception | None = None
        self._connector_thread_id: int | None = None

        self.connectors: dict[str, KVConnectorWorker] = {}
        for name, connector_cls in connector_classes.items():
            self.connectors[name] = connector_cls(
                name,
                self._rank,
                vllm_config,
                kv_cache_config,
                kv_caches,
                complete=self._complete,
                request_poll=partial(self._request_poll, name),
                on_error=self._on_helper_error,
            )

        self._channel: WorkerChannel | None = None
        self._step_waiter: EventWaiter[int] | None = None
        self._free_events: list[torch.Event] = []
        # Guards the completed step and whether a held job waits for a step,
        # so that a step completing while the connector thread holds a job
        # always wakes it.
        self._step_lock = threading.Lock()
        self._completed_step = 0
        # Minimum `after_step` among currently held jobs (0 means none waiting).
        self._min_waiting_step = 0
        self._waiting: list[TransferJob] = []
        # job_id -> connector name for submitted jobs, so cancels route cleanly.
        self._job_owner: dict[int, str] = {}
        self._stopping = False
        self._closed = False
        self._thread: threading.Thread | None = None

    def init_channel(
        self, engine_id: bytes, local_only: bool, command_address: str
    ) -> tuple[str, bytes]:
        """Open this worker's end of the channel and start its threads.
        Returns the report address and the command routing id."""
        self._channel = WorkerChannel(engine_id, local_only, command_address)
        self._step_waiter = EventWaiter(
            "KVConnectorStepWaiter",
            self._on_step_done,
            self._on_helper_error,
        )
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="KVConnectorWorker"
        )
        self._thread.start()
        return self._channel.report_address, self._channel.routing_id

    def record_step(self, step: int) -> None:
        """Called on the model thread once a step's GPU work is enqueued."""
        if self._step_waiter is None or step <= 0:
            return
        event = (
            self._free_events.pop() if self._free_events else torch.Event(blocking=True)
        )
        event.record()
        self._step_waiter.put(event, step)

    def _on_step_done(self, event: torch.Event, step: int) -> None:
        self._free_events.append(event)
        with self._step_lock:
            if step > self._completed_step:
                self._completed_step = step
            min_waiting = self._min_waiting_step
            wake = 0 < min_waiting <= self._completed_step
            if wake:
                self._min_waiting_step = 0
        if wake:
            self._wake()

    def _on_helper_error(self, error: Exception) -> None:
        """Record the first error from a helper thread and wake the connector
        thread so it reports `WorkerFailed` over its own ZMQ socket."""
        with self._error_lock:
            if self._fatal_error is not None:
                return
            self._fatal_error = error
        self._wake()

    def _wake(self) -> None:
        with contextlib.suppress(OSError):
            os.write(self._wake_w, b"\0")

    def _request_poll(self, connector: str) -> None:
        with self._poll_lock:
            if connector in self._poll_requested:
                return
            self._poll_requested.add(connector)
        self._wake()

    def _complete(self, results: Sequence[JobResult]) -> None:
        if results:
            self._post(JobResults(list(results)))

    def _post(self, report: Report) -> None:
        self._outbox.append(report)
        # The connector thread sends its outbox before it next waits.
        if threading.get_ident() != self._connector_thread_id:
            self._wake()

    def _run(self) -> None:
        channel = self._channel
        assert channel is not None
        self._connector_thread_id = threading.get_ident()
        failed = False
        try:
            torch.accelerator.set_device_index(self._device)
            # Copies a connector orders after the current stream need no ordering
            # here: a job starts only after the steps it depends on completed.
            torch.cuda.set_stream(torch.cuda.Stream())
            poller = zmq.Poller()
            poller.register(channel.commands, zmq.POLLIN)
            poller.register(self._wake_r, zmq.POLLIN)
            while not self._stopping:
                if self._fatal_error is not None:
                    raise self._fatal_error
                poller.poll()
                with contextlib.suppress(BlockingIOError):
                    while os.read(self._wake_r, 4096):
                        pass
                if self._fatal_error is not None:
                    raise self._fatal_error
                while (command := channel.recv()) is not None:
                    self._handle(command)
                self._submit_ready()
                with self._poll_lock:
                    to_poll = list(self._poll_requested)
                    self._poll_requested.clear()
                for name in to_poll:
                    self.connectors[name].poll()
                if self._outbox:
                    self._flush_outbox(channel)
        except Exception as e:
            failed = True
            logger.exception("KV connector worker thread failed")
            with contextlib.suppress(Exception):
                channel.send(
                    WorkerFailed(f"{type(e).__name__}: {e}"),
                    stop_fd=self._wake_r,
                    is_stopping=lambda: self._stopping,
                )
        finally:
            channel.close(flush_reports=failed)

    def _flush_outbox(self, channel: WorkerChannel) -> None:
        """Drain `_outbox` on the connector thread, coalescing consecutive
        `JobResults` into one frame and clearing completed `_job_owner` entries."""
        batched: list[JobResult] = []
        while self._outbox:
            report = self._outbox.popleft()
            if isinstance(report, JobResults):
                for r in report.results:
                    self._job_owner.pop(r.job_id, None)
                batched.extend(report.results)
            else:
                if batched:
                    channel.send(
                        JobResults(batched),
                        stop_fd=self._wake_r,
                        is_stopping=lambda: self._stopping,
                    )
                    batched = []
                channel.send(
                    report,
                    stop_fd=self._wake_r,
                    is_stopping=lambda: self._stopping,
                )
        if batched:
            channel.send(
                JobResults(batched),
                stop_fd=self._wake_r,
                is_stopping=lambda: self._stopping,
            )

    def _handle(self, command: Command) -> None:
        if isinstance(command, SubmitJobs):
            self._waiting.extend(command.jobs)
        elif isinstance(command, CancelJobs):
            cancelled = set(command.job_ids)
            unsubmitted = [j.job_id for j in self._waiting if j.job_id in cancelled]
            self._waiting = [j for j in self._waiting if j.job_id not in cancelled]
            if unsubmitted:
                self._complete([JobResult(job_id, False) for job_id in unsubmitted])
            by_owner: dict[str, list[int]] = defaultdict(list)
            for job_id in cancelled.difference(unsubmitted):
                if (owner := self._job_owner.get(job_id)) is not None:
                    by_owner[owner].append(job_id)
            for owner, job_ids in by_owner.items():
                self.connectors[owner].cancel(job_ids)

    def _submit_ready(self) -> None:
        if not self._waiting:
            return
        with self._step_lock:
            completed = self._completed_step
            ready: list[TransferJob] = []
            still_waiting: list[TransferJob] = []
            min_waiting = 0
            for j in self._waiting:
                if j.after_step <= completed:
                    ready.append(j)
                else:
                    still_waiting.append(j)
                    if min_waiting == 0 or j.after_step < min_waiting:
                        min_waiting = j.after_step
            self._waiting = still_waiting
            self._min_waiting_step = min_waiting
        if not ready:
            return
        by_owner: dict[str, list[TransferJob]] = defaultdict(list)
        for job in ready:
            self._job_owner[job.job_id] = job.connector
            by_owner[job.connector].append(job)
        for owner, owner_jobs in by_owner.items():
            self.connectors[owner].submit(owner_jobs)

    def shutdown(self) -> None:
        if self._closed:
            return
        self._stopping = True
        step_waiter_stopped = (
            self._step_waiter.close() if self._step_waiter is not None else True
        )
        self._wake()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if self._thread is not None and self._thread.is_alive():
            # Do not tear down connector memory or wake pipe while the connector
            # thread may still be inside submit() / poll() / _wake().
            raise RuntimeError(
                "KV connector worker thread did not stop before shutdown"
            )
        for connector in self.connectors.values():
            connector.shutdown()
        if not step_waiter_stopped:
            raise RuntimeError(
                "KV connector step waiter thread did not stop before shutdown"
            )
        self._closed = True
        os.close(self._wake_r)
        os.close(self._wake_w)
