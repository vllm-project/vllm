# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The worker end of V2 connectors.

Two threads per worker, neither of them the model thread:

- the step waiter waits, in order, for the CUDA event the model thread
  records after each step's GPU work, and publishes the last completed step;
- the connector thread receives jobs, cancels and connector messages, holds
  each job until the worker's completed step reaches its `after_step`, calls
  the connector, and sends its results.

The connector thread holds no model-runner state: its inputs are channel
messages and the completed step number.
"""

import contextlib
import os
import queue
import threading
from collections import deque
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Generic, TypeVar

import torch
import zmq

from vllm.distributed.kv_transfer.kv_connector.v2 import factory
from vllm.distributed.kv_transfer.kv_connector.v2.base import KVConnectorWorker
from vllm.distributed.kv_transfer.kv_connector.v2.channel import WorkerChannel
from vllm.distributed.kv_transfer.kv_connector.v2.messages import (
    CancelJobs,
    Command,
    ConnectorMessage,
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
    created with `blocking=True`, and calls `done(event, value)` after each."""

    def __init__(self, name: str, done: Callable[[torch.Event, T], None]):
        self._device = torch.accelerator.current_device_index()
        self._done = done
        self._queue = queue.SimpleQueue[tuple[torch.Event, T] | None]()
        self._thread = threading.Thread(target=self._run, daemon=True, name=name)
        self._thread.start()

    def put(self, event: torch.Event, value: T) -> None:
        self._queue.put((event, value))

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=5)

    def _run(self) -> None:
        torch.accelerator.set_device_index(self._device)
        while (item := self._queue.get()) is not None:
            event, value = item
            event.synchronize()
            self._done(event, value)


class KVConnectorWorkerRuntime:
    @classmethod
    def from_config(
        cls,
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
        kv_caches: "KVCacheViews",
    ) -> "KVConnectorWorkerRuntime":
        return cls(
            factory.connector_name(vllm_config),
            factory.worker_class(vllm_config),
            vllm_config,
            kv_cache_config,
            kv_caches,
        )

    def __init__(
        self,
        name: str,
        connector_cls: type[KVConnectorWorker],
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
        kv_caches: "KVCacheViews",
    ):
        self._name = name
        self._device = torch.accelerator.current_device_index()
        self._rank = vllm_config.parallel_config.rank
        self._outbox: deque[Report] = deque()
        self._wake_r, self._wake_w = os.pipe()
        os.set_blocking(self._wake_r, False)
        os.set_blocking(self._wake_w, False)
        self.connector = connector_cls(
            self._name,
            self._rank,
            vllm_config,
            kv_cache_config,
            kv_caches,
            complete=self._complete,
            send=self._send_message,
            request_poll=self._request_poll,
        )
        self._channel: WorkerChannel | None = None
        self._step_waiter: EventWaiter[int] | None = None
        self._free_events: list[torch.Event] = []
        # Guards the completed step and whether a held job waits for a step,
        # so that a step completing while the connector thread holds a job
        # always wakes it.
        self._step_lock = threading.Lock()
        self._completed_step = 0
        self._wake_on_step = False
        self._poll_lock = threading.Lock()
        self._poll_requested = False
        self._connector_thread_id: int | None = None
        self._waiting: list[TransferJob] = []
        self._stopping = False
        self._thread: threading.Thread | None = None

    def init_channel(
        self, engine_id: bytes, local_only: bool, command_address: str
    ) -> tuple[str, bytes]:
        """Open this worker's end of the channel and start its threads.
        Returns the report address and the command routing id."""
        self._channel = WorkerChannel(engine_id, local_only, command_address)
        self._step_waiter = EventWaiter("KVConnectorStepWaiter", self._on_step_done)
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
            self._completed_step = max(self._completed_step, step)
            wake, self._wake_on_step = self._wake_on_step, False
        if wake:
            self._wake()

    def _wake(self) -> None:
        with contextlib.suppress(BlockingIOError):
            os.write(self._wake_w, b"\0")

    def _request_poll(self) -> None:
        with self._poll_lock:
            if self._poll_requested:
                return
            self._poll_requested = True
        self._wake()

    def _complete(self, results: Sequence[JobResult]) -> None:
        if results:
            self._post(JobResults(list(results)))

    def _send_message(self, payload: bytes) -> None:
        self._post(ConnectorMessage(self._name, payload))

    def _post(self, report: Report) -> None:
        self._outbox.append(report)
        # The connector thread sends its outbox before it next waits.
        if threading.get_ident() != self._connector_thread_id:
            self._wake()

    def _run(self) -> None:
        channel = self._channel
        assert channel is not None
        self._connector_thread_id = threading.get_ident()
        torch.accelerator.set_device_index(self._device)
        # Copies a connector orders after the current stream need no ordering
        # here: a job starts only after the steps it depends on completed.
        torch.cuda.set_stream(torch.cuda.Stream())
        poller = zmq.Poller()
        poller.register(channel.commands, zmq.POLLIN)
        poller.register(self._wake_r, zmq.POLLIN)
        try:
            while not self._stopping:
                poller.poll()
                with contextlib.suppress(BlockingIOError):
                    while os.read(self._wake_r, 4096):
                        pass
                while (command := channel.recv()) is not None:
                    self._handle(command)
                self._submit_ready()
                with self._poll_lock:
                    poll, self._poll_requested = self._poll_requested, False
                if poll:
                    self.connector.poll()
                while self._outbox:
                    channel.send(self._outbox.popleft())
        except Exception as e:
            logger.exception("KV connector worker thread failed")
            with contextlib.suppress(Exception):
                channel.send(WorkerFailed(f"{type(e).__name__}: {e}"))
        finally:
            channel.close()

    def _handle(self, command: Command) -> None:
        if isinstance(command, SubmitJobs):
            self._waiting.extend(command.jobs)
        elif isinstance(command, CancelJobs):
            cancelled = set(command.job_ids)
            unsubmitted = [j.job_id for j in self._waiting if j.job_id in cancelled]
            self._waiting = [j for j in self._waiting if j.job_id not in cancelled]
            if unsubmitted:
                self._complete([JobResult(job_id, False) for job_id in unsubmitted])
            self.connector.cancel(cancelled.difference(unsubmitted))
        else:
            assert isinstance(command, ConnectorMessage)
            self.connector.on_message(command.payload)

    def _submit_ready(self) -> None:
        if not self._waiting:
            return
        with self._step_lock:
            completed = self._completed_step
            ready = [j for j in self._waiting if j.after_step <= completed]
            self._waiting = [j for j in self._waiting if j.after_step > completed]
            self._wake_on_step = bool(self._waiting)
        if ready:
            self.connector.submit(ready)

    def shutdown(self) -> None:
        self._stopping = True
        if self._step_waiter is not None:
            self._step_waiter.close()
        self._wake()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self.connector.shutdown()
        os.close(self._wake_r)
        os.close(self._wake_w)
