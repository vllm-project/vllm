# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Background submitter for KV offload loads.

The host queues commands and the submit thread runs them in order:

* a metadata batch: submit its loads, then poll completions
* `_Fence`: order the next compute work after these loads, then poll
* `_Poll`: poll completions only
* `None`: stop

Ordering does the waiting. A fence is queued after the batch that carries its
loads, so it runs once they are submitted and before any later batch; a store
flush queues no fence at all, so it never waits for load submission. A poll is
only queued while no batch is outstanding, so `get_finished` never joins a
submit in flight.

Completions travel back through `_reports`. `_jobs` belongs to the submit
thread; the host only reads `_outstanding_job_ids` and the report queue.
"""

import queue
import threading
from typing import NamedTuple

import torch

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    ReqId,
)
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    GPULoadStoreSpec,
    OffloadingWorker,
)
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers


class LoadJob(NamedTuple):
    # None for a sync load, whose request runs in the same step.
    req_id: ReqId | None
    dst_spec: GPULoadStoreSpec


class LoadReport(NamedTuple):
    job_id: int
    load: LoadJob
    success: bool
    fatal: bool
    transfer_size: int | None
    transfer_time: float | None


class _Fence(NamedTuple):
    job_ids: set[int]
    done: threading.Event


class _Poll(NamedTuple):
    done: threading.Event


class LoadSubmitter:
    """Owns the load-submit thread and the load jobs it submits."""

    def __init__(
        self,
        worker: OffloadingWorker,
        kv_caches: CanonicalKVCaches,
    ):
        self._worker = worker
        self._kv_caches = kv_caches
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._ready = threading.Event()
        self._queue: queue.SimpleQueue[
            OffloadingConnectorMetadata | _Fence | _Poll | None
        ] = queue.SimpleQueue()
        # Set while no batch is queued or being submitted.
        self.idle = threading.Event()
        self.idle.set()
        self._batches = 0
        self._idle_lock = threading.Lock()
        # Load ids enqueued and not yet reported finished.
        self._outstanding_job_ids: set[int] = set()
        self._reports: queue.SimpleQueue[LoadReport] = queue.SimpleQueue()
        # job_id -> the load's request and destination spec. Submit thread only.
        self._jobs: dict[int, LoadJob] = {}

    @property
    def outstanding_job_ids(self) -> set[int]:
        return self._outstanding_job_ids

    def start(self) -> None:
        thread = self._thread
        if thread is not None and thread.is_alive():
            return
        device_index = (
            torch.accelerator.current_device_index()
            if torch.cuda.is_available()
            else None
        )
        # The submit thread's default stream is not the runner's, where KV
        # zeroing and the forward are queued.
        compute_stream = (
            torch.accelerator.current_stream()
            if torch.accelerator.is_available()
            else None
        )
        self._ready.clear()
        self._thread = threading.Thread(
            target=self._loop,
            args=(device_index, compute_stream),
            name="kv-load-submit",
            daemon=True,
        )
        self._thread.start()
        self._ready.wait()
        self.raise_error()

    def stop(self) -> None:
        thread = self._thread
        if thread is None:
            return
        self._queue.put(None)
        thread.join()
        self._thread = None
        self._jobs.clear()
        self._outstanding_job_ids.clear()

    def submit(self, metadata: OffloadingConnectorMetadata) -> None:
        """Queue loads. Sync loads wait until they are submitted."""
        self.raise_error()
        sync = any(entry.sync for entry in metadata.load_jobs.values())
        if sync:
            self.wait_idle()
        self.start()
        self._outstanding_job_ids.update(metadata.load_jobs)
        with self._idle_lock:
            self._batches += 1
            self.idle.clear()
        self._queue.put(metadata)
        if sync:
            self.wait_idle()

    def wait_idle(self) -> None:
        self.idle.wait()
        self.raise_error()

    def fence(self, job_ids: set[int]) -> None:
        """Make the compute work submitted next wait for these loads."""
        fence = _Fence(job_ids, threading.Event())
        self.start()
        self._queue.put(fence)
        fence.done.wait()
        self.raise_error()

    def reap_if_idle(self) -> None:
        """Poll loads unless nothing is outstanding or a submit is in flight."""
        thread = self._thread
        if (
            thread is None
            or not thread.is_alive()
            or not self.idle.is_set()
            or not self._outstanding_job_ids
        ):
            return
        poll = _Poll(threading.Event())
        self._queue.put(poll)
        poll.done.wait()
        self.raise_error()

    def take_reports(self) -> list[LoadReport]:
        reports: list[LoadReport] = []
        while True:
            try:
                report = self._reports.get_nowait()
            except queue.Empty:
                return reports
            self._outstanding_job_ids.discard(report.job_id)
            reports.append(report)

    def raise_error(self) -> None:
        if self._error is not None:
            error, self._error = self._error, None
            raise error

    def _loop(
        self, device_index: int | None, compute_stream: torch.Stream | None
    ) -> None:
        setup_failed = False
        try:
            if device_index is not None:
                torch.accelerator.set_device_index(device_index)
            if compute_stream is not None:
                torch.accelerator.set_stream(compute_stream)
        except BaseException as error:
            self._error = error
            setup_failed = True
        finally:
            self._ready.set()
        if setup_failed:
            return
        while True:
            item = self._queue.get()
            if item is None:
                return
            try:
                if isinstance(item, _Fence):
                    self._fence(item.job_ids)
                elif isinstance(item, _Poll):
                    self._poll()
                else:
                    self._submit_loads(item)
            except BaseException as error:
                self._error = error
            finally:
                if isinstance(item, OffloadingConnectorMetadata):
                    with self._idle_lock:
                        self._batches -= 1
                        if self._batches == 0:
                            self.idle.set()
                elif item is not None:
                    item.done.set()

    def _fence(self, job_ids: set[int]) -> None:
        active = job_ids & self._jobs.keys()
        if active:
            self._worker.make_compute_wait_loads(active)
        self._poll()

    def _submit_loads(self, metadata: OffloadingConnectorMetadata) -> None:
        sync_job_ids: set[int] = set()
        for job_id, entry in metadata.load_jobs.items():
            assert isinstance(entry.dst_spec, GPULoadStoreSpec)
            load = LoadJob(None if entry.sync else entry.req_id, entry.dst_spec)
            device_ptrs = resolve_device_pointers(entry.dst_spec, self._kv_caches)
            self._jobs[job_id] = load
            if entry.sync:
                sync_job_ids.add(job_id)
            success = self._worker.submit_load(
                job_id,
                entry.src_spec,
                device_ptrs,
                expedited=entry.sync,
            )
            if success:
                continue
            self._jobs.pop(job_id, None)
            if load.req_id is None:
                raise RuntimeError(f"KV offload sync load job {job_id} failed")
            self._reports.put(LoadReport(job_id, load, False, False, None, None))
        if sync_job_ids:
            self._worker.wait_loads(sync_job_ids)
        self._poll()

    def _poll(self) -> None:
        for transfer_result in self._worker.get_finished_loads():
            job_id = transfer_result.job_id
            load = self._jobs.get(job_id)
            if load is None:
                continue
            if transfer_result.fatal:
                # The copy may still write the load's destination blocks.
                raise RuntimeError(f"KV offload load job {job_id} failed fatally")
            self._jobs.pop(job_id)
            self._reports.put(
                LoadReport(
                    job_id,
                    load,
                    transfer_result.success,
                    transfer_result.fatal,
                    transfer_result.transfer_size,
                    transfer_result.transfer_time,
                )
            )
