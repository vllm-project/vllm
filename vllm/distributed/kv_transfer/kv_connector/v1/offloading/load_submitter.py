# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Background submitter for KV offload loads.

Ownership, with no lock on the load jobs:

* `_jobs` and `_pending_request` belong to the submit thread. Host code
  reaches them only through a request it waits on.
* `_outstanding_job_ids`, `_batches` and `_idle_lock` belong to the host
  thread; the submit thread only clears `idle` through the lock.
* `_queue` carries submit batches and wakeups, host writes and the submit
  thread reads. `_reports` carries finished loads the other way. Both are
  `queue.SimpleQueue`.

The submit thread runs one loop: submit a batch, answer a wakeup, or stop.
`_submit_loads` polls completions after each job, so a load that finishes
while the step's forward runs is reported without another round trip.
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
    rejected: bool
    transfer_size: int | None
    transfer_time: float | None


class _Request(NamedTuple):
    # None for a poll-only wakeup.
    job_ids: set[int] | None
    done: threading.Event


_WAKE = object()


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
        self._queue: queue.SimpleQueue[OffloadingConnectorMetadata | object | None] = (
            queue.SimpleQueue()
        )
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
        # Fence or poll the submit thread must answer. Host thread only.
        self._pending_request: _Request | None = None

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
        self._ready.clear()
        self._thread = threading.Thread(
            target=self._loop,
            args=(device_index,),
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
        """Make the compute work submitted next wait for these loads.

        The wakeup is queued after the batch that carries them, so the submit
        thread has already submitted every one of them when it answers.
        """
        self._request(_Request(job_ids, threading.Event()))

    def reap_if_idle(self) -> None:
        """Poll loads unless a submit is in flight."""
        thread = self._thread
        if thread is None or not thread.is_alive() or not self.idle.is_set():
            return
        self._request(_Request(None, threading.Event()))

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

    def _request(self, request: _Request) -> None:
        self._pending_request = request
        self.start()
        self._queue.put(_WAKE)
        request.done.wait()
        self.raise_error()

    def _loop(self, device_index: int | None) -> None:
        setup_failed = False
        try:
            if device_index is not None:
                torch.accelerator.set_device_index(device_index)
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
                self._answer_request()
                return
            if item is _WAKE:
                self._answer_request()
                continue
            assert isinstance(item, OffloadingConnectorMetadata)
            try:
                self._submit_loads(item)
            except BaseException as error:
                self._error = error
            finally:
                with self._idle_lock:
                    self._batches -= 1
                    if self._batches == 0:
                        self.idle.set()
                self._answer_request()

    def _answer_request(self) -> None:
        request = self._pending_request
        if request is None:
            return
        job_ids = request.job_ids
        if job_ids is not None:
            active = job_ids & self._jobs.keys()
            if not active and not self.idle.is_set():
                # Its batch is still queued or being submitted.
                return
        self._pending_request = None
        try:
            if job_ids is not None and active:
                self._worker.make_compute_wait_loads(active)
            self._poll()
        except BaseException as error:
            self._error = error
        finally:
            request.done.set()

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
            # Fence as soon as its loads are out, not after the whole batch.
            self._answer_request()
            if success:
                continue
            self._jobs.pop(job_id, None)
            if load.req_id is None:
                raise RuntimeError(f"KV offload sync load job {job_id} failed")
            self._reports.put(LoadReport(job_id, load, False, False, True, None, None))
        if sync_job_ids:
            self._worker.wait_loads(sync_job_ids)
        # One poll per batch; the step's get_finished polls again when idle.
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
                    False,
                    transfer_result.transfer_size,
                    transfer_result.transfer_time,
                )
            )
