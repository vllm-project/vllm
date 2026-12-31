# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Background submitter for KV offload loads."""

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


class _LoadFence(NamedTuple):
    job_ids: set[int]
    done: threading.Event


class _LoadReap(NamedTuple):
    done: threading.Event


_WAKE = object()


class LoadSubmitter:
    """Owns the load-submit thread and the load jobs it submits."""

    def __init__(
        self,
        worker: OffloadingWorker,
        kv_caches: CanonicalKVCaches,
        store_worker_lock: threading.Lock,
    ):
        self._worker = worker
        self._kv_caches = kv_caches
        self._store_worker_lock = store_worker_lock
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._ready = threading.Event()
        self._queue: queue.SimpleQueue[
            OffloadingConnectorMetadata | _LoadReap | object | None
        ] = queue.SimpleQueue()
        self.idle = threading.Event()
        self.idle.set()
        # Queued load batches, used only to publish the idle flag.
        self._batches = 0
        self._idle_lock = threading.Lock()
        # Load ids queued and not yet acknowledged as submitted.
        self._pending_job_ids: set[int] = set()
        # Load ids submitted and not yet reported finished.
        self._outstanding_job_ids: set[int] = set()
        self._progress = threading.Event()
        self._submitted_job_ids: queue.SimpleQueue[int] = queue.SimpleQueue()
        self._reports: queue.SimpleQueue[LoadReport] = queue.SimpleQueue()
        # job_id -> the load's request and destination spec.
        self._jobs: dict[int, LoadJob] = {}
        # Load ids not yet submitted.
        self._unsubmitted_job_ids: set[int] = set()
        self._fence: _LoadFence | None = None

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
        self._pending_job_ids.clear()

    def submit(self, metadata: OffloadingConnectorMetadata) -> None:
        """Queue loads. Sync loads wait until submitted."""
        self.raise_error()
        sync = any(entry.sync for entry in metadata.load_jobs.values())
        if sync:
            self.wait_idle()
        self.start()
        self._pending_job_ids.update(metadata.load_jobs)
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

    def wait_until_submitted(self, job_ids: set[int]) -> None:
        while True:
            self._drain_submitted()
            if not (job_ids & self._pending_job_ids):
                break
            self._progress.wait()
            self._progress.clear()
        self.raise_error()

    def fence(self, job_ids: set[int]) -> None:
        fence = _LoadFence(job_ids, threading.Event())
        self._fence = fence
        self.start()
        self._queue.put(_WAKE)
        fence.done.wait()
        self.raise_error()

    def reap_if_idle(self) -> None:
        """Poll loads unless a submit is in flight."""
        thread = self._thread
        if thread is None or not thread.is_alive():
            return
        if not self.idle.is_set():
            return
        reap = _LoadReap(threading.Event())
        self._queue.put(reap)
        reap.done.wait()
        self.raise_error()

    def take_reports(self) -> list[LoadReport]:
        self._drain_submitted()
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
                self._run_fence()
                return
            if item is _WAKE:
                self._run_fence()
                continue
            if isinstance(item, _LoadReap):
                try:
                    self._poll()
                except BaseException as error:
                    self._error = error
                finally:
                    item.done.set()
                continue
            assert isinstance(item, OffloadingConnectorMetadata)
            try:
                self._submit_loads(item)
            except BaseException as error:
                self._error = error
            finally:
                for job_id in item.load_jobs:
                    if job_id in self._unsubmitted_job_ids:
                        self._ack(job_id)
                with self._idle_lock:
                    self._batches -= 1
                    if self._batches == 0:
                        self.idle.set()
                self._run_fence()

    def _ack(self, job_id: int) -> None:
        self._unsubmitted_job_ids.discard(job_id)
        self._submitted_job_ids.put(job_id)
        self._progress.set()

    def _drain_submitted(self) -> None:
        while True:
            try:
                job_id = self._submitted_job_ids.get_nowait()
            except queue.Empty:
                return
            self._pending_job_ids.discard(job_id)

    def _run_fence(self) -> None:
        fence = self._fence
        if fence is None or fence.job_ids & self._unsubmitted_job_ids:
            return
        active = fence.job_ids & self._jobs.keys()
        self._fence = None
        try:
            if active:
                # make_compute_wait still looks up store jobs on some backends.
                with self._store_worker_lock:
                    self._worker.make_compute_wait(active)
                self._poll()
        finally:
            fence.done.set()

    def _submit_loads(self, metadata: OffloadingConnectorMetadata) -> None:
        sync_job_ids: set[int] = set()
        self._unsubmitted_job_ids.update(metadata.load_jobs)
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
            self._poll()
            self._ack(job_id)
            self._run_fence()
            if success:
                continue
            self._jobs.pop(job_id, None)
            if load.req_id is None:
                raise RuntimeError(f"KV offload sync load job {job_id} failed")
            self._reports.put(LoadReport(job_id, load, False, False, True, None, None))
        if sync_job_ids:
            # wait() still looks up store jobs on some backends.
            with self._store_worker_lock:
                self._worker.wait(sync_job_ids)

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
