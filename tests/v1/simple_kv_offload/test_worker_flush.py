# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-runnable concurrency tests for SimpleCPUOffloadWorker preemption flush."""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable, Generator
from pathlib import Path

import pytest
import torch

from vllm.v1.simple_kv_offload import copy_backend, disk_backend
from vllm.v1.simple_kv_offload.copy_backend import DmaCopyBackend
from vllm.v1.simple_kv_offload.cuda_mem_ops import CU_MEMCPY_SRC_ACCESS_ORDER_STREAM
from vllm.v1.simple_kv_offload.disk_backend import DiskBackend
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadMetadata
from vllm.v1.simple_kv_offload.worker import SimpleCPUOffloadWorker

pytestmark = pytest.mark.skip_global_cleanup


class _FakeStream:
    def wait_event(self, event: object) -> None:
        pass


class _FakeEvent:
    def __init__(self) -> None:
        self.synchronized = False

    def record(self, stream: object = None) -> None:
        pass

    def synchronize(self) -> None:
        self.synchronized = True

    def query(self) -> bool:
        return self.synchronized


def _patch_cpu_boundary(
    monkeypatch: pytest.MonkeyPatch,
    fake_copy_blocks: Callable[[list[int], list[int], object], None],
) -> None:
    def _build_params(
        src: object, dst: object, stream: object, src_access_order: int = 0
    ) -> str:
        return (
            "store" if src_access_order == CU_MEMCPY_SRC_ACCESS_ORDER_STREAM else "load"
        )

    monkeypatch.setattr(copy_backend.current_platform, "set_device", lambda _dev: None)
    monkeypatch.setattr(copy_backend, "build_params", _build_params)
    monkeypatch.setattr(copy_backend, "copy_blocks", fake_copy_blocks)
    monkeypatch.setattr(disk_backend, "pin_tensor", lambda _t: None)
    monkeypatch.setattr(disk_backend, "build_params", _build_params)
    monkeypatch.setattr(disk_backend, "copy_blocks", fake_copy_blocks)
    monkeypatch.setattr(torch, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", _FakeStream)


def _init_dma_backend() -> DmaCopyBackend:
    buf = {"k": torch.zeros((4, 64), dtype=torch.int8)}
    backend = DmaCopyBackend()
    backend.init(buf, buf, torch.device("cpu"), _FakeStream(), _FakeStream())
    return backend


def _init_disk_backend(tmp_path: Path) -> DiskBackend:
    block_bytes = 512
    gpu = {"k": torch.zeros((4, block_bytes), dtype=torch.int8)}
    backend = DiskBackend()
    backend.init(
        gpu,
        torch.device("cpu"),
        _FakeStream(),
        _FakeStream(),
        str(tmp_path / "kv-offload.bin"),
        num_disk_slots=4,
        total_block_bytes=block_bytes,
        use_page_cache=True,
    )
    return backend


def _submit_load_and_store(worker: SimpleCPUOffloadWorker) -> None:
    worker.bind_connector_metadata(
        SimpleCPUOffloadMetadata(
            load_event=0,
            load_gpu_blocks=[0],
            load_cpu_blocks=[0],
            load_event_to_reqs={0: ["req-0"]},
            store_event=0,
            store_gpu_blocks=[1],
            store_cpu_blocks=[1],
        )
    )
    worker.start_load_kv()
    worker.wait_for_save()


@contextlib.contextmanager
def _run_preemption(
    worker: SimpleCPUOffloadWorker, *release_on_exit: threading.Event
) -> Generator[threading.Event, None, None]:
    entered, returned = threading.Event(), threading.Event()

    def _target() -> None:
        entered.set()
        worker.handle_preemptions(SimpleCPUOffloadMetadata(need_flush=True))
        returned.set()

    thread = threading.Thread(target=_target)
    thread.start()
    assert entered.wait(timeout=5.0)
    try:
        yield returned
    finally:
        for ev in release_on_exit:
            ev.set()
        thread.join(timeout=5.0)


def test_handle_preemptions_drains_queued_dma_transfers(monkeypatch):
    """handle_preemptions must block until queued DMA load/store copies finish."""
    copy_started, release_copy = threading.Event(), threading.Event()
    finished_params: list[object] = []

    def _fake_copy_blocks(src: list[int], dst: list[int], params: object) -> None:
        copy_started.set()
        assert release_copy.wait(timeout=5.0)
        finished_params.append(params)

    _patch_cpu_boundary(monkeypatch, _fake_copy_blocks)
    worker = SimpleCPUOffloadWorker(None, None, cpu_capacity_bytes=0)
    worker._backend = _init_dma_backend()
    try:
        _submit_load_and_store(worker)
        assert copy_started.wait(timeout=5.0)

        with _run_preemption(worker, release_copy) as preempt_returned:
            assert not preempt_returned.wait(timeout=0.05)
            release_copy.set()
            assert preempt_returned.wait(timeout=5.0)

        assert finished_params == ["load", "store"]
        assert worker.get_finished(set()) == (None, {"req-0"})
        meta = worker.build_connector_worker_meta()
        assert meta is not None and meta.completed_store_events == {0: 1}
    finally:
        release_copy.set()
        worker.shutdown()


def test_handle_preemptions_drains_queued_disk_store_and_load(monkeypatch, tmp_path):
    """handle_preemptions must drain both DiskBackend store and load queues."""
    store_started, release_store, store_finished = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    load_started, release_load, load_finished = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )

    def _fake_copy_blocks(src: list[int], dst: list[int], params: object) -> None:
        started, release, finished = (
            (store_started, release_store, store_finished)
            if params == "store"
            else (load_started, release_load, load_finished)
        )
        started.set()
        assert release.wait(timeout=5.0)
        finished.set()

    _patch_cpu_boundary(monkeypatch, _fake_copy_blocks)
    worker = SimpleCPUOffloadWorker(None, None, cpu_capacity_bytes=0)
    worker._backend = _init_disk_backend(tmp_path)
    try:
        _submit_load_and_store(worker)
        assert store_started.wait(timeout=5.0)
        assert load_started.wait(timeout=5.0)

        with _run_preemption(worker, release_store, release_load) as preempt_returned:
            assert not preempt_returned.wait(timeout=0.05)
            # Completing only the store must not unblock while load is still running.
            release_store.set()
            assert store_finished.wait(timeout=5.0)
            assert not preempt_returned.wait(timeout=0.05)

            release_load.set()
            assert preempt_returned.wait(timeout=5.0)

        assert store_finished.is_set() and load_finished.is_set()
        assert worker.get_finished(set()) == (None, {"req-0"})
        meta = worker.build_connector_worker_meta()
        assert meta is not None and meta.completed_store_events == {0: 1}
    finally:
        release_store.set()
        release_load.set()
        worker.shutdown()


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
@pytest.mark.parametrize("backend_kind", ["dma", "disk"])
def test_backend_flush_does_not_hang_after_shutdown_or_thread_exit(
    monkeypatch, tmp_path, backend_kind: str
):
    """flush() is a no-op before init, after shutdown, or if a worker thread dies."""
    crash_started, release_crash = threading.Event(), threading.Event()

    def _failing_copy_blocks(src: list[int], dst: list[int], params: object) -> None:
        crash_started.set()
        assert release_crash.wait(timeout=5.0)
        raise RuntimeError("simulated copy failure")

    _patch_cpu_boundary(monkeypatch, _failing_copy_blocks)
    if backend_kind == "dma":
        DmaCopyBackend().flush()
        backend: DmaCopyBackend | DiskBackend = _init_dma_backend()
        q = backend._queue
    else:
        DiskBackend().flush()
        backend = _init_disk_backend(tmp_path)
        q = backend._store_queue
    assert q is not None

    flush_thread = threading.Thread(target=backend.flush)
    try:
        events: list[tuple[int, torch.Event]] = []
        backend.launch_copy([0], [0], is_store=True, event_idx=0, events_list=events)
        assert crash_started.wait(timeout=5.0)

        # Wait until flush() has enqueued its barrier before crashing the worker
        # thread, ensuring the liveness-poll loop is exercised deterministically.
        flush_thread.start()
        deadline = time.monotonic() + 5.0
        while q.empty() and time.monotonic() < deadline:
            time.sleep(0.001)
        assert not q.empty(), "flush() did not enqueue its barrier in time"

        release_crash.set()
        flush_thread.join(timeout=5.0)
        assert not flush_thread.is_alive(), "flush() hung after worker thread died"

        backend.flush()  # subsequent flush on dead thread
    finally:
        release_crash.set()
        if flush_thread.is_alive():
            flush_thread.join(timeout=5.0)
        backend.shutdown()

    backend.flush()  # no-op after shutdown
