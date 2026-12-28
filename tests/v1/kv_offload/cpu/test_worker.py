# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import logging
import random
import time
import uuid
from collections import deque
from collections.abc import Sequence
from dataclasses import replace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm import _custom_ops as ops
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import PIN_MEMORY, set_random_seed
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    ComputeFence,
    DevicePointers,
    GPULoadStoreSpec,
    TransferResult,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.endpoints.local import LocalCPUEndpoint
from vllm.v1.kv_offload.cpu.engines.base import (
    CopyBatch,
    CopyEngine,
    CopyShutdownError,
    CopyStream,
)
from vllm.v1.kv_offload.cpu.engines.torch import TorchCopyEngine, TorchEngineConfig
from vllm.v1.kv_offload.cpu.platforms import cuda as cuda_module
from vllm.v1.kv_offload.cpu.platforms.base import DeviceRuntime, RuntimeCapabilities
from vllm.v1.kv_offload.cpu.platforms.cuda import CudaRuntime
from vllm.v1.kv_offload.cpu.platforms.factory import get_device_runtime
from vllm.v1.kv_offload.cpu.platforms.rocm import RocmRuntime
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.cpu.worker import (
    CPUOffloadingWorker,
    SingleDirectionOffloadingHandler,
)
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

NUM_GPU_BLOCKS = [64]
NUM_CPU_CHUNKS = [256]
GPU_PAGE_SIZES = [512, 1024]
BLOCKS_PER_CHUNK_VALUES = [1, 3]
NUM_TENSORS = [4]
SEEDS = [0]
DEVICE_TYPE = current_platform.device_type
DEVICES = [f"{DEVICE_TYPE}:0"]
NUM_MAPPINGS = [3]
NUM_MAPPINGS_PER_GROUP = [2]


class FakeCopyStream(CopyStream):
    def __init__(self, submit_fn=None) -> None:
        self.submit_fn = submit_fn or (lambda batch, num_ops: None)
        self.ready = False
        self.synchronized = 0
        self.elapsed_called = False
        self.compute_waited = 0
        self.waited_fences: list[ComputeFence | None] = []
        self.waited_for: list[FakeCopyStream] = []
        self.aborted = 0
        self.abort_error: Exception | None = None
        self.synchronize_error: Exception | None = None
        self.make_compute_wait_error: Exception | None = None
        self.submitted: list[tuple[CopyBatch, int]] = []

    def wait_for_compute(self, fence: ComputeFence | None = None) -> None:
        self.waited_fences.append(fence)

    def make_compute_wait(self) -> None:
        self.compute_waited += 1
        if self.make_compute_wait_error is not None:
            raise self.make_compute_wait_error

    def wait_for(self, previous: CopyStream) -> None:
        assert isinstance(previous, FakeCopyStream)
        self.waited_for.append(previous)

    def submit(self, batch: CopyBatch, num_ops: int) -> None:
        self.submitted.append((batch, num_ops))
        self.submit_fn(batch, num_ops)

    def abort(self) -> None:
        self.aborted += 1
        if self.abort_error is not None:
            raise self.abort_error

    def done(self) -> bool:
        return self.ready

    def synchronize(self) -> None:
        self.synchronized += 1
        if self.synchronize_error is not None:
            raise self.synchronize_error

    def elapsed_seconds(self) -> float:
        self.elapsed_called = True
        return 0.002


class FakeCopyEngine(CopyEngine):
    """Copy engine with fake streams, for the failure paths."""

    def __init__(self, submit_fn=None) -> None:
        self.submit_fn = submit_fn
        self.recorded_fences: list[ComputeFence] = []
        self.streams: list[FakeCopyStream] = []

    def record_compute_fence(self) -> ComputeFence:
        fence = ComputeFence()
        self.recorded_fences.append(fence)
        return fence

    def new_stream(self) -> FakeCopyStream:
        stream = FakeCopyStream(self.submit_fn)
        self.streams.append(stream)
        return stream

    def new_batch(self, num_ops: int) -> CopyBatch:
        return CopyBatch(
            src_ptrs=np.zeros(num_ops, dtype=np.uint64),
            dst_ptrs=np.zeros(num_ops, dtype=np.uint64),
            sizes=np.zeros(num_ops, dtype=np.int64),
        )


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm-specific test")
def test_rocm_cpu_to_device_uses_dma() -> None:
    engine = RocmRuntime().create_copy_engine(
        device_to_cpu=False,
        host_memory_is_pinned=True,
        page_sizes=(512,),
    )
    assert isinstance(engine, TorchCopyEngine)
    assert engine.config.copy_fn is ops.swap_blocks_batch


@pytest.mark.skipif(
    not (current_platform.is_cuda() and cuda_module.HAS_TRITON),
    reason="Requires NVIDIA CUDA with Triton",
)
def test_unpinned_cpu_to_device_uses_dma() -> None:
    """The Triton load path dereferences CPU pointers on the GPU, so pageable
    host memory takes the DMA path even for pages where Triton would win."""
    runtime = CudaRuntime()
    engine = runtime.create_copy_engine(
        device_to_cpu=False,
        host_memory_is_pinned=True,
        page_sizes=(512,),
    )
    assert isinstance(engine, TorchCopyEngine)
    assert engine.config.copy_fn is not ops.swap_blocks_batch
    engine = runtime.create_copy_engine(
        device_to_cpu=False,
        host_memory_is_pinned=False,
        page_sizes=(512,),
    )
    assert isinstance(engine, TorchCopyEngine)
    assert engine.config.copy_fn is ops.swap_blocks_batch


@pytest.mark.parametrize("confidential", [False, True])
def test_cuda_runtime_disables_transfer_timing_under_cc(
    monkeypatch: pytest.MonkeyPatch, confidential: bool
) -> None:
    """Event timing fails under NVIDIA Confidential Computing, so transfers are
    not timed there."""
    platform = MagicMock()
    platform.is_confidential_compute.return_value = confidential
    monkeypatch.setattr(cuda_module, "current_platform", platform)

    engine = CudaRuntime().create_copy_engine(
        device_to_cpu=True,
        host_memory_is_pinned=True,
        page_sizes=(512,),
    )

    assert isinstance(engine, TorchCopyEngine)
    assert engine.config.enable_timing is not confidential


@pytest.mark.parametrize("enable_timing", [False, True])
def test_torch_stream_times_transfers_only_when_enabled(
    monkeypatch: pytest.MonkeyPatch, enable_timing: bool
) -> None:
    """With timing disabled, the stream's events are created without timing and
    elapsed_seconds() returns None without touching them."""
    created: list[dict] = []

    class FakeEvent:
        def __init__(self, **kwargs) -> None:
            created.append(kwargs)

        def elapsed_time(self, other) -> float:
            if not enable_timing:
                raise AssertionError("elapsed_time called with timing disabled")
            return 4.0

    monkeypatch.setattr(torch, "Event", FakeEvent)
    config = TorchEngineConfig(
        device_module=MagicMock(),
        copy_fn=MagicMock(),
        enable_timing=enable_timing,
    )
    stream = TorchCopyEngine(config, device_to_cpu=True).new_stream()

    assert created == [{"enable_timing": enable_timing}] * 2
    expected = pytest.approx(0.004) if enable_timing else None
    assert stream.elapsed_seconds() == expected


def test_worker_shutdown_stops_setup_and_runs_both_handlers() -> None:
    """Host setup stops, both directions drain, then the endpoint is released."""
    worker = CPUOffloadingWorker.__new__(CPUOffloadingWorker)
    calls: list[str] = []

    def record_store_shutdown() -> bool:
        calls.append("store")
        return True

    def record_load_shutdown() -> bool:
        calls.append("load")
        return True

    def record_expedited_load_shutdown() -> bool:
        calls.append("expedited_load")
        return True

    store_handler = MagicMock()
    load_handler = MagicMock()
    expedited_load_handler = MagicMock()
    store_handler.shutdown.side_effect = record_store_shutdown
    load_handler.shutdown.side_effect = record_load_shutdown
    expedited_load_handler.shutdown.side_effect = record_expedited_load_shutdown

    def record_endpoint_stop() -> None:
        calls.append("stop")

    def record_endpoint_cleanup() -> None:
        calls.append("region")

    endpoint = MagicMock()
    endpoint.stop.side_effect = record_endpoint_stop
    endpoint.cleanup.side_effect = record_endpoint_cleanup
    worker._store_handler = store_handler
    worker._load_handler = load_handler
    worker._expedited_load_handler = expedited_load_handler
    worker._endpoint = endpoint

    worker.shutdown()

    assert calls == ["stop", "store", "load", "expedited_load", "region"]
    store_handler.shutdown.assert_called_once_with()
    load_handler.shutdown.assert_called_once_with()
    endpoint.cleanup.assert_called_once_with()


@pytest.mark.parametrize("failing_handler", ["store", "load"])
def test_worker_logs_handler_error_and_cleans_region(
    caplog_vllm, monkeypatch: pytest.MonkeyPatch, failing_handler
) -> None:
    worker = CPUOffloadingWorker.__new__(CPUOffloadingWorker)
    calls: list[str] = []
    store_handler = MagicMock()
    load_handler = MagicMock()
    if failing_handler == "store":

        def fail_store_shutdown() -> bool:
            calls.append("store")
            raise RuntimeError("transfer did not drain")

        store_handler.shutdown.side_effect = fail_store_shutdown
    else:

        def fail_load_shutdown() -> bool:
            calls.append("load")
            raise RuntimeError("transfer did not drain")

        load_handler.shutdown.side_effect = fail_load_shutdown

    def record_other_shutdown() -> bool:
        calls.append("load" if failing_handler == "store" else "store")
        return True

    if failing_handler == "store":
        load_handler.shutdown.side_effect = record_other_shutdown
    else:
        store_handler.shutdown.side_effect = record_other_shutdown

    def record_device_sync() -> None:
        calls.append("sync")

    monkeypatch.setattr(torch.accelerator, "synchronize", record_device_sync)

    def record_region_cleanup() -> None:
        calls.append("region")

    endpoint = MagicMock()
    endpoint.cleanup.side_effect = record_region_cleanup
    worker._store_handler = store_handler
    worker._load_handler = load_handler
    worker._expedited_load_handler = MagicMock()
    worker._endpoint = endpoint

    with caplog_vllm.at_level(logging.ERROR, logger="vllm.v1.kv_offload.cpu.worker"):
        worker.shutdown()

    other = "load" if failing_handler == "store" else "store"
    getattr(worker, f"_{other}_handler").shutdown.assert_called_once_with()
    endpoint.cleanup.assert_called_once_with()
    assert (
        f"Failed to shut down {failing_handler} offloading handler" in caplog_vllm.text
    )
    assert calls[-2:] == ["sync", "region"]


def test_handler_shutdown_keeps_transfers_when_it_cannot_quiesce() -> None:
    handler = SingleDirectionOffloadingHandler.__new__(SingleDirectionOffloadingHandler)
    failed_stream = MagicMock()
    failed_stream.synchronize.side_effect = RuntimeError("device lost")
    skipped_stream = MagicMock()
    handler._transfers = deque(
        [
            MagicMock(stream=failed_stream),
            MagicMock(stream=skipped_stream),
        ]
    )
    handler._job_transfers = {1: MagicMock(), 2: MagicMock()}
    handler._stream_pool = [MagicMock()]
    handler._buffer_pool = [MagicMock()]
    handler._fatal = None

    with pytest.raises(CopyShutdownError, match="could not be quiesced"):
        handler.shutdown()
    failed_stream.synchronize.assert_called_once_with()
    skipped_stream.synchronize.assert_not_called()
    # The second transfer may still touch the rows; keep everything alive.
    assert len(handler._transfers) == 2
    assert handler._job_transfers
    assert handler._stream_pool
    assert handler._buffer_pool


def _bare_handler(device_to_cpu: bool = True):
    """Handler with only the state the failure paths touch."""
    handler = SingleDirectionOffloadingHandler.__new__(SingleDirectionOffloadingHandler)
    handler.device_to_cpu = device_to_cpu
    handler._transfers = deque()
    handler._job_transfers = {}
    handler._stream_pool = []
    handler._buffer_pool = []
    handler._engine = FakeCopyEngine()
    handler._fatal = None
    handler._quarantined = []
    return handler


def _submittable_handler(copy_fn=None, device_to_cpu: bool = True):
    """Bare handler wired up far enough to run transfer_async off-device."""
    handler = _bare_handler(device_to_cpu)
    handler.layer_refs_per_group = [MagicMock()]
    handler.blocks_per_chunk = 1
    handler._estimate_max_copy_ops = lambda group_sizes: 4
    handler._fill_group_ops = lambda g_idx, **kwargs: (1, 128)
    handler._engine = FakeCopyEngine(copy_fn)
    return handler


def _submit(handler, job_id: int) -> bool:
    device_ptrs = DevicePointers(
        ptrs=np.zeros(1, dtype=np.uint64),
        sizes=np.zeros(1, dtype=np.uint64),
        group_block_counts=(1,),
        group_data_ref_counts=(1,),
        block_indices=(0,),
    )
    cpu_spec = CPULoadStoreSpec(block_ids=[0])
    return handler.transfer_async(job_id, device_ptrs, cpu_spec)


def test_fatal_submit_error_disables_the_direction() -> None:
    """A stalled peer is fatal, but it must not escape the worker step."""

    def fail_submit(batch, num_ops):
        raise TimeoutError("peer stalled")

    handler = _submittable_handler(fail_submit)
    stream = FakeCopyStream(fail_submit)
    handler._stream_pool = [stream]

    assert _submit(handler, 7) is True
    assert handler.get_finished() == [
        TransferResult(job_id=7, success=False, fatal=True)
    ]
    assert not handler._transfers
    assert len(handler._quarantined) == 1

    # The direction refuses new work; the memory stays alive until shutdown.
    assert _submit(handler, 8) is False
    with pytest.raises(TimeoutError, match="peer stalled"):
        handler.shutdown()
    assert len(handler._quarantined) == 1


def test_fatal_poll_error_reports_fatal_and_quarantines() -> None:
    handler = _bare_handler(device_to_cpu=False)
    failing = MagicMock()
    failing.job_id = 7
    failing.failed = False
    failing.stream.done.side_effect = TimeoutError("peer stalled")
    queued = MagicMock()
    queued.job_id = 8
    queued.failed = False
    handler._transfers = deque([failing, queued])
    handler._job_transfers = {7: failing, 8: queued}

    with pytest.raises(TimeoutError, match="peer stalled"):
        handler.get_finished()
    assert len(handler._transfers) == 2
    assert _submit(handler, 9) is False
    with pytest.raises(TimeoutError, match="peer stalled"):
        handler.shutdown()
    assert len(handler._transfers) == 2


def test_fatal_wait_error_disables_the_direction() -> None:
    handler = _bare_handler(device_to_cpu=False)
    transfer = MagicMock()
    transfer.failed = False
    transfer.num_bytes = 8
    transfer.stream.synchronize.side_effect = TimeoutError("peer stalled")
    handler._job_transfers = {7: transfer}

    with pytest.raises(TimeoutError, match="peer stalled"):
        handler.wait({7})

    assert transfer.failed
    assert transfer.num_bytes == 0
    assert _submit(handler, 8) is False
    with pytest.raises(TimeoutError, match="peer stalled"):
        handler.shutdown()
    assert handler._job_transfers == {7: transfer}


def test_fatal_store_direction_reports_its_jobs_failed() -> None:
    """A store's late bytes only reach CPU memory, so its jobs can be drained."""
    handler = _bare_handler()
    handler._fatal = TimeoutError("peer stalled")
    stuck = MagicMock()
    stuck.job_id = 7
    stuck.failed = True
    handler._transfers = deque([stuck])
    handler._job_transfers = {7: stuck}

    assert handler.get_finished() == [
        TransferResult(job_id=7, success=False, fatal=True)
    ]
    assert not handler._transfers
    assert not handler._job_transfers
    assert len(handler._quarantined) == 1


def test_wait_does_not_raise_a_fatal_store() -> None:
    handler = _bare_handler()
    handler._fatal = TimeoutError("peer stalled")
    transfer = MagicMock()
    transfer.failed = False
    transfer.num_bytes = 8
    handler._job_transfers = {7: transfer}

    handler.wait({7})

    assert transfer.failed
    assert transfer.num_bytes == 0


@pytest.mark.parametrize("device_to_cpu", [True, False])
def test_make_compute_wait_contains_a_failed_transfer(device_to_cpu: bool) -> None:
    handler = _submittable_handler(device_to_cpu=device_to_cpu)
    assert _submit(handler, 1) and _submit(handler, 2)
    older, newest = (transfer.stream for transfer in handler._transfers)
    newest.make_compute_wait_error = RuntimeError("failed")
    newest.synchronize_error = RuntimeError("failed")

    handler.make_compute_wait({1, 2})

    assert older.synchronized == newest.synchronized == 1
    assert handler.get_finished() == []
    older.ready = newest.ready = True
    results = {r.job_id: (r.success, r.fatal) for r in handler.get_finished()}
    assert results == {1: (True, False), 2: (False, False)}


def test_make_compute_wait_contains_a_fatal_store() -> None:
    handler = _submittable_handler()
    assert _submit(handler, 1) and _submit(handler, 2)
    newest = handler._transfers[-1].stream
    newest.make_compute_wait_error = TimeoutError("stalled")
    newest.synchronize_error = TimeoutError("stalled")

    handler.make_compute_wait({1, 2})

    assert newest.synchronized == 1
    results = {r.job_id: (r.success, r.fatal) for r in handler.get_finished()}
    assert results == {1: (False, True), 2: (False, True)}


def test_make_compute_wait_raises_a_fatal_load() -> None:
    handler = _submittable_handler(device_to_cpu=False)
    assert _submit(handler, 1)
    stream = handler._transfers[0].stream
    stream.make_compute_wait_error = TimeoutError("stalled")
    stream.synchronize_error = TimeoutError("stalled")

    with pytest.raises(TimeoutError, match="stalled"):
        handler.make_compute_wait({1})
    assert not _submit(handler, 2)
    with pytest.raises(TimeoutError, match="stalled"):
        handler.shutdown()


def test_wait_ignores_a_fatal_for_other_handlers_jobs() -> None:
    """The worker broadcasts wait() ids to every handler; only the one that
    owns a matching job may raise its fatal."""
    handler = _bare_handler()
    handler._fatal = TimeoutError("peer stalled")

    handler.wait({99})

    assert handler._job_transfers == {}


def test_submit_failure_is_not_reported_until_stream_drains() -> None:
    """A submit fault leaves copies in flight, so the job completes only later.

    swap_blocks_batch submits the descriptor list in chunks and the driver's
    batch memcpy stops at the first failing copy, so earlier copies of the same
    job may still be touching its blocks. Reporting the job before the stream
    drains would let the scheduler reuse blocks that are still being written.
    """

    def fail_submit(batch, num_ops):
        raise RuntimeError("failed at index 1")

    handler = _submittable_handler(fail_submit)
    stream = FakeCopyStream(fail_submit)
    handler._stream_pool = [stream]

    assert _submit(handler, 7) is True

    assert stream.aborted == 1
    (transfer,) = handler._transfers
    assert (transfer.job_id, transfer.stream, transfer.failed) == (7, stream, True)
    assert handler._job_transfers == {7: transfer}
    assert not handler._stream_pool
    assert not handler._buffer_pool

    assert handler.get_finished() == []

    stream.ready = True
    results = handler.get_finished()

    assert [(r.job_id, r.success) for r in results] == [(7, False)]
    assert not handler._transfers
    assert not handler._job_transfers
    assert not handler._stream_pool
    assert not handler._buffer_pool
    assert not stream.elapsed_called


def test_submit_failure_still_fences_wait_and_next_submission() -> None:
    """The faulted job keeps ordering the work that follows it.

    wait() is the store-flush fence and every submission chains onto the
    previous transfer; a faulted job that left neither would let both run
    ahead of its in-flight copies.
    """

    def fail_submit(batch, num_ops):
        raise RuntimeError("failed at index 1")

    handler = _submittable_handler(fail_submit)
    failed_stream = FakeCopyStream(fail_submit)
    handler._stream_pool = [failed_stream]
    _submit(handler, 7)

    handler.wait({7})
    assert failed_stream.synchronized == 1

    next_stream = FakeCopyStream()
    handler._stream_pool = [next_stream]
    _submit(handler, 8)

    assert next_stream.waited_for == [failed_stream]


def test_submit_failure_propagates_when_the_stream_cannot_be_aborted() -> None:
    """Without a usable end state the in-flight copies cannot be bounded.

    The device is unrecoverable at that point, so failing loudly beats
    reporting a completion the blocks have not actually reached.
    """

    def fail_submit(batch, num_ops):
        raise RuntimeError("failed at index 1")

    handler = _submittable_handler(fail_submit)
    stream = FakeCopyStream(fail_submit)
    stream.abort_error = RuntimeError("device lost")
    handler._stream_pool = [stream]

    with pytest.raises(RuntimeError, match="device lost"):
        _submit(handler, 7)


def test_get_finished_reports_failure_when_poll_raises() -> None:
    """A device error latched after submit surfaces at poll time, not as a raise."""
    handler = _bare_handler()
    failing = MagicMock()
    failing.stream.done.side_effect = RuntimeError("device lost")
    failing.job_id = 3
    ready = MagicMock()
    ready.job_id = 4
    ready.failed = False
    ready.stream.done.return_value = True
    ready.stream.elapsed_seconds.return_value = 0.002
    ready.num_bytes = 512
    handler._transfers.extend([failing, ready])
    handler._job_transfers = {3: failing, 4: ready}

    results = handler.get_finished()

    assert [(r.job_id, r.success) for r in results] == [(3, False), (4, True)]
    assert not handler._transfers
    assert not handler._job_transfers
    assert handler._stream_pool == [ready.stream]
    assert handler._buffer_pool == [ready.batch]


def test_get_finished_succeeds_when_transfer_timing_is_unavailable() -> None:
    """A completed transfer stays successful when only its timing fails.

    The elapsed time only feeds metrics. Under NVIDIA Confidential Computing,
    vLLM replaces torch.Event (conf_compute_utils.install) and elapsed_time
    raises, which used to mark every completed transfer as failed and drop the
    offloaded blocks.
    """
    handler = _bare_handler()
    ready = MagicMock()
    ready.job_id = 4
    ready.failed = False
    ready.stream.done.return_value = True
    ready.stream.elapsed_seconds.side_effect = RuntimeError(
        "expected other to be a torch.Event object"
    )
    ready.num_bytes = 512
    handler._transfers.append(ready)
    handler._job_transfers = {4: ready}

    results = handler.get_finished()

    assert [(r.job_id, r.success, r.transfer_time) for r in results] == [
        (4, True, None)
    ]
    assert not handler._transfers
    assert not handler._job_transfers
    assert handler._stream_pool == [ready.stream]
    assert handler._buffer_pool == [ready.batch]


def test_get_finished_contains_non_runtime_errors() -> None:
    """A fatal mechanism error disables the direction instead of escaping the step.

    It is re-raised on shutdown with the memory kept alive.
    """
    handler = _bare_handler(device_to_cpu=False)
    broken = MagicMock()
    broken.job_id = 5
    broken.failed = False
    broken.stream.done.side_effect = AttributeError("no such op")
    handler._transfers.append(broken)

    with pytest.raises(AttributeError, match="no such op"):
        handler.get_finished()
    assert handler._transfers
    assert _submit(handler, 6) is False
    with pytest.raises(AttributeError, match="no such op"):
        handler.shutdown()
    assert handler._transfers


def test_submit_contains_non_runtime_errors() -> None:
    def bad_submit(batch, num_ops):
        raise AttributeError("no such op")

    handler = _submittable_handler(bad_submit, device_to_cpu=False)
    stream = FakeCopyStream(bad_submit)
    handler._stream_pool = [stream]

    assert _submit(handler, 7) is True
    assert stream.aborted == 0
    with pytest.raises(AttributeError, match="no such op"):
        handler.get_finished()
    assert _submit(handler, 8) is False
    with pytest.raises(AttributeError, match="no such op"):
        handler.shutdown()
    assert handler._transfers


def test_wait_failure_is_reported_by_the_next_poll() -> None:
    """A transfer that fails while waited on must not poll as successful.

    wait() must not raise, and the engine need not report the failure again
    from done(), so the handler records it itself.
    """
    handler = _bare_handler()
    stream = MagicMock()
    stream.synchronize.side_effect = RuntimeError("device lost")
    stream.done.return_value = True
    stream.elapsed_seconds.return_value = 0.002
    transfer = MagicMock(job_id=9, num_bytes=512, failed=False)
    transfer.stream = stream
    handler._job_transfers[9] = transfer
    handler._transfers.append(transfer)

    handler.wait({9})

    stream.synchronize.assert_called_once_with()
    assert transfer.failed
    assert transfer.num_bytes == 0
    assert [(r.job_id, r.success) for r in handler.get_finished()] == [(9, False)]


@pytest.mark.parametrize("device_sync_fails", [False, True])
def test_worker_syncs_before_cleanup_after_handler_failure(
    caplog_vllm, monkeypatch: pytest.MonkeyPatch, device_sync_fails: bool
) -> None:
    worker = CPUOffloadingWorker.__new__(CPUOffloadingWorker)
    calls: list[str] = []
    store_handler = MagicMock()

    def fail_store_shutdown() -> None:
        raise RuntimeError("device lost")

    store_handler.shutdown.side_effect = fail_store_shutdown
    load_handler = MagicMock()

    def record_device_sync() -> None:
        calls.append("sync")
        if device_sync_fails:
            raise RuntimeError("device lost")

    def record_region_cleanup() -> None:
        calls.append("region")

    monkeypatch.setattr(torch.accelerator, "synchronize", record_device_sync)
    endpoint = MagicMock()
    endpoint.cleanup.side_effect = record_region_cleanup
    worker._store_handler = store_handler
    worker._load_handler = load_handler
    worker._expedited_load_handler = MagicMock()
    worker._endpoint = endpoint

    with caplog_vllm.at_level(logging.WARNING, logger="vllm.v1.kv_offload.cpu.worker"):
        worker.shutdown()

    assert calls == ["sync", "region"]
    endpoint.cleanup.assert_called_once_with()
    if device_sync_fails:
        assert "Device sync before CPU offload cleanup failed" in caplog_vllm.text


def test_worker_keeps_endpoint_alive_when_shutdown_is_fatal(
    caplog_vllm, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mechanism that gave up on a transfer may still touch host memory."""
    worker = CPUOffloadingWorker.__new__(CPUOffloadingWorker)
    store_handler = MagicMock()
    store_handler.shutdown.side_effect = TimeoutError("transfer never drained")
    worker._store_handler = store_handler
    worker._load_handler = MagicMock()
    worker._expedited_load_handler = MagicMock()
    endpoint = MagicMock()
    worker._endpoint = endpoint
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    with (
        caplog_vllm.at_level(logging.ERROR, logger="vllm.v1.kv_offload.cpu.worker"),
        pytest.raises(TimeoutError, match="transfer never drained"),
    ):
        worker.shutdown()

    endpoint.cleanup.assert_not_called()
    assert "could not quiesce a transfer" in caplog_vllm.text


@pytest.mark.parametrize("device_to_cpu", [True, False])
@pytest.mark.parametrize("num_mappings", NUM_MAPPINGS)
@pytest.mark.parametrize("gpu_page_size_bytes", GPU_PAGE_SIZES)
@pytest.mark.parametrize("blocks_per_chunk", BLOCKS_PER_CHUNK_VALUES)
@pytest.mark.parametrize("num_gpu_blocks", NUM_GPU_BLOCKS)
@pytest.mark.parametrize("num_cpu_chunks", NUM_CPU_CHUNKS)
@pytest.mark.parametrize("num_tensors", NUM_TENSORS)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("use_shared_memory", "replicated_layout"),
    [(False, False), (True, False), (True, True)],
)
@torch.inference_mode()
def test_transfer(
    default_vllm_config,
    device_to_cpu: bool,
    num_mappings: int,
    gpu_page_size_bytes: int,
    blocks_per_chunk: int,
    num_gpu_blocks: int,
    num_cpu_chunks: int,
    num_tensors: int,
    seed: int,
    device: str,
    use_shared_memory: bool,
    replicated_layout: bool,
) -> None:
    set_random_seed(seed)

    # build CanonicalKVCacheTensor list: one per tensor
    kv_cache_tensors: list[CanonicalKVCacheTensor] = []
    for _ in range(num_tensors):
        gpu_tensor = torch.zeros(
            (num_gpu_blocks, gpu_page_size_bytes),
            dtype=torch.int8,
            device=device,
        )
        kv_cache_tensors.append(
            CanonicalKVCacheTensor(
                tensor=gpu_tensor,
                page_size_bytes=gpu_page_size_bytes,
            )
        )

    # one group containing all tensors, one data ref per tensor
    kv_cache_groups_data_refs: list[list[CanonicalKVCacheRef]] = [
        [
            CanonicalKVCacheRef(
                tensor_idx=i,
                page_size_bytes=gpu_page_size_bytes,
            )
            for i in range(num_tensors)
        ]
    ]

    kv_caches = CanonicalKVCaches(
        tensors=kv_cache_tensors,
        group_data_refs=kv_cache_groups_data_refs,
    )

    mmap_region: SharedOffloadRegion | None = None
    if use_shared_memory:
        cpu_page_size = round_up(
            gpu_page_size_bytes * num_tensors * blocks_per_chunk,
            SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT,
        )
        simulated_world_size = 2
        kv_bytes_per_chunk = (
            cpu_page_size if replicated_layout else cpu_page_size * simulated_world_size
        )
        mmap_region = SharedOffloadRegion(
            engine_id=str(uuid.uuid4()),
            num_chunks=num_cpu_chunks,
            rank=0,
            unlink_owner=True,
            kv_bytes_per_chunk=kv_bytes_per_chunk,
            cpu_page_size=cpu_page_size,
            registrar=get_device_runtime(),
        )

    endpoint = LocalCPUEndpoint(
        kv_caches=kv_caches,
        blocks_per_chunk=blocks_per_chunk,
        num_cpu_chunks=num_cpu_chunks,
        mmap_region=mmap_region,
    )
    worker = CPUOffloadingWorker(endpoint=endpoint)
    if mmap_region is not None:
        assert mmap_region.is_pinned

    # select block mappings
    gpu_blocks = random.sample(range(num_gpu_blocks), num_mappings * blocks_per_chunk)
    cpu_chunks = random.sample(range(num_cpu_chunks), num_mappings)

    # expand cpu chunks to gpu-page granularity for uniform comparison:
    # each cpu chunk maps to blocks_per_chunk consecutive sub-blocks
    cpu_chunks_expanded = [
        cpu_chunk * blocks_per_chunk + j
        for cpu_chunk in cpu_chunks
        for j in range(blocks_per_chunk)
    ]

    # maybe skip some GPU blocks to test reading/writing from the middle of a CPU chunk
    blocks_to_skip = blocks_per_chunk - 1
    if blocks_to_skip > 0:
        gpu_blocks = gpu_blocks[blocks_to_skip:]
        cpu_chunks_expanded = cpu_chunks_expanded[blocks_to_skip:]

    # build specs and resolve device pointers
    gpu_spec = GPULoadStoreSpec(
        gpu_blocks, group_sizes=(len(gpu_blocks),), block_indices=(blocks_to_skip,)
    )
    cpu_spec = CPULoadStoreSpec(cpu_chunks)
    device_ptrs = resolve_device_pointers(gpu_spec, kv_caches)

    handler = worker._store_handler if device_to_cpu else worker._load_handler
    if device_to_cpu:
        dst_to_src = dict(zip(cpu_chunks_expanded, gpu_blocks))
    else:
        dst_to_src = dict(zip(gpu_blocks, cpu_chunks_expanded))
    num_dst_sub_blocks = num_gpu_blocks

    # collect gpu and cpu tensor lists for verification
    gpu_tensors = [t.tensor for t in kv_caches.tensors]
    cpu_tensors = endpoint._cpu_tensors

    # randomize all tensors before transfer
    for tensor in gpu_tensors:
        tensor.random_()
    for tensor in cpu_tensors:
        tensor.random_()

    # clone tensors before transfer
    orig_gpu_tensors = [x.clone() for x in gpu_tensors]
    orig_cpu_tensors = [x.clone() for x in cpu_tensors]

    # call transfer function via public API
    start_time = time.time()
    if device_to_cpu:
        assert worker.submit_store(1, device_ptrs, cpu_spec)
    else:
        assert worker.submit_load(1, cpu_spec, device_ptrs)
    assert {x.job_id for x in handler._transfers} == {1}

    # wait for transfer to complete
    end_time = time.time() + 10
    while time.time() < end_time:
        finished = worker.get_finished()
        if finished:
            assert finished[0].job_id == 1
            assert finished[0].success
            assert finished[0].transfer_size == (
                len(gpu_blocks)
                * sum([x.page_size_bytes for x in handler.layer_refs_per_group[0]])
            )
            transfer_time = finished[0].transfer_time
            if current_platform.is_confidential_compute():
                # transfers are not timed under Confidential Computing
                assert transfer_time is None
            else:
                # a successful CPU transfer always reports its duration
                assert transfer_time is not None
                assert transfer_time > 0
                assert transfer_time < (time.time() - start_time)
            break
        time.sleep(0.1)

    # determine src/dst by direction
    if device_to_cpu:
        src_tensors, dst_tensors = gpu_tensors, cpu_tensors
        orig_src_tensors, orig_dst_tensors = orig_gpu_tensors, orig_cpu_tensors
    else:
        src_tensors, dst_tensors = cpu_tensors, gpu_tensors
        orig_src_tensors, orig_dst_tensors = orig_cpu_tensors, orig_gpu_tensors

    # verify src tensors did not change
    for orig_tensor, tensor in zip(orig_src_tensors, src_tensors):
        assert torch.equal(orig_tensor, tensor)

    # verify dst tensors at gpu-page granularity.
    for src_tensor, dst_tensor, orig_dst_tensor in zip(
        src_tensors, dst_tensors, orig_dst_tensors
    ):
        # view both GPU and CPU tensors as (n, gpu_page_size_bytes) for comparison.
        src_view = src_tensor.reshape(-1, gpu_page_size_bytes)
        dst_view = dst_tensor.reshape(-1, gpu_page_size_bytes)
        orig_dst_view = orig_dst_tensor.reshape(-1, gpu_page_size_bytes)
        for dst_sub_block in range(num_dst_sub_blocks):
            src_sub_block = dst_to_src.get(dst_sub_block)
            if src_sub_block is not None:
                expected = src_view[src_sub_block]
            else:
                expected = orig_dst_view[dst_sub_block]
            torch.testing.assert_close(dst_view[dst_sub_block].cpu(), expected.cpu())

    # Drop loop-variable refs so mmap_obj has no exported buffers at cleanup.
    del orig_tensor, tensor, src_tensor, dst_tensor, orig_dst_tensor
    del src_view, dst_view, orig_dst_view, expected

    worker.shutdown()


@pytest.mark.parametrize("device_to_cpu", [True, False])
@pytest.mark.parametrize("num_mappings_per_group", NUM_MAPPINGS_PER_GROUP)
@pytest.mark.parametrize("gpu_page_size_bytes", GPU_PAGE_SIZES)
@pytest.mark.parametrize("blocks_per_chunk", BLOCKS_PER_CHUNK_VALUES)
@pytest.mark.parametrize("num_gpu_blocks", NUM_GPU_BLOCKS)
@pytest.mark.parametrize("num_cpu_chunks", NUM_CPU_CHUNKS)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_transfer_multi_group(
    default_vllm_config,
    device_to_cpu: bool,
    num_mappings_per_group: int,
    gpu_page_size_bytes: int,
    blocks_per_chunk: int,
    num_gpu_blocks: int,
    num_cpu_chunks: int,
    seed: int,
    device: str,
) -> None:
    """Test transfers with three KV cache groups:
    - Group 0: aligned transfer with num_mappings_per_group blocks
    - Group 1: zero blocks (empty group)
    - Group 2: unaligned CPU->GPU transfer (logical_offset=blocks_per_chunk-1,
      causing the implementation to skip source sub-blocks) with
      num_mappings_per_group blocks
    """
    set_random_seed(seed)

    # 3 groups, each with 2 tensors
    num_groups = 3
    tensors_per_group = 2
    num_tensors = num_groups * tensors_per_group
    kv_cache_tensors: list[CanonicalKVCacheTensor] = []
    for _ in range(num_tensors):
        gpu_tensor = torch.zeros(
            (num_gpu_blocks, gpu_page_size_bytes),
            dtype=torch.int8,
            device=device,
        )
        kv_cache_tensors.append(
            CanonicalKVCacheTensor(
                tensor=gpu_tensor,
                page_size_bytes=gpu_page_size_bytes,
            )
        )

    kv_cache_groups_data_refs: list[list[CanonicalKVCacheRef]] = [
        [
            CanonicalKVCacheRef(
                tensor_idx=g * tensors_per_group + i,
                page_size_bytes=gpu_page_size_bytes,
            )
            for i in range(tensors_per_group)
        ]
        for g in range(num_groups)
    ]

    canonical_kv_caches = CanonicalKVCaches(
        tensors=kv_cache_tensors, group_data_refs=kv_cache_groups_data_refs
    )

    endpoint = LocalCPUEndpoint(
        kv_caches=canonical_kv_caches,
        blocks_per_chunk=blocks_per_chunk,
        num_cpu_chunks=num_cpu_chunks,
    )
    worker = CPUOffloadingWorker(endpoint=endpoint)

    # group 0: aligned, group 1: empty, group 2: unaligned on CPU->GPU
    group_sizes_in_cpu_chunks = [num_mappings_per_group, 0, num_mappings_per_group]

    total_cpu_chunks = sum(group_sizes_in_cpu_chunks)
    total_gpu_blocks_needed = total_cpu_chunks * blocks_per_chunk
    gpu_blocks_all = random.sample(range(num_gpu_blocks), total_gpu_blocks_needed)
    cpu_chunks_all = random.sample(range(num_cpu_chunks), total_cpu_chunks)

    # split gpu blocks / cpu chunks per group
    gpu_blocks_per_group: list[list[int]] = []
    cpu_chunks_per_group: list[list[int]] = []
    gpu_offset = 0
    cpu_offset = 0
    for size in group_sizes_in_cpu_chunks:
        gpu_count = size * blocks_per_chunk
        gpu_blocks_per_group.append(gpu_blocks_all[gpu_offset : gpu_offset + gpu_count])
        cpu_chunks_per_group.append(cpu_chunks_all[cpu_offset : cpu_offset + size])
        gpu_offset += gpu_count
        cpu_offset += size

    # expand cpu chunks to gpu-page granularity
    cpu_chunks_expanded_per_group = [
        [
            cpu_chunk * blocks_per_chunk + j
            for cpu_chunk in cpu_chunks
            for j in range(blocks_per_chunk)
        ]
        for cpu_chunks in cpu_chunks_per_group
    ]

    # skip sub-blocks from group 2 to test unaligned transfers.
    sub_blocks_to_skip = blocks_per_chunk - 1  # e.g. 2 when blocks_per_chunk=3
    if sub_blocks_to_skip > 0:
        gpu_blocks_per_group[2] = gpu_blocks_per_group[2][
            sub_blocks_to_skip:-sub_blocks_to_skip
        ]
        cpu_chunks_expanded_per_group[2] = cpu_chunks_expanded_per_group[2][
            sub_blocks_to_skip:-sub_blocks_to_skip
        ]

    # build flat gpu_blocks list and group_sizes in GPU blocks
    gpu_blocks: list[int] = []
    group_sizes: list[int] = []
    for gpu_blks in gpu_blocks_per_group:
        gpu_blocks.extend(gpu_blks)
        group_sizes.append(len(gpu_blks))

    # build flat cpu_chunks list
    cpu_chunks = []
    for cpu_chnks in cpu_chunks_per_group:
        cpu_chunks.extend(cpu_chnks)

    # block_indices: only relevant for unaligned transfers
    block_indices: list[int] = [0, 0, sub_blocks_to_skip]

    # build specs and resolve device pointers
    gpu_spec = GPULoadStoreSpec(
        gpu_blocks, group_sizes=group_sizes, block_indices=block_indices
    )
    cpu_spec = CPULoadStoreSpec(cpu_chunks)
    device_ptrs = resolve_device_pointers(gpu_spec, canonical_kv_caches)

    handler = worker._store_handler if device_to_cpu else worker._load_handler
    if device_to_cpu:
        # per-group mapping: cpu sub-block -> gpu sub-block
        dst_to_src_per_group = [
            dict(zip(expanded, gpu_blks))
            for expanded, gpu_blks in zip(
                cpu_chunks_expanded_per_group, gpu_blocks_per_group
            )
        ]
        num_dst_sub_blocks = num_cpu_chunks * blocks_per_chunk
    else:
        # per-group mapping: gpu sub-block -> cpu sub-block
        dst_to_src_per_group = [
            dict(zip(gpu_blks, expanded))
            for gpu_blks, expanded in zip(
                gpu_blocks_per_group, cpu_chunks_expanded_per_group
            )
        ]
        num_dst_sub_blocks = num_gpu_blocks

    # collect gpu and cpu tensor lists for verification
    gpu_tensors = [t.tensor for t in canonical_kv_caches.tensors]
    cpu_tensors = endpoint._cpu_tensors

    # randomize all tensors before transfer
    for tensor in gpu_tensors:
        tensor.random_()
    for tensor in cpu_tensors:
        tensor.random_()

    orig_gpu_tensors = [x.clone() for x in gpu_tensors]
    orig_cpu_tensors = [x.clone() for x in cpu_tensors]

    if device_to_cpu:
        assert worker.submit_store(1, device_ptrs, cpu_spec)
    else:
        assert worker.submit_load(1, cpu_spec, device_ptrs)
    assert {x.job_id for x in handler._transfers} == {1}

    end_time = time.time() + 10
    while time.time() < end_time:
        finished = worker.get_finished()
        if finished:
            assert finished[0].job_id == 1
            assert finished[0].success
            expected_bytes = sum(
                group_size * sum([x.page_size_bytes for x in data_refs])
                for group_size, data_refs in zip(
                    group_sizes, handler.layer_refs_per_group
                )
            )
            assert finished[0].transfer_size == expected_bytes
            break
        time.sleep(0.1)

    # determine src/dst by direction
    if device_to_cpu:
        src_tensors, dst_tensors = gpu_tensors, cpu_tensors
        orig_src_tensors, orig_dst_tensors = orig_gpu_tensors, orig_cpu_tensors
    else:
        src_tensors, dst_tensors = cpu_tensors, gpu_tensors
        orig_src_tensors, orig_dst_tensors = orig_cpu_tensors, orig_gpu_tensors

    # verify src tensors did not change
    for orig_tensor, tensor in zip(orig_src_tensors, src_tensors):
        assert torch.equal(orig_tensor, tensor)

    # verify dst tensors at gpu-page granularity
    for group_idx, dst_to_src in enumerate(dst_to_src_per_group):
        group_tensor_offset = group_idx * tensors_per_group
        for tensor_idx in range(tensors_per_group):
            src_tensor = src_tensors[group_tensor_offset + tensor_idx]
            dst_tensor = dst_tensors[group_tensor_offset + tensor_idx]
            orig_dst_tensor = orig_dst_tensors[group_tensor_offset + tensor_idx]
            src_view = src_tensor.view(-1, gpu_page_size_bytes)
            dst_view = dst_tensor.view(-1, gpu_page_size_bytes)
            orig_dst_view = orig_dst_tensor.view(-1, gpu_page_size_bytes)
            for dst_sub_block in range(num_dst_sub_blocks):
                src_sub_block = dst_to_src.get(dst_sub_block)
                if src_sub_block is not None:
                    expected = src_view[src_sub_block]
                else:
                    expected = orig_dst_view[dst_sub_block]
                torch.testing.assert_close(
                    dst_view[dst_sub_block].cpu(), expected.cpu()
                )

    worker.shutdown()


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="stream ordering test requires a CUDA-like platform",
)
@torch.inference_mode()
def test_load_waits_for_pending_compute_stream_writes(default_vllm_config) -> None:
    """A CPU load must land after pending writes to its GPU destination."""
    device = DEVICES[0]
    page_size_bytes = 128 * 1024
    num_blocks = 64
    loaded_blocks = list(range(32))
    sentinel = 0x5A

    gpu_tensor = torch.zeros(
        (num_blocks, page_size_bytes), dtype=torch.int8, device=device
    )
    loaded_block_ids = torch.tensor(loaded_blocks, dtype=torch.long, device=device)
    kv_caches = CanonicalKVCaches(
        tensors=[
            CanonicalKVCacheTensor(tensor=gpu_tensor, page_size_bytes=page_size_bytes)
        ],
        group_data_refs=[
            [CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=page_size_bytes)]
        ],
    )
    endpoint = LocalCPUEndpoint(
        kv_caches=kv_caches,
        blocks_per_chunk=1,
        num_cpu_chunks=num_blocks,
    )
    worker = CPUOffloadingWorker(endpoint=endpoint)
    endpoint._cpu_tensors[0].fill_(sentinel)
    expected = torch.full((page_size_bytes,), sentinel, dtype=torch.int8)

    try:
        cases = (
            (False, False),  # regular unfenced (submission-time ordering)
            (True, False),  # expedited unfenced
            (False, True),  # regular fenced (prerecorded compute fence)
        )
        for trial, (expedited, use_fence) in enumerate(cases):
            gpu_tensor.fill_(0x11)
            torch.accelerator.synchronize()

            # Model a delayed zero of a freshly allocated KV block. Without a
            # compute-stream dependency, the DMA can finish during the sleep
            # and this later fill wipes out the loaded cache contents.
            torch.cuda._sleep(50_000_000)
            gpu_tensor.index_fill_(0, loaded_block_ids, 0)

            gpu_spec = GPULoadStoreSpec(
                loaded_blocks,
                group_sizes=(len(loaded_blocks),),
                block_indices=(0,),
            )
            device_ptrs = resolve_device_pointers(gpu_spec, kv_caches)
            fence = worker.record_compute_fence() if use_fence else None
            assert worker.submit_load(
                trial + 1,
                CPULoadStoreSpec(loaded_blocks),
                device_ptrs,
                expedited=expedited,
                compute_fence=fence,
            )
            deadline = time.time() + 10
            finished: list[TransferResult] = []
            while time.time() < deadline and not finished:
                finished = worker.get_finished()
                if not finished:
                    time.sleep(0.001)
            assert finished and finished[0].success, f"load {trial} did not finish"

            torch.accelerator.synchronize()
            for block_id in loaded_blocks:
                torch.testing.assert_close(gpu_tensor[block_id].cpu(), expected)
    finally:
        worker.shutdown()


@pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="faults a real hipMemcpyBatchAsync call",
)
@pytest.mark.parametrize("device_to_cpu", [True, False])
@pytest.mark.parametrize(
    "num_blocks", [16, 9000], ids=["one_batch", "fault_in_second_batch"]
)
def test_device_fault_does_not_fail_the_next_kernel_launch(
    default_vllm_config, device_to_cpu: bool, num_blocks: int
) -> None:
    """A caught copy fault must not leave its error pending on the thread.

    The runtime keeps a failed call's error until it is read, and the next
    kernel launch check would raise it, killing the model step the catch was
    meant to protect.
    """
    page_size_bytes = 4096
    gpu_tensor = torch.zeros(
        (num_blocks, page_size_bytes), dtype=torch.int8, device=DEVICES[0]
    )
    kv_caches = CanonicalKVCaches(
        tensors=[
            CanonicalKVCacheTensor(tensor=gpu_tensor, page_size_bytes=page_size_bytes)
        ],
        group_data_refs=[
            [CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=page_size_bytes)]
        ],
    )
    endpoint = LocalCPUEndpoint(
        kv_caches=kv_caches,
        blocks_per_chunk=1,
        num_cpu_chunks=num_blocks,
    )
    worker = CPUOffloadingWorker(endpoint=endpoint)
    handler = worker._store_handler if device_to_cpu else worker._load_handler
    engine = handler._engine
    assert isinstance(engine, TorchCopyEngine)
    copy = engine.config.copy_fn
    faulted = []

    def zero_one_copy(src, dst, sizes, **kwargs):
        sizes[len(sizes) - 500 if num_blocks > 8192 else len(sizes) // 2] = 0
        try:
            copy(src, dst, sizes, **kwargs)
        except RuntimeError:
            faulted.append(True)
            raise

    engine.config = replace(engine.config, copy_fn=zero_one_copy)
    gpu_spec = GPULoadStoreSpec(
        list(range(num_blocks)), group_sizes=(num_blocks,), block_indices=(0,)
    )
    device_ptrs = resolve_device_pointers(gpu_spec, kv_caches)
    cpu_spec = CPULoadStoreSpec(list(range(num_blocks)))
    try:
        if device_to_cpu:
            assert worker.submit_store(1, device_ptrs, cpu_spec)
        else:
            assert worker.submit_load(1, cpu_spec, device_ptrs)
        if not faulted:
            pytest.skip("this runtime accepts zero-size copies")

        torch.arange(4096, device=DEVICES[0]).cumsum(0)
        torch.accelerator.synchronize()

        deadline = time.time() + 10
        finished: list[TransferResult] = []
        while time.time() < deadline and not finished:
            finished = worker.get_finished()
        assert [(r.job_id, r.success) for r in finished] == [(1, False)]
    finally:
        if engine.config.clear_error is not None:
            engine.config.clear_error()
        worker.shutdown()


@pytest.mark.parametrize(
    (
        "runtime_cls",
        "device_to_cpu",
        "pinned",
        "page_size",
        "has_triton",
        "expected_compute_units",
        "expect_batch_copy",
    ),
    [
        (CudaRuntime, False, True, 32 * 1024, True, False, True),
        (CudaRuntime, False, False, 16 * 1024, True, False, True),
        (CudaRuntime, True, True, 16 * 1024, True, False, True),
        (CudaRuntime, False, True, 16 * 1024, False, False, True),
        (CudaRuntime, False, True, 16 * 1024, True, True, False),
        (RocmRuntime, False, True, 64 * 1024, True, True, True),
    ],
)
def test_runtime_may_use_compute_units_selection(
    monkeypatch,
    runtime_cls: type[CudaRuntime],
    device_to_cpu: bool,
    pinned: bool,
    page_size: int,
    has_triton: bool,
    expected_compute_units: bool,
    expect_batch_copy: bool,
) -> None:
    """CUDA small-page pinned Triton loads and ROCm batch copies (no PreferCE)
    set `may_use_compute_units=True` and record no fence; CUDA DMA copies leave
    it `False`."""
    monkeypatch.setattr(cuda_module, "HAS_TRITON", has_triton)
    monkeypatch.setattr(
        cuda_module.triton,
        "next_power_of_2",
        lambda n: 1 << (n - 1).bit_length(),
        raising=False,
    )
    engine = runtime_cls().create_copy_engine(
        device_to_cpu=device_to_cpu,
        host_memory_is_pinned=pinned,
        page_sizes=(page_size,),
    )
    assert isinstance(engine, TorchCopyEngine)
    assert engine.config.may_use_compute_units is expected_compute_units
    if expected_compute_units:
        assert engine.record_compute_fence() is None
    if expect_batch_copy:
        assert engine.config.copy_fn is ops.swap_blocks_batch
    else:
        assert engine.config.copy_fn is not ops.swap_blocks_batch


def test_cpu_worker_fences_regular_loads_with_isolated_expedited_engine() -> None:
    """Regular loads receive the fence recorded on the regular load engine;
    expedited loads use their own engine unfenced and reject a fence."""

    class _FakeRuntime(DeviceRuntime):
        capabilities = RuntimeCapabilities(cpu_offload=True)

        def __init__(self) -> None:
            self.load_engines: list[FakeCopyEngine] = []

        def create_copy_engine(
            self,
            device_to_cpu: bool,
            host_memory_is_pinned: bool,
            page_sizes: Sequence[int],
        ) -> CopyEngine:
            engine = FakeCopyEngine()
            if not device_to_cpu:
                self.load_engines.append(engine)
            return engine

    page_size = 64
    gpu_tensor = torch.zeros((4, page_size), dtype=torch.int8)
    kv_caches = CanonicalKVCaches(
        tensors=[CanonicalKVCacheTensor(tensor=gpu_tensor, page_size_bytes=page_size)],
        group_data_refs=[
            [CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=page_size)]
        ],
    )
    runtime = _FakeRuntime()
    endpoint = LocalCPUEndpoint(
        kv_caches=kv_caches,
        blocks_per_chunk=1,
        num_cpu_chunks=4,
        runtime=runtime,
    )
    worker = CPUOffloadingWorker(endpoint=endpoint)
    try:
        regular_engine, expedited_engine = runtime.load_engines
        fence = worker.record_compute_fence()
        assert regular_engine.recorded_fences == [fence]
        assert expedited_engine.recorded_fences == []

        regular_ptrs = resolve_device_pointers(
            GPULoadStoreSpec([0], group_sizes=(1,), block_indices=(0,)), kv_caches
        )
        expedited_ptrs = resolve_device_pointers(
            GPULoadStoreSpec([1], group_sizes=(1,), block_indices=(0,)), kv_caches
        )
        with pytest.raises(AssertionError):
            worker.submit_load(
                99,
                CPULoadStoreSpec([1]),
                expedited_ptrs,
                expedited=True,
                compute_fence=fence,
            )

        assert worker.submit_load(
            10, CPULoadStoreSpec([0]), regular_ptrs, compute_fence=fence
        )
        assert worker.submit_load(
            11, CPULoadStoreSpec([1]), expedited_ptrs, expedited=True
        )
        assert regular_engine.streams[-1].waited_fences == [fence]
        assert expedited_engine.streams[-1].waited_fences == [None]
    finally:
        worker.shutdown()


def _calibrate_cuda_sleep_cycles(target_s: float = 0.25) -> int:
    probe = 20_000_000
    torch.cuda._sleep(probe)
    torch.accelerator.synchronize()
    start = torch.Event(enable_timing=True)
    end = torch.Event(enable_timing=True)
    start.record()
    torch.cuda._sleep(probe)
    end.record()
    torch.accelerator.synchronize()
    dt = max(start.elapsed_time(end) * 1e-3, 1e-4)
    return max(probe, min(int(probe * target_s / dt), 2_000_000_000))


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or not PIN_MEMORY
    or current_platform.is_confidential_compute(),
    reason="requires non-CC CUDA with pinned host memory for fence ordering check",
)
@pytest.mark.parametrize(
    ("page_size_bytes", "expect_overlap"),
    [
        pytest.param(128 * 1024, True, id="dma_overlaps"),
        pytest.param(
            16 * 1024,
            False,
            marks=pytest.mark.skipif(
                not cuda_module.HAS_TRITON,
                reason="requires Triton for small-page compute-unit guard check",
            ),
            id="triton_waits",
        ),
    ],
)
@torch.inference_mode()
def test_cuda_fenced_load_ordering_against_post_fence_compute(
    page_size_bytes: int,
    expect_overlap: bool,
) -> None:
    """Dedicated DMA loads overlap compute queued after their fence, while
    compute-unit Triton loads record no fence and wait for all compute queued
    at submission."""
    device = DEVICES[0]
    num_loaded = max(16, cuda_module.MIN_N)
    sentinel = 0x5A

    engine = CudaRuntime().create_copy_engine(
        device_to_cpu=False,
        host_memory_is_pinned=True,
        page_sizes=(page_size_bytes,),
    )
    assert isinstance(engine, TorchCopyEngine)
    assert engine.config.may_use_compute_units is (not expect_overlap)
    if expect_overlap:
        assert engine.config.copy_fn is ops.swap_blocks_batch
    else:
        assert engine.config.copy_fn is not ops.swap_blocks_batch

    src = torch.full(
        (num_loaded, page_size_bytes), sentinel, dtype=torch.int8, pin_memory=True
    )
    dst = torch.zeros((num_loaded, page_size_bytes), dtype=torch.int8, device=device)
    batch = engine.new_batch(num_loaded)
    src_base = src.data_ptr()
    dst_base = dst.data_ptr()
    for i in range(num_loaded):
        batch.src_ptrs[i] = src_base + i * page_size_bytes
        batch.dst_ptrs[i] = dst_base + i * page_size_bytes
        batch.sizes[i] = page_size_bytes

    try:
        # Allocate copy stream first, then two streams from PyTorch's
        # 32-stream round-robin pool so all three streams are distinct.
        copy_stream = engine.new_stream()
        compute_stream = torch.cuda.Stream(device=device)
        probe_stream = torch.cuda.Stream(device=device)

        # Warm up copy path / Triton compilation before measuring device ordering.
        copy_stream.wait_for_compute(engine.record_compute_fence())
        copy_stream.submit(batch, num_loaded)
        copy_stream.synchronize()

        with torch.cuda.stream(compute_stream):
            sleep_cycles = _calibrate_cuda_sleep_cycles()
            dst.fill_(0x11)
            torch.accelerator.synchronize()

            compute_end = torch.Event(enable_timing=True)
            submitted = torch.Event(enable_timing=True)
            copy_done = torch.Event(enable_timing=True)

            fence = engine.record_compute_fence()
            assert (fence is None) is (not expect_overlap)
            torch.cuda._sleep(sleep_cycles)
            if not expect_overlap:
                # Overwrite destination after the sleep so an early Triton copy
                # loses to this fill instead of relying only on probe timing.
                dst.fill_(0x22)
            compute_end.record()

            # Submit on the compute stream (matching post_forward) so a
            # submission-time wait_stream serializes behind _sleep.
            copy_stream.wait_for_compute(fence)
            copy_stream.submit(batch, num_loaded)

            with torch.cuda.stream(probe_stream):
                submitted.record(probe_stream)
                copy_stream.make_compute_wait()
                copy_done.record(probe_stream)

        torch.accelerator.synchronize()
        copy_stream.synchronize()

        # An unordered copy must have had time to finish inside the window.
        copy_s = copy_stream.elapsed_seconds()
        assert copy_s is not None
        assert submitted.elapsed_time(compute_end) > copy_s * 1e3, (
            "compute window too short to observe ordering"
        )
        if expect_overlap:
            assert copy_done.elapsed_time(compute_end) > 0.0, (
                "DMA load waited for post-fence compute"
            )
        else:
            assert compute_end.elapsed_time(copy_done) >= 0.0, (
                "Compute-unit Triton load finished before post-fence compute ended"
            )
        torch.testing.assert_close(dst.cpu(), src)
    finally:
        torch.accelerator.synchronize()
        engine.close()
