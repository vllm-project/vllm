# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import logging
import random
import time
import uuid
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm import _custom_ops as ops
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    DevicePointers,
    GPULoadStoreSpec,
    TransferResult,
)
from vllm.v1.kv_offload.cpu import gpu_worker
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.gpu_worker import CPUOffloadingWorker
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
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


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm-specific test")
def test_rocm_cpu_to_gpu_uses_dma(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_worker, "HAS_TRITON", True)
    monkeypatch.setattr(gpu_worker.current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(gpu_worker.current_platform, "is_rocm", lambda: True)

    refs = [[CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=512)]]
    assert gpu_worker._select_swap_blocks_fn(refs, gpu_to_cpu=False) is (
        ops.swap_blocks_batch
    )


@pytest.mark.skipif(not gpu_worker.HAS_TRITON, reason="Requires Triton")
def test_unpinned_cpu_to_gpu_uses_dma(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Triton load path dereferences CPU pointers on the GPU, so pageable
    host memory takes the DMA path even for pages where Triton would win."""
    monkeypatch.setattr(gpu_worker.current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(gpu_worker.current_platform, "is_rocm", lambda: False)

    refs = [[CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=512)]]
    assert gpu_worker._select_swap_blocks_fn(refs, gpu_to_cpu=False) is not (
        ops.swap_blocks_batch
    )
    assert gpu_worker._select_swap_blocks_fn(
        refs, gpu_to_cpu=False, host_memory_is_pinned=False
    ) is (ops.swap_blocks_batch)


def test_worker_shutdown_releases_region_and_runs_both_handlers() -> None:
    """Both directions drain before the worker releases its shared region."""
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

    def record_region_cleanup(**_: bool) -> bool:
        calls.append("region")
        return True

    mmap_region = MagicMock()
    mmap_region.cleanup.side_effect = record_region_cleanup
    worker._store_handler = store_handler
    worker._load_handler = load_handler
    worker._expedited_load_handler = expedited_load_handler
    worker._mmap_region = mmap_region

    worker.shutdown()

    assert calls == ["store", "load", "expedited_load", "region"]
    store_handler.shutdown.assert_called_once_with()
    load_handler.shutdown.assert_called_once_with()
    mmap_region.cleanup.assert_called_once_with()
    assert worker._mmap_region is None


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

    mmap_region = MagicMock()
    mmap_region.cleanup.side_effect = record_region_cleanup
    worker._store_handler = store_handler
    worker._load_handler = load_handler
    worker._expedited_load_handler = MagicMock()
    worker._mmap_region = mmap_region

    with caplog_vllm.at_level(
        logging.ERROR, logger="vllm.v1.kv_offload.cpu.gpu_worker"
    ):
        worker.shutdown()

    other = "load" if failing_handler == "store" else "store"
    getattr(worker, f"_{other}_handler").shutdown.assert_called_once_with()
    mmap_region.cleanup.assert_called_once_with()
    assert worker._mmap_region is None
    assert (
        f"Failed to shut down {failing_handler} offloading handler" in caplog_vllm.text
    )
    assert calls[-2:] == ["sync", "region"]


def test_handler_shutdown_skips_transfers_after_event_sync_failure() -> None:
    handler = gpu_worker.SingleDirectionOffloadingHandler.__new__(
        gpu_worker.SingleDirectionOffloadingHandler
    )
    failed_event = MagicMock()
    failed_event.synchronize.side_effect = RuntimeError("device lost")
    skipped_event = MagicMock()
    handler._transfers = gpu_worker.deque(
        [
            MagicMock(end_event=failed_event),
            MagicMock(end_event=skipped_event),
        ]
    )
    handler._transfer_events = {1: failed_event, 2: skipped_event}
    handler._pending = gpu_worker.deque()
    handler._stream_pool = [MagicMock()]
    handler._event_pool = [MagicMock()]
    handler._buffer_pool = [(MagicMock(), MagicMock(), MagicMock())]
    handler.cpu_tensors = [MagicMock()]

    with pytest.raises(RuntimeError, match="device lost"):
        handler.shutdown()
    failed_event.synchronize.assert_called_once_with()
    skipped_event.synchronize.assert_not_called()
    assert not handler._transfers
    assert not handler._transfer_events
    assert not handler._stream_pool
    assert not handler._event_pool
    assert not handler._buffer_pool
    assert not handler.cpu_tensors


def _bare_handler(gpu_to_cpu: bool = True):
    """Handler with only the state the failure paths touch."""
    handler = gpu_worker.SingleDirectionOffloadingHandler.__new__(
        gpu_worker.SingleDirectionOffloadingHandler
    )
    handler.gpu_to_cpu = gpu_to_cpu
    handler._transfers = gpu_worker.deque()
    handler._transfer_events = {}
    handler.max_descriptors_per_submit = 0
    handler._pending = gpu_worker.deque()
    handler.max_inflight_descriptors = 0
    handler._inflight = gpu_worker.deque()
    handler._stream_pool = []
    handler._event_pool = []
    handler._buffer_pool = []
    return handler


def _submittable_handler(monkeypatch: pytest.MonkeyPatch, gpu_to_cpu: bool = True):
    """Bare handler wired up far enough to run transfer_async off-device."""
    handler = _bare_handler(gpu_to_cpu)
    handler.layer_refs_per_group = [MagicMock()]
    handler.blocks_per_chunk = 1
    handler._estimate_max_copy_ops = lambda group_sizes: 4
    handler._fill_group_ops = lambda g_idx, **kwargs: (1, 128)
    handler._swap_blocks_batch = MagicMock()
    handler._buffer_pool = [tuple(torch.zeros(4, dtype=torch.int64) for _ in range(3))]

    platform = MagicMock()
    platform.stream.return_value = contextlib.nullcontext()
    platform.is_cuda_alike.return_value = False
    monkeypatch.setattr(gpu_worker, "current_platform", platform)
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


def test_submit_failure_is_not_reported_until_stream_drains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A submit fault leaves copies in flight, so the job completes only later.

    swap_blocks_batch submits the descriptor list in chunks and the driver's
    batch memcpy stops at the first failing copy, so earlier copies of the same
    job may still be touching its blocks. Reporting the job before the stream
    drains would let the scheduler reuse blocks that are still being written.
    """
    handler = _submittable_handler(monkeypatch)
    stream, start_event, end_event = MagicMock(), MagicMock(), MagicMock()
    handler._stream_pool = [stream]
    handler._event_pool = [end_event, start_event]
    handler._swap_blocks_batch.side_effect = RuntimeError("failed at index 1")
    clear = MagicMock()
    monkeypatch.setattr(gpu_worker, "_clear_pending_device_error", clear)

    assert _submit(handler, 7) is True

    clear.assert_called_once_with()
    end_event.record.assert_called_once_with(stream)
    (transfer,) = handler._transfers
    assert (transfer.job_id, transfer.failed) == (7, True)
    assert handler._transfer_events == {7: end_event}
    assert not handler._stream_pool
    assert not handler._event_pool
    assert not handler._buffer_pool

    end_event.query.return_value = False
    assert handler.get_finished() == []

    end_event.query.return_value = True
    results = handler.get_finished()

    assert [(r.job_id, r.success) for r in results] == [(7, False)]
    assert not handler._transfers
    assert not handler._transfer_events
    assert not handler._stream_pool
    assert not handler._event_pool
    assert not handler._buffer_pool
    start_event.elapsed_time.assert_not_called()


def test_submit_failure_still_fences_wait_and_next_submission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The faulted job keeps ordering the work that follows it.

    wait() is the store-flush fence and every submission chains onto the
    previous transfer's end event; a faulted job that left neither would let
    both run ahead of its in-flight copies.
    """
    handler = _submittable_handler(monkeypatch)
    failed_stream, failed_start, failed_end = MagicMock(), MagicMock(), MagicMock()
    handler._stream_pool = [failed_stream]
    handler._event_pool = [failed_end, failed_start]
    handler._swap_blocks_batch.side_effect = RuntimeError("failed at index 1")
    _submit(handler, 7)

    handler.wait({7})
    failed_end.synchronize.assert_called_once_with()

    next_stream = MagicMock()
    handler._stream_pool = [next_stream]
    handler._event_pool = [MagicMock(), MagicMock()]
    handler._buffer_pool = [tuple(torch.zeros(4, dtype=torch.int64) for _ in range(3))]
    handler._swap_blocks_batch.side_effect = None
    _submit(handler, 8)

    next_stream.wait_event.assert_called_once_with(failed_end)


def test_submit_failure_propagates_when_the_end_event_cannot_be_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without an end event the in-flight copies cannot be bounded.

    The device is unrecoverable at that point, so failing loudly beats
    reporting a completion the blocks have not actually reached.
    """
    handler = _submittable_handler(monkeypatch)
    end_event = MagicMock()
    end_event.record.side_effect = RuntimeError("device lost")
    handler._stream_pool = [MagicMock()]
    handler._event_pool = [end_event, MagicMock()]
    handler._swap_blocks_batch.side_effect = RuntimeError("failed at index 1")

    with pytest.raises(RuntimeError, match="device lost"):
        _submit(handler, 7)


def test_get_finished_reports_failure_when_event_query_raises() -> None:
    """A device error latched after submit surfaces at poll time, not as a raise."""
    handler = _bare_handler()
    failing = MagicMock()
    failing.end_event.query.side_effect = RuntimeError("device lost")
    failing.job_id = 3
    ready = MagicMock()
    ready.job_id = 4
    ready.failed = False
    ready.end_event.query.return_value = True
    ready.start_event.elapsed_time.return_value = 2.0
    ready.num_bytes = 512
    handler._transfers.extend([failing, ready])
    handler._transfer_events = {3: failing.end_event, 4: ready.end_event}

    results = handler.get_finished()

    assert [(r.job_id, r.success) for r in results] == [(3, False), (4, True)]
    assert results[1].transfer_time == 2.0 * 1e-3
    assert not handler._transfers
    assert not handler._transfer_events
    assert handler._stream_pool == [ready.stream]
    assert handler._event_pool == [ready.end_event, ready.start_event]
    assert handler._buffer_pool == [
        (ready.batch_src, ready.batch_dst, ready.batch_sizes)
    ]


def test_get_finished_propagates_non_runtime_errors() -> None:
    """Only RuntimeError, which device faults raise, becomes a failed transfer.

    Anything else, such as a missing op, must stay loud rather than silently
    degrade the cache.
    """
    handler = _bare_handler()
    broken = MagicMock()
    broken.job_id = 5
    broken.end_event.query.side_effect = AttributeError("no such op")
    handler._transfers.append(broken)

    with pytest.raises(AttributeError, match="no such op"):
        handler.get_finished()


def test_submit_propagates_non_runtime_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    handler = _submittable_handler(monkeypatch)
    handler._stream_pool = [MagicMock()]
    handler._event_pool = [MagicMock(), MagicMock()]
    handler._swap_blocks_batch.side_effect = AttributeError("no such op")
    clear = MagicMock()
    monkeypatch.setattr(gpu_worker, "_clear_pending_device_error", clear)

    with pytest.raises(AttributeError, match="no such op"):
        _submit(handler, 7)
    clear.assert_not_called()


def test_wait_swallows_synchronize_failure() -> None:
    """wait() must not raise; the failure is reported by the next poll."""
    handler = _bare_handler()
    event = MagicMock()
    event.synchronize.side_effect = RuntimeError("device lost")
    handler._transfer_events[9] = event

    handler.wait({9})

    event.synchronize.assert_called_once_with()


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
    mmap_region = MagicMock()
    mmap_region.cleanup.side_effect = record_region_cleanup
    worker._store_handler = store_handler
    worker._load_handler = load_handler
    worker._expedited_load_handler = MagicMock()
    worker._mmap_region = mmap_region

    with caplog_vllm.at_level(
        logging.WARNING, logger="vllm.v1.kv_offload.cpu.gpu_worker"
    ):
        worker.shutdown()

    assert calls == ["sync", "region"]
    mmap_region.cleanup.assert_called_once_with()
    if device_sync_fails:
        assert "Device sync before mmap cleanup failed" in caplog_vllm.text


@pytest.mark.parametrize("gpu_to_cpu", [True, False])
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
    gpu_to_cpu: bool,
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
            kv_bytes_per_chunk=kv_bytes_per_chunk,
            cpu_page_size=cpu_page_size,
        )

    worker = CPUOffloadingWorker(
        kv_caches=kv_caches,
        blocks_per_chunk=blocks_per_chunk,
        num_cpu_chunks=num_cpu_chunks,
        mmap_region=mmap_region,
    )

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

    handler = worker._store_handler if gpu_to_cpu else worker._load_handler
    if gpu_to_cpu:
        dst_to_src = dict(zip(cpu_chunks_expanded, gpu_blocks))
    else:
        dst_to_src = dict(zip(gpu_blocks, cpu_chunks_expanded))
    num_dst_sub_blocks = num_gpu_blocks

    # collect gpu and cpu tensor lists for verification
    gpu_tensors = [t.tensor for t in kv_caches.tensors]
    cpu_tensors = handler.cpu_tensors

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
    if gpu_to_cpu:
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
            # a successful CPU transfer always reports its duration
            transfer_time = finished[0].transfer_time
            assert transfer_time is not None
            assert transfer_time > 0
            assert transfer_time < (time.time() - start_time)
            break
        time.sleep(0.1)

    # determine src/dst by direction
    if gpu_to_cpu:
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


def _load_worker(
    device: str, num_tensors: int, num_blocks: int, page_size: int
) -> tuple[CPUOffloadingWorker, CanonicalKVCaches]:
    kv_caches = CanonicalKVCaches(
        tensors=[
            CanonicalKVCacheTensor(
                tensor=torch.zeros(
                    (num_blocks, page_size), dtype=torch.int8, device=device
                ),
                page_size_bytes=page_size,
            )
            for _ in range(num_tensors)
        ],
        group_data_refs=[
            [
                CanonicalKVCacheRef(tensor_idx=i, page_size_bytes=page_size)
                for i in range(num_tensors)
            ]
        ],
    )
    worker = CPUOffloadingWorker(
        kv_caches=kv_caches, blocks_per_chunk=1, num_cpu_chunks=num_blocks
    )
    return worker, kv_caches


def _submit_load(
    worker: CPUOffloadingWorker,
    kv_caches: CanonicalKVCaches,
    job_id: int,
    cpu_blocks: list[int],
    gpu_blocks: list[int],
) -> bool:
    gpu_spec = GPULoadStoreSpec(gpu_blocks, (len(gpu_blocks),), (0,))
    device_ptrs = resolve_device_pointers(gpu_spec, kv_caches)
    return worker.submit_load(job_id, CPULoadStoreSpec(cpu_blocks), device_ptrs)


def _poll_finished(worker: CPUOffloadingWorker, num_jobs: int) -> list[TransferResult]:
    results: list[TransferResult] = []
    deadline = time.time() + 10
    while len(results) < num_jobs and time.time() < deadline:
        results += worker.get_finished()
        time.sleep(0.01)
    return results


@pytest.mark.parametrize("flush_with_wait", [False, True])
@torch.inference_mode()
def test_load_submitted_over_several_steps(
    default_vllm_config, monkeypatch: pytest.MonkeyPatch, flush_with_wait: bool
) -> None:
    """A load larger than the per-step descriptor cap is submitted in slices
    over several get_finished() calls (one per engine step), and is reported
    only once its last slice has landed, with every block copied. A later load
    still completes after it, and wait() (the flush fence) submits the rest at
    once."""
    num_tensors, num_blocks, page_size = 4, 16, 512
    monkeypatch.setenv("VLLM_KV_OFFLOAD_MAX_LOAD_SUBMIT_DESCRIPTORS", "5")
    monkeypatch.setenv("VLLM_KV_OFFLOAD_MAX_LOAD_INFLIGHT_DESCRIPTORS", "0")
    worker, kv_caches = _load_worker(DEVICES[0], num_tensors, num_blocks, page_size)
    cpu_tensors = list(worker._load_handler.cpu_tensors)
    gpu_tensors = [t.tensor for t in kv_caches.tensors]
    for tensor in cpu_tensors:
        tensor.random_()

    big_cpu, big_gpu = list(range(0, 9)), list(range(4, 13))
    small_cpu, small_gpu = [12], [0]

    def landed(cpu_blocks: list[int], gpu_blocks: list[int]) -> list[bool]:
        return [
            torch.equal(gpu[gpu_block].cpu(), cpu[cpu_block])
            for cpu, gpu in zip(cpu_tensors, gpu_tensors)
            for cpu_block, gpu_block in zip(cpu_blocks, gpu_blocks)
        ]

    assert _submit_load(worker, kv_caches, 1, big_cpu, big_gpu)
    assert _submit_load(worker, kv_caches, 2, small_cpu, small_gpu)
    # 36 descriptors with a cap of 5: the two calls submit 10 of them only
    torch.accelerator.synchronize()
    assert not all(landed(big_cpu, big_gpu))

    if flush_with_wait:
        worker.wait({1})
        assert all(landed(big_cpu, big_gpu))
    results = _poll_finished(worker, num_jobs=2)

    assert [(r.job_id, r.success) for r in results] == [(1, True), (2, True)]
    assert results[0].transfer_size == 9 * num_tensors * page_size
    assert results[0].transfer_time is not None and results[0].transfer_time > 0
    assert all(landed(big_cpu + small_cpu, big_gpu + small_gpu))
    worker.shutdown()


@torch.inference_mode()
def test_shutdown_drains_partly_submitted_load(
    default_vllm_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """shutdown() returns only after every copy of a partly submitted load has
    landed, so the caller may release the memory the load reads and writes."""
    num_tensors, num_blocks, page_size = 4, 16, 512
    monkeypatch.setenv("VLLM_KV_OFFLOAD_MAX_LOAD_SUBMIT_DESCRIPTORS", "5")
    monkeypatch.setenv("VLLM_KV_OFFLOAD_MAX_LOAD_INFLIGHT_DESCRIPTORS", "0")
    worker, kv_caches = _load_worker(DEVICES[0], num_tensors, num_blocks, page_size)
    cpu_tensors = list(worker._load_handler.cpu_tensors)
    gpu_tensors = [t.tensor for t in kv_caches.tensors]
    for tensor in cpu_tensors:
        tensor.random_()
    blocks = list(range(9))

    def landed() -> list[bool]:
        return [
            torch.equal(gpu[block].cpu(), cpu[block])
            for cpu, gpu in zip(cpu_tensors, gpu_tensors)
            for block in blocks
        ]

    assert _submit_load(worker, kv_caches, 1, blocks, blocks)
    # 36 descriptors with a cap of 5: only the first slice is submitted
    torch.accelerator.synchronize()
    assert not all(landed())

    worker.shutdown()

    assert all(landed())


class _FakeEvent:
    """Event whose completion the test controls."""

    def __init__(self, *args, **kwargs) -> None:
        self.done = False

    def record(self, stream=None) -> None:
        pass

    def query(self) -> bool:
        return self.done

    def synchronize(self) -> None:
        self.done = True

    def elapsed_time(self, other) -> float:
        return 1.0


def test_inflight_cap_tops_up_as_slices_finish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With an in-flight cap, a load is submitted in per-call slices until the
    cap is reached, and each later step (get_finished) submits only as many
    descriptors as have finished, so the copy queue neither overflows nor runs
    dry."""
    handler = _submittable_handler(monkeypatch, gpu_to_cpu=False)
    handler._estimate_max_copy_ops = lambda group_sizes: 10
    handler._fill_group_ops = lambda g_idx, **kwargs: (10, 1280)
    handler._buffer_pool = [tuple(torch.zeros(10, dtype=torch.int64) for _ in range(3))]
    handler.max_descriptors_per_submit = 2
    handler.max_inflight_descriptors = 4
    monkeypatch.setattr(gpu_worker.torch, "Event", _FakeEvent)

    def submitted() -> list[int]:
        return [len(c.args[0]) for c in handler._swap_blocks_batch.call_args_list]

    def inflight() -> int:
        return sum(n for event, n in handler._inflight if not event.done)

    assert _submit(handler, 1) is True
    assert submitted() == [2, 2]
    assert inflight() == 4

    handler.get_finished()  # nothing finished yet: no room
    assert submitted() == [2, 2]

    handler._inflight[0][0].done = True
    handler.get_finished()  # one slice finished: one more slice
    assert submitted() == [2, 2, 2]
    assert inflight() == 4

    for event, _ in handler._inflight:
        event.done = True
    handler.get_finished()  # the rest fits under the cap
    assert submitted() == [2, 2, 2, 2, 2]
    assert not handler._pending
    assert [t.job_id for t in handler._transfers] == [1]


@pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA")
@pytest.mark.parametrize("page_size,cap", [(32768, 10), (512, 0)])
@torch.inference_mode()
def test_load_with_inflight_cap(
    default_vllm_config, monkeypatch: pytest.MonkeyPatch, page_size: int, cap: int
) -> None:
    """A load larger than the in-flight cap lands completely once later steps
    top it up, and is reported once. Small pages take the Triton path, which
    keeps the per-step cap only."""
    num_tensors, num_blocks = 4, 16
    monkeypatch.setenv("VLLM_KV_OFFLOAD_MAX_LOAD_SUBMIT_DESCRIPTORS", "4")
    monkeypatch.setenv("VLLM_KV_OFFLOAD_MAX_LOAD_INFLIGHT_DESCRIPTORS", "10")
    worker, kv_caches = _load_worker(DEVICES[0], num_tensors, num_blocks, page_size)
    handler = worker._load_handler
    assert handler.max_inflight_descriptors == cap
    for tensor in handler.cpu_tensors:
        tensor.random_()
    cpu_blocks, gpu_blocks = list(range(0, 9)), list(range(4, 13))

    assert _submit_load(worker, kv_caches, 1, cpu_blocks, gpu_blocks)
    # 36 descriptors, at most 10 in flight
    assert sum(n for _, n in handler._inflight) <= 10
    assert handler._pending

    results = _poll_finished(worker, num_jobs=1)
    assert [(r.job_id, r.success) for r in results] == [(1, True)]
    gpu_tensors = [t.tensor for t in kv_caches.tensors]
    for cpu, gpu in zip(handler.cpu_tensors, gpu_tensors):
        for cpu_block, gpu_block in zip(cpu_blocks, gpu_blocks):
            assert torch.equal(gpu[gpu_block].cpu(), cpu[cpu_block])
    worker.shutdown()


@pytest.mark.parametrize("gpu_to_cpu", [True, False])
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
    gpu_to_cpu: bool,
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

    worker = CPUOffloadingWorker(
        kv_caches=canonical_kv_caches,
        blocks_per_chunk=blocks_per_chunk,
        num_cpu_chunks=num_cpu_chunks,
    )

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

    handler = worker._store_handler if gpu_to_cpu else worker._load_handler
    if gpu_to_cpu:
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
    cpu_tensors = handler.cpu_tensors

    # randomize all tensors before transfer
    for tensor in gpu_tensors:
        tensor.random_()
    for tensor in cpu_tensors:
        tensor.random_()

    orig_gpu_tensors = [x.clone() for x in gpu_tensors]
    orig_cpu_tensors = [x.clone() for x in cpu_tensors]

    if gpu_to_cpu:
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
    if gpu_to_cpu:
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
    worker = CPUOffloadingWorker(
        kv_caches=kv_caches,
        blocks_per_chunk=1,
        num_cpu_chunks=num_blocks,
    )
    worker._load_handler.cpu_tensors[0].fill_(sentinel)
    expected = torch.full((page_size_bytes,), sentinel, dtype=torch.int8)

    try:
        for trial in range(3):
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
            assert worker.submit_load(
                trial + 1,
                CPULoadStoreSpec(loaded_blocks),
                device_ptrs,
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
@pytest.mark.parametrize("gpu_to_cpu", [True, False])
@pytest.mark.parametrize(
    "num_blocks", [16, 9000], ids=["one_batch", "fault_in_second_batch"]
)
def test_device_fault_does_not_fail_the_next_kernel_launch(
    default_vllm_config, gpu_to_cpu: bool, num_blocks: int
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
    worker = CPUOffloadingWorker(
        kv_caches=kv_caches,
        blocks_per_chunk=1,
        num_cpu_chunks=num_blocks,
    )
    handler = worker._store_handler if gpu_to_cpu else worker._load_handler
    swap_blocks_batch = handler._swap_blocks_batch
    faulted = []

    def zero_one_copy(src, dst, sizes, **kwargs):
        sizes[len(sizes) - 500 if num_blocks > 8192 else len(sizes) // 2] = 0
        try:
            swap_blocks_batch(src, dst, sizes, **kwargs)
        except RuntimeError:
            faulted.append(True)
            raise

    handler._swap_blocks_batch = zero_one_copy
    gpu_spec = GPULoadStoreSpec(
        list(range(num_blocks)), group_sizes=(num_blocks,), block_indices=(0,)
    )
    device_ptrs = resolve_device_pointers(gpu_spec, kv_caches)
    cpu_spec = CPULoadStoreSpec(list(range(num_blocks)))
    try:
        if gpu_to_cpu:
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
        gpu_worker._clear_pending_device_error()
        worker.shutdown()
