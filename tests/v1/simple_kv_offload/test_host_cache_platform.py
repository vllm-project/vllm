# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The generic KV-cache offload path must follow the active platform.

On non-CUDA platforms the host cache is pageable (no CUDA host registration)
and transfers cannot go through the cuMemcpyBatchAsync backend, so the worker
installs an asynchronous torch-copy backend instead. Without that split,
EngineCore dies at host-cache allocation with `AssertionError: Torch not
compiled with CUDA enabled`. That backend copies KV blocks between the GPU
cache and the host cache on a background thread: it gathers the source blocks,
moves them to the destination device and writes them there; disk mode has no
such fallback and must refuse a non-CUDA-alike platform.
"""

from __future__ import annotations

import gc
import threading
import time
import types
import weakref
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from vllm.v1.simple_kv_offload.copy_backend import TorchCopyBackend, _PendingCopyEvent

# Pure host-side unit tests: no distributed or device state to tear down.
pytestmark = pytest.mark.skip_global_cleanup

NUM_BLOCKS = 8


class _NoMixedDeviceOps(TorchDispatchMode):
    """Fail on any op whose tensor arguments span more than one device.

    Real tensors reject a non-scalar write whose source lives on another
    device ("Expected all tensors to be on the same device"), but meta kernels
    skip that check and accept the block setitem. Watching the dispatched ops
    is what turns a meta-device run into a device-alignment test.
    """

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        # copy_ is the sanctioned cross-device staging move; every other
        # op must stay single-device.
        if "copy_" in str(func):
            return func(*args, **kwargs)
        devices: set[str] = set()

        def walk(obj) -> None:
            if isinstance(obj, torch.Tensor):
                devices.add(str(obj.device))
            elif isinstance(obj, (list, tuple)):
                for item in obj:
                    walk(item)
            elif isinstance(obj, dict):
                for item in obj.values():
                    walk(item)

        walk(args)
        walk(kwargs)
        if len(devices) > 1:
            raise RuntimeError(f"cross-device op {func}: {sorted(devices)}")
        return func(*args, **kwargs)


def _fake_platform(is_cuda_alike: bool, is_cuda: bool | None = None):
    platform = MagicMock()
    platform.is_cuda_alike.return_value = is_cuda_alike
    # Disk mode keys on CUDA-alike (CUDA or ROCm), as do backend and
    # pinning. ROCm is cuda-alike without being CUDA. Default keeps the
    # two predicates in lockstep.
    platform.is_cuda.return_value = is_cuda_alike if is_cuda is None else is_cuda
    return platform


def _gpu_caches() -> dict[str, torch.Tensor]:
    return {
        "layer0": torch.empty((NUM_BLOCKS, 2, 32, 16), dtype=torch.bfloat16),
        "layer1": torch.empty((NUM_BLOCKS, 2, 32, 16), dtype=torch.bfloat16),
    }


def _patch_platform(monkeypatch, is_cuda_alike: bool, is_cuda: bool | None = None):
    from vllm.v1.simple_kv_offload import worker as worker_mod

    platform = _fake_platform(is_cuda_alike, is_cuda)
    monkeypatch.setattr("vllm.platforms.current_platform", platform)
    # The worker resolves the platform through its own module binding.
    monkeypatch.setattr(worker_mod, "current_platform", platform, raising=False)
    return worker_mod


def _stub_worker(worker_mod) -> Any:
    """A worker object with only the state the CPU-mode init touches."""
    worker = object.__new__(worker_mod.SimpleCPUOffloadWorker)
    worker.num_cpu_blocks = NUM_BLOCKS
    worker.cpu_hugepage_size = None
    worker._pin_memory = None
    worker.load_stream = None
    worker.store_stream = None
    worker.cpu_kv_caches = None
    worker._backend = None
    worker._store_compute_done = None
    worker._store_events = []
    worker._load_events = []
    worker._connector_metadata = None
    worker._load_hwm = -1
    worker._store_hwm = -1
    worker._pending_load_event_indices = set()
    worker._pending_store_event_indices = set()
    worker._completed_store_events = {}
    worker._failed_load_event_indices = set()
    worker._failed_store_event_indices = set()
    worker._failed_store_events = {}
    worker._pending_failed_recving = set()
    worker._dropped_load_cpu_blocks = set()
    worker._load_event_to_reqs = {}
    worker._torch_copy_staging_bytes = None
    return worker


def _forbid_cuda(monkeypatch) -> MagicMock:
    """Any torch.cuda.cudart() call fails like the XPU torch build."""
    cudart = MagicMock(
        side_effect=AssertionError("Torch not compiled with CUDA enabled")
    )
    monkeypatch.setattr(torch.cuda, "cudart", cudart)
    return cudart


def _wait_for_events(
    events: list[tuple[int, Any]], count: int, timeout: float = 30.0
) -> None:
    """Poll until `count` completions are posted and signalled."""
    deadline = time.monotonic() + timeout
    while len(events) < count or not all(event.query() for _, event in events[:count]):
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"only {len(events)}/{count} copy events posted in {timeout}s"
            )
        time.sleep(0.001)
    for _, event in events:
        event.synchronize()


class _GateEvent:
    """CopyEvent stand-in whose synchronize() blocks until released.

    Lets a test hold the background thread inside the wait before any byte
    moves, proving launch_copy() returned first.
    """

    def __init__(self) -> None:
        self._gate = threading.Event()
        self.synchronize_calls = 0

    def query(self) -> bool:
        return self._gate.is_set()

    def synchronize(self) -> None:
        self.synchronize_calls += 1
        assert self._gate.wait(timeout=30.0), "gate never released"

    def release(self) -> None:
        self._gate.set()


class _RecordFailingEvent:
    """torch.Event stand-in whose record() raises a deferred device error."""

    def __init__(self, device=None) -> None:
        self.device = device

    def record(self, stream=None) -> None:
        raise RuntimeError("simulated device error on record")

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        pass


class _RacingPendingCopyEvent(_PendingCopyEvent):
    """Pending event that completes with an error inside query().

    The worker checks event.error before calling query(); completing
    here, on the first query(), puts the error on the event between
    that check and the query, as a copy thread finishing in that
    window would. query() then raises the stored error.
    """

    def __init__(
        self,
        error: BaseException,
        *,
        sticky: bool = False,
        dropped_src_blocks: tuple[int, ...] = (),
        dropped_dst_blocks: tuple[int, ...] = (),
    ) -> None:
        super().__init__()
        self._race_error = error
        self._race_sticky = sticky
        self._race_dropped_src_blocks = dropped_src_blocks
        self._race_dropped_dst_blocks = dropped_dst_blocks

    def query(self) -> bool:
        if not self.is_done:
            self.complete(
                error=self._race_error,
                sticky=self._race_sticky,
                dropped_src_blocks=self._race_dropped_src_blocks,
                dropped_dst_blocks=self._race_dropped_dst_blocks,
            )
            raise self._race_error
        return super().query()


class _ArmDeviceCheckOnCopyThread:
    """wait_event that arms _NoMixedDeviceOps on the copy thread.

    Dispatch modes are thread-local, so wrapping launch_copy() in the mode on
    the test thread would watch nothing: the copy runs on the backend's
    background thread. Its synchronize() is guaranteed to run there before
    any copy op, which is where the mode has to be entered; the mode stays
    armed on that daemon thread, which the test shuts down afterwards.
    """

    def __init__(self) -> None:
        self._mode = _NoMixedDeviceOps()

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        self._mode.__enter__()


class _ChunkOomMode(TorchDispatchMode):
    """Raise OutOfMemoryError on index_select gathers over `max_blocks`.

    Simulates staging allocation pressure sized by the chunk: the
    backend's ladder must halve the chunk and retry the whole transfer.
    `enabled` toggles the fault from the test thread.
    """

    def __init__(self, max_blocks: int) -> None:
        self.max_blocks = max_blocks
        self.enabled = True

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if self.enabled and "index_select" in str(func):
            index = kwargs.get("index", args[2] if len(args) > 2 else None)
            if index is not None and index.numel() > self.max_blocks:
                raise torch.OutOfMemoryError(
                    f"simulated OOM for {index.numel()} blocks"
                )
        return func(*args, **kwargs)


class _StagingBudgetMode(TorchDispatchMode):
    """OOM a staging ``empty`` that would exceed a total-blocks budget.

    The budget counts every block currently held in the backend's
    cached staging buffers plus the requested allocation, so stale
    oversized buffers from before a chunk halving keep later tensors
    OOMing until they are released. Only two-dimensional empties
    with the test tensors' tail shape (the staging shape) count;
    one-dimensional index tensors pass through.
    """

    def __init__(self, backend: TorchCopyBackend, budget_blocks: int) -> None:
        self._backend = backend
        self._budget_blocks = budget_blocks

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if "empty" in str(func):
            size = kwargs.get("size", args[0] if args else None)
            if size is not None and len(size) == 2 and tuple(size[1:]) == (4,):
                held = sum(buf.shape[0] for buf in self._backend._staging.values())
                if held + size[0] > self._budget_blocks:
                    raise torch.OutOfMemoryError(
                        f"simulated staging OOM: held {held} + requested "
                        f"{size[0]} > budget {self._budget_blocks}"
                    )
        return func(*args, **kwargs)


class _ArmModeOnCopyThreadGeneric:
    """wait_event that arms a dispatch mode on the copy thread."""

    def __init__(self, mode) -> None:
        self._mode = mode

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        self._mode.__enter__()


def _make_blocks_failing(backend: TorchCopyBackend, bad_blocks: set[int]) -> None:
    """Wrap _execute so any chunk containing a bad source block fails.

    The wrapper is installed before launch, so the background thread
    picks it up: a transfer touching a bad block fails at chunk
    granularity exactly like a real per-block copy fault would.
    """
    orig_execute = backend._execute

    def failing_execute(src_blocks, dst_blocks, is_store):
        bad = set(src_blocks) & bad_blocks
        if bad:
            raise RuntimeError(f"simulated copy failure for block(s) {sorted(bad)}")
        return orig_execute(src_blocks, dst_blocks, is_store)

    backend._execute = failing_execute  # type: ignore[method-assign]


def _poll_transfer_results(worker, req_id: str, timeout: float = 30.0):
    """Poll get_transfer_results() until `req_id` is reported finished."""
    deadline = time.monotonic() + timeout
    results = worker.get_transfer_results(set())
    while req_id not in results.finished_recving:
        assert time.monotonic() < deadline, f"{req_id} never reported finished"
        time.sleep(0.001)
        results = worker.get_transfer_results(set())
    return results


def test_non_cuda_platform_allocates_pageable_caches_without_torch_cuda(monkeypatch):
    """The regression: allocation must not reach torch.cuda on a CUDA-less torch."""
    worker_mod = _patch_platform(monkeypatch, is_cuda_alike=False)
    cudart = _forbid_cuda(monkeypatch)
    pin_tensor = MagicMock()
    monkeypatch.setattr(worker_mod, "pin_tensor", pin_tensor, raising=False)

    mappings: list[torch.Tensor] = []
    alloc_host_buffer = worker_mod.alloc_host_buffer

    def tracking_alloc(nbytes: int, hugepage_size: int | None = None):
        mapping = alloc_host_buffer(nbytes, hugepage_size)
        mappings.append(mapping)
        return mapping

    monkeypatch.setattr(worker_mod, "alloc_host_buffer", tracking_alloc)

    caches = _stub_worker(worker_mod)._alloc_cpu_caches(_gpu_caches(), pin_memory=True)

    expected = _gpu_caches()
    assert set(caches) == set(expected)
    for name, cache in caches.items():
        assert cache.shape == (NUM_BLOCKS,) + expected[name].shape[1:]
        assert cache.dtype == expected[name].dtype
        assert cache.nbytes == expected[name].nbytes
        assert cache.is_pinned() is False

    assert not cudart.called
    assert not pin_tensor.called

    # Pageable means plain host memory: dropping the per-layer views frees the
    # mapping itself, not just one view of it.
    assert len(mappings) == 1
    mapping = weakref.ref(mappings.pop())
    del caches
    gc.collect()
    assert mapping() is None


def test_non_cuda_platform_installs_torch_copy_backend(monkeypatch):
    """CPU mode on XPU must not build the CUDA DMA backend or CUDA streams."""
    worker_mod = _patch_platform(monkeypatch, is_cuda_alike=False)
    cudart = _forbid_cuda(monkeypatch)
    dma = MagicMock()
    monkeypatch.setattr(worker_mod, "DmaCopyBackend", dma, raising=False)

    stub = _stub_worker(worker_mod)
    stub._init_cpu_mode(
        _gpu_caches(), NUM_BLOCKS * 2 * 32 * 16 * 2, torch.device("cpu")
    )

    assert isinstance(stub._backend, TorchCopyBackend)
    assert not dma.called
    assert not cudart.called
    assert stub.load_stream is None and stub.store_stream is None
    assert set(stub.cpu_kv_caches) == {"layer0", "layer1"}


def test_cuda_platform_keeps_dma_backend(monkeypatch):
    """Counter-case: CUDA must keep host registration and the DMA backend."""
    worker_mod = _patch_platform(monkeypatch, is_cuda_alike=True)
    pin_tensor = MagicMock()
    monkeypatch.setattr(worker_mod, "pin_tensor", pin_tensor)
    monkeypatch.setattr(worker_mod, "unpin_tensor", MagicMock())
    dma = MagicMock()
    monkeypatch.setattr(worker_mod, "DmaCopyBackend", dma)
    # The pin call is gated on PIN_MEMORY (true only where CUDA pinning
    # exists); this test simulates the CUDA side of that gate.
    monkeypatch.setattr(worker_mod, "PIN_MEMORY", True)

    stub = _stub_worker(worker_mod)
    stub._init_cpu_mode(
        _gpu_caches(), NUM_BLOCKS * 2 * 32 * 16 * 2, torch.device("cpu")
    )

    assert dma.return_value.init.called
    assert pin_tensor.called
    registered_bytes = sum(call.args[0].nbytes for call in pin_tensor.call_args_list)
    assert registered_bytes == sum(c.nbytes for c in stub.cpu_kv_caches.values())
    assert not isinstance(stub._backend, TorchCopyBackend)


def test_rocm_platform_keeps_dma_backend_when_pinned(monkeypatch):
    """ROCm is cuda-alike: pinned host memory keeps the DMA backend."""
    worker_mod = _patch_platform(monkeypatch, is_cuda_alike=True, is_cuda=False)
    pin_tensor = MagicMock()
    monkeypatch.setattr(worker_mod, "pin_tensor", pin_tensor)
    monkeypatch.setattr(worker_mod, "unpin_tensor", MagicMock())
    dma = MagicMock()
    monkeypatch.setattr(worker_mod, "DmaCopyBackend", dma)
    monkeypatch.setattr(worker_mod, "PIN_MEMORY", True)

    stub = _stub_worker(worker_mod)
    stub._init_cpu_mode(
        _gpu_caches(), NUM_BLOCKS * 2 * 32 * 16 * 2, torch.device("cpu")
    )

    assert dma.return_value.init.called
    assert pin_tensor.called
    assert not isinstance(stub._backend, TorchCopyBackend)


def test_rocm_platform_uses_torch_copy_backend_when_unpinned(monkeypatch):
    """pin_memory off forces the generic pageable path even on ROCm."""
    worker_mod = _patch_platform(monkeypatch, is_cuda_alike=True, is_cuda=False)
    dma = MagicMock()
    monkeypatch.setattr(worker_mod, "DmaCopyBackend", dma, raising=False)
    pin_tensor = MagicMock()
    monkeypatch.setattr(worker_mod, "pin_tensor", pin_tensor, raising=False)
    monkeypatch.setattr(worker_mod, "PIN_MEMORY", True)

    stub = _stub_worker(worker_mod)
    stub._pin_memory = False
    stub._init_cpu_mode(
        _gpu_caches(), NUM_BLOCKS * 2 * 32 * 16 * 2, torch.device("cpu")
    )

    assert isinstance(stub._backend, TorchCopyBackend)
    assert not dma.called
    assert not pin_tensor.called
    assert all(not cache.is_pinned() for cache in stub.cpu_kv_caches.values())


def test_cuda_alike_keeps_dma_backend_when_pin_memory_unavailable(monkeypatch):
    """PIN_MEMORY=False alone must not switch a CUDA-alike platform off DMA.

    Base behavior always installed the DMA backend on CUDA/ROCm; the
    platform PIN_MEMORY gate only controls host registration during
    allocation. Only an explicit pin_memory=false opts out of DMA.
    """
    worker_mod = _patch_platform(monkeypatch, is_cuda_alike=True, is_cuda=False)
    pin_tensor = MagicMock()
    monkeypatch.setattr(worker_mod, "pin_tensor", pin_tensor)
    monkeypatch.setattr(worker_mod, "unpin_tensor", MagicMock())
    dma = MagicMock()
    monkeypatch.setattr(worker_mod, "DmaCopyBackend", dma)
    monkeypatch.setattr(worker_mod, "PIN_MEMORY", False)

    stub = _stub_worker(worker_mod)
    assert stub._pin_memory is None
    stub._init_cpu_mode(
        _gpu_caches(), NUM_BLOCKS * 2 * 32 * 16 * 2, torch.device("cpu")
    )

    assert dma.return_value.init.called
    assert not isinstance(stub._backend, TorchCopyBackend)
    # Registration stays gated on PIN_MEMORY, as in the base behavior.
    assert not pin_tensor.called


def test_cuda_alike_uses_torch_copy_backend_when_explicitly_unpinned(monkeypatch):
    """Explicit pin_memory=false selects the generic backend on CUDA-alike."""
    worker_mod = _patch_platform(monkeypatch, is_cuda_alike=True, is_cuda=False)
    dma = MagicMock()
    monkeypatch.setattr(worker_mod, "DmaCopyBackend", dma, raising=False)
    pin_tensor = MagicMock()
    monkeypatch.setattr(worker_mod, "pin_tensor", pin_tensor, raising=False)
    # Even with PIN_MEMORY unavailable, it is the explicit opt-out -- not
    # the platform gate -- that selects the generic backend here.
    monkeypatch.setattr(worker_mod, "PIN_MEMORY", False)

    stub = _stub_worker(worker_mod)
    stub._pin_memory = False
    stub._init_cpu_mode(
        _gpu_caches(), NUM_BLOCKS * 2 * 32 * 16 * 2, torch.device("cpu")
    )

    assert isinstance(stub._backend, TorchCopyBackend)
    assert not dma.called
    assert not pin_tensor.called
    assert all(not cache.is_pinned() for cache in stub.cpu_kv_caches.values())


@pytest.mark.parametrize("platform_pin_memory", [True, False])
@pytest.mark.parametrize("explicit_pin_memory", [None, True, False])
def test_non_cuda_alike_always_uses_torch_copy_backend(
    monkeypatch, platform_pin_memory, explicit_pin_memory
):
    """Non-CUDA-alike platforms have no DMA backend, whatever the pin flags."""
    worker_mod = _patch_platform(monkeypatch, is_cuda_alike=False)
    cudart = _forbid_cuda(monkeypatch)
    dma = MagicMock()
    monkeypatch.setattr(worker_mod, "DmaCopyBackend", dma, raising=False)
    pin_tensor = MagicMock()
    monkeypatch.setattr(worker_mod, "pin_tensor", pin_tensor, raising=False)
    monkeypatch.setattr(worker_mod, "PIN_MEMORY", platform_pin_memory)

    stub = _stub_worker(worker_mod)
    stub._pin_memory = explicit_pin_memory
    stub._init_cpu_mode(
        _gpu_caches(), NUM_BLOCKS * 2 * 32 * 16 * 2, torch.device("cpu")
    )

    assert isinstance(stub._backend, TorchCopyBackend)
    assert not dma.called
    assert not pin_tensor.called
    assert not cudart.called


def test_shutdown_on_fresh_worker_does_not_raise():
    """shutdown() must not raise before init (teardown path contract)."""
    from vllm.config import VllmConfig
    from vllm.v1.simple_kv_offload.worker import SimpleCPUOffloadWorker

    worker = SimpleCPUOffloadWorker(VllmConfig(), None, 1 << 30)
    worker.shutdown()


def test_failed_copy_does_not_fail_queued_copies():
    """A partial failure fails only its bad blocks, never hung queues.

    The first copy is parked on a gate so the second is queued behind
    it; releasing the gate runs a transfer whose first block is bad.
    Bisection drops only that bad block: the rest of the first
    transfer lands, the queued second copy executes normally, and
    later launches still work -- one bad block is not sticky and
    shutdown() does not raise.
    """
    gpu = {"k": torch.arange(16, dtype=torch.float32).reshape(4, 4)}
    cpu = {"k": torch.zeros(4, 4)}
    backend = TorchCopyBackend()
    backend.init(gpu, cpu, torch.device("cpu"))
    _make_blocks_failing(backend, bad_blocks={99})
    gate = _GateEvent()
    events: list = []
    backend.launch_copy([99, 0], [1, 2], True, 0, events, wait_event=gate)
    backend.launch_copy([1], [3], True, 1, events)
    assert len(events) == 2
    assert not events[0][1].query() and not events[1][1].query()
    gate.release()
    # Partial: no raise, dropped set carries the bad destination block.
    events[0][1].synchronize()
    assert events[0][1].dropped_dst_blocks == {1}
    assert events[0][1].dropped_src_blocks == {99}
    assert torch.equal(cpu["k"][2], gpu["k"][0])
    # The queued copy behind the partial failure executes and succeeds.
    events[1][1].synchronize()
    assert events[1][1].query()
    assert torch.equal(cpu["k"][3], gpu["k"][1])
    # Later launches still work; shutdown does not raise.
    backend.launch_copy([2], [0], True, 2, events)
    events[2][1].synchronize()
    assert torch.equal(cpu["k"][0], gpu["k"][2])
    assert backend._error is None
    backend.shutdown()


def test_partial_load_bisects_bad_block_and_evicts_cpu_mapping(monkeypatch):
    """One bad block in 128: bisect drops it, the rest land byte-exact.

    The copier fails iff a chunk contains source block 3. The load
    transfer must land the other 127 blocks exactly, drop only block
    3, report the owning request in both finished_recving and
    failed_recving, and stay alive for later transfers. The worker
    reports block 3's CPU source in its metadata and the manager
    evicts that block's hash mapping, so it is never served again --
    and even a repeated transfer touching it stays a partial, not a
    bricked backend.
    """
    worker_mod = _patch_platform(monkeypatch, is_cuda_alike=False)
    n_blocks = 128
    bad_block = 3
    gpu = {"k": torch.full((n_blocks, 4), -1, dtype=torch.int32)}
    cpu = {"k": torch.arange(n_blocks, dtype=torch.int32).unsqueeze(1).repeat(1, 4)}
    worker, backend = _worker_with_backend(worker_mod, gpu, cpu)
    _make_blocks_failing(backend, bad_blocks={bad_block})

    from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadMetadata

    blocks = list(range(n_blocks))
    worker.bind_connector_metadata(
        SimpleCPUOffloadMetadata(
            load_event=0,
            load_cpu_blocks=blocks,
            load_gpu_blocks=blocks,
            load_event_to_reqs={0: ["req-bad"]},
        )
    )
    worker.start_load_kv()
    pending = worker._load_events[0][1]

    results = _poll_transfer_results(worker, "req-bad")
    assert results.finished_recving == {"req-bad"}
    assert results.failed_recving == {"req-bad"}
    assert pending.dropped_dst_blocks == {bad_block}
    assert pending.dropped_src_blocks == {bad_block}
    for block in range(n_blocks):
        if block == bad_block:
            assert (gpu["k"][block] == -1).all()  # never landed
        else:
            assert torch.equal(gpu["k"][block], cpu["k"][block])

    # Manager side: the dropped CPU source's hash mapping is evicted.
    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.dropped_load_cpu_blocks == {bad_block}
    assert meta.completed_store_events == {}
    assert meta.failed_store_events == {}

    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import (
        BlockHash,
        make_block_hash_with_group_id,
    )
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.simple_kv_offload.manager import SimpleCPUOffloadScheduler

    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=16)
    bad_hash = make_block_hash_with_group_id(BlockHash(b"\x03" * 32), 0)
    pool._insert_block_hash(bad_hash, pool.blocks[bad_block], num_tokens=16)
    assert pool.cached_block_hash_to_block.get_one_block(bad_hash) is not None

    manager = object.__new__(SimpleCPUOffloadScheduler)
    manager.cpu_block_pool = pool
    manager.update_connector_output(
        KVConnectorOutput(finished_recving=set(), kv_connector_worker_meta=meta)
    )
    assert pool.cached_block_hash_to_block.get_one_block(bad_hash) is None

    # A repeated transfer touching the bad block is still only a
    # partial (the backend did not brick on the first one).
    worker.bind_connector_metadata(
        SimpleCPUOffloadMetadata(
            load_event=1,
            load_cpu_blocks=[bad_block, 4],
            load_gpu_blocks=[bad_block, 4],
            load_event_to_reqs={1: ["req-again"]},
        )
    )
    worker.start_load_kv()
    pending_again = worker._load_events[0][1]
    results = _poll_transfer_results(worker, "req-again")
    assert results.finished_recving == {"req-again"}
    assert results.failed_recving == {"req-again"}
    assert pending_again.dropped_dst_blocks == {bad_block}
    assert torch.equal(gpu["k"][4], cpu["k"][4])
    assert (gpu["k"][bad_block] == -1).all()

    # And a following clean transfer succeeds outright.
    worker.bind_connector_metadata(
        SimpleCPUOffloadMetadata(
            load_event=2,
            load_cpu_blocks=[5],
            load_gpu_blocks=[6],
            load_event_to_reqs={2: ["req-good"]},
        )
    )
    worker.start_load_kv()
    results = _poll_transfer_results(worker, "req-good")
    assert results.finished_recving == {"req-good"}
    assert results.failed_recving == set()
    assert torch.equal(gpu["k"][6], cpu["k"][5])
    assert backend._error is None
    backend.shutdown()


def test_all_blocks_fail_is_per_transfer_not_sticky():
    """A transfer that drops every block (non-OOM) is per-transfer.

    All-dropped is not sticky: this event completes with the error
    and the full dropped sets, the copy queued behind it still
    executes, a following good transfer succeeds, and shutdown()
    does not re-raise -- only OOM at the one-block floor (or a
    failure outside the copy range) escalates to sticky.
    """
    gpu = {"k": torch.arange(16, dtype=torch.float32).reshape(4, 4)}
    cpu = {"k": torch.zeros(4, 4)}
    backend = TorchCopyBackend()
    backend.init(gpu, cpu, torch.device("cpu"))
    _make_blocks_failing(backend, bad_blocks={99, 98})
    gate = _GateEvent()
    events: list = []
    backend.launch_copy([99, 98], [0, 1], True, 0, events, wait_event=gate)
    backend.launch_copy([1], [3], True, 1, events)
    gate.release()
    with pytest.raises(RuntimeError, match="copy failed"):
        events[0][1].synchronize()
    assert events[0][1].error is not None
    assert not events[0][1].is_sticky
    assert events[0][1].dropped_dst_blocks == {0, 1}
    assert events[0][1].dropped_src_blocks == {99, 98}
    assert backend._error is None
    # Queued behind the all-dropped transfer: still executes.
    events[1][1].synchronize()
    assert events[1][1].query()
    assert torch.equal(cpu["k"][3], gpu["k"][1])
    # The next good transfer succeeds; shutdown does not raise.
    backend.launch_copy([2], [0], True, 2, events)
    events[2][1].synchronize()
    assert torch.equal(cpu["k"][0], gpu["k"][2])
    assert backend._error is None
    backend.shutdown()


def test_non_cuda_store_path_uses_accelerator_stream(monkeypatch):
    """Store submission must not call torch.cuda on a non-CUDA platform."""
    worker_mod = _patch_platform(monkeypatch, is_cuda_alike=False)
    cudart = _forbid_cuda(monkeypatch)

    gpu = {"k": torch.arange(NUM_BLOCKS, dtype=torch.int32).unsqueeze(1).repeat(1, 4)}
    cpu = {"k": torch.zeros((NUM_BLOCKS, 4), dtype=torch.int32)}
    backend = TorchCopyBackend()
    backend.init(gpu, cpu, torch.device("cpu"))

    worker = _stub_worker(worker_mod)
    worker._backend = backend
    worker._connector_metadata = types.SimpleNamespace(
        store_gpu_blocks=[3], store_cpu_blocks=[0], store_event=7
    )

    current_stream = MagicMock(name="accelerator.current_stream")
    monkeypatch.setattr(torch.accelerator, "current_stream", current_stream)
    event = MagicMock()
    monkeypatch.setattr(worker_mod.torch, "Event", MagicMock(return_value=event))

    worker.wait_for_save()

    assert not cudart.called
    current_stream.assert_called_once_with()
    event.record.assert_called_once_with(current_stream.return_value)
    # The store now runs on the backend's background thread: wait for its
    # completion event instead of assuming launch_copy() already moved bytes.
    _wait_for_events(worker._store_events, 1)
    assert (cpu["k"][0] == gpu["k"][3]).all()
    backend.shutdown()


def test_torch_copy_backend_round_trips_selected_blocks():
    """The fallback moves exactly the requested blocks, both directions."""
    gpu = {
        "k": torch.zeros((NUM_BLOCKS, 4), dtype=torch.int32),
        "v": torch.zeros((NUM_BLOCKS, 4), dtype=torch.int32),
    }
    cpu = {
        "k": torch.zeros((NUM_BLOCKS, 4), dtype=torch.int32),
        "v": torch.zeros((NUM_BLOCKS, 4), dtype=torch.int32),
    }
    for block in range(NUM_BLOCKS):
        gpu["k"][block] = block
        gpu["v"][block] = 100 + block

    backend = TorchCopyBackend()
    backend.init(gpu, cpu, torch.device("cpu"))

    events: list[tuple[int, Any]] = []
    backend.launch_copy([1, 3], [6, 7], is_store=True, event_idx=0, events_list=events)
    # launch_copy() only enqueues now; the bytes move on the background thread.
    _wait_for_events(events, 1)
    assert (cpu["k"][6] == 1).all() and (cpu["k"][7] == 3).all()
    assert (cpu["v"][6] == 101).all() and (cpu["v"][7] == 103).all()
    assert (cpu["k"][0] == 0).all()  # untouched blocks stay put
    assert len(events) == 1 and events[0][0] == 0 and events[0][1].query()

    for block in [6, 7]:
        gpu["k"][block] = -1
    backend.launch_copy([6, 7], [2, 4], is_store=False, event_idx=1, events_list=events)
    _wait_for_events(events, 2)
    assert (gpu["k"][2] == 1).all() and (gpu["k"][4] == 3).all()
    assert len(events) == 2 and events[-1][1].query()
    backend.shutdown()


def test_torch_copy_backend_load_moves_blocks_to_the_gpu_device():
    """Load: the gather has to reach the destination device before the write.

    The GPU caches live on the meta device, so this runs on a CPU-only host.
    Every dispatched op is checked for mixed-device arguments: a plain
    block setitem would dispatch index_put_ with a meta destination and a
    CPU source, which only meta's lenient kernels accept.
    """
    gpu = {"k": torch.zeros((NUM_BLOCKS, 4), dtype=torch.int32, device="meta")}
    cpu = {"k": torch.zeros((NUM_BLOCKS, 4), dtype=torch.int32)}

    backend = TorchCopyBackend()
    backend.init(gpu, cpu, torch.device("cpu"))

    events: list[tuple[int, Any]] = []
    # The mode is armed on the copy thread via the wait_event: dispatch modes
    # are thread-local, so entering the mode around launch_copy() on this
    # thread would watch nothing now that the copy runs on the background
    # thread. A mixed-device op regresses as a copy-thread failure carried
    # by the pending event (query()/synchronize() raise).
    backend.launch_copy(
        [6, 7],
        [2, 4],
        is_store=False,
        event_idx=0,
        events_list=events,
        wait_event=_ArmDeviceCheckOnCopyThread(),  # type: ignore[arg-type]
    )

    _wait_for_events(events, 1)
    assert len(events) == 1 and events[0][0] == 0 and events[0][1].query()
    backend.shutdown()


def test_torch_copy_backend_store_moves_blocks_to_the_host_device():
    """Store: the same gather-move-write, in the host direction.

    Meta tensors hold no data, so the copy into the host cache stops at
    "Cannot copy out of meta tensor" -- reaching that message is the proof the
    gathered blocks were moved to the destination device. A mixed-device op
    would be rejected before it. The copy runs on the background thread, so
    the failure is carried by the pending event (posted at launch, completed
    with the error): synchronize() raises it chained to the meta-tensor
    failure. Every block drops, but a non-OOM all-dropped transfer is
    per-transfer, not sticky: the backend stays alive and shutdown()
    does not re-raise.
    """
    gpu = {"k": torch.zeros((NUM_BLOCKS, 4), dtype=torch.int32, device="meta")}
    cpu = {"k": torch.zeros((NUM_BLOCKS, 4), dtype=torch.int32)}

    backend = TorchCopyBackend()
    backend.init(gpu, cpu, torch.device("cpu"))

    events: list[tuple[int, Any]] = []
    backend.launch_copy(
        [1, 3],
        [6, 7],
        is_store=True,
        event_idx=0,
        events_list=events,
        wait_event=_ArmDeviceCheckOnCopyThread(),  # type: ignore[arg-type]
    )
    # The handle was posted at launch; the failure surfaces on synchronize().
    assert len(events) == 1
    with pytest.raises(RuntimeError, match="copy failed") as excinfo:
        events[0][1].synchronize()
    # The chained cause is the proof: the move reached the destination device.
    assert "meta tensor" in str(excinfo.value.__cause__)
    # All blocks dropped: per-transfer, not sticky -- the backend
    # stays alive and shutdown() does not re-raise.
    assert events[0][1].dropped_dst_blocks == {6, 7}
    assert not events[0][1].is_sticky
    assert backend._error is None
    backend.shutdown()


def test_disk_mode_off_cuda_alike_fails_fast(monkeypatch):
    """Disk mode stages through pinned buffers; off CUDA-alike it must say so."""
    worker_mod = _patch_platform(monkeypatch, is_cuda_alike=False)
    cudart = _forbid_cuda(monkeypatch)

    stub = _stub_worker(worker_mod)
    stub.disk_path = "/nonexistent/kv_offload"
    stub.disk_buffer_slots = 2
    stub.use_page_cache = False
    with pytest.raises(RuntimeError, match="kv_offload_backend='disk'") as excinfo:
        stub._init_disk_mode(
            _gpu_caches(), NUM_BLOCKS * 2 * 32 * 16 * 2, torch.device("cpu")
        )
    assert str(excinfo.value) == (
        "kv_offload_backend='disk' requires pinned staging buffers and "
        "copy streams (CUDA or ROCm); this platform has neither. "
        "Use kv_offload_backend='cpu'."
    )

    assert not cudart.called
    assert stub._backend is None


def test_disk_mode_on_rocm_like_platform_reaches_disk_backend(monkeypatch):
    """ROCm is CUDA-alike without being CUDA: disk mode must reach DiskBackend."""
    worker_mod = _patch_platform(monkeypatch, is_cuda_alike=True, is_cuda=False)
    disk_backend = MagicMock()
    monkeypatch.setattr(worker_mod, "DiskBackend", disk_backend, raising=False)

    stub = _stub_worker(worker_mod)
    stub.disk_path = "/nonexistent/kv_offload"
    stub.disk_buffer_slots = 2
    stub.use_page_cache = False
    stub._init_disk_mode(
        _gpu_caches(), NUM_BLOCKS * 2 * 32 * 16 * 2, torch.device("cpu")
    )

    disk_backend.assert_called_once_with()
    assert stub._backend is disk_backend.return_value
    disk_backend.return_value.init.assert_called_once()


def test_launch_copy_returns_before_bytes_move():
    """launch_copy() hands off to the background thread and returns.

    The gate holds the copy thread inside wait_event.synchronize() before it
    can touch any byte, so everything asserted here runs while the copy is
    still queued: the destination is unchanged and the completion handle
    posted at launch is not yet signalled.
    Releasing the gate then completes the same copy, proving the handoff.
    """
    gpu = {"k": torch.arange(NUM_BLOCKS, dtype=torch.int32).unsqueeze(1).repeat(1, 4)}
    cpu = {"k": torch.zeros((NUM_BLOCKS, 4), dtype=torch.int32)}
    backend = TorchCopyBackend()
    backend.init(gpu, cpu, torch.device("cpu"))

    gate = _GateEvent()
    events: list[tuple[int, Any]] = []
    backend.launch_copy(
        [3],
        [0],
        is_store=True,
        event_idx=0,
        events_list=events,
        wait_event=gate,  # type: ignore[arg-type]
    )

    deadline = time.monotonic() + 30.0
    while gate.synchronize_calls == 0:
        assert time.monotonic() < deadline, "copy thread never reached the wait"
    assert (cpu["k"][0] == 0).all()  # still queued: no byte moved
    assert len(events) == 1 and not events[0][1].query()  # handle, unsignalled

    gate.release()
    _wait_for_events(events, 1)
    assert (cpu["k"][0] == gpu["k"][3]).all()
    assert events[0][1].query()
    backend.shutdown()


def test_copy_completion_is_observable_via_poll():
    """A queued copy becomes visible through the posted completion event."""
    gpu = {"k": torch.arange(NUM_BLOCKS, dtype=torch.int32).unsqueeze(1).repeat(1, 4)}
    cpu = {"k": torch.zeros((NUM_BLOCKS, 4), dtype=torch.int32)}
    backend = TorchCopyBackend()
    backend.init(gpu, cpu, torch.device("cpu"))

    events: list[tuple[int, Any]] = []
    backend.launch_copy([5], [1], is_store=True, event_idx=3, events_list=events)
    _wait_for_events(events, 1)
    assert len(events) == 1 and events[0][0] == 3 and events[0][1].query()
    assert (cpu["k"][1] == 5).all()
    backend.shutdown()


def test_store_waits_for_the_compute_done_event():
    """Stores stay ordered after compute: no byte moves before the wait fires."""
    gpu = {"k": torch.arange(NUM_BLOCKS, dtype=torch.int32).unsqueeze(1).repeat(1, 4)}
    cpu = {"k": torch.zeros((NUM_BLOCKS, 4), dtype=torch.int32)}
    backend = TorchCopyBackend()
    backend.init(gpu, cpu, torch.device("cpu"))

    gate = _GateEvent()
    events: list[tuple[int, Any]] = []
    backend.launch_copy(
        [2],
        [4],
        is_store=True,
        event_idx=0,
        events_list=events,
        wait_event=gate,  # type: ignore[arg-type]
    )

    deadline = time.monotonic() + 30.0
    while gate.synchronize_calls == 0:
        assert time.monotonic() < deadline, "copy thread never reached the wait"
    # The thread is parked in the wait: the store must not have started.
    assert (cpu["k"][4] == 0).all()
    assert len(events) == 1 and not events[0][1].query()

    gate.release()
    _wait_for_events(events, 1)
    assert (cpu["k"][4] == 2).all()
    backend.shutdown()


def test_shutdown_drains_queued_copies():
    """Shutdown joins the thread past the queued work instead of dropping it."""
    gpu = {
        "k": torch.arange(NUM_BLOCKS, dtype=torch.int32).unsqueeze(1).repeat(1, 4),
    }
    cpu = {"k": torch.zeros((NUM_BLOCKS, 4), dtype=torch.int32)}
    backend = TorchCopyBackend()
    backend.init(gpu, cpu, torch.device("cpu"))

    events: list[tuple[int, Any]] = []
    for idx in range(NUM_BLOCKS):
        backend.launch_copy(
            [idx], [idx], is_store=True, event_idx=idx, events_list=events
        )
    backend.shutdown()  # no waiting: draining is the shutdown's job

    assert len(events) == NUM_BLOCKS
    assert sorted(i for i, _ in events) == list(range(NUM_BLOCKS))
    assert all(event.query() for _, event in events)
    assert (cpu["k"] == gpu["k"]).all()


def test_stress_mixed_copies_match_the_synchronous_path():
    """Hundreds of queued mixed load/store copies land exactly as serial ones.

    The reference replays each transfer on plain per-block values in launch
    order -- the queue is FIFO, so the background thread applies the same
    order -- without touching the live tensors, keeping the comparison exact
    while copies are still in flight. Every row stays uniform, so one value
    per block models the whole transfer.
    """
    gen = torch.Generator().manual_seed(20261115)
    gpu = {"k": torch.zeros((NUM_BLOCKS, 4), dtype=torch.int32)}
    cpu = {"k": torch.zeros((NUM_BLOCKS, 4), dtype=torch.int32)}
    for block in range(NUM_BLOCKS):
        gpu["k"][block] = block
    ref_gpu_blocks = list(range(NUM_BLOCKS))
    ref_cpu_blocks = [0] * NUM_BLOCKS

    backend = TorchCopyBackend()
    backend.init(gpu, cpu, torch.device("cpu"))

    n_copies = 300
    events: list[tuple[int, Any]] = []
    for idx in range(n_copies):
        count = int(torch.randint(1, 5, (1,), generator=gen).item())
        src_blocks = torch.randperm(NUM_BLOCKS, generator=gen)[:count].tolist()
        dst_blocks = torch.randperm(NUM_BLOCKS, generator=gen)[:count].tolist()
        is_store = bool(torch.randint(0, 2, (1,), generator=gen).item())
        backend.launch_copy(src_blocks, dst_blocks, is_store, idx, events_list=events)
        if is_store:
            src_model, dst_model = ref_gpu_blocks, ref_cpu_blocks
        else:
            src_model, dst_model = ref_cpu_blocks, ref_gpu_blocks
        for src_block, dst_block in zip(src_blocks, dst_blocks):
            dst_model[dst_block] = src_model[src_block]

    _wait_for_events(events, n_copies)
    assert sorted(i for i, _ in events) == list(range(n_copies))
    for block in range(NUM_BLOCKS):
        assert (gpu["k"][block] == ref_gpu_blocks[block]).all()
        assert (cpu["k"][block] == ref_cpu_blocks[block]).all()
    backend.shutdown()


def test_chunked_copy_with_small_staging_budget_is_exact():
    """A staging budget below the transfer size forces bounded chunks."""
    gpu = {"k": torch.arange(NUM_BLOCKS, dtype=torch.int32).unsqueeze(1).repeat(1, 4)}
    cpu = {"k": torch.zeros((NUM_BLOCKS, 4), dtype=torch.int32)}
    # 16 bytes/block: a 32-byte budget means 2 blocks per chunk.
    backend = TorchCopyBackend(staging_bytes=32)
    backend.init(gpu, cpu, torch.device("cpu"))
    assert backend._chunk_blocks == 2

    events: list[tuple[int, Any]] = []
    backend.launch_copy([0, 1, 2, 3, 4], [3, 4, 5, 6, 7], True, 0, events)
    _wait_for_events(events, 1)
    assert torch.equal(cpu["k"][3:], gpu["k"][:5])
    backend.shutdown()


def test_transient_oom_halves_chunk_and_recovers():
    """OOM above a chunk-size ceiling: ladder retries smaller, bytes exact."""
    gpu = {"k": torch.arange(NUM_BLOCKS, dtype=torch.int32).unsqueeze(1).repeat(1, 4)}
    cpu = {"k": torch.zeros((NUM_BLOCKS, 4), dtype=torch.int32)}
    backend = TorchCopyBackend()
    backend.init(gpu, cpu, torch.device("cpu"))
    mode = _ChunkOomMode(max_blocks=2)

    events: list[tuple[int, Any]] = []
    backend.launch_copy(
        [0, 1, 2, 3, 4, 5],
        [0, 1, 2, 3, 4, 5],
        True,
        0,
        events,
        wait_event=_ArmModeOnCopyThreadGeneric(mode),  # type: ignore[arg-type]
    )
    _wait_for_events(events, 1)
    assert torch.equal(cpu["k"][:6], gpu["k"][:6])
    assert backend._chunk_blocks == 2
    assert backend._error is None
    backend.shutdown()


def test_oom_halving_releases_oversized_staging_buffers():
    """Halving drops >new-chunk staging so the retry fits the budget.

    Staging budget is 4 blocks total across both tensors. At chunk 4
    tensor 0's buffer allocates, tensor 1's OOMs; the ladder must
    release tensor 0's 4-block buffer before retrying at chunk 2 --
    otherwise the stale buffer keeps tensor 1's 2-block (then
    1-block) allocations over budget and the transfer OOMs at the
    floor. With the release the halved retry succeeds byte-exact.
    """
    gpu = {
        "layer0": torch.arange(NUM_BLOCKS, dtype=torch.int32).unsqueeze(1).repeat(1, 4),
        "layer1": (
            torch.arange(NUM_BLOCKS, dtype=torch.int32).unsqueeze(1).repeat(1, 4) + 100
        ),
    }
    cpu = {
        "layer0": torch.zeros((NUM_BLOCKS, 4), dtype=torch.int32),
        "layer1": torch.zeros((NUM_BLOCKS, 4), dtype=torch.int32),
    }
    # 16 bytes/block/tensor: a 128-byte budget means 4 blocks per chunk.
    backend = TorchCopyBackend(staging_bytes=128)
    backend.init(gpu, cpu, torch.device("cpu"))
    assert backend._chunk_blocks == 4
    mode = _StagingBudgetMode(backend, budget_blocks=4)

    events: list[tuple[int, Any]] = []
    backend.launch_copy(
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        True,
        0,
        events,
        wait_event=_ArmModeOnCopyThreadGeneric(mode),  # type: ignore[arg-type]
    )
    _wait_for_events(events, 1)
    for name in gpu:
        assert torch.equal(cpu[name][4:], gpu[name][:4])
    assert backend._chunk_blocks == 2
    assert all(buf.shape[0] <= 2 for buf in backend._staging.values())
    assert backend._error is None
    backend.shutdown()


def test_persistent_oom_at_one_block_floor_is_sticky():
    """OOM even at 1 block: nothing can land, so the backend sticks.

    Persistent OOM is not a bad block to drop: at the one-block floor
    the transfer fails whole and the sticky error takes over --
    launches refuse and shutdown() re-raises. (OOM that recovers at a
    smaller chunk is the ladder case above and succeeds.)
    """
    gpu = {"k": torch.arange(NUM_BLOCKS, dtype=torch.int32).unsqueeze(1).repeat(1, 4)}
    cpu = {"k": torch.zeros((NUM_BLOCKS, 4), dtype=torch.int32)}
    backend = TorchCopyBackend()
    backend.init(gpu, cpu, torch.device("cpu"))
    mode = _ChunkOomMode(max_blocks=0)

    events: list[tuple[int, Any]] = []
    backend.launch_copy(
        [1],
        [0],
        True,
        0,
        events,
        wait_event=_ArmModeOnCopyThreadGeneric(mode),  # type: ignore[arg-type]
    )
    with pytest.raises(RuntimeError, match="copy failed"):
        events[0][1].synchronize()
    assert backend._chunk_blocks == 1
    assert backend._error is not None
    assert events[0][1].is_sticky

    # Sticky even with the fault cleared: launches refuse outright.
    mode.enabled = False
    with pytest.raises(RuntimeError, match="copy thread failed"):
        backend.launch_copy([2], [1], True, 1, events)
    with pytest.raises(RuntimeError, match="copy thread failed"):
        backend.shutdown()


def test_stream_event_record_failure_is_sticky(monkeypatch):
    """A deferred device error from stream_event.record() must not hang.

    The copy lands, then creating/recording the gating stream event
    raises (a deferred device error surfaces at record()). That
    failure sits outside the copy-range try on the copy thread:
    unguarded, the thread dies with the pending handle never
    completed and queued loads hang forever. It must instead route
    through the sticky path -- the handle completes with the error
    and the backend refuses further launches.
    """
    gpu = {"k": torch.arange(NUM_BLOCKS, dtype=torch.int32).unsqueeze(1).repeat(1, 4)}
    cpu = {"k": torch.zeros((NUM_BLOCKS, 4), dtype=torch.int32)}
    backend = TorchCopyBackend()
    backend.init(gpu, cpu, torch.device("cpu"))

    monkeypatch.setattr(torch, "Event", _RecordFailingEvent)
    # The stream-event block only runs for a non-CPU/meta destination,
    # which CPU-only test tensors never are. Swap the destination
    # caches for a fake-device stand-in after the real copy lands
    # (wrapping _copy_range), so the event creation is reached with
    # the copy itself already successful.
    orig_copy_range = backend._copy_range

    def copy_then_fake_dst(src_blocks, dst_blocks, is_store):
        result = orig_copy_range(src_blocks, dst_blocks, is_store)
        backend._gpu_caches = {
            "k": types.SimpleNamespace(device=torch.device("cuda", 0))
        }
        return result

    backend._copy_range = copy_then_fake_dst  # type: ignore[method-assign]

    events: list[tuple[int, Any]] = []
    backend.launch_copy([1], [2], False, 0, events)
    pending = events[0][1]
    # Bounded poll: on the broken code the thread dies and pending
    # never completes, which must fail here instead of hanging.
    deadline = time.monotonic() + 10.0
    while not pending.is_done and time.monotonic() < deadline:
        time.sleep(0.001)
    assert pending.is_done, "pending never completed after record() failure"
    assert pending.is_sticky
    assert backend._error is not None
    assert "device error on record" in str(backend._error)
    assert pending.dropped_src_blocks == {1}
    assert pending.dropped_dst_blocks == {2}
    with pytest.raises(RuntimeError, match="copy failed") as excinfo:
        pending.synchronize()
    assert "device error on record" in str(excinfo.value.__cause__)

    # Sticky semantics: following launches refuse outright.
    with pytest.raises(RuntimeError, match="copy thread failed"):
        backend.launch_copy([2], [1], False, 1, events)
    with pytest.raises(RuntimeError, match="copy thread failed"):
        backend.shutdown()


def _worker_with_backend(worker_mod, gpu, cpu):
    backend = TorchCopyBackend()
    backend.init(gpu, cpu, torch.device("cpu"))
    worker = _stub_worker(worker_mod)
    worker._backend = backend
    return worker, backend


def test_failed_load_reports_request_in_finished_and_failed(monkeypatch):
    """A partial load surfaces its request in both finished and failed.

    One bad CPU block among good ones: bisection lands the good
    blocks byte-exact, drops only the bad one, and the owning request
    appears in both sets -- the backend stays alive, so a following
    good load completes with no failure reported.
    """
    worker_mod = _patch_platform(monkeypatch, is_cuda_alike=False)
    gpu = {"k": torch.full((NUM_BLOCKS, 4), -1, dtype=torch.int32)}
    cpu = {"k": torch.arange(NUM_BLOCKS, dtype=torch.int32).unsqueeze(1).repeat(1, 4)}
    worker, backend = _worker_with_backend(worker_mod, gpu, cpu)
    _make_blocks_failing(backend, bad_blocks={99})

    from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadMetadata

    worker.bind_connector_metadata(
        SimpleCPUOffloadMetadata(
            load_event=0,
            load_cpu_blocks=[0, 99, 1],
            load_gpu_blocks=[0, 1, 2],
            load_event_to_reqs={0: ["req-1"]},
        )
    )
    worker.start_load_kv()
    pending = worker._load_events[0][1]

    results = _poll_transfer_results(worker, "req-1")
    assert results.finished_recving == {"req-1"}
    assert results.failed_recving == {"req-1"}
    assert pending.dropped_dst_blocks == {1}
    assert pending.dropped_src_blocks == {99}
    assert torch.equal(gpu["k"][0], cpu["k"][0])
    assert (gpu["k"][1] == -1).all()
    assert torch.equal(gpu["k"][2], cpu["k"][1])

    # The dropped CPU source is buffered for scheduler-side eviction.
    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.dropped_load_cpu_blocks == {99}

    # The backend survived: a following good load completes cleanly.
    worker.bind_connector_metadata(
        SimpleCPUOffloadMetadata(
            load_event=1,
            load_cpu_blocks=[3],
            load_gpu_blocks=[1],
            load_event_to_reqs={1: ["req-2"]},
        )
    )
    worker.start_load_kv()
    results = _poll_transfer_results(worker, "req-2")
    assert results.finished_recving == {"req-2"}
    assert results.failed_recving == set()
    assert torch.equal(gpu["k"][1], cpu["k"][3])
    backend.shutdown()


def test_single_bad_block_load_is_per_transfer_failure(monkeypatch):
    """A one-block load that drops fails its request, backend alive.

    The whole transfer is the single bad block: non-OOM all-dropped
    at size 1 completes the event with error (not sticky), the
    request lands in both finished_recving and failed_recving, the
    dropped CPU source is buffered for eviction, and the next good
    load succeeds.
    """
    worker_mod = _patch_platform(monkeypatch, is_cuda_alike=False)
    gpu = {"k": torch.full((NUM_BLOCKS, 4), -1, dtype=torch.int32)}
    cpu = {"k": torch.arange(NUM_BLOCKS, dtype=torch.int32).unsqueeze(1).repeat(1, 4)}
    worker, backend = _worker_with_backend(worker_mod, gpu, cpu)
    _make_blocks_failing(backend, bad_blocks={99})

    from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadMetadata

    worker.bind_connector_metadata(
        SimpleCPUOffloadMetadata(
            load_event=0,
            load_cpu_blocks=[99],
            load_gpu_blocks=[0],
            load_event_to_reqs={0: ["req-single-bad"]},
        )
    )
    worker.start_load_kv()
    pending = worker._load_events[0][1]

    results = _poll_transfer_results(worker, "req-single-bad")
    assert results.finished_recving == {"req-single-bad"}
    assert results.failed_recving == {"req-single-bad"}
    assert pending.error is not None
    assert not pending.is_sticky
    assert pending.dropped_dst_blocks == {0}
    assert pending.dropped_src_blocks == {99}
    assert (gpu["k"][0] == -1).all()
    assert backend._error is None

    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.dropped_load_cpu_blocks == {99}

    # The backend survived: the next launch works.
    worker.bind_connector_metadata(
        SimpleCPUOffloadMetadata(
            load_event=1,
            load_cpu_blocks=[3],
            load_gpu_blocks=[1],
            load_event_to_reqs={1: ["req-next"]},
        )
    )
    worker.start_load_kv()
    results = _poll_transfer_results(worker, "req-next")
    assert results.finished_recving == {"req-next"}
    assert results.failed_recving == set()
    assert torch.equal(gpu["k"][1], cpu["k"][3])
    backend.shutdown()


def test_failed_store_releases_blocks_without_registering_them(monkeypatch):
    """Partial store: any dropped block fails the whole event.

    Bisection lands the good blocks in the CPU cache, but the store
    is all-or-nothing: the event reports failed, and the manager
    releases every ref without registering any CPU block.
    """
    worker_mod = _patch_platform(monkeypatch, is_cuda_alike=False)
    gpu = {"k": torch.arange(NUM_BLOCKS, dtype=torch.int32).unsqueeze(1).repeat(1, 4)}
    cpu = {"k": torch.zeros((NUM_BLOCKS, 4), dtype=torch.int32)}
    worker, backend = _worker_with_backend(worker_mod, gpu, cpu)
    _make_blocks_failing(backend, bad_blocks={99})

    worker._pending_store_event_indices.add(5)
    backend.launch_copy([1, 99, 2], [0, 1, 2], True, 5, worker._store_events)
    pending = worker._store_events[0][1]

    deadline = time.monotonic() + 30.0
    meta = worker.build_connector_worker_meta()
    while meta is None:
        assert time.monotonic() < deadline, "failed store never reported"
        time.sleep(0.001)
        meta = worker.build_connector_worker_meta()
    assert meta.completed_store_events == {}
    assert meta.failed_store_events == {5: 1}
    # The good blocks did land physically; the event still fails whole.
    assert pending.dropped_dst_blocks == {1}
    assert pending.dropped_src_blocks == {99}
    assert torch.equal(cpu["k"][0], gpu["k"][1])
    assert torch.equal(cpu["k"][2], gpu["k"][2])
    assert (cpu["k"][1] == 0).all()
    backend.shutdown()

    # Manager side: the failure report releases refs and never inserts
    # the CPU block hash into the prefix cache.
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.simple_kv_offload.manager import (
        SimpleCPUOffloadScheduler,
        TransferMeta,
    )
    from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadWorkerMetadata

    manager = object.__new__(SimpleCPUOffloadScheduler)
    manager._expected_worker_count = 1
    manager._store_event_pending_counts = {}
    manager._failed_store_event_pending_counts = {}
    manager._store_event_to_blocks = {
        5: TransferMeta(gpu_block_ids=[10], cpu_block_ids=[3])
    }
    manager._abandoned_store_event_to_blocks = {}
    manager._lazy_mode = False
    manager._in_flight_store_gpu_blocks = {10}
    manager._store_event_to_reqs = {5: ["req-9"]}
    manager._pending_finished_stores = {}
    manager._reqs_to_store = {
        "req-9": types.SimpleNamespace(
            store_events={5}, finished=False, request=MagicMock()
        )
    }
    cpu_pool = MagicMock()
    cpu_pool.blocks = {3: "cpu-block-3"}
    manager.cpu_block_pool = cpu_pool
    gpu_manager = MagicMock()
    manager._kv_cache_manager = gpu_manager

    manager.update_connector_output(
        KVConnectorOutput(
            finished_recving=set(),
            kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata(
                completed_store_events={}, failed_store_events={5: 1}
            ),
        )
    )

    cpu_pool.free_blocks.assert_called_once()
    assert list(cpu_pool.free_blocks.call_args.args[0]) == ["cpu-block-3"]
    gpu_manager.free_block_ids.assert_called_once_with([10])
    cpu_pool._insert_block_hash.assert_not_called()
    assert 5 not in manager._store_event_to_blocks
    assert manager._reqs_to_store["req-9"].store_events == set()


def test_poll_race_per_transfer_error_is_recorded_not_raised(monkeypatch):
    """An error landing inside query() is recorded, not raised by poll.

    The copy thread finishes the event with a per-transfer error
    between the worker's error pre-check and its query() call: poll
    returns the high-water mark, pops the event, reports the request
    in both finished_recving and failed_recving, buffers the dropped
    CPU source, and the backend stays alive for the next load.
    """
    worker_mod = _patch_platform(monkeypatch, is_cuda_alike=False)
    gpu = {"k": torch.full((NUM_BLOCKS, 4), -1, dtype=torch.int32)}
    cpu = {"k": torch.arange(NUM_BLOCKS, dtype=torch.int32).unsqueeze(1).repeat(1, 4)}
    worker, backend = _worker_with_backend(worker_mod, gpu, cpu)

    racing = _RacingPendingCopyEvent(
        RuntimeError("simulated per-transfer copy failure"),
        dropped_src_blocks=(99,),
        dropped_dst_blocks=(0,),
    )
    worker._load_events = [(0, racing)]
    worker._pending_load_event_indices = {0}
    worker._load_event_to_reqs = {0: ["req-race"]}

    hwm = worker._poll_stream_events(is_store=False)
    assert hwm == 0
    assert worker._load_hwm == 0
    assert worker._load_events == []
    assert worker._failed_load_event_indices == {0}
    assert worker._dropped_load_cpu_blocks == {99}

    results = worker.get_transfer_results(set())
    assert results.finished_recving == {"req-race"}
    assert results.failed_recving == {"req-race"}

    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.dropped_load_cpu_blocks == {99}

    # The backend survived: a following good load completes cleanly.
    from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadMetadata

    worker.bind_connector_metadata(
        SimpleCPUOffloadMetadata(
            load_event=1,
            load_cpu_blocks=[3],
            load_gpu_blocks=[1],
            load_event_to_reqs={1: ["req-next"]},
        )
    )
    worker.start_load_kv()
    results = _poll_transfer_results(worker, "req-next")
    assert results.finished_recving == {"req-next"}
    assert results.failed_recving == set()
    assert torch.equal(gpu["k"][1], cpu["k"][3])
    backend.shutdown()


def test_poll_race_sticky_error_raises_chained(monkeypatch):
    """An error landing inside query() still raises when sticky.

    The copy thread finishes the event with a sticky error between
    the worker's error pre-check and its query() call: poll raises
    RuntimeError chained from the stored error, and records nothing,
    exactly like the pre-check branch.
    """
    worker_mod = _patch_platform(monkeypatch, is_cuda_alike=False)
    worker = _stub_worker(worker_mod)
    sticky_error = RuntimeError("simulated sticky copy failure")
    racing = _RacingPendingCopyEvent(sticky_error, sticky=True)
    worker._load_events = [(3, racing)]

    with pytest.raises(RuntimeError, match="TorchCopyBackend copy failed") as excinfo:
        worker._poll_stream_events(is_store=False)
    assert excinfo.value.__cause__ is sticky_error
    assert worker._load_events == [(3, racing)]
    assert worker._load_hwm == -1
    assert worker._failed_load_event_indices == set()
