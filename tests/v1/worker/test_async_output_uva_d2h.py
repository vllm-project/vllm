# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for UVA SM-write small D2H copies in `vllm.v1.worker.gpu.async_utils`."""

import contextlib
import dataclasses
import gc
import threading
import time

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.inflight_d2h import (
    begin_inflight_d2h,
    has_inflight_d2h,
    register_inflight_d2h,
)
from vllm.utils.platform_utils import is_uva_available
from vllm.v1.kv_offload.cpu.engines.torch import TorchCopyStream
from vllm.v1.kv_offload.cpu.platforms.cuda import CudaRuntime
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.simple_kv_offload import copy_backend as copy_backend_mod
from vllm.v1.simple_kv_offload.copy_backend import DmaCopyBackend
from vllm.v1.worker.gpu import async_utils
from vllm.v1.worker.gpu.async_utils import (
    AsyncOutput,
    async_copy_to_np,
    stream,
)
from vllm.v1.worker.gpu.sample.output import SamplerOutput

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda() and is_uva_available()),
    reason="Requires CUDA device with UVA support",
)


@contextlib.contextmanager
def _active_d2h():
    """Simulate an in-flight bulk D2H offload for the duration of a test."""
    handle = begin_inflight_d2h()
    try:
        yield
    finally:
        handle.mark_done()
        has_inflight_d2h()


def _lease_slot(arr: np.ndarray):
    cur = arr.base
    while isinstance(cur, np.ndarray):
        cur = cur.base
    return getattr(cur, "_slot", None)


def _make_sampler_output(
    sampled: torch.Tensor,
    num_sampled: torch.Tensor,
) -> SamplerOutput:
    fields = {f.name for f in dataclasses.fields(SamplerOutput)}
    kw: dict = {name: None for name in fields}
    kw["sampled_token_ids"] = sampled
    if "num_sampled" in fields:
        kw["num_sampled"] = num_sampled
    if "num_rejected" in fields:
        kw["num_rejected"] = torch.zeros_like(num_sampled)
    return SamplerOutput(**kw)


def test_async_copy_to_np_idle_stays_on_standard_path():
    """Without an in-flight D2H offload, async_copy_to_np skips the UVA pool."""
    torch.accelerator.synchronize()
    assert not has_inflight_d2h()
    dev_idx = torch.accelerator.current_device_index()
    pool = async_utils._UVA_D2H_POOLS.get((dev_idx, async_utils._UVA_D2H_SMALL_BUCKET))
    before_alloc = pool._allocated if pool is not None else 0

    t = torch.arange(32, dtype=torch.int64, device="cuda").reshape(32, 1)
    out = async_copy_to_np(t)
    torch.accelerator.synchronize()
    assert out.tolist() == [[i] for i in range(32)]
    assert _lease_slot(out) is None

    pool_after = async_utils._UVA_D2H_POOLS.get(
        (dev_idx, async_utils._UVA_D2H_SMALL_BUCKET)
    )
    after_alloc = pool_after._allocated if pool_after is not None else 0
    assert after_alloc == before_alloc


def test_async_copy_to_np_uva_dtypes_shapes_and_fallbacks():
    dev = torch.device("cuda")
    cases = [
        torch.tensor(True, dtype=torch.bool, device=dev),
        torch.tensor(False, dtype=torch.bool, device=dev),
        torch.tensor([-128, 0, 127], dtype=torch.int8, device=dev),
        torch.tensor([0, 42, 255], dtype=torch.uint8, device=dev),
        torch.arange(11, dtype=torch.int16, device=dev)[1:],  # 2-byte offset
        torch.arange(7, dtype=torch.int32, device=dev),  # odd element count
        torch.arange(10, dtype=torch.int32, device=dev)[1:],  # 4-byte offset
        torch.arange(64, dtype=torch.int64, device=dev).reshape(8, 8),
        torch.arange(64, dtype=torch.int64, device=dev).reshape(8, 8).T,  # non-contig
        torch.tensor([1.5, -0.0, float("inf")], dtype=torch.float16, device=dev),
        torch.tensor([0.0, -0.0, float("nan"), 3.25], dtype=torch.float32, device=dev),
        # Singleton slices with non-unit stride (pass is_contiguous())
        torch.tensor([[1.25, 2.5]], dtype=torch.float32, device=dev)[:, 0],
        torch.tensor([[1.25, 2.5]], dtype=torch.float32, device=dev)[:, 1],
        torch.tensor([[1.5, 2.5], [3.5, 4.5]], dtype=torch.float16, device=dev)[:1, :1],
        torch.tensor([1e-100, -1e100, 42.125], dtype=torch.float64, device=dev),
        torch.empty((0, 4), dtype=torch.int32, device=dev),  # empty
        torch.arange(20_000, dtype=torch.int64, device=dev),  # > 64 KiB DMA fallback
    ]
    with _active_d2h():
        for tensor in cases:
            got = async_copy_to_np(tensor)
            torch.accelerator.synchronize()
            exp = tensor.cpu().contiguous().numpy()
            assert type(got) is np.ndarray
            assert got.shape == exp.shape
            assert got.dtype == exp.dtype
            assert np.array_equal(
                got.reshape(-1).view(np.uint8), exp.reshape(-1).view(np.uint8)
            )


def test_async_copy_to_np_uva_lease_tracks_views_and_non_aliasing():
    buf = torch.arange(16, dtype=torch.int64, device="cuda").reshape(4, 4)
    dev_idx = torch.accelerator.current_device_index()
    with _active_d2h():
        arr1 = async_copy_to_np(buf)
        pool = async_utils._UVA_D2H_POOLS[(dev_idx, async_utils._UVA_D2H_SMALL_BUCKET)]
        slot1 = _lease_slot(arr1)
        assert slot1 is not None
        # Keep only a row slice alive (mirrors spec_decode/utils.py per-req rows).
        row2 = arr1[2]
        del arr1
        gc.collect()
        assert slot1 not in pool._free

        # Overwrite source GPU buffer and issue another copy while `row2` is still live.
        buf.fill_(999)
        arr2 = async_copy_to_np(buf)
        slot2 = _lease_slot(arr2)
        assert slot2 is not None and slot2 is not slot1
        torch.accelerator.synchronize()

        assert row2.tolist() == [8, 9, 10, 11]
        assert arr2[2].tolist() == [999, 999, 999, 999]
        assert slot1 not in pool._free

        # Once all views drop, slots return to the pool without unbounded growth.
        before = pool._allocated
        del row2
        gc.collect()
        assert slot1 in pool._free
        del arr2
        gc.collect()
        assert slot2 in pool._free
        for i in range(64):
            buf.fill_(i)
            snap = async_copy_to_np(buf)
            torch.accelerator.synchronize()
            assert snap[0, 0] == i
            del snap
        assert pool._allocated == before


def test_async_copy_to_np_uva_falls_back_when_uva_unavailable(monkeypatch):
    def fail_if_called(*args, **kwargs):
        raise AssertionError("_try_uva_sm_copy_to_np should not be called without UVA")

    monkeypatch.setattr(async_utils, "is_uva_available", lambda: False)
    monkeypatch.setattr(async_utils, "_try_uva_sm_copy_to_np", fail_if_called)
    tensor = torch.tensor([[10, 20], [30, 40]], dtype=torch.int64, device="cuda")
    with _active_d2h():
        got = async_copy_to_np(tensor)
    torch.accelerator.synchronize()
    assert got.tolist() == [[10, 20], [30, 40]]
    assert _lease_slot(got) is None


def test_inflight_d2h_concurrent_register_and_drain():
    """Concurrent producer registration and runner draining must never raise."""
    errors: list[BaseException] = []
    stop = threading.Event()

    def producer() -> None:
        try:
            for _ in range(2000):
                handle = begin_inflight_d2h()
                handle.mark_done()
                register_inflight_d2h(lambda: True)
        except BaseException as exc:
            errors.append(exc)
        finally:
            stop.set()

    t = threading.Thread(target=producer)
    t.start()
    try:
        while not stop.is_set():
            has_inflight_d2h()
    finally:
        t.join(timeout=10.0)

    assert not errors, f"Concurrent inflight_d2h error: {errors!r}"
    assert not has_inflight_d2h()


def test_dma_copy_backend_marks_store_pending_before_copy(monkeypatch):
    """DmaCopyBackend marks stores pending before `copy_blocks` and switches to
    `event.query` once the store event is recorded."""
    gpu = {"k": torch.ones((4, 4096), dtype=torch.int8, device="cuda")}
    cpu = {"k": torch.zeros((4, 4096), dtype=torch.int8, device="cpu", pin_memory=True)}
    backend = DmaCopyBackend()
    backend.init(
        gpu,
        cpu,
        gpu["k"].device,
        torch.cuda.Stream(),
        torch.cuda.Stream(),
    )

    entered = threading.Event()
    release = threading.Event()
    orig_copy_blocks = copy_backend_mod.copy_blocks

    def gated_copy_blocks(src_blocks, dst_blocks, params):
        entered.set()
        assert release.wait(timeout=5.0), "Timed out waiting to release copy_blocks"
        orig_copy_blocks(src_blocks, dst_blocks, params)

    monkeypatch.setattr(copy_backend_mod, "copy_blocks", gated_copy_blocks)
    events: list[tuple[int, torch.Event]] = []
    try:
        torch.accelerator.synchronize()
        assert not has_inflight_d2h()

        backend.launch_copy(
            [0, 1], [0, 1], is_store=True, event_idx=0, events_list=events
        )
        # Already marked in-flight immediately after launch_copy(), before
        # copy_blocks completes or records its CUDA event.
        assert has_inflight_d2h()
        assert entered.wait(timeout=5.0), (
            "Background _copy_loop did not enter copy_blocks"
        )
        assert not events
        assert has_inflight_d2h()

        release.set()
        deadline = time.monotonic() + 5.0
        while not events and time.monotonic() < deadline:
            time.sleep(0.0005)
        assert events, "Store completion event was not published"
        events[0][1].synchronize()
        assert not has_inflight_d2h()
        assert torch.equal(cpu["k"][:2], gpu["k"][:2].cpu())
    finally:
        release.set()
        backend.shutdown()


def test_async_copy_to_np_bypasses_d2h_copy_engine_hol(monkeypatch):
    """Verify small control-plane D2H (including the EP fault flag) overtakes
    an in-flight bulk D2H DMA submitted through `CudaRuntime` D2H copy engine."""
    dev = torch.device("cuda")
    fault_flag = torch.zeros((), dtype=torch.bool, device=dev)

    class _FakeEpManager:
        def query_fault(self) -> torch.Tensor:
            return fault_flag

        def query_active_mask(self) -> torch.Tensor:
            return torch.zeros(1, dtype=torch.int32, device=dev)

    monkeypatch.setattr(async_utils, "get_ep_all2all_manager", lambda: _FakeEpManager())
    main_stream = torch.accelerator.current_stream()
    copy_stream = torch.Stream(dev)

    # 256 MiB backing buffers copied twice in a single atomic 512 MiB batch
    # through CudaRuntime D2H copy engine (no manual register_inflight_d2h).
    page_bytes = 256 * 1024
    num_pages = 1024
    bulk_bytes = num_pages * page_bytes
    gpu_bulk = torch.empty(bulk_bytes, dtype=torch.int8, device=dev)
    cpu_bulk = torch.empty(bulk_bytes, dtype=torch.int8, device="cpu", pin_memory=True)

    engine = CudaRuntime().create_copy_engine(
        device_to_cpu=True,
        host_memory_is_pinned=True,
        page_sizes=(page_bytes,),
    )
    offload_stream = engine.new_stream()

    n_ops = num_pages * 2
    batch = engine.new_batch(n_ops)
    page_offsets = np.tile(np.arange(num_pages, dtype=np.uint64) * page_bytes, 2)
    batch.src_ptrs[:] = np.uint64(gpu_bulk.data_ptr()) + page_offsets
    batch.dst_ptrs[:] = np.uint64(cpu_bulk.data_ptr()) + page_offsets
    batch.sizes[:] = page_bytes

    sampled = torch.arange(32, dtype=torch.int64, device=dev).reshape(32, 1)
    num_sampled = torch.ones(32, dtype=torch.int32, device=dev)

    # Warm up both paths so driver/pool initialization does not skew ordering.
    offload_stream.submit(batch, 1)
    offload_stream.synchronize()
    with _active_d2h():
        warm = AsyncOutput(
            ModelRunnerOutput(req_ids=[f"r{i}" for i in range(32)]),
            _make_sampler_output(sampled, num_sampled),
            num_sampled,
            main_stream=main_stream,
            copy_stream=copy_stream,
            check_ep_fault=True,
            pending_aux_output=None,
        )
        warm.get_output()
    torch.accelerator.synchronize()
    assert not has_inflight_d2h()

    assert isinstance(offload_stream, TorchCopyStream)
    readback_done = torch.Event(enable_timing=True)

    # Submit the 512 MiB D2H offload through CudaRuntime -> _swap_blocks_batch_d2h.
    offload_stream.submit(batch, n_ops)
    out = AsyncOutput(
        ModelRunnerOutput(req_ids=[f"r{i}" for i in range(32)]),
        _make_sampler_output(sampled, num_sampled),
        num_sampled,
        main_stream=main_stream,
        copy_stream=copy_stream,
        check_ep_fault=True,
        pending_aux_output=None,
    )
    readback_done.record(copy_stream)
    result = out.get_output()
    readback_done.synchronize()
    offload_stream.synchronize()

    # Compare GPU completion timestamps directly rather than polling on the host
    # so host descheduling after `copy_event` cannot mask an overtake: positive
    # elapsed time means `readback_done` completed before `offload_stream._end`.
    overtake_margin_ms = readback_done.elapsed_time(offload_stream._end)

    # Once the offload completes, the in-flight tracker drains back to idle.
    assert not has_inflight_d2h()
    assert out._has_fault is not None and _lease_slot(out._has_fault) is not None
    assert result.sampled_token_ids == [[i] for i in range(32)]
    assert overtake_margin_ms > 0.0, (
        "AsyncOutput D2H stalled behind the in-flight bulk D2H Copy Engine transfer "
        f"(readback_done -> offload_end = {overtake_margin_ms:.3f} ms)"
    )


def test_async_output_uva_multi_step_stress():
    dev = torch.device("cuda")
    main_stream = torch.accelerator.current_stream()
    copy_stream = torch.Stream(dev)
    sampled = torch.empty((16, 1), dtype=torch.int64, device=dev)
    num_sampled = torch.ones(16, dtype=torch.int32, device=dev)
    req_ids = [f"r{i}" for i in range(16)]

    pending: list[tuple[int, AsyncOutput]] = []
    with _active_d2h():
        for step in range(200):
            sampled.fill_(step)
            out = AsyncOutput(
                ModelRunnerOutput(req_ids=req_ids),
                _make_sampler_output(sampled.clone(), num_sampled),
                num_sampled,
                main_stream=main_stream,
                copy_stream=copy_stream,
                check_ep_fault=False,
                pending_aux_output=None,
            )
            pending.append((step, out))
            if len(pending) >= 3:
                expected, oldest = pending.pop(0)
                res = oldest.get_output()
                assert res.sampled_token_ids == [[expected]] * 16

        for expected, oldest in pending:
            res = oldest.get_output()
            assert res.sampled_token_ids == [[expected]] * 16
    torch.accelerator.synchronize()


def test_async_copy_to_np_uva_pool_cap_waits_on_stream_without_host_sync(monkeypatch):
    """At pool cap, reusing an unretired freed slot orders via stream
    `wait_event` instead of blocking the host with `ready_event.synchronize()`."""

    class _PendingEvent(torch.Event):
        def __new__(cls):
            return super().__new__(cls, blocking=False)

        def __init__(self) -> None:
            self.force_pending = False
            self.query_calls = 0

        def query(self) -> bool:
            self.query_calls += 1
            if self.force_pending:
                return False
            return super().query()

        def synchronize(self) -> None:
            raise AssertionError("ready_event.synchronize() must not be called")

    dev = torch.device("cuda")
    dev_idx = torch.accelerator.current_device_index()
    main_stream = torch.accelerator.current_stream()
    slow_stream = torch.Stream(dev)
    fast_stream = torch.Stream(dev)

    # Fresh isolated pool capped at 2 slots.
    monkeypatch.setattr(async_utils, "_UVA_D2H_MAX_SLOTS_PER_BUCKET", 2)
    monkeypatch.setattr(async_utils, "_UVA_D2H_POOLS", {})
    monkeypatch.setattr(async_utils, "_DEFAULT_4K_DEV_IDX", None)
    monkeypatch.setattr(async_utils, "_DEFAULT_4K_POOL", None)

    mat = torch.randn(2048, 2048, dtype=torch.float16, device=dev)
    t0 = torch.full((8,), 10, dtype=torch.int64, device=dev)
    t1 = torch.full((8,), 111, dtype=torch.int64, device=dev)
    t2 = torch.full((8,), 222, dtype=torch.int64, device=dev)
    torch.accelerator.synchronize()

    with _active_d2h():
        # Slot 0 stays leased for the duration of the test.
        arr0 = async_copy_to_np(t0)

        # Slot 1 is written on `slow_stream`, then released immediately.
        pending_event = _PendingEvent()
        with stream(slow_stream, main_stream):
            y = mat
            for _ in range(4):
                y = y @ mat
            arr1 = async_copy_to_np(t1)
            pending_event.record(slow_stream)
        arr1_addr = arr1.ctypes.data
        del arr1

        # Deterministically force slot 1 to appear unretired regardless of host
        # scheduling, and spy on `wait_event` on the current stream.
        pool = async_utils._get_uva_d2h_pool(dev_idx, t1.nbytes)
        assert len(pool._free) == 1
        slot1 = pool._free[0]
        assert slot1.data_ptr == arr1_addr
        pending_event.force_pending = True
        slot1.ready_event = pending_event

        waited_events: list[tuple[torch.Stream, torch.Event]] = []
        orig_current_stream = torch.accelerator.current_stream

        class _StreamSpy:
            def __init__(self, inner: torch.Stream) -> None:
                self._inner = inner

            def wait_event(self, event: torch.Event) -> None:
                waited_events.append((self._inner, event))
                self._inner.wait_event(event)

            def __getattr__(self, name: str):
                return getattr(self._inner, name)

        # Pool is now at cap (2) with slot 0 leased and slot 1 forced pending.
        # Acquiring on `fast_stream` must not call `synchronize()`, must call
        # `fast_stream.wait_event(slot1.ready_event)`, and must reuse slot 1.
        with stream(fast_stream, main_stream), monkeypatch.context() as mp:
            mp.setattr(
                torch.accelerator,
                "current_stream",
                lambda device=None: _StreamSpy(orig_current_stream(device)),
            )
            arr2 = async_copy_to_np(t2)

        torch.accelerator.synchronize()
        assert pending_event.query_calls >= 1
        assert len(waited_events) == 1
        assert waited_events[0][0] == fast_stream
        assert waited_events[0][1] is pending_event
        assert arr2.ctypes.data == arr1_addr, (
            "Expected pool-cap reuse of slot 1 rather than DMA fallback"
        )
        assert arr0.tolist() == [10] * 8
        assert arr2.tolist() == [222] * 8


def test_dma_copy_backend_releases_queued_store_handles_on_error(monkeypatch):
    """If a load fails with a store queued behind it, `_copy_loop` releases
    the queued store handle on exit so the global tracker drains cleanly."""
    gpu = {"k": torch.ones((4, 4096), dtype=torch.int8, device="cuda")}
    cpu = {"k": torch.zeros((4, 4096), dtype=torch.int8, device="cpu", pin_memory=True)}
    backend = DmaCopyBackend()
    backend.init(
        gpu,
        cpu,
        gpu["k"].device,
        torch.cuda.Stream(),
        torch.cuda.Stream(),
    )

    entered_load = threading.Event()
    release_load = threading.Event()

    def failing_load(src_blocks, dst_blocks, params):
        entered_load.set()
        assert release_load.wait(timeout=5.0)
        raise RuntimeError("simulated load failure")

    thread_errors: list[BaseException | None] = []
    monkeypatch.setattr(
        threading, "excepthook", lambda args: thread_errors.append(args.exc_value)
    )
    monkeypatch.setattr(copy_backend_mod, "copy_blocks", failing_load)
    events: list[tuple[int, torch.Event]] = []
    try:
        torch.accelerator.synchronize()
        assert not has_inflight_d2h()

        # Enqueue a failing load, wait until _copy_loop is inside it, then
        # queue a store behind it before releasing the failure.
        backend.launch_copy([0], [0], is_store=False, event_idx=0, events_list=events)
        assert entered_load.wait(timeout=5.0)
        backend.launch_copy([1], [1], is_store=True, event_idx=1, events_list=events)
        assert has_inflight_d2h()

        release_load.set()
        assert backend._thread is not None
        backend._thread.join(timeout=5.0)
        assert not backend._thread.is_alive()
        assert len(thread_errors) == 1 and isinstance(thread_errors[0], RuntimeError)
        assert not has_inflight_d2h()

        # Submitting a store after the worker has closed the queue must not
        # register a stuck handle before shutdown().
        backend.launch_copy([2], [2], is_store=True, event_idx=2, events_list=events)
        assert not has_inflight_d2h()
    finally:
        release_load.set()
        backend.shutdown()


def test_dma_copy_backend_releases_queued_store_handles_on_set_device_error(
    monkeypatch,
):
    """If `set_device()` fails on the worker thread after a store is queued,
    `_copy_loop` closes the queue and drains the pending handle on exit."""
    gpu = {"k": torch.ones((4, 4096), dtype=torch.int8, device="cuda")}
    cpu = {"k": torch.zeros((4, 4096), dtype=torch.int8, device="cpu", pin_memory=True)}
    backend = DmaCopyBackend()

    main_tid = threading.get_ident()
    entered_set_device = threading.Event()
    release_set_device = threading.Event()
    orig_set_device = copy_backend_mod.current_platform.set_device

    def failing_set_device(device):
        if threading.get_ident() == main_tid:
            return orig_set_device(device)
        entered_set_device.set()
        assert release_set_device.wait(timeout=5.0)
        raise RuntimeError("simulated set_device failure")

    thread_errors: list[BaseException | None] = []
    monkeypatch.setattr(
        threading, "excepthook", lambda args: thread_errors.append(args.exc_value)
    )
    monkeypatch.setattr(
        copy_backend_mod.current_platform, "set_device", failing_set_device
    )

    events: list[tuple[int, torch.Event]] = []
    try:
        torch.accelerator.synchronize()
        assert not has_inflight_d2h()

        backend.init(
            gpu,
            cpu,
            gpu["k"].device,
            torch.cuda.Stream(),
            torch.cuda.Stream(),
        )
        assert entered_set_device.wait(timeout=5.0)

        # Queue a store while worker thread is blocked in set_device().
        backend.launch_copy([0], [0], is_store=True, event_idx=0, events_list=events)
        assert has_inflight_d2h()

        release_set_device.set()
        assert backend._thread is not None
        backend._thread.join(timeout=5.0)
        assert not backend._thread.is_alive()
        assert len(thread_errors) == 1 and isinstance(thread_errors[0], RuntimeError)
        assert not has_inflight_d2h()

        # Queue is now closed; subsequent stores must not leave a stuck handle.
        backend.launch_copy([1], [1], is_store=True, event_idx=1, events_list=events)
        assert not has_inflight_d2h()
    finally:
        release_set_device.set()
        backend.shutdown()


def test_async_copy_to_np_uva_checks_capture_on_tensor_device(monkeypatch):
    """Stream capture must be checked with `x.device` current so a tensor on a
    capturing device never writes into a reusable UVA pool slot when another
    device is currently selected."""
    tensor = torch.tensor([1, 2, 3, 4], dtype=torch.int64, device="cuda")
    tensor_dev = tensor.device.index
    assert tensor_dev is not None
    other_dev = tensor_dev + 1

    active_dev = other_dev
    checked_devices: list[int] = []

    @contextlib.contextmanager
    def fake_device_index(dev_idx: int):
        nonlocal active_dev
        prev = active_dev
        active_dev = dev_idx
        try:
            yield
        finally:
            active_dev = prev

    def fake_is_capturing() -> bool:
        checked_devices.append(active_dev)
        return active_dev == tensor_dev

    def fail_if_pool_used(*args, **kwargs):
        raise AssertionError(
            "UVA pool must not be used when tensor device is capturing"
        )

    with monkeypatch.context() as mp, _active_d2h():
        mp.setattr(torch.accelerator, "current_device_index", lambda: active_dev)
        mp.setattr(torch.accelerator, "device_index", fake_device_index)
        mp.setattr(torch.cuda, "is_current_stream_capturing", fake_is_capturing)
        mp.setattr(async_utils, "_get_uva_d2h_pool", fail_if_pool_used)
        got = async_copy_to_np(tensor)
    torch.accelerator.synchronize()

    assert checked_devices == [tensor_dev]
    assert active_dev == other_dev
    assert got.tolist() == [1, 2, 3, 4]
    assert _lease_slot(got) is None
