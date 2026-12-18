# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Level Zero's allocation reuse cache holds freed USM allocations for up to
~10 s, so free-memory readings taken right after empty_cache() still count them
as used. No XPU device is needed: the delayed release is simulated with an
injected clock and free-memory reader."""

import contextlib
from types import SimpleNamespace

import pytest

from vllm.platforms import xpu_device_memory
from vllm.utils.mem_constants import GiB_bytes, MiB_bytes
from vllm.utils.mem_utils import MemoryProfilingResult, MemorySnapshot
from vllm.v1.worker import gpu_worker

GiB = GiB_bytes


class _Clock:
    def __init__(self):
        self.now = 0.0
        self.slept: list[float] = []

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds

    def monotonic(self) -> float:
        return self.now


def _snapshot(free_memory: int, torch_memory: int = 0) -> MemorySnapshot:
    total = 80 * GiB
    used = total - free_memory
    return MemorySnapshot(
        free_memory=free_memory,
        total_memory=total,
        cuda_memory=used,
        torch_memory=torch_memory,
        non_torch_memory=used - torch_memory,
        device="cpu",
        auto_measure=False,
    )


def _profile_result(
    *,
    free_before: int = 60 * GiB,
    free_after: int = 44 * GiB,
    torch_before: int = 0,
    torch_after: int = 13 * GiB,
) -> MemoryProfilingResult:
    result = MemoryProfilingResult(
        before_create=_snapshot(free_before, torch_before), weights_memory=12 * GiB
    )
    result.before_profile = _snapshot(free_before, torch_before)
    result.after_profile = _snapshot(free_after, torch_after)
    result.total_consumed = free_before - free_after
    result.non_torch_increase = result.total_consumed - (torch_after - torch_before)
    result.transient_peak_headroom = GiB
    result.non_kv_cache_memory = result.total_consumed + result.transient_peak_headroom
    return result


def test_profile_memory_counts_reuse_cached_frees_as_free():
    """The profile result is corrected once the reuse cache drains; the
    profiled peak headroom is left alone."""
    result = _profile_result()
    clock = _Clock()

    def read_free_memory() -> int:
        return 46 * GiB if clock.now >= xpu_device_memory.HOLD_SECONDS else 44 * GiB

    xpu_device_memory.correct_profile_memory(
        result,
        read_free_memory=read_free_memory,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
    )

    assert result.after_profile.free_memory == 46 * GiB
    assert result.after_profile.non_torch_memory == 80 * GiB - 46 * GiB - 13 * GiB
    assert result.non_torch_increase == GiB
    assert result.total_consumed == 14 * GiB
    assert result.non_kv_cache_memory == 15 * GiB
    assert result.transient_peak_headroom == GiB
    assert clock.now == pytest.approx(xpu_device_memory.HOLD_SECONDS)


def test_profile_memory_skips_wait_when_gap_is_small():
    """An unexplained non-torch drop below the threshold is not worth a wait."""
    result = _profile_result(free_after=47 * GiB - 16 * MiB_bytes)
    clock = _Clock()

    def read_free_memory() -> int:
        raise AssertionError("free memory must not be polled for a small gap")

    xpu_device_memory.correct_profile_memory(
        result,
        read_free_memory=read_free_memory,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
    )

    assert clock.slept == []
    assert result.total_consumed == 13 * GiB + 16 * MiB_bytes
    assert result.after_profile.free_memory == 47 * GiB - 16 * MiB_bytes


def test_profile_memory_stops_polling_once_gap_is_recovered():
    """The wait ends as soon as the unexplained memory is returned."""
    result = _profile_result()
    clock = _Clock()

    def read_free_memory() -> int:
        return 47 * GiB

    xpu_device_memory.correct_profile_memory(
        result,
        read_free_memory=read_free_memory,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
    )

    assert clock.now == pytest.approx(xpu_device_memory.POLL_INTERVAL_SECONDS)
    assert result.after_profile.free_memory == 47 * GiB
    assert result.total_consumed == 13 * GiB
    assert result.non_kv_cache_memory == 14 * GiB


def test_profile_memory_never_credits_more_than_the_gap():
    """A free-memory jump from another process cannot erase real torch usage."""
    result = _profile_result()
    clock = _Clock()

    def read_free_memory() -> int:
        return 70 * GiB

    xpu_device_memory.correct_profile_memory(
        result,
        read_free_memory=read_free_memory,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
    )

    assert result.after_profile.free_memory == 47 * GiB
    assert result.total_consumed == 13 * GiB


def test_cudagraph_estimate_excludes_reuse_cached_frees():
    """Capture-time frees held by the reuse cache are not graph memory."""
    clock = _Clock()

    def read_free_memory() -> int:
        if clock.now >= xpu_device_memory.HOLD_SECONDS:
            return 51 * GiB + GiB // 2
        return 50 * GiB

    corrected = xpu_device_memory.correct_cudagraph_memory_estimate(
        2 * GiB,
        read_free_memory=read_free_memory,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
    )

    assert corrected == GiB // 2
    assert clock.now == pytest.approx(xpu_device_memory.HOLD_SECONDS)


def test_cudagraph_estimate_below_threshold_is_unchanged():
    def read_free_memory() -> int:
        raise AssertionError("small estimates must not poll free memory")

    estimate = xpu_device_memory.MIN_UNEXPLAINED_BYTES - 1
    assert (
        xpu_device_memory.correct_cudagraph_memory_estimate(
            estimate, read_free_memory=read_free_memory
        )
        == estimate
    )


class _XPUPlatform:
    """The XPUPlatform hooks backed by the reuse-cache correction."""

    def is_cuda_alike(self) -> bool:
        return False

    def is_xpu(self) -> bool:
        return True

    def kv_cache_transient_reserve_bytes(self, _vllm_config) -> int:
        return 0

    def correct_profile_memory(self, profile_result) -> None:
        xpu_device_memory.correct_profile_memory(profile_result)

    def correct_cudagraph_memory_estimate(self, estimate: int) -> int:
        return xpu_device_memory.correct_cudagraph_memory_estimate(estimate)


def test_determine_available_memory_uses_the_reuse_cache_correction(monkeypatch):
    """The KV cache budget must not count memory held by the reuse cache as
    consumed, for the profile result and the graph-memory estimate alike."""
    clock = _Clock()

    def read_free_memory() -> int:
        if clock.now < xpu_device_memory.HOLD_SECONDS:
            return 44 * GiB
        if clock.now < 2 * xpu_device_memory.HOLD_SECONDS:
            return 46 * GiB
        return 47 * GiB + GiB // 2

    monkeypatch.setattr(xpu_device_memory, "_read_free_memory", read_free_memory)
    monkeypatch.setattr(xpu_device_memory, "_sleep", clock.sleep)
    monkeypatch.setattr(xpu_device_memory, "_monotonic", clock.monotonic)

    profile_result = _profile_result()
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(),
        randomize_dummy_inputs=False,
        cache_config=SimpleNamespace(
            kv_cache_memory_bytes=None,
            resolved_gpu_memory_utilization=0.9,
            enable_extensible_kv_cache=True,
        ),
        model_runner=SimpleNamespace(
            profile_run=lambda **kwargs: None,
            model_memory_usage=12 * GiB,
            profile_cudagraph_memory=lambda: 2 * GiB,
        ),
        init_snapshot=_snapshot(60 * GiB),
        requested_memory=60 * GiB,
        model_config=SimpleNamespace(multimodal_config=None),
        parallel_config=SimpleNamespace(),
        _scoped_allocator_max_split=lambda **kwargs: contextlib.nullcontext(),
        _reserve_dbo_workspaces=lambda: None,
    )
    monkeypatch.setattr(gpu_worker, "maybe_apply_startup_plan", lambda _: None)
    monkeypatch.setattr(
        gpu_worker,
        "memory_profiling",
        lambda *args, **kwargs: contextlib.nullcontext(profile_result),
    )
    monkeypatch.setattr(gpu_worker, "current_platform", _XPUPlatform())
    monkeypatch.setenv("VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", "1")

    available = gpu_worker.Worker.determine_available_memory(worker)

    # 60 GiB requested - 15 GiB non-KV (corrected) - 0.5 GiB graphs (corrected)
    assert available == 60 * GiB - 15 * GiB - GiB // 2
    assert worker.total_consumed == 14 * GiB
    assert worker.cudagraph_memory_estimate == GiB // 2
    assert clock.now == pytest.approx(2 * xpu_device_memory.HOLD_SECONDS)
