# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import gc
import time
from collections.abc import Generator
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import cache

import psutil
import torch
import torch.types

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.platforms.interface import in_wsl

from .mem_constants import GiB_bytes, KiB_bytes, MiB_bytes

logger = init_logger(__name__)

# Device-wide vs. per-process consumption differences below this are not
# reported (CUDA runtime bookkeeping, other processes' minor fluctuations).
_OTHER_PROCESS_DELTA_WARN_BYTES = 128 * MiB_bytes


def format_kib(b: int) -> str:
    return f"{round(b / KiB_bytes, 2)}"


def format_mib(b: int) -> str:
    return f"{round(b / MiB_bytes, 2)}"


def format_gib(b: int) -> str:
    return f"{round(b / GiB_bytes, 2)}"


@cache
def get_max_shared_memory_bytes(gpu: int = 0) -> int:
    """Returns the maximum shared memory per thread block in bytes."""
    if current_platform.is_xpu():
        return torch.xpu.get_device_properties(gpu).local_mem_size
    from vllm import _custom_ops as ops

    max_shared_mem = ops.get_max_shared_memory_per_block_device_attribute(gpu)
    # value 0 will cause MAX_SEQ_LEN become negative and test_attention.py
    # will fail
    assert max_shared_mem > 0, "max_shared_mem cannot be zero"
    return int(max_shared_mem)


_UMA_PRESSURE_THRESHOLD = 0.8
_UMA_MIN_RELEASE_BYTES = 512 * MiB_bytes


def release_device_memory_under_pressure(device: torch.device) -> bool:
    """On integrated (UMA) GPUs, release caching-allocator memory back to the
    OS when system memory pressure is high. The OS may start thrashing before
    an allocation failure would trigger PyTorch's own cache release.

    Returns:
        True if memory was released.

    """
    if device.type != "cuda" or not current_platform.is_integrated_gpu(device.index):
        return False

    releasable = torch.accelerator.memory_reserved(
        device
    ) - torch.accelerator.memory_allocated(device)
    if releasable < _UMA_MIN_RELEASE_BYTES:
        return False

    # cudaMemGetInfo underreports free memory on UMA, see MemorySnapshot.measure
    mem = psutil.virtual_memory()
    if mem.available > (1 - _UMA_PRESSURE_THRESHOLD) * mem.total:
        return False

    torch.accelerator.synchronize(device)
    torch.accelerator.empty_cache()
    logger.debug(
        "Released %sGiB of cached device memory under memory pressure",
        format_gib(releasable),
    )
    return True


class DeviceMemoryProfiler:
    def __init__(self, device: torch.types.Device | None = None):
        self.device = device

    def current_memory_usage(self) -> float:
        # Return the memory usage in bytes.
        gc.collect()
        return current_platform.get_current_memory_usage(self.device)

    def __enter__(self):
        self.initial_memory = self.current_memory_usage()
        # This allows us to call methods of the context manager if needed
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.final_memory = self.current_memory_usage()
        self.consumed_memory = self.final_memory - self.initial_memory

        # Force garbage collection
        gc.collect()


def device_memory_info(device: torch.types.Device = None) -> tuple[int, int]:
    """Free and total device memory in bytes, like
    `torch.accelerator.get_memory_info`, with the free memory corrected on
    integrated GPUs.

    On UMA (Unified Memory Architecture) platforms where CPU and GPU share
    physical memory (e.g. GH200, DGX Spark, Jetson Orin), cudaMemGetInfo
    underreports free memory because it does not account for reclaimable OS
    memory (page cache, buffers), which a device allocation does reclaim.
    psutil reports the true available memory there.
    https://docs.nvidia.com/cuda/cuda-for-tegra-appnote/#estimating-total-allocatable-device-memory-on-an-integrated-gpu-device
    """
    free_memory, total_memory = torch.accelerator.get_memory_info(device)
    index = torch.device(device).index if device is not None else None
    # WSL guest RAM does not describe CUDA's memory allocation budget.
    if current_platform.is_integrated_gpu(index) and not (
        current_platform.is_cuda() and in_wsl()
    ):
        free_memory = psutil.virtual_memory().available
    return free_memory, total_memory


@dataclass
class MemorySnapshot:
    """Memory snapshot."""

    torch_peak: int = 0
    torch_allocated: int = 0
    free_memory: int = 0
    total_memory: int = 0
    cuda_memory: int = 0
    torch_memory: int = 0
    non_torch_memory: int = 0
    # Memory used by this process alone (per-process accounting, e.g. NVML);
    # None when the platform cannot attribute device memory to processes.
    process_memory: int | None = None
    timestamp: float = 0.0

    device: torch.types.Device = None
    auto_measure: bool = True

    def __post_init__(self) -> None:
        if self.device is None:
            device_fn = current_platform.current_device
            assert device_fn is not None
            self.device_ = torch.device(device_fn())
        else:
            self.device_ = torch.device(self.device)

        if self.auto_measure:
            self.measure()

    def measure(self) -> None:
        device = self.device_

        # we measure the torch peak memory usage via allocated_bytes,
        # rather than `torch.accelerator.memory_reserved()` .
        # After `torch.accelerator.reset_peak_memory_stats()`,
        # `torch.accelerator.memory_reserved()` will keep growing, and only shrink
        # when we call `torch.accelerator.empty_cache()` or OOM happens.
        stats = torch.accelerator.memory_stats(device)
        self.torch_peak = stats.get("allocated_bytes.all.peak", 0)
        self.torch_allocated = stats.get("allocated_bytes.all.current", 0)

        self.free_memory, self.total_memory = device_memory_info(device)

        self.cuda_memory = self.total_memory - self.free_memory

        # torch.accelerator.memory_reserved() is how many bytes
        # PyTorch gets from cuda (by calling cudaMalloc, etc.)
        # this is used to measure the non-torch memory usage
        self.torch_memory = torch.accelerator.memory_reserved(device)

        self.non_torch_memory = self.cuda_memory - self.torch_memory
        process_memory = current_platform.get_process_memory_usage(device.index or 0)
        self.process_memory = (
            process_memory if isinstance(process_memory, int) else None
        )
        self.timestamp = time.time()

    def __sub__(self, other: "MemorySnapshot") -> "MemorySnapshot":
        if self.device_ != other.device_:
            raise ValueError(
                "The two snapshots should be from the same device! "
                f"Found: {self.device_} vs. {other.device_}"
            )

        return MemorySnapshot(
            torch_peak=self.torch_peak - other.torch_peak,
            torch_allocated=self.torch_allocated - other.torch_allocated,
            free_memory=self.free_memory - other.free_memory,
            total_memory=self.total_memory - other.total_memory,
            cuda_memory=self.cuda_memory - other.cuda_memory,
            torch_memory=self.torch_memory - other.torch_memory,
            non_torch_memory=self.non_torch_memory - other.non_torch_memory,
            process_memory=(
                self.process_memory - other.process_memory
                if self.process_memory is not None and other.process_memory is not None
                else None
            ),
            timestamp=self.timestamp - other.timestamp,
            device=self.device_,
            auto_measure=False,
        )

    def _format_process_memory(self) -> str:
        if self.process_memory is None:
            return "n/a"
        return f"{format_gib(self.process_memory)}GiB"

    def __repr__(self) -> str:
        return (
            f"torch_peak={format_gib(self.torch_peak)}GiB, "
            f"torch_allocated={format_gib(self.torch_allocated)}GiB, "
            f"free_memory={format_gib(self.free_memory)}GiB, "
            f"total_memory={format_gib(self.total_memory)}GiB, "
            f"{current_platform.device_name}_memory={format_gib(self.cuda_memory)}GiB, "
            f"torch_memory={format_gib(self.torch_memory)}GiB, "
            f"non_torch_memory={format_gib(self.non_torch_memory)}GiB, "
            f"process_memory={self._format_process_memory()}, "
            f"timestamp={self.timestamp}, "
            f"auto_measure={self.auto_measure}"
        )


@dataclass
class MemoryProfilingResult:
    """Memory profiling result. All numbers are in bytes."""

    non_kv_cache_memory: int = 0
    torch_peak_increase: int = 0
    non_torch_increase: int = 0
    total_consumed: int = 0
    # True when total_consumed comes from this process's own device memory
    # usage rather than from the device-wide free-memory delta.
    process_scoped: bool = False
    transient_peak_headroom: int = 0
    weights_memory: int = 0
    before_create: MemorySnapshot = field(default_factory=MemorySnapshot)
    profile_time: float = 0.0

    def __post_init__(self) -> None:
        device = self.before_create.device_

        self.before_profile = MemorySnapshot(device=device, auto_measure=False)
        self.after_profile = MemorySnapshot(device=device, auto_measure=False)

    def __repr__(self) -> str:
        return (
            f"Memory profiling takes {self.profile_time:.2f} seconds. "
            f"Total non KV cache memory: "
            f"{format_gib(self.non_kv_cache_memory)}GiB; "
            f"torch peak memory increase: "
            f"{format_gib(self.torch_peak_increase)}GiB; "
            f"total consumed (from mem_get_info): "
            f"{format_gib(self.total_consumed)}GiB; "
            f"weights memory: {format_gib(self.weights_memory)}GiB."
        )


class PeakTracker:
    """Allocator peak of a measurement window, without the steps it excludes."""

    def __init__(self, device: torch.types.Device) -> None:
        self.device = device
        self.excluded_floor = 0
        torch.accelerator.reset_peak_memory_stats(device)

    def allocated_peak(self) -> int:
        stats = torch.accelerator.memory_stats(self.device)
        return stats.get("allocated_bytes.all.peak", 0)

    def exclude_since(self, peak_before: int) -> None:
        """Drop the peak reached since `peak_before` was read."""
        self.excluded_floor = max(self.excluded_floor, peak_before)
        torch.accelerator.reset_peak_memory_stats(self.device)

    def peak(self) -> int:
        return max(self.excluded_floor, self.allocated_peak())

    def take_excluded_floor(self) -> int:
        """Return the peak carried over excluded steps and clear it."""
        floor, self.excluded_floor = self.excluded_floor, 0
        return floor


# Set while a measurement window is open, e.g. by memory_profiling().
active_peak_tracker: ContextVar[PeakTracker | None] = ContextVar(
    "active_peak_tracker", default=None
)


@contextlib.contextmanager
def memory_profiling(
    baseline_snapshot: MemorySnapshot,
    weights_memory: int = 0,
) -> Generator[MemoryProfilingResult, None, None]:
    """Memory profiling context manager.

    baseline_snapshot: the memory snapshot before the current vLLM instance.
    weights_memory: memory used by PyTorch when loading the model weights.
        Note that, before loading the model weights, we also initialize the device
        and distributed environment, which may consume some memory. This part is not
        included in the weights_memory because PyTorch does not control it.

    The memory in one GPU can be classified into 3 categories:
    1. memory used by anything other than the current vLLM instance.
    2. memory used by torch in the current vLLM instance.
    3. memory used in the current vLLM instance, but not by torch.

    A quantitive example:

    Before creating the current vLLM instance:
        category 1: 1 GiB
        category 2: 0 GiB
        category 3: 0 GiB

    After creating the current vLLM instance and loading the model,
    (i.e. before profiling):
        category 1: 1 GiB
        category 2: 2 GiB (model weights take 2 GiB)
        category 3: 0.5 GiB (memory used by NCCL)

    During profiling (peak):
        category 1: 1 GiB
        category 2: 4 GiB (peak activation tensors take 2 GiB)
        category 3: 1 GiB (memory used by NCCL + buffers for some attention backends)

    After profiling:
        category 1: 1 GiB
        category 2: 3 GiB (after garbage-collecting activation tensors)
        category 3: 1 GiB (memory used by NCCL + buffers for some attention backends)

    In this case, non-kv cache takes 5 GiB in total, including:
    a. 2 GiB used by the model weights (category 2)
    b. 2 GiB reserved for the peak activation tensors (category 2)
    c. 1 GiB used by non-torch components (category 3)

    The memory used for loading weights (a.) is directly given from the
    argument `weights_memory`.

    The increase of `torch.accelerator.memory_stats()["allocated_bytes.all.peak"]`
    during profiling gives (b.).

    The increase of `non_torch_memory` from creating the current vLLM instance
    until after profiling to get (c.).
    """
    gc.collect()
    torch.accelerator.empty_cache()
    tracker = PeakTracker(baseline_snapshot.device_)

    result = MemoryProfilingResult(
        before_create=baseline_snapshot,
        # the part of memory used for holding the model weights
        weights_memory=weights_memory,
    )

    result.before_profile.measure()

    token = active_peak_tracker.set(tracker)
    try:
        yield result
    finally:
        active_peak_tracker.reset(token)

    gc.collect()
    torch.accelerator.empty_cache()

    result.after_profile.measure()
    # Excluding a step resets the allocator peak; the tracker keeps the peak
    # from before it, such as a multimodal encoder pass.
    result.after_profile.torch_peak = tracker.peak()

    diff_profile = result.after_profile - result.before_profile
    diff_from_create = result.after_profile - result.before_create
    result.torch_peak_increase = diff_profile.torch_peak
    result.non_torch_increase = diff_from_create.non_torch_memory
    result.profile_time = diff_profile.timestamp

    # Measure total consumption via mem_get_info() instead of
    # memory_reserved(), which goes negative when pluggable allocators
    # (e.g. cumem) bypass PyTorch's tracking.
    device_consumed = (
        result.before_create.free_memory - result.after_profile.free_memory
    )
    before_process = result.before_create.process_memory
    after_process = result.after_profile.process_memory
    if before_process is not None and after_process is not None:
        # Per-process accounting: memory that other processes on the same
        # device allocate or release while this instance loads and profiles
        # must not be charged to (or credited against) this instance.
        result.total_consumed = after_process - before_process
        result.process_scoped = True
        other_processes_delta = device_consumed - result.total_consumed
        if abs(other_processes_delta) >= _OTHER_PROCESS_DELTA_WARN_BYTES:
            logger.warning(
                "Other processes on %s changed their device memory usage by "
                "%s GiB while this instance was loading and profiling. The "
                "KV cache budget is based on this process's own usage "
                "(%s GiB) rather than the device-wide change (%s GiB); make "
                "sure the instances sharing this device do not request more "
                "memory than it has in total.",
                result.before_create.device_,
                format_gib(other_processes_delta),
                format_gib(result.total_consumed),
                format_gib(device_consumed),
            )
    else:
        result.total_consumed = device_consumed

    # total_consumed already covers persistent torch allocations; add only the
    # transient peak headroom to avoid double-counting.
    result.transient_peak_headroom = (
        result.after_profile.torch_peak - result.after_profile.torch_allocated
    )
    result.non_kv_cache_memory = result.total_consumed + result.transient_peak_headroom
