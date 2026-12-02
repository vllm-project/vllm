# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared symmetric-memory infrastructure for context-parallel attention."""

from __future__ import annotations

import atexit
import functools
import os
import sys
import threading
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from vllm.distributed.device_communicators.nvlink_fabric import (
    SymmetricMemoryTopology,
    get_symmetric_memory_topology,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup

    from vllm.distributed.parallel_state import GroupCoordinator

logger = init_logger(__name__)

try:
    import torch.distributed._symmetric_memory as symm_mem

    symm_mem_available = True
except ImportError:
    symm_mem = None  # type: ignore[assignment]
    symm_mem_available = False


@functools.cache
def _symm_mem_spans_group(group: GroupCoordinator) -> bool:
    """Probe whether the group has NVLS symmetric memory."""
    if not symm_mem_available:
        return False
    topology = get_symmetric_memory_topology(group.cpu_group)
    if topology is SymmetricMemoryTopology.UNSUPPORTED:
        return False
    try:
        from torch._C._autograd import DeviceType
        from torch._C._distributed_c10d import _SymmetricMemory

        device = torch.device("cuda", torch.accelerator.current_device_index())
        if not _SymmetricMemory.has_multicast_support(DeviceType.CUDA, device.index):
            return False
        probe = symm_mem.empty(8, dtype=torch.uint8, device=device)
        probe.zero_()
        torch.accelerator.synchronize()
        handle = symm_mem.rendezvous(probe, group.device_group.group_name)
        spans = handle is not None and handle.multicast_ptr != 0
    except Exception as error:
        logger.debug("Direct CP symmetric-memory probe failed: %s", error)
        return False
    logger.debug_once(
        "Direct CP symmetric memory across %d ranks: %s",
        group.world_size,
        "available" if spans else "unavailable",
    )
    return spans


def direct_cp_enabled(
    group: GroupCoordinator,
    dtype: torch.dtype,
    use_direct: bool | None,
    supported_dtypes: tuple[torch.dtype, ...] | None = None,
) -> bool:
    if use_direct is False:
        return False
    if use_direct is None and (
        not symm_mem_available
        or not current_platform.is_cuda()
        or (supported_dtypes is not None and dtype not in supported_dtypes)
    ):
        return False

    topology = get_symmetric_memory_topology(group.cpu_group)
    if topology is SymmetricMemoryTopology.UNSUPPORTED:
        logger.warning_once(
            "Direct CP is disabled because the ranks do not share a "
            "symmetric-memory fabric."
        )
        return False
    return use_direct is True or (
        topology is SymmetricMemoryTopology.INTRA_NODE or _symm_mem_spans_group(group)
    )


def direct_cp_multicast_enabled(
    group: GroupCoordinator,
    dtype: torch.dtype,
    use_direct: bool | None,
    supported_dtypes: tuple[torch.dtype, ...] | None = None,
) -> bool:
    return direct_cp_enabled(
        group, dtype, use_direct, supported_dtypes
    ) and _symm_mem_spans_group(group)


# Start-up guard of the direct CP collectives
# (`AttentionConfig.dcp_startup_guard`, off by default).
#
# The direct CP collectives wait for their peers on the device with a bounded
# wait, and nothing on the host orders the ranks before a launch. During
# start-up one rank can lag its peers by minutes (a JIT build or a cubin load
# under a cross-node file lock at a kernel's first use), long enough to exhaust
# its peers' device wait, whose trap is a sticky CUDA error.
#
# 1. Arrival barrier: while the worker starts (strict arrival, until its
#    start-up hook runs), every eager direct collective first waits for every
#    rank of its group on the group's CPU barrier; afterwards only the first
#    collective of each workspace after `request_arrival_barrier()` does. In
#    steady state that is one integer compare per eager call and nothing in a
#    graph replay. Capturing calls never wait (the eager warmup run right before
#    each capture already aligned the ranks, and a capture launches nothing).
# 2. Device fault watch: a watcher thread per device polls the CUDA context and
#    aborts the worker on a sticky error, so a trapped collective fails the
#    engine instead of hanging it (the trapped rank's host may sit in a CPU
#    collective and never make a CUDA call, while its peers spin).
_arrival_generation = 1
_strict_arrival = True
_guard_hook_registered = False
_guard_lock = threading.Lock()


def request_arrival_barrier() -> None:
    """Make the next direct CP collective of every guarded workspace start with
    a host barrier on its group. Call it collectively (every rank, same
    point)."""
    global _arrival_generation
    _arrival_generation += 1


def set_strict_arrival(on: bool) -> None:
    """While on (start-up), every eager guarded direct CP collective starts with
    a host barrier; off: one per arrival generation. Collective use only."""
    global _strict_arrival
    _strict_arrival = on


def _end_strict_arrival(_vllm_config: Any) -> None:
    set_strict_arrival(False)


def direct_cp_startup_guard_enabled() -> bool:
    """`AttentionConfig.dcp_startup_guard` of the current config (False outside
    a config context). The first query with the guard on registers the start-up
    hook that ends strict arrival."""
    global _guard_hook_registered
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None or not vllm_config.attention_config.dcp_startup_guard:
        return False
    with _guard_lock:
        if not _guard_hook_registered:
            from vllm.v1.specialized_backend.startup import register_startup_hook

            register_startup_hook(_end_strict_arrival)
            _guard_hook_registered = True
    return True


def _cpu_group_of(device_group: ProcessGroup) -> ProcessGroup | None:
    """The CPU (gloo) group of the vLLM GroupCoordinator owning `device_group`."""
    from vllm.distributed import parallel_state

    for ref in list(parallel_state._groups.values()):
        coordinator = ref()
        if coordinator is not None and coordinator.device_group is device_group:
            return coordinator.cpu_group
    return None


# Device fault watch.
#
# The query must never touch a stream that is being captured: a stream query on
# a capturing stream fails with CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED and
# invalidates the capture. The watcher therefore owns a stream created with the
# driver API (a torch.cuda.Stream() comes from torch's round-robin stream pool
# and is shared with whoever draws the same slot, e.g. torch.cuda.graph's
# default capture stream or vLLM's current stream). Its thread runs in relaxed
# capture mode, so its calls are never "unsafe" against a concurrent
# global-mode capture on another thread, and it checks the stream's capture
# status before querying it. Driver calls only: a CUDA runtime initialization
# on the watcher thread can hold the GIL for seconds, enough start-up skew to
# trip the peers' device waits.
DEVICE_FAULT_EXIT_CODE = 87

# Results that do not mean the context faulted. The capture family is per call
# (an operation met a stream capture) and never sticky: a real fault keeps being
# returned by every later call, so the next poll still catches it.
_HEALTHY_RESULTS = frozenset({"CUDA_SUCCESS", "CUDA_ERROR_NOT_READY"})
_CAPTURE_RESULTS = frozenset(
    {
        "CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED",
        "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED",
        "CUDA_ERROR_STREAM_CAPTURE_MERGE",
        "CUDA_ERROR_STREAM_CAPTURE_UNMATCHED",
        "CUDA_ERROR_STREAM_CAPTURE_UNJOINED",
        "CUDA_ERROR_STREAM_CAPTURE_ISOLATION",
        "CUDA_ERROR_STREAM_CAPTURE_IMPLICIT",
        "CUDA_ERROR_CAPTURED_EVENT",
        "CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD",
    }
)


def _classify_cuda_result(error: Any) -> str:
    """'healthy', 'capture' (a capture was in the way; not a fault) or 'fault'."""
    name = error.name
    if name in _HEALTHY_RESULTS:
        return "healthy"
    if name in _CAPTURE_RESULTS:
        return "capture"
    return "fault"


class _DeviceFaultWatch:
    POLL_S = 1.0

    def __init__(self, device_index: int) -> None:
        from cuda.bindings import driver

        self.driver = driver
        self.device_index = device_index
        self.stream: Any = None
        self.polls = 0
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._setup_error: str | None = None
        self._thread = threading.Thread(
            target=self._watch, name="direct-cp-fault-watch", daemon=True
        )
        self._thread.start()
        # Every driver call runs on the watcher thread (after it switched to
        # relaxed capture mode), so creating the watch is safe even while this
        # thread captures.
        self._ready.wait()
        if self._setup_error is not None:
            raise RuntimeError(
                f"Device fault watch for device {device_index} could not start: "
                f"{self._setup_error}"
            )
        atexit.register(self.close)

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=5.0)

    def _setup(self) -> None:
        driver = self.driver

        def call(name: str, *args: Any) -> Any:
            error, *values = getattr(driver, name)(*args)
            if error != driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"{name}: {error.name}")
            return values[0] if values else None

        # Relaxed first: no call of this thread is then prohibited by (or can
        # invalidate) a global-mode capture running on another thread.
        call(
            "cuThreadExchangeStreamCaptureMode",
            driver.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_RELAXED,
        )
        call("cuInit", 0)
        device = call("cuDeviceGet", self.device_index)
        context = call("cuDevicePrimaryCtxRetain", device)
        self._device = device
        call("cuCtxSetCurrent", context)
        self.stream = call(
            "cuStreamCreate", driver.CUstream_flags.CU_STREAM_NON_BLOCKING
        )

    def query(self) -> Any:
        """CUDA_SUCCESS while the context is healthy, else its sticky error."""
        driver = self.driver
        error, status = driver.cuStreamIsCapturing(self.stream)
        if error != driver.CUresult.CUDA_SUCCESS:
            return error
        if status != driver.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE:
            # Unreachable for a private stream; never query a capturing stream
            # (the query would invalidate the capture).
            return driver.CUresult.CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED
        (error,) = driver.cuStreamQuery(self.stream)
        return error

    def check(self) -> bool:
        self.polls += 1
        error = self.query()
        kind = _classify_cuda_result(error)
        if kind == "healthy":
            return False
        if kind == "capture":
            logger.warning_once(
                "Device fault watch (device %d): stream query met a stream "
                "capture (%s); not a fault, polling continues.",
                self.device_index,
                error.name,
            )
            return False
        self._abort(
            f"CUDA context of this worker (device {self.device_index}) faulted: "
            f"{error.name}. A device trap or fault, e.g. a direct DCP collective "
            "wait timeout ('direct DCP ... timeout source=<rank>' on stdout names "
            "the late source rank). Aborting the worker so the engine fails "
            "instead of hanging."
        )
        return True

    def _abort(self, message: str) -> None:
        logger.critical("%s", message)
        print(message, file=sys.stderr, flush=True)
        os._exit(DEVICE_FAULT_EXIT_CODE)

    def _watch(self) -> None:
        try:
            self._setup()
        except Exception as e:  # reported by __init__ on the creating thread
            self._setup_error = repr(e)
            return
        finally:
            self._ready.set()
        while not self._stop.wait(self.POLL_S):
            if self.check():
                return
        self.driver.cuStreamDestroy(self.stream)
        self.driver.cuDevicePrimaryCtxRelease(self._device)


_device_fault_watches: dict[int, _DeviceFaultWatch] = {}


def watch_device_faults(device: torch.device) -> None:
    """Abort this process when the CUDA context of `device` faults (once per
    device; no-op off CUDA)."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return
    index = (
        torch.accelerator.current_device_index()
        if device.index is None
        else device.index
    )
    with _guard_lock:
        if index not in _device_fault_watches:
            _device_fault_watches[index] = _DeviceFaultWatch(index)


class DirectCPWorkspace:
    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        num_ubatches: int,
    ) -> None:
        self.group = group
        self.world_size = group.size()
        self.rank = group.rank()
        self.device = torch.device(device)
        self.num_ubatches = num_ubatches
        self.epoch = torch.zeros(num_ubatches, dtype=torch.int64, device=self.device)
        self._allocations: list[tuple[torch.Tensor, Any, list[torch.Tensor]]] = []
        # Start-up guard (dcp_startup_guard): the host barrier group of
        # arrive() (None: no barrier, e.g. a group outside vLLM's parallel
        # state; tests may assign a gloo group) and the fault watch.
        self.startup_guard = direct_cp_startup_guard_enabled()
        self.arrival_group = _cpu_group_of(group) if self.startup_guard else None
        self._arrived_generation = 0
        if self.startup_guard:
            watch_device_faults(self.device)

    def arrive(self) -> None:
        """Arrival barrier of the start-up guard: call before launching a
        collective that waits for its peers on the device."""
        if not self.startup_guard:
            return
        strict = _strict_arrival and not torch.cuda.is_current_stream_capturing()
        if not strict and self._arrived_generation == _arrival_generation:
            return
        self._arrived_generation = _arrival_generation
        if self.arrival_group is not None and self.world_size > 1:
            dist.barrier(group=self.arrival_group)

    def _allocate(
        self, shape: tuple[int, ...], dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        storage = symm_mem.empty(shape, device=self.device, dtype=dtype)
        storage.zero_()
        torch.accelerator.synchronize()
        handle = symm_mem.rendezvous(storage, self.group.group_name)
        assert handle is not None, "CP symmetric memory rendezvous returned None"
        handle.barrier()
        views = [
            handle.get_buffer(peer, list(shape), dtype, 0)
            for peer in range(self.world_size)
        ]
        self.device = storage.device
        peer_ptrs = torch.tensor(
            [
                [view[ubatch].data_ptr() for view in views]
                for ubatch in range(self.num_ubatches)
            ],
            dtype=torch.int64,
            device=self.device,
        )
        self._allocations.append((storage, handle, views))
        return storage, peer_ptrs

    def _multicast_ptrs(self, storage: torch.Tensor) -> list[int]:
        disabled = [0] * self.num_ubatches
        for allocated, handle, _ in self._allocations:  # noqa: B007
            if allocated is storage:
                break
        else:
            return disabled
        try:
            from torch._C._autograd import DeviceType
            from torch._C._distributed_c10d import _SymmetricMemory

            if not _SymmetricMemory.has_multicast_support(
                DeviceType.CUDA, storage.device.index
            ):
                return disabled
            multicast_base = handle.multicast_ptr
        except Exception:
            return disabled
        if not multicast_base:
            return disabled
        storage_base = storage.data_ptr()
        return [
            multicast_base + (storage[ubatch].data_ptr() - storage_base)
            for ubatch in range(self.num_ubatches)
        ]
