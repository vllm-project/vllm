# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm overrides for the CUDA-API implementation.

ROCm exposes the same `torch.cuda` and `CudaRTLibrary` (HIP) surface, so only
the differences live here: ROCm host mappings are not dereferenceable by the
Triton kernel, deferred host setup is not used, and the shared mmap region is
used only for replicated KV that fits the amdkfd system memory limit.
"""

from collections.abc import Callable, Sequence
from pathlib import Path

import psutil

from vllm import _custom_ops as ops
from vllm.platforms import current_platform
from vllm.v1.kv_offload.cpu.platforms.base import RuntimeCapabilities
from vllm.v1.kv_offload.cpu.platforms.cuda import CudaRuntime

# AMDGPU_RESERVE_MEM_LIMIT in drivers/gpu/drm/amd/amdgpu/amdgpu_amdkfd_gpuvm.c
_KFD_RESERVE_MEM_LIMIT = 3 << 29
_KFD_NO_SYSTEM_MEM_LIMIT = "/sys/module/amdgpu/parameters/no_system_mem_limit"
# Left for each worker's other amdkfd-charged host memory (about 7.8 GiB measured).
_KFD_WORKER_HEADROOM = 10 << 30


def _kfd_system_mem_limit() -> int | None:
    """The amdkfd node-wide limit on host memory mapped for GPU access, or None
    when `amdgpu.no_system_mem_limit` lifts it. Mirrors
    amdgpu_amdkfd_gpuvm_init_mem_limits()."""
    try:
        with open(_KFD_NO_SYSTEM_MEM_LIMIT) as f:
            if f.read().strip() == "Y":
                return None
    except OSError:
        pass
    mem = psutil.virtual_memory().total
    return mem - (mem >> 6) - _KFD_RESERVE_MEM_LIMIT


def _socket_cpus(numa_node: int) -> frozenset[int]:
    """The CPUs of the socket that holds a NUMA node, which can hold several.
    Single-socket hosts can report node -1."""
    root = f"node/node{numa_node}" if numa_node >= 0 else "cpu"
    files = Path(f"/sys/devices/system/{root}").glob(
        "cpu[0-9]*/topology/package_cpus_list"
    )
    (cpu_list,) = {file.read_text().strip() for file in files}
    bounds = (part.partition("-") for part in cpu_list.split(","))
    return frozenset(
        cpu for lo, _, hi in bounds for cpu in range(int(lo), int(hi or lo) + 1)
    )


class RocmRuntime(CudaRuntime):
    """Platform services for ROCm GPUs."""

    # Deferred host setup, the only caller of capture relaxation, is off.
    capabilities = RuntimeCapabilities(cpu_offload=True)

    def host_registration_budget(self, num_workers: int) -> int | None:
        # amdkfd charges every registration, per process, against one node-wide
        # limit that each worker's other host allocations share.
        limit = _kfd_system_mem_limit()
        if limit is None:
            return None
        return limit - num_workers * _KFD_WORKER_HEADROOM

    def device_socket_cpus(self) -> list[frozenset[int]] | None:
        nodes = current_platform.get_all_device_numa_nodes()
        if nodes is None:
            return None
        try:
            return [_socket_cpus(node) for node in nodes]
        except (OSError, ValueError):
            return None

    def _select_copy_fn(
        self,
        device_to_cpu: bool,
        host_memory_is_pinned: bool,
        page_sizes: Sequence[int],
    ) -> Callable[..., None]:
        return ops.swap_blocks_batch
