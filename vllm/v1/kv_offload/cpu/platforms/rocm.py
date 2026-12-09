# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm overrides for the CUDA-API implementation.

ROCm exposes the same `torch.cuda` and `CudaRTLibrary` (HIP) surface, so only
the differences live here: ROCm host mappings are not dereferenceable by the
Triton kernel, deferred host setup is not used, and host registrations are
charged against the amdkfd system memory limit.
"""

from collections.abc import Callable, Sequence

import psutil

from vllm import _custom_ops as ops
from vllm.utils.mem_constants import GiB_bytes
from vllm.v1.kv_offload.cpu.platforms.base import (
    HostRegistrationOverLimit,
    RuntimeCapabilities,
)
from vllm.v1.kv_offload.cpu.platforms.cuda import CudaRuntime

# AMDGPU_RESERVE_MEM_LIMIT in drivers/gpu/drm/amd/amdgpu/amdgpu_amdkfd_gpuvm.c
_KFD_RESERVE_MEM_LIMIT = 3 << 29
_KFD_NO_SYSTEM_MEM_LIMIT = "/sys/module/amdgpu/parameters/no_system_mem_limit"
# Left for each worker's other amdkfd-charged host memory. With GLM-5.3 FP8 at TP8 on
# MI308X, those allocations held about 62 GiB of the limit, or 7.8 GiB per worker.
_KFD_WORKER_HEADROOM = 10 << 30


def _kfd_system_mem_limit() -> int | None:
    """The amdkfd node-wide limit on system memory mapped for GPU access, in
    bytes, or None when `amdgpu.no_system_mem_limit` lifts it.

    Mirrors amdgpu_amdkfd_gpuvm_init_mem_limits(). Every host registration is
    charged its full length against this one limit, per registering process."""
    try:
        with open(_KFD_NO_SYSTEM_MEM_LIMIT) as f:
            if f.read().strip() in ("Y", "1"):
                return None
    except OSError:
        pass
    mem = psutil.virtual_memory().total
    limit = mem - (mem >> 6)
    if limit < 2 * _KFD_RESERVE_MEM_LIMIT:
        return limit >> 1
    return limit - _KFD_RESERVE_MEM_LIMIT


class RocmRuntime(CudaRuntime):
    """Platform services for ROCm GPUs."""

    # Deferred host setup, the only caller of capture relaxation, is off.
    capabilities = RuntimeCapabilities(
        cpu_offload=True, shared_region=True, host_registration_limit=True
    )

    def host_registration_over_limit(
        self, registered_bytes: int, num_processes: int
    ) -> HostRegistrationOverLimit | None:
        # amdkfd charges every registration, per process, against one node-wide
        # limit that each worker's other host allocations share.
        limit = _kfd_system_mem_limit()
        if limit is None or registered_bytes <= 0:
            return None
        budget = limit - num_processes * _KFD_WORKER_HEADROOM
        if registered_bytes <= budget:
            return None
        return HostRegistrationOverLimit(
            reason=(
                f"charges {registered_bytes / GiB_bytes:.1f} GiB per host against "
                f"the amdkfd system memory limit of {limit / GiB_bytes:.1f} GiB, "
                f"{budget / GiB_bytes:.1f} GiB after "
                f"{_KFD_WORKER_HEADROOM / GiB_bytes:.0f} GiB per worker for other "
                "host allocations"
            ),
            remedy="boot with amdgpu.no_system_mem_limit=1",
            budget_bytes=budget,
        )

    def _select_copy_fn(
        self,
        device_to_cpu: bool,
        host_memory_is_pinned: bool,
        page_sizes: Sequence[int],
    ) -> Callable[..., None]:
        return ops.swap_blocks_batch
