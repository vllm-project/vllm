# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device operations used by the common HiSparse runtime and connector."""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, Any

import torch

from vllm.platforms import current_platform
from vllm.utils.import_utils import resolve_obj_by_qualname

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
    from vllm.v1.hisparse.host_pool_provider import (
        HostKVBinding,
        SchedulerHostPoolProvider,
        WorkerHostPoolProvider,
    )
    from vllm.v1.hisparse.runtime import HiSparseRuntime
    from vllm.v1.kv_cache_interface import KVCacheConfig

_HISPARSE_OP_NAMES = (
    "hisparse_resolve_residency",
    "hisparse_invalidate_written_slots",
    "hisparse_gather_plan",
    "hisparse_gather_compact",
)


class HiSparseBackend:
    supports_shared_host_pool = False
    stats_dtype = torch.uint64

    def check_available(self) -> None:
        raise NotImplementedError

    def pin_tensor(self, tensor: torch.Tensor) -> None:
        raise NotImplementedError

    def unpin_tensor(self, tensor: torch.Tensor) -> None:
        raise NotImplementedError

    def create_host_pool_provider(
        self,
        name: str,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        *,
        is_worker: bool,
    ) -> SchedulerHostPoolProvider | WorkerHostPoolProvider:
        """Create an engine endpoint. The scheduler must not initialize a device."""
        raise ValueError(
            f"{type(self).__name__} does not support host pool provider {name!r}"
        )

    def bind_host_addresses(
        self,
        runtime: HiSparseRuntime,
        layer_name: str,
        binding: HostKVBinding,
        kv_caches: dict[str, torch.Tensor],
    ) -> Any:
        """Install any attention views and return address-aware cache ops.

        Prefill and decode pass None for the host tensor. Implementations must
        also support provider CoW and reject incompatible transport layouts.
        """
        raise NotImplementedError("HiSparse backend requires a host tensor")

    def transfer_host_rows(
        self,
        binding: HostKVBinding,
        src: torch.Tensor,
        dst: torch.Tensor,
        sizes: torch.Tensor,
        *,
        to_host: bool,
    ) -> None:
        """Order the batch on the current stream, including its completion.

        Only the host side contains resolved addresses. For a synchronous
        transport, wait for the stream's dependencies before copying.
        """
        raise NotImplementedError("HiSparse backend requires native DMA addresses")

    def copy_host_blocks(
        self,
        provider: WorkerHostPoolProvider,
        host_caches: Sequence[torch.Tensor] | HostKVBinding,
        num_blocks: int,
        copies: Sequence[KVCacheBlockCopy],
        previous_write: torch.Event,
    ) -> None:
        """Complete provider CoW before returning, ordered after previous_write.

        An imported mapping may be device-only despite a CPU tensor view.
        """
        raise NotImplementedError("Host pool provider requires safe host block copies")

    def allocate_host_pool(self, size: int) -> torch.Tensor | None:
        """Allocate device-readable host memory that is freed with the tensor.

        None makes the runtime allocate pageable memory and pin it instead.
        """
        return None

    def create_cache_ops(self, runtime: HiSparseRuntime) -> Any:
        raise NotImplementedError

    def validate_kv_cache_config(self, kv_cache_config: KVCacheConfig) -> None:
        """Validate device cache formats before allocating or pinning storage."""

    def prepare_kv_cache_views(
        self,
        kv_cache_config: KVCacheConfig,
        kv_caches: dict[str, Any],
        forward_context: dict[str, Any],
    ) -> None:
        """Adapt device views before runtime binding; retain allocation ownership.

        Called once per cache initialization, inside the common rollback scope.
        Backends must not put per-step metadata or transfers in this hook.
        """

    def create_ipc_event(self) -> Any:
        """Create an event that can be exported to another process."""
        raise NotImplementedError

    def export_event(self, event: Any) -> Any:
        raise NotImplementedError

    def import_event(self, device: torch.device, handle: Any) -> Any:
        raise NotImplementedError

    def gather_device_rows(
        self, source: torch.Tensor, destination: torch.Tensor, row_ids: torch.Tensor
    ) -> None:
        """Copy device rows into staging without changing their payload format."""
        rows = row_ids.to(torch.long).clamp_min(0)
        block_size = source.shape[1]
        payload = source[rows // block_size, rows % block_size]
        if payload.dtype != destination.dtype:
            payload = payload.contiguous().view(destination.dtype)
        destination.copy_(payload)

    def is_current_stream_capturing(self) -> bool:
        raise NotImplementedError

    def swap_blocks_batch(
        self, src: torch.Tensor, dst: torch.Tensor, sizes: torch.Tensor
    ) -> None:
        """Enqueue native host/device copies on the current stream."""
        raise NotImplementedError


class CUDAHiSparseBackend(HiSparseBackend):
    supports_shared_host_pool = True

    def check_available(self) -> None:
        if not all(hasattr(torch.ops._C_cache_ops, n) for n in _HISPARSE_OP_NAMES):
            raise RuntimeError(
                "HiSparse requires its compiled _C_cache_ops CUDA kernels. "
                "Rebuild vLLM from source with csrc/hisparse_kernels.cu."
            )

    def pin_tensor(self, tensor: torch.Tensor) -> None:
        from vllm.utils.host_memory import pin_tensor

        pin_tensor(tensor)

    def unpin_tensor(self, tensor: torch.Tensor) -> None:
        from vllm.utils.host_memory import unpin_tensor

        unpin_tensor(tensor)

    def create_cache_ops(self, runtime: HiSparseRuntime) -> Any:
        return torch.ops._C_cache_ops

    def create_ipc_event(self) -> Any:
        return torch.cuda.Event(interprocess=True)

    def export_event(self, event: Any) -> Any:
        return event.ipc_handle()

    def import_event(self, device: torch.device, handle: Any) -> Any:
        return torch.cuda.Event.from_ipc_handle(device, handle)

    def is_current_stream_capturing(self) -> bool:
        return torch.cuda.is_current_stream_capturing()

    def swap_blocks_batch(
        self, src: torch.Tensor, dst: torch.Tensor, sizes: torch.Tensor
    ) -> None:
        from vllm import _custom_ops as ops

        ops.swap_blocks_batch(src, dst, sizes)


class ROCmHiSparseBackend(CUDAHiSparseBackend):  # unref: ignore[unused-class]
    """The CUDA backend through HIP, with one private host pool per rank.

    Local TP ranks do not share one host pool: on ROCm 10 (HIP 7.15) a wait
    on an interprocess event returns before an earlier async device-to-host
    copy on the recording stream completes, so readers could see partial
    mirror writes. Each rank registers its own contiguous pool instead.
    """

    supports_shared_host_pool = False


class XPUHiSparseBackend(HiSparseBackend):  # unref: ignore[unused-class]
    supports_shared_host_pool = False

    def check_available(self) -> None:
        if not all(
            hasattr(torch.ops._C_cache_ops, n) for n in _HISPARSE_OP_NAMES
        ) or not hasattr(torch.ops._C, "xpu_host_alloc"):
            raise RuntimeError(
                "HiSparse on XPU requires the hisparse_* and xpu_host_alloc ops "
                "from vllm-xpu-kernels."
            )

    def pin_tensor(self, tensor: torch.Tensor) -> None:
        raise NotImplementedError("Shared host pools are not supported on XPU yet.")

    def unpin_tensor(self, tensor: torch.Tensor) -> None:
        raise NotImplementedError("Shared host pools are not supported on XPU yet.")

    def allocate_host_pool(self, size: int) -> torch.Tensor:
        # Kernels read the pool directly, so it must be USM host memory.
        return torch.ops._C.xpu_host_alloc(size).view(torch.int8)

    def create_cache_ops(self, runtime: HiSparseRuntime) -> Any:
        return torch.ops._C_cache_ops

    def create_ipc_event(self) -> Any:
        return torch.xpu.Event(interprocess=True)

    def export_event(self, event: Any) -> Any:
        return event.ipc_handle()

    def import_event(self, device: torch.device, handle: Any) -> Any:
        return torch.xpu.Event.from_ipc_handle(device, handle)

    def is_current_stream_capturing(self) -> bool:
        return torch.xpu.is_current_stream_capturing()

    def swap_blocks_batch(
        self, src: torch.Tensor, dst: torch.Tensor, sizes: torch.Tensor
    ) -> None:
        from vllm import _custom_ops as ops

        # Same bits: descriptors hold int64_address() values.
        ops.swap_blocks_batch(
            src.view(torch.uint64), dst.view(torch.uint64), sizes.view(torch.uint64)
        )


def get_hisparse_backend() -> HiSparseBackend:
    backend_cls = current_platform.get_hisparse_backend_cls()
    if backend_cls is None:
        raise RuntimeError("The current platform does not support HiSparse.")
    return _get_hisparse_backend(backend_cls)


@cache
def _get_hisparse_backend(backend_cls: str) -> HiSparseBackend:
    return resolve_obj_by_qualname(backend_cls)()
