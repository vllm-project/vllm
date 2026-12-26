# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import atexit
import gc
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any

import torch

from vllm.device_allocator import (
    DEFERRABLE_TAGS,
    AllocationData,
    HandleType,
)
from vllm.device_allocator.cumem import CuMemAllocator
from vllm.logger import init_logger
from vllm.utils.torch_utils import PIN_MEMORY

logger = init_logger(__name__)

MEMCPY_HOST_TO_DEVICE = 0
MEMCPY_DEVICE_TO_HOST = 1
MEMCPY_DEVICE_TO_DEVICE = 2

xpumem_available = False
xpumem_allocator: Any = None

try:
    from vllm_xpu_kernels import xpumem_allocator as _xpumem_allocator

    xpumem_allocator = _xpumem_allocator
    xpumem_available = True
except ImportError:
    xpumem_allocator = None


def _xpu_memory_module() -> Any:
    mem_mod = getattr(torch.xpu, "memory", None)
    if mem_mod is None:
        raise RuntimeError("torch.xpu.memory is not available")
    return mem_mod


def _supports_xpu_mem_pool(mem_mod: Any) -> bool:
    return hasattr(mem_mod, "MemPool") and hasattr(mem_mod, "use_mem_pool")


def _xpu_memcpy_sync(
    dst_ptr: int,
    src_ptr: int,
    n_bytes: int,
    kind: int,
    device: int,
) -> None:
    def _to_i64_ptr(ptr: int) -> int:
        # torch custom-op `int` arguments are signed int64.
        # data_ptr() may return a uint64 value above 2^63-1, so normalize it.
        return ptr if ptr < (1 << 63) else ptr - (1 << 64)

    torch.ops._C.xpu_memcpy_sync(
        _to_i64_ptr(dst_ptr),
        _to_i64_ptr(src_ptr),
        n_bytes,
        kind,
        device,
    )


def get_pluggable_allocator(
    python_malloc_fn: Callable[[HandleType], None],
    python_free_func: Callable[[int], HandleType],
) -> Any:
    if not xpumem_available or xpumem_allocator is None:
        raise RuntimeError("xpumem allocator extension is not available")

    xpumem_allocator.init_module(python_malloc_fn, python_free_func)
    mem_mod = _xpu_memory_module()
    alloc_cls = getattr(mem_mod, "XPUPluggableAllocator", None)
    if alloc_cls is None:
        raise RuntimeError("torch.xpu.memory.XPUPluggableAllocator is not available")

    lib_name = xpumem_allocator.__file__
    return alloc_cls(lib_name, "my_malloc", "my_free")


def create_and_allocate(allocation_handle: HandleType) -> None:
    if not xpumem_available or xpumem_allocator is None:
        raise RuntimeError("xpumem allocator extension is not available")
    xpumem_allocator.python_create_and_allocate(*allocation_handle)


def unmap_and_release(allocation_handle: HandleType) -> None:
    if not xpumem_available or xpumem_allocator is None:
        raise RuntimeError("xpumem allocator extension is not available")
    xpumem_allocator.python_unmap_and_release(*allocation_handle)


@contextmanager
def use_memory_pool_with_allocator(
    python_malloc_fn: Callable[[HandleType], None],
    python_free_func: Callable[[int], HandleType],
) -> Generator[tuple[Any, Any]]:
    mem_mod = _xpu_memory_module()
    if not _supports_xpu_mem_pool(mem_mod):
        raise RuntimeError(
            "torch.xpu.memory MemPool APIs are not available "
            "(need MemPool and use_mem_pool)."
        )
    new_alloc = get_pluggable_allocator(python_malloc_fn, python_free_func)
    mem_pool = mem_mod.MemPool(new_alloc._allocator)
    with mem_mod.use_mem_pool(mem_pool):
        yield mem_pool, new_alloc


class XpuMemAllocator(CuMemAllocator):
    """A singleton pluggable allocator helper for XPU.

    Note:
    Sleep will offload selected payloads to CPU or discard and unmap XPU
    physical memory. Wake-up remaps physical memory back to the same
    reserved virtual address and restores payload.

    """

    instance: CuMemAllocator | None = None
    default_tag: str = "default"

    @staticmethod
    def get_instance() -> "XpuMemAllocator":
        assert xpumem_available, "xpumem allocator is not available"
        if XpuMemAllocator.instance is None:
            XpuMemAllocator.instance = XpuMemAllocator()
            # Ensure MemPool/allocator wrappers are released before interpreter
            # finalization tears down XPU runtime internals.
            atexit.register(XpuMemAllocator._shutdown_singleton)
        assert isinstance(XpuMemAllocator.instance, XpuMemAllocator)
        return XpuMemAllocator.instance

    @staticmethod
    def _shutdown_singleton() -> None:
        instance = XpuMemAllocator.instance
        if instance is None:
            return
        try:
            instance.release_pools()
        except Exception:
            logger.exception("XpuMemAllocator singleton shutdown failed")

    def __init__(self):
        super().__init__()
        self._pending_allocators: list[Any] = []

    def _python_malloc_callback(self, allocation_handle: HandleType) -> None:
        ptr = allocation_handle[2]
        self.pointer_to_data[ptr] = AllocationData(allocation_handle, self.current_tag)
        logger.debug(
            "Allocated %s bytes for %s at %s",
            allocation_handle[1],
            self.current_tag,
            ptr,
        )

    def _python_free_callback(self, ptr: int) -> HandleType:
        data = self.pointer_to_data.pop(ptr)
        data.cpu_backup_tensor = None
        logger.debug("Freed %s bytes for %s at %s", data.handle[1], data.tag, ptr)
        return data.handle

    def _put_to_sleep(self, ptr: int, data: AllocationData, offload: bool) -> None:
        device, size_in_bytes, _, _ = data.handle
        if offload:
            if not data.needs_restore:
                if data.cpu_backup_tensor is None:
                    data.cpu_backup_tensor = torch.empty(
                        size_in_bytes,
                        dtype=torch.uint8,
                        device="cpu",
                        pin_memory=PIN_MEMORY,
                    )
                cpu_ptr = data.cpu_backup_tensor.data_ptr()
                _xpu_memcpy_sync(
                    cpu_ptr, ptr, size_in_bytes, MEMCPY_DEVICE_TO_HOST, device
                )
        else:
            data.cpu_backup_tensor = None
        unmap_and_release(data.handle)
        data.is_asleep = True
        data.needs_restore = False

    def wake_up(self, tags: list[str] | None = None) -> None:
        for ptr, data in list(self.pointer_to_data.items()):
            if ptr not in self.pointer_to_data:
                continue
            if not (data.is_asleep or data.needs_restore):
                continue
            if (
                tags is not None
                and data.tag not in tags
                and data.tag in DEFERRABLE_TAGS
            ):
                continue
            if data.is_asleep:
                create_and_allocate(data.handle)
                data.is_asleep = False
                data.needs_restore = True
            if data.cpu_backup_tensor is not None:
                device, size_in_bytes, _, _ = data.handle
                _xpu_memcpy_sync(
                    ptr,
                    data.cpu_backup_tensor.data_ptr(),
                    size_in_bytes,
                    MEMCPY_HOST_TO_DEVICE,
                    device,
                )
            data.needs_restore = False

    def release_pools(self) -> None:
        """Release pools, retaining allocators until their allocations are freed."""
        if not self.allocator_and_pools and not self._pending_allocators:
            return

        pool_entries = [e for es in self.allocator_and_pools.values() for e in es]
        self.allocator_and_pools.clear()

        mem_pools = [entry[0] for entry in pool_entries]
        # Live tensors can outlast their MemPool wrappers. Keep allocators alive
        # across calls so deferred frees cannot invoke a destroyed allocator.
        self._pending_allocators.extend(entry[1] for entry in pool_entries)
        pool_entries.clear()

        xpu_sync = getattr(torch.xpu, "synchronize", None)
        if callable(xpu_sync):
            try:
                xpu_sync()
            except Exception:
                logger.debug("torch.xpu.synchronize() failed during release_pools")

        mem_pools.clear()
        gc.collect()
        torch.xpu.empty_cache()

        # Free callbacks remove allocation records, including cached blocks.
        # If any remain, a later release_pools() call must retry this cleanup.
        if not self.pointer_to_data:
            self._pending_allocators.clear()

    @contextmanager
    def use_memory_pool(self, tag: str | None = None):
        if tag is None:
            tag = XpuMemAllocator.default_tag

        old_tag = self.current_tag
        self.current_tag = tag
        try:
            with use_memory_pool_with_allocator(
                self.python_malloc_callback,
                self.python_free_callback,
            ) as data:
                # Keep every entry's pool alive (pytorch/pytorch#146431).
                self.allocator_and_pools.setdefault(tag, []).append(data)
                yield
        finally:
            self.current_tag = old_tag

    def release_cudagraph_pool(self) -> None:
        # Drop the old pool ID but keep allocators alive for deferred frees.
        entries = self.allocator_and_pools.pop("cudagraph", [])
        self._pending_allocators.extend(allocator for _, allocator in entries)
        entries.clear()

    @contextmanager
    def cudagraph_pool(self) -> Generator[tuple[int, int]]:
        """Share a sleep-managed pool across captures without changing the
        enclosing memory pool's allocation tag after capture.
        """
        if "cudagraph" not in self.allocator_and_pools:
            allocator = get_pluggable_allocator(
                self.python_malloc_callback, self.python_free_callback
            )
            pool = _xpu_memory_module().MemPool(allocator._allocator)
            self.allocator_and_pools["cudagraph"] = [(pool, allocator)]
        old_tag = self.current_tag
        self.current_tag = "cudagraph"
        try:
            yield self.allocator_and_pools["cudagraph"][0][0].id
        finally:
            self.current_tag = old_tag
