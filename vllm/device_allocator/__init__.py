# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import dataclasses
from collections.abc import Callable, Collection, Iterable, Mapping
from contextlib import AbstractContextManager
from typing import Any, Protocol, TypeAlias

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

# py_device, py_size_or_aligned_size, py_ptr, py_handle
# py_handle has type list[int] on ROCm and int otherwise
HandleType: TypeAlias = tuple[int, int, int, list[int] | int]

# Selective wake may defer only these; any wake restores every other tag.
DEFERRABLE_TAGS: tuple[str, ...] = ("weights", "kv_cache")


@dataclasses.dataclass(slots=True)
class AllocationData:
    handle: HandleType
    tag: str
    cpu_backup_tensor: torch.Tensor | None = None
    is_asleep: bool = False


def discardable_allocations(
    allocator_and_pools: Mapping[str, Iterable[tuple[Any, Any]]],
    tensors: Collection[int],
) -> set[int]:
    """Weights rewritten on wake, and graph pool allocations holding no live tensor."""

    def discardable(tag: str, block: Mapping[str, Any]) -> bool:
        if tag == "cudagraph":
            return block["state"] == "inactive"
        return bool(tensors) and (
            block["state"] == "inactive" or block["address"] in tensors
        )

    return {
        allocation["address"]
        for tag in ("weights", "cudagraph")
        for pool, _ in allocator_and_pools.get(tag, ())
        for allocation in pool.snapshot()
        if all(discardable(tag, block) for block in allocation["blocks"])
    }


def wake_up_allocations(
    pointer_to_data: Mapping[int, AllocationData],
    tags: list[str] | None,
    *,
    create_and_map: Callable[[HandleType], None],
    restore: Callable[[int, AllocationData], None],
    unmap_and_release: Callable[[HandleType], None],
    on_restore_error: Callable[[], None] | None = None,
    on_rollback_error: Callable[[str], None] | None = None,
) -> None:
    """Remap and restore sleeping allocations, rolling back on failure.

    Marks each allocation awake as soon as its mapping exists so a re-entrant
    free (e.g. GC inside a custom copy hook on ROCm) releases its physical
    chunks. On restore failure, clears any non-sticky runtime error, drains
    in-flight device work, and unmaps so a later `wake_up()` can retry. If
    rollback itself fails, skips unsafe unmapping, keeps `is_asleep=False`,
    and reports an unrecoverable error message via `on_rollback_error`.
    """
    for ptr, data in list(pointer_to_data.items()):
        if pointer_to_data.get(ptr) is not data or not data.is_asleep:
            continue
        if tags is not None and data.tag in DEFERRABLE_TAGS and data.tag not in tags:
            continue
        handle = data.handle
        create_and_map(handle)
        data.is_asleep = False
        try:
            restore(ptr, data)
        except BaseException:
            try:
                if on_restore_error is not None:
                    on_restore_error()
                # Drain in-flight async work (chunked async copies or ROCm
                # async memset) before unmapping the backing memory.
                torch.accelerator.synchronize(handle[0])
                if pointer_to_data.get(ptr) is data:
                    unmap_and_release(handle)
                    data.is_asleep = True
            except BaseException as rollback_err:
                logger.error(
                    "Failed to roll back mapping for tag %s during wake_up; "
                    "marking allocator unrecoverable",
                    data.tag,
                    exc_info=rollback_err,
                )
                if on_rollback_error is not None:
                    on_rollback_error(
                        f"Allocator is unrecoverable after wake_up rollback "
                        f"failed for tag {data.tag!r}: {rollback_err!r}"
                    )
                if not isinstance(rollback_err, Exception):
                    raise
            raise


class MemAllocator(Protocol):
    pointer_to_data: dict[int, AllocationData]

    def use_memory_pool(self, tag: str | None = None) -> AbstractContextManager: ...

    def sleep(
        self,
        offload_tags: tuple[str, ...] | str | None = None,
        discardable: Collection[int] = (),
    ) -> None: ...

    def discard(self, tags: tuple[str, ...] | str) -> None: ...

    def wake_up(self, tags: list[str] | None = None) -> None: ...

    def get_current_usage(self) -> int: ...


def get_mem_allocator_instance() -> MemAllocator:
    if current_platform.is_cuda_alike():
        from vllm.device_allocator.cumem import CuMemAllocator

        return CuMemAllocator.get_instance()

    if current_platform.is_xpu():
        from vllm.device_allocator.xpumem import XpuMemAllocator

        return XpuMemAllocator.get_instance()

    raise RuntimeError(
        "Sleep mode allocator is not available on platform "
        f"{type(current_platform).__name__} "
        f"(device_type={current_platform.device_type})."
    )
