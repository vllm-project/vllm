# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.

import dataclasses
from collections.abc import Collection, Iterable, Mapping
from contextlib import AbstractContextManager, nullcontext
from contextvars import ContextVar
from typing import Any, Protocol, TypeAlias

import torch

from vllm.platforms import current_platform

# py_device, py_size_or_aligned_size, py_ptr, py_handle
# py_handle has type list[int] on ROCm and int otherwise
HandleType: TypeAlias = tuple[int, int, int, list[int] | int]

_weight_loading_session: ContextVar[Any] = ContextVar(
    "weight_loading_session", default=None
)


def weight_loading_phase() -> AbstractContextManager:
    session = _weight_loading_session.get()
    return nullcontext() if session is None else session.phase()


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


class MemAllocator(Protocol):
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
