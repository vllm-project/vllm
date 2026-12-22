# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pluggable sleep-mode backends (RFC #34303).

vLLM's sleep/wake-up today is hard-wired to `CuMemAllocator`: the GPU worker
calls `allocator.sleep(...)` / `allocator.wake_up(...)` directly. RFC #34303
proposes additional mechanisms for freeing and restoring GPU state - CUDA
process checkpoint, CRIU, durable snapshot/restore - that share the *dispatch*
(`/sleep` endpoint -> engine -> executor -> worker) but differ in *mechanism*
and in which resources they preserve (NCCL communicators, compiled kernels,
CUDA graphs, survival across process restart).

This module introduces a thin backend abstraction so those mechanisms can be
selected by name without changing the public API. The default `cumem` backend
wraps today's `CuMemAllocator` path 1:1, so existing users see no behavior
change. The factory mirrors `KVConnectorFactory` and lets third-party
backends register through a `vllm.general_plugins` entry point at import time.
"""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection
from typing import TYPE_CHECKING

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config.model import ModelConfig
    from vllm.device_allocator import MemAllocator
    from vllm.device_allocator.cumem import CuMemAllocator

logger = init_logger(__name__)


class SleepModeBackend(ABC):
    """Interface for a mechanism that frees and restores GPU state.

    A backend owns the *mechanism* of suspend/resume. The dispatch path
    (`/sleep` endpoint -> engine -> executor -> worker) is shared across all
    backends and lives outside this class.
    """

    @classmethod
    def supports_graph_offload(cls) -> bool:
        """Whether capture can use a pool managed by this backend."""
        return False

    def graph_pool_allocator(self) -> CuMemAllocator:
        """Return the allocator that owns captured graphs across sleep."""
        raise NotImplementedError

    @abstractmethod
    def suspend(self, discardable: Collection[int] = ()) -> None:
        """Free GPU state, so that `resume` restores it at the same addresses.

        `discardable` holds the storage addresses of the tensors the caller
        rewrites after `resume`, so they need no backup: the parameters not
        selected for preservation at level 2, nothing at level 1. A backend
        doesn't need to know the level. KV cache and workspace scratch are never
        restored.
        """
        raise NotImplementedError

    @abstractmethod
    def resume(self, tags: list[str] | None = None) -> None:
        """Restore previously-suspended GPU state.

        `tags` optionally limits which tagged allocations are restored
        (e.g. `["weights"]` or `["kv_cache"]`).
        """
        raise NotImplementedError

    def discard(self, tags: tuple[str, ...]) -> None:
        """Discard selected tagged allocations without preserving contents."""
        raise RuntimeError(
            f"Sleep-mode backend {type(self).__name__!r} does not support "
            "selective discard."
        )

    @classmethod
    def is_supported(cls) -> bool:
        """Whether this backend can run on the current platform/driver."""
        return True


class CuMemBackend(SleepModeBackend):
    """Default backend.

    Wraps the platform sleep-mode allocator, `CuMemAllocator` on CUDA and
    `XpuMemAllocator` on XPU. Suspend offloads per allocation between GPU and
    host, with NCCL buffers left untouched (they are outside the allocator pool).
    """

    @classmethod
    def supports_graph_offload(cls) -> bool:
        from vllm.platforms import current_platform

        return current_platform.is_cuda_alike()

    def graph_pool_allocator(self) -> CuMemAllocator:
        from typing import cast

        return cast("CuMemAllocator", self._get_allocator())

    def _get_allocator(self) -> MemAllocator:
        """Return the platform allocator used by this backend.

        Downstream subclasses may override this method to provide an allocator
        that implements the `MemAllocator` protocol.
        """
        from vllm.device_allocator import get_mem_allocator_instance

        return get_mem_allocator_instance()

    def suspend(self, discardable: Collection[int] = ()) -> None:
        self._get_allocator().sleep(("weights", "runtime", "cudagraph"), discardable)

    def resume(self, tags: list[str] | None = None) -> None:
        self._get_allocator().wake_up(tags)

    def discard(self, tags: tuple[str, ...]) -> None:
        self._get_allocator().discard(tags)


class SleepModeBackendFactory:
    """Registry and resolver for sleep-mode backends.

    Mirrors `KVConnectorFactory`: lazy module/class registration and a
    built-in registry populated at import time. Third-party backends register
    the same way from a `vllm.general_plugins` entry point.
    """

    _registry: dict[str, Callable[[], type[SleepModeBackend]]] = {}

    @classmethod
    def register_backend(cls, name: str, module_path: str, class_name: str) -> None:
        """Register a backend with a lazy-loading module and class name."""
        if name in cls._registry:
            raise ValueError(f"Sleep-mode backend '{name}' is already registered.")

        def loader() -> type[SleepModeBackend]:
            module = importlib.import_module(module_path)
            return getattr(module, class_name)

        cls._registry[name] = loader

    @classmethod
    def get_backend_class(cls, name: str) -> type[SleepModeBackend]:
        """Resolve a registered backend class by name."""
        if name not in cls._registry:
            available = ", ".join(sorted(cls._registry)) or "<none>"
            raise ValueError(
                f"Unsupported sleep-mode backend '{name}'. "
                f"Registered backends: {available}."
            )
        return cls._registry[name]()

    @classmethod
    def create_backend(cls, model_config: ModelConfig) -> SleepModeBackend:
        """Instantiate the backend selected by `model_config`."""
        name = model_config.sleep_mode_backend
        backend_cls = cls.get_backend_class(name)
        if not backend_cls.is_supported():
            raise ValueError(
                f"Sleep-mode backend '{name}' is not supported on this platform."
            )
        logger.info("Using sleep-mode backend: %s", name)
        return backend_cls()


# Register built-in backends here. Registration is lazy: only the module for the
# selected backend is imported. Third-party backends (CUDA checkpoint, CRIU,
# durable snapshot) register the same way through a vllm.general_plugins entry
# point, without changes to vLLM core.
SleepModeBackendFactory.register_backend(
    "cumem",
    "vllm.device_allocator.sleep_mode_backend",
    "CuMemBackend",
)
