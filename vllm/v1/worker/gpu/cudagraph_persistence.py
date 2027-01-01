# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persist CUDA graphs through Foundry's versioned vLLM integration.

Without persistence or when Foundry refuses a configuration, vLLM captures
natively. Workers that activated Foundry still join its distributed agreement
even if their own rank fell back before distributed init.
"""

import importlib
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.utils.import_utils import PlaceholderModule

if TYPE_CHECKING:
    import torch

    from vllm.config import VllmConfig

logger = init_logger(__name__)

FOUNDRY_API = "foundry.integration.vllm.api"


def _foundry_api() -> Any:
    # Keep Foundry (and its CUDA extension) out of ordinary vLLM starts.
    try:
        return importlib.import_module(FOUNDRY_API)
    except ImportError:
        return PlaceholderModule(FOUNDRY_API)


class CudaGraphPersistence:
    """Per-process adapter for foundry.integration.vllm.api."""

    def __init__(self, vllm_config: "VllmConfig | None" = None):
        self._vllm_config = vllm_config
        self._api: Any = None
        self.active = False
        if vllm_config is None:
            return
        cc = vllm_config.compilation_config
        mode = cc.cuda_graph_persistence
        if mode is None:
            return
        api = _foundry_api()
        try:
            # The `foundry` extra pins the Foundry release this adapter calls.
            unsupported = api.Unsupported
        except ImportError as e:
            logger.warning(
                "Foundry unavailable (%s). Run uv pip install 'vllm[foundry]'. "
                "Capturing CUDA graphs natively.",
                e,
            )
            return
        try:
            self.active = api.activate(
                mode=mode, config_path=cc.cuda_graph_persistence_config
            )
        except unsupported as e:
            api.deactivate(step=e.step, reason=e.reason, quiet=e.quiet)
            return
        if self.active:
            self._api = api
            logger.info("CUDA graph persistence: %s through Foundry.", mode)

    def configure_subprocess(self) -> AbstractContextManager[None]:
        return self._api.configure_subprocess() if self.active else nullcontext()

    def before_distributed_init(self, vllm_config: "VllmConfig") -> None:
        if self.active:
            try:
                self._api.before_distributed_init(vllm_config)
            except self._api.Unsupported as e:
                self._api.deactivate(step=e.step, reason=e.reason, quiet=e.quiet)
                self.active = False

    def after_distributed_init(self, vllm_config: "VllmConfig") -> None:
        # Every rank joins, also one that refused in before_distributed_init:
        # the ranks agree there and fall back together.
        if self._api is not None:
            self._api.after_distributed_init()
            self.active = self.active and bool(self._api.is_active())

    def before_weight_load(self) -> None:
        if self.active:
            self._api.before_load_model()

    def after_weight_load(self, model: "torch.nn.Module") -> None:
        if self.active:
            self._api.after_load_model(model)

    def record_kv_budget(self, measured: int) -> int:
        if not self.active:
            return measured
        return self._api.record_kv_budget(measured)

    @contextmanager
    def capture_scope(self, kind: str):
        if not self.active:
            yield
            return
        import torch

        with self._api.capture_scope(
            kind,
            vllm_config=self._vllm_config,
            device=torch.device("cuda", torch.accelerator.current_device_index()),
        ):
            yield
        self._api.log_init_summary()

    def capture_one(
        self, desc: Any, forward: Callable[[], Any], pool: Any
    ) -> tuple[Any, Any] | None:
        if not self.active:
            return None
        return self._api.capture_one(desc, forward, pool=pool)

    def capture_one_breakable(
        self,
        key: Any,
        capture_fn: Callable[..., tuple[Any, Any]],
        *,
        pool: Any,
        model: Any,
        input_addresses: list[int],
    ) -> tuple[Any, Any] | None:
        """In place of the capture of one breakable (PIECEWISE) graph entry,
        keyed by its `BatchDescriptor`. `capture_fn(graph_factory=...,
        eager_collectives=...)` runs vLLM's capture with the given segment
        graph class and returns `(capture, output)`; Foundry may also return
        a restored `BreakableCUDAGraphCapture` without calling it. Returns
        `(capture, output)`, or None to capture natively."""
        if not self.active:
            return None
        return self._api.capture_one_breakable(
            key, capture_fn, pool=pool, model=model, input_addresses=input_addresses
        )


_persistence = CudaGraphPersistence()


def get_cuda_graph_persistence() -> CudaGraphPersistence:
    return _persistence


def init_cuda_graph_persistence(vllm_config: "VllmConfig") -> CudaGraphPersistence:
    """Share one activation across all child spawns for this engine."""
    global _persistence
    config = (
        vllm_config if vllm_config.compilation_config.cuda_graph_persistence else None
    )
    if _persistence._vllm_config is not config:
        _persistence = CudaGraphPersistence(config)
    return _persistence
