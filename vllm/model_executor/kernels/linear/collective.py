# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Shared lifecycle interface for fused collective + linear kernels.

A collective linear kernel fuses a tensor-parallel collective (all-gather or
reduce-scatter) with the adjacent GEMM of a parallel linear layer. Selection
happens once at layer construction: `can_implement` covers everything fixed
for the layer (quant method, weight format, dtype, topology), `initialize`
sets up workspaces and rendezvous, and `should_run` re-checks only
runtime-dependent conditions on each forward.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import torch

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.model_executor.layers.linear import LinearBase

logger = init_logger(__name__)


class CollectiveLinearKernel(ABC):
    """A fused collective + GEMM bound to one parallel linear layer."""

    @classmethod
    @abstractmethod
    def can_implement(cls, layer: "LinearBase", vllm_config: "VllmConfig") -> bool:
        """Whether this kernel can ever run `layer`.

        Static, init-time check: quant method, weight format and dtype, tensor
        dimensions and layout, TP group capabilities and symmetric-memory
        availability. Must not be repeated on the forward path.
        """

    def initialize(self, layer: "LinearBase", vllm_config: "VllmConfig") -> bool:
        """Set up workspaces, symmetric memory and rendezvous for `layer`.

        Returns False when setup fails; the factory then tries the next
        candidate. The default implementation needs no setup.
        """
        return True

    @abstractmethod
    def should_run(
        self, x: torch.Tensor, forward_context: "ForwardContext | None"
    ) -> bool:
        """Whether to run the fused path for this forward.

        Runtime-only checks: token threshold, graph capture state and whether
        the input is already gathered. Static properties belong in
        `can_implement`.
        """

    @abstractmethod
    def __call__(self, x: torch.Tensor, layer: "LinearBase") -> torch.Tensor:
        """Run the fused collective + GEMM.

        The result replaces both the collective and the layer's
        `quant_method.apply` GEMM; the layer must not run either again.
        """

    def warmup(self) -> None:
        """Compile or otherwise warm up backend kernels. Default is a no-op."""
        return None


@dataclass
class _KernelRegistration:
    kernel_cls: type[CollectiveLinearKernel]
    priority: int
    model_types: frozenset[str] | None
    index: int


class CollectiveLinearFactory:
    """Base class for the AGMM/MMRS factories, selecting one kernel per layer.

    Registrations carry an explicit priority and an optional set of model
    types. Selection is deterministic: eligible kernels (generic, or
    registered for the running model type) are tried highest-priority first;
    at equal priority a model-specific kernel wins over a generic one, and
    remaining ties break by registration order. Built-in kernels are
    registered by `_ensure_defaults`, an explicit idempotent step run on the
    first `create` call, so selection never depends on import order.
    """

    _registrations: ClassVar[list[_KernelRegistration]]
    _defaults_registered: ClassVar[bool]

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        cls._registrations = []
        cls._defaults_registered = False

    @classmethod
    def register(
        cls,
        kernel_cls: type[CollectiveLinearKernel],
        *,
        priority: int = 0,
        model_types: set[str] | frozenset[str] | None = None,
    ) -> None:
        """Register a kernel candidate.

        `model_types` restricts the kernel to those HF model types; None
        registers a generic backend kernel. Higher `priority` is selected
        first.
        """
        registrations = cls._registrations
        registrations.append(
            _KernelRegistration(
                kernel_cls,
                priority,
                None if model_types is None else frozenset(model_types),
                len(registrations),
            )
        )

    @classmethod
    def create(
        cls, layer: "LinearBase", vllm_config: "VllmConfig"
    ) -> CollectiveLinearKernel | None:
        """Create the best kernel for `layer`, or None to keep the unfused path."""
        cls._ensure_defaults()
        model_type = getattr(
            vllm_config.model_config.hf_text_config, "model_type", None
        )
        eligible = [
            r
            for r in cls._registrations
            if r.model_types is None or model_type in r.model_types
        ]
        eligible.sort(key=lambda r: (-r.priority, r.model_types is None, r.index))
        for registration in eligible:
            kernel_cls = registration.kernel_cls
            if not kernel_cls.can_implement(layer, vllm_config):
                continue
            kernel = kernel_cls()
            if kernel.initialize(layer, vllm_config):
                logger.debug(
                    "Selected %s kernel %s for %s",
                    cls.__name__,
                    kernel_cls.__name__,
                    getattr(layer, "prefix", "<unnamed>"),
                )
                return kernel
        return None

    @classmethod
    def _ensure_defaults(cls) -> None:
        if cls._defaults_registered:
            return
        cls._defaults_registered = True
        cls._register_defaults()

    @classmethod
    @abstractmethod
    def _register_defaults(cls) -> None:
        """Register the factory's built-in backend kernels."""
