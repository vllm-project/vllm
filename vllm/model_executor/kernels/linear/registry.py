# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Registry selecting fused collective-linear kernels per layer.

Registrations carry an explicit priority and an optional set of model types.
Selection is deterministic: eligible kernels (generic, or registered for the
running model type) are tried highest-priority first; at equal priority a
model-specific kernel wins over a generic one, and remaining ties break by
registration order.

Built-in kernels are registered through `_ensure_defaults`, an explicit
idempotent step run on the first `create` call, so selection never depends on
the import order of backend modules. This registry is the selection mechanism
behind `DefaultAGMMFactory` / `DefaultMMRSFactory`; models with their own
fused kernels inject a custom `AGMMFactory` / `MMRSFactory` into the linear
layer instead of registering here.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.kernels.linear.collective import CollectiveLinearKernel
    from vllm.model_executor.layers.linear import LinearBase

logger = init_logger(__name__)

CollectiveKind = Literal["agmm", "mmrs"]


@dataclass
class _Registration:
    kernel_cls: type["CollectiveLinearKernel"]
    priority: int
    model_types: frozenset[str] | None
    index: int


class LinearKernelRegistry:
    _registrations: dict[CollectiveKind, list[_Registration]] = {
        "agmm": [],
        "mmrs": [],
    }
    _defaults_registered = False

    @classmethod
    def register(
        cls,
        kind: CollectiveKind,
        kernel_cls: type["CollectiveLinearKernel"],
        *,
        priority: int = 0,
        model_types: set[str] | frozenset[str] | None = None,
    ) -> None:
        """Register `kernel_cls` for `kind` ("agmm" or "mmrs").

        `model_types` restricts the kernel to those HF model types; None
        registers a generic backend kernel. Higher `priority` is selected
        first.
        """
        registrations = cls._registrations[kind]
        registrations.append(
            _Registration(
                kernel_cls,
                priority,
                None if model_types is None else frozenset(model_types),
                len(registrations),
            )
        )

    @classmethod
    def create(
        cls,
        kind: CollectiveKind,
        layer: "LinearBase",
        vllm_config: "VllmConfig",
    ) -> "CollectiveLinearKernel | None":
        """Create the best kernel for `layer`, or None to keep the unfused path."""
        cls._ensure_defaults()
        model_type = getattr(
            vllm_config.model_config.hf_text_config, "model_type", None
        )
        eligible = [
            r
            for r in cls._registrations[kind]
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
                    kind,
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
        from vllm.model_executor.kernels.linear.agmm import SymmMemAGMMKernel
        from vllm.model_executor.kernels.linear.mmrs import GemmRsArMMRSKernel

        cls.register("agmm", SymmMemAGMMKernel, priority=0)
        cls.register("mmrs", GemmRsArMMRSKernel, priority=0)
