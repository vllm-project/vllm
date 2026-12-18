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
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.model_executor.layers.linear import LinearBase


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

        Returns False when setup fails; the registry then tries the next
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
