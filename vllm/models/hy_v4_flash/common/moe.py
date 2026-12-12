# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared MoE helper modules for HYV4-Flash across hardware backends."""

import torch

from vllm.model_executor.layers.linear import ReplicatedLinear, UnquantizedLinearMethod


class LatentUpProjection(ReplicatedLinear):
    """Routed latent-to-hidden projection.

    When bias-free and unquantized it commutes with the TP sum, so the routed
    and shared outputs share one all-reduce, and it takes the shared output as
    the GEMM's accumulate input instead of a separate add.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        plain = self.bias is None and isinstance(
            self.quant_method, UnquantizedLinearMethod
        )
        self.reduce_commutative = self.accumulates_residual = plain

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, None]:
        if residual is None:
            return super().forward(x)
        assert self.accumulates_residual
        return residual.addmm_(x, self.weight.t()), None
