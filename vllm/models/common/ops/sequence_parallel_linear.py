# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from typing import Any

import torch

from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.models.common.ops.sequence_parallel import (
    can_sp_all_gather_matmul,
    can_sp_matmul_reduce_scatter,
    sp_all_gather,
    sp_all_gather_matmul,
    sp_matmul_reduce_scatter,
    sp_reduce_scatter,
)


class SPLinearKernel:
    """Unfused SP comm+GEMM replacing a boundary linear's `forward`; works for
    any quant method. Subclasses fuse the collective with the GEMM."""

    def __init__(
        self, layer: LinearBase, sp_num_tokens: Callable[[], int | None]
    ) -> None:
        self.is_row = isinstance(layer, RowParallelLinear)
        if isinstance(layer, RowParallelLinear):
            assert layer.input_is_parallel
        else:
            assert isinstance(layer, ColumnParallelLinear)
            assert not layer.gather_output, "SP boundary linears keep TP shards"
        self.layer = layer
        self.layer_forward = layer.forward
        self.sp_num_tokens = sp_num_tokens

    @classmethod
    def can_implement(cls, layer: LinearBase) -> tuple[bool, str | None]:
        return True, None

    def __call__(self, x: torch.Tensor) -> Any:
        num_tokens = self.sp_num_tokens()
        if num_tokens is None:
            return self.layer_forward(x)
        if self.is_row:
            return self.matmul_reduce_scatter(x)
        return self.all_gather_matmul(x, num_tokens)

    def _finish(self, output: torch.Tensor, add_bias: bool = False) -> Any:
        """Return `output` as `layer.forward` would; `add_bias` after fused ops."""
        layer = self.layer
        if add_bias and layer.bias is not None and not layer.skip_bias_add:
            output = output + layer.bias
        if not layer.return_bias:
            return output
        return output, layer.bias if layer.skip_bias_add else None

    def matmul_reduce_scatter(self, x: torch.Tensor) -> Any:
        layer = self.layer
        # As in `RowParallelLinear.forward`: only rank 0 adds the bias.
        bias = None if layer.tp_rank > 0 or layer.skip_bias_add else layer.bias
        output = layer.quant_method.apply(layer, x, bias=bias)
        return self._finish(sp_reduce_scatter(output))

    def all_gather_matmul(self, x: torch.Tensor, num_tokens: int) -> Any:
        return self.layer_forward(sp_all_gather(x)[:num_tokens])


class BF16SPLinearKernel(SPLinearKernel):
    """Symmetric-memory fused comm+GEMM for unquantized linears."""

    all_gather_min_tokens: int | None = None
    reduce_scatter_min_tokens: int | None = None

    @classmethod
    def can_implement(cls, layer: LinearBase) -> tuple[bool, str | None]:
        ok = type(layer.quant_method) is UnquantizedLinearMethod
        return ok, None if ok else "requires an unquantized linear"

    def matmul_reduce_scatter(self, x: torch.Tensor) -> Any:
        weight = self.layer.weight
        if not can_sp_matmul_reduce_scatter(x, weight, self.reduce_scatter_min_tokens):
            return super().matmul_reduce_scatter(x)
        return self._finish(sp_matmul_reduce_scatter(x, weight), add_bias=True)

    def all_gather_matmul(self, x: torch.Tensor, num_tokens: int) -> Any:
        weight = self.layer.weight
        if not can_sp_all_gather_matmul(x, weight, self.all_gather_min_tokens):
            return super().all_gather_matmul(x, num_tokens)
        output = sp_all_gather_matmul(x, weight)[:num_tokens]
        return self._finish(output, add_bias=True)


# Priority order: new quant formats add their kernels ahead of the generic one.
DEFAULT_SP_LINEAR_KERNELS: tuple[type[SPLinearKernel], ...] = (
    BF16SPLinearKernel,
    SPLinearKernel,
)


def init_sp_linear_kernel(
    linear: LinearBase,
    sp_num_tokens: Callable[[], int | None],
    kernels: tuple[type[SPLinearKernel], ...] = DEFAULT_SP_LINEAR_KERNELS,
) -> SPLinearKernel:
    """The first kernel in `kernels` that can implement `linear`."""
    reasons = []
    for kernel_cls in kernels:
        ok, reason = kernel_cls.can_implement(linear)
        if ok:
            return kernel_cls(linear, sp_num_tokens)
        reasons.append(f"{kernel_cls.__name__}: {reason}")
    raise ValueError(f"No SP linear kernel for {linear}: {reasons}")
