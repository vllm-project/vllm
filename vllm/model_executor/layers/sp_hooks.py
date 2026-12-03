# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Communication policies for sequence-parallel projection layers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch

from vllm.distributed import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.comm_hook import SPExecutionContext
from vllm.models.common.ops.sequence_parallel import sp_all_gather, sp_reduce_scatter

if TYPE_CHECKING:
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.models.common.ops.sp_linear import SPLinearBoundary


def _get_forward_input(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> torch.Tensor:
    if args:
        return args[0]
    return next(iter(kwargs.values()))


def _replace_forward_input(
    args: tuple[Any, ...], kwargs: dict[str, Any], x: torch.Tensor
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    if args:
        return (x, *args[1:]), kwargs
    input_name = next(iter(kwargs))
    return args, {**kwargs, input_name: x}


def _map_output(output: Any, fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    if isinstance(output, tuple):
        return fn(output[0]), output[1]
    return fn(output)


class SPProjectionHook(ABC):
    """Customizable communication hook bound to one projection."""

    requires_unquantized_input = False

    def __init__(self) -> None:
        self.layer: LinearBase | None = None
        self.boundary: SPLinearBoundary | None = None
        self._is_column = False

    def bind(self, layer: LinearBase) -> None:
        from vllm.model_executor.layers.linear import (
            ColumnParallelLinear,
            RowParallelLinear,
        )

        if self.layer is not None:
            raise ValueError("An SP projection hook instance can only be bound once")
        if not isinstance(layer, (ColumnParallelLinear, RowParallelLinear)):
            raise TypeError("SP projections must be column- or row-parallel linears")
        self.layer = layer
        self._is_column = isinstance(layer, ColumnParallelLinear)
        self.boundary = self.create_boundary(layer)

    def create_boundary(self, layer: LinearBase) -> SPLinearBoundary | None:
        return None

    @abstractmethod
    def pre(
        self,
        layer: LinearBase,
        context: SPExecutionContext,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
        pass

    @abstractmethod
    def post(
        self,
        layer: LinearBase,
        context: SPExecutionContext,
        output: Any,
    ) -> Any:
        pass


class TPOnlyHook(SPProjectionHook):
    """Keep regular TP communication regardless of SP availability."""

    def pre(
        self,
        layer: LinearBase,
        context: SPExecutionContext,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
        return args, kwargs

    def post(
        self,
        layer: LinearBase,
        context: SPExecutionContext,
        output: Any,
    ) -> Any:
        if getattr(layer, "gather_output", False) and layer.tp_size > 1:
            return _map_output(output, tensor_model_parallel_all_gather)
        if (
            not context.skip_tp_reduce
            and getattr(layer, "reduce_results", False)
            and layer.tp_size > 1
        ):
            return _map_output(output, tensor_model_parallel_all_reduce)
        return output


class PlainSPHook(TPOnlyHook):
    """Run regular SP collectives when active, otherwise regular TP."""

    requires_unquantized_input = True

    def pre(
        self,
        layer: LinearBase,
        context: SPExecutionContext,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
        x = _get_forward_input(args, kwargs)
        context.sp_active = context.num_tokens is not None and (
            x.shape[0] < context.num_tokens
        )
        if not context.sp_active:
            return args, kwargs

        assert context.num_tokens is not None
        if self._is_column:
            gathered = sp_all_gather(x)[: context.num_tokens]
            return _replace_forward_input(args, kwargs, gathered)
        context.skip_tp_reduce = True
        return args, kwargs

    def post(
        self,
        layer: LinearBase,
        context: SPExecutionContext,
        output: Any,
    ) -> Any:
        output = super().post(layer, context, output)
        if (
            not self._is_column
            and context.sp_active
            and not context.skip_reduce_scatter
        ):
            output = _map_output(output, sp_reduce_scatter)
        return output


class FusedSPHook(PlainSPHook):
    """Run AGMM before a column GEMM or MMRS after a row GEMM."""

    def create_boundary(self, layer: LinearBase) -> SPLinearBoundary:
        from vllm.models.common.ops.sp_linear import _create_sp_linear_boundary

        return _create_sp_linear_boundary(layer)

    def pre(
        self,
        layer: LinearBase,
        context: SPExecutionContext,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
        from vllm.models.common.ops.sp_linear import AGMM, MMRS

        x = _get_forward_input(args, kwargs)
        sp_active = context.num_tokens is not None and x.shape[0] < context.num_tokens
        boundary = self.boundary
        if (
            not sp_active
            or not layer.supports_sp_fusion()
            or boundary is None
            or not boundary.can_fuse(x)
        ):
            return super().pre(layer, context, args, kwargs)

        assert context.num_tokens is not None
        context.sp_active = True
        context.fused_input = x
        if self._is_column:
            assert isinstance(boundary, AGMM)
            context.set_fused_gemm_output(boundary.fused(x, context.num_tokens))
        else:
            assert isinstance(boundary, MMRS)
            context.skip_gemm = True
            context.skip_tp_reduce = True
            context.skip_reduce_scatter = True
        return args, kwargs

    def post(
        self,
        layer: LinearBase,
        context: SPExecutionContext,
        output: Any,
    ) -> Any:
        from vllm.models.common.ops.sp_linear import MMRS

        if not self._is_column and context.skip_gemm:
            assert isinstance(self.boundary, MMRS)
            assert context.fused_input is not None
            assert context.num_tokens is not None
            fused_output = self.boundary.fused(context.fused_input, context.num_tokens)
            context.fused_output = fused_output
            if layer.return_bias:
                output = (
                    fused_output,
                    layer.bias if layer.skip_bias_add else None,
                )
            else:
                output = fused_output
        return super().post(layer, context, output)
