# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sequence-parallel linear boundaries for eager model paths."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import torch
from torch.distributed._symmetric_memory import enable_symm_mem_for_group

from vllm.distributed import (
    get_tp_group,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.logger import init_logger
from vllm.model_executor.custom_op import PluggableLayer, maybe_get_oot_by_class
from vllm.model_executor.layers.comm_hook import SPExecutionContext
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    RowParallelLinear,
    UnquantizedLinearMethod,
    _get_forward_input,
    _replace_forward_input,
)
from vllm.models.common.ops.sequence_parallel import (
    can_sp_all_gather_matmul,
    can_sp_matmul_reduce_scatter,
    sp_all_gather,
    sp_all_gather_matmul,
    sp_matmul_reduce_scatter,
    sp_reduce_scatter,
)

logger = init_logger(__name__)


class SPLinearBoundary(PluggableLayer, ABC):
    """Base for a fused communication and linear operator."""

    def __init__(
        self,
        layer: LinearBase,
        min_tokens: int = 128,
        max_tokens: int | None = None,
    ) -> None:
        super().__init__()
        if min_tokens < 0:
            raise ValueError("min_tokens must be non-negative")
        if max_tokens is not None and max_tokens < min_tokens:
            raise ValueError("max_tokens must be greater than or equal to min_tokens")
        object.__setattr__(self, "layer", layer)
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens

    @classmethod
    def is_supported(cls, layer: LinearBase) -> tuple[bool, str | None]:
        return True, None

    @classmethod
    @abstractmethod
    def create(
        cls,
        layer: LinearBase,
        min_tokens: int = 128,
        max_tokens: int | None = None,
    ) -> "SPLinearBoundary":
        """Create the implementation appropriate for the layer's data type."""

    def can_fuse(self, x: torch.Tensor) -> bool:
        return False

    def fused(self, x: torch.Tensor, num_tokens: int) -> torch.Tensor:
        raise NotImplementedError

    def _add_bias(self, output: torch.Tensor) -> torch.Tensor:
        layer = self.layer
        if layer.bias is not None and not layer.skip_bias_add:
            output = output + layer.bias
        return output


@PluggableLayer.register("sp_all_gather_matmul")
class AGMM(SPLinearBoundary):
    """All-gather + matmul boundary placed before a column-parallel linear."""

    @classmethod
    def create(
        cls,
        layer: LinearBase,
        min_tokens: int = 128,
        max_tokens: int | None = None,
    ) -> SPLinearBoundary:
        for impl_cls in cls.get_implementations():
            supported, reason = impl_cls.is_supported(layer)
            if supported:
                return impl_cls(layer, min_tokens, max_tokens)
            logger.debug("%s not available: %s", impl_cls.__name__, reason)
        raise AssertionError("the base AGMM implementation supports every linear")

    @classmethod
    def get_implementations(cls) -> tuple[type["AGMM"], ...]:
        """Return data-type implementations in priority order."""
        if cls is not AGMM:
            return (cls,)
        return BF16AGMM, AGMM


class BF16AGMM(AGMM):
    """Symmetric-memory AGMM for unquantized BF16 linears."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        enable_symm_mem_for_group(get_tp_group().device_group.group_name)
        super().__init__(*args, **kwargs)

    @classmethod
    def is_supported(cls, layer: LinearBase) -> tuple[bool, str | None]:
        if getattr(layer, "gather_output", False):
            return False, "requires gather_output=False"
        if type(layer.quant_method) is not UnquantizedLinearMethod:
            return False, "requires UnquantizedLinearMethod"
        return True, None

    def can_fuse(self, x: torch.Tensor) -> bool:
        return can_sp_all_gather_matmul(
            x,
            self.layer.weight,
            self.min_tokens,
            self.max_tokens,
        )

    def fused(self, x: torch.Tensor, num_tokens: int) -> torch.Tensor:
        output = sp_all_gather_matmul(x, self.layer.weight)[:num_tokens]
        return self._add_bias(output)


@PluggableLayer.register("sp_matmul_reduce_scatter")
class MMRS(SPLinearBoundary):
    """Matmul + reduce-scatter boundary placed after a row-parallel linear."""

    @classmethod
    def create(
        cls,
        layer: LinearBase,
        min_tokens: int = 128,
        max_tokens: int | None = None,
    ) -> SPLinearBoundary:
        for impl_cls in cls.get_implementations():
            supported, reason = impl_cls.is_supported(layer)
            if supported:
                return impl_cls(layer, min_tokens, max_tokens)
            logger.debug("%s not available: %s", impl_cls.__name__, reason)
        raise AssertionError("the base MMRS implementation supports every linear")

    @classmethod
    def get_implementations(cls) -> tuple[type["MMRS"], ...]:
        """Return data-type implementations in priority order."""
        if cls is not MMRS:
            return (cls,)
        return BF16MMRS, MMRS


class BF16MMRS(MMRS):
    """Symmetric-memory MMRS for unquantized BF16 linears."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        enable_symm_mem_for_group(get_tp_group().device_group.group_name)
        super().__init__(*args, **kwargs)

    @classmethod
    def is_supported(cls, layer: LinearBase) -> tuple[bool, str | None]:
        if not layer.input_is_parallel:
            return False, "requires input_is_parallel=True"
        if type(layer.quant_method) is not UnquantizedLinearMethod:
            return False, "requires UnquantizedLinearMethod"
        return True, None

    def can_fuse(self, x: torch.Tensor) -> bool:
        return can_sp_matmul_reduce_scatter(
            x,
            self.layer.weight,
            self.min_tokens,
            self.max_tokens,
        )

    def fused(self, x: torch.Tensor, num_tokens: int) -> torch.Tensor:
        assert isinstance(self.layer, RowParallelLinear)
        assert self.layer.input_is_parallel
        return self._add_bias(sp_matmul_reduce_scatter(x, self.layer.weight))


def _create_sp_linear_boundary(
    linear: ColumnParallelLinear | RowParallelLinear,
) -> SPLinearBoundary:
    boundary_cls: type[AGMM] | type[MMRS]
    boundary_cls = MMRS if isinstance(linear, RowParallelLinear) else AGMM
    oot_cls = maybe_get_oot_by_class(boundary_cls)
    return oot_cls.create(linear)


def _map_output(output: Any, fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    if isinstance(output, tuple):
        return fn(output[0]), output[1]
    return fn(output)


class SPProjectionHook(ABC):
    """Customizable communication hook bound to one projection."""

    requires_unquantized_input = False

    def __init__(self) -> None:
        self.layer: ColumnParallelLinear | RowParallelLinear | None = None
        self.boundary: SPLinearBoundary | None = None

    def bind(self, layer: ColumnParallelLinear | RowParallelLinear) -> None:
        if self.layer is not None:
            raise ValueError("An SP projection hook instance can only be bound once")
        self.layer = layer
        self.boundary = self.create_boundary(layer)

    def create_boundary(
        self, layer: ColumnParallelLinear | RowParallelLinear
    ) -> SPLinearBoundary | None:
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

    def post(
        self,
        layer: LinearBase,
        context: SPExecutionContext,
        output: Any,
    ) -> Any:
        if isinstance(layer, ColumnParallelLinear):
            if layer.gather_output and layer.tp_size > 1:
                return _map_output(output, tensor_model_parallel_all_gather)
            return output

        assert isinstance(layer, RowParallelLinear)
        if (
            not context.skip_tp_reduce
            and layer.reduce_results
            and layer.tp_size > 1
        ):
            output = _map_output(output, tensor_model_parallel_all_reduce)
        if context.sp_active and not context.skip_reduce_scatter:
            output = _map_output(output, sp_reduce_scatter)
        return output


class PlainSPHook(SPProjectionHook):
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
        if isinstance(layer, ColumnParallelLinear):
            gathered = sp_all_gather(x)[: context.num_tokens]
            return _replace_forward_input(args, kwargs, gathered)
        context.skip_tp_reduce = True
        return args, kwargs


class FusedSPHook(PlainSPHook):
    """Prefer fused SP operators and fall back to regular SP collectives."""

    def create_boundary(
        self, layer: ColumnParallelLinear | RowParallelLinear
    ) -> SPLinearBoundary:
        return _create_sp_linear_boundary(layer)

    def pre(
        self,
        layer: LinearBase,
        context: SPExecutionContext,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
        x = _get_forward_input(args, kwargs)
        sp_active = context.num_tokens is not None and x.shape[0] < context.num_tokens
        if (
            sp_active
            and layer.supports_sp_fusion()
            and self.boundary is not None
            and self.boundary.can_fuse(x)
        ):
            assert context.num_tokens is not None
            context.sp_active = True
            context.fused_input = x
            if isinstance(layer, RowParallelLinear):
                context.skip_tp_reduce = True
                context.skip_reduce_scatter = True
            context.set_fused_gemm_output(self.boundary.fused(x, context.num_tokens))
            return args, kwargs
        return super().pre(layer, context, args, kwargs)


class TPOnlyHook(PlainSPHook):
    """Keep regular TP communication regardless of SP availability."""

    requires_unquantized_input = False

    def pre(
        self,
        layer: LinearBase,
        context: SPExecutionContext,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
        return args, kwargs


def configure_sp_projection(
    linear: ColumnParallelLinear | RowParallelLinear,
    hook: SPProjectionHook,
    sp_num_tokens: Callable[[], int | None],
) -> None:
    hook.bind(linear)
    linear.configure_sp(hook, sp_num_tokens)
    if hook.boundary is not None:
        logger.info_once(
            "SP: using %s with %s.",
            type(hook.boundary).__name__,
            type(linear.quant_method).__name__,
        )


def mark_sp_region(
    entry_after: RowParallelLinear | None,
    exit_before: ColumnParallelLinear | None,
    sp_num_tokens: Callable[[], int | None],
) -> None:
    """Mark the region between two linear layers as sequence-parallel."""
    for linear in (exit_before, entry_after):
        if linear is not None:
            configure_sp_projection(linear, FusedSPHook(), sp_num_tokens)
