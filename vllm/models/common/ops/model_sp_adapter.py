# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-local configuration for the common sequence-parallel runtime."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from typing import Any

from torch import nn

from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.comm_hook import (
    CommHook,
    PostCommHook,
    PreCommHook,
    SPExecutionContext,
)
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.model_executor.layers.sp_hooks import PlainSPHook, SPProjectionHook
from vllm.models.common.ops.sequence_parallel import sp_all_gather
from vllm.models.common.ops.sp_linear import configure_sp_projection

ForwardArgs = tuple[tuple[Any, ...], dict[str, Any]]


def _get_argument(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    name: str,
    index: int,
    default: Any = None,
) -> Any:
    if len(args) > index:
        return args[index]
    return kwargs.get(name, default)


def _replace_argument(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    name: str,
    index: int,
    value: Any,
) -> ForwardArgs:
    if len(args) > index:
        return (*args[:index], value, *args[index + 1 :]), kwargs
    return args, {**kwargs, name: value}


def _get_sp_num_tokens() -> int | None:
    if not is_forward_context_available():
        return None
    batch_descriptor = get_forward_context().batch_descriptor
    return batch_descriptor.num_tokens if batch_descriptor is not None else None


class SPRuntime:
    """Register model modules with the common SP execution machinery."""

    def __init__(self, sp_num_tokens: Callable[[], int | None] | None = None) -> None:
        self.sp_num_tokens = sp_num_tokens or _get_sp_num_tokens
        self._registered_modules: set[nn.Module] = set()

    def _check_not_registered(self, module: nn.Module) -> None:
        if module in self._registered_modules:
            raise ValueError(f"SP hooks are already registered for {module}")
        self._registered_modules.add(module)

    def register_projection(
        self,
        projection: ColumnParallelLinear | RowParallelLinear,
        hook: SPProjectionHook,
    ) -> None:
        if not isinstance(projection, (ColumnParallelLinear, RowParallelLinear)):
            raise TypeError("SP projections must be column- or row-parallel linears")
        self._check_not_registered(projection)
        configure_sp_projection(projection, hook, self.sp_num_tokens)

    def register_module(
        self,
        module: nn.Module,
        *,
        pre_hook: PreCommHook | None = None,
        post_hook: PostCommHook | None = None,
    ) -> None:
        """Attach model-defined pre/post hooks to any module instance."""
        if pre_hook is None and post_hook is None:
            raise ValueError("register_module requires a pre_hook or post_hook")
        self._check_not_registered(module)
        comm_hook = getattr(module, "comm_hook", None)
        if not isinstance(comm_hook, CommHook):
            comm_hook = CommHook.install(module)
        comm_hook.configure(pre_hook, post_hook, self.sp_num_tokens)

    def register_model(
        self,
        model: nn.Module,
        model_arch: str | None = None,
        *,
        pre_hook: PreCommHook | None = None,
        post_hook: PostCommHook | None = None,
    ) -> None:
        """Apply a registered adapter or attach model-level SP hooks."""
        if model_arch is not None:
            if pre_hook is not None or post_hook is not None:
                raise ValueError("model_arch cannot be combined with model-level hooks")
            adapter_cls = MODEL_SP_ADAPTERS.get(model_arch)
            if adapter_cls is not None:
                adapter_cls().apply(model, self)
            return
        self.register_module(model, pre_hook=pre_hook, post_hook=post_hook)


class ModelSPAdapter(PluggableLayer, ABC):
    """Concentrate a model's SP policies and custom hooks in one adapter."""

    @abstractmethod
    def configure(self, model: nn.Module, runtime: SPRuntime) -> None:
        """Register projection and custom module hooks with `runtime`."""

    def apply(self, model: nn.Module, runtime: SPRuntime) -> SPRuntime:
        self.configure(model, runtime)
        return runtime


class TemplateSPAdapter(ModelSPAdapter):
    """Template wiring for the common decoder-layer SP layout.

    Covers the standard transformer: `projection_names` projections are
    registered with the selected projection hook, and the
    `attention_names` modules gather sharded sequences back to full
    tokens in a pre-hook. Models inherit and re-select the pieces via
    the class attributes, or override the `find_*`/hook methods when
    their layout differs. Models that shard sequences statically should
    additionally register a model/decoder pre-hook that activates
    `context.sp_active` (and sets `context.num_tokens`) for the whole
    SP region.
    """

    projection_hook: type[SPProjectionHook] = PlainSPHook
    projection_names: tuple[str, ...] = ("o_proj", "gate_up_proj", "down_proj")
    attention_names: tuple[str, ...] = ("self_attn",)
    positions_arg: tuple[str, int] = ("positions", 0)
    hidden_states_arg: tuple[str, int] = ("hidden_states", 1)

    def configure(self, model: nn.Module, runtime: SPRuntime) -> None:
        for projection in self.find_sp_projections(model):
            runtime.register_projection(projection, self.create_projection_hook())
        for attention in self.find_attention_modules(model):
            runtime.register_module(attention, pre_hook=self.attention_pre_hook)

    def create_projection_hook(self) -> SPProjectionHook:
        return self.projection_hook()

    def find_sp_projections(
        self, model: nn.Module
    ) -> Iterable[ColumnParallelLinear | RowParallelLinear]:
        projections: set[nn.Module] = set()
        for module in model.modules():
            for name in self.projection_names:
                projection = getattr(module, name, None)
                if (
                    isinstance(projection, (ColumnParallelLinear, RowParallelLinear))
                    and projection not in projections
                ):
                    projections.add(projection)
                    yield projection

    def find_attention_modules(self, model: nn.Module) -> Iterable[nn.Module]:
        attentions: set[nn.Module] = set()
        for module in model.modules():
            for name in self.attention_names:
                attention = getattr(module, name, None)
                if isinstance(attention, nn.Module) and attention not in attentions:
                    attentions.add(attention)
                    yield attention

    def attention_pre_hook(
        self,
        module: nn.Module,
        context: SPExecutionContext,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> ForwardArgs | None:
        """Gather the sharded sequence back to full tokens for attention."""
        hidden_name, hidden_index = self.hidden_states_arg
        hidden_states = _get_argument(args, kwargs, hidden_name, hidden_index)
        if not context.sp_active:
            context.sp_active = context.num_tokens is not None and (
                hidden_states.shape[0] < context.num_tokens
            )
        if not context.sp_active:
            return None
        pos_name, pos_index = self.positions_arg
        positions = _get_argument(args, kwargs, pos_name, pos_index)
        full_num_tokens = (
            positions.shape[0] if positions is not None else context.num_tokens
        )
        assert full_num_tokens is not None
        context.metadata["full_num_tokens"] = full_num_tokens
        hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
        return _replace_argument(args, kwargs, hidden_name, hidden_index, hidden_states)


MODEL_SP_ADAPTERS: dict[str, type[ModelSPAdapter]] = {}


def register_model_sp_adapter(
    model_arch: str,
) -> Callable[[type[ModelSPAdapter]], type[ModelSPAdapter]]:
    """Register an adapter class for a model architecture."""

    def decorator(adapter_cls: type[ModelSPAdapter]) -> type[ModelSPAdapter]:
        MODEL_SP_ADAPTERS[model_arch] = adapter_cls
        return adapter_cls

    return decorator
