# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-local configuration for the common sequence-parallel runtime."""

from abc import ABC, abstractmethod
from collections.abc import Callable

from torch import nn

from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.comm_hook import (
    CommHook,
    PostCommHook,
    PreCommHook,
)
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.model_executor.layers.sp_hooks import SPProjectionHook
from vllm.models.common.ops.sp_linear import configure_sp_projection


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


MODEL_SP_ADAPTERS: dict[str, type[ModelSPAdapter]] = {}


def register_model_sp_adapter(
    model_arch: str,
) -> Callable[[type[ModelSPAdapter]], type[ModelSPAdapter]]:
    """Register an adapter class for a model architecture."""

    def decorator(adapter_cls: type[ModelSPAdapter]) -> type[ModelSPAdapter]:
        MODEL_SP_ADAPTERS[model_arch] = adapter_cls
        return adapter_cls

    return decorator
