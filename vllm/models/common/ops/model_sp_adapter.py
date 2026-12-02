# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-local configuration for the common sequence-parallel runtime."""

from abc import ABC, abstractmethod
from collections.abc import Callable

from torch import nn

from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.comm_hook import (
    CommHook,
    PostCommHook,
    PreCommHook,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.fused_moe.runner.moe_sp_hook import MoESPHook
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.model_executor.layers.sp_hooks import SPProjectionHook
from vllm.models.common.ops.sp_linear import configure_sp_projection


class SPRuntime:
    """Register model modules with the common SP execution machinery."""

    def __init__(self, sp_num_tokens: Callable[[], int | None]) -> None:
        self.sp_num_tokens = sp_num_tokens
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

    def register_qkv_projection(
        self, projection: ColumnParallelLinear, hook: SPProjectionHook
    ) -> None:
        self._register_column_projection(projection, hook)

    def register_gate_up_projection(
        self, projection: ColumnParallelLinear, hook: SPProjectionHook
    ) -> None:
        self._register_column_projection(projection, hook)

    def register_o_projection(
        self, projection: RowParallelLinear, hook: SPProjectionHook
    ) -> None:
        self._register_row_projection(projection, hook)

    def register_down_projection(
        self, projection: RowParallelLinear, hook: SPProjectionHook
    ) -> None:
        self._register_row_projection(projection, hook)

    def _register_column_projection(
        self, projection: ColumnParallelLinear, hook: SPProjectionHook
    ) -> None:
        if not isinstance(projection, ColumnParallelLinear):
            raise TypeError("QKV and gate/up projections must be column-parallel")
        self.register_projection(projection, hook)

    def _register_row_projection(
        self, projection: RowParallelLinear, hook: SPProjectionHook
    ) -> None:
        if not isinstance(projection, RowParallelLinear):
            raise TypeError("O and down projections must be row-parallel")
        self.register_projection(projection, hook)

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
        *,
        pre_hook: PreCommHook | None = None,
        post_hook: PostCommHook | None = None,
    ) -> None:
        """Attach model-level SP input/output hooks through `CommHook`."""
        self.register_module(model, pre_hook=pre_hook, post_hook=post_hook)

    def register_moe(
        self,
        runner: MoERunner,
        *,
        hook: MoESPHook,
    ) -> None:
        """Install hooks that the runner invokes around dispatch/combine."""
        if not isinstance(runner, MoERunner):
            raise TypeError("register_moe expects a MoERunner instance")
        self._check_not_registered(runner)
        runner.set_sp_hook(hook, self.sp_num_tokens)


class ModelSPAdapter(PluggableLayer, ABC):
    """Concentrate a model's SP policies and custom hooks in one adapter."""

    @abstractmethod
    def configure(self, model: nn.Module, runtime: SPRuntime) -> None:
        """Register projection and custom module hooks with `runtime`."""

    def apply(self, model: nn.Module, runtime: SPRuntime) -> SPRuntime:
        self.configure(model, runtime)
        return runtime
