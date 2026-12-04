# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-local configuration for the common sequence-parallel runtime."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import nn

import vllm.envs as envs
from vllm.distributed import get_pp_group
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
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_shard,
)
from vllm.models.common.ops.sp_linear import configure_sp_projection
from vllm.sequence import IntermediateTensors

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


class ModelSPTemplate(TemplateSPAdapter):
    """Shared model-level pre/post pipeline for SP layouts.

    The pre-hook turns the stage's initial inputs into the sharded SP
    layout (get inputs, record full token count, compute padding,
    update the padding mask, `sp_shard`, inject back); the post-hook
    restores the full token layout on the way out. Subclasses differ in
    where the inputs come from and how the outputs are handed off.
    """

    use_sequence_parallel_attr = "use_sequence_parallel"
    input_ids_arg = ("input_ids", 0)
    model_positions_arg = ("positions", 1)
    inputs_embeds_arg = ("inputs_embeds", 3)

    def configure(self, model: nn.Module, runtime: SPRuntime) -> None:
        runtime.register_model(
            model, pre_hook=self.model_pre_hook, post_hook=self.model_post_hook
        )
        super().configure(model, runtime)

    def sp_enabled(self, module: nn.Module) -> bool:
        return getattr(module, self.use_sequence_parallel_attr, False)

    def model_pre_hook(
        self,
        module: nn.Module,
        context: SPExecutionContext,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> ForwardArgs | None:
        if not self.sp_enabled(module):
            return None
        hidden_states = self.get_stage_inputs(module, args, kwargs)
        full_num_tokens = hidden_states.shape[0]
        self.check_positions(args, kwargs, full_num_tokens)
        context.sp_active = True
        context.num_tokens = full_num_tokens
        context.metadata["full_num_tokens"] = full_num_tokens
        self.update_padding_mask(module, hidden_states)
        hidden_states = sp_shard(hidden_states)
        return self.inject_stage_inputs(module, args, kwargs, hidden_states)

    def get_stage_inputs(
        self,
        module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> torch.Tensor:
        """Initial hidden states: reuse given embeds or embed the ids."""
        inputs_embeds = _get_argument(args, kwargs, *self.inputs_embeds_arg)
        if inputs_embeds is None:
            input_ids = _get_argument(args, kwargs, *self.input_ids_arg)
            inputs_embeds = module.embed_input_ids(input_ids)
        return inputs_embeds

    def check_positions(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        full_num_tokens: int,
    ) -> None:
        positions = _get_argument(args, kwargs, *self.model_positions_arg)
        assert positions.shape[0] == full_num_tokens, (
            f"positions covers {positions.shape[0]} tokens but hidden "
            f"states cover {full_num_tokens}; padding must not leak "
            "into token counts"
        )

    def update_padding_mask(self, module: nn.Module, hidden_states) -> None:
        if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
            forward_context = get_forward_context()
            forward_context.is_padding = sp_padding_mask(
                forward_context.is_padding, hidden_states
            )

    def inject_stage_inputs(
        self,
        module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        hidden_states: torch.Tensor,
    ) -> ForwardArgs:
        args, kwargs = _replace_argument(args, kwargs, *self.input_ids_arg, None)
        return _replace_argument(args, kwargs, *self.inputs_embeds_arg, hidden_states)

    def restore_full_layout(self, context: SPExecutionContext, output: Any) -> Any:
        """Gather sharded output (aux states packed in) to full tokens."""
        aux_hidden_states: list[torch.Tensor] = []
        if isinstance(output, tuple):
            hidden_states, aux_hidden_states = output
        else:
            hidden_states = output
        full_num_tokens = context.metadata["full_num_tokens"]
        if aux_hidden_states:
            hidden_size = hidden_states.shape[-1]
            packed = torch.cat([hidden_states, *aux_hidden_states], dim=-1)
            packed = sp_all_gather(packed)[:full_num_tokens]
            hidden_states, *aux_hidden_states = packed.split(hidden_size, dim=-1)
            return hidden_states, aux_hidden_states
        return sp_all_gather(hidden_states)[:full_num_tokens]

    def model_post_hook(
        self, module: nn.Module, context: SPExecutionContext, output: Any
    ) -> Any:
        if not context.sp_active or not isinstance(output, torch.Tensor | tuple):
            return output
        return self.restore_full_layout(context, output)


class StandardSPTemplate(ModelSPTemplate):
    """Model pre/post for single-stage SP (reference: NVIDIA Kimi K3).

    The whole model runs in one stage: the pre-hook embeds and shards
    the inputs; the post-hook gathers the sharded output back to full
    tokens, packing auxiliary hidden states through the same collective.
    """


class PPSPTemplate(ModelSPTemplate):
    """Model pre/post for PP stages running SP (reference: Step5).

    Each stage shards its inputs like standard SP, but non-first ranks
    receive them from `intermediate_tensors` instead of the embedding
    layer, and non-last ranks hand the restored full-layout output to
    the next stage wrapped in `IntermediateTensors`.
    """

    intermediate_tensors_arg = ("intermediate_tensors", 2)

    def is_first_rank(self) -> bool:
        return get_pp_group().is_first_rank

    def is_last_rank(self) -> bool:
        return get_pp_group().is_last_rank

    def get_stage_inputs(
        self,
        module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> torch.Tensor:
        if self.is_first_rank():
            return super().get_stage_inputs(module, args, kwargs)
        intermediate = _get_argument(args, kwargs, *self.intermediate_tensors_arg)
        assert intermediate is not None
        return intermediate["hidden_states"]

    def inject_stage_inputs(
        self,
        module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        hidden_states: torch.Tensor,
    ) -> ForwardArgs:
        if self.is_first_rank():
            return super().inject_stage_inputs(module, args, kwargs, hidden_states)
        intermediate = _get_argument(args, kwargs, *self.intermediate_tensors_arg)
        assert intermediate is not None
        tensors = dict(intermediate.tensors)
        tensors["hidden_states"] = hidden_states
        return _replace_argument(
            args,
            kwargs,
            *self.intermediate_tensors_arg,
            IntermediateTensors(tensors),
        )

    def model_post_hook(
        self, module: nn.Module, context: SPExecutionContext, output: Any
    ) -> Any:
        if not context.sp_active or not isinstance(output, torch.Tensor | tuple):
            return output
        restored = self.restore_full_layout(context, output)
        if self.is_last_rank():
            return restored
        return self.build_intermediate_tensors(module, context, restored)

    def build_intermediate_tensors(
        self, module: nn.Module, context: SPExecutionContext, restored: Any
    ) -> IntermediateTensors:
        hidden_states = restored[0] if isinstance(restored, tuple) else restored
        return IntermediateTensors({"hidden_states": hidden_states})


MODEL_SP_ADAPTERS: dict[str, type[ModelSPAdapter]] = {}


def register_model_sp_adapter(
    model_arch: str,
) -> Callable[[type[ModelSPAdapter]], type[ModelSPAdapter]]:
    """Register an adapter class for a model architecture."""

    def decorator(adapter_cls: type[ModelSPAdapter]) -> type[ModelSPAdapter]:
        MODEL_SP_ADAPTERS[model_arch] = adapter_cls
        return adapter_cls

    return decorator
