# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-level SP hooks attached to a model's own forward."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
from torch import nn

import vllm.envs as envs
from vllm.distributed import get_pp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.comm_hook import SPExecutionContext
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_shard,
)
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


class SPModelHook(ABC):
    """Customizable model-level SP hook bound to a model's forward.

    The hook is attached through the common runtime's
    `register_model(pre_hook=hook.pre, post_hook=hook.post)`. Models
    re-select the argument positions via the class attributes or
    override the extension points when their forward differs.
    """

    use_sequence_parallel_attr = "use_sequence_parallel"
    input_ids_arg = ("input_ids", 0)
    positions_arg = ("positions", 1)
    inputs_embeds_arg = ("inputs_embeds", 3)

    def sp_enabled(self, module: nn.Module) -> bool:
        return getattr(module, self.use_sequence_parallel_attr, False)

    @abstractmethod
    def pre(
        self,
        module: nn.Module,
        context: SPExecutionContext,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> ForwardArgs | None:
        pass

    @abstractmethod
    def post(self, module: nn.Module, context: SPExecutionContext, output: Any) -> Any:
        pass


class StandardSPModelHook(SPModelHook):
    """Single-stage SP model hook (reference: NVIDIA Kimi K3).

    `pre` turns the stage's initial inputs into the sharded SP layout
    (get inputs, record the full token count, cross-check positions,
    update the padding mask, `sp_shard`, inject back); `post` gathers
    sharded outputs back to full tokens, trimming padding and packing
    auxiliary hidden states through the same collective.
    """

    def pre(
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
        positions = _get_argument(args, kwargs, *self.positions_arg)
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

    def post(self, module: nn.Module, context: SPExecutionContext, output: Any) -> Any:
        if not context.sp_active or not isinstance(output, torch.Tensor | tuple):
            return output
        return self.restore_full_layout(context, output)


class PPSPModelHook(StandardSPModelHook):
    """PP-stage SP model hook (reference: Step5).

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

    def post(self, module: nn.Module, context: SPExecutionContext, output: Any) -> Any:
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
