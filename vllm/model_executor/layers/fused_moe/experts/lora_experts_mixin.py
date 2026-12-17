# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import Any

import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.experts.lora_context import MoELoRAContext
from vllm.utils.multi_stream_utils import run_on_aux_stream


def _row_map_kwargs(row_map: torch.Tensor | None) -> dict[str, torch.Tensor]:
    # Only the XPU punica wrapper accepts row_map: it lets the kernels read and
    # write rows in the experts' grouped layout instead of (token, topk) order.
    return {} if row_map is None else {"row_map": row_map}


@dataclass(slots=True)
class MoELoRAState:
    """Inputs and in-flight results of one experts.apply() call's LoRA."""

    ctx: MoELoRAContext
    aux_stream: torch.cuda.Stream | None
    x: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    expert_map: torch.Tensor | None
    w1: torch.Tensor
    w2: torch.Tensor
    w13_out_dim: int
    w2_x: torch.Tensor | None = None
    # Delta (and, for w13, alignment) computed on the aux stream, not joined.
    pending: Any = None
    # w13 expert alignment, reused by w2.
    w13_meta: tuple = (None, None, None, None)


class LoRAExpertsMixin:
    """Mixin for FusedMoEExpertsModular subclasses that natively handle
    MoELoRAContext inside their apply() implementation.

    Mixing this class in:
    - Flips supports_lora() to True so _can_fused_experts_support lets
      LoRA through the gate check.
    - Stashes a MoELoRAContext on the experts instance via
      set_lora_context(), which apply() consumes from self._lora_context.
    - Provides apply_w13_lora / apply_w2_lora helpers that dispatch to
      the PunicaWrapper kernels.
    - Provides fork_*_lora / join_*_lora, which run each LoRA either inline
      at the join or, with dual stream, on the aux stream from the fork on.

    The helper methods are pure functions of their inputs; all required
    state is on lora_context or passed as arguments.
    """

    moe_config: FusedMoEConfig
    _lora_context: MoELoRAContext | None = None

    def set_lora_context(self, ctx: MoELoRAContext) -> None:
        self._lora_context = ctx

    @staticmethod
    def supports_lora() -> bool:
        return True

    def apply_w13_lora(
        self,
        lora_context: MoELoRAContext,
        *,
        y: torch.Tensor,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        expert_map: torch.Tensor | None,
        w1: torch.Tensor,
        w2: torch.Tensor,
        num_tokens: int,
        top_k_num: int,
        add_inputs: bool = True,
        swap_w13_slices: bool = False,
        row_map: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        w13_lora_a_stacked = lora_context.w13_lora_a_stacked
        w13_lora_b_stacked = lora_context.w13_lora_b_stacked
        if lora_context.enable_moe_shared_loras:
            # w13 lora_A is shared across experts (collapsed expert-dim 1);
            # broadcast to local_num_experts via a stride-0 view. The kernel
            # derives num_experts from shape[1] and indexes via stride(1)==0.
            w13_lora_a_stacked = tuple(
                a.expand(-1, lora_context.local_num_experts, -1, -1)
                for a in w13_lora_a_stacked
            )
        if swap_w13_slices:
            # The expand kernel writes slice j into the j-th half of y's last
            # dim. Reversing the (gate, up) slice tuples makes it emit
            # [up, gate] order directly -- used by the FlashInfer trtllm path,
            # whose SwiGLU expects the up half first, to avoid an out-of-place
            # concat swap afterwards.
            w13_lora_a_stacked = w13_lora_a_stacked[::-1]
            w13_lora_b_stacked = w13_lora_b_stacked[::-1]
        interleave_w13 = (
            lora_context.w13_num_slices == 2
            and self.moe_config.activation == MoEActivation.SWIGLUOAI
        )
        lora_output = torch.zeros_like(y) if interleave_w13 else y
        result = lora_context.punica_wrapper.add_lora_w13(
            lora_output,
            x,
            w13_lora_a_stacked,
            w13_lora_b_stacked,
            topk_ids,
            topk_weights,
            expert_map,
            w1,
            w2,
            num_tokens,
            top_k_num,
            lora_context.max_loras,
            lora_context.adapter_enabled,
            lora_context.local_num_experts,
            lora_context.top_k,
            lora_context.w13_num_slices,
            lora_context.fully_sharded,
            lora_context.use_tuned_config,
            add_inputs=add_inputs or interleave_w13,
            token_lora_mapping=lora_context.local_token_lora_mapping,
            **_row_map_kwargs(row_map),
        )
        if interleave_w13:
            # Map gate/up slices onto even/odd output channels without a copy.
            gate_up_delta = lora_output.unflatten(-1, (2, -1))
            gate_up_output = y.unflatten(-1, (-1, 2)).transpose(-1, -2)
            if add_inputs:
                gate_up_output.add_(gate_up_delta)
            else:
                gate_up_output.copy_(gate_up_delta)
        return result

    def apply_w2_lora(
        self,
        lora_context: MoELoRAContext,
        *,
        y: torch.Tensor,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        sorted_token_ids_lora: torch.Tensor | None,
        expert_ids_lora: torch.Tensor | None,
        num_tokens_post_padded_lora: torch.Tensor | None,
        token_lora_mapping: torch.Tensor | None,
        num_tokens: int,
        w1: torch.Tensor,
        w2: torch.Tensor,
        top_k_num: int,
        add_inputs: bool = True,
        row_map: torch.Tensor | None = None,
    ) -> None:
        w2_lora_b_stacked = lora_context.w2_lora_b_stacked
        if lora_context.enable_moe_shared_loras:
            # w2 lora_B is shared across experts (collapsed expert-dim 1);
            # broadcast to local_num_experts via a stride-0 view.
            w2_lora_b_stacked = tuple(
                b.expand(-1, lora_context.local_num_experts, -1, -1)
                for b in w2_lora_b_stacked
            )
        lora_context.punica_wrapper.add_lora_w2(
            y,
            x,
            lora_context.w2_lora_a_stacked,
            w2_lora_b_stacked,
            topk_weights,
            sorted_token_ids_lora,
            expert_ids_lora,
            num_tokens_post_padded_lora,
            token_lora_mapping,
            num_tokens,
            w1,
            w2,
            top_k_num,
            lora_context.max_loras,
            lora_context.adapter_enabled,
            lora_context.top_k,
            lora_context.fully_sharded,
            lora_context.tp_rank,
            lora_context.use_tuned_config,
            add_inputs=add_inputs,
            **_row_map_kwargs(row_map),
        )

    def fork_w13_lora(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        expert_map: torch.Tensor | None,
        w1: torch.Tensor,
        w2: torch.Tensor,
        *,
        w13_out_dim: int,
        input_is_unquantized: bool,
    ) -> MoELoRAState | None:
        """Call with the experts' input, before input quantization. With dual
        stream, LoRA w13 runs on the aux stream from here to join_w13_lora."""
        ctx = self._lora_context
        if ctx is None:
            return None
        # The shrink kernel needs unquantized, gathered-layout activations.
        # Otherwise use the context stash, guarding on a row-count match so a
        # DP-gathered layout never indexes it out of bounds.
        x = hidden_states
        stash = ctx.original_hidden_states
        if (
            not input_is_unquantized
            and stash is not None
            and stash.shape[0] == x.shape[0]
        ):
            x = stash
        state = MoELoRAState(
            ctx,
            ctx.aux_stream_for(topk_ids.size(0)),
            x,
            topk_ids,
            topk_weights,
            expert_map,
            w1,
            w2,
            w13_out_dim,
        )
        if state.aux_stream is not None:
            assert ctx.events is not None

            def fn():
                # zeros: blocks that early-exit on lora_id < 0 write nothing.
                delta = x.new_zeros((*topk_ids.shape, w13_out_dim))
                return delta, self._apply_w13_lora(state, delta, add_inputs=False)

            state.pending = run_on_aux_stream(
                fn, ctx.events[0], ctx.events[1], state.aux_stream
            )
        return state

    def join_w13_lora(self, state: MoELoRAState | None, y: torch.Tensor) -> None:
        """Call after the base w13 GEMM wrote y, before the activation."""
        if state is None:
            return
        if state.pending is None:
            state.w13_meta = self._apply_w13_lora(state, y)
            return
        assert state.ctx.events is not None
        state.ctx.events[1].wait()
        delta, state.w13_meta = state.pending
        state.pending = None
        y.add_(delta.view_as(y))

    def fork_w2_lora(self, state: MoELoRAState | None, x: torch.Tensor) -> None:
        """Call once x, the unquantized activation output, is written. With
        dual stream, LoRA w2 runs on the aux stream from here to join_w2_lora."""
        if state is None:
            return
        state.w2_x = x
        if state.aux_stream is not None:
            assert state.ctx.events is not None

            def fn():
                delta = x.new_zeros((*state.topk_ids.shape, state.x.size(-1)))
                self._apply_w2_lora(state, delta, add_inputs=False)
                return delta

            state.pending = run_on_aux_stream(
                fn, state.ctx.events[2], state.ctx.events[3], state.aux_stream
            )

    def join_w2_lora(self, state: MoELoRAState | None, y: torch.Tensor) -> None:
        """Call after the base w2 GEMM wrote y, of shape (tokens, topk, K)."""
        if state is None:
            return
        assert state.w2_x is not None, "fork_w2_lora was not called"
        if state.pending is None:
            self._apply_w2_lora(state, y)
            return
        assert state.ctx.events is not None
        state.ctx.events[3].wait()
        y.add_(state.pending.view_as(y))
        state.pending = None

    def _apply_w13_lora(
        self, state: MoELoRAState, y: torch.Tensor, add_inputs: bool = True
    ) -> tuple:
        return self.apply_w13_lora(
            state.ctx,
            y=y,
            x=state.x,
            topk_ids=state.topk_ids,
            topk_weights=state.topk_weights,
            expert_map=state.expert_map,
            w1=state.w1,
            w2=state.w2,
            num_tokens=state.topk_ids.size(0),
            top_k_num=state.topk_ids.size(1),
            add_inputs=add_inputs,
        )

    def _apply_w2_lora(
        self, state: MoELoRAState, y: torch.Tensor, add_inputs: bool = True
    ) -> None:
        assert state.w2_x is not None
        sorted_ids, expert_ids, num_post_padded, token_lora_mapping = state.w13_meta
        self.apply_w2_lora(
            state.ctx,
            y=y,
            x=state.w2_x,
            topk_weights=state.topk_weights,
            sorted_token_ids_lora=sorted_ids,
            expert_ids_lora=expert_ids,
            num_tokens_post_padded_lora=num_post_padded,
            token_lora_mapping=token_lora_mapping,
            num_tokens=state.topk_ids.size(0),
            w1=state.w1,
            w2=state.w2,
            top_k_num=state.topk_ids.size(1),
            add_inputs=add_inputs,
        )
