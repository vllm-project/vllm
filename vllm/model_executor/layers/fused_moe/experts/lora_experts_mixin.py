# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.experts.lora_context import MoELoRAContext


def _row_map_kwargs(row_map: torch.Tensor | None) -> dict[str, torch.Tensor]:
    # Only the XPU punica wrapper accepts row_map: it lets the kernels read and
    # write rows in the experts' grouped layout instead of (token, topk) order.
    return {} if row_map is None else {"row_map": row_map}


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
        mul_routed_weight: bool = True,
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
            mul_routed_weight=mul_routed_weight,
            **_row_map_kwargs(row_map),
        )
