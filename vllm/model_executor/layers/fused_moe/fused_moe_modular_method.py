# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEKernel,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import triton_weight
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExperts,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import (
        RoutedExperts,
    )

logger = init_logger(__name__)


# --8<-- [start:modular_fused_moe]
@CustomOp.register("modular_fused_moe")
class FusedMoEModularMethod(FusedMoEMethodBase, CustomOp):
    # --8<-- [end:modular_fused_moe]

    def __init__(
        self, old_quant_method: FusedMoEMethodBase, moe_kernel: FusedMoEKernel
    ):
        super().__init__(moe_kernel.moe_config)
        self.moe_quant_config = old_quant_method.moe_quant_config
        self.moe_kernel = moe_kernel
        self.old_quant_method = old_quant_method
        logger.debug("Swapping out %s", self.old_quant_method.__class__.__name__)

    @property
    def wraps_legacy_quant_method(self) -> bool:
        return not self.old_quant_method.supports_internal_mk

    @property
    def skip_forward_padding(self) -> bool:
        return self.old_quant_method.skip_forward_padding

    @property
    def has_unpadded_output(self) -> bool:
        return self.old_quant_method.has_unpadded_output

    @property
    def supports_eplb(self) -> bool:
        return self.old_quant_method.supports_eplb

    @property
    def method_name(self) -> str:
        return self.old_quant_method.method_name

    def create_weights(
        self,
        layer: "RoutedExperts",
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        raise NotImplementedError

    def get_fused_moe_quant_config(
        self, layer: "RoutedExperts"
    ) -> FusedMoEQuantConfig | None:
        return self.moe_quant_config

    def process_weights_after_loading(self, layer: "RoutedExperts") -> None:
        # FusedMoEWithLoRA exposes this method as its ``quant_method``, so
        # post-load passes reach it through the wrapper too. The wrapped
        # RoutedExperts is visited on its own; process the weights only there.
        if getattr(layer, "routed_experts", None) is not None:
            return

        old_kernel = self.old_quant_method.moe_kernel
        self.old_quant_method.process_weights_after_loading(layer)
        new_kernel = self.old_quant_method.moe_kernel
        if new_kernel is old_kernel:
            return
        assert self.moe_kernel is not None and new_kernel is not None
        for old, new in (
            (self.moe_kernel.fused_experts, new_kernel.fused_experts),
            (self.moe_kernel.prepare_finalize, new_kernel.prepare_finalize),
        ):
            context = getattr(old, "_lora_context", None)
            if context is not None:
                assert hasattr(new, "set_lora_context")
                new.set_lora_context(context)
        self.moe_kernel.impl = new_kernel.impl
        self.old_quant_method.moe_kernel = self.moe_kernel
        self.moe_quant_config = self.old_quant_method.moe_quant_config

    def apply(
        self,
        layer: "RoutedExperts",
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        assert self.moe_kernel is not None
        return self.moe_kernel.apply(
            hidden_states=x,
            w1=triton_weight(layer, "w13_weight"),
            w2=triton_weight(layer, "w2_weight"),
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=layer.activation,
            global_num_experts=layer.global_num_experts,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            expert_map=layer.expert_map,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
            expert_placement_strategy=layer.expert_placement_strategy,
        )
