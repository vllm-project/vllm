# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 MoE megakernel as a modular-kernel experts implementation."""

import sys

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.self_dispatching import (
    SelfDispatchingExperts,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey

from .adapter import (
    Qwen4MegaMoELayer,
    qwen4_mega_moe_unsupported_reasons,
    qwen4_mega_moe_weights,
    supports_current_device,
    validate_qwen4_mega_moe_layer,
)
from .deployment import SUPPORTED_QUANT_KEYS


class Qwen4MegaMoEExperts(SelfDispatchingExperts):
    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ) -> None:
        super().__init__(moe_config, quant_config)
        self.mega_moe: Qwen4MegaMoELayer | None = None

    @staticmethod
    def _unsupported_reasons(
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> tuple[str, ...]:
        return qwen4_mega_moe_unsupported_reasons(moe_config)

    @staticmethod
    def _supports_current_device() -> bool:
        return supports_current_device()

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (weight_key, activation_key) == SUPPORTED_QUANT_KEYS

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.SILU

    @staticmethod
    def shared_experts_stream_token_threshold() -> int:
        # The shared experts fill SMs these kernels leave idle at every size.
        return sys.maxsize

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Bind the layer's kernel-format weights to the shared workspace.

        The oracle has already put the weights in the FlashInfer CuTeDSL
        layout; w13 and w2 then go in place into the SW64 tiles the megakernel
        reads (`prepare_weights_`). As for `FLASHINFER_CUTEDSL`, the input
        scales are folded into the alphas. The first layer of a workspace also
        compiles every kernel variant.

        A weight reload processes fresh tensors on a new experts object and
        then copies them into the layer's original storage, which the layer's
        first binding (and its captured CUDA graphs) reads; that binding is
        kept on the layer and reused.
        """
        from .runtime import prepare_weights_

        validate_qwen4_mega_moe_layer(layer)  # type: ignore[arg-type]
        layer.w13_weight_scale_2.data.mul_(layer.w13_input_scale)
        layer.w2_weight_scale_2.data.mul_(layer.w2_input_scale)
        prepare_weights_(layer.w13_weight.data, layer.w2_weight.data)
        mega_moe = getattr(layer, "_qwen4_mega_moe", None)
        if mega_moe is None:
            mega_moe = Qwen4MegaMoELayer(
                self.moe_config, qwen4_mega_moe_weights(layer, self.quant_config)
            )
            mega_moe.warmup()
            layer._qwen4_mega_moe = mega_moe
        self.mega_moe = mega_moe

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        if self.mega_moe is None:
            raise RuntimeError("Qwen4 MegaMoE weights have not been processed")
        self.mega_moe(hidden_states, topk_ids, topk_weights, output)
