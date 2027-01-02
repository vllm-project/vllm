# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 MoE megakernel as a monolithic experts implementation that routes the
tokens itself, and as a modular one on vLLM's top-k routing (with EPLB)."""

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.self_dispatching import (
    SelfDispatchingExperts,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey
from vllm.model_executor.utils import is_weights_pre_processed

from .adapter import (
    Qwen4MegaMoELayer,
    qwen4_mega_moe_unsupported_reasons,
    qwen4_mega_moe_weights,
    supports_current_device,
    validate_qwen4_mega_moe_layer,
)
from .deployment import SUPPORTED_QUANT_KEYS


def _bind(
    experts: mk.FusedMoEExperts, layer: torch.nn.Module, routes: bool
) -> Qwen4MegaMoELayer:
    """Bind the layer's kernel-format weights to the shared workspace.

    The oracle has already put the weights in the FlashInfer CuTeDSL layout;
    w13 and w2 then go in place into the SW64 tiles the megakernel reads
    (`prepare_weights_`). As for `FLASHINFER_CUTEDSL`, the input scales are
    folded into the alphas. Pre-processed weights (weight cache, model share)
    come with both done. The first layer of a workspace also compiles every
    kernel variant of its routing mode (`routes`: on router logits).

    A weight reload processes fresh tensors on a new experts object and then
    copies them into the layer's original storage, which the layer's first
    binding (and its captured CUDA graphs) reads; that binding is kept on the
    layer and reused.
    """
    from .runtime import prepare_weights_

    validate_qwen4_mega_moe_layer(layer)  # type: ignore[arg-type]
    if not is_weights_pre_processed():
        layer.w13_weight_scale_2.data.mul_(layer.w13_input_scale)
        layer.w2_weight_scale_2.data.mul_(layer.w2_input_scale)
        prepare_weights_(layer.w13_weight.data, layer.w2_weight.data)
    mega_moe = getattr(layer, "_qwen4_mega_moe", None)
    if mega_moe is None:
        mega_moe = Qwen4MegaMoELayer(
            experts.moe_config,
            qwen4_mega_moe_weights(layer, experts.quant_config),
            routes,
        )
        mega_moe.warmup()
        layer._qwen4_mega_moe = mega_moe
    return mega_moe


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

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self.mega_moe = _bind(self, layer, routes=False)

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


class Qwen4MegaMoEExpertsMonolithic(mk.FusedMoEExpertsMonolithic):
    """Takes the router logits: DispatchSort routes each token (softmax top-k,
    renormalized), so no top-k kernel runs before it. Without EPLB, whose
    expert map and load statistics only vLLM's router applies."""

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ) -> None:
        super().__init__(moe_config, quant_config)
        self.mega_moe: Qwen4MegaMoELayer | None = None

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        supported, reason = mk.FusedMoEExperts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )
        if supported and (reasons := qwen4_mega_moe_unsupported_reasons(moe_config)):
            return False, f"kernel does not support {', '.join(reasons)}"
        return supported, reason

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        return supports_current_device()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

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
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return moe_parallel_config.use_ep and not moe_parallel_config.enable_eplb

    @staticmethod
    def _supports_routing_method(
        routing_method: RoutingMethodType,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return routing_method in (
            RoutingMethodType.Renormalize,
            RoutingMethodType.RenormalizeNaive,
        )

    @staticmethod
    def _supports_router_logits_dtype(
        router_logits_dtype: torch.dtype | None,
        routing_method: RoutingMethodType,
    ) -> bool:
        return router_logits_dtype == torch.bfloat16

    @staticmethod
    def supports_routing_replay_capture() -> bool:
        return True

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self.mega_moe = _bind(self, layer, routes=True)

    def apply(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        router_logits: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        num_expert_group: int | None = None,
        e_score_correction_bias: torch.Tensor | None = None,
        routed_scaling_factor: float | None = None,
        topk_group: int | None = None,
        routing_replay_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.mega_moe is None:
            raise RuntimeError("Qwen4 MegaMoE weights have not been processed")
        output = torch.empty_like(hidden_states)
        topk_ids = self.mega_moe.route(hidden_states, router_logits, output)
        if routing_replay_out is not None:
            routing_replay_out.copy_(topk_ids)
        return output
