# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zentorch fused MoE experts for AMD Zen CPUs."""

from collections.abc import Callable

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.kernels.linear.zentorch_utils import (
    _ZENTORCH_MOE_ACTIVATIONS,
    _moe_activation_to_str,
    has_zentorch_op,
    is_zentorch_e2m1_supported,
    w4_group_scale_from_e8m0,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.router.cpu_router import select_experts
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kInt4Static,
    kInt4Static32,
    kInt8Static,
    kMxfp4Static,
)

# apply() routes internally, so these must be right even when a quant method
# skips process_weights_after_loading. Inverse of get_routing_method_type();
# Custom is absent because it carries its own callable.
_ROUTING_SCORING: dict[RoutingMethodType, tuple[str, bool]] = {
    RoutingMethodType.Default: ("softmax", False),
    RoutingMethodType.Renormalize: ("softmax", True),
    RoutingMethodType.RenormalizeNaive: ("softmax", True),
    RoutingMethodType.MiniMax2: ("sigmoid", True),
    # Like MiniMax2, but with expert groups.
    RoutingMethodType.DeepSeekV3: ("sigmoid", True),
}


class ZentorchExpertsBase(mk.FusedMoEExpertsMonolithic):
    """Shared body for zentorch's monolithic MoE experts: the routing state,
    the kernel call, and the gates every zentorch weight format shares. A leaf
    adds its format's quant scheme and layout."""

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ):
        super().__init__(moe_config, quant_config)
        self.scoring_func, self.renormalize = _ROUTING_SCORING.get(
            moe_config.routing_method, ("softmax", False)
        )
        self.custom_routing_function: Callable | None = None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Capture the router config that the monolithic apply() signature
        cannot carry; Custom routing has no other source for it."""
        self.renormalize = layer.renormalize
        self.scoring_func = layer.scoring_func
        self.custom_routing_function = layer.custom_routing_function

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_expert_bias() -> bool:
        return True

    @staticmethod
    def _supports_current_device() -> bool:
        return has_zentorch_op(["zentorch_fused_moe"])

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
        if not supported:
            return supported, reason
        # apply() hands the kernel only the activation name, so a model's
        # clamp would be dropped without any error.
        if moe_config.swiglu_limit is not None:
            return False, "kernel does not support SwiGLU clamp"
        if moe_config.in_dtype != torch.bfloat16:
            return False, "kernel requires bfloat16 activations"
        # The grouped GEMM needs tokens spread over at least two experts, which
        # top_k=1 cannot satisfy once decode drops to a single token.
        if moe_config.experts_per_token < 2:
            return False, "kernel requires experts_per_token >= 2"
        return True, None

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return _moe_activation_to_str(activation) in _ZENTORCH_MOE_ACTIVATIONS

    @staticmethod
    def _supports_parallel_config(
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> bool:
        # apply() passes select_experts' global ids straight to the kernel, so
        # every expert has to be resident on the rank.
        return not moe_parallel_config.use_ep

    @staticmethod
    def _supports_routing_method(
        routing_method: RoutingMethodType,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        # Driven off _ROUTING_SCORING so a method cannot be accepted here
        # without apply() knowing how to score it.
        return (
            routing_method in _ROUTING_SCORING
            or routing_method == RoutingMethodType.Custom
        )

    @staticmethod
    def _supports_router_logits_dtype(
        router_logits_dtype: torch.dtype | None,
        routing_method: RoutingMethodType,
    ) -> bool:
        return True

    def supports_expert_map(self) -> bool:
        return False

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
        # grouped topk + fused topk bias parameters
        num_expert_group: int | None = None,
        e_score_correction_bias: torch.Tensor | None = None,
        routed_scaling_factor: float | None = None,
        topk_group: int | None = None,
        routing_replay_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        name = type(self).__name__
        if apply_router_weight_on_input:
            raise NotImplementedError(
                f"{name} does not support apply_router_weight_on_input=True."
            )

        if (
            self.moe_config.routing_method == RoutingMethodType.Custom
            and self.custom_routing_function is None
        ):
            raise RuntimeError(
                f"{name} needs the model's custom_routing_function "
                "for RoutingMethodType.Custom."
            )

        topk_weights, topk_ids = select_experts(
            hidden_states=hidden_states,
            router_logits=router_logits,
            use_grouped_topk=num_expert_group is not None,
            top_k=self.moe_config.experts_per_token,
            renormalize=self.renormalize,
            topk_group=topk_group,
            num_expert_group=num_expert_group,
            custom_routing_function=self.custom_routing_function,
            scoring_func=self.scoring_func,
            routed_scaling_factor=(
                routed_scaling_factor if routed_scaling_factor is not None else 1.0
            ),
            e_score_correction_bias=e_score_correction_bias,
        )

        output = torch.empty_like(hidden_states)
        torch.ops.zentorch.zentorch_fused_moe(
            output,
            hidden_states,
            w1,
            w2,
            self.w1_bias,
            self.w2_bias,
            topk_weights,
            topk_ids,
            False,  # skip_weighted
            _moe_activation_to_str(activation),
            self.w1_scale,
            self.w2_scale,
        )
        return output


class ZentorchExpertsWNA16(ZentorchExpertsBase):
    """Group-quantized W4A16/W8A16 monolithic MoE experts. The op dynamically
    quantizes the bf16 activation to s8, so a weight-only checkpoint executes as
    DA8W4 or DA8W8, chosen from the weight layout the oracle prepared."""

    # swiglu_oai_mul reads gate/up interleaved, not in the half-split order the
    # weight loader leaves behind.
    requires_interleaved_w13 = True

    @staticmethod
    def _supports_current_device() -> bool:
        return has_zentorch_op(["zentorch_fused_moe", "zentorch_woq_repack_weight"])

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        # The bf16 activation is quantized at runtime, hence no activation key.
        # Both widths share the op, which picks DA8W4 or DA8W8 from the weight
        # layout the oracle prepared.
        return (weight_key, activation_key) in [
            (kInt4Static, None),
            (kInt4Static32, None),
            (kInt8Static, None),
        ]


class ZentorchExpertsMxfp4(ZentorchExpertsBase):
    """MXFP4 monolithic MoE experts, served by ZenDNN's E2M1 kernel.

    The kernel takes the E2M1 codes with their E8M0 scales as the checkpoint
    stores them, so the weights stay four-bit and are never requantized. w13
    is passed through as gpt-oss ships it, gate and up already interleaved,
    which is what the kernel's swiglu_oai expects.
    """

    @staticmethod
    def prepare_mxfp4_weights(
        layer: torch.nn.Module,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        w13_bias: torch.Tensor | None,
        w2_bias: torch.Tensor | None,
        activation_key: QuantKey | None,
    ) -> mk.Mxfp4MoEWeights:
        if w13_bias is not None:
            w13_bias = w13_bias.data.to(torch.bfloat16)
        if w2_bias is not None:
            w2_bias = w2_bias.data.to(torch.bfloat16)
        return (
            w13_weight.data.contiguous(),
            w2_weight.data.contiguous(),
            w4_group_scale_from_e8m0(w13_weight_scale.data),
            w4_group_scale_from_e8m0(w2_weight_scale.data),
            w13_bias,
            w2_bias,
        )

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (weight_key, activation_key) == (kMxfp4Static, None)

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        # Declining fails selection at load with this reason. Zen has no other
        # MXFP4 MoE backend, and the op itself would fail on the first forward.
        supported, reason = is_zentorch_e2m1_supported()
        if not supported:
            return False, reason
        return ZentorchExpertsBase.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )


__all__ = [
    "ZentorchExpertsBase",
    "ZentorchExpertsMxfp4",
    "ZentorchExpertsWNA16",
]
