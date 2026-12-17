# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 5's routed latent shortcut and shared MLP for ROCm."""

from functools import partial
from typing import Literal

import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm.config import VllmConfig
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig, RoutedScaleMode
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
    UnquantizedMoeBackend,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.router.base_router import get_moe_padding_mask
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.base_config import resolve_quant_method
from vllm.models.mistral.mistral_large5.amd.mlp import (
    ClampedReLU2FeedForward,
    clamped_relu2,
)
from vllm.models.mistral.mistral_large5.amd.wide_residual import WideResidualReadout

RouterBiasSpace = Literal["logit", "score"]


def sigmoid_bias_routing(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    *,
    router_biases: torch.Tensor | None,
    routed_scale: float,
    bias_space: RouterBiasSpace,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bias selects experts; unbiased sigmoid scores determine their weights."""
    del hidden_states
    if not renormalize:
        raise ValueError("ML5 sigmoid routing requires renormalization")
    if bias_space not in ("logit", "score"):
        raise ValueError(f"Unknown ML5 router bias space: {bias_space}")

    logits = gating_output.float()
    scores = logits.sigmoid()
    if router_biases is None:
        keys = scores
    elif bias_space == "logit":
        keys = logits + router_biases.float()
    else:
        keys = scores + router_biases.float()
    # Match the checkpoint router's lower-expert-ID tie break.
    ids = torch.argsort(keys, dim=-1, descending=True, stable=True)[:, :topk]
    weights = scores.gather(-1, ids)
    weights = weights / weights.sum(dim=-1, keepdim=True) * routed_scale
    ids = ids.to(torch.int32)
    if is_padding is None:
        is_padding = get_moe_padding_mask(gating_output.shape[0])
    if is_padding is not None:
        weights = weights.masked_fill(is_padding[:, None], 0.0)
        ids = ids.masked_fill(is_padding[:, None], -1)
    return weights.contiguous(), ids.contiguous()


class ClampedReLU2TritonExperts(TritonExperts):
    """BF16 routed experts when the model is loaded without MXFP4."""

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return (
            activation == MoEActivation.CLAMPED_RELU2_NO_MUL
            or TritonExperts._supports_activation(activation)
        )

    def activation(
        self,
        activation: MoEActivation,
        output: torch.Tensor,
        input: torch.Tensor,
        **kwargs,
    ) -> None:
        if activation == MoEActivation.CLAMPED_RELU2_NO_MUL:
            clamp = self.moe_config.activation_clamped_relu2_limit
            assert clamp is not None
            output.copy_(clamped_relu2(input, clamp, round_clamp=True))
        else:
            super().activation(activation, output, input, **kwargs)


class ClampedReLU2UnquantizedFusedMoEMethod(UnquantizedFusedMoEMethod):
    def __init__(self, moe: FusedMoEConfig) -> None:
        cls = ClampedReLU2TritonExperts
        supported, reason = cls.is_supported_config(
            cls, moe, None, None, moe.activation_format
        )
        if not supported or moe.moe_backend not in ("auto", "triton"):
            raise NotImplementedError(
                f"ROCm ML5 BF16 experts require Triton: {reason or moe.moe_backend}"
            )
        FusedMoEMethodBase.__init__(self, moe)
        self.unquantized_backend = UnquantizedMoeBackend.TRITON
        self.experts_cls = cls
        self.supports_pre_processed_weights = True


class ClampedReLU2RoutedExperts(RoutedExperts):
    def _get_quant_method(
        self,
        prefix: str,
        quant_config: QuantizationConfig | None,
        moe_config: FusedMoEConfig,
    ) -> FusedMoEMethodBase:
        method = (
            resolve_quant_method(quant_config, self, prefix)
            if quant_config is not None
            else None
        )
        if method is None or isinstance(method, UnquantizedFusedMoEMethod):
            return ClampedReLU2UnquantizedFusedMoEMethod(moe_config)
        assert isinstance(method, FusedMoEMethodBase)
        return method


class MistralLatentMoE(nn.Module):
    """The routed and shared paths return separate, model-width updates."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        prefix: str,
        reduce_results: bool = True,
        has_shortcut: bool = True,
        uses_wide_residual: bool = True,
    ) -> None:
        super().__init__()
        quant_config = vllm_config.quant_config
        hidden_size = config.hidden_size
        latent_size = config.moe_latent_size
        num_experts = config.n_routed_experts
        clamp_scale = config.activation_tanh_clamp_scale
        self.latent_size = latent_size
        self.hidden_size = hidden_size

        self.shortcut_wide_residual = (
            WideResidualReadout(config.num_residual_streams)
            if uses_wide_residual
            else None
        )
        self.shortcut_norm = (
            RMSNorm(hidden_size, eps=config.rms_norm_eps) if has_shortcut else None
        )
        self.gate = GateLinear(
            hidden_size,
            num_experts,
            out_dtype=torch.float32,
            force_fp32_compute=True,
            prefix=f"{prefix}.gate",
        )
        self.router_biases = (
            nn.Parameter(torch.empty(num_experts, dtype=torch.float32))
            if getattr(config, "use_load_balancing_bias", True)
            else None
        )
        self.routed_expert_down_proj = ReplicatedLinear(
            hidden_size,
            latent_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.routed_expert_down_proj",
        )
        self.routed_expert_norm = RMSNorm(latent_size, eps=config.rms_norm_eps)
        self.routed_expert_up_proj = ReplicatedLinear(
            latent_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.routed_expert_up_proj",
        )

        scoring = getattr(config, "scoring_func", "sigmoid")
        routed_scale = getattr(config, "routed_scaling_factor", 1.0)
        bias_space = getattr(config, "router_bias_space", "logit")
        if scoring == "sigmoid":
            score_bias = None
            custom_router = partial(
                sigmoid_bias_routing,
                router_biases=self.router_biases,
                routed_scale=routed_scale,
                bias_space=bias_space,
            )
        else:
            if bias_space != "score":
                raise ValueError(f"{bias_space=} requires sigmoid routing")
            score_bias, custom_router = self.router_biases, None

        self.experts = FusedMoEFactory(
            num_experts=num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=latent_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=getattr(config, "norm_topk_prob", True),
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            scoring_func=scoring,
            routed_scaling_factor=routed_scale,
            e_score_correction_bias=score_bias,
            custom_routing_function=custom_router,
            activation=MoEActivation.CLAMPED_RELU2_NO_MUL.value,
            activation_clamped_relu2_limit=clamp_scale,
            ckpt_names=("w1", "w2", None),
            routed_scale_mode=RoutedScaleMode.ROUTER,
            router_logits_dtype=torch.float32,
            routed_experts_cls=ClampedReLU2RoutedExperts,
            # The latent norm is nonlinear; it must see the sum of all TP shards.
            reduce_results=True,
        )
        self.shared_experts = ClampedReLU2FeedForward(
            hidden_size=hidden_size,
            intermediate_size=config.moe_intermediate_size * config.n_shared_experts,
            clamp_scale=clamp_scale,
            quant_config=quant_config,
            prefix=f"{prefix}.shared_experts",
            reduce_results=reduce_results,
        )

    def forward(
        self,
        ffn_input: torch.Tensor | QuantizedActivation,
        router_input: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        router_logits, _ = self.gate(router_input)
        routed_input, _ = self.routed_expert_down_proj(down_proj_input)
        routed = self.experts(routed_input, router_logits)
        routed, _ = self.routed_expert_up_proj(self.routed_expert_norm(routed))
        return routed, self.shared_experts(ffn_input)
