# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""River-1 latent MoE: experts run between a shared down- and up-projection."""

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.transformers_utils.configs.river1 import River1Config

from .layers import River1GatedNorm


class River1SharedExpert(nn.Module):
    def __init__(
        self,
        config: River1Config,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        intermediate_size = config.shared_expert_intermediate_size
        self.gate_up = MergedColumnParallelLinear(
            config.hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.gate_up",
        )
        self.act_fn = SiluAndMul()
        # The MoE runner reduces the sum of the shared and routed experts.
        self.w_down = RowParallelLinear(
            intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=False,
            return_bias=False,
            prefix=f"{prefix}.w_down",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(self.act_fn(self.gate_up(x)))


class River1SharedExperts(nn.ModuleList):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self[0](x)
        for expert in self[1:]:
            out = out + expert(x)
        return out


class River1MoE(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_idx: int,
        shared_experts: River1SharedExperts,
        prefix: str,
    ) -> None:
        super().__init__()
        config: River1Config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.combine_sum = config.router_combine_sum
        self.combine_eps = config.router_combine_eps

        self.input_norm = River1GatedNorm(config, quant_config, f"{prefix}.input_norm")
        # Training routed on bf16 logits (and bias) except in the first layers.
        fp32_router = layer_idx < config.router_fp32_first_layers
        router_dtype = torch.float32 if fp32_router else torch.bfloat16
        self.router = GateLinear(
            config.hidden_size,
            config.num_experts,
            params_dtype=router_dtype,
            out_dtype=router_dtype,
            force_fp32_compute=fp32_router,
            return_bias=False,
            prefix=f"{prefix}.router",
        )
        self.router_bias = nn.Parameter(
            torch.empty(config.num_experts, dtype=torch.float32), requires_grad=False
        )

        def latent_linear(name: str, input_size: int, output_size: int):
            return ReplicatedLinear(
                input_size,
                output_size,
                bias=False,
                quant_config=quant_config,
                return_bias=False,
                prefix=f"{prefix}.{name}",
            )

        # Registered before `experts`, whose runner loads only expert weights.
        sizes = (config.hidden_size, config.latent_dim)
        self.w_latent_down = latent_linear("w_latent_down", *sizes)
        self.latent_norm = RMSNorm(config.latent_dim, eps=config.layer_norm_eps)
        self.w_latent_up = latent_linear("w_latent_up", *reversed(sizes))
        self.experts = FusedMoEFactory(
            num_experts=config.num_experts,
            top_k=config.num_experts_per_token,
            hidden_size=config.latent_dim,
            intermediate_size=config.expert_intermediate_size,
            quant_config=quant_config,
            custom_routing_function=self._route,
            router_logits_dtype=router_dtype,
            shared_experts=shared_experts,
            routed_input_transform=nn.Sequential(self.w_latent_down, self.latent_norm),
            routed_output_transform=self.w_latent_up,
            prefix=f"{prefix}.experts",
        )

    def _route(
        self,
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
        topk: int,
        renormalize: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select experts by biased logit and weight them by unbiased sigmoids."""
        logits = gating_output.float()
        bias = self.router_bias.to(gating_output.dtype).float()
        ids = torch.topk(logits + bias, topk, dim=-1).indices
        weights = logits.gather(1, ids).sigmoid()
        total = weights.sum(-1, keepdim=True) + self.combine_eps
        return weights * (self.combine_sum / total), ids

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x)
        return self.experts(hidden_states=x, router_logits=self.router(x))
