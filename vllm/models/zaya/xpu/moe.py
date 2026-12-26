# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZAYA sparse MoE block on XPU."""

import torch
from torch import nn
from transformers.models.zaya.configuration_zaya import ZayaConfig

from vllm.config import get_current_vllm_config
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.models.utils import sequence_parallel_chunk

from .router import ZayaRouter
from .routing import _precomputed_routing


class ZayaSparseMoeBlock(nn.Module):
    def __init__(
        self,
        config: ZayaConfig,
        layer_idx: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ):
        super().__init__()
        self.gate = ZayaRouter(config, layer_idx, f"{prefix}.gate")
        vllm_config = get_current_vllm_config()
        self.is_sequence_parallel = (
            vllm_config.parallel_config.use_sequence_parallel_moe
        )
        self.experts = FusedMoEFactory(
            num_experts=config.num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=False,
            custom_routing_function=_precomputed_routing,
            router_logits_dtype=torch.float32,
            quant_config=quant_config,
            is_sequence_parallel=self.is_sequence_parallel,
            prefix=f"{prefix}.experts",
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_states: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_sequence_parallel:
            routing, router_states = self.gate(hidden_states, router_states)
            return self.experts(hidden_states, routing), router_states

        # Under SP, router_states stays chunked from one MoE block to the next
        num_tokens = hidden_states.shape[0]
        hidden_states = sequence_parallel_chunk(hidden_states)
        routing, router_states = self.gate(hidden_states, router_states)
        hidden_states = self.experts(hidden_states, routing)
        hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)
        return hidden_states[:num_tokens], router_states
