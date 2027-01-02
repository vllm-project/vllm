# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZAYA PyTorch router."""

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.zaya.configuration_zaya import ZayaConfig

from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ReplicatedLinear,
)

from .routing import _new_routing


class ZayaRouterMLP(nn.Module):
    def __init__(self, config: ZayaConfig, num_classes: int, prefix: str):
        super().__init__()
        size = config.router_hidden_size
        self.norm = RMSNorm(size, eps=config.rms_norm_eps)
        self.fc1 = ReplicatedLinear(
            size, size, return_bias=False, prefix=f"{prefix}.fc1"
        )
        self.fc2 = ReplicatedLinear(
            size, size, return_bias=False, prefix=f"{prefix}.fc2"
        )
        self.out_proj = ReplicatedLinear(
            size,
            num_classes,
            bias=False,
            return_bias=False,
            prefix=f"{prefix}.out_proj",
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = F.gelu(self.fc1(self.norm(hidden_states)))
        return self.out_proj(F.gelu(self.fc2(hidden_states)))


class ZayaRouter(nn.Module):
    """Picks an expert per token; an extra "skip" class bypasses the experts."""

    def __init__(self, config: ZayaConfig, layer_idx: int, prefix: str):
        super().__init__()
        self.skip_id = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.down_proj = ReplicatedLinear(
            config.hidden_size,
            config.router_hidden_size,
            return_bias=False,
            prefix=f"{prefix}.down_proj",
        )
        self.use_eda = layer_idx != 0
        if self.use_eda:
            self.router_states_scale = nn.Parameter(
                torch.ones(config.router_hidden_size)
            )
        self.router_mlp = ZayaRouterMLP(
            config, config.num_experts + 1, f"{prefix}.router_mlp"
        )
        self.balancing_biases = nn.Buffer(
            torch.zeros(config.num_experts + 1, dtype=torch.float32)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_states: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        router_hidden = self.down_proj(hidden_states)
        if self.use_eda and router_states is not None:
            router_hidden = router_hidden + router_states * self.router_states_scale
        probs = self.router_mlp(router_hidden).softmax(dim=-1).float()
        _, indices = (probs + self.balancing_biases).topk(self.top_k, dim=-1)
        weights = probs.gather(1, indices)
        skip = indices == self.skip_id
        routing = _new_routing(hidden_states, self.top_k)
        routing[:, : self.top_k] = weights.masked_fill(skip, 0)
        ids = indices.masked_fill(skip, 0).to(torch.int32).view(torch.float32)
        routing[:, self.top_k :] = ids
        return routing, router_hidden
