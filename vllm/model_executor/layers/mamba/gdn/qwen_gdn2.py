# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eager inference for the Qwen3.5 GDN-2 conversion."""

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedConfig

from vllm.config import VllmConfig
from vllm.model_executor.layers.layernorm import RMSNormGated
from vllm.model_executor.layers.mamba.gdn.gdn2 import GatedDeltaNet2Attention
from vllm.model_executor.models.utils import AutoWeightsLoader


class QwenGDN2(nn.Module):
    def __init__(self, config: PreTrainedConfig, vllm_config: VllmConfig, prefix: str):
        super().__init__()
        model = vllm_config.model_config
        mm = model.multimodal_config
        if (
            vllm_config.parallel_config.tensor_parallel_size != 1
            or not model.enforce_eager
            or vllm_config.cache_config.enable_prefix_caching
            or vllm_config.cache_config.use_replayssm
            or vllm_config.speculative_config
            or vllm_config.quant_config
            or (mm and not mm.language_model_only)
        ):
            raise NotImplementedError(
                "Qwen3.5 GDN2 requires unquantized text-only eager inference "
                "with TP=1, no prefix caching, ReplaySSM or speculation."
            )
        self.hidden_size = config.hidden_size
        self.heads = config.linear_num_key_heads
        self.dim = config.linear_key_head_dim
        self.width = config.linear_conv_kernel_dim
        if (self.heads, self.dim) != (
            config.linear_num_value_heads,
            config.linear_value_head_dim,
        ):
            raise ValueError("Qwen GDN2 requires equal key and value head shapes")
        size = self.heads * self.dim
        self.query = nn.Linear(self.hidden_size, size, bias=False)
        self.key = nn.Linear(self.hidden_size, size, bias=False)
        self.value = nn.Linear(self.hidden_size, size, bias=False)
        self.f_proj = nn.Linear(self.hidden_size, size, bias=False)
        self.b_proj = nn.Linear(self.hidden_size, size, bias=False)
        self.w_proj = nn.Linear(self.hidden_size, size, bias=False)
        self.g_proj = nn.Linear(self.hidden_size, size, bias=False)
        self.core = GatedDeltaNet2Attention(
            num_heads=self.heads,
            key_dim=self.dim,
            value_dim=self.dim,
            vllm_config=vllm_config,
            prefix=f"{prefix}.core",
            dtype=model.dtype,
            conv_kernel_size=self.width,
            normalize_qk=True,
        )
        self.A_log = nn.Parameter(torch.empty(self.heads))
        self.dt_bias = nn.Parameter(torch.empty(size))
        self.o_norm = RMSNormGated(
            self.dim, eps=config.rms_norm_eps, norm_before_gate=True, activation="silu"
        )
        self.o_proj = nn.Linear(size, self.hidden_size, bias=False)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def packed():
            names = ("q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight")
            parts = {}
            for name, weight in weights:
                if name not in names:
                    yield name, weight
                elif name in parts:
                    raise ValueError(f"Duplicate convolution weight {name}")
                else:
                    parts[name] = weight
            if parts:
                if len(parts) != 3:
                    raise ValueError(
                        f"Missing convolution weights {set(names) - parts.keys()}"
                    )
                yield "core.conv1d.weight", torch.cat([parts[n] for n in names])

        return AutoWeightsLoader(self).load_weights(packed())

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states
        shape = (x.size(0), self.heads, self.dim)
        g = F.softplus(self.f_proj(x).float() + self.dt_bias).view(shape)
        g = -self.A_log.float().exp().unsqueeze(-1) * g
        y = self.core(
            self.query(x).view(shape),
            self.key(x).view(shape),
            self.value(x).view(shape),
            g,
            self.b_proj(x).sigmoid().view(shape),
            self.w_proj(x).sigmoid().view(shape),
        )
        y = self.o_norm(y, self.g_proj(x).view(shape))
        return self.o_proj(y.flatten(1))
