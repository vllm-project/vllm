# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EXAONE 4.0: dense decoder with post-attention / post-MLP RMSNorm.

Also the language model of EXAONE 4.5.
"""

import torch
from transformers import PreTrainedConfig

from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.quantization import QuantizationConfig

from .base import ExaoneDecoderLayer, ExaoneForCausalLMBase, ExaoneModel
from .layers import ExaoneAttention, ExaoneGatedMLP


class Exaone4DecoderLayer(ExaoneDecoderLayer):
    pre_norm = False

    def __init__(
        self,
        config: PreTrainedConfig,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        is_mtp: bool = False,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.self_attn = ExaoneAttention(
            config=config,
            cache_config=cache_config,
            quant_config=quant_config,
            is_mtp=is_mtp,
            prefix=f"{prefix}.self_attn",
        )
        self.mlp = ExaoneGatedMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            bias=getattr(config, "mlp_bias", False),
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_feedforward_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Post-norm: the incoming residual has already been added.
        residual = hidden_states
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states = residual + self.post_attention_layernorm(hidden_states)

        residual = hidden_states
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + self.post_feedforward_layernorm(hidden_states)
        return hidden_states, residual


@support_torch_compile
class Exaone4Model(ExaoneModel):
    decoder_layer_cls = Exaone4DecoderLayer


class Exaone4ForCausalLM(ExaoneForCausalLMBase):
    model_cls = Exaone4Model
