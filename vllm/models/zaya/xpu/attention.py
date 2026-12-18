# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZAYA attention layer."""

import torch
from torch import nn
from transformers.models.zaya.configuration_zaya import ZayaConfig

from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.linear import (
    ReplicatedLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.utils.torch_utils import direct_register_custom_op

from .canvas import ZayaCanvas
from .cca import ZayaCCA
from .single_forward_attention import _zaya_single_forward_attend


class ZayaQKNorm(nn.Module):
    """Holds the key temperature; the L2 norm itself runs in the CCA kernel."""

    def __init__(self, config: ZayaConfig):
        super().__init__()
        self.temp = nn.Parameter(torch.zeros(config.num_key_value_heads))


direct_register_custom_op(
    op_name="zaya_single_forward_attend_xpu",
    op_func=_zaya_single_forward_attend,
    mutates_args=["qkv", "output"],
)


class ZayaAttention(nn.Module):
    def __init__(
        self,
        config: ZayaConfig,
        layer_idx: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ):
        super().__init__()
        self.num_q_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.qkv_proj = ZayaCCA(config, quant_config, f"{prefix}.qkv_proj")
        self.qk_norm = ZayaQKNorm(config)
        self.o_proj = ReplicatedLinear(
            self.num_q_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.o_proj",
        )
        layer_type = config.layer_types[layer_idx]
        self.attn = Attention(
            self.num_q_heads,
            self.head_dim,
            self.head_dim**-0.5,
            self.num_kv_heads,
            per_layer_sliding_window=(
                config.sliding_window if layer_type == "hybrid_sliding" else None
            ),
            cache_config=get_current_vllm_config().cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )
        # Canvas rows run up to a block past the context's last position
        canvas = (getattr(config, "single_forward", None) or {}).get("block_size", 0)
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=max(
                config.max_position_embeddings,
                get_current_vllm_config().model_config.max_model_len + canvas,
            ),
            is_neox_style=True,
            rope_parameters=config.rope_parameters[layer_type],
        )
        self.q_size = self.num_q_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.qkv_proj.bind(self)
        self.prefix = prefix
        self.canvas: ZayaCanvas | None = None

    def set_canvas(self, canvas: ZayaCanvas) -> None:
        self.canvas = self.qkv_proj.canvas = canvas
        compilation = get_current_vllm_config().compilation_config
        compilation.static_forward_context[self.prefix] = self

    def forward(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        return self.o_proj(self.attend(self.qkv_proj.proj(hidden_states), positions))

    def attend(self, proj: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Attention output before o_proj, from the QKV projection `proj`."""
        num_tokens = proj.shape[0]
        total_heads = self.num_q_heads + 2 * self.num_kv_heads
        output = proj.new_empty(num_tokens, total_heads * self.head_dim)
        if self.canvas is None:
            self.qkv_proj(proj, positions, output)
            q, k, v = output.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            return self.attn(q, k, v)
        attn_output = proj.new_empty(num_tokens, self.q_size)
        torch.ops.vllm.zaya_single_forward_attend_xpu(
            proj, positions, output, attn_output, self.prefix
        )
        return attn_output
