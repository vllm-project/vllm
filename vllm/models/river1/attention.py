# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""River-1 attention: sliding-window GQA and NoPE projected MLA.

Both cache projected keys and values, so the stock attention backends serve
them. The projected-MLA latent is only the input of the K/V projections.
"""

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
from vllm.models.inkling.nvidia.sconv_swa_attn import PagedConvState
from vllm.transformers_utils.configs.river1 import River1Config

from .layers import River1GatedNorm, River1ShortConv

KV_STREAM = 0


class River1RotaryEmbedding(RotaryEmbedding):
    """Partial RoPE over adjacent channel pairs, with angles computed in fp64:
    fp32 ones are off by up to 0.03 rad near the 1M-token context limit."""

    def __init__(self, config: River1Config, max_position: int) -> None:
        super().__init__(
            head_size=config.head_dim,
            rotary_dim=config.rotary_dim,
            max_position_embeddings=max_position,
            base=config.rope_theta,
            is_neox_style=False,
            dtype=torch.float32,
        )

    def _compute_cos_sin_cache(self) -> torch.Tensor:
        exponents = torch.arange(0, self.rotary_dim, 2, dtype=torch.float64)
        inv_freq = self.base ** (-exponents / self.rotary_dim)
        positions = torch.arange(self.max_position_embeddings, dtype=torch.float64)
        angles = torch.outer(positions, inv_freq)
        return torch.cat((angles.cos(), angles.sin()), dim=-1).float()


def ssmax_scale(positions: torch.Tensor) -> torch.Tensor:
    """Length-dependent query scale of the NoPE layers (clipped SSMax)."""
    base = 1.0 + (positions.float() + 1.0) / 2048.0
    return (base / 3.0).pow(0.1).clamp_min(1.0)


class River1Attention(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_idx: int,
        conv_state: PagedConvState,
        rotary_emb: River1RotaryEmbedding,
        prefix: str,
    ) -> None:
        super().__init__()
        config: River1Config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        hidden_size = config.hidden_size
        self.is_global = config.layer_types[layer_idx] == "full_attention"
        if self.is_global:
            self.head_dim = config.global_mla_head_dim
            num_heads = hidden_size // self.head_dim
            num_kv_heads = config.global_mla_kv_heads
        else:
            self.head_dim = config.head_dim
            num_heads, num_kv_heads = config.num_attention_heads, config.local_kv_heads
        tp_size = get_tensor_model_parallel_world_size()
        if num_kv_heads % tp_size:
            raise ValueError(
                f"River-1 needs a tensor parallel size that divides its "
                f"{num_kv_heads} KV heads, got {tp_size}"
            )
        self.num_kv_heads = num_kv_heads // tp_size
        self.xsa_eps = config.exclusive_self_attention_eps

        def column_linear(name: str, input_size: int, size: int):
            return ColumnParallelLinear(
                input_size,
                size,
                bias=False,
                quant_config=quant_config,
                return_bias=False,
                prefix=f"{prefix}.{name}",
            )

        self.input_norm = River1GatedNorm(config, quant_config, f"{prefix}.input_norm")
        kv_size = num_kv_heads * self.head_dim
        self.w_q = column_linear("w_q", hidden_size, num_heads * self.head_dim)
        kernel_size = config.short_conv_kernel
        if self.is_global:
            latent_dim = config.global_mla_latent_dim
            self.w_c = ReplicatedLinear(
                hidden_size,
                latent_dim,
                bias=False,
                quant_config=quant_config,
                return_bias=False,
                prefix=f"{prefix}.w_c",
            )
            self.sconv_c = River1ShortConv(
                latent_dim, kernel_size, conv_state, KV_STREAM
            )
            self.w_k = column_linear("w_k", latent_dim, kv_size)
            self.w_v = column_linear("w_v", latent_dim, kv_size)
        else:
            self.w_k = column_linear("w_k", hidden_size, kv_size)
            self.sconv_k = River1ShortConv(
                kv_size // tp_size, kernel_size, conv_state, KV_STREAM
            )
            self.w_v = column_linear("w_v", hidden_size, kv_size)
        self.attn_gate = column_linear("attn_gate", hidden_size, num_heads)
        self.w_o = RowParallelLinear(
            num_heads * self.head_dim,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.w_o",
        )
        self.qk_norm = RMSNorm(self.head_dim, eps=config.qk_norm_eps, has_weight=False)
        self.rotary_emb = None if self.is_global else rotary_emb
        self.attn = Attention(
            num_heads // tp_size,
            self.head_dim,
            config.qk_mult * self.head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            cache_config=vllm_config.cache_config,
            quant_config=quant_config,
            per_layer_sliding_window=None if self.is_global else config.sliding_window,
            prefix=f"{prefix}.attn",
        )

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x)
        q = self.w_q(x)
        if self.is_global:
            latent = self.sconv_c(self.w_c(x), positions)
            k, v = self.w_k(latent), self.w_v(latent)
        else:
            k, v = self.sconv_k(self.w_k(x), positions), self.w_v(x)
        q, k = (self.qk_norm(t.view(-1, self.head_dim)).view_as(t) for t in (q, k))
        if self.rotary_emb is not None:
            q, k = self.rotary_emb(positions, q, k)
        else:
            q = (q.float() * ssmax_scale(positions)[:, None]).to(q.dtype)
        y = self.attn(q, k, v)
        return self.w_o(self._exclude_self(y, v, self.attn_gate(x)))

    def _exclude_self(
        self, y: torch.Tensor, v: torch.Tensor, gate: torch.Tensor
    ) -> torch.Tensor:
        """Exclusive self-attention: drop each head output's component along the
        token's own value, then scale the head by its gate."""
        num_tokens = y.shape[0]
        out = y.view(num_tokens, self.num_kv_heads, -1, self.head_dim).float()
        own = v.view(num_tokens, self.num_kv_heads, 1, self.head_dim).float()
        norm = own.square().sum(-1, keepdim=True) + self.xsa_eps
        out = out - (out * own).sum(-1, keepdim=True) / norm * own
        gate = gate.float().sigmoid().view(num_tokens, self.num_kv_heads, -1, 1)
        return (out * (2.0 * gate)).to(y.dtype).view_as(y)
