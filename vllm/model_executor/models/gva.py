# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decoder-only model with Grouped Value Attention (GVA).

Each layer caches G value vectors (d_h each) and one RoPE key (d_r) per token,
G * d_h + d_r numbers in all. Head h's content key is v_g @ key_synth[h] with
g = h // (H // G), so key_synth is folded into the query instead and content
keys are never computed or cached. See GVAConfig for the projections.
"""

from collections.abc import Iterable

import torch
from torch import nn

from vllm import _custom_ops as ops
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention.gva_attention import GVAAttention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.gva import GVAConfig

from .utils import AutoWeightsLoader, WeightsMapper, maybe_prefix


def rope_cos_sin_cache(inv_freq: torch.Tensor, max_position: int) -> torch.Tensor:
    """[max_position, d_r]: cos then sin of each RoPE frequency (rotate-half
    layout), the table vLLM's rotary_embedding op reads."""
    angles = torch.arange(max_position, dtype=torch.float32)[:, None] * inv_freq
    return torch.cat([angles.cos(), angles.sin()], dim=-1)


def rope_inv_freq(config: GVAConfig, layer_idx: int) -> torch.Tensor:
    # Converted models may keep a different subset of frequencies in each layer.
    if config.rope_inv_freq is not None:
        return torch.tensor(config.rope_inv_freq[layer_idx], dtype=torch.float32)
    d_r = config.qk_rope_head_dim
    exponents = torch.arange(0, d_r, 2, dtype=torch.float32) / d_r
    return config.rope_theta**-exponents


class GVASelfAttention(nn.Module):
    def __init__(
        self,
        config: GVAConfig,
        cos_sin_cache: torch.Tensor,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.num_heads = H = config.num_attention_heads
        self.num_value_groups = G = config.num_value_groups
        self.value_head_dim = d_h = config.value_head_dim
        self.nope_head_dim = d_n = config.qk_nope_head_dim
        self.rope_head_dim = d_r = config.qk_rope_head_dim

        # q_proj | v_proj | k_rope_proj in one GEMM.
        self.qkv_proj = MergedColumnParallelLinear(
            input_size=config.hidden_size,
            output_sizes=[H * (d_n + d_r), G * d_h, d_r],
            bias=config.attention_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.key_synth = nn.Parameter(torch.empty(H, d_h, d_n))
        self.o_proj = RowParallelLinear(
            input_size=H * d_h,
            output_size=config.hidden_size,
            bias=config.o_proj_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.use_qk_norm = config.use_qk_norm
        if self.use_qk_norm:
            self.q_norm = RMSNorm(d_n, eps=config.rms_norm_eps)
            self.q_rope_norm = RMSNorm(d_r, eps=config.rms_norm_eps)

        # RoPE table, shared by all layers with the same frequencies.
        self.register_buffer("cos_sin_cache", cos_sin_cache, persistent=False)

        scale = config.softmax_scale
        if scale is None:
            scale = (d_n + d_r) ** -0.5
        self.attn = GVAAttention(
            num_heads=H,
            num_value_groups=G,
            value_head_dim=d_h,
            rope_head_dim=d_r,
            scale=scale,
            cache_config=cache_config,
            prefix=f"{prefix}.attn",
        )

    def forward(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[0]
        H, d_n, d_r = self.num_heads, self.nope_head_dim, self.rope_head_dim
        qkv, _ = self.qkv_proj(x)
        q, v, k_rope = qkv.split(self.qkv_proj.output_sizes, dim=-1)
        q_nope, q_rope = q.view(T, H, d_n + d_r).split([d_n, d_r], dim=-1)
        if self.use_qk_norm:
            q_nope = self.q_norm(q_nope)
            q_rope = self.q_rope_norm(q_rope)
        # Rotates q_rope and k_rope in place.
        ops.rotary_embedding(positions, q_rope, k_rope, d_r, self.cos_sin_cache, True)
        # q_tilde[t, h] = q_nope[t, h] @ key_synth[h]^T, for all heads in one bmm
        q_tilde = torch.bmm(
            q_nope.transpose(0, 1), self.key_synth.transpose(1, 2)
        ).transpose(0, 1)
        v = v.view(T, self.num_value_groups, self.value_head_dim)
        attn_output = self.attn(q_tilde, q_rope, v, k_rope)
        output, _ = self.o_proj(attn_output.flatten(1))
        return output


class GVAMLP(nn.Module):
    def __init__(
        self,
        config: GVAConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if config.hidden_act != "silu":
            raise ValueError(f"Unsupported activation: {config.hidden_act}.")
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size=config.hidden_size,
            output_sizes=[config.intermediate_size] * 2,
            bias=config.mlp_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            input_size=config.intermediate_size,
            output_size=config.hidden_size,
            bias=config.mlp_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.gate_up_proj(x)
        x, _ = self.down_proj(self.act_fn(x))
        return x


class GVADecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        cos_sin_cache: torch.Tensor,
        prefix: str = "",
    ) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = GVASelfAttention(
            config,
            cos_sin_cache,
            cache_config=vllm_config.cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mlp = GVAMLP(config, quant_config=quant_config, prefix=f"{prefix}.mlp")

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        return self.mlp(hidden_states), residual


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": {0: "b"},
        "positions": {0: "b"},
        "intermediate_tensors": {0: "b"},
        "inputs_embeds": {0: "b"},
    },
)
class GVAModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=vllm_config.quant_config,
        )
        max_position = vllm_config.model_config.max_model_len
        if config.rope_inv_freq is None:  # one table for all layers
            shared = rope_cos_sin_cache(rope_inv_freq(config, 0), max_position)
            tables = [shared] * config.num_hidden_layers
        else:
            tables = [
                rope_cos_sin_cache(rope_inv_freq(config, i), max_position)
                for i in range(config.num_hidden_layers)
            ]
        self.layers = nn.ModuleList(
            GVADecoderLayer(vllm_config, tables[i], prefix=f"{prefix}.layers.{i}")
            for i in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = self.embed_input_ids(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class GVAForCausalLM(nn.Module):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            # checkpoint name: (vLLM name, shard index)
            ".q_proj": (".qkv_proj", 0),
            ".v_proj": (".qkv_proj", 1),
            ".k_rope_proj": (".qkv_proj", 2),
            ".gate_proj": (".gate_up_proj", 0),
            ".up_proj": (".gate_up_proj", 1),
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        if get_tensor_model_parallel_world_size() > 1:
            raise NotImplementedError("GVA models support tensor_parallel_size=1.")
        config = vllm_config.model_config.hf_config
        self.config = config
        self.model = GVAModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if config.tie_word_embeddings:
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # Tied lm_head / embed_tokens weights are detected and loaded once.
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
