# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cosmos4 text backbone for vLLM, following ``modeling_cosmos4.py`` of imaginaire4 MR !16745.

* Attention: GQA, per-head QK RMSNorm, one sink logit per query head. Five sliding-window
  layers (window 512, RoPE) then one full layer without position encoding.
* Layer 0 is a dense SwiGLU. Every other layer is a latent MoE: an fp32 sigmoid router
  selects ``top_k(s + bias)`` and weights by ``s / sum(s) * routed_scaling_factor``; tokens
  are projected to the latent width, run through the routed experts, RMS-normalized and
  projected back; one shared expert runs on the full hidden state.

The checkpoint stores split ``{q,k,v}_proj`` and ``{gate,up}_proj`` tensors (query head ``h``
uses KV head ``h // groups``; experts are output-first ``[E, I, L]`` / ``[E, L, I]``).
Single GPU only: no tensor or expert parallelism.
"""

import re
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
from vllm.model_executor.model_loader.weight_utils import make_attention_sink
from vllm.v1.attention.backend import AttentionType

from vllm.transformers_utils.configs.cosmos4 import Cosmos4TextConfig

SLIDING_ATTENTION = "sliding_attention"


class Cosmos4RMSNorm(nn.Module):
    """``x * rsqrt(mean(x^2) + eps) * weight`` in fp32, rounded once."""

    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [...,D]
        x32 = x.to(torch.float32)
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight.to(torch.float32) * x32).to(x.dtype)


class Cosmos4MLP(nn.Module):
    """SwiGLU with the product computed in fp32 and rounded once (dense layer and shared expert)."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [N,D]
        gate = self.gate_proj(x).to(torch.float32)
        up = self.up_proj(x).to(torch.float32)
        return self.down_proj((F.silu(gate) * up).to(x.dtype))


class Cosmos4Router(nn.Module):
    def __init__(self, config: Cosmos4TextConfig) -> None:
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        self.weight = nn.Parameter(torch.empty(config.num_experts, config.hidden_size), requires_grad=False)
        # Selection-only bias, kept in fp32: rounding it changes which experts are selected.
        self.expert_bias = nn.Parameter(torch.zeros(config.num_experts, dtype=torch.float32), requires_grad=False)

    def logits(self, x: torch.Tensor) -> torch.Tensor:  # [N,D] -> [N,E] fp32
        return F.linear(x.to(torch.float32), self.weight.to(torch.float32))

    def route(
        self, hidden_states: torch.Tensor, gating_output: torch.Tensor, topk: int, renormalize: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:  # [N,K] fp32, [N,K]
        del hidden_states, renormalize
        scores = torch.sigmoid(gating_output.to(torch.float32))  # [N,E]
        indices = torch.topk(scores + self.expert_bias.to(torch.float32), topk, dim=-1).indices  # [N,K]
        weights = scores.gather(-1, indices)  # [N,K]
        if self.norm_topk_prob and topk > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return weights * self.routed_scaling_factor, indices


class Cosmos4MoE(nn.Module):
    def __init__(self, config: Cosmos4TextConfig, prefix: str) -> None:
        super().__init__()
        if config.scoring_func != "sigmoid" or not config.router_bias_for_selection_only:
            raise ValueError("Cosmos4 routing is sigmoid with a selection-only bias")
        self.router = Cosmos4Router(config)
        self.latent_down_proj = nn.Linear(config.hidden_size, config.moe_latent_size, bias=False)
        self.latent_norm: nn.Module = (
            Cosmos4RMSNorm(config.moe_latent_size, config.rms_norm_eps) if config.use_latent_norm else nn.Identity()
        )
        self.latent_up_proj = nn.Linear(config.moe_latent_size, config.hidden_size, bias=False)
        self.shared_expert: Cosmos4MLP | None = (
            Cosmos4MLP(config.hidden_size, config.shared_expert_intermediate_size)
            if config.num_shared_experts
            else None
        )
        self.experts = FusedMoEFactory(
            num_experts=config.num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.moe_latent_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            custom_routing_function=self.router.route,
            activation="silu",
            prefix=f"{prefix}.experts",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [N,D]
        routed = self.experts(hidden_states=self.latent_down_proj(x), router_logits=self.router.logits(x))  # [N,L]
        output = self.latent_up_proj(self.latent_norm(routed))
        if self.shared_expert is not None:
            output = output + self.shared_expert(x)
        return output


class Cosmos4Attention(nn.Module):
    def __init__(self, config: Cosmos4TextConfig, layer_idx: int, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        sliding = config.layer_types[layer_idx] == SLIDING_ATTENTION
        self.use_rope = sliding or config.full_attention_rope
        self.rope_theta = float(config.rope_theta)
        bias = config.attention_bias
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=bias)
        self.q_norm: nn.Module = (
            Cosmos4RMSNorm(self.head_dim, config.rms_norm_eps) if config.use_qk_norm else nn.Identity()
        )
        self.k_norm: nn.Module = (
            Cosmos4RMSNorm(self.head_dim, config.rms_norm_eps) if config.use_qk_norm else nn.Identity()
        )
        # Checkpoint name: ``sink_logit``.
        self.sinks = make_attention_sink(self.num_heads) if config.use_attention_sinks else None
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            cache_config=vllm_config.cache_config,
            quant_config=vllm_config.quant_config,
            # vLLM's window counts the query itself: keys q-511..q, Megatron's --window-size 511,0.
            per_layer_sliding_window=config.sliding_window if sliding else None,
            attn_type=AttentionType.DECODER,
            prefix=f"{prefix}.attn",
            sinks=self.sinks,
        )

    def _rotate(self, states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:  # [N,H,hd]
        states32 = states.to(torch.float32)
        first, second = states32.chunk(2, dim=-1)
        return (states32 * cos + torch.cat((-second, first), dim=-1) * sin).to(states.dtype)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:  # [N,D], [N]
        num_tokens = x.shape[0]
        query = self.q_norm(self.q_proj(x).view(num_tokens, self.num_heads, self.head_dim))
        key = self.k_norm(self.k_proj(x).view(num_tokens, self.num_kv_heads, self.head_dim))
        value = self.v_proj(x)
        if self.use_rope:
            exponents = torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=x.device) / self.head_dim
            freqs = positions.to(torch.float32).unsqueeze(-1) * (1.0 / (self.rope_theta**exponents))  # [N,hd/2]
            emb = torch.cat((freqs, freqs), dim=-1).unsqueeze(1)  # [N,1,hd]
            cos, sin = emb.cos(), emb.sin()
            query, key = self._rotate(query, cos, sin), self._rotate(key, cos, sin)
        output = self.attn(query.reshape(num_tokens, -1), key.reshape(num_tokens, -1), value)
        return self.o_proj(output.reshape(num_tokens, -1))


class Cosmos4DecoderLayer(nn.Module):
    def __init__(self, config: Cosmos4TextConfig, layer_idx: int, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        self.self_attn = Cosmos4Attention(config, layer_idx, vllm_config, f"{prefix}.self_attn")
        self.mlp: nn.Module = (
            Cosmos4MLP(config.hidden_size, config.intermediate_size)
            if layer_idx in config.mlp_only_layers
            else Cosmos4MoE(config, f"{prefix}.mlp")
        )
        self.input_layernorm = Cosmos4RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Cosmos4RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), positions)
        return x + self.mlp(self.post_attention_layernorm(x))


class Cosmos4TextModel(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        config: Cosmos4TextConfig = vllm_config.model_config.hf_config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            Cosmos4DecoderLayer(config, index, vllm_config, f"{prefix}.layers.{index}")
            for index in range(config.num_hidden_layers)
        )
        self.norm = Cosmos4RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self, input_ids: torch.Tensor | None, positions: torch.Tensor, inputs_embeds: torch.Tensor | None
    ) -> torch.Tensor:
        x = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x, positions)
        return self.norm(x)


_EXPERT_TENSOR = re.compile(r"(.*\.mlp\.experts)\.(gate_proj|up_proj|down_proj)$")


class Cosmos4ForCausalLM(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        if vllm_config.parallel_config.tensor_parallel_size != 1:
            raise ValueError("The Cosmos4 vLLM model runs on one GPU (tensor_parallel_size=1)")
        self.config: Cosmos4TextConfig = vllm_config.model_config.hf_config
        self.model = Cosmos4TextModel(vllm_config, f"{prefix}model" if not prefix else f"{prefix}.model")
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: object | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        intermediate = self.config.moe_intermediate_size
        loaded: set[str] = set()
        halves: dict[str, set[str]] = {}
        for name, tensor in weights:
            match = _EXPERT_TENSOR.fullmatch(name)
            if match is not None:
                base, kind = match.groups()
                if kind == "down_proj":  # [E,L,I]
                    target = f"{base}.routed_experts.w2_weight"
                    param = params[target]
                    self._copy(param, tensor, target)
                    loaded.add(target)
                else:  # gate/up [E,I,L] -> w13 [E,2I,L] = [gate; up]
                    target = f"{base}.routed_experts.w13_weight"
                    param = params[target]
                    if param.shape != (tensor.shape[0], 2 * intermediate, tensor.shape[2]):
                        raise ValueError(f"{target}: parameter {tuple(param.shape)}, checkpoint {tuple(tensor.shape)}")
                    start = 0 if kind == "gate_proj" else intermediate
                    param.data[:, start : start + intermediate].copy_(tensor)
                    done = halves.setdefault(target, set())
                    done.add(kind)
                    if len(done) == 2:
                        loaded.add(target)
                continue
            target = name.replace(".self_attn.sink_logit", ".self_attn.sinks")
            param = params[target]
            self._copy(param, tensor, target)
            loaded.add(target)
        return loaded

    @staticmethod
    def _copy(param: torch.Tensor, tensor: torch.Tensor, name: str) -> None:
        if param.shape != tensor.shape:
            raise ValueError(f"{name}: parameter {tuple(param.shape)}, checkpoint {tuple(tensor.shape)}")
        param.data.copy_(tensor)
