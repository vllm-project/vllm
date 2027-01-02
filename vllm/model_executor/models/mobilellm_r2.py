# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only MobileLLM-R2 model compatible with HuggingFace weights.

MobileLLM-R2 is a dense 2.5B decoder with several nonstandard pieces:
norm-preserving gated residuals, an attention output gate fed by extra
qkv_proj output dims, scaleless QK/o/post norms, a fixed query scale,
an input-scaled post-FFN norm, normalized token embeddings,
zero-centered RMSNorm gamma (folded into the weights at load time),
and logit soft-capping.
"""

from collections.abc import Iterable
from itertools import islice

import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.mobilellm_r2 import MobileLLMR2Config

from .interfaces import SupportsPP
from .utils import (
    PPMissingLayer,
    extract_layer_index,
    is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)


def _norm_eps(config: MobileLLMR2Config) -> float:
    return getattr(config, "norm_eps", None) or config.rms_norm_eps


def _ffn_hidden_dim(config: MobileLLMR2Config) -> int:
    hidden = getattr(config, "ffn_hidden_dim", None)
    if hidden is not None:
        return hidden
    if getattr(config, "hidden_dim", None) is not None:
        return config.hidden_dim
    h = int(config.ffn_dim_multiplier * config.hidden_size)
    multiple = config.multiple_of
    return ((h + multiple - 1) // multiple) * multiple


class GatedResidual(nn.Module):
    """Norm-preserving residual: alpha * stream + beta * branch.

    beta = sigmoid(gate / temperature) per channel and
    alpha = sqrt(clamp(1 - beta^2, min=eps)), computed in float32.
    With the gate disabled this is a plain residual add.
    """

    def __init__(
        self,
        hidden_size: int,
        temperature: float,
        eps: float,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.temperature = temperature
        self.eps = eps
        self.gate = (
            nn.Parameter(torch.zeros(hidden_size), requires_grad=False)
            if enabled
            else None
        )

    def forward(self, stream: torch.Tensor, branch: torch.Tensor) -> torch.Tensor:
        if self.gate is None:
            return stream + branch
        w = self.gate.float() / self.temperature
        beta = torch.sigmoid(w)
        # 1 - beta^2 in a form that stays accurate for large |w|.
        alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=self.eps))
        out = alpha * stream.float() + beta * branch.float()
        return out.to(stream.dtype)


class InputScaledRMSNorm(nn.Module):
    """Scaleless RMSNorm over (weight * x); the checkpoint's
    zero-centered gamma is folded into weight at load time."""

    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size), requires_grad=False)
        self.norm = RMSNorm(hidden_size, eps=eps, has_weight=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.weight * x)


class MobileLLMR2Attention(nn.Module):
    def __init__(
        self,
        config: MobileLLMR2Config,
        layer_idx: int,
        quant_config: QuantizationConfig | None = None,
        cache_config: CacheConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim
        self.total_num_heads = config.num_attention_heads
        self.total_num_kv_heads = config.num_key_value_heads
        tp_size = get_tensor_model_parallel_world_size()
        assert self.total_num_heads % tp_size == 0
        assert self.total_num_kv_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.use_o_gate = config.use_attn_o_gate

        # NoPE layers count backward from the last layer.
        self.nope = not config.use_rope or (
            config.every_n_layers_nope is not None
            and (config.num_hidden_layers - layer_idx - 1) % config.every_n_layers_nope
            == 0
        )
        self.use_qk_norm = config.use_qk_norm and not (
            self.nope and config.nope_no_qk_norm
        )
        # Queries are scaled by scale_query_base / sqrt(head_dim) after
        # QK norm; fold that into the attention score scaling.
        if self.use_qk_norm:
            self.scaling = config.scale_query_base / self.head_dim
        else:
            self.scaling = self.head_dim**-0.5

        eps = _norm_eps(config)
        self.qkv_proj_norm = RMSNorm(self.hidden_size, eps=eps)
        # One fused projection: [q, k, v] plus, when enabled, the
        # attention output gate logits (one per query channel).
        output_sizes = [
            self.total_num_heads * self.head_dim,
            self.total_num_kv_heads * self.head_dim,
            self.total_num_kv_heads * self.head_dim,
        ]
        if self.use_o_gate:
            output_sizes.append(self.total_num_heads * self.head_dim)
        self.qkv_proj = MergedColumnParallelLinear(
            input_size=self.hidden_size,
            output_sizes=output_sizes,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            input_size=self.total_num_heads * self.head_dim,
            output_size=self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.qk_norm = (
            RMSNorm(
                hidden_size=self.head_dim,
                eps=eps,
                has_weight=False,
                dtype=torch.float32,
            )
            if self.use_qk_norm
            else None
        )
        self.o_norm = (
            RMSNorm(
                hidden_size=self.head_dim,
                eps=eps,
                has_weight=False,
                dtype=torch.float32,
            )
            if config.use_attn_o_norm
            else None
        )
        # Adjacent dimension pairs rotate together (interleaved style).
        self.rotary_emb = (
            get_rope(
                self.head_dim,
                max_position=config.max_position_embeddings,
                rope_parameters=config.rope_parameters,
                is_neox_style=False,
            )
            if not self.nope
            else None
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(self.qkv_proj_norm(hidden_states))
        splits = [self.q_size, self.kv_size, self.kv_size]
        if self.use_o_gate:
            splits.append(self.q_size)
            q, k, v, o_gate = qkv.split(splits, dim=-1)
        else:
            q, k, v = qkv.split(splits, dim=-1)
            o_gate = None

        if self.qk_norm is not None:
            q = self.qk_norm(q.reshape(-1, self.head_dim).float())
            q = q.reshape(-1, self.q_size).to(hidden_states.dtype)
            k = self.qk_norm(k.reshape(-1, self.head_dim).float())
            k = k.reshape(-1, self.kv_size).to(hidden_states.dtype)
        if self.rotary_emb is not None:
            q, k = self.rotary_emb(positions, q, k)

        attn_output = self.attn(q, k, v)
        if self.o_norm is not None:
            attn_output = self.o_norm(attn_output.reshape(-1, self.head_dim).float())
            attn_output = attn_output.reshape(-1, self.q_size).to(hidden_states.dtype)
        if o_gate is not None:
            attn_output = torch.sigmoid(o_gate) * attn_output
        output, _ = self.o_proj(attn_output)
        return output


class MobileLLMR2MLP(nn.Module):
    def __init__(
        self,
        config: MobileLLMR2Config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        intermediate_size = _ffn_hidden_dim(config)
        self.norm = RMSNorm(config.hidden_size, eps=_norm_eps(config))
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size=config.hidden_size,
            output_sizes=[intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            input_size=intermediate_size,
            output_size=config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(self.norm(x))
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class MobileLLMR2DecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        super().__init__()
        config: MobileLLMR2Config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        cache_config = vllm_config.cache_config
        layer_idx = extract_layer_index(prefix)

        self.attention = MobileLLMR2Attention(
            config=config,
            layer_idx=layer_idx,
            quant_config=quant_config,
            cache_config=cache_config,
            prefix=f"{prefix}.attention",
        )
        self.feed_forward = MobileLLMR2MLP(
            config=config,
            quant_config=quant_config,
            prefix=f"{prefix}.feed_forward",
        )
        if config.post_norm_affine:
            self.post_attn_norm = RMSNorm(config.hidden_size, eps=config.post_norm_eps)
        else:
            self.post_attn_norm = RMSNorm(
                config.hidden_size, eps=config.post_norm_eps, has_weight=False
            )
        if config.use_ffn_learnable_scales:
            self.post_ffn_norm: nn.Module = InputScaledRMSNorm(
                config.hidden_size, eps=config.post_norm_eps
            )
        else:
            self.post_ffn_norm = RMSNorm(
                config.hidden_size, eps=config.post_norm_eps, has_weight=False
            )
        self.add_attn = GatedResidual(
            config.hidden_size,
            temperature=config.residual_gate_temperature,
            eps=config.residual_gate_eps,
            enabled=config.use_residual_gate,
        )
        self.add_ffn = GatedResidual(
            config.hidden_size,
            temperature=config.residual_gate_temperature,
            eps=config.residual_gate_eps,
            enabled=config.use_residual_gate,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        branch = self.attention(positions, hidden_states)
        hidden_states = self.add_attn(hidden_states, self.post_attn_norm(branch))
        branch = self.feed_forward(hidden_states)
        hidden_states = self.add_ffn(hidden_states, self.post_ffn_norm(branch))
        return hidden_states


@support_torch_compile
class MobileLLMR2Model(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config: MobileLLMR2Config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config

        if get_pp_group().is_first_rank or (
            config.tie_word_embeddings and get_pp_group().is_last_rank
        ):
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
            )
        else:
            self.embed_tokens = PPMissingLayer()
        self.embed_norm = (
            RMSNorm(config.hidden_size, eps=_norm_eps(config), has_weight=False)
            if config.normalize_tok_embeddings
            else None
        )
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: MobileLLMR2DecoderLayer(
                vllm_config=vllm_config, prefix=prefix
            ),
            prefix=f"{prefix}.layers",
        )
        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=_norm_eps(config))
        else:
            self.norm = PPMissingLayer()

        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], config.hidden_size
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        if self.embed_norm is not None:
            hidden_states = self.embed_norm(hidden_states)
        return hidden_states

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]

        for layer in islice(self.layers, self.start_layer, self.end_layer):
            hidden_states = layer(positions, hidden_states)

        if not get_pp_group().is_last_rank:
            return IntermediateTensors({"hidden_states": hidden_states})
        return self.norm(hidden_states)


class MobileLLMR2ForCausalLM(nn.Module, SupportsPP):
    embedding_modules = {
        "embed_tokens": "input_embeddings",
        "lm_head": "output_embeddings",
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config: MobileLLMR2Config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config

        self.model = MobileLLMR2Model(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            if config.tie_word_embeddings:
                self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
            # cap * tanh(m * z / cap) == m * soft_cap(z; cap / m), which
            # is the order LogitsProcessor applies.
            cap = config.output_soft_cap_temp
            multiplier = config.output_multiplier
            self.logits_processor = LogitsProcessor(
                config.vocab_size,
                scale=multiplier,
                soft_cap=None if cap is None else cap / multiplier,
            )
        else:
            self.lm_head = PPMissingLayer()

        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def compute_logits_local(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        config = self.config
        gain = 1.0 if config.norm_zero_centered_gamma else 0.0
        # Checkpoint norm weights store gamma - 1; fold the center back
        # in at load. The final norm has its own gain center.
        folded_suffixes = (
            ".attention.qkv_proj_norm.weight",
            ".feed_forward.norm.weight",
            ".post_ffn_norm.weight",
        )
        if config.post_norm_affine:
            folded_suffixes += (".post_attn_norm.weight",)
        renames = {
            "tok_embeddings.weight": "model.embed_tokens.weight",
            "output_norm.weight": "model.norm.weight",
        }
        # Fused checkpoint tensors and their shard layout in the merged
        # projections: (param suffix, [(shard_id, size), ...]).
        q_dim = config.num_attention_heads * config.head_dim
        kv_dim = config.num_key_value_heads * config.head_dim
        qkv_shards = [(0, q_dim), (1, kv_dim), (2, kv_dim)]
        if config.use_attn_o_gate:
            qkv_shards.append((3, q_dim))
        stacked = {
            ".feed_forward.w1.weight": (".feed_forward.gate_up_proj.weight", 0),
            ".feed_forward.w3.weight": (".feed_forward.gate_up_proj.weight", 1),
            ".feed_forward.w2.weight": (".feed_forward.down_proj.weight", None),
        }

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        def load(name: str, weight: torch.Tensor, shard_id=None) -> None:
            if is_pp_missing_parameter(name, self):
                return
            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            if shard_id is None or weight_loader is default_weight_loader:
                weight_loader(param, weight)
            else:
                weight_loader(param, weight, shard_id)
            loaded_params.add(name)

        for name, loaded_weight in weights:
            if name == "output.weight":
                # Tied to tok_embeddings.weight; some checkpoints store it.
                continue
            if name in renames:
                if name == "output_norm.weight":
                    loaded_weight = loaded_weight + config.output_norm_gain_center
                load(renames[name], loaded_weight)
                continue
            if name.endswith(".attention.qkv_proj.weight"):
                param_name = f"model.{name}"
                offset = 0
                for shard_id, size in qkv_shards:
                    load(
                        param_name,
                        loaded_weight[offset : offset + size],
                        shard_id,
                    )
                    offset += size
                continue
            for suffix, (param_suffix, shard_id) in stacked.items():
                if name.endswith(suffix):
                    load(
                        f"model.{name[: -len(suffix)]}{param_suffix}",
                        loaded_weight,
                        shard_id,
                    )
                    break
            else:
                if name.endswith(folded_suffixes) and gain:
                    loaded_weight = loaded_weight + gain
                load(f"model.{name}", loaded_weight)

        return loaded_params
