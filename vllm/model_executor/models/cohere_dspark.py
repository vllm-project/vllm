# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable

import torch
from torch import nn

from vllm import _custom_ops as ops
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
from vllm.model_executor.utils import refill_derived
from vllm.transformers_utils.configs.cohere_dspark import CohereDSparkConfig
from vllm.v1.worker.gpu.spec_decode.dspark.cohere_config import (
    CohereDSparkSpeculatorConfig,
)
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

from .commandr import CohereMLP, RMSNorm
from .qwen3_dflash import (
    DFlashQwen3Attention,
    DFlashQwen3ForCausalLM,
    DFlashQwen3Model,
)
from .qwen3_dspark import DSparkConfidenceHead, DSparkMarkovHead
from .utils import AutoWeightsLoader, WeightsMapper, maybe_prefix

_DRAFT_LOGITS_DTYPE = torch.float32


class CohereDSparkRotaryEmbedding(RotaryEmbedding):
    """Rotate BF16 activations with FP32 coefficients."""

    def _match_cos_sin_cache_dtype(self, query: torch.Tensor) -> torch.Tensor:
        # The CUDA rotary op supports different cache and activation dtypes.
        return self.cos_sin_cache.to(device=query.device)

    def forward_cuda(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # The native IR fallback casts the coefficients to the input dtype.
        ops.rotary_embedding(
            positions,
            query,
            key,
            self.head_size,
            self._match_cos_sin_cache_dtype(query),
            self.is_neox_style,
        )
        return query, key

    def forward_native(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        rotated_q, rotated_k = super().forward_native(
            positions, query.float(), key.float() if key is not None else None
        )
        if key is not None:
            assert rotated_k is not None
            rotated_k = rotated_k.to(key.dtype)
        return rotated_q.to(query.dtype), rotated_k

    forward_cpu = forward_native


class CohereDSparkDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        config: CohereDSparkConfig,
        layer_idx: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.self_attn = DFlashQwen3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            rope_parameters=config.rope_parameters,
            max_position=config.max_position_embeddings,
            sliding_window=config.sliding_window,
            causal=False,
            is_neox_style=False,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
        )
        self.self_attn.q_norm = nn.Identity()
        self.self_attn.k_norm = nn.Identity()
        self.self_attn.o_proj.reduce_results = False
        self.mlp = CohereMLP(config, quant_config=quant_config, prefix=f"{prefix}.mlp")
        self.input_layernorm = RMSNorm((config.hidden_size,), eps=config.rms_norm_eps)
        self.norm_layer_2 = RMSNorm((config.hidden_size,), eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        normalized, _ = self.input_layernorm(hidden_states)
        attention_output = self.self_attn(positions, normalized)
        if self.tp_size > 1:
            attention_output = tensor_model_parallel_all_reduce(attention_output)
        hidden_states = hidden_states + attention_output
        normalized, _ = self.norm_layer_2(hidden_states)
        mlp_output = self.mlp(normalized)
        if self.tp_size > 1:
            mlp_output = tensor_model_parallel_all_reduce(mlp_output)
        return hidden_states + mlp_output, hidden_states


class CohereDSparkMarkovHead(DSparkMarkovHead):
    def __init__(self, config, prefix: str) -> None:
        rank = config.markov_rank
        super().__init__(config.vocab_size, config.draft_vocab_size, rank, prefix)
        self.joint_proj = nn.Linear(config.hidden_size + 2 * rank, 3 * rank)

    def step(
        self,
        hidden: torch.Tensor,
        previous_embedding: torch.Tensor,
        state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if state is None:
            state = torch.zeros_like(previous_embedding)
        joint = self.joint_proj(
            torch.cat((state, previous_embedding, hidden.to(state.dtype)), dim=-1)
        )
        gate, candidate, output = joint.chunk(3, dim=-1)
        gate = gate.sigmoid()
        return output.tanh(), gate * state + (1 - gate) * candidate.tanh()


class CohereDSparkBackbone(DFlashQwen3Model):
    decoder_layer_cls = CohereDSparkDecoderLayer
    hf_to_vllm_mapper = DFlashQwen3Model.hf_to_vllm_mapper | WeightsMapper(
        orig_to_new_substr={".post_attention_layernorm.": ".norm_layer_2."}
    )

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,
            start_layer_id=start_layer_id,
            prefix=prefix,
        )
        config = self.config
        self.draft_rotary_emb = CohereDSparkRotaryEmbedding(
            head_size=config.head_dim,
            rotary_dim=config.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_parameters["rope_theta"],
            is_neox_style=False,
            dtype=torch.float32,
        )
        for layer in self.layers:
            layer.self_attn.rotary_emb = self.draft_rotary_emb
        self.norm = RMSNorm((config.hidden_size,), eps=config.rms_norm_eps)

        self.markov_head = CohereDSparkMarkovHead(
            config, prefix=maybe_prefix(prefix, "markov_head")
        )
        self.confidence_head: DSparkConfidenceHead | None = None
        if getattr(config, "enable_confidence_head", False):
            with_markov = getattr(config, "confidence_head_with_markov", False)
            self.confidence_head = DSparkConfidenceHead(
                config.hidden_size + (config.markov_rank if with_markov else 0),
                prefix=maybe_prefix(prefix, "confidence_head"),
                bias=True,
                with_markov=with_markov,
            )

    def _build_fused_kv_buffers(self) -> None:
        # Cohere has bias-free BF16 projections and no per-head Q/K norms.
        layers = [layer.self_attn for layer in self.layers]
        attn = layers[0]
        refill_derived(
            self,
            "_fused_kv_weight",
            torch.cat([layer.qkv_proj.weight.data[layer.q_size :] for layer in layers]),
        )
        self._hidden_norm_weight = self.hidden_norm.weight.data
        self._rms_norm_eps = self.config.rms_norm_eps
        self._num_attn_layers = len(layers)
        self._head_dim = attn.head_dim
        self._num_kv_heads = attn.num_kv_heads
        self._attn_layers = [layer.attn for layer in layers]

    def _normalize_context_k(self, all_k: torch.Tensor) -> torch.Tensor:
        return all_k

    def _apply_context_rope(
        self, all_k: torch.Tensor, context_positions: torch.Tensor
    ) -> None:
        flat_keys = all_k.flatten(0, 1)
        positions = context_positions.repeat(all_k.shape[0])
        if all_k.is_cuda:
            self.draft_rotary_emb.forward_cuda(positions, flat_keys)
        else:
            rotated, _ = self.draft_rotary_emb.forward_native(positions, flat_keys)
            flat_keys.copy_(rotated)


class CohereDSparkModel(DFlashQwen3ForCausalLM):
    """Standalone Cohere DSpark draft with a compact, draft-owned head."""

    speculator_config_class = CohereDSparkSpeculatorConfig
    model_cls = CohereDSparkBackbone
    has_own_embed_tokens = False
    has_own_lm_head = True
    has_recurrent_markov_head = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        # Keep draft logits in FP32 independently of the target head dtype.
        self.logits_processor.head_dtype = _DRAFT_LOGITS_DTYPE
        spec = vllm_config.speculative_config
        assert spec is not None
        confidence_head = self.model.confidence_head
        self.confidence_uses_token_embedding = (
            spec.enable_adaptive_verification
            and confidence_head is not None
            and confidence_head.with_markov
        )

    def compute_draft_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.logits_processor(self.lm_head, hidden)

    def map_draft_to_target(self, ids: torch.Tensor) -> torch.Tensor:
        return ids + self.draft_id_to_target_id[ids]

    def markov_step(
        self, prev: torch.Tensor, hidden: torch.Tensor, state: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        head = self.model.markov_head
        embedding = head.embed(prev)
        features, state = head.step(hidden, embedding, state)
        if self.confidence_uses_token_embedding:
            # Confidence was trained on the token embedding, not the RNN output.
            features = torch.cat((features, embedding), dim=-1)
        return features, state

    def markov_bias(self, features: torch.Tensor) -> torch.Tensor:
        if self.confidence_uses_token_embedding:
            features = features[..., : self.config.markov_rank]
        return self.model.markov_head.bias(features, self.logits_processor)

    def compute_confidence(
        self, hidden: torch.Tensor, features: torch.Tensor
    ) -> torch.Tensor:
        confidence_head = self.model.confidence_head
        assert confidence_head is not None
        if self.confidence_uses_token_embedding:
            features = features[..., self.config.markov_rank :]
        return confidence_head(hidden, features).sigmoid()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        tensors = dict(weights)
        required = {
            "lm_head.weight",
            "d2t",
            "markov_head.joint_proj.weight",
            "markov_head.joint_proj.bias",
            "markov_head.markov_w1.weight",
            "markov_head.markov_w2.weight",
        }
        if self.model.confidence_head is not None:
            required.update(
                ("confidence_head.proj.weight", "confidence_head.proj.bias")
            )
        if missing := required - tensors.keys():
            raise ValueError(f"Cohere DSpark checkpoint is missing: {sorted(missing)}")
        if "embed_tokens.weight" in tensors:
            raise ValueError("Cohere DSpark uses the target's input embedding.")

        offsets = tensors.pop("d2t")
        size = self.config.draft_vocab_size
        if offsets.dtype != torch.int64 or offsets.shape != (size,):
            raise ValueError("Cohere DSpark requires one int64 d2t per head row.")
        mapped = offsets + torch.arange(size, device=offsets.device)
        if (
            torch.any((mapped < 0) | (mapped >= self.config.vocab_size))
            or mapped.unique().numel() != size
        ):
            raise ValueError("Cohere DSpark d2t must map to unique target IDs.")

        def remap():
            yield "draft_id_to_target_id", offsets
            for name, weight in tensors.items():
                if self.model.confidence_head is None and name.startswith(
                    "confidence_head."
                ):
                    continue
                yield name if name == "lm_head.weight" else f"model.{name}", weight

        loaded = AutoWeightsLoader(self).load_weights(remap())
        return loaded | {"model.embed_tokens.weight", "model.mask_embedding"}


class CohereDSparkSpeculator(DSparkSpeculator):
    def draft_logits_spec(self, vllm_config: VllmConfig) -> tuple[torch.dtype, float]:
        # Match the FP32 draft head and Markov correction.
        return _DRAFT_LOGITS_DTYPE, 0.0
