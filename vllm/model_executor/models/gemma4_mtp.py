# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Gemma4 MTP (Multi-Token Prediction) model.

The Gemma4 assistant model is a lightweight decoder that shares KV cache
with the target (backbone) model.  All assistant decoder layers are
KV-shared: they only have Q projections (no K/V projections or norms),
and read K/V from the target model's cache at runtime.

Checkpoint layout (``gemma4_assistant``)::

    model.embed_tokens.*          -- token embeddings
    model.layers.{i}.*            -- decoder layers (Q-only attention + MLP)
    model.norm.*                  -- final RMSNorm
    pre_projection.*              -- Linear(2 * backbone_hidden_size, hidden_size)
    post_projection.*             -- Linear(hidden_size, backbone_hidden_size)
    lm_head.*                     -- language model head (tied to embed_tokens)
    masked_embedding.centroids.*  -- centroid projection (when use_ordered_embeddings)
    masked_embedding.token_ordering -- token-to-centroid mapping buffer
"""

from collections.abc import Iterable
from typing import Literal

import torch
from torch import nn

import vllm.envs as envs
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig, get_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fusion.gemma4_post_attn_nvfp4_fusion import (
    is_gemma4_post_attn_pre_ff_nvfp4_available,
    maybe_gemma4_post_attn_pre_ff_nvfp4,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.online.nvfp4 import (
    NVFP4_UNIT_SCALE_AMAX,
    quantize_loaded_linear_nvfp4,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.utils import refill_derived
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.gpu.spec_decode.gemma4.config import Gemma4MTPSpeculatorConfig

from .gemma4 import (
    K_EQ_V_SINGLE_STORE_HEAD_DIM,
    K_EQ_V_SINGLE_STORE_ROPE_ANGLES,
    Gemma4MLP,
    _check_o_proj_permutable,
    _expected_k_eq_v_single_store_layout,
    _get_text_config,
    k_eq_v_single_store_spans,
    permute_head_dims,
    permute_o_proj_inputs_on_load,
)
from .utils import (
    AutoWeightsLoader,
    WeightsMapper,
    extract_layer_index,
    get_draft_quant_config,
    maybe_prefix,
)

logger = init_logger(__name__)


class Gemma4MTPMaskedEmbedder(nn.Module):
    """Sparse logit computation via centroid-based vocabulary masking.

    Instead of computing logits against the full vocabulary, projects
    hidden states to centroid scores, selects top-K centroids, and
    computes logits only for the ~top_k * (vocab_size / num_centroids)
    tokens belonging to those centroids.
    """

    token_ordering: torch.Tensor

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        num_centroids: int,
        centroid_intermediate_top_k: int,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.num_centroids = num_centroids
        self.centroid_intermediate_top_k = centroid_intermediate_top_k
        self.vocab_size_per_centroid = vocab_size // num_centroids
        self.num_selected = centroid_intermediate_top_k * self.vocab_size_per_centroid

        self.centroids = nn.Linear(hidden_size, num_centroids, bias=False)
        self.register_buffer(
            "token_ordering",
            torch.empty(vocab_size, dtype=torch.long),
        )

    def _select_and_score(
        self,
        hidden_states: torch.Tensor,
        lm_head_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Centroid selection + sparse dot product.

        Returns:
            logits: (num_tokens, num_selected) sparse logits.
            indices: (num_tokens, num_selected) corresponding vocab indices.

        """
        num_tokens = hidden_states.shape[0]
        _, top_k_indices = torch.topk(
            self.centroids(hidden_states),
            k=self.centroid_intermediate_top_k,
            dim=-1,
        )
        clusters = self.token_ordering.view(
            self.num_centroids,
            self.vocab_size_per_centroid,
        )
        selected = clusters[top_k_indices]
        embeddings = lm_head_weight[selected.reshape(-1)].view(
            num_tokens,
            self.num_selected,
            self.hidden_size,
        )
        logits = torch.einsum("td,tsd->ts", hidden_states, embeddings)
        return logits, selected.view(num_tokens, -1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_head_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Full-vocab logits with non-selected positions masked to -inf."""
        logits, indices = self._select_and_score(hidden_states, lm_head_weight)
        output = torch.full(
            (hidden_states.shape[0], self.vocab_size),
            fill_value=torch.finfo(hidden_states.dtype).min,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        return output.scatter_(-1, indices, logits)

    def get_top_tokens(
        self,
        hidden_states: torch.Tensor,
        lm_head_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Sparse argmax — returns vocab token IDs without full-vocab tensor."""
        logits, indices = self._select_and_score(hidden_states, lm_head_weight)
        return indices.gather(-1, logits.argmax(-1, keepdim=True)).squeeze(-1)


class Gemma4MTPAttention(nn.Module):
    """Q-only attention for Gemma4 MTP layers.

    K/V come from the target model's KV cache via
    ``kv_sharing_target_layer_name`` (set by the proposer after
    model construction).
    """

    def __init__(
        self,
        config,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        max_position_embeddings: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        attn_logits_soft_cap: float | None = None,
        prefix: str = "",
        is_kv_shared_layer: bool = True,
    ) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = hidden_size

        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = num_heads
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = head_dim
        self.q_size = self.num_heads * self.head_dim
        self.scaling = 1.0

        self.q_proj = ColumnParallelLinear(
            hidden_size,
            self.total_num_heads * self.head_dim,
            bias=config.attention_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.q_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=config.attention_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        layer_idx = extract_layer_index(prefix)
        layer_type = config.layer_types[layer_idx]
        self.is_sliding = layer_type == "sliding_attention"
        sliding_window = config.sliding_window if self.is_sliding else None

        if layer_type in config.rope_parameters:
            rope_parameters = dict(config.rope_parameters[layer_type])
        else:
            rope_parameters = dict(config.rope_parameters.copy())
            if self.is_sliding:
                rope_parameters["rope_theta"] = getattr(
                    config, "rope_local_base_freq", 10000.0
                )

        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=max_position_embeddings,
            rope_parameters=rope_parameters,
            is_neox_style=True,
        )

        # kv_sharing_target_layer_name is set after model construction
        # by Gemma4Speculator._setup_gemma4_kv_sharing().
        self.is_kv_shared_layer = is_kv_shared_layer
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            logits_soft_cap=attn_logits_soft_cap,
            per_layer_sliding_window=sliding_window,
            prefix=f"{prefix}.attn",
        )

        # The full-attention draft layer reads a target k_eq_v layer's K == V
        # single-store row: q goes in P_K order and the output comes back in
        # P_V order, which o_proj's input columns absorb at load.
        self.k_eq_v_single_store = False
        self._q_spans_k: tuple[tuple[int, int], ...] = ()
        if (
            envs.VLLM_GEMMA4_K_EQ_V_SINGLE_STORE
            and self.is_kv_shared_layer
            and not self.is_sliding
        ):
            strict = envs.is_set("VLLM_GEMMA4_K_EQ_V_SINGLE_STORE")
            self.k_eq_v_single_store = self._init_k_eq_v_single_store(
                prefix, strict=strict
            )

    def _init_k_eq_v_single_store(self, prefix: str, *, strict: bool = True) -> bool:
        vllm_config = get_current_vllm_config()
        static_ctx = getattr(
            getattr(vllm_config, "compilation_config", None),
            "static_forward_context",
            None,
        )
        if not strict and static_ctx:
            has_single_store_target = any(
                getattr(layer, "k_eq_v_row_bytes", None) is not None
                for layer in static_ctx.values()
                if layer is not self.attn
            )
            if not has_single_store_target:
                return False
        layout = _expected_k_eq_v_single_store_layout(
            vllm_config, self.attn.attn_backend
        )
        if layout != "BLHNC":
            if strict:
                raise ValueError(
                    "VLLM_GEMMA4_K_EQ_V_SINGLE_STORE=1 needs "
                    f"VLLM_KV_CACHE_LAYOUT=BLHNC, got {layout}."
                )
            return False
        rope_angles = getattr(self.rotary_emb, "rope_angles", self.head_dim // 2)
        missing = []
        if self.head_dim != K_EQ_V_SINGLE_STORE_HEAD_DIM:
            missing.append(f"head_dim {K_EQ_V_SINGLE_STORE_HEAD_DIM}")
        if rope_angles != K_EQ_V_SINGLE_STORE_ROPE_ANGLES:
            missing.append(f"{2 * K_EQ_V_SINGLE_STORE_ROPE_ANGLES} rotated dims")
        if self.attn.kv_cache_dtype not in ("fp8", "fp8_e4m3"):
            missing.append("an FP8 E4M3 KV cache")
        if self.attn.attn_backend.get_name() != "FLASHINFER":
            missing.append("the FlashInfer attention backend")
        if not getattr(self.attn.impl, "supports_quant_query_input", False):
            missing.append("FP8 query quantization with TRTLLM FlashInfer")
        if missing:
            if strict:
                raise ValueError(
                    f"VLLM_GEMMA4_K_EQ_V_SINGLE_STORE on {prefix} needs "
                    + ", ".join(missing)
                    + "."
                )
            return False
        if (err := _check_o_proj_permutable(self.o_proj, self.head_dim)) is not None:
            exc_type, msg = err
            if strict:
                raise exc_type(msg)
            return False
        self.attn.k_eq_v_row_bytes = self.head_dim + 2 * rope_angles
        _, self._q_spans_k = k_eq_v_single_store_spans(self.head_dim, rope_angles)
        permute_o_proj_inputs_on_load(self.o_proj, self.head_dim, rope_angles)
        return True

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        q, _ = self.q_proj(hidden_states)

        q = q.unflatten(-1, (self.num_heads, self.head_dim))
        q = self.q_norm(q)
        q = q.flatten(-2, -1)

        q, _ = self.rotary_emb(positions, q, None)
        if self.k_eq_v_single_store:
            q = permute_head_dims(q, self.head_dim, self._q_spans_k)

        # Attention reads K/V from the target's cache via KV sharing.
        attn_output = self.attn(q, None, None)
        output, _ = self.o_proj(attn_output)
        return output


class Gemma4MTPDecoderLayer(nn.Module):
    def __init__(
        self,
        config,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size

        layer_idx = extract_layer_index(prefix)
        layer_config = config.per_layer_config[layer_idx]
        head_dim = layer_config.head_dim
        num_kv_heads = layer_config.num_key_value_heads

        self.self_attn = Gemma4MTPAttention(
            config=config,
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            max_position_embeddings=config.max_position_embeddings,
            cache_config=cache_config,
            quant_config=quant_config,
            attn_logits_soft_cap=getattr(config, "attn_logit_softcapping", None),
            prefix=f"{prefix}.self_attn",
        )

        text_config = _get_text_config(config)
        self.mlp = Gemma4MLP(
            hidden_size=self.hidden_size,
            intermediate_size=text_config.intermediate_size,
            hidden_activation=text_config.hidden_activation,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )

        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_feedforward_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_feedforward_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        self.register_buffer("layer_scalar", torch.ones(1))
        self._fuse_post_attn_nvfp4 = is_gemma4_post_attn_pre_ff_nvfp4_available(
            self.hidden_size
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        residual = hidden_states
        hidden_states = self.input_layernorm(residual)

        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            **kwargs,
        )

        if self._fuse_post_attn_nvfp4:
            mlp_input, residual = maybe_gemma4_post_attn_pre_ff_nvfp4(
                hidden_states,
                residual,
                self.post_attention_layernorm,
                self.pre_feedforward_layernorm,
                self.mlp.gate_up_proj,
            )
            hidden_states = self.mlp(mlp_input)
        else:
            hidden_states = self.post_attention_layernorm(hidden_states)
            hidden_states, residual = self.pre_feedforward_layernorm(
                hidden_states, residual
            )
            hidden_states = self.mlp(hidden_states)

        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = hidden_states + residual

        hidden_states = hidden_states * self.layer_scalar
        return hidden_states, None


class Gemma4MultiTokenPredictor(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        config = speculative_config.draft_model_config.hf_config
        text_config = _get_text_config(config)
        quant_config = get_draft_quant_config(vllm_config)
        self.config = text_config
        self.quant_config = quant_config

        self.hidden_size = text_config.hidden_size
        self.backbone_hidden_size = getattr(
            config, "backbone_hidden_size", self.hidden_size
        )
        self.vocab_size = text_config.vocab_size
        self.num_mtp_layers = text_config.num_hidden_layers

        self.embed_tokens = VocabParallelEmbedding(
            self.vocab_size,
            self.hidden_size,
            quant_config=quant_config,
            prefix=f"{prefix}.embed_tokens",
        )

        self.pre_projection = ColumnParallelLinear(
            2 * self.backbone_hidden_size,
            self.hidden_size,
            bias=False,
            gather_output=True,
            quant_config=quant_config,
            prefix=f"{prefix}.pre_projection",
        )

        self.post_projection = RowParallelLinear(
            self.hidden_size,
            self.backbone_hidden_size,
            bias=False,
            input_is_parallel=False,
            quant_config=quant_config,
            prefix=f"{prefix}.post_projection",
        )

        self.layers = nn.ModuleList(
            Gemma4MTPDecoderLayer(
                text_config,
                cache_config=vllm_config.cache_config,
                quant_config=quant_config,
                prefix=f"{prefix}.layers.{idx}",
            )
            for idx in range(self.num_mtp_layers)
        )

        self.norm = RMSNorm(self.hidden_size, eps=text_config.rms_norm_eps)

        # After embedding sharing, embed_tokens is replaced with the
        # target model's backbone-dim embedding.  Scale by
        # sqrt(backbone_hidden_size) to match the target's convention.
        self.register_buffer(
            "normalizer",
            torch.tensor(self.backbone_hidden_size**0.5),
            persistent=False,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids) * self.normalizer

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        """Returns the draft-dim hidden states that compute_logits reads.

        project_to_backbone maps them to the backbone-dim hidden states that
        the next draft step takes as input.
        """
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)

        combined = torch.cat([inputs_embeds, hidden_states], dim=-1)
        hidden_states, _ = self.pre_projection(combined)

        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
            )

        return self.norm(hidden_states)

    def project_to_backbone(self, draft_hidden_states: torch.Tensor) -> torch.Tensor:
        backbone_hidden_states, _ = self.post_projection(draft_hidden_states)
        return backbone_hidden_states


@support_torch_compile
class Gemma4MTP(nn.Module):
    """Gemma4 Multi-Token Prediction model for speculative decoding.

    forward() returns the draft-dim hidden states, which compute_logits reads
    through the draft-dim lm_head. project_to_backbone() maps them to the
    backbone-dim hidden states fed back to the next draft step. It runs
    outside the compiled forward, so the speculator skips it on the final
    draft step, whose feedback nothing reads.
    """

    # The speculator this is a draft model of (see SpeculativeDraftModel).
    speculator_config_class = Gemma4MTPSpeculatorConfig

    has_own_lm_head = True

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "pre_projection.": "model.pre_projection.",
            "post_projection.": "model.post_projection.",
        },
        orig_to_new_stacked={
            ".gate_proj": (".gate_up_proj", 0),
            ".up_proj": (".gate_up_proj", 1),
        },
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        config = speculative_config.draft_model_config.hf_config
        text_config = _get_text_config(config)
        self.quant_config = get_draft_quant_config(vllm_config)
        self.config = config
        self._stable_full_lm_head_weight: torch.Tensor | None = None

        self.model = Gemma4MultiTokenPredictor(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "draft_model"),
        )

        # lm_head operates in draft-dim.  Tied to embed_tokens at init
        # so load_weights populates both from a single checkpoint entry.
        # After embedding sharing, lm_head.weight still references the
        # original draft-dim tensor.
        self.lm_head = ParallelLMHead(
            text_config.vocab_size,
            text_config.hidden_size,
            quant_config=self.quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if getattr(config, "tie_word_embeddings", True):
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)

        self.logits_processor = LogitsProcessor(
            text_config.vocab_size,
            soft_cap=getattr(text_config, "final_logit_softcapping", None),
        )

        self.masked_embedding: Gemma4MTPMaskedEmbedder | None
        if getattr(config, "use_ordered_embeddings", False):
            num_centroids = getattr(config, "num_centroids", 2048)
            top_k = getattr(config, "centroid_intermediate_top_k", 32)
            self.masked_embedding = Gemma4MTPMaskedEmbedder(
                hidden_size=text_config.hidden_size,
                vocab_size=text_config.vocab_size,
                num_centroids=num_centroids,
                centroid_intermediate_top_k=top_k,
            )
            logger.info(
                "Gemma4 MTP: centroids masking enabled "
                "(num_centroids=%d, top_k=%d, active_tokens=%d/%d).",
                num_centroids,
                top_k,
                top_k * (text_config.vocab_size // num_centroids),
                text_config.vocab_size,
            )
        else:
            self.masked_embedding = None

        draft_cfg = speculative_config.draft_model_config
        gen_cfg = draft_cfg.try_get_generation_config()
        self._suppress_token_ids = gen_cfg.get("suppress_tokens") if gen_cfg else None
        # Materialized on-device after loading: compute_logits runs under CUDA
        # graph capture in the V2 speculator, where indexing with a Python list
        # would issue an unpinned H2D copy (illegal during capture).
        self._suppress_idx: torch.Tensor | None = None

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
        **kwargs: object,
    ) -> torch.Tensor:
        return self.model(
            input_ids,
            positions,
            hidden_states,
            intermediate_tensors,
            inputs_embeds,
            spec_step_idx,
        )

    def project_to_backbone(self, draft_hidden_states: torch.Tensor) -> torch.Tensor:
        return self.model.project_to_backbone(draft_hidden_states)

    def body_linears(self) -> dict[str, LinearBase]:
        """The linear layers of the projections and decoder layers, by name."""
        return {
            name: module
            for name, module in self.model.named_modules()
            if isinstance(module, LinearBase)
        }

    def quantize_body(self, quantization: Literal["nvfp4"]) -> None:
        """Quantize `body_linears` in place after loading.

        "nvfp4" is W4A4 on the platform's NVFP4 kernel, under a unit
        activation global scale: each 16-value block's E4M3 scale alone holds
        input magnitudes up to `NVFP4_UNIT_SCALE_AMAX`.
        """
        if quantization != "nvfp4":
            raise ValueError(f"Unknown draft body quantization {quantization!r}.")
        if not (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(100)
        ):
            raise ValueError("draft_body_quantization='nvfp4' needs an SM100 GPU.")
        linears = self.body_linears()
        for linear in linears.values():
            quantize_loaded_linear_nvfp4(linear, NVFP4_UNIT_SCALE_AMAX)
        logger.info(
            "Quantized the Gemma 4 MTP body to NVFP4 W4A4 (%d linear layers).",
            len(linears),
        )

    def drop_final_logit_softcap(self) -> None:
        """Compute draft logits without the final tanh softcap.

        Softcapping is monotonic, so it never moves a greedy argmax except
        where its rounding ties two distinct logits. Only valid when draft
        tokens are argmax picks and nothing reads the draft probabilities.
        """
        self.logits_processor.soft_cap = None

    def _get_full_lm_head_weight(self) -> torch.Tensor:
        if self._stable_full_lm_head_weight is not None:
            return self._stable_full_lm_head_weight
        return self._gather_full_lm_head_weight()

    def _gather_full_lm_head_weight(self) -> torch.Tensor:
        assert self.masked_embedding is not None
        lm_head_weight = self.lm_head.weight
        tp_size = get_tensor_model_parallel_world_size()
        if tp_size > 1:
            lm_head_weight = tensor_model_parallel_all_gather(
                lm_head_weight,
                dim=0,
            )
        lm_head_weight = lm_head_weight[: self.masked_embedding.vocab_size]
        if tp_size > 1:
            lm_head_weight = lm_head_weight.contiguous()
        return lm_head_weight

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | None:
        if self.masked_embedding is not None:
            logits = self.masked_embedding(
                hidden_states,
                self._get_full_lm_head_weight(),
            )
        else:
            logits = self.logits_processor(self.lm_head, hidden_states)
        if logits is not None and self._suppress_idx is not None:
            logits.index_fill_(1, self._suppress_idx, -float("inf"))
        return logits

    def get_top_tokens(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Sparse argmax via centroids masking. Returns token IDs directly."""
        assert self.masked_embedding is not None
        return self.masked_embedding.get_top_tokens(
            hidden_states,
            self._get_full_lm_head_weight(),
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    def process_weights_after_loading(self) -> None:
        # Built here, outside inference mode, and refilled in place on reload.
        if (
            self.masked_embedding is not None
            and get_tensor_model_parallel_world_size() > 1
        ):
            refill_derived(
                self,
                "_stable_full_lm_head_weight",
                self._gather_full_lm_head_weight(),
            )
        if self._suppress_token_ids and self._suppress_idx is None:
            self._suppress_idx = torch.tensor(
                self._suppress_token_ids,
                dtype=torch.long,
                device=next(self.parameters()).device,
            )
