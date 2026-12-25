# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ling V3 BF16 MLA DSpark draft with head-wise attention gating."""

from collections.abc import Iterable
from dataclasses import dataclass, fields, replace
from typing import Self

import torch
from torch import nn

import vllm._custom_ops as ops
from vllm.config import VllmConfig
from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.models.qwen3_dspark import (
    DSparkConfidenceHead,
    DSparkMarkovHead,
)
from vllm.model_executor.models.utils import (
    WeightsMapper,
    get_draft_quant_config,
    maybe_prefix,
)
from vllm.model_executor.utils import refill_derived
from vllm.v1.kv_cache_interface import (
    KVCacheLayerConfig,
    KVCacheSpec,
    MLAAttentionSpec,
    is_quantized_kv_cache,
)
from vllm.v1.worker.gpu.spec_decode.dspark.ling_config import LingDSparkSpeculatorConfig
from vllm.v1.worker.workspace import current_workspace_manager

from .attention import BailingMoeV3MLAAttention
from .model import BailingMoeV3MoE
from .weights import load_bailing_param, make_expert_mapping

_GROUPED_KV_CACHE_DTYPES = frozenset(
    {"auto", "bfloat16", "fp8", "fp8_e4m3", "fp8_e5m2"}
)

_DRAFT_TOP_LEVEL_KEYS = frozenset(
    {
        "context_proj",
        "context_norm",
        "context_kv_proj",
        "final_layernorm",
        "final_norm",
        "markov_head",
        "confidence_head",
        "target_proj",
        "target_norm",
        "embed_tokens",
        "lm_head",
    }
)


def _iter_draft_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    start_layer_id: int,
    num_layers: int,
    has_confidence_head: bool,
    ctx_param_names: set[str],
) -> Iterable[tuple[str, torch.Tensor, str]]:
    """Normalize draft checkpoint names and duplicate the context KV projections.

    Draft checkpoints use layer indices local to the draft, matching the
    runtime `nn.ModuleList` indices. Absolute indices offset by
    `start_layer_id` are also accepted for compatibility.
    """
    for key, weight in weights:
        if (
            "rotary_emb.inv_freq" in key
            or key in ("t2d", "d2t")
            or key.startswith(("t2d.", "d2t.", "dspark.t2d", "dspark.d2t"))
            or "embed_tokens" in key
            or "lm_head" in key
            or (not has_confidence_head and "confidence_head" in key)
        ):
            continue

        if key.startswith("dspark."):
            name = "model." + key.removeprefix("dspark.")
        elif key.startswith("model."):
            name = key
        elif (
            key.startswith("layers.") or key.partition(".")[0] in _DRAFT_TOP_LEVEL_KEYS
        ):
            name = "model." + key
        else:
            raise ValueError(f"Unexpected draft tensor {key}")

        local_layer_idx = -1
        if name.startswith("model.layers."):
            idx_str, sep, tail = name.removeprefix("model.layers.").partition(".")
            if not (sep and idx_str.isdecimal()):
                raise ValueError(f"Unexpected draft layer tensor {key}")
            idx = int(idx_str)
            if 0 <= idx < num_layers:
                local_layer_idx = idx
            elif start_layer_id <= idx < start_layer_id + num_layers:
                local_layer_idx = idx - start_layer_id
            else:
                raise ValueError(
                    f"Draft layer index {idx} out of range for "
                    f"start_layer_id={start_layer_id} and "
                    f"num_hidden_layers={num_layers}: {key}"
                )
            name = f"model.layers.{local_layer_idx}.{tail}"

        yield name, weight, key

        attn_name = name.replace(".attention.", ".self_attn.")
        if ".self_attn.kv_a_proj_with_mqa." in attn_name:
            if local_layer_idx < 0:
                raise ValueError(f"Unmapped draft KV tensor {key}")
            _, _, suffix = attn_name.partition(".self_attn.kv_a_proj_with_mqa.")
            ctx_name = f"model.context_kv_proj.{suffix}"
            if ctx_name in ctx_param_names:
                ctx_weight = weight.detach()
                ctx_weight.shard_id = local_layer_idx
                yield ctx_name, ctx_weight, key


@dataclass(frozen=True, kw_only=True)
class SelfAddressedMLASpec(MLAAttentionSpec):
    """An MLA cache written at slots that already address its kernel blocks."""

    @property
    def uses_slot_mapping(self) -> bool:
        return False

    @classmethod
    def from_spec(cls, spec: KVCacheSpec) -> Self:
        return cls(
            **{
                field.name: getattr(spec, field.name)
                for field in fields(spec)
                if field.init
            }
        )


class LingDraftMLAAttention(MLAAttention):
    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        # DSpark derives the slots of every draft KV write from the block table.
        layer_config = super().get_kv_cache_config(vllm_config)
        return replace(
            layer_config,
            spec=SelfAddressedMLASpec.from_spec(layer_config.spec),
        )


class LingDraftAttention(BailingMoeV3MLAAttention):
    mla_attention_cls = LingDraftMLAAttention

    def __init__(self, config, cache_config, prefix):
        super().__init__(
            config=config,
            quant_config=None,
            prefix=prefix,
            cache_config=cache_config,
            is_dspark_draft=True,
        )

        from vllm.v1.attention.backends.mla.triton_mla import TritonMLAImpl

        inner = self.mla_attn.mla_attn
        if not isinstance(inner.impl, TritonMLAImpl):
            raise ValueError("Ling MLA DSpark requires attention_backend=TRITON_MLA")
        assert isinstance(inner, LingDraftMLAAttention)
        # The anchor sees W history tokens and the entire non-causal query block.
        inner.impl.decode_sliding_window = config.swa_window_size + config.block_size


class LingDraftLayer(nn.Module):
    def __init__(self, *, vllm_config, config, layer_idx, start_layer_id, prefix):
        super().__init__()
        name = f"{prefix}.layers.{start_layer_id + layer_idx}"
        self.self_attn = LingDraftAttention(
            config, vllm_config.cache_config, name + ".self_attn"
        )
        self.mlp = BailingMoeV3MoE(config, layer_id=layer_idx, prefix=name + ".mlp")
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(self, positions, hidden_states):
        h = (
            self.self_attn(self.input_layernorm(hidden_states), positions)
            + hidden_states
        )
        return h + self.mlp(self.post_attention_layernorm(h))


class LingDraftModel(nn.Module):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int,
        prefix: str,
    ) -> None:
        super().__init__()
        assert vllm_config.speculative_config is not None
        self.config = vllm_config.speculative_config.draft_model_config.hf_config
        self.quant_config = get_draft_quant_config(vllm_config)
        self.start_layer_id = start_layer_id

        # The frozen target embedding is aliased after the draft checkpoint loads.
        self.embed_tokens: nn.Module | None = None

        self.context_proj = ReplicatedLinear(
            self.config.target_hidden_size * self.config.num_target_layers,
            self.config.hidden_size,
            bias=False,
            return_bias=False,
            quant_config=self.quant_config,
            prefix=maybe_prefix(prefix, "context_proj"),
        )
        self.context_norm = RMSNorm(
            self.config.hidden_size, eps=self.config.rms_norm_eps
        )
        self.layers = nn.ModuleList(
            [
                LingDraftLayer(
                    vllm_config=vllm_config,
                    config=self.config,
                    layer_idx=layer_idx,
                    start_layer_id=start_layer_id,
                    prefix=prefix,
                )
                for layer_idx in range(self.config.num_hidden_layers)
            ]
        )
        kv_width = self.config.kv_lora_rank + self.config.qk_rope_head_dim
        self.context_kv_proj = MergedColumnParallelLinear(
            self.config.hidden_size,
            [kv_width] * self.config.num_hidden_layers,
            bias=False,
            return_bias=False,
            quant_config=self.quant_config,
            prefix=maybe_prefix(
                prefix,
                f"layers.{start_layer_id}.self_attn.fused_qkv_a_proj",
            ),
            disable_tp=True,
        )
        self.final_norm = RMSNorm(self.config.hidden_size, eps=self.config.rms_norm_eps)
        self.markov_head = DSparkMarkovHead(
            self.config.vocab_size,
            self.config.draft_vocab_size,
            self.config.markov_rank,
            prefix=maybe_prefix(prefix, "markov_head"),
        )
        self.confidence_head: DSparkConfidenceHead | None = None
        if getattr(self.config, "enable_confidence_head", False):
            with_markov = getattr(self.config, "confidence_head_with_markov", False)
            input_dim = self.config.hidden_size + (
                self.config.markov_rank if with_markov else 0
            )
            self.confidence_head = DSparkConfidenceHead(
                input_dim,
                prefix=maybe_prefix(prefix, "confidence_head"),
                bias=True,
                with_markov=with_markov,
            )
        self._max_num_context_tokens = (
            vllm_config.scheduler_config.max_num_batched_tokens
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        assert self.embed_tokens is not None
        return self.embed_tokens(input_ids)

    def combine_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.context_norm(self.context_proj(hidden_states))

    @torch.inference_mode()
    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: torch.Tensor | list[torch.Tensor | None] | None = None,
    ) -> None:
        """Project target-derived context into each draft layer's latent cache."""
        self._precompute_fused_context_kv(
            context_states, context_positions, context_slot_mapping
        )

    def _build_fused_context_kv_metadata(self) -> None:
        """Build cross-layer metadata after checkpoint loading."""
        attentions = [layer.self_attn for layer in self.layers]
        inner_attentions = [attn.mla_attn.mla_attn for attn in attentions]
        assert attentions
        attn0 = attentions[0]
        inner0 = inner_attentions[0]
        assert attn0.q_lora_rank is not None
        kv_width = attn0.kv_lora_rank + attn0.qk_rope_head_dim
        for attn in attentions:
            assert attn.q_lora_rank is not None
            assert (
                attn.q_lora_rank == attn0.q_lora_rank
                and attn.kv_lora_rank == attn0.kv_lora_rank
                and attn.qk_rope_head_dim == attn0.qk_rope_head_dim
                and attn.kv_a_layernorm.variance_epsilon
                == attn0.kv_a_layernorm.variance_epsilon
            ), "All MLA DSpark layers must share their latent KV geometry."
        norms = [attn.kv_a_layernorm.weight.detach() for attn in attentions]
        refill_derived(
            self, "_context_kv_norm_weights", torch.stack(norms, dim=0).contiguous()
        )
        self._num_context_layers = len(attentions)
        self._context_kv_width = kv_width
        self._context_kv_lora_rank = attn0.kv_lora_rank
        self._context_rope_dim = attn0.qk_rope_head_dim
        self._context_rms_norm_eps = attn0.kv_a_layernorm.variance_epsilon
        kv_scales = None
        if inner0.kv_cache_dtype in _GROUPED_KV_CACHE_DTYPES and is_quantized_kv_cache(
            inner0.kv_cache_dtype
        ):
            kv_scales = torch.stack(
                [attn._k_scale.reshape(()) for attn in inner_attentions]
            )
        refill_derived(self, "_context_kv_scales", kv_scales)

    def _precompute_fused_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: torch.Tensor | list[torch.Tensor | None] | None,
    ) -> None:
        num_ctx = context_states.shape[0]
        num_layers = self._num_context_layers

        all_kv = self.context_kv_proj(context_states)
        all_kv = all_kv.view(num_ctx, num_layers, self._context_kv_width)
        all_kv_c = all_kv[..., : self._context_kv_lora_rank]
        all_k_pe = all_kv[..., self._context_kv_lora_rank :]

        # Layer-major layout lets the 2-D RMSNorm weights select a distinct row
        # for each draft layer in one grouped kernel.
        all_kv_c = all_kv_c.permute(1, 0, 2).contiguous()
        all_kv_c_normed = torch.empty_like(all_kv_c)
        ops.rms_norm(
            all_kv_c_normed,
            all_kv_c,
            self._context_kv_norm_weights,
            self._context_rms_norm_eps,
        )

        all_k_pe = all_k_pe.permute(1, 0, 2).contiguous()
        all_k_pe_flat = all_k_pe.view(num_layers * num_ctx, 1, self._context_rope_dim)
        (repeated_positions,) = current_workspace_manager().get_simultaneous(
            ((num_layers * self._max_num_context_tokens,), torch.int64),
        )
        repeated_positions = repeated_positions[: num_layers * num_ctx]
        repeated_positions.view(num_layers, num_ctx).copy_(context_positions)
        rotary_emb = self.layers[0].self_attn.rotary_emb
        assert rotary_emb is not None
        ops.rotary_embedding(
            repeated_positions,
            all_k_pe_flat,
            None,
            rotary_emb.head_size,
            rotary_emb.cos_sin_cache,
            rotary_emb.is_neox_style,
        )
        all_k_pe = all_k_pe_flat.view(num_layers, num_ctx, 1, self._context_rope_dim)

        if context_slot_mapping is None:
            return

        cache_layers = [layer.self_attn.mla_attn.mla_attn for layer in self.layers]
        cache_dtype = cache_layers[0].kv_cache_dtype
        if (
            cache_dtype in _GROUPED_KV_CACHE_DTYPES
            and all(cl.kv_cache_dtype == cache_dtype for cl in cache_layers)
            and self._has_uniform_block_layout(cache_layers)
            and (
                isinstance(context_slot_mapping, torch.Tensor)
                or all(s is not None for s in context_slot_mapping)
            )
        ):
            # Grouped context KV insert assumes that all layers share the same
            # cache dtype and block layout.

            if isinstance(context_slot_mapping, (list, tuple)):
                per_layer_slot_mappings = [
                    s for s in context_slot_mapping if s is not None
                ]
                if len({s.data_ptr() for s in per_layer_slot_mappings}) == 1:
                    # All rows alias to the same slot mapping.
                    slot_mapping = (
                        per_layer_slot_mappings[0].unsqueeze(0).expand(num_layers, -1)
                    )
                else:
                    slot_mapping = torch.stack(per_layer_slot_mappings, dim=0)
            else:
                # Broadcast the single shared context_slot_mapping tensor.
                slot_mapping = context_slot_mapping.unsqueeze(0).expand(num_layers, -1)

            ref_cache = cache_layers[0].kv_cache
            ops.concat_and_cache_mla_grouped(
                all_kv_c_normed,
                all_k_pe.squeeze(2),
                self._get_context_kv_cache_ptrs(cache_layers),
                slot_mapping,
                ref_cache.size(1),
                ref_cache.stride(0),
                ref_cache.stride(1),
                self._context_kv_scales,
                cache_dtype,
            )
            return

        for layer_idx, _layer in enumerate(self.layers):
            slot_mapping = (
                context_slot_mapping[layer_idx]
                if isinstance(context_slot_mapping, (list, tuple))
                else context_slot_mapping
            )
            if slot_mapping is None:
                continue
            attn = cache_layers[layer_idx]
            attn.impl.do_kv_cache_update(
                all_kv_c_normed[layer_idx],
                all_k_pe[layer_idx],
                attn.kv_cache,
                slot_mapping,
                attn.kv_cache_dtype,
                attn._k_scale,
            )

    def _has_uniform_block_layout(
        self,
        cache_layers: list[MLAAttention],
    ) -> bool:
        key = tuple(cl.kv_cache.data_ptr() for cl in cache_layers)
        if getattr(self, "_kv_cache_ptrs_key", None) != key:
            assert not torch.cuda.is_current_stream_capturing()
            self._kv_cache_ptrs_key = key
            if hasattr(self, "_context_cache_ptrs"):
                del self._context_cache_ptrs
            ref_cache = cache_layers[0].kv_cache
            self._layers_share_kv_block_layout = all(
                cl.kv_cache.size(1) == ref_cache.size(1)
                and cl.kv_cache.stride(0) == ref_cache.stride(0)
                and cl.kv_cache.stride(1) == ref_cache.stride(1)
                for cl in cache_layers
            )
        return self._layers_share_kv_block_layout

    def _get_context_kv_cache_ptrs(
        self,
        cache_layers: list[MLAAttention],
    ) -> torch.Tensor:
        # The per-layer KV cache base pointers are stable after allocation, so
        # build the pointer array once and return it on every call.
        if not hasattr(self, "_context_cache_ptrs"):
            ref_cache = cache_layers[0].kv_cache
            cache_ptrs = torch.tensor(
                [cl.kv_cache.data_ptr() for cl in cache_layers],
                dtype=torch.int64,
                device=ref_cache.device,
            )
            self._context_cache_ptrs = cache_ptrs
        return self._context_cache_ptrs

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = (
            self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        )
        for layer in self.layers:
            hidden_states = layer(positions, hidden_states)
        return self.final_norm(hidden_states)


class LingV3ForCausalLMDSparkMLA(nn.Module):
    # The speculator this is a draft model of (see SpeculativeDraftModel).
    speculator_config_class = LingDSparkSpeculatorConfig

    has_own_embed_tokens = False
    has_own_lm_head = False
    draft_id_to_target_id = None
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_substr={
            ".attention.": ".self_attn.",
            ".o_proj.": ".dense.",
            ".target_proj.": ".context_proj.",
            ".target_norm.": ".context_norm.",
            ".final_layernorm.": ".final_norm.",
            ".mlp.gate.e_score_correction_bias": ".mlp.gate.expert_bias",
        },
        orig_to_new_stacked={
            ".q_a_proj.": (".fused_qkv_a_proj.", 0),
            ".kv_a_proj_with_mqa.": (".fused_qkv_a_proj.", 1),
            ".gate_proj.": (".gate_up_proj.", 0),
            ".up_proj.": (".gate_up_proj.", 1),
        },
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        spec = vllm_config.speculative_config
        assert spec is not None
        self.draft_model_config = spec.draft_model_config
        self.config = self.draft_model_config.hf_config
        target_layer_num = vllm_config.model_config.get_total_num_hidden_layers()
        self.model = LingDraftModel(
            vllm_config=vllm_config,
            start_layer_id=target_layer_num,
            prefix=maybe_prefix(prefix, "model"),
        )

        # Assigned by load_dspark_model from the target. Keeping no placeholder
        # avoids a transient full-vocabulary allocation for this 163k-vocab model.
        self.lm_head: nn.Module | None = None
        self.logits_processor = LogitsProcessor(
            self.config.draft_vocab_size,
            scale=getattr(self.config, "logit_scale", 1.0),
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def combine_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.model.combine_hidden_states(hidden_states)

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        return [layer.self_attn.layer_name for layer in self.model.layers]

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: torch.Tensor | list[torch.Tensor | None] | None = None,
    ) -> None:
        self.model.precompute_and_store_context_kv(
            context_states, context_positions, context_slot_mapping
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        assert self.lm_head is not None
        return self.logits_processor(self.lm_head, hidden_states)

    def compute_draft_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.compute_logits(hidden_states)

    def map_draft_to_target(self, draft_ids: torch.Tensor) -> torch.Tensor:
        return draft_ids

    def markov_embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.model.markov_head.embed(token_ids)

    def markov_bias(self, markov_embed: torch.Tensor) -> torch.Tensor:
        return self.model.markov_head.bias(markov_embed, self.logits_processor)

    def compute_confidence(
        self, head_hidden: torch.Tensor, markov_embed: torch.Tensor
    ) -> torch.Tensor:
        """Per-position acceptance probability for each drafted token."""
        assert self.model.confidence_head is not None
        return torch.sigmoid(self.model.confidence_head(head_hidden, markov_embed))

    @classmethod
    def _map_draft_weights(
        cls,
        weights: Iterable[tuple[str, torch.Tensor, str]],
        experts: list[tuple[str, str, int, str]],
    ) -> Iterable[tuple[str, torch.Tensor, int | tuple[int, str] | None]]:
        rename_mapper = cls.hf_to_vllm_mapper.get_rename_mapper()
        seen: dict[str, set[int | tuple[int, str] | None]] = {}
        for name, weight, key in weights:
            if ".mlp.experts." in name:
                name = rename_mapper.map_name(name)
                assert name is not None
                for dest, src, expert_id, shard_id in experts:
                    if src in name:
                        name = name.replace(src, dest)
                        shard = (expert_id, shard_id)
                        break
                else:
                    raise ValueError(f"Unmapped draft expert {key}")
            else:
                ((name, weight),) = cls.hf_to_vllm_mapper.apply([(name, weight)])
                shard = getattr(weight, "shard_id", None)

            # A full parameter (None) overlaps every shard of that parameter.
            shards = seen.setdefault(name, set())
            if shards and (shard is None or None in shards or shard in shards):
                raise ValueError(
                    f"Duplicate Ling draft weight {key} -> {name} (shard={shard})"
                )
            shards.add(shard)
            yield name, weight, shard

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        experts = make_expert_mapping(self, self.config.num_experts)
        normalized = _iter_draft_weights(
            weights,
            start_layer_id=self.model.start_layer_id,
            num_layers=self.config.num_hidden_layers,
            has_confidence_head=self.model.confidence_head is not None,
            ctx_param_names={
                name for name in params if name.startswith("model.context_kv_proj.")
            },
        )
        for name, weight, shard in self._map_draft_weights(normalized, experts):
            load_bailing_param(params[name], name, weight, shard)
            loaded.add(name)
        return loaded

    def process_weights_after_loading(self) -> None:
        self.model._build_fused_context_kv_metadata()
