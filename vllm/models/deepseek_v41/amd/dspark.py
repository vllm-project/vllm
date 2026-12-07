# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark draft model for DeepSeek-V4.1 (semi-autoregressive speculative decoding).

See: qwen3_dspark.py for base architecture. This one is specialized to the
DSV4.1 DSpark, which reuses the target model's architecture similarly to MTP.
Its weights ship in the target checkpoint under the `mtp.{0,1,2}.*` prefix.

To implement non-causal attention, we leverage the sparse attention implementation to
include the future query tokens in the top-k indices for each query token.
"""

import functools
from collections.abc import Iterable
from typing import TYPE_CHECKING

import regex as re
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.qwen3_dspark import (
    DSparkConfidenceHead,
    DSparkMarkovHead,
)
from vllm.model_executor.models.utils import maybe_prefix
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_shard,
)
from vllm.models.deepseek_v4.amd.mega_moe import finalize_mega_moe_weights
from vllm.models.deepseek_v4.common.spec_decode import (
    context_wkv_quant_config,
    duplicate_context_wkv_weights,
)
from vllm.models.deepseek_v41.amd import akr_draft, akr_hooks, akr_sample

from .model import (
    DeepseekV4DecoderLayer,
    DeepseekV4Model,
    DeepseekV41LLMForCausalLM,
    _linear_scale_param_name,
    _use_sequence_parallel,
)
from .mono import draft_ctx, draft_embed, glue
from .mono.draft_ctx import shared_mxfp8_input
from .mono_decode import flush as mono_flush
from .mono_decode import link_layers
from .ops import draft_lm_head

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

logger = init_logger(__name__)

# MoE expert scale suffix differs by expert dtype (mirrors deepseek_v4 loaders):
# fp4 experts register ``.weight_scale``; block-fp8 experts ``.weight_scale_inv``.
_EXPERT_SCALE_RE = re.compile(r"\.experts\.\d+\.w[123]\.scale$")


class DSparkDeepseekV4Model(nn.Module):
    _mono_linked = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        assert vllm_config.speculative_config is not None
        config = vllm_config.speculative_config.draft_model_config.hf_config
        self.config = config
        self.hidden_size = config.hidden_size
        self.hc_mult = config.hc_mult
        self.hc_eps = config.hc_eps
        self.rms_norm_eps = config.rms_norm_eps
        self.num_hidden_layers = config.num_hidden_layers
        self.target_layer_ids = tuple(config.dspark_target_layer_ids)
        self.use_sequence_parallel = _use_sequence_parallel(vllm_config)
        self.adaptive_verification = bool(
            vllm_config.speculative_config.enable_adaptive_verification
        )
        # Whether forward() returned the head hidden already normed (`tail`).
        self.tail_normed = False
        # main_x's MXFP8 quantization from `combine_hidden_states` (the FULL
        # graph's context step), for the next `precompute_and_store_context_kv`
        self._main_x_q: QuantizedActivation | None = None

        self.num_dspark_layers = (
            getattr(config, "n_mtp_layers", None)
            or getattr(config, "num_nextn_predict_layers", None)
            or 3
        )

        # Shared with the target (aliased by the speculator's loading utility).
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )

        self.main_proj = ReplicatedLinear(
            config.hidden_size * len(self.target_layer_ids),
            config.hidden_size,
            bias=False,
            return_bias=False,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "main_proj"),
        )
        self.main_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
        )

        current_vllm_config = get_current_vllm_config()
        self.layers = nn.ModuleList(
            [
                DeepseekV4DecoderLayer(
                    current_vllm_config,
                    prefix=maybe_prefix(prefix, f"layers.{self.num_hidden_layers + i}"),
                    topk_indices_buffer=self.topk_indices_buffer,
                )
                for i in range(self.num_dspark_layers)
            ]
        )
        self.context_wkv_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [config.head_dim] * self.num_dspark_layers,
            bias=False,
            return_bias=False,
            quant_config=context_wkv_quant_config(
                vllm_config.quant_config,
                maybe_prefix(prefix, f"layers.{self.num_hidden_layers}.attn.wkv"),
            ),
            prefix=maybe_prefix(prefix, "context_wkv_proj"),
            disable_tp=True,
        )

        # Heads: final norm, and the Markov + confidence heads.
        # Loaded from the "final" MTP layer weights (mtp.*) in the target
        # checkpoint. v4.1 has no learned hc_head: the hc copies are
        # collapsed with a pre-mix derived from the last layer's hc_ffn
        # projection at the end of forward().
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        draft_vocab_size = (
            getattr(config, "draft_vocab_size", None) or config.vocab_size
        )
        self.markov_head = DSparkMarkovHead(
            config.vocab_size,
            draft_vocab_size,
            config.dspark_markov_rank,
            prefix=maybe_prefix(prefix, "markov_head"),
        )
        self.confidence_head: DSparkConfidenceHead | None = None
        if getattr(config, "enable_confidence_head", True):
            self.confidence_head = DSparkConfidenceHead(
                config.hidden_size + config.dspark_markov_rank,
                prefix=maybe_prefix(prefix, "confidence_head"),
            )

    @functools.cached_property
    def fused_glue(self) -> bool:
        """--monokernel on gfx950: the embedding, the context step and the head
        tail run as fewer launches (mono/draft_embed.py, mono/draft_ctx.py).
        The tail returns the normed head hidden, which the confidence head
        (adaptive verification) cannot take."""
        from vllm.platforms.rocm import get_cdna_version

        from .ops import monokernel_cdna3_or_4

        fused = (
            draft_ctx.ENABLED
            and monokernel_cdna3_or_4()
            and get_cdna_version() == 4
            and not self.use_sequence_parallel
            and not self.adaptive_verification
        )
        if fused:
            logger.info_once("DSpark draft glue (mono/draft_ctx.py): on")
        return fused

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        embeds = (
            glue.fused_embedding(self.embed_tokens, input_ids)
            if self.fused_glue
            else None
        )
        return self.embed_tokens(input_ids) if embeds is None else embeds

    def head_norm(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The final norm of the head hidden `forward` returned."""
        return hidden_states if self.tail_normed else self.norm(hidden_states)

    def combine_hidden_states(self, aux_hidden_states: torch.Tensor) -> torch.Tensor:
        """main_x = main_norm(main_proj(concat of target aux hidden states)).

        `aux_hidden_states` is [T, hidden_size * len(target_layer_ids)].

        With the draft glue, in the FULL graph's context step (the speculator
        then stores the same rows' context KV), main_norm and the MXFP8
        quantization of main_x are one kernel, and the quantization is kept for
        `precompute_and_store_context_kv`.
        """
        # amd_kernels route `main_proj` (gemm.mxfp8_linear)
        projected = akr_draft.main_proj(self, aux_hidden_states)
        if projected is None:
            projected = self.main_proj(aux_hidden_states)
        if self.fused_glue and torch.cuda.is_current_stream_capturing():
            out = torch.empty_like(projected)
            main_x_q = draft_ctx.norm_quant(self.main_norm, projected, out)
            if main_x_q is not None:
                self._main_x_q = main_x_q
                return out
        return self.main_norm(projected)

    @torch.inference_mode()
    def precompute_and_store_context_kv(
        self,
        main_x: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mappings: list[torch.Tensor | None] | None = None,
    ) -> None:
        """Insert the sliding-window context KV for every draft layer.

        Mirrors the reference DSparkAttention: each layer derives its context KV
        from the SAME projected target hidden `main_x`, via that layer's own
        `wkv` + `kv_norm` + RoPE + quant, then writes it at the
        layer's context slots.

        `context_slot_mappings` is a per-layer list (each entry is the context
        slot mapping for that layer's kv-cache group, since the hybrid manager may
        place draft layers in different groups). `None` (or a `None` entry)
        runs the projection to reserve workspace but writes nothing (profiling).
        """
        # the quantization of main_x that the norm which made it did, if any
        main_x_q, self._main_x_q = self._main_x_q, None
        if (
            self.fused_glue
            and context_slot_mappings is not None
            and all(m is not None for m in context_slot_mappings)
        ):
            # Every layer projects the same main_x: quantize it once.
            gemm_in = shared_mxfp8_input(
                [layer.attn.fused_wqa_wkv for layer in self.layers], main_x, main_x_q
            )
            attns = [layer.attn for layer in self.layers]
            if isinstance(gemm_in, QuantizedActivation) and draft_ctx.plain_layers(
                attns
            ):
                # the kv columns of all three layers' GEMMs as one GEMM
                kv = draft_ctx.stacked_kv([a.fused_wqa_wkv for a in attns], gemm_in)
                if kv is not None and draft_ctx.finish_plain(
                    attns,
                    [kv] * 3,
                    context_positions,
                    context_slot_mappings,
                    koffs=[0, 512, 1024],
                ):
                    return
            qr_kvs = [a.fused_wqa_wkv(gemm_in)[0] for a in attns]
            if draft_ctx.finish_plain(
                attns, qr_kvs, context_positions, context_slot_mappings
            ):
                return
        all_kv = self.context_wkv_proj(main_x).view(
            main_x.shape[0], self.num_dspark_layers, self.config.head_dim
        )
        for i, (layer, kv) in enumerate(
            zip(self.layers, all_kv.unbind(1), strict=True)
        ):
            slot_mapping = (
                None if context_slot_mappings is None else context_slot_mappings[i]
            )
            attn = layer.attn
            kv = attn.kv_norm(kv)
            if slot_mapping is None:
                continue
            _insert_context_kv(attn, kv, context_positions, slot_mapping)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        full_num_tokens = positions.shape[0]
        embedded = None
        if inputs_embeds is None and self.fused_glue:
            embedded = draft_embed.embed_expanded(self, input_ids)
        if embedded is not None:
            # The rows and their hc_mult copies from one launch; the first layer
            # takes the rows as `first_row`.
            hidden_states = embedded[1]
            hidden_states.first_row = embedded[0]
        else:
            if inputs_embeds is None:
                inputs_embeds = self.embed_input_ids(input_ids)
            if self.use_sequence_parallel:
                if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
                    forward_context = get_forward_context()
                    forward_context.is_padding = sp_padding_mask(
                        forward_context.is_padding, inputs_embeds
                    )
                inputs_embeds = sp_shard(inputs_embeds)
                input_ids = sp_shard(input_ids)
            # Expand to hc_mult copies for hyper-connections ([T, H] -> [T, hc, H]).
            hidden_states = inputs_embeds.unsqueeze(-2).repeat(1, self.hc_mult, 1)

        residual = post_mix = res_mix = pre_mix = None
        if not self._mono_linked:
            link_layers(list(self.layers))
            self._mono_linked = True
        for layer in self.layers:
            hidden_states, residual, post_mix, res_mix, pre_mix = layer(
                hidden_states,
                positions,
                input_ids,
                pre_mix,
                post_mix,
                res_mix,
                residual,
            )
        mono_flush()
        if self.fused_glue:
            self.tail_normed = True
            return draft_ctx.tail(
                self.norm, hidden_states, residual, post_mix, res_mix, pre_mix
            )
        hidden_states = self.layers[-1].mhc_post(
            hidden_states, residual, post_mix, res_mix
        )
        if self.use_sequence_parallel:
            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
            pre_mix = sp_all_gather(pre_mix)[:full_num_tokens]
        # Collapse the hc copies with the pre-mix from the last layer's FFN
        # mixes — the mix the reference forward_head applies (hc_pre with the
        # last block's ffn pre-mix). Return the PRE-norm head hidden;
        # compute_logits applies self.norm.
        hidden_states = DeepseekV4DecoderLayer._hc_collapse(hidden_states, pre_mix)
        return hidden_states


def _insert_context_kv(
    attn: nn.Module,
    kv: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """RoPE + quant + paged-cache insert of (already kv_norm'd) context KV.

    KV only: context tokens have no query, so no dummy query is built.
    """
    cache = attn.swa_cache_layer.kv_cache
    torch.ops._C.fused_deepseek_v4_kv_rope_insert(
        kv,
        cache,
        slot_mapping,
        positions,
        attn.rotary_emb.cos_sin_cache,
        attn.swa_cache_layer.block_size,
        attn._flashinfer_fp8_kv_scale if cache.dtype == torch.float8_e4m3fn else None,
        attn.kv_mxfp8,
    )


class DSparkDeepseekV4ForCausalLM(nn.Module):
    # Draft weights ship in the target checkpoint (mtp.*) without embed/head, so
    # load_dspark_model always aliases the target's.
    has_own_embed_tokens = False
    has_own_lm_head = False
    # Full-vocab draft: draft ids are target ids, no remapping needed.
    draft_id_to_target_id = None

    packed_modules_mapping = DeepseekV41LLMForCausalLM.packed_modules_mapping

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        assert vllm_config.speculative_config is not None
        self.draft_model_config = vllm_config.speculative_config.draft_model_config
        self.config = self.draft_model_config.hf_config
        self.quant_config = vllm_config.quant_config
        self.use_mega_moe = vllm_config.kernel_config.moe_backend == "aiter_mega_moe"
        self.linear_scale_name = _linear_scale_param_name(
            vllm_config, getattr(self.config, "expert_dtype", "fp4")
        )
        self.pad_shared_expert = getattr(
            self.quant_config, "weight_block_size", None
        ) is not None and not _use_sequence_parallel(vllm_config)
        self.model = DSparkDeepseekV4Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        # Shared with the target (aliased by the speculator's load utility).
        self.lm_head = ParallelLMHead(
            self.config.vocab_size,
            self.config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(self.config.vocab_size)

    # --- Hooks used by the speculator -------------------------------------

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def combine_hidden_states(self, aux_hidden_states: torch.Tensor) -> torch.Tensor:
        return self.model.combine_hidden_states(aux_hidden_states)

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        # DSV4 MLA path: each draft layer's sliding-window cache is a separate
        # layer, named by its prefix.
        return [layer.attn.swa_cache_layer.prefix for layer in self.model.layers]

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mappings: list[torch.Tensor | None] | None = None,
    ) -> None:
        self.model.precompute_and_store_context_kv(
            context_states, context_positions, context_slot_mappings
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Returns the collapsed head hidden ([T, hidden_size]), pre-norm unless
        # `model.tail_normed`.
        return self.model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Base logits U_k = lm_head(norm(head_hidden))."""
        # On gfx942 with --monokernel, the 5 rows of one request take the
        # torch GEMM instead of wvSplitK (ops/draft_lm_head.py).
        normed = self.model.head_norm(hidden_states)
        # amd_kernels route `lm_head` (gemm.bf16_gemm), on the target's head
        logits = akr_draft.lm_head_logits(self.logits_processor, self.lm_head, normed)
        if logits is not None:
            return logits
        return draft_lm_head.compute_logits(self.logits_processor, self.lm_head, normed)

    def compute_draft_logits_shard(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This rank's vocab shard of the base logits (`compute_logits` without
        its all-gather), for the sharded Markov chain (mono/draft_head.py)."""
        return self.lm_head.quant_method.apply(
            self.lm_head, self.model.head_norm(hidden_states)
        )

    def compute_draft_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Full-vocab draft: base logits, no d2t scatter.
        return self.compute_logits(hidden_states)

    def map_draft_to_target(self, draft_ids: torch.Tensor) -> torch.Tensor:
        return draft_ids  # full-vocab: draft ids are target ids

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

    def sample_sequential(
        self,
        speculator: "DSparkSpeculator",
        num_reqs: int,
        head_hidden: torch.Tensor,
    ) -> bool:
        """DSparkSpeculator._sample_sequential asks this first. With
        --monokernel on gfx950, greedy drafts run the 5 Markov positions as one
        vocab-sharded launch (mono/draft_head.py). With --monokernel on gfx942
        or gfx950, probabilistic drafts run one launch a position
        (ops/fused_markov.py). Either way this returns True. For a step that
        these launches do not take, it returns False, having done nothing,
        and the speculator runs its own loop."""
        from vllm.platforms.rocm import get_cdna_version

        from .mono import draft_head
        from .ops import fused_markov

        if draft_head.sample_sequential(speculator, num_reqs, head_hidden):
            return True
        # gfx950: the sampled rows without the gather where they are consecutive
        rows = (
            draft_head.sampled_rows(speculator, num_reqs, head_hidden)
            if get_cdna_version() == 4
            else None
        )
        return fused_markov.sample_sequential(speculator, num_reqs, head_hidden, rows)

    def sample_markov_chain(
        self,
        speculator: "DSparkSpeculator",
        base_logits: torch.Tensor,
        prev: torch.Tensor,
        idx_map: torch.Tensor,
        sample_pos: torch.Tensor,
        out_tokens: torch.Tensor,
        *,
        prev_indices: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """All Markov steps of `DSparkSpeculator._sample_markov_chain` in one
        amd_kernels launch, or None, having done nothing, for the speculator's
        own loop."""
        # amd_kernels route `markov` (sampling.markov_chain)
        return akr_sample.markov_chain(
            speculator,
            self,
            base_logits,
            prev,
            idx_map,
            sample_pos,
            out_tokens,
            prev_indices,
        )

    # --- Weight loading ----------------------------------------------------

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load the `mtp.{0,1,2}.*` draft weights from the target checkpoint.

        Non-mtp weights (embed/head/main layers) belong to the target model and
        are skipped here. `embed_tokens`/`lm_head` are aliased from the target.
        """
        # Draft MoE layers use the dspark_* expert counts, not the
        # backbone's (see the reference ModelArgs.get_moe_config).
        n_draft_experts = (
            getattr(self.config, "dspark_n_routed_experts", 0)
            or self.config.n_routed_experts
        )
        expert_mapping = fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=n_draft_experts,
            routed_experts_prefix="" if self.use_mega_moe else "routed_experts",
        )
        expert_scale_suffix = (
            ".weight_scale"
            if getattr(self.config, "expert_dtype", "fp4") == "fp4"
            else ".weight_scale_inv"
        )

        # (param_name, ckpt_shard_name, shard_id) for non-expert stacked params.
        stacked_params_mapping = [
            ("gate_up_proj", "w1", 0),
            ("gate_up_proj", "w3", 1),
            ("attn.fused_wqa_wkv", "attn.wq_a", 0),
            ("attn.fused_wqa_wkv", "attn.wkv", 1),
        ]

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        weights = duplicate_context_wkv_weights(weights, len(self.model.layers))
        for name, loaded_weight in weights:
            mapped = self._remap_dspark_name(name)
            if mapped is None:
                continue
            name = mapped
            # ``.scale`` -> per-method scale suffix.
            if name.endswith(".scale"):
                suffix = (
                    expert_scale_suffix
                    if _EXPERT_SCALE_RE.search(name)
                    else f".{self.linear_scale_name}"
                )
                name = name.removesuffix(".scale") + suffix
            if ".shared_experts.w2" in name:
                name = name.replace(".shared_experts.w2", ".shared_experts.down_proj")
            if self.pad_shared_expert and ".shared_experts." in name:
                loaded_weight = DeepseekV4Model._pad_shared_expert_weight(
                    self.quant_config, name, loaded_weight
                )

            if name.startswith("model.context_wkv_proj."):
                param = params_dict[name]
                param.weight_loader(param, loaded_weight, loaded_weight.shard_id)
                loaded_params.add(name)
                continue

            # E8M0 expert scales: keep raw exponent bytes.
            if ".experts." in name:
                if (
                    "weight_scale" in name
                    and loaded_weight.dtype == torch.float8_e8m0fnu
                ):
                    loaded_weight = loaded_weight.view(torch.uint8)
                for param_name, weight_name, expert_id, shard_id in expert_mapping:
                    if weight_name not in name:
                        continue
                    name_mapped = name.replace(weight_name, param_name)
                    param = params_dict[name_mapped]
                    success = param.weight_loader(
                        param,
                        loaded_weight,
                        name_mapped,
                        shard_id=shard_id,
                        expert_id=expert_id,
                        return_success=True,
                    )
                    if success:
                        loaded_params.add(name_mapped)
                        break
                continue

            # Stacked rules only apply to decoder-layer weights. Head-stack params
            # (main_proj/norm/markov_head/confidence_head) load directly —
            # otherwise e.g. "markov_w1" would collide with the "w1" shard rule.
            is_layer_param = name.startswith("model.layers.")
            for param_name, weight_name, stacked_shard_id in stacked_params_mapping:
                if not is_layer_param or weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                param = params_dict[name]
                param.weight_loader(param, loaded_weight, stacked_shard_id)
                loaded_params.add(name)
                break
            else:
                if name.endswith(".ffn.gate.bias"):
                    name = name.replace(
                        ".ffn.gate.bias", ".ffn.gate.e_score_correction_bias"
                    )
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(name)

        logger.info_once("DSpark draft model loaded: %d params", len(loaded_params))
        return loaded_params

    def process_weights_after_loading(self) -> None:
        if self.use_mega_moe:
            finalize_mega_moe_weights(self)
        akr_hooks.run_post_load(self)

    def _remap_dspark_name(self, name: str) -> str | None:
        """Map a checkpoint `mtp.{i}.*` name to this model's parameter path.

        Returns None for non-mtp weights (owned by the target model).
        """
        if name.startswith("context_wkv_proj."):
            return f"model.{name}"
        m = re.match(r"mtp\.(\d+)\.(.*)", name)
        if m is None:
            return None
        stage = int(m.group(1))
        rest = m.group(2)
        if rest.startswith("confidence_head.") and self.model.confidence_head is None:
            return None
        # The checkpoint calls the Markov head's factors ``embed``/``head``;
        # DSparkMarkovHead registers them as ``markov_w1``/``markov_w2``.
        if rest.startswith("markov_head.embed."):
            return "model.markov_head.markov_w1." + rest.removeprefix(
                "markov_head.embed."
            )
        if rest.startswith("markov_head.head."):
            return "model.markov_head.markov_w2." + rest.removeprefix(
                "markov_head.head."
            )
        # Head-stack params live at model level (mtp.last), context combiner at
        # model level (mtp.0); everything else is a per-layer decoder block.
        head_prefixes = (
            "norm.",
            "markov_head.",
            "confidence_head.",
        )
        if rest.startswith(("main_proj.", "main_norm.")) or rest.startswith(
            head_prefixes
        ):
            return f"model.{rest}"
        return f"model.layers.{stage}.{rest}"
