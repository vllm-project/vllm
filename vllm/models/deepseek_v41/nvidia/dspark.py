# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark draft model for DeepSeek-V4.1 (semi-autoregressive speculative decoding).

See: qwen3_dspark.py for base architecture. This one is specialized to the
DSV4.1 DSpark, which reuses the target model's architecture similarly to MTP.
Its weights ship in the target checkpoint under the `mtp.{0,1,2}.*` prefix.

To implement non-causal attention, we leverage the sparse attention implementation to
include the future query tokens in the top-k indices for each query token.
"""

from collections.abc import Iterable
from typing import TYPE_CHECKING

import regex as re
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import get_pp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.kernels.mhc.tilelang import (
    mhc_post_tilelang,
)
from vllm.model_executor.kernels.mhc.triton import hc_collapse_triton
from vllm.model_executor.layers.fused_moe import (
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.qwen3_dspark import (
    DSparkConfidenceHead,
    DSparkMarkovHead,
)
from vllm.model_executor.models.utils import extract_layer_index, maybe_prefix
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_shard,
)
from vllm.models.deepseek_v4.common.eplb_util import collect_moe_layers
from vllm.models.deepseek_v4.common.spec_decode import (
    context_wkv_quant_config,
    duplicate_context_wkv_weights,
)

from ..common.mm_preprocess import IMAGE_SENTINEL_BASE_ID
from .model import (
    DeepseekV4DecoderLayer,
    DeepseekV4MixtureOfExperts,
    DeepseekV4Model,
    DeepseekV4MoE,
    DeepseekV41LLMForCausalLM,
    _linear_scale_param_name,
    _use_mega_gate,
    _use_sequence_parallel,
    make_deepseek_v4_expert_params_mapping,
    maybe_init_gemm_rs,
    prepare_mega_gate_routing_metadata,
)
from .ops.fused_markov import FusedMarkovSampler
from .ops.mhc import (
    ampere_all_reduce_ready,
    boundary_all_reduce,
    mhc_all_reduce_ready,
    supports_ampere_mhc_overlap,
)
from .specialized_decode import decode_backend, register_draft
from .specialized_decode.ampere import is_ampere
from .specialized_decode.hopper import is_hopper

if TYPE_CHECKING:
    from .specialized_decode.runtime.decode import DecodeStep, SpecializedDecode
    from .specialized_decode.runtime.draft import DraftDecode
    from .specialized_decode.sampling.sharded_markov import ShardedMarkovSampling

logger = init_logger(__name__)

# MoE expert scale suffix differs by expert dtype (mirrors deepseek_v4 loaders):
# fp4 experts register ``.weight_scale``; block-fp8 experts ``.weight_scale_inv``.
_EXPERT_SCALE_RE = re.compile(r"\.experts\.\d+\.w[123]\.scale$")


class DSparkDeepseekV4Model(nn.Module):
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
        self.use_mega_gate = _use_mega_gate(vllm_config)
        self.use_sequence_parallel = _use_sequence_parallel(vllm_config)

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
        # The target model already holds the GEMM-RS workspace (same hidden
        # size, same TP group); this only re-checks and binds the draft layers.
        run_gemm_rs = maybe_init_gemm_rs(
            current_vllm_config, self.use_sequence_parallel
        )
        # SM80 and SM90 compute the draft layers' mHC coefficients on a side
        # stream too, as the target's.
        mhc_stream = (
            torch.cuda.Stream()
            if supports_ampere_mhc_overlap(current_vllm_config)
            else None
        )
        # The draft layers' boundaries take the TP all-reduce with the
        # target's kernel: SM80's two-shot one, and SM90's fused one up to its
        # rows. Their MoE (top-3) finalizes itself: the kernels' fused top-k
        # finalize is built for the target's top-6.
        self.fuse_mhc_all_reduce = (
            mhc_stream is not None
            and not self.use_sequence_parallel
            and (ampere_all_reduce_ready() or mhc_all_reduce_ready())
        )
        self.layers = nn.ModuleList(
            [
                DeepseekV4DecoderLayer(
                    current_vllm_config,
                    prefix=maybe_prefix(prefix, f"layers.{self.num_hidden_layers + i}"),
                    topk_indices_buffer=self.topk_indices_buffer,
                    run_gemm_rs=run_gemm_rs,
                    mhc_stream=mhc_stream,
                    fuse_mhc_all_reduce=self.fuse_mhc_all_reduce,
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

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        # The target's embedding leaves the shards' sum to its caller on SM80.
        if not self.embed_tokens.reduce_results:
            x = boundary_all_reduce(x)
        return x

    def combine_hidden_states(self, aux_hidden_states: torch.Tensor) -> torch.Tensor:
        """main_x = main_norm(main_proj(concat of target aux hidden states)).

        `aux_hidden_states` is [T, hidden_size * len(target_layer_ids)].
        """
        return self.main_norm(self.main_proj(aux_hidden_states))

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
        decode_step: "DecodeStep | None" = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        full_num_tokens = positions.shape[0]
        if self.use_sequence_parallel:
            if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
                forward_context = get_forward_context()
                forward_context.is_padding = sp_padding_mask(
                    forward_context.is_padding, inputs_embeds
                )
            inputs_embeds = sp_shard(inputs_embeds)
            input_ids = sp_shard(input_ids)
        mega_gate_metadata = None
        if self.use_mega_gate:
            mega_gate_metadata = prepare_mega_gate_routing_metadata(
                input_ids,
                has_hash_routing=False,
                image_sentinel_base_id=IMAGE_SENTINEL_BASE_ID
                if getattr(self.config, "vision_n_layers", 0) > 0
                else None,
            )
        # Expand to hc_mult copies for hyper-connections ([T, H] -> [T, hc, H]).
        hidden_states = inputs_embeds.unsqueeze(-2).repeat(1, self.hc_mult, 1)
        if decode_step is not None:
            hidden_states = decode_step.run(hidden_states, positions, input_ids)
            assert isinstance(hidden_states, torch.Tensor)
            return hidden_states

        residual = post_mix = res_mix = pre_mix = None
        for layer in self.layers:
            hidden_states, residual, post_mix, res_mix, pre_mix, _ = layer(
                hidden_states,
                positions,
                input_ids,
                pre_mix,
                post_mix,
                res_mix,
                residual,
                mega_gate_metadata=mega_gate_metadata,
            )
        if self.fuse_mhc_all_reduce:
            hidden_states = boundary_all_reduce(hidden_states)
        hidden_states = mhc_post_tilelang(hidden_states, residual, post_mix, res_mix)
        # Collapse the hc copies with the pre-mix from the last layer's FFN
        # mixes — the mix the reference forward_head applies (hc_pre with the
        # last block's ffn pre-mix). Return the PRE-norm head hidden;
        # compute_logits applies self.norm.
        assert pre_mix is not None
        hidden_states = hc_collapse_triton(hidden_states, pre_mix)
        if self.use_sequence_parallel:
            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
        return hidden_states


def _insert_context_kv(
    attn: nn.Module,
    kv: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Insert normalized context KV without constructing an unused query."""
    # The bound cache already is [num_blocks, block_size, bytes_per_token], so
    # the record width needs no per-layer attribute -- one whose name the
    # attention layer is free to change (kv_bytes_per_token has to become
    # swa_bytes_per_token once the sliding-window and compressed records can
    # differ). block_size stays the layer's, so the op's size(1) check still
    # cross-checks the two rather than restating the tensor.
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


class DSparkDeepseekV4ForCausalLM(nn.Module, DeepseekV4MixtureOfExperts):
    # Draft weights ship in the target checkpoint (mtp.*) without embed/head, so
    # TP builds alias the target's embedding (load_dspark_model). Under PP
    # the target's embed_tokens is a PPMissingLayer on the last stage, so the
    # draft loads its own copy (see load_weights).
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
        # PP>1: the target's embed_tokens is a PPMissingLayer on the last
        # stage, so the draft must load its own copy. Gates
        # maybe_share_target_embed's share path.
        self.has_own_embed_tokens = get_pp_group().world_size > 1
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
        logits_processor_cls = LogitsProcessor
        if is_ampere() or is_hopper():
            from .specialized_decode.ampere.columns import (
                AmpereLogitsProcessor,
                column_gathers_ready,
            )

            if column_gathers_ready():
                # The target's Lamport gather of the vocabulary shards (same
                # head).
                logits_processor_cls = AmpereLogitsProcessor
        self.logits_processor = logits_processor_cls(self.config.vocab_size)
        # decode_backend=latency_specialized: a decode executor over self.model, built
        # by the target model's state on the target's executor.
        specialized_decode_requested = (
            decode_backend(vllm_config) == "latency_specialized"
        )
        self.specialized_decode: DraftDecode | None = None
        if specialized_decode_requested:
            register_draft(self)
        # additional_config={"dspark_fused_markov": true}, implied by the
        # specialized decode, replaces the speculator's loop when it would
        # sample a full draft-logits cache with plain Gumbel noise. SM80 and
        # SM90 replace it unless the option is false.
        spec_config = vllm_config.speculative_config
        extra = vllm_config.additional_config
        if not isinstance(extra, dict):
            extra = {}
        if (
            (
                specialized_decode_requested
                or extra.get("dspark_fused_markov", is_ampere() or is_hopper())
            )
            and spec_config.draft_sample_method == "probabilistic"
            and not spec_config.enable_adaptive_verification
            and not vllm_config.model_config.use_fp64_gumbel
            and getattr(vllm_config, "watermark_config", None) is None
            and not vllm_config.parallel_config.enable_batch_sharded_sampling
        ):
            self.sample_sequential: FusedMarkovSampler | ShardedMarkovSampling
            self.sample_sequential = FusedMarkovSampler(
                vllm_config.scheduler_config.max_num_seqs,
                self.config.vocab_size,
                self.config.dspark_markov_rank,
                self.draft_model_config.dtype,
            )
            # The sharded chain's settings, for build_specialized_decode.
            self.markov_cache_dtype = vllm_config.model_config.head_dtype
            self.max_num_reqs = vllm_config.scheduler_config.max_num_seqs
            self.num_speculative_steps = spec_config.num_speculative_tokens

        self.set_moe_parameters()

    def set_moe_parameters(self) -> None:
        collect_moe_layers(
            self,
            self.model.layers,
            self.config,
            decoder_layer_type=DeepseekV4DecoderLayer,
            moe_type=DeepseekV4MoE,
        )

    def build_specialized_decode(self, target: "SpecializedDecode") -> "DraftDecode":
        """Build this model's decode executor on `target`, the target
        model's, compute logits with the low-batch LM head and, at small
        batches, sample on the vocabulary-sharded Markov chain. Every TP rank
        calls it, in the same order: the chain's set-up is collective."""
        from .specialized_decode.logits.logits import SpecializedDecodeLogitsProcessor

        self.specialized_decode = target.for_draft(self.model)
        self.logits_processor = SpecializedDecodeLogitsProcessor(self.config.vocab_size)
        fused = getattr(self, "sample_sequential", None)
        if isinstance(fused, FusedMarkovSampler):
            from .specialized_decode.sampling.sharded_markov import (
                build_sharded_markov_sampling,
            )

            self.sample_sequential = build_sharded_markov_sampling(self, fused)
        return self.specialized_decode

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
        # Returns the pre-norm collapsed head hidden ([T, hidden_size]).
        decode = self.specialized_decode
        step = None if decode is None else decode.plan(positions)
        return self.model(input_ids, positions, inputs_embeds, decode_step=step)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Base logits U_k = lm_head(norm(head_hidden))."""
        return self.logits_processor(self.lm_head, self.model.norm(hidden_states))

    def compute_draft_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Full-vocab draft: base logits, no d2t scatter.
        return self.compute_logits(hidden_states)

    def compute_draft_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This TP rank's vocab shard of compute_draft_logits, not gathered."""
        return self.logits_processor(
            self.lm_head, self.model.norm(hidden_states), skip_gather=True
        )

    def draft_logits_shard(self) -> tuple[int, int] | None:
        """`(first column, width)` of `compute_draft_logits_local` within
        the full draft logits, or None when it is not a plain slice of them
        (vocabulary padding or added vocabulary in the shard)."""
        head = self.lm_head
        shard = head.shard_indices
        width = shard.num_org_elements
        if (
            self.logits_processor.logits_as_input
            or self.logits_processor.org_vocab_size != self.config.vocab_size
            or shard.num_elements_padded != width
            or head.num_embeddings_per_partition != width
            or shard.org_vocab_start_index != head.tp_rank * width
        ):
            return None
        return shard.org_vocab_start_index, width

    def map_draft_to_target(self, draft_ids: torch.Tensor) -> torch.Tensor:
        return draft_ids  # full-vocab: draft ids are target ids

    def markov_embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.model.markov_head.embed(token_ids)

    def markov_bias(self, markov_embed: torch.Tensor) -> torch.Tensor:
        return self.model.markov_head.bias(markov_embed, self.logits_processor)

    def markov_bias_weight(self) -> torch.Tensor | None:
        """The `[vocab, rank]` matrix `markov_bias` multiplies by, for the
        vocabulary-sharded Markov chain, when `markov_bias` is a plain BF16
        product with it (else None)."""
        head = self.model.markov_head.markov_w2
        processor = self.logits_processor
        if (
            not isinstance(head.quant_method, UnquantizedEmbeddingMethod)
            or head.weight.dtype != torch.bfloat16
            or processor.scale != 1.0
            or processor.soft_cap is not None
            or processor.logits_as_input
            or processor.head_dtype not in (None, torch.bfloat16)
        ):
            return None
        return head.weight

    def compute_confidence(
        self, head_hidden: torch.Tensor, markov_embed: torch.Tensor
    ) -> torch.Tensor:
        """Per-position acceptance probability for each drafted token."""
        assert self.model.confidence_head is not None
        return torch.sigmoid(self.model.confidence_head(head_hidden, markov_embed))

    # --- Weight loading ----------------------------------------------------

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load the `mtp.{0,1,2}.*` draft weights from the target checkpoint.

        Non-mtp weights (embed/head/main layers) belong to the target model and
        are skipped here, except `embed.weight` when `has_own_embed_tokens` is
        set (PP > 1, where the target's `embed_tokens` lives on the first
        stage). Otherwise `embed_tokens`/`lm_head` are aliased from the target.
        """
        first_layer = self.model.layers[0]
        use_native_mega_moe = first_layer.ffn.use_native_mega_moe
        # Draft MoE layers use the dspark_* expert counts, not the
        # backbone's (see DeepseekV4MoE and the reference
        # ModelArgs.get_moe_config).
        n_draft_experts = (
            getattr(self.config, "dspark_n_routed_experts", 0)
            or self.config.n_routed_experts
        )
        if use_native_mega_moe:
            expert_mapping = make_deepseek_v4_expert_params_mapping(n_draft_experts)
        else:
            expert_mapping = fused_moe_make_expert_params_mapping(
                self,
                ckpt_gate_proj_name="w1",
                ckpt_down_proj_name="w2",
                ckpt_up_proj_name="w3",
                num_experts=n_draft_experts,
                num_redundant_experts=first_layer.ffn.n_redundant_experts,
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
            if name == "embed.weight" and self.has_own_embed_tokens:
                # PP>1: load the draft's own embedding from the checkpoint;
                # the target's lives on the first stage.
                param = params_dict["model.embed_tokens.weight"]
                param.weight_loader(param, loaded_weight)
                loaded_params.add("model.embed_tokens.weight")
                continue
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
            if ".shared_experts." in name:
                experts = self.model.layers[extract_layer_index(name)].ffn.experts
                if getattr(experts, "has_fused_shared_experts", False):
                    loaded_params.add(
                        experts.load_shared_expert_weight(name, loaded_weight)
                    )
                    continue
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
                # A checkpoint expert can map to multiple local physical replicas.
                # Load every local slot or the remaining replicas stay uninitialized.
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
        if self.has_own_embed_tokens:
            # A renamed checkpoint key must fail loudly here, not produce a
            # draft with an unloaded embedding table.
            assert "model.embed_tokens.weight" in loaded_params, (
                "PP>1: the draft must load its own embed.weight, but the "
                "checkpoint never yielded it"
            )
        return loaded_params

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
