# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import typing
from collections.abc import Callable, Iterable
from contextlib import contextmanager

import torch
import torch.nn as nn

from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import VllmConfig
from vllm.config.kernel import NATIVE_MEGA_MOE_BACKENDS
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.model_executor.models.deepseek_mtp import SharedHead
from vllm.model_executor.models.deepseek_v2 import DeepseekV2MixtureOfExperts
from vllm.model_executor.models.utils import (
    extract_layer_index,
    get_fused_shared_expert_layers,
    maybe_prefix,
)
from vllm.models.common.ops import fused_q_kv_rmsnorm
from vllm.models.glm5next.nvidia.ops.fused_eh_norm import fused_eh_norm
from vllm.models.glm5next.nvidia.specialized_decode.runtime import (
    specialized_decode_config,
)
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import _encode_layer_name

from .model import (
    Glm5NextDecoderLayer,
    Glm5NextMLAAttention,
    Glm5NextMoE,
    _fused_shared_expert_name,
    _mla_proj_checkpoint_tensor,
    _num_fused_shared_experts,
    get_sparse_topk_buffer_width,
    get_spec_layer_idx_from_weight_name,
)
from .modelopt_dequant import (
    BF16TargetDequantizer,
    is_modelopt_mixed,
    stacked_bf16_target_fn,
)

logger = init_logger(__name__)

if typing.TYPE_CHECKING:
    from ..nvidia.specialized_decode.runtime.draft import SpecializedDraft


@contextmanager
def _kept_row_attention_context(layer_name: str, attn_metadata: typing.Any):
    """Point one attention layer at `attn_metadata` and suppress its cache
    write, which already ran for every row."""
    ctx = get_forward_context()
    if not (isinstance(ctx.attn_metadata, dict) and isinstance(ctx.slot_mapping, dict)):
        raise RuntimeError(
            "Query-side pruning needs per-layer attention metadata and slot "
            "mappings in the forward context."
        )
    saved = ctx.attn_metadata[layer_name], ctx.slot_mapping.get(layer_name)
    ctx.attn_metadata[layer_name] = attn_metadata
    ctx.slot_mapping[layer_name] = None
    try:
        yield
    finally:
        ctx.attn_metadata[layer_name], ctx.slot_mapping[layer_name] = saved


def _kept_row_attn_unsupported_reason(
    mla, attn, model_dtype: torch.dtype
) -> str | None:
    """Why `_attention_kept_rows` can't replace the attention call, or None.

    It repeats only the branch of MultiHeadLatentAttentionWrapper.forward that
    GLM-5.3-Flash takes, and it relies on the custom-op path skipping the cache
    write for a None slot mapping. The custom-op path and the one-query
    metadata have been validated on ROCm only, with a bf16 KV cache and the
    default sparse MLA kernels. Other KV-cache dtypes select other kernels, and
    fp8 also selects the builder's persistent-metadata branch, which syncs on
    `seq_lens`.
    """
    kv_cache_dtype = attn.kv_cache_dtype
    checks = (
        (current_platform.is_rocm(), "it is validated on ROCm only"),
        (
            kv_cache_dtype == "bfloat16"
            or (kv_cache_dtype == "auto" and model_dtype == torch.bfloat16),
            "it is validated with a bf16 KV cache only",
        ),
        (
            mla.q_lora_rank is not None and mla.fuse_qkv_rmsnorm,
            "the attention layer has no fused q/kv norm",
        ),
        (
            mla.rotary_emb is None and mla.g_proj is None,
            "the attention wrapper applies rotary embeddings or a gate",
        ),
        (not mla.dcp_q_replicate, "decode context parallelism query replication"),
        (
            getattr(attn.impl, "dcp_world_size", 1) == 1,
            "decode context parallelism",
        ),
        (
            not getattr(attn.impl, "use_aiter_sparse_mla", False),
            "the AITER Triton sparse MLA kernel is selected",
        ),
        (
            mla.is_sparse and mla.indexer is not None,
            "the attention layer is not sparse with an indexer",
        ),
        (attn.hisparse_cache is None, "HiSparse"),
        (not attn.use_pcp, "prefill context parallelism"),
        (not attn.use_shardq, "ShardQ"),
        (not attn.use_direct_call, "the direct-call attention path"),
        (attn.kv_sharing_target_layer_name is None, "KV cache sharing"),
    )
    for supported, reason in checks:
        if not supported:
            return reason
    return None


class Glm5NextMultiTokenPredictorLayer(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        assert vllm_config.speculative_config is not None
        config = vllm_config.speculative_config.draft_model_config.hf_text_config
        self.config = config

        self.enorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.eh_proj = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)

        topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            get_sparse_topk_buffer_width(config),
            dtype=torch.int32,
            device=current_platform.device_type,
        )
        self.shared_head = SharedHead(
            config=config,
            prefix=prefix,
            defer_lm_head=True,
        )
        # MTP layers sit past the base model's hidden layers; parse the index
        # from the prefix (e.g. "...layers.32") so the decoder builds an MLA
        # (DSA) layer rather than KDA for the MTP path.
        layer_idx = int(prefix.rsplit(".", 1)[-1])
        self.mtp_block = Glm5NextDecoderLayer(
            vllm_config=vllm_config,
            config=config,
            layer_idx=layer_idx,
            prefix=prefix,
            topk_indices_buffer=topk_indices_buffer,
            is_mtp_layer=True,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_index: int = 0,
        keep_rows: torch.Tensor | None = None,
        kept_attn_md: typing.Any = None,
    ) -> torch.Tensor:
        assert inputs_embeds is not None
        # Fused: zero pos-0 embeds + enorm(embeds) + hnorm(prev) + cat -> [N, 2H].
        eh_input = fused_eh_norm(
            positions,
            inputs_embeds,
            previous_hidden_states,
            self.enorm.weight,
            self.hnorm.weight,
            self.enorm.variance_epsilon,
        )
        hidden_states = self.eh_proj(eh_input)
        if keep_rows is not None:
            return self._forward_kept_rows(
                positions, hidden_states, keep_rows, kept_attn_md
            )
        # Fuse the residual add and final RMSNorm. Glm5NextMoE already performs
        # its all-reduce, so no collective is needed here. The post-norm result
        # feeds both draft logits and the next recycled hidden state.
        hidden_states, residual, _, _ = self.mtp_block(
            positions=positions, hidden_states=hidden_states, residual=None
        )
        hidden_states, _ = self.shared_head.norm(hidden_states, residual=residual)
        return hidden_states, hidden_states

    def _forward_kept_rows(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        rows: torch.Tensor,
        kept_attn_md: typing.Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The MTP block with every row through attention, which writes every
        row's KV and indexer cache, and only `rows` after it. With
        `kept_attn_md` (query-side pruning), the query side of attention runs on
        `rows` only."""
        block = self.mtp_block
        num_tokens = hidden_states.shape[0]
        residual = hidden_states[rows]
        x = block.input_layernorm(hidden_states)
        if kept_attn_md is None:
            attn_out = block.self_attn.mla_attn(positions, x, skip_o_proj=True)[rows]
        else:
            attn_out = self._attention_kept_rows(positions, x, rows, kept_attn_md)
        x = block.self_attn.o_proj(attn_out)[0]
        x, residual = block.post_attention_layernorm(x, residual=residual)
        x = block.mlp(x)
        x, _ = self.shared_head.norm(x, residual=residual)
        # Rows outside `rows` stay uninitialized; the caller reads only `rows`.
        out = x.new_empty((num_tokens, x.shape[1]))
        out.index_copy_(0, rows, x)
        return out, out

    def _attention_kept_rows(
        self,
        positions: torch.Tensor,
        x: torch.Tensor,
        rows: torch.Tensor,
        kept_attn_md: typing.Any,
    ) -> torch.Tensor:
        """MLA with the cache-write side on every row and the query side on
        `rows`, attending with one-query-per-request metadata."""
        mla = self.mtp_block.self_attn.mla_attn  # MultiHeadLatentAttentionWrapper
        attn = mla.mla_attn  # MLAAttention
        num_kept = rows.shape[0]
        if getattr(kept_attn_md, "shardq", None) is not None:
            # Not reachable while the layer reports no ShardQ.
            raise RuntimeError("Query-side pruning does not support ShardQ metadata.")

        # Every row: the inputs of the KV cache and the indexer.
        qkv_lora = mla.fused_qkv_a_proj(x)[0]
        q_c, kv_lora = qkv_lora.split(
            [mla.q_lora_rank, mla.kv_lora_rank + mla.qk_rope_head_dim], dim=-1
        )
        kv_c, k_pe = kv_lora.split([mla.kv_lora_rank, mla.qk_rope_head_dim], dim=-1)
        q_c, kv_c_normed = fused_q_kv_rmsnorm(
            q_c,
            kv_c,
            mla.q_a_layernorm.weight.data,
            mla.kv_a_layernorm.weight.data,
            mla.q_a_layernorm.variance_epsilon,
        )
        k_pe = k_pe.unsqueeze(1)
        if not mla.skip_topk:
            mla.indexer(x, q_c, positions, mla.indexer_rope_emb)
        attn.impl.record_logical_topk_ready()
        torch.ops.vllm.unified_mla_kv_cache_update(
            kv_c_normed,
            k_pe,
            _encode_layer_name(attn.layer_name),
            attn.kv_cache_dtype,
            attn._k_scale,
        )

        # Kept rows only.
        topk = mla.topk_indices_buffer
        topk[:num_kept] = topk[rows]
        q = mla.q_b_proj(q_c[rows])[0].view(-1, mla.num_heads, mla.qk_head_dim)
        with _kept_row_attention_context(attn.layer_name, kept_attn_md):
            return attn(
                q,
                kv_c_normed[rows],
                k_pe[rows],
                output_shape=(num_kept, mla.num_heads * mla.v_head_dim),
            )


class Glm5NextMultiTokenPredictor(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.mtp_start_layer_idx = config.num_hidden_layers
        self.num_mtp_layers = config.num_nextn_predict_layers
        self.layers = torch.nn.ModuleDict(
            {
                str(idx): Glm5NextMultiTokenPredictorLayer(
                    vllm_config, f"{prefix}.layers.{idx}"
                )
                for idx in range(
                    self.mtp_start_layer_idx,
                    self.mtp_start_layer_idx + self.num_mtp_layers,
                )
            }
        )
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )
        # Plain list for the per-propose lookup: ModuleDict[str(...)] builds a
        # string and hashes it on every draft step.
        self._mtp_layers = list(self.layers.values())
        self._mtp_mla_attns = []
        for layer in self._mtp_layers:
            self_attn = layer.mtp_block.self_attn
            assert isinstance(self_attn, Glm5NextMLAAttention)
            self._mtp_mla_attns.append(self_attn.mla_attn)
        self.logits_processor = LogitsProcessor(config.vocab_size)
        # decode_backend=latency_specialized: the draft layer's specialized decode,
        # built on the first eager forward (after the weights are processed).
        self.specialized_decode_config = specialized_decode_config(vllm_config)
        self.specialized_decode: SpecializedDraft | None = None
        self.prefill_rows: torch.Tensor | None = None
        self.prefill_num_reqs: int | None = None
        self.kept_row_attn_metadata: typing.Any = None
        self.topk_compacted = False
        # Whether query-side pruning can run here. When it can't, the draft
        # pass keeps post-attention pruning only.
        reason: str | None
        if len(self._mtp_layers) != 1:
            reason = "there is more than one MTP layer"
        else:
            mla = self._mtp_mla_attns[0]
            reason = _kept_row_attn_unsupported_reason(
                mla, mla.mla_attn, vllm_config.model_config.dtype
            )
        self.supports_kept_row_attn: bool = reason is None
        if reason is None:
            logger.info("MTP query-side pruning is on.")
        else:
            logger.info(
                "MTP query-side pruning is off (%s); only post-attention pruning runs.",
                reason,
            )

    def _specialized_draft(self) -> "SpecializedDraft | None":
        if self.specialized_decode_config is None:
            return None
        if (
            self.specialized_decode is None
            and not torch.cuda.is_current_stream_capturing()
        ):
            from ..nvidia.specialized_decode.runtime.draft import SpecializedDraft

            self.specialized_decode = SpecializedDraft(
                self, self.specialized_decode_config
            )
        return self.specialized_decode

    def set_prefill_rows(self, rows: torch.Tensor) -> None:
        """The speculator's [max_num_reqs] last-token rows of a draft prefill."""
        self.prefill_rows = rows

    def set_prefill_num_reqs(self, num_reqs: int | None) -> None:
        """Request count of the draft prefill in progress, None outside it."""
        self.prefill_num_reqs = num_reqs

    @property
    def kept_row_attn_layer_name(self) -> str:
        return self._mtp_mla_attns[0].mla_attn.layer_name

    def set_kept_row_attn_metadata(self, attn_metadata: typing.Any) -> None:
        """One-query metadata for the draft prefill in progress, None outside it."""
        self.kept_row_attn_metadata = attn_metadata

    def _keep_rows(self, num_tokens: int) -> torch.Tensor | None:
        n = self.prefill_num_reqs
        if n is None or self.prefill_rows is None:
            return None
        if n >= num_tokens:  # one token per request: nothing to drop
            return None
        return self.prefill_rows[:n]

    def set_skip_topk(self, skip: bool):
        # index_share_for_mtp_iteration: step 0 computes top-k, steps 1+ reuse.
        for mla_attn in self._mtp_mla_attns:
            mla_attn.skip_topk = skip

    def compact_topk_indices(self, slot_ids: torch.Tensor):
        """Gather the top-k index rows at `slot_ids` to the front of the buffer."""
        num_slots = slot_ids.numel()
        for mla_attn in self._mtp_mla_attns:
            topk_indices_buffer = mla_attn.topk_indices_buffer
            assert topk_indices_buffer is not None
            topk_indices_buffer[:num_slots] = topk_indices_buffer[slot_ids]

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        current_step_idx = spec_step_idx % self.num_mtp_layers
        decode = self._specialized_draft()
        if decode is not None:
            step = decode.plan(positions)
            if step is not None:
                return decode.run(
                    self._mtp_layers[current_step_idx],
                    step,
                    input_ids,
                    inputs_embeds,
                    previous_hidden_states,
                    self.prefill_rows,
                )
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        keep_rows = self._keep_rows(previous_hidden_states.shape[0])
        kept_attn_md = self.kept_row_attn_metadata if keep_rows is not None else None
        if kept_attn_md is not None:
            self.topk_compacted = True
        return self._mtp_layers[current_step_idx](
            input_ids,
            positions,
            previous_hidden_states,
            inputs_embeds,
            current_step_idx,
            keep_rows=keep_rows,
            kept_attn_md=kept_attn_md,
        )

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        current_step_idx = spec_step_idx % self.num_mtp_layers
        mtp_layer = self._mtp_layers[current_step_idx]
        # hidden_states is already post-final-norm (produced in the layer
        # forward and recycled as-is); apply the LM head only, without a
        # second RMSNorm.
        return self.logits_processor(mtp_layer.shared_head.head, hidden_states)

    def get_top_tokens(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        current_step_idx = spec_step_idx % self.num_mtp_layers
        mtp_layer = self._mtp_layers[current_step_idx]
        # Vocab-parallel argmax for the greedy draft: per-rank head projection
        # + local argmax + a [batch, 2*tp] (value, index) reduce, instead of
        # materializing and all-gathering full [N, vocab] logits per draft
        # step. Tie-breaking matches the full argmax (shards are contiguous
        # and rank-ordered, so the lowest-rank winner is the lowest global
        # index), so greedy draft tokens are unchanged.
        return self.logits_processor.get_top_tokens(
            mtp_layer.shared_head.head, hidden_states
        )


class Glm5NextMTP(nn.Module, DeepseekV2MixtureOfExperts):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.use_mega_moe = (
            vllm_config.kernel_config.moe_backend in NATIVE_MEGA_MOE_BACKENDS
        )
        self.config = vllm_config.model_config.hf_text_config
        self.quant_config = vllm_config.quant_config
        # ModelOpt mixed-precision checkpoints quantize the MTP layer's
        # attention and indexer, which this model holds in BF16.
        self.modelopt_dequantizer = (
            BF16TargetDequantizer() if is_modelopt_mixed(self.quant_config) else None
        )
        self.model = Glm5NextMultiTokenPredictor(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.set_moe_parameters()
        self.fused_shared_expert_layers = get_fused_shared_expert_layers(
            self,
            Glm5NextMoE,
            enable_eplb=vllm_config.parallel_config.enable_eplb,
        )

    def set_moe_parameters(self):
        self.num_moe_layers = self.config.num_nextn_predict_layers
        self.num_expert_groups = self.config.n_group
        self.moe_layers = []
        self.moe_mlp_layers = []
        example_moe = None
        for layer in self.model.layers.values():
            mlp = layer.mtp_block.mlp
            if isinstance(mlp, Glm5NextMoE):
                example_moe = mlp
                self.moe_mlp_layers.append(mlp)
                self.moe_layers.append(mlp.experts)
        self.extract_moe_parameters(example_moe)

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
    ) -> torch.Tensor:
        return self.model(
            input_ids, positions, hidden_states, inputs_embeds, spec_step_idx
        )

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | None:
        return self.model.compute_logits(hidden_states, spec_step_idx)

    def get_top_tokens(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        # Greedy-draft path used when use_local_argmax_reduction is enabled:
        # vocab-parallel argmax, no full-vocab logits.
        return self.model.get_top_tokens(hidden_states, spec_step_idx)

    def _rewrite_spec_layer_name(self, spec_layer: int, name: str) -> str:
        spec_layer_weight_names = [
            "embed_tokens",
            "enorm",
            "hnorm",
            "eh_proj",
            "shared_head",
        ]
        shared_weight_names = ["embed_tokens"]
        spec_layer_weight = False
        shared_weight = False
        for weight_name in spec_layer_weight_names:
            if weight_name in name:
                spec_layer_weight = True
                if weight_name in shared_weight_names:
                    shared_weight = True
                break
        if not spec_layer_weight:
            name = name.replace(
                f"model.layers.{spec_layer}.", f"model.layers.{spec_layer}.mtp_block."
            )
        elif shared_weight:
            name = name.replace(f"model.layers.{spec_layer}.", "model.")
        return name

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
            ("fused_qkv_a_proj", "q_a_proj", 0),
            ("fused_qkv_a_proj", "kv_a_proj_with_mqa", 1),
        ]
        fused_shared_expert_layers = self.fused_shared_expert_layers
        num_fused_shared = _num_fused_shared_experts(
            self.config.n_shared_experts,
            bool(fused_shared_expert_layers),
        )
        expert_params_mapping = fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            # NOTE: global despite per-layer FSE; non-fused layers skip the extras.
            num_experts=self.config.n_routed_experts + num_fused_shared,
            num_redundant_experts=self.num_redundant_experts,
            routed_experts_prefix="" if self.use_mega_moe else "routed_experts",
        )

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        # GLM-5.3-Flash NoPE checkpoints omit the RoPE rows from
        # ``kv_a_proj_with_mqa``; pad them with zeros for the model shape.
        kv_a_pad_size = 0
        if self.config.mla_use_nope and self.config.qk_rope_head_dim > 0:
            kv_a_pad_size = self.config.qk_rope_head_dim
        spec_layer_of: dict[str, int] = {}

        def mtp_weights() -> Iterable[tuple[str, torch.Tensor]]:
            for name, loaded_weight in weights:
                if "rotary_emb.inv_freq" in name:
                    continue
                # Multimodal (Glm5NextForConditionalGeneration) checkpoints
                # prefix the text-tower weights with "model.language_model.";
                # the MTP head is built as a text-only model (model.layers.*),
                # so strip the prefix to match.
                if name.startswith("model.language_model."):
                    name = name.replace("model.language_model.", "model.", 1)
                spec_layer = get_spec_layer_idx_from_weight_name(self.config, name)
                if spec_layer is None:
                    continue
                name = self._rewrite_spec_layer_name(spec_layer, name)
                spec_layer_of[name] = spec_layer
                yield name, loaded_weight

        stream = mtp_weights()
        if self.modelopt_dequantizer is not None:
            stream = self.modelopt_dequantizer(
                stream, stacked_bf16_target_fn(params_dict, stacked_params_mapping)
            )
        for name, loaded_weight in stream:
            spec_layer = spec_layer_of.get(name)
            if spec_layer is None:  # dequantized from parts of an earlier call
                spec_layer = get_spec_layer_idx_from_weight_name(self.config, name)
            if self.use_mega_moe and ".shared_experts." in name:
                mlp = self.get_submodule(name.partition(".shared_experts.")[0])
                loaded_params.add(
                    mlp.experts.load_shared_expert_weight(name, loaded_weight)
                )
                continue
            # Only parse the layer index when FSE is enabled.
            if (
                "mlp.shared_experts." in name
                and bool(rocm_aiter_ops.is_fusion_moe_shared_experts_enabled())
                and extract_layer_index(name) in fused_shared_expert_layers
            ):
                name = _fused_shared_expert_name(name, self.config.n_routed_experts)

            name, loaded_weight = _mla_proj_checkpoint_tensor(
                name, loaded_weight, params_dict, self.config, kv_a_pad_size
            )

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                if ("mlp.experts." in name) and name not in params_dict:
                    continue
                name_mapped = name.replace(weight_name, param_name)
                if (
                    param_name == "fused_qkv_a_proj"
                ) and name_mapped not in params_dict:
                    continue
                else:
                    name = name_mapped
                if name.endswith(".bias") and name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                is_expert_weight = False
                for mapping in expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping  # type: ignore[assignment]
                    if weight_name not in name:
                        continue
                    is_expert_weight = True
                    name_mapped = name.replace(weight_name, param_name)
                    param = params_dict[name_mapped]
                    weight_loader = typing.cast(
                        Callable[..., bool], param.weight_loader
                    )
                    success = weight_loader(
                        param,
                        loaded_weight,
                        name_mapped,
                        shard_id=shard_id,
                        expert_id=expert_id,
                        return_success=True,
                    )
                    if success:
                        name = name_mapped
                        break
                else:
                    if is_expert_weight:
                        continue
                    if name.endswith(".bias") and name not in params_dict:
                        continue
                    name = maybe_remap_kv_scale_name(name, params_dict)  # type: ignore[assignment]
                    if name is None:
                        continue
                    if (
                        spec_layer != self.model.mtp_start_layer_idx
                        and ".layers" not in name
                    ):
                        continue
                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params

    def process_weights_after_loading(self) -> None:
        if self.modelopt_dequantizer is not None:
            self.modelopt_dequantizer.finish()
        for mlp in self.moe_mlp_layers:
            mlp.finalize_mega_moe_weights()
