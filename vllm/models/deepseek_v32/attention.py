# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING, ClassVar, cast

import torch
import torch.nn as nn
from transformers import DeepseekV2Config, DeepseekV3Config

from vllm import ir
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CacheConfig, CUDAGraphMode, ParallelGroup, VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.distributed.parallel_state import get_pcp_group, get_tp_group
from vllm.distributed.request_parallel import MIN_MLA_PREFILL
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.attention.kv_transfer_utils import (
    maybe_transfer_kv_layer,
)
from vllm.model_executor.layers.layernorm import LayerNorm, RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.sparse_attn_indexer import (
    SparseAttnIndexer,
    fuse_indexer_wk_weights_proj,
    init_indexer_wk_weights_proj,
    sparse_attn_indexer,
)
from vllm.model_executor.models.deepseek_v2 import (
    DeepSeekV2FusedQkvAProjLinear,
    DeepseekV32IndexerCache,
    yarn_get_mscale,
)
from vllm.model_executor.models.utils import (
    compute_skip_topk_layers,
    extract_layer_index,
)
from vllm.model_executor.utils import replace_parameter
from vllm.models.common.ops.sequence_parallel import sp_all_gather, sp_shard
from vllm.models.deepseek_v32.common.kernels import (
    fused_norm_rope,
    fused_q,
    query_rms_norm,
)
from vllm.platforms import current_platform
from vllm.v1.attention.ops.pcp import maybe_gather_mla_latent_cache_inputs
from vllm.v1.kv_cache_interface import is_quantized_kv_cache

if TYPE_CHECKING:
    from vllm.model_executor.layers.attention.mla_attention import MLACommonMetadata
    from vllm.v1.attention.backends.mla.index_group import (
        SparseMLAIndexGroupBuilder,
    )


class DeepseekV32Indexer(nn.Module):
    indexer_cache_cls = DeepseekV32IndexerCache
    defer_k_projections: ClassVar[bool] = False

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: DeepseekV2Config | DeepseekV3Config,
        hidden_size: int,
        q_lora_rank: int,
        quant_config: QuantizationConfig | None,
        cache_config: CacheConfig | None,
        topk_indices_buffer: torch.Tensor | None,
        prefix: str = "",
    ):
        super().__init__()
        self.topk_tokens = config.index_topk
        self.n_head = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.rope_dim = config.qk_rope_head_dim
        self.q_lora_rank = q_lora_rank

        self.wq_b = ReplicatedLinear(
            self.q_lora_rank,
            self.head_dim * self.n_head,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wq_b",
        )

        if not self.defer_k_projections:
            init_indexer_wk_weights_proj(self, hidden_size, quant_config, prefix)
        self.k_norm = LayerNorm(self.head_dim, eps=1e-6, dtype=torch.float32)
        self.softmax_scale = self.head_dim**-0.5

        self.scale_fmt = "ue8m0"
        self.quant_block_size = 128
        self.topk_indices_buffer = topk_indices_buffer

        assert cache_config is not None, "DeepSeek V3.2 indexer requires cache_config"
        self.k_cache = type(self).indexer_cache_cls(
            head_dim=self.head_dim + self.head_dim // self.quant_block_size * 4,
            dtype=torch.uint8,
            prefix=f"{prefix}.k_cache",
            cache_config=cache_config,
        )
        self.k_cache.parallel_group = ParallelGroup.INDEXER
        self.max_model_len = vllm_config.model_config.max_model_len
        self.prefix = prefix

        from vllm.v1.attention.backends.mla.indexer import (
            get_max_prefill_buffer_size,
        )

        self.max_total_seq_len = get_max_prefill_buffer_size(vllm_config)
        self.indexer_op = SparseAttnIndexer(
            self.k_cache,
            self.quant_block_size,
            self.scale_fmt,
            self.topk_tokens,
            self.head_dim,
            self.max_model_len,
            self.max_total_seq_len,
            self.topk_indices_buffer,
        )

    def process_weights_after_loading(self) -> None:
        fuse_indexer_wk_weights_proj(self)


def _uses_q_proj_pcp(metadata: "MLACommonMetadata | None") -> bool:
    shardq = getattr(metadata, "shardq", None)
    return shardq is not None and shardq.q_proj_pcp


class DeepseekV32Attention(MLAAttention):
    indexer: "DeepseekV32Indexer | None"
    indexer_cls: "type[DeepseekV32Indexer]" = DeepseekV32Indexer
    supports_pcp_dcp: ClassVar[bool] = True
    supports_sparse_pcp_cudagraph: bool = True
    supports_shardq: ClassVar[bool] = True

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: DeepseekV2Config | DeepseekV3Config,
        prefix: str,
        topk_indices_buffer: torch.Tensor | None = None,
        attn_backend: "type | None" = None,
        index_group_builder: "SparseMLAIndexGroupBuilder | None" = None,
    ) -> None:
        self.rp_size = vllm_config.parallel_config.data_parallel_size
        self.rp_graphs = (
            isinstance(vllm_config.additional_config, dict)
            and vllm_config.additional_config.get("request_parallel") == "mla"
            and not vllm_config.model_config.enforce_eager
        )
        quant_config = vllm_config.quant_config
        cache_config = vllm_config.cache_config

        hidden_size = config.hidden_size
        qk_nope_head_dim = config.qk_nope_head_dim
        qk_rope_head_dim = config.qk_rope_head_dim
        v_head_dim = config.v_head_dim
        q_lora_rank = config.q_lora_rank
        kv_lora_rank = config.kv_lora_rank
        num_heads = config.num_attention_heads

        tp_size = get_tensor_model_parallel_world_size()
        assert num_heads % tp_size == 0
        num_local_heads = num_heads // tp_size
        qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        scaling = qk_head_dim**-0.5
        max_position_embeddings = getattr(config, "max_position_embeddings", 8192)

        # DSA checkpoints may use plain ("default") or yarn-scaled RoPE.
        if config.rope_parameters["rope_type"] != "default":
            config.rope_parameters["rope_type"] = (
                "deepseek_llama_scaling"
                if config.rope_parameters.get("attention_factor") == 1.0
                else "deepseek_yarn"
            )
        if config.rope_parameters["rope_type"] == "deepseek_yarn":
            mscale_all_dim = config.rope_parameters.get("mscale_all_dim", False)
            scaling_factor = config.rope_parameters["factor"]
            mscale = yarn_get_mscale(scaling_factor, float(mscale_all_dim))
            scaling = scaling * mscale * mscale

        layer_id = extract_layer_index(prefix)
        skip_topk_layers = compute_skip_topk_layers(config)
        skip_topk = layer_id in skip_topk_layers

        num_hidden_layers = getattr(config, "num_hidden_layers", None)
        is_mtp_layer = num_hidden_layers is not None and layer_id >= num_hidden_layers

        kv_b_proj = ColumnParallelLinear(
            kv_lora_rank,
            num_heads * (qk_nope_head_dim + v_head_dim),
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_b_proj",
        )
        indexer = None
        if not skip_topk or is_mtp_layer:
            indexer = type(self).indexer_cls(
                vllm_config,
                config,
                hidden_size,
                q_lora_rank,
                quant_config,
                cache_config,
                topk_indices_buffer,
                prefix=f"{prefix}.indexer",
            )

        parallel_config = vllm_config.parallel_config
        super().__init__(
            num_heads=num_local_heads,
            scale=scaling,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            kv_b_proj=kv_b_proj,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            use_sparse=True,
            indexer=indexer,
            topk_indices_buffer=topk_indices_buffer,
            index_group_builder=index_group_builder,
            attn_backend=attn_backend,
            # MTP draft steps reuse each token slot's top-k, which ShardQ's
            # compact per-rank layout would break. Under DCP only indexer layers
            # gather their MLA context, so shared-top-k models keep the DCP path.
            shardq_eligible=self.supports_shardq
            and not is_mtp_layer
            and (
                vllm_config.parallel_config.decode_context_parallel_size == 1
                or not skip_topk_layers
            ),
        )

        self.sequence_parallel_moe = (
            current_platform.is_cuda() and parallel_config.use_sequence_parallel_moe
        )
        self.num_local_heads = num_local_heads
        self.use_q_proj_pcp = (
            get_pcp_group(ParallelGroup.Q_PROJ).world_size > 1 and self.use_shardq
        )
        if indexer is not None:
            indexer.k_cache.use_q_proj_pcp = self.use_q_proj_pcp
        self.qk_head_dim = qk_head_dim
        self.indexer = indexer
        self.topk_indices_buffer = topk_indices_buffer

        self.skip_topk = False
        enable_short_prefill_scoring_skip = (
            not is_mtp_layer
            and not skip_topk
            and not self.use_pcp
            and current_platform.is_cuda_alike()
            and self.supports_dense_mha_prefill
        )
        self._dense_mha_metadata_layer_name = (
            self.layer_name if enable_short_prefill_scoring_skip else ""
        )

        fp8_attention = is_quantized_kv_cache(self.kv_cache_dtype)
        self._fp8_query = fp8_attention and self.impl.supports_quant_query_input
        self._fp8_kv_needs_view = fp8_attention and not self.kv_cache_dtype.endswith(
            "_ds_mla"
        )

        self._index_rope_interleave = getattr(config, "indexer_rope_interleave", False)

        # Remaining MLA projections (registered on this module).
        self.fused_qkv_a_proj = DeepSeekV2FusedQkvAProjLinear(
            hidden_size,
            [q_lora_rank, kv_lora_rank + qk_rope_head_dim],
            quant_config=quant_config,
            prefix=f"{prefix}.fused_qkv_a_proj",
        )
        self.q_a_layernorm = RMSNorm(q_lora_rank, eps=config.rms_norm_eps)
        q_group = get_tp_group(ParallelGroup.Q_PROJ)
        self.dcp_q_replicate = q_group.world_size < tp_size
        if self.dcp_q_replicate and not current_platform.is_cuda():
            raise ValueError("-tp.q_proj requires CUDA for this model.")
        self.q_b_proj = ColumnParallelLinear(
            q_lora_rank,
            num_heads * qk_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_b_proj",
            disable_tp=self.use_q_proj_pcp,
            tp_rank=q_group.rank_in_group,
            tp_size=q_group.world_size,
        )
        self.kv_a_layernorm = RMSNorm(kv_lora_rank, eps=config.rms_norm_eps)

        self.o_proj = RowParallelLinear(
            num_heads * v_head_dim,
            hidden_size,
            bias=False,
            reduce_results=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        self.rotary_emb = get_rope(
            qk_rope_head_dim,
            max_position=max_position_embeddings,
            rope_parameters=config.rope_parameters,
            is_neox_style=False,
        )
        # Lightning indexer uses its own RoPE; interleave maps to non-NeoX.
        self.indexer_rope_emb = get_rope(
            qk_rope_head_dim,
            max_position=max_position_embeddings,
            rope_parameters=config.rope_parameters,
            is_neox_style=not getattr(config, "indexer_rope_interleave", False),
        )

    def _should_prepare_mqa_query(
        self,
        attn_metadata: "MLACommonMetadata | None",
        cudagraph_runtime_mode: CUDAGraphMode,
    ) -> bool:
        return (
            attn_metadata is None
            or not self._use_sparse_mha(attn_metadata)
            or cudagraph_runtime_mode == CUDAGraphMode.FULL
            or torch.cuda.is_current_stream_capturing()
        )

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        if self.use_q_proj_pcp:
            replace_parameter(
                self,
                "W_UK_T_sp",
                get_tp_group().all_gather(self.W_UK_T.contiguous(), dim=0),
            )
        # `finalize_model_weights` skips the children of a layer with a quant
        # method (here a KV-cache one, e.g. ModelOpt), so fuse the indexer here
        if self.indexer is not None:
            self.indexer.process_weights_after_loading()

    def forward(  # type: ignore[override]
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward_with_layout(positions, hidden_states, None)

    def forward_with_layout(
        self, positions: torch.Tensor, hidden_states: torch.Tensor, request_plan
    ) -> torch.Tensor:
        layer_attn_metadata, _, _, mla_slot = get_attention_context(self.layer_name)
        q_proj_pcp = _uses_q_proj_pcp(layer_attn_metadata)
        cache_positions, rope_cache, indexer_rope_cache = self._get_rope_inputs(
            positions
        )
        full_num_tokens = cache_positions.shape[0]
        rope_positions = cache_positions
        if request_plan is not None:
            cache_positions = request_plan.owner_positions
        if q_proj_pcp:
            rope_positions = sp_shard(cache_positions)
            positions = rope_positions
            if hidden_states.shape[0] == full_num_tokens:
                hidden_states = sp_shard(hidden_states)
        # Captured: A-projections (+ indexer A-GEMM on indexer layers).
        qkv_lora = self.fused_qkv_a_proj(hidden_states)[0]
        if self.indexer is not None and not self.skip_topk:
            kw = self.indexer.wk_weights_proj(hidden_states)[0]
        else:
            kw = None

        # SP-MoE also shards one-token batches, whose row counts are equal.
        if not q_proj_pcp and (
            self.sequence_parallel_moe or hidden_states.shape[0] < full_num_tokens
        ):
            # Gather the smaller replicated projections, keeping TP weights intact.
            projected = qkv_lora if kw is None else torch.cat((qkv_lora, kw), dim=-1)
            projected = sp_all_gather(projected.contiguous())[:full_num_tokens]
            if kw is None:
                qkv_lora = projected
            else:
                qkv_lora, kw = projected.split(
                    [qkv_lora.shape[-1], kw.shape[-1]], dim=-1
                )

        q_c, kv_c, k_pe = qkv_lora.split(
            [self.q_lora_rank, self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        if kw is not None:
            assert self.indexer is not None
            index_k = kw[:, : self.indexer.head_dim]
            index_weights = kw[:, self.indexer.head_dim :]
        else:
            index_k = None
            index_weights = None

        if q_proj_pcp or request_plan is not None:
            # Gather compact projection outputs, then use the original fused
            # normalization/RoPE/cache writer on every rank. Keeping its FP32
            # intermediates in registers avoids an extra rounding before FP8.
            cache_parts = [kv_c, k_pe]
            if index_k is not None:
                cache_parts.append(index_k)
            widths = [part.shape[-1] for part in cache_parts]
            packed = torch.cat(cache_parts, dim=-1)
            gathered = (
                request_plan.restore(packed)
                if request_plan is not None
                else sp_all_gather(packed)[:full_num_tokens]
            )
            cache_parts = list(gathered.split(widths, dim=-1))
            kv_c, k_pe = cache_parts[:2]
            index_k = cache_parts[2] if index_k is not None else None

        num_tokens = full_num_tokens if q_proj_pcp else qkv_lora.shape[0]
        output = torch.empty(
            (num_tokens, self.num_local_heads * self.v_head_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        forward_context = get_forward_context()
        slot_mapping = forward_context.slot_mapping
        assert isinstance(slot_mapping, dict)
        indexer_slot = (
            slot_mapping.get(self.indexer.k_cache.prefix)
            if self.indexer is not None
            else None
        )
        hisparse_cache = self.hisparse_cache
        self.impl.prepare_for_batch(layer_attn_metadata)

        prepare_mqa_query = q_proj_pcp or self._should_prepare_mqa_query(
            layer_attn_metadata, forward_context.cudagraph_runtime_mode
        )
        if self.indexer is not None and not self.skip_topk:
            has_indexer = True
            indexer_k_norm_w = self.indexer.k_norm.weight
            indexer_k_norm_bias = self.indexer.k_norm.bias
            indexer_k_norm_eps = self.indexer.k_norm.eps
            indexer_k_rope_cos_sin_cache = indexer_rope_cache
            indexer_cache_shuffled = self.indexer.k_cache.uses_shuffled_layout
            indexer_k_cache = None if self.use_pcp else self.indexer.k_cache.kv_cache
            index_k_out = torch.empty_like(index_k) if self.use_pcp else None
            indexer_softmax_scale = self.indexer.softmax_scale
            indexer_n_head_scale = self.indexer.n_head**-0.5
        else:
            has_indexer = False
            indexer_k_norm_w = None
            indexer_k_norm_bias = None
            indexer_k_norm_eps = 1e-6
            indexer_k_rope_cos_sin_cache = None
            indexer_k_cache = None
            indexer_cache_shuffled = False
            index_k_out = None
            indexer_softmax_scale = 0.0
            indexer_n_head_scale = 0.0

        if forward_context.attn_metadata is None or self.use_pcp:
            mla_kv_cache = None
            mla_k_scale = None
            indexer_k_cache = None
            mla_slot = None
            indexer_slot = None
        else:
            mla_kv_cache = None if hisparse_cache is not None else self.kv_cache
            mla_k_scale = self._k_scale

        kv_c_out = torch.empty_like(kv_c)
        k_pe_out = torch.empty_like(k_pe)
        physical_q = q_c
        graph_layout = (
            self.rp_graphs
            # A graph this small cannot hold even one eligible prefill
            # across all ranks. Keep its cache writer inside the graph.
            and full_num_tokens * self.rp_size >= MIN_MLA_PREFILL
            and forward_context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE
        )
        norm_rope = self._write_graph_cache if graph_layout else fused_norm_rope
        q_c = norm_rope(
            cache_positions,
            q_c if request_plan is None else q_c[:0],
            self.q_a_layernorm.weight,
            self.q_a_layernorm.variance_epsilon,
            kv_c,
            self.kv_a_layernorm.weight,
            self.kv_a_layernorm.variance_epsilon,
            k_pe,
            rope_cache,
            index_k,
            indexer_k_norm_w,
            indexer_k_norm_bias,
            indexer_k_norm_eps,
            indexer_k_rope_cos_sin_cache,
            self.impl.topk_indices_buffer,  # type: ignore[attr-defined]
            slot_mapping=mla_slot,
            indexer_slot_mapping=indexer_slot,
            indexer_k_cache=indexer_k_cache,
            indexer_cache_shuffled=indexer_cache_shuffled,
            mla_kv_cache=mla_kv_cache,
            mla_kv_cache_dtype=self.kv_cache_dtype,
            mla_k_scale=mla_k_scale,
            skip_scale=self._k_scale_float == 1.0,
            has_indexer=has_indexer,
            index_rope_interleave=self._index_rope_interleave,
            kv_c_out=kv_c_out,
            k_pe_out=k_pe_out,
            index_k_out=index_k_out,
        )

        if request_plan is not None or graph_layout:
            q_c = query_rms_norm(
                physical_q,
                self.q_a_layernorm.weight,
                self.q_a_layernorm.variance_epsilon,
            )

        if hisparse_cache is not None and mla_slot is not None:
            self.update_kv_cache(
                kv_c_out,
                k_pe_out,
                self.kv_cache,
                mla_slot,
                layer_attn_metadata,
                self.kv_cache_dtype,
                self._k_scale,
            )

        q = self.q_b_proj(q_c)[0].unflatten(-1, (-1, self.qk_head_dim))
        weight = self.W_UK_T_sp if q_proj_pcp else self.W_UK_T
        if self.dcp_q_replicate:
            # The prefill token exchange only takes this TP rank's heads.
            if getattr(layer_attn_metadata, "shardq", None) is not None:
                q = self._local_query_heads(q)
            else:
                weight = self.W_UK_T_dcp_qrep
        if self.use_q_proj_pcp and not q_proj_pcp:
            start = get_tp_group().rank_in_group * self.num_local_heads
            q = q[:, start : start + self.num_local_heads]
        q_nope, q_pe = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        if prepare_mqa_query:
            ql_nope = torch.bmm(q_nope.transpose(0, 1), weight).transpose(0, 1)
        else:
            ql_nope = q_nope

        if self.indexer is not None and not self.skip_topk:
            index_q = self.indexer.wq_b(q_c)[0]
            index_q = index_q.view(-1, self.indexer.n_head, self.indexer.head_dim)
        else:
            index_q = None

        index_q_fp8, index_weights_out, mqa_q = fused_q(
            rope_positions,
            q_pe,
            rope_cache,
            index_q,
            indexer_rope_cache if has_indexer else None,
            ql_nope,
            self._q_scale,
            index_weights,
            indexer_softmax_scale,
            indexer_n_head_scale,
            has_indexer=has_indexer,
            index_rope_interleave=self._index_rope_interleave,
            quantize_mqa=self._fp8_query and prepare_mqa_query,
        )

        # Replay the value projection in the next graph segment. Attention
        # fills this stable buffer during the dynamic sparse attention break.
        value_input = (
            output.new_empty((num_tokens, self.num_local_heads, self.kv_lora_rank))
            if graph_layout and not getattr(self.impl, "use_prims_ts", False)
            else None
        )
        self._sparse_indexer_and_attn(
            positions,
            q_c,
            q_nope,
            q_pe,
            index_q_fp8,
            index_k_out,
            index_weights_out,
            kv_c_out,
            k_pe_out,
            ql_nope,
            mqa_q,
            output,
            self.layer_name,
            *(
                (request_plan, value_input)
                if request_plan is not None or graph_layout
                else ()
            ),
        )
        if value_input is not None:
            projected = output.view(num_tokens, self.num_local_heads, self.v_head_dim)
            torch.bmm(
                value_input.transpose(0, 1),
                self.W_UV,
                out=projected.transpose(0, 1),
            )
        return self.o_proj(output)[0]

    def _get_rope_inputs(
        self, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            positions,
            self.rotary_emb.cos_sin_cache,
            self.indexer_rope_emb.cos_sin_cache,
        )

    @eager_break_during_capture
    def _write_graph_cache(
        self,
        positions,
        q,
        q_weight,
        q_eps,
        kv,
        kv_weight,
        kv_eps,
        rope,
        cos_sin,
        index_k,
        *args,
        **kwargs,
    ):
        # The capture bucket describes queries, but the owner can have far
        # more cache rows. Resolve the layout and slots anew on every replay.
        ctx = get_forward_context()
        layout = ctx.additional_kwargs.get("request_layout")
        if layout is not None:
            positions = layout.owner_positions
            rows = len(layout.positions)
            parts = [kv, rope]
            if index_k is not None:
                parts.append(index_k)
            packed = torch.cat([part[:rows] for part in parts], dim=-1)
            restored = layout.restore(packed)
            if not len(positions):
                # All local queries are borrowed. Their owners insert KV.
                return
            kv, rope, *keys = restored.split([part.size(-1) for part in parts], dim=-1)
            index_k = keys[0] if keys else None
            assert isinstance(ctx.slot_mapping, dict)
            kwargs["slot_mapping"] = ctx.slot_mapping[self.layer_name]
            if index_k is not None:
                assert self.indexer is not None
                kwargs["indexer_slot_mapping"] = ctx.slot_mapping.get(
                    self.indexer.k_cache.prefix
                )
        # Only the cache writes escape this break. Query normalization and
        # the B projections use the graph's physical layout.
        kwargs["kv_c_out"] = torch.empty_like(kv)
        kwargs["k_pe_out"] = torch.empty_like(rope)
        fused_norm_rope(
            positions,
            q[:0],
            q_weight,
            q_eps,
            kv,
            kv_weight,
            kv_eps,
            rope,
            cos_sin,
            index_k,
            *args,
            **kwargs,
        )

    @eager_break_during_capture
    @maybe_transfer_kv_layer
    def _sparse_indexer_and_attn(
        self,
        positions: torch.Tensor,
        q_c: torch.Tensor,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        index_q_fp8: torch.Tensor | None,
        index_k: torch.Tensor | None,
        index_weights_out: torch.Tensor | None,
        kv_c: torch.Tensor | None,
        k_pe: torch.Tensor | None,
        ql_nope: torch.Tensor,
        mqa_q: torch.Tensor,
        output: torch.Tensor,
        layer_name: str,
        request_plan=None,
        value_input=None,
    ) -> None:
        if self.rp_graphs and request_plan is None:
            request_plan = get_forward_context().additional_kwargs.get("request_layout")
            if request_plan is not None:
                rows = len(request_plan.positions)
                mqa_q = mqa_q[:rows]
                if index_q_fp8 is not None:
                    index_q_fp8 = index_q_fp8[:rows]
        if self.indexer is not None and not self.skip_topk:
            assert index_q_fp8 is not None
            assert index_weights_out is not None
            if self.use_pcp:
                assert index_k is not None
            if request_plan is not None:
                request_plan.index(self, q_c, index_q_fp8, index_weights_out)
            else:
                sparse_attn_indexer(
                    q_c,
                    self.indexer.k_cache.prefix,
                    self.indexer.k_cache.kv_cache,
                    index_q_fp8,
                    None,
                    index_k,
                    index_weights_out,
                    self.indexer.quant_block_size,
                    self.indexer.scale_fmt,
                    self.indexer.topk_tokens,
                    self.indexer.head_dim,
                    self.indexer.max_model_len,
                    self.indexer.max_total_seq_len,
                    self.impl.topk_indices_buffer,  # type: ignore[attr-defined]
                    skip_k_cache_insert=not self.use_pcp,
                    use_pcp=self.use_pcp,
                    pcp_shard_decode_requests=self.pcp_shard_decode_requests,
                    dense_mha_metadata_layer_name=self._dense_mha_metadata_layer_name,
                    dcp_rank=self.indexer.indexer_op.dcp_rank,
                    dcp_world_size=self.indexer.indexer_op.dcp_world_size,
                    cp_kv_cache_interleave_size=(
                        self._vllm_config.parallel_config.cp_kv_cache_interleave_size
                    ),
                    skip_topk_buffer_clear=True,
                    topk_backend=self.indexer.indexer_op.topk_backend,
                    logits_dtype=self.indexer.indexer_op.logits_dtype,
                )
        self.impl.record_logical_topk_ready()  # type: ignore[attr-defined]

        attn_metadata, _, kv_cache, layer_slot_mapping = get_attention_context(
            layer_name
        )
        if attn_metadata is None:
            self.reserve_profile_memory(output)
            (output if value_input is None else value_input).zero_()
            return
        attn_metadata = cast("MLACommonMetadata", attn_metadata)
        q_proj_pcp = _uses_q_proj_pcp(attn_metadata)
        self.impl.prepare_for_batch(attn_metadata)

        if self.use_pcp:
            assert kv_c is not None and k_pe is not None
            kv_for_cache, kpe_for_cache, cache_slot_mapping = (
                maybe_gather_mla_latent_cache_inputs(
                    kv_c,
                    k_pe.unsqueeze(1),
                    layer_slot_mapping,
                    attn_metadata.num_decode_tokens,
                    attn_metadata.pcp_partitioned,
                    pcp_shard_decode_requests=self.pcp_shard_decode_requests,
                )
            )
            self.impl.do_kv_cache_update(  # type: ignore[attr-defined]
                kv_for_cache,
                kpe_for_cache,
                kv_cache,
                cache_slot_mapping,
                self.kv_cache_dtype,
                self._k_scale,
                self._k_scale_float == 1.0
                and self.kv_cache_dtype in ("fp8", "fp8_e4m3", "fp8_e5m2"),
            )

        num_actual = attn_metadata.num_actual_tokens  # type: ignore[attr-defined]
        if num_actual == 0:
            (output if value_input is None else value_input).zero_()
            return

        if not q_proj_pcp and self._use_sparse_mha(attn_metadata):
            assert kv_c is not None and k_pe is not None
            mha_q_pe = (
                ir.ops.rotary_embedding_query_only(
                    positions,
                    q_pe,
                    q_pe.shape[-1],
                    self.rotary_emb.cos_sin_cache,
                    False,
                )
                if mqa_q.dtype != q_pe.dtype
                else mqa_q
            )
            self.forward_impl(
                torch.cat((q_nope, mha_q_pe), dim=-1),
                kv_c,
                k_pe.unsqueeze(1),
                kv_cache,
                attn_metadata,
                output,
            )
            return

        if self._fp8_kv_needs_view:
            kv_cache = kv_cache.view(current_platform.fp8_dtype())
        if request_plan is not None:
            attn_out = request_plan.attend(
                self, mqa_q, kv_cache, attn_metadata, value_input
            )
            rows = mqa_q.shape[0]
            if value_input is not None:
                value_input[rows:].zero_()
            else:
                if rows:
                    assert attn_out is not None
                    self._v_up_proj(attn_out, output[:rows])
                output[rows:].zero_()
            return

        if value_input is not None:
            # Unsharded replay in an RP bucket still projects V in the graph.
            attn_out, _ = self.impl.forward_mqa(
                mqa_q[:num_actual], kv_cache, attn_metadata, self
            )
            value_input[:num_actual].copy_(attn_out.view_as(value_input[:num_actual]))
            value_input[num_actual:].zero_()
            return

        num_query_tokens = num_actual
        if q_proj_pcp:
            assert attn_metadata.shardq is not None
            num_query_tokens = len(attn_metadata.shardq.local_token_ids)
        if self.dcp_q_replicate and attn_metadata.shardq is not None:
            # A captured projection holds the DCP group's heads for every batch.
            ql_nope = self._local_query_heads(ql_nope)
            mqa_q = self._local_query_heads(mqa_q)
        q = mqa_q[:num_query_tokens]
        self._forward_mqa(
            q if self._fp8_query else (ql_nope[:num_query_tokens], q),
            kv_cache,
            attn_metadata,
            output[:num_actual],
            kv_c=kv_c,
            k_pe=k_pe,
        )
        if self.use_pcp and num_actual < output.shape[0]:
            output[num_actual:].zero_()
