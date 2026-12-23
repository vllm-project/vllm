# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING, ClassVar, cast

import torch
import torch.nn as nn
from transformers import DeepseekV2Config, DeepseekV3Config

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CacheConfig, CompilationMode, CUDAGraphMode, VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.distributed.parallel_state import get_tp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.attention.kv_transfer_utils import (
    maybe_transfer_kv_layer,
)
from vllm.model_executor.layers.layernorm import LayerNorm, RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    DCPGroupColumnParallelLinear,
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
    get_mla_q_proj_cls,
    yarn_get_mscale,
)
from vllm.model_executor.models.utils import (
    compute_skip_topk_layers,
    extract_layer_index,
)
from vllm.model_executor.utils import replace_parameter
from vllm.models.common.ops.sequence_parallel import sp_all_gather, sp_shard
from vllm.models.deepseek_v32.common.kernels import fused_norm_rope, fused_q
from vllm.platforms import current_platform
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.ops.pcp import (
    finalize_mla_pcp_decode,
    maybe_gather_mla_latent_cache_inputs,
)
from vllm.v1.attention.ops.shardq import shard_q, unshard_out
from vllm.v1.kv_cache_interface import is_quantized_kv_cache

if TYPE_CHECKING:
    from vllm.model_executor.layers.attention.mla_attention import MLACommonMetadata
    from vllm.v1.attention.backends.mla.index_group import (
        SparseMLAIndexGroupBuilder,
    )


class DeepseekV32Indexer(nn.Module):
    indexer_cache_cls = DeepseekV32IndexerCache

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

        # wk + weights_proj run as one BF16 GEMM (wk_weights_proj)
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


class DeepseekV32Attention(MLAAttention):
    indexer: "DeepseekV32Indexer | None"
    indexer_cls: "type[DeepseekV32Indexer]" = DeepseekV32Indexer
    supports_pcp_dcp: ClassVar[bool] = True
    supports_sparse_pcp_cudagraph: bool = True

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: DeepseekV2Config | DeepseekV3Config,
        prefix: str,
        topk_indices_buffer: torch.Tensor | None = None,
        attn_backend: "type | None" = None,
        index_group_builder: "SparseMLAIndexGroupBuilder | None" = None,
    ) -> None:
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
            shardq_eligible=not is_mtp_layer
            and (
                vllm_config.parallel_config.decode_context_parallel_size == 1
                or not skip_topk_layers
            ),
        )

        self.sequence_parallel_moe = (
            current_platform.is_cuda() and parallel_config.use_sequence_parallel_moe
        )
        self.num_local_heads = num_local_heads
        self.use_sp_shardq = (
            self.use_shardq
            and vllm_config.attention_config.sparse_mla_shard_q_mode == "fuse_sp"
            and self.sequence_parallel_moe
            and parallel_config.pipeline_parallel_size == 1
            and parallel_config.decode_context_parallel_size == 1
            and vllm_config.attention_config.hisparse_config is None
            and vllm_config.compilation_config.mode == CompilationMode.NONE
        )
        if indexer is not None:
            indexer.k_cache.use_sp_shardq = self.use_sp_shardq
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
        q_proj_cls = get_mla_q_proj_cls(parallel_config, cuda_only=True)
        self.q_b_proj = q_proj_cls(
            q_lora_rank,
            num_heads * qk_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_b_proj",
            disable_tp=self.use_sp_shardq,
        )
        self.dcp_q_replicate = getattr(self.q_b_proj, "qrep_active", False)
        self.num_query_heads = self.q_b_proj.output_size_per_partition // qk_head_dim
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

    def uses_fused_sp_shardq(self) -> bool:
        if not self.use_sp_shardq or torch.compiler.is_compiling():
            return False
        metadata, _, _, _ = get_attention_context(self.layer_name)
        shardq = getattr(metadata, "shardq", None)
        return shardq is not None and shardq.sequence_parallel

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
        if self.use_sp_shardq:
            replace_parameter(
                self,
                "W_UK_T_sp",
                get_tp_group().all_gather(self.W_UK_T.contiguous(), dim=0),
            )
        # `finalize_model_weights` skips the children of a layer with a quant
        # method (here a KV-cache one, e.g. ModelOpt), so fuse the indexer here
        if self.indexer is not None:
            self.indexer.process_weights_after_loading()

    def _run_fused_norm_rope(
        self,
        cache_positions: torch.Tensor,
        q_c: torch.Tensor,
        kv_c: torch.Tensor,
        k_pe: torch.Tensor,
        index_k: torch.Tensor | None,
        q_c_out: torch.Tensor,
        kv_c_out: torch.Tensor,
        k_pe_out: torch.Tensor,
        index_k_out: torch.Tensor | None,
    ) -> "MLACommonMetadata | None":
        forward_context = get_forward_context()
        slot_mapping = forward_context.slot_mapping
        assert isinstance(slot_mapping, dict)
        mla_slot = slot_mapping.get(self.layer_name)
        indexer_slot = (
            slot_mapping.get(self.indexer.k_cache.prefix)
            if self.indexer is not None
            else None
        )
        hisparse_cache = self.hisparse_cache
        layer_attn_metadata, _, _, _ = get_attention_context(self.layer_name)
        self.impl.prepare_for_batch(layer_attn_metadata)

        if self.indexer is not None and not self.skip_topk:
            has_indexer = True
            indexer_k_norm_w = self.indexer.k_norm.weight
            indexer_k_norm_bias = self.indexer.k_norm.bias
            indexer_k_norm_eps = self.indexer.k_norm.eps
            indexer_k_rope_cos_sin_cache = self.indexer_rope_emb.cos_sin_cache
            indexer_cache_shuffled = self.indexer.k_cache.uses_shuffled_layout
            indexer_k_cache = None if self.use_pcp else self.indexer.k_cache.kv_cache
        else:
            has_indexer = False
            indexer_k_norm_w = None
            indexer_k_norm_bias = None
            indexer_k_norm_eps = 1e-6
            indexer_k_rope_cos_sin_cache = None
            indexer_k_cache = None
            indexer_cache_shuffled = False

        if forward_context.attn_metadata is None or self.use_pcp:
            mla_kv_cache = None
            mla_k_scale = None
            indexer_k_cache = None
            mla_slot = None
            indexer_slot = None
        else:
            mla_kv_cache = None if hisparse_cache is not None else self.kv_cache
            mla_k_scale = self._k_scale

        fused_norm_rope(
            cache_positions,
            q_c,
            self.q_a_layernorm.weight,
            self.q_a_layernorm.variance_epsilon,
            kv_c,
            self.kv_a_layernorm.weight,
            self.kv_a_layernorm.variance_epsilon,
            k_pe,
            self.rotary_emb.cos_sin_cache,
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
            q_c_out=q_c_out,
            kv_c_out=kv_c_out,
            k_pe_out=k_pe_out,
            index_k_out=index_k_out,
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
        return layer_attn_metadata

    def forward(  # type: ignore[override]
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        sequence_parallel = self.uses_fused_sp_shardq()
        full_num_tokens = positions.shape[0]
        cache_positions = positions
        if sequence_parallel:
            positions = sp_shard(positions)
        # Captured: A-projections (+ indexer A-GEMM on indexer layers).
        qkv_lora = self.fused_qkv_a_proj(hidden_states)[0]
        if self.indexer is not None and not self.skip_topk:
            kw = self.indexer.wk_weights_proj(hidden_states)[0]
        else:
            kw = None

        # SP-MoE also shards one-token batches, whose row counts are equal.
        if not sequence_parallel and (
            self.sequence_parallel_moe
            or (
                not torch.compiler.is_compiling()
                and hidden_states.shape[0] < full_num_tokens
            )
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

        if sequence_parallel:
            # Gather compact projection outputs, then use the original fused
            # normalization/RoPE/cache writer on every rank. Keeping its FP32
            # intermediates in registers avoids an extra rounding before FP8.
            cache_parts = [kv_c, k_pe]
            if index_k is not None:
                cache_parts.append(index_k)
            widths = [part.shape[-1] for part in cache_parts]
            gathered = sp_all_gather(torch.cat(cache_parts, dim=-1))[:full_num_tokens]
            cache_parts = list(gathered.split(widths, dim=-1))
            kv_c, k_pe = cache_parts[:2]
            index_k = cache_parts[2] if index_k is not None else None

        num_tokens = full_num_tokens if sequence_parallel else qkv_lora.shape[0]
        output = torch.empty(
            (num_tokens, self.num_local_heads * self.v_head_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        if self.indexer is not None and not self.skip_topk:
            has_indexer = True
            index_k_out = torch.empty_like(index_k) if self.use_pcp else None
            indexer_softmax_scale = self.indexer.softmax_scale
            indexer_n_head_scale = self.indexer.n_head**-0.5
        else:
            has_indexer = False
            index_k_out = None
            indexer_softmax_scale = 0.0
            indexer_n_head_scale = 0.0

        # empty_like's default would keep a one-token column slice's row stride;
        # the low-latency GEMM tables behind q_b_proj and wq_b only take packed rows.
        q_c_out = torch.empty_like(q_c, memory_format=torch.contiguous_format)
        kv_c_out = torch.empty_like(kv_c)
        k_pe_out = torch.empty_like(k_pe)
        if torch.compiler.is_compiling():
            kv_cache_dummy_dep: torch.Tensor | None = (
                torch.ops.vllm.deepseek_v32_fused_norm_rope(
                    cache_positions,
                    q_c,
                    kv_c,
                    k_pe,
                    index_k,
                    q_c_out,
                    kv_c_out,
                    k_pe_out,
                    index_k_out,
                    _encode_layer_name(self.layer_name),
                )
            )
            # Keep a single static shape for ql_nope/mqa_q across warmup,
            # decode, and prefill; _sparse_indexer_and_attn still handles dense
            # MHA prefill using q_nope/q_pe when needed.
            layer_attn_metadata = None
            prepare_mqa_query = True
        else:
            kv_cache_dummy_dep = None
            layer_attn_metadata = self._run_fused_norm_rope(
                cache_positions,
                q_c,
                kv_c,
                k_pe,
                index_k,
                q_c_out,
                kv_c_out,
                k_pe_out,
                index_k_out,
            )
            prepare_mqa_query = sequence_parallel or self._should_prepare_mqa_query(
                layer_attn_metadata, get_forward_context().cudagraph_runtime_mode
            )

        q = self.q_b_proj(q_c_out)[0].view(-1, self.num_query_heads, self.qk_head_dim)
        weight = self.W_UK_T_sp if sequence_parallel else self.W_UK_T
        if self.dcp_q_replicate:
            assert not torch.compiler.is_compiling(), (
                "DCP query replication is not supported under torch.compile"
            )
            shardq = getattr(layer_attn_metadata, "shardq", None)
            if shardq is not None and shardq.gathered_context is not None:
                assert isinstance(self.q_b_proj, DCPGroupColumnParallelLinear)
                q = self.q_b_proj._local_view(q)
            else:
                weight = self.W_UK_T_dcp_qrep
                assert weight is not None
        if self.use_sp_shardq and not sequence_parallel:
            start = get_tp_group().rank_in_group * self.num_local_heads
            q = q[:, start : start + self.num_local_heads]
        q_nope, q_pe = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        if prepare_mqa_query:
            ql_nope = torch.bmm(q_nope.transpose(0, 1), weight).transpose(0, 1)
        else:
            ql_nope = q_nope

        if self.indexer is not None and not self.skip_topk:
            index_q = self.indexer.wq_b(q_c_out)[0]
            index_q = index_q.view(-1, self.indexer.n_head, self.indexer.head_dim)
        else:
            index_q = None

        index_q_fp8, index_weights_out, mqa_q = fused_q(
            positions,
            q_pe,
            self.rotary_emb.cos_sin_cache,
            index_q,
            self.indexer_rope_emb.cos_sin_cache if has_indexer else None,
            ql_nope,
            self._q_scale,
            index_weights,
            indexer_softmax_scale,
            indexer_n_head_scale,
            has_indexer=has_indexer,
            index_rope_interleave=self._index_rope_interleave,
            quantize_mqa=self._fp8_query and prepare_mqa_query,
        )

        if torch.compiler.is_compiling():
            torch.ops.vllm.deepseek_v32_sparse_indexer_and_attn(
                positions,
                q_c_out,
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
                _encode_layer_name(self.layer_name),
                kv_cache_dummy_dep,
            )
        else:
            self._sparse_indexer_and_attn(
                positions,
                q_c_out,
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
            )
        return self.o_proj(output)[0]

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
    ) -> None:
        attn_metadata, _, kv_cache, layer_slot_mapping = get_attention_context(
            self.layer_name
        )
        shardq = getattr(attn_metadata, "shardq", None)
        sequence_parallel = shardq is not None and shardq.sequence_parallel
        if self.indexer is not None and not self.skip_topk:
            assert index_q_fp8 is not None
            assert index_weights_out is not None
            if self.use_pcp:
                assert index_k is not None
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
                dcp_rank=(
                    self.dcp_manager.group.rank_in_group
                    if self.dcp_manager is not None
                    else 0
                ),
                dcp_world_size=(
                    self._vllm_config.parallel_config.decode_context_parallel_size
                ),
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
            output.zero_()
            return
        attn_metadata = cast("MLACommonMetadata", attn_metadata)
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
            output.zero_()
            return

        if not sequence_parallel and self._use_sparse_mha(attn_metadata):
            assert kv_c is not None and k_pe is not None
            mha_q_pe = (
                self.rotary_emb(positions, q_pe)[0]
                if mqa_q.dtype != q_pe.dtype
                else mqa_q
            )
            mha_q = torch.cat((q_nope, mha_q_pe), dim=-1)
            if self.dcp_q_replicate and mha_q.shape[1] != self.num_local_heads:
                assert isinstance(self.q_b_proj, DCPGroupColumnParallelLinear)
                mha_q = self.q_b_proj._local_view(mha_q)
            self.forward_impl(
                mha_q,
                kv_c,
                k_pe.unsqueeze(1),
                kv_cache,
                attn_metadata,
                output,
            )
            return

        if self._fp8_kv_needs_view:
            kv_cache = kv_cache.view(current_platform.fp8_dtype())
        num_query_tokens = (
            shardq.num_tokens_per_rank[get_tp_group().rank_in_group]
            if sequence_parallel and shardq is not None
            else num_actual
        )
        if self._fp8_query:
            # FlashInfer sparse: single packed fp8 query.
            mqa_q_arg: torch.Tensor | tuple[torch.Tensor, torch.Tensor] = mqa_q[
                :num_query_tokens
            ]
        else:
            mqa_q_arg = (ql_nope[:num_query_tokens], mqa_q[:num_query_tokens])

        gathered_context = None if shardq is None else shardq.gathered_context
        if gathered_context is not None:
            # A DCP ShardQ step's prefill tokens attend a gathered copy of
            # their context, which still lacks the step's new tokens; every
            # rank writes all of them.
            assert kv_c is not None and k_pe is not None
            num_dcp_decode_tokens = gathered_context.num_decode_tokens
            self.impl.do_kv_cache_update(  # type: ignore[attr-defined]
                kv_c[num_dcp_decode_tokens:],
                k_pe[num_dcp_decode_tokens:],
                gathered_context.mla_view(kv_cache),
                gathered_context.slot_mapping,
                self.kv_cache_dtype,
                self._k_scale,
            )
        attn_out = self._forward_sparse_mqa(mqa_q_arg, kv_cache, attn_metadata)

        # NOTE(woosuk): While the below does not need to be in the eager region,
        # we put it here to avoid copying the attention output. Move this back to the
        # captured region once forward_mqa supports `out` argument.
        x = attn_out.view(
            num_actual, self.num_local_heads, self.kv_lora_rank
        ).transpose(0, 1)
        out = (
            output[:num_actual]
            .view(num_actual, self.num_local_heads, self.v_head_dim)
            .transpose(0, 1)
        )
        torch.bmm(x, self.W_UV, out=out)
        if self.use_pcp and num_actual < output.shape[0]:
            output[num_actual:].zero_()

    def _forward_sparse_mqa(
        self,
        mqa_q_arg: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_cache: torch.Tensor,
        attn_metadata: "MLACommonMetadata",
    ) -> torch.Tensor:
        """Run sparse MQA, merging the context-parallel partial outputs."""
        shardq = attn_metadata.shardq
        sequence_parallel = shardq is not None and shardq.sequence_parallel
        gathered_context = None if shardq is None else shardq.gathered_context
        mqa_metadata = attn_metadata
        mqa_kv_cache = kv_cache
        if self.use_pcp and self.impl.dcp_world_size > self.impl.pcp_world_size:
            if isinstance(mqa_q_arg, tuple):
                mqa_q_arg = torch.cat(mqa_q_arg, dim=-1)
            mqa_q_arg = get_tp_group().all_gather(mqa_q_arg, dim=1)
        elif not self.use_pcp and self.impl.dcp_world_size > 1:
            # A DCP ShardQ step exchanges the local heads' query (shard_q)
            # instead of gathering it.
            if gathered_context is None:
                if isinstance(mqa_q_arg, tuple):
                    mqa_q_arg = torch.cat(mqa_q_arg, dim=-1)
                if not self.dcp_q_replicate:
                    assert self.dcp_manager is not None
                    assert self.dcp_manager.query_gather is not None
                    mqa_q_arg = self.dcp_manager.query_gather(mqa_q_arg)
        if shardq is not None:
            decode_out = None
            if sequence_parallel:
                if isinstance(mqa_q_arg, tuple):
                    mqa_q_arg = torch.cat(mqa_q_arg, dim=-1)
            else:
                decode_q, mqa_q_arg = shard_q(mqa_q_arg, shardq)
                if decode_q.shape[0] and gathered_context is not None:
                    # Decode tokens keep the DCP path.
                    decode_out = self._forward_dcp_decode(
                        decode_q, kv_cache, attn_metadata, gathered_context
                    )
                elif decode_q.shape[0]:
                    # Decode tokens attend head-sharded.
                    decode_out, _ = self.impl.forward_mqa(  # type: ignore[attr-defined]
                        decode_q, kv_cache, attn_metadata, self
                    )
            mqa_metadata = shardq.attn_metadata
            if gathered_context is not None:
                mqa_kv_cache = gathered_context.mla_view(kv_cache)
        attn_out, lse = self.impl.forward_mqa(  # type: ignore[attr-defined]
            mqa_q_arg, mqa_kv_cache, mqa_metadata, self
        )
        if shardq is not None:
            attn_out = unshard_out(attn_out, shardq, decode_out)

        if self.impl.dcp_world_size > 1 and gathered_context is None:
            assert lse is not None and self.dcp_manager is not None
            seq_lens: torch.Tensor | None
            query_start_loc: torch.Tensor | None
            if self.use_pcp:
                decode_metadata = getattr(attn_metadata, "decode", None)
                if decode_metadata is not None:
                    seq_lens = decode_metadata.seq_lens
                else:
                    all_seq_lens = cast(
                        torch.Tensor,
                        attn_metadata.seq_lens,  # type: ignore[attr-defined]
                    )
                    seq_lens = all_seq_lens[: attn_metadata.num_decodes]
                query_start_loc = attn_metadata.query_start_loc[
                    : attn_metadata.num_decodes + 1
                ]
            else:
                # The backend emits (0, -inf) for empty local shards, so no
                # PCP-only empty-shard metadata is needed.
                seq_lens = None
                query_start_loc = None
            # Under PCP+DCP the prefill rows attended over the gathered KV, so
            # only the decode rows carry an LSE and take part in the merge.
            num_merge_rows = lse.shape[0]
            if num_merge_rows == attn_out.shape[0]:
                attn_out = self.dcp_manager.combine(
                    attn_out,
                    lse,
                    seq_lens=seq_lens,  # type: ignore[arg-type]
                    query_start_loc=query_start_loc,  # type: ignore[arg-type]
                )
            elif num_merge_rows > 0:
                attn_out[:num_merge_rows] = self.dcp_manager.combine(
                    attn_out[:num_merge_rows],
                    lse,
                    seq_lens=seq_lens,  # type: ignore[arg-type]
                    query_start_loc=query_start_loc,  # type: ignore[arg-type]
                )
            if self.use_pcp:
                attn_out = finalize_mla_pcp_decode(attn_out, self.num_heads)
        return attn_out


def _deepseek_v32_fused_norm_rope(
    cache_positions: torch.Tensor,
    q_c: torch.Tensor,
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    index_k: torch.Tensor | None,
    q_c_out: torch.Tensor,
    kv_c_out: torch.Tensor,
    k_pe_out: torch.Tensor,
    index_k_out: torch.Tensor | None,
    layer_name: LayerNameType,
) -> torch.Tensor:
    layer = cast(
        DeepseekV32Attention,
        get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)],
    )
    layer._run_fused_norm_rope(
        cache_positions,
        q_c,
        kv_c,
        k_pe,
        index_k,
        q_c_out,
        kv_c_out,
        k_pe_out,
        index_k_out,
    )
    return torch.empty(0, device=q_c.device, dtype=q_c.dtype)


def _deepseek_v32_fused_norm_rope_fake(
    cache_positions: torch.Tensor,
    q_c: torch.Tensor,
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    index_k: torch.Tensor | None,
    q_c_out: torch.Tensor,
    kv_c_out: torch.Tensor,
    k_pe_out: torch.Tensor,
    index_k_out: torch.Tensor | None,
    layer_name: LayerNameType,
) -> torch.Tensor:
    return torch.empty(0, device=q_c.device, dtype=q_c.dtype)


direct_register_custom_op(
    op_name="deepseek_v32_fused_norm_rope",
    op_func=_deepseek_v32_fused_norm_rope,
    mutates_args=["q_c_out", "kv_c_out", "k_pe_out", "index_k_out"],
    fake_impl=_deepseek_v32_fused_norm_rope_fake,
)


def _deepseek_v32_sparse_indexer_and_attn(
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
    layer_name: LayerNameType,
    kv_cache_dummy_dep: torch.Tensor | None = None,
) -> None:
    del kv_cache_dummy_dep
    layer_name_str = _resolve_layer_name(layer_name)
    layer = cast(
        DeepseekV32Attention,
        get_forward_context().no_compile_layers[layer_name_str],
    )
    layer._sparse_indexer_and_attn(
        positions,
        q_c,
        q_nope,
        q_pe,
        index_q_fp8,
        index_k,
        index_weights_out,
        kv_c,
        k_pe,
        ql_nope,
        mqa_q,
        output,
        layer_name_str,
    )


def _deepseek_v32_sparse_indexer_and_attn_fake(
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
    layer_name: LayerNameType,
    kv_cache_dummy_dep: torch.Tensor | None = None,
) -> None:
    return


direct_register_custom_op(
    op_name="deepseek_v32_sparse_indexer_and_attn",
    op_func=_deepseek_v32_sparse_indexer_and_attn,
    mutates_args=["output"],
    fake_impl=_deepseek_v32_sparse_indexer_and_attn_fake,
)
