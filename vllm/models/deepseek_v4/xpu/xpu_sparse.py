# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""XPU DeepSeek-V4 attention subclass.

Subclasses the shared `DeepseekV4Attention` ABC and provides XPU-native
Triton kernels for decode (FP8 dequant + BF16 attention) and prefill
(BF16 gathered KV + sparse attention).
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, cast

import torch

from vllm.config import VllmConfig
from vllm.distributed import get_pcp_group, get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import extract_layer_index
from vllm.models.deepseek_v4.attention import (
    DeepseekV4Attention,
    DeepseekV4Indexer,
)
from vllm.models.deepseek_v4.common.grouped_wo_a import DeepseekV4GroupedWoA
from vllm.models.deepseek_v4.common.ops import (
    combine_topk_swa_indices,
    compute_global_topk_indices_and_lens,
    dequantize_and_gather_k_cache,
)
from vllm.models.deepseek_v4.compressor import (
    CompressorBackend,
    CompressorMetadata,
    CompressorMetadataBuilder,
    CompressorStateCache,
    DeepseekCompressor,
)
from vllm.models.deepseek_v4.sparse_mla import (
    DeepseekV4FlashMLAMetadata,
    DeepseekV4SparseMLABackend,
    DeepseekV4SparseMLAMetadataBuilder,
)
from vllm.models.deepseek_v4.xpu.pcp_compressor import (
    PCPCompressorPlan,
    build_pcp_compressor_plan,
    copy_pcp_cache_rows,
    forward_sharded_compressor,
)
from vllm.v1.attention.backend import AttentionCGSupport, CommonAttentionMetadata
from vllm.v1.attention.backends.mla.sparse_swa import (
    DeepseekSparseSWABackend,
    DeepseekSparseSWAMetadata,
    DeepseekSparseSWAMetadataBuilder,
)
from vllm.v1.kv_cache_interface import KVCacheSpec
from vllm.v1.worker.workspace import current_workspace_manager

from . import shardq

logger = init_logger(__name__)


def _xpu_ops():
    from vllm._xpu_ops import xpu_ops

    return xpu_ops


def _use_sp_shardq(vllm_config: VllmConfig, prefix: str) -> bool:
    attention_config = vllm_config.attention_config
    parallel_config = vllm_config.parallel_config
    config = vllm_config.model_config.hf_config
    enabled = (
        attention_config.sparse_mla_shard_q
        and attention_config.sparse_mla_shard_q_mode == "fuse_sp"
        and get_tensor_model_parallel_world_size() > 1
        and parallel_config.decode_context_parallel_size == 1
        and parallel_config.prefill_context_parallel_size == 1
        and attention_config.hisparse_config is None
        and extract_layer_index(prefix) < config.num_hidden_layers
    )
    if not enabled:
        return False
    if not _xpu_ops().has_qnorm_rope_kv_quant_insert():
        logger.warning_once(
            "sparse_mla_shard_q_mode='fuse_sp' on XPU requires DeepKLOX "
            "qnorm_rope_kv_quant_insert; disabling SP ShardQ."
        )
        return False
    return True


if TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata


@dataclass
class DeepseekV4XPUCompressorMetadata(CompressorMetadata):
    positions: torch.Tensor | None = None
    pcp_plan: PCPCompressorPlan | None = None


class DeepseekV4XPUCompressorMetadataBuilder(CompressorMetadataBuilder):
    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> CompressorMetadata:
        cm = common_attn_metadata
        pcp_size = self.vllm_config.parallel_config.prefill_context_parallel_size
        if pcp_size == 1:
            return super().build(common_prefix_len, cm, fast_build)

        group = get_pcp_group()
        local_slots = cm.slot_mapping.chunk(pcp_size)[group.rank_in_group]
        metadata = super().build(
            common_prefix_len, cm.replace(slot_mapping=local_slots), fast_build
        )
        assert cm.positions is not None
        assert metadata.token_to_req_indices is not None
        padded_tokens = local_slots.shape[0]
        positions = cm.positions.new_zeros(padded_tokens)
        positions[: cm.num_actual_tokens].copy_(cm.positions[: cm.num_actual_tokens])
        token_to_req = metadata.token_to_req_indices.new_zeros(padded_tokens)
        token_to_req[: cm.num_actual_tokens].copy_(metadata.token_to_req_indices)

        # PCP can split a request into two local segments. Match PCPManager's
        # table capacity so unequal segment counts still gather uniformly.
        max_reqs = 2 * self.vllm_config.scheduler_config.max_num_seqs
        block_table = metadata.block_table.new_zeros(
            (max_reqs, metadata.block_table.shape[1])
        )
        block_table[: cm.num_reqs].copy_(metadata.block_table)
        token_to_req += group.rank_in_group * max_reqs
        result = DeepseekV4XPUCompressorMetadata(
            block_table=group.all_gather(block_table, dim=0),
            slot_mapping=cm.slot_mapping,
            block_size=self.block_size,
            token_to_req_indices=group.all_gather(token_to_req, dim=0),
            positions=group.all_gather(positions, dim=0),
        )
        assert result.positions is not None
        assert self.block_size in (4, 8)
        result.pcp_plan = build_pcp_compressor_plan(
            result,
            result.positions,
            pcp_size,
            max_reqs,
            4 if self.block_size == 4 else 128,
        )
        return result


class DeepseekV4XPUCompressorBackend(CompressorBackend):
    @staticmethod
    def get_builder_cls() -> type[DeepseekV4XPUCompressorMetadataBuilder]:
        return DeepseekV4XPUCompressorMetadataBuilder

    @classmethod
    def supports_pcp(cls) -> bool:
        return True


class DeepseekV4XPUCompressorStateCache(CompressorStateCache):
    def get_attn_backend(self) -> type[CompressorBackend]:
        return DeepseekV4XPUCompressorBackend


class DeepseekV4XPUCompressor(DeepseekCompressor):
    def forward(
        self,
        kv_score: torch.Tensor,
        positions: torch.Tensor,
        rotary_emb,
    ) -> None:
        attn_metadata = get_forward_context().attn_metadata
        if get_pcp_group().world_size > 1 and isinstance(attn_metadata, dict):
            metadata = cast(
                DeepseekV4XPUCompressorMetadata,
                attn_metadata[self.state_cache.prefix],
            )
            assert metadata.pcp_plan is not None
            forward_sharded_compressor(
                self,
                kv_score,
                positions,
                rotary_emb,
                metadata,
                cast(
                    "DeepseekV4FlashMLAMetadata | DeepseekV32IndexerMetadata",
                    attn_metadata[self.k_cache_prefix],
                ),
                metadata.pcp_plan,
            )
            return
        super().forward(kv_score, positions, rotary_emb)


class DeepseekV4XPUSparseSWAMetadataBuilder(DeepseekSparseSWAMetadataBuilder):
    @classmethod
    def get_cudagraph_support(
        cls, vllm_config: VllmConfig, kv_cache_spec: KVCacheSpec
    ) -> AttentionCGSupport:
        spec_config = vllm_config.speculative_config
        if spec_config is not None and spec_config.enable_adaptive_verification:
            return AttentionCGSupport.ALWAYS
        return super().get_cudagraph_support(vllm_config, kv_cache_spec)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
        replay_start: torch.Tensor | None = None,
    ) -> DeepseekSparseSWAMetadata:
        pcp_size = self.vllm_config.parallel_config.prefill_context_parallel_size
        cm = common_attn_metadata
        if pcp_size > 1:
            rank = get_pcp_group().rank_in_group
            cm = cm.replace(slot_mapping=cm.slot_mapping.chunk(pcp_size)[rank])
        metadata = super().build(common_prefix_len, cm, fast_build, replay_start)
        if pcp_size > 1:
            metadata.cache_slot_mapping = common_attn_metadata.slot_mapping
        return metadata


class DeepseekV4XPUSparseSWABackend(DeepseekSparseSWABackend):
    @classmethod
    def supports_pcp(cls) -> bool:
        return True


class DeepseekV4XPUSparseMLAMetadataBuilder(DeepseekV4SparseMLAMetadataBuilder):
    @classmethod
    def get_cudagraph_support(
        cls, vllm_config: VllmConfig, kv_cache_spec: KVCacheSpec
    ) -> AttentionCGSupport:
        spec_config = vllm_config.speculative_config
        if spec_config is not None and spec_config.enable_adaptive_verification:
            return AttentionCGSupport.ALWAYS
        return super().get_cudagraph_support(vllm_config, kv_cache_spec)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> DeepseekV4FlashMLAMetadata:
        cm = common_attn_metadata
        pcp_size = self.vllm_config.parallel_config.prefill_context_parallel_size
        if pcp_size > 1:
            group = get_pcp_group()
            local_slots = cm.slot_mapping.chunk(pcp_size)[group.rank_in_group]
            cm = cm.replace(slot_mapping=local_slots)
        metadata = super().build(common_prefix_len, cm, fast_build)
        if pcp_size > 1 and self.compress_ratio > 1:
            metadata.slot_mapping = group.all_gather(
                self.compressed_slot_mapping_buffer[: local_slots.shape[0]], dim=0
            )
        return metadata


def _dequantize_and_gather_k_cache_xpu(
    out: torch.Tensor,
    k_cache: torch.Tensor,
    seq_lens: torch.Tensor,
    gather_lens: torch.Tensor | None,
    block_table: torch.Tensor,
    block_size: int,
    offset: int,
) -> None:
    """Prefer the SYCL dequant-gather kernel, else the shared Triton one."""
    op = getattr(
        getattr(torch.ops, "_C_cache_ops", None),
        "dequantize_and_gather_k_cache",
        None,
    )
    if op is None:
        dequantize_and_gather_k_cache(
            out, k_cache, seq_lens, gather_lens, block_table, block_size, offset
        )
        return

    op(
        out,
        k_cache.reshape(k_cache.shape[0], -1),
        seq_lens,
        gather_lens,
        block_table,
        block_size,
        offset,
    )


def _cap_chunk_plan(
    chunk_plan: list[tuple[int, int, int, int]], min_reqs: int, area: int
) -> list[tuple[int, int, int, int]]:
    """Re-split prefill chunk plan entries to bound the gathered workspace."""
    capped = []
    for start, end, n, m in chunk_plan:
        step = max(min_reqs, area // max(m, 1))
        for s in range(start, end, step):
            capped.append((s, min(s + step, end), n, m))
    return capped


class DeepseekV4XPUSparseBackend(DeepseekV4SparseMLABackend):
    @staticmethod
    def get_name() -> str:
        return "XPU_V4_MLA_SPARSE"

    @classmethod
    def supports_pcp(cls) -> bool:
        return True

    @staticmethod
    def get_builder_cls() -> type[DeepseekV4XPUSparseMLAMetadataBuilder]:
        return DeepseekV4XPUSparseMLAMetadataBuilder


def _load_replicated_attention_sink(
    param: torch.Tensor, loaded_weight: torch.Tensor
) -> None:
    """Load all heads of a global sink; padded heads are set to -inf."""
    heads = loaded_weight.numel()
    default_weight_loader(param[:heads], loaded_weight)
    param.data[heads:].fill_(-float("inf"))


class DeepseekV4XPUIndexer(DeepseekV4Indexer):
    """XPU indexer subclass with own-row slicing for SP ShardQ."""

    def _wq_b_proj(
        self, qr: torch.Tensor, qr_scale: torch.Tensor | None = None
    ) -> torch.Tensor:
        qr = shardq.slice_indexer_qr(self, qr)
        return super()._wq_b_proj(qr, qr_scale)

    def _q_rope_quant(
        self,
        positions: torch.Tensor,
        q: torch.Tensor,
        rotary_emb: torch.nn.Module,
        indexer_weights: torch.Tensor,
    ) -> tuple[torch.Tensor | tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        positions, indexer_weights = shardq.slice_indexer_q_inputs(
            self, positions, indexer_weights
        )
        return super()._q_rope_quant(positions, q, rotary_emb, indexer_weights)


class DeepseekV4XPUAttention(DeepseekV4Attention):
    """XPU sparse MLA attention layer for DeepSeek V4."""

    backend_cls = DeepseekV4XPUSparseBackend
    swa_backend_cls = DeepseekV4XPUSparseSWABackend
    PREFILL_CHUNK_AREA: ClassVar[int] = 16384

    def _get_indexer_cls(self, vllm_config: VllmConfig) -> type[DeepseekV4Indexer]:
        return DeepseekV4XPUIndexer

    def __init__(self, vllm_config: VllmConfig, prefix: str, *args, **kwargs) -> None:
        super().__init__(vllm_config, prefix, *args, **kwargs)
        # Preserve the objects already registered in static_forward_context.
        for compressor in (
            self.compressor,
            self.indexer.compressor if self.indexer is not None else None,
        ):
            if compressor is not None:
                compressor.__class__ = DeepseekV4XPUCompressor
                compressor.state_cache.__class__ = DeepseekV4XPUCompressorStateCache
        use_sp_shardq = _use_sp_shardq(vllm_config, prefix)
        self.use_shardq = use_sp_shardq
        self.use_sp_shardq = use_sp_shardq
        self.tp_weights: shardq.TPWeightViews | None = None
        self._shardq_shard = None
        self._shardq_decode = None
        if self.use_sp_shardq:
            self._init_replicated_sp_shardq_weights(vllm_config, prefix)
            if self.indexer is not None:
                self.indexer.k_cache.use_shardq = True
                self.indexer.k_cache.use_q_proj_pcp = True
                self.indexer._shardq_shard = None

    def _init_replicated_sp_shardq_weights(
        self, vllm_config: VllmConfig, prefix: str
    ) -> None:
        quant_config = vllm_config.quant_config
        sink = torch.nn.Parameter(
            torch.full(
                (self.get_padded_num_q_heads(self.n_heads),),
                -float("inf"),
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        sink.weight_loader = _load_replicated_attention_sink  # type: ignore[attr-defined]
        self.attn_sink = sink
        self.wq_b = ColumnParallelLinear(
            self.q_lora_rank,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.wq_b",
            disable_tp=True,
        )
        self.wo_a = DeepseekV4GroupedWoA(
            self.n_heads * self.head_dim // self.n_groups,
            self.n_groups * self.o_lora_rank,
            n_groups=self.n_groups,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.wo_a",
            disable_tp=True,
        )
        self.wo_a.is_bmm = True
        self.wo_a.bmm_batch_size = self.n_groups
        self.wo_b = RowParallelLinear(
            self.n_groups * self.o_lora_rank,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.wo_b",
            disable_tp=True,
        )

    def uses_fused_sp_shardq(self) -> bool:
        return self.use_sp_shardq and shardq.has_prefills(self)

    def forward_sp_shardq(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        return shardq.forward_sp_shardq(self, positions, hidden_states)

    def build_sp_shardq_weight_views(self) -> None:
        shardq.build_weight_views(self)

    def _wq_b_proj(self, qr, qr_scale=None):
        if self._shardq_shard is not None:
            return shardq.wq_b_proj(self, qr, qr_scale)
        if self.tp_weights is not None:
            return self.tp_weights.wq_b(qr)
        return super()._wq_b_proj(qr, qr_scale)

    @property
    def _local_attn_sink(self) -> torch.Tensor:
        if self.tp_weights is not None:
            return self.tp_weights.attn_sink
        return self.attn_sink

    def _fused_qnorm_rope_kv_insert(self, q, kv, positions, attn_metadata):
        from typing import cast

        if not isinstance(attn_metadata, dict):
            # Profile run: no-op, just return q (no padding needed on XPU).
            return q

        swa_metadata = cast(
            "DeepseekSparseSWAMetadata | None",
            attn_metadata.get(self.swa_cache_layer.prefix),
        )
        assert swa_metadata is not None

        if self._shardq_shard is not None:
            return shardq.qnorm_rope_kv_insert(self, q, kv, positions, attn_metadata)

        if get_pcp_group().world_size > 1:
            assert swa_metadata.cache_slot_mapping is not None
            num_tokens = q.shape[0]
            # A one-token page is also a packed [576 value bytes | 8 scale bytes]
            # communication row. Quantize each local token once before gathering.
            rows = torch.empty(
                (num_tokens, 1, 584), dtype=torch.uint8, device=kv.device
            )
            _xpu_ops().deepseek_qnorm_rope_kv_insert(
                q,
                kv,
                rows,
                torch.arange(num_tokens, dtype=torch.int64, device=kv.device),
                positions,
                self.rotary_emb.cos_sin_cache,
                self.eps,
                1,
                "fp8_ds_mla",
            )
            rows = get_pcp_group().all_gather(rows.view(num_tokens, 584), dim=0)
            swa_kv_cache = self.swa_cache_layer.kv_cache
            cache_2d = swa_kv_cache.view(swa_kv_cache.shape[0], -1)
            cache = cache_2d.as_strided(
                (cache_2d.shape[0], swa_metadata.block_size, 584),
                (cache_2d.stride(0), 584, 1),
            )
            # With ratio=1 positions do not filter rows; the slot mask is enough.
            copy_pcp_cache_rows(
                cache,
                rows,
                swa_metadata.cache_slot_mapping,
                swa_metadata.cache_slot_mapping,
                1,
                scatter=True,
            )
            return q

        _xpu_ops().deepseek_qnorm_rope_kv_insert(
            q,
            kv,
            self.swa_cache_layer.kv_cache,
            swa_metadata.slot_mapping,
            positions,
            self.rotary_emb.cos_sin_cache,
            self.eps,
            swa_metadata.block_size,
            "fp8_ds_mla",
        )
        return q

    @classmethod
    def get_padded_num_q_heads(cls, num_heads: int) -> int:
        return num_heads

    def _o_proj(self, o: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        # Precomputed [G, K, N] weight view and [G, K/bs, N/bs] scale.
        if self.tp_weights is not None:
            wo_a_weight = self.tp_weights.wo_a_weight
            wo_a_scale = self.tp_weights.wo_a_scale
        else:
            wo_a_weight = self.wo_a.bmm_weight
            wo_a_scale = self.wo_a.bmm_scale

        o_fp8, o_scale = _xpu_ops().deepseek_inv_rope_fp8_quant(
            o,
            positions,
            self.rotary_emb.cos_sin_cache,
            n_groups=self.n_local_groups,
            heads_per_group=self.n_local_heads // self.n_local_groups,
            nope_dim=self.nope_head_dim,
            rope_dim=self.rope_head_dim,
            use_mxfp8=wo_a_scale.dtype == torch.float8_e8m0fnu,
        )

        z = torch.ops.vllm.xpu_fp8_bmm(
            o_fp8,
            wo_a_weight,
            torch.bfloat16,
            o_scale,
            wo_a_scale,
            None,
        )

        z = z.transpose(0, 1).flatten(1)
        wo_b = self.wo_b if self.tp_weights is None else self.tp_weights.wo_b
        return wo_b(z)

    def forward_mqa(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        assert output.dtype == q.dtype, (
            f"output buffer dtype {output.dtype} must match q dtype {q.dtype}"
        )

        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata

        if attn_metadata is None:
            # Warmup dummy run: reserve workspace, skip actual kernels.
            swa_only = self.compress_ratio <= 1
            N = (
                0
                if swa_only
                else (self.max_model_len + self.compress_ratio - 1)
                // self.compress_ratio
            )
            M = N + self.window_size + self.max_num_batched_tokens
            current_workspace_manager().get_simultaneous(
                ((self.PREFILL_CHUNK_SIZE, M, q.shape[-1]), torch.bfloat16),
            )
            output.zero_()
            return

        assert isinstance(attn_metadata, dict)
        if self._shardq_shard is not None:
            shardq.forward_mqa(self, q, output, attn_metadata)
            return
        assert output.shape == q.shape, (
            f"output buffer shape {output.shape} must match q shape {q.shape}"
        )
        flashmla_metadata = cast(
            DeepseekV4FlashMLAMetadata | None, attn_metadata.get(self.prefix)
        )
        swa_metadata = cast(
            "DeepseekSparseSWAMetadata | None",
            attn_metadata.get(self.swa_cache_layer.prefix),
        )
        assert swa_metadata is not None

        if swa_metadata.num_decode_tokens + swa_metadata.num_prefill_tokens == 0:
            output.zero_()
            return

        swa_only = self.compress_ratio <= 1
        self_kv_cache = self.kv_cache if not swa_only else None
        swa_kv_cache = self.swa_cache_layer.kv_cache

        # Split prefill and decode
        num_decodes = swa_metadata.num_decodes
        num_prefills = swa_metadata.num_prefills
        num_decode_tokens = swa_metadata.num_decode_tokens

        if num_prefills > 0:
            self._forward_prefill(
                q=q[num_decode_tokens:],
                positions=positions[num_decode_tokens:],
                compressed_k_cache=self_kv_cache,
                swa_k_cache=swa_kv_cache,
                output=output[num_decode_tokens:],
                attn_metadata=flashmla_metadata,
                swa_metadata=swa_metadata,
            )
        if num_decodes > 0:
            self._forward_decode(
                q=q[:num_decode_tokens],
                kv_cache=self_kv_cache,
                swa_metadata=swa_metadata,
                attn_metadata=flashmla_metadata,
                swa_only=swa_only,
                output=output[:num_decode_tokens],
            )

    def _forward_decode(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor | None,
        swa_metadata: "DeepseekSparseSWAMetadata",
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_only: bool,
        output: torch.Tensor,
    ) -> None:
        num_decodes = swa_metadata.num_decodes
        num_decode_tokens = swa_metadata.num_decode_tokens

        topk_indices = None
        topk_lens = None
        if not swa_only:
            assert attn_metadata is not None
            assert swa_metadata.is_valid_token is not None
            block_size = attn_metadata.block_size // self.compress_ratio
            is_valid = swa_metadata.is_valid_token[:num_decode_tokens]
            if self.compress_ratio == 4:
                # C4A: local indices differ per layer (filled by Indexer).
                assert self.topk_indices_buffer is not None
                global_indices, topk_lens = compute_global_topk_indices_and_lens(
                    self.topk_indices_buffer[:num_decode_tokens],
                    swa_metadata.token_to_req_indices,
                    attn_metadata.block_table[:num_decodes],
                    block_size,
                    is_valid,
                )
                topk_indices = global_indices.view(num_decode_tokens, 1, -1)
            else:
                # C128A: pre-computed during metadata build.
                topk_indices = attn_metadata.c128a_global_decode_topk_indices
                topk_lens = attn_metadata.c128a_decode_topk_lens

        swa_indices = swa_metadata.decode_swa_indices
        swa_lens = swa_metadata.decode_swa_lens

        assert swa_indices is not None and swa_lens is not None
        _xpu_ops().sparse_mla_decode(
            q=q,
            kv_cache=self.swa_cache_layer.kv_cache,
            extra_kv_cache=kv_cache,
            swa_only=swa_only,
            indices=swa_indices,
            topk_length=swa_lens,
            extra_indices=topk_indices,
            extra_topk_length=topk_lens,
            head_dim=self.head_dim,
            nope_head_dim=self.nope_head_dim,
            rope_head_dim=self.rope_head_dim,
            attn_sink=self._local_attn_sink,
            softmax_scale=self.scale,
            output=output,
        )

    def _forward_prefill(
        self,
        q: torch.Tensor,
        positions: torch.Tensor,
        compressed_k_cache: torch.Tensor | None,
        swa_k_cache: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_metadata: "DeepseekSparseSWAMetadata",
    ) -> None:
        swa_only = attn_metadata is None

        num_prefill_tokens = swa_metadata.num_prefill_tokens
        num_decodes = swa_metadata.num_decodes
        num_decode_tokens = swa_metadata.num_decode_tokens

        # Use pre-computed prefill metadata.
        seq_lens = swa_metadata.prefill_seq_lens
        gather_lens = swa_metadata.prefill_gather_lens
        assert seq_lens is not None
        assert gather_lens is not None

        # Derive prefill-local token offsets from the full query_start_loc_cpu.
        query_start_loc_cpu = swa_metadata.query_start_loc_cpu
        query_start_loc = swa_metadata.query_start_loc
        assert query_start_loc_cpu is not None
        assert query_start_loc is not None
        prefill_token_base = query_start_loc_cpu[num_decodes]

        if not swa_only:
            if self.compress_ratio == 4:
                assert self.topk_indices_buffer is not None
                topk_indices = self.topk_indices_buffer[num_decode_tokens:]
                topk_indices = topk_indices[:num_prefill_tokens]
            else:
                # C128A: pre-computed during metadata build.
                assert attn_metadata is not None
                topk_indices = attn_metadata.c128a_prefill_topk_indices
            top_k = topk_indices.shape[-1]
        else:
            assert self.topk_indices_buffer is not None
            topk_indices = self.topk_indices_buffer[num_decode_tokens:]
            top_k = 0

        chunk_plan = _cap_chunk_plan(
            swa_metadata.get_prefill_chunk_plan(
                compress_ratio=self.compress_ratio,
                prefill_chunk_size=self.PREFILL_CHUNK_SIZE,
            ),
            self.PREFILL_CHUNK_SIZE,
            self.PREFILL_CHUNK_AREA,
        )

        workspace_manager = current_workspace_manager()
        for chunk_start, chunk_end, chunk_N, chunk_M in chunk_plan:
            chunk_size = chunk_end - chunk_start
            kv = workspace_manager.get_simultaneous(
                ((chunk_size, chunk_M, q.shape[-1]), torch.bfloat16),
            )[0]
            if not swa_only:
                # Gather compressed KV
                assert attn_metadata is not None
                block_table = attn_metadata.block_table[num_decodes:]
                _dequantize_and_gather_k_cache_xpu(
                    kv[:chunk_size],
                    compressed_k_cache,
                    seq_lens=seq_lens[chunk_start:chunk_end] // self.compress_ratio,
                    gather_lens=None,
                    block_table=block_table[chunk_start:chunk_end],
                    block_size=attn_metadata.block_size // self.compress_ratio,
                    offset=0,
                )

            # Gather SWA KV
            swa_block_table = swa_metadata.block_table[num_decodes:]
            _dequantize_and_gather_k_cache_xpu(
                kv[:chunk_size],
                swa_k_cache,
                seq_lens=seq_lens[chunk_start:chunk_end],
                gather_lens=gather_lens[chunk_start:chunk_end],
                block_table=swa_block_table[chunk_start:chunk_end],
                block_size=swa_metadata.block_size,
                offset=chunk_N,
            )

            # Combine the topk indices and SWA indices for gathered KV cache
            query_start = (
                query_start_loc_cpu[num_decodes + chunk_start] - prefill_token_base
            )
            query_end = (
                query_start_loc_cpu[num_decodes + chunk_end] - prefill_token_base
            )

            combined_indices, combined_lens = combine_topk_swa_indices(
                topk_indices[query_start:query_end],
                query_start_loc[
                    num_decodes + chunk_start : num_decodes + chunk_end + 1
                ],
                seq_lens[chunk_start:chunk_end],
                gather_lens[chunk_start:chunk_end],
                self.window_size,
                self.compress_ratio,
                top_k,
                chunk_M,
                chunk_N,
            )

            kv_ws = kv[:chunk_size].reshape(-1, 1, q.shape[-1])
            _xpu_ops().sparse_mla_prefill(
                q=q[query_start:query_end],
                kv=kv_ws,
                indices=combined_indices.unsqueeze(1),
                sm_scale=self.scale,
                d_v=q.shape[-1],
                attn_sink=self._local_attn_sink,
                topk_length=combined_lens,
                output=output[query_start:query_end],
            )
