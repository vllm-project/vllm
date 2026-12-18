# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Top-k sparse attention for MQA layers with K and V of head size 256.

The layer's DSA indexer writes, for every query token, the request-relative
token positions to attend to into `layer.topk_indices_buffer`
(`[tokens, topk]` int32, -1 padded). This backend stores
each token's K and V as one `[K | V]` row of an ordinary paged cache and
runs Triton sparse-MQA kernels (`sparse_mqa_triton`) on both SM90 and SM100:
scores use the K half of each selected row, and the output is the
softmax-weighted sum of the V halves.

With `kv_cache_dtype="fp8_ds_mla"` (for checkpoints trained with an FP8 KV
cache, `dsa.fp8_kv_cache`), a row is 528 bytes of FP8 K and V with their
per-128 power-of-two scales (see `sparse_mqa_fp8_cache`). Decodes run the
Triton FP8 sparse MQA kernel, whose power-of-two scales keep its bf16
matmuls exact. Prefills with enough queries for their context dequantize it
once into a bf16 workspace and run the bf16 kernel on it: their queries share
most rows, so dequantizing per query would redo the same work many times.

Under decode context parallelism (DCP) each rank caches every N-th
interleave group of tokens. The indexer already merges its top-k across ranks
into one global top-k (`DCPTopKMerger`), so each rank attends the selected
tokens it owns with all ranks' query heads and the DCP LSE combine merges the
partial outputs (see `SparseMQAImpl._forward_dcp`).
"""

import functools
from dataclasses import replace
from typing import Any, ClassVar, cast

import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm import _custom_ops as ops
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.distributed.parallel_state import get_dcp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.models.mistral.mistral_large5.nvidia.indexer import MistralLarge5Indexer
from vllm.models.mistral.mistral_large5.nvidia.sp_residual import call_row_parallel
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_fp8_cache import (
    FP8_ROW_BYTES,
    write_fp8_rows,
)
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_hisparse import (
    HiSparseMQAAttention,
    SparseMQAHiSparseMetadataBuilder,
    run_hisparse_sparse_mqa,
)
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_metadata import (
    SparseMQAMetadata,
    SparseMQAMetadataBuilder,
    SparseMQAPrefill,
    SparseMQAPrefillChunk,
    _prefill_workspace_rows,
)
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_triton import (
    triton_sparse_mqa_fp8_fwd,
    triton_sparse_mqa_fp8_gather_bf16,
    triton_sparse_mqa_fwd,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionLayer,
    AttentionType,
    MultipleOf,
)
from vllm.v1.attention.backends.mla.index_group import SparseMLAIndexGroupBuilder
from vllm.v1.attention.backends.mla.sparse_utils import (
    align_blocks_to_rows,
    flat_kv_row_view,
    triton_convert_req_index_to_global_index,
    triton_filter_and_convert_dcp_index,
)
from vllm.v1.attention.backends.registry import (
    AttentionBackendEnum,
    register_backend,
)
from vllm.v1.attention.ops.dcp import MLADCPManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)

_HEAD_SIZE = 256
_MAX_NUM_HEADS = 128


_SPARSE_MQA_KERNEL_NAMES = (
    "flash_mla_sparse_mqa_fwd",
    "flash_mla_sparse_mqa_fp8_fwd",
    "sparse_mqa_fp8_gather_bf16",
)


@functools.cache
def _sm100_sparse_mqa_kernels() -> tuple[Any, Any, Any] | None:
    """The SM100 sparse-MQA FlashMLA kernels `(bf16_fwd, fp8_fwd, fp8_gather)`,
    or None to run the Triton ones.

    These come from vLLM's own FlashMLA build (`vllm._flashmla_C`, from the
    FlashMLA commit pinned in cmake/external_projects/flashmla.cmake); builds
    without them (e.g. precompiled wheels) fall back to Triton.
    """
    try:
        import vllm.third_party.flashmla.flash_mla_interface as flashmla

        if hasattr(torch.ops._flashmla_C, "sparse_mqa_prefill_fwd") and all(
            hasattr(flashmla, name) for name in _SPARSE_MQA_KERNEL_NAMES
        ):
            logger.info_once("SPARSE_MQA runs vLLM's FlashMLA kernels on SM100.")
            return tuple(getattr(flashmla, n) for n in _SPARSE_MQA_KERNEL_NAMES)
    except ImportError:
        pass
    logger.warning_once(
        "This vLLM build's FlashMLA has no sparse-MQA kernels; SPARSE_MQA runs "
        "its Triton kernels on SM100."
    )
    return None


class MistralSparseMQABackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8_ds_mla",
    ]
    forward_includes_kv_cache_update: bool = False

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # Block-outermost packing accommodates the different MQA, FP8 indexer
        # and GDP state page sizes without padding indexer token rows.
        return (
            KVCacheLayout.BLHNC,
            KVCacheLayout.LBNHC,
            KVCacheLayout.LBHNC,
            KVCacheLayout.BLNHC,
            KVCacheLayout.BHLNC,
            KVCacheLayout.LHBNC,
        )

    @staticmethod
    def get_name() -> str:
        return "MISTRAL_SPARSE_MQA"

    @staticmethod
    def get_impl_cls() -> type["SparseMQAImpl"]:
        return SparseMQAImpl

    @staticmethod
    def get_builder_cls() -> type["SparseMQAMetadataBuilder"]:
        return SparseMQAMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        # The DSA indexer shares these blocks and splits them into its kernels'
        # 64-token pages.
        return [MultipleOf(64)]

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [_HEAD_SIZE]

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        if spec.dtype == torch.uint8:  # fp8_ds_mla: FP8 K and V, and 4 scales
            spec = replace(spec, state_content_bytes=FP8_ROW_BYTES)
        # The kernel reads the cache as flat [K | V] rows.
        return align_blocks_to_rows(spec)

    @classmethod
    def supports_head_size_v(cls, head_size: int, head_size_v: int) -> bool:
        return head_size_v == _HEAD_SIZE

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major in (9, 10)

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_kv_connector(cls) -> bool:
        return True


class MistralSparseMQAHiSparseBackend(MistralSparseMQABackend):
    @staticmethod
    def get_builder_cls() -> type[SparseMQAHiSparseMetadataBuilder]:
        return SparseMQAHiSparseMetadataBuilder

    @classmethod
    def supports_hisparse(cls) -> bool:
        return True


class SparseMQAImpl(AttentionImpl[SparseMQAMetadata]):
    supports_dcp: bool = True
    # DCP needs the LSE to combine the per-rank partial outputs; the Triton
    # sparse-MQA kernels always return it (natural log).
    can_return_lse_for_decode: bool = True

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
    ) -> None:
        if alibi_slopes is not None or sliding_window is not None:
            raise NotImplementedError("SPARSE_MQA supports no ALiBi or sliding window")
        if logits_soft_cap:
            raise NotImplementedError("SPARSE_MQA supports no logits soft cap")
        if attn_type != AttentionType.DECODER:
            raise NotImplementedError("SPARSE_MQA only supports decoder attention")
        if self.pcp_world_size > 1:
            raise NotImplementedError(
                "SPARSE_MQA supports no prefill context parallelism"
            )
        if num_kv_heads != 1:
            raise NotImplementedError("SPARSE_MQA needs exactly one KV head")
        if kv_cache_dtype not in MistralSparseMQABackend.supported_kv_cache_dtypes:
            raise NotImplementedError(
                "SPARSE_MQA needs a 16-bit or fp8_ds_mla KV cache, got "
                f"{kv_cache_dtype!r}"
            )
        if head_size != _HEAD_SIZE:
            raise NotImplementedError(f"SPARSE_MQA needs head size {_HEAD_SIZE}")
        # Under DCP the kernel runs the query heads of all DCP ranks.
        if num_heads * self.dcp_world_size > _MAX_NUM_HEADS:
            raise NotImplementedError(
                f"SPARSE_MQA supports at most {_MAX_NUM_HEADS} heads per rank "
                "times the DCP size"
            )
        self.is_fp8 = kv_cache_dtype == "fp8_ds_mla"
        sm100_kernels = (
            _sm100_sparse_mqa_kernels()
            if current_platform.is_cuda()
            and current_platform.is_device_capability_family(100)
            else None
        )
        if sm100_kernels is not None:
            bf16_kernel = sm100_kernels[0]
        else:
            bf16_kernel = triton_sparse_mqa_fwd
        self.kernel = bf16_kernel
        self.fp8_kv_cache_scale_floor = 0.0
        if self.is_fp8:
            if sm100_kernels is not None:
                self.kernel = sm100_kernels[1]
                self.dequantize_rows = sm100_kernels[2]
            else:
                self.kernel = triton_sparse_mqa_fp8_fwd
                self.dequantize_rows = triton_sparse_mqa_fp8_gather_bf16
            vllm_config = get_current_vllm_config()
            self.prefill_kernel = bf16_kernel
            workspace_rows = _prefill_workspace_rows(vllm_config)
            self.workspace_spec = (
                (workspace_rows, 1, 2 * _HEAD_SIZE),
                torch.bfloat16,
            )
            # Reserve it now, so that the memory profile counts it.
            current_workspace_manager().get_simultaneous(self.workspace_spec)
            text_config = vllm_config.model_config.hf_text_config
            self.fp8_kv_cache_scale_floor = float(
                getattr(text_config, "dsa_fp8_kv_cache_scale_floor", 0.0)
            )
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = 1
        self.kv_cache_dtype = kv_cache_dtype
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name
        if self.dcp_world_size > 1:
            vllm_config = get_current_vllm_config()
            self.cp_kv_cache_interleave_size = (
                vllm_config.parallel_config.cp_kv_cache_interleave_size
            )
            # MLA's DCP collectives: symmetric-memory query gather and LSE
            # combine where available, NCCL otherwise.
            self.dcp_manager = MLADCPManager(
                vllm_config=vllm_config,
                device=get_dcp_group().device,
                num_heads=num_heads,
                query_head_dim=head_size,
                output_head_dim=head_size,
                # ModelConfig resolves "auto"/str dtypes to a torch.dtype.
                query_dtype=cast("torch.dtype", vllm_config.model_config.dtype),
                output_dtype=cast("torch.dtype", vllm_config.model_config.dtype),
                padded_num_heads=None,
                is_lse_base_on_e=True,
                use_pcp=False,
            )

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        if isinstance(layer, HiSparseMQAAttention):
            cache = layer.hisparse_cache
            if cache.dummy_batch:
                return
            device_cache, slot_mapping, num_rows = cache.write_target(
                key.shape[0], slot_mapping.numel()
            )
            kv_cache = device_cache.unsqueeze(1)
            key, value = key[:num_rows], value[:num_rows]
        if self.is_fp8:
            write_fp8_rows(
                key,
                value,
                kv_cache[:, 0],
                slot_mapping,
                scale_floor=self.fp8_kv_cache_scale_floor,
            )
            return
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        ops.reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            self.kv_cache_dtype,
            cast("Any", layer)._k_scale,
            cast("Any", layer)._v_scale,
        )

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: SparseMQAMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("SPARSE_MQA supports no fused output quant")
        if attn_metadata is None:
            return output.fill_(0)
        num_tokens = attn_metadata.num_actual_tokens
        query, output = query[:num_tokens], output[:num_tokens]
        topk_indices = cast("Any", layer).topk_indices_buffer[:num_tokens]
        if isinstance(layer, HiSparseMQAAttention):
            run_hisparse_sparse_mqa(
                self, layer, query, topk_indices, attn_metadata, output
            )
            return output
        if self.dcp_world_size > 1:
            page_size = kv_cache.shape[2]
            rows, block_stride_rows = flat_kv_row_view(kv_cache[:, 0], page_size)
            output.copy_(
                self._forward_dcp(
                    query,
                    rows,
                    attn_metadata.token_to_req[:num_tokens],
                    attn_metadata.block_table,
                    topk_indices,
                    page_size,
                    block_stride_rows,
                )
            )
            return output
        self.attend_paged(
            query,
            topk_indices,
            kv_cache[:, 0],
            attn_metadata.block_table,
            attn_metadata.token_to_req[:num_tokens],
            output,
            prefill=attn_metadata.prefill,
            num_fp8_tokens=attn_metadata.num_fp8_tokens,
        )
        return output

    def attend_paged(
        self,
        query: torch.Tensor,
        topk_indices: torch.Tensor,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        token_to_req: torch.Tensor,
        output: torch.Tensor,
        *,
        prefill: SparseMQAPrefill | None = None,
        num_fp8_tokens: int = 0,
    ) -> None:
        """Attend each token's top-k rows of the paged `[blocks, page, K | V]`
        cache that `block_table[token_to_req]` maps its request's context to."""
        page_size = kv_cache.shape[1]
        rows, block_stride_rows = flat_kv_row_view(kv_cache, page_size)
        # Prefill tokens select rows of their chunk's workspace.
        global_indices, valid_counts = triton_convert_req_index_to_global_index(
            token_to_req,
            block_table,
            topk_indices,
            BLOCK_SIZE=page_size,
            BLOCK_STRIDE_ROWS=block_stride_rows,
            NUM_TOPK_TOKENS=topk_indices.shape[1],
            HAS_PREFILL_WORKSPACE=prefill is not None,
            prefill_workspace_request_ids=None
            if prefill is None
            else prefill.request_ids,
            prefill_workspace_starts=None
            if prefill is None
            else prefill.workspace_starts,
            return_valid_counts=True,
        )
        kv = rows.unsqueeze(1)
        indices = global_indices.unsqueeze(1)
        if prefill is None:
            # The kernel pads small head counts itself and splits the top-k of
            # small batches across CTAs.
            self.kernel(query, kv, indices, self.scale, None, valid_counts, output)
            return
        fp8 = slice(num_fp8_tokens)
        if fp8.stop:
            self.kernel(
                query[fp8],
                kv,
                indices[fp8],
                self.scale,
                None,
                valid_counts[fp8],
                output[fp8],
            )
        (workspace,) = current_workspace_manager().get_simultaneous(self.workspace_spec)
        for chunk in prefill.chunks:
            if chunk.rows is None:
                chunk.rows = _workspace_rows(chunk, page_size, block_stride_rows)
            chunk_kv = self.dequantize_rows(kv, chunk.rows, workspace[: chunk.num_rows])
            self.prefill_kernel(
                query[chunk.tokens],
                chunk_kv,
                indices[chunk.tokens],
                self.scale,
                None,
                valid_counts[chunk.tokens],
                output[chunk.tokens],
            )

    def _forward_dcp(
        self,
        query: torch.Tensor,
        rows: torch.Tensor,
        token_to_req: torch.Tensor,
        block_table: torch.Tensor,
        topk_indices: torch.Tensor,
        page_size: int,
        block_stride_rows: int,
    ) -> torch.Tensor:
        """Attention over the global top-k when this rank caches 1/N of the KV.

        `query` holds this rank's heads `[tokens, num_heads, 256]`,
        `rows` this rank's flat `[K | V]` cache rows and `topk_indices`
        the indexer's global (DCP-merged) top-k, request-relative and -1
        padded. Every rank attends the selected tokens it owns with the heads of
        all ranks; the LSE combine then returns the exact softmax over the
        whole top-k for this rank's heads. Returns `[tokens, num_heads, 256]`.
        """
        assert self.dcp_manager.query_gather is not None, (
            "MLADCPManager builds no query gather with use_pcp=True"
        )
        query = self.dcp_manager.query_gather(query.contiguous())
        local_indices, valid_counts = triton_filter_and_convert_dcp_index(
            token_to_req,
            block_table,
            topk_indices,
            dcp_size=self.dcp_world_size,
            dcp_rank=self.dcp_rank,
            cp_kv_cache_interleave_size=self.cp_kv_cache_interleave_size,
            BLOCK_SIZE=page_size,
            BLOCK_STRIDE_ROWS=block_stride_rows,
            NUM_TOPK_TOKENS=topk_indices.shape[1],
            return_valid_counts=True,
        )
        out, _, lse = self.kernel(
            query,
            rows.unsqueeze(1),
            local_indices.unsqueeze(1),
            self.scale,
            None,
            valid_counts,
        )
        # Rows where this rank owns none of the top-k get LSE +inf and output 0
        # from the kernel; every DCP combine reads +inf as -inf (weight 0).
        # No empty-shard mask (seq_lens/query_start_loc): the +inf LSE already
        # gives those rows weight 0, and the combines default both to None.
        return self.dcp_manager.combine(out, lse)  # ty: ignore[missing-argument]


def _workspace_rows(
    chunk: SparseMQAPrefillChunk, page_size: int, block_stride_rows: int
) -> torch.Tensor:
    """The cache row of each workspace row: position p of a request sits at
    workspace_starts + p."""
    device = chunk.seq_lens.device
    requests = torch.repeat_interleave(
        torch.arange(chunk.seq_lens.shape[0], device=device),
        chunk.seq_lens,
        output_size=chunk.num_rows,
    )
    positions = (
        torch.arange(chunk.num_rows, device=device) - chunk.workspace_starts[requests]
    )
    blocks = chunk.block_table[requests, positions // page_size]
    return (blocks * block_stride_rows + positions % page_size).to(torch.int32)


if "MISTRAL_SPARSE_MQA" not in AttentionBackendEnum._member_map_:
    register_backend("MISTRAL_SPARSE_MQA")(MistralSparseMQABackend)


class MistralSparseMQAAttention(nn.Module):
    """Sparse MQA (DSA) attention layer for Mistral Large 5 (NoPE)."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        has_indexer: bool,
        topk_indices_buffer: torch.Tensor,
        prefix: str,
        reduce_results: bool = True,
        index_group_builder: SparseMLAIndexGroupBuilder | None = None,
    ) -> None:
        super().__init__()
        quant_config = vllm_config.quant_config
        cache_config = vllm_config.cache_config
        hidden_size = config.hidden_size
        total_num_heads = config.num_attention_heads
        total_num_kv_heads = config.num_key_value_heads
        head_dim = getattr(config, "head_dim", hidden_size // total_num_heads)
        v_head_dim = getattr(config, "v_head_dim", None) or head_dim

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            head_dim,
            total_num_heads,
            total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
            v_head_size=v_head_dim,
        )
        self.num_heads = self.qkv_proj.num_heads
        self.num_kv_heads = self.qkv_proj.num_kv_heads
        self.head_dim = head_dim
        self.v_head_dim = v_head_dim
        self.q_size = self.num_heads * head_dim
        self.kv_size = self.num_kv_heads * head_dim
        self.v_size = self.num_kv_heads * v_head_dim
        self.scaling = head_dim**-0.5

        self.o_proj = RowParallelLinear(
            total_num_heads * v_head_dim,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        self.indexer: MistralLarge5Indexer | None = (
            MistralLarge5Indexer(
                vllm_config=vllm_config,
                config=config,
                topk_indices_buffer=topk_indices_buffer,
                prefix=f"{prefix}.indexer",
            )
            if has_indexer
            else None
        )

        hisparse = index_group_builder is not None
        self.attn = (HiSparseMQAAttention if hisparse else Attention)(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            head_size_v=self.v_head_dim,
            prefix=f"{prefix}.attn",
            attn_type=AttentionType.DECODER,
            attn_backend=(
                MistralSparseMQAHiSparseBackend if hisparse else MistralSparseMQABackend
            ),
        )
        self.attn.register_buffer(
            "topk_indices_buffer", topk_indices_buffer, persistent=False
        )
        self.hisparse_attn: HiSparseMQAAttention | None = None
        if isinstance(self.attn, HiSparseMQAAttention):
            assert index_group_builder is not None
            self.attn.join_index_group(index_group_builder, has_indexer, vllm_config)
            self.hisparse_attn = self.attn

    def forward(
        self,
        hidden_states: torch.Tensor | QuantizedActivation,
        normed_hidden_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        query, key, value = qkv.split([self.q_size, self.kv_size, self.v_size], dim=-1)
        if self.hisparse_attn is not None:
            self.hisparse_attn.prepare_for_batch()
        if self.indexer is not None:
            indexer_input = (
                normed_hidden_states
                if normed_hidden_states is not None
                else hidden_states
            )
            assert isinstance(indexer_input, torch.Tensor)
            self.indexer(indexer_input)
        if self.hisparse_attn is not None:
            self.hisparse_attn.set_logical_topk_ready()
        attn_output = self.attn(query, key, value)
        output, _ = call_row_parallel(self.o_proj, attn_output)
        return output
