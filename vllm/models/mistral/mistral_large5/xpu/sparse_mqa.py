# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Top-k sparse attention for MQA layers with K and V of head size 256.

The layer's DSA indexer writes, for every query token, the request-relative
token positions to attend to into `layer.topk_indices_buffer`
(`[tokens, topk]` int32, -1 padded). This backend stores
each token's K and V as one `[K | V]` row of an ordinary paged cache and
runs Triton sparse-MQA kernels (`sparse_mqa_triton`):
scores use the K half of each selected row, and the output is the
softmax-weighted sum of the V halves.

With `kv_cache_dtype="fp8_ds_mla"` (for checkpoints trained with an FP8 KV
cache, `dsa.fp8_kv_cache`), a row is 528 bytes of FP8 K and V with their
per-128 power-of-two scales (see `sparse_mqa_fp8_cache`). Decodes run the
Triton FP8 sparse MQA kernel, whose power-of-two scales keep its bf16
matmuls exact. Prefills with enough queries for their context dequantize it
once into a bf16 workspace and run the bf16 kernel on it: their queries share
most rows, so dequantizing per query would redo the same work many times.
"""

from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, cast

import numpy as np
import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm import _custom_ops as ops
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.models.mistral.mistral_large5.xpu.indexer import MistralLarge5Indexer
from vllm.models.mistral.mistral_large5.xpu.sparse_mqa_fp8_cache import (
    FP8_ROW_BYTES,
    write_fp8_rows,
)
from vllm.models.mistral.mistral_large5.xpu.sparse_mqa_triton import (
    triton_sparse_mqa_fp8_fwd,
    triton_sparse_mqa_fp8_gather_bf16,
    triton_sparse_mqa_fwd,
)
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionLayer,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.mla.sparse_utils import (
    align_blocks_to_rows,
    flat_kv_row_view,
    triton_convert_req_index_to_global_index,
)
from vllm.v1.attention.backends.registry import (
    AttentionBackendEnum,
    register_backend,
)
from vllm.v1.attention.backends.utils import (
    split_decodes_and_prefills,
    split_prefill_chunks,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.workspace import current_workspace_manager

_HEAD_SIZE = 256
_MAX_NUM_HEADS = 128


# Prefill crossover threshold (context rows per query) above which running the
# FP8 sparse MQA kernel directly beats dequantizing the selected context into
# the BF16 workspace first.
_ROWS_PER_PREFILL_QUERY = 256
# On Hopper (SM90) the FP8-vs-BF16 Triton prefill delta follows the head-tile
# schedule: ~160 rows/query for <=32 heads (1 tile, 4 warps) and ~560
# rows/query per 64-head tile (8 warps: ~560 for 33..64 heads, ~1120 for
# 65..128 heads).
_HOPPER_SMALL_HEAD_ROWS_PER_QUERY = 160
_HOPPER_ROWS_PER_64HEAD_TILE = 560


def _rows_per_prefill_query(num_heads: int) -> int:
    if num_heads <= 32:
        return _HOPPER_SMALL_HEAD_ROWS_PER_QUERY
    return _HOPPER_ROWS_PER_64HEAD_TILE * ((num_heads + 63) // 64)


def num_fp8_prefills(
    query_lens: np.ndarray,
    seq_lens: np.ndarray,
    rows_per_prefill_query: int = _ROWS_PER_PREFILL_QUERY,
) -> int:
    """How many of the prefill requests, sorted by query length as vLLM orders
    the batch, should run on the FP8 kernel rather than on the workspace: the
    split that saves the most estimated time, as the two routes must cover
    contiguous tokens."""
    saved = query_lens.astype(np.int64) * rows_per_prefill_query - seq_lens
    # Time saved by putting requests i and later on the workspace.
    suffix = np.concatenate((np.cumsum(saved[::-1])[::-1], [0]))
    return int(np.argmax(suffix))


def _prefill_workspace_rows(vllm_config: VllmConfig) -> int:
    """Rows of the bf16 prefill workspace, sized as sparse MLA's."""
    factor = vllm_config.attention_config.sparse_mla_prefill_workspace_factor
    assert factor is not None
    return vllm_config.model_config.max_model_len * factor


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
        return True

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_kv_connector(cls) -> bool:
        return True


@dataclass
class SparseMQAPrefillChunk:
    """Prefill requests whose contexts fit the bf16 workspace together."""

    tokens: slice
    requests: slice  # of the batch's requests
    block_table: torch.Tensor  # [requests, max blocks]
    seq_lens: torch.Tensor  # [requests]
    workspace_starts: torch.Tensor  # [requests], from 0 in each chunk
    num_rows: int  # context rows of all its requests
    # Cache row of each workspace row, set by the group's first layer.
    rows: torch.Tensor | None = field(default=None, compare=False)


@dataclass
class SparseMQAPrefill:
    request_ids: torch.Tensor  # [tokens] int32: prefill request, -1 for decodes
    workspace_starts: torch.Tensor  # [prefill requests], from 0 in each chunk
    chunks: list[SparseMQAPrefillChunk]


@dataclass
class SparseMQAMetadata(AttentionMetadata):
    num_actual_tokens: int
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    token_to_req: torch.Tensor
    # FP8 cache only: tokens on the FP8 kernel come first (decodes and short
    # prefills of long contexts), then those on the workspace.
    num_fp8_tokens: int = 0
    prefill: SparseMQAPrefill | None = None


class SparseMQAMetadataBuilder(AttentionMetadataBuilder[SparseMQAMetadata]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    supports_update_block_table = True

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.token_to_req_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            dtype=torch.int32,
            device=device,
        )
        self.is_fp8 = kv_cache_spec.dtype == torch.uint8
        if self.is_fp8:
            self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
            self.workspace_rows = _prefill_workspace_rows(vllm_config)
            local_heads = vllm_config.model_config.get_num_attention_heads(
                vllm_config.parallel_config
            )
            self.rows_per_prefill_query = _rows_per_prefill_query(local_heads)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> SparseMQAMetadata:
        metadata = SparseMQAMetadata(
            num_actual_tokens=common_attn_metadata.num_actual_tokens,
            block_table=common_attn_metadata.block_table_tensor,
            slot_mapping=common_attn_metadata.slot_mapping,
            token_to_req=common_attn_metadata.token_to_req_indices(
                self.token_to_req_buffer
            ),
        )
        if not self.is_fp8:
            return metadata
        assert self.reorder_batch_threshold is not None
        # Decodes always take the FP8 kernel, so CUDA graphs of uniform decode
        # batches never capture the workspace route.
        num_decodes, num_prefills, _, _ = split_decodes_and_prefills(
            common_attn_metadata, decode_threshold=self.reorder_batch_threshold
        )
        query_start_loc = common_attn_metadata.query_start_loc_cpu.numpy()
        if num_prefills:
            # Precise for prefill requests, without a device sync.
            seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
            assert seq_lens_cpu is not None
            prefills = slice(num_decodes, num_decodes + num_prefills)
            num_short = num_fp8_prefills(
                np.diff(query_start_loc[num_decodes : prefills.stop + 1]),
                seq_lens_cpu[prefills].numpy(),
                self.rows_per_prefill_query,
            )
            num_decodes += num_short
            num_prefills -= num_short
        # Requests [0, num_decodes) now run on the FP8 kernel.
        num_fp8_tokens = int(query_start_loc[num_decodes])
        return replace(
            metadata,
            num_fp8_tokens=num_fp8_tokens,
            prefill=self._build_prefill(
                common_attn_metadata, num_decodes, num_prefills, num_fp8_tokens
            )
            if num_prefills
            else None,
        )

    def _build_prefill(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        first_prefill: int,
        num_prefills: int,
        num_fp8_tokens: int,
    ) -> SparseMQAPrefill:
        """Group the prefill requests into chunks whose contexts fit the
        workspace, each request's context at its offset in its chunk."""
        query_start_loc = common_attn_metadata.query_start_loc_cpu.numpy()
        # Precise for prefill requests, without a device sync.
        seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
        assert seq_lens_cpu is not None
        requests = slice(first_prefill, first_prefill + num_prefills)
        prefill_seq_lens = seq_lens_cpu[requests]
        query_lens = np.diff(query_start_loc[first_prefill : requests.stop + 1])

        num_tokens = common_attn_metadata.num_actual_tokens
        request_ids_cpu = torch.full((num_tokens,), -1, dtype=torch.int32)
        request_ids_cpu[num_fp8_tokens : num_fp8_tokens + query_lens.sum()] = (
            torch.from_numpy(
                np.repeat(np.arange(num_prefills, dtype=np.int32), query_lens)
            )
        )
        starts_cpu = torch.zeros(num_prefills, dtype=torch.int32)
        starts_cpu[1:] = torch.cumsum(prefill_seq_lens[:-1], dim=0)
        workspace_starts = torch.empty(
            num_prefills, dtype=torch.int32, device=self.device
        )
        chunks = []
        for start, end in split_prefill_chunks(prefill_seq_lens, self.workspace_rows):
            starts_cpu[start:end] -= starts_cpu[start].item()
            chunk_requests = slice(first_prefill + start, first_prefill + end)
            chunks.append(
                SparseMQAPrefillChunk(
                    tokens=slice(
                        int(query_start_loc[chunk_requests.start]),
                        int(query_start_loc[chunk_requests.stop]),
                    ),
                    requests=chunk_requests,
                    block_table=common_attn_metadata.block_table_tensor[chunk_requests],
                    seq_lens=common_attn_metadata.seq_lens[chunk_requests],
                    workspace_starts=workspace_starts[start:end],
                    num_rows=int(prefill_seq_lens[start:end].sum()),
                )
            )
        workspace_starts.copy_(starts_cpu.pin_memory(), non_blocking=True)
        return SparseMQAPrefill(
            request_ids=request_ids_cpu.pin_memory().to(self.device, non_blocking=True),
            workspace_starts=workspace_starts,
            chunks=chunks,
        )

    def update_block_table(
        self,
        metadata: SparseMQAMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> SparseMQAMetadata:
        prefill = metadata.prefill
        if prefill is not None:
            prefill = replace(
                prefill,
                chunks=[
                    replace(chunk, block_table=blk_table[chunk.requests], rows=None)
                    for chunk in prefill.chunks
                ],
            )
        return replace(
            metadata, block_table=blk_table, slot_mapping=slot_mapping, prefill=prefill
        )


class SparseMQAImpl(AttentionImpl[SparseMQAMetadata]):
    supports_dcp: bool = False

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
        if self.dcp_world_size > 1:
            raise NotImplementedError("SPARSE_MQA on XPU supports no DCP")
        if num_heads > _MAX_NUM_HEADS:
            raise NotImplementedError(
                f"SPARSE_MQA supports at most {_MAX_NUM_HEADS} heads per rank"
            )
        self.is_fp8 = kv_cache_dtype == "fp8_ds_mla"
        self.kernel = triton_sparse_mqa_fwd
        self.fp8_kv_cache_scale_floor = 0.0
        if self.is_fp8:
            self.kernel = triton_sparse_mqa_fp8_fwd
            self.dequantize_rows = triton_sparse_mqa_fp8_gather_bf16
            vllm_config = get_current_vllm_config()
            self.prefill_kernel = triton_sparse_mqa_fwd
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

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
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
        page_size = kv_cache.shape[2]
        rows, block_stride_rows = flat_kv_row_view(kv_cache[:, 0], page_size)
        # Prefill tokens select rows of their chunk's workspace.
        prefill = attn_metadata.prefill
        global_indices, valid_counts = triton_convert_req_index_to_global_index(
            attn_metadata.token_to_req[:num_tokens],
            attn_metadata.block_table,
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
            return output
        fp8 = slice(attn_metadata.num_fp8_tokens)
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
        return output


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

        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            head_size_v=self.v_head_dim,
            prefix=f"{prefix}.attn",
            attn_type=AttentionType.DECODER,
            attn_backend=MistralSparseMQABackend,
        )
        self.attn.register_buffer(
            "topk_indices_buffer", topk_indices_buffer, persistent=False
        )

    def forward(
        self,
        hidden_states: torch.Tensor | QuantizedActivation,
        normed_hidden_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        query, key, value = qkv.split([self.q_size, self.kv_size, self.v_size], dim=-1)
        if self.indexer is not None:
            indexer_input = (
                normed_hidden_states
                if normed_hidden_states is not None
                else hidden_states
            )
            assert isinstance(indexer_input, torch.Tensor)
            self.indexer(indexer_input)
        attn_output = self.attn(query, key, value)
        output, _ = self.o_proj(attn_output)
        return output
