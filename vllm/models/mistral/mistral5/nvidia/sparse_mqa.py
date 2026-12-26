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
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, cast

import numpy as np
import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm import _custom_ops as ops
from vllm.config import (
    CUDAGraphMode,
    VllmConfig,
    get_current_vllm_config,
    get_current_vllm_config_or_none,
)
from vllm.config.cache import CacheDType
from vllm.distributed.parallel_state import get_dcp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.models.mistral.mistral5.nvidia.indexer import Mistral5Indexer
from vllm.models.mistral.mistral5.nvidia.sp_residual import call_row_parallel
from vllm.models.mistral.mistral5.nvidia.sparse_mqa_fp8_cache import (
    FP8_ROW_BYTES,
    write_fp8_rows,
)
from vllm.models.mistral.mistral5.nvidia.sparse_mqa_triton import (
    triton_sparse_mqa_fp8_fwd,
    triton_sparse_mqa_fp8_gather_bf16,
    triton_sparse_mqa_fwd,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import async_tensor_h2d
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
    triton_filter_and_convert_dcp_index,
)
from vllm.v1.attention.backends.registry import (
    AttentionBackendEnum,
    register_backend,
)
from vllm.v1.attention.backends.utils import (
    split_decodes_and_prefills,
    split_prefill_chunks,
)
from vllm.v1.attention.ops.cp_common import symm_mem_available
from vllm.v1.attention.ops.dcp import MLADCPManager
from vllm.v1.attention.ops.dcp_shardq.context import (
    DcpShardQContext,
    DcpShardQPlanner,
    make_dcp_shardq_planner,
    reserve_dcp_shardq,
)
from vllm.v1.attention.ops.shardq import (
    ShardQMetadata,
    ShardQSplit,
    allocate_shardq_buffers,
    build_shardq_split,
    shard_q,
    unshard_out,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)

_HEAD_SIZE = 256
_MAX_NUM_HEADS = 128


def _use_dcp_shardq(
    vllm_config: VllmConfig | None,
    num_heads: int,
    dcp_world_size: int,
    kv_sharing_target_layer_name: str | None,
) -> bool:
    if vllm_config is None or dcp_world_size <= 1:
        return False
    parallel_config = vllm_config.parallel_config
    tp_size = parallel_config.tensor_parallel_size
    cudagraph_mode = vllm_config.compilation_config.cudagraph_mode
    kv_transfer_config = vllm_config.kv_transfer_config
    decode_instance = (
        kv_transfer_config is not None and kv_transfer_config.kv_role == "kv_consumer"
    )
    return (
        vllm_config.attention_config.sparse_mla_shard_q
        and vllm_config.attention_config.hisparse_config is None
        and kv_sharing_target_layer_name is None
        and not decode_instance
        and dcp_world_size == tp_size
        and num_heads * tp_size <= _MAX_NUM_HEADS
        and current_platform.is_device_capability_family(100)
        and symm_mem_available
        and parallel_config.cp_kv_cache_interleave_size == 1
        and parallel_config.dcp_comm_backend == "a2a"
        and parallel_config.prefill_context_parallel_size == 1
        and cudagraph_mode.mixed_mode() != CUDAGraphMode.FULL
    )


def _model_uses_dcp_shardq(vllm_config: VllmConfig) -> bool:
    """Decide DCP ShardQ once across every SparseMQA layer in the model."""
    layers = [
        layer
        for layer in vllm_config.compilation_config.static_forward_context.values()
        if isinstance(getattr(layer, "impl", None), SparseMQAImpl)
    ]
    return bool(layers) and all(
        layer.impl.use_shardq and layer.impl.shardq_index_entry_bytes > 0
        for layer in layers
    )


def _build_shardq_metadata(
    split: ShardQSplit,
    token_to_req: torch.Tensor,
    device: torch.device,
    gathered_context: DcpShardQContext | None = None,
) -> tuple[ShardQMetadata, torch.Tensor]:
    num_decode_tokens = split.num_decode_tokens
    shardq = ShardQMetadata(
        num_decode_tokens=num_decode_tokens,
        num_tokens_per_rank=split.num_tokens_per_rank.tolist(),
        sequence_parallel=split.sequence_parallel,
        token_ids=async_tensor_h2d(split.token_ids, device=device),
        local_token_ids_cpu=split.local_token_ids,
        rank_offsets=async_tensor_h2d(
            np.r_[0, np.cumsum(split.num_tokens_per_rank)], device=device
        ),
        gathered_context=gathered_context,
    )
    shardq_token_to_req = token_to_req[shardq.local_token_ids + num_decode_tokens]
    return shardq, shardq_token_to_req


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
    if current_platform.is_cuda() and current_platform.is_device_capability_family(100):
        return _ROWS_PER_PREFILL_QUERY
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
    shardq: ShardQMetadata | None = None
    shardq_token_to_req: torch.Tensor | None = None

    @property
    def dcp_gathered_context(self) -> DcpShardQContext | None:
        return None if self.shardq is None else self.shardq.gathered_context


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
        self.dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        self.supports_draft_decode_metadata_update = (
            vllm_config.parallel_config.prefill_context_parallel_size == 1
        )
        max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.token_to_req_buffer = torch.empty(
            max_num_batched_tokens,
            dtype=torch.int32,
            device=device,
        )
        self.arange_buffer = torch.arange(
            max_num_batched_tokens,
            dtype=torch.int32,
            device=device,
        )
        self.is_fp8 = kv_cache_spec.dtype == torch.uint8
        if self.is_fp8:
            self.workspace_rows = _prefill_workspace_rows(vllm_config)
            local_heads = vllm_config.model_config.get_num_attention_heads(
                vllm_config.parallel_config
            )
            self.rows_per_prefill_query = _rows_per_prefill_query(local_heads)

        layers = vllm_config.compilation_config.static_forward_context
        self.dcp_shardq: DcpShardQPlanner | None = None
        if self.dcp_size > 1 and _model_uses_dcp_shardq(vllm_config):
            self.dcp_shardq = make_dcp_shardq_planner(
                kv_cache_spec, layers[layer_names[0]], device
            )
        self.use_shardq = self.dcp_shardq is not None
        if self.is_fp8 or self.use_shardq:
            self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)

    def update_draft_decode_metadata(self, metadata: SparseMQAMetadata) -> None:
        num_tokens = metadata.num_actual_tokens
        if num_tokens == 0:
            return
        # block_table and slot_mapping view persistent runner buffers updated in
        # place inside the fused graph; token_to_req views a builder scratch
        # buffer overwritten by eager build() calls, so restore [0..B-1].
        metadata.token_to_req[:num_tokens].copy_(self.arange_buffer[:num_tokens])

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> SparseMQAMetadata:
        # Under DCP the attention is only exact if the indexer merged its
        # per-rank top-k into a global one, which it does when decode rows carry
        # DCP-local seq lens (indexer builder: global_seq_lens = seq_lens).
        # Without them each rank would attend its own local top-k.
        assert (
            self.dcp_size == 1 or common_attn_metadata.dcp_local_seq_lens is not None
        ), f"DCP={self.dcp_size} requires dcp_local_seq_lens"
        token_to_req = common_attn_metadata.token_to_req_indices(
            self.token_to_req_buffer
        )
        metadata = SparseMQAMetadata(
            num_actual_tokens=common_attn_metadata.num_actual_tokens,
            block_table=common_attn_metadata.block_table_tensor,
            slot_mapping=common_attn_metadata.slot_mapping,
            token_to_req=token_to_req,
        )
        if (
            self.dcp_shardq is not None
            and (
                shardq_split := build_shardq_split(
                    common_attn_metadata, self.vllm_config
                )
            )
            is not None
        ):
            gathered_context = self.dcp_shardq(common_attn_metadata, shardq_split)
            if gathered_context is not None:
                shardq, shardq_token_to_req = _build_shardq_metadata(
                    shardq_split, token_to_req, self.device, gathered_context
                )
                return replace(
                    metadata,
                    shardq=shardq,
                    shardq_token_to_req=shardq_token_to_req,
                )
        # The workspace route reads whole contexts, which DCP shards.
        if not self.is_fp8 or self.dcp_size > 1:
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
        self.shardq_index_entry_bytes = 0
        self.use_shardq = _use_dcp_shardq(
            get_current_vllm_config_or_none(),
            num_heads,
            self.dcp_world_size,
            kv_sharing_target_layer_name,
        )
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
            if self.use_shardq and _model_uses_dcp_shardq(get_current_vllm_config()):
                reserve_dcp_shardq(layer, query.device)
            return output.fill_(0)
        num_tokens = attn_metadata.num_actual_tokens
        query, output = query[:num_tokens], output[:num_tokens]
        topk_indices = cast("Any", layer).topk_indices_buffer[:num_tokens]
        page_size = kv_cache.shape[2]
        rows, block_stride_rows = flat_kv_row_view(kv_cache[:, 0], page_size)
        if attn_metadata.shardq is not None:
            output.copy_(
                self._forward_shardq(
                    layer,
                    query,
                    key[:num_tokens],
                    value[:num_tokens],
                    kv_cache,
                    rows,
                    attn_metadata,
                    page_size,
                    block_stride_rows,
                )
            )
            return output
        if self.dcp_world_size > 1:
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

    def _forward_shardq(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        rows: torch.Tensor,
        attn_metadata: SparseMQAMetadata,
        page_size: int,
        block_stride_rows: int,
    ) -> torch.Tensor:
        """DCP gathered-context ShardQ prefill path."""
        shardq = attn_metadata.shardq
        assert shardq is not None and attn_metadata.shardq_token_to_req is not None
        gathered_context = shardq.gathered_context
        assert gathered_context is not None
        num_decode_tokens = shardq.num_decode_tokens
        topk_buf = cast("Any", layer).topk_indices_buffer

        mla_view = gathered_context.mla_view(kv_cache[:, 0].view(torch.uint8)).view(
            kv_cache.dtype
        )
        self.do_kv_cache_update(
            cast("torch.nn.Module", layer),
            key[num_decode_tokens:],
            value[num_decode_tokens:],
            mla_view.unsqueeze(1),
            gathered_context.slot_mapping,
        )
        attn_page_size = gathered_context.block_size
        attn_rows, attn_block_stride_rows = flat_kv_row_view(mla_view, attn_page_size)

        if query.shape[0] and not query[0].is_contiguous():
            query = query.contiguous()
        decode_q, local_q = shard_q(query, shardq)

        decode_out: torch.Tensor | None = None
        if decode_q.shape[0]:
            decode_out = self._forward_dcp(
                decode_q,
                rows,
                attn_metadata.token_to_req[:num_decode_tokens],
                attn_metadata.block_table,
                topk_buf[:num_decode_tokens],
                page_size,
                block_stride_rows,
            )

        local_topk = topk_buf[num_decode_tokens : num_decode_tokens + local_q.shape[0]]
        local_indices, local_valid = triton_convert_req_index_to_global_index(
            attn_metadata.shardq_token_to_req,
            gathered_context.block_table,
            local_topk,
            BLOCK_SIZE=attn_page_size,
            BLOCK_STRIDE_ROWS=attn_block_stride_rows,
            NUM_TOPK_TOKENS=local_topk.shape[1],
            return_valid_counts=True,
        )
        local_out = torch.empty_like(local_q)
        self.kernel(
            local_q,
            attn_rows.unsqueeze(1),
            local_indices.unsqueeze(1),
            self.scale,
            None,
            local_valid,
            local_out,
        )
        return unshard_out(local_out, shardq, decode_out)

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
    """Sparse MQA (DSA) attention layer for Mistral 5 (NoPE)."""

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

        self.indexer: Mistral5Indexer | None = (
            Mistral5Indexer(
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
        if (
            isinstance(self.attn.impl, SparseMQAImpl)
            and self.attn.impl.use_shardq
            and self.indexer is not None
            and self.indexer.k_cache.dtype == torch.uint8
        ):
            model_dtype = cast("torch.dtype", vllm_config.model_config.dtype)
            allocate_shardq_buffers(
                vllm_config,
                self.num_heads,
                self.head_dim,
                self.v_head_dim,
                model_dtype,
                model_dtype,
            )
            self.indexer.k_cache.shardq_layer_name = self.attn.layer_name
            self.attn.impl.shardq_index_entry_bytes = self.indexer.k_cache.head_dim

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
        output, _ = call_row_parallel(self.o_proj, attn_output)
        return output
