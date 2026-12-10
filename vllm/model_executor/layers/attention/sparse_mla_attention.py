# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared MHA implementation and metadata builder for sparse MLA backends."""

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from shutil import which
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeVar

import numpy as np
import torch

from vllm import _custom_ops as ops
from vllm.config import CUDAGraphMode, get_current_vllm_config
from vllm.distributed import (
    get_dcp_group,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.mla_attention import (
    MLAAttention,
    MLACommonBaseImpl,
    MLACommonDecodeMetadata,
    MLACommonMetadata,
    MLACommonPrefillMetadata,
    accumulate_mla_context_chunk,
    align_mla_chunked_context_workspace_size,
    build_mla_chunked_context_metadata,
    get_mla_dims,
    init_mla_context_partial,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.flashinfer import has_flashinfer
from vllm.utils.torch_utils import (
    PIN_MEMORY,
    async_tensor_h2d,
    np_to_pinned_tensor,
)
from vllm.v1.attention.backend import AttentionLayer, AttentionMetadataBuilder
from vllm.v1.attention.backends.fa_utils import get_flash_attn_version
from vllm.v1.attention.backends.mla.index_group import (
    HiSparseMLAIndexGroup,
    SparseMLAIndexGroup,
    SparseMLAIndexGroupBuilder,
)
from vllm.v1.attention.backends.mla.sparse_utils import (
    SparseMLAPrefillRoute,
    flat_kv_row_view,
    triton_convert_req_index_to_global_index,
    triton_filter_and_convert_dcp_index,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.attention.ops.cp_common import symm_mem_available
from vllm.v1.attention.ops.dcp import MLADCPManager
from vllm.v1.attention.ops.merge_attn_states import merge_attn_states
from vllm.v1.attention.ops.shardq import (
    ShardQMetadata,
    ShardQSplit,
    build_shardq_split,
)
from vllm.v1.hisparse.runtime import (
    HiSparsePrefillStagingPlan,
    build_hisparse_prefill_staging_plan,
    hisparse_staging_block_capacity,
)
from vllm.v1.kv_cache_interface import is_quantized_kv_cache

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.layers.linear import ColumnParallelLinear
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.attention.ops.dcp_shardq.context import (
        DcpShardQContext,
        DcpShardQPlanner,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec

logger = init_logger(__name__)

GLOBAL_TOPK_MASK_MAX_BYTES = 128 * 1024 * 1024  # 128 MiB


def _topk_mask_shape(
    batch_size: int,
    max_query_len: int,
    max_key_len: int,
    reserve_key_starts_word: bool = False,
) -> tuple[int, int, int]:
    """Shape of a bit-packed top-k mask, shared by every site that builds one."""
    tile_m = 128 if max_query_len <= 128 else 256
    padded_q_len = triton.cdiv(max_query_len, tile_m) * tile_m
    num_words = triton.cdiv(max_key_len, 32) + int(reserve_key_starts_word)
    num_words = triton.cdiv(num_words, 4) * 4
    return batch_size, padded_q_len, num_words


def _masked_mha_workspace_fits(
    batch_size: int,
    max_query_len: int,
    max_context_chunk_seq_len: int,
    workspace_numel: int,
) -> bool:
    """Return whether the suffix and per-context-chunk masks fit the workspace.

    The global mask is excluded: it always needs more, and has its own check.
    """
    max_key_len = max(max_query_len, max_context_chunk_seq_len)
    needed = math.prod(_topk_mask_shape(batch_size, max_query_len, max_key_len))
    return needed <= workspace_numel


_MaskedMHARanges = tuple[tuple[int, int], ...]

_MASKED_MHA_THRESHOLDS: dict[
    tuple[int, int],
    dict[str, dict[int, tuple[_MaskedMHARanges, _MaskedMHARanges | None]]],
] = {
    (192, 128): {
        "FLASHMLA_SPARSE": {
            1: (((2048, 1536), (4096, 4096)), None),
            2: (((2048, 512), (4096, 1024), (8192, 4096)), None),
            4: (
                ((2048, 512), (4096, 1024), (8192, 1536), (16384, 8192)),
                None,
            ),
            8: (
                (
                    (2048, 512),
                    (4096, 512),
                    (8192, 1024),
                    (16384, 2048),
                    (32768, 16384),
                ),
                None,
            ),
        },
        "FLASHINFER_MLA_SPARSE": {
            8: (
                (
                    (2048, 512),
                    (4096, 1024),
                    (8192, 1024),
                    (16384, 2048),
                    (32768, 32768),
                ),
                None,
            ),
        },
    },
    (256, 256): {
        "FLASHMLA_SPARSE": {
            1: (((8 * 1024, 0),), ()),
            2: (
                ((20 * 1024, 0),),
                ((6 * 1024, 4 * 1024), (10 * 1024, 8 * 1024)),
            ),
            4: (
                ((48 * 1024, 0),),
                (
                    (8 * 1024, 4 * 1024),
                    (16 * 1024, 8 * 1024),
                    (24 * 1024, 16 * 1024),
                    (34 * 1024, 32 * 1024),
                ),
            ),
            8: (
                ((112 * 1024, 0),),
                (
                    (8 * 1024, 4 * 1024),
                    (16 * 1024, 8 * 1024),
                    (32 * 1024, 16 * 1024),
                    (48 * 1024, 32 * 1024),
                ),
            ),
        },
        "FLASHINFER_MLA_SPARSE": {
            4: (
                ((36 * 1024, 0),),
                (
                    (12 * 1024, 4 * 1024),
                    (16 * 1024, 8 * 1024),
                    (24 * 1024, 16 * 1024),
                    (28 * 1024, 24 * 1024),
                ),
            ),
            8: (
                ((64 * 1024, 0),),
                (
                    (20 * 1024, 4 * 1024),
                    (24 * 1024, 8 * 1024),
                    (32 * 1024, 16 * 1024),
                    (48 * 1024, 32 * 1024),
                    (56 * 1024, 40 * 1024),
                    (64 * 1024, 48 * 1024),
                    (72 * 1024, 56 * 1024),
                ),
            ),
        },
    },
}


def _use_masked_mha(
    *,
    backend_name: str,
    tensor_parallel_size: int,
    qk_head_dim: int,
    v_head_dim: int,
    query_len: int,
    seq_len: int,
    has_context: bool,
) -> bool:
    if backend_name == "FLASH_ATTN_MLA_SPARSE_FA4":
        # Its prefill batches run on FlashInfer's kernel, so it shares those rows.
        backend_name = "FLASHINFER_MLA_SPARSE"
    thresholds = (
        _MASKED_MHA_THRESHOLDS.get((qk_head_dim, v_head_dim), {})
        .get(backend_name, {})
        .get(tensor_parallel_size)
    )
    if thresholds is None:
        return False
    pure_prefill_ranges, context_ranges = thresholds
    ranges = pure_prefill_ranges
    if has_context and context_ranges is not None:
        ranges = context_ranges
    for max_seq_len, min_query_len in ranges:
        if seq_len <= max_seq_len:
            return query_len >= min_query_len
    return False


def _is_masked_mha_available(
    num_heads_total: int,
    kv_lora_rank: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    v_head_dim: int,
    kv_cache_dtype: str,
) -> bool:
    """Check if masked MHA can ever fire for this model configuration."""
    if not current_platform.is_device_capability_family(100):
        return False
    model_dims = (
        num_heads_total,
        kv_lora_rank,
        qk_nope_head_dim,
        qk_rope_head_dim,
        v_head_dim,
    )
    if model_dims not in (
        (128, 512, 128, 64, 128),
        (64, 512, 192, 64, 256),
        # GLM-5.3-Flash: NoPE, qk_head_dim 256 == the (192, 64, 256) kernel.
        (64, 512, 256, 0, 256),
    ):
        return False
    fa_version = get_flash_attn_version(
        head_size=qk_nope_head_dim + qk_rope_head_dim, head_size_v=v_head_dim
    )
    return fa_version == 4 and not is_quantized_kv_cache(kv_cache_dtype)


@dataclass
class SparseMLAPrefillMetadata(MLACommonPrefillMetadata):
    host_staging_plan: HiSparsePrefillStagingPlan | None = None
    route: SparseMLAPrefillRoute = field(kw_only=True)


@dataclass(kw_only=True)
class SparseMLACommonMetadata(MLACommonMetadata[MLACommonDecodeMetadata]):
    block_table: torch.Tensor
    req_id_per_token: torch.Tensor
    seq_lens: torch.Tensor | None = None
    block_size: int = 64
    topk_tokens: int = 2048
    num_decodes: int = 0
    num_prefills: int = 0
    num_decode_tokens: int = 0
    decode_max_query_len: int = 0
    prefill_max_seq_len: int = 0
    prefill: SparseMLAPrefillMetadata | None = None
    cp_kv_cache_interleave_size: int = 1
    # Index of the first query token's top-k in the top-k buffer.
    topk_start: int = 0
    # The KV cache holds every DCP rank's KV shard (a DCP ShardQ step's
    # gathered context), so the top-k converts without the DCP filter.
    kv_gathered: bool = False
    # The gathered context itself (ShardQ v2 attends it per request group and
    # in its rank-major layout).
    dcp_context: "DcpShardQContext | None" = None


T = TypeVar("T", bound=SparseMLACommonMetadata)


def build_shardq_metadata(
    split: ShardQSplit,
    metadata: SparseMLACommonMetadata,
    device: torch.device,
    gathered_context: "DcpShardQContext | None" = None,
) -> ShardQMetadata:
    """This step's ShardQ, with `metadata` narrowed to this rank's tokens.
    Under DCP, those tokens attend the step's `gathered_context`."""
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
    if gathered_context is not None:
        # These tokens attend the gathered context instead of the DCP-local
        # cache.
        metadata = replace(
            metadata,
            block_table=gathered_context.block_table,
            block_size=gathered_context.block_size,
            kv_gathered=True,
            dcp_context=gathered_context,
        )
    # The indexer wrote these tokens' top-k compactly after the decodes.
    shardq.attn_metadata = replace(
        metadata,
        num_decodes=0,
        num_decode_tokens=0,
        req_id_per_token=metadata.req_id_per_token[
            shardq.local_token_ids + num_decode_tokens
        ],
        topk_start=num_decode_tokens,
    )
    return shardq


class SparseMLACommonMetadataBuilder(AttentionMetadataBuilder[T]):
    metadata_cls: type[T]
    require_uniform_decodes: ClassVar[bool] = False

    def __init__(
        self,
        kv_cache_spec: "AttentionSpec",
        layer_names: list[str],
        vllm_config: "VllmConfig",
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.vllm_config = vllm_config
        self.device = device
        self.model_config = vllm_config.model_config
        self.mla_dims = get_mla_dims(self.model_config)
        self.topk_tokens: int = vllm_config.model_config.hf_text_config.index_topk
        self.req_id_per_token_buffer = torch.empty(
            (vllm_config.scheduler_config.max_num_batched_tokens,),
            dtype=torch.int32,
            device=device,
        )
        self._context_lens_cpu = torch.empty(
            vllm_config.scheduler_config.max_num_seqs,
            dtype=torch.int32,
            device="cpu",
            pin_memory=PIN_MEMORY,
        )
        parallel_config = vllm_config.parallel_config
        self.pcp_world_size = parallel_config.prefill_context_parallel_size
        self.use_pcp = self.pcp_world_size > 1
        try:
            self.dcp_world_size = get_dcp_group().world_size
        except AssertionError:
            # DCP might not be initialized in testing
            self.dcp_world_size = 1
        self.cp_kv_cache_interleave_size = parallel_config.cp_kv_cache_interleave_size
        self.dcp_local_block_size = self.cp_kv_cache_interleave_size
        self.dcp_virtual_block_size = self.dcp_local_block_size * self.dcp_world_size

        self.chunked_prefill_workspace_size = (
            self.determine_chunked_prefill_workspace_size(vllm_config)
        )
        workspace_head_size = (
            self.mla_dims.kv_lora_rank + self.mla_dims.qk_rope_head_dim
        )
        attention_layer = vllm_config.compilation_config.static_forward_context[
            layer_names[0]
        ]
        layer_prefill_backend = attention_layer.prefill_backend
        # Only a prefill backend (and the DCP gather it drives) writes the
        # workspace; without one, chunked-context planning needs only its size.
        workspace_rows = 0
        if layer_prefill_backend is not None:
            workspace_rows = self.chunked_prefill_workspace_size
        if workspace_rows and self.dcp_world_size > 1:
            # DCP gathers each rank's local KV shard into the workspace, so it
            # needs an extra 1/DCP rows beyond the TP allocation.
            assert self.chunked_prefill_workspace_size % self.dcp_world_size == 0
            workspace_rows += self.chunked_prefill_workspace_size // self.dcp_world_size
        self.chunked_prefill_workspace = torch.empty(
            (workspace_rows, workspace_head_size),
            dtype=self.model_config.dtype,
            device=device,
        )
        self.topk_mask_workspace: torch.Tensor | None = None
        if _is_masked_mha_available(
            self.model_config.model_arch_config.total_num_attention_heads,
            self.mla_dims.kv_lora_rank,
            self.mla_dims.qk_nope_head_dim,
            self.mla_dims.qk_rope_head_dim,
            self.mla_dims.v_head_dim,
            vllm_config.cache_config.cache_dtype,
        ):
            self.topk_mask_workspace = torch.zeros(
                GLOBAL_TOPK_MASK_MAX_BYTES // torch.int32.itemsize,
                dtype=torch.int32,
                device=device,
            )
        self._backend_name = attention_layer.get_attn_backend().get_name()
        # The workspace follows the global KV dtype; a layer group can differ
        # (e.g. an MTP draft with its own kv_cache_dtype).
        self._masked_mha_available = (
            self.topk_mask_workspace is not None
            and attention_layer.impl.masked_mha_available
        )
        self.dcp_manager: MLADCPManager | None = None
        if self.dcp_world_size > 1:
            self.dcp_manager = getattr(attention_layer, "dcp_manager", None)
            assert isinstance(self.dcp_manager, MLADCPManager)
            if layer_prefill_backend is not None:
                self.dcp_manager.init_kv_gather(
                    self.chunked_prefill_workspace,
                    self.chunked_prefill_workspace_size,
                )
        self._prefill_backend = (
            layer_prefill_backend.clone() if layer_prefill_backend is not None else None
        )
        layers = vllm_config.compilation_config.static_forward_context
        self.use_shardq = any(
            getattr(layers[name], "use_shardq", False) for name in layer_names
        )
        # Under DCP, ShardQ steps attend a gathered copy of their context.
        self.dcp_shardq: DcpShardQPlanner | None = None
        if self.use_shardq and self.dcp_world_size > 1:
            from vllm.v1.attention.ops.dcp_shardq.context import (
                make_dcp_shardq_planner,
            )

            # Only MLAAttention layers set use_shardq.
            mla_layer = layers[layer_names[0]]
            assert isinstance(mla_layer, MLAAttention)
            self.dcp_shardq = make_dcp_shardq_planner(
                kv_cache_spec, mla_layer, self.device
            )
            self.use_shardq = self.dcp_shardq is not None
        self.use_sp_shardq = (
            self.use_shardq
            and self.dcp_world_size == 1
            and all(
                getattr(layers[name], "use_sp_shardq", False) for name in layer_names
            )
        )

    def _init_reorder_batch_threshold(
        self,
        reorder_batch_threshold: int | None = 1,
        supports_spec_as_decode: bool = False,
        supports_dcp_with_varlen: bool = False,
    ) -> None:
        if self.vllm_config.attention_config.hisparse_config is not None:
            reorder_batch_threshold = 1
        super()._init_reorder_batch_threshold(
            reorder_batch_threshold,
            supports_spec_as_decode,
            supports_dcp_with_varlen,
        )

    @staticmethod
    def determine_chunked_prefill_workspace_size(vllm_config: "VllmConfig") -> int:
        scheduler_config = vllm_config.scheduler_config
        cache_config = vllm_config.cache_config
        model_config = vllm_config.model_config
        topk_tokens = model_config.hf_text_config.index_topk

        workspace_size = min(
            max(
                8 * model_config.max_model_len,
                4 * scheduler_config.max_num_seqs * cache_config.block_size,
            ),
            64 * 1024,
            scheduler_config.max_num_seqs * topk_tokens,
        )
        workspace_size = max(workspace_size, cache_config.block_size)
        if vllm_config.parallel_config.decode_context_parallel_size > 1:
            return align_mla_chunked_context_workspace_size(vllm_config, workspace_size)
        return workspace_size

    def _build_req_id_per_token(
        self,
        common_attn_metadata: "CommonAttentionMetadata",
    ) -> torch.Tensor:
        return common_attn_metadata.token_to_req_indices(self.req_id_per_token_buffer)

    def _build_chunked_context_fields(
        self,
        common_attn_metadata: "CommonAttentionMetadata",
        num_decodes: int,
        num_prefills: int,
        prefill_query_lens_cpu: torch.Tensor | None,
    ) -> "MLACommonPrefillMetadata.ChunkedContextMetadata | None":
        if num_prefills == 0 or prefill_query_lens_cpu is None:
            return None

        seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
        assert seq_lens_cpu is not None
        context_lens_cpu = self._context_lens_cpu[:num_prefills]
        torch.subtract(
            seq_lens_cpu[num_decodes : num_decodes + num_prefills],
            prefill_query_lens_cpu,
            out=context_lens_cpu,
        )
        qsl_cpu = common_attn_metadata.query_start_loc_cpu
        prefill_query_start_loc_cpu = qsl_cpu[num_decodes:] - qsl_cpu[num_decodes]

        return build_mla_chunked_context_metadata(
            context_lens_cpu=context_lens_cpu,
            prefill_query_start_loc_cpu=prefill_query_start_loc_cpu,
            chunked_prefill_workspace=self.chunked_prefill_workspace,
            chunked_prefill_workspace_size=self.chunked_prefill_workspace_size,
            block_size=self.kv_cache_spec.block_size,
            align_chunk_to_block=current_platform.is_cuda(),
            device=self.device,
            dcp_world_size=self.dcp_world_size,
            dcp_local_block_size=self.dcp_local_block_size,
            dcp_virtual_block_size=self.dcp_virtual_block_size,
            dcp_manager=self.dcp_manager,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: "CommonAttentionMetadata",
        fast_build: bool = False,
    ) -> T:
        req_id_per_token = self._build_req_id_per_token(common_attn_metadata)

        num_decodes, num_prefills, num_decode_tokens, _ = split_decodes_and_prefills(
            common_attn_metadata,
            decode_threshold=self.reorder_batch_threshold or 1,
            treat_short_extends_as_decodes=not self.use_pcp,
            require_uniform=self.require_uniform_decodes,
        )
        (
            prefill_query_start_loc,
            prefill_max_query_len,
            prefill_query_lens_cpu,
        ) = self._build_prefill_fields(common_attn_metadata, num_decodes, num_prefills)
        decode_max_query_len = 0
        if num_decodes:
            if common_attn_metadata.max_logits_per_req is not None:
                decode_max_query_len = common_attn_metadata.max_logits_per_req
            elif num_prefills == 0:
                decode_max_query_len = common_attn_metadata.max_query_len
            else:
                decode_query_lens_cpu = torch.diff(
                    common_attn_metadata.query_start_loc_cpu[: num_decodes + 1]
                )
                decode_max_query_len = int(decode_query_lens_cpu.max().item())

        shardq_split = (
            build_shardq_split(
                common_attn_metadata, self.vllm_config, self.use_sp_shardq
            )
            if self.use_shardq
            else None
        )
        gathered_context = None
        if self.dcp_shardq is not None and shardq_split is not None:
            # Under DCP, a step whose prefill requests do not fit the gathered
            # context workspace keeps the DCP path whole.
            gathered_context = self.dcp_shardq(common_attn_metadata, shardq_split)
            if gathered_context is None:
                shardq_split = None
            elif gathered_context.split is not None:
                # ShardQ v2 may choose another token split (request-local).
                shardq_split = gathered_context.split
        prefill_max_seq_len = 0
        prefill: SparseMLAPrefillMetadata | None = None
        if num_prefills > 0 and (
            self._prefill_backend is not None
            or self.vllm_config.attention_config.hisparse_config is not None
        ):
            seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
            assert seq_lens_cpu is not None
            prefill_max_seq_len = int(
                seq_lens_cpu[num_decodes : num_decodes + num_prefills].max().item()
            )
            block_table = common_attn_metadata.block_table_tensor[num_decodes:, ...]
            chunked_context = self._build_chunked_context_fields(
                common_attn_metadata,
                num_decodes,
                num_prefills,
                prefill_query_lens_cpu,
            )
            staging_plan = None
            if self.vllm_config.attention_config.hisparse_config is not None:
                staging_plan = build_hisparse_prefill_staging_plan(
                    block_table,
                    common_attn_metadata.seq_lens[num_decodes:],
                    self.kv_cache_spec.block_size,
                    hisparse_staging_block_capacity(
                        seq_lens_cpu[num_decodes : num_decodes + num_prefills],
                        self.kv_cache_spec.block_size,
                    ),
                    first_request=num_decodes,
                )
                if chunked_context is not None:
                    block_table = staging_plan.block_table
            prefill = SparseMLAPrefillMetadata(
                block_table=block_table,
                query_start_loc=prefill_query_start_loc,
                max_query_len=prefill_max_query_len,
                query_lens_cpu=prefill_query_lens_cpu,
                chunked_context=chunked_context,
                q_data_type=self.model_config.dtype,
                output_dtype=self.model_config.dtype,
                prefill_backend=self._prefill_backend,
                topk_mask_workspace=self.topk_mask_workspace,
                host_staging_plan=staging_plan,
                route=self._prefill_route(
                    prefill_max_seq_len,
                    prefill_max_query_len,
                    prefill_query_lens_cpu,
                    chunked_context,
                    use_shardq=shardq_split is not None,
                ),
            )
            if self._prefill_backend is not None:
                self._prefill_backend.prepare_metadata(prefill)

        metadata = self.metadata_cls(  # type: ignore[call-arg]
            num_reqs=common_attn_metadata.num_reqs,
            max_query_len=common_attn_metadata.max_query_len,
            max_seq_len=common_attn_metadata.max_seq_len,
            num_actual_tokens=common_attn_metadata.num_actual_tokens,
            query_start_loc=common_attn_metadata.query_start_loc,
            slot_mapping=common_attn_metadata.slot_mapping,
            block_table=common_attn_metadata.block_table_tensor,
            req_id_per_token=req_id_per_token,
            seq_lens=common_attn_metadata.seq_lens,
            block_size=self.kv_cache_spec.block_size,
            topk_tokens=self.topk_tokens,
            num_decodes=num_decodes,
            num_prefills=num_prefills,
            num_decode_tokens=num_decode_tokens,
            decode_max_query_len=decode_max_query_len,
            prefill_max_seq_len=prefill_max_seq_len,
            prefill=prefill,
            cp_kv_cache_interleave_size=self.cp_kv_cache_interleave_size,
        )
        if shardq_split is not None:
            metadata.shardq = build_shardq_metadata(
                shardq_split, metadata, self.device, gathered_context
            )
        return metadata

    def _prefill_route(
        self,
        prefill_max_seq_len: int,
        prefill_max_query_len: int,
        prefill_query_lens_cpu: torch.Tensor,
        chunked_context: "MLACommonPrefillMetadata.ChunkedContextMetadata | None",
        use_shardq: bool,
    ) -> SparseMLAPrefillRoute:
        attention_config = self.vllm_config.attention_config
        # ShardQ's top-k are compact per rank, so its prefills run in forward_mqa.
        if (
            attention_config.sparse_mla_force_mqa
            or attention_config.hisparse_config is not None
            or use_shardq
        ):
            return SparseMLAPrefillRoute.SPARSE_MQA
        if prefill_max_seq_len <= self.topk_tokens:
            # Dense MHA cannot be used under PCP+DCP.
            if self.use_pcp and self.dcp_world_size > 1:
                return SparseMLAPrefillRoute.SPARSE_MQA
            return SparseMLAPrefillRoute.DENSE_MHA
        if (
            self._masked_mha_available
            and self.dcp_world_size <= 1
            and _use_masked_mha(
                backend_name=self._backend_name,
                tensor_parallel_size=(
                    self.vllm_config.parallel_config.tensor_parallel_size
                ),
                qk_head_dim=self.mla_dims.qk_nope_head_dim
                + self.mla_dims.qk_rope_head_dim,
                v_head_dim=self.mla_dims.v_head_dim,
                query_len=prefill_max_query_len,
                seq_len=prefill_max_seq_len,
                has_context=chunked_context is not None,
            )
            and self._topk_masks_fit(
                len(prefill_query_lens_cpu), prefill_max_query_len, chunked_context
            )
        ):
            return SparseMLAPrefillRoute.MASKED_MHA
        return SparseMLAPrefillRoute.SPARSE_MQA

    def _topk_masks_fit(
        self,
        batch_size: int,
        max_query_len: int,
        chunked_context: "MLACommonPrefillMetadata.ChunkedContextMetadata | None",
    ) -> bool:
        """Whether this prefill batch's top-k masks fit the workspace."""
        assert self.topk_mask_workspace is not None
        max_context_chunk_seq_len = 0
        if chunked_context is not None:
            max_context_chunk_seq_len = max(
                chunk.max_seq_len for chunk in chunked_context.chunks
            )
        fits = _masked_mha_workspace_fits(
            batch_size=batch_size,
            max_query_len=max_query_len,
            max_context_chunk_seq_len=max_context_chunk_seq_len,
            workspace_numel=self.topk_mask_workspace.numel(),
        )
        if not fits:
            logger.warning_once(
                "Sparse MLA top-k mask workspace (%d MiB) is too small for some "
                "prefill batches; those fall back to slower sparse MQA.",
                self.topk_mask_workspace.numel()
                * torch.int32.itemsize
                // (1024 * 1024),
            )
        return fits

    @staticmethod
    def _build_prefill_fields(
        common_attn_metadata: "CommonAttentionMetadata",
        num_decodes: int,
        num_prefills: int,
    ) -> tuple[
        torch.Tensor | None,  # prefill_query_start_loc
        int,  # prefill_max_query_len
        torch.Tensor | None,  # prefill_query_lens_cpu
    ]:
        if num_prefills == 0:
            return None, 0, None

        offset = common_attn_metadata.query_start_loc[num_decodes]
        prefill_query_start_loc = (
            common_attn_metadata.query_start_loc[num_decodes:] - offset
        )

        qsl_cpu = common_attn_metadata.query_start_loc_cpu
        prefill_qsl_cpu = qsl_cpu[num_decodes:] - qsl_cpu[num_decodes]
        prefill_query_lens = prefill_qsl_cpu[1:] - prefill_qsl_cpu[:-1]
        prefill_max_query_len = int(prefill_query_lens.max().item())

        return (
            prefill_query_start_loc,
            prefill_max_query_len,
            prefill_query_lens,
        )


@triton.jit
def _scatter_topk_kernel(
    mask_ptr,
    topk_ptr,
    cu_q_lens_ptr,
    num_words: tl.constexpr,
    mask_row_stride: tl.constexpr,
    num_topk: tl.constexpr,
    topk_stride: tl.constexpr,
    max_q_len: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    BLOCK_WORDS: tl.constexpr,
):
    row_idx = tl.program_id(0)
    row_ptr = mask_ptr + row_idx * mask_row_stride
    word_offsets = tl.arange(0, BLOCK_WORDS)
    tl.store(
        row_ptr + word_offsets,
        tl.zeros([BLOCK_WORDS], dtype=tl.int32),
        mask=word_offsets < num_words,
    )

    req_idx = row_idx // max_q_len
    q_local = row_idx % max_q_len
    q_start = tl.load(cu_q_lens_ptr + req_idx)
    q_len = tl.load(cu_q_lens_ptr + req_idx + 1) - q_start
    if q_local < q_len:
        src_row = q_start + q_local
        offsets = tl.arange(0, BLOCK_TOPK)
        in_range = offsets < num_topk
        indices = tl.load(
            topk_ptr + src_row * topk_stride + offsets,
            mask=in_range,
            other=-1,
        )
        valid = in_range & (indices >= 0)
        word_indices = indices >> 5
        bits = (1 << (indices & 31)).to(tl.int32)
        tl.atomic_or(row_ptr + word_indices, bits, mask=valid)


@triton.jit
def _scatter_topk_single_req_kernel(
    mask_ptr,
    topk_ptr,
    num_words: tl.constexpr,
    mask_row_stride: tl.constexpr,
    num_topk: tl.constexpr,
    topk_stride: tl.constexpr,
    total_q: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    BLOCK_WORDS: tl.constexpr,
):
    row_idx = tl.program_id(0)
    row_ptr = mask_ptr + row_idx * mask_row_stride
    word_offsets = tl.arange(0, BLOCK_WORDS)
    tl.store(
        row_ptr + word_offsets,
        tl.zeros([BLOCK_WORDS], dtype=tl.int32),
        mask=word_offsets < num_words,
    )
    if row_idx < total_q:
        offsets = tl.arange(0, BLOCK_TOPK)
        in_range = offsets < num_topk
        indices = tl.load(
            topk_ptr + row_idx * topk_stride + offsets,
            mask=in_range,
            other=-1,
        )
        valid = in_range & (indices >= 0)
        word_indices = indices >> 5
        bits = (1 << (indices & 31)).to(tl.int32)
        tl.atomic_or(row_ptr + word_indices, bits, mask=valid)


def _build_topk_mask(
    topk_indices_per_req: list[torch.Tensor],
    q_lens: list[int],
    max_q_len: int,
    max_seq_len: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """Build a bit-packed top-k mask while preserving padded row storage."""
    batch_size = len(q_lens)
    num_words = (max_seq_len + 31) // 32
    total_rows = batch_size * max_q_len
    if total_rows == 0:
        return out[:batch_size, :max_q_len]

    total_q = sum(q_lens)
    mask_row_stride = out.stride(-2)
    block_words = triton.next_power_of_2(num_words)

    if batch_size == 1:
        topk_packed = topk_indices_per_req[0]
        num_topk = topk_packed.shape[1]
        _scatter_topk_single_req_kernel[(max_q_len,)](
            out,
            topk_packed,
            num_words=num_words,
            mask_row_stride=mask_row_stride,
            num_topk=num_topk,
            topk_stride=topk_packed.stride(0),
            total_q=total_q,
            BLOCK_TOPK=triton.next_power_of_2(num_topk),
            BLOCK_WORDS=block_words,
        )
        return out[:1, :max_q_len]

    topk_packed = torch.cat(topk_indices_per_req, dim=0)
    num_topk = topk_packed.shape[1]
    q_lens_tensor = np_to_pinned_tensor(np.asarray(q_lens, dtype=np.int32)).to(
        out.device, non_blocking=True
    )
    cu_q_lens = out.new_zeros(batch_size + 1)
    torch.cumsum(q_lens_tensor, dim=0, out=cu_q_lens[1:])
    _scatter_topk_kernel[(total_rows,)](
        out,
        topk_packed,
        cu_q_lens,
        num_words=num_words,
        mask_row_stride=mask_row_stride,
        num_topk=num_topk,
        topk_stride=topk_packed.stride(0),
        max_q_len=max_q_len,
        BLOCK_TOPK=triton.next_power_of_2(num_topk),
        BLOCK_WORDS=block_words,
    )
    return out[:batch_size, :max_q_len]


class SharedTopkIndicesBuffer:
    """Resolves the shared top-k index buffer for sparse MLA implementations.

    The indexer owns the buffer, but `LLMBaseProposer.load_model` repoints the
    draft's indexers at the target's buffer after the impls are constructed, so
    it must be resolved per read rather than snapshotted. Backbone skip-topk
    layers have no indexer and pass the buffer explicitly.
    """

    _indexer: object | None = None
    _topk_indices_buffer: torch.Tensor | None = None

    def init_topk_indices_buffer(
        self,
        indexer: object | None,
        topk_indices_buffer: torch.Tensor | None,
    ) -> None:
        self._indexer = indexer
        self._topk_indices_buffer = topk_indices_buffer

    @property
    def topk_indices_buffer(self) -> torch.Tensor | None:
        if self._indexer is not None:
            return self._indexer.topk_indices_buffer  # type: ignore[attr-defined]
        return self._topk_indices_buffer

    @topk_indices_buffer.setter
    def topk_indices_buffer(self, buffer: torch.Tensor | None) -> None:
        # An explicit assignment supersedes the indexer.
        self._indexer = None
        self._topk_indices_buffer = buffer


class SparseMLACommonImpl(MLACommonBaseImpl[T], SharedTopkIndicesBuffer, Generic[T]):
    """Sparse MLA base with dense and masked-MHA prefill paths."""

    is_sparse = True
    # Reuse the index group's top-k conversion only for uniform decode batches
    # of multi-layer groups; other batches convert per layer.
    group_conversion_decode_only: ClassVar[bool] = False
    # Whether forward_mqa runs ShardQ metadata and is validated.
    supports_shardq: ClassVar[bool] = False
    # Whether forward_mqa also runs a DCP ShardQ step's gathered context
    # (kv_gathered metadata) and is validated.
    supports_dcp_shardq: ClassVar[bool] = False
    # Whether ShardQ v2's gathered context (request groups, rank-major MLA
    # rows, the 16-bit query / value exchange) is validated, and
    # _forward_mqa_kernel takes `return_lse`.
    supports_dcp_shardq_v2: ClassVar[bool] = False
    # Set by a selected specialized backend whose DCP decode top-k selects this
    # rank's KV slots itself (sparse_attn_indexer.DCP_DECODE_TOPK_HOOKS): rows ->
    # their slot counts on such a step, else None. Unset: the stock conversion.
    dcp_local_topk_counts: Callable[[int], torch.Tensor | None] | None = None

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None,
        attn_type: str,
        kv_sharing_target_layer_name: str | None,
        q_lora_rank: int | None,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        qk_head_dim: int,
        v_head_dim: int,
        kv_b_proj: "ColumnParallelLinear",
        indexer: object | None = None,
        topk_indices_buffer: torch.Tensor | None = None,
        index_group_builder: SparseMLAIndexGroupBuilder | None = None,
        q_pad_num_heads: int | None = None,
    ) -> None:
        super().__init__(
            num_heads,
            head_size,
            scale,
            num_kv_heads,
            kv_cache_dtype,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            qk_head_dim,
            v_head_dim,
            kv_b_proj,
        )

        self.init_topk_indices_buffer(indexer, topk_indices_buffer)
        self.index_group: SparseMLAIndexGroup | None = None
        self.index_group_index = 0
        if index_group_builder is None and self.topk_indices_buffer is not None:
            index_group_builder = SparseMLAIndexGroupBuilder(self.topk_indices_buffer)
        if index_group_builder is not None:
            vllm_config = get_current_vllm_config()
            self.index_group, self.index_group_index = (
                index_group_builder.register_layer(
                    indexer is not None,
                    vllm_config if sliding_window is None else None,
                    row_width=(
                        self.get_fp8_ds_mla_row_bytes()
                        if kv_cache_dtype == "fp8_ds_mla"
                        else head_size
                    ),
                    kv_cache_dtype=kv_cache_dtype,
                )
            )

        self._use_flashinfer_concat_mla_k = (
            has_flashinfer()
            and which("ninja") is not None
            and (self.num_heads == 128)
            and (self.qk_nope_head_dim == 128)
            and (self.qk_rope_head_dim == 64)
        )
        self.masked_mha_available = _is_masked_mha_available(
            num_heads_total=num_heads * get_tensor_model_parallel_world_size(),
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            kv_cache_dtype=kv_cache_dtype,
        )
        vllm_config = get_current_vllm_config()
        parallel_config = vllm_config.parallel_config
        cudagraph_mode = (
            vllm_config.compilation_config.cudagraph_mode or CUDAGraphMode.NONE
        )
        dcp_size = parallel_config.decode_context_parallel_size
        kv_transfer_config = vllm_config.kv_transfer_config
        # A disaggregated decode instance receives its prefills' KV, so it
        # would hold the gathered-context workspace for nothing.
        decode_instance = (
            kv_transfer_config is not None
            and kv_transfer_config.kv_role == "kv_consumer"
        )
        # The attention layer decides whether to use ShardQ.
        self.use_shardq = (
            self.supports_shardq
            and vllm_config.attention_config.sparse_mla_shard_q
            and parallel_config.tensor_parallel_size > 1
            and (
                dcp_size == 1
                or (
                    self.supports_dcp_shardq
                    and not decode_instance
                    and dcp_size == parallel_config.tensor_parallel_size
                    # The gathered context (any KV interleave: the planner
                    # reads the final one when the metadata builders are
                    # built) is one workspace that micro-batches would share,
                    # and its exchanges need symmetric memory.
                    and not parallel_config.use_ubatching
                    and current_platform.is_device_capability_family(100)
                    and symm_mem_available
                )
            )
            and parallel_config.prefill_context_parallel_size == 1
            and cudagraph_mode.mixed_mode() != CUDAGraphMode.FULL
        )
        if (
            self.use_shardq
            and self.supports_dcp_shardq_v2
            and dcp_size > 1
            and vllm_config.attention_config.dcp_prefill_layout == "shardq_v2"
            and vllm_config.kernel_config.enable_jit_warmup
        ):
            # ShardQ v2's kernels: the 16-bit query / value row exchanges, the
            # fused KV insert and the FP8 query quantization.
            from vllm.v1.attention.ops.dcp_shardq.kv_insert import (
                SHARDQ_KV_INSERT_KERNEL,
            )
            from vllm.v1.attention.ops.dcp_shardq.query_quant import (
                SHARDQ_QUERY_QUANT_KERNEL,
            )
            from vllm.v1.attention.ops.shardq import PUSH_ROWS_KERNEL

            dtype = vllm_config.model_config.dtype
            PUSH_ROWS_KERNEL.register_warmup(
                rows=(
                    (dtype, num_heads * (qk_nope_head_dim + qk_rope_head_dim)),
                    (dtype, num_heads * v_head_dim),
                )
            )
            if qk_rope_head_dim > 0:
                SHARDQ_KV_INSERT_KERNEL.register_warmup(
                    src_dtype=dtype, nope=kv_lora_rank, rope=qk_rope_head_dim
                )
                SHARDQ_QUERY_QUANT_KERNEL.register_warmup(
                    src_dtype=dtype, nope=kv_lora_rank, rope=qk_rope_head_dim
                )

    def record_logical_topk_ready(self) -> None:
        if self.index_group is not None:
            self.index_group.set_logical_topk_ready(self.index_group_index)

    def prepare_for_batch(self, attn_metadata: T | None) -> None:
        if self.index_group is not None:
            self.index_group.prepare_for_batch(self.index_group_index, attn_metadata)

    def _convert_logical_to_physical_topk(
        self,
        logical_topk_indices: torch.Tensor,
        attn_metadata: Any,
        *,
        block_stride_rows: int | None,
        return_valid_counts: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        group = self.index_group
        assert group is not None
        assert self.dcp_world_size == 1
        return group.convert_logical_to_physical_topk(
            self.index_group_index,
            logical_topk_indices,
            attn_metadata,
            block_stride_rows=block_stride_rows,
            return_valid_counts=return_valid_counts,
        )

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: T,
        layer: AttentionLayer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        assert self.topk_indices_buffer is not None
        num_tokens = q[0].shape[0] if isinstance(q, tuple) else q.shape[0]
        topk_start = attn_metadata.topk_start
        topk = self.topk_indices_buffer[topk_start : topk_start + num_tokens]
        num_decode_tokens = attn_metadata.num_decode_tokens
        block_size = attn_metadata.block_size
        index_group = self.index_group
        context = getattr(attn_metadata, "dcp_context", None)
        if (
            attn_metadata.kv_gathered
            and context is not None
            and context.split is not None
        ):
            # A ShardQ v2 step's token slice.
            return self._forward_mqa_gathered_v2(
                q, kv_c_and_k_pe_cache, attn_metadata, layer
            ), None
        if not isinstance(index_group, HiSparseMLAIndexGroup):
            _, block_stride_rows = flat_kv_row_view(kv_c_and_k_pe_cache, block_size)
            # A backend's DCP decode top-k (DCP_DECODE_TOPK_HOOKS) left this
            # rank's KV slots and their counts: nothing to convert.
            dcp_counts = (
                self.dcp_local_topk_counts(num_tokens)
                if self.dcp_world_size > 1
                and not attn_metadata.kv_gathered
                and self.dcp_local_topk_counts is not None
                else None
            )
            if dcp_counts is not None:
                physical_topk, valid_counts = topk, dcp_counts
            elif self.dcp_world_size > 1 and not attn_metadata.kv_gathered:
                physical_topk, valid_counts = triton_filter_and_convert_dcp_index(
                    attn_metadata.req_id_per_token[:num_tokens],
                    attn_metadata.block_table,
                    topk,
                    dcp_size=self.dcp_world_size,
                    dcp_rank=self.dcp_rank,
                    cp_kv_cache_interleave_size=attn_metadata.cp_kv_cache_interleave_size,
                    BLOCK_SIZE=block_size,
                    BLOCK_STRIDE_ROWS=block_stride_rows,
                    NUM_TOPK_TOKENS=topk.shape[1],
                    return_valid_counts=True,
                )
            # A mixed ShardQ step's decode tokens take the index group's
            # conversion, so its token-sharded ones convert here.
            elif (
                topk_start
                or attn_metadata.kv_gathered
                or (
                    self.group_conversion_decode_only
                    and not (
                        index_group is not None
                        and index_group.num_layers > 1
                        and num_decode_tokens >= num_tokens
                    )
                )
            ):
                physical_topk, valid_counts = triton_convert_req_index_to_global_index(
                    attn_metadata.req_id_per_token[:num_tokens],
                    attn_metadata.block_table,
                    topk,
                    BLOCK_SIZE=block_size,
                    BLOCK_STRIDE_ROWS=block_stride_rows,
                    NUM_TOPK_TOKENS=topk.shape[1],
                    return_valid_counts=True,
                )
            else:
                physical_topk, valid_counts = self._convert_logical_to_physical_topk(
                    topk,
                    attn_metadata,
                    block_stride_rows=block_stride_rows,
                    return_valid_counts=True,
                )
            return self._forward_mqa_kernel(
                q,
                kv_c_and_k_pe_cache,
                physical_topk,
                valid_counts,
                layer=layer,
                block_size=block_size,
                is_decode=num_decode_tokens >= num_tokens,
            )

        assert self.dcp_world_size == 1
        layer_index = self.index_group_index
        hot_cache = index_group.physical_kv_cache(layer_index).view(
            kv_c_and_k_pe_cache.dtype
        )
        if (
            num_decode_tokens >= num_tokens
            or index_group.cache(layer_index).all_context_pages_on_device
        ):
            physical_topk, valid_counts = index_group.convert_logical_to_physical_topk(
                layer_index,
                topk,
                attn_metadata,
                block_stride_rows=None,
                return_valid_counts=True,
            )
            return self._forward_mqa_kernel(
                q,
                hot_cache,
                physical_topk,
                valid_counts,
                layer=layer,
                block_size=block_size,
                is_decode=num_decode_tokens >= num_tokens,
            )

        decode_out = decode_lse = None
        if num_decode_tokens:
            physical_topk, valid_counts = index_group.convert_logical_to_physical_topk(
                layer_index,
                topk[:num_decode_tokens],
                attn_metadata,
                block_stride_rows=None,
                return_valid_counts=True,
            )
            q_decode = (
                (q[0][:num_decode_tokens], q[1][:num_decode_tokens])
                if isinstance(q, tuple)
                else q[:num_decode_tokens]
            )
            decode_out, decode_lse = self._forward_mqa_kernel(
                q_decode,
                hot_cache,
                physical_topk,
                valid_counts,
                layer=layer,
                block_size=block_size,
                is_decode=True,
            )

        prefill_cache, block_table, req_ids = index_group.stage_prefill_rows(
            layer_index, kv_c_and_k_pe_cache, attn_metadata
        )
        physical_topk, valid_counts = triton_convert_req_index_to_global_index(
            req_ids,
            block_table,
            topk[num_decode_tokens:],
            BLOCK_SIZE=block_size,
            NUM_TOPK_TOKENS=topk.shape[1],
            return_valid_counts=True,
        )
        q_prefill = (
            (q[0][num_decode_tokens:], q[1][num_decode_tokens:])
            if isinstance(q, tuple)
            else q[num_decode_tokens:]
        )
        prefill_out, prefill_lse = self._forward_mqa_kernel(
            q_prefill,
            prefill_cache,
            physical_topk,
            valid_counts,
            layer=layer,
            block_size=block_size,
            is_decode=False,
        )
        if decode_out is None:
            return prefill_out, prefill_lse
        out = torch.cat((decode_out, prefill_out))
        if decode_lse is None:
            return out, None
        assert prefill_lse is not None
        return out, torch.cat((decode_lse, prefill_lse))

    def _forward_mqa_gathered_v2(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: T,
        layer: AttentionLayer,
    ) -> torch.Tensor:
        """The sparse MQA of this rank's ShardQ v2 token slice `q` [T_rank, H,
        D] (all heads) over the step's gathered context (`kv_c_and_k_pe_cache`
        is the workspace's MLA view): the latent [T_rank, H, L]. No LSE: the
        slice's output goes straight back to the head owners.

        A rank-major context (dcp_shardq.rank_major) addresses token t of
        request q at row (t % W) * region_rows + starts[q] + t // W, the
        top-k remap's prefill-workspace mode, once the peers' copies landed. A
        step of several request groups attends each group's slice rows while
        the workspace holds that group; every rank visits the groups in the same
        order (each re-gather is a collective push), the indexer's resident last
        group first."""
        assert self.topk_indices_buffer is not None
        context = attn_metadata.dcp_context
        assert context is not None
        if isinstance(q, tuple):
            q = torch.cat(q, dim=-1)
        num_tokens = q.shape[0]
        topk_start = attn_metadata.topk_start
        topk = self.topk_indices_buffer[topk_start : topk_start + num_tokens]
        block_size = attn_metadata.block_size
        _, block_stride_rows = flat_kv_row_view(kv_c_and_k_pe_cache, block_size)
        req_ids = attn_metadata.req_id_per_token
        plan = context.rank_major
        remap_kwargs: dict[str, Any] = {}
        if plan is not None:
            context.wait_mla()
            remap_kwargs = dict(
                HAS_PREFILL_WORKSPACE=True,
                prefill_workspace_starts=plan.starts_by_req,
                prefill_workspace_rank_stride=plan.region_rows,
                dcp_size=plan.world,
                dcp_rank=plan.rank,
                cp_kv_cache_interleave_size=plan.interleave,
            )
        lse_kwargs: dict[str, Any] = (
            {"return_lse": False} if self.supports_dcp_shardq_v2 else {}
        )

        def attend(rows: slice) -> torch.Tensor:
            rows_req_ids = req_ids[rows]
            if plan is not None:
                remap_kwargs["prefill_workspace_request_ids"] = rows_req_ids
            physical_topk, valid_counts = triton_convert_req_index_to_global_index(
                rows_req_ids,
                attn_metadata.block_table,
                topk[rows],
                BLOCK_SIZE=block_size,
                BLOCK_STRIDE_ROWS=block_stride_rows,
                NUM_TOPK_TOKENS=topk.shape[1],
                return_valid_counts=True,
                **remap_kwargs,
            )
            out, _ = self._forward_mqa_kernel(
                q[rows],
                kv_c_and_k_pe_cache,
                physical_topk,
                valid_counts,
                layer=layer,
                block_size=block_size,
                is_decode=False,
                **lse_kwargs,
            )
            return out

        if context.num_groups == 1:
            return attend(slice(0, num_tokens))
        num_groups = context.num_groups
        out: torch.Tensor | None = None
        for group in [num_groups - 1, *range(num_groups - 1)]:
            context.ensure_resident(group)
            lo, hi = context.group_tokens(group)
            if context.write_new_tokens is not None:
                context.write_new_tokens(lo, hi)
            a, b = context.group_local(group, num_tokens)
            if b == a:
                continue
            part = attend(slice(a, b))
            if out is None:
                out = part.new_empty((num_tokens, *part.shape[1:]))
            out[a:b] = part
        if out is None:
            out = attend(slice(0, num_tokens))
        return out

    def forward_mqa_shardq_proj(
        self,
        q: torch.Tensor,
        w_uk_t: torch.Tensor,
        w_uv: torch.Tensor,
        q_scale: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: Any,
        layer: AttentionLayer,
    ) -> torch.Tensor:
        """The prefill rows of a ShardQ v2 step, exchanged before W_UK and
        after W_UV: `q` [T, H_local, P + R] (the 16-bit query of every prefill
        token for this rank's heads) -> the value output [T, H_local, V] of
        every prefill token for this rank's heads, a view of the exchange
        buffer that the next call reuses.

        This rank's token slice goes through W_UK (`w_uk_t` [H, P, L], every
        TP rank's heads, rank-major), the FP8 query quantization and head
        padding, the sparse MQA over the gathered context and W_UV (`w_uv`
        [H, L, V]): the per-head math of the stock ShardQ step and the layer's
        W_UK / W_UV, on token rows instead of head rows."""
        from vllm.v1.attention.ops.dcp_shardq.query_quant import (
            shardq_query_quant_pad,
        )
        from vllm.v1.attention.ops.shardq import shard_rows, unshard_rows

        shardq = attn_metadata.shardq
        assert shardq is not None and shardq.gathered_context is not None
        context = shardq.gathered_context
        nope, lora = w_uk_t.shape[1], w_uk_t.shape[2]
        if q.stride(2) != 1 or q.stride(1) != q.shape[2]:
            q = q.contiguous()
        # [T_rank, H, P + R], every TP rank's heads.
        q = shard_rows(q, shardq)
        num_local, num_heads = q.shape[0], q.shape[1]
        assert w_uk_t.shape[0] == num_heads and w_uv.shape[:2] == (num_heads, lora)
        ql_nope = q.new_empty((num_local, num_heads, lora))
        torch.bmm(q[..., :nope].transpose(0, 1), w_uk_t, out=ql_nope.transpose(0, 1))
        q_pe = q[..., nope:]
        padded_heads = self.shardq_query_heads(num_heads)
        mqa_q = shardq_query_quant_pad(ql_nope, q_pe, q_scale, padded_heads)
        if mqa_q is None:
            query = torch.cat((ql_nope, q_pe), dim=-1)
            quant, _ = ops.scaled_fp8_quant(
                query.view(num_local * num_heads, -1), q_scale
            )
            mqa_q = quant.new_zeros((num_local, padded_heads, query.shape[-1]))
            mqa_q[:, :num_heads] = quant.view(num_local, num_heads, -1)
        del ql_nope
        out = self._forward_mqa_gathered_v2(
            mqa_q,
            context.mla_view(kv_c_and_k_pe_cache),
            shardq.attn_metadata,
            layer,
        )
        del mqa_q
        value = out.new_empty((num_local, num_heads, w_uv.shape[2]))
        torch.bmm(out[:, :num_heads].transpose(0, 1), w_uv, out=value.transpose(0, 1))
        del out
        return unshard_rows(value, shardq)

    def shardq_query_heads(self, num_heads: int) -> int:
        """Heads the MQA kernel runs a ShardQ token slice of `num_heads` query
        heads with (ShardQ v2's FP8 query is zero-padded to them)."""
        return num_heads

    def _forward_mqa_kernel(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        valid_counts: torch.Tensor,
        *,
        layer: AttentionLayer,
        block_size: int,
        is_decode: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        raise NotImplementedError

    @staticmethod
    def _slice_topk_per_req(
        topk_all: torch.Tensor,
        q_lens: list[int],
    ) -> list[torch.Tensor]:
        topk_per_req = []
        offset = 0
        for q_len in q_lens:
            topk_per_req.append(topk_all[offset : offset + q_len])
            offset += q_len
        return topk_per_req

    @staticmethod
    def _remap_topk_to_ranges(
        topk_per_req: list[torch.Tensor],
        range_starts: list[int] | torch.Tensor,
        range_lens: list[int],
    ) -> list[torch.Tensor]:
        remapped = []
        for topk, start, length in zip(topk_per_req, range_starts, range_lens):
            valid = (topk >= start) & (topk < start + length)
            remapped.append(torch.where(valid, topk - start, -1))
        return remapped

    def _project_kv(
        self, kv_c_normed: torch.Tensor, k_pe: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kv_nope = self.kv_b_proj(kv_c_normed)[0].view(
            -1,
            self.num_heads,
            self.qk_nope_head_dim + self.v_head_dim,
        )
        k_nope, v = kv_nope.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        return self._concat_k_nope_k_pe(k_nope, k_pe), v

    @staticmethod
    def _try_build_global_mask(
        topk_per_req: list[torch.Tensor],
        q_lens: list[int],
        max_query_len: int,
        max_seq_len: int,
        topk_mask_workspace: torch.Tensor,
    ) -> torch.Tensor | None:
        """Build a full-sequence top-k mask if it fits within the budget.

        When the mask fits, it is reused across the suffix and all context
        chunks, avoiding per-chunk mask rebuilds.  Returns None when the
        mask is too large, signalling the caller to fall back to per-chunk
        index remapping.
        """
        batch_size, padded_q_len, num_words_padded = _topk_mask_shape(
            len(q_lens),
            max_query_len,
            max_seq_len,
            reserve_key_starts_word=True,
        )
        needed = batch_size * padded_q_len * num_words_padded
        if needed > topk_mask_workspace.numel():
            return None

        mask = topk_mask_workspace[:needed].view(
            batch_size, padded_q_len, num_words_padded
        )
        _build_topk_mask(
            topk_per_req,
            q_lens,
            padded_q_len,
            max_seq_len,
            mask,
        )
        return mask

    def _run_masked_mha(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        topk_per_req: list[torch.Tensor],
        q_lens: list[int],
        causal: bool,
        return_softmax_lse: bool = False,
        dense_mask: torch.Tensor | None = None,
        key_starts: torch.Tensor | None = None,
        topk_mask_workspace: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        from vllm.model_executor.layers.attention.sparse_mla_mask import (
            dense_mask_mod,
            offset_dense_mask_mod,
        )
        from vllm.vllm_flash_attn import flash_attn_varlen_func

        if dense_mask is None:
            assert topk_mask_workspace is not None
            batch_size, padded_q_len, num_words = _topk_mask_shape(
                len(q_lens), max_seqlen_q, max_seqlen_k
            )
            words_needed = batch_size * padded_q_len * num_words
            if words_needed > topk_mask_workspace.numel():
                raise ValueError(
                    f"Sparse MLA top-k mask needs {words_needed} int32 words (batch="
                    f"{len(q_lens)}, q={max_seqlen_q}, k={max_seqlen_k}) but the "
                    f"workspace holds {topk_mask_workspace.numel()}."
                )
            workspace_3d = topk_mask_workspace[:words_needed].view(
                batch_size, padded_q_len, num_words
            )
            dense_mask = _build_topk_mask(
                topk_per_req,
                q_lens,
                padded_q_len,
                max_seqlen_k,
                workspace_3d,
            )
        if key_starts is not None:
            dense_mask[:, 0, -1].copy_(key_starts)
        kwargs = {
            "q": q,
            "k": k,
            "v": v,
            "cu_seqlens_q": cu_seqlens_q,
            "cu_seqlens_k": cu_seqlens_k,
            "max_seqlen_q": max_seqlen_q,
            "max_seqlen_k": max_seqlen_k,
            "softmax_scale": self.scale,
            "return_softmax_lse": return_softmax_lse,
            "fa_version": 4,
            "mask_mod": dense_mask_mod if key_starts is None else offset_dense_mask_mod,
            "aux_tensors": [dense_mask],
            "aux_tensor_leading_dims": [2],
            "causal": causal,
        }

        return flash_attn_varlen_func(**kwargs)

    def _compute_context_mha(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        prefill_metadata: MLACommonPrefillMetadata,
        k_scale: torch.Tensor,
        q_lens: list[int],
        topk_per_req: list[torch.Tensor],
        dense_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.dcp_world_size > 1:
            raise NotImplementedError(
                "Masked MHA with context does not yet support decode context "
                "parallelism"
            )

        chunked_context = prefill_metadata.chunked_context
        assert chunked_context is not None
        output: torch.Tensor | None = None
        output_lse: torch.Tensor | None = None
        workspace = chunked_context.workspace

        for chunk in chunked_context.chunks:
            toks = chunk.num_context_tokens
            requests = chunk.request_slice
            ops.gather_and_maybe_dequant_cache(
                src_cache=kv_c_and_k_pe_cache,
                dst=workspace,
                block_table=prefill_metadata.block_table[requests],
                cu_seq_lens=chunk.cu_seq_lens,
                token_to_seq=chunk.token_to_seq,
                num_tokens=toks,
                kv_cache_dtype=self.kv_cache_dtype,
                scale=k_scale,
                seq_starts=chunk.starts,
            )

            chunk_kv_c = workspace[:toks, : self.kv_lora_rank]
            chunk_k_pe = workspace[:toks, self.kv_lora_rank :].unsqueeze(1)
            k, v = self._project_kv(chunk_kv_c, chunk_k_pe)
            if dense_mask is not None:
                chunk_mask: torch.Tensor | None = dense_mask[requests]
                chunk_topk = topk_per_req[requests]
                key_starts: torch.Tensor | None = chunk.starts
            else:
                chunk_mask = None
                chunk_topk = self._remap_topk_to_ranges(
                    topk_per_req[requests],
                    chunk.starts,
                    chunk.seq_lens.tolist(),
                )
                key_starts = None
            attn_out, lse = self._run_masked_mha(
                q=q[chunk.token_slice],
                k=k,
                v=v,
                cu_seqlens_q=chunk.query_start_loc,
                cu_seqlens_k=chunk.cu_seq_lens,
                max_seqlen_q=chunk.max_query_len,
                max_seqlen_k=chunk.max_seq_len,
                topk_per_req=chunk_topk,
                q_lens=q_lens[requests],
                causal=False,
                return_softmax_lse=True,
                dense_mask=chunk_mask,
                key_starts=key_starts,
                topk_mask_workspace=prefill_metadata.topk_mask_workspace,
            )

            if output is None:
                if (
                    len(chunked_context.chunks) == 1
                    and not chunked_context.empty_token_slices
                ):
                    return attn_out, lse
                output, output_lse = init_mla_context_partial(
                    chunked_context,
                    attn_out,
                    lse,
                    num_tokens=q.shape[0],
                )
            accumulate_mla_context_chunk(chunk, attn_out, lse, output, output_lse)

        assert output is not None and output_lse is not None
        return output, output_lse

    def forward_mha(  # type: ignore[override]
        self,
        q: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: T,
        k_scale: torch.Tensor,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
    ) -> None:
        prefill_metadata = attn_metadata.prefill
        assert prefill_metadata is not None
        if prefill_metadata.route is SparseMLAPrefillRoute.DENSE_MHA:
            return super().forward_mha(
                q,
                kv_c_normed,
                k_pe,
                kv_c_and_k_pe_cache,
                attn_metadata,
                k_scale,
                output,
                output_scale,
            )

        assert prefill_metadata.route is SparseMLAPrefillRoute.MASKED_MHA
        assert output_scale is None
        assert self.masked_mha_available
        assert prefill_metadata.query_lens_cpu is not None
        assert self.topk_indices_buffer is not None

        q_lens = prefill_metadata.query_lens_cpu.tolist()
        num_decode_tokens = attn_metadata.num_decode_tokens
        topk_all = self.topk_indices_buffer[
            num_decode_tokens : num_decode_tokens + q.shape[0]
        ]
        topk_per_req = self._slice_topk_per_req(topk_all, q_lens)

        k, v = self._project_kv(kv_c_normed, k_pe)
        chunked_context = prefill_metadata.chunked_context
        if chunked_context is None:
            attn_out = self._run_masked_mha(
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=prefill_metadata.query_start_loc,
                cu_seqlens_k=prefill_metadata.query_start_loc,
                max_seqlen_q=prefill_metadata.max_query_len,
                max_seqlen_k=prefill_metadata.max_query_len,
                topk_per_req=topk_per_req,
                q_lens=q_lens,
                causal=True,
                topk_mask_workspace=prefill_metadata.topk_mask_workspace,
            )
            assert isinstance(attn_out, torch.Tensor)
            output.copy_(attn_out[..., : self.v_head_dim].flatten(start_dim=-2))
            return

        context_lens = chunked_context.context_lens_list
        dense_mask = self._try_build_global_mask(
            topk_per_req,
            q_lens,
            prefill_metadata.max_query_len,
            attn_metadata.prefill_max_seq_len,
            prefill_metadata.topk_mask_workspace,
        )
        if dense_mask is not None:
            suffix_topk = topk_per_req
        else:
            suffix_topk = self._remap_topk_to_ranges(topk_per_req, context_lens, q_lens)
        suffix_output, suffix_lse = self._run_masked_mha(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=prefill_metadata.query_start_loc,
            cu_seqlens_k=prefill_metadata.query_start_loc,
            max_seqlen_q=prefill_metadata.max_query_len,
            max_seqlen_k=prefill_metadata.max_query_len,
            topk_per_req=suffix_topk,
            q_lens=q_lens,
            causal=True,
            return_softmax_lse=True,
            dense_mask=dense_mask,
            key_starts=(
                chunked_context.context_lens if dense_mask is not None else None
            ),
            topk_mask_workspace=prefill_metadata.topk_mask_workspace,
        )
        context_output, context_lse = self._compute_context_mha(
            q=q,
            kv_c_and_k_pe_cache=kv_c_and_k_pe_cache,
            prefill_metadata=prefill_metadata,
            k_scale=k_scale,
            q_lens=q_lens,
            topk_per_req=topk_per_req,
            dense_mask=dense_mask,
        )
        merge_attn_states(
            output=output.view(-1, self.num_heads, self.v_head_dim),
            prefix_output=context_output[..., : self.v_head_dim],
            prefix_lse=context_lse,
            suffix_output=suffix_output[..., : self.v_head_dim],
            suffix_lse=suffix_lse,
        )
