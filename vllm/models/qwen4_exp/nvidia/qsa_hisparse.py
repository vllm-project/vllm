# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HiSparse support for NVIDIA Qwen4Exp QSA (expanded-index path)."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vllm.config import VllmConfig
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla.index_group import (
    HiSparseMLAIndexGroup,
    SparseMLAIndexGroupBuilder,
    get_sparse_mla_index_group_max_rows,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.hisparse.runtime import (
    HiSparsePrefillStagingPlan,
    build_hisparse_prefill_staging_plan,
    hisparse_staging_block_capacity,
)
from vllm.v1.kv_cache_interface import AttentionSpec

from ..common.qsa import Qwen4ExpQSAMetadata, Qwen4ExpQSAMetadataBuilder
from .ops.qsa import reserve_qsa_splitk_workspace
from .ops.qsa_indexer import (
    qsa_selected_tokens,
    qsa_selection_count,
    qsa_selection_width,
)

if TYPE_CHECKING:
    from .qsa import Qwen4ExpQSAImpl


@triton.jit
def _expand_qsa_indices_kernel(
    block_indices_ptr,
    query_positions_ptr,
    output_ptr,
    valid_counts_ptr,
    stride_blocks_row,
    stride_output_row,
    stride_counts_row,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
    launch_pdl: tl.constexpr = False,
) -> None:
    OUTPUT_WIDTH: tl.constexpr = BLOCK_TOPK * COMPRESS_RATIO + COMPRESS_RATIO - 1
    row = tl.program_id(0)
    columns = tl.program_id(1) * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    query_position = tl.load(query_positions_ptr + row)
    token = qsa_selected_tokens(
        block_indices_ptr + row * stride_blocks_row,
        query_position,
        columns,
        BLOCK_TOPK,
        COMPRESS_RATIO,
    )
    tl.store(
        output_ptr + row * stride_output_row + columns,
        token,
        mask=columns < OUTPUT_WIDTH,
    )
    if valid_counts_ptr is not None and tl.program_id(1) == 0:
        tl.store(
            valid_counts_ptr + row * stride_counts_row,
            qsa_selection_count(query_position, BLOCK_TOPK, COMPRESS_RATIO),
        )
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()


def expand_qsa_block_indices(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    compress_ratio: int,
    out: torch.Tensor,
    *,
    valid_counts_out: torch.Tensor | None = None,
) -> None:
    """Expand compressed blocks and open-group causal tail for HiSparse / FlashInfer."""
    block_topk = block_indices.shape[1]
    output_width = qsa_selection_width(block_topk, compress_ratio)
    assert block_indices.shape == (query_positions.numel(), block_topk)
    assert block_indices.stride(1) == 1 and out.stride(1) == 1
    assert out.shape == (block_indices.shape[0], output_width)
    if valid_counts_out is not None:
        assert valid_counts_out.shape == (block_indices.shape[0],)
    column_block = 256
    grid = (block_indices.shape[0], triton.cdiv(output_width, column_block))
    _expand_qsa_indices_kernel[grid](
        block_indices,
        query_positions,
        out,
        valid_counts_out,
        block_indices.stride(0),
        out.stride(0),
        valid_counts_out.stride(0) if valid_counts_out is not None else 0,
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        COLUMN_BLOCK=column_block,
        launch_pdl=current_platform.is_arch_support_pdl(),
        num_warps=4,
    )


def build_qsa_hisparse_index_group(
    vllm_config: VllmConfig,
    block_topk: int,
    compress_ratio: int,
    *,
    row_width: int,
    kv_cache_dtype: str,
    device: torch.device,
) -> HiSparseMLAIndexGroup | None:
    """Create the per-layer HiSparse index group and its logical buffer."""
    if vllm_config.attention_config.hisparse_config is None:
        return None
    max_rows = get_sparse_mla_index_group_max_rows(vllm_config)
    logical_topk_indices = torch.empty(
        max_rows,
        qsa_selection_width(block_topk, compress_ratio),
        dtype=torch.int32,
        device=device,
    )
    group, _ = SparseMLAIndexGroupBuilder(
        logical_topk_indices,
        max_rows,
    ).register_layer(
        True,
        vllm_config,
        row_width=row_width,
        kv_cache_dtype=kv_cache_dtype,
    )
    assert isinstance(group, HiSparseMLAIndexGroup)
    return group


@dataclass
class Qwen4ExpQSAHiSparsePrefillMetadata:
    host_staging_plan: HiSparsePrefillStagingPlan


@dataclass(kw_only=True)
class Qwen4ExpQSAHiSparseMetadata(Qwen4ExpQSAMetadata):
    """The batch fields `HiSparseMLAIndexGroup` reads."""

    num_reqs: int
    num_decodes: int
    num_decode_tokens: int
    block_size: int
    req_id_per_token: torch.Tensor
    query_start_loc: torch.Tensor
    prefill: Qwen4ExpQSAHiSparsePrefillMetadata | None
    topk_start: int = 0


class Qwen4ExpQSAHiSparseMetadataBuilder(Qwen4ExpQSAMetadataBuilder):
    """Order decodes first and add the batch fields HiSparse reads."""

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
        self.token_to_req_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            dtype=torch.int32,
            device=device,
        )
        if not kv_cache_spec.kv_quant_mode.is_nvfp4:
            text_config = vllm_config.model_config.hf_text_config
            compress_ratio = text_config.indexer_compress_ratio
            block_topk = text_config.indexer_budget // compress_ratio
            num_heads = vllm_config.model_config.get_num_attention_heads(
                vllm_config.parallel_config
            )
            max_rows = max(
                vllm_config.scheduler_config.max_num_batched_tokens,
                max(
                    vllm_config.compilation_config.cudagraph_capture_sizes or (),
                    default=0,
                ),
            )
            reserve_qsa_splitk_workspace(
                max_rows,
                num_heads,
                kv_cache_spec.num_kv_heads,
                kv_cache_spec.head_size,
                qsa_selection_width(block_topk, compress_ratio),
                is_fp8=kv_cache_spec.dtype != torch.bfloat16,
            )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> Qwen4ExpQSAHiSparseMetadata:
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        num_decodes, num_prefills, num_decode_tokens, _ = split_decodes_and_prefills(
            common_attn_metadata, decode_threshold=self.reorder_batch_threshold or 1
        )
        block_size = self.kv_cache_spec.block_size
        prefill = None
        if num_prefills:
            seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
            assert seq_lens_cpu is not None
            prefill = Qwen4ExpQSAHiSparsePrefillMetadata(
                build_hisparse_prefill_staging_plan(
                    common_attn_metadata.block_table_tensor[num_decodes:],
                    common_attn_metadata.seq_lens[num_decodes:],
                    block_size,
                    hisparse_staging_block_capacity(
                        seq_lens_cpu[num_decodes:], block_size
                    ),
                    first_request=num_decodes,
                )
            )
        return Qwen4ExpQSAHiSparseMetadata(
            **vars(metadata),
            num_reqs=common_attn_metadata.num_reqs,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            block_size=block_size,
            req_id_per_token=common_attn_metadata.token_to_req_indices(
                self.token_to_req_buffer
            ),
            query_start_loc=common_attn_metadata.query_start_loc,
            prefill=prefill,
        )


def run_hisparse_qsa_attention(
    impl: "Qwen4ExpQSAImpl",
    group: HiSparseMLAIndexGroup,
    layer: torch.nn.Module,
    query: torch.Tensor,
    block_indices: torch.Tensor,
    positions: torch.Tensor,
    metadata: Qwen4ExpQSAHiSparseMetadata,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: torch.Tensor,
    output_gate: torch.Tensor,
    kv_view: Callable[[torch.Tensor], torch.Tensor],
) -> None:
    """Run HiSparse QSA attention (all-on-device, physical decode, staged prefill)."""
    cache = group.cache(0)
    num_tokens = query.shape[0]
    num_decode_tokens = metadata.num_decode_tokens
    if cache.all_context_pages_on_device and num_decode_tokens < num_tokens:
        # The kernel resolves logical indices against the device view.
        state_indices = cache.runtime.request_state_indices
        assert cache.view is not None and cache.block_table is not None
        assert state_indices is not None
        impl.attend(
            layer,
            query,
            kv_view(cache.view.cache),
            block_indices,
            cache.block_table,
            state_indices[token_to_req],
            use_prefill_config,
            out,
            output_gate,
            positions=positions,
        )
        return
    if num_decode_tokens:
        logical = group.logical_topk_indices[:num_decode_tokens]
        expand_qsa_block_indices(
            block_indices[:num_decode_tokens],
            positions[:num_decode_tokens],
            layer.indexer.compress_ratio,
            logical,
        )
        group.set_logical_topk_ready(0)
        physical, valid_counts = group.convert_logical_to_physical_topk(
            0,
            logical,
            metadata,
            block_stride_rows=None,
            return_valid_counts=True,
        )
        impl.attend(
            layer,
            query[:num_decode_tokens],
            kv_view(group.physical_kv_cache(0)),
            physical,
            metadata.block_table,
            token_to_req[:num_decode_tokens],
            use_prefill_config,
            out[:num_decode_tokens],
            output_gate[:num_decode_tokens],
            valid_counts=valid_counts,
        )
    if num_decode_tokens < num_tokens:
        host_rows = cache.runtime.host_cache.view(
            -1, metadata.block_size, cache.runtime.row_width
        )
        staged_cache, block_table, req_ids = group.stage_prefill_rows(
            0, host_rows, metadata
        )
        impl.attend(
            layer,
            query[num_decode_tokens:],
            kv_view(staged_cache),
            block_indices[num_decode_tokens:],
            block_table,
            req_ids,
            use_prefill_config,
            out[num_decode_tokens:],
            output_gate[num_decode_tokens:],
            positions=positions[num_decode_tokens:],
        )
