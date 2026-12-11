# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Main-attention metadata and packed cache sizing shared by QSA implementations."""

import math
from dataclasses import dataclass, replace
from typing import ClassVar

import torch

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed.utils import get_default_pp_partition, get_pp_indices
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import nvfp4_kv_cache_full_dim
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    AttentionMetadata,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.kv_cache_interface import AttentionSpec, get_kv_quant_mode

# Transformers v5.18 renamed `qwen_sparse_attention` to `indexed_attention`.
# Keep both spellings until Transformers 5.18.0 is the minimum required version.
QSA_LAYER_TYPES = ("qwen_sparse_attention", "indexed_attention")


def packed_qsa_block_size(
    vllm_config: VllmConfig,
    attn_page_size_1_token: int,
    mamba_page_size: int,
    alignment: int,
    *,
    gdn_state_bytes: int | None = None,
) -> int | None:
    """Block size of the packed cache of a GDN-hybrid QSA model, else None.

    In block-outermost (`BLNHC` / `BLHNC`) layouts, `_get_packed_kv_cache_groups`
    packs every QSA layer's main KV and compressed indexer pages into one block
    row (including MTP QSA draft layers on the last pipeline stage when enabled)
    and splits GDN layers into groups that fit that row. On PP=1, size the row
    to fit one GDN cycle per QSA layer (`cdiv(num_gdn, num_target_qsa)`, e.g. 3
    GDN states for Qwen4's 3:1 ratio). Under PP > 1, account for per-stage
    layer partitioning so the bottleneck stage stays QSA-bound after global
    group projection. If the user configured a larger `--block-size`, round it
    up to `lcm(alignment, compress_ratio)` so checkpoint and indexer alignment
    invariants still hold.
    """
    text_config = vllm_config.model_config.hf_text_config
    if getattr(text_config, "indexer_n_heads", None) is None:
        return None
    layer_types = getattr(text_config, "layer_types", None)
    if not layer_types:
        return None
    if vllm_config.attention_config.hisparse_config is not None:
        return None
    cache_config = vllm_config.cache_config
    if cache_config.kv_cache_dtype_skip_layers:
        return None
    if (
        cache_config.kv_cache_layout is not None
        and not cache_config.get_resolved_kv_cache_layout().is_block_outermost
    ):
        return None

    num_target_qsa = sum(1 for t in layer_types if t in QSA_LAYER_TYPES)
    num_gdn = sum(1 for t in layer_types if t == "linear_attention")
    if num_target_qsa == 0 or num_gdn == 0:
        return None

    spec_config = vllm_config.speculative_config
    num_mtp_qsa = (
        int(getattr(text_config, "mtp_num_hidden_layers", 1))
        if spec_config is not None and spec_config.method == "mtp"
        else 0
    )

    # Mirror make_layers / get_pp_indices across all pipeline stages so every
    # PP rank derives the identical block size deterministically.
    pp_size = max(
        1, int(getattr(vllm_config.parallel_config, "pipeline_parallel_size", 1))
    )
    if pp_size == 1:
        stage_slices = [(0, len(layer_types))]
    elif envs.VLLM_PP_LAYER_PARTITION is not None:
        stage_slices = [
            get_pp_indices(len(layer_types), rank, pp_size) for rank in range(pp_size)
        ]
    else:
        partitions = get_default_pp_partition(len(layer_types), pp_size)
        stage_slices = []
        start = 0
        for count in partitions:
            stage_slices.append((start, start + count))
            start += count

    stage_row_qsa = [
        sum(1 for t in layer_types[start:end] if t in QSA_LAYER_TYPES)
        + (num_mtp_qsa if rank == pp_size - 1 else 0)
        for rank, (start, end) in enumerate(stage_slices)
    ]
    stage_gdn = [
        sum(1 for t in layer_types[start:end] if t == "linear_attention")
        for start, end in stage_slices
    ]
    total_row_qsa = sum(stage_row_qsa)
    max_stage_row_qsa = max(stage_row_qsa)
    max_stage_gdn = max(stage_gdn)

    # Price NVFP4 using QSA's exact side-by-side [K, V] layout
    # (2 * nvfp4_kv_cache_full_dim(head_dim) per KV head) so packed sizing
    # stays exact regardless of whether the platform's backend_cls customized
    # AttentionSpec; delegate other dtypes (FP8, BF16, ROCm Octave) to
    # attn_page_size_1_token.
    cache_dtype = cache_config.cache_dtype
    if get_kv_quant_mode(cache_dtype).is_nvfp4:
        head_dim = vllm_config.model_config.get_head_size()
        num_kv_heads = vllm_config.model_config.get_num_kv_heads(
            vllm_config.parallel_config
        )
        main_bytes_per_token = num_kv_heads * 2 * nvfp4_kv_cache_full_dim(head_dim)
    else:
        main_bytes_per_token = attn_page_size_1_token

    indexer_head_dim = int(text_config.indexer_head_dim)
    compress_ratio = int(text_config.indexer_compress_ratio)
    if compress_ratio <= 0 or alignment <= 0 or main_bytes_per_token <= 0:
        return None
    indexer_kv_dtype = vllm_config.attention_config.resolve_indexer_kv_dtype("bf16")
    if indexer_kv_dtype == "fp8":
        indexer_elem_bytes = 1
    elif indexer_kv_dtype == "bf16":
        indexer_elem_bytes = 2
    else:
        return None

    per_gdn_bytes = mamba_page_size if gdn_state_bytes is None else gdn_state_bytes
    if per_gdn_bytes <= 0:
        return None
    qsa_bytes_per_group = (
        main_bytes_per_token * compress_ratio + indexer_head_dim * indexer_elem_bytes
    )
    stage_row_bytes_per_group = max_stage_row_qsa * qsa_bytes_per_group
    total_row_bytes_per_group = total_row_qsa * qsa_bytes_per_group
    step = math.lcm(alignment, compress_ratio)
    stage_step_bytes = (step // compress_ratio) * stage_row_bytes_per_group

    # Scale per-stage GDN packing target by pp_size and iterate until the
    # projected per-stage GDN group size fits inside the bottleneck stage's
    # QSA row (terminates in at most max_stage_gdn steps).
    stage_states = cdiv(cdiv(num_gdn, num_target_qsa), pp_size)
    while True:
        # Cover stage_states GDN states as well as any single larger Mamba
        # state (e.g. TP-replicated PLE at high TP).
        target_row_bytes = max(stage_states * per_gdn_bytes, mamba_page_size)
        block_size = step * cdiv(target_row_bytes, stage_step_bytes)
        if pp_size == 1:
            break
        global_anchor_bytes = max(
            (block_size // compress_ratio) * total_row_bytes_per_group,
            mamba_page_size,
        )
        global_states_per_block = max(global_anchor_bytes // per_gdn_bytes, 1)
        num_gdn_groups = cdiv(num_gdn, global_states_per_block)
        projected_stage_states = cdiv(max_stage_gdn, num_gdn_groups)
        if projected_stage_states <= stage_states:
            break
        stage_states = projected_stage_states

    # Preserve a larger user-configured --block-size while aligning it up to
    # backend, checkpoint, and indexer-compression requirements.
    user_block_size = cache_config.block_size or 0
    return step * cdiv(max(block_size, user_block_size), step)


@dataclass
class Qwen4ExpQSAMetadata(AttentionMetadata):
    num_actual_tokens: int
    max_query_len: int
    block_table: torch.Tensor
    slot_mapping: torch.Tensor


class Qwen4ExpQSAMetadataBuilder(AttentionMetadataBuilder[Qwen4ExpQSAMetadata]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    supports_update_block_table = True
    supports_draft_decode_metadata_update = True

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> Qwen4ExpQSAMetadata:
        """Keep cache addresses shared with the current runner batch."""
        return Qwen4ExpQSAMetadata(
            num_actual_tokens=common_attn_metadata.num_actual_tokens,
            max_query_len=common_attn_metadata.max_query_len,
            block_table=common_attn_metadata.block_table_tensor,
            slot_mapping=common_attn_metadata.slot_mapping,
        )

    def update_block_table(
        self,
        metadata: Qwen4ExpQSAMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> Qwen4ExpQSAMetadata:
        """Reuse batch bounds while replacing cache-group-specific addresses."""
        return replace(metadata, block_table=blk_table, slot_mapping=slot_mapping)

    def update_draft_decode_metadata(self, metadata: Qwen4ExpQSAMetadata) -> None:
        """Decode batch bounds stay fixed and addresses reference runner buffers."""
        pass
