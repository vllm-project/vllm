# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Main-attention metadata and packed cache sizing shared by QSA implementations."""

import math
from dataclasses import dataclass, replace
from typing import ClassVar

import torch

from vllm.config import VllmConfig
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
    row (including MTP QSA draft layers when enabled) and splits GDN layers into
    groups that fit that row. Size the row to fit one GDN cycle per QSA layer
    (`cdiv(num_gdn, num_target_qsa)`, e.g. 3 GDN states for Qwen4's 3:1 ratio),
    keeping GDN block fill >= 95% across NVFP4/FP8/BF16 while shrinking pool
    blocks and avoiding per-layer Mamba padding.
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
    num_row_qsa = num_target_qsa + num_mtp_qsa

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

    row_bytes_per_group = num_row_qsa * (
        main_bytes_per_token * compress_ratio + indexer_head_dim * indexer_elem_bytes
    )
    states_per_row = cdiv(num_gdn, num_target_qsa)
    per_gdn_bytes = mamba_page_size if gdn_state_bytes is None else gdn_state_bytes
    # Cover states_per_row GDN states as well as any single larger Mamba state
    # (e.g. TP-replicated PLE at high TP).
    target_row_bytes = max(states_per_row * per_gdn_bytes, mamba_page_size)
    step = math.lcm(alignment, compress_ratio)
    step_bytes = (step // compress_ratio) * row_bytes_per_group
    return step * cdiv(target_row_bytes, step_bytes)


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
