# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Main-attention metadata shared by the QSA platform implementations."""

from dataclasses import dataclass, replace
from typing import ClassVar

import torch

from vllm.config import VllmConfig
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    AttentionMetadata,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.hisparse.runtime import (
    HiSparsePrefillStagingPlan,
    build_hisparse_prefill_staging_plan,
    hisparse_staging_block_capacity,
)
from vllm.v1.kv_cache_interface import AttentionSpec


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
