# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PrefixLM model state shared by the slot-decision models."""

from typing import Any

import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.core.sched.prefix_lm_scheduler import prefix_lm_len
from vllm.v1.core.single_type_kv_cache_manager import get_kv_cache_kind
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpecKind
from vllm.v1.worker.gpu.attn_utils import build_attn_metadata
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.utils import AttentionGroup


class PrefixLMMixin(DefaultModelState):
    """Place before hybrid states so they build the non-full-attention groups."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.blocks: dict[str, list[tuple[int, int]]] = {}

    def get_additional_cg_support(self) -> tuple[AttentionCGSupport, str | None]:
        # A FULL graph applies no ranges, so only one-token decodes may run in one.
        return AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE, type(self).__name__

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, block_tables: BlockTables
    ) -> None:
        super().initialize_kv_cache(kv_cache_config, block_tables)
        # Sliding-window groups also hold an AttentionSpec, so read the kind.
        self.full_groups = [
            get_kv_cache_kind(group.manager_config, group.kv_cache_specs.values())
            == KVCacheSpecKind.FULL_ATTENTION
            for group in kv_cache_config.kv_cache_groups
        ]

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        if new_req_data.mm_features:
            # The encoder budget can end a step inside the prompt.
            return
        ids = new_req_data.prompt_token_ids
        prefix_len = prefix_lm_len(new_req_data.sampling_params, ids)
        if prefix_len is not None:
            assert ids is not None
            blocks = [(0, prefix_len - 1)]
            if prefix_len < len(ids):
                blocks.append((prefix_len, len(ids) - 1))
            self.blocks[new_req_data.req_id] = blocks

    def remove_request(self, req_id: str) -> None:
        super().remove_request(req_id)
        self.blocks.pop(req_id, None)

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    ) -> dict[str, Any]:
        ranges = self._block_ranges(input_batch)
        attn_metadata = super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            [[] if full else g for full, g in zip(self.full_groups, attn_groups)],
            kv_cache_config,
            for_capture,
            ubatch_idx,
            model_specific_attn_metadata,
        )
        return attn_metadata | build_attn_metadata(
            [g if full else [] for full, g in zip(self.full_groups, attn_groups)],
            input_batch,
            block_tables,
            slot_mappings,
            kv_cache_config,
            padded=cudagraph_mode == CUDAGraphMode.FULL,
            max_seq_len=self.max_model_len if for_capture else None,
            is_prefilling=torch.from_numpy(input_batch.is_prefilling_np),
            # A FULL graph runs one-token queries, which the blocks leave causal.
            mm_req_doc_ranges=None if cudagraph_mode == CUDAGraphMode.FULL else ranges,
            for_cudagraph_capture=for_capture,
            rswa_prefix_lens=input_batch.prompt_lens,
            req_idx=input_batch.idx_mapping_np,
            ubatch_idx=ubatch_idx,
            fast_prefill=input_batch.fast_prefill,
            model_specific_attn_metadata=model_specific_attn_metadata,
        )

    def _block_ranges(
        self, input_batch: InputBatch
    ) -> dict[int, list[tuple[int, int]]] | None:
        if not self.blocks or not input_batch.has_prefill:
            return None
        ranges: dict[int, list[tuple[int, int]]] = {}
        for i, req_id in enumerate(input_batch.req_ids):
            # Decode queries follow every block, where the mask is causal.
            if (
                not input_batch.is_prefilling_np[i]
                or (blocks := self.blocks.get(req_id)) is None
            ):
                continue
            # A step that ends inside a block computes the KV of its earlier
            # tokens without the later ones.
            end = int(
                input_batch.num_computed_prefill_tokens_np[i]
                + input_batch.num_scheduled_tokens[i]
            )
            if end <= blocks[-1][1] and end != blocks[0][1] + 1:
                raise RuntimeError(
                    f"PrefixLM request {req_id} is scheduled up to token "
                    f"{end}, inside one of its blocks {blocks}"
                )
            ranges[i] = blocks
        return ranges or None
