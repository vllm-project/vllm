# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bidirectional prompt ranges for PrefixLM requests on hybrid models."""

from typing import Any, ClassVar

import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.core.sched.prefix_lm_scheduler import prefix_lm_len, prefix_lm_set
from vllm.v1.core.single_type_kv_cache_manager import get_kv_cache_kind
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, KVCacheSpecKind
from vllm.v1.worker.gpu.attn_utils import build_attn_metadata
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.utils import AttentionGroup


class PrefixLMModelState(MambaHybridModelState):
    """Makes a PrefixLM request's prefix and question its bidirectional ranges
    on its full-attention layers."""

    ranges_with_media: ClassVar[bool] = False
    """Whether a request with media gets its ranges. Such a request must be
    prefilled in one step."""

    question_sets: ClassVar[bool] = False
    """Whether a request may pack questions as a set (`PREFIX_LM_SET`)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.blocks: dict[str, list[tuple[int, int]]] = {}
        self.set_states: dict[str, int] = {}

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        if new_req_data.mm_features and not self.ranges_with_media:
            # The encoder budget can end a step inside the prompt.
            return
        ids = new_req_data.prompt_token_ids
        prefix_len = prefix_lm_len(new_req_data.sampling_params, ids)
        if prefix_len is None:
            return
        assert ids is not None
        req_id = new_req_data.req_id
        packed = prefix_lm_set(new_req_data.sampling_params, ids)
        if self.question_sets and packed is not None and prefix_len == len(ids):
            self.set_states[req_id], self.blocks[req_id] = packed
            return
        blocks = [(0, prefix_len - 1)]
        if prefix_len < len(ids):
            blocks.append((prefix_len, len(ids) - 1))
        self.blocks[req_id] = blocks

    def remove_request(self, req_id: str) -> None:
        super().remove_request(req_id)
        self.blocks.pop(req_id, None)
        self.set_states.pop(req_id, None)

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        *args,
        **kwargs,
    ) -> dict[str, Any]:
        ranges = self._block_ranges(input_batch)
        # A FULL graph runs one-token queries, which the ranges leave causal.
        ranged = ranges is not None and cudagraph_mode != CUDAGraphMode.FULL
        # With ranges, this state builds the full-attention groups.
        own = [
            ranged and self._ranged_group(group)
            for group in kv_cache_config.kv_cache_groups
        ]
        attn_metadata = super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            [[] if o else g for o, g in zip(own, attn_groups)],
            kv_cache_config,
            *args,
            **kwargs,
        )
        if not ranged:
            return attn_metadata
        num_reqs = input_batch.num_reqs
        return attn_metadata | build_attn_metadata(
            attn_groups=[g if o else [] for o, g in zip(own, attn_groups)],
            num_reqs=num_reqs,
            num_tokens=input_batch.num_tokens,
            query_start_loc_gpu=input_batch.query_start_loc,
            query_start_loc_cpu=torch.from_numpy(input_batch.query_start_loc_np),
            max_query_len=input_batch.max_query_len
            or int(input_batch.num_scheduled_tokens.max()),
            seq_lens=input_batch.seq_lens,
            max_seq_len=int(input_batch.seq_lens_cpu_upper_bound[:num_reqs].max()),
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            kv_cache_config=kv_cache_config,
            seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound,
            mm_req_doc_ranges=ranges,
            mm_req_set_states=self._set_state_lens(input_batch),
            rswa_prefix_lens=input_batch.prompt_lens,
        )

    @staticmethod
    def _ranged_group(group: KVCacheGroup) -> bool:
        kind = get_kv_cache_kind(group.manager_config, group.distinct_specs)
        return kind == KVCacheSpecKind.FULL_ATTENTION

    def _block_ranges(
        self, input_batch: InputBatch
    ) -> dict[int, list[tuple[int, int]]] | None:
        if not self.blocks:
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
            packed = req_id in self.set_states
            if end <= blocks[-1][1] and (packed or end != blocks[0][1] + 1):
                raise RuntimeError(
                    f"PrefixLM request {req_id} is scheduled up to token "
                    f"{end}, inside one of its blocks {blocks}"
                )
            ranges[i] = blocks
        return ranges or None

    def _set_state_lens(self, input_batch: InputBatch) -> dict[int, int] | None:
        states = {
            i: self.set_states[req_id]
            for i, req_id in enumerate(input_batch.req_ids)
            if input_batch.is_prefilling_np[i] and req_id in self.set_states
        }
        return states or None
