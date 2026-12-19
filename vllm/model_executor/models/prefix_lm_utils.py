# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PrefixLM model state shared by the slot-decision models."""

from typing import Any, ClassVar

import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.core.sched.prefix_lm_scheduler import prefix_lm_len, prefix_lm_set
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

    ranges_with_media: ClassVar[bool] = False
    """Whether a request with media gets its ranges. Such a request must be
    prefilled in one step."""

    question_sets: ClassVar[bool] = False
    """Whether a request may pack questions as a set (`PREFIX_LM_SET`)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.blocks: dict[str, list[tuple[int, int]]] = {}
        self.set_states: dict[str, int] = {}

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
        if cudagraph_mode == CUDAGraphMode.FULL:
            num_reqs = input_batch.num_reqs_after_padding
            num_tokens = input_batch.num_tokens_after_padding
        else:
            num_reqs = input_batch.num_reqs
            num_tokens = input_batch.num_tokens
        max_query_len = input_batch.max_query_len
        if max_query_len is None:
            max_query_len = input_batch.num_scheduled_tokens.max().item()
        seq_lens_cpu_upper_bound = input_batch.seq_lens_cpu_upper_bound
        if for_capture:
            max_seq_len = self.max_model_len
        else:
            max_seq_len = seq_lens_cpu_upper_bound[:num_reqs].max().item()
        pcp = input_batch.pcp
        return attn_metadata | build_attn_metadata(
            attn_groups=[
                g if full else [] for full, g in zip(self.full_groups, attn_groups)
            ],
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            query_start_loc_gpu=input_batch.query_start_loc[: num_reqs + 1],
            query_start_loc_cpu=torch.from_numpy(
                input_batch.query_start_loc_np[: num_reqs + 1]
            ),
            max_query_len=max_query_len,
            seq_lens=input_batch.seq_lens,
            max_seq_len=max_seq_len,
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            kv_cache_config=kv_cache_config,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            dcp_local_seq_lens=input_batch.dcp_local_seq_lens,
            dcp_local_seq_lens_cpu_upper_bound=(
                None if pcp is None else pcp.dcp_local_seq_lens_cpu_upper_bound
            ),
            positions=input_batch.positions,
            is_prefilling=torch.from_numpy(input_batch.is_prefilling_np),
            # A FULL graph runs one-token queries, which the blocks leave causal.
            mm_req_doc_ranges=None if cudagraph_mode == CUDAGraphMode.FULL else ranges,
            mm_req_set_states=(
                None
                if cudagraph_mode == CUDAGraphMode.FULL
                else self._set_state_lens(input_batch)
            ),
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
