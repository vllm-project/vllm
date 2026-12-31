# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed.parallel_state import get_dcp_group, get_pcp_group
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.utils import PAD_SLOT_ID, get_dcp_local_seq_lens
from vllm.v1.attention.ops.pcp import (
    PCPTokenLayout,
    QuerySegment,
    segment_token_ids,
    zigzag_partition,
)
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import (
    InputBatch,
    InputBuffers,
)

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.dp_utils import DPSyncState
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState
    from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
    from vllm.v1.worker.utils import AttentionGroup

logger = init_logger(__name__)


class PCPAttentionGroups:
    """Split backends by token order while preserving KV cache group indices."""

    def __init__(self, groups: list[list["AttentionGroup"]]) -> None:
        self.source = groups
        self.local_groups: list[list[AttentionGroup]] = [[] for _ in groups]
        self.global_groups: list[list[AttentionGroup]] = [[] for _ in groups]
        for i, backends in enumerate(groups):
            for group in backends:
                if group.backend.uses_global_pcp_batch:
                    self.global_groups[i].append(group)
                else:
                    self.local_groups[i].append(group)

    def for_batch(self, groups: list[list["AttentionGroup"]]) -> "PCPAttentionGroups":
        # Profiling can temporarily filter out Mamba layers.
        return self if groups is self.source else PCPAttentionGroups(groups)


@dataclass(frozen=True, slots=True)
class PCPGlobalBatch:
    """Original requests and their cache views for this step."""

    batch: InputBatch
    layout: PCPTokenLayout
    attn_groups: PCPAttentionGroups
    block_tables: tuple[torch.Tensor, ...]
    slot_mappings: torch.Tensor

    def prepare_attn(
        self,
        state: "DefaultModelState",
        local_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list["AttentionGroup"]],
        kv_cache_config: "KVCacheConfig",
        for_capture: bool,
        ubatch_idx: int,
        model_specific_attn_metadata: "ModelSpecificAttnMetadata | None" = None,
    ) -> dict[str, Any]:
        from vllm.v1.worker.gpu.model_states.default import DefaultModelState

        groups = self.attn_groups.for_batch(attn_groups)
        # Only the original requests may update recurrent state.
        local = DefaultModelState.prepare_attn_for_batch(
            state,
            local_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            groups.local_groups,
            kv_cache_config,
            for_capture=for_capture,
            ubatch_idx=ubatch_idx,
            pcp_layout=self.layout,
        )
        metadata = state.prepare_attn_for_batch(
            self.batch,
            cudagraph_mode,
            self.block_tables,
            self.slot_mappings,
            groups.global_groups,
            kv_cache_config,
            for_capture=for_capture,
            ubatch_idx=ubatch_idx,
            model_specific_attn_metadata=model_specific_attn_metadata,
            pcp_layout=self.layout,
        )
        metadata.update(local)
        return metadata


@dataclass(frozen=True, slots=True)
class PCPBatchMetadata:
    """Per-step metadata of a PCP-partitioned batch.

    Presence on `InputBatch.pcp` marks the batch as PCP-partitioned (see
    `CommonAttentionMetadata.pcp_partitioned`). Unsharded capture and dummy
    batches omit partition statistics.
    """

    # Unpadded token count before PCP partitioning. Under adaptive verification,
    # this can be smaller than the sum of global_query_lens_np.
    global_num_tokens: int | None = None
    # [num_reqs], aligned with local request segments; requests may repeat.
    global_query_lens_np: np.ndarray | None = None
    global_seq_lens_cpu_upper_bound_np: np.ndarray | None = None
    # [num_reqs_after_padding], set only under PCP+DCP.
    dcp_local_seq_lens_cpu_upper_bound: torch.Tensor | None = None
    # Maximum number of request segments over all PCP ranks, at least one.
    max_num_segments: int | None = None
    global_view: PCPGlobalBatch | None = None


class PCPManager:
    """Partition each scheduled batch into rank-local PCP rows.

    Keep the original batch for sampling and expose its layout to layers
    that process tokens in global order.
    """

    def __init__(
        self,
        pcp_world_size: int,
        pcp_rank: int,
        device: torch.device,
        shard_decode_requests: bool,
        max_num_reqs: int | None = None,
        max_num_tokens: int | None = None,
        block_tables: BlockTables | None = None,
        dcp_world_size: int = 1,
        dcp_rank: int = 0,
        cp_interleave: int = 1,
        moe_gathers_tokens: bool = False,
    ) -> None:
        self.pcp_world_size = pcp_world_size
        self.pcp_rank = pcp_rank
        self.device = device
        self.dcp_world_size = dcp_world_size
        self.dcp_rank = dcp_rank
        self.cp_interleave = cp_interleave
        self.shard_decode_requests = shard_decode_requests
        self.moe_gathers_tokens = moe_gathers_tokens
        self._global_batch: InputBatch | None = None
        self._local_batch: InputBatch | None = None
        self._local_gather_idx: torch.Tensor | None = None
        self.draft_prefill_batch: InputBatch | None = None
        self._hidden_restore_idx: torch.Tensor | None = None
        self._padded_gather_idx: torch.Tensor | None = None
        self._gathered_kv_write_mask: torch.Tensor | None = None
        self._pad_slot_id = torch.tensor(PAD_SLOT_ID, dtype=torch.int64, device=device)
        # Padding mask over the PCP-gathered rows the MoE routes (rank-major).
        self._moe_is_padding = (
            torch.ones(max_num_tokens * pcp_world_size, dtype=torch.bool, device=device)
            if moe_gathers_tokens and max_num_tokens is not None
            else None
        )

        max_num_local_reqs = 2 * max_num_reqs if max_num_reqs is not None else None
        self._input_buffers = (
            InputBuffers(max_num_local_reqs, max_num_tokens, device)
            if max_num_local_reqs is not None and max_num_tokens is not None
            else None
        )
        self._max_num_local_reqs = max_num_local_reqs
        self._max_num_tokens = max_num_tokens
        self._global_view_indices: tuple[torch.Tensor, torch.Tensor] | None = None
        self.set_block_tables(block_tables)

    def set_attn_groups(self, groups: list[list["AttentionGroup"]]) -> None:
        self._attn_groups = PCPAttentionGroups(groups)
        if not any(self._attn_groups.global_groups):
            self._global_view_indices = None
            return
        # Reserve stable restore and gather indices for PIECEWISE graph replay.
        if self._global_view_indices is None:
            assert self._max_num_tokens is not None
            restore = torch.empty(
                self._max_num_tokens * self.pcp_world_size,
                dtype=torch.long,
                device=self.device,
            )
            self._global_view_indices = restore, torch.empty_like(restore)

    def set_block_tables(self, block_tables: BlockTables | None) -> None:
        self._block_tables = block_tables
        if block_tables is not None:
            self.cp_interleave = block_tables.cp_interleave
        max_num_local_reqs = self._max_num_local_reqs
        max_num_tokens = self._max_num_tokens
        device, pcp_world_size = self.device, self.pcp_world_size
        self._local_block_tables: tuple[torch.Tensor, ...] | None
        self._local_block_table_ptrs: torch.Tensor | None
        if block_tables is not None and max_num_local_reqs is not None:
            self._local_block_tables = tuple(
                table.new_zeros((max_num_local_reqs, table.shape[1]))
                for table in block_tables.input_block_tables
            )
            self._local_block_table_ptrs = torch.tensor(
                [table.data_ptr() for table in self._local_block_tables],
                dtype=torch.uint64,
                device=device,
            )
        else:
            self._local_block_tables = None
            self._local_block_table_ptrs = None
        num_kv_cache_groups = (
            block_tables.num_kv_cache_groups if block_tables is not None else 0
        )
        self._global_batch_slot_mappings = (
            torch.empty(
                num_kv_cache_groups,
                max_num_tokens,
                dtype=torch.int64,
                device=device,
            )
            if max_num_tokens is not None and num_kv_cache_groups > 0
            else None
        )
        self._gathered_kv_slot_mappings = (
            torch.empty(
                num_kv_cache_groups,
                max_num_tokens * pcp_world_size,
                dtype=torch.int64,
                device=device,
            )
            if max_num_tokens is not None and num_kv_cache_groups > 0
            else None
        )

    @staticmethod
    def validate_config(
        vllm_config: VllmConfig,
        supports_mm_inputs: bool,
    ) -> None:
        parallel_config = vllm_config.parallel_config
        model_config = vllm_config.model_config
        pcp_size = parallel_config.prefill_context_parallel_size
        if pcp_size <= 1:
            return

        if not model_config.use_mla:
            raise NotImplementedError("MRV2 PCP currently supports MLA models only.")
        if model_config.is_encoder_decoder:
            raise NotImplementedError(
                "MRV2 PCP does not support encoder-decoder models yet."
            )
        if supports_mm_inputs and model_config.is_mm_prefix_lm:
            raise NotImplementedError(
                "MRV2 PCP does not support bidirectional multimodal PrefixLM."
            )
        if supports_mm_inputs and not (
            current_platform.is_cuda()
            and model_config.architecture
            in (
                "DeepseekV41ForCausalLM",
                "GlmLoopForConditionalGeneration",
                "KimiVLForConditionalGeneration",
                "KimiK25ForConditionalGeneration",
            )
        ):
            raise NotImplementedError(
                "MRV2 PCP supports MM inputs on CUDA for DeepSeek-V4.1, "
                "GLM-5.4, Kimi-VL, and Kimi-K2.5/K2.6."
            )
        if vllm_config.lora_config is not None:
            raise NotImplementedError("MRV2 PCP does not support LoRA yet.")
        speculative_config = vllm_config.speculative_config
        if speculative_config is not None and (
            reason := speculative_config.speculator_config.pcp_unsupported_reason(
                parallel_config
            )
        ):
            raise NotImplementedError(reason)
        cudagraph_mode = vllm_config.compilation_config.cudagraph_mode
        is_sparse_mla = hasattr(model_config.hf_text_config, "index_topk")
        if parallel_config.max_dcp_size > 1 and not is_sparse_mla:
            # Dense MLA prefill sizes its DCP KV gather from each rank's own
            # chunk rows, so the ranks' collectives diverge (#53573).
            raise NotImplementedError("MRV2 PCP + DCP supports sparse MLA models only.")
        if (
            cudagraph_mode.has_full_cudagraphs()
            and not cudagraph_mode.separate_routine()
        ):
            raise NotImplementedError(
                "MRV2 PCP supports full CUDA graphs for decode-only routines. "
                "Use FULL_DECODE_ONLY, FULL_AND_PIECEWISE, PIECEWISE, or NONE."
            )
        if (
            parallel_config.max_dcp_size > 1
            and parallel_config.dcp_comm_backend != "ag_rs"
        ):
            raise NotImplementedError(
                "MRV2 PCP + DCP requires dcp_comm_backend='ag_rs'; got "
                f"'{parallel_config.dcp_comm_backend}'."
            )

    def replicated_requests(
        self, num_scheduled_tokens: np.ndarray, is_prefilling: np.ndarray
    ) -> np.ndarray:
        """Per global request, whether every PCP rank gets the whole query."""
        num_chunks = 2 * self.pcp_world_size
        query_lens = np.asarray(num_scheduled_tokens, dtype=np.int64)
        replicated = ~np.asarray(is_prefilling, dtype=np.bool_)
        if self.dcp_world_size > 1:
            chunk_sizes = (query_lens + num_chunks - 1) // num_chunks
            drops_a_chunk = (num_chunks - 1) * chunk_sizes >= query_lens
            replicated |= drops_a_chunk
        return replicated

    def _partition_queries(
        self, num_scheduled_tokens: np.ndarray, is_prefilling: np.ndarray
    ) -> list[list[QuerySegment]]:
        """Split the batch over the PCP ranks: decodes first, then prefills.

        Returns segments indexed by `[rank][segment]`.
        """
        num_decode_tokens = np.where(is_prefilling, 0, num_scheduled_tokens)
        decodes = [
            QuerySegment(request, 0, length)
            for request, length in enumerate(num_decode_tokens.tolist())
            if length
        ]
        prefills_by_rank = zigzag_partition(
            num_scheduled_tokens - num_decode_tokens,
            self.pcp_world_size,
            # Equal first chunks let every rank derive the same DCP chunk plan.
            distribute_evenly=False,
            replicated_mask=self.replicated_requests(
                num_scheduled_tokens, is_prefilling
            ),
        )
        # KV and hidden states are gathered back to every PCP rank, so decode
        # ownership does not need to persist across steps.
        num_owners = self.pcp_world_size if self.shard_decode_requests else 1
        return [
            decodes[rank % num_owners :: num_owners] + prefills
            for rank, prefills in enumerate(prefills_by_rank)
        ]

    def _build_batch_layout(
        self,
        num_scheduled_tokens: np.ndarray,
        num_computed_tokens: np.ndarray,
        is_prefilling: np.ndarray,
        query_start_loc_np: np.ndarray,
        padded_num_tokens: int | None = None,
    ) -> tuple[list[list[QuerySegment]], list[int]]:
        segments_by_rank = self._partition_queries(num_scheduled_tokens, is_prefilling)
        per_rank_num_tokens = [
            sum(segment.length for segment in segments) for segments in segments_by_rank
        ]

        # PCP=2 example:
        #   global batch:       [A B C D E F G]
        #   rank 0 / rank 1:    [A B G] / [C D E F]
        #   padded gathered:    [A B G _ | C D E F]
        #   hidden_restore_idx: [0, 1, 4, 5, 6, 7, 2]
        #   padded_gather_idx:  [0, 1, 6, 0, 2, 3, 4, 5]
        # Therefore global = gathered[hidden_restore_idx] and
        # padded_gathered = global[padded_gather_idx].
        hidden_restore_idx = np.empty(int(query_start_loc_np[-1]), dtype=np.int64)
        if padded_num_tokens is None:
            padded_num_tokens = max(per_rank_num_tokens)
        elif padded_num_tokens < max(per_rank_num_tokens):
            raise ValueError(
                "PCP padded token count is smaller than the largest rank-local "
                f"batch: {padded_num_tokens} < {max(per_rank_num_tokens)}."
            )
        num_expanded_tokens = padded_num_tokens * self.pcp_world_size
        padded_gather_idx = np.zeros(num_expanded_tokens, dtype=np.int64)
        gathered_kv_write_mask = np.zeros(num_expanded_tokens, dtype=np.bool_)
        for rank, segments in enumerate(segments_by_rank):
            start = rank * padded_num_tokens
            end = start + per_rank_num_tokens[rank]
            padded_gather_idx[start:end] = segment_token_ids(
                segments, query_start_loc_np
            )
        # Replicated rows contain identical KV, so rank 0 is the canonical
        # writer: assigning in reverse keeps each token's first occurrence.
        hidden_restore_idx[padded_gather_idx[::-1]] = np.arange(
            num_expanded_tokens, dtype=np.int64
        )[::-1]
        gathered_kv_write_mask[hidden_restore_idx] = True

        restore, gather = self._global_view_indices or (None, None)
        self._hidden_restore_idx = async_tensor_h2d(
            hidden_restore_idx,
            device=self.device,
            out=restore[: hidden_restore_idx.size] if restore is not None else None,
        )
        self._padded_gather_idx = async_tensor_h2d(
            padded_gather_idx,
            device=self.device,
            out=gather[:num_expanded_tokens] if gather is not None else None,
        )
        self._gathered_kv_write_mask = async_tensor_h2d(
            gathered_kv_write_mask, device=self.device
        )
        return segments_by_rank, per_rank_num_tokens

    def get_num_tokens_for_dispatch(
        self,
        num_scheduled_tokens: np.ndarray,
        is_prefilling: np.ndarray,
    ) -> int:
        """Return the largest real rank-local batch before graph padding."""
        segments_by_rank = self._partition_queries(num_scheduled_tokens, is_prefilling)
        return max(
            sum(segment.length for segment in segments) for segments in segments_by_rank
        )

    @staticmethod
    def _resolve_num_reqs_after_padding(
        input_batch: InputBatch,
        padded_num_reqs: int | None,
        num_local_reqs: int,
    ) -> int:
        if padded_num_reqs is None:
            return num_local_reqs
        if input_batch.has_prefill:
            raise RuntimeError("PCP FULL graphs require a decode-only batch.")
        assert padded_num_reqs >= num_local_reqs, (
            "PCP graph request capacity must cover the rank-local batch: "
            f"{padded_num_reqs} < {num_local_reqs}."
        )
        return padded_num_reqs

    @property
    def input_buffers(self) -> InputBuffers:
        assert self._input_buffers is not None
        return self._input_buffers

    @property
    def global_batch(self) -> InputBatch:
        assert self._global_batch is not None
        return self._global_batch

    def _local_indices(self, gathered: torch.Tensor, local_tokens: int) -> torch.Tensor:
        start = self.pcp_rank * local_tokens
        return gathered[start : start + local_tokens]

    def _global_view(
        self, batch: InputBatch, local_tokens: int, *, dummy: bool = False
    ) -> PCPGlobalBatch | None:
        if self._global_view_indices is None:
            return None
        assert self._global_batch_slot_mappings is not None
        assert self._block_tables is not None
        restore_buffer, gather_buffer = self._global_view_indices
        restore = restore_buffer[: local_tokens * self.pcp_world_size]
        if dummy:
            local = self._local_indices(gather_buffer, local_tokens)
            restore.zero_()
            local.zero_()
        else:
            assert self._local_gather_idx is not None
            local = self._local_gather_idx
            restore[batch.num_tokens :].zero_()
        n = batch.num_reqs
        return PCPGlobalBatch(
            batch=batch,
            attn_groups=self._attn_groups,
            layout=PCPTokenLayout(
                restore_indices=restore,
                local_indices=local,
                local_padding=self.input_buffers.is_padding[:local_tokens],
                num_tokens=batch.num_tokens,
            ),
            block_tables=tuple(t[:n] for t in self._block_tables.input_block_tables),
            slot_mappings=self._global_batch_slot_mappings[:, : batch.num_tokens],
        )

    def partition_batch(
        self, input_batch: InputBatch, batch_desc: "BatchExecutionDescriptor"
    ) -> InputBatch:
        assert self._input_buffers is not None
        input_buffers = self._input_buffers

        global_batch = input_batch
        self._global_batch = global_batch

        num_scheduled_tokens = global_batch.num_scheduled_tokens
        num_computed_tokens = global_batch.num_computed_tokens_np
        is_prefilling = global_batch.is_prefilling_np

        padded_num_tokens = None
        padded_num_reqs = None
        if batch_desc.cg_mode != CUDAGraphMode.NONE:
            padded_num_tokens = batch_desc.num_tokens
            if batch_desc.cg_mode == CUDAGraphMode.FULL:
                padded_num_reqs = batch_desc.num_reqs

        segments_by_rank, per_rank_num_tokens = self._build_batch_layout(
            num_scheduled_tokens,
            num_computed_tokens,
            is_prefilling,
            global_batch.query_start_loc_np,
            padded_num_tokens=padded_num_tokens,
        )

        local_segments = segments_by_rank[self.pcp_rank] or [QuerySegment(0, 0, 0)]
        local_to_global_batch_req_idx_np, local_offsets, local_num_scheduled_tokens = (
            np.array(local_segments, dtype=np.int32).T
        )

        num_local_reqs = len(local_segments)
        num_reqs_after_padding = self._resolve_num_reqs_after_padding(
            global_batch, padded_num_reqs, num_local_reqs
        )
        if num_reqs_after_padding > input_buffers.max_num_reqs:
            raise RuntimeError(
                "PCP padded local request count exceeds the MRV2 input buffer size: "
                f"{num_reqs_after_padding} > {input_buffers.max_num_reqs}."
            )

        local_start_pos_np = (
            num_computed_tokens[local_to_global_batch_req_idx_np] + local_offsets
        ).astype(np.int32, copy=False)
        local_to_global_req_idx_np = global_batch.idx_mapping_np[
            local_to_global_batch_req_idx_np
        ]
        local_req_ids = [
            global_batch.req_ids[global_batch_req_idx]
            for global_batch_req_idx in local_to_global_batch_req_idx_np
        ]

        num_local_tokens = int(local_num_scheduled_tokens.sum())
        num_local_tokens_padded = (
            max(per_rank_num_tokens) if padded_num_tokens is None else padded_num_tokens
        )
        fresh_prefills = int(
            np.count_nonzero(is_prefilling & (num_computed_tokens == 0))
        )
        continued_prefills = int(
            np.count_nonzero(is_prefilling & (num_computed_tokens > 0))
        )
        logger.debug(
            "PCP batch: rank=%d global_batch_reqs=%d fresh_prefills=%d "
            "continued_prefills=%d decodes=%d local_reqs=%d "
            "local_tokens=%d per_rank_tokens=%s",
            self.pcp_rank,
            global_batch.num_reqs,
            fresh_prefills,
            continued_prefills,
            global_batch.num_reqs - fresh_prefills - continued_prefills,
            num_local_reqs,
            num_local_tokens,
            per_rank_num_tokens,
        )
        if num_local_tokens_padded > input_buffers.max_num_tokens:
            raise RuntimeError(
                "PCP local token count exceeds the MRV2 input buffer size: "
                f"{num_local_tokens_padded} > {input_buffers.max_num_tokens}."
            )
        assert self._padded_gather_idx is not None
        local_gather_idx = self._local_indices(
            self._padded_gather_idx, num_local_tokens_padded
        )
        self._local_gather_idx = local_gather_idx
        torch.index_select(
            global_batch.input_ids,
            0,
            local_gather_idx,
            out=input_buffers.input_ids[:num_local_tokens_padded],
        )
        # Keep the GPU request-state cursor materialized by prepare_inputs().
        # The CPU cursor can lag after speculative rejection.
        torch.index_select(
            global_batch.positions,
            0,
            local_gather_idx,
            out=input_buffers.positions[:num_local_tokens_padded],
        )

        local_query_start_loc_np = np.empty(
            input_buffers.max_num_reqs + 1, dtype=np.int32
        )
        local_query_start_loc_np[0] = 0
        local_query_start_loc_out = local_query_start_loc_np[1 : num_local_reqs + 1]
        np.cumsum(local_num_scheduled_tokens, out=local_query_start_loc_out)
        local_query_start_loc_np[num_local_reqs + 1 :] = num_local_tokens
        async_tensor_h2d(local_query_start_loc_np, out=input_buffers.query_start_loc)
        local_query_start_loc = input_buffers.query_start_loc[
            : num_reqs_after_padding + 1
        ]

        local_to_global_req_idx = async_tensor_h2d(
            local_to_global_req_idx_np, device=self.device
        )
        seq_lens = input_buffers.seq_lens[:num_reqs_after_padding]
        real_seq_lens = seq_lens[:num_local_reqs]
        if num_local_tokens > 0:
            local_end_positions = torch.index_select(
                input_buffers.positions,
                0,
                local_query_start_loc[1 : num_local_reqs + 1] - 1,
            )
            real_seq_lens.copy_(local_end_positions + 1)
        else:
            real_seq_lens.zero_()
        seq_lens[num_local_reqs:].zero_()
        is_padding = input_buffers.is_padding[:num_local_tokens_padded]
        is_padding[:num_local_tokens].fill_(False)
        is_padding[num_local_tokens:].fill_(True)
        if num_local_tokens_padded > num_local_tokens:
            input_buffers.input_ids[:num_local_tokens_padded].masked_fill_(
                is_padding, 0
            )
            input_buffers.positions[:num_local_tokens_padded].masked_fill_(
                is_padding, 0
            )
        if self._moe_is_padding is not None:
            rows = np.arange(num_local_tokens_padded)
            gathered = rows >= np.array(per_rank_num_tokens)[:, None]
            is_padding = async_tensor_h2d(
                gathered.ravel(), out=self._moe_is_padding[: gathered.size]
            )

        local_prefill_len_np = global_batch.prefill_len_np[
            local_to_global_batch_req_idx_np
        ]
        local_num_computed_prefill_tokens_np = np.minimum(
            local_start_pos_np, local_prefill_len_np
        )
        real_local_is_prefilling_np = (
            local_num_computed_prefill_tokens_np < local_prefill_len_np
        )
        local_is_prefilling_np = np.zeros(num_reqs_after_padding, dtype=np.bool_)
        local_is_prefilling_np[:num_local_reqs] = real_local_is_prefilling_np
        local_has_prefill = bool(local_is_prefilling_np.any())
        seq_lens_cpu_upper_bound_np = np.zeros(num_reqs_after_padding, dtype=np.int32)
        seq_lens_cpu_upper_bound_np[:num_local_reqs] = (
            local_start_pos_np + local_num_scheduled_tokens
        )
        dcp_local_seq_lens_cpu_upper_bound = None
        if self.dcp_world_size > 1:
            # The largest DCP shard of each row's whole request, identical on
            # every PCP rank: the sparse backends pad their KV gather to it.
            request_seq_lens = (num_computed_tokens + num_scheduled_tokens)[
                local_to_global_batch_req_idx_np
            ]
            real_dcp_local_seq_lens_cpu_upper_bound = get_dcp_local_seq_lens(
                torch.from_numpy(request_seq_lens.astype(np.int32)),
                self.dcp_world_size,
                0,
                self.cp_interleave,
            )
            dcp_local_seq_lens_cpu_upper_bound = torch.zeros(
                num_reqs_after_padding, dtype=torch.int32
            )
            dcp_local_seq_lens_cpu_upper_bound[:num_local_reqs].copy_(
                real_dcp_local_seq_lens_cpu_upper_bound
            )

        # Sampling uses the global batch after the hidden states are restored.
        self._local_batch = replace(
            input_batch,
            req_ids=local_req_ids,
            num_reqs=num_local_reqs,
            num_reqs_after_padding=num_reqs_after_padding,
            idx_mapping=local_to_global_req_idx,
            idx_mapping_np=local_to_global_req_idx_np,
            num_scheduled_tokens=local_num_scheduled_tokens,
            num_tokens=num_local_tokens,
            num_tokens_after_padding=num_local_tokens_padded,
            query_start_loc=local_query_start_loc,
            query_start_loc_np=local_query_start_loc_np[: num_reqs_after_padding + 1],
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=torch.from_numpy(seq_lens_cpu_upper_bound_np),
            dcp_local_seq_lens=None,
            pcp=PCPBatchMetadata(
                global_view=self._global_view(global_batch, num_local_tokens_padded),
                global_num_tokens=global_batch.num_tokens,
                global_query_lens_np=num_scheduled_tokens[
                    local_to_global_batch_req_idx_np
                ],
                global_seq_lens_cpu_upper_bound_np=global_batch.seq_lens_cpu_upper_bound.numpy()[
                    local_to_global_batch_req_idx_np
                ],
                dcp_local_seq_lens_cpu_upper_bound=dcp_local_seq_lens_cpu_upper_bound,
                max_num_segments=max(1, max(map(len, segments_by_rank))),
            ),
            num_computed_tokens_np=local_start_pos_np,
            prefill_len_np=local_prefill_len_np,
            num_computed_prefill_tokens_np=local_num_computed_prefill_tokens_np,
            is_prefilling_np=local_is_prefilling_np,
            max_seq_len_np=None,
            has_prefill=local_has_prefill,
            decode_graph_eligible=not local_has_prefill,
            prefill_runs_as_decode_np=None,
            input_ids=input_buffers.input_ids[:num_local_tokens_padded],
            positions=input_buffers.positions[:num_local_tokens_padded],
            is_padding=is_padding,
            prompt_lens=None,
        )
        return self._local_batch

    def should_partition_profile(self, is_profile: bool) -> bool:
        """Profile a rank-local prefill only when MoE keeps tokens local."""
        return is_profile and not self.moe_gathers_tokens

    def prepare_inputs_for_capture_or_profile(
        self,
        input_batch: InputBatch,
        batch_desc: "BatchExecutionDescriptor | None" = None,
        dp_sync_state: "DPSyncState | None" = None,
    ) -> tuple[InputBatch, "DPSyncState | None"]:
        """Shard fresh profile prefills and stage all other dummy batches in full.

        Unsharded batches are still marked partitioned: their slot mappings
        come from `get_dummy_slot_mappings`, which covers every PCP rank's rows.
        """
        if input_batch.has_prefill:
            assert batch_desc is not None
            input_batch = self.partition_batch(input_batch, batch_desc)
            if dp_sync_state is not None:
                # Each DP rank runs the same padded PCP shard size. The forward
                # context and drafter must see that size and prefill semantics.
                dp_sync_state = replace(
                    dp_sync_state,
                    num_tokens_across_dp=torch.full_like(
                        dp_sync_state.num_tokens_across_dp,
                        input_batch.num_tokens_after_padding,
                    ),
                    uniform_token_count=None,
                    max_query_len=None,
                )
            return input_batch, dp_sync_state

        input_buffers = self.input_buffers
        num_reqs = input_batch.num_reqs_after_padding
        num_tokens = input_batch.num_tokens_after_padding
        input_batch = replace(
            input_batch,
            input_ids=input_buffers.input_ids[:num_tokens].copy_(input_batch.input_ids),
            positions=input_buffers.positions[:num_tokens].copy_(input_batch.positions),
            is_padding=self.moe_is_padding(
                input_buffers.is_padding[:num_tokens].copy_(input_batch.is_padding)
            ),
            query_start_loc=input_buffers.query_start_loc[: num_reqs + 1].copy_(
                input_batch.query_start_loc
            ),
            seq_lens=input_buffers.seq_lens[:num_reqs].copy_(input_batch.seq_lens),
        )
        # Unsharded dummy runs bypass partition_batch. Use the staged views
        # so subsequent profiling context updates reach both layouts.
        view = self._global_view(input_batch, num_tokens, dummy=True)
        if view is not None:
            input_batch = replace(input_batch)
            self._global_batch = input_batch
            self._local_batch = None
        input_batch.pcp = PCPBatchMetadata(global_view=view)
        return input_batch, dp_sync_state

    def moe_is_padding(self, is_padding: torch.Tensor) -> torch.Tensor:
        """Expand a capture/dummy padding mask, identical on every PCP rank, to
        the rows the MoE routes."""
        if self._moe_is_padding is None:
            return is_padding
        out = self._moe_is_padding[: self.pcp_world_size * is_padding.shape[0]]
        out.view(self.pcp_world_size, -1).copy_(is_padding)
        return out

    def get_dummy_block_tables(self, num_reqs: int) -> tuple[torch.Tensor, ...]:
        assert self._local_block_tables is not None
        if self._global_view_indices is not None:
            assert self._block_tables is not None
            self._block_tables.get_dummy_block_tables(self._block_tables.max_num_reqs)
        return tuple(
            block_table[:num_reqs].zero_() for block_table in self._local_block_tables
        )

    def prepare_attn(
        self, input_batch: InputBatch
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        assert self._block_tables is not None
        assert self._local_block_tables is not None
        assert self._local_block_table_ptrs is not None
        block_tables = self._block_tables.gather_block_tables(
            input_batch.idx_mapping,
            input_batch.num_reqs_after_padding,
            out=self._local_block_tables,
            out_ptrs=self._local_block_table_ptrs,
        )
        if input_batch.pcp is not None and (view := input_batch.pcp.global_view):
            batch = view.batch
            self._block_tables.gather_block_tables(batch.idx_mapping, batch.num_reqs)
        slot_mappings = self.prepare_slot_mappings()
        return block_tables, slot_mappings

    def prepare_slot_mappings(self) -> torch.Tensor:
        assert self._block_tables is not None
        assert self._global_batch_slot_mappings is not None
        assert self._global_batch is not None
        global_batch = self._global_batch
        global_batch_slot_mappings = self._block_tables.compute_slot_mappings(
            global_batch.idx_mapping,
            global_batch.query_start_loc,
            global_batch.positions,
            global_batch.num_tokens,
            out=self._global_batch_slot_mappings,
        )
        return self._convert_to_gathered_slot_mappings(global_batch_slot_mappings)

    def get_dummy_slot_mappings(self, num_tokens: int) -> torch.Tensor:
        assert self._gathered_kv_slot_mappings is not None
        if self._global_view_indices is not None:
            assert self._global_batch_slot_mappings is not None
            self._global_batch_slot_mappings.fill_(PAD_SLOT_ID)
        self._gathered_kv_slot_mappings.fill_(PAD_SLOT_ID)
        return self._gathered_kv_slot_mappings[:, : num_tokens * self.pcp_world_size]

    def _convert_to_gathered_slot_mappings(
        self, global_batch_slot_mappings: torch.Tensor
    ) -> torch.Tensor:
        assert self._padded_gather_idx is not None
        assert self._gathered_kv_write_mask is not None
        padded_gather_idx = self._padded_gather_idx
        num_expanded_tokens = padded_gather_idx.shape[0]
        if self._gathered_kv_slot_mappings is None:
            self._gathered_kv_slot_mappings = global_batch_slot_mappings.new_empty(
                global_batch_slot_mappings.shape[0], num_expanded_tokens
            )
        gathered_kv_slot_mappings = self._gathered_kv_slot_mappings[
            :, :num_expanded_tokens
        ]
        torch.index_select(
            global_batch_slot_mappings,
            1,
            padded_gather_idx,
            out=gathered_kv_slot_mappings,
        )
        torch.where(
            self._gathered_kv_write_mask.unsqueeze(0),
            gathered_kv_slot_mappings,
            self._pad_slot_id,
            out=gathered_kv_slot_mappings,
        )
        return gathered_kv_slot_mappings

    def restore_buffer(self, buf: torch.Tensor) -> None:
        """Restore global batch rows in `buf` from each PCP rank's padded rows."""
        if self._padded_gather_idx is None:
            return
        num_local = self._padded_gather_idx.shape[0] // self.pcp_world_size
        rows = self.restore_hidden_states(buf[:num_local])
        buf[: len(rows)] = rows

    def restore_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._hidden_restore_idx is None:
            return hidden_states
        gathered = get_pcp_group().all_gather(hidden_states, dim=0)
        return gathered[self._hidden_restore_idx]

    def get_draft_input_buffers(
        self, input_buffers: InputBuffers, num_tokens: int
    ) -> tuple[InputBatch | InputBuffers, torch.Tensor]:
        """Return draft inputs and their MoE routing padding mask."""
        batch = self.draft_prefill_batch
        if batch is not None:
            return batch, batch.is_padding
        return input_buffers, self.moe_is_padding(input_buffers.is_padding[:num_tokens])

    def prepare_draft_prefill(
        self, input_batch: InputBatch, input_ids: torch.Tensor
    ) -> None:
        self.draft_prefill_batch = None
        if input_batch is not self._global_batch or self._local_batch is None:
            return
        local_batch = self._local_batch
        assert self._local_gather_idx is not None
        num_local_tokens = self._local_gather_idx.shape[0]
        torch.index_select(
            input_ids,
            0,
            self._local_gather_idx,
            out=local_batch.input_ids[:num_local_tokens],
        )
        self.draft_prefill_batch = local_batch

    def restore_draft_prefill(
        self,
        last_hidden_states: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.draft_prefill_batch is None:
            return last_hidden_states, hidden_states
        local_last_hidden_states = last_hidden_states
        last_hidden_states = self.restore_hidden_states(local_last_hidden_states)
        hidden_states = (
            last_hidden_states
            if local_last_hidden_states is hidden_states
            else self.restore_hidden_states(hidden_states)
        )
        self.draft_prefill_batch = None
        return last_hidden_states, hidden_states

    def sync_drafts(
        self,
        draft_tokens: torch.Tensor,
        idx_mapping: torch.Tensor,
        draft_logits: "DraftLogitsCache | None",
    ) -> None:
        """Broadcast PCP rank 0's drafts and draft logits.

        Replicated drafts are not bitwise identical across PCP ranks, but every
        rank must verify the same proposal and distribution.
        """
        pcp_group = get_pcp_group()
        pcp_group.broadcast(draft_tokens, src=0)
        if draft_logits is not None:
            # Draft logits are indexed by persistent request slots.
            logits = draft_logits.values[idx_mapping]
            pcp_group.broadcast(logits, src=0)
            draft_logits.values[idx_mapping] = logits

    def restore_for_sampling(
        self, hidden_states: torch.Tensor, aux_hidden_states: list[torch.Tensor] | None
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None, InputBatch]:
        assert self._global_batch is not None
        hidden_states = self.restore_hidden_states(hidden_states)
        if aux_hidden_states is not None:
            aux_hidden_states = [
                self.restore_hidden_states(states) for states in aux_hidden_states
            ]
        return hidden_states, aux_hidden_states, self._global_batch


def maybe_build_pcp_manager(
    vllm_config: VllmConfig,
    device: torch.device,
    supports_mm_inputs: bool,
    block_tables: BlockTables | None = None,
    cls: type[PCPManager] = PCPManager,
) -> PCPManager | None:
    parallel_config = vllm_config.parallel_config
    pcp_size = parallel_config.prefill_context_parallel_size
    if pcp_size <= 1:
        return None

    cls.validate_config(vllm_config, supports_mm_inputs)

    pcp_rank = get_pcp_group().rank_in_group
    dcp_size = parallel_config.max_dcp_size
    dcp_rank = get_dcp_group().rank_in_group if dcp_size > 1 else 0

    return cls(
        pcp_world_size=pcp_size,
        pcp_rank=pcp_rank,
        device=device,
        shard_decode_requests=parallel_config.pcp_shard_decode_requests,
        max_num_reqs=vllm_config.scheduler_config.max_num_seqs,
        max_num_tokens=vllm_config.scheduler_config.max_num_batched_tokens,
        block_tables=block_tables,
        dcp_world_size=dcp_size,
        dcp_rank=dcp_rank,
        cp_interleave=parallel_config.cp_kv_cache_interleave_size,
        # Without EP all2all kernels, MoERunner all-gathers PCP tokens to route.
        moe_gathers_tokens=not parallel_config.enable_expert_parallel,
    )
