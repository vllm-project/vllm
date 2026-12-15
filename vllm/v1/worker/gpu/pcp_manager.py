# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.config import CUDAGraphMode, ParallelGroup, VllmConfig
from vllm.distributed.parallel_state import get_dcp_group, get_pcp_group
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.utils import PAD_SLOT_ID, get_dcp_local_seq_lens
from vllm.v1.attention.ops.pcp import PCPTokenMapping
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import (
    InputBatch,
    InputBuffers,
)
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.utils import AttentionGroup, uses_global_pcp_batch

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

logger = init_logger(__name__)


@dataclass
class PCPMambaContext:
    mamba_batch: InputBatch
    block_tables: tuple[torch.Tensor, ...]
    slot_mappings: torch.Tensor
    token_mapping: PCPTokenMapping


@dataclass(frozen=True, slots=True)
class PCPBatchMetadata:
    """Per-step metadata of a PCP rank-local batch."""

    # Unpadded token count before PCP partitioning. Under adaptive verification,
    # this can be smaller than the sum of global_query_lens_np.
    global_num_tokens: int
    # [num_reqs], aligned with local request segments; requests may repeat.
    global_query_lens_np: np.ndarray
    global_seq_lens_cpu_upper_bound_np: np.ndarray
    # [num_reqs_after_padding], set only under PCP+DCP.
    dcp_local_seq_lens_cpu_upper_bound: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class RankSegment:
    global_batch_req_idx: int
    global_batch_slice: slice
    rank_local_batch_slice: slice

    @property
    def num_tokens(self) -> int:
        return self.global_batch_slice.stop - self.global_batch_slice.start


class PCPManager:
    """MRV2 PC batch manager.

    The model runner keeps the global scheduled batch. This manager rewrites only
    the per-step InputBatch into rank-local DualChunkSwap rows and keeps the
    global-batch view private to restore to the global batch shape before
    sampling/postprocess.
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
        has_mamba: bool = False,
    ) -> None:
        self.pcp_world_size = pcp_world_size
        self.pcp_rank = pcp_rank
        self.device = device
        self.dcp_world_size = dcp_world_size
        self.dcp_rank = dcp_rank
        self.cp_interleave = cp_interleave
        self.shard_decode_requests = shard_decode_requests
        self.has_mamba = has_mamba
        self.mamba_context: PCPMambaContext | None = None
        self._mamba_buffers = (
            InputBuffers(max_num_reqs, max_num_tokens, device)
            if has_mamba and max_num_reqs is not None and max_num_tokens is not None
            else None
        )
        self._mamba_mapping = (
            PCPTokenMapping(
                restore_indices=torch.zeros(
                    max_num_tokens * pcp_world_size, dtype=torch.long, device=device
                ),
                restore_mask=torch.zeros(
                    max_num_tokens * pcp_world_size, dtype=torch.bool, device=device
                ),
                local_indices=torch.zeros(
                    max_num_tokens, dtype=torch.long, device=device
                ),
                local_mask=torch.zeros(max_num_tokens, dtype=torch.bool, device=device),
            )
            if has_mamba and max_num_tokens is not None
            else None
        )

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
        self.set_block_tables(block_tables)

    def set_block_tables(self, block_tables: BlockTables | None) -> None:
        """Attach the KV block tables, which only exist after KV cache init."""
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
                max_num_tokens * (pcp_world_size if self.has_mamba else 1),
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

        if getattr(model_config, "is_hybrid", False) or getattr(
            model_config, "has_mamba_state", False
        ):
            if (
                getattr(model_config.hf_text_config, "model_type", None)
                != "glm5_next_text"
            ):
                raise NotImplementedError(
                    "Head-sharded Mamba PCP currently supports GLM-5.3-Flash."
                )
            if not current_platform.is_cuda():
                raise NotImplementedError("Head-sharded GLM Kpool PCP requires CUDA.")
            if hasattr(parallel_config, "for_group"):
                mamba_config = parallel_config.for_group(ParallelGroup.MAMBA)
                expected_mamba_tp = parallel_config.tensor_parallel_size * pcp_size
                if (
                    mamba_config.tensor_parallel_size != expected_mamba_tp
                    or mamba_config.prefill_context_parallel_size != 1
                ):
                    raise ValueError(
                        f"Mamba parallelism group requires "
                        f"tp.mamba={expected_mamba_tp} and pcp.mamba=1, got "
                        f"tp.mamba={mamba_config.tensor_parallel_size}, "
                        f"pcp.mamba={mamba_config.prefill_context_parallel_size}."
                    )
            if parallel_config.decode_context_parallel_size > 1:
                raise NotImplementedError("GLM Kpool does not support PCP+DCP.")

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
                "KimiVLForConditionalGeneration",
                "KimiK25ForConditionalGeneration",
            )
        ):
            raise NotImplementedError(
                "MRV2 PCP supports MM inputs on CUDA for DeepSeek-V4.1, "
                "Kimi-VL, and Kimi-K2.5/K2.6."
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
        if parallel_config.decode_context_parallel_size > 1 and not is_sparse_mla:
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
            parallel_config.decode_context_parallel_size > 1
            and parallel_config.dcp_comm_backend != "ag_rs"
        ):
            raise NotImplementedError(
                "MRV2 PCP + DCP requires dcp_comm_backend='ag_rs'; got "
                f"'{parallel_config.dcp_comm_backend}'."
            )

    @staticmethod
    def _reorder_segments(
        segments: list[RankSegment], is_prefilling: np.ndarray
    ) -> list[RankSegment]:
        """Order this rank's rows decodes-first, then prefills, canonically."""

        def sort_key(segment: RankSegment) -> tuple[bool, int, int]:
            req_idx = segment.global_batch_req_idx
            return (
                bool(is_prefilling[req_idx]),
                req_idx,
                segment.global_batch_slice.start,
            )

        segments.sort(key=sort_key)
        rank_offset = 0
        for index, segment in enumerate(segments):
            segments[index] = replace(
                segment,
                rank_local_batch_slice=slice(
                    rank_offset, rank_offset + segment.num_tokens
                ),
            )
            rank_offset += segment.num_tokens
        return segments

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

    def _iter_rank_chunks(
        self,
        rank: int,
        num_scheduled_tokens: np.ndarray,
        is_prefilling: np.ndarray,
    ) -> Iterator[tuple[int, int, int]]:
        """Yield `(request index, query offset, length)` for one PCP rank.

        PCP=4 partitions each prefill into eight chunks:

            full:  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
            rank 0:  0                           7
            rank 1:      1                   6
            rank 2:          2           5
            rank 3:              3   4

        Decodes, and prefills too short to fill all eight, are replicated instead.
        """
        decode_ordinal = 0
        num_chunks = 2 * self.pcp_world_size
        replicated = self.replicated_requests(num_scheduled_tokens, is_prefilling)
        for global_batch_req_idx, num_tokens in enumerate(num_scheduled_tokens):
            query_len = int(num_tokens)
            if query_len == 0:
                continue
            chunk_indices: tuple[int, ...]
            if not replicated[global_batch_req_idx]:
                chunk_size = (query_len + num_chunks - 1) // num_chunks
                chunk_indices = (rank, num_chunks - 1 - rank)
            elif self.shard_decode_requests:
                chunk_size = query_len
                # KV and hidden states are gathered back to every PCP rank, so
                # decode ownership does not need to persist across steps. Use a
                # compact decode-only ordinal to keep each step exactly
                # balanced even when prefills and zero-token rows are present.
                owner_rank = decode_ordinal % self.pcp_world_size
                decode_ordinal += 1
                chunk_indices = (0,) if rank == owner_rank else ()
            else:  # DCP requires decode queries on every participating rank.
                chunk_size = query_len
                chunk_indices = (0,)

            for chunk_idx in chunk_indices:
                chunk_offset = chunk_idx * chunk_size
                chunk_len = min(chunk_size, query_len - chunk_offset)
                if chunk_len <= 0:
                    continue
                yield global_batch_req_idx, chunk_offset, chunk_len

    def _get_rank_segments(
        self,
        rank: int,
        num_scheduled_tokens: np.ndarray,
        is_prefilling: np.ndarray,
        query_start_loc_np: np.ndarray,
    ) -> list[RankSegment]:
        rank_segments = []
        rank_offset = 0
        for global_batch_req_idx, chunk_offset, chunk_len in self._iter_rank_chunks(
            rank, num_scheduled_tokens, is_prefilling
        ):
            global_batch_start = int(query_start_loc_np[global_batch_req_idx])
            chunk_start = global_batch_start + chunk_offset
            rank_segments.append(
                RankSegment(
                    global_batch_req_idx=global_batch_req_idx,
                    global_batch_slice=slice(chunk_start, chunk_start + chunk_len),
                    rank_local_batch_slice=slice(rank_offset, rank_offset + chunk_len),
                )
            )
            rank_offset += chunk_len
        return self._reorder_segments(rank_segments, is_prefilling)

    def _build_batch_layout(
        self,
        num_scheduled_tokens: np.ndarray,
        num_computed_tokens: np.ndarray,
        is_prefilling: np.ndarray,
        query_start_loc_np: np.ndarray,
        padded_num_tokens: int | None = None,
    ) -> tuple[list[list[RankSegment]], list[int]]:
        replicated = self.replicated_requests(num_scheduled_tokens, is_prefilling)
        segments_by_rank = []
        per_rank_num_tokens = []
        for rank in range(self.pcp_world_size):
            segments = self._get_rank_segments(
                rank,
                num_scheduled_tokens,
                is_prefilling,
                query_start_loc_np,
            )
            num_rank_tokens = sum(segment.num_tokens for segment in segments)
            segments_by_rank.append(segments)
            per_rank_num_tokens.append(num_rank_tokens)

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
            expanded_rank_offset = rank * padded_num_tokens
            for segment in segments:
                padded_gathered_slice = slice(
                    expanded_rank_offset + segment.rank_local_batch_slice.start,
                    expanded_rank_offset + segment.rank_local_batch_slice.stop,
                )
                padded_gather_idx[padded_gathered_slice] = np.arange(
                    segment.global_batch_slice.start,
                    segment.global_batch_slice.stop,
                    dtype=np.int64,
                )
                # Replicated rows contain identical KV, so rank 0 is the
                # canonical writer. A sharded decode has exactly one owner and
                # therefore needs no de-duplication here.
                is_sharded_decode = (
                    not bool(is_prefilling[segment.global_batch_req_idx])
                    and self.shard_decode_requests
                )
                if (
                    replicated[segment.global_batch_req_idx]
                    and not is_sharded_decode
                    and rank != 0
                ):
                    continue
                gathered_kv_write_mask[padded_gathered_slice] = True
                hidden_restore_idx[segment.global_batch_slice] = np.arange(
                    padded_gathered_slice.start,
                    padded_gathered_slice.stop,
                    dtype=np.int64,
                )

        self._hidden_restore_idx = async_tensor_h2d(
            hidden_restore_idx, device=self.device
        )
        self._padded_gather_idx = async_tensor_h2d(
            padded_gather_idx, device=self.device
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
        return max(
            sum(
                chunk_len
                for _, _, chunk_len in self._iter_rank_chunks(
                    rank, num_scheduled_tokens, is_prefilling
                )
            )
            for rank in range(self.pcp_world_size)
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

        local_segments = segments_by_rank[self.pcp_rank]
        if not local_segments:
            local_segments = [
                RankSegment(
                    global_batch_req_idx=0,
                    global_batch_slice=slice(0, 0),
                    rank_local_batch_slice=slice(0, 0),
                )
            ]

        num_local_reqs = len(local_segments)
        num_reqs_after_padding = self._resolve_num_reqs_after_padding(
            global_batch, padded_num_reqs, num_local_reqs
        )
        if num_reqs_after_padding > input_buffers.max_num_reqs:
            raise RuntimeError(
                "PCP padded local request count exceeds the MRV2 input buffer size: "
                f"{num_reqs_after_padding} > {input_buffers.max_num_reqs}."
            )

        local_to_global_batch_req_idx_np = np.fromiter(
            (segment.global_batch_req_idx for segment in local_segments),
            dtype=np.intp,
            count=num_local_reqs,
        )
        local_start_pos_np = np.fromiter(
            (
                num_computed_tokens[segment.global_batch_req_idx]
                + segment.global_batch_slice.start
                - global_batch.query_start_loc_np[segment.global_batch_req_idx]
                for segment in local_segments
            ),
            dtype=np.int32,
            count=num_local_reqs,
        )
        local_num_scheduled_tokens = np.fromiter(
            (segment.num_tokens for segment in local_segments),
            dtype=np.int32,
            count=num_local_reqs,
        )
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
        rank_token_start = self.pcp_rank * num_local_tokens_padded
        assert self._padded_gather_idx is not None
        local_gather_idx = self._padded_gather_idx[
            rank_token_start : rank_token_start + num_local_tokens_padded
        ]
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

        total_num_logits = num_local_reqs if num_local_tokens > 0 else 0
        if total_num_logits > 0:
            cu_num_logits_np = np.arange(num_local_reqs + 1, dtype=np.int32)
            cu_num_logits = torch.arange(
                num_local_reqs + 1, device=self.device, dtype=torch.int32
            )
        else:
            cu_num_logits_np = np.zeros(num_local_reqs + 1, dtype=np.int32)
            cu_num_logits = torch.zeros(
                num_local_reqs + 1, device=self.device, dtype=torch.int32
            )
        # Local logits are never sampled. The complete hidden-state tensor is
        # restored first and sampled with the untouched global InputBatch.
        logits_indices = local_query_start_loc[1:] - 1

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

        self.mamba_context = None
        self._local_batch = replace(
            input_batch,
            req_ids=local_req_ids,
            num_reqs=num_local_reqs,
            num_reqs_after_padding=num_reqs_after_padding,
            idx_mapping=local_to_global_req_idx,
            idx_mapping_np=local_to_global_req_idx_np,
            expanded_idx_mapping=local_to_global_req_idx,
            expanded_local_pos=input_batch.expanded_local_pos.new_zeros(num_local_reqs),
            num_scheduled_tokens=local_num_scheduled_tokens,
            num_tokens=num_local_tokens,
            num_tokens_after_padding=num_local_tokens_padded,
            num_draft_tokens=0,
            num_draft_tokens_per_req=None,
            query_start_loc=local_query_start_loc,
            query_start_loc_np=local_query_start_loc_np[: num_reqs_after_padding + 1],
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=torch.from_numpy(seq_lens_cpu_upper_bound_np),
            dcp_local_seq_lens=None,
            pcp=PCPBatchMetadata(
                global_num_tokens=global_batch.num_tokens,
                global_query_lens_np=num_scheduled_tokens[
                    local_to_global_batch_req_idx_np
                ],
                global_seq_lens_cpu_upper_bound_np=global_batch.seq_lens_cpu_upper_bound.numpy()[
                    local_to_global_batch_req_idx_np
                ],
                dcp_local_seq_lens_cpu_upper_bound=dcp_local_seq_lens_cpu_upper_bound,
            ),
            num_computed_tokens_np=local_start_pos_np,
            prefill_len_np=local_prefill_len_np,
            num_computed_prefill_tokens_np=local_num_computed_prefill_tokens_np,
            is_prefilling_np=local_is_prefilling_np,
            max_seq_len_np=None,
            has_prefill=local_has_prefill,
            decode_graph_eligible=not local_has_prefill,
            max_query_len=(
                batch_desc.max_query_len or batch_desc.uniform_token_count
                if batch_desc.cg_mode == CUDAGraphMode.FULL
                else input_batch.max_query_len
            ),
            prefill_runs_as_decode_np=None,
            input_ids=input_buffers.input_ids[:num_local_tokens_padded],
            positions=input_buffers.positions[:num_local_tokens_padded],
            is_padding=is_padding,
            logits_indices=logits_indices,
            cu_num_logits=cu_num_logits,
            cu_num_logits_np=cu_num_logits_np,
            prompt_lens=None,
        )
        if self.has_mamba:
            self._prepare_mamba_context(self._local_batch, global_batch)
        return self._local_batch

    def _mamba_padded_shape(
        self,
        local_reqs: int,
        local_tokens: int,
        max_query_len: int | None,
    ) -> tuple[int, int]:
        assert self._mamba_buffers is not None
        factor = self.pcp_world_size if self.shard_decode_requests else 1
        max_tokens = local_tokens * factor
        if self._max_num_tokens is not None:
            max_tokens = min(max_tokens, self._max_num_tokens)
        if max_query_len is not None:
            reqs = min(
                self._mamba_buffers.max_num_reqs,
                local_reqs * factor,
                max(1, max_tokens // max_query_len),
            )
            return reqs, min(max_tokens, reqs * max_query_len)
        reqs = min(
            self._mamba_buffers.max_num_reqs,
            local_reqs * factor,
            max_tokens,
        )
        return reqs, max_tokens

    def _prepare_mamba_context(
        self, local_batch: InputBatch, global_batch: InputBatch, *, dummy: bool = False
    ) -> None:
        buffers = self._mamba_buffers
        mapping = self._mamba_mapping
        assert buffers is not None and mapping is not None
        assert self._block_tables is not None
        assert self._global_batch_slot_mappings is not None
        local_tokens = local_batch.num_tokens_after_padding
        gathered_tokens = local_tokens * self.pcp_world_size
        bucket_reqs, bucket_tokens = self._mamba_padded_shape(
            local_batch.num_reqs_after_padding,
            local_tokens,
            local_batch.max_query_len,
        )
        num_reqs = global_batch.num_reqs
        padded_reqs = max(num_reqs, bucket_reqs)
        padded_tokens = max(global_batch.num_tokens, bucket_tokens)
        query_start_loc = buffers.query_start_loc[: padded_reqs + 1]
        query_start_loc[: num_reqs + 1].copy_(
            global_batch.query_start_loc[: num_reqs + 1]
        )
        query_start_loc[num_reqs + 1 :].copy_(global_batch.query_start_loc[num_reqs])
        query_start_loc_np = np.full(padded_reqs + 1, global_batch.num_tokens, np.int32)
        query_start_loc_np[: num_reqs + 1] = global_batch.query_start_loc_np[
            : num_reqs + 1
        ]
        seq_lens = buffers.seq_lens[:padded_reqs]
        seq_lens[:num_reqs].copy_(global_batch.seq_lens[:num_reqs])
        seq_lens[num_reqs:].zero_()
        seq_lens_cpu = torch.zeros(padded_reqs, dtype=torch.int32)
        seq_lens_cpu[:num_reqs].copy_(global_batch.seq_lens_cpu_upper_bound[:num_reqs])
        positions = buffers.positions[:padded_tokens]
        positions[: global_batch.num_tokens].copy_(
            global_batch.positions[: global_batch.num_tokens]
        )
        positions[global_batch.num_tokens :].zero_()

        restore_indices = mapping.restore_indices[:gathered_tokens]
        restore_mask = mapping.restore_mask[:gathered_tokens]
        local_indices = mapping.local_indices[:local_tokens]
        local_mask = mapping.local_mask[:local_tokens]
        restore_indices.zero_()
        restore_mask.zero_()
        local_indices.zero_()
        local_mask.zero_()
        if dummy:
            restore_indices[: global_batch.num_tokens].copy_(
                torch.arange(global_batch.num_tokens, device=self.device)
            )
            start = self.pcp_rank * local_tokens if self.shard_decode_requests else 0
            local_indices.copy_(
                torch.arange(start, start + local_tokens, device=self.device)
            )
        else:
            assert self._hidden_restore_idx is not None
            assert self._local_gather_idx is not None
            restore_indices[: self._hidden_restore_idx.numel()].copy_(
                self._hidden_restore_idx
            )
            local_indices.copy_(self._local_gather_idx)
        restore_mask[: global_batch.num_tokens].fill_(True)
        local_mask[: local_batch.num_tokens].fill_(True)
        if dummy:
            # A capture bucket can exceed the global request capacity. Such
            # local rows have no recurrent output after the global batch is
            # capped; do not expose their uninitialized padding to the model.
            local_mask.logical_and_(local_indices < global_batch.num_tokens)
        mamba_batch = replace(
            global_batch,
            num_reqs_after_padding=padded_reqs,
            num_tokens_after_padding=padded_tokens,
            query_start_loc=query_start_loc,
            query_start_loc_np=query_start_loc_np,
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=seq_lens_cpu,
            positions=positions,
        )
        self.mamba_context = PCPMambaContext(
            mamba_batch=mamba_batch,
            block_tables=tuple(self._block_tables.input_block_tables),
            slot_mappings=self._global_batch_slot_mappings[:, :padded_tokens],
            token_mapping=PCPTokenMapping(
                restore_indices, restore_mask, local_indices, local_mask
            ),
        )

    def prepare_inputs_for_capture_or_profile(
        self,
        input_batch: InputBatch,
        batch_desc: "BatchExecutionDescriptor | None" = None,
    ) -> InputBatch:
        """Stage a capture or dummy batch in persistent PCP input buffers."""
        self.mamba_context = None
        input_buffers = self.input_buffers
        num_reqs = input_batch.num_reqs_after_padding
        num_tokens = input_batch.num_tokens_after_padding
        max_query_len = input_batch.max_query_len
        if (
            max_query_len is None
            and batch_desc is not None
            and batch_desc.cg_mode == CUDAGraphMode.FULL
        ):
            max_query_len = batch_desc.max_query_len or batch_desc.uniform_token_count
        input_batch = replace(
            input_batch,
            max_query_len=max_query_len,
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
        if self.has_mamba and self._block_tables is not None:
            assert self._mamba_buffers is not None
            global_reqs, global_tokens = self._mamba_padded_shape(
                num_reqs, num_tokens, max_query_len
            )
            dummy_global_batch = InputBatch.make_dummy(
                global_reqs,
                global_tokens,
                self._mamba_buffers,
                max_query_len=max_query_len,
            )
            self._prepare_mamba_context(input_batch, dummy_global_batch, dummy=True)
        return input_batch

    def moe_is_padding(self, is_padding: torch.Tensor) -> torch.Tensor:
        """Expand a capture/dummy padding mask, identical on every PCP rank, to
        the rows the MoE routes."""
        if self._moe_is_padding is None:
            return is_padding
        out = self._moe_is_padding[: self.pcp_world_size * is_padding.shape[0]]
        out.view(self.pcp_world_size, -1).copy_(is_padding)
        return out

    def get_dummy_block_tables(
        self, num_reqs: int, num_valid_state_slots: int = 0
    ) -> tuple[torch.Tensor, ...]:
        assert self._local_block_tables is not None
        if self.has_mamba:
            assert self._block_tables is not None
            mamba_batch = (
                self.mamba_context.mamba_batch
                if self.mamba_context is not None
                else None
            )
            num_mamba_reqs = (
                mamba_batch.num_reqs_after_padding
                if mamba_batch is not None
                else num_reqs
            )
            mamba_tables = self._block_tables.get_dummy_block_tables(num_mamba_reqs)
            if num_valid_state_slots > 0 and mamba_tables:
                num_mamba_valid = (
                    mamba_batch.num_reqs
                    if mamba_batch is not None
                    else num_valid_state_slots
                )
                mamba_slots = torch.arange(
                    1, num_mamba_valid + 1, dtype=torch.int32, device=self.device
                )
                for block_table in mamba_tables:
                    block_table[:num_mamba_valid, 0].copy_(mamba_slots)
            assert self._global_batch_slot_mappings is not None
            self._global_batch_slot_mappings.fill_(PAD_SLOT_ID)
        block_tables = tuple(
            block_table[:num_reqs].zero_() for block_table in self._local_block_tables
        )
        if num_valid_state_slots > 0 and block_tables:
            state_slots = torch.arange(
                1, num_valid_state_slots + 1, dtype=torch.int32, device=self.device
            )
            for block_table in block_tables:
                block_table[:num_valid_state_slots, 0].copy_(state_slots)
        return block_tables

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
        if self.mamba_context is not None:
            mamba_batch = self.mamba_context.mamba_batch
            self._block_tables.gather_block_tables(
                mamba_batch.idx_mapping,
                mamba_batch.num_reqs_after_padding,
            )
        slot_mappings = self.prepare_slot_mappings()
        return block_tables, slot_mappings

    def preprocess_state(
        self,
        model_state: ModelState,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        if self.mamba_context is not None:
            input_batch = self.mamba_context.mamba_batch
            block_tables = self.mamba_context.block_tables
        model_state.preprocess_state(
            input_batch,
            block_tables,
            kv_cache_config,
            num_computed_tokens,
        )

    def build_attn_metadata(
        self,
        model_state: ModelState,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
    ) -> dict[str, Any]:
        context = self.mamba_context
        if context is None:
            return model_state.prepare_attn(
                input_batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                for_capture=for_capture,
            )

        recurrent_groups = [
            [g for g in groups if uses_global_pcp_batch(g)] for groups in attn_groups
        ]
        attention_groups = [
            [g for g in groups if not uses_global_pcp_batch(g)]
            for groups in attn_groups
        ]
        for global_groups, local_groups in zip(recurrent_groups, attention_groups):
            for group in local_groups:
                if group.pcp_write_group is not None:
                    global_groups.append(group.pcp_write_group)
        metadata = model_state.prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attention_groups,
            kv_cache_config,
            for_capture=for_capture,
        )
        mamba_batch = context.mamba_batch
        recurrent_metadata = model_state.prepare_attn(
            mamba_batch,
            cudagraph_mode,
            context.block_tables,
            context.slot_mappings[
                :,
                : (
                    mamba_batch.num_tokens_after_padding
                    if cudagraph_mode == CUDAGraphMode.FULL
                    else mamba_batch.num_tokens
                ),
            ],
            recurrent_groups,
            kv_cache_config,
            for_capture=for_capture,
        )
        for name, value in recurrent_metadata.items():
            value.pcp = context.token_mapping
            if name in metadata:
                value.positions = mamba_batch.positions
                metadata[name].write_metadata = value
                metadata[name].pcp = context.token_mapping
            else:
                metadata[name] = value
        return metadata

    def prepare_slot_mappings(self) -> torch.Tensor:
        assert self._block_tables is not None
        assert self._global_batch_slot_mappings is not None
        assert self._global_batch is not None
        assert self._padded_gather_idx is not None
        global_batch = self._global_batch
        global_batch_slot_mappings = self._block_tables.compute_slot_mappings(
            global_batch.idx_mapping,
            global_batch.query_start_loc,
            global_batch.positions,
            self._padded_gather_idx.numel()
            if self.has_mamba
            else global_batch.num_tokens,
            out=self._global_batch_slot_mappings,
        )
        return self._convert_to_gathered_slot_mappings(global_batch_slot_mappings)

    def get_dummy_slot_mappings(self, num_tokens: int) -> torch.Tensor:
        assert self._gathered_kv_slot_mappings is not None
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
    dcp_size = parallel_config.decode_context_parallel_size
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
        has_mamba=vllm_config.model_config.is_hybrid,
    )
