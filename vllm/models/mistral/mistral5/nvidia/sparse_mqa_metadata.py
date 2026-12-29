# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention metadata of the sparse MQA backend (see `sparse_mqa`)."""

from dataclasses import dataclass, field, replace
from typing import ClassVar

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.platforms import current_platform
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    AttentionMetadata,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.utils import (
    split_decodes_and_prefills,
    split_prefill_chunks,
)
from vllm.v1.kv_cache_interface import AttentionSpec

# Prefill crossover threshold (context rows per query) above which running the
# FP8 sparse MQA kernel directly beats dequantizing the selected context into
# the BF16 workspace first.
_ROWS_PER_PREFILL_QUERY = 256
# On Hopper (SM90) the FP8-vs-BF16 Triton prefill delta follows the head-tile
# schedule: ~160 rows/query for <=32 heads (1 tile, 4 warps) and ~560
# rows/query per 64-head tile (8 warps: ~560 for 33..64 heads, ~1120 for
# 65..128 heads).
_HOPPER_SMALL_HEAD_ROWS_PER_QUERY = 160
_HOPPER_ROWS_PER_64HEAD_TILE = 560


def _rows_per_prefill_query(num_heads: int) -> int:
    if current_platform.is_cuda() and current_platform.is_device_capability_family(100):
        return _ROWS_PER_PREFILL_QUERY
    if num_heads <= 32:
        return _HOPPER_SMALL_HEAD_ROWS_PER_QUERY
    return _HOPPER_ROWS_PER_64HEAD_TILE * ((num_heads + 63) // 64)


def num_fp8_prefills(
    query_lens: np.ndarray,
    seq_lens: np.ndarray,
    rows_per_prefill_query: int = _ROWS_PER_PREFILL_QUERY,
) -> int:
    """How many of the prefill requests, sorted by query length as vLLM orders
    the batch, should run on the FP8 kernel rather than on the workspace: the
    split that saves the most estimated time, as the two routes must cover
    contiguous tokens."""
    saved = query_lens.astype(np.int64) * rows_per_prefill_query - seq_lens
    # Time saved by putting requests i and later on the workspace.
    suffix = np.concatenate((np.cumsum(saved[::-1])[::-1], [0]))
    return int(np.argmax(suffix))


def _prefill_workspace_rows(vllm_config: VllmConfig) -> int:
    """Rows of the bf16 prefill workspace, sized as sparse MLA's."""
    factor = vllm_config.attention_config.sparse_mla_prefill_workspace_factor
    assert factor is not None
    return vllm_config.model_config.max_model_len * factor


@dataclass
class SparseMQAPrefillChunk:
    """Prefill requests whose contexts fit the bf16 workspace together."""

    tokens: slice
    requests: slice  # of the batch's requests
    block_table: torch.Tensor  # [requests, max blocks]
    seq_lens: torch.Tensor  # [requests]
    workspace_starts: torch.Tensor  # [requests], from 0 in each chunk
    num_rows: int  # context rows of all its requests
    # Cache row of each workspace row, set by the group's first layer.
    rows: torch.Tensor | None = field(default=None, compare=False)


@dataclass
class SparseMQAPrefill:
    request_ids: torch.Tensor  # [tokens] int32: prefill request, -1 for decodes
    workspace_starts: torch.Tensor  # [prefill requests], from 0 in each chunk
    chunks: list[SparseMQAPrefillChunk]

    def rebase(
        self, block_table: torch.Tensor, first_request: int = 0, first_token: int = 0
    ) -> "SparseMQAPrefill":
        """Read the contexts through `block_table`, whose first row is the
        batch's request `first_request`, for the tokens from `first_token` on."""
        chunks = []
        for chunk in self.chunks:
            requests = slice(
                chunk.requests.start - first_request,
                chunk.requests.stop - first_request,
            )
            tokens = slice(
                chunk.tokens.start - first_token, chunk.tokens.stop - first_token
            )
            chunks.append(
                replace(
                    chunk,
                    tokens=tokens,
                    requests=requests,
                    block_table=block_table[requests],
                    rows=None,
                )
            )
        return replace(self, request_ids=self.request_ids[first_token:], chunks=chunks)


@dataclass
class SparseMQAMetadata(AttentionMetadata):
    num_actual_tokens: int
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    token_to_req: torch.Tensor
    # FP8 cache only: tokens on the FP8 kernel come first (decodes and short
    # prefills of long contexts), then those on the workspace.
    num_fp8_tokens: int = 0
    prefill: SparseMQAPrefill | None = None


class SparseMQAMetadataBuilder(AttentionMetadataBuilder[SparseMQAMetadata]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    supports_update_block_table = True

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        self.token_to_req_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            dtype=torch.int32,
            device=device,
        )
        self.is_fp8 = kv_cache_spec.dtype == torch.uint8
        if self.is_fp8:
            self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
            self.workspace_rows = _prefill_workspace_rows(vllm_config)
            local_heads = vllm_config.model_config.get_num_attention_heads(
                vllm_config.parallel_config
            )
            self.rows_per_prefill_query = _rows_per_prefill_query(local_heads)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> SparseMQAMetadata:
        # Under DCP the attention is only exact if the indexer merged its
        # per-rank top-k into a global one, which it does when decode rows carry
        # DCP-local seq lens (indexer builder: global_seq_lens = seq_lens).
        # Without them each rank would attend its own local top-k.
        assert (
            self.dcp_size == 1 or common_attn_metadata.dcp_local_seq_lens is not None
        ), f"DCP={self.dcp_size} requires dcp_local_seq_lens"
        metadata = SparseMQAMetadata(
            num_actual_tokens=common_attn_metadata.num_actual_tokens,
            block_table=common_attn_metadata.block_table_tensor,
            slot_mapping=common_attn_metadata.slot_mapping,
            token_to_req=common_attn_metadata.token_to_req_indices(
                self.token_to_req_buffer
            ),
        )
        # The workspace route reads whole contexts, which DCP shards.
        if not self.is_fp8 or self.dcp_size > 1:
            return metadata
        assert self.reorder_batch_threshold is not None
        # Decodes always take the FP8 kernel, so CUDA graphs of uniform decode
        # batches never capture the workspace route.
        num_decodes, num_prefills, _, _ = split_decodes_and_prefills(
            common_attn_metadata, decode_threshold=self.reorder_batch_threshold
        )
        query_start_loc = common_attn_metadata.query_start_loc_cpu.numpy()
        if num_prefills:
            # Precise for prefill requests, without a device sync.
            seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
            assert seq_lens_cpu is not None
            prefills = slice(num_decodes, num_decodes + num_prefills)
            num_short = num_fp8_prefills(
                np.diff(query_start_loc[num_decodes : prefills.stop + 1]),
                seq_lens_cpu[prefills].numpy(),
                self.rows_per_prefill_query,
            )
            num_decodes += num_short
            num_prefills -= num_short
        # Requests [0, num_decodes) now run on the FP8 kernel.
        num_fp8_tokens = int(query_start_loc[num_decodes])
        return replace(
            metadata,
            num_fp8_tokens=num_fp8_tokens,
            prefill=self._build_prefill(
                common_attn_metadata, num_decodes, num_prefills, num_fp8_tokens
            )
            if num_prefills
            else None,
        )

    def _build_prefill(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        first_prefill: int,
        num_prefills: int,
        num_fp8_tokens: int,
    ) -> SparseMQAPrefill:
        """Group the prefill requests into chunks whose contexts fit the
        workspace, each request's context at its offset in its chunk."""
        query_start_loc = common_attn_metadata.query_start_loc_cpu.numpy()
        # Precise for prefill requests, without a device sync.
        seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
        assert seq_lens_cpu is not None
        requests = slice(first_prefill, first_prefill + num_prefills)
        prefill_seq_lens = seq_lens_cpu[requests]
        query_lens = np.diff(query_start_loc[first_prefill : requests.stop + 1])

        num_tokens = common_attn_metadata.num_actual_tokens
        request_ids_cpu = torch.full((num_tokens,), -1, dtype=torch.int32)
        request_ids_cpu[num_fp8_tokens : num_fp8_tokens + query_lens.sum()] = (
            torch.from_numpy(
                np.repeat(np.arange(num_prefills, dtype=np.int32), query_lens)
            )
        )
        starts_cpu = torch.zeros(num_prefills, dtype=torch.int32)
        starts_cpu[1:] = torch.cumsum(prefill_seq_lens[:-1], dim=0)
        workspace_starts = torch.empty(
            num_prefills, dtype=torch.int32, device=self.device
        )
        chunks = []
        for start, end in split_prefill_chunks(prefill_seq_lens, self.workspace_rows):
            starts_cpu[start:end] -= starts_cpu[start].item()
            chunk_requests = slice(first_prefill + start, first_prefill + end)
            chunks.append(
                SparseMQAPrefillChunk(
                    tokens=slice(
                        int(query_start_loc[chunk_requests.start]),
                        int(query_start_loc[chunk_requests.stop]),
                    ),
                    requests=chunk_requests,
                    block_table=common_attn_metadata.block_table_tensor[chunk_requests],
                    seq_lens=common_attn_metadata.seq_lens[chunk_requests],
                    workspace_starts=workspace_starts[start:end],
                    num_rows=int(prefill_seq_lens[start:end].sum()),
                )
            )
        workspace_starts.copy_(starts_cpu.pin_memory(), non_blocking=True)
        return SparseMQAPrefill(
            request_ids=request_ids_cpu.pin_memory().to(self.device, non_blocking=True),
            workspace_starts=workspace_starts,
            chunks=chunks,
        )

    def update_block_table(
        self,
        metadata: SparseMQAMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> SparseMQAMetadata:
        prefill = metadata.prefill
        if prefill is not None:
            prefill = prefill.rebase(blk_table)
        return replace(
            metadata, block_table=blk_table, slot_mapping=slot_mapping, prefill=prefill
        )
