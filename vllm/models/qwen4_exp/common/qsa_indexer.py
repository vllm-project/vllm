# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paged indexer cache ownership and metadata for Qwen4Exp QSA.

Each QSA layer keeps a fixed circular buffer of raw index keys (the
compressor state) and one compressed key. MRoPE models pack exact three-axis
positions beside the raw keys; text models derive group positions from
logical positions. The compressor state uses one block per request, or one
positional state of all layers in a Mamba state group (`QSARawKeyRings`), while
    the compressed owner uses `MLAAttentionSpec.tokens_per_state` so its block
table follows the main KV-cache lifecycle. Their physical tensor storage is
shared by the generic cache-layout planner.
"""

import math
from dataclasses import dataclass, field, replace
from functools import cache
from typing import ClassVar

import torch
from torch import nn

from vllm.config import (
    CacheConfig,
    VllmConfig,
    get_current_vllm_config_or_none,
    get_layers_from_vllm_config,
)
from vllm.config.cache import CacheDType
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.math_utils import cdiv, next_power_of_2, round_up
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadata,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.utils import (
    PAD_SLOT_ID,
    split_decodes_and_prefills,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    ComponentSpec,
    KVCacheLayerConfig,
    KVCacheLayout,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    MultiComponentSpec,
    SparseCacheRole,
)


def canonical_qsa_rope_positions(positions: torch.Tensor) -> torch.Tensor:
    """Return exact per-token positions as `[tokens, 1, 3]` int64 rows."""
    if positions.ndim == 1:
        positions = positions.unsqueeze(0).expand(3, -1)
    elif positions.ndim != 2 or positions.shape[0] not in (1, 3):
        raise ValueError("QSA RoPE positions must be [tokens] or [1|3, tokens]")
    if positions.shape[0] == 1:
        positions = positions.expand(3, -1)
    return positions.transpose(0, 1).unsqueeze(1).to(torch.int64)


def _logical_positions(
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    token_to_req: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    if num_tokens == 0:
        return seq_lens.new_empty((0,), dtype=torch.int64)
    arange = torch.arange(num_tokens, device=query_start_loc.device)
    requests = token_to_req[:num_tokens].long()
    query_lens = torch.diff(query_start_loc)
    within_query = arange - query_start_loc.index_select(0, requests)
    return (
        seq_lens.index_select(0, requests).long()
        - query_lens.index_select(0, requests).long()
        + within_query.long()
    )


def _logical_to_physical_qsa_slots(
    block_table: torch.Tensor,
    request_indices: torch.Tensor,
    logical_positions: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    if block_size <= 0:
        raise ValueError("QSA cache block size must be positive")
    if block_table.ndim != 2:
        raise ValueError("QSA block table must be two-dimensional")
    if request_indices.shape != logical_positions.shape:
        request_indices = torch.broadcast_to(request_indices, logical_positions.shape)

    requests = request_indices.to(device=block_table.device, dtype=torch.long)
    positions = logical_positions.to(device=block_table.device, dtype=torch.long)
    valid = (requests >= 0) & (requests < block_table.shape[0]) & (positions >= 0)
    logical_blocks = torch.div(
        positions.clamp_min(0), block_size, rounding_mode="floor"
    )
    valid &= logical_blocks < block_table.shape[1]
    safe_requests = requests.clamp(0, max(block_table.shape[0] - 1, 0))
    safe_blocks = logical_blocks.clamp(0, max(block_table.shape[1] - 1, 0))
    if not all(block_table.shape):
        return torch.full_like(positions, PAD_SLOT_ID)
    physical_blocks = block_table[safe_requests, safe_blocks].long()
    valid &= physical_blocks >= 0
    slots = physical_blocks * block_size + positions.remainder(block_size)
    return torch.where(valid, slots, PAD_SLOT_ID)


def circular_qsa_slot_mapping(
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    compressor_state_size: int,
    query_start_loc: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Map each request to its fixed physical block as a circular token ring."""
    if compressor_state_size <= 0:
        raise ValueError("QSA circular buffer size must be positive")
    if block_table.ndim != 2:
        raise ValueError("QSA block table must be two-dimensional")

    requests = token_to_req.to(device=block_table.device, dtype=torch.long)
    positions = logical_positions.to(device=block_table.device, dtype=torch.long)
    if not all(block_table.shape):
        slots = torch.full_like(positions, PAD_SLOT_ID)
    else:
        valid = (requests >= 0) & (requests < block_table.shape[0]) & (positions >= 0)
        safe_requests = requests.clamp(0, block_table.shape[0] - 1)
        physical_blocks = block_table[safe_requests, 0].long()
        # Dummy and padding requests own no ring and sit on the null block,
        # which must never be written.
        valid &= physical_blocks > 0
        slots = physical_blocks * compressor_state_size + positions.remainder(
            compressor_state_size
        )
        slots = torch.where(valid, slots, PAD_SLOT_ID)

    if query_start_loc is not None:
        if query_start_loc.ndim != 1 or query_start_loc.shape[0] < 2:
            raise ValueError("QSA query starts must contain a terminal offset")
        query_start_loc = query_start_loc.to(block_table.device)
        num_requests = query_start_loc.shape[0] - 1
        safe_requests = requests.clamp(0, num_requests - 1)
        request_ends = query_start_loc.index_select(0, safe_requests + 1)
        rows = torch.arange(slots.numel(), device=slots.device)
        keep = (
            (requests >= 0)
            & (requests < num_requests)
            & (rows + compressor_state_size >= request_ends)
        )
        slots = torch.where(keep, slots, PAD_SLOT_ID)

    slots = slots.to(torch.int64)
    if out is not None:
        out.fill_(PAD_SLOT_ID)
        out[: slots.numel()].copy_(slots)
        return out[: slots.numel()]
    return slots


def compressed_qsa_slot_mapping(
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    storage_block_size: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build boundary-only slots for an `MLAAttentionSpec` QSA cache."""
    if storage_block_size <= 0 or compress_ratio <= 0:
        raise ValueError("QSA block size and compression ratio must be positive")
    compressed_positions = torch.div(
        logical_positions.clamp_min(0), compress_ratio, rounding_mode="floor"
    )
    slots = _logical_to_physical_qsa_slots(
        block_table,
        token_to_req,
        compressed_positions,
        storage_block_size,
    )
    valid = (logical_positions >= 0) & (
        (logical_positions + 1).remainder(compress_ratio) == 0
    )
    slots = torch.where(valid, slots, PAD_SLOT_ID).to(torch.int64)
    if out is not None:
        out.fill_(PAD_SLOT_ID)
        out[: slots.numel()].copy_(slots)
        return out[: slots.numel()]
    return slots


@cache
def _metadata_launch_pdl() -> bool:
    return current_platform.is_arch_support_pdl()


@triton.jit(
    do_not_specialize=[
        "num_reqs",
        "num_tokens",
        "max_num_work",
        "num_search_steps",
        "work_search_steps",
    ]
)
def _build_qsa_metadata_kernel(
    query_start_loc_ptr,
    seq_lens_ptr,
    common_slot_mapping_ptr,
    block_table_ptr,
    token_to_req_ptr,
    logical_positions_ptr,
    visible_blocks_ptr,
    slot_mapping_ptr,
    k_work_metadata_ptr,
    ring_block_table_ptr,
    ring_slot_mapping_ptr,
    block_table_stride_0: tl.constexpr,
    block_table_stride_1: tl.constexpr,
    ring_block_table_stride: tl.constexpr,
    num_reqs,
    num_tokens,
    max_num_work,
    num_search_steps,
    work_search_steps,
    storage_block_size: tl.constexpr,
    compress_ratio: tl.constexpr,
    circular_buffer_size: tl.constexpr,
    ring_size: tl.constexpr,
    num_block_table_columns: tl.constexpr,
    launch_pdl: tl.constexpr,
    TOKEN_BLOCK_SIZE: tl.constexpr,
    REQUEST_SCAN_SIZE: tl.constexpr,
    WORK_BLOCK_SIZE: tl.constexpr,
):
    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    pid = tl.program_id(0)
    # Read the mapped-token count on device so that a replayed CUDA graph sees
    # the padding of the replayed batch, not of the captured one.
    num_mapped_tokens = tl.load(query_start_loc_ptr + num_reqs)
    token_idx = pid * TOKEN_BLOCK_SIZE + tl.arange(0, TOKEN_BLOCK_SIZE)
    store_mask = token_idx < num_tokens
    mapped = token_idx < num_mapped_tokens
    search_token_idx = tl.minimum(token_idx, num_mapped_tokens - 1)
    request_idx = tl.zeros((TOKEN_BLOCK_SIZE,), tl.int32)
    # Find the last query start at or before each token. The dynamic loop avoids
    # compiling a kernel variant for every ceil(log2(num_reqs)).
    for step in tl.range(0, num_search_steps):
        candidate = request_idx + (1 << (num_search_steps - step - 1))
        valid_candidate = candidate < num_reqs
        candidate_start = tl.load(
            query_start_loc_ptr + candidate,
            mask=valid_candidate,
            other=num_mapped_tokens + 1,
        )
        advance = valid_candidate & (candidate_start <= search_token_idx)
        request_idx = tl.where(advance, candidate, request_idx)
    query_start = tl.load(query_start_loc_ptr + request_idx, mask=mapped, other=0)
    query_end = tl.load(query_start_loc_ptr + request_idx + 1, mask=mapped, other=0)
    seq_len = tl.load(seq_lens_ptr + request_idx, mask=mapped, other=0)
    logical_position = seq_len - (query_end - query_start) + token_idx - query_start
    logical_position = tl.where(mapped, logical_position, -1)
    tl.store(
        token_to_req_ptr + token_idx,
        tl.where(mapped, request_idx, 0),
        mask=store_mask,
    )
    tl.store(
        logical_positions_ptr + token_idx,
        logical_position,
        mask=store_mask,
    )
    visible_blocks = tl.maximum(
        0,
        tl.minimum(
            (logical_position + 1) // compress_ratio,
            seq_len // compress_ratio,
        ),
    ).to(tl.int32)
    tl.store(visible_blocks_ptr + token_idx, visible_blocks, mask=store_mask)
    # Dummy and padding tokens store no KV.
    stored = tl.load(common_slot_mapping_ptr + token_idx, mask=mapped, other=-1) >= 0

    # circular_buffer_size is constexpr, so each builder instance compiles out
    # the other QSA cache owner's slot-mapping rule.
    if circular_buffer_size > 0:
        valid = (
            mapped
            & (logical_position >= 0)
            & (token_idx + circular_buffer_size >= query_end)
            & (num_block_table_columns > 0)
        )
        physical_block = tl.load(
            block_table_ptr + request_idx * block_table_stride_0,
            mask=valid,
            other=-1,
        )
        # Dummy and padding requests own no ring and sit on the null block.
        valid &= physical_block > 0
        slot = physical_block * circular_buffer_size + (
            logical_position % circular_buffer_size
        )
    elif compress_ratio != 1:
        compressed_position = tl.maximum(logical_position, 0) // compress_ratio
        logical_block = compressed_position // storage_block_size
        valid = (
            mapped
            & (logical_position >= 0)
            & ((logical_position + 1) % compress_ratio == 0)
            & (logical_block < num_block_table_columns)
        )
        physical_block = tl.load(
            block_table_ptr
            + request_idx * block_table_stride_0
            + logical_block * block_table_stride_1,
            mask=valid,
            other=-1,
        )
        valid &= (physical_block >= 0) & stored
        slot = physical_block * storage_block_size + (
            compressed_position % storage_block_size
        )
    if (circular_buffer_size > 0) or (compress_ratio != 1):
        tl.store(
            slot_mapping_ptr + token_idx,
            tl.where(valid, slot, -1),
            mask=store_mask,
        )
    if ring_block_table_ptr is not None:
        # The raw-key rings ride in each request's running Mamba state block.
        # A dummy batch may name live blocks, so only tokens storing KV write.
        ring_block = tl.load(
            ring_block_table_ptr + request_idx * ring_block_table_stride,
            mask=mapped,
            other=0,
        ).to(tl.int64)
        ring_valid = (
            stored
            & (logical_position >= 0)
            & (token_idx + ring_size >= query_end)
            & (ring_block > 0)
        )
        tl.store(
            ring_slot_mapping_ptr + token_idx,
            tl.where(
                ring_valid, ring_block * ring_size + logical_position % ring_size, -1
            ),
            mask=store_mask,
        )
    work_tile_start = pid * WORK_BLOCK_SIZE
    has_work_tile = work_tile_start < max_num_work
    if k_work_metadata_ptr is not None and has_work_tile:
        # Every work CTA builds the request prefix in registers. Recomputing this
        # small vector lets CTAs write disjoint work tiles without a grid barrier.
        requests = tl.arange(0, REQUEST_SCAN_SIZE)
        valid_request = requests < num_reqs
        request_query_start = tl.load(
            query_start_loc_ptr + requests, mask=valid_request, other=0
        )
        request_query_end = tl.load(
            query_start_loc_ptr + requests + 1, mask=valid_request, other=0
        )
        request_seq_len = tl.load(seq_lens_ptr + requests, mask=valid_request, other=0)
        request_query_len = request_query_end - request_query_start
        chunk_start = request_seq_len - request_query_len
        num_groups = request_seq_len // compress_ratio - chunk_start // compress_ratio
        # Nonempty requests need one item even without a completed compression
        # group because work item zero also commits the current raw-K suffix.
        work_counts = tl.where(request_query_len > 0, tl.maximum(num_groups, 1), 0)
        work_ends = tl.cumsum(tl.where(valid_request, work_counts, 0), axis=0)
        total_work = tl.sum(tl.where(valid_request, work_counts, 0), axis=0)
        work_offsets = tl.arange(0, WORK_BLOCK_SIZE)
        work = work_tile_start + work_offsets
        in_bounds = work < max_num_work
        active = in_bounds & (work < total_work)
        request = tl.zeros((WORK_BLOCK_SIZE,), dtype=tl.int32)
        # Request zero starts at zero for every active work item. Descending
        # steps find the last request starting at or before this item.
        for step_idx in tl.range(0, work_search_steps):
            step = 1 << (work_search_steps - step_idx - 1)
            candidate = request + step
            valid_candidate = candidate < num_reqs
            candidate_start = tl.gather(work_ends, candidate - 1, 0)
            advance = active & valid_candidate & (candidate_start <= work)
            request = tl.where(advance, candidate, request)

        if launch_pdl:
            # Let the dependent grid start launch setup while these CTAs finish
            # stores; its gdc_wait still orders access to the completed metadata.
            tl.extra.cuda.gdc_launch_dependents()

        owner_work_start = tl.gather(work_ends, tl.maximum(request - 1, 0), 0)
        owner_work_start = tl.where(request == 0, 0, owner_work_start)
        work_in_request = work - owner_work_start
        tl.store(
            k_work_metadata_ptr + work * 2,
            tl.where(active, request, -1),
            mask=in_bounds,
        )
        tl.store(
            k_work_metadata_ptr + work * 2 + 1,
            tl.where(active, work_in_request, -1),
            mask=in_bounds,
        )

    else:
        if launch_pdl:
            # A dependent grid launches only after every CTA has signaled.
            tl.extra.cuda.gdc_launch_dependents()


def build_qsa_metadata_triton(
    common_attn_metadata: CommonAttentionMetadata,
    token_to_req_buffer: torch.Tensor,
    logical_positions_buffer: torch.Tensor,
    visible_blocks_buffer: torch.Tensor,
    slot_mapping_buffer: torch.Tensor,
    *,
    storage_block_size: int,
    compress_ratio: int,
    circular_buffer_size: int = 0,
    k_work_metadata_buffer: torch.Tensor | None = None,
    request_capacity: int | None = None,
    ring_block_table: torch.Tensor | None = None,
    ring_slot_mapping: torch.Tensor | None = None,
    ring_size: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build QSA indexer cache and optional pre-indexer work metadata.

    With `ring_block_table` (each request's ring block in column 0), also fill
    `ring_slot_mapping` for rings of `ring_size` rows.
    """
    num_tokens = common_attn_metadata.num_actual_tokens
    token_to_req = token_to_req_buffer[:num_tokens]
    logical_positions = logical_positions_buffer[:num_tokens]
    visible_blocks = visible_blocks_buffer[:num_tokens]
    slot_mapping = slot_mapping_buffer[:num_tokens]
    if num_tokens == 0 and k_work_metadata_buffer is None:
        return token_to_req, logical_positions, visible_blocks, slot_mapping
    _launch_qsa_metadata_kernel(
        common_attn_metadata.query_start_loc,
        common_attn_metadata.seq_lens,
        common_attn_metadata.slot_mapping,
        common_attn_metadata.block_table_tensor,
        token_to_req,
        logical_positions,
        visible_blocks,
        slot_mapping,
        k_work_metadata_buffer,
        storage_block_size=storage_block_size,
        compress_ratio=compress_ratio,
        circular_buffer_size=circular_buffer_size,
        request_capacity=request_capacity,
        ring_block_table=ring_block_table,
        ring_slot_mapping=ring_slot_mapping,
        ring_size=ring_size,
    )
    if circular_buffer_size == 0 and compress_ratio == 1:
        slot_mapping = common_attn_metadata.slot_mapping[:num_tokens]
    return token_to_req, logical_positions, visible_blocks, slot_mapping


def _launch_qsa_metadata_kernel(
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    common_slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    visible_blocks: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_work_metadata_buffer: torch.Tensor | None,
    *,
    storage_block_size: int,
    compress_ratio: int,
    circular_buffer_size: int,
    request_capacity: int | None,
    ring_block_table: torch.Tensor | None = None,
    ring_slot_mapping: torch.Tensor | None = None,
    ring_size: int = 0,
) -> None:
    """Fill QSA metadata in place; capture-safe given fixed shapes and scalars."""
    num_tokens = token_to_req.shape[0]
    num_reqs = query_start_loc.shape[0] - 1
    assert num_reqs > 0

    if k_work_metadata_buffer is not None:
        if request_capacity is None:
            request_capacity = num_reqs
        assert request_capacity >= num_reqs
        # Pad for tl.arange while keeping the scan width stable across live batches.
        request_scan_size = 1 << int(math.ceil(math.log2(request_capacity)))
        max_num_work = k_work_metadata_buffer.shape[0]
    else:
        request_scan_size = 1
        max_num_work = 0

    num_search_steps = int(math.ceil(math.log2(num_reqs)))
    work_search_steps = int(math.ceil(math.log2(num_reqs)))
    # The same grid covers token tiles and, for the compressed cache, work tiles.
    num_token_blocks = cdiv(num_tokens, 128)
    num_work_blocks = (
        cdiv(max_num_work, 256) if k_work_metadata_buffer is not None else 0
    )
    _build_qsa_metadata_kernel[(max(num_token_blocks, num_work_blocks, 1),)](
        query_start_loc,
        seq_lens,
        common_slot_mapping,
        block_table,
        token_to_req,
        logical_positions,
        visible_blocks,
        slot_mapping,
        k_work_metadata_buffer,
        ring_block_table,
        ring_slot_mapping,
        block_table.stride(0),
        block_table.stride(1),
        0 if ring_block_table is None else ring_block_table.stride(0),
        num_reqs,
        num_tokens,
        max_num_work,
        num_search_steps,
        work_search_steps,
        storage_block_size,
        compress_ratio,
        circular_buffer_size,
        ring_size,
        block_table.shape[1],
        launch_pdl=_metadata_launch_pdl(),
        TOKEN_BLOCK_SIZE=128,
        REQUEST_SCAN_SIZE=request_scan_size,
        WORK_BLOCK_SIZE=256,
        num_warps=4,
    )


def _build_qsa_metadata_torch(
    common_attn_metadata: CommonAttentionMetadata,
    token_to_req_buffer: torch.Tensor,
    logical_positions_buffer: torch.Tensor,
    visible_blocks_buffer: torch.Tensor,
    slot_mapping_buffer: torch.Tensor,
    *,
    storage_block_size: int,
    compress_ratio: int,
    circular_buffer_size: int = 0,
    k_work_metadata_buffer: torch.Tensor | None = None,
    request_capacity: int | None = None,
    ring_block_table: torch.Tensor | None = None,
    ring_slot_mapping: torch.Tensor | None = None,
    ring_size: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del request_capacity
    num_tokens = common_attn_metadata.num_actual_tokens
    num_mapped_tokens = int(common_attn_metadata.query_start_loc_cpu[-1])
    logical_positions = logical_positions_buffer[:num_tokens]
    visible_blocks = visible_blocks_buffer[:num_tokens]

    token_to_req = common_attn_metadata.token_to_req_indices(token_to_req_buffer)[
        :num_tokens
    ]
    logical_positions[:num_mapped_tokens].copy_(
        _logical_positions(
            common_attn_metadata.query_start_loc,
            common_attn_metadata.seq_lens,
            token_to_req[:num_mapped_tokens],
            num_mapped_tokens,
        )
    )
    if num_mapped_tokens < num_tokens:
        logical_positions[num_mapped_tokens:].fill_(-1)
    row_seq_lens = common_attn_metadata.seq_lens.index_select(0, token_to_req.long())
    visible_blocks.copy_(
        torch.minimum(
            (logical_positions + 1) // compress_ratio,
            row_seq_lens // compress_ratio,
        )
        .clamp_min_(0)
        .to(torch.int32)
    )
    if circular_buffer_size > 0:
        slot_mapping = circular_qsa_slot_mapping(
            common_attn_metadata.block_table_tensor,
            token_to_req,
            logical_positions,
            circular_buffer_size,
            query_start_loc=common_attn_metadata.query_start_loc,
            out=slot_mapping_buffer,
        )
    elif compress_ratio == 1:
        slot_mapping = common_attn_metadata.slot_mapping[:num_tokens]
    else:
        slot_mapping = compressed_qsa_slot_mapping(
            common_attn_metadata.block_table_tensor,
            token_to_req,
            logical_positions,
            storage_block_size,
            compress_ratio,
            slot_mapping_buffer,
        )
        slot_mapping.masked_fill_(
            common_attn_metadata.slot_mapping[:num_tokens] < 0, -1
        )
    if ring_block_table is not None:
        assert ring_slot_mapping is not None
        circular_qsa_slot_mapping(
            ring_block_table,
            token_to_req,
            logical_positions,
            ring_size,
            query_start_loc=common_attn_metadata.query_start_loc,
            out=ring_slot_mapping,
        ).masked_fill_(common_attn_metadata.slot_mapping[:num_tokens] < 0, -1)
    if k_work_metadata_buffer is not None:
        query_lens = (
            common_attn_metadata.query_start_loc[1:]
            - common_attn_metadata.query_start_loc[:-1]
        )
        chunk_starts = common_attn_metadata.seq_lens - query_lens
        num_work_per_request = (
            common_attn_metadata.seq_lens // compress_ratio
            - chunk_starts // compress_ratio
        )
        num_work_per_request = torch.where(
            query_lens > 0, num_work_per_request.clamp_min(1), 0
        )
        k_start_loc = torch.empty(
            query_lens.shape[0] + 1,
            dtype=torch.int32,
            device=query_lens.device,
        )
        k_start_loc[0] = 0
        torch.cumsum(num_work_per_request, 0, out=k_start_loc[1:])
        work = torch.arange(
            k_work_metadata_buffer.shape[0],
            device=k_work_metadata_buffer.device,
        )
        requests = torch.searchsorted(k_start_loc[1:], work, right=True)
        active = work < k_start_loc[-1]
        work_in_request = (
            work - k_start_loc[requests.clamp_max(query_lens.shape[0] - 1)]
        )
        k_work_metadata_buffer[:, 0].copy_(
            torch.where(active, requests, -1).to(torch.int32)
        )
        k_work_metadata_buffer[:, 1].copy_(
            torch.where(active, work_in_request, -1).to(torch.int32)
        )
    return token_to_req, logical_positions, visible_blocks, slot_mapping


# Resolve the fallback outside the per-step metadata hot path.
build_qsa_metadata = (
    build_qsa_metadata_triton if HAS_TRITON else _build_qsa_metadata_torch
)


@dataclass
class QSAIndexerMetadata(AttentionMetadata):
    """Per-forward metadata for one raw or compressed QSA indexer cache."""

    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    seq_lens: torch.Tensor
    query_start_loc: torch.Tensor
    token_to_req: torch.Tensor
    # Positions in the original uncompressed sequence, padded with -1.
    logical_positions: torch.Tensor  # [num_tokens]
    # Complete compression groups visible to each query.
    visible_blocks: torch.Tensor  # [num_tokens]
    # K compression work items: (request index, local task index), -1 for padding.
    # Task 0 per request also saves the raw-K suffix, even without a complete group.
    # Empty for raw or uncompressed caches.
    k_work_metadata: torch.Tensor  # [num_k_work, 2]
    common_slot_mapping: torch.Tensor
    num_actual_tokens: int
    num_decodes: int
    num_decode_tokens: int
    num_prefills: int
    num_prefill_tokens: int
    max_query_len: int
    decode_query_len: int
    max_seq_len: int
    # Key rows per physical cache block.
    storage_block_size: int
    compress_ratio: int
    # The raw-key rings' metadata when they ride in a Mamba state group, built
    # with the compressed cache's.
    ring: "QSAIndexerMetadata | None" = field(default=None, kw_only=True)


class QSAIndexerMetadataBuilder(AttentionMetadataBuilder[QSAIndexerMetadata]):
    """Build QSA metadata from vLLM's cache-group-specific common metadata."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    supports_draft_decode_metadata_update = HAS_TRITON
    # Rings riding in a Mamba state group, which the compressed caches'
    # builders (for target and draft layers) map.
    rings: "QSARawKeyRings | None" = None

    @property
    def _build_k_work(self) -> bool:
        return (
            not self.is_circular_buffer
            and self.compress_ratio != 1
            and not current_platform.is_cpu()
        )

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
        assert self.reorder_batch_threshold is not None
        # The raw-key ring is the only QSA cache with an uncompressed spec.
        self.is_circular_buffer = not isinstance(kv_cache_spec, MLAAttentionSpec)
        if isinstance(kv_cache_spec, MLAAttentionSpec):
            compress_ratio = kv_cache_spec.tokens_per_state
            assert isinstance(compress_ratio, int), (
                "QSA compression requires an integer tokens_per_state"
            )
            self.compress_ratio = compress_ratio
        else:
            self.compress_ratio = 1
        self.storage_block_size = kv_cache_spec.num_states
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.token_to_req_buffer = torch.empty(
            max_tokens, dtype=torch.int32, device=device
        )
        self.slot_mapping_buffer = torch.empty(
            max_tokens, dtype=torch.int64, device=device
        )
        self.logical_positions_buffer = torch.empty(
            max_tokens, dtype=torch.int64, device=device
        )
        self.visible_blocks_buffer = torch.empty(
            max_tokens, dtype=torch.int32, device=device
        )
        max_requests = vllm_config.scheduler_config.max_num_seqs
        self.request_capacity = max_requests
        if self._build_k_work:
            max_k_work = (
                max_tokens + (self.compress_ratio - 1) * max_requests
            ) // self.compress_ratio
            self.k_work_metadata_buffer = torch.empty(
                max_k_work, 2, dtype=torch.int32, device=device
            )
        else:
            self.k_work_metadata_buffer = torch.empty(
                0, 2, dtype=torch.int32, device=device
            )
        rings = get_layers_from_vllm_config(vllm_config, QSARawKeyRings)
        self.rings = next(iter(rings.values()), None)
        if self.rings is not None:
            self.ring_slot_mapping_buffer = torch.empty(
                max_tokens, dtype=torch.int64, device=device
            )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> QSAIndexerMetadata:
        del common_prefix_len, fast_build
        num_tokens = common_attn_metadata.num_actual_tokens
        decode_threshold = self.reorder_batch_threshold
        assert decode_threshold is not None
        num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
            split_decodes_and_prefills(
                common_attn_metadata,
                decode_threshold=decode_threshold,
                require_uniform=True,
            )
        )
        assert num_decodes + num_prefills == common_attn_metadata.num_reqs
        assert num_decode_tokens + num_prefill_tokens == num_tokens
        decode_query_len = 0
        if num_decodes > 0:
            query_lens_cpu = torch.diff(
                common_attn_metadata.query_start_loc_cpu[: num_decodes + 1]
            )
            nonzero_query_lens = query_lens_cpu[query_lens_cpu > 0]
            if nonzero_query_lens.numel() > 0:
                decode_query_len = int(nonzero_query_lens[0].item())
                assert torch.all(nonzero_query_lens == decode_query_len)
        build_k_work = self._build_k_work
        k_work_metadata = self.k_work_metadata_buffer
        request_capacity = None
        if build_k_work:
            num_requests = common_attn_metadata.query_start_loc.shape[0] - 1
            request_capacity = self.request_capacity
            max_num_work = (
                num_tokens + (self.compress_ratio - 1) * num_requests
            ) // self.compress_ratio
            k_work_metadata = self.k_work_metadata_buffer[:max_num_work]
        rings = self.rings
        ring_block_table = ring_slot_mapping = None
        if rings is not None:
            ring_block_table = rings.block_table[: common_attn_metadata.num_reqs]
            ring_slot_mapping = self.ring_slot_mapping_buffer[:num_tokens]
        token_to_req, logical_positions, visible_blocks, slot_mapping = (
            build_qsa_metadata(
                common_attn_metadata,
                self.token_to_req_buffer,
                self.logical_positions_buffer,
                self.visible_blocks_buffer,
                self.slot_mapping_buffer,
                storage_block_size=self.storage_block_size,
                compress_ratio=self.compress_ratio,
                circular_buffer_size=(
                    self.kv_cache_spec.block_size if self.is_circular_buffer else 0
                ),
                k_work_metadata_buffer=k_work_metadata if build_k_work else None,
                request_capacity=request_capacity,
                ring_block_table=ring_block_table,
                ring_slot_mapping=ring_slot_mapping,
                ring_size=0 if rings is None else rings.ring_size,
            )
        )
        metadata = QSAIndexerMetadata(
            block_table=common_attn_metadata.block_table_tensor,
            slot_mapping=slot_mapping,
            seq_lens=common_attn_metadata.seq_lens,
            query_start_loc=common_attn_metadata.query_start_loc,
            token_to_req=token_to_req,
            logical_positions=logical_positions,
            visible_blocks=visible_blocks,
            k_work_metadata=k_work_metadata,
            common_slot_mapping=common_attn_metadata.slot_mapping,
            num_actual_tokens=num_tokens,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_prefills=num_prefills,
            num_prefill_tokens=num_prefill_tokens,
            max_query_len=common_attn_metadata.max_query_len,
            decode_query_len=decode_query_len,
            max_seq_len=common_attn_metadata.max_seq_len,
            storage_block_size=self.storage_block_size,
            compress_ratio=self.compress_ratio,
        )
        if rings is not None:
            metadata.ring = replace(
                metadata,
                block_table=ring_block_table,
                slot_mapping=ring_slot_mapping,
                storage_block_size=rings.ring_size,
                compress_ratio=1,
            )
        return metadata

    def update_draft_decode_metadata(self, metadata: QSAIndexerMetadata) -> None:
        if metadata.num_actual_tokens == 0:
            return
        build_k_work = self._build_k_work
        ring = metadata.ring
        _launch_qsa_metadata_kernel(
            metadata.query_start_loc,
            metadata.seq_lens,
            metadata.common_slot_mapping,
            metadata.block_table,
            metadata.token_to_req,
            metadata.logical_positions,
            metadata.visible_blocks,
            metadata.slot_mapping,
            metadata.k_work_metadata if build_k_work else None,
            storage_block_size=self.storage_block_size,
            compress_ratio=self.compress_ratio,
            circular_buffer_size=(
                self.kv_cache_spec.block_size if self.is_circular_buffer else 0
            ),
            request_capacity=self.request_capacity if build_k_work else None,
            ring_block_table=None if ring is None else ring.block_table,
            ring_slot_mapping=None if ring is None else ring.slot_mapping,
            ring_size=0 if ring is None else ring.storage_block_size,
        )


class QSAIndexerBackend(AttentionBackend):
    """Key-only dummy backend for out-of-band QSA indexer cache operations."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16, torch.float16]
    # fp8 entries allow the optional e4m3 compressed indexer cache.
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
    ]

    @staticmethod
    def get_name() -> str:
        return "QWEN4_EXP_QSA_INDEXER"

    @staticmethod
    def get_impl_cls():
        raise NotImplementedError(
            "QSA indexer caches run out-of-band and have no attention impl"
        )

    @staticmethod
    def get_builder_cls() -> type[QSAIndexerMetadataBuilder]:
        return QSAIndexerMetadataBuilder

    @classmethod
    def get_supported_kernel_block_sizes(
        cls, kv_cache_spec: KVCacheSpec | None = None
    ) -> list[int | MultipleOf]:
        """Align the shared attention block to every ring and compression group."""
        config = get_current_vllm_config_or_none()
        if kv_cache_spec is not None or config is None:
            # Per-cache kernels consume the already planned pages directly.
            return super().get_supported_kernel_block_sizes(kv_cache_spec)
        caches = get_layers_from_vllm_config(
            config,
            _QSAIndexerCache,  # type: ignore[type-abstract]
        )
        alignment = math.lcm(
            *(cache.get_block_size_alignment(config) for cache in caches.values())
        )
        return [MultipleOf(alignment)]

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # QSA pages are packed beside the main KV pages within each block.
        return (KVCacheLayout.BLNHC, KVCacheLayout.BLHNC)


class _QSAIndexerCache(nn.Module, AttentionLayerBase):
    supports_dcp = False

    def __init__(
        self,
        *,
        head_size: int,
        dtype: torch.dtype,
        cache_config: CacheConfig,
        prefix: str,
        vllm_config: VllmConfig,
        compress_ratio: int = 1,
    ) -> None:
        super().__init__()
        if head_size <= 0:
            raise ValueError("QSA cache head size must be positive")
        if compress_ratio <= 0:
            raise ValueError("QSA compression ratio must be positive")
        if cache_config.block_size % compress_ratio:
            raise ValueError(
                "QSA cache block size must be divisible by the compression ratio"
            )
        self.head_size = head_size
        self.dtype = dtype
        self.cache_config = cache_config
        self.prefix = prefix
        self.compress_ratio = compress_ratio
        self.kv_cache = torch.tensor([])

        static_context = vllm_config.compilation_config.static_forward_context
        if prefix in static_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        static_context[prefix] = self

    def forward(self) -> None: ...

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        """Adapt the unified [B, H, N, C] view to QSA's [B, N, H, C]."""
        if kv_cache.ndim != 4 or kv_cache.shape[1] != 1:
            raise ValueError("QSA indexer cache must be [blocks, 1, states, width]")
        if kv_cache.dtype != self.dtype or kv_cache.shape[3] != self.head_size:
            raise ValueError(
                f"QSA indexer cache does not match its spec "
                f"(dtype {kv_cache.dtype} != {self.dtype} or width "
                f"{kv_cache.shape[3]} != {self.head_size})"
            )
        super().bind_kv_cache(kv_cache.transpose(1, 2))

    def get_attn_backend(self) -> type[AttentionBackend]:
        return QSAIndexerBackend

    def get_block_size_alignment(self, vllm_config: VllmConfig) -> int:
        """Keep whole compression groups in each compressed-key page."""
        return self.compress_ratio


class QSARawKeyCache(_QSAIndexerCache):
    """Raw BF16 key, optionally followed by exact int64 MRoPE positions."""

    _BF16_PER_INT64 = 4
    _NUM_ROPE_AXES = 3

    def __init__(self, *, cache_rope_positions: bool = False, **kwargs) -> None:
        key_head_size = int(kwargs.pop("head_size"))
        self.key_head_size = key_head_size
        self.cache_rope_positions = bool(cache_rope_positions)
        self.rope_position_offset = round_up(key_head_size, self._BF16_PER_INT64)
        storage_head_size = key_head_size
        if self.cache_rope_positions:
            storage_head_size = self.rope_position_offset + (
                self._NUM_ROPE_AXES * self._BF16_PER_INT64
            )
        super().__init__(head_size=storage_head_size, **kwargs)

    # Derived on access so `kv_cache` stays the only reference to the bound
    # storage: clearing it (e.g. after CUDA graph memory profiling) must free
    # the cache, or the freed block stays pinned in the allocator.
    @property
    def key_cache(self) -> torch.Tensor:
        return self.kv_cache[..., : self.key_head_size]

    @property
    def rope_position_cache(self) -> torch.Tensor | None:
        if not self.cache_rope_positions:
            return None
        return self.kv_cache[..., self.rope_position_offset :].view(torch.int64)

    def get_block_size_alignment(self, vllm_config: VllmConfig) -> int:
        """Round the span up to a power of two for the attention block-size LCM."""
        return next_power_of_2(self.compress_ratio + vllm_config.num_speculative_tokens)

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig | None:
        if get_layers_from_vllm_config(vllm_config, QSARawKeyRings):
            # `QSARawKeyRings` holds every layer's ring.
            return None
        # Hold the open group's committed keys plus every row a speculative
        # step stores before acceptance is known, rounded up to a power of two so
        # the ring divides the attention block size (it joins the LCM that sets
        # the attention block size). Anything narrower lets a rejected draft row
        # overwrite a committed key the next step needs to close the group.
        capacity = self.get_block_size_alignment(vllm_config)
        assert self.cache_config.block_size % capacity == 0, (
            f"QSA ring capacity {capacity} must divide the attention block "
            f"size {self.cache_config.block_size}"
        )
        spec = AttentionSpec(
            block_size=capacity,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=self.head_size,
            head_size_v=0,
            dtype=self.dtype,
        )
        return CircularBufferManager.layer_config(spec)


class QSACompressedKeyCache(_QSAIndexerCache):
    """Normed, group-first-RoPE key at one row per complete group."""

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        del vllm_config
        spec = MLAAttentionSpec(
            block_size=self.cache_config.block_size,
            num_kv_heads=1,
            head_size=self.head_size,
            dtype=self.dtype,
            tokens_per_state=self.compress_ratio,
            cache_role=SparseCacheRole.INDEXER,
        )
        return FullAttentionManager.layer_config(spec)


class QSARawKeyRingsMetadataBuilder(AttentionMetadataBuilder[AttentionMetadata]):
    """Builds nothing: the compressed-key caches' builders map the rings."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.ALWAYS
    # Declared so that the model state refreshes the state indices the rings are
    # mapped with, even on a rank without other Mamba layers.
    mamba_aligned_state_indices: torch.Tensor | None = None

    def __init__(
        self,
        kv_cache_spec: KVCacheSpec,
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
    ) -> AttentionMetadata:
        return AttentionMetadata()


class QSARawKeyRingsBackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "QWEN4_EXP_QSA_RINGS"

    @staticmethod
    def get_builder_cls() -> type[QSARawKeyRingsMetadataBuilder]:
        return QSARawKeyRingsMetadataBuilder

    @classmethod
    def is_ssm(cls) -> bool:
        return True

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        return True


class QSARawKeyRings(nn.Module, MambaBase):
    """The raw-key rings of every QSA layer as one positional Mamba state.

    A ring holds only the open compression group, which is empty on every
    block boundary, so a request's rings ride in its running block of a Mamba
    state group: they move with its other states between blocks, and KV
    transfers carry them. The layers read and write their rings through views
    of this state; the compressed-key caches' builders map them.
    """

    # Each batch row's running state block in column 0, kept current by the
    # model runner.
    block_table: torch.Tensor

    def __init__(self, layers: list[QSARawKeyCache], vllm_config: VllmConfig) -> None:
        super().__init__()
        layer = layers[0]
        self.layers = layers
        self.ring_size = layer.get_block_size_alignment(vllm_config)
        self.compress_ratio = layer.compress_ratio
        self.state_shape = (len(layers), self.ring_size, layer.head_size)
        self.dtype = layer.dtype
        assert all(
            (other.compress_ratio, other.head_size, other.dtype)
            == (self.compress_ratio, layer.head_size, self.dtype)
            for other in layers
        )
        self.kv_cache = (torch.tensor([]),)
        # One layer number, as connectors that parse layer names expect.
        self.prefix = f"{layer.prefix}.rings"
        static_context = vllm_config.compilation_config.static_forward_context
        if self.prefix in static_context:
            raise ValueError(f"Duplicate layer name: {self.prefix}")
        static_context[self.prefix] = self

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        super().bind_kv_cache(kv_cache)
        for i, layer in enumerate(self.layers):
            layer.kv_cache = self.kv_cache[0][:, i].unsqueeze(2)

    def get_state_shape(self) -> tuple[tuple[int, ...]]:
        return (self.state_shape,)

    def get_state_dtype(self) -> tuple[torch.dtype]:
        return (self.dtype,)

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> MambaSpec:
        """The state's spec, with each layer's ring named as a component."""
        spec = super().get_kv_cache_spec(vllm_config)
        ring_bytes = math.prod(self.state_shape[1:]) * self.dtype.itemsize
        rings = MultiComponentSpec(
            block_size=spec.block_size,
            component_specs=tuple(
                (
                    layer.prefix,
                    ComponentSpec(
                        block_size=spec.block_size,
                        state_content_bytes=ring_bytes,
                        num_token_rows=self.ring_size,
                        is_draft=layer.is_draft_layer,
                    ),
                )
                for layer in self.layers
            ),
        )
        return replace(spec, component_specs=(("rings", rings),))

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.QWEN4_EXP_QSA_RINGS

    @property
    def is_kv_cache_tp_replicated(self) -> bool:
        return True

    def get_cache_checkpoint_alignment(self) -> int:
        # A checkpoint on a group boundary holds no ring row anyone reads.
        return self.compress_ratio


__all__ = [
    "QSACompressedKeyCache",
    "QSAIndexerMetadata",
    "QSARawKeyCache",
    "QSARawKeyRings",
    "QSAIndexerMetadataBuilder",
    "QSAIndexerBackend",
    "canonical_qsa_rope_positions",
    "circular_qsa_slot_mapping",
    "compressed_qsa_slot_mapping",
    "qsa_kv_cache_dtype",
]


def qsa_kv_cache_dtype(cache_config: CacheConfig, prefix: str) -> CacheDType | str:
    """The layer's KV cache dtype, honoring `--kv-cache-dtype-skip-layers`."""
    from vllm.model_executor.models.utils import extract_layer_index

    if str(extract_layer_index(prefix)) in cache_config.kv_cache_dtype_skip_layers:
        return "auto"
    return cache_config.cache_dtype
