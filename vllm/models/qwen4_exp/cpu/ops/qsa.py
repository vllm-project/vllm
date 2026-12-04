# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU operators for the Qwen4Exp weight-free QSA path."""

from __future__ import annotations

import math

import torch

from vllm import _cpu_ops as cpu_ops
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv

from ..runtime import has_active_triton_cpu_backend

_LOGITS_WORKSPACE_BYTES = 128 * 1024 * 1024
_QSA_SPLIT_OCCUPANCY_MULTIPLIER = 4
_QSA_MAX_SPLITS = 16


def _triton_cpu_threads(num_programs: int, total_elems: int) -> int:
    if num_programs <= 1 or total_elems <= 32768:
        return 1
    threads = min(num_programs, max(1, total_elems // 16384))
    max_threads = current_platform.num_compute_units()
    return 0 if threads >= max_threads else threads


@triton.jit
def _qsa_mqa_paged_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    token_to_req_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_table_req,
    stride_table_page,
    stride_logits_row,
    num_rows,
    num_columns,
    num_pages,
    num_requests,
    score_divisor,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    dims = tl.arange(0, BLOCK_D)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1).to(tl.int64)
    query_position = tl.load(query_positions_ptr + row)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=(request >= 0) & (request < num_requests),
        other=0,
    )
    visible = tl.minimum(
        tl.minimum(
            (query_position + 1) // COMPRESS_RATIO,
            sequence_length // COMPRESS_RATIO,
        ),
        num_columns,
    )
    visible = tl.maximum(visible, 0)
    if tl.program_id(1) == 0:
        tl.store(visible_blocks_ptr + row, visible.to(tl.int32))
    logical_page = columns // PAGE_SIZE
    page_offset = columns % PAGE_SIZE
    valid = (
        (row < num_rows)
        & (columns < visible)
        & (request >= 0)
        & (request < num_requests)
        & (logical_page < PAGE_TABLE_WIDTH)
    )
    physical_page = tl.load(
        page_table_ptr
        + safe_request * stride_table_req
        + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1) * stride_table_page,
        mask=valid,
        other=-1,
    )
    valid &= (physical_page >= 0) & (physical_page < num_pages)
    safe_physical_page = tl.maximum(physical_page, 0).to(tl.int64)
    score = tl.zeros((BLOCK_N,), dtype=tl.float32)
    keys = tl.load(
        k_cache_ptr
        + safe_physical_page[:, None] * stride_cache_block
        + page_offset[:, None] * stride_cache_token
        + dims[None, :] * stride_cache_dim,
        mask=valid[:, None] & (dims[None, :] < HEAD_DIM),
        other=0.0,
    ).to(tl.float32)

    for head in tl.static_range(0, NUM_HEADS):
        query = tl.load(
            q_ptr + row * stride_q_row + head * stride_q_head + dims * stride_q_dim,
            mask=dims < HEAD_DIM,
            other=0.0,
        ).to(tl.float32)
        score += tl.maximum(tl.sum(keys * query[None, :], axis=1), 0.0)

    tl.store(
        logits_ptr + row * stride_logits_row + columns,
        tl.where(valid, score / score_divisor, -float("inf")),
        mask=(row < num_rows) & (columns < num_columns),
    )


@triton.jit
def _expand_qsa_indices_kernel(
    block_indices_ptr,
    query_positions_ptr,
    sequence_lengths_ptr,
    token_to_req_ptr,
    output_ptr,
    stride_blocks_row,
    stride_blocks_column,
    stride_output_row,
    stride_output_column,
    rows,
    num_requests,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
    query_position = tl.load(query_positions_ptr + row)
    request = tl.load(token_to_req_ptr + row)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1).to(tl.int64)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=valid_request,
        other=0,
    )
    complete_blocks = tl.minimum(
        tl.minimum(
            (query_position + 1) // COMPRESS_RATIO,
            sequence_length // COMPRESS_RATIO,
        ),
        BLOCK_TOPK,
    )
    complete_blocks = tl.maximum(complete_blocks, 0)
    expanded_count = complete_blocks * COMPRESS_RATIO
    tail_start = ((query_position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_count = tl.maximum((query_position + 1) - tail_start, 0)

    is_expanded = columns < expanded_count
    block_rank = columns // COMPRESS_RATIO
    offset = columns % COMPRESS_RATIO
    block = tl.load(
        block_indices_ptr
        + row * stride_blocks_row
        + tl.minimum(block_rank, BLOCK_TOPK - 1) * stride_blocks_column,
        mask=(row < rows) & is_expanded,
        other=-1,
    )
    expanded = block * COMPRESS_RATIO + offset
    tail_offset = columns - expanded_count
    is_tail = (
        (columns >= expanded_count)
        & (tail_offset < tail_count)
        & (tail_offset < COMPRESS_RATIO - 1)
    )
    token = tl.where(is_expanded, expanded, tail_start + tail_offset)
    valid = (
        (row < rows)
        & (columns < OUTPUT_WIDTH)
        & valid_request
        & (is_expanded | is_tail)
        & (token >= 0)
        & (token < sequence_length)
    )
    tl.store(
        output_ptr + row * stride_output_row + columns * stride_output_column,
        tl.where(valid, token, -1).to(tl.int32),
        mask=(row < rows) & (columns < OUTPUT_WIDTH),
    )


@triton.jit
def _qsa_sparse_paged_gqa_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1).to(tl.int64)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634

    split_tile_start = split_id * NUM_TILES // NUM_SPLITS
    split_tile_end = (split_id + 1) * NUM_TILES // NUM_SPLITS
    for tile in range(split_tile_start, split_tile_end):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
        if tl.max(logical_token, axis=0) >= 0:
            safe_token = tl.maximum(logical_token, 0)
            logical_page = safe_token // PAGE_SIZE
            page_offset = safe_token % PAGE_SIZE
            valid = (
                (request >= 0)
                & (request < num_requests)
                & (logical_token >= 0)
                & (logical_page < PAGE_TABLE_WIDTH)
            )
            physical_page = tl.load(
                block_table_ptr
                + safe_request * stride_table_req
                + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
                mask=valid,
                other=-1,
            )
            valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
            safe_page = tl.maximum(physical_page, 0).to(tl.int64)
            keys = tl.load(
                k_cache_ptr
                + safe_page[:, None] * stride_k_block
                + page_offset[:, None] * stride_k_token
                + kv_head * stride_k_head
                + dim_offsets[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            values = tl.load(
                v_cache_ptr
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + kv_head * stride_v_head
                + dim_offsets[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            scores = tl.dot(query, tl.trans(keys)) * softmax_scale_log2
            scores = tl.where(valid[None, :], scores, -1.0e20)
            next_max = tl.maximum(max_value, tl.max(scores, axis=1))
            alpha = tl.math.exp2(max_value - next_max)
            probabilities = tl.where(
                valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
            )
            accumulator = tl.dot(
                probabilities.to(values.dtype),
                values,
                acc=accumulator * alpha[:, None],
            )
            normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
            max_value = next_max

    has_values = normalizer > 0
    normalized_output = tl.where(
        has_values[:, None],
        accumulator / tl.maximum(normalizer[:, None], 1.0e-20),
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_offset = (
            (split_id.to(tl.int64) * num_rows + row) * NUM_QUERY_HEADS
            + first_head
            + head_offsets[:, None]
        )
        tl.store(
            partial_output_ptr + partial_offset * HEAD_DIM + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        lse_offset = (
            (split_id.to(tl.int64) * num_rows + row) * NUM_QUERY_HEADS
            + first_head
            + head_offsets
        )
        tl.store(
            partial_lse_ptr + lse_offset,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )


@triton.jit
def _qsa_merge_splitk_kernel(
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    stride_output_row,
    stride_output_head,
    num_rows,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    partial_rows = (split_offsets.to(tl.int64) * num_rows + row) * NUM_QUERY_HEADS
    lse = tl.load(
        partial_lse_ptr + partial_rows + head,
        mask=split_mask,
        other=-float("inf"),
    )
    lse_max = tl.max(lse, axis=0)
    has_values = lse_max > -float("inf")
    shifted = tl.where(split_mask & has_values, lse - lse_max, -float("inf"))
    weights = tl.math.exp2(shifted)
    denominator = tl.sum(weights, axis=0)
    partial_output = tl.load(
        partial_output_ptr
        + (partial_rows[:, None] + head) * HEAD_DIM
        + dim_offsets[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    merged = tl.sum(partial_output * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    tl.store(
        output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,
        merged,
    )


@triton.jit
def _store_qsa_rows_kernel(
    cache_ptr,
    slots_ptr,
    rows_ptr,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_rows_row,
    stride_rows_dim,
    num_rows,
    num_blocks,
    PAGE_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    dims = tl.arange(0, BLOCK_D)
    slot = tl.load(slots_ptr + row)
    safe_slot = tl.maximum(slot, 0)
    block_idx = (safe_slot // PAGE_SIZE).to(tl.int64)
    valid = (row < num_rows) & (slot >= 0) & (block_idx < num_blocks)
    values = tl.load(
        rows_ptr + row * stride_rows_row + dims * stride_rows_dim,
        mask=valid & (dims < WIDTH),
        other=0,
    )
    tl.store(
        cache_ptr
        + block_idx * stride_cache_block
        + (safe_slot % PAGE_SIZE) * stride_cache_token
        + dims * stride_cache_dim,
        values,
        mask=valid & (dims < WIDTH),
    )


@triton.jit
def _compress_qsa_groups_kernel(
    raw_keys_ptr,
    raw_positions_ptr,
    compressor_state_cache_ptr,
    rope_cache_ptr,
    compressor_state_table_ptr,
    token_to_req_ptr,
    query_start_loc_ptr,
    logical_positions_ptr,
    compressed_slots_ptr,
    pooled_ptr,
    first_positions_ptr,
    stride_raw_row,
    stride_raw_dim,
    stride_raw_positions_row,
    stride_raw_positions_dim,
    stride_compressor_state_block,
    stride_compressor_state_token,
    stride_compressor_state_dim,
    stride_rope_block,
    stride_rope_token,
    stride_rope_dim,
    stride_compressor_state_table_req,
    stride_pooled_row,
    stride_pooled_dim,
    stride_positions_row,
    stride_positions_dim,
    num_rows,
    num_compressor_state_blocks,
    num_requests,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    LOAD_ROPE_POSITIONS: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    dims = tl.arange(0, BLOCK_D)
    request = tl.load(token_to_req_ptr + row)
    end_position = tl.load(logical_positions_ptr + row)
    compressed_slot = tl.load(compressed_slots_ptr + row)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1).to(tl.int64)
    query_row_start = tl.load(
        query_start_loc_ptr + safe_request, mask=valid_request, other=0
    )
    query_row_end = tl.load(
        query_start_loc_ptr + safe_request + 1, mask=valid_request, other=0
    )
    chunk_start_position = end_position - (row - query_row_start)
    compressor_state_block = tl.load(
        compressor_state_table_ptr + safe_request * stride_compressor_state_table_req,
        mask=valid_request,
        other=-1,
    )
    valid_state_block = (compressor_state_block >= 0) & (
        compressor_state_block < num_compressor_state_blocks
    )
    valid_row = (
        (row < num_rows)
        & valid_request
        & (row >= query_row_start)
        & (row < query_row_end)
        & (end_position >= COMPRESS_RATIO - 1)
        & (compressed_slot >= 0)
    )
    accumulator = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for group_offset in tl.range(0, COMPRESS_RATIO):
        position = end_position - (COMPRESS_RATIO - 1 - group_offset)
        use_raw = position >= chunk_start_position
        raw_row = query_row_start + position - chunk_start_position
        safe_raw_row = tl.maximum(raw_row, 0).to(tl.int64)
        safe_position = tl.maximum(position, 0)
        raw_values = tl.load(
            raw_keys_ptr + safe_raw_row * stride_raw_row + dims * stride_raw_dim,
            mask=valid_row
            & use_raw
            & (raw_row >= query_row_start)
            & (raw_row < query_row_end)
            & (raw_row < num_rows)
            & (dims < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        state_values = tl.load(
            compressor_state_cache_ptr
            + tl.maximum(compressor_state_block, 0).to(tl.int64)
            * stride_compressor_state_block
            + (safe_position % COMPRESSOR_STATE_SIZE) * stride_compressor_state_token
            + dims * stride_compressor_state_dim,
            mask=valid_row & ~use_raw & valid_state_block & (dims < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        accumulator += tl.where(use_raw, raw_values, state_values)

    tl.store(
        pooled_ptr + row * stride_pooled_row + dims * stride_pooled_dim,
        accumulator / COMPRESS_RATIO,
        mask=(row < num_rows) & (dims < HEAD_DIM),
    )

    position_dims = tl.arange(0, 4)
    first_position = end_position - COMPRESS_RATIO + 1
    if LOAD_ROPE_POSITIONS:
        first_from_raw = first_position >= chunk_start_position
        raw_first_row = query_row_start + first_position - chunk_start_position
        safe_raw_first_row = tl.maximum(raw_first_row, 0).to(tl.int64)
        safe_first_position = tl.maximum(first_position, 0)
        raw_position_values = tl.load(
            raw_positions_ptr
            + safe_raw_first_row * stride_raw_positions_row
            + position_dims * stride_raw_positions_dim,
            mask=valid_row
            & first_from_raw
            & (raw_first_row >= query_row_start)
            & (raw_first_row < query_row_end)
            & (raw_first_row < num_rows)
            & (position_dims < 3),
            other=0,
        )
        state_position_values = tl.load(
            rope_cache_ptr
            + tl.maximum(compressor_state_block, 0).to(tl.int64) * stride_rope_block
            + (safe_first_position % COMPRESSOR_STATE_SIZE) * stride_rope_token
            + position_dims * stride_rope_dim,
            mask=valid_row & ~first_from_raw & valid_state_block & (position_dims < 3),
            other=0,
        )
        position_values = tl.where(
            first_from_raw, raw_position_values, state_position_values
        )
    else:
        position_values = tl.where(valid_row, first_position, 0)
    tl.store(
        first_positions_ptr
        + row * stride_positions_row
        + position_dims * stride_positions_dim,
        position_values,
        mask=(row < num_rows) & (position_dims < 3),
    )


def _validate_scoring_inputs(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
) -> None:
    if q.ndim != 3 or q.shape[1] <= 0 or q.shape[2] <= 0:
        raise ValueError("QSA query must be [rows, heads, head_dim]")
    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError("QSA cache must be [pages, page_size, 1, head_dim]")
    if k_cache.shape[3] != q.shape[2]:
        raise ValueError("QSA query and cache dimensions must match")
    if page_table.ndim != 2:
        raise ValueError("QSA page table must be two-dimensional")
    if q.shape[0] and (not all(k_cache.shape[:2]) or not all(page_table.shape)):
        raise ValueError("QSA paged scoring cache and page table must be nonempty")
    if token_to_req.shape != (q.shape[0],):
        raise ValueError("QSA request mapping must match query rows")
    if query_positions.shape != (q.shape[0],):
        raise ValueError("QSA query positions must match query rows")
    if sequence_lengths.shape != (page_table.shape[0],):
        raise ValueError("QSA sequence lengths must match page-table requests")
    if compress_ratio <= 0:
        raise ValueError("QSA compression ratio must be positive")


def qsa_mqa_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    num_columns: int | None = None,
    score_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute QSA scores directly from a paged compressed-key cache."""
    _validate_scoring_inputs(
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        compress_ratio,
    )
    if q.device.type != "cpu" or not has_active_triton_cpu_backend():
        raise RuntimeError("CPU QSA scoring requires Triton and CPU tensors")
    tensors = (
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
    )
    if any(tensor.device != q.device for tensor in tensors):
        raise ValueError("QSA scoring tensors must share one CPU device")
    if q.stride(2) != 1 or k_cache.stride(3) != 1:
        raise ValueError("QSA scoring head dimensions must be contiguous")
    if page_table.stride(1) != 1:
        raise ValueError("QSA page-table rows must be contiguous")
    if (
        token_to_req.stride(0) != 1
        or query_positions.stride(0) != 1
        or sequence_lengths.stride(0) != 1
    ):
        raise ValueError("QSA scoring metadata vectors must be contiguous")
    capacity = page_table.shape[1] * k_cache.shape[1]
    columns = capacity if num_columns is None else num_columns
    if columns < 0 or columns > capacity:
        raise ValueError("QSA score width must be within cache capacity")
    divisor = math.sqrt(q.shape[2]) if score_scale is None else score_scale
    if divisor <= 0:
        raise ValueError("QSA score scale must be positive")

    logits = torch.empty((q.shape[0], columns), dtype=torch.float32, device=q.device)
    visible_blocks = torch.zeros(q.shape[0], dtype=torch.int32, device=q.device)
    if not q.shape[0] or not columns:
        return logits, visible_blocks
    block_n = 32
    _qsa_mqa_paged_kernel[(q.shape[0], triton.cdiv(columns, block_n))](
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        visible_blocks,
        logits,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(3),
        page_table.stride(0),
        page_table.stride(1),
        logits.stride(0),
        q.shape[0],
        columns,
        k_cache.shape[0],
        page_table.shape[0],
        float(divisor),
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=page_table.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        BLOCK_N=block_n,
        BLOCK_D=triton.next_power_of_2(q.shape[2]),
        COMPRESS_RATIO=compress_ratio,
        num_cpu_threads=0,
    )
    return logits, visible_blocks


def expand_qsa_block_indices(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_to_req: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Expand compressed blocks and append the causal open-group tail."""
    if block_indices.device.type != "cpu" or not has_active_triton_cpu_backend():
        raise RuntimeError("CPU QSA index expansion requires Triton and CPU tensors")
    if compress_ratio <= 0 or token_topk % compress_ratio:
        raise ValueError(
            "QSA token top-k must be divisible by a positive compression ratio"
        )
    block_topk = token_topk // compress_ratio
    if block_indices.shape != (query_positions.numel(), block_topk):
        raise ValueError("QSA compressed top-k has an invalid shape")
    if token_to_req.shape != query_positions.shape:
        raise ValueError("QSA request mapping must match query positions")
    if sequence_lengths.ndim != 1 or not sequence_lengths.shape[0]:
        raise ValueError("QSA request sequence lengths must be nonempty")
    tensors = (query_positions, sequence_lengths, token_to_req)
    if any(tensor.device != block_indices.device for tensor in tensors):
        raise ValueError("QSA index-expansion tensors must share one CPU device")
    if block_indices.stride(1) != 1:
        raise ValueError("QSA compressed-index rows must be contiguous")
    if (
        query_positions.ndim != 1
        or query_positions.stride(0) != 1
        or sequence_lengths.stride(0) != 1
        or token_to_req.stride(0) != 1
    ):
        raise ValueError("QSA index-expansion metadata vectors must be contiguous")
    output_width = token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty(
            (block_indices.shape[0], output_width),
            dtype=torch.int32,
            device=block_indices.device,
        )
    elif (
        out.shape != (block_indices.shape[0], output_width)
        or out.dtype != torch.int32
        or out.device != block_indices.device
    ):
        raise ValueError("QSA expansion output has an invalid shape")
    if out.stride(1) != 1:
        raise ValueError("QSA expansion output rows must be contiguous")
    if not block_indices.shape[0]:
        return out
    column_block = 256
    _expand_qsa_indices_kernel[
        (block_indices.shape[0], triton.cdiv(output_width, column_block))
    ](
        block_indices,
        query_positions,
        sequence_lengths,
        token_to_req,
        out,
        block_indices.stride(0),
        block_indices.stride(1),
        out.stride(0),
        out.stride(1),
        block_indices.shape[0],
        sequence_lengths.shape[0],
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        OUTPUT_WIDTH=output_width,
        COLUMN_BLOCK=column_block,
        num_cpu_threads=0,
    )
    return out


def _compute_visible_blocks(
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    max_blocks: int,
) -> torch.Tensor:
    num_reqs = sequence_lengths.shape[0]
    valid_req = (token_to_req >= 0) & (token_to_req < num_reqs)
    safe_req = token_to_req.clamp(0, max(num_reqs - 1, 0)).to(torch.long)
    req_seq = torch.where(valid_req, sequence_lengths[safe_req], 0)
    vis = torch.minimum(
        (query_positions + 1) // compress_ratio,
        req_seq // compress_ratio,
    ).clamp(min=0, max=max_blocks)
    return torch.where(valid_req, vis, 0).to(torch.int32)


def qsa_select_paged_blocks(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
    visible_blocks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Score and select top-k compressed block indices `[rows, block_topk]`."""
    if compress_ratio <= 0 or token_topk <= 0 or token_topk % compress_ratio:
        raise ValueError("QSA token top-k must be positive and divisible by ratio")
    rows = q.shape[0]
    block_topk = token_topk // compress_ratio
    if out is None:
        out = torch.empty((rows, block_topk), dtype=torch.int32, device=q.device)
    if (
        out.shape != (rows, block_topk)
        or out.dtype != torch.int32
        or out.device != q.device
    ):
        raise ValueError("QSA block-selection output has an invalid shape")
    if not rows:
        return out

    capacity = page_table.shape[1] * k_cache.shape[1]
    max_seq = int(sequence_lengths.max().item()) if sequence_lengths.numel() else 0
    columns = min(capacity, max(0, max_seq // compress_ratio))
    if columns == 0:
        out.fill_(-1)
        return out

    use_cpp = (
        q.device.type == "cpu"
        and q.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and k_cache.dtype == q.dtype
        and q.shape[2] == 128
        and k_cache.ndim == 4
        and k_cache.shape[2] == 1
        and k_cache.stride(3) == 1
        and k_cache.stride(1) == k_cache.shape[3]
        and k_cache.stride(0) >= k_cache.shape[1] * k_cache.shape[3]
        and hasattr(torch.ops._C, "paged_mqa_logits_cpu")
        and hasattr(torch.ops._C, "topk_transform_512_cpu")
    )
    if use_cpp:
        kvcache_2d = k_cache.as_strided(
            (k_cache.shape[0], k_cache.shape[1] * k_cache.shape[3]),
            (k_cache.stride(0), 1),
        )
        all_visible = (
            visible_blocks
            if visible_blocks is not None
            else _compute_visible_blocks(
                token_to_req,
                query_positions,
                sequence_lengths,
                compress_ratio,
                columns,
            )
        )
        score_scale = 1.0 / math.sqrt(q.shape[2])
    rows_per_chunk = max(1, _LOGITS_WORKSPACE_BYTES // max(columns * 4, 1))
    for row_start in range(0, rows, rows_per_chunk):
        row_end = min(row_start + rows_per_chunk, rows)
        row_slice = slice(row_start, row_end)
        chunk_out = out[row_slice]
        if use_cpp:
            vis_chunk = all_visible[row_slice]
            logits = cpu_ops.paged_mqa_logits_cpu(
                q[row_slice],
                kvcache_2d,
                None,
                vis_chunk,
                page_table,
                k_cache.shape[1],
                columns,
                has_k_scale=False,
                score_scale=score_scale,
                token_to_req=token_to_req[row_slice],
            )
            cpu_ops.topk_transform_512_cpu(logits, vis_chunk, None, None, 0, chunk_out)
        else:
            chunk_out.fill_(-1)
            logits, vis_chunk = qsa_mqa_paged(
                q[row_slice],
                k_cache,
                page_table,
                token_to_req[row_slice],
                query_positions[row_slice],
                sequence_lengths,
                compress_ratio,
                num_columns=columns,
            )
            selected_count = min(columns, block_topk)
            if selected_count:
                topk = torch.topk(
                    logits,
                    selected_count,
                    dim=1,
                    sorted=True,
                )
                ranks = torch.arange(selected_count, device=q.device)
                valid = (ranks[None, :] < vis_chunk[:, None]) & torch.isfinite(
                    topk.values
                )
                chunk_out[:, :selected_count].copy_(
                    torch.where(valid, topk.indices, -1).to(torch.int32)
                )
    return out


def qsa_select_paged_tokens(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Score, batched top-k select, and expand QSA indices."""
    if compress_ratio <= 0 or token_topk <= 0 or token_topk % compress_ratio:
        raise ValueError("QSA token top-k must be positive and divisible by ratio")
    rows = q.shape[0]
    output_width = token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=q.device)
    if (
        out.shape != (rows, output_width)
        or out.dtype != torch.int32
        or out.device != q.device
    ):
        raise ValueError("QSA selection output has an invalid shape")
    if not rows:
        return out

    selected = qsa_select_paged_blocks(
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        token_topk,
        compress_ratio,
    )
    return expand_qsa_block_indices(
        selected,
        query_positions,
        sequence_lengths,
        token_to_req,
        compress_ratio,
        token_topk,
        out,
    )


def _qsa_sparse_num_splits(
    num_rows: int,
    num_kv_heads: int,
    num_tiles: int,
    num_compute_units: int | None = None,
) -> int:
    """Choose bounded split parallelism from the available compute units."""
    base_programs = num_rows * num_kv_heads
    if base_programs <= 0 or num_tiles <= 0:
        return 1
    compute_units = (
        current_platform.num_compute_units()
        if num_compute_units is None
        else num_compute_units
    )
    if compute_units <= 1 or base_programs >= compute_units:
        return 1
    target_programs = _QSA_SPLIT_OCCUPANCY_MULTIPLIER * compute_units
    occupancy_splits = triton.next_power_of_2(cdiv(target_programs, base_programs))
    max_useful = 1 << (num_tiles.bit_length() - 1)
    return min(_QSA_MAX_SPLITS, max_useful, occupancy_splits)


def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run sparse GQA over paged BF16 CPU K/V caches with Triton."""
    if q.device.type != "cpu":
        raise RuntimeError("paged CPU QSA requires Triton and CPU tensors")
    if not has_active_triton_cpu_backend():
        raise RuntimeError("paged CPU QSA requires an active Triton CPU backend")
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != q.shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if not all(k_cache.shape[:3]) or not all(block_table.shape):
        raise ValueError("QSA sparse attention cache and block table must be nonempty")
    if logical_indices.shape[1] <= 0:
        raise ValueError("QSA sparse attention requires a positive selection width")
    if q.shape[2] != k_cache.shape[3] or q.shape[1] % k_cache.shape[2]:
        raise ValueError("QSA sparse attention requires valid grouped-query heads")
    head_dim = q.shape[2]
    if head_dim < 16 or head_dim & (head_dim - 1):
        raise ValueError("QSA sparse attention head size must be a power of two")
    if (
        q.dtype != torch.bfloat16
        or k_cache.dtype != q.dtype
        or v_cache.dtype != q.dtype
    ):
        raise ValueError("QSA sparse attention requires BF16 Q/K/V")
    if logical_indices.dtype != torch.int32 or block_table.dtype != torch.int32:
        raise ValueError("QSA indices and block table must be int32")
    if token_to_req.dtype != torch.int32:
        raise ValueError("QSA request mapping must be int32")
    tensors = (k_cache, v_cache, logical_indices, block_table, token_to_req)
    if any(tensor.device != q.device for tensor in tensors):
        raise ValueError("QSA sparse attention tensors must share one device")
    if q.stride(2) != 1 or k_cache.stride(3) != 1 or v_cache.stride(3) != 1:
        raise ValueError("QSA Q/K/V head dimensions must be contiguous")
    if logical_indices.stride(1) != 1 or block_table.stride(1) != 1:
        raise ValueError("QSA index and block-table rows must be contiguous")
    if token_to_req.stride(0) != 1:
        raise ValueError("QSA request mapping must be contiguous")
    if out is None:
        out = torch.empty_like(q)
    if out.shape != q.shape or out.dtype != q.dtype or out.device != q.device:
        raise ValueError("QSA sparse output must match its query")
    if out.stride(2) != 1:
        raise ValueError("QSA sparse output head dimension must be contiguous")
    if not q.shape[0]:
        return out

    group_size = q.shape[1] // k_cache.shape[2]
    block_m = triton.next_power_of_2(group_size)
    block_n = 16
    num_tiles = triton.cdiv(logical_indices.shape[1], block_n)
    num_splits = _qsa_sparse_num_splits(
        q.shape[0],
        k_cache.shape[2],
        num_tiles,
    )

    if num_splits == 1:
        partial_output = out
        partial_lse = out
    else:
        partial_output = torch.empty(
            (num_splits, *q.shape), dtype=torch.float32, device=q.device
        )
        partial_lse = torch.empty(
            (num_splits, q.shape[0], q.shape[1]),
            dtype=torch.float32,
            device=q.device,
        )

    _qsa_sparse_paged_gqa_splitk_kernel[(q.shape[0], k_cache.shape[2], num_splits)](
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        partial_output,
        partial_lse,
        out,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        logical_indices.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        q.shape[0],
        k_cache.shape[0],
        block_table.shape[0],
        TOPK=logical_indices.shape[1],
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_cpu_threads=0,
    )
    if num_splits == 1:
        return out

    _qsa_merge_splitk_kernel[(q.shape[0], q.shape[1])](
        partial_output,
        partial_lse,
        out,
        out.stride(0),
        out.stride(1),
        q.shape[0],
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        num_cpu_threads=0,
    )
    return out


def qsa_store_cache_rows(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    """Store fixed-width rows in a CPU QSA cache."""
    if cache.device.type != "cpu" or not has_active_triton_cpu_backend():
        raise RuntimeError("CPU QSA cache stores require Triton and CPU tensors")
    if cache.ndim != 4 or cache.shape[2] != 1:
        raise ValueError("QSA cache must be [pages, page_size, 1, width]")
    if not all(cache.shape):
        raise ValueError("QSA cache dimensions must be nonzero")
    if rows.ndim == 3:
        if rows.shape[1] != 1:
            raise ValueError("QSA cache rows must have one head")
        rows = rows[:, 0]
    if slot_mapping.ndim != 1 or slot_mapping.stride(0) != 1:
        raise ValueError("QSA slot mapping must be a contiguous 1D tensor")
    if rows.shape != (slot_mapping.numel(), cache.shape[3]):
        raise ValueError("QSA cache rows and slots have incompatible shapes")
    if rows.device != cache.device or slot_mapping.device != cache.device:
        raise ValueError("QSA cache-store tensors must share one CPU device")
    if rows.dtype != cache.dtype:
        raise ValueError("QSA cache rows must match the cache dtype")
    if cache.stride(3) != 1 or rows.stride(1) != 1:
        raise ValueError("QSA cache-store row dimensions must be contiguous")
    if not rows.shape[0]:
        return
    if cache.dtype == torch.float8_e4m3fn:
        cache = cache.view(torch.uint8)
        rows = rows.view(torch.uint8)
    _store_qsa_rows_kernel[(rows.shape[0],)](
        cache,
        slot_mapping,
        rows,
        cache.stride(0),
        cache.stride(1),
        cache.stride(3),
        rows.stride(0),
        rows.stride(1),
        rows.shape[0],
        cache.shape[0],
        PAGE_SIZE=cache.shape[1],
        WIDTH=cache.shape[3],
        BLOCK_D=triton.next_power_of_2(cache.shape[3]),
        num_cpu_threads=_triton_cpu_threads(
            rows.shape[0], rows.shape[0] * cache.shape[3]
        ),
    )


def qsa_compress_groups_with_ratio(
    raw_keys: torch.Tensor,
    raw_positions: torch.Tensor,
    compressor_state_cache: torch.Tensor,
    compressor_state_block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    compress_ratio: int,
    rope_cache: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool completed groups from CPU compressor state and current rows."""
    if raw_keys.device.type != "cpu" or not has_active_triton_cpu_backend():
        raise RuntimeError("CPU QSA compression requires Triton and CPU tensors")
    rows = token_to_req.numel()
    if compress_ratio <= 0:
        raise ValueError("QSA compression ratio must be positive")
    if raw_keys.ndim != 3 or raw_keys.shape[:2] != (rows, 1):
        raise ValueError("QSA raw keys must be [rows, 1, head_size]")
    if raw_positions.shape != (rows, 1, 3) or raw_positions.dtype != torch.int64:
        raise ValueError("QSA raw positions must be [rows, 1, 3] int64")
    if logical_positions.shape != (rows,) or compressed_slots.shape != (rows,):
        raise ValueError("QSA compression metadata must match token rows")
    if compressor_state_cache.ndim != 4 or compressor_state_cache.shape[2] != 1:
        raise ValueError("QSA compressor-state cache has an invalid shape")
    if (
        compressor_state_cache.shape[1] < compress_ratio
        or compressor_state_cache.shape[3] != raw_keys.shape[2]
        or compressor_state_cache.dtype != raw_keys.dtype
    ):
        raise ValueError(
            "QSA compressor-state cache does not match the compression layout"
        )
    if (
        compressor_state_block_table.ndim != 2
        or compressor_state_block_table.shape[1] < 1
    ):
        raise ValueError(
            "QSA compressor-state block table must contain one block per request"
        )
    if query_start_loc.ndim != 1 or query_start_loc.shape[0] < 2:
        raise ValueError("QSA query starts must contain a terminal offset")
    num_requests = query_start_loc.shape[0] - 1
    if compressor_state_block_table.shape[0] < num_requests:
        raise ValueError("QSA compressor-state block table has too few request rows")
    if rope_cache is not None:
        if (
            rope_cache.ndim != 4
            or rope_cache.shape[:3] != compressor_state_cache.shape[:3]
            or rope_cache.shape[3] != 3
            or rope_cache.dtype != torch.int64
        ):
            raise ValueError("QSA packed position view has an invalid shape or dtype")
        if rope_cache.device != raw_keys.device:
            raise ValueError("QSA compression tensors must share one CPU device")
        if rope_cache.stride(3) != 1:
            raise ValueError("QSA compression row dimensions must be contiguous")
    tensors = (
        raw_positions,
        compressor_state_cache,
        compressor_state_block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
    )
    if any(tensor.device != raw_keys.device for tensor in tensors):
        raise ValueError("QSA compression tensors must share one CPU device")
    if rows and (
        not all(compressor_state_cache.shape)
        or not all(compressor_state_block_table.shape)
    ):
        raise ValueError("QSA compressor-state cache and block table must be nonempty")
    if (
        raw_keys.stride(2) != 1
        or compressor_state_cache.stride(3) != 1
        or compressor_state_block_table.stride(1) != 1
        or token_to_req.ndim != 1
        or token_to_req.stride(0) != 1
        or query_start_loc.stride(0) != 1
        or logical_positions.stride(0) != 1
        or compressed_slots.stride(0) != 1
    ):
        raise ValueError("QSA compression row dimensions must be contiguous")
    pooled = torch.empty_like(raw_keys)
    first_positions = torch.empty((rows, 3), dtype=torch.int64, device=raw_keys.device)
    if not rows:
        return pooled, first_positions
    if rope_cache is None:
        rope_cache = compressor_state_cache
        load_rope_positions = False
    else:
        load_rope_positions = True
    _compress_qsa_groups_kernel[(rows,)](
        raw_keys,
        raw_positions,
        compressor_state_cache,
        rope_cache,
        compressor_state_block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        pooled,
        first_positions,
        raw_keys.stride(0),
        raw_keys.stride(2),
        raw_positions.stride(0),
        raw_positions.stride(2),
        compressor_state_cache.stride(0),
        compressor_state_cache.stride(1),
        compressor_state_cache.stride(3),
        rope_cache.stride(0),
        rope_cache.stride(1),
        rope_cache.stride(3),
        compressor_state_block_table.stride(0),
        pooled.stride(0),
        pooled.stride(2),
        first_positions.stride(0),
        first_positions.stride(1),
        rows,
        compressor_state_cache.shape[0],
        num_requests,
        COMPRESSOR_STATE_SIZE=compressor_state_cache.shape[1],
        COMPRESS_RATIO=compress_ratio,
        HEAD_DIM=raw_keys.shape[2],
        BLOCK_D=triton.next_power_of_2(raw_keys.shape[2]),
        LOAD_ROPE_POSITIONS=load_rope_positions,
        num_cpu_threads=_triton_cpu_threads(rows, rows * raw_keys.shape[2]),
    )
    return pooled, first_positions


__all__ = [
    "expand_qsa_block_indices",
    "qsa_compress_groups_with_ratio",
    "qsa_mqa_paged",
    "qsa_select_paged_blocks",
    "qsa_select_paged_tokens",
    "qsa_sparse_paged_attention",
    "qsa_store_cache_rows",
]
