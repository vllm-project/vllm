# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels for the Qwen4Exp weight-free QSA path."""

from __future__ import annotations

import functools
import math
from types import ModuleType

import torch

from vllm import _custom_ops as ops
from vllm._aiter_ops import rocm_aiter_ops
from vllm.platforms import current_platform
from vllm.platforms.rocm import get_cdna_version
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.platform_utils import num_compute_units

_LOGITS_WORKSPACE_BYTES = 128 * 1024 * 1024
_TOPK_WORKSPACE_BYTES = 1024 * 1024
# CDNA version -> (max rows, BLOCK_N, warps) for scoring single-row decode
# row by row. Up to max rows this beats the tiled kernel; measured with the
# 168-page decode table on MI300X and MI325X (CDNA3) and MI355X (CDNA4).
_ROWS_KERNEL_PROFILES = {3: (32, 32, 4), 4: (128, 128, 2)}


# FP8 K/V sparse attention on 128-CU CDNA4 (MI350P): (programs below, block_n,
# splits, warps) by programs before splitting. Entries without a profile keep
# the CDNA4 rule. Just above 512 programs one split is slower than the CDNA4
# rule, and up to 768 slower than two splits.
_FP8_FEW_CUS_PROFILES = (
    (16,),
    (24, 128, 16, 2),
    (32, 32, 16, 4),
    (48, 64, 16, 1),
    (64, 32, 16, 2),
    (96, 64, 8, 1),
    (128, 32, 8, 2),
    (192, 32, 8, 1),
    (256, 32, 4, 2),
    (384, 32, 4, 1),
    (513, 128, 1, 1),
    (640,),
    (769, 128, 2, 1),
    (math.inf, 128, 1, 1),
)


def _fp8_few_cus_profile(
    base_programs: int, cdna_version: int
) -> tuple[int, ...] | None:
    """(block_n, splits, warps) for FP8 dots on 128-CU CDNA4, else None."""
    if cdna_version != 4 or num_compute_units() > 128:
        return None
    profile = next(p for limit, *p in _FP8_FEW_CUS_PROFILES if base_programs < limit)
    return tuple(profile) or None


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
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    UPCAST_FP8: tl.constexpr,
) -> None:
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_valid = rows < num_rows
    requests = tl.load(token_to_req_ptr + rows, mask=row_valid, other=-1)
    request_valid = row_valid & (requests >= 0) & (requests < num_requests)
    safe_requests = tl.minimum(tl.maximum(requests, 0), num_requests - 1)
    query_positions = tl.load(query_positions_ptr + rows, mask=row_valid, other=0)
    sequence_lengths = tl.load(
        sequence_lengths_ptr + safe_requests,
        mask=request_valid,
        other=0,
    )
    visible = tl.minimum(
        (query_positions + 1) // COMPRESS_RATIO,
        sequence_lengths // COMPRESS_RATIO,
    )
    if tl.program_id(1) == 0:
        tl.store(visible_blocks_ptr + rows, visible, mask=row_valid)
    if tl.program_id(1) * BLOCK_N >= tl.max(tl.where(row_valid, visible, 0), axis=0):
        return
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    dims = tl.arange(0, BLOCK_D)
    logical_page = columns // PAGE_SIZE
    page_offset = columns % PAGE_SIZE
    column_valid = (columns < num_columns) & (logical_page < PAGE_TABLE_WIDTH)
    safe_logical_page = tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1)
    score = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    valid = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int1)

    # Rows are request-major; a block spanning requests scores each with its keys.
    request = tl.min(tl.where(request_valid, safe_requests, num_requests), axis=0)
    while request < num_requests:
        in_request = request_valid & (safe_requests == request)
        request_visible = tl.max(tl.where(in_request, visible, 0), axis=0)
        if tl.program_id(1) * BLOCK_N < request_visible:
            physical_page = tl.load(
                page_table_ptr
                + request * stride_table_req
                + safe_logical_page * stride_table_page,
                mask=column_valid,
                other=-1,
            )
            key_valid = (
                column_valid & (physical_page >= 0) & (physical_page < num_pages)
            )
            # physical_page * block stride can overflow int32 for large caches.
            safe_physical_page = tl.maximum(physical_page, 0).to(tl.int64)
            keys = tl.load(
                k_cache_ptr
                + safe_physical_page[:, None] * stride_cache_block
                + page_offset[:, None] * stride_cache_token
                + dims[None, :] * stride_cache_dim,
                mask=key_valid[:, None] & (dims[None, :] < HEAD_DIM),
                other=0.0,
            )
            keys = tl.trans(keys)
            if UPCAST_FP8:
                keys = keys.to(tl.bfloat16)
            else:
                keys = keys.to(q_ptr.dtype.element_ty)
            request_score = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for head in tl.static_range(0, NUM_HEADS):
                query = tl.load(
                    q_ptr
                    + rows[:, None] * stride_q_row
                    + head * stride_q_head
                    + dims[None, :] * stride_q_dim,
                    mask=in_request[:, None] & (dims[None, :] < HEAD_DIM),
                    other=0.0,
                )
                if UPCAST_FP8:
                    query = query.to(tl.bfloat16)
                dot = tl.dot(query, keys, out_dtype=tl.float32)
                request_score += tl.maximum(dot, 0.0)
            request_valid_2d = (
                in_request[:, None]
                & key_valid[None, :]
                & (columns[None, :] < visible[:, None])
            )
            score = tl.where(request_valid_2d, request_score, score)
            valid |= request_valid_2d
        request = tl.min(
            tl.where(
                request_valid & (safe_requests > request), safe_requests, num_requests
            ),
            axis=0,
        )

    score /= score_divisor
    tl.store(
        logits_ptr + rows[:, None] * stride_logits_row + columns[None, :],
        tl.where(valid, score, -float("inf")),
        mask=row_valid[:, None] & (columns[None, :] < num_columns),
    )


@triton.jit
def _qsa_mqa_paged_rows_kernel(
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
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    dims = tl.arange(0, BLOCK_D)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_position = tl.load(query_positions_ptr + row)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=(request >= 0) & (request < num_requests),
        other=0,
    )
    visible = tl.minimum(
        (query_position + 1) // COMPRESS_RATIO,
        sequence_length // COMPRESS_RATIO,
    )
    if tl.program_id(1) == 0:
        tl.store(visible_blocks_ptr + row, visible)
    if tl.program_id(1) * BLOCK_N >= visible:
        return
    logical_page = columns // PAGE_SIZE
    page_offset = columns % PAGE_SIZE
    valid = (
        (columns < num_columns)
        & (columns < visible)
        & (request >= 0)
        & (request < num_requests)
        & (logical_page < PAGE_TABLE_WIDTH)
    )
    safe_logical_page = tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1)
    physical_page = tl.load(
        page_table_ptr
        + safe_request * stride_table_req
        + safe_logical_page * stride_table_page,
        mask=valid,
        other=-1,
    )
    valid &= (physical_page >= 0) & (physical_page < num_pages)
    # physical_page * block stride can overflow int32 for large caches.
    safe_physical_page = tl.maximum(physical_page, 0).to(tl.int64)
    score = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for head in tl.static_range(0, NUM_HEADS):
        query = tl.load(
            q_ptr + row * stride_q_row + head * stride_q_head + dims * stride_q_dim,
            mask=dims < HEAD_DIM,
            other=0.0,
        ).to(tl.float32)
        keys = tl.load(
            k_cache_ptr
            + safe_physical_page[:, None] * stride_cache_block
            + page_offset[:, None] * stride_cache_token
            + dims[None, :] * stride_cache_dim,
            mask=valid[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        dot = tl.sum(keys * query[None, :], axis=1)
        score += tl.maximum(dot, 0.0)

    score /= score_divisor
    tl.store(
        logits_ptr + row * stride_logits_row + columns,
        tl.where(valid, score, -float("inf")),
        mask=columns < num_columns,
    )


# Counts and slice offsets follow the batch; one variant serves every shape.
@triton.jit(
    do_not_specialize=["rows", "num_requests"],
    do_not_specialize_on_alignment=[
        "block_indices_ptr",
        "query_positions_ptr",
        "token_to_req_ptr",
        "output_ptr",
    ],
)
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
    TOKEN_TOPK: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    columns = tl.program_id(1) * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
    query_position = tl.load(query_positions_ptr + row)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=(request >= 0) & (request < num_requests),
        other=0,
    )
    complete_blocks = tl.minimum(
        tl.minimum(
            (query_position + 1) // COMPRESS_RATIO,
            sequence_length // COMPRESS_RATIO,
        ),
        BLOCK_TOPK,
    )
    expanded_count = complete_blocks * COMPRESS_RATIO
    tail_start = ((query_position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_count = (query_position + 1) - tail_start

    is_expanded = columns < expanded_count
    block_rank = columns // COMPRESS_RATIO
    offset = columns % COMPRESS_RATIO
    safe_rank = tl.minimum(block_rank, BLOCK_TOPK - 1)
    block = tl.load(
        block_indices_ptr + row * stride_blocks_row + safe_rank * stride_blocks_column,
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
        & (is_expanded | is_tail)
        & (token >= 0)
        & (token < sequence_length)
    )
    tl.store(
        output_ptr + row * stride_output_row + columns * stride_output_column,
        tl.where(valid, token, -1),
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
    IS_FP8: tl.constexpr,
    FP8_QK_DOTS: tl.constexpr,
    FP8_PV_DOTS: tl.constexpr,
    P_SCALE: tl.constexpr,
    SCAN_BLOCK: tl.constexpr = 256,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    # Dynamic bounds avoid padded main-loop iterations for uneven splits.
    split_tile_start = split_id * NUM_TILES // NUM_SPLITS
    split_tile_end = (split_id + 1) * NUM_TILES // NUM_SPLITS
    # Avoid loading padding rows at positions < topk
    split_start = split_tile_start * BLOCK_N
    split_end = tl.minimum(split_tile_end * BLOCK_N, TOPK)
    row_end = 0
    scan_start = split_end
    while (row_end == 0) & (scan_start > split_start):
        scan_start = tl.maximum(scan_start - SCAN_BLOCK, split_start)
        scan_columns = scan_start + tl.arange(0, SCAN_BLOCK)
        scan_tokens = tl.load(
            indices_ptr + row * stride_indices_row + scan_columns,
            mask=scan_columns < split_end,
            other=-1,
        )
        row_end = tl.max(tl.where(scan_tokens >= 0, scan_columns + 1, 0), axis=0)
    split_tile_end = tl.minimum(split_tile_end, tl.cdiv(row_end, BLOCK_N))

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
    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634
    fp8_dtype: tl.constexpr = k_cache_ptr.dtype.element_ty
    if FP8_QK_DOTS:
        # e4m3 keeps 3 mantissa bits, so split each query row into hi + lo
        # parts: 4 + 4 significant bits hold a BF16 value's 8 almost exactly.
        query_f32 = query.to(tl.float32)
        query_amax = tl.maximum(tl.max(tl.abs(query_f32), axis=1), 1.0e-30)
        # The scale must be a power of two: any other scale fills the fp32
        # mantissa, and hi + lo keeps only 8 of its bits. 2^ceil(log2 amax)
        # / 2^7 puts the row max in (64, 128], below both e4m3 maxima (240
        # fnuz, 448 fn) even if log2 rounds the wrong way.
        query_scale = tl.math.exp2(tl.math.ceil(tl.math.log2(query_amax)) - 7.0)
        query_f32 = query_f32 / query_scale[:, None]
        query = query_f32.to(fp8_dtype)
        query_lo = (query_f32 - query.to(tl.float32)).to(fp8_dtype)
        score_scale = query_scale * softmax_scale_log2

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    for tile in range(split_tile_start, split_tile_end):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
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
        # physical_page * block stride can overflow int32 for large caches.
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        keys = tl.load(
            k_cache_ptr
            + safe_page[None, :] * stride_k_block
            + page_offset[None, :] * stride_k_token
            + kv_head * stride_k_head
            + dim_offsets[:, None],
            mask=valid[None, :],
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
        if IS_FP8 and not FP8_QK_DOTS:
            # e4m3 -> Q dtype is exact; keep the QK dot in Q's dtype (an fp8
            # QK dot measured slower and less accurate on the NVIDIA port).
            keys = keys.to(query.dtype)
        if IS_FP8 and not FP8_PV_DOTS:
            # Dequant V to fp16 for the PV dot: P <= 1 (online softmax) so
            # fp16 has the range, its wider mantissa is more accurate, and
            # the fp8->fp16 upcast with an fp16 PV dot is faster.
            values = values.to(tl.float16)
        scores = tl.dot(query, keys)
        if FP8_QK_DOTS:
            scores = tl.dot(query_lo, keys, acc=scores)
            scores *= score_scale[:, None]
        else:
            # Scaling scores avoids re-quantizing a scaled query to BF16.
            scores *= softmax_scale_log2
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        if FP8_PV_DOTS:
            # The same hi + lo split for P; P_SCALE keeps small P and the lo
            # part out of the e4m3 subnormals and is divided out after the loop.
            p_scaled = probabilities * P_SCALE
            p_hi = p_scaled.to(fp8_dtype)
            p_lo = (p_scaled - p_hi.to(tl.float32)).to(fp8_dtype)
            accumulator = tl.dot(p_hi, values, acc=accumulator * alpha[:, None])
            accumulator = tl.dot(p_lo, values, acc=accumulator)
        else:
            accumulator = tl.dot(
                probabilities.to(values.dtype),
                values,
                acc=accumulator * alpha[:, None],
            )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    if FP8_PV_DOTS:
        accumulator = accumulator * (1.0 / P_SCALE)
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
        tl.store(
            partial_output_ptr
            + (
                (split_id * num_rows + row) * NUM_QUERY_HEADS
                + first_head
                + head_offsets[:, None]
            )
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr
            + (split_id * num_rows + row) * NUM_QUERY_HEADS
            + first_head
            + head_offsets,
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
    row = tl.program_id(0)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    lse = tl.load(
        partial_lse_ptr + (split_offsets * num_rows + row) * NUM_QUERY_HEADS + head,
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
        + ((split_offsets[:, None] * num_rows + row) * NUM_QUERY_HEADS + head)
        * HEAD_DIM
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
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    slot = tl.load(slots_ptr + row)
    valid = (row < num_rows) & (slot >= 0) & (slot < num_blocks * PAGE_SIZE)
    block = tl.maximum(slot, 0) // PAGE_SIZE
    token = tl.maximum(slot, 0) % PAGE_SIZE
    values = tl.load(
        rows_ptr + row * stride_rows_row + dims * stride_rows_dim,
        mask=valid & (dims < WIDTH),
        other=0,
    )
    tl.store(
        cache_ptr
        + block * stride_cache_block
        + token * stride_cache_token
        + dims * stride_cache_dim,
        values,
        mask=valid & (dims < WIDTH),
    )


@triton.jit
def _compress_qsa_groups_kernel(
    raw_keys_ptr,  # this step's raw key rows, straight from activations
    raw_positions_ptr,  # this step's per-token positions
    compressor_state_cache_ptr,  # per-request ring of previous raw keys
    rope_cache_ptr,  # packed RoPE position tail of the ring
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
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    request = tl.load(token_to_req_ptr + row)
    end_position = tl.load(logical_positions_ptr + row)
    compressed_slot = tl.load(compressed_slots_ptr + row)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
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
    valid_compressor_state_block = (compressor_state_block > 0) & (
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

    # A group can span the compressor-state ring (older members) and this
    # step's raw rows (members at positions >= chunk_start_position).
    for group_offset in tl.range(0, COMPRESS_RATIO):
        position = end_position - (COMPRESS_RATIO - 1 - group_offset)
        use_raw = position >= chunk_start_position
        raw_row = query_row_start + position - chunk_start_position
        raw_values = tl.load(
            raw_keys_ptr + raw_row * stride_raw_row + dims * stride_raw_dim,
            mask=valid_row
            & use_raw
            & (raw_row >= query_row_start)
            & (raw_row < query_row_end)
            & (raw_row < num_rows)
            & (dims < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        compressor_state_values = tl.load(
            compressor_state_cache_ptr
            + tl.maximum(compressor_state_block, 0).to(tl.int64)
            * stride_compressor_state_block
            + (position % COMPRESSOR_STATE_SIZE) * stride_compressor_state_token
            + dims * stride_compressor_state_dim,
            mask=valid_row
            & ~use_raw
            & valid_compressor_state_block
            & (dims < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        accumulator += tl.where(use_raw, raw_values, compressor_state_values)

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
        raw_position_values = tl.load(
            raw_positions_ptr
            + raw_first_row * stride_raw_positions_row
            + position_dims * stride_raw_positions_dim,
            mask=valid_row
            & first_from_raw
            & (raw_first_row >= query_row_start)
            & (raw_first_row < query_row_end)
            & (raw_first_row < num_rows)
            & (position_dims < 3),
            other=0,
        )
        compressor_state_position_values = tl.load(
            rope_cache_ptr
            + tl.maximum(compressor_state_block, 0).to(tl.int64) * stride_rope_block
            + (first_position % COMPRESSOR_STATE_SIZE) * stride_rope_token
            + position_dims * stride_rope_dim,
            mask=valid_row
            & ~first_from_raw
            & valid_compressor_state_block
            & (position_dims < 3),
            other=0,
        )
        position_values = tl.where(
            first_from_raw,
            raw_position_values,
            compressor_state_position_values,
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


def _validate_mqa(q: torch.Tensor) -> None:
    if q.ndim != 3 or q.shape[1] <= 0 or q.shape[2] <= 0:
        raise ValueError("QSA query must be [rows, heads, head_dim]")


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
    single_row_decode: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute QSA scores directly from a paged compressed-key cache.

    `single_row_decode` marks a batch of decode requests with one query row
    each and no prefill. Small ones are scored row by row on CDNA3 and CDNA4.

    Returns:
        `logits` `[rows, columns]` fp32 and `visible_blocks` `[rows]` int32.
        Logits at or past `visible_blocks[row]` are undefined; read only
        `[0, visible_blocks[row])`.

    """
    _validate_mqa(q)
    if not q.is_cuda or not HAS_TRITON:
        raise RuntimeError("paged QSA scoring requires a GPU and Triton")
    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError("QSA cache must be [pages, page_size, 1, head_dim]")
    if k_cache.shape[3] != q.shape[2]:
        raise ValueError("QSA query and cache dimensions must match")
    if torch.float32 in (q.dtype, k_cache.dtype):
        raise ValueError("QSA paged scoring takes bf16, fp16 or fp8 inputs")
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
    score_divisor = math.sqrt(q.shape[2]) if score_scale is None else score_scale
    if score_divisor <= 0:
        raise ValueError("QSA score scale must be positive")

    capacity = page_table.shape[1] * k_cache.shape[1]
    columns = capacity if num_columns is None else num_columns
    if columns < 0:
        raise ValueError("QSA score width must be non-negative")
    logits = torch.empty((q.shape[0], columns), dtype=torch.float32, device=q.device)
    visible_blocks = torch.empty(q.shape[0], dtype=torch.int32, device=q.device)
    if not q.shape[0] or not columns:
        return logits, visible_blocks
    rows_profile = (
        _ROWS_KERNEL_PROFILES.get(get_cdna_version()) if single_row_decode else None
    )
    if rows_profile is not None and q.shape[0] <= rows_profile[0]:
        # Rows from different requests share no keys, so a 16-row tl.dot tile is
        # mostly padding.
        _, block_n, rows_warps = rows_profile
        _qsa_mqa_paged_rows_kernel[(q.shape[0], triton.cdiv(columns, block_n))](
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
            columns,
            k_cache.shape[0],
            page_table.shape[0],
            float(score_divisor),
            PAGE_SIZE=k_cache.shape[1],
            PAGE_TABLE_WIDTH=page_table.shape[1],
            NUM_HEADS=q.shape[1],
            HEAD_DIM=q.shape[2],
            BLOCK_N=block_n,
            BLOCK_D=triton.next_power_of_2(q.shape[2]),
            COMPRESS_RATIO=compress_ratio,
            num_warps=rows_warps,
        )
        return logits, visible_blocks
    block_m, block_n = 16, 64
    grid = (triton.cdiv(q.shape[0], block_m), triton.cdiv(columns, block_n))
    _qsa_mqa_paged_kernel[grid](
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
        float(score_divisor),
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=page_table.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=triton.next_power_of_2(q.shape[2]),
        COMPRESS_RATIO=compress_ratio,
        UPCAST_FP8=(
            q.dtype == current_platform.fp8_dtype() and get_cdna_version() != 3
        ),
        num_warps=4,
    )
    return logits, visible_blocks


def expand_qsa_block_indices_cuda(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_to_req: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Expand compressed blocks and compact the causal tail of the open group."""
    if not block_indices.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA index expansion requires a GPU and Triton")
    if token_topk % compress_ratio:
        raise ValueError("QSA token top-k must be divisible by compression ratio")
    block_topk = token_topk // compress_ratio
    output_width = token_topk + compress_ratio - 1
    if block_indices.shape != (query_positions.numel(), block_topk):
        raise ValueError("QSA compressed top-k has an invalid shape")
    if token_to_req.shape != query_positions.shape:
        raise ValueError("QSA request mapping must match query positions")
    if sequence_lengths.ndim != 1 or not sequence_lengths.shape[0]:
        raise ValueError("QSA request sequence lengths must be nonempty")
    if out is None:
        out = torch.empty(
            (block_indices.shape[0], output_width),
            dtype=torch.int32,
            device=block_indices.device,
        )
    elif out.shape != (block_indices.shape[0], output_width):
        raise ValueError("QSA expansion output has an invalid shape")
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
        TOKEN_TOPK=token_topk,
        OUTPUT_WIDTH=output_width,
        COLUMN_BLOCK=column_block,
        num_warps=4,
    )
    return out


_unit_scales: dict[tuple, torch.Tensor] = {}

# AITER's FlyDSL scorer takes calls of more than this many rows (as in AITER's
# own dispatch) and addresses each buffer with signed 32-bit byte offsets (the
# logits of a call stay under _LOGITS_WORKSPACE_BYTES).
_FLYDSL_SCORES_MIN_ROWS = 256
_FLYDSL_SCORES_MAX_BYTES = 2**31 - 1


@functools.cache
def _flydsl_scorer() -> ModuleType | None:
    """AITER's FlyDSL QSA scorer layout module on gfx950, else None."""
    if get_cdna_version() != 4:
        return None
    try:
        from aiter.ops.flydsl.kernels.mqa_logits import qsa_flydsl_layout
    except ImportError:
        return None
    return qsa_flydsl_layout


def _flydsl_layout(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    compress_ratio: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """`k_cache` and `page_table` in the FlyDSL scorer's 16-row page layout.

    The scorer hard-codes 16 compressed rows per page; a page with a multiple
    of 16 rows is read as that many 16-row pages. It addresses the cache with
    signed 32-bit byte offsets from its base. A cache that is not one
    contiguous tensor within that range, such as a view into the shared KV
    buffer, is first copied: the pages `page_table` names, in its order.
    Returns None when the scorer is unavailable or cannot serve these
    operands.
    """
    scorer = _flydsl_scorer()
    if scorer is None or not (
        q.dtype == k_cache.dtype == torch.bfloat16
        and q.shape[1:] == (scorer.Q_HEADS, scorer.HDIMS)
        and q.is_contiguous()
        and k_cache.shape[2:] == (1, scorer.HDIMS)
        and k_cache.shape[1] % scorer.PAGE_SIZE == 0
        and compress_ratio == scorer.COMPRESS_RATIO
        and page_table.dtype == torch.int32
    ):
        return None
    page_bytes = math.prod(k_cache.shape[1:]) * k_cache.element_size()
    if not (
        k_cache.is_contiguous()
        and k_cache.shape[0] * page_bytes <= _FLYDSL_SCORES_MAX_BYTES
    ):
        if page_table.numel() * page_bytes > _FLYDSL_SCORES_MAX_BYTES:
            return None
        # Entries the Triton kernel would skip (negative or past the cache)
        # become -1, which the scorer skips too.
        valid = (page_table >= 0) & (page_table < k_cache.shape[0])
        k_cache = k_cache.index_select(
            0, page_table.clamp(0, k_cache.shape[0] - 1).flatten()
        )
        page_table = torch.where(
            valid,
            torch.arange(
                page_table.numel(), dtype=torch.int32, device=page_table.device
            ).view(page_table.shape),
            -1,
        )
    sub_pages = k_cache.shape[1] // scorer.PAGE_SIZE
    sub_page_table = (
        page_table.unsqueeze(-1) * sub_pages
        + torch.arange(sub_pages, dtype=torch.int32, device=page_table.device)
    ).flatten(1)
    return (
        k_cache.view(-1, scorer.PAGE_SIZE, 1, k_cache.shape[3]),
        sub_page_table,
    )


def _unit_scale_plane(k_cache: torch.Tensor) -> torch.Tensor:
    """FP32 ones [pages, page_size, 1]: the scale plane of an unscaled FP8 cache."""
    key = (k_cache.device, tuple(k_cache.shape[:3]))
    scale = _unit_scales.get(key)
    if scale is None:
        scale = _unit_scales[key] = torch.ones(
            k_cache.shape[:3], dtype=torch.float32, device=k_cache.device
        )
    return scale


def _use_aiter_mqa(
    q: torch.Tensor, k_cache: torch.Tensor, page_table: torch.Tensor
) -> bool:
    """Whether AITER's QSA scorer takes this call (ROCm, bf16 keys of Q's dtype
    or E4M3FN keys and Q, contiguous rows, AITER enabled and installed).
    An FP8 cache's unit scale plane is made eagerly: a graph capture that would
    allocate it scores with the Triton kernel."""
    if (
        k_cache.dtype != torch.bfloat16
        and (k_cache.device, tuple(k_cache.shape[:3])) not in _unit_scales
        and torch.cuda.is_current_stream_capturing()
    ):
        return False
    if not (
        current_platform.is_rocm()
        and rocm_aiter_ops.is_enabled()
        and q.dtype == k_cache.dtype
        and q.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and q.stride(2) == 1
        and k_cache.stride(3) == 1
        and page_table.stride(1) == 1
    ):
        return False
    try:
        import aiter.ops.qsa  # noqa: F401
    except ImportError:
        return False
    return True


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
    single_row_decode: bool = False,
    max_seq_len: int | None = None,
    has_prefill: bool = False,
) -> torch.Tensor:
    """Score, select, and expand QSA indices without host synchronization.

    `max_seq_len` bounds the scored columns to the batch's longest sequence;
    without it every column of `page_table` is scored. `has_prefill` marks a
    batch with prefill rows: AITER scores its calls of more than 256 rows
    with its FlyDSL kernel when that takes them.
    """
    rows = q.shape[0]
    output_width = token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=q.device)
    if out.shape != (rows, output_width):
        raise ValueError("QSA selection output has an invalid shape")
    if not rows:
        return out

    columns = page_table.shape[1] * k_cache.shape[1]
    if max_seq_len is not None:
        columns = min(columns, -(-max_seq_len // compress_ratio))
    block_topk = token_topk // compress_ratio
    rows_per_chunk = max(1, _LOGITS_WORKSPACE_BYTES // max(columns * 4, 1))
    chunk_rows = min(rows, rows_per_chunk)
    blocks_buffer = torch.empty(
        (chunk_rows, block_topk), dtype=torch.int32, device=q.device
    )
    topk_workspace = torch.empty(
        (_TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=q.device
    )
    use_aiter = _use_aiter_mqa(q, k_cache, page_table)
    flydsl_layout = None
    if use_aiter and has_prefill and columns and chunk_rows > _FLYDSL_SCORES_MIN_ROWS:
        # Built once; a non-contiguous cache is gathered into a copy here, so
        # only the pages the scored columns can reach are taken.
        pages = -(-columns // k_cache.shape[1])
        flydsl_layout = _flydsl_layout(
            q, k_cache, page_table[:, :pages], compress_ratio
        )
    for row_start in range(0, rows, rows_per_chunk):
        row_end = min(row_start + rows_per_chunk, rows)
        row_slice = slice(row_start, row_end)
        if use_aiter:
            from aiter.ops.qsa import qsa_paged_mqa_logits

            # Same scores and visible counts; MFMA kernels that read a request's
            # keys once per call (stacked heads for <= 256 rows). FP8 keys take
            # a unit scale plane and Q in bf16 (both exact).
            fp8 = k_cache.dtype not in (torch.bfloat16, torch.float16)
            scored_cache, scored_table = k_cache, page_table
            flydsl = (
                flydsl_layout is not None
                and row_end - row_start > _FLYDSL_SCORES_MIN_ROWS
            )
            if flydsl:
                assert flydsl_layout is not None
                scored_cache, scored_table = flydsl_layout
            logits, visible_blocks = qsa_paged_mqa_logits(
                q[row_slice].to(torch.bfloat16) if fp8 else q[row_slice],
                scored_cache,
                scored_table,
                token_to_req[row_slice],
                query_positions[row_slice],
                sequence_lengths,
                compress_ratio,
                max_columns=columns,
                stacked_decode=True,
                compressed_k_scale=_unit_scale_plane(k_cache) if fp8 else None,
                allow_flydsl=flydsl,
            )
        else:
            logits, visible_blocks = qsa_mqa_paged(
                q[row_slice],
                k_cache,
                page_table,
                token_to_req[row_slice],
                query_positions[row_slice],
                sequence_lengths,
                compress_ratio,
                num_columns=columns,
                single_row_decode=single_row_decode,
            )
        blocks = blocks_buffer[: row_end - row_start]
        use_cooperative_topk = (
            current_platform.is_cuda()
            and blocks.shape[0] <= 32
            and logits.stride(0) % 4 == 0
            and current_platform.has_device_capability(90)
            and not current_platform.is_device_capability_family(120)
        )
        if use_cooperative_topk:
            torch.ops._C.cooperative_topk(
                logits,
                visible_blocks,
                blocks,
                topk_workspace,
                block_topk,
                columns,
            )
        elif current_platform.is_cuda():
            torch.ops._C.persistent_topk(
                logits,
                visible_blocks,
                blocks,
                topk_workspace,
                block_topk,
                columns,
            )
        else:
            ops.top_k_per_row_decode(
                logits,
                1,
                visible_blocks,
                blocks,
                blocks.shape[0],
                logits.stride(0),
                logits.stride(1),
                block_topk,
            )
        expand_qsa_block_indices_cuda(
            blocks,
            query_positions[row_slice],
            sequence_lengths,
            token_to_req[row_slice],
            compress_ratio,
            token_topk,
            out[row_slice],
        )
    return out


def _next_power_of_2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def _select_amd_qsa_sparse_config(
    num_rows: int,
    num_kv_heads: int,
    group_size: int,
    selection_width: int,
    kv_cache_dtype: torch.dtype,
    cdna_version: int | None,
    *,
    is_rocm: bool,
) -> tuple[int, int, int, int, int, int, bool, bool]:
    """Return `(block_m, block_n, num_tiles, num_splits, partial_warps,
    partial_stages, fp8_qk_dots, fp8_pv_dots)` for AMD QSA sparse attention."""
    is_fp8 = kv_cache_dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
    block_m = _next_power_of_2(group_size)
    base_programs = num_rows * num_kv_heads
    cdna_bf16 = cdna_version in (3, 4) and kv_cache_dtype == torch.bfloat16
    fp8_qk_dots = (
        cdna_version in (3, 4)
        and is_fp8
        and not (cdna_version == 3 and base_programs < 32 and block_m >= 16)
    )
    fp8_pv_dots = fp8_qk_dots and cdna_version == 4
    if cdna_bf16 or fp8_qk_dots:
        # tl.dot with fewer than 16 rows is slow on CDNA3/4; pad the head group.
        block_m = max(block_m, 16)
    small_profile_limit = 8 if block_m <= 8 else 4

    few_cus_profile = (
        _fp8_few_cus_profile(base_programs, cdna_version) if fp8_qk_dots else None
    )
    if few_cus_profile:
        block_n, target_splits, partial_warps = few_cus_profile
    elif fp8_qk_dots and base_programs < 32:
        block_n, partial_warps = 32, 4
        target_splits = 64 if base_programs <= small_profile_limit else 32
    elif fp8_qk_dots and cdna_version == 3:
        block_n, partial_warps = 64, 1
        target_splits = min(16, _next_power_of_2(-(-1024 // base_programs)))
    elif fp8_qk_dots and base_programs <= 128:
        block_n, partial_warps = 32, 2
        target_splits = _next_power_of_2(-(-1024 // base_programs))
    elif fp8_qk_dots:
        block_n, partial_warps = 64, 1
        target_splits = min(4, _next_power_of_2(-(-2048 // base_programs)))
    elif cdna_bf16 and base_programs >= 32:
        block_n = 16
        target_splits = min(16, _next_power_of_2(-(-2048 // base_programs)))
        partial_warps = 2 if base_programs <= 128 else 1
        if cdna_version == 4 and base_programs <= 128:
            target_splits = _next_power_of_2(-(-1024 // base_programs))
            partial_warps = 4
    elif base_programs <= small_profile_limit:
        block_n, target_splits, partial_warps = 16, 64, 4
    elif base_programs < 32:
        block_n, target_splits, partial_warps = 16, 32, 4
    elif base_programs <= 256:
        block_n, target_splits, partial_warps = 64, 8, 2
    elif base_programs <= 512:
        block_n, target_splits, partial_warps = 64, 4, 2
    else:
        block_n, target_splits, partial_warps = 64, 1, 2
        if cdna_version in (3, 4):
            partial_warps = 1
    partial_stages = 1 if is_rocm else 2
    num_tiles = (selection_width + block_n - 1) // block_n
    max_useful_splits = 1 << (num_tiles.bit_length() - 1)
    num_splits = min(max_useful_splits, target_splits)
    return (
        block_m,
        block_n,
        num_tiles,
        num_splits,
        partial_warps,
        partial_stages,
        fp8_qk_dots,
        fp8_pv_dots,
    )


def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run sparse GQA directly over paged bf16 or fp8 K/V caches."""
    if not q.is_cuda or not HAS_TRITON:
        raise RuntimeError("paged QSA sparse attention requires a GPU and Triton")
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
    assert head_dim >= 16 and (head_dim & (head_dim - 1)) == 0
    is_fp8 = k_cache.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
    assert q.dtype in (torch.bfloat16, torch.float16)
    assert k_cache.dtype == v_cache.dtype
    assert is_fp8 or k_cache.dtype == q.dtype, (
        "QSA sparse attention requires K/V in the query dtype or FP8-e4m3"
    )
    assert logical_indices.dtype == block_table.dtype == torch.int32
    assert token_to_req.dtype == torch.int32
    assert q.device == k_cache.device == v_cache.device
    assert q.device == logical_indices.device == block_table.device
    assert q.device == token_to_req.device
    assert q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
    assert logical_indices.stride(1) == block_table.stride(1) == 1
    assert token_to_req.stride(0) == 1
    if out is None:
        out = torch.empty_like(q)
    if out.shape != q.shape:
        raise ValueError("QSA sparse output must match its query")
    assert out.dtype == q.dtype and out.device == q.device
    assert out.stride(2) == 1
    if not q.shape[0]:
        return out

    group_size = q.shape[1] // k_cache.shape[2]
    cdna_version = get_cdna_version()
    (
        block_m,
        block_n,
        num_tiles,
        num_splits,
        partial_warps,
        partial_stages,
        fp8_qk_dots,
        fp8_pv_dots,
    ) = _select_amd_qsa_sparse_config(
        q.shape[0],
        k_cache.shape[2],
        group_size,
        logical_indices.shape[1],
        k_cache.dtype,
        cdna_version,
        is_rocm=current_platform.is_rocm(),
    )

    # Split=1 writes output directly and compiles out all workspace accesses.
    if num_splits == 1:
        partial_output = out
        partial_lse = out
    else:
        # FP32 partials preserve accuracy when merging independently normalized
        # splits.
        partial_output = torch.empty(
            (num_splits, *q.shape), dtype=torch.float32, device=q.device
        )
        partial_lse = torch.empty(
            (num_splits, q.shape[0], q.shape[1]),
            dtype=torch.float32,
            device=q.device,
        )

    partial_grid = (q.shape[0], k_cache.shape[2], num_splits)
    _qsa_sparse_paged_gqa_splitk_kernel[partial_grid](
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
        IS_FP8=is_fp8,
        FP8_QK_DOTS=fp8_qk_dots,
        FP8_PV_DOTS=fp8_pv_dots,
        # P <= 1: the largest power of two below both e4m3 maxima (240, 448).
        P_SCALE=128.0 if fp8_pv_dots else 1.0,
        num_warps=partial_warps,
        num_stages=partial_stages,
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
        num_warps=2,
        num_stages=1,
    )
    return out


def qsa_store_cache_rows(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    """Store fixed-width rows in a QSA cache without boolean indexing."""
    if not cache.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA cache stores require a GPU and Triton")
    if cache.ndim != 4 or cache.shape[2] != 1:
        raise ValueError("QSA cache must be [pages, page_size, 1, width]")
    if not all(cache.shape):
        raise ValueError("QSA cache dimensions must be nonzero")
    if rows.ndim == 3:
        if rows.shape[1] != 1:
            raise ValueError("QSA cache rows must have one head")
        rows = rows[:, 0]
    if rows.shape != (slot_mapping.numel(), cache.shape[3]):
        raise ValueError("QSA cache rows and slots have incompatible shapes")
    if not rows.shape[0]:
        return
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
        num_warps=4,
    )


def qsa_compress_groups_with_ratio(
    raw_keys: torch.Tensor,  # this step's raw key rows [rows, 1, head_size]
    raw_positions: torch.Tensor,  # this step's positions [rows, 1, 3] int64
    compressor_state_cache: torch.Tensor,
    compressor_state_block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    compress_ratio: int,
    rope_cache: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool completed groups from the compressor-state ring and raw token rows."""
    if not raw_keys.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA compression requires a GPU and Triton")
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
        # The ring is wider than one group so speculative rows cannot alias
        # onto the committed keys of the group still being collected.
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
    if rope_cache is not None and (
        rope_cache.ndim != 4
        or rope_cache.shape[:3] != compressor_state_cache.shape[:3]
        or rope_cache.shape[3] != 3
        or rope_cache.dtype != torch.int64
    ):
        raise ValueError("QSA packed position view has an invalid shape or dtype")
    if rows and (
        not all(compressor_state_cache.shape)
        or not all(compressor_state_block_table.shape)
    ):
        raise ValueError("QSA compressor-state cache and block table must be nonempty")
    pooled = torch.empty(
        (rows, 1, raw_keys.shape[2]),
        dtype=raw_keys.dtype,
        device=raw_keys.device,
    )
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
        LOAD_ROPE_POSITIONS=load_rope_positions,
        BLOCK_D=triton.next_power_of_2(raw_keys.shape[2]),
        num_warps=4,
    )
    return pooled, first_positions


def warmup_amd_qsa_mqa_paged(
    k_cache: torch.Tensor,
    block_table: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    compress_ratio: int,
) -> tuple[str, ...]:
    """Compile-only Triton warmup for AMD QSA paged MQA indexer kernels."""
    if not HAS_TRITON or k_cache.numel() == 0 or block_table.numel() == 0:
        return ()
    from vllm.model_executor.warmup.jit_warmup_triton_helper import (
        TritonWarmupTensor,
        triton_ptr_range,
    )

    q_dtype = k_cache.dtype
    if q_dtype == torch.float32:
        return ()
    cdna_version = get_cdna_version()
    k_ptr = TritonWarmupTensor(
        q_dtype,
        shape=tuple(k_cache.shape),
        strides=tuple(k_cache.stride()),
        ptr_range_bytes=triton_ptr_range(k_cache),
    )
    table_ptr = TritonWarmupTensor(
        block_table.dtype,
        shape=tuple(block_table.shape),
        strides=tuple(block_table.stride()),
        ptr_range_bytes=triton_ptr_range(block_table),
    )
    i32_ptr = TritonWarmupTensor(torch.int32, shape=(16,))
    i64_ptr = TritonWarmupTensor(torch.int64, shape=(16,))
    score_divisor = float(math.sqrt(head_dim))
    block_d = triton.next_power_of_2(head_dim)
    warmed: list[str] = []

    # Cover all Triton integer specialization classes (==1, non-div16, div16)
    # for runtime-varying `num_rows`, `num_columns`, and `num_requests`.
    req_classes = (1, 7, 16)
    col_classes = (1, 64, 65)
    for num_rows in (1, 7, 16):
        q_ptr = TritonWarmupTensor(q_dtype, shape=(num_rows, num_heads, head_dim))
        for columns in col_classes:
            logits_ptr = TritonWarmupTensor(torch.float32, shape=(num_rows, columns))
            for num_reqs in req_classes:
                _qsa_mqa_paged_kernel.warmup(
                    q_ptr,
                    k_ptr,
                    table_ptr,
                    i32_ptr,
                    i64_ptr,
                    i32_ptr,
                    i32_ptr,
                    logits_ptr,
                    num_heads * head_dim,
                    head_dim,
                    1,
                    k_cache.stride(0),
                    k_cache.stride(1),
                    k_cache.stride(3),
                    block_table.stride(0),
                    block_table.stride(1),
                    columns,
                    num_rows,
                    columns,
                    k_cache.shape[0],
                    num_reqs,
                    score_divisor,
                    PAGE_SIZE=k_cache.shape[1],
                    PAGE_TABLE_WIDTH=block_table.shape[1],
                    NUM_HEADS=num_heads,
                    HEAD_DIM=head_dim,
                    BLOCK_M=16,
                    BLOCK_N=64,
                    BLOCK_D=block_d,
                    COMPRESS_RATIO=compress_ratio,
                    UPCAST_FP8=(
                        q_dtype == current_platform.fp8_dtype() and cdna_version != 3
                    ),
                    num_warps=4,
                    grid=(1, 1),
                )
    warmed.append("mqa_tiled")

    rows_profile = _ROWS_KERNEL_PROFILES.get(cdna_version)
    if rows_profile is not None:
        _, rows_block_n, rows_warps = rows_profile
        q_ptr = TritonWarmupTensor(q_dtype, shape=(1, num_heads, head_dim))
        for columns in col_classes:
            logits_ptr = TritonWarmupTensor(torch.float32, shape=(1, columns))
            for num_reqs in req_classes:
                _qsa_mqa_paged_rows_kernel.warmup(
                    q_ptr,
                    k_ptr,
                    table_ptr,
                    i32_ptr,
                    i64_ptr,
                    i32_ptr,
                    i32_ptr,
                    logits_ptr,
                    num_heads * head_dim,
                    head_dim,
                    1,
                    k_cache.stride(0),
                    k_cache.stride(1),
                    k_cache.stride(3),
                    block_table.stride(0),
                    block_table.stride(1),
                    columns,
                    columns,
                    k_cache.shape[0],
                    num_reqs,
                    score_divisor,
                    PAGE_SIZE=k_cache.shape[1],
                    PAGE_TABLE_WIDTH=block_table.shape[1],
                    NUM_HEADS=num_heads,
                    HEAD_DIM=head_dim,
                    BLOCK_N=rows_block_n,
                    BLOCK_D=block_d,
                    COMPRESS_RATIO=compress_ratio,
                    num_warps=rows_warps,
                    grid=(1, 1),
                )
        warmed.append("mqa_rows")
    return tuple(warmed)


def warmup_amd_qsa_sparse_paged_attention(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    *,
    num_query_heads: int,
    token_topk: int,
    compress_ratio: int,
    query_dtype: torch.dtype,
    kv_cache_dtype: str,
) -> tuple[tuple[int, int, int], ...]:
    """Compile-only Triton warmup for AMD QSA sparse paged GQA split-K/merge."""
    if not HAS_TRITON or kv_cache.numel() == 0 or block_table.numel() == 0:
        return ()
    if query_dtype not in (torch.bfloat16, torch.float16):
        return ()
    from vllm.model_executor.warmup.jit_warmup_triton_helper import (
        TritonWarmupTensor,
        triton_ptr_range,
    )

    head_dim = kv_cache.shape[-1] // 2
    if head_dim < 16 or (head_dim & (head_dim - 1)) != 0:
        return ()
    key_cache, value_cache = kv_cache.transpose(1, 2).split(head_dim, dim=-1)
    if kv_cache_dtype in ("fp8", "fp8_e4m3"):
        fp8_dtype = current_platform.fp8_dtype()
        key_cache = key_cache.view(fp8_dtype)
        value_cache = value_cache.view(fp8_dtype)
    is_fp8 = key_cache.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
    if not is_fp8 and key_cache.dtype != query_dtype:
        return ()

    num_kv_heads = key_cache.shape[2]
    if num_query_heads % num_kv_heads != 0:
        return ()
    group_size = num_query_heads // num_kv_heads
    selection_width = token_topk + compress_ratio - 1
    cdna_version = get_cdna_version()
    is_rocm = current_platform.is_rocm()

    # Enumerate representative row counts across decode + prefill and group
    # reachable `num_rows` divisibility classes (==1, non-div16, div16) per
    # distinct kernel configuration so every live dispatch hits compiled cache.
    sample_rows = (
        1,
        2,
        4,
        7,
        8,
        15,
        16,
        24,
        31,
        32,
        48,
        63,
        64,
        96,
        127,
        128,
        192,
        255,
        256,
        384,
        511,
        512,
        513,
        768,
        769,
        1024,
        1025,
        2048,
        2049,
    )
    configs: dict[tuple[int, int, int, int, int, int, bool, bool], set[int]] = {}
    for rows in sample_rows:
        cfg = _select_amd_qsa_sparse_config(
            rows,
            num_kv_heads,
            group_size,
            selection_width,
            key_cache.dtype,
            cdna_version,
            is_rocm=is_rocm,
        )
        rep = 1 if rows == 1 else (16 if rows % 16 == 0 else 7)
        configs.setdefault(cfg, set()).add(rep)

    kv_range = triton_ptr_range(kv_cache)
    k_ptr = TritonWarmupTensor(
        key_cache.dtype,
        shape=tuple(key_cache.shape),
        strides=tuple(key_cache.stride()),
        ptr_range_bytes=kv_range,
    )
    v_ptr = TritonWarmupTensor(
        value_cache.dtype,
        shape=tuple(value_cache.shape),
        strides=tuple(value_cache.stride()),
        ptr_range_bytes=kv_range,
    )
    table_ptr = TritonWarmupTensor(
        block_table.dtype,
        shape=tuple(block_table.shape),
        strides=tuple(block_table.stride()),
        ptr_range_bytes=triton_ptr_range(block_table),
    )
    token_to_req_ptr = TritonWarmupTensor(torch.int32, shape=(16,))
    row_stride = num_query_heads * head_dim
    head_stride = head_dim

    warmed_merge: set[tuple[int, int]] = set()
    warmed: list[tuple[int, int, int]] = []
    for cfg, rep_set in sorted(configs.items()):
        (
            block_m,
            block_n,
            num_tiles,
            num_splits,
            partial_warps,
            partial_stages,
            fp8_qk_dots,
            fp8_pv_dots,
        ) = cfg
        for rep_rows in sorted(rep_set):
            q_ptr = TritonWarmupTensor(
                query_dtype, shape=(rep_rows, num_query_heads, head_dim)
            )
            out_ptr = TritonWarmupTensor(
                query_dtype, shape=(rep_rows, num_query_heads, head_dim)
            )
            idx_ptr = TritonWarmupTensor(torch.int32, shape=(rep_rows, selection_width))
            if num_splits == 1:
                partial_out_ptr = out_ptr
                partial_lse_ptr = out_ptr
            else:
                partial_out_ptr = TritonWarmupTensor(
                    torch.float32,
                    shape=(num_splits, rep_rows, num_query_heads, head_dim),
                )
                partial_lse_ptr = TritonWarmupTensor(
                    torch.float32,
                    shape=(num_splits, rep_rows, num_query_heads),
                )
            for num_reqs in (1, 7, 16):
                _qsa_sparse_paged_gqa_splitk_kernel.warmup(
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    idx_ptr,
                    table_ptr,
                    token_to_req_ptr,
                    partial_out_ptr,
                    partial_lse_ptr,
                    out_ptr,
                    row_stride,
                    head_stride,
                    key_cache.stride(0),
                    key_cache.stride(1),
                    key_cache.stride(2),
                    value_cache.stride(0),
                    value_cache.stride(1),
                    value_cache.stride(2),
                    selection_width,
                    block_table.stride(0),
                    row_stride,
                    head_stride,
                    rep_rows,
                    key_cache.shape[0],
                    num_reqs,
                    TOPK=selection_width,
                    PAGE_SIZE=key_cache.shape[1],
                    PAGE_TABLE_WIDTH=block_table.shape[1],
                    GROUP_SIZE=group_size,
                    HEAD_DIM=head_dim,
                    NUM_QUERY_HEADS=num_query_heads,
                    NUM_SPLITS=num_splits,
                    NUM_TILES=num_tiles,
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                    IS_FP8=is_fp8,
                    FP8_QK_DOTS=fp8_qk_dots,
                    FP8_PV_DOTS=fp8_pv_dots,
                    P_SCALE=128.0 if fp8_pv_dots else 1.0,
                    num_warps=partial_warps,
                    num_stages=partial_stages,
                    grid=(1, 1, 1),
                )
            if num_splits > 1 and (num_splits, rep_rows) not in warmed_merge:
                warmed_merge.add((num_splits, rep_rows))
                _qsa_merge_splitk_kernel.warmup(
                    partial_out_ptr,
                    partial_lse_ptr,
                    out_ptr,
                    row_stride,
                    head_stride,
                    rep_rows,
                    HEAD_DIM=head_dim,
                    NUM_QUERY_HEADS=num_query_heads,
                    NUM_SPLITS=num_splits,
                    BLOCK_SPLITS=triton.next_power_of_2(num_splits),
                    num_warps=2,
                    num_stages=1,
                    grid=(1, 1),
                )
        warmed.append((block_n, num_splits, partial_warps))
    return tuple(warmed)


__all__ = [
    "expand_qsa_block_indices_cuda",
    "qsa_compress_groups_with_ratio",
    "qsa_mqa_paged",
    "qsa_select_paged_tokens",
    "qsa_sparse_paged_attention",
    "qsa_store_cache_rows",
    "warmup_amd_qsa_mqa_paged",
    "warmup_amd_qsa_sparse_paged_attention",
]
