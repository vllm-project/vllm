# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QSA sparse attention for prefill steps with an FP8 KV cache on gfx950.

A small kernel turns each row's selection into the cache positions of its
blocks, once for all KV heads. The attention loop then loads K and V without
page lookups or masks. The attention math is that of
`_qsa_sparse_paged_gqa_splitk_kernel` with one split.
"""

from __future__ import annotations

import torch

from vllm.platforms.rocm import get_cdna_version
from vllm.triton_utils import tl, triton

# Steps with fewer rows keep the split-K kernel.
QSA_PREFILL_MIN_ROWS = 512
_BLOCK_N = 64


@triton.jit
def _qsa_block_positions_kernel(
    indices_ptr,
    token_to_req_ptr,
    block_table_ptr,
    positions_ptr,
    widths_ptr,
    stride_indices_row,
    stride_table_req,
    num_cache_blocks,
    page_stride,
    TOPK: tl.constexpr,
    RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    row_ptr = indices_ptr + row * stride_indices_row
    entries = tl.arange(0, BLOCK)
    # A selection is whole blocks, then the first tokens of the row's open
    # block, then -1. Every block starts at a multiple of RATIO columns.
    tokens = tl.load(row_ptr + entries * RATIO, mask=entries * RATIO < TOPK, other=-1)
    count = tl.sum((tokens >= 0).to(tl.int32), axis=0)
    last_columns = (count - 1) * RATIO + tl.arange(0, RATIO)
    last_tokens = tl.load(
        row_ptr + last_columns,
        mask=(last_columns >= 0) & (last_columns < TOPK),
        other=-1,
    )
    last_width = tl.sum((last_tokens >= 0).to(tl.int32), axis=0)
    tl.store(widths_ptr + row, tl.maximum((count - 1) * RATIO + last_width, 0))

    # Entries past the last block repeat the first one, so every position the
    # attention kernel loads is a written token.
    tokens = tl.where(tokens >= 0, tokens, tl.maximum(tl.load(row_ptr), 0))
    logical_page = tl.minimum(tokens // PAGE_SIZE, PAGE_TABLE_WIDTH - 1)
    request = tl.load(token_to_req_ptr + row)
    page = tl.load(block_table_ptr + request * stride_table_req + logical_page)
    page = tl.minimum(tl.maximum(page, 0), num_cache_blocks - 1)
    tl.store(
        positions_ptr + row * CAPACITY + entries,
        page * page_stride + tokens % PAGE_SIZE,
        mask=entries < CAPACITY,
    )


@triton.jit
def _qsa_prefill_gqa_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    positions_ptr,
    widths_ptr,
    output_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_head,
    stride_v_head,
    stride_output_row,
    stride_output_head,
    CAPACITY: tl.constexpr,
    RATIO: tl.constexpr,
    STRIDE_TOKEN: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    P_SCALE: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    width = tl.load(widths_ptr + row)
    head_offsets = tl.arange(0, BLOCK_M)
    head_mask = head_offsets < GROUP_SIZE
    heads = kv_head * GROUP_SIZE + head_offsets
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + heads[:, None] * stride_q_head
        + dim_offsets[None, :],
        mask=head_mask[:, None],
        other=0.0,
    )
    # Q as hi + lo e4m3 parts, see _qsa_sparse_paged_gqa_splitk_kernel.
    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634
    fp8_dtype: tl.constexpr = k_cache_ptr.dtype.element_ty
    query_f32 = query.to(tl.float32)
    query_amax = tl.maximum(tl.max(tl.abs(query_f32), axis=1), 1.0e-30)
    query_scale = tl.math.exp2(tl.math.ceil(tl.math.log2(query_amax)) - 7.0)
    query_f32 = query_f32 / query_scale[:, None]
    query_hi = query_f32.to(fp8_dtype)
    query_lo = (query_f32 - query_hi.to(tl.float32)).to(fp8_dtype)
    score_scale = query_scale * softmax_scale_log2
    keys_ptr = k_cache_ptr + kv_head * stride_k_head
    values_ptr = v_cache_ptr + kv_head * stride_v_head
    row_positions_ptr = positions_ptr + row * CAPACITY

    # Far below every score and far above the score of an unselected column,
    # whose probability is then 0 without a second mask.
    max_value = tl.full((BLOCK_M,), -1.0e10, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    for start in range(0, width, BLOCK_N):
        columns = start + column_offsets
        selected = columns < width
        # The rest of the open block may not be written yet and hold NaN:
        # unselected columns read their block's first token instead.
        positions = tl.load(row_positions_ptr + columns // RATIO) + tl.where(
            selected, column_offsets % RATIO, 0
        )
        # A position times the token stride can overflow int32.
        token_offsets = positions.to(tl.int64) * STRIDE_TOKEN
        keys = tl.load(keys_ptr + token_offsets[None, :] + dim_offsets[:, None])
        scores = tl.dot(query_hi, keys)
        scores = tl.dot(query_lo, keys, acc=scores)
        scores = tl.where(selected[None, :], scores * score_scale[:, None], -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.math.exp2(scores - next_max[:, None])
        # Loading V next to K, before the first dot, is about 14% slower on MI350P.
        values = tl.load(values_ptr + token_offsets[:, None] + dim_offsets[None, :])
        p_scaled = probabilities * P_SCALE
        p_hi = p_scaled.to(fp8_dtype)
        p_lo = (p_scaled - p_hi.to(tl.float32)).to(fp8_dtype)
        accumulator = tl.dot(p_hi, values, acc=accumulator * alpha[:, None])
        accumulator = tl.dot(p_lo, values, acc=accumulator)
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    accumulator = accumulator * (1.0 / P_SCALE)
    normalized_output = tl.where(
        (normalizer > 0)[:, None],
        accumulator / tl.maximum(normalizer[:, None], 1.0e-20),
        0.0,
    )
    tl.store(
        output_ptr
        + row * stride_output_row
        + heads[:, None] * stride_output_head
        + dim_offsets[None, :],
        normalized_output,
        mask=head_mask[:, None],
    )


def use_qsa_prefill_kernel(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    compress_ratio: int,
) -> bool:
    """Whether `qsa_prefill_attention` takes this call.

    Positions are int32 token counts from the start of the cache, so pages must
    be a whole number of tokens apart.
    """
    return (
        get_cdna_version() == 4
        and k_cache.dtype == torch.float8_e4m3fn
        and q.shape[0] >= QSA_PREFILL_MIN_ROWS
        and k_cache.shape[1] % compress_ratio == 0
        and _BLOCK_N % compress_ratio == 0
        and k_cache.stride() == v_cache.stride()
        and k_cache.stride(0) % k_cache.stride(1) == 0
        and k_cache.shape[0] * (k_cache.stride(0) // k_cache.stride(1)) < 2**31
    )


def qsa_prefill_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor,
    compress_ratio: int,
) -> torch.Tensor:
    """`qsa_sparse_paged_attention` for calls `use_qsa_prefill_kernel` accepts.

    `logical_indices` must have the layout of `expand_qsa_block_indices_cuda`,
    and the block table must hold the pages of all selected tokens.
    """
    rows, topk = logical_indices.shape
    group_size = q.shape[1] // k_cache.shape[2]
    tile_blocks = _BLOCK_N // compress_ratio
    row_blocks = triton.cdiv(topk, compress_ratio)
    capacity = triton.cdiv(row_blocks, tile_blocks) * tile_blocks
    positions = torch.empty((rows, capacity), dtype=torch.int32, device=q.device)
    widths = torch.empty(rows, dtype=torch.int32, device=q.device)
    _qsa_block_positions_kernel[(rows,)](
        logical_indices,
        token_to_req,
        block_table,
        positions,
        widths,
        logical_indices.stride(0),
        block_table.stride(0),
        k_cache.shape[0],
        k_cache.stride(0) // k_cache.stride(1),
        TOPK=topk,
        RATIO=compress_ratio,
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        CAPACITY=capacity,
        BLOCK=triton.next_power_of_2(capacity),
        num_warps=4,
        num_stages=1,
    )
    _qsa_prefill_gqa_kernel[(rows, k_cache.shape[2])](
        q,
        k_cache,
        v_cache,
        positions,
        widths,
        out,
        q.stride(0),
        q.stride(1),
        k_cache.stride(2),
        v_cache.stride(2),
        out.stride(0),
        out.stride(1),
        CAPACITY=capacity,
        RATIO=compress_ratio,
        STRIDE_TOKEN=k_cache.stride(1),
        GROUP_SIZE=group_size,
        HEAD_DIM=q.shape[2],
        # tl.dot with fewer than 16 rows is slow on gfx950.
        BLOCK_M=max(16, triton.next_power_of_2(group_size)),
        BLOCK_N=_BLOCK_N,
        P_SCALE=128.0,
        num_warps=1,
        num_stages=1,
    )
    return out
