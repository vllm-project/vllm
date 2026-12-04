# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU operators for the Qwen4Exp weight-free QSA path."""

from __future__ import annotations

import math

import torch

from vllm import _cpu_ops as cpu_ops
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

from ..runtime import has_active_triton_cpu_backend

_LOGITS_WORKSPACE_BYTES = 128 * 1024 * 1024


def _triton_cpu_threads(num_programs: int, total_elems: int) -> int:
    if num_programs <= 1 or total_elems <= 32768:
        return 1
    threads = min(num_programs, max(1, total_elems // 16384))
    max_threads = current_platform.num_compute_units()
    return 0 if threads >= max_threads else threads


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
    if q.ndim != 3 or q.shape[2] != 128:
        raise ValueError("QSA indexer query must be [rows, heads, 128]")
    if q.device.type != "cpu" or q.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        raise ValueError("QSA indexer query must be a CPU bf16 or fp8_e4m3fn tensor")
    if (
        k_cache.ndim != 4
        or k_cache.shape[2] != 1
        or k_cache.shape[3] != 128
        or k_cache.dtype != q.dtype
        or k_cache.stride(3) != 1
        or k_cache.stride(1) != k_cache.shape[3]
        or k_cache.stride(0) < k_cache.shape[1] * k_cache.shape[3]
    ):
        raise ValueError(
            "QSA indexer cache must be contiguous [pages, page_size, 1, 128] "
            "matching query dtype"
        )
    if not (
        torch.cpu._is_avx512_bf16_supported()
        and hasattr(torch.ops._C, "paged_mqa_logits_cpu")
        and hasattr(torch.ops._C, "topk_transform_512_cpu")
    ):
        raise NotImplementedError(
            "CPU QSA indexer selection requires AVX-512 BF16 and the compiled "
            "CPU extension."
        )

    rows = q.shape[0]
    block_topk = token_topk // compress_ratio
    if out is None:
        out = torch.empty((rows, block_topk), dtype=torch.int32, device=q.device)
    elif (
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

    kvcache_2d = k_cache.as_strided(
        (k_cache.shape[0], k_cache.shape[1] * k_cache.shape[3]),
        (k_cache.stride(0), 1),
    )
    all_visible = (
        visible_blocks.contiguous()
        if visible_blocks is not None
        else _compute_visible_blocks(
            token_to_req,
            query_positions,
            sequence_lengths,
            compress_ratio,
            columns,
        )
    )
    req_ids = token_to_req.contiguous()
    score_scale = 1.0 / math.sqrt(q.shape[2])
    rows_per_chunk = max(1, _LOGITS_WORKSPACE_BYTES // max(columns * 4, 1))
    for row_start in range(0, rows, rows_per_chunk):
        row_end = min(row_start + rows_per_chunk, rows)
        row_slice = slice(row_start, row_end)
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
            token_to_req=req_ids[row_slice],
        )
        cpu_ops.topk_transform_512_cpu(logits, vis_chunk, None, None, 0, out[row_slice])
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
    "qsa_compress_groups_with_ratio",
    "qsa_select_paged_blocks",
    "qsa_store_cache_rows",
]
