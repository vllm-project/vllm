# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp QSA sparse attention and cache updates."""

import math
from functools import lru_cache

import torch

from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    TritonWarmupTensor,
)
from vllm.models.qwen4_exp.nvidia.ops import qsa_fp8
from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
    qsa_selected_tokens,
    qsa_selection_count,
    qsa_selection_width,
)
from vllm.models.qwen4_exp.nvidia.ops.qsa_native import (
    has_small_shared_memory,
    native_qsa_attention_routed,
    warmup_native_qsa,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton


@lru_cache(maxsize=1)
def _is_sm120() -> bool:
    """True on sm_120 (RTX PRO 6000 Blackwell): selects the sm_120 tuning table."""
    return current_platform.get_device_capability() == (12, 0)


@lru_cache(maxsize=1)
def _is_sm121() -> bool:
    """True on sm_121 (DGX Spark GB10): selects the 48-SM sm_121 tuning table."""
    return current_platform.get_device_capability() == (12, 1)


@triton.jit
def _maybe_dequant(tile):
    if tile.dtype == tl.uint8:
        # e4m3 bytes below sm_89 (no Triton fp8e4nv pointer type): sign to bit
        # 15, exp+mantissa to bits 13..7 gives the fp16 of x * 2^-8. Exact for
        # every finite code; the two NaN codes decode to +-480 after the host
        # scale instead of NaN. Decodes four bytes per 32-bit register: the
        # rotate moves each byte's bits 6..1 to 5..0 and its bit 0 to bit 7 of
        # the byte below, lop3 restores the sign bits, prmt pairs high and low
        # bytes, and the mask clears the sign copy at bit 14 and bits 6..0.
        # pack=4 puts element k in byte k of $2 and half k of ($0, $1), the
        # same lane mapping as Triton's own sm<89 fp8 -> fp16 asm.
        return tl.inline_asm_elementwise(
            asm="""
            {
            .reg .b32 rot, high;
            shf.r.wrap.b32 rot, $2, $2, 1;
            lop3.b32 high, $2, rot, 0x80808080, 0xE4;
            prmt.b32 $0, rot, high, 0x5043;
            prmt.b32 $1, rot, high, 0x7261;
            and.b32 $0, $0, 0xBF80BF80;
            and.b32 $1, $1, 0xBF80BF80;
            }
            """,
            constraints="=r,=r,r",
            args=[tile],
            dtype=tl.float16,
            is_pure=True,
            pack=4,
        )
    elif tile.dtype == tl.float8e4nv:
        return tile.to(tl.float16)
    else:
        return tile


@lru_cache(maxsize=1)
def _is_sm80() -> bool:
    """True on sm_80 (A100/A30): selects the wide FP8 byte-decode tiles."""
    return current_platform.get_device_capability() == (8, 0)


@lru_cache(maxsize=1)
def _is_sm90() -> bool:
    """True on sm_90 (H100/H200/H20): selects the sm_90 tuning table."""
    return current_platform.get_device_capability() == (9, 0)


@lru_cache(maxsize=1)
def _is_sm100() -> bool:
    """True on sm_100 (B200/GB200): selects the sm_100 tuning table."""
    return current_platform.get_device_capability() == (10, 0)


@triton.jit(
    do_not_specialize=["num_rows", "num_requests", "num_cache_blocks"],
    do_not_specialize_on_alignment=["positions_or_counts_ptr", "token_to_req_ptr"],
)
def _qsa_sparse_paged_gqa_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    positions_or_counts_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_counts,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PHYSICAL_BLOCK_STRIDE: tl.constexpr,
    launch_pdl: tl.constexpr = False,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    if PHYSICAL_BLOCK_STRIDE:
        valid_count = tl.load(positions_or_counts_ptr + row * stride_counts)
    else:
        position = tl.load(positions_or_counts_ptr + row * stride_counts)
        valid_count = qsa_selection_count(position, BLOCK_TOPK, COMPRESS_RATIO)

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
    # Below sm_89 (raw e4m3 bytes) there is no FP8 MMA: upcast Q to fp16 once.
    if query.dtype == tl.uint8:
        query = _maybe_dequant(query)

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    # softmax_scale is the host-side attention scale (1/sqrt(head_dim), with the
    # fp8 K dequant scale already pre-multiplied in); convert to log2 units once
    # here for the exp2-based online softmax.
    score_scale = softmax_scale * 1.4426950408889634

    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))

    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        if PHYSICAL_BLOCK_STRIDE:
            selected_token = tl.load(
                indices_ptr + row * stride_indices_row + columns,
                mask=columns < TOPK,
                other=-1,
            )
        else:
            selected_token = qsa_selected_tokens(
                indices_ptr + row * stride_indices_row,
                position,
                columns,
                BLOCK_TOPK,
                COMPRESS_RATIO,
            )
        safe_token = tl.maximum(selected_token, 0)
        valid = (request >= 0) & (request < num_requests) & (selected_token >= 0)
        if PHYSICAL_BLOCK_STRIDE:
            # HiSparse encodes rows using the backing block stride, including padding.
            physical_page = safe_token // PHYSICAL_BLOCK_STRIDE
            page_offset = safe_token % PHYSICAL_BLOCK_STRIDE
            valid &= page_offset < PAGE_SIZE
        else:
            selected_page = safe_token // PAGE_SIZE
            page_offset = safe_token % PAGE_SIZE
            valid &= selected_page < PAGE_TABLE_WIDTH
            physical_page = tl.load(
                block_table_ptr
                + safe_request * stride_table_req
                + tl.minimum(selected_page, PAGE_TABLE_WIDTH - 1),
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
        # FP8 Q and K go to tl.dot as is: sm_89/sm_120 run an FP8 mma.sync;
        # sm_90/sm_100 have FP8 MMAs only via wgmma/tcgen05, whose tiles are
        # larger than BLOCK_M here, so Triton upcasts both to fp16 (exact).
        # An FP8 K cache dequantizes to fp16; match a BF16 Q when needed.
        if keys.dtype != query.dtype:
            keys = _maybe_dequant(keys).to(query.dtype)
        values = tl.load(
            v_cache_ptr
            + safe_page[:, None] * stride_v_block
            + page_offset[:, None] * stride_v_token
            + kv_head * stride_v_head
            + dim_offsets[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        # Dequant V to fp16 (not bf16) for the PV dot: P <= 1 (online
        # softmax) so fp16 has the range, its wider mantissa is more
        # accurate, and the fp8->fp16 upcast with an fp16 PV dot is faster.
        values = _maybe_dequant(values)
        scores = tl.dot(query, keys)
        # Scaling scores avoids re-quantizing a scaled query to BF16; for fp8
        # caches the K dequant scale is already folded into softmax_scale on the
        # host.
        scores *= score_scale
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
    # Fold the fp8 V dequant scale (output_scale, 1.0 for bf16) into a per-row
    # reciprocal normalizer, so the output is a per-row multiply rather than a
    # HEAD_DIM-wide scale. The split-K LSE below keeps the unscaled normalizer,
    # so the merge stays correct.
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    normalized_output = tl.where(
        has_values[:, None],
        accumulator * inv_normalizer[:, None],
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        # Preserve the unfused path's activation-dtype attention-output
        # rounding before applying the gate in FP32.
        normalized_output = normalized_output.to(output_ptr.dtype.element_ty)
        output_gate = tl.load(
            output_gate_ptr
            + row * stride_output_gate_row
            + (first_head + head_offsets[:, None]) * stride_output_gate_head
            + dim_offsets[None, :],
            mask=output_mask,
            other=0.0,
        ).to(tl.float32)
        normalized_output = normalized_output.to(tl.float32) * tl.sigmoid(output_gate)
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
        partial_row = (split_id * num_rows + row).to(tl.int64)
        tl.store(
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )
        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["num_rows"])
def _qsa_merge_splitk_kernel(
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    output_gate_ptr,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    launch_pdl: tl.constexpr = False,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    split_rows = split_offsets.to(tl.int64) * num_rows + row
    lse = tl.load(
        partial_lse_ptr + split_rows * NUM_QUERY_HEADS + head,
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
        + (split_rows[:, None] * NUM_QUERY_HEADS + head) * HEAD_DIM
        + dim_offsets[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    merged = tl.sum(partial_output * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    # Preserve the unfused path's activation-dtype attention-output rounding
    # before applying the gate in FP32.
    merged = merged.to(output_ptr.dtype.element_ty)
    output_gate = tl.load(
        output_gate_ptr
        + row * stride_output_gate_row
        + head * stride_output_gate_head
        + dim_offsets
    ).to(tl.float32)
    merged = merged.to(tl.float32) * tl.sigmoid(output_gate)
    tl.store(
        output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,
        merged,
    )
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()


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


def _select_sm120_config(
    base_programs: int, use_prefill_config: bool, is_fp8: bool
) -> tuple[int, int, int]:
    """(block_n, target_splits, num_warps) retuned on sm_120 (RTX PRO 6000
    Blackwell), split by cache dtype: bf16 and fp8 favour different configs on
    sm_120, most visibly on the large-prefill region. Each entry is the fastest
    config that stays correct on its own path; the main win is more warps.
    """
    if is_fp8:
        if base_programs > 2048:
            return (32, 2, 1) if use_prefill_config else (64, 1, 2)
        if base_programs <= 24:
            return 64, 64, 8
        if base_programs <= 32:
            return 128, 8, 4
        if base_programs <= 64:
            return 64, 8, 4
        if base_programs <= 128:
            return 32, 4, 4
        if base_programs <= 256:
            return 128, 4, 4
        if base_programs <= 512:
            return 64, 4, 4
        return 32, 2, 1
    # bf16 K/V cache.
    if base_programs > 2048:
        return 64, 2, 2
    if base_programs <= 24:
        return 64, 64, 8
    if base_programs <= 64:
        return 64, 8, 8
    if base_programs <= 128:
        return 32, 8, 8
    if base_programs <= 256:
        return 32, 8, 1
    if base_programs <= 512:
        return 64, 4, 2
    return 32, 4, 1


def _select_sm121_config(base_programs: int) -> tuple[int, int, int]:
    """(block_n, target_splits, num_warps) tuned on sm_121 (DGX Spark GB10, 48 SMs).
    Logical-index fp8 batches take qsa_fp8.
    """
    if base_programs <= 1:
        return 64, 64, 8
    if base_programs <= 2:
        return 32, 48, 8
    if base_programs <= 4:
        return 64, 8, 8
    if base_programs <= 8:
        return 32, 8, 4
    if base_programs <= 24:
        return 64, 2, 8
    if base_programs <= 48:
        return 32, 2, 8
    return 32, 1, 4


def _select_sm90_config(
    base_programs: int, use_prefill_config: bool, is_fp8: bool
) -> tuple[int, int, int]:
    """(block_n, target_splits, num_warps) tuned on sm_90 (H20)."""
    if base_programs > 2048:
        return (32, 1, 1) if use_prefill_config else (64, 1, 2)
    if is_fp8:
        if base_programs <= 24:
            return 64, 64, 2
        if base_programs <= 32:
            return 32, 16, 1
        if base_programs <= 64:
            return 32, 8, 1
        if base_programs <= 128:
            return 32, 4, 1
        if base_programs <= 256:
            return 32, 8, 1
        return 32, 4, 1
    if base_programs <= 32:
        return 64, 64, 2
    if base_programs <= 64:
        return 32, 16, 1
    if base_programs <= 256:
        return 32, 8, 1
    return 32, 4, 1


def _select_sm100_config(
    base_programs: int, use_prefill_config: bool, is_fp8: bool
) -> tuple[int, int, int]:
    """(block_n, target_splits, num_warps) for sm_100 (B200/GB200). Tuned on B200
    up to 64 programs; above that the entries are the GB300 table's values.
    Logical-index fp8 batches take the qsa_fp8 kernel.
    """
    if base_programs > 2048:
        return (32, 1, 1) if use_prefill_config else (64, 1, 2)
    if is_fp8 and base_programs <= 4:
        return 32, 64, 4
    if base_programs <= 24:
        return 64, 64, 2
    if base_programs <= 32:
        return (32, 32, 1) if is_fp8 else (32, 16, 1)
    if base_programs <= 64:
        return (32, 16, 1) if is_fp8 else (32, 8, 1)
    if base_programs <= 128:
        return 32, 4, 1
    if base_programs <= 256:
        return 32, 8, 1
    if base_programs <= 512:
        return 64, 4, 2
    return 64, 1, 2


def _select_config(
    num_rows: int,
    num_kv_heads: int,
    use_prefill_config: bool,
    num_columns: int,
    is_fp8: bool = False,
) -> tuple[int, int, int, int]:
    """Select (block_n, num_warps, num_tiles, num_splits) for the kernel.

    Keyed on base_programs = num_rows * num_kv_heads. The bp > 2048 region splits
    on use_prefill_config (capture-stable: at FULL-graph capture max_query_len is
    the uniform decode/verify length). This default table was tuned on GB300;
    sm_120 (RTX PRO 6000 Blackwell) dispatches to _select_sm120_config instead,
    sm_90 (Hopper) to _select_sm90_config, and sm_100 (B200/GB200) to
    _select_sm100_config.
    """
    base_programs = num_rows * num_kv_heads
    if _is_sm120():
        BLOCK_N, target_splits, num_warps = _select_sm120_config(
            base_programs, use_prefill_config, is_fp8
        )
    elif _is_sm121():
        BLOCK_N, target_splits, num_warps = _select_sm121_config(base_programs)
    elif _is_sm90():
        BLOCK_N, target_splits, num_warps = _select_sm90_config(
            base_programs, use_prefill_config, is_fp8
        )
    elif _is_sm100():
        BLOCK_N, target_splits, num_warps = _select_sm100_config(
            base_programs, use_prefill_config, is_fp8
        )
    elif base_programs > 2048:
        BLOCK_N, target_splits, num_warps = (
            (32, 1, 1) if use_prefill_config else (64, 1, 2)
        )
    elif base_programs <= 24:
        BLOCK_N, target_splits, num_warps = 32, 64, 4
    elif base_programs <= 32:
        BLOCK_N, target_splits, num_warps = 32, 16, 1
    elif base_programs <= 64:
        BLOCK_N, target_splits, num_warps = 32, 8, 1
    elif base_programs <= 128:
        BLOCK_N, target_splits, num_warps = 32, 4, 1
    elif base_programs <= 256:
        BLOCK_N, target_splits, num_warps = 32, 8, 1
    elif base_programs <= 512:
        BLOCK_N, target_splits, num_warps = 64, 4, 2
    else:
        BLOCK_N, target_splits, num_warps = 64, 1, 2
    if is_fp8 and _is_sm80():
        # Wider tiles measured faster for the byte-decode path on A100;
        # unmeasured on sm_86, which keeps the table's tiles.
        BLOCK_N, num_warps = 128, 4
    if has_small_shared_memory() and BLOCK_N > 32:
        # HEAD_DIM=256, BLOCK_N=64 needs 72 KiB shared memory; with a 64 KiB
        # per-block limit, the 32-column tile is the largest fit.
        BLOCK_N = 32
    num_tiles = triton.cdiv(num_columns, BLOCK_N)
    # Never more splits than tiles, never empty.
    num_splits = min(target_splits, num_tiles)
    return BLOCK_N, num_warps, num_tiles, num_splits


def fp8_per_token_head_cache_views(
    kv_cache: torch.Tensor,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split a logical `[B, H, N, 2 * (D + 16)]` inline FP8 cache into NHD views.

    Each slot is `[e4m3 data (D bytes) | float32 scale (4 bytes) | 12 B pad]`.
    Returns `(key_slot, value_slot, k_sf, v_sf)`: uint8 NHD slots
    `[B, N, H, D + 16]` and float32 scale views `[B, N, H]`.
    """
    slot_bytes = head_dim + 16
    if (
        kv_cache.ndim != 4
        or kv_cache.dtype != torch.uint8
        or head_dim <= 0
        or head_dim % 16
        or kv_cache.shape[-1] != 2 * slot_bytes
    ):
        raise ValueError("QSA per-token-head FP8 cache has an invalid layout")
    key_slot, value_slot = kv_cache.transpose(1, 2).split(slot_bytes, dim=-1)
    k_sf = key_slot[..., head_dim : head_dim + 4].view(torch.float32).squeeze(-1)
    v_sf = value_slot[..., head_dim : head_dim + 4].view(torch.float32).squeeze(-1)
    return key_slot, value_slot, k_sf, v_sf


def _qsa_sparse_paged_attention_native(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: torch.Tensor,
    output_gate_view: torch.Tensor,
    softmax_scale: float,
    output_scale: float,
    compress_ratio: int,
    *,
    k_sf: torch.Tensor | None = None,
    v_sf: torch.Tensor | None = None,
) -> torch.Tensor:
    """FlashInfer native path: expand blocks and run native MMA QSA."""
    from flashinfer import qsa_sparse_paged_attention as fi_qsa_native

    from vllm.models.qwen4_exp.nvidia.qsa_hisparse import (
        expand_qsa_logical_indices,
    )

    logical_indices = expand_qsa_logical_indices(indices, positions, compress_ratio)
    if k_cache.dtype == torch.uint8:
        k_cache = k_cache.view(torch.float8_e4m3fn)
        v_cache = v_cache.view(torch.float8_e4m3fn)
    # FlashInfer folds 1/sqrt(head_dim) into the score scale; softmax_scale
    # already includes head_dim**-0.5 (and the FP8 k_scale).
    k_scale = float(softmax_scale) * math.sqrt(q.shape[2])
    pth_kwargs: dict[str, torch.Tensor] = {}
    if k_sf is not None or v_sf is not None:
        assert k_sf is not None and v_sf is not None
        pth_kwargs["k_sf"] = k_sf
        pth_kwargs["v_sf"] = v_sf
    fi_qsa_native(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        use_prefill_config,
        out,
        k_scale,
        float(output_scale),
        output_gate=output_gate_view,
        **pth_kwargs,
    )
    return out


def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: torch.Tensor | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    *,
    output_gate: torch.Tensor,
    positions: torch.Tensor | None = None,
    compress_ratio: int = 0,
    valid_counts: torch.Tensor | None = None,
    k_sf: torch.Tensor | None = None,
    v_sf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run sparse GQA directly over paged FP16/BF16 or FP8-e4m3 K/V caches.

    An fp8 cache is a native e4m3 view on sm_89+ and the raw uint8 storage
    below sm_89 (no Triton fp8e4nv pointer type there); the kernel dequantizes
    either on load. k_scale/v_scale are the layer's per-tensor dequant scales
    as host floats (e.g. layer._k_scale_float/_v_scale_float): k_scale is
    pre-multiplied into the softmax scale and v_scale becomes the kernel's
    output scale, so the kernel needs no device scale buffers.

    With k_sf/v_sf (float32 `[blocks, page_size, kv_heads]` per-token-head
    scales), the cache data is float8_e4m3fn and each token/head K and V
    vector is scaled by its own K/V scale. This mode is served only by the
    FlashInfer native path with FP16/BF16 Q.

    By default (`valid_counts is None`), `indices` holds `[rows, block_topk]`
    compressed block IDs (-1 padded, valid entries first) and `positions`
    holds each row's query position; the kernels attend those blocks' tokens
    plus the open group's causal tail (see qsa_indexer.qsa_selected_tokens).
    Blackwell FP8 logical-index batches use the kernel in qsa_fp8. With
    `valid_counts` (e.g. HiSparse), `indices` instead holds
    `[rows, selection_width]` resolved physical rows of the supplied cache
    view, which split-K reads without the block table.
    """
    is_pth = k_sf is not None or v_sf is not None
    if is_pth:
        if k_sf is None or v_sf is None:
            raise ValueError("QSA per-token-head attention requires both k_sf and v_sf")
        if valid_counts is not None:
            raise ValueError(
                "QSA per-token-head attention does not support valid_counts"
            )
        if positions is None:
            raise ValueError("QSA per-token-head attention requires positions")
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if indices.ndim != 2 or indices.shape[0] != q.shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if not all(k_cache.shape[:3]) or not all(block_table.shape):
        raise ValueError("QSA sparse attention cache and block table must be nonempty")
    if valid_counts is None:
        if indices.shape[1] < 1:
            raise ValueError("QSA block IDs must have at least one column")
        if (
            positions is None
            or positions.shape != (q.shape[0],)
            or positions.dtype != torch.int64
        ):
            raise ValueError("QSA positions must be one int64 entry per query")
        if compress_ratio <= 0:
            raise ValueError("QSA block-ID attention requires compress_ratio > 0")
        assert q.device == positions.device and positions.stride(0) == 1
    elif valid_counts.shape != (q.shape[0],) or valid_counts.dtype != torch.int32:
        raise ValueError("QSA valid counts must be one int32 count per query")
    if q.shape[2] != k_cache.shape[3] or q.shape[1] % k_cache.shape[2]:
        raise ValueError("QSA sparse attention requires valid grouped-query heads")
    head_dim = q.shape[2]
    assert head_dim >= 16 and (head_dim & (head_dim - 1)) == 0
    assert k_cache.dtype == v_cache.dtype
    if is_pth:
        assert k_sf is not None and v_sf is not None
        if q.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("QSA per-token-head attention requires FP16/BF16 Q")
        if k_cache.dtype != torch.float8_e4m3fn:
            raise ValueError(
                "QSA per-token-head attention requires float8_e4m3fn caches"
            )
        scale_shape = (k_cache.shape[0], k_cache.shape[1], k_cache.shape[2])
        if (
            k_sf.shape != scale_shape
            or v_sf.shape != scale_shape
            or k_sf.dtype != torch.float32
            or v_sf.dtype != torch.float32
        ):
            raise ValueError(
                f"QSA per-token-head scales must be float32 with shape {scale_shape}"
            )
        if k_scale is not None or v_scale is not None:
            raise ValueError(
                "QSA per-token-head attention uses inline scales, not k_scale/v_scale"
            )
        if k_sf.device != q.device or v_sf.device != q.device:
            raise ValueError("QSA per-token-head scales must share Q's device")
        softmax_scale = head_dim**-0.5
        output_scale = 1.0
        is_fp8 = True
    else:
        is_fp8 = k_cache.dtype not in (torch.bfloat16, torch.float16)
        if is_fp8:
            assert k_scale is not None and v_scale is not None
            # Host pre-multiply: fold the K dequant scale into the attention scale
            # and pass V's dequant scale as the kernel's output scale.
            softmax_scale = (head_dim**-0.5) * float(k_scale)
            output_scale = float(v_scale)
        else:
            assert q.dtype in (torch.bfloat16, torch.float16)
            softmax_scale = head_dim**-0.5
            output_scale = 1.0
    assert indices.dtype == block_table.dtype == torch.int32
    assert token_to_req.dtype == torch.int32
    assert q.device == k_cache.device == v_cache.device
    assert q.device == indices.device == block_table.device
    assert q.device == token_to_req.device
    assert q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
    assert indices.stride(1) == block_table.stride(1) == 1
    assert token_to_req.stride(0) == 1

    if out is None:
        out = torch.empty(q.shape, dtype=output_gate.dtype, device=q.device)
    if out.shape != q.shape:
        raise ValueError("QSA sparse output must match its query")
    assert out.dtype in (torch.bfloat16, torch.float16) and out.device == q.device
    assert out.dtype == output_gate.dtype
    low_precision = {
        dtype
        for dtype in (q.dtype, k_cache.dtype, out.dtype, output_gate.dtype)
        if dtype in (torch.bfloat16, torch.float16)
    }
    assert len(low_precision) <= 1, (
        "QSA sparse attention received an unsupported dtype combination"
    )
    assert out.stride(2) == 1
    assert output_gate.is_contiguous()
    output_gate_view = output_gate.view_as(q)
    if not q.shape[0]:
        return out

    if is_pth:
        assert k_sf is not None and v_sf is not None and positions is not None
        if not native_qsa_attention_routed(
            q.dtype,
            k_cache.dtype,
            out.dtype,
            group_size=q.shape[1] // k_cache.shape[2],
            head_dim=head_dim,
            per_token_head=True,
        ):
            raise NotImplementedError(
                "QSA per-token-head FP8 attention requires FlashInfer native QSA"
            )
        return _qsa_sparse_paged_attention_native(
            q,
            k_cache,
            v_cache,
            indices,
            positions,
            block_table,
            token_to_req,
            use_prefill_config,
            out,
            output_gate_view,
            softmax_scale,
            output_scale,
            compress_ratio,
            k_sf=k_sf,
            v_sf=v_sf,
        )

    if valid_counts is None and native_qsa_attention_routed(
        q.dtype,
        k_cache.dtype,
        out.dtype,
        group_size=q.shape[1] // k_cache.shape[2],
        head_dim=head_dim,
    ):
        assert positions is not None
        return _qsa_sparse_paged_attention_native(
            q,
            k_cache,
            v_cache,
            indices,
            positions,
            block_table,
            token_to_req,
            use_prefill_config,
            out,
            output_gate_view,
            softmax_scale,
            output_scale,
            compress_ratio,
        )

    if is_fp8 and k_cache.dtype == torch.uint8:
        # When Triton lacks fp8e4nv pointers, _maybe_dequant yields x * 2^-8
        # for raw-byte K and V: fold 2^8 into both scales. FP8 Q stored as
        # raw bytes adds another 2^8 to the scores; FP16/BF16 Q does not.
        if q.dtype == torch.float8_e4m3fn:
            q = q.view(torch.uint8)
            softmax_scale *= 256.0 * 256.0
        else:
            assert q.dtype in (torch.bfloat16, torch.float16)
            softmax_scale *= 256.0
        output_scale *= 256.0
    elif is_fp8:
        assert k_cache.dtype == torch.float8_e4m3fn
        assert q.dtype == torch.float8_e4m3fn

    if valid_counts is None and qsa_fp8.use_fp8_decode_kernel(
        q.shape[0] * k_cache.shape[2], k_cache.dtype
    ):
        assert positions is not None
        return qsa_fp8.qsa_sparse_paged_decode(
            q,
            k_cache,
            v_cache,
            indices,
            positions,
            block_table,
            token_to_req,
            out,
            output_gate_view,
            softmax_scale,
            output_scale,
            compress_ratio,
        )
    return _qsa_sparse_paged_splitk(
        q,
        k_cache,
        v_cache,
        indices,
        block_table,
        token_to_req,
        use_prefill_config,
        out,
        output_gate_view,
        softmax_scale,
        output_scale,
        positions=positions,
        compress_ratio=compress_ratio,
        valid_counts=valid_counts,
    )


def _qsa_sparse_paged_splitk(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: torch.Tensor,
    output_gate_view: torch.Tensor,
    softmax_scale: float,
    output_scale: float,
    *,
    positions: torch.Tensor | None,
    compress_ratio: int,
    valid_counts: torch.Tensor | None,
) -> torch.Tensor:
    """The split-K kernel (and merge) at _select_config's config."""
    is_fp8 = k_cache.dtype not in (torch.bfloat16, torch.float16)
    group_size = q.shape[1] // k_cache.shape[2]
    block_m = triton.next_power_of_2(group_size)
    physical_indices = valid_counts is not None
    if valid_counts is None:
        assert positions is not None
        positions_or_counts = positions
        block_topk = indices.shape[1]
        selection_width = qsa_selection_width(block_topk, compress_ratio)
    else:
        positions_or_counts = valid_counts
        block_topk = 0
        selection_width = indices.shape[1]
    block_n, partial_warps, num_tiles, num_splits = _select_config(
        q.shape[0], k_cache.shape[2], use_prefill_config, selection_width, is_fp8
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

    # Only overlap when a merge kernel follows; single-pass has no consumer to chain.
    use_pdl = num_splits > 1 and current_platform.is_arch_support_pdl()
    partial_grid = (q.shape[0], k_cache.shape[2], num_splits)
    _qsa_sparse_paged_gqa_splitk_kernel[partial_grid](
        q,
        k_cache,
        v_cache,
        indices,
        positions_or_counts,
        block_table,
        token_to_req,
        partial_output,
        partial_lse,
        out,
        softmax_scale,
        output_scale,
        output_gate_view,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        indices.stride(0),
        positions_or_counts.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        q.shape[0],
        k_cache.shape[0],
        block_table.shape[0],
        TOPK=selection_width,
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        PHYSICAL_BLOCK_STRIDE=k_cache.stride(0) // k_cache.stride(1)
        if physical_indices
        else 0,
        num_warps=partial_warps,
        num_stages=2,
        launch_pdl=use_pdl,
    )
    if num_splits == 1:
        return out

    _qsa_merge_splitk_kernel[(q.shape[0], q.shape[1])](
        partial_output,
        partial_lse,
        out,
        output_gate_view,
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        q.shape[0],
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        num_warps=2,
        num_stages=1,
        launch_pdl=use_pdl,
    )
    return out


def warmup_qsa_sparse_paged_attention(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    *,
    num_query_heads: int,
    block_topk: int,
    compress_ratio: int,
    physical_indices: bool = False,
    per_token_head: bool = False,
    out_dtype: torch.dtype,
    max_num_reqs: int = 1,
    max_num_batched_tokens: int = 1,
    decode_query_len: int = 1,
) -> tuple[tuple[int | str, ...], ...]:
    """Warm the active attention path: native QSA, split-K/merge, or FP8 decode."""
    selection_width = qsa_selection_width(block_topk, compress_ratio)
    slot_bytes = kv_cache.shape[-1] // 2
    native_scale_kwargs: dict[str, torch.Tensor] = {}
    if per_token_head:
        if physical_indices:
            raise ValueError(
                "QSA per-token-head warmup does not support physical indices"
            )
        head_dim = slot_bytes - 16
        key_slot, value_slot, k_sf, v_sf = fp8_per_token_head_cache_views(
            kv_cache, head_dim
        )
        key_cache = key_slot[..., :head_dim].view(torch.float8_e4m3fn)
        value_cache = value_slot[..., :head_dim].view(torch.float8_e4m3fn)
        cache_dtype = torch.float8_e4m3fn
        q_dtype = out_dtype
        num_kv_heads = key_cache.shape[2]
        group_size = num_query_heads // num_kv_heads
        if not native_qsa_attention_routed(
            q_dtype,
            cache_dtype,
            out_dtype,
            group_size=group_size,
            head_dim=head_dim,
            per_token_head=True,
        ):
            raise NotImplementedError(
                "QSA per-token-head FP8 attention requires FlashInfer native QSA"
            )
        use_native = True
        native_scale_kwargs = {"k_sf": k_sf, "v_sf": v_sf}
    else:
        head_dim = slot_bytes
        key_cache, value_cache = kv_cache.transpose(1, 2).split(head_dim, dim=-1)
        is_fp8 = kv_cache.dtype == torch.uint8
        fp8_dtype = (
            torch.float8_e4m3fn if current_platform.supports_fp8() else torch.uint8
        )
        # An fp8 cache is allocated as uint8 storage; use the dtype the impl
        # hands over: an e4m3 view when FP8 is supported, the raw bytes otherwise.
        cache_dtype = fp8_dtype if is_fp8 else key_cache.dtype
        num_kv_heads = key_cache.shape[2]
        group_size = num_query_heads // num_kv_heads
        # Only FP8-capable hardware quantizes Q to FP8; elsewhere Q keeps
        # the model activation dtype over the FP8 cache.
        q_dtype = (
            torch.float8_e4m3fn
            if is_fp8 and current_platform.supports_fp8()
            else out_dtype
        )
        use_native = not physical_indices and native_qsa_attention_routed(
            q_dtype,
            cache_dtype,
            out_dtype,
            group_size=group_size,
            head_dim=head_dim,
        )
    if use_native:
        warmup_native_qsa()
        device = kv_cache.device
        max_decode_rows = max(1, max_num_reqs * max(1, decode_query_len))
        max_prefill_rows = max(1, max_num_batched_tokens)
        row_profiles = {
            (1, False),
            (max_decode_rows, False),
            (max_prefill_rows, True),
        }
        for num_rows, use_prefill_config in sorted(row_profiles):
            # The native module allocates split-K scratch on every launch, so
            # mirror the real decode and prefill bounds with eager launches
            # before any CUDA graph capture.
            q = torch.zeros(
                (num_rows, num_query_heads, head_dim), dtype=q_dtype, device=device
            )
            out = torch.zeros_like(q, dtype=out_dtype)
            gate = torch.zeros_like(out)
            dummy_blocks = torch.zeros(
                (num_rows, block_topk), dtype=torch.int32, device=device
            )
            dummy_positions = torch.zeros((num_rows,), dtype=torch.int64, device=device)
            token_to_req = torch.zeros((num_rows,), dtype=torch.int32, device=device)
            _qsa_sparse_paged_attention_native(
                q,
                key_cache,
                value_cache,
                dummy_blocks,
                dummy_positions,
                block_table,
                token_to_req,
                use_prefill_config,
                out,
                gate,
                1.0 / math.sqrt(head_dim),
                1.0,
                compress_ratio,
                **native_scale_kwargs,
            )
        if device.type == "cuda":
            torch.accelerator.synchronize()
        return ()
    # physical_indices=True (HiSparse) bypasses block_table and stays on split-K.
    if not physical_indices and qsa_fp8.use_fp8_decode_kernel(1, cache_dtype):
        return qsa_fp8.warmup_qsa_fp8_decode(
            kv_cache,
            block_table,
            num_query_heads=num_query_heads,
            block_topk=block_topk,
            compress_ratio=compress_ratio,
            out_dtype=out_dtype,
        )
    block_m = triton.next_power_of_2(group_size)

    # Every config the dispatch can pick for this group size.
    profiles = {
        _select_config(
            num_rows, num_kv_heads, use_prefill_config, selection_width, is_fp8
        )
        for num_rows in range(1, 8193)
        for use_prefill_config in (False, True)
    }

    # Preserve stride specialization. Batch and cache-pool sizes are runtime
    # bounds, so do_not_specialize lets warmup cover their different values.
    num_rows = 16
    num_requests = 16
    q_ptr = TritonWarmupTensor(
        q_dtype,
        shape=(num_rows, num_query_heads, head_dim),
    )
    k_cache_ptr = TritonWarmupTensor(
        cache_dtype,
        shape=tuple(key_cache.shape),
        strides=tuple(key_cache.stride()),
    )
    v_cache_ptr = TritonWarmupTensor(
        cache_dtype,
        shape=tuple(value_cache.shape),
        strides=tuple(value_cache.stride()),
    )
    if physical_indices:
        indices_width = selection_width
        indices_ptr = TritonWarmupTensor(torch.int32, shape=(num_rows, indices_width))
        counts_or_positions_ptr = TritonWarmupTensor(torch.int32, shape=(num_rows,))
    else:
        indices_width = block_topk
        indices_ptr = TritonWarmupTensor(torch.int32, shape=(num_rows, block_topk))
        counts_or_positions_ptr = TritonWarmupTensor(torch.int64, shape=(num_rows,))
    counts_stride = 1
    block_table_ptr = TritonWarmupTensor(
        block_table.dtype,
        shape=tuple(block_table.shape),
        strides=tuple(block_table.stride()),
    )
    token_to_req_ptr = TritonWarmupTensor(torch.int32)
    output_ptr = TritonWarmupTensor(
        out_dtype, shape=(num_rows, num_query_heads, head_dim)
    )
    # The output gate is mandatory at runtime; warm the gated specialization.
    output_gate_ptr = TritonWarmupTensor(
        out_dtype, shape=(num_rows, num_query_heads, head_dim)
    )
    head_stride = head_dim
    row_stride = num_query_heads * head_dim
    num_cache_blocks = kv_cache.shape[0]

    warmed: list[tuple[int | str, ...]] = []
    for block_n, warps, num_tiles, num_splits in sorted(profiles):
        if num_splits == 1:
            partial_output_ptr = output_ptr
            partial_lse_ptr = output_ptr
        else:
            partial_output_ptr = TritonWarmupTensor(
                torch.float32,
                shape=(num_splits, num_rows, num_query_heads, head_dim),
            )
            partial_lse_ptr = TritonWarmupTensor(
                torch.float32, shape=(num_splits, num_rows, num_query_heads)
            )
        use_pdl = num_splits > 1 and current_platform.is_arch_support_pdl()
        _qsa_sparse_paged_gqa_splitk_kernel.warmup(
            q_ptr,
            k_cache_ptr,
            v_cache_ptr,
            indices_ptr,
            counts_or_positions_ptr,
            block_table_ptr,
            token_to_req_ptr,
            partial_output_ptr,
            partial_lse_ptr,
            output_ptr,
            1.0,
            1.0,
            output_gate_ptr,
            row_stride,
            head_stride,
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            value_cache.stride(0),
            value_cache.stride(1),
            value_cache.stride(2),
            indices_width,
            counts_stride,
            block_table.stride(0),
            row_stride,
            head_stride,
            row_stride,
            head_stride,
            num_rows,
            num_cache_blocks,
            num_requests,
            TOPK=selection_width,
            BLOCK_TOPK=0 if physical_indices else block_topk,
            COMPRESS_RATIO=0 if physical_indices else compress_ratio,
            PAGE_SIZE=key_cache.shape[1],
            PAGE_TABLE_WIDTH=block_table.shape[1],
            GROUP_SIZE=group_size,
            HEAD_DIM=head_dim,
            NUM_QUERY_HEADS=num_query_heads,
            NUM_SPLITS=num_splits,
            NUM_TILES=num_tiles,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            PHYSICAL_BLOCK_STRIDE=key_cache.stride(0) // key_cache.stride(1)
            if physical_indices
            else 0,
            num_warps=warps,
            num_stages=2,
            launch_pdl=use_pdl,
            grid=(num_rows, num_kv_heads, num_splits),
        )
        if num_splits > 1:
            _qsa_merge_splitk_kernel.warmup(
                partial_output_ptr,
                partial_lse_ptr,
                output_ptr,
                output_gate_ptr,
                row_stride,
                head_stride,
                row_stride,
                head_stride,
                num_rows,
                HEAD_DIM=head_dim,
                NUM_QUERY_HEADS=num_query_heads,
                NUM_SPLITS=num_splits,
                BLOCK_SPLITS=triton.next_power_of_2(num_splits),
                num_warps=2,
                num_stages=1,
                launch_pdl=use_pdl,
                grid=(num_rows, num_query_heads),
            )
        warmed.append((block_n, num_splits, warps))
    return tuple(warmed)


def qsa_store_cache_rows(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    """Store fixed-width rows in a QSA cache without boolean indexing."""
    if not cache.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA CUDA cache stores require Triton")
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
        raise RuntimeError("QSA CUDA compression requires Triton")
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


__all__ = [
    "qsa_compress_groups_with_ratio",
    "qsa_sparse_paged_attention",
    "qsa_store_cache_rows",
    "warmup_qsa_sparse_paged_attention",
]
