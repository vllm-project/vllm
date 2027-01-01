# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dense GQA over native and AoS TurboQuant KV pages."""

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.triton_decode_attention import decode_attention_fwd
from vllm.v1.attention.ops.triton_turboquant_decode import (
    _tq_full_dequant_kv,
    triton_turboquant_decode_attention,
)

FUSED_QUERY_TILE = 128
RESTORE_QUERY_TILE = 32


@triton.jit
def _write_native(
    key,
    value,
    native_key,
    native_value,
    slot_mapping,
    native_slot_by_block,
    key_stride_token,
    key_stride_head,
    value_stride_token,
    value_stride_head,
    PAGE_SIZE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    slot = tl.load(slot_mapping + token)
    if slot >= 0:
        native_page = tl.load(native_slot_by_block + slot // PAGE_SIZE).to(tl.int64)
        if native_page >= 0:
            dim = tl.arange(0, HEAD_DIM)
            dst = (
                (native_page * PAGE_SIZE + slot % PAGE_SIZE) * NUM_HEADS + head
            ) * HEAD_DIM + dim
            k = tl.load(key + token * key_stride_token + head * key_stride_head + dim)
            v = tl.load(
                value + token * value_stride_token + head * value_stride_head + dim
            )
            tl.store(native_key + dst, k)
            tl.store(native_value + dst, v)


def write_native(
    key: torch.Tensor,
    value: torch.Tensor,
    native_kv: tuple[torch.Tensor, torch.Tensor],
    slot_mapping: torch.Tensor,
    native_slot_by_block: torch.Tensor,
) -> None:
    """Store original KV in selected slots after writing packed backing."""
    native_key, native_value = native_kv
    _, page_size, num_heads, head_dim = native_key.shape
    _write_native[(slot_mapping.numel(), num_heads)](
        key,
        value,
        native_key,
        native_value,
        slot_mapping,
        native_slot_by_block,
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        page_size,
        num_heads,
        head_dim,
        num_warps=4,
    )


def fused_attention(
    query: torch.Tensor,
    packed_cache: torch.Tensor,
    native_kv: tuple[torch.Tensor, torch.Tensor] | None,
    native_slot_by_block: torch.Tensor | None,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    rotation: torch.Tensor,
    centroids: torch.Tensor,
    scale: float,
    num_splits: int = 32,
    output: torch.Tensor | None = None,
    mid_o: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
    block_kv: int = 4,
    query_tile_tokens: int | None = None,
    grouped_k4v4: bool = False,
    uniform_decode: bool = False,
    padded_decode: bool = False,
) -> torch.Tensor:
    """Attend in original positions to ragged suffixes of batched sequences."""
    direct_rows = uniform_decode or padded_decode or grouped_k4v4
    if direct_rows:
        # Each active decode row has one query. Graph padding is trailing.
        rows, causal_lengths = None, seq_lens
    else:
        rows, causal_lengths = _query_rows(query, query_start_loc, seq_lens)
    if output is None:
        output = torch.empty_like(query)
    tile_tokens = query_tile_tokens or query.shape[0]
    if tile_tokens <= 0:
        return output
    for start in range(0, query.shape[0], tile_tokens):
        tile = slice(start, start + tile_tokens)
        triton_turboquant_decode_attention(
            query[tile],
            packed_cache,
            block_table[tile] if direct_rows else block_table,
            causal_lengths[tile],
            rotation.T,
            centroids,
            scale,
            mse_bits=4,
            key_packed_size=query.shape[-1] // 2 + 2,
            value_quant_bits=4,
            norm_correction=True,
            PiT=rotation,
            max_num_kv_splits=num_splits,
            native_kv=native_kv,
            native_slot_by_block=native_slot_by_block,
            block_table_rows=rows[tile] if rows is not None else None,
            output_buf=output[tile],
            mid_o_buf=mid_o,
            lse_buf=lse,
            block_kv=block_kv,
            grouped_k4v4=grouped_k4v4,
            inline_hadamard=True,
        )
    if direct_rows and not padded_decode:
        return output
    # The shared reducer only expects nonempty decode rows. Mask graph padding.
    return output.masked_fill_(causal_lengths[:, None, None] == 0, 0)


@triton.jit
def _translate_native_table(
    Table,
    Slots,
    NativeTable,
    stride_row,
    stride_col,
    columns,
    total,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offset < total
    logical = tl.load(
        Table + (offset // columns) * stride_row + (offset % columns) * stride_col,
        valid,
        0,
    )
    native = tl.load(Slots + tl.maximum(logical, 0), valid, 0)
    tl.store(NativeTable + offset, tl.maximum(native, 0), valid)


def native_decode(
    query: torch.Tensor,
    native_kv: tuple[torch.Tensor, torch.Tensor],
    native_slot_by_block: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    num_splits: int,
    output: torch.Tensor,
) -> None:
    """Use the usual native paged decode kernel for entirely native requests."""
    key, value = native_kv
    batch, heads, dim = query.shape
    partials = torch.empty(
        (batch, heads, num_splits, dim + 1), dtype=torch.float32, device=query.device
    )
    lse = torch.empty((batch, heads), dtype=torch.float32, device=query.device)
    native_table = torch.empty(
        block_table.shape, dtype=native_slot_by_block.dtype, device=block_table.device
    )
    _translate_native_table[(triton.cdiv(block_table.numel(), 256),)](
        block_table,
        native_slot_by_block,
        native_table,
        *block_table.stride(),
        block_table.shape[1],
        block_table.numel(),
        BLOCK=256,
    )
    decode_attention_fwd(
        query,
        key.flatten(0, 1),
        value.flatten(0, 1),
        output,
        lse,
        native_table,
        seq_lens,
        partials,
        num_splits,
        scale,
        page_size=key.shape[1],
    )


def _query_rows(
    query: torch.Tensor, query_start_loc: torch.Tensor, seq_lens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    query_indices = torch.arange(query.shape[0], dtype=torch.int32, device=query.device)
    query_ends = query_start_loc[1 : seq_lens.numel() + 1]
    rows = torch.searchsorted(query_ends, query_indices, right=True)
    valid = rows < seq_lens.numel()
    rows = rows.clamp_max(seq_lens.numel() - 1)
    causal_lengths = (
        seq_lens[rows] - query_ends[rows] + query_indices + 1
    ).masked_fill(~valid, 0)
    return rows.contiguous(), causal_lengths.contiguous()


def restored_attention(
    query: torch.Tensor,
    packed_cache: torch.Tensor,
    native_kv: tuple[torch.Tensor, torch.Tensor] | None,
    native_slot_by_block: torch.Tensor | None,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    rotation: torch.Tensor,
    centroids: torch.Tensor,
    scale: float,
    max_seq_len: int,
    max_query_len: int,
    tile_tokens: int,
) -> torch.Tensor:
    """Eager bounded restoration with batched, position-aware softmax."""
    page_size = packed_cache.shape[1]
    num_requests = seq_lens.numel()
    num_kv_heads = packed_cache.shape[2]
    num_query_heads, head_dim = query.shape[-2:]
    groups = num_query_heads // num_kv_heads
    if tile_tokens <= 0 or tile_tokens % page_size != 0:
        raise ValueError("Restore tile size must be a positive multiple of page size")

    query_offsets = query_start_loc[:num_requests]
    query_lengths = query_start_loc[1 : num_requests + 1] - query_offsets
    # Map each batch row into a padded query tile. Thirty-two bounds score
    # workspace independently of the scheduler's chunked-prefill limit.
    query_tile_size = min(RESTORE_QUERY_TILE, max_query_len)
    tile_offsets = torch.arange(tile_tokens, device=query.device)
    tile_pages = torch.arange(tile_tokens // page_size, device=query.device)
    shape = (num_requests, num_kv_heads, tile_tokens, head_dim)
    restored_key = torch.empty(shape, dtype=torch.float16, device=query.device)
    restored_value = torch.empty_like(restored_key)
    output = query.new_zeros((query.shape[0] + 1, *query.shape[1:]))
    for query_start in range(0, max_query_len, query_tile_size):
        indices = query_start + torch.arange(query_tile_size, device=query.device)
        has_query = indices[None, :] < query_lengths[:, None]
        query_ids = query_offsets[:, None] + indices
        q = query[query_ids.clamp_max(query.shape[0] - 1)]
        q = q.view(num_requests, query_tile_size, num_kv_heads, groups, head_dim)
        q = q.permute(0, 2, 3, 1, 4).float()
        causal_lengths = seq_lens[:, None] - query_lengths[:, None] + indices + 1
        running_lse = q.new_full(q.shape[:-1], -torch.inf)
        running_output = torch.zeros_like(q)
        for tile_start in range(0, max_seq_len, tile_tokens):
            positions = tile_start + tile_offsets
            page_columns = tile_start // page_size + tile_pages
            pages = block_table[:, page_columns.clamp_max(block_table.shape[1] - 1)]
            pages = pages.masked_fill(page_columns * page_size >= seq_lens[:, None], 0)
            _tq_full_dequant_kv[(tile_tokens, num_requests * num_kv_heads)](
                packed_cache,
                pages,
                centroids,
                restored_key,
                restored_value,
                *restored_key.stride()[:3],
                *restored_value.stride()[:3],
                *packed_cache.stride()[:3],
                pages.stride(0),
                HEAD_DIM=head_dim,
                BLOCK_SIZE=page_size,
                NUM_KV_HEADS=num_kv_heads,
                MSE_BYTES=head_dim // 2,
                KPS=head_dim // 2 + 2,
                VQB=4,
                VAL_DATA_BYTES=head_dim // 2,
                MSE_BITS=4,
                KEY_FP8=False,
                BLOCK_D=head_dim,
                NORM_CORRECTION=True,
                num_warps=4,
            )
            k = restored_key.float() @ rotation.T
            v = restored_value.float()
            if native_kv is not None:
                assert native_slot_by_block is not None
                native_slots = native_slot_by_block[pages[:, tile_offsets // page_size]]
                offsets = tile_offsets % page_size
                k_native, v_native = (
                    cache[native_slots.clamp_min(0), offsets].transpose(1, 2)
                    for cache in native_kv
                )
                use_native = native_slots[:, None, :, None] >= 0
                k = torch.where(use_native, k_native, k)
                v = torch.where(use_native, v_native, v)
            allocated = positions[None, :] < seq_lens[:, None]
            v.masked_fill_(~allocated[:, None, :, None], 0)
            visible = (
                (positions < causal_lengths[:, :, None])
                & allocated[:, None, :]
                & has_query[:, :, None]
            )
            scores = torch.einsum("bhgqd,bhkd->bhgqk", q, k) * scale
            scores.masked_fill_(~visible[:, None, None], -torch.inf)
            tile_lse = torch.logsumexp(scores, dim=-1)
            safe_lse = tile_lse.masked_fill(~torch.isfinite(tile_lse), 0)
            weights = torch.exp(scores - safe_lse[..., None])
            tile_output = torch.einsum("bhgqk,bhkd->bhgqd", weights, v)

            lse = torch.logaddexp(running_lse, tile_lse)
            safe_lse = lse.masked_fill(~torch.isfinite(lse), 0)
            running_output.mul_(torch.exp(running_lse - safe_lse)[..., None])
            running_output.add_(tile_output * torch.exp(tile_lse - safe_lse)[..., None])
            running_lse = lse
        result = running_output.permute(0, 3, 1, 2, 4).reshape(
            num_requests, query_tile_size, num_query_heads, head_dim
        )
        # Scatter with a sentinel so padded rows never overwrite a live row.
        destinations = query_ids.masked_fill(~has_query, query.shape[0])
        output.index_copy_(
            0, destinations.flatten(), result.flatten(0, 1).to(query.dtype)
        )
    return output[:-1]
