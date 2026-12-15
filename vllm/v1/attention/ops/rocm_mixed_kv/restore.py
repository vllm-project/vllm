# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded restoration into native FlashAttention's variable-length inputs."""

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

import torch

from vllm.v1.attention.backends import fa_utils
from vllm.v1.attention.ops.merge_attn_states import merge_attn_states
from vllm.v1.attention.ops.triton_turboquant_decode import _tq_full_dequant_kv


@dataclass
class RestorePartition:
    query_indices: torch.Tensor
    kv_indices: torch.Tensor
    cu_query: torch.Tensor
    cu_kv: torch.Tensor
    max_query_len: int
    max_kv_len: int
    causal: bool


@dataclass
class Tile:
    start: int
    partitions: list[RestorePartition]


def plan_restoration(
    query_offsets: Sequence[int],
    seq_lens: Sequence[int],
    tile_tokens: int,
    device: torch.device,
) -> Iterator[Tile]:
    """Build both FlashAttention partitions using host-side request lengths.

    Queries after a tile can see every key in it. Queries ending inside the
    tile are right-aligned with its available keys and use causal attention.
    """
    for tile_start in range(0, max(seq_lens, default=0), tile_tokens):
        partitions = []
        for causal in (False, True):
            query_ranges = []
            kv_ranges = []
            cu_query, cu_kv = [0], [0]
            for row, seq_len in enumerate(seq_lens):
                query_len = query_offsets[row + 1] - query_offsets[row]
                first_query_pos = seq_len - query_len
                tile_end = min(seq_len, tile_start + tile_tokens)
                if tile_start >= tile_end:
                    continue
                q_start = max(first_query_pos, tile_start if causal else tile_end)
                q_end = tile_end if causal else seq_len
                if q_start >= q_end:
                    continue
                q_offset = query_offsets[row] + q_start - first_query_pos
                kv_offset = row * tile_tokens
                query_ranges.extend(range(q_offset, q_offset + q_end - q_start))
                kv_ranges.extend(range(kv_offset, kv_offset + tile_end - tile_start))
                cu_query.append(len(query_ranges))
                cu_kv.append(len(kv_ranges))
            if query_ranges:
                partitions.append(
                    RestorePartition(
                        torch.tensor(query_ranges, dtype=torch.long, device=device),
                        torch.tensor(kv_ranges, dtype=torch.long, device=device),
                        torch.tensor(cu_query, dtype=torch.int32, device=device),
                        torch.tensor(cu_kv, dtype=torch.int32, device=device),
                        max(b - a for a, b in zip(cu_query, cu_query[1:])),
                        max(b - a for a, b in zip(cu_kv, cu_kv[1:])),
                        causal,
                    )
                )
        if partitions:
            yield Tile(tile_start, partitions)


def flash_restored_attention(
    query: torch.Tensor,
    packed_cache: torch.Tensor,
    native_kv: tuple[torch.Tensor, torch.Tensor] | None,
    native_slot_by_block: torch.Tensor | None,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    rotation: torch.Tensor,
    centroids: torch.Tensor,
    scale: float,
    tiles: Iterable[Tile],
    tile_tokens: int,
) -> torch.Tensor:
    """Restore each tile once, then merge native softmax states per query."""
    page_size = packed_cache.shape[1]
    num_requests = seq_lens.numel()
    num_kv_heads = packed_cache.shape[2]
    head_dim = query.shape[-1]
    tile_offsets = torch.arange(tile_tokens, device=query.device)
    tile_pages = torch.arange(tile_tokens // page_size, device=query.device)
    shape = (num_requests, num_kv_heads, tile_tokens, head_dim)
    packed_k = torch.empty(shape, dtype=torch.float16, device=query.device)
    packed_v = torch.empty_like(packed_k)
    running = torch.zeros_like(query)
    running_lse = torch.full(
        (query.shape[1], query.shape[0]),
        -torch.inf,
        dtype=torch.float32,
        device=query.device,
    )
    for tile in tiles:
        page_columns = tile.start // page_size + tile_pages
        pages = block_table[:, page_columns.clamp_max(block_table.shape[1] - 1)]
        pages = pages.masked_fill(page_columns * page_size >= seq_lens[:, None], 0)
        _tq_full_dequant_kv[(tile_tokens, num_requests * num_kv_heads)](
            packed_cache,
            pages,
            centroids,
            packed_k,
            packed_v,
            *packed_k.stride()[:3],
            *packed_v.stride()[:3],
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
        # TurboQuant rotates K only. Rotate back before selecting original K/V
        # from the native sidecar and passing both formats to FlashAttention.
        keys = (packed_k.float() @ rotation.T).transpose(1, 2).to(query.dtype)
        values = packed_v.transpose(1, 2).to(query.dtype)
        if native_kv is not None:
            assert native_slot_by_block is not None
            slots = native_slot_by_block[pages[:, tile_offsets // page_size]]
            offsets = tile_offsets % page_size
            native_keys, native_values = (
                cache[slots.clamp_min(0), offsets] for cache in native_kv
            )
            mask = slots[:, :, None, None] >= 0
            keys = torch.where(mask, native_keys, keys)
            values = torch.where(mask, native_values, values)
        keys = keys.flatten(0, 1)
        values = values.flatten(0, 1)
        for part in tile.partitions:
            out, lse, _ = fa_utils.flash_attn_varlen_func(
                query[part.query_indices],
                keys[part.kv_indices],
                values[part.kv_indices],
                part.cu_query,
                part.cu_kv,
                part.max_query_len,
                part.max_kv_len,
                softmax_scale=scale,
                causal=part.causal,
                return_attn_probs=True,
            )
            previous_lse = running_lse.index_select(1, part.query_indices)
            merged = torch.empty_like(out)
            merged_lse = torch.empty_like(previous_lse)
            merge_attn_states(
                merged,
                running.index_select(0, part.query_indices),
                previous_lse,
                out.contiguous(),
                lse.contiguous(),
                output_lse=merged_lse,
            )
            running.index_copy_(0, part.query_indices, merged)
            running_lse.index_copy_(1, part.query_indices, merged_lse)
    return running
