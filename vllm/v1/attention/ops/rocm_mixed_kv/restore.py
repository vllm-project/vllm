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
    query_indices: slice | torch.Tensor
    kv_indices: slice | torch.Tensor
    cu_query: torch.Tensor
    cu_kv: torch.Tensor
    max_query_len: int
    max_kv_len: int
    causal: bool


@dataclass
class Tile:
    start: int
    partitions: list[RestorePartition]


def _restore_descriptor(
    values: list[int], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    if device.type == "cpu":
        return torch.tensor(values, dtype=dtype)
    # Keep the tile metadata copy ordered with its GPU consumers without
    # waiting for preceding kernels on the host.
    pinned = torch.tensor(values, dtype=dtype, pin_memory=True)
    return pinned.to(device, non_blocking=True)


def _indices(indices: list[int], device: torch.device) -> slice | torch.Tensor:
    if indices[-1] - indices[0] + 1 == len(indices):
        return slice(indices[0], indices[-1] + 1)
    return _restore_descriptor(indices, torch.long, device)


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
                        _indices(query_ranges, device),
                        _indices(kv_ranges, device),
                        _restore_descriptor(cu_query, torch.int32, device),
                        _restore_descriptor(cu_kv, torch.int32, device),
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
    shape = (num_requests, tile_tokens, num_kv_heads, head_dim)
    keys = torch.empty(shape, dtype=query.dtype, device=query.device)
    values = torch.empty_like(keys)
    native_k, native_v = native_kv if native_kv is not None else (None, None)
    running = torch.zeros_like(query)
    running_lse = torch.full(
        (query.shape[1], query.shape[0]),
        -torch.inf,
        dtype=torch.float32,
        device=query.device,
    )
    for tile in tiles:
        _tq_full_dequant_kv[(tile_tokens, num_requests * num_kv_heads)](
            packed_cache,
            block_table,
            centroids,
            keys,
            values,
            keys.stride(0),
            keys.stride(2),
            keys.stride(1),
            values.stride(0),
            values.stride(2),
            values.stride(1),
            *packed_cache.stride()[:3],
            block_table.stride(0),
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
            Native_K_ptr=native_k,
            Native_V_ptr=native_v,
            Native_slots_ptr=native_slot_by_block,
            Seq_lens_ptr=seq_lens,
            tile_start=tile.start,
            INVERSE_HADAMARD_STAGES=head_dim.bit_length() - 1,
            HAS_NATIVE=native_kv is not None,
            num_warps=1,
        )
        for part in tile.partitions:
            out, lse, _ = fa_utils.flash_attn_varlen_func(
                query[part.query_indices],
                keys.flatten(0, 1)[part.kv_indices],
                values.flatten(0, 1)[part.kv_indices],
                part.cu_query,
                part.cu_kv,
                part.max_query_len,
                part.max_kv_len,
                softmax_scale=scale,
                causal=part.causal,
                return_attn_probs=True,
            )
            previous_lse = running_lse[:, part.query_indices].contiguous()
            merged = torch.empty_like(out)
            merged_lse = torch.empty_like(previous_lse)
            merge_attn_states(
                merged,
                running[part.query_indices],
                previous_lse,
                out.contiguous(),
                lse.contiguous(),
                output_lse=merged_lse,
            )
            running[part.query_indices] = merged
            running_lse[:, part.query_indices] = merged_lse
    return running
