# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QSA sparse prefill for CPU ISAs without AMX: dense SDPA over the request
history with an additive mask that keeps only each query row's selected
groups and its open tail group."""

from __future__ import annotations

import torch
import torch.nn.functional as F

# Query rows per SDPA call; bounds the [rows, history] mask.
_MAX_QUERY_CHUNK = 512


def _gather_history(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return K and V of tokens [0, length) as [1, KVH, length, D].

    The caches use the vec layout: per (block, kv head) K is stored as
    `[D][block_size]` and V as `[block_size][D]`.
    """
    _, num_kv_heads, block_size, head_dim = key_cache.shape
    num_pages = (length + block_size - 1) // block_size
    pages = block_table_row[:num_pages].long()
    keys = (
        key_cache[pages]
        .view(num_pages, num_kv_heads, head_dim, block_size)
        .permute(1, 0, 3, 2)
        .reshape(num_kv_heads, num_pages * block_size, head_dim)
    )
    values = (
        value_cache[pages]
        .permute(1, 0, 2, 3)
        .reshape(num_kv_heads, num_pages * block_size, head_dim)
    )
    return (
        keys[:, :length].unsqueeze(0).contiguous(),
        values[:, :length].unsqueeze(0).contiguous(),
    )


def _selection_mask(
    block_indices: torch.Tensor,
    positions: torch.Tensor,
    length: int,
    compress_ratio: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Additive [rows, length] mask of the tokens each row attends, plus a
    flag for rows that attend nothing. Mirrors qsa_sparse_attention_cpu."""
    rows, block_topk = block_indices.shape
    device = block_indices.device
    positions = positions.long()
    visible = positions + 1
    complete = torch.clamp(
        torch.minimum(
            visible // compress_ratio, positions.new_tensor(length // compress_ratio)
        ),
        max=block_topk,
    )
    groups = block_indices.long()
    group_ok = (torch.arange(block_topk, device=device) < complete.unsqueeze(1)) & (
        groups >= 0
    )
    if compress_ratio == 4:
        group_ok &= groups * compress_ratio + compress_ratio - 1 < length
    tokens = groups.unsqueeze(-1) * compress_ratio + torch.arange(
        compress_ratio, device=device
    )
    token_ok = group_ok.unsqueeze(-1) & (tokens < length)

    tail_offsets = torch.arange(compress_ratio - 1, device=device)
    tail_start = visible // compress_ratio * compress_ratio
    tail = tail_start.unsqueeze(1) + tail_offsets
    tail_ok = (tail_offsets < (visible - tail_start).unsqueeze(1)) & (tail < length)

    index = torch.cat((tokens.reshape(rows, -1), tail), dim=1)
    ok = torch.cat((token_ok.reshape(rows, -1), tail_ok), dim=1)
    mask = torch.full(
        (rows, length + 1), float("-inf"), dtype=torch.bfloat16, device=device
    )
    mask.scatter_(1, torch.where(ok, index, length), 0.0)
    mask = mask[:, :length]
    empty = ~ok.any(dim=1)
    mask[empty, 0] = 0.0
    return mask, empty


def qsa_sparse_prefill(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_indices: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    logical_positions: torch.Tensor,
    first_req: int,
    row_offset: int,
    compress_ratio: int,
    scale: float,
    output: torch.Tensor,
    use_zentorch: bool,
) -> None:
    """Attend prefill rows of requests [first_req, num_reqs).

    query, block_indices, logical_positions and output hold only the prefill
    rows; row i here is batch row row_offset + i. query_start_loc is in batch
    rows.
    """
    starts = query_start_loc.tolist()
    lengths = seq_lens.tolist()
    for req in range(first_req, len(starts) - 1):
        start, end = starts[req] - row_offset, starts[req + 1] - row_offset
        if end <= start:
            continue
        length = int(lengths[req])
        keys, values = _gather_history(key_cache, value_cache, block_table[req], length)
        for chunk_start in range(start, end, _MAX_QUERY_CHUNK):
            chunk_end = min(chunk_start + _MAX_QUERY_CHUNK, end)
            mask, empty = _selection_mask(
                block_indices[chunk_start:chunk_end],
                logical_positions[chunk_start:chunk_end],
                length,
                compress_ratio,
            )
            q = query[chunk_start:chunk_end].transpose(0, 1).unsqueeze(0).contiguous()
            out_rows = output[chunk_start:chunk_end]
            if use_zentorch:
                torch.ops.zentorch.zentorch_sdpa.out(
                    q,
                    keys,
                    values,
                    dropout_p=0.0,
                    is_causal=False,
                    attn_mask=mask,
                    scale=scale,
                    sliding_window_size=0,
                    out=out_rows.transpose(0, 1).unsqueeze(0),
                )
            else:
                attn = F.scaled_dot_product_attention(
                    q, keys, values, attn_mask=mask, scale=scale, enable_gqa=True
                )
                out_rows.copy_(attn[0].transpose(0, 1))
            if bool(empty.any()):
                out_rows[empty] = 0
