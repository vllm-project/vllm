# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import NamedTuple

import numpy as np
import torch

from vllm.distributed.parallel_state import (
    get_pcp_group,
    get_tp_group,
)


class QuerySegment(NamedTuple):
    """`length` tokens of a request's query, starting at its token `offset`."""

    request_index: int
    offset: int
    length: int


def query_segments(
    starts: np.ndarray, ends: np.ndarray, request_order: np.ndarray | None = None
) -> list[QuerySegment]:
    """Non-empty slices `starts[request, i]:ends[request, i]` of each query."""
    requests = range(len(starts)) if request_order is None else request_order.tolist()
    starts, ends = starts.tolist(), ends.tolist()
    return [
        QuerySegment(request, start, end - start)
        for request in requests
        for start, end in zip(starts[request], ends[request])
        if start < end
    ]


def segment_token_ids(
    segments: list[QuerySegment], query_start_loc: np.ndarray
) -> np.ndarray:
    """Batch token ids of `segments`, concatenated."""
    requests, offsets, lengths = np.array(segments, dtype=np.int64).reshape(-1, 3).T
    local_starts = np.cumsum(lengths) - lengths
    token_ids = np.repeat(query_start_loc[requests] + offsets - local_starts, lengths)
    token_ids += np.arange(len(token_ids))
    return token_ids


def contiguous_partition(
    query_lens: np.ndarray, world: int
) -> list[list[QuerySegment]]:
    """Intersect each request with the padded token shards produced by sp_shard.

    Returns segments indexed by `[rank][segment]`.
    """
    query_ends = np.cumsum(query_lens)
    query_starts = query_ends - query_lens
    shard_bounds = np.arange(world + 1)[:, None] * -(-query_ends[-1] // world)
    bounds = np.clip(shard_bounds - query_starts, 0, query_lens)[:, :, None]
    return [query_segments(bounds[rank], bounds[rank + 1]) for rank in range(world)]


def zigzag_partition(
    query_lens: np.ndarray,
    world: int,
    distribute_evenly: bool = True,
    replicated_mask: np.ndarray | bool = False,
    request_order: np.ndarray | None = None,
) -> list[list[QuerySegment]]:
    """Pair early and late chunks of each query to balance causal attention work.

    With four ranks, rank r gets chunks r and 7 - r::

        query: | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
        rank 0:  0                           7
        rank 1:      1                   6
        rank 2:          2           5
        rank 3:              3   4

    With `distribute_evenly`, chunk lengths differ by at most one token. Without
    it, chunks are full-sized until the query runs out, so only the last ones
    are short or empty.

    Requests in `replicated_mask` are not split: every rank gets the full query.

    Returns segments indexed by `[rank][segment]`, with each rank's requests in
    `request_order`, or in batch order by default.
    """
    query_lens = query_lens[:, None]
    num_chunks = np.where(replicated_mask, 1, 2 * world)[..., None]
    padded_lens = query_lens
    if not distribute_evenly:
        padded_lens = -(-query_lens // num_chunks) * num_chunks

    segments_by_rank = []
    for rank in range(world):
        # A replicated query is not cut: chunk 0 is all of it and chunk 1 is empty.
        chunks = np.where(num_chunks == 1, [0, 1], [rank, 2 * world - 1 - rank])
        starts = np.minimum(chunks * padded_lens // num_chunks, query_lens)
        ends = np.minimum((chunks + 1) * padded_lens // num_chunks, query_lens)
        segments_by_rank.append(query_segments(starts, ends, request_order))
    return segments_by_rank


def _gather_prefill_cache_inputs(
    tensors: tuple[torch.Tensor, ...],
    slot_mapping: torch.Tensor,
    num_decode_tokens: int,
    shard_decode_requests: bool = False,
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    """Gather PCP cache inputs while preserving replicated KV-cache state.

    PCP-only execution shards decode requests across ranks. In that mode each
    rank must gather the other owners' decode KV as well as partitioned prefill
    KV so every PCP rank retains a complete cache replica. DCP execution keeps
    decode requests replicated and uses the legacy prefill-only gather.
    """
    local_num_tokens = tensors[0].shape[0]
    assert all(tensor.shape[0] == local_num_tokens for tensor in tensors)
    assert 0 <= num_decode_tokens <= local_num_tokens

    pcp_group = get_pcp_group()
    pcp_size = pcp_group.world_size
    assert slot_mapping.shape[0] >= pcp_size * local_num_tokens
    gathered_slot_mapping = slot_mapping[: pcp_size * local_num_tokens]
    if shard_decode_requests:
        gathered_inputs = tuple(
            pcp_group.all_gather(tensor.contiguous(), dim=0) for tensor in tensors
        )
        return gathered_inputs, gathered_slot_mapping

    if num_decode_tokens == local_num_tokens:
        return tensors, slot_mapping[:num_decode_tokens]

    gathered_prefills = tuple(
        pcp_group.all_gather(tensor[num_decode_tokens:].contiguous(), dim=0)
        for tensor in tensors
    )
    if num_decode_tokens == 0:
        return gathered_prefills, gathered_slot_mapping

    cache_inputs = tuple(
        torch.cat((tensor[:num_decode_tokens], gathered_prefill), dim=0)
        for tensor, gathered_prefill in zip(tensors, gathered_prefills)
    )
    rank_slot_mappings = gathered_slot_mapping.view(pcp_size, local_num_tokens)
    cache_slot_mapping = torch.cat(
        (
            rank_slot_mappings[0, :num_decode_tokens],
            rank_slot_mappings[:, num_decode_tokens:].flatten(),
        )
    )
    return cache_inputs, cache_slot_mapping


def maybe_gather_mla_latent_cache_inputs(
    kv_c_normed: torch.Tensor,
    k_pe: torch.Tensor,
    slot_mapping: torch.Tensor | None,
    num_decode_tokens: int | None,
    pcp_partitioned: bool,
    pcp_shard_decode_requests: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Return the MLA KV-cache inputs of one forward.

    `pcp_partitioned` indicates whether this forward's tokens and slot mapping
    are partitioned across PCP ranks.
    """
    if not pcp_partitioned or num_decode_tokens is None:
        if slot_mapping is not None and kv_c_normed.shape[0] > slot_mapping.shape[0]:
            num_slots = slot_mapping.shape[0]
            return kv_c_normed[:num_slots], k_pe[:num_slots], slot_mapping
        return kv_c_normed, k_pe, slot_mapping
    assert slot_mapping is not None
    num_tokens = kv_c_normed.shape[0]
    k_pe_flat = k_pe.reshape(num_tokens, -1)
    (cache_kv_c, cache_k_pe_flat), cache_slot_mapping = _gather_prefill_cache_inputs(
        (kv_c_normed, k_pe_flat),
        slot_mapping,
        num_decode_tokens,
        pcp_shard_decode_requests,
    )
    cache_k_pe = cache_k_pe_flat.view(-1, *k_pe.shape[1:])
    return cache_kv_c, cache_k_pe, cache_slot_mapping


def maybe_gather_indexer_k(
    k: torch.Tensor,
    slot_mapping: torch.Tensor,
    num_decode_tokens: int,
    pcp_partitioned: bool,
    pcp_shard_decode_requests: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the indexer K-cache inputs of one forward."""
    if not pcp_partitioned:
        if k.shape[0] > slot_mapping.shape[0]:
            k = k[: slot_mapping.shape[0]]
        return k, slot_mapping
    (cache_k,), cache_slot_mapping = _gather_prefill_cache_inputs(
        (k,),
        slot_mapping,
        num_decode_tokens,
        pcp_shard_decode_requests,
    )
    return cache_k, cache_slot_mapping


def sync_replicated_decode_rows(
    tensors: tuple[torch.Tensor | None, ...], num_decode_tokens: int
) -> None:
    """Overwrite every PCP rank's decode rows with PCP rank 0's.

    Under PCP+DCP each decode runs on every PCP rank. The copies are not
    bitwise reproducible across ranks and drift apart layer by layer, while DCP
    attends with each rank's own query and writes each decode token's KV from
    its owner's copy. Rank 0's copy is the one that is sampled.
    """
    present = [t for t in tensors if t is not None]
    rows = torch.cat([t[:num_decode_tokens] for t in present], dim=-1)
    get_pcp_group().broadcast(rows, src=0)
    for t, r in zip(present, rows.split([t.shape[-1] for t in present], dim=-1)):
        t[:num_decode_tokens].copy_(r)


def finalize_mla_pcp_decode(
    output: torch.Tensor,
    num_heads: int,
) -> torch.Tensor:
    if output.shape[1] < num_heads:
        output = get_pcp_group().all_gather(output, dim=1)
    elif output.shape[1] > num_heads:
        head_start = get_tp_group().rank_in_group * num_heads
        output = output[:, head_start : head_start + num_heads]
    return output
