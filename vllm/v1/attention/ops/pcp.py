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


def segment_token_ids(
    segments: list[QuerySegment], query_start_loc: np.ndarray
) -> np.ndarray:
    """Batch token ids of `segments`, concatenated."""
    requests, offsets, lengths = np.array(segments, dtype=np.int64).reshape(-1, 3).T
    local_starts = np.cumsum(lengths) - lengths
    token_ids = np.repeat(query_start_loc[requests] + offsets - local_starts, lengths)
    token_ids += np.arange(len(token_ids))
    return token_ids


def zigzag_partition(
    query_lens: np.ndarray,
    world: int,
    distribute_evenly: bool = True,
    replicated_mask: np.ndarray | bool = False,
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

    Returns segments indexed by `[rank][segment]`, in batch order.
    """
    if not query_lens.any():
        return [[] for _ in range(world)]
    starts, ends = _zigzag_ranges(query_lens, world, distribute_evenly, replicated_mask)
    return _query_segments(starts, ends)


def _zigzag_ranges(
    query_lens: np.ndarray,
    world: int,
    distribute_evenly: bool,
    replicated_mask: np.ndarray | bool,
) -> tuple[np.ndarray, np.ndarray]:
    query_lens = query_lens[:, None]
    num_chunks = np.where(replicated_mask, 1, 2 * world)[..., None]
    padded_lens = query_lens
    if not distribute_evenly:
        padded_lens = -(-query_lens // num_chunks) * num_chunks

    # A replicated query is not cut: chunk 0 is all of it and chunk 1 is empty.
    ranks = np.arange(world)[:, None, None]
    rank_chunks = np.concatenate((ranks, 2 * world - 1 - ranks), axis=-1)
    chunks = np.where(num_chunks == 1, [0, 1], rank_chunks)
    starts = np.minimum(chunks * padded_lens // num_chunks, query_lens)
    ends = np.minimum((chunks + 1) * padded_lens // num_chunks, query_lens)
    return starts, ends


def _query_segments(starts: np.ndarray, ends: np.ndarray) -> list[list[QuerySegment]]:
    segments_by_rank: list[list[QuerySegment]] = [[] for _ in range(len(starts))]
    rank, request, chunk = np.nonzero(starts < ends)
    offsets = starts[rank, request, chunk]
    lengths = ends[rank, request, chunk] - offsets
    for owner, *segment in np.stack((rank, request, offsets, lengths), 1).tolist():
        segments_by_rank[owner].append(QuerySegment(*segment))
    return segments_by_rank


def sparse_zigzag_partition(
    query_lens: np.ndarray,
    context_lens: np.ndarray,
    replicated_mask: np.ndarray,
    decode_tokens: np.ndarray,
    topk: int,
) -> list[list[QuerySegment]]:
    """Reassign whole zigzag pairs to balance visible keys across PCP ranks."""
    world = len(decode_tokens)
    if not query_lens.any():
        return [[] for _ in range(world)]
    starts, ends = _zigzag_ranges(query_lens, world, False, replicated_mask)

    # Prefix sum of min(position + 1, topk) at each segment boundary.
    def work_before(offsets: np.ndarray) -> np.ndarray:
        pos = offsets + context_lens[:, None]
        n = np.minimum(pos, topk)
        return n * (n + 1) // 2 + (pos - n) * topk

    work = (work_before(ends) - work_before(starts)).sum(axis=2)
    tokens = (ends - starts).sum(axis=2)
    skew = np.ptp(work, axis=0)
    spread = np.ptp(tokens, axis=0)
    movable = ((skew > 0) | (spread > 0)) & ~replicated_mask
    if not movable.any():
        return _query_segments(starts, ends)
    token_cap = (tokens.sum(axis=1) + decode_tokens).max()
    rank_work = work[:, ~movable].sum(axis=1) + decode_tokens * topk
    rank_tokens = tokens[:, ~movable].sum(axis=1) + decode_tokens
    order = np.lexsort((-spread, -skew))
    order = order[movable[order]]
    # With an odd number of similarly skewed queries, matching the first two
    # exactly leaves the third unopposed. Stagger the second by half a world.
    heavy = np.count_nonzero(2 * skew[order] > skew[order[0]])
    stagger = heavy >= 3 and heavy % 2 == 1
    for j, i in enumerate(order):
        pairs = np.lexsort((tokens[:, i], work[:, i]))
        if stagger and j == 1:
            ranks = np.roll(np.lexsort((rank_tokens, rank_work)), -(world // 2))
        else:
            ranks = np.lexsort((-rank_tokens, -rank_work))
        starts[ranks, i] = starts[pairs, i]
        ends[ranks, i] = ends[pairs, i]
        rank_work[ranks] += work[pairs, i]
        rank_tokens[ranks] += tokens[pairs, i]
    if rank_tokens.max() > token_cap:
        starts, ends = _zigzag_ranges(query_lens, world, False, replicated_mask)
    return _query_segments(starts, ends)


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
    kv_dim = kv_c_normed.shape[-1]
    pe_dim = k_pe_flat.shape[-1]
    packed_dim = kv_dim + pe_dim
    elem_size = kv_c_normed.element_size()
    needed_bytes = (kv_c_normed.storage_offset() + num_tokens * packed_dim) * elem_size
    # When kv_c_normed and k_pe are adjacent slices of one packed [N, kv + pe]
    # buffer (and its storage covers the tail, unlike a sliced weak-ref view),
    # gather the packed buffer in a single collective instead of two.
    if (
        kv_c_normed.stride(0) == packed_dim
        and kv_c_normed.stride(1) == 1
        and k_pe_flat.stride(0) == packed_dim
        and k_pe_flat.stride(1) == 1
        and k_pe_flat.data_ptr() == kv_c_normed.data_ptr() + kv_dim * elem_size
        and kv_c_normed.untyped_storage().nbytes() >= needed_bytes
    ):
        packed = kv_c_normed.as_strided((num_tokens, packed_dim), (packed_dim, 1))
        (gathered,), cache_slot_mapping = _gather_prefill_cache_inputs(
            (packed,),
            slot_mapping,
            num_decode_tokens,
            pcp_shard_decode_requests,
        )
        return (
            gathered[:, :kv_dim],
            gathered[:, kv_dim:].view(-1, *k_pe.shape[1:]),
            cache_slot_mapping,
        )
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
