# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch

from vllm.distributed.parallel_state import (
    get_pcp_group,
    get_tp_group,
)


class RankSegments(NamedTuple):
    """Contiguous query segments assigned to one rank, in execution order."""

    request_indices: np.ndarray
    offsets: np.ndarray
    lengths: np.ndarray

    def prepend_requests(self, lengths: np.ndarray) -> "RankSegments":
        """Keep leading requests whole on this rank."""
        n = len(lengths)
        return RankSegments(
            np.concatenate((np.arange(n), self.request_indices + n)),
            np.concatenate((np.zeros_like(lengths), self.offsets)),
            np.concatenate((lengths, self.lengths)),
        )

    def fill_query_start_loc(self, out: np.ndarray) -> None:
        """Write cumulative token counts, repeating the last for padded requests."""
        n = len(self.lengths)
        out[0] = 0
        np.cumsum(self.lengths, out=out[1 : n + 1])
        out[n + 1 :] = out[n]


@dataclass
class QueryPartition:
    """Query chunks indexed by [rank, request in batch order, chunk].

    Each rank gets one chunk per request for contiguous splits, two for zigzag.
    """

    request_order: np.ndarray
    offsets: np.ndarray
    lengths: np.ndarray

    @property
    def token_counts(self) -> np.ndarray:
        return self.lengths.sum(axis=(1, 2))

    def rank_segments(self, rank: int, *, merge_adjacent: bool = False) -> RankSegments:
        offsets, lengths = self.offsets[rank], self.lengths[rank]
        if merge_adjacent and lengths.shape[1] == 2:
            # Attention can process contiguous chunks as a single query.
            adjacent = offsets[:, 0] + lengths[:, 0] == offsets[:, 1]
            lengths = lengths.copy()
            lengths[adjacent, 0] += lengths[adjacent, 1]
            lengths[adjacent, 1] = 0
        req, chunk = np.nonzero(lengths)
        return RankSegments(
            self.request_order[req], offsets[req, chunk], lengths[req, chunk]
        )

    def token_ids(self, query_start_loc: np.ndarray) -> np.ndarray:
        if self.lengths.shape[2] == 1:
            # Concatenating contiguous shards preserves the input order.
            return np.arange(self.lengths.sum())
        starts = query_start_loc[self.request_order, None] + self.offsets
        lengths = self.lengths.ravel()
        local_starts = np.cumsum(lengths) - lengths
        return np.arange(lengths.sum()) + np.repeat(
            starts.ravel() - local_starts, lengths
        )


def contiguous_partition(query_lens: np.ndarray, world: int) -> QueryPartition:
    """Intersect each request with the padded token shards produced by sp_shard."""
    ends = np.cumsum(query_lens)
    chunk = -(-ends[-1] // world)
    bounds = np.arange(world + 1)[:, None] * chunk - (ends - query_lens)
    np.clip(bounds, 0, query_lens, out=bounds)
    return QueryPartition(
        np.arange(len(query_lens)),
        bounds[:-1, :, None],
        np.diff(bounds, axis=0)[:, :, None],
    )


def zigzag_partition(
    query_lens: np.ndarray,
    world: int,
    *,
    request_order: np.ndarray | None = None,
    pad: bool = False,
) -> QueryPartition:
    """Pair early and late chunks of each query to balance causal attention work.

    With four ranks, rank r gets chunks r and 7 - r::

        query: | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
        rank 0:  0                           7
        rank 1:      1                   6
        rank 2:          2           5
        rank 3:              3   4
    """
    if request_order is None:
        request_order = np.arange(len(query_lens))
    else:
        query_lens = query_lens[request_order]
    n = 2 * world
    # Splitting a rounded-up span gives fixed-width chunks. Clip away padding.
    span = ((query_lens + n - 1) // n) * n if pad else query_lens
    bounds = np.arange(n + 1, dtype=np.int32)[:, None] * span // n
    np.minimum(bounds, query_lens, out=bounds)
    ranks = np.arange(world)
    chunks = np.stack((ranks, n - 1 - ranks), axis=1)
    offsets = bounds[chunks].transpose(0, 2, 1)
    lengths = np.diff(bounds, axis=0)[chunks].transpose(0, 2, 1)
    return QueryPartition(request_order, offsets, lengths)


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
