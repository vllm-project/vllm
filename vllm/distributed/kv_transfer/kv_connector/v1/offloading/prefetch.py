# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefetch hints: warm the primary tier with offloaded KV before its request.

A prefetch hint names block hashes whose KV already lives in an offloading tier.
The connector turns them into keys and positions and hands those to the
manager's prefetch(), which owns the job: it converges their lookup, promotes
secondary-tier chunks into the primary tier while the request that will hit
them is still on its way, and closes the job. That request then finds them
resident and loads them through the ordinary load path.

Only the arithmetic lives here so it can be tested without an engine: which
offload keys a hint names, and where each chunk ends.
"""

from collections.abc import Callable, Mapping

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.state import (
    _ChunkKeys,
)
from vllm.v1.kv_hints import KvHintsEnvelope
from vllm.v1.kv_offload.base import OffloadKey
from vllm.v1.kv_offload.cpu.hints import parse_cpu_actions


def decode_prefetch_hashes(
    envelope: KvHintsEnvelope | None,
) -> tuple[bytes, ...]:
    """Block hashes named by a `cpu.prefetch` action of this envelope.

    Returns an empty tuple when the envelope carries no prefetch action, which
    is the common case: hints are usually for the request itself.
    """
    if not isinstance(envelope, KvHintsEnvelope):
        return ()
    for block_hashes in parse_cpu_actions(envelope, None).prefetches:
        return block_hashes
    return ()


def plan_prefetch(
    block_hashes: tuple[bytes, ...],
    *,
    tokens_per_hash: int,
    hashes_per_chunk: Mapping[int, int],
    load_window: Callable[[int, int], int | None] | None = None,
) -> tuple[tuple[OffloadKey, ...], tuple[int, ...]] | None:
    """Turn hinted block hashes into offload keys and positions, or None.

    A chunk is keyed by the hash of its last block, so a group with a stride of
    `stride` names hashes `stride-1`, `2*stride-1`, ... A trailing partial
    chunk, if any, is dropped: its KV was never keyed and can never be a hit.
    Groups with different strides share the longest prefix they both cover, and
    a group that loads only its trailing window keys only those chunks.

    Args:
        block_hashes: Hashes of the hinted prefix, in token order.
        tokens_per_hash: Tokens covered by one hash.
        hashes_per_chunk: Chunk stride of each KV cache group.
        load_window: Maps a group and the prefix's token length to the number
            of trailing chunks a load to that prefix reads. None entries and
            an absent callback mean the group reads every chunk.

    Returns:
        The offload key of every group's chunk and its end-token position,
        parallel and in group order, or None when no group has a whole chunk.

    """
    if not block_hashes or tokens_per_hash <= 0 or not hashes_per_chunk:
        return None
    if any(stride <= 0 for stride in hashes_per_chunk.values()):
        return None
    num_hashes = min(
        len(block_hashes) // stride * stride for stride in hashes_per_chunk.values()
    )
    if num_hashes <= 0:
        return None
    kept = block_hashes[:num_hashes]
    prefix_tokens = num_hashes * tokens_per_hash
    keys: list[OffloadKey] = []
    positions: list[int] = []
    for group_idx, stride in hashes_per_chunk.items():
        num_chunks = num_hashes // stride
        window = load_window(group_idx, prefix_tokens) if load_window else None
        first_chunk = max(0, num_chunks - window) if window is not None else 0
        keys.extend(_ChunkKeys(kept, group_idx, stride)[first_chunk:])
        positions.extend(
            (chunk_idx + 1) * stride * tokens_per_hash
            for chunk_idx in range(first_chunk, num_chunks)
        )
    return tuple(keys), tuple(positions)
