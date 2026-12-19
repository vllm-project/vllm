# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefix cache lookups over request hashes at the hash block size."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock
from vllm.v1.kv_cache_interface import PrefixLookupGroup

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool


def split_lookup_groups(
    groups: list[PrefixLookupGroup],
) -> tuple[list[PrefixLookupGroup], list[PrefixLookupGroup]]:
    """Only limited-context groups need rechecking when the hit shrinks."""
    full_context, limited_context = [], []
    for group in groups:
        if group.manager_cls.requires_full_context:
            full_context.append(group)
        else:
            limited_context.append(group)
    return full_context, limited_context


def _find_partial_block(
    group: PrefixLookupGroup,
    pool: BlockPool,
    block_hashes: Sequence[BlockHash],
    start: int,
    end: int,
) -> tuple[int, list[KVCacheBlock]]:
    """Check only the first incomplete block. Partial hashes can have gaps."""
    _, size, group_ids = group
    hash_size = pool.hash_block_size
    next_block = (start // size + 1) * size
    last = min(end // hash_size, next_block // hash_size - 1, len(block_hashes))
    for i in range(last, start // hash_size, -1):
        if blocks := pool.get_cached_block(block_hashes[i - 1], group_ids):
            return i * hash_size, blocks
    return start, []


def find_shared_prefix(
    group: PrefixLookupGroup,
    pool: BlockPool,
    block_hashes: Sequence[BlockHash],
    start: int,
    end: int,
    alignment: int,
) -> int:
    """Find where to save state during prefill, probing only aligned boundaries."""
    _, size, group_ids = group
    hash_size = pool.hash_block_size
    step = max(alignment, size)
    hit = start
    for pos in range(round_down(start, step) + step, end + 1, step):
        if not pool.get_cached_block(block_hashes[pos // hash_size - 1], group_ids):
            break
        hit = pos
    if alignment < size:
        hit, _ = _find_partial_block(group, pool, block_hashes, hit, end)
    return hit


def extend_full_context_hit(
    group: PrefixLookupGroup,
    pool: BlockPool,
    block_hashes: Sequence[BlockHash],
    start: int,
    end: int,
    alignment: int,
    blocks_by_group: Sequence[list[KVCacheBlock]],
) -> int:
    """Extend the full-context blocks in place and return the aligned hit."""
    _, size, group_ids = group
    hash_size = pool.hash_block_size
    stride = size // hash_size
    num_hashes = min(end // hash_size, len(block_hashes))
    matched = start // size * stride
    matches: list[KVCacheBlock] = []
    for i in range(matched + stride, num_hashes + 1, stride):
        if not (blocks := pool.get_cached_block(block_hashes[i - 1], group_ids)):
            break
        matches.extend(blocks)
        matched = i
    hit = max(start, round_down(matched * hash_size, alignment))
    if alignment < size:
        hit, tail = _find_partial_block(group, pool, block_hashes, hit, end)
        matches.extend(tail)

    if hit > start:
        # Replace any partial tail and keep only blocks through the aligned hit.
        first = start // size
        width = len(group_ids)
        stop = (cdiv(hit, size) - first) * width
        for j, gid in enumerate(group_ids):
            blocks_by_group[gid][first:] = matches[j:stop:width]
    return hit


def lookup_cached_blocks(
    full: list[PrefixLookupGroup],
    limited: list[PrefixLookupGroup],
    block_hashes: Sequence[BlockHash],
    max_length: int,
    alignment: int,
    num_request_tokens: int,
    pools: Sequence[BlockPool],
    *,
    local: bool = False,
) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
    """Look up the longest common prefix by block hash for external KV stores.

    The GPU cache uses SnapshotCache for prefix lookup when enabled and
    falls back to this function for configurations without snapshot indexing.

    Full attention gives an upper bound in one forward scan. A shorter
    hit can reuse the same attention blocks, but it may require a different
    sliding window or Mamba state. Check those groups at the same boundary.

    Returns:
        Blocks by group, the common hit length and the number of additional
        shared tokens. Sparse retention can use the latter to place a
        snapshot where two prompts diverge.

    """
    if not pools:
        return (), max_length, 0
    hash_block_size = pools[0].hash_block_size
    hit = round_down(min(max_length, len(block_hashes) * hash_block_size), alignment)
    blocks_by_group: list[list[KVCacheBlock]] = [[] for _ in pools]
    shared = 0

    for group in full:
        pool = pools[group.group_ids[0]]
        hit = extend_full_context_hit(
            group, pool, block_hashes, 0, hit, alignment, blocks_by_group
        )
        shared = max(shared, hit)

    if len(pools) == 1 and full:
        return tuple(blocks_by_group), hit, 0

    # A shorter hit may need older window blocks. Recheck earlier groups
    # whenever a later group moves the boundary back.
    group_idx = 0
    while group_idx < len(limited):
        group = limited[group_idx]
        previous = hit
        hit = lookup_limited_context(
            group,
            pools[group.group_ids[0]],
            block_hashes,
            0,
            hit,
            alignment,
            num_request_tokens,
            blocks_by_group,
        )
        shared = max(shared, hit)
        if group_idx > 0 and hit < previous:
            group_idx = 0
        else:
            group_idx += 1

    # Truncate all full-context groups to the common prefix, keeping the
    # last physical block for a partial hit. HiSparse keeps its longer host
    # hit until external cache lookup completes.
    for group in full:
        if local and group.manager_cls.retains_longer_hit:
            continue
        count = cdiv(hit, group.block_size)
        for gid in group.group_ids:
            blocks = blocks_by_group[gid]
            del blocks[count:]
            if not local or hit % group.block_size == 0:
                continue
            pool = pools[gid]
            if not pool.is_block_unmaterialized(blocks[-1]):
                continue
            # A partial hit requires a copy before the forward pass. A block
            # scheduled this step has no data to copy yet, but a materialized
            # copy may already exist under the shorter prefix's hash.
            key = block_hashes[hit // pool.hash_block_size - 1]
            cached = pool.get_cached_block(key, [gid])
            if cached and not pool.is_block_unmaterialized(cached[0]):
                blocks[-1] = cached[0]

    extra = shared - hit if limited else 0
    return tuple(blocks_by_group), hit, extra


def lookup_limited_context(
    group: PrefixLookupGroup,
    pool: BlockPool,
    block_hashes: Sequence[BlockHash],
    start: int,
    end: int,
    alignment: int,
    num_request_tokens: int,
    blocks_by_group: list[list[KVCacheBlock]],
) -> int:
    """Find the longest hit whose required window is cached beyond `start`."""
    config, size, group_ids = group
    hash_size = pool.hash_block_size
    if not config.manager_cls.supports_fine_grained_hash_lookup:
        alignment = max(alignment, size)
    hit = round_down(end, alignment)
    checked_from = hit // size
    last_block_tokens = min(alignment, size)

    while hit > start:
        context = config.manager_cls.get_num_required_context_tokens(
            config.params, hit, num_request_tokens
        )
        # If the window fits in the last block, just probe the boundary hash.
        if 0 < context <= last_block_tokens:
            key = block_hashes[hit // hash_size - 1]
            blocks = pool.get_cached_block(key, group_ids)
            if not blocks:
                hit -= alignment
                continue
            index = (hit - 1) // size
            for gid, block in zip(group_ids, blocks):
                blocks_by_group[gid] = [pool.null_block] * index
                blocks_by_group[gid].append(block)
            return hit

        # Window lookups are block-aligned. Only check blocks between the
        # snapshot and the part already matched in a longer window.
        assert alignment % size == 0
        first = max(0, hit - context) // size
        count = hit // size
        stop = min(count, checked_from)
        checked_from = first
        for i in range(max(first, start // size), stop):
            key = block_hashes[(i + 1) * size // hash_size - 1]
            blocks = pool.get_cached_block(key, group_ids)
            if blocks is None:
                # Every shorter window containing this block also misses.
                hit = round_down(i * size, alignment)
                break
            for gid, block in zip(group_ids, blocks):
                group_blocks = blocks_by_group[gid]
                if i >= len(group_blocks):
                    group_blocks.extend([pool.null_block] * (count - len(group_blocks)))
                group_blocks[i] = block
        else:
            break

    # Keep block indices aligned with the request. For example, a 16-token
    # hit with 4-token blocks and an 8-token window starts with two nulls.
    hit = max(start, hit)
    count = cdiv(hit, size)
    for gid in group_ids:
        blocks = blocks_by_group[gid]
        del blocks[count:]
        if not blocks:
            blocks_by_group[gid] = [pool.null_block] * count
        elif start and hit > start:
            blocks[:checked_from] = [pool.null_block] * checked_from
    return hit
