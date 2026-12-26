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
        blocks = pool.get_cached_block(block_hashes[i - 1], group_ids)
        if not blocks:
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


def find_cached_suffix(
    group: PrefixLookupGroup,
    pool: BlockPool,
    block_hashes: Sequence[BlockHash],
    start: int,
    end: int,
) -> list[list[KVCacheBlock]]:
    """Find each group's blocks from block `start` to token `end`, after any gap."""
    _, size, group_ids = group
    hash_size = pool.hash_block_size
    matches: list[list[KVCacheBlock]] = []
    for i in reversed(range(start, cdiv(end, size))):
        stop = (i + 1) * size
        key = block_hashes[min(stop, end) // hash_size - 1]
        blocks = pool.get_cached_block(key, group_ids)
        # A complete attention block also covers its shorter prefixes.
        if (
            not blocks
            and end < stop <= len(block_hashes) * hash_size
            and group.manager_cls.requires_full_context
        ):
            key = block_hashes[stop // hash_size - 1]
            blocks = pool.get_cached_block(key, group_ids)
        if not blocks:
            break
        matches.append(blocks)
    return matches[::-1]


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
    """Extend a verified prefix of `start` tokens through a cached window."""
    config, size, group_ids = group
    hash_size = pool.hash_block_size
    if not config.manager_cls.supports_fine_grained_hash_lookup:
        alignment = max(alignment, size)
    hit = round_down(end, alignment)
    first_checked_block = hit // size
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

        # On backoff, the new window overlaps the one we just checked.
        # Only probe the gap between the snapshot and that overlap.
        assert alignment % size == 0
        first = max(0, hit - context) // size
        count = hit // size
        stop = min(count, first_checked_block)
        first_checked_block = first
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
            # Every required block matched.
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
            blocks[:first_checked_block] = [pool.null_block] * first_checked_block
    return hit
