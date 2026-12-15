# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefix cache lookups over request hashes at the hash block size."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import PrefixLookupGroup

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool


def split_lookup_groups(
    groups: list[PrefixLookupGroup],
) -> tuple[list[PrefixLookupGroup], list[PrefixLookupGroup]]:
    """Split lookup groups by whether they require full or limited context."""
    full_context, limited_context = [], []
    for group in groups:
        if issubclass(group.manager_cls, FullAttentionManager):
            full_context.append(group)
        else:
            limited_context.append(group)
    return full_context, limited_context


def extend_full_context_hit(
    group: PrefixLookupGroup,
    pool: BlockPool,
    block_hashes: Sequence[BlockHash],
    start: int,
    end: int,
    alignment: int,
    blocks_by_group: list[list[KVCacheBlock]] | None = None,
) -> int:
    """Extend a prefix by hash. Checkpoint placement only needs the boundary."""
    _, size, group_ids = group
    hash_size = pool.hash_block_size
    step = size if blocks_by_group is not None else max(size, alignment)
    stride = step // hash_size
    num_hashes = end // hash_size
    matched = start // step * stride
    for i in range(matched + stride, num_hashes + 1, stride):
        blocks = pool.get_cached_block(block_hashes[i - 1], group_ids)
        if not blocks:
            break
        if blocks_by_group is not None:
            if len(group_ids) == 1:
                blocks_by_group[group_ids[0]].append(blocks[0])
            else:
                for gid, block in zip(group_ids, blocks):
                    blocks_by_group[gid].append(block)
        matched = i

    # Only the next block can extend the prefix with a partial hit.
    if alignment < size:
        assert alignment == hash_size
        last = min(num_hashes, matched + stride - 1)
        for i in range(last, max(start // hash_size, matched), -1):
            blocks = pool.get_cached_block(block_hashes[i - 1], group_ids)
            if blocks:
                if blocks_by_group is not None:
                    for gid, block in zip(group_ids, blocks):
                        blocks_by_group[gid].append(block)
                matched = i
                break

    hit = max(start, round_down(matched * hash_size, alignment))
    if blocks_by_group is not None and (start % size or alignment > size):
        for gid in group_ids:
            blocks = blocks_by_group[gid]
            if start % size and hit > start:
                # The extension replaces the checkpoint's partial block.
                del blocks[start // size]
            del blocks[cdiv(hit, size) :]
    return hit


def find_longest_cache_hit(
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
    """Find the longest prefix by block hash for external KV stores.

    The GPU cache uses CheckpointCache for prefix lookup when enabled and
    falls back to this function for configurations without checkpoint indexing.

    Return blocks, resumable tokens and any extra shared prefix.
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

    if limited and hit:
        pool = pools[limited[0].group_ids[0]]
        hit, first_hit = match_limited_context(
            limited,
            pool,
            block_hashes,
            0,
            hit,
            alignment,
            num_request_tokens,
            blocks_by_group,
        )
        shared = max(shared, first_hit)

    # Truncate full-context hits to the common prefix.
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
            # A same-step block cannot be copied before the forward pass.
            key = block_hashes[hit // pool.hash_block_size - 1]
            cached = pool.get_cached_block(key, [gid])
            if cached and not pool.is_block_unmaterialized(cached[0]):
                blocks[-1] = cached[0]

    extra = shared - hit if limited else 0
    return tuple(blocks_by_group), hit, extra


def match_limited_context(
    groups: Sequence[PrefixLookupGroup],
    block_pool: BlockPool,
    block_hashes: Sequence[BlockHash],
    start: int,
    end: int,
    alignment: int,
    num_request_tokens: int,
    blocks_by_group: list[list[KVCacheBlock]],
) -> tuple[int, int]:
    """Find the latest common prefix and the first group's independent hit."""
    hash_block_size = block_pool.hash_block_size
    hit_length = end
    if len(groups) == 1:
        config, block_size, group_ids = groups[0]
        if not config.manager_cls.supports_fine_grained_hash_lookup:
            alignment = max(alignment, block_size)
            hit_length = round_down(end, alignment)

        # A single state needs one hash probe per boundary, even on a long miss.
        get_context = config.manager_cls.get_num_required_context_tokens
        while (
            hit_length > start
            and get_context(config.params, hit_length, num_request_tokens) == 1
        ):
            key = block_hashes[hit_length // hash_block_size - 1]
            blocks = block_pool.get_cached_block(key, group_ids)
            if blocks:
                index = (hit_length - 1) // block_size
                for gid, block in zip(group_ids, blocks):
                    blocks_by_group[gid] = [block_pool.null_block] * index
                    blocks_by_group[gid].append(block)
                return hit_length, hit_length
            hit_length -= alignment

    if hit_length <= start:
        return start, 0
    checked_from = [cdiv(hit_length, g.block_size) for g in groups]
    first_hit_length = 0
    group_idx = 0
    while hit_length > start and group_idx < len(groups):
        group = groups[group_idx]
        _, block_size, group_ids = group
        start_block, num_blocks = group.get_required_context_block_range(
            hit_length, num_request_tokens
        )
        start_block = max(start_block, start // block_size)
        # Skip blocks already checked in an overlapping window.
        # Partial checkpoints at the same block index have different hashes.
        end_block = (
            num_blocks
            if alignment < block_size
            else min(num_blocks, checked_from[group_idx])
        )
        # Probe the oldest required block first. A miss rules out every
        # shorter prefix that still includes that block in its window.
        checked_from[group_idx] = start_block
        for block_idx in range(start_block, end_block):
            block_end = min(hit_length, (block_idx + 1) * block_size)
            block_hash = block_hashes[block_end // hash_block_size - 1]
            blocks = block_pool.get_cached_block(block_hash, group_ids)
            if blocks is None:
                hit_length = (
                    hit_length - alignment
                    if alignment < block_size
                    else round_down(block_idx * block_size, alignment)
                )
                group_idx = 0
                break
            for gid, block in zip(group_ids, blocks):
                group_blocks = blocks_by_group[gid]
                if block_idx >= len(group_blocks):
                    missing = num_blocks - len(group_blocks)
                    group_blocks.extend([block_pool.null_block] * missing)
                group_blocks[block_idx] = block
        else:
            if group_idx == 0 and not first_hit_length:
                first_hit_length = hit_length
            group_idx += 1

    # Discard the unmatched suffix and pad any context the window skipped.
    hit_length = max(start, hit_length)
    for group in groups:
        count = cdiv(hit_length, group.block_size)
        for gid in group.group_ids:
            blocks = blocks_by_group[gid]
            del blocks[count:]
            if not blocks:
                blocks_by_group[gid] = [block_pool.null_block] * count
            elif start and hit_length > start:
                first, _ = group.get_required_context_block_range(
                    hit_length, num_request_tokens
                )
                blocks[:first] = [block_pool.null_block] * first
    return hit_length, first_hit_length
