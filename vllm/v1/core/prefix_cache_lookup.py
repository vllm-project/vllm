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
    """Extend the known prefix at `start` through matching full-context blocks.

    A connector needs every block in the extension. When placing a checkpoint
    at a shared prefix, we only need its length, so we can probe at the hit
    alignment and skip the intervening blocks.
    """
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

    # With fine-grained hashes, the first missing full block can still
    # contain a cached prefix. Probe its interior from longest to shortest.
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

    The GPU cache uses CheckpointCache for prefix lookup when enabled and
    falls back to this function for configurations without checkpoint indexing.

    Full attention gives an upper bound in one forward scan. A shorter
    hit can reuse the same attention blocks, but it may require a different
    sliding window or Mamba state. Check those groups at the same boundary.

    Returns:
        Blocks by group, the common hit length and the number of additional
        shared tokens. Sparse retention can use the latter to place a
        checkpoint where two prompts diverge.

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
        hit = extend_group_hit(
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


def extend_group_hit(
    group: PrefixLookupGroup,
    pool: BlockPool,
    block_hashes: Sequence[BlockHash],
    start: int,
    end: int,
    alignment: int,
    num_request_tokens: int,
    blocks_by_group: list[list[KVCacheBlock]],
) -> int:
    """Extend one group's hit beyond the blocks supplied by a checkpoint."""
    config, size, group_ids = group
    if issubclass(config.manager_cls, FullAttentionManager):
        return extend_full_context_hit(
            group, pool, block_hashes, start, end, alignment, blocks_by_group
        )

    hash_size = pool.hash_block_size
    if not config.manager_cls.supports_fine_grained_hash_lookup:
        alignment = max(alignment, size)
    hit = round_down(end, alignment)

    # A single state needs one hash probe per boundary, even on a long miss.
    while hit > start:
        context = config.manager_cls.get_num_required_context_tokens(
            config.params, hit, num_request_tokens
        )
        if context != 1:
            break
        blocks = pool.get_cached_block(block_hashes[hit // hash_size - 1], group_ids)
        if blocks:
            index = (hit - 1) // size
            for gid, block in zip(group_ids, blocks):
                blocks_by_group[gid] = [pool.null_block] * index
                blocks_by_group[gid].append(block)
            return hit
        hit -= alignment

    # Check the oldest required block first. A miss rules out every
    # shorter prefix whose window includes that block.
    checked_from = cdiv(hit, size)
    while hit > start:
        first, count = group.get_required_context_block_range(hit, num_request_tokens)
        # Skip the overlap unless partial blocks can have different hashes.
        end_block = count if alignment < size else min(count, checked_from)
        checked_from = first
        for i in range(max(first, start // size), end_block):
            block_end = min(hit, (i + 1) * size)
            blocks = pool.get_cached_block(
                block_hashes[block_end // hash_size - 1], group_ids
            )
            if blocks is None:
                hit = (
                    hit - alignment
                    if alignment < size
                    else round_down(i * size, alignment)
                )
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
