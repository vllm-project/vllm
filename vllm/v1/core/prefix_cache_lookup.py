# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefix cache lookups over request hashes at the hash block size."""

from collections.abc import Sequence

from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    DFlashSlidingWindowManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import PrefixLookupGroup


def split_lookup_groups(
    groups: list[PrefixLookupGroup],
) -> tuple[list[PrefixLookupGroup], list[PrefixLookupGroup]]:
    """Separate groups that need the entire prefix from those that need a tail."""
    full_attention, state = [], []
    for group in groups:
        if issubclass(group.manager_cls, FullAttentionManager):
            full_attention.append(group)
        else:
            state.append(group)
    return full_attention, state


def find_group_cache_hit(
    group: PrefixLookupGroup,
    block_pool: BlockPool,
    block_hashes: Sequence[BlockHash],
    max_length: int,
    alignment_tokens: int,
    num_request_tokens: int | None = None,
) -> tuple[tuple[list[KVCacheBlock], ...], int]:
    """Look up one group independently, returning blocks in group ID order."""
    if issubclass(group.manager_cls, FullAttentionManager):
        return find_full_attention_hit(
            group, block_pool, block_hashes, max_length, alignment_tokens
        )

    if not group.manager_cls.supports_fine_grained_hash_lookup:
        alignment_tokens = max(alignment_tokens, group.block_size)
    blocks, hit_length, _ = find_common_state_hit(
        [group],
        block_pool,
        block_hashes,
        max_length,
        alignment_tokens,
        max_length if num_request_tokens is None else num_request_tokens,
    )
    return tuple(blocks.values()), hit_length


def find_full_attention_hit(
    group: PrefixLookupGroup,
    block_pool: BlockPool,
    block_hashes: Sequence[BlockHash],
    max_length: int,
    alignment_tokens: int,
    start: int = 0,
) -> tuple[tuple[list[KVCacheBlock], ...], int]:
    """Scan full blocks from a known boundary, then probe the first partial block."""
    _, block_size, group_ids = group
    hash_block_size = block_pool.hash_block_size
    stride = block_size // hash_block_size
    num_hashes = min(len(block_hashes), max_length // hash_block_size)
    hit_blocks: tuple[list[KVCacheBlock], ...] = tuple([] for _ in group_ids)
    # The last chained hash in each physical block identifies its entire prefix.
    for i in range((start + 1) * stride - 1, num_hashes, stride):
        blocks = block_pool.get_cached_block(block_hashes[i], group_ids)
        if not blocks:
            break
        for row, block in zip(hit_blocks, blocks):
            row.append(block)
    hit_length = (start + len(hit_blocks[0])) * block_size

    if alignment_tokens < block_size:
        assert alignment_tokens == hash_block_size
        # Only interior boundaries of the next block can extend the hit.
        first = hit_length // hash_block_size
        end = min(first + stride - 1, num_hashes)
        for i in range(end - 1, first - 1, -1):
            blocks = block_pool.get_cached_block(block_hashes[i], group_ids)
            if blocks:
                for row, block in zip(hit_blocks, blocks):
                    row.append(block)
                return hit_blocks, (i + 1) * hash_block_size
    elif hit_length % alignment_tokens:
        hit_length = round_down(hit_length, alignment_tokens)
        num_blocks = cdiv(hit_length, block_size) - start
        for row in hit_blocks:
            del row[num_blocks:]
    return hit_blocks, hit_length


def get_first_required_block(
    group: PrefixLookupGroup, hit_length: int, num_request_tokens: int
) -> int:
    """Return the first block needed to resume at the cache hit position."""
    config, block_size, _ = group
    params = config.params
    if isinstance(params, DFlashSlidingWindowManager.Params):
        reach = config.manager_cls.sliding_window_reach(config)
        return max(0, num_request_tokens - reach) // block_size
    if isinstance(params, SlidingWindowManager.Params):
        return max(0, hit_length - max(1, params.sliding_window - 1)) // block_size
    if isinstance(params, ChunkedLocalAttentionManager.Params):
        return round_down(hit_length, params.attention_chunk_size) // block_size
    assert isinstance(params, MambaManager.Params)
    return (hit_length - 1) // block_size


def find_common_state_hit(
    groups: list[PrefixLookupGroup],
    block_pool: BlockPool,
    block_hashes: Sequence[BlockHash],
    max_length: int,
    alignment_tokens: int,
    num_request_tokens: int,
    min_length: int = 0,
) -> tuple[dict[int, list[KVCacheBlock]], int, int]:
    """Return the common cache hit and the first group's independent hit length."""
    hash_block_size = block_pool.hash_block_size
    hit_length = round_down(
        min(max_length, len(block_hashes) * hash_block_size), alignment_tokens
    )
    hit_blocks: dict[int, list[KVCacheBlock]] = {}
    checked_from = [cdiv(hit_length, g.block_size) for g in groups]
    first_hit_length = 0
    group_idx = 0
    while hit_length > min_length and group_idx < len(groups):
        group = groups[group_idx]
        _, block_size, group_ids = group
        start_block = get_first_required_block(group, hit_length, num_request_tokens)
        num_blocks = cdiv(hit_length, block_size)
        # Skip blocks already checked in an overlapping window.
        # Partial checkpoints at the same block index have different hashes.
        end_block = (
            num_blocks
            if alignment_tokens < block_size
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
                    hit_length - alignment_tokens
                    if alignment_tokens < block_size
                    else round_down(block_idx * block_size, alignment_tokens)
                )
                group_idx = 0
                break
            for group_id, block in zip(group_ids, blocks):
                if group_id not in hit_blocks:
                    hit_blocks[group_id] = [block_pool.null_block] * num_blocks
                hit_blocks[group_id][block_idx] = block
        else:
            if group_idx == 0 and not first_hit_length:
                first_hit_length = hit_length
            group_idx += 1

    if min_length and hit_length <= min_length:
        return {}, min_length, first_hit_length

    for _, block_size, group_ids in groups:
        num_blocks = cdiv(hit_length, block_size)
        for group_id in group_ids:
            if group_id in hit_blocks:
                del hit_blocks[group_id][num_blocks:]
            else:
                hit_blocks[group_id] = [block_pool.null_block] * num_blocks
    return hit_blocks, hit_length, first_hit_length
