# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Consistency checks shared by the CPU and end-to-end snapshot tests."""

from collections import Counter

from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    get_group_id,
    make_block_hash_with_group_id,
)
from vllm.v1.core.snapshot_prefix_cache import SnapshotCache


def check_cache(cache: SnapshotCache, quiescent: bool = False) -> None:
    """Check ownership, including reusable free blocks that still have a hash."""
    layout = cache.layout
    positions: dict[BlockHash, list[int]] = {}
    for node in cache.nodes.values():
        assert node.root is not None and cache.roots[node.root.key] is node.root
        positions.setdefault(node.root.key, []).append(node.position)
    assert {key: root.positions for key, root in cache.roots.items()} == {
        key: sorted(p) for key, p in positions.items()
    }
    candidates = Counter(cache.eviction)
    holds: Counter[int] = Counter()
    for key, node in cache.nodes.items():
        assert node.alive and node.key == key
        parent = node.parent
        assert parent is not None and parent.alive and key in parent.children
        assert parent.position < node.position
        children = [cache.nodes[child] for child in node.children]
        assert all(child.parent is node for child in children)
        assert node.position % layout.alignment == 0
        for gid in layout.prefix_group_ids:
            bs = layout.block_sizes[gid]
            start = parent.position // bs if parent is not None else 0
            end = node.position // bs
            first = node.start[gid]
            for k, block in enumerate(node.blocks[gid], first):
                holds[id(block)] += 1
                assert block.block_hash is not None
                assert get_group_id(block.block_hash) == gid
                if (k + 1) * bs <= node.position:
                    assert block.block_hash_num_tokens == (k + 1) * bs
                else:
                    tail = make_block_hash_with_group_id(node.key, gid)
                    keys = cache.pools[gid].block_keys(block)
                    assert tail in keys, "unkeyed tail"
            if node.resumable:
                needed = layout.first_needed(gid, node.position)
                assert first <= start or first == needed
                # The blocks above are there, and all are the right ones.
                table = cache.restore(node)[gid]
                assert len(table) == cdiv(node.position, bs)
                for k, block in enumerate(table):
                    assert block.is_null == (k < needed)
                    if needed <= k < end:
                        assert block.block_hash_num_tokens == (k + 1) * bs
            elif gid in layout.state_groups and node.blocks[gid]:
                # Kept for a snapshot below only.
                assert first >= min(child.need[gid] for child in children)
        for gid in layout.tail_groups:
            start = parent.position if parent is not None else 0
            for block in node.blocks[gid]:
                holds[id(block)] += 1
                assert block.block_hash is not None
                assert get_group_id(block.block_hash) == gid
                assert block.block_hash_num_tokens is not None
                assert start < block.block_hash_num_tokens <= node.position
        assert node.resumable or node.pins or node.children or any(node.blocks)
        # Without a request, only forks and KV-only tails are not resumable.
        assert node.resumable or node.pins or len(node.children) != 1
        if node.resumable and not node.pins and not candidates[node]:
            assert not list(cache.spare(node, layout.prefix_group_ids))
        else:
            assert candidates[node] == (
                not node.pins and (node.resumable or not node.children)
            )
    blocks = []
    idle_ids = []
    for pool in dict.fromkeys(cache.pools):
        assert hasattr(pool, "blocks") and isinstance(pool.blocks, list)
        blocks += pool.blocks
        # Held idle blocks may be linked in a queue of their own.
        idle_ids += map(id, pool.iter_cached_idle_blocks())
        # A lazy store is offered every idle block of the pool once.
        offered = list(pool.iter_idle_blocks(pool.get_num_free_blocks()))
        assert len(set(map(id, offered))) == pool.get_num_free_blocks()
        for block in offered:
            assert pool.blocks[block.block_id] is block, "block in another pool"
    held_idle = set(idle_ids)
    idle = set()
    for block in blocks:
        assert block.cache_ref_cnt == holds[id(block)]
        if block.ref_cnt or block.is_null:
            continue
        # An idle block is queued (uncached) or held, never both.
        queued = block.prev_free_block is not None and id(block) not in held_idle
        assert queued != bool(block.cache_ref_cnt), f"lost block: {block}"
        if not queued:
            idle.add(id(block))
    assert idle == held_idle and len(idle) == len(idle_ids)
    if not cache.layout.pending_group_ids:
        assert not cache.eviction.deprioritized
    assert all(node.alive and count == 1 for node, count in candidates.items())
    uses = [node.last_use for node in cache.eviction.lru]
    assert uses == sorted(uses), "LRU out of recency order"
    pins = Counter(cache.tips.values())
    for node in cache.nodes.values():
        assert node.pins == pins[node]
    if quiescent:
        assert not cache.tips and not cache.remote_state and not cache.resumed
        assert not cache.loads and not cache.pending_loads
