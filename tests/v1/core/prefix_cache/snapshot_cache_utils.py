# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Consistency checks shared by the CPU and end-to-end snapshot tests."""

from collections import Counter, defaultdict

from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import get_group_id, make_block_hash_with_group_id
from vllm.v1.core.snapshot_prefix_cache import SnapshotCache


def check_cache(cache: SnapshotCache, quiescent: bool = False) -> None:
    """Check the tree, the eviction order and who holds each block."""
    layout = cache.layout
    candidates = Counter(cache.eviction)
    pins = Counter(cache.tips.values())
    holds: Counter[int] = Counter()
    positions = defaultdict(list)
    in_ranges: Counter = Counter()
    for key, node in cache.nodes.items():
        parent = node.parent
        assert node.alive and node.key == key and node.pins == pins[node]
        assert parent.alive and key in parent.children
        assert parent.position < node.position and node.position % layout.alignment == 0
        assert all(cache.nodes[child].parent is node for child in node.children)
        # Attention alone needs no saved positions: a node has all that it covers.
        positions[node.root] += [] if layout.ranges else [node.position]
        if layout.ranges:
            first = parent.position + layout.alignment
            assert key == cache._key_at(node, first)
            for gid in layout.kv_group_ids:
                size = layout.block_sizes[gid]
                assert node.start[gid] == parent.position // size
                assert len(node.blocks[gid]) == node.position // size - node.start[gid]
                # Prompts can share smaller blocks without sharing a boundary.
                step = layout.alignment // size
                in_ranges.update(
                    b.block_hash for b in node.blocks[gid][step - 1 :: step]
                )
        assert not any(node.blocks[gid] for gid in layout.tail_groups)
        for gid in layout.prefix_group_ids:
            for block in node.blocks[gid]:
                holds[id(block)] += 1
                assert get_group_id(block.block_hash) == gid
            size = layout.block_sizes[gid]
            for i, block in enumerate(node.blocks[gid], node.start[gid] + 1):
                if i * size <= node.position:
                    assert block.block_hash_num_tokens == i * size
                else:
                    tail = make_block_hash_with_group_id(node.key, gid)
                    assert tail in cache.pools[gid].block_keys(block)
            if node.resumable:
                # The chain has every block that a hit needs, and the right ones.
                table = cache.restore(node, [gid])[gid]
                needed = layout.first_needed(gid, node.position)
                assert len(table) == cdiv(node.position, size)
                assert all(b.is_null == (i < needed) for i, b in enumerate(table))
                full = table[needed : node.position // size]
                for i, block in enumerate(full, needed + 1):
                    assert block.block_hash_num_tokens == i * size
        # Without a request, only forks and KV-only tails are not resumable.
        assert node.resumable or node.pins or len(node.children) != 1
        assert node.resumable or node.pins or node.children or any(node.blocks)
        if num_queued := candidates.pop(node, 0):
            assert num_queued == 1
            assert not node.pins or layout.saves_newer_states
            assert node.resumable or not node.children
            if not (node.children or node.pins):
                assert node in cache.eviction.leaves
        elif not node.pins:
            assert not list(cache.spare(node, layout.prefix_group_ids))
    assert not candidates, "a candidate is not in the tree"
    assert set(in_ranges.values()) <= {1}, "two nodes have the same prefix"
    assert set(positions) == set(cache.roots.values())
    for key, root in cache.roots.items():
        assert root.key == key and root.num_at == Counter(positions[root])
        assert root.positions == sorted(root.num_at)
    uses = [node.last_use for node in cache.eviction.lru]
    assert uses == sorted(uses), "LRU out of recency order"
    if not layout.pending_group_ids:
        assert not cache.eviction.deprioritized
    for pool in dict.fromkeys(cache.pools):
        for block in pool.blocks:
            # Cached drafter blocks belong to no snapshot.
            is_draft = block.block_hash and (
                get_group_id(block.block_hash) in layout.tail_groups
            )
            assert block.cache_ref_cnt == (1 if is_draft else holds[id(block)])
        idle = [b for b in pool.blocks if not (b.ref_cnt or b.is_null)]
        held = [id(block) for block in idle if block.cache_ref_cnt]
        assert sorted(map(id, pool.iter_cached_idle_blocks())) == sorted(held)
        # Its drafter blocks are listed in the order they went idle.
        drafts = {
            block.block_id
            for block in pool.iter_cached_idle_blocks()
            if get_group_id(block.block_hash) in layout.tail_groups
        }
        listed = cache.idle_drafts[pool]
        assert all(listed[i] == pool.blocks[i].idle_since for i in drafts)
        assert list(listed.values()) == sorted(listed.values())
        # A lazy store is offered every idle block once.
        num_free = pool.get_num_free_blocks()
        assert num_free == len(idle), "lost block"
        offered = map(id, pool.iter_idle_blocks(num_free))
        assert sorted(offered) == sorted(map(id, idle))
    assert all(b.ref_cnt for states in cache.held_states.values() for b in states)
    if quiescent:
        assert not cache.tips and not cache.remote_state and not cache.resumed
        assert not cache.loads and not cache.pending_loads and not cache.held_states
