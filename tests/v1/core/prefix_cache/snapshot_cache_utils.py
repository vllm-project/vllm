# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Consistency checks shared by the CPU and end-to-end snapshot tests."""

from collections import Counter

from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import (
    get_block_hash,
    get_group_id,
    make_block_hash_with_group_id,
)
from vllm.v1.core.snapshot_prefix_cache import SnapshotCache, _holders


def check_cache(cache: SnapshotCache, quiescent: bool = False) -> None:
    """Assert the cache invariants. With `quiescent`, also that no request
    is running: every cached block is held by a node (no dead KV)."""
    g = cache.alignment
    for key, node in cache.nodes.items():
        assert node.alive and node.key == key
        parent = node.parent
        start = parent.position if parent is not None else 0
        if parent is not None:
            assert parent.alive and key in parent.children
            assert parent.position < node.position
        for child in node.children:
            assert cache.nodes[child].parent is node
        assert node.position % g == 0
        if not cache.hybrid:
            assert node.position - start == g, "full attention: dense chain"
        for gid in cache.kv_group_ids:
            bs = cache.block_sizes[gid]
            first = start // bs
            assert len(node.blocks[gid]) == cdiv(node.position, bs) - first
            for k, block in enumerate(node.blocks[gid], first):
                entries = _holders(cache.owner[block.block_id])
                if cache.sub_block or cache.composable:
                    assert (node, gid) in entries
                else:
                    assert list(entries) == [(node, gid)]
                assert block.block_hash is not None
                assert get_group_id(block.block_hash) == gid
                if (k + 1) * bs <= node.position:
                    assert block.block_hash_num_tokens == (k + 1) * bs
                else:
                    tail = make_block_hash_with_group_id(node.key, gid)
                    assert tail in cache._keys(block), "unkeyed tail"
            last = node.blocks[gid][-1]
            assert last.block_hash is not None
            if node.position % bs == 0:
                assert get_block_hash(last.block_hash) == node.key
        for gid in cache.tail_groups:
            for block in node.blocks[gid]:
                assert (node, gid) in _holders(cache.owner[block.block_id])
                assert block.block_hash is not None
                assert get_group_id(block.block_hash) == gid
                assert block.block_hash_num_tokens is not None
                assert start < block.block_hash_num_tokens <= node.position
        if node.state is not None:
            assert len(node.state) == sum(
                cache._window_len(gid, node.position) for gid in cache.state_groups
            )
            for gid, window in cache._windows(node).items():
                for block in window:
                    assert (node, gid) in _holders(cache.owner[block.block_id])
                    assert block.block_hash is not None
                    assert get_group_id(block.block_hash) == gid
                if gid in cache.pending_group_ids:
                    assert len(window) == 1
                if window:
                    assert window[-1].block_hash == make_block_hash_with_group_id(
                        node.key, gid
                    )
        assert (node in cache.lru) + (node in cache.deprioritized) == (
            cache._eligible(node)
        )
    pool = cache.pool
    idle = set()
    for block in pool.blocks:
        assert block.cache_held == (block.block_id in cache.owner)
        if block.ref_cnt or block.is_null:
            continue
        # An idle block is queued (uncached) or held, never both.
        queued = block.prev_free_block is not None
        assert queued != block.cache_held, f"lost block: {block}"
        assert not queued or block.block_hash is None, f"queued cached: {block}"
        if not queued:
            idle.add(block.block_id)
    assert idle == {block.block_id for block in pool.iter_cached_idle_blocks()}
    for block_id, entries in cache.owner.items():
        assert entries
        assert not isinstance(entries, list) or len(entries) > 1
        for node, _ in _holders(entries):
            assert node.alive and cache.nodes[node.key] is node
            assert any(b.block_id == block_id for b in node.all_blocks())
    assert cache.pending_group_ids or not (cache.deprioritized or cache.tips)
    assert all(node.alive for node in (*cache.lru, *cache.deprioritized))
    uses = [node.last_use for node in cache.lru]
    assert uses == sorted(uses), "LRU out of recency order"
    pins = Counter(rs.tip for rs in cache.reqs.values() if rs.tip is not None)
    for node in cache.nodes.values():
        assert node.pins == pins[node]
    if quiescent:
        assert not cache.reqs
        for block in cache.pool.blocks:
            if block.block_hash is not None:
                assert block.block_id in cache.owner, f"dead KV: {block}"
                if cache.sub_block:
                    keep = cache.kept_keys(block)
                    assert set(cache._keys(block)) <= keep.keys(), f"dead key: {block}"
