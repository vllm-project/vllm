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
from vllm.v1.core.snapshot_prefix_cache import SnapshotCache


def check_cache(cache: SnapshotCache, quiescent: bool = False) -> None:
    """Check ownership, including reusable free blocks that still have a hash."""
    candidates = Counter(cache.eviction)
    for node in cache.nodes.values():
        if node.covered and node not in candidates:
            assert cache.selector._is_covered(node)
            if not node.pins:
                candidates[node] = 1
    holds: Counter[int] = Counter()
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
        for gid in cache.layout.kv_group_ids:
            bs = cache.layout.block_sizes[gid]
            first = start // bs
            # Checkpoint-less recurrent ancestors supply only complete KV.
            trimmed = cache.layout.pending_group_ids and node.state is None
            end = node.position // bs if trimmed else cdiv(node.position, bs)
            assert len(node.blocks[gid]) == end - first
            for k, block in enumerate(node.blocks[gid], first):
                holds[id(block)] += 1
                assert block.block_hash is not None
                assert get_group_id(block.block_hash) == gid
                if (k + 1) * bs <= node.position:
                    assert block.block_hash_num_tokens == (k + 1) * bs
                else:
                    tail = make_block_hash_with_group_id(node.key, gid)
                    lookup = cache.pools[gid].cached_block_hash_to_block
                    assert lookup.contain(tail, block.block_id), "unkeyed tail"
            if node.position % bs == 0:
                last = node.blocks[gid][-1]
                assert last.block_hash is not None
                assert get_block_hash(last.block_hash) == node.key
        for gid in cache.layout.tail_groups:
            for block in node.blocks[gid]:
                holds[id(block)] += 1
                assert block.block_hash is not None
                assert get_group_id(block.block_hash) == gid
                assert block.block_hash_num_tokens is not None
                assert start < block.block_hash_num_tokens <= node.position
        if node.state is not None:
            groups = cache.layout.state_groups.items()
            for (gid, group), window in zip(groups, node.state, strict=True):
                first, stop = group.get_required_context_block_range(
                    node.position, node.position
                )
                assert len(window) == stop - first
                for block in window:
                    holds[id(block)] += 1
                    assert block.block_hash is not None
                    assert get_group_id(block.block_hash) == gid
                if window:
                    assert window[-1].block_hash == make_block_hash_with_group_id(
                        node.key, gid
                    )
        assert candidates[node] == (
            not node.pins
            and (not node.children or (cache.hybrid and node.state is not None))
        )
    blocks = []
    idle_ids = []
    for pool in dict.fromkeys(cache.pools):
        assert hasattr(pool, "blocks") and isinstance(pool.blocks, list)
        blocks += pool.blocks
        # Held idle blocks may be linked in a queue of their own.
        held = list(pool.iter_cached_idle_blocks())
        for block in (*held, *pool.free_block_queue.get_all_free_blocks()):
            assert pool.blocks[block.block_id] is block, "block in another pool"
        idle_ids += map(id, held)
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
    assert idle == set(idle_ids) and len(idle) == len(idle_ids)
    if not cache.layout.pending_group_ids:
        assert not cache.eviction.deprioritized and not cache.eviction.tips
    assert all(node.alive and count == 1 for node, count in candidates.items())
    uses = [node.last_use for node in cache.eviction.lru]
    assert uses == sorted(uses), "LRU out of recency order"
    pins = Counter(
        rs.current_snapshot
        for rs in cache.reqs.values()
        if rs.current_snapshot is not None
    )
    for node in cache.nodes.values():
        assert node.pins == pins[node]
    if quiescent:
        assert not cache.reqs
    if cache.sub_block:
        for block in blocks:
            # A running request can own keys that no snapshot has yet.
            if not block.cache_ref_cnt or (block.ref_cnt and not quiescent):
                continue
            pool = cache.pools[get_group_id(block.block_hash)]
            # An evicted key can stay on the block, but must serve no hits.
            lookup = pool.cached_block_hash_to_block
            keys = pool.block_keys(block)
            hits = {key for key in keys if lookup.contain(key, block.block_id)}
            assert hits <= cache.kept_keys(block).keys(), f"dead key: {block}"
            assert pool.keep_evicted_keys or hits == set(keys)
