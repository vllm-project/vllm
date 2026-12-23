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
from vllm.v1.core.prefix_cache_eviction import SnapshotLRU, SupersededLRU
from vllm.v1.core.snapshot_prefix_cache import SnapshotCache


def check_cache(cache: SnapshotCache, quiescent: bool = False) -> None:
    """Check ownership, including reusable free blocks that still have a hash."""
    eviction = cache.eviction
    assert isinstance(eviction, SnapshotLRU)
    candidates = Counter(eviction.iter_all())
    orders = [eviction.lru]
    if isinstance(eviction, SupersededLRU):
        orders.append(eviction.deprioritized)
    if cache.hybrid:
        for order in orders:
            seqs = [node.seq for node in order]
            assert seqs == sorted(set(seqs)), "order out of seq"
    for node, order in eviction.parked.items():
        assert node not in order and any(order is o for o in orders)
        assert cache.selector._child_holds_window(node), (
            "a parked snapshot can free blocks"
        )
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
                holds[block.block_id] += 1
                assert block.block_hash is not None
                assert get_group_id(block.block_hash) == gid
                if (k + 1) * bs <= node.position:
                    assert block.block_hash_num_tokens == (k + 1) * bs
                else:
                    tail = make_block_hash_with_group_id(node.key, gid)
                    assert tail in cache.pool.block_keys(block), "unkeyed tail"
            if node.position % bs == 0:
                last = node.blocks[gid][-1]
                assert last.block_hash is not None
                assert get_block_hash(last.block_hash) == node.key
        for gid in cache.layout.tail_groups:
            for block in node.blocks[gid]:
                holds[block.block_id] += 1
                assert block.block_hash is not None
                assert get_group_id(block.block_hash) == gid
                assert block.block_hash_num_tokens is not None
                assert start < block.block_hash_num_tokens <= node.position
        if node.state is not None:
            offset = 0
            for gid, group in cache.layout.state_groups.items():
                first, stop = group.get_required_context_block_range(
                    node.position, node.position
                )
                window = node.state[offset : offset + stop - first]
                offset += stop - first
                for block in window:
                    holds[block.block_id] += 1
                    assert block.block_hash is not None
                    assert get_group_id(block.block_hash) == gid
                if gid in cache.layout.pending_group_ids:
                    assert len(window) == 1
                if window:
                    assert window[-1].block_hash == make_block_hash_with_group_id(
                        node.key, gid
                    )
            assert offset == len(node.state)
        assert candidates[node] == (
            not node.pins
            and (not node.children or (cache.hybrid and node.state is not None))
        )
    pool = cache.pool
    assert hasattr(pool, "blocks") and isinstance(pool.blocks, list)
    blocks = pool.blocks
    # Held idle blocks may be linked in a queue of their own.
    idle_ids = [b.block_id for b in pool.iter_cached_idle_blocks()]
    held_idle = set(idle_ids)
    idle = set()
    for block in blocks:
        assert block.cache_ref_cnt == holds[block.block_id]
        if block.ref_cnt or block.is_null:
            continue
        # An idle block is queued (uncached) or held, never both.
        queued = block.prev_free_block is not None and block.block_id not in held_idle
        assert queued != bool(block.cache_ref_cnt), f"lost block: {block}"
        if not queued:
            idle.add(block.block_id)
    assert idle == set(idle_ids) and len(idle) == len(idle_ids)
    if isinstance(cache.eviction, SupersededLRU) and not cache.layout.pending_group_ids:
        assert not cache.eviction.deprioritized and not cache.eviction.tips
    assert all(node.alive and count == 1 for node, count in candidates.items())
    uses = [node.last_use for node in eviction._with_parked(eviction.lru)]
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
        assert all(node.alive for node in eviction.parked)
        for block in blocks:
            if block.block_hash is not None and block.cache_ref_cnt and cache.sub_block:
                keep = cache.kept_keys(block)
                assert set(cache.pool.block_keys(block)) <= keep.keys(), (
                    f"dead key: {block}"
                )
