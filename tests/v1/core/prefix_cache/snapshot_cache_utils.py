# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Consistency checks and traffic shared by the snapshot cache tests."""

import random
from collections import Counter
from itertools import chain

from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    get_group_id,
    make_block_hash_with_group_id,
)
from vllm.v1.core.snapshot_prefix_cache import SnapshotCache


def multi_turn_prompts(seed: int, num: int, max_len: int = 400) -> list[list[int]]:
    """Multi-turn sessions over two shared system prompts, with forks."""
    rng = random.Random(seed)
    systems = [list(range(40)), list(range(500, 530))]
    prompts: list[list[int]] = []
    for _ in range(num):
        if prompts and rng.random() < 0.6:
            base = [*rng.choice(prompts), 7, 7, 7]
            if rng.random() < 0.3:
                base = base[: rng.randrange(len(base) + 1)]
        else:
            base = rng.choice(systems)
        message = [rng.randrange(2000, 3000) for _ in range(rng.randrange(1, 40))]
        prompts.append([*base, *message][:max_len])
    return prompts


def check_hit(cache: SnapshotCache, hashes: list[BlockHash], limit: int) -> int:
    """Check that a hit is the longest snapshot of the prompt and holds only blocks
    of it, and return its length."""
    layout = cache.layout
    tables, hit, _ = cache.match(hashes, limit)
    ends = {node.position for node in cache.nodes.values() if node.position <= limit}
    longest = max((e for e in ends if layout.key(hashes, e) in cache.nodes), default=0)
    # A drafter block can be missing.
    assert hit == longest or (layout.tail_groups and hit < longest)
    for gid, table in enumerate(tables):
        for i, block in enumerate(table, 1):
            if not block.is_null:
                key = layout.key(hashes, min(i * layout.block_sizes[gid], hit))
                key = make_block_hash_with_group_id(key, gid)
                assert key in cache.pools[gid].block_keys(block)
    return hit


def check_cache(cache: SnapshotCache, quiescent: bool = False) -> None:
    """Check the tree, the eviction order and who holds each block."""
    layout = cache.layout
    kept = [node for nodes in cache.kept.values() for node in nodes.values()]
    assert cache.eviction.keys() <= {*cache.nodes.values(), *kept}
    pins = Counter(node for node in cache.tips.values() if node.alive)
    holds: Counter[int] = Counter()
    for node in kept:
        (block,) = chain.from_iterable(node.blocks)
        holds[id(block)] += 1
        assert block.block_hash and (block.ref_cnt or node in cache.eviction)
    for key, node in cache.nodes.items():
        parent = node.parent
        assert node.alive and node.key == key and node.pins == pins[node]
        assert parent is not None and parent.alive and key in parent.children
        assert parent.position < node.position and node.position % layout.alignment == 0
        assert all(cache.nodes[child].parent is node for child in node.children)
        # One that is not queued frees nothing before a child goes, which queues it.
        covers = (cache.nodes[child].need == node.need for child in node.children)
        assert node in cache.eviction or node.pins or any(covers)
        assert not (node in cache.eviction and node.pins) or layout.saves_newer_states
        for gid in layout.prefix_group_ids:
            size, keys = layout.block_sizes[gid], cache.pools[gid].block_keys
            for i, block in enumerate(node.blocks[gid], node.start[gid] + 1):
                holds[id(block)] += 1
                assert get_group_id(block.block_hash) == gid
                # Only full-attention KV stays valid for earlier keys as it grows.
                assert len(keys(block)) == 1 or gid in layout.kv_group_ids
                if i * size >= node.position:
                    assert make_block_hash_with_group_id(key, gid) in keys(block)
            # The chain has every block that a hit needs, and the right ones.
            table = cache.restore(node, [gid])[gid]
            needed = layout.first_needed(gid, node.position)
            assert len(table) == cdiv(node.position, size)
            assert all(b.is_null == (i < needed) for i, b in enumerate(table))
            for i, block in enumerate(table[: node.position // size], 1):
                if block.block_hash is not None:
                    assert block.block_hash_num_tokens == i * size
    for pool in dict.fromkeys(cache.pools):
        assert all(block.cache_ref_cnt == holds[id(block)] for block in pool.blocks)
        idle = [b for b in pool.blocks if not (b.ref_cnt or b.is_null)]
        assert pool.get_num_free_blocks() == len(idle), "lost block"
        queued = pool.cached_idle_queue.iter_blocks_after(None)
        held = [id(block) for block in idle if block.cache_ref_cnt]
        assert sorted(map(id, queued)) == sorted(held)
    assert all(b.ref_cnt for states in cache.held_states.values() for b in states)
    assert not quiescent or not (cache.tips or cache.held_states)
