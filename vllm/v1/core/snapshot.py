# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshots: what a prefix needs to resume, and the tree that holds its blocks."""

import itertools
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

from vllm.utils.gc_utils import gc_untrack, untracked_list
from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    get_block_hash,
    get_group_id,
    make_block_hash_with_group_id,
)
from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager


class Snapshot:
    """A position to resume from. It holds only the blocks that its parent's
    chain lacks. Without a parent, it is no such position but one block that is kept
    for itself. Nodes are hidden from the cyclic GC, so a node holds its parent and
    its children's keys, never its children: no cycles."""

    __slots__ = (
        "key",
        "parent",
        "position",
        "blocks",
        "start",
        "need",
        "children",
        "pins",
        "prompt_end",
        "alive",
    )

    def __init__(
        self,
        key: BlockHash,
        parent: "Snapshot | None",
        position: int,
        blocks: list[list[KVCacheBlock]],
        start: list[int],
        need: Sequence[int] = (),
    ) -> None:
        # The request's block hash at `position`.
        self.key = key
        self.parent = parent
        self.position = position
        # Per KV and state group, consecutive blocks up to `position`.
        self.blocks = gc_untrack(blocks)
        # Per group, the index of its first block, and of the first block that it
        # needs, maybe from the parent's chain.
        self.start = gc_untrack(start)
        self.need = tuple(need)
        self.children: list[BlockHash] = untracked_list()
        self.pins = 0
        # If a turn ended here, the last boundary inside its prompt.
        self.prompt_end: int | None = None
        self.alive = True
        gc_untrack(self)

    def chain(self) -> Iterator["Snapshot"]:
        node: Snapshot | None = self
        while node is not None:
            yield node
            node = node.parent


class SnapshotLayout:
    """Block sizes and the history each group needs to resume a prefix."""

    def __init__(
        self,
        hash_block_size: int,
        alignment: int,
        block_sizes: Sequence[int],
        groups: Mapping[Any, Mapping[int, SingleTypeKVCacheManager]],
    ) -> None:
        self.hash_block_size = hash_block_size
        # Snapshots are at multiples of this.
        self.alignment = alignment
        self.block_sizes = tuple(block_sizes)
        self.kv_group_ids = tuple(groups["prefix"])
        # Groups that can publish a state outside the request's block table.
        self.pending_group_ids = tuple(groups["checkpoint"])
        # Drafters reading only the window before a request's end (DFlash).
        self.tail_groups = groups["tail"]
        self.state_groups = {**groups["window"], **groups["checkpoint"]}
        # At its end, a request saves a newer recurrent state, but no newer window.
        self.saves_newer_states = bool(groups["checkpoint"]) and not groups["window"]
        self.prefix_group_ids = (*self.kv_group_ids, *self.state_groups)
        self.cacheable_group_ids = (*self.prefix_group_ids, *self.tail_groups)
        self.sub_block = any(block_sizes[g] > alignment for g in self.prefix_group_ids)

    def first_needed(self, gid: int, position: int) -> int:
        """Index of the first block that resuming at `position` reads."""
        manager = self.state_groups.get(gid)
        if manager is None:
            return 0
        return manager.get_num_skipped_tokens(position) // manager.block_size

    def key(self, block_hashes: Sequence[BlockHash], position: int) -> BlockHash:
        return block_hashes[position // self.hash_block_size - 1]


class SnapshotTree:
    """The snapshots and the blocks that they hold. Each node holds one cache
    reference per block it adds; children inherit the parent's blocks. What a
    snapshot needs comes from the layout. Requests and the order of eviction
    belong to `SnapshotCache`."""

    def __init__(self, layout: SnapshotLayout) -> None:
        self.layout = layout
        # Each group's pool. Block IDs are only unique within a pool.
        self.pools: Sequence[BlockPool] = ()
        self.pool_gids: dict[BlockPool, list[int]] = {}
        self.nodes: dict[BlockHash, Snapshot] = {}
        sizes = layout.block_sizes
        self.root = Snapshot(
            BlockHash(b""), None, 0, [[] for _ in sizes], [0] * len(sizes)
        )

    def _last_snapshot(self, hashes: Sequence[BlockHash], end: int) -> Snapshot | None:
        """The last snapshot of this prefix up to `end`."""
        key, step = self.layout.key, self.layout.alignment
        # A load can end where the last hash is not known yet.
        end = min(end, len(hashes) * self.layout.hash_block_size)
        for position in range(round_down(end, step), 0, -step):
            node = self.nodes.get(key(hashes, position))
            if node is not None:
                return node
        return None

    def restore(self, node: Snapshot, gids: Iterable[int]) -> list[list[KVCacheBlock]]:
        """Collect what a request resuming at `node` needs of the groups in `gids`."""
        layout = self.layout
        blocks: list[list[KVCacheBlock]] = [[] for _ in layout.block_sizes]
        for gid in gids:
            first = layout.first_needed(gid, node.position)
            end = cdiv(node.position, layout.block_sizes[gid])
            parts = []
            n: Snapshot | None = node
            while end > first and n is not None:
                start = n.start[gid]
                if start < end:
                    part = n.blocks[gid]
                    if start < first or len(part) > end - start:
                        part = part[max(first - start, 0) : end - start]
                    parts.append(part)
                    end = start
                n = n.parent
            blocks[gid] = [self.pools[gid].null_block] * first
            blocks[gid] += itertools.chain.from_iterable(reversed(parts))
        return blocks

    def _add(self, node: Snapshot, is_shared: bool) -> None:
        """Hold the blocks of `node`. With `is_shared`, others that continue this
        prefix go below it."""
        for gid, group in enumerate(node.blocks):
            self.pools[gid].hold_for_cache(gc_untrack(group))
        parent = node.parent
        assert parent is not None
        parent.children.append(node.key)
        self.nodes[node.key] = node
        if is_shared:
            self._inherit(node, parent)

    def _inherit(self, node: Snapshot, parent: Snapshot) -> None:
        """Move the children of `parent` that continue the path of `node` below it."""
        gid = self.layout.kv_group_ids[0]
        last = cdiv(node.position, self.layout.block_sizes[gid]) - 1
        name = make_block_hash_with_group_id(node.key, gid)
        for key in parent.children[:-1]:
            child = self.nodes[key]
            if child.position <= node.position:
                continue
            block = child.blocks[gid][last - child.start[gid]]
            if name not in self.pools[gid].block_keys(block):
                continue
            parent.children.remove(key)
            node.children.append(key)
            child.parent = node
            for g in self.layout.prefix_group_ids:
                end = node.position // self.layout.block_sizes[g]
                if (num_shared := end - child.start[g]) > 0:
                    stale = child.blocks[g][:num_shared]
                    del child.blocks[g][:num_shared]
                    child.start[g] = end
                    self.pools[g].release_cache_held(reversed(stale))

    def rehome(self, block: KVCacheBlock, copy: KVCacheBlock) -> None:
        """Move the cache holds to a copy. The request keeps the source."""
        assert block.ref_cnt and block.block_hash is not None
        gid = get_group_id(block.block_hash)
        for key in self.pools[gid].block_keys(block):
            node = self.nodes.get(get_block_hash(key))
            if node is not None and node.blocks[gid] and node.blocks[gid][-1] is block:
                self.pools[gid].hold_for_cache([copy])
                self.pools[gid].release_cache_held([block])
                node.blocks[gid][-1] = copy
        assert not block.cache_ref_cnt

    def _frees_idle_blocks(self, node: Snapshot, pool: BlockPool) -> bool:
        """Whether idle blocks of `pool` go with `node`, maybe only once older
        snapshots go, too. Requests use a prefix from its start and leave a window
        from there, so if any of these blocks is idle, the first or the last one is."""
        for gid in self.pool_gids[pool]:
            blocks, first = node.blocks[gid], node.start[gid]
            stop = first + len(blocks)
            num_full = node.position // self.layout.block_sizes[gid]
            max_holds = sys.maxsize
            if node.children and stop > num_full:
                # They never need its partial tail, but can hold the block, too.
                first, max_holds = stop - 1, 1
            elif node.children:
                first = min(node.need[gid], first)
                stop = num_full
                for key in node.children:
                    stop = min(stop, self.nodes[key].need[gid])
                    if stop <= first:
                        # Mostly the first one needs all of it, and always all
                        # attention KV.
                        break
            for i in (stop - 1, first) if first < stop else ():
                holder = node
                while holder.start[gid] > i and holder.parent is not None:
                    holder = holder.parent
                block = holder.blocks[gid][i - holder.start[gid]]
                if not block.ref_cnt and block.cache_ref_cnt <= max_holds:
                    return True
        return False

    def _drop(self, node: Snapshot) -> None:
        """Stop resuming at `node`. Each snapshot below takes over what it needs."""
        node.alive = False
        del self.nodes[node.key]
        parent = node.parent
        assert parent is not None
        parent.children.remove(node.key)
        for i, key in enumerate(node.children, 1):
            child = self.nodes[key]
            child.parent = parent
            parent.children.append(key)
            for gid in self.layout.prefix_group_ids:
                blocks, start = node.blocks[gid], node.start[gid]
                # It never needs a partial tail.
                stop = node.position // self.layout.block_sizes[gid] - start
                stop = max(min(stop, len(blocks)), 0)
                first = min(max(child.need[gid] - start, 0), stop)
                taken = blocks[first:stop]
                if i == len(node.children):
                    # The last one takes over the holds, as the list can be long.
                    node.blocks[gid] = blocks[:first] + blocks[stop:]
                else:
                    self.pools[gid].hold_for_cache(taken)
                child.blocks[gid][:0] = taken
                child.start[gid] -= len(taken)
        # A prefix goes from its end, or what is left is no use.
        for gid in (*self.layout.state_groups, *self.layout.kv_group_ids):
            self.pools[gid].release_cache_held(reversed(node.blocks[gid]))
