# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Blocks and group requirements for resuming a cached prefix."""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from itertools import chain
from math import lcm

from vllm.utils.gc_utils import gc_untrack, untracked_list
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    make_block_hash_with_group_id,
)
from vllm.v1.kv_cache_interface import PrefixLookupGroup
from vllm.v1.request import Request


class Snapshot:
    """A snapshot. Nodes are hidden from the cyclic GC, so a node holds its
    parent and its children's keys, never its children: no cycles."""

    __slots__ = (
        "key",
        "parent",
        "position",
        "blocks",
        "state",
        "children",
        "pins",
        "alive",
        "last_use",
        "covered",
    )

    def __init__(
        self,
        key: BlockHash,
        parent: "Snapshot | None",
        position: int,
        blocks: tuple[list[KVCacheBlock], ...],
        state: list[list[KVCacheBlock]] | None,
    ) -> None:
        self.key = key
        self.parent = parent
        self.position = position
        # Per KV group, the blocks overlapping `[parent.position, position)`
        # (sub-block hits: the first can be the parent's last). Empty for
        # window and scratch groups.
        for group in blocks:
            gc_untrack(group)
        self.blocks = gc_untrack(blocks)
        # Hybrid: each state group's window ending at `position`.
        self.state = state
        self.children: list[BlockHash] = untracked_list()
        self.pins = 0
        self.alive = True
        # Clock value of the last release through it or unpin.
        self.last_use = 0
        # Left the eviction order, as its neighbors hold this whole window too.
        self.covered = False
        gc_untrack(self)

    @classmethod
    def from_block_tables(
        cls,
        layout: "SnapshotLayout",
        pools: Sequence[BlockPool],
        parent: "Snapshot | None",
        prefix_hash: BlockHash,
        position: int,
        block_tables: Sequence[list[KVCacheBlock]],
        state_blocks: list[list[KVCacheBlock]] | None,
        local_hit_length: int,
    ) -> "Snapshot | None":
        """Borrow the tables and keep only the KV beyond the parent."""
        start = parent.position if parent is not None else 0
        blocks: list[list[KVCacheBlock]] = [[] for _ in layout.block_sizes]
        for gid in layout.kv_group_ids:
            bs = layout.block_sizes[gid]
            first, stop = start // bs, cdiv(position, bs)
            delta = block_tables[gid][first:stop]
            if len(delta) != stop - first:
                return None
            # Each full block must end at its own boundary. A partial
            # first block can overlap the parent, even beyond the local hit.
            overlap = (first + 1) * bs if start % bs else 0
            ends = range((first + 1) * bs, position + 1, bs)
            for end, block in zip(ends, delta, strict=False):
                # Null and uncached blocks have no hash boundary.
                if block.block_hash_num_tokens != end or (
                    block.cache_ref_cnt and end > local_hit_length and end != overlap
                ):
                    return None
            if position % bs:
                tail = delta[-1]
                if tail.is_null or (
                    not layout.hybrid
                    and not pools[gid].cached_block_hash_to_block.contain(
                        make_block_hash_with_group_id(prefix_hash, gid), tail.block_id
                    )
                ):
                    return None
            blocks[gid] = delta
        return cls(prefix_hash, parent, position, tuple(blocks), state_blocks)

    def publish_partial_blocks(
        self,
        layout: "SnapshotLayout",
        pools: Sequence[BlockPool],
        request: Request | None,
    ) -> bool:
        """Register missing partial keys only after all groups passed validation."""
        published = False
        for gid in layout.kv_group_ids:
            block_size = layout.block_sizes[gid]
            if self.position % block_size == 0:
                continue
            block = self.blocks[gid][-1]
            key = make_block_hash_with_group_id(self.key, gid)
            pool = pools[gid]
            if not pool.cached_block_hash_to_block.contain(key, block.block_id):
                assert request is not None
                pool.cache_partial_block(request, block, self.position, gid, block_size)
                published = True
        return published

    def restore_tails(
        self, layout: "SnapshotLayout", tables: Sequence[list[KVCacheBlock]]
    ) -> list[KVCacheBlock] | None:
        """A new checkpoint at a KV-only node supplies its own partial blocks,
        unless one is missing. The caller holds them."""
        tails = []
        for gid in layout.kv_group_ids:
            i, offset = divmod(self.position, layout.block_sizes[gid])
            if offset:
                if i >= len(tables[gid]) or tables[gid][i].is_null:
                    return None
                tails.append((gid, tables[gid][i]))
        for gid, block in tails:
            self.blocks[gid].append(block)
        return [block for _, block in tails]

    def group_blocks(
        self, layout: "SnapshotLayout", gid: int
    ) -> list[KVCacheBlock] | None:
        if gid not in layout.state_groups:
            return self.blocks[gid]
        if self.state is None:
            return None
        return self.state[[*layout.state_groups].index(gid)]

    def chain(self) -> list["Snapshot"]:
        nodes: list[Snapshot] = []
        node: Snapshot | None = self
        while node is not None:
            nodes.append(node)
            node = node.parent
        nodes.reverse()
        return nodes

    def iter_blocks(self) -> Iterator[KVCacheBlock]:
        """Every direct hold, last first in each group: a conversation is reused
        from its end, so that a group's blocks not reused yet still form a prefix."""
        groups = (*self.blocks, *(self.state or ()))
        return chain.from_iterable(map(reversed, reversed(groups)))

    def own_blocks(
        self, layout: "SnapshotLayout", gids: Sequence[int] | None = None
    ) -> Iterable[KVCacheBlock]:
        """The holds that evicting this snapshot drops, or only those of the
        groups in `gids`. A branch can lose its state, but its children still
        need its KV. Without `gids`, this leaves out the partial KV that goes
        with the state."""
        if gids is None:
            if not self.children:
                return self.iter_blocks()
            return chain.from_iterable(self.state or ())
        groups = [self.group_blocks(layout, gid) or [] for gid in gids]
        if self.children:
            tails = layout.partial_kv_groups(self.position)
            for i, gid in enumerate(gids):
                if gid not in layout.state_groups:
                    groups[i] = groups[i][-1:] if gid in tails else []
        return chain.from_iterable(groups)

    def restore(
        self,
        layout: "SnapshotLayout",
        pools: Sequence[BlockPool],
        hit_blocks: list[list[KVCacheBlock]],
    ) -> None:
        """Read KV from the chain and state from this snapshot."""
        position = self.position
        chain = self.chain()
        for gid in layout.kv_group_ids:
            bs = layout.block_sizes[gid]
            out = hit_blocks[gid]
            for ancestor in chain:
                blocks = ancestor.blocks[gid]
                if (
                    ancestor is not self
                    and ancestor.position % bs
                    and (not layout.pending_group_ids or ancestor.state is not None)
                ):
                    blocks = blocks[:-1]
                out.extend(blocks)

        for (gid, group), window in zip(layout.state_groups.items(), self.state or ()):
            start, _ = group.get_required_context_block_range(position, position)
            hit_blocks[gid] = [pools[gid].null_block] * start + window

    def add_draft_blocks(
        self, layout: "SnapshotLayout", tables: Sequence[Sequence[KVCacheBlock]]
    ) -> None:
        """Keep newly cached drafter blocks in this segment."""
        if not layout.tail_groups:
            return
        start = self.parent.position if self.parent is not None else 0
        for gid in layout.tail_groups:
            bs = layout.block_sizes[gid]
            held = {b.block_hash for b in self.blocks[gid]}
            for block in tables[gid][start // bs : self.position // bs]:
                if (
                    block.block_hash is not None
                    and block.block_hash not in held
                    and not block.cache_ref_cnt
                ):
                    self.blocks[gid].append(block)
                    block.cache_ref_cnt += 1

    def retain(self, layout: "SnapshotLayout") -> None:
        """Take direct holds only. The parent already holds the shared KV."""
        for gid in layout.kv_group_ids:
            for block in self.blocks[gid]:
                block.cache_ref_cnt += 1
        if self.state is not None:
            self.attach_state(self.state)

    def is_kv_only_leaf(self) -> bool:
        return self.state is None and not self.children and not self.pins

    def absorb_parent(self, layout: "SnapshotLayout") -> None:
        """Transfer a retired KV-only leaf's holds without copying the prefix."""
        parent = self.parent
        assert parent is not None and parent.is_kv_only_leaf()
        parent.alive = False
        for gid in layout.kv_group_ids:
            parent.blocks[gid].extend(self.blocks[gid])
        self.blocks = parent.blocks
        self.parent = parent.parent

    def attach_state(self, windows: list[list[KVCacheBlock]]) -> None:
        self.state = gc_untrack(windows)
        for window in windows:
            for block in gc_untrack(window):
                block.cache_ref_cnt += 1


class SnapshotLayout:
    """Block sizes and the history each group needs to resume a prefix."""

    def __init__(
        self,
        hash_block_size: int,
        block_sizes: Sequence[int],
        kv_group_ids: Sequence[int],
        state_groups: Mapping[int, PrefixLookupGroup],
        scheduler_block_size: int,
        allow_partial_hash_hits: bool,
        pending_group_ids: Sequence[int],
        tail_groups: Mapping[int, PrefixLookupGroup],
    ) -> None:
        self.hash_block_size = hash_block_size
        self.block_sizes = tuple(block_sizes)
        self.kv_group_ids = tuple(kv_group_ids)
        self.state_groups = state_groups
        prefix_and_state = (*kv_group_ids, *state_groups)
        self.hybrid = bool(state_groups)
        # Groups that can publish a state outside the request's block table.
        self.pending_group_ids = tuple(pending_group_ids)
        self.scheduler_block_size = scheduler_block_size
        self.allow_partial_hash_hits = allow_partial_hash_hits
        self.alignment = (
            hash_block_size if allow_partial_hash_hits else scheduler_block_size
        )
        self.kv_tail_unit = lcm(
            self.alignment, *(self.block_sizes[gid] for gid in kv_group_ids)
        )
        self.sub_block = any(
            self.block_sizes[gid] > self.alignment for gid in prefix_and_state
        )
        # Drafters reading only the window before a request's end (DFlash):
        # a hit at `p` for `L` tokens needs their blocks in `[L - reach, p)`.
        self.tail_groups = tail_groups
        self.cacheable_group_ids = tuple(sorted((*prefix_and_state, *self.tail_groups)))
        self.window_reach = {
            gid: group.manager_cls.sliding_window_reach(group.manager_config)
            for gid, group in state_groups.items()
        }
        self.composable = self.hybrid and not self.pending_group_ids
        # A zero reach does not imply a bounded window.
        self.bounded_windows = self.composable and all(self.window_reach.values())

    def can_resume_with_remote_state(
        self, position: int, group_hits: Sequence[int]
    ) -> bool:
        """Only a missing recurrent state can be supplied at this boundary."""
        return all(
            group_hits[gid] == position
            or (group_hits[gid] < position and gid in self.pending_group_ids)
            for gid in self.cacheable_group_ids
        )

    def partial_kv_groups(self, position: int) -> list[int]:
        """The groups where a recurrent state at `position` has a partial KV
        block. It goes with the state: children inherit complete blocks only."""
        if not self.sub_block or not self.pending_group_ids:
            return []
        return [gid for gid in self.kv_group_ids if position % self.block_sizes[gid]]

    def key(self, block_hashes: Sequence[BlockHash], position: int) -> BlockHash:
        return block_hashes[position // self.hash_block_size - 1]
