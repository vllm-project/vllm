# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Blocks and group requirements for resuming a cached prefix."""

from collections.abc import (
    Callable,
    Iterator,
    Mapping,
    Sequence,
)
from math import lcm

from vllm.utils.gc_utils import gc_untrack, untracked_list
from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    make_block_hash_with_group_id,
)
from vllm.v1.kv_cache_interface import PrefixLookupGroup

CachePartialBlock = Callable[[KVCacheBlock, int, int, int], BlockHashWithGroupId | None]


class Snapshot:
    """A snapshot. Nodes and their containers are hidden from the cyclic GC
    (millions of long-lived objects otherwise drive full collections), so
    nothing a node refers to may refer back to it: a node holds its parent
    and its children's keys, never its children. A cycle through a node
    would never be freed."""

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
    )

    def __init__(
        self,
        key: BlockHash,
        parent: "Snapshot | None",
        position: int,
        blocks: tuple[list[KVCacheBlock], ...],
    ) -> None:
        # The request's block hash ending at `position`.
        self.key = key
        self.parent = parent
        self.position = position
        # Per KV cache group, the blocks overlapping `[parent.position,
        # position)`; with hits finer than a block, the first one can also be
        # the parent's last. For a tail group, those of them it has cached.
        # Empty for window and scratch groups. Hidden from the
        # cyclic GC: they hold only blocks.
        for group in blocks:
            gc_untrack(group)
        self.blocks = gc_untrack(blocks)
        # Hybrid: the window blocks ending at `position` of every window group,
        # concatenated in group order (one block per Mamba group). Windows of
        # nearby snapshots may share blocks.
        self.state: list[KVCacheBlock] | None = None
        # The children's keys, not the children (see the class docstring).
        self.children: list[BlockHash] = untracked_list()
        # Requests currently pinned to this snapshot.
        self.pins = 0
        self.alive = True
        # Clock value of the last touch: a full-attention release through
        # it, or its unpin.
        self.last_use = 0
        gc_untrack(self)

    @classmethod
    def from_block_tables(
        cls,
        layout: "SnapshotLayout",
        parent: "Snapshot | None",
        prefix_hash: BlockHash,
        position: int,
        block_tables: Sequence[list[KVCacheBlock]],
        state_blocks: list[KVCacheBlock] | None,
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
            for i, block in enumerate(delta, first):
                if block.is_null:
                    return None
                if (i + 1) * bs > position:
                    # A hybrid checkpoint can supply a missing partial key.
                    if not layout.hybrid and make_block_hash_with_group_id(
                        prefix_hash, gid
                    ) not in layout.pool.block_keys(block):
                        return None
                elif (
                    block.block_hash is None
                    or block.block_hash_num_tokens != (i + 1) * bs
                    or block.cache_ref_cnt
                    and not (i == first and start % bs)
                ):
                    return None
            blocks[gid] = delta
        snapshot = cls(prefix_hash, parent, position, tuple(blocks))
        snapshot.state = state_blocks
        return snapshot

    def publish_partial_blocks(
        self, layout: "SnapshotLayout", cache_partial_block: CachePartialBlock | None
    ) -> bool:
        """Register missing partial keys only after all groups passed validation."""
        published = False
        for gid in layout.kv_group_ids:
            block_size = layout.block_sizes[gid]
            if self.position % block_size == 0:
                continue
            block = self.blocks[gid][-1]
            key = make_block_hash_with_group_id(self.key, gid)
            if key not in layout.pool.block_keys(block):
                assert cache_partial_block is not None
                cache_partial_block(block, self.position, gid, block_size)
                published = True
        return published

    def restore_tails(
        self, layout: "SnapshotLayout", tables: Sequence[list[KVCacheBlock]]
    ) -> bool:
        """A new checkpoint at a KV-only node supplies its own partial blocks."""
        tails = []
        for gid in layout.kv_group_ids:
            i, offset = divmod(self.position, layout.block_sizes[gid])
            if offset:
                if i >= len(tables[gid]) or tables[gid][i].is_null:
                    return False
                tails.append((gid, tables[gid][i]))
        for gid, block in tails:
            self.blocks[gid].append(block)
            block.cache_ref_cnt += 1
        return True

    def group_blocks(
        self, layout: "SnapshotLayout", gid: int
    ) -> list[KVCacheBlock] | None:
        return self.state if gid in layout.state_groups else self.blocks[gid]

    def uses_prefix_key(
        self, layout: "SnapshotLayout", gid: int, block: KVCacheBlock
    ) -> bool:
        """Whether this snapshot needs `block` under the key at its own position: a
        Mamba state, or a full-attention tail ending inside its block. Other
        blocks it needs under their full-block key."""
        if gid in layout.pending_group_ids:
            return True
        return (
            gid in layout.kv_group_ids
            and self.position % layout.block_sizes[gid] != 0
            and (not layout.pending_group_ids or self.state is not None)
            and self.blocks[gid][-1] is block
        )

    def chain(self) -> list["Snapshot"]:
        """The nodes from the root to this one."""
        nodes: list[Snapshot] = []
        node: Snapshot | None = self
        while node is not None:
            nodes.append(node)
            node = node.parent
        nodes.reverse()
        return nodes

    def all_blocks(self) -> list[KVCacheBlock]:
        blocks = [block for group in self.blocks for block in group]
        if self.state is not None:
            blocks += self.state
        return blocks

    def restore(
        self, layout: "SnapshotLayout", hit_blocks: list[list[KVCacheBlock]]
    ) -> None:
        """Read KV from the chain and state from this snapshot."""
        position = self.position
        chain = self.chain()
        for gid in layout.kv_group_ids:
            bs = layout.block_sizes[gid]
            out = hit_blocks[gid]
            for ancestor in chain:
                # The child supplies its own copy of a partial parent block.
                blocks = ancestor.blocks[gid]
                if (
                    ancestor is not self
                    and ancestor.position % bs
                    and (not layout.pending_group_ids or ancestor.state is not None)
                ):
                    blocks = blocks[:-1]
                out.extend(blocks)

        if self.state is not None:
            offset = 0
            for gid, group in layout.state_groups.items():
                start, end = group.get_required_context_block_range(position, position)
                size = end - start
                hit_blocks[gid] = [layout.pool.null_block] * start + self.state[
                    offset : offset + size
                ]
                offset += size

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

    def attach_state(self, window: list[KVCacheBlock]) -> None:
        self.state = gc_untrack(window)
        for block in window:
            block.cache_ref_cnt += 1


class SnapshotLayout:
    """Block sizes and the history each group needs to resume a prefix."""

    def __init__(
        self,
        block_pool: BlockPool,
        block_sizes: Sequence[int],
        kv_group_ids: Sequence[int],
        state_groups: Mapping[int, PrefixLookupGroup],
        scheduler_block_size: int,
        allow_partial_hash_hits: bool,
        pending_group_ids: Sequence[int],
        tail_groups: Mapping[int, PrefixLookupGroup],
    ) -> None:
        self.pool = block_pool
        self.block_sizes = tuple(block_sizes)
        self.kv_group_ids = tuple(kv_group_ids)
        # Window groups, in the order of `Snapshot.state`.
        self.state_groups = state_groups
        prefix_and_state = (*kv_group_ids, *state_groups)
        self.hybrid = bool(state_groups)
        # Groups that can publish a state outside the request's block table.
        self.pending_group_ids = tuple(pending_group_ids)
        self.scheduler_block_size = scheduler_block_size
        self.allow_partial_hash_hits = allow_partial_hash_hits
        self.alignment = (
            block_pool.hash_block_size
            if allow_partial_hash_hits
            else scheduler_block_size
        )
        self.kv_tail_unit = lcm(
            self.alignment, *(self.block_sizes[gid] for gid in kv_group_ids)
        )
        # Snapshots inside a block (partial prefix-cache hits): a
        # full-attention delta may end in a tail block keyed at the node's
        # position, and a Mamba state may sit inside its block.
        self.sub_block = any(
            self.block_sizes[gid] > self.alignment for gid in prefix_and_state
        )
        # Drafter groups that read only the window before a request's end
        # (DFlash), by the tokens they read: a hit at `p` for a request of
        # `L` tokens needs their blocks in `[L - reach, p)`, which lookups
        # check in the pool. A node holds those its delta covers.
        self.tail_groups = tail_groups
        self.cacheable_group_ids = tuple(sorted((*prefix_and_state, *self.tail_groups)))
        self.hash_block_size = block_pool.hash_block_size
        self.window_reach = {
            gid: group.manager_cls.sliding_window_reach(group.manager_config)
            for gid, group in state_groups.items()
        }
        # Window-only layouts: snapshots composed at lookup (`_compose`).
        self.composable = self.hybrid and not self.pending_group_ids

    def key(self, block_hashes: Sequence[BlockHash], position: int) -> BlockHash:
        return block_hashes[position // self.hash_block_size - 1]

    def candidates(
        self,
        hashes: Sequence[BlockHash],
        limit: int,
        index: Mapping[BlockHash, Snapshot],
    ) -> Iterator[Snapshot]:
        """Try recent boundaries first. Bound a long miss by the first missing KV."""
        step = self.alignment
        positions = range(round_down(limit, step), 0, -step)
        if len(positions) > 128:
            for p in positions[:64]:
                if (node := index.get(self.key(hashes, p))) is not None:
                    yield node
            end = self.prefix_bound(hashes, positions[64])
            positions = range(round_down(end, step), 0, -step)
        for p in positions:
            if (node := index.get(self.key(hashes, p))) is not None:
                yield node

    def prefix_bound(self, hashes: Sequence[BlockHash], limit: int) -> int:
        """A missing full-attention block rules out all snapshots past it.

        Positive probes never imply a hit. Even if the pool has holes, we
        only prune at an observed miss, retaining possible partial tails.
        """
        gid = self.kv_group_ids[0]
        size = self.block_sizes[gid]
        lo, hi = 0, limit // size + 1
        probe = 1
        while lo + 1 < hi:
            if self.pool.get_cached_block(self.key(hashes, probe * size), [gid]):
                lo = probe
            else:
                hi = probe
            probe = (lo + hi) // 2
        return min(limit, hi * size - 1)

    def held_block(self, key: BlockHashWithGroupId) -> KVCacheBlock | None:
        """The pool's copy of `key` if a snapshot holds it (a block cached by
        a running request alone is its own to commit)."""
        for block in self.pool.cached_copies(key):
            if block.cache_ref_cnt:
                return block
        return None

    def window_at(
        self,
        hashes: Sequence[BlockHash],
        position: int,
        tables: Sequence[list[KVCacheBlock]] | None = None,
        states: Mapping[int, KVCacheBlock] | None = None,
        *,
        indexed_through: int | None = None,
    ) -> tuple[list[KVCacheBlock] | None, int]:
        """Return the window or the next position worth trying.

        Commit walks forward through request tables. Lookup walks backward
        through held blocks. Probe the edge that rules out the most windows.
        """
        out: list[KVCacheBlock] = []
        for gid, group in self.state_groups.items():
            if gid in self.pending_group_ids:
                if states is None or (state := states.get(gid)) is None:
                    return None, 0
                out.append(state)
                continue
            start, end = group.get_required_context_block_range(position, position)
            table = tables[gid] if tables is not None else None
            if table is not None and end > len(table):
                return None, 0
            bs = self.block_sizes[gid]
            window = []
            indices = (
                range(start, end) if table is None else range(end - 1, start - 1, -1)
            )
            for i in indices:
                key = make_block_hash_with_group_id(self.key(hashes, (i + 1) * bs), gid)
                block = table[i] if table is not None else None
                if block is None or block.block_hash is None:
                    block = self.held_block(key)
                elif block.block_hash != key:
                    block = None
                if block is None:
                    reach = self.window_reach[gid]
                    if table is None:
                        return None, i * bs if reach else position - self.alignment
                    if not reach:
                        return None, 0
                    # Past the last indexed window, only this table can supply
                    # a block. Skip the whole gap before trying another window.
                    if indexed_through is not None and (i + 1) * bs >= indexed_through:
                        while i + 1 < len(table) and table[i + 1].block_hash is None:
                            i += 1
                    return None, (i + 1) * bs + reach
                window.append(block)
            if table is not None:
                window.reverse()
            if len(self.state_groups) == 1:
                return window, 0
            out.extend(window)
        return out, 0

    def extend_hit(
        self,
        block_hashes: list[BlockHash],
        gid: int,
        position: int,
        limit: int,
    ) -> int:
        """Find a possible fork beyond the hit without replacing its blocks."""
        bs = self.block_sizes[gid]
        hbs = self.hash_block_size
        end = position
        for p in range(round_down(position, bs) + bs, limit + 1, bs):
            if not self.pool.get_cached_block(block_hashes[p // hbs - 1], [gid]):
                break
            end = p
        if not self.allow_partial_hash_hits:
            return end
        # Only the first missing full block can have a matching partial key.
        top = min(limit, round_down(end, bs) + bs - hbs)
        for i in range(top // hbs, end // hbs, -1):
            if self.pool.get_cached_block(block_hashes[i - 1], [gid]):
                return i * hbs
        return end

    def load_draft(
        self,
        block_hashes: Sequence[BlockHash],
        position: int,
        num_request_tokens: int,
        blocks: list[list[KVCacheBlock]],
    ) -> bool:
        """A failed candidate must leave the previous hit's draft windows intact."""
        draft = {}
        for gid, group in self.tail_groups.items():
            bs = self.block_sizes[gid]
            start, end = group.get_required_context_block_range(
                position, num_request_tokens
            )
            window = [self.pool.null_block] * start
            for i in range(start, end):
                key = self.key(block_hashes, min((i + 1) * bs, position))
                cached = self.pool.get_cached_block(key, [gid])
                if not cached:
                    return False
                window.append(cached[0])
            draft[gid] = window
        for gid, window in draft.items():
            blocks[gid] = window
        return True
