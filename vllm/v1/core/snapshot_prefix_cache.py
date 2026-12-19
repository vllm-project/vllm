# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot prefix caching (`--prefix-caching-mode snapshot`).

A snapshot at position `p` holds the blocks needed to resume at `p`.
Each group's manager defines the required context: the full prefix, a
sliding window or a recurrent state. Draft groups also depend on the
incoming request length, so their blocks are checked at lookup.
A node is keyed by the request's block hash at its position, so a request
matches the deepest node among its own block hashes.

Each node adds one cache reference per block it stores. Inherited blocks
stay with the parent. The pool tracks active request references separately.
An idle held block counts toward available capacity but stays off the free queue.
When the queue runs short, the pool asks the cache to evict snapshots.
A hybrid node can give up its state and keep shared KV for its children.

When hybrid Mamba models hit finer than a block (`--prefix-match-unit`, a
hash block smaller than the Mamba block, or decode context parallelism),
snapshots sit on hash-block boundaries inside a full-attention block, as
block mode's partial hits do. A partly filled block is then shared by the
snapshots inside it and keeps, of its keys, the ones a live node needs.

Invariant: a live node implies that every block of its chain is cached, so
a hit at `p` covers all of `[0, p)`. Every loss the cache did not choose
(connector evictions, rollbacks, re-keying) reaches `on_uncached`, which
repairs the node from another cached copy or drops it and its subtree.
"""

import itertools
from collections import OrderedDict
from collections.abc import (
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from functools import partial
from math import lcm
from typing import Protocol, cast

from vllm.utils.gc_utils import gc_untrack, untracked_list
from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.block_pool import Released
from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
from vllm.v1.core.kv_cache_manager import SnapshotHit
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    get_block_hash,
    get_group_id,
    make_block_hash_with_group_id,
    partial_hash_hits_enabled,
)
from vllm.v1.core.single_type_kv_cache_manager import SnapshotStorage, supersede_tip
from vllm.v1.core.snapshot_lookup import SnapshotLookup
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, PrefixLookupGroup
from vllm.v1.request import Request, RequestStatus


def snapshot_storage(group: KVCacheGroup) -> SnapshotStorage | None:
    """A derived manager may have different retention or allocation rules."""
    cls = group.manager_cls
    return cls.snapshot_storage if "snapshot_storage" in vars(cls) else None


def snapshot_layout_error(
    groups: Sequence[KVCacheGroup], dcp_world_size: int
) -> str | None:
    """Check compatibility before constructing a pool or any group manager."""
    has_prefix = False
    for group in groups:
        storage = snapshot_storage(group)
        if group.prefix_cacheable:
            if storage is None:
                return f"{group.manager_cls.__name__} groups"
            has_prefix |= storage == "prefix"
        if dcp_world_size > 1 and group.dcp_sharded and storage != "prefix":
            return "decode context parallelism with this layout"
    if not has_prefix:
        return "models without full-attention layers"
    return None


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
        return nodes[::-1]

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


class _ReqState:
    __slots__ = ("current_snapshot", "cut", "committing", "num_hit")

    def __init__(self, num_hit: int = 0) -> None:
        self.current_snapshot: Snapshot | None = None
        self.cut: Snapshot | None = None  # Unpinned remainder of a shortened hit.
        self.committing = True  # False once the chain can no longer grow.
        self.num_hit = num_hit


class SnapshotCachePool(Protocol):
    """Public block operations needed to save and restore a prefix."""

    hash_block_size: int
    num_gpu_blocks: int
    null_block: KVCacheBlock

    def block_keys(self, block: KVCacheBlock) -> Sequence[BlockHashWithGroupId]: ...

    def cached_copies(self, key: BlockHashWithGroupId) -> Sequence[KVCacheBlock]: ...

    def get_cached_block(
        self, block_hash: BlockHash, kv_cache_group_ids: list[int]
    ) -> list[KVCacheBlock] | None: ...

    def iter_cached_idle_blocks(self) -> Iterator[KVCacheBlock]: ...


class SnapshotLayout:
    """Block sizes and the history each group needs to resume a prefix."""

    def __init__(
        self,
        block_pool: SnapshotCachePool,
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
        self.lookup = SnapshotLookup(block_pool.hash_block_size, self.alignment)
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
        copies = self.pool.cached_copies(key)
        return copies[0] if copies and copies[0].cache_ref_cnt else None

    def window_at(
        self,
        hashes: Sequence[BlockHash],
        position: int,
        tables: Sequence[list[KVCacheBlock]] | None = None,
        states: Mapping[int, KVCacheBlock] | None = None,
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
                    return None, (i + 1) * bs + reach if reach else 0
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


class SnapshotLRU:
    """Order unpinned snapshots. Only the cache edits the tree or releases blocks."""

    def __init__(self) -> None:
        # Eviction candidates, least recently used first (by `last_use`).
        self.lru: OrderedDict[Snapshot, None] = OrderedDict()
        # Hybrid: superseded candidates, evicted before `lru` in FIFO order.
        self.deprioritized: OrderedDict[Snapshot, None] = OrderedDict()
        self.clock = 0
        self.tips: dict[BlockHash, BlockHash | None] = {}

    def clear(self) -> None:
        self.lru.clear()
        self.deprioritized.clear()
        self.tips.clear()
        self.clock = 0

    def candidates(self) -> Iterator[Snapshot]:
        return itertools.chain(self.deprioritized, self.lru)

    def discard(self, node: Snapshot) -> None:
        self.lru.pop(node, None)
        self.deprioritized.pop(node, None)

    def touch(self, node: Snapshot) -> None:
        self.clock += 1
        node.last_use = self.clock
        self.lru[node] = None

    def refresh_chain(self, tip: Snapshot) -> None:
        for node in tip.chain():
            self.clock += 1
            node.last_use = self.clock

    def deprioritize(self, node: Snapshot) -> None:
        self.discard(node)
        self.deprioritized[node] = None

    def restore_order(self, node: Snapshot) -> None:
        """Make `node` a candidate at its place by `last_use`."""
        if node.pins or node in self.lru:
            return
        older = []
        for n in self.lru:
            if n.last_use > node.last_use:
                break
            older.append(n)
        self.lru[node] = None
        self.lru.move_to_end(node, last=False)
        for n in reversed(older):
            self.lru.move_to_end(n, last=False)

    def finish_request(
        self,
        request: Request,
        rs: _ReqState,
        layout: SnapshotLayout,
        nodes: Mapping[BlockHash, Snapshot],
    ) -> None:
        """Age superseded checkpoints, keeping the previous turn for rollback."""
        if not layout.hybrid:
            if rs.current_snapshot is not None and rs.current_snapshot.alive:
                self.refresh_chain(rs.current_snapshot)
            return
        if not layout.pending_group_ids:
            return
        if request.status not in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_REPETITION,
        ):
            return
        tips = self.tips
        hashes = request.block_hashes
        junction = round_down(request.shared_prefix_boundary, layout.alignment)
        junction_key = None
        if 0 < junction <= len(hashes) * layout.hash_block_size:
            junction_key = layout.key(hashes, junction)
            tips.pop(junction_key, None)
        hit = layout.key(hashes, rs.num_hit) if rs.num_hit else None
        tip = rs.current_snapshot.key if rs.current_snapshot is not None else None
        if tip is None or tip in (hit, junction_key):
            return

        if (
            (prev := supersede_tip(tips, hit, tip)) is not None
            and (node := nodes.get(prev)) is not None
            and not node.pins
            and (node.state is not None or not node.children)
        ):
            self.deprioritize(node)

        if len(tips) > layout.pool.num_gpu_blocks:
            self.tips = {
                k: v
                for k, v in tips.items()
                if (entry := nodes.get(k)) is not None and entry.state is not None
            }

    def victim(self) -> Snapshot | None:
        """Prefer a snapshot that releases an idle block on its own."""
        shared = None
        for node in self.candidates():
            blocks = node.state if node.children else node.all_blocks()
            assert blocks is not None
            for block in blocks:
                if block.ref_cnt:
                    continue
                if block.cache_ref_cnt == 1:
                    return node
                if shared is None:
                    shared = node
        return shared


class SnapshotCache:
    """Track reusable prefixes independently of request block tables.

    A lookup may only be a probe. acquire() records the prefix a request
    actually uses. commit() updates the request's current snapshot.
    finish_request() drops the request's pin, leaving reusable snapshots cached.
    Pins affect eviction order. They do not increment block reference counts.
    """

    def __init__(
        self, layout: SnapshotLayout, eviction: SnapshotLRU | None = None
    ) -> None:
        self.layout = layout
        self.pool = layout.pool
        self.sub_block = layout.sub_block
        self.hybrid = layout.hybrid
        self.alignment = layout.alignment
        self.nodes: dict[BlockHash, Snapshot] = {}
        # Eviction can leave this upper bound loose, never too small.
        self._max_position = 0
        self.window_version = 0
        self.eviction = eviction if eviction is not None else SnapshotLRU()
        self.reqs: dict[str, _ReqState] = {}
        # A partial prefix published this step is not ready for copy-on-write.
        self._covered: set[BlockHash] = set()
        self._released: Released = []
        # A shared block can lose several partial keys in one eviction.
        self._trims: dict[int, KVCacheBlock] = {}

    def kept_keys(
        self, block: KVCacheBlock, *, rekey: bool = False
    ) -> dict[BlockHashWithGroupId, int]:
        """Only partial KV can keep earlier keys when a block grows."""
        assert block.block_hash is not None and block.block_hash_num_tokens
        gid = get_group_id(block.block_hash)
        if rekey and (not self.sub_block or gid not in self.layout.kv_group_ids):
            return {}
        keep = {}
        if gid in self.layout.kv_group_ids:
            for key in self.pool.block_keys(block):
                node = self.nodes.get(get_block_hash(key))
                if (
                    node is not None
                    and node.blocks[gid]
                    and node.blocks[gid][-1] is block
                ):
                    keep[key] = node.position
        if (
            gid not in self.layout.kv_group_ids
            or not block.block_hash_num_tokens % self.layout.block_sizes[gid]
        ):
            keep[block.block_hash] = block.block_hash_num_tokens
        return keep

    # Match.

    def match(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> SnapshotHit:
        """Return block tables, reusable tokens and the extra shared prefix.

        Probing does not pin a snapshot or refresh its recency. Only acquire()
        records which prefix a request actually uses.
        """
        if num_request_tokens is None:
            num_request_tokens = max_cache_hit_length + 1
        limit = min(
            max_cache_hit_length, len(block_hashes) * self.layout.hash_block_size
        )
        blocks: list[list[KVCacheBlock]] = [[] for _ in self.layout.block_sizes]
        layout = self.layout
        extra = 0
        composed = None
        while True:
            node = None
            for _, candidate in layout.lookup.candidates(
                block_hashes,
                min(limit, self._max_position),
                self.nodes,
                layout.prefix_bound,
            ):
                if self.hybrid and candidate.state is None:
                    continue
                if not layout.tail_groups or layout.load_draft(
                    block_hashes, candidate.position, num_request_tokens, blocks
                ):
                    node = candidate
                    break
            position = node.position if node is not None else 0
            if not layout.allow_partial_hash_hits:
                break
            end = limit
            for gid in layout.kv_group_ids:
                end = layout.extend_hit(block_hashes, gid, position, end)
                if gid == layout.kv_group_ids[0]:
                    extra = end - position
            # A partial key published this step is not ready for copying.
            if (
                not self._covered
                or not end
                or layout.key(block_hashes, end) not in self._covered
            ):
                break
            limit = end - 1
            blocks = [[] for _ in layout.block_sizes]
        if not layout.allow_partial_hash_hits and (self.hybrid or layout.tail_groups):
            # Only inspect the suffix for a future fork or a longer window hit.
            end = self.layout.extend_hit(
                block_hashes, self.layout.kv_group_ids[0], position, limit
            )
            if self.layout.composable and end >= position + self.alignment:
                composed = self._compose(
                    block_hashes, node, end, num_request_tokens, blocks
                )
                if composed is not None:
                    node, position = composed, composed.position
            extra = round_down(end, self.layout.scheduler_block_size) - position
        if node is not None:
            node.restore(self.layout, blocks)
        return SnapshotHit(tuple(blocks), node, position, extra, composed is not None)

    def _compose(
        self,
        block_hashes: Sequence[BlockHash],
        node: Snapshot | None,
        limit: int,
        num_request_tokens: int,
        hit_blocks: list[list[KVCacheBlock]],
    ) -> Snapshot | None:
        """Combine already-held windows beyond a hit without refreshing LRU."""
        g = self.alignment
        lo = node.position if node is not None else 0
        q = round_down(limit, g)
        delta: list[list[KVCacheBlock]] = [[] for _ in self.layout.block_sizes]
        while q > lo:
            window, earlier = self.layout.window_at(block_hashes, q)
            if window is None:
                q = round_down(earlier, g)
                continue
            # Only a complete window needs KV. A shorter candidate can
            # reuse the prefix already collected for a longer one.
            end = q
            for gid in self.layout.kv_group_ids:
                bs = self.layout.block_sizes[gid]
                first, stop = lo // bs, end // bs
                blocks = delta[gid]
                del blocks[stop - first :]
                for i in range(first + len(blocks), stop):
                    key = make_block_hash_with_group_id(
                        self.layout.key(block_hashes, (i + 1) * bs), gid
                    )
                    if (copy := self.layout.held_block(key)) is None:
                        end = round_down(i * bs, g)
                        break
                    blocks.append(copy)
            if end < q:
                q = end
                continue
            if self.layout.tail_groups and not self.layout.load_draft(
                block_hashes, q, num_request_tokens, hit_blocks
            ):
                q -= g
                continue
            key = self.layout.key(block_hashes, q)
            # Borrow the window. A scheduler probe must not acquire holds.
            candidate = Snapshot(key, node, q, tuple(delta))
            candidate.state = window
            return candidate
        return None

    # Request lifecycle.

    def acquire(self, request_id: str, hit: SnapshotHit) -> None:
        """Only the hit accepted by the scheduler gets a pin."""
        if request_id in self.reqs:
            return
        rs = self.reqs[request_id] = _ReqState(hit.num_tokens)
        node = hit.snapshot
        if node is None or not node.alive:
            return
        if node.position > hit.num_tokens:
            if not hit.composed:
                rs.cut = node
            while node is not None and node.position > hit.num_tokens:
                node = node.parent
        elif hit.composed:
            # The probe borrowed the window. Do not resurrect a lost hold.
            if (node.parent is not None and not node.parent.alive) or any(
                not block.cache_ref_cnt for block in node.all_blocks()
            ):
                rs.committing = False
                return
            assert node.state is not None
            existing = self.nodes.get(node.key)
            if existing is not None:
                if existing.state is None:
                    existing.attach_state(node.state)
                    self.window_version += 1
                node = existing
            else:
                self._insert_snapshot(node)
        if node is not None and node.alive:
            self._move_pin(rs, node)

    def local_hit_length(self, request_id: str) -> int:
        """Length borrowed from the cache, which rollback must preserve."""
        rs = self.reqs.get(request_id)
        return rs.num_hit if rs is not None else 0

    def _move_pin(self, rs: _ReqState, node: Snapshot | None) -> None:
        """Move the request's single pin. Only unpinned tips rejoin the LRU."""
        old = rs.current_snapshot
        if old is node:
            return
        if node is not None:
            node.pins += 1
            self.eviction.discard(node)
        rs.current_snapshot = node
        if old is None:
            return
        old.pins -= 1
        if not old.alive or old.pins:
            return
        if self.hybrid and old.state is None and not old.children:
            self._remove(old)
        elif old.state is not None or not old.children:
            self.eviction.touch(old)

    def committed_length(self, request_id: str) -> int:
        rs = self.reqs.get(request_id)
        if rs is None or rs.current_snapshot is None:
            return 0
        return rs.current_snapshot.position

    def commit(
        self,
        request_id: str,
        *,
        prefix_hash: BlockHash,
        position: int,
        block_tables: Sequence[list[KVCacheBlock]],
        state_blocks: list[KVCacheBlock] | None,
        cache_partial_block: CachePartialBlock | None = None,
    ) -> Released:
        """Advance this request to the snapshot for the prefix ending at position.

        The request ID selects the parent. The hash identifies the prefix
        across requests. Borrow the tables only to build a new segment or
        fill missing draft blocks. A KV-only tail does not advance the pin.
        """
        request_state = self.reqs.get(request_id)
        if request_state is None:
            request_state = self.reqs[request_id] = _ReqState()
        parent = request_state.current_snapshot
        if not request_state.committing or (parent is not None and not parent.alive):
            request_state.committing = False
            return []
        node = self.nodes.get(prefix_hash)
        kv_only = self.hybrid and state_blocks is None
        if node is None:
            # A shortened local hit can still supply KV to a deeper snapshot.
            cut = request_state.cut
            start = parent.position if parent is not None else 0
            if cut is not None and cut.alive and start < cut.position < position:
                parent = cut
            node = Snapshot.from_block_tables(
                self.layout, parent, prefix_hash, position, block_tables, state_blocks
            )
            if node is None:
                request_state.committing = False
                return []
            if (
                self.sub_block
                and self.hybrid
                and node.publish_partial_blocks(self.layout, cache_partial_block)
            ):
                self._covered.add(prefix_hash)
            node.add_draft_blocks(self.layout, block_tables)
            self._insert_snapshot(node)
            if kv_only:
                self.eviction.touch(node)
        elif not kv_only:
            if state_blocks is not None and node.state is None:
                if self.sub_block and self.layout.pending_group_ids:
                    if not node.restore_tails(self.layout, block_tables):
                        return []
                    if node.publish_partial_blocks(self.layout, cache_partial_block):
                        self._covered.add(prefix_hash)
                node.attach_state(state_blocks)
                if self.layout.composable:
                    self.window_version += 1
            node.add_draft_blocks(self.layout, block_tables)
        if not kv_only:
            self._move_pin(request_state, node)
        return self._take_released()

    def new_step_starts(self) -> None:
        self._covered.clear()

    def _insert_snapshot(self, node: Snapshot) -> None:
        node.retain(self.layout)
        self.nodes[node.key] = node
        if self.layout.composable:
            self.window_version += 1
        if node.position > self._max_position:
            self._max_position = node.position
        if node.parent is not None:
            node.parent.children.append(node.key)

    def finish_request(self, request: Request) -> Released:
        """End this request's use of the cache, including on abort or preemption.

        Full attention refreshes the whole chain. Hybrid snapshots become
        eviction candidates as the last request moves off each tip.
        The managers release the request's block references separately.
        """
        rs = self.reqs.pop(request.request_id, None)
        if rs is None:
            return []
        self.eviction.finish_request(request, rs, self.layout, self.nodes)
        self._move_pin(rs, None)
        return self._take_released()

    # Eviction.

    def evict(self, num_blocks: int) -> Released:
        """Release enough idle blocks to cover the pool's shortfall."""
        while num_blocks > 0:
            victim = self.eviction.victim()
            if victim is None:
                self._last_resort(num_blocks)
                break
            num_blocks -= self._drop(victim)
        return self._take_released()

    def _drop(self, node: Snapshot) -> int:
        """Drop candidate `node`: its state if it has children; return how
        many idle blocks lost their last hold."""
        return self._drop_state(node) if node.children else self._remove(node)

    def _last_resort(self, num_blocks: int) -> None:
        """Release the `num_blocks` held blocks that went idle first, as if a
        connector evicted them: their holders move to another cached copy or
        are dropped."""
        held = (b for b in self.pool.iter_cached_idle_blocks() if b.cache_ref_cnt)
        lost = {}
        for block in itertools.islice(held, num_blocks):
            assert block.block_hash is not None
            lost[block.block_id] = (block, block.block_hash)
        self._invalidate(lost)

    def _take_released(self) -> list[list[KVCacheBlock]]:
        released, self._released = self._released, []
        if self._trims:
            shared = [b for b in self._trims.values() if b.cache_ref_cnt]
            if shared:
                released.append(shared)
            self._trims.clear()
        return released

    def _reclaim(self, blocks: Sequence[KVCacheBlock]) -> int:
        """Report each last reference once. Only idle blocks count as freed."""
        released = []
        freed = 0
        for block in blocks:
            assert block.cache_ref_cnt > 0
            block.cache_ref_cnt -= 1
            if not block.cache_ref_cnt:
                released.append(block)
                if not block.ref_cnt:
                    freed += 1
            elif self.sub_block:
                self._trims[block.block_id] = block
        if released:
            self._released.append(released)
        return freed

    def _drop_state(self, node: Snapshot) -> int:
        assert node.state is not None
        state, node.state = node.state, None
        self.eviction.discard(node)
        moved = self._reclaim(state)
        if not node.children and not node.pins:
            moved += self._remove(node)
        elif self.sub_block and self.layout.pending_group_ids:
            # Children inherit complete KV blocks only. Each has its own tail.
            for gid in self.layout.kv_group_ids:
                if node.position % self.layout.block_sizes[gid]:
                    moved += self._reclaim((node.blocks[gid].pop(),))
        return moved

    def _remove(self, node: Snapshot) -> int:
        """Remove `node` and its subtree; cascade to the ancestors that are
        left with nothing to resume from."""
        moved = 0
        stack = [node]
        while stack:
            n = stack.pop()
            if n.children:
                stack.extend([self.nodes[key] for key in n.children])
            moved += self._delete(n)
        node.children.clear()
        parent = node.parent
        while parent is not None and parent.alive:
            parent.children.remove(node.key)
            if parent.children or parent.pins or parent.state is not None:
                break
            if not self.hybrid:
                self.eviction.restore_order(parent)
                break
            # A KV-only node with no children and no pins resumes nothing.
            node, parent = parent, parent.parent
            moved += self._delete(node)
        return moved

    def _delete(self, node: Snapshot) -> int:
        node.alive = False
        del self.nodes[node.key]
        self.eviction.discard(node)
        return self._reclaim(node.all_blocks())

    def _replace_block(
        self,
        nodes: Sequence[Snapshot],
        gid: int,
        block: KVCacheBlock,
        copy: KVCacheBlock,
    ) -> None:
        """Move exactly the references that used the replaced key."""
        for node in nodes:
            blocks = node.group_blocks(self.layout, gid)
            assert blocks is not None
            blocks[blocks.index(block)] = copy
        copy.cache_ref_cnt += len(nodes)
        block.cache_ref_cnt -= len(nodes)
        if not block.cache_ref_cnt:
            self._released.append([block])

    def rehome(self, block: KVCacheBlock, copy: KVCacheBlock) -> Released:
        """A partial copy moves every key of one physical block together."""
        assert block.block_hash is not None
        gid = get_group_id(block.block_hash)
        nodes = []
        for key in self.pool.block_keys(block):
            node = self.nodes.get(get_block_hash(key))
            if node is not None:
                blocks = node.group_blocks(self.layout, gid)
                if blocks and block in blocks:
                    nodes.append(node)
        assert len(nodes) == block.cache_ref_cnt
        self._replace_block(nodes, gid, block, copy)
        return self._take_released()

    def on_uncached(
        self, lost: Mapping[int, tuple[KVCacheBlock, BlockHashWithGroupId]]
    ) -> list[list[KVCacheBlock]]:
        """Repair or invalidate snapshots after external block losses."""
        self._invalidate(lost, ordered=True)
        return self._take_released()

    def _invalidate(
        self,
        lost: Mapping[int, tuple[KVCacheBlock, BlockHashWithGroupId]],
        ordered: bool = False,
    ) -> None:
        """Only forced eviction needs to find owners. Scan once for the batch.
        `ordered` handles the losses in the order of `lost`, as if each came
        alone."""
        affected: dict[tuple[int, BlockHashWithGroupId], list[Snapshot]] = {}
        for node in self.nodes.values():
            for block in node.all_blocks():
                if block.block_id not in lost:
                    continue
                _, key = lost[block.block_id]
                gid = get_group_id(key)
                if node.uses_prefix_key(self.layout, gid, block):
                    key = make_block_hash_with_group_id(node.key, gid)
                affected.setdefault((block.block_id, key), []).append(node)

        items = list(affected.items())
        if ordered:
            rank = {block_id: i for i, block_id in enumerate(lost)}
            items.sort(key=lambda item: rank[item[0][0]])
        for (block_id, key), nodes in items:
            gid = get_group_id(key)
            block, _ = lost[block_id]
            # A previous loss may have removed the branch, or dropped its
            # checkpoint and released just the partial tail.
            nodes = [
                node
                for node in nodes
                if node.alive
                and (group := node.group_blocks(self.layout, gid)) is not None
                and (node.state is not None or not self.sub_block or block in group)
            ]
            if not nodes:
                continue
            # Only an active copy is guaranteed to survive the eviction batch.
            copies = self.pool.cached_copies(key)
            copy = next(
                (
                    b
                    for b in copies
                    if b.ref_cnt
                    and b is not block
                    and not b.cache_ref_cnt
                    and (b.block_hash == key or self.sub_block)
                ),
                None,
            )
            if copy is not None:
                self._replace_block(nodes, gid, block, copy)
                continue
            for node in nodes:
                if not node.alive:
                    continue
                if gid in self.layout.tail_groups:
                    node.blocks[gid].remove(block)
                    self._reclaim((block,))
                elif gid in self.layout.state_groups:
                    self._drop_state(node)
                else:
                    self._remove(node)

    def clear(self) -> None:
        """Drop every snapshot."""
        for node in self.nodes.values():
            node.alive = False
        self.nodes.clear()
        self._max_position = 0
        self.eviction.clear()
        self.reqs.clear()
        self._covered.clear()


class SnapshotKVCacheCoordinator(KVCacheCoordinator):
    """Prefix caching by snapshot: one cache over every prefix-cacheable
    group, classified by `snapshot_storage`. Needs a full-attention
    group."""

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
        allow_partial_hash_hits: bool = True,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            True,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
        groups = kv_cache_config.kv_cache_groups
        kv_group_ids: list[int] = []
        state_groups: dict[int, PrefixLookupGroup] = {}
        pending_group_ids: list[int] = []
        self._checkpoints: dict[str, dict[int, dict[int, KVCacheBlock]]] = {}
        tail_groups: dict[int, PrefixLookupGroup] = {}
        for gid, (group, manager) in enumerate(zip(groups, self.single_type_managers)):
            if not group.prefix_cacheable:
                continue
            kind = snapshot_storage(group)
            if kind == "prefix":
                kv_group_ids.append(gid)
                continue
            lookup = PrefixLookupGroup(group.manager_config, manager.block_size, [gid])
            if kind == "tail":
                tail_groups[gid] = lookup
            else:
                state_groups[gid] = lookup
                if kind == "checkpoint":
                    pending_group_ids.append(gid)
                    manager.on_checkpoint = self._record_checkpoint
        # Partial hits as `HybridKVCacheCoordinator` has them: snapshots then
        # sit on hash-block boundaries inside a block.
        self.enable_partial_hash_hits = allow_partial_hash_hits and (
            partial_hash_hits_enabled(
                groups,
                hash_block_size,
                dcp_world_size,
                [type(manager) for manager in self.single_type_managers],
            )
        )
        alignment = (
            hash_block_size if self.enable_partial_hash_hits else scheduler_block_size
        )
        for manager in self.single_type_managers:
            manager.cache_hit_alignment_tokens = alignment
        if kv_cache_config.cache_hit_alignment_tokens not in (None, alignment):
            raise ValueError(
                "Expected prefix-cache hits every "
                f"{kv_cache_config.cache_hit_alignment_tokens}"
                f" tokens but the KV cache groups require {alignment}."
            )
        self.layout = SnapshotLayout(
            self.block_pool,
            self.group_block_sizes,
            kv_group_ids,
            state_groups,
            scheduler_block_size=scheduler_block_size,
            allow_partial_hash_hits=self.enable_partial_hash_hits,
            pending_group_ids=pending_group_ids,
            tail_groups=tail_groups,
        )
        self.snapshot_cache = SnapshotCache(self.layout)
        # Previously checked window positions, valid until a sibling adds a window.
        self._checked_windows: dict[str, tuple[int, int]] = {}
        self.block_pool.set_eviction_source(
            self.snapshot_cache, hashes=self.snapshot_cache
        )
        # As on `HybridKVCacheCoordinator` (read by the aux output connector).
        self.full_attention_group_id = kv_group_ids[0]

    def get_num_cacheable_tokens(self, num_computed_tokens: int) -> int:
        # As `HybridKVCacheCoordinator`: sub-block Mamba tails publish only at
        # the exact chunk end.
        if self.enable_partial_hash_hits:
            return num_computed_tokens
        return round_down(num_computed_tokens, self.scheduler_block_size)

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        hit = self.snapshot_cache.match(
            block_hashes, max_cache_hit_length, num_request_tokens
        )
        return (
            cast(tuple[list[KVCacheBlock], ...], hit.blocks),
            hit.num_tokens,
            hit.extra,
        )

    def new_step_starts(self) -> None:
        super().new_step_starts()
        self.snapshot_cache.new_step_starts()

    def _record_checkpoint(
        self, request_id: str, gid: int, position: int, block: KVCacheBlock
    ) -> None:
        """Stage the manager's own state until all groups finish caching."""
        if position % self.snapshot_cache.alignment == 0 and not block.cache_ref_cnt:
            self._checkpoints.setdefault(request_id, {}).setdefault(position, {})[
                gid
            ] = block

    def _commit_snapshots(
        self,
        request: Request,
        tables: Sequence[list[KVCacheBlock]],
        *,
        final_length: int | None = None,
    ) -> None:
        """Commit complete recovery points from a load, prefill or decode."""
        cache = self.snapshot_cache
        pool = self.block_pool
        rid = request.request_id
        layout = self.layout
        checkpoints = self._checkpoints.pop(rid, {})
        start = cache.committed_length(rid)
        if layout.pending_group_ids:
            # Only positions actually produced by a checkpoint group can resume.
            positions: Iterable[int] = sorted(checkpoints)
        else:
            end = min(
                self.single_type_managers[gid].num_cached_block.get(rid, 0)
                * self.group_block_sizes[gid]
                for gid in layout.kv_group_ids
            )
            if layout.composable:
                previous = self._checked_windows.pop(rid, None)
                # On free, retained windows can appear behind the cursor.
                if final_length is None:
                    if previous is not None and previous[0] == cache.window_version:
                        start = max(
                            start, round_down(min(previous[1], end), layout.alignment)
                        )
                    self._checked_windows[rid] = (cache.window_version, end)
            positions = range(start + layout.alignment, end + 1, layout.alignment)

        # A later pass can use newly loaded blocks or a sibling's window.
        blocked_until = start + layout.alignment
        # Only partial-block events need the original request's token metadata.
        cache_partial_block = (
            partial(pool.cache_partial_block, request) if layout.sub_block else None
        )
        for p in positions:
            if p < blocked_until:
                continue
            state = None
            if checkpoints and len(layout.pending_group_ids) == len(
                layout.state_groups
            ):
                # Checkpoint-only groups have already supplied the exact state.
                groups = checkpoints[p]
                if len(groups) != len(layout.pending_group_ids):
                    continue
                state = [groups[gid] for gid in layout.pending_group_ids]
            elif layout.hybrid:
                state, blocked_until = layout.window_at(
                    request.block_hashes, p, tables, checkpoints.get(p)
                )
                if state is None:
                    continue
            released = cache.commit(
                rid,
                prefix_hash=layout.key(request.block_hashes, p),
                position=p,
                block_tables=tables,
                state_blocks=state,
                cache_partial_block=cache_partial_block,
            )
            if released:
                pool.release_cache_held(released)

        if final_length is not None and layout.kv_tail_unit < self.scheduler_block_size:
            # Keep complete KV after the final checkpoint for future forks.
            last = round_down(final_length, self.scheduler_block_size)
            end = round_down(final_length, layout.kv_tail_unit)
            if last <= cache.committed_length(rid) < end:
                released = cache.commit(
                    rid,
                    prefix_hash=layout.key(request.block_hashes, end),
                    position=end,
                    block_tables=tables,
                    state_blocks=None,
                )
                pool.release_cache_held(released)
        if checkpoints:
            # Discard states from incomplete recovery points.
            pool.evict_blocks(
                [
                    block.block_id
                    for groups in checkpoints.values()
                    for block in groups.values()
                    if not block.cache_ref_cnt
                ]
            )

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        rid = request.request_id
        self._cache_group_blocks(request, num_computed_tokens)
        if not self.layout.pending_group_ids or rid in self._checkpoints:
            self._commit_snapshots(request, self.get_blocks(rid))

    def _cache_windows_on_free(
        self, request: Request, tables: Sequence[list[KVCacheBlock]], boundary: int
    ) -> None:
        """Hash the windows ending at the same boundary as the decode state."""
        if not 0 < boundary <= len(request.block_hashes) * self.layout.hash_block_size:
            return
        for gid, group in self.layout.state_groups.items():
            if gid in self.layout.pending_group_ids:
                continue
            bs = self.group_block_sizes[gid]
            start, end = group.get_required_context_block_range(boundary, boundary)
            blocks = tables[gid]
            if end > len(blocks):
                continue
            self.block_pool.cache_full_blocks(
                request=request,
                blocks=blocks,
                num_cached_blocks=start,
                num_full_blocks=end,
                block_size=bs,
                kv_cache_group_id=gid,
                block_mask=[b.block_hash is None for b in blocks[start:end]],
                materialized=True,
            )

    def _finish_request(self, request: Request) -> None:
        """Finish cache bookkeeping while the managers still hold the blocks."""
        cache = self.snapshot_cache
        tables = self.get_blocks(request.request_id)
        hit_length = cache.local_hit_length(request.request_id)
        self._rollback_uncomputed_blocks(request, tables, hit_length)
        for manager in self.single_type_managers:
            manager.cache_blocks_on_free(request)
        processed = max(0, request.num_computed_tokens - request.num_in_flight_tokens)
        boundary = round_down(processed, self.scheduler_block_size)
        self._cache_windows_on_free(request, tables, boundary)
        self._commit_snapshots(request, tables, final_length=processed)
        self._discard_unused_hashes(tables, hit_length)
        self.block_pool.release_cache_held(cache.finish_request(request))

    def _rollback_uncomputed_blocks(
        self, request: Request, tables: Sequence[list[KVCacheBlock]], hit_length: int
    ) -> None:
        # Blocks this request hashed for a step that never ran (preempted
        # inside the scheduling step that cached them) hold no KV. A failed
        # async load frees the request at 0 computed tokens; its hit stays.
        for gid in self.layout.cacheable_group_ids:
            for block in tables[gid][hit_length // self.group_block_sizes[gid] :]:
                if (
                    block.block_hash is not None
                    and block.block_hash_num_tokens is not None
                    and block.block_hash_num_tokens > request.num_computed_tokens
                ):
                    self.block_pool.evict_blocks((block.block_id,))

    def _discard_unused_hashes(
        self, tables: Sequence[list[KVCacheBlock]], hit_length: int
    ) -> None:
        cache = self.snapshot_cache
        pool = self.block_pool
        # Open tails, duplicate copies and states no snapshot uses. In the hit,
        # only blocks left with a partial-tail key (their node was dropped):
        # no snapshot can own them. A block another request holds is
        # uncached when that one frees it (`free_blocks`).
        for gid in self.layout.cacheable_group_ids:
            bs = self.group_block_sizes[gid]
            for i, block in enumerate(tables[gid]):
                if (
                    block.block_hash is not None
                    and not block.cache_ref_cnt
                    and block.ref_cnt == 1
                    and (
                        i >= hit_length // bs
                        or block.block_hash_num_tokens != (i + 1) * bs
                    )
                ):
                    pool.evict_blocks((block.block_id,))
                elif (
                    cache.sub_block
                    and block.cache_ref_cnt
                    and (
                        block.block_hash_num_tokens != (i + 1) * bs
                        or len(pool.block_keys(block)) > 1
                    )
                ):
                    # A held block always keeps its full key. Only partial
                    # or additional keys can need trimming.
                    pool.retain_block_hashes(block, cache.kept_keys(block))

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        self._finish_request(request)
        return self._order_blocks_for_free(
            [
                m.pop_blocks_for_free(request.request_id)
                for m in self.single_type_managers
            ]
        )
