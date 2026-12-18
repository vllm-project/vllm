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
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from math import lcm
from typing import Literal, Protocol, cast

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
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    DFlashSlidingWindowManager,
    FullAttentionManager,
    MambaManager,
    SingleTypeKVCacheManager,
    SlidingWindowManager,
    supersede_tip,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, PrefixLookupGroup
from vllm.v1.request import Request, RequestStatus

SnapshotGroupKind = Literal["kv", "window", "tail"]

# Exact classes: a subclass of a listed manager (e.g. `SparseSlidingWindowManager`
# or `HiSparseHostManager`) is unsupported until it is listed.
_SNAPSHOT_GROUP_KINDS: dict[type[SingleTypeKVCacheManager], SnapshotGroupKind] = {
    FullAttentionManager: "kv",
    DFlashSlidingWindowManager: "tail",
    SlidingWindowManager: "window",
    ChunkedLocalAttentionManager: "window",
    MambaManager: "window",
}


def snapshot_group_kind(group: KVCacheGroup) -> SnapshotGroupKind | None:
    """How a snapshot keeps a prefix-cacheable group, or None if snapshot mode
    does not support its manager.

    - `kv`: the KV of the whole prefix (full attention).
    - `window`: the window ending at the snapshot, whatever its size (sliding
      window, chunked local attention, Mamba state).
    - `tail`: nothing. A DFlash or DSpark drafter reads its window only
      before the request's end, so a hit checks those blocks in the pool.
    """
    return _SNAPSHOT_GROUP_KINDS.get(group.manager_cls)


class SnapshotNode:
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
        parent: "SnapshotNode | None",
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
        # Running requests whose tip is this node.
        self.pins = 0
        self.alive = True
        # Clock value of the last touch: a full-attention release through
        # it, or its unpin.
        self.last_use = 0
        gc_untrack(self)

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
            and self.blocks[gid][-1] is block
        )

    def chain(self) -> list["SnapshotNode"]:
        """The nodes from the root to this one."""
        nodes: list[SnapshotNode] = []
        node: SnapshotNode | None = self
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
                if ancestor is not self and ancestor.position % bs:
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

    def attach_state(self, window: list[KVCacheBlock]) -> None:
        self.state = gc_untrack(window)
        for block in window:
            block.cache_ref_cnt += 1


class _ReqState:
    __slots__ = ("tip", "committing", "num_hit")

    def __init__(self, num_hit: int = 0) -> None:
        self.tip: SnapshotNode | None = None  # Pinned while the request runs.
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

    def cache_partial_block(
        self,
        request: Request,
        block: KVCacheBlock,
        num_tokens: int,
        kv_cache_group_id: int,
        block_size: int,
    ) -> BlockHashWithGroupId | None: ...

    def iter_cached_idle_blocks(self) -> Iterator[KVCacheBlock]: ...


_Holder = tuple["SnapshotNode", int]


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
        # Window groups, in the order of `SnapshotNode.state`.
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
        # Window-only layouts: snapshots composed at lookup (`_compose`).
        self.composable = self.hybrid and not self.pending_group_ids

    def key(self, block_hashes: Sequence[BlockHash], position: int) -> BlockHash:
        return block_hashes[position // self.hash_block_size - 1]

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
        states: Mapping[tuple[int, int], KVCacheBlock] | None = None,
        missing: dict[int, int] | None = None,
    ) -> list[KVCacheBlock] | None:
        """Collect complete windows in group order. Without a request, only
        existing snapshots may supply blocks."""
        out: list[KVCacheBlock] = []
        for gid, group in self.state_groups.items():
            if gid in self.pending_group_ids:
                if states is None or (state := states.get((gid, position))) is None:
                    return None
                out.append(state)
                continue
            start, end = group.get_required_context_block_range(position, position)
            if missing and start <= missing.get(gid, -1) < end:
                return None
            table = tables[gid] if tables is not None else None
            if table is not None and end > len(table):
                return None
            bs = self.block_sizes[gid]
            window = []
            # Probe the newest block first. A later window can skip this gap.
            for i in reversed(range(start, end)):
                key = make_block_hash_with_group_id(self.key(hashes, (i + 1) * bs), gid)
                block = table[i] if table is not None else None
                if block is None or block.block_hash is None:
                    block = self.held_block(key)
                elif block.block_hash != key:
                    block = None
                if block is None:
                    if missing is not None:
                        missing[gid] = i
                    return None
                window.append(block)
            if len(self.state_groups) == 1:
                window.reverse()
                return window
            out.extend(reversed(window))
        return out


@dataclass(slots=True)
class Snapshot:
    """One save point. Its request tables are borrowed only during commit."""

    request: Request
    position: int
    tables: Sequence[Sequence[KVCacheBlock]]
    state: list[KVCacheBlock] | None

    def new_blocks(
        self, layout: SnapshotLayout, start: int, covered: set[BlockHash]
    ) -> list[list[KVCacheBlock]] | None:
        """Keep only KV beyond the parent. Publish partial keys after all
        groups pass, so a rejected snapshot cannot leave a key behind."""
        end = self.position
        blocks: list[list[KVCacheBlock]] = [[] for _ in layout.block_sizes]
        partial = []
        for gid in layout.kv_group_ids:
            bs = layout.block_sizes[gid]
            first, stop = start // bs, cdiv(end, bs)
            delta = list(self.tables[gid][first:stop])
            if len(delta) != stop - first:
                return None
            for i, block in enumerate(delta, first):
                if block.is_null:
                    return None
                if (i + 1) * bs > end:
                    key = layout.key(self.request.block_hashes, end)
                    if make_block_hash_with_group_id(
                        key, gid
                    ) not in layout.pool.block_keys(block):
                        if not layout.hybrid:
                            return None
                        partial.append((gid, block))
                elif (
                    block.block_hash is None
                    or block.block_hash_num_tokens != (i + 1) * bs
                    or block.cache_ref_cnt
                    and not (i == first and start % bs)
                ):
                    return None
            blocks[gid] = delta
        for gid, block in partial:
            layout.pool.cache_partial_block(
                self.request, block, end, gid, layout.block_sizes[gid]
            )
            covered.add(layout.key(self.request.block_hashes, end))
        return blocks


class SnapshotCache:
    """Track reusable prefixes independently of request block tables.

    A lookup may only be a probe. acquire() records the prefix a request
    actually uses. commit() advances its tip as new snapshots become available.
    finish_request() drops the request's pin, leaving reusable snapshots cached.
    Pins affect eviction order. They do not increment block reference counts.
    """

    def __init__(self, layout: SnapshotLayout) -> None:
        self.layout = layout
        self.pool = layout.pool
        self.sub_block = layout.sub_block
        self.hybrid = layout.hybrid
        self.alignment = layout.alignment
        self.nodes: dict[BlockHash, SnapshotNode] = {}
        # Eviction candidates, least recently used first (by `last_use`).
        self.lru: OrderedDict[SnapshotNode, None] = OrderedDict()
        # Hybrid: superseded candidates, evicted before `lru` in FIFO order.
        self.deprioritized: OrderedDict[SnapshotNode, None] = OrderedDict()
        # Hybrid tip chains by key, as `MambaManager._tips`.
        self.tips: dict[BlockHash, BlockHash | None] = {}
        self.clock = 0
        self.reqs: dict[str, _ReqState] = {}
        # A partial prefix published this step is not ready for copy-on-write.
        self._covered: set[BlockHash] = set()
        self._released: Released = []
        # A shared block can lose several partial keys in one eviction.
        self._trims: dict[int, KVCacheBlock] = {}

    def kept_keys(self, block: KVCacheBlock) -> dict[BlockHashWithGroupId, int]:
        """A partial KV key belongs to the snapshot ending at that boundary."""
        assert block.block_hash is not None and block.block_hash_num_tokens
        gid = get_group_id(block.block_hash)
        keep = {}
        if gid in self.layout.kv_group_ids:
            for key in self.pool.block_keys(block):
                node = self.nodes.get(get_block_hash(key))
                if node is not None and node.blocks[gid][-1] is block:
                    keep[key] = node.position
        if (
            gid not in self.layout.kv_group_ids
            or not block.block_hash_num_tokens % self.layout.block_sizes[gid]
        ):
            keep[block.block_hash] = block.block_hash_num_tokens
        return keep

    def _eligible(self, node: SnapshotNode) -> bool:
        if not node.alive or node.pins:
            return False
        if self.hybrid:
            # A KV-only leaf is a finished request's tail (`_keep_kv_tail`).
            return node.state is not None or not node.children
        return not node.children

    def _resumable(self, node: SnapshotNode | None) -> bool:
        return node is not None and (not self.hybrid or node.state is not None)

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
        node = self._find_snapshot(block_hashes, limit, num_request_tokens, blocks)
        position = node.position if node is not None else 0
        extra = 0
        if self.layout.allow_partial_hash_hits:
            # A new partial key can refer to KV this step has not written yet.
            # Only retry below it if it actually ends the shared prefix.
            while True:
                end = limit
                for gid in self.layout.kv_group_ids:
                    end = self._extend_hit(block_hashes, gid, position, end)
                    if gid == self.layout.kv_group_ids[0]:
                        extra = end - position
                if (
                    not self._covered
                    or not end
                    or self.layout.key(block_hashes, end) not in self._covered
                ):
                    break
                limit = end - 1
                if limit < position:
                    blocks = [[] for _ in self.layout.block_sizes]
                    node = self._find_snapshot(
                        block_hashes, limit, num_request_tokens, blocks
                    )
                    position = node.position if node is not None else 0
        elif self.hybrid or self.layout.tail_groups:
            # Only inspect the suffix for a future fork or a longer window hit.
            end = self._extend_hit(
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
        return SnapshotHit(tuple(blocks), node, position, extra)

    def _extend_hit(
        self,
        block_hashes: list[BlockHash],
        gid: int,
        position: int,
        limit: int,
    ) -> int:
        """Find a possible fork beyond the hit without replacing its blocks."""
        bs = self.layout.block_sizes[gid]
        hbs = self.layout.hash_block_size
        end = position
        for p in range(round_down(position, bs) + bs, limit + 1, bs):
            if not self.pool.get_cached_block(block_hashes[p // hbs - 1], [gid]):
                break
            end = p
        if not self.layout.allow_partial_hash_hits:
            return end
        # Only the first missing full block can have a matching partial key.
        top = min(limit, round_down(end, bs) + bs - hbs)
        for i in range(top // hbs, end // hbs, -1):
            if self.pool.get_cached_block(block_hashes[i - 1], [gid]):
                return i * hbs
        return end

    def _find_snapshot(
        self,
        block_hashes: Sequence[BlockHash],
        max_length: int,
        num_request_tokens: int,
        blocks: list[list[KVCacheBlock]],
    ) -> SnapshotNode | None:
        nodes = self.nodes
        if not nodes:
            return None
        step = self.alignment // self.layout.hash_block_size
        end = min(max_length // self.layout.hash_block_size, len(block_hashes))
        # A live snapshot already holds the KV along its path. Only a
        # drafter's required window depends on the incoming request length.
        for i in range(round_down(end, step), 0, -step):
            node = nodes.get(block_hashes[i - 1])
            if node is None or (self.hybrid and node.state is None):
                continue
            if not self.layout.tail_groups or self._load_draft(
                block_hashes, node.position, num_request_tokens, blocks
            ):
                return node
        return None

    def _load_draft(
        self,
        block_hashes: Sequence[BlockHash],
        position: int,
        num_request_tokens: int,
        blocks: list[list[KVCacheBlock]],
    ) -> bool:
        """A failed candidate must leave the previous hit's draft windows intact."""
        draft = {}
        for gid, group in self.layout.tail_groups.items():
            bs = self.layout.block_sizes[gid]
            start, end = group.get_required_context_block_range(
                position, num_request_tokens
            )
            window = [self.pool.null_block] * start
            for i in range(start, end):
                key = self.layout.key(block_hashes, min((i + 1) * bs, position))
                cached = self.pool.get_cached_block(key, [gid])
                if not cached:
                    return False
                window.append(cached[0])
            draft[gid] = window
        for gid, window in draft.items():
            blocks[gid] = window
        return True

    def _compose(
        self,
        block_hashes: Sequence[BlockHash],
        node: SnapshotNode | None,
        limit: int,
        num_request_tokens: int,
        hit_blocks: list[list[KVCacheBlock]],
    ) -> SnapshotNode | None:
        """Combine already-held windows beyond a hit without refreshing LRU."""
        g = self.alignment
        lo = node.position if node is not None else 0
        top = round_down(limit, g)
        blocks: list[list[KVCacheBlock]] = [[] for _ in self.layout.block_sizes]
        for gid in self.layout.kv_group_ids:
            bs = self.layout.block_sizes[gid]
            for i in range(lo // bs, top // bs):
                key = make_block_hash_with_group_id(
                    self.layout.key(block_hashes, (i + 1) * bs), gid
                )
                if (copy := self.layout.held_block(key)) is None:
                    break
                blocks[gid].append(copy)
            top = min(top, round_down((lo // bs + len(blocks[gid])) * bs, g))
        for q in range(top, lo, -g):
            window = self.layout.window_at(block_hashes, q)
            if window is None or (
                self.layout.tail_groups
                and not self._load_draft(
                    block_hashes, q, num_request_tokens, hit_blocks
                )
            ):
                continue
            key = self.layout.key(block_hashes, q)
            if (existing := self.nodes.get(key)) is not None:
                # A KV-only node (its state was dropped).
                existing.attach_state(window)
                if self._eligible(existing) and existing not in self.lru:
                    self._insert_lru(existing)
                return existing
            delta = [
                b[
                    : cdiv(q, self.layout.block_sizes[gid])
                    - lo // self.layout.block_sizes[gid]
                ]
                for gid, b in enumerate(blocks)
            ]
            new = self._insert_snapshot(node, q, key, delta, window)
            self._insert_lru(new)
            return new
        return None

    # Request lifecycle.

    def acquire(self, request_id: str, hit: SnapshotHit) -> None:
        """Only the hit accepted by the scheduler gets a pin."""
        if request_id in self.reqs:
            return
        rs = self.reqs[request_id] = _ReqState(hit.num_tokens)
        node = hit.snapshot
        if node is not None and node.alive and self._resumable(node):
            self._move_pin(rs, node)

    def local_hit_length(self, request_id: str) -> int:
        """Length borrowed from the cache, which rollback must preserve."""
        rs = self.reqs.get(request_id)
        return rs.num_hit if rs is not None else 0

    def _move_pin(self, rs: _ReqState, node: SnapshotNode | None) -> None:
        """Move the request's single pin. Only unpinned tips rejoin the LRU."""
        old = rs.tip
        if old is node:
            return
        if node is not None:
            node.pins += 1
            self._remove_from_eviction_queues(node)
        rs.tip = node
        if old is None:
            return
        old.pins -= 1
        if not old.alive or old.pins:
            return
        if self.hybrid and old.state is None and not old.children:
            self._remove(old)
        elif self._eligible(old):
            self._add_to_lru(old)

    def _remove_from_eviction_queues(self, node: SnapshotNode) -> None:
        self.lru.pop(node, None)
        self.deprioritized.pop(node, None)

    def _add_to_lru(self, node: SnapshotNode) -> None:
        self.clock += 1
        node.last_use = self.clock
        self.lru[node] = None

    def committed_length(self, request_id: str) -> int:
        rs = self.reqs.get(request_id)
        return rs.tip.position if rs is not None and rs.tip is not None else 0

    def commit(self, snapshot: Snapshot) -> Released:
        """Link one save point to the request's prefix and pin its new tip."""
        rid = snapshot.request.request_id
        rs = self.reqs.get(rid)
        if rs is None:
            rs = self.reqs[rid] = _ReqState()
        if not rs.committing or (rs.tip is not None and not rs.tip.alive):
            rs.committing = False
            return []
        p = snapshot.position
        hashes = snapshot.request.block_hashes
        key = self.layout.key(hashes, p)
        node = self.nodes.get(key)
        tail = self.hybrid and snapshot.state is None
        if node is None:
            if rs.tip is None and rs.num_hit and not tail:
                # A connector may have accepted a shorter prefix.
                self._move_pin(rs, self._deepest_on_path(hashes, p))
            start = rs.tip.position if rs.tip is not None else 0
            delta = snapshot.new_blocks(self.layout, start, self._covered)
            if delta is None:
                rs.committing = False
                return []
            node = self._insert_snapshot(
                rs.tip, p, key, delta, snapshot.state, snapshot.tables
            )
            if tail:
                self._add_to_lru(node)
        elif not tail:
            if snapshot.state is not None and node.state is None:
                node.attach_state(snapshot.state)
            node.add_draft_blocks(self.layout, snapshot.tables)
        if not tail:
            self._move_pin(rs, node)
        return self._take_released()

    def new_step_starts(self) -> None:
        self._covered.clear()

    def _deepest_on_path(
        self, block_hashes: Sequence[BlockHash], below: int
    ) -> SnapshotNode | None:
        """The deepest live node on the path of `block_hashes` before
        `below`, resumable or not."""
        for p in range(round_down(below - 1, self.alignment), 0, -self.alignment):
            node = self.nodes.get(self.layout.key(block_hashes, p))
            if node is not None:
                return node
        return None

    def _insert_snapshot(
        self,
        parent: SnapshotNode | None,
        end: int,
        key: BlockHash,
        blocks: list[list[KVCacheBlock]],
        window: list[KVCacheBlock] | None,
        tables: Sequence[Sequence[KVCacheBlock]] | None = None,
    ) -> SnapshotNode:
        """Register a snapshot and its holds. Only a request supplies tail blocks."""
        node = SnapshotNode(key, parent, end, tuple(blocks))
        for gid in self.layout.kv_group_ids:
            for block in blocks[gid]:
                block.cache_ref_cnt += 1
        if tables is not None:
            node.add_draft_blocks(self.layout, tables)
        if window is not None:
            node.attach_state(window)
        self.nodes[key] = node
        if parent is not None:
            parent.children.append(key)
        return node

    def finish_request(self, request: Request) -> Released:
        """End this request's use of the cache, including on abort or preemption.

        Full attention refreshes the whole chain. Hybrid snapshots become
        eviction candidates as the last request moves off each tip.
        The managers release the request's block references separately.
        """
        rs = self.reqs.pop(request.request_id, None)
        if rs is None:
            return []
        if self.layout.pending_group_ids:
            self._deprioritize_superseded_state(request, rs)
        if rs.tip is None:
            return []
        if rs.tip.alive and not self.hybrid:
            # No node of the chain is a candidate: the tip is pinned and the
            # others have children.
            clock = self.clock
            for node in rs.tip.chain():
                clock += 1
                node.last_use = clock
            self.clock = clock
        self._move_pin(rs, None)
        return self._take_released()

    def _deprioritize_superseded_state(self, request: Request, rs: _ReqState) -> None:
        """`MambaManager._deprioritize_superseded_state` on snapshot keys: a
        finished request keeps its tip and the tip it resumed from (its
        fallback), and the snapshot that one resumed from is evicted first. A
        shared-prefix junction and a snapshot resumed from twice (a fork) stay
        in LRU order."""
        if request.status not in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_REPETITION,
        ):
            return
        tips = self.tips
        hashes = request.block_hashes
        junction = round_down(request.shared_prefix_boundary, self.alignment)
        junction_key = None
        if 0 < junction <= len(hashes) * self.layout.hash_block_size:
            junction_key = self.layout.key(hashes, junction)
            tips.pop(junction_key, None)
        hit = self.layout.key(hashes, rs.num_hit) if rs.num_hit else None
        tip = rs.tip.key if rs.tip is not None else None
        if tip is None or tip in (hit, junction_key):
            return

        if (
            (prev := supersede_tip(tips, hit, tip)) is not None
            and (node := self.nodes.get(prev)) is not None
            and self._eligible(node)
        ):
            self._remove_from_eviction_queues(node)
            self.deprioritized[node] = None

        if len(tips) > self.pool.num_gpu_blocks:
            self.tips = {
                k: v for k, v in tips.items() if self._resumable(self.nodes.get(k))
            }

    def _insert_lru(self, node: SnapshotNode) -> None:
        """Make `node` a candidate at its place by `last_use`."""
        older = []
        for n in self.lru:
            if n.last_use > node.last_use:
                break
            older.append(n)
        self.lru[node] = None
        self.lru.move_to_end(node, last=False)
        for n in reversed(older):
            self.lru.move_to_end(n, last=False)

    # Eviction.

    def evict(self, num_blocks: int) -> Released:
        """Release enough idle blocks to cover the pool's shortfall."""
        while num_blocks > 0:
            victim = self._pick_victim()
            if victim is None:
                self._last_resort(num_blocks)
                break
            num_blocks -= self._drop(victim)
        return self._take_released()

    def _pick_victim(self) -> SnapshotNode | None:
        """Prefer a snapshot that releases an idle block on its own."""
        shared = None
        for node in self.get_eviction_candidates():
            blocks = node.state if self.hybrid and node.children else node.all_blocks()
            assert blocks is not None
            for block in blocks:
                if block.ref_cnt:
                    continue
                if block.cache_ref_cnt == 1:
                    return node
                if shared is None:
                    shared = node
        return shared

    def get_eviction_candidates(self) -> Iterator[SnapshotNode]:
        """The snapshots `evict` may drop, in policy order: superseded states
        (`deprioritized`), then least recently used."""
        return itertools.chain(self.deprioritized, self.lru)

    def evict_node(self, node: SnapshotNode) -> Released:
        """Drop eviction candidate `node`, for a pool that picks victims by
        the blocks they free; `evict` with a victim it chose."""
        self._drop(node)
        return self._take_released()

    def _drop(self, node: SnapshotNode) -> int:
        """Drop candidate `node`: its state if it has children; return how
        many idle blocks lost their last hold."""
        if self.hybrid and node.children:
            return self._drop_state(node)
        return self._remove(node)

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

    def _drop_state(self, node: SnapshotNode) -> int:
        assert node.state is not None
        state, node.state = node.state, None
        self._remove_from_eviction_queues(node)
        moved = self._reclaim(state)
        if not node.children and not node.pins:
            moved += self._remove(node)
        return moved

    def _remove(self, node: SnapshotNode) -> int:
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
                self._insert_lru(parent)
                break
            # A KV-only node with no children and no pins resumes nothing.
            node, parent = parent, parent.parent
            moved += self._delete(node)
        return moved

    def _delete(self, node: SnapshotNode) -> int:
        node.alive = False
        del self.nodes[node.key]
        self._remove_from_eviction_queues(node)
        return self._reclaim(node.all_blocks())

    def _rehome(
        self,
        entries: Sequence[_Holder],
        block: KVCacheBlock,
        copy: KVCacheBlock,
    ) -> None:
        """Make `entries` hold `copy` in place of `block`."""
        for node, gid in entries:
            blocks = node.state if gid in self.layout.state_groups else node.blocks[gid]
            assert blocks is not None
            blocks[blocks.index(block)] = copy
        copy.cache_ref_cnt += len(entries)
        block.cache_ref_cnt -= len(entries)
        if not block.cache_ref_cnt:
            self._released.append([block])

    def rehome(
        self, block: KVCacheBlock, copy: KVCacheBlock
    ) -> list[list[KVCacheBlock]]:
        """Follow the moved keys to the snapshots that read the copied tail."""
        entries = []
        for key in self.pool.block_keys(block):
            node = self.nodes.get(get_block_hash(key))
            if node is not None:
                gid = get_group_id(key)
                blocks = (
                    node.state if gid in self.layout.state_groups else node.blocks[gid]
                )
                if blocks and block in blocks:
                    entries.append((node, gid))
        assert len(entries) == block.cache_ref_cnt
        self._rehome(entries, block, copy)
        return self._take_released()

    def rekey_kept_keys(self, block: KVCacheBlock) -> set[BlockHashWithGroupId]:
        """The keys `block` keeps when it grows a longer key: with hits inside
        a block, those its full-attention holders resume from (it still holds
        their KV)."""
        assert block.block_hash is not None
        if (
            not self.sub_block
            or get_group_id(block.block_hash) not in self.layout.kv_group_ids
        ):
            return set()
        return set(self.kept_keys(block))

    def on_uncached(
        self, block: KVCacheBlock, key: BlockHashWithGroupId
    ) -> list[list[KVCacheBlock]]:
        """Repair or invalidate snapshots after an external block loss."""
        self._invalidate({block.block_id: (block, key)})
        return self._take_released()

    def _invalidate(
        self, lost: dict[int, tuple[KVCacheBlock, BlockHashWithGroupId]]
    ) -> None:
        """Only forced eviction needs to find owners. Scan once for the batch."""
        affected: dict[tuple[int, BlockHashWithGroupId], list[_Holder]] = {}
        for node in self.nodes.values():
            for block in node.all_blocks():
                if block.block_id not in lost:
                    continue
                _, key = lost[block.block_id]
                gid = get_group_id(key)
                if node.uses_prefix_key(self.layout, gid, block):
                    key = make_block_hash_with_group_id(node.key, gid)
                affected.setdefault((block.block_id, key), []).append((node, gid))

        for (block_id, key), entries in affected.items():
            # An earlier loss can already have invalidated the whole branch.
            entries = [
                (node, gid)
                for node, gid in entries
                if node.alive
                and (gid not in self.layout.state_groups or node.state is not None)
            ]
            if not entries:
                continue
            block, _ = lost[block_id]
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
                self._rehome(entries, block, copy)
                continue
            for node, gid in entries:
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
        self.lru.clear()
        self.deprioritized.clear()
        self.tips.clear()
        self.reqs.clear()
        self._covered.clear()


class SnapshotKVCacheCoordinator(KVCacheCoordinator):
    """Prefix caching by snapshot: one cache over every prefix-cacheable
    group, classified by `snapshot_group_kind`. Needs a full-attention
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
        self._checkpoints: dict[str, dict[tuple[int, int], KVCacheBlock]] = {}
        tail_groups: dict[int, PrefixLookupGroup] = {}
        for gid, (group, manager) in enumerate(zip(groups, self.single_type_managers)):
            if not group.prefix_cacheable:
                continue
            kind = snapshot_group_kind(group)
            if kind is None:
                self._unsupported(f"{type(manager).__name__} groups")
            if kind == "kv":
                kv_group_ids.append(gid)
                continue
            lookup = PrefixLookupGroup(group.manager_config, manager.block_size, [gid])
            if kind == "tail":
                tail_groups[gid] = lookup
            else:
                state_groups[gid] = lookup
                if isinstance(manager, MambaManager):
                    pending_group_ids.append(gid)
                    manager.on_checkpoint = self._record_checkpoint
        unsupported = None
        if not kv_group_ids:
            unsupported = "models without full-attention layers"
        elif dcp_world_size > 1 and any(
            group.dcp_sharded and not isinstance(manager, FullAttentionManager)
            for group, manager in zip(groups, self.single_type_managers)
        ):
            unsupported = "decode context parallelism with this layout"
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
            unsupported = (
                f"prefix-cache hits every {kv_cache_config.cache_hit_alignment_tokens}"
                f" tokens (the KV cache groups land them every {alignment})"
            )
        if unsupported is not None:
            self._unsupported(unsupported)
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
        self.block_pool.set_eviction_source(self.snapshot_cache)
        # As on `HybridKVCacheCoordinator` (read by the aux output connector).
        self.full_attention_group_id = kv_group_ids[0]

    def _unsupported(self, what: str) -> None:
        layout = ", ".join(
            f"{type(m).__name__}(block_size={m.block_size})"
            for m in self.single_type_managers
        )
        raise ValueError(
            f"--prefix-caching-mode snapshot does not support {what} yet "
            f"(KV cache groups: {layout}); use --prefix-caching-mode block"
        )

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
            self._checkpoints.setdefault(request_id, {})[gid, position] = block

    def _save_snapshots(
        self,
        request: Request,
        tables: Sequence[list[KVCacheBlock]],
        states: Mapping[tuple[int, int], KVCacheBlock],
        *,
        final_length: int | None = None,
    ) -> None:
        """Publish snapshots before discarding hashes the cache did not adopt."""
        cache = self.snapshot_cache
        pool = self.block_pool
        rid = request.request_id
        layout = self.layout
        start = cache.committed_length(rid)
        if layout.pending_group_ids:
            first = layout.pending_group_ids[0]
            positions: Iterable[int] = sorted(
                p for gid, p in states if gid == first and p > start
            )
        else:
            end = min(
                self.single_type_managers[gid].num_cached_block.get(rid, 0)
                * self.group_block_sizes[gid]
                for gid in layout.kv_group_ids
            )
            positions = range(start + layout.alignment, end + 1, layout.alignment)

        missing: dict[int, int] = {}
        for p in positions:
            state = None
            if layout.hybrid:
                state = layout.window_at(
                    request.block_hashes, p, tables, states, missing
                )
                if state is None:
                    continue
            released = cache.commit(Snapshot(request, p, tables, state))
            if released:
                pool.release_cache_held(released)

        if final_length is not None and layout.kv_tail_unit < self.scheduler_block_size:
            # Keep complete KV after the final checkpoint for future forks.
            last = round_down(final_length, self.scheduler_block_size)
            end = round_down(final_length, layout.kv_tail_unit)
            if last <= cache.committed_length(rid) < end:
                pool.release_cache_held(
                    cache.commit(Snapshot(request, end, tables, None))
                )
        if states:
            # States no snapshot took resume nothing.
            pool.evict_blocks(
                [block.block_id for block in states.values() if not block.cache_ref_cnt]
            )

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        rid = request.request_id
        super().cache_blocks(request, num_computed_tokens)
        states = self._checkpoints.pop(rid, {})
        if states or not self.layout.pending_group_ids:
            self._save_snapshots(request, self.get_blocks(rid), states)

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
        self._save_decode_snapshot(request, tables)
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

    def _save_decode_snapshot(
        self, request: Request, tables: Sequence[list[KVCacheBlock]]
    ) -> None:
        for manager in self.single_type_managers:
            manager.cache_blocks_on_free(request)
        # `MambaManager.cache_blocks_on_free` hashes the state at the last
        # scheduler block the request crossed in decode.
        processed = max(0, request.num_computed_tokens - request.num_in_flight_tokens)
        boundary = round_down(processed, self.scheduler_block_size)
        self._cache_windows_on_free(request, tables, boundary)
        states = self._checkpoints.pop(request.request_id, {})
        self._save_snapshots(request, tables, states, final_length=processed)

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

    def free(self, request: Request) -> None:
        self._finish_request(request)
        for manager in self.single_type_managers:
            manager.free(request.request_id)

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        self._finish_request(request)
        blocks: list[KVCacheBlock] = []
        for manager in self.single_type_managers:
            blocks.extend(manager.pop_blocks_for_free(request.request_id))
        return blocks
