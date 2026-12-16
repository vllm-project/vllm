# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot prefix caching (`--prefix-caching-mode snapshot`).

A snapshot at position `p` is a prefix the engine can resume from: for each
group, the blocks of `[skipped(p), p)`, where `skipped` is the group manager's
`get_num_skipped_tokens`. A prefix group (full attention: nothing skipped)
needs all of `[0, p)`; a window group (sliding window, chunked local, Mamba
state) needs only its window ending at `p`. The index keeps one node per
snapshot, holding the prefix blocks it adds to its parent and its windows.
A node is keyed by the request's block hash at its position, so a request
matches the deepest node among its own block hashes. Eviction is by
snapshot: LRU over nodes, leaves first. Nodes hold no block references;
idle snapshot blocks stay free at `ref_cnt == 0`, and a victim's blocks are
uncached and moved to the head of the free queue right before the pool hands
blocks out.

When hybrid Mamba models hit finer than a block (`--prefix-match-unit`, a
hash block smaller than the Mamba block, or decode context parallelism),
snapshots sit on hash-block boundaries inside a full-attention block, as
block mode's partial hits do. A partly filled block is then shared by the
snapshots inside it and keeps, of its keys, the ones a live node needs.

Invariant: a live node implies that every block of its chain is cached, so
a hit at `p` covers all of `[0, p)`. Every loss the index did not choose (the
pool's fallback pop, connector evictions, rollbacks) reaches `on_uncached`,
which repairs the node from another cached copy or drops it and its subtree.
"""

import itertools
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from math import lcm
from typing import Literal

from vllm.logger import init_logger
from vllm.utils.gc_utils import gc_untrack, untracked_list
from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    get_block_hash,
    get_group_id,
    make_block_hash_with_group_id,
    partial_hash_hits_enabled,
    resolve_block_hashes,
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
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup
from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)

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
        state: list[KVCacheBlock] | None,
    ) -> None:
        # The request's block hash ending at `position`.
        self.key = key
        self.parent = parent
        self.position = position
        # Per KV cache group, the blocks overlapping `[parent.position,
        # position)`; with hits finer than a block, the first one can also be
        # the parent's last. For a tail group, those of them it has cached.
        # Empty for window and scratch groups. Like `owner`, hidden from the
        # cyclic GC: they hold only blocks.
        for group in blocks:
            gc_untrack(group)
        self.blocks = gc_untrack(blocks)
        # Hybrid: the window blocks ending at `position` of every window group,
        # concatenated in group order (one block per Mamba group). Windows of
        # nearby snapshots may share blocks.
        self.state = state
        # The children's keys, not the children (see the class docstring).
        self.children: list[BlockHash] = untracked_list()
        # Running requests whose tip is this node.
        self.pins = 0
        self.alive = True
        # Clock value of the last touch: a full-attention release through
        # it, or its unpin.
        self.last_use = 0
        gc_untrack(self)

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


class _ReqState:
    __slots__ = ("tip", "committing", "num_hit")

    def __init__(
        self, tip: SnapshotNode | None, committing: bool, num_hit: int = 0
    ) -> None:
        # The request's deepest snapshot, pinned while the request runs.
        self.tip = tip
        # False once the request can no longer extend its chain.
        self.committing = committing
        # Tokens of the request's local prefix-cache hit.
        self.num_hit = num_hit


def _queued(block: KVCacheBlock) -> bool:
    return block.ref_cnt == 0 and block.prev_free_block is not None


class SnapshotIndex:
    """Snapshot nodes over the blocks of one `BlockPool`."""

    def __init__(
        self,
        block_pool: "SnapshotBlockPool",
        block_sizes: Sequence[int],
        kv_group_ids: Sequence[int],
        state_group_ids: Sequence[int],
        granularity: int,
        skipped: Mapping[int, Callable[[int], int]] | None = None,
        pending_group_ids: Sequence[int] | None = None,
        tail_reach: Mapping[int, int] | None = None,
    ) -> None:
        self.pool = block_pool
        self.block_sizes = tuple(block_sizes)
        self.kv_group_ids = tuple(kv_group_ids)
        # Window groups, in the order of `SnapshotNode.state`.
        self.state_group_ids = tuple(state_group_ids)
        self.cacheable_group_ids = tuple(sorted((*kv_group_ids, *state_group_ids)))
        # Resumable only where every window group has its window.
        self.hybrid = bool(state_group_ids)
        # Per window group, the tokens before its window at a position (the
        # manager's `get_num_skipped_tokens`); a state group by default.
        self.skipped: dict[int, Callable[[int], int]] = {
            gid: (lambda p: p - 1) for gid in state_group_ids
        }
        if skipped is not None:
            self.skipped.update(skipped)
        # Window groups whose window is a state block the pool hashes at a
        # position (Mamba: possibly a block outside the request's table).
        self.pending_group_ids = tuple(
            state_group_ids if pending_group_ids is None else pending_group_ids
        )
        self.g = granularity
        # Snapshots inside a block (partial prefix-cache hits): a
        # full-attention delta may end in a tail block keyed at the node's
        # position, and a Mamba state may sit inside its block.
        self.sub_block = any(
            self.block_sizes[gid] > granularity for gid in self.cacheable_group_ids
        )
        # Drafter groups that read only the window before a request's end
        # (DFlash), by the tokens they read: a hit at `p` for a request of
        # `L` tokens needs their blocks in `[L - reach, p)`, which lookups
        # check in the pool. A node holds those its delta covers.
        self.tail_reach = dict(tail_reach or {})
        self.cacheable_group_ids = tuple(
            sorted((*self.cacheable_group_ids, *self.tail_reach))
        )
        self.hash_block_size = block_pool.hash_block_size
        # Window-only layouts: snapshots composed at lookup (`compose`).
        self.composable = self.hybrid and not self.pending_group_ids
        self.nodes: dict[BlockHash, SnapshotNode] = {}
        # block_id -> [(node, group id)] for every block live nodes hold: one
        # entry for a prefix or state block, several for a shared window block
        # or a composed snapshot's prefix block. The lists and entries are
        # hidden from the cyclic GC: no node refers back to them.
        self.owner: dict[int, list[tuple[SnapshotNode, int]]] = {}
        # Eviction candidates, least recently used first (by `last_use`).
        self.lru: OrderedDict[SnapshotNode, None] = OrderedDict()
        # Hybrid: superseded candidates, evicted before `lru` in FIFO order.
        self.deprioritized: OrderedDict[SnapshotNode, None] = OrderedDict()
        # Hybrid tip chains by key, as `MambaManager._tips`.
        self.tips: dict[BlockHash, BlockHash | None] = {}
        self.clock = 0
        self.reqs: dict[str, _ReqState] = {}
        # Keys `_cover` added in this step: their block's KV is written by
        # this step's forward, so a lookup does not resume there yet.
        self.covered_this_step: set[BlockHashWithGroupId] = set()
        # (group id, block, position, hash) of pending-group blocks hashed since
        # the last commit, filled by `SnapshotBlockPool._insert_block_hash`.
        self.pending_states: list[
            tuple[int, KVCacheBlock, int, BlockHashWithGroupId]
        ] = []

    def _key(self, block_hashes: Sequence[BlockHash], position: int) -> BlockHash:
        return block_hashes[position // self.hash_block_size - 1]

    def window_len(self, gid: int, position: int) -> int:
        """Blocks of window group `gid` a snapshot at `position` holds."""
        bs = self.block_sizes[gid]
        return cdiv(position, bs) - self.skipped[gid](position) // bs

    def windows(self, node: SnapshotNode) -> dict[int, list[KVCacheBlock]]:
        """`node.state` split by window group."""
        assert node.state is not None
        out: dict[int, list[KVCacheBlock]] = {}
        i = 0
        for gid in self.state_group_ids:
            n = self.window_len(gid, node.position)
            out[gid] = node.state[i : i + n]
            i += n
        return out

    def _keys(self, block: KVCacheBlock) -> list[BlockHashWithGroupId]:
        """Every prefix-cache key of `block`."""
        if block.block_hash is None:
            return []
        extra = self.pool.cached_block_hashes_by_block.get(block.block_id, ())
        return [block.block_hash, *extra]

    def _keyed_at_node(self, node: SnapshotNode, gid: int, block: KVCacheBlock) -> bool:
        """Whether `node` needs `block` under the key at its own position: a
        Mamba state, or a full-attention tail ending inside its block. Other
        blocks it needs under their full-block key."""
        if gid in self.pending_group_ids:
            return True
        return (
            gid in self.kv_group_ids
            and node.position % self.block_sizes[gid] != 0
            and node.blocks[gid][-1] is block
        )

    def needed_key(
        self, node: SnapshotNode, gid: int, block: KVCacheBlock
    ) -> tuple[BlockHashWithGroupId, int]:
        """The key of `block` that `node` resumes from, and its tokens."""
        if self._keyed_at_node(node, gid, block):
            return make_block_hash_with_group_id(node.key, gid), node.position
        assert block.block_hash is not None and block.block_hash_num_tokens is not None
        return block.block_hash, block.block_hash_num_tokens

    def _kept_keys(self, block: KVCacheBlock) -> dict[BlockHashWithGroupId, int]:
        """The keys of `block` to keep while nodes hold it: those they resume
        from, and its full-block key (a duplicate of a resumable prefix, as
        block mode keeps it)."""
        keep = dict(
            self.needed_key(n, gid, block) for n, gid in self.owner[block.block_id]
        )
        assert block.block_hash is not None and block.block_hash_num_tokens
        if (
            block.block_hash_num_tokens
            % self.block_sizes[get_group_id(block.block_hash)]
        ):
            return keep
        keep[block.block_hash] = block.block_hash_num_tokens
        return keep

    def _trim(self, block: KVCacheBlock) -> None:
        """Drop the partial-tail keys of `block` that no node holding it
        resumes from."""
        self.pool._retain_block_hashes(block, self._kept_keys(block))

    def _own(
        self, node: SnapshotNode, gid: int, blocks: Iterable[KVCacheBlock]
    ) -> None:
        entry = gc_untrack((node, gid))
        for block in blocks:
            entries = self.owner.get(block.block_id)
            if entries is None:
                self.owner[block.block_id] = gc_untrack([entry])
            else:
                entries.append(entry)

    def _disown(self, node: SnapshotNode, block: KVCacheBlock) -> bool:
        """Drop `node`'s claims on `block`; True if no node holds it now."""
        entries = self.owner.get(block.block_id)
        if entries is None:
            return True
        if len(entries) == 1:
            if entries[0][0] is not node:
                return False
        else:
            entries[:] = [e for e in entries if e[0] is not node]
            if entries:
                return False
        del self.owner[block.block_id]
        return True

    def eligible(self, node: SnapshotNode) -> bool:
        if not node.alive or node.pins:
            return False
        if self.hybrid:
            # A KV-only leaf is a finished request's tail (`keep_tail`).
            return node.state is not None or not node.children
        return not node.children

    def _resumable(self, node: SnapshotNode | None) -> bool:
        return node is not None and (not self.hybrid or node.state is not None)

    # Match.

    def match(
        self,
        block_hashes: Sequence[BlockHash],
        max_length: int,
        num_request_tokens: int | None = None,
    ) -> SnapshotNode | None:
        """The deepest resumable snapshot on the request's path, at most
        `max_length` tokens, for a request of `num_request_tokens` tokens
        (default `max_length + 1`)."""
        g = self.g
        top = min(max_length, len(block_hashes) * self.hash_block_size) // g
        if num_request_tokens is None:
            num_request_tokens = max_length + 1

        def ok(k: int) -> SnapshotNode | None:
            node = self.nodes.get(self._key(block_hashes, k * g))
            if not self._resumable(node) or not self.tail_cached(
                block_hashes, k * g, num_request_tokens
            ):
                return None
            return node

        lo, best = 0, None
        if not self.hybrid:
            # Downward-closed along the path: gallop, then bisect.
            step = 1
            while lo + step <= top and (node := ok(lo + step)) is not None:
                lo, best, step = lo + step, node, step * 2
            hi = min(lo + step - 1, top)
            while lo < hi:
                mid = lo + (hi - lo + 1) // 2
                if (node := ok(mid)) is not None:
                    lo, best = mid, node
                else:
                    hi = mid - 1
        else:
            # States are sparse: top-down, first hit wins. Most positions
            # have no node, so look the key up before the full check.
            nodes, hbs = self.nodes, self.hash_block_size
            for k in range(top, 0, -1):
                if block_hashes[k * g // hbs - 1] not in nodes:
                    continue
                if (node := ok(k)) is not None:
                    return node
        return best

    def tail_start(self, gid: int, num_request_tokens: int) -> int:
        """The first block of tail group `gid` a request of
        `num_request_tokens` tokens reads (as
        `DFlashSlidingWindowManager.find_longest_cache_hit`)."""
        reach = self.tail_reach[gid]
        return max(num_request_tokens - reach, 0) // self.block_sizes[gid]

    def tail_cached(
        self, block_hashes: Sequence[BlockHash], position: int, num_request_tokens: int
    ) -> bool:
        """Whether every tail group's blocks a hit at `position` reads are
        cached."""
        for gid in self.tail_reach:
            bs = self.block_sizes[gid]
            for i in range(self.tail_start(gid, num_request_tokens), position // bs):
                key = self._key(block_hashes, (i + 1) * bs)
                if self.pool.get_cached_block(key, [gid]) is None:
                    return False
        return True

    def _owned_copy(self, key: BlockHashWithGroupId) -> KVCacheBlock | None:
        """The pool's copy of `key` if a snapshot holds it (a block cached by
        a running request alone is its own to commit)."""
        copy = self.pool.cached_block_hash_to_block.get_one_block(key)
        return copy if copy is not None and copy.block_id in self.owner else None

    def compose(
        self,
        block_hashes: Sequence[BlockHash],
        node: SnapshotNode | None,
        limit: int,
        num_request_tokens: int,
    ) -> SnapshotNode | None:
        """For window-only layouts: the deepest position past `node`, up to
        `limit`, where other snapshots hold every block a hit needs (full
        attention from `node` on, and each window), made a snapshot under
        `node` (or the windows of a KV-only node there). Block mode
        (`HybridKVCacheCoordinator.find_longest_cache_hit`) hits there,
        combining blocks that different requests cached. Every lookup records
        it, including one that only probes (`get_num_cached_tokens`), so it
        takes no pin and no recency: a new snapshot holds only blocks other
        snapshots hold and ranks ahead of every eviction candidate a request
        has used. A hit that pins it refreshes it on release."""
        g = self.g
        lo = node.position if node is not None else 0
        top = round_down(limit, g)
        blocks: list[list[KVCacheBlock]] = [[] for _ in self.block_sizes]
        for gid in self.kv_group_ids:
            bs = self.block_sizes[gid]
            for i in range(lo // bs, top // bs):
                key = make_block_hash_with_group_id(
                    self._key(block_hashes, (i + 1) * bs), gid
                )
                if (copy := self._owned_copy(key)) is None:
                    break
                blocks[gid].append(copy)
            top = min(top, round_down((lo // bs + len(blocks[gid])) * bs, g))
        for q in range(top, lo, -g):
            window = self._pooled_windows(block_hashes, q)
            if window is None or not self.tail_cached(
                block_hashes, q, num_request_tokens
            ):
                continue
            key = self._key(block_hashes, q)
            if (existing := self.nodes.get(key)) is not None:
                # A KV-only node (its state was dropped).
                self._set_state(existing, window)
                if self.eligible(existing) and existing not in self.lru:
                    self._insert_lru(existing)
                return existing
            delta = tuple(
                b[: cdiv(q, self.block_sizes[gid]) - lo // self.block_sizes[gid]]
                for gid, b in enumerate(blocks)
            )
            new = SnapshotNode(key, node, q, delta, None)
            for gid in self.kv_group_ids:
                self._own(new, gid, delta[gid])
            self._set_state(new, window)
            self.nodes[key] = new
            if node is not None:
                node.children.append(key)
            self._insert_lru(new)
            return new
        return None

    def _pooled_windows(
        self, block_hashes: Sequence[BlockHash], position: int
    ) -> list[KVCacheBlock] | None:
        """Every window group's window at `position` from copies snapshots
        hold, concatenated, or None if a block is missing."""
        out: list[KVCacheBlock] = []
        for gid in self.state_group_ids:
            bs = self.block_sizes[gid]
            start = self.skipped[gid](position) // bs
            window = []
            # Last block first: a lookup usually misses there.
            for i in reversed(range(start, position // bs)):
                key = make_block_hash_with_group_id(
                    self._key(block_hashes, (i + 1) * bs), gid
                )
                if (copy := self._owned_copy(key)) is None:
                    return None
                window.append(copy)
            out.extend(reversed(window))
        return out

    # Pin and commit.

    def pin_hit(
        self,
        request_id: str,
        hit: Sequence[Sequence[KVCacheBlock]],
        position: int,
    ) -> None:
        """Pin the node a new request's local hit (`hit`, per group) ends at."""
        rs = self.reqs[request_id] = _ReqState(None, True, position)
        # None: a hybrid hit truncated below its windows (a connector load
        # covers the rest); `commit` anchors the request's first snapshot.
        if (node := self._hit_node(hit, position)) is not None:
            self._move_pin(rs, node)

    def _hit_node(
        self, hit: Sequence[Sequence[KVCacheBlock]], position: int
    ) -> SnapshotNode | None:
        """The resumable node at `position` whose windows `hit` carries."""
        if self.sub_block:
            # The full-attention tail may be a deeper block (block mode takes
            # it); the Mamba state is keyed at the position.
            for gid in self.kv_group_ids:
                if len(hit[gid]) != cdiv(position, self.block_sizes[gid]):
                    return None
            last = hit[self.pending_group_ids[0]]
        else:
            last = hit[self.kv_group_ids[0]]
        if not last or last[-1].block_hash is None:
            return None
        node = self.nodes.get(get_block_hash(last[-1].block_hash))
        if node is None or node.position != position or not self._resumable(node):
            return None
        for gid in self.state_group_ids:
            n = self.window_len(gid, position)
            window = hit[gid][len(hit[gid]) - n :] if n else []
            if len(window) != n or any(b.is_null for b in window):
                return None
            if n and window[-1].block_hash != make_block_hash_with_group_id(
                node.key, gid
            ):
                return None
        return node

    def _move_pin(self, rs: _ReqState, node: SnapshotNode) -> None:
        old = rs.tip
        if old is node:
            return
        node.pins += 1
        self._pop_candidate(node)
        rs.tip = node
        if old is not None:
            self._unpin(old)

    def _pop_candidate(self, node: SnapshotNode) -> None:
        self.lru.pop(node, None)
        self.deprioritized.pop(node, None)

    def _touch(self, node: SnapshotNode) -> None:
        self.clock += 1
        node.last_use = self.clock
        if node in self.lru:
            self.lru.move_to_end(node)

    def _unpin(self, node: SnapshotNode) -> None:
        node.pins -= 1
        if not node.alive or node.pins:
            return
        if self.hybrid and node.state is None and not node.children:
            self._remove(node)
        elif self.eligible(node):
            self._touch(node)
            self.lru[node] = None

    def _take_states(
        self, request: Request
    ) -> dict[tuple[int, int], list[KVCacheBlock]]:
        """This request's pending-group blocks hashed since the last commit,
        as windows by (group id, position). Others are uncached unless a node
        holds them."""
        states: dict[tuple[int, int], list[KVCacheBlock]] = {}
        num_hashed = len(request.block_hashes) * self.hash_block_size
        for gid, block, pos, key in self.pending_states:
            if block.block_hash != key:
                # Uncached (and maybe reused) since it was hashed.
                continue
            if (
                pos % self.g == 0
                and 0 < pos <= num_hashed
                and key
                == make_block_hash_with_group_id(
                    self._key(request.block_hashes, pos), gid
                )
            ):
                states[(gid, pos)] = [block]
            elif block.block_id not in self.owner:
                self.pool._maybe_evict_cached_block(block)
        self.pending_states.clear()
        return states

    def _table_window(
        self,
        request: Request,
        tables: Sequence[Sequence[KVCacheBlock]],
        gid: int,
        position: int,
        missing: dict[int, int],
    ) -> list[KVCacheBlock] | None:
        """The request's blocks of window group `gid` ending at `position`, if
        every one is hashed at its place. A block the request freed or passed
        unhashed is taken from another snapshot's copy, as block mode takes
        any cached copy. `missing` maps a group to the last block index an
        earlier probe of this commit found missing: a window over it is
        missing too."""
        bs = self.block_sizes[gid]
        start = self.skipped[gid](position) // bs
        end = position // bs
        if end > len(tables[gid]) or start <= missing.get(gid, -1) < end:
            return None
        table = tables[gid]
        window = None
        # Check the last block first: when a window is missing, it is usually
        # the last block that is missing, so the probe stops after one check.
        for i in reversed(range(start, end)):
            block = table[i]
            key = make_block_hash_with_group_id(
                self._key(request.block_hashes, (i + 1) * bs), gid
            )
            if block.block_hash == key:
                continue
            if block.block_hash is not None or (copy := self._owned_copy(key)) is None:
                missing[gid] = i
                return None
            if window is None:
                window = list(table[start:end])
            window[i - start] = copy
        return window if window is not None else list(table[start:end])

    def _windows_at(
        self,
        request: Request,
        tables: Sequence[Sequence[KVCacheBlock]],
        states: dict[tuple[int, int], list[KVCacheBlock]],
        position: int,
        missing: dict[int, int],
    ) -> list[KVCacheBlock] | None:
        """Every window group's window at `position`, concatenated, or None if
        one is missing (`missing`: see `_table_window`)."""
        out: list[KVCacheBlock] = []
        for gid in self.state_group_ids:
            if gid in self.pending_group_ids:
                window = states.get((gid, position))
            else:
                window = self._table_window(request, tables, gid, position, missing)
            if window is None:
                return None
            out.extend(window)
        return out

    def commit(
        self,
        request: Request,
        tables: Sequence[Sequence[KVCacheBlock]],
        num_cached_tokens: int,
    ) -> None:
        """Add the snapshots the request has hashed beyond its tip.

        Args:
            request: The request.
            tables: The request's block table of each KV cache group.
            num_cached_tokens: The prefix every KV group has hashed.

        """
        rs = self.reqs.get(request.request_id)
        if rs is None:
            rs = self.reqs[request.request_id] = _ReqState(None, True)
        states = self._take_states(request)
        windows: dict[int, list[KVCacheBlock]] = {}
        if rs.tip is not None and not rs.tip.alive:
            rs.committing = False
        pos0 = rs.tip.position if rs.tip is not None else 0
        g = self.g
        if not rs.committing:
            positions: Sequence[int] = ()
        elif not self.hybrid:
            positions = range(pos0 + g, round_down(num_cached_tokens, g) + 1, g)
        else:
            if self.pending_group_ids:
                first = self.pending_group_ids[0]
                candidates: Iterator[int] = iter(
                    sorted(p for gid, p in states if gid == first and p > pos0)
                )
            else:
                candidates = iter(
                    range(pos0 + g, round_down(num_cached_tokens, g) + 1, g)
                )
            # Probes change nothing and move forward, as windows do: only the
            # last block a probe found missing can be under a later window.
            missing: dict[int, int] = {}
            for p in candidates:
                window = self._windows_at(request, tables, states, p, missing)
                if window is not None:
                    windows[p] = window
            positions = list(windows)
        # Full attention pins only the last node: each node of its dense chain
        # is the parent of the next, so unpinning it on the way changes nothing.
        tip = rs.tip
        for p in positions:
            key = self._key(request.block_hashes, p)
            node = self.nodes.get(key)
            if node is None:
                if self.sub_block and not self._cover(request, tables, p):
                    continue
                if tip is None and rs.num_hit:
                    # A truncated hit: extend the deepest snapshot on the
                    # request's path, whose blocks other requests hold.
                    anchor = self._deepest_on_path(request.block_hashes, p)
                    if anchor is not None:
                        self._move_pin(rs, anchor)
                        tip, pos0 = anchor, anchor.position
                node = self._new_node(tip, pos0, p, key, tables, windows.get(p))
                if node is None:
                    rs.committing = False
                    logger.debug("Snapshot commit of %s stopped", request.request_id)
                    break
            else:
                if self.hybrid and node.state is None:
                    self._set_state(node, windows[p])
                self._adopt_tails(node, tables)
                if not self.hybrid:
                    # A leaf passed on the way gets a child or the pin.
                    self._pop_candidate(node)
            if self.hybrid:
                self._move_pin(rs, node)
            tip, pos0 = node, p
        if tip is not None:
            self._move_pin(rs, tip)
        for window in states.values():
            for block in window:
                if block.block_id not in self.owner:
                    self.pool._maybe_evict_cached_block(block)

    def _adopt_tails(
        self, node: SnapshotNode, tables: Sequence[Sequence[KVCacheBlock]]
    ) -> None:
        """Hold the tail-group blocks of `node`'s delta that the request
        cached and no node holds yet."""
        if not self.tail_reach:
            return
        start = node.parent.position if node.parent is not None else 0
        for gid in self.tail_reach:
            bs = self.block_sizes[gid]
            held = {b.block_hash for b in node.blocks[gid]}
            for block in tables[gid][start // bs : node.position // bs]:
                if (
                    block.block_hash is not None
                    and block.block_hash not in held
                    and block.block_id not in self.owner
                ):
                    node.blocks[gid].append(block)
                    self._own(node, gid, (block,))

    def _set_state(self, node: SnapshotNode, window: list[KVCacheBlock]) -> None:
        node.state = gc_untrack(window)
        for gid, blocks in self.windows(node).items():
            self._own(node, gid, blocks)

    def _cover(
        self,
        request: Request,
        tables: Sequence[Sequence[KVCacheBlock]],
        position: int,
    ) -> bool:
        """Whether, in every full-attention group where `position` ends inside
        a block, the request's block there is keyed at `position`. Block mode
        keys only the prompt's last hash boundary; a hybrid request's own block
        gets the key of a state it saved inside it, so the state resumes
        without waiting for another request to cache the whole block."""
        key = self._key(request.block_hashes, position)
        for gid in self.kv_group_ids:
            bs = self.block_sizes[gid]
            if position % bs == 0:
                continue
            table = tables[gid]
            idx = position // bs
            if idx >= len(table) or table[idx].is_null:
                return False
            if make_block_hash_with_group_id(key, gid) in self._keys(table[idx]):
                continue
            if not self.hybrid:
                return False
            self.pool.cache_partial_block(request, table[idx], position, gid, bs)
            self.covered_this_step.add(make_block_hash_with_group_id(key, gid))
        return True

    def _deepest_on_path(
        self, block_hashes: Sequence[BlockHash], below: int
    ) -> SnapshotNode | None:
        """The deepest live node on the path of `block_hashes` before
        `below`, resumable or not."""
        for k in range((below - 1) // self.g, 0, -1):
            node = self.nodes.get(self._key(block_hashes, k * self.g))
            if node is not None:
                return node
        return None

    def _new_node(
        self,
        parent: SnapshotNode | None,
        start: int,
        end: int,
        key: BlockHash,
        tables: Sequence[Sequence[KVCacheBlock]],
        window: list[KVCacheBlock] | None,
    ) -> SnapshotNode | None:
        blocks: list[list[KVCacheBlock]] = [[] for _ in self.block_sizes]
        for gid in self.kv_group_ids:
            bs = self.block_sizes[gid]
            first, stop = start // bs, cdiv(end, bs)
            delta = list(tables[gid][first:stop])
            if len(delta) != stop - first:
                return None
            for k, b in enumerate(delta, first):
                if b.is_null or b.block_hash is None:
                    return None
                if (k + 1) * bs > end:
                    continue
                if b.block_hash_num_tokens != (k + 1) * bs:
                    return None
                # A block starting before `start` is the request's own block
                # at its tip's tail, which only tails may hold.
                if b.block_id in self.owner and not (
                    k == first
                    and start % bs
                    and all(
                        self._keyed_at_node(n, g, b) for n, g in self.owner[b.block_id]
                    )
                ):
                    return None
            blocks[gid] = delta
        assert window is None or self.hybrid
        node = SnapshotNode(key, parent, end, tuple(blocks), None)
        for gid in self.kv_group_ids:
            self._own(node, gid, blocks[gid])
        self._adopt_tails(node, tables)
        if window is not None:
            self._set_state(node, window)
        self.nodes[key] = node
        if parent is not None:
            # The parent is the committing request's pinned tip.
            parent.children.append(key)
        return node

    def keep_tail(
        self,
        request: Request,
        tables: Sequence[Sequence[KVCacheBlock]],
        end: int,
        last_state: int,
    ) -> None:
        """Keep the finishing request's full-attention KV from its tip to
        `end` as a KV-only leaf, which block mode sees as a shared-prefix
        junction, if the tip is at the request's `last_state` position or
        deeper: states sit on the scheduler grid, coarser than full
        attention, and block mode keeps the full-attention blocks past the
        last one. Evicted before the tip."""
        rs = self.reqs.get(request.request_id)
        if rs is None or not rs.committing:
            return
        tip = rs.tip
        start = tip.position if tip is not None else 0
        if not last_state <= start < end or (tip is not None and not tip.alive):
            return
        key = self._key(request.block_hashes, end)
        if key in self.nodes:
            return
        node = self._new_node(tip, start, end, key, tables, None)
        if node is not None:
            self._touch(node)
            self.lru[node] = None

    # Release.

    def release(self, request: Request) -> None:
        """Unpin the request's tip. Full attention first touches the whole
        chain, newest at the tip, as block mode refreshes every block a
        finished request held: a node keeps that recency until it becomes a
        leaf. A hybrid state is touched only when its pin is released (a
        deeper commit or this release), as block mode refreshes only the
        state blocks a request held."""
        rs = self.reqs.pop(request.request_id, None)
        if rs is None:
            return
        if self.pending_group_ids:
            self._deprioritize_superseded_state(request, rs)
        if rs.tip is None:
            return
        if rs.tip.alive and not self.hybrid:
            # No node of the chain is a candidate: the tip is pinned and the
            # others have children.
            clock = self.clock
            for node in rs.tip.chain():
                clock += 1
                node.last_use = clock
            self.clock = clock
        self._unpin(rs.tip)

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
        junction = round_down(request.shared_prefix_boundary, self.g)
        junction_key = None
        if 0 < junction <= len(hashes) * self.hash_block_size:
            junction_key = self._key(hashes, junction)
            tips.pop(junction_key, None)
        hit = self._key(hashes, rs.num_hit) if rs.num_hit else None
        tip = rs.tip.key if rs.tip is not None else None
        if tip is None or tip in (hit, junction_key):
            return

        if (
            (prev := supersede_tip(tips, hit, tip)) is not None
            and (node := self.nodes.get(prev)) is not None
            and self.eligible(node)
        ):
            self._pop_candidate(node)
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

    def make_room(self, num_blocks: int) -> None:
        """Free victims until the next `num_blocks` pops take uncached blocks."""
        short = num_blocks - self.pool.get_num_uncached_free_blocks(num_blocks)
        while short > 0:
            for victim in itertools.chain(self.deprioritized, self.lru):
                blocks = (
                    victim.state
                    if self.hybrid and victim.children
                    else victim.all_blocks()
                )
                assert blocks is not None
                # Skip a victim whose free blocks other windows still hold:
                # dropping it frees nothing and loses a resumable snapshot.
                if self._frees_a_block(victim, blocks):
                    break
            else:
                return
            if self.hybrid and victim.children:
                short -= self._drop_state(victim)
            else:
                short -= self._remove(victim)

    def _frees_a_block(
        self, victim: SnapshotNode, blocks: Sequence[KVCacheBlock]
    ) -> bool:
        """Whether one of `blocks` is free and held by `victim` alone."""
        for block in blocks:
            if _queued(block):
                for node, _ in self.owner.get(block.block_id, ()):
                    if node is not victim:
                        break
                else:
                    return True
        return False

    def _reclaim(self, node: SnapshotNode, blocks: Sequence[KVCacheBlock]) -> int:
        """Drop `node`'s claims on `blocks`; uncache the free ones no other
        node holds and move them to the queue head. A block a request holds
        stays cached for it; its release uncaches it if no node takes it."""
        moved: list[KVCacheBlock] = []
        for block in blocks:
            if not self._disown(node, block):
                if self.sub_block:
                    self._trim(block)
                continue
            if block.ref_cnt > 0:
                continue
            self.pool._maybe_evict_cached_block(block)
            if _queued(block):
                self.pool.free_block_queue.remove(block)
                moved.append(block)
        self.pool.free_block_queue.prepend_n(moved)
        return len(moved)

    def _drop_state(self, node: SnapshotNode) -> int:
        assert node.state is not None
        state, node.state = node.state, None
        self._pop_candidate(node)
        moved = self._reclaim(node, state)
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
        self._pop_candidate(node)
        return self._reclaim(node, node.all_blocks())

    def _rehome(
        self,
        entries: list[tuple[SnapshotNode, int]],
        block: KVCacheBlock,
        copy: KVCacheBlock,
    ) -> None:
        """Make `entries` hold `copy` in place of `block`."""
        for node, gid in entries:
            blocks = node.state if gid in self.state_group_ids else node.blocks[gid]
            assert blocks is not None
            blocks[blocks.index(block)] = copy
        self.owner.setdefault(copy.block_id, untracked_list()).extend(
            map(gc_untrack, entries)
        )

    def on_uncached(
        self,
        block: KVCacheBlock,
        lost: Sequence[tuple[SnapshotNode, int, BlockHashWithGroupId]],
    ) -> None:
        """Nodes lost the key of `block` they resume from (`lost`: node,
        group id, key) outside the index's own eviction."""
        entries = self.owner.pop(block.block_id)
        lost_entries = {(node, gid) for node, gid, _ in lost}
        if kept := [e for e in entries if e not in lost_entries]:
            self.owner[block.block_id] = gc_untrack(kept)
        by_key: dict[BlockHashWithGroupId, list[tuple[SnapshotNode, int]]] = {}
        for node, gid, key in lost:
            by_key.setdefault(key, []).append((node, gid))
        for key, group in by_key.items():
            # An earlier key's `_remove` may have dropped these nodes.
            group = [(node, gid) for node, gid in group if node.alive]
            if not group:
                continue
            copy = self.pool.cached_block_hash_to_block.get_one_block(key)
            if (
                copy is not None
                and (copy.block_hash == key or self.sub_block)
                and copy.block_id not in self.owner
            ):
                # Another cached copy of the same block: keep the nodes.
                self._rehome(group, block, copy)
                continue
            for node, gid in group:
                if not node.alive:
                    continue
                if gid in self.tail_reach:
                    # Lookups check these in the pool.
                    node.blocks[gid].remove(block)
                elif gid in self.state_group_ids:
                    assert node.state is not None
                    node.state.remove(block)
                    self._drop_state(node)
                else:
                    self._remove(node)

    def clear(self) -> None:
        for node in self.nodes.values():
            node.alive = False
        self.nodes.clear()
        self.owner.clear()
        self.lru.clear()
        self.deprioritized.clear()
        self.tips.clear()
        self.reqs.clear()
        self.pending_states.clear()

    def check(self, quiescent: bool = False) -> None:
        """Assert the index invariants. With `quiescent`, also that no request
        is running: every cached block is held by a node (no dead KV)."""
        g = self.g
        for key, node in self.nodes.items():
            assert node.alive and node.key == key
            parent = node.parent
            start = parent.position if parent is not None else 0
            if parent is not None:
                assert parent.alive and key in parent.children
                assert parent.position < node.position
            for child in node.children:
                assert self.nodes[child].parent is node
            assert node.position % g == 0
            if not self.hybrid:
                assert node.position - start == g, "full attention: dense chain"
            for gid in self.kv_group_ids:
                bs = self.block_sizes[gid]
                first = start // bs
                assert len(node.blocks[gid]) == cdiv(node.position, bs) - first
                for k, block in enumerate(node.blocks[gid], first):
                    entries = self.owner[block.block_id]
                    if self.sub_block or self.composable:
                        assert (node, gid) in entries
                    else:
                        assert entries == [(node, gid)]
                    assert block.block_hash is not None
                    assert get_group_id(block.block_hash) == gid
                    if (k + 1) * bs <= node.position:
                        assert block.block_hash_num_tokens == (k + 1) * bs
                    else:
                        tail = make_block_hash_with_group_id(node.key, gid)
                        assert tail in self._keys(block), "unkeyed tail"
                last = node.blocks[gid][-1]
                assert last.block_hash is not None
                if node.position % bs == 0:
                    assert get_block_hash(last.block_hash) == node.key
            for gid in self.tail_reach:
                for block in node.blocks[gid]:
                    assert (node, gid) in self.owner[block.block_id]
                    assert block.block_hash is not None
                    assert get_group_id(block.block_hash) == gid
                    assert block.block_hash_num_tokens is not None
                    assert start < block.block_hash_num_tokens <= node.position
            if node.state is not None:
                assert len(node.state) == sum(
                    self.window_len(gid, node.position) for gid in self.state_group_ids
                )
                for gid, window in self.windows(node).items():
                    for block in window:
                        assert (node, gid) in self.owner[block.block_id]
                        assert block.block_hash is not None
                        assert get_group_id(block.block_hash) == gid
                    if gid in self.pending_group_ids:
                        (block,) = window
                        assert block.block_hash == make_block_hash_with_group_id(
                            node.key, gid
                        )
                    elif window:
                        assert window[-1].block_hash == make_block_hash_with_group_id(
                            node.key, gid
                        )
            assert (node in self.lru) + (node in self.deprioritized) == (
                self.eligible(node)
            )
        for block_id, entries in self.owner.items():
            assert entries
            for node, _ in entries:
                assert node.alive and self.nodes[node.key] is node
                assert any(b.block_id == block_id for b in node.all_blocks())
        assert self.pending_group_ids or not (self.deprioritized or self.tips)
        assert all(node.alive for node in (*self.lru, *self.deprioritized))
        uses = [node.last_use for node in self.lru]
        assert uses == sorted(uses), "LRU out of recency order"
        pins: dict[SnapshotNode, int] = {}
        for rs in self.reqs.values():
            if rs.tip is not None:
                pins[rs.tip] = pins.get(rs.tip, 0) + 1
        for node in self.nodes.values():
            assert node.pins == pins.get(node, 0)
        if quiescent:
            assert not self.reqs
            for block in self.pool.blocks:
                if block.block_hash is not None:
                    assert block.block_id in self.owner, f"dead KV: {block}"
                    if self.sub_block:
                        keep = self._kept_keys(block)
                        assert set(self._keys(block)) <= keep.keys(), (
                            f"dead key: {block}"
                        )


class SnapshotBlockPool(BlockPool):
    """`BlockPool` that reports hash changes to a `SnapshotIndex`."""

    index: SnapshotIndex
    # Set while `cache_full_blocks` or `cache_partial_block` re-keys blocks.
    _rekeying = False

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Per key, the `BlockRemoved` events of copies uncached while another
        # copy stays cached, emitted with the last copy's.
        self._deferred_removals: Counter[BlockHashWithGroupId] = Counter()

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        self.index.make_room(num_blocks)
        return super().get_new_blocks(num_blocks)

    def free_blocks(
        self, ordered_blocks: Iterable[KVCacheBlock], evict_first: bool = False
    ) -> None:
        # A block a request lets go of mid-flight (out of its window, or a gap)
        # that no snapshot holds resumes nothing: uncache it so it is reused
        # first, as `_release` does at the end of a request.
        blocks = list(ordered_blocks)
        for block in blocks:
            if (
                not block.is_null
                and block.pool is self._weak_self
                and block.ref_cnt == 1
                and block.block_hash is not None
                and block.block_id not in self.index.owner
            ):
                self._maybe_evict_cached_block(block)
        super().free_blocks(blocks, evict_first)

    def _emit_block_removed_events(
        self, block_hashes: list[BlockHashWithGroupId]
    ) -> None:
        # Snapshot mode uncaches duplicate copies early (block mode keeps them
        # until LRU eviction). Consumers that index events by key, as KV-aware
        # routers do, must not see a key go while a copy still serves it;
        # consumers that count copies still get one removal per store.
        if not self.enable_kv_cache_events:
            return
        removed = []
        for key in block_hashes:
            if self.cached_block_hash_to_block.get_one_block(key) is not None:
                self._deferred_removals[key] += 1
            else:
                removed += [key] * (1 + self._deferred_removals.pop(key, 0))
        super()._emit_block_removed_events(removed)

    def reset_prefix_cache(self) -> bool:
        if not super().reset_prefix_cache():
            return False
        self._deferred_removals.clear()
        return True

    def _insert_block_hash(
        self,
        block_hash_with_group_id: BlockHashWithGroupId,
        block: KVCacheBlock,
        num_tokens: int | None,
    ) -> None:
        # Only Mamba groups' new keys are states to commit (`pending_states`).
        if not self.index.pending_group_ids:
            super()._insert_block_hash(block_hash_with_group_id, block, num_tokens)
            return
        gid = get_group_id(block_hash_with_group_id)
        new = (
            gid in self.index.pending_group_ids
            and block.block_hash != block_hash_with_group_id
            and not self.cached_block_hash_to_block.contain(
                block_hash_with_group_id, block.block_id
            )
        )
        super()._insert_block_hash(block_hash_with_group_id, block, num_tokens)
        if new:
            assert num_tokens is not None
            self.index.pending_states.append(
                (gid, block, num_tokens, block_hash_with_group_id)
            )

    def cache_full_blocks(self, *args, **kwargs) -> None:
        self._rekeying = True
        try:
            super().cache_full_blocks(*args, **kwargs)
        finally:
            self._rekeying = False

    def cache_partial_block(self, *args, **kwargs) -> BlockHashWithGroupId | None:
        self._rekeying = True
        try:
            return super().cache_partial_block(*args, **kwargs)
        finally:
            self._rekeying = False

    def move_block_hashes(
        self, src_block: KVCacheBlock, dst_block: KVCacheBlock
    ) -> None:
        # Mamba's copy-on-write of a partial tail the request keeps writing:
        # the nodes follow the keys to the copy.
        entries = self.index.owner.pop(src_block.block_id, None)
        super().move_block_hashes(src_block, dst_block)
        if entries is not None:
            self.index._rehome(entries, src_block, dst_block)

    def _remove_cached_block_hashes(
        self, block: KVCacheBlock
    ) -> list[BlockHashWithGroupId]:
        index = self.index
        entries = index.owner.get(block.block_id) if block.block_hash else None
        if not entries:
            return super()._remove_cached_block_hashes(block)
        lost = [(n, gid, index.needed_key(n, gid, block)[0]) for n, gid in entries]
        if not (self._rekeying and index.sub_block):
            removed = super()._remove_cached_block_hashes(block)
            index.on_uncached(block, lost)
            return removed
        # A full-attention block keyed at a shorter prefix grows a longer key:
        # it still holds the KV of its tails, so keep their keys beside it.
        keep = {key for _, gid, key in lost if gid in index.kv_group_ids}
        keys = index._keys(block)
        self.cached_block_hashes_by_block.pop(block.block_id, None)
        removed = [
            key
            for key in keys
            if key not in keep
            and self.cached_block_hash_to_block.pop(key, block.block_id) is not None
        ]
        block.reset_hash()
        if kept := keep.intersection(keys):
            self.cached_block_hashes_by_block[block.block_id] = kept
        if lost := [e for e in lost if e[2] not in kept]:
            index.on_uncached(block, lost)
        return removed

    def _retain_block_hashes(
        self, block: KVCacheBlock, keep: Mapping[BlockHashWithGroupId, int]
    ) -> None:
        """Drop the keys of `block` not in `keep` (key -> its tokens)."""
        assert block.block_hash is not None and keep
        extra = self.cached_block_hashes_by_block.pop(block.block_id, set())
        dropped = [k for k in (block.block_hash, *extra) if k not in keep]
        for key in dropped:
            self.cached_block_hash_to_block.pop(key, block.block_id)
            extra.discard(key)
        self._emit_block_removed_events(dropped)
        if block.block_hash not in keep:
            primary = max(extra, key=keep.__getitem__)
            extra.discard(primary)
            block.reset_hash()
            block.set_block_hash(primary, num_tokens=keep[primary])
        if extra:
            self.cached_block_hashes_by_block[block.block_id] = extra


class SnapshotKVCacheCoordinator(KVCacheCoordinator):
    """Prefix caching by snapshot: one index over every prefix-cacheable
    group, classified by `snapshot_group_kind`. Needs a full-attention
    group."""

    block_pool_cls = SnapshotBlockPool
    block_pool: SnapshotBlockPool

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
        state_group_ids: list[int] = []
        pending_group_ids: list[int] = []
        skipped: dict[int, Callable[[int], int]] = {}
        tail_reach: dict[int, int] = {}
        for gid, (group, manager) in enumerate(zip(groups, self.single_type_managers)):
            if not group.prefix_cacheable:
                continue
            kind = snapshot_group_kind(group)
            if kind is None:
                self._unsupported(f"{type(manager).__name__} groups")
            elif kind == "tail":
                assert isinstance(manager, DFlashSlidingWindowManager)
                tail_reach[gid] = manager.num_retained_tokens
            elif kind == "kv":
                kv_group_ids.append(gid)
            else:
                # A window group: resumable from the blocks of its window.
                state_group_ids.append(gid)
                skipped[gid] = manager.get_num_skipped_tokens
                if isinstance(manager, MambaManager):
                    pending_group_ids.append(gid)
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
        self.index = SnapshotIndex(
            self.block_pool,
            self.group_block_sizes,
            kv_group_ids,
            state_group_ids,
            granularity=alignment,
            skipped=skipped,
            pending_group_ids=pending_group_ids,
            tail_reach=tail_reach,
        )
        self.block_pool.index = self.index
        # Hits past a finished request's last state that block mode finds.
        self.kv_tail_unit = lcm(
            alignment, *(self.group_block_sizes[gid] for gid in kv_group_ids)
        )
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
        if num_request_tokens is None:
            num_request_tokens = max_cache_hit_length + 1
        if self.enable_partial_hash_hits:
            return self._find_sub_block_hit(
                block_hashes, max_cache_hit_length, num_request_tokens
            )
        index = self.index
        node = index.match(block_hashes, max_cache_hit_length, num_request_tokens)
        position = node.position if node is not None else 0
        num_uncached_common_prefix_tokens = 0
        if index.hybrid or index.tail_reach:
            # Block mode's shared-prefix junction: full-attention KV cached past
            # the hit (by another branch), so the request saves a state (or the
            # drafter blocks a tail group reads) there.
            gid = index.kv_group_ids[0]
            bs = self.group_block_sizes[gid]
            hbs = index.hash_block_size
            end = position
            limit = min(max_cache_hit_length, len(block_hashes) * hbs)
            while end + bs <= limit and self.block_pool.get_cached_block(
                block_hashes[(end + bs) // hbs - 1], [gid]
            ):
                end += bs
            if index.composable and end >= position + index.g:
                composed = index.compose(block_hashes, node, end, num_request_tokens)
                if composed is not None:
                    node, position = composed, composed.position
            num_uncached_common_prefix_tokens = (
                round_down(end, self.scheduler_block_size) - position
            )
        hit_blocks: list[list[KVCacheBlock]] = [[] for _ in self.single_type_managers]
        if node is not None and not index.hybrid:
            chain = node.chain()
            for gid in index.kv_group_ids:
                hit_blocks[gid] = [b for n in chain for b in n.blocks[gid]]
        elif node is not None:
            # Hybrid roots can overlap (a junction root inside an older
            # root's delta): take the copies block mode would, so running
            # requests share them.
            get_one_block = self.block_pool.cached_block_hash_to_block.get_one_block
            for gid in index.kv_group_ids:
                bs = self.group_block_sizes[gid]
                hashes = resolve_block_hashes(block_hashes, index.hash_block_size, bs)
                for i in range(position // bs):
                    # `get_cached_block` for one group, without its lists.
                    key = make_block_hash_with_group_id(hashes[i], gid)
                    cached = get_one_block(key)
                    assert cached is not None
                    hit_blocks[gid].append(cached)
            for gid, window in index.windows(node).items():
                hit_blocks[gid] = self._window_hit(
                    block_hashes, gid, position, len(window)
                )
        self._tail_hits(hit_blocks, block_hashes, position, num_request_tokens)
        return tuple(hit_blocks), position, num_uncached_common_prefix_tokens

    def _tail_hits(
        self,
        hit_blocks: list[list[KVCacheBlock]],
        block_hashes: list[BlockHash],
        position: int,
        num_request_tokens: int,
    ) -> None:
        """Fill each tail group's hit at `position`: the blocks a request of
        `num_request_tokens` tokens reads, after nulls."""
        for gid in self.index.tail_reach:
            num_blocks = position // self.group_block_sizes[gid]
            start = min(self.index.tail_start(gid, num_request_tokens), num_blocks)
            hit_blocks[gid] = self._window_hit(
                block_hashes, gid, position, num_blocks - start
            )

    def _find_sub_block_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        """`find_longest_cache_hit` with partial hits: full attention takes
        the blocks and the shared-prefix junction block mode takes, and
        the hit is the deepest snapshot they cover."""
        index = self.index
        pool = self.block_pool
        hit_blocks: list[list[KVCacheBlock]] = [[] for _ in self.single_type_managers]
        limit = max_cache_hit_length
        longest = None
        while True:
            for gid in index.kv_group_ids:
                manager = self.single_type_managers[gid]
                (hit_blocks[gid],), limit = type(manager).find_longest_cache_hit(
                    block_hashes=block_hashes,
                    max_length=limit,
                    kv_cache_group_ids=[gid],
                    block_pool=pool,
                    block_size=manager.group_block_size,
                    manager_config=manager.manager_config,
                    alignment_tokens=index.g,
                    dcp_world_size=manager.dcp_world_size,
                )
                if longest is None:
                    longest = limit
            # A key `_cover` added in this step is one block mode does not
            # have, on KV this step's forward writes: resuming or saving there
            # would change admission, so the hit and the junction end before it.
            if limit == 0 or not self._covered_this_step(block_hashes, limit):
                break
            limit -= 1
            longest = None
        node = index.match(block_hashes, limit, num_request_tokens)
        position = node.position if node is not None else 0
        for gid in index.kv_group_ids:
            bs = self.group_block_sizes[gid]
            blocks = hit_blocks[gid]
            del blocks[cdiv(position, bs) :]
            if position % bs and pool.is_block_unmaterialized(blocks[-1]):
                # As in block mode: a pre-forward copy-on-write needs a
                # materialized source; take one keyed at the hit if there is.
                cached = pool.get_cached_block(
                    block_hashes[position // index.hash_block_size - 1], [gid]
                )
                if cached and not pool.is_block_unmaterialized(cached[0]):
                    blocks[-1] = cached[0]
        if node is not None:
            for gid, window in index.windows(node).items():
                hit_blocks[gid] = self._window_hit(
                    block_hashes, gid, position, len(window)
                )
        self._tail_hits(hit_blocks, block_hashes, position, num_request_tokens)
        assert longest is not None
        return tuple(hit_blocks), position, longest - position

    def _covered_this_step(self, block_hashes: list[BlockHash], position: int) -> bool:
        """Whether a full-attention key at `position` (inside a block) is one
        `_cover` added in this step."""
        index = self.index
        if not index.covered_this_step or position % index.hash_block_size:
            return False
        key = block_hashes[position // index.hash_block_size - 1]
        return any(
            position % self.group_block_sizes[gid]
            and make_block_hash_with_group_id(key, gid) in index.covered_this_step
            for gid in index.kv_group_ids
        )

    def new_step_starts(self) -> None:
        super().new_step_starts()
        self.index.covered_this_step.clear()

    def _window_hit(
        self,
        block_hashes: list[BlockHash],
        gid: int,
        position: int,
        num_window_blocks: int,
    ) -> list[KVCacheBlock]:
        """Window group `gid`'s hit at `position`: nulls, then the copies block
        mode takes of the window's last `num_window_blocks` blocks."""
        bs = self.group_block_sizes[gid]
        num_blocks = cdiv(position, bs)
        hit = [self.block_pool.null_block] * (num_blocks - num_window_blocks)
        for i in range(len(hit), num_blocks):
            key = self.index._key(block_hashes, min((i + 1) * bs, position))
            cached = self.block_pool.get_cached_block(key, [gid])
            assert cached is not None
            hit.append(cached[0])
        return hit

    def allocate_new_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
        num_tokens_main_model: int,
        skip_zeroing_group_ids: tuple[int, ...] = (),
    ) -> None:
        index = self.index
        if (
            num_local_computed_tokens > 0
            and request_id not in index.reqs
            and not any(
                request_id in manager.num_cached_block
                for manager in self.single_type_managers
            )
        ):
            # Pin before super: its external allocation may make room.
            index.pin_hit(request_id, new_computed_blocks, num_local_computed_tokens)
        super().allocate_new_computed_blocks(
            request_id,
            new_computed_blocks,
            num_local_computed_tokens,
            num_external_computed_tokens,
            num_tokens_main_model,
            skip_zeroing_group_ids,
        )

    def _commit(self, request: Request) -> None:
        index = self.index
        rid = request.request_id
        num_cached_tokens = min(
            self.single_type_managers[gid].num_cached_block.get(rid, 0)
            * self.group_block_sizes[gid]
            for gid in index.kv_group_ids
        )
        index.commit(request, self.get_blocks(rid), num_cached_tokens)

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        super().cache_blocks(request, num_computed_tokens)
        self._commit(request)

    def _cache_windows_on_free(
        self, request: Request, tables: Sequence[list[KVCacheBlock]]
    ) -> None:
        """Hash the windows ending at the request's last scheduler block, as
        `MambaManager.cache_blocks_on_free` keeps the decode-crossed state, so
        the snapshot there is committed. Block mode keeps the full-attention
        KV instead, and only the next request on the branch saves a window
        at its end."""
        index = self.index
        processed = max(0, request.num_computed_tokens - request.num_in_flight_tokens)
        boundary = round_down(processed, self.scheduler_block_size)
        if not 0 < boundary <= len(request.block_hashes) * index.hash_block_size:
            return
        for gid in index.state_group_ids:
            if gid in index.pending_group_ids:
                continue
            bs = self.group_block_sizes[gid]
            start = index.skipped[gid](boundary) // bs
            end = boundary // bs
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

    def _release(self, request: Request) -> None:
        """Index the request's last snapshots and drop the rest of what it
        hashed, before its blocks return to the pool."""
        index = self.index
        pool = self.block_pool
        tables = self.get_blocks(request.request_id)
        # Tokens of the request's local hit. Another request hashed these
        # blocks and wrote their KV, so they are never rolled back, and that
        # request may still commit them.
        rs = index.reqs.get(request.request_id)
        num_hit = rs.num_hit if rs is not None else 0
        # Blocks this request hashed for a step that never ran (preempted
        # inside the scheduling step that cached them) hold no KV. A failed
        # async load frees the request at 0 computed tokens; its hit stays.
        for gid in index.cacheable_group_ids:
            for block in tables[gid][num_hit // self.group_block_sizes[gid] :]:
                if (
                    block.block_hash is not None
                    and block.block_hash_num_tokens is not None
                    and block.block_hash_num_tokens > request.num_computed_tokens
                ):
                    pool._maybe_evict_cached_block(block)
        for manager in self.single_type_managers:
            manager.cache_blocks_on_free(request)
        self._cache_windows_on_free(request, tables)
        self._commit(request)
        if self.kv_tail_unit < self.scheduler_block_size:
            processed = request.num_computed_tokens - request.num_in_flight_tokens
            index.keep_tail(
                request,
                tables,
                round_down(processed, self.kv_tail_unit),
                round_down(processed, self.scheduler_block_size),
            )
        # Open tails, duplicate copies and states no snapshot uses. In the hit,
        # only blocks left with a partial-tail key (their node was dropped):
        # no snapshot can own them. A block another request holds is
        # uncached when that one frees it (`free_blocks`).
        for gid in index.cacheable_group_ids:
            bs = self.group_block_sizes[gid]
            for i, block in enumerate(tables[gid]):
                if (
                    block.block_hash is not None
                    and block.block_id not in index.owner
                    and block.ref_cnt == 1
                    and (
                        i >= num_hit // bs
                        or block.block_hash_num_tokens != (i + 1) * bs
                    )
                ):
                    pool._maybe_evict_cached_block(block)
                elif index.sub_block and block.block_id in index.owner:
                    # Keys the request added to blocks snapshots hold.
                    index._trim(block)
        index.release(request)

    def free(self, request: Request) -> None:
        self._release(request)
        for manager in self.single_type_managers:
            manager.free(request.request_id)

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        self._release(request)
        blocks: list[KVCacheBlock] = []
        for manager in self.single_type_managers:
            blocks.extend(manager.pop_blocks_for_free(request.request_id))
        return blocks

    def reset_prefix_cache(self) -> bool:
        if not super().reset_prefix_cache():
            return False
        self.index.clear()
        return True
