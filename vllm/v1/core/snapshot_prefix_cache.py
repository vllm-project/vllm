# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot prefix caching (`--prefix-caching-mode snapshot`).

A snapshot at position `p` holds the blocks each group's manager needs to
resume at `p`, keyed by the request's block hash at `p`. Each node holds one
cache reference per block it adds; children inherit the parent's blocks.
Drafter windows depend on the length of the request, too, so no snapshot holds
them: each cached drafter block has one cache reference of its own.

Without window or recurrent groups (`SnapshotLayout.ranges`), every boundary is
such a position. One node then serves all boundaries of the blocks it adds, and it
is keyed by the hash at the first of them, so that it can grow, and be cut, at its
end.

Invariant: a live node implies that every block of its chain is cached. Every
loss the cache did not choose reaches `invalidate`, which drops what needs the
block.
"""

import heapq
import itertools
import sys
from bisect import bisect_left, bisect_right, insort
from collections import OrderedDict, defaultdict
from collections.abc import Container, Iterable, Iterator, Mapping, Sequence, Set
from functools import partial

from vllm.utils.gc_utils import gc_untrack, untracked_list
from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    get_block_hash,
    get_group_id,
    make_block_hash_with_group_id,
    null_head_len,
    trim_null_head,
)
from vllm.v1.core.prefix_cache_eviction import SnapshotLRU
from vllm.v1.core.snapshot import Snapshot, SnapshotLayout, required_blocks
from vllm.v1.request import Request

# `match` compares a prompt with each of them, which takes about 10 us.
_MAX_KNOWN_FORKS = 128

# A running request keeps the state at the end of its prompt if that is worth this
# many times its blocks (see `_is_left_behind`). Chosen by replays: with 1 or 2, such
# states could push out finished short chats. With 4, very short answers lost hits.
_MIN_STATE_WORTH = 3


class SnapshotCache:
    """Track reusable prefixes independently of request block tables. Pins
    affect eviction order only, not block reference counts."""

    def __init__(self, layout: SnapshotLayout) -> None:
        self.layout = layout
        # Each group's pool. Block IDs are only unique within a pool.
        self.pools: Sequence[BlockPool] = ()
        self.pool_gids: dict[BlockPool, list[int]] = {}
        # Per pool, when its drafter blocks went idle, oldest first. Each is evicted
        # by its own last use. Some are in use again.
        self.idle_drafts: defaultdict[BlockPool, OrderedDict[int, int]] = defaultdict(
            OrderedDict
        )
        self.idle_clock = itertools.count(1)
        self.nodes: dict[BlockHash, Snapshot] = {}
        # Pinned nodes at position 0, by the key of the first boundary below.
        self.roots: dict[BlockHash, Snapshot] = {}
        self.eviction = SnapshotLRU()
        # The deepest node on each request's path, which the request pins.
        self.tips: dict[Request, Snapshot] = {}
        # Requests whose recurrent states a connector supplies.
        self.remote_state: set[Request] = set()
        # Synchronous loads that can still fail, by request, and the load that each
        # request depends on. A failure takes all blocks computed from it, so until
        # then other snapshots keep their own copies.
        self.pending_loads: set[str] = set()
        self.loads: dict[Request, str] = {}
        # By request, the snapshots whose blocks it is yet to compute: up to which
        # position, from which index in each group, and the blocks. Meanwhile
        # snapshots keep older copies.
        self.uncomputed: dict[
            Request, list[tuple[Snapshot, int, Sequence[int], list[list[KVCacheBlock]]]]
        ] = {}
        # The position where each running request resumed.
        self.resumed: dict[Request, int] = {}
        # How many of the last turns resumed at the end of the prompt of the turn
        # before, and how many behind it, in the answer.
        self.num_turns_from = [0, 0]
        # States that running requests keep allocated for others.
        self.held_states: dict[Request, list[KVCacheBlock]] = {}
        # Where prompts part, by the key of the shared prefix. The one used last is
        # at the end. They outlive their snapshots.
        self.forks: OrderedDict[BlockHash, int] = OrderedDict()

    def match(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], Snapshot | None, int, int]:
        """Return block tables, their snapshot, reusable tokens and the extra
        shared prefix, without pinning or refreshing any snapshot."""
        layout = self.layout
        limit = min(max_cache_hit_length, len(block_hashes) * layout.hash_block_size)
        if layout.ranges:
            node, shared = self._find(block_hashes, limit)
            end = shared
            drafts = self._draft_windows(block_hashes, end, num_request_tokens)
            while isinstance(drafts, int):
                # Every boundary from there on needs the missing block, too.
                node, end = self._find(block_hashes, drafts - 1, node)
                drafts = self._draft_windows(block_hashes, end, num_request_tokens)
            blocks: list[list[KVCacheBlock]] = [[] for _ in layout.block_sizes]
            if node is not None:
                blocks = self.restore(node, layout.kv_group_ids, end)
                for gid, window in drafts.items():
                    blocks[gid] = window
            return tuple(blocks), node, end, shared - end
        end = round_down(self._shared_end(block_hashes, limit), layout.alignment)
        shared = self._last_fork(block_hashes, end, limit)
        if not layout.kv_group_ids:
            # Only cached attention bounds the positions of snapshots.
            end = round_down(limit, layout.alignment)
        positions: list[int] = []
        if end and (root := self.roots.get(layout.key(block_hashes, layout.alignment))):
            positions = root.positions
        i = bisect_right(positions, end)
        while i:
            i -= 1
            position = positions[i]
            node = self.nodes.get(layout.key(block_hashes, position))
            if node is None or not node.resumable:
                continue
            drafts = self._draft_windows(block_hashes, position, num_request_tokens)
            if isinstance(drafts, int):
                # Every snapshot from there on needs the missing block, too.
                i = bisect_left(positions, drafts)
                continue
            blocks = self.restore(node, layout.prefix_group_ids)
            for gid, window in drafts.items():
                blocks[gid] = window
            return tuple(blocks), node, position, max(shared - position, 0)
        return tuple([] for _ in layout.block_sizes), None, 0, shared

    def _last_fork(self, hashes: Sequence[BlockHash], start: int, end: int) -> int:
        """The last known fork of this prompt in `(start, end]`, or `start`."""
        size = self.layout.hash_block_size
        return max(
            (
                position
                for key, position in self.forks.items()
                if start < position <= end and hashes[position // size - 1] == key
            ),
            default=start,
        )

    def _find(
        self, hashes: Sequence[BlockHash], limit: int, node: Snapshot | None = None
    ) -> tuple[Snapshot | None, int]:
        """Follow a prefix down, from `node` if it is still on it. Return the range
        where its cached part ends, and that end."""
        key, step = self.layout.key, self.layout.alignment

        def differs(node: Snapshot, end: int) -> bool:
            return self._key_at(node, end) != key(hashes, end)

        limit = round_down(limit, step)
        while (
            node is not None
            and node.position
            and (node.position > limit or differs(node, node.position))
        ):
            # Other requests have extended or split it since.
            node = node.parent
        end = node.position if node else 0
        while end < limit and (below := self.nodes.get(key(hashes, end + step))):
            node, first, end = below, end + step, min(below.position, limit)
            if differs(node, end):
                # The first block matches, the last does not.
                ends = range(first, end, step)
                end = ends[bisect_left(ends, True, 1, key=partial(differs, node)) - 1]
        return (node if end else None), end

    def _key_at(self, node: Snapshot, position: int) -> BlockHash:
        gid = self.layout.kv_group_ids[0]
        i = position // self.layout.block_sizes[gid] - 1 - node.start[gid]
        name = node.blocks[gid][i].block_hash
        assert name is not None
        return get_block_hash(name)

    def _split(self, node: Snapshot, position: int) -> Snapshot:
        """Return the range that ends at `position`. `node` keeps what follows."""
        if position == node.position:
            return node
        layout = self.layout
        upper = Snapshot(node.key, node.parent, position)
        assert upper.parent is not None
        # It takes the place of `node` there.
        upper.parent.children.pop()
        upper.start, upper.need, upper.last_use = node.start, node.need, node.last_use
        upper.resumable = True
        node.key = self._key_at(node, position + layout.alignment)
        node.parent = upper
        node.start = tuple(position // size for size in layout.block_sizes)
        upper.blocks = gc_untrack([])
        for blocks, first, start in zip(node.blocks, node.start, upper.start):
            upper.blocks.append(gc_untrack(blocks[: first - start]))
            del blocks[: first - start]
        upper.children.append(node.key)
        self.nodes[upper.key], self.nodes[node.key] = upper, node
        return upper

    def _trim(self, node: Snapshot, end: int, keep_keys: bool = False) -> None:
        """Give up what a range holds after `end`."""
        assert node.parent is not None
        if end <= node.parent.position:
            self._drop(node, keep_keys)
            return
        node.position = end
        stale = {}
        for gid in self.layout.kv_group_ids:
            num_kept = end // self.layout.block_sizes[gid] - node.start[gid]
            stale[gid] = node.blocks[gid][num_kept:]
            del node.blocks[gid][num_kept:]
        self._release(stale, keep_keys)

    def commit_range(
        self,
        request: Request,
        end: int,
        tables: Sequence[list[KVCacheBlock]],
        num_cached: int | None = None,
    ) -> None:
        """Pin the range that has this request's prefix up to `end`, and add what it
        lacks. A running request had cached `num_cached` tokens before."""
        layout, sizes = self.layout, self.layout.block_sizes
        tip = self.tips.get(request)
        last = tip if tip is not None and tip.alive else None
        node, start = self._find(request.block_hashes, end, last)
        if node is not None:
            # If another request is ahead on this path, do not cut it at each block.
            is_behind = num_cached and start == end < node.position
            if not is_behind:
                node = self._split(node, start)
            if num_cached is not None and not self._pending_load(request):
                self._add_recomputed(request, node, num_cached, start, tables)
            if is_behind:
                return
        if node is not tip:
            self._move_pin(request, node)
        new = {
            gid: tables[gid][start // sizes[gid] : end // sizes[gid]]
            for gid in layout.kv_group_ids
        }
        if start >= end:
            return
        for gid, blocks in new.items():
            ends = range(start + sizes[gid], end + 1, sizes[gid])
            # A block that lost its key can only have one for a boundary inside it.
            if any(b.block_hash_num_tokens != e for b, e in zip(blocks, ends)):
                return
        if node is None or node.children:
            key = layout.key(request.block_hashes, start + layout.alignment)
            node = Snapshot(key, node or self._root(request), end)
            node.blocks = gc_untrack([untracked_list() for _ in sizes])
            node.start = tuple(start // size for size in sizes)
            node.need = (0,) * len(sizes)
            node.resumable = True
            self.nodes[key] = node
            self._move_pin(request, node)
        node.position = end
        for gid, blocks in new.items():
            for block in blocks:
                block.cache_ref_cnt += 1
            node.blocks[gid] += blocks

    def _shared_end(self, hashes: Sequence[BlockHash], limit: int) -> int:
        """How much of the prefix one full-attention group has cached. Without
        any, at least how much the first other group has."""
        layout = self.layout
        gid = layout.prefix_group_ids[0]
        size = layout.block_sizes[gid]
        pool = self.pools[gid]

        def missing(end: int) -> bool:
            key = layout.key(hashes, end)
            return pool.get_cached_block_for_group(key, gid) is None

        # Most misses already miss the first block.
        if limit >= size and not missing(size):
            end = size * bisect_left(range(size, limit + 1, size), True, key=missing)
        else:
            end = 0
        # A block can also be cached up to a boundary inside it.
        last = round_down(min(limit, end + size - 1), layout.alignment)
        tails = range(last, end, -layout.alignment)
        return next((tail for tail in tails if not missing(tail)), end)

    def _draft_windows(
        self, hashes: Sequence[BlockHash], position: int, num_request_tokens: int
    ) -> dict[int, list[KVCacheBlock]] | int:
        """The blocks the drafters read before `position`, or where a missing
        one ends."""
        windows = {}
        for gid, group in self.layout.tail_groups.items():
            pool = self.pools[gid]
            start, end = required_blocks(group, position, num_request_tokens)
            window = windows[gid] = [pool.null_block] * start
            for i in range(start, end):
                boundary = (i + 1) * group.block_size
                key = self.layout.key(hashes, boundary)
                block = pool.get_cached_block_for_group(key, gid)
                if block is None:
                    return boundary
                window.append(block)
        return windows

    def restore(
        self, node: Snapshot, gids: Iterable[int], position: int | None = None
    ) -> list[list[KVCacheBlock]]:
        """Collect what a request resuming at `node`, or at `position` inside it,
        needs of the groups in `gids`, which are not of drafters."""
        layout = self.layout
        position = position or node.position
        blocks: list[list[KVCacheBlock]] = [[] for _ in layout.block_sizes]
        for gid in gids:
            first = layout.first_needed(gid, position)
            end = cdiv(position, layout.block_sizes[gid])
            parts = []
            n: Snapshot | None = node
            if gid in layout.kv_group_ids and not layout.sub_block:
                # Each holds what comes after its parent.
                parts = [n.blocks[gid] for n in node.chain()]
                if position < node.position:
                    parts[0] = parts[0][: end - node.start[gid]]
                n = None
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

    def acquire(
        self,
        request: Request,
        node: Snapshot | None,
        num_local_tokens: int,
        remote_state: bool = False,
        sync_load: bool = False,
        is_load: bool = False,
    ) -> None:
        """Pin the hit that the scheduler accepted. If a connector continues it
        (`is_load`), admission did not count its states, so do not hold them."""
        layout = self.layout
        if layout.ranges and node is not None:
            node, end = self._find(request.block_hashes, num_local_tokens)
            node = self._split(node, end) if node else None
        if (
            remote_state
            and layout.kv_group_ids
            and len(layout.pending_group_ids) == len(layout.state_groups)
            and not layout.tail_groups
        ):
            self.remote_state.add(request)
            if num_local_tokens:
                # A transfer can reuse more KV than the last local snapshot.
                key = layout.key(request.block_hashes, num_local_tokens)
                node = self.nodes.get(key, node)
        if sync_load:
            self.pending_loads.add(request.request_id)
            self.loads[request] = request.request_id
        elif node is not None and node.load in self.pending_loads:
            self.loads[request] = node.load
        if node is not None and node.alive:
            if not is_load:
                self._hold_shared_states(request, node)
            self._move_pin(request, node)
            self.resumed[request] = node.position
            children = (self.nodes[key] for key in node.children)
            # At a fork, others are not the next turn of the same conversation.
            if (
                layout.saves_newer_states
                and node.key not in self.forks
                and (
                    node.ends_turn
                    or any(c.prompt_end == node.position for c in children)
                )
            ):
                is_behind = node.ends_turn and node.prompt_end < node.position
                self.num_turns_from[is_behind] += 1
                if sum(self.num_turns_from) >= 64:
                    # Follow the traffic.
                    self.num_turns_from = [n // 2 for n in self.num_turns_from]

    def _hold_shared_states(self, request: Request, node: Snapshot) -> None:
        """Keep the states at a fork allocated while the request runs. It keeps the
        attention KV up to there, which others cannot use without them."""
        # A single other user can be the last turn of the same conversation.
        is_fork = len(node.children) + node.pins > 1 or node.key in self.forks
        if not is_fork or not self.layout.state_groups:
            return
        self.forks[node.key] = node.position
        self.forks.move_to_end(node.key)
        if len(self.forks) > _MAX_KNOWN_FORKS:
            self.forks.popitem(last=False)
        tables = self.restore(node, self.layout.state_groups)
        held = self.held_states.setdefault(request, [])
        for gid in self.layout.state_groups:
            states = trim_null_head(tables[gid])
            self.pools[gid].touch(states)
            held += states

    def release_states(self, request: Request) -> None:
        """Give up the states that the request keeps for others."""
        self.pools[0].free_blocks(self.held_states.pop(request, ()))

    def _is_left_behind(self, node: Snapshot) -> bool:
        """Whether the state at the end of a running prompt can go like that of an
        idle request. The request saves a newer one at its end, so this one only
        serves a next turn that resumes here: the client drops the answer, or the
        answer ends before the next boundary. Per block, it is worth
        P(resumes here) * all blocks up to `node` / blocks of the state
        times as much as an idle conversation of the same length. It stays if that
        is more than `_MIN_STATE_WORTH`."""
        layout = self.layout
        if not (layout.saves_newer_states and node.resumable):
            return False
        num_states = sum(len(node.blocks[gid]) for gid in layout.state_groups)
        num_blocks = num_states + sum(
            node.position // layout.block_sizes[gid] for gid in layout.kv_group_ids
        )
        here, behind = self.num_turns_from
        return here * num_blocks <= _MIN_STATE_WORTH * (here + behind) * num_states

    def _move_pin(self, request: Request, node: Snapshot | None) -> None:
        """Move the request's single pin. Of a pinned node, eviction can only take the
        state."""
        old = self.tips.pop(request, None)
        if node is not None:
            self.tips[request] = node
            node.pins += 1
            self.eviction.discard(node)
            if self._is_left_behind(node):
                self.eviction.add(node)
        if old is None:
            return
        old.pins -= 1
        if node is None:
            # It or its next turn resumes here, even if others still use the node.
            self.eviction.touch(old)
        if not old.alive or old.pins:
            return
        # A connector can supply the state that a KV-only tail lacks.
        is_tail = request in self.remote_state and not old.children
        if old.resumable or (is_tail and any(old.blocks)):
            queue = bool(self.layout.state_groups) or not old.children
            if node is not None and old in self.eviction.lru:
                # The request left it behind before, so it keeps its age. A scan can
                # have taken it out of `leaves`.
                self.eviction.restore_order(old)
            else:
                self.eviction.add(old, queue)
            if node is not None:
                # It is further down the same path, so `old` goes first.
                self.eviction.touch(node)
        else:
            self._drop(old)

    def _pending_load(self, request: Request) -> str | None:
        """The load that the request depends on, if it can still fail."""
        load = self.loads.get(request)
        return load if load in self.pending_loads else None

    def committed_length(self, request: Request) -> int:
        """How far the request has committed. A lost snapshot still counts."""
        node = self.tips.get(request)
        return node.position if node is not None else 0

    def commit(
        self,
        request: Request,
        position: int,
        tables: Sequence[list[KVCacheBlock]],
        states: Mapping[int, KVCacheBlock] | None = None,
        *,
        kv_only: bool = False,
    ) -> int:
        """Advance this request to the snapshot ending at `position`. A KV-only
        tail does not advance the pin. Return the next position worth trying."""
        parent = self.tips.get(request)
        if parent is not None and not parent.alive:
            return sys.maxsize
        layout = self.layout
        key = layout.key(request.block_hashes, position)
        node = self.nodes.get(key)
        if node is None or not (node.resumable or kv_only):
            if node is not None:
                parent = node.parent
            found = self._collect(request, position, parent, tables, states, kv_only)
            if isinstance(found, int):
                return found
            if node is None:
                parent = parent or self._root(request)
                node = self.nodes[key] = Snapshot(key, parent, position)
                root = parent.root or parent
                if not root.num_at[position]:
                    insort(root.positions, position)
                root.num_at[position] += 1
            old = node.blocks
            blocks, start, need = found
            node.load = self._pending_load(request)
            inherits = position <= request.shared_prefix_boundary and not (
                old or kv_only or node.load
            )
            if (old or inherits or layout.sub_block) and not node.load:
                own = [group.copy() for group in blocks]
                entries = self.uncomputed.setdefault(request, [])
                entries.append((node, position, start, own))
            else:
                own = blocks
            if old:
                # Snapshots below use these blocks, and the new ones can still go.
                for gid in layout.prefix_group_ids:
                    for i, mine in enumerate(old[gid], node.start[gid] - start[gid]):
                        if i >= 0:
                            blocks[gid][i] = mine
                            if mine.ref_cnt:
                                # Requests keep it from going, so hold on to it.
                                own[gid][i] = mine
            node.blocks = gc_untrack(blocks)
            # The GC stops tracking tuples of numbers by itself.
            node.start, node.need = tuple(start), tuple(need)
            node.resumable = not kv_only
            assert parent is not None
            for gid, group in enumerate(blocks):
                if group:
                    pool = self.pools[gid]
                    idle = [b for b in group if not (b.ref_cnt or b.cache_ref_cnt)]
                    pool.touch(idle)
                    for block in gc_untrack(group):
                        block.cache_ref_cnt += 1
                    pool.free_blocks(idle)
            self._release(dict(enumerate(old)))
            if inherits:
                self._inherit(node, parent)
            if not parent.resumable:
                # It can have less to keep now.
                self._drop(parent)
            if layout.sub_block and not kv_only:
                for gid in layout.kv_group_ids:
                    size = layout.block_sizes[gid]
                    if position % size:
                        self.pools[gid].cache_partial_block(
                            request, node.blocks[gid][-1], position, gid, size
                        )
        elif not (kv_only or self._pending_load(request)):
            first = parent.position if parent else 0
            self._add_recomputed(request, node, first, position, tables)
        if not kv_only:
            if position == request.shared_prefix_boundary:
                self._hold_shared_states(request, node)
            self._move_pin(request, node)
        elif not node.children and not node.pins:
            self.eviction.discard(node)
            self.eviction.add(node)
        return position

    def _root(self, request: Request) -> Snapshot:
        layout = self.layout
        key = layout.key(request.block_hashes, layout.alignment)
        if (root := self.roots.get(key)) is None:
            root = self.roots[key] = Snapshot(key, None, 0)
            root.blocks = [[] for _ in layout.block_sizes]
            root.start = root.need = (0,) * len(layout.block_sizes)
            root.resumable = True
            root.pins = 1
        return root

    def _hand_over(self, node: Snapshot) -> None:
        """Let the sibling that holds older copies of the new blocks of `node` take
        these instead. The request uses them, so the older ones become free."""
        assert node.parent is not None
        for gid in self.layout.kv_group_ids:
            size = self.layout.block_sizes[gid]
            blocks = node.blocks[gid][: node.position // size - node.start[gid]]
            # Before the new blocks are those that others hold too.
            shared = itertools.takewhile(lambda block: block.cache_ref_cnt > 1, blocks)
            skip = sum(1 for _ in shared)
            if skip == len(blocks):
                continue
            name = blocks[skip].block_hash
            assert name is not None
            pool = self.pools[gid]
            old = pool.cached_block_hash_to_block.get_held_block(name)
            if old is None or old is blocks[skip]:
                continue
            first = node.start[gid] + skip
            for key in node.parent.children:
                other = self.nodes[key]
                start = other.start[gid]
                theirs = other.blocks[gid]
                # A partial tail can be complete by now. It is not this prefix.
                stop = other.position // size - start
                if not 0 <= first - start < stop or theirs[first - start] is not old:
                    continue
                stale = []
                for i, block in zip(range(first - start, stop), blocks[skip:]):
                    if theirs[i].block_hash != block.block_hash:
                        break
                    stale.append(theirs[i])
                    theirs[i] = block
                    block.cache_ref_cnt += 1
                self._release({gid: stale})
                break

    def _inherit(self, node: Snapshot, parent: Snapshot) -> None:
        """Move the children of `parent` that continue the path of `node` below it.
        It holds their copies of its blocks, as its own are not computed yet."""
        if not self.layout.kv_group_ids:
            return
        gid = self.layout.kv_group_ids[0]
        last = cdiv(node.position, self.layout.block_sizes[gid]) - 1
        name = make_block_hash_with_group_id(node.key, gid)
        for key in parent.children[:-1]:
            child = self.nodes[key]
            i = last - child.start[gid]
            if (
                child.position <= node.position
                or not 0 <= i < len(child.blocks[gid])
                or name not in self.pools[gid].block_keys(child.blocks[gid][i])
            ):
                continue
            parent.children.remove(key)
            node.children.append(key)
            child.parent = node
            start, need = list(child.start), list(child.need)
            for g in self.layout.prefix_group_ids:
                end = node.position // self.layout.block_sizes[g]
                need[g] = min(need[g], start[g])
                if (num_shared := end - start[g]) > 0:
                    stale = child.blocks[g][:num_shared]
                    del child.blocks[g][:num_shared]
                    offset = start[g] - node.start[g]
                    # A load that `child` depends on must not take `node` along.
                    if offset >= 0 and child.load not in self.pending_loads:
                        own = slice(offset, offset + num_shared)
                        stale, node.blocks[g][own] = node.blocks[g][own], stale
                    start[g] = end
                    self._release({g: stale})
            child.start, child.need = tuple(start), tuple(need)
            if not (child.resumable or child.children or any(child.blocks)):
                self._drop(child)

    def _add_recomputed(
        self,
        request: Request,
        node: Snapshot | None,
        first: int,
        end: int,
        tables: Sequence[list[KVCacheBlock]],
    ) -> None:
        """Let `node` and those above exchange idle blocks between `first` and `end`,
        which the request computes again."""
        sizes, passed = self.layout.block_sizes, []
        while node is not None and node.position > first:
            end = min(node.position, end)
            starts = [max(i, first // size) for i, size in zip(node.start, sizes)]
            own = [t[i : end // size] for t, i, size in zip(tables, starts, sizes)]
            for gid in self.layout.prefix_group_ids:
                held = node.blocks[gid][starts[gid] - node.start[gid] :]
                own[gid] = [h if h.ref_cnt else b for h, b in zip(held, own[gid])]
            passed.append((node, end, starts, own))
            node = node.parent
        if passed:
            entries = self.uncomputed.setdefault(request, [])
            entries.extend(reversed(passed))

    def hold_own_blocks(self, request: Request, num_computed: int) -> None:
        """Let the new snapshots up to `num_computed` tokens hold the blocks of their
        request instead of older copies."""
        entries = self.uncomputed.pop(request, [])
        for n, (node, end, starts, blocks) in enumerate(entries):
            if end > num_computed:
                self.uncomputed[request] = entries[n:]
                break
            if not node.alive:
                continue
            for gid in self.layout.prefix_group_ids:
                held, stale = node.blocks[gid], []
                for i, block in enumerate(blocks[gid], starts[gid] - node.start[gid]):
                    if (
                        0 <= i < len(held)
                        and block is not held[i]
                        and block.ref_cnt
                        and block.block_hash is not None
                        and block.block_hash == held[i].block_hash
                    ):
                        block.cache_ref_cnt += 1
                        stale.append(held[i])
                        if gid in self.layout.state_groups:
                            self._move_hold(held[i], block)
                        held[i] = block
                self._release({gid: stale})
            if self.layout.sub_block:
                self._hand_over(node)

    def _collect(
        self,
        request: Request,
        position: int,
        parent: Snapshot | None,
        tables: Sequence[list[KVCacheBlock]],
        states: Mapping[int, KVCacheBlock] | None,
        kv_only: bool,
    ) -> tuple[list[list[KVCacheBlock]], list[int], list[int]] | int:
        """Find the blocks a snapshot at `position` adds to `parent`: the
        request's own, or a copy another snapshot holds. If one is missing,
        return the next position worth trying."""
        layout = self.layout
        blocks: list[list[KVCacheBlock]] = [[] for _ in layout.block_sizes]
        share = layout.sub_block and not self._pending_load(request)
        starts = [0] * len(layout.block_sizes)
        if kv_only:
            for gid in layout.state_groups:
                # It needs none.
                starts[gid] = position
        need = starts.copy()
        # Windows first: they are the ones that can be missing.
        state_groups = () if kv_only else layout.state_groups
        for gid in (*state_groups, *layout.kv_group_ids):
            size = layout.block_sizes[gid]
            start = 0
            if gid in layout.state_groups:
                start = layout.first_needed(gid, position)
            need[gid] = start
            if parent is not None and start < (end := parent.position // size):
                if start < min(parent.need[gid], parent.start[gid]):
                    # The parent's chain lacks some, so hold the whole window.
                    need[gid] = end
                else:
                    start = end
            starts[gid] = start
            pool = self.pools[gid]
            table = tables[gid]
            state = states.get(gid) if states else None
            for i in range(cdiv(position, size) - 1, start - 1, -1):
                end = (i + 1) * size
                block = state or (table[i] if i < len(table) else pool.null_block)
                if end > position:
                    # A running request goes on writing its own state.
                    found = state is not None or (
                        gid in layout.kv_group_ids and not block.is_null
                    )
                else:
                    found = block.block_hash_num_tokens == end
                    # Prefixes can also differ from where snapshots can be. No
                    # snapshot then ends at the shared part, so share its blocks. A
                    # sole holder takes the new copy instead: see `_hand_over`.
                    if not found or (share and not block.cache_ref_cnt):
                        key = make_block_hash_with_group_id(
                            layout.key(request.block_hashes, end), gid
                        )
                        copies = pool.cached_block_hash_to_block
                        held = copies.get_held_block(key)
                        if held is None and not found and gid in layout.kv_group_ids:
                            # With HiSparse, another request can publish it first.
                            held = copies.get_one_block(key)
                        if held is not None and (not found or held.cache_ref_cnt > 1):
                            found, block = True, held
                if not found:
                    # Later windows start after the missing block.
                    return end + layout.window_reach.get(gid, sys.maxsize)
                blocks[gid].append(block)
            blocks[gid].reverse()
        return blocks, starts, need

    def _windows_from(self, position: int) -> int:
        """Where the windows read at `position` start. A recurrent state always
        serves the whole prefix."""
        layout = self.layout
        if layout.pending_group_ids:
            return 0
        starts = (
            layout.first_needed(gid, position) * layout.block_sizes[gid]
            for gid in layout.state_groups
        )
        return min(starts, default=0)

    def finish_request(self, request: Request, completed_turn: bool = False) -> None:
        """Drop the request pin. Only completed turns affect retention."""
        tip = self.tips.get(request)
        self._move_pin(request, None)
        self.loads.pop(request, None)
        self.hold_own_blocks(request, request.num_processed_tokens)
        self.uncomputed.pop(request, None)
        self.release_states(request)
        resumed = self.resumed.pop(request, 0)
        is_remote = request in self.remote_state
        self.remote_state.discard(request)
        if tip is None or not tip.alive:
            return
        reads_from, branch_from = map(self._windows_from, (tip.position, resumed))
        for node in tip.chain():
            num_branches = len(node.children)
            # Its branches no longer need the window of an old fork. Only new ones
            # do, and those come if this is not one of the first two.
            if num_branches > 1 and (
                node.position > reads_from
                or (num_branches > 2 and node.position > branch_from)
            ):
                # Others share it, so what this request added goes first.
                self.eviction.touch(node)
        if (
            tip.parent is not None
            and tip.position == request.num_prompt_tokens
            and not self.layout.pending_group_ids
        ):
            # The same prompt again recomputes its last token, so it resumes from
            # the parent. Evict the tip first.
            self.eviction.touch(tip.parent)
        if completed_turn:
            step = self.layout.alignment
            tip.prompt_end = round_down(request.num_prompt_tokens, step)
            self.eviction.finish_turn(tip, resumed, is_remote)

    def emit_hit_events(
        self, request: Request, tables: Sequence[Sequence[KVCacheBlock]], length: int
    ) -> None:
        """Report the blocks that `request` holds of a hit."""
        for gid in self.layout.cacheable_group_ids:
            pool, blocks = self.pools[gid], tables[gid]
            size = self.layout.block_sizes[gid]
            # The hit can skip the head of a window and end inside a block.
            first = null_head_len(blocks)
            full, tail = divmod(length, size)
            if (num_full := min(full, len(blocks)) - first) > 0:
                pool.emit_cached_block_events(request, num_full, size, gid, first)
            if tail and first <= full < len(blocks):
                # A longer physical block need not have a key at this boundary.
                idx = length // pool.hash_block_size - 1
                key = make_block_hash_with_group_id(request.block_hashes[idx], gid)
                block_id = blocks[full].block_id
                if pool.cached_block_hash_to_block.contain(key, block_id):
                    pool.emit_cached_block_events(
                        request, 1, pool.hash_block_size, gid, start_block=idx
                    )

    def iter_eviction_candidates(
        self, limit: int, pool: BlockPool
    ) -> Iterator[KVCacheBlock]:
        """Offer up to `limit` idle blocks in the order eviction would release
        them, for a store to copy first."""
        released = itertools.chain.from_iterable(self._next_released(pool, limit))
        offered: dict[int, KVCacheBlock] = {}
        # Active and shared blocks use up the budget without being offered.
        for block in itertools.islice(released, 4 * limit):
            if not block.ref_cnt and block.cache_ref_cnt == 1:
                offered[block.block_id] = block
                if len(offered) == limit:
                    return iter(offered.values())
        for block in pool.iter_cached_idle_blocks():
            offered.setdefault(block.block_id, block)
            if len(offered) == limit:
                break
        return iter(offered.values())

    def _next_released(
        self, pool: BlockPool, limit: int
    ) -> Iterator[Iterable[KVCacheBlock]]:
        gids = self.pool_gids[pool]
        passed = set()
        num_lost: dict[Snapshot, int] = {}
        for node in itertools.islice(self.eviction, limit):
            passed.add(node)
            while True:
                if node.pins or num_lost.get(node, 0) < len(node.children):
                    yield self.spare(node, reversed(gids))
                    break
                yield self._from_end(node, gids)
                parent = node.parent
                if parent is None or parent.pins:
                    break
                num_lost[parent] = num_lost.get(parent, 0) + 1
                # A parent left without children is next, unless its turn comes.
                if num_lost[parent] < len(parent.children) or (
                    parent in self.eviction.lru and parent not in passed
                ):
                    break
                node = parent

    def _from_end(self, node: Snapshot, gids: Sequence[int]) -> Iterator[KVCacheBlock]:
        """The blocks of `node` in the order that eviction frees them."""
        groups = [reversed(node.blocks[gid]) for gid in reversed(gids)]
        if self.layout.ranges:
            # It cuts all groups at the same position.
            return heapq.merge(*groups, key=lambda b: -(b.block_hash_num_tokens or 0))
        return itertools.chain.from_iterable(groups)

    def evict(self, pool: BlockPool, num_blocks: int) -> None:
        """Evict the next snapshot that frees blocks of `pool`, or the drafter blocks
        used before it."""
        if self.uncomputed:
            # Give up older copies before other conversations, although a request
            # that is preempted later in this step can take the new ones along.
            num_free = pool.free_block_queue.num_free_blocks
            for request in list(self.uncomputed):
                self.hold_own_blocks(request, sys.maxsize)
            if pool.free_block_queue.num_free_blocks > num_free:
                return
        # With several pools, a snapshot frees more than `pool` needs.
        keep_keys = len(self.pool_gids) > 1
        victims: list[Snapshot] = []
        if self.layout.ranges:
            if self._evict_end(pool, num_blocks):
                return
        else:
            gids = self.pool_gids[pool]
            victims = self.eviction.select(self, gids)
            groups = (v.blocks[gid] for v in victims[:1] for gid in gids)
            blocks = itertools.chain.from_iterable(groups)
            is_superseded = victims and victims[0] in self.eviction.deprioritized
            if not is_superseded and self._evict_drafts(pool, num_blocks, blocks):
                return
        if victims:
            enough = pool.free_block_queue.num_free_blocks + num_blocks
            for victim in victims:
                if victim.alive:
                    self._drop(victim, keep_keys)
                if pool.num_missing_blocks(enough) <= 0:
                    break
            return
        if self._hold_used_blocks(pool):
            return
        # Requests pin the rest. Give up those with the oldest idle blocks.
        oldest = itertools.islice(pool.iter_cached_idle_blocks(), num_blocks)
        lost = {block.block_id for block in oldest}
        assert lost, "idle blocks out of sync with the cache's holds"
        self.invalidate(pool, lost, keep_keys)

    def _evict_end(self, pool: BlockPool, num_blocks: int) -> bool:
        """Free blocks from the end of the next range that has idle ones, or the
        drafter blocks used before them."""
        layout = self.layout
        gids = [g for g in self.pool_gids[pool] if g in layout.kv_group_ids]
        last: list[KVCacheBlock] = []
        for node in self.eviction:
            for gid in gids:
                # A store can still read the last blocks. Those before are idle.
                idle = (b for b in reversed(node.blocks[gid]) if not b.ref_cnt)
                last += itertools.islice(idle, 1)
            if last:
                break
        if self._evict_drafts(pool, num_blocks, last):
            return True
        if not last:
            return False
        end = max(block.block_hash_num_tokens or 0 for block in last)
        step = layout.alignment
        num_per_step = sum(step // layout.block_sizes[gid] for gid in gids)
        self._trim(node, step * (cdiv(end, step) - cdiv(num_blocks, num_per_step)))
        return True

    def _hold_used_blocks(self, pool: BlockPool) -> bool:
        """Several requests can compute the same blocks, while snapshots hold one
        copy. Free the idle copies that a request has, too."""
        if self.pending_loads:
            # A copy can depend on a load that fails.
            return False
        used = pool.cached_block_hash_to_block.get_used_copies()
        if not used:
            return False
        num_free = pool.free_block_queue.num_free_blocks
        gids = [g for g in self.pool_gids[pool] if g not in self.layout.tail_groups]
        for node in self.nodes.values():
            for gid in gids:
                # The partial tail has a key of its own.
                end = node.position // self.layout.block_sizes[gid] - node.start[gid]
                stale = []
                for i, block in enumerate(node.blocks[gid][: max(end, 0)]):
                    if copy := used.get(block.block_id):
                        node.blocks[gid][i] = copy
                        copy.cache_ref_cnt += 1
                        stale.append(block)
                self._release({gid: stale})
        return pool.free_block_queue.num_free_blocks > num_free

    def note_idle(self, pool: BlockPool, blocks: Iterable[KVCacheBlock]) -> None:
        """Remember when `blocks` went idle, in this order."""
        drafts = self.idle_drafts[pool]
        for block in blocks:
            block.idle_since = next(self.idle_clock)
            assert block.block_hash is not None
            if get_group_id(block.block_hash) in self.layout.tail_groups:
                drafts[block.block_id] = block.idle_since
                drafts.move_to_end(block.block_id)

    def _evict_drafts(
        self, pool: BlockPool, num_blocks: int, others: Iterable[KVCacheBlock]
    ) -> bool:
        """Free up to `num_blocks` drafter blocks that went idle before `others`."""
        drafts = self.idle_drafts[pool]
        if not drafts:
            return False
        idle = (block.idle_since for block in others if not block.ref_cnt)
        end = min(idle, default=sys.maxsize)
        older: list[KVCacheBlock] = []
        while drafts and len(older) < num_blocks:
            block_id, since = next(iter(drafts.items()))
            if since > end:
                break
            del drafts[block_id]
            block = pool.blocks[block_id]
            if block.idle_since == since and block.cache_ref_cnt and not block.ref_cnt:
                older.append(block)
        self._release({self.pool_gids[pool][0]: older})
        return bool(older)

    def _release(
        self, blocks: dict[int, list[KVCacheBlock]], keep_keys: bool = False
    ) -> None:
        """Return idle blocks of each group to its pool. Requests keep the active
        ones. With `keep_keys`, the blocks stay cached until reused."""
        idle: dict[BlockPool, list[KVCacheBlock]] = {}
        # States go first, and a prefix from its end, or what is left is no use.
        for gid in reversed(blocks):
            released = idle.setdefault(self.pools[gid], [])
            for block in reversed(blocks[gid]):
                assert block.cache_ref_cnt > 0
                block.cache_ref_cnt -= 1
                if not block.cache_ref_cnt and not block.ref_cnt:
                    released.append(block)
        for pool, released in idle.items():
            pool.release_cache_held(released, keep_keys)

    def _needed_below(self, node: Snapshot) -> Sequence[int]:
        """Per group, the first block index that the snapshots below need."""
        needs = [self.nodes[key].need for key in node.children]
        if len(needs) == 1:
            return needs[0]
        return [*map(min, zip(self.layout.no_need, *needs))]

    def _kept(self, node: Snapshot, gid: int, needed: int) -> tuple[int, int]:
        """The slice of its blocks from index `needed` on. The snapshots below
        never need its partial tail."""
        start = node.start[gid]
        end = node.position // self.layout.block_sizes[gid]
        return max(min(needed, end) - start, 0), max(end - start, 0)

    def spare(self, node: Snapshot, gids: Iterable[int]) -> Iterator[KVCacheBlock]:
        """The blocks of the groups in `gids` that only this snapshot needs."""
        if not node.children and not node.pins:
            for gid in gids:
                yield from node.blocks[gid]
            return
        if not (self.layout.sub_block and node.resumable):
            gids = [gid for gid in gids if node.blocks[gid]]
            # Mostly the first child needs all of it.
            for key in node.children:
                need = self.nodes[key].need
                gids = [gid for gid in gids if need[gid] > node.start[gid]]
                if not gids:
                    return
        needed = self._needed_below(node)
        for gid in gids:
            first, stop = self._kept(node, gid, needed[gid])
            yield from node.blocks[gid][:first]
            yield from node.blocks[gid][stop:]

    def last_users(self, node: Snapshot, gids: Iterable[int]) -> list[Snapshot]:
        """The snapshots that need the first window block of `node`, unless one of
        them stays: it was used after `node`, is in use, or has several branches."""

        def stays(user: Snapshot) -> bool:
            return bool(
                user.pins
                or len(user.children) > 1
                or (user.resumable and user.last_use > node.last_use)
            )

        for gid in self.layout.state_groups:
            first = min(node.need[gid], node.start[gid])
            if (
                gid not in gids
                or first >= node.position // self.layout.block_sizes[gid]
                # Mostly the next snapshot of the same request needs it, too.
                or any(
                    child.need[gid] <= first and stays(child)
                    for child in map(self.nodes.__getitem__, node.children)
                )
            ):
                continue
            holder = node
            while holder.start[gid] > first and holder.parent is not None:
                holder = holder.parent
            block = holder.blocks[gid][first - holder.start[gid]]
            if block.ref_cnt or block.cache_ref_cnt > 1:
                continue
            users = [node, holder] if holder is not node else [node]
            for user in users:
                if stays(user):
                    break
                children = map(self.nodes.__getitem__, user.children)
                users += [c for c in children if c.need[gid] <= first and c is not node]
            else:
                # The newest last, as eviction stops once it has enough.
                return users[1:] + users[:1]
        return []

    def _drop(
        self,
        node: Snapshot,
        keep_keys: bool = False,
        dropped_next: Container[Snapshot] = (),
    ) -> None:
        """Stop resuming at `node`. Its only child takes over what it still
        needs. Without a child nothing needs it, unless a request extends it."""
        state_groups = self.layout.state_groups
        while node.position:
            self.eviction.discard(node)
            old_need = node.need
            unused = not node.children and not node.pins
            spare = node.blocks
            if not unused:
                needed = self._needed_below(node)
                start, need = list(node.start), list(old_need)
                spare = []
                for gid, blocks in enumerate(node.blocks):
                    first = stop = 0
                    if blocks:
                        first, stop = self._kept(node, gid, needed[gid])
                    spare.append(blocks[:first] + blocks[stop:])
                    del blocks[stop:], blocks[:first]
                    start[gid] += first
                    end = start[gid] + len(blocks)
                    need[gid] = max(need[gid], min(needed[gid], end))
                node.start, node.need = tuple(start), tuple(need)
            node.resumable = False
            parent = node.parent
            assert parent is not None
            if len(node.children) < 2 and not node.pins:
                node.alive = False
                del self.nodes[node.key]
                root = node.root
                assert root is not None
                if root.positions:
                    root.num_at[node.position] -= 1
                    if not root.num_at[node.position]:
                        i = bisect_left(root.positions, node.position)
                        del root.positions[i], root.num_at[node.position]
                parent.children.remove(node.key)
                for key in node.children:
                    self._absorb(self.nodes[key], node)
                if not root.children:
                    del self.roots[root.key]
            groups = self.layout.prefix_group_ids
            self._release({g: spare[g] for g in groups if spare[g]}, keep_keys)
            if parent in dropped_next:
                # Until then, do not search its place in the LRU order or go
                # through its other children for each one that goes.
                return
            if parent.resumable:
                if state_groups or not parent.children:
                    self.eviction.restore_order(parent)
                return
            if len(parent.children) > 1 and all(
                old_need[gid] > min(parent.need[gid], parent.start[gid])
                for gid in state_groups
            ):
                # Another child needs all that it keeps.
                return
            # What it kept for `node` can be spare now.
            node = parent

    def _absorb(self, node: Snapshot, parent: Snapshot) -> None:
        """Let `node` take over its parent, which only it needs."""
        start = list(node.start)
        for gid, blocks in enumerate(parent.blocks):
            if blocks:
                start[gid] = parent.start[gid]
                blocks += node.blocks[gid]
                node.blocks[gid] = blocks
        node.start = tuple(start)
        node.need = tuple(map(max, parent.need, node.need))
        assert parent.parent is not None
        node.parent = parent.parent
        node.parent.children.append(node.key)
        if node.resumable:
            # It can free what only `parent` still needed.
            self.eviction.restore_order(node)

    def rehome(self, block: KVCacheBlock, copy: KVCacheBlock) -> None:
        """Move the cache holds to a copy. The request keeps the source."""
        assert block.ref_cnt and block.block_hash is not None
        gid = get_group_id(block.block_hash)
        for key in self.pools[gid].block_keys(block):
            node = self.nodes.get(get_block_hash(key))
            if node is not None and node.blocks[gid] and node.blocks[gid][-1] is block:
                node.blocks[gid][-1] = copy
                copy.cache_ref_cnt += 1
                block.cache_ref_cnt -= 1
        assert not block.cache_ref_cnt
        self._move_hold(block, copy)

    def _move_hold(self, old: KVCacheBlock, new: KVCacheBlock) -> None:
        """Let requests that keep the state `old` for others keep `new` instead."""
        for states in self.held_states.values():
            for i, state in enumerate(states):
                if state is old:
                    states[i] = new
                    self.pools[0].touch([new])
                    self.pools[0].free_blocks([old])

    def invalidate(
        self, pool: BlockPool, lost: Set[int], keep_keys: bool = False
    ) -> None:
        """Drop what needs a lost block of `pool`, given the block IDs. Only this
        needs to find owners, so scan for them once. The other blocks can stay
        cached without a snapshot."""
        layout = self.layout
        broken: dict[Snapshot, None] = {}
        # Lost their attention KV, as did all below them.
        dead: set[Snapshot] = set()
        gids = self.pool_gids[pool]
        num_left = sum(pool.blocks[block_id].cache_ref_cnt for block_id in lost)
        for node in self.nodes.values():
            if not num_left:
                break
            for gid in gids:
                blocks = node.blocks[gid]
                found = [i for i, b in enumerate(blocks) if b.block_id in lost]
                if not found:
                    continue
                num_left -= len(found)
                first, size = node.start[gid], layout.block_sizes[gid]
                end = node.position // size
                # Snapshots below inherit complete blocks only.
                last = max((first + i for i in found if first + i < end), default=-1)
                users = [node]
                if layout.ranges:
                    kept = round_down((first + found[0]) * size, layout.alignment)
                    assert node.parent is not None
                    if kept > node.parent.position:
                        # What comes before the first lost block stays.
                        self._trim(node, kept, keep_keys)
                        users = [self.nodes[key] for key in node.children]
                for user in users:
                    if user in dead:
                        continue
                    if last >= 0 and gid in layout.kv_group_ids:
                        # No request can extend it any more.
                        user.pins = 0
                        dead.add(user)
                    children = map(self.nodes.__getitem__, user.children)
                    users += [c for c in children if c.need[gid] <= last]
                broken.update(dict.fromkeys(users))
        for node in sorted(broken, key=lambda n: n.position, reverse=True):
            self._drop(node, keep_keys, dropped_next=broken)
        # No snapshot held the drafter blocks among them.
        drafts = [pool.blocks[i] for i in lost if pool.blocks[i].cache_ref_cnt]
        self._release({gids[0]: drafts}, keep_keys)

    def clear(self) -> None:
        for node in self.nodes.values():
            node.alive = False
        self.nodes.clear()
        self.roots.clear()
        self.eviction.clear()
        self.idle_drafts.clear()
        self.pending_loads.clear()
        self.loads.clear()
        self.uncomputed.clear()
        self.tips.clear()
        self.resumed.clear()
