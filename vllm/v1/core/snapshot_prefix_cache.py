# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot prefix caching (`--prefix-caching-mode snapshot`).

A snapshot at position `p` holds the blocks each group's manager needs to
resume at `p`, keyed by the request's block hash at `p`. `SnapshotTree` keeps
them; this module decides what to look up, add and evict.

Invariant: a live node implies that every block of its chain is cached. Every
loss the cache did not choose reaches `invalidate`, which drops what needs the
block.
"""

import itertools
import sys
from bisect import bisect_left
from collections import OrderedDict, defaultdict
from collections.abc import Iterator, Mapping, Sequence, Set

from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    trim_null_head,
)
from vllm.v1.core.snapshot import Snapshot, SnapshotLayout, SnapshotTree
from vllm.v1.request import Request

# `match` compares a prompt with each of them, which takes about 10 us.
_MAX_KNOWN_FORKS = 128

# A running request keeps the state at the end of its prompt if that is worth this
# many times its blocks (see `_is_left_behind`). Chosen by replays: 2 does as well.
# With 4 or more, chats whose clients drop the answers could hit less than block mode.
_MIN_STATE_WORTH = 3


class SnapshotLRU(OrderedDict[Snapshot, int]):
    """The time of the last use of each snapshot, least recent first. Superseded ones
    go to the front. Only the cache edits the tree or releases blocks."""

    def __init__(self) -> None:
        super().__init__()
        self.clock = itertools.count(1)

    def add(self, node: Snapshot) -> None:
        self[node] = next(self.clock)
        self.move_to_end(node)

    def add_first(self, node: Snapshot) -> None:
        # The times follow the order of the queue.
        self[node] = min(next(iter(self.values()), 0), 0) - 1
        self.move_to_end(node, last=False)

    def touch(self, node: Snapshot) -> None:
        # A covered one is not queued, see `SnapshotCache._victims`.
        if node in self or not node.pins:
            self.add(node)

    def finish_turn(self, tip: Snapshot, num_kept: int) -> None:
        """Evict the turn before the last `num_kept` first. The one before this turn
        serves rollbacks, unless a prefill node does."""
        turns = (node for node in tip.chain() if node.prompt_end is not None)
        old = next(itertools.islice(turns, num_kept, None), None)
        if old is not None and old in self and len(old.children) == 1:
            self.add_first(old)


class SnapshotCache(SnapshotTree):
    """Track reusable prefixes independently of request block tables. Pins
    affect eviction order only, not block reference counts."""

    def __init__(self, layout: SnapshotLayout) -> None:
        super().__init__(layout)
        self.root.pins = 1  # It is never evicted.
        self.eviction = SnapshotLRU()
        # The deepest node on each request's path, which the request pins.
        self.tips: dict[Request, Snapshot] = {}
        # How many of the last turns resumed at the end of the prompt of the turn
        # before, and how many behind it, in the answer.
        self.num_turns_from = [0, 0]
        # Blocks that are kept for themselves, by their pool and block ID.
        self.kept: defaultdict[BlockPool, dict[int, Snapshot]] = defaultdict(dict)
        # Requests whose synchronous load can still fail, as the scheduler tracks them.
        # A failure takes their blocks, so others must not come to depend on these.
        self.pending_loads: dict[str, tuple[list[int], ...]] = {}
        # States that running requests keep allocated for others.
        self.held_states: dict[Request, list[KVCacheBlock]] = {}
        # Where prompts part, by the key of the shared prefix. The one used last is
        # at the end. They outlive their snapshots.
        self.forks: OrderedDict[BlockHash, int] = OrderedDict()

    def match(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        """Return block tables, reusable tokens and the extra shared prefix, without
        pinning or refreshing any snapshot."""
        layout = self.layout
        size = layout.hash_block_size
        limit = min(max_cache_hit_length, len(block_hashes) * size)
        end = round_down(self._shared_end(block_hashes, limit), layout.alignment)
        # A known fork can be further on, if its attention KV is gone.
        forks = (
            position
            for key, position in self.forks.items()
            if end < position <= limit and block_hashes[position // size - 1] == key
        )
        shared = max(forks, default=end)
        while node := self._last_snapshot(block_hashes, end):
            position = end = node.position
            blocks = self.restore(node, layout.prefix_group_ids)
            for gid, manager in layout.tail_groups.items():
                (blocks[gid],), length = manager.find_longest_cache_hit(
                    block_hashes,
                    position,
                    [gid],
                    self.pools[gid],
                    manager.block_size,
                    manager.manager_config,
                    layout.alignment,
                    num_request_tokens=num_request_tokens,
                )
                end = min(end, length)
            if end == position:
                return tuple(blocks), position, max(shared - position, 0)
        return tuple([] for _ in layout.block_sizes), 0, shared

    def _shared_end(self, hashes: Sequence[BlockHash], limit: int) -> int:
        """How much of the prefix one full-attention group has cached."""
        layout = self.layout
        gid = layout.kv_group_ids[0]
        size = layout.block_sizes[gid]
        pool = self.pools[gid]

        def missing(end: int) -> bool:
            key = layout.key(hashes, end)
            return pool.get_cached_block(key, [gid]) is None

        end = size * bisect_left(range(size, limit + 1, size), True, key=missing)
        # A block can also be cached up to a boundary inside it.
        last = round_down(min(limit, end + size - 1), layout.alignment)
        tails = range(last, end, -layout.alignment)
        return next((tail for tail in tails if not missing(tail)), end)

    def acquire(
        self, request: Request, num_tokens: int, is_loading: bool, is_sync: bool
    ) -> None:
        """Pin the last snapshot of the hit that the scheduler accepted. With
        `is_loading`, a connector supplies the states."""
        if is_loading and is_sync:
            self.pending_loads[request.request_id] = ()
        layout = self.layout
        node = self._last_snapshot(request.block_hashes, num_tokens)
        if node is not None:
            if not is_loading:
                # Admission counted its states.
                self._hold_shared_states(request, node)
            self._move_pin(request, node)
            children = (self.nodes[key] for key in node.children)
            # At a fork, others are not the next turn of the same conversation.
            if (
                layout.saves_newer_states
                and node.key not in self.forks
                and (
                    node.prompt_end is not None
                    or any(c.prompt_end == node.position for c in children)
                )
            ):
                prompt_end = node.prompt_end
                is_behind = prompt_end is not None and prompt_end < node.position
                self.num_turns_from[is_behind] += 1
                if sum(self.num_turns_from) >= 64:
                    # Follow the traffic.
                    self.num_turns_from = [n // 2 for n in self.num_turns_from]

    def _hold_shared_states(self, request: Request, node: Snapshot) -> None:
        """Keep the states at a fork allocated while the request runs. It keeps the
        attention KV up to there, which others cannot use without them."""
        # A single other user can be the last turn of the same conversation.
        is_fork = len(node.children) + node.pins > 1 or node.key in self.forks
        # A streaming session would keep them while it is paused.
        if not is_fork or request.resumable:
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
        times as much as an idle conversation of the same length. It goes if that
        is less than `_MIN_STATE_WORTH`."""
        layout = self.layout
        if not layout.saves_newer_states:
            return False
        num_states = sum(len(node.blocks[gid]) for gid in layout.state_groups)
        num_blocks = num_states + sum(
            node.position // layout.block_sizes[gid] for gid in layout.kv_group_ids
        )
        here, behind = self.num_turns_from
        return here * num_blocks < _MIN_STATE_WORTH * (here + behind) * num_states

    def _move_pin(self, request: Request, node: Snapshot | None) -> None:
        """Move the request's single pin."""
        old = self.tips.pop(request, None)
        if node is not None:
            self.tips[request] = node
            node.pins += 1
            self.eviction.pop(node, None)
            if self._is_left_behind(node):
                self.eviction.add(node)
        if old is None:
            return
        old.pins -= 1
        if not old.alive or old.pins:
            return
        # If the request left it behind before, it keeps its age.
        if node is None or old not in self.eviction:
            self.eviction.add(old)

    def committed_length(self, request: Request) -> int:
        """How far the request has committed. A lost snapshot still counts."""
        node = self.tips.get(request)
        return node.position if node is not None else 0

    def commit(
        self,
        request: Request,
        position: int,
        tables: Sequence[list[KVCacheBlock]],
        states: Mapping[int, KVCacheBlock] | None,
    ) -> None:
        """Advance this request to the snapshot ending at `position`, if its blocks
        are cached. `states` are those published for it, None to look them up."""
        parent = self.tips.get(request, self.root)
        if not parent.alive:
            # It lost blocks that others computed. Go on with the request's own.
            hashes = request.block_hashes
            parent = self._last_snapshot(hashes, position - 1) or self.root
        layout = self.layout
        key = layout.key(request.block_hashes, position)
        node = self.nodes.get(key)
        if node is None:
            for gid in layout.kv_group_ids if layout.sub_block else ():
                size = layout.block_sizes[gid]
                if position % size:
                    block = tables[gid][position // size]
                    self.pools[gid].cache_partial_block(
                        request, block, position, gid, size
                    )
            new = self._collect(request, position, parent, tables, states)
            if new is None:
                return
            node = new
            is_shared = position <= request.shared_prefix_boundary
            self._add(node, is_shared and request.request_id not in self.pending_loads)
        if position == request.shared_prefix_boundary:
            self._hold_shared_states(request, node)
        self._move_pin(request, node)

    def _collect(
        self,
        request: Request,
        position: int,
        parent: Snapshot,
        tables: Sequence[list[KVCacheBlock]],
        states: Mapping[int, KVCacheBlock] | None,
    ) -> Snapshot | None:
        """Make a snapshot at `position` of the blocks it adds to `parent`: the
        request's own, or a cached copy. None if one is missing."""
        layout = self.layout
        blocks: list[list[KVCacheBlock]] = [[] for _ in layout.block_sizes]
        share = layout.sub_block and request.request_id not in self.pending_loads
        # Up to a fork, `_inherit` moves the others to the new copies instead.
        share_between = position > request.shared_prefix_boundary
        starts = [0] * len(layout.block_sizes)
        need = starts.copy()
        # Windows first: they are the ones that can be missing.
        for gid in (*layout.state_groups, *layout.kv_group_ids):
            size = layout.block_sizes[gid]
            need[gid] = layout.first_needed(gid, position)
            start = starts[gid] = max(need[gid], parent.position // size)
            stop = cdiv(position, size)
            ends = [*range((start + 1) * size, position, size)]
            if start < stop:
                ends.append(position)  # This block can be partial.
            own = tables[gid][start:stop]
            if states and gid in states:
                own = [states[gid]]
            joins = share or (share_between and size < layout.alignment)
            if not joins and [block.block_hash_num_tokens for block in own] == ends:
                blocks[gid] = own  # Mostly, and they can be thousands.
                continue
            for end, block in zip(ends, own, strict=True):
                is_own = block.block_hash_num_tokens == end
                # Prefixes can also differ from where snapshots can be. No snapshot
                # then ends at the shared part, so share its blocks: all of them, or
                # those that end between two snapshots.
                if not is_own or (
                    (share or (share_between and end % layout.alignment))
                    and not block.cache_ref_cnt
                ):
                    key = layout.key(request.block_hashes, end)
                    copies = self.pools[gid].get_cached_block(key, [gid])
                    # A window or state that nothing holds can stem from a failed load.
                    if copies and (
                        copies[0].cache_ref_cnt
                        or (
                            not is_own
                            and (states is None or gid in layout.kv_group_ids)
                        )
                    ):
                        block = copies[0]
                    elif not is_own:
                        return None
                blocks[gid].append(block)
        name = layout.key(request.block_hashes, position)
        return Snapshot(name, parent, position, blocks, starts, need)

    def finish_request(
        self, request: Request, completed_turn: bool = False, is_remote: bool = False
    ) -> None:
        """Drop the request pin. Only completed turns affect retention."""
        tip = self.tips.get(request)
        self._move_pin(request, None)
        self.release_states(request)
        if tip is None or not tip.alive:
            return
        for node in tip.chain():
            if len(node.children) > 1:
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
            # A drafter can lack its window here. Then the turn before serves the hit.
            keep_one = is_remote and not self.layout.tail_groups
            self.eviction.finish_turn(tip, num_kept=1 if keep_one else 2)

    def keep(self, gid: int, blocks: list[KVCacheBlock]) -> None:
        """Hold each cached block for itself. `note_idle` queues it for eviction."""
        pool = self.pools[gid]
        for block in blocks:
            if block.block_hash is not None and block.block_id not in self.kept[pool]:
                table: list[list[KVCacheBlock]] = [[] for _ in self.pools]
                table[gid].append(block)
                pool.hold_for_cache([block])
                node = Snapshot(BlockHash(b""), None, 0, table, [0] * len(table))
                self.kept[pool][block.block_id] = node

    def note_idle(self, pool: BlockPool, blocks: list[KVCacheBlock]) -> None:
        """Requests have used these blocks until now, in this order."""
        if kept := self.kept[pool]:
            for block in blocks:
                if (node := kept.get(block.block_id)) is not None:
                    self.eviction.add(node)

    def make_room(self, pool: BlockPool, num_blocks: int) -> None:
        """Evict snapshots until `pool` can allocate `num_blocks`."""
        victims = self._victims(pool)
        while (short := num_blocks - pool.free_block_queue.num_free_blocks) > 0:
            if (node := next(victims, None)) is not None:
                self._drop(node)
                continue
            # Requests pin the rest. Give up those with the oldest idle blocks.
            idle = pool.cached_idle_queue.iter_blocks_after(None)
            lost = {block.block_id for block in itertools.islice(idle, short)}
            assert lost, "idle blocks out of sync with the cache's holds"
            self.invalidate(pool, lost)
            victims = self._victims(pool)

    def _victims(self, pool: BlockPool) -> Iterator[Snapshot]:
        """The snapshots that free idle blocks of `pool`, in one pass."""
        queue = self.eviction
        num_kept = 0
        # In growing parts: each victim changes the queue, and few of it are needed.
        while part := tuple(itertools.islice(queue, num_kept, 2 * num_kept + 32)):
            for victim in part:
                size, last_use = len(queue), queue[victim]
                if self._is_covered(victim):
                    # It frees nothing before it is queued again.
                    del queue[victim]
                else:
                    # Without it, those above that were used before can free more.
                    for node in victim.chain():
                        if queue.get(node, sys.maxsize) > last_use:
                            break
                        if not self._frees_idle_blocks(node, pool):
                            break
                        yield node
                num_kept += 1 + len(queue) - size

    def _is_covered(self, node: Snapshot) -> bool:
        """Whether the only child needs all that `node` holds, as with a window that
        starts at the same block, or requests use a block kept for itself."""
        if node.parent is None:
            return any(block.ref_cnt for group in node.blocks for block in group)
        if len(node.children) != 1 or self.layout.sub_block:
            return False
        return self.nodes[node.children[0]].need == node.need

    def _drop(self, node: Snapshot) -> None:
        self.eviction.pop(node, None)
        parent = node.parent
        if parent is None:
            for pool, blocks in zip(self.pools, node.blocks):
                for block in blocks:
                    del self.kept[pool][block.block_id]
                pool.release_cache_held(blocks)
            return
        super()._drop(node)
        if not parent.pins and parent not in self.eviction:
            self.eviction.add_first(parent)

    def invalidate(self, pool: BlockPool, lost: Set[int]) -> None:
        """Drop what needs a lost block of `pool`, given the block IDs. The other blocks
        can stay cached without a snapshot."""
        for block_id in lost & self.kept[pool].keys():
            self._drop(self.kept[pool][block_id])
        gids = self.pool_gids[pool]
        # Those below take over a lost block that they need, and go next.
        for node in sorted(self.nodes.values(), key=lambda n: n.position):
            if any(b.block_id in lost for gid in gids for b in node.blocks[gid]):
                self._drop(node)

    def clear(self) -> None:
        self.root.children.clear()
        for entries in (self.nodes, self.tips, self.eviction, self.kept):
            entries.clear()
