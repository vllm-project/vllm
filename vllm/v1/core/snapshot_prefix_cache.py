# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot prefix caching (`--prefix-caching-mode snapshot`).

A snapshot at position `p` holds the blocks each group's manager needs to
resume at `p`, keyed by the request's block hash at `p`. Each node holds one
cache reference per block it adds; children inherit the parent's blocks.

Invariant: a live node implies that every block of its chain is cached. Every
loss the cache did not choose reaches `on_uncached`, which drops the node and
its subtree.
"""

import itertools
from collections.abc import Iterable, Iterator, Mapping, Sequence, Set

from vllm.utils.math_utils import round_down, round_up
from vllm.v1.core.block_pool import BlockPool, Released
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    get_block_hash,
    get_group_id,
    make_block_hash_with_group_id,
    null_head_len,
)
from vllm.v1.core.prefix_cache_eviction import SnapshotLRU, VictimSelector
from vllm.v1.core.snapshot import Snapshot, SnapshotLayout
from vllm.v1.request import Request

# Positions that a lookup tries from the right before it bisects. One bisect costs
# about as much as 30 to 70 tries.
_NUM_NEARBY_POSITIONS = 32


class _ReqState:
    __slots__ = ("current_snapshot", "cut", "committing", "num_hit", "remote_state")

    def __init__(self, num_hit: int = 0) -> None:
        self.current_snapshot: Snapshot | None = None
        self.cut: Snapshot | None = None  # Unpinned prefix available to a later commit.
        self.committing = True  # False once the chain can no longer grow.
        self.num_hit = num_hit
        self.remote_state = False


class SnapshotCache:
    """Track reusable prefixes independently of request block tables. Pins
    affect eviction order only, not block reference counts."""

    # Pinned windows are outside the LRU. Use last_use to remember a
    # concurrent hit until the last unpin, regardless of release order.
    _SHARED_HIT = -1

    def __init__(
        self,
        layout: SnapshotLayout,
        *,
        eviction: type[SnapshotLRU] = SnapshotLRU,
        selector: type[VictimSelector] = VictimSelector,
    ) -> None:
        self.layout = layout
        # Each group's pool. Block IDs are only unique within a pool.
        self.pools: Sequence[BlockPool] = ()
        # The groups that cache blocks of a pool, or None if all do.
        self.pool_gids: dict[BlockPool, Sequence[int] | None] = {}
        self.sub_block = layout.sub_block
        self.hybrid = layout.hybrid
        self.alignment = layout.alignment
        self.nodes: dict[BlockHash, Snapshot] = {}
        # Eviction can leave this upper bound loose, never too small.
        self.max_position = 0
        self.eviction = eviction()
        self.selector = selector(layout, self.nodes)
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
        if gid not in self.layout.kv_group_ids:
            return {} if rekey else {block.block_hash: block.block_hash_num_tokens}
        if rekey and not self.sub_block:
            return {}
        keep = {}
        for key in self.pools[gid].block_keys(block):
            node = self.nodes.get(get_block_hash(key))
            if node is not None and node.blocks[gid] and node.blocks[gid][-1] is block:
                keep[key] = node.position
        if not block.block_hash_num_tokens % self.layout.block_sizes[gid]:
            keep[block.block_hash] = block.block_hash_num_tokens
        return keep

    def match(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], Snapshot | None, int, int]:
        """Return block tables, their snapshot, reusable tokens and the extra
        shared prefix, without pinning or refreshing any snapshot."""
        if num_request_tokens is None:
            num_request_tokens = max_cache_hit_length + 1
        layout = self.layout
        limit = min(max_cache_hit_length, len(block_hashes) * layout.hash_block_size)
        extra = 0
        while True:
            blocks: list[list[KVCacheBlock]] = [[] for _ in layout.block_sizes]
            node = self._match_index(block_hashes, limit, num_request_tokens, blocks)
            position = node.position if node is not None else 0
            if not (
                layout.allow_partial_hash_hits or self.hybrid or layout.tail_groups
            ):
                break
            end = self.extend_hit(block_hashes, layout.kv_group_ids[0], position, limit)
            if not layout.allow_partial_hash_hits:
                extra = round_down(end, layout.scheduler_block_size) - position
                break

            extra = end - position
            # Only the same-step copy-on-write guard needs the common boundary.
            if not self._covered:
                break
            for gid in layout.kv_group_ids[1:]:
                end = self.extend_hit(block_hashes, gid, position, end)
            if not end or layout.key(block_hashes, end) not in self._covered:
                break
            limit = end - 1
        if node is not None:
            node.restore(layout, self.pools, blocks)
        return tuple(blocks), node, position, extra

    def _match_index(
        self,
        hashes: Sequence[BlockHash],
        limit: int,
        num_request_tokens: int,
        blocks: list[list[KVCacheBlock]],
    ) -> Snapshot | None:
        """Search back from the right, where the next turn of a chat resumes.
        After a few misses, skip to the end of the cached attention."""
        layout = self.layout
        step = self.alignment
        gid = layout.kv_group_ids[0]
        size = layout.block_sizes[gid]
        limit = min(limit, self.max_position)
        if limit >= size and not self.pools[gid].get_cached_block_for_group(
            layout.key(hashes, size), gid
        ):
            limit = size - 1
        position = round_down(limit, step)
        bisect_at = position - _NUM_NEARBY_POSITIONS * step
        while position > 0:
            node = self.nodes.get(layout.key(hashes, position))
            if node is not None and (not self.hybrid or node.state is not None):
                missing = 0
                if layout.tail_groups:
                    missing = self.load_draft(
                        hashes, position, num_request_tokens, blocks
                    )
                if not missing:
                    return node
                position = round_up(missing, step)
            position -= step
            if position > 0 and position == bisect_at:
                # A partial block can extend the last full one.
                end = self.cached_end(hashes, gid, size, position) + size - 1
                position = round_down(min(position, end), step)
        return None

    def cached_end(
        self, hashes: Sequence[BlockHash], gid: int, start: int, limit: int
    ) -> int:
        """Return where the cached attention blocks from `start` on end. Most
        runs end right there, so try the next block and then bisect. Eviction
        can leave a gap, and the end can then lie past it. No snapshot does: it
        holds every attention block before it."""
        pool = self.pools[gid]
        size = self.layout.block_sizes[gid]
        per_block = size // self.layout.hash_block_size
        # Block `lo` is cached and block `hi` is not, counting from 1.
        lo, hi = start // size, limit // size + 1
        probe = lo + 1
        while lo + 1 < hi:
            if pool.get_cached_block_for_group(hashes[probe * per_block - 1], gid):
                lo = probe
            else:
                hi = probe
            probe = (lo + hi) // 2
        return lo * size

    def held_block(self, key: BlockHashWithGroupId, gid: int) -> KVCacheBlock | None:
        """The pool's copy of `key` if a snapshot holds it (a block cached by
        a running request alone is its own to commit)."""
        for block in self.pools[gid].cached_copies(key):
            if block.cache_ref_cnt:
                return block
        return None

    def window_at(
        self,
        hashes: Sequence[BlockHash],
        position: int,
        tables: Sequence[list[KVCacheBlock]],
        states: Mapping[int, KVCacheBlock] | None = None,
    ) -> tuple[list[list[KVCacheBlock]] | None, int]:
        """Return the window or the next position worth trying. Probe the edge
        that rules out the most windows."""
        layout = self.layout
        out: list[list[KVCacheBlock]] = []
        for gid, group in layout.state_groups.items():
            if gid in layout.pending_group_ids:
                if states is None or (state := states.get(gid)) is None:
                    return None, 0
                out.append([state])
                continue
            start, end = group.get_required_context_block_range(position, position)
            table = tables[gid]
            if end > len(table):
                return None, 0
            bs = layout.block_sizes[gid]
            window = []
            for i in range(end - 1, start - 1, -1):
                boundary = (i + 1) * bs
                block: KVCacheBlock | None = table[i]
                if block.block_hash_num_tokens != boundary:
                    prefix_hash = layout.key(hashes, boundary)
                    key = make_block_hash_with_group_id(prefix_hash, gid)
                    block = self.held_block(key, gid)
                if block is None:
                    reach = layout.window_reach[gid]
                    return None, boundary + reach if reach else 0
                window.append(block)
            window.reverse()
            out.append(window)
        return out, 0

    def extend_hit(
        self,
        block_hashes: list[BlockHash],
        gid: int,
        position: int,
        limit: int,
    ) -> int:
        """Find a possible fork beyond the hit without replacing its blocks."""
        layout = self.layout
        bs = layout.block_sizes[gid]
        hbs = layout.hash_block_size
        end = max(position, self.cached_end(block_hashes, gid, position, limit))
        if not layout.allow_partial_hash_hits:
            return end
        top = min(limit, round_down(end, bs) + bs - hbs)
        for i in range(top // hbs, end // hbs, -1):
            if self.pools[gid].get_cached_block_for_group(block_hashes[i - 1], gid):
                return i * hbs
        return end

    def load_draft(
        self,
        block_hashes: Sequence[BlockHash],
        position: int,
        num_request_tokens: int,
        blocks: list[list[KVCacheBlock]],
    ) -> int:
        """Load the draft windows of a hit at `position`, or load nothing and
        return where a missing block ends: no hit from there on is possible."""
        layout = self.layout
        draft = {}
        for gid, group in layout.tail_groups.items():
            pool = self.pools[gid]
            bs = layout.block_sizes[gid]
            start, end = group.get_required_context_block_range(
                position, num_request_tokens
            )
            window = [pool.null_block] * start
            for i in range(start, end):
                boundary = min((i + 1) * bs, position)
                key = layout.key(block_hashes, boundary)
                cached = pool.get_cached_block_for_group(key, gid)
                if not cached:
                    return boundary
                window.append(cached)
            draft[gid] = window
        for gid, window in draft.items():
            blocks[gid] = window
        return 0

    def acquire(
        self,
        request_id: str,
        node: Snapshot | None,
        num_local_tokens: int,
        *,
        remote_prefix: Sequence[BlockHash] | None = None,
    ) -> None:
        """Only the hit accepted by the scheduler gets a pin."""
        if request_id in self.reqs:
            return
        rs = self.reqs[request_id] = _ReqState(num_local_tokens)
        rs.remote_state = (
            remote_prefix is not None
            and len(self.layout.pending_group_ids) == len(self.layout.state_groups)
            and not self.layout.tail_groups
        )
        # A transfer can reuse more KV than the last local recovery point.
        if rs.remote_state and num_local_tokens and remote_prefix is not None:
            rs.cut = self.nodes.get(self.layout.key(remote_prefix, num_local_tokens))
        if node is None or not node.alive:
            return
        if node.position > num_local_tokens:
            rs.cut = node
            while node is not None and node.position > num_local_tokens:
                node = node.parent
        if node is not None and node.alive:
            if node.pins and self.layout.bounded_windows:
                node.last_use = self._SHARED_HIT
            self._move_pin(rs, node)

    def uses_remote_state(self, request_id: str) -> bool:
        rs = self.reqs.get(request_id)
        return rs is not None and rs.remote_state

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
            self.eviction.add(old)
        elif old.last_use == self._SHARED_HIT:
            # An invalidated window with live children stays out of the LRU.
            old.last_use = 0

    def committed_length(self, request_id: str, *, resumable_only: bool = False) -> int:
        """A lost checkpoint still marks progress, but cannot count as a hit."""
        rs = self.reqs.get(request_id)
        node = rs.current_snapshot if rs is not None else None
        if node is None:
            return 0
        if resumable_only and (not node.alive or (self.hybrid and node.state is None)):
            return 0
        return node.position

    def commit(
        self,
        request_id: str,
        *,
        prefix_hash: BlockHash,
        position: int,
        block_tables: Sequence[list[KVCacheBlock]],
        state_blocks: list[list[KVCacheBlock]] | None,
        request: Request | None = None,
    ) -> Released:
        """Advance this request to the snapshot ending at `position`. A KV-only
        tail does not advance the pin."""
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
            # A shortened hit or a connector's KV prefix can supply the parent.
            cut = request_state.cut
            start = parent.position if parent is not None else 0
            if cut is not None and cut.alive and start < cut.position < position:
                parent = cut
            node = Snapshot.from_block_tables(
                self.layout,
                self.pools,
                parent,
                prefix_hash,
                position,
                block_tables,
                state_blocks,
                request_state.num_hit,
            )
            if node is None:
                request_state.committing = False
                return []
            if self.sub_block and self.hybrid:
                self._publish_partial(node, request)
            self._insert_snapshot(node)
            if kv_only:
                self.eviction.add(node)
        elif kv_only:
            if request_state.remote_state and node.is_kv_only_leaf():
                self.eviction.discard(node)
                self.eviction.add(node)
            return []
        elif state_blocks is not None and node.state is None:
            if self.sub_block and self.layout.pending_group_ids:
                tails = node.restore_tails(self.layout, block_tables)
                if tails is None:
                    return []
                # Before the holds: a held block that loses its old key would
                # take this node with it.
                self._publish_partial(node, request)
                for block in tails:
                    block.cache_ref_cnt += 1
            node.attach_state(state_blocks)
        node.add_draft_blocks(self.layout, block_tables)
        if not kv_only:
            # KV-only tails never raise the bound for local recovery.
            if position > self.max_position:
                self.max_position = position
            self._move_pin(request_state, node)
        return self._take_released()

    def _publish_partial(self, node: Snapshot, request: Request | None) -> None:
        if node.publish_partial_blocks(self.layout, self.pools, request):
            self._covered.add(node.key)

    def new_step_starts(self) -> None:
        self._covered.clear()

    def _insert_snapshot(self, node: Snapshot) -> None:
        node.retain(self.layout)
        parent = node.parent
        if self.hybrid and parent is not None and parent.is_kv_only_leaf():
            # Transfer the previous turn's holds instead of retaining them twice.
            self.eviction.discard(parent)
            del self.nodes[parent.key]
            if parent.parent is not None:
                parent.parent.children.remove(parent.key)
            node.absorb_parent(self.layout)
        self.nodes[node.key] = node
        if node.parent is not None:
            node.parent.children.append(node.key)

    def finish_request(
        self,
        request_id: str,
        *,
        completed_turn_hashes: Sequence[BlockHash] | None = None,
        shared_prefix_boundary: int = 0,
        sparse_prompt_end: int = 0,
    ) -> Released:
        """Drop the request pin. Only completed turns affect retention."""
        rs = self.reqs.pop(request_id, None)
        if rs is None:
            return []
        tip = rs.current_snapshot
        if not self.hybrid and tip is not None and tip.alive:
            self.eviction.refresh_chain(tip)
        last_use = tip.last_use if tip is not None else 0
        self._move_pin(rs, None)
        # An exact replay reads the parent, then republishes the tip.
        if (
            tip is not None
            and tip.position == sparse_prompt_end
            and last_use != self._SHARED_HIT
            and (
                (not last_use and not rs.num_hit)
                or rs.num_hit == tip.position - self.alignment
            )
        ):
            self.eviction.prefer_replay(tip, self.alignment)
        if completed_turn_hashes is not None:
            hashes = completed_turn_hashes
            hit = self.layout.key(hashes, rs.num_hit) if rs.num_hit else None
            fork = round_down(shared_prefix_boundary, self.alignment)
            junction = None
            if 0 < fork <= len(hashes) * self.layout.hash_block_size:
                junction = self.layout.key(hashes, fork)
            max_tips = self.pools[self.layout.pending_group_ids[0]].num_gpu_blocks
            self.eviction.finish_turn(tip, hit, junction, self.nodes, max_tips)
        return self._take_released()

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
            stop = min(full, len(blocks))
            if first < stop:
                pool.emit_cached_block_events(
                    request, stop - first, size, gid, start_block=first
                )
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
        """Offer up to `limit` idle blocks of `pool` for lazy offload, close to the
        order in which eviction releases them."""
        holds: dict[int, int] = {}
        # Bound work even when the next candidates are all active or shared. Windows
        # that many snapshots share can use it up; idle blocks then fill the rest.
        next_holds = self._next_holds(limit, self.pool_gids[pool])
        for block in itertools.islice(next_holds, 4 * limit):
            if block.ref_cnt:
                continue
            left = holds.get(block.block_id, block.cache_ref_cnt) - 1
            holds[block.block_id] = left
            if not left:
                yield block
                limit -= 1
                if not limit:
                    return
        # Shared blocks and pinned paths can still be reclaimed under pressure.
        idle = pool.iter_cached_idle_blocks()
        rest = (block for block in idle if holds.get(block.block_id) != 0)
        yield from itertools.islice(rest, limit)

    def _next_holds(
        self, limit: int, gids: Sequence[int] | None
    ) -> Iterator[KVCacheBlock]:
        """The holds that evicting each candidate drops, then those of the ancestors
        it leaves without children. Each goes from its end, as the pool reuses them.
        With `gids`, only the holds of those groups."""
        if gids is None:
            gids = self.layout.cacheable_group_ids
        state_ids = [i for i, gid in enumerate(self.layout.state_groups) if gid in gids]
        lru = self.eviction.lru
        passed = set()
        lost_children: dict[Snapshot, int] = {}
        for node in itertools.islice(self.eviction, limit):
            passed.add(node)
            state = node.state
            childless = lost_children.get(node, 0) == len(node.children)
            while True:
                if state:
                    for i in reversed(state_ids):
                        yield from reversed(state[i])
                if not childless:
                    break
                for gid in reversed(gids):
                    yield from reversed(node.blocks[gid])
                parent = node.parent
                if parent is None or parent.pins:
                    break
                num_children = len(parent.children)
                if num_children > 1 or parent in lru:
                    lost = lost_children[parent] = lost_children.get(parent, 0) + 1
                    if lost < num_children or (parent in lru and parent not in passed):
                        break
                node = parent
                state = None if node in passed else node.state

    def evict(self, num_blocks: int, pool: BlockPool) -> Released:
        """Choose and evict victims that free blocks of `pool`, until
        `num_blocks` blocks are released or none is left. The caller returns
        them to their pools, and calls again if that is not enough, as blocks
        of other pools count, too."""
        gids = self.pool_gids[pool]
        while num_blocks > 0:
            victims = self.selector.select(self.eviction, gids)
            for victim in victims:
                if victim.children:
                    num_blocks -= self._drop_state(victim)
                else:
                    num_blocks -= self._remove(victim)
                if num_blocks <= 0:
                    break
            if not victims:
                # The pool trims partial keys of the blocks released so far.
                # That must come before their last holds go.
                if not self._released and not self._trims:
                    self._last_resort(num_blocks, pool)
                break
        return self._take_released()

    def _last_resort(self, num_blocks: int, pool: BlockPool) -> None:
        """Invalidate snapshots holding the oldest idle blocks."""
        held = (b for b in pool.iter_cached_idle_blocks() if b.cache_ref_cnt)
        self._invalidate({b.block_id for b in itertools.islice(held, num_blocks)}, pool)

    def _take_released(self) -> Released:
        released, self._released = self._released, []
        if self._trims:
            shared = [b for b in self._trims.values() if b.cache_ref_cnt]
            if shared:
                released.append(shared)
            self._trims.clear()
        return released

    def _reclaim(self, blocks: Iterable[KVCacheBlock]) -> int:
        """Leave active blocks to the request that still owns them."""
        released = []
        for block in blocks:
            assert block.cache_ref_cnt > 0
            block.cache_ref_cnt -= 1
            if block.cache_ref_cnt:
                if self.sub_block:
                    self._trims[id(block)] = block
            elif not block.ref_cnt:
                released.append(block)
        if released:
            self._released.append(released)
        return len(released)

    def _drop_state(self, node: Snapshot) -> int:
        assert node.state is not None
        state, node.state = node.state, None
        self.eviction.discard(node)
        node.covered = False
        self._uncover_neighbors(node)
        moved = self._reclaim(
            itertools.chain.from_iterable(map(reversed, reversed(state)))
        )
        if not node.children and not node.pins:
            moved += self._remove(node)
        else:
            for gid in self.layout.partial_kv_groups(node.position):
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
            node, parent = parent, parent.parent
            moved += self._delete(node)
        return moved

    def _delete(self, node: Snapshot) -> int:
        node.alive = False
        del self.nodes[node.key]
        self.eviction.discard(node)
        self._uncover_neighbors(node)
        return self._reclaim(node.iter_blocks())

    def _uncover_neighbors(self, node: Snapshot) -> None:
        """`node` no longer holds its window, so its neighbors may free blocks."""
        children = [self.nodes[key] for key in node.children]
        for other in (node.parent, *children):
            if other is not None and other.alive and other.covered:
                other.covered = False
                self.eviction.restore_order(other)

    def rehome(self, block: KVCacheBlock, copy: KVCacheBlock) -> None:
        """Move the cache holds to a copy. The request keeps the source."""
        assert block.ref_cnt and block.block_hash is not None
        gid = get_group_id(block.block_hash)
        for key in self.pools[gid].block_keys(block):
            node = self.nodes.get(get_block_hash(key))
            group = node.group_blocks(self.layout, gid) if node is not None else None
            if group and block in group:
                group[group.index(block)] = copy
                copy.cache_ref_cnt += 1
                block.cache_ref_cnt -= 1
        assert block.cache_ref_cnt == 0

    def on_uncached(self, lost: Set[int], pool: BlockPool) -> Released:
        """Invalidate snapshots after external losses of these block IDs of `pool`."""
        self._invalidate(lost, pool)
        return self._take_released()

    def _invalidate(self, lost: Set[int], pool: BlockPool) -> None:
        """Drop what needs a lost block. Only this needs to find owners, so scan
        for them once."""

        def lose(blocks: Iterable[KVCacheBlock]) -> list[KVCacheBlock]:
            return [
                b for b in blocks if b.block_id in lost and pool.blocks[b.block_id] is b
            ]

        layout = self.layout
        for node in tuple(self.nodes.values()):
            if not node.alive or not lose(node.iter_blocks()):
                continue
            for gid in layout.tail_groups:
                for block in lose(node.blocks[gid]):
                    node.blocks[gid].remove(block)
                    self._reclaim((block,))
            # The state goes with its own partial KV, which no child needs.
            if any(map(lose, node.state or ())):
                self._drop_state(node)
            if node.alive and any(lose(node.blocks[g]) for g in layout.kv_group_ids):
                self._remove(node)

    def clear(self) -> None:
        for node in self.nodes.values():
            node.alive = False
        self.nodes.clear()
        self.max_position = 0
        self.eviction.clear()
        self.reqs.clear()
        self._covered.clear()
