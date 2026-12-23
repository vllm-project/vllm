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
from collections.abc import Iterable, Iterator, Mapping, Sequence

from vllm.utils.math_utils import round_down
from vllm.v1.core.block_pool import BlockPool, Released
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    get_block_hash,
    get_group_id,
    make_block_hash_with_group_id,
)
from vllm.v1.core.prefix_cache_eviction import SnapshotLRU, SupersededLRU
from vllm.v1.core.snapshot import CachePartialBlock, Snapshot, SnapshotLayout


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
        pool: BlockPool,
        *,
        eviction: type[SnapshotLRU] = SupersededLRU,
    ) -> None:
        self.layout = layout
        self.pool = pool
        self.sub_block = layout.sub_block
        self.hybrid = layout.hybrid
        self.alignment = layout.alignment
        self.nodes: dict[BlockHash, Snapshot] = {}
        # Eviction can leave this upper bound loose, never too small.
        self.max_position = 0
        self.eviction = eviction()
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
        for key in self.pool.block_keys(block):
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
            node.restore(layout, self.pool.null_block, blocks)
        return tuple(blocks), node, position, extra

    def _match_index(
        self,
        hashes: Sequence[BlockHash],
        limit: int,
        num_request_tokens: int,
        blocks: list[list[KVCacheBlock]],
    ) -> Snapshot | None:
        """Search from the right. Only a long miss needs a KV upper bound."""
        layout = self.layout
        step = self.alignment
        position = round_down(min(limit, self.max_position), step)
        probe_at = position - 64 * step if position > 128 * step else 0
        while position > 0:
            node = self.nodes.get(layout.key(hashes, position))
            if (
                node is not None
                and (not self.hybrid or node.state is not None)
                and (
                    not layout.tail_groups
                    or self.load_draft(hashes, position, num_request_tokens, blocks)
                )
            ):
                return node
            position -= step
            if position and position == probe_at:
                position = round_down(self.prefix_bound(hashes, position), step)
        return None

    def prefix_bound(self, hashes: Sequence[BlockHash], limit: int) -> int:
        """A missing full-attention block rules out all snapshots past it. Prune
        only at an observed miss: positive probes never imply a hit."""
        layout = self.layout
        gid = layout.kv_group_ids[0]
        size = layout.block_sizes[gid]
        lo, hi = 0, limit // size + 1
        probe = 1
        while lo + 1 < hi:
            if self.pool.get_cached_block_for_group(
                layout.key(hashes, probe * size), gid
            ):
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
        tables: Sequence[list[KVCacheBlock]],
        states: Mapping[int, KVCacheBlock] | None = None,
    ) -> tuple[list[KVCacheBlock] | None, int]:
        """Return the window or the next position worth trying. Probe the edge
        that rules out the most windows."""
        layout = self.layout
        out: list[KVCacheBlock] = []
        for gid, group in layout.state_groups.items():
            if gid in layout.pending_group_ids:
                if states is None or (state := states.get(gid)) is None:
                    return None, 0
                out.append(state)
                continue
            start, end = group.get_required_context_block_range(position, position)
            table = tables[gid]
            if end > len(table):
                return None, 0
            bs = layout.block_sizes[gid]
            window = out if len(layout.state_groups) == 1 else []
            for i in range(end - 1, start - 1, -1):
                key = make_block_hash_with_group_id(
                    layout.key(hashes, (i + 1) * bs), gid
                )
                local = table[i]
                block: KVCacheBlock | None = local
                if local.block_hash is None:
                    block = self.held_block(key)
                elif local.block_hash != key:
                    block = None
                if block is None:
                    reach = layout.window_reach[gid]
                    return None, (i + 1) * bs + reach if reach else 0
                window.append(block)
            window.reverse()
            if window is not out:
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
        layout = self.layout
        bs = layout.block_sizes[gid]
        hbs = layout.hash_block_size
        end = position
        for p in range(round_down(position, bs) + bs, limit + 1, bs):
            if not self.pool.get_cached_block_for_group(
                block_hashes[p // hbs - 1], gid
            ):
                break
            end = p
        if not layout.allow_partial_hash_hits:
            return end
        top = min(limit, round_down(end, bs) + bs - hbs)
        for i in range(top // hbs, end // hbs, -1):
            if self.pool.get_cached_block_for_group(block_hashes[i - 1], gid):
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
        layout = self.layout
        draft = {}
        for gid, group in layout.tail_groups.items():
            bs = layout.block_sizes[gid]
            start, end = group.get_required_context_block_range(
                position, num_request_tokens
            )
            window = [self.pool.null_block] * start
            for i in range(start, end):
                key = layout.key(block_hashes, min((i + 1) * bs, position))
                cached = self.pool.get_cached_block_for_group(key, gid)
                if not cached:
                    return False
                window.append(cached)
            draft[gid] = window
        for gid, window in draft.items():
            blocks[gid] = window
        return True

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
        state_blocks: list[KVCacheBlock] | None,
        cache_partial_block: CachePartialBlock | None = None,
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
                self.pool,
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
                self._publish_partial(node, cache_partial_block)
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
                if not node.restore_tails(self.layout, block_tables):
                    return []
                self._publish_partial(node, cache_partial_block)
            node.attach_state(state_blocks)
        node.add_draft_blocks(self.layout, block_tables)
        if not kv_only:
            # KV-only tails never raise the bound for local recovery.
            if position > self.max_position:
                self.max_position = position
            self._move_pin(request_state, node)
        return self._take_released()

    def _publish_partial(
        self, node: Snapshot, cache_partial_block: CachePartialBlock | None
    ) -> None:
        if node.publish_partial_blocks(self.layout, self.pool, cache_partial_block):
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
            self.eviction.finish_turn(
                tip, hit, junction, self.nodes, self.pool.num_gpu_blocks
            )
        return self._take_released()

    def _eviction_candidates(
        self, include_parked: bool = False
    ) -> Iterator[tuple[Snapshot, Iterable[KVCacheBlock]]]:
        """A branch can lose its state, but its children still need its KV."""
        for node in self.eviction.iter_all() if include_parked else self.eviction:
            blocks = node.state if node.children else node.iter_blocks()
            assert blocks is not None
            yield node, blocks

    def _victims(self, num_blocks: int) -> list[Snapshot]:
        """Batch independent victims in order. Reconsider earlier candidates
        as soon as dropping a shared block or a child can make one eligible.
        """
        batch = []
        blocked = []
        for node, blocks in self._eviction_candidates():
            independent = node.parent is None and not node.children
            freed = 0
            for block in blocks:
                if block.ref_cnt:
                    continue
                if block.cache_ref_cnt == 1:
                    freed += 1
                    if not independent or freed >= num_blocks:
                        break
                else:
                    independent = False
            if freed:
                batch.append(node)
                num_blocks -= freed
                if num_blocks <= 0 or not independent:
                    break
            elif node.children and self._child_holds_window(node):
                blocked.append(node)
        for node in blocked:
            self.eviction.park(node)
        if batch:
            return batch

        # Nothing frees a block directly, so every idle block here is shared.
        shared = next(
            (
                node
                for node, blocks in self._eviction_candidates(include_parked=True)
                if any(not block.ref_cnt for block in blocks)
            ),
            None,
        )
        if shared is None:
            return []
        if not self.layout.composable or self.sub_block or not shared.children:
            return [shared]

        # No idle block can be freed directly. Each aligned window holds a
        # block at most once. With k holds, at most k - 1 drops are safe
        # before we must reconsider a newly unique block in policy order.
        limit = len(self.nodes)
        for node, blocks in self._eviction_candidates(include_parked=True):
            holds = min((b.cache_ref_cnt for b in blocks if not b.ref_cnt), default=0)
            if not holds:
                continue
            batch.append(node)
            limit = min(limit, holds - 1)
            # Removing a leaf can also expose its parent.
            if not node.children or len(batch) >= limit:
                break
        return batch

    def _child_holds_window(self, node: Snapshot) -> bool:
        """Whether a child also holds every window block of `node`. Then `node`
        cannot free a block until that child goes or loses its state."""
        # A recurrent state belongs to one snapshot.
        if self.layout.pending_group_ids:
            return False
        children = (self.nodes[key] for key in node.children)
        return any(self._holds_window(child, node) for child in children)

    def _holds_window(self, child: Snapshot, node: Snapshot) -> bool:
        if child.state is None or node.state is None:
            return False
        # Both states list the windows of the same groups in the same order.
        # Comparing slices is much faster than comparing sets of blocks.
        at_child = at_node = 0
        for group in self.layout.state_groups.values():
            window = group.get_required_context_block_range
            start, end = window(node.position, node.position)
            first, last = window(child.position, child.position)
            i, size = at_child + start - first, end - start
            if (
                not first <= start <= end <= last
                or child.state[i : i + size] != node.state[at_node : at_node + size]
            ):
                return False
            at_child += last - first
            at_node += size
        return at_child == len(child.state) and at_node == len(node.state)

    def iter_eviction_candidates(self, limit: int) -> Iterator[KVCacheBlock]:
        """Prefer current victims for lazy offload. Eviction can expose new
        candidates as children disappear or the last shared reference drops.
        """
        # Bound work even when earlier candidates are all active or shared.
        candidates = itertools.islice(
            self._eviction_candidates(include_parked=True), limit
        )
        blocks = itertools.chain.from_iterable(group for _, group in candidates)
        seen = set()
        for block in itertools.islice(blocks, limit):
            if not block.ref_cnt and block.cache_ref_cnt == 1:
                seen.add(block.block_id)
                yield block
        # Shared blocks and pinned paths can still be reclaimed under pressure.
        idle = self.pool.iter_cached_idle_blocks()
        unseen = (block for block in idle if block.block_id not in seen)
        yield from itertools.islice(unseen, limit - len(seen))

    def evict(self, num_blocks: int) -> Released:
        """Choose and evict victims until `num_blocks` blocks are released or
        none is left. The caller returns them to the pool, and calls again if
        that is not enough."""
        while num_blocks > 0:
            victims = self._victims(num_blocks)
            if not victims:
                # The pool trims partial keys of the blocks released so far.
                # That must come before their last holds go.
                if not self._released and not self._trims:
                    self._last_resort(num_blocks)
                break
            for victim in victims:
                if victim.children:
                    num_blocks -= self._drop_state(victim)
                else:
                    num_blocks -= self._remove(victim)
                if num_blocks <= 0:
                    break
        return self._take_released()

    def _last_resort(self, num_blocks: int) -> None:
        """Invalidate snapshots holding the oldest idle blocks."""
        held = (b for b in self.pool.iter_cached_idle_blocks() if b.cache_ref_cnt)
        lost = {}
        for block in itertools.islice(held, num_blocks):
            assert block.block_hash is not None
            lost[block.block_id] = (block, block.block_hash)
        self._invalidate(lost)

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
                    self._trims[block.block_id] = block
            elif not block.ref_cnt:
                released.append(block)
        if released:
            self._released.append(released)
        return len(released)

    def _drop_state(self, node: Snapshot) -> int:
        assert node.state is not None
        state, node.state = node.state, None
        self.eviction.discard(node)
        self._unpark_parent(node)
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
            node, parent = parent, parent.parent
            moved += self._delete(node)
        return moved

    def _delete(self, node: Snapshot) -> int:
        node.alive = False
        del self.nodes[node.key]
        self.eviction.discard(node)
        self._unpark_parent(node)
        return self._reclaim(node.iter_blocks())

    def _unpark_parent(self, node: Snapshot) -> None:
        """`node` no longer holds its window, so its parent may free blocks."""
        if node.parent is not None:
            self.eviction.unpark(node.parent)

    def _replace_block(
        self, group: list[KVCacheBlock], block: KVCacheBlock, copy: KVCacheBlock
    ) -> None:
        """Transfer one direct hold without releasing any other keys."""
        group[group.index(block)] = copy
        copy.cache_ref_cnt += 1
        block.cache_ref_cnt -= 1
        if not block.cache_ref_cnt and not block.ref_cnt:
            self._released.append([block])

    def rehome(self, block: KVCacheBlock, copy: KVCacheBlock) -> None:
        """Move the cache holds to a copy. The request keeps the source."""
        assert block.ref_cnt and block.block_hash is not None
        gid = get_group_id(block.block_hash)
        for key in self.pool.block_keys(block):
            node = self.nodes.get(get_block_hash(key))
            if node is not None:
                group = node.group_blocks(self.layout, gid)
                if group and block in group:
                    self._replace_block(group, block, copy)
        assert block.cache_ref_cnt == 0

    def on_uncached(
        self, lost: Mapping[int, tuple[KVCacheBlock, BlockHashWithGroupId]]
    ) -> Released:
        """Invalidate snapshots after external block losses."""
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
        remaining = sum(block.cache_ref_cnt for block, _ in lost.values())
        for node in self.nodes.values():
            for block in node.iter_blocks():
                if block.block_id not in lost:
                    continue
                _, key = lost[block.block_id]
                gid = get_group_id(key)
                if node.uses_prefix_key(self.layout, gid, block):
                    key = make_block_hash_with_group_id(node.key, gid)
                affected.setdefault((block.block_id, key), []).append(node)
                remaining -= 1
            if not remaining:
                break

        items = list(affected.items())
        if ordered and len(lost) > 1:
            rank = {block_id: i for i, block_id in enumerate(lost)}
            items.sort(key=lambda item: rank[item[0][0]])
        for (block_id, key), nodes in items:
            gid = get_group_id(key)
            block, _ = lost[block_id]
            if not block.cache_ref_cnt:
                continue
            for node in nodes:
                if not node.alive:
                    continue
                group = node.group_blocks(self.layout, gid)
                if group is None or (
                    self.sub_block and node.state is None and block not in group
                ):
                    continue
                if gid in self.layout.tail_groups:
                    group.remove(block)
                    self._reclaim((block,))
                elif gid in self.layout.state_groups:
                    self._drop_state(node)
                else:
                    self._remove(node)

    def clear(self) -> None:
        for node in self.nodes.values():
            node.alive = False
        self.nodes.clear()
        self.max_position = 0
        self.eviction.clear()
        self.reqs.clear()
        self._covered.clear()
