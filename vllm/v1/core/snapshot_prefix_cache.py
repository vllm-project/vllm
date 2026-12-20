# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot prefix caching (`--prefix-caching-mode snapshot`).

A snapshot at position `p` holds the blocks each group's manager needs to
resume at `p`, keyed by the request's block hash at `p`. Each node holds one
cache reference per block it adds; children inherit the parent's blocks.

Invariant: a live node implies that every block of its chain is cached. Every
loss the cache did not choose reaches `on_uncached`, which repairs the node
from another cached copy or drops it and its subtree.
"""

import itertools
from collections import OrderedDict
from collections.abc import (
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)

from vllm.utils.math_utils import round_down
from vllm.v1.core.block_pool import Released
from vllm.v1.core.kv_cache_manager import SnapshotHit
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    get_block_hash,
    get_group_id,
    make_block_hash_with_group_id,
)
from vllm.v1.core.single_type_kv_cache_manager import supersede_tip
from vllm.v1.core.snapshot import CachePartialBlock, Snapshot, SnapshotLayout


class SnapshotLRU:
    """Order unpinned snapshots. Only the cache edits the tree or releases blocks."""

    def __init__(self) -> None:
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

    def discard(self, node: Snapshot) -> None:
        self.lru.pop(node, None)
        self.deprioritized.pop(node, None)

    def add(self, node: Snapshot, *, accessed: bool = True) -> None:
        if not accessed:
            self._restore_order(node)
            return
        self.clock += 1
        node.last_use = self.clock
        self.lru[node] = None

    def refresh_chain(self, tip: Snapshot) -> None:
        for node in tip.chain():
            self.clock += 1
            node.last_use = self.clock

    def _deprioritize(self, node: Snapshot) -> None:
        self.discard(node)
        self.deprioritized[node] = None

    def _restore_order(self, node: Snapshot) -> None:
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

    def finish_turn(
        self,
        tip: Snapshot | None,
        hit: BlockHash | None,
        junction: BlockHash | None,
        nodes: Mapping[BlockHash, Snapshot],
        max_entries: int,
    ) -> None:
        """Keep the previous turn for rollback and age superseded checkpoints."""
        tips = self.tips
        if junction is not None:
            tips.pop(junction, None)
        if tip is None or tip.key in (hit, junction):
            return
        if (
            (prev := supersede_tip(tips, hit, tip.key)) is not None
            and (node := nodes.get(prev)) is not None
            and not node.pins
            and (node.state is not None or not node.children)
        ):
            self._deprioritize(node)

        if len(tips) > max_entries:
            self.tips = {
                k: v
                for k, v in tips.items()
                if (entry := nodes.get(k)) is not None and entry.state is not None
            }

    def candidates(self) -> Iterator[tuple[Snapshot, Iterable[KVCacheBlock]]]:
        """A branch can lose its state, but its children still need its KV."""
        for node in itertools.chain(self.deprioritized, self.lru):
            blocks = node.state if node.children else node.iter_blocks()
            assert blocks is not None
            yield node, blocks

    def victims(self, num_blocks: int) -> list[Snapshot]:
        """Batch independent victims in order. Reconsider earlier candidates
        as soon as dropping a shared block or a child can make one eligible.
        """
        batch = []
        shared = None
        for node, blocks in self.candidates():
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
                    if shared is None:
                        shared = node
            if freed:
                batch.append(node)
                num_blocks -= freed
                if num_blocks <= 0 or not independent:
                    break
        if not batch and shared is not None:
            batch.append(shared)
        return batch


class _ReqState:
    __slots__ = ("current_snapshot", "cut", "committing", "num_hit")

    def __init__(self, num_hit: int = 0) -> None:
        self.current_snapshot: Snapshot | None = None
        self.cut: Snapshot | None = None  # Unpinned remainder of a shortened hit.
        self.committing = True  # False once the chain can no longer grow.
        self.num_hit = num_hit


class SnapshotCache:
    """Track reusable prefixes independently of request block tables. Pins
    affect eviction order only, not block reference counts."""

    def __init__(self, layout: SnapshotLayout) -> None:
        self.layout = layout
        self.pool = layout.pool
        self.sub_block = layout.sub_block
        self.hybrid = layout.hybrid
        self.alignment = layout.alignment
        self.nodes: dict[BlockHash, Snapshot] = {}
        # Eviction can leave this upper bound loose, never too small.
        self.max_position = 0
        self.window_version = 0
        self.eviction = SnapshotLRU()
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
    ) -> SnapshotHit:
        """Return block tables, reusable tokens and the extra shared prefix,
        without pinning or refreshing any snapshot."""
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
            node = self._match_index(block_hashes, limit, num_request_tokens, blocks)
            position = node.position if node is not None else 0
            if not layout.allow_partial_hash_hits:
                break
            end = limit
            for gid in layout.kv_group_ids:
                end = layout.extend_hit(block_hashes, gid, position, end)
                if gid == layout.kv_group_ids[0]:
                    extra = end - position
            if (
                not self._covered
                or not end
                or layout.key(block_hashes, end) not in self._covered
            ):
                break
            limit = end - 1
            blocks = [[] for _ in layout.block_sizes]
        if not layout.allow_partial_hash_hits and (self.hybrid or layout.tail_groups):
            end = layout.extend_hit(
                block_hashes, layout.kv_group_ids[0], position, limit
            )
            if layout.composable and end >= position + self.alignment:
                composed = self._compose(
                    block_hashes, node, end, num_request_tokens, blocks
                )
                if composed is not None:
                    node, position = composed, composed.position
            extra = round_down(end, layout.scheduler_block_size) - position
        if node is not None:
            node.restore(layout, blocks)
        return SnapshotHit(tuple(blocks), node, position, extra, composed is not None)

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
                    or layout.load_draft(hashes, position, num_request_tokens, blocks)
                )
            ):
                return node
            position -= step
            if position and position == probe_at:
                position = round_down(layout.prefix_bound(hashes, position), step)
        return None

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
        delta: list[list[KVCacheBlock]] = []
        while q > lo:
            window, earlier = self.layout.window_at(block_hashes, q)
            if window is None:
                q = round_down(earlier, g)
                continue
            # Only a complete window needs KV. A shorter candidate can
            # reuse the prefix already collected for a longer one.
            if not delta:
                delta = [[] for _ in self.layout.block_sizes]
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

    def acquire(
        self, request_id: str, hit: SnapshotHit | None, num_local_tokens: int
    ) -> None:
        """Only the hit accepted by the scheduler gets a pin."""
        if request_id in self.reqs:
            return
        rs = self.reqs[request_id] = _ReqState(num_local_tokens)
        if hit is None:
            return
        node = hit.snapshot
        if node is None or not node.alive:
            return
        if node.position > num_local_tokens:
            if not hit.composed:
                rs.cut = node
            while node is not None and node.position > num_local_tokens:
                node = node.parent
        elif hit.composed:
            # The probe borrowed the window. Do not resurrect a lost hold.
            if (node.parent is not None and not node.parent.alive) or any(
                not block.cache_ref_cnt for block in node.iter_blocks()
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
            self.eviction.add(old)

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
            # A shortened local hit can still supply KV to a deeper snapshot.
            cut = request_state.cut
            start = parent.position if parent is not None else 0
            if cut is not None and cut.alive and start < cut.position < position:
                parent = cut
            node = Snapshot.from_block_tables(
                self.layout,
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
            return []
        elif state_blocks is not None and node.state is None:
            if self.sub_block and self.layout.pending_group_ids:
                if not node.restore_tails(self.layout, block_tables):
                    return []
                self._publish_partial(node, cache_partial_block)
            node.attach_state(state_blocks)
            if self.layout.composable:
                self.window_version += 1
        node.add_draft_blocks(self.layout, block_tables)
        if not kv_only:
            self._move_pin(request_state, node)
        return self._take_released()

    def _publish_partial(
        self, node: Snapshot, cache_partial_block: CachePartialBlock | None
    ) -> None:
        if node.publish_partial_blocks(self.layout, cache_partial_block):
            self._covered.add(node.key)

    def new_step_starts(self) -> None:
        self._covered.clear()

    def _insert_snapshot(self, node: Snapshot) -> None:
        node.retain(self.layout)
        self.nodes[node.key] = node
        if self.layout.composable:
            self.window_version += 1
        if node.position > self.max_position:
            self.max_position = node.position
        if node.parent is not None:
            node.parent.children.append(node.key)

    def finish_request(
        self,
        request_id: str,
        *,
        end_turn: bool = False,
        hit: BlockHash | None = None,
        junction: BlockHash | None = None,
    ) -> Released:
        """Drop the request pin. Only completed turns affect retention."""
        rs = self.reqs.pop(request_id, None)
        if rs is None:
            return []
        tip = rs.current_snapshot
        if not self.hybrid and tip is not None and tip.alive:
            self.eviction.refresh_chain(tip)
        self._move_pin(rs, None)
        if end_turn:
            self.eviction.finish_turn(
                tip, hit, junction, self.nodes, self.pool.num_gpu_blocks
            )
        return self._take_released()

    def iter_eviction_candidates(self, limit: int) -> Iterator[KVCacheBlock]:
        """Prefer current victims for lazy offload. Eviction can expose new
        candidates as children disappear or the last shared reference drops.
        """
        # Bound work even when earlier candidates are all active or shared.
        candidates = itertools.islice(self.eviction.candidates(), limit)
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
        """Release enough idle blocks to cover the pool's shortfall."""
        while num_blocks > 0:
            victims = self.eviction.victims(num_blocks)
            if not victims:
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
        """Release the `num_blocks` held blocks that went idle first, as if a
        connector evicted them: their holders move to another cached copy or
        are dropped."""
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
                self.eviction.add(parent, accessed=False)
                break
            node, parent = parent, parent.parent
            moved += self._delete(node)
        return moved

    def _delete(self, node: Snapshot) -> int:
        node.alive = False
        del self.nodes[node.key]
        self.eviction.discard(node)
        return self._reclaim(node.iter_blocks())

    def _replace_block(
        self, group: list[KVCacheBlock], block: KVCacheBlock, copy: KVCacheBlock
    ) -> None:
        """Transfer one direct hold without releasing any other keys."""
        group[group.index(block)] = copy
        copy.cache_ref_cnt += 1
        block.cache_ref_cnt -= 1
        if not block.cache_ref_cnt:
            self._released.append([block])

    def rehome(self, block: KVCacheBlock, copy: KVCacheBlock) -> Released:
        """A partial copy moves every key of one physical block together."""
        assert block.block_hash is not None
        gid = get_group_id(block.block_hash)
        for key in self.pool.block_keys(block):
            node = self.nodes.get(get_block_hash(key))
            if node is not None:
                group = node.group_blocks(self.layout, gid)
                if group and block in group:
                    self._replace_block(group, block, copy)
        assert block.cache_ref_cnt == 0
        return self._take_released()

    def on_uncached(
        self, lost: Mapping[int, tuple[KVCacheBlock, BlockHashWithGroupId]]
    ) -> Released:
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
        if ordered:
            rank = {block_id: i for i, block_id in enumerate(lost)}
            items.sort(key=lambda item: rank[item[0][0]])
        for (block_id, key), nodes in items:
            gid = get_group_id(key)
            block, _ = lost[block_id]
            if not block.cache_ref_cnt:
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
            for node in nodes:
                if not node.alive:
                    continue
                group = node.group_blocks(self.layout, gid)
                if group is None or (
                    self.sub_block and node.state is None and block not in group
                ):
                    continue
                if copy is not None:
                    self._replace_block(group, block, copy)
                elif gid in self.layout.tail_groups:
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
