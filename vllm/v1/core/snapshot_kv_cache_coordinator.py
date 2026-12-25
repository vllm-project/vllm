# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Publish recovery points as requests compute, load and release KV."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from itertools import chain

from vllm.utils.math_utils import round_down
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_utils import KVCacheBlock, trim_null_head
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    SnapshotStorage,
)
from vllm.v1.core.snapshot import SnapshotLayout
from vllm.v1.core.snapshot_prefix_cache import SnapshotCache
from vllm.v1.kv_cache_interface import KVCacheGroup, PrefixLookupGroup
from vllm.v1.request import Request, RequestStatus


def snapshot_storage(group: KVCacheGroup) -> SnapshotStorage | None:
    """A derived manager may have different retention or allocation rules."""
    cls = group.manager_cls
    return cls.snapshot_storage if "snapshot_storage" in vars(cls) else None


def snapshot_layout_error(groups: Sequence[KVCacheGroup]) -> str | None:
    """Check compatibility before constructing a pool or any group manager."""
    can_resume, kinds = False, set()
    for group in groups:
        if not group.prefix_cacheable:
            continue
        storage = snapshot_storage(group)
        if storage is None:
            return f"{group.manager_cls.__name__} groups"
        kinds.add(storage)
        # A position between two chunks needs no blocks, so its snapshot would
        # hold none and never be evicted.
        can_resume |= storage != "tail" and not issubclass(
            group.manager_cls, ChunkedLocalAttentionManager
        )
    if not can_resume:
        return "models without full-attention, sliding-window or Mamba layers"
    if any(group.host_resident for group in groups):
        if "checkpoint" not in kinds:
            return "HiSparse on models without recurrent layers"
        if len(kinds) > 2:
            return "HiSparse with sliding-window or drafter groups"
    return None


class SnapshotKVCacheCoordinator(HybridKVCacheCoordinator):
    """Prefix caching by snapshot: one cache over every prefix-cacheable
    group, classified by `snapshot_storage`."""

    def verify_and_split_kv_cache_groups(self) -> None:
        super().verify_and_split_kv_cache_groups()
        # Per request and position, the states that its managers published.
        self._checkpoints: dict[str, dict[int, dict[int, KVCacheBlock]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        config = self.kv_cache_config
        groups: dict[SnapshotStorage | None, dict[int, PrefixLookupGroup]]
        groups = defaultdict(dict)
        for gid, group in enumerate(config.kv_cache_groups):
            if group.prefix_cacheable:
                manager = self.single_type_managers[gid]
                manager.on_checkpoint = self._record_checkpoint
                groups[snapshot_storage(group)][gid] = PrefixLookupGroup(
                    group.manager_config, manager.block_size, [gid]
                )
        alignment = self._cache_hit_alignment_tokens
        assert config.cache_hit_alignment_tokens in (None, alignment)
        self.layout = SnapshotLayout(
            self.hash_block_size, alignment, self.group_block_sizes, groups
        )
        # Attention groups with blocks larger than the hash block can cache the
        # partial block at the end of a prompt at any step.
        self._prompts_end_in_blocks = any(
            self.group_block_sizes[gid] > self.hash_block_size
            for gid in self.layout.kv_group_ids
        )
        self.snapshot_cache = SnapshotCache(self.layout)
        self.connect_pools()

    def connect_pools(self) -> None:
        """Cache the blocks of every group's pool. Call again if a group changes
        pools, before anything is cached."""
        assert not self.snapshot_cache.nodes
        pools = [manager.block_pool for manager in self.single_type_managers]
        cache = self.snapshot_cache
        cache.pools, cache.pool_gids = pools, {}
        for gid in self.layout.cacheable_group_ids:
            pool = pools[gid]
            pool.prefix_cache = cache
            pool.make_room = self._make_room
            cache.pool_gids.setdefault(pool, []).append(gid)
            # LMCache's lazy offload follows the links of the free queue to find the
            # blocks to store. Lead them on to the idle blocks that the cache holds.
            # TODO: drop once lmcache uses `KVCacheManager.iter_free_block_hashes`.
            tail = pool.free_block_queue.fake_free_list_tail
            tail.next_free_block = pool.cached_idle_queue.fake_free_list_head

    def _make_room(self, pool: BlockPool, num_blocks: int) -> None:
        """The pool knows when it has enough, the cache what to evict."""
        while (short := pool.num_missing_blocks(num_blocks)) > 0:
            self.snapshot_cache.evict(pool, short)

    def reset_prefix_cache(self) -> bool:
        """Snapshots span pools, so reset either all of them or none."""
        for pool in self.snapshot_cache.pools:
            if pool.get_num_free_blocks() != pool.num_gpu_blocks - 1:
                return pool.reset_prefix_cache()  # Fails and logs why.
        return super().reset_prefix_cache()

    def _record_checkpoint(
        self, request_id: str, gid: int, position: int, block: KVCacheBlock
    ) -> None:
        """Stage the manager's own state until all groups finish caching."""
        if position % self.layout.alignment == 0 and not block.cache_ref_cnt:
            self._checkpoints[request_id][position][gid] = block

    def _num_cached_tokens(self, request_id: str) -> int:
        """The prefix that the request has cached so far: its attention, or its
        windows without any."""
        return min(
            self.single_type_managers[gid].num_cached_block.get(request_id, 0)
            * self.group_block_sizes[gid]
            for gid in self.layout.kv_group_ids or self.layout.state_groups
        )

    def _commit_snapshots(self, request: Request, start: int | None = None) -> None:
        """Commit complete recovery points from a load, prefill or decode after
        `start`, or what is left when the request ends."""
        cache = self.snapshot_cache
        rid = request.request_id
        step = self.layout.alignment
        if self.layout.ranges:
            end = round_down(self._num_cached_tokens(rid), step)
            cache.commit_range(request, end, self.get_blocks(rid), start)
            return
        checkpoints = self._checkpoints.pop(rid, {})
        start = max(cache.committed_length(request), round_down(start or 0, step))
        positions: Iterable[int] = sorted(checkpoints)
        if not self.layout.pending_group_ids:
            end = self._num_cached_tokens(rid)
            positions = range(start + step, end + 1, step)
        tables = self.get_blocks(rid)
        next_position = start + step
        for position in positions:
            if position >= next_position:
                states = checkpoints.get(position)
                next_position = cache.commit(request, position, tables, states)

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        rid = request.request_id
        if request in self.snapshot_cache.uncomputed:
            self.snapshot_cache.hold_own_blocks(request, request.num_processed_tokens)
        start = 0
        if not self.layout.pending_group_ids:
            # In most steps, no block has filled. All these groups cache alike.
            gid = self.layout.prefix_group_ids[0]
            num_cached = self.single_type_managers[gid].num_cached_block.get(rid, 0)
            num_cacheable = self.get_num_cacheable_tokens(num_computed_tokens)
            if num_cached * self.group_block_sizes[gid] >= num_cacheable:
                return
            # The windows up to here have been tried.
            start = self._num_cached_tokens(rid)
        elif (
            not self._prompts_end_in_blocks
            and request.num_computed_tokens >= request.num_prompt_tokens
            and rid not in self._checkpoints
        ):
            # In most decode steps, no block has filled.
            managers = self.single_type_managers
            if all(
                managers[gid].num_cached_block.get(rid, 0)
                >= num_computed_tokens // managers[gid].block_size
                for gid in self.layout.cacheable_group_ids
            ):
                return
        fork = 0
        if 0 < len(self.layout.pending_group_ids) < len(self.layout.state_groups):
            fork = request.shared_prefix_boundary
        is_before = fork and self._num_cached_tokens(rid) < fork
        super().cache_blocks(request, num_computed_tokens)
        if is_before and self._num_cached_tokens(rid) >= fork:
            self._commit_shared_prefix(request)
        if not self.layout.pending_group_ids or rid in self._checkpoints:
            self._commit_snapshots(request, start)

    def _commit_shared_prefix(self, request: Request) -> None:
        """The request has computed or loaded its prefix again up to where others
        part from it. A state that they left there can lack only its window, which
        is back now, so look for both among the blocks of all requests."""
        cache = self.snapshot_cache
        rid = request.request_id
        length = round_down(request.shared_prefix_boundary, self.layout.alignment)
        if length in self._checkpoints.get(rid, ()):
            return
        tables = list(self.get_blocks(rid))
        groups = [
            g
            for g in self.attention_groups
            if g.group_ids[0] in self.layout.state_groups
        ]
        end = None
        while length != end:
            end = length
            for config, block_size, gids in groups:
                manager = self.single_type_managers[gids[0]]
                found, length = config.manager_cls.find_longest_cache_hit(
                    block_hashes=request.block_hashes,
                    max_length=length,
                    kv_cache_group_ids=gids,
                    block_pool=manager.block_pool,
                    block_size=block_size,
                    manager_config=config,
                    alignment_tokens=self._cache_hit_alignment_tokens,
                    dcp_world_size=manager.dcp_world_size,
                    num_request_tokens=request.num_tokens,
                )
                for gid, blocks in zip(gids, found):
                    tables[gid] = blocks
        if length <= cache.committed_length(request):
            return
        # Take them out of the free queue before the cache holds them.
        held = [(cache.pools[g], tables[g]) for g in self.layout.state_groups]
        for pool, blocks in held:
            pool.touch(blocks)
        states = {gid: tables[gid][-1] for gid in self.layout.pending_group_ids}
        cache.commit(request, length, tables, states)
        for pool, blocks in held:
            pool.free_blocks(reversed(blocks))

    def _completed_turn(self, request: Request) -> bool:
        return bool(self.layout.pending_group_ids) and request.status in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_REPETITION,
        )

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        # Finish cache bookkeeping while the managers still hold the blocks.
        cache = self.snapshot_cache
        rid = request.request_id
        for manager in self.single_type_managers:
            manager.cache_blocks_on_free(request)
        # Windows borrowed from a sibling can appear behind the tried ones.
        self._commit_snapshots(request)
        completed_turn = self._completed_turn(request)
        if completed_turn and request in cache.remote_state:
            # The next state comes from the prefill node, so attention KV past the
            # last one here saves a part of that transfer. Hash lookahead can leave
            # a computed tail without a prefix key, and the connector can reuse
            # only a scheduler-aligned prefix.
            hashed = len(request.block_hashes) * self.hash_block_size
            processed = min(request.num_processed_tokens, hashed)
            end = round_down(processed, self.scheduler_block_size)
            if end > cache.committed_length(request):
                cache.commit(request, end, self.get_blocks(rid), kv_only=True)
        self._end_request(request)
        tables = [m.pop_blocks_for_free(rid) for m in self.single_type_managers]
        if self.layout.tail_groups:
            # Drafter blocks age with the attention blocks next to them.
            return self._order_blocks_for_free(tables)
        return list(chain.from_iterable(reversed(trim_null_head(t)) for t in tables))

    def _end_request(self, request: Request) -> None:
        completed = self._completed_turn(request)
        self.snapshot_cache.finish_request(request, completed)
