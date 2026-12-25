# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Publish recovery points as requests compute, load and release KV."""

from bisect import bisect_left
from collections.abc import Sequence
from itertools import chain

from vllm.utils.math_utils import round_down
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    trim_null_head,
)
from vllm.v1.core.single_type_kv_cache_manager import SnapshotStorage
from vllm.v1.core.snapshot import Snapshot, SnapshotLayout
from vllm.v1.core.snapshot_prefix_cache import SnapshotCache
from vllm.v1.kv_cache_interface import KVCacheGroup, PrefixLookupGroup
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


class SnapshotKVCacheCoordinator(HybridKVCacheCoordinator):
    """Prefix caching by snapshot: one cache over every prefix-cacheable
    group, classified by `snapshot_storage`. Needs a full-attention
    group."""

    def verify_and_split_kv_cache_groups(self) -> None:
        super().verify_and_split_kv_cache_groups()
        kv_cache_config = self.kv_cache_config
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
        alignment = self._cache_hit_alignment_tokens
        if kv_cache_config.cache_hit_alignment_tokens not in (None, alignment):
            raise ValueError(
                "Expected prefix-cache hits every "
                f"{kv_cache_config.cache_hit_alignment_tokens}"
                f" tokens but the KV cache groups require {alignment}."
            )
        self.layout = SnapshotLayout(
            self.hash_block_size,
            self.group_block_sizes,
            kv_group_ids,
            state_groups,
            scheduler_block_size=self.scheduler_block_size,
            allow_partial_hash_hits=self.enable_partial_hash_hits,
            pending_group_ids=pending_group_ids,
            tail_groups=tail_groups,
        )
        self.snapshot_cache = SnapshotCache(self.layout)
        # How far each running request has looked for snapshots to commit.
        self._checked_windows: dict[str, int] = {}
        self.connect_pools()

    def connect_pools(self) -> None:
        """Cache the blocks of every group's pool. Call again if a group changes
        pools, before anything is cached."""
        cache = self.snapshot_cache
        assert not cache.nodes
        cache.pools = [manager.block_pool for manager in self.single_type_managers]
        cached = self.layout.cacheable_group_ids
        for pool in cache.pools:
            pool.prefix_cache = cache
            pool.reclaim = self._make_room
            gids = [gid for gid in cached if cache.pools[gid] is pool]
            cache.pool_gids[pool] = gids if len(gids) < len(cached) else None

    def match(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], Snapshot | None, int, int]:
        return self.snapshot_cache.match(
            block_hashes, max_cache_hit_length, num_request_tokens
        )

    def estimate_cached_tokens(self, request_id: str) -> int:
        # A detached checkpoint need not be in the request's block table.
        return self.snapshot_cache.committed_length(request_id, resumable_only=True)

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        blocks, _, length, extra = self.match(
            block_hashes, max_cache_hit_length, num_request_tokens
        )
        return blocks, length, extra

    def new_step_starts(self) -> None:
        super().new_step_starts()
        self.snapshot_cache.new_step_starts()

    def _make_room(self, pool: BlockPool, num_blocks: int) -> None:
        """Pass blocks from the cache to the pool until the pool has enough.
        Which snapshots to evict is up to the cache."""
        cache = self.snapshot_cache
        while (short := pool.num_missing_blocks(num_blocks)) > 0:
            released = cache.evict(short, pool)
            if not released:
                return
            pool.release_cache_held(released)

    def reset_prefix_cache(self) -> bool:
        """Snapshots span pools, so reset all of them or none."""
        for pool in self.snapshot_cache.pools:
            if pool.get_num_free_blocks() < pool.num_gpu_blocks - 1:
                return pool.reset_prefix_cache()  # Fails and logs why.
        return super().reset_prefix_cache()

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
        tables: Sequence[list[KVCacheBlock]] | None = None,
        *,
        final_length: int | None = None,
    ) -> None:
        """Commit complete recovery points from a load, prefill or decode."""
        cache = self.snapshot_cache
        pool = self.block_pool
        rid = request.request_id
        layout = self.layout
        checkpoints = self._checkpoints.pop(rid, None)
        start = cache.committed_length(rid)
        if layout.pending_group_ids:
            positions: Sequence[int] = sorted(checkpoints) if checkpoints else ()
        else:
            end = min(
                self.single_type_managers[gid].num_cached_block.get(rid, 0)
                * self.group_block_sizes[gid]
                for gid in layout.kv_group_ids
            )
            checked = self._checked_windows.pop(rid, 0)
            # On free, windows borrowed from a sibling can appear behind it.
            if final_length is None:
                start = max(start, round_down(min(checked, end), layout.alignment))
                self._checked_windows[rid] = end
            positions = range(start + layout.alignment, end + 1, layout.alignment)

        if tables is None:
            if not positions:
                return
            tables = self.get_blocks(rid)
        i = bisect_left(positions, start + layout.alignment) if checkpoints else 0
        while i < len(positions):
            p = positions[i]
            i += 1
            state = None
            if layout.hybrid:
                state, next_position = cache.window_at(
                    request.block_hashes,
                    p,
                    tables,
                    checkpoints[p] if checkpoints else None,
                )
                if state is None:
                    if next_position > p + layout.alignment:
                        i = bisect_left(positions, next_position, i)
                    continue
            released = cache.commit(
                rid,
                prefix_hash=layout.key(request.block_hashes, p),
                position=p,
                block_tables=tables,
                state_blocks=state,
                request=request,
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
            for groups in checkpoints.values():
                for gid, block in groups.items():
                    # A connector may be copying it, and still needs its key. The
                    # key then stays until the block is reused.
                    if not block.cache_ref_cnt and block.ref_cnt <= 1:
                        cache.pools[gid].evict_blocks((block.block_id,))

    def _publish_blocks(
        self,
        request: Request,
        num_cacheable_tokens: int,
        prompt_boundaries: tuple[int, int],
    ) -> None:
        rid = request.request_id
        if (
            not self.enable_partial_hash_hits
            and self._checked_windows.get(rid) == num_cacheable_tokens
        ):
            # No group can publish another full block before the next
            # scheduler boundary.
            return
        super()._publish_blocks(request, num_cacheable_tokens, prompt_boundaries)
        if self.layout.pending_group_ids and rid not in self._checkpoints:
            return
        self._commit_snapshots(request)

    def _completed_turn(self, request: Request) -> bool:
        return bool(self.layout.pending_group_ids) and request.status in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_REPETITION,
        )

    def _keep_kv_only(self, request: Request) -> bool:
        """A dedicated consumer receives fresh recurrent state on the next turn."""
        return (
            self._completed_turn(request)
            and self.retention_interval == 0
            and not request.has_failed_kv_load
            and self.snapshot_cache.uses_remote_state(request.request_id)
        )

    def cache_retained_blocks(self, request: Request) -> None:
        if not self._keep_kv_only(request):
            super().cache_retained_blocks(request)

    def _finish_request(self, request: Request) -> None:
        """Finish cache bookkeeping while the managers still hold the blocks."""
        cache = self.snapshot_cache
        tables = self.get_blocks(request.request_id)
        # Hash lookahead can leave a computed tail without a prefix key.
        processed = min(
            request.num_processed_tokens,
            len(request.block_hashes) * self.layout.hash_block_size,
        )
        completed_turn_hashes = None
        if self._keep_kv_only(request):
            # The connector can reuse only a scheduler-aligned prefix.
            boundary = round_down(processed, self.scheduler_block_size)
            if boundary > cache.committed_length(request.request_id):
                released = cache.commit(
                    request.request_id,
                    prefix_hash=self.layout.key(request.block_hashes, boundary),
                    position=boundary,
                    block_tables=tables,
                    state_blocks=None,
                )
                self.block_pool.release_cache_held(released)
        else:
            for manager in self.single_type_managers:
                manager.cache_blocks_on_free(request)
            self._commit_snapshots(request, tables, final_length=processed)
            if self._completed_turn(request):
                completed_turn_hashes = request.block_hashes
        if cache.sub_block:
            self._discard_unused_hashes(tables)
        released = cache.finish_request(
            request.request_id,
            completed_turn_hashes=completed_turn_hashes,
            shared_prefix_boundary=request.shared_prefix_boundary,
            sparse_prompt_end=(
                request.num_prompt_tokens
                if self.retention_interval == 0
                and self.layout.bounded_windows
                and not cache.sub_block
                and not self.layout.tail_groups
                and not self.block_pool.num_hash_lookahead_tokens
                else 0
            ),
        )
        self.block_pool.release_cache_held(released)

    def _discard_unused_hashes(self, tables: Sequence[list[KVCacheBlock]]) -> None:
        cache = self.snapshot_cache
        for gid in self.layout.cacheable_group_ids:
            pool = cache.pools[gid]
            bs = self.group_block_sizes[gid]
            for i, block in enumerate(tables[gid]):
                if block.cache_ref_cnt and (
                    block.block_hash_num_tokens != (i + 1) * bs
                    or len(pool.block_keys(block)) > 1
                ):
                    pool.retain_block_hashes(block, cache.kept_keys(block))

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        self._finish_request(request)
        tables = [
            m.pop_blocks_for_free(request.request_id) for m in self.single_type_managers
        ]
        return list(chain.from_iterable(reversed(trim_null_head(t)) for t in tables))
