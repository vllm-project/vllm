# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Publish recovery points as requests compute, load and release KV."""

from bisect import bisect_left
from collections.abc import Sequence
from functools import partial
from typing import cast

from vllm.utils.math_utils import round_down
from vllm.v1.core.kv_cache_blocks import SnapshotHit
from vllm.v1.core.kv_cache_coordinator import MultiGroupKVCacheCoordinator
from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import SnapshotStorage
from vllm.v1.core.snapshot import SnapshotLayout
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


class SnapshotKVCacheCoordinator(MultiGroupKVCacheCoordinator):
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
            self.block_pool,
            self.group_block_sizes,
            kv_group_ids,
            state_groups,
            scheduler_block_size=self.scheduler_block_size,
            allow_partial_hash_hits=self.enable_partial_hash_hits,
            pending_group_ids=pending_group_ids,
            tail_groups=tail_groups,
        )
        # Keep the left edge of the last aligned window until the next
        # boundary. For block-aligned in-flight budgets this fits the existing
        # SWA reservation (whole window + in-flight blocks + one partial block).
        bs = self.scheduler_block_size
        if self.retention_interval == 0 and self._max_in_flight_tokens % bs == 0:
            self._decode_windows = frozenset(
                gid
                for gid, reach in self.layout.window_reach.items()
                if reach and self.group_block_sizes[gid] == bs
            )
        if self.layout.composable:
            for gid, reach in self.layout.window_reach.items():
                self.single_type_managers[gid].snapshot_window_reach = reach
        self.snapshot_cache = SnapshotCache(self.layout)
        # Previously checked window positions, valid until a sibling adds a window.
        self._checked_windows: dict[str, tuple[int, int]] = {}
        self.block_pool.prefix_cache = self.snapshot_cache

    def match(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> SnapshotHit:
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
        hit = self.match(block_hashes, max_cache_hit_length, num_request_tokens)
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
        tables: Sequence[list[KVCacheBlock]] | None = None,
        *,
        final_length: int | None = None,
        window_gap: tuple[int, int] | None = None,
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
            if layout.composable:
                previous = self._checked_windows.pop(rid, None)
                # On free, retained windows can appear behind the cursor.
                if final_length is None:
                    if previous is not None and previous[0] == cache.window_version:
                        start = max(
                            start, round_down(min(previous[1], end), layout.alignment)
                        )
                    self._checked_windows[rid] = (cache.window_version, end)
                    # Skip a local gap only where no indexed window can fill it.
                    if window_gap and start == window_gap[0]:
                        stop = window_gap[1]
                        if cache.max_position > start:
                            stop = min(stop, cache.first_window_start)
                        if stop > start:
                            start = round_down(stop, layout.alignment)
            positions = range(start + layout.alignment, end + 1, layout.alignment)

        if tables is None:
            if not positions:
                return
            tables = self.get_blocks(rid)
        cache_partial_block = (
            partial(pool.cache_partial_block, request) if layout.sub_block else None
        )
        i = bisect_left(positions, start + layout.alignment) if checkpoints else 0
        while i < len(positions):
            p = positions[i]
            i += 1
            state = None
            if layout.hybrid:
                state, next_position = layout.window_at(
                    request.block_hashes,
                    p,
                    tables,
                    checkpoints[p] if checkpoints else None,
                    window_counts=cache.window_counts if layout.composable else None,
                    indexed_through=cache.max_position,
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
            pool.evict_blocks(
                [
                    block.block_id
                    for groups in checkpoints.values()
                    for block in groups.values()
                    if not block.cache_ref_cnt
                ]
            )

    def _publish_blocks(
        self,
        request: Request,
        num_cacheable_tokens: int,
        prompt_boundaries: tuple[int, int],
    ) -> None:
        rid = request.request_id
        if self.layout.composable and not self.enable_partial_hash_hits:
            # No group can publish another full block before the next
            # scheduler boundary. A sibling can still supply a missing window.
            checked = self._checked_windows.get(rid)
            if checked is not None:
                version, end = checked
                cache = self.snapshot_cache
                if end == num_cacheable_tokens and not cache.windows_changed(
                    version, rid, end
                ):
                    if version != cache.window_version:
                        self._checked_windows[rid] = (cache.window_version, end)
                    return
        gap = super()._publish_blocks(request, num_cacheable_tokens, prompt_boundaries)
        if self.layout.pending_group_ids and rid not in self._checkpoints:
            return
        self._commit_snapshots(request, window_gap=gap)

    def _cache_windows_on_free(
        self, request: Request, tables: Sequence[list[KVCacheBlock]], boundary: int
    ) -> None:
        """Hash the windows ending at the same boundary as the decode state."""
        if not boundary:
            return
        for gid, group in self.layout.state_groups.items():
            if gid in self.layout.pending_group_ids:
                continue
            bs = self.group_block_sizes[gid]
            start, end = group.get_required_context_block_range(boundary, boundary)
            blocks = tables[gid]
            if end > len(blocks):
                continue
            missing = [b.block_hash is None for b in blocks[start:end]]
            if not any(missing):
                continue
            self.block_pool.cache_full_blocks(
                request=request,
                blocks=blocks,
                num_cached_blocks=start,
                num_full_blocks=end,
                block_size=bs,
                kv_cache_group_id=gid,
                block_mask=missing,
                materialized=True,
            )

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
        boundary = round_down(processed, self.scheduler_block_size)
        if self._keep_kv_only(request):
            # The connector can reuse only a scheduler-aligned prefix.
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
            self._cache_windows_on_free(request, tables, boundary)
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
                and self.layout.window_span is not None
                and not cache.sub_block
                and not self.layout.tail_groups
                and not self.block_pool.num_hash_lookahead_tokens
                else 0
            ),
        )
        self.block_pool.release_cache_held(released)

    def _discard_unused_hashes(self, tables: Sequence[list[KVCacheBlock]]) -> None:
        cache = self.snapshot_cache
        pool = self.block_pool
        for gid in self.layout.cacheable_group_ids:
            bs = self.group_block_sizes[gid]
            for i, block in enumerate(tables[gid]):
                if block.cache_ref_cnt and (
                    block.block_hash_num_tokens != (i + 1) * bs
                    or len(pool.block_keys(block)) > 1
                ):
                    pool.retain_block_hashes(block, cache.kept_keys(block))

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        self._finish_request(request)
        return self._order_blocks_for_free(
            [
                m.pop_blocks_for_free(request.request_id)
                for m in self.single_type_managers
            ]
        )
