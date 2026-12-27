# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import weakref
from collections.abc import Sequence

from vllm.utils.math_utils import round_down
from vllm.v1.core.kv_cache_coordinator import (
    HybridKVCacheCoordinator,
    KVCacheCoordinator,
    UnitaryKVCacheCoordinator,
    replay_boundaries,
)
from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock
from vllm.v1.core.prefix_cache_lookup import (
    extend_full_context_hit,
    find_shared_prefix,
    lookup_limited_context,
)
from vllm.v1.core.single_type_kv_cache_manager import MambaManager, SlidingWindowManager
from vllm.v1.core.snapshot_block_pool import SnapshotBlockPool
from vllm.v1.core.snapshot_cache import SnapshotCache
from vllm.v1.kv_cache_interface import KVCacheConfig, prefix_lookup_groups
from vllm.v1.request import Request, RequestStatus


class SnapshotKVCacheCoordinator(KVCacheCoordinator):
    """Index resumable prefixes as snapshots.

    Layouts that need no snapshots keep the direct block lookup.
    """

    block_pool_cls = SnapshotBlockPool
    block_pool: SnapshotBlockPool

    def __init__(self, kv_cache_config: KVCacheConfig, *args, **kwargs) -> None:
        super().__init__(kv_cache_config, *args, **kwargs)
        self.hash_block_size = self.block_pool.hash_block_size
        self.hit_granularity = (
            self.hash_block_size
            if self.enable_partial_hash_hits
            else self.scheduler_block_size
        )
        # Include DCP scaling.
        groups = [
            g._replace(block_size=self.group_block_sizes[g.group_ids[0]])
            for g in prefix_lookup_groups(kv_cache_config.kv_cache_groups)
        ]
        # Other groups cache every block, so index every boundary.
        sparse = (SlidingWindowManager, MambaManager)
        if not any(issubclass(g.manager_cls, sparse) for g in groups):
            self.retention_interval = None

        full = [g for g in groups if g.manager_cls.requires_full_context]
        limited = [g for g in groups if not g.manager_cls.requires_full_context]
        # Put full attention first to bound the search for other groups.
        self.lookup_groups = full + limited
        # A longer full-attention match tells prefill where to save window state.
        self._detect_shared_prefix = bool(full and limited)
        # Like block-based caching, don't retain decode windows. Offloading would
        # copy them to CPU, where they push out prompt windows.
        # TODO: Keep them on GPU and have the connectors skip them.
        self._retain_prompt_only = self.retention_interval == 0 and any(
            g.manager_cls.sliding_window_reach(g.manager_config) for g in limited
        )
        # Per request, how far we have checked completed tokens for snapshots.
        self._snapshot_cursor: dict[str, int] = {}

    def index_snapshots(self) -> None:
        """Index snapshots where a direct block lookup isn't enough.

        Full attention and single sliding windows already index every block.
        Dense overlapping windows are cheaper to look up directly.
        """
        windows = [
            g
            for g in self.lookup_groups
            if not g.manager_cls.requires_full_context
            and not g.manager_cls.can_refill_context
        ]
        single_window = len(self.single_type_managers) == 1 and isinstance(
            self.single_type_managers[0], SlidingWindowManager
        )
        dense = self.retention_interval is None and any(
            g.manager_cls.sliding_window_reach(g.manager_config)
            >= 2 * self.scheduler_block_size
            for g in windows
        )
        if windows and not single_window and not dense:
            self.snapshot_cache = self.block_pool.snapshot_cache = SnapshotCache(
                self.hash_block_size,
                self.hit_granularity,
                # Windows miss more often, so check them first.
                self.lookup_groups[::-1],
                [weakref.proxy(m.block_pool) for m in self.single_type_managers],
            )

    def get_replay_boundaries(
        self, request: Request, start: int, end: int
    ) -> tuple[int, ...]:
        """Prompt positions to resume from, and the retained positions from
        `start` through the first one past `end`."""
        boundaries: tuple[int, ...] = replay_boundaries(
            request.num_prompt_tokens, self.block_pool.num_hash_lookahead_tokens
        )
        if request.shared_prefix_boundary:
            boundaries = (*boundaries, request.shared_prefix_boundary)
        if not self._retain_prompt_only:
            if self.retention_interval == 0:
                # Keep each state completed during decode.
                step = self.scheduler_block_size
                start = max(start, request.num_prompt_tokens)
            else:
                step = self.retention_interval or self.hit_granularity
            steps = range(round_down(start, step), end + step, step)
            boundaries = (*boundaries, *steps)
        return boundaries

    def cache_blocks(
        self,
        request: Request,
        num_computed_tokens: int,
        scheduled_from: int | None = None,
    ) -> None:
        """Cache the request's blocks and index its snapshots.

        Prompt snapshots are indexed when scheduled, for same-step reuse. Decode
        snapshots wait for the model output to confirm the accepted tokens.
        """
        tokens = self.get_num_cacheable_tokens(num_computed_tokens)
        previous = self._snapshot_cursor.setdefault(
            request.request_id, scheduled_from or 0
        )
        # Recheck optimistic prompt hits on completion in case a duplicate
        # was invalidated between scheduling and execution.
        start = previous if scheduled_from is None else scheduled_from
        boundaries = self.get_replay_boundaries(request, start, tokens)
        # A resumed request may need to publish its own partial prompt hashes.
        if tokens != previous or request.status != RequestStatus.RUNNING:
            for manager in self.single_type_managers:
                manager.cache_blocks(
                    request,
                    tokens,
                    retention_interval=self.retention_interval,
                    replay_boundaries=boundaries,
                )

        end = min(tokens, len(request.block_hashes) * self.hash_block_size)
        if scheduled_from is not None:
            end = min(end, request.num_prompt_tokens)
        else:
            self._snapshot_cursor[request.request_id] = end
            if self.snapshot_cache is not None and self.retention_interval is not None:
                # Refresh the shared prefix or the resend boundary while in use.
                pos = round_down(request.shared_prefix_boundary, self.hit_granularity)
                pos = pos or round_down(boundaries[0], self.hit_granularity)
                if 0 < pos <= end:
                    self.snapshot_cache.touch(
                        request.block_hashes[pos // self.hash_block_size - 1]
                    )
        self.cache_snapshots(request, start, end)

    def cache_snapshots(self, request: Request, start: int, end: int) -> None:
        """Index the retained prefixes that end after `start`, up to `end`."""
        cache = self.snapshot_cache
        if cache is None or round_down(end, cache.hit_granularity) <= start:
            return
        boundaries = self.get_replay_boundaries(request, start, end)
        # A prefill chunk can leave a full block before a partial snapshot.
        sizes = (cache.hit_granularity, self.scheduler_block_size)
        for pos in sorted({round_down(n, size) for n in boundaries for size in sizes}):
            if start < pos <= end:
                cache.insert(request, pos)

    def emit_cached_block_events(
        self,
        request: Request,
        computed_blocks: tuple[list[KVCacheBlock], ...],
        num_computed_tokens: int,
    ) -> None:
        # Skip null padding using the same window bounds as lookup.
        first_block = {
            gid: group.get_required_context_block_range(
                num_computed_tokens, request.num_tokens
            )[0]
            for group in self.lookup_groups
            for gid in group.group_ids
        }
        for group_idx, blocks in enumerate(computed_blocks):
            first = first_block.get(group_idx, 0)
            if first >= len(blocks):
                continue
            manager = self.single_type_managers[group_idx]
            pool = manager.block_pool
            num_full, tail = divmod(num_computed_tokens, manager.block_size)
            pool.emit_cached_block_events(
                request, num_full - first, manager.block_size, group_idx, first
            )
            if tail:
                idx = num_computed_tokens // pool.hash_block_size - 1
                # A complete block may cover the tail without a partial hash.
                if pool.get_cached_block(request.block_hashes[idx], [group_idx]):
                    pool.emit_cached_block_events(
                        request, 1, pool.hash_block_size, group_idx, idx
                    )

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        self._snapshot_cursor.pop(request.request_id, None)
        for manager in self.single_type_managers:
            manager.finalize_partial_tail_offload(request)
        if self.snapshot_cache is not None:
            processed = min(
                request.num_computed_tokens - request.num_in_flight_tokens,
                len(request.block_hashes) * self.hash_block_size,
            )
            if (
                self.retention_interval is not None
                and request.has_remote_recurrent_state
                and request.is_finished()
            ):
                # Expect the next turn to receive its recurrent state too.
                pos = round_down(processed, self.scheduler_block_size)
                if pos:
                    self.snapshot_cache.insert(request, pos, kv_only=True)

            # Only count completed requests that extended the shared prefix.
            prompt = min(request.num_prompt_tokens, processed)
            pos = round_down(prompt, self.hit_granularity)
            if pos > request.shared_prefix_boundary and request.status in (
                RequestStatus.FINISHED_STOPPED,
                RequestStatus.FINISHED_LENGTH_CAPPED,
                RequestStatus.FINISHED_REPETITION,
            ):
                self.snapshot_cache.finish_request(
                    request.block_hashes[pos // self.hash_block_size - 1]
                )

        return self._order_blocks_for_free(
            [
                m.pop_blocks_for_free(request.request_id)
                for m in self.single_type_managers
            ]
        )

    def extend_retained_hits(
        self, request: Request, blocks_by_group: Sequence[list[KVCacheBlock]]
    ) -> None:
        """Keep longer hits until allocation without extending the local hit.

        The scheduler's local hit limit doesn't bound a connector load.
        """
        for group in self.lookup_groups:
            if not group.manager_cls.retains_longer_hit:
                continue
            gid = group.group_ids[0]
            extend_full_context_hit(
                group,
                self.single_type_managers[gid].block_pool,
                request.block_hashes,
                len(blocks_by_group[gid]) * group.block_size,
                request.get_max_cache_hit_length(),
                group.block_size,
                blocks_by_group,
            )

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        cache = self.snapshot_cache
        if cache is None:
            return super().find_longest_cache_hit(
                block_hashes, max_cache_hit_length, num_request_tokens
            )
        if num_request_tokens is None:
            num_request_tokens = max_cache_hit_length + 1
        hit_granularity = self.hit_granularity
        end = round_down(
            min(max_cache_hit_length, len(block_hashes) * self.hash_block_size),
            hit_granularity,
        )
        blocks: list[list[KVCacheBlock]] = [[] for _ in self.single_type_managers]
        limit = end
        if cache.optional_context_groups and cache.nodes:
            # Shortening a hit only shrinks the required context, so each
            # group can narrow the search without revisiting earlier ones.
            limit = min(end, cache.max_tokens)
            for group in cache.optional_context_groups:
                limit = lookup_limited_context(
                    group,
                    self.block_pool,
                    block_hashes,
                    0,
                    limit,
                    hit_granularity,
                    num_request_tokens,
                    blocks,
                )
        node = cache.find_snapshot(block_hashes, limit)
        hit = cache.get_snapshot_blocks(node, blocks, self.block_pool.null_block)

        shared = hit
        if self._detect_shared_prefix and hit < end:
            full = self.lookup_groups[0]
            pool = cache.block_pools[full.group_ids[0]]
            shared = find_shared_prefix(
                full, pool, block_hashes, hit, end, hit_granularity
            )
            # A sibling can resume inside a retained window without a new index entry.
            boundary = min(shared, limit)
            if boundary > hit and self.retention_interval is not None:
                extended = [group.copy() for group in blocks]
                for group in self.lookup_groups:
                    pool = self.single_type_managers[group.group_ids[0]].block_pool
                    if group.manager_cls.requires_full_context:
                        end = extend_full_context_hit(
                            group,
                            pool,
                            block_hashes,
                            hit,
                            boundary,
                            hit_granularity,
                            extended,
                        )
                    else:
                        end = lookup_limited_context(
                            group,
                            pool,
                            block_hashes,
                            0 if group.manager_cls.can_refill_context else hit,
                            boundary,
                            hit_granularity,
                            num_request_tokens,
                            extended,
                        )
                    if end < boundary:
                        break
                else:
                    blocks, hit = extended, boundary

        for _, size, gids in cache.optional_context_groups:
            for gid in gids:
                del blocks[gid][hit // size :]
        return tuple(blocks), hit, shared - hit


class UnitarySnapshotCoordinator(SnapshotKVCacheCoordinator, UnitaryKVCacheCoordinator):
    """Snapshots for a single KV cache group."""


class HybridSnapshotCoordinator(SnapshotKVCacheCoordinator, HybridKVCacheCoordinator):
    """Snapshots for multiple KV cache groups."""
