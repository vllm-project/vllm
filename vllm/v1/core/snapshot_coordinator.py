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
        # The first manager to fill another block.
        self._smallest_block_manager = min(
            (
                m
                for m in self.single_type_managers
                if m.prefix_cacheable(m.manager_config)
            ),
            key=lambda m: m.block_size,
        )

        # Index snapshots only where a direct block lookup isn't enough: full
        # attention and single sliding windows already index every block, and
        # dense overlapping windows are cheaper to look up directly.
        windows = [g for g in limited if not g.manager_cls.can_refill_context]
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
                # Check likely misses first: windows, then HiSparse host pages,
                # which are published last, then the GPU indexer.
                limited[::-1] + full,
                [weakref.proxy(m.block_pool) for m in self.single_type_managers],
            )

    def _retained_steps(self, request: Request, start: int, end: int) -> range:
        """Positions from `start` to `end` retained besides the prompt boundaries."""
        step = self.retention_interval or self.hit_granularity
        if self.retention_interval == 0:
            # Keep the recurrent states completed during decode.
            step = self.scheduler_block_size
            start = max(start, request.num_prompt_tokens)
        return range(round_down(start, step), end + 1, step)

    def _refresh_snapshot(self, request: Request, num_tokens: int) -> None:
        """Keep a long decode from aging the latest snapshot up to `num_tokens`."""
        if self.snapshot_cache is not None and self.retention_interval is not None:
            node = self.snapshot_cache.find_snapshot(
                request.block_hashes, round_down(num_tokens, self.hit_granularity)
            )
            self.snapshot_cache.touch(node.key)

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        """Cache the request's blocks and index the snapshots they complete."""
        tokens = self.get_num_cacheable_tokens(num_computed_tokens)

        # Continue after the last cached block. Decode steps rarely fill another.
        smallest = self._smallest_block_manager
        num_cached_blocks = smallest.num_cached_block.get(request.request_id, 0)
        num_cached_tokens = num_cached_blocks * smallest.block_size
        if (
            num_computed_tokens > request.num_prompt_tokens
            and tokens < num_cached_tokens + smallest.block_size
        ):
            return
        end = min(tokens, len(request.block_hashes) * self.hash_block_size)
        self._refresh_snapshot(request, min(request.num_prompt_tokens, end))
        boundaries = replay_boundaries(
            request.num_prompt_tokens, self.block_pool.num_hash_lookahead_tokens
        )
        steps = self._retained_steps(request, num_cached_tokens, tokens)
        for manager in self.single_type_managers:
            # Windows are only kept for the prompt, as in block-based caching.
            kept = steps if isinstance(manager, MambaManager) else ()
            manager.cache_blocks(
                request,
                tokens,
                retention_interval=self.retention_interval,
                replay_boundaries=(*boundaries, *kept),
            )

        self.cache_snapshots(request, num_cached_tokens, end)

    def cache_snapshots(self, request: Request, start: int, end: int) -> None:
        """Index the retained prefixes that end after `start`, up to `end`."""
        cache = self.snapshot_cache
        if cache is None or round_down(end, cache.hit_granularity) <= start:
            return
        boundaries = (
            *replay_boundaries(
                request.num_prompt_tokens, self.block_pool.num_hash_lookahead_tokens
            ),
            request.shared_prefix_boundary,
            *self._retained_steps(request, start, end),
        )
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
        for manager in self.single_type_managers:
            manager.cache_blocks_on_free(request)
        if self.snapshot_cache is not None:
            # Preemption resets the computed tokens while outputs are in flight.
            processed = min(
                max(0, request.num_computed_tokens - request.num_in_flight_tokens),
                len(request.block_hashes) * self.hash_block_size,
            )
            params = request.kv_transfer_params or {}
            if (
                self.cache_kv_only_after_remote_prefill
                and self.retention_interval is not None
                and self.snapshot_cache.full_context_ids
                and self.kv_cache_config.has_mamba_layers
                # Connectors clear do_remote_prefill once they load.
                and "do_remote_prefill" in params
                and not params.get("do_remote_decode")
                and not request.skip_reading_external_kv
                and request.is_finished()
            ):
                # Expect the next turn to receive its recurrent state too.
                pos = round_down(processed, self.scheduler_block_size)
                if pos:
                    self.snapshot_cache.insert(request, pos, kv_only=True)

            prompt = min(request.num_prompt_tokens, processed)
            self._refresh_snapshot(request, prompt)
            if self.holds_decode_states:
                self._refresh_snapshot(request, processed)
            # Only count completed requests that extended the shared prefix.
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
