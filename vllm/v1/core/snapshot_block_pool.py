# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import weakref
from collections.abc import Callable, Iterable, Sequence
from itertools import islice
from operator import attrgetter

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    make_block_hash_with_group_id,
    resolve_block_hashes,
)
from vllm.v1.core.snapshot_cache import SnapshotCache
from vllm.v1.hisparse.block_pool import SharedEventQueueBlockPool
from vllm.v1.request import Request

_GET_BLOCK_ID = attrgetter("block_id")


class SnapshotBlockPool(BlockPool):
    """Evict resumable prefixes when the free queue runs out of blocks.

    This becomes BlockPool once block-based automatic prefix caching is retired.
    """

    use_legacy_cache = False

    def __init__(
        self, *args, snapshot_cache: SnapshotCache | None = None, **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)
        self.snapshot_cache = snapshot_cache or SnapshotCache(self.hash_block_size)
        self.snapshot_cache.block_pool = weakref.proxy(self)
        self.num_available_blocks = self.free_block_queue.num_free_blocks

    def retain_for_snapshot(self, block: KVCacheBlock) -> None:
        """Keep the block off the free queue while it belongs to a snapshot."""
        # A block found by hash may already be on the free queue.
        if block.prev_free_block is not None:
            self.free_block_queue.remove(block)
        block.cache_ref_cnt += 1

    def release_from_snapshot(self, block: KVCacheBlock) -> bool:
        """Drop a snapshot reference and report whether eviction can reclaim it."""
        assert block.cache_ref_cnt > 0
        block.cache_ref_cnt -= 1
        # Copied or invalidated blocks have already lost their hashes.
        return (
            not block.cache_ref_cnt
            and not block.ref_cnt
            and block.block_hash is not None
        )

    @property
    def max_snapshot_tokens(self) -> int:
        return self.snapshot_cache.max_tokens

    def cache_full_blocks(
        self,
        request: Request,
        blocks: list[KVCacheBlock],
        num_cached_blocks: int,
        num_full_blocks: int,
        block_size: int,
        kv_cache_group_id: int,
        block_mask: list[bool] | None = None,
        materialized: bool = False,
    ) -> None:
        if num_cached_blocks >= num_full_blocks:
            return
        new_full_blocks = blocks[num_cached_blocks:num_full_blocks]
        assert block_mask is None or len(block_mask) == len(new_full_blocks)
        block_hashes = resolve_block_hashes(
            request.block_hashes, self.hash_block_size, block_size
        )

        event_ranges: list[range] | None = [] if self.enable_kv_cache_events else None
        start = num_cached_blocks
        # Appended per block below: much cheaper than packing the group id each time.
        group_suffix = make_block_hash_with_group_id(BlockHash(b""), kv_cache_group_id)
        for idx, blk in enumerate(new_full_blocks, num_cached_blocks):
            # Each gap in sparse retention starts a new BlockStored event.
            if blk.is_null or (
                block_mask is not None and not block_mask[idx - num_cached_blocks]
            ):
                if event_ranges is not None:
                    if start < idx:
                        event_ranges.append(range(start, idx))
                    start = idx + 1
                continue
            block_hash = block_hashes[idx]
            num_hash_tokens = (idx + 1) * block_size

            block_hash_with_group_id = BlockHashWithGroupId(block_hash + group_suffix)
            if blk.block_hash is not None:
                # Appending attention KV preserves the previous prefix.
                # Mutable state is copied before it can be overwritten.
                assert (
                    blk.block_hash_num_tokens is not None
                    and blk.block_hash_num_tokens < num_hash_tokens
                )
                self._emit_block_removed_events(self._remove_cached_block_hashes(blk))
            self._insert_block_hash(
                block_hash_with_group_id,
                blk,
                num_tokens=num_hash_tokens,
            )
            if not materialized:
                self._unmaterialized_block_ids.add(blk.block_id)

        if event_ranges is not None:
            end = num_cached_blocks + len(new_full_blocks)
            if start < end:
                event_ranges.append(range(start, end))
            for block_range in event_ranges:
                self.emit_cached_block_events(
                    request,
                    len(block_range),
                    block_size,
                    kv_cache_group_id,
                    start_block=block_range.start,
                )

    def _insert_block_hash(
        self,
        block_hash_with_group_id: BlockHashWithGroupId,
        block: KVCacheBlock,
        num_tokens: int | None,
    ) -> None:
        if block.block_hash is None:
            self.free_block_queue.move_to_end(block)
        super()._insert_block_hash(block_hash_with_group_id, block, num_tokens)

    def move_block_hashes(
        self,
        src_block: KVCacheBlock,
        dst_block: KVCacheBlock,
    ) -> None:
        assert dst_block.block_hash is None
        assert dst_block.block_id not in self.cached_block_hashes_by_block
        num_tokens = src_block.block_hash_num_tokens
        moved_hashes = self._remove_cached_block_hashes(src_block)
        for block_hash in moved_hashes:
            # `num_tokens` only applies to the first (primary) insertion.
            self._insert_block_hash(block_hash, dst_block, num_tokens=num_tokens)
        if moved_hashes:
            self._unmaterialized_block_ids.add(dst_block.block_id)

        if src_block.cache_ref_cnt:
            self.snapshot_cache.move_tail(src_block, dst_block, moved_hashes)

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        """Allocate from the free queue, keeping excess eviction returns for later."""
        queue = self.free_block_queue
        if num_blocks > self.get_num_free_blocks():
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")

        ret = queue.popleft_n(min(num_blocks, queue.num_free_blocks))
        if missing := num_blocks - len(ret):
            reclaimed = self.snapshot_cache.evict(missing)
            ret.extend(reclaimed[:missing])
            # Surplus blocks can still serve connector lookups until reused.
            queue.append_n(reclaimed[missing:])

        self.num_available_blocks -= num_blocks
        if self._reuse_watchers:
            self._notify_reuse(ret)
        for block in ret:
            assert block.ref_cnt == block.cache_ref_cnt == 0
            if block.block_hash is not None:
                self._maybe_evict_cached_block(block)
            block.ref_cnt = 1
            if self.metrics_collector:
                self.metrics_collector.on_block_allocated(block)
        # Return blocks in ascending block_id order so P/D KV transfers
        # coalesce contiguous (+1, +1) ranges without changing evicted victims.
        if len(ret) > 1:
            ret.sort(key=_GET_BLOCK_ID)
        return ret

    def unpin_blocks(
        self,
        blocks: Iterable[KVCacheBlock],
        on_reuse: Callable[[KVCacheBlock], None],
    ) -> None:
        """Release references to blocks that stay readable until reused.

        Once idle, these blocks count as available but keep their place
        behind empty blocks, even when prefix caching is disabled.
        `on_reuse` fires when `get_new_blocks` hands a block out (or the
        cache is reset), so the caller can stop reading it.
        """
        blocks = list(blocks)
        for block in blocks:
            assert block.ref_cnt > 0 and not block.is_null
            self._reuse_watchers[block.block_id] = on_reuse
        self.free_blocks(blocks)

    def deprioritize_blocks(self, blocks: Iterable[KVCacheBlock]) -> None:
        moved = []
        for block in blocks:
            if block.pool is self._weak_self and block.prev_free_block is not None:
                self.free_block_queue.remove(block)
                moved.append(block)
        self.free_block_queue.insert_before_cached(moved)

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        for block in blocks:
            if block.is_null:
                continue
            if block.ref_cnt == 0:
                self.num_available_blocks -= 1
                if block.prev_free_block is not None:
                    self.free_block_queue.remove(block)
            block.ref_cnt += 1
            if self.metrics_collector:
                self.metrics_collector.on_block_accessed(block)

    def free_blocks(self, ordered_blocks: Iterable[KVCacheBlock]) -> None:
        free = []
        cached = []
        other_pools: dict[BlockPool, list[KVCacheBlock]] = {}
        for block in ordered_blocks:
            if block.is_null:  # never pooled; its ref_cnt is not maintained
                continue
            if block.pool is not None and block.pool is not self._weak_self:
                pool = block.pool()
                if pool is not None:
                    other_pools.setdefault(pool, []).append(block)
                continue
            block.ref_cnt -= 1
            if block.ref_cnt == 0:
                self.num_available_blocks += 1
                if block.cache_ref_cnt:
                    continue
                if (
                    block.block_hash is None
                    and block.block_id not in self._reuse_watchers
                ):
                    free.append(block)
                    if self.metrics_collector and self.enable_caching:
                        self.metrics_collector.on_block_evicted(block)
                else:
                    cached.append(block)

        self.free_block_queue.prepend_n(free)
        self.free_block_queue.append_n(cached)
        for pool, blocks in other_pools.items():
            pool.free_blocks(blocks)

    def evict_blocks(self, block_ids: set[int]) -> None:
        invalidate_snapshots = False
        free, cached = [], []
        for block_id in block_ids:
            assert block_id < len(self.blocks), (
                f"Invalid block_id {block_id} >= {len(self.blocks)}. "
                f"This indicates a bug in the KV connector - workers should "
                f"only report block IDs that were allocated by the scheduler."
            )
            block = self.blocks[block_id]
            if block.block_hash is None:
                continue
            if block.cache_ref_cnt:
                invalidate_snapshots = True
            self._maybe_evict_cached_block(block)
            if not block.ref_cnt:
                if block.prev_free_block is not None:
                    self.free_block_queue.remove(block)
                if block_id in self._reuse_watchers:
                    cached.append(block)
                else:
                    free.append(block)

        # Finish transferring snapshot references before returning blocks.
        if invalidate_snapshots:
            cached.extend(self.snapshot_cache.invalidate(block_ids))
        free.reverse()
        self.free_block_queue.prepend_n(free)
        self.free_block_queue.append_n(cached)

    def reset_prefix_cache(self) -> bool:
        if not super().reset_prefix_cache():
            return False
        self.snapshot_cache.clear()
        for block in self.blocks:
            if block.cache_ref_cnt:
                block.cache_ref_cnt = 0
                self.free_block_queue.append(block)
        self.free_block_queue.reset_cached_head()
        return True

    def get_num_free_blocks(self) -> int:
        """Include idle blocks that snapshot eviction can reclaim."""
        return self.num_available_blocks

    def get_num_uncached_free_blocks(self, limit: int) -> int:
        count = 0
        for block in islice(self.free_block_queue, limit):
            if block.block_hash is not None or block.block_id in self._reuse_watchers:
                break
            count += 1
        return count

    def get_offload_candidates(self, target: int) -> list[KVCacheBlock]:
        """Snapshot idle blocks near eviction. Empty blocks count toward the target."""
        target = min(target, self.num_available_blocks)
        queue = self.free_block_queue
        candidates = super().get_offload_candidates(target)
        if target > queue.num_free_blocks:
            # Allow extra work for shared prefixes and active readers. Each
            # cached block in the free queue has already used one entry.
            limit = 2 * target
            preview = self.snapshot_cache.iter_best_effort_eviction_candidates(
                max_snapshots=limit - len(candidates),
                max_blocks=4 * limit - len(candidates),
            )
            candidates.extend(islice(preview, target - queue.num_free_blocks))
        return candidates


class SnapshotSharedEventQueueBlockPool(SharedEventQueueBlockPool, SnapshotBlockPool):
    """HiSparse host pool with the same eviction policy as the device pool."""
