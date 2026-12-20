# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections.abc import Sequence
from itertools import islice
from typing import TYPE_CHECKING

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId, KVCacheBlock
from vllm.v1.hisparse.block_pool import SharedEventQueueBlockPool

if TYPE_CHECKING:
    from vllm.v1.core.snapshot_cache import SnapshotCache


class SnapshotBlockPool(BlockPool):
    """Evict resumable prefixes when the free queue runs out of blocks.

    Reader references pin blocks. Snapshot references keep idle blocks off
    the free queue, but they still count toward available capacity.

    This becomes BlockPool once block-based automatic prefix caching is retired.
    """

    use_block_based_apc = False

    def __init__(
        self, *args, snapshot_cache: SnapshotCache | None = None, **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)
        self.snapshot_cache = snapshot_cache

    def retain_for_snapshot(self, blocks: Sequence[KVCacheBlock]) -> None:
        """Keep snapshot blocks off the free queue without pinning them for readers."""
        for block in blocks:
            # A block found by hash may already be on the free queue.
            if block.prev_free_block is not None:
                self.free_block_queue.remove(block)
                self._num_idle_snapshot_blocks += 1
            block.cache_ref_cnt += 1

    def release_from_snapshot(self, blocks: Sequence[KVCacheBlock]) -> None:
        """Return idle blocks to the free queue, keeping hashes until reuse."""
        for block in blocks:
            assert block.cache_ref_cnt > 0
            block.cache_ref_cnt -= 1
            if not block.cache_ref_cnt and not block.ref_cnt:
                self._num_idle_snapshot_blocks -= 1
                # Copied or invalidated blocks already lost their hashes.
                if block.block_hash is not None:
                    self.free_block_queue.append(block)

    @property
    def max_snapshot_tokens(self) -> int:
        """Largest prefix seen since the snapshot index was last empty."""
        return self.snapshot_cache.max_tokens if self.snapshot_cache is not None else 0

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
        moved_hashes = self._move_block_hashes(src_block, dst_block)
        if src_block.cache_ref_cnt:
            assert self.snapshot_cache is not None
            self.snapshot_cache.move_tail(src_block, dst_block, moved_hashes)

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        """Allocate from the free queue, keeping excess eviction returns for later."""
        queue = self.free_block_queue
        if queue.num_free_blocks < num_blocks <= self.get_num_free_blocks():
            assert self.snapshot_cache is not None
            # A snapshot can release blocks in several pools.
            for _ in self.snapshot_cache.evict_in_order(self):
                if queue.num_free_blocks >= num_blocks:
                    break
        return super().get_new_blocks(num_blocks)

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
            assert self.snapshot_cache is not None
            self.snapshot_cache.invalidate()
        free.reverse()
        self.free_block_queue.prepend_n(free)
        self.free_block_queue.append_n(cached)

    def reset_prefix_cache(self) -> bool:
        if (
            self.snapshot_cache is not None
            and self.get_num_free_blocks() == self.num_gpu_blocks - 1
        ):
            self.snapshot_cache.clear()
        return super().reset_prefix_cache()

    def get_offload_candidates(self, target: int) -> list[KVCacheBlock]:
        """Estimate which idle blocks will be evicted. Empty blocks count too."""
        target = min(target, self.get_num_free_blocks())
        candidates = super().get_offload_candidates(target)
        remaining = target - self.free_block_queue.num_free_blocks
        if remaining <= 0:
            return candidates

        # Bound both the snapshots visited and the blocks inspected. Shared
        # prefixes and active readers can make a snapshot release fewer blocks.
        assert self.snapshot_cache is not None
        snapshot_limit = 2 * target - len(candidates)
        block_limit = 8 * target - len(candidates)
        preview = self.snapshot_cache.preview_evictions(snapshot_limit)
        idle: dict[int, KVCacheBlock] = {}
        for block in islice(preview, block_limit):
            if block.pool is self._weak_self and not block.ref_cnt:
                idle[block.block_id] = block
                if len(idle) == remaining:
                    break
        candidates.extend(idle.values())
        return candidates


class SnapshotSharedEventQueueBlockPool(SharedEventQueueBlockPool, SnapshotBlockPool):
    """HiSparse host pool with the same eviction policy as the device pool."""

    def __init__(self, *, event_owner: BlockPool, **kwargs) -> None:
        assert isinstance(event_owner, SnapshotBlockPool)
        super().__init__(
            event_owner=event_owner, snapshot_cache=event_owner.snapshot_cache, **kwargs
        )
