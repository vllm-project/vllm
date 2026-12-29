# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections.abc import Iterable
from itertools import islice
from typing import TYPE_CHECKING

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
)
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
    snapshot_cache: SnapshotCache | None = None

    def retain_cache_blocks(self, blocks: Iterable[KVCacheBlock]) -> None:
        """Keep snapshot blocks off the free queue without pinning capacity."""
        for block in blocks:
            if block.prev_free_block is not None:
                self.free_block_queue.remove(block)
            block.cache_ref_cnt += 1

    def release_cache_blocks(self, blocks: Iterable[KVCacheBlock]) -> None:
        """Return idle blocks to the free queue after the last snapshot."""
        for block in blocks:
            assert block.cache_ref_cnt > 0
            block.cache_ref_cnt -= 1
            # Copied or invalidated blocks already lost their hashes.
            if block.total_ref_cnt == 0 and block.block_hash is not None:
                self.free_block_queue.append(block)

    def _insert_block_hash(
        self,
        block_hash_with_group_id: BlockHashWithGroupId,
        block: KVCacheBlock,
        num_tokens: int | None,
    ) -> None:
        if block.block_hash is None:
            self.free_block_queue.move_to_end(block)
        super()._insert_block_hash(block_hash_with_group_id, block, num_tokens)

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        """Allocate from the free queue, keeping excess eviction returns for later."""
        queue = self.free_block_queue
        if queue.num_free_blocks < num_blocks <= self.get_num_free_blocks():
            assert self.snapshot_cache is not None
            self.snapshot_cache.evict(self, num_blocks)
        return super().get_new_blocks(num_blocks)

    def refresh_cached_block(self, block_hash: BlockHash, block: KVCacheBlock) -> None:
        super().refresh_cached_block(block_hash, block)
        if self.snapshot_cache is not None:
            self.snapshot_cache.touch(block_hash)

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

    def get_blocks_near_eviction(self, limit: int) -> list[KVCacheBlock]:
        """Continue with an estimate of the blocks that eviction will release."""
        limit = min(limit, self.get_num_free_blocks())
        blocks = super().get_blocks_near_eviction(limit)
        remaining = limit - len(blocks)
        if not remaining:
            return blocks

        # Active readers and shared prefixes can take several visits to free a block.
        assert self.snapshot_cache is not None
        num_visits = 8 * limit - len(blocks)
        preview = self.snapshot_cache.preview_evictions(num_visits)
        refs: dict[int, int] = {}
        for block in islice(preview, num_visits):
            if block.pool is not self._weak_self or block.ref_cnt:
                continue
            bid = block.block_id
            refs[bid] = refs.get(bid, block.cache_ref_cnt) - 1
            if refs[bid] == 0:
                blocks.append(block)
                remaining -= 1
                if not remaining:
                    break
        return blocks


class SnapshotSharedEventQueueBlockPool(SharedEventQueueBlockPool, SnapshotBlockPool):
    """HiSparse host pool with the same eviction policy as the device pool."""

    def __init__(self, *, event_owner: BlockPool, **kwargs) -> None:
        assert isinstance(event_owner, SnapshotBlockPool)
        super().__init__(event_owner=event_owner, **kwargs)
        self.snapshot_cache = event_owner.snapshot_cache
