# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable
from typing import TYPE_CHECKING

from vllm.distributed.kv_events import KVCacheEvent
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.kv_cache_interface import HostAllocationStatus

if TYPE_CHECKING:
    from vllm.config.kv_transfer import HiSparseHostPoolSession


class SharedEventQueueBlockPool(BlockPool):
    """A pool that publishes into another pool's live KV event queue.

    The owner rebinds its queue on every drain, so this reads it through the
    owner rather than holding a reference.
    """

    def __init__(self, *args, event_owner: BlockPool, **kwargs) -> None:
        self._event_owner = event_owner
        super().__init__(*args, **kwargs)

    @property
    def kv_event_queue(self) -> list[KVCacheEvent]:
        return self._event_owner.kv_event_queue

    @kv_event_queue.setter
    def kv_event_queue(self, events: list[KVCacheEvent]) -> None:
        # ``BlockPool.__init__`` seeds an empty queue and ``take_events``
        # swaps in a fresh one; both belong to the owner, which drains it.
        assert not events


class SharedHostBlockPool(SharedEventQueueBlockPool):
    """Manage a replica's prefix cache over globally numbered host blocks.

    `len(self.blocks)` spans all IDs. For usage and prefix reset, the base
    pool's `num_gpu_blocks` counts local blocks (including those pending
    return) plus the null block.
    """

    # Amortize file locking over successive decode steps.
    _LEASE_BATCH_SIZE = 16

    def __init__(
        self,
        *,
        num_host_blocks: int,
        host_pool_session: "HiSparseHostPoolSession",
        **kwargs,
    ) -> None:
        from vllm.v1.hisparse.shared_host_pool import SharedHostBlockAllocator

        # Only the null block belongs to this replica at startup. Extend the
        # list in place so the prefix cache sees every ID, without enqueuing it.
        super().__init__(num_gpu_blocks=1, **kwargs)
        self.blocks.extend(
            KVCacheBlock(i, pool=self._weak_self) for i in range(1, num_host_blocks)
        )
        self._pending_return_block_ids: list[int] = []
        self.allocator = SharedHostBlockAllocator(
            host_pool_session.directory,
            host_pool_session.dp_rank,
            host_pool_session.dp_size,
            num_host_blocks,
        )

    def ensure_free_blocks(self, required: int) -> list[int] | HostAllocationStatus:
        """Lease the missing pages and return only the IDs needed for rollback."""
        if required < 0:
            raise ValueError("Host page counts must be non-negative")
        if required >= len(self.blocks):
            self.clear_demand()
            return HostAllocationStatus.INSUFFICIENT
        missing = required - self.get_num_free_blocks()
        if missing <= 0:
            return []
        grant = self.allocator.try_acquire(
            missing, max(missing, self._LEASE_BATCH_SIZE)
        )
        if isinstance(grant, list):
            self.free_block_queue.prepend_n([self.blocks[i] for i in grant])
            self.num_gpu_blocks += len(grant)
        return grant

    def rollback_grant(self, grant: list[int]) -> None:
        """Return an unused grant if device reclamation raises before allocation."""
        # No allocation can interleave on this scheduler. Check the entire
        # batch before making any ID visible to a peer or unlinking locally.
        blocks = [self.blocks[i] for i in grant]
        if any(
            block.ref_cnt
            or block.block_hash is not None
            or block.prev_free_block is None
            or block.next_free_block is None
            for block in blocks
        ):
            raise ValueError("Only unused host blocks can be rolled back")
        self.allocator.rollback_grant(grant)
        for block in blocks:
            self.free_block_queue.remove(block)
        self.num_gpu_blocks -= len(grant)

    def prepare_reclamation(
        self, *, keep_free: int = 0, prefill_reservations: Iterable[int] = ()
    ) -> bool:
        """Isolate free blocks and report whether a batch still needs a fence."""
        if keep_free < 0:
            raise ValueError("Host page counts must be non-negative")
        if self._pending_return_block_ids:
            return True
        if not self.allocator.has_pending_recall():
            return False
        available = self.get_num_free_blocks() - keep_free
        if available > 0:
            for reserved in prefill_reservations:
                available -= reserved
                if available <= 0:
                    break
        # Always acknowledge a live ticket, even if no pages are available.
        count = self.allocator.respond_to_recall(max(0, available))
        if not count:
            return False
        blocks = self.free_block_queue.popleft_n(count)
        if self._reuse_watchers:
            self._notify_reuse(blocks)
        for block in blocks:
            assert block.ref_cnt == 0 and not block.is_null
            if self.metrics_collector is not None or block.block_hash is not None:
                self._maybe_evict_cached_block(block)
        self._pending_return_block_ids = [block.block_id for block in blocks]
        return True

    def finish_reclamation(self) -> None:
        """Publish the isolated batch to peers after the device fence succeeds."""
        if not self._pending_return_block_ids:
            raise RuntimeError("No host blocks pending return")
        self.allocator.complete_reclamation(self._pending_return_block_ids)
        self.num_gpu_blocks -= len(self._pending_return_block_ids)
        self._pending_return_block_ids = []

    def clear_demand(self) -> None:
        self.allocator.clear_demand()

    def close(self) -> None:
        self.allocator.close()
