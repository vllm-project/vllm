# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The HiSparse host pool as the primary tier of its source cache group."""

from collections import defaultdict
from collections.abc import Collection, Sequence

import numpy as np

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHashWithGroupId,
    KVCacheBlock,
    get_block_hash,
)
from vllm.v1.kv_offload.base import (
    LookupResult,
    OffloadKey,
    ReqContext,
    get_offload_group_idx,
)
from vllm.v1.request import Request


class HiSparseHostPrimary:
    """Serve the HiSparse source group's keys from the HiSparse host pool.

    The pool's ``BlockPool`` stays the only allocator and eviction policy of
    these bytes: a key is present exactly when the pool caches its block, and
    a restored block becomes a prefix hit by being cached there, with the
    pool's KV events. Chunk ids are host block ids offset by ``first_row``,
    the global row of the host region.

    Restored blocks are allocated and published between scheduler steps
    (``allocate_restores`` and ``publish_restored``), never while requests
    are being scheduled: the KV cache manager's view of the pool cannot then
    change between a request's prefix lookup and its allocation.
    """

    def __init__(
        self, block_pool: BlockPool, group_id: int, block_size: int, first_row: int
    ) -> None:
        self.block_pool = block_pool
        self.group_id = group_id
        self.block_size = block_size
        self.first_row = first_row
        # Blocks pinned by each key's in-flight reads, oldest first.
        self._reading: defaultdict[OffloadKey, list[KVCacheBlock]] = defaultdict(list)
        # Keys being restored; None until a block is allocated for them.
        self._restoring: dict[OffloadKey, KVCacheBlock | None] = {}
        self._num_unallocated = 0
        # Restored blocks to publish at the step's end, by request and then
        # by block index within the request.
        self._restored: dict[str, tuple[Request, dict[int, KVCacheBlock]]] = {}
        self._restored_keys: set[OffloadKey] = set()

    def owns(self, key: OffloadKey) -> bool:
        return get_offload_group_idx(key) == self.group_id

    def _cached_block(self, key: OffloadKey) -> KVCacheBlock | None:
        blocks = self.block_pool.get_cached_block(
            get_block_hash(BlockHashWithGroupId(key)), [self.group_id]
        )
        return None if blocks is None else blocks[0]

    def lookup(self, key: OffloadKey) -> LookupResult:
        if key in self._restoring or key in self._restored_keys:
            return LookupResult.HIT_PENDING
        if self._cached_block(key) is not None:
            return LookupResult.HIT
        return LookupResult.MISS

    def prepare_read(self, keys: Collection[OffloadKey]) -> np.ndarray:
        """Pin published blocks for a transfer out of the pool."""
        blocks = []
        for key in keys:
            block = self._cached_block(key)
            assert block is not None, "only published host blocks can be read"
            blocks.append(block)
            self._reading[key].append(block)
        self.block_pool.touch(blocks)
        return self._rows(blocks)

    def complete_read(self, keys: Collection[OffloadKey]) -> None:
        blocks = []
        for key in keys:
            reading = self._reading[key]
            blocks.append(reading.pop(0))
            if not reading:
                del self._reading[key]
        self.block_pool.free_blocks(blocks)

    def reserve_restore(self, key: OffloadKey, req_context: ReqContext) -> bool:
        """Claim ``key`` for a restore its block is allocated for later.

        Only a request's own lookups restore: publishing a block needs the
        request's tokens for its KV events. A full pool refuses the restore,
        so the request runs without it instead of waiting for space.
        """
        if req_context.get_state(Request) is None:
            return False
        if self._num_unallocated >= self.block_pool.get_num_free_blocks():
            return False
        assert key not in self._restoring
        self._restoring[key] = None
        self._num_unallocated += 1
        return True

    def allocate_restores(self, keys: Sequence[OffloadKey]) -> np.ndarray | None:
        """Allocate blocks for reserved keys, or drop them all if the pool
        cannot hold them."""
        self._num_unallocated -= len(keys)
        if len(keys) > self.block_pool.get_num_free_blocks():
            for key in keys:
                del self._restoring[key]
            return None
        blocks = self.block_pool.get_new_blocks(len(keys))
        self._restoring.update(zip(keys, blocks))
        return self._rows(blocks)

    def complete_restore(
        self, keys: Collection[OffloadKey], req_context: ReqContext, success: bool
    ) -> None:
        request = req_context.get_state(Request)
        assert request is not None
        _, restored = self._restored.setdefault(request.request_id, (request, {}))
        for key in keys:
            block = self._restoring.pop(key)
            assert block is not None
            num_tokens = req_context.get_offload_key_position(key)
            if success and num_tokens is not None:
                restored[num_tokens // self.block_size - 1] = block
                self._restored_keys.add(key)
            else:
                self.block_pool.free_blocks([block])

    def publish_restored(self) -> None:
        """Cache the blocks restored this step, so the next prefix lookup
        finds them, and release them to the pool's eviction order."""
        for request, restored in self._restored.values():
            if not restored:
                continue
            indices = sorted(restored)
            blocks = [self.block_pool.null_block] * (indices[-1] + 1)
            for index in indices:
                blocks[index] = restored[index]
            run_start = indices[0]
            for i, index in enumerate(indices):
                if i + 1 < len(indices) and indices[i + 1] == index + 1:
                    continue
                self.block_pool.cache_full_blocks(
                    request=request,
                    blocks=blocks,
                    num_cached_blocks=run_start,
                    num_full_blocks=index + 1,
                    block_size=self.block_size,
                    kv_cache_group_id=self.group_id,
                )
                if i + 1 < len(indices):
                    run_start = indices[i + 1]
            self.block_pool.free_blocks(restored[index] for index in reversed(indices))
        self._restored.clear()
        self._restored_keys.clear()

    def reset(self) -> None:
        """Drop restores in flight; reads must already have completed."""
        assert not self._reading
        for block in self._restoring.values():
            if block is not None:
                self.block_pool.free_blocks([block])
        self._restoring.clear()
        self._num_unallocated = 0
        for _, restored in self._restored.values():
            self.block_pool.free_blocks(restored.values())
        self._restored.clear()
        self._restored_keys.clear()

    def _rows(self, blocks: Sequence[KVCacheBlock]) -> np.ndarray:
        return np.fromiter(
            (self.first_row + block.block_id for block in blocks),
            dtype=np.int64,
            count=len(blocks),
        )
