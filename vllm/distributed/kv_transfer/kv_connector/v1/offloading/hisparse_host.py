# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The HiSparse host pool as the primary tier of its source cache group."""

import threading
from collections import defaultdict
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass

import numpy as np

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    resolve_block_hashes,
)
from vllm.v1.kv_offload.base import (
    LookupResult,
    OffloadKey,
    ReqContext,
    get_offload_block_hash,
    get_offload_group_idx,
    make_offload_key,
)
from vllm.v1.request import Request


@dataclass(slots=True)
class _Restore:
    request: Request
    end_token: int
    block: KVCacheBlock | None = None


class HiSparseHostPrimary:
    """Serve the HiSparse source group's keys from the HiSparse host pool.

    The pool's `BlockPool` stays the only allocator and eviction policy of
    these bytes: a key is present exactly when the pool caches its block, and
    a restored block becomes a prefix hit by being cached there, with the
    pool's KV events. A key's row is its host block id.

    The scheduler's KV cache manager uses the pool without the tiering
    manager's lock, so only the scheduler thread may change it.
    """

    def __init__(
        self,
        block_pool: BlockPool,
        group_id: int,
        block_size: int,
        request_of: Callable[[str], Request | None],
    ) -> None:
        self.block_pool = block_pool
        self.group_id = group_id
        self.block_size = block_size
        self._request_of = request_of
        self._thread_id = threading.get_ident()
        # Blocks pinned by each key's reads, oldest first.
        self._reading: defaultdict[OffloadKey, list[KVCacheBlock]] = defaultdict(list)
        # Read pins released off the scheduler thread, freed at step end.
        self._released: list[KVCacheBlock] = []
        # Whether a lookup off the scheduler thread found a key it could not pin.
        self._deferred_lookup = False
        self._restoring: dict[OffloadKey, _Restore] = {}
        self._num_unallocated = 0
        # Finished restores: key, success, and the event a failed write's
        # block waits on before it can be reused.
        self._landed: list[tuple[OffloadKey, bool, threading.Event | None]] = []
        self._failed_writes: list[tuple[KVCacheBlock, threading.Event]] = []
        # Published restores, held until their request has computed them.
        self._held: dict[str, list[_Restore]] = {}
        # Published blocks of each request already handed to the tiers.
        self._num_stored: dict[str, int] = {}

    def owns(self, key: OffloadKey) -> bool:
        return get_offload_group_idx(key) == self.group_id

    def keys_of(
        self, request: Request, start_block: int, end_block: int
    ) -> list[OffloadKey]:
        hashes = resolve_block_hashes(
            request.block_hashes, self.block_pool.hash_block_size, self.block_size
        )
        return [
            make_offload_key(hashes[block_idx], self.group_id)
            for block_idx in range(start_block, end_block)
        ]

    def _on_scheduler_thread(self) -> bool:
        return threading.get_ident() == self._thread_id

    def _cached_block(self, key: OffloadKey) -> KVCacheBlock | None:
        blocks = self.block_pool.get_cached_block(
            BlockHash(get_offload_block_hash(key)), [self.group_id]
        )
        return None if blocks is None else blocks[0]

    def lookup(self, key: OffloadKey) -> LookupResult:
        if key in self._restoring:
            return LookupResult.HIT_PENDING
        if self._cached_block(key) is None:
            return LookupResult.MISS
        if self._on_scheduler_thread():
            return LookupResult.HIT
        self._deferred_lookup = True
        return LookupResult.HIT_PENDING

    def can_restore_for(self, req_id: str) -> bool:
        """Only a scheduled request can restore: publishing a restored block
        needs the request's tokens for its KV events."""
        return self._request_of(req_id) is not None

    def prepare_read(self, keys: Collection[OffloadKey]) -> np.ndarray:
        """Pin published blocks for a transfer out of the pool."""
        assert self._on_scheduler_thread()
        blocks = []
        for key in keys:
            block = self._cached_block(key)
            assert block is not None, "only published host blocks can be read"
            blocks.append(block)
            self._reading[key].append(block)
        self.block_pool.touch(blocks)
        return self._rows(blocks)

    def complete_read(self, keys: Collection[OffloadKey]) -> None:
        for key in keys:
            reading = self._reading[key]
            self._released.append(reading.pop(0))
            if not reading:
                del self._reading[key]

    def reserve_restores(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> bool:
        """Claim every one of `keys` for a restore, or none of them.

        Blocks are allocated when the restore is submitted. A pool without
        room refuses, so the request runs without the restore instead of
        waiting for space.
        """
        request = self._request_of(req_context.req_id)
        if request is None or not self._on_scheduler_thread():
            return False
        free = self.block_pool.get_num_free_blocks()
        if self._num_unallocated + len(keys) > free:
            return False
        for key in keys:
            end_token = req_context.get_offload_key_position(key)
            assert end_token is not None and key not in self._restoring
            self._restoring[key] = _Restore(request, end_token)
        self._num_unallocated += len(keys)
        return True

    def cancel_restores(self, keys: Collection[OffloadKey]) -> None:
        for key in keys:
            restore = self._restoring.pop(key)
            assert restore.block is None
        self._num_unallocated -= len(keys)

    def allocate_restores(self, keys: Collection[OffloadKey]) -> np.ndarray | None:
        """Allocate blocks for reserved keys, or drop them all if the pool
        cannot hold them."""
        self._num_unallocated -= len(keys)
        if len(keys) > self.block_pool.get_num_free_blocks():
            for key in keys:
                del self._restoring[key]
            return None
        blocks = self.block_pool.get_new_blocks(len(keys))
        for key, block in zip(keys, blocks):
            self._restoring[key].block = block
        return self._rows(blocks)

    def complete_restore(
        self,
        keys: Collection[OffloadKey],
        success: bool,
        release: threading.Event | None = None,
    ) -> None:
        """Record finished restores. A failed one whose `release` is unset
        may still be written to, so its block is reused only once it is."""
        self._landed.extend((key, success, release) for key in keys)

    def take_new_published(
        self, request: Request, blocks: Sequence[KVCacheBlock], first_new: int
    ) -> tuple[list[OffloadKey], list[int], int]:
        """Keys and end tokens of the request's published `blocks` not handed
        to the tiers yet, and how many were cached before this publication.

        Blocks before `first_new` were already cached.
        """
        req_id = request.request_id
        start = self._num_stored.get(req_id, 0)
        self._num_stored[req_id] = max(start, len(blocks))
        keys = []
        for block in blocks[start:]:
            assert block.block_hash is not None
            keys.append(OffloadKey(block.block_hash))
        positions = [
            (block_idx + 1) * self.block_size
            for block_idx in range(start, start + len(keys))
        ]
        return keys, positions, max(first_new - start, 0)

    def on_request_removed(self, req_id: str) -> None:
        self._num_stored.pop(req_id, None)
        held = self._held.pop(req_id, None)
        if held:
            self._free(restore.block for restore in held)

    def on_schedule_end(self) -> dict[str, list[OffloadKey]]:
        assert self._on_scheduler_thread()
        self._deferred_lookup = False
        if self._released:
            self.block_pool.free_blocks(self._released)
            self._released = []
        for req_id, held in list(self._held.items()):
            computed = held[0].request.num_computed_tokens
            if computed >= held[-1].end_token:
                del self._held[req_id]
                self._free(restore.block for restore in held)
        self._free_released_writes()

        failed: dict[str, list[OffloadKey]] = {}
        restored: dict[str, list[_Restore]] = {}
        for key, success, release in self._landed:
            restore = self._restoring.pop(key)
            request_id = restore.request.request_id
            if success:
                restored.setdefault(request_id, []).append(restore)
                continue
            failed.setdefault(request_id, []).append(key)
            self._free_written(restore, release)
        self._landed = []
        for request_id, restores in restored.items():
            self._publish(restores)
            held = self._held.setdefault(request_id, [])
            held.extend(restores)
            held.sort(key=lambda restore: restore.end_token)
        return failed

    def _publish(self, restores: list[_Restore]) -> None:
        """Cache restored blocks, so the request's next prefix lookup finds
        them."""
        request = restores[0].request
        by_index: dict[int, KVCacheBlock] = {}
        for restore in restores:
            assert restore.block is not None
            by_index[restore.end_token // self.block_size - 1] = restore.block
        indices = sorted(by_index)
        blocks = [self.block_pool.null_block] * (indices[-1] + 1)
        for index in indices:
            blocks[index] = by_index[index]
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
                materialized=True,
            )
            if i + 1 < len(indices):
                run_start = indices[i + 1]

    def _free_written(self, restore: _Restore, release: threading.Event | None):
        assert restore.block is not None
        if release is None or release.is_set():
            self.block_pool.free_blocks([restore.block])
        else:
            self._failed_writes.append((restore.block, release))

    def _free_released_writes(self) -> None:
        still_written = []
        for block, event in self._failed_writes:
            if event.is_set():
                self.block_pool.free_blocks([block])
            else:
                still_written.append((block, event))
        self._failed_writes = still_written

    def _free(self, blocks) -> None:
        self.block_pool.free_blocks(
            [block for block in blocks if block is not None][::-1]
        )

    def has_pending_work(self) -> bool:
        return (
            bool(self._released or self._landed or self._failed_writes)
            or self._deferred_lookup
        )

    def reset(self) -> None:
        for blocks in self._reading.values():
            self._released.extend(blocks)
        self._reading.clear()
        for key, success, release in self._landed:
            restore = self._restoring.pop(key)
            if success:
                self._free([restore.block])
            else:
                self._free_written(restore, release)
        self._landed = []
        self._free(restore.block for restore in self._restoring.values())
        self._restoring.clear()
        self._num_unallocated = 0
        self._free_released_writes()
        for held in self._held.values():
            self._free(restore.block for restore in held)
        self._held.clear()
        self._num_stored.clear()
        self.block_pool.free_blocks(self._released)
        self._released = []
        self._deferred_lookup = False

    def _rows(self, blocks: Sequence[KVCacheBlock]) -> np.ndarray:
        return np.fromiter(
            (block.block_id for block in blocks), dtype=np.int64, count=len(blocks)
        )
