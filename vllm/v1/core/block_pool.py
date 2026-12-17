# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import weakref
from collections.abc import Callable, Iterable, Sequence
from itertools import islice
from operator import attrgetter
from typing import Any

from vllm.distributed.kv_events import (
    MEDIUM_GPU,
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    KVCacheEvent,
)
from vllm.logger import init_logger
from vllm.multimodal.utils import get_mm_features_in_window
from vllm.utils.gc_utils import gc_untrack
from vllm.v1.core.checkpoint_cache import CheckpointCache
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    ExternalBlockHash,
    FreeKVCacheBlockQueue,
    KVCacheBlock,
    generate_block_hash_extra_keys,
    generate_lookahead_block_hash_extra_keys,
    get_block_hash,
    get_group_id,
    make_block_hash_with_group_id,
    maybe_convert_block_hash,
    resolve_block_hashes,
    to_event_extra_keys,
)
from vllm.v1.request import Request

logger = init_logger(__name__)
_GET_BLOCK_ID = attrgetter("block_id")


class BlockHashToBlockMap:
    """Cache of blocks that are used for prefix caching, from block hash to
    one or more cached blocks of the pool.

    Idle cached blocks stay in the free queue until a checkpoint retains them
    or the pool reuses them.

    NOTE #1: We currently don't de-duplicate the blocks in the cache,
    meaning that if a block becomes full and is cached, we don't check
    if there is already an identical block in the cache. This is because
    we want to make sure the allocated block IDs won't change so that
    block tables are append-only.
    NOTE #2: Entries hold block ids, not blocks: the cyclic GC does not track a
    dict of only bytes and ints, so cached blocks add nothing to each collection.
    """

    def __init__(self, blocks: list[KVCacheBlock]):
        self._blocks = blocks
        # Block id of one block per key.
        # Also untracked explicitly: Python 3.14+ no longer untracks dicts of
        # atomic values by itself.
        self._cache: dict[BlockHashWithGroupId, int] = gc_untrack({})
        # All block ids, in insertion order, of keys cached by several blocks.
        # Kept apart so that `_cache` holds no containers.
        self._dup_ids: dict[BlockHashWithGroupId, dict[int, None]] = {}

    def get_one_block(self, key: BlockHashWithGroupId) -> KVCacheBlock | None:
        """Gets any block with the given block hash key."""
        block_id = self._cache.get(key)
        return None if block_id is None else self._blocks[block_id]

    def insert(self, key: BlockHashWithGroupId, block: KVCacheBlock) -> None:
        """Inserts the KVCacheBlock to the cache"""
        block_id = self._cache.setdefault(key, block.block_id)
        if block_id != block.block_id:
            self._dup_ids.setdefault(key, {block_id: None})[block.block_id] = None

    def pop(self, key: BlockHashWithGroupId, block_id: int) -> KVCacheBlock | None:
        """Pops block_id from the blocks cached under key, if it is there."""
        dup_ids = self._dup_ids.get(key)
        if dup_ids is None:
            if self._cache.get(key) != block_id:
                return None
            del self._cache[key]
        else:
            if dup_ids.pop(block_id, False) is False:
                return None
            self._cache[key] = next(iter(dup_ids))
            if len(dup_ids) == 1:
                del self._dup_ids[key]
        return self._blocks[block_id]

    def __len__(self) -> int:
        return len(self._cache)

    def clear(self) -> None:
        self._cache.clear()
        self._dup_ids.clear()


class BlockPool:
    """BlockPool that manages KVCacheBlocks.
    The free queue holds idle blocks that no checkpoint needs. Cached blocks
    stay in the hash index until reuse. Admission also counts idle blocks
    that the pool can reclaim by evicting checkpoints.

    Args:
        num_gpu_blocks: The number of blocks in the pool.
        enable_caching: Whether to enable prefix caching.
        hash_block_size: The block size of which the block hashes are computed.
            The actual block size usually equals hash_block_size, but in cases
            where different KV cache groups have different block sizes, the
            actual block size can be a multiple of hash_block_size.
        enable_kv_cache_events: Whether to enable kv cache events.
        metrics_collector: Optional metrics collector for tracking block residency.
        num_hash_lookahead_tokens: Tokens after each block covered by its hash.
        medium: Storage medium reported in KV cache events.
        checkpoint_cache: Shared prefix index and eviction order.

    """

    def __init__(
        self,
        num_gpu_blocks: int,
        enable_caching: bool,
        hash_block_size: int,
        enable_kv_cache_events: bool = False,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
        medium: str = MEDIUM_GPU,
        checkpoint_cache: CheckpointCache | None = None,
    ):
        assert isinstance(num_gpu_blocks, int) and num_gpu_blocks > 0
        self.num_gpu_blocks = num_gpu_blocks
        self.medium = medium
        self.enable_caching = enable_caching
        self.hash_block_size = hash_block_size
        self.num_hash_lookahead_tokens = num_hash_lookahead_tokens
        self._weak_self = weakref.ref(self)
        # All kv-cache blocks.
        self.blocks: list[KVCacheBlock] = [
            KVCacheBlock(idx, pool=self._weak_self) for idx in range(num_gpu_blocks)
        ]
        self.free_block_queue = FreeKVCacheBlockQueue(self.blocks)

        # Cache for block lookup
        self.cached_block_hash_to_block: BlockHashToBlockMap = BlockHashToBlockMap(
            self.blocks
        )
        self.cached_block_hashes_by_block: dict[int, set[BlockHashWithGroupId]] = {}
        # Physical blocks whose cached KV/state contents are populated by the
        # current step (via CoW or forward()) and therefore not yet materialized
        # on device before this step's forward pass starts.
        self._unmaterialized_block_ids: set[int] = set()
        self.kv_transfer_req_ids: set[str] = set()

        # To represent a placeholder block with block_id=0.
        # The ref_cnt of null_block is not maintained, needs special care to
        # avoid freeing it.
        self.null_block = self.free_block_queue.popleft()
        self.null_block.is_null = True
        self.num_available_blocks = self.free_block_queue.num_free_blocks
        self.checkpoint_cache = checkpoint_cache or CheckpointCache(hash_block_size)

        self.enable_kv_cache_events = enable_kv_cache_events
        self.kv_event_queue: list[KVCacheEvent] = []

        self.metrics_collector = metrics_collector
        # Callbacks for blocks released with ``unpin_blocks`` whose contents
        # are still being read until the pool reuses them.
        self._reuse_watchers: dict[int, Callable[[KVCacheBlock], None]] = {}

    def get_cached_block(
        self, block_hash: BlockHash, kv_cache_group_ids: list[int]
    ) -> list[KVCacheBlock] | None:
        """Get the cached block by the block hash for each group in
        `kv_cache_group_ids`, or None if cache miss for any group.
        If there are duplicated blocks, we return the first block in the cache.

        Args:
            block_hash: The hash value of the block.
            kv_cache_group_ids: The ids of the KV cache groups.

        Returns:
            The cached blocks if exists, or None.

        """
        cached_blocks = []
        for group_id in kv_cache_group_ids:
            block_hash_with_group_id = make_block_hash_with_group_id(
                block_hash, group_id
            )
            block = self.cached_block_hash_to_block.get_one_block(
                block_hash_with_group_id
            )
            if not block:
                return None
            cached_blocks.append(block)
        return cached_blocks

    def new_step_starts(self) -> None:
        """Mark all blocks cached in prior steps as materialized on device."""
        self._unmaterialized_block_ids.clear()

    def is_block_unmaterialized(self, block: KVCacheBlock) -> bool:
        """Whether `block` was newly cached in the current step and does not
        yet hold materialized contents before forward()."""
        return block.block_id in self._unmaterialized_block_ids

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
        """Cache a list of full blocks for prefix caching.
        This function takes a list of blocks that will have their block hash
        metadata to be updated and cached. Given a request, it updates the
        metadata for each block and caching it in the
        `cached_block_hash_to_block`.
        The block hashes values are computed by the Request object immediately
        when it is created and when new tokens are appended.

        Args:
            request: The request to cache the blocks.
            blocks: All blocks in the request.
            num_cached_blocks: The number of blocks that are already cached.
            num_full_blocks: The number of blocks that are full and should
                be cached after this function.
            block_size: Number of tokens in each block.
            kv_cache_group_id: The id of the KV cache group.
            block_mask: Optional mask aligned with
                `blocks[num_cached_blocks:num_full_blocks]`. When provided,
                blocks where the mask is False are skipped (treated like null
                blocks). Groups such as sliding window attention use this to
                skip blocks that can never serve a prefix hit.
            materialized: Whether the blocks already hold committed KV/state
                bytes on device from an earlier step (e.g. decode states cached
                on free) and do not need to be treated as unmaterialized in the
                current step.

        """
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

            # Update and added the full block to the cache.
            block_hash_with_group_id = BlockHashWithGroupId(block_hash + group_suffix)
            if blk.block_hash is not None:
                # Appending attention KV preserves the previous prefix.
                # Mutable state is copied before it can be overwritten.
                assert (
                    blk.block_hash_num_tokens is not None
                    and blk.block_hash_num_tokens < num_hash_tokens
                )
                self._remove_cached_block_hashes(blk)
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
                    request, block_range, block_size, kv_cache_group_id
                )

    def generate_event_extra_keys(
        self, request: Request, start: int, end: int, start_mm_idx: int
    ) -> tuple[tuple[Any, ...] | None, int]:
        # Event extra keys cover the same window as the block hash.
        if self.num_hash_lookahead_tokens:
            return generate_lookahead_block_hash_extra_keys(
                request, start, end, end + self.num_hash_lookahead_tokens, start_mm_idx
            )
        return generate_block_hash_extra_keys(request, start, end, start_mm_idx)

    def get_lookahead_token_ids(self, request: Request, block_end: int) -> list[int]:
        return request.all_token_ids[
            block_end : block_end + self.num_hash_lookahead_tokens
        ]

    def emit_cached_block_events(
        self,
        request: Request,
        block_range: range,
        block_size: int,
        kv_cache_group_id: int,
    ) -> None:
        """Emit one BlockStored event for a contiguous range of cached blocks.

        In full reporting mode, external consumers such as a gateway also
        need to learn about blocks reused from the prefix cache. Each range
        has its own parent hash, even when sparse retention skipped that parent.
        """
        if not self.enable_kv_cache_events or not block_range:
            return

        hashes = resolve_block_hashes(
            request.block_hashes, self.hash_block_size, block_size
        )
        curr_mm_idx = 0
        if request.mm_features and block_range.start:
            start = block_range.start * block_size
            curr_mm_idx, _ = get_mm_features_in_window(
                request.mm_features, start, start + block_size
            )

        lora = request.lora_request
        block_hashes: list[ExternalBlockHash] = []
        extra_keys: list[tuple[Any, ...] | None] = []
        lookahead: list[list[int]] | None = (
            [] if self.num_hash_lookahead_tokens else None
        )
        for idx in block_range:
            end = (idx + 1) * block_size
            block_hashes.append(maybe_convert_block_hash(hashes[idx]))
            keys, curr_mm_idx = self.generate_event_extra_keys(
                request, idx * block_size, end, curr_mm_idx
            )
            extra_keys.append(keys)
            if lookahead is not None:
                lookahead.append(self.get_lookahead_token_ids(request, end))

        parent = (
            maybe_convert_block_hash(hashes[block_range.start - 1])
            if block_range.start
            else None
        )
        self.kv_event_queue.append(
            BlockStored(
                block_hashes=block_hashes,
                parent_block_hash=parent,
                token_ids=request.all_token_ids[
                    block_range.start * block_size : block_range.stop * block_size
                ],
                block_size=block_size,
                lora_id=lora.adapter_id if lora else None,
                medium=self.medium,
                lora_name=lora.name if lora else None,
                extra_keys=to_event_extra_keys(extra_keys),
                group_idx=kv_cache_group_id,
                session_id=request.session_id,
                lookahead_token_ids=lookahead,
            )
        )

    def cache_partial_block(
        self,
        request: Request,
        block: KVCacheBlock,
        num_tokens: int,
        kv_cache_group_id: int,
        block_size: int,
    ) -> BlockHashWithGroupId | None:
        """Register a partial prefix-cache entry for an existing block.

        A partial entry makes the block reachable at a fine-grained prefix
        boundary without allocating or copying a KV cache block. The first
        entry becomes the primary hash. Shorter prefixes are aliases tracked
        in `cached_block_hashes_by_block` so eviction removes them together.

        Args:
            request: Request whose block hashes define the prefix.
            block: Existing block that contains the prefix boundary.
            num_tokens: Prefix length in tokens. It must be a positive
                multiple of `hash_block_size` covered by the request's hashes.
            kv_cache_group_id: KV cache group that owns the entry.
            block_size: Physical block size for this group, in tokens.
                The key uses the hash at `num_tokens` even when the physical
                block spans multiple hash blocks.

        Returns:
            The prefix hash with the group ID, or `None` for a null block.

        """
        if block.is_null:
            return None

        assert block_size % self.hash_block_size == 0
        assert num_tokens % self.hash_block_size == 0
        idx = num_tokens // self.hash_block_size - 1
        assert 0 <= idx < len(request.block_hashes)
        key = make_block_hash_with_group_id(
            request.block_hashes[idx], kv_cache_group_id
        )
        if block.block_hash == key or key in self.cached_block_hashes_by_block.get(
            block.block_id, ()
        ):
            return key

        # A shorter prefix is an alias. Extending the block replaces its hashes.
        previous = block.block_hash_num_tokens
        if previous is not None and previous < num_tokens:
            self._remove_cached_block_hashes(block)
        self._insert_block_hash(key, block, num_tokens)
        if previous is None or previous < num_tokens:
            self._unmaterialized_block_ids.add(block.block_id)
        if self.enable_kv_cache_events:
            self.emit_cached_block_events(
                request, range(idx, idx + 1), self.hash_block_size, kv_cache_group_id
            )
        return key

    def _remove_cached_block_hashes(
        self, block: KVCacheBlock, *, emit_events: bool = True
    ) -> list[BlockHashWithGroupId]:
        if block.block_hash is None:
            return []

        aliases = self.cached_block_hashes_by_block.pop(block.block_id, ())
        removed = []
        for key in (block.block_hash, *aliases):
            if self.cached_block_hash_to_block.pop(key, block.block_id) is None:
                continue
            removed.append(key)
            if emit_events and self.enable_kv_cache_events:
                self.kv_event_queue.append(
                    BlockRemoved(
                        block_hashes=[maybe_convert_block_hash(get_block_hash(key))],
                        medium=self.medium,
                        group_idx=get_group_id(key),
                    )
                )
        block.reset_hash()
        return removed

    def _insert_block_hash(
        self,
        block_hash_with_group_id: BlockHashWithGroupId,
        block: KVCacheBlock,
        num_tokens: int | None,
    ) -> None:
        if block.block_hash is None:
            block.set_block_hash(block_hash_with_group_id, num_tokens=num_tokens)
            if block.prev_free_block is not None:
                self.free_block_queue.remove(block)
                self._queue_cached_blocks([block])
        elif block.block_hash != block_hash_with_group_id:
            self.cached_block_hashes_by_block.setdefault(block.block_id, set()).add(
                block_hash_with_group_id
            )
        self.cached_block_hash_to_block.insert(block_hash_with_group_id, block)

    def move_block_hashes(
        self,
        src_block: KVCacheBlock,
        dst_block: KVCacheBlock,
    ) -> None:
        """Redirect the cached prefix to a private copy of the request's tail.

        The request keeps writing to `src_block`. Prefix lookups and checkpoints
        must use `dst_block` instead. The same hashes remain cached, so moving
        them does not emit removal or store events.
        """
        assert dst_block.block_hash is None
        assert dst_block.block_id not in self.cached_block_hashes_by_block
        num_tokens = src_block.block_hash_num_tokens
        moved_hashes = self._remove_cached_block_hashes(src_block, emit_events=False)
        for block_hash in moved_hashes:
            # `num_tokens` only applies to the first (primary) insertion.
            self._insert_block_hash(block_hash, dst_block, num_tokens=num_tokens)
        if moved_hashes:
            self._unmaterialized_block_ids.add(dst_block.block_id)

        if src_block.cache_ref_cnt:
            self.checkpoint_cache.move_tail(src_block, dst_block, moved_hashes)

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        """Allocate blocks, evicting checkpoints only when the free queue runs out.

        A checkpoint can release more blocks than the allocation needs.
        Leave the excess in the free queue for subsequent allocations.

        Raises:
            ValueError: If the request exceeds available capacity, including
                blocks that can be reclaimed through eviction.

        """
        queue = self.free_block_queue
        if num_blocks > self.get_num_free_blocks():
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")

        ret = queue.popleft_n(min(num_blocks, queue.num_free_blocks))
        if missing := num_blocks - len(ret):
            reclaimed = self.checkpoint_cache.evict(missing)
            for block in reclaimed:
                self._evict_cached_block(block)
            ret.extend(reclaimed[:missing])
            queue.prepend_n(reclaimed[missing:])

        self.num_available_blocks -= num_blocks
        if self._reuse_watchers:
            self._notify_reuse(ret)
        for block in ret:
            assert block.ref_cnt == block.cache_ref_cnt == 0
            if block.block_hash is not None:
                self._evict_cached_block(block)
            block.ref_cnt = 1
            if self.metrics_collector:
                self.metrics_collector.on_block_allocated(block)
        # Return blocks in ascending block_id order so P/D KV transfers
        # coalesce contiguous (+1, +1) ranges without changing evicted victims.
        if len(ret) > 1:
            ret.sort(key=_GET_BLOCK_ID)
        return ret

    def _evict_cached_block(self, block: KVCacheBlock) -> None:
        if self.metrics_collector:
            self.metrics_collector.on_block_evicted(block)
        self._remove_cached_block_hashes(block)

    def _notify_reuse(self, blocks: Iterable[KVCacheBlock]) -> None:
        for block in blocks:
            watcher = self._reuse_watchers.pop(block.block_id, None)
            if watcher is not None:
                watcher(block)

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
        """Evict idle copies in FIFO order after empty blocks, before LRU."""
        if self.checkpoint_cache.nodes:
            # Idle copies already precede every checkpoint in allocation order.
            return
        moved = []
        for block in blocks:
            if block.pool is self._weak_self and block.prev_free_block is not None:
                self.free_block_queue.remove(block)
                moved.append(block)
        self.free_block_queue.insert_before_cached(moved)

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        """Acquire one reference to each non-null block.

        The first reader removes an idle block from available capacity.
        A checkpoint can still be evicted while a request reads its blocks,
        but the pool cannot reuse those blocks until the last reader releases
        them. Checkpoint recency is updated separately on a prefix hit.
        """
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

    def is_block_writable(self, block: KVCacheBlock) -> bool:
        """Return whether a block can be mutated by its sole owner."""
        return not block.is_null and block.ref_cnt == 1 and block.block_hash is None

    def free_blocks(self, ordered_blocks: Iterable[KVCacheBlock]) -> None:
        """Release one active reference per block.

        Args:
            ordered_blocks: Blocks in eviction priority order, first to last.

        """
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
        if cached:
            self._queue_cached_blocks(cached)
        for pool, blocks in other_pools.items():
            pool.free_blocks(blocks)

    def _queue_cached_blocks(self, blocks: list[KVCacheBlock]) -> None:
        # Reuse blocks left outside a checkpoint first. Pools without
        # checkpoints keep their usual block-level LRU order.
        if self.checkpoint_cache.nodes:
            self.free_block_queue.prepend_cached(blocks)
        else:
            self.free_block_queue.append_n(blocks)

    def evict_blocks(self, block_ids: set[int]) -> None:
        """Evict the given block IDs from the prefix cache after a failed write.

        A checkpoint can survive if another block holds the same prefix for
        the same group. Otherwise invalidate the checkpoints that depend on
        the failed block. Blocks with active readers stay allocated until
        those readers release them.
        """
        discarded: dict[int, BlockHashWithGroupId] = {}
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
                discarded[block_id] = block.block_hash
            self._evict_cached_block(block)
            if not block.ref_cnt:
                if block.prev_free_block is not None:
                    self.free_block_queue.remove(block)
                if block_id in self._reuse_watchers:
                    self.free_block_queue.append(block)
                else:
                    self.free_block_queue.prepend_n([block])

        if discarded:
            # Resolve duplicates only after removing every failed block.
            released = self.checkpoint_cache.invalidate(
                {
                    block_id: self.cached_block_hash_to_block.get_one_block(key)
                    for block_id, key in discarded.items()
                }
            )
            self.free_block_queue.prepend_cached(released)

    def reset_prefix_cache(self) -> bool:
        """Reset prefix cache. This function may be used in RLHF
        flows to invalidate prefix caching after the weights are updated,
        or used for resetting prefix caching status for benchmarking.

        Returns:
            bool: True if the prefix cache is successfully reset,
            False otherwise.

        """
        num_used_blocks = self.num_gpu_blocks - self.get_num_free_blocks()
        if num_used_blocks != 1:  # The null block is always marked as used
            logger.warning(
                "Failed to reset prefix cache because some "
                "blocks (%d) are not freed yet",
                num_used_blocks - 1,
            )
            return False

        # Remove all hashes so that no new blocks will hit. Clear in place: a
        # new map created after the startup gc.freeze() would not be frozen.
        self.cached_block_hash_to_block.clear()
        self.checkpoint_cache.clear()
        self.cached_block_hashes_by_block.clear()
        self._unmaterialized_block_ids.clear()
        if self._reuse_watchers:
            self._notify_reuse(
                [self.blocks[block_id] for block_id in list(self._reuse_watchers)]
            )

        # Preserve allocation order across reset. An offload may still need
        # the contents of a block until the allocator actually reuses it.
        for block in self.blocks:
            block.reset_hash()
            block.cache_ref_cnt = 0
            if not block.is_null and block.prev_free_block is None:
                self.free_block_queue.append(block)
        self.free_block_queue.reset_cached_head()

        if self.metrics_collector:
            self.metrics_collector.reset()

        logger.info("Successfully reset prefix cache")

        if self.enable_kv_cache_events:
            self.kv_event_queue.append(AllBlocksCleared())

        return True

    def get_num_free_blocks(self) -> int:
        """Count unused blocks, including those available through eviction."""
        return self.num_available_blocks

    def get_num_uncached_free_blocks(self, limit: int | None = None) -> int:
        """Count leading blocks available without eviction, up to the limit."""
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
        candidates = [b for b in islice(queue, target) if b.block_hash is not None]
        if target > queue.num_free_blocks:
            # Allow extra work for shared prefixes and active readers. Each
            # cached block in the free queue has already used one entry.
            limit = 2 * target
            preview = self.checkpoint_cache.iter_best_effort_eviction_candidates(
                max_checkpoints=limit - len(candidates),
                max_blocks=4 * limit - len(candidates),
            )
            candidates.extend(islice(preview, target - queue.num_free_blocks))
        return candidates

    def get_usage(self) -> float:
        """Get the KV cache usage.

        Returns:
            The KV cache usage (between 0.0 and 1.0).

        """
        # Subtract 1 to account for null block.
        total_gpu_blocks = self.num_gpu_blocks - 1
        if not total_gpu_blocks:
            return 0
        return 1.0 - (self.get_num_free_blocks() / total_gpu_blocks)

    def take_events(self) -> list[KVCacheEvent]:
        """Atomically takes all events and clears the queue.

        Returns:
            A list of KV cache events.

        """
        if not self.enable_kv_cache_events:
            return []
        events = self.kv_event_queue
        self.kv_event_queue = []
        return events
