# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import itertools
import weakref
from collections import deque
from collections.abc import Callable, Container, Iterable, Iterator, Sequence
from contextlib import contextmanager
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
from vllm.utils.math_utils import cdiv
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

# Eviction marks on referenced cached blocks, applied when their last
# reference is freed (``BlockPool._free_marks``; bit flags).
# Deprioritized (``deprioritize_blocks(..., on_last_free=True)``); a hit
# cancels it.
_MARK_DEPRIORITIZE = 1
# Low priority (``mark_low_priority``): deprioritized whatever happens in
# between; consumed by the free.
_MARK_LOW_PRIORITY = 2
# Evicted from the prefix cache (``evict_cached_blocks``); a hit does not
# cancel it.
_MARK_EVICT = 4


class BlockFreeClock:
    """When KV cache blocks were last returned to their pool.

    A KV connector that writes a newly allocated block outside the GPU stream
    order (e.g. a load issued from `schedule()` while earlier steps still run)
    needs the block to be unused by every step still in flight. With at most
    `depth` batches in flight, the steps in flight during `schedule()` are the
    last `depth - 1` non-empty steps built before it, and the frees they may
    still read or write are those made since the oldest of them was built:

    - a block freed while a step was being scheduled is not read by that
      step's forward (the invariant connector loads already rely on), and
      every step built before the oldest in-flight one has completed;
    - fenced frees (the scheduler's deferred frees, and frees of requests
      whose last step has been processed) have no GPU user left.

    The scheduler ticks the clock when `schedule()` starts, calls
    `step_built()` when a non-empty `schedule()` returns, and wraps fenced
    frees in `fenced()`. `freed_recently(block)` is then True for a block
    returned by an unfenced free since the oldest in-flight step was built
    (including during the current `schedule()`). Allocations inside
    `settled()` prefer blocks that are not `freed_recently`.

    Owned by one scheduler (one engine) and installed on its block pools
    (`BlockPool.free_clock`) only when its KV connector asks for it
    (`KVConnectorBase_V1.wants_settled_allocation`); never process-global.
    The soundness argument has been reviewed for `depth <= 2` only (no
    pipeline parallelism; async scheduling depth 2), so the scheduler refuses
    to install it for deeper pipelines.
    """

    FENCED = -1
    MAX_PROVEN_DEPTH = 2

    def __init__(self, depth: int = 2) -> None:
        if not 1 <= depth <= self.MAX_PROVEN_DEPTH:
            raise ValueError(
                f"BlockFreeClock supports at most {self.MAX_PROVEN_DEPTH} "
                f"batches in flight, got {depth}"
            )
        self.depth = depth
        self.epoch = 0
        # Epochs at which the last `depth - 1` non-empty steps were built: a
        # free at or after the oldest may still be in use by an in-flight step.
        self._boundaries: deque[int] = deque(maxlen=depth - 1)
        self._fenced = 0
        self._settled = 0

    def tick(self) -> None:
        self.epoch += 1

    def step_built(self) -> None:
        self.epoch += 1
        if self._boundaries.maxlen:
            self._boundaries.append(self.epoch)

    def stamp(self) -> int:
        return self.FENCED if self._fenced else self.epoch

    @contextmanager
    def fenced(self) -> Iterator[None]:
        """Frees inside are of blocks whose last GPU user has completed."""
        self._fenced += 1
        try:
            yield
        finally:
            self._fenced -= 1

    @contextmanager
    def settled(self) -> Iterator[None]:
        """Allocations inside prefer blocks not `freed_recently` (for a load
        the connector writes outside the GPU stream order)."""
        self._settled += 1
        try:
            yield
        finally:
            self._settled -= 1

    @property
    def wants_settled(self) -> bool:
        return self._settled > 0

    def is_recent(self, free_epoch: int) -> bool:
        return (
            free_epoch != self.FENCED
            and bool(self._boundaries)
            and free_epoch >= self._boundaries[0]
        )


class BlockHashToBlockMap:
    """Cache of blocks that are used for prefix caching, from block hash to
    one or more cached blocks of the pool.

    A cached block is a full block with a block hash that can be used
    for prefix caching.
    The cached block may be used by running requests or in the
    free_block_queue that could potentially be evicted.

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

    def contain(self, key: BlockHashWithGroupId, block_id: int) -> bool:
        """Checks whether the key maps to the given block ID."""
        dup_ids = self._dup_ids.get(key)
        if dup_ids is not None:
            return block_id in dup_ids
        return self._cache.get(key) == block_id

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
    It provides methods to allocate, free and cache the kv cache blocks. The
    free_block_queue stores the free blocks in eviction order to enable
    allocation, free, and cache eviction. The cached_block_hash_to_block
    maps between block hash and cached block to support finding cached blocks
    by their block hash.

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
        # Free block queue that constructs and manipulates a doubly linked
        # list of free blocks (including eviction candidates when caching is
        # enabled).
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

        # To represent a placeholder block with block_id=0.
        # The ref_cnt of null_block is not maintained, needs special care to
        # avoid freeing it.
        self.null_block = self.free_block_queue.popleft()
        self.null_block.is_null = True

        self.enable_kv_cache_events = enable_kv_cache_events
        self.kv_event_queue: list[KVCacheEvent] = []

        self.metrics_collector = metrics_collector
        # Callbacks for blocks released with ``unpin_blocks`` whose contents
        # are still being read until the pool reuses them.
        self._reuse_watchers: dict[int, Callable[[KVCacheBlock], None]] = {}
        # Installed by the scheduler when its KV connector asks for settled
        # allocation (see BlockFreeClock); None keeps the stock free order.
        self.free_clock: BlockFreeClock | None = None
        # Eviction marks of referenced cached blocks, applied at their last
        # free (block id -> ``_MARK_*`` flags). Only a prefix-cache policy
        # other than "stock" (``CacheConfig.prefix_cache_policy``) or its
        # retention options set any, so it stays empty on the stock path.
        self._free_marks: dict[int, int] = {}
        # Slot-packed groups (`SlotBlockPool`) only. Free blocks a slot pool
        # gave back while their slots hold cached blocks: reusing one evicts
        # those (block id -> slot pool).
        self._slot_rows: dict[int, SlotBlockPool] = {}
        # When each cached free block joined the LRU end of the free queue, on
        # a clock shared with this pool's slot pools, so a slot pool can tell
        # whose cached contents are older. None (stock): not tracked.
        self._lru_ticks: dict[int, int] | None = None
        self._lru_clock: Iterator[int] = itertools.count(1)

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
                blocks). Used by groups whose `find_longest_cache_hit` only
                consults a subset of blocks (e.g. SWA tail-window), so blocks
                that can never serve a hit stay out of the prefix-cache hash
                map.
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

        new_block_hashes = block_hashes[num_cached_blocks:]
        new_hashes: list[ExternalBlockHash] | None = (
            [] if self.enable_kv_cache_events else None
        )
        # Appended per block below: much cheaper than packing the group id each time.
        group_suffix = make_block_hash_with_group_id(BlockHash(b""), kv_cache_group_id)
        for i, blk in enumerate(new_full_blocks):
            # Some blocks may be null or masked out when enabling sparse attention
            # like sliding window attention, or Mamba models with prefix caching.
            # We skip null blocks here.
            if blk.is_null or (block_mask is not None and not block_mask[i]):
                continue
            block_hash = new_block_hashes[i]
            num_hash_tokens = (num_cached_blocks + i + 1) * block_size

            # Update and added the full block to the cache.
            block_hash_with_group_id = BlockHashWithGroupId(block_hash + group_suffix)
            if blk.block_hash is not None:
                # The only valid case where a "new full block" already has a
                # hash is partial->full promotion of the same cache block.
                assert (
                    blk.block_hash_num_tokens is not None
                    and blk.block_hash_num_tokens < num_hash_tokens
                )
                removed_hashes = self._remove_cached_block_hashes(blk)
                self._emit_block_removed_events(removed_hashes)
            self._insert_block_hash(
                block_hash_with_group_id,
                blk,
                num_tokens=num_hash_tokens,
            )
            if not materialized:
                self._unmaterialized_block_ids.add(blk.block_id)
            if new_hashes is not None:
                new_hashes.append(maybe_convert_block_hash(block_hash))

        if self.enable_kv_cache_events:
            if num_cached_blocks == 0:
                parent_block_hash: ExternalBlockHash | None = None
            else:
                parent_block_hash = maybe_convert_block_hash(
                    block_hashes[num_cached_blocks - 1]
                )

            # Calculate token range for the blocks being cached
            start_token_idx = num_cached_blocks * block_size
            end_token_idx = num_full_blocks * block_size

            # Generate extra keys for each block individually.
            # Each block may have different extra_keys (e.g., different MM
            # features, or cache_salt only for the first block).
            # Skip null/masked-out blocks to match the length of new_hashes.
            extra_keys_list: list[tuple[Any, ...] | None] = []
            lookahead_token_ids: list[list[int]] | None = (
                [] if self.num_hash_lookahead_tokens else None
            )
            curr_mm_idx = 0
            for i in range(num_cached_blocks, num_full_blocks):
                if blocks[i].is_null:
                    continue
                if block_mask is not None and not block_mask[i - num_cached_blocks]:
                    continue
                block_start = i * block_size
                block_end = block_start + block_size
                extra_keys, curr_mm_idx = self.generate_event_extra_keys(
                    request, block_start, block_end, curr_mm_idx
                )
                extra_keys_list.append(extra_keys)
                if lookahead_token_ids is not None:
                    lookahead_token_ids.append(
                        self.get_lookahead_token_ids(request, block_end)
                    )

            self.kv_event_queue.append(
                self._build_block_stored_event(
                    request,
                    block_hashes=new_hashes,
                    parent_block_hash=parent_block_hash,
                    start_token_idx=start_token_idx,
                    end_token_idx=end_token_idx,
                    block_size=block_size,
                    kv_cache_group_id=kv_cache_group_id,
                    extra_keys_list=extra_keys_list,
                    lookahead_token_ids=lookahead_token_ids,
                )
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

    def _build_block_stored_event(
        self,
        request: Request,
        block_hashes: list[ExternalBlockHash] | None,
        parent_block_hash: ExternalBlockHash | None,
        start_token_idx: int,
        end_token_idx: int,
        block_size: int,
        kv_cache_group_id: int,
        extra_keys_list: list[tuple[Any, ...] | None],
        lookahead_token_ids: list[list[int]] | None,
    ) -> BlockStored:
        """Build a `BlockStored` KV event for `request`.

        Shared by `cache_full_blocks` (newly cached blocks) and
        `emit_cached_block_events` (prefix-cache-reused blocks) so both emit
        identical event shapes for downstream consumers.
        """
        return BlockStored(
            block_hashes=block_hashes,
            parent_block_hash=parent_block_hash,
            token_ids=request.all_token_ids[start_token_idx:end_token_idx],
            block_size=block_size,
            lora_id=request.lora_request.adapter_id if request.lora_request else None,
            medium=self.medium,
            lora_name=request.lora_request.name if request.lora_request else None,
            extra_keys=to_event_extra_keys(extra_keys_list),
            group_idx=kv_cache_group_id,
            session_id=request.session_id,
            lookahead_token_ids=lookahead_token_ids,
        )

    def emit_cached_block_events(
        self,
        request: Request,
        num_cached_blocks: int,
        block_size: int,
        kv_cache_group_id: int,
    ) -> None:
        """Generate BlockStored events for blocks reused from prefix cache.

        Unlike cache_full_blocks(), this does NOT modify block state —
        the blocks are already cached. It only generates events so that
        external consumers (e.g. gateway) can learn about reused blocks.

        Args:
            request: The request whose prefix cache blocks were reused.
            num_cached_blocks: Number of blocks that were cache hits.
            block_size: Number of tokens per block.
            kv_cache_group_id: The KV cache group ID.

        """
        if not self.enable_kv_cache_events or num_cached_blocks == 0:
            return

        block_hashes = resolve_block_hashes(
            request.block_hashes, self.hash_block_size, block_size
        )

        # Collect external hashes and extra_keys for cached blocks.
        cached_hashes: list[ExternalBlockHash] = []
        extra_keys_list: list[tuple[Any, ...] | None] = []
        lookahead_token_ids: list[list[int]] | None = (
            [] if self.num_hash_lookahead_tokens else None
        )
        curr_mm_idx = 0
        for i in range(num_cached_blocks):
            block_start = i * block_size
            block_end = block_start + block_size
            cached_hashes.append(maybe_convert_block_hash(block_hashes[i]))
            extra_keys, curr_mm_idx = self.generate_event_extra_keys(
                request, block_start, block_end, curr_mm_idx
            )
            extra_keys_list.append(extra_keys)
            if lookahead_token_ids is not None:
                lookahead_token_ids.append(
                    self.get_lookahead_token_ids(request, block_end)
                )

        if not cached_hashes:
            return

        # Prefix-cache hits always form a contiguous prefix starting at block 0,
        # so the first (and thus the whole group's) parent block hash is None.
        parent_block_hash: ExternalBlockHash | None = None
        start_token_idx = 0
        end_token_idx = num_cached_blocks * block_size

        logger.debug(
            "EmitCachedBlock event: block_size=%d, "
            "num_cached_blocks=%d, parent_block_hash=%s, "
            "token_ids_len=%d, group_idx=%s",
            block_size,
            num_cached_blocks,
            parent_block_hash,
            len(request.all_token_ids[start_token_idx:end_token_idx]),
            kv_cache_group_id,
        )

        self.kv_event_queue.append(
            self._build_block_stored_event(
                request,
                block_hashes=cached_hashes,
                parent_block_hash=parent_block_hash,
                start_token_idx=start_token_idx,
                end_token_idx=end_token_idx,
                block_size=block_size,
                kv_cache_group_id=kv_cache_group_id,
                extra_keys_list=extra_keys_list,
                lookahead_token_ids=lookahead_token_ids,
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

        Prefix-cache keys normally identify full cache blocks. A partial entry
        makes an existing cache block reachable from a fine-grained prefix
        boundary inside that block without allocating or copying a new
        `KVCacheBlock`.

        The partial entry is lookup metadata owned by `block`. If `block`
        has no primary hash, the key becomes its primary hash. If the block
        already has a primary hash, the partial entry is tracked in
        `cached_block_hashes_by_block` so eviction, reset, and promotion can
        remove every hash key that points to the block.

        Args:
            request: Request whose token IDs and block hashes define the
                partial entry.
            block: Existing cache block to make reachable from the partial
                prefix boundary.
            num_tokens: Prefix length represented by the partial entry. It
                must be a positive multiple of `self.hash_block_size` and
                cannot exceed the request's computed block hashes.
            kv_cache_group_id: KV cache group that owns the partial entry.
            block_size: Cache block size for the owning group. The partial
                entry hash itself is always the prefix-chain hash at
                `num_tokens`; `block_size` must be a multiple of the hash
                block size.

        Returns:
            The hash key with group ID if a partial entry can be registered;
            otherwise `None` for null blocks.

        """
        if block.is_null:
            return None

        assert block_size % self.hash_block_size == 0
        block_hash = self._get_partial_block_hash(request, num_tokens)
        num_hash_blocks = num_tokens // self.hash_block_size
        block_hash_with_group_id = make_block_hash_with_group_id(
            block_hash, kv_cache_group_id
        )
        already_cached = block.block_hash == block_hash_with_group_id or (
            self.cached_block_hash_to_block.contain(
                block_hash_with_group_id, block.block_id
            )
        )
        newly_populated = (
            block.block_hash_num_tokens is None
            or block.block_hash_num_tokens < num_hash_blocks * self.hash_block_size
        )
        if (
            not already_cached
            and block.block_hash is not None
            and block.block_hash_num_tokens is not None
            and block.block_hash_num_tokens < num_hash_blocks * self.hash_block_size
        ):
            removed_hashes = self._remove_cached_block_hashes(block)
            self._emit_block_removed_events(removed_hashes)
        self._insert_block_hash(
            block_hash_with_group_id,
            block,
            num_tokens=num_hash_blocks * self.hash_block_size,
        )
        if newly_populated:
            self._unmaterialized_block_ids.add(block.block_id)
        if self.enable_kv_cache_events and not already_cached:
            parent_hash, block_start = self._get_partial_block_parent_hash_and_start(
                request, num_tokens
            )
            parent_block_hash = (
                maybe_convert_block_hash(parent_hash)
                if parent_hash is not None
                else None
            )
            block_end = num_tokens
            curr_mm_idx = 0
            mm_features = request.mm_features
            if block_start > 0 and mm_features:
                last_mm_pos = mm_features[-1].mm_position
                if last_mm_pos.offset + last_mm_pos.length > block_start:
                    curr_mm_idx, _ = get_mm_features_in_window(
                        mm_features, block_start, block_end
                    )
            extra_keys, _ = self.generate_event_extra_keys(
                request, block_start, block_end, curr_mm_idx
            )
            self.kv_event_queue.append(
                BlockStored(
                    block_hashes=[maybe_convert_block_hash(block_hash)],
                    parent_block_hash=parent_block_hash,
                    token_ids=request.all_token_ids[block_start:block_end],
                    block_size=block_end - block_start,
                    lora_id=request.lora_request.adapter_id
                    if request.lora_request
                    else None,
                    medium=self.medium,
                    lora_name=request.lora_request.name
                    if request.lora_request
                    else None,
                    extra_keys=to_event_extra_keys([extra_keys]),
                    group_idx=kv_cache_group_id,
                    session_id=request.session_id,
                    lookahead_token_ids=[
                        self.get_lookahead_token_ids(request, block_end)
                    ]
                    if self.num_hash_lookahead_tokens
                    else None,
                )
            )
        return block_hash_with_group_id

    def _get_partial_block_hash(
        self,
        request: Request,
        num_tokens: int,
    ) -> BlockHash:
        assert num_tokens % self.hash_block_size == 0
        num_hash_blocks = num_tokens // self.hash_block_size
        assert 0 < num_hash_blocks <= len(request.block_hashes)

        # Each hash_block_size hash chains over its full prefix, so the partial
        # entry for any group block size is the hash at that prefix boundary.
        return request.block_hashes[num_hash_blocks - 1]

    def _get_partial_block_parent_hash_and_start(
        self,
        request: Request,
        num_tokens: int,
    ) -> tuple[BlockHash | None, int]:
        num_hash_blocks = num_tokens // self.hash_block_size
        parent_hash = (
            request.block_hashes[num_hash_blocks - 2] if num_hash_blocks > 1 else None
        )
        block_start = (num_hash_blocks - 1) * self.hash_block_size
        return parent_hash, block_start

    def _remove_cached_block_hashes(
        self,
        block: KVCacheBlock,
    ) -> list[BlockHashWithGroupId]:
        # A block only has secondary hashes alongside a primary one.
        if block.block_hash is None:
            return []

        block_hashes = [block.block_hash]
        block_hashes.extend(self.cached_block_hashes_by_block.pop(block.block_id, ()))

        removed_hashes: list[BlockHashWithGroupId] = []
        for block_hash in block_hashes:
            if (
                self.cached_block_hash_to_block.pop(block_hash, block.block_id)
                is not None
            ):
                removed_hashes.append(block_hash)
        block.reset_hash()
        return removed_hashes

    def _emit_block_removed_events(
        self,
        block_hashes: list[BlockHashWithGroupId],
    ) -> None:
        if not self.enable_kv_cache_events:
            return
        for block_hash in block_hashes:
            self.kv_event_queue.append(
                BlockRemoved(
                    block_hashes=[maybe_convert_block_hash(get_block_hash(block_hash))],
                    medium=self.medium,
                    group_idx=get_group_id(block_hash),
                )
            )

    def _insert_block_hash(
        self,
        block_hash_with_group_id: BlockHashWithGroupId,
        block: KVCacheBlock,
        num_tokens: int | None,
    ) -> None:
        if block.block_hash is None:
            # A block without a hash has no entries in the cache yet.
            block.set_block_hash(block_hash_with_group_id, num_tokens=num_tokens)
        elif (
            block.block_hash == block_hash_with_group_id
            or self.cached_block_hash_to_block.contain(
                block_hash_with_group_id, block.block_id
            )
        ):
            return
        else:
            self.cached_block_hashes_by_block.setdefault(block.block_id, set()).add(
                block_hash_with_group_id
            )
        self.cached_block_hash_to_block.insert(block_hash_with_group_id, block)

    def move_block_hashes(
        self,
        src_block: KVCacheBlock,
        dst_block: KVCacheBlock,
    ) -> None:
        """Re-point `src_block`'s prefix-cache entries to `dst_block`.

        Used when the request owning `src_block` keeps writing into it
        : the prefix cache holds a private copy (`dst_block`)
        under the same hashes instead. Entries stay live; no events emitted.
        """
        assert dst_block.block_hash is None
        assert dst_block.block_id not in self.cached_block_hashes_by_block
        num_tokens = src_block.block_hash_num_tokens
        moved_hashes = self._remove_cached_block_hashes(src_block)
        for block_hash in moved_hashes:
            # `num_tokens` only applies to the first (primary) insertion.
            self._insert_block_hash(block_hash, dst_block, num_tokens=num_tokens)
        if moved_hashes:
            self._unmaterialized_block_ids.add(dst_block.block_id)
        marks = self._free_marks
        if marks and marks.get(src_block.block_id, 0) & _MARK_LOW_PRIORITY:
            # The eviction priority belongs to the cached content.
            self._clear_mark(src_block.block_id, _MARK_LOW_PRIORITY)
            marks[dst_block.block_id] = (
                marks.get(dst_block.block_id, 0) | _MARK_LOW_PRIORITY
            )

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        """Get new blocks from the free block pool.

        Note that we do not check block cache in this function.

        Args:
            num_blocks: The number of blocks to allocate.

        Returns:
            A list of new block.

        """
        if num_blocks > self.get_num_free_blocks():
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")

        clock = self.free_clock
        ret: list[KVCacheBlock] = (
            self._pop_settled(num_blocks)
            if clock is not None and clock.wants_settled
            else self.free_block_queue.popleft_n(num_blocks)
        )

        if self._reuse_watchers:
            self._notify_reuse(ret)
        if self._free_marks:
            # A mark from a block's previous life (e.g. released by
            # `unpin_blocks`) must not follow it into its next one.
            for block in ret:
                self._free_marks.pop(block.block_id, None)
        if self._slot_rows:
            for block in ret:
                slot_pool = self._slot_rows.pop(block.block_id, None)
                if slot_pool is not None:
                    slot_pool.drop_row(block.block_id)
        if self._lru_ticks:
            for block in ret:
                self._lru_ticks.pop(block.block_id, None)

        # In order to only iterate the list once, we duplicated code a bit
        if self.enable_caching:
            if self.metrics_collector:
                for block in ret:
                    self._maybe_evict_cached_block(block)
                    assert block.ref_cnt == 0
                    block.ref_cnt = 1
                    self.metrics_collector.on_block_allocated(block)
            else:
                for block in ret:
                    # Most blocks were never cached, so skip the call when possible.
                    if block.block_hash is not None:
                        self._maybe_evict_cached_block(block)
                    assert block.ref_cnt == 0
                    block.ref_cnt = 1
        else:
            for block in ret:
                assert block.ref_cnt == 0
                block.ref_cnt = 1
                if self.metrics_collector:
                    self.metrics_collector.on_block_allocated(block)
        return ret

    def freed_recently(self, block: KVCacheBlock) -> bool:
        """Whether a step still in flight may use `block`: it was returned by
        an unfenced free since the oldest in-flight step was built. Always
        False without a `free_clock` (no connector asked for one)."""
        clock = self.free_clock
        return clock is not None and clock.is_recent(block.free_epoch)

    def has_settled_free_block(self) -> bool:
        """Whether a free block is not `freed_recently` (recent ones sit at
        the front of the free queue, so this usually stops early)."""
        return any(
            not self.freed_recently(block)
            for block in self.free_block_queue.iter_blocks_after(None)
        )

    def _pop_settled(self, num_blocks: int) -> list[KVCacheBlock]:
        """Pop `num_blocks` free blocks in queue order, passing over blocks
        `freed_recently` (they sit at the front: uncached frees are reused
        LIFO). Takes recent blocks only when too few others are free; the
        connector then waits for the in-flight step before writing them."""
        queue = self.free_block_queue
        tail = queue.fake_free_list_tail
        ret: list[KVCacheBlock] = []
        recent: list[KVCacheBlock] = []
        block = queue.fake_free_list_head.next_free_block
        while len(ret) < num_blocks and block is not None and block is not tail:
            nxt = block.next_free_block
            if self.freed_recently(block):
                recent.append(block)
            else:
                queue.remove(block)
                ret.append(block)
            block = nxt
        for block in recent[: num_blocks - len(ret)]:
            queue.remove(block)
            ret.append(block)
        return ret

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

        The blocks become last-resort eviction candidates regardless of prefix
        caching: they join the tail of the free queue and count as free.
        `on_reuse` fires when `get_new_blocks` hands a block out (or the
        cache is reset), so the caller can stop reading it.
        """
        released: list[KVCacheBlock] = []
        for block in blocks:
            assert block.ref_cnt > 0 and not block.is_null
            block.ref_cnt -= 1
            self._reuse_watchers[block.block_id] = on_reuse
            if block.ref_cnt == 0:
                if self.free_clock is not None:
                    block.free_epoch = self.free_clock.stamp()
                if self._lru_ticks:
                    self._lru_ticks.pop(block.block_id, None)
                released.append(block)
        self.free_block_queue.append_n(released)

    def deprioritize_blocks(
        self, blocks: Iterable[KVCacheBlock], on_last_free: bool = False
    ) -> None:
        """Deprioritize free blocks so they are evicted after uncached blocks
        but before normal LRU-cached blocks, in FIFO order.

        Only the eviction order changes: the blocks stay cached and can be hit
        until the pool reuses them.

        Args:
            blocks: The blocks to deprioritize.
            on_last_free: Also mark referenced cached blocks, which are then
                deprioritized when their last reference is freed. A hit
                (`touch`) before that cancels the mark. Without it, blocks
                still referenced (`ref_cnt > 0`) or not in the free queue are
                left unchanged.

        """
        moved: list[KVCacheBlock] = []
        for block in blocks:
            if block.ref_cnt == 0:
                if block.prev_free_block is not None:
                    self.free_block_queue.remove(block)
                    moved.append(block)
                    if self._lru_ticks:
                        self._lru_ticks.pop(block.block_id, None)
            elif (
                on_last_free
                and self.enable_caching
                and not block.is_null
                and block.block_hash is not None
                and self._owns(block)
            ):
                self._add_mark(block.block_id, _MARK_DEPRIORITIZE)
        self.free_block_queue.insert_before_cached(moved)

    def mark_low_priority(self, blocks: Iterable[KVCacheBlock]) -> None:
        """Deprioritize referenced cached blocks when their last reference is
        freed (the lowest eviction priority, TensorRT-LLM `PAGE_PRIORITY_MIN`).

        Unlike `deprioritize_blocks(..., on_last_free=True)`, a later hit does
        not cancel the mark; the free consumes it. Free and uncached blocks are
        not marked.
        """
        if not self.enable_caching:
            return
        for block in blocks:
            if (
                not block.is_null
                and block.block_hash is not None
                and block.ref_cnt > 0
                and self._owns(block)
            ):
                self._add_mark(block.block_id, _MARK_LOW_PRIORITY)

    def evict_cached_blocks(
        self,
        blocks: Iterable[KVCacheBlock],
        exclude_block_ids: Container[int] = (),
    ) -> int:
        """Drop cached blocks from the prefix cache.

        A free block loses its hashes now and joins the uncached blocks at the
        evict-first end of the free queue; a referenced one does when its last
        reference is freed (a later hit does not cancel that). Blocks in
        `exclude_block_ids` (e.g. a pending connector hand-off) and blocks with
        a reuse watcher (their contents are still being read) are left alone.
        Unlike `evict_blocks`, a referenced block stays hit-able until then.

        Returns:
            The number of blocks evicted or marked.

        """
        if not self.enable_caching:
            return 0
        to_front: list[KVCacheBlock] = []
        seen: set[int] = set()
        for block in blocks:
            block_id = block.block_id
            if (
                block.is_null
                or block.block_hash is None
                or block_id in seen
                or block_id in exclude_block_ids
                or block_id in self._reuse_watchers
                or not self._owns(block)
            ):
                continue
            seen.add(block_id)
            if block.ref_cnt > 0:
                self._add_mark(block_id, _MARK_EVICT)
                continue
            self._free_marks.pop(block_id, None)
            self._maybe_evict_cached_block(block)
            if block.prev_free_block is not None:
                self.free_block_queue.remove(block)
                to_front.append(block)
                if self._lru_ticks:
                    self._lru_ticks.pop(block_id, None)
        self.free_block_queue.prepend_n(to_front)
        return len(seen)

    def _cached_blocks_of(
        self,
        keys: Iterable[BlockHashWithGroupId],
        exclude_block_ids: Container[int],
    ) -> list[KVCacheBlock]:
        """The blocks that currently hold `keys` (a copy-on-write may have
        moved a key since it was recorded), except excluded blocks and blocks
        with a reuse watcher."""
        blocks: list[KVCacheBlock] = []
        for key in keys:
            block = self.cached_block_hash_to_block.get_one_block(key)
            if (
                block is not None
                and block.block_id not in exclude_block_ids
                and block.block_id not in self._reuse_watchers
            ):
                blocks.append(block)
        return blocks

    def deprioritize_cached_hashes(
        self,
        keys: Iterable[BlockHashWithGroupId],
        exclude_block_ids: Container[int] = (),
    ) -> int:
        """`deprioritize_blocks(..., on_last_free=True)` for the blocks that
        currently hold `keys`. Returns how many blocks that resolved to."""
        blocks = self._cached_blocks_of(keys, exclude_block_ids)
        self.deprioritize_blocks(blocks, on_last_free=True)
        return len(blocks)

    def evict_cached_hashes(
        self,
        keys: Iterable[BlockHashWithGroupId],
        exclude_block_ids: Container[int] = (),
    ) -> int:
        """`evict_cached_blocks` for the blocks that currently hold `keys`."""
        return self.evict_cached_blocks(
            self._cached_blocks_of(keys, exclude_block_ids), exclude_block_ids
        )

    def _owns(self, block: KVCacheBlock) -> bool:
        return block.pool is None or block.pool is self._weak_self

    def _add_mark(self, block_id: int, mark: int) -> None:
        self._free_marks[block_id] = self._free_marks.get(block_id, 0) | mark

    def _clear_mark(self, block_id: int, mark: int) -> None:
        remaining = self._free_marks.get(block_id, 0) & ~mark
        if remaining:
            self._free_marks[block_id] = remaining
        else:
            self._free_marks.pop(block_id, None)

    def _maybe_evict_cached_block(self, block: KVCacheBlock) -> bool:
        """If a block is cached in `cached_block_hash_to_block`, we reset its hash
        metadata and evict it from the cache.

        Args:
            block: The block to evict.

        Returns:
            True if the block is evicted, False otherwise.

        """
        # Clean up metrics tracking first to prevent leaks
        if self.metrics_collector:
            self.metrics_collector.on_block_evicted(block)

        evicted_hashes = self._remove_cached_block_hashes(block)
        if not evicted_hashes:
            # The block doesn't have hash, eviction is not needed
            return False

        self._emit_block_removed_events(evicted_hashes)
        return True

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        """Touch a block increases its reference count by 1, and may remove
        the block from the free queue. This is used when a block is hit by
        another request with the same prefix.

        Args:
            blocks: A list of blocks to touch.

        """
        if self._free_marks:
            # A new hit means a deprioritized block is not stale after all.
            for block in blocks:
                if self._free_marks.get(block.block_id, 0) & _MARK_DEPRIORITIZE:
                    self._clear_mark(block.block_id, _MARK_DEPRIORITIZE)
        for block in blocks:
            if block.is_null:
                continue
            # ref_cnt=0 means this block is in the free list (i.e. eviction
            # candidate), so remove it.
            if block.ref_cnt == 0:
                self.free_block_queue.remove(block)
            block.ref_cnt += 1
            if self.metrics_collector:
                self.metrics_collector.on_block_accessed(block)

    def is_block_writable(self, block: KVCacheBlock) -> bool:
        """Return whether a block can be mutated by its sole owner."""
        return not block.is_null and block.ref_cnt == 1 and block.block_hash is None

    def free_blocks(
        self, ordered_blocks: Iterable[KVCacheBlock], evict_first: bool = False
    ) -> None:
        """Free a list of blocks. The blocks should be ordered by their
        eviction priority, where the first block will be evicted first.

        Args:
            ordered_blocks: A list of blocks to free ordered by their eviction
                priority.
            evict_first: Also put freed cached blocks at the front of the free
                queue, so they are evicted before other cached blocks. For
                blocks whose contents another tier already holds.

        """
        # Identify blocks with hash (LRU cache) and without it (never match APC)
        blocks_to_evict_last = []
        blocks_to_evict_first = []
        # Marked by a prefix-cache policy: low priority, then deprioritized.
        low_priority: list[KVCacheBlock] = []
        deprioritized: list[KVCacheBlock] = []
        other_pools: dict[BlockPool, list[KVCacheBlock]] = {}
        clock = self.free_clock
        marks = self._free_marks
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
                if clock is not None:
                    block.free_epoch = clock.stamp()
                mark = marks.pop(block.block_id, 0) if marks else 0
                if mark & _MARK_EVICT:
                    self._maybe_evict_cached_block(block)
                if block.block_hash is None or not self.enable_caching or evict_first:
                    # LIFO reuse of non-cached blocks for better GPU locality,
                    # and of cached ones when asked to evict them first.
                    blocks_to_evict_first.append(block)
                elif mark & _MARK_LOW_PRIORITY:
                    low_priority.append(block)
                elif mark & _MARK_DEPRIORITIZE:
                    deprioritized.append(block)
                else:
                    # FIFO reuse of cached blocks for LRU eviction behavior.
                    blocks_to_evict_last.append(block)

        if self._lru_ticks is not None:
            if blocks_to_evict_last:
                tick = next(self._lru_clock)
                for block in blocks_to_evict_last:
                    self._lru_ticks[block.block_id] = tick
            # A cached block freed to the evict-first end (a hit's tick from an
            # earlier LRU stint may remain) is reused before LRU blocks.
            for block in blocks_to_evict_first:
                self._lru_ticks.pop(block.block_id, None)
        # Blocks to reuse first are prepended to the front of the free queue.
        self.free_block_queue.prepend_n(blocks_to_evict_first)
        # Marked cached blocks go behind the uncached ones and ahead of every
        # LRU-cached block.
        if low_priority:
            self.free_block_queue.insert_before_cached(low_priority)
        if deprioritized:
            self.free_block_queue.insert_before_cached(deprioritized)
        # Blocks to reuse last are appended to the end of the free queue.
        self.free_block_queue.append_n(blocks_to_evict_last)
        for pool, blocks in other_pools.items():
            pool.free_blocks(blocks, evict_first=evict_first)

    def evict_blocks(self, block_ids: set[int]) -> None:
        """Evict blocks from the prefix cache by their block IDs.

        only evicts blocks that are currently cached (have a hash). blocks
        with ref_cnt > 0 are not freed from the block pool, only evicted
        from the prefix cache hash table.

        Args:
            block_ids: Set of block IDs to evict from cache.

        """
        for block_id in block_ids:
            assert block_id < len(self.blocks), (
                f"Invalid block_id {block_id} >= {len(self.blocks)}. "
                f"This indicates a bug in the KV connector - workers should "
                f"only report block IDs that were allocated by the scheduler."
            )
            block = self.blocks[block_id]
            self._maybe_evict_cached_block(block)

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

        for row, slot_pool in self._slot_rows.items():
            slot_pool.drop_row(row)
        self._slot_rows.clear()
        if self._lru_ticks:
            self._lru_ticks.clear()
        # Remove all hashes so that no new blocks will hit. Clear in place: a
        # new map created after the startup gc.freeze() would not be frozen.
        self.cached_block_hash_to_block.clear()
        self.cached_block_hashes_by_block.clear()
        self._unmaterialized_block_ids.clear()
        self._free_marks.clear()
        if self._reuse_watchers:
            self._notify_reuse(
                [self.blocks[block_id] for block_id in list(self._reuse_watchers)]
            )

        # Remove all hashes from all blocks.
        for block in self.blocks:
            block.reset_hash()
        self.free_block_queue.reset_cached_head()

        if self.metrics_collector:
            self.metrics_collector.reset()

        logger.info("Successfully reset prefix cache")

        if self.enable_kv_cache_events:
            self.kv_event_queue.append(AllBlocksCleared())

        return True

    def get_num_free_blocks(self) -> int:
        """Get the number of free blocks in the pool.

        Returns:
            The number of free blocks.

        """
        return self.free_block_queue.num_free_blocks

    def get_num_uncached_free_blocks(self, limit: int) -> int:
        """Count, up to `limit`, the leading uncached free blocks that
        `get_new_blocks` hands out before any cached prefix block."""
        count = 0
        slot_rows = self._slot_rows
        for block in self.free_block_queue.iter_blocks_after(None):
            if (
                count >= limit
                or block.block_hash is not None
                or (slot_rows and block.block_id in slot_rows)
            ):
                break
            count += 1
        return count

    def track_lru_ticks(self) -> Iterator[int]:
        """Start recording when cached free blocks join the LRU end (for a
        slot pool on this pool) and return the clock to share."""
        if self._lru_ticks is None:
            self._lru_ticks = {}
        return self._lru_clock

    def release_slot_row(self, block: KVCacheBlock, slot_pool: "SlotBlockPool") -> None:
        """Take back a block a `SlotBlockPool` held whose slots are all free
        but some cached: it ages in the LRU like a cached block, and reusing
        it evicts those slots (`reclaim_slot_row` takes it back on a hit)."""
        assert block.ref_cnt == 1 and block.block_hash is None
        block.ref_cnt = 0
        if self.free_clock is not None:
            block.free_epoch = self.free_clock.stamp()
        self._slot_rows[block.block_id] = slot_pool
        if self._lru_ticks is not None:
            self._lru_ticks[block.block_id] = next(self._lru_clock)
        self.free_block_queue.append(block)

    def reclaim_slot_row(self, block: KVCacheBlock) -> None:
        """Hand a block given back by `release_slot_row` to its slot pool
        again, its cached slots intact."""
        assert block.ref_cnt == 0
        del self._slot_rows[block.block_id]
        self.touch([block])

    def is_cheap_to_reuse(self, age: int | None) -> bool:
        """Whether the next block `get_new_blocks` hands out is free without
        evicting anything, or evicts cached contents that joined the LRU
        before `age` (a tick of `track_lru_ticks`'s clock; None: compare as
        the newest)."""
        queue = self.free_block_queue
        head = queue.fake_free_list_head.next_free_block
        if head is None or head is queue.fake_free_list_tail:
            return False
        if head.block_hash is None and head.block_id not in self._slot_rows:
            return True
        ticks = self._lru_ticks
        head_age = None if ticks is None else ticks.get(head.block_id)
        if head_age is None:
            # Deprioritized or released for reuse: evicted before LRU blocks.
            return True
        return age is not None and head_age < age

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


class SlotBlockPool(BlockPool):
    """The blocks of one KV cache group packed `slots_per_block` to a block of
    `parent`: slot `j` lives in parent block `j // slots_per_block`.

    Used for a group whose `KVCacheGroup.blocks_per_pool_block` is above 1
    (e.g. a small-block draft group packed into a block-outermost row).

    Parent blocks (rows) are taken on demand and given back once none of their
    slots is referenced: to the parent's evict-first end if no slot is cached,
    else to its LRU end, where reusing the block evicts the cached slots and a
    hit on one of them takes it back. A new slot is a free uncached slot of a
    held row, else a slot of a new row when that evicts nothing or older
    contents than this pool's next cached slot, else that cached slot: one LRU
    order across both pools.

    Slots are not zeroed: a row keeps its previous owner's bytes, which
    attention never reads (a position is read only once written).
    """

    def __init__(self, parent: BlockPool, slots_per_block: int) -> None:
        assert slots_per_block > 1
        # One block: slot 0 of the parent's null block is the null slot.
        super().__init__(
            num_gpu_blocks=1,
            enable_caching=parent.enable_caching,
            hash_block_size=parent.hash_block_size,
            enable_kv_cache_events=parent.enable_kv_cache_events,
            num_hash_lookahead_tokens=parent.num_hash_lookahead_tokens,
            medium=parent.medium,
        )
        self.parent = parent
        self.slots_per_block = slots_per_block
        self.num_gpu_blocks = parent.num_gpu_blocks * slots_per_block
        # Slot blocks are created with their row's first use.
        self.blocks: list[KVCacheBlock | None] = [  # type: ignore[assignment]
            self.null_block
        ] + [None] * (self.num_gpu_blocks - 1)
        # The hash map resolves cached block ids through the slot list.
        self.cached_block_hash_to_block = BlockHashToBlockMap(
            self.blocks  # type: ignore[arg-type]
        )
        # One LRU clock with the parent.
        self._lru_ticks = {}
        self._lru_clock = parent.track_lru_ticks()
        # Held rows (parent blocks) and the referenced slots in each.
        self._held: dict[int, KVCacheBlock] = {}
        self._num_used: dict[int, int] = {}
        # Rows given back with cached slots, until the parent reuses them or a
        # hit takes them back.
        self._released: dict[int, KVCacheBlock] = {}

    @property  # type: ignore[override]
    def kv_event_queue(self) -> list[KVCacheEvent]:
        # The KV cache manager drains the parent's queue.
        return self.parent.kv_event_queue

    @kv_event_queue.setter
    def kv_event_queue(self, events: list[KVCacheEvent]) -> None:
        pass

    def take_events(self) -> list[KVCacheEvent]:
        # Taken with the parent's.
        return []

    def _slots(self, row: int) -> list[KVCacheBlock]:
        start = row * self.slots_per_block
        end = start + self.slots_per_block
        if self.blocks[end - 1] is None:
            for slot_id in range(start, end):
                self.blocks[slot_id] = KVCacheBlock(slot_id, pool=self._weak_self)
        return self.blocks[start:end]  # type: ignore[return-value]

    def _take_row(self) -> None:
        (row_block,) = self.parent.get_new_blocks(1)
        row = row_block.block_id
        self._held[row] = row_block
        self._num_used[row] = 0
        slots = self._slots(row)
        assert all(
            slot.ref_cnt == 0
            and slot.block_hash is None
            and slot.prev_free_block is None
            for slot in slots
        )
        self.free_block_queue.prepend_n(slots)

    def _release_row(self, row: int) -> None:
        row_block = self._held.pop(row)
        del self._num_used[row]
        cached = False
        for slot in self._slots(row):
            self.free_block_queue.remove(slot)
            self._lru_ticks.pop(slot.block_id, None)
            cached |= slot.block_hash is not None
        if cached:
            self._released[row] = row_block
            self.parent.release_slot_row(row_block, self)
        else:
            self.parent.free_blocks([row_block])

    def _reclaim_row(self, row: int) -> None:
        row_block = self._released.pop(row)
        self.parent.reclaim_slot_row(row_block)
        self._held[row] = row_block
        self._num_used[row] = 0
        slots = self._slots(row)
        cached = [slot for slot in slots if slot.block_hash is not None]
        self.free_block_queue.prepend_n(
            [slot for slot in slots if slot.block_hash is None]
        )
        tick = next(self._lru_clock)
        for slot in cached:
            self._lru_ticks[slot.block_id] = tick
        self.free_block_queue.append_n(cached)

    def row_block(self, slot_id: int) -> KVCacheBlock | None:
        """The parent block holding `slot_id` while this pool holds it."""
        return self._held.get(slot_id // self.slots_per_block)

    def drop_row(self, row: int) -> None:
        """The parent reuses a row given back with cached slots: evict them."""
        self._released.pop(row, None)
        for slot in self._slots(row):
            self._maybe_evict_cached_block(slot)

    def freed_recently(self, block: KVCacheBlock) -> bool:
        """A slot is recent if it or its row was freed recently."""
        if super().freed_recently(block):
            return True
        if self.free_clock is None or block.is_null:
            return False
        row_block = self.row_block(block.block_id)
        return row_block is None or self.parent.freed_recently(row_block)

    def get_num_new_parent_blocks(
        self, num_new_blocks: int, touched_blocks: Sequence[KVCacheBlock]
    ) -> int:
        """Parent blocks an allocation of `num_new_blocks` slots that first
        touches `touched_blocks` takes at most."""
        free_touched = {
            block.block_id
            for block in touched_blocks
            if not block.is_null and block.ref_cnt == 0
        }
        rows = {slot_id // self.slots_per_block for slot_id in free_touched}
        released = rows & self._released.keys()
        num_free = self.free_block_queue.num_free_blocks - sum(
            slot_id // self.slots_per_block in self._held for slot_id in free_touched
        )
        return len(released) + cdiv(
            max(0, num_new_blocks - num_free), self.slots_per_block
        )

    def _has_settled_free_slot(self) -> bool:
        return any(
            not self.freed_recently(slot)
            for slot in self.free_block_queue.iter_blocks_after(None)
        )

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        ret: list[KVCacheBlock] = []
        queue = self.free_block_queue
        clock = self.free_clock
        for _ in range(num_blocks):
            head = queue.fake_free_list_head.next_free_block
            if (
                head is queue.fake_free_list_tail
                or (
                    head is not None
                    and head.block_hash is not None
                    and self.parent.is_cheap_to_reuse(
                        self._lru_ticks.get(head.block_id)
                    )
                )
                or (
                    # A load written outside the GPU stream order needs a slot
                    # no in-flight step uses: open a settled row when every
                    # free slot is in a recent one. Only a settled row helps
                    # (a recent row's slots are recent too, `freed_recently`),
                    # so do not take rows the parent can only hand out recent.
                    clock is not None
                    and clock.wants_settled
                    and not self._has_settled_free_slot()
                    and self.parent.has_settled_free_block()
                )
            ):
                self._take_row()
            (block,) = super().get_new_blocks(1)
            self._num_used[block.block_id // self.slots_per_block] += 1
            ret.append(block)
        return ret

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        newly_used: dict[int, KVCacheBlock] = {}
        for block in blocks:
            if block.is_null or block.ref_cnt:
                continue
            newly_used[block.block_id] = block
            row = block.block_id // self.slots_per_block
            if row in self._released:
                self._reclaim_row(row)
        super().touch(blocks)
        for slot_id in newly_used:
            self._num_used[slot_id // self.slots_per_block] += 1

    def free_blocks(
        self, ordered_blocks: Iterable[KVCacheBlock], evict_first: bool = False
    ) -> None:
        blocks = list(ordered_blocks)
        num_frees: dict[int, int] = {}
        for block in blocks:
            if not block.is_null and block.pool is self._weak_self:
                num_frees[block.block_id] = num_frees.get(block.block_id, 0) + 1
        emptied: list[int] = []
        for slot_id, count in num_frees.items():
            slot = self.blocks[slot_id]
            assert slot is not None and slot.ref_cnt >= count
            if slot.ref_cnt == count:
                row = slot_id // self.slots_per_block
                self._num_used[row] -= 1
                if not self._num_used[row]:
                    emptied.append(row)
        super().free_blocks(blocks, evict_first=evict_first)
        for row in emptied:
            self._release_row(row)

    def evict_blocks(self, block_ids: set[int]) -> None:
        for block_id in block_ids:
            block = self.blocks[block_id]
            if block is not None:
                self._maybe_evict_cached_block(block)

    def reset_prefix_cache(self) -> bool:
        if self._held:
            logger.warning(
                "Failed to reset prefix cache because %d packed blocks are in use",
                sum(self._num_used.values()),
            )
            return False
        for row, row_block in list(self._released.items()):
            self.drop_row(row)
            self.parent._slot_rows.pop(row_block.block_id, None)
        self.cached_block_hash_to_block.clear()
        self.cached_block_hashes_by_block.clear()
        self._unmaterialized_block_ids.clear()
        self._lru_ticks.clear()
        return True

    def get_num_uncached_free_blocks(self, limit: int) -> int:
        # Slots come with rows: count the parent's.
        return self.parent.get_num_uncached_free_blocks(limit)

    def get_usage(self) -> float:
        return self.parent.get_usage()
