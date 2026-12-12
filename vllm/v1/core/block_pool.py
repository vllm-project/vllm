# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import bisect
import weakref
from collections.abc import Callable, Iterable, Iterator, Sequence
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

        # Release-batch tracking, off unless a connector enables it (lazy CPU
        # offloading). Cached blocks that one `free_blocks` call (or one
        # `release_batch()` scope) returns to the evict-last end of the free
        # queue form a batch, kept in eviction order. A block leaves its batch
        # when the pool hands it out again or when it is released into a newer
        # batch; `touch` keeps the membership, so a block pinned for an offload
        # can later be reinserted next to its surviving batch neighbors.
        self._track_release_batches = False
        self._next_release_batch = 0
        self._open_release_batch: int | None = None
        # block_id -> (batch id, position in the batch)
        self._block_release_batch: dict[int, tuple[int, int]] = {}
        # batch id -> members in eviction order (stale entries filtered lazily)
        self._release_batch_blocks: dict[int, list[KVCacheBlock]] = {}
        self._release_batch_live: dict[int, int] = {}
        # Ids of batches with live members, ascending = release order.
        self._live_release_batches: list[int] = []
        # Outcome counters of `free_blocks_in_release_order`: where each
        # reinserted block was anchored.
        self.release_order_stats = {
            "own_batch_after": 0,
            "own_batch_before": 0,
            "older_batch_after": 0,
            "newer_batch_before": 0,
            "fallback_head": 0,
            "batch_walk_capped": 0,
        }
        # Called as fn(block, reason) for every cached block right before its
        # hashes are removed. reason: "alloc" (allocator reuse), "invalidate"
        # (`evict_blocks`) or "reset" (`reset_prefix_cache`).
        self.eviction_observer: Callable[[KVCacheBlock, str], None] | None = None
        # Called by KVCacheManager.allocate_slots as fn(required, deficit) when
        # an allocation is refused: `required` blocks were needed (including
        # the watermark) and `deficit` more free blocks would have let it fit.
        self.allocation_failure_observer: Callable[[int, int], None] | None = None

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

        ret: list[KVCacheBlock] = self.free_block_queue.popleft_n(num_blocks)

        if self._reuse_watchers:
            self._notify_reuse(ret)
        if self._track_release_batches or self.eviction_observer is not None:
            self._before_reuse(ret)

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

    def _before_reuse(self, blocks: list[KVCacheBlock]) -> None:
        """Blocks are being handed out again: drop their release-batch
        membership and report cached ones before their hashes go away."""
        observer = self.eviction_observer
        for block in blocks:
            if self._track_release_batches:
                self._drop_release_batch(block)
            if observer is not None and block.block_hash is not None:
                observer(block, "alloc")

    # ------------------------------------------------------------------
    # Release batches (lazy CPU offloading support)
    # ------------------------------------------------------------------
    def enable_release_batch_tracking(self) -> None:
        self._track_release_batches = True

    @contextmanager
    def release_batch(self) -> Iterator[None]:
        """Group every `free_blocks` call in the scope into one release batch,
        e.g. the per-group frees of one finished request."""
        if not self._track_release_batches or self._open_release_batch is not None:
            yield
            return
        self._open_release_batch = self._next_release_batch
        self._next_release_batch += 1
        try:
            yield
        finally:
            self._open_release_batch = None

    def _assign_release_batch(self, blocks: list[KVCacheBlock]) -> None:
        if self._open_release_batch is not None:
            batch = self._open_release_batch
        else:
            batch = self._next_release_batch
            self._next_release_batch += 1
        for block in blocks:
            # A re-released block leaves its older batch first.
            self._drop_release_batch(block)
            members = self._release_batch_blocks.get(batch)
            if members is None:
                members = self._release_batch_blocks[batch] = []
                live = self._live_release_batches
                if not live or live[-1] < batch:
                    live.append(batch)
                else:
                    bisect.insort(live, batch)
            self._block_release_batch[block.block_id] = (batch, len(members))
            members.append(block)
            self._release_batch_live[batch] = self._release_batch_live.get(batch, 0) + 1

    def _drop_release_batch(self, block: KVCacheBlock) -> None:
        entry = self._block_release_batch.pop(block.block_id, None)
        if entry is None:
            return
        batch = entry[0]
        live = self._release_batch_live[batch] - 1
        if live:
            self._release_batch_live[batch] = live
        else:
            del self._release_batch_live[batch]
            del self._release_batch_blocks[batch]
            live = self._live_release_batches
            i = bisect.bisect_left(live, batch)
            if i < len(live) and live[i] == batch:
                del live[i]

    def get_release_batch(self, block: KVCacheBlock) -> list[KVCacheBlock]:
        """Current members of `block`'s release batch in eviction order
        (empty if the block has none). Members may be free, pinned by a
        transfer or touched by a request; callers check what they need."""
        entry = self._block_release_batch.get(block.block_id)
        if entry is None:
            return []
        batch = entry[0]
        get = self._block_release_batch.get
        return [
            m
            for pos, m in enumerate(self._release_batch_blocks[batch])
            if get(m.block_id) == (batch, pos)
        ]

    def _in_free_queue(self, block: KVCacheBlock) -> bool:
        return block.ref_cnt == 0 and block.prev_free_block is not None

    # Max neighbouring batches inspected per reinserted block (each scan is
    # bounded by that batch's size). Keeps completion cost independent of the
    # free-queue length.
    RELEASE_BATCH_WALK_LIMIT = 64

    def _queued_member(self, batch: int, positions: range) -> KVCacheBlock | None:
        """First member of `batch` at `positions` that is still a valid member
        and is in the free queue now."""
        members = self._release_batch_blocks[batch]
        get = self._block_release_batch.get
        for i in positions:
            m = members[i]
            if get(m.block_id) == (batch, i) and self._in_free_queue(m):
                return m
        return None

    def _release_order_anchor(
        self, block: KVCacheBlock
    ) -> tuple[KVCacheBlock | None, KVCacheBlock | None, str]:
        """Where to put `block` back: (insert after, insert before, kind).

        Release batches are ordered by id (release order) and members by
        position (eviction order), which together reproduce the order in which
        the blocks entered the free queue. The anchor is the closest block in
        that order that is in the free queue now: the nearest earlier member of
        the block's own batch, else the nearest later one, else the last queued
        member of the closest older batch, else the first queued member of the
        closest newer batch. Batches are visited through the sorted list of
        live batch ids, at most RELEASE_BATCH_WALK_LIMIT per direction.
        """
        entry = self._block_release_batch.get(block.block_id)
        if entry is None:
            return None, None, "fallback_head"
        batch, pos = entry
        n = len(self._release_batch_blocks[batch])
        m = self._queued_member(batch, range(pos - 1, -1, -1))
        if m is not None:
            return m, None, "own_batch_after"
        m = self._queued_member(batch, range(pos + 1, n))
        if m is not None:
            return None, m, "own_batch_before"
        live = self._live_release_batches
        idx = bisect.bisect_left(live, batch)
        limit = self.RELEASE_BATCH_WALK_LIMIT
        lo = max(0, idx - limit)
        for j in range(idx - 1, lo - 1, -1):
            b = live[j]
            m = self._queued_member(
                b, range(len(self._release_batch_blocks[b]) - 1, -1, -1)
            )
            if m is not None:
                return m, None, "older_batch_after"
        hi = min(len(live), idx + 1 + limit)
        for j in range(idx + 1, hi):
            b = live[j]
            m = self._queued_member(b, range(len(self._release_batch_blocks[b])))
            if m is not None:
                return None, m, "newer_batch_before"
        if lo > 0 or hi < len(live):
            self.release_order_stats["batch_walk_capped"] += 1
        return None, None, "fallback_head"

    def free_blocks_in_release_order(
        self, ordered_blocks: Iterable[KVCacheBlock]
    ) -> None:
        """Release blocks pinned by a transfer, keeping their eviction priority.

        A block whose ref_cnt drops to 0 goes back at its place in release
        order (see `_release_order_anchor`): next to the closest block, of its
        own batch or of the neighbouring batches, that is in the free queue.
        This keeps the order within a batch and between batches, whether they
        completed in the same store event or in different ones. A block with
        no queued anchor (nothing tracked in the queue, or no batch) is
        prepended, as `free_blocks(evict_first=True)` does. Pass the blocks in
        eviction order.
        """
        queue = self.free_block_queue
        stats = self.release_order_stats
        for block in ordered_blocks:
            if block.is_null:
                continue
            assert block.pool is None or block.pool is self._weak_self
            block.ref_cnt -= 1
            if block.ref_cnt > 0:
                continue
            if self._track_release_batches:
                after, before, kind = self._release_order_anchor(block)
            else:
                after, before, kind = None, None, "fallback_head"
            if after is not None:
                queue.insert_after(after, block)
            elif before is not None:
                queue.insert_before(before, block)
            else:
                queue.prepend_n([block])
            stats[kind] += 1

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
                released.append(block)
        self.free_block_queue.append_n(released)

    def deprioritize_blocks(self, blocks: Iterable[KVCacheBlock]) -> None:
        """Deprioritize free blocks so they are evicted after uncached blocks
        but before normal LRU-cached blocks, in FIFO order.

        Blocks still referenced (`ref_cnt > 0`) or not in the free queue are
        left unchanged.
        """
        moved: list[KVCacheBlock] = []
        for block in blocks:
            if block.ref_cnt == 0 and block.prev_free_block is not None:
                self.free_block_queue.remove(block)
                moved.append(block)
        self.free_block_queue.insert_before_cached(moved)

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
                if block.block_hash is None or not self.enable_caching or evict_first:
                    # LIFO reuse of non-cached blocks for better GPU locality,
                    # and of cached ones when asked to evict them first.
                    blocks_to_evict_first.append(block)
                else:
                    # FIFO reuse of cached blocks for LRU eviction behavior.
                    blocks_to_evict_last.append(block)

        # Blocks to reuse first are prepended to the front of the free queue.
        self.free_block_queue.prepend_n(blocks_to_evict_first)
        # Blocks to reuse last are appended to the end of the free queue.
        self.free_block_queue.append_n(blocks_to_evict_last)
        if self._track_release_batches and blocks_to_evict_last:
            self._assign_release_batch(blocks_to_evict_last)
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
            if self.eviction_observer is not None and block.block_hash is not None:
                self.eviction_observer(block, "invalidate")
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

        if self.eviction_observer is not None:
            for block in self.blocks:
                if block.block_hash is not None:
                    self.eviction_observer(block, "reset")
        self._block_release_batch.clear()
        self._release_batch_blocks.clear()
        self._release_batch_live.clear()
        self._live_release_batches.clear()

        # Remove all hashes so that no new blocks will hit. Clear in place: a
        # new map created after the startup gc.freeze() would not be frozen.
        self.cached_block_hash_to_block.clear()
        self.cached_block_hashes_by_block.clear()
        self._unmaterialized_block_ids.clear()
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
        for block in self.free_block_queue.iter_blocks_after(None):
            if count >= limit or block.block_hash is not None:
                break
            count += 1
        return count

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
