# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import weakref
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence, Set
from functools import partial
from itertools import count
from typing import Any

from vllm.config.cache import SlabSharingPreference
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
    FreeKVCacheSlabQueue,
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
    A cached block may be referenced by running requests or available for eviction.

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


class SlabPool:
    """Equal slabs of KV cache memory. A block pool takes slabs whole and cuts
    them into its own number of blocks.

    A slab is free once none of its blocks is referenced, and keeps its cached
    blocks until it is taken again.
    """

    def __init__(self, num_slabs: int):
        self.slabs = [KVCacheBlock(idx) for idx in range(num_slabs)]
        # Number of referenced blocks and of cached blocks in each slab.
        self.ref_counts = [0] * num_slabs
        self.cached_counts = [0] * num_slabs
        self.release_order = count(1)
        self.last_release = [0] * num_slabs
        # The free slabs in eviction order.
        self.free_slab_queue = FreeKVCacheSlabQueue(self.slabs)
        # Slab 0 is never taken: every pool's block 0 is the null block.
        self.free_slab_queue.popleft()
        self.block_pools: list[BlockPool] = []
        # Generation of the last whole-slab allocation at each physical slab ID.
        self.allocation_epoch = 0
        self.last_allocation: list[int] = [0] * num_slabs
        self.kv_event_queue: list[KVCacheEvent] = []

    def get_num_free_slabs(self) -> int:
        return self.free_slab_queue.num_free_slabs

    def peek_free_slab(
        self, excluding: Set[int], *, allow_eviction: bool = True
    ) -> KVCacheBlock | None:
        """Find the first unselected free slab without claiming it."""
        for slab in self.free_slab_queue:
            if slab.block_id not in excluding:
                if not allow_eviction and (
                    self.cached_counts[slab.block_id]
                    or any(
                        pool.has_pending_readers(slab.block_id)
                        for pool in self.block_pools
                    )
                ):
                    return None
                return slab
        return None

    def get_num_uncached_free_slabs(self, limit: int) -> int:
        """Count up to `limit` slabs that can be claimed without eviction."""
        count = 0
        for slab in self.free_slab_queue:
            if count >= limit or self.cached_counts[slab.block_id]:
                break
            count += 1
        return count

    def block_uncached(self, slab_id: int, pool: "BlockPool") -> None:
        """Prefer an empty free slab unless a released block is still being read."""
        self.cached_counts[slab_id] -= 1
        slab = self.slabs[slab_id]
        if (
            self.cached_counts[slab_id] == 0
            and slab.prev_free_block is not None
            and not pool.has_pending_readers(slab_id)
        ):
            self.free_slab_queue.remove(slab)
            self.free_slab_queue.prepend_n([slab])

    def claim(self, num_refs: int, slab: KVCacheBlock | None = None) -> KVCacheBlock:
        """Claim `slab`, or the next free slab, with `num_refs` blocks referenced."""
        if slab is None:
            slab = self.free_slab_queue.popleft()
        else:
            self.free_slab_queue.remove(slab)
        slab_id = slab.block_id
        for pool in self.block_pools:
            pool._drop_blocks(slab_id)
        self.allocation_epoch += 1
        self.last_allocation[slab_id] = self.allocation_epoch
        assert self.ref_counts[slab_id] == 0
        self.ref_counts[slab_id] = num_refs
        return slab

    def hold(self, slab_id: int) -> None:
        """Reference one more block of a slab, which is free no longer."""
        if self.ref_counts[slab_id] == 0:
            self.free_slab_queue.remove(self.slabs[slab_id])
        self.ref_counts[slab_id] += 1

    def release(
        self,
        slab_ids: Iterable[int],
        evict_first: bool = False,
        evict_last: bool = False,
    ) -> None:
        """Drop one reference per ID and queue newly idle slabs in input order."""
        first: list[KVCacheBlock] = []
        last: list[KVCacheBlock] = []
        for slab_id in slab_ids:
            self.ref_counts[slab_id] -= 1
            if self.ref_counts[slab_id]:
                continue
            for pool in self.block_pools:
                pool._on_slab_idle(slab_id)
            if evict_last or (self.cached_counts[slab_id] and not evict_first):
                last.append(self.slabs[slab_id])
            else:
                first.append(self.slabs[slab_id])
        self.free_slab_queue.prepend_n(first)
        self.free_slab_queue.append_n(last)


class BlockPool:
    """BlockPool that manages KVCacheBlocks.
    It provides methods to allocate, free and cache the kv cache blocks. The
    slab pool's free queue stores the free slabs in eviction order to enable
    allocation, free, and cache eviction. The cached_block_hash_to_block
    maps between block hash and cached block to support finding cached blocks
    by their block hash.

    Blocks are taken in whole slabs of `slab_pool`.

    Args:
        num_gpu_blocks: The number of slabs in the pool.
        enable_caching: Whether to enable prefix caching.
        hash_block_size: The block size of which the block hashes are computed.
            The actual block size usually equals hash_block_size, but in cases
            where different KV cache groups have different block sizes, the
            actual block size can be a multiple of hash_block_size.
        enable_kv_cache_events: Whether to enable kv cache events.
        metrics_collector: Optional metrics collector for tracking block residency.
        num_hash_lookahead_tokens: Tokens after each block covered by its hash.
        medium: Storage medium reported in KV cache events.
        slab_pool: The slabs to take blocks from, its own by default.
        blocks_per_slab: The number of blocks a slab holds.
        slab_sharing_preference: Which free blocks of held slabs `get_new_blocks` may
            hand out, see `CacheConfig.slab_sharing_preference`.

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
        *,
        slab_pool: SlabPool | None = None,
        blocks_per_slab: int = 1,
        slab_sharing_preference: SlabSharingPreference = "exclusive",
    ):
        assert isinstance(num_gpu_blocks, int) and num_gpu_blocks > 0
        self.num_gpu_blocks = num_gpu_blocks
        self.blocks_per_slab = blocks_per_slab
        self.slab_sharing_preference = slab_sharing_preference
        self.slab_pool = slab_pool or SlabPool(num_gpu_blocks)
        self.slab_pool.block_pools.append(self)
        self.medium = medium
        self.enable_caching = enable_caching
        self.hash_block_size = hash_block_size
        self.num_hash_lookahead_tokens = num_hash_lookahead_tokens
        self._weak_self = weakref.ref(self)
        # All kv-cache blocks.
        self.blocks: list[KVCacheBlock] = [
            KVCacheBlock(idx, pool=self._weak_self)
            for idx in range(num_gpu_blocks * blocks_per_slab)
        ]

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
        self.null_block = self.blocks[0]
        self.null_block.is_null = True

        self.enable_kv_cache_events = enable_kv_cache_events

        self.metrics_collector = metrics_collector
        # One-shot callbacks for unpinned blocks, keyed by block ID.
        self._reuse_watchers: dict[int, Callable[[KVCacheBlock], None]] = {}
        self._assigned_slab_ids: set[int] = set()
        # Clean blocks first; cached and watched blocks share release order.
        # Values are (requires_eviction, release_age).
        self._candidates: OrderedDict[int, tuple[bool, int]] = OrderedDict()
        # Preserve individual release ages while a slab is idle.
        self._idle_block_order: dict[int, dict[int, int]] = {}

    def new_group_pool(
        self,
        blocks_per_slab: int,
        slab_sharing_preference: SlabSharingPreference | None = None,
    ) -> "BlockPool":
        """Create a group-local block pool backed by the same physical slabs."""
        return BlockPool(
            self.num_gpu_blocks,
            self.enable_caching,
            self.hash_block_size,
            self.enable_kv_cache_events,
            self.metrics_collector,
            self.num_hash_lookahead_tokens,
            self.medium,
            slab_pool=self.slab_pool,
            blocks_per_slab=blocks_per_slab,
            slab_sharing_preference=slab_sharing_preference
            or self.slab_sharing_preference,
        )

    @property
    def kv_event_queue(self) -> list[KVCacheEvent]:
        return self.slab_pool.kv_event_queue

    @kv_event_queue.setter
    def kv_event_queue(self, events: list[KVCacheEvent]) -> None:
        self.slab_pool.kv_event_queue = events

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
        if (candidate := self._candidates.pop(block.block_id, None)) is not None:
            self._enqueue_candidates(((block.block_id, candidate[1]),))
        self.slab_pool.block_uncached(block.block_id // self.blocks_per_slab, self)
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
            if (candidate := self._candidates.pop(block.block_id, None)) is not None:
                self._enqueue_candidates(((block.block_id, candidate[1]),))
            self.slab_pool.cached_counts[block.block_id // self.blocks_per_slab] += 1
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

    def get_new_blocks(
        self, num_blocks: int, req_last_block: KVCacheBlock | None = None
    ) -> list[KVCacheBlock]:
        """Prefer the next contiguous free block, then apply the sharing policy."""
        assert req_last_block is None or req_last_block.pool is self._weak_self
        block_ids, _ = self.select_blocks(num_blocks, req_last_block, {}, set())
        if len(block_ids) < num_blocks:
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")
        self.claim(block_ids)
        return [self.blocks[i] for i in block_ids]

    def protect_hits(
        self, hits: Sequence[KVCacheBlock]
    ) -> tuple[dict[int, None], set[int]]:
        """Return the free hit IDs in first-touch order and the idle slabs they
        reopen."""
        protected_hit_ids = dict.fromkeys(
            block.block_id for block in hits if not (block.ref_cnt or block.is_null)
        )
        k = self.blocks_per_slab
        slab_ids = {
            i // k for i in protected_hit_ids if not self.slab_pool.ref_counts[i // k]
        }
        return protected_hit_ids, slab_ids

    def select_blocks(
        self,
        count: int,
        last: KVCacheBlock | None,
        protected_hit_ids: Collection[int],
        selected_slab_ids: Set[int],
        group_selected_slab_ids: Set[int] = frozenset(),
        keep_free: int = 0,
    ) -> tuple[list[int], set[int]]:
        """Select writable IDs using this group's hit slabs and unreserved slabs.
        "exclusive" uses free blocks of held slabs before the last `keep_free`
        free slabs.

        Return the IDs and newly selected slabs. Fewer IDs mean capacity ran out.
        """
        if not count:
            return [], set()
        k = self.blocks_per_slab
        candidates = self._candidates
        if protected_hit_ids:
            candidates = candidates.copy()
            self._enqueue_candidates(
                (
                    (i, age)
                    for slab_id in dict.fromkeys(i // k for i in protected_hit_ids)
                    if slab_id in group_selected_slab_ids
                    for i, age in self._idle_block_order[slab_id].items()
                ),
                candidates=candidates,
            )
            for i in protected_hit_ids:
                candidates.pop(i, None)
        selected_block_ids: set[int] = set()
        block_ids: list[int] = []
        already_selected_slabs = set(selected_slab_ids)

        def take_block(
            i: int | None = None,
            *,
            allow_eviction: bool = False,
            if_oldest: bool = True,
        ) -> Sequence[int] | None:
            if i is None:
                i = next((i for i in candidates if i not in selected_block_ids), None)
            if i is None or i not in candidates or i in selected_block_ids:
                return None
            evict, age = candidates[i]
            if evict:
                if not allow_eviction:
                    return None
                slab = self.slab_pool.peek_free_slab(excluding=already_selected_slabs)
                if (
                    if_oldest
                    and slab is not None
                    and age >= self.slab_pool.last_release[slab.block_id]
                ):
                    return None
            return (i,)

        def take_successor(**kwargs) -> Sequence[int] | None:
            if last is None or (last.block_id + 1) % k == 0:
                return None
            return take_block(last.block_id + 1, **kwargs)

        def take_slab(*, allow_eviction: bool = False) -> Sequence[int] | None:
            slab = self.slab_pool.peek_free_slab(
                excluding=already_selected_slabs, allow_eviction=allow_eviction
            )
            if slab is None:
                return None
            already_selected_slabs.add(slab.block_id)
            start = slab.block_id * k
            return range(start, start + min(k, count - len(block_ids)))

        def take_spare_slab(*, allow_eviction: bool = False) -> Sequence[int] | None:
            num_free = self.slab_pool.get_num_free_slabs() - len(already_selected_slabs)
            if num_free <= keep_free:
                return None
            return take_slab(allow_eviction=allow_eviction)

        successor = take_successor
        evict_block = partial(take_block, allow_eviction=True)
        evict_slab = partial(take_slab, allow_eviction=True)
        if self.slab_sharing_preference == "exclusive":
            # Free blocks of slabs other requests hold come after spare slabs:
            # sharing a slab keeps it from being freed whole, which slab-sized
            # groups need. The request's own slab is continued first.
            policy = [
                successor,
                partial(take_successor, allow_eviction=True, if_oldest=False),
                take_spare_slab,
                partial(take_spare_slab, allow_eviction=True),
                take_block,
                evict_block,
                take_slab,
                evict_slab,
            ]
        else:
            policy = [successor, take_block, take_slab, evict_block, evict_slab]

        while len(block_ids) < count:
            for attempt in policy:
                selected = attempt()
                if selected is None:
                    continue
                block_ids.extend(selected)
                selected_block_ids.update(selected)
                last = self.blocks[selected[-1]]
                break
            else:
                break
        return block_ids, already_selected_slabs - selected_slab_ids

    def claim(
        self, block_ids: Sequence[int], hits: Sequence[KVCacheBlock] = ()
    ) -> None:
        """Touch `hits`, then claim the selected `block_ids`. Hits go first: the
        selection may reuse free blocks of the idle slabs they reopen."""
        self.touch(hits)
        blocks = [self.blocks[i] for i in block_ids]
        k = self.blocks_per_slab
        i = 0
        while i < len(blocks):
            slab_id = blocks[i].block_id // k
            if self.slab_pool.ref_counts[slab_id]:
                self._claim_block(blocks[i])
                i += 1
            else:
                num_refs = min(len(blocks) - i, k)
                assert all(
                    blocks[i + j].block_id == slab_id * k + j for j in range(num_refs)
                ), "Selected blocks must match the fresh slab prefix"
                slab = self.slab_pool.slabs[slab_id]
                self._claim_slab(num_refs, slab)
                i += num_refs

    def _claim_block(self, block: KVCacheBlock) -> KVCacheBlock:
        assert block.ref_cnt == 0 and not block.is_null, "Selected block is not free"
        self._dequeue_free_block(block)
        self.slab_pool.hold(block.block_id // self.blocks_per_slab)
        self._notify_reuse((block,))
        self._emit_block_removed_events(self._remove_cached_block_hashes(block))
        block.ref_cnt = 1
        return block

    def _blocks_in_slab(self, slab_id: int) -> list[KVCacheBlock]:
        k = self.blocks_per_slab
        return self.blocks[slab_id * k : (slab_id + 1) * k]

    def _claim_slab(
        self, needed: int, slab: KVCacheBlock | None = None
    ) -> list[KVCacheBlock]:
        """Claim `slab`, or the next free one, and return up to `needed` of its
        blocks."""
        num_refs = min(needed, self.blocks_per_slab)
        slab = self.slab_pool.claim(num_refs, slab)
        self._assigned_slab_ids.add(slab.block_id)
        blocks = self._blocks_in_slab(slab.block_id)
        allocated, free = blocks[:num_refs], blocks[num_refs:]
        if free:
            order = next(self.slab_pool.release_order)
            self._enqueue_candidates((block.block_id, order) for block in free)
        for block in allocated:
            assert block.ref_cnt == 0
            block.ref_cnt = 1
        if self.metrics_collector:
            self.metrics_collector.on_block_allocated(slab)
        return allocated

    def _drop_blocks(self, slab_id: int) -> None:
        """Invalidate this pool's previous assignment when a slab is taken."""
        if slab_id in self._assigned_slab_ids:
            self._assigned_slab_ids.remove(slab_id)
            self._idle_block_order.pop(slab_id, None)
            if self.metrics_collector:
                self.metrics_collector.on_block_evicted(self.slab_pool.slabs[slab_id])
            blocks = self._blocks_in_slab(slab_id)
            for block in blocks:
                self._dequeue_free_block(block)
            self._notify_reuse(blocks)
            for block in blocks:
                self._maybe_evict_cached_block(block)

    def _on_slab_idle(self, slab_id: int) -> None:
        """An idle slab's free blocks come back only by a hit or with the slab."""
        if slab_id in self._assigned_slab_ids:
            self._idle_block_order[slab_id] = {
                block.block_id: self._candidates.pop(block.block_id)[1]
                for block in self._blocks_in_slab(slab_id)
            }

    def has_pending_readers(self, slab_id: int) -> bool:
        k = self.blocks_per_slab
        return bool(
            self._reuse_watchers
        ) and not self._reuse_watchers.keys().isdisjoint(
            range(slab_id * k, (slab_id + 1) * k)
        )

    def _enqueue_candidates(
        self,
        entries: Iterable[tuple[int, int]],
        *,
        candidates: OrderedDict[int, tuple[bool, int]] | None = None,
    ) -> None:
        if candidates is None:
            candidates = self._candidates
        last = next(reversed(candidates.values()), (False, 0))
        reorder = False
        clean = []
        for i, age in entries:
            evict = self.blocks[i].block_hash is not None or i in self._reuse_watchers
            candidates[i] = key = (evict, age)
            if evict:
                reorder |= key < last
                last = key
            else:
                clean.append(i)
        for i in reversed(clean):
            candidates.move_to_end(i, last=False)
        if reorder:
            ordered = sorted(
                candidates.items(),
                key=lambda item: item[1] if item[1][0] else (False, 0),
            )
            candidates.clear()
            candidates.update(ordered)

    def _dequeue_free_block(self, block: KVCacheBlock) -> None:
        self._candidates.pop(block.block_id, None)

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

        The blocks join the eviction queue in release order and count as free,
        even when they have no prefix-cache hash.
        `on_reuse` fires when `get_new_blocks` hands a block out (or the
        cache is reset), so the caller can stop reading it.
        """
        pinned = list(blocks)
        for block in pinned:
            assert not block.is_null and block.ref_cnt > 0
            pool = self if block.pool is None else block.pool()
            if pool is not None:
                pool._reuse_watchers[block.block_id] = on_reuse
        self.free_blocks(pinned, evict_last=True)

    def deprioritize_blocks(self, blocks: Iterable[KVCacheBlock]) -> None:
        """Deprioritize the free slabs of blocks so they are evicted after
        uncached slabs but before normal LRU-cached slabs, in FIFO order.

        Slabs not in the free queue are left unchanged.
        """
        moved: list[KVCacheBlock] = []
        for block in blocks:
            slab = self.slab_pool.slabs[block.block_id // self.blocks_per_slab]
            if slab.prev_free_block is not None:
                self.slab_pool.free_slab_queue.remove(slab)
                moved.append(slab)
        self.slab_pool.free_slab_queue.insert_before_cached(moved)

    def _maybe_evict_cached_block(self, block: KVCacheBlock) -> bool:
        """If a block is cached in `cached_block_hash_to_block`, we reset its hash
        metadata and evict it from the cache.

        Args:
            block: The block to evict.

        Returns:
            True if the block is evicted, False otherwise.

        """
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
        slab_pool, k = self.slab_pool, self.blocks_per_slab
        selected_slabs: dict[int, None] = {}
        for block in blocks:
            if block.is_null:
                continue
            slab_id = block.block_id // k
            if block.ref_cnt == 0:
                if not slab_pool.ref_counts[slab_id]:
                    selected_slabs[slab_id] = None
                elif slab_id not in selected_slabs:
                    self._dequeue_free_block(block)
                slab_pool.hold(slab_id)
            block.ref_cnt += 1
        if self.metrics_collector:
            for slab_id in dict.fromkeys(
                block.block_id // k for block in blocks if not block.is_null
            ):
                self.metrics_collector.on_block_accessed(slab_pool.slabs[slab_id])

        # Only siblings still free after the hits are allocation candidates.
        self._enqueue_candidates(
            (i, age)
            for slab_id in selected_slabs
            for i, age in self._idle_block_order.pop(slab_id).items()
            if not self.blocks[i].ref_cnt
        )

    def slabs_to_cover(self, num_blocks: int) -> int:
        """New slabs needed to cover `num_blocks` more blocks after this group's
        spare blocks."""
        num_spare = len(self._candidates)
        return cdiv(max(0, num_blocks - num_spare), self.blocks_per_slab)

    def is_block_writable(self, block: KVCacheBlock) -> bool:
        """Return whether a block can be mutated by its sole owner."""
        return not block.is_null and block.ref_cnt == 1 and block.block_hash is None

    def free_blocks(
        self,
        ordered_blocks: Iterable[KVCacheBlock],
        evict_first: bool = False,
        *,
        evict_last: bool = False,
    ) -> None:
        """Drop references and queue the newly idle slabs in input order."""
        released: dict[SlabPool, list[int]] = defaultdict(list)
        candidates: dict[BlockPool, list[tuple[int, int]]] = defaultdict(list)
        for block in ordered_blocks:
            if block.is_null:
                continue
            pool = self if block.pool is None else block.pool()
            if pool is None:
                continue
            block.ref_cnt -= 1
            if block.ref_cnt == 0:
                slab_id = block.block_id // pool.blocks_per_slab
                order = next(pool.slab_pool.release_order)
                pool.slab_pool.last_release[slab_id] = order
                candidates[pool].append((block.block_id, order))
                released[pool.slab_pool].append(slab_id)

        for pool, entries in candidates.items():
            pool._enqueue_candidates(entries)
        for slab_pool, slab_ids in released.items():
            slab_pool.release(slab_ids, evict_first, evict_last)

    def evict_blocks(self, block_ids: set[int]) -> None:
        """Evict blocks from the prefix cache by their block IDs.

        only evicts blocks that are currently cached (have a hash). blocks
        with ref_cnt > 0 are not freed from the block pool, only evicted
        from the prefix cache hash table.

        Args:
            block_ids: Set of block IDs to evict from cache.

        """
        # The IDs come without their group, so every pool evicts the ones it has.
        for pool in self.slab_pool.block_pools:
            for block_id in block_ids:
                if block_id < len(pool.blocks):
                    pool._maybe_evict_cached_block(pool.blocks[block_id])

    def reset_prefix_cache(self, *, emit_event: bool = True) -> bool:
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
        self.cached_block_hashes_by_block.clear()
        self._unmaterialized_block_ids.clear()
        if self._reuse_watchers:
            self._notify_reuse(
                [self.blocks[block_id] for block_id in list(self._reuse_watchers)]
            )

        # Remove all hashes from all blocks.
        cached_counts = self.slab_pool.cached_counts
        for block in self.blocks:
            if block.block_hash is not None:
                cached_counts[block.block_id // self.blocks_per_slab] -= 1
                block.reset_hash()
        self.slab_pool.free_slab_queue.reset_cached_head()

        if self.metrics_collector:
            self.metrics_collector.reset()

        logger.info("Successfully reset prefix cache")

        if emit_event and self.enable_kv_cache_events:
            self.kv_event_queue.append(AllBlocksCleared())

        return True

    def iter_free_blocks(self) -> Iterator[KVCacheBlock]:
        """This pool's blocks in the free slabs, in the order they are evicted."""
        for slab in self.slab_pool.free_slab_queue:
            yield from self._blocks_in_slab(slab.block_id)

    def get_num_free_blocks(self) -> int:
        """Number of free slabs, each holding `blocks_per_slab` free blocks."""
        return self.slab_pool.get_num_free_slabs()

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
