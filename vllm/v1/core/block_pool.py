# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import time
import weakref
from collections.abc import Callable, Iterable, Sequence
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
from vllm.v1.core.priority_eviction_queue import (
    PriorityEvictionQueue,
    RetainDirective,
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

    def get_all_blocks(self, key: BlockHashWithGroupId) -> list[KVCacheBlock]:
        """Every cached block of the key, in insertion order."""
        dup_ids = self._dup_ids.get(key)
        if dup_ids is not None:
            return [self._blocks[block_id] for block_id in dup_ids]
        block_id = self._cache.get(key)
        return [] if block_id is None else [self._blocks[block_id]]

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
        # Sidecar storage for priority-based KV-cache eviction (empty until a
        # priority hint is applied).
        self.priority_eviction_queue = PriorityEvictionQueue()
        # Hash chain as a tree: parent block hash -> the ids of the cached
        # blocks whose content follows it, and each cached block's parent hash.
        # A block is only reachable through its parent, so when the last copy
        # of a hash leaves the cache its children are dead weight (reaped at
        # once), and a scope lowering its hold on a block caps its holds on
        # the block's descendants.
        # Both are kept from the first KV hint on (see
        # PriorityEvictionQueue.ever_used): blocks cached before that carry
        # no links, so a cascade or reap does not reach them.
        self._children: dict[BlockHashWithGroupId, set[int]] = {}
        self._parent_key: dict[int, BlockHashWithGroupId] = {}
        # KV-cache groups whose lookups walk the hash chain from the first
        # block (full attention), set by KVCacheManager; None means every
        # group. A sliding-window or Mamba group can hit a block whose parent
        # is gone, so its blocks keep no chain links.
        self.chain_group_ids: frozenset[int] | None = None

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
        pq = self.priority_eviction_queue
        if request.kv_hints is not None:
            # Link this request's blocks so its completion hints can cap the
            # holds of their descendants.
            pq.ever_used = True
        chain = pq.active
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
                retention=chain,
            )
            parent_idx = num_cached_blocks + i - 1
            if (
                chain
                and parent_idx >= 0
                and blk.block_hash == block_hash_with_group_id
                and self._chain_group(kv_cache_group_id)
            ):
                parent_key = make_block_hash_with_group_id(
                    block_hashes[parent_idx], kv_cache_group_id
                )
                self._parent_key[blk.block_id] = parent_key
                self._children.setdefault(parent_key, set()).add(blk.block_id)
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
        parent_key = (
            self._parent_key.pop(block.block_id, None) if self._parent_key else None
        )
        if parent_key is not None:
            siblings = self._children.get(parent_key)
            if siblings is not None:
                siblings.discard(block.block_id)
                if not siblings:
                    del self._children[parent_key]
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
        retention: bool | None = None,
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

        # Recomputed content can duplicate a free copy, including when replaying
        # the last prompt block for logits. Insert the new copy before retiring
        # the old one so the hash stays live and its descendants are not reaped.
        if retention is None:
            retention = self.priority_eviction_queue.active
        if retention:
            self._drop_stale_copies(block_hash_with_group_id, block)

    def _drop_stale_copies(
        self, key: BlockHashWithGroupId, new_block: KVCacheBlock
    ) -> None:
        for old in self.cached_block_hash_to_block.get_all_blocks(key):
            if old is new_block or old.is_null or old.ref_cnt != 0:
                continue
            queued = old in self.priority_eviction_queue
            if (
                not queued
                and old.prev_free_block is None
                and old.next_free_block is None
            ):
                continue
            if self._chain_group(get_group_id(key)):
                self.priority_eviction_queue.inherit_holds(old, new_block)
            if queued:
                self.priority_eviction_queue.unprotect(old.block_id)
            else:
                self.free_block_queue.remove(old)
            self._maybe_evict_cached_block(old)
            self.free_block_queue.prepend_n([old])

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

    def _chain_group(self, kv_cache_group_id: int) -> bool:
        return self.chain_group_ids is None or kv_cache_group_id in self.chain_group_ids

    def _owns(self, block: KVCacheBlock) -> bool:
        return block.pool is None or block.pool is self._weak_self

    def apply_priority_directives(
        self,
        blocks: Sequence[KVCacheBlock],
        directives: Sequence[RetainDirective],
        scope: str | None,
        block_size: int,
    ) -> None:
        """Update `scope`'s holds on a request's cached full blocks.

        `blocks` are the request's blocks from its first one, so block `i`
        covers tokens `[i * block_size, (i + 1) * block_size)`. Blocks of
        another pool (a HiSparse host group) are not this pool's to protect or
        route; the null block keeps their token offsets.
        """
        full_blocks = list(blocks)
        if any(not self._owns(block) for block in full_blocks):
            full_blocks = [
                block if self._owns(block) else self.null_block for block in full_blocks
            ]
        released, lowered = self.priority_eviction_queue.apply_directives_ex(
            full_blocks, directives, scope, block_size
        )
        # A queued free block that loses its entry is in neither free
        # structure, so it goes back to the LRU list, the way release_expired()'s
        # blocks do. A free block whose entry sits on the LRU list with it stays
        # where it is, and a referenced block reaches the LRU list when freed.
        if released:
            self.free_block_queue.append_n(
                [self.blocks[block_id] for block_id in released]
            )
        if lowered:
            self._cap_descendant_holds(
                lowered, scope, {b.block_id for b in full_blocks}
            )

    def _cap_descendant_holds(
        self,
        lowered: list[tuple[KVCacheBlock, int]],
        scope: str | None,
        just_set: set[int],
    ) -> None:
        """A scope that lowered its hold on a block lowers it on the block's
        descendants too: without the block they cannot serve a hit, so a
        stale higher hold from an earlier turn would only keep dead content.
        Other scopes' holds are untouched, blocks the same directives just set
        are authoritative, and the walk stops where the scope holds nothing
        (directives cover contiguous ranges, so nothing of its lies beyond)."""
        pq = self.priority_eviction_queue
        released: list[KVCacheBlock] = []
        stack = [(b.block_hash, p) for b, p in lowered if b.block_hash is not None]
        seen: set[int] = set()
        while stack:
            key, priority = stack.pop()
            for child_id in self._children.get(key, ()):
                if child_id in just_set or child_id in seen:
                    continue
                seen.add(child_id)
                child = self.blocks[child_id]
                had, freed = pq.cap_hold(child, scope, priority)
                if freed:
                    released.append(child)
                if had and child.block_hash is not None:
                    stack.append((child.block_hash, priority))
        if released:
            self.free_block_queue.append_n(released)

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

        # Demote expired protections to the LRU tail rather than evicting them:
        # expiry means "protection released," not "evict now," so treating a
        # lapsed protection as freshly freed avoids mass-evicting a still-live
        # working set on a TTL underestimate.
        pq = self.priority_eviction_queue
        if pq.active:
            expired = [self.blocks[block_id] for block_id in pq.release_expired()]
            if expired:
                self.free_block_queue.append_n(expired)

        # LRU first, then top up from the priority queue (lowest priority
        # first); the while loop never runs when nothing is prioritized.
        num_from_free = min(num_blocks, self.free_block_queue.num_free_blocks)
        ret: list[KVCacheBlock] = self.free_block_queue.popleft_n(num_from_free)
        # A block can reach the LRU list with an entry still on it: one whose
        # hold was applied while it sat on the list, or any other path that
        # leaves an entry on a block in the LRU list. It is being reused for new
        # content now, so the entry goes.
        if pq.active:
            for block in ret:
                pq.unprotect(block.block_id)
        while len(ret) < num_blocks:
            evicted = pq.pop_lowest()
            assert evicted is not None, "Priority queue empty but more blocks required"
            ret.append(evicted)

        if self._reuse_watchers:
            self._notify_reuse(ret)

        # In order to only iterate the list once, we duplicated code a bit
        if self.enable_caching:
            retention = pq.active
            if self.metrics_collector:
                for block in ret:
                    self._maybe_evict_cached_block(block, retention)
                    assert block.ref_cnt == 0
                    block.ref_cnt = 1
                    self.metrics_collector.on_block_allocated(block)
            else:
                for block in ret:
                    # Most blocks were never cached, so skip the call when possible.
                    if block.block_hash is not None:
                        self._maybe_evict_cached_block(block, retention)
                    assert block.ref_cnt == 0
                    block.ref_cnt = 1
        else:
            for block in ret:
                assert block.ref_cnt == 0
                block.ref_cnt = 1
                if self.metrics_collector:
                    self.metrics_collector.on_block_allocated(block)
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
        caching: they join the tail of the free queue and count as free. A
        block that still has a live priority hold goes to the priority queue
        instead, as `free_blocks` routes it, so unpinning does not drop the
        protection. `on_reuse` fires when `get_new_blocks` hands a block out
        (or the cache is reset), so the caller can stop reading it.
        """
        pq = self.priority_eviction_queue
        queued = pq.active
        now = time.monotonic() if queued else 0.0
        released: list[KVCacheBlock] = []
        for pos, block in enumerate(blocks):
            assert block.ref_cnt > 0 and not block.is_null
            block.ref_cnt -= 1
            self._reuse_watchers[block.block_id] = on_reuse
            if block.ref_cnt == 0:
                if queued and pq.try_insert(block, last_freed_time=now + pos * 1e-9):
                    continue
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

    def _maybe_evict_cached_block(
        self, block: KVCacheBlock, retention: bool | None = None
    ) -> bool:
        """If a block is cached in `cached_block_hash_to_block`, we reset its hash
        metadata and evict it from the cache.

        Args:
            block: The block to evict.
            retention: Whether retention is active (reap the orphans the
                eviction leaves behind); looked up when None.

        Returns:
            True if the block is evicted, False otherwise.

        """
        evicted_hashes = self._evict_from_cache(block)
        if not evicted_hashes:
            # The block doesn't have hash, eviction is not needed
            return False
        if retention is None:
            retention = self.priority_eviction_queue.active
        if retention:
            self._reap_orphans(evicted_hashes)
        return True

    def _evict_from_cache(self, block: KVCacheBlock) -> list[BlockHashWithGroupId]:
        """Drop the block's hashes from the prefix cache (metrics and events
        included) and return the hashes removed."""
        # Clean up metrics tracking first to prevent leaks
        if self.metrics_collector:
            self.metrics_collector.on_block_evicted(block)
        evicted_hashes = self._remove_cached_block_hashes(block)
        if evicted_hashes:
            self._emit_block_removed_events(evicted_hashes)
        return evicted_hashes

    def _reap_orphans(self, keys: list[BlockHashWithGroupId]) -> None:
        """When the last copy of a hash leaves the cache, every cached block
        whose content follows it is unreachable: a lookup walks the chain
        from the first block and stops at the first miss. Such blocks would
        otherwise sit in the cache, protected, until eviction reached them.
        Free ones are dropped from the cache right away and put at the head
        of the LRU list; a referenced one is left alone (its own free will
        route it, and the stale-copy rule catches it if recomputed)."""
        cache = self.cached_block_hash_to_block
        stack = [k for k in keys if cache.get_one_block(k) is None]
        while stack:
            key = stack.pop()
            children = self._children.pop(key, None)
            if not children:
                continue
            for child_id in children:
                child = self.blocks[child_id]
                self._parent_key.pop(child_id, None)
                if child.is_null or child.ref_cnt != 0:
                    continue
                if child in self.priority_eviction_queue:
                    self.priority_eviction_queue.unprotect(child_id)
                elif (
                    child.prev_free_block is not None
                    or child.next_free_block is not None
                ):
                    self.free_block_queue.remove(child)
                else:
                    continue  # not in either free structure: leave it alone
                removed = self._evict_from_cache(child)
                self.free_block_queue.prepend_n([child])
                stack.extend(k for k in removed if cache.get_one_block(k) is None)

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        """Touch a block increases its reference count by 1, and may remove
        the block from the free queue. This is used when a block is hit by
        another request with the same prefix.

        Args:
            blocks: A list of blocks to touch.

        """
        pq = self.priority_eviction_queue
        queued = pq.active
        for block in blocks:
            if block.is_null:
                continue
            # ref_cnt=0 means the block is logically free; remove it from
            # whichever queue holds it (priority queue or LRU free list).
            if block.ref_cnt == 0:
                if queued and block in pq:
                    pq.suspend(block)
                elif (
                    block.prev_free_block is not None
                    or block.next_free_block is not None
                ):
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
        # Stamp monotonic time for the priority-queue heap tiebreak, with a
        # per-block nanosecond offset so pop_lowest evicts tail-first,
        # matching LRU order (ordered_blocks arrives tail->head). This avoids
        # an arbitrary block_id tiebreak that could strand a mid-prefix block
        # and break the cached chain; the offset is far smaller than real
        # inter-free gaps, so cross-request recency ordering is unaffected.
        pq = self.priority_eviction_queue
        queued = pq.active
        now = time.monotonic() if queued else 0.0
        for pos, block in enumerate(ordered_blocks):
            if block.is_null:  # never pooled; its ref_cnt is not maintained
                continue
            if block.pool is not None and block.pool is not self._weak_self:
                pool = block.pool()
                if pool is not None:
                    other_pools.setdefault(pool, []).append(block)
                continue
            block.ref_cnt -= 1
            if block.ref_cnt == 0:
                # Protected blocks go to the priority queue (try_insert falls
                # through to LRU for the rest).
                if queued and pq.try_insert(block, last_freed_time=now + pos * 1e-9):
                    continue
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
            # A free protected block leaves the queue here; route it to the
            # LRU list so it stays allocatable.
            was_queued = block in self.priority_eviction_queue
            self.priority_eviction_queue.unprotect(block_id)
            if was_queued:
                self.free_block_queue.prepend_n([block])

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
        self.cached_block_hashes_by_block.clear()
        self._children.clear()
        self._parent_key.clear()
        self._unmaterialized_block_ids.clear()
        if self._reuse_watchers:
            self._notify_reuse(
                [self.blocks[block_id] for block_id in list(self._reuse_watchers)]
            )

        # Return priority-queue blocks to the LRU free list before clearing:
        # clear() alone leaks them, since they belong to no other queue.
        drained: list[KVCacheBlock] = []
        while (block := self.priority_eviction_queue.pop_lowest()) is not None:
            drained.append(block)
        self.free_block_queue.append_n(drained)
        self.priority_eviction_queue.clear()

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
            The number of free blocks (LRU + prioritized).

        """
        return (
            self.free_block_queue.num_free_blocks
            + self.priority_eviction_queue.num_blocks
        )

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
