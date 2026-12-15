# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import weakref
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from heapq import heapify, heappop, heappush
from itertools import count
from typing import Any

from vllm.distributed.kv_events import (
    MEDIUM_GPU,
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    KVCacheEvent,
)
from vllm.logger import init_logger
from vllm.utils.gc_utils import gc_untrack
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    ExternalBlockHash,
    KVCacheBlock,
    generate_block_hash_extra_keys,
    generate_lookahead_block_hash_extra_keys,
    get_block_hash,
    get_group_id,
    make_block_hash_with_group_id,
    maybe_convert_block_hash,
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
    idle slabs and held slots eligible for eviction.

    NOTE #1: We currently don't de-duplicate the blocks in the cache,
    meaning that if a block becomes full and is cached, we don't check
    if there is already an identical block in the cache. This is because
    we want to make sure the allocated block IDs won't change so that
    block tables are append-only.
    NOTE #2: Entries hold block ids, not blocks: the cyclic GC does not track a
    dict of only bytes and ints, so cached blocks add nothing to each collection.
    """

    def __init__(self, blocks: dict[tuple[int, int], KVCacheBlock]):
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
        return None if block_id is None else self._blocks[get_group_id(key), block_id]

    def get_blocks(self, key: BlockHashWithGroupId) -> list[KVCacheBlock]:
        """Snapshot all owners before evicting any of them."""
        if ids := self._dup_ids.get(key):
            group = get_group_id(key)
            return [self._blocks[group, bid] for bid in ids]
        block = self.get_one_block(key)
        return [block] if block is not None else []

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
        return self._blocks[get_group_id(key), block_id]

    def __len__(self) -> int:
        return len(self._cache)

    def clear(self) -> None:
        self._cache.clear()
        self._dup_ids.clear()


@dataclass(slots=True)
class _PrefixNode:
    parent: BlockHash | None
    children: set[BlockHash] = field(default_factory=set)
    groups: int = 0
    supported_children: int = 0
    supported: bool = False


class _PrefixIndex:
    """Logical boundaries shared by all physical copies of a hybrid prefix."""

    def __init__(self, dense: int, states: int):
        self.dense = dense
        self.states = states
        self.nodes: dict[BlockHash, _PrefixNode] = {}

    def add(self, hashes: list[BlockHash], i: int, group: int) -> None:
        # A detached checkpoint can arrive before its dense prefix.
        if hashes[i] not in self.nodes:
            start = i
            while start and hashes[start - 1] not in self.nodes:
                start -= 1
            for j in range(start, i + 1):
                parent = hashes[j - 1] if j else None
                self.nodes[hashes[j]] = _PrefixNode(parent)
                if parent is not None:
                    self.nodes[parent].children.add(hashes[j])
        node = self.nodes[hashes[i]]
        bit = 1 << group
        if not node.groups & bit:
            node.groups |= bit
            self._propagate(node)

    def _propagate(self, node: _PrefixNode) -> None:
        if not self.dense or not self.states:
            return
        while True:
            supported = node.groups & self.dense == self.dense and (
                node.supported_children > 0 or node.groups & self.states == self.states
            )
            if node.supported == supported:
                return
            node.supported = supported
            if node.parent is None:
                return
            node = self.nodes[node.parent]
            node.supported_children += 1 if supported else -1

    def remove(self, h: BlockHash, group: int) -> _PrefixNode:
        node = self.nodes[h]
        node.groups &= ~(1 << group)
        self._propagate(node)
        empty = node
        while not empty.groups and not empty.children:
            del self.nodes[h]
            if empty.parent is None:
                break
            parent = self.nodes[empty.parent]
            parent.children.remove(h)
            h, empty = empty.parent, parent
        return node


@dataclass(slots=True)
class _Slab:
    owner: int = -1
    live: int = 0
    clean: int = 0
    retained: dict[int, int] = field(default_factory=dict)
    deprioritized: dict[int, int] = field(default_factory=dict)
    age: tuple[int, int] = (0, 0)

    def oldest(self) -> tuple[tuple[int, int], int] | None:
        if self.deprioritized:
            bid, age = next(iter(self.deprioritized.items()))
            return (1, age), bid
        if self.retained:
            bid, age = next(iter(self.retained.items()))
            return (2, age), bid
        return None

    def discard(self, bid: int) -> bool:
        return (
            self.retained.pop(bid, None) is not None
            or self.deprioritized.pop(bid, None) is not None
        )


class BlockPool:
    """Allocate group-local blocks from a shared device pool of physical slabs."""

    def __init__(
        self,
        num_gpu_blocks: int,
        enable_caching: bool,
        block_size: int,
        enable_kv_cache_events: bool = False,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
        medium: str = MEDIUM_GPU,
        blocks_per_slab: tuple[int, ...] = (1,),
    ):
        assert isinstance(num_gpu_blocks, int) and num_gpu_blocks > 0
        self.num_gpu_blocks = num_gpu_blocks
        self.medium = medium
        self.enable_caching = enable_caching
        self.block_size = block_size
        self.num_hash_lookahead_tokens = num_hash_lookahead_tokens
        self._weak_self: weakref.ref[BlockPool] = weakref.ref(self)
        self.blocks_per_slab = blocks_per_slab
        self.blocks = [
            KVCacheBlock(i, pool=self._weak_self) for i in range(num_gpu_blocks)
        ]
        self.null_block = self.blocks[0]
        self.null_block.is_null = True
        self._slabs = [_Slab() for _ in self.blocks]
        self._blocks: dict[tuple[int, int], KVCacheBlock] = {}
        self._clock = count()
        # Idle slabs in clean, deprioritized and normal release order.
        self._idle = (
            OrderedDict.fromkeys(range(1, num_gpu_blocks)),
            OrderedDict(),
            OrderedDict(),
        )
        self._free = [0] * len(blocks_per_slab)
        self._clean = [defaultdict(dict) for _ in blocks_per_slab]
        self._victims: list[list[tuple[tuple[int, int], int]]] = [
            [] for _ in blocks_per_slab
        ]
        self._held_victims: list[dict[int, tuple[tuple[int, int], int]]] = [
            {} for _ in blocks_per_slab
        ]
        self._budget: list[int] | None = None
        self._spare = 0
        self.prefix_index: _PrefixIndex | None = None
        self.cached_block_hash_to_block = BlockHashToBlockMap(self._blocks)
        self.cached_block_hashes_by_block: dict[
            tuple[int, int], set[BlockHashWithGroupId]
        ] = {}
        self._unmaterialized_block_ids: set[tuple[int, int]] = set()
        self.enable_kv_cache_events = enable_kv_cache_events
        self.kv_event_queue: list[KVCacheEvent] = []
        self.metrics_collector = metrics_collector
        self._reuse_watchers: dict[
            tuple[int, int], list[Callable[[KVCacheBlock], None]]
        ] = {}

    def find_block(self, group_id: int, block_id: int) -> KVCacheBlock | None:
        """Look up a retained block that may have been evicted."""
        return self._blocks.get((group_id, block_id))

    def get_block(self, group_id: int, block_id: int) -> KVCacheBlock:
        """Resolve a live or retained logical block in its owning group."""
        return self.null_block if block_id == 0 else self._blocks[group_id, block_id]

    def get_hit_capacity(
        self, group_id: int, hits: Sequence[KVCacheBlock]
    ) -> tuple[int, int]:
        """Count reopened slabs and free slots after pinning the distinct hits."""
        k = self.blocks_per_slab[group_id]
        if not hits:
            return 0, self._free[group_id]
        free_hits = {b.block_id for b in hits if not b.is_null and not b.ref_cnt}
        reopened = {i // k for i in free_hits if not self._slabs[i // k].live}
        return len(reopened), self._free[group_id] + len(reopened) * k - len(free_hits)

    def set_slab_budget(self, minimum: list[int] | None, spare: int = 0) -> None:
        """Limit fresh claims across all allocations of the current step."""
        self._budget = minimum
        self._spare = spare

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
        return block.key in self._unmaterialized_block_ids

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
        block_hashes = request.block_hashes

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
            assert blk.block_hash is None
            block_hash = new_block_hashes[i]
            num_hash_tokens = (num_cached_blocks + i + 1) * block_size

            # Update and added the full block to the cache.
            block_hash_with_group_id = BlockHashWithGroupId(block_hash + group_suffix)
            self._insert_block_hash(
                block_hash_with_group_id,
                blk,
                num_tokens=num_hash_tokens,
            )
            if self.prefix_index is not None:
                self.prefix_index.add(
                    block_hashes, num_cached_blocks + i, kv_cache_group_id
                )
            if not materialized:
                self._unmaterialized_block_ids.add(blk.key)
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
        start_block: int = 0,
    ) -> None:
        """Generate BlockStored events for blocks reused from prefix cache.

        Unlike cache_full_blocks(), this does NOT modify block state —
        the blocks are already cached. It only generates events so that
        external consumers (e.g. gateway) can learn about reused blocks.

        Args:
            request: The request whose prefix cache blocks were reused.
            num_cached_blocks: Number of consecutive cache hits.
            start_block: Position of the first hit in the request.
            block_size: Number of tokens per block.
            kv_cache_group_id: The KV cache group ID.

        """
        if not self.enable_kv_cache_events or num_cached_blocks == 0:
            return

        block_hashes = request.block_hashes

        # Collect external hashes and extra_keys for cached blocks.
        cached_hashes: list[ExternalBlockHash] = []
        extra_keys_list: list[tuple[Any, ...] | None] = []
        lookahead_token_ids: list[list[int]] | None = (
            [] if self.num_hash_lookahead_tokens else None
        )
        curr_mm_idx = 0
        for i in range(start_block, start_block + num_cached_blocks):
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

        parent_block_hash = (
            maybe_convert_block_hash(block_hashes[start_block - 1])
            if start_block
            else None
        )
        start_token_idx = start_block * block_size
        end_token_idx = (start_block + num_cached_blocks) * block_size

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

    def cache_checkpoint(
        self,
        request: Request,
        block: KVCacheBlock,
        num_tokens: int,
        kv_cache_group_id: int,
        block_size: int,
    ) -> BlockHashWithGroupId | None:
        """Publish a detached state at a prefix boundary."""
        if block.is_null:
            return None
        index = num_tokens // block_size - 1
        block_hash = request.block_hashes[index]
        key = make_block_hash_with_group_id(block_hash, kv_cache_group_id)
        if self.cached_block_hash_to_block.contain(key, block.block_id):
            return key
        self._insert_block_hash(key, block, num_tokens)
        if self.prefix_index is not None:
            self.prefix_index.add(request.block_hashes, index, kv_cache_group_id)
        self._unmaterialized_block_ids.add(block.key)
        if self.enable_kv_cache_events:
            parent = request.block_hashes[index - 1] if index else None
            start = num_tokens - block_size
            extra, _ = self.generate_event_extra_keys(request, start, num_tokens, 0)
            self.kv_event_queue.append(
                self._build_block_stored_event(
                    request=request,
                    block_size=block_size,
                    kv_cache_group_id=kv_cache_group_id,
                    block_hashes=[maybe_convert_block_hash(block_hash)],
                    parent_block_hash=maybe_convert_block_hash(parent)
                    if parent
                    else None,
                    start_token_idx=start,
                    end_token_idx=num_tokens,
                    extra_keys_list=[extra],
                    lookahead_token_ids=[
                        self.get_lookahead_token_ids(request, num_tokens)
                    ]
                    if self.num_hash_lookahead_tokens
                    else None,
                )
            )
        return key

    def _remove_cached_block_hashes(
        self,
        block: KVCacheBlock,
    ) -> list[BlockHashWithGroupId]:
        # A block only has secondary hashes alongside a primary one.
        if block.block_hash is None:
            return []

        block_hashes = [block.block_hash]
        block_hashes.extend(self.cached_block_hashes_by_block.pop(block.key, ()))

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
            self.cached_block_hashes_by_block.setdefault(block.key, set()).add(
                block_hash_with_group_id
            )
        self.cached_block_hash_to_block.insert(block_hash_with_group_id, block)

    def move_block_hashes(
        self,
        src_block: KVCacheBlock,
        dst_block: KVCacheBlock,
    ) -> None:
        """Re-point `src_block`'s prefix-cache entries to `dst_block`.

        The request keeps writing into the source. The destination preserves
        the cached bytes under the same hashes without emitting events.
        """
        assert dst_block.block_hash is None
        assert src_block.group_id == dst_block.group_id
        assert dst_block.key not in self.cached_block_hashes_by_block
        num_tokens = src_block.block_hash_num_tokens
        moved_hashes = self._remove_cached_block_hashes(src_block)
        for block_hash in moved_hashes:
            # `num_tokens` only applies to the first (primary) insertion.
            self._insert_block_hash(block_hash, dst_block, num_tokens=num_tokens)
        if moved_hashes:
            self._unmaterialized_block_ids.add(dst_block.key)

    def _is_retained(self, block: KVCacheBlock) -> bool:
        return block.block_hash is not None or block.key in self._reuse_watchers

    def _remove_slab(self, i: int) -> None:
        slab = self._slabs[i]
        if not slab.live:
            del self._idle[slab.age[0]][i]
            return
        g = slab.owner
        room = self.blocks_per_slab[g] - slab.live
        self._free[g] -= room
        if slab.clean:
            buckets = self._clean[g]
            del buckets[room][i]
            if not buckets[room]:
                del buckets[room]

    def _index_slab(self, i: int) -> None:
        slab = self._slabs[i]
        if not slab.live:
            if slab.owner >= 0:
                self._held_victims[slab.owner].pop(i, None)
            tier = 2 if slab.retained else 1 if slab.deprioritized else 0
            old_tier, age = slab.age
            if i in self._idle[old_tier]:
                # Eviction or deprioritization is not a new release.
                if tier == old_tier:
                    return
                del self._idle[old_tier][i]
            else:
                age = next(self._clock)
            slab.age = (tier, age)
            self._idle[tier][i] = None
            return
        g = slab.owner
        room = self.blocks_per_slab[g] - slab.live
        self._free[g] += room
        if slab.clean:
            self._clean[g][room][i] = None

        # Only the oldest retained slot of a held slab competes with idle slabs.
        candidates = self._held_victims[g]
        oldest = slab.oldest()
        if oldest is None:
            candidates.pop(i, None)
        elif candidates.get(i) != oldest:
            candidates[i] = oldest
            heap = self._victims[g]
            heappush(heap, oldest)
            # Bound stale entries left by touches and releases.
            if len(heap) > 2 * len(candidates) + 32:
                heap[:] = candidates.values()
                heapify(heap)

    def _oldest(self, g: int) -> tuple[tuple[int, int], int] | None:
        victims = self._victims[g]
        while victims:
            i = victims[0][1] // self.blocks_per_slab[g]
            if self._held_victims[g].get(i) == victims[0]:
                return victims[0]
            heappop(victims)
        return None

    def _overwrite(self, block: KVCacheBlock) -> None:
        for watcher in self._reuse_watchers.pop(block.key, ()):
            watcher(block)
        self._unmaterialized_block_ids.discard(block.key)
        self._maybe_evict_cached_block(block)

    def _claim(self, i: int, g: int) -> None:
        slab = self._slabs[i]
        if self._budget is not None:
            if self._budget[g]:
                self._budget[g] -= 1
            else:
                self._spare -= 1
        # Only materialized slots need invalidation on a change of owner.
        if slab.owner != g:
            for queue in (slab.deprioritized, slab.retained):
                while queue:
                    bid, _ = queue.popitem()
                    self._overwrite(self._blocks[slab.owner, bid])
                    if self.blocks_per_slab[slab.owner] > 1:
                        del self._blocks[slab.owner, bid]
            if slab.owner >= 0 and self.blocks_per_slab[slab.owner] == 1:
                del self._blocks[slab.owner, i]
                self.blocks[i].group_id = -1
            slab.owner = g
            slab.clean = (1 << self.blocks_per_slab[g]) - 1

    def get_new_blocks(self, num_blocks: int, group_id: int = 0) -> list[KVCacheBlock]:
        """Use clean holes first, then idle slabs, then the oldest retained data."""
        g = group_id
        k = self.blocks_per_slab[g]
        available = self.get_num_free_blocks()
        if self._budget is not None:
            available = min(available, self._budget[g] + self._spare)
        if num_blocks > self._free[g] + k * available:
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")
        result = []
        for _ in range(num_blocks):
            buckets = self._clean[g]
            if buckets:
                i = next(iter(buckets[min(buckets)]))
            elif available and self._idle[0]:
                i = next(iter(self._idle[0]))
                self._claim(i, g)
                available -= 1
            else:
                victim = self._oldest(g)
                idle = (
                    next(iter(self._idle[1] or self._idle[2]), None)
                    if available
                    else None
                )
                if idle is not None and (
                    victim is None or self._slabs[idle].age < victim[0]
                ):
                    i = idle
                    self._claim(i, g)
                    available -= 1
                else:
                    assert victim is not None
                    i = victim[1] // k
            slab = self._slabs[i]
            if slab.clean:
                self._remove_slab(i)
                bit = slab.clean & -slab.clean
                slab.clean ^= bit
                bid = i * k + bit.bit_length() - 1
            else:
                oldest = slab.oldest()
                assert oldest is not None
                bid = oldest[1]
                slab.discard(bid)
                # Eviction may also clean other slots in this slab.
                self._overwrite(self._blocks[g, bid])
                self._remove_slab(i)
            block = self._blocks.get((g, bid))
            if block is None:
                block = (
                    self.blocks[i]
                    if k == 1
                    else KVCacheBlock(bid, pool=self._weak_self)
                )
                self._blocks[g, bid] = block
            block.group_id = g
            block.ref_cnt = 1
            slab.live += 1
            self._index_slab(i)
            if self.metrics_collector:
                self.metrics_collector.on_block_allocated(block)
            result.append(block)
        return result

    def unpin_blocks(
        self, blocks: Iterable[KVCacheBlock], on_reuse: Callable[[KVCacheBlock], None]
    ) -> None:
        """Release references while keeping readers until physical reuse."""
        for block in blocks:
            assert block.ref_cnt > 0
            watchers = self._reuse_watchers.setdefault(block.key, [])
            if on_reuse not in watchers:
                watchers.append(on_reuse)
            self.free_blocks([block])

    def deprioritize_blocks(self, blocks: Iterable[KVCacheBlock]) -> None:
        for block in blocks:
            if block.ref_cnt or block.is_null or not self._is_retained(block):
                continue
            i = block.block_id // self.blocks_per_slab[block.group_id]
            slab = self._slabs[i]
            age = slab.retained.pop(block.block_id, None)
            if age is None:
                continue
            if slab.live:
                self._remove_slab(i)
            slab.deprioritized[block.block_id] = age
            self._index_slab(i)

    def track_prefixes(self, dense: list[int], states: list[int]) -> None:
        self.prefix_index = _PrefixIndex(
            sum(1 << g for g in dense), sum(1 << g for g in states)
        )

    def evict_private_leaf(self, block: KVCacheBlock, h: BlockHash) -> None:
        if (
            self.prefix_index is not None
            and block.block_hash == make_block_hash_with_group_id(h, block.group_id)
            and block.ref_cnt == 1
            and block.key not in self._reuse_watchers
            and block.key not in self.cached_block_hashes_by_block
            and not self.prefix_index.nodes[h].children
        ):
            self._maybe_evict_cached_block(block, cascade=False)

    def _drop_idle(self, h: BlockHash, groups: int) -> None:
        while groups:
            bit = groups & -groups
            groups ^= bit
            key = make_block_hash_with_group_id(h, bit.bit_length() - 1)
            for block in self.cached_block_hash_to_block.get_blocks(key):
                if (
                    not block.ref_cnt
                    and block.key not in self._reuse_watchers
                    and block.key not in self.cached_block_hashes_by_block
                ):
                    self._maybe_evict_cached_block(block, cascade=False)

    def _drop_subtree(self, h: BlockHash, index: _PrefixIndex) -> None:
        stack = [h]
        while stack:
            current = stack.pop()
            if node := index.nodes.get(current):
                stack.extend(node.children)
                self._drop_idle(current, node.groups & (index.dense | index.states))

    def _remove_prefix(self, key: BlockHashWithGroupId, cascade: bool) -> None:
        index = self.prefix_index
        if index is None or self.cached_block_hash_to_block.get_one_block(key):
            return
        h, group = get_block_hash(key), get_group_id(key)
        node = index.remove(h, group)
        if not cascade or not index.dense or not index.states:
            return
        if index.dense & (1 << group):
            # A gap in the dense chain invalidates this entire subtree.
            self._drop_subtree(h, index)
            if node.groups or node.children:
                return
        elif index.states & (1 << group):
            self._drop_idle(h, node.groups & index.states)
        else:
            return

        if not node.groups and not node.children:
            h = node.parent
        while h is not None and (node := index.nodes.get(h)) is not None:
            if node.supported or node.groups & index.states:
                break
            self._drop_idle(h, node.groups & index.dense)
            if node.groups:
                break
            if node.children:
                self._drop_subtree(h, index)
                if node.children:
                    break
            h = node.parent

    def _maybe_evict_cached_block(
        self, block: KVCacheBlock, *, cascade: bool = True
    ) -> bool:
        """Drop cache keys without invalidating readers."""
        if self.metrics_collector:
            self.metrics_collector.on_block_evicted(block)
        hashes = self._remove_cached_block_hashes(block)
        if not hashes:
            return False
        if not block.ref_cnt and not self._is_retained(block):
            i, slot = divmod(block.block_id, self.blocks_per_slab[block.group_id])
            slab = self._slabs[i]
            if slab.discard(block.block_id):
                if slab.live:
                    self._remove_slab(i)
                slab.clean |= 1 << slot
                if self.blocks_per_slab[block.group_id] > 1:
                    del self._blocks[block.key]
                self._index_slab(i)
        self._emit_block_removed_events(hashes)
        if self.prefix_index is not None:
            for key in hashes:
                self._remove_prefix(key, cascade)
        return True

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        for block in blocks:
            if block.is_null:
                continue
            if not block.ref_cnt:
                g = block.group_id
                i, slot = divmod(block.block_id, self.blocks_per_slab[g])
                slab = self._slabs[i]
                self._remove_slab(i)
                slab.discard(block.block_id)
                slab.clean &= ~(1 << slot)
                self._blocks[block.key] = block
                slab.live += 1
                self._index_slab(i)
            block.ref_cnt += 1
            if self.metrics_collector:
                self.metrics_collector.on_block_accessed(block)

    def is_block_writable(self, block: KVCacheBlock) -> bool:
        return not block.is_null and block.ref_cnt == 1 and not self._is_retained(block)

    def free_blocks(
        self, ordered_blocks: Iterable[KVCacheBlock], evict_first: bool = False
    ) -> None:
        clean = []
        for block in ordered_blocks:
            if block.is_null:
                continue
            if block.pool is not None and block.pool is not self._weak_self:
                if (pool := block.pool()) is not None:
                    pool.free_blocks([block], evict_first)
                continue
            block.ref_cnt -= 1
            if block.ref_cnt:
                continue
            i, slot = divmod(block.block_id, self.blocks_per_slab[block.group_id])
            slab = self._slabs[i]
            self._remove_slab(i)
            slab.live -= 1
            if self._is_retained(block):
                queue = slab.deprioritized if evict_first else slab.retained
                queue[block.block_id] = next(self._clock)
            else:
                slab.clean |= 1 << slot
                if self.metrics_collector:
                    self.metrics_collector.on_block_evicted(block)
                if self.blocks_per_slab[block.group_id] > 1:
                    del self._blocks[block.key]
            self._index_slab(i)
            if not slab.live and slab.age[0] == 0:
                clean.append(i)
        # Prepend the batch in the caller's reuse order.
        for i in reversed(clean):
            self._idle[0].move_to_end(i, last=False)

    def evict_blocks(self, block_ids: Iterable[tuple[int, int]]) -> None:
        for key in block_ids:
            if (block := self._blocks.get(key)) is not None:
                self._maybe_evict_cached_block(block)

    def can_reset_prefix_cache(self) -> bool:
        in_use = self.num_gpu_blocks - 1 - self.get_num_free_blocks()
        if in_use:
            logger.warning(
                "Failed to reset prefix cache: %d slabs still in use", in_use
            )
            return False
        return True

    def reset_prefix_cache(self) -> bool:
        if not self.can_reset_prefix_cache():
            return False
        for key in list(self._reuse_watchers):
            block = self._blocks[key]
            for watcher in self._reuse_watchers.pop(key):
                watcher(block)
        for key, block in list(self._blocks.items()):
            block.reset_hash()
            if self.blocks_per_slab[block.group_id] > 1:
                del self._blocks[key]
        self.cached_block_hash_to_block.clear()
        if self.prefix_index is not None:
            self.prefix_index.nodes.clear()
        self.cached_block_hashes_by_block.clear()
        self._unmaterialized_block_ids.clear()
        for queue in self._idle[1:]:
            for i in list(queue):
                slab = self._slabs[i]
                slab.retained.clear()
                slab.deprioritized.clear()
                slab.clean = (1 << self.blocks_per_slab[slab.owner]) - 1
                self._index_slab(i)
        for heap in self._victims:
            heap.clear()
        if self.metrics_collector:
            self.metrics_collector.reset()
        if self.enable_kv_cache_events:
            self.kv_event_queue.append(AllBlocksCleared())
        logger.info("Successfully reset prefix cache")
        return True

    def iter_free_blocks(self) -> Iterator[KVCacheBlock]:
        """Yield idle slabs in reuse order for lazy offload scans."""
        for queue in self._idle:
            for i in queue:
                slab = self._slabs[i]
                if slab.deprioritized or slab.retained:
                    for bid in (*slab.deprioritized, *slab.retained):
                        yield self._blocks[slab.owner, bid]
                else:
                    yield self.blocks[i]

    def get_num_free_blocks(self) -> int:
        """Return the number of idle physical slabs."""
        return sum(map(len, self._idle))

    def get_num_uncached_free_blocks(self, limit: int) -> int:
        return min(limit, len(self._idle[0]))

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
