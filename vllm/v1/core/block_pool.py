# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import weakref
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from itertools import chain, islice, pairwise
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
from vllm.utils.math_utils import cdiv, round_down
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
from vllm.v1.core.prefix_cache_lookup import (
    find_group_cache_hit,
    match_limited_context_groups,
)
from vllm.v1.kv_cache_interface import PrefixLookupGroup
from vllm.v1.request import Request

logger = init_logger(__name__)


def _contiguous_ranges(indices: Sequence[int]) -> Iterator[range]:
    """Split sorted block indices at gaps in the cache."""
    if not indices:
        return
    start = indices[0]
    for prev, curr in pairwise(indices):
        if curr != prev + 1:
            yield range(start, prev + 1)
            start = curr
    yield range(start, indices[-1] + 1)


class BlockHashToBlockMap:
    """Cache of blocks that are used for prefix caching, from block hash to
    one or more cached blocks of the pool.

    Cached blocks may be in use or held for reuse by the checkpoint cache.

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


@dataclass(slots=True)
class CheckpointNode:
    parent: BlockHash | None
    num_tokens: int
    # Each group needs blocks from first_block onwards. Only the suffix
    # beyond the parent's complete blocks is stored here.
    first_block: list[int]
    blocks: list[list[KVCacheBlock]]
    children: set[BlockHash] = field(default_factory=set)


class CheckpointCache:
    """Index resumable prefixes and reclaim their blocks under pressure."""

    def __init__(self, pool: "BlockPool") -> None:
        self.blocks = pool.blocks
        self.pools: list[weakref.ReferenceType[BlockPool]] = []
        self.block_sizes: dict[int, int] = {}
        self.full_context_groups: list[PrefixLookupGroup] = []
        self.limited_context_groups: list[PrefixLookupGroup] = []
        self.hash_block_size = pool.hash_block_size
        self.null_block = pool.null_block
        self.nodes: dict[BlockHash, CheckpointNode] = {}
        # Bounds lookups so a miss does not scan the whole prompt.
        self.max_tokens = 0
        # An individual block can be cached before a checkpoint covers it.
        self.eviction_order: OrderedDict[BlockHash | int, None] = OrderedDict()
        # Active prompts are evicted last. A shared prompt can outlive its
        # checkpoint, so count requests independently of queue membership.
        self._active_prompts: OrderedDict[BlockHash | int, None] = OrderedDict()
        self._prompt_refs: Counter[BlockHash] = Counter()

    def _eviction_queue(
        self, key: BlockHash | int
    ) -> OrderedDict[BlockHash | int, None]:
        return self._active_prompts if key in self._prompt_refs else self.eviction_order

    def acquire_prompt(self, key: BlockHash) -> None:
        self._prompt_refs[key] += 1
        if key in self.eviction_order:
            del self.eviction_order[key]
            self._active_prompts[key] = None

    def release_prompt(self, key: BlockHash) -> None:
        self._prompt_refs[key] -= 1
        if not self._prompt_refs[key]:
            del self._prompt_refs[key]
            if key in self._active_prompts:
                del self._active_prompts[key]
                self.eviction_order[key] = None

    def find_checkpoint(
        self,
        block_hashes: list[BlockHash],
        max_length: int,
        alignment: int,
    ) -> BlockHash | None:
        """Find the longest indexed prefix at an aligned token boundary."""
        if not self.nodes:
            return None
        max_length = min(max_length, self.max_tokens)
        end = round_down(max_length, alignment) // self.hash_block_size
        step = alignment // self.hash_block_size
        for pos in range(end, 0, -step):
            key = block_hashes[pos - 1]
            if key in self.nodes:
                return key
        return None

    def insert(
        self, prefix_hash: BlockHash, node: CheckpointNode, num_prompt_tokens: int
    ) -> None:
        self.nodes[prefix_hash] = node
        self.max_tokens = max(self.max_tokens, node.num_tokens)
        for block in chain.from_iterable(node.blocks):
            if not block.ref_cnt:
                self.eviction_order.pop(block.block_id, None)
            block.cache_ref_cnt += 1
        self._eviction_queue(prefix_hash)[prefix_hash] = None
        if node.parent is not None:
            parent = self.nodes[node.parent]
            parent.children.add(prefix_hash)
            queue = self._eviction_queue(node.parent)
            if not self.limited_context_groups or len(parent.children) > 1:
                queue.pop(node.parent, None)
            elif node.num_tokens > num_prompt_tokens:
                # Refresh the prompt on the first decode checkpoint. After
                # that, evict the superseded decode first unless it is reused.
                queue.move_to_end(
                    node.parent, last=parent.num_tokens <= num_prompt_tokens
                )

    def touch(self, key: BlockHash | int) -> None:
        """Refresh only the matched checkpoint or standalone block."""
        queue = self._eviction_queue(key)
        if key in queue:
            queue.move_to_end(key)

    def _inherited_block_range(
        self, node: CheckpointNode, gid: int, first_block: int
    ) -> tuple[int, int]:
        """Return the block indices [start, end) a descendant can reuse."""
        size = self.block_sizes[gid]
        num_full_blocks = node.num_tokens // size
        if first_block >= num_full_blocks:
            return 0, 0
        # The checkpoint stores only a suffix, including any partial tail.
        block_offset = cdiv(node.num_tokens, size) - len(node.blocks[gid])
        return max(0, first_block - block_offset), num_full_blocks - block_offset

    def _pool_for(self, group: PrefixLookupGroup) -> "BlockPool":
        pool = self.pools[group.group_ids[0]]()
        assert pool is not None
        return pool

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_length: int,
        alignment: int,
        num_request_tokens: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        """Return blocks, resumable tokens and any extra shared prefix."""
        hit = round_down(
            min(max_length, len(block_hashes) * self.hash_block_size), alignment
        )
        full = self.full_context_groups
        limited = self.limited_context_groups
        if len(self.pools) == 1 and full:
            group = full[0]
            blocks, hit = find_group_cache_hit(
                group, self._pool_for(group), block_hashes, hit, alignment
            )
            return blocks, hit, 0

        blocks_by_group, cached = self._get_checkpoint_blocks(
            block_hashes, hit, alignment
        )
        if cached == hit:
            return tuple(blocks_by_group), hit, 0

        # Each lookup narrows the next one. The first match gives the shared
        # prefix, even if a later group must resume earlier.
        shared = cached
        for group in full:
            start = cached // group.block_size
            blocks, hit = find_group_cache_hit(
                group,
                self._pool_for(group),
                block_hashes,
                hit,
                alignment,
                start_block=start,
            )
            for gid, group_blocks in zip(group.group_ids, blocks):
                blocks_by_group[gid][start:] = group_blocks
            shared = max(shared, hit)

        if limited and hit > cached:
            matches, hit, first_hit = match_limited_context_groups(
                limited,
                self._pool_for(limited[0]),
                block_hashes,
                hit,
                alignment,
                num_request_tokens,
                min_length=cached,
            )
            for gid, group_blocks in matches.items():
                blocks_by_group[gid] = group_blocks
            shared = max(shared, first_hit)

        for group in full:
            if not group.manager_cls.retains_longer_hit:
                self._truncate_hit(group, blocks_by_group, block_hashes, hit)
        extra = shared - hit if limited else 0
        return tuple(blocks_by_group), hit, extra

    def _truncate_hit(
        self,
        group: PrefixLookupGroup,
        blocks_by_group: list[list[KVCacheBlock]],
        block_hashes: list[BlockHash],
        hit_length: int,
    ) -> None:
        """Trim a longer attention hit to the common checkpoint."""
        num_blocks = cdiv(hit_length, group.block_size)
        for gid in group.group_ids:
            group_blocks = blocks_by_group[gid]
            del group_blocks[num_blocks:]
            if not hit_length % group.block_size:
                continue
            pool = self._pool_for(group)
            if pool.is_block_unmaterialized(group_blocks[-1]):
                # A same-step block cannot be copied before the forward pass.
                key = block_hashes[hit_length // self.hash_block_size - 1]
                cached = pool.get_cached_block(key, [gid])
                if cached and not pool.is_block_unmaterialized(cached[0]):
                    group_blocks[-1] = cached[0]

    def _get_checkpoint_blocks(
        self, block_hashes: list[BlockHash], end: int, alignment: int
    ) -> tuple[list[list[KVCacheBlock]], int]:
        blocks_by_group: list[list[KVCacheBlock]] = [[] for _ in self.pools]
        key = self.find_checkpoint(block_hashes, end, alignment)
        if key is None:
            return blocks_by_group, 0
        node = self.nodes[key]
        for gid, size in self.block_sizes.items():
            first = node.first_block[gid]
            count = cdiv(node.num_tokens, size) - first
            group_blocks = blocks_by_group[gid]
            group_blocks.extend(reversed(node.blocks[gid]))
            ancestor = node
            while len(group_blocks) < count:
                assert ancestor.parent is not None
                ancestor = self.nodes[ancestor.parent]
                start, end = self._inherited_block_range(ancestor, gid, first)
                group_blocks.extend(reversed(ancestor.blocks[gid][start:end]))
            group_blocks.reverse()
            if first:
                group_blocks[:0] = [self.null_block] * first
        return blocks_by_group, node.num_tokens

    def release(self, blocks: list[KVCacheBlock], evict_first: bool = False) -> None:
        """Queue idle blocks in caller order, ahead of any checkpoints."""
        if self.nodes or evict_first:
            for block in reversed(blocks):
                self.eviction_order[block.block_id] = None
                self.eviction_order.move_to_end(block.block_id, last=False)
        else:
            for block in blocks:
                self.eviction_order[block.block_id] = None

    def _iter_released_blocks(
        self, node: CheckpointNode, child: CheckpointNode | None
    ) -> Iterator[KVCacheBlock]:
        """Yield references the child does not inherit."""
        if child is None:
            yield from chain.from_iterable(node.blocks)
            return

        for gid in self.block_sizes:
            blocks = node.blocks[gid]
            start, end = self._inherited_block_range(node, gid, child.first_block[gid])
            for i in range(start):
                yield blocks[i]
            for i in range(end, len(blocks)):
                yield blocks[i]

    def _iter_queued_blocks(self, limit: int) -> Iterator[KVCacheBlock]:
        # A parent and its only child can appear in either order.
        pending_parents: set[BlockHash] = set()
        for key in islice(chain(self.eviction_order, self._active_prompts), limit):
            if isinstance(key, int):
                yield self.blocks[key]
                continue

            node = self.nodes[key]
            if node.children and key not in pending_parents:
                pending_parents.add(key)
                # Branch points are outside the eviction queue.
                (child,) = node.children
                yield from self._iter_released_blocks(node, self.nodes[child])
                continue

            # A leaf can release history inherited from earlier victims.
            # With full context only, its parent becomes the next victim.
            yield from chain.from_iterable(node.blocks)
            while node.parent is not None:
                if self.limited_context_groups and node.parent not in pending_parents:
                    # When this parent comes up, its child is already gone.
                    pending_parents.add(node.parent)
                    break
                node = self.nodes[node.parent]
                if len(node.children) > 1:
                    break
                yield from chain.from_iterable(node.blocks)

    def iter_best_effort_eviction_candidates(
        self, max_checkpoints: int
    ) -> Iterator[KVCacheBlock]:
        """Preview idle blocks for lazy offloading. Consume before mutation."""
        # Bound both the queue walk and the work on long prefixes.
        blocks = self._iter_queued_blocks(max_checkpoints)
        if not self.nodes:
            # Each queued block is already idle and appears only once.
            yield from blocks
            return

        seen: set[int] = set()
        for block in islice(blocks, 4 * max_checkpoints):
            if not block.ref_cnt and block.block_id not in seen:
                seen.add(block.block_id)
                yield block

    def evict(self, num_blocks: int) -> list[KVCacheBlock]:
        """Evict in queue order until at least num_blocks are available."""
        released: list[KVCacheBlock] = []
        while len(released) < num_blocks:
            queue = self.eviction_order or self._active_prompts
            key, _ = queue.popitem(last=False)
            if isinstance(key, int):
                released.append(self.blocks[key])
            else:
                # Children or active requests may still need every block.
                released.extend(self._evict(key))
        return released

    def clear(self) -> None:
        self.nodes.clear()
        self.max_tokens = 0
        self.eviction_order.clear()
        self._active_prompts.clear()
        self._prompt_refs.clear()

    def invalidate(self) -> None:
        """Drop checkpoints that depend on a discarded block."""
        # Parents precede their children. Only the last missing complete block
        # in each group matters: earlier ones leave the window first.
        missing: dict[BlockHash, dict[int, int]] = {}
        for key, node in self.nodes.items():
            if node.parent is not None and node.parent in missing:
                for gid, index in missing[node.parent].items():
                    if index >= node.first_block[gid]:
                        missing.setdefault(key, {})[gid] = index
            for gid, size in self.block_sizes.items():
                group_blocks = node.blocks[gid]
                for i, block in enumerate(group_blocks):
                    if block.block_hash is not None:
                        continue
                    lost = missing.setdefault(key, {})
                    index = cdiv(node.num_tokens, size) - len(group_blocks) + i
                    if index < node.num_tokens // size:
                        lost[gid] = index

        # Remove children first to avoid copying history into invalid nodes.
        released = [block for key in reversed(missing) for block in self._evict(key)]
        self.release(released, evict_first=True)

    def _evict(self, prefix_hash: BlockHash) -> list[KVCacheBlock]:
        node = self.nodes.pop(prefix_hash)
        self._eviction_queue(prefix_hash).pop(prefix_hash, None)
        if node.parent is not None:
            parent = self.nodes[node.parent]
            parent.children.remove(prefix_hash)
            parent.children.update(node.children)
            queue = self._eviction_queue(node.parent)
            if len(parent.children) > 1:
                queue.pop(node.parent, None)
            elif self.limited_context_groups:
                queue[node.parent] = None
            elif not parent.children:
                # Full context can only reclaim the tail of a prefix.
                queue[node.parent] = None
                queue.move_to_end(node.parent, last=False)

        # Transfer existing references to one child. Each other child
        # takes a new reference to the blocks it inherits.
        first_child = None
        for child_hash in node.children:
            child = self.nodes[child_hash]
            if first_child is None:
                first_child = child
            child.parent = node.parent
            for gid in self.block_sizes:
                start, end = self._inherited_block_range(
                    node, gid, child.first_block[gid]
                )
                blocks = node.blocks[gid][start:end]
                child.blocks[gid][:0] = blocks
                if child is not first_child:
                    for block in blocks:
                        block.cache_ref_cnt += 1

        released = []
        for block in self._iter_released_blocks(node, first_child):
            block.cache_ref_cnt -= 1
            if (
                not block.cache_ref_cnt
                and not block.ref_cnt
                and block.block_hash is not None
            ):
                released.append(block)
        return released


class BlockPool:
    """BlockPool that manages KVCacheBlocks.
    It provides methods to allocate, free and cache the kv cache blocks. The
    free_block_queue holds immediately reusable blocks. Idle cached blocks
    remain available for admission until touched. The cached_block_hash_to_block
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
        self.checkpoint_cache = CheckpointCache(self)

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

        new_block_hashes = block_hashes[num_cached_blocks:]
        event_indices: list[int] | None = [] if self.enable_kv_cache_events else None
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
            if event_indices is not None:
                event_indices.append(num_cached_blocks + i)

        if event_indices:
            self.emit_cached_block_events(
                request, event_indices, block_size, kv_cache_group_id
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
        block_indices: Sequence[int],
        block_size: int,
        kv_cache_group_id: int,
    ) -> None:
        """Report newly cached or reused blocks in request order."""
        if not self.enable_kv_cache_events or not block_indices:
            return

        hashes = resolve_block_hashes(
            request.block_hashes, self.hash_block_size, block_size
        )
        curr_mm_idx = 0
        if request.mm_features and block_indices[0]:
            start = block_indices[0] * block_size
            curr_mm_idx, _ = get_mm_features_in_window(
                request.mm_features, start, start + block_size
            )

        lora = request.lora_request
        for run in _contiguous_ranges(block_indices):
            block_hashes: list[ExternalBlockHash] = []
            extra_keys: list[tuple[Any, ...] | None] = []
            lookahead: list[list[int]] | None = (
                [] if self.num_hash_lookahead_tokens else None
            )
            for idx in run:
                end = (idx + 1) * block_size
                block_hashes.append(maybe_convert_block_hash(hashes[idx]))
                keys, curr_mm_idx = self.generate_event_extra_keys(
                    request, idx * block_size, end, curr_mm_idx
                )
                extra_keys.append(keys)
                if lookahead is not None:
                    lookahead.append(self.get_lookahead_token_ids(request, end))

            parent = (
                maybe_convert_block_hash(hashes[run.start - 1]) if run.start else None
            )
            self.kv_event_queue.append(
                BlockStored(
                    block_hashes=block_hashes,
                    parent_block_hash=parent,
                    token_ids=request.all_token_ids[
                        run.start * block_size : run.stop * block_size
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
        """Index an existing block at a prefix boundary inside the block."""
        if block.is_null:
            return None

        assert block_size % self.hash_block_size == 0
        assert num_tokens % self.hash_block_size == 0
        idx = num_tokens // self.hash_block_size - 1
        assert 0 <= idx < len(request.block_hashes)
        key = make_block_hash_with_group_id(
            request.block_hashes[idx], kv_cache_group_id
        )
        if block.block_hash == key or self.cached_block_hash_to_block.contain(
            key, block.block_id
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
                request, [idx], self.hash_block_size, kv_cache_group_id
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
                self.checkpoint_cache.release([block])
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
        """Move a running request's cached tail to a private copy."""
        assert dst_block.block_hash is None
        assert dst_block.block_id not in self.cached_block_hashes_by_block
        num_tokens = src_block.block_hash_num_tokens
        moved_hashes = self._remove_cached_block_hashes(src_block, emit_events=False)
        for block_hash in moved_hashes:
            # `num_tokens` only applies to the first (primary) insertion.
            self._insert_block_hash(block_hash, dst_block, num_tokens=num_tokens)
        if moved_hashes:
            self._unmaterialized_block_ids.add(dst_block.block_id)

        # Only a partial tail can move. Its hash identifies the checkpoint.
        for key in moved_hashes:
            if not src_block.cache_ref_cnt:
                break
            node = self.checkpoint_cache.nodes.get(get_block_hash(key))
            if node is None:
                continue
            group_blocks = node.blocks[get_group_id(key)]
            if group_blocks and group_blocks[-1] is src_block:
                group_blocks[-1] = dst_block
                src_block.cache_ref_cnt -= 1
                dst_block.cache_ref_cnt += 1
        assert not src_block.cache_ref_cnt

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        """Allocate free blocks, reclaiming whole prefixes under pressure."""
        queue = self.free_block_queue
        if num_blocks > self.get_num_free_blocks():
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")

        if num_blocks > queue.num_free_blocks:
            reclaimed = self.checkpoint_cache.evict(num_blocks - queue.num_free_blocks)
            for block in reclaimed:
                if self.metrics_collector:
                    self.metrics_collector.on_block_evicted(block)
                self._remove_cached_block_hashes(block)
            queue.append_n(reclaimed)

        ret = queue.popleft_n(num_blocks)
        self.num_available_blocks -= num_blocks
        if self._reuse_watchers:
            self._notify_reuse(ret)
        for block in ret:
            assert (
                block.ref_cnt == block.cache_ref_cnt == 0 and block.block_hash is None
            )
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
        caching: they join the cached queue and count as available.
        `on_reuse` fires when `get_new_blocks` hands a block out (or the
        cache is reset), so the caller can stop reading it.
        """
        blocks = list(blocks)
        for block in blocks:
            assert block.ref_cnt > 0 and not block.is_null
            self._reuse_watchers[block.block_id] = on_reuse
        self.free_blocks(blocks)

    def deprioritize_blocks(self, blocks: Iterable[KVCacheBlock]) -> None:
        """Reclaim idle copies with no remaining readers first."""
        order = self.checkpoint_cache.eviction_order
        for block in reversed(list(blocks)):
            if block.block_id in order:
                order.move_to_end(block.block_id, last=False)

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        """Acquire references to reused blocks, removing idle blocks from eviction."""
        for block in blocks:
            if block.is_null:
                continue
            if block.ref_cnt == 0:
                self.num_available_blocks -= 1
                if block.prev_free_block is not None:
                    self.free_block_queue.remove(block)
                else:
                    self.checkpoint_cache.eviction_order.pop(block.block_id, None)
            block.ref_cnt += 1
            if self.metrics_collector:
                self.metrics_collector.on_block_accessed(block)

    def is_block_writable(self, block: KVCacheBlock) -> bool:
        """Return whether a block can be mutated by its sole owner."""
        return not block.is_null and block.ref_cnt == 1 and block.block_hash is None

    def free_blocks(
        self, ordered_blocks: Iterable[KVCacheBlock], evict_first: bool = False
    ) -> None:
        """Release one active reference per block.

        Args:
            ordered_blocks: Blocks in eviction priority order, first to last.
            evict_first: Prefer evicting cached data held by another tier.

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
                if (
                    block.block_hash is None
                    and block.block_id not in self._reuse_watchers
                ):
                    free.append(block)
                    if self.metrics_collector and self.enable_caching:
                        self.metrics_collector.on_block_evicted(block)
                elif not block.cache_ref_cnt:
                    cached.append(block)

        self.free_block_queue.prepend_n(free)
        if cached:
            self.checkpoint_cache.release(cached, evict_first)
        for pool, blocks in other_pools.items():
            pool.free_blocks(blocks, evict_first=evict_first)

    def evict_blocks(self, block_ids: set[int]) -> None:
        """Discard failed writes and any checkpoints that depend on them."""
        invalidate_checkpoints = False
        for block_id in block_ids:
            assert block_id < len(self.blocks), (
                f"Invalid block_id {block_id} >= {len(self.blocks)}. "
                f"This indicates a bug in the KV connector - workers should "
                f"only report block IDs that were allocated by the scheduler."
            )
            block = self.blocks[block_id]
            if self.metrics_collector:
                self.metrics_collector.on_block_evicted(block)
            if block.block_hash is None:
                continue
            self._remove_cached_block_hashes(block)
            if block.cache_ref_cnt:
                invalidate_checkpoints = True
            if not block.ref_cnt and block.prev_free_block is None:
                if block_id in self._reuse_watchers:
                    self.checkpoint_cache.eviction_order[block_id] = None
                else:
                    self.checkpoint_cache.eviction_order.pop(block_id, None)
                    self.free_block_queue.append(block)

        if invalidate_checkpoints:
            # Surviving copies are still discoverable by hash.
            self.checkpoint_cache.invalidate()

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

        for block in self.blocks:
            block.reset_hash()
            block.cache_ref_cnt = 0
            if not block.is_null and block.prev_free_block is None:
                self.free_block_queue.append(block)

        if self.metrics_collector:
            self.metrics_collector.reset()

        logger.info("Successfully reset prefix cache")

        if self.enable_kv_cache_events:
            self.kv_event_queue.append(AllBlocksCleared())

        return True

    def get_num_free_blocks(self) -> int:
        """Count unused blocks, including those available through eviction."""
        return self.num_available_blocks

    def get_num_uncached_free_blocks(self, limit: int) -> int:
        """Count up to limit blocks available without eviction."""
        return min(limit, self.free_block_queue.num_free_blocks)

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
