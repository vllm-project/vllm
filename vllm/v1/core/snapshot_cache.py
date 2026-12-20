# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from enum import Enum, auto
from itertools import chain, islice
from typing import TYPE_CHECKING

from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    get_block_hash,
    get_group_id,
)
from vllm.v1.core.snapshot_block_pool import SnapshotBlockPool

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import PrefixLookupGroup


def _owner(block: KVCacheBlock) -> SnapshotBlockPool:
    # Each KV group has one pool. HiSparse snapshots span host and device groups.
    pool = block.pool() if block.pool is not None else None
    assert isinstance(pool, SnapshotBlockPool)
    return pool


class SnapshotEvictionPolicy(Enum):
    """Evict early candidates in FIFO order, then use LRU. A hit restores LRU."""

    TAIL_FIRST = auto()  # Oldest leaf, then its parent.
    PREFER_RECENT_PROMPTS = auto()  # Decode snapshots and older prompts first.
    PREFER_LAST = auto()  # Superseded decode snapshots and older prompts first.


@dataclass(slots=True)
class SnapshotNode:
    parent: BlockHash | None
    num_tokens: int
    # Each group needs blocks from first_block onwards. Only the suffix
    # beyond the parent's complete blocks is stored here.
    first_block: list[int]
    blocks: list[list[KVCacheBlock]]
    children: set[BlockHash] = field(default_factory=set)
    completed_prompt: bool = False

    def inherited_range(self, gid: int, size: int, first_block: int) -> tuple[int, int]:
        """Return the complete blocks a descendant needs, relative to our suffix."""
        offset = cdiv(self.num_tokens, size) - len(self.blocks[gid])
        start = max(first_block, offset)
        end = self.num_tokens // size
        if start >= end:
            return 0, 0
        return start - offset, end - offset


class SnapshotCache:
    """Index resumable prefixes and evict their blocks together."""

    def __init__(
        self,
        hash_block_size: int,
        groups: Sequence[PrefixLookupGroup],
    ) -> None:
        self.hash_block_size = hash_block_size
        self.nodes: dict[BlockHash, SnapshotNode] = {}
        self.max_tokens = 0
        self._evict_first: OrderedDict[BlockHash, None] = OrderedDict()
        self.lru: OrderedDict[BlockHash, None] = OrderedDict()

        self.optional_context_groups: list[PrefixLookupGroup] = []
        self.fixed_context_groups: list[PrefixLookupGroup] = []

        # Context that prefill can rebuild is optional at snapshot creation.
        # Check which blocks the next request needs at lookup.
        for group in groups:
            if group.manager_cls.can_refill_context:
                self.optional_context_groups.append(group)
            else:
                self.fixed_context_groups.append(group)

        self.has_fixed_window = any(
            not g.manager_cls.requires_full_context for g in self.fixed_context_groups
        )
        self.block_sizes = {
            i: g.block_size for g in self.fixed_context_groups for i in g.group_ids
        }
        self.eviction_policy = (
            SnapshotEvictionPolicy.PREFER_RECENT_PROMPTS
            if self.has_fixed_window
            else SnapshotEvictionPolicy.TAIL_FIRST
        )

    def find_snapshot(
        self,
        block_hashes: Sequence[BlockHash],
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

    def get_snapshot_blocks(
        self,
        node: SnapshotNode | None,
        blocks_by_group: list[list[KVCacheBlock]],
        null_block: KVCacheBlock,
    ) -> int:
        if node is None:
            return 0
        for gid, size in self.block_sizes.items():
            first = node.first_block[gid]
            count = cdiv(node.num_tokens, size) - first
            group_blocks = blocks_by_group[gid]
            group_blocks.extend(reversed(node.blocks[gid]))
            ancestor = node
            while len(group_blocks) < count:
                assert ancestor.parent is not None
                ancestor = self.nodes[ancestor.parent]
                start, end = ancestor.inherited_range(gid, size, first)
                group_blocks.extend(reversed(ancestor.blocks[gid][start:end]))
            group_blocks.reverse()
            if first:
                group_blocks[:0] = [null_block] * first
        return node.num_tokens

    def finish_request(self, key: BlockHash) -> None:
        """Mark this prompt complete and keep the last two prompts in LRU order."""
        if self.eviction_policy is SnapshotEvictionPolicy.TAIL_FIRST:
            return
        node = self.nodes.get(key)
        if node is None or node.completed_prompt:
            return
        node.completed_prompt = True

        # For consecutive prompts A → B → C, evict A first. Intermediate
        # prefill chunks and decode snapshots break the chain.
        for _ in range(2):
            if node.parent is None:
                return
            key = node.parent
            node = self.nodes[key]
            if not node.completed_prompt:
                return
        if len(node.children) <= 2:
            self._deprioritize(key)

    def _deprioritize(self, key: BlockHash) -> None:
        if key in self.lru:
            self._evict_first[key] = self.lru.pop(key)

    def evict_in_order(self, pool: SnapshotBlockPool) -> Iterator[BlockHash]:
        """Yield each evicted prefix after its blocks return to their pools."""
        tail_first = self.eviction_policy is SnapshotEvictionPolicy.TAIL_FIRST
        # A shared prefix gets one trip to the back of LRU per allocation.
        remaining = len(self._evict_first) + len(self.lru)
        while self._evict_first or self.lru:
            queue = self._evict_first or self.lru
            key, _ = queue.popitem(last=False)
            first_pass = remaining > 0
            remaining -= 1
            node = self.nodes[key]
            defer_shared = first_pass and queue is self.lru and len(node.children) > 1
            # After trying the other leaves, tail-first may have to remove
            # a fully referenced leaf to reach its idle parent.
            check_readers = first_pass or not tail_first
            if defer_shared or (
                check_readers
                and all(
                    b.ref_cnt or (first_pass and b.pool is not pool._weak_self)
                    for b in chain.from_iterable(node.blocks)
                )
            ):
                self.lru[key] = None
            else:
                self._evict(key)
                yield key

    def touch(self, key: BlockHash) -> None:
        """Refresh only the matched snapshot."""
        if key in self.lru:
            self.lru.move_to_end(key)
        elif key in self._evict_first:
            self.lru[key] = self._evict_first.pop(key)

    def insert(
        self, prefix_hash: BlockHash, node: SnapshotNode, num_prompt_tokens: int
    ) -> None:
        self.nodes[prefix_hash] = node
        self.max_tokens = max(self.max_tokens, node.num_tokens)
        for blocks in node.blocks:
            if blocks:
                _owner(blocks[0]).retain_for_snapshot(blocks)

        policy = self.eviction_policy
        decode = node.num_tokens > num_prompt_tokens
        if decode and policy is SnapshotEvictionPolicy.PREFER_RECENT_PROMPTS:
            self._evict_first[prefix_hash] = None
        else:
            self.lru[prefix_hash] = None

        if node.parent is None:
            return
        parent = self.nodes[node.parent]
        parent.children.add(prefix_hash)
        if policy is SnapshotEvictionPolicy.TAIL_FIRST:
            self.lru.pop(node.parent, None)
        elif decode and parent.num_tokens <= num_prompt_tokens:
            self.touch(node.parent)
        elif decode:
            self._deprioritize(node.parent)

    def add_optional_blocks(
        self, node: SnapshotNode, gid: int, blocks: list[KVCacheBlock]
    ) -> None:
        held = {b.block_hash for b in node.blocks[gid]}
        for block in blocks:
            if (
                block.block_hash is not None
                and not block.cache_ref_cnt
                and block.block_hash not in held
            ):
                node.blocks[gid].append(block)
                _owner(block).retain_for_snapshot((block,))

    def move_tail(
        self,
        src_block: KVCacheBlock,
        dst_block: KVCacheBlock,
        moved_hashes: list[BlockHashWithGroupId],
    ) -> None:
        """Update snapshots that reference a copied partial tail."""
        for key in moved_hashes:
            node = self.nodes.get(get_block_hash(key))
            blocks = node.blocks[get_group_id(key)] if node else None
            if not blocks or blocks[-1] is not src_block:
                continue
            blocks[-1] = dst_block
            _owner(src_block).release_from_snapshot((src_block,))
            _owner(dst_block).retain_for_snapshot((dst_block,))
            if not src_block.cache_ref_cnt:
                break
        assert not src_block.cache_ref_cnt

    def _released_groups(
        self, node: SnapshotNode, child: SnapshotNode | None = None
    ) -> Iterator[list[KVCacheBlock]]:
        """Yield the blocks each group releases after inheritance."""
        if child is None:
            yield from node.blocks
            return

        for gid, size in self.block_sizes.items():
            blocks = node.blocks[gid]
            start, end = node.inherited_range(gid, size, child.first_block[gid])
            if start:
                yield blocks[:start]
            if end < len(blocks):
                yield blocks[end:] if end else blocks

    def preview_evictions(self, limit: int) -> Iterator[KVCacheBlock]:
        """Preview blocks near eviction for lazy offloading. Consume before mutation."""
        tail_first = self.eviction_policy is SnapshotEvictionPolicy.TAIL_FIRST
        # A parent can release its shared history once both it and its child
        # have come up for eviction, in either order.
        pending_parents: set[BlockHash] = set()
        for key in islice(chain(self._evict_first, self.lru), limit):
            node = self.nodes[key]
            if len(node.children) == 1 and key not in pending_parents:
                # Parent first. The child still needs part of its history.
                pending_parents.add(key)
                (child,) = node.children
                yield from chain.from_iterable(
                    self._released_groups(node, self.nodes[child])
                )
                continue

            # Walk back from the leaf until a branch or a parent still queued.
            # Tail-first eviction puts each newly exposed parent at the front.
            while len(node.children) <= 1:
                yield from chain.from_iterable(node.blocks)
                parent = node.parent
                if parent is None:
                    break
                if not tail_first and parent not in pending_parents:
                    pending_parents.add(parent)
                    break
                node = self.nodes[parent]

    def clear(self) -> None:
        for node in self.nodes.values():
            for blocks in node.blocks:
                if blocks:
                    _owner(blocks[0]).release_from_snapshot(blocks)
        self.nodes.clear()
        self.max_tokens = 0
        self.lru.clear()
        self._evict_first.clear()

    def invalidate(self) -> None:
        """Drop snapshots that lost a required block, directly or by inheritance."""
        # An invalidated block has lost its hash. IDs are local to each pool.
        # Parents precede children. Eviction transfers only the blocks a child
        # needs, so we check inherited blocks when we reach that child.
        for key in list(self.nodes):
            node = self.nodes[key]
            invalid = False
            for gid, blocks in enumerate(node.blocks):
                if gid in self.block_sizes:
                    invalid = invalid or any(b.block_hash is None for b in blocks)
                    continue
                # The next request may refill the missing context.
                for offset in reversed(range(len(blocks))):
                    if blocks[offset].block_hash is None:
                        block = blocks.pop(offset)
                        _owner(block).release_from_snapshot((block,))
            if invalid:
                self.lru.pop(key, None)
                self._evict_first.pop(key, None)
                self._evict(key)

    def _evict(self, prefix_hash: BlockHash) -> None:
        node = self.nodes.pop(prefix_hash)
        if not self.nodes:
            self.max_tokens = 0
        if node.parent is not None:
            parent = self.nodes[node.parent]
            parent.children.remove(prefix_hash)
            parent.children.update(node.children)
            if (
                self.eviction_policy is SnapshotEvictionPolicy.TAIL_FIRST
                and not parent.children
            ):
                self.lru[node.parent] = None
                self.lru.move_to_end(node.parent, last=False)
            elif not node.children and parent.children:
                # The surviving continuations still share this prefix.
                self.touch(node.parent)

        # Transfer existing references to one child. Each other child
        # takes a new reference to the blocks it inherits.
        first_child = None
        only_child = len(node.children) == 1
        for child_hash in node.children:
            child = self.nodes[child_hash]
            if first_child is None:
                first_child = child
            child.parent = node.parent
            for gid, blocks in enumerate(node.blocks):
                size = self.block_sizes.get(gid)
                # Avoid copying a growing prefix down a chain of evictions.
                if only_child and (
                    size is None
                    or (child.first_block[gid] == 0 and node.num_tokens % size == 0)
                ):
                    blocks.extend(child.blocks[gid])
                    child.blocks[gid] = blocks
                    node.blocks[gid] = []
                    continue
                if size is not None:
                    start, end = node.inherited_range(gid, size, child.first_block[gid])
                    blocks = blocks[start:end]
                child.blocks[gid][:0] = blocks
                if child is not first_child and blocks:
                    _owner(blocks[0]).retain_for_snapshot(blocks)

        for blocks in self._released_groups(node, first_child):
            if blocks:
                _owner(blocks[0]).release_from_snapshot(blocks)
