# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from enum import Enum
from itertools import chain, islice
from typing import Literal

from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    get_block_hash,
    get_group_id,
)


class CheckpointEvictionPolicy(Enum):
    """Queue placement on insertion. Reuse always restores normal LRU order."""

    LRU = ("lru", "none")  # Oldest first.
    TAIL_FIRST = ("tail_first", "none")  # Leaves only, newly exposed tail first.
    PREFER_LAST = ("lru", "superseded")  # Superseded decode first, then LRU.
    PREFER_PROMPT = ("lru", "all")  # All decode first, then LRU.

    def __init__(
        self,
        order: Literal["lru", "tail_first"],
        decode_first: Literal["none", "superseded", "all"],
    ) -> None:
        self.tail_first = order == "tail_first"
        self.evict_superseded_decode_first = decode_first in ("superseded", "all")
        self.evict_latest_decode_first = decode_first == "all"


@dataclass(slots=True)
class CheckpointNode:
    parent: BlockHash | None
    num_tokens: int
    # Each group needs blocks from first_block onwards. Only the suffix
    # beyond the parent's complete blocks is stored here.
    first_block: list[int]
    blocks: list[list[KVCacheBlock]]
    children: set[BlockHash] = field(default_factory=set)

    def inherited_block_range(
        self, gid: int, size: int, first_block: int
    ) -> tuple[int, int]:
        """Return the block indices [start, end) a descendant can reuse."""
        num_full_blocks = self.num_tokens // size
        if first_block >= num_full_blocks:
            return 0, 0
        # The checkpoint stores only a suffix, including any partial tail.
        block_offset = cdiv(self.num_tokens, size) - len(self.blocks[gid])
        return max(0, first_block - block_offset), num_full_blocks - block_offset


class CheckpointCache:
    """Index resumable prefixes and evict their blocks in one shared order."""

    def __init__(self, hash_block_size: int) -> None:
        self.hash_block_size = hash_block_size
        self.eviction_policy = CheckpointEvictionPolicy.LRU
        self.nodes: dict[BlockHash, CheckpointNode] = {}
        # Only required groups have a fixed range. Optional blocks follow
        # their owner through eviction and are looked up by hash.
        self.block_sizes: dict[int, int] = {}
        self.max_tokens = 0
        # Idle copies held by another tier are reclaimed in release order.
        self._deprioritized: OrderedDict[int, KVCacheBlock] = OrderedDict()
        # Standalone blocks use their ID. Checkpoint hashes refer to nodes.
        self.eviction_order: OrderedDict[BlockHash | int, KVCacheBlock | None] = (
            OrderedDict()
        )

    def find_checkpoint(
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

    def get_checkpoint_blocks(
        self,
        node: CheckpointNode | None,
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
                start, end = ancestor.inherited_block_range(gid, size, first)
                group_blocks.extend(reversed(ancestor.blocks[gid][start:end]))
            group_blocks.reverse()
            if first:
                group_blocks[:0] = [null_block] * first
        return node.num_tokens

    def release(self, blocks: list[KVCacheBlock], evict_first: bool = False) -> None:
        if evict_first or self.nodes:
            for block in reversed(blocks):
                self.eviction_order[block.block_id] = block
                self.eviction_order.move_to_end(block.block_id, last=False)
        else:
            for block in blocks:
                self.eviction_order[block.block_id] = block

    def deprioritize(self, block: KVCacheBlock) -> None:
        # Only standalone blocks can move independently of their checkpoint.
        if self.eviction_order.get(block.block_id) is block:
            del self.eviction_order[block.block_id]
            self._deprioritized[block.block_id] = block

    def remove_block(self, block_id: int) -> None:
        if self.eviction_order.pop(block_id, None) is None:
            self._deprioritized.pop(block_id, None)

    def evict(self, num_blocks: int) -> list[KVCacheBlock]:
        """Evict in queue order until at least num_blocks are available."""
        released: list[KVCacheBlock] = []
        while self._deprioritized and len(released) < num_blocks:
            released.append(self._deprioritized.popitem(last=False)[1])
        while len(released) < num_blocks:
            key, block = self.eviction_order.popitem(last=False)
            if isinstance(key, int):
                assert block is not None
                released.append(block)
            else:
                node = self.nodes[key]
                # When a live leaf cannot free anything, reclaim its branch's
                # idle state without losing the running continuations.
                if (
                    not node.children
                    and node.parent is not None
                    and node.parent not in self.eviction_order
                    and not self.eviction_policy.tail_first
                    and all(b.ref_cnt for b in chain.from_iterable(node.blocks))
                ):
                    self.eviction_order[key] = None
                    key = node.parent
                self._evict(key, released)
        return released

    def touch(self, key: BlockHash | int) -> None:
        """Refresh only the matched checkpoint or standalone block."""
        if key in self.eviction_order:
            self.eviction_order.move_to_end(key)

    def insert(
        self, prefix_hash: BlockHash, node: CheckpointNode, num_prompt_tokens: int
    ) -> None:
        self.nodes[prefix_hash] = node
        self.max_tokens = max(self.max_tokens, node.num_tokens)
        for block in chain.from_iterable(node.blocks):
            if not block.ref_cnt:
                self.remove_block(block.block_id)
            block.cache_ref_cnt += 1

        policy = self.eviction_policy
        decode = node.num_tokens > num_prompt_tokens
        self.eviction_order[prefix_hash] = None
        if decode and policy.evict_latest_decode_first:
            self.eviction_order.move_to_end(prefix_hash, last=False)
        if node.parent is None:
            return

        parent = self.nodes[node.parent]
        parent.children.add(prefix_hash)
        # Full context needs every ancestor. Other groups can release state
        # between checkpoints, but keep branch points while children share them.
        if policy.tail_first or len(parent.children) > 1:
            self.eviction_order.pop(node.parent, None)
        elif decode and parent.num_tokens <= num_prompt_tokens:
            self.touch(node.parent)
        elif decode and policy.evict_superseded_decode_first:
            # Move the superseded checkpoint ahead of the new one.
            self.eviction_order.move_to_end(node.parent, last=False)

    def move_tail(
        self,
        src_block: KVCacheBlock,
        dst_block: KVCacheBlock,
        moved_hashes: list[BlockHashWithGroupId],
    ) -> None:
        """Update checkpoints that reference a copied partial tail."""
        for key in moved_hashes:
            node = self.nodes.get(get_block_hash(key))
            if node is None:
                continue
            group_blocks = node.blocks[get_group_id(key)]
            if group_blocks and group_blocks[-1] is src_block:
                group_blocks[-1] = dst_block
                src_block.cache_ref_cnt -= 1
                dst_block.cache_ref_cnt += 1
                if not src_block.cache_ref_cnt:
                    break
        assert not src_block.cache_ref_cnt

    def _iter_released_blocks(
        self, node: CheckpointNode, child: CheckpointNode | None
    ) -> Iterator[KVCacheBlock]:
        """Yield references the child does not inherit."""
        if child is None:
            yield from chain.from_iterable(node.blocks)
            return

        for gid, size in self.block_sizes.items():
            blocks = node.blocks[gid]
            start, end = node.inherited_block_range(gid, size, child.first_block[gid])
            for i in range(start):
                yield blocks[i]
            for i in range(end, len(blocks)):
                yield blocks[i]

    def _iter_queued_blocks(self, limit: int) -> Iterator[KVCacheBlock]:
        # A parent and its only child can appear in either order.
        pending_parents: set[BlockHash] = set()
        for key, block in islice(self.eviction_order.items(), limit):
            if isinstance(key, int):
                assert block is not None
                yield block
                continue

            node = self.nodes[key]
            if node.children and key not in pending_parents:
                pending_parents.add(key)
                # Branch points are outside the eviction queue.
                (child,) = node.children
                yield from self._iter_released_blocks(node, self.nodes[child])
                continue

            # A leaf can release history inherited from earlier victims.
            # In tail-first order its parent becomes the next victim.
            yield from chain.from_iterable(node.blocks)
            while node.parent is not None:
                if (
                    not self.eviction_policy.tail_first
                    and node.parent not in pending_parents
                ):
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
        if self._deprioritized:
            yield from islice(self._deprioritized.values(), max_checkpoints)
            max_checkpoints -= len(self._deprioritized)
            if max_checkpoints <= 0:
                return

        # Bound both the queue walk and the work on long prefixes.
        if not self.nodes:
            for block in islice(self.eviction_order.values(), max_checkpoints):
                assert block is not None
                yield block
            return

        blocks = self._iter_queued_blocks(max_checkpoints)
        seen: set[int] = set()
        for block in islice(blocks, 4 * max_checkpoints):
            if not block.ref_cnt and block.block_id not in seen:
                seen.add(block.block_id)
                yield block

    def clear(self) -> None:
        self.nodes.clear()
        self.max_tokens = 0
        self.eviction_order.clear()
        self._deprioritized.clear()

    def invalidate(self, replacements: dict[int, KVCacheBlock | None]) -> None:
        """Use surviving copies or drop checkpoints that need a discarded block."""
        # Parents precede their children. Only the last missing complete block
        # in each group matters: earlier ones leave the window first.
        missing: dict[BlockHash, dict[int, int]] = {}
        for key, node in self.nodes.items():
            if node.parent is not None and node.parent in missing:
                for gid, index in missing[node.parent].items():
                    if index >= node.first_block[gid]:
                        missing.setdefault(key, {})[gid] = index
            for gid, blocks in enumerate(node.blocks):
                for offset in reversed(range(len(blocks))):
                    block = blocks[offset]
                    if block.block_id not in replacements:
                        continue
                    replacement = replacements[block.block_id]
                    if replacement is not None:
                        blocks[offset] = replacement
                        block.cache_ref_cnt -= 1
                        replacement.cache_ref_cnt += 1
                        self.remove_block(replacement.block_id)
                    elif gid not in self.block_sizes:
                        # Losing optional draft KV leaves the target usable.
                        blocks.pop(offset)
                        block.cache_ref_cnt -= 1
                    else:
                        lost = missing.setdefault(key, {})
                        size = self.block_sizes[gid]
                        index = cdiv(node.num_tokens, size) - len(blocks) + offset
                        if index < node.num_tokens // size:
                            lost[gid] = max(lost.get(gid, -1), index)

        # Remove children first to avoid copying history into invalid nodes.
        released: list[KVCacheBlock] = []
        for key in reversed(missing):
            self.eviction_order.pop(key, None)
            self._evict(key, released)
        self.release(released, evict_first=True)

    def _evict(self, prefix_hash: BlockHash, released: list[KVCacheBlock]) -> None:
        node = self.nodes.pop(prefix_hash)
        if not self.nodes:
            self.max_tokens = 0
        if node.parent is not None:
            parent = self.nodes[node.parent]
            parent.children.remove(prefix_hash)
            parent.children.update(node.children)
            tail_first = self.eviction_policy.tail_first
            if parent.children and (tail_first or len(parent.children) > 1):
                self.eviction_order.pop(node.parent, None)
            else:
                self.eviction_order[node.parent] = None
                if tail_first:
                    # Evict the newly exposed tail next.
                    self.eviction_order.move_to_end(node.parent, last=False)

        # Transfer existing references to one child. Each other child
        # takes a new reference to the blocks it inherits.
        first_child = None
        for child_hash in node.children:
            child = self.nodes[child_hash]
            if first_child is None:
                first_child = child
            child.parent = node.parent
            for gid, blocks in enumerate(node.blocks):
                if (size := self.block_sizes.get(gid)) is not None:
                    start, end = node.inherited_block_range(
                        gid, size, child.first_block[gid]
                    )
                    blocks = blocks[start:end]
                child.blocks[gid][:0] = blocks
                if child is not first_child:
                    for block in blocks:
                        block.cache_ref_cnt += 1

        for block in self._iter_released_blocks(node, first_child):
            block.cache_ref_cnt -= 1
            if (
                not block.cache_ref_cnt
                and not block.ref_cnt
                and block.block_hash is not None
            ):
                released.append(block)
