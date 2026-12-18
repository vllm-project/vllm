# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from enum import Enum, auto
from itertools import chain, islice

from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    get_block_hash,
    get_group_id,
)


class CheckpointEvictionPolicy(Enum):
    """Evict early candidates in FIFO order, then use LRU. A hit restores LRU."""

    TAIL_FIRST = auto()  # Oldest leaf, then its parent.
    PREFER_RECENT_PROMPTS = auto()  # Decode checkpoints and older prompts first.
    PREFER_LAST = auto()  # Superseded decode checkpoints and older prompts first.


@dataclass(slots=True)
class CheckpointNode:
    parent: BlockHash | None
    num_tokens: int
    # Each group needs blocks from first_block onwards. Only the suffix
    # beyond the parent's complete blocks is stored here.
    first_block: list[int]
    blocks: list[list[KVCacheBlock]]
    children: set[BlockHash] = field(default_factory=set)
    completed_prompt: bool = False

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
    """Index resumable prefixes and evict their blocks together."""

    def __init__(self, hash_block_size: int) -> None:
        self.hash_block_size = hash_block_size
        self.eviction_policy = CheckpointEvictionPolicy.TAIL_FIRST
        self.nodes: dict[BlockHash, CheckpointNode] = {}
        # Only required groups have a fixed range. Optional blocks follow
        # their owner through eviction and are looked up by hash.
        self.block_sizes: dict[int, int] = {}
        self.max_tokens = 0
        self._evict_first: OrderedDict[BlockHash, None] = OrderedDict()
        self.lru: OrderedDict[BlockHash, None] = OrderedDict()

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

    def finish_request(self, key: BlockHash) -> None:
        """Keep the two most recent consecutive prompts in LRU order."""
        if self.eviction_policy is CheckpointEvictionPolicy.TAIL_FIRST:
            return
        node = self.nodes.get(key)
        if node is None or node.completed_prompt:
            return
        node.completed_prompt = True

        # For consecutive prompts A → B → C, evict A first. Intermediate
        # prefill chunks and decode checkpoints break the chain.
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

    def evict(self, num_blocks: int) -> list[KVCacheBlock]:
        """Evict in queue order until at least num_blocks are available."""
        released: list[KVCacheBlock] = []
        tail_first = self.eviction_policy is CheckpointEvictionPolicy.TAIL_FIRST
        # A shared prefix gets one trip to the back of LRU per allocation.
        remaining = len(self._evict_first) + len(self.lru)
        while len(released) < num_blocks:
            queue = self._evict_first or self.lru
            key, _ = queue.popitem(last=False)
            first_pass = remaining > 0
            remaining -= 1
            node = self.nodes[key]
            shared = queue is self.lru and len(node.children) > 1
            # After trying the other leaves, tail-first may have to remove
            # a fully referenced leaf to reach its idle parent.
            if (first_pass and shared) or (
                (first_pass or not tail_first)
                and all(b.ref_cnt for b in chain.from_iterable(node.blocks))
            ):
                self.lru[key] = None
            else:
                released.extend(self._evict(key))
        return released

    def touch(self, key: BlockHash) -> None:
        """Refresh only the matched checkpoint."""
        if key in self.lru:
            self.lru.move_to_end(key)
        elif key in self._evict_first:
            self.lru[key] = self._evict_first.pop(key)

    @staticmethod
    def _retain_blocks(blocks: Iterable[KVCacheBlock]) -> None:
        """Retain blocks for a checkpoint without changing available capacity."""
        for block in blocks:
            # A block found by hash may already be on its pool's free queue.
            if block.prev_free_block is not None:
                pool = block.pool() if block.pool else None
                assert pool is not None
                pool.free_block_queue.remove(block)
            block.cache_ref_cnt += 1

    @staticmethod
    def _release_blocks(blocks: Iterable[KVCacheBlock]) -> list[KVCacheBlock]:
        """Drop checkpoint references and return blocks the pool can reclaim."""
        released = []
        for block in blocks:
            block.cache_ref_cnt -= 1
            # The pool already removed the hashes of copied or invalidated blocks.
            if block.cache_ref_cnt or block.ref_cnt or block.block_hash is None:
                continue
            released.append(block)
        return released

    def insert(
        self, prefix_hash: BlockHash, node: CheckpointNode, num_prompt_tokens: int
    ) -> None:
        self.nodes[prefix_hash] = node
        self.max_tokens = max(self.max_tokens, node.num_tokens)
        self._retain_blocks(chain.from_iterable(node.blocks))

        policy = self.eviction_policy
        decode = node.num_tokens > num_prompt_tokens
        if decode and policy is CheckpointEvictionPolicy.PREFER_RECENT_PROMPTS:
            self._evict_first[prefix_hash] = None
        else:
            self.lru[prefix_hash] = None
        if node.parent is None:
            return

        parent = self.nodes[node.parent]
        parent.children.add(prefix_hash)
        if policy is CheckpointEvictionPolicy.TAIL_FIRST:
            self.lru.pop(node.parent, None)
        elif decode and parent.num_tokens <= num_prompt_tokens:
            self.touch(node.parent)
        elif decode:
            self._deprioritize(node.parent)

    def add_draft_blocks(
        self, node: CheckpointNode, gid: int, blocks: list[KVCacheBlock]
    ) -> None:
        held = {b.block_hash for b in node.blocks[gid]}
        for block in blocks:
            if (
                block.block_hash is not None
                and not block.cache_ref_cnt
                and block.block_hash not in held
            ):
                node.blocks[gid].append(block)
                self._retain_blocks([block])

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
                self._release_blocks([src_block])
                self._retain_blocks([dst_block])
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
        # A parent and child can appear in either order.
        tail_first = self.eviction_policy is CheckpointEvictionPolicy.TAIL_FIRST
        pending_parents: set[BlockHash] = set()
        for key in islice(chain(self._evict_first, self.lru), limit):
            node = self.nodes[key]
            if len(node.children) > 1:
                # Shared history may survive several evictions.
                continue
            if node.children and key not in pending_parents:
                pending_parents.add(key)
                (child,) = node.children
                yield from self._iter_released_blocks(node, self.nodes[child])
                continue

            # A leaf can release history inherited from earlier victims.
            # In tail-first order its parent becomes the next victim.
            yield from chain.from_iterable(node.blocks)
            while node.parent is not None:
                if not tail_first and node.parent not in pending_parents:
                    # When this parent comes up, its child is already gone.
                    pending_parents.add(node.parent)
                    break
                node = self.nodes[node.parent]
                if len(node.children) > 1:
                    break
                yield from chain.from_iterable(node.blocks)

    def iter_best_effort_eviction_candidates(
        self, max_checkpoints: int, max_blocks: int
    ) -> Iterator[KVCacheBlock]:
        """Preview idle blocks for lazy offloading. Consume before mutation."""
        # Bound both the queue walk and the work on long prefixes.
        blocks = self._iter_queued_blocks(max_checkpoints)
        seen: set[int] = set()
        for block in islice(blocks, max_blocks):
            if not block.ref_cnt and block.block_id not in seen:
                seen.add(block.block_id)
                yield block

    def clear(self) -> None:
        self.nodes.clear()
        self.max_tokens = 0
        self.lru.clear()
        self._evict_first.clear()

    def invalidate(
        self, replacements: dict[int, KVCacheBlock | None]
    ) -> list[KVCacheBlock]:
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
                        self._release_blocks([block])
                        self._retain_blocks([replacement])
                    elif gid not in self.block_sizes:
                        # Losing optional draft KV leaves the target usable.
                        blocks.pop(offset)
                        self._release_blocks([block])
                    else:
                        lost = missing.setdefault(key, {})
                        size = self.block_sizes[gid]
                        index = cdiv(node.num_tokens, size) - len(blocks) + offset
                        if index < node.num_tokens // size:
                            lost[gid] = max(lost.get(gid, -1), index)

        # Remove children first to avoid copying history into invalid nodes.
        released: list[KVCacheBlock] = []
        for key in reversed(missing):
            self.lru.pop(key, None)
            self._evict_first.pop(key, None)
            released.extend(self._evict(key))
        return released

    def _evict(self, prefix_hash: BlockHash) -> list[KVCacheBlock]:
        node = self.nodes.pop(prefix_hash)
        if not self.nodes:
            self.max_tokens = 0
        if node.parent is not None:
            parent = self.nodes[node.parent]
            parent.children.remove(prefix_hash)
            parent.children.update(node.children)
            if (
                self.eviction_policy is CheckpointEvictionPolicy.TAIL_FIRST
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
                    self._retain_blocks(blocks)

        return self._release_blocks(self._iter_released_blocks(node, first_child))
