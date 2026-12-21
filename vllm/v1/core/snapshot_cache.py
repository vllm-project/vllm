# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from itertools import chain, islice
from typing import TYPE_CHECKING

from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock

if TYPE_CHECKING:
    from vllm.v1.core.snapshot_block_pool import SnapshotBlockPool
    from vllm.v1.kv_cache_interface import PrefixLookupGroup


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

    def inherited_range(
        self, gid: int, size: int | None, first_block: int
    ) -> tuple[int, int]:
        """Inherit all optional blocks, or the complete blocks still in context."""
        if size is None:
            return 0, len(self.blocks[gid])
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

        # Prefill can rebuild optional context if the next request needs it.
        self.optional_context_groups = [
            g for g in groups if g.manager_cls.can_refill_context
        ]
        self.fixed_context_groups = [
            g for g in groups if not g.manager_cls.can_refill_context
        ]
        self.has_fixed_window = any(
            not g.manager_cls.requires_full_context for g in self.fixed_context_groups
        )
        self.block_sizes = {
            i: g.block_size for g in self.fixed_context_groups for i in g.group_ids
        }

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
            # Fill the missing prefix backwards, leaving nulls before the window.
            offset = cdiv(node.num_tokens, size) - len(node.blocks[gid])
            blocks = [null_block] * offset
            blocks.extend(node.blocks[gid])
            ancestor = node
            while offset > first:
                assert ancestor.parent is not None
                ancestor = self.nodes[ancestor.parent]
                start, end = ancestor.inherited_range(gid, size, first)
                inherited = ancestor.blocks[gid][start:end]
                blocks[offset - len(inherited) : offset] = inherited
                offset -= len(inherited)
            blocks_by_group[gid] = blocks
        return node.num_tokens

    def finish_request(self, key: BlockHash) -> None:
        """Mark this prompt complete and keep the last two prompts in LRU order."""
        if not self.has_fixed_window:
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

    def evict_until_free(self, pool: SnapshotBlockPool, num_blocks: int) -> None:
        """Evict snapshots until the requesting pool can satisfy the allocation."""
        # A shared prefix gets one trip to the back of LRU per allocation.
        remaining = len(self._evict_first) + len(self.lru)
        while pool.free_block_queue.num_free_blocks < num_blocks:
            queue = self._evict_first or self.lru
            key, _ = queue.popitem(last=False)
            first_pass = remaining > 0
            remaining -= 1
            node = self.nodes[key]
            defer_shared = first_pass and queue is self.lru and len(node.children) > 1
            # After trying the other leaves, tail-first may have to remove
            # a fully referenced leaf to reach its idle parent.
            check_readers = first_pass or self.has_fixed_window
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
        for block in chain.from_iterable(node.blocks):
            block.retain_for_snapshot()

        decode = node.num_tokens > num_prompt_tokens
        if decode and self.has_fixed_window:
            self._evict_first[prefix_hash] = None
        else:
            self.lru[prefix_hash] = None

        if node.parent is None:
            return
        parent = self.nodes[node.parent]
        parent.children.add(prefix_hash)
        if not self.has_fixed_window:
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
                block.retain_for_snapshot()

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
        pending: set[BlockHash] = set()
        for queued in islice(chain(self._evict_first, self.lru), limit):
            inherited = []
            key: BlockHash | None = queued
            while key is not None:
                node = self.nodes[key]
                if len(node.children) > 1:
                    break

                # Tail-first immediately evicts each newly exposed parent.
                if not self.has_fixed_window:
                    yield from chain.from_iterable(node.blocks)
                elif node.children and key not in pending:
                    # A parent evicted first releases only blocks outside the window.
                    pending.add(key)
                    if key == queued:
                        (child,) = node.children
                        groups = self._released_groups(node, self.nodes[child])
                        yield from chain.from_iterable(groups)
                    break
                else:
                    inherited.append(node.blocks)
                key = node.parent

            # Eviction prepends inherited blocks within each group.
            for group in zip(*reversed(inherited)):
                yield from chain.from_iterable(group)

    def clear(self) -> None:
        for node in self.nodes.values():
            for block in chain.from_iterable(node.blocks):
                block.release_from_snapshot()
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
                elif lost := [b for b in blocks if b.block_hash is None]:
                    # The next request may refill the missing context.
                    for block in lost:
                        block.release_from_snapshot()
                    node.blocks[gid] = [b for b in blocks if b.block_hash is not None]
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
            if not self.has_fixed_window and not parent.children:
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
            first_child = first_child or child
            child.parent = node.parent
            for gid, blocks in enumerate(node.blocks):
                start, end = node.inherited_range(
                    gid, self.block_sizes.get(gid), child.first_block[gid]
                )
                # Avoid copying a growing prefix down a chain of evictions.
                if only_child and end - start == len(blocks):
                    blocks.extend(child.blocks[gid])
                    child.blocks[gid] = blocks
                    node.blocks[gid] = []
                    continue
                inherited = blocks[start:end]
                child.blocks[gid][:0] = inherited
                if child is not first_child:
                    for block in inherited:
                        block.retain_for_snapshot()

        for block in chain.from_iterable(self._released_groups(node, first_child)):
            block.release_from_snapshot()
