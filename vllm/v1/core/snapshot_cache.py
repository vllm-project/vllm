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
    from vllm.v1.core.block_pool import BlockPool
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
        block_pools: list[BlockPool],
    ) -> None:
        self.hash_block_size = hash_block_size
        self.block_pools = block_pools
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

    def evict(self, pool: SnapshotBlockPool, num_blocks: int) -> None:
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
            if defer_shared or all(
                b.ref_cnt or (first_pass and b.pool is not pool._weak_self)
                for b in chain.from_iterable(node.blocks)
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
        for pool, blocks in zip(self.block_pools, node.blocks):
            pool.retain_cache_blocks(blocks)

        decode = node.num_tokens > num_prompt_tokens
        if decode:
            self._evict_first[prefix_hash] = None
        else:
            self.lru[prefix_hash] = None

        if node.parent is None:
            return
        parent = self.nodes[node.parent]
        parent.children.add(prefix_hash)
        if decode and parent.num_tokens <= num_prompt_tokens:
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
                self.block_pools[gid].retain_cache_blocks((block,))

    def preview_evictions(self, limit: int) -> Iterator[KVCacheBlock]:
        """Preview lazy offload candidates without changing snapshot ownership."""
        shared = []
        successor: dict[BlockHash, BlockHash | None] = {}
        copies: dict[BlockHash, SnapshotNode] = {}
        for key in islice(chain(self._evict_first, self.lru), limit):
            node = self.nodes[key]
            # Shared prefixes normally get another pass through the LRU.
            if len(node.children) > 1:
                shared.append(key)
                continue

            # Skip children already evicted in this preview.
            child = next(iter(node.children), None)
            while child is not None and child in successor:
                child = successor[child]
            successor[key] = child

            if child is None:
                yield from chain.from_iterable(copies.pop(key, node).blocks)
            else:
                parent = copies.pop(key, None) or self._preview_node(node, limit)
                if child not in copies:
                    copies[child] = self._preview_node(self.nodes[child], limit)
                self._transfer_blocks(parent, copies[child])
                for gid in self.block_sizes:
                    yield from parent.blocks[gid]

        # A full drain eventually releases the shared prefixes as well.
        for key in islice(shared, max(0, limit - len(self.nodes))):
            yield from chain.from_iterable(copies.get(key, self.nodes[key]).blocks)

    def _preview_node(self, node: SnapshotNode, limit: int) -> SnapshotNode:
        groups = node.blocks.copy()
        for gid, blocks in enumerate(groups):
            if gid not in self.block_sizes:
                groups[gid] = blocks[:limit]
            elif len(blocks) > limit and any(
                g.manager_cls.requires_full_context and gid in g.group_ids
                for g in self.fixed_context_groups
            ):
                # Full attention releases a partial tail or the prefix in order.
                groups[gid] = blocks[:limit] + blocks[-1:]
            else:
                groups[gid] = blocks.copy()
        return SnapshotNode(node.parent, node.num_tokens, node.first_block, groups)

    def clear(self) -> None:
        for node in self.nodes.values():
            for pool, blocks in zip(self.block_pools, node.blocks):
                pool.release_cache_blocks(blocks)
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
                    self.block_pools[gid].release_cache_blocks(lost)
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
            if not node.children and parent.children:
                # The surviving continuations still share this prefix.
                self.touch(node.parent)

        groups = self.block_sizes if node.children else range(len(node.blocks))
        while node.children:
            child = self.nodes[node.children.pop()]
            child.parent = node.parent
            self._transfer_blocks(node, child)
        for gid in groups:
            self.block_pools[gid].release_cache_blocks(node.blocks[gid])

    def _transfer_blocks(self, parent: SnapshotNode, child: SnapshotNode) -> None:
        """The last child takes over the parent's references. Others need their own."""
        for gid, blocks in enumerate(parent.blocks):
            start, end = parent.inherited_range(
                gid, self.block_sizes.get(gid), child.first_block[gid]
            )
            if start == end:
                continue
            if parent.children:
                inherited = blocks[start:end]
                self.block_pools[gid].retain_cache_blocks(inherited)
            elif start == 0:
                # Avoid copying a growing prefix down a chain of evictions.
                inherited = blocks
                parent.blocks[gid] = blocks[end:]
                del blocks[end:]
            else:
                inherited = blocks[start:end]
                del blocks[start:end]
            inherited.extend(child.blocks[gid])
            child.blocks[gid] = inherited
