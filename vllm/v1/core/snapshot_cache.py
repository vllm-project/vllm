# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from itertools import chain, islice
from typing import TYPE_CHECKING

from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.snapshot_block_pool import SnapshotBlockPool
    from vllm.v1.kv_cache_interface import PrefixLookupGroup


@dataclass(slots=True, eq=False)
class SnapshotNode:
    key: BlockHash
    parent: SnapshotNode | None
    num_tokens: int
    # Each group needs blocks from first_block onwards. Only the suffix
    # beyond the parent's complete blocks is stored here.
    first_block: list[int]
    blocks: list[list[KVCacheBlock]]
    block_hashes: Sequence[BlockHash] = ()
    children: list[SnapshotNode] = field(default_factory=list)
    completed_prompt: bool = False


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
        self.root = SnapshotNode(
            BlockHash(b""), None, 0, [0 for _ in block_pools], [[] for _ in block_pools]
        )
        self.max_tokens = 0
        self._evict_first: OrderedDict[BlockHash, None] = OrderedDict()
        self.lru: OrderedDict[BlockHash, None] = OrderedDict()

        # Prefill can rebuild optional context if the next request needs it.
        self.optional_context_groups = [
            g for g in groups if g.manager_cls.can_refill_context
        ]
        self.optional_group_ids = {
            i for g in self.optional_context_groups for i in g.group_ids
        }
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
        hit_granularity: int,
    ) -> SnapshotNode:
        """Snapshots and max_length are multiples of hit_granularity."""
        hash_size = self.hash_block_size
        end = min(max_length, self.max_tokens)
        node, children = self.root, iter(self.root.children)
        while node.num_tokens < end:
            # Alternate with a backward search to bound the cost of many siblings.
            if exact := self.nodes.get(block_hashes[end // hash_size - 1]):
                return exact
            end -= hit_granularity
            if (child := next(children, None)) is None:
                break
            n = child.num_tokens
            if n <= end and block_hashes[n // hash_size - 1] == child.key:
                node, children = child, iter(child.children)
        return node

    def get_snapshot_blocks(
        self,
        node: SnapshotNode,
        blocks_by_group: list[list[KVCacheBlock]],
        null_block: KVCacheBlock,
    ) -> int:
        for gid, size in self.block_sizes.items():
            first = node.first_block[gid]
            # Fill the missing prefix backwards, leaving nulls before the window.
            offset = cdiv(node.num_tokens, size) - len(node.blocks[gid])
            blocks = [null_block] * offset
            blocks.extend(node.blocks[gid])
            ancestor = node
            while offset > first:
                ancestor = ancestor.parent
                assert ancestor is not None
                inherited = self._inherited_blocks(ancestor, node, gid)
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
            node = node.parent
            if node is None or not node.completed_prompt:
                return
        if len(node.children) <= 2:
            self._deprioritize(node.key)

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

    def insert(self, node: SnapshotNode, num_prompt_tokens: int) -> None:
        self.nodes[node.key] = node
        self.max_tokens = max(self.max_tokens, node.num_tokens)
        # A snapshot holds one reference to each block it stores.
        for pool, blocks in zip(self.block_pools, node.blocks):
            pool.retain_cache_blocks(blocks)

        # A -> B becomes A -> X -> B.
        parent = node.parent
        assert parent is not None
        end = node.num_tokens // self.hash_block_size
        for child in tuple(parent.children):
            if (
                child.num_tokens > node.num_tokens
                and child.block_hashes[end - 1] == node.key
            ):
                self._reparent(child, node)
                self._drop_inherited_blocks(node, child)
        parent.children.append(node)

        decode = node.num_tokens > num_prompt_tokens
        queue = self._evict_first if decode else self.lru
        queue[node.key] = None
        if decode and parent.num_tokens <= num_prompt_tokens:
            self.touch(parent.key)
        elif decode:
            self._deprioritize(parent.key)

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
        copies: dict[SnapshotNode, SnapshotNode] = {}

        def copy(node: SnapshotNode) -> SnapshotNode:
            if node not in copies:
                blocks = [group.copy() for group in node.blocks]
                copies[node] = replace(node, blocks=blocks, children=[])
            return copies[node]

        shared = []
        successor: dict[SnapshotNode, SnapshotNode | None] = {}
        for key in islice(chain(self._evict_first, self.lru), limit):
            node = self.nodes[key]
            # Shared prefixes normally get another pass through the LRU.
            if len(node.children) > 1:
                shared.append(node)
                continue

            # Skip children already evicted in this preview.
            child = next(iter(node.children), None)
            while child in successor:
                child = successor[child]
            successor[node] = child
            if child is not None:
                self._take_inherited_blocks(copy(node), copy(child))
            yield from chain.from_iterable(copy(node).blocks)

        # A full drain eventually releases the shared prefixes as well.
        for node in islice(shared, max(0, limit - len(self.nodes))):
            yield from chain.from_iterable(copy(node).blocks)

    def clear(self) -> None:
        for node in self.nodes.values():
            for pool, blocks in zip(self.block_pools, node.blocks):
                pool.release_cache_blocks(blocks)
        self.nodes.clear()
        self.root.children.clear()
        self.max_tokens = 0
        self.lru.clear()
        self._evict_first.clear()

    def invalidate(self) -> None:
        """Drop snapshots that lost a required block, directly or by inheritance."""
        # An invalidated block has lost its hash. IDs are local to each pool.
        # Visit parents first. Eviction transfers only the blocks a child needs,
        # so we check inherited blocks when we reach that child.
        for key in sorted(self.nodes, key=lambda k: self.nodes[k].num_tokens):
            node = self.nodes[key]
            invalid = False
            for gid, blocks in enumerate(node.blocks):
                if gid not in self.optional_group_ids:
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
        parent = node.parent
        assert parent is not None
        parent.children.remove(node)
        if not node.children and parent.children:
            # The surviving continuations still share this prefix.
            self.touch(parent.key)

        # A -> X -> B becomes A -> B.
        for child in tuple(node.children):
            self._reparent(child, parent)
            self._take_inherited_blocks(node, child)
        for pool, blocks in zip(self.block_pools, node.blocks):
            pool.release_cache_blocks(blocks)

    def _reparent(self, node: SnapshotNode, parent: SnapshotNode) -> None:
        """A -> B becomes X -> B, where B is the node and X the new parent."""
        assert node.parent is not None
        node.parent.children.remove(node)
        node.parent = parent
        parent.children.append(node)

    def _inherited_blocks(
        self, ancestor: SnapshotNode, node: SnapshotNode, gid: int, take: bool = False
    ) -> list[KVCacheBlock]:
        """Blocks the node inherits, optionally taking them from the ancestor."""
        blocks, size = ancestor.blocks[gid], self.block_sizes[gid]
        offset = cdiv(ancestor.num_tokens, size) - len(blocks)
        start = max(0, node.first_block[gid] - offset)
        # A partial last block can't be inherited.
        end = ancestor.num_tokens // size - offset
        inherited = blocks[start:end]
        if take:
            del blocks[start:end]
        return inherited

    def _drop_inherited_blocks(self, parent: SnapshotNode, child: SnapshotNode) -> None:
        """The parent now stores the blocks they share, so the child no longer does."""
        for gid in self.block_sizes:
            inherited = self._inherited_blocks(parent, child, gid)
            del child.blocks[gid][: len(inherited)]
            self.block_pools[gid].release_cache_blocks(inherited)

    def _take_inherited_blocks(self, parent: SnapshotNode, child: SnapshotNode) -> None:
        """The last child takes over the parent's references. Others need their own."""
        last = not parent.children
        for gid, pool in enumerate(self.block_pools):
            if not parent.blocks[gid]:
                continue
            if gid in self.optional_group_ids:
                # These all move, even those before the child's window.
                inherited = parent.blocks[gid]
                if last:
                    parent.blocks[gid] = []
            else:
                inherited = self._inherited_blocks(parent, child, gid, take=last)
            if not last:
                pool.retain_cache_blocks(inherited)
            child.blocks[gid] = inherited + child.blocks[gid]
