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
from vllm.v1.core.prefix_cache_lookup import find_cached_suffix
from vllm.v1.core.single_type_kv_cache_manager import MambaManager

if TYPE_CHECKING:
    from vllm.v1.core.snapshot_block_pool import SnapshotBlockPool
    from vllm.v1.kv_cache_interface import PrefixLookupGroup
    from vllm.v1.request import Request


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
    # Consecutive completed prompts up to this one, 0 if this is not one.
    num_prompts: int = 0
    # Attention KV without recurrent state, for a connector to complete.
    kv_only: bool = False


class SnapshotCache:
    """Index resumable prefixes and evict their blocks together."""

    def __init__(
        self,
        hash_block_size: int,
        hit_granularity: int,
        groups: Sequence[PrefixLookupGroup],
        block_pools: list[SnapshotBlockPool],
    ) -> None:
        self.hash_block_size = hash_block_size
        # Snapshots end at multiples of this many tokens.
        self.hit_granularity = hit_granularity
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
        self.fixed_context_groups = [
            g for g in groups if not g.manager_cls.can_refill_context
        ]
        self.block_sizes = {i: g.block_size for g in groups for i in g.group_ids}
        full = (g.group_ids for g in groups if g.manager_cls.requires_full_context)
        self.full_context_ids = set(chain.from_iterable(full))

    def find_snapshot(
        self,
        block_hashes: Sequence[BlockHash],
        max_length: int,
        include_kv_only: bool = False,
    ) -> SnapshotNode:
        """Find the longest snapshot within max_length, a hit_granularity multiple."""
        end = min(max_length, self.max_tokens)
        node, children = self.root, iter(self.root.children)
        while node.num_tokens < end:
            # Alternate with a backward search to bound the cost of many siblings.
            if exact := self.nodes.get(block_hashes[end // self.hash_block_size - 1]):
                node = exact
                break
            end -= self.hit_granularity
            if (child := next(children, None)) is None:
                break
            n = child.num_tokens
            if n <= end and block_hashes[n // self.hash_block_size - 1] == child.key:
                node, children = child, iter(child.children)
        while node.kv_only and not include_kv_only:
            assert node.parent is not None
            node = node.parent
        return node

    def get_snapshot_blocks(
        self,
        node: SnapshotNode,
        blocks_by_group: list[list[KVCacheBlock]],
        null_block: KVCacheBlock,
    ) -> int:
        for gid in chain.from_iterable(g.group_ids for g in self.fixed_context_groups):
            size = self.block_sizes[gid]
            first = node.first_block[gid]
            # Fill the missing prefix backwards, leaving nulls before the window.
            offset = cdiv(node.num_tokens, size) - len(node.blocks[gid])
            blocks = [null_block] * offset
            blocks.extend(node.blocks[gid])
            ancestor = node
            while offset > first:
                ancestor = ancestor.parent
                assert ancestor is not None
                inherited = self._inherited_slice(ancestor, node, gid)
                ancestor_blocks = ancestor.blocks[gid][inherited]
                blocks[offset - len(ancestor_blocks) : offset] = ancestor_blocks
                offset -= len(ancestor_blocks)
            blocks_by_group[gid] = blocks
        return node.num_tokens

    def finish_request(self, key: BlockHash) -> None:
        """Mark this prompt complete and evict prompts it supersedes first."""
        node = self.nodes.get(key)
        if node is None or node.num_prompts:
            return
        # Intermediate prefill chunks and decode snapshots break the chain.
        previous = node.parent
        assert previous is not None
        node.num_prompts = previous.num_prompts + 1
        if not previous.num_prompts:
            return

        # For consecutive prompts A → B → C, evict A first.
        oldest = previous.parent
        if oldest and oldest.num_prompts and len(oldest.children) == 1:
            self._deprioritize(oldest.key)
        # B only helps if C's last message is rewritten.
        if (
            node.num_prompts >= 3
            and len(previous.children) == 1
            and self._is_large(previous, node)
        ):
            self._deprioritize(previous.key)

    def _is_large(self, node: SnapshotNode, child: SnapshotNode) -> bool:
        """Whether evicting a snapshot frees much next to what a rewrite recomputes.

        The threshold, one block per 16 full attention blocks, is a heuristic.
        """
        full = sum(
            node.num_tokens // self.block_sizes[i] for i in self.full_context_ids
        )
        freed = sum(
            min(child.first_block[i], cdiv(node.num_tokens, size)) - node.first_block[i]
            for i, size in self.block_sizes.items()
        )
        return 16 * freed >= full

    def _deprioritize(self, key: BlockHash) -> None:
        if key in self.lru:
            self._evict_first[key] = self.lru.pop(key)

    def evict(self, pool: SnapshotBlockPool, num_blocks: int) -> None:
        """Evict snapshots until the requesting pool can satisfy the allocation."""
        group_ids = {gid for gid, p in enumerate(self.block_pools) if p == pool}
        # Children inherit full-context blocks, so a parent only releases the others.
        parent_ids = group_ids - self.full_context_ids
        while pool.free_block_queue.num_free_blocks < num_blocks:
            for key in chain(self._evict_first, self.lru):
                node = self.nodes[key]
                gids = parent_ids if node.children else group_ids
                # A block is freed if this snapshot holds the only reference to it.
                # Others reference contiguous blocks, so check both ends.
                ends = ((b[0], b[-1]) for gid in gids if (b := node.blocks[gid]))
                frees_block = any(
                    b.total_ref_cnt == 1 for b in chain.from_iterable(ends)
                )
                # Evict shared prefixes last.
                if frees_block and len(node.children) <= 1:
                    break
            else:
                # Overlapping snapshots may only free a block together.
                key = next(iter(self._evict_first or self.lru))
            self.remove(key)

    @property
    def max_eviction_blocks(self) -> int:
        """Blocks of the longest prefix in one full attention group."""
        sizes = (self.block_sizes[gid] for gid in self.full_context_ids)
        return max((cdiv(self.max_tokens, size) for size in sizes), default=0)

    def touch(self, key: BlockHash) -> None:
        """Refresh only the matched snapshot."""
        if key in self.lru:
            self.lru.move_to_end(key)
        elif key in self._evict_first:
            self.lru[key] = self._evict_first.pop(key)

    def insert(self, request: Request, pos: int, kv_only: bool = False) -> None:
        """Index the prefix ending at `pos` if its blocks are cached."""
        idx = pos // self.hash_block_size - 1
        key = request.block_hashes[idx]
        saved = self.nodes.get(key)
        if kv_only and saved is not None and not saved.kv_only:
            # Replacing a complete snapshot would drop its recurrent state.
            kv_only = False
            self.touch(key)
        same_kind = saved is not None and saved.kv_only == kv_only
        if same_kind and not self.optional_context_groups:
            return

        # Collect the blocks beyond the longest prefix we already store.
        parent = self.find_snapshot(
            request.block_hashes, pos - self.hit_granularity, include_kv_only=True
        )
        first_block = [0] * len(self.block_pools)
        blocks: list[list[KVCacheBlock]] = [[] for _ in self.block_pools]
        for group in (*self.fixed_context_groups, *self.optional_context_groups):
            first, end = group.get_required_context_block_range(pos, pos)
            if kv_only and issubclass(group.manager_cls, MambaManager):
                first = end
            # Only complete blocks can be inherited from the parent.
            start = max(first, parent.num_tokens // group.block_size)
            pool = self.block_pools[group.group_ids[0]]
            cached = find_cached_suffix(group, pool, request.block_hashes, start, pos)
            if len(cached) < end - start:
                if not group.manager_cls.can_refill_context:
                    return
                # Start the window after the gap.
                first = end - len(cached)
            for i, gid in enumerate(group.group_ids):
                first_block[gid] = max(first, parent.first_block[gid])
                blocks[gid] = [matches[i] for matches in cached]
        # Chunked local attention needs no blocks at a chunk boundary.
        if not any(blocks):
            return

        node = SnapshotNode(
            key, parent, pos, first_block, blocks, request.block_hashes, kv_only=kv_only
        )
        if saved is not None:
            # Replace a saved snapshot only to fill in its draft window.
            if same_kind and sum(first_block) >= sum(saved.first_block):
                return
            node.num_prompts = saved.num_prompts
            self.remove(key)
        self.nodes[key] = node
        self.max_tokens = max(self.max_tokens, pos)
        # A snapshot holds one reference to each block it stores.
        for pool, group_blocks in zip(self.block_pools, blocks):
            pool.retain_cache_blocks(group_blocks)

        # A -> B becomes A -> X -> B.
        for child in tuple(parent.children):
            if child.num_tokens > pos and child.block_hashes[idx] == key:
                self._reparent(child, node)
                self._drop_inherited_blocks(node, child)
        parent.children.append(node)

        if parent.kv_only and len(parent.children) == 1:
            # The new snapshot holds the same KV.
            self.remove(parent.key)
            parent = node.parent or self.root

        self.lru[key] = None
        if pos > request.num_prompt_tokens and not kv_only:
            # Keep the prompt and the latest decode snapshot; evict earlier ones first.
            if parent.num_tokens <= request.num_prompt_tokens:
                self.touch(parent.key)
            else:
                self._deprioritize(parent.key)

    def preview_evictions(self, limit: int) -> Iterator[KVCacheBlock]:
        """Preview lazy offload candidates without changing snapshot ownership."""
        # Snapshots extended with the window and state blocks they would inherit.
        extended: dict[SnapshotNode, SnapshotNode] = {}
        # Full-context blocks they would inherit, in chunks to avoid long copies.
        prefixes: dict[SnapshotNode, list[list[KVCacheBlock]]] = {}
        shared = []
        successor: dict[SnapshotNode, SnapshotNode | None] = {}
        for key in islice(chain(self._evict_first, self.lru), limit):
            node = self.nodes[key]
            # Shared prefixes are normally evicted last.
            if len(node.children) > 1:
                shared.append(node)
                continue

            # Skip children already evicted in this preview.
            child = next(iter(node.children), None)
            while child in successor:
                child = successor[child]
            successor[node] = child
            prefix = prefixes.pop(node, [])
            node = extended.get(node, node)
            if child is None:
                yield from chain.from_iterable(chain(prefix, node.blocks))
                continue

            blocks = extended.get(child, child).blocks.copy()
            for gid in self.block_sizes:
                inherited = self._inherited_slice(node, child, gid)
                if gid in self.full_context_ids:
                    prefix.append(node.blocks[gid][inherited])
                else:
                    blocks[gid] = node.blocks[gid][inherited] + blocks[gid]
                yield from node.blocks[gid][: inherited.start]
                yield from node.blocks[gid][inherited.stop :]
            extended[child] = replace(child, blocks=blocks)
            prefix += prefixes.get(child, [])
            prefixes[child] = prefix

        # A full drain eventually releases the shared prefixes as well.
        for node in islice(shared, max(0, limit - len(self.nodes))):
            blocks = extended.get(node, node).blocks
            yield from chain.from_iterable(chain(prefixes.get(node, []), blocks))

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
            assert node.parent is not None
            for group in self.optional_context_groups:
                for gid in group.group_ids:
                    # Start the window after the last lost block.
                    blocks, first = node.blocks[gid], node.first_block[gid]
                    while any(b.block_hash is None for b in blocks):
                        self.block_pools[gid].release_cache_blocks((blocks.pop(0),))
                        first = node.num_tokens // group.block_size - len(blocks)
                    node.first_block[gid] = max(first, node.parent.first_block[gid])
            if any(b.block_hash is None for b in chain.from_iterable(node.blocks)):
                self.remove(key)

    def remove(self, key: BlockHash) -> None:
        self.lru.pop(key, None)
        self._evict_first.pop(key, None)
        node = self.nodes.pop(key)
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
            # Invalidation can drop blocks from the start of a draft window.
            child.first_block = list(map(max, child.first_block, node.first_block))
            for gid in self.block_sizes:
                inherited = self._inherited_slice(node, child, gid)
                blocks = node.blocks[gid][inherited]
                child.blocks[gid] = blocks + child.blocks[gid]
                # The last child takes over the references. Others need their own.
                if node.children:
                    self.block_pools[gid].retain_cache_blocks(blocks)
                else:
                    del node.blocks[gid][inherited]
        for pool, blocks in zip(self.block_pools, node.blocks):
            pool.release_cache_blocks(blocks)

    def _reparent(self, node: SnapshotNode, parent: SnapshotNode) -> None:
        """A -> B becomes X -> B, where B is the node and X the new parent."""
        assert node.parent is not None
        node.parent.children.remove(node)
        node.parent = parent
        parent.children.append(node)

    def _inherited_slice(
        self, ancestor: SnapshotNode, node: SnapshotNode, gid: int
    ) -> slice:
        """Which of the ancestor's stored blocks the node inherits."""
        size = self.block_sizes[gid]
        offset = cdiv(ancestor.num_tokens, size) - len(ancestor.blocks[gid])
        start = max(0, node.first_block[gid] - offset)
        # A partial last block can't be inherited.
        end = max(start, ancestor.num_tokens // size - offset)
        return slice(start, end)

    def _drop_inherited_blocks(self, parent: SnapshotNode, child: SnapshotNode) -> None:
        """The parent now stores the blocks they share, so the child no longer does."""
        for gid in self.block_sizes:
            inherited = self._inherited_slice(parent, child, gid)
            blocks = parent.blocks[gid][inherited]
            del child.blocks[gid][: len(blocks)]
            self.block_pools[gid].release_cache_blocks(blocks)
