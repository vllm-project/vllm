# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The waiting queue as a radix tree of block hashes, for the PEEK policies.

Backed by the optional `peek-kv` package (`pip install vllm[peek]`). Each
waiting request is a path of its prompt's block hashes, so requests that share
a prefix share a path, and one walk of the tree against the prefix cache checks
each shared block once instead of once per request. Block hashes already cover
everything that keys the cache (multimodal inputs, LoRA, cache salt), so the
tree's shared prefixes are exactly the cache's.
Reference: PEEK (Xie et al., 2026), https://arxiv.org/abs/2607.02525
"""

from collections.abc import Callable, Iterable, Sequence
from typing import Any

from vllm.distributed.kv_events import (
    MEDIUM_CPU,
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    ExternalBlockHash,
    KVCacheEvent,
)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    hash_block_tokens,
    make_block_hash_with_group_id,
)
from vllm.v1.request import Request

try:
    from peek_kv._core import PendingTree as _PendingTree
except ImportError:  # pragma: no cover - peek-kv is an optional extra
    _PendingTree = None


class PendingTree:
    """Waiting requests' block hashes as a radix tree, synced by diffing.

    Diffing membership covers every way a request joins or leaves the waiting
    queue (arrival, admission, abort, preemption) without hooking any of them.
    """

    def __init__(self, policy: str) -> None:
        if _PendingTree is None:
            raise ImportError(
                f"--scheduling-policy {policy} requires the 'peek-kv' package; "
                "install it with `pip install vllm[peek]`."
            )
        self.tree = _PendingTree()
        # The tree's tokens are 32-bit ids: each held block hash is interned
        # with a reference count, and freed ids are reused.
        self._block_id: dict[BlockHash, int] = {}
        self._block_hash: list[BlockHash | None] = []
        # Each block id's cache key in KV cache group 0, built when the walk
        # first reaches the block (most blocks of a long, uncached prompt never
        # are), then kept.
        self._cache_key: list[BlockHashWithGroupId | None] = []
        self._refs: list[int] = []
        self._free: list[int] = []
        # request_id -> (tree id, path of block ids, request).
        self._held: dict[str, tuple[int, list[int], Request]] = {}
        # tree id -> path of block ids.
        self._path_of: dict[int, list[int]] = {}
        self._next_id = 0

    def sync(self, requests: Sequence[Request]) -> None:
        """Make the tree hold exactly `requests`."""
        held = self._held
        # Keyed by object too, so a request id reused since the last sync does
        # not keep the old prompt.
        current = {r.request_id: r for r in requests}
        gone = [rid for rid, (_, _, r) in held.items() if current.get(rid) is not r]
        for request_id in gone:
            tree_id, path, _ = held.pop(request_id)
            del self._path_of[tree_id]
            self.tree.discard(tree_id)
            self._release(path)
        for request in requests:
            if request.request_id not in held:
                path = self._intern(request.block_hashes)
                tree_id = self._next_id
                self._next_id += 1
                self.tree.insert(tree_id, path)
                held[request.request_id] = (tree_id, path, request)
                self._path_of[tree_id] = path

    def cached_blocks(self, block_pool: BlockPool) -> dict[int, int]:
        """Each held request's leading cached blocks, by tree id, from one walk
        of the tree against the cache of KV cache group 0."""
        get_one_block = block_pool.cached_block_hash_to_block.get_one_block
        block_hash = self._block_hash
        cache_key = self._cache_key

        def step(cursor: None, edge: list[int]) -> tuple[int, None]:
            matched = 0
            for block_id in edge:
                key = cache_key[block_id]
                if key is None:
                    key = cache_key[block_id] = make_block_hash_with_group_id(
                        block_hash[block_id],  # type: ignore[arg-type]
                        0,
                    )
                if get_one_block(key) is None:
                    break
                matched += 1
            return matched, None

        return self.tree.compute_main_hits_stepwise(step, None)

    def tier_blocks(self, mirror: "TierMirror") -> dict[int, int]:
        """Each held request's leading blocks on a connector tier, by tree id,
        from one walk of the tree against `mirror`."""
        hits = self.tree.compute_main_hits_stepwise(mirror.step(self._block_hash), 0)
        cb = mirror.chunk_blocks
        block_hash = self._block_hash
        for tree_id, hit in hits.items():
            if hit % cb:
                # The walk passed every full chunk end below `hit`; past the
                # last of them, the prefix reaches only as far as an unfull
                # chunk ends.
                path = self._path_of[tree_id]
                floor = hit - hit % cb
                while hit > floor and not mirror.held(
                    block_hash[path[hit - 1]]  # type: ignore[arg-type]
                ):
                    hit -= 1
                hits[tree_id] = hit
        return hits

    def tree_id(self, request: Request) -> int:
        return self._held[request.request_id][0]

    def _intern(self, block_hashes: list[BlockHash]) -> list[int]:
        """Block ids for a prompt's block hashes, each with one more reference."""
        block_id_of = self._block_id
        refs = self._refs
        path: list[int] = []
        for i, block_hash in enumerate(block_hashes):
            block_id = block_id_of.get(block_hash)
            if block_id is None:
                # Hashes chain, so once a block is new to the tree every later
                # block of the prompt is too: allocate the rest in bulk.
                path += self._allocate(block_hashes[i:])
                break
            refs[block_id] += 1
            path.append(block_id)
        return path

    def _allocate(self, block_hashes: list[BlockHash]) -> list[int]:
        """New block ids, one reference each, reusing freed ids first."""
        free = self._free
        num_reused = min(len(block_hashes), len(free))
        block_ids = free[len(free) - num_reused :]
        del free[len(free) - num_reused :]
        for block_id, block_hash in zip(block_ids, block_hashes):
            self._block_hash[block_id] = block_hash
            self._refs[block_id] = 1
        rest = block_hashes[num_reused:]
        first = len(self._block_hash)
        self._block_hash += rest
        self._cache_key += [None] * len(rest)
        self._refs += [1] * len(rest)
        block_ids += range(first, first + len(rest))
        self._block_id.update(zip(block_hashes, block_ids))
        return block_ids

    def _release(self, path: list[int]) -> None:
        refs = self._refs
        # A block's requests include all of its successors', so references
        # never rise along a path and the blocks this frees are its tail.
        end = len(path)
        while end and refs[path[end - 1]] == 1:
            end -= 1
        for block_id in path[:end]:
            refs[block_id] -= 1
        block_hash = self._block_hash
        cache_key = self._cache_key
        block_id_of = self._block_id
        for block_id in path[end:]:
            del block_id_of[block_hash[block_id]]  # type: ignore[arg-type]
            block_hash[block_id] = None
            cache_key[block_id] = None
            refs[block_id] = 0
        self._free += path[end:]


class TierMirror:
    """Which prefixes a KV connector holds on its lower tiers (for example
    LMCache's CPU tier), mirrored from the connector's KV events.

    A connector that publishes `BlockStored` / `BlockRemoved` events for its
    own medium (LMCache's `LMCacheMPConnector` does, for its CPU tier, with
    `enable_kv_cache_events`) reports each stored chunk's tokens and parent.
    Chaining vLLM's own block hashes over those tokens gives the vLLM block
    hash at each chunk's end, so whether a waiting request's prefix is on the
    tier is a lookup of its own block hashes, with no call to the connector.
    A request's tier hit is its prefix up to the last chunk end held on the
    tier, stopping at the first full chunk that is not: the prefix the
    connector's lookup would load. Data the connector must first fetch from a
    further tier (disk, remote) counts once it has reached the mirrored tier,
    as it does when the connector serves it. Only the CPU medium counts: a
    hit on a slower tier is not as cheap as a GPU hit.
    """

    def __init__(self, block_size: int, hash_fn: Callable[[Any], bytes]) -> None:
        self.block_size = block_size
        self.hash_fn = hash_fn
        # A chunk's vLLM block hash at its end and how many stores hold it
        # (several connector servers can each announce the same chunk), by
        # the connector's chunk hash.
        self._end: dict[ExternalBlockHash, tuple[BlockHash, int]] = {}
        # Chunk ends held on the tier, with how many chunks end there.
        self._held: dict[BlockHash, int] = {}
        # vLLM blocks per full chunk; a request's prefix stops at the first of
        # these boundaries that is not held.
        self.chunk_blocks = 0

    def __bool__(self) -> bool:
        return bool(self._held)

    def apply(self, events: Iterable[KVCacheEvent]) -> None:
        """Apply a connector's KV events in order; events for the GPU prefix
        cache (no medium, or "GPU") are not the tier's and are skipped."""
        for event in events:
            if isinstance(event, AllBlocksCleared):
                self._end.clear()
                self._held.clear()
            elif getattr(event, "medium", None) != MEDIUM_CPU:
                continue
            elif isinstance(event, BlockStored):
                self._store(event)
            elif isinstance(event, BlockRemoved):
                for chunk_hash in event.block_hashes:
                    entry = self._end.get(chunk_hash)
                    if entry is None:
                        continue
                    end, stores = entry
                    if stores > 1:
                        self._end[chunk_hash] = (end, stores - 1)
                    else:
                        del self._end[chunk_hash]
                        self._unhold(end)

    def _store(self, event: BlockStored) -> None:
        size = event.block_size
        bs = self.block_size
        # Chunks keyed by extra inputs (LoRA, multimodal, cache salt) are not
        # hashed here, so their prefixes never match a request's hashes.
        if size % bs or event.lora_name is not None or event.lora_id is not None:
            return
        if any(getattr(event, "extra_keys", None) or ()):
            return
        # Chunk ends must fall on one grid for a prefix to stop at the first
        # missing one; chunks of another size are not mirrored.
        if self.chunk_blocks and size != self.chunk_blocks * bs:
            return
        self.chunk_blocks = size // bs
        parent = event.parent_block_hash
        parent_entry = None if parent is None else self._end.get(parent)
        end = None if parent_entry is None else parent_entry[0]
        if parent is not None and end is None:
            # The parent chunk is not on the tier (evicted, or stored before
            # the mirror attached), so no prefix reaches this chunk.
            return
        tokens = event.token_ids
        for i, chunk_hash in enumerate(event.block_hashes):
            chunk = tokens[i * size : (i + 1) * size]
            full = len(chunk) - len(chunk) % bs
            for j in range(0, full, bs):
                end = hash_block_tokens(self.hash_fn, end, chunk[j : j + bs])
            if not full:
                return
            old = self._end.get(chunk_hash)
            if old is not None and old[0] == end:
                self._end[chunk_hash] = (end, old[1] + 1)
            else:
                if old is not None:
                    self._unhold(old[0])
                self._end[chunk_hash] = (end, 1)
                self._held[end] = self._held.get(end, 0) + 1
            if len(chunk) < size:
                return  # an unfull chunk ends its prefix

    def _unhold(self, end: BlockHash) -> None:
        count = self._held[end] - 1
        if count:
            self._held[end] = count
        else:
            del self._held[end]

    def held(self, block_hash: BlockHash) -> bool:
        return block_hash in self._held

    def hit_blocks(self, block_hashes: Sequence[BlockHash]) -> int:
        """A request's leading blocks held on the tier."""
        if not self._held:
            return 0
        held = self._held
        cb = self.chunk_blocks
        hit = 0
        for i, block_hash in enumerate(block_hashes):
            if block_hash in held:
                hit = i + 1
            elif (i + 1) % cb == 0:
                break
        return hit

    def step(
        self, block_hash: list[BlockHash | None]
    ) -> Callable[[int, list[int]], tuple[int, int]]:
        """A step for `PendingTree.tier_blocks`' walk: the cursor is the
        depth, and an edge matches up to the first full chunk end not held.
        The walk's depth then over-counts a prefix that ends between chunk
        ends; `tier_blocks` rounds it back to the last end held."""
        held = self._held
        cb = self.chunk_blocks

        def step(depth: int, edge: list[int]) -> tuple[int, int]:
            first = cb - depth % cb  # edge offset of the next chunk end, 1-based
            for k in range(first - 1, len(edge), cb):
                if block_hash[edge[k]] not in held:
                    return k, depth + k
            return len(edge), depth + len(edge)

        return step
