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

from collections.abc import Sequence

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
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
            self.tree.discard(tree_id)
            self._release(path)
        for request in requests:
            if request.request_id not in held:
                path = self._intern(request.block_hashes)
                tree_id = self._next_id
                self._next_id += 1
                self.tree.insert(tree_id, path)
                held[request.request_id] = (tree_id, path, request)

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
