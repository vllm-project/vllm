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
        # Each block id's cache key in KV cache group 0, built once.
        self._cache_key: list[BlockHashWithGroupId | None] = []
        self._refs: list[int] = []
        self._free: list[int] = []
        # request_id -> (tree id, path of block ids, request).
        self._held: dict[str, tuple[int, list[int], Request]] = {}
        self._next_id = 0

    def sync(self, requests: Sequence[Request]) -> list[str]:
        """Make the tree hold exactly `requests`. Returns the ids of held
        requests that left it."""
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
                path = [self._intern(h) for h in request.block_hashes]
                tree_id = self._next_id
                self._next_id += 1
                self.tree.insert(tree_id, path)
                held[request.request_id] = (tree_id, path, request)
        return gone

    def cached_blocks(self, block_pool: BlockPool) -> dict[int, int]:
        """Each held request's leading cached blocks, by tree id, from one walk
        of the tree against the cache of KV cache group 0."""
        get_one_block = block_pool.cached_block_hash_to_block.get_one_block
        cache_key = self._cache_key

        def step(cursor: None, edge: list[int]) -> tuple[int, None]:
            matched = 0
            for block_id in edge:
                if get_one_block(cache_key[block_id]) is None:  # type: ignore[arg-type]
                    break
                matched += 1
            return matched, None

        return self.tree.compute_main_hits_stepwise(step, None)

    def tree_id(self, request: Request) -> int:
        return self._held[request.request_id][0]

    def path_len(self, request: Request) -> int:
        return len(self._held[request.request_id][1])

    def _intern(self, block_hash: BlockHash) -> int:
        block_id = self._block_id.get(block_hash)
        if block_id is None:
            if self._free:
                block_id = self._free.pop()
                self._block_hash[block_id] = block_hash
                self._cache_key[block_id] = make_block_hash_with_group_id(block_hash, 0)
                self._refs[block_id] = 0
            else:
                block_id = len(self._block_hash)
                self._block_hash.append(block_hash)
                self._cache_key.append(make_block_hash_with_group_id(block_hash, 0))
                self._refs.append(0)
            self._block_id[block_hash] = block_id
        self._refs[block_id] += 1
        return block_id

    def _release(self, path: list[int]) -> None:
        for block_id in path:
            self._refs[block_id] -= 1
            if not self._refs[block_id]:
                block_hash = self._block_hash[block_id]
                assert block_hash is not None
                del self._block_id[block_hash]
                self._block_hash[block_id] = None
                self._cache_key[block_id] = None
                self._free.append(block_id)
