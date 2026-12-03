# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Drop from the GPU prefix cache what a session's next prompt rewrote."""

from collections import OrderedDict
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

from vllm.utils.gc_utils import gc_untrack

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import BlockHash, BlockHashWithGroupId
    from vllm.v1.request import Request

# Read on every call so a dev-mode `collective_rpc` can switch it at runtime
# (see `Worker.set_dead_branch_eviction`).
ENABLED = True

# Sessions remembered at once; the oldest is forgotten first.
MAX_FAMILIES = 4096


class _Finished(NamedTuple):
    """The cached blocks of a session's last finished request of one family.

    Holds only ints, bytes and None, in containers hidden from the cyclic GC
    (`gc_untrack`): up to `MAX_FAMILIES` long-lived families would otherwise
    add their blocks to every full collection.
    """

    block_hashes: list["BlockHash"]
    # Per KV cache group: (position in the group's block list, block id, its
    # hash and the prompt tokens a partial block's hash covers, when the
    # request finished).
    groups: list[list[tuple[int, int, "BlockHashWithGroupId", int | None]]]


def _untracked_finished(
    block_hashes: list["BlockHash"],
    groups: list[list[tuple[int, int, "BlockHashWithGroupId", int | None]]],
) -> _Finished:
    for group in groups:
        gc_untrack(group)
    return gc_untrack(_Finished(gc_untrack(block_hashes), gc_untrack(groups)))


def common_prefix(a: Sequence[Any], b: Sequence[Any]) -> int:
    """Number of leading block hashes `a` and `b` share.

    A block hash covers every token before it, so equal hashes at `i` mean
    equal hashes at every index below `i`; binary search finds the boundary.
    """
    low, high = 0, min(len(a), len(b))
    while low < high:
        mid = (low + high + 1) // 2
        if a[mid - 1] == b[mid - 1]:
            low = mid
        else:
            high = mid - 1
    return low


class DeadBranches:
    """Drops what a session's newer prompt left behind from the prefix cache.

    A session's next chat prompt can rewrite the end of its previous one (an
    agent dropping an exited node's instructions). The blocks the previous
    request cached past the point where the two prompts diverge are read by no
    later request, yet LRU keeps them longer than older, still-useful prefixes
    of other sessions because they were freed last.

    When a request finishes, its cached blocks are remembered under its
    session and its first block hash, so a session's chat prompts and, say,
    its safety prompts are separate families. When the session's next request
    of the same family arrives, the remembered blocks past the divergence
    point lose their cache entry and go to the front of the free queue, unless
    a running request holds them or the pool reused them since. Outputs can't
    change: only cache entries and the eviction order do.

    Blocks are remembered by id, and only the block pool's own: the pool looks
    them up again when it drops them. Switching the eviction off forgets every
    family at the next request.
    """

    def __init__(
        self,
        block_pool: "BlockPool",
        hash_block_size: int,
        group_block_sizes: Sequence[int],
    ) -> None:
        self._block_pool = block_pool
        self._pool_ref = block_pool._weak_self
        self._hash_block_size = hash_block_size
        self._group_block_sizes = tuple(group_block_sizes)
        self._finished: OrderedDict[tuple[str, BlockHash], _Finished] = OrderedDict()
        self.dropped_blocks = 0

    @staticmethod
    def _family(request: "Request") -> tuple[str, "BlockHash"] | None:
        if request.session_id is None or not request.block_hashes:
            return None
        return request.session_id, request.block_hashes[0]

    def clear(self) -> None:
        """Forget every remembered family."""
        self._finished.clear()

    def on_request_finished(
        self, request: "Request", blocks: Sequence[Sequence[Any]]
    ) -> None:
        """Remember the cached blocks of a request, before they are freed."""
        if not ENABLED:
            if self._finished:
                self.clear()
            return
        if (family := self._family(request)) is None:
            return
        pool_ref = self._pool_ref
        groups = [
            [
                (index, block.block_id, block.block_hash, block.block_hash_num_tokens)
                for index, block in enumerate(group)
                if block.block_hash is not None
                and not block.is_null
                and block.pool is pool_ref
            ]
            for group in blocks
        ]
        self._finished.pop(family, None)
        self._finished[family] = _untracked_finished(list(request.block_hashes), groups)
        if len(self._finished) > MAX_FAMILIES:
            self._finished.popitem(last=False)

    def on_new_request(self, request: "Request") -> int:
        """Drop the blocks of the family's last request past where `request`'s
        prompt diverges from it. Returns the blocks dropped."""
        if not ENABLED:
            if self._finished:
                self.clear()
            return 0
        if (family := self._family(request)) is None:
            return 0
        finished = self._finished.get(family)
        if finished is None:
            return 0
        common = common_prefix(finished.block_hashes, request.block_hashes)
        if common == len(finished.block_hashes):
            # The new prompt extends the old one: every cached block is on it.
            return 0
        divergence = common * self._hash_block_size
        dead = []
        groups = []
        for g, entries in enumerate(finished.groups):
            # A block holding any token at or past the divergence holds the old
            # prompt's tokens there, so the new prompt can't match it, unless
            # it is a partial entry that ends before the divergence.
            first_dead = divergence // self._group_block_sizes[g]
            alive = []
            for entry in entries:
                index, block_id, h, tokens = entry
                if index >= first_dead and (tokens is None or tokens > divergence):
                    dead.append((block_id, h))
                else:
                    alive.append(entry)
            groups.append(alive)
        # Same key: the family keeps its place in the LRU order.
        self._finished[family] = _untracked_finished(
            finished.block_hashes[:common], groups
        )
        dropped = self._block_pool.drop_cached_blocks(dead) if dead else 0
        self.dropped_blocks += dropped
        return dropped
