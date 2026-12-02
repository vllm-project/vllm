# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Drop from the GPU prefix cache what a session's next prompt rewrote."""

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.request import Request

# Read on every call so a dev-mode `collective_rpc` can switch it at runtime
# (see `Worker.set_dead_branch_eviction`).
ENABLED = True

# Sessions remembered at once; the oldest is forgotten first.
MAX_FAMILIES = 4096


@dataclass
class _Finished:
    """The cached blocks of a session's last finished request of one family."""

    block_hashes: list[Any]
    # Per KV cache group: (position in the group's block list, block, its hash
    # and the prompt tokens a partial block's hash covers, when the request
    # finished).
    groups: list[list[tuple[int, Any, Any, int | None]]]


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
    """

    def __init__(
        self,
        block_pool: "BlockPool",
        hash_block_size: int,
        group_block_sizes: Sequence[int],
    ) -> None:
        self._block_pool = block_pool
        self._hash_block_size = hash_block_size
        self._group_block_sizes = tuple(group_block_sizes)
        self._finished: OrderedDict[tuple[str, Any], _Finished] = OrderedDict()
        self.dropped_blocks = 0

    @staticmethod
    def _family(request: "Request") -> tuple[str, Any] | None:
        if request.session_id is None or not request.block_hashes:
            return None
        return request.session_id, request.block_hashes[0]

    def on_request_finished(
        self, request: "Request", blocks: Sequence[Sequence[Any]]
    ) -> None:
        """Remember the cached blocks of a request, before they are freed."""
        if not ENABLED or (family := self._family(request)) is None:
            return
        groups = [
            [
                (index, block, block.block_hash, block.block_hash_num_tokens)
                for index, block in enumerate(group)
                if block.block_hash is not None and not block.is_null
            ]
            for group in blocks
        ]
        self._finished.pop(family, None)
        self._finished[family] = _Finished(list(request.block_hashes), groups)
        if len(self._finished) > MAX_FAMILIES:
            self._finished.popitem(last=False)

    def on_new_request(self, request: "Request") -> int:
        """Drop the blocks of the family's last request past where `request`'s
        prompt diverges from it. Returns the blocks dropped."""
        if not ENABLED or (family := self._family(request)) is None:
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
        for g, entries in enumerate(finished.groups):
            # A block holding any token at or past the divergence holds the old
            # prompt's tokens there, so the new prompt can't match it, unless
            # it is a partial entry that ends before the divergence.
            first_dead = divergence // self._group_block_sizes[g]
            alive = []
            for entry in entries:
                index, block, h, tokens = entry
                if index >= first_dead and (tokens is None or tokens > divergence):
                    dead.append((block, h))
                else:
                    alive.append(entry)
            finished.groups[g] = alive
        finished.block_hashes = finished.block_hashes[:common]
        dropped = self._block_pool.drop_cached_blocks(dead) if dead else 0
        self.dropped_blocks += dropped
        return dropped
