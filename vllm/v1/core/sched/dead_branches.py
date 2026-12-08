# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Drop from the GPU prefix cache what a session's next prompt rewrote."""

from collections import OrderedDict
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

from vllm.utils.gc_utils import gc_untrack
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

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
    # The request's prompt length: sliding-window groups keep a checkpoint
    # just before it, which a follow-up request can resume from.
    prompt_tokens: int
    # Tokens from which the family's blocks hold only its own history, past
    # its first request (or the last one that rewrote an earlier position).
    own_from: int
    # The checkpoint up to which superseded sliding-window blocks were dropped.
    swept_to: int
    # Highest aligned sliding-window checkpoint cached across all SWA groups
    # when the request finished (e.g. an end-of-decode checkpoint).
    end_checkpoint: int


def _untracked_finished(
    block_hashes: list["BlockHash"],
    groups: list[list[tuple[int, int, "BlockHashWithGroupId", int | None]]],
    prompt_tokens: int,
    own_from: int,
    swept_to: int,
    end_checkpoint: int,
) -> _Finished:
    for group in groups:
        gc_untrack(group)
    return gc_untrack(
        _Finished(
            gc_untrack(block_hashes),
            gc_untrack(groups),
            prompt_tokens,
            own_from,
            swept_to,
            end_checkpoint,
        )
    )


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

    Sliding-window groups also lose the session's older checkpoints. A hit
    in such a group reads only the blocks in the window before its boundary,
    and a request caches that window before its prompt's end (and at decode
    completion). When the next request keeps a checkpoint's prefix and that
    checkpoint is still cached in every sliding-window group, it resumes from
    there, so the family's own sliding-window blocks before it serve no later
    request of the family; they were freed after other sessions' blocks, so
    LRU would keep them longer. Positions before the family's own history
    (e.g. a shared system prompt) are never dropped this way.

    Blocks are remembered by id, and only the block pool's own: the pool looks
    them up again when it drops them. Switching the eviction off forgets every
    family at the next request.
    """

    def __init__(
        self,
        block_pool: "BlockPool",
        hash_block_size: int,
        group_block_sizes: Sequence[int],
        sliding_windows: Sequence[int | None] = (),
        hit_alignment: int = 0,
        eagle_groups: Sequence[bool] = (),
    ) -> None:
        """Track the families of the requests whose blocks `block_pool` holds.

        Args:
            block_pool: The pool whose cached blocks are dropped.
            hash_block_size: Tokens per request block hash.
            group_block_sizes: Tokens per block of each KV cache group.
            sliding_windows: Each group's sliding window, None for groups that
                read every block before a hit. Empty to drop no checkpoints.
            hit_alignment: The largest granularity a cache hit's length is
                aligned to (the scheduler block size).
            eagle_groups: Per-group flag for whether prefix-cache hits drop an
                extra EAGLE/MTP lookahead block.

        """
        self._block_pool = block_pool
        self._pool_ref = block_pool._weak_self
        self._hash_block_size = hash_block_size
        self._group_block_sizes = tuple(group_block_sizes)
        self._windows = [
            (
                g,
                window,
                group_block_sizes[g],
                bool(eagle_groups[g]) if g < len(eagle_groups) else False,
            )
            for g, window in enumerate(sliding_windows)
            if window is not None
        ]
        assert not self._windows or hit_alignment > 0
        self._hit_alignment = hit_alignment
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
        block_hashes = list(request.block_hashes)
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
        end_checkpoint = 0
        if self._windows:
            min_end = min(
                (
                    (groups[g][-1][0] + 1 - (1 if use_eagle else 0)) * block_size
                    if groups[g]
                    else 0
                )
                for g, _, block_size, use_eagle in self._windows
            )
            if min_end > 0:
                end_checkpoint = min_end // self._hit_alignment * self._hit_alignment
        previous = self._finished.pop(family, None)
        if (
            previous is not None
            and previous.own_from <= len(previous.block_hashes) * self._hash_block_size
            and common_prefix(previous.block_hashes, block_hashes)
            == len(previous.block_hashes)
        ):
            own_from, swept_to = previous.own_from, previous.swept_to
        else:
            # The family's first prompts may be other sessions' too.
            own_from, swept_to = len(block_hashes) * self._hash_block_size, 0
        self._finished[family] = _untracked_finished(
            block_hashes,
            groups,
            request.num_prompt_tokens,
            own_from,
            swept_to,
            end_checkpoint,
        )
        if len(self._finished) > MAX_FAMILIES:
            self._finished.popitem(last=False)

    def on_new_request(self, request: "Request") -> int:
        """Drop the blocks of the family's last request past where `request`'s
        prompt diverges from it, and the family's sliding-window blocks before
        the checkpoint `request` resumes from. Returns the blocks dropped."""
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
        divergence = common * self._hash_block_size
        dead: list[tuple[int, BlockHashWithGroupId]] = []
        block_hashes, groups = finished.block_hashes, finished.groups
        swept_to = finished.swept_to
        end_checkpoint = finished.end_checkpoint
        if common < len(block_hashes):
            block_hashes, groups = block_hashes[:common], []
            swept_to = min(swept_to, divergence)
            if self._windows:
                end_checkpoint = (
                    min(end_checkpoint, divergence)
                    // self._hit_alignment
                    * self._hit_alignment
                )
            for g, entries in enumerate(finished.groups):
                # A block holding any token at or past the divergence holds the
                # old prompt's tokens there, so the new prompt can't match it,
                # unless it is a partial entry that ends before the divergence.
                first_dead = divergence // self._group_block_sizes[g]
                alive = []
                for entry in entries:
                    index, block_id, h, tokens = entry
                    if index >= first_dead and (tokens is None or tokens > divergence):
                        dead.append((block_id, h))
                    else:
                        alive.append(entry)
                groups.append(alive)
        if self._windows:
            candidates: list[int] = []
            if (
                end_checkpoint > swept_to
                and divergence >= end_checkpoint
                and request.num_prompt_tokens > end_checkpoint
            ):
                candidates.append(end_checkpoint)
            if divergence >= finished.prompt_tokens:
                prompt_cp = (
                    (finished.prompt_tokens - 1)
                    // self._hit_alignment
                    * self._hit_alignment
                )
                if prompt_cp > swept_to and prompt_cp not in candidates:
                    candidates.append(prompt_cp)
            for checkpoint in candidates:
                if self._superseded_windows(
                    request, checkpoint, finished.own_from, swept_to, dead
                ):
                    swept_to = checkpoint
                    break
        if (
            block_hashes is not finished.block_hashes
            or swept_to != finished.swept_to
            or end_checkpoint != finished.end_checkpoint
        ):
            # Same key: the family keeps its place in the LRU order.
            self._finished[family] = _untracked_finished(
                block_hashes,
                groups,
                finished.prompt_tokens,
                finished.own_from,
                swept_to,
                end_checkpoint,
            )
        dropped = self._block_pool.drop_cached_blocks(dead) if dead else 0
        self.dropped_blocks += dropped
        return dropped

    def _first_kept_block(self, checkpoint: int, window: int, block_size: int) -> int:
        """The first block of a sliding-window group a hit resuming at
        `checkpoint` may read, with a margin: the hit may land an aligned step
        lower, and EAGLE reads one more block."""
        first_read = checkpoint // block_size - cdiv(window - 1, block_size)
        return first_read - self._hit_alignment // block_size - 2

    def _superseded_windows(
        self,
        request: "Request",
        checkpoint: int,
        own_from: int,
        swept_to: int,
        dead: list[tuple[int, "BlockHashWithGroupId"]],
    ) -> bool:
        """Add to `dead` the cached sliding-window blocks from token `own_from`
        on that no hit resuming at `checkpoint` reads, a position `request`
        reaches without divergence; those before the checkpoint `swept_to`
        already went. Adds nothing and returns False unless every
        sliding-window group still caches the window before `checkpoint`, as a
        hit could otherwise fall back to an older one.
        """
        if request.prefix_cache_hit_limit is not None:
            return False
        get_one_block = self._block_pool.cached_block_hash_to_block.get_one_block
        block_hashes = request.block_hashes
        ranges = []
        for g, window, block_size, use_eagle in self._windows:
            scale = block_size // self._hash_block_size
            shift = 1 if use_eagle else 0
            end = checkpoint // block_size + shift
            if end * scale > len(block_hashes):
                return False
            need = cdiv(window - 1, block_size) + shift
            keys = [
                make_block_hash_with_group_id(block_hashes[(i + 1) * scale - 1], g)
                for i in range(max(end - need, 0), end)
            ]
            if not all(get_one_block(key) for key in keys):
                return False
            start = max(
                cdiv(own_from, block_size),
                self._first_kept_block(swept_to, window, block_size),
            )
            stop = self._first_kept_block(checkpoint, window, block_size)
            ranges.append((g, scale, range(start, stop)))
        for g, scale, indices in ranges:
            for i in indices:
                key = make_block_hash_with_group_id(
                    block_hashes[(i + 1) * scale - 1], g
                )
                if (block := get_one_block(key)) is not None:
                    dead.append((block.block_id, key))
        return True
