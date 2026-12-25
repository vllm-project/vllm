# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Blocks and group requirements for resuming a cached prefix."""

import sys
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Final

from vllm.utils.gc_utils import gc_untrack, untracked_list
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock
from vllm.v1.kv_cache_interface import PrefixLookupGroup

_NO_POSITIONS: Final[list[int]] = []
_NO_COUNTS: Final[Counter[int]] = Counter()


class Snapshot:
    """A position to resume from. It holds only the blocks that its parent's
    chain lacks. Nodes are hidden from the cyclic GC, so a node holds its parent
    and its children's keys, never its children: no cycles."""

    __slots__ = (
        "key",
        "root",
        "positions",
        "num_at",
        "parent",
        "position",
        "blocks",
        "start",
        "need",
        "resumable",
        "load",
        "children",
        "pins",
        "ends_turn",
        "prompt_end",
        "alive",
        "last_use",
    )

    def __init__(
        self,
        key: BlockHash,
        parent: "Snapshot | None",
        position: int,
    ) -> None:
        # The request's block hash at `position`. With `SnapshotLayout.ranges`, that at
        # the first boundary after the parent, which stays when `position` moves.
        self.key = key
        # The node at position 0 above it.
        self.root: Snapshot | None = parent and (parent.root or parent)
        # Of a root: where the nodes below are, in order, and how many are there. Not
        # for ranges.
        self.positions: list[int] = _NO_POSITIONS if parent else untracked_list()
        self.num_at: Counter[int] = _NO_COUNTS if parent else gc_untrack(Counter())
        self.parent = parent
        if parent is not None:
            parent.children.append(key)
        self.position = position
        # Per KV and state group, consecutive blocks that end at `position`.
        self.blocks: list[list[KVCacheBlock]] = []
        # Per group, the index of its first block, and of the first block needed
        # from the parent's chain.
        self.start: Sequence[int] = ()
        self.need: Sequence[int] = ()
        # Once it is not, it keeps only what the snapshots below need.
        self.resumable = False
        # The request whose synchronous load it depended on when it was added.
        self.load: str | None = None
        self.children: list[BlockHash] = untracked_list()
        self.pins = 0
        self.ends_turn = False
        # The last boundary inside the prompt of that turn.
        self.prompt_end = 0
        self.alive = True
        # Clock value of the last unpin.
        self.last_use = 0
        gc_untrack(self)

    def chain(self) -> Iterator["Snapshot"]:
        node: Snapshot | None = self
        while node is not None:
            yield node
            node = node.parent


def required_blocks(
    group: PrefixLookupGroup, hit_length: int, num_request_tokens: int
) -> tuple[int, int]:
    """Block indices [start, end) needed to resume this request at the hit."""
    context = group.manager_cls.get_num_required_context_tokens(
        group.manager_config, hit_length, num_request_tokens
    )
    end = cdiv(hit_length, group.block_size)
    if not context:
        return end, end
    return max(0, hit_length - context) // group.block_size, end


class SnapshotLayout:
    """Block sizes and the history each group needs to resume a prefix."""

    def __init__(
        self,
        hash_block_size: int,
        alignment: int,
        block_sizes: Sequence[int],
        groups: Mapping[Any, Mapping[int, PrefixLookupGroup]],
    ) -> None:
        self.hash_block_size = hash_block_size
        # Snapshots are at multiples of this.
        self.alignment = alignment
        self.block_sizes = tuple(block_sizes)
        self.kv_group_ids = tuple(groups["prefix"])
        # Groups that can publish a state outside the request's block table.
        self.pending_group_ids = tuple(groups["checkpoint"])
        # Drafters reading only the window before a request's end (DFlash):
        # a hit at `p` for `L` tokens needs their blocks in `[L - reach, p)`.
        self.tail_groups = groups["tail"]
        self.state_groups = {**groups["window"], **groups["checkpoint"]}
        # At its end, a request saves a newer recurrent state, but no newer window.
        self.saves_newer_states = bool(groups["checkpoint"]) and not groups["window"]
        self.prefix_group_ids = (*self.kv_group_ids, *self.state_groups)
        self.cacheable_group_ids = (*self.prefix_group_ids, *self.tail_groups)
        self.sub_block = any(block_sizes[g] > alignment for g in self.prefix_group_ids)
        # With attention alone, requests can also resume at any boundary inside a
        # node. Only recurrent states bring boundaries inside a block.
        self.ranges = not (self.state_groups or self.tail_groups)
        # What the snapshots below need if there are none.
        self.no_need = [
            sys.maxsize if gid in self.state_groups else 0
            for gid in range(len(block_sizes))
        ]
        self.window_reach = {
            gid: group.manager_cls.sliding_window_reach(group.manager_config)
            for gid, group in self.state_groups.items()
        }

    def first_needed(self, gid: int, position: int) -> int:
        """Index of the first block that resuming at `position` reads."""
        group = self.state_groups.get(gid)
        if group is None:
            return 0
        return required_blocks(group, position, position)[0]

    def key(self, block_hashes: Sequence[BlockHash], position: int) -> BlockHash:
        return block_hashes[position // self.hash_block_size - 1]
