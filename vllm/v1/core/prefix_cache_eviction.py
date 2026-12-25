# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eviction policy for prefix caching: which snapshots go first. The cache evicts
them and keeps the tree correct."""

from __future__ import annotations

import itertools
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.core.snapshot import Snapshot
    from vllm.v1.core.snapshot_prefix_cache import SnapshotCache


class SnapshotLRU:
    """Evict superseded checkpoints in FIFO order, then the rest by last use.
    Only the cache edits the tree or releases blocks."""

    def __init__(self) -> None:
        self.deprioritized: OrderedDict[Snapshot, None] = OrderedDict()
        self.lru: OrderedDict[Snapshot, None] = OrderedDict()
        # The same order for pools with only attention KV. A scan takes out those
        # that cannot free any until their children are gone.
        self.leaves: OrderedDict[Snapshot, None] = OrderedDict()
        self.clock = 0

    def __iter__(self) -> Iterator[Snapshot]:
        return itertools.chain(self.deprioritized, self.lru)

    def clear(self) -> None:
        self.deprioritized.clear()
        self.lru.clear()
        self.leaves.clear()

    def discard(self, node: Snapshot) -> None:
        self.lru.pop(node, None)
        self.deprioritized.pop(node, None)
        self.leaves.pop(node, None)

    def add(self, node: Snapshot, queue: bool = True) -> None:
        """`node` was used just now. Queue it unless it cannot free anything."""
        if queue:
            self.lru[node] = self.leaves[node] = None
        self.touch(node)

    def touch(self, node: Snapshot) -> None:
        self.clock += 1
        node.last_use = self.clock
        for order in (self.lru, self.leaves):
            if node in order:
                order.move_to_end(node)

    def select(self, cache: SnapshotCache, gids: Sequence[int]) -> list[Snapshot]:
        """Choose the next snapshots that free blocks of the groups in `gids`.
        Pass over those that free none, as evicting them would not help."""
        together: list[Snapshot] = []
        holders: dict[int, list[Snapshot]] = {}
        parents = []
        unused = []
        victims: list[Snapshot] = []
        has_states = not cache.layout.state_groups.keys().isdisjoint(gids)
        sizes = cache.layout.block_sizes
        # Then snapshots with children free nothing here.
        only_leaves = not has_states and all(
            sizes[gid] <= cache.layout.alignment for gid in gids
        )
        for node in self.leaves if only_leaves else self:
            if only_leaves and node.children:
                # Its attention KV stays for the snapshots below.
                parents.append(node)
                continue
            spare = None
            for spare in cache.spare(node, gids):
                if not spare.ref_cnt and spare.cache_ref_cnt == 1:
                    victims = [node]
                    break
                if not spare.ref_cnt and not together:
                    others = holders.setdefault(spare.block_id, [])
                    others.append(node)
                    if len(others) == spare.cache_ref_cnt:
                        together = others
            if spare is None:
                # Its window is still needed, but maybe only by older ones.
                victims = cache.last_users(node, gids)
                every = cache.layout.prefix_group_ids
                if not victims and next(cache.spare(node, every), None) is None:
                    unused.append(node)
            if victims:
                break
        for node in parents:
            del self.leaves[node]
        for node in unused:
            # Out of the way until a snapshot next to it goes.
            self.discard(node)
        return victims or together

    def restore_order(self, node: Snapshot) -> None:
        """Make `node` a candidate at its place by `last_use`."""
        if node.pins:
            return
        first = node in self.deprioritized
        for order in (self.leaves,) if first else (self.lru, self.leaves):
            if node in order:
                continue
            older = []
            if not first:
                older = list(
                    itertools.takewhile(lambda n: n.last_use <= node.last_use, order)
                )
            order[node] = None
            for n in (node, *reversed(older)):
                order.move_to_end(n, last=False)

    def finish_turn(self, tip: Snapshot, resumed: int, is_remote: bool) -> None:
        """If this turn continued an earlier one, keep that for rollback and evict
        the turn before it first. With a remote state, evict the earlier one first:
        the engine that supplied the state serves rollbacks, too."""
        tip.ends_turn = True
        ends = (node for node in tip.chain() if node.ends_turn)
        last = list(itertools.islice(ends, 3))
        i = 1 if is_remote else 2
        if len(last) <= i or not (is_remote or last[1].position == resumed):
            return
        old = last[i]
        if old in self.lru and len(old.children) == 1 and not old.pins:
            del self.lru[old]
            self.deprioritized[old] = None
