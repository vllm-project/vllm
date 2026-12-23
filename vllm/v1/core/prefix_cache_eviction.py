# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eviction order for prefix caching. The cache owns eligibility and release."""

from __future__ import annotations

import heapq
import itertools
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from operator import attrgetter
from typing import TYPE_CHECKING, Final

from vllm.v1.core.kv_cache_utils import BlockHash

if TYPE_CHECKING:
    from vllm.v1.core.snapshot import Snapshot


# Sentinel value in `MambaManager._tips` marking a cached tip that has already
# been extended once (retained as a one-turn rollback fallback).
_FALLBACK_TIP: Final = BlockHash(b"")


def supersede_tip(
    tips: dict[BlockHash, BlockHash | None], hit: BlockHash | None, tip: BlockHash
) -> BlockHash | None:
    """Advance the tip chains (`MambaManager._tips`) for a request that resumed
    from `hit` and saved `tip`. Returns the state two turns behind `tip`, for
    the caller to evict first, or None."""
    if hit is None or hit not in tips:
        tips[tip] = None
    elif (prev := tips[hit]) == _FALLBACK_TIP:
        # Shared fork point: stop tracking so it stays in normal LRU.
        tips.pop(hit)
        tips[tip] = None
    else:
        tips[hit] = _FALLBACK_TIP
        tips[tip] = hit
        if prev is not None and tips.pop(prev, None) is not None:
            return prev
    return None


class SnapshotLRU:
    """Order unpinned snapshots. Only the cache edits the tree or releases blocks."""

    def __init__(self) -> None:
        self.lru: OrderedDict[Snapshot, None] = OrderedDict()
        self.clock = 0
        # Snapshots that cannot free a block, with the order each belongs to.
        # Eviction skips them. `Snapshot.seq` remembers their place.
        self.parked: dict[Snapshot, OrderedDict[Snapshot, None]] = {}
        self.seq = 0

    def clear(self) -> None:
        self.lru.clear()
        self.parked.clear()
        self.clock = 0

    def discard(self, node: Snapshot) -> None:
        self.lru.pop(node, None)
        self.parked.pop(node, None)

    def add(self, node: Snapshot) -> None:
        self.clock += 1
        node.last_use = self.clock
        if node not in self.lru:
            self._append(self.lru, node)

    def _append(self, order: OrderedDict[Snapshot, None], node: Snapshot) -> None:
        self.seq += 1
        node.seq = self.seq
        order[node] = None

    def _insert(
        self,
        order: OrderedDict[Snapshot, None],
        node: Snapshot,
        key: Callable[[Snapshot], int],
    ) -> None:
        """Put `node` back into `order`, which is sorted by `key`."""
        place = key(node)
        older = list(itertools.takewhile(lambda n: key(n) <= place, order))
        order[node] = None
        for n in (node, *reversed(older)):
            order.move_to_end(n, last=False)

    def _order_of(self, node: Snapshot) -> OrderedDict[Snapshot, None]:
        return self.lru

    def park(self, node: Snapshot) -> None:
        """Skip `node` until `unpark` returns it to the same place."""
        order = self._order_of(node)
        del order[node]
        self.parked[node] = order

    def unpark(self, node: Snapshot) -> None:
        order = self.parked.pop(node, None)
        if order is not None:
            self._insert(order, node, attrgetter("seq"))

    def _with_parked(self, order: OrderedDict[Snapshot, None]) -> Iterator[Snapshot]:
        by_seq = attrgetter("seq")
        parked = sorted((n for n, o in self.parked.items() if o is order), key=by_seq)
        return heapq.merge(order, parked, key=by_seq)

    def iter_all(self) -> Iterator[Snapshot]:
        """The eviction order with the parked snapshots in their places."""
        return self._with_parked(self.lru)

    def refresh_chain(self, tip: Snapshot) -> None:
        for node in tip.chain():
            self.clock += 1
            node.last_use = self.clock

    def prefer_replay(self, tip: Snapshot, alignment: int) -> None:
        """Break a tie between the two windows of an aligned prompt."""
        parent = tip.parent
        if (
            parent is not None
            and parent.parent is None
            and len(parent.children) == 1
            and not tip.children
            and tip.position - parent.position == alignment
            and (parent in self.lru or self.parked.get(parent) is self.lru)
            and tip in self.lru
            and parent.last_use + 1 == tip.last_use == self.clock
        ):
            # Only the parent serves exact replay. An extension can fall
            # back to it at the cost of one alignment unit.
            self.seq += 1
            parent.seq = self.seq
            if parent in self.lru:
                self.lru.move_to_end(parent)
            parent.last_use, tip.last_use = tip.last_use, parent.last_use

    def restore_order(self, node: Snapshot) -> None:
        """Make `node` a candidate at its place by `last_use`."""
        if node.pins or node in self.lru:
            return
        self._insert(self.lru, node, attrgetter("last_use"))

    def __iter__(self) -> Iterator[Snapshot]:
        return iter(self.lru)

    def finish_turn(
        self,
        tip: Snapshot | None,
        hit: BlockHash | None,
        junction: BlockHash | None,
        nodes: Mapping[BlockHash, Snapshot],
        max_entries: int,
    ) -> None:
        """Ordinary LRU needs no conversation history."""


class SupersededLRU(SnapshotLRU):
    """Consider superseded checkpoints in FIFO order before ordinary LRU."""

    def __init__(self) -> None:
        super().__init__()
        self.deprioritized: OrderedDict[Snapshot, None] = OrderedDict()
        self.tips: dict[BlockHash, BlockHash | None] = {}

    def __iter__(self) -> Iterator[Snapshot]:
        return itertools.chain(self.deprioritized, self.lru)

    def iter_all(self) -> Iterator[Snapshot]:
        return itertools.chain(
            self._with_parked(self.deprioritized), self._with_parked(self.lru)
        )

    def _order_of(self, node: Snapshot) -> OrderedDict[Snapshot, None]:
        return self.deprioritized if node in self.deprioritized else self.lru

    def clear(self) -> None:
        super().clear()
        self.deprioritized.clear()
        self.tips.clear()

    def discard(self, node: Snapshot) -> None:
        super().discard(node)
        self.deprioritized.pop(node, None)

    def finish_turn(
        self,
        tip: Snapshot | None,
        hit: BlockHash | None,
        junction: BlockHash | None,
        nodes: Mapping[BlockHash, Snapshot],
        max_entries: int,
    ) -> None:
        """Keep the previous turn for rollback and age superseded checkpoints."""
        tips = self.tips
        if junction is not None:
            tips.pop(junction, None)
        if tip is None or tip.key in (hit, junction):
            return
        if (
            (prev := supersede_tip(tips, hit, tip.key)) is not None
            and (node := nodes.get(prev)) is not None
            and not node.pins
            and (node.state is not None or not node.children)
        ):
            self.discard(node)
            self._append(self.deprioritized, node)

        if len(tips) > max_entries:
            self.tips = {
                k: v
                for k, v in tips.items()
                if (entry := nodes.get(k)) is not None and entry.state is not None
            }
