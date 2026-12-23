# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eviction policy for prefix caching: an order over the snapshots, and a choice
of victims in that order. The cache evicts them and keeps the tree correct."""

from __future__ import annotations

import heapq
import itertools
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping
from operator import attrgetter
from typing import TYPE_CHECKING, Final

from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock

if TYPE_CHECKING:
    from vllm.v1.core.snapshot import Snapshot, SnapshotLayout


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


class VictimSelector:
    """Choose which snapshots to evict, in the given order. Changes neither the
    tree nor the blocks."""

    def __init__(
        self, layout: SnapshotLayout, nodes: Mapping[BlockHash, Snapshot]
    ) -> None:
        self.layout = layout
        self.nodes = nodes

    def candidates(
        self, order: Iterable[Snapshot]
    ) -> Iterator[tuple[Snapshot, Iterable[KVCacheBlock]]]:
        """Pair each snapshot with the blocks it would release. A branch can
        lose its state, but its children still need its KV."""
        for node in order:
            blocks = node.state if node.children else node.iter_blocks()
            assert blocks is not None
            yield node, blocks

    def select(self, order: SnapshotLRU, num_blocks: int) -> list[Snapshot]:
        """Return the next snapshots to evict, or none if no eviction can free
        a block. Batch independent victims in order. Reconsider earlier
        candidates as soon as dropping a shared block or a child can make one
        eligible.
        """
        batch: list[Snapshot] = []
        blocked = []
        for node, blocks in self.candidates(order):
            independent = node.parent is None and not node.children
            freed = 0
            for block in blocks:
                if block.ref_cnt:
                    continue
                if block.cache_ref_cnt == 1:
                    freed += 1
                    if not independent or freed >= num_blocks:
                        break
                else:
                    independent = False
            if freed:
                batch.append(node)
                num_blocks -= freed
                if num_blocks <= 0 or not independent:
                    break
            elif node.children and self._child_holds_window(node):
                blocked.append(node)
        for node in blocked:
            order.park(node)
        if batch:
            return batch

        # Nothing frees a block directly, so every idle block here is shared.
        shared = next(
            (
                node
                for node, blocks in self.candidates(order.iter_all())
                if any(not block.ref_cnt for block in blocks)
            ),
            None,
        )
        if shared is None:
            return []
        if not self.layout.composable or self.layout.sub_block or not shared.children:
            return [shared]

        # No idle block can be freed directly. Each aligned window holds a
        # block at most once. With k holds, at most k - 1 drops are safe
        # before we must reconsider a newly unique block in policy order.
        limit = len(self.nodes)
        for node, blocks in self.candidates(order.iter_all()):
            holds = min((b.cache_ref_cnt for b in blocks if not b.ref_cnt), default=0)
            if not holds:
                continue
            batch.append(node)
            limit = min(limit, holds - 1)
            # Removing a leaf can also expose its parent.
            if not node.children or len(batch) >= limit:
                break
        return batch

    def _child_holds_window(self, node: Snapshot) -> bool:
        """Whether a child also holds every window block of `node`. Then `node`
        cannot free a block until that child goes or loses its state."""
        # A recurrent state belongs to one snapshot.
        if self.layout.pending_group_ids:
            return False
        children = (self.nodes[key] for key in node.children)
        return any(self._holds_window(child, node) for child in children)

    def _holds_window(self, child: Snapshot, node: Snapshot) -> bool:
        if child.state is None or node.state is None:
            return False
        # Both states list the windows of the same groups in the same order.
        # Comparing slices is much faster than comparing sets of blocks.
        at_child = at_node = 0
        for group in self.layout.state_groups.values():
            window = group.get_required_context_block_range
            start, end = window(node.position, node.position)
            first, last = window(child.position, child.position)
            i, size = at_child + start - first, end - start
            if (
                not first <= start <= end <= last
                or child.state[i : i + size] != node.state[at_node : at_node + size]
            ):
                return False
            at_child += last - first
            at_node += size
        return at_child == len(child.state) and at_node == len(node.state)
