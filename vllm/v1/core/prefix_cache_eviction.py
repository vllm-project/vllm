# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eviction policy for prefix caching: an order over the snapshots, and a choice
of victims in that order. The cache evicts them and keeps the tree correct."""

from __future__ import annotations

import itertools
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Final

from vllm.v1.core.kv_cache_utils import BlockHash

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
    """Order unpinned snapshots: superseded checkpoints in FIFO order, then the
    rest by last use. Only the cache edits the tree or releases blocks."""

    def __init__(self) -> None:
        self.deprioritized: OrderedDict[Snapshot, None] = OrderedDict()
        self.lru: OrderedDict[Snapshot, None] = OrderedDict()
        self.tips: dict[BlockHash, BlockHash | None] = {}
        self.clock = 0

    def __iter__(self) -> Iterator[Snapshot]:
        return itertools.chain(self.deprioritized, self.lru)

    def clear(self) -> None:
        self.deprioritized.clear()
        self.lru.clear()
        self.tips.clear()
        self.clock = 0

    def discard(self, node: Snapshot) -> None:
        self.lru.pop(node, None)
        self.deprioritized.pop(node, None)

    def add(self, node: Snapshot) -> None:
        self.clock += 1
        node.last_use = self.clock
        self.lru[node] = None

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
            and parent in self.lru
            and tip in self.lru
            and parent.last_use + 1 == tip.last_use == self.clock
        ):
            # Only the parent serves exact replay. An extension can fall
            # back to it at the cost of one alignment unit.
            self.lru.move_to_end(parent)
            parent.last_use, tip.last_use = tip.last_use, parent.last_use

    def restore_order(self, node: Snapshot) -> None:
        """Make `node` a candidate at its place by `last_use`."""
        if node.pins or node in self.lru:
            return
        older = list(
            itertools.takewhile(lambda n: n.last_use <= node.last_use, self.lru)
        )
        self.lru[node] = None
        for n in (node, *reversed(older)):
            self.lru.move_to_end(n, last=False)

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
            self.deprioritized[node] = None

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

    def select(
        self, order: SnapshotLRU, gids: Sequence[int] | None = None
    ) -> list[Snapshot]:
        """Return the next snapshots to evict, or none if no eviction helps.
        With `gids`, only blocks of those groups help."""
        layout = self.layout
        if gids is not None and layout.state_groups.keys().isdisjoint(gids):
            return self._select_kv(order, gids)
        covered = []
        victim = None
        for node in order:
            if node.children and layout.composable and self._is_covered(node):
                covered.append(node)
                continue
            for block in node.own_blocks(layout, gids):
                if block.cache_ref_cnt == 1 and not block.ref_cnt:
                    victim = node
                    break
            if victim is not None:
                break
        for node in covered:
            # It frees nothing until its parent or that child lets go.
            node.covered = True
            order.discard(node)
        if victim is not None:
            return [victim]

        # Every idle block is shared. Each aligned window holds a block at most
        # once. With k holds, at most k - 1 drops are safe before we must
        # reconsider a newly unique block in policy order.
        batch: list[Snapshot] = []
        limit = len(self.nodes)
        for node in self.nodes.values():
            if node.pins or (node.children and node.state is None):
                continue
            idle = [
                b.cache_ref_cnt for b in node.own_blocks(layout, gids) if not b.ref_cnt
            ]
            if not idle:
                continue
            batch.append(node)
            limit = min(limit, min(idle) - 1)
            # Removing a leaf can also expose its parent.
            if (
                not layout.composable
                or layout.sub_block
                or not node.children
                or len(batch) >= limit
            ):
                break
        return batch

    def _select_kv(self, order: SnapshotLRU, gids: Sequence[int]) -> list[Snapshot]:
        """`select` for groups with only attention KV. A snapshot frees its blocks
        there once its children are gone, and a partial last block once all that
        end inside it are gone."""
        passed = set()
        shared: dict[int, list[Snapshot]] = {}
        for node in order:
            passed.add(node)
            if node.children and not self.layout.sub_block:
                continue
            blocks = [b for b in node.own_blocks(self.layout, gids) if not b.ref_cnt]
            # With a block of its own, it goes without those that share another.
            blocks.sort(key=lambda b: b.cache_ref_cnt)
            for block in blocks:
                sharers = shared.setdefault(block.block_id, [])
                sharers.append(node)
                if len(sharers) < block.cache_ref_cnt:
                    continue
                if node.children or len(sharers) > 1:
                    return sharers
                # The parents passed above only waited for it, so they are next.
                victims = [node]
                parent = node.parent
                while parent in passed and len(parent.children) == 1:
                    held = (b for gid in gids for b in parent.blocks[gid])
                    if all(b.ref_cnt or b.cache_ref_cnt > 1 for b in held):
                        break
                    victims.append(parent)
                    parent = parent.parent
                return victims
        return []

    def _is_covered(self, node: Snapshot) -> bool:
        """Whether the parent and one child together hold every state block of
        `node`, so that evicting it alone frees nothing. Windows only move
        forward: the parent holds the start and the child the rest."""
        assert node.state is not None
        parent = node.parent
        for key in node.children:
            child = self.nodes[key]
            if not child.state:
                continue
            for i, gid in enumerate(self.layout.state_groups):
                size = self.layout.block_sizes[gid]
                window, newer = node.state[i], child.state[i]
                start = node.position // size - len(window)
                cut = child.position // size - len(newer) - start
                cut = min(cut, len(window))
                if newer[: len(window) - cut] != window[cut:]:
                    break
                if not cut:
                    continue
                if parent is None or not parent.state:
                    break
                older = parent.state[i]
                skip = start - (parent.position // size - len(older))
                if older[skip : skip + cut] != window[:cut]:
                    break
            else:
                return True
        return False
