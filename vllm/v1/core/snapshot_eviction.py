# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Choose eviction candidates without editing the snapshot tree."""

import itertools
from collections import OrderedDict
from collections.abc import Mapping
from typing import Protocol

from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.single_type_kv_cache_manager import supersede_tip
from vllm.v1.core.snapshot import Snapshot


class SnapshotEvictionPolicy(Protocol):
    """Rank eligible snapshots. The cache owns pins, dependencies and removal."""

    def add(self, node: Snapshot, *, accessed: bool = True) -> None:
        """A node became eligible, from an access or after losing its last child."""
        ...

    def discard(self, node: Snapshot) -> None: ...
    def victims(self, num_blocks: int) -> list[Snapshot]: ...
    def clear(self) -> None: ...
    def refresh_chain(self, tip: Snapshot) -> None: ...
    def finish_turn(
        self,
        tip: Snapshot | None,
        hit: BlockHash | None,
        junction: BlockHash | None,
        prompt_length: int,
        nodes: Mapping[BlockHash, Snapshot],
        max_entries: int,
    ) -> None: ...


class SnapshotLRU:
    """Order unpinned snapshots. Only the cache edits the tree or releases blocks."""

    def __init__(self, *, decode_first: bool = False) -> None:
        self.decode_first = decode_first
        # Eviction candidates, least recently used first (by `last_use`).
        self.lru: OrderedDict[Snapshot, None] = OrderedDict()
        # Hybrid: superseded candidates, evicted before `lru` in FIFO order.
        self.deprioritized: OrderedDict[Snapshot, None] = OrderedDict()
        self.clock = 0
        self.tips: dict[BlockHash, BlockHash | None] = {}

    def clear(self) -> None:
        self.lru.clear()
        self.deprioritized.clear()
        self.tips.clear()
        self.clock = 0

    def discard(self, node: Snapshot) -> None:
        self.lru.pop(node, None)
        self.deprioritized.pop(node, None)

    def add(self, node: Snapshot, *, accessed: bool = True) -> None:
        if not accessed:
            self._restore_order(node)
            return
        self.clock += 1
        node.last_use = self.clock
        self.lru[node] = None

    def refresh_chain(self, tip: Snapshot) -> None:
        for node in tip.chain():
            self.clock += 1
            node.last_use = self.clock

    def _deprioritize(self, node: Snapshot) -> None:
        self.discard(node)
        self.deprioritized[node] = None

    def _restore_order(self, node: Snapshot) -> None:
        """Make `node` a candidate at its place by `last_use`."""
        if node.pins or node in self.lru:
            return
        older = []
        for n in self.lru:
            if n.last_use > node.last_use:
                break
            older.append(n)
        self.lru[node] = None
        self.lru.move_to_end(node, last=False)
        for n in reversed(older):
            self.lru.move_to_end(n, last=False)

    def finish_turn(
        self,
        tip: Snapshot | None,
        hit: BlockHash | None,
        junction: BlockHash | None,
        prompt_length: int,
        nodes: Mapping[BlockHash, Snapshot],
        max_entries: int,
    ) -> None:
        """Keep the previous turn for rollback and age superseded checkpoints."""
        tips = self.tips
        if junction is not None:
            tips.pop(junction, None)
        if tip is None or tip.key in (hit, junction):
            return
        if self.decode_first and tip.position > prompt_length and tip in self.lru:
            self._deprioritize(tip)

        if (
            (prev := supersede_tip(tips, hit, tip.key)) is not None
            and (node := nodes.get(prev)) is not None
            and not node.pins
            and (node.state is not None or not node.children)
        ):
            self._deprioritize(node)

        if len(tips) > max_entries:
            self.tips = {
                k: v
                for k, v in tips.items()
                if (entry := nodes.get(k)) is not None and entry.state is not None
            }

    def victims(self, num_blocks: int) -> list[Snapshot]:
        """Batch independent victims in order. Reconsider earlier candidates
        as soon as dropping a shared block or a child can make one eligible.
        """
        batch = []
        shared = None
        for node in itertools.chain(self.deprioritized, self.lru):
            blocks = node.state if node.children else node.all_blocks()
            assert blocks is not None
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
                    if shared is None:
                        shared = node
            if freed:
                batch.append(node)
                num_blocks -= freed
                if num_blocks <= 0 or not independent:
                    break
        if not batch and shared is not None:
            batch.append(shared)
        return batch
