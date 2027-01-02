# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Set
from typing import TYPE_CHECKING

from vllm.utils.math_utils import cdiv
from vllm.v1.core.eviction_index import EvictionIndex
from vllm.v1.core.kv_cache_utils import BlockHash

if TYPE_CHECKING:
    from vllm.v1.core.snapshot_cache import SnapshotNode
    from vllm.v1.request import Request


class SnapshotPolicy(ABC):
    """Assign eviction priorities to snapshots, lowest evicted first.

    Equal priorities are evicted in the order they were set. `SnapshotCache`
    owns the snapshots and their blocks. A policy only reads them.
    """

    def __init__(
        self, block_sizes: Mapping[int, int], full_context_ids: Set[int]
    ) -> None:
        self.block_sizes = block_sizes
        self.full_context_ids = full_context_ids
        self._queue: EvictionIndex[BlockHash, tuple[int, int]] = EvictionIndex()
        self._num_updates = 0

    def __iter__(self) -> Iterator[BlockHash]:
        """Yield the key of every snapshot, next to evict first."""
        return (key for _, key in self._queue)

    def set_priority(self, node: SnapshotNode, priority: int) -> None:
        self._queue.discard(node.key)
        self._num_updates += 1
        self._queue.add(node.key, (priority, self._num_updates))

    def get_priority(self, node: SnapshotNode) -> int | None:
        rank = self._queue.get_rank(node.key)
        return None if rank is None else rank[0]

    def clear(self) -> None:
        self._queue.clear()

    @abstractmethod
    def on_insert(self, node: SnapshotNode, request: Request) -> None:
        """Set the priority of a snapshot that was just linked below its parent."""

    @abstractmethod
    def on_use(self, node: SnapshotNode) -> None:
        """A request resumed from this snapshot or still depends on it."""

    def on_prompt_completed(self, node: SnapshotNode) -> None:
        """The request whose prompt ends at this snapshot completed."""
        return

    def on_remove(self, node: SnapshotNode) -> None:
        """The snapshot was unlinked from its parent."""
        self._queue.discard(node.key)


class LRUSnapshotPolicy(SnapshotPolicy):
    """Evict superseded prompts and older decode snapshots first, then LRU."""

    SUPERSEDED = 0
    NORMAL = 1

    def on_insert(self, node: SnapshotNode, request: Request) -> None:
        self.set_priority(node, self.NORMAL)
        if node.num_tokens > request.num_prompt_tokens and not node.kv_only:
            # Keep the prompt and the latest decode snapshot; evict earlier ones first.
            assert node.parent is not None
            if node.parent.num_tokens <= request.num_prompt_tokens:
                self.on_use(node.parent)
            else:
                self._supersede(node.parent)

    def on_use(self, node: SnapshotNode) -> None:
        # The root is never evicted.
        if node.parent is not None:
            self.set_priority(node, self.NORMAL)

    def on_prompt_completed(self, node: SnapshotNode) -> None:
        previous = node.parent
        assert previous is not None
        if not previous.num_prompts:
            return
        # For consecutive prompts A → B → C, evict A first.
        oldest = previous.parent
        if oldest and oldest.num_prompts and len(oldest.children) == 1:
            self._supersede(oldest)
        # B only helps if C's last message is rewritten.
        if (
            node.num_prompts >= 3
            and len(previous.children) == 1
            and self._is_large(previous, node)
        ):
            self._supersede(previous)

    def on_remove(self, node: SnapshotNode) -> None:
        super().on_remove(node)
        assert node.parent is not None
        if not node.children and node.parent.children:
            # The surviving continuations still share this prefix.
            self.on_use(node.parent)

    def _supersede(self, node: SnapshotNode) -> None:
        if self.get_priority(node) == self.NORMAL:
            self.set_priority(node, self.SUPERSEDED)

    def _is_large(self, node: SnapshotNode, child: SnapshotNode) -> bool:
        """Whether evicting a snapshot frees much next to what a rewrite recomputes.

        The threshold, one block per 16 full attention blocks, is a heuristic.
        """
        full = sum(
            node.num_tokens // self.block_sizes[i] for i in self.full_context_ids
        )
        freed = sum(
            min(child.first_block[i], cdiv(node.num_tokens, size)) - node.first_block[i]
            for i, size in self.block_sizes.items()
        )
        return 16 * freed >= full
