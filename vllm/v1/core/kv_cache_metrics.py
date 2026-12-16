# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV cache metrics tracking."""

import random
import time
from collections import deque
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import KVCacheBlock

from vllm.v1.metrics.stats import KVCacheEvictionEvent

# Label for a block whose KV cache group kind is not known to the collector.
UNKNOWN_KV_CACHE_KIND = "unknown"


class BlockMetricsState:
    """Tracks lifecycle metrics for a single KV cache block."""

    __slots__ = ("birth_time_ns", "last_access_ns", "access_history", "group_id")

    def __init__(self, group_id: int = -1):
        now_ns = time.monotonic_ns()
        self.birth_time_ns = now_ns
        self.last_access_ns = now_ns
        # Bounded to prevent unbounded growth if a block is accessed many times.
        self.access_history: deque[int] = deque(maxlen=4)
        # KV cache group that cached the block, -1 if unknown.
        self.group_id = group_id

    def record_access(self) -> None:
        now_ns = time.monotonic_ns()
        self.last_access_ns = now_ns
        self.access_history.append(now_ns)

    def record_release(self) -> None:
        """The last reference was dropped: idle time starts now. Not a reuse."""
        self.last_access_ns = time.monotonic_ns()

    def get_lifetime_seconds(self) -> float:
        now_ns = time.monotonic_ns()
        return (now_ns - self.birth_time_ns) / 1e9

    def get_idle_time_seconds(self) -> float:
        now_ns = time.monotonic_ns()
        return (now_ns - self.last_access_ns) / 1e9

    def get_reuse_gaps_seconds(self) -> list[float]:
        if len(self.access_history) < 2:
            return []
        history = list(self.access_history)
        return [(history[i] - history[i - 1]) / 1e9 for i in range(1, len(history))]


class KVCacheMetricsCollector:
    """Collects KV cache residency metrics with sampling.

    Only blocks that enter the prefix cache (get a block hash) are sampled:
    a block that is never hashed can never be hit, so its time in the pool says
    nothing about how long cached prefixes survive. Sampling at hash time also
    excludes the sliding-window and state blocks that `cache_full_blocks`
    masks out, which are recycled within a step and otherwise dominate the
    samples of hybrid models.

    Each sample carries the kind of its KV cache group (see
    `set_group_kinds`), so the residency of full-attention blocks can be read
    apart from that of sliding-window or Mamba blocks.
    """

    def __init__(
        self,
        sample_rate: float = 0.01,
        group_kinds: Sequence[str] | None = None,
    ):
        assert 0 < sample_rate <= 1.0, (
            f"sample_rate must be in (0, 1.0], got {sample_rate}"
        )
        self.sample_rate = sample_rate
        # Kind of each KV cache group, by group id.
        self.group_kinds: tuple[str, ...] = tuple(group_kinds or ())

        self.block_metrics: dict[int, BlockMetricsState] = {}

        self._eviction_events: list[KVCacheEvictionEvent] = []

    def set_group_kinds(self, group_kinds: Sequence[str]) -> None:
        """Set the kind label of each KV cache group, indexed by group id."""
        self.group_kinds = tuple(group_kinds)

    def get_group_kind(self, group_id: int) -> str:
        if 0 <= group_id < len(self.group_kinds):
            return self.group_kinds[group_id]
        return UNKNOWN_KV_CACHE_KIND

    def should_sample_block(self) -> bool:
        return random.random() < self.sample_rate

    def on_block_cached(self, block: "KVCacheBlock", group_id: int) -> None:
        """A block got its first prefix-cache hash: maybe start sampling it.

        A block already sampled keeps its state, so a partial-to-full
        promotion or a second hash on the same block is not a new birth.
        """
        if block.block_id in self.block_metrics:
            return
        if self.should_sample_block():
            self.block_metrics[block.block_id] = BlockMetricsState(group_id)

    def on_block_moved(self, src: "KVCacheBlock", dst: "KVCacheBlock") -> None:
        """The prefix-cache entries of `src` now point at `dst`."""
        metrics = self.block_metrics.pop(src.block_id, None)
        if metrics is not None:
            self.block_metrics[dst.block_id] = metrics

    def on_block_accessed(self, block: "KVCacheBlock") -> None:
        metrics = self.block_metrics.get(block.block_id)
        if metrics:
            metrics.record_access()

    def on_block_released(self, block: "KVCacheBlock") -> None:
        """The block's last reference was dropped and it is now evictable."""
        metrics = self.block_metrics.get(block.block_id)
        if metrics:
            metrics.record_release()

    def on_block_evicted(self, block: "KVCacheBlock") -> None:
        metrics = self.block_metrics.pop(block.block_id, None)
        if not metrics:
            return

        lifetime = metrics.get_lifetime_seconds()
        idle_time = metrics.get_idle_time_seconds()
        reuse_gaps = tuple(metrics.get_reuse_gaps_seconds())

        self._eviction_events.append(
            KVCacheEvictionEvent(
                lifetime_seconds=lifetime,
                idle_seconds=idle_time,
                reuse_gaps_seconds=reuse_gaps,
                kv_cache_kind=self.get_group_kind(metrics.group_id),
            )
        )

    def reset(self) -> None:
        """Clear all state on cache reset."""
        self.block_metrics.clear()
        self._eviction_events.clear()

    def drain_events(self) -> list[KVCacheEvictionEvent]:
        events = self._eviction_events
        self._eviction_events = []
        return events
