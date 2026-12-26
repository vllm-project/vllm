# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import msgspec

from vllm.v1.kv_offload.base import OffloadKey, ReqContext


class ChunkStatus(
    msgspec.Struct,
    gc=False,  # type: ignore[call-arg]
):
    """Offloading status for a single chunk of KV data.
    Holds the following information:

    chunk_id - index of the physical CPU buffer slot.
    ref_cnt - the current number of transfers using this chunk as a source.
        A value of -1 indicates the chunk is not yet ready to be read.
    lease_cnt - the number of leases preferring to keep the chunk resident.
    ready_time - monotonic time at which the chunk became readable.
    last_demand_time - monotonic time of the last demand, or ready_time
        if there was none.
    ever_used - whether a GPU load or a peer demanded the chunk.
    invalidated - whether an invalidate hint dropped the chunk while it was
        in use; lookups miss it and it is removed once its transfers complete.

    One is kept per cached CPU chunk, so it is untracked by the cyclic GC:
    keep fields free of tracked containers.
    """

    chunk_id: int
    ref_cnt: int = -1
    lease_cnt: int = 0
    ready_time: float = 0.0
    last_demand_time: float = 0.0
    ever_used: bool = False
    invalidated: bool = False

    @property
    def retained(self) -> bool:
        """Return whether this chunk has an active retention lease."""
        return self.lease_cnt > 0

    @property
    def is_ready(self) -> bool:
        """Returns whether the chunk is ready to be read."""
        return self.ref_cnt >= 0


class CachePolicy(ABC):
    """Encapsulates both chunk organization (data structures) and replacement
    decisions (which chunk to evict). LRU and ARC differ in both dimensions —
    ARC's ghost lists and target_t1_size live at the intersection of storage
    and eviction, so they cannot be separated cleanly.
    """

    def __init__(self, cache_capacity: int) -> None:
        self.cache_capacity = cache_capacity

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # An inherited batch insert would bypass an overridden insert().
        if "insert" in cls.__dict__ and "insert_batch" not in cls.__dict__:
            cls.insert_batch = CachePolicy.insert_batch  # type: ignore[method-assign]

    @abstractmethod
    def get(self, key: OffloadKey) -> ChunkStatus | None:
        """Find chunk in data structures. Returns None if not present."""

    @abstractmethod
    def insert(
        self,
        key: OffloadKey,
        chunk: ChunkStatus,
        position: int | None,
        req_context: ReqContext,
    ) -> None:
        """Add a newly allocated chunk with the storing request's context.

        `position` is the key's end-token position in that request, if known.

        For ARC: also removes from ghost lists.
        """

    def insert_batch(
        self,
        keys: Sequence[OffloadKey],
        chunks: Sequence[ChunkStatus],
        positions: Mapping[OffloadKey, int],
        req_context: ReqContext,
    ) -> None:
        """Add a batch of newly allocated chunks for one request."""
        for key, chunk in zip(keys, chunks):
            self.insert(key, chunk, positions.get(key), req_context)

    @abstractmethod
    def remove(self, key: OffloadKey) -> None:
        """Remove a chunk (used to clean up after a failed store)."""

    def on_store_miss(
        self, keys: Iterable[OffloadKey], req_context: ReqContext
    ) -> None:
        """Observe store misses before their cache entries are inserted.

        Policies may override this hook when a miss has distinct semantics,
        such as ARC adapting to a ghost-list hit.
        """
        return

    def on_request_access(
        self,
        keys: Iterable[OffloadKey],
        positions: Mapping[OffloadKey, int],
        req_context: ReqContext,
    ) -> None:
        """Observe first accesses without allocating new chunks.

        Keys first observed here may not yet be resident. This hook can
        maintain prefix order during a request without committing the
        frequency access handled by `on_request_finished`. `positions` holds
        the end-token positions the request has for these keys.
        """
        return

    @abstractmethod
    def on_request_finished(
        self,
        keys: Sequence[OffloadKey],
        reused_keys: set[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        """Apply one request-scoped cache access in prefix order.

        `keys` contains the keys the request observed, in head-to-tail order
        across all KV cache groups. `reused_keys` holds the ready chunks it
        actually reused, which matters for policies such as ARC where reuse
        changes frequency but insertion and pending observations do not.
        """

    @abstractmethod
    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        """Evict exactly n chunks, skipping any in protected.

        Built-in policies prefer eligible non-retained chunks, falling back
        to eligible retained chunks if needed. Retention is optional for
        external policies.

        Returns a list of (key, chunk) for the evicted chunks,
        or None if n evictions cannot be satisfied. The operation is atomic:
        if None is returned, no state changes are made.

        For ARC: ghost list cleanup (trimming to cache_capacity) is performed
        at the end of a successful eviction.
        """

    @abstractmethod
    def clear(self) -> None:
        """Remove ALL chunks regardless of ref_cnt.

        Ghost lists and adaptive state are also reset.
        """

    def on_retention_changed(self, key: OffloadKey, retained: bool) -> None:
        """Called whenever a resident chunk gains its first lease or loses its last."""
        return

    def mark_evictable(self, keys: Iterable[OffloadKey]) -> None:
        """Called when the ref_cnt of each chunk transitions to 0.

        `keys` may arrive in any order. A policy that needs an order sorts them.
        """
        return

    def mark_non_evictable(self, key: OffloadKey) -> None:
        """Called when a chunk's ref_cnt transitions from 0."""
        return
