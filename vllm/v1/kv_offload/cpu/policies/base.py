# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence

from vllm.v1.kv_offload.base import OffloadKey, ReqContext


def order_request_keys(
    key_groups: Sequence[Sequence[OffloadKey]], req_context: ReqContext
) -> list[OffloadKey]:
    """Return one head-to-tail order across all KV cache groups."""
    keys = [key for group in key_groups for key in group]
    positions = {
        key: position
        for key in keys
        if (position := req_context.get_offload_key_position(key)) is not None
    }
    if len(positions) == len(keys):
        keys.sort(key=positions.__getitem__)
    return keys


class ChunkStatus(ctypes.Structure):
    """Offloading status for a single chunk of KV data.
    Holds the following information:

    ref_cnt - the current number of transfers using this chunk as a source.
        A value of -1 indicates the chunk is not yet ready to be read.
    lease_cnt - the number of leases preferring to keep the chunk resident.
    chunk_id - index of the physical CPU buffer slot.
    ready_time - monotonic time at which the chunk became readable.
    last_demand_time - monotonic time of the last demand, or ready_time
        if there was none.
    ever_used - whether a GPU load or a peer demanded the chunk.
    invalidated - whether an invalidate hint dropped the chunk while it was
        in use; lookups miss it and it is removed once its transfers complete.
    """

    _fields_ = [
        ("ref_cnt", ctypes.c_int32),
        ("lease_cnt", ctypes.c_int32),
        ("chunk_id", ctypes.c_int64),
        ("ready_time", ctypes.c_double),
        ("last_demand_time", ctypes.c_double),
        ("ever_used", ctypes.c_bool),
        ("invalidated", ctypes.c_bool),
    ]

    def __init__(self, chunk_id: int):
        super().__init__()
        # initialize chunk as "not ready" (ref_cnt = -1)
        self.ref_cnt = -1
        self.chunk_id = chunk_id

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

    @abstractmethod
    def get(self, key: OffloadKey) -> ChunkStatus | None:
        """Find chunk in data structures. Returns None if not present."""

    @abstractmethod
    def insert(
        self, key: OffloadKey, chunk: ChunkStatus, req_context: ReqContext
    ) -> None:
        """Add a newly allocated chunk with the storing request's context.

        For ARC: also removes from ghost lists.
        """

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
        req_context: ReqContext,
    ) -> None:
        """Observe first accesses without allocating new chunks.

        Keys first observed here may not yet be resident. This hook can
        maintain prefix order during a request without committing the
        frequency access handled by `on_request_finished`.
        """
        return

    @abstractmethod
    def on_request_finished(
        self,
        key_groups: Sequence[Sequence[OffloadKey]],
        insertion_only_keys: set[OffloadKey],
        reused_keys: set[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        """Apply one request-scoped cache access in prefix order.

        `key_groups` contains keys observed for each KV cache group in
        head-to-tail order. `insertion_only_keys` and `reused_keys`
        distinguish chunks only created by this request from ready chunks it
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

    def mark_evictable(self, key: OffloadKey) -> None:
        """Called when a chunk's ref_cnt transitions to 0."""
        return

    def mark_non_evictable(self, key: OffloadKey) -> None:
        """Called when a chunk's ref_cnt transitions from 0."""
        return

    def key_order_snapshot(self) -> Callable[[], list[OffloadKey]]:
        """Copy the resident keys; the returned call orders them, MRU first.

        Lists the cache to a peer importing it. Only the copy runs under the
        manager lock; the returned call may run on another thread.
        """
        raise NotImplementedError(f"{type(self).__name__} cannot list its keys")
