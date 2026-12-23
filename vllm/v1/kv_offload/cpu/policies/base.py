# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence

from vllm.v1.kv_offload.base import OffloadKey, ReqContext


class ChunkStatus(ctypes.Structure):
    """Offloading status for a single chunk of KV data.
    Holds the following information:

    ref_cnt - the current number of transfers using this chunk as a source.
        A value of -1 indicates the chunk is not yet ready to be read.
    lease_cnt - the number of leases preferring to keep the chunk resident.
    chunk_id - index of the first physical CPU buffer slot.
    num_slots - physical slots owned by this key.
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
        ("num_slots", ctypes.c_int32),
        ("ready_time", ctypes.c_double),
        ("last_demand_time", ctypes.c_double),
        ("ever_used", ctypes.c_bool),
        ("invalidated", ctypes.c_bool),
    ]

    def __init__(self, chunk_id: int, num_slots: int = 1):
        super().__init__()
        # initialize chunk as "not ready" (ref_cnt = -1)
        self.ref_cnt = -1
        self.chunk_id = chunk_id
        self.num_slots = num_slots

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
        self,
        key: OffloadKey,
        chunk: ChunkStatus,
        position: int | None,
        req_context: ReqContext | None,
    ) -> None:
        """Add a newly allocated chunk with the storing request's context.

        `position` is the key's end-token position in that request, if known;
        it is `None` when no position is available. `req_context` is `None`
        for a store that belongs to no request
        (`StoreTrigger.ON_OVERWRITE`).

        For ARC: also removes from ghost lists.
        """

    @abstractmethod
    def remove(self, key: OffloadKey) -> None:
        """Remove a chunk (used to clean up after a failed store)."""

    def on_store_miss(
        self, keys: Iterable[OffloadKey], req_context: ReqContext | None
    ) -> None:
        """Observe store misses before their cache entries are inserted.

        req_context is None for a store after the request finishes
        (StoreTrigger.ON_OVERWRITE).
        Policies may override this hook when a miss has distinct semantics,
        such as ARC adapting to a ghost-list hit.
        """
        return

    def on_request_access(
        self,
        keys: Iterable[OffloadKey],
        positions: Mapping[OffloadKey, int],
        req_context: ReqContext | None,
    ) -> None:
        """Observe first accesses without allocating new chunks.

        Keys first observed here may not yet be resident. This hook can
        maintain prefix order during a request without committing the
        frequency access handled by `on_request_finished`. `positions` holds
        the end-token positions the request has for these keys.

        req_context is None for a request-free store, such as
        `StoreTrigger.ON_OVERWRITE`, which runs when the KV cache hands a
        block to a new owner, often after the storing request finished. Such a
        store has no request rank.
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
        changes frequency but a first store and pending observations do not.
        """

    @abstractmethod
    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        """Evict keys owning at least n slots, skipping any in protected.

        Built-in policies prefer eligible non-retained chunks, falling back
        to eligible retained chunks if needed. Retention is optional for
        external policies.

        Returns a list of (key, chunk) for the evicted chunks,
        or None if n slots cannot be reclaimed. The operation is atomic:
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
