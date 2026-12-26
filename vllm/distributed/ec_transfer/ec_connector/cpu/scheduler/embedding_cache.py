# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EmbeddingCache — named-entry block cache with FIFO eviction.

Manages a fixed pool of block IDs keyed by content identity (mm_hash).
Entries transition through: not-ready → ready (evictable) → pinned.
Eviction targets ready + unpinned entries in FIFO order. `reset` drops the
evictable entries and marks held ones stale: a stale entry is never ready and
is dropped as soon as its in-flight transfer releases it.
When events are enabled, entries report `ECStored` once ready and `ECRemoved`
once evicted, with `medium="CPU"`. `reset` discards queued events and reports
none for the entries it drops, now or on release: the scheduler's
`AllECCleared` for the same reset covers them.

All public methods are thread-safe.
"""

import threading
from collections import OrderedDict
from collections.abc import Set

from vllm.distributed.ec_transfer.ec_events import (
    ECCacheEvent,
    ECRemoved,
    ECStored,
)
from vllm.distributed.kv_events import MEDIUM_CPU


class CacheEntry:
    """A single cache entry. Read `.block_ids`, `.shape`, `.ready` and `.stale`
    freely; mutations only through EmbeddingCache methods.

    `shape` is the encoder output the blocks hold, so a load can restore it
    without knowing how wide this model's encoder output is.
    """

    __slots__ = ("block_ids", "shape", "_pin_count", "_stale")

    def __init__(
        self, block_ids: tuple[int, ...], shape: tuple[int, int] | None = None
    ) -> None:
        self.block_ids = block_ids
        self.shape = shape
        self._pin_count = -1  # not ready
        self._stale = False  # held across a reset; never served again

    @property
    def ready(self) -> bool:
        return self._pin_count >= 0 and not self._stale

    @property
    def stale(self) -> bool:
        return self._stale

    @property
    def evictable(self) -> bool:
        return self._pin_count == 0

    def mark_ready(self):
        self._pin_count = 0

    def pin(self):
        self._pin_count += 1


class EmbeddingCache:
    """Fixed-size block cache with FIFO eviction.

    Entries are keyed by content identity (e.g. mm_hash). Blocks are
    allocated from a free-set; when space is needed, ready + unpinned
    entries are evicted oldest-first.

    The caller is responsible for deciding *when* to call `mark_ready`
    (e.g. after enough engine steps have elapsed for the worker to have
    completed the write).
    """

    def __init__(self, num_blocks: int, enable_events: bool = False) -> None:
        self._num_blocks = num_blocks
        self._enable_events = enable_events
        # Stores and evictions since the last take_events() call.
        self._events: list[ECCacheEvent] = []
        self._lock = threading.Lock()
        # Available block IDs, LIFO stack.
        self._free_blocks: list[int] = list(range(num_blocks))
        # Key → live entry (all states: not-ready, ready, pinned).
        self._entries: dict[str, CacheEntry] = {}
        # Ready + unpinned entries in insertion order (FIFO eviction).
        self._entries_free_list: OrderedDict[str, None] = OrderedDict()
        # Total blocks reclaimable via eviction (fail-fast check).
        self._evictable_block_count: int = 0
        # Key -> (block count, request references). A reserved key is either
        # backed by an entry or charged against reclaimable blocks.
        self._reservations: dict[str, tuple[int, int]] = {}
        self._reserved_missing_blocks = 0
        self._num_unready = 0

    def reserve(self, required: dict[str, int]) -> bool:
        """Reserve a set of keys as a unit, sharing existing reservations."""
        with self._lock:
            extra_blocks = 0
            for key, blocks in required.items():
                if key not in self._reservations:
                    entry = self._entries.get(key)
                    if entry is None or entry.evictable:
                        extra_blocks += blocks
            available = len(self._free_blocks) + self._evictable_block_count
            if extra_blocks > available - self._reserved_missing_blocks:
                return False

            for key, blocks in required.items():
                reserved, refs = self._reservations.get(key, (blocks, 0))
                self._reservations[key] = (reserved, refs + 1)
                if refs == 0:
                    entry = self._entries.get(key)
                    if entry is None:
                        self._reserved_missing_blocks += blocks
                    elif entry.ready:
                        self._pin(key, entry)
            return True

    def release_reservation(self, key: str) -> None:
        """Release one request's reference independently of any DMA or load."""
        with self._lock:
            blocks, refs = self._reservations[key]
            if refs > 1:
                self._reservations[key] = (blocks, refs - 1)
                return
            del self._reservations[key]
            entry = self._entries.get(key)
            if entry is None:
                self._reserved_missing_blocks -= blocks
            elif entry.ready:
                # Only a live ready entry carries this reservation's
                # admission pin (taken at reserve time or at mark_ready).
                # A stale entry never does: the scheduler releases every
                # admission claim before the cache stales its entries, so a
                # reservation on a stale entry was acquired after the reset
                # and never pinned. Its physical pins belong to in-flight
                # loads and are released by their own completion paths.
                self._unpin(key, entry)

    def get(self, key: str) -> CacheEntry | None:
        """Return the entry for *key*, or None if not present."""
        with self._lock:
            return self._entries.get(key)

    def has_held_entries(self) -> bool:
        """True if any entry is not-ready or pinned (an in-flight transfer).

        Held entries are exactly those absent from the eviction free list, so
        they represent saves awaiting mark_ready or loads awaiting unpin.
        """
        with self._lock:
            return len(self._entries) != len(self._entries_free_list)

    def has_unready_entries(self, *, excluding: Set[str] | None = None) -> bool:
        """Report unready entries outside the supplied set."""
        with self._lock:
            if not excluding:
                return self._num_unready > 0
            excluded_unready = sum(
                (entry := self._entries.get(key)) is not None and entry._pin_count == -1
                for key in excluding
            )
            return self._num_unready > excluded_unready

    def alloc(
        self, key: str, n_blocks: int, shape: tuple[int, int] | None = None
    ) -> CacheEntry | None:
        """Allocate *n_blocks* for *key*, evicting as needed.

        The entry starts not-ready. Returns None if there is not enough
        space even after evicting all evictable entries.
        """
        with self._lock:
            assert key not in self._entries, (
                f"EmbeddingCache: duplicate alloc for {key!r}"
            )
            assert n_blocks <= self._num_blocks, (
                f"EmbeddingCache: {n_blocks} blocks requested but capacity "
                f"is {self._num_blocks}"
            )
            reserved, _ = self._reservations.get(key, (0, 0))
            if reserved and reserved != n_blocks:
                raise ValueError(
                    f"Cache allocation differs from reservation for {key!r}"
                )
            available = len(self._free_blocks) + self._evictable_block_count
            if n_blocks > available - self._reserved_missing_blocks + reserved:
                return None
            self._evict_until(n_blocks)
            # Canonical ascending order: keeps a freed entry's blocks contiguous
            # in the free list when it is evicted, and lets consumers detect
            # which of an entry's blocks are adjacent.
            block_ids = tuple(sorted(self._free_blocks.pop() for _ in range(n_blocks)))
            entry = CacheEntry(block_ids, shape)
            self._entries[key] = entry
            self._reserved_missing_blocks -= reserved
            self._num_unready += 1
            return entry

    def mark_ready(self, key: str) -> None:
        """Mark an entry as ready (data is CPU-visible)."""
        with self._lock:
            entry = self._entries[key]
            if entry._stale:
                # Not-ready when reset ran: drop it now that its write landed.
                # A ready one is still pinned and dropped by its last unpin.
                if entry._pin_count == -1:
                    self._num_unready -= 1
                    self._drop(key)
                return
            assert entry._pin_count == -1, (
                f"EmbeddingCache: mark_ready on already-ready entry {key!r}"
            )
            self._num_unready -= 1
            entry.mark_ready()
            if key in self._reservations:
                entry.pin()
            else:
                self._entries_free_list[key] = None
                self._evictable_block_count += len(entry.block_ids)
            # A not-ready entry cannot be loaded yet, so it is announced only
            # once its data is CPU-visible.
            if self._enable_events:
                self._events.append(ECStored([key], MEDIUM_CPU))

    def pins_to_release_for_allocation(
        self, n_blocks: int, releasable: dict[str, int]
    ) -> set[str]:
        """Find entries whose supplied pins can make a failed allocation fit."""
        with self._lock:
            needed = n_blocks - len(self._free_blocks) - self._evictable_block_count
            eligible = [
                (key, len(entry.block_ids))
                for key, count in releasable.items()
                if (entry := self._entries[key])._pin_count == count
            ]
            single = min(
                ((key, size) for key, size in eligible if size >= needed),
                key=lambda item: item[1],
                default=None,
            )
            keys: set[str] = set()
            reclaimed = 0
            for key, size in eligible:
                keys.add(key)
                reclaimed += size
                if reclaimed >= needed:
                    # Prefer one victim when it also frees no more blocks.
                    if single is not None and single[1] <= reclaimed:
                        return {single[0]}
                    return keys
            return set()

    def take_events(self) -> list[ECCacheEvent]:
        """Take the cache events recorded since the last call."""
        with self._lock:
            events = self._events
            self._events = []
            return events

    def pin(self, key: str) -> None:
        """Pin an entry (prevent eviction)."""
        with self._lock:
            entry = self._entries[key]
            assert entry.ready, f"EmbeddingCache: pin of not-ready entry {key!r}"
            self._pin(key, entry)

    def _pin(self, key: str, entry: CacheEntry) -> None:
        if entry.evictable:
            del self._entries_free_list[key]
            self._evictable_block_count -= len(entry.block_ids)
        entry.pin()

    def pin_if_ready(self, key: str) -> CacheEntry | None:
        """Atomically pin *key* if present and ready; return its entry.

        Returns None when the key is absent. An entry returned with `ready`
        False was not pinned: its save is still in flight, which the producer
        reports differently from a miss because such a read can be retried.
        """
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or not entry.ready:
                return entry
            self._pin(key, entry)
            return entry

    def unpin(self, key: str) -> None:
        """Unpin an entry. Asserts currently pinned."""
        with self._lock:
            self._unpin(key, self._entries[key])

    def _unpin(self, key: str, entry: CacheEntry) -> None:
        assert entry._pin_count > 0, f"EmbeddingCache: unpin of unpinned entry {key!r}"
        entry._pin_count -= 1
        if entry._pin_count == 0 and entry._stale:
            self._drop(key)
        elif entry._pin_count == 0:
            self._entries_free_list[key] = None
            self._evictable_block_count += len(entry.block_ids)

    def discard(self, key: str) -> None:
        """Remove a not-ready in-flight entry, returning its blocks to the pool.

        Used when an in-flight fill (e.g. a NIXL READ) fails before the entry
        is marked ready. Asserts the entry is present and not ready — ready or
        pinned entries are reclaimed through eviction/unpin, not discard.
        """
        with self._lock:
            entry = self._entries[key]
            assert entry._pin_count == -1, (
                f"EmbeddingCache: discard of ready/pinned entry {key!r}"
            )
            del self._entries[key]
            self._num_unready -= 1
            self._free_blocks.extend(entry.block_ids)
            reserved, _ = self._reservations.get(key, (0, 0))
            self._reserved_missing_blocks += reserved

    def reset(self) -> None:
        """Stop serving every entry, e.g. after a model weight update.

        Ready, unpinned entries are freed now. Entries held by an in-flight
        transfer keep their blocks, since a copy may still touch them, but are
        marked stale: they are never ready again and are dropped when the
        transfer releases them (mark_ready, last unpin, or discard).
        Queued events are discarded and none are reported for the dropped
        entries: the scheduler publishes `AllECCleared` for the same reset, and
        a pre-reset event published after it would announce a stale entry.

        Callers must release every admission claim before resetting (the
        scheduler does): `release_reservation` only unpins a live ready entry,
        so a reservation that survives into a stale entry must be one acquired
        after the reset, which never pinned and must not release the physical
        pin an in-flight load still holds.
        """
        with self._lock:
            # Enforce the caller contract: every admission claim is released
            # before the reset, so no reservation can silently survive into a
            # stale entry it never pinned, and no missing-block charge can
            # outlive the reservation that created it.
            assert not self._reservations, (
                f"EmbeddingCache: reset with live reservations: {self._reservations}"
            )
            assert self._reserved_missing_blocks == 0, (
                "EmbeddingCache: reset with outstanding missing-block charge: "
                f"{self._reserved_missing_blocks}"
            )
            self._events.clear()
            for key in self._entries_free_list:
                self._free_blocks.extend(self._entries.pop(key).block_ids)
            self._entries_free_list.clear()
            self._evictable_block_count = 0
            for entry in self._entries.values():
                entry._stale = True

    def _drop(self, key: str) -> None:
        """Remove a held entry and free its blocks. Lock held."""
        self._free_blocks.extend(self._entries.pop(key).block_ids)
        # A reservation acquired while this entry was held counted no missing
        # blocks; restore the charge now that the entry is gone, so a later
        # alloc for the same key consumes it exactly once and a release
        # returns it — the same contract as `discard` for a failed fill.
        reserved, _ = self._reservations.get(key, (0, 0))
        self._reserved_missing_blocks += reserved

    def _evict_until(self, n_blocks: int) -> None:
        """Evict ready+unpinned entries FIFO until enough space. Lock held."""
        while len(self._free_blocks) < n_blocks:
            key, _ = self._entries_free_list.popitem(last=False)
            entry = self._entries.pop(key)
            self._evictable_block_count -= len(entry.block_ids)
            self._free_blocks.extend(entry.block_ids)
            if self._enable_events:
                self._events.append(ECRemoved([key], MEDIUM_CPU))
