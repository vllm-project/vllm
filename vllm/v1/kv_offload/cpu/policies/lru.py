# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from itertools import chain

from typing_extensions import override

from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.cpu.policies.base import (
    CachePolicy,
    ChunkStatus,
)
from vllm.v1.kv_offload.cpu.policies.eviction_index import EvictionIndex

_Rank = tuple[int, int]
_IndexEntry = tuple[_Rank, OffloadKey]

# Clock source for touch keep-alive pin expiry. Module-level so tests can
# drive expiry deterministically with a fake clock.
_now: Callable[[], float] = time.monotonic


class LRUCachePolicy(CachePolicy):
    """LRU caching policy with logical recency independent of transfer pinning.

    Eviction takes unretained chunks before retained chunks, in increasing
    (rank, key) order within each class. Recency can be updated while pinned;
    when it later becomes evictable, it is ordered by the rank assigned by the
    request rather than by its transfer-completion time.

    Active requests share a provisional rank across batches, ordered by token
    position so tails precede heads. Finalization commits the request's recency.

    A use is indicated by,
     - First time the key is added (store).
     - A request-scoped access.

    Each evictable chunk is indexed exactly once, under its current retention
    class and rank. Updates avoid full rebuilds of the eviction order.

    Optionally supports "touch keep-alive": when the manager reports a
    load of a chunk that is already resident (a real hit), the chunk is
    pinned against eviction for `touch_keepalive_s` seconds. This protects
    an idle but recently-hit prefix from being evicted solely because other
    requests keep re-ranking their own histories above it. The total number
    of pins is capped at `touch_keepalive_max_fraction` of the cache
    capacity (oldest pins released first), and eviction never stalls: when
    fewer than the requested number of unpinned victims exist, evict()
    falls back to the plain order. Recency accounting is unchanged by this
    feature: a hit's recency is recorded by on_request_access and
    on_request_finished, with or without keep-alive.
    """

    def __init__(
        self,
        cache_capacity: int,
        touch_keepalive_s: float | None = None,
        touch_keepalive_max_fraction: float = 0.25,
    ):
        super().__init__(cache_capacity)
        self.chunks: dict[OffloadKey, ChunkStatus] = {}
        self._ranks: dict[OffloadKey, _Rank] = {}
        # Record the indexed class so a lease change can remove the old entry.
        self._evictable: dict[OffloadKey, bool] = {}
        self._indexes: tuple[EvictionIndex[_Rank], EvictionIndex[_Rank]] = (
            EvictionIndex(),
            EvictionIndex(),
        )  # unretained, retained
        self._next_rank = 0
        # Provisional rank of each unfinished request, by req_id.
        self._request_ranks: dict[str, int] = {}
        # --- touch keep-alive (opt-in; disabled unless touch_keepalive_s > 0)
        self._touch_keepalive_s: float | None = (
            touch_keepalive_s
            if touch_keepalive_s is not None and touch_keepalive_s > 0
            else None
        )
        self._touch_keepalive_max_fraction: float = touch_keepalive_max_fraction
        # key -> pin expiry timestamp, ordered oldest pin first.
        # Always empty when keep-alive is disabled.
        self._pins: OrderedDict[OffloadKey, float] = OrderedDict()
        self._max_pinned: int = (
            max(1, int(cache_capacity * self._touch_keepalive_max_fraction))
            if self._touch_keepalive_s is not None
            else 0
        )

    @property
    def num_pinned(self) -> int:
        """Number of chunks currently protected by an active keep-alive pin."""
        return len(self._pins)

    def _get_request_rank(self, req_context: ReqContext) -> int:
        rank = self._request_ranks.get(req_context.req_id)
        if rank is None:
            self._next_rank += 1
            rank = self._request_ranks[req_context.req_id] = self._next_rank
        return rank

    def _unindex(self, key: OffloadKey) -> None:
        retained = self._evictable.pop(key, None)
        if retained is not None:
            self._indexes[retained].discard(key)

    def _push_evictable(self, key: OffloadKey) -> None:
        """Index an evictable key using its current lease state."""
        self._unindex(key)
        retained = self.chunks[key].retained
        self._evictable[key] = retained
        self._indexes[retained].add(key, self._ranks[key])

    def _update_recency(self, keys: Iterable[OffloadKey]) -> None:
        for key in keys:
            if key not in self.chunks:
                continue
            self._next_rank += 1
            rank = (self._next_rank, 0)
            self._ranks[key] = rank
            retained = self._evictable.get(key)
            if retained is not None:
                index = self._indexes[retained]
                index.discard(key)
                # A fresh rank sorts after every indexed rank.
                index.tail[key] = rank

    def _iter_evictable(self) -> Iterator[_IndexEntry]:
        return chain.from_iterable(self._indexes)

    @override
    def get(self, key: OffloadKey) -> ChunkStatus | None:
        return self.chunks.get(key)

    @override
    def insert(
        self,
        key: OffloadKey,
        chunk: ChunkStatus,
        position: int | None,
        req_context: ReqContext,
    ) -> None:
        self.chunks[key] = chunk
        if position is None:
            self._next_rank += 1
            self._ranks[key] = (self._next_rank, 0)
        else:
            self._ranks[key] = (self._get_request_rank(req_context), -position)
        if chunk.ref_cnt == 0:
            self._push_evictable(key)

    @override
    def remove(self, key: OffloadKey) -> None:
        del self.chunks[key]
        self._ranks.pop(key, None)
        self._pins.pop(key, None)
        self._unindex(key)

    @override
    def touch(self, keys: Iterable[OffloadKey]) -> None:
        """Observe a hit on resident keys: (re)arm their keep-alive pins.

        Called by the manager when a request loads chunks that are already
        resident. With keep-alive enabled, re-pinning refreshes the expiry
        and moves the pin to the newest position (released last under the
        cap). With keep-alive disabled this is a no-op. Recency is not
        changed here; the manager records a hit's recency through
        on_request_access / on_request_finished either way.
        """
        if self._touch_keepalive_s is None:
            return
        now = _now()
        for key in reversed(list(keys)):
            if key in self.chunks:
                self._pins[key] = now + self._touch_keepalive_s
                self._pins.move_to_end(key)
        self._enforce_pin_cap(now)

    @override
    def on_request_access(
        self,
        keys: Iterable[OffloadKey],
        positions: Mapping[OffloadKey, int],
        req_context: ReqContext,
    ) -> None:
        request_rank = self._get_request_rank(req_context)
        # Increasing ranks append to the index tail.
        ranked = sorted(
            (-position, key)
            for key in keys
            if (position := positions.get(key)) is not None and key in self.chunks
        )
        for neg_position, key in ranked:
            # All batches share one request rank; later positions precede
            # earlier ones without revisiting the already observed prefix.
            rank = (request_rank, neg_position)
            if self._ranks[key] >= rank:
                continue
            self._ranks[key] = rank
            retained = self._evictable.get(key)
            if retained is not None:
                index = self._indexes[retained]
                index.discard(key)
                index.add(key, rank)

    @override
    def on_request_finished(
        self,
        keys: Sequence[OffloadKey],
        reused_keys: set[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        del reused_keys
        self._request_ranks.pop(req_context.req_id, None)
        self._update_recency(reversed(keys))

    @override
    def clear(self) -> None:
        self.chunks.clear()
        self._ranks.clear()
        self._evictable.clear()
        for index in self._indexes:
            index.clear()
        self._next_rank = 0
        self._request_ranks.clear()
        self._pins.clear()

    @override
    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        if n <= 0:
            return []

        now = _now() if self._touch_keepalive_s is not None else 0.0
        self._prune_expired_pins(now)
        selected = self._select_victims(n, protected, now)
        if selected is None and self._pins:
            # Keep-alive pins leave fewer than n unpinned victims. Fall back
            # to the plain order so eviction never stalls.
            selected = self._select_victims(n, protected, None)
        if selected is None:
            return None

        candidates: list[tuple[OffloadKey, ChunkStatus]] = []
        for key in selected:
            chunk = self.chunks[key]
            self._unindex(key)
            del self.chunks[key]
            del self._ranks[key]
            self._pins.pop(key, None)
            candidates.append((key, chunk))
        return candidates

    def _select_victims(
        self,
        n: int,
        protected: set[OffloadKey],
        now: float | None,
    ) -> list[OffloadKey] | None:
        selected: list[OffloadKey] = []
        for _, key in self._iter_evictable():
            if key in protected:
                continue
            if now is not None and self._is_pinned(key, now):
                continue
            selected.append(key)
            if len(selected) == n:
                return selected
        return None

    @override
    def on_retention_changed(self, key: OffloadKey, retained: bool) -> None:
        previous = self._evictable.get(key)
        if previous is None or previous == retained:
            return
        self._indexes[previous].discard(key)
        self._evictable[key] = retained
        self._indexes[retained].add(key, self._ranks[key])

    @override
    def mark_evictable(self, keys: Iterable[OffloadKey]) -> None:
        # chunks can become evictable when,
        # store completes - i.e. ref_cnt -1 -> 0 # not in evictable list
        # all loads complete - i.e ref_cnt 1 -> 0  # not in evictable list
        # Increasing ranks append to the index tail.
        for key in sorted(keys, key=lambda k: (self._ranks[k], k)):
            self._push_evictable(key)

    @override
    def mark_non_evictable(self, key: OffloadKey) -> None:
        # key must have been evictable before it was pinned.
        retained = self._evictable.pop(key)
        self._indexes[retained].discard(key)

    def _is_pinned(self, key: OffloadKey, now: float) -> bool:
        expiry = self._pins.get(key)
        return expiry is not None and expiry > now

    def _prune_expired_pins(self, now: float) -> None:
        # _pins is ordered by expiry ascending, so expired pins sit at the
        # front and can be popped until the first unexpired one.
        while self._pins:
            key, expiry = next(iter(self._pins.items()))
            if expiry > now:
                break
            del self._pins[key]

    def _enforce_pin_cap(self, now: float) -> None:
        self._prune_expired_pins(now)
        while len(self._pins) > self._max_pinned:
            self._pins.popitem(last=False)  # release the oldest pin first
