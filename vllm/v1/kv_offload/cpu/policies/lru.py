# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Container, Iterable, Iterator, Mapping, Sequence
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
    """

    def __init__(self, cache_capacity: int):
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
        chunks = self.chunks
        ranks = self._ranks
        evictable = self._evictable
        indexes = self._indexes
        next_rank = self._next_rank
        for key in keys:
            if key not in chunks:
                continue
            next_rank += 1
            rank = (next_rank, 0)
            ranks[key] = rank
            retained = evictable.get(key)
            if retained is not None:
                index = indexes[retained]
                index.discard(key)
                # A fresh rank sorts after every indexed rank.
                index.tail[key] = rank
        self._next_rank = next_rank

    def _iter_evictable(self) -> Iterator[_IndexEntry]:
        return chain.from_iterable(self._indexes)

    @override
    def get(self, key: OffloadKey) -> ChunkStatus | None:
        return self.chunks.get(key)

    @override
    def insert(
        self,
        keys: Sequence[OffloadKey],
        chunks: Sequence[ChunkStatus],
        positions: Mapping[OffloadKey, int],
        req_context: ReqContext,
    ) -> None:
        chunks_map = self.chunks
        ranks = self._ranks
        positions_get = positions.get
        req_rank: int | None = None
        next_rank = self._next_rank
        for key, chunk in zip(keys, chunks):
            chunks_map[key] = chunk
            position = positions_get(key)
            if position is None:
                next_rank += 1
                ranks[key] = (next_rank, 0)
            else:
                if req_rank is None:
                    req_id = req_context.req_id
                    req_rank = self._request_ranks.get(req_id)
                    if req_rank is None:
                        next_rank += 1
                        req_rank = next_rank
                        self._request_ranks[req_id] = req_rank
                ranks[key] = (req_rank, -position)
            if chunk.ref_cnt == 0:
                self._push_evictable(key)
        self._next_rank = next_rank

    @override
    def remove(self, key: OffloadKey) -> None:
        del self.chunks[key]
        self._ranks.pop(key, None)
        self._unindex(key)

    @override
    def on_request_access(
        self,
        keys: Iterable[OffloadKey],
        positions: Mapping[OffloadKey, int],
        req_context: ReqContext,
    ) -> None:
        request_rank = self._get_request_rank(req_context)
        chunks = self.chunks
        positions_get = positions.get
        ranked: list[tuple[int, OffloadKey]] = []
        for key in keys:
            if key in chunks and (position := positions_get(key)) is not None:
                ranked.append((-position, key))
        if not ranked:
            return
        # Increasing ranks append to the index tail.
        if len(ranked) > 1:
            ranked.sort()
        ranks = self._ranks
        evictable = self._evictable
        indexes = self._indexes
        for neg_position, key in ranked:
            # All batches share one request rank; later positions precede
            # earlier ones without revisiting the already observed prefix.
            rank = (request_rank, neg_position)
            if ranks[key] >= rank:
                continue
            ranks[key] = rank
            retained = evictable.get(key)
            if retained is not None:
                index = indexes[retained]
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

    @override
    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        if n <= 0:
            return []

        chunks = self.chunks
        ranks = self._ranks
        evictable = self._evictable
        unretained, retained = self._indexes

        if not protected and not unretained.sorted_ranks and len(unretained.tail) >= n:
            tail = unretained.tail
            candidates: list[tuple[OffloadKey, ChunkStatus]] = []
            num_slots = 0
            while num_slots < n:
                key, _ = tail.popitem(last=False)
                chunk = chunks.pop(key)
                assert chunk.ref_cnt == 0
                del evictable[key]
                del ranks[key]
                num_slots += chunk.num_slots
                candidates.append((key, chunk))
            return candidates

        if not evictable:
            return None

        selected: list[OffloadKey] = []
        num_slots = 0
        entries = (
            iter(unretained)
            if not retained.tail and not retained.sorted_ranks
            else self._iter_evictable()
        )
        if protected:
            for _, key in entries:
                if key in protected:
                    continue
                chunk = chunks[key]
                assert chunk.ref_cnt == 0
                selected.append(key)
                num_slots += chunk.num_slots
                if num_slots >= n:
                    break
        else:
            for _, key in entries:
                chunk = chunks[key]
                assert chunk.ref_cnt == 0
                selected.append(key)
                num_slots += chunk.num_slots
                if num_slots >= n:
                    break
        if num_slots < n:
            return None
        return self._evict_keys(selected)

    @override
    def evict_before(
        self, keys: Container[OffloadKey], n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, ChunkStatus]]:
        selected: list[OffloadKey] = []
        num_slots = 0
        for _, key in self._iter_evictable():
            if num_slots >= n:
                break
            if key in protected:
                continue
            if key in keys:
                break
            selected.append(key)
            num_slots += self.chunks[key].num_slots
        return self._evict_keys(selected)

    def _evict_keys(
        self, keys: Iterable[OffloadKey]
    ) -> list[tuple[OffloadKey, ChunkStatus]]:
        evicted = []
        for key in keys:
            chunk = self.chunks.pop(key)
            self._unindex(key)
            del self._ranks[key]
            evicted.append((key, chunk))
        return evicted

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
        chunks = self.chunks
        ranks = self._ranks
        evictable = self._evictable
        indexes = self._indexes
        unretained_pairs: list[_IndexEntry] = []
        retained_pairs: list[_IndexEntry] = []
        for key in keys:
            retained = chunks[key].lease_cnt > 0
            evictable[key] = retained
            entry = (ranks[key], key)
            if retained:
                retained_pairs.append(entry)
            else:
                unretained_pairs.append(entry)
        for retained, pairs in (
            (False, unretained_pairs),
            (True, retained_pairs),
        ):
            if not pairs:
                continue
            if len(pairs) == 1:
                rank, key = pairs[0]
                indexes[retained].add(key, rank)
            else:
                pairs.sort()
                indexes[retained].add_sorted(pairs)

    @override
    def mark_non_evictable(self, key: OffloadKey) -> None:
        # key must have been evictable before it was pinned.
        retained = self._evictable.pop(key)
        self._indexes[retained].discard(key)
