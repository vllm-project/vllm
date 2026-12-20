# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable, Iterable, Iterator, Sequence
from itertools import chain

import numpy as np
from typing_extensions import override

from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.cpu.policies.base import (
    CachePolicy,
    ChunkStatus,
    order_request_keys,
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
    def key_order_snapshot(self) -> Callable[[], list[OffloadKey]]:
        ranks = dict(self._ranks)

        def order() -> list[OffloadKey]:
            # numpy: a Python sort of a large tier takes seconds.
            keys = list(ranks)
            values = ranks.values()
            major = np.fromiter((rank[0] for rank in values), np.int64, len(keys))
            minor = np.fromiter((rank[1] for rank in values), np.int64, len(keys))
            return [keys[i] for i in np.lexsort((minor, major))[::-1].tolist()]

        return order

    @override
    def insert(
        self, key: OffloadKey, chunk: ChunkStatus, req_context: ReqContext
    ) -> None:
        self.chunks[key] = chunk
        position = req_context.get_offload_key_position(key)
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
        self._unindex(key)

    @override
    def on_request_access(
        self,
        keys: Iterable[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        request_rank = self._get_request_rank(req_context)
        for key in keys:
            position = req_context.get_offload_key_position(key)
            if position is None or key not in self.chunks:
                continue
            # All batches share one request rank; later positions precede
            # earlier ones without revisiting the already observed prefix.
            rank = (request_rank, -position)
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
        key_groups: Sequence[Sequence[OffloadKey]],
        insertion_only_keys: set[OffloadKey],
        reused_keys: set[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        del insertion_only_keys, reused_keys
        self._request_ranks.pop(req_context.req_id, None)
        self._update_recency(reversed(order_request_keys(key_groups, req_context)))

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

        selected: list[OffloadKey] = []
        for _, key in self._iter_evictable():
            if key in protected:
                continue
            assert self.chunks[key].ref_cnt == 0
            selected.append(key)
            if len(selected) == n:
                break
        if len(selected) < n:
            return None

        candidates: list[tuple[OffloadKey, ChunkStatus]] = []
        for key in selected:
            chunk = self.chunks[key]
            self._unindex(key)
            del self.chunks[key]
            del self._ranks[key]
            candidates.append((key, chunk))
        return candidates

    @override
    def on_retention_changed(self, key: OffloadKey, retained: bool) -> None:
        previous = self._evictable.get(key)
        if previous is None or previous == retained:
            return
        self._indexes[previous].discard(key)
        self._evictable[key] = retained
        self._indexes[retained].add(key, self._ranks[key])

    @override
    def mark_evictable(self, key: OffloadKey) -> None:
        # chunks can become evictable when,
        # store completes - i.e. ref_cnt -1 -> 0 # not in evictable list
        # all loads complete - i.e ref_cnt 1 -> 0  # not in evictable list
        self._push_evictable(key)

    @override
    def mark_non_evictable(self, key: OffloadKey) -> None:
        # key must have been evictable before it was pinned.
        retained = self._evictable.pop(key)
        self._indexes[retained].discard(key)
