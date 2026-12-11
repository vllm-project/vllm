# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import bisect
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field

from typing_extensions import override

from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.cpu.policies.base import (
    CachePolicy,
    ChunkStatus,
    order_request_keys,
)
from vllm.v1.kv_offload.cpu.policies.eviction_index import EvictionIndex


@dataclass(slots=True)
class _RunningT1Keys:
    """T1 chunks used by a request that has not finished, by position."""

    # Ascending (token position, key) of the request's chunks still in T1.
    entries: list[tuple[int, OffloadKey]] = field(default_factory=list)


class _RunningT1Drainer:
    """Tail-first drainer for running requests reached during T1 eviction."""

    def __init__(self, policy: "ARCCachePolicy", protected: set[OffloadKey]) -> None:
        self._policy = policy
        self._protected = protected
        self.selected: set[OffloadKey] = set()
        self.draining: list[tuple[_RunningT1Keys, int | None]] = []
        self._active_states: set[int] = set()
        self._cursors: dict[int, int] = {}
        self._owner_iters: dict[tuple[int, int], Iterator[tuple[str, int]]] = {}
        self._owners_scanned: set[OffloadKey] = set()

    def reset_pass(self) -> None:
        self.draining.clear()
        self._active_states.clear()
        self._cursors.clear()
        self._owner_iters.clear()
        self._owners_scanned.clear()

    def _push(self, state: _RunningT1Keys, stop_pos: int | None) -> bool:
        state_id = id(state)
        if state_id in self._active_states:
            return False
        idx = self._cursors.get(state_id, len(state.entries))
        if idx == 0 or (stop_pos is not None and state.entries[idx - 1][0] <= stop_pos):
            return False
        self.draining.append((state, stop_pos))
        self._active_states.add(state_id)
        return True

    def _take(self, retained: bool) -> tuple[OffloadKey, ChunkStatus] | None:
        policy = self._policy
        while self.draining:
            state, stop_pos = self.draining[-1]
            state_id = id(state)
            idx = self._cursors.get(state_id, len(state.entries))
            pushed = False
            while idx > 0:
                next_idx = idx - 1
                entry_pos, key = state.entries[next_idx]
                if stop_pos is not None and entry_pos <= stop_pos:
                    break
                if key in self.selected:
                    idx = next_idx
                    continue
                if key not in self._owners_scanned:
                    owners = policy._running.get(key)
                    if owners is not None and len(owners) > 1:
                        entry_key = (state_id, next_idx)
                        owner_iter = self._owner_iters.get(entry_key)
                        if owner_iter is None:
                            owner_iter = iter(owners.items())
                        for req_id, owner_pos in owner_iter:
                            owner_state = policy._running_by_request[req_id]
                            if owner_state is not state and self._push(
                                owner_state, owner_pos
                            ):
                                self._owner_iters[entry_key] = owner_iter
                                pushed = True
                                break
                        if pushed:
                            self._cursors[state_id] = idx
                            break
                        self._owner_iters.pop(entry_key, None)
                        self._owners_scanned.add(key)
                chunk = policy.t1[key]
                if (
                    chunk.ref_cnt == 0
                    and key not in self._protected
                    and (chunk.lease_cnt > 0) == retained
                ):
                    self._cursors[state_id] = next_idx
                    self.selected.add(key)
                    return key, chunk
                idx = next_idx
            if not pushed:
                self._cursors[state_id] = idx
                self.draining.pop()
                self._active_states.remove(state_id)
        return None

    def drain_into(
        self,
        retained: bool,
        target_len: int,
        t1_keys: list[OffloadKey],
        result: list[tuple[OffloadKey, ChunkStatus]],
    ) -> None:
        while self.draining and len(t1_keys) < target_len:
            entry = self._take(retained)
            if entry is None:
                break
            t1_keys.append(entry[0])
            result.append(entry)

    def start_into(
        self,
        key: OffloadKey,
        retained: bool,
        target_len: int,
        t1_keys: list[OffloadKey],
        result: list[tuple[OffloadKey, ChunkStatus]],
    ) -> None:
        policy = self._policy
        first_state = policy._running_by_request[next(iter(policy._running[key]))]
        assert self._push(first_state, None)
        entry = self._take(retained)
        assert entry is not None
        t1_keys.append(entry[0])
        result.append(entry)
        self.drain_into(retained, target_len, t1_keys, result)


class ARCCachePolicy(CachePolicy):
    """ARC (Adaptive Replacement Cache) cache policy.

    Data Structures:
        T1: Recent cache containing chunks accessed once.
        T2: Frequent cache containing chunks accessed multiple times.
        B1/B2: Ghost lists tracking recently evicted chunks from T1/T2.
        target_t1_size: Adaptive target size for the T1 partition.

    Algorithm Flow:
        1. Cache lookup (lookup):
           Searches T1 and T2 for chunk hashes and counts consecutive hits
           until a miss or non-ready chunk is encountered.

        2. Request access - Adaptive Learning:
           - Ready chunks reused by a request move from T1 to T2 once, or
             move to the MRU end of T2.
           - B1/B2 misses adjust target_t1_size once per request before
             insertion removes their ghost entries.

        3. Chunk eviction (evict) - Adaptive Replacement:
           Determines eviction source based on adaptive target:
           - If T1 size >= target_t1_size: Evict from T1, add to B1.
           - Otherwise: Evict from T2, add to B2.
           Finally, bound each ghost list size.

        4. Chunk insertion (insert):
           New chunks are always inserted into T1 and removed from B1/B2 if
           present. A later request reuse may promote them to T2. While the
           inserting request runs, eviction takes its chunks tail first, so
           store batches never leave a resident tail behind an evicted head.

    Adaptive Behavior:
        The algorithm self-tunes the recency vs. frequency trade-off:
        - B1 hit: Recent access patterns matter more → increase T1.
        - B2 hit: Frequent access patterns matter more → decrease T1.
    """

    def __init__(self, cache_capacity: int):
        super().__init__(cache_capacity)
        self.target_t1_size: float = 0.0
        self.t1: dict[OffloadKey, ChunkStatus] = {}
        self.t2: dict[OffloadKey, ChunkStatus] = {}
        # key -> None (only care about presence)
        self.b1: OrderedDict[OffloadKey, None] = OrderedDict()
        self.b2: OrderedDict[OffloadKey, None] = OrderedDict()
        # Monotonic logical rank of each resident chunk in t1/t2.
        self._ranks: dict[OffloadKey, int] = {}
        self._next_rank: int = 0
        # Evictable (ref_cnt == 0) key -> bucket id: (in_t2 << 1) | retained.
        self._evictable: dict[OffloadKey, int] = {}
        self._indexes: tuple[EvictionIndex[int], ...] = (
            EvictionIndex(),
            EvictionIndex(),
            EvictionIndex(),
            EvictionIndex(),
        )
        # T1 chunk of unfinished requests -> {req_id: token position}.
        self._running: dict[OffloadKey, dict[str, int]] = {}
        # Unfinished requests' T1 chunks, by req_id.
        self._running_by_request: dict[str, _RunningT1Keys] = {}

    def _bump_rank(self, key: OffloadKey, in_t2: bool) -> None:
        rank = self._next_rank + 1
        self._next_rank = rank
        self._ranks[key] = rank
        if (old_bucket := self._evictable.get(key)) is not None:
            self._indexes[old_bucket].discard(key)
            new_bucket = (int(in_t2) << 1) | (old_bucket & 1)
            self._evictable[key] = new_bucket
            self._indexes[new_bucket].append_max(key, rank)

    def _release_running(self, key: OffloadKey) -> None:
        """Forget that a chunk belongs to any running request."""
        owners = self._running.pop(key, None)
        if owners is None:
            return
        for req_id, position in owners.items():
            state = self._running_by_request[req_id]
            del state.entries[bisect.bisect_left(state.entries, (position, key))]

    def _get_running_keys(self, req_context: ReqContext) -> _RunningT1Keys:
        state = self._running_by_request.get(req_context.req_id)
        if state is None:
            state = _RunningT1Keys()
            self._running_by_request[req_context.req_id] = state
        return state

    def _track_running(self, key: OffloadKey, req_context: ReqContext) -> None:
        position = req_context.get_offload_key_position(key)
        if position is None:
            return
        owners = self._running.get(key)
        if owners is not None and req_context.req_id in owners:
            return
        state = self._get_running_keys(req_context)
        entry = (position, key)
        if state.entries and entry < state.entries[-1]:
            bisect.insort(state.entries, entry)
        else:
            state.entries.append(entry)
        if owners is None:
            self._running[key] = {req_context.req_id: position}
        else:
            owners[req_context.req_id] = position

    @override
    def get(self, key: OffloadKey) -> ChunkStatus | None:
        if (chunk := self.t1.get(key)) is not None:
            return chunk
        return self.t2.get(key) if self.t2 else None

    @override
    def insert(
        self, key: OffloadKey, chunk: ChunkStatus, req_context: ReqContext
    ) -> None:
        rank = self._next_rank + 1
        self._next_rank = rank
        self.t1[key] = chunk
        self._ranks[key] = rank
        if chunk.ref_cnt == 0:
            bucket = 1 if chunk.lease_cnt > 0 else 0
            if (old_bucket := self._evictable.get(key)) is not None:
                self._indexes[old_bucket].discard(key)
            self._evictable[key] = bucket
            self._indexes[bucket].append_max(key, rank)
        if self.b1 and key in self.b1:
            del self.b1[key]
        elif self.b2 and key in self.b2:
            del self.b2[key]
        self._track_running(key, req_context)

    @override
    def on_request_access(
        self, keys: Iterable[OffloadKey], req_context: ReqContext
    ) -> None:
        for key in keys:
            if key not in self.t1:
                continue
            # Reused T1 prefixes must age with newly inserted suffixes too,
            # including when shared with another unfinished request.
            # Frequency promotion still happens only at request finish.
            self._track_running(key, req_context)

    @override
    def remove(self, key: OffloadKey) -> None:
        if self._running:
            self._release_running(key)
        if (bucket := self._evictable.pop(key, None)) is not None:
            self._indexes[bucket].discard(key)
        self._ranks.pop(key, None)
        if self.t1.pop(key, None) is None:
            self.t2.pop(key, None)

    def _adapt_to_ghost_hit(self, key: OffloadKey) -> bool:
        if self.b1 and key in self.b1:
            delta = max(1, len(self.b2) / len(self.b1))
            self.target_t1_size = min(self.target_t1_size + delta, self.cache_capacity)
            self.b1.move_to_end(key)
            return True
        if self.b2 and key in self.b2:
            delta = max(1, len(self.b1) / len(self.b2))
            self.target_t1_size = max(self.target_t1_size - delta, 0)
            self.b2.move_to_end(key)
            return True
        return False

    @override
    def on_store_miss(
        self, keys: Iterable[OffloadKey], req_context: ReqContext
    ) -> None:
        if not self.b1 and not self.b2:
            return
        seq = keys if isinstance(keys, Sequence) else list(keys)
        for key in reversed(seq):
            self._adapt_to_ghost_hit(key)

    @override
    def on_request_finished(
        self,
        key_groups: Sequence[Sequence[OffloadKey]],
        insertion_only_keys: set[OffloadKey],
        reused_keys: set[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        state = self._running_by_request.pop(req_context.req_id, None)
        if state is not None:
            for _, key in state.entries:
                owners = self._running[key]
                del owners[req_context.req_id]
                if not owners:
                    del self._running[key]

        if not key_groups or (not insertion_only_keys and not reused_keys):
            return

        for key in reversed(order_request_keys(key_groups, req_context)):
            if key in insertion_only_keys:
                # A store is not a frequency hit. Preserve T1 membership
                # while still restoring tail-to-head recency.
                if (chunk := self.t1.pop(key, None)) is not None:
                    self.t1[key] = chunk
                    self._bump_rank(key, in_t2=False)
                elif (chunk := self.t2.pop(key, None)) is not None:
                    self.t2[key] = chunk
                    self._bump_rank(key, in_t2=True)
                continue

            # Ready chunks reused by this request count as one access.
            if key in reused_keys and (chunk := self.t1.pop(key, None)) is not None:
                self._release_running(key)
                self.t2[key] = chunk
                self._bump_rank(key, in_t2=True)
            elif key in reused_keys and (chunk := self.t2.pop(key, None)) is not None:
                self.t2[key] = chunk
                self._bump_rank(key, in_t2=True)

    @override
    def clear(self) -> None:
        self.t1.clear()
        self.t2.clear()
        self.b1.clear()
        self.b2.clear()
        self._ranks.clear()
        self._next_rank = 0
        self._evictable.clear()
        for index in self._indexes:
            index.clear()
        self.target_t1_size = 0.0
        self._running.clear()
        self._running_by_request.clear()

    @override
    def on_retention_changed(self, key: OffloadKey, retained: bool) -> None:
        if (old_bucket := self._evictable.get(key)) is None:
            return
        new_bucket = (old_bucket & 2) | int(retained)
        if old_bucket == new_bucket:
            return
        self._indexes[old_bucket].discard(key)
        self._evictable[key] = new_bucket
        self._indexes[new_bucket].add(key, self._ranks[key])

    @override
    def mark_evictable(self, key: OffloadKey) -> None:
        if (chunk := self.t1.get(key)) is not None:
            bucket = 1 if chunk.lease_cnt > 0 else 0
        else:
            bucket = 3 if self.t2[key].lease_cnt > 0 else 2
        if (old_bucket := self._evictable.get(key)) is not None:
            self._indexes[old_bucket].discard(key)
        self._evictable[key] = bucket
        self._indexes[bucket].add(key, self._ranks[key])

    @override
    def mark_non_evictable(self, key: OffloadKey) -> None:
        bucket = self._evictable.pop(key)
        self._indexes[bucket].discard(key)

    @override
    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        if n <= 0:
            return []
        if n > len(self._evictable):
            return None

        t1, t2 = self.t1, self.t2
        indexes = self._indexes
        running = self._running
        virtual_t1_size = len(t1)
        target_t1_size = int(self.target_t1_size)
        result: list[tuple[OffloadKey, ChunkStatus]] = []
        bucket_batches: list[tuple[int, list[OffloadKey]]] = []
        drainer: _RunningT1Drainer | None = None

        # Within each retention class, virtual_t1_size decreases monotonically,
        # so ARC selection splits into at most three contiguous scans:
        # 1) T1 quota above target_t1_size, 2) T2, 3) T1 fallback.
        for retained_bit in (0, 1):
            t1_idx = indexes[retained_bit]
            t2_idx = indexes[2 | retained_bit]
            if not t1_idx and not t2_idx:
                continue
            retained = bool(retained_bit)
            if drainer is not None:
                drainer.reset_pass()
            t1_iter: Iterator[OffloadKey] | None = None
            t1_exhausted = not t1_idx
            t1_keys: list[OffloadKey] = []
            quota = virtual_t1_size - target_t1_size + 1

            for phase in (0, 1, 2):
                need = n - len(result)
                if need == 0:
                    break
                if phase == 1:
                    if not t2_idx:
                        continue
                    t2_keys: list[OffloadKey] = []
                    for key in t2_idx.iter_keys():
                        if protected and key in protected:
                            continue
                        chunk = t2[key]
                        assert chunk.ref_cnt == 0 and (chunk.lease_cnt > 0) == retained
                        t2_keys.append(key)
                        result.append((key, chunk))
                        if len(t2_keys) == need:
                            break
                    if t2_keys:
                        bucket_batches.append((2 | retained_bit, t2_keys))
                    continue

                if t1_exhausted:
                    continue
                if phase == 0:
                    if quota <= 0:
                        continue
                    limit = quota if quota < need else need
                else:
                    limit = need

                before = len(t1_keys)
                target_len = before + limit
                if drainer is not None and drainer.draining:
                    drainer.drain_into(retained, target_len, t1_keys, result)
                if len(t1_keys) < target_len:
                    if t1_iter is None:
                        t1_iter = t1_idx.iter_keys()
                    for key in t1_iter:
                        if protected and key in protected:
                            continue
                        if drainer is not None and key in drainer.selected:
                            continue
                        if running and key in running:
                            if drainer is None:
                                drainer = _RunningT1Drainer(self, protected)
                            drainer.start_into(
                                key, retained, target_len, t1_keys, result
                            )
                            if len(t1_keys) == target_len:
                                break
                            continue
                        chunk = t1[key]
                        assert chunk.ref_cnt == 0 and (chunk.lease_cnt > 0) == retained
                        t1_keys.append(key)
                        result.append((key, chunk))
                        if len(t1_keys) == target_len:
                            break
                    else:
                        t1_exhausted = True
                virtual_t1_size -= len(t1_keys) - before

            if t1_keys:
                bucket_batches.append((retained_bit, t1_keys))
            if len(result) == n:
                break

        if len(result) < n:
            return None

        evictable, ranks = self._evictable, self._ranks
        b1, b2 = self.b1, self.b2
        for bucket, keys in bucket_batches:
            indexes[bucket].discard_many(keys)
            if bucket < 2:
                for key in keys:
                    if drainer is not None:
                        self._release_running(key)
                    del evictable[key]
                    del ranks[key]
                    del t1[key]
                    b1[key] = None
            else:
                for key in keys:
                    del evictable[key]
                    del ranks[key]
                    del t2[key]
                    b2[key] = None

        cap = self.cache_capacity
        for ghost in (b1, b2):
            if len(ghost) > cap:
                for _ in range(len(ghost) - cap):
                    ghost.popitem(last=False)
        return result
