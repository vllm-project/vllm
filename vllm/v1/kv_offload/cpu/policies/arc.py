# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import bisect
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field

from typing_extensions import override

from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.cpu.policies.base import (
    CachePolicy,
    ChunkStatus,
)
from vllm.v1.kv_offload.cpu.policies.eviction_index import EvictionIndex


@dataclass(slots=True)
class _RunningRequestKeys:
    """Keys of an unfinished request: its T1 chunks by position, its ghost hits."""

    # Ascending (token position, key) of the request's chunks still in T1.
    entries: list[tuple[int, OffloadKey]] = field(default_factory=list)
    # Keys the request offered to store that were in B1 or B2. They may never
    # reach T1.
    ghost_hits: set[OffloadKey] = field(default_factory=set)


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
             insertion removes their ghost entries. They are not the first
             access either, so these chunks also move to T2.

        3. Chunk eviction (evict) - Adaptive Replacement:
           Determines eviction source based on adaptive target:
           - If T1 size >= target_t1_size: Evict from T1, add to B1.
           - Otherwise: Evict from T2, add to B2.
           Finally, bound each ghost list size.

        4. Chunk insertion (insert):
           New chunks are always inserted into T1 and removed from B1/B2 if
           present. A ghost hit moves to T2 when the request that offered it
           finishes, other chunks when a later request reuses them. While the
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
        self._t1_slots = 0
        self.t1: dict[OffloadKey, ChunkStatus] = {}
        self.t2: dict[OffloadKey, ChunkStatus] = {}
        # Ghost keys retain their slot cost for weighted adaptation.
        self.b1: OrderedDict[OffloadKey, int] = OrderedDict()
        self.b2: OrderedDict[OffloadKey, int] = OrderedDict()
        self._b1_slots = 0
        self._b2_slots = 0
        self._ranks: dict[OffloadKey, int] = {}
        self._next_rank = 0
        # Record (in_t2, retained) so a promotion or lease change removes the old entry.
        self._evictable: dict[OffloadKey, tuple[bool, bool]] = {}
        self._indexes: tuple[
            tuple[EvictionIndex[int], EvictionIndex[int]],
            tuple[EvictionIndex[int], EvictionIndex[int]],
        ] = (
            (EvictionIndex(), EvictionIndex()),
            (EvictionIndex(), EvictionIndex()),
        )  # ((t1_unret, t1_ret), (t2_unret, t2_ret))
        # T1 chunk of unfinished requests -> {req_id: token position}.
        self._running: dict[OffloadKey, dict[str, int]] = {}
        # Unfinished requests' keys, by req_id.
        self._running_by_request: dict[str, _RunningRequestKeys] = {}

    def _unindex(self, key: OffloadKey) -> None:
        location = self._evictable.pop(key, None)
        if location is not None:
            in_t2, retained = location
            self._indexes[in_t2][retained].discard(key)

    def _release_running(self, key: OffloadKey) -> None:
        """Forget that a chunk belongs to any running request."""
        owners = self._running.pop(key, None)
        if owners is None:
            return
        for req_id, position in owners.items():
            state = self._running_by_request[req_id]
            del state.entries[bisect.bisect_left(state.entries, (position, key))]

    def _get_running_keys(self, req_context: ReqContext) -> _RunningRequestKeys:
        state = self._running_by_request.get(req_context.req_id)
        if state is None:
            state = _RunningRequestKeys()
            self._running_by_request[req_context.req_id] = state
        return state

    def _track_running(
        self, key: OffloadKey, position: int | None, req_context: ReqContext
    ) -> None:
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
        chunk = self.t1.get(key)
        if chunk is not None or not self.t2:
            return chunk
        return self.t2.get(key)

    @override
    def insert(
        self,
        key: OffloadKey,
        chunk: ChunkStatus,
        position: int | None,
        req_context: ReqContext,
    ) -> None:
        self.t1[key] = chunk
        self._t1_slots += chunk.num_slots
        self._next_rank += 1
        next_rank = self._next_rank
        self._ranks[key] = next_rank
        if chunk.ref_cnt == 0:
            retained = chunk.retained
            self._evictable[key] = (False, retained)
            # Fresh rank is strictly greater than every existing rank.
            self._indexes[False][retained].tail[key] = next_rank
        if self.b1:
            self._b1_slots -= self.b1.pop(key, 0)
        if self.b2:
            self._b2_slots -= self.b2.pop(key, 0)
        self._track_running(key, position, req_context)

    @override
    def on_request_access(
        self,
        keys: Iterable[OffloadKey],
        positions: Mapping[OffloadKey, int],
        req_context: ReqContext,
    ) -> None:
        for key in keys:
            if key not in self.t1:
                continue
            # Reused T1 prefixes must age with newly inserted suffixes too,
            # including when shared with another unfinished request.
            # Frequency promotion still happens only at request finish.
            self._track_running(key, positions.get(key), req_context)

    @override
    def remove(self, key: OffloadKey) -> None:
        self._release_running(key)
        self._unindex(key)
        self._ranks.pop(key, None)
        chunk = self.t1.pop(key, None)
        if chunk is not None:
            self._t1_slots -= chunk.num_slots
        else:
            self.t2.pop(key, None)

    def _adapt_to_ghost_hit(self, key: OffloadKey) -> bool:
        if key in self.b1:
            delta = max(1, self._b2_slots / self._b1_slots)
            self.target_t1_size = min(self.target_t1_size + delta, self.cache_capacity)
            self.b1.move_to_end(key)
            return True
        if key in self.b2:
            delta = max(1, self._b1_slots / self._b2_slots)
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
        state = self._running_by_request.get(req_context.req_id)
        ghost_hits = state.ghost_hits if state is not None else None
        for key in reversed(list(keys)):
            if ghost_hits is not None and key in ghost_hits:
                continue
            if self._adapt_to_ghost_hit(key):
                if ghost_hits is None:
                    ghost_hits = self._get_running_keys(req_context).ghost_hits
                ghost_hits.add(key)

    @override
    def on_request_finished(
        self,
        keys: Sequence[OffloadKey],
        reused_keys: set[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        state = self._running_by_request.pop(req_context.req_id, None)
        running = self._running
        if state is not None:
            if state.ghost_hits:
                reused_keys = (
                    state.ghost_hits
                    if not reused_keys
                    else reused_keys | state.ghost_hits
                )
            req_id = req_context.req_id
            for _, key in state.entries:
                owners = running[key]
                del owners[req_id]
                if not owners:
                    del running[key]

        t1 = self.t1
        t2 = self.t2
        ranks = self._ranks
        evictable = self._evictable
        indexes = self._indexes
        t1_slots = self._t1_slots
        next_rank = self._next_rank
        has_reused = bool(reused_keys)
        for key in reversed(keys):
            if key in t1:
                # Ready chunks reused by this request count as one access, and
                # so do chunks it stored again after their eviction. A store or
                # pending offer preserves T1 membership while refreshing order.
                if has_reused and key in reused_keys:
                    if running and key in running:
                        self._release_running(key)
                    chunk = t1.pop(key)
                    t1_slots -= chunk.num_slots
                    t2[key] = chunk
                    target_in_t2 = True
                else:
                    t1[key] = t1.pop(key)
                    target_in_t2 = False
            elif key in t2:
                t2[key] = t2.pop(key)
                target_in_t2 = True
            else:
                continue
            next_rank += 1
            ranks[key] = next_rank
            location = evictable.get(key)
            if location is not None:
                old_in_t2, retained = location
                if old_in_t2 == target_in_t2:
                    index = indexes[target_in_t2][retained]
                    tail = index.tail
                    if key in tail:
                        tail.move_to_end(key)
                        tail[key] = next_rank
                        continue
                    index.discard(key)
                    # A fresh rank sorts after every indexed rank.
                    tail[key] = next_rank
                else:
                    indexes[old_in_t2][retained].discard(key)
                    evictable[key] = (target_in_t2, retained)
                    indexes[target_in_t2][retained].tail[key] = next_rank
        self._next_rank = next_rank
        self._t1_slots = t1_slots

    @override
    def clear(self) -> None:
        self.t1.clear()
        self.t2.clear()
        self.b1.clear()
        self.b2.clear()
        self._t1_slots = 0
        self._b1_slots = 0
        self._b2_slots = 0
        self._ranks.clear()
        self._next_rank = 0
        self._evictable.clear()
        for partition in self._indexes:
            for index in partition:
                index.clear()
        self.target_t1_size = 0.0
        self._running.clear()
        self._running_by_request.clear()

    @override
    def on_retention_changed(self, key: OffloadKey, retained: bool) -> None:
        previous = self._evictable.get(key)
        if previous is None or previous[1] == retained:
            return
        in_t2, prev_retained = previous
        self._indexes[in_t2][prev_retained].discard(key)
        self._evictable[key] = (in_t2, retained)
        self._indexes[in_t2][retained].add(key, self._ranks[key])

    @override
    def mark_evictable(self, keys: Iterable[OffloadKey]) -> None:
        t1 = self.t1
        t2 = self.t2
        evictable = self._evictable
        ranks = self._ranks
        indexes = self._indexes
        t1_unret: list[tuple[int, OffloadKey]] = []
        t1_ret: list[tuple[int, OffloadKey]] = []
        t2_unret: list[tuple[int, OffloadKey]] = []
        t2_ret: list[tuple[int, OffloadKey]] = []
        for key in keys:
            chunk = t1.get(key)
            if chunk is not None:
                retained = chunk.lease_cnt > 0
                evictable[key] = (False, retained)
                (t1_ret if retained else t1_unret).append((ranks[key], key))
            else:
                chunk = t2[key]
                retained = chunk.lease_cnt > 0
                evictable[key] = (True, retained)
                (t2_ret if retained else t2_unret).append((ranks[key], key))
        for in_t2, retained, pairs in (
            (False, False, t1_unret),
            (False, True, t1_ret),
            (True, False, t2_unret),
            (True, True, t2_ret),
        ):
            if not pairs:
                continue
            pairs.sort()
            indexes[in_t2][retained].add_sorted(pairs)

    @override
    def mark_non_evictable(self, key: OffloadKey) -> None:
        in_t2, retained = self._evictable.pop(key)
        self._indexes[in_t2][retained].discard(key)

    def _trim_ghosts(self) -> None:
        # Bound ghost history in the same physical-slot units as capacity.
        cap = self.cache_capacity
        if self._b1_slots > cap:
            b1 = self.b1
            slot_count = self._b1_slots
            while slot_count > cap:
                _, removed_slots = b1.popitem(last=False)
                slot_count -= removed_slots
            self._b1_slots = slot_count
        if self._b2_slots > cap:
            b2 = self.b2
            slot_count = self._b2_slots
            while slot_count > cap:
                _, removed_slots = b2.popitem(last=False)
                slot_count -= removed_slots
            self._b2_slots = slot_count

    @override
    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        if n <= 0:
            return []

        t1_unret = self._indexes[False][False]
        t2_unret = self._indexes[True][False]
        target_t1_size = int(self.target_t1_size)
        if (
            not protected
            and not self._running
            and not t1_unret.sorted_ranks
            and not t2_unret.sorted_ranks
            and len(t1_unret.tail) + len(t2_unret.tail) >= n
        ):
            t1_tail = t1_unret.tail
            t2_tail = t2_unret.tail
            result: list[tuple[OffloadKey, ChunkStatus]] = []
            num_slots = 0
            while num_slots < n:
                if (self._t1_slots >= target_t1_size and t1_tail) or not t2_tail:
                    key, _ = t1_tail.popitem(last=False)
                    chunk = self.t1.pop(key)
                    assert chunk.ref_cnt == 0
                    del self._evictable[key]
                    del self._ranks[key]
                    slots = chunk.num_slots
                    self.b1[key] = slots
                    self._t1_slots -= slots
                    self._b1_slots += slots
                else:
                    key, _ = t2_tail.popitem(last=False)
                    chunk = self.t2.pop(key)
                    assert chunk.ref_cnt == 0
                    del self._evictable[key]
                    del self._ranks[key]
                    slots = chunk.num_slots
                    self.b2[key] = slots
                    self._b2_slots += slots
                num_slots += slots
                result.append((key, chunk))
            self._trim_ghosts()
            return result

        # Collect candidates atomically: simulate T1 size changes as we select,
        # but do not modify actual data structures until enough slots are found.
        candidates: list[
            tuple[OffloadKey, ChunkStatus, bool]
        ] = []  # (key, chunk, from_t1)
        num_slots = 0
        virtual_t1_size = self._t1_slots
        # Scan each list monotonically within an eviction class.
        t1_iter = ((k, self.t1[k]) for _, k in t1_unret)
        t2_iter = ((k, self.t2[k]) for _, k in t2_unret)
        selected: set[OffloadKey] = set()
        # Stack of (request state, stop_pos) being drained tail-first, active
        # state ids to guard against synthetic cross-request position cycles,
        # per-state cursor index below which entries are unvisited, per-entry
        # resume iterators over a suspended shared key's owners, and shared
        # keys whose owners have already been fully scanned on this pass.
        draining: list[tuple[_RunningRequestKeys, int | None]] = []
        active_states: set[int] = set()
        cursors: dict[int, int] = {}
        owner_iters: dict[tuple[int, int], Iterator[tuple[str, int]]] = {}
        owners_scanned: set[OffloadKey] = set()

        def next_candidate(
            entries: Iterator[tuple[OffloadKey, ChunkStatus]], retained: bool
        ) -> tuple[OffloadKey, ChunkStatus] | None:
            for key, chunk in entries:
                if (
                    chunk.ref_cnt == 0
                    and key not in protected
                    and key not in selected
                    and chunk.retained == retained
                ):
                    return key, chunk
            return None

        def push_draining(state: _RunningRequestKeys, stop_pos: int | None) -> bool:
            state_id = id(state)
            if state_id in active_states:
                return False
            idx = cursors.get(state_id, len(state.entries))
            if idx == 0 or (
                stop_pos is not None and state.entries[idx - 1][0] <= stop_pos
            ):
                return False
            draining.append((state, stop_pos))
            active_states.add(state_id)
            return True

        def take_tail(retained: bool) -> tuple[OffloadKey, ChunkStatus] | None:
            while draining:
                state, stop_pos = draining[-1]
                state_id = id(state)
                idx = cursors.get(state_id, len(state.entries))
                pushed = False
                while idx > 0:
                    next_idx = idx - 1
                    entry_pos, key = state.entries[next_idx]
                    if stop_pos is not None and entry_pos <= stop_pos:
                        break
                    if key in selected:
                        idx = next_idx
                        continue
                    if key not in owners_scanned:
                        owners = self._running.get(key)
                        if owners is not None and len(owners) > 1:
                            entry_key = (state_id, next_idx)
                            owner_iter = owner_iters.get(entry_key)
                            if owner_iter is None:
                                owner_iter = iter(owners.items())
                            for req_id, owner_pos in owner_iter:
                                owner_state = self._running_by_request[req_id]
                                if owner_state is not state and push_draining(
                                    owner_state, owner_pos
                                ):
                                    owner_iters[entry_key] = owner_iter
                                    pushed = True
                                    break
                            if pushed:
                                cursors[state_id] = idx
                                break
                            owner_iters.pop(entry_key, None)
                            owners_scanned.add(key)
                    chunk = self.t1[key]
                    if (
                        chunk.ref_cnt == 0
                        and key not in protected
                        and chunk.retained == retained
                    ):
                        cursors[state_id] = next_idx
                        selected.add(key)
                        return key, chunk
                    idx = next_idx
                if not pushed:
                    cursors[state_id] = idx
                    draining.pop()
                    active_states.remove(state_id)
            return None

        def next_t1_candidate(retained: bool) -> tuple[OffloadKey, ChunkStatus] | None:
            if draining:
                entry = take_tail(retained)
                if entry is not None:
                    return entry
            entry = next_candidate(t1_iter, retained)
            if entry is None:
                return None
            owners = self._running.get(entry[0])
            if owners is None:
                return entry
            first_state = self._running_by_request[next(iter(owners))]
            # The scan reached the oldest T1 chunk of a running request: the
            # request ages as that chunk but gives up its chunks tail first,
            # draining any sharing requests' suffixes before a shared prefix.
            pushed = push_draining(first_state, None)
            assert pushed
            entry = take_tail(retained)
            assert entry is not None
            return entry

        for retained in (False, True):
            if retained:
                # Revisit the retained chunks skipped on the first pass.
                t1_iter = ((k, self.t1[k]) for _, k in self._indexes[False][True])
                t2_iter = ((k, self.t2[k]) for _, k in self._indexes[True][True])
                draining.clear()
                active_states.clear()
                cursors.clear()
                owner_iters.clear()
                owners_scanned.clear()

            while num_slots < n:
                entry = None
                from_t1 = virtual_t1_size >= target_t1_size
                if from_t1:
                    entry = next_t1_candidate(retained)
                if entry is None:
                    entry = next_candidate(t2_iter, retained)
                    from_t1 = False
                if entry is None:
                    entry = next_t1_candidate(retained)
                    from_t1 = True
                if entry is None:
                    break

                key, chunk = entry
                candidates.append((key, chunk, from_t1))
                num_slots += chunk.num_slots
                if from_t1:
                    virtual_t1_size -= chunk.num_slots

            if num_slots >= n:
                break

        if num_slots < n:
            return None

        # Apply all evictions now that we have enough slots.
        result: list[tuple[OffloadKey, ChunkStatus]] = []
        for key, chunk, from_t1 in candidates:
            self._unindex(key)
            del self._ranks[key]
            if from_t1:
                self._release_running(key)
                del self.t1[key]
                self.b1[key] = chunk.num_slots
                self._t1_slots -= chunk.num_slots
                self._b1_slots += chunk.num_slots
            else:
                del self.t2[key]
                self.b2[key] = chunk.num_slots
                self._b2_slots += chunk.num_slots
            result.append((key, chunk))

        self._trim_ghosts()

        return result
