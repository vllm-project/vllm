# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the indexed eviction order of ARCCachePolicy.

The randomized test replays identical operation streams on ARCCachePolicy and
on a reference copy of the linear-scan implementation, requiring identical
eviction results and policy state after every operation, with and without
retention leases and shared running-request prefixes.
"""

import bisect
import random
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field

import pytest

from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.kv_offload.base import (
    OffloadKey,
    ReqContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.policies.arc import ARCCachePolicy
from vllm.v1.kv_offload.cpu.policies.base import (
    CachePolicy,
    ChunkStatus,
    order_request_keys,
)
from vllm.v1.kv_offload.cpu.policies.eviction_index import EvictionIndex


@dataclass(slots=True)
class _RefRunningT1Keys:
    entries: list[tuple[int, OffloadKey]] = field(default_factory=list)


class _LinearScanARCReference(CachePolicy):
    """Reference copy of the pre-index linear-scan ARCCachePolicy."""

    def __init__(self, cache_capacity: int):
        super().__init__(cache_capacity)
        self.target_t1_size: float = 0.0
        self.t1: OrderedDict[OffloadKey, ChunkStatus] = OrderedDict()
        self.t2: OrderedDict[OffloadKey, ChunkStatus] = OrderedDict()
        self.b1: OrderedDict[OffloadKey, None] = OrderedDict()
        self.b2: OrderedDict[OffloadKey, None] = OrderedDict()
        self._running: dict[OffloadKey, dict[str, int]] = {}
        self._running_by_request: dict[str, _RefRunningT1Keys] = {}

    def _release_running(self, key: OffloadKey) -> None:
        owners = self._running.pop(key, None)
        if owners is None:
            return
        for req_id, position in owners.items():
            state = self._running_by_request[req_id]
            del state.entries[bisect.bisect_left(state.entries, (position, key))]

    def _get_running_keys(self, req_context: ReqContext) -> _RefRunningT1Keys:
        state = self._running_by_request.get(req_context.req_id)
        if state is None:
            state = _RefRunningT1Keys()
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

    def get(self, key: OffloadKey) -> ChunkStatus | None:
        return self.t1.get(key) or self.t2.get(key)

    def insert(
        self, key: OffloadKey, chunk: ChunkStatus, req_context: ReqContext
    ) -> None:
        self.t1[key] = chunk
        self.b1.pop(key, None)
        self.b2.pop(key, None)
        self._track_running(key, req_context)

    def on_request_access(
        self, keys: Iterable[OffloadKey], req_context: ReqContext
    ) -> None:
        for key in keys:
            if key not in self.t1:
                continue
            self._track_running(key, req_context)

    def remove(self, key: OffloadKey) -> None:
        self._release_running(key)
        if self.t1.pop(key, None) is None:
            self.t2.pop(key, None)

    def _adapt_to_ghost_hit(self, key: OffloadKey) -> bool:
        if key in self.b1:
            delta = max(1, len(self.b2) / len(self.b1))
            self.target_t1_size = min(self.target_t1_size + delta, self.cache_capacity)
            self.b1.move_to_end(key)
            return True
        if key in self.b2:
            delta = max(1, len(self.b1) / len(self.b2))
            self.target_t1_size = max(self.target_t1_size - delta, 0)
            self.b2.move_to_end(key)
            return True
        return False

    def on_store_miss(
        self, keys: Iterable[OffloadKey], req_context: ReqContext
    ) -> None:
        for key in reversed(list(keys)):
            self._adapt_to_ghost_hit(key)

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

        for key in reversed(order_request_keys(key_groups, req_context)):
            if key in insertion_only_keys:
                if key in self.t1:
                    self.t1.move_to_end(key)
                elif key in self.t2:
                    self.t2.move_to_end(key)
                continue
            if key in reused_keys and key in self.t1:
                self._release_running(key)
                chunk = self.t1.pop(key)
                self.t2[key] = chunk
            elif key in reused_keys and key in self.t2:
                self.t2.move_to_end(key)

    def clear(self) -> None:
        self.t1.clear()
        self.t2.clear()
        self.b1.clear()
        self.b2.clear()
        self.target_t1_size = 0.0
        self._running.clear()
        self._running_by_request.clear()

    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        if n <= 0:
            return []

        candidates: list[tuple[OffloadKey, ChunkStatus, bool]] = []
        virtual_t1_size = len(self.t1)
        target_t1_size = int(self.target_t1_size)
        t1_iter = iter(self.t1.items())
        t2_iter = iter(self.t2.items())
        selected: set[OffloadKey] = set()
        draining: list[tuple[_RefRunningT1Keys, int | None]] = []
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

        def push_draining(state: _RefRunningT1Keys, stop_pos: int | None) -> bool:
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
            pushed = push_draining(first_state, None)
            assert pushed
            entry = take_tail(retained)
            assert entry is not None
            return entry

        for retained in (False, True):
            if retained:
                t1_iter = iter(self.t1.items())
                t2_iter = iter(self.t2.items())
                draining.clear()
                active_states.clear()
                cursors.clear()
                owner_iters.clear()
                owners_scanned.clear()

            while len(candidates) < n:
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
                if from_t1:
                    virtual_t1_size -= 1

            if len(candidates) == n:
                break

        if len(candidates) < n:
            return None

        result: list[tuple[OffloadKey, ChunkStatus]] = []
        for key, chunk, from_t1 in candidates:
            if from_t1:
                self._release_running(key)
                del self.t1[key]
                self.b1[key] = None
            else:
                del self.t2[key]
                self.b2[key] = None
            result.append((key, chunk))

        for ghost in (self.b1, self.b2):
            for _ in range(len(ghost) - self.cache_capacity):
                ghost.popitem(last=False)

        return result


class _CountingIndex:
    """Wrapper counting entries yielded during an eviction scan."""

    def __init__(self, wrapped: EvictionIndex[int]) -> None:
        self._wrapped = wrapped
        self.yielded = 0

    def __len__(self) -> int:
        return len(self._wrapped)

    def __iter__(self) -> Iterator[tuple[int, OffloadKey]]:
        for item in self._wrapped:
            self.yielded += 1
            yield item

    def iter_keys(self) -> Iterator[OffloadKey]:
        for key in self._wrapped.iter_keys():
            self.yielded += 1
            yield key

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)


def _key(i: int) -> OffloadKey:
    return make_offload_key(i.to_bytes(8, "big"), i % 3)


def _ready_chunk(chunk_id: int, lease_cnt: int = 0) -> ChunkStatus:
    chunk = ChunkStatus(chunk_id)
    chunk.ref_cnt = 0
    chunk.lease_cnt = lease_cnt
    return chunk


def _assert_index_invariant(policy: ARCCachePolicy) -> None:
    assert policy.t1.keys().isdisjoint(policy.t2.keys())
    all_chunks = {**policy.t1, **policy.t2}
    assert set(policy._ranks) == set(all_chunks)
    for partition in (policy.t1, policy.t2):
        ranks = [policy._ranks[k] for k in partition]
        assert ranks == sorted(ranks)
        assert len(ranks) == len(set(ranks))

    indexed_keys: set[OffloadKey] = set()
    for in_t2 in (False, True):
        partition = policy.t2 if in_t2 else policy.t1
        for retained in (False, True):
            bucket = (int(in_t2) << 1) | int(retained)
            index = policy._indexes[bucket]
            sorted_entries = list(index.sorted_entries)
            assert len(sorted_entries) == len(index.sorted_entries)
            assert sorted_entries == sorted(
                (rank, key) for key, rank in index.sorted_ranks.items()
            )
            tail_entries = [(rank, key) for key, rank in index.tail.items()]
            assert tail_entries == sorted(tail_entries)
            assert index.tail.keys().isdisjoint(index.sorted_ranks.keys())
            assert len(index) == len(tail_entries) + len(sorted_entries)
            for rank, key in tail_entries + sorted_entries:
                assert key not in indexed_keys
                indexed_keys.add(key)
                assert key in partition
                chunk = partition[key]
                assert chunk.ref_cnt == 0
                assert chunk.retained == retained
                assert policy._ranks[key] == rank
                assert policy._evictable[key] == bucket

    expected_evictable = {k for k, c in all_chunks.items() if c.ref_cnt == 0}
    assert indexed_keys == set(policy._evictable) == expected_evictable


def _state(policy: _LinearScanARCReference | ARCCachePolicy):
    return (
        [(k, c.chunk_id, c.ref_cnt, c.lease_cnt) for k, c in policy.t1.items()],
        [(k, c.chunk_id, c.ref_cnt, c.lease_cnt) for k, c in policy.t2.items()],
        list(policy.b1),
        list(policy.b2),
        policy.target_t1_size,
        {k: dict(v) for k, v in policy._running.items()},
    )


def _evicted(result):
    return None if result is None else [(k, c.chunk_id) for k, c in result]


@pytest.mark.parametrize("seed", range(32))
def test_arc_eviction_matches_linear_scan_reference(seed: int):
    rng = random.Random(seed)
    with_retention = seed % 2 == 0
    capacity = rng.choice((8, 48, 256))
    policies: tuple[_LinearScanARCReference, ARCCachePolicy] = (
        _LinearScanARCReference(capacity),
        ARCCachePolicy(capacity),
    )
    reference, policy = policies
    keyspace = [_key(i) for i in range(capacity * 3)]
    contexts: list[ReqContext] = []
    inserted_by_req: dict[str, set[OffloadKey]] = {}
    reused_by_req: dict[str, set[OffloadKey]] = {}
    next_chunk_id = 0

    for op in range(900):
        if not contexts or rng.random() < 0.08:
            req_id = f"req-{seed}-{op}"
            ctx = ReqContext(req_id=req_id)
            chosen = rng.sample(keyspace, rng.randrange(1, min(32, len(keyspace))))
            for idx, key in enumerate(chosen):
                if rng.random() < 0.9:
                    ctx.set_offload_key_position(key, (idx + 1) * 16)
            contexts.append(ctx)
            inserted_by_req[req_id] = set()
            reused_by_req[req_id] = set()
            if len(contexts) > 6:
                old = contexts.pop(rng.randrange(len(contexts)))
                inserted_by_req.pop(old.req_id, None)
                reused_by_req.pop(old.req_id, None)
        ctx = rng.choice(contexts)
        request_keys = list(ctx._offload_key_positions)
        kind = rng.random()

        if kind < 0.22:
            key = rng.choice(
                request_keys if request_keys and rng.random() < 0.75 else keyspace
            )
            if reference.get(key) is not None:
                continue
            if rng.random() < 0.5:
                for p in policies:
                    p.on_store_miss([key], ctx)
            ready = rng.random() < 0.3
            lease_count = rng.choice((0, 0, 0, 1, 2)) if with_retention else 0
            for p in policies:
                chunk = ChunkStatus(next_chunk_id)
                chunk.ref_cnt = 0 if ready else -1
                chunk.lease_cnt = lease_count
                p.insert(key, chunk, ctx)
            inserted_by_req[ctx.req_id].add(key)
            next_chunk_id += 1
        elif kind < 0.38:
            pending = [
                k
                for k, c in {**reference.t1, **reference.t2}.items()
                if c.ref_cnt in (-1, 1)
            ]
            if not pending:
                continue
            key = rng.choice(pending)
            for p in policies:
                chunk = p.get(key)
                assert chunk is not None
                chunk.ref_cnt = 0
                p.mark_evictable(key)
        elif kind < 0.48:
            evictable = [
                k for k, c in {**reference.t1, **reference.t2}.items() if c.ref_cnt == 0
            ]
            if not evictable:
                continue
            key = rng.choice(evictable)
            for p in policies:
                chunk = p.get(key)
                assert chunk is not None
                p.mark_non_evictable(key)
                chunk.ref_cnt = 1
        elif with_retention and kind < 0.56:
            resident = list({**reference.t1, **reference.t2})
            if not resident:
                continue
            key = rng.choice(resident)
            lease_count = rng.randrange(3)
            for p in policies:
                chunk = p.get(key)
                assert chunk is not None
                previously_retained = chunk.retained
                chunk.lease_cnt = lease_count
                if chunk.retained != previously_retained:
                    p.on_retention_changed(key, chunk.retained)
        elif kind < 0.65:
            if not request_keys:
                continue
            keys = rng.sample(request_keys, rng.randrange(1, len(request_keys) + 1))
            for p in policies:
                p.on_request_access(keys, ctx)
            for k in keys:
                chunk = reference.get(k)
                if (
                    chunk is not None
                    and chunk.is_ready
                    and k not in inserted_by_req[ctx.req_id]
                ):
                    reused_by_req[ctx.req_id].add(k)
        elif kind < 0.75:
            groups = (tuple(request_keys),)
            reused = reused_by_req[ctx.req_id]
            insertion_only = inserted_by_req[ctx.req_id] - reused
            for p in policies:
                p.on_request_finished(groups, insertion_only, reused, ctx)
            contexts.remove(ctx)
            inserted_by_req.pop(ctx.req_id, None)
            reused_by_req.pop(ctx.req_id, None)
        elif kind < 0.94:
            n = rng.randrange(0, 8)
            protected = set(rng.sample(keyspace, rng.randrange(0, 12)))
            results = [_evicted(p.evict(n, protected)) for p in policies]
            assert results[0] == results[1], f"seed {seed} op {op}"
        elif kind < 0.992:
            resident = list({**reference.t1, **reference.t2})
            if not resident:
                continue
            key = rng.choice(resident)
            for p in policies:
                p.remove(key)
        else:
            for p in policies:
                p.clear()
            contexts.clear()
            inserted_by_req.clear()
            reused_by_req.clear()

        assert _state(reference) == _state(policy), f"seed {seed} op {op}"
        _assert_index_invariant(policy)

    # Drain both policies completely: the full eviction order must match.
    for p in policies:
        for key, chunk in list(p.t1.items()) + list(p.t2.items()):
            if chunk.ref_cnt != 0:
                chunk.ref_cnt = 0
                p.mark_evictable(key)
    total = len(reference.t1) + len(reference.t2)
    assert _evicted(reference.evict(total, set())) == _evicted(
        policy.evict(total, set())
    )
    _assert_index_invariant(policy)


def test_arc_unpin_restores_logical_order_in_t1_and_t2():
    policy = ARCCachePolicy(16)
    ctx = ReqContext(req_id="init")
    t1_keys = [_key(i) for i in range(4)]
    t2_keys = [_key(100 + i) for i in range(4)]
    for i, key in enumerate(t1_keys + t2_keys):
        policy.insert(key, _ready_chunk(i), ctx)
    policy.on_request_finished((tuple(t2_keys),), set(), set(t2_keys), ctx)
    # T1 order: t1_keys[0..3]; T2 order: t2_keys[3..0] (reversed on finish).
    t2_oldest = next(iter(policy.t2))

    # Pin the oldest T1 and T2 chunks, then insert newer chunks into T1 and T2.
    policy.mark_non_evictable(t1_keys[0])
    policy.t1[t1_keys[0]].ref_cnt = 1
    policy.mark_non_evictable(t2_oldest)
    policy.t2[t2_oldest].ref_cnt = 1

    newer_t1 = _key(200)
    newer_t2 = _key(201)
    ctx2 = ReqContext(req_id="newer")
    policy.insert(newer_t1, _ready_chunk(200), ctx2)
    policy.insert(newer_t2, _ready_chunk(201), ctx2)
    policy.on_request_finished(((newer_t2,),), set(), {newer_t2}, ctx2)

    # Unpin both old chunks: they must return to the front of their partitions.
    policy.t1[t1_keys[0]].ref_cnt = 0
    policy.mark_evictable(t1_keys[0])
    policy.t2[t2_oldest].ref_cnt = 0
    policy.mark_evictable(t2_oldest)
    _assert_index_invariant(policy)

    # target_t1_size = 0 -> evict from T1 first.
    evicted = policy.evict(1, set())
    assert evicted is not None and [k for k, _ in evicted] == [t1_keys[0]]

    # Force T2 eviction next.
    policy.target_t1_size = 16
    evicted = policy.evict(1, set())
    assert evicted is not None and [k for k, _ in evicted] == [t2_oldest]
    _assert_index_invariant(policy)


def test_arc_retention_changes_while_non_evictable_and_evictable():
    policy = ARCCachePolicy(16)
    ctx = ReqContext(req_id="r")
    k_pending_gain = _key(0)
    k_pending_drop = _key(1)
    k_evictable_toggle = _key(2)
    k_newer = _key(3)

    # Write-pending chunk gains a lease before becoming evictable.
    c0 = ChunkStatus(0)
    policy.insert(k_pending_gain, c0, ctx)
    c0.lease_cnt = 1
    policy.on_retention_changed(k_pending_gain, True)
    c0.ref_cnt = 0
    policy.mark_evictable(k_pending_gain)

    # Write-pending chunk inserted with a lease loses it before becoming ready.
    c1 = ChunkStatus(1)
    c1.lease_cnt = 1
    policy.insert(k_pending_drop, c1, ctx)
    c1.lease_cnt = 0
    policy.on_retention_changed(k_pending_drop, False)
    c1.ref_cnt = 0
    policy.mark_evictable(k_pending_drop)

    # Evictable chunk gains a lease, newer chunk arrives, then lease drops.
    c2 = _ready_chunk(2)
    policy.insert(k_evictable_toggle, c2, ctx)
    c2.lease_cnt = 1
    policy.on_retention_changed(k_evictable_toggle, True)
    policy.insert(k_newer, _ready_chunk(3), ctx)
    c2.lease_cnt = 0
    policy.on_retention_changed(k_evictable_toggle, False)

    _assert_index_invariant(policy)
    evicted = policy.evict(4, set())
    assert evicted is not None
    # Unretained in original rank order first, retained last.
    assert [k for k, _ in evicted] == [
        k_pending_drop,
        k_evictable_toggle,
        k_newer,
        k_pending_gain,
    ]
    _assert_index_invariant(policy)


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("retained", [False, True])
def test_arc_t1_to_t2_promotion_updates_index_bucket(pinned: bool, retained: bool):
    policy = ARCCachePolicy(8)
    k = _key(0)
    c = _ready_chunk(0, lease_cnt=int(retained))
    ctx = ReqContext(req_id="r0")
    policy.insert(k, c, ctx)
    if pinned:
        policy.mark_non_evictable(k)
        c.ref_cnt = 1
    _assert_index_invariant(policy)

    # Promote T1 -> T2 via request finish.
    policy.on_request_finished(((k,),), set(), {k}, ReqContext(req_id="r1"))
    assert k in policy.t2 and k not in policy.t1
    _assert_index_invariant(policy)

    if pinned:
        c.ref_cnt = 0
        policy.mark_evictable(k)
        _assert_index_invariant(policy)

    assert policy._evictable[k] == (2 | int(retained))
    evicted = policy.evict(1, set())
    assert evicted == [(k, c)]
    _assert_index_invariant(policy)


def test_arc_failed_and_non_positive_eviction_preserve_index():
    policy = ARCCachePolicy(8)
    ctx = ReqContext(req_id="r")
    keys = [_key(i) for i in range(4)]
    for i, k in enumerate(keys):
        policy.insert(k, _ready_chunk(i, lease_cnt=int(i < 2)), ctx)
    policy.mark_non_evictable(keys[3])
    policy.t1[keys[3]].ref_cnt = 1
    _assert_index_invariant(policy)

    before = _state(policy)
    assert policy.evict(0, set()) == []
    assert policy.evict(-2, set()) == []
    # Fast-fail: 4 requested > 3 evictable.
    assert policy.evict(4, set()) is None
    # Protected failure across unretained + retained passes.
    assert policy.evict(3, {keys[0]}) is None
    assert _state(policy) == before
    _assert_index_invariant(policy)


def test_arc_repeated_pin_and_retention_cycles_keep_one_index_entry():
    policy = ARCCachePolicy(4)
    k = _key(0)
    c = _ready_chunk(0)
    policy.insert(k, c, ReqContext(req_id="r"))

    for i in range(500):
        policy.mark_non_evictable(k)
        c.ref_cnt = 1
        c.lease_cnt = i % 2
        policy.on_retention_changed(k, c.retained)
        c.ref_cnt = 0
        policy.mark_evictable(k)
        c.lease_cnt = (i + 1) % 2
        policy.on_retention_changed(k, c.retained)

    assert sum(len(idx) for idx in policy._indexes) == 1
    _assert_index_invariant(policy)
    assert policy.evict(1, set()) == [(k, c)]
    _assert_index_invariant(policy)


def test_eviction_index_reuses_tail_after_tail_empties():
    index: EvictionIndex[int] = EvictionIndex()
    k0, k1, k2, k3 = (_key(i) for i in range(4))
    index.add(k1, 10)
    index.add(k0, 5)  # out of order -> sorted_entries
    assert k1 in index.tail and k0 in index.sorted_ranks

    # Emptying tail while sorted_ranks is non-empty must still allow new
    # monotonic keys to append to tail in O(1).
    index.discard(k1)
    assert not index.tail and k0 in index.sorted_ranks

    index.add(k2, 20)
    index.add(k3, 30)
    assert list(index.tail) == [k2, k3]
    assert [key for _, key in index] == [k0, k2, k3]


def _wrap_indexes(policy: ARCCachePolicy) -> tuple[_CountingIndex, ...]:
    wrapped = tuple(_CountingIndex(idx) for idx in policy._indexes)
    policy._indexes = wrapped  # type: ignore[assignment]
    return wrapped


def test_arc_evict_skips_retained_chunks_in_o_k():
    n_total = 4096
    n_retained = n_total - 16
    policy = ARCCachePolicy(n_total)
    ctx = ReqContext(req_id="init")
    keys = [_key(i) for i in range(n_total)]
    for i, k in enumerate(keys):
        policy.insert(k, _ready_chunk(i, lease_cnt=int(i < n_retained)), ctx)
    # Promote half of retained and half of unretained to T2.
    promoted = keys[: n_retained // 2] + keys[n_retained : n_retained + 8]
    policy.on_request_finished((tuple(promoted),), set(), set(promoted), ctx)
    policy.target_t1_size = n_total // 2

    wrapped = _wrap_indexes(policy)
    protected = {keys[n_retained + 8], keys[n_retained + 9]}
    evicted = policy.evict(8, protected)

    assert evicted is not None and len(evicted) == 8
    assert all(not c.retained for _, c in evicted)
    # Zero retained buckets touched; unretained buckets yield only k + protected.
    assert wrapped[1].yielded == 0
    assert wrapped[3].yielded == 0
    assert wrapped[0].yielded + wrapped[2].yielded <= 8 + len(protected)


def test_arc_evict_skips_write_pending_and_pinned_chunks_in_o_k():
    n_total = 4096
    n_pending = 2040
    n_pinned = 2040
    policy = ARCCachePolicy(n_total)
    ctx = ReqContext(req_id="init")
    for i in range(n_pending):
        policy.insert(_key(i), ChunkStatus(i), ctx)  # ref_cnt == -1
    for i in range(n_pending, n_pending + n_pinned):
        c = _ready_chunk(i)
        policy.insert(_key(i), c, ctx)
        policy.mark_non_evictable(_key(i))
        c.ref_cnt = 1
    for i in range(n_pending + n_pinned, n_total):
        policy.insert(_key(i), _ready_chunk(i), ctx)

    wrapped = _wrap_indexes(policy)
    evicted = policy.evict(8, set())

    assert evicted is not None and len(evicted) == 8
    assert sum(w.yielded for w in wrapped) == 8


def test_arc_evict_all_retained_enters_retained_bucket_directly():
    n_total = 4096
    policy = ARCCachePolicy(n_total)
    ctx = ReqContext(req_id="init")
    for i in range(n_total):
        policy.insert(_key(i), _ready_chunk(i, lease_cnt=1), ctx)

    wrapped = _wrap_indexes(policy)
    evicted = policy.evict(8, set())

    assert evicted is not None and len(evicted) == 8
    assert wrapped[0].yielded == 0
    assert wrapped[2].yielded == 0
    assert wrapped[1].yielded + wrapped[3].yielded == 8


def test_arc_evict_ineligible_t1_falls_back_to_t2_in_o_k():
    n_t1 = 4096
    n_t2 = 16
    policy = ARCCachePolicy(n_t1 + n_t2)
    ctx = ReqContext(req_id="init")
    t2_keys = [_key(i) for i in range(n_t2)]
    for i, k in enumerate(t2_keys):
        policy.insert(k, _ready_chunk(i), ctx)
    policy.on_request_finished((tuple(t2_keys),), set(), set(t2_keys), ctx)

    for i in range(n_t2, n_t2 + n_t1):
        # Mix retained and write-pending chunks in T1.
        c = _ready_chunk(i, lease_cnt=1) if i % 2 == 0 else ChunkStatus(i)
        policy.insert(_key(i), c, ctx)
    policy.target_t1_size = 0  # prefers T1, which has no unretained evictable

    wrapped = _wrap_indexes(policy)
    evicted = policy.evict(8, set())

    assert evicted is not None and len(evicted) == 8
    assert wrapped[0].yielded == 0
    assert wrapped[1].yielded == 0
    assert wrapped[2].yielded == 8


def test_arc_manager_store_with_many_retained_chunks_stays_o_k():
    """End-to-end manager test verifying hooks wire retention into ARC."""
    n_total = 2048
    n_retained = n_total - 16
    mgr = CPUOffloadingManager(num_chunks=n_total, cache_policy="arc")
    policy = mgr._policy
    assert isinstance(policy, ARCCachePolicy)

    keys = [_key(i) for i in range(n_total)]
    retain_ctx = ReqContext(
        req_id="retained",
        kv_hints=KvHintsEnvelope(
            "0.1",
            "m0",
            [KvHintAction("a0", "cpu.retain", "1.0", {"lease_id": "lease-0"})],
        ),
    )
    mgr.on_new_request(retain_ctx)
    out = mgr.prepare_store(
        keys[:n_retained], retain_ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    assert out is not None
    mgr.complete_store(keys[:n_retained], retain_ctx, trigger=StoreTrigger.ON_COMPUTE)
    mgr.on_request_finished(retain_ctx)

    unretained_ctx = ReqContext(req_id="unretained")
    mgr.on_new_request(unretained_ctx)
    out_u = mgr.prepare_store(
        keys[n_retained:], unretained_ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    assert out_u is not None
    mgr.complete_store(
        keys[n_retained:], unretained_ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    mgr.on_request_finished(unretained_ctx)

    wrapped = _wrap_indexes(policy)
    new_keys = [_key(n_total + i) for i in range(8)]
    out2 = mgr.prepare_store(
        new_keys, ReqContext(req_id="req-new"), trigger=StoreTrigger.ON_COMPUTE
    )
    assert out2 is not None and len(out2.evicted_keys) == 8
    assert wrapped[1].yielded == 0
    assert wrapped[3].yielded == 0
    assert wrapped[0].yielded + wrapped[2].yielded == 8
