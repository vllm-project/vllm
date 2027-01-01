# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Targeted tests for the evictable-chunk indexes in ARCCachePolicy."""

from collections.abc import Iterator

import pytest

from tests.v1.kv_offload.conftest import positions_for
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.kv_offload.base import (
    OffloadKey,
    ReqContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.policies.arc import ARCCachePolicy
from vllm.v1.kv_offload.cpu.policies.base import ChunkStatus
from vllm.v1.kv_offload.cpu.policies.eviction_index import EvictionIndex


class _CountingTail:
    """Wrapper counting tail entries popped during fast-path eviction."""

    def __init__(self, parent: "_CountingIndex", wrapped) -> None:
        self._parent = parent
        self._wrapped = wrapped

    def popitem(self, last: bool = True):
        self._parent.yielded += 1
        return self._wrapped.popitem(last=last)

    def __len__(self) -> int:
        return len(self._wrapped)

    def __bool__(self) -> bool:
        return bool(self._wrapped)

    def __iter__(self):
        return iter(self._wrapped)

    def __contains__(self, key: object) -> bool:
        return key in self._wrapped

    def __getitem__(self, key):
        return self._wrapped[key]

    def __setitem__(self, key, value) -> None:
        self._wrapped[key] = value

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)


class _CountingIndex:
    """Wrapper counting entries yielded during an eviction scan."""

    def __init__(self, wrapped: EvictionIndex[int]) -> None:
        self._wrapped = wrapped
        self._tail = _CountingTail(self, wrapped.tail)
        self.yielded = 0

    @property
    def tail(self) -> _CountingTail:
        return self._tail

    def __iter__(self) -> Iterator[tuple[int, OffloadKey]]:
        for item in self._wrapped:
            self.yielded += 1
            yield item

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
            index = policy._indexes[in_t2][retained]
            sorted_entries = list(index.sorted_entries)
            assert sorted_entries == sorted(
                (rank, key) for key, rank in index.sorted_ranks.items()
            )
            tail_entries = [(rank, key) for key, rank in index.tail.items()]
            assert tail_entries == sorted(tail_entries)
            assert index.tail.keys().isdisjoint(index.sorted_ranks.keys())
            for rank, key in tail_entries + sorted_entries:
                assert key not in indexed_keys
                indexed_keys.add(key)
                assert key in partition
                chunk = partition[key]
                assert chunk.ref_cnt == 0
                assert chunk.retained == retained
                assert policy._ranks[key] == rank
                assert policy._evictable[key] == (in_t2, retained)

    expected_evictable = {k for k, c in all_chunks.items() if c.ref_cnt == 0}
    assert indexed_keys == set(policy._evictable) == expected_evictable


def _wrap_indexes(
    policy: ARCCachePolicy,
) -> tuple[
    tuple[_CountingIndex, _CountingIndex], tuple[_CountingIndex, _CountingIndex]
]:
    wrapped = (
        (_CountingIndex(policy._indexes[0][0]), _CountingIndex(policy._indexes[0][1])),
        (_CountingIndex(policy._indexes[1][0]), _CountingIndex(policy._indexes[1][1])),
    )
    policy._indexes = wrapped  # type: ignore[assignment]
    return wrapped


def test_arc_unpin_restores_logical_order_in_t1_and_t2():
    policy = ARCCachePolicy(16)
    ctx = ReqContext(req_id="init")
    t1_keys = [_key(i) for i in range(4)]
    t2_keys = [_key(100 + i) for i in range(4)]
    for i, key in enumerate(t1_keys + t2_keys):
        policy.insert(key, _ready_chunk(i), None, ctx)
    policy.on_request_finished(t2_keys, set(t2_keys), ctx)
    t2_oldest = next(iter(policy.t2))

    # Pin the oldest T1 and T2 chunks, then insert newer chunks into T1 and T2.
    policy.mark_non_evictable(t1_keys[0])
    policy.t1[t1_keys[0]].ref_cnt = 1
    policy.mark_non_evictable(t2_oldest)
    policy.t2[t2_oldest].ref_cnt = 1

    newer_t1 = _key(200)
    newer_t2 = _key(201)
    ctx2 = ReqContext(req_id="newer")
    policy.insert(newer_t1, _ready_chunk(200), None, ctx2)
    policy.insert(newer_t2, _ready_chunk(201), None, ctx2)
    policy.on_request_finished([newer_t2], {newer_t2}, ctx2)

    # Unpin both old chunks: they must return to the front of their partitions.
    policy.t1[t1_keys[0]].ref_cnt = 0
    policy.mark_evictable([t1_keys[0]])
    policy.t2[t2_oldest].ref_cnt = 0
    policy.mark_evictable([t2_oldest])
    _assert_index_invariant(policy)

    evicted = policy.evict(1, set())
    assert evicted is not None and [k for k, _ in evicted] == [t1_keys[0]]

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
    policy.insert(k_pending_gain, c0, None, ctx)
    c0.lease_cnt = 1
    policy.on_retention_changed(k_pending_gain, True)
    c0.ref_cnt = 0
    policy.mark_evictable([k_pending_gain])

    # Write-pending chunk inserted with a lease loses it before becoming ready.
    c1 = ChunkStatus(1)
    c1.lease_cnt = 1
    policy.insert(k_pending_drop, c1, None, ctx)
    c1.lease_cnt = 0
    policy.on_retention_changed(k_pending_drop, False)
    c1.ref_cnt = 0
    policy.mark_evictable([k_pending_drop])

    # Evictable chunk gains a lease, newer chunk arrives, then lease drops.
    c2 = _ready_chunk(2)
    policy.insert(k_evictable_toggle, c2, None, ctx)
    c2.lease_cnt = 1
    policy.on_retention_changed(k_evictable_toggle, True)
    policy.insert(k_newer, _ready_chunk(3), None, ctx)
    c2.lease_cnt = 0
    policy.on_retention_changed(k_evictable_toggle, False)

    _assert_index_invariant(policy)
    evicted = policy.evict(4, set())
    assert evicted is not None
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
    policy.insert(k, c, None, ReqContext(req_id="r0"))
    if pinned:
        policy.mark_non_evictable(k)
        c.ref_cnt = 1
    _assert_index_invariant(policy)

    policy.on_request_finished([k], {k}, ReqContext(req_id="r1"))
    assert k in policy.t2 and k not in policy.t1
    _assert_index_invariant(policy)

    if pinned:
        c.ref_cnt = 0
        policy.mark_evictable([k])
        _assert_index_invariant(policy)

    assert policy._evictable[k] == (True, retained)
    assert policy.evict(1, set()) == [(k, c)]
    _assert_index_invariant(policy)


def test_arc_failed_and_non_positive_eviction_preserve_index():
    policy = ARCCachePolicy(8)
    ctx = ReqContext(req_id="r")
    keys = [_key(i) for i in range(4)]
    for i, k in enumerate(keys):
        policy.insert(k, _ready_chunk(i, lease_cnt=int(i < 2)), None, ctx)
    policy.mark_non_evictable(keys[3])
    policy.t1[keys[3]].ref_cnt = 1
    _assert_index_invariant(policy)

    before_t1 = list(policy.t1)
    assert policy.evict(0, set()) == []
    assert policy.evict(-2, set()) == []
    assert policy.evict(4, set()) is None
    assert policy.evict(3, {keys[0]}) is None
    assert list(policy.t1) == before_t1
    _assert_index_invariant(policy)


def test_arc_repeated_pin_and_retention_cycles_keep_one_index_entry():
    policy = ARCCachePolicy(4)
    k = _key(0)
    c = _ready_chunk(0)
    policy.insert(k, c, None, ReqContext(req_id="r"))

    for i in range(200):
        policy.mark_non_evictable(k)
        c.ref_cnt = 1
        c.lease_cnt = i % 2
        policy.on_retention_changed(k, c.retained)
        c.ref_cnt = 0
        policy.mark_evictable([k])
        c.lease_cnt = (i + 1) % 2
        policy.on_retention_changed(k, c.retained)

    total_indexed = sum(
        len(idx.tail) + len(idx.sorted_ranks)
        for part in policy._indexes
        for idx in part
    )
    assert total_indexed == 1
    _assert_index_invariant(policy)
    assert policy.evict(1, set()) == [(k, c)]
    _assert_index_invariant(policy)


def test_arc_evict_skips_retained_chunks_in_o_k():
    n_total = 4096
    n_retained = n_total - 16
    policy = ARCCachePolicy(n_total)
    ctx = ReqContext(req_id="init")
    keys = [_key(i) for i in range(n_total)]
    for i, k in enumerate(keys):
        policy.insert(k, _ready_chunk(i, lease_cnt=int(i < n_retained)), None, ctx)
    promoted = keys[: n_retained // 2] + keys[n_retained : n_retained + 8]
    policy.on_request_finished(promoted, set(promoted), ctx)
    policy.target_t1_size = n_total // 2

    wrapped = _wrap_indexes(policy)
    protected = {keys[n_retained + 8], keys[n_retained + 9]}
    evicted = policy.evict(8, protected)

    assert evicted is not None and len(evicted) == 8
    assert all(not c.retained for _, c in evicted)
    assert wrapped[0][1].yielded == 0
    assert wrapped[1][1].yielded == 0
    assert wrapped[0][0].yielded + wrapped[1][0].yielded <= 8 + len(protected)


def test_arc_evict_skips_write_pending_and_pinned_chunks_in_o_k():
    n_total = 4096
    n_pending = 2040
    n_pinned = 2040
    policy = ARCCachePolicy(n_total)
    ctx = ReqContext(req_id="init")
    for i in range(n_pending):
        policy.insert(_key(i), ChunkStatus(i), None, ctx)
    for i in range(n_pending, n_pending + n_pinned):
        c = _ready_chunk(i)
        policy.insert(_key(i), c, None, ctx)
        policy.mark_non_evictable(_key(i))
        c.ref_cnt = 1
    for i in range(n_pending + n_pinned, n_total):
        policy.insert(_key(i), _ready_chunk(i), None, ctx)

    wrapped = _wrap_indexes(policy)
    evicted = policy.evict(8, set())

    assert evicted is not None and len(evicted) == 8
    assert sum(w.yielded for part in wrapped for w in part) == 8


def test_arc_evict_all_retained_enters_retained_bucket_directly():
    n_total = 4096
    policy = ARCCachePolicy(n_total)
    ctx = ReqContext(req_id="init")
    for i in range(n_total):
        policy.insert(_key(i), _ready_chunk(i, lease_cnt=1), None, ctx)

    wrapped = _wrap_indexes(policy)
    evicted = policy.evict(8, set())

    assert evicted is not None and len(evicted) == 8
    assert wrapped[0][0].yielded == 0
    assert wrapped[1][0].yielded == 0
    assert wrapped[0][1].yielded + wrapped[1][1].yielded == 8


def test_arc_evict_ineligible_t1_falls_back_to_t2_in_o_k():
    n_t1 = 4096
    n_t2 = 16
    policy = ARCCachePolicy(n_t1 + n_t2)
    ctx = ReqContext(req_id="init")
    t2_keys = [_key(i) for i in range(n_t2)]
    for i, k in enumerate(t2_keys):
        policy.insert(k, _ready_chunk(i), None, ctx)
    policy.on_request_finished(t2_keys, set(t2_keys), ctx)

    for i in range(n_t2, n_t2 + n_t1):
        c = _ready_chunk(i, lease_cnt=1) if i % 2 == 0 else ChunkStatus(i)
        policy.insert(_key(i), c, None, ctx)
    policy.target_t1_size = 0

    wrapped = _wrap_indexes(policy)
    evicted = policy.evict(8, set())

    assert evicted is not None and len(evicted) == 8
    assert wrapped[0][0].yielded == 0
    assert wrapped[0][1].yielded == 0
    assert wrapped[1][0].yielded == 8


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
    positions = positions_for(keys)
    mgr.on_new_request(retain_ctx)
    out = mgr.prepare_store(
        keys[:n_retained],
        positions[:n_retained],
        retain_ctx,
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert out is not None
    mgr.complete_store(
        keys[:n_retained],
        positions[:n_retained],
        retain_ctx,
        trigger=StoreTrigger.ON_COMPUTE,
    )
    mgr.on_request_finished(retain_ctx)

    unretained_ctx = ReqContext(req_id="unretained")
    mgr.on_new_request(unretained_ctx)
    out_u = mgr.prepare_store(
        keys[n_retained:],
        positions[n_retained:],
        unretained_ctx,
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert out_u is not None
    mgr.complete_store(
        keys[n_retained:],
        positions[n_retained:],
        unretained_ctx,
        trigger=StoreTrigger.ON_COMPUTE,
    )
    mgr.on_request_finished(unretained_ctx)

    wrapped = _wrap_indexes(policy)
    new_keys = [_key(n_total + i) for i in range(8)]
    out2 = mgr.prepare_store(
        new_keys,
        positions_for(new_keys),
        ReqContext(req_id="req-new"),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert out2 is not None and len(out2.evicted_keys) == 8
    assert wrapped[0][1].yielded == 0
    assert wrapped[1][1].yielded == 0
    assert wrapped[0][0].yielded + wrapped[1][0].yielded == 8


def test_arc_mark_evictable_batches_across_partitions_and_retention():
    policy = ARCCachePolicy(32)
    ctx = ReqContext(req_id="init")
    keys = [_key(i) for i in range(8)]
    chunks = [ChunkStatus(i) for i in range(8)]
    for i, (key, chunk) in enumerate(zip(keys, chunks)):
        if i % 2 == 1:
            chunk.lease_cnt = 1
        policy.insert(key, chunk, None, ctx)
    # Promote keys[4..7] to T2 while still pinned.
    policy.on_request_finished(keys[4:], set(keys[4:]), ctx)
    for chunk in chunks:
        chunk.ref_cnt = 0
    # Pass out of rank order across all four (in_t2, retained) buckets.
    policy.mark_evictable(
        [keys[7], keys[2], keys[5], keys[0], keys[6], keys[3], keys[4], keys[1]]
    )
    _assert_index_invariant(policy)
    evicted = policy.evict(8, set())
    assert evicted is not None
    assert {k for k, _ in evicted} == set(keys)
    _assert_index_invariant(policy)


def test_arc_evict_fast_path_and_running_fallback():
    policy = ARCCachePolicy(4)
    ctx = ReqContext(req_id="init")
    t1_keys = [_key(i) for i in range(3)]
    t2_keys = [_key(10 + i) for i in range(2)]
    t1_chunks = [ChunkStatus(i, num_slots=2 if i == 0 else 1) for i in range(3)]
    t2_chunks = [ChunkStatus(10 + i, num_slots=2 if i == 0 else 1) for i in range(2)]
    for key, chunk in zip(t1_keys + t2_keys, t1_chunks + t2_chunks):
        chunk.ref_cnt = 0
        policy.insert(key, chunk, None, ctx)
    policy.on_request_finished(t2_keys, set(t2_keys), ctx)
    policy.target_t1_size = 2.7  # int(2.7) == 2; exercises truncation parity.

    # t1_slots=4 >= 2 -> pops t1_keys[0] (2 slots), then t1_slots=2 >= 2
    # -> pops t1_keys[1] (1 slot), total=3.
    evicted = policy.evict(3, set())
    assert evicted is not None
    assert [k for k, _ in evicted] == [t1_keys[0], t1_keys[1]]
    assert policy._t1_slots == 1
    assert policy._b1_slots == 3
    _assert_index_invariant(policy)

    # Next eviction falls back to T2, bringing B1 to 4 and B2 to 3 (capacity=4).
    evicted2 = policy.evict(4, set())
    assert evicted2 is not None
    assert [k for k, _ in evicted2] == [t2_keys[1], t2_keys[0], t1_keys[2]]
    assert policy._b1_slots == 4
    assert policy._b2_slots == 3
    _assert_index_invariant(policy)

    # Push B1 past capacity=4 through the fast path so _trim_ghosts() evicts t1_keys[0].
    t1_extra = _key(100)
    policy.insert(t1_extra, _ready_chunk(100), None, ctx)
    evicted_b1 = policy.evict(1, set())
    assert evicted_b1 is not None
    assert [k for k, _ in evicted_b1] == [t1_extra]
    assert policy._b1_slots == 3
    assert t1_keys[0] not in policy.b1
    assert t1_extra in policy.b1
    _assert_index_invariant(policy)

    # Push B2 past capacity=4 through the fast path so _trim_ghosts() evicts t2_keys[1].
    t2_extra = _key(101)
    t2_extra_chunk = ChunkStatus(101, num_slots=2)
    t2_extra_chunk.ref_cnt = 0
    policy.insert(t2_extra, t2_extra_chunk, None, ctx)
    policy.on_request_finished([t2_extra], {t2_extra}, ctx)
    evicted_b2 = policy.evict(1, set())
    assert evicted_b2 is not None
    assert [k for k, _ in evicted_b2] == [t2_extra]
    assert policy._b2_slots == 4
    assert t2_keys[1] not in policy.b2
    assert t2_extra in policy.b2
    _assert_index_invariant(policy)

    # Running fallback: tail-first eviction and atomic failure.
    policy_r = ARCCachePolicy(8)
    done_keys = [_key(20 + i) for i in range(2)]
    run_keys = [_key(30 + i) for i in range(3)]
    for i, key in enumerate(done_keys):
        policy_r.insert(key, _ready_chunk(20 + i), None, ReqContext(req_id="done"))
    policy_r.on_request_finished(done_keys, set(), ReqContext(req_id="done"))
    for i, key in enumerate(run_keys):
        policy_r.insert(
            key, _ready_chunk(30 + i), (i + 1) * 16, ReqContext(req_id="active")
        )
    policy_r.target_t1_size = 0.0

    evicted_fb = policy_r.evict(3, set())
    assert evicted_fb is not None
    assert [k for k, _ in evicted_fb] == [done_keys[1], done_keys[0], run_keys[2]]
    _assert_index_invariant(policy_r)

    before_t1 = list(policy_r.t1)
    before_b1 = list(policy_r.b1)
    assert policy_r.evict(10, set()) is None
    assert list(policy_r.t1) == before_t1
    assert list(policy_r.b1) == before_b1
    _assert_index_invariant(policy_r)


def test_arc_on_request_finished_updates_tail_order_and_promotes_to_t2():
    policy = ARCCachePolicy(16)
    keys = [_key(i) for i in range(4)]
    chunks = [_ready_chunk(i) for i in range(4)]
    r1 = ReqContext(req_id="r1")
    r2 = ReqContext(req_id="r2")

    for i, (key, chunk) in enumerate(zip(keys, chunks)):
        policy.insert(key, chunk, (i + 1) * 16, r1)
    policy.on_request_access(keys[:2], {keys[0]: 16, keys[1]: 32}, r2)
    policy.mark_non_evictable(keys[0])
    chunks[0].ref_cnt = 1

    policy.on_request_finished(keys, set(), r1)
    assert list(policy.t1) == list(reversed(keys))
    assert not policy.t2
    _assert_index_invariant(policy)

    # r2 reuses keys[0] (pinned) and keys[1] (evictable) -> both promote to T2.
    policy.on_request_finished(keys[:2], {keys[0], keys[1]}, r2)
    assert list(policy.t1) == [keys[3], keys[2]]
    assert list(policy.t2) == [keys[1], keys[0]]
    assert not policy._running
    _assert_index_invariant(policy)

    # Refresh keys[1] inside T2 while already in T2's tail.
    policy.on_request_finished([keys[1]], set(), ReqContext(req_id="r3"))
    assert list(policy.t2) == [keys[0], keys[1]]
    chunks[0].ref_cnt = 0
    policy.mark_evictable([keys[0]])
    _assert_index_invariant(policy)
