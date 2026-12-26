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


class _CountingIndex:
    """Wrapper counting entries yielded during an eviction scan."""

    def __init__(self, wrapped: EvictionIndex[int]) -> None:
        self._wrapped = wrapped
        self.yielded = 0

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


def test_arc_insert_batch_matches_per_key_insert():
    single = ARCCachePolicy(16)
    batched = ARCCachePolicy(16)
    ctx = ReqContext(req_id="arc-batch")
    keys = [_key(i) for i in range(6)]
    positions = {keys[i]: (i + 1) * 16 for i in range(5)}
    # Seed ghost lists so both policies exercise b1/b2 removal on insert.
    for p in (single, batched):
        p.b1[keys[0]] = None
        p.b2[keys[1]] = None

    for i, key in enumerate(keys):
        single.insert(key, ChunkStatus(i), positions.get(key), ctx)
    batched.insert_batch(keys, [ChunkStatus(i) for i in range(6)], positions, ctx)

    assert list(single.t1) == list(batched.t1)
    assert single._ranks == batched._ranks
    assert single._next_rank == batched._next_rank
    assert single._running == batched._running
    assert single._running_by_request["arc-batch"].entries == (
        batched._running_by_request["arc-batch"].entries
    )
    assert not batched.b1 and not batched.b2
    _assert_index_invariant(batched)

    for p in (single, batched):
        for key in keys:
            p.t1[key].ref_cnt = 0
        p.mark_evictable(keys)
    _assert_index_invariant(batched)
    assert [k for k, _ in single.evict(6, set()) or []] == [
        k for k, _ in batched.evict(6, set()) or []
    ]
