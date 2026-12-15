# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy-offload ordering in SimpleCPUOffloadScheduler and its eviction diagnostics.

Covers the three lazy ordering optimizations (reverse copy submission, whole
release batches, order-preserving reinsertion after a store completes) and the
KV_EVICT_WITHOUT_CPU_COPY instrumentation.

Queue notation in comments: head (evicted first) on the left.
"""

from __future__ import annotations

import dataclasses
import json
import random

import pytest

from tests.v1.simple_kv_offload.test_scheduler import (
    _BYTES_PER_BLOCK,
    BLOCK_SIZE,
    SchedulerFixture,
    _allocate_gpu_blocks,
    _make_kv_cache_config,
    _make_vllm_config,
    make_request,
    make_scheduler,
    make_scheduler_output,
    simulate_store_completion,
)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import KVCacheBlock, make_block_hash_with_group_id
from vllm.v1.simple_kv_offload.evict_diag import EVENT_NAME
from vllm.v1.simple_kv_offload.manager import (
    EvictDiagConfig,
    LazyOffloadOrdering,
    SimpleCPUOffloadScheduler,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

OFF = LazyOffloadOrdering.disabled()


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _fix(
    num_gpu_blocks: int = 32,
    num_cpu_blocks: int = 32,
    target: int = 8,
    ordering: LazyOffloadOrdering | None = None,
    diag: EvictDiagConfig | None = None,
) -> SchedulerFixture:
    """Lazy scheduler with real GPU/CPU block pools and a fixed target_free.
    The CPU pool has num_cpu_blocks - 1 usable blocks (block 0 is null)."""
    kv_cache_config = _make_kv_cache_config(num_gpu_blocks)
    vllm_config = _make_vllm_config()
    sched = SimpleCPUOffloadScheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        cpu_capacity_bytes=_BYTES_PER_BLOCK * num_cpu_blocks,
        scheduler_block_size=BLOCK_SIZE,
        hash_block_size=BLOCK_SIZE,
        lazy_offload=True,
        lazy_ordering=ordering,
        evict_diag=diag,
    )
    assert sched.num_cpu_blocks == num_cpu_blocks
    gpu_pool = BlockPool(
        num_gpu_blocks=num_gpu_blocks,
        enable_caching=True,
        hash_block_size=BLOCK_SIZE,
        num_hash_lookahead_tokens=vllm_config.num_hash_lookahead_tokens,
    )
    sched.bind_gpu_block_pool(gpu_pool)
    sched._target_free = target
    return SchedulerFixture(
        scheduler=sched,
        gpu_block_pool=gpu_pool,
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
    )


def release(pool: BlockPool, num_blocks: int) -> list[KVCacheBlock]:
    """A finished request: allocate + cache num_blocks blocks, free tail first
    (as KVCacheManager does). Returns blocks in prompt order B1..Bn."""
    blocks = _allocate_gpu_blocks(pool, make_request(num_blocks=num_blocks), num_blocks)
    pool.free_blocks(reversed(blocks))
    return blocks


def to_head(pool: BlockPool) -> list[KVCacheBlock]:
    """Allocate the uncached blocks in front of the cached ones, so the cached
    blocks reach the head of the free queue. Returns the fillers."""
    n = pool.get_num_uncached_free_blocks(pool.num_gpu_blocks)
    return pool.get_new_blocks(n)


def queue_ids(pool: BlockPool) -> list[int]:
    return [b.block_id for b in pool.free_block_queue.get_all_free_blocks()]


def ids(blocks) -> list[int]:
    return [b.block_id for b in blocks]


def scan(fix: SchedulerFixture):
    sched = fix.scheduler
    meta = sched.build_connector_meta(make_scheduler_output({}))
    transfer = sched._store_event_to_blocks.get(meta.store_event)
    return meta, transfer


def check_integrity(pool: BlockPool) -> None:
    """Linked list consistent both ways, count matches, membership == ref 0."""
    q = pool.free_block_queue
    fwd = []
    b = q.fake_free_list_head.next_free_block
    prev = q.fake_free_list_head
    while b is not q.fake_free_list_tail:
        assert b.prev_free_block is prev
        assert b.ref_cnt == 0 and not b.is_null
        fwd.append(b.block_id)
        prev, b = b, b.next_free_block
    assert q.fake_free_list_tail.prev_free_block is prev
    assert len(fwd) == len(set(fwd)) == q.num_free_blocks
    in_q = set(fwd)
    for blk in pool.blocks:
        if blk.is_null:
            continue
        assert blk.ref_cnt >= 0
        assert (blk.ref_cnt == 0) == (blk.block_id in in_q), blk
    if q._cached_head is not None:
        assert q._cached_head.block_id in in_q


# ---------------------------------------------------------------------------
# 1. blocks released together form one batch, stored together
# ---------------------------------------------------------------------------
def test_request_blocks_form_one_release_batch() -> None:
    fix = _fix(target=8)
    pool = fix.gpu_block_pool
    b = release(pool, 5)
    fillers = to_head(pool)
    # B5 B4 B3 B2 B1 at the head
    assert queue_ids(pool)[:5] == ids(reversed(b))
    assert ids(pool.get_release_batch(b[0])) == ids(reversed(b))
    meta, t = scan(fix)
    assert t.release_order == ids(reversed(b))
    assert sorted(meta.store_gpu_blocks) == sorted(ids(b))
    pool.free_blocks(fillers)


def test_coordinator_free_groups_all_kv_groups_into_one_batch() -> None:
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=BLOCK_SIZE)
    pool.enable_release_batch_tracking()
    a = _allocate_gpu_blocks(pool, make_request(num_blocks=2), 2, group_id=0)
    c = _allocate_gpu_blocks(pool, make_request(num_blocks=2), 2, group_id=1)
    with pool.release_batch():
        pool.free_blocks(reversed(a))
        pool.free_blocks(reversed(c))
    assert ids(pool.get_release_batch(a[0])) == ids(reversed(a)) + ids(reversed(c))
    # Separate calls without a scope are separate batches.
    pool2 = BlockPool(
        num_gpu_blocks=16, enable_caching=True, hash_block_size=BLOCK_SIZE
    )
    pool2.enable_release_batch_tracking()
    a = _allocate_gpu_blocks(pool2, make_request(num_blocks=2), 2)
    c = _allocate_gpu_blocks(pool2, make_request(num_blocks=2), 2)
    pool2.free_blocks(reversed(a))
    pool2.free_blocks(reversed(c))
    assert ids(pool2.get_release_batch(a[0])) == ids(reversed(a))


def test_tracking_is_off_without_lazy_connector() -> None:
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=BLOCK_SIZE)
    a = _allocate_gpu_blocks(pool, make_request(num_blocks=3), 3)
    pool.free_blocks(reversed(a))
    assert pool.get_release_batch(a[0]) == []
    assert not pool._block_release_batch


# ---------------------------------------------------------------------------
# 2. the target_free boundary does not split a request batch
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("whole", [True, False])
def test_scan_boundary_does_not_split_batch(whole: bool) -> None:
    ordering = LazyOffloadOrdering(True, whole, True)
    fix = _fix(target=3, ordering=ordering)
    pool = fix.gpu_block_pool
    x = release(pool, 2)
    b = release(pool, 5)
    fillers = to_head(pool)
    # X2 X1 B5 | B4 B3 B2 B1   (target_free = 3)
    assert queue_ids(pool)[:7] == ids(reversed(x)) + ids(reversed(b))
    _, t = scan(fix)
    if whole:
        assert t.release_order == ids(reversed(x)) + ids(reversed(b))
        stats = fix.scheduler.lazy_order_stats
        # X2 brings X1, B5 brings B4..B1.
        assert stats["batch_extensions"] == 2
        assert stats["batch_extension_blocks"] == 1 + 4
        assert stats["batch_extension_beyond_target"] == 1
    else:
        assert t.release_order == ids(reversed(x)) + [b[4].block_id]
    pool.free_blocks(fillers)


# ---------------------------------------------------------------------------
# 3. reverse copy submission, eviction order kept for completion
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("reverse", [True, False])
def test_reverse_copy_submission(reverse: bool) -> None:
    fix = _fix(target=8, ordering=LazyOffloadOrdering(reverse, True, True))
    pool, sched = fix.gpu_block_pool, fix.scheduler
    b = release(pool, 5)
    fillers = to_head(pool)
    meta, t = scan(fix)
    evict_order = ids(reversed(b))
    assert t.release_order == evict_order
    expected = list(reversed(evict_order)) if reverse else evict_order
    assert list(meta.store_gpu_blocks) == expected
    # GPU -> CPU pairs stay consistent: each CPU block gets its GPU block's key.
    pairs = dict(zip(meta.store_gpu_blocks, meta.store_cpu_blocks))
    simulate_store_completion(sched, meta.store_event)
    for blk in b:
        cpu_blk = sched.cpu_block_pool.blocks[pairs[blk.block_id]]
        assert cpu_blk.block_hash == blk.block_hash
    # Completion releases in eviction order on the GPU ...
    assert queue_ids(pool)[:5] == evict_order
    # ... and on the CPU (the CPU LRU also evicts B5 first).
    cpu_q = queue_ids(sched.cpu_block_pool)
    cpu_order = [pairs[g] for g in evict_order]
    assert [c for c in cpu_q if c in set(cpu_order)] == cpu_order
    pool.free_blocks(fillers)


# ---------------------------------------------------------------------------
# 4. independent store events completing out of order
# ---------------------------------------------------------------------------
def test_store_events_complete_out_of_order() -> None:
    fix = _fix(target=2, ordering=LazyOffloadOrdering(True, False, True))
    pool, sched = fix.gpu_block_pool, fix.scheduler
    b = release(pool, 6)
    fillers = to_head(pool)
    m1, _ = scan(fix)  # B6 B5
    m2, _ = scan(fix)  # B4 B3
    m3, _ = scan(fix)  # B2 B1
    for m in (m3, m1, m2):  # complete in a different order
        simulate_store_completion(sched, m.store_event)
        check_integrity(pool)
    assert queue_ids(pool)[:6] == ids(reversed(b))
    pool.free_blocks(fillers)


# ---------------------------------------------------------------------------
# 5. B5 / B4 relative reinsertion (task example)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ordered", [True, False])
def test_b5_b4_reinsertion(ordered: bool) -> None:
    # One block per store event: the scan window covers B5 (already on CPU
    # after the first store) and B4.
    fix = _fix(target=1, ordering=LazyOffloadOrdering(True, False, ordered))
    pool, sched = fix.gpu_block_pool, fix.scheduler
    b = release(pool, 5)
    b1, b2, b3, b4, b5 = (blk.block_id for blk in b)
    fillers = to_head(pool)
    assert queue_ids(pool)[:5] == [b5, b4, b3, b2, b1]
    m, _ = scan(fix)
    assert list(m.store_gpu_blocks) == [b5]
    simulate_store_completion(sched, m.store_event)
    assert queue_ids(pool)[:5] == [b5, b4, b3, b2, b1]
    sched._target_free = 2
    m, _ = scan(fix)
    assert list(m.store_gpu_blocks) == [b4]
    simulate_store_completion(sched, m.store_event)
    if ordered:
        assert queue_ids(pool)[:5] == [b5, b4, b3, b2, b1]
        assert pool.release_order_stats["own_batch_after"] == 1
    else:
        # Baseline: evict_first prepends B4 in front of B5.
        assert queue_ids(pool)[:5] == [b4, b5, b3, b2, b1]
    check_integrity(pool)
    pool.free_blocks(fillers)


# ---------------------------------------------------------------------------
# 6. shared prefixes / nonzero reference counts
# ---------------------------------------------------------------------------
def test_shared_blocks_with_nonzero_refs() -> None:
    fix = _fix(target=8)
    pool, sched = fix.gpu_block_pool, fix.scheduler
    b = release(pool, 5)
    fillers = to_head(pool)
    pool.touch([b[2]])  # B3 reused as a prefix hit by a running request
    m, t = scan(fix)
    assert b[2].block_id not in t.release_order
    assert t.release_order == [
        b[4].block_id,
        b[3].block_id,
        b[1].block_id,
        b[0].block_id,
    ]
    # A request also hits B5 while its copy is in flight.
    pool.touch([b[4]])
    simulate_store_completion(sched, m.store_event)
    assert b[4].ref_cnt == 1 and b[2].ref_cnt == 1
    assert b[4].block_id not in queue_ids(pool)
    check_integrity(pool)
    # The running request frees them later: a new batch at the LRU tail.
    pool.free_blocks([b[4], b[2]])
    assert ids(pool.get_release_batch(b[4])) == [b[4].block_id, b[2].block_id]
    assert queue_ids(pool)[-2:] == [b[4].block_id, b[2].block_id]
    check_integrity(pool)
    pool.free_blocks(fillers)


# ---------------------------------------------------------------------------
# 7. blocks already present in CPU RAM are not copied
# ---------------------------------------------------------------------------
def test_blocks_already_on_cpu_are_skipped() -> None:
    fix = _fix(target=8)
    pool, sched = fix.gpu_block_pool, fix.scheduler
    b = release(pool, 5)
    fillers = to_head(pool)
    cpu = sched.cpu_block_pool
    (cblk,) = cpu.get_new_blocks(1)
    cpu._insert_block_hash(b[2].block_hash, cblk, num_tokens=3 * BLOCK_SIZE)
    cpu.free_blocks([cblk])
    _, t = scan(fix)
    assert t.release_order == [
        b[4].block_id,
        b[3].block_id,
        b[1].block_id,
        b[0].block_id,
    ]
    pool.free_blocks(fillers)


# ---------------------------------------------------------------------------
# 8. neighbors allocated while the copy is in flight
# ---------------------------------------------------------------------------
def test_neighbors_allocated_during_offload() -> None:
    fix = _fix(target=2, ordering=LazyOffloadOrdering(True, False, True))
    pool, sched = fix.gpu_block_pool, fix.scheduler
    b = release(pool, 5)
    b1, b2, b3, b4, b5 = b
    fillers = to_head(pool)
    m, _ = scan(fix)  # B5 B4 pinned
    assert sorted(m.store_gpu_blocks) == sorted([b5.block_id, b4.block_id])
    taken = pool.get_new_blocks(2)  # allocator takes B3 B2
    assert ids(taken) == [b3.block_id, b2.block_id]
    assert pool.get_release_batch(b3) == []
    simulate_store_completion(sched, m.store_event)
    # B5 goes before the surviving B1, B4 right after B5.
    assert queue_ids(pool)[:3] == [b5.block_id, b4.block_id, b1.block_id]
    check_integrity(pool)
    pool.free_blocks(fillers + taken)


def test_whole_batch_in_flight_falls_back_to_head() -> None:
    fix = _fix(target=8)
    pool, sched = fix.gpu_block_pool, fix.scheduler
    release(pool, 3)
    fillers = to_head(pool)
    m, t = scan(fix)
    pool.free_blocks(fillers[:4])  # unrelated uncached blocks go to the head
    simulate_store_completion(sched, m.store_event)
    # No member left in the queue for the first block: prepended (evict_first
    # semantics), the others follow it in eviction order.
    assert queue_ids(pool)[:3] == t.release_order
    assert pool.release_order_stats["fallback_head"] == 1
    assert pool.release_order_stats["own_batch_after"] == 2
    check_integrity(pool)
    pool.free_blocks(fillers[4:])


# ---------------------------------------------------------------------------
# 9. physical block id reuse and stale batch metadata
# ---------------------------------------------------------------------------
def test_reused_block_ids_leave_old_batch() -> None:
    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=BLOCK_SIZE)
    pool.enable_release_batch_tracking()
    a = release(pool, 3)
    old_ids = ids(a)
    to_head(pool)
    again = pool.get_new_blocks(3)  # the same physical blocks, reused
    assert sorted(ids(again)) == sorted(old_ids)
    assert all(pool.get_release_batch(blk) == [] for blk in again)
    assert not pool._release_batch_blocks
    # New content in the same physical blocks forms a new batch only.
    req = make_request(num_blocks=3)
    pool.cache_full_blocks(req, again, 0, 3, BLOCK_SIZE, 0)
    pool.free_blocks(reversed(again))
    assert ids(pool.get_release_batch(again[0])) == ids(reversed(again))
    assert len(pool._release_batch_blocks) == 1


def test_reset_prefix_cache_clears_batches() -> None:
    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=BLOCK_SIZE)
    pool.enable_release_batch_tracking()
    release(pool, 3)
    assert pool.reset_prefix_cache()
    assert not pool._block_release_batch and not pool._release_batch_blocks


# ---------------------------------------------------------------------------
# 10. insufficient CPU capacity / oversized batches
# ---------------------------------------------------------------------------
def test_oversized_batch_is_split_explicitly() -> None:
    # 3 usable CPU blocks (one is the null block), batch of 6.
    fix = _fix(num_cpu_blocks=4, target=2)
    pool, sched = fix.gpu_block_pool, fix.scheduler
    b = release(pool, 6)
    fillers = to_head(pool)
    _, t = scan(fix)
    # Window parts only, no silent truncation of the whole batch.
    assert t.release_order == [b[5].block_id, b[4].block_id]
    assert sched.lazy_order_stats["batch_split_cpu_capacity"] == 2
    assert sched.lazy_order_stats["batch_split_blocks_left"] == 5 + 4
    check_integrity(pool)
    pool.free_blocks(fillers)


def test_oversized_batch_does_not_block_other_stores() -> None:
    fix = _fix(num_cpu_blocks=4, target=3)
    pool = fix.gpu_block_pool
    small = release(pool, 1)
    big = release(pool, 8)
    fillers = to_head(pool)
    _, t = scan(fix)
    # The small batch fits whole; the big one is split to the remaining room.
    assert t.release_order[0] == small[0].block_id
    assert len(t.release_order) == 3
    assert t.release_order[1:] == [big[7].block_id, big[6].block_id]
    pool.free_blocks(fillers)


def test_batch_that_fits_exceeds_target_free() -> None:
    fix = _fix(num_cpu_blocks=16, target=1)
    pool, _ = fix.gpu_block_pool, fix.scheduler
    b = release(pool, 6)
    fillers = to_head(pool)
    _, t = scan(fix)
    assert t.release_order == ids(reversed(b))
    pool.free_blocks(fillers)


# ---------------------------------------------------------------------------
# 11-12. KV_EVICT_WITHOUT_CPU_COPY
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ordering", [None, OFF])
def test_eviction_without_cpu_copy_is_reported(ordering, tmp_path) -> None:
    path = tmp_path / "ev.jsonl"
    fix = _fix(target=8, ordering=ordering, diag=EvictDiagConfig("events", str(path)))
    pool, sched = fix.gpu_block_pool, fix.scheduler
    b = release(pool, 4)
    to_head(pool)
    evicted = pool.get_new_blocks(4)
    assert sorted(ids(evicted)) == sorted(ids(b))
    s = sched.get_evict_diag_summary()["total"]
    assert s["cached_evictions"] == 4 and s["without_cpu_copy"] == 4
    assert s["with_cpu_copy"] == 0 and s["pct_without_cpu_copy"] == 100.0
    ev = list(sched.evict_diag.events)
    assert len(ev) == 4
    e = ev[0]
    assert e["event"] == EVENT_NAME and e["reason"] == "alloc"
    assert e["group_id"] == 0 and e["cpu_copy"] is False
    assert e["group_type"].startswith("FullAttentionManager/")
    assert e["selected_for_offload"] is False and e["ref_cnt_before"] == 0
    assert e["prefix_tokens"] == 4 * BLOCK_SIZE  # B4 evicted first
    for k in (
        "step",
        "ts",
        "block_id",
        "block_hash",
        "group_type",
        "target_free",
        "gpu_free_blocks",
        "cpu_free_blocks",
        "inflight_store_blocks",
    ):
        assert k in e
    sched.shutdown()
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    assert len(lines) == 4 and lines[0]["event"] == EVENT_NAME


@pytest.mark.parametrize("ordering", [None, OFF])
def test_no_event_when_cpu_copy_exists(ordering) -> None:
    fix = _fix(target=8, ordering=ordering, diag=EvictDiagConfig("events"))
    pool, sched = fix.gpu_block_pool, fix.scheduler
    b = release(pool, 4)
    fillers = to_head(pool)
    m, _ = scan(fix)
    simulate_store_completion(sched, m.store_event)
    evicted = pool.get_new_blocks(4)
    assert sorted(ids(evicted)) == sorted(ids(b))
    s = sched.get_evict_diag_summary()["total"]
    assert s["cached_evictions"] == 4 and s["with_cpu_copy"] == 4
    assert s["without_cpu_copy"] == 0 and not sched.evict_diag.events
    pool.free_blocks(fillers + evicted)


def test_secondary_key_missing_on_cpu_counts_as_partial() -> None:
    fix = _fix(target=8, diag=EvictDiagConfig("events"))
    pool, sched = fix.gpu_block_pool, fix.scheduler
    b = release(pool, 1)
    blk = b[0]
    extra = make_block_hash_with_group_id(make_request(num_blocks=1).block_hashes[0], 0)
    pool._insert_block_hash(extra, blk, num_tokens=None)  # secondary key
    fillers = to_head(pool)
    m, _ = scan(fix)
    simulate_store_completion(sched, m.store_event)
    cpu = sched.cpu_block_pool
    assert cpu.cached_block_hash_to_block.get_one_block(extra) is not None
    cpu.cached_block_hash_to_block.pop(
        extra, cpu.cached_block_hash_to_block.get_one_block(extra).block_id
    )
    pool.get_new_blocks(1)
    s = sched.get_evict_diag_summary()["total"]
    assert s["without_cpu_copy"] == 1 and s["partial_cpu_copy"] == 1
    assert sched.evict_diag.events[0]["num_keys"] == 2
    assert sched.evict_diag.events[0]["num_keys_on_cpu"] == 1
    assert sched.evict_diag.events[0]["selected_for_offload"] is True
    pool.free_blocks(fillers)


def test_invalidate_and_reset_are_separate_reasons() -> None:
    fix = _fix(target=8, diag=EvictDiagConfig("counters"))
    pool, sched = fix.gpu_block_pool, fix.scheduler
    b = release(pool, 2)
    pool.evict_blocks({b[0].block_id})
    assert sched.get_evict_diag_summary("invalidate")["total"]["cached_evictions"] == 1
    assert sched.get_evict_diag_summary("alloc")["total"]["cached_evictions"] == 0
    assert pool.reset_prefix_cache()
    assert sched.get_evict_diag_summary("reset")["total"]["cached_evictions"] == 1
    assert not sched.evict_diag.events  # counters mode keeps no records


def test_evict_diag_off_and_uncached_blocks_ignored() -> None:
    fix = _fix(target=8, diag=EvictDiagConfig("off"))
    assert fix.scheduler.evict_diag is None
    assert fix.gpu_block_pool.eviction_observer is None
    fix = _fix(target=8, diag=EvictDiagConfig("counters"))
    fix.gpu_block_pool.get_new_blocks(5)  # never cached
    assert fix.scheduler.get_evict_diag_summary()["total"]["cached_evictions"] == 0


def test_evict_diag_config_validation() -> None:
    assert EvictDiagConfig.from_extra_config({}).mode == "counters"
    with pytest.raises(ValueError):
        EvictDiagConfig.from_extra_config({"evict_diag": "verbose"})
    o = LazyOffloadOrdering.from_extra_config({"lazy_preserve_order": False})
    assert o == OFF
    o = LazyOffloadOrdering.from_extra_config({"lazy_store_whole_batches": False})
    assert o == LazyOffloadOrdering(True, False, True)


def test_eager_mode_ignores_lazy_ordering() -> None:
    fix = make_scheduler(lazy=False)
    assert fix.scheduler._ordering == OFF
    assert not fix.gpu_block_pool._track_release_batches


# ---------------------------------------------------------------------------
# 13. reference-count and free-queue integrity under random operations
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("ordering", [None, OFF])
def test_random_ops_keep_queue_integrity(seed: int, ordering) -> None:
    rng = random.Random(seed)
    fix = _fix(
        num_gpu_blocks=48,
        num_cpu_blocks=24,
        target=4,
        ordering=ordering,
        diag=EvictDiagConfig("counters"),
    )
    pool, sched = fix.gpu_block_pool, fix.scheduler
    held: list[list[KVCacheBlock]] = []
    touched: list[KVCacheBlock] = []
    pending: list[int] = []
    for _ in range(400):
        op = rng.random()
        free_n = pool.get_num_free_blocks()
        if op < 0.25 and free_n >= 4:
            n = rng.randint(1, 4)
            held.append(_allocate_gpu_blocks(pool, make_request(num_blocks=n), n))
        elif op < 0.45 and held:
            blocks = held.pop(rng.randrange(len(held)))
            pool.free_blocks(reversed(blocks))
        elif op < 0.55:
            cand = [
                b for b in pool.free_block_queue.get_all_free_blocks() if b.block_hash
            ]
            if cand:
                b = rng.choice(cand)
                pool.touch([b])
                touched.append(b)
        elif op < 0.62 and touched:
            pool.free_blocks([touched.pop(rng.randrange(len(touched)))])
        elif op < 0.80:
            m = sched.build_connector_meta(make_scheduler_output({}))
            if m.store_event >= 0:
                pending.append(m.store_event)
        elif op < 0.92 and pending:
            simulate_store_completion(sched, pending.pop(rng.randrange(len(pending))))
        elif free_n:
            n = rng.randint(1, min(4, free_n))
            held.append(pool.get_new_blocks(n))
        check_integrity(pool)
        check_integrity(sched.cpu_block_pool)
        assert sched.store_pressure_stats["store_blocks_pinned_now"] == sum(
            len(t.gpu_block_ids) for t in sched._store_event_to_blocks.values()
        )
    for ev in pending:
        simulate_store_completion(sched, ev)
    for blocks in held:
        pool.free_blocks(reversed(blocks))
    for b in touched:
        pool.free_blocks([b])
    check_integrity(pool)
    assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1
    s = sched.get_evict_diag_summary()["total"]
    assert s["cached_evictions"] == s["with_cpu_copy"] + s["without_cpu_copy"]


# ---------------------------------------------------------------------------
# Review fixes (PR #71306)
# ---------------------------------------------------------------------------
def _two_batches(fix: SchedulerFixture):
    pool = fix.gpu_block_pool
    a = release(pool, 3)
    b = release(pool, 3)
    fillers = to_head(pool)
    order = ids(reversed(a)) + ids(reversed(b))  # A3 A2 A1 B3 B2 B1
    assert queue_ids(pool)[:6] == order
    return a, b, fillers, order


def test_order_between_batches_same_store_event() -> None:
    fix = _fix(target=8)
    pool, sched = fix.gpu_block_pool, fix.scheduler
    _, _, fillers, order = _two_batches(fix)
    m, t = scan(fix)
    assert t.release_order == order
    simulate_store_completion(sched, m.store_event)
    assert queue_ids(pool)[:6] == order  # not B3 B2 B1 A3 A2 A1
    assert pool.release_order_stats["older_batch_after"] == 1
    check_integrity(pool)
    pool.free_blocks(fillers)


@pytest.mark.parametrize("first", ["A", "B"])
def test_order_between_batches_separate_store_events(first: str) -> None:
    fix = _fix(target=3)
    pool, sched = fix.gpu_block_pool, fix.scheduler
    a, b, fillers, order = _two_batches(fix)
    ma, ta = scan(fix)  # window A3 A2 A1 -> batch A
    mb, tb = scan(fix)  # then batch B
    assert ta.release_order == order[:3] and tb.release_order == order[3:]
    events = [ma, mb] if first == "A" else [mb, ma]
    for m in events:
        simulate_store_completion(sched, m.store_event)
        check_integrity(pool)
    assert queue_ids(pool)[:6] == order
    pool.free_blocks(fillers)


def test_reinsertion_after_older_queued_batch() -> None:
    fix = _fix(target=8)
    pool, sched = fix.gpu_block_pool, fix.scheduler
    c = release(pool, 2)
    a = release(pool, 3)
    fillers = to_head(pool)
    # C is already on the CPU, so only A is stored; C stays queued at the head.
    cpu = sched.cpu_block_pool
    cblks = cpu.get_new_blocks(2)
    for g, cb in zip(c, cblks):
        cpu._insert_block_hash(g.block_hash, cb, num_tokens=None)
    cpu.free_blocks(cblks)
    m, t = scan(fix)
    assert t.release_order == ids(reversed(a))
    pool.free_blocks(fillers[:3])  # unrelated uncached blocks to the head
    simulate_store_completion(sched, m.store_event)
    q = queue_ids(pool)
    # A goes right after C1 (older batch), not to the head of the queue.
    i = q.index(c[0].block_id)
    assert q[i - 1 : i + 4] == [c[1].block_id, c[0].block_id] + ids(reversed(a))
    check_integrity(pool)
    pool.free_blocks(fillers[3:])


def test_batch_walk_limit_falls_back() -> None:
    fix = _fix(target=16)
    pool, sched = fix.gpu_block_pool, fix.scheduler
    pool.RELEASE_BATCH_WALK_LIMIT = 1
    a = release(pool, 1)
    release(pool, 1)
    c = release(pool, 1)
    fillers = to_head(pool)
    m, t = scan(fix)
    assert t.release_order == ids(a) + t.release_order[1:2] + ids(c)
    simulate_store_completion(sched, m.store_event)
    # First block: no queued anchor; the others anchor on the previous batch.
    assert queue_ids(pool)[:3] == t.release_order
    assert pool.release_order_stats["fallback_head"] == 1
    assert pool.release_order_stats["batch_walk_capped"] == 1
    check_integrity(pool)
    pool.free_blocks(fillers)


def test_offload_selection_mark_dies_with_the_evicted_hash() -> None:
    """Same physical block, same hash, new lifetime: not 'selected'."""
    fix = _fix(num_gpu_blocks=8, target=8, diag=EvictDiagConfig("events"))
    pool, sched = fix.gpu_block_pool, fix.scheduler
    req = make_request(num_blocks=1)
    (blk,) = _allocate_gpu_blocks(pool, req, 1)
    pool.free_blocks([blk])
    fillers = to_head(pool)
    m, _ = scan(fix)  # selected + stored
    simulate_store_completion(sched, m.store_event)
    (again,) = pool.get_new_blocks(1)  # evicted WITH a CPU copy
    assert again is blk and not sched.evict_diag.events
    assert blk.block_id not in sched._offload_selected
    # Same physical block re-cached with the same hash, never selected again.
    pool.cache_full_blocks(req, [blk], 0, 1, BLOCK_SIZE, 0)
    pool.free_blocks([blk])
    cpu = sched.cpu_block_pool
    cpu_map = cpu.cached_block_hash_to_block
    cpu_map.pop(blk.block_hash, cpu_map.get_one_block(blk.block_hash).block_id)
    pool.free_blocks(fillers)
    to_head(pool)
    (evicted,) = pool.get_new_blocks(1)
    assert evicted is blk
    (ev,) = sched.evict_diag.events
    assert ev["selected_for_offload"] is False


def test_offload_selection_not_tracked_without_diagnostics() -> None:
    fix = _fix(target=8, diag=EvictDiagConfig("off"))
    pool = fix.gpu_block_pool
    release(pool, 3)
    to_head(pool)
    scan(fix)
    assert not fix.scheduler._offload_selected


def test_selection_mark_cleared_by_invalidate_and_reset() -> None:
    fix = _fix(target=8, diag=EvictDiagConfig("counters"))
    pool, sched = fix.gpu_block_pool, fix.scheduler
    b = release(pool, 2)
    fillers = to_head(pool)
    m, _ = scan(fix)
    simulate_store_completion(sched, m.store_event)
    assert set(sched._offload_selected) == set(ids(b))
    pool.evict_blocks({b[0].block_id})
    assert set(sched._offload_selected) == {b[1].block_id}
    pool.free_blocks(fillers)
    assert pool.reset_prefix_cache()
    assert not sched._offload_selected


@pytest.mark.parametrize("ordering", [None, OFF])
def test_store_pressure_counters(ordering) -> None:
    fix = _fix(target=8, ordering=ordering)
    pool, sched = fix.gpu_block_pool, fix.scheduler
    release(pool, 5)
    fillers = to_head(pool)
    free0 = pool.get_num_free_blocks()
    m, _ = scan(fix)
    sp = sched.get_store_pressure_stats()
    assert sp["store_events"] == 1 and sp["store_blocks_pinned_now"] == 5
    assert sp["store_blocks_pinned_max"] == 5
    assert sp["store_batch_size_hist"] == {"5-8": 1}
    assert sp["gpu_free_before_pin_mean"] == free0
    assert sp["gpu_free_after_pin_min"] == free0 - 5
    assert sp["gpu_free_min"] == 0  # all fillers held: nothing else free
    obs = pool.allocation_failure_observer
    obs(4, 3)  # fits if the 5 pinned store blocks were free
    obs(9, 8)  # does not
    obs(pool.num_gpu_blocks + 1, pool.num_gpu_blocks)  # Mamba deferral
    sched.build_connector_meta(
        dataclasses.replace(make_scheduler_output({}), preempted_req_ids={"r1"})
    )
    sp = sched.get_store_pressure_stats()
    assert sp["alloc_failures"] == 3
    assert sp["alloc_failures_non_capacity"] == 1
    assert sp["alloc_failures_while_store_pinned"] == 2
    assert sp["alloc_failures_store_pressure_confirmed"] == 1
    assert sp["preemptions"] == 1
    assert sp["preemptions_while_store_pinned"] == 1
    assert sp["preemptions_with_confirmed_store_pressure"] == 1
    simulate_store_completion(sched, m.store_event)
    assert sched.get_store_pressure_stats()["store_blocks_pinned_now"] == 0
    pool.free_blocks(fillers)


def test_allocate_slots_reports_allocation_failure() -> None:
    from tests.v1.core.test_prefix_caching import make_kv_cache_config
    from tests.v1.core.test_prefix_caching import make_request as make_core_request
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    manager = KVCacheManager(
        make_kv_cache_config(BLOCK_SIZE, 11),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=BLOCK_SIZE,
        scheduler_block_size=BLOCK_SIZE,
    )
    calls = []
    manager.block_pool.allocation_failure_observer = lambda r, d: calls.append((r, d))
    req = make_core_request("r", list(range(BLOCK_SIZE * 20)), BLOCK_SIZE, sha256)
    assert manager.allocate_slots(req, BLOCK_SIZE * 20) is None
    assert calls
    required, deficit = calls[-1]
    assert required >= 20 and deficit == required - 10  # 10 usable blocks


def _cpu_copy(sched, gpu_blocks, n_copies: int = 1) -> None:
    cpu = sched.cpu_block_pool
    for _ in range(n_copies):
        cblks = cpu.get_new_blocks(len(gpu_blocks))
        for g, cb in zip(gpu_blocks, cblks):
            cpu._insert_block_hash(g.block_hash, cb, num_tokens=None)
        cpu.free_blocks(cblks)


@pytest.mark.parametrize("copies", [1, 2])
def test_cpu_copy_lost_to_store_destination_allocation(copies: int) -> None:
    #           B1 B2 B3
    #   GPU:     Y  Y  Y
    #   CPU:     Y  N  N     B1 is skipped; storing B2 B3 evicts a CPU copy of B1.
    # CPU room: `copies` copies of B1 + 1 free block; the store needs 2.
    fix = _fix(num_cpu_blocks=2 + copies, target=8, diag=EvictDiagConfig("counters"))
    pool, sched = fix.gpu_block_pool, fix.scheduler
    b = release(pool, 3)
    fillers = to_head(pool)
    _cpu_copy(sched, [b[0]], n_copies=copies)
    m, t = scan(fix)
    assert t.release_order == [b[2].block_id, b[1].block_id]
    cpu_map = sched.cpu_block_pool.cached_block_hash_to_block
    sp = sched.get_store_pressure_stats()
    if copies == 1:
        # The only CPU copy of B1 was taken as a destination.
        assert cpu_map.get_one_block(b[0].block_hash) is None
        assert sp["cpu_copies_lost_keys"] == 1
        assert sp["cpu_copies_lost_blocks"] == 1
        assert sp["cpu_copies_lost_store_events"] == 1
        assert sp["cpu_copies_lost_keys_per_group"] == {0: 1}
    else:
        # One duplicate was taken, the other still protects B1.
        assert cpu_map.get_one_block(b[0].block_hash) is not None
        assert sp["cpu_copies_lost_keys"] == 0
    simulate_store_completion(sched, m.store_event)
    check_integrity(pool)
    check_integrity(sched.cpu_block_pool)
    pool.free_blocks(fillers)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ordering_off_matches_upstream_queue_behaviour(seed: int) -> None:
    """With the three optimizations off, the GPU and CPU free queues evolve
    exactly as with plain upstream semantics (completion = prepend in
    selection order), with or without diagnostics."""
    runs = []
    for diag in ("off", "events"):
        rng = random.Random(seed)
        fix = _fix(
            num_gpu_blocks=40,
            num_cpu_blocks=20,
            target=4,
            ordering=OFF,
            diag=EvictDiagConfig(diag),
        )
        pool, sched = fix.gpu_block_pool, fix.scheduler
        assert not pool._track_release_batches
        trace = []
        held, pending = [], []
        for _ in range(300):
            op = rng.random()
            if op < 0.35 and pool.get_num_free_blocks() >= 4:
                n = rng.randint(1, 4)
                held.append(_allocate_gpu_blocks(pool, make_request(num_blocks=n), n))
            elif op < 0.6 and held:
                pool.free_blocks(reversed(held.pop(rng.randrange(len(held)))))
            elif op < 0.8:
                m = sched.build_connector_meta(make_scheduler_output({}))
                if m.store_event >= 0:
                    t = sched._store_event_to_blocks[m.store_event]
                    assert list(m.store_gpu_blocks) == t.release_order
                    pending.append(m.store_event)
            elif pending:
                ev = pending.pop(rng.randrange(len(pending)))
                gids = list(sched._store_event_to_blocks[ev].gpu_block_ids)
                expected = gids + [b for b in queue_ids(pool) if b not in gids]
                simulate_store_completion(sched, ev)
                # upstream: free_blocks(evict_first=True) prepends in order
                if all(pool.blocks[g].ref_cnt == 0 for g in gids):
                    assert queue_ids(pool) == expected
            trace.append((queue_ids(pool), queue_ids(sched.cpu_block_pool)))
        runs.append(trace)
    assert runs[0] == runs[1]
