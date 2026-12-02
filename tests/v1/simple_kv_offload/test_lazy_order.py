# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy-offload ordering in SimpleCPUOffloadScheduler and its eviction diagnostics.

Covers the three lazy ordering optimizations (reverse copy submission, whole
release batches, order-preserving reinsertion after a store completes) and the
KV_EVICT_WITHOUT_CPU_COPY instrumentation.

Queue notation in comments: head (evicted first) on the left.
"""

from __future__ import annotations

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
        assert pool.release_order_stats["after"] == 1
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
    assert pool.release_order_stats["fallback"] == 1
    assert pool.release_order_stats["after"] == 2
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
