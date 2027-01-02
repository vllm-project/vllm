# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import random
from copy import deepcopy

import pytest
from pydantic import ValidationError

from tests.v1.core.utils import create_scheduler
from vllm.config.cache import CacheConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.sampling_params import SamplingParams
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    get_request_block_hasher,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
from vllm.v1.metrics.iteration_workload import QueuedWorkloadTally
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

pytestmark = pytest.mark.cpu_test

BS = 16


def _toks(base: int, blocks: int = 2) -> list[int]:
    return list(range(base, base + blocks * BS))


def _make_req(
    request_id: str,
    prompt_token_ids: list[int],
    block_size: int = BS,
    max_tokens: int = 1,
    priority: int = 0,
    arrival_time: float = 0.0,
    resumable: bool = False,
    num_hash_lookahead_tokens: int = 0,
    ignore_eos: bool = False,
) -> Request:
    init_none_hash(sha256)
    sp = SamplingParams(max_tokens=max_tokens, ignore_eos=ignore_eos)
    sp.update_from_generation_config({}, 50256)
    return Request(
        request_id=request_id,
        prompt_token_ids=prompt_token_ids,
        sampling_params=sp,
        pooling_params=None,
        block_hasher=get_request_block_hasher(
            block_size, sha256, num_hash_lookahead_tokens
        ),
        priority=priority,
        arrival_time=arrival_time,
        resumable=resumable,
    )


def _step_decode(sched, sched_out, token_id: int = 50256) -> None:
    req_ids = list(sched_out.num_scheduled_tokens.keys())
    sched.update_from_output(
        sched_out,
        ModelRunnerOutput(
            req_ids=req_ids, sampled_token_ids=[[token_id] for _ in req_ids]
        ),
    )


def _make_sched(
    num_blocks: int,
    *,
    window: int = 0,
    max_num_seqs: int = 1,
    max_num_batched_tokens: int = 256,
    enable_prefix_caching: bool = True,
    **kwargs,
):
    return create_scheduler(
        num_blocks=num_blocks,
        block_size=BS,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        enable_prefix_caching=enable_prefix_caching,
        waiting_queue_eviction_protect_window=window,
        **kwargs,
    )


def _warm_prefixes(sched, prefixes: list[list[int]]) -> None:
    for i, pfx in enumerate(prefixes):
        sched.add_request(_make_req(f"warm_{i}", pfx))
        _step_decode(sched, sched.schedule(), token_id=50256)


def _free_ids(pool: BlockPool, *, cached_only: bool = False) -> list[int]:
    return [
        b.block_id
        for b in pool.free_block_queue.get_all_free_blocks()
        if not cached_only or b.block_hash is not None
    ]


def _assert_queue_links(pool: BlockPool) -> None:
    q = pool.free_block_queue
    blocks = q.get_all_free_blocks()
    assert len(blocks) == q.num_free_blocks
    for i, blk in enumerate(blocks):
        assert blk.prev_free_block is (
            q.fake_free_list_head if i == 0 else blocks[i - 1]
        )
        assert blk.next_free_block is (
            q.fake_free_list_tail if i == len(blocks) - 1 else blocks[i + 1]
        )
    if q._cached_head is not None:
        assert q._cached_head in blocks


@pytest.mark.parametrize("window", [0, 4])
def test_waiting_queue_protection_prevents_self_eviction(window: int):
    """Running decode must not evict cached prefix needed by waiting[0]."""
    sched = _make_sched(7, window=window)
    pfx_a, pfx_b = _toks(100), _toks(200)
    _warm_prefixes(sched, [pfx_a, pfx_b])

    sched.add_request(_make_req("run", _toks(300), max_tokens=2))
    _step_decode(sched, sched.schedule(), token_id=9)
    sched.add_request(_make_req("wait_a", pfx_a + [42], max_tokens=2))

    # Step 2 allocates 3rd block (triggers 1 eviction) and finishes run.
    s2 = sched.schedule()
    assert "run" in s2.num_scheduled_tokens
    _step_decode(sched, s2, token_id=50256)

    s3 = sched.schedule()
    if window == 0:
        assert s3.num_scheduled_tokens["wait_a"] > 1
    else:
        assert s3.num_scheduled_tokens["wait_a"] == 1


def test_waiting_queue_protection_disabled_when_apc_off():
    """Configured window is ignored when automatic prefix caching is disabled."""
    sched = _make_sched(7, window=4, enable_prefix_caching=False)
    assert sched.waiting_eviction_protect_window == 0

    sched.add_request(_make_req("run0", _toks(100), max_tokens=2))
    _step_decode(sched, sched.schedule(), token_id=9)
    sched.add_request(_make_req("wait0", _toks(200)))
    _step_decode(sched, sched.schedule(), token_id=50256)
    assert sched.kv_cache_manager.block_pool.before_cached_eviction is None


def test_waiting_queue_protection_prioritizes_earlier_waiting_request():
    """waiting[0]'s prefix sits further from eviction than waiting[1]'s."""
    sched = _make_sched(7, window=4)
    pfx_a, pfx_b = _toks(100), _toks(200)
    _warm_prefixes(sched, [pfx_a, pfx_b])

    sched.add_request(_make_req("run", _toks(300), max_tokens=2))
    _step_decode(sched, sched.schedule(), token_id=9)
    sched.add_request(_make_req("wait_a", pfx_a + [42]))
    sched.add_request(_make_req("wait_b", pfx_b + [42]))

    _step_decode(sched, sched.schedule(), token_id=50256)
    assert sched.schedule().num_scheduled_tokens["wait_a"] == 1


def test_priority_scheduling_protects_higher_priority_waiter():
    """Under PRIORITY policy, a higher-priority waiter retains its cached prefix
    even when enqueued after a lower-priority waiter."""
    sched = _make_sched(7, window=4, scheduling_policy="priority")
    pfx_hi, pfx_lo = _toks(100), _toks(200)
    # Warm pfx_hi first so it sits at LRU head (evicted first if unprotected).
    _warm_prefixes(sched, [pfx_hi, pfx_lo])

    sched.add_request(_make_req("run", _toks(300), max_tokens=2, priority=-10))
    _step_decode(sched, sched.schedule(), token_id=9)
    sched.add_request(_make_req("wait_lo", pfx_lo + [42], priority=10, arrival_time=1))
    sched.add_request(_make_req("wait_hi", pfx_hi + [42], priority=1, arrival_time=2))

    _step_decode(sched, sched.schedule(), token_id=50256)
    s3 = sched.schedule()
    assert list(s3.num_scheduled_tokens) == ["wait_hi"]
    assert s3.num_scheduled_tokens["wait_hi"] == 1


def test_unrelated_eviction_preserves_waiting_prefix_lru_order():
    """Evicting an unrelated cached block must not run a refresh that reorders
    remaining waiting-prefix blocks in the free queue."""
    # Pool=8 (7 usable): filler(1) + pfx_a(2) + pfx_b(2) + run(2).
    sched = _make_sched(8, window=4)
    pfx_a, pfx_b = _toks(100), _toks(200)
    _warm_prefixes(sched, [_toks(50, 1), pfx_a, pfx_b])

    sched.add_request(_make_req("run", _toks(300), max_tokens=2))
    _step_decode(sched, sched.schedule(), token_id=9)

    pool = sched.kv_cache_manager.block_pool
    assert pool.get_num_uncached_free_blocks(1) == 0
    free_before = _free_ids(pool)
    assert len(free_before) == 5

    # wait_a needs pfx_a (ahead of pfx_b); an unconditional refresh would move
    # pfx_a behind pfx_b, whereas victim filtering leaves LRU order untouched.
    sched.add_request(_make_req("wait_a", pfx_a + [42]))
    assert "run" in sched.schedule().num_scheduled_tokens
    assert _free_ids(pool) == free_before[1:]
    assert pool.before_cached_eviction is None


def test_unrelated_eviction_rearms_for_same_step_conflict():
    """Rejecting an unrelated filler victim keeps the hook armed so a later
    allocation in the same step that threatens a waiting prefix protects it."""
    # Pool=10 (9 usable): filler1(1) + pfx_a(2) + filler2(2) + run0(2) + run1(2).
    sched = _make_sched(10, window=4, max_num_seqs=2)
    pfx_a = _toks(100)
    _warm_prefixes(sched, [_toks(50, 1), pfx_a, _toks(200)])

    sched.add_request(_make_req("run0", _toks(400), max_tokens=2))
    sched.add_request(_make_req("run1", _toks(500), max_tokens=2))
    _step_decode(sched, sched.schedule(), token_id=9)
    assert sched.kv_cache_manager.block_pool.get_num_uncached_free_blocks(1) == 0

    sched.add_request(_make_req("wait_a", pfx_a + [42]))
    # Same step: run0 evicts filler1 (re-arms), run1 threatens pfx_a -> saves it.
    _step_decode(sched, sched.schedule(), token_id=50256)
    assert sched.schedule().num_scheduled_tokens["wait_a"] == 1


def test_multi_block_allocation_detects_overlap_after_uncached_and_filler():
    """A multi-block allocation crossing [uncached, filler, waiting_prefix]
    detects the overlap on the third block and protects the waiting prefix."""
    # Pool=11 (10 usable): filler1(1) + pfx_a(2) + filler2(3) + run0(3) -> 1 free.
    sched = _make_sched(11, window=4, max_num_batched_tokens=48)
    pfx_a = _toks(100)
    _warm_prefixes(sched, [_toks(50, 1), pfx_a, _toks(200, 3)])

    sched.add_request(_make_req("run0", _toks(400, 6)))
    s1 = sched.schedule()
    assert s1.num_scheduled_tokens["run0"] == 48
    sched.update_from_output(
        s1, ModelRunnerOutput(req_ids=["run0"], sampled_token_ids=[[]])
    )
    assert sched.kv_cache_manager.block_pool.get_num_uncached_free_blocks(2) == 1

    sched.add_request(_make_req("wait_a", pfx_a + [42]))
    s2 = sched.schedule()
    assert s2.num_scheduled_tokens["run0"] == 48
    _step_decode(sched, s2, token_id=50256)
    assert sched.schedule().num_scheduled_tokens["wait_a"] == 1


@pytest.mark.parametrize(
    ("num_blocks", "run_prompt_len"),
    [(7, 17), (10, 32)],
    ids=["no-allocation", "uncached-only"],
)
def test_lazy_protection_skips_without_cached_eviction(
    num_blocks: int, run_prompt_len: int
):
    """Steps with no allocation or satisfied solely by uncached blocks leave
    cached free-queue order untouched and disarm the eviction hook."""
    sched = _make_sched(num_blocks, window=4)
    pfx_a = _toks(100)
    _warm_prefixes(sched, [pfx_a, _toks(200)])

    sched.add_request(
        _make_req("run", list(range(300, 300 + run_prompt_len)), max_tokens=4)
    )
    _step_decode(sched, sched.schedule(), token_id=9)

    pool = sched.kv_cache_manager.block_pool
    cached_before = _free_ids(pool, cached_only=True)
    sched.add_request(_make_req("wait_a", pfx_a + [42]))
    _step_decode(sched, sched.schedule(), token_id=9)

    assert _free_ids(pool, cached_only=True) == cached_before
    assert pool.before_cached_eviction is None


def test_lazy_protection_fires_once_per_step_and_rearms_later_step(monkeypatch):
    """Multiple overlapping cached evictions in one step invoke protection at
    most once, and a later step re-arms the hook for new conflicts."""
    # Pool=10 (9 usable): pfx_a(2) + f1(1) + pfx_b(2) + run0(2) + run1(2).
    sched = _make_sched(10, window=4, max_num_seqs=2)
    pfx_a, pfx_b = _toks(100), _toks(300)
    _warm_prefixes(sched, [pfx_a, _toks(200, 1), pfx_b])

    sched.add_request(_make_req("run0", _toks(500), max_tokens=20))
    sched.add_request(_make_req("run1", _toks(600), max_tokens=20))
    _step_decode(sched, sched.schedule(), token_id=9)

    wait_a = _make_req("wait_a", pfx_a + [42])
    wait_b = _make_req("wait_b", pfx_b + [42])
    sched.add_request(wait_a)
    sched.add_request(wait_b)

    mgr = sched.kv_cache_manager
    callback_calls = 0
    refreshes = 0
    orig_cb = mgr.protect_waiting_prefixes_for_eviction
    orig_refresh = mgr.protect_waiting_prefixes

    def _count_cb(num_blocks, reqs):
        nonlocal callback_calls
        callback_calls += 1
        return orig_cb(num_blocks, reqs)

    def _count_refresh(reqs):
        nonlocal refreshes
        refreshes += 1
        return orig_refresh(reqs)

    monkeypatch.setattr(mgr, "protect_waiting_prefixes_for_eviction", _count_cb)
    monkeypatch.setattr(mgr, "protect_waiting_prefixes", _count_refresh)

    # Step 2: run0 threatens pfx_a -> refreshes once and evicts f1(1), disarming
    # the hook. run1 then evicts pfx_b[1] (which genuinely overlaps wait_b) in
    # the same step without invoking the callback or refreshing a second time.
    _step_decode(sched, sched.schedule(), token_id=9)
    assert callback_calls == 1
    assert refreshes == 1
    assert mgr.get_num_cached_tokens(wait_a) == 32
    assert mgr.get_num_cached_tokens(wait_b) == 16

    for _ in range(15):
        _step_decode(sched, sched.schedule(), token_id=9)
    assert callback_calls == 1
    assert refreshes == 1

    # Step 18 allocates 2 blocks: hook re-armed -> run0 threatens pfx_b[0] and
    # refreshes once (run1's overlapping eviction stays disarmed).
    _step_decode(sched, sched.schedule(), token_id=9)
    assert callback_calls == 2
    assert refreshes == 2
    assert mgr.get_num_cached_tokens(wait_a) == 16
    assert mgr.get_num_cached_tokens(wait_b) == 0


def test_request_queue_peek_top_n_handles_ties_and_tallied_wrapper():
    """peek_top_n matches exact request-ID scheduling order under tied
    priorities and arrival times, including through TalliedRequestQueue."""
    rng = random.Random(42)
    reqs = [
        _make_req(
            f"r{i:02d}",
            [1, 2, 3],
            priority=rng.randint(-2, 2),
            arrival_time=float(i % 5),
        )
        for i in range(40)
    ]

    for policy in (SchedulingPolicy.FCFS, SchedulingPolicy.PRIORITY):
        for tally in (None, QueuedWorkloadTally()):
            q = create_request_queue(policy, tally)
            for r in reqs:
                q.add_request(r)
            assert q.peek_top_n(0) == []
            expected = [r.request_id for r in list(q)]
            for k in (1, 2, 5, 8, 25, len(reqs), 100):
                top = q.peek_top_n(k)
                assert [r.request_id for r in top] == expected[:k]
                assert len(q) == len(reqs)
                assert q.peek_request() is top[0]


def test_protect_blocks_preserves_invariants_events_and_pool_ownership():
    """protect_blocks preserves free-block count, ref_cnt, and KV cache events,
    and ignores null, uncached, pinned, duplicate, and non-owned blocks."""
    from tests.v1.core.test_prefix_caching import (
        make_kv_cache_config,
        make_kv_cache_manager,
        make_request,
    )

    init_none_hash(sha256)
    mgr = make_kv_cache_manager(
        make_kv_cache_config(block_size=BS, num_blocks=6),
        max_model_len=256,
        enable_caching=True,
        enable_kv_cache_events=True,
        hash_block_size=BS,
    )
    pool = mgr.block_pool
    foreign = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=BS)

    prompt = _toks(100)
    warm = make_request("warm", prompt, BS, sha256)
    assert mgr.allocate_slots(warm, len(prompt)) is not None
    mgr.free(warm)
    assert mgr.take_events()

    extra = pool.get_new_blocks(2)
    pool.free_blocks([extra[0]])  # extra[0]: uncached free, extra[1]: pinned
    f_blk = foreign.get_new_blocks(1)[0]
    h0 = make_block_hash_with_group_id(BlockHash((1).to_bytes(8, "big")), 0)
    foreign._insert_block_hash(h0, f_blk, num_tokens=BS)
    foreign.free_blocks([f_blk])
    unowned = KVCacheBlock(99, pool=None)
    unowned.set_block_hash(h0, num_tokens=BS)

    cached = [
        b
        for b in pool.free_block_queue.get_all_free_blocks()
        if b.block_hash is not None
    ]
    free_before = pool.get_num_free_blocks()
    refs_before = [b.ref_cnt for b in pool.blocks]

    def _assert_unchanged() -> None:
        assert pool.get_num_free_blocks() == free_before
        assert [b.ref_cnt for b in pool.blocks] == refs_before
        assert mgr.take_events() == []
        _assert_queue_links(pool)

    inputs = [pool.null_block, cached[0], cached[0], extra[0], extra[1], f_blk, unowned]
    assert pool.protect_blocks(inputs) == 1
    assert pool.free_block_queue.get_all_free_blocks()[-1] is cached[0]
    _assert_unchanged()

    assert mgr.protect_waiting_prefix(make_request("w", prompt + [42], BS, sha256)) == 2
    _assert_unchanged()

    nocache = BlockPool(num_gpu_blocks=4, enable_caching=False, hash_block_size=BS)
    assert nocache.protect_blocks(nocache.blocks) == 0


def test_partial_hash_and_secondary_alias_victim_overlap():
    """On a real hybrid partial-hash config (enable_partial_hash_hits=True),
    the victim filter matches standalone partial hits, skips unrelated partial
    victims, handles CoW move_block_hashes relocations, and falls back
    conservatively on genuine secondary_hashes aliases and unaligned counts."""
    from tests.v1.core.prefix_cache.test_partial_prefix_cache_hits import (
        make_full_mamba_manager,
    )
    from tests.v1.core.test_prefix_caching import make_request

    init_none_hash(sha256)
    hbs, bs = 16, 64
    mgr = make_full_mamba_manager(
        dcp_world_size=1,
        hash_block_size=hbs,
        full_block_size=bs,
        mamba_block_size=bs,
        num_blocks=16,
    )
    assert mgr.enable_partial_hash_hits is True
    pool = mgr.block_pool

    prompt_a, prompt_b = _toks(100, 3), _toks(500, 3)  # 48t interior boundaries
    req_a = make_request("a", prompt_a, hbs, sha256)
    req_b = make_request("b", prompt_b, hbs, sha256)
    wait_a = make_request("wait_a", prompt_a + [1], hbs, sha256)
    wait_b = make_request("wait_b", prompt_b + [1], hbs, sha256)
    wait_c = make_request("wait_c", _toks(900, 3) + [1], hbs, sha256)

    def _cache_partial(req, blk, group: int = 0) -> None:
        pool.cache_partial_block(
            req, blk, num_tokens=48, kv_cache_group_id=group, block_size=bs
        )

    # 1. Standalone partial block at LRU head: positive match vs negative skip.
    blk_a, blk_b = pool.get_new_blocks(2)
    _cache_partial(req_a, blk_a)
    _cache_partial(req_b, blk_b)
    pinned = pool.get_new_blocks(pool.get_num_free_blocks())
    pool.free_blocks([blk_a, blk_b])
    assert mgr._has_waiting_victim_overlap(1, [wait_a]) is True
    assert mgr._has_waiting_victim_overlap(1, [wait_b]) is False

    # 2. CoW relocation via move_block_hashes preserves exact overlap detection.
    src_blk = pool.get_new_blocks(1)[0]
    _cache_partial(req_a, src_blk)
    dst_blk = pinned.pop()
    pool.move_block_hashes(src_blk, dst_blk)
    pool.free_blocks([dst_blk])
    assert mgr._has_waiting_victim_overlap(2, [wait_a]) is True
    assert mgr._has_waiting_victim_overlap(2, [wait_c]) is False

    # 3. Genuine secondary_hashes alias (64t full + 48t interior partial on one
    # block) conservatively triggers protection and preserves the 48t hit.
    req_full = make_request("full", prompt_a + _toks(200, 1), hbs, sha256)
    alias_blk, mamba_blk = pinned.pop(), pinned.pop()
    pool.cache_full_blocks(req_full, [alias_blk], 0, 1, bs, kv_cache_group_id=0)
    _cache_partial(req_a, alias_blk, group=0)
    _cache_partial(req_a, mamba_blk, group=1)
    assert pool.cached_block_hashes_by_block.get(alias_blk.block_id)
    pool.free_blocks([alias_blk, mamba_blk])
    pool.protect_blocks([blk_b, mamba_blk])
    assert pool.get_new_blocks(1)[0] is dst_blk
    assert next(pool.free_block_queue.iter_blocks_after(None)) is alias_blk
    assert mgr._has_waiting_victim_overlap(1, [wait_a]) is True
    assert mgr._has_waiting_victim_overlap(1, [wait_c]) is True
    assert mgr.protect_waiting_prefixes_for_eviction(1, [wait_a]) is True
    assert next(pool.free_block_queue.iter_blocks_after(None)) is blk_b
    assert mgr.get_num_cached_tokens(wait_a) == 48

    # 4. Unaligned or missing block_hash_num_tokens falls back conservatively.
    victim = next(pool.free_block_queue.iter_blocks_after(None))
    assert victim is blk_b and mgr._has_waiting_victim_overlap(1, [wait_a]) is False
    orig_tokens = victim.block_hash_num_tokens
    for bad in (10, None):
        victim.block_hash_num_tokens = bad
        assert mgr._has_waiting_victim_overlap(1, [wait_a]) is True
    victim.block_hash_num_tokens = orig_tokens


def test_hisparse_cross_pool_isolation_for_waiting_protection():
    """Waiting-queue protection must never pull host blocks into the GPU pool."""
    from tests.v1.core.test_prefix_caching import (
        _allocate_scheduled,
        _host_manager,
        _publish_hisparse_pages,
        make_hisparse_kv_cache_manager,
    )

    manager = make_hisparse_kv_cache_manager(32, BS, enable_caching=True)
    gpu, host = manager.block_pool, _host_manager(manager).block_pool

    req = _make_req("original", _toks(0, 4))
    assert _allocate_scheduled(manager, req, num_new_tokens=64) is not None
    _publish_hisparse_pages(manager)
    manager.free(req)

    waiting = _make_req("waiting", _toks(0, 4))
    assert manager.get_computed_blocks(waiting)[1] == 48
    manager.protect_waiting_prefix(waiting)

    assert all(
        b.pool is not None and b.pool() is gpu
        for b in gpu.free_block_queue.get_all_free_blocks()
    )
    _assert_queue_links(host)
    _assert_queue_links(gpu)


def test_hybrid_eviction_protection_preserves_cross_group_order():
    """Protecting a multi-group hybrid prefix preserves cross-group tail-first
    eviction order so partial eviction retains a jointly usable prefix."""
    from tests.v1.core.test_prefix_caching import (
        make_kv_cache_config,
        make_kv_cache_manager,
        make_request,
        new_kv_cache_group,
    )

    init_none_hash(sha256)
    config = make_kv_cache_config(block_size=BS, num_blocks=20)
    spec2 = deepcopy(next(iter(config.kv_cache_groups[0].kv_cache_specs.values())))
    config.kv_cache_groups.append(new_kv_cache_group(["fa2"], spec2))
    manager = make_kv_cache_manager(config, max_model_len=8192, hash_block_size=BS)

    prompt = list(range(129))
    req = make_request("0", prompt, BS, sha256)
    assert manager.allocate_slots(req, len(prompt)) is not None
    manager.free(req)

    assert manager.protect_waiting_prefix(make_request("w", prompt, BS, sha256)) == 16
    _assert_queue_links(manager.block_pool)

    # Allocating 5 blocks/group (10 blocks) preserves 64 jointly usable tokens.
    pressure = make_request("1", [999] * 80, BS, sha256)
    assert manager.allocate_slots(pressure, pressure.num_tokens) is not None
    assert manager.get_computed_blocks(make_request("2", prompt, BS, sha256))[1] == 64


def test_dedup_preserves_priority_and_prefix_cache_limits():
    """Duplicate waiting prefixes [A1, B, A2] keep A1's higher priority over B,
    and distinct prefix_cache_hit_limit values are not coalesced."""
    sched = _make_sched(10, window=8)
    pfx_a, pfx_b = _toks(100, 3), _toks(200)
    _warm_prefixes(sched, [pfx_a, pfx_b])

    mgr, pool = sched.kv_cache_manager, sched.kv_cache_manager.block_pool
    wait_a1 = _make_req("wait_a1", pfx_a + [42])
    wait_b = _make_req("wait_b", pfx_b + [42])
    wait_a2 = _make_req("wait_a2", pfx_a + [99])

    moved = mgr.protect_waiting_prefixes([wait_a1, wait_b, wait_a2])
    assert moved == 5
    a_ids = {b.block_id for b in mgr.get_computed_blocks(wait_a1)[0].blocks[0]}
    b_ids = {b.block_id for b in mgr.get_computed_blocks(wait_b)[0].blocks[0]}
    free_ids = _free_ids(pool)
    assert max(free_ids.index(i) for i in b_ids) < min(free_ids.index(i) for i in a_ids)

    req_skip = _make_req("req_skip", pfx_a + [42])
    req_skip.prefix_cache_hit_limit = 0
    req_limited = _make_req("req_limited", pfx_a + [42])
    req_limited.prefix_cache_hit_limit = BS
    req_full = _make_req("req_full", pfx_a + [42])

    mgr.protect_waiting_prefix(wait_b)
    moved_limits = mgr.protect_waiting_prefixes([req_skip, req_limited, req_full])
    assert moved_limits == 4
    free_ids = _free_ids(pool)
    assert max(free_ids.index(i) for i in b_ids) < min(free_ids.index(i) for i in a_ids)


def test_lazy_protection_clears_hook_on_exception(monkeypatch):
    """An exception during schedule() must still clear before_cached_eviction."""
    sched = _make_sched(7, window=4)
    sched.add_request(_make_req("wait_a", _toks(100)))

    def _boom(_throttle_prefills: bool = False):
        assert sched.kv_cache_manager.block_pool.before_cached_eviction is not None
        raise RuntimeError("injected failure")

    monkeypatch.setattr(sched, "_schedule_step", _boom)
    with pytest.raises(RuntimeError, match="injected failure"):
        sched.schedule()
    assert sched.kv_cache_manager.block_pool.before_cached_eviction is None


def test_lazy_protection_uses_live_queue_during_waiting_admission():
    """With protection window 2 and admission window 4, protection during
    waiting admission sees the live reordered head [wait_a, wait_b] rather than
    the stale pre-reordering head [cold1, cold2]."""
    sched = _make_sched(
        7,
        window=2,
        max_num_seqs=2,
        cache_aware_admission_window=4,
        cache_aware_admission_threshold=0.0,
    )
    pfx_a, pfx_b = _toks(100), _toks(200)
    _warm_prefixes(sched, [pfx_a, pfx_b, _toks(300)])

    sched.add_request(_make_req("cold1", _toks(400)))
    sched.add_request(_make_req("cold2", _toks(500)))
    sched.add_request(_make_req("wait_a", pfx_a + [42]))
    sched.add_request(_make_req("wait_b", pfx_b + [42]))

    out = sched.schedule()
    assert out.num_scheduled_tokens["wait_a"] == 1
    assert out.num_scheduled_tokens["wait_b"] == 1
    assert sched.kv_cache_manager.block_pool.before_cached_eviction is None


def test_preempted_resumable_lookahead_request_skipped_without_hash_mutation():
    """Preempted resumable requests under hash lookahead can carry stale hashes
    until admission regenerates them; protection must skip them rather than
    protecting obsolete blocks or mutating block_hashes."""
    # Pool=7 (6 usable): session_old(1) + other(2) + run(2) + 1 uncached.
    sched = _make_sched(7, window=4, max_num_seqs=1)
    sched.num_hash_lookahead_tokens = 1
    sched.kv_cache_manager.block_pool.num_hash_lookahead_tokens = 1

    # Turn 1 of resumable streaming session caches block 0 with lookahead token 99.
    session = _make_req(
        "session",
        list(range(100, 115)),
        max_tokens=2,
        resumable=True,
        num_hash_lookahead_tokens=1,
        ignore_eos=True,
    )
    sched.add_request(session)
    _step_decode(sched, sched.schedule(), token_id=115)
    _step_decode(sched, sched.schedule(), token_id=99)
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    old_hash = session.block_hashes[0]

    # Continuation discards lookahead token 99 while retaining stale old_hash.
    sched.add_request(
        _make_req(
            "session",
            [200, 201, 202],
            max_tokens=4,
            resumable=True,
            num_hash_lookahead_tokens=1,
            ignore_eos=True,
        )
    )
    _step_decode(sched, sched.schedule(), token_id=203)
    assert session.block_hashes[0] == old_hash

    # Preempt session -> its stale cached block sits at LRU head of free queue.
    sched.running.remove(session)
    sched._preempt_request(session, 0.0)
    assert session.status == RequestStatus.PREEMPTED

    # Warm an unrelated prefix behind the stale block and fill remaining blocks.
    sched.waiting.remove_request(session)
    _warm_prefixes(sched, [_toks(300, 3)])
    sched.add_request(_make_req("run", _toks(500), max_tokens=2))
    _step_decode(sched, sched.schedule(), token_id=9)

    pool = sched.kv_cache_manager.block_pool
    assert pool.get_num_uncached_free_blocks(1) == 0
    free_before = _free_ids(pool)
    stale_blk = pool.blocks[free_before[0]]
    assert stale_blk.block_hash is not None
    sched.waiting.prepend_request(session)

    # Running decode evicts the stale head block without triggering refresh or
    # mutating session.block_hashes.
    s_evict = sched.schedule()
    assert _free_ids(pool) == free_before[1:]
    assert stale_blk.block_hash is None
    assert session.block_hashes[0] == old_hash

    # After run finishes and session is admitted, Scheduler regenerates
    # canonical hashes for the continuation.
    _step_decode(sched, s_evict, token_id=50256)
    sched.schedule()
    assert session.block_hashes[0] != old_hash


def test_waiting_queue_protection_config_and_cli_validation():
    """Verify opt-in default=0, bounds validation, and CLI forwarding."""
    assert CacheConfig().waiting_queue_eviction_protect_window == 0
    enabled = CacheConfig(waiting_queue_eviction_protect_window=8)
    assert enabled.waiting_queue_eviction_protect_window == 8

    with pytest.raises(ValidationError):
        CacheConfig(waiting_queue_eviction_protect_window=-1)

    parser = FlexibleArgumentParser()
    EngineArgs.add_cli_args(parser)
    args = parser.parse_args(["--waiting-queue-eviction-protect-window", "12"])
    assert EngineArgs.from_cli_args(args).waiting_queue_eviction_protect_window == 12
