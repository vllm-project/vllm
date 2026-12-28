# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for KV twin-group fast paths in KVCacheCoordinator."""

import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import (
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
)
from vllm.v1.request import Request


def _run_trace(disable_twins: bool):
    init_none_hash(sha256)
    block_size = 16
    config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                [f"full_{i}"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=2,
                    head_size=64,
                    dtype=torch.bfloat16,
                ),
            )
            for i in range(3)
        ]
        + [
            new_kv_cache_group(
                [f"swa_{i}"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=2,
                    head_size=64,
                    dtype=torch.bfloat16,
                ),
                SlidingWindowManager.config(sliding_window=block_size),
            )
            for i in range(2)
        ],
    )
    mgr = KVCacheManager(
        kv_cache_config=config,
        max_model_len=256,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
        enable_caching=True,
    )
    if disable_twins:
        mgr.coordinator._twin_groups = None
    else:
        assert mgr.coordinator._twin_groups == ((0, (1, 2)), (3, (4,)))

    hasher = get_request_block_hasher(block_size, sha256)
    prompt = list(range(32))

    def _snapshot(req_ids: tuple[str, ...]):
        return (
            mgr.block_pool.get_num_free_blocks(),
            {
                rid: tuple(
                    [b.block_id for b in m.req_to_blocks.get(rid, ())]
                    for m in mgr.coordinator.single_type_managers
                )
                for rid in req_ids
            },
        )

    trace: list[object] = []
    mgr.new_step_starts()
    r1 = Request(
        "r1",
        list(prompt),
        SamplingParams(max_tokens=32),
        None,
        block_hasher=hasher,
    )
    computed, num_hit = mgr.get_computed_blocks(r1)[:2]
    assert num_hit == 0
    assert mgr.allocate_slots(r1, len(prompt), num_hit, computed) is not None
    r1.num_computed_tokens = len(prompt)
    trace.append(("prefill_r1", _snapshot(("r1",))))

    for step in range(20):
        mgr.new_step_starts()
        r1.append_output_token_ids(100 + step)
        assert mgr.allocate_slots(r1, 1) is not None
        r1.num_computed_tokens += 1
        trace.append((f"decode_r1_{step}", _snapshot(("r1",))))

    mgr.new_step_starts()
    r2 = Request(
        "r2",
        list(prompt) + [200, 201, 202, 203],
        SamplingParams(max_tokens=8),
        None,
        block_hasher=hasher,
    )
    computed2, num_hit2 = mgr.get_computed_blocks(r2)[:2]
    assert num_hit2 > 0
    assert (
        mgr.allocate_slots(r2, len(r2.prompt_token_ids) - num_hit2, num_hit2, computed2)
        is not None
    )
    r2.num_computed_tokens = len(r2.prompt_token_ids)
    trace.append(("prefill_r2_hit", num_hit2, _snapshot(("r1", "r2"))))

    mgr.free(r1)
    mgr.free(r2)
    trace.append(("after_free", _snapshot(("r1", "r2"))))
    return trace


def test_kv_twin_groups_matches_baseline():
    assert _run_trace(disable_twins=False) == _run_trace(disable_twins=True)


def _run_partial_tail_trace(disable_twins: bool):
    init_none_hash(sha256)
    hash_block_size = 16
    block_size = 2 * hash_block_size
    config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                [f"full_{i}"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=2,
                    head_size=64,
                    dtype=torch.bfloat16,
                ),
            )
            for i in range(3)
        ]
        + [
            new_kv_cache_group(
                ["mamba_0"],
                MambaSpec(
                    block_size=block_size,
                    shapes=((1, 1),),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(enable_prefix_caching=True),
            )
        ],
    )
    mgr = KVCacheManager(
        kv_cache_config=config,
        max_model_len=256,
        scheduler_block_size=block_size,
        hash_block_size=hash_block_size,
        enable_caching=True,
        enable_kv_cache_events=True,
    )
    assert mgr.coordinator.enable_partial_hash_hits
    if disable_twins:
        mgr.coordinator._twin_groups = None
    else:
        assert mgr.coordinator._twin_groups == ((0, (1, 2)), (3, ()))

    hasher = get_request_block_hasher(hash_block_size, sha256)
    # Prompt ends mid-block (20 tokens with block_size=32, hash_block_size=16)
    # so reusable prefix is 16 tokens -> triggers _cache_partial_tail_block
    # without changing num_cached_block.
    prompt = list(range(20))

    mgr.new_step_starts()
    r1 = Request(
        "r1",
        list(prompt),
        SamplingParams(max_tokens=16),
        None,
        block_hasher=hasher,
    )
    computed1, num_hit1 = mgr.get_computed_blocks(r1)[:2]
    assert num_hit1 == 0
    # Split prefill at hash_block_size (16) then the remaining 4 tokens so
    # Mamba align checkpoints at 16 and FullAttention twins register their
    # partial tail entry at 16 without changing num_cached_block.
    assert mgr.allocate_slots(r1, hash_block_size, num_hit1, computed1) is not None
    r1.num_computed_tokens = hash_block_size
    mgr.new_step_starts()
    assert mgr.allocate_slots(r1, len(prompt) - hash_block_size) is not None
    r1.num_computed_tokens = len(prompt)
    events_after_prefill = mgr.take_events()
    full_group_events = [e for e in events_after_prefill if e.group_idx in (0, 1, 2)]
    assert len(full_group_events) == 3

    for step in range(4):
        mgr.new_step_starts()
        r1.append_output_token_ids(100 + step)
        assert mgr.allocate_slots(r1, 1) is not None
        r1.num_computed_tokens += 1
    events_after_decode = mgr.take_events()
    assert events_after_decode == []

    mgr.new_step_starts()
    r2 = Request(
        "r2",
        list(prompt) + [200, 201],
        SamplingParams(max_tokens=8),
        None,
        block_hasher=hasher,
    )
    computed2, num_hit2 = mgr.get_computed_blocks(r2)[:2]
    assert num_hit2 == hash_block_size
    assert (
        mgr.allocate_slots(r2, len(r2.prompt_token_ids) - num_hit2, num_hit2, computed2)
        is not None
    )
    r2.num_computed_tokens = len(r2.prompt_token_ids)
    events_after_r2 = mgr.take_events()

    mgr.free(r1)
    mgr.free(r2)
    return (
        num_hit2,
        events_after_prefill,
        events_after_decode,
        events_after_r2,
        mgr.block_pool.get_num_free_blocks(),
    )


def test_kv_twin_groups_partial_tail_block_caching():
    assert _run_partial_tail_trace(disable_twins=False) == _run_partial_tail_trace(
        disable_twins=True
    )


def _run_shared_prefix_swa_free_blocks(disable_twins: bool) -> list[int]:
    init_none_hash(sha256)
    bs = 16
    spec = AttentionSpec(
        block_size=bs, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    swa = SlidingWindowManager.config(sliding_window=64)
    groups = [new_kv_cache_group(["full"], spec)]
    groups += [new_kv_cache_group([f"swa_{i}"], spec, swa) for i in range(3)]
    mgr = KVCacheManager(
        KVCacheConfig(num_blocks=200, kv_cache_tensors=[], kv_cache_groups=groups),
        max_model_len=512,
        scheduler_block_size=bs,
        hash_block_size=bs,
        enable_caching=True,
    )
    if disable_twins:
        mgr.coordinator._twin_groups = None
    else:
        assert mgr.coordinator._twin_groups == ((0, ()), (1, (2, 3)))

    hasher = get_request_block_hasher(bs, sha256)
    reqs = [
        Request(
            rid,
            list(range(129)),
            SamplingParams(max_tokens=99),
            None,
            block_hasher=hasher,
        )
        for rid in ("A", "B")
    ]
    for r in reqs:
        blocks, hit = mgr.get_computed_blocks(r)[:2]
        assert mgr.allocate_slots(r, r.num_tokens - hit, hit, blocks) is not None
        r.num_computed_tokens = r.num_tokens

    free: list[int] = []
    for step in range(96):
        mgr.new_step_starts()
        for i, r in enumerate(reqs):
            r.append_output_token_ids(1000 * (i + 1) + step)
            assert mgr.allocate_slots(r, 1) is not None
            r.num_computed_tokens += 1
        free.append(mgr.block_pool.get_num_free_blocks())
    for r in reqs:
        mgr.free(r)
    return free


def test_kv_twin_groups_remove_skipped_blocks_shared_prefix():
    assert _run_shared_prefix_swa_free_blocks(
        disable_twins=False
    ) == _run_shared_prefix_swa_free_blocks(disable_twins=True)


def _run_admission_cap_divergent_refcount(
    disable_twins: bool,
) -> tuple[int, tuple[int, int]]:
    init_none_hash(sha256)
    bs = 16
    spec = AttentionSpec(
        block_size=bs, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    swa = SlidingWindowManager.config(sliding_window=32)
    groups = [new_kv_cache_group([f"swa_{i}"], spec, swa) for i in range(2)]
    # Small pool so a single extra allocation evicts only one twin's tail block.
    mgr = KVCacheManager(
        KVCacheConfig(num_blocks=16, kv_cache_tensors=[], kv_cache_groups=groups),
        max_model_len=256,
        max_in_flight_tokens=16,
        scheduler_block_size=bs,
        hash_block_size=bs,
        enable_caching=True,
    )
    if disable_twins:
        mgr.coordinator._twin_groups = None
    else:
        assert mgr.coordinator._twin_groups == ((0, (1,)),)

    hasher = get_request_block_hasher(bs, sha256)
    prompt = list(range(33))

    # 1. r1 populates 2 full cached blocks in both SWA twins, then frees them.
    mgr.new_step_starts()
    r1 = Request(
        "r1", list(prompt), SamplingParams(max_tokens=16), None, block_hasher=hasher
    )
    blocks1, hit1 = mgr.get_computed_blocks(r1)[:2]
    assert hit1 == 0
    assert mgr.allocate_slots(r1, len(prompt), hit1, blocks1) is not None
    r1.num_computed_tokens = len(prompt)
    mgr.free(r1)

    # 2. Drain the free queue until exactly one group's block at position 1 is evicted.
    evictors = []
    block_hash_1 = r1.block_hashes[1]
    while True:
        g0 = mgr.has_cached_block(block_hash_1, 0)
        g1 = mgr.has_cached_block(block_hash_1, 1)
        if g0 != g1:
            break
        evictors.append(mgr.block_pool.get_new_blocks(1))
    for blks in evictors:
        mgr.block_pool.free_blocks(blks)

    # 3. r2 misses position 1 (since one twin lost it) and caches new blocks;
    # the surviving twin now holds duplicate entries with the older free block first.
    mgr.new_step_starts()
    r2 = Request(
        "r2", list(prompt), SamplingParams(max_tokens=64), None, block_hasher=hasher
    )
    blocks2, hit2 = mgr.get_computed_blocks(r2)[:2]
    assert hit2 == bs
    assert mgr.allocate_slots(r2, len(prompt) - hit2, hit2, blocks2) is not None
    r2.num_computed_tokens = len(prompt)

    # 4. r3 hits both blocks: one twin reuses the older free block while the
    # other reuses r2's active block, diverging ref_cnt across the twins.
    mgr.new_step_starts()
    r3 = Request(
        "r3", list(prompt), SamplingParams(max_tokens=16), None, block_hasher=hasher
    )
    blocks3, hit3 = mgr.get_computed_blocks(r3)[:2]
    assert hit3 == 2 * bs
    assert mgr.allocate_slots(r3, len(prompt) - hit3, hit3, blocks3) is not None
    r3.num_computed_tokens = len(prompt)

    recyclable = tuple(
        m._num_recyclable_blocks(m.req_to_blocks["r2"])
        for m in mgr.coordinator.single_type_managers
    )
    assert recyclable[0] != recyclable[1]
    remaining = mgr.get_request_remaining_blocks(r2, num_extra_tokens=64)
    mgr.free(r2)
    mgr.free(r3)
    return remaining, recyclable


def test_kv_twin_groups_admission_cap_divergent_refcount():
    assert _run_admission_cap_divergent_refcount(
        disable_twins=False
    ) == _run_admission_cap_divergent_refcount(disable_twins=True)


def test_kv_twin_groups_same_step_hits_disabled():
    def _run(disable_twins: bool):
        init_none_hash(sha256)
        bs = 16
        spec = AttentionSpec(
            block_size=bs, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
        )
        swa = SlidingWindowManager.config(sliding_window=32, same_step_hits=False)
        groups = [new_kv_cache_group([f"swa_{i}"], spec, swa) for i in range(3)]
        mgr = KVCacheManager(
            KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups),
            max_model_len=256,
            scheduler_block_size=bs,
            hash_block_size=bs,
            enable_caching=True,
        )
        if disable_twins:
            mgr.coordinator._twin_groups = None
        else:
            assert mgr.coordinator._twin_groups == ((0, (1, 2)),)

        hasher = get_request_block_hasher(bs, sha256)
        prompt = list(range(33))
        mgr.new_step_starts()
        r1 = Request(
            "r1", list(prompt), SamplingParams(max_tokens=8), None, block_hasher=hasher
        )
        b1, h1 = mgr.get_computed_blocks(r1)[:2]
        assert mgr.allocate_slots(r1, len(prompt), h1, b1) is not None

        # Same-step lookup must be deferred identically across all twins.
        r2 = Request(
            "r2", list(prompt), SamplingParams(max_tokens=8), None, block_hasher=hasher
        )
        b2, h2 = mgr.get_computed_blocks(r2)[:2]
        deferred_same_step = mgr.coordinator.defers_hit(b2.blocks)
        per_group_cached = tuple(
            len(m.cached_block_ids_this_step)
            for m in mgr.coordinator.single_type_managers
        )
        assert deferred_same_step is True
        assert per_group_cached == (2, 2, 2)
        mgr.free(r1)
        return h2, deferred_same_step, per_group_cached

    assert _run(disable_twins=False) == _run(disable_twins=True)
