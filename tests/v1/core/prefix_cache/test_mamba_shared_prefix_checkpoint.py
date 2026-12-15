# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mamba checkpoints at shared prefix boundaries."""

from types import SimpleNamespace

from tests.v1.core.test_prefix_caching import (
    _make_hybrid_kv_cache_config,
    make_kv_cache_manager,
    make_request,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler

PREFIX = list(range(1, 20_001))


def _manager(block_size):
    init_none_hash(sha256)
    return make_kv_cache_manager(
        _make_hybrid_kv_cache_config(block_size, 8192, ["full", "mamba"]),
        max_model_len=1 << 20,
        enable_caching=True,
        num_hash_lookahead_tokens=1,
    )


def _stub(block_size):
    return SimpleNamespace(
        block_size=block_size,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
        max_num_scheduled_tokens=1 << 20,
        num_hash_lookahead_tokens=1,
        mamba_has_prefill_checkpoint_blocks=False,
    )


def _prefill(manager, stub, request, *, external=0) -> list[int]:
    """Schedule `request` to completion the way `Scheduler.schedule()` does.

    Returns the chunk ends. Every boundary comes from the real splitter, so no
    test in this file hard-codes one.
    """
    blocks, local, junction = manager.get_computed_blocks(request)
    request.shared_prefix_boundary = junction
    ends = []
    first = True
    while request.num_computed_tokens < request.num_tokens:
        new_local, ext = (local, external) if first else (0, 0)
        start = request.num_computed_tokens + new_local + ext
        if start >= request.num_tokens:
            break
        num_new = Scheduler._mamba_block_aligned_split(
            stub, request, request.num_tokens - start, new_local, ext
        )
        if num_new <= 0:
            break
        assert (
            manager.allocate_slots(
                request,
                num_new,
                num_new_computed_tokens=new_local,
                new_computed_blocks=blocks if first else None,
                num_external_computed_tokens=ext,
                has_scheduled_reqs=False,
            )
            is not None
        )
        request.num_computed_tokens = start + num_new
        ends.append(request.num_computed_tokens)
        _, retained = manager.take_kv_cache_block_copies()
        if retained:
            manager.block_pool.free_blocks(retained)
        manager.new_step_starts()
        first = False
    return ends


def _orphaned_full_attention_tail(manager, stub, prompt_len):
    """Simulate a connector restoring attention without a matching state."""
    producer = make_request(
        "producer",
        PREFIX[:prompt_len],
        stub.block_size,
        sha256,
        num_hash_lookahead_tokens=manager.block_pool.num_hash_lookahead_tokens,
    )
    _prefill(manager, stub, producer, external=prompt_len - 1)


def _sibling_hit(manager, shared, suffix, block_size):
    request = make_request(
        "sibling",
        PREFIX[:shared] + suffix,
        block_size,
        sha256,
        num_hash_lookahead_tokens=manager.block_pool.num_hash_lookahead_tokens,
    )
    return manager.get_computed_blocks(request)[1]


def test_sibling_resumes_from_the_observed_junction():
    """The scheduler splits at the junction; the manager must cache there."""
    block_size = 32
    manager = _manager(block_size)
    stub = _stub(block_size)
    _orphaned_full_attention_tail(manager, stub, 2020)

    consumer = make_request(
        "consumer",
        PREFIX[:2017] + [-1] * 583,
        block_size,
        sha256,
        num_hash_lookahead_tokens=manager.block_pool.num_hash_lookahead_tokens,
    )
    junction = manager.get_computed_blocks(consumer)[2]
    assert junction == 2016
    _prefill(manager, stub, consumer)

    hit = _sibling_hit(manager, 2017, [-2] * 583, block_size)
    assert hit == junction, (
        f"the chunk stopped at {junction} but nothing was cached there: "
        f"sibling resumes at {hit}"
    )


def test_mamba_prefix_cache_respects_lookahead():
    block_size = 64
    manager = _manager(block_size)
    prompt_a = PREFIX[:1600]
    hash_ready_boundary = len(prompt_a) - block_size

    _prefill(
        manager,
        _stub(block_size),
        make_request("A", prompt_a, block_size, sha256, num_hash_lookahead_tokens=1),
    )

    tokens_after_a = [-1] * 500
    hit = _sibling_hit(manager, len(prompt_a), tokens_after_a, block_size)
    assert hit == hash_ready_boundary
