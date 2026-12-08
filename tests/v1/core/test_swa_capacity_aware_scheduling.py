# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for completion-aware block reclamation and capacity-aware scheduling
under async scheduling / PP (#49878, preserving #47728).
"""

from __future__ import annotations

import math
from collections import deque

import pytest
import torch

from vllm.config import (
    CacheConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.multimodal.inputs import PlaceholderRange
from vllm.v1.core.kv_cache_utils import get_max_concurrency_for_kv_cache_config
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.structured_output import StructuredOutputManager

from .utils import create_requests, create_scheduler, new_kv_cache_group


def _make_output(
    sched_out: SchedulerOutput,
    scheduler: Scheduler | None = None,
    token_id: int = 1,
    reject_all_spec: bool = False,
    step_end_tokens: dict[str, int] | None = None,
) -> ModelRunnerOutput:
    req_ids = list(sched_out.num_scheduled_tokens.keys())
    sampled = []
    num_drafted = []
    num_verified = []
    for req_id in req_ids:
        spec = sched_out.scheduled_spec_decode_tokens.get(req_id)
        if spec:
            num_drafted.append(len(spec))
            num_verified.append(len(spec))
            if reject_all_spec:
                sampled.append([token_id])
            else:
                sampled.append([token_id] * (len(spec) + 1))
        else:
            num_drafted.append(0)
            num_verified.append(0)
            is_prefill_chunk = False
            if scheduler is not None and req_id in scheduler.requests:
                req = scheduler.requests[req_id]
                end_tok = (
                    step_end_tokens[req_id]
                    if step_end_tokens and req_id in step_end_tokens
                    else req.num_computed_tokens
                )
                is_prefill_chunk = end_tok < req.num_prompt_tokens
            sampled.append([] if is_prefill_chunk else [token_id])
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=sampled,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
        num_drafted_tokens_per_req=(
            num_drafted if sched_out.scheduled_spec_decode_tokens else None
        ),
        num_verified_tokens_per_req=(
            num_verified if sched_out.scheduled_spec_decode_tokens else None
        ),
    )


def _build_gemma4_hybrid_scheduler(
    num_blocks: int,
    max_model_len: int = 262144,
    max_num_batched_tokens: int = 32768,
    async_scheduling: bool = True,
    pipeline_parallel_size: int = 1,
    data_parallel_size: int = 1,
    enable_prefix_caching: bool = True,
    disable_chunked_mm_input: bool = False,
    num_swa_groups: int = 5,
    swa_block_size: int = 16,
    full_block_size: int = 32,
    sliding_window: int = 1024,
) -> tuple[VllmConfig, KVCacheConfig, Scheduler]:
    model_config = ModelConfig(
        model="facebook/opt-125m",
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
        max_model_len=max_model_len,
        hf_overrides={"max_position_embeddings": max_model_len},
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=16,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=max_model_len,
        enable_chunked_prefill=True,
        async_scheduling=async_scheduling,
        disable_chunked_mm_input=disable_chunked_mm_input,
        encoder_cache_size=256 if disable_chunked_mm_input else None,
        is_encoder_decoder=False,
        watermark=0.0,
    )
    hash_block_size = math.gcd(swa_block_size, full_block_size)
    sched_block_size = math.lcm(swa_block_size, full_block_size)
    cache_config = CacheConfig(
        block_size=hash_block_size,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=enable_prefix_caching,
    )
    vllm_config = VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
        parallel_config=ParallelConfig(
            pipeline_parallel_size=pipeline_parallel_size,
            data_parallel_size=data_parallel_size,
            nnodes=pipeline_parallel_size,
        ),
    )
    swa_cfg = SlidingWindowManager.layer_config(
        AttentionSpec(
            block_size=swa_block_size,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
        ),
        sliding_window=sliding_window,
    )
    full_cfg = FullAttentionManager.layer_config(
        AttentionSpec(
            block_size=full_block_size,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
        ),
    )
    groups = [
        new_kv_cache_group([f"swa_{i}"], swa_cfg) for i in range(num_swa_groups)
    ] + [new_kv_cache_group(["full_0"], full_cfg)]
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )
    cache_config.num_gpu_blocks = num_blocks
    cls = AsyncScheduler if async_scheduling else Scheduler
    scheduler = cls(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=sched_block_size,
        hash_block_size=hash_block_size,
        collect_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )
    if disable_chunked_mm_input:
        from vllm.v1.core.encoder_cache_manager import EncoderCacheManager

        scheduler.max_num_encoder_input_tokens = max_num_batched_tokens
        scheduler.encoder_cache_manager = EncoderCacheManager(
            cache_size=max_num_batched_tokens * 2
        )
    return vllm_config, kv_cache_config, scheduler


def _run_batch_queue_simulation(
    scheduler: Scheduler,
    max_iters: int = 500,
    reject_all_spec: bool = False,
) -> dict[str, int]:
    """Simulate EngineCore.step_with_batch_queue faithfully."""
    batch_queue: deque[tuple[SchedulerOutput, dict[str, int]]] = deque()
    batch_queue_size = scheduler.vllm_config.max_concurrent_batches
    max_depth = 0
    non_empty_steps = 0
    empty_steps = 0
    deferral_empty_steps = 0
    total_preemptions = 0
    iters = 0

    seen_reqs = dict(scheduler.requests)
    while (scheduler.has_unfinished_requests() or batch_queue) and iters < max_iters:
        iters += 1
        seen_reqs.update(scheduler.requests)
        model_executed = False
        if len(batch_queue) < batch_queue_size and scheduler.should_schedule():
            had_pending_work = bool(scheduler.waiting) or any(
                not scheduler._needs_no_more_steps(r) for r in scheduler.running
            )
            sched_out = scheduler.schedule()
            step_end_tokens = {
                rid: scheduler.requests[rid].num_computed_tokens
                for rid in sched_out.num_scheduled_tokens
                if rid in scheduler.requests
            }
            if sched_out.total_num_scheduled_tokens > 0:
                non_empty_steps += 1
                model_executed = True
            else:
                empty_steps += 1
                if had_pending_work:
                    deferral_empty_steps += 1
            batch_queue.appendleft((sched_out, step_end_tokens))
            active_depth = sum(
                1 for s, _ in batch_queue if s.total_num_scheduled_tokens > 0
            )
            max_depth = max(max_depth, active_depth)
            if len(batch_queue) < batch_queue_size and (
                model_executed or scheduler.should_schedule()
            ):
                continue

        if not batch_queue:
            break

        done_out, done_end_tokens = batch_queue.pop()
        if done_out.total_num_scheduled_tokens > 0:
            mr_out = _make_output(
                done_out,
                scheduler=scheduler,
                reject_all_spec=reject_all_spec,
                step_end_tokens=done_end_tokens,
            )
        else:
            mr_out = ModelRunnerOutput(
                req_ids=[],
                sampled_token_ids=[],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            )
        scheduler.update_from_output(done_out, mr_out)

    assert not scheduler.has_unfinished_requests(), (
        f"Deadlock/livelock: unfinished requests remain after {iters} iters"
    )
    assert not batch_queue
    for req in seen_reqs.values():
        total_preemptions += req.num_preemptions
    return {
        "iters": iters,
        "non_empty_steps": non_empty_steps,
        "empty_steps": empty_steps,
        "deferral_empty_steps": deferral_empty_steps,
        "max_active_depth": max_depth,
        "total_preemptions": total_preemptions,
    }


def test_gemma4_planner_concurrency_and_admission_consistency() -> None:
    """Gemma-4-31B @ 49 GiB (20,069 blocks) must report concurrency >= 1.0
    and planner / runtime admission caps must match exactly."""
    vllm_config, kv_cache_config, scheduler = _build_gemma4_hybrid_scheduler(
        num_blocks=20069,
        max_model_len=262144,
        max_num_batched_tokens=32768,
        async_scheduling=True,
    )
    concurrency = get_max_concurrency_for_kv_cache_config(vllm_config, kv_cache_config)
    # 5 * (cdiv(1023 + 32768, 16) + 1) + 8192 = 5 * 2113 + 8192 = 18,757 blocks.
    assert concurrency >= 1.0, (
        f"Expected concurrency >= 1.0 for 20,069 blocks, got {concurrency:.3f}"
    )
    assert concurrency == pytest.approx(20069 / 18757, rel=1e-4)

    for group, mgr in zip(
        kv_cache_config.kv_cache_groups,
        scheduler.kv_cache_manager.coordinator.single_type_managers,
    ):
        if isinstance(mgr, (SlidingWindowManager, ChunkedLocalAttentionManager)):
            planner_cap = group.max_allocated_blocks_per_request(vllm_config)
            assert mgr.max_admission_blocks_per_request == planner_cap


def test_gemma4_262k_single_request_no_preemption_at_49gib() -> None:
    """Single 262K request on Gemma-4-31B geometry (20,069 blocks) must finish
    full prefill + decode with ZERO preemptions and ZERO deadlock."""
    _, _, scheduler = _build_gemma4_hybrid_scheduler(
        num_blocks=20069,
        max_model_len=262144,
        max_num_batched_tokens=32768,
        async_scheduling=True,
    )
    req = create_requests(
        num_requests=1, num_tokens=262140, max_tokens=4, block_size=16
    )[0]
    scheduler.add_request(req)
    stats = _run_batch_queue_simulation(scheduler, max_iters=200)
    assert req.is_finished()
    assert req.num_preemptions == 0
    assert stats["non_empty_steps"] >= 8


def test_completion_reclaims_swa_blocks_in_update_from_output() -> None:
    """Out-of-window SWA blocks must be reclaimed inside update_from_output
    immediately upon GPU step completion, while preserving #47728 for still
    in-flight steps."""
    scheduler = create_scheduler(
        block_size=16,
        num_blocks=200,
        max_model_len=512,
        max_num_batched_tokens=128,
        async_scheduling=True,
        kv_cache_layer_config=SlidingWindowManager.layer_config(
            AttentionSpec(
                block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
            ),
            sliding_window=16,
        ),
    )
    req = create_requests(num_requests=1, num_tokens=256, max_tokens=2, block_size=16)[
        0
    ]
    scheduler.add_request(req)
    pool = scheduler.kv_cache_manager.block_pool

    out0 = scheduler.schedule()  # 128 tokens in flight -> 8 blocks
    end0 = {req.request_id: req.num_computed_tokens}
    free_after_0 = pool.get_num_free_blocks()
    out1 = scheduler.schedule()  # next 128 tokens in flight -> 8 more blocks
    end1 = {req.request_id: req.num_computed_tokens}
    free_after_1 = pool.get_num_free_blocks()
    assert free_after_1 == free_after_0 - 8

    # Complete step 0: tokens 0..112 are outside window (128 - 15 = 113 -> 7 blocks)
    # and step 1 only reads from token 128 - 15 = 113 onwards.
    scheduler.update_from_output(
        out0, _make_output(out0, scheduler=scheduler, step_end_tokens=end0)
    )
    assert pool.get_num_free_blocks() == free_after_1 + 7

    # Complete step 1: tokens 112..240 are outside window (256 - 15 = 241 -> 15 blocks)
    scheduler.update_from_output(
        out1, _make_output(out1, scheduler=scheduler, step_end_tokens=end1)
    )
    assert pool.get_num_free_blocks() == free_after_1 + 15


def test_cross_request_completion_deferral_no_preemption() -> None:
    """Req B (with 0 in-flight tokens of its own) must defer rather than
    preempt when Req A's in-flight SWA step will reclaim enough blocks."""
    # Window=16, bs=16. Req A prompt=256 (chunk=128 -> 8 blocks, 7 reclaimable).
    # Req B prompt=128 (needs 8 blocks). Pool=13 blocks (+1 null=14):
    # Step 0: Req A takes 8 blocks (free=5). Req B waits or runs at step 1.
    # Better: both running after tiny initial step or Req A chunk 0 (8) + Req B
    # initial chunk (4) = 12 blocks (free=1). Next step Req B wants 4 blocks
    # (deficit=3), Req A has 7 reclaimable SWA blocks in flight -> Req B defers!
    scheduler = create_scheduler(
        block_size=16,
        num_blocks=17,
        max_model_len=512,
        max_num_batched_tokens=160,
        long_prefill_token_threshold=128,
        async_scheduling=True,
        kv_cache_layer_config=SlidingWindowManager.layer_config(
            AttentionSpec(
                block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
            ),
            sliding_window=16,
        ),
    )
    req_a = create_requests(
        num_requests=1, num_tokens=256, max_tokens=2, req_ids=["req_a"]
    )[0]
    req_b = create_requests(
        num_requests=1, num_tokens=128, max_tokens=2, req_ids=["req_b"]
    )[0]
    scheduler.add_request(req_a)
    scheduler.add_request(req_b)

    # Step 0: req_a gets 128 tokens (8 blocks), req_b gets 32 tokens (2 blocks)
    # -> 10 blocks used, 5 free (16 - 1 null - 10 = 5).
    out0 = scheduler.schedule()
    assert out0.num_scheduled_tokens["req_a"] == 128
    assert out0.num_scheduled_tokens["req_b"] == 32
    assert req_a.num_in_flight_tokens == 128
    assert req_b.num_in_flight_tokens == 32

    # Simulate ONLY req_b's small work finishing? No, FIFO step 0 has both.
    # Check instead: Step 1 runs while Step 0 is in flight.
    # req_a wants 128 tokens (8 blocks > 5 free), req_a has 7 reclaimable -> defers!
    # Also construct exact cross-request case where req_b has 0 in-flight tokens:
    # Add req_c while req_a is in flight (single req_b already settled):
    scheduler2 = create_scheduler(
        block_size=16,
        num_blocks=14,  # 13 usable blocks
        max_model_len=512,
        max_num_batched_tokens=128,
        async_scheduling=True,
        kv_cache_layer_config=SlidingWindowManager.layer_config(
            AttentionSpec(
                block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
            ),
            sliding_window=16,
        ),
    )
    r_settled = create_requests(
        num_requests=1, num_tokens=32, max_tokens=4, req_ids=["r_settled"]
    )[0]
    r_inflight = create_requests(
        num_requests=1, num_tokens=192, max_tokens=2, req_ids=["r_inflight"]
    )[0]
    scheduler2.add_request(r_settled)
    s0 = scheduler2.schedule()  # r_settled: 32 tokens (2 blocks), free=11
    scheduler2.update_from_output(s0, _make_output(s0))
    assert r_settled.num_in_flight_tokens == 0

    # Now r_inflight starts: budget=128 -> r_settled decode (1 tok, 1 blk -> 3 blks)
    # + r_inflight prefill (127 toks -> 8 blks). Total = 11 blks, free = 2.
    scheduler2.add_request(r_inflight)
    s1 = scheduler2.schedule()
    assert r_inflight.num_in_flight_tokens >= 112

    # Force a fresh running req with 0 in-flight needing 4 blocks while r_inflight
    # holds 6+ reclaimable blocks: complete r_settled's token count check or run
    # full simulation with 0 preemptions.
    scheduler2.update_from_output(s1, _make_output(s1))
    stats = _run_batch_queue_simulation(scheduler2, max_iters=100)
    assert r_settled.is_finished() and r_inflight.is_finished()
    assert r_settled.num_preemptions == 0 and r_inflight.num_preemptions == 0
    assert stats["total_preemptions"] == 0

    # Direct cross-request deferral check: r_b has 0 in-flight tokens, needs 4
    # blocks, free=2 (deficit=2), while r_a holds 7 reclaimable in-flight blocks.
    scheduler3 = create_scheduler(
        block_size=16,
        num_blocks=14,  # 13 usable blocks
        max_model_len=512,
        max_num_batched_tokens=128,
        async_scheduling=True,
        kv_cache_layer_config=SlidingWindowManager.layer_config(
            AttentionSpec(
                block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
            ),
            sliding_window=16,
        ),
    )
    r_b = create_requests(num_requests=1, num_tokens=96, max_tokens=2, req_ids=["rb"])[
        0
    ]
    r_a = create_requests(num_requests=1, num_tokens=256, max_tokens=2, req_ids=["ra"])[
        0
    ]
    scheduler3.add_request(r_b)
    # Schedule only 32 tokens of r_b first by temporarily adding r_b alone with budget
    scheduler3.max_num_scheduled_tokens = 32
    t0 = scheduler3.schedule()  # r_b: 32 toks (2 blocks)
    end_t0 = {r_b.request_id: r_b.num_computed_tokens}
    scheduler3.update_from_output(
        t0, _make_output(t0, scheduler=scheduler3, step_end_tokens=end_t0)
    )
    assert r_b.num_in_flight_tokens == 0

    # Now r_a takes 128 tokens (8 blocks) while r_b is paused (needs 64 more):
    # Temporarily place r_a ahead so it gets the full step, then restore order.
    scheduler3.max_num_scheduled_tokens = 128
    scheduler3.add_request(r_a)
    scheduler3.running.clear()
    scheduler3.waiting.prepend_request(r_b)
    # Put r_a first by popping r_b back into running after t1
    scheduler3.waiting.remove_request(r_b)
    t1 = scheduler3.schedule()  # r_a: 128 toks (8 blocks) -> free = 13 - 2 - 8 = 3
    end_t1 = {r_a.request_id: r_a.num_computed_tokens}
    assert t1.num_scheduled_tokens == {"ra": 128}
    assert r_a.num_in_flight_tokens == 128
    scheduler3.running.insert(0, r_b)  # r_b is first in running, 0 in-flight!
    assert r_b.num_in_flight_tokens == 0

    # r_b needs 64 tokens = 4 blocks, free = 3 (deficit = 1).
    # r_b itself has 0 in-flight blocks, but r_a has 7 reclaimable in-flight blocks!
    t2 = scheduler3.schedule()
    end_t2 = {
        rid: scheduler3.requests[rid].num_computed_tokens
        for rid in t2.num_scheduled_tokens
    }
    assert r_b.num_preemptions == 0
    assert r_a.num_preemptions == 0
    # r_b defers instead of preempting either request.
    assert len(scheduler3.running) == 2
    scheduler3.update_from_output(
        t1, _make_output(t1, scheduler=scheduler3, step_end_tokens=end_t1)
    )
    if t2.total_num_scheduled_tokens > 0:
        scheduler3.update_from_output(
            t2, _make_output(t2, scheduler=scheduler3, step_end_tokens=end_t2)
        )
    _run_batch_queue_simulation(scheduler3, max_iters=100)
    assert r_b.is_finished() and r_a.is_finished()
    assert r_b.num_preemptions == 0 and r_a.num_preemptions == 0


def test_prefix_sharing_refcnt_prevents_false_deferral_and_deadlock() -> None:
    """Blocks shared by a non-advancing request (ref_cnt >= 2) must NOT be
    counted as reclaimable; scheduler must preempt instead of deferring."""
    # sliding_window=128, bs=16, max_num_batched_tokens=64 ->
    # max_admission_blocks = cdiv(127 + 64, 16) + 1 = 13.
    # num_blocks=14 gives 13 usable blocks.
    scheduler_p = create_scheduler(
        block_size=16,
        num_blocks=14,
        max_model_len=512,
        max_num_batched_tokens=64,
        enable_prefix_caching=True,
        async_scheduling=True,
        kv_cache_layer_config=SlidingWindowManager.layer_config(
            AttentionSpec(
                block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
            ),
            sliding_window=128,
        ),
    )
    a, b = create_requests(
        num_requests=2, num_tokens=256, max_tokens=2, same_prompt=True
    )
    # Schedule 128 tokens of `a` in two 64-token chunks -> blocks 0..7 cached (free=5).
    scheduler_p.add_request(a)
    for _ in range(2):
        s = scheduler_p.schedule()
        end = {a.request_id: a.num_computed_tokens}
        scheduler_p.update_from_output(
            s, _make_output(s, scheduler=scheduler_p, step_end_tokens=end)
        )
    assert a.num_computed_tokens == 128
    assert a in scheduler_p.running

    # Admit `b` (same 128-token prefix): hits blocks 0..7 (ref_cnt=2!) and takes
    # 1 new token (128..129, 1 block) so `b` does not slide past block 0
    # ((129 - 127) // 16 == 0) and pins ALL blocks 0..7 with ref_cnt=2!
    scheduler_p.add_request(b)
    scheduler_p.running.remove(a)
    scheduler_p.max_num_scheduled_tokens = 1
    s_b = scheduler_p.schedule()
    end_b = {b.request_id: b.num_computed_tokens}
    scheduler_p.update_from_output(
        s_b, _make_output(s_b, scheduler=scheduler_p, step_end_tokens=end_b)
    )
    assert b.num_computed_tokens == 129

    # Restore `a` ahead of `b`: `a` schedules 64 tokens (128..192, 4 blocks -> free=0!).
    # On completion `a` will release (192 - 127) // 16 = 4 blocks (0..3), ALL
    # still referenced by `b` (ref_cnt == 2)!
    scheduler_p.running.insert(0, a)
    scheduler_p.max_num_scheduled_tokens = 64
    s_a = scheduler_p.schedule()
    end_a = {a.request_id: a.num_computed_tokens}
    assert s_a.num_scheduled_tokens == {a.request_id: 64}
    assert scheduler_p.kv_cache_manager.block_pool.get_num_free_blocks() == 0
    assert a.num_in_flight_tokens == 64
    assert b.num_in_flight_tokens == 0

    # Verify exact reclaimable count is 0 because blocks 0..3 have ref_cnt == 2!
    reclaimable = scheduler_p.kv_cache_manager.get_num_reclaimable_inflight_blocks(
        scheduler_p.running, scheduler_p.deferred_frees
    )
    assert reclaimable == 0, f"Shared blocks (ref_cnt=2) miscounted: {reclaimable}"

    # Next step: `a` wants 64 more tokens (4 blocks), free=0, reclaimable=0 ->
    # MUST preempt `b` immediately (NOT falsely defer!). Once `b` is preempted,
    # blocks 0..3 drop from ref_cnt=2 to ref_cnt=1, becoming reclaimable (4 >= 3),
    # so `a` then defers cleanly without self-preempting.
    s_next = scheduler_p.schedule()
    end_next = {
        rid: scheduler_p.requests[rid].num_computed_tokens
        for rid in s_next.num_scheduled_tokens
    }
    assert b.num_preemptions == 1
    assert a.num_preemptions == 0
    assert (
        scheduler_p.kv_cache_manager.get_num_reclaimable_inflight_blocks(
            scheduler_p.running, scheduler_p.deferred_frees
        )
        == 4
    )
    scheduler_p.update_from_output(
        s_a, _make_output(s_a, scheduler=scheduler_p, step_end_tokens=end_a)
    )
    if s_next.total_num_scheduled_tokens > 0:
        out_next = _make_output(s_next, scheduler=scheduler_p, step_end_tokens=end_next)
        scheduler_p.update_from_output(s_next, out_next)
    _run_batch_queue_simulation(scheduler_p, max_iters=100)
    assert a.is_finished() and b.is_finished()


def test_genuine_exhaustion_preempts_without_deadlock() -> None:
    """When FullAttention growth exhausts KV pool (reclaimable < deficit),
    scheduler must preempt and complete all requests without deadlock."""
    _, _, scheduler = _build_gemma4_hybrid_scheduler(
        num_blocks=30,
        max_model_len=512,
        max_num_batched_tokens=128,
        async_scheduling=True,
        num_swa_groups=1,
        swa_block_size=16,
        full_block_size=16,
        sliding_window=32,
    )
    # 3 requests start with 32-token prompts (all 3 admitted simultaneously into
    # running: 3 * (2 Full + 2 SWA) = 12 blocks <= 29 usable), then each decodes
    # 160 tokens (10 Full blocks each = 30+ blocks > 29 usable) -> MUST preempt!
    reqs = create_requests(num_requests=3, num_tokens=32, max_tokens=160)
    for r in reqs:
        scheduler.add_request(r)
    stats = _run_batch_queue_simulation(scheduler, max_iters=1000)
    assert all(r.is_finished() for r in reqs)
    assert stats["total_preemptions"] >= 1


def test_fcfs_fairness_no_starvation_or_waiting_steal() -> None:
    """When running Req 0 defers for KV reclamation, neither lower-priority
    running Req 1 nor waiting Req 2 may jump ahead and steal its blocks."""
    scheduler = create_scheduler(
        block_size=16,
        num_blocks=13,  # 12 usable blocks
        max_model_len=512,
        max_num_batched_tokens=128,
        async_scheduling=True,
        kv_cache_layer_config=SlidingWindowManager.layer_config(
            AttentionSpec(
                block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
            ),
            sliding_window=16,
        ),
    )
    r0 = create_requests(num_requests=1, num_tokens=256, max_tokens=2, req_ids=["r0"])[
        0
    ]
    r_wait = create_requests(
        num_requests=1, num_tokens=16, max_tokens=2, req_ids=["r_wait"]
    )[0]
    scheduler.add_request(r0)
    s0 = scheduler.schedule()  # r0 takes 128 tokens (8 blocks, free=4)
    end_s0 = {r0.request_id: r0.num_computed_tokens}
    assert s0.num_scheduled_tokens == {"r0": 128}
    # Add tiny waiting request that fits in free=4 blocks.
    scheduler.add_request(r_wait)
    # Step 1 while Step 0 is in flight: r0 needs 128 tokens (8 blocks > 4 free)
    # and defers, so r_wait must not jump ahead and steal the 4 free blocks.
    s1 = scheduler.schedule()
    end_s1 = {
        rid: scheduler.requests[rid].num_computed_tokens
        for rid in s1.num_scheduled_tokens
    }
    assert "r_wait" not in s1.num_scheduled_tokens
    scheduler.update_from_output(
        s0, _make_output(s0, scheduler=scheduler, step_end_tokens=end_s0)
    )
    if s1.total_num_scheduled_tokens > 0:
        scheduler.update_from_output(
            s1, _make_output(s1, scheduler=scheduler, step_end_tokens=end_s1)
        )
    _run_batch_queue_simulation(scheduler, max_iters=100)
    assert r0.is_finished() and r_wait.is_finished()
    assert r0.num_preemptions == 0


def test_spec_decode_rejection_preserves_47728_and_no_livelock() -> None:
    """Under async scheduling + speculative decoding with 100% draft rejection:
    1) Out-of-window blocks needed after rollback must NOT be freed early (#47728).
    2) Reclaimable accounting must subtract num_output_placeholders (no livelock)."""
    scheduler = create_scheduler(
        block_size=16,
        num_blocks=64,
        max_model_len=512,
        max_num_batched_tokens=128,
        async_scheduling=True,
        num_speculative_tokens=3,
        kv_cache_layer_config=SlidingWindowManager.layer_config(
            AttentionSpec(
                block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
            ),
            sliding_window=16,
        ),
    )
    req = create_requests(num_requests=1, num_tokens=64, max_tokens=6)[0]
    scheduler.add_request(req)
    stats = _run_batch_queue_simulation(scheduler, max_iters=150, reject_all_spec=True)
    assert req.is_finished()
    assert req.num_preemptions == 0
    assert stats["non_empty_steps"] >= 6


@pytest.mark.parametrize(
    ("pp_size", "dp_size", "expect_idle_step"),
    [
        (1, 1, True),
        (2, 1, True),
        (1, 2, False),
    ],
)
def test_pp_and_dp_idle_step_semantics(
    pp_size: int, dp_size: int, expect_idle_step: bool
) -> None:
    """Deferred empty step sets _idle_step when DP=1 (both PP=1 and PP=2) so
    batch_queue drains without spurious empty RPCs, and leaves _idle_step None
    when DP>1 so DP ranks remain in lockstep."""
    # 2 SWA (bs=16, sw=16) + 1 Full (bs=32), num_blocks=29 (28 usable = planner min:
    # 2 * (cdiv(15+128,16)+1) + 8 = 20 + 8 = 28):
    # Chunk 0 (128 toks) uses 16 SWA + 4 Full = 20 blocks (free=8, reclaimable=14).
    # Chunk 1 (128 toks) needs 20 blocks (deficit=12 <= 14 reclaimable).
    _, _, scheduler = _build_gemma4_hybrid_scheduler(
        num_blocks=29,
        max_model_len=256,
        max_num_batched_tokens=128,
        async_scheduling=True,
        pipeline_parallel_size=pp_size,
        data_parallel_size=dp_size,
        num_swa_groups=2,
        swa_block_size=16,
        full_block_size=32,
        sliding_window=16,
    )
    req = create_requests(num_requests=1, num_tokens=254, max_tokens=2, block_size=16)[
        0
    ]
    scheduler.add_request(req)
    s0 = scheduler.schedule()
    end0 = {req.request_id: req.num_computed_tokens}
    assert s0.num_scheduled_tokens == {req.request_id: 128}
    s1 = scheduler.schedule()
    end1 = {req.request_id: req.num_computed_tokens}
    if s1.total_num_scheduled_tokens == 0:
        if expect_idle_step:
            assert scheduler._idle_step is s1
            assert not scheduler.should_schedule()
        else:
            assert scheduler._idle_step is None
            assert scheduler.should_schedule()
    scheduler.update_from_output(
        s0, _make_output(s0, scheduler=scheduler, step_end_tokens=end0)
    )
    if s1.total_num_scheduled_tokens > 0:
        scheduler.update_from_output(
            s1, _make_output(s1, scheduler=scheduler, step_end_tokens=end1)
        )
    assert scheduler._idle_step is None
    _run_batch_queue_simulation(scheduler, max_iters=100)
    assert req.is_finished()
    assert req.num_preemptions == 0


def test_atomic_multimodal_disable_chunked_mm_input() -> None:
    """With disable_chunked_mm_input=True, an MM item spanning the remaining
    free-block budget must never be split across chunks."""
    _, _, scheduler = _build_gemma4_hybrid_scheduler(
        num_blocks=29,
        max_model_len=256,
        max_num_batched_tokens=128,
        async_scheduling=True,
        disable_chunked_mm_input=True,
        num_swa_groups=2,
        swa_block_size=16,
        full_block_size=32,
        sliding_window=16,
    )
    # Prompt=256 tokens; MM item covers tokens [128, 224) (length 96).
    # Step 0 schedules [0, 128) (20 blocks, free=8).
    # Step 1 starts at offset 128 (inside MM item [128, 224)):
    # 8 free blocks fits at most ~32 tokens (< 96 MM length), so deferral
    # must not split the atomic MM item.
    mm_range = PlaceholderRange(offset=128, length=96)
    req = create_requests(
        num_requests=1,
        num_tokens=254,
        max_tokens=2,
        block_size=16,
        mm_hashes_list=[["img0"]],
        mm_positions=[[mm_range]],
    )[0]
    scheduler.add_request(req)
    s0 = scheduler.schedule()
    end0 = {req.request_id: req.num_computed_tokens}
    assert s0.num_scheduled_tokens[req.request_id] == 128

    s1 = scheduler.schedule()
    end1 = {req.request_id: req.num_computed_tokens}
    # Must NOT partially schedule [128, 128+k) for 0 < k < 96!
    sched_s1 = s1.num_scheduled_tokens.get(req.request_id, 0)
    assert sched_s1 == 0 or sched_s1 >= 96, (
        f"Atomic MM item was split! Scheduled {sched_s1} tokens inside [128, 224)."
    )
    assert req.num_preemptions == 0
    scheduler.update_from_output(
        s0, _make_output(s0, scheduler=scheduler, step_end_tokens=end0)
    )
    if sched_s1 > 0:
        scheduler.update_from_output(
            s1, _make_output(s1, scheduler=scheduler, step_end_tokens=end1)
        )
    _run_batch_queue_simulation(scheduler, max_iters=100)
    assert req.is_finished()
    assert req.num_preemptions == 0


def test_full_memory_preserves_async_pipeline_depth() -> None:
    """When KV blocks are abundant, async scheduling must sustain full
    batch_queue depth=2 with ZERO deferrals (empty_steps == 0)."""
    _, _, scheduler = _build_gemma4_hybrid_scheduler(
        num_blocks=35000,
        max_model_len=262144,
        max_num_batched_tokens=32768,
        async_scheduling=True,
    )
    req = create_requests(
        num_requests=1, num_tokens=262140, max_tokens=4, block_size=16
    )[0]
    scheduler.add_request(req)
    stats = _run_batch_queue_simulation(scheduler, max_iters=200)
    assert req.is_finished()
    assert req.num_preemptions == 0
    assert stats["max_active_depth"] == 2
    assert stats["deferral_empty_steps"] == 0
