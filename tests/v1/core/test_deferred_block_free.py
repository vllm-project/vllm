# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for deferred block freeing under async scheduling.

With async scheduling, a finished/preempted request's blocks may still be
written by a speculatively over-scheduled in-flight GPU step (mamba/GDN
layers rewrite the whole state block every step). If such a block is
reallocated to a request arriving via PD disaggregation, the NIC/RDMA write
of the received state races with the in-flight stale write. The scheduler
closes the race by deferring the return of blocks to the block pool until
the newest scheduled step's output has been processed.
"""

import os
import time
from collections import deque
from unittest.mock import MagicMock, PropertyMock, patch

import pytest

from tests.v1.kv_connector.unit.utils import occupy_free_blocks
from vllm.config import MultiModalConfig, VllmConfig
from vllm.multimodal.inputs import PlaceholderRange
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.metrics.stats import PrefixCacheStats
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus

from .utils import (
    create_requests,
    create_scheduler,
    mamba_layer,
    mock_kv,
    new_mamba_spec,
)

pytestmark = pytest.mark.cpu_test

# Allow overriding the model with a local path for offline environments.
MODEL = os.environ.get("VLLM_TEST_DEFER_FREE_MODEL", "facebook/opt-125m")
STOP_TOKEN_ID = 42
NUM_PROMPT_TOKENS = 33  # 3 blocks with block_size=16


def _make_model_runner_output(
    scheduler_output: SchedulerOutput,
    token_id: int = 0,
) -> ModelRunnerOutput:
    req_ids = list(scheduler_output.num_scheduled_tokens.keys())
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[[token_id] for _ in req_ids],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def _create_deferring_scheduler(
    scheduling_policy="fcfs", *, enable_prefix_caching=False
):
    """Async scheduler with deferred block freeing forced on.

    The production gate additionally requires a PD KV-consumer connector;
    the mechanism itself is independent of it.
    """
    scheduler = create_scheduler(
        model=MODEL,
        async_scheduling=True,
        scheduling_policy=scheduling_policy,
        enable_prefix_caching=enable_prefix_caching,
    )
    scheduler.defer_block_free = True
    return scheduler


def _setup_request_with_inflight_step(scheduler, max_tokens: int = 5):
    """Schedule a request's prefill (step 1) and one speculatively
    over-scheduled decode (step 2), mimicking async scheduling depth 1.

    Returns (request, out0, out1).
    """
    request = create_requests(
        num_requests=1,
        num_tokens=NUM_PROMPT_TOKENS,
        max_tokens=max_tokens,
        stop_token_ids=[STOP_TOKEN_ID],
    )[0]
    scheduler.add_request(request)
    out0 = scheduler.schedule()
    assert out0.num_scheduled_tokens[request.request_id] == NUM_PROMPT_TOKENS
    out1 = scheduler.schedule()
    assert out1.num_scheduled_tokens[request.request_id] == 1
    return request, out0, out1


def _fail_one_allocation(scheduler, call_number: int):
    real_allocate = scheduler.kv_cache_manager.allocate_slots
    calls = 0

    def allocate(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == call_number:
            return None
        return real_allocate(*args, **kwargs)

    return patch.object(
        scheduler.kv_cache_manager,
        "allocate_slots",
        side_effect=allocate,
    )


def test_gate_enabled_for_async_consumer():
    # Overlapping batches + consumer-side connector enables the gate. Async
    # scheduling (which would give >1 concurrent batches) is force-disabled on
    # CPU, where this test runs, and PP can't be built without GPUs, so force
    # max_concurrent_batches to exercise the enabled path on any platform.
    with patch.object(
        VllmConfig,
        "max_concurrent_batches",
        new_callable=PropertyMock,
        return_value=2,
    ):
        scheduler = create_scheduler(
            model=MODEL,
            async_scheduling=True,
            use_kv_connector=mock_kv(matched_tokens=0, is_async=False),
        )
    assert scheduler.defer_block_free


def test_gate_disabled_without_connector():
    # Async scheduling alone (no PD connector): the gate must stay off
    # and freeing must remain immediate.
    scheduler = create_scheduler(model=MODEL, async_scheduling=True)
    assert not scheduler.defer_block_free

    manager = scheduler.kv_cache_manager
    num_free_initially = manager.get_num_free_blocks()

    request, out0, out1 = _setup_request_with_inflight_step(scheduler)
    assert manager.get_num_free_blocks() < num_free_initially

    # Request stops early while step 2 is in flight: blocks are freed
    # immediately because deferral is disabled.
    scheduler.update_from_output(
        out0, _make_model_runner_output(out0, token_id=STOP_TOKEN_ID)
    )
    assert request.is_finished()
    assert not scheduler.deferred_frees
    assert manager.get_num_free_blocks() == num_free_initially


@pytest.mark.parametrize("scheduling_policy", ["fcfs", "priority"])
def test_preemption_drains_recomputable_victim(scheduling_policy):
    # Model one in-flight batch on a PD consumer, including on CPU.
    with patch.object(
        VllmConfig,
        "max_concurrent_batches",
        new_callable=PropertyMock,
        return_value=2,
    ):
        scheduler = create_scheduler(
            model=MODEL,
            async_scheduling=True,
            scheduling_policy=scheduling_policy,
            block_size=64,
            num_blocks=5,
            use_kv_connector=mock_kv(matched_tokens=0, is_async=False),
            kv_role="kv_consumer",
        )
    scheduler.vllm_config.model_config.multimodal_config = MultiModalConfig(
        allow_missing_mm_embeddings=True
    )
    (text,) = create_requests(1, num_tokens=66, max_tokens=80, req_ids=["text"])
    scheduler.add_request(text)
    mm_requests = []
    for name, prompt_len in (("mm0", 60), ("mm1", 20)):
        (request,) = create_requests(
            1,
            num_tokens=prompt_len,
            req_ids=[name],
            mm_positions=[[PlaceholderRange(offset=0, length=8)]],
        )
        request.mm_features[0].data = None
        request.mm_features[0].is_metadata_only = True
        request.priority = 1
        scheduler.add_request(request)
        mm_requests.append(request)

    # External prompt KV is available for the original MM handoff only.
    def match_remote_kv(request, _computed_tokens):
        if request.has_encoder_inputs and not request.num_preemptions:
            return request.num_prompt_tokens - 1, False
        return 0, False

    assert scheduler.connector is not None
    with patch.object(
        scheduler.connector, "get_num_new_matched_tokens", side_effect=match_remote_kv
    ):
        pending = deque([scheduler.schedule()])
        stalled_steps = 0
        for _ in range(80):
            output = scheduler.schedule()
            if output.total_num_scheduled_tokens or output.scheduled_new_reqs:
                pending.append(output)
            if all(r.status == RequestStatus.RUNNING for r in mm_requests):
                stalled_steps += not any(
                    r.request_id in output.num_scheduled_tokens for r in mm_requests
                )
            if pending:
                prev = pending.popleft()
                scheduler.update_from_output(prev, _make_model_runner_output(prev))
            if all(r.is_finished() for r in mm_requests):
                break

    assert stalled_steps <= 2
    assert all(r.status == RequestStatus.FINISHED_LENGTH_CAPPED for r in mm_requests)
    assert all(r.num_preemptions == 0 for r in mm_requests)
    assert text.num_preemptions == 1


def test_finish_defers_free_until_inflight_step_done():
    scheduler = _create_deferring_scheduler(enable_prefix_caching=True)
    manager = scheduler.kv_cache_manager
    num_free_initially = manager.get_num_free_blocks()

    request, out0, out1 = _setup_request_with_inflight_step(scheduler)
    num_free_running = manager.get_num_free_blocks()
    assert num_free_running < num_free_initially

    # The request stops early (stop token) while the over-scheduled step 2
    # is still in flight: its blocks must NOT return to the pool yet.
    scheduler.update_from_output(
        out0, _make_model_runner_output(out0, token_id=STOP_TOKEN_ID)
    )
    assert request.is_finished()
    assert len(scheduler.deferred_frees) == 1
    assert manager.get_num_free_blocks() == num_free_running

    # Step 2's output is processed: every GPU write of step 2 has
    # completed, so the blocks can now be returned to the pool.
    scheduler.update_from_output(out1, _make_model_runner_output(out1))
    assert not scheduler.deferred_frees
    assert manager.get_num_free_blocks() == num_free_initially

    # Leave just one cached block. The deferred drain must evict the tail first.
    occupy_free_blocks(manager, num_free_initially - 1)
    (replay,) = create_requests(num_requests=1, num_tokens=NUM_PROMPT_TOKENS)
    assert (
        scheduler.kv_cache_manager.get_computed_blocks(replay)[1]
        == scheduler.block_size
    )


def test_finish_frees_immediately_when_no_inflight_step():
    scheduler = _create_deferring_scheduler()
    manager = scheduler.kv_cache_manager
    num_free_initially = manager.get_num_free_blocks()

    request = create_requests(
        num_requests=1,
        num_tokens=NUM_PROMPT_TOKENS,
        max_tokens=5,
        stop_token_ids=[STOP_TOKEN_ID],
    )[0]
    scheduler.add_request(request)
    out0 = scheduler.schedule()

    # Synchronous-like flow: out0 is the newest scheduled step and its
    # output is being processed, so no other step can still write the
    # blocks and the free happens immediately.
    scheduler.update_from_output(
        out0, _make_model_runner_output(out0, token_id=STOP_TOKEN_ID)
    )
    assert request.is_finished()
    assert not scheduler.deferred_frees
    assert manager.get_num_free_blocks() == num_free_initially


def test_abort_defers_free():
    scheduler = _create_deferring_scheduler()
    manager = scheduler.kv_cache_manager
    num_free_initially = manager.get_num_free_blocks()

    request, out0, out1 = _setup_request_with_inflight_step(scheduler)
    num_free_running = manager.get_num_free_blocks()

    # External abort arrives while steps 1 and 2 are both in flight.
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert len(scheduler.deferred_frees) == 1
    assert manager.get_num_free_blocks() == num_free_running

    # Step 1's output: step 2 is still in flight, keep holding the blocks.
    scheduler.update_from_output(out0, _make_model_runner_output(out0))
    assert len(scheduler.deferred_frees) == 1
    assert manager.get_num_free_blocks() == num_free_running

    # Step 2's output: now the blocks can be freed.
    scheduler.update_from_output(out1, _make_model_runner_output(out1))
    assert not scheduler.deferred_frees
    assert manager.get_num_free_blocks() == num_free_initially


def test_preempt_defers_free_and_clears_bookkeeping():
    scheduler = _create_deferring_scheduler()
    manager = scheduler.kv_cache_manager
    num_free_initially = manager.get_num_free_blocks()

    request, out0, out1 = _setup_request_with_inflight_step(scheduler)
    num_free_running = manager.get_num_free_blocks()

    # Preempt the request while steps are in flight (mirrors the
    # preemption path inside schedule()).
    scheduler.running.remove(request)
    scheduler._preempt_request(request, time.monotonic())
    assert request.status == RequestStatus.PREEMPTED

    # Blocks are withheld from the pool, but the manager bookkeeping is
    # cleared immediately so the request can be rescheduled safely.
    assert len(scheduler.deferred_frees) == 1
    assert manager.get_num_free_blocks() == num_free_running
    assert not any(scheduler.kv_cache_manager.get_block_ids(request.request_id))

    # Outputs of both in-flight steps are processed: blocks return to the
    # pool only after the newest one.
    scheduler.update_from_output(out0, _make_model_runner_output(out0))
    assert len(scheduler.deferred_frees) == 1
    scheduler.update_from_output(out1, _make_model_runner_output(out1))
    assert not scheduler.deferred_frees
    assert manager.get_num_free_blocks() == num_free_initially


@pytest.mark.parametrize(
    ("policy", "failed_call"),
    [
        ("fcfs", 1),
        ("priority", 2),
    ],
)
def test_allocation_retry_waits_for_fence_then_succeeds(policy, failed_call):
    scheduler = _create_deferring_scheduler(policy)
    requests = create_requests(
        num_requests=3,
        num_tokens=NUM_PROMPT_TOKENS,
        max_tokens=10,
        stop_token_ids=[STOP_TOKEN_ID],
    )
    for request in requests:
        scheduler.add_request(request)
    out0 = scheduler.schedule()
    out1 = scheduler.schedule()

    worst, trigger, tail = requests
    worst.priority, trigger.priority, tail.priority = 9, 0, 1

    with _fail_one_allocation(scheduler, failed_call) as allocate:
        blocked = scheduler.schedule()
    assert allocate.call_count == failed_call
    assert not blocked.preempted_req_ids
    retry_trigger = requests[failed_call - 1]
    assert retry_trigger.request_id not in blocked.num_scheduled_tokens

    for output in (out0, out1, blocked):
        if output.total_num_scheduled_tokens:
            scheduler.update_from_output(
                output,
                _make_model_runner_output(output),
            )

    expected_victim = worst if policy == "priority" else tail
    with _fail_one_allocation(scheduler, failed_call) as allocate:
        resumed = scheduler.schedule()

    assert allocate.call_count > failed_call
    assert expected_victim.request_id in resumed.preempted_req_ids
    assert retry_trigger.request_id in resumed.num_scheduled_tokens
    if policy == "priority":
        assert tail.request_id in resumed.num_scheduled_tokens


def test_multiple_deferred_frees_drain_in_order():
    scheduler = _create_deferring_scheduler()
    manager = scheduler.kv_cache_manager
    num_free_initially = manager.get_num_free_blocks()

    requests = create_requests(
        num_requests=2,
        num_tokens=NUM_PROMPT_TOKENS,
        max_tokens=5,
        stop_token_ids=[STOP_TOKEN_ID],
    )
    for request in requests:
        scheduler.add_request(request)
    out0 = scheduler.schedule()
    out1 = scheduler.schedule()

    # Both requests stop early at step 1's output while step 2 is in
    # flight: two deferred entries with the same fence.
    scheduler.update_from_output(
        out0, _make_model_runner_output(out0, token_id=STOP_TOKEN_ID)
    )
    assert len(scheduler.deferred_frees) == 2
    assert manager.get_num_free_blocks() < num_free_initially

    scheduler.update_from_output(out1, _make_model_runner_output(out1))
    assert not scheduler.deferred_frees
    assert manager.get_num_free_blocks() == num_free_initially


def test_fence_held_across_multiple_inflight_steps():
    """Pipeline-parallel / deep async: with several steps scheduled ahead,
    a freed request's blocks must stay held until the *newest* in-flight
    step's output is processed, not the first.

    Depth-1 tests only check a single intervening update; with PP the
    scheduler can dispatch up to pp_size steps ahead, so the fence must
    survive multiple intervening update_from_output calls.
    """
    scheduler = _create_deferring_scheduler()
    manager = scheduler.kv_cache_manager
    num_free_initially = manager.get_num_free_blocks()

    request = create_requests(
        num_requests=1,
        num_tokens=NUM_PROMPT_TOKENS,
        max_tokens=10,
    )[0]
    scheduler.add_request(request)

    # Schedule three steps ahead without processing any output: a prefill
    # plus two speculatively over-scheduled decodes, all in flight at once.
    outs = [scheduler.schedule() for _ in range(3)]
    assert outs[0].num_scheduled_tokens[request.request_id] == NUM_PROMPT_TOKENS
    assert outs[1].num_scheduled_tokens[request.request_id] == 1
    assert outs[2].num_scheduled_tokens[request.request_id] == 1
    assert scheduler.sched_step_seq == 3
    num_free_running = manager.get_num_free_blocks()
    assert num_free_running < num_free_initially

    # Abort while all three steps are in flight: the fence is the newest
    # scheduled step (3), since any of them may still write the blocks.
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert len(scheduler.deferred_frees) == 1
    assert scheduler.deferred_frees[0][0] == 3
    assert manager.get_num_free_blocks() == num_free_running

    # Draining the two earlier in-flight steps must NOT release the blocks:
    # their outputs don't fence the still-pending newest write.
    for out in (outs[0], outs[1]):
        scheduler.update_from_output(out, _make_model_runner_output(out))
        assert len(scheduler.deferred_frees) == 1
        assert manager.get_num_free_blocks() == num_free_running

    # Only once the newest scheduled step's output is processed do the
    # blocks return to the pool.
    scheduler.update_from_output(outs[2], _make_model_runner_output(outs[2]))
    assert not scheduler.deferred_frees
    assert manager.get_num_free_blocks() == num_free_initially


def test_max_tokens_finish_frees_immediately_with_other_inflight():
    """A request finishing by reaching max_tokens is never over-scheduled past
    its final-token step, so no in-flight step writes its blocks: it is freed
    immediately even while another request's step is still in flight.
    """
    scheduler = _create_deferring_scheduler()
    manager = scheduler.kv_cache_manager

    # Short request finishes at max_tokens=1; long request keeps running.
    short = create_requests(
        num_requests=1, num_tokens=NUM_PROMPT_TOKENS, max_tokens=1, req_ids=["short"]
    )[0]
    long = create_requests(
        num_requests=1, num_tokens=NUM_PROMPT_TOKENS, max_tokens=100, req_ids=["long"]
    )[0]
    scheduler.add_request(short)
    scheduler.add_request(long)

    out0 = scheduler.schedule()  # prefill both
    out1 = scheduler.schedule()  # short is skipped (at max_tokens); long decodes
    assert "short" not in out1.num_scheduled_tokens
    assert "long" in out1.num_scheduled_tokens

    free_before = manager.get_num_free_blocks()
    # Process step 0: `short` reaches max_tokens and finishes while step 1
    # (which scheduled `long`, not `short`) is still in flight.
    scheduler.update_from_output(out0, _make_model_runner_output(out0))

    assert short.is_finished()
    # A step IS globally in flight (the old global fence would have deferred),
    # but the per-request gate frees `short` immediately since nothing writes
    # its blocks anymore.
    assert scheduler.sched_step_seq > scheduler.processed_step_seq
    assert not scheduler.deferred_frees
    assert manager.get_num_free_blocks() > free_before  # short's blocks returned


def test_abort_mid_prefill_defers_free():
    """Intermediate prefill chunks don't allocate output placeholders, so the
    deferral must key off is_prefill_chunk: aborting a request whose prefill
    chunk is still in flight must withhold its blocks.
    """
    scheduler = create_scheduler(
        model=MODEL, async_scheduling=True, max_num_batched_tokens=16
    )
    scheduler.defer_block_free = True
    manager = scheduler.kv_cache_manager
    num_free_initially = manager.get_num_free_blocks()

    request = create_requests(
        num_requests=1, num_tokens=NUM_PROMPT_TOKENS, max_tokens=5
    )[0]
    scheduler.add_request(request)

    out0 = scheduler.schedule()
    # Partial prefill: a chunk is in flight, with no output placeholders yet.
    assert out0.num_scheduled_tokens[request.request_id] == 16
    assert request.num_output_placeholders == 0
    assert request.is_prefill_chunk
    num_free_running = manager.get_num_free_blocks()
    assert num_free_running < num_free_initially

    # Abort while the prefill chunk is in flight: blocks must be withheld
    # (keyed off is_prefill_chunk, since there are no placeholders).
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert len(scheduler.deferred_frees) == 1
    assert manager.get_num_free_blocks() == num_free_running

    # Once the in-flight prefill step's output is processed, blocks return.
    scheduler.update_from_output(out0, _make_model_runner_output(out0))
    assert not scheduler.deferred_frees
    assert manager.get_num_free_blocks() == num_free_initially


def test_non_async_abort_defers_via_last_sched_seq():
    """Without async (e.g. PP filling the pipeline) there are no placeholders
    and a full prefill isn't a partial chunk, yet an abort with a step in flight
    must defer. Only the last-scheduled-step fence catches this.

    PP=2 can't be built on a single-GPU host, so force the flag and exercise the
    mechanism; the gate itself is covered by test_gate_enabled_for_async_consumer.
    """
    scheduler = create_scheduler(model=MODEL, async_scheduling=False)
    scheduler.defer_block_free = True
    manager = scheduler.kv_cache_manager
    num_free_initially = manager.get_num_free_blocks()

    request = create_requests(
        num_requests=1, num_tokens=NUM_PROMPT_TOKENS, max_tokens=5
    )[0]
    scheduler.add_request(request)

    out0 = scheduler.schedule()
    # Neither async-only signal marks this request as in flight.
    assert request.num_output_placeholders == 0
    assert not request.is_prefill_chunk
    # Only the last-scheduled-step fence does.
    assert request.last_sched_seq > scheduler.processed_step_seq
    num_free_running = manager.get_num_free_blocks()
    assert num_free_running < num_free_initially

    # Abort while out0 is in flight: blocks must be withheld.
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert len(scheduler.deferred_frees) == 1
    assert manager.get_num_free_blocks() == num_free_running

    scheduler.update_from_output(out0, _make_model_runner_output(out0))
    assert not scheduler.deferred_frees
    assert manager.get_num_free_blocks() == num_free_initially


def test_cow_retentions_deferred_until_copy_step_processed():
    """The endpoints of a queued KV block copy must stay out of the free
    pool until the step that runs the copy has been processed. Freed
    earlier, an endpoint can be reallocated (e.g. as a PD KV-load
    destination) and overwritten by a transfer that is not ordered against
    the copy still pending in the in-flight step.
    """
    scheduler = create_scheduler(
        model=MODEL,
        async_scheduling=True,
        enable_prefix_caching=True,
        num_blocks=5,  # Null block, two copy endpoints and two running blocks.
        block_size=16,
        hash_block_size=8,
        mamba_layer_config=mamba_layer(
            new_mamba_spec(block_size=16),
            enable_prefix_caching=True,
            num_speculative_blocks=0,
        ),
    )
    scheduler.defer_block_free = True
    manager = scheduler.kv_cache_manager

    # Continuing past a cached half-block queues a copy of the Mamba state.
    # Free the owner so only the copy keeps its endpoints alive.
    owner = create_requests(1, num_tokens=9, block_size=8, req_ids=["owner"])[0]
    assert manager.allocate_slots(owner, 8) is not None
    (src,) = manager.get_block_ids(owner.request_id)[1]
    owner.num_computed_tokens = 8
    assert manager.allocate_slots(owner, 1) is not None
    dst = manager.get_cached_block_id(owner.block_hashes[0], 1)
    assert dst is not None and dst != src
    manager.free(owner)

    request, late_request = create_requests(
        2, num_tokens=4, block_size=8, req_ids=["running", "late"]
    )
    scheduler.add_request(request)
    out0 = scheduler.schedule()
    assert out0.kv_cache_block_copies == [
        KVCacheBlockCopy(src_block_id=src, dst_block_id=dst)
    ]

    assert manager.get_num_free_blocks() == 0
    scheduler.add_request(late_request)

    # Step 2 is scheduled while step 1 (which runs the copy) is still in
    # flight: the retentions are released against the copy's fence, so the
    # endpoints must not reach the free pool -- the late request must not be
    # scheduled onto them.
    out1 = scheduler.schedule()
    assert manager.get_block_ref_count(src) == 1
    assert manager.get_block_ref_count(dst) == 1
    assert scheduler.deferred_frees
    assert not out1.scheduled_new_reqs

    # Step 1's output is processed: the copy has run, endpoints return to
    # the pool and the late request can be scheduled onto them safely.
    scheduler.update_from_output(out0, _make_model_runner_output(out0))
    assert manager.get_block_ref_count(src) == 0
    assert manager.get_block_ref_count(dst) == 0
    assert not scheduler.deferred_frees
    out2 = scheduler.schedule()
    (admitted,) = out2.scheduled_new_reqs
    assert admitted.req_id == "late"
    assert {bid for group in admitted.block_ids for bid in group} == {src, dst}


def _setup_async_load(defer_async_loads: bool):
    """Schedule a running request's prefill and one in-flight decode, then
    admit a request whose KV an async connector load fills.

    Returns (scheduler, importer, outputs, update_state_after_alloc mock).
    """
    scheduler = create_scheduler(
        model=MODEL,
        async_scheduling=True,
        use_kv_connector=mock_kv(matched_tokens=0, is_async=False),
    )
    scheduler.defer_block_free = True
    scheduler.defer_async_loads = defer_async_loads
    _, out0, out1 = _setup_request_with_inflight_step(scheduler)

    importer = create_requests(
        num_requests=1, num_tokens=NUM_PROMPT_TOKENS, max_tokens=5, req_ids=["imp"]
    )[0]
    scheduler.add_request(importer)
    connector = scheduler.connector
    assert connector is not None
    with (
        patch.object(
            connector,
            "get_num_new_matched_tokens",
            return_value=(2 * scheduler.block_size, True),
        ),
        patch.object(connector, "update_state_after_alloc") as registered,
    ):
        out2 = scheduler.schedule()
    assert importer.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    return scheduler, importer, [out0, out1, out2], registered


def test_deferred_async_load_registers_after_inflight_step():
    """HiSparse keeps reading a released page until the pool reuses it, and an
    async connector load isn't ordered against the in-flight step, so the load
    is registered only once that step is processed.
    """
    scheduler, importer, outputs, registered = _setup_async_load(defer_async_loads=True)
    out0, out1, _ = outputs
    registered.assert_not_called()

    connector = scheduler.connector
    with patch.object(connector, "update_state_after_alloc") as registered:
        scheduler.update_from_output(out0, _make_model_runner_output(out0))
        outputs.append(scheduler.schedule())
        registered.assert_not_called()

        scheduler.update_from_output(out1, _make_model_runner_output(out1))
        outputs.append(scheduler.schedule())
    registered.assert_called_once()
    assert registered.call_args.args[0] is importer


def test_deferred_async_load_records_hit_sources_when_started():
    """The connector attributes cache-hit tiers only once the load is
    registered, so a deferred load records its prefix cache stats then."""
    scheduler, importer, outputs, _ = _setup_async_load(defer_async_loads=True)
    out0, out1, _ = outputs
    connector = scheduler.connector
    scheduler.connector_prefix_cache_stats = PrefixCacheStats()
    sources = MagicMock()
    with (
        patch.object(connector, "update_state_after_alloc"),
        patch.object(
            connector, "get_external_cache_hit_sources", return_value=sources
        ) as hit_sources,
        patch.object(PrefixCacheStats, "record") as record,
    ):
        scheduler.update_from_output(out0, _make_model_runner_output(out0))
        scheduler.update_from_output(out1, _make_model_runner_output(out1))
    hit_sources.assert_called_once()
    assert hit_sources.call_args.args[0] is importer
    assert record.call_args.kwargs["hits_by_source"] is sources


def test_async_load_registers_immediately_without_deferral():
    scheduler, importer, _, registered = _setup_async_load(defer_async_loads=False)
    registered.assert_called_once()


def test_abort_deferred_async_load_frees_after_inflight_step():
    """No load was posted for a deferred request, so nothing will report it
    done; its blocks are freed once the step that may still read them is
    processed.
    """
    scheduler, importer, outputs, _ = _setup_async_load(defer_async_loads=True)
    manager = scheduler.kv_cache_manager
    num_free_held = manager.get_num_free_blocks()

    scheduler.finish_requests(importer.request_id, RequestStatus.FINISHED_ABORTED)
    assert importer.request_id not in scheduler.requests
    assert scheduler.deferred_frees
    assert manager.get_num_free_blocks() == num_free_held

    for output in outputs:
        scheduler.update_from_output(output, _make_model_runner_output(output))
    assert not scheduler.deferred_frees
    assert manager.get_num_free_blocks() > num_free_held


def test_reset_prefix_cache_with_inflight_deferred_frees():
    """Reset invalidates shared prefixes without reusing blocks still in flight."""
    scheduler = _create_deferring_scheduler(enable_prefix_caching=True)
    manager = scheduler.kv_cache_manager
    num_free_initially = manager.get_num_free_blocks()

    req1, req2 = create_requests(
        num_requests=2,
        num_tokens=NUM_PROMPT_TOKENS,
        same_prompt=True,
        stop_token_ids=[STOP_TOKEN_ID],
    )
    scheduler.add_request(req1)
    out0 = scheduler.schedule()
    scheduler.add_request(req2)
    out1 = scheduler.schedule()
    # The second request hits both full blocks of the 33-token prompt.
    assert out1.num_scheduled_tokens[req2.request_id] == 1
    scheduler.update_from_output(out0, _make_model_runner_output(out0))

    num_free_running = manager.get_num_free_blocks()
    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    assert not scheduler.running
    assert manager.get_num_free_blocks() == num_free_running

    (probe,) = create_requests(
        num_requests=1, num_tokens=NUM_PROMPT_TOKENS, same_prompt=True
    )
    assert manager.get_computed_blocks(probe)[1] == 0

    # Resume both requests before the old step completes.
    out2 = scheduler.schedule()
    assert set(out2.num_scheduled_tokens) == {req1.request_id, req2.request_id}
    scheduler.update_from_output(out1, _make_model_runner_output(out1))
    assert not scheduler.deferred_frees

    scheduler.update_from_output(
        out2, _make_model_runner_output(out2, token_id=STOP_TOKEN_ID)
    )
    assert not scheduler.has_unfinished_requests()
    assert manager.get_num_free_blocks() == num_free_initially


def test_reset_prefix_cache_without_preempt_deferred_frees():
    """Aborting the last live owner allows reset before the GPU step completes."""
    scheduler = _create_deferring_scheduler(enable_prefix_caching=True)
    manager = scheduler.kv_cache_manager
    num_free_initially = manager.get_num_free_blocks()

    request, out0, out1 = _setup_request_with_inflight_step(scheduler)
    scheduler.update_from_output(out0, _make_model_runner_output(out0))
    assert not scheduler.reset_prefix_cache()

    num_free_running = manager.get_num_free_blocks()
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert scheduler.reset_prefix_cache()
    assert manager.get_num_free_blocks() == num_free_running

    scheduler.update_from_output(out1, _make_model_runner_output(out1))
    assert manager.get_num_free_blocks() == num_free_initially
    assert all(
        info.block_hash is None
        for info in manager.iter_free_block_hashes(num_free_initially)
    )


def test_reset_prefix_cache_still_fails_with_remote_kv_and_deferred_frees():
    """Blocks held by a WAITING_FOR_REMOTE_KVS request must still block
    reset_prefix_cache(reset_running_requests=True) even when preempted
    running requests' blocks are in deferred_frees.
    """
    scheduler, importer, _, _ = _setup_async_load(defer_async_loads=False)
    assert importer.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    with pytest.raises(RuntimeError, match="Failed to reset KV cache"):
        scheduler.reset_prefix_cache(reset_running_requests=True)
    assert scheduler.deferred_frees
