# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import defaultdict, deque
from collections.abc import Callable
from unittest.mock import Mock

import pytest

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.core.sched.pp_utils import PPMicrobatchCap
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.structured_output import StructuredOutputGrammar
from vllm.v1.utils import ConstantList

from .utils import (
    EOS_TOKEN_ID,
    create_requests,
    create_scheduler,
    mamba_layer,
    mock_kv,
    new_mamba_spec,
)

pytestmark = pytest.mark.cpu_test


def _make_model_runner_output(
    scheduler_output: SchedulerOutput,
) -> ModelRunnerOutput:
    req_ids = list(scheduler_output.num_scheduled_tokens.keys())
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[[i] for i in range(len(req_ids))],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


@pytest.mark.parametrize("max_tokens", [1, 2, 3, 5])
def test_stop_by_max_tokens(max_tokens: int):
    scheduler = create_scheduler(async_scheduling=True)
    requests = create_requests(num_requests=2, max_tokens=max_tokens)
    req0, req1 = requests

    expected_total_num_scheduled_tokens = 0
    sched_outputs: deque[SchedulerOutput] = deque()
    scheduler.add_request(req0)
    sched_outputs.append(scheduler.schedule())
    expected_total_num_scheduled_tokens += req0.num_prompt_tokens + max_tokens - 1

    scheduler.add_request(req1)
    sched_outputs.append(scheduler.schedule())
    expected_total_num_scheduled_tokens += req1.num_prompt_tokens + max_tokens - 1

    total_num_scheduled_tokens = 0
    while sched_outputs:
        sched_output = sched_outputs.popleft()
        total_num_scheduled_tokens += sched_output.total_num_scheduled_tokens
        model_runner_output = _make_model_runner_output(sched_output)
        scheduler.update_from_output(sched_output, model_runner_output)

        sched_output = scheduler.schedule()
        if sched_output.num_scheduled_tokens:
            sched_outputs.append(sched_output)

    assert scheduler.get_num_unfinished_requests() == 0
    assert req0.num_output_tokens == max_tokens
    assert req1.num_output_tokens == max_tokens
    # Ensure we aren't scheduling more tokens than necessary.
    assert total_num_scheduled_tokens == expected_total_num_scheduled_tokens


def test_no_spec_decode_padding_up_to_max_model_len():
    """Uniform spec-decode padding must leave room for the sampled token.

    Padding a single-token decode up to exactly max_model_len makes the
    running-loop max_model_len cap negative on the next step (async
    scheduling schedules it before the output that would stop the request),
    and a negative num_scheduled_tokens crashes the model runner. The
    request is scheduled un-padded instead.

    Modelled on a disaggregated decode worker, where every request arrives
    with all but the last prompt token already computed.
    """
    max_model_len = 32
    num_spec = 1
    scheduler = create_scheduler(
        async_scheduling=True,
        max_model_len=max_model_len,
        num_speculative_tokens=num_spec,
        speculative_method="ngram_gpu",
    )

    # A running decode, so padding's "something already scheduled and no
    # prefill this step" precondition holds for the request below.
    (filler,) = create_requests(num_requests=1, num_tokens=4, req_ids=["filler"])
    scheduler.add_request(filler)
    sched_output = scheduler.schedule()
    scheduler.update_from_output(sched_output, _make_model_runner_output(sched_output))

    (request,) = create_requests(
        num_requests=1, num_tokens=max_model_len - num_spec, req_ids=["boundary"]
    )
    request.num_computed_tokens = request.num_tokens - 1
    scheduler.add_request(request)

    sched_output = scheduler.schedule()
    assert sched_output.num_scheduled_tokens["boundary"] == 1
    assert "boundary" not in sched_output.scheduled_spec_decode_tokens
    assert request.num_computed_tokens < max_model_len

    scheduler.update_from_output(sched_output, _make_model_runner_output(sched_output))
    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED


def test_abort():
    scheduler = create_scheduler(async_scheduling=True)
    requests = create_requests(num_requests=10, max_tokens=20)

    for req in requests:
        scheduler.add_request(req)

    sched_outputs: deque[SchedulerOutput] = deque()
    sched_outputs.append(scheduler.schedule())
    sched_outputs.append(scheduler.schedule())

    abort_order = [0, 8, 3, 1, 6, 4, 2, 5, 7, 9]
    abort_order_copy = abort_order.copy()

    def abort_request():
        if not abort_order:
            return
        req = requests[abort_order.pop(0)]
        scheduler.finish_requests(req.request_id, RequestStatus.FINISHED_ABORTED)

    while sched_outputs:
        # Abort a scheduled request.
        abort_request()
        sched_output = sched_outputs.popleft()
        model_runner_output = _make_model_runner_output(sched_output)
        scheduler.update_from_output(sched_output, model_runner_output)

        sched_output = scheduler.schedule()
        if sched_output.num_scheduled_tokens:
            sched_outputs.append(sched_output)

    for i, req in enumerate(requests):
        assert req.status == RequestStatus.FINISHED_ABORTED
        assert req.num_output_tokens == abort_order_copy.index(i)


def test_connector_metadata_precedes_async_placeholder_advance(monkeypatch):
    """Mirroring must see earlier unresolved outputs, excluding the current step."""
    scheduler = create_scheduler(
        async_scheduling=True,
        use_kv_connector=mock_kv(matched_tokens=0, is_async=False),
    )
    (request,) = create_requests(num_requests=1, num_tokens=4, max_tokens=4)
    scheduler.add_request(request)

    assert scheduler.connector is not None
    build_connector_meta = scheduler.connector.build_connector_meta
    observed_placeholders = []

    def record_placeholders(scheduler_output):
        observed_placeholders.append(request.num_output_placeholders)
        return build_connector_meta(scheduler_output)

    monkeypatch.setattr(
        scheduler.connector, "build_connector_meta", record_placeholders
    )
    scheduler.schedule()
    scheduler.schedule()

    assert observed_placeholders == [0, 1]


def test_prefix_caching_for_prefill_dedup():
    CHUNK_SIZE = 1000
    BLOCK_SIZE = 16
    num_prompt_tokens = 100
    scheduler = create_scheduler(
        async_scheduling=True,
        max_num_batched_tokens=CHUNK_SIZE,
        enable_prefix_caching=True,
        block_size=BLOCK_SIZE,
    )
    requests = create_requests(
        num_requests=5,
        num_tokens=num_prompt_tokens,
        max_tokens=3,
        same_prompt=True,
        block_size=BLOCK_SIZE,
    )

    # Two requests with the same prompt.
    req0 = requests.pop(0)
    req1 = requests.pop(0)
    scheduler.add_request(req0)
    scheduler.add_request(req1)

    sched_outputs: deque[SchedulerOutput] = deque()
    sched_output = scheduler.schedule()
    sched_outputs.append(sched_output)
    # Make sure prefix caching de-duplicates the prompts in the same step,
    # so all the blocks except the last are shared between the two requests.
    assert len(sched_output.num_scheduled_tokens) == 2
    assert sched_output.num_scheduled_tokens[req0.request_id] == num_prompt_tokens
    assert (
        sched_output.num_scheduled_tokens[req1.request_id]
        == num_prompt_tokens % BLOCK_SIZE
    )

    sched_outputs.append(scheduler.schedule())
    while sched_outputs:
        added_req = None
        if requests:
            added_req = requests.pop(0)
            scheduler.add_request(added_req)
        sched_output = sched_outputs.popleft()
        model_runner_output = _make_model_runner_output(sched_output)
        scheduler.update_from_output(sched_output, model_runner_output)
        sched_output = scheduler.schedule()
        if sched_output.num_scheduled_tokens:
            sched_outputs.append(sched_output)
            if added_req:
                assert (
                    sched_output.num_scheduled_tokens[added_req.request_id]
                    == num_prompt_tokens % BLOCK_SIZE
                )

    assert scheduler.get_num_unfinished_requests() == 0


def test_prefix_caching_for_multi_turn():
    CHUNK_SIZE = 1000
    BLOCK_SIZE = 16
    num_prompt_tokens = 100
    num_output_tokens = 200
    scheduler = create_scheduler(
        async_scheduling=True,
        max_num_batched_tokens=CHUNK_SIZE,
        enable_prefix_caching=True,
        block_size=BLOCK_SIZE,
    )
    requests = create_requests(
        num_requests=5,
        num_tokens=num_prompt_tokens,
        max_tokens=num_output_tokens,
        block_size=BLOCK_SIZE,
    )

    for req in requests:
        scheduler.add_request(req)
    sched_outputs: deque[SchedulerOutput] = deque()
    sched_outputs.append(scheduler.schedule())
    sched_outputs.append(scheduler.schedule())

    # Process the requests.
    while sched_outputs:
        sched_output = sched_outputs.popleft()
        model_runner_output = _make_model_runner_output(sched_output)
        scheduler.update_from_output(sched_output, model_runner_output)
        sched_output = scheduler.schedule()
        if sched_output.num_scheduled_tokens:
            sched_outputs.append(sched_output)
    assert scheduler.get_num_unfinished_requests() == 0

    # Create next-turn requests whose prompts are the full output of the
    # previous turn.
    next_turn_requests = create_requests(
        num_requests=5,
        num_tokens=num_prompt_tokens + num_output_tokens,
        max_tokens=num_output_tokens,
        block_size=BLOCK_SIZE,
    )
    for i, req in enumerate(next_turn_requests):
        prompt_token_ids = requests[i].prompt_token_ids
        assert prompt_token_ids is not None
        req.prompt_token_ids = prompt_token_ids + list(requests[i].output_token_ids)
        req._all_token_ids = req.prompt_token_ids.copy()
        req.all_token_ids = ConstantList(req._all_token_ids)
        req.block_hashes = []
        req.update_block_hashes()

    # Schedule the next-turn requests.
    for req in next_turn_requests:
        scheduler.add_request(req)
    sched_output = scheduler.schedule()
    sched_outputs.append(sched_output)

    # Make sure the next-turn requests get prefix cache hit by the previous
    # requests.
    for req in next_turn_requests:
        assert sched_output.num_scheduled_tokens[req.request_id] == (
            req.num_prompt_tokens % BLOCK_SIZE
        )


def test_abort_request_when_structured_output_fsm_cannot_advance():
    scheduler = object.__new__(AsyncScheduler)
    request = create_requests(num_requests=1, num_tokens=1)[0]
    request.structured_output_request = Mock()
    request.structured_output_request.grammar = Mock(spec=StructuredOutputGrammar)
    request.status = RequestStatus.RUNNING
    request.num_computed_tokens = request.num_tokens
    request.num_output_placeholders = 1

    scheduler.perf_metrics = None
    scheduler.spec_decode_metrics_level = "none"
    scheduler.prefill_hold = None
    scheduler.connector = None
    scheduler.ec_connector = None
    scheduler.structured_output_manager = Mock()
    scheduler.structured_output_manager.accept_tokens.return_value = False
    scheduler.requests = {request.request_id: request}
    scheduler.running = [request]
    scheduler.waiting = Mock()
    scheduler.kv_cache_manager = Mock()
    scheduler.kv_cache_manager.take_events.return_value = None
    scheduler.kv_cache_manager.estimate_cached_tokens.return_value = 0
    scheduler.kv_event_publisher = Mock()
    scheduler.finished_req_ids = set()
    scheduler.finished_req_ids_dict = None
    scheduler.grammar_compile_error_reqs = {}
    scheduler.encoder_cache_mismatch_reqs = set()
    scheduler.dropped_streaming_updates = []
    scheduler.vllm_config = Mock()
    scheduler.aux_output_connector = None
    scheduler.return_sampling_mask = False
    scheduler.recompute_kv_load_failures = False
    scheduler.defer_block_free = False
    scheduler.num_spec_tokens = 0
    scheduler.make_stats = Mock(return_value=None)  # type: ignore[method-assign]
    scheduler.max_model_len = 128

    def free_request(req, delay_free_blocks=False):
        scheduler.finished_req_ids.add(req.request_id)
        scheduler.requests.pop(req.request_id, None)
        return None, None

    scheduler._free_request = Mock(  # type: ignore[method-assign]
        side_effect=free_request
    )

    output = SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={request.request_id: 1},
        total_num_scheduled_tokens=1,
        scheduled_encoder_inputs={},
        scheduled_spec_decode_tokens={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )
    model_runner_output = ModelRunnerOutput(
        req_ids=[request.request_id],
        sampled_token_ids=[[123]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )

    scheduler.update_from_output(output, model_runner_output)

    assert request.resumable is False
    assert request.status == RequestStatus.FINISHED_ERROR
    assert request.request_id not in scheduler.requests
    assert not scheduler.running


class PipelinedEngine:
    """Drive a real AsyncScheduler like EngineCore.step_with_batch_queue:
    schedule until the batch queue is full, then process the oldest step's
    output. Async PP runs pp_size+1 concurrent batches, so up to pp_size
    steps are in flight at each schedule() call -- the window in which
    preemption must handle output that has not yet returned. (Single-GPU e2e
    tests can never create this window: at PP=1, exactly one step is in
    flight and it is processed before a preempted request can resume.)

    The model runner is emulated with the V2 runner's own bookkeeping, from
    only what the scheduler serializes to it: slots flushed on
    preempted_req_ids, resumed requests re-added from the NewRequestData
    snapshot, sampling when a step reaches the end of the runner's own view
    of the sequence. This makes preemption races observable: a stale token
    delivered after a resume is scheduled extends the scheduler's sequence
    but not the runner's.

    Every sample emits a globally unique token tagged with its sampled
    position, so tests can assert exact delivery.
    """

    def __init__(
        self,
        scheduler: AsyncScheduler,
        queue_size: int,
        accept_drafts: Callable[[int, str, int], int] | None = None,
    ):
        self.scheduler = scheduler
        self.queue_size = queue_size
        self.accept_drafts = accept_drafts
        # In-flight steps: (scheduler_output, new_reqs snapshot) in FIFO order.
        self.queue: deque[tuple[SchedulerOutput, list[tuple[str, int, int]]]] = deque()
        # Runner-side request state: req_id -> [seq_len, num_computed] as the
        # runner sees them (its own sampled tokens, not the scheduler's).
        self.runner_view: dict[str, list[int]] = {}
        # All tokens the fake runner ever sampled, per request, in order.
        self.emitted: dict[str, list[int]] = defaultdict(list)
        # Sequence position each (globally unique) token was sampled for.
        self.emitted_position: dict[int, int] = {}
        self.step_idx = 0
        self._next_token = 1000

    def _schedule(self) -> bool:
        scheduler_output = self.scheduler.schedule()
        self.step_idx += 1
        # Snapshot what NewRequestData serializes at schedule time (both new
        # and resumed requests for the V2 runner).
        new_reqs = [
            (r.req_id, len(r.prefill_token_ids), r.num_computed_tokens)
            for r in scheduler_output.scheduled_new_reqs
        ]
        # Enqueue empty steps too (the engine executes them), so the runner
        # still observes their preempted/finished request ids in step order.
        self.queue.appendleft((scheduler_output, new_reqs))
        return True

    def _process_oldest_step(self) -> None:
        scheduler_output, new_reqs = self.queue.pop()
        # Worker-side state updates, in step order: flush preempted/finished
        # slots, then (re-)add new/resumed requests.
        for req_id in scheduler_output.preempted_req_ids or ():
            self.runner_view.pop(req_id, None)
        for req_id in scheduler_output.finished_req_ids or ():
            self.runner_view.pop(req_id, None)
        for req_id, seq_len, num_computed in new_reqs:
            self.runner_view[req_id] = [seq_len, num_computed]

        req_ids = list(scheduler_output.num_scheduled_tokens.keys())
        sampled_token_ids: list[list[int]] = []
        for req_id in req_ids:
            num_scheduled = scheduler_output.num_scheduled_tokens[req_id]
            view = self.runner_view.get(req_id)
            if view is None:
                # Slot already flushed (request finished/aborted mid-flight).
                sampled_token_ids.append([])
                continue
            seq_len, num_computed = view
            end = num_computed + num_scheduled
            if end < seq_len:
                # Partial prefill by the runner's own bookkeeping: no sample.
                view[1] = end
                sampled_token_ids.append([])
                continue
            drafts = scheduler_output.scheduled_spec_decode_tokens.get(req_id, ())
            num_accepted = (
                min(self.accept_drafts(self.step_idx, req_id, len(drafts)), len(drafts))
                if drafts and self.accept_drafts
                else 0
            )
            num_rejected = len(drafts) - num_accepted
            tokens = list(range(self._next_token, self._next_token + 1 + num_accepted))
            self._next_token += 1 + num_accepted
            self.emitted[req_id].extend(tokens)
            sampled_token_ids.append(tokens)
            # Rejected drafts roll back computed; the sampled tokens extend
            # the runner's sequence.
            view[1] = end - num_rejected
            view[0] = view[1] + 1
            for offset, token in enumerate(tokens):
                self.emitted_position[token] = view[0] - len(tokens) + offset
        model_runner_output = ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=sampled_token_ids,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )
        self.scheduler.update_from_output(scheduler_output, model_runner_output)

    def run(
        self,
        max_steps: int = 2000,
        before_step: Callable[[int, "PipelinedEngine"], None] | None = None,
    ) -> None:
        for i in range(max_steps):
            if not self.scheduler.has_requests() and not self.queue:
                return
            if before_step is not None:
                before_step(i, self)
            scheduled = (
                self.scheduler.has_requests()
                and len(self.queue) < self.queue_size
                and self._schedule()
            )
            if scheduled and len(self.queue) < self.queue_size:
                # Queue not yet full: the engine returns without blocking.
                continue
            if self.queue:
                self._process_oldest_step()
        raise AssertionError("engine loop did not converge")


def _create_async_pp_scheduler(
    num_spec: int, pp_size: int = 3, num_blocks: int = 5, **kwargs
) -> AsyncScheduler:
    scheduler = create_scheduler(
        async_scheduling=True,
        num_speculative_tokens=num_spec or None,
        speculative_method="ngram_gpu" if num_spec else None,
        num_blocks=num_blocks,
        block_size=16,
        max_num_batched_tokens=512,
        **kwargs,
    )
    assert isinstance(scheduler, AsyncScheduler)
    # Emulate PP at the scheduler level; constructing with
    # pipeline_parallel_size>1 requires that many visible GPUs. Drive with
    # queue_size=pp_size+1 (V2 async PP runs pp_size+1 concurrent batches).
    scheduler.decode_stagger = pp_size
    scheduler.use_pp = scheduler.skip_idle_steps = pp_size > 1
    scheduler.pp_microbatch_cap = PPMicrobatchCap.create(scheduler, pp_size)
    return scheduler


def _pp_cap(scheduler: AsyncScheduler, min_tokens: int) -> PPMicrobatchCap:
    cap = scheduler.pp_microbatch_cap
    assert cap is not None
    cap.min_tokens = min_tokens
    return cap


def _assert_ordered_subset(delivered: list[int], emitted: list[int]) -> None:
    """Delivered tokens must be an order-preserving subset of the emitted
    tokens with no duplicates (tokens are globally unique)."""
    it = iter(emitted)
    for token in delivered:
        assert token in it, f"token {token} delivered out of order or twice"


def _assert_positions_consistent(req, engine: PipelinedEngine) -> None:
    """The i-th delivered output token must be one the runner sampled for
    exactly sequence position prompt_len + i: catches a preempted request's
    stale output landing on a position the resumed request resampled (or
    vice versa), which token-stream equality alone cannot see."""
    for i, token in enumerate(req.output_token_ids):
        expected = req.num_prompt_tokens + i
        actual = engine.emitted_position[token]
        assert actual == expected, (
            f"output {i} of {req.request_id}: token sampled for position "
            f"{actual}, delivered as position {expected}"
        )


@pytest.mark.parametrize("max_tokens", [1, 2, 5])
@pytest.mark.parametrize("queue_size", [2, 3, 4])
@pytest.mark.parametrize("num_spec", [0, 3])
def test_no_steps_past_max_tokens_with_deep_batch_queue(
    num_spec: int, queue_size: int, max_tokens: int
):
    """No step is scheduled past max_tokens with several steps in flight, even
    when every draft is rejected."""
    scheduler = _create_async_pp_scheduler(num_spec, pp_size=1, num_blocks=10)
    (request,) = create_requests(num_requests=1, max_tokens=max_tokens)
    scheduler.add_request(request)

    num_steps = 0
    schedule = scheduler.schedule

    def counting_schedule(*args, **kwargs) -> SchedulerOutput:
        nonlocal num_steps
        output = schedule(*args, **kwargs)
        num_steps += request.request_id in output.num_scheduled_tokens
        return output

    scheduler.schedule = counting_schedule  # type: ignore[method-assign]
    # The fake runner rejects every draft (no accept_drafts).
    PipelinedEngine(scheduler, queue_size=queue_size).run()

    assert request.num_output_tokens == max_tokens
    assert request.num_output_placeholder_steps == 0
    # One prefill step, then one decode step per remaining output token.
    assert num_steps == max_tokens


@pytest.mark.parametrize("num_spec", [0, 3])
def test_kv_pressure_preemption_with_inflight_output(num_spec: int):
    """KV-pressure preemption of requests with in-flight async output.

    PP=3 + async scheduling (batch queue of 4), a block pool small enough
    that decodes contend and preempt mid-flight, and staggered arrivals so
    the batch queue actually pipelines. A preempted request's in-flight steps
    still return: their tokens must be delivered exactly once, their stale
    spec-rejection counts must not corrupt the rolled-back counters, and the
    resume must not resample a position that output later delivers.

    Regression for the num_output_placeholders underflow EngineCore crash:
    with the fix reverted, the num_spec=3 variant fails with exactly
    `assert request.num_output_placeholders >= 0` when a stale spec output
    returns after the preempted request was resumed and sampled.
    """
    max_tokens = 24
    scheduler = _create_async_pp_scheduler(num_spec)
    requests = create_requests(
        num_requests=8, num_tokens=8, max_tokens=max_tokens, ignore_eos=True
    )
    pending = list(requests)
    for _ in range(2):
        scheduler.add_request(pending.pop(0))

    # Observe that the scenario under test actually occurs.
    preempts_with_inflight_output = 0
    orig_preempt = scheduler._preempt_request

    def counting_preempt(request, timestamp, **kwargs):
        nonlocal preempts_with_inflight_output
        if request.num_in_flight_tokens > 0:
            preempts_with_inflight_output += 1
        return orig_preempt(request, timestamp, **kwargs)

    scheduler._preempt_request = counting_preempt  # type: ignore[method-assign]

    def add_requests(step: int, engine: PipelinedEngine):
        if pending:
            scheduler.add_request(pending.pop(0))

    engine = PipelinedEngine(
        scheduler,
        queue_size=4,
        # Deterministically vary spec acceptance so stale outputs carry
        # nonzero rejection counts.
        accept_drafts=lambda step, req_id, n: (step + int(req_id)) % (n + 1),
    )
    engine.run(before_step=add_requests)

    assert preempts_with_inflight_output > 0, (
        "test did not exercise preemption with in-flight output"
    )
    for req in requests:
        assert req.is_finished()
        assert req.num_output_tokens == max_tokens
        # Lossless: delivered tokens are exactly the sampled tokens, in order
        # (the excluded tail was emitted after the request finished).
        emitted = engine.emitted[req.request_id]
        assert list(req.output_token_ids) == emitted[:max_tokens]
        _assert_positions_consistent(req, engine)


@pytest.mark.parametrize("pp_size", [1, 3])
def test_reset_prefix_cache_with_inflight_output_under_kv_pressure(pp_size: int):
    """reset_prefix_cache(reset_running_requests=True) resumes requests in
    the same step it preempts them, so in-flight output must be dropped (the
    resume resamples those positions).

    pp_size=1: regression for the frame-based discard this fix replaces,
    which with spec decode drained one *token* count per output frame and
    over-discarded, corrupting the fresh frames after the resume.
    pp_size=3: back-to-back resets, so the second re-preempts requests whose
    dropped stale share is still in flight -- it must be recorded once (not
    accumulated) and stay dropped.
    """
    max_tokens = 24
    scheduler = _create_async_pp_scheduler(num_spec=3, pp_size=pp_size)
    requests = create_requests(
        num_requests=8, num_tokens=8, max_tokens=max_tokens, ignore_eos=True
    )
    pending = list(requests)
    for _ in range(2):
        scheduler.add_request(pending.pop(0))

    # Observe re-preemptions with an undrained stale share (the
    # double-count hazard).
    repreempts_with_stale = 0
    orig_preempt = scheduler._preempt_request

    def counting_preempt(request, timestamp, **kwargs):
        nonlocal repreempts_with_stale
        if getattr(request, "num_stale_output_tokens", 0) > 0:
            repreempts_with_stale += 1
        return orig_preempt(request, timestamp, **kwargs)

    scheduler._preempt_request = counting_preempt  # type: ignore[method-assign]

    resets = 0
    reset_steps = {6, 14} if pp_size == 1 else {6, 7, 18, 19}

    def before_step(step: int, engine: PipelinedEngine):
        nonlocal resets
        if pending:
            scheduler.add_request(pending.pop(0))
        if step in reset_steps and (engine.queue or scheduler.running):
            scheduler.reset_prefix_cache(reset_running_requests=True)
            resets += 1

    engine = PipelinedEngine(
        scheduler,
        queue_size=pp_size + 1,
        accept_drafts=lambda step, req_id, n: (step + int(req_id)) % (n + 1),
    )
    engine.run(before_step=before_step)

    assert resets > 0, "test did not exercise reset_prefix_cache"
    if pp_size > 1:
        # The re-preempt-while-stale-pending window needs pipeline depth.
        assert repreempts_with_stale > 0, (
            "test did not exercise re-preemption with an undrained stale share"
        )
    for req in requests:
        assert req.is_finished()
        assert req.num_output_tokens == max_tokens
        # Dropped tokens are never delivered; order must be preserved with
        # no duplicates.
        _assert_ordered_subset(
            list(req.output_token_ids), engine.emitted[req.request_id]
        )
        _assert_positions_consistent(req, engine)
        # All stale shares fully drained by the end.
        assert getattr(req, "num_stale_output_tokens", 0) == 0


def test_requires_kv_delivery_defaults_to_producer_role():
    # No connector: nothing is handed off, so keep the lossless deliver-stale
    # path on preemption.
    assert create_scheduler(async_scheduling=True).requires_kv_delivery is False
    # Only a producer hands KV off when a request completes.
    for role, expected in (
        ("kv_producer", True),
        ("kv_both", True),
        ("kv_consumer", False),
    ):
        scheduler = create_scheduler(
            async_scheduling=True, use_kv_connector=True, kv_role=role
        )
        assert scheduler.requires_kv_delivery is expected, role


@pytest.mark.parametrize(
    ("kv_role", "defer_free"),
    [
        ("kv_producer", False),
        ("kv_consumer", False),
        ("kv_consumer", True),
    ],
)
def test_kv_pressure_preempt_mid_handoff(kv_role: str, defer_free: bool):
    """P/D race: KV pressure hits while the output of a request's final
    prefill chunk -- the hand-off token that would finish it -- is in flight.

    When the victim's blocks free immediately, the request is preempted. On a
    producer, that output must be dropped so the request recomputes; delivering
    it would finish the request and hand off blocks the preemption already
    freed, so the consumer pulls garbage. A consumer hands nothing off, so it
    keeps the lossless deliver-stale path.

    A consumer with overlapping batches (async scheduling or PP) instead fences
    the victim's free behind its in-flight output, so the allocation retry
    stops instead of preempting; the request then finishes from that output
    once it lands. The gate depends on the platform (async scheduling is
    force-disabled on CPU), so force the flag to cover both paths everywhere.
    """
    is_producer = kv_role == "kv_producer"
    scheduler = create_scheduler(
        async_scheduling=True,
        use_kv_connector=True,
        kv_role=kv_role,
        num_blocks=5,
        block_size=16,
        max_num_batched_tokens=512,
    )
    assert scheduler.requires_kv_delivery is is_producer
    # The production gate requires overlapping batches, which async
    # scheduling only provides off-CPU.
    scheduler.defer_block_free = defer_free

    # 32-token prompts fill 2 blocks each, exhausting the usable pool, so the
    # next decode allocation targets the tail of the running queue (the
    # handoff request) while its prefill output is still in flight.
    decoder = create_requests(
        num_requests=1, num_tokens=32, max_tokens=8, req_ids=["decoder"]
    )[0]
    handoff = create_requests(
        num_requests=1, num_tokens=32, max_tokens=1, req_ids=["handoff"]
    )[0]
    scheduler.add_request(decoder)
    scheduler.add_request(handoff)
    sched_output = scheduler.schedule()
    assert handoff.status == RequestStatus.RUNNING
    assert handoff.num_output_placeholders == 1

    scheduler.schedule()
    if defer_free:
        # The victim's blocks are fenced behind its in-flight output, so
        # preempting it could not satisfy the allocation; the retry stops
        # instead of preempting.
        assert handoff.status == RequestStatus.RUNNING
        assert handoff.num_stale_output_tokens == 0
    else:
        # Blocks free immediately, so the handoff request is preempted.
        assert handoff.status == RequestStatus.PREEMPTED
        assert handoff.num_stale_output_tokens == handoff.num_prompt_tokens
        assert handoff.drop_stale_output is is_producer

    scheduler.update_from_output(sched_output, _make_model_runner_output(sched_output))

    assert handoff.num_stale_output_tokens == 0
    if is_producer:
        # Dropped: recomputed from the waiting queue, so the hand-off happens
        # against real KV.
        assert not handoff.is_finished()
        assert handoff.status == RequestStatus.PREEMPTED
        assert handoff.num_output_tokens == 0
        assert handoff.request_id in scheduler.requests
    else:
        assert handoff.is_finished()
        assert handoff.num_output_tokens == 1


def test_resumable_request_handoff():
    """New streaming input resumes with the correct context and stale results
    are ignored.
    """
    scheduler = create_scheduler(async_scheduling=True)
    engine = PipelinedEngine(scheduler, queue_size=3)
    engine._next_token = EOS_TOKEN_ID

    old_prompt_len = 10
    continuation_len = 12
    request_id = "resumable-race"

    request = create_requests(
        1, num_tokens=old_prompt_len, max_tokens=4, req_ids=[request_id]
    )[0]
    request.resumable = True
    continuation = create_requests(
        1, num_tokens=continuation_len, max_tokens=4, req_ids=[request_id]
    )[0]
    continuation.resumable = True

    scheduler.add_request(request)

    for _ in range(3):
        assert engine._schedule()

    engine._process_oldest_step()
    scheduler.add_request(continuation)
    assert engine._schedule()
    new_step, _ = engine.queue[0]
    assert new_step.scheduled_new_reqs[0].num_computed_tokens == old_prompt_len

    all_token_ids_before_stale = list(request.all_token_ids)
    for _ in range(2):
        engine._process_oldest_step()
    assert list(request.output_token_ids) == []
    assert list(request.all_token_ids) == all_token_ids_before_stale

    engine._process_oldest_step()
    assert len(request.output_token_ids) == 1


@pytest.mark.parametrize("max_tokens", [1, 4])
def test_should_schedule_skips_idle_steps(max_tokens: int):
    """PP: after an empty step that no request needs, no more are scheduled until
    a request arrives or that step completes. A request that will decode needs
    them, to advance the PP cadence."""
    scheduler = _create_async_pp_scheduler(num_spec=0, pp_size=4)
    (request,) = create_requests(
        num_requests=1, num_tokens=8, max_tokens=max_tokens, ignore_eos=True
    )
    scheduler.add_request(request)
    prefill = scheduler.schedule()
    assert prefill.num_scheduled_tokens[request.request_id] == 8
    assert scheduler.should_schedule()

    # Nothing is schedulable until the cadence elapses or the step returns.
    idle = scheduler.schedule()
    assert idle.total_num_scheduled_tokens == 0
    assert scheduler.should_schedule() == (max_tokens > 1)

    if max_tokens == 1:
        (other,) = create_requests(1, 8, max_tokens=1, req_ids=["other"])
        scheduler.add_request(other)
        assert scheduler.should_schedule()
        assert scheduler.schedule().num_scheduled_tokens == {"other": 8}
        assert not scheduler.schedule().total_num_scheduled_tokens
        assert not scheduler.should_schedule()
        scheduler.update_from_output(prefill, _make_model_runner_output(prefill))
        assert scheduler.should_schedule()


@pytest.mark.parametrize("pp_size", [3, 4])
@pytest.mark.parametrize("num_spec", [0, 3])
def test_mamba_state_saved_before_request_is_freed(num_spec: int, pp_size: int):
    """PP: earlier stages apply step T's sampled output at step T + pp_size. With
    speculative decoding, that saves the Mamba state at a block boundary to its
    cached block, so the request must not be freed before then. A batch slot must
    stay free meanwhile, to admit a new request."""
    scheduler = _create_async_pp_scheduler(
        num_spec=num_spec,
        pp_size=pp_size,
        num_blocks=50,
        enable_prefix_caching=True,
        mamba_layer_config=mamba_layer(
            new_mamba_spec(),
            enable_prefix_caching=True,
            num_speculative_blocks=num_spec,
        ),
    )
    (request,) = create_requests(1, 8, max_tokens=2, ignore_eos=True)
    scheduler.add_request(request)

    # Step like EngineCore.step_with_batch_queue: process the oldest output when
    # the queue is full or no step is worth scheduling.
    queue: deque[SchedulerOutput] = deque()
    step = last_decode = num_in_flight = 0
    while True:
        if len(queue) <= pp_size and scheduler.should_schedule():
            output = scheduler.schedule()
            step += 1
            queue.append(output)
            if request.request_id in output.finished_req_ids:
                break
            if output.num_scheduled_tokens:
                last_decode = step
        else:
            if queue[0].num_scheduled_tokens:
                num_in_flight = len(queue)
            output = queue.popleft()
            scheduler.update_from_output(output, _make_model_runner_output(output))

    assert request.num_output_tokens == 2
    # While waiting for the last decode's output.
    assert num_in_flight <= pp_size
    if num_spec:
        assert step >= last_decode + pp_size
    else:
        # Nothing to save: no empty steps.
        assert step < last_decode + pp_size


@pytest.mark.parametrize(
    "arrivals,expected",
    [
        ([[400]], [100, 75, 64]),  # 400-token backlog: split over the 4 stages
        ([[400, 400]], [200, 150, 113]),  # 800: larger chunks
        ([[400] * 8], [512]),  # backlog >= 4 x budget: full budget
        ([[40]], [40]),  # below the 64 floor: one step
        ([[40], [400]], [40, 100]),  # 1st's last chunk in flight adds nothing
    ],
)
def test_pp_microbatch_cap(arrivals: list[list[int]], expected: list[int]):
    """Each inner list is a group of prompts arriving before one schedule()."""
    scheduler = _create_async_pp_scheduler(num_spec=0, pp_size=4, num_blocks=1000)
    _pp_cap(scheduler, 64)
    steps = []
    for i, lens in enumerate(arrivals):
        for j, n in enumerate(lens):
            (request,) = create_requests(1, n, max_tokens=1, req_ids=[f"{i}-{j}"])
            scheduler.add_request(request)
        steps.append(scheduler.schedule().total_num_scheduled_tokens)
    while len(steps) < len(expected):
        steps.append(scheduler.schedule().total_num_scheduled_tokens)
    assert steps == expected


def test_pp_microbatch_cap_cached_backlog(monkeypatch: pytest.MonkeyPatch):
    """Waiting requests count their tokens not already computed, or else not
    cached (never below 0), each looked up in the prefix cache again only if its
    num_tokens changes or more of its prefix has been cached."""
    scheduler = _create_async_pp_scheduler(num_spec=0, pp_size=4, num_blocks=1000)
    cap = _pp_cap(scheduler, 16)
    ids = [f"r{i}" for i in range(6)]
    for request in create_requests(6, 400, max_tokens=1, req_ids=ids):
        scheduler.add_request(request)
    # r1's hit exceeds its tokens, as for a preempted request with cached output.
    hits = {"r0": 384, "r1": 1000, "r2": 384, "r3": 384, "r4": 384, "r5": 0}
    looked_up: list[str] = []

    def hit(request):
        looked_up.append(request.request_id)
        return hits[request.request_id]

    monkeypatch.setattr(scheduler.kv_cache_manager, "get_num_cached_tokens", hit)
    # 16 + 0 + 16 + 16 + 16 + 400 = 464 tokens -> ceil(464 / 4).
    assert cap.apply(512) == 116
    assert looked_up == ids

    # Hits are remembered while requests wait, until num_tokens changes.
    assert cap.apply(512) == 116
    assert looked_up == ids
    scheduler.requests["r2"].append_output_token_ids(0)
    cap.apply(512)
    assert looked_up == ids + ["r2"]

    # More of r3's prefix is cached since its lookup.
    kv_cache_manager = scheduler.kv_cache_manager
    extend = kv_cache_manager.extend_cached_prefix
    monkeypatch.setattr(
        kv_cache_manager,
        "extend_cached_prefix",
        lambda request, n: extend(request, n) + 16 * (request.request_id == "r3"),
    )
    cap.apply(512)
    assert looked_up == ids + ["r2", "r3"]

    # A KV connector load counts before its blocks are in the prefix cache.
    scheduler.requests["r5"].num_computed_tokens = 384
    # 16 + 0 + 17 + 16 + 16 + 16 = 81 tokens -> ceil(81 / 4).
    assert cap.apply(512) == 21

    # Computed tokens win over a larger prefix hit: the scheduler resumes from
    # them without looking up the prefix cache again.
    scheduler.requests["r0"].num_computed_tokens = 128
    # 272 + 0 + 17 + 16 + 16 + 16 = 337 tokens -> ceil(337 / 4).
    assert cap.apply(512) == 85


def test_pp_microbatch_cap_skips_decode_only_steps():
    """Without a prefill to split the cap is the full budget, so steps with only
    decodes don't scan the running requests."""
    scheduler = _create_async_pp_scheduler(num_spec=0, pp_size=4, num_blocks=1000)
    cap = _pp_cap(scheduler, 128)
    for request in create_requests(3, 40, max_tokens=8):
        scheduler.add_request(request)
    assert scheduler.schedule().total_num_scheduled_tokens == 120
    assert not scheduler._inflight_prefills
    scheduler.running = _NoIter(scheduler.running)
    assert cap.apply(512) == 512


class _NoIter(list):
    def __iter__(self):
        raise AssertionError("running requests scanned")


def test_pp_microbatch_cap_default_on(monkeypatch: pytest.MonkeyPatch):
    """On by default (4096 floor): a lone 18k prefill at budget 16k. The cap is
    recomputed from the remaining prompt each step, hence the 1212-token tail."""
    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    scheduler = create_scheduler(
        async_scheduling=True,
        num_blocks=2000,
        max_num_batched_tokens=16384,
        max_model_len=32768,
    )
    scheduler.use_pp = True
    scheduler.pp_microbatch_cap = PPMicrobatchCap.create(scheduler, 4)
    scheduler.add_request(create_requests(1, 18000, max_tokens=1)[0])
    steps = [scheduler.schedule().total_num_scheduled_tokens for _ in range(5)]
    assert steps == [4500, 4096, 4096, 4096, 1212]


@pytest.mark.parametrize(
    "unchunked", [None, "enable_chunked_prefill", "disable_chunked_mm_input"]
)
def test_pp_microbatch_cap_progress(unchunked: str | None):
    """No zero-token steps; the cap is skipped when prompts or media can't be
    chunked."""
    kwargs = {unchunked: unchunked == "disable_chunked_mm_input"} if unchunked else {}
    scheduler = _create_async_pp_scheduler(
        num_spec=0, pp_size=4, num_blocks=1000, **kwargs
    )
    if unchunked:
        assert scheduler.pp_microbatch_cap is None
    else:
        _pp_cap(scheduler, 1)
    scheduler.num_prefill_lookahead = 4
    scheduler.add_request(create_requests(1, 400, max_tokens=1)[0])
    steps: list[int] = []
    while sum(steps) < 400 and 0 not in steps:
        steps.append(scheduler.schedule().total_num_scheduled_tokens)
    assert sum(steps) == 400 and 0 not in steps
    assert not unchunked or steps == [400]


@pytest.mark.parametrize("lost_all", [False, True])
@pytest.mark.parametrize("pp_size", [1, 3])
def test_lost_kv_recomputes_with_inflight_output(pp_size: int, lost_all: bool):
    """KVConnectorOutput.lost_kv_req_ids preempts the requests (their KV is
    gone on some worker): in-flight output is dropped, they resume with a
    prefill of all their tokens, and the delivered tokens stay consistent."""
    from vllm.v1.outputs import KVConnectorOutput

    max_tokens = 24
    scheduler = _create_async_pp_scheduler(num_spec=0, pp_size=pp_size, num_blocks=64)
    requests = create_requests(
        num_requests=6, num_tokens=8, max_tokens=max_tokens, ignore_eos=True
    )
    for req in requests:
        scheduler.add_request(req)

    lost_steps = {5, 12}
    lost: set[str] = set()
    processed = 0
    orig_update = scheduler.update_from_output

    def update_from_output(scheduler_output, model_runner_output):
        nonlocal processed
        processed += 1
        if processed in lost_steps:
            # E.g. a downstream pipeline stage was replaced: every running
            # request lost its KV there.
            ids = {req.request_id for req in scheduler.running}
            lost.update(ids)
            model_runner_output.kv_connector_output = (
                KVConnectorOutput(lost_all_kv=True)
                if lost_all
                else KVConnectorOutput(lost_kv_req_ids=ids)
            )
        return orig_update(scheduler_output, model_runner_output)

    scheduler.update_from_output = update_from_output
    resumed_with_all_tokens = []
    orig_schedule = scheduler.schedule

    def schedule():
        output = orig_schedule()
        for new_req in output.scheduled_new_reqs:
            if new_req.num_computed_tokens == 0 and len(new_req.prefill_token_ids) > 8:
                resumed_with_all_tokens.append(new_req.req_id)
        return output

    scheduler.schedule = schedule
    engine = PipelinedEngine(scheduler, queue_size=pp_size + 1)
    engine.run()

    assert lost, "test did not report lost KV"
    assert set(resumed_with_all_tokens) == lost
    for req in requests:
        assert req.is_finished()
        assert req.num_output_tokens == max_tokens
        _assert_ordered_subset(
            list(req.output_token_ids), engine.emitted[req.request_id]
        )
        _assert_positions_consistent(req, engine)
        assert getattr(req, "num_stale_output_tokens", 0) == 0


def test_lost_kv_fails_requests_under_fail_policy():
    from vllm.v1.outputs import KVConnectorOutput

    scheduler = _create_async_pp_scheduler(num_spec=0, pp_size=1, num_blocks=64)
    scheduler.recompute_kv_load_failures = False
    req0, req1 = create_requests(num_requests=2, num_tokens=8, max_tokens=8)
    scheduler.add_request(req0)
    scheduler.add_request(req1)
    output = scheduler.schedule()
    model_runner_output = _make_model_runner_output(output)
    model_runner_output.kv_connector_output = KVConnectorOutput(
        lost_kv_req_ids={req0.request_id}
    )
    scheduler.update_from_output(output, model_runner_output)
    assert req0.status == RequestStatus.FINISHED_ERROR
    assert req1.status == RequestStatus.RUNNING


def test_lost_kv_evicts_prefix_cache():
    """A request recomputed after its KV was lost must not resume from its own
    (now invalid) prefix-cached blocks, and lost_all_kv drops the cache."""
    from vllm.v1.outputs import KVConnectorOutput

    for lost_all in (False, True):
        scheduler = create_scheduler(
            enable_prefix_caching=True, num_blocks=64, block_size=16
        )
        (req,) = create_requests(num_requests=1, num_tokens=40, max_tokens=8)
        scheduler.add_request(req)
        output = scheduler.schedule()
        scheduler.update_from_output(output, _make_model_runner_output(output))
        output = scheduler.schedule()  # decode step
        model_runner_output = _make_model_runner_output(output)
        model_runner_output.kv_connector_output = (
            KVConnectorOutput(lost_all_kv=True)
            if lost_all
            else KVConnectorOutput(lost_kv_req_ids={req.request_id})
        )
        scheduler.update_from_output(output, model_runner_output)
        assert req.status == RequestStatus.PREEMPTED
        output = scheduler.schedule()
        (resumed,) = output.scheduled_new_reqs
        assert resumed.num_computed_tokens == 0
        assert output.num_scheduled_tokens[req.request_id] == 41


def _paused_session(scheduler, block_size=16):
    """Run a resumable request to a paused streaming session that holds KV."""
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher
    from vllm.v1.request import Request

    session = Request(
        request_id="session",
        prompt_token_ids=list(range(1, 41)),
        sampling_params=SamplingParams(max_tokens=1, ignore_eos=True),
        pooling_params=None,
        block_hasher=get_request_block_hasher(block_size, sha256),
        resumable=True,
    )
    scheduler.add_request(session)
    output = scheduler.schedule()
    scheduler.update_from_output(output, _make_model_runner_output(output))
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert session.num_computed_tokens > 0
    assert session in scheduler.kv_holding_waiting
    return session


@pytest.mark.parametrize("lost_all", [False, True])
def test_lost_kv_resets_paused_streaming_session(lost_all: bool):
    """A paused streaming session holds KV while it waits for its next input.
    When that KV is lost it drops its blocks and computed tokens, stays
    paused, and its next input runs a prefill of all its tokens."""
    from vllm.sampling_params import SamplingParams
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

    scheduler = create_scheduler(enable_prefix_caching=True, num_blocks=64)
    session = _paused_session(scheduler)

    (other,) = create_requests(num_requests=1, num_tokens=8, req_ids=["other"])
    scheduler.add_request(other)
    output = scheduler.schedule()
    model_runner_output = _make_model_runner_output(output)
    model_runner_output.kv_connector_output = (
        KVConnectorOutput(lost_all_kv=True)
        if lost_all
        else KVConnectorOutput(lost_kv_req_ids={session.request_id})
    )
    scheduler.update_from_output(output, model_runner_output)

    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert session.num_computed_tokens == 0
    assert session not in scheduler.kv_holding_waiting
    assert session in scheduler.waiting
    assert scheduler.kv_cache_manager.get_block_ids(session.request_id) == ([],)
    # Only lost_all touches running requests that were not reported.
    assert (other.status == RequestStatus.PREEMPTED) is lost_all

    # The next input resumes the session from scratch, without a cache hit.
    scheduler.add_request(
        Request(
            request_id=session.request_id,
            prompt_token_ids=[7, 8, 9],
            sampling_params=SamplingParams(max_tokens=1, ignore_eos=True),
            pooling_params=None,
            resumable=True,
        )
    )
    output = scheduler.schedule()
    (resumed,) = [
        r for r in output.scheduled_new_reqs if r.req_id == session.request_id
    ]
    assert resumed.num_computed_tokens == 0
    assert output.num_scheduled_tokens[session.request_id] == session.num_tokens


def test_lost_kv_fails_paused_streaming_session_under_fail_policy():
    from vllm.v1.outputs import KVConnectorOutput

    scheduler = create_scheduler(enable_prefix_caching=True, num_blocks=64)
    scheduler.recompute_kv_load_failures = False
    session = _paused_session(scheduler)
    (other,) = create_requests(num_requests=1, num_tokens=8, req_ids=["other"])
    scheduler.add_request(other)
    output = scheduler.schedule()
    model_runner_output = _make_model_runner_output(output)
    model_runner_output.kv_connector_output = KVConnectorOutput(
        lost_kv_req_ids={session.request_id}
    )
    scheduler.update_from_output(output, model_runner_output)
    assert session.status == RequestStatus.FINISHED_ERROR
    assert scheduler.num_waiting_for_streaming_input == 0
    assert other.status == RequestStatus.RUNNING


def test_lost_kv_report_after_owner_left_invalidates_prefix_cache():
    """A loss report can arrive after its request finished and freed its
    blocks. Those blocks can no longer be found, so the whole prefix cache
    is invalidated rather than leaving hashes of lost KV behind."""
    from vllm.v1.outputs import KVConnectorOutput

    scheduler = create_scheduler(enable_prefix_caching=True, num_blocks=64)
    req, probe, other = create_requests(
        num_requests=3, num_tokens=40, same_prompt=True, req_ids=["a", "b", "c"]
    )
    scheduler.add_request(req)
    output = scheduler.schedule()
    scheduler.update_from_output(output, _make_model_runner_output(output))
    # Aborted before the step that reports its loss is processed.
    scheduler.finish_requests(req.request_id, RequestStatus.FINISHED_ABORTED)
    assert scheduler.kv_cache_manager.get_computed_blocks(probe)[1] == 32

    scheduler.add_request(other)
    output = scheduler.schedule()
    model_runner_output = _make_model_runner_output(output)
    model_runner_output.kv_connector_output = KVConnectorOutput(
        lost_kv_req_ids={req.request_id}
    )
    scheduler.update_from_output(output, model_runner_output)
    assert scheduler.kv_cache_manager.get_computed_blocks(probe)[1] == 0
    # A request that did not lose its KV keeps running.
    assert other.status == RequestStatus.RUNNING


def test_lost_kv_evicts_blocks_through_their_owning_pool():
    """Block IDs are only unique within a pool (HiSparse keeps a host pool
    beside the GPU pool): eviction goes through each group's own pool, and
    whole-cache loss visits every distinct pool once."""
    from types import SimpleNamespace

    from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator

    def block(block_id):
        return SimpleNamespace(block_id=block_id)

    gpu_pool = Mock(blocks=[None] * 4)
    host_pool = Mock(blocks=[None] * 8)
    coordinator = SimpleNamespace(
        single_type_managers=[
            SimpleNamespace(
                req_to_blocks={"r": [block(1), block(2)]}, block_pool=gpu_pool
            ),
            SimpleNamespace(req_to_blocks={"r": [block(3)]}, block_pool=gpu_pool),
            SimpleNamespace(req_to_blocks={"r": [block(6)]}, block_pool=host_pool),
        ]
    )

    KVCacheCoordinator.evict_request_blocks(coordinator, "r")
    assert gpu_pool.evict_blocks.call_args_list == [(({1, 2},),), (({3},),)]
    host_pool.evict_blocks.assert_called_once_with({6})

    gpu_pool.reset_mock()
    host_pool.reset_mock()
    KVCacheCoordinator.evict_all_cached_blocks(coordinator)
    gpu_pool.evict_blocks.assert_called_once_with(set(range(4)))
    host_pool.evict_blocks.assert_called_once_with(set(range(8)))
