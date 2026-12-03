# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Repair-only steps through ``EngineCore.step_with_batch_queue``.

The step method always runs UNBOUND on a core that carries only the attributes
it reads (``test_async_step_skips_sampling_for_mm_encoder_only`` in
``tests/v1/engine/test_engine_core.py`` does the same). Every value the engine
reads is a real dataclass: ``ModelRunnerOutput``, ``KVConnectorOutput`` and
``RepairResultReport``. The first tests give it a fake scheduler and a fake
executor, so only the engine's own branching is under test. The last ones wire
the REAL AsyncScheduler (real KV cache manager and prefix cache) to a fake
executor that keeps the worker contract, so the queue, the scheduler and the
publication are exercised together.

The worker contract (``WorkerBase.execute_model``): ``sample_tokens`` is called
iff ``execute_model`` returned ``None``. A repair-only step returns its verdict
from ``execute_model``, so the engine must take the no-sampling branch for it.

A MIXED repair step (repair work beside ordinary requests) is the opposite
shape: ``execute_model`` answers ``None`` like any ordinary step and the
verdicts ride the SAMPLED output beside the healthy rows' tokens, so the engine
must sample it exactly once. Both read one predicate
(``vllm.v1.core.sched.output.repair_only_step``).
"""

from collections import deque
from concurrent.futures import Future
from queue import Queue
from unittest.mock import MagicMock, call

import pytest

from tests.v1.core.test_scheduler_repair_async_schedule_ahead import (
    COMMON_PREFIX,
    HOLE_BLOCK,
    PROMPT,
    _answer_async_hits,
    _block_ids,
    _published_blocks,
    _terminal_evidence,
    make_async_scheduler,
)
from tests.v1.core.test_scheduler_repair_async_sync_claims import (
    CLAIM,
    _answer_hits,
    _claim_attestation,
)
from tests.v1.core.test_scheduler_repair_budget import BS, RESTORED
from tests.v1.core.test_scheduler_repair_mixed import N_EFF as SPAN_TOKENS
from tests.v1.core.test_scheduler_repair_mixed_async import (
    load_failure_evidence,
    make_mixed_async_scheduler,
)
from tests.v1.kv_connector.unit.utils import create_request
from vllm.v1.core.sched.output import repair_only_step
from vllm.v1.engine.core import EngineCore
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput, RepairResultReport
from vllm.v1.request import RequestStatus

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

REPAIR_TOKENS = 1536  # n_eff of a repair-only step (the verdict carries no tokens)
DECODE_TOKENS = 2  # A/B decode


def _done(value):
    future: Future = Future()
    future.set_result(value)
    return future


def _token_output(req_ids):
    """An ordinary sampled step output: one token per request."""
    return ModelRunnerOutput(
        req_ids=list(req_ids),
        sampled_token_ids=[[7] for _ in req_ids],
        logprobs=None,
        prompt_logprobs_dict={},
        prompt_token_id_logprobs_dict={},
    )


def _verdict_output(req_id="X", *, committed=True, executed_layers=4):
    """The worker's repair-only output: the repair rows named,
    sampled_token_ids=None, the verdicts on the connector output."""
    output = ModelRunnerOutput(
        req_ids=[req_id],
        sampled_token_ids=None,
        logprobs=None,
        prompt_logprobs_dict={},
        prompt_token_id_logprobs_dict={},
    )
    output.kv_connector_output = KVConnectorOutput(
        repair_results=[
            RepairResultReport(
                request_id=req_id,
                plan_id=1,
                epoch=3,
                structural_check=committed,
                executed_layers=executed_layers,
                span=(1536, 3072),
                aborted=not committed,
            )
        ]
    )
    return output


def _step_output(tokens, repair_works=None, num_scheduled=None):
    """A SchedulerOutput stand-in. Without ``num_scheduled`` a step that carries
    repair work names exactly its repair requests (the repair-only shape)."""
    scheduled = MagicMock()
    scheduled.total_num_scheduled_tokens = tokens
    scheduled.pending_structured_output_tokens = False
    scheduled.repair_works = repair_works
    scheduled.num_scheduled_tokens = (
        dict.fromkeys(repair_works or (), 1) if num_scheduled is None else num_scheduled
    )
    return scheduled


def _core(schedules, has_requests, executed, sampled):
    """The attributes step_with_batch_queue reads on an EngineCore.

    ``should_schedule()`` reports True exactly while the mock has a scheduled
    output left, and ``schedule()`` consumes it; once the scripted outputs are
    spent the engine takes its consume branch instead of scheduling again.
    """
    pending_schedules = list(schedules)
    pending_has_requests = list(has_requests)
    core = MagicMock()
    core.batch_queue = deque()
    core.batch_queue_size = (
        2  # max_concurrent_batches = pp_size + 1 under async scheduling
    )
    core.is_mm_encoder_only = False
    core._wait_for_new_request = lambda *a, **k: False
    core.is_pooling_model = False
    core.deferred_step = None  # production EngineCore.__init__ sets this
    core.num_executed_steps = 0
    core.scheduler.has_requests.side_effect = (
        lambda: pending_has_requests.pop(0) if pending_has_requests else False
    )
    core.scheduler.should_schedule.side_effect = lambda *a, **k: bool(pending_schedules)
    core.scheduler.schedule.side_effect = lambda *a, **k: pending_schedules.pop(0)
    core.model_executor.execute_model.side_effect = executed
    core.model_executor.sample_tokens.side_effect = sampled
    core._wait_for_output.side_effect = lambda future: future.result()
    return core


def test_repair_only_step_skips_sampling_and_delivers_verdict():
    """A repair-only step issues no sample_tokens RPC; its update_from_output
    receives the execute_model output carrying the verdict."""
    verdict = _verdict_output()
    scheduled = _step_output(REPAIR_TOKENS, repair_works={"X": MagicMock()})
    core = _core(
        schedules=[scheduled],
        has_requests=[True, False, False, False],
        executed=[_done(verdict)],
        sampled=[_done(None)],
    )
    assert EngineCore.step_with_batch_queue(core) == (None, True)
    core.model_executor.sample_tokens.assert_not_called()
    queued = core.batch_queue[-1]
    assert queued[0] is queued[2]  # the step's output future IS its execute future
    assert queued[1] is scheduled

    EngineCore.step_with_batch_queue(core)
    core.model_executor.sample_tokens.assert_not_called()
    core.scheduler.update_from_output.assert_called_once_with(scheduled, verdict)
    assert len(core.batch_queue) == 0


def test_repair_only_step_counts_as_executed():
    """Skipping sampling must not demote the step to an empty one -- it wrote KV
    and advances num_executed_steps (the prefill-schedule cadence)."""
    core = _core(
        schedules=[_step_output(REPAIR_TOKENS, repair_works={"X": MagicMock()})],
        has_requests=[True, False, False, False],
        executed=[_done(_verdict_output())],
        sampled=[_done(None)],
    )
    assert EngineCore.step_with_batch_queue(core) == (None, True)
    assert core.num_executed_steps == 1
    core.model_executor.sample_tokens.assert_not_called()


def test_ordinary_sampling_step_is_unchanged():
    """An ordinary sampled step (execute_model -> None) still samples, and the
    sampled output reaches update_from_output."""
    tokens = _token_output(["A", "B"])
    scheduled = _step_output(DECODE_TOKENS)
    core = _core(
        schedules=[scheduled],
        has_requests=[True, False, False, False],
        executed=[_done(None)],
        sampled=[_done(tokens)],
    )
    assert EngineCore.step_with_batch_queue(core) == (None, True)
    core.model_executor.sample_tokens.assert_called_once()
    EngineCore.step_with_batch_queue(core)
    core.scheduler.update_from_output.assert_called_once_with(scheduled, tokens)


def test_empty_connector_only_step_rides_execute_future():
    """A 0-token step is not sampled; its connector output (finished_recving /
    evidence) still reaches the scheduler."""
    connector_only = ModelRunnerOutput.with_kv_conn_output_only(
        KVConnectorOutput(finished_recving={"X"})
    )
    scheduled = _step_output(0)
    core = _core(
        schedules=[scheduled],
        has_requests=[True, True, False, False],
        executed=[_done(connector_only)],
        sampled=[],
    )
    # A 0-token step that only carries connector work is consumed in the
    # step that schedules next: its update runs now, and the engine reports
    # that no sampling was needed.
    engine_outputs, executed = EngineCore.step_with_batch_queue(core)
    assert executed is False
    assert engine_outputs is core.scheduler.update_from_output.return_value
    assert len(core.batch_queue) == 0
    core.model_executor.sample_tokens.assert_not_called()
    core.scheduler.update_from_output.assert_called_once_with(scheduled, connector_only)


def test_queue_depth_two_keeps_step_order_around_repair():
    """[ordinary k, repair R, ordinary k+2] in a depth-2 queue. Each output is
    matched to its own SchedulerOutput in FIFO order; A/B keep their tokens on
    both sides of the repair step; exactly the two ordinary steps sample.

    i1: schedule k -> queue [k] (returns early)
    i2: schedule R, consume k
    i3: schedule k+2, consume R
    i4: consume k+2
    """
    out_k = _token_output(["A", "B"])
    verdict = _verdict_output()
    out_k2 = _token_output(["A", "B"])
    so_k = _step_output(DECODE_TOKENS)
    so_r = _step_output(REPAIR_TOKENS, repair_works={"X": MagicMock()})
    so_k2 = _step_output(DECODE_TOKENS)
    core = _core(
        schedules=[so_k, so_r, so_k2],
        # has_requests() is read once before scheduling and once after enqueuing.
        has_requests=[True, True, True, False, False, False, False],
        executed=[_done(None), _done(verdict), _done(None)],
        sampled=[_done(out_k), _done(out_k2)],
    )
    assert EngineCore.step_with_batch_queue(core) == (None, True)  # i1
    assert EngineCore.step_with_batch_queue(core)[1] is True  # i2
    assert EngineCore.step_with_batch_queue(core)[1] is True  # i3
    EngineCore.step_with_batch_queue(core)  # i4

    assert core.scheduler.update_from_output.call_args_list == [
        call(so_k, out_k),
        call(so_r, verdict),
        call(so_k2, out_k2),
    ]
    assert core.model_executor.sample_tokens.call_count == 2
    assert len(core.batch_queue) == 0


def _mixed_output(healthy, repaired, verdict):
    """The worker's SAMPLED output of a mixed repair step: one token per
    healthy row, an empty list for the repaired request (its rows wrote KV
    and sample nothing), the verdicts on the connector output."""
    output = ModelRunnerOutput(
        req_ids=[*healthy, repaired],
        sampled_token_ids=[[7] for _ in healthy] + [[]],
        logprobs=None,
        prompt_logprobs_dict={},
        prompt_token_id_logprobs_dict={},
    )
    output.kv_connector_output = KVConnectorOutput(repair_results=[verdict])
    return output


def _mixed_step(repaired="X", healthy=("A", "B")):
    """A mixed repair step: the repaired request's span beside the healthy
    rows' decode tokens."""
    num_scheduled = {req_id: 1 for req_id in healthy}
    num_scheduled[repaired] = REPAIR_TOKENS
    return _step_output(
        REPAIR_TOKENS + len(healthy),
        repair_works={repaired: MagicMock()},
        num_scheduled=num_scheduled,
    )


def test_repair_only_predicate_is_the_repair_only_step_alone():
    """One predicate decides a step's kind for the engine and for the model
    runner: repair work that names every scheduled request is the
    repair-only step; repair work beside ordinary requests, a step without
    repair work and an empty step are not."""
    assert repair_only_step(
        _step_output(REPAIR_TOKENS, repair_works={"X": MagicMock()})
    )
    assert not repair_only_step(_mixed_step())
    assert not repair_only_step(_step_output(DECODE_TOKENS))
    assert not repair_only_step(_step_output(0, num_scheduled={}))


def test_mixed_step_samples_once_and_carries_the_verdict():
    """Repair work beside ordinary requests is an ordinary sampled step:
    sample_tokens is called exactly once, the step's queued output future is
    the sample future, and the verdict reaches update_from_output on the
    sampled output beside the healthy rows' tokens."""
    verdict = _verdict_output("X").kv_connector_output.repair_results[0]
    sampled = _mixed_output(["A", "B"], "X", verdict)
    scheduled = _mixed_step()
    core = _core(
        schedules=[scheduled],
        has_requests=[True, False, False, False],
        executed=[_done(None)],
        sampled=[_done(sampled)],
    )
    assert EngineCore.step_with_batch_queue(core) == (None, True)
    core.model_executor.sample_tokens.assert_called_once()
    queued = core.batch_queue[-1]
    assert queued[0] is not queued[2]  # the sample future, not the execute one
    assert queued[0].result() is sampled
    assert queued[1] is scheduled

    EngineCore.step_with_batch_queue(core)
    core.model_executor.sample_tokens.assert_called_once()
    core.scheduler.update_from_output.assert_called_once_with(scheduled, sampled)
    assert len(core.batch_queue) == 0


def test_queue_depth_two_keeps_a_mixed_step_between_ordinary_steps():
    """[mixed M, ordinary k, ordinary k+2] in a depth-2 queue. Each output is
    matched to its own SchedulerOutput in FIFO order; every step samples
    exactly once; the verdict rides M's own sampled output.

    i1: schedule M -> queue [M] (returns early)
    i2: schedule k, consume M
    i3: schedule k+2, consume k
    i4: consume k+2
    """
    verdict = _verdict_output("X").kv_connector_output.repair_results[0]
    mixed = _mixed_output(["A", "B"], "X", verdict)
    out_k = _token_output(["A", "B"])
    out_k2 = _token_output(["A", "B"])
    so_m = _mixed_step()
    so_k = _step_output(DECODE_TOKENS)
    so_k2 = _step_output(DECODE_TOKENS)
    core = _core(
        schedules=[so_m, so_k, so_k2],
        # has_requests() is read once before each scheduling attempt.
        has_requests=[True, True, True, False, False, False, False],
        executed=[_done(None), _done(None), _done(None)],
        sampled=[_done(mixed), _done(out_k), _done(out_k2)],
    )
    assert EngineCore.step_with_batch_queue(core) == (None, True)  # i1
    assert EngineCore.step_with_batch_queue(core)[1] is True  # i2
    assert EngineCore.step_with_batch_queue(core)[1] is True  # i3
    EngineCore.step_with_batch_queue(core)  # i4

    assert core.scheduler.update_from_output.call_args_list == [
        call(so_m, mixed),
        call(so_k, out_k),
        call(so_k2, out_k2),
    ]
    assert core.model_executor.sample_tokens.call_count == 3
    assert len(core.batch_queue) == 0


# ---------------------------------------------------------------------------
# The real batch queue around the real AsyncScheduler
# ---------------------------------------------------------------------------


class _FakeWorker:
    """The model executor fake. It keeps the worker contract: an ordinary step
    answers execute_model with None and is sampled right after it, a
    repair-only step answers with its verdict output, a MIXED repair step is
    sampled like an ordinary one (its sampled output carries the healthy
    rows' tokens and the step's verdicts), and a 0-token step answers with
    the connector output the test supplies. A result stays pending until
    the test releases it, so the test fixes the order in which the steps
    finish.
    """

    def __init__(self):
        # [scheduler_output, execute_model future, sample_tokens future]
        self.steps = []
        self.sampled = []
        self.scheduler = None  # set by _engine_core

    def execute_model(self, scheduler_output, non_block=False):
        self.steps.append([scheduler_output, Future(), None])
        return self.steps[-1][1]

    def sample_tokens(self, grammar_output, non_block=False):
        step = self.steps[-1]
        assert not repair_only_step(step[0]), "a repair-only step was sampled"
        step[2] = Future()
        self.sampled.append(step[0])
        return step[2]

    def finish(self, index, *, committed=True, connector_output=None):
        """The result of the step arrives."""
        scheduler_output, execute_future, sample_future = self.steps[index]
        if scheduler_output.total_num_scheduled_tokens == 0:
            execute_future.set_result(
                ModelRunnerOutput.with_kv_conn_output_only(connector_output)
            )
        elif repair_only_step(scheduler_output):
            execute_future.set_result(
                _verdicts_output(scheduler_output.repair_works, committed=committed)
            )
        else:
            execute_future.set_result(None)
            if scheduler_output.repair_works:
                sampled = _mixed_step_output(
                    self.scheduler,
                    scheduler_output,
                    committed=committed,
                    connector_output=connector_output,
                )
            else:
                sampled = _token_output(scheduler_output.num_scheduled_tokens)
                sampled.kv_connector_output = connector_output
            sample_future.set_result(sampled)


def _work_verdict(work, *, committed=True):
    """The worker's verdict of one admitted work, echoing the identity the
    scheduler admitted."""
    return RepairResultReport(
        request_id=work.request_id,
        plan_id=work.plan_id,
        epoch=work.epoch,
        structural_check=committed,
        executed_layers=work.layer_end if committed else 2,
        span=work.repair_span,
        aborted=not committed,
    )


def _verdicts_output(repair_works, *, committed=True):
    """The aggregated worker output of a repair-only step: one verdict per
    admitted work."""
    return ModelRunnerOutput(
        req_ids=list(repair_works),
        sampled_token_ids=None,
        logprobs=None,
        prompt_logprobs_dict={},
        prompt_token_id_logprobs_dict={},
        kv_connector_output=KVConnectorOutput(
            repair_results=[
                _work_verdict(work, committed=committed)
                for work in repair_works.values()
            ]
        ),
    )


def _mixed_step_output(
    scheduler, scheduler_output, *, committed=True, connector_output=None
):
    """The SAMPLED output of a mixed repair step, as the aggregated worker
    output has it: one token for every row that samples (none for the
    repaired row nor for an intermediate prefill chunk), the step's verdicts
    and the supplied transfer evidence on the connector output."""
    works = scheduler_output.repair_works
    req_ids = list(scheduler_output.num_scheduled_tokens)
    sampled_token_ids = []
    for req_id in req_ids:
        request = scheduler.requests.get(req_id)
        samples = (
            []
            if request is None
            or req_id in works
            or request.num_computed_tokens < request.num_tokens
            else [7]
        )
        sampled_token_ids.append(samples)
    kv_output = connector_output
    if works:
        if kv_output is None:
            kv_output = KVConnectorOutput()
        kv_output.repair_results = [
            _work_verdict(work, committed=committed) for work in works.values()
        ]
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=sampled_token_ids,
        logprobs=None,
        prompt_logprobs_dict={},
        prompt_token_id_logprobs_dict={},
        kv_connector_output=kv_output,
    )


def _engine_core(worker, scheduler):
    """The attributes step_with_batch_queue reads on an EngineCore: the REAL
    scheduler wired to the fake executor."""
    core = MagicMock()
    core.scheduler = scheduler
    core.model_executor = worker
    core.batch_queue = deque()
    core.batch_queue_size = 2
    core.is_mm_encoder_only = False
    core.is_pooling_model = False
    core.deferred_step = None  # production EngineCore.__init__ sets this
    core.num_executed_steps = 0
    core._should_throttle_prefills.return_value = False
    # A step the test forgot to finish must fail fast, never block.
    core._wait_for_output.side_effect = lambda future: future.result(timeout=10)
    # The fake worker reads the scheduler's request state for a mixed step.
    worker.scheduler = scheduler
    # The engine's real abort path: a client abort queued between two steps
    # is applied by the step, before it processes the next output.
    core.aborts_queue = Queue()
    core.abort_requests.side_effect = lambda ids: EngineCore.abort_requests(core, ids)
    core._process_aborts_queue.side_effect = lambda: EngineCore._process_aborts_queue(
        core
    )
    return core


def test_queue_keeps_healthy_then_repair_results_in_order_with_real_scheduler():
    """Through the real batch queue (depth 2) and the real AsyncScheduler. i1
    schedules L (the async load of the damaged request, 0 tokens); i2 schedules
    k (the healthy prefill) and consumes L (the plan is detected); i3 schedules
    R (repair-only) and consumes k (the healthy token); i4 schedules the
    healthy decode beside an independent request's lookup and consumes R (the
    commit publishes the confirmed extent).
    """
    scheduler = make_async_scheduler()
    damaged = create_request(num_tokens=PROMPT, common_prefix_len=COMMON_PREFIX)
    _answer_async_hits(scheduler, [damaged])
    scheduler.add_request(damaged)
    healthy = create_request(num_tokens=300)
    worker = _FakeWorker()
    core = _engine_core(worker, scheduler)

    assert EngineCore.step_with_batch_queue(core) == (None, False)  # i1
    scheduler.add_request(healthy)
    worker.finish(
        0, connector_output=_terminal_evidence(scheduler, [damaged]).kv_connector_output
    )
    EngineCore.step_with_batch_queue(core)  # i2
    assert list(scheduler.recovery_plans) == [damaged.request_id]
    assert _published_blocks(scheduler, damaged) == []

    worker.finish(1)  # the result of the healthy batch k arrives
    EngineCore.step_with_batch_queue(core)  # i3
    assert worker.steps[2][0].repair_works is not None
    assert len(healthy.output_token_ids) == 1
    assert _published_blocks(scheduler, damaged) == list(range(HOLE_BLOCK))
    assert scheduler._delayed_repair_txn_pubs == {damaged.request_id}

    # An independent request arrives while the verdict of R is still absent.
    independent = create_request(num_tokens=PROMPT, common_prefix_len=COMMON_PREFIX)
    scheduler.add_request(independent)
    worker.finish(2)  # the verdict of R arrives
    EngineCore.step_with_batch_queue(core)  # i4
    assert scheduler._delayed_repair_txn_pubs == set()
    assert _published_blocks(scheduler, damaged) == list(range(RESTORED // BS))
    x_blocks = _block_ids(scheduler, damaged)
    shared = set(_block_ids(scheduler, independent)) & set(x_blocks)
    assert shared == set(x_blocks[:HOLE_BLOCK])

    # Only the two ordinary steps were sampled, in queue order.
    assert len(worker.sampled) == 2
    assert worker.sampled[0] is worker.steps[1][0]
    assert worker.sampled[1] is worker.steps[3][0]


@pytest.mark.parametrize("repaired_first", [0, 1])
def test_queue_keeps_two_repair_steps_back_to_back_with_real_scheduler(
    repaired_first,
):
    """Two damaged requests, one healthy batch. i1 schedules L (both async
    loads, 0 tokens); i2 schedules k (the healthy prefill) and consumes L (two
    plans detected); i3 schedules R1 and consumes k; i4 schedules R2 and
    consumes R1; i5 schedules the healthy decode and consumes R2; i6 consumes
    the healthy decode.
    """
    scheduler = make_async_scheduler()
    damaged = [create_request(num_tokens=PROMPT), create_request(num_tokens=PROMPT)]
    _answer_async_hits(scheduler, damaged)
    # The waiting-queue order decides which repair is scheduled first.
    for index in (repaired_first, 1 - repaired_first):
        scheduler.add_request(damaged[index])
    healthy = create_request(num_tokens=300)
    worker = _FakeWorker()
    core = _engine_core(worker, scheduler)

    EngineCore.step_with_batch_queue(core)  # i1
    scheduler.add_request(healthy)
    evidence = _terminal_evidence(scheduler, damaged).kv_connector_output
    worker.finish(0, connector_output=evidence)
    EngineCore.step_with_batch_queue(core)  # i2
    assert set(scheduler.recovery_plans) == {request.request_id for request in damaged}
    worker.finish(1)
    EngineCore.step_with_batch_queue(core)  # i3
    first, second = damaged[repaired_first], damaged[1 - repaired_first]
    assert list(worker.steps[2][0].repair_works) == [first.request_id]
    worker.finish(2)
    EngineCore.step_with_batch_queue(core)  # i4
    assert list(worker.steps[3][0].repair_works) == [second.request_id]
    assert _published_blocks(scheduler, first) == list(range(RESTORED // BS))
    assert _published_blocks(scheduler, second) == list(range(HOLE_BLOCK))
    assert scheduler._delayed_repair_txn_pubs == {second.request_id}
    worker.finish(3)
    EngineCore.step_with_batch_queue(core)  # i5
    assert _published_blocks(scheduler, second) == list(range(RESTORED // BS))
    assert scheduler._delayed_repair_txn_pubs == set()
    worker.finish(4)
    EngineCore.step_with_batch_queue(core)  # i6: consume k+3
    assert len(healthy.output_token_ids) == 2
    # The healthy steps are sampled in queue order; neither repair step is.
    assert worker.sampled[:2] == [worker.steps[1][0], worker.steps[4][0]]
    assert not {id(step) for step in worker.sampled} & {
        id(worker.steps[2][0]),
        id(worker.steps[3][0]),
    }


def test_queue_judges_a_sync_claim_at_its_own_step_beside_a_repair():
    """A healthy sync external claim shares the queue with a repair. i1
    schedules k (the healthy prefill); i2 schedules S (the claim's local tail
    and the damaged request's async load) and consumes k; i3 schedules the
    healthy decode beside an independent request's lookup and consumes S (the
    delivery evidence of both); i4 schedules R (repair-only) and consumes the
    decode; i5 consumes R. The claim is judged and published by S's own output,
    the repair by R's, and neither is matchable before that.
    """
    scheduler = make_async_scheduler()
    healthy = create_request(num_tokens=300)
    scheduler.add_request(healthy)
    worker = _FakeWorker()
    core = _engine_core(worker, scheduler)

    EngineCore.step_with_batch_queue(core)  # i1
    damaged = create_request(num_tokens=PROMPT, common_prefix_len=COMMON_PREFIX)
    claim = create_request(num_tokens=PROMPT, common_prefix_len=CLAIM)
    _answer_hits(scheduler, [damaged], claim)
    scheduler.add_request(damaged)
    scheduler.add_request(claim)
    worker.finish(0)  # the result of the healthy batch k arrives
    EngineCore.step_with_batch_queue(core)  # i2
    claim_step = worker.steps[1][0]
    assert claim_step.num_scheduled_tokens[claim.request_id] == 256
    assert damaged.request_id not in claim_step.num_scheduled_tokens
    assert len(healthy.output_token_ids) == 1
    assert claim.request_id not in scheduler._untrusted_external_reqs
    assert scheduler._delayed_sync_claim_pubs == {claim.request_id}

    evidence = _terminal_evidence(scheduler, [damaged]).kv_connector_output
    evidence.load_attestations = [
        *evidence.load_attestations,
        _claim_attestation(scheduler, claim),
    ]
    worker.finish(1, connector_output=evidence)
    # An independent request with the claim's prefix is looked up while the
    # claim's own output is still absent.
    independent = create_request(num_tokens=PROMPT, common_prefix_len=CLAIM)
    scheduler.add_request(independent)
    EngineCore.step_with_batch_queue(core)  # i3
    assert list(scheduler.recovery_plans) == [damaged.request_id]
    assert set(_block_ids(scheduler, independent)).isdisjoint(
        _block_ids(scheduler, claim)
    )
    assert scheduler._delayed_sync_claim_pubs == set()
    assert claim.request_id not in scheduler._untrusted_external_reqs
    assert _published_blocks(scheduler, claim) == list(range(PROMPT // BS))
    assert len(claim.output_token_ids) == 1

    worker.finish(2)
    EngineCore.step_with_batch_queue(core)  # i4
    assert worker.steps[3][0].repair_works is not None
    worker.finish(3)
    EngineCore.step_with_batch_queue(core)  # i5
    assert _published_blocks(scheduler, damaged) == list(range(RESTORED // BS))
    assert scheduler._delayed_repair_txn_pubs == set()
    assert len(healthy.output_token_ids) == 3  # k, S, k+2
    assert len(claim.output_token_ids) == 2  # S, k+2
    assert worker.sampled[:3] == [worker.steps[i][0] for i in (0, 1, 2)]


# ---------------------------------------------------------------------------
# Mixed repair steps through the real batch queue (both switches on)
# ---------------------------------------------------------------------------


def _mixed_queue(damaged):
    """The real AsyncScheduler with both experimental switches. The damaged
    requests start their asynchronous external loads in the engine's first
    step L; a healthy request is added behind them and L's output (the
    terminal failure evidence of every load) is released. Returns
    (scheduler, healthy, worker, core), with L's output ready to consume."""
    scheduler = make_mixed_async_scheduler()
    _answer_async_hits(scheduler, damaged)
    for request in damaged:
        scheduler.add_request(request)
    healthy = create_request(num_tokens=300)
    worker = _FakeWorker()
    core = _engine_core(worker, scheduler)
    assert EngineCore.step_with_batch_queue(core) == (None, False)  # i1: L
    scheduler.add_request(healthy)
    worker.finish(0, connector_output=load_failure_evidence(scheduler, damaged))
    return scheduler, healthy, worker, core


def _damaged(count, *, common_prefix_len=COMMON_PREFIX):
    return [
        create_request(num_tokens=PROMPT, common_prefix_len=common_prefix_len)
        for _ in range(count)
    ]


def test_queue_runs_a_mixed_repair_step_with_the_healthy_work():
    """Through the real batch queue (depth 2) and the real AsyncScheduler
    with both switches. i1 schedules L (X's asynchronous load, 0 tokens);
    i2 schedules k (the healthy prefill) and consumes L (the plan is
    detected); i3 schedules M (the healthy decode beside X's repair span,
    admitted at X's promotion) and consumes k (the healthy token); i4
    schedules the healthy decode ahead and consumes M (the healthy token
    and the verdict: the commit publishes the confirmed extent); i5
    consumes the decode scheduled ahead.
    """
    (x,) = _damaged(1)
    scheduler, healthy, worker, core = _mixed_queue([x])

    EngineCore.step_with_batch_queue(core)  # i2
    assert list(scheduler.recovery_plans) == [x.request_id]
    assert _published_blocks(scheduler, x) == []
    worker.finish(1)  # k's output
    EngineCore.step_with_batch_queue(core)  # i3
    mixed = worker.steps[2][0]
    assert mixed.num_scheduled_tokens == {
        healthy.request_id: 1,
        x.request_id: SPAN_TOKENS,
    }
    assert list(mixed.repair_works) == [x.request_id]
    assert len(healthy.output_token_ids) == 1
    assert x.num_output_placeholders == 0
    assert scheduler._delayed_repair_txn_pubs == {x.request_id}
    assert _published_blocks(scheduler, x) == list(range(HOLE_BLOCK))

    worker.finish(2)  # M's output: the healthy token and the verdict
    EngineCore.step_with_batch_queue(core)  # i4
    assert x.num_output_tokens == 0
    assert x.num_output_placeholders == 0
    assert x.num_computed_tokens == RESTORED
    assert scheduler._delayed_repair_txn_pubs == set()
    assert _published_blocks(scheduler, x) == list(range(RESTORED // BS))
    assert len(healthy.output_token_ids) == 2
    worker.finish(3)  # the decode scheduled ahead
    EngineCore.step_with_batch_queue(core)  # i5
    assert len(healthy.output_token_ids) == 3

    # Every step with tokens was sampled exactly once, in queue order,
    # the mixed step and the one scheduled at the last iteration among
    # them; the 0-token load step was not, and no step is repair-only.
    assert worker.sampled == [step[0] for step in worker.steps[1:]]


@pytest.mark.parametrize("repaired_first", [0, 1])
def test_queue_keeps_two_mixed_repair_steps_back_to_back(repaired_first):
    """Two damaged requests, one healthy request. i1 schedules L (both
    loads); i2 schedules k (the healthy prefill) and consumes L (two plans
    detected); i3 schedules M1 (the healthy decode beside the first repair)
    and consumes k; i4 schedules M2 (the healthy decode beside the second
    repair) and consumes M1; i5 schedules the healthy decode ahead and
    consumes M2; i6 consumes the decode. Each verdict commits its own plan
    and publishes its own request's extent.
    """
    pair = _damaged(2)
    first, second = pair[repaired_first], pair[1 - repaired_first]
    scheduler, healthy, worker, core = _mixed_queue([first, second])

    EngineCore.step_with_batch_queue(core)  # i2
    assert set(scheduler.recovery_plans) == {first.request_id, second.request_id}
    worker.finish(1)
    EngineCore.step_with_batch_queue(core)  # i3
    assert list(worker.steps[2][0].repair_works) == [first.request_id]
    assert worker.steps[2][0].num_scheduled_tokens[healthy.request_id] == 1
    worker.finish(2)
    EngineCore.step_with_batch_queue(core)  # i4
    assert list(worker.steps[3][0].repair_works) == [second.request_id]
    assert first.num_computed_tokens == RESTORED
    assert _published_blocks(scheduler, first) == list(range(RESTORED // BS))
    assert _published_blocks(scheduler, second) == list(range(HOLE_BLOCK))
    assert scheduler._delayed_repair_txn_pubs == {second.request_id}
    assert first.num_output_tokens == second.num_output_tokens == 0
    worker.finish(3)
    EngineCore.step_with_batch_queue(core)  # i5
    assert second.num_computed_tokens == RESTORED
    assert scheduler._delayed_repair_txn_pubs == set()
    # The step scheduled at i5 (before M2's verdict was processed) carries
    # the first repaired request's ordinary resumption: its prompt tail.
    resumed = worker.steps[4][0]
    assert resumed.repair_works is None
    assert resumed.num_scheduled_tokens[first.request_id] == PROMPT - RESTORED
    assert second.request_id not in resumed.num_scheduled_tokens
    worker.finish(4)
    EngineCore.step_with_batch_queue(core)  # i6

    assert scheduler.recovery_plans == {}
    assert first.num_output_tokens == 1  # the first token of its resumption
    assert second.num_output_tokens == 0  # not scheduled yet
    assert len(healthy.output_token_ids) == 4  # k, M1, M2, the decode ahead
    # Every step with tokens was sampled exactly once, in queue order;
    # neither repair step is repair-only.
    assert worker.sampled == [step[0] for step in worker.steps[1:]]


def test_queue_settles_an_owner_aborted_inside_a_mixed_step():
    """The client aborts X while its mixed step M is in flight. The
    engine's real abort path runs before M's output is processed: the plan
    is voided at once, the blocks stay owned until M's output (the worker
    may still be writing the span), the late committed verdict publishes
    nothing for X, the healthy token of the same output still lands, and
    X's blocks return to the pool exactly once."""
    (x,) = _damaged(1)
    scheduler, healthy, worker, core = _mixed_queue([x])
    pool = scheduler.kv_cache_manager.block_pool

    EngineCore.step_with_batch_queue(core)  # i2
    worker.finish(1)
    EngineCore.step_with_batch_queue(core)  # i3: M is scheduled
    x_blocks = _block_ids(scheduler, x)
    free_before = pool.free_block_queue.num_free_blocks

    core.aborts_queue.put_nowait([x.request_id])  # the abort arrives
    EngineCore._process_aborts_queue(core)  # ... and the engine applies it

    assert x.status == RequestStatus.FINISHED_ABORTED
    assert scheduler.recovery_plans == {}
    assert all(pool.blocks[bid].ref_cnt == 1 for bid in x_blocks)
    assert pool.free_block_queue.num_free_blocks == free_before

    worker.finish(2)  # M's output
    EngineCore.step_with_batch_queue(core)  # i4

    assert scheduler._delayed_repair_txn_pubs == set()
    assert all(pool.blocks[bid].block_hash is None for bid in x_blocks[HOLE_BLOCK:])
    assert pool.free_block_queue.num_free_blocks == free_before + len(x_blocks)
    assert x.num_output_tokens == 0
    assert len(healthy.output_token_ids) == 2  # k, M
    worker.finish(3)
    EngineCore.step_with_batch_queue(core)  # i5
    assert len(healthy.output_token_ids) == 3
