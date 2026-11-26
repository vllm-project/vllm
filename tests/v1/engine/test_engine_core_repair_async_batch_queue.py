# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Repair-only steps through ``EngineCore.step_with_batch_queue``.

Only the engine's own branching is under test here, so the step method runs
UNBOUND on a core whose scheduler and executor are fakes
(``test_async_step_skips_sampling_for_mm_encoder_only`` in
``tests/v1/engine/test_engine_core.py`` does the same). Every value the engine
reads is a real dataclass: ``ModelRunnerOutput``, ``KVConnectorOutput`` and
``RepairResultReport``.

The worker contract (``WorkerBase.execute_model``): ``sample_tokens`` is called
iff ``execute_model`` returned ``None``. A repair-only step returns its verdict
from ``execute_model``, so the engine must take the no-sampling branch for it.
"""

from collections import deque
from concurrent.futures import Future
from unittest.mock import MagicMock, call

import pytest

from vllm.v1.engine.core import EngineCore
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput, RepairResultReport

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


def _step_output(tokens, repair_works=None):
    scheduled = MagicMock()
    scheduled.total_num_scheduled_tokens = tokens
    scheduled.pending_structured_output_tokens = False
    scheduled.repair_works = repair_works
    return scheduled


def _core(schedules, has_requests, executed, sampled):
    """The attributes step_with_batch_queue reads on an EngineCore."""
    core = MagicMock()
    core.batch_queue = deque()
    core.batch_queue_size = (
        2  # max_concurrent_batches = pp_size + 1 under async scheduling
    )
    core.is_mm_encoder_only = False
    core.is_pooling_model = False
    core.num_executed_steps = 0
    core.scheduler.has_requests.side_effect = has_requests
    core.scheduler.schedule.side_effect = schedules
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
    assert EngineCore.step_with_batch_queue(core) == (None, False)
    EngineCore.step_with_batch_queue(core)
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
