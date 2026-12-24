# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Repair-step output contract through the real ``EngineCore.step`` path.

The scheduler owns the fail-closed verdict/row decision; this test drives the
same decision through ``EngineCore.step`` with the real sync ``Scheduler``, a
real ``ModelRunnerOutput``/``KVConnectorOutput`` and a fake executor that
keeps the worker contract (a repair-only output arrives from
``execute_model`` and must not be sampled)."""

import logging
from concurrent.futures import Future
from contextlib import nullcontext
from unittest.mock import MagicMock

import pytest

from tests.v1.core.test_scheduler_repair_budget import (
    RESTORED,
    E,
    admit_async_external_hit,
    fail_and_truncate,
    install_plan,
    make_scheduler,
)
from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_request,
)
from vllm.v1.engine.core import EngineCore
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput, RepairResultReport

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

LOGGER = "vllm.v1.core.sched.scheduler"
FAILED_BLOCK = 96


class _FakeExecutor:
    def __init__(self):
        self.execute_outputs = []
        self.sample_outputs = []
        self.sample_calls = 0

    def execute_model(self, scheduler_output, non_block=False):
        output = self.execute_outputs.pop(0)
        if callable(output):
            output = output(scheduler_output)
        future = Future()
        future.set_result(output)
        return future

    def sample_tokens(self, grammar_output):
        self.sample_calls += 1
        return self.sample_outputs.pop(0)


def _engine_core(executor, scheduler):
    core = MagicMock()
    core.scheduler = scheduler
    core.model_executor = executor
    core.num_executed_steps = 0
    core._should_throttle_prefills.return_value = False
    core._wait_for_output.side_effect = lambda future: future.result(timeout=5)
    core.log_error_detail.return_value = nullcontext()
    return core


def _repair_step_ready():
    scheduler = make_scheduler()
    r1 = create_request(num_tokens=3072)
    scheduler.add_request(r1)
    admit_async_external_hit(scheduler, r1, 3072)
    out1 = scheduler.schedule()
    fail_and_truncate(scheduler, r1, out1, failed_block_idx=FAILED_BLOCK)
    plan = install_plan(scheduler, r1, E)
    return scheduler, r1, plan


def _repair_only_output(req_ids, sampled_token_ids, verdict):
    output = ModelRunnerOutput(
        req_ids=list(req_ids),
        sampled_token_ids=sampled_token_ids,
        logprobs=None,
        prompt_logprobs_dict={},
        prompt_token_id_logprobs_dict={},
    )
    output.kv_connector_output = KVConnectorOutput(repair_results=[verdict])
    return output


def _verdict_for_work(work):
    return RepairResultReport(
        request_id=work.request_id,
        plan_id=work.plan_id,
        epoch=work.epoch,
        structural_check=True,
        executed_layers=work.layer_end,
        span=work.repair_span,
        aborted=False,
    )


def test_engine_core_step_valid_repair_only_output_is_silent(caplog):
    scheduler, r1, plan = _repair_step_ready()
    executor = _FakeExecutor()
    executor.execute_outputs = [
        lambda scheduler_output: _repair_only_output(
            [r1.request_id],
            None,
            _verdict_for_work(scheduler_output.repair_works[r1.request_id]),
        )
    ]
    core = _engine_core(executor, scheduler)
    caplog.set_level(logging.ERROR, logger=LOGGER)

    outputs, model_executed = EngineCore.step(core)

    assert model_executed is True
    assert executor.sample_calls == 0
    assert scheduler.recovery_plans == {}
    assert r1.num_computed_tokens == RESTORED
    assert r1.num_output_tokens == 0
    assert all(not eo.outputs for eo in outputs.values())
    assert not any(
        "Suppressing output delivered" in (rec.getMessage() or "")
        for rec in caplog.records
    )


def test_engine_core_step_unauthorized_repair_tokens_fail_closed(caplog):
    scheduler, r1, plan = _repair_step_ready()
    executor = _FakeExecutor()
    executor.execute_outputs = [
        lambda scheduler_output: _repair_only_output(
            [r1.request_id],
            [[42]],
            _verdict_for_work(scheduler_output.repair_works[r1.request_id]),
        )
    ]
    core = _engine_core(executor, scheduler)
    caplog.set_level(logging.ERROR, logger=LOGGER)

    outputs, _ = EngineCore.step(core)

    assert executor.sample_calls == 0
    assert scheduler.recovery_plans == {}
    assert r1.num_computed_tokens == plan.repair_span[0] == FAILED_BLOCK * 16
    assert r1.num_output_tokens == 0
    assert all(not eo.outputs for eo in outputs.values())
    assert any(
        "Suppressing output delivered" in (rec.getMessage() or "")
        for rec in caplog.records
    )


def test_engine_core_step_healthy_prefill_and_decode_still_emit():
    scheduler = make_scheduler()
    prefill = create_request(num_tokens=300)
    decode = create_request(num_tokens=64, max_tokens=8)
    scheduler.add_request(prefill)
    scheduler.add_request(decode)
    executor = _FakeExecutor()
    executor.execute_outputs = [None]
    executor.sample_outputs = [
        create_model_runner_output(reqs=[prefill, decode], use_eos=False)
    ]
    core = _engine_core(executor, scheduler)

    outputs, model_executed = EngineCore.step(core)

    assert model_executed is True
    assert executor.sample_calls == 1
    emitted = {
        o.request_id: list(o.new_token_ids)
        for eo in outputs.values()
        for o in eo.outputs
    }
    assert set(emitted) == {prefill.request_id, decode.request_id}
    assert all(len(ids) == 1 for ids in emitted.values())
