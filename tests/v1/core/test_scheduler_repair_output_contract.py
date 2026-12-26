# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Repair-step output contract: valid silent outputs, fail-closed verdicts."""

import logging

import pytest

from tests.v1.core.test_scheduler_repair_budget import (
    BS,
    RESTORED,
    E,
    admit_async_external_hit,
    fail_and_truncate,
    install_plan,
    make_scheduler,
)
from tests.v1.kv_connector.unit.utils import create_model_runner_output, create_request
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput, RepairResultReport

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

LOGGER = "vllm.v1.core.sched.scheduler"


def _exclusive_plan():
    scheduler = make_scheduler()
    r1 = create_request(num_tokens=3072)
    scheduler.add_request(r1)
    admit_async_external_hit(scheduler, r1, 3072)
    out1 = scheduler.schedule()
    fail_and_truncate(scheduler, r1, out1, failed_block_idx=96)
    plan = install_plan(scheduler, r1, E)
    out2 = scheduler.schedule()
    assert out2.repair_works is not None and list(out2.repair_works) == [r1.request_id]
    assert plan.state == "ADMITTED"
    return scheduler, r1, plan, out2


def _repair_only_output(req_ids, sampled_token_ids, verdicts=None):
    output = ModelRunnerOutput(
        req_ids=list(req_ids),
        sampled_token_ids=sampled_token_ids,
        logprobs=None,
        prompt_logprobs_dict={},
        prompt_token_id_logprobs_dict={},
    )
    output.kv_connector_output = KVConnectorOutput(repair_results=list(verdicts or []))
    return output


def _verdict(r1, plan, **overrides):
    values = dict(
        request_id=r1.request_id,
        plan_id=plan.plan_id,
        epoch=plan.admitted_step,
        structural_check=True,
        executed_layers=plan.layer_end,
        span=plan.repair_span,
        aborted=False,
    )
    values.update(overrides)
    return RepairResultReport(**values)


@pytest.mark.parametrize("sampled_token_ids", [None, [[]]])
def test_valid_repair_only_output_commits_silently(caplog, sampled_token_ids):
    scheduler, r1, plan, out = _exclusive_plan()
    caplog.set_level(logging.ERROR, logger=LOGGER)
    output = _repair_only_output(
        [r1.request_id], sampled_token_ids, [_verdict(r1, plan)]
    )
    outputs = scheduler.update_from_output(out, output)
    assert scheduler.recovery_plans == {}
    assert r1.num_computed_tokens == RESTORED
    assert r1.num_output_tokens == 0
    assert outputs == {} or all(not o.outputs for o in outputs.values())
    assert not any(
        "Suppressing output delivered" in (rec.getMessage() or "")
        for rec in caplog.records
    )


@pytest.mark.parametrize("kind", ["missing", "mismatched", "stale"])
def test_invalid_verdict_falls_back_without_spurious_error(caplog, kind):
    scheduler, r1, plan, out = _exclusive_plan()
    caplog.set_level(logging.WARNING, logger=LOGGER)
    verdicts = []
    if kind == "mismatched":
        verdicts = [
            _verdict(r1, plan, span=(plan.repair_span[0], plan.repair_span[1] + BS))
        ]
    elif kind == "stale":
        verdicts = [
            _verdict(r1, plan, plan_id=plan.plan_id + 7, epoch=plan.admitted_step - 1)
        ]
    output = _repair_only_output([r1.request_id], None, verdicts)
    outputs = scheduler.update_from_output(out, output)
    assert scheduler.recovery_plans == {}
    assert r1.num_computed_tokens == plan.repair_span[0] == 96 * BS
    assert r1.num_output_tokens == 0
    assert outputs == {} or all(not o.outputs for o in outputs.values())
    assert not any(
        "Suppressing output delivered" in (rec.getMessage() or "")
        for rec in caplog.records
    )


def test_unauthorized_repair_only_tokens_fail_closed(caplog):
    scheduler, r1, plan, out = _exclusive_plan()
    caplog.set_level(logging.ERROR, logger=LOGGER)
    output = _repair_only_output([r1.request_id], [[42]], [_verdict(r1, plan)])
    outputs = scheduler.update_from_output(out, output)
    assert scheduler.recovery_plans == {}
    assert r1.num_computed_tokens == plan.repair_span[0] == 96 * BS
    assert r1.num_output_tokens == 0
    assert outputs == {} or all(not o.outputs for o in outputs.values())
    assert any(
        "Suppressing output delivered" in (rec.getMessage() or "")
        for rec in caplog.records
    )


@pytest.mark.parametrize("policy", ["recompute", "fail", "repair"])
def test_positive_healthy_decode_and_prefill_unchanged(policy):
    scheduler = make_scheduler(kv_load_failure_policy=policy)
    prefill = create_request(num_tokens=300)
    decode = create_request(num_tokens=64, max_tokens=8)
    scheduler.add_request(prefill)
    scheduler.add_request(decode)
    out = scheduler.schedule()
    output = create_model_runner_output(reqs=[prefill, decode], use_eos=False)
    outputs = scheduler.update_from_output(out, output)
    emitted = {
        o.request_id: list(o.new_token_ids)
        for eo in outputs.values()
        for o in eo.outputs
    }
    assert set(emitted) == {prefill.request_id, decode.request_id}
    assert all(len(ids) == 1 for ids in emitted.values())


@pytest.mark.parametrize(
    "overrides",
    [
        {"structural_check": False},
        {"aborted": True},
        {"executed_layers": 3},
    ],
)
def test_malformed_verdict_falls_back(caplog, overrides):
    scheduler, r1, plan, out = _exclusive_plan()
    caplog.set_level(logging.WARNING, logger=LOGGER)
    output = _repair_only_output(
        [r1.request_id], None, [_verdict(r1, plan, **overrides)]
    )
    outputs = scheduler.update_from_output(out, output)
    assert scheduler.recovery_plans == {}
    assert r1.num_computed_tokens == plan.repair_span[0] == 96 * BS
    assert r1.num_output_tokens == 0
    assert outputs == {} or all(not o.outputs for o in outputs.values())


def test_duplicate_valid_verdicts_commit_once_and_emit_nothing(caplog):
    scheduler, r1, plan, out = _exclusive_plan()
    caplog.set_level(logging.ERROR, logger=LOGGER)
    verdict = _verdict(r1, plan)
    output = _repair_only_output([r1.request_id], None, [verdict, verdict])
    outputs = scheduler.update_from_output(out, output)
    assert scheduler.recovery_plans == {}
    assert r1.num_computed_tokens == RESTORED
    assert r1.num_output_tokens == 0
    assert outputs == {} or all(not o.outputs for o in outputs.values())
    assert not any(
        "Suppressing output delivered" in (rec.getMessage() or "")
        for rec in caplog.records
    )


def test_unauthorized_tokens_discard_every_matching_verdict(caplog):
    scheduler, r1, plan, out = _exclusive_plan()
    caplog.set_level(logging.ERROR, logger=LOGGER)
    verdict = _verdict(r1, plan)
    output = _repair_only_output([r1.request_id], [[42]], [verdict, verdict])
    outputs = scheduler.update_from_output(out, output)
    assert scheduler.recovery_plans == {}
    assert r1.num_computed_tokens == plan.repair_span[0] == 96 * BS
    assert r1.num_output_tokens == 0
    assert outputs == {} or all(not o.outputs for o in outputs.values())
    assert any(
        "Suppressing output delivered" in (rec.getMessage() or "")
        for rec in caplog.records
    )
