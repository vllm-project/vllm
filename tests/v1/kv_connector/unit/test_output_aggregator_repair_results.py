# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP aggregation of repair verdicts and its exactly-once use by the scheduler.

A real KVOutputAggregator fed real ModelRunnerOutput / KVConnectorOutput values
(``tests/v1/kv_connector/unit/test_output_aggregator.py``), plus the scheduler
fixtures of ``tests/v1/core/test_scheduler_repair_budget.py``.
"""

from dataclasses import replace

import pytest

from tests.v1.core.test_scheduler_repair_budget import (
    RESTORED,
    _admitted_repair_plan,
    make_result,
)
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.v1.outputs import (
    KVConnectorOutput,
    ModelRunnerOutput,
    RepairResultReport,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def _output(req_ids, *, sampled_token_ids, kv_output: KVConnectorOutput):
    return ModelRunnerOutput(
        req_ids=list(req_ids),
        sampled_token_ids=sampled_token_ids,
        logprobs=None,
        prompt_logprobs_dict={},
        prompt_token_id_logprobs_dict={},
        kv_connector_output=kv_output,
    )


def _repair_reply(req_id, verdicts):
    """One rank's reply to execute_model for a repair-only step."""
    return _output(
        [req_id],
        sampled_token_ids=None,
        kv_output=KVConnectorOutput(repair_results=list(verdicts)),
    )


def _verdict():
    return RepairResultReport(
        request_id="X",
        plan_id=1,
        epoch=3,
        structural_check=True,
        executed_layers=4,
        span=(1536, 1552),
    )


def test_execute_model_replies_carry_every_rank_verdict():
    """The repair-only step's execute_model replies aggregate into ONE output
    whose repair_results list holds every rank's verdict."""
    aggregator = KVOutputAggregator(expected_finished_count=2)
    rank0, rank1 = _verdict(), replace(_verdict())

    merged = aggregator.aggregate(
        [_repair_reply("X", [rank0]), _repair_reply("X", [rank1])]
    )

    assert merged.kv_connector_output.repair_results == [rank0, rank1]


def test_sample_tokens_replies_of_none_aggregate_to_none():
    """Why an engine step that samples a repair-only step sees None: the
    workers' None replies short-circuit the aggregator."""
    aggregator = KVOutputAggregator(expected_finished_count=2)

    assert aggregator.aggregate([None, None]) is None


def test_finished_recving_needs_every_rank():
    """The async load's terminal signal is a TP quorum: one silent rank keeps
    the request in WAITING_FOR_REMOTE_KVS."""
    aggregator = KVOutputAggregator(expected_finished_count=2)

    def reply(finished):
        return _output(
            [],
            sampled_token_ids=[],
            kv_output=KVConnectorOutput(finished_recving=finished),
        )

    # One rank has completed the load, the other has not.
    merged = aggregator.aggregate([reply({"X"}), reply(None)])
    assert merged.kv_connector_output.finished_recving is None

    # Both ranks report: the quorum completes in the same aggregate.
    merged = KVOutputAggregator(expected_finished_count=2).aggregate(
        [reply({"X"}), reply({"X"})]
    )
    assert merged.kv_connector_output.finished_recving == {"X"}


def test_aggregated_tp_verdict_list_restores_the_extent_once():
    """The aggregated list of identical per-rank verdicts commits exactly once."""
    scheduler, r1, out2, plan = _admitted_repair_plan()
    aggregator = KVOutputAggregator(expected_finished_count=2)
    verdict = make_result(r1, True, plan)

    merged = aggregator.aggregate(
        [
            _repair_reply(r1.request_id, [verdict]),
            _repair_reply(r1.request_id, [verdict]),
        ]
    )
    scheduler.update_from_output(out2, merged)

    assert r1.num_computed_tokens == RESTORED
    assert scheduler.recovery_plans == {}
