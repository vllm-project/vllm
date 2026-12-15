# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for EngineCoreSentinel fault handling."""

from collections import deque
from concurrent.futures import Future
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest

from vllm.distributed.kv_transfer.kv_connector.utils import KVConnectorOutput
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.fault_tolerance import engine_core_sentinel
from vllm.v1.fault_tolerance.engine_core_sentinel import EngineCoreSentinel
from vllm.v1.outputs import ModelRunnerOutput


def _model_output(kv_connector_output: KVConnectorOutput | None) -> ModelRunnerOutput:
    output = ModelRunnerOutput(req_ids=[])
    output.kv_connector_output = kv_connector_output
    return output


def _done_future(result=None, exception=None) -> Future:
    future: Future = Future()
    if exception is not None:
        future.set_exception(exception)
    else:
        future.set_result(result)
    return future


def _make_sentinel(batch_queue: deque) -> tuple[EngineCoreSentinel, MagicMock]:
    scheduler = MagicMock()
    sentinel = EngineCoreSentinel.__new__(EngineCoreSentinel)
    sentinel.engine = SimpleNamespace(
        batch_queue=batch_queue, scheduler=scheduler, deferred_step=None
    )
    return sentinel, scheduler


def test_drain_batch_queue_surfaces_kv_connector_output():
    """Pre-fault KV output must reach the scheduler, not be lost on clear."""
    kv_output = KVConnectorOutput(finished_sending={"req1"})
    batch_queue = deque([(_done_future(_model_output(kv_output)), None, None)])
    sentinel, scheduler = _make_sentinel(batch_queue)

    sentinel._drain_batch_queue()

    assert not batch_queue
    scheduler.update_from_output.assert_called_once()
    sched_output, model_output = scheduler.update_from_output.call_args[0]
    assert isinstance(sched_output, SchedulerOutput)
    assert sched_output.num_scheduled_tokens == {}
    assert model_output.kv_connector_output is kv_output


def test_drain_batch_queue_drops_failures_and_empty_outputs():
    """Failed futures and empty KV outputs are dropped without scheduler calls."""
    batch_queue = deque(
        [
            (_done_future(exception=RuntimeError("boom")), None, None),
            (_done_future(_model_output(None)), None, None),
            (_done_future(_model_output(KVConnectorOutput())), None, None),
        ]
    )
    sentinel, scheduler = _make_sentinel(batch_queue)

    sentinel._drain_batch_queue()

    assert not batch_queue
    scheduler.update_from_output.assert_not_called()


def test_drain_batch_queue_clears_deferred_step():
    """A step deferred before the fault would block all further scheduling."""
    sentinel, _ = _make_sentinel(deque())
    sentinel.engine.deferred_step = (SchedulerOutput.make_empty(), Future())

    sentinel._drain_batch_queue()

    assert sentinel.engine.deferred_step is None


@pytest.mark.parametrize(
    ("recovery_timeout_sec", "expected_vote_timeout_sec"),
    [(60, 30), (120, 60), (300, 60)],
)
def test_recover_and_vote_uses_bounded_timeout_and_restores_cpu_timeout(
    monkeypatch, recovery_timeout_sec: int, expected_vote_timeout_sec: int
):
    dp_group = MagicMock()
    engine = SimpleNamespace(
        engine_index=0,
        model_executor=SimpleNamespace(
            failure_callback=None,
            collective_rpc=MagicMock(),
        ),
        batch_queue=None,
        step_counter=1,
        dp_group=dp_group,
    )
    cpu_timeout = timedelta(seconds=180)
    parallel_config = SimpleNamespace(
        fault_tolerance_config=SimpleNamespace(
            engine_recovery_timeout_sec=recovery_timeout_sec
        ),
        data_parallel_size=2,
        cpu_distributed_timeout=cpu_timeout,
    )
    sentinel = EngineCoreSentinel(engine, parallel_config)
    sentinel._reinit_groups = MagicMock()
    set_gloo_timeout = MagicMock()
    monkeypatch.setattr(
        engine_core_sentinel, "set_gloo_backend_timeout", set_gloo_timeout
    )
    monkeypatch.setattr(engine_core_sentinel.dist, "all_reduce", MagicMock())

    sentinel._recover_and_vote(SimpleNamespace(params={}), terminal=False)

    assert set_gloo_timeout.call_args_list == [
        call(dp_group, timedelta(seconds=expected_vote_timeout_sec)),
        call(dp_group, cpu_timeout),
    ]
