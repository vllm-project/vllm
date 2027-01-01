# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for EngineCoreSentinel fault handling."""

import asyncio
from collections import deque
from concurrent.futures import Future
from queue import Queue
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

import pytest
import torch.distributed as dist
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm.config import ParallelConfig
from vllm.distributed.kv_transfer.kv_connector.utils import KVConnectorOutput
from vllm.entrypoints.serve.fault_tolerance.api_router import (
    register_fault_tolerance_api_router,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.engine import EngineStatusType
from vllm.v1.engine.core_client import AsyncMPClient
from vllm.v1.executor.abstract import WorkerRPCError
from vllm.v1.fault_tolerance.engine_core_sentinel import (
    _MAX_FAULT_INFO_MSG_LEN,
    EngineCoreSentinel,
    _format_fault_info,
    _format_fault_traceback,
)
from vllm.v1.fault_tolerance.utils import FaultToleranceRequest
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
    engine = SimpleNamespace(
        engine_index=0,
        batch_queue=batch_queue,
        scheduler=scheduler,
        deferred_step=None,
        model_executor=MagicMock(failure_callback=None, is_failed=False),
        dp_group=object(),
        output_queue=Queue(),
    )
    config = ParallelConfig(
        data_parallel_size=2, _data_parallel_master_port_list=[29500]
    )
    sentinel = EngineCoreSentinel(engine, config)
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


def test_clear_contaminated_blocks_evicts_in_flight_range():
    """Contaminated non-null in-flight blocks are evicted via KVCacheManager."""
    kv_cache_manager = MagicMock()
    kv_cache_manager.get_block_ids.return_value = ([1, 2, 3, 4], [0, 5])
    kv_cache_manager.group_block_sizes = (16, 32)
    req_in_flight = SimpleNamespace(
        request_id="req1", num_in_flight_tokens=16, num_computed_tokens=48
    )
    req_idle = SimpleNamespace(
        request_id="req2", num_in_flight_tokens=0, num_computed_tokens=32
    )
    sentinel, scheduler = _make_sentinel(deque())
    scheduler.kv_cache_manager = kv_cache_manager
    scheduler.running = [req_in_flight, req_idle]

    sentinel._clear_contaminated_blocks()

    kv_cache_manager.get_block_ids.assert_called_once_with("req1")
    kv_cache_manager.evict_blocks.assert_called_once_with({3, 5})


@pytest.mark.parametrize("executor_failed", [False, True])
def test_recovery_cannot_resurrect_dead_executor(executor_failed):
    sentinel, _ = _make_sentinel(deque())
    sentinel.status_type = EngineStatusType.UNHEALTHY
    sentinel.resumed.clear()
    if executor_failed:
        cast(MagicMock, sentinel.engine.model_executor).is_failed = True
    else:
        sentinel.on_executor_failed()

    with pytest.raises(
        RuntimeError, match="Executor failed before recovery could complete"
    ):
        sentinel._mark_healthy(FaultToleranceRequest("retry", {}))

    assert sentinel.status_type == EngineStatusType.DEAD
    assert not sentinel.resumed.is_set()
    _, outputs = sentinel.engine.output_queue.get_nowait()
    assert outputs.utility_output.result.result["status"] == "dead"


@pytest.mark.parametrize(
    ("local_error", "vote_error", "terminal"),
    [
        (RuntimeError("worker failed"), TimeoutError("vote timed out"), False),
        (None, TimeoutError("vote timed out"), False),
        (None, None, True),
        (RuntimeError("worker failed"), None, True),
    ],
)
def test_recovery_vote_preserves_failure_context(
    monkeypatch, local_error, vote_error, terminal
):
    sentinel, _ = _make_sentinel(deque())
    sentinel.status_type = EngineStatusType.UNHEALTHY
    sentinel.fault_info = "RuntimeError: device error"
    sentinel.fault_traceback = "original traceback"
    sentinel.resumed.clear()
    monkeypatch.setattr(sentinel, "_reinit_groups", lambda _: None)
    executor = cast(MagicMock, sentinel.engine.model_executor)
    executor.collective_rpc.side_effect = local_error

    def vote(success, **kwargs):
        if vote_error is not None:
            raise vote_error
        success.zero_()

    monkeypatch.setattr(dist, "all_reduce", vote)
    error = (
        local_error or vote_error or RuntimeError("Recovery rejected by another engine")
    )
    instruction = "scale_down" if terminal else "retry"
    with pytest.raises(type(error), match=str(error)) as exc_info:
        sentinel._recover_and_vote(FaultToleranceRequest(instruction, {}), terminal)

    if local_error is not None or vote_error is not None:
        assert exc_info.value is error
    if terminal:
        _, outputs = sentinel.engine.output_queue.get_nowait()
        payload = outputs.utility_output.result.result
        assert payload["status"] == "dead"
        assert payload["fault_info"] == "RuntimeError: device error"
        assert payload["fault_traceback"] == "original traceback"
    else:
        assert sentinel.status_type == EngineStatusType.UNHEALTHY
    assert not sentinel.resumed.is_set()


def test_format_fault_info_concise_and_truncated():
    assert _format_fault_info(RuntimeError()) == "RuntimeError"
    assert _format_fault_info(RuntimeError("\udcff")) == r"RuntimeError: \udcff"
    assert (
        _format_fault_info(RuntimeError("NCCL communicator aborted"))
        == "RuntimeError: NCCL communicator aborted"
    )
    assert (
        _format_fault_info(ValueError("\n  first line detail  \nsecond line ignored"))
        == "ValueError: first line detail"
    )
    long_msg = "x" * (_MAX_FAULT_INFO_MSG_LEN + 50)
    formatted = _format_fault_info(RuntimeError(long_msg))
    assert formatted.startswith("RuntimeError: ")
    msg_part = formatted.removeprefix("RuntimeError: ")
    assert len(msg_part) == _MAX_FAULT_INFO_MSG_LEN
    assert msg_part.endswith("...")


def test_fault_traceback_prioritizes_workers_when_truncated():
    workers = ["Worker 0 traceback:\nerror 0", "Worker 1 traceback:\nerror 1"]
    tb = _format_fault_traceback(WorkerRPCError("长" * 6000, workers))
    assert tb.startswith("\n".join(workers))
    assert tb.endswith("[truncated]")
    assert len(tb.encode()) <= 16 * 1024


def test_format_fault_traceback_captures_stack():
    try:
        raise RuntimeError("cuda illegal memory access")
    except RuntimeError as exc:
        tb = _format_fault_traceback(exc)
    assert "RuntimeError: cuda illegal memory access" in tb
    assert "test_format_fault_traceback_captures_stack" in tb


@pytest.mark.parametrize("status", [EngineStatusType.UNHEALTHY, EngineStatusType.DEAD])
def test_push_status_includes_fault_info_and_traceback_for_unhealthy_and_dead(status):
    sentinel, _ = _make_sentinel(deque())
    output_queue = sentinel.engine.output_queue
    sentinel.fault_info = "RuntimeError: nccl timeout"
    sentinel.fault_traceback = (
        "Traceback (most recent call last):\nRuntimeError: nccl timeout\n"
    )

    sentinel.status_type = status
    sentinel._push_status(mask=[1, 0])
    _, outputs = output_queue.get_nowait()
    payload = outputs.utility_output.result.result
    assert payload["status"] == status.name.lower()
    assert payload["fault_info"] == "RuntimeError: nccl timeout"
    assert payload["fault_traceback"] == sentinel.fault_traceback
    if status == EngineStatusType.DEAD:
        assert "mask" not in payload
        return
    assert payload["mask"] == [1, 0]

    sentinel._mark_healthy(
        FaultToleranceRequest(instruction="retry", params={}, request_id="r1")
    )
    assert sentinel.fault_info is None
    assert sentinel.fault_traceback is None
    _, outputs = output_queue.get_nowait()
    payload = outputs.utility_output.result.result
    assert payload == {"id": 0, "status": "healthy"}


def test_async_mp_client_get_status_optional_traceback():
    client = AsyncMPClient.__new__(AsyncMPClient)
    client.engine_ranks_managed = [0]
    client._engine_status = {
        0: {
            "id": 0,
            "status": "unhealthy",
            "fault_info": "RuntimeError: nccl timeout",
            "fault_traceback": (
                "Traceback (most recent call last):\nRuntimeError: nccl timeout\n"
            ),
        }
    }

    default_status = asyncio.run(client.get_status())
    assert default_status["engines"][0]["fault_info"] == "RuntimeError: nccl timeout"
    assert "fault_traceback" not in default_status["engines"][0]
    # Must not mutate the cached status dict.
    assert "fault_traceback" in client._engine_status[0]

    tb_status = asyncio.run(client.get_status(include_traceback=True))
    assert (
        tb_status["engines"][0]["fault_traceback"]
        == "Traceback (most recent call last):\nRuntimeError: nccl timeout\n"
    )


def test_fault_tolerance_status_http_include_traceback_query_param():
    app = FastAPI()
    register_fault_tolerance_api_router(app)

    client = AsyncMPClient.__new__(AsyncMPClient)
    client.engine_ranks_managed = [0]
    client._engine_status = {
        0: {
            "id": 0,
            "status": "unhealthy",
            "fault_info": "RuntimeError: nccl timeout",
            "fault_traceback": (
                "Traceback (most recent call last):\nRuntimeError: nccl timeout\n"
            ),
        }
    }
    app.state.engine_client = client

    http_client = TestClient(app)

    resp_default = http_client.get("/v1/fault_tolerance/status")
    assert resp_default.status_code == 200
    body_default = resp_default.json()
    assert body_default["engines"][0]["fault_info"] == "RuntimeError: nccl timeout"
    assert "fault_traceback" not in body_default["engines"][0]

    resp_false = http_client.get("/v1/fault_tolerance/status?include_traceback=false")
    assert resp_false.status_code == 200
    assert "fault_traceback" not in resp_false.json()["engines"][0]

    resp_true = http_client.get("/v1/fault_tolerance/status?include_traceback=true")
    assert resp_true.status_code == 200
    body_true = resp_true.json()
    assert body_true["engines"][0]["fault_info"] == "RuntimeError: nccl timeout"
    assert (
        "Traceback (most recent call last):"
        in body_true["engines"][0]["fault_traceback"]
    )
