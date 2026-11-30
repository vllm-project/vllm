# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for EngineCoreSentinel fault handling."""

import asyncio
from collections import deque
from concurrent.futures import Future
from queue import Queue
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm.distributed.kv_transfer.kv_connector.utils import KVConnectorOutput
from vllm.entrypoints.serve.fault_tolerance.api_router import (
    register_fault_tolerance_api_router,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.engine import EngineStatusType
from vllm.v1.engine.core_client import AsyncMPClient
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


def test_format_fault_info_concise_and_truncated():
    assert _format_fault_info(RuntimeError()) == "RuntimeError"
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


def test_format_fault_traceback_captures_stack():
    try:
        raise RuntimeError("cuda illegal memory access")
    except RuntimeError as exc:
        tb = _format_fault_traceback(exc)
    assert "RuntimeError: cuda illegal memory access" in tb
    assert "test_format_fault_traceback_captures_stack" in tb


def test_push_status_includes_fault_info_and_traceback_for_unhealthy_and_dead():
    sentinel = EngineCoreSentinel.__new__(EngineCoreSentinel)
    output_queue: Queue[Any] = Queue()
    sentinel.engine = SimpleNamespace(output_queue=output_queue)
    sentinel.engine_index = 0
    sentinel.resumed = MagicMock()
    sentinel.fault_info = "RuntimeError: nccl timeout"
    sentinel.fault_traceback = (
        "Traceback (most recent call last):\nRuntimeError: nccl timeout\n"
    )

    sentinel.status_type = EngineStatusType.UNHEALTHY
    sentinel._push_status(mask=[1, 0])
    _, outputs = output_queue.get_nowait()
    payload = outputs.utility_output.result.result
    assert payload["status"] == "unhealthy"
    assert payload["fault_info"] == "RuntimeError: nccl timeout"
    assert payload["fault_traceback"] == sentinel.fault_traceback
    assert payload["mask"] == [1, 0]

    sentinel.status_type = EngineStatusType.DEAD
    sentinel._push_status(mask=[1, 0])
    _, outputs = output_queue.get_nowait()
    payload = outputs.utility_output.result.result
    assert payload["status"] == "dead"
    assert payload["fault_info"] == "RuntimeError: nccl timeout"
    assert payload["fault_traceback"] == sentinel.fault_traceback
    assert "mask" not in payload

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
