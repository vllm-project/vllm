# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for `/health_generate`: the EngineCore decides each rank's
health state, and AsyncLLM aggregates the ranks into one answer."""

import asyncio
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm.config import VllmConfig, WeightTransferConfig
from vllm.entrypoints.serve.instrumentator.health import router as health_router
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.engine import EngineHealthState
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.core import DPEngineCoreProc, EngineCoreProc
from vllm.v1.engine.exceptions import EngineSleepingError, EngineUnhealthyError

OK = EngineHealthState.OK
BUSY = EngineHealthState.BUSY
SLEEPING = EngineHealthState.SLEEPING


@pytest.mark.parametrize(
    ("core_cls", "busy", "paused", "asleep", "expected", "probed"),
    [
        pytest.param(EngineCoreProc, False, False, False, OK, True, id="idle"),
        pytest.param(EngineCoreProc, True, False, False, BUSY, False, id="busy"),
        pytest.param(EngineCoreProc, True, True, False, SLEEPING, False, id="paused"),
        pytest.param(EngineCoreProc, False, False, True, SLEEPING, False, id="asleep"),
        # A dummy batch outside the DP wave could deadlock with peer ranks.
        pytest.param(DPEngineCoreProc, False, False, False, OK, False, id="moe-dp"),
    ],
)
def test_engine_probes_only_idle_ranks(
    core_cls, busy, paused, asleep, expected, probed
):
    """Idle ranks run the forward probe; busy ranks get no extra work, and
    paused or sleeping ranks are not probed."""
    core = object.__new__(core_cls)
    core.vllm_config = VllmConfig()
    core.has_work = Mock(return_value=busy)  # type: ignore[method-assign]
    core.scheduler = SimpleNamespace(
        pause_state=PauseState.PAUSED_ALL if paused else PauseState.UNPAUSED
    )
    core.model_executor = SimpleNamespace(is_sleeping=asleep, probe_forward=Mock())

    assert core.check_health_generate() == expected
    assert core.model_executor.probe_forward.called == probed


def make_async_engine(*rank_results) -> AsyncLLM:
    """AsyncLLM whose engine rank `i` answers the probe with
    `rank_results[i]`: a health state, an exception, or `None` to hang."""

    async def probe(rank: int, *_args):
        result = rank_results[rank]
        if result is None:
            await asyncio.Future()
        if isinstance(result, BaseException):
            raise result
        return result

    engine = object.__new__(AsyncLLM)
    engine.engine_core = SimpleNamespace(
        get_engine_ranks=Mock(return_value=list(range(len(rank_results)))),
        check_health_generate_async=AsyncMock(side_effect=probe),
        resources=SimpleNamespace(engine_dead=False),
        shutdown=Mock(),
    )
    engine.output_handler = None
    engine.check_health = AsyncMock()  # type: ignore[method-assign]
    engine._health_probe_tasks = {}
    return engine


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rank_results", "reason", "engine_ranks"),
    [
        pytest.param([SLEEPING, OK], "sleeping", [0], id="sleeping"),
        pytest.param([BUSY, None], "probe_timeout", [1], id="one-dp-rank-hung"),
        pytest.param(
            [OK, RuntimeError("CUDA error")], "probe_failed", [1], id="probe-failed"
        ),
    ],
)
async def test_check_health_generate_aggregates_engine_ranks(
    rank_results, reason, engine_ranks
):
    engine = make_async_engine(*rank_results)

    error = EngineSleepingError if reason == "sleeping" else EngineUnhealthyError
    with pytest.raises(error) as exc_info:
        await engine.check_health_generate(0.05)

    assert exc_info.value.reason == reason
    assert exc_info.value.details["engine_ranks"] == engine_ranks
    assert not engine.errored


@pytest.mark.asyncio
async def test_concurrent_health_checks_share_one_probe():
    """A probe outlives callers that time out, and later callers reuse it
    instead of queueing another one behind a blocked busy loop."""
    finish = asyncio.Event()

    async def probe(*_args):
        await finish.wait()
        return OK

    engine = make_async_engine(OK)
    engine.engine_core.check_health_generate_async.side_effect = probe

    for _ in range(2):
        with pytest.raises(EngineUnhealthyError, match="timed out"):
            await engine.check_health_generate(0.05)
    finish.set()
    await engine.check_health_generate(0.05)

    assert engine.engine_core.check_health_generate_async.await_count == 1


def make_weight_transfer_core(busy: bool) -> tuple[EngineCoreProc, Mock, Mock]:
    core = object.__new__(EngineCoreProc)
    core.vllm_config = VllmConfig(weight_transfer_config=WeightTransferConfig())
    core.has_work = Mock(return_value=busy)  # type: ignore[method-assign]
    core.scheduler = SimpleNamespace(pause_state=PauseState.UNPAUSED)
    collective_rpc, probe_forward = Mock(), Mock()
    core.model_executor = SimpleNamespace(
        is_sleeping=False,
        probe_forward=probe_forward,
        collective_rpc=collective_rpc,
    )
    core.set_weight_version("step-0")
    return core, collective_rpc, probe_forward


@pytest.mark.parametrize("busy", [False, True], ids=["idle", "busy"])
def test_generation_readiness_requires_committed_weights(busy):
    core, collective_rpc, probe_forward = make_weight_transfer_core(busy)

    def worker_rpc(method, *_args):
        if method == "finish_weight_update":
            return [None]
        assert method == "get_weight_update_state"
        # The worker finished; only the engine's version commit is pending.
        return ["committed"]

    collective_rpc.side_effect = worker_rpc
    engine = make_async_engine(OK)

    async def probe(_rank):
        return core.check_health_generate()

    engine.engine_core.check_health_generate_async.side_effect = probe
    app = FastAPI()
    app.include_router(health_router)
    app.state.engine_client = engine

    with TestClient(app) as client:
        assert client.get("/health_generate").status_code == 200
        probe_forward.reset_mock()

        core.finish_weight_update("step-1")
        assert core.get_weight_info() == ("step-0", "incomplete")
        response = client.get("/health_generate")
        assert response.status_code == 503
        assert response.json()["reason"] == "probe_failed"
        assert client.get("/health").status_code == 200
        probe_forward.assert_not_called()

        core.commit_weight_version("step-1")
        assert core.get_weight_info() == ("step-1", "committed")
        assert client.get("/health_generate").status_code == 200
        assert probe_forward.called == (not busy)


@pytest.mark.asyncio
async def test_weight_state_wait_can_outlive_readiness_timeout():
    """The caller times out without cancelling the in-flight worker query."""
    core, collective_rpc, probe_forward = make_weight_transfer_core(busy=True)
    engine = make_async_engine(OK)
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = Event()

    def worker_rpc(method, *_args):
        assert method == "get_weight_update_state"
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=10), "test did not release worker"
        return ["committed"]

    async def probe(_rank):
        # Stand in for the separate EngineCore process without blocking the
        # frontend's event loop. The probe and weight-state lookup are real.
        return await asyncio.to_thread(core.check_health_generate)

    collective_rpc.side_effect = worker_rpc
    engine.engine_core.check_health_generate_async.side_effect = probe
    try:
        with pytest.raises(EngineUnhealthyError) as exc_info:
            await engine.check_health_generate(0.05)
        assert exc_info.value.reason == "probe_timeout"
        await asyncio.wait_for(started.wait(), timeout=5)
        with pytest.raises(EngineUnhealthyError) as exc_info:
            await engine.check_health_generate(0.05)
        assert exc_info.value.reason == "probe_timeout"
        assert engine.engine_core.check_health_generate_async.await_count == 1
        probe_forward.assert_not_called()
    finally:
        release.set()
        if task := engine._health_probe_tasks.get(0):
            await asyncio.wait_for(task, timeout=5)
    collective_rpc.assert_called_once()
