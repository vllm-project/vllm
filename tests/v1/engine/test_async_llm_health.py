# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for `/health_generate`: the EngineCore decides each rank's
health state, and AsyncLLM aggregates the ranks into one answer."""

import asyncio
import contextlib
import queue
from collections import deque
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from vllm.v1.core.sched.interface import PauseState
from vllm.v1.engine import EngineCoreRequestType, EngineHealthState
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.core import (
    DPEngineCoreProc,
    EngineCoreProc,
    EngineShutdownState,
)
from vllm.v1.engine.core_client import AsyncMPClient
from vllm.v1.engine.exceptions import EngineSleepingError, EngineUnhealthyError

OK = EngineHealthState.OK
BUSY = EngineHealthState.BUSY
SLEEPING = EngineHealthState.SLEEPING


class FakeClock:
    def __init__(self, monkeypatch: pytest.MonkeyPatch):
        self.now = 1000.0
        monkeypatch.setattr("vllm.v1.engine.core.time.monotonic", lambda: self.now)


def make_core(
    core_cls=EngineCoreProc,
    *,
    has_requests: bool = False,
    has_unfinished_requests: bool | None = None,
    paused: bool = False,
    asleep: bool = False,
) -> EngineCoreProc:
    core = object.__new__(core_cls)
    core.scheduler = SimpleNamespace(
        pause_state=PauseState.PAUSED_ALL if paused else PauseState.UNPAUSED,
        has_requests=Mock(return_value=has_requests),
        has_unfinished_requests=Mock(
            return_value=(
                has_requests
                if has_unfinished_requests is None
                else has_unfinished_requests
            )
        ),
    )
    core.engines_running = False
    core.batch_queue = None
    core.model_executor = SimpleNamespace(is_sleeping=asleep, probe_forward=Mock())
    core.step_fn = Mock(return_value=({}, False))
    core.post_step = Mock()  # type: ignore[method-assign]
    core._was_busy = False
    core._last_progress_at = 0.0
    return core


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
    core = make_core(core_cls, has_requests=busy, paused=paused, asleep=asleep)

    assert core.check_health_generate()[0] == expected
    assert core.model_executor.probe_forward.called == probed


@pytest.mark.parametrize("paused", [False, True])
def test_engine_stall_clock_restarts_when_engine_becomes_busy(
    monkeypatch: pytest.MonkeyPatch, paused: bool
):
    """Time spent idle or paused is not a stall, even when the probe arrives
    in the same input batch as the request that makes the engine busy."""
    clock = FakeClock(monkeypatch)
    core = make_core(has_requests=paused, paused=paused)
    core._update_progress_clock()

    clock.now += 3600
    scheduler: Any = core.scheduler
    scheduler.has_requests.return_value = True
    scheduler.pause_state = PauseState.UNPAUSED

    assert core.check_health_generate() == (BUSY, 0.0)


def test_engine_stall_clock_ignores_wait_after_deferred_pause(
    monkeypatch: pytest.MonkeyPatch,
):
    """A pause deferred during a step empties the engine; the time the loop
    then waits for input is not a stall once a new request arrives."""
    clock = FakeClock(monkeypatch)
    core = make_core(has_requests=True)
    core._update_progress_clock()
    scheduler: Any = core.scheduler

    def handle(request_type, request):
        if request == "pause":
            scheduler.has_requests.return_value = False
        else:
            clock.now += 600
            scheduler.has_requests.return_value = True

    core._handle_client_request = handle  # type: ignore[method-assign]
    core._deferred_inputs = deque([(EngineCoreRequestType.UTILITY, "pause")])
    core.input_queue = queue.Queue()
    core.input_queue.put((EngineCoreRequestType.ADD, "add"))
    core.aborts_queue = queue.Queue()
    core.process_input_queue_block = True
    core.shutdown_state = EngineShutdownState.RUNNING
    core._idle_state_callbacks = []

    core._process_input_queue()

    assert core.check_health_generate() == (BUSY, 0.0)


@pytest.mark.parametrize(
    ("model_executed", "has_unfinished_requests", "since_progress_s"),
    [
        pytest.param(True, True, 30.0, id="scheduled-tokens"),
        pytest.param(False, True, 120.0, id="no-tokens-scheduled"),
        pytest.param(False, False, 30.0, id="connector-cleanup-only"),
    ],
)
def test_engine_step_progress(
    monkeypatch: pytest.MonkeyPatch,
    model_executed: bool,
    has_unfinished_requests: bool,
    since_progress_s: float,
):
    """Steps that run the model or leave only connector cleanup are progress;
    steps that schedule nothing while requests wait are not."""
    clock = FakeClock(monkeypatch)
    core = make_core(has_requests=True, has_unfinished_requests=has_unfinished_requests)
    core.step_fn = Mock(return_value=({}, model_executed))

    for _ in range(4):
        core._process_engine_step()
        clock.now += 30

    assert core.check_health_generate() == (BUSY, since_progress_s)


def test_encoder_only_batch_queue_steps_count_as_progress(
    monkeypatch: pytest.MonkeyPatch,
):
    """Encoder-only steps never report model_executed; scheduled tokens still
    count as progress."""
    clock = FakeClock(monkeypatch)
    core = make_core(has_requests=True)
    core.is_mm_encoder_only = True
    core.is_pooling_model = False
    core.num_executed_steps = 0
    core.deferred_step = None
    core.batch_queue = deque()
    core.batch_queue_size = 2
    core._should_throttle_prefills = Mock(return_value=False)  # type: ignore[method-assign]
    core.log_error_detail = Mock(  # type: ignore[method-assign]
        return_value=contextlib.nullcontext()
    )
    scheduler: Any = core.scheduler
    scheduler.should_schedule = Mock(return_value=True)
    scheduler.schedule = Mock(
        return_value=SimpleNamespace(total_num_scheduled_tokens=8)
    )
    core.model_executor.execute_model = Mock()
    core.step_fn = core.step_with_batch_queue

    for _ in range(4):
        core.batch_queue.clear()
        core._process_engine_step()
        clock.now += 30

    assert core.check_health_generate() == (BUSY, 30.0)


def make_async_engine(*rank_results) -> AsyncLLM:
    """AsyncLLM whose engine rank `i` answers the probe with
    `rank_results[i]`: a health state, a `(state, seconds since progress)`
    pair, an exception, or `None` to hang."""

    async def probe(rank: int, *_args):
        result = rank_results[rank]
        if result is None:
            await asyncio.Future()
        if isinstance(result, BaseException):
            raise result
        return result if isinstance(result, tuple) else (result, 0.0)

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
        pytest.param([BUSY, (BUSY, 61.0)], "stalled", [1], id="one-dp-rank-stalled"),
        pytest.param([BUSY, None], "probe_timeout", [1], id="one-dp-rank-hung"),
        pytest.param(
            [(BUSY, 61.0), None], "stalled", [0], id="stalled-before-probe-timeout"
        ),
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
        await engine.check_health_generate(0.05, stall_timeout_s=60)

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
        return OK, 0.0

    engine = make_async_engine(OK)
    engine.engine_core.check_health_generate_async.side_effect = probe

    for _ in range(2):
        with pytest.raises(EngineUnhealthyError, match="timed out"):
            await engine.check_health_generate(0.05)
    finish.set()
    await engine.check_health_generate(0.05)

    assert engine.engine_core.check_health_generate_async.await_count == 1


@pytest.mark.asyncio
async def test_stall_timeout_is_per_caller():
    """The EngineCore reports how long a busy rank has made no progress, and
    each caller applies its own stall timeout to the shared probe."""
    engine = make_async_engine((BUSY, 61.0))

    await engine.check_health_generate(0.05, stall_timeout_s=120)
    await engine.check_health_generate(0.05, stall_timeout_s=0)
    with pytest.raises(EngineUnhealthyError, match="no progress"):
        await engine.check_health_generate(0.05, stall_timeout_s=60)


@pytest.mark.asyncio
async def test_async_client_decodes_health_reply():
    """The utility reply arrives as a msgpack list, not a tuple of the enum."""
    client = object.__new__(AsyncMPClient)
    client._call_utility_async = AsyncMock(return_value=["busy", 61.5])

    assert await client.check_health_generate_async(1) == (BUSY, 61.5)
    client._call_utility_async.assert_awaited_once_with(
        "check_health_generate", engine=b"\x01\x00"
    )
