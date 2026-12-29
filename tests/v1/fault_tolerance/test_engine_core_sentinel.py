# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for EngineCoreSentinel fault handling."""

import queue
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from concurrent.futures import Future
from datetime import timedelta
from types import SimpleNamespace
from typing import Literal
from unittest.mock import MagicMock

import pytest
from torch.distributed import HashStore, PrefixStore

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.config import FaultToleranceConfig, ParallelConfig
from vllm.distributed import utils as dist_utils
from vllm.distributed.kv_transfer.kv_connector.utils import KVConnectorOutput
from vllm.distributed.utils import init_gloo_process_group
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.engine import (
    FT_STATUS_CALL_ID,
    EngineCoreRequestType,
    EngineStatusType,
    FinishReason,
    UtilityOutput,
)
from vllm.v1.engine.core import DPEngineCoreProc, EngineCoreProc, EngineShutdownState
from vllm.v1.fault_tolerance.engine_core_sentinel import (
    EngineCoreSentinel,
    fault_tolerant_wrapper,
)
from vllm.v1.outputs import ModelRunnerOutput

# engine_recovery_timeout_sec of the engines below.
TIMEOUT_S = 3
# Bound on any wait for a test condition.
WAIT_S = 30
DEAD_ENDING = (FinishReason.ERROR, "engine_dead", True)
DEAD_MESSAGE = "The engine failed and cannot recover. Please retry on another instance."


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


class _Executor:
    """Executor whose workers carry out every command. fail() is what its
    worker monitor calls when a worker dies."""

    def __init__(self, input_queue: queue.Queue):
        self.is_failed = False
        self.failure_callback = lambda: input_queue.put_nowait(
            (EngineCoreRequestType.EXECUTOR_FAILED, b"")
        )
        self.on_command: Callable[[str], None] = lambda instruction: None

    def register_failure_callback(self, callback: Callable[[], None]) -> None:
        self.failure_callback = callback

    def fail(self) -> None:
        self.is_failed = True
        self.failure_callback()

    def collective_rpc(self, method, timeout=None, args: tuple = (), kwargs=None):
        instruction = args[0].instruction
        self.on_command(instruction)
        return [{"mask": [0, 0]}] if instruction == "query_mask" else [None]


def _workers_failed(instruction: str) -> None:
    raise RuntimeError("workers failed")


def _make_engine(
    monkeypatch, policy: Literal["recompute", "fail"] = "recompute", dp_size: int = 1
) -> tuple[EngineCoreProc, _Executor, list[str]]:
    """An engine core with a real scheduler and sentinel, holding two
    requests in its step. Returns the engine, its executor and the request
    IDs."""
    # The busy loop marks the process steady; keep that out of other tests.
    monkeypatch.setattr(dist_utils, "_steady_state_entered", False)
    scheduler = create_scheduler()
    for request in create_requests(num_requests=2):
        scheduler.add_request(request)
    scheduler.schedule()
    engine: EngineCoreProc
    if dp_size > 1:
        dp_engine = object.__new__(DPEngineCoreProc)
        # The group of the survivors: this engine alone.
        dp_engine.dp_store = HashStore()
        dp_engine.dp_group = init_gloo_process_group(
            PrefixStore("dp", dp_engine.dp_store), 0, 1, timedelta(seconds=30)
        )
        engine = dp_engine
    else:
        engine = object.__new__(EngineCoreProc)
    engine.engine_index = 0
    engine.scheduler = scheduler
    engine.vllm_config = scheduler.vllm_config
    engine.input_queue = queue.Queue()
    engine.output_queue = queue.Queue()
    engine._deferred_inputs = deque()
    engine.batch_queue = None
    engine.shutdown_state = EngineShutdownState.RUNNING
    engine.reject_new_requests = False
    engine.enable_fault_tolerance = True
    executor = _Executor(engine.input_queue)
    engine.model_executor = executor
    ft_config = FaultToleranceConfig(
        engine_recovery_timeout_sec=TIMEOUT_S, request_failure_policy=policy
    )
    engine.ft_sentinel = EngineCoreSentinel(
        engine,
        ParallelConfig(data_parallel_size=dp_size, fault_tolerance_config=ft_config),
    )
    return engine, executor, list(scheduler.requests)


def _run_engine(engine: EngineCoreProc) -> tuple[threading.Thread, dict]:
    """Run the fault-tolerant busy loop on its own thread. Its first step
    fails; a resumed loop exits."""
    outcome: dict = {"started": time.monotonic()}

    def busy_loop(engine: EngineCoreProc) -> None:
        if "faulted" in outcome:
            outcome["resumed"] = time.monotonic()
            raise SystemExit
        outcome["faulted"] = time.monotonic()
        raise RuntimeError("step failed")

    def run() -> None:
        try:
            fault_tolerant_wrapper(busy_loop)(engine)
        except BaseException as exc:
            outcome["raised"] = exc
            outcome["exited"] = time.monotonic()

    thread = threading.Thread(target=run, name="busy-loop", daemon=True)
    thread.start()
    return thread, outcome


def _send_command(
    engine: EngineCoreProc, instruction: str, params: dict | None = None
) -> threading.Thread:
    """Deliver an FT command as the input thread does; its result has call
    id 1."""
    command = {"instruction": instruction, "params": params or {}, "request_id": "r1"}
    thread = threading.Thread(
        target=engine.ft_sentinel.handle_command,
        args=(0, 1, command),
        name="input",
        daemon=True,
    )
    thread.start()
    return thread


def _wait_until(
    condition: Callable[[], bool],
    what: str,
    busy_loop: threading.Thread | None = None,
) -> None:
    deadline = time.monotonic() + WAIT_S
    while not condition():
        assert busy_loop is None or busy_loop.is_alive(), (
            f"engine exited while waiting for {what}"
        )
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.01)


class _Outputs:
    """What the engine has sent its clients so far."""

    def __init__(self, engine: EngineCoreProc):
        self._queue = engine.output_queue
        self.endings: defaultdict[str, list[tuple]] = defaultdict(list)
        self.statuses: list[str] = []
        self.utility: dict[int, UtilityOutput] = {}

    def poll(self) -> "_Outputs":
        while True:
            try:
                _, outputs = self._queue.get_nowait()
            except queue.Empty:
                return self
            for output in outputs.outputs:
                error = output.error
                self.endings[output.request_id].append(
                    (
                        output.finish_reason,
                        error and error.code,
                        error and error.retryable,
                    )
                )
            utility = outputs.utility_output
            if utility is None:
                continue
            if utility.call_id == FT_STATUS_CALL_ID:
                self.statuses.append(utility.result.result["status"])
            else:
                self.utility[utility.call_id] = utility


def _queue_late_inputs(engine: EngineCoreProc) -> None:
    """Queue what can still reach a faulted engine: a new request, a KV
    cleanup marker and a utility call with call id 7."""
    late, marker = create_requests(num_requests=2, req_ids=["late", "marker"])
    marker.abort_immediately = True
    for request in (late, marker):
        engine.input_queue.put_nowait((EngineCoreRequestType.ADD, (request, 0)))
    utility_call = (0, 7, "is_sleeping", ())
    engine.input_queue.put_nowait((EngineCoreRequestType.UTILITY, utility_call))


def _executor_fails(engine, executor: _Executor, outputs: _Outputs) -> None:
    executor.fail()


def _executor_fails_during_retry(
    engine, executor: _Executor, outputs: _Outputs
) -> None:
    """The executor fails during a retry whose command and vote still
    succeed: the retry fails, and the busy loop stays off the scheduler until
    it returns."""
    release = threading.Event()

    def worker_dies(instruction: str) -> None:
        executor.fail()
        release.wait(WAIT_S)

    executor.on_command = worker_dies
    retry = _send_command(engine, "retry")
    _wait_until(lambda: engine.ft_sentinel.status_type == EngineStatusType.DEAD, "DEAD")
    # The retry owns the scheduler until it returns. Hold it longer than the
    # exit-time check's 1 s slack, so a window restarted after the retry
    # returns fails it.
    hold_until = time.monotonic() + 1.5
    while time.monotonic() < hold_until:
        assert not outputs.poll().endings
        time.sleep(0.01)
    release.set()
    retry.join(WAIT_S)
    assert outputs.poll().utility[1].result.result["success"] is False


def _scale_down_vote_fails(engine, executor: _Executor, outputs: _Outputs) -> None:
    executor.on_command = _workers_failed
    _send_command(engine, "scale_down", {"removed_dp_ranks": [1]})


@pytest.mark.parametrize(
    ("dp_size", "before_fault", "while_unhealthy"),
    [
        pytest.param(1, _executor_fails, None, id="executor-failed-before-fault"),
        pytest.param(1, None, _executor_fails, id="executor-failed-while-unhealthy"),
        pytest.param(2, None, _scale_down_vote_fails, id="scale-down-vote-failed"),
        pytest.param(
            1, None, _executor_fails_during_retry, id="executor-failed-during-retry"
        ),
    ],
)
def test_dead_engine_fails_requests_at_once(
    monkeypatch, dp_size, before_fault, while_unhealthy
):
    """A DEAD engine ends the requests it holds, and new ones, with a
    retryable error at once. It exits only at the recovery timeout, so the
    controller can read DEAD until then."""
    engine, executor, held = _make_engine(monkeypatch, dp_size=dp_size)
    sentinel = engine.ft_sentinel
    outputs = _Outputs(engine)
    # A utility call that arrived during the failed step, with call id 8.
    engine._deferred_inputs.append(
        (EngineCoreRequestType.UTILITY, (0, 8, "is_sleeping", ()))
    )
    if before_fault is not None:
        before_fault(engine, executor, outputs)
    busy_loop, outcome = _run_engine(engine)
    if while_unhealthy is not None:
        _wait_until(
            lambda: sentinel.status_type == EngineStatusType.UNHEALTHY, "UNHEALTHY"
        )
        while_unhealthy(engine, executor, outputs)

    _wait_until(
        lambda: all(outputs.poll().endings.get(req_id) for req_id in held),
        "the held requests to end",
        busy_loop,
    )
    _queue_late_inputs(engine)
    _wait_until(
        lambda: 7 in outputs.poll().utility, "the new inputs to be rejected", busy_loop
    )
    busy_loop.join(WAIT_S)

    outputs.poll()
    for req_id in [*held, "late"]:
        assert outputs.endings[req_id] == [DEAD_ENDING], req_id
    assert "marker" not in outputs.endings
    # Failed by the dead loop, not run.
    assert outputs.utility[7].failure_message == DEAD_MESSAGE
    assert outputs.utility[8].failure_message == DEAD_MESSAGE
    assert outputs.statuses[-1] == "dead"
    assert "healthy" not in outputs.statuses
    assert engine.scheduler.get_num_unfinished_requests() == 0
    assert "resumed" not in outcome
    assert str(outcome["raised"]) == "step failed"
    # The window is counted from the fault, not restarted when the dead loop starts.
    assert TIMEOUT_S <= outcome["exited"] - outcome["faulted"] < TIMEOUT_S + 1.0


@pytest.mark.parametrize("recovery", ["retry", "timeout"])
def test_unhealthy_engine_keeps_requests(monkeypatch, recovery):
    """Under the recompute policy an UNHEALTHY engine leaves its requests and
    new inputs alone: a retry resumes with them, and the timeout raises the
    original error."""
    engine, _, held = _make_engine(monkeypatch)
    sentinel = engine.ft_sentinel
    busy_loop, outcome = _run_engine(engine)
    _wait_until(lambda: sentinel.status_type == EngineStatusType.UNHEALTHY, "UNHEALTHY")
    _queue_late_inputs(engine)
    if recovery == "retry":
        _send_command(engine, "retry")
    busy_loop.join(WAIT_S)

    outputs = _Outputs(engine).poll()
    assert not outputs.endings
    assert 7 not in outputs.utility
    assert engine.input_queue.qsize() == 3
    assert engine.scheduler.get_num_unfinished_requests() == len(held)
    if recovery == "retry":
        assert outcome["resumed"] - outcome["started"] < TIMEOUT_S
        assert sentinel.status_type == EngineStatusType.HEALTHY
    else:
        assert str(outcome["raised"]) == "step failed"
        assert outcome["exited"] - outcome["started"] >= TIMEOUT_S


def test_fail_policy_aborts_requests_once(monkeypatch):
    """The fail policy aborts the held requests at the fault, and a DEAD
    engine ends them no second time."""
    engine, executor, held = _make_engine(monkeypatch, policy="fail")
    executor.fail()
    busy_loop, _ = _run_engine(engine)
    busy_loop.join(WAIT_S)

    outputs = _Outputs(engine).poll()
    for req_id in held:
        assert outputs.endings[req_id] == [(FinishReason.ABORT, None, None)]
