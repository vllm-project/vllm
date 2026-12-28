# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for EngineCoreProc handling inputs while waiting for a step's output."""

import queue
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any
from unittest import mock

import pytest

from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.engine import core as engine_core
from vllm.v1.engine.core import DPEngineCoreProc, EngineCoreProc

ADD = EngineCoreRequestType.ADD
ABORT = EngineCoreRequestType.ABORT
UTILITY = EngineCoreRequestType.UTILITY
START_DP_WAVE = EngineCoreRequestType.START_DP_WAVE
EXECUTOR_FAILED = EngineCoreRequestType.EXECUTOR_FAILED
WAKEUP = EngineCoreRequestType.WAKEUP


class PollableFuture(Future):
    """Becomes done on the `ready_after`-th poll; on_poll is called first."""

    def __init__(
        self,
        ready_after: int,
        on_poll: Callable[[int], None] | None = None,
    ):
        super().__init__()
        self.ready_after = ready_after
        self.on_poll = on_poll
        self.polls = 0
        self.waits = 0

    def poll(self) -> bool:
        self.polls += 1
        if self.on_poll is not None:
            self.on_poll(self.polls)
        if self.polls >= self.ready_after and not self.done():
            self.set_result("output")
        return self.done()

    def wait_briefly(self, pending, deadline) -> None:
        self.waits += 1

    def result(self, timeout=None):
        # Stands in for blocking until the output arrives.
        if not self.done():
            self.set_result("output")
        return super().result(timeout)


def make_engine(handle: bool = True) -> tuple[EngineCoreProc, list[Any]]:
    """An EngineCoreProc with just the state used by input handling."""
    engine = object.__new__(EngineCoreProc)
    engine.input_queue = queue.Queue()
    engine._deferred_inputs = deque()
    engine.has_work = lambda: True
    handled: list[Any] = []
    if handle:

        def record(request_type: EngineCoreRequestType, request: Any) -> None:
            handled.append((request_type, request))

        engine._handle_client_request = record
    return engine, handled


def test_adds_and_aborts_are_handled_while_waiting():
    engine, handled = make_engine()

    def on_poll(n: int) -> None:
        if n == 2:
            engine.input_queue.put((ADD, "a"))
        elif n == 4:
            engine.input_queue.put((ABORT, ["a"]))
            engine.input_queue.put((WAKEUP, None))

    future = PollableFuture(ready_after=10, on_poll=on_poll)
    assert engine._wait_for_output(future) == "output"
    assert future.polls == 10
    assert handled == [(ADD, "a"), (ABORT, ["a"]), (WAKEUP, None)]
    assert not engine._deferred_inputs


@pytest.mark.parametrize("barrier", [UTILITY, START_DP_WAVE])
def test_other_inputs_and_those_after_them_wait_for_step(barrier):
    engine, handled = make_engine()
    inputs = [(ADD, "a"), (ABORT, ["x"]), (barrier, "u"), (ADD, "b"), (ABORT, ["a"])]
    for req in inputs:
        engine.input_queue.put(req)

    future = PollableFuture(ready_after=1000)
    assert engine._wait_for_output(future) == "output"
    # Stopped polling at the first input that can't be handled during the step.
    assert future.polls < 10
    assert handled == inputs[:2]
    assert list(engine._deferred_inputs) == [inputs[2]]

    # After the step, the remaining inputs are handled in their original order.
    engine._process_input_queue()
    assert handled == inputs
    assert not engine._deferred_inputs
    assert engine.input_queue.empty()


def test_executor_failure_raises_while_waiting():
    engine, _ = make_engine(handle=False)
    engine.input_queue.put((EXECUTOR_FAILED, b""))
    with pytest.raises(RuntimeError, match="Executor failed"):
        engine._wait_for_output(PollableFuture(ready_after=1000))


def test_future_without_poll_blocks_for_result():
    engine, handled = make_engine()
    engine.input_queue.put((ADD, "a"))
    future: Future = Future()
    future.set_result("output")
    assert engine._wait_for_output(future) == "output"
    assert handled == []
    assert engine.input_queue.qsize() == 1


def test_blocks_for_output_after_spin_period():
    """Once the spin period has passed, pending inputs are still handled, then
    the wait blocks for the output rather than busy-looping."""
    engine, handled = make_engine()
    engine.input_queue.put((ADD, "a"))
    future = PollableFuture(ready_after=1000)
    with mock.patch.object(engine_core, "_INPUT_SPIN_DURATION_S", 0.0):
        assert engine._wait_for_output(future) == "output"
    assert future.waits == 0
    assert future.polls == 2
    assert handled == [(ADD, "a")]


def test_stop_on_add_returns_at_first_add():
    """With a free batch-queue slot, the wait returns as soon as a request is added
    (aborts don't stop it), leaving the step's output to be collected later."""
    engine, handled = make_engine()

    def on_poll(n: int) -> None:
        if n == 2:
            engine.input_queue.put((ABORT, ["x"]))
        elif n == 4:
            engine.input_queue.put((ADD, "a"))
            engine.input_queue.put((ADD, "b"))

    future = PollableFuture(ready_after=1000, on_poll=on_poll)
    assert engine._handle_inputs_while_waiting(future, stop_on_add=True)
    assert not future.done()
    assert handled == [(ABORT, ["x"]), (ADD, "a")]
    assert engine.input_queue.qsize() == 1

    # A request arriving after the spin period still stops the wait.
    engine, handled = make_engine()

    def on_late_poll(n: int) -> None:
        if n == 5:
            engine.input_queue.put((ADD, "c"))

    future = PollableFuture(ready_after=1000, on_poll=on_late_poll)
    with mock.patch.object(engine_core, "_INPUT_SPIN_DURATION_S", 0.0):
        assert engine._handle_inputs_while_waiting(future, stop_on_add=True)
    assert future.waits == 0
    assert handled == [(ADD, "c")]

    # Output ready before any request arrives.
    engine, handled = make_engine()
    assert not engine._handle_inputs_while_waiting(
        PollableFuture(ready_after=3), stop_on_add=True
    )


@pytest.mark.parametrize(
    ("block_input", "eep_progressed", "expect_sleep"),
    [
        pytest.param(False, False, True, id="nonblocking-idle-sleeps"),
        pytest.param(False, True, False, id="eep-progress-skips-sleep"),
        pytest.param(True, False, False, id="blocking-idle-skips-sleep"),
    ],
)
def test_dp_engine_core_idle_nonblocking_loop_yields(
    block_input: bool,
    eep_progressed: bool,
    expect_sleep: bool,
):
    """When DPEngineCoreProc is idle with non-blocking input polling (e.g.
    waiting on async Elastic EP prepare/sync), the loop yields briefly instead
    of busy-spinning at 100% CPU."""
    core = object.__new__(DPEngineCoreProc)
    core.enable_fault_tolerance = False
    core.engines_running = False
    core.process_input_queue_block = block_input
    core.input_queue = queue.Queue()
    core.aborts_queue = queue.Queue()
    core._deferred_inputs = deque()
    core.deferred_step = None
    core.publish_dp_lb_stats = False
    core.scheduler = mock.MagicMock()
    core.scheduler.has_unfinished_requests.return_value = False
    core.scheduler.has_requests.return_value = False
    core.batch_queue = None

    eep_state = mock.MagicMock()
    eep_state.commit_requested = False
    eep_state.is_ready_for_switch.return_value = False
    eep_state.is_complete.return_value = False
    eep_state.progress.return_value = eep_progressed
    core.eep_scaling_state = None if block_input else eep_state

    # Run 3 idle loop iterations, then stop.
    iterations = iter([True, True, True, False])
    core._handle_shutdown = lambda: next(iterations)
    core._process_input_queue = lambda: None
    core._process_engine_step = lambda: False

    with (
        mock.patch.object(engine_core.time, "sleep") as sleep_mock,
        pytest.raises(SystemExit),
    ):
        core.run_busy_loop()

    if expect_sleep:
        assert sleep_mock.call_count == 3
        sleep_mock.assert_called_with(engine_core._INPUT_POLL_INTERVAL_S)
    else:
        sleep_mock.assert_not_called()
