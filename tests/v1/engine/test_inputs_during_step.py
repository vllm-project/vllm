# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for EngineCoreProc handling inputs while waiting for a step's output."""

import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest

import vllm.envs as envs
from vllm.utils import wait_slice
from vllm.utils.wait_slice import DeadlineSlice, slice_seconds
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.engine import core as engine_core
from vllm.v1.engine.core import EngineCoreProc, EngineShutdownState
from vllm.v1.metrics.stats import SchedulerStats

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

    def wait_briefly(self, pending, deadline, doorbell=None) -> None:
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


class DoorbellFuture(PollableFuture):
    """Records the doorbell that _wait_for_output passes to wait_briefly."""

    def __init__(self, ready_after: int):
        super().__init__(ready_after)
        self.doorbells: list[Any] = []

    def wait_briefly(self, pending, deadline, doorbell=None) -> None:
        self.waits += 1
        self.doorbells.append(doorbell)


@pytest.mark.parametrize("backend", ["stock", "auto"])
def test_input_queue_has_a_doorbell_only_with_the_futex_backend(monkeypatch, backend):
    from vllm.distributed.device_communicators.shm_doorbell import DoorbellQueue
    from vllm.distributed.device_communicators.shm_utils import (
        resolve_shm_wait_backend,
    )

    monkeypatch.setenv("VLLM_SHM_WAIT_BACKEND", backend)
    envs.disable_envs_cache()
    input_queue = engine_core._new_input_queue()
    futex = resolve_shm_wait_backend(backend)[0] == "futex"
    assert isinstance(input_queue, DoorbellQueue) is futex
    assert futex or type(input_queue) is queue.Queue  # stock: queue.Queue's peeks


def test_input_queue_peeks_without_its_mutex():
    """With the futex backend (a DoorbellQueue, a SnapshotQueue), empty() and
    qsize() answer while another thread holds the mutex (a put or get in
    progress): the engine loop's checks never wait for it."""
    import threading

    from vllm.distributed.device_communicators.shm_doorbell import DoorbellQueue

    input_queue = DoorbellQueue(mock.Mock())
    input_queue.put((ADD, "a"))
    peeks: list[Any] = []
    with input_queue.mutex:
        peek = threading.Thread(
            target=lambda: peeks.extend((input_queue.empty(), input_queue.qsize()))
        )
        peek.start()
        peek.join(timeout=5)
        assert not peek.is_alive(), "empty() or qsize() waited for the mutex"
    assert peeks == [False, 1]
    assert input_queue.get_nowait() == (ADD, "a")
    assert input_queue.empty() and input_queue.qsize() == 0


class SliceFuture(DoorbellFuture):
    """Also records each wait's deadline; on_poll is called on every poll."""

    def __init__(self, ready_after: int, on_poll: Callable[[int], None] | None = None):
        super().__init__(ready_after)
        self.on_poll = on_poll
        self.deadlines: list[float] = []

    def wait_briefly(self, pending, deadline, doorbell=None) -> None:
        super().wait_briefly(pending, deadline, doorbell)
        self.deadlines.append(deadline)


@pytest.mark.parametrize(
    ("slice_s", "deadline"), [(0.02, 100.02), (0.0, 101.0), (1.0, 101.0)]
)
def test_doorbell_park_lasts_at_most_one_slice(slice_s, deadline):
    """While a step runs, each park ends within the slice and the wait parks
    again, so the waiting CPU's next timer is never further off than the
    slice. With 0, one park lasts until the end of the input window."""
    from vllm.distributed.device_communicators.shm_doorbell import DoorbellQueue

    engine, _ = make_engine()
    engine.input_queue = DoorbellQueue(mock.Mock())
    engine._step_wait_slice = DeadlineSlice(slice_s)
    future = SliceFuture(ready_after=4)
    with mock.patch.object(engine_core.time, "monotonic", return_value=100.0):
        assert engine._wait_for_output(future) == "output"
    assert future.deadlines == pytest.approx([deadline] * 3)
    assert future.doorbells == [engine.input_queue.doorbell] * 3


def test_last_slice_ends_with_the_input_window():
    from vllm.distributed.device_communicators.shm_doorbell import DoorbellQueue

    clock = [100.0]

    def on_poll(n: int) -> None:
        # The second park starts 10 ms before the window ends; at the third
        # poll the window is over, and the wait blocks for the output.
        clock[0] = {1: 100.0, 2: 100.99, 3: 101.0}[n]

    engine, _ = make_engine()
    engine.input_queue = DoorbellQueue(mock.Mock())
    engine._step_wait_slice = DeadlineSlice(0.02)
    future = SliceFuture(ready_after=1000, on_poll=on_poll)
    with mock.patch.object(engine_core.time, "monotonic", side_effect=lambda: clock[0]):
        assert engine._wait_for_output(future) == "output"
    assert future.deadlines == pytest.approx([100.02, 101.0])
    assert future.polls == 3


def test_no_slice_without_a_doorbell():
    """Without a doorbell (the stock backend) the wait spins, and a spinning
    CPU does not idle: it waits until the end of the input window as before."""
    engine, _ = make_engine()
    engine._step_wait_slice = DeadlineSlice(0.02)
    future = SliceFuture(ready_after=3)
    with mock.patch.object(engine_core.time, "monotonic", return_value=100.0):
        assert engine._wait_for_output(future) == "output"
    assert future.deadlines == [101.0] * 2
    assert future.doorbells == [None] * 2


@pytest.mark.parametrize(
    ("value", "slice_s"), [(None, 0.008), ("auto", 0.008), ("off", 0.0)]
)
def test_step_wait_slice_setting(monkeypatch, value, slice_s):
    """The default, auto, is the slice policy's step slice (here pinned to a 16 ms
    deepest idle state's 8 ms); off is no slice."""
    monkeypatch.setattr(
        wait_slice,
        "default_slice_bounds",
        lambda: wait_slice.SliceBounds(0.008, 0.014, "a 16 ms state"),
    )
    if value is None:
        monkeypatch.delenv("VLLM_ENGINE_STEP_WAIT_SLICE", raising=False)
    else:
        monkeypatch.setenv("VLLM_ENGINE_STEP_WAIT_SLICE", value)
    # An engine started earlier in this process may have cached the settings.
    envs.disable_envs_cache()
    assert slice_seconds("VLLM_ENGINE_STEP_WAIT_SLICE") == pytest.approx(slice_s)


class OutputReader:
    """An executor that says whether its step output reader is remote."""

    def __init__(self, remote: bool):
        self.step_output_reader_is_remote = remote


@pytest.mark.parametrize(
    ("executor", "slice_s"),
    [(OutputReader(False), 0.02), (OutputReader(True), 0.0), (object(), 0.02)],
)
def test_step_wait_slice_follows_the_output_reader(executor, slice_s):
    """A remote output reader (a socket poll, multi-node) polls once per wait,
    without a slice; an executor that does not say is local."""
    chosen = EngineCoreProc._step_wait_slice_for(executor, 0.02)
    assert chosen.slice_s == pytest.approx(slice_s)


@pytest.mark.parametrize("backend", ["stock", "auto"])
def test_wakeup_events_need_the_futex_backend(monkeypatch, backend):
    """An idle engine core sleeps until an input arrives only with the futex
    backend's input queue (a doorbell): VLLM_SHM_WAIT_BACKEND=stock, and auto
    where futex can't run, keep the timed polling."""
    from vllm.distributed.device_communicators.shm_utils import (
        resolve_shm_wait_backend,
    )

    monkeypatch.setenv("VLLM_SHM_WAIT_BACKEND", backend)
    envs.disable_envs_cache()
    futex = resolve_shm_wait_backend(backend)[0] == "futex"
    inputs = engine_core._new_input_queue()
    assert engine_core._wakeup_events_enabled(inputs) is futex


def make_idle_engine(wakeup_events: bool, idle_until_wakeup: bool):
    """An EngineCoreProc whose steps run nothing while requests are pending."""
    engine = object.__new__(EngineCoreProc)
    engine.input_queue = queue.Queue()
    engine._deferred_inputs = deque()
    engine._wakeup_events = wakeup_events
    engine.shutdown_state = EngineShutdownState.RUNNING
    engine.scheduler = mock.Mock()
    engine.scheduler.has_requests.return_value = True
    engine.scheduler.is_idle_until_wakeup.return_value = idle_until_wakeup
    engine.step_fn = lambda: ({}, False)
    engine.output_queue = queue.Queue()
    engine.post_step = lambda model_executed: None
    engine.vllm_config = SimpleNamespace(
        observability_config=SimpleNamespace(enable_logging_iteration_details=False)
    )
    return engine


def test_idle_engine_sleeps_until_an_input_arrives():
    """Only grammar compilations (or streaming input) are pending: the engine
    sleeps until something is posted to its input queue, not 1 ms at a time."""
    engine = make_idle_engine(wakeup_events=True, idle_until_wakeup=True)
    threading.Timer(0.1, engine.input_queue.put, args=((WAKEUP, None),)).start()
    start = time.monotonic()
    assert engine._process_engine_step() is False
    assert time.monotonic() - start >= 0.09
    # Handled at the next _process_input_queue(), after earlier deferred inputs.
    assert list(engine._deferred_inputs) == [(WAKEUP, None)]
    assert engine.input_queue.empty()


@pytest.mark.parametrize("details", [True, False])
def test_idle_engine_reports_its_sleep_and_its_resume(details):
    """With --enable-logging-iteration-details, a sleep until an input arrives
    is reported as idle, and the next input loop reports the resume, as for a
    streaming session that waits for input. Without the flag nothing is sent."""
    engine = make_idle_engine(wakeup_events=True, idle_until_wakeup=True)
    engine.vllm_config.observability_config.enable_logging_iteration_details = details
    engine.scheduler.make_stats = SchedulerStats
    engine.has_work = lambda: True
    engine.input_queue.put((WAKEUP, None))
    with mock.patch.object(
        engine.input_queue, "get", wraps=engine.input_queue.get
    ) as get:
        assert engine._process_engine_step() is False
    get.assert_called_once_with()
    sleeping = [o.scheduler_stats.engine_idle for _, o in engine.output_queue.queue]
    engine._process_input_queue()
    reports = [o.scheduler_stats.engine_idle for _, o in engine.output_queue.queue]
    assert sleeping == ([True] if details else [])
    assert reports == ([True, False] if details else [])


def test_idle_engine_does_not_sleep_with_a_deferred_input():
    """A UTILITY call deferred during an empty step is handled next: the
    engine does not block in the input queue until an unrelated input comes."""
    engine = make_idle_engine(wakeup_events=True, idle_until_wakeup=True)
    engine._deferred_inputs.append((UTILITY, "u"))
    with (
        mock.patch.object(
            engine.input_queue, "get", side_effect=AssertionError("blocked")
        ),
        mock.patch.object(engine_core.time, "sleep") as sleep,
    ):
        assert engine._process_engine_step() is False
    sleep.assert_not_called()
    assert list(engine._deferred_inputs) == [(UTILITY, "u")]


def test_idle_engine_does_not_sleep_after_shutdown_is_requested():
    """A shutdown whose wake-up was taken during a step is seen before the
    engine blocks in the input queue until an unrelated input comes."""
    engine = make_idle_engine(wakeup_events=True, idle_until_wakeup=True)
    engine.shutdown_state = EngineShutdownState.REQUESTED
    with mock.patch.object(
        engine.input_queue, "get", side_effect=AssertionError("blocked")
    ):
        assert engine._process_engine_step() is False


@pytest.mark.parametrize(
    "wakeup_events, idle_until_wakeup", [(True, False), (False, True)]
)
@pytest.mark.parametrize("where", ["queued", "deferred"])
def test_engine_with_pollable_work_skips_its_short_sleep_when_an_input_waits(
    wakeup_events, idle_until_wakeup, where
):
    """The engine checks for inputs last, just before its 1 ms sleep: an input
    already queued, or deferred during the step, is handled at once."""
    engine = make_idle_engine(wakeup_events, idle_until_wakeup)
    if where == "queued":
        engine.input_queue.put((ADD, "a"))
    else:
        engine._deferred_inputs.append((UTILITY, "u"))
    with mock.patch.object(engine_core.time, "sleep") as sleep:
        assert engine._process_engine_step() is False
    sleep.assert_not_called()
    # The input is left for the regular input handling.
    if where == "queued":
        assert engine.input_queue.get_nowait() == (ADD, "a")
        assert not engine._deferred_inputs
    else:
        assert list(engine._deferred_inputs) == [(UTILITY, "u")]
        assert engine.input_queue.empty()


@pytest.mark.parametrize(
    "wakeup_events, idle_until_wakeup", [(True, False), (False, True)]
)
def test_engine_with_pollable_work_keeps_its_short_sleep(
    wakeup_events, idle_until_wakeup
):
    """With no input waiting the engine sleeps 1 ms, as before. An input that
    arrives during that sleep stays queued for the regular input handling."""
    engine = make_idle_engine(wakeup_events, idle_until_wakeup)

    def arrive_during_sleep(_seconds):
        engine.input_queue.put((ADD, "a"))

    with mock.patch.object(
        engine_core.time, "sleep", side_effect=arrive_during_sleep
    ) as sleep:
        assert engine._process_engine_step() is False
    sleep.assert_called_once_with(0.001)
    assert engine.input_queue.get_nowait() == (ADD, "a")
    assert not engine._deferred_inputs


@pytest.mark.parametrize(
    "wakeup_events, idle_until_wakeup", [(True, False), (False, True)]
)
def test_engine_with_pollable_work_waits_on_its_input_queue(
    wakeup_events, idle_until_wakeup
):
    """With a doorbell (the futex backend), the 1 ms wait is the input queue's
    own: a put during it ends it, and without input it lasts at most 1 ms."""
    from vllm.distributed.device_communicators.shm_doorbell import DoorbellQueue

    engine = make_idle_engine(wakeup_events, idle_until_wakeup)
    engine.input_queue = DoorbellQueue(mock.Mock())
    with (
        mock.patch.object(engine.input_queue, "wait_for_put") as wait,
        mock.patch.object(engine_core.time, "sleep") as sleep,
    ):
        assert engine._process_engine_step() is False
    wait.assert_called_once_with(0.001)
    sleep.assert_not_called()
