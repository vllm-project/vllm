# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc
import multiprocessing
import os
import queue
import signal
import sys
import threading
import time
import weakref
from collections import deque
from contextlib import contextmanager, suppress
from multiprocessing import shared_memory
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from tests.config_utils import create_test_vllm_config
from vllm.config import DeviceConfig, ParallelConfig
from vllm.platforms import current_platform
from vllm.v1.executor.multiproc_executor import (
    MultiprocExecutor,
    WorkerProc,
    _WorkerShutdownState,
)
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.worker.worker_base import WorkerBase


class _ExitWorkerLoop(RuntimeError):
    pass


class _RpcPayload:
    pass


class _PayloadLifetimeCheckingQueue:
    def __init__(self) -> None:
        self.payload_ref: weakref.ReferenceType[_RpcPayload] | None = None
        self.dequeue_count = 0

    def dequeue(self, *, indefinite: bool):
        assert indefinite
        self.dequeue_count += 1
        if self.dequeue_count == 1:
            payload = _RpcPayload()
            self.payload_ref = weakref.ref(payload)
            return 1, "consume", (payload,), {}, None

        assert self.payload_ref is not None
        assert self.payload_ref() is None
        raise _ExitWorkerLoop


def test_worker_rpc_payload_released_before_next_dequeue():
    queue = _PayloadLifetimeCheckingQueue()
    worker_proc: Any = WorkerProc.__new__(WorkerProc)
    worker_proc.rpc_broadcast_mq = queue
    worker_proc.rank = 0
    worker_proc.worker = SimpleNamespace(
        consume=lambda payload: payload, next_kv_transfer_poll_time=lambda: None
    )
    worker_proc.handle_output = lambda output, call_id=0: None
    with pytest.raises(_ExitWorkerLoop):
        worker_proc.worker_busy_loop()

    assert queue.dequeue_count == 2


def test_execute_worker_rpc_returns_worker_exception():
    def fail():
        raise RuntimeError("test error")

    worker_proc: Any = WorkerProc.__new__(WorkerProc)
    worker_proc.rank = 0
    worker_proc.worker = SimpleNamespace(fail=fail)
    outputs: list[tuple[Any, int]] = []
    worker_proc.handle_output = lambda output, call_id=0: outputs.append(
        (output, call_id)
    )
    worker_proc._execute_worker_rpc((7, "fail", (), {}, None))

    assert len(outputs) == 1
    assert isinstance(outputs[0][0], RuntimeError)
    assert str(outputs[0][0]) == "test error"
    assert outputs[0][1] == 7


@pytest.mark.parametrize("stalled", [False, True])
@pytest.mark.parametrize(
    "method,result",
    [
        ("take_draft_token_ids", DraftTokenIds(["req"], [[1, 2, 3]])),
        ("execute_dummy_batch", ["iteration record"]),
    ],
)
def test_model_rpc_uses_execute_model_timeout(monkeypatch, method, result, stalled):
    """A wedged model RPC must not block EngineCore forever. For
    execute_dummy_batch this is an idle DP rank stuck in a collective with a
    hung peer."""
    monkeypatch.setenv("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "7")

    def dequeue(*, timeout=None):
        assert timeout is not None and 0 < timeout <= 7
        if stalled:
            raise TimeoutError
        return 1, WorkerProc.ResponseStatus.SUCCESS, result

    executor: Any = MultiprocExecutor.__new__(MultiprocExecutor)
    executor.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_fault_tolerance=False)
    )
    executor.is_failed = False
    executor.output_rank = 1
    executor.futures_queue = deque()
    executor.rpc_broadcast_mq = SimpleNamespace(enqueue=lambda payload: None)
    executor.response_mqs = [None, SimpleNamespace(dequeue=dequeue)]

    if stalled:
        with pytest.raises(TimeoutError, match=f"{method} timed out"):
            getattr(executor, method)()
    else:
        assert getattr(executor, method)() is result


@pytest.mark.parametrize(
    "inherited_fds, local_world_size, is_cpu, numa_bind, expected",
    [
        (None, 8, False, False, True),  # spawn, GPU: start concurrently
        ([], 8, False, False, False),  # fork carries fds between workers
        (None, 1, False, False, False),  # nothing to overlap
        (None, 8, True, False, False),  # CPU backend sets OpenMP envs per worker
        (None, 8, False, True, False),  # NUMA wrapper patches the executable
    ],
)
def test_can_start_workers_concurrently(
    monkeypatch, inherited_fds, local_world_size, is_cpu, numa_bind, expected
):
    import vllm.v1.executor.multiproc_executor as mp_executor

    monkeypatch.setattr(
        mp_executor, "current_platform", SimpleNamespace(is_cpu=lambda: is_cpu)
    )
    executor: Any = SimpleNamespace(
        local_world_size=local_world_size,
        parallel_config=SimpleNamespace(numa_bind=numa_bind),
    )

    assert (
        MultiprocExecutor._can_start_workers_concurrently(executor, inherited_fds)
        is expected
    )


def test_start_workers_concurrently_keeps_started_workers_on_failure():
    """Workers that started must reach cleanup, in rank order, if one fails."""
    executor: Any = SimpleNamespace(local_world_size=4)
    handles = {rank: object() for rank in (0, 1, 3)}

    def start_worker(local_rank):
        if local_rank == 2:
            raise RuntimeError("boom")
        return handles[local_rank]

    unready_workers: list[Any] = []
    with pytest.raises(RuntimeError, match="boom"):
        MultiprocExecutor._start_workers_concurrently(
            executor, start_worker, unready_workers
        )

    assert unready_workers == [handles[0], handles[1], handles[3]]


def test_execute_worker_rpc_feeds_watchdog():
    """Verify the watchdog is fed immediately before and after each RPC."""

    def ok():
        calls.append("rpc")

    worker_proc: Any = WorkerProc.__new__(WorkerProc)
    worker_proc.rank = 0
    worker_proc.worker = SimpleNamespace(ok=ok)
    worker_proc.handle_output = lambda output, call_id=0: None
    calls: list[str] = []
    watchdog = MagicMock()
    watchdog.feed.side_effect = lambda: calls.append("feed")

    with patch(
        "vllm.v1.executor.multiproc_executor.get_watch_dog",
        return_value=watchdog,
    ):
        worker_proc._execute_worker_rpc((1, "ok", (), {}, None))

    assert calls == ["feed", "rpc", "feed"]


def test_collective_rpc_discards_stale_failure_and_timeout_replies():
    """End-to-end TP=2 WorkerProc + MultiprocExecutor test verifying:
    1) When enable_fault_tolerance=False and worker 0 fails, raising early
       without blocking on worker 1 leaves worker 1's stale reply queued, and
       the next RPC discards it via call_id and returns fresh replies.
    2) When a call times out and a worker enqueues its late reply afterwards,
       the next RPC discards stale call_ids and returns fresh replies.
    """
    worker_mqs: list[deque[Any]] = [deque(), deque()]

    class _FakeMQ:
        shutting_down = False

        def __init__(self, idx: int):
            self.idx = idx
            self.fail_next_timeout = False

        def enqueue(self, item: Any) -> None:
            worker_mqs[self.idx].append(item)

        def dequeue(self, timeout: float | None = None) -> Any:
            if self.fail_next_timeout:
                self.fail_next_timeout = False
                raise TimeoutError
            return worker_mqs[self.idx].popleft()

    state = {"fail": True}

    def _make_worker(rank: int) -> Any:
        wp: Any = WorkerProc.__new__(WorkerProc)
        wp.rank = rank
        wp.use_async_scheduling = False
        wp.worker_response_mq = _FakeMQ(rank)

        def update_weights(tag: str) -> str:
            if state["fail"]:
                raise RuntimeError(f"rank {rank} failed on {tag}")
            return f"ok-{rank}-{tag}"

        wp.worker = SimpleNamespace(update_weights=update_weights)
        return wp

    workers = [_make_worker(0), _make_worker(1)]
    response_mqs = [_FakeMQ(0), _FakeMQ(1)]

    def broadcast_enqueue(rpc_request: Any) -> None:
        for wp in workers:
            wp._execute_worker_rpc(rpc_request)

    executor: Any = MultiprocExecutor.__new__(MultiprocExecutor)
    executor.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_fault_tolerance=False)
    )
    executor.is_failed = False
    executor.futures_queue = deque()
    executor.rpc_broadcast_mq = SimpleNamespace(enqueue=broadcast_enqueue)
    executor.response_mqs = response_mqs

    # 1. Call 1 fails on worker 0 and raises immediately without waiting on
    #    worker 1; worker 1's stale (call_id=1) reply is discarded on retry.
    with pytest.raises(RuntimeError, match="rank 0 failed on attempt1"):
        executor.collective_rpc("update_weights", args=("attempt1",))
    assert len(worker_mqs[0]) == 0
    assert len(worker_mqs[1]) == 1

    # Retry succeeds and gets aligned fresh responses.
    state["fail"] = False
    assert executor.collective_rpc("update_weights", args=("attempt2",)) == [
        "ok-0-attempt2",
        "ok-1-attempt2",
    ]
    assert len(worker_mqs[0]) == 0
    assert len(worker_mqs[1]) == 0

    # 2. Simulate timeout on worker 1: worker 1's reply stays queued in MQ,
    #    then a subsequent retry discards that stale call_id reply.
    response_mqs[1].fail_next_timeout = True
    with pytest.raises(TimeoutError, match="update_weights timed out"):
        executor.collective_rpc("update_weights", timeout=1.0, args=("timed_out",))
    assert len(worker_mqs[1]) == 1

    assert executor.collective_rpc("update_weights", args=("after_timeout",)) == [
        "ok-0-after_timeout",
        "ok-1-after_timeout",
    ]
    assert len(worker_mqs[0]) == 0
    assert len(worker_mqs[1]) == 0


def test_collective_rpc_poll_discards_stale_without_blocking():
    """Verify non-blocking FutureWrapper.poll() does not block when a rank has
    only a stale reply queued while another rank already has its fresh reply.
    """
    worker_mqs: list[deque[Any]] = [deque(), deque()]

    class _PollFakeMQ:
        shutting_down = False

        def __init__(self, idx: int):
            self.idx = idx

        def readable(self) -> bool:
            return len(worker_mqs[self.idx]) > 0

        def enqueue(self, item: Any) -> None:
            worker_mqs[self.idx].append(item)

        def dequeue(self, timeout: float | None = None) -> Any:
            if not worker_mqs[self.idx]:
                if timeout == 0.0:
                    raise TimeoutError
                raise AssertionError(
                    f"poll() unexpectedly called blocking dequeue on rank {self.idx}"
                )
            return worker_mqs[self.idx].popleft()

    state = {"fail_rank0": True, "delay_rank1": False}
    deferred_rank1: list[Any] = []

    def _make_worker(rank: int) -> Any:
        wp: Any = WorkerProc.__new__(WorkerProc)
        wp.rank = rank
        wp.use_async_scheduling = False
        wp.worker_response_mq = _PollFakeMQ(rank)

        def rpc_fn(tag: str) -> str:
            if rank == 0 and state["fail_rank0"]:
                raise RuntimeError(f"rank 0 failed on {tag}")
            return f"ok-{rank}-{tag}"

        wp.worker = SimpleNamespace(rpc_fn=rpc_fn)
        return wp

    workers = [_make_worker(0), _make_worker(1)]
    response_mqs = [_PollFakeMQ(0), _PollFakeMQ(1)]

    def broadcast_enqueue(rpc_request: Any) -> None:
        workers[0]._execute_worker_rpc(rpc_request)
        if state["delay_rank1"]:
            deferred_rank1.append(rpc_request)
        else:
            workers[1]._execute_worker_rpc(rpc_request)

    executor: Any = MultiprocExecutor.__new__(MultiprocExecutor)
    executor.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_fault_tolerance=False)
    )
    executor.is_failed = False
    executor.futures_queue = deque()
    executor.rpc_broadcast_mq = SimpleNamespace(enqueue=broadcast_enqueue)
    executor.response_mqs = response_mqs

    # 1. Fail first RPC on rank 0 -> rank 1's stale reply (call_id=1) stays queued.
    with pytest.raises(RuntimeError, match="rank 0 failed on attempt1"):
        executor.collective_rpc("rpc_fn", args=("attempt1",))
    assert len(worker_mqs[0]) == 0
    assert len(worker_mqs[1]) == 1

    # 2. Retry with non_block=True while rank 1's fresh reply is delayed.
    state["fail_rank0"] = False
    state["delay_rank1"] = True
    fut = executor.collective_rpc("rpc_fn", args=("retry",), non_block=True)

    # Rank 0's fresh reply and rank 1's stale reply are both readable.
    # poll() must discard rank 1's stale reply, retain rank 0's fresh reply,
    # and return False immediately without blocking.
    assert fut.poll() is False
    assert not fut.done()
    assert len(worker_mqs[0]) == 0
    assert len(worker_mqs[1]) == 0

    # Subsequent poll while rank 1 is still pending also returns False promptly.
    assert fut.poll() is False

    # 3. Once rank 1's fresh reply arrives, poll() completes with both replies.
    workers[1]._execute_worker_rpc(deferred_rank1.pop())
    assert fut.poll() is True
    assert fut.done()
    assert fut.result() == ["ok-0-retry", "ok-1-retry"]


def test_collective_rpc_poll_preserves_pending_overflow_read():
    """Verify real MessageQueue preserves a pending overflow socket read across
    non-blocking poll() calls when dequeue(timeout=0.0) consumes the SHM
    overflow marker before the socket payload arrives.
    """
    import threading
    import time

    from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

    writer = MessageQueue(1, 1, max_chunk_bytes=1024, max_chunks=4)
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)

    ready_err: list[Exception] = []

    def _wait_reader():
        try:
            reader.wait_until_ready()
        except Exception as e:
            ready_err.append(e)

    t = threading.Thread(target=_wait_reader, daemon=True)
    t.start()
    writer.wait_until_ready()
    t.join(timeout=5.0)
    assert not ready_err

    executor: Any = MultiprocExecutor.__new__(MultiprocExecutor)
    executor.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_fault_tolerance=False)
    )
    executor.is_failed = False
    executor.futures_queue = deque()
    executor.rpc_broadcast_mq = SimpleNamespace(enqueue=lambda req: None)
    executor.response_mqs = [reader]

    # Issue a non-blocking RPC (call_id=1).
    fut = executor.collective_rpc("big_payload", non_block=True)
    call_id = executor._next_rpc_id
    payload = b"A" * 4096  # > max_chunk_bytes (1024), triggers overflow path

    # Intercept local_socket.send_multipart so writer.enqueue() writes the SHM
    # overflow marker (buf[0] = 1) first while deferring the ZMQ socket send.
    real_send = writer.local_socket.send_multipart
    deferred_sends: list[tuple[Any, dict[str, Any]]] = []
    writer.local_socket.send_multipart = lambda *a, **kw: deferred_sends.append((a, kw))
    try:
        writer.enqueue((call_id, WorkerProc.ResponseStatus.SUCCESS, payload))
    finally:
        writer.local_socket.send_multipart = real_send
    assert len(deferred_sends) == 1

    # First poll() consumes the SHM overflow marker via dequeue(timeout=0.0),
    # hits TimeoutError on local_socket, and must preserve _pending_overflow
    # so it returns False without losing the pending socket read.
    assert fut.poll() is False
    assert reader._pending_overflow is True
    assert reader.readable() is False

    # Now deliver the deferred overflow payload on local_socket.
    send_args, send_kwargs = deferred_sends.pop()
    real_send(*send_args, **send_kwargs)

    deadline = time.monotonic() + 2.0
    while not fut.poll():
        assert time.monotonic() < deadline, "Timed out waiting for overflow reply"
        time.sleep(0.005)

    assert reader._pending_overflow is False
    assert fut.result() == [payload]

    # Subsequent regular overflow enqueue() also succeeds cleanly.
    fut2 = executor.collective_rpc("big_payload_2", non_block=True)
    payload2 = b"B" * 4096
    writer.enqueue((executor._next_rpc_id, WorkerProc.ResponseStatus.SUCCESS, payload2))
    deadline = time.monotonic() + 2.0
    while not fut2.poll():
        assert time.monotonic() < deadline, "Timed out waiting for second overflow"
        time.sleep(0.005)
    assert fut2.result() == [payload2]


@pytest.mark.parametrize("enable_fault_tolerance", [False, True])
def test_collective_rpc_poll_early_raise_vs_ft_drain(
    enable_fault_tolerance: bool,
) -> None:
    """When fault tolerance is disabled, poll() must return True on the first
    call as soon as cached replies are sufficient for get_response() to raise
    (e.g. rank 0 returned a fresh failure while rank 1 only had a stale reply
    queued). When fault tolerance is enabled, poll() must wait to drain all
    ranks before completing.
    """
    worker_mqs: list[deque[Any]] = [deque(), deque()]
    deferred_rank1: list[Any] = []
    state = {"fail_rank0": True, "delay_rank1": False}

    class _PollFakeMQ:
        shutting_down = False

        def __init__(self, rank: int) -> None:
            self._q = worker_mqs[rank]

        def enqueue(self, item: Any) -> None:
            self._q.append(item)

        def readable(self) -> bool:
            return bool(self._q)

        def dequeue(self, timeout: float | None = None) -> Any:
            if not self._q:
                raise TimeoutError
            return self._q.popleft()

    def _make_worker(rank: int) -> Any:
        wp: Any = WorkerProc.__new__(WorkerProc)
        wp.rank = rank
        wp.use_async_scheduling = False
        wp.worker_response_mq = _PollFakeMQ(rank)

        def rpc_fn(tag: str) -> str:
            if rank == 0 and state["fail_rank0"]:
                raise RuntimeError(f"rank 0 failed on {tag}")
            return f"ok-{rank}-{tag}"

        wp.worker = SimpleNamespace(rpc_fn=rpc_fn)
        return wp

    workers = [_make_worker(0), _make_worker(1)]
    response_mqs = [_PollFakeMQ(0), _PollFakeMQ(1)]

    def broadcast_enqueue(rpc_request: Any) -> None:
        workers[0]._execute_worker_rpc(rpc_request)
        if state["delay_rank1"]:
            deferred_rank1.append(rpc_request)
        else:
            workers[1]._execute_worker_rpc(rpc_request)

    executor: Any = MultiprocExecutor.__new__(MultiprocExecutor)
    executor.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_fault_tolerance=enable_fault_tolerance)
    )
    executor.is_failed = False
    executor.futures_queue = deque()
    executor.rpc_broadcast_mq = SimpleNamespace(enqueue=broadcast_enqueue)
    executor.response_mqs = response_mqs

    # 1. Seed a stale reply on rank 1 by failing RPC 1 on rank 0 with FT off.
    executor.vllm_config.parallel_config.enable_fault_tolerance = False
    with pytest.raises(RuntimeError, match="rank 0 failed on attempt1"):
        executor.collective_rpc("rpc_fn", args=("attempt1",))
    assert len(worker_mqs[0]) == 0
    assert len(worker_mqs[1]) == 1

    # 2. Configure requested FT mode; retry with rank 0 failing again and rank 1
    # delayed so rank 1 only has its stale reply from attempt1 in its queue.
    executor.vllm_config.parallel_config.enable_fault_tolerance = enable_fault_tolerance
    state["fail_rank0"] = True
    state["delay_rank1"] = True
    fut = executor.collective_rpc("rpc_fn", args=("retry2",), non_block=True)

    if not enable_fault_tolerance:
        # First poll() must return True immediately and surface rank 0's error.
        assert fut.poll() is True
        assert fut.done()
        with pytest.raises(RuntimeError, match="rank 0 failed on retry2"):
            fut.result()
        # Rank 1's stale attempt1 reply was drained non-blockingly.
        assert len(worker_mqs[1]) == 0

        # Deliver rank 1's delayed retry2 reply (now stale for subsequent RPCs)
        # and verify attempt3 recovers cleanly across both ranks.
        workers[1]._execute_worker_rpc(deferred_rank1.pop())
        state["fail_rank0"] = False
        state["delay_rank1"] = False
        fut3 = executor.collective_rpc("rpc_fn", args=("attempt3",), non_block=True)
        assert fut3.poll() is True
        assert fut3.result() == ["ok-0-attempt3", "ok-1-attempt3"]
    else:
        # With FT enabled, poll() drains rank 1's stale reply and waits for
        # rank 1's fresh reply before raising.
        assert fut.poll() is False
        assert not fut.done()
        assert len(worker_mqs[1]) == 0

        workers[1]._execute_worker_rpc(deferred_rank1.pop())
        assert fut.poll() is True
        assert fut.done()
        with pytest.raises(RuntimeError, match="One or more workers failed"):
            fut.result()


class _DeadDeathPipe:
    """A death pipe whose peer already exited."""

    def recv(self):
        raise EOFError


class _TrackingQueue:
    def __init__(self, log: list[Any], done: threading.Event) -> None:
        self.log = log
        self.done = done

    def shutdown(self) -> None:
        self.log.append(self)
        if len(self.log) == 2:
            self.done.set()


@pytest.mark.parametrize("dump_on_termination", [True, False])
def test_monitor_death_pipe_dump_on_termination_only_when_enabled(dump_on_termination):
    done = threading.Event()
    log: list[Any] = []
    worker_proc: Any = WorkerProc.__new__(WorkerProc)
    worker_proc.rpc_broadcast_mq = _TrackingQueue(log, done)
    worker_proc.worker_response_mq = _TrackingQueue(log, done)
    shutdown_state = _WorkerShutdownState(dump_on_termination=dump_on_termination)
    watchdog = MagicMock()

    with patch(
        "vllm.v1.executor.multiproc_executor.get_watch_dog",
        return_value=watchdog,
    ):
        worker_proc.monitor_death_pipe(_DeadDeathPipe(), shutdown_state)
        assert done.wait(timeout=5), "worker queues were not shut down"

    assert shutdown_state.shutdown_requested
    assert log == [worker_proc.rpc_broadcast_mq, worker_proc.worker_response_mq]
    if dump_on_termination:
        watchdog.handle_failure.assert_called_once_with("shutdown")
    else:
        watchdog.handle_failure.assert_not_called()


def test_monitor_death_pipe_without_pipe_does_nothing():
    worker_proc: Any = WorkerProc.__new__(WorkerProc)
    worker_proc.rpc_broadcast_mq = MagicMock()
    worker_proc.worker_response_mq = MagicMock()
    shutdown_state = _WorkerShutdownState(dump_on_termination=True)

    with patch("vllm.v1.executor.multiproc_executor.get_watch_dog") as get_watch_dog:
        worker_proc.monitor_death_pipe(None, shutdown_state)

    get_watch_dog.assert_not_called()
    assert not shutdown_state.shutdown_requested
    worker_proc.rpc_broadcast_mq.shutdown.assert_not_called()


class _RecordingWatchDog:
    def __init__(self) -> None:
        self.failures: list[str] = []

    def feed(self) -> None:
        return

    @contextmanager
    def disable(self):
        yield

    def handle_failure(self, reason: str) -> None:
        self.failures.append(reason)


def test_worker_signal_handler_defers_and_escalates_on_death_pipe_eof():
    """Verify WorkerProc dumps before SystemExit during startup, defers group
    signals across pre-shutdown and Phase-1 drain, and self-delivers a deferred
    signal when death_pipe reaches EOF."""
    startup_watchdog = _RecordingWatchDog()
    startup_state = _WorkerShutdownState(dump_on_termination=True)
    with (
        patch(
            "vllm.v1.executor.multiproc_executor.get_watch_dog",
            return_value=startup_watchdog,
        ),
        pytest.raises(SystemExit),
    ):
        startup_state.handle_signal(signal.SIGTERM, None)
    assert startup_state.teardown_started and startup_state.shutdown_requested
    assert startup_watchdog.failures == ["SIGTERM"]

    done = threading.Event()
    escalated = threading.Event()
    killed_signals: list[tuple[int, int]] = []
    log: list[Any] = []
    worker_proc: Any = WorkerProc.__new__(WorkerProc)
    worker_proc.rpc_broadcast_mq = _TrackingQueue(log, done)
    worker_proc.worker_response_mq = _TrackingQueue(log, done)
    state = _WorkerShutdownState(
        defer_signals_to_executor=True, dump_on_termination=True
    )
    watchdog = _RecordingWatchDog()
    death_reader, death_writer = multiprocessing.Pipe(duplex=False)

    def fake_kill(pid: int, signum: int) -> None:
        killed_signals.append((pid, signum))
        escalated.set()

    try:
        with (
            patch(
                "vllm.v1.executor.multiproc_executor.get_watch_dog",
                return_value=watchdog,
            ),
            patch("vllm.v1.executor.multiproc_executor.os.kill", side_effect=fake_kill),
        ):
            worker_proc.monitor_death_pipe(death_reader, state)

            # Deferred group SIGTERM dumps live stack once without exiting;
            # subsequent SIGINT keeps SIGTERM sticky as deferred_signum.
            state.handle_signal(signal.SIGTERM, None)
            state.handle_signal(signal.SIGINT, None)
            assert not state.shutdown_requested and not state.teardown_started
            assert state.deferred_signum == signal.SIGTERM
            assert watchdog.failures == ["SIGTERM"]

            # Phase 1 sentinel shuts down queues without re-dumping or escalating.
            death_writer.send(True)
            assert done.wait(timeout=5)
            assert state.shutdown_requested and not state.parent_exited
            assert watchdog.failures == ["SIGTERM"]
            assert killed_signals == []

            # Phase 2 / parent exit (EOFError): sets parent_exited and escalates
            # the previously deferred SIGTERM.
            death_writer.close()
            assert escalated.wait(timeout=5)
            assert state.parent_exited
            assert killed_signals == [(os.getpid(), signal.SIGTERM)]

            with pytest.raises(SystemExit):
                state.handle_signal(signal.SIGTERM, None)
            assert state.teardown_started
            state.handle_signal(signal.SIGTERM, None)
    finally:
        with suppress(OSError):
            death_writer.close()
        with suppress(OSError):
            death_reader.close()


def test_enqueue_output_reraises_steady_state_runtime_error():
    """Steady-state RuntimeErrors during response enqueue must propagate; only
    RuntimeErrors concurrent with response_mq.shutting_down are suppressed."""
    worker_proc: Any = WorkerProc.__new__(WorkerProc)

    class _FakeResponseMQ:
        def __init__(self, flip_shutting_down: bool) -> None:
            self.shutting_down = False
            self._flip = flip_shutting_down

        def enqueue(self, obj: Any) -> None:
            if self._flip:
                self.shutting_down = True
                raise RuntimeError("cancelled")
            raise RuntimeError("arena overflow")

    worker_proc.worker_response_mq = _FakeResponseMQ(flip_shutting_down=False)
    with pytest.raises(RuntimeError, match="arena overflow"):
        worker_proc.enqueue_output({"ok": True}, call_id=3)

    worker_proc.worker_response_mq = _FakeResponseMQ(flip_shutting_down=True)
    worker_proc.enqueue_output({"ok": True}, call_id=4)


class _CollectiveStreamWorker(WorkerBase):
    """Lightweight worker modelling an asynchronous device stream with an
    unbounded cross-rank collective kernel and a synchronizing shutdown()."""

    def init_device(self) -> None:
        self._shm: shared_memory.SharedMemory | None = None
        self._stream_tasks: queue.Queue[Any] = queue.Queue()
        self._stream_thread = threading.Thread(
            target=self._stream_loop,
            daemon=True,
            name=f"FakeDeviceStream-{self.rank}",
        )
        self._stream_thread.start()

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        return

    def _attach_shm(self, shm_name: str) -> shared_memory.SharedMemory:
        if self._shm is None:
            with patch(
                "multiprocessing.resource_tracker.register",
                lambda *args, **kwargs: None,
            ):
                self._shm = shared_memory.SharedMemory(name=shm_name)
        return self._shm

    def _stream_loop(self) -> None:
        while (task := self._stream_tasks.get()) is not None:
            task()

    def gate_lagging_rank(self, shm_name: str, lagging_rank: int) -> int:
        shm = self._attach_shm(shm_name)
        assert shm.buf is not None
        if self.rank == lagging_rank:
            handler = signal.getsignal(signal.SIGTERM)
            shutdown_state = getattr(handler, "__self__", None)
            owner = next(
                (o for o in gc.get_objects() if type(o) is WorkerProc),
                None,
            )
            shm.buf[6] = 1
            while shm.buf[7] == 0:
                if getattr(shutdown_state, "deferred_signum", 0) == signal.SIGTERM:
                    shm.buf[8] = 1
                if (
                    owner is not None
                    and owner.rpc_broadcast_mq is not None
                    and owner.rpc_broadcast_mq.shutting_down
                ):
                    shm.buf[9] = 1
                time.sleep(0.001)
        return self.rank

    def run_collective_step(self, shm_name: str, world_size: int) -> int:
        shm = self._attach_shm(shm_name)
        assert shm.buf is not None
        shm.buf[self.rank] = 1

        def collective_kernel() -> None:
            assert shm.buf is not None
            while any(shm.buf[r] == 0 for r in range(world_size)):
                time.sleep(0.001)
            shm.buf[world_size + self.rank] = 1

        self._stream_tasks.put(collective_kernel)
        return self.rank

    def shutdown(self) -> None:
        if hasattr(self, "_stream_thread"):
            self._stream_tasks.put(None)
            self._stream_thread.join()
        if getattr(self, "_shm", None) is not None:
            assert self._shm is not None and self._shm.buf is not None
            world_size = self.parallel_config.world_size
            self._shm.buf[2 * world_size + self.rank] = 1
            self._shm.close()
            self._shm = None


def _run_pg_sigterm_session(
    shm_name: str,
    await_rpc_before_shutdown: bool,
    result_conn: Any,
) -> None:
    os.setsid()
    os.environ["VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"] = "15"
    signal.signal(signal.SIGTERM, lambda signum, frame: None)

    with patch(
        "multiprocessing.resource_tracker.register",
        lambda *args, **kwargs: None,
    ):
        shm = shared_memory.SharedMemory(name=shm_name)

    vllm_config = create_test_vllm_config(
        device_config=DeviceConfig(device=current_platform.device_type or "cpu"),
        parallel_config=ParallelConfig(
            tensor_parallel_size=2,
            distributed_executor_backend="mp",
            worker_cls=f"{__name__}._CollectiveStreamWorker",
        ),
    )
    executor = MultiprocExecutor(vllm_config, monitor_workers=True)
    try:
        w0, w1 = executor.workers
        assert shm.buf is not None

        gate_fut = executor.collective_rpc(
            "gate_lagging_rank",
            args=(shm_name, 1),
            non_block=True,
            unique_reply_rank=0,
            timeout=15.0,
        )
        gate_fut.result()
        deadline = time.monotonic() + 10.0
        while shm.buf[6] == 0:
            assert time.monotonic() < deadline, "rank 1 did not enter gate"
            time.sleep(0.002)

        fut = executor.collective_rpc(
            "run_collective_step",
            args=(shm_name, 2),
            non_block=True,
            unique_reply_rank=None if await_rpc_before_shutdown else 0,
            timeout=15.0,
        )
        deadline = time.monotonic() + 10.0
        while shm.buf[0] == 0:
            assert time.monotonic() < deadline, "rank 0 did not queue step"
            time.sleep(0.002)

        os.killpg(os.getpgrp(), signal.SIGTERM)
        deadline = time.monotonic() + 10.0
        while shm.buf[8] == 0:
            assert time.monotonic() < deadline, "rank 1 did not observe SIGTERM"
            time.sleep(0.002)

        rpc_error: str | None = None
        if await_rpc_before_shutdown:
            shm.buf[7] = 1
            try:
                fut.result()
            except Exception as exc:
                rpc_error = f"{type(exc).__name__}: {exc}"
            executor.shutdown()
        else:
            try:
                fut.result()
            except Exception as exc:
                rpc_error = f"{type(exc).__name__}: {exc}"
            shutdown_thread = threading.Thread(target=executor.shutdown)
            shutdown_thread.start()
            deadline = time.monotonic() + 10.0
            while shm.buf[9] == 0:
                assert time.monotonic() < deadline, "rank 1 queues did not shut down"
                time.sleep(0.002)
            shm.buf[7] = 1
            shutdown_thread.join(timeout=15.0)
            assert not shutdown_thread.is_alive(), "executor.shutdown() timed out"

        w0.proc.join(timeout=2.0)
        w1.proc.join(timeout=2.0)
        result_conn.send(
            {
                "exitcodes": [w0.proc.exitcode, w1.proc.exitcode],
                "launched": [int(shm.buf[0]), int(shm.buf[1])],
                "completed": [int(shm.buf[2]), int(shm.buf[3])],
                "shutdown_clean": [int(shm.buf[4]), int(shm.buf[5])],
                "rpc_error": rpc_error,
            }
        )
    finally:
        with suppress(Exception):
            executor.shutdown()
        shm.close()
        result_conn.close()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups only")
@pytest.mark.parametrize("await_rpc_before_shutdown", [True, False])
def test_process_group_sigterm_completes_inflight_collective_rpc(
    await_rpc_before_shutdown: bool,
) -> None:
    """Regression test for #75114: SIGTERM sent to the whole process group while
    one TP rank lags behind must not abort that rank mid-step and leave peer
    ranks stuck in synchronize() during shutdown."""
    shm = shared_memory.SharedMemory(create=True, size=10)
    proc: Any = None
    recv_conn: Any = None
    try:
        assert shm.buf is not None
        shm.buf[:10] = b"\x00" * 10
        ctx = multiprocessing.get_context("spawn")
        recv_conn, send_conn = ctx.Pipe(duplex=False)
        proc = ctx.Process(
            target=_run_pg_sigterm_session,
            args=(shm.name, await_rpc_before_shutdown, send_conn),
        )
        proc.start()
        send_conn.close()
        proc.join(timeout=45)
        if proc.is_alive():
            assert proc.pid is not None
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.kill()
            proc.join()
            pytest.fail("Session leader hung during process-group SIGTERM shutdown")
        assert proc.exitcode == 0
        assert recv_conn.poll(timeout=1)
        summary = recv_conn.recv()
        assert summary["rpc_error"] is None
        assert summary["launched"] == [1, 1], summary
        assert summary["completed"] == [1, 1], summary
        assert summary["shutdown_clean"] == [1, 1], summary
        assert summary["exitcodes"] == [0, 0], summary
    finally:
        if proc is not None and proc.pid is not None:
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
        if recv_conn is not None:
            recv_conn.close()
        shm.close()
        shm.unlink()
