# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import weakref
from collections import deque
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from vllm.config import ParallelConfig, VllmConfig
from vllm.v1.executor.multiproc_executor import MultiprocExecutor, WorkerProc
from vllm.v1.outputs import DraftTokenIds


class _LifecycleReplyQueue:
    def __init__(self):
        self.reply = None
        self.reads = 0

    def dequeue(self, *, timeout):
        assert timeout is not None and timeout > 0
        self.reads += 1
        if self.reply is None:
            raise TimeoutError
        return self.reply

    def shutdown(self):
        pass


class _LifecycleTransport:
    def __init__(self):
        self.calls = []
        self.replies = [_LifecycleReplyQueue(), _LifecycleReplyQueue()]
        self.validation = [(0, None), (1, None)]
        self.failure = {}
        self.closed = False

    def enqueue(self, payload):
        method, _, _, reply_rank = payload
        self.calls.append(method)
        assert reply_rank is None
        success = WorkerProc.ResponseStatus.SUCCESS
        responses = (
            [(success, result) for result in self.validation]
            if method == "validate_discard"
            else [(success, None), (success, None)]
        )
        if method in self.failure:
            responses[1] = self.failure[method]
        for queue, response in zip(self.replies, responses):
            queue.reply = response

    def shutdown(self):
        self.closed = True


class _LifecycleExecutor(MultiprocExecutor):
    def _init_executor(self) -> None:
        self.transport = _LifecycleTransport()
        self.rpc_broadcast_mq = self.transport  # type: ignore[assignment]
        self.response_mqs = self.transport.replies  # type: ignore[assignment]
        self.futures_queue = deque()


@pytest.fixture
def lifecycle_executor():
    config = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=2, distributed_executor_backend="mp"
        )
    )
    return _LifecycleExecutor(config)


@pytest.mark.parametrize("ranks", [(1,), (0, 1)])
def test_discard_validation_collects_rejections_before_allowing_retry(
    lifecycle_executor, ranks
):
    executor = lifecycle_executor
    transport = executor.transport
    transport.validation = [
        (rank, "discard unsupported" if rank in ranks else None) for rank in range(2)
    ]
    with pytest.raises(ValueError, match="discard validation failed") as exc:
        executor.discard(("weights",))
    assert all(f"rank {rank}: discard unsupported" in str(exc.value) for rank in ranks)
    assert transport.calls == ["validate_discard"]
    assert not executor.sleeping_tags and not executor.is_failed

    transport.validation = [(0, None), (1, None)]
    executor.discard(("weights",))
    assert transport.calls == ["validate_discard", "validate_discard", "discard"]
    assert [queue.reads for queue in transport.replies] == [3, 3]
    assert executor.sleeping_tags == {"weights"}


@pytest.mark.parametrize("operation", ["sleep", "discard", "wake_up"])
@pytest.mark.parametrize("missing_reply", [False, True])
def test_partial_lifecycle_failure_stops_executor(
    lifecycle_executor, operation, missing_reply
):
    executor = lifecycle_executor
    transport = executor.transport
    failures = []
    executor.register_failure_callback(lambda: failures.append(transport.closed))
    if operation == "wake_up":
        executor.sleep()
        assert executor.sleeping_tags == {"weights", "kv_cache"}
        executor.wake_up(["weights"])
        assert executor.sleeping_tags == {"kv_cache"}
    committed_tags = executor.sleeping_tags.copy()
    transport.failure[operation] = (
        None if missing_reply else (WorkerProc.ResponseStatus.FAILURE, "worker error")
    )
    with pytest.raises(TimeoutError if missing_reply else RuntimeError):
        if operation == "discard":
            executor.discard(("kv_cache",))
        else:
            getattr(executor, operation)()

    assert executor.is_failed and executor.sleeping_tags == committed_tags
    with pytest.raises(RuntimeError, match="Executor failed"):
        executor.wake_up()
    with pytest.raises(RuntimeError, match="Executor failed"):
        executor.discard(("kv_cache",))
    with pytest.raises(RuntimeError, match="Executor failed"):
        executor.collective_rpc("check_health")
    assert failures == [True]


def test_discard_validation_timeout_leaves_resources_untouched(lifecycle_executor):
    executor = lifecycle_executor
    executor.transport.failure["validate_discard"] = None
    with pytest.raises(TimeoutError, match="validate_discard timed out"):
        executor.discard(("kv_cache",))
    assert executor.transport.calls == ["validate_discard"]
    assert not executor.sleeping_tags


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
            return "consume", (payload,), {}, None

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
    worker_proc.handle_output = lambda output: None
    with pytest.raises(_ExitWorkerLoop):
        worker_proc.worker_busy_loop()

    assert queue.dequeue_count == 2


def test_execute_worker_rpc_returns_worker_exception():
    def fail():
        raise RuntimeError("test error")

    worker_proc: Any = WorkerProc.__new__(WorkerProc)
    worker_proc.rank = 0
    worker_proc.worker = SimpleNamespace(fail=fail)
    outputs: list[Any] = []
    worker_proc.handle_output = outputs.append
    worker_proc._execute_worker_rpc(("fail", (), {}, None))

    assert len(outputs) == 1
    assert isinstance(outputs[0], RuntimeError)
    assert str(outputs[0]) == "test error"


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
        return WorkerProc.ResponseStatus.SUCCESS, result

    executor: Any = MultiprocExecutor.__new__(MultiprocExecutor)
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
    worker_proc.handle_output = lambda output: None
    calls: list[str] = []
    watchdog = MagicMock()
    watchdog.feed.side_effect = lambda: calls.append("feed")

    with patch(
        "vllm.v1.executor.multiproc_executor.get_watch_dog",
        return_value=watchdog,
    ):
        worker_proc._execute_worker_rpc(("ok", (), {}, None))

    assert calls == ["feed", "rpc", "feed"]
