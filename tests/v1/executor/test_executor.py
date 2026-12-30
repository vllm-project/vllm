# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import multiprocessing
import os
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from types import SimpleNamespace
from typing import Any

import pytest

from vllm.distributed.ec_transfer.ec_connector.utils import ECOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.utils import (
    KVConnectorOutput,
    KVOutputAggregator,
)
from vllm.engine.arg_utils import AsyncEngineArgs, EngineArgs
from vllm.sampling_params import SamplingParams
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.llm_engine import LLMEngine
from vllm.v1.executor import multiproc_executor as multiproc_executor_module
from vllm.v1.executor.abstract import Executor
from vllm.v1.executor.multiproc_executor import MultiprocExecutor, WorkerProc
from vllm.v1.executor.uniproc_executor import (
    ExecutorWithExternalLauncher,
    UniProcExecutor,
)
from vllm.v1.outputs import ModelRunnerOutput


class Mock: ...


def test_supports_async_scheduling_base_executor():
    assert Executor.supports_async_scheduling() is False


def test_supports_async_scheduling_uniproc_executor():
    assert UniProcExecutor.supports_async_scheduling() is True


def test_supports_async_scheduling_executor_with_external_launcher():
    # ExecutorWithExternalLauncher inherits from UniProcExecutor and does not
    # override supports_async_scheduling, so it should return True.
    assert ExecutorWithExternalLauncher.supports_async_scheduling() is True


def test_supports_async_scheduling_multiproc_executor():
    assert MultiprocExecutor.supports_async_scheduling() is True


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class _FakeProcess:
    def __init__(self, clock: _FakeClock, exits_at: float) -> None:
        self.clock = clock
        self.exits_at = exits_at
        self.terminate_called = False

    def is_alive(self) -> bool:
        return self.clock.time() < self.exits_at

    def terminate(self) -> None:
        self.terminate_called = True


@pytest.mark.parametrize(
    ("timeout", "exits_at", "expected_terminate"),
    [
        pytest.param(6, 5, False, id="worker-exits-before-timeout"),
        pytest.param(6, 7, True, id="worker-exceeds-timeout"),
    ],
)
def test_multiproc_executor_worker_termination_timeout(
    monkeypatch, timeout, exits_at, expected_terminate
):
    monkeypatch.setenv("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", str(timeout))
    clock = _FakeClock()
    monkeypatch.setattr(multiproc_executor_module.time, "time", clock.time)
    monkeypatch.setattr(multiproc_executor_module.time, "sleep", clock.sleep)
    executor = MultiprocExecutor.__new__(MultiprocExecutor)
    proc = _FakeProcess(clock, exits_at=exits_at)
    executor._ensure_worker_termination([proc])  # type: ignore[list-item]
    assert proc.terminate_called is expected_terminate


class CustomMultiprocExecutor(MultiprocExecutor):
    def collective_rpc(  # type: ignore[override]
        self,
        method: str | Callable,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        non_block: bool = False,
        unique_reply_rank: int | None = None,
        kv_output_aggregator: KVOutputAggregator | None = None,
        ec_output_aggregator: ECOutputAggregator | None = None,
    ) -> Any | list[Any] | Future[Any | list[Any]]:
        # Drop marker to show that this was run
        with open(".marker", "w"):
            ...
        return super().collective_rpc(
            method,
            timeout,
            args,
            kwargs,
            non_block,
            unique_reply_rank,
            kv_output_aggregator,
            ec_output_aggregator,
        )


CustomMultiprocExecutorAsync = CustomMultiprocExecutor
MODEL = "Qwen/Qwen3-0.6B"


@pytest.mark.cpu_test
@pytest.mark.parametrize("delayed", [False, True])
def test_generation_after_repeated_failed_rpc(vllm_runner, monkeypatch, delayed):
    """Rejected RPCs must not block TP workers from the next generation."""
    monkeypatch.setenv("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "20")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.setenv("VLLM_CPU_OMP_THREADS_BIND", "nobind")
    with multiprocessing.get_context("spawn").Manager() as manager:
        release = manager.Event()
        if not delayed:
            release.set()

        def reject(worker, release):
            if worker.rank == 1:
                assert release.wait(60), "Timed out waiting to release rank 1"
            raise ValueError("rejected test RPC")

        with vllm_runner(
            MODEL,
            tensor_parallel_size=2,
            async_scheduling=False,
            enforce_eager=True,
            max_model_len=64,
            max_num_seqs=1,
            enable_prefix_caching=False,
            kv_cache_memory_bytes=64 * 1024 * 1024,
        ) as runner:
            params = SamplingParams(temperature=0, max_tokens=4)
            expected = runner.llm.generate(["Hello"], params)[0].outputs[0].token_ids
            try:
                for _ in range(11):
                    with pytest.raises(Exception, match="rejected test RPC"):
                        runner.llm.collective_rpc(reject, timeout=20, args=(release,))
            finally:
                release.set()
            actual = runner.llm.generate(["Hello"], params)[0].outputs[0].token_ids
            assert len(actual) == 4
            assert actual == expected


@pytest.mark.cpu_test
def test_generation_after_undecodable_rpc_reply(vllm_runner, monkeypatch):
    """A reply that cannot be unpickled must only fail its own RPC."""
    monkeypatch.setenv("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "20")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.setenv("VLLM_CPU_OMP_THREADS_BIND", "nobind")

    def undecodable(worker):
        class Undecodable:
            def __reduce__(self):
                return int, ("undecodable reply",)

        return Undecodable()

    with vllm_runner(
        MODEL,
        tensor_parallel_size=2,
        async_scheduling=False,
        enforce_eager=True,
        max_model_len=64,
        max_num_seqs=1,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=64 * 1024 * 1024,
    ) as runner:
        params = SamplingParams(temperature=0, max_tokens=4)
        expected = runner.llm.generate(["Hello"], params)[0].outputs[0].token_ids
        with pytest.raises(Exception, match="undecodable reply"):
            runner.llm.collective_rpc(undecodable, timeout=20)
        actual = runner.llm.generate(["Hello"], params)[0].outputs[0].token_ids
        assert actual == expected


@pytest.mark.cpu_test
def test_poll_preserves_newer_replies_after_failed_rpc(monkeypatch):
    """Discard a late failure while retaining both replies to the next RPC."""
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.setenv("VLLM_CPU_OMP_THREADS_BIND", "nobind")
    config = EngineArgs(
        model=MODEL,
        load_format="dummy",
        tensor_parallel_size=2,
        async_scheduling=False,
        enforce_eager=True,
        max_model_len=64,
    ).create_engine_config()

    with multiprocessing.get_context("spawn").Manager() as manager:
        release = manager.Event()

        def reject(worker, release):
            if worker.rank == 1:
                assert release.wait(60), "Timed out waiting to release rank 1"
            raise ValueError("rejected test RPC")

        def rank_of(worker):
            return worker.rank

        executor = MultiprocExecutor(config)
        try:
            with pytest.raises(RuntimeError, match="rejected test RPC"):
                executor.collective_rpc(reject, timeout=20, args=(release,))
            future = executor.collective_rpc(rank_of, timeout=20, non_block=True)
            release.set()
            deadline = time.monotonic() + 20
            while not future.poll():
                assert time.monotonic() < deadline, "RPC replies did not arrive"
                future.wait_briefly((), deadline)
            assert future.result() == [0, 1]
        finally:
            release.set()
            executor.shutdown()


def test_custom_executor_type_checking():
    with pytest.raises(ValueError):
        engine_args = EngineArgs(
            model=MODEL,
            gpu_memory_utilization=0.2,
            max_model_len=8192,
            distributed_executor_backend=Mock,
        )
        LLMEngine.from_engine_args(engine_args)
    with pytest.raises(ValueError):
        engine_args = AsyncEngineArgs(
            model=MODEL,
            gpu_memory_utilization=0.2,
            max_model_len=8192,
            distributed_executor_backend=Mock,
        )
        AsyncLLM.from_engine_args(engine_args)


@pytest.mark.parametrize(
    "distributed_executor_backend",
    [
        CustomMultiprocExecutor,
        "tests.v1.executor.test_executor.CustomMultiprocExecutor",
    ],
)
def test_custom_executor(distributed_executor_backend, tmp_path):
    cwd = os.path.abspath(".")
    os.chdir(tmp_path)
    try:
        assert not os.path.exists(".marker")

        engine_args = EngineArgs(
            model=MODEL,
            gpu_memory_utilization=0.2,
            max_model_len=8192,
            distributed_executor_backend=distributed_executor_backend,
            enforce_eager=True,  # reduce test time
        )
        engine = LLMEngine.from_engine_args(engine_args)
        sampling_params = SamplingParams(max_tokens=1)

        engine.add_request("0", "foo", sampling_params)
        engine.step()

        assert os.path.exists(".marker")
    finally:
        os.chdir(cwd)


@pytest.mark.parametrize(
    "distributed_executor_backend",
    [
        CustomMultiprocExecutorAsync,
        "tests.v1.executor.test_executor.CustomMultiprocExecutorAsync",
    ],
)
def test_custom_executor_async(distributed_executor_backend, tmp_path):
    cwd = os.path.abspath(".")
    os.chdir(tmp_path)
    try:
        assert not os.path.exists(".marker")

        engine_args = AsyncEngineArgs(
            model=MODEL,
            gpu_memory_utilization=0.2,
            max_model_len=8192,
            distributed_executor_backend=distributed_executor_backend,
            enforce_eager=True,  # reduce test time
        )
        engine = AsyncLLM.from_engine_args(engine_args)
        sampling_params = SamplingParams(max_tokens=1)

        async def t():
            stream = engine.generate(
                request_id="0", prompt="foo", sampling_params=sampling_params
            )
            async for _ in stream:
                ...

        asyncio.run(t())

        assert os.path.exists(".marker")
    finally:
        os.chdir(cwd)


class _FakeResponseMQ:
    """Stands in for a worker response MessageQueue."""

    def __init__(self, responses: list[tuple[int, Any, Any]]):
        self._responses = list(responses)

    def readable(self) -> bool:
        return bool(self._responses)

    def dequeue(self, timeout: float | None = None):
        return self._responses.pop(0)


def _make_failed_step_executor(enable_ft: bool) -> MultiprocExecutor:
    executor = MultiprocExecutor.__new__(MultiprocExecutor)
    executor.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_fault_tolerance=enable_ft)
    )
    executor.is_failed = False
    executor.rpc_broadcast_mq = SimpleNamespace(enqueue=lambda *_: None)
    executor.response_mqs = [
        _FakeResponseMQ(
            [
                (
                    1,
                    WorkerProc.ResponseStatus.FAILURE_WITH_KV_OUTPUT,
                    (
                        "worker failed",
                        KVConnectorOutput(
                            finished_recving={"req1"}, invalid_block_ids={7}
                        ),
                    ),
                )
            ]
        ),
        _FakeResponseMQ(
            [
                (
                    1,
                    WorkerProc.ResponseStatus.SUCCESS,
                    ModelRunnerOutput(
                        req_ids=[],
                        kv_connector_output=KVConnectorOutput(
                            finished_recving={"req1"}
                        ),
                    ),
                )
            ]
        ),
    ]
    executor.futures_queue = deque()
    executor._unread_replies = {}
    return executor


def test_poll_undecodable_reply_preserves_next_rpc():
    """A decode error belongs to the first Future even with another in flight."""
    success = WorkerProc.ResponseStatus.SUCCESS

    class DecodeErrorMQ(_FakeResponseMQ):
        def dequeue(self, timeout: float | None = None):
            reply = super().dequeue(timeout)
            if reply[0] == 1:
                raise ValueError("undecodable reply")
            return reply

    executor = _make_failed_step_executor(enable_ft=False)
    executor.response_mqs = [
        DecodeErrorMQ([(1, success, None), (2, success, "new0")]),
        _FakeResponseMQ([(1, success, "old"), (2, success, "new1")]),
    ]
    first = executor.collective_rpc("first", non_block=True)
    second = executor.collective_rpc("second", non_block=True)
    assert second.poll()
    with pytest.raises(ValueError, match="undecodable reply"):
        first.result()
    assert second.result() == ["new0", "new1"]


@pytest.mark.parametrize("enable_ft", [True, False])
def test_collective_rpc_worker_failure_merges_kv_output(enable_ft):
    """A worker failing with KV output must not lose KV progress (FT only)."""
    executor = _make_failed_step_executor(enable_ft)
    aggregator = KVOutputAggregator(expected_finished_count=2)

    future = executor.collective_rpc(
        "sample_tokens", non_block=True, kv_output_aggregator=aggregator
    )
    expected_error = (
        "One or more workers failed: Worker 0: worker failed"
        if enable_ft
        else "Worker 0 failed with error 'worker failed'"
    )
    with pytest.raises(RuntimeError, match=expected_error):
        future.result()

    if enable_ft:
        assert len(aggregator._salvaged_outputs) == 2
        aggregated = aggregator.aggregate(
            [
                ModelRunnerOutput(req_ids=[]),
                ModelRunnerOutput(req_ids=[]),
            ]
        )
        assert aggregated is not None
        kv = aggregated.kv_connector_output
        assert kv is not None
        assert kv.finished_recving == {"req1"}
        assert kv.invalid_block_ids == {7}
    else:
        assert aggregator._salvaged_outputs == []


@pytest.mark.parametrize("enable_ft", [True, False])
@pytest.mark.parametrize("non_block", [False, True])
@pytest.mark.parametrize("connector", [None, "ec", "kv"])
@pytest.mark.parametrize("second_fails", [False, True])
def test_ft_rpc_failure_keeps_next_rpc_responses_aligned(
    enable_ft, non_block, connector, second_fails
):
    """Retries must consume fresh replies whether FT is enabled or not."""
    executor = _make_failed_step_executor(enable_ft=enable_ft)
    success = WorkerProc.ResponseStatus.SUCCESS
    failure = WorkerProc.ResponseStatus.FAILURE
    executor.response_mqs = [
        _FakeResponseMQ([(1, failure, "device error"), (2, success, "recovered0")]),
        _FakeResponseMQ(
            [
                (1, failure if second_fails else success, "previous step"),
                (2, success, "recovered1"),
            ]
        ),
    ]
    kwargs = {}
    if connector == "ec":
        kwargs["ec_output_aggregator"] = ECOutputAggregator()
    elif connector == "kv":
        kwargs["kv_output_aggregator"] = KVOutputAggregator(expected_finished_count=2)

    expected_error = (
        "Worker 0: device error"
        if enable_ft
        else "Worker 0 failed with error 'device error'"
    )
    with pytest.raises(RuntimeError, match=expected_error) as exc_info:
        ret = executor.collective_rpc("check_health", non_block=non_block, **kwargs)
        if non_block:
            ret.result()

    if enable_ft and second_fails:
        assert "Worker 1: previous step" in str(exc_info.value)

    assert executor.collective_rpc("handle_ft_command") == [
        "recovered0",
        "recovered1",
    ]
