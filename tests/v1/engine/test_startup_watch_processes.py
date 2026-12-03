# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import sys
from contextlib import nullcontext
from multiprocessing import connection, get_context
from multiprocessing.process import BaseProcess
from threading import Event
from time import monotonic
from types import SimpleNamespace
from unittest.mock import MagicMock

import msgspec
import pytest
import torch
import zmq

import vllm.platforms as platforms
from vllm.config import CacheConfig, ParallelConfig, WatchdogConfig
from vllm.config.utils import hash_config
from vllm.utils import torch_utils
from vllm.v1.engine import coordinator as coordinator_module
from vllm.v1.engine import core as core_module
from vllm.v1.engine import utils as engine_utils
from vllm.v1.engine.core import EngineCoreProc, EngineShutdownState
from vllm.v1.engine.utils import (
    CoreEngine,
    CoreEngineLaunch,
    CoreEngineProcManager,
    CoreEngineState,
    EngineZmqAddresses,
    wait_for_engine_startup,
)
from vllm.v1.executor import UniProcExecutor, multiproc_executor

pytestmark = pytest.mark.skip_global_cleanup


@pytest.mark.parametrize(
    "tcp_config",
    [
        pytest.param({"data_parallel_size_local": 1}, id="tcp-engines"),
        pytest.param(
            {"data_parallel_size_local": 2, "data_parallel_hybrid_lb": True},
            id="tcp-frontend",
        ),
    ],
)
def test_dp_coordinator_startup_timeout(
    monkeypatch: pytest.MonkeyPatch, tcp_config: dict
):
    """The configured timeout bounds the TCP address wait."""
    context = MagicMock()
    context.Pipe.return_value = (MagicMock(), MagicMock())
    monkeypatch.setattr(coordinator_module, "get_mp_context", lambda: context)
    # Nothing becomes ready, which is how an expired wait looks.
    wait = MagicMock(return_value=[])
    monkeypatch.setattr(connection, "wait", wait)
    shutdown = MagicMock()
    monkeypatch.setattr(coordinator_module, "shutdown", shutdown)
    parallel_config = ParallelConfig(
        data_parallel_size=2,
        data_parallel_coordinator_startup_timeout_seconds=300,
        **tcp_config,
    )

    with pytest.raises(RuntimeError, match="timeout=300 seconds"):
        coordinator_module.DPCoordinator(parallel_config)

    assert wait.call_args.kwargs["timeout"] == 300
    shutdown.assert_called_once_with([context.Process.return_value])


def _run_coordinator_after_release(release_bind, target, kwargs):
    if release_bind.wait(timeout=30):
        target(**kwargs)


class _BindGateContext:
    def __init__(self):
        # Avoid re-importing torch in the child on Linux.
        self._context = (
            get_context("fork") if sys.platform == "linux" else get_context("spawn")
        )
        self.release_bind = self._context.Event()

    def Pipe(self, duplex: bool):
        return self._context.Pipe(duplex=duplex)

    def Process(self, *, target, kwargs, **options):
        return self._context.Process(
            target=_run_coordinator_after_release,
            args=(self.release_bind, target, kwargs),
            **options,
        )


@pytest.fixture
def coordinator_bind_gate(monkeypatch: pytest.MonkeyPatch):
    context = _BindGateContext()
    monkeypatch.setattr(coordinator_module, "get_mp_context", lambda: context)
    return context.release_bind


def test_dp_coordinator_ipc_connect_before_bind(coordinator_bind_gate):
    """IPC peers can subscribe before the coordinator binds and receive READY."""
    coordinator = coordinator_module.DPCoordinator(
        ParallelConfig(
            data_parallel_size=2,
            data_parallel_size_local=2,
            data_parallel_coordinator_startup_timeout_seconds=1,
        )
    )
    try:
        engine_input, engine_output = coordinator.get_engine_socket_addresses()
        assert all(
            address.startswith("ipc://")
            for address in (
                coordinator.get_stats_publish_address(),
                engine_input,
                engine_output,
            )
        )
        with (
            zmq.Context() as zmq_context,
            zmq_context.socket(zmq.XSUB) as rank0,
            zmq_context.socket(zmq.XSUB) as rank1,
        ):
            for rank in (rank0, rank1):
                rank.linger = 0
                rank.rcvtimeo = 30_000
                rank.connect(engine_input)
                rank.send(b"\x01")
            coordinator_bind_gate.set()
            assert rank0.recv() == b"READY"
            assert rank1.recv() == b"READY"
        coordinator.check_bound(block=True)
    finally:
        coordinator.shutdown()


@pytest.mark.usefixtures("coordinator_bind_gate")
def test_dp_coordinator_ipc_bind_timeout_fails_startup(
    monkeypatch: pytest.MonkeyPatch,
):
    """A live IPC coordinator that never binds is stopped during startup."""
    monkeypatch.setattr(engine_utils, "STARTUP_POLL_PERIOD_MS", 20)
    parallel_config = ParallelConfig(
        data_parallel_size=2,
        data_parallel_size_local=2,
        data_parallel_coordinator_startup_timeout_seconds=1,
    )
    start = monotonic()
    coordinator = coordinator_module.DPCoordinator(parallel_config)
    try:
        assert coordinator.proc.is_alive()
        launch = CoreEngineLaunch(
            engine_manager=None,
            coordinator=coordinator,
            addresses=EngineZmqAddresses(inputs=[], outputs=[]),
            tensor_queue=None,
        )
        with (
            zmq.Context() as context,
            context.socket(zmq.ROUTER) as handshake_socket,
            pytest.raises(RuntimeError, match="within timeout=1 seconds"),
        ):
            wait_for_engine_startup(
                handshake_socket,
                [CoreEngine(index=0), CoreEngine(index=1)],
                parallel_config,
                coordinated_dp=False,
                cache_config=CacheConfig(),
                launch=launch,
            )
        assert monotonic() - start >= 1
        assert not coordinator.proc.is_alive()
    finally:
        coordinator.shutdown()


@pytest.mark.parametrize(
    (
        "executor_class",
        "local_engine_count",
        "initial_threads",
        "user_threads",
        "fail_start",
        "expected",
    ),
    [
        (UniProcExecutor, 1, 192, None, False, (12, "12", "1")),
        (UniProcExecutor, 2, 192, None, False, (6, "6", "1")),
        (UniProcExecutor, 2, 192, None, True, (6, "6", "1")),
        (UniProcExecutor, 2, 5, None, False, (5, "5", "1")),
        (UniProcExecutor, 2, 1, None, False, (1, "1", "1")),
        (UniProcExecutor, 2, 5, "5", False, (5, "5", None)),
        (
            multiproc_executor.MultiprocExecutor,
            2,
            192,
            None,
            False,
            (192, None, None),
        ),
    ],
)
def test_engine_core_startup_threads_are_scoped_to_launch(
    monkeypatch: pytest.MonkeyPatch,
    executor_class,
    local_engine_count: int,
    initial_threads: int,
    user_threads: str | None,
    fail_start: bool,
    expected: tuple[int, str | None, str | None],
):
    """UniProc workers inherit their CPU share and restore the parent."""
    marker = torch_utils.OMP_NUM_THREADS_SET_BY_VLLM
    monkeypatch.delenv(marker, raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    if user_threads is not None:
        monkeypatch.setenv("OMP_NUM_THREADS", user_threads)
    monkeypatch.setattr(torch_utils, "available_cpu_count", lambda: 12)
    platform = SimpleNamespace(
        is_cpu=lambda: False,
        is_cuda_alike=lambda: True,
        is_rocm=lambda: False,
        is_xpu=lambda: False,
    )
    monkeypatch.setattr(engine_utils, "current_platform", platform)
    threads = SimpleNamespace(count=initial_threads)
    setter_calls = []

    def set_threads(count):
        setter_calls.append(count)
        threads.count = count

    monkeypatch.setattr(torch, "get_num_threads", lambda: threads.count)
    monkeypatch.setattr(torch, "set_num_threads", set_threads)
    start_states = []

    def thread_state():
        return (
            threads.count,
            os.environ.get("OMP_NUM_THREADS"),
            os.environ.get(marker),
        )

    def start_process():
        start_states.append(thread_state())
        if fail_start:
            raise RuntimeError("start failed")

    def get_context():
        assert thread_state() == (initial_threads, user_threads, None)
        return SimpleNamespace(
            Process=lambda **kwargs: SimpleNamespace(
                name=kwargs["name"],
                exitcode=1 if fail_start else None,
                start=start_process,
            )
        )

    monkeypatch.setattr(engine_utils, "get_mp_context", get_context)
    monkeypatch.setattr(engine_utils, "shutdown", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        engine_utils.numa_utils,
        "configure_subprocess",
        lambda *args, **kwargs: nullcontext(),
    )
    with (
        pytest.raises(RuntimeError, match="start failed")
        if fail_start
        else nullcontext()
    ):
        manager = CoreEngineProcManager(
            local_engine_count=local_engine_count,
            start_index=0,
            local_start_index=0,
            vllm_config=SimpleNamespace(
                shutdown_timeout=0,
                parallel_config=SimpleNamespace(
                    data_parallel_size=local_engine_count,
                    assigned_physical_gpu_ids=None,
                    use_ray=False,
                ),
            ),
            local_client=True,
            handshake_address="unused",
            executor_class=executor_class,
            collect_stats=False,
        )
        manager._finalizer.detach()
    assert start_states == [expected] * (1 if fail_start else local_engine_count)
    assert thread_state() == (initial_threads, user_threads, None)
    assert setter_calls == (
        [expected[0], initial_threads]
        if executor_class is UniProcExecutor and expected[0] < initial_threads
        else []
    )


@pytest.mark.parametrize(
    (
        "is_rocm",
        "worker_timeout",
        "request_timeout",
        "manager_timeout",
        "process_timeout",
    ),
    [
        (True, None, 0, 0, 15.0),
        (True, None, 0, 7, 7),
        (True, None, 0, None, 15.0),
        (False, None, 0, None, None),
        (True, None, 7, None, None),
        (False, None, 0, 0, 0),
        (True, None, 7, 0, 0),
        (False, "30", 0, 0, 30.0),
        (False, "30", 7, 0, 0),
        (False, "30", 0, None, 30.0),
    ],
)
def test_engine_core_process_shutdown_timeout(
    monkeypatch: pytest.MonkeyPatch,
    is_rocm: bool,
    worker_timeout: str | None,
    request_timeout: float | None,
    manager_timeout: float | None,
    process_timeout: float | None,
):
    if worker_timeout is None:
        monkeypatch.delenv("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", raising=False)
    else:
        monkeypatch.setenv("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", worker_timeout)
    manager = object.__new__(CoreEngineProcManager)
    manager._request_shutdown_timeout = request_timeout
    manager.manager_stopped = Event()
    manager.processes = [BaseProcess()]
    detach_results = iter((object(), None))
    manager._finalizer = SimpleNamespace(detach=lambda: next(detach_results))

    shutdown_calls = []
    monkeypatch.setattr(
        engine_utils,
        "current_platform",
        SimpleNamespace(is_rocm=lambda: is_rocm),
    )
    monkeypatch.setattr(
        engine_utils,
        "shutdown",
        lambda processes, timeout: shutdown_calls.append((processes, timeout)),
    )

    manager.shutdown(timeout=manager_timeout)
    manager.shutdown(timeout=manager_timeout)

    assert manager.manager_stopped.is_set()
    assert shutdown_calls == [(manager.processes, process_timeout)]


@pytest.mark.parametrize(
    (
        "is_rocm",
        "shutdown_state",
        "has_work",
        "shutdown_timeout",
        "exit_code",
        "expected_calls",
    ),
    [
        (
            True,
            EngineShutdownState.SHUTTING_DOWN,
            False,
            0,
            None,
            ["shutdown", "freeze"],
        ),
        (False, EngineShutdownState.SHUTTING_DOWN, False, 0, None, ["shutdown"]),
        (True, EngineShutdownState.RUNNING, False, 0, None, ["shutdown"]),
        (True, EngineShutdownState.SHUTTING_DOWN, True, 0, None, ["shutdown"]),
        (True, EngineShutdownState.SHUTTING_DOWN, False, 7, None, ["shutdown"]),
        (True, EngineShutdownState.SHUTTING_DOWN, False, 0, 1, ["shutdown"]),
    ],
)
def test_freeze_gc_after_clean_rocm_engine_core_shutdown(
    monkeypatch: pytest.MonkeyPatch,
    is_rocm: bool,
    shutdown_state: EngineShutdownState,
    has_work: bool,
    shutdown_timeout: int,
    exit_code: int | None,
    expected_calls: list[str],
):
    calls: list[str] = []
    vllm_config = SimpleNamespace(
        shutdown_timeout=shutdown_timeout,
        # run_engine_core starts the watchdog from this field. The default
        # config has no dump_dir, so start_watch_dog returns immediately.
        watchdog_config=WatchdogConfig(),
    )
    proc = SimpleNamespace(
        shutdown_state=EngineShutdownState.RUNNING,
        has_work=lambda: has_work,
        vllm_config=vllm_config,
        # Mirrors EngineCore._send_engine_dead, which run_engine_core calls
        # from its fatal-error handler.
        _send_engine_dead=lambda: None,
    )

    def run_busy_loop():
        proc.shutdown_state = shutdown_state
        raise SystemExit(exit_code)

    proc.run_busy_loop = run_busy_loop
    proc.shutdown = lambda: calls.append("shutdown")
    parallel_config = SimpleNamespace(
        data_parallel_size=1,
        numa_bind=False,
        reconfigure_for_independent_dp_rank=lambda: None,
    )
    vllm_config.parallel_config = parallel_config

    for name in (
        "maybe_register_config_serialize_by_value",
        "set_process_title",
        "maybe_init_worker_tracer",
        "decorate_logs",
    ):
        monkeypatch.setattr(core_module, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(core_module, "EngineCoreProc", lambda *args, **kwargs: proc)
    monkeypatch.setattr(
        core_module,
        "SignalCallback",
        lambda callback: SimpleNamespace(trigger=lambda: None, stop=lambda: None),
    )
    monkeypatch.setattr(core_module.signal, "signal", lambda *args: None)
    monkeypatch.setattr(
        platforms, "current_platform", SimpleNamespace(is_rocm=lambda: is_rocm)
    )
    monkeypatch.setattr(core_module.gc, "freeze", lambda: calls.append("freeze"))

    with pytest.raises(SystemExit):
        EngineCoreProc.run_engine_core(vllm_config=vllm_config)

    assert calls == expected_calls


class _FinishedProcess(BaseProcess):
    name = "RustFrontend"

    def __init__(self, sentinel: int):
        super().__init__()
        self._sentinel_fd = sentinel

    @property
    def sentinel(self) -> int:
        return self._sentinel_fd

    @property
    def exitcode(self) -> int | None:
        return 1


def test_wait_for_engine_startup_reports_watched_process_exit():
    """Update the startup test argument so it reaches frontend failure handling."""
    ctx = zmq.Context()
    handshake_socket = ctx.socket(zmq.ROUTER)
    recv, send = connection.Pipe(duplex=False)
    send.close()

    parallel_config = SimpleNamespace(
        data_parallel_size_local=1,
        data_parallel_hybrid_lb=False,
        data_parallel_external_lb=False,
    )

    try:
        launch = CoreEngineLaunch(
            engine_manager=None,
            coordinator=None,
            addresses=EngineZmqAddresses(inputs=[], outputs=[]),
            tensor_queue=None,
        )
        launch.watched_frontend_processes = [_FinishedProcess(recv.fileno())]
        with pytest.raises(RuntimeError) as exc_info:
            wait_for_engine_startup(
                handshake_socket,
                [CoreEngine()],
                parallel_config,
                coordinated_dp=False,
                cache_config=None,
                launch=launch,
            )
    finally:
        recv.close()
        handshake_socket.close(linger=0)
        ctx.term()

    assert "Frontend process failed during engine core initialization" in str(
        exc_info.value
    )
    assert "Failed frontend proc(s): {'RustFrontend': 1}" in str(exc_info.value)


def _engine_config_hash(**overrides) -> str:
    """Hash of an engine's ParallelConfig after engine initialization."""
    config = ParallelConfig(data_parallel_size=2, data_parallel_size_local=2)
    for name, value in overrides.items():
        setattr(config, name, value)
    return hash_config(config)


def _run_dp_startup_handshake(engine_hashes: list[str]) -> list[CoreEngine]:
    """Drive wait_for_engine_startup with HELLO and READY from each engine."""
    parallel_config = ParallelConfig(
        data_parallel_size=len(engine_hashes),
        data_parallel_size_local=len(engine_hashes),
    )
    core_engines = [CoreEngine(index=i) for i in range(len(engine_hashes))]
    launch = CoreEngineLaunch(
        engine_manager=None,
        coordinator=None,
        addresses=EngineZmqAddresses(inputs=[], outputs=[]),
        tensor_queue=None,
    )
    ctx = zmq.Context()
    handshake_socket = ctx.socket(zmq.ROUTER)
    handshake_socket.bind("inproc://dp-startup-handshake")
    engine_sockets = []
    try:
        for engine, config_hash in zip(core_engines, engine_hashes):
            engine_socket = ctx.socket(zmq.DEALER)
            engine_socket.setsockopt(zmq.IDENTITY, engine.identity)
            engine_socket.connect("inproc://dp-startup-handshake")
            engine_sockets.append(engine_socket)
            for msg in (
                {"status": "HELLO", "local": True, "headless": False},
                {
                    "status": "READY",
                    "local": True,
                    "headless": False,
                    "parallel_config_hash": config_hash,
                },
            ):
                engine_socket.send(msgspec.msgpack.encode(msg))
        wait_for_engine_startup(
            handshake_socket,
            core_engines,
            parallel_config,
            coordinated_dp=True,
            cache_config=None,
            launch=launch,
        )
    finally:
        for engine_socket in engine_sockets:
            engine_socket.close(linger=0)
        handshake_socket.close(linger=0)
        ctx.term()
    return core_engines


def test_wait_for_engine_startup_accepts_engine_resolved_config():
    """Engines that agree with each other start even when their hash differs
    from the front-end's, as when NIXL with DCP resolves the interleave size
    during engine initialization."""
    engine_hash = _engine_config_hash(cp_kv_cache_interleave_size=64)
    assert engine_hash != _engine_config_hash()

    core_engines = _run_dp_startup_handshake([engine_hash, engine_hash])

    assert all(engine.state == CoreEngineState.READY for engine in core_engines)


def test_wait_for_engine_startup_rejects_mismatched_engine_config():
    engine_hashes = [
        _engine_config_hash(),
        _engine_config_hash(enable_expert_parallel=True),
    ]

    with pytest.raises(RuntimeError, match="Configuration mismatch detected"):
        _run_dp_startup_handshake(engine_hashes)
