# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Regression tests for MPClient engine monitor shutdown races (#74377).

At interpreter exit, `weakref.finalize` callbacks run in LIFO order. Because
`MPClient.__init__` registers its own finalizer before `launch_core_engines`
creates `CoreEngineProcManager`, `CoreEngineProcManager._finalizer` fires
while `MPClient._finalizer.alive` is still True and `MPClientEngineMonitor`
is still running.

Without marking the process manager as stopped before sending SIGTERM and
checking that state in `MPClient`'s monitor thread, the monitor wakes up when
the child sentinel closes and logs a spurious:

    [shutdown] MPClient: engine core exited unexpectedly; starting cleanup
"""

import gc
import os
import subprocess
import sys
import threading
import weakref
from contextlib import nullcontext
from multiprocessing import connection
from pathlib import Path
from types import SimpleNamespace

import pytest

from vllm.v1.engine import core_client as core_client_module
from vllm.v1.engine import utils as engine_utils
from vllm.v1.engine.core_client import BackgroundResources, MPClient
from vllm.v1.engine.utils import CoreEngineActorManager, CoreEngineProcManager

pytestmark = pytest.mark.cpu_test

UNEXPECTED_EXIT_WARNING = (
    "[shutdown] MPClient: engine core exited unexpectedly; starting cleanup"
)


class _DummyExecutor:
    pass


class _FakeEngineProc:
    """Pipe-backed stand-in for multiprocessing.Process."""

    def __init__(
        self,
        *,
        name: str = "EngineCore",
        terminate_exitcode: int = 0,
    ):
        self.name = name
        self.pid = 99999
        self._terminate_exitcode = terminate_exitcode
        self._recv, self._send = connection.Pipe(duplex=False)
        self._exitcode: int | None = None
        self._lock = threading.Lock()
        self.terminated = False

    @property
    def sentinel(self):
        return self._recv

    @property
    def exitcode(self) -> int | None:
        with self._lock:
            return self._exitcode

    def start(self) -> None:
        pass

    def is_alive(self) -> bool:
        return self.exitcode is None

    def die(self, exitcode: int) -> None:
        with self._lock:
            if self._exitcode is not None:
                return
            self._exitcode = exitcode
        self._send.close()

    def terminate(self) -> None:
        self.terminated = True
        self.die(self._terminate_exitcode)

    def join(self, timeout: float | None = None) -> None:
        pass

    def close_fds(self) -> None:
        self._send.close()
        self._recv.close()


def _make_client_and_manager(
    monkeypatch: pytest.MonkeyPatch,
    *,
    terminate_exitcode: int = 0,
    proc_count: int = 1,
):
    """Build an MPClient + CoreEngineProcManager with real finalizer order."""
    procs: list[_FakeEngineProc] = []
    monitor_waiting = threading.Event()
    monitor_threads: list[threading.Thread] = []

    class _FakeMPContext:
        def Process(self, target=None, name="EngineCore", kwargs=None):
            proc = _FakeEngineProc(
                name=name,
                terminate_exitcode=terminate_exitcode,
            )
            procs.append(proc)
            return proc

    real_wait = engine_utils.connection.wait

    def tracked_wait(object_list, timeout=None):
        monitor_waiting.set()
        return real_wait(object_list, timeout=timeout)

    real_thread_cls = core_client_module.Thread

    def tracked_thread(*args, **kwargs):
        thread = real_thread_cls(*args, **kwargs)
        monitor_threads.append(thread)
        return thread

    monkeypatch.setattr(engine_utils, "get_mp_context", lambda: _FakeMPContext())
    monkeypatch.setattr(
        engine_utils.numa_utils,
        "configure_subprocess",
        lambda *args, **kwargs: nullcontext(),
    )
    monkeypatch.setattr(
        engine_utils,
        "_exited_cleanly",
        lambda proc: proc.exitcode == 0,
    )
    monkeypatch.setattr(engine_utils.connection, "wait", tracked_wait)
    monkeypatch.setattr(core_client_module, "Thread", tracked_thread)

    # Mirror MPClient.__init__: register client finalizer BEFORE constructing
    # CoreEngineProcManager so manager._finalizer runs first in LIFO atexit.
    client = object.__new__(MPClient)
    client.resources = BackgroundResources(ctx=None)
    client._finalizer = weakref.finalize(client, client.resources)

    manager = CoreEngineProcManager(
        local_engine_count=proc_count,
        start_index=0,
        local_start_index=0,
        vllm_config=SimpleNamespace(
            shutdown_timeout=0,
            parallel_config=SimpleNamespace(
                data_parallel_size=proc_count,
                world_size=1,
                local_world_size=1,
                assigned_physical_gpu_ids=list(range(proc_count)),
                use_ray=False,
            ),
        ),
        local_client=True,
        handshake_address="unused",
        executor_class=_DummyExecutor,
        collect_stats=False,
    )
    client.resources.engine_manager = manager
    client.start_engine_core_monitor()

    assert len(monitor_threads) == 1
    monitor_thread = monitor_threads[0]
    assert monitor_waiting.wait(timeout=5.0)
    return client, manager, procs, monitor_thread


def test_finalizer_shutdown_order_does_not_log_unexpected_exit(
    monkeypatch: pytest.MonkeyPatch,
    caplog_vllm,
    disable_log_dedup,
):
    """LIFO finalizer exit: manager._finalizer fires before client._finalizer."""
    client, manager, procs, monitor_thread = _make_client_and_manager(
        monkeypatch,
        terminate_exitcode=0,
    )

    try:
        assert client._finalizer.alive
        assert manager._finalizer.alive

        # Simulate Python's LIFO atexit finalizer execution: manager runs first
        # while client._finalizer is still alive, and let the monitor thread
        # complete before client._finalizer fires (the exact race window).
        manager._finalizer()
        monitor_thread.join(timeout=5.0)

        assert not monitor_thread.is_alive()
        assert manager.manager_stopped.is_set()
        assert manager.failed_proc_name is None
        assert UNEXPECTED_EXIT_WARNING not in caplog_vllm.text
        assert client._finalizer.alive
        assert not client.resources.engine_dead

        # Next in LIFO order: client finalizer cleans up background resources.
        client._finalizer()
        assert client.resources.engine_dead
        assert UNEXPECTED_EXIT_WARNING not in caplog_vllm.text
    finally:
        client.shutdown()
        for proc in procs:
            proc.close_fds()


def test_finalizer_force_kill_does_not_log_unexpected_exit(
    monkeypatch: pytest.MonkeyPatch,
    caplog_vllm,
    disable_log_dedup,
):
    """Non-zero exit during manager finalizer shutdown must not warn."""
    client, manager, procs, monitor_thread = _make_client_and_manager(
        monkeypatch,
        terminate_exitcode=-9,
    )

    try:
        manager._finalizer()
        monitor_thread.join(timeout=5.0)

        assert not monitor_thread.is_alive()
        assert manager.manager_stopped.is_set()
        assert manager.failed_proc_name is None
        assert UNEXPECTED_EXIT_WARNING not in caplog_vllm.text
        assert client._finalizer.alive
        assert not client.resources.engine_dead
    finally:
        client.shutdown()
        for proc in procs:
            proc.close_fds()


def test_explicit_client_shutdown_does_not_log_unexpected_exit(
    monkeypatch: pytest.MonkeyPatch,
    caplog_vllm,
    disable_log_dedup,
):
    """Explicit client.shutdown() cleanly stops monitor without warning."""
    client, manager, procs, monitor_thread = _make_client_and_manager(monkeypatch)
    try:
        client.shutdown()
        monitor_thread.join(timeout=5.0)

        assert not monitor_thread.is_alive()
        assert manager.manager_stopped.is_set()
        assert manager.failed_proc_name is None
        assert client.resources.stop_requested
        assert client.resources.engine_dead
        assert UNEXPECTED_EXIT_WARNING not in caplog_vllm.text
    finally:
        for proc in procs:
            proc.close_fds()


def test_explicit_manager_shutdown_does_not_log_unexpected_exit(
    monkeypatch: pytest.MonkeyPatch,
    caplog_vllm,
    disable_log_dedup,
):
    """Direct manager.shutdown() while client is alive must not warn."""
    client, manager, procs, monitor_thread = _make_client_and_manager(monkeypatch)
    try:
        manager.shutdown()
        monitor_thread.join(timeout=5.0)

        assert not monitor_thread.is_alive()
        assert manager.manager_stopped.is_set()
        assert manager.failed_proc_name is None
        assert client._finalizer.alive
        assert not client.resources.engine_dead
        assert UNEXPECTED_EXIT_WARNING not in caplog_vllm.text
    finally:
        client.shutdown()
        for proc in procs:
            proc.close_fds()


@pytest.mark.parametrize("exitcode", [-9, 1])
def test_unexpected_nonzero_exit_logs_warning_and_triggers_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    caplog_vllm,
    disable_log_dedup,
    exitcode: int,
):
    """Genuine non-zero crash logs warning, sets engine_dead, and cleans up."""
    client, manager, procs, monitor_thread = _make_client_and_manager(
        monkeypatch, proc_count=2
    )
    try:
        procs[0].die(exitcode)
        monitor_thread.join(timeout=5.0)

        assert not monitor_thread.is_alive()
        assert UNEXPECTED_EXIT_WARNING in caplog_vllm.text
        assert client.resources.engine_dead
        assert not client.resources.stop_requested
        assert not client._finalizer.alive
        assert manager.failed_proc_name == "EngineCore_DP0"
        assert procs[1].terminated
    finally:
        client.shutdown()
        for proc in procs:
            proc.close_fds()


def test_unexpected_clean_exit_still_logs_warning_and_triggers_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    caplog_vllm,
    disable_log_dedup,
):
    """Unexpected exit 0 while manager is NOT stopped still warns & cleans up."""
    client, manager, procs, monitor_thread = _make_client_and_manager(monkeypatch)
    try:
        procs[0].die(0)
        monitor_thread.join(timeout=5.0)

        assert not monitor_thread.is_alive()
        assert UNEXPECTED_EXIT_WARNING in caplog_vllm.text
        assert client.resources.engine_dead
        assert not client.resources.stop_requested
        assert not client._finalizer.alive
        # Clean exit still leaves failed_proc_name unset for supervisor shutdown.
        assert manager.failed_proc_name is None
    finally:
        client.shutdown()
        for proc in procs:
            proc.close_fds()


def test_proc_manager_finalizer_does_not_prevent_gc(monkeypatch: pytest.MonkeyPatch):
    """CoreEngineProcManager's finalizer must not hold a strong ref to self."""
    procs: list[_FakeEngineProc] = []

    class _FakeMPContext:
        def Process(self, target=None, name="EngineCore", kwargs=None):
            proc = _FakeEngineProc(name=name)
            procs.append(proc)
            return proc

    monkeypatch.setattr(engine_utils, "get_mp_context", lambda: _FakeMPContext())
    monkeypatch.setattr(
        engine_utils.numa_utils,
        "configure_subprocess",
        lambda *args, **kwargs: nullcontext(),
    )

    manager = CoreEngineProcManager(
        local_engine_count=1,
        start_index=0,
        local_start_index=0,
        vllm_config=SimpleNamespace(
            shutdown_timeout=0,
            parallel_config=SimpleNamespace(
                data_parallel_size=1,
                assigned_physical_gpu_ids=None,
                use_ray=False,
            ),
        ),
        local_client=True,
        handshake_address="unused",
        executor_class=_DummyExecutor,
        collect_stats=False,
    )
    stopped_event = manager.manager_stopped
    manager_ref = weakref.ref(manager)

    try:
        del manager
        gc.collect()

        assert manager_ref() is None
        assert stopped_event.is_set()
        assert procs[0].terminated
    finally:
        for proc in procs:
            proc.close_fds()


@pytest.mark.parametrize("intentional_shutdown", [True, False])
def test_actor_manager_monitor_intentional_vs_unexpected_exit(
    monkeypatch: pytest.MonkeyPatch,
    caplog_vllm,
    disable_log_dedup,
    intentional_shutdown: bool,
):
    """CoreEngineActorManager distinguishes intentional stop from actor crash."""

    class _FakeRayActorError(Exception):
        pass

    actor_done = threading.Event()
    wait_entered = threading.Event()
    killed_actors: list[object] = []

    def fake_wait(refs, timeout=None):
        wait_entered.set()
        if actor_done.wait(timeout=5.0):
            return list(refs), []
        return [], list(refs)

    def fake_get(_ref):
        raise _FakeRayActorError("actor died")

    def fake_kill(actor):
        killed_actors.append(actor)
        actor_done.set()

    fake_ray = SimpleNamespace(
        wait=fake_wait,
        get=fake_get,
        kill=fake_kill,
        exceptions=SimpleNamespace(RayActorError=_FakeRayActorError),
        util=SimpleNamespace(remove_placement_group=lambda _pg: None),
    )
    monkeypatch.setitem(sys.modules, "ray", fake_ray)

    monitor_threads: list[threading.Thread] = []
    real_thread_cls = core_client_module.Thread

    def tracked_thread(*args, **kwargs):
        thread = real_thread_cls(*args, **kwargs)
        monitor_threads.append(thread)
        return thread

    monkeypatch.setattr(core_client_module, "Thread", tracked_thread)

    actor_manager = object.__new__(CoreEngineActorManager)
    actor_manager.manager_stopped = threading.Event()
    actor_manager.failed_proc_name = None
    actor_manager.local_engine_actors = ["actor-0"]
    actor_manager.remote_engine_actors = []
    actor_manager.created_placement_groups = []
    actor_manager.run_refs = ["ref-0"]

    client = object.__new__(MPClient)
    client.resources = BackgroundResources(ctx=None, engine_manager=actor_manager)
    client._finalizer = weakref.finalize(client, client.resources)
    client.start_engine_core_monitor()

    assert len(monitor_threads) == 1
    monitor_thread = monitor_threads[0]
    assert wait_entered.wait(timeout=5.0)

    try:
        if intentional_shutdown:
            actor_manager.shutdown()
            monitor_thread.join(timeout=5.0)

            assert not monitor_thread.is_alive()
            assert actor_manager.failed_proc_name is None
            assert client._finalizer.alive
            assert not client.resources.engine_dead
            assert UNEXPECTED_EXIT_WARNING not in caplog_vllm.text
        else:
            actor_done.set()
            monitor_thread.join(timeout=5.0)

            assert not monitor_thread.is_alive()
            assert actor_manager.failed_proc_name == "Actor ref-0"
            assert client.resources.engine_dead
            assert not client.resources.stop_requested
            assert not client._finalizer.alive
            assert UNEXPECTED_EXIT_WARNING in caplog_vllm.text
    finally:
        client.shutdown()


def test_real_interpreter_exit_does_not_log_unexpected_exit():
    """End-to-end check of real atexit LIFO finalization with a live child."""
    script = """
import multiprocessing
import signal
import sys
import time
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

from vllm.v1.engine import utils as engine_utils
from vllm.v1.engine.core_client import BackgroundResources, MPClient
from vllm.v1.engine.utils import CoreEngineProcManager


def _fake_engine_core(**_kwargs):
    signal.signal(signal.SIGTERM, lambda _s, _f: sys.exit(0))
    while True:
        time.sleep(10)


fork_ctx = multiprocessing.get_context("fork")


class _ForkContext:
    def Process(self, target=None, name="EngineCore", kwargs=None):
        return fork_ctx.Process(target=_fake_engine_core, name=name)


class _DummyExecutor:
    pass


engine_utils.get_mp_context = lambda: _ForkContext()
engine_utils.numa_utils.configure_subprocess = (
    lambda *args, **kwargs: nullcontext()
)

# Pause briefly after manager shutdown finishes so MPClientEngineMonitor always
# wakes up and checks state before MPClient._finalizer runs next in LIFO order.
real_shutdown = engine_utils.shutdown


def _slow_shutdown(procs, timeout=None):
    print("MANAGER_FINALIZER_START", flush=True)
    real_shutdown(procs, timeout=timeout)
    time.sleep(0.2)
    print("MANAGER_FINALIZER_END", flush=True)


engine_utils.shutdown = _slow_shutdown

# Hold client in module globals without calling client.shutdown(), mirroring
# a normal `llm = LLM(...)` script exiting through weakref.finalize._exitfunc().
client = object.__new__(MPClient)
resources = BackgroundResources(ctx=None)
client.resources = resources


def _finalize_client():
    print("CLIENT_FINALIZER_START", flush=True)
    resources()


client._finalizer = weakref.finalize(client, _finalize_client)

manager = CoreEngineProcManager(
    local_engine_count=1,
    start_index=0,
    local_start_index=0,
    vllm_config=SimpleNamespace(
        shutdown_timeout=0,
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            assigned_physical_gpu_ids=None,
            use_ray=False,
        ),
    ),
    local_client=True,
    handshake_address="unused",
    executor_class=_DummyExecutor,
    collect_stats=False,
)
client.resources.engine_manager = manager
client.start_engine_core_monitor()
time.sleep(0.05)
"""
    project_root = str(Path(__file__).resolve().parents[3])
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{project_root}{os.pathsep}{existing_pp}" if existing_pp else project_root
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    combined_output = result.stdout + result.stderr
    assert result.returncode == 0, combined_output
    assert "MANAGER_FINALIZER_START" in result.stdout
    assert "MANAGER_FINALIZER_END" in result.stdout
    assert "CLIENT_FINALIZER_START" in result.stdout
    assert result.stdout.index("MANAGER_FINALIZER_END") < result.stdout.index(
        "CLIENT_FINALIZER_START"
    )
    assert UNEXPECTED_EXIT_WARNING not in combined_output
