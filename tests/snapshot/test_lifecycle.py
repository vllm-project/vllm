# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import json
import os
import shutil
import stat
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from vllm.config import (
    KVEventsConfig,
    KVTransferConfig,
    ModelConfig,
    MultiModalConfig,
    ObservabilityConfig,
    ParallelConfig,
    VllmConfig,
)
from vllm.entrypoints.serve.dev.sleep.api_router import attach_router as attach_sleep
from vllm.entrypoints.serve.exception_handling.register import init_exception_handler
from vllm.entrypoints.serve.instrumentator.health import router as health_router
from vllm.snapshot.lifecycle import (
    EngineSnapshotController,
    SnapshotState,
    init_engine_snapshot,
    validate_engine_snapshot,
)
from vllm.snapshot.providers import (
    CriuCudaSnapshotProvider,
    SnapshotCaptureFatalError,
    SnapshotCaptureResult,
    SnapshotRestoreResult,
)
from vllm.v1.engine import CheckpointState
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.executor.uniproc_executor import (
    ExecutorWithExternalLauncher,
    UniProcExecutor,
)


def _spawn_sigusr2_sleeper() -> subprocess.Popen[str]:
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import signal, time; "
                "signal.signal(signal.SIGUSR2, lambda *_: None); "
                "print('ready', flush=True); "
                "time.sleep(60)"
            ),
        ],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert proc.stdout is not None and proc.stdout.readline().strip() == "ready"
    return proc


class _FakeProvider:
    """In-test provider simulating process-exit capture and fresh restore."""

    def __init__(self, procs: list[subprocess.Popen[str]]) -> None:
        self.procs = procs
        self.capture_error: Exception | None = None
        self.restore_error: Exception | None = None
        self.kill_source_on_capture = True
        self.aborted = False

    def capture(self, root_pid: int, snapshot_dir: Path) -> SnapshotCaptureResult:
        snapshot_dir.mkdir(parents=False, mode=0o700, exist_ok=False)
        if self.capture_error is not None:
            exc = self.capture_error
            self.capture_error = None
            raise exc
        (snapshot_dir / "root.pid").write_text(f"{root_pid}\n")
        if self.kill_source_on_capture:
            for proc in self.procs:
                if proc.pid == root_pid and proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)
        return SnapshotCaptureResult(
            root_pid=root_pid,
            root_cmdline=("VLLM::EngineCore",),
            process_tree=(root_pid, root_pid + 100_000),
            provider="fake",
        )

    def restore(
        self,
        snapshot_dir: Path,
        *,
        expected_root_pid: int,
        expected_cmdline: tuple[str, ...] | None = None,
        expected_pids: tuple[int, ...] | None = None,
    ) -> tuple[SnapshotRestoreResult, int]:
        if self.restore_error is not None:
            exc = self.restore_error
            self.restore_error = None
            raise exc
        assert int((snapshot_dir / "root.pid").read_text()) == expected_root_pid
        assert expected_cmdline == ("VLLM::EngineCore",)
        assert expected_pids == (expected_root_pid, expected_root_pid + 100_000)
        restored = _spawn_sigusr2_sleeper()
        self.procs.append(restored)
        return (
            SnapshotRestoreResult(root_pid=restored.pid, provider="fake"),
            os.pidfd_open(restored.pid),
        )

    def cleanup_snapshot_dir(self, snapshot_dir: Path) -> None:
        if snapshot_dir.exists() or snapshot_dir.is_symlink():
            shutil.rmtree(snapshot_dir, ignore_errors=False)

    def abort(self) -> None:
        self.aborted = True


class _FakeEngineCore:
    def __init__(self, owner: "_FakeEngineClient") -> None:
        self._owner = owner
        self.core_engines = {b"\x00\x00"}
        self.input_socket = None

    async def call_utility_async(self, method: str, *args: Any) -> None:
        assert method == "snapshot_detach_io"
        await self._owner.detach_io(args[0])


class _FakeEngineClient:
    def __init__(self) -> None:
        self.calls: list[Any] = []
        self.unfinished = 0
        self.sleeping = False
        self.checkpoint_state_value = CheckpointState.RUNNING
        self.prepare_refusal: str | None = None
        self.prepare_raises_after_start: Exception | None = None
        self.prepare_started: asyncio.Event | None = None
        self.prepare_release: asyncio.Event | None = None
        self.restore_error: Exception | None = None
        self.detach_error: Exception | None = None
        self.detach_actually_detached = False
        self.detach_marker_state = "detached"
        self.is_detached = False
        self.attach_entered: asyncio.Event | None = None
        self.attach_release: asyncio.Event | None = None
        self.attach_error: Exception | None = None
        self.healthy = True
        self.engine_core = _FakeEngineCore(self)

    def get_num_unfinished_requests(self) -> int:
        return self.unfinished

    async def checkpoint_prepare(
        self, mode: str = "abort", release_weights: bool = False
    ) -> str | None:
        self.calls.append(("checkpoint_prepare", mode, release_weights))
        if self.prepare_started is not None:
            self.prepare_started.set()
        if self.prepare_release is not None:
            await self.prepare_release.wait()
        if self.prepare_refusal is not None:
            return self.prepare_refusal
        self.checkpoint_state_value = CheckpointState.PREPARED
        if self.prepare_raises_after_start is not None:
            exc = self.prepare_raises_after_start
            self.prepare_raises_after_start = None
            raise exc
        return None

    async def checkpoint_state(self) -> tuple[CheckpointState, str | None]:
        self.calls.append("checkpoint_state")
        if self.is_detached:
            raise TimeoutError("engine detached")
        return self.checkpoint_state_value, None

    async def checkpoint_restore(self) -> None:
        self.calls.append("checkpoint_restore")
        if self.restore_error is not None:
            exc = self.restore_error
            self.restore_error = None
            raise exc
        self.checkpoint_state_value = CheckpointState.RUNNING

    async def detach_io(self, ticket: dict[str, Any]) -> None:
        self.calls.append(("detach_io", ticket["snapshot_id"]))
        if self.detach_actually_detached:
            self.is_detached = True
        if self.detach_error is not None:
            exc = self.detach_error
            self.detach_error = None
            raise exc
        marker = {
            "pid": ticket["root_pid"],
            "nonce": ticket["nonce"],
            "generation": ticket["generation"],
            "snapshot_id": ticket["snapshot_id"],
            "state": self.detach_marker_state,
        }
        Path(ticket["marker_path"]).write_text(json.dumps(marker))

    async def wait_for_attach(self, identity: dict[str, Any], timeout: float) -> None:
        self.calls.append(("wait_for_attach", identity["snapshot_id"], timeout))
        if self.attach_entered is not None:
            self.attach_entered.set()
        if self.attach_release is not None:
            await self.attach_release.wait()
        if self.attach_error is not None:
            exc = self.attach_error
            self.attach_error = None
            raise exc
        self.is_detached = False

    async def check_health(self) -> None:
        self.calls.append("check_health")
        if not self.healthy:
            raise EngineDeadError()

    async def sleep(
        self, level: int = 1, mode: str = "abort", reset_connector: bool = True
    ) -> None:
        self.calls.append(("sleep", level, mode, reset_connector))
        self.sleeping = True

    async def wake_up(self, tags: list[str] | None = None) -> bool:
        self.calls.append(("wake_up", tags))
        self.sleeping = False
        return True

    async def is_sleeping(self) -> bool:
        return self.sleeping


def _build_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    procs: list[subprocess.Popen[str]] | None = None,
    root_pid: int | None = None,
    enabled: bool = True,
    root_path: str = "",
    snapshot_subpath: str = "nested/snaps",
) -> tuple[FastAPI, _FakeEngineClient, EngineSnapshotController | None, _FakeProvider]:
    app = FastAPI(root_path=root_path)
    app.state.args = Namespace(log_error_stack=False)
    init_exception_handler(app)
    engine = _FakeEngineClient()
    app.state.engine_client = engine
    provider = _FakeProvider(procs if procs is not None else [])
    controller: EngineSnapshotController | None = None
    if enabled:
        monkeypatch.setattr(
            "vllm.v1.engine.snapshot_io.wait_for_attach",
            lambda _sock, _engines, identity, *, timeout: engine.wait_for_attach(
                identity, timeout
            ),
        )
        init_engine_snapshot(app)
        controller = EngineSnapshotController(
            tmp_path / snapshot_subpath,
            engine,  # type: ignore[arg-type]
            root_pid if root_pid is not None else os.getpid(),
            provider=provider,  # type: ignore[arg-type]
        )
        controller.start()
        controller.attach_app(app)
    attach_sleep(app)
    app.include_router(health_router)

    @app.get("/v1/models")
    async def _models() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ping")
    async def _ping() -> dict[str, str]:
        return {"status": "pong"}

    @app.websocket("/v1/realtime")
    async def _ws(websocket: Any) -> None:
        await websocket.accept()
        await websocket.close()

    return app, engine, controller, provider


def test_disabled_level3_preserves_validation_param_and_omits_snapshot_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    app, _, _, _ = _build_app(tmp_path, monkeypatch, enabled=False)
    with TestClient(app) as client:
        resp = client.post("/sleep?level=3")
        assert resp.status_code == 400
        assert resp.json()["error"]["param"] == "query.level"
        assert client.get("/snapshot/status").status_code == 404
        assert client.get("/snapshot/ready").status_code == 404


def test_round_trip_gating_umask_dotdot_flock_and_clean_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    procs = [_spawn_sigusr2_sleeper()]
    old_umask = os.umask(0o002)
    try:
        app, engine, controller, _ = _build_app(
            tmp_path,
            monkeypatch,
            procs=procs,
            root_pid=procs[0].pid,
            root_path="/prefix",
            snapshot_subpath="nonexistent/../nested/snaps",
        )
        assert controller is not None
        assert controller.snapshot_root == (tmp_path / "nested" / "snaps")
        # Nested created parent dirs must be 0o700 even under umask 0002.
        assert stat.S_IMODE(controller.snapshot_root.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(controller.snapshot_root.stat().st_mode) == 0o700
        lock_file = controller.snapshot_root / ".snapshot.lock"
        try:
            rival = EngineSnapshotController(
                controller.snapshot_root,
                engine,  # type: ignore[arg-type]
                procs[0].pid,
                provider=_FakeProvider(procs),  # type: ignore[arg-type]
            )
            with pytest.raises(RuntimeError, match="already in use"):
                rival.start()

            with TestClient(app, root_path="/prefix") as client:
                assert client.get("/prefix/v1/models").status_code == 200
                assert client.get("/prefix/snapshot/ready").status_code == 200
                assert client.post("/prefix/sleep?level=3&mode=keep").status_code == 400

                engine.unfinished = 1
                assert client.post("/prefix/sleep?level=3").status_code == 409
                assert controller.gate.is_accepting
                engine.unfinished = 0

                resp = client.post("/prefix/sleep?level=3&mode=wait")
                assert resp.status_code == 200
                snap_id = resp.json()["snapshot_id"]
                snap_dir = controller.snapshot_root / snap_id
                assert snap_dir.is_dir()
                assert ("checkpoint_prepare", "wait", True) in engine.calls

                assert client.get("/prefix/health").status_code == 200
                assert client.get("/prefix/ping").status_code == 200
                assert client.get("/prefix/snapshot/ready").status_code == 503
                assert client.get("/prefix/is_sleeping").json() == {
                    "is_sleeping": True,
                    "level": 3,
                    "snapshot_state": "HIBERNATED",
                }
                assert client.get("/prefix/v1/models").status_code == 503
                with (
                    pytest.raises(WebSocketDisconnect),
                    client.websocket_connect("/prefix/v1/realtime"),
                ):
                    pass

                assert client.post("/prefix/wake_up?tags=weights").status_code == 400
                assert client.post("/prefix/wake_up").status_code == 200
                assert "checkpoint_restore" in engine.calls
                assert not snap_dir.exists()
                assert client.get("/prefix/snapshot/ready").status_code == 200
                assert client.get("/prefix/is_sleeping").json() == {
                    "is_sleeping": False
                }
        finally:
            controller.close()

        assert lock_file.exists()
        restarted = EngineSnapshotController(
            controller.snapshot_root,
            engine,  # type: ignore[arg-type]
            procs[-1].pid,
            provider=_FakeProvider(procs),  # type: ignore[arg-type]
        )
        restarted.start()
        restarted.close()
    finally:
        os.umask(old_umask)
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def test_capture_rollback_and_terminal_failure_discard_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    procs = [_spawn_sigusr2_sleeper()]
    try:
        # 1. checkpoint_prepare fails after starting -> restores checkpoint -> READY.
        app, engine, ctrl, _ = _build_app(
            tmp_path / "c1", monkeypatch, procs=procs, root_pid=procs[0].pid
        )
        assert ctrl is not None
        engine.prepare_raises_after_start = RuntimeError("mm cache error")
        try:
            with TestClient(app, raise_server_exceptions=False) as client:
                assert client.post("/sleep?level=3").status_code == 500
            assert "checkpoint_restore" in engine.calls
            assert ctrl.status.state is SnapshotState.READY
            assert ctrl.gate.is_accepting
        finally:
            ctrl.close()

        # 2. Ambiguous detach_io failure when engine actually detached -> resumes.
        app, engine, ctrl, _ = _build_app(
            tmp_path / "c2", monkeypatch, procs=procs, root_pid=procs[0].pid
        )
        assert ctrl is not None
        engine.detach_error = RuntimeError("reply lost")
        engine.detach_actually_detached = True
        try:
            with TestClient(app, raise_server_exceptions=False) as client:
                assert client.post("/sleep?level=3").status_code == 500
            assert ctrl.status.state is SnapshotState.READY
            assert ctrl.gate.is_accepting
        finally:
            ctrl.close()

        # 3. Non-fatal capture error resumes live source; fatal error enters FAILED
        #    and discards the unresumable EngineCore.
        app, engine, ctrl, prov = _build_app(
            tmp_path / "c3", monkeypatch, procs=procs, root_pid=procs[0].pid
        )
        assert ctrl is not None
        prov.capture_error = RuntimeError("transient dump error")
        try:
            with TestClient(app, raise_server_exceptions=False) as client:
                assert client.post("/sleep?level=3").status_code == 500
                assert ctrl.status.state is SnapshotState.READY
                assert ctrl.gate.is_accepting

                prov.capture_error = SnapshotCaptureFatalError("CUDA checkpointed")
                assert client.post("/sleep?level=3").status_code == 500
                assert ctrl.status.state is SnapshotState.FAILED
                assert not ctrl.gate.is_accepting
                procs[0].wait(timeout=5)
                assert procs[0].returncode is not None
                assert client.get("/health").status_code == 503
                assert client.get("/is_sleeping").json() == {
                    "is_sleeping": False,
                    "snapshot_state": "FAILED",
                }
        finally:
            ctrl.close()

        # 4. detach_failed marker fast-fails to FAILED AND discards EngineCore.
        proc4 = _spawn_sigusr2_sleeper()
        procs.append(proc4)
        app, engine, ctrl, _ = _build_app(
            tmp_path / "c4", monkeypatch, procs=procs, root_pid=proc4.pid
        )
        assert ctrl is not None
        engine.detach_marker_state = "detach_failed"
        try:
            with TestClient(app, raise_server_exceptions=False) as client:
                assert client.post("/sleep?level=3").status_code == 500
            assert ctrl.status.state is SnapshotState.FAILED
            proc4.wait(timeout=5)
            assert proc4.returncode is not None
            assert not any(
                c[0] == "wait_for_attach" for c in engine.calls if isinstance(c, tuple)
            )
        finally:
            ctrl.close()

        # 5. DRAINING rollback failure discards broken EngineCore (no GPU leak).
        proc5 = _spawn_sigusr2_sleeper()
        procs.append(proc5)
        app, engine, ctrl, _ = _build_app(
            tmp_path / "c5", monkeypatch, procs=procs, root_pid=proc5.pid
        )
        assert ctrl is not None
        engine.prepare_raises_after_start = RuntimeError("prepare boom")
        engine.restore_error = RuntimeError("restore boom")
        try:
            with TestClient(app, raise_server_exceptions=False) as client:
                assert client.post("/sleep?level=3").status_code == 500
            assert ctrl.status.state is SnapshotState.FAILED
            proc5.wait(timeout=5)
            assert proc5.returncode is not None
        finally:
            ctrl.close()

        # 6. wait_for_snapshot_exit() timeout after capture discards hung source.
        proc6 = _spawn_sigusr2_sleeper()
        procs.append(proc6)
        app, engine, ctrl, prov = _build_app(
            tmp_path / "c6", monkeypatch, procs=procs, root_pid=proc6.pid
        )
        assert ctrl is not None
        prov.kill_source_on_capture = False

        class _TimeoutHandoff:
            def __init__(self, pid: int) -> None:
                self.pid = pid
                self.discarded = False
                self.failed_reason: str | None = None

            def prepare_snapshot(self) -> int:
                return self.pid

            def wait_for_snapshot_exit(self) -> None:
                raise TimeoutError("source did not exit")

            def discard_restored_process(self) -> None:
                self.discarded = True
                proc6.kill()
                proc6.wait(timeout=5)

            def fail_snapshot(self, reason: str) -> None:
                self.failed_reason = reason

        handoff6 = _TimeoutHandoff(proc6.pid)
        ctrl.handoff = handoff6  # type: ignore[assignment]
        try:
            with TestClient(app, raise_server_exceptions=False) as client:
                assert client.post("/sleep?level=3").status_code == 500
            assert ctrl.status.state is SnapshotState.FAILED
            assert handoff6.discarded
            assert handoff6.failed_reason is not None
            assert proc6.returncode is not None
        finally:
            ctrl.close()
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


@pytest.mark.asyncio
async def test_wake_cancellation_shielding_and_shutdown_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    procs = [_spawn_sigusr2_sleeper()]
    try:
        app, engine, ctrl, _ = _build_app(
            tmp_path / "w1", monkeypatch, procs=procs, root_pid=procs[0].pid
        )
        assert ctrl is not None
        try:
            with TestClient(app) as client:
                assert client.post("/sleep?level=3").status_code == 200

            # Client cancel during wake is shielded until cleanup completes.
            engine.attach_entered = asyncio.Event()
            engine.attach_release = asyncio.Event()
            engine.attach_error = RuntimeError("attach boom")
            task = asyncio.create_task(ctrl.wake_up(None))
            await engine.attach_entered.wait()
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            engine.attach_release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert ctrl.status.state is SnapshotState.FAILED
            assert not ctrl.gate.is_accepting

            # Server close() unblocks an already-shielded client-cancelled task
            # AND cancels an active uncancelled task without waiting 300s.
            proc2 = _spawn_sigusr2_sleeper()
            procs.append(proc2)
            _, engine2, ctrl2, prov2 = _build_app(
                tmp_path / "w2", monkeypatch, procs=procs, root_pid=proc2.pid
            )
            assert ctrl2 is not None
            engine2.prepare_started = asyncio.Event()
            engine2.prepare_release = asyncio.Event()
            sleep_task = asyncio.create_task(ctrl2.sleep(3, "wait", True))
            await engine2.prepare_started.wait()
            sleep_task.cancel()
            await asyncio.sleep(0)
            assert not sleep_task.done()
            ctrl2.close()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(sleep_task, timeout=2.0)
            assert prov2.aborted

            proc3 = _spawn_sigusr2_sleeper()
            procs.append(proc3)
            _, engine3, ctrl3, prov3 = _build_app(
                tmp_path / "w3", monkeypatch, procs=procs, root_pid=proc3.pid
            )
            assert ctrl3 is not None
            engine3.prepare_started = asyncio.Event()
            engine3.prepare_release = asyncio.Event()
            sleep_task3 = asyncio.create_task(ctrl3.sleep(3, "wait", True))
            await engine3.prepare_started.wait()
            ctrl3.close()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(sleep_task3, timeout=2.0)
            assert prov3.aborted

            # _cleanup_consumed_snapshot() is a no-op once close() released flock.
            leftover = ctrl3.snapshot_root / "snap-still-there"
            leftover.mkdir(mode=0o700)
            ctrl3._cleanup_consumed_snapshot("snap-still-there")
            assert leftover.exists()
        finally:
            ctrl.close()
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

    # AsyncLLM.shutdown() closes _snapshot_controller BEFORE engine_core.shutdown().
    order: list[str] = []
    monkeypatch.setattr(
        "vllm.v1.engine.async_llm.shutdown_prometheus", lambda: order.append("prom")
    )

    class _OrderController:
        def close(self) -> None:
            order.append("controller.close")

    class _OrderEngineCore:
        def shutdown(self, timeout: float | None = None) -> None:
            order.append("engine_core.shutdown")

    llm = object.__new__(AsyncLLM)
    llm._snapshot_controller = _OrderController()
    llm.engine_core = _OrderEngineCore()  # type: ignore[assignment]
    llm.shutdown()
    assert order == ["controller.close", "prom", "engine_core.shutdown"]


def test_validate_engine_snapshot_checks_vllm_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("vllm.envs.VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.setattr("vllm.envs.VLLM_ENABLE_V1_MULTIPROCESSING", True)
    monkeypatch.setattr("vllm.platforms.current_platform.is_cuda", lambda: True)
    monkeypatch.setattr(
        "vllm.platforms.current_platform.check_and_update_config", lambda _cfg: None
    )
    monkeypatch.setattr(
        CriuCudaSnapshotProvider,
        "from_env",
        classmethod(lambda cls, _root: _FakeProvider([])),
    )

    def _cfg(**overrides: Any) -> VllmConfig:
        pc = ParallelConfig()
        for field in (
            "tensor_parallel_size",
            "enable_fault_tolerance",
            "enable_elastic_ep",
            "data_parallel_backend",
        ):
            if field in overrides:
                setattr(pc, field, overrides.pop(field))
        cfg = VllmConfig(
            parallel_config=pc,
            kv_transfer_config=overrides.pop("kv_transfer_config", None),
            kv_events_config=overrides.pop("kv_events_config", None),
            observability_config=ObservabilityConfig(
                otlp_traces_endpoint=overrides.pop("otlp_traces_endpoint", None)
            ),
        )
        mc = object.__new__(ModelConfig)
        mc.enable_sleep_mode = overrides.pop("enable_sleep_mode", True)
        mc.checkpoint_prepare_on_startup = overrides.pop(
            "checkpoint_prepare_on_startup", False
        )
        mc.multimodal_config = overrides.pop("multimodal_config", None)
        cfg.model_config = mc
        return cfg

    snap_dir = str(tmp_path / "never-created")
    validate_engine_snapshot(_cfg(), UniProcExecutor, snap_dir)
    assert not Path(snap_dir).exists()

    monkeypatch.setattr("vllm.envs.VLLM_WORKER_MULTIPROC_METHOD", "fork")
    with pytest.raises(ValueError, match="spawn"):
        validate_engine_snapshot(_cfg(), UniProcExecutor, snap_dir)
    monkeypatch.setattr("vllm.envs.VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    monkeypatch.setattr("vllm.envs.VLLM_ENABLE_V1_MULTIPROCESSING", False)
    with pytest.raises(ValueError, match="VLLM_ENABLE_V1_MULTIPROCESSING"):
        validate_engine_snapshot(_cfg(), UniProcExecutor, snap_dir)
    monkeypatch.setattr("vllm.envs.VLLM_ENABLE_V1_MULTIPROCESSING", True)

    for overrides, match in (
        ({"enable_sleep_mode": False}, "--enable-sleep-mode"),
        ({"checkpoint_prepare_on_startup": True}, "--checkpoint-prepare-on-startup"),
        (
            {
                "kv_transfer_config": KVTransferConfig(
                    kv_connector="NixlConnector", kv_role="kv_both"
                )
            },
            "--kv-transfer-config",
        ),
        ({"kv_events_config": KVEventsConfig()}, "--kv-events-config"),
        ({"otlp_traces_endpoint": "http://127.0.0.1:4317"}, "--otlp-traces-endpoint"),
        (
            {"multimodal_config": MultiModalConfig(mm_tensor_ipc="torch_shm")},
            "mm_tensor_ipc",
        ),
        ({"enable_fault_tolerance": True}, "fault tolerance"),
        ({"enable_elastic_ep": True}, "--enable-elastic-ep"),
        ({"data_parallel_backend": "ray"}, "Ray"),
        ({"tensor_parallel_size": 2}, "parallel sizes"),
    ):
        with pytest.raises(ValueError, match=match):
            validate_engine_snapshot(_cfg(**overrides), UniProcExecutor, snap_dir)

    for bad_exec in (MultiprocExecutor, ExecutorWithExternalLauncher):
        with pytest.raises(ValueError, match="UniProcExecutor"):
            validate_engine_snapshot(_cfg(), bad_exec, snap_dir)
