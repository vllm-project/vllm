# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import contextlib
import enum
import fcntl
import json
import os
import platform
import signal
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from starlette._utils import get_route_path
from starlette.types import ASGIApp, Receive, Scope, Send

import vllm.envs as envs
from vllm.engine.protocol import EngineClient
from vllm.logger import init_logger
from vllm.snapshot.engine import wait_for_checkpoint_prepared
from vllm.snapshot.providers import (
    CriuCudaSnapshotProvider,
    SnapshotCaptureFatalError,
    SnapshotRestoreResult,
)
from vllm.v1.engine import CheckpointState, PauseMode
from vllm.v1.engine.exceptions import EngineDeadError

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.engine.snapshot_io import SnapshotProcessHandoff
    from vllm.v1.executor import Executor

logger = init_logger(__name__)
_T = TypeVar("_T")
_MAX_PID = 2**31 - 1
ATTACH_TIMEOUT_SECONDS = 300.0
_PREPARE_TIMEOUT_SECONDS = 300.0
_RESTORE_TIMEOUT_SECONDS = 300.0
_DETACH_RPC_TIMEOUT_SECONDS = 30.0
_DETACH_MARKER_TIMEOUT_SECONDS = 35.0
_DETACH_PROBE_TIMEOUT_SECONDS = 5.0
_ROLLBACK_STATE_TIMEOUT_SECONDS = 10.0
_HEALTH_TIMEOUT_SECONDS = 30.0
_LOCK_FILENAME = ".snapshot.lock"


class SnapshotState(enum.StrEnum):
    READY = "READY"
    DRAINING = "DRAINING"
    SNAPSHOTTING = "SNAPSHOTTING"
    HIBERNATED = "HIBERNATED"
    RESTORING = "RESTORING"
    ATTACHING = "ATTACHING"
    FAILED = "FAILED"


@dataclass(frozen=True, slots=True)
class SnapshotStatus:
    state: SnapshotState = SnapshotState.READY
    generation: int = 0
    snapshot_id: str | None = None
    root_pid: int | None = None
    last_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"state": self.state.value}


@dataclass(frozen=True, slots=True)
class SnapshotTicket:
    snapshot_id: str
    nonce: str
    generation: int
    root_pid: int
    marker_path: str
    root_cmdline: tuple[str, ...] = ()
    process_tree: tuple[int, ...] = ()

    def identity(self, *, root_pid: int | None = None) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "nonce": self.nonce,
            "generation": self.generation,
            "root_pid": self.root_pid if root_pid is None else root_pid,
        }

    def detach_payload(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "nonce": self.nonce,
            "generation": self.generation,
            "root_pid": self.root_pid,
            "marker_path": self.marker_path,
        }


class EngineSnapshotGate:
    """Rejects serving traffic while the EngineCore is hibernated or transitioning.

    All methods are synchronous because they only touch local flags/counters
    with no awaits, avoiding cancellation leaks in middleware `finally` blocks.
    """

    def __init__(self) -> None:
        self._accepting = True
        self._active_requests = 0
        self._operation_active = False

    @property
    def is_accepting(self) -> bool:
        return self._accepting

    def enter(self) -> bool:
        if not self._accepting:
            return False
        self._active_requests += 1
        return True

    def leave(self) -> None:
        self._active_requests -= 1
        if self._active_requests < 0:
            raise RuntimeError("snapshot gate request count became negative")

    def close(self) -> int:
        self._accepting = False
        return self._active_requests

    def open(self) -> None:
        self._accepting = True

    def begin_operation(self) -> bool:
        if self._operation_active:
            return False
        self._operation_active = True
        return True

    def end_operation(self) -> None:
        if not self._operation_active:
            raise RuntimeError("snapshot gate has no active operation")
        self._operation_active = False


class EngineSnapshotMiddleware:
    _allowed_paths = frozenset(
        {
            "/health",
            "/is_sleeping",
            "/metrics",
            "/metrics/",
            "/ping",
            "/sleep",
            "/snapshot/ready",
            "/snapshot/status",
            "/wake_up",
        }
    )

    def __init__(self, app: ASGIApp, gate: EngineSnapshotGate) -> None:
        self.app = app
        self.gate = gate

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] not in ("http", "websocket")
            or get_route_path(scope) in self._allowed_paths
        ):
            await self.app(scope, receive, send)
            return
        if not self.gate.enter():
            if scope["type"] == "websocket":
                await send(
                    {
                        "type": "websocket.close",
                        "code": 1013,
                        "reason": "engine unavailable",
                    }
                )
                return
            response = JSONResponse(
                status_code=503,
                content={"error": "engine unavailable"},
            )
            await response(scope, receive, send)
            return
        try:
            await self.app(scope, receive, send)
        finally:
            self.gate.leave()


snapshot_router = APIRouter()


@snapshot_router.get("/snapshot/status")
async def _get_snapshot_status(raw_request: Request) -> JSONResponse:
    controller = get_snapshot_controller(raw_request)
    if controller is None:
        raise HTTPException(400, "Engine snapshots are not enabled")
    return JSONResponse(content=controller.status.to_dict())


@snapshot_router.get("/snapshot/ready")
async def _get_snapshot_ready(raw_request: Request) -> JSONResponse:
    controller = get_snapshot_controller(raw_request)
    if controller is None:
        raise HTTPException(400, "Engine snapshots are not enabled")
    return await controller.ready_response()


def init_engine_snapshot(app: FastAPI) -> None:
    """Install snapshot request gating and status routes on the FastAPI app."""
    gate = EngineSnapshotGate()
    app.state.engine_snapshot_gate = gate
    app.add_middleware(EngineSnapshotMiddleware, gate=gate)
    app.include_router(snapshot_router)


def get_snapshot_controller(request: Request) -> "EngineSnapshotController | None":
    return getattr(request.app.state, "engine_snapshot_controller", None)


def _is_detach_marker(name: str) -> bool:
    return name.startswith(".") and name.endswith(
        (".detached.json", ".detached.json.tmp")
    )


def _ensure_private_dir(path: Path) -> None:
    """Create `path` and any missing parents with explicit 0o700 permissions.

    Applying chmod(0o700) to every newly created component ensures default
    non-root umasks (e.g. 0002) never leave a group-writable ancestor that
    validate_artifact_root() would reject on restart.
    """
    missing: list[Path] = []
    cursor = path
    while not cursor.exists() and not cursor.is_symlink():
        missing.append(cursor)
        if cursor.parent == cursor:
            break
        cursor = cursor.parent
    for directory in reversed(missing):
        directory.mkdir(mode=0o700)
        directory.chmod(0o700)


def _pid_alive(pid: int) -> bool:
    if not 1 <= pid <= _MAX_PID:
        return False
    try:
        os.kill(pid, 0)
        stat_text = (Path("/proc") / str(pid) / "stat").read_text()
    except (ProcessLookupError, FileNotFoundError, PermissionError):
        return False
    end = stat_text.rfind(")")
    if end < 0:
        return False
    fields = stat_text[end + 2 :].split()
    return bool(fields) and fields[0] != "Z"


def _has_unfinished_requests(engine: EngineClient) -> bool:
    getter = getattr(engine, "get_num_unfinished_requests", None)
    return bool(getter()) if callable(getter) else False


@dataclass(slots=True)
class _CaptureProgress:
    checkpoint_started: bool = False
    detach_attempted: bool = False
    detached: bool = False


class EngineSnapshotController:
    """In-process state machine coordinating level-3 EngineCore snapshots."""

    def __init__(
        self,
        snapshot_root: str | Path,
        engine: EngineClient | None,
        root_pid: int | None,
        *,
        provider: CriuCudaSnapshotProvider,
        handoff: "SnapshotProcessHandoff | None" = None,
        gate: EngineSnapshotGate | None = None,
    ) -> None:
        self.snapshot_root = Path(os.path.abspath(snapshot_root))
        self.engine = engine
        self.provider = provider
        self.handoff = handoff
        self.gate = gate if gate is not None else EngineSnapshotGate()
        self.status = SnapshotStatus(root_pid=root_pid)
        self._state_lock = threading.Lock()
        self._op_lock = threading.Lock()
        self._closing = threading.Event()
        self._lock_fd: int | None = None
        self._ticket: SnapshotTicket | None = None
        self._active_task: (
            tuple[asyncio.AbstractEventLoop, asyncio.Task[Any]] | None
        ) = None

    def _set_status(self, **changes: Any) -> SnapshotStatus:
        with self._state_lock:
            self.status = replace(self.status, **changes)
            return self.status

    def _require_engine(self) -> EngineClient:
        if self.engine is None:
            raise RuntimeError("EngineSnapshotController has no attached engine")
        return self.engine

    def start(self) -> None:
        from vllm.snapshot.manifest import validate_artifact_root

        creating = not (self.snapshot_root.exists() or self.snapshot_root.is_symlink())
        validate_artifact_root(self.snapshot_root, creating=creating)
        if creating:
            _ensure_private_dir(self.snapshot_root)
            validate_artifact_root(self.snapshot_root, creating=False)
        lock_path = self.snapshot_root / _LOCK_FILENAME
        flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        lock_fd = os.open(lock_path, flags, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(lock_fd)
            raise RuntimeError(
                f"engine snapshot directory is already in use: {self.snapshot_root}"
            ) from exc
        self._lock_fd = lock_fd
        try:
            leftover: list[str] = []
            for entry in self.snapshot_root.iterdir():
                if entry.name == _LOCK_FILENAME:
                    continue
                if _is_detach_marker(entry.name) and not entry.is_dir():
                    entry.unlink(missing_ok=True)
                else:
                    leftover.append(entry.name)
            if leftover:
                names = ", ".join(sorted(leftover))
                raise RuntimeError(
                    "engine snapshot directory is not empty; inspect or explicitly "
                    f"remove its contents before cold start: {names}"
                )
        except BaseException:
            self._release_lock()
            raise

    def attach_engine(self, engine_client: EngineClient) -> None:
        from vllm.v1.engine.core_client import AsyncMPClient
        from vllm.v1.engine.utils import CoreEngineProcManager

        engine_core = getattr(engine_client, "engine_core", None)
        if not isinstance(engine_core, AsyncMPClient):
            raise RuntimeError("Engine snapshots require AsyncMPClient")
        engine_manager = engine_core.resources.engine_manager
        if not isinstance(engine_manager, CoreEngineProcManager):
            raise RuntimeError("Engine snapshots require CoreEngineProcManager")
        handoff = engine_manager.snapshot_handoff
        if handoff is None:
            raise RuntimeError("EngineCore snapshot handoff is not enabled")
        procs = handoff.processes_snapshot()
        if len(procs) != 1:
            raise RuntimeError("Engine snapshots require exactly one EngineCore")
        root_pid = procs[0].pid
        if root_pid is None:
            raise RuntimeError("EngineCore process PID is unavailable")
        self.engine = engine_client
        self.handoff = handoff
        self._set_status(root_pid=root_pid)

    def attach_app(self, app: FastAPI) -> None:
        gate = getattr(app.state, "engine_snapshot_gate", None)
        if gate is not None:
            self.gate = gate
        else:
            app.state.engine_snapshot_gate = self.gate
        app.state.engine_snapshot_controller = self

    def close(self) -> None:
        self._closing.set()
        self.provider.abort()
        with self._state_lock:
            active = self._active_task
        if active is not None:
            loop, task = active
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(task.cancel)
        with self._op_lock:
            snapshot_id = self.status.snapshot_id
            if snapshot_id is not None:
                self._set_status(snapshot_id=None)
            self._clear_ticket()
            if snapshot_id is not None:
                try:
                    self.provider.cleanup_snapshot_dir(self.snapshot_root / snapshot_id)
                except Exception:
                    logger.exception(
                        "Failed to remove snapshot %s on shutdown", snapshot_id
                    )
        self._release_lock()

    def _release_lock(self) -> None:
        # Never unlink the lockfile while holding flock: doing so allows two
        # concurrent launchers to lock different inodes at the same path.
        lock_fd = self._lock_fd
        self._lock_fd = None
        if lock_fd is not None:
            with contextlib.suppress(OSError):
                os.close(lock_fd)

    async def check_health(self) -> Response | None:
        """Return liveness response when non-READY, or None to fall through."""
        status = self.status
        if status.state is SnapshotState.FAILED:
            return Response(status_code=503)
        if status.state is not SnapshotState.READY or not self.gate.is_accepting:
            # The API server stays alive while hibernated or transitioning;
            # /snapshot/ready gates serving traffic.
            return Response(status_code=200)
        return None

    async def ready_response(self) -> JSONResponse:
        status = self.status
        if status.state is not SnapshotState.READY or not self.gate.is_accepting:
            return JSONResponse(
                status_code=503,
                content={"ready": False, "state": status.state.value},
            )
        engine = self._require_engine()
        try:
            # Local liveness check on AsyncLLM (errored flag); wrap with
            # wait_for in case an EngineClient override performs async I/O.
            await asyncio.wait_for(
                engine.check_health(), timeout=_HEALTH_TIMEOUT_SECONDS
            )
        except (EngineDeadError, TimeoutError):
            return JSONResponse(
                status_code=503,
                content={"ready": False, "state": "UNHEALTHY"},
            )
        return JSONResponse(status_code=200, content={"ready": True, "state": "READY"})

    async def is_sleeping(self) -> JSONResponse:
        if not self.gate.enter():
            return self._sleep_state_response()
        try:
            if self.status.state is not SnapshotState.READY:
                return self._sleep_state_response()
            engine = self._require_engine()
            return JSONResponse(content={"is_sleeping": await engine.is_sleeping()})
        finally:
            self.gate.leave()

    def _sleep_state_response(self) -> JSONResponse:
        state = self.status.state
        if state in (SnapshotState.READY, SnapshotState.FAILED):
            return JSONResponse(
                content={"is_sleeping": False, "snapshot_state": state.value}
            )
        return JSONResponse(
            content={"is_sleeping": True, "level": 3, "snapshot_state": state.value}
        )

    async def sleep(
        self, level: int, mode: PauseMode, reset_connector: bool
    ) -> Response:
        async def _run() -> Response:
            if level == 3:
                return await self._sleep_level3(mode)
            if self.status.state is not SnapshotState.READY:
                raise HTTPException(
                    409, f"Engine snapshot state is {self.status.state.value}"
                )
            await self._require_engine().sleep(level, mode, reset_connector)
            return JSONResponse(content={"status": "sleeping", "level": level})

        return await self._run_lifecycle(self._run_exclusive(_run))

    async def wake_up(self, tags: list[str] | None) -> Response:
        async def _run() -> Response:
            if self.status.state is SnapshotState.HIBERNATED:
                if tags is not None:
                    raise HTTPException(400, "tags are not supported for level 3 wake")
                return await self._wake_level3()
            if self.status.state is not SnapshotState.READY:
                raise HTTPException(
                    409, f"Engine snapshot state is {self.status.state.value}"
                )
            fully_awake = await self._require_engine().wake_up(tags)
            return JSONResponse(
                content={"status": "awake" if fully_awake else "sleeping", "tags": tags}
            )

        return await self._run_lifecycle(self._run_exclusive(_run))

    async def _run_exclusive(self, operation: Callable[[], Awaitable[_T]]) -> _T:
        if not self.gate.begin_operation():
            raise HTTPException(
                409, "Another engine sleep or wake operation is running"
            )
        try:
            return await operation()
        finally:
            self.gate.end_operation()

    async def _run_lifecycle(self, operation: Awaitable[_T]) -> _T:
        """Finish a snapshot transition before honoring client disconnect.

        Stops shielding immediately when server shutdown begins (`_closing`) so
        SIGTERM is never blocked for the full attach/prepare timeout.
        """
        loop = asyncio.get_running_loop()
        task = asyncio.ensure_future(operation)
        with self._state_lock:
            self._active_task = (loop, task)
            closing = self._closing.is_set()
        if closing:
            task.cancel()
        try:
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                while not task.done():
                    if self._closing.is_set():
                        task.cancel()
                        with contextlib.suppress(BaseException):
                            await task
                        raise
                    try:
                        await asyncio.shield(task)
                    except asyncio.CancelledError:
                        continue
                    except Exception:
                        break
                try:
                    task.result()
                except asyncio.CancelledError:
                    pass
                except Exception:
                    logger.exception(
                        "Snapshot lifecycle failed after request cancellation"
                    )
                raise
        finally:
            with self._state_lock:
                if self._active_task is not None and self._active_task[1] is task:
                    self._active_task = None

    async def _detach_engine_io(self, ticket: SnapshotTicket) -> None:
        engine = self._require_engine()
        engine_core = getattr(engine, "engine_core", None)
        if engine_core is None:
            raise RuntimeError("EngineClient does not expose AsyncMPClient engine_core")
        await engine_core.call_utility_async(
            "snapshot_detach_io", ticket.detach_payload()
        )

    async def _wait_for_engine_attach(
        self, identity: Mapping[str, Any], *, timeout: float
    ) -> None:
        from vllm.v1.engine.snapshot_io import wait_for_attach

        engine = self._require_engine()
        engine_core = getattr(engine, "engine_core", None)
        if engine_core is None:
            raise RuntimeError("EngineClient does not expose AsyncMPClient engine_core")
        await wait_for_attach(
            engine_core.input_socket,
            engine_core.core_engines,
            identity,
            timeout=timeout,
        )

    async def _attach_and_restore(
        self, ticket: SnapshotTicket, *, root_pid: int
    ) -> dict[str, Any]:
        engine = self._require_engine()
        identity = ticket.identity(root_pid=root_pid)
        await self._wait_for_engine_attach(identity, timeout=ATTACH_TIMEOUT_SECONDS)
        await asyncio.wait_for(
            engine.checkpoint_restore(), timeout=_RESTORE_TIMEOUT_SECONDS
        )
        await asyncio.wait_for(engine.check_health(), timeout=_HEALTH_TIMEOUT_SECONDS)
        consumed_snapshot_id = self.status.snapshot_id
        # Remove the consumed snapshot under _op_lock BEFORE publishing READY
        # and opening the gate atomically so close() cannot release the flock
        # while deletion is still running and /snapshot/ready stays consistent.
        if consumed_snapshot_id is not None:
            await asyncio.to_thread(
                self._cleanup_consumed_snapshot, consumed_snapshot_id
            )
        self._check_not_closing()
        status = self._set_status(
            state=SnapshotState.READY,
            generation=ticket.generation,
            snapshot_id=None,
            root_pid=root_pid,
        )
        self._clear_ticket()
        self.gate.open()
        return status.to_dict()

    def _cleanup_consumed_snapshot(self, snapshot_id: str) -> None:
        with self._op_lock:
            if self._closing.is_set():
                return
            try:
                self.provider.cleanup_snapshot_dir(self.snapshot_root / snapshot_id)
            except Exception as exc:
                logger.warning(
                    "Failed to remove consumed snapshot %s: %s", snapshot_id, exc
                )

    async def _sleep_level3(self, mode: PauseMode) -> JSONResponse:
        if mode == "keep":
            raise HTTPException(400, "Sleep Mode level 3 does not support mode='keep'")
        status = self.status
        if status.state is not SnapshotState.READY:
            raise HTTPException(409, f"Engine snapshot state is {status.state.value}")
        root_pid = status.root_pid
        if root_pid is None or not _pid_alive(root_pid):
            raise RuntimeError("EngineCore root is not alive")
        engine = self._require_engine()
        active_requests = self.gate.close()
        if active_requests:
            self.gate.open()
            raise HTTPException(
                409, f"Engine has {active_requests} active API request(s)"
            )
        if _has_unfinished_requests(engine):
            self.gate.open()
            raise HTTPException(409, "Engine has in-flight requests")

        snapshot_id = uuid.uuid4().hex
        marker_path = self.snapshot_root / f".{snapshot_id}.detached.json"
        marker_path.unlink(missing_ok=True)
        ticket = SnapshotTicket(
            snapshot_id=snapshot_id,
            nonce=uuid.uuid4().hex,
            generation=status.generation + 1,
            root_pid=root_pid,
            marker_path=str(marker_path),
        )
        self._ticket = ticket
        self._set_status(state=SnapshotState.DRAINING, last_error=None)
        progress = _CaptureProgress()

        try:
            progress.checkpoint_started = True
            refusal = await asyncio.wait_for(
                engine.checkpoint_prepare(mode=mode, release_weights=True),
                timeout=_PREPARE_TIMEOUT_SECONDS,
            )
            if refusal is not None:
                progress.checkpoint_started = False
                raise HTTPException(409, refusal)
            await asyncio.wait_for(
                wait_for_checkpoint_prepared(engine),
                timeout=_PREPARE_TIMEOUT_SECONDS,
            )
            progress.detach_attempted = True
            await asyncio.wait_for(
                self._detach_engine_io(ticket),
                timeout=_DETACH_RPC_TIMEOUT_SECONDS,
            )
            progress.detached = True
            # Transition atomically before blocking capture begins.
            self._set_status(state=SnapshotState.SNAPSHOTTING)
            result = await asyncio.to_thread(self._capture_blocking, ticket)
            return JSONResponse(content=result)
        except (Exception, asyncio.CancelledError) as exc:
            rollback_error = await self._rollback_capture(ticket, progress, exc)
            if isinstance(exc, asyncio.CancelledError) or rollback_error is None:
                raise
            raise RuntimeError(
                f"{exc}; capture rollback failed: {rollback_error}"
            ) from exc

    async def _restore_attached_checkpoint(
        self, *, state_timeout: float = _ROLLBACK_STATE_TIMEOUT_SECONDS
    ) -> None:
        engine = self._require_engine()
        state, error = await asyncio.wait_for(
            engine.checkpoint_state(), timeout=state_timeout
        )
        if state == CheckpointState.PREPARED:
            await asyncio.wait_for(
                engine.checkpoint_restore(), timeout=_RESTORE_TIMEOUT_SECONDS
            )
        elif state != CheckpointState.RUNNING:
            raise RuntimeError(error or f"cannot recover from checkpoint state {state}")

    async def _rollback_capture(
        self,
        ticket: SnapshotTicket,
        progress: _CaptureProgress,
        primary_exc: BaseException,
    ) -> BaseException | None:
        if self.status.state in (SnapshotState.HIBERNATED, SnapshotState.FAILED):
            return None
        if self._closing.is_set():
            self._set_status(
                state=SnapshotState.FAILED,
                last_error=str(primary_exc) or "controller closing",
            )
            self._clear_ticket()
            return None
        try:
            if self.status.state is SnapshotState.ATTACHING:
                assert self.status.root_pid is not None
                await self._attach_and_restore(ticket, root_pid=self.status.root_pid)
                return None
            if progress.detached:
                await self._resume_from_draining(ticket)
                return None
            if progress.detach_attempted:
                marker_state = self._peek_detach_marker_state(ticket)
                if marker_state == "detach_failed":
                    raise SnapshotCaptureFatalError("EngineCore I/O detach failed")
                if marker_state == "detached":
                    await self._resume_from_draining(ticket)
                    return None
                try:
                    await self._restore_attached_checkpoint(
                        state_timeout=_DETACH_PROBE_TIMEOUT_SECONDS
                    )
                except TimeoutError:
                    await self._resume_from_draining(ticket)
                    return None
                self._reset_draining_to_ready()
            elif progress.checkpoint_started:
                await self._restore_attached_checkpoint()
                self._reset_draining_to_ready()
            else:
                self._reset_draining_to_ready()
        except (Exception, asyncio.CancelledError) as cleanup_exc:
            await asyncio.to_thread(
                self._fail_transition, f"{primary_exc}; rollback: {cleanup_exc}"
            )
            return cleanup_exc

        self.gate.open()
        return None

    async def _resume_from_draining(self, ticket: SnapshotTicket) -> None:
        if not self._signal_resume(ticket.root_pid):
            raise SnapshotCaptureFatalError(
                "EngineCore root exited before snapshot I/O resume"
            )
        self._set_status(state=SnapshotState.ATTACHING, root_pid=ticket.root_pid)
        await self._attach_and_restore(ticket, root_pid=ticket.root_pid)

    def _reset_draining_to_ready(self) -> None:
        self._set_status(state=SnapshotState.READY)
        self._clear_ticket()

    async def _wake_level3(self) -> JSONResponse:
        ticket = self._ticket
        snapshot_id = self.status.snapshot_id
        if ticket is None or snapshot_id is None:
            raise RuntimeError("no active EngineCore snapshot to restore")
        snapshot_dir = self.snapshot_root / snapshot_id
        self._set_status(state=SnapshotState.RESTORING, last_error=None)
        try:
            restored = await asyncio.to_thread(
                self._restore_blocking, ticket, snapshot_dir
            )
            status = await self._attach_and_restore(ticket, root_pid=restored.root_pid)
            return JSONResponse(content=status | {"provider_result": asdict(restored)})
        except (Exception, asyncio.CancelledError) as exc:
            if self.status.state is not SnapshotState.FAILED:
                if self._closing.is_set():
                    self._set_status(
                        state=SnapshotState.FAILED,
                        last_error=str(exc) or "controller closing",
                    )
                    self._clear_ticket()
                else:
                    await asyncio.to_thread(self._fail_transition, str(exc))
            raise

    def _capture_blocking(self, ticket: SnapshotTicket) -> dict[str, Any]:
        with self._op_lock:
            self._check_not_closing()
            started = time.monotonic()
            staging = self.snapshot_root / f".{ticket.snapshot_id}.staging"
            committed = self.snapshot_root / ticket.snapshot_id
            root_pid: int | None = None
            captured = False
            source_exited = False
            try:
                self._read_detach_marker(ticket)
                root_pid = (
                    self.handoff.prepare_snapshot()
                    if self.handoff is not None
                    else ticket.root_pid
                )
                capture_result = self.provider.capture(root_pid, staging)
                captured = True
                if self.handoff is not None:
                    self.handoff.wait_for_snapshot_exit()
                source_exited = True
                self._check_not_closing()
                staging.rename(committed)
                Path(ticket.marker_path).unlink(missing_ok=True)
                self._ticket = replace(
                    ticket,
                    root_cmdline=capture_result.root_cmdline,
                    process_tree=capture_result.process_tree,
                )
                status = self._set_status(
                    state=SnapshotState.HIBERNATED,
                    snapshot_id=ticket.snapshot_id,
                    root_pid=None,
                )
                logger.info(
                    "Captured engine snapshot %s in %.2fs",
                    ticket.snapshot_id,
                    time.monotonic() - started,
                )
                return status.to_dict()
            except BaseException as exc:
                self._handle_capture_failure(
                    exc, ticket, root_pid, captured, source_exited, staging, committed
                )
                raise

    def _enter_failed_state(
        self,
        error_msg: str,
        *,
        cleanup_paths: tuple[Path, ...] = (),
        discard_pid: int | None = None,
        use_handoff: bool = False,
    ) -> None:
        """Unified terminal-failure transition (caller must hold _op_lock)."""
        secondary: list[str] = []
        for path in cleanup_paths:
            try:
                self.provider.cleanup_snapshot_dir(path)
            except BaseException as dir_err:
                secondary.append(f"cleanup {path.name}: {dir_err}")

        remaining_pid: int | None = None
        if discard_pid is not None:
            cleanup_error = self._discard_engine(discard_pid, use_handoff=use_handoff)
            if cleanup_error is not None:
                secondary.append(f"engine cleanup: {cleanup_error}")
                if _pid_alive(discard_pid):
                    remaining_pid = discard_pid

        full_error = f"{error_msg}; {'; '.join(secondary)}" if secondary else error_msg
        if self.handoff is not None:
            self.handoff.fail_snapshot(full_error)

        self._set_status(
            state=SnapshotState.FAILED,
            snapshot_id=None,
            root_pid=remaining_pid,
            last_error=full_error,
        )
        self._clear_ticket()

    def _handle_capture_failure(
        self,
        exc: BaseException,
        ticket: SnapshotTicket,
        root_pid: int | None,
        captured: bool,
        source_exited: bool,
        staging: Path,
        committed: Path,
    ) -> None:
        Path(ticket.marker_path).unlink(missing_ok=True)
        fatal = (
            captured
            or isinstance(exc, SnapshotCaptureFatalError)
            or self._closing.is_set()
        )
        if fatal:
            target_pid = root_pid if root_pid is not None else ticket.root_pid
            self._enter_failed_state(
                str(exc),
                cleanup_paths=(staging, committed),
                discard_pid=None if source_exited else target_pid,
                use_handoff=self.handoff is not None,
            )
            return

        secondary: list[str] = []
        for path in (staging, committed):
            try:
                self.provider.cleanup_snapshot_dir(path)
            except BaseException as dir_err:
                secondary.append(f"cleanup {path.name}: {dir_err}")
        if root_pid is not None and self.handoff is not None:
            self.handoff.cancel_snapshot()
        resume_pid = root_pid if root_pid is not None else ticket.root_pid
        error_msg = str(exc) + (f"; {'; '.join(secondary)}" if secondary else "")
        if self._signal_resume(resume_pid):
            self._set_status(
                state=SnapshotState.ATTACHING,
                snapshot_id=None,
                root_pid=resume_pid,
                last_error=error_msg,
            )
        else:
            self._enter_failed_state(error_msg)

    def _restore_blocking(
        self, ticket: SnapshotTicket, snapshot_dir: Path
    ) -> SnapshotRestoreResult:
        with self._op_lock:
            self._check_not_closing()
            started = time.monotonic()
            restored_pid: int | None = None
            adopted = False
            pinned_pidfd: int | None = None
            try:
                result, pinned_pidfd = self.provider.restore(
                    snapshot_dir,
                    expected_root_pid=ticket.root_pid,
                    expected_cmdline=ticket.root_cmdline or None,
                    expected_pids=ticket.process_tree or (ticket.root_pid,),
                )
                if not 1 <= result.root_pid <= _MAX_PID:
                    raise RuntimeError(f"invalid restored PID: {result.root_pid!r}")
                restored_pid = result.root_pid
                if self.handoff is not None:
                    fd_to_adopt, pinned_pidfd = pinned_pidfd, None
                    self.handoff.adopt_restored_process(restored_pid, pidfd=fd_to_adopt)
                    adopted = True
                self._check_not_closing()
                if not self._signal_resume(restored_pid):
                    raise RuntimeError("restored EngineCore root is not alive")
                self._set_status(state=SnapshotState.ATTACHING, root_pid=restored_pid)
                logger.info(
                    "Restored engine snapshot %s (pid=%d) in %.2fs",
                    ticket.snapshot_id,
                    restored_pid,
                    time.monotonic() - started,
                )
                return result
            except BaseException as exc:
                self._enter_failed_state(
                    str(exc),
                    cleanup_paths=(snapshot_dir,),
                    discard_pid=restored_pid if adopted else None,
                    use_handoff=adopted,
                )
                raise
            finally:
                if pinned_pidfd is not None:
                    with contextlib.suppress(OSError):
                        os.close(pinned_pidfd)

    def _fail_transition(self, error: str) -> None:
        with self._op_lock:
            previous = self.status
            if previous.state is SnapshotState.FAILED:
                return
            cleanup_paths = (
                (self.snapshot_root / previous.snapshot_id,)
                if previous.snapshot_id is not None
                else ()
            )
            # Terminal FAILED always discards any broken EngineCore (including
            # failed DRAINING rollbacks) so GPU memory is not leaked.
            self._enter_failed_state(
                error,
                cleanup_paths=cleanup_paths,
                discard_pid=previous.root_pid,
                use_handoff=True,
            )

    def _peek_detach_marker_state(self, ticket: SnapshotTicket) -> str | None:
        marker_path = Path(ticket.marker_path)
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(marker_path, flags)
        except OSError:
            return None
        try:
            with os.fdopen(fd, encoding="utf-8") as handle:
                marker = json.loads(handle.read())
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None
        if not isinstance(marker, dict):
            return None
        if (
            marker.get("pid") == ticket.root_pid
            and marker.get("snapshot_id") == ticket.snapshot_id
            and marker.get("nonce") == ticket.nonce
            and marker.get("generation") == ticket.generation
        ):
            state = marker.get("state")
            return state if isinstance(state, str) else None
        return None

    def _read_detach_marker(self, ticket: SnapshotTicket) -> None:
        deadline = time.monotonic() + _DETACH_MARKER_TIMEOUT_SECONDS
        marker_path = Path(ticket.marker_path)
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        while True:
            self._check_not_closing()
            try:
                fd = os.open(marker_path, flags)
            except FileNotFoundError as exc:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        "timed out waiting for EngineCore I/O detach"
                    ) from exc
                time.sleep(0.05)
                continue
            try:
                with os.fdopen(fd, encoding="utf-8") as handle:
                    marker = json.loads(handle.read())
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise RuntimeError(
                    "EngineCore I/O detach marker is invalid JSON"
                ) from exc
            if not isinstance(marker, dict):
                raise RuntimeError("EngineCore I/O detach marker must be a JSON object")
            identity_ok = (
                marker.get("pid") == ticket.root_pid
                and marker.get("nonce") == ticket.nonce
                and marker.get("generation") == ticket.generation
                and marker.get("snapshot_id") == ticket.snapshot_id
            )
            if identity_ok and marker.get("state") == "detach_failed":
                stage = marker.get("stage")
                detail = f" while stopping the {stage} thread" if stage else ""
                raise SnapshotCaptureFatalError(f"EngineCore I/O detach failed{detail}")
            expected = {
                "pid": ticket.root_pid,
                "nonce": ticket.nonce,
                "generation": ticket.generation,
                "snapshot_id": ticket.snapshot_id,
                "state": "detached",
            }
            if marker != expected:
                raise RuntimeError("EngineCore I/O detach marker mismatch")
            return

    def _signal_resume(self, root_pid: int) -> bool:
        if self.handoff is not None:
            return self.handoff.signal_engine(signal.SIGUSR2)
        if not _pid_alive(root_pid):
            return False
        try:
            os.kill(root_pid, signal.SIGUSR2)
        except ProcessLookupError:
            return False
        return True

    def _discard_engine(
        self, root_pid: int | None, *, use_handoff: bool
    ) -> BaseException | None:
        try:
            if use_handoff and self.handoff is not None:
                self.handoff.discard_restored_process()
            elif root_pid is not None and _pid_alive(root_pid):
                from vllm.utils.system_utils import kill_process_tree

                kill_process_tree(root_pid)
                deadline = time.monotonic() + 5
                while _pid_alive(root_pid):
                    if time.monotonic() >= deadline:
                        raise RuntimeError(
                            f"EngineCore process tree rooted at PID {root_pid} "
                            "did not exit"
                        )
                    time.sleep(0.05)
        except BaseException as exc:
            return exc
        return None

    def _check_not_closing(self) -> None:
        if self._closing.is_set():
            raise RuntimeError("engine snapshot controller is shutting down")

    def _clear_ticket(self) -> None:
        ticket, self._ticket = self._ticket, None
        if ticket is not None:
            Path(ticket.marker_path).unlink(missing_ok=True)


def validate_engine_snapshot(
    vllm_config: "VllmConfig",
    executor_class: type["Executor"],
    snapshot_dir: str,
) -> CriuCudaSnapshotProvider:
    if platform.system() != "Linux" or not callable(getattr(os, "pidfd_open", None)):
        raise ValueError("Engine snapshots require Linux with pidfd_open support")
    if envs.VLLM_WORKER_MULTIPROC_METHOD != "spawn":
        raise ValueError("Engine snapshots require VLLM_WORKER_MULTIPROC_METHOD=spawn")
    if not envs.VLLM_ENABLE_V1_MULTIPROCESSING:
        raise ValueError("Engine snapshots require VLLM_ENABLE_V1_MULTIPROCESSING=1")

    pc = vllm_config.parallel_config
    mm = vllm_config.model_config.multimodal_config
    checks = (
        (
            not vllm_config.model_config.enable_sleep_mode,
            "Engine snapshots require --enable-sleep-mode",
        ),
        (
            vllm_config.model_config.checkpoint_prepare_on_startup,
            "Engine snapshots cannot be combined with --checkpoint-prepare-on-startup",
        ),
        (
            vllm_config.kv_transfer_config is not None,
            "Engine snapshots do not support --kv-transfer-config",
        ),
        (
            vllm_config.kv_events_config is not None,
            "Engine snapshots do not support --kv-events-config",
        ),
        (
            vllm_config.observability_config.otlp_traces_endpoint is not None,
            "Engine snapshots do not support --otlp-traces-endpoint",
        ),
        (
            mm is not None and mm.mm_tensor_ipc == "torch_shm",
            "Engine snapshots do not support mm_tensor_ipc='torch_shm'",
        ),
        (
            pc.enable_fault_tolerance,
            "Engine snapshots do not support fault tolerance",
        ),
        (
            pc.enable_elastic_ep,
            "Engine snapshots do not support --enable-elastic-ep",
        ),
        (
            pc.data_parallel_backend == "ray",
            "Engine snapshots do not support Ray data parallel backend",
        ),
        (
            any(
                size != 1
                for size in (
                    pc.data_parallel_size,
                    pc.tensor_parallel_size,
                    pc.pipeline_parallel_size,
                    pc.prefill_context_parallel_size,
                    pc.decode_context_parallel_size,
                    pc.nnodes,
                )
            ),
            "Engine snapshots currently require all parallel sizes to be 1",
        ),
    )
    for failed, message in checks:
        if failed:
            raise ValueError(message)

    from vllm.platforms import current_platform
    from vllm.v1.executor.uniproc_executor import UniProcExecutor

    if executor_class is not UniProcExecutor:
        raise ValueError("Engine snapshots currently require UniProcExecutor")
    if not current_platform.is_cuda():
        raise ValueError("Engine snapshots require a CUDA platform")

    return CriuCudaSnapshotProvider.from_env(Path(os.path.abspath(snapshot_dir)))


def prepare_engine_snapshot(
    vllm_config: "VllmConfig",
    executor_class: type["Executor"],
    snapshot_dir: str,
) -> EngineSnapshotController:
    """Validate config and acquire the snapshot directory lock before model load."""
    provider = validate_engine_snapshot(vllm_config, executor_class, snapshot_dir)
    controller = EngineSnapshotController(
        snapshot_dir,
        engine=None,
        root_pid=None,
        provider=provider,
    )
    controller.start()
    return controller
