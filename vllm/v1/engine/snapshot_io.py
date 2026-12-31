# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import contextlib
import errno
import multiprocessing
import os
import queue
import select
import signal
import stat
import sys
import threading
import time
from collections.abc import Collection, Generator, Mapping
from multiprocessing import connection, resource_tracker
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import msgspec
import zmq.asyncio

from vllm.logger import init_logger
from vllm.snapshot.manifest import _write_json_atomic
from vllm.snapshot.process import detach_snapshot_streams

if TYPE_CHECKING:
    from vllm.v1.engine.core import EngineCoreProc
    from vllm.v1.engine.utils import CoreEngineProcManager

logger = init_logger(__name__)
_DETACH_TIMEOUT_SECONDS = 30.0
_SNAPSHOT_EXIT_REAP_TIMEOUT_SECONDS = 30.0


@contextlib.contextmanager
def block_snapshot_signal() -> Generator[None]:
    """Block SIGUSR2 across child launch so EngineCore threads inherit the mask."""
    previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR2})
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)


def prepare_snapshot_engine_process() -> None:
    """Isolate a snapshot-enabled EngineCoreProc before initialization.

    Detaches from the API server's session/controlling TTY, stdin, and
    multiprocessing half-pipes (sentinel, parent sentinel, parent
    resource_tracker), defaults NCCL_IB_DISABLE=1, and pre-warms an in-tree
    resource_tracker whose stdio points at /dev/null so CRIU --tree <root_pid>
    sees no external pipes or terminals.
    """
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR2})
    os.environ.setdefault("NCCL_IB_DISABLE", "1")
    with contextlib.suppress(PermissionError):
        os.setsid()
    pid = os.getpid()
    if os.getsid(0) != pid or os.getpgrp() != pid:
        raise RuntimeError(
            f"EngineCore snapshot process (pid={pid}) must be its own session "
            f"and process-group leader (sid={os.getsid(0)}, pgid={os.getpgrp()})"
        )

    devnull_r = os.open(os.devnull, os.O_RDONLY)
    try:
        os.dup2(devnull_r, 0)
    finally:
        os.close(devnull_r)

    tracker: Any = resource_tracker._resource_tracker
    with tracker._lock:
        tracker._fd = None
        tracker._pid = None
    parent: Any = multiprocessing.parent_process()
    if parent is not None and hasattr(parent, "_sentinel"):
        parent._sentinel = None

    fd_dir = Path("/proc/self/fd")
    if fd_dir.is_dir():
        pipe_fds: dict[str, list[int]] = {}
        for entry in os.listdir(fd_dir):
            if not entry.isdigit():
                continue
            fd = int(entry)
            if fd <= 2:
                continue
            try:
                mode = os.fstat(fd).st_mode
                if stat.S_ISFIFO(mode):
                    target = os.readlink(f"/proc/self/fd/{fd}")
                    pipe_fds.setdefault(target, []).append(fd)
            except OSError:
                continue
        # Close only half-pipes whose peer lives outside this process (inherited
        # multiprocessing sentinel, parent sentinel, and parent resource_tracker
        # pipes). Preserve in-process self-pipes (both ends in this process)
        # created by loaded runtime libraries such as PyTorch/CUDA.
        for fds in pipe_fds.values():
            if len(fds) == 1:
                with contextlib.suppress(OSError):
                    os.close(fds[0])

    # Pre-warm an in-tree resource_tracker with /dev/null stdio so later
    # multiprocessing.Lock() creation (e.g. UniProcExecutor) does not spawn a
    # child holding the launcher's pre-detach stdout/stderr.
    with contextlib.suppress(Exception):
        sys.stdout.flush()
    with contextlib.suppress(Exception):
        sys.stderr.flush()
    with contextlib.ExitStack() as stack:
        saved_out = os.dup(1)
        stack.callback(os.close, saved_out)
        saved_err = os.dup(2)
        stack.callback(os.close, saved_err)
        devnull_w = os.open(os.devnull, os.O_WRONLY)
        stack.callback(os.close, devnull_w)
        os.dup2(devnull_w, 1)
        os.dup2(devnull_w, 2)
        try:
            resource_tracker.ensure_running()
        finally:
            os.dup2(saved_out, 1)
            os.dup2(saved_err, 2)


async def wait_for_attach(
    input_socket: zmq.asyncio.Socket,
    core_engines: Collection[bytes],
    identity: Mapping[str, Any],
    *,
    timeout: float,
) -> None:
    """Wait on the frontend ROUTER socket for a matching EngineCore reattach."""
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"Timed out after {timeout}s waiting for restored EngineCore attach"
            )
        try:
            frames = await asyncio.wait_for(
                input_socket.recv_multipart(), timeout=remaining
            )
        except TimeoutError as exc:
            raise TimeoutError(
                f"Timed out after {timeout}s waiting for restored EngineCore attach"
            ) from exc
        if len(frames) != 2:
            logger.warning(
                "Ignoring unexpected %d-frame message while waiting for attach",
                len(frames),
            )
            continue
        engine_id, payload = frames
        if engine_id not in core_engines:
            logger.warning("Ignoring attach message from unknown EngineCore identity")
            continue
        try:
            received = msgspec.msgpack.decode(payload, type=dict[str, Any])
        except (msgspec.DecodeError, TypeError):
            logger.warning("Ignoring non-snapshot frame while waiting for attach")
            continue
        if all(received.get(key) == value for key, value in identity.items()):
            return
        logger.warning(
            "Ignoring stale EngineCore attach frame (snapshot_id=%r, generation=%r)",
            received.get("snapshot_id"),
            received.get("generation"),
        )


def _session_member_pids(session_id: int) -> list[int]:
    """Return PIDs (excluding `session_id`) belonging to Linux session `session_id`."""
    members: list[int] = []
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return members
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == session_id:
            continue
        try:
            stat_text = (entry / "stat").read_text()
        except OSError:
            continue
        end = stat_text.rfind(")")
        if end < 0:
            continue
        fields = stat_text[end + 2 :].split()
        if len(fields) >= 4 and int(fields[3]) == session_id:
            members.append(pid)
    return members


class EngineSnapshotIO:
    """Owns the EngineCore business-I/O detach/reattach cycle for level-3 snapshots."""

    def __init__(self, engine: "EngineCoreProc") -> None:
        self.engine = engine
        self._ticket: dict[str, Any] | None = None
        self._stop = threading.Event()
        self._cond = threading.Condition()
        self._state: Literal[
            "detached", "attaching", "attached", "detaching", "failed"
        ] = "detached"
        self._pending_detach = False
        self._wake_r: int | None = None
        self._wake_w: int | None = None
        self._control_thread: threading.Thread | None = None

    @property
    def io_stop(self) -> threading.Event:
        return self._stop

    @property
    def wake_fd(self) -> int | None:
        return self._wake_r

    def _open_wakeup_pipe(self) -> None:
        self._close_wakeup_pipe()
        r_fd, w_fd = os.pipe()
        os.set_blocking(r_fd, False)
        os.set_blocking(w_fd, False)
        self._wake_r = r_fd
        self._wake_w = w_fd

    def _signal_wakeup_pipe(self) -> None:
        w_fd = self._wake_w
        if w_fd is not None:
            with contextlib.suppress(OSError):
                os.write(w_fd, b"\x01")

    def _close_wakeup_pipe(self) -> None:
        r_fd, w_fd = self._wake_r, self._wake_w
        self._wake_r = None
        self._wake_w = None
        for fd in (r_fd, w_fd):
            if fd is not None:
                with contextlib.suppress(OSError):
                    os.close(fd)

    def reattach_payload(self) -> bytes | None:
        """Return compact identity payload on reattach, or None on cold start."""
        with self._cond:
            ticket = self._ticket
        if ticket is None:
            return None
        return msgspec.msgpack.encode(
            {
                "snapshot_id": ticket["snapshot_id"],
                "nonce": ticket["nonce"],
                "generation": ticket["generation"],
                "root_pid": os.getpid(),
            }
        )

    def start_control_thread(self) -> None:
        self._control_thread = threading.Thread(
            target=self._control_loop,
            daemon=True,
            name="engine-snapshot-io-control",
        )
        self._control_thread.start()

    @contextlib.contextmanager
    def attaching(self) -> Generator[None]:
        with self._cond:
            if self._state != "detached":
                raise RuntimeError(
                    f"EngineCore business I/O cannot attach in state {self._state}"
                )
            self._state = "attaching"
            self._stop.clear()
            self._open_wakeup_pipe()
        try:
            yield
        except BaseException:
            self._stop.set()
            self._signal_wakeup_pipe()
            with contextlib.suppress(Exception):
                self.engine.output_queue.put_nowait(self.engine.ENGINE_CORE_IO_DETACH)
            input_stopped, output_stopped = self._join_io_threads(
                deadline=time.monotonic() + 5.0
            )
            self._drain_detach_sentinels()
            with self._cond:
                if input_stopped and output_stopped:
                    self._close_wakeup_pipe()
                    self._state = "detached"
                else:
                    self._state = "failed"
                self._cond.notify_all()
            raise
        with self._cond:
            self._state = "attached"
            self._cond.notify_all()

    def detach(self, ticket: Mapping[str, Any]) -> None:
        with self._cond:
            if self._state != "attached":
                raise RuntimeError("EngineCore business I/O is already detached")
        # Drop launcher stdio before committing detach state so a failure
        # leaves no partial ticket mutation.
        detach_snapshot_streams()
        with self._cond:
            if self._state != "attached":
                raise RuntimeError("EngineCore business I/O is already detached")
            self._ticket = dict(ticket)
            self._state = "detaching"
            self._pending_detach = True

    def begin_detach_if_pending(self) -> None:
        with self._cond:
            if not self._pending_detach:
                return
            self._pending_detach = False
        self._stop.set()
        self._signal_wakeup_pipe()
        self.engine.output_queue.put_nowait(self.engine.ENGINE_CORE_IO_DETACH)
        threading.Thread(
            target=self._finish_detach,
            daemon=True,
            name="engine-snapshot-io-detach",
        ).start()

    def _join_io_threads(self, *, deadline: float) -> tuple[bool, bool]:
        input_thread = getattr(self.engine, "input_thread", None)
        output_thread = getattr(self.engine, "output_thread", None)
        if input_thread is not None and input_thread.is_alive():
            input_thread.join(timeout=max(0.0, deadline - time.monotonic()))
        if output_thread is not None and output_thread.is_alive():
            output_thread.join(timeout=max(0.0, deadline - time.monotonic()))
        input_stopped = input_thread is None or not input_thread.is_alive()
        output_stopped = output_thread is None or not output_thread.is_alive()
        return input_stopped, output_stopped

    def _drain_detach_sentinels(self) -> None:
        retained: list[Any] = []
        while True:
            try:
                item = self.engine.output_queue.get_nowait()
            except queue.Empty:
                break
            if item != self.engine.ENGINE_CORE_IO_DETACH:
                retained.append(item)
        for item in retained:
            with contextlib.suppress(Exception):
                self.engine.output_queue.put_nowait(item)

    def _write_marker(self, state: str, stage: str | None = None) -> None:
        ticket = self._ticket
        if ticket is None or not ticket.get("marker_path"):
            logger.error("EngineCore snapshot marker path is missing")
            return
        marker: dict[str, Any] = {
            "pid": os.getpid(),
            "nonce": ticket["nonce"],
            "generation": ticket["generation"],
            "snapshot_id": ticket["snapshot_id"],
            "state": state,
        }
        if stage is not None:
            marker["stage"] = stage
        _write_json_atomic(Path(ticket["marker_path"]), marker, overwrite=True)

    def _finish_detach(self) -> None:
        deadline = time.monotonic() + _DETACH_TIMEOUT_SECONDS
        input_stopped, output_stopped = self._join_io_threads(deadline=deadline)
        if not (input_stopped and output_stopped):
            stage = "input" if not input_stopped else "output"
            with contextlib.suppress(OSError):
                self._write_marker("detach_failed", stage)
            logger.error(
                "Timed out stopping EngineCore %s socket thread; exiting", stage
            )
            os._exit(1)
        # Close wakeup pipe before writing the detach marker so no extra pipe
        # FDs exist when CRIU freezes this process.
        self._close_wakeup_pipe()
        with self._cond:
            try:
                self._write_marker("detached")
            except OSError:
                logger.exception("Failed to write EngineCore detach marker; exiting")
                os._exit(1)
            self._state = "detached"
            self._cond.notify_all()

    def _control_loop(self) -> None:
        while self.engine.is_running():
            signal.sigwait({signal.SIGUSR2})
            if not self.engine.is_running():
                return
            with self._cond:
                deadline = time.monotonic() + _DETACH_TIMEOUT_SECONDS + 5.0
                while self._state == "detaching":
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        logger.error("Timed out waiting for detach before reattach")
                        return
                    self._cond.wait(timeout=remaining)
                if self._state != "detached":
                    continue
            logger.info("Reattaching EngineCore business I/O")
            try:
                self.engine._start_io_threads()
            except Exception:
                logger.exception("Failed to reattach EngineCore business I/O; exiting")
                os._exit(1)
            logger.info("EngineCore business I/O reattached")


class _AdoptedProcess:
    """Thread-safe Linux pidfd process handle (covers gen-0 and CRIU roots)."""

    def __init__(
        self,
        pid: int,
        name: str,
        child_proc: BaseProcess | None = None,
        *,
        pidfd: int | None = None,
    ) -> None:
        self.pid = pid
        self.name = name
        self._child_proc = child_proc
        self._lock = threading.Lock()
        self._pidfd: int | None = None
        self._pidfd = os.pidfd_open(pid) if pidfd is None else pidfd

    @property
    def sentinel(self) -> int:
        with self._lock:
            pidfd = self._pidfd
            if pidfd is None:
                raise ValueError("process object is closed")
            return pidfd

    @property
    def exitcode(self) -> int | None:
        if self.is_alive():
            return None
        with self._lock:
            child_proc = self._child_proc
        if child_proc is not None:
            with contextlib.suppress(Exception):
                child_proc.join(timeout=0)
            code = child_proc.exitcode
            return code if code is not None else -1
        return -1

    def is_alive(self) -> bool:
        with self._lock:
            pidfd = self._pidfd
            if pidfd is None:
                return False
            try:
                poller = select.poll()
                poller.register(pidfd, select.POLLIN | select.POLLHUP | select.POLLERR)
                return not poller.poll(0)
            except OSError as exc:
                if exc.errno == errno.EBADF:
                    return False
                raise

    def send_signal(self, sig: int) -> bool:
        with self._lock:
            pidfd = self._pidfd
            if pidfd is None:
                return False
            try:
                poller = select.poll()
                poller.register(pidfd, select.POLLIN | select.POLLHUP | select.POLLERR)
                if poller.poll(0):
                    return False
                pidfd_send_signal = getattr(signal, "pidfd_send_signal", None)
                if callable(pidfd_send_signal):
                    pidfd_send_signal(pidfd, sig, None, 0)
                else:
                    os.kill(self.pid, sig)
            except (ProcessLookupError, OSError):
                return False
            return True

    def terminate(self) -> None:
        self.send_signal(signal.SIGTERM)

    def kill(self) -> None:
        self.send_signal(signal.SIGKILL)

    def kill_session(self, timeout: float = 5.0) -> None:
        """SIGKILL verified session members before killing the root leader."""
        if not self.is_alive():
            return
        expected_uid = os.getuid()
        pidfd_send_signal = getattr(signal, "pidfd_send_signal", None)
        extra_fds: list[int] = []
        try:
            for member_pid in _session_member_pids(self.pid):
                try:
                    mfd = os.pidfd_open(member_pid)
                except OSError:
                    continue
                try:
                    proc_dir = Path("/proc") / str(member_pid)
                    if proc_dir.stat().st_uid != expected_uid:
                        os.close(mfd)
                        continue
                    stat_text = (proc_dir / "stat").read_text()
                    end = stat_text.rfind(")")
                    fields = stat_text[end + 2 :].split() if end >= 0 else []
                    if len(fields) >= 4 and int(fields[3]) == self.pid:
                        extra_fds.append(mfd)
                    else:
                        os.close(mfd)
                except (OSError, ValueError):
                    with contextlib.suppress(OSError):
                        os.close(mfd)
            for mfd in extra_fds:
                with contextlib.suppress(ProcessLookupError, OSError):
                    if callable(pidfd_send_signal):
                        pidfd_send_signal(mfd, signal.SIGKILL, None, 0)
            self.kill()
            if extra_fds:
                poller = select.poll()
                for mfd in extra_fds:
                    poller.register(
                        mfd, select.POLLIN | select.POLLHUP | select.POLLERR
                    )
                pending = set(extra_fds)
                deadline = time.monotonic() + timeout
                while pending:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    for mfd, event in poller.poll(max(1, int(remaining * 1000))):
                        if event & (select.POLLIN | select.POLLHUP | select.POLLERR):
                            pending.discard(mfd)
                            with contextlib.suppress(KeyError, OSError):
                                poller.unregister(mfd)
        finally:
            for mfd in extra_fds:
                with contextlib.suppress(OSError):
                    os.close(mfd)

    def join(self, timeout: float | None = None) -> None:
        with self._lock:
            pidfd = self._pidfd
            child_proc = self._child_proc
        if pidfd is not None:
            try:
                poller = select.poll()
                poller.register(pidfd, select.POLLIN | select.POLLHUP | select.POLLERR)
                timeout_ms = None if timeout is None else max(0, int(timeout * 1000))
                ready = poller.poll(timeout_ms)
            except OSError as exc:
                if exc.errno != errno.EBADF:
                    raise
                ready = [(pidfd, select.POLLHUP)]
            if ready and child_proc is not None:
                with contextlib.suppress(Exception):
                    child_proc.join(timeout=0)
            return
        if child_proc is not None:
            with contextlib.suppress(Exception):
                child_proc.join(timeout=0)

    def close(self) -> None:
        with self._lock:
            pidfd = self._pidfd
            self._pidfd = None
            child_proc = self._child_proc
            self._child_proc = None
        if pidfd is not None:
            with contextlib.suppress(OSError):
                os.close(pidfd)
        if child_proc is not None:
            with contextlib.suppress(Exception):
                if not child_proc.is_alive():
                    child_proc.join(timeout=0)
                    child_proc.close()

    def __del__(self) -> None:
        self.close()


class SnapshotProcessHandoff:
    """Coordinates CoreEngineProcManager liveness across snapshot exit/restore."""

    def __init__(self, proc_manager: "CoreEngineProcManager") -> None:
        self._pm = proc_manager
        self._lock = threading.Lock()
        self._replacement_event = threading.Event()
        self._monitor_ready = threading.Event()
        self._snapshot_exit_event = threading.Event()
        self._expected_exit_pids: set[int] = set()
        self._snapshot_pid: int | None = None
        self._snapshot_failed: str | None = None
        self._generation = 0
        self._retired: list[_AdoptedProcess] = []
        self._monitor_active = False
        self._shutdown_done = False

    def adopt_initial_processes(self) -> None:
        """Switch newly started EngineCore children to pidfd tracking.

        EngineCoreProc closes inherited multiprocessing sentinel pipes during
        snapshot startup isolation, so liveness must track pidfd rather than
        the multiprocessing pipe sentinel.
        """
        with self._lock:
            adopted: list[BaseProcess] = []
            for proc in self._pm.processes:
                if isinstance(proc, _AdoptedProcess) or proc.pid is None:
                    adopted.append(proc)
                    continue
                adopted.append(
                    cast(BaseProcess, _AdoptedProcess(proc.pid, proc.name, proc))
                )
            self._pm.processes[:] = adopted

    def mark_shutdown_complete(self) -> None:
        """Close pidfd handles once both shutdown() and monitor_liveness() finish."""
        to_close: list[_AdoptedProcess] = []
        with self._lock:
            self._shutdown_done = True
            if not self._monitor_active:
                to_close = self._pop_all_handles_locked()
        for proc in to_close:
            proc.close()

    def _pop_all_handles_locked(self) -> list[_AdoptedProcess]:
        handles = list(self._retired)
        self._retired = []
        handles.extend(
            proc for proc in self._pm.processes if isinstance(proc, _AdoptedProcess)
        )
        return handles

    def notify_stop(self) -> None:
        self._replacement_event.set()
        self._snapshot_exit_event.set()

    def processes_snapshot(self) -> list[BaseProcess]:
        with self._lock:
            return list(self._pm.processes)

    def sentinels(self) -> list[Any]:
        with self._lock:
            return [proc.sentinel for proc in self._pm.processes]

    def finished_procs(self) -> dict[str, int]:
        with self._lock:
            return {
                proc.name: proc.exitcode
                for proc in self._pm.processes
                if proc.exitcode is not None
            }

    def wait_until_ready(self, timeout: float = 5.0) -> bool:
        return self._monitor_ready.wait(timeout=timeout)

    def signal_engine(self, sig: int) -> bool:
        """Signal the active EngineCore using pidfd when adopted."""
        with self._lock:
            if len(self._pm.processes) != 1:
                return False
            proc = self._pm.processes[0]
            if isinstance(proc, _AdoptedProcess):
                return proc.send_signal(sig)
            if proc.pid is None or not proc.is_alive():
                return False
            pid = proc.pid
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            return False
        return True

    def _close_retired(self) -> None:
        with self._lock:
            retired = self._retired
            self._retired = []
        for proc in retired:
            proc.close()

    def _reap_expected_exit(self, proc: BaseProcess) -> bool:
        deadline = time.monotonic() + _SNAPSHOT_EXIT_REAP_TIMEOUT_SECONDS
        while proc.is_alive() and not self._pm.manager_stopped.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            proc.join(timeout=min(1.0, remaining))
        if self._pm.manager_stopped.is_set():
            self._snapshot_exit_event.set()
            return True
        if proc.is_alive():
            return False
        proc.join(timeout=0)
        return True

    def monitor_liveness(self) -> None:
        from vllm.v1.engine.utils import _exited_cleanly

        with self._lock:
            self._monitor_active = True
        try:
            while not self._pm.manager_stopped.is_set():
                self._close_retired()
                with self._lock:
                    if self._pm.manager_stopped.is_set():
                        break
                    if self._snapshot_failed is not None:
                        self._pm.failed_proc_name = (
                            self._pm.processes[0].name
                            if self._pm.processes
                            else "EngineCore"
                        )
                        break
                    generation = self._generation
                    sentinel_to_proc = {
                        proc.sentinel: proc for proc in self._pm.processes
                    }
                    self._monitor_ready.set()
                if not sentinel_to_proc:
                    break
                died_sentinels = connection.wait(sentinel_to_proc, timeout=1)
                if not died_sentinels:
                    continue

                unexpected_exit = False
                for sentinel in died_sentinels:
                    proc = sentinel_to_proc[cast(int, sentinel)]
                    with self._lock:
                        if proc.pid in self._expected_exit_pids:
                            self._expected_exit_pids.remove(proc.pid)
                            expected_exit = True
                        elif proc not in self._pm.processes:
                            expected_exit = True
                        else:
                            expected_exit = False
                            # Adopted processes track liveness via pidfd: gen-0
                            # children expose real exitcode via child_proc,
                            # while reparented CRIU roots report -1 on exit.
                            crashed = (
                                proc.exitcode != 0
                                if isinstance(proc, _AdoptedProcess)
                                else not _exited_cleanly(proc)
                            )
                            if not self._pm.manager_stopped.is_set() and crashed:
                                self._pm.failed_proc_name = proc.name
                    if expected_exit:
                        if self._reap_expected_exit(proc):
                            self._snapshot_exit_event.set()
                        else:
                            with self._lock:
                                self._snapshot_failed = (
                                    f"EngineCore {proc.pid} did not finish exiting"
                                )
                            unexpected_exit = True
                    else:
                        unexpected_exit = True
                if unexpected_exit:
                    break

                # Wait until a replacement is adopted or the capture is canceled.
                # Do not require is_alive() here so a restored process that dies
                # immediately is observed and reported on the next outer pass.
                while not self._pm.manager_stopped.is_set():
                    with self._lock:
                        if self._snapshot_failed is not None:
                            break
                        if self._generation != generation:
                            self._replacement_event.clear()
                            break
                        if self._snapshot_pid is None:
                            if any(proc.is_alive() for proc in self._pm.processes):
                                self._replacement_event.clear()
                                break
                            self._snapshot_failed = (
                                "EngineCore exited with no replacement"
                            )
                            break
                        self._replacement_event.clear()
                    self._replacement_event.wait(timeout=1)
        finally:
            to_close: list[_AdoptedProcess] = []
            with self._lock:
                self._monitor_active = False
                if self._shutdown_done:
                    to_close = self._pop_all_handles_locked()
                else:
                    to_close = list(self._retired)
                    self._retired = []
            for proc in to_close:
                proc.close()

        if not self._pm.manager_stopped.is_set():
            self._pm.shutdown()

    def prepare_snapshot(self) -> int:
        if not self.wait_until_ready(timeout=5):
            raise TimeoutError("timed out waiting for EngineCore liveness monitor")
        with self._lock:
            if self._snapshot_pid is not None:
                raise RuntimeError("an EngineCore snapshot is already active")
            if len(self._pm.processes) != 1:
                raise RuntimeError("EngineCore snapshots require one root process")
            proc = self._pm.processes[0]
            if not proc.is_alive() or proc.pid is None:
                raise RuntimeError("EngineCore root is not alive")
            self._snapshot_pid = proc.pid
            self._expected_exit_pids.add(proc.pid)
            self._snapshot_failed = None
            self._replacement_event.clear()
            self._snapshot_exit_event.clear()
            return proc.pid

    def cancel_snapshot(self) -> None:
        with self._lock:
            if self._snapshot_pid is not None:
                self._expected_exit_pids.discard(self._snapshot_pid)
            self._snapshot_pid = None
            self._replacement_event.set()

    def fail_snapshot(self, reason: str) -> None:
        with self._lock:
            self._snapshot_pid = None
            self._snapshot_failed = reason
            self._replacement_event.set()

    def wait_for_snapshot_exit(self, timeout: float = 30) -> None:
        if not self._snapshot_exit_event.wait(timeout):
            raise TimeoutError("timed out waiting for EngineCore source exit")

    def adopt_restored_process(self, pid: int, *, pidfd: int | None = None) -> None:
        """Adopt a CRIU-restored EngineCore root, taking ownership of `pidfd`."""
        adopted: _AdoptedProcess | None = None
        try:
            with self._lock:
                if len(self._pm.processes) != 1:
                    raise RuntimeError("EngineCore snapshots require one root process")
                current = self._pm.processes[0]
                current_name = current.name
                stopped = self._pm.manager_stopped.is_set()
                if not stopped and self._snapshot_pid is None and current.is_alive():
                    raise RuntimeError("no EngineCore snapshot is active")

            # Construct _AdoptedProcess (opening pidfd if not provided) BEFORE
            # mutating any handoff state so an instant-crash ProcessLookupError
            # leaves no half-retired state behind.
            adopted = _AdoptedProcess(pid, current_name, pidfd=pidfd)
            pidfd = None
            if stopped:
                adopted.kill_session()
                adopted.close()
                raise RuntimeError("EngineCore process manager is already stopped")

            with self._lock:
                if self._pm.manager_stopped.is_set():
                    stopped = True
                else:
                    current = self._pm.processes[0]
                    if self._snapshot_pid is None and current.is_alive():
                        raise RuntimeError("no EngineCore snapshot is active")
                    self._expected_exit_pids.discard(pid)
                    self._monitor_ready.clear()
                    if isinstance(current, _AdoptedProcess):
                        self._retired.append(current)
                    self._pm.processes[:] = [cast(BaseProcess, adopted)]
                    adopted = None
                    self._generation += 1
                    self._snapshot_pid = None
                    self._replacement_event.set()
            if stopped:
                assert adopted is not None
                adopted.kill_session()
                adopted.close()
                raise RuntimeError("EngineCore process manager is already stopped")
        except BaseException:
            if pidfd is not None:
                with contextlib.suppress(OSError):
                    os.close(pidfd)
            if adopted is not None:
                adopted.close()
            raise

    def discard_restored_process(self) -> None:
        with self._lock:
            if self._snapshot_pid is not None:
                self._expected_exit_pids.discard(self._snapshot_pid)
                self._snapshot_pid = None
            if len(self._pm.processes) != 1:
                raise RuntimeError("EngineCore snapshots require one root process")
            proc = self._pm.processes[0]
            pid = proc.pid
            if pid is None or not proc.is_alive():
                return
            self._expected_exit_pids.add(pid)
            self._replacement_event.clear()

        # Perform blocking termination/reap outside self._lock so liveness
        # monitoring and shutdown are never blocked.
        try:
            if isinstance(proc, _AdoptedProcess):
                proc.kill_session(timeout=5.0)
            else:
                from vllm.utils.system_utils import kill_process_tree

                kill_process_tree(pid)
            proc.join(timeout=5)
            if proc.is_alive():
                raise RuntimeError(
                    f"EngineCore process tree rooted at PID {pid} did not exit"
                )
        except BaseException:
            with self._lock:
                self._expected_exit_pids.discard(pid)
            raise
