# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib
import os
import shutil
import signal
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.snapshot.runtime import LocalSnapshotTools

logger = init_logger(__name__)

_CRIU_TIMEOUT_SECONDS = 900.0
_CUDA_STATE_TIMEOUT_SECONDS = 30.0
_RM_TIMEOUT_SECONDS = 30.0


class SnapshotCaptureFatalError(RuntimeError):
    """Raised when CRIU capture leaves the source EngineCore unresumable."""


@dataclass(frozen=True, slots=True)
class SnapshotCaptureResult:
    """Result returned by a level-3 snapshot capture."""

    root_pid: int
    root_cmdline: tuple[str, ...] = ()
    process_tree: tuple[int, ...] = ()
    provider: str = "criu_cuda"


@dataclass(frozen=True, slots=True)
class SnapshotRestoreResult:
    """Result returned by a level-3 snapshot restore."""

    root_pid: int
    provider: str = "criu_cuda"


def _error_detail(error: BaseException) -> str:
    return str(error) or type(error).__name__


def _boottime_ticks_watermark() -> int | None:
    clock_boottime = getattr(time, "CLOCK_BOOTTIME", None)
    if clock_boottime is None:
        return None
    try:
        hz = os.sysconf("SC_CLK_TCK")
        now_s = time.clock_gettime(clock_boottime)
    except (AttributeError, OSError, ValueError):
        return None
    # Allow a 2-second margin for kernel jiffies rounding while still rejecting
    # any pre-existing session leader that predates CRIU restore.
    return max(0, int((now_s - 2.0) * hz))


@dataclass(slots=True)
class CriuCudaSnapshotProvider:
    """CRIU + CUDA-plugin level-3 provider backed by LocalSnapshotTools."""

    tools: "LocalSnapshotTools"
    timeout_seconds: float = _CRIU_TIMEOUT_SECONDS
    _proc_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    _active_proc: subprocess.Popen[str] | None = field(
        default=None, init=False, repr=False
    )
    _aborted: bool = field(default=False, init=False, repr=False)

    @classmethod
    def from_env(cls, snapshot_root: Path) -> "CriuCudaSnapshotProvider":
        from vllm.snapshot.runtime import LocalSnapshotTools

        tools = LocalSnapshotTools()
        action = "restore" if snapshot_root.exists() else "create"
        tools.preflight(action, snapshot_root, require_pidfd=True)
        return cls(tools=tools, timeout_seconds=tools.timeout_s)

    def capture(self, root_pid: int, snapshot_dir: Path) -> SnapshotCaptureResult:
        with self._proc_lock:
            if self._aborted:
                raise RuntimeError("CRIU dump aborted by shutdown")
        process_tree = self.tools.validate_process_tree(root_pid)
        root_cmdline = self.tools.process_command(root_pid)
        snapshot_dir.mkdir(parents=False, mode=0o700, exist_ok=False)
        images_dir = snapshot_dir / "images"
        work_dir = snapshot_dir / "work"
        images_dir.mkdir(mode=0o700)
        work_dir.mkdir(mode=0o700)
        fd_map = snapshot_dir / "ignored-nvidia-fds.tsv"
        fd_map.touch(mode=0o600)
        remaps_before = self.tools.link_remap_names()
        criu_started = False
        try:
            with self._proc_lock:
                if self._aborted:
                    raise RuntimeError("CRIU dump aborted by shutdown")
            criu_started = True
            self._run_criu(
                "dump",
                fd_map,
                [
                    "--tree",
                    str(root_pid),
                    "--images-dir",
                    str(images_dir),
                    "--work-dir",
                    str(work_dir),
                    "--log-file",
                    "dump.log",
                    *self.tools.criu_common_options,
                ],
            )
            self.tools.capture_link_remaps(
                snapshot_dir, self.tools.link_remap_names() - remaps_before
            )
        except BaseException as primary:
            secondary = self._cleanup_new_link_remaps(remaps_before)
            if not isinstance(primary, Exception) or not criu_started:
                raise
            detail = self._with_criu_log(primary, work_dir / "dump.log")
            # A CRIU dump timeout force-killed CRIU mid-ptrace; treat the
            # target as unresumable regardless of cuda-checkpoint state.
            timed_out = isinstance(primary, subprocess.TimeoutExpired)
            cuda_state = None if timed_out else self._cuda_state(root_pid)
            if timed_out or cuda_state != "running":
                reason = (
                    "CRIU dump timed out"
                    if timed_out
                    else f"EngineCore CUDA state after failed dump: {cuda_state!r}"
                )
                message = f"{detail}\n{reason}"
                if secondary:
                    message += f"\nCleanup errors: {'; '.join(secondary)}"
                raise SnapshotCaptureFatalError(message) from primary
            if secondary:
                raise RuntimeError(
                    f"{detail}\nCleanup errors: {'; '.join(secondary)}"
                ) from primary
            raise detail from primary
        return SnapshotCaptureResult(
            root_pid=root_pid,
            root_cmdline=root_cmdline,
            process_tree=process_tree,
        )

    def restore(
        self,
        snapshot_dir: Path,
        *,
        expected_root_pid: int,
        expected_cmdline: tuple[str, ...] | None = None,
        expected_pids: tuple[int, ...] | None = None,
    ) -> tuple[SnapshotRestoreResult, int]:
        """Restore the EngineCore tree and return `(result, pinned_pidfd)`.

        Caller takes ownership of `pinned_pidfd` (verified session leader with
        matching UID, command line, and restore-time watermark) and must adopt
        or close it.
        """
        self.tools.probe_pids_free(expected_pids or (expected_root_pid,))
        images_dir = snapshot_dir / "images"
        fd_map = snapshot_dir / "ignored-nvidia-fds.tsv"
        work_dir = snapshot_dir / f"restore-work-{uuid.uuid4().hex}"
        work_dir.mkdir(mode=0o700, exist_ok=False)
        pidfile = work_dir / "root.pid"
        staged_remaps: dict[str, tuple[int, int]] = {}
        pinned_pidfd: int | None = None
        criu_started = False
        expected_uid = os.getuid()
        min_starttime = _boottime_ticks_watermark()
        try:
            staged_remaps = self.tools.restore_link_remaps(snapshot_dir)
            criu_started = True
            self._run_criu(
                "restore",
                fd_map,
                [
                    "--images-dir",
                    str(images_dir),
                    "--work-dir",
                    str(work_dir),
                    "--log-file",
                    "restore.log",
                    *self.tools.criu_common_options,
                    "--restore-detached",
                    "--pidfile",
                    str(pidfile),
                ],
            )
            pinned_pidfd = self.tools.pin_session_root(
                expected_root_pid,
                expected_cmdline=expected_cmdline,
                expected_uid=expected_uid,
                min_starttime=min_starttime,
            )
            restored_pid = self.tools.read_restored_pid(pidfile)
            if restored_pid != expected_root_pid:
                raise RuntimeError(
                    f"restored PID {restored_pid} does not match expected "
                    f"{expected_root_pid}"
                )
        except BaseException as primary:
            secondary: list[str] = []
            # Only attempt fallback pinning when CRIU actually started and only
            # signal processes whose UID, cmdline, session leadership, and
            # starttime all match this restore invocation.
            if pinned_pidfd is None and criu_started:
                with contextlib.suppress(Exception):
                    pinned_pidfd = self.tools.pin_session_root(
                        expected_root_pid,
                        expected_cmdline=expected_cmdline,
                        expected_uid=expected_uid,
                        min_starttime=min_starttime,
                    )
            if pinned_pidfd is not None:
                try:
                    self.tools.kill_pinned_session(pinned_pidfd, expected_root_pid)
                except BaseException as kill_error:
                    secondary.append(f"restored cleanup: {_error_detail(kill_error)}")
                finally:
                    with contextlib.suppress(OSError):
                        os.close(pinned_pidfd)
                    pinned_pidfd = None
            try:
                self.tools.rollback_link_remaps(staged_remaps)
            except BaseException as remap_error:
                secondary.append(f"remap rollback: {_error_detail(remap_error)}")
            detail = (
                self._with_criu_log(primary, work_dir / "restore.log")
                if isinstance(primary, Exception)
                else None
            )
            try:
                self.cleanup_snapshot_dir(work_dir)
            except BaseException as dir_error:
                secondary.append(f"work dir cleanup: {_error_detail(dir_error)}")
            if detail is None:
                raise
            if secondary:
                raise RuntimeError(
                    f"{detail}\nCleanup errors: {'; '.join(secondary)}"
                ) from primary
            raise detail from primary

        # Cleanup of restore-work-* is best-effort once CRIU succeeded.
        try:
            self.cleanup_snapshot_dir(work_dir)
        except OSError as exc:
            logger.warning(
                "Failed to remove temporary CRIU restore work dir %s: %s",
                work_dir,
                exc,
            )
        return SnapshotRestoreResult(root_pid=restored_pid), pinned_pidfd

    def cleanup_snapshot_dir(self, snapshot_dir: Path) -> None:
        if not snapshot_dir.exists() and not snapshot_dir.is_symlink():
            return
        try:
            shutil.rmtree(snapshot_dir)
            return
        except PermissionError:
            if os.geteuid() == 0:
                raise
        result = subprocess.run(
            [*self.tools.privileged_prefix(), "rm", "-rf", "--", str(snapshot_dir)],
            check=False,
            capture_output=True,
            text=True,
            timeout=_RM_TIMEOUT_SECONDS,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            raise OSError(
                f"failed to remove snapshot directory {snapshot_dir}: "
                f"{detail or f'rm exited {result.returncode}'}"
            )

    def abort(self) -> None:
        with self._proc_lock:
            self._aborted = True
            proc = self._active_proc
        if proc is None or proc.poll() is not None:
            return
        self._terminate_process_group(proc)

    def _run_criu(self, action: str, fd_map: Path, arguments: list[str]) -> None:
        with self._proc_lock:
            if self._aborted:
                raise RuntimeError(f"CRIU {action} aborted by shutdown")
        command, env = self.tools.criu_command(action, fd_map, arguments)
        proc = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            start_new_session=True,
        )
        aborted_mid_spawn = False
        with self._proc_lock:
            if self._aborted:
                aborted_mid_spawn = True
            else:
                self._active_proc = proc
        if aborted_mid_spawn:
            self._terminate_process_group(proc)
            raise RuntimeError(f"CRIU {action} aborted by shutdown")
        try:
            try:
                stdout, stderr = proc.communicate(timeout=self.timeout_seconds)
            except BaseException:
                self._terminate_process_group(proc)
                raise
        finally:
            with self._proc_lock:
                if self._active_proc is proc:
                    self._active_proc = None
        if proc.returncode != 0:
            detail = (stderr or stdout or "").strip()
            raise RuntimeError(
                f"CRIU {action} failed ({proc.returncode})"
                + (f": {detail}" if detail else "")
            )

    def _terminate_process_group(self, proc: subprocess.Popen[str]) -> None:
        for sig, wait_timeout in ((signal.SIGTERM, 5.0), (signal.SIGKILL, 5.0)):
            if proc.poll() is not None:
                return
            self._signal_criu_tree(proc.pid, sig)
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=wait_timeout)
                return

    def _signal_criu_tree(self, pid: int, sig: int) -> None:
        if os.geteuid() == 0:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pid, sig)
            return
        privileged = self.tools.privileged_prefix()
        # With sudo use_pty, criu may live in a child session outside sudo's
        # process group; signal direct children first, then sudo's group.
        for cmd in (
            [*privileged, "pkill", f"-{int(sig)}", "-P", str(pid)],
            [*privileged, "kill", f"-{int(sig)}", "--", f"-{pid}"],
        ):
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                subprocess.run(
                    cmd,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                )

    def _cuda_state(self, root_pid: int) -> str | None:
        try:
            result = subprocess.run(
                [
                    *self.tools.privileged_prefix(),
                    self.tools.cuda_checkpoint,
                    "--get-state",
                    "--pid",
                    str(root_pid),
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=_CUDA_STATE_TIMEOUT_SECONDS,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if result.returncode != 0:
            return None
        return result.stdout.strip().lower() or None

    def _cleanup_new_link_remaps(self, remaps_before: set[str]) -> list[str]:
        try:
            remaps_after = self.tools.link_remap_names()
        except BaseException as exc:
            return [f"remap inventory: {_error_detail(exc)}"]
        errors: list[str] = []
        for name in sorted(remaps_after - remaps_before):
            try:
                (self.tools.shm_dir / name).unlink(missing_ok=True)
            except BaseException as exc:
                errors.append(f"unlink {name}: {_error_detail(exc)}")
        return errors

    def _with_criu_log(self, exc: Exception, log_path: Path) -> RuntimeError:
        return RuntimeError(
            f"{_error_detail(exc)}\nCRIU log tail:\n"
            f"{self.tools.criu_log_tail(log_path)}"
        )
