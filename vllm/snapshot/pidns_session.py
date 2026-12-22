# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""External PID namespace session and pidfd helpers for snapshot restores."""

from __future__ import annotations

import os
import select
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from vllm.snapshot.manifest import SnapshotSecurityError, _require_trusted_path_chain
from vllm.snapshot.pidns import (
    HELPER_PATH,
    _close_fd,
    exec_with_nsfd_command,
    init_command,
    map_namespace_processes,
    read_namespace_inode,
    read_ns_pids,
)
from vllm.snapshot.types import (
    SnapshotCreateError,
    SnapshotRestoreError,
    _error_detail,
)

_EXTERNAL_PIDNS_KEY = "vllm_pidns"
_DIAGNOSTIC_LIMIT = 8192
_PIDFD_POLL_MASK = select.POLLIN | select.POLLHUP | select.POLLERR
_AF_UNIX_PATH_MAX = 107
_ARM_SOCKET_DIR_PREFIX = "vllm-pidns-"
_ARM_SOCKET_NAME = "arm.sock"
# Reserve "/<prefix><8-char mkdtemp suffix>/<sock_name>" within sun_path[108].
_ARM_SOCKET_TMPDIR_MAX_BYTES = (
    _AF_UNIX_PATH_MAX - 1 - len(_ARM_SOCKET_DIR_PREFIX) - 8 - 1 - len(_ARM_SOCKET_NAME)
)
_UNREAPED_ZOMBIE_GRACE_S = 2.0


def read_process_command(pid: int) -> tuple[str, ...]:
    payload = (Path("/proc") / str(pid) / "cmdline").read_bytes()
    return tuple(os.fsdecode(arg) for arg in payload.split(b"\0") if arg)


def pidfd_open(pid: int) -> int:
    opener = getattr(os, "pidfd_open", None)
    if not callable(opener):
        raise SnapshotRestoreError("snapshot requires Linux pidfd support")
    return opener(pid)


def pidfd_event_is_exit(event: int) -> bool:
    if event & (select.POLLERR | select.POLLNVAL):
        raise SnapshotRestoreError("restored process pidfd poll failed")
    return bool(event & (select.POLLIN | select.POLLHUP))


def pidfd_exited(pidfd: int) -> bool:
    poller = select.poll()
    poller.register(pidfd, _PIDFD_POLL_MASK)
    return any(pidfd_event_is_exit(event) for _fd, event in poller.poll(0))


def pidfd_send_signal(pidfd: int, sig: int) -> None:
    sender = getattr(signal, "pidfd_send_signal", None)
    if not callable(sender):
        raise SnapshotRestoreError("snapshot requires Linux pidfd support")
    sender(pidfd, sig, None, 0)


def _proc_exit_info(
    pid: int, *, proc_root: Path = Path("/proc")
) -> tuple[str, int, int, int]:
    """Return `(state, ppid, num_threads, starttime)` from `/proc/<pid>/stat`."""
    payload = (proc_root / str(pid) / "stat").read_text()
    command_end = payload.rfind(")")
    fields = payload[command_end + 2 :].split()
    if command_end < 0 or len(fields) < 20:
        raise ValueError(f"invalid process state for PID {pid}")
    return fields[0], int(fields[1]), int(fields[17]), int(fields[19])


def wait_pidfds_exit(
    handles: Iterable[tuple[int, int]],
    timeout_s: float,
    *,
    incomplete_message: str = "restored process cleanup is incomplete",
    pidns: PortablePidns | None = None,
    proc_root: Path = Path("/proc"),
) -> None:
    poller = select.poll()
    pending: set[int] = set()
    for _pid, pidfd in handles:
        poller.register(pidfd, _PIDFD_POLL_MASK)
        pending.add(pidfd)
    deadline = time.monotonic() + timeout_s
    zombie_since: float | None = None
    stuck_zombies: tuple[tuple[int, int], ...] = ()
    while pending:
        now = time.monotonic()
        remaining = deadline - now
        if remaining <= 0:
            raise SnapshotRestoreError(incomplete_message)
        only_stub_pending = pidns is not None and pending == {pidns.stub_pidfd}
        poll_s = (
            min(remaining, 0.2, max(0.01, _UNREAPED_ZOMBIE_GRACE_S / 2))
            if only_stub_pending
            else remaining
        )
        for pidfd, event in poller.poll(max(1, int(poll_s * 1000))):
            if not pidfd_event_is_exit(event):
                continue
            pending.discard(pidfd)
            with suppress(KeyError, OSError):
                poller.unregister(pidfd)
        if not pending or not only_stub_pending or pidns is None:
            zombie_since = None
            stuck_zombies = ()
            continue
        zombies = pidns.unreaped_outer_zombies(proc_root=proc_root)
        if not zombies:
            zombie_since = None
            stuck_zombies = ()
            continue
        now = time.monotonic()
        if zombies != stuck_zombies or zombie_since is None:
            stuck_zombies = zombies
            zombie_since = now
            continue
        if now - zombie_since >= _UNREAPED_ZOMBIE_GRACE_S:
            joined = ", ".join(str(pid) for pid, _start in zombies)
            raise SnapshotRestoreError(
                f"{incomplete_message}: restored PID namespace init is blocked "
                f"waiting for unreaped zombie PID(s) [{joined}] (ensure outer "
                "PID 1 reaps zombies, e.g. run with --init or --pid=host)"
            )


def _abspath_command(command: str) -> str:
    if os.path.isabs(command):
        return command
    resolved = shutil.which(command)
    if resolved is not None:
        return os.path.abspath(resolved)
    return os.path.abspath(command) if os.sep in command else command


def _arm_socket_parent(*, privileged: bool) -> str:
    # Non-root sudo launches drop supplementary groups in the init stub; prefer
    # /tmp when writable so group-gated TMPDIR trees do not fail connect().
    if privileged and os.access("/tmp", os.W_OK | os.X_OK):
        return "/tmp"
    tmpdir = os.path.abspath(tempfile.gettempdir())
    if len(os.fsencode(tmpdir.rstrip(os.sep))) <= _ARM_SOCKET_TMPDIR_MAX_BYTES:
        return tmpdir
    return "/tmp"


def portable_dump_args(process_tree: tuple[int, ...]) -> tuple[str, ...]:
    """Return CRIU `--external` arguments for an isolated portable dump."""
    if not process_tree:
        raise SnapshotCreateError("snapshot process tree cannot be empty")
    if 1 in process_tree:
        raise SnapshotCreateError(
            "snapshot process tree containing PID 1 cannot use a portable PID namespace"
        )
    try:
        pid_ns_inodes = {read_namespace_inode(pid, "pid") for pid in process_tree}
    except (OSError, ValueError) as error:
        raise SnapshotCreateError(
            f"could not read target PID namespace: {error}"
        ) from error
    if len(pid_ns_inodes) != 1:
        raise SnapshotCreateError("snapshot process tree spans multiple PID namespaces")
    pid_ns_inode = next(iter(pid_ns_inodes))
    return ("--external", f"pid[{pid_ns_inode}]:{_EXTERNAL_PIDNS_KEY}")


def validate_pidns_paths(*, privileged: bool) -> tuple[str, Path]:
    """Resolve and verify the Python executable and `pidns.py` helper paths."""
    helper = HELPER_PATH
    if not helper.is_file():
        raise SnapshotRestoreError(f"PID namespace helper is invalid: {helper}")
    try:
        if not sys.executable or not os.path.isabs(sys.executable):
            raise OSError(f"{sys.executable!r} is not an absolute path")
        python_bin = Path(sys.executable).resolve(strict=True)
        if not stat.S_ISREG(python_bin.lstat().st_mode):
            raise OSError(f"{python_bin} is not a regular file")
    except OSError as error:
        raise SnapshotRestoreError(
            f"Python executable for PID namespace helper is invalid: {error}"
        ) from error
    if "=" in str(python_bin):
        raise SnapshotRestoreError(f"invalid command path: {str(python_bin)!r}")
    if privileged:
        private_group_cache: dict[tuple[int, int], bool] = {}
        for path, what in (
            (helper, "PID namespace helper"),
            (python_bin, "Python executable"),
            (Path(os.__file__).resolve().parent, "Python standard library"),
        ):
            try:
                _require_trusted_path_chain(
                    path,
                    what=what,
                    allow_user_private_group=True,
                    private_group_cache=private_group_cache,
                )
            except SnapshotSecurityError as error:
                raise SnapshotRestoreError(str(error)) from error
    return str(python_bin), helper


@dataclass(slots=True)
class PortablePidns:
    """Pinned external PID/mount namespace session for one portable restore."""

    stub_pid: int
    stub_pidfd: int
    pid_ns_inode: int
    mnt_ns_inode: int
    _paths: tuple[str, Path]
    _arm_conn: socket.socket

    @property
    def stub_handle(self) -> tuple[int, int]:
        return (self.stub_pid, self.stub_pidfd)

    @classmethod
    def start(
        cls,
        run: Callable[..., subprocess.CompletedProcess[str]],
        privileged: list[str],
        timeout_s: float,
    ) -> PortablePidns:
        paths = validate_pidns_paths(privileged=bool(privileged))
        base_tmp = _arm_socket_parent(privileged=bool(privileged))
        sock_dir: str | None = None
        sock_path: str | None = None
        server: socket.socket | None = None
        arm_conn: socket.socket | None = None
        session: PortablePidns | None = None
        owned_stub = False
        try:
            sock_dir = tempfile.mkdtemp(prefix=_ARM_SOCKET_DIR_PREFIX, dir=base_tmp)
            sock_path = os.path.join(sock_dir, _ARM_SOCKET_NAME)
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server.bind(sock_path)
            os.chmod(sock_path, 0o600)
            server.listen(1)
            init_cmd = init_command(
                paths[0], paths[1], os.geteuid(), os.getegid(), sock_path
            )
            try:
                result = run([*privileged, *init_cmd], timeout=min(30.0, timeout_s))
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                stderr = getattr(error, "stderr", "") or ""
                tail = (
                    stderr[-_DIAGNOSTIC_LIMIT:].decode(errors="replace")
                    if isinstance(stderr, bytes)
                    else stderr[-_DIAGNOSTIC_LIMIT:]
                ).strip()
                detail = (
                    f"{_error_detail(error)}: {tail}" if tail else _error_detail(error)
                )
                raise SnapshotRestoreError(
                    f"failed to create restore PID namespace: {detail}"
                ) from error
            try:
                stub_pid, pid_ino, mnt_ino = (
                    int(part) for part in result.stdout.strip().split()
                )
                if stub_pid <= 0 or pid_ino <= 0 or mnt_ino <= 0:
                    raise ValueError
            except ValueError as error:
                raise SnapshotRestoreError(
                    f"invalid restore PID namespace init output: {result.stdout!r}"
                ) from error

            server.setblocking(False)
            arm_conn, _ = server.accept()
            if hasattr(socket, "SO_PEERCRED"):
                peer_pid, peer_uid, _ = struct.unpack(
                    "iII",
                    arm_conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12),
                )
                if peer_pid != stub_pid or peer_uid != os.geteuid():
                    raise SnapshotRestoreError(
                        "restore PID namespace arm peer mismatch"
                    )

            stub_pidfd = pidfd_open(stub_pid)
            session = cls(stub_pid, stub_pidfd, pid_ino, mnt_ino, paths, arm_conn)
            arm_conn = None
            if read_namespace_inode(stub_pid, "pid") != pid_ino:
                raise SnapshotRestoreError("restore PID namespace inode mismatch")
            if read_ns_pids(stub_pid) != (stub_pid, 1):
                raise SnapshotRestoreError(
                    "restore PID namespace init is not PID 1 in its namespace"
                )
            if read_process_command(stub_pid) != tuple(init_cmd):
                raise SnapshotRestoreError(
                    "restore PID namespace init command mismatch"
                )
            if pidfd_exited(stub_pidfd):
                raise SnapshotRestoreError(
                    "restore PID namespace init exited before restore"
                )
            owned_stub = True
            if mnt_ino == read_namespace_inode(os.getpid(), "mnt"):
                raise SnapshotRestoreError(
                    "restore PID namespace init did not isolate mount namespace"
                )
            if read_namespace_inode(stub_pid, "mnt") != mnt_ino:
                raise SnapshotRestoreError("restore mount namespace inode mismatch")
            return session
        except BaseException as error:
            cleanup_detail: str | None = None
            if session is not None:
                if owned_stub:
                    try:
                        session.terminate(timeout_s)
                    except Exception as cleanup_error:
                        cleanup_detail = _error_detail(cleanup_error)
                else:
                    session.close()
            elif arm_conn is not None:
                with suppress(OSError):
                    arm_conn.close()
            if not isinstance(error, Exception):
                raise
            if cleanup_detail is not None:
                raise SnapshotRestoreError(
                    f"{_error_detail(error)}; stub cleanup failed: {cleanup_detail}"
                ) from error
            if isinstance(error, SnapshotRestoreError):
                raise
            raise SnapshotRestoreError(
                f"could not pin restore PID namespace: {error}"
            ) from error
        finally:
            if server is not None:
                with suppress(OSError):
                    server.close()
            if sock_path is not None:
                with suppress(OSError):
                    os.unlink(sock_path)
            if sock_dir is not None:
                with suppress(OSError):
                    os.rmdir(sock_dir)

    def wrap_criu_command(self, criu_command: list[str]) -> list[str]:
        if pidfd_exited(self.stub_pidfd):
            raise SnapshotRestoreError("restore PID namespace init exited before CRIU")
        python_bin, helper = self._paths
        return exec_with_nsfd_command(
            python_bin,
            helper,
            self.stub_pid,
            self.pid_ns_inode,
            self.mnt_ns_inode,
            _EXTERNAL_PIDNS_KEY,
            [_abspath_command(criu_command[0]), *criu_command[1:]],
        )

    def _map_processes(self, *, proc_root: Path = Path("/proc")) -> dict[int, int]:
        try:
            return map_namespace_processes(
                self.stub_pid, self.pid_ns_inode, proc_root=proc_root
            )
        except ValueError as error:
            raise SnapshotRestoreError(str(error)) from error

    def resolve_tree(
        self,
        work_dir: Path,
        process_tree: tuple[int, ...],
        cuda_holders: tuple[int, ...],
        *,
        read_restored_pid: Callable[[Path], int] | None = None,
        proc_root: Path = Path("/proc"),
    ) -> tuple[tuple[int, ...], tuple[int, ...], dict[int, int]]:
        if pidfd_exited(self.stub_pidfd):
            raise SnapshotRestoreError(
                "restore PID namespace init exited during verification"
            )
        mapped = self._map_processes(proc_root=proc_root)
        if set(mapped) != set(process_tree):
            pidfile = work_dir / "restored.pid"
            outer_root: int | None = None
            try:
                outer_root = (
                    read_restored_pid(pidfile)
                    if read_restored_pid is not None
                    else int(pidfile.read_text().strip())
                )
            except (SnapshotRestoreError, OSError, ValueError):
                outer_root = None
            if outer_root is not None:
                try:
                    read_namespace_inode(outer_root, "pid", proc_root=proc_root)
                except PermissionError as error:
                    raise SnapshotRestoreError(
                        "restored process UID does not match the restore controller"
                    ) from error
                except (OSError, ValueError):
                    pass
            raise SnapshotRestoreError(
                "restored PID namespace does not match the captured process tree"
            )
        return (
            tuple(mapped[inner] for inner in process_tree),
            tuple(mapped[inner] for inner in cuda_holders),
            mapped,
        )

    def unreaped_outer_zombies(
        self, *, proc_root: Path = Path("/proc")
    ) -> tuple[tuple[int, int], ...]:
        """Return `(pid, starttime)` for outer-parented zombies blocking exit.

        After `SIGKILL` is sent to `stub_pid`, Linux `zap_pid_ns_processes()`
        blocks inner PID 1 in `TASK_IDLE` until every task in the namespace is
        reaped, including a restored root whose parent is outer PID 1. A
        multithreaded task whose leader is in `Z` while sibling threads are
        still tearing down (`num_threads > 1`) is not yet reapable and is
        excluded.
        """
        in_ns: dict[int, tuple[str, int, int, int]] = {}
        try:
            entries = list(proc_root.iterdir())
        except OSError:
            return ()
        for entry in entries:
            if not entry.name.isascii() or not entry.name.isdigit():
                continue
            outer_pid = int(entry.name)
            if outer_pid == self.stub_pid:
                continue
            try:
                if (
                    read_namespace_inode(outer_pid, "pid", proc_root=proc_root)
                    != self.pid_ns_inode
                ):
                    continue
            except (OSError, ValueError):
                continue
            try:
                in_ns[outer_pid] = _proc_exit_info(outer_pid, proc_root=proc_root)
            except (OSError, ValueError):
                return ()
        if not in_ns or any(
            state != "Z" or num_threads != 1
            for state, _ppid, num_threads, _start in in_ns.values()
        ):
            return ()
        outer_zombies = tuple(
            sorted(
                (pid, starttime)
                for pid, (_state, ppid, _threads, starttime) in in_ns.items()
                if ppid != self.stub_pid and ppid not in in_ns
            )
        )
        return outer_zombies if len(outer_zombies) == len(in_ns) else ()

    def verify_mount_ns(
        self, outer_pids: tuple[int, ...], *, proc_root: Path = Path("/proc")
    ) -> None:
        for pid in outer_pids:
            if (
                read_namespace_inode(pid, "mnt", proc_root=proc_root)
                != self.mnt_ns_inode
            ):
                raise SnapshotRestoreError(
                    "restored process did not join the restore mount namespace"
                )

    def verify_stable(
        self, mapped: dict[int, int], *, proc_root: Path = Path("/proc")
    ) -> None:
        if self._map_processes(proc_root=proc_root) != mapped:
            raise SnapshotRestoreError(
                "restored process tree changed during verification"
            )
        if pidfd_exited(self.stub_pidfd):
            raise SnapshotRestoreError(
                "restore PID namespace init exited during verification"
            )

    def arm(self) -> None:
        if pidfd_exited(self.stub_pidfd):
            raise SnapshotRestoreError(
                "restored PID namespace init exited before restore completed"
            )
        flags = getattr(socket, "MSG_NOSIGNAL", 0)
        try:
            if self._arm_conn.send(b"A", flags) != 1:
                raise OSError("short write")
        except (BrokenPipeError, ConnectionResetError) as error:
            raise SnapshotRestoreError(
                "restored PID namespace init exited before restore completed"
            ) from error
        except OSError as error:
            raise SnapshotRestoreError(
                f"failed to arm restored PID namespace init: {error}"
            ) from error

    def close_arm_channel(self) -> None:
        with suppress(OSError):
            self._arm_conn.close()

    def terminate(self, timeout_s: float) -> None:
        try:
            self.close_arm_channel()
            with suppress(ProcessLookupError):
                pidfd_send_signal(self.stub_pidfd, signal.SIGKILL)
            wait_pidfds_exit(
                (self.stub_handle,),
                timeout_s,
                incomplete_message="restored PID namespace cleanup is incomplete",
                pidns=self,
            )
        except SnapshotRestoreError:
            raise
        except Exception as error:
            raise SnapshotRestoreError(
                f"restored PID namespace cleanup is incomplete: {_error_detail(error)}"
            ) from error
        finally:
            self.close()

    def close(self) -> None:
        self.close_arm_channel()
        stub_pidfd, self.stub_pidfd = self.stub_pidfd, -1
        _close_fd(stub_pidfd)
