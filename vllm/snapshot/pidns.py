# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PID and mount namespace helper for isolated portable restores.

Top-level imports stay within the standard library so this file also runs
directly under `python -I -S` as the private PID 1 init stub.
"""

from __future__ import annotations

import ctypes
import os
import select
import signal
import socket
import struct
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

_CLONE_NEWNS, _CLONE_NEWPID = 0x00020000, 0x20000000
_MS_NOSUID, _MS_NODEV, _MS_NOEXEC = 2, 4, 8
_MS_REC, _MS_SLAVE = 0x4000, 0x80000
_PR_SET_DUMPABLE, _PR_SET_NO_NEW_PRIVS = 4, 38
_MAX_PID = 2**31 - 1
_POLL_EXIT = select.POLLIN | select.POLLHUP | select.POLLERR
_STUB_EXIT_TIMEOUT_S = 10.0
HELPER_PATH = Path(__file__).resolve()


class PidnsError(RuntimeError):
    """PID namespace setup, verification, or teardown failed."""


def _is_digits(value: str) -> bool:
    return value.isascii() and value.isdigit()


def _close_fd(fd: int) -> None:
    if fd >= 0:
        with suppress(OSError):
            os.close(fd)


def _poll_pidfd(pidfd: int, timeout_ms: int) -> bool:
    poller = select.poll()
    poller.register(pidfd, _POLL_EXIT)
    for _fd, event in poller.poll(timeout_ms):
        if event & (select.POLLERR | select.POLLNVAL):
            raise PidnsError("restore PID namespace pidfd poll failed")
        if event & (select.POLLIN | select.POLLHUP):
            return True
    return False


def read_namespace_inode(pid: int, kind: str) -> int:
    return os.stat(f"/proc/{pid}/ns/{kind}").st_ino


def _read_proc_status(pid: int) -> tuple[tuple[int, ...], int]:
    ns_pids: tuple[int, ...] | None = None
    euid: int | None = None
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("NSpid:"):
            parts = line.split()[1:]
            if not parts or not all(_is_digits(p) and int(p) > 0 for p in parts):
                raise PidnsError("invalid NSpid line in proc status")
            ns_pids = tuple(int(p) for p in parts)
        elif line.startswith("Uid:"):
            parts = line.split()[1:]
            if len(parts) < 2 or not _is_digits(parts[1]):
                raise PidnsError("invalid Uid line in proc status")
            euid = int(parts[1])
    if ns_pids is None or euid is None:
        raise PidnsError("proc status missing NSpid or Uid")
    return ns_pids, euid


def map_namespace_processes(stub_pid: int, pid_ns_inode: int) -> dict[int, int]:
    expected_uid = os.geteuid()
    mapped: dict[int, int] = {}
    for name in os.listdir("/proc"):
        if not _is_digits(name) or (outer_pid := int(name)) == stub_pid:
            continue
        try:
            if read_namespace_inode(outer_pid, "pid") != pid_ns_inode:
                continue
            ns_pids, euid = _read_proc_status(outer_pid)
        except OSError:
            continue
        if euid != expected_uid:
            raise PidnsError(
                "restored process UID does not match the restore controller"
            )
        if len(ns_pids) != 2 or ns_pids[0] != outer_pid:
            raise PidnsError("restored process namespace depth mismatch")
        if ns_pids[1] in mapped:
            raise PidnsError(f"duplicate inner PID in namespace: {ns_pids[1]}")
        mapped[ns_pids[1]] = outer_pid
    return mapped


def choose_namespace_pid(
    reserved_pids: Iterable[int], *, pid_max: int | None = None
) -> int:
    """Pick an inner starting PID for CRIU above `reserved_pids`, or largest gap."""
    if pid_max is None:
        raw_max = Path("/proc/sys/kernel/pid_max").read_text().strip()
        if not _is_digits(raw_max):
            raise ValueError(f"invalid pid_max value: {raw_max!r}")
        pid_max = int(raw_max)
    if pid_max <= 2:
        raise ValueError(f"invalid pid_max: {pid_max}")
    reserved = sorted(set(reserved_pids))
    for pid in reserved:
        if pid == 1:
            raise ValueError("captured PID 1 cannot be restored in a PID namespace")
        if pid <= 0 or pid >= pid_max:
            raise ValueError(
                f"captured PID {pid} is outside target pid_max ({pid_max})"
            )
    if not reserved:
        return 2
    if (preferred := reserved[-1] + 64) + 256 <= pid_max:
        return preferred
    bounds = [1, *reserved, pid_max]
    best_prev, best_next = max(
        zip(bounds, bounds[1:]), key=lambda pair: pair[1] - pair[0] - 1
    )
    if best_next - best_prev > 1:
        return best_prev + 1
    raise ValueError("no free PID available in restore namespace")


@dataclass(slots=True)
class PortablePidns:
    """Pinned private PID and mount namespace session for one portable restore."""

    stub_pid: int
    stub_pidfd: int
    pid_ns_inode: int
    _arm_conn: socket.socket

    @classmethod
    def restore(
        cls,
        criu_command: list[str],
        *,
        env_args: list[str],
        privileged: list[str],
        ns_last_pid: int,
        timeout_s: float,
    ) -> PortablePidns:
        if not criu_command or not os.path.isabs(criu_command[0]):
            raise PidnsError("in-namespace CRIU command must use an absolute path")
        python_bin = str(Path(sys.executable).resolve(strict=True))
        base_tmp = "/tmp" if os.access("/tmp", os.W_OK | os.X_OK) else None
        arm_conn: socket.socket | None = None
        proc: subprocess.Popen[str] | None = None
        session: PortablePidns | None = None
        owned_stub = False
        with (
            tempfile.TemporaryDirectory(prefix="vllm-pidns-", dir=base_tmp) as sock_dir,
            socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server,
        ):
            try:
                sock_path = os.path.join(sock_dir, "arm.sock")
                server.bind(sock_path)
                os.chmod(sock_path, 0o600)
                server.listen(1)
                cmd = [
                    *privileged,
                    "env",
                    *env_args,
                    python_bin,
                    "-I",
                    "-S",
                    str(HELPER_PATH),
                    "restore",
                    str(os.geteuid()),
                    str(os.getegid()),
                    sock_path,
                    str(ns_last_pid),
                    "--",
                    *criu_command,
                ]
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    errors="replace",
                )
                stdout_text, stderr_text = proc.communicate(timeout=timeout_s)
                if proc.returncode != 0:
                    if stdout_text.strip() == "CRIU":
                        raise subprocess.CalledProcessError(
                            proc.returncode, cmd, output="", stderr=stderr_text
                        )
                    detail = stderr_text.strip()[-8192:] or f"exit {proc.returncode}"
                    raise PidnsError(f"failed to restore in PID namespace: {detail}")

                server.setblocking(False)
                try:
                    arm_conn, _ = server.accept()
                except BlockingIOError as error:
                    raise PidnsError(
                        "restore PID namespace init did not connect"
                    ) from error
                so_peercred = getattr(socket, "SO_PEERCRED", None)
                if so_peercred is None:
                    raise PidnsError(
                        "SO_PEERCRED is required for PID namespace restore"
                    )
                stub_pid, peer_uid, _ = struct.unpack(
                    "iII", arm_conn.getsockopt(socket.SOL_SOCKET, so_peercred, 12)
                )
                if stub_pid <= 0 or peer_uid not in (0, os.geteuid()):
                    raise PidnsError("restore PID namespace arm peer mismatch")

                stub_pidfd = os.pidfd_open(stub_pid, 0)  # type: ignore[attr-defined]
                pid_ino = read_namespace_inode(stub_pid, "pid")
                session = cls(stub_pid, stub_pidfd, pid_ino, arm_conn)
                arm_conn = None
                if (
                    pid_ino == read_namespace_inode(os.getpid(), "pid")
                    or _read_proc_status(stub_pid)[0] != (stub_pid, 1)
                    or _poll_pidfd(stub_pidfd, 0)
                ):
                    raise PidnsError("restore PID namespace init verification failed")
                owned_stub = True
                if read_namespace_inode(stub_pid, "mnt") == read_namespace_inode(
                    os.getpid(), "mnt"
                ):
                    raise PidnsError("restore mount namespace verification failed")
                return session
            except BaseException as error:
                if session is not None and owned_stub:
                    with suppress(Exception):
                        session.terminate(min(timeout_s, _STUB_EXIT_TIMEOUT_S))
                elif session is not None:
                    session.close()
                elif arm_conn is not None:
                    with suppress(OSError):
                        arm_conn.close()
                # Close listener first so PID 1 sees POLLHUP and tears down CRIU.
                with suppress(OSError):
                    server.close()
                if proc is not None:
                    if proc.poll() is None:
                        try:
                            proc.communicate(
                                timeout=min(_STUB_EXIT_TIMEOUT_S, timeout_s)
                            )
                        except (OSError, subprocess.SubprocessError):
                            with suppress(OSError):
                                proc.kill()
                            with suppress(OSError, subprocess.SubprocessError):
                                proc.wait(timeout=min(2.0, timeout_s))
                    for stream in (proc.stdout, proc.stderr):
                        if stream is not None:
                            with suppress(OSError):
                                stream.close()
                if isinstance(error, Exception) and not isinstance(
                    error,
                    (
                        PidnsError,
                        subprocess.CalledProcessError,
                        subprocess.TimeoutExpired,
                    ),
                ):
                    raise PidnsError(
                        f"could not pin restore PID namespace: {error}"
                    ) from error
                raise

    def resolve_tree(
        self, process_tree: tuple[int, ...], cuda_holders: tuple[int, ...]
    ) -> tuple[tuple[int, ...], tuple[int, ...], dict[int, int]]:
        if _poll_pidfd(self.stub_pidfd, 0):
            raise PidnsError("restore PID namespace init exited during verification")
        mapped = map_namespace_processes(self.stub_pid, self.pid_ns_inode)
        if set(mapped) != set(process_tree):
            raise PidnsError(
                "restored PID namespace does not match the captured process tree"
            )
        return (
            tuple(mapped[p] for p in process_tree),
            tuple(mapped[p] for p in cuda_holders),
            mapped,
        )

    def verify_stable(self, mapped: dict[int, int]) -> None:
        if (
            _poll_pidfd(self.stub_pidfd, 0)
            or map_namespace_processes(self.stub_pid, self.pid_ns_inode) != mapped
        ):
            raise PidnsError("restored process tree changed during verification")

    def arm(self) -> None:
        if _poll_pidfd(self.stub_pidfd, 0):
            raise PidnsError("restored PID namespace init exited before completion")
        try:
            if self._arm_conn.send(b"A", getattr(socket, "MSG_NOSIGNAL", 0)) != 1:
                raise OSError("short write")
        except OSError as error:
            raise PidnsError(
                f"failed to arm restored PID namespace init: {error}"
            ) from error

    def close_arm_channel(self) -> None:
        with suppress(OSError):
            self._arm_conn.close()

    def terminate(self, timeout_s: float) -> None:
        try:
            self.close_arm_channel()
            with suppress(ProcessLookupError):
                signal.pidfd_send_signal(  # type: ignore[attr-defined]
                    self.stub_pidfd, signal.SIGKILL, None, 0
                )
            if not _poll_pidfd(self.stub_pidfd, max(1, int(timeout_s * 1000))):
                raise PidnsError("restored PID namespace init did not exit")
        except PidnsError:
            raise
        except Exception as error:
            raise PidnsError(
                f"restored PID namespace cleanup is incomplete: {error}"
            ) from error
        finally:
            self.close()

    def close(self) -> None:
        self.close_arm_channel()
        stub_pidfd, self.stub_pidfd = self.stub_pidfd, -1
        _close_fd(stub_pidfd)


def _check_syscall(result: int, action: str) -> None:
    if result != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"{action}: {os.strerror(err)}")


def _run_pid1(
    libc: ctypes.CDLL,
    write_fd: int,
    uid: int,
    gid: int,
    arm_socket_path: str,
    target_pid: int,
    criu_command: list[str],
) -> NoReturn:
    arm_sock: socket.socket | None = None
    criu_pidfd = -1

    def reply(payload: bytes) -> None:
        nonlocal write_fd
        if write_fd >= 0:
            with suppress(OSError):
                os.write(write_fd, payload)
            _close_fd(write_fd)
            write_fd = -1

    try:
        os.setsid()
        _check_syscall(
            libc.mount(None, b"/", None, _MS_REC | _MS_SLAVE, None),
            "mount(MS_SLAVE /)",
        )
        _check_syscall(
            libc.mount(
                b"proc", b"/proc", b"proc", _MS_NOSUID | _MS_NOEXEC | _MS_NODEV, None
            ),
            "mount(proc /proc)",
        )
        # Connect before CRIU so controller timeout/crash tears down the namespace.
        arm_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        arm_sock.connect(arm_socket_path)
        arm_sock.setblocking(False)
        arm_fd = arm_sock.fileno()
        if target_pid > 2:
            Path("/proc/sys/kernel/ns_last_pid").write_text(f"{target_pid - 1}\n")

        # Phase 0: run CRIU inside the new namespace while watching arm_sock.
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGCHLD})
        criu_proc = subprocess.Popen(
            criu_command, stdin=subprocess.DEVNULL, stdout=2, stderr=2
        )
        criu_pidfd = os.pidfd_open(criu_proc.pid, 0)  # type: ignore[attr-defined]
        p0 = select.poll()
        p0.register(criu_pidfd, _POLL_EXIT)
        p0.register(arm_fd, _POLL_EXIT)
        while True:
            events = dict(p0.poll())
            if arm_fd in events:
                os._exit(1)
            if criu_pidfd in events:
                break
        _close_fd(criu_pidfd)
        criu_pidfd = -1
        if criu_rc := criu_proc.wait():
            reply(f"CRIU {128 - criu_rc if criu_rc < 0 else criu_rc}".encode())
            os._exit(1)

        # Release cwd/stdio, drop privileges, and notify the outer launcher.
        os.chdir("/")
        devnull = os.open(os.devnull, os.O_RDWR)
        try:
            for fd in (0, 1, 2):
                os.dup2(devnull, fd)
        finally:
            if devnull > 2:
                os.close(devnull)
        if os.geteuid() == 0 and (uid != 0 or gid != 0):
            os.setgroups([])
            os.setresgid(gid, gid, gid)
            os.setresuid(uid, uid, uid)
        _check_syscall(
            libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), "prctl(PR_SET_NO_NEW_PRIVS)"
        )
        if uid != 0:
            _check_syscall(
                libc.prctl(_PR_SET_DUMPABLE, 1, 0, 0, 0), "prctl(PR_SET_DUMPABLE)"
            )
        reply(b"OK")
    except BaseException as error:
        _close_fd(criu_pidfd)
        if arm_sock is not None:
            with suppress(OSError):
                arm_sock.close()
        reply(f"ERR {error}".encode())
        os._exit(1)

    # Phase 1: wait for b"A" from controller; disconnect tears down namespace.
    arm_sock.setblocking(True)
    try:
        if arm_sock.recv(1) != b"A":
            os._exit(1)
    except OSError:
        os._exit(1)
    finally:
        arm_sock.close()

    # Phase 2: armed; reap descendants until none remain, then exit.
    while True:
        try:
            os.waitpid(-1, 0)
        except ChildProcessError:
            os._exit(0)


def _main(argv: list[str]) -> int:
    try:
        if len(argv) < 7 or argv[0] != "restore" or argv[5] != "--":
            raise ValueError
        uid, gid, target_pid = int(argv[1]), int(argv[2]), int(argv[4])
        arm_socket_path, criu_command = argv[3], argv[6:]
        if (
            uid < 0
            or gid < 0
            or not os.path.isabs(arm_socket_path)
            or not 2 <= target_pid <= _MAX_PID
            or not criu_command
            or not os.path.isabs(criu_command[0])
        ):
            raise ValueError
    except ValueError:
        sys.stderr.write("invalid restore PID namespace arguments\n")
        return 2

    libc = ctypes.CDLL(None, use_errno=True)
    libc.unshare.argtypes = [ctypes.c_int]
    libc.mount.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_ulong,
        ctypes.c_void_p,
    ]
    libc.prctl.argtypes = [ctypes.c_int, *(ctypes.c_ulong,) * 4]
    read_fd = write_fd = -1
    try:
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)
        _check_syscall(libc.unshare(_CLONE_NEWPID | _CLONE_NEWNS), "unshare(pid|mnt)")
        read_fd, write_fd = os.pipe()
        child_pid = os.fork()
    except BaseException as error:
        _close_fd(read_fd)
        _close_fd(write_fd)
        sys.stderr.write(f"PID namespace setup failed: {error}\n")
        return 1

    if child_pid > 0:
        os.close(write_fd)
        try:
            with os.fdopen(read_fd, "rb") as pipe:
                read_fd = -1
                msg = pipe.read(4096).decode(errors="replace").strip()
            if msg == "OK":
                return 0
            status = 0
            with suppress(ChildProcessError):
                _, status = os.waitpid(child_pid, 0)
            if msg.startswith("CRIU "):
                sys.stdout.write("CRIU\n")
                sys.stdout.flush()
                code = int(msg[5:]) if _is_digits(msg[5:]) else 1
                return code if 1 <= code <= 255 else 1
            detail = (
                msg.removeprefix("ERR ")
                or f"init exit {os.waitstatus_to_exitcode(status)}"
            )
            sys.stderr.write(f"PID namespace restore failed: {detail}\n")
            return 1
        except BaseException:
            with suppress(OSError):
                os.kill(child_pid, signal.SIGKILL)
            with suppress(ChildProcessError, OSError):
                os.waitpid(child_pid, 0)
            raise
        finally:
            _close_fd(read_fd)

    os.close(read_fd)
    _run_pid1(libc, write_fd, uid, gid, arm_socket_path, target_pid, criu_command)


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
