# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PID and mount namespace helper for isolated portable restores.

Module-level imports stay within the Python standard library so this file can
also run directly under `python -I -S` as the private PID 1 init stub that
runs `criu restore --restore-detached` inside the new namespace.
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
import time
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
_CRIU_PID_WINDOW = 256
_PIDFD_POLL_MASK = select.POLLIN | select.POLLHUP | select.POLLERR
_STUB_EXIT_TIMEOUT_S = 10.0
HELPER_PATH = Path(__file__).resolve()


class PidnsError(RuntimeError):
    """PID namespace setup, verification, or teardown failed."""


def _is_digits(value: str) -> bool:
    return bool(value) and value.isascii() and value.isdigit()


def _close_fd(fd: int) -> None:
    if fd >= 0:
        with suppress(OSError):
            os.close(fd)


def _poll_pidfd(pidfd: int, timeout_ms: int) -> bool:
    poller = select.poll()
    poller.register(pidfd, _PIDFD_POLL_MASK)
    for _fd, event in poller.poll(timeout_ms):
        if event & (select.POLLERR | select.POLLNVAL):
            raise PidnsError("restore PID namespace pidfd poll failed")
        if event & (select.POLLIN | select.POLLHUP):
            return True
    return False


def read_namespace_inode(pid: int, kind: str) -> int:
    """Return the kernel inode for `/proc/<pid>/ns/<kind>`."""
    link = os.readlink(f"/proc/{pid}/ns/{kind}")
    prefix = f"{kind}:["
    if (
        not (link.startswith(prefix) and link.endswith("]"))
        or not _is_digits(raw := link[len(prefix) : -1])
        or (inode := int(raw)) <= 0
    ):
        raise ValueError(f"invalid {kind} namespace link for PID {pid}: {link!r}")
    return inode


def _read_proc_status(pid: int) -> tuple[tuple[int, ...], int]:
    """Read `(NSpid, euid)` from `/proc/<pid>/status`."""
    ns_pids: tuple[int, ...] | None = None
    euid: int | None = None
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        key, sep, rest = line.partition(":")
        if not sep:
            continue
        if key == "NSpid":
            parts = rest.split()
            if parts and all(_is_digits(p) for p in parts):
                parsed = tuple(int(p) for p in parts)
                if all(item > 0 for item in parsed):
                    ns_pids = parsed
                    continue
            raise ValueError("invalid NSpid line in proc status")
        if key == "Uid":
            parts = rest.split()
            if len(parts) >= 2 and _is_digits(parts[1]):
                euid = int(parts[1])
                continue
            raise ValueError("invalid Uid line in proc status")
    if ns_pids is None or euid is None:
        raise ValueError("proc status missing NSpid or Uid")
    return ns_pids, euid


def map_namespace_processes(stub_pid: int, pid_ns_inode: int) -> dict[int, int]:
    """Return `inner_pid -> outer_pid` for all non-init tasks in `pid_ns_inode`."""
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
            raise ValueError("restored process namespace depth mismatch")
        if ns_pids[1] in mapped:
            raise ValueError(f"duplicate inner PID in namespace: {ns_pids[1]}")
        mapped[ns_pids[1]] = outer_pid
    return mapped


def choose_namespace_pid(
    reserved_pids: Iterable[int],
    *,
    pid_max: int | None = None,
    pid_max_path: Path = Path("/proc/sys/kernel/pid_max"),
) -> int | None:
    """Pick an inner PID for CRIU avoiding `reserved_pids`, or `None`.

    Returns `None` when `[2, 2 + _CRIU_PID_WINDOW)` does not overlap any
    captured PID or thread TID, avoiding `/proc/sys/kernel/ns_last_pid` writes
    on typical host snapshots.
    """
    if pid_max is None:
        try:
            raw_max = pid_max_path.read_text().strip()
        except OSError as error:
            raise ValueError(f"could not read {pid_max_path}: {error}") from error
        if not _is_digits(raw_max):
            raise ValueError(f"invalid pid_max value: {raw_max!r}")
        pid_max = int(raw_max)
    if pid_max <= 2:
        raise ValueError(f"invalid pid_max: {pid_max}")
    reserved_set: set[int] = set()
    for pid in reserved_pids:
        if pid == 1:
            raise ValueError("captured PID 1 cannot be restored in a PID namespace")
        if pid <= 0 or pid >= pid_max:
            raise ValueError(
                f"captured PID {pid} is outside target pid_max ({pid_max})"
            )
        reserved_set.add(pid)
    if not reserved_set:
        return None
    reserved = sorted(reserved_set)
    if not any(2 <= pid < min(pid_max, 2 + _CRIU_PID_WINDOW) for pid in reserved):
        return None

    preferred = reserved[-1] + 64
    if preferred + _CRIU_PID_WINDOW <= pid_max:
        return preferred

    bounds = [1, *reserved, pid_max]
    best_prev, best_next = max(
        zip(bounds, bounds[1:]), key=lambda pair: pair[1] - pair[0] - 1
    )
    if best_next - best_prev - 1 >= 1:
        return None if best_prev == 1 else best_prev + 1
    raise ValueError("no free PID available in restore namespace")


def _validate_pidns_paths(*, privileged: bool) -> tuple[str, Path]:
    helper = HELPER_PATH
    if not helper.is_file():
        raise PidnsError(f"PID namespace helper is invalid: {helper}")
    try:
        if not sys.executable or not os.path.isabs(sys.executable):
            raise OSError(f"{sys.executable!r} is not an absolute path")
        python_bin = Path(sys.executable).resolve(strict=True)
        if not python_bin.is_file():
            raise OSError(f"{python_bin} is not a regular file")
    except OSError as error:
        raise PidnsError(f"Python executable is invalid: {error}") from error
    if privileged:
        from vllm.snapshot.manifest import (
            SnapshotSecurityError,
            _require_trusted_path_chain,
        )

        for path, what in (
            (helper, "PID namespace helper"),
            (python_bin, "Python executable"),
            (Path(os.__file__).resolve().parent, "Python standard library"),
        ):
            try:
                _require_trusted_path_chain(path, what=what)
            except SnapshotSecurityError as error:
                raise PidnsError(str(error)) from error
    return str(python_bin), helper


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
        env_assignments: list[str],
        privileged: list[str],
        ns_last_pid: int | None,
        timeout_s: float,
    ) -> PortablePidns:
        """Create a private PID+mount namespace and run `criu_command` inside it."""
        python_bin, helper = _validate_pidns_paths(privileged=bool(privileged))
        if not criu_command or not os.path.isabs(criu_command[0]):
            raise PidnsError("in-namespace CRIU command must use an absolute path")
        base_tmp = "/tmp" if os.access("/tmp", os.W_OK | os.X_OK) else None
        sock_dir = sock_path = None
        server = arm_conn = None
        proc: subprocess.Popen[str] | None = None
        session: PortablePidns | None = None
        owned_stub = False
        try:
            sock_dir = tempfile.mkdtemp(prefix="vllm-pidns-", dir=base_tmp)
            sock_path = os.path.join(sock_dir, "arm.sock")
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server.bind(sock_path)
            os.chmod(sock_path, 0o600)
            server.listen(1)
            cmd = [
                *privileged,
                "env",
                *env_assignments,
                python_bin,
                "-I",
                "-S",
                str(helper),
                "restore",
                str(os.geteuid()),
                str(os.getegid()),
                sock_path,
                str(ns_last_pid or 0),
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
            try:
                stub_pid, pid_ino = map(int, stdout_text.strip().split())
                if min(stub_pid, pid_ino) <= 0:
                    raise ValueError
            except ValueError as error:
                raise PidnsError(
                    f"invalid restore PID namespace init output: {stdout_text!r}"
                ) from error

            if hasattr(socket, "SO_PEERCRED"):
                peer_pid, peer_uid, _ = struct.unpack(
                    "iII",
                    arm_conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12),
                )
                if peer_pid != stub_pid or peer_uid not in (0, os.geteuid()):
                    raise PidnsError("restore PID namespace arm peer mismatch")

            stub_pidfd = os.pidfd_open(stub_pid, 0)  # type: ignore[attr-defined]
            session = cls(stub_pid, stub_pidfd, pid_ino, arm_conn)
            arm_conn = None

            if (
                read_namespace_inode(stub_pid, "pid") != pid_ino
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
            if server is not None:
                # Closing the listening socket fires POLLHUP on PID 1's queued
                # arm_sock so PID 1 exits and lets the outer stub finish its
                # synchronous waitpid() barrier before fallback proc.kill().
                with suppress(OSError):
                    server.close()
                server = None
            if proc is not None and proc.poll() is None:
                try:
                    proc.communicate(timeout=min(_STUB_EXIT_TIMEOUT_S, timeout_s))
                except (OSError, subprocess.SubprocessError):
                    with suppress(OSError):
                        proc.kill()
                    with suppress(OSError, subprocess.SubprocessError):
                        proc.wait(timeout=min(2.0, timeout_s))
            if not isinstance(error, Exception) or isinstance(
                error,
                (
                    PidnsError,
                    subprocess.CalledProcessError,
                    subprocess.TimeoutExpired,
                ),
            ):
                raise
            raise PidnsError(f"could not pin restore PID namespace: {error}") from error
        finally:
            if proc is not None:
                for stream in (proc.stdout, proc.stderr):
                    if stream is not None:
                        with suppress(OSError):
                            stream.close()
            if server is not None:
                with suppress(OSError):
                    server.close()
            if sock_path is not None:
                with suppress(OSError):
                    os.unlink(sock_path)
            if sock_dir is not None:
                with suppress(OSError):
                    os.rmdir(sock_dir)

    def resolve_tree(
        self,
        process_tree: tuple[int, ...],
        cuda_holders: tuple[int, ...],
    ) -> tuple[tuple[int, ...], tuple[int, ...], dict[int, int]]:
        if _poll_pidfd(self.stub_pidfd, 0):
            raise PidnsError("restore PID namespace init exited during verification")
        try:
            mapped = map_namespace_processes(self.stub_pid, self.pid_ns_inode)
        except ValueError as error:
            raise PidnsError(str(error)) from error
        if set(mapped) != set(process_tree):
            children = Path(f"/proc/{self.stub_pid}/task/{self.stub_pid}/children")
            with suppress(OSError):
                for raw in children.read_text().split():
                    if not _is_digits(raw):
                        continue
                    try:
                        read_namespace_inode(int(raw), "pid")
                    except PermissionError as error:
                        raise PidnsError(
                            "restored process UID does not match the restore controller"
                        ) from error
                    except (OSError, ValueError):
                        continue
            raise PidnsError(
                "restored PID namespace does not match the captured process tree"
            )
        return (
            tuple(mapped[inner] for inner in process_tree),
            tuple(mapped[inner] for inner in cuda_holders),
            mapped,
        )

    def verify_stable(self, mapped: dict[int, int]) -> None:
        try:
            current = map_namespace_processes(self.stub_pid, self.pid_ns_inode)
        except ValueError as error:
            raise PidnsError(str(error)) from error
        if current != mapped or _poll_pidfd(self.stub_pidfd, 0):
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

    def wait_exit(self, timeout_s: float) -> None:
        if _poll_pidfd(self.stub_pidfd, 0):
            return
        deadline = time.monotonic() + timeout_s
        while (remaining := deadline - time.monotonic()) > 0:
            if _poll_pidfd(self.stub_pidfd, max(1, int(remaining * 1000))):
                return
        raise PidnsError("restored PID namespace init did not exit")

    def terminate(self, timeout_s: float) -> None:
        try:
            self.close_arm_channel()
            with suppress(ProcessLookupError):
                signal.pidfd_send_signal(  # type: ignore[attr-defined]
                    self.stub_pidfd, signal.SIGKILL, None, 0
                )
            self.wait_exit(timeout_s)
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


def _libc() -> ctypes.CDLL:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.unshare.argtypes, libc.unshare.restype = [ctypes.c_int], ctypes.c_int
    libc.mount.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_ulong,
        ctypes.c_void_p,
    ]
    libc.mount.restype = ctypes.c_int
    libc.prctl.argtypes = [ctypes.c_int, *(ctypes.c_ulong,) * 4]
    libc.prctl.restype = ctypes.c_int
    return libc


def _check_syscall(result: int, action: str) -> None:
    if result != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"{action}: {os.strerror(err)}")


def _run_pid1_restore(
    libc: ctypes.CDLL,
    write_fd: int,
    target_uid: int,
    target_gid: int,
    arm_socket_path: str,
    target_pid: int,
    criu_command: list[str],
) -> NoReturn:
    arm_sock: socket.socket | None = None
    criu_pidfd = -1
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
        pid_ino = os.stat("/proc/self/ns/pid").st_ino

        # Connect before launching CRIU so a controller timeout or crash tears
        # down the entire namespace (including root CRIU) immediately.
        arm_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        arm_sock.connect(arm_socket_path)
        arm_sock.setblocking(False)
        arm_fd = arm_sock.fileno()

        if target_pid > 0:
            payload = f"{target_pid - 1}\n".encode()
            last_pid_fd = os.open("/proc/sys/kernel/ns_last_pid", os.O_WRONLY)
            try:
                if os.write(last_pid_fd, payload) != len(payload):
                    raise OSError("short write to ns_last_pid")
            finally:
                os.close(last_pid_fd)

        # Phase 0: run CRIU inside the new namespace while watching arm_sock.
        # Redirect CRIU stdout to stderr so outer stdout carries only the
        # handshake line.
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGCHLD})
        criu_proc = subprocess.Popen(
            criu_command, stdin=subprocess.DEVNULL, stdout=2, stderr=2
        )
        criu_pidfd = os.pidfd_open(criu_proc.pid, 0)  # type: ignore[attr-defined]
        p0 = select.poll()
        p0.register(criu_pidfd, _PIDFD_POLL_MASK)
        p0.register(arm_fd, _PIDFD_POLL_MASK)
        while True:
            events = dict(p0.poll())
            if arm_fd in events:
                os._exit(1)
            if criu_pidfd in events:
                break
        _close_fd(criu_pidfd)
        criu_pidfd = -1
        criu_rc = criu_proc.wait()
        if criu_rc != 0:
            exit_code = 128 + (-criu_rc) if criu_rc < 0 else criu_rc
            os.write(write_fd, f"CRIU {exit_code}".encode())
            os.close(write_fd)
            write_fd = -1
            os._exit(1)

        # CRIU detached the restored root onto inner PID 1. Release cwd and
        # stdio pipes, drop privileges, and notify the outer launcher.
        os.chdir("/")
        devnull = os.open(os.devnull, os.O_RDWR)
        try:
            for fd in (0, 1, 2):
                os.dup2(devnull, fd)
        finally:
            if devnull > 2:
                os.close(devnull)

        if os.geteuid() == 0 and (target_uid != 0 or target_gid != 0):
            os.setgroups([])
            os.setresgid(target_gid, target_gid, target_gid)
            os.setresuid(target_uid, target_uid, target_uid)
        _check_syscall(
            libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), "prctl(PR_SET_NO_NEW_PRIVS)"
        )
        if target_uid != 0:
            # Dropping credentials resets dumpable to 0, hiding /proc/<pid>/ns/*.
            _check_syscall(
                libc.prctl(_PR_SET_DUMPABLE, 1, 0, 0, 0), "prctl(PR_SET_DUMPABLE)"
            )

        os.write(write_fd, f"OK {pid_ino}".encode())
        os.close(write_fd)
        write_fd = -1
    except BaseException as error:
        _close_fd(criu_pidfd)
        if arm_sock is not None:
            with suppress(OSError):
                arm_sock.close()
        if write_fd >= 0:
            with suppress(OSError):
                os.write(write_fd, f"ERR {error}".encode())
            _close_fd(write_fd)
        os._exit(1)

    # Phase 1: block for b"A" from controller; disconnect tears down namespace.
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


def _run_restore_stub(
    target_uid: int,
    target_gid: int,
    arm_socket_path: str,
    target_pid: int,
    criu_command: list[str],
) -> int:
    if (
        target_uid < 0
        or target_gid < 0
        or not os.path.isabs(arm_socket_path)
        or (target_pid != 0 and not 2 <= target_pid <= _MAX_PID)
        or not criu_command
        or not os.path.isabs(criu_command[0])
    ):
        sys.stderr.write("invalid restore PID namespace arguments\n")
        return 2

    libc = _libc()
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
        published = reaped = False
        try:
            with os.fdopen(read_fd, "rb") as pipe:
                read_fd = -1
                msg = pipe.read(4096).decode(errors="replace")
            if msg.startswith("OK "):
                sys.stdout.write(f"{child_pid} {msg[3:]}\n")
                sys.stdout.flush()
                published = True
                return 0
            status: int | None = None
            with suppress(ChildProcessError):
                _, status = os.waitpid(child_pid, 0)
            reaped = True
            if msg.startswith("CRIU "):
                sys.stdout.write("CRIU\n")
                sys.stdout.flush()
                try:
                    code = int(msg[5:].strip())
                except ValueError:
                    code = 1
                return code if 1 <= code <= 255 else 1
            detail = (msg[4:] if msg.startswith("ERR ") else msg).strip()
            if not detail and status is not None:
                detail = f"init exit {os.waitstatus_to_exitcode(status)}"
            sys.stderr.write(f"PID namespace restore failed: {detail}\n")
            return 1
        finally:
            _close_fd(read_fd)
            if not published and not reaped:
                with suppress(OSError):
                    os.kill(child_pid, signal.SIGKILL)
                with suppress(ChildProcessError, OSError):
                    os.waitpid(child_pid, 0)

    os.close(read_fd)
    _run_pid1_restore(
        libc,
        write_fd,
        target_uid,
        target_gid,
        arm_socket_path,
        target_pid,
        criu_command,
    )


def _main(argv: list[str]) -> int:
    if len(argv) >= 7 and argv[0] == "restore" and argv[5] == "--":
        try:
            uid, gid, target_pid = int(argv[1]), int(argv[2]), int(argv[4])
        except ValueError:
            pass
        else:
            return _run_restore_stub(uid, gid, argv[3], target_pid, argv[6:])
    sys.stderr.write(
        "usage: pidns.py restore <uid> <gid> <arm_socket_path> "
        "<target_pid> -- <cmd...>\n"
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
