# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""External PID and mount namespace helper for isolated portable restores.

Module-level imports stay within the Python standard library so this file can
also run directly under `python -I -S` as the private PID 1 init stub.
"""

from __future__ import annotations

import ctypes
import fcntl
import os
import select
import shlex
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

_CLONE_NEWNS, _CLONE_NEWPID = 0x00020000, 0x20000000
_MS_NOSUID, _MS_NODEV, _MS_NOEXEC = 2, 4, 8
_MS_REC, _MS_SLAVE = 0x4000, 0x80000
_PR_SET_DUMPABLE, _PR_SET_NO_NEW_PRIVS = 4, 38
_EXTERNAL_PIDNS_KEY = "vllm_pidns"
_PIDFD_POLL_MASK = select.POLLIN | select.POLLHUP | select.POLLERR
_STUB_EXIT_TIMEOUT_S = 10.0
# Runs under `sudo -n` (which closes fds >= 3). On Linux `dash`/`bash`/`ash`,
# `exec 3<"$1"` keeps fd 3 inheritable across `exec -- "$@"`.
_SUDO_NSFD_SCRIPT = (
    'exec 3<"$1" && '
    '[ "$(PATH="/usr/bin:/bin${PATH:+:$PATH}" readlink /proc/self/fd/3)" = "$2" ] '
    '|| { echo "restore PID namespace inode mismatch" >&2; exit 1; }; '
    'shift 2 && exec "$@"'
)
HELPER_PATH = Path(__file__).resolve()


class PidnsError(RuntimeError):
    """External PID namespace setup, verification, or teardown failed."""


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


def read_ns_pids(pid: int) -> tuple[int, ...]:
    """Read and parse `NSpid` from `/proc/<pid>/status`."""
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        key, sep, rest = line.partition(":")
        if sep and key == "NSpid":
            parts = rest.split()
            if parts and all(_is_digits(p) for p in parts):
                parsed = tuple(int(p) for p in parts)
                if all(item > 0 for item in parsed):
                    return parsed
            raise ValueError("invalid NSpid line in proc status")
    raise ValueError("proc status missing NSpid")


def map_namespace_processes(stub_pid: int, pid_ns_inode: int) -> dict[int, int]:
    """Return `inner_pid -> outer_pid` for all non-init tasks in `pid_ns_inode`."""
    mapped: dict[int, int] = {}
    for name in os.listdir("/proc"):
        if not _is_digits(name) or (outer_pid := int(name)) == stub_pid:
            continue
        try:
            if read_namespace_inode(outer_pid, "pid") != pid_ns_inode:
                continue
            ns_pids = read_ns_pids(outer_pid)
        except OSError:
            continue
        if len(ns_pids) != 2 or ns_pids[0] != outer_pid:
            raise ValueError("restored process namespace depth mismatch")
        if ns_pids[1] in mapped:
            raise ValueError(f"duplicate inner PID in namespace: {ns_pids[1]}")
        mapped[ns_pids[1]] = outer_pid
    return mapped


def portable_dump_args(process_tree: tuple[int, ...]) -> tuple[str, ...]:
    """Return CRIU `--external` arguments for an isolated portable dump."""
    if not process_tree:
        raise PidnsError("snapshot process tree cannot be empty")
    if 1 in process_tree:
        raise PidnsError(
            "snapshot process tree containing PID 1 cannot use a portable PID namespace"
        )
    try:
        inodes = {read_namespace_inode(pid, "pid") for pid in process_tree}
    except (OSError, ValueError) as error:
        raise PidnsError(f"could not read target PID namespace: {error}") from error
    if len(inodes) != 1:
        raise PidnsError("snapshot process tree spans multiple PID namespaces")
    return ("--external", f"pid[{next(iter(inodes))}]:{_EXTERNAL_PIDNS_KEY}")


def verify_criu_external_pidns(
    run: Callable[..., subprocess.CompletedProcess[str]],
    criu: str,
    privileged: list[str],
    timeout_s: float,
) -> None:
    """Verify CRIU resets `pid_for_children` after external PID ns fork (#3310)."""
    sleep_bin = shutil.which("sleep")
    if sleep_bin is None:
        raise PidnsError("sleep binary not found for CRIU #3310 preflight probe")
    outer_ino = read_namespace_inode(os.getpid(), "pid")
    expected_ns = f"pid:[{outer_ino}]"
    base_tmp = "/tmp" if os.access("/tmp", os.W_OK | os.X_OK) else None
    probe_dir = Path(tempfile.mkdtemp(prefix="vllm-criu-probe-", dir=base_tmp))
    dummy: subprocess.Popen[bytes] | None = None
    pidns: PortablePidns | None = None
    pid_fd = -1
    try:
        images = probe_dir / "images"
        images.mkdir(mode=0o700)
        out_file = probe_dir / "post_restore_ns"
        out_file.touch(mode=0o600)
        script = probe_dir / "check.sh"
        fd = os.open(
            script,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            0o700,
        )
        with os.fdopen(fd, "w") as handle:
            handle.write(
                "#!/bin/sh\n"
                '[ "$CRTOOLS_SCRIPT_ACTION" = "post-restore" ] || exit 0\n'
                'ns=$(PATH="/usr/bin:/bin${PATH:+:$PATH}" '
                "readlink /proc/self/ns/pid) || exit 1\n"
                f'printf "%s\\n" "$ns" > {shlex.quote(str(out_file))}\n'
                f'[ "$ns" = {shlex.quote(expected_ns)} ]\n'
            )

        dummy = subprocess.Popen(
            [sleep_bin, "60"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        probe_timeout = min(30.0, timeout_s)
        run(
            [
                *privileged,
                criu,
                "dump",
                "--tree",
                str(dummy.pid),
                "--images-dir",
                str(images),
                "--work-dir",
                str(probe_dir),
                "--log-file",
                "dump.log",
                "--shell-job",
                "--external",
                f"pid[{outer_ino}]:{_EXTERNAL_PIDNS_KEY}",
            ],
            timeout=probe_timeout,
        )
        dummy.wait(timeout=5)
        dummy = None

        pidns = PortablePidns.start(run, privileged, timeout_s)
        restore_cmd = [
            criu,
            "restore",
            "--images-dir",
            str(images),
            "--work-dir",
            str(probe_dir),
            "--log-file",
            "restore.log",
            "--shell-job",
            "--restore-detached",
            "--action-script",
            str(script),
        ]
        try:
            if privileged:
                run(
                    [*privileged, *pidns.sudo_criu_command(restore_cmd)],
                    timeout=probe_timeout,
                )
            else:
                pid_fd = pidns.open_pid_ns_fd()
                restore_cmd.extend(pidns.criu_restore_args(pid_fd))
                run(restore_cmd, timeout=probe_timeout, pass_fds=(pid_fd,))
        except subprocess.CalledProcessError as error:
            observed = out_file.read_text(errors="replace").strip()
            if observed and observed != expected_ns:
                raise PidnsError(
                    "installed CRIU does not include checkpoint-restore/criu#3310 "
                    "(post-restore hooks ran in the child PID namespace); upgrade "
                    "CRIU or omit --isolate-pid-namespace"
                ) from error
            detail = (error.stderr or error.stdout or str(error)).strip()[-1024:]
            raise PidnsError(
                f"CRIU external PID namespace preflight failed: {detail}"
            ) from error

        active_pidns, pidns = pidns, None
        active_pidns.terminate(min(timeout_s, _STUB_EXIT_TIMEOUT_S))
        if out_file.read_text(errors="replace").strip() != expected_ns:
            raise PidnsError(
                "installed CRIU does not include checkpoint-restore/criu#3310 "
                "(post-restore hook did not run in the outer PID namespace); "
                "upgrade CRIU or omit --isolate-pid-namespace"
            )
    except PidnsError:
        raise
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as error:
        stderr = getattr(error, "stderr", "") or ""
        detail = (
            stderr.decode(errors="replace") if isinstance(stderr, bytes) else stderr
        ).strip()[-1024:]
        raise PidnsError(
            f"CRIU external PID namespace preflight failed: {detail or error}"
        ) from error
    finally:
        _close_fd(pid_fd)
        if dummy is not None:
            with suppress(OSError):
                dummy.kill()
            with suppress(OSError, subprocess.SubprocessError):
                dummy.wait(timeout=5)
        if pidns is not None:
            with suppress(Exception):
                pidns.terminate(min(timeout_s, _STUB_EXIT_TIMEOUT_S))
        shutil.rmtree(probe_dir, ignore_errors=True)


def _validate_pidns_paths(*, privileged: bool) -> tuple[str, Path]:
    helper = HELPER_PATH
    if not helper.is_file():
        raise PidnsError(f"PID namespace helper is invalid: {helper}")
    try:
        if not sys.executable or not os.path.isabs(sys.executable):
            raise OSError(f"{sys.executable!r} is not an absolute path")
        python_bin = Path(sys.executable).resolve(strict=True)
        if not stat.S_ISREG(python_bin.lstat().st_mode):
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
    """Pinned external PID and mount namespace session for one restore."""

    stub_pid: int
    stub_pidfd: int
    pid_ns_inode: int
    mnt_ns_inode: int
    _arm_conn: socket.socket

    @classmethod
    def start(
        cls,
        run: Callable[..., subprocess.CompletedProcess[str]],
        privileged: list[str],
        timeout_s: float,
    ) -> PortablePidns:
        python_bin, helper = _validate_pidns_paths(privileged=bool(privileged))
        base_tmp = "/tmp" if os.access("/tmp", os.W_OK | os.X_OK) else None
        sock_dir = sock_path = None
        server = arm_conn = None
        session: PortablePidns | None = None
        owned_stub = False
        try:
            sock_dir = tempfile.mkdtemp(prefix="vllm-pidns-", dir=base_tmp)
            sock_path = os.path.join(sock_dir, "arm.sock")
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server.bind(sock_path)
            os.chmod(sock_path, 0o600)
            server.listen(1)
            init_cmd = [
                python_bin,
                "-I",
                "-S",
                str(helper),
                "init",
                str(os.geteuid()),
                str(os.getegid()),
                sock_path,
            ]
            try:
                result = run([*privileged, *init_cmd], timeout=min(30.0, timeout_s))
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                raw = getattr(error, "stderr", "") or ""
                tail = (
                    raw.decode(errors="replace") if isinstance(raw, bytes) else raw
                )[-8192:].strip()
                raise PidnsError(
                    f"failed to create restore PID namespace: {error}"
                    + (f": {tail}" if tail else "")
                ) from error
            try:
                stub_pid, pid_ino, mnt_ino = map(int, result.stdout.strip().split())
                if min(stub_pid, pid_ino, mnt_ino) <= 0:
                    raise ValueError
            except ValueError as error:
                raise PidnsError(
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
                    raise PidnsError("restore PID namespace arm peer mismatch")

            opener = getattr(os, "pidfd_open", None)
            if not callable(opener):
                raise PidnsError("snapshot requires Linux pidfd support")
            stub_pidfd = opener(stub_pid)
            session = cls(stub_pid, stub_pidfd, pid_ino, mnt_ino, arm_conn)
            arm_conn = None

            if (
                read_namespace_inode(stub_pid, "pid") != pid_ino
                or read_ns_pids(stub_pid) != (stub_pid, 1)
                or _poll_pidfd(stub_pidfd, 0)
            ):
                raise PidnsError("restore PID namespace init verification failed")
            owned_stub = True
            if (
                mnt_ino == read_namespace_inode(os.getpid(), "mnt")
                or read_namespace_inode(stub_pid, "mnt") != mnt_ino
            ):
                raise PidnsError("restore mount namespace verification failed")
            return session
        except BaseException as error:
            cleanup_err: Exception | None = None
            if session is not None and owned_stub:
                try:
                    session.terminate(min(timeout_s, _STUB_EXIT_TIMEOUT_S))
                except Exception as exc:
                    cleanup_err = exc
            elif session is not None:
                session.close()
            elif arm_conn is not None:
                with suppress(OSError):
                    arm_conn.close()
            if not isinstance(error, Exception):
                raise
            if cleanup_err is not None:
                raise PidnsError(
                    f"{error}; stub cleanup failed: {cleanup_err}"
                ) from error
            if isinstance(error, PidnsError):
                raise
            raise PidnsError(f"could not pin restore PID namespace: {error}") from error
        finally:
            with suppress(OSError):
                if server is not None:
                    server.close()
            with suppress(OSError):
                if sock_path is not None:
                    os.unlink(sock_path)
            with suppress(OSError):
                if sock_dir is not None:
                    os.rmdir(sock_dir)

    def open_pid_ns_fd(self) -> int:
        """Open and verify the PID namespace fd for direct root `pass_fds`."""
        if _poll_pidfd(self.stub_pidfd, 0):
            raise PidnsError("restore PID namespace init exited before CRIU")
        pid_fd = -1
        try:
            raw_fd = os.open(f"/proc/{self.stub_pid}/ns/pid", os.O_RDONLY)
            if raw_fd < 3:
                try:
                    pid_fd = fcntl.fcntl(raw_fd, fcntl.F_DUPFD_CLOEXEC, 3)
                finally:
                    _close_fd(raw_fd)
            else:
                pid_fd = raw_fd
            if (
                os.fstat(pid_fd).st_ino != self.pid_ns_inode
                or read_namespace_inode(self.stub_pid, "mnt") != self.mnt_ns_inode
            ):
                raise PidnsError("restore namespace inode changed before CRIU")
        except PidnsError:
            _close_fd(pid_fd)
            raise
        except (OSError, ValueError) as error:
            _close_fd(pid_fd)
            raise PidnsError(
                f"could not open restore PID namespace fd: {error}"
            ) from error
        except BaseException:
            _close_fd(pid_fd)
            raise
        return pid_fd

    def criu_restore_args(self, pid_fd: int) -> list[str]:
        return [
            "--inherit-fd",
            f"fd[{pid_fd}]:{_EXTERNAL_PIDNS_KEY}",
            "--join-ns",
            f"mnt:/proc/{self.stub_pid}/ns/mnt",
        ]

    def sudo_criu_command(self, criu_command: list[str]) -> list[str]:
        """Open the PID ns fd after `sudo -n` (which closes fds >= 3)."""
        if _poll_pidfd(self.stub_pidfd, 0):
            raise PidnsError("restore PID namespace init exited before CRIU")
        try:
            mnt_ino = read_namespace_inode(self.stub_pid, "mnt")
        except (OSError, ValueError) as error:
            raise PidnsError(
                f"could not verify restore mount namespace: {error}"
            ) from error
        if mnt_ino != self.mnt_ns_inode:
            raise PidnsError("restore mount namespace inode changed before CRIU")
        return [
            "/bin/sh",
            "-c",
            _SUDO_NSFD_SCRIPT,
            "_",
            f"/proc/{self.stub_pid}/ns/pid",
            f"pid:[{self.pid_ns_inode}]",
            *criu_command,
            *self.criu_restore_args(3),
        ]

    def resolve_tree(
        self,
        work_dir: Path,
        process_tree: tuple[int, ...],
        cuda_holders: tuple[int, ...],
        *,
        read_restored_pid: Callable[[Path], int],
    ) -> tuple[tuple[int, ...], tuple[int, ...], dict[int, int]]:
        if _poll_pidfd(self.stub_pidfd, 0):
            raise PidnsError("restore PID namespace init exited during verification")
        try:
            mapped = map_namespace_processes(self.stub_pid, self.pid_ns_inode)
        except ValueError as error:
            raise PidnsError(str(error)) from error
        if set(mapped) != set(process_tree):
            outer_root: int | None = None
            with suppress(Exception):
                outer_root = read_restored_pid(work_dir / "restored.pid")
            if outer_root is not None:
                try:
                    read_namespace_inode(outer_root, "pid")
                except PermissionError as error:
                    raise PidnsError(
                        "restored process UID does not match the restore controller"
                    ) from error
                except (OSError, ValueError):
                    pass
            raise PidnsError(
                "restored PID namespace does not match the captured process tree"
            )
        return (
            tuple(mapped[inner] for inner in process_tree),
            tuple(mapped[inner] for inner in cuda_holders),
            mapped,
        )

    def verify_mount_ns(self, outer_pids: tuple[int, ...]) -> None:
        if any(
            read_namespace_inode(pid, "mnt") != self.mnt_ns_inode for pid in outer_pids
        ):
            raise PidnsError(
                "restored process did not join the restore mount namespace"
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
        raise PidnsError(
            "restored PID namespace init did not exit "
            "(ensure outer PID 1 reaps zombies, e.g. --init or --pid=host)"
        )

    def terminate(self, timeout_s: float) -> None:
        try:
            self.close_arm_channel()
            sender = getattr(signal, "pidfd_send_signal", None)
            if not callable(sender):
                raise PidnsError("snapshot requires Linux pidfd support")
            with suppress(ProcessLookupError):
                sender(self.stub_pidfd, signal.SIGKILL, None, 0)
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


def _reap_all() -> None:
    while True:
        try:
            if os.waitpid(-1, os.WNOHANG)[0] <= 0:
                break
        except ChildProcessError:
            break


def _run_pid1_loop(
    libc: ctypes.CDLL,
    write_fd: int,
    target_uid: int,
    target_gid: int,
    arm_socket_path: str,
) -> NoReturn:
    arm_sock: socket.socket | None = None
    try:
        os.setsid()
        os.chdir("/")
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
        mnt_ino = os.stat("/proc/self/ns/mnt").st_ino

        devnull = os.open(os.devnull, os.O_RDWR)
        try:
            for fd in (0, 1, 2):
                os.dup2(devnull, fd)
        finally:
            if devnull > 2:
                os.close(devnull)

        # Root target intentionally keeps capabilities; only non-root drops credentials.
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
        if os.getresuid() != (target_uid,) * 3 or os.getresgid() != (target_gid,) * 3:
            raise RuntimeError("failed to drop PID namespace init privileges")

        arm_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        arm_sock.connect(arm_socket_path)
        arm_sock.setblocking(False)

        sig_read, sig_write = os.pipe()
        os.set_blocking(sig_read, False)
        os.set_blocking(sig_write, False)
        signal.set_wakeup_fd(sig_write, warn_on_full_buffer=False)
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        signal.signal(signal.SIGCHLD, lambda _s, _f: None)
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGCHLD})

        os.write(write_fd, f"OK {pid_ino} {mnt_ino}".encode())
        os.close(write_fd)
        write_fd = -1
    except BaseException as error:
        if arm_sock is not None:
            with suppress(OSError):
                arm_sock.close()
        if write_fd >= 0:
            with suppress(OSError):
                os.write(write_fd, f"ERR {error}".encode())
            _close_fd(write_fd)
        os._exit(1)

    def drain_sigchld() -> None:
        with suppress(OSError):
            while os.read(sig_read, 4096):
                pass

    # Phase 1: wait for b"A" from controller; disconnect tears down namespace.
    arm_fd = arm_sock.fileno()
    poller = select.poll()
    poller.register(arm_fd, _PIDFD_POLL_MASK)
    poller.register(sig_read, select.POLLIN)
    try:
        while True:
            _reap_all()
            try:
                events = poller.poll()
            except OSError:
                time.sleep(0.2)
                continue
            drain_sigchld()
            if any(fd == arm_fd for fd, _ in events):
                try:
                    data = arm_sock.recv(1)
                except BlockingIOError:
                    continue
                except OSError:
                    os._exit(1)
                if data == b"A":
                    break
                os._exit(1)
    finally:
        arm_sock.close()

    # Phase 2: armed; watch tasks in /proc via pidfd and exit once none remain.
    check = select.poll()
    empty_scans = 0
    while True:
        watched: list[int] = []
        saw_vanished = False
        unreadable = False
        try:
            _reap_all()
            for entry in os.listdir("/proc"):
                if not _is_digits(entry) or entry == "1":
                    continue
                try:
                    fd = os.pidfd_open(int(entry), 0)
                except ProcessLookupError:
                    saw_vanished = True
                    continue
                except OSError:
                    if os.path.exists(f"/proc/{entry}"):
                        unreadable = True
                    else:
                        saw_vanished = True
                    continue
                watched.append(fd)
                check.register(fd, _PIDFD_POLL_MASK)
                try:
                    ready = bool(check.poll(0))
                finally:
                    with suppress(KeyError, OSError):
                        check.unregister(fd)
                if ready:
                    _close_fd(watched.pop())
            if not watched and not unreadable:
                if saw_vanished:
                    empty_scans = 0
                    time.sleep(0.02)
                    continue
                empty_scans += 1
                if empty_scans >= 2:
                    _reap_all()
                    os._exit(0)
                time.sleep(0.02)
                continue
            empty_scans = 0
            watch_poller = select.poll()
            watch_poller.register(sig_read, select.POLLIN)
            for fd in watched:
                watch_poller.register(fd, _PIDFD_POLL_MASK)
            watch_poller.poll(200 if unreadable else None)
            drain_sigchld()
        except OSError:
            time.sleep(0.2)
        finally:
            for fd in watched:
                _close_fd(fd)


def _run_init_stub(target_uid: int, target_gid: int, arm_socket_path: str) -> int:
    if target_uid < 0 or target_gid < 0 or not os.path.isabs(arm_socket_path):
        sys.stderr.write("invalid target uid, gid, or arm socket path\n")
        return 2

    libc = _libc()
    read_fd = write_fd = -1
    try:
        while (fd := os.open(os.devnull, os.O_RDWR)) < 3:
            os.set_inheritable(fd, True)
        os.close(fd)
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
        published = False
        try:
            _close_fd(write_fd)
            write_fd = -1
            with os.fdopen(read_fd, "rb") as pipe:
                read_fd = -1
                message = pipe.read(4096).decode(errors="replace")
            if not message.startswith("OK "):
                sys.stderr.write(
                    f"PID namespace init failed: {message.removeprefix('ERR ')}\n"
                )
                return 1
            sys.stdout.write(f"{child_pid} {message[3:]}\n")
            sys.stdout.flush()
            published = True
            return 0
        finally:
            _close_fd(write_fd)
            _close_fd(read_fd)
            if not published:
                with suppress(OSError):
                    os.kill(child_pid, signal.SIGKILL)
                with suppress(ChildProcessError, OSError):
                    os.waitpid(child_pid, 0)

    os.close(read_fd)
    _run_pid1_loop(libc, write_fd, target_uid, target_gid, arm_socket_path)


def _main(argv: list[str]) -> int:
    if len(argv) == 4 and argv[0] == "init":
        with suppress(ValueError):
            return _run_init_stub(int(argv[1]), int(argv[2]), argv[3])
    sys.stderr.write("usage: pidns.py init <uid> <gid> <arm_socket>\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
