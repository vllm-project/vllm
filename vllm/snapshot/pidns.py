# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PID and mount namespace helper for isolated snapshot restores.

This module uses the Python standard library only so it can be executed
directly under `python -I -S` as a minimal privileged launcher for a
private PID 1 init stub and namespace-descriptor exec wrapper.
"""

from __future__ import annotations

import ctypes
import os
import select
import signal
import socket
import sys
import time
from contextlib import suppress
from pathlib import Path
from typing import NoReturn

_CLONE_NEWNS = 0x00020000
_CLONE_NEWPID = 0x20000000
_MS_NOSUID = 2
_MS_NODEV = 4
_MS_NOEXEC = 8
_MS_REC = 0x4000
_MS_SLAVE = 0x80000
_PR_SET_DUMPABLE = 4
_PR_SET_NO_NEW_PRIVS = 38
_MAX_PID = 2**31 - 1
_MAX_INIT_REPLY_BYTES = 4096
_PIDFD_POLL_MASK = select.POLLIN | select.POLLHUP | select.POLLERR
HELPER_PATH = Path(__file__).resolve()


def _is_ascii_digits(value: str) -> bool:
    return bool(value) and value.isascii() and value.isdigit()


def _close_fd(fd: int) -> None:
    if fd >= 0:
        with suppress(OSError):
            os.close(fd)


def init_command(
    python_executable: str, helper: Path, uid: int, gid: int, arm_socket: str
) -> list[str]:
    return [
        python_executable,
        "-I",
        "-S",
        str(helper),
        "init",
        str(uid),
        str(gid),
        arm_socket,
    ]


def exec_with_nsfd_command(
    python_executable: str,
    helper: Path,
    stub_pid: int,
    pid_ns_inode: int,
    mnt_ns_inode: int,
    external_key: str,
    command: list[str],
) -> list[str]:
    return [
        python_executable,
        "-I",
        "-S",
        str(helper),
        "exec-with-nsfd",
        str(stub_pid),
        str(pid_ns_inode),
        str(mnt_ns_inode),
        external_key,
        "--",
        *command,
    ]


def read_namespace_inode(
    pid: int, kind: str, *, proc_root: Path = Path("/proc")
) -> int:
    """Return the kernel inode for `/proc/<pid>/ns/<kind>`."""
    link = os.readlink(proc_root / str(pid) / "ns" / kind)
    prefix = f"{kind}:["
    if not (link.startswith(prefix) and link.endswith("]")) or not _is_ascii_digits(
        raw := link[len(prefix) : -1]
    ):
        raise ValueError(f"invalid {kind} namespace link for PID {pid}: {link!r}")
    inode = int(raw)
    if inode <= 0:
        raise ValueError(f"invalid {kind} namespace inode for PID {pid}: {inode}")
    return inode


def parse_ns_pids(status_text: str) -> tuple[int, ...]:
    """Parse `NSpid` from `/proc/<pid>/status`."""
    for line in status_text.splitlines():
        key, sep, rest = line.partition(":")
        if not sep or key != "NSpid":
            continue
        parts = rest.split()
        if not parts or not all(_is_ascii_digits(p) for p in parts):
            raise ValueError("invalid NSpid line in proc status")
        parsed = tuple(int(p) for p in parts)
        if any(item <= 0 for item in parsed):
            raise ValueError("invalid NSpid line in proc status")
        return parsed
    raise ValueError("proc status missing NSpid")


def read_ns_pids(pid: int, *, proc_root: Path = Path("/proc")) -> tuple[int, ...]:
    """Read and parse `NSpid` from `/proc/<pid>/status`."""
    return parse_ns_pids((proc_root / str(pid) / "status").read_text())


def map_namespace_processes(
    stub_pid: int, pid_ns_inode: int, *, proc_root: Path = Path("/proc")
) -> dict[int, int]:
    """Return `inner_pid -> outer_pid` for all non-init tasks in `pid_ns_inode`."""
    mapped: dict[int, int] = {}
    for entry in proc_root.iterdir():
        if not _is_ascii_digits(entry.name):
            continue
        outer_pid = int(entry.name)
        if outer_pid == stub_pid:
            continue
        try:
            if (
                read_namespace_inode(outer_pid, "pid", proc_root=proc_root)
                != pid_ns_inode
            ):
                continue
            ns_pids = read_ns_pids(outer_pid, proc_root=proc_root)
        except OSError:
            continue
        if len(ns_pids) != 2 or ns_pids[0] != outer_pid:
            raise ValueError(
                "restored process namespace depth does not match the restore "
                "PID namespace"
            )
        inner_pid = ns_pids[1]
        if inner_pid in mapped:
            raise ValueError(
                f"duplicate inner PID in restore PID namespace: {inner_pid}"
            )
        mapped[inner_pid] = outer_pid
    return mapped


def _libc() -> ctypes.CDLL:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.unshare.argtypes = [ctypes.c_int]
    libc.unshare.restype = ctypes.c_int
    libc.mount.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_ulong,
        ctypes.c_void_p,
    ]
    libc.mount.restype = ctypes.c_int
    libc.prctl.argtypes = [
        ctypes.c_int,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
    ]
    libc.prctl.restype = ctypes.c_int
    return libc


def _check_syscall(result: int, action: str) -> None:
    if result != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"{action}: {os.strerror(err)}")


def _ensure_stdio_fds() -> None:
    """Ensure FDs 0, 1, and 2 are occupied so helper descriptors stay >= 3."""
    while True:
        fd = os.open(os.devnull, os.O_RDWR)
        if fd >= 3:
            os.close(fd)
            return
        os.set_inheritable(fd, True)


def _pidfd_ready(poller: select.poll, pidfd: int) -> bool:
    poller.register(pidfd, _PIDFD_POLL_MASK)
    try:
        return bool(poller.poll(0))
    finally:
        with suppress(KeyError, OSError):
            poller.unregister(pidfd)


def _reap_all() -> None:
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
            if pid <= 0:
                break
        except ChildProcessError:
            break


def _drain_fd(fd: int) -> None:
    with suppress(OSError):
        while os.read(fd, 4096):
            pass


def _install_sigchld_pipe() -> int:
    sig_read, sig_write = os.pipe()
    os.set_blocking(sig_read, False)
    os.set_blocking(sig_write, False)
    signal.set_wakeup_fd(sig_write, warn_on_full_buffer=False)
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    signal.signal(signal.SIGCHLD, lambda _s, _f: None)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGCHLD})
    return sig_read


def _bootstrap_init_stub(
    libc: ctypes.CDLL,
    write_fd: int,
    target_uid: int,
    target_gid: int,
    arm_socket_path: str,
) -> tuple[socket.socket, int]:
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
        pid_ns_inode = os.stat("/proc/self/ns/pid").st_ino
        mnt_ns_inode = os.stat("/proc/self/ns/mnt").st_ino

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
            # Lowering credentials resets dumpable to 0, making
            # `/proc/<stub_pid>/ns/*` root-owned and unreadable by the caller.
            _check_syscall(
                libc.prctl(_PR_SET_DUMPABLE, 1, 0, 0, 0), "prctl(PR_SET_DUMPABLE)"
            )
        if not (
            os.getresuid() == (target_uid, target_uid, target_uid)
            and os.getresgid() == (target_gid, target_gid, target_gid)
        ):
            raise RuntimeError("failed to drop PID namespace init privileges")

        arm_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        arm_sock.connect(arm_socket_path)
        arm_sock.setblocking(False)
        sig_read = _install_sigchld_pipe()

        os.write(write_fd, f"OK {pid_ns_inode} {mnt_ns_inode}".encode())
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
    return arm_sock, sig_read


def _wait_for_arm(arm_sock: socket.socket, sig_read: int) -> None:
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
            _drain_fd(sig_read)
            if any(fd == arm_fd for fd, _ in events):
                try:
                    data = arm_sock.recv(1)
                except BlockingIOError:
                    continue
                except OSError:
                    os._exit(1)
                if data == b"A":
                    return
                os._exit(1)
    finally:
        arm_sock.close()


def _scan_namespace_tasks(
    check_poller: select.poll,
) -> tuple[list[int], set[int], bool, bool]:
    watched: list[int] = []
    exiting: set[int] = set()
    saw_vanished = False
    unreadable_live = False
    try:
        for entry in os.listdir("/proc"):
            if not _is_ascii_digits(entry) or entry == "1":
                continue
            pid = int(entry)
            try:
                pidfd = os.pidfd_open(pid, 0)
            except ProcessLookupError:
                saw_vanished = True
                continue
            except OSError:
                if os.path.exists(f"/proc/{entry}"):
                    unreadable_live = True
                else:
                    saw_vanished = True
                continue
            watched.append(pidfd)
            if _pidfd_ready(check_poller, pidfd):
                _close_fd(watched.pop())
                exiting.add(pid)
    except BaseException:
        for pidfd in watched:
            _close_fd(pidfd)
        raise
    return watched, exiting, saw_vanished, unreadable_live


def _watch_armed_tasks(sig_read: int) -> NoReturn:
    check_poller = select.poll()
    prev_exiting: set[int] = set()
    while True:
        watched: list[int] = []
        try:
            _reap_all()
            watched, exiting, saw_vanished, unreadable_live = _scan_namespace_tasks(
                check_poller
            )
            if not watched and not unreadable_live:
                if not saw_vanished and (not exiting or exiting <= prev_exiting):
                    _reap_all()
                    os._exit(0)
                # A task exiting mid-scan may have forked just before exiting;
                # confirm with another scan before exiting.
                _reap_all()
                prev_exiting = exiting
                time.sleep(0.01)
                continue
            prev_exiting = set()
            poller = select.poll()
            poller.register(sig_read, select.POLLIN)
            for pidfd in watched:
                poller.register(pidfd, _PIDFD_POLL_MASK)
            poller.poll(200 if unreadable_live else None)
            _drain_fd(sig_read)
        except OSError:
            time.sleep(0.2)
        finally:
            for pidfd in watched:
                _close_fd(pidfd)


def _run_init_stub(target_uid: int, target_gid: int, arm_socket_path: str) -> int:
    if (
        target_uid < 0
        or target_gid < 0
        or not arm_socket_path
        or not os.path.isabs(arm_socket_path)
    ):
        sys.stderr.write("invalid target uid, gid, or arm socket path\n")
        return 2

    libc = _libc()
    read_fd = write_fd = -1
    try:
        _ensure_stdio_fds()
        # Keep child_pid unreaped until waitpid() even if SIGCHLD was ignored.
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)
        _check_syscall(libc.unshare(_CLONE_NEWPID | _CLONE_NEWNS), "unshare(pid|mnt)")
        read_fd, write_fd = os.pipe()
        child_pid = os.fork()
    except BaseException as error:
        for fd in (read_fd, write_fd):
            _close_fd(fd)
        sys.stderr.write(f"PID namespace setup failed: {error}\n")
        return 1

    if child_pid > 0:
        published = False
        try:
            _close_fd(write_fd)
            write_fd = -1
            with os.fdopen(read_fd, "rb") as pipe:
                read_fd = -1
                message = pipe.read(_MAX_INIT_REPLY_BYTES).decode(errors="replace")
            if not message.startswith("OK "):
                detail = message[4:] if message.startswith("ERR ") else message
                sys.stderr.write(f"PID namespace init failed: {detail}\n")
                return 1
            sys.stdout.write(f"{child_pid} {message[3:]}\n")
            sys.stdout.flush()
            published = True
            return 0
        finally:
            for fd in (write_fd, read_fd):
                _close_fd(fd)
            if not published:
                with suppress(OSError):
                    os.kill(child_pid, signal.SIGKILL)
                with suppress(ChildProcessError, OSError):
                    os.waitpid(child_pid, 0)

    os.close(read_fd)
    arm_sock, sig_read = _bootstrap_init_stub(
        libc, write_fd, target_uid, target_gid, arm_socket_path
    )
    _wait_for_arm(arm_sock, sig_read)
    _watch_armed_tasks(sig_read)


def _exec_with_nsfd(
    stub_pid: int,
    expected_pid_ns_inode: int,
    expected_mnt_ns_inode: int,
    external_key: str,
    command: list[str],
) -> int:
    if (
        not 1 <= stub_pid <= _MAX_PID
        or expected_pid_ns_inode <= 0
        or expected_mnt_ns_inode <= 0
        or not external_key
    ):
        sys.stderr.write("invalid namespace launcher arguments\n")
        return 2
    if not command or not os.path.isabs(command[0]):
        sys.stderr.write("launcher command must be an absolute path\n")
        return 2

    pid_fd = mnt_fd = -1
    try:
        _ensure_stdio_fds()
        pid_fd = os.open(f"/proc/{stub_pid}/ns/pid", os.O_RDONLY)
        if os.fstat(pid_fd).st_ino != expected_pid_ns_inode:
            raise RuntimeError("restore PID namespace inode changed before exec")
        mnt_fd = os.open(f"/proc/{stub_pid}/ns/mnt", os.O_RDONLY)
        if os.fstat(mnt_fd).st_ino != expected_mnt_ns_inode:
            raise RuntimeError("restore mount namespace inode changed before exec")
        _close_fd(mnt_fd)
        mnt_fd = -1

        os.set_inheritable(pid_fd, True)
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
        signal.signal(signal.SIGXFSZ, signal.SIG_DFL)
        os.execv(
            command[0],
            [
                *command,
                "--inherit-fd",
                f"fd[{pid_fd}]:{external_key}",
                "--join-ns",
                f"mnt:/proc/{stub_pid}/ns/mnt",
            ],
        )
    except BaseException as error:
        _close_fd(mnt_fd)
        _close_fd(pid_fd)
        sys.stderr.write(f"failed to exec command with namespace fd: {error}\n")
        return 1


def _main(argv: list[str]) -> int:
    if len(argv) == 4 and argv[0] == "init":
        with suppress(ValueError):
            return _run_init_stub(int(argv[1]), int(argv[2]), argv[3])
    elif len(argv) >= 7 and argv[0] == "exec-with-nsfd" and argv[5] == "--":
        with suppress(ValueError):
            return _exec_with_nsfd(
                int(argv[1]), int(argv[2]), int(argv[3]), argv[4], argv[6:]
            )
    sys.stderr.write(
        "usage: pidns.py init <uid> <gid> <arm_socket> | "
        "exec-with-nsfd <stub_pid> <pid_ino> <mnt_ino> <key> -- <cmd...>\n"
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
