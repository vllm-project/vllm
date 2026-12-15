# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from vllm.snapshot.providers import (
    CriuCudaSnapshotProvider,
    SnapshotCaptureFatalError,
)
from vllm.snapshot.runtime import (
    _COMMON_CRIU_OPTIONS,
    LocalSnapshotTools,
    SnapshotRestoreError,
)


def _make_tools(tmp_path: Path) -> tuple[LocalSnapshotTools, Path, Path]:
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    (plugin_dir / "cuda_plugin.so").write_bytes(b"")
    shm_dir = tmp_path / "shm"
    shm_dir.mkdir()
    tools = LocalSnapshotTools()
    tools.criu = "/usr/bin/criu"
    tools.cuda_checkpoint = "/usr/bin/cuda-checkpoint"
    tools.plugin_dir = plugin_dir
    tools.shm_dir = shm_dir
    return tools, plugin_dir, shm_dir


def _spawn_session_leader() -> subprocess.Popen[str]:
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import time; print('ready', flush=True); time.sleep(60)",
        ],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert proc.stdout is not None and proc.stdout.readline().strip() == "ready"
    return proc


def test_criu_provider_capture_restore_link_remaps_and_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    tools, plugin_dir, shm_dir = _make_tools(tmp_path)
    provider = CriuCudaSnapshotProvider(tools=tools)
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(tools, "_tree_pids", lambda pid: (pid, pid + 1))
    monkeypatch.setattr(tools, "_tcp_records", lambda: ())
    monkeypatch.setattr(tools, "process_command", lambda _pid: ("VLLM::EngineCore",))

    # Preflight catches io_uring BEFORE touching CRIU or creating snapshot_dir.
    monkeypatch.setattr(tools, "_descriptor_inventory", lambda tree: (tree, {}))
    with pytest.raises(RuntimeError, match="io_uring"):
        provider.capture(1234, tmp_path / "blocked")
    assert not (tmp_path / "blocked").exists()

    # Clean preflight: capture moves /dev/shm/link_remap.* into snapshot_dir,
    # restore probes full tree PID occupancy, pins session root, stages remaps
    # back, and returns a caller-owned pidfd using symmetric _COMMON_CRIU_OPTIONS.
    monkeypatch.setattr(tools, "_descriptor_inventory", lambda tree: ((), {}))
    probed_pids: list[tuple[int, ...]] = []
    monkeypatch.setattr(
        tools, "probe_pids_free", lambda pids: probed_pids.append(tuple(pids))
    )
    r_fd, w_fd = os.pipe()
    os.close(w_fd)
    monkeypatch.setattr(tools, "pin_session_root", lambda pid, **_: os.dup(r_fd))
    commands: list[tuple[list[str], dict[str, str]]] = []
    orig_popen = subprocess.Popen

    class _FakeCriuProc:
        def __init__(self, cmd: list[str], env: dict[str, str]) -> None:
            commands.append((cmd, env))
            self.pid = 7777
            self.returncode = 0
            if "dump" in cmd:
                (shm_dir / "link_remap.42").write_bytes(b"remap-bytes")
            if "restore" in cmd:
                assert (shm_dir / "link_remap.42").read_bytes() == b"remap-bytes"
                pidfile = Path(cmd[cmd.index("--pidfile") + 1])
                pidfile.write_text("1234\n")

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            return ("", "")

    def _fake_popen(cmd: list[str], **kwargs: Any) -> Any:
        if tools.criu in cmd:
            assert kwargs.get("start_new_session") is True
            return _FakeCriuProc(cmd, kwargs["env"])
        return orig_popen(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", _fake_popen)
    snap_dir = tmp_path / "snap"
    try:
        cap = provider.capture(1234, snap_dir)
        assert cap.root_pid == 1234
        assert cap.root_cmdline == ("VLLM::EngineCore",)
        assert cap.process_tree == (1234, 1235)
        assert not (shm_dir / "link_remap.42").exists()
        assert (
            snap_dir / "link-remaps" / "link_remap.42"
        ).read_bytes() == b"remap-bytes"

        res, restored_pidfd = provider.restore(
            snap_dir,
            expected_root_pid=1234,
            expected_cmdline=cap.root_cmdline,
            expected_pids=cap.process_tree,
        )
        os.close(restored_pidfd)
        assert res.root_pid == 1234
        assert probed_pids == [(1234, 1235)]
        assert not list(snap_dir.glob("restore-work-*"))
    finally:
        os.close(r_fd)

    dump_cmd, dump_env = commands[0]
    restore_cmd, _ = commands[1]
    for cmd in (dump_cmd, restore_cmd):
        assert "-L" in cmd and str(plugin_dir) in cmd
        assert "-v4" not in cmd
        for opt in _COMMON_CRIU_OPTIONS:
            assert opt in cmd
    assert dump_env["VLLM_SNAPSHOT_IGNORED_FD_MAP"] == str(
        snap_dir / "ignored-nvidia-fds.tsv"
    )

    # Restore rejects an already-occupied PID before invoking CRIU.
    monkeypatch.undo()
    with pytest.raises(SnapshotRestoreError, match="already occupied"):
        provider.restore(snap_dir, expected_root_pid=os.getpid())


def test_criu_provider_real_pin_session_root_and_collision_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Real pin_session_root/kill_pinned_session never kill an unrelated
    session leader on PID collision or pre-CRIU restore_link_remaps failure."""
    tools, _, _ = _make_tools(tmp_path)
    provider = CriuCudaSnapshotProvider(tools=tools)
    snap_dir = tmp_path / "snap"
    (snap_dir / "images").mkdir(parents=True)

    bystander = _spawn_session_leader()
    victim = _spawn_session_leader()
    try:
        # 1. Pre-CRIU restore_link_remaps error must never pin or kill anything.
        monkeypatch.setattr(tools, "probe_pids_free", lambda _pids: None)
        monkeypatch.setattr(
            tools,
            "restore_link_remaps",
            lambda _d: (_ for _ in ()).throw(RuntimeError("bad remap")),
        )
        monkeypatch.setattr(tools, "criu_log_tail", lambda _p: "no log")
        with pytest.raises(RuntimeError, match="bad remap"):
            provider.restore(
                snap_dir,
                expected_root_pid=bystander.pid,
                expected_cmdline=tools.process_command(bystander.pid),
            )
        assert bystander.poll() is None

        # 2. Failed CRIU restore colliding with an unrelated session leader
        #    (wrong cmdline) must NOT kill the bystander.
        monkeypatch.setattr(tools, "restore_link_remaps", lambda _d: {})

        class _FailRestore:
            pid = 4444
            returncode = 1

            def __init__(self, *_: Any, **__: Any) -> None:
                pass

            def communicate(self, timeout: float | None = None) -> tuple[str, str]:
                return ("", "pid collision")

        monkeypatch.setattr(subprocess, "Popen", _FailRestore)
        with pytest.raises(RuntimeError, match="pid collision"):
            provider.restore(
                snap_dir,
                expected_root_pid=bystander.pid,
                expected_cmdline=("VLLM::EngineCore",),
            )
        assert bystander.poll() is None

        # 3. Real pin_session_root verifies matching session leader and
        #    kill_pinned_session terminates it cleanly.
        pinned_fd = tools.pin_session_root(
            victim.pid,
            expected_cmdline=tools.process_command(victim.pid),
            expected_uid=os.getuid(),
        )
        try:
            tools.kill_pinned_session(pinned_fd, victim.pid)
        finally:
            os.close(pinned_fd)
        victim.wait(timeout=5)
        assert victim.returncode is not None
    finally:
        for proc in (bystander, victim):
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def test_criu_provider_fail_closed_timeout_and_sticky_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    tools, _, shm_dir = _make_tools(tmp_path)
    provider = CriuCudaSnapshotProvider(tools=tools)
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    monkeypatch.setattr(tools, "_tree_pids", lambda pid: (pid,))
    monkeypatch.setattr(tools, "_descriptor_inventory", lambda tree: ((), {}))
    monkeypatch.setattr(tools, "_tcp_records", lambda: ())
    monkeypatch.setattr(tools, "process_command", lambda _pid: ("VLLM::EngineCore",))

    class _FailDumpPopen:
        def __init__(self, cmd: list[str], **_: Any) -> None:
            self.pid = 8888
            self.returncode = 1
            (shm_dir / "link_remap.99").write_bytes(b"leak")

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            return ("", "dump boom")

    monkeypatch.setattr(subprocess, "Popen", _FailDumpPopen)

    # Non-root _cuda_state uses sudo -n and fails closed when rc != 0.
    run_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        run_cmds.append(cmd)
        if "tail" in cmd:
            raise subprocess.CalledProcessError(1, cmd, "", "no such file")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="EPERM")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    with pytest.raises(SnapshotCaptureFatalError, match="CRIU log unavailable"):
        provider.capture(5678, tmp_path / "snap_fail")
    assert not (shm_dir / "link_remap.99").exists()
    assert any(
        cmd[:3] == ["sudo", "-n", "/usr/bin/cuda-checkpoint"] for cmd in run_cmds
    )

    # CRIU dump TimeoutExpired is unconditionally fatal (never resumes target).
    class _TimeoutDumpPopen:
        def __init__(self, cmd: list[str], **_: Any) -> None:
            self.pid = 8899
            self.returncode = None

        def poll(self) -> int | None:
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            self.returncode = -15
            return -15

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            raise subprocess.TimeoutExpired("criu", timeout or 1.0)

    monkeypatch.setattr(subprocess, "Popen", _TimeoutDumpPopen)
    with pytest.raises(SnapshotCaptureFatalError, match="timed out"):
        provider.capture(5678, tmp_path / "snap_timeout")

    # Non-root abort() during an active dump signals both sudo children (use_pty)
    # and sudo's process group, and stays sticky for any subsequent _run_criu.
    entered = threading.Event()
    release = threading.Event()
    kill_cmds: list[list[str]] = []

    def _fake_abort_run(cmd: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        if "kill" in cmd or "pkill" in cmd:
            kill_cmds.append(cmd)
            release.set()
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="running\n", stderr="")

    class _BlockingDumpPopen:
        def __init__(self, cmd: list[str], **_: Any) -> None:
            self.pid = 9001
            self.returncode: int | None = None

        def poll(self) -> int | None:
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            release.wait(timeout=timeout)
            self.returncode = -15
            return -15

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            entered.set()
            release.wait(timeout=5.0)
            self.returncode = -15
            return ("", "aborted")

    monkeypatch.setattr(subprocess, "run", _fake_abort_run)
    monkeypatch.setattr(subprocess, "Popen", _BlockingDumpPopen)
    err: list[BaseException] = []
    worker = threading.Thread(
        target=lambda: _run_capture_catching(
            provider, 5678, tmp_path / "snap_abort", err
        )
    )
    worker.start()
    assert entered.wait(timeout=5.0)
    provider.abort()
    worker.join(timeout=5.0)
    assert err
    assert kill_cmds == [
        ["sudo", "-n", "pkill", "-15", "-P", "9001"],
        ["sudo", "-n", "kill", "-15", "--", "-9001"],
    ]

    # Sticky abort prevents any later Popen or privileged subprocess calls.
    popen_called = False
    run_called = False

    def _forbid_popen(*_: Any, **__: Any) -> Any:
        nonlocal popen_called
        popen_called = True
        raise AssertionError("Popen should not be called after abort()")

    def _forbid_run(*_: Any, **__: Any) -> Any:
        nonlocal run_called
        run_called = True
        raise AssertionError("subprocess.run should not be called after abort()")

    monkeypatch.setattr(subprocess, "Popen", _forbid_popen)
    monkeypatch.setattr(subprocess, "run", _forbid_run)
    with pytest.raises(RuntimeError, match="aborted by shutdown"):
        provider.capture(5678, tmp_path / "snap_after_abort")
    assert not popen_called
    assert not run_called
    assert not (tmp_path / "snap_after_abort").exists()


def _run_capture_catching(
    provider: CriuCudaSnapshotProvider,
    pid: int,
    target: Path,
    sink: list[BaseException],
) -> None:
    try:
        provider.capture(pid, target)
    except BaseException as exc:
        sink.append(exc)


def test_criu_provider_pinned_restore_failure_cleanup_and_sudo_rm_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    tools, _, _ = _make_tools(tmp_path)
    provider = CriuCudaSnapshotProvider(tools=tools)
    monkeypatch.setattr(os, "geteuid", lambda: 1000)

    # cleanup_snapshot_dir falls back to sudo -n rm -rf on PermissionError.
    target = tmp_path / "root-owned"
    target.mkdir()
    rm_cmds: list[list[str]] = []
    monkeypatch.setattr(
        shutil, "rmtree", lambda _p: (_ for _ in ()).throw(PermissionError("denied"))
    )

    def _fake_rm(cmd: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        rm_cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_rm)
    provider.cleanup_snapshot_dir(target)
    assert rm_cmds == [["sudo", "-n", "rm", "-rf", "--", str(target)]]

    # Mismatched restored PID triggers pinned kill_pinned_session.
    snap_dir = tmp_path / "snap"
    (snap_dir / "images").mkdir(parents=True)
    killed_sessions: list[int] = []
    r_fd, w_fd = os.pipe()
    os.close(w_fd)
    monkeypatch.setattr(tools, "probe_pids_free", lambda _pids: None)
    monkeypatch.setattr(tools, "restore_link_remaps", lambda _d: {})
    monkeypatch.setattr(tools, "pin_session_root", lambda _pid, **_: os.dup(r_fd))
    monkeypatch.setattr(
        tools, "kill_pinned_session", lambda _fd, sid: killed_sessions.append(sid)
    )
    monkeypatch.setattr(tools, "read_restored_pid", lambda _p: 9999)
    monkeypatch.setattr(tools, "criu_log_tail", lambda _p: "restore tail")
    monkeypatch.setattr(
        CriuCudaSnapshotProvider, "cleanup_snapshot_dir", lambda *_: None
    )

    class _OkRestore:
        pid = 3333
        returncode = 0

        def __init__(self, *_: Any, **__: Any) -> None:
            pass

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            return ("", "")

    monkeypatch.setattr(subprocess, "Popen", _OkRestore)
    try:
        with pytest.raises(RuntimeError, match="does not match expected 2468"):
            provider.restore(snap_dir, expected_root_pid=2468)
        assert killed_sessions == [2468]

        # Post-restore work_dir cleanup OSError is non-fatal and returns pidfd.
        killed_sessions.clear()
        monkeypatch.setattr(tools, "read_restored_pid", lambda _p: 2468)
        monkeypatch.setattr(
            CriuCudaSnapshotProvider,
            "cleanup_snapshot_dir",
            lambda _s, _p: (_ for _ in ()).throw(OSError("busy")),
        )
        result, restored_pidfd = provider.restore(snap_dir, expected_root_pid=2468)
        os.close(restored_pidfd)
        assert result.root_pid == 2468
        assert killed_sessions == []
    finally:
        os.close(r_fd)
