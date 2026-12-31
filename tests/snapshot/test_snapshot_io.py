# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import contextlib
import json
import multiprocessing
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import msgspec
import pytest
import zmq
import zmq.asyncio

from vllm.config import ModelConfig, ParallelConfig, VllmConfig
from vllm.utils.network_utils import make_zmq_socket
from vllm.v1.engine import EngineCoreOutputs, EngineCoreRequestType, UtilityOutput
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.engine.core_client import _process_utility_output
from vllm.v1.engine.snapshot_io import (
    EngineSnapshotIO,
    SnapshotProcessHandoff,
    _AdoptedProcess,
    block_snapshot_signal,
    wait_for_attach,
)
from vllm.v1.engine.utils import EngineZmqAddresses


class _StubProcManager:
    def __init__(self, procs: list[Any]) -> None:
        self.processes = procs
        self.manager_stopped = threading.Event()
        self.failed_proc_name: str | None = None
        self.shutdown_called = threading.Event()

    def shutdown(self) -> None:
        self.manager_stopped.set()
        self.shutdown_called.set()


def test_handoff_detects_real_child_and_adopted_process_crashes():
    ctx = multiprocessing.get_context("spawn")
    child = ctx.Process(target=os._exit, args=(7,), name="EngineCore_0")
    child.start()
    pm = _StubProcManager([child])
    handoff = SnapshotProcessHandoff(pm)  # type: ignore[arg-type]
    monitor = threading.Thread(target=handoff.monitor_liveness, daemon=True)
    monitor.start()
    try:
        assert pm.shutdown_called.wait(timeout=5)
        assert pm.failed_proc_name == "EngineCore_0"
    finally:
        pm.manager_stopped.set()
        handoff.notify_stop()
        handoff.mark_shutdown_complete()
        monitor.join(timeout=5)
        child.join(timeout=2)

    # Adopted CRIU root (non-child) crashing triggers shutdown, and
    # signal_engine uses pidfd_send_signal.
    adopted_proc = subprocess.Popen(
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
    assert adopted_proc.stdout is not None
    assert adopted_proc.stdout.readline().strip() == "ready"
    adopted = _AdoptedProcess(adopted_proc.pid, "EngineCore_0")
    pm2 = _StubProcManager([adopted])
    handoff2 = SnapshotProcessHandoff(pm2)  # type: ignore[arg-type]
    monitor2 = threading.Thread(target=handoff2.monitor_liveness, daemon=True)
    monitor2.start()
    try:
        assert handoff2.wait_until_ready(timeout=5)
        assert handoff2.signal_engine(signal.SIGUSR2) is True
        adopted_proc.kill()
        adopted_proc.wait(timeout=5)
        assert pm2.shutdown_called.wait(timeout=5)
        assert pm2.failed_proc_name == "EngineCore_0"
        assert handoff2.signal_engine(signal.SIGUSR2) is False
    finally:
        pm2.manager_stopped.set()
        handoff2.notify_stop()
        handoff2.mark_shutdown_complete()
        monitor2.join(timeout=5)
        adopted.close()


def test_handoff_replacement_shutdown_race_and_session_discard():
    ctx = multiprocessing.get_context("spawn")
    source = ctx.Process(target=time.sleep, args=(60.0,), name="EngineCore_0")
    source.start()
    pm = _StubProcManager([source])
    handoff = SnapshotProcessHandoff(pm)  # type: ignore[arg-type]
    monitor_exc: list[BaseException] = []

    def _run_monitor() -> None:
        try:
            handoff.monitor_liveness()
        except BaseException as exc:
            monitor_exc.append(exc)

    monitor = threading.Thread(target=_run_monitor, daemon=True)
    monitor.start()

    # Replacement session leader spawns a child inside its session to verify
    # discard_restored_process kills children before root (zero orphans).
    replacement = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import subprocess, sys, time; "
                "c = subprocess.Popen("
                "[sys.executable, '-c', 'import time; time.sleep(60)']); "
                "print(c.pid, flush=True); "
                "time.sleep(60)"
            ),
        ],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert replacement.stdout is not None
    child_pid = int(replacement.stdout.readline().strip())
    late = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
    )
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait(timeout=5)

    try:
        assert handoff.prepare_snapshot() == source.pid
        source.kill()
        source.join(timeout=5)
        handoff.wait_for_snapshot_exit(timeout=5)
        assert not pm.shutdown_called.is_set()

        # Adopting an already-dead PID fails cleanly without corrupting state.
        with pytest.raises(ProcessLookupError):
            handoff.adopt_restored_process(dead.pid)
        assert len(pm.processes) == 1

        handoff.adopt_restored_process(
            replacement.pid, pidfd=os.pidfd_open(replacement.pid)
        )
        assert handoff.wait_until_ready(timeout=5)

        # discard_restored_process kills in-session child AND root without error.
        handoff.discard_restored_process()
        replacement.wait(timeout=5)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)

        # Calling mark_shutdown_complete() concurrently with active monitor
        # produces zero EBADF / ValueError.
        pm.manager_stopped.set()
        handoff.notify_stop()
        handoff.mark_shutdown_complete()
        monitor.join(timeout=5)
        assert not monitor_exc

        # Post-shutdown adoption rejects and kills late restored process.
        with pytest.raises(RuntimeError, match="already stopped"):
            handoff.adopt_restored_process(late.pid, pidfd=os.pidfd_open(late.pid))
        late.wait(timeout=5)
        assert late.returncode is not None

        # cancel_snapshot() after the source already exited fails liveness
        # cleanly instead of spinning in the replacement wait loop.
        source2 = ctx.Process(target=time.sleep, args=(60.0,), name="EngineCore_0")
        source2.start()
        pm2 = _StubProcManager([source2])
        handoff2 = SnapshotProcessHandoff(pm2)  # type: ignore[arg-type]
        monitor2 = threading.Thread(target=handoff2.monitor_liveness, daemon=True)
        monitor2.start()
        try:
            assert handoff2.prepare_snapshot() == source2.pid
            source2.kill()
            source2.join(timeout=5)
            handoff2.wait_for_snapshot_exit(timeout=5)
            handoff2.cancel_snapshot()
            assert pm2.shutdown_called.wait(timeout=5)
            monitor2.join(timeout=5)
            assert not monitor2.is_alive()
        finally:
            pm2.manager_stopped.set()
            handoff2.notify_stop()
            handoff2.mark_shutdown_complete()
            monitor2.join(timeout=5)
            if source2.is_alive():
                source2.kill()
                source2.join(timeout=2)
    finally:
        pm.manager_stopped.set()
        handoff.notify_stop()
        handoff.mark_shutdown_complete()
        monitor.join(timeout=5)
        for proc in (replacement, late):
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        with contextlib.suppress(ProcessLookupError):
            os.kill(child_pid, signal.SIGKILL)


def test_adopted_process_close_is_idempotent():
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        adopted = _AdoptedProcess(proc.pid, "EngineCore_0")
        assert adopted.is_alive()
        adopted.close()
        adopted.close()
        assert not adopted.is_alive()
        with pytest.raises(ValueError, match="closed"):
            _ = adopted.sentinel
    finally:
        proc.kill()
        proc.wait()


def test_process_utility_output_ignores_late_reply_after_cancel_pop():
    """Late UtilityOutput after _call_utility_async finally-pop must not fail."""
    utility_results: dict[int, Any] = {}
    _process_utility_output(UtilityOutput(call_id=42, result=None), utility_results)
    _process_utility_output(
        UtilityOutput(call_id=43, failure_message="late boom"), utility_results
    )
    assert utility_results == {}


@pytest.mark.asyncio
async def test_real_engine_core_proc_zmq_detach_sigusr2_and_reattach(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Exercise real EngineCoreProc ZMQ I/O threads with wakeup-fd detach and
    real SIGUSR2-driven _control_loop reattach."""
    monkeypatch.setattr(
        "vllm.v1.engine.snapshot_io.detach_snapshot_streams", lambda: None
    )
    in_addr = f"ipc://{tmp_path / 'in.ipc'}"
    out_addr = f"ipc://{tmp_path / 'out.ipc'}"
    identity_bytes = (0).to_bytes(2, "little")

    engine = object.__new__(EngineCoreProc)
    mc = object.__new__(ModelConfig)
    mc.enable_prompt_embeds = False
    engine.vllm_config = VllmConfig(
        parallel_config=ParallelConfig(distributed_executor_backend="uni")
    )
    engine.vllm_config.model_config = mc
    engine.engine_index = 0
    engine.addresses = EngineZmqAddresses(inputs=[in_addr], outputs=[out_addr])
    engine.input_queue = queue.Queue()
    engine.output_queue = queue.Queue()
    engine.tensor_ipc_receiver = None
    running = True
    engine.is_running = lambda: running  # type: ignore[method-assign]
    engine._snapshot_io = EngineSnapshotIO(engine)
    engine._make_ready_response = lambda: {"cold": True}  # type: ignore[method-assign]

    async_ctx = zmq.asyncio.Context()
    try:
        with (
            block_snapshot_signal(),
            make_zmq_socket(
                async_ctx, in_addr, zmq.ROUTER, bind=True, router_handover=True
            ) as router,
            make_zmq_socket(async_ctx, out_addr, zmq.PULL, bind=True) as pull,
        ):
            engine._start_io_threads()
            engine._snapshot_io.start_control_thread()
            assert engine._snapshot_io.wake_fd is not None
            cold_id, cold_payload = await asyncio.wait_for(
                router.recv_multipart(), timeout=5.0
            )
            assert cold_id == identity_bytes
            assert msgspec.msgpack.decode(cold_payload) == {"cold": True}

            # Detach via wakeup pipe fd (closing pipe FDs before marker write).
            marker_path = tmp_path / ".snap-1.detached.json"
            ticket = {
                "snapshot_id": "snap-1",
                "nonce": "nonce-1",
                "generation": 1,
                "root_pid": os.getpid(),
                "marker_path": str(marker_path),
            }
            engine.snapshot_detach_io(ticket)
            engine.output_queue.put_nowait((0, EngineCoreOutputs()))
            engine._snapshot_io.begin_detach_if_pending()

            out_frames = await asyncio.wait_for(pull.recv_multipart(), timeout=5.0)
            assert out_frames

            deadline = time.monotonic() + 5.0
            while not marker_path.exists() and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            assert not engine.input_thread.is_alive()
            assert not engine.output_thread.is_alive()
            assert engine._snapshot_io.wake_fd is None
            assert json.loads(marker_path.read_text()) == {
                "pid": os.getpid(),
                "nonce": "nonce-1",
                "generation": 1,
                "snapshot_id": "snap-1",
                "state": "detached",
            }

            # Stale/corrupt frames on ROUTER are drained before valid reattach.
            sync_ctx = zmq.Context()
            try:
                with make_zmq_socket(
                    sync_ctx,
                    in_addr,
                    zmq.DEALER,
                    identity=identity_bytes,
                    bind=False,
                    linger=1000,
                ) as stale_dealer:
                    stale_dealer.send(b"corrupt-\xff")
                    stale_dealer.send(
                        msgspec.msgpack.encode({"snapshot_id": "stale", "nonce": "old"})
                    )
            finally:
                sync_ctx.term()

            # Drive real _control_loop reattach with SIGUSR2.
            control_thread = engine._snapshot_io._control_thread
            assert control_thread is not None and control_thread.ident is not None
            signal.pthread_kill(control_thread.ident, signal.SIGUSR2)
            await wait_for_attach(
                router,
                {identity_bytes},
                {
                    "snapshot_id": "snap-1",
                    "nonce": "nonce-1",
                    "generation": 1,
                    "root_pid": os.getpid(),
                },
                timeout=5.0,
            )

            # Post-reattach traffic flows end-to-end through the real I/O thread.
            await router.send_multipart(
                [
                    identity_bytes,
                    EngineCoreRequestType.WAKEUP.value,
                    msgspec.msgpack.encode(None),
                ]
            )
            req_type, _ = engine.input_queue.get(timeout=5.0)
            assert req_type == EngineCoreRequestType.WAKEUP

            # Cleanly detach threads and stop control thread before teardown.
            engine.snapshot_detach_io(ticket | {"marker_path": str(tmp_path / ".m2")})
            engine._snapshot_io.begin_detach_if_pending()
            engine.input_thread.join(timeout=5.0)
            engine.output_thread.join(timeout=5.0)
            running = False
            signal.pthread_kill(control_thread.ident, signal.SIGUSR2)
            control_thread.join(timeout=5.0)
    finally:
        async_ctx.term()


def test_prepare_snapshot_engine_process_isolates_pipes_tty_and_tracker(
    tmp_path: Path,
):
    """Verify spawned EngineCoreProc closes external multiprocessing half-pipes,
    calls setsid(), redirects FD 0 to /dev/null, defaults NCCL_IB_DISABLE=1,
    and spawns an in-tree resource_tracker with /dev/null stdio."""
    report_path = tmp_path / "isolation_report.json"
    ready_path = tmp_path / "ready"
    release_path = tmp_path / "release"
    script_path = tmp_path / "spawn_probe.py"
    script_path.write_text(
        f"""
import json
import multiprocessing
import os
import stat
import time
from pathlib import Path
from vllm.v1.engine.snapshot_io import (
    _AdoptedProcess,
    prepare_snapshot_engine_process,
)


def _worker(report_file: str, ready_file: str, release_file: str) -> None:
    prepare_snapshot_engine_process()
    rt_pid = multiprocessing.resource_tracker._resource_tracker._pid
    fifos = []
    for name in os.listdir("/proc/self/fd"):
        if not name.isdigit():
            continue
        fd = int(name)
        if fd <= 2:
            continue
        try:
            st = os.fstat(fd)
        except OSError:
            continue
        if stat.S_ISFIFO(st.st_mode):
            fifos.append((fd, os.readlink(f"/proc/self/fd/{{fd}}")))
    rt_fds = {{
        str(fd): os.readlink(f"/proc/{{rt_pid}}/fd/{{fd}}")
        for fd in (0, 1, 2)
    }}
    rt_all_fds = [
        os.readlink(f"/proc/{{rt_pid}}/fd/{{name}}")
        for name in os.listdir(f"/proc/{{rt_pid}}/fd")
        if name.isdigit()
    ]
    rt_ppid = int(
        Path(f"/proc/{{rt_pid}}/stat").read_text().rsplit(")", 1)[1].split()[1]
    )
    payload = {{
        "pid": os.getpid(),
        "sid": os.getsid(0),
        "pgid": os.getpgrp(),
        "fd0": os.readlink("/proc/self/fd/0"),
        "nccl_ib_disable": os.environ.get("NCCL_IB_DISABLE"),
        "fifos": fifos,
        "rt_pid": rt_pid,
        "rt_ppid": rt_ppid,
        "rt_fds": rt_fds,
        "rt_all_fds": rt_all_fds,
    }}
    Path(report_file).write_text(json.dumps(payload))
    Path(ready_file).write_text("ok")
    deadline = time.monotonic() + 25.0
    while not Path(release_file).exists() and time.monotonic() < deadline:
        time.sleep(0.02)


if __name__ == "__main__":
    ctx = multiprocessing.get_context("spawn")
    proc = ctx.Process(
        target=_worker,
        args=({str(report_path)!r}, {str(ready_path)!r}, {str(release_path)!r}),
    )
    proc.start()
    adopted = _AdoptedProcess(proc.pid, "EngineCore", proc)
    deadline = time.monotonic() + 25.0
    while not Path({str(ready_path)!r}).exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert adopted.is_alive(), "pidfd must stay alive after child closes child_w"
    join_started = time.monotonic()
    adopted.join(timeout=0.1)
    assert time.monotonic() - join_started < 2.0, (
        "join(timeout) must honor timeout instead of blocking on closed child_w"
    )
    assert adopted.is_alive()
    Path({str(release_path)!r}).write_text("go")
    adopted.join(timeout=5.0)
    assert adopted.exitcode == 0
    adopted.close()
"""
    )
    result = subprocess.run(
        [sys.executable, str(script_path)],
        capture_output=True,
        text=True,
        timeout=35,
        check=False,
    )
    assert result.returncode == 0, f"stderr:\n{result.stderr}\nstdout:\n{result.stdout}"
    data = json.loads(report_path.read_text())
    assert data["sid"] == data["pid"]
    assert data["pgid"] == data["pid"]
    assert data["fd0"] == "/dev/null"
    assert data["nccl_ib_disable"] == "1"
    assert data["rt_ppid"] == data["pid"]
    assert data["rt_fds"] == {"0": "/dev/null", "1": "/dev/null", "2": "/dev/null"}
    pipe_counts: dict[str, int] = {}
    for _fd, target in data["fifos"]:
        pipe_counts[target] = pipe_counts.get(target, 0) + 1
    half_pipes = [target for target, count in pipe_counts.items() if count == 1]
    assert len(half_pipes) == 1
    assert half_pipes[0] in data["rt_all_fds"]
