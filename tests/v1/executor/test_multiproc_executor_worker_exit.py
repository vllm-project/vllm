# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import signal
from unittest.mock import Mock

from vllm.v1.executor.multiproc_executor import (
    UnreadyWorkerProcHandle,
    WorkerProcHandle,
    _describe_exit_code,
    _describe_worker_death,
)


def test_describe_exit_code_normal_exit():
    assert _describe_exit_code(0) == "0"
    assert _describe_exit_code(1) == "1"


def test_describe_exit_code_unreaped():
    # ``multiprocessing.Process.exitcode`` is ``None`` until the child is reaped.
    assert _describe_exit_code(None) == "unknown"


def test_describe_exit_code_killed_by_signal():
    assert _describe_exit_code(-signal.SIGKILL) == f"{-signal.SIGKILL} (SIGKILL)"
    assert _describe_exit_code(-signal.SIGABRT) == f"{-signal.SIGABRT} (SIGABRT)"
    assert _describe_exit_code(-signal.SIGSEGV) == f"{-signal.SIGSEGV} (SIGSEGV)"


def test_describe_exit_code_unknown_signal_number():
    # A number that is not a member of ``signal.Signals`` must not raise.
    assert _describe_exit_code(-9999) == "-9999 (signal 9999)"


def test_describe_worker_death_includes_local_rank():
    # The global rank alone is not enough to locate the faulty device; the
    # local rank ties the message back to the backend's device binding log.
    msg = _describe_worker_death("VllmWorker-5", 1, -signal.SIGABRT)
    assert msg == (
        "VllmWorker-5 (local_rank=1) died unexpectedly "
        f"(exit code: {-signal.SIGABRT} (SIGABRT))"
    )


def test_worker_proc_handle_preserves_local_rank():
    unready = UnreadyWorkerProcHandle(
        proc=Mock(),
        rank=5,
        local_rank=1,
        ready_pipe=Mock(),
    )
    ready = WorkerProcHandle.from_unready_handle(
        unready,
        worker_response_mq=None,
        peer_worker_response_mqs=[],
    )
    assert ready.rank == 5
    assert ready.local_rank == 1
