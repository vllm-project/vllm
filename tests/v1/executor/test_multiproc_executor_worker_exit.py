# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import signal
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vllm.v1.executor.multiproc_executor import (
    UnreadyWorkerProcHandle,
    WorkerProcHandle,
    _describe_exit_code,
    _describe_worker_death,
    _describe_worker_device,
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


def test_describe_worker_death_includes_device_info():
    # The global rank alone is not enough to locate the faulty device; the
    # worker-reported binding carries the physical device.
    msg = _describe_worker_death(
        "VllmWorker-5", "local_rank=1 physical_device=3", -signal.SIGABRT
    )
    assert msg == (
        "VllmWorker-5 (local_rank=1 physical_device=3) died unexpectedly "
        f"(exit code: {-signal.SIGABRT} (SIGABRT))"
    )


def test_describe_worker_device_maps_physical_device():
    worker = SimpleNamespace(
        worker=SimpleNamespace(local_rank=1, device="npu:1"),
    )
    with patch(
        "vllm.v1.executor.multiproc_executor."
        "current_platform.device_id_to_physical_device_id",
        return_value=3,
    ):
        assert _describe_worker_device(worker) == (
            "local_rank=1 physical_device=3 device=npu:1"
        )


def test_describe_worker_device_tolerates_mapping_failure():
    worker = SimpleNamespace(
        worker=SimpleNamespace(local_rank=1, device="npu:1"),
    )
    with patch(
        "vllm.v1.executor.multiproc_executor."
        "current_platform.device_id_to_physical_device_id",
        side_effect=RuntimeError("no device context"),
    ):
        assert _describe_worker_device(worker) == "local_rank=1 device=npu:1"


def test_describe_worker_device_unknown_without_binding():
    worker = SimpleNamespace(worker=SimpleNamespace())
    assert _describe_worker_device(worker) == "device=unknown"


def test_worker_proc_handle_preserves_device_info():
    unready = UnreadyWorkerProcHandle(
        proc=Mock(),
        rank=5,
        ready_pipe=Mock(),
    )
    ready = WorkerProcHandle.from_unready_handle(
        unready,
        worker_response_mq=None,
        peer_worker_response_mqs=[],
        device_info="local_rank=1 physical_device=3",
    )
    assert ready.rank == 5
    assert ready.device_info == "local_rank=1 physical_device=3"
