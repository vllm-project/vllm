# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Start-up guard of the direct CP collectives (AttentionConfig.
dcp_startup_guard).
CPU only: the host barrier is mocked."""

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.attention.ops import cp_common
from vllm.v1.specialized_backend import startup


def _workspace(guard: bool, world_size: int = 2):
    workspace = cp_common.DirectCPWorkspace.__new__(cp_common.DirectCPWorkspace)
    workspace.world_size = world_size
    workspace.startup_guard = guard
    workspace.arrival_group = object() if guard else None
    workspace._arrived_generation = 0
    return workspace


@pytest.fixture
def barriers(monkeypatch):
    calls = []
    monkeypatch.setattr(
        cp_common.dist, "barrier", lambda group=None: calls.append(group)
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(cp_common, "_strict_arrival", True)
    yield calls


def test_guard_off_never_waits(barriers):
    workspace = _workspace(guard=False)
    for _ in range(3):
        workspace.arrive()
    assert barriers == []


def test_strict_arrival_waits_on_every_eager_call_until_startup_ends(barriers):
    workspace = _workspace(guard=True)
    workspace.arrive()
    workspace.arrive()
    assert len(barriers) == 2
    cp_common._end_strict_arrival(None)
    # After start-up: one barrier per arrival generation.
    workspace.arrive()
    assert len(barriers) == 2
    cp_common.request_arrival_barrier()
    workspace.arrive()
    workspace.arrive()
    assert len(barriers) == 3


def test_capturing_calls_never_wait(barriers, monkeypatch):
    workspace = _workspace(guard=True)
    workspace.arrive()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    workspace.arrive()
    assert len(barriers) == 1


def test_single_rank_never_waits(barriers):
    workspace = _workspace(guard=True, world_size=1)
    workspace.arrive()
    assert barriers == []


def _vllm_config(**attention):
    return SimpleNamespace(attention_config=SimpleNamespace(**attention))


def test_guard_reads_the_config_and_registers_the_startup_hook(monkeypatch):
    import vllm.config

    registered = []
    monkeypatch.setattr(cp_common, "_guard_hook_registered", False)
    monkeypatch.setattr(startup, "register_startup_hook", registered.append)
    monkeypatch.setattr(
        vllm.config,
        "get_current_vllm_config_or_none",
        lambda: _vllm_config(dcp_startup_guard=False),
    )
    assert not cp_common.direct_cp_startup_guard_enabled()
    assert registered == []
    monkeypatch.setattr(
        vllm.config,
        "get_current_vllm_config_or_none",
        lambda: _vllm_config(dcp_startup_guard=True),
    )
    assert cp_common.direct_cp_startup_guard_enabled()
    assert cp_common.direct_cp_startup_guard_enabled()
    assert registered == [cp_common._end_strict_arrival]
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: None)
    assert not cp_common.direct_cp_startup_guard_enabled()


class TestDeviceFaultWatch:
    """A faulted CUDA context turns into a worker abort, not a hang; a query
    that met a stream capture is no fault."""

    @staticmethod
    def _watch(errors: list[str]):
        import enum
        import types

        class CUresult(enum.Enum):
            CUDA_SUCCESS = 0
            CUDA_ERROR_NOT_READY = 600
            CUDA_ERROR_LAUNCH_FAILED = 719
            CUDA_ERROR_ILLEGAL_ADDRESS = 700
            CUDA_ERROR_ECC_UNCORRECTABLE = 214
            CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED = 900
            CUDA_ERROR_STREAM_CAPTURE_INVALIDATED = 901
            CUDA_ERROR_STREAM_CAPTURE_IMPLICIT = 906

        watch = cp_common._DeviceFaultWatch.__new__(cp_common._DeviceFaultWatch)
        watch.device_index = 3
        watch.polls = 0
        watch.driver = types.SimpleNamespace(CUresult=CUresult)
        replies = iter(CUresult[name] for name in errors)
        watch.query = lambda: next(replies)  # type: ignore[method-assign]
        aborted: list[str] = []
        watch._abort = aborted.append  # type: ignore[method-assign]
        return watch, aborted

    def test_healthy_context_is_left_alone(self):
        watch, aborted = self._watch(["CUDA_SUCCESS", "CUDA_ERROR_NOT_READY"])
        assert not watch.check()
        assert not watch.check()
        assert aborted == []
        assert watch.polls == 2

    @pytest.mark.parametrize(
        "name",
        [
            "CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED",
            "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED",
            "CUDA_ERROR_STREAM_CAPTURE_IMPLICIT",
        ],
    )
    def test_capture_results_are_not_faults(self, name):
        watch, aborted = self._watch([name, "CUDA_SUCCESS"])
        assert not watch.check()
        assert not watch.check()
        assert aborted == []

    @pytest.mark.parametrize(
        "name",
        [
            "CUDA_ERROR_LAUNCH_FAILED",
            "CUDA_ERROR_ILLEGAL_ADDRESS",
            "CUDA_ERROR_ECC_UNCORRECTABLE",
        ],
    )
    def test_real_faults_abort(self, name):
        watch, aborted = self._watch([name])
        assert watch.check()
        (message,) = aborted
        assert "device 3" in message and name in message
        assert "direct DCP" in message

    def test_fault_after_capture_result_still_aborts(self):
        watch, aborted = self._watch(
            ["CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED", "CUDA_ERROR_ILLEGAL_ADDRESS"]
        )
        assert not watch.check()
        assert watch.check()
        assert len(aborted) == 1 and "CUDA_ERROR_ILLEGAL_ADDRESS" in aborted[0]

    def test_classification_covers_the_driver_capture_family(self):
        driver = pytest.importorskip("cuda.bindings.driver")
        for name in cp_common._CAPTURE_RESULTS | cp_common._HEALTHY_RESULTS:
            assert hasattr(driver.CUresult, name), name
        assert (
            cp_common._classify_cuda_result(driver.CUresult.CUDA_ERROR_ILLEGAL_ADDRESS)
            == "fault"
        )

    def test_cpu_device_starts_no_watch(self, monkeypatch):
        monkeypatch.setattr(cp_common, "_device_fault_watches", {})
        cp_common.watch_device_faults(torch.device("cpu"))
        assert cp_common._device_fault_watches == {}


def _capture_while_watching_worker(stderr_path: str) -> None:
    """Capture graphs on torch's pool streams (global capture mode) while the
    watcher polls every millisecond; replay and check the results."""
    import os
    import sys
    import time

    stderr = os.open(stderr_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    os.dup2(stderr, 2)
    torch.accelerator.set_device_index(0)
    torch.zeros(1, device="cuda")
    cp_common._DeviceFaultWatch.POLL_S = 0.001
    cp_common.watch_device_faults(torch.device("cuda:0"))
    (watch,) = cp_common._device_fault_watches.values()
    pool = [torch.cuda.Stream() for _ in range(64)]  # wraps torch's stream pool
    # The watcher's stream is its own, never one a capture can draw.
    assert int(watch.stream) not in {s.cuda_stream for s in pool}
    x = torch.ones(1 << 16, device="cuda")
    for stream in pool[:32]:
        graph = torch.cuda.CUDAGraph()
        start = watch.polls
        with torch.cuda.graph(graph, stream=stream):
            y = x
            deadline = time.monotonic() + 0.01
            while time.monotonic() < deadline or watch.polls < start + 2:
                y = y + 1.0
        graph.replay()
        torch.accelerator.synchronize()
        assert watch.polls >= start + 2
        assert torch.all(y == y[0]) and y[0].item() > 1.0
    print(f"polls={watch.polls}", file=sys.stderr, flush=True)
    os._exit(0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Need a GPU.")
def test_capture_while_watching_does_not_abort(tmp_path):
    import multiprocessing

    mp = multiprocessing.get_context("spawn")
    stderr = tmp_path / "worker.stderr"
    process = mp.Process(target=_capture_while_watching_worker, args=(str(stderr),))
    process.start()
    process.join(timeout=110)
    if process.is_alive():
        process.kill()
        process.join()
    assert process.exitcode == 0, (process.exitcode, stderr.read_text()[-4000:])
    assert "faulted" not in stderr.read_text()
