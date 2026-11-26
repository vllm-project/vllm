# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU fault classification: is the worker's CUDA context still usable?"""

import json
import sys
import types

import pytest
import torch

from vllm.v1.worker import gpu_fault
from vllm.v1.worker.gpu_fault import GpuFault, classify_gpu_fault


def _cuda_error(code: int) -> torch.AcceleratorError:
    err = torch.AcceleratorError(f"CUDA error {code}")
    err.error_code = code
    return err


class _StubClassifier(gpu_fault.CudaFaultClassifier):
    def query_device_health(self, device_id):
        return "GPU-0", "NONE"


@pytest.fixture
def nvml(monkeypatch):
    monkeypatch.setattr(gpu_fault, "_classifier", _StubClassifier())


@pytest.mark.parametrize(
    "code, sticky",
    [(700, True), (710, True), (719, True), (2, False)],  # 2: out of memory
)
def test_classify_cuda_error(nvml, code, sticky):
    try:
        raise RuntimeError("step failed") from _cuda_error(code)
    except RuntimeError as exc:
        fault = classify_gpu_fault(exc, device_id=0)

    assert fault == GpuFault(code, sticky, "GPU-0", "NONE")
    assert fault.restart_required is sticky


def test_non_cuda_error_is_not_a_gpu_fault(nvml):
    assert classify_gpu_fault(ValueError("bad input"), device_id=0) is None
    assert classify_gpu_fault(torch.AcceleratorError("no code"), device_id=0) is None


def test_recovery_action_requires_restart():
    assert GpuFault(999, sticky=False, recovery_action="GPU_RESET").restart_required
    assert not GpuFault(999, sticky=False, recovery_action="NONE").restart_required


def test_write_termination_log(tmp_path, monkeypatch):
    log = tmp_path / "termination-log"
    log.touch()
    monkeypatch.setattr(gpu_fault, "TERMINATION_LOG", str(log))

    gpu_fault.write_termination_log([GpuFault(700, True, "GPU-0", "NONE")])

    assert json.loads(log.read_text()) == {
        "gpu_faults": [
            {
                "cuda_error": 700,
                "sticky": True,
                "gpu_uuid": "GPU-0",
                "recovery_action": "NONE",
                "restart_required": True,
            }
        ]
    }


class _FakeAmdSmi(types.ModuleType):
    """Just the amdsmi calls RocmFaultClassifier makes."""

    def __init__(self):
        super().__init__("amdsmi")
        self.ue = {0: 0, 1: 0}

    def amdsmi_init(self):
        pass

    def amdsmi_shut_down(self):
        pass

    def amdsmi_get_processor_handles(self):
        return [0, 1]

    def amdsmi_get_gpu_device_uuid(self, handle):
        return f"uuid-{handle}"

    def amdsmi_get_gpu_total_ecc_count(self, handle):
        return {"correctable_count": 0, "uncorrectable_count": self.ue[handle]}


@pytest.fixture
def amdsmi(monkeypatch):
    from vllm.platforms import current_platform

    fake = _FakeAmdSmi()
    monkeypatch.setitem(sys.modules, "amdsmi", fake)
    # vLLM-local device 0 is physical GPU 1.
    monkeypatch.setattr(
        current_platform, "device_id_to_physical_device_id", lambda i: i + 1
    )
    return fake


@pytest.mark.parametrize(
    "code, sticky",
    # 700 hipErrorIllegalAddress, 710 hipErrorAssert, 719 hipErrorLaunchFailure,
    # 2 hipErrorOutOfMemory; 714-718 do not exist in HIP.
    [(700, True), (710, True), (719, True), (2, False), (716, False)],
)
def test_rocm_classify_hip_error(amdsmi, code, sticky):
    clf = gpu_fault.RocmFaultClassifier()
    clf.prepare(0)
    try:
        raise RuntimeError("step failed") from _cuda_error(code)
    except RuntimeError as exc:
        fault = clf.classify(exc, device_id=0)

    assert fault == GpuFault(code, sticky, "uuid-1", "NONE")
    assert fault.restart_required is sticky


def test_rocm_uncorrectable_ecc_rise_requires_reset(amdsmi):
    amdsmi.ue[1] = 3  # errors from before this worker started do not count
    clf = gpu_fault.RocmFaultClassifier()
    clf.prepare(0)
    oom = _cuda_error(2)
    assert clf.classify(oom, 0).recovery_action == "NONE"

    amdsmi.ue[1] = 4
    fault = clf.classify(oom, 0)
    assert fault.recovery_action == "GPU_RESET"
    assert fault.restart_required and not fault.sticky


def test_rocm_without_baseline_or_amdsmi(monkeypatch, amdsmi):
    clf = gpu_fault.RocmFaultClassifier()
    assert clf.classify(_cuda_error(700), 0).recovery_action is None

    monkeypatch.setitem(sys.modules, "amdsmi", None)  # import fails
    fault = clf.classify(_cuda_error(700), 0)
    assert fault == GpuFault(700, True, None, None)
    assert fault.restart_required


def test_sentinel_hook_delegates(monkeypatch, nvml):
    from vllm.v1.worker.sentinel.gpu_worker_sentinel import WorkerSentinel

    sentinel = WorkerSentinel.__new__(WorkerSentinel)  # skip FT backend checks
    sentinel.worker = types.SimpleNamespace(local_rank=0)
    assert sentinel.classify_fault(_cuda_error(700)) == GpuFault(
        700, True, "GPU-0", "NONE"
    )
    assert sentinel.classify_fault(ValueError("x")) is None
