# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.platforms import current_platform

from ..utils import create_new_process_for_each_test


def check_cuda_context():
    """Check CUDA driver context status."""
    try:
        cuda = ctypes.CDLL("libcuda.so")
        device = ctypes.c_int()
        result = cuda.cuCtxGetDevice(ctypes.byref(device))
        return (True, device.value) if result == 0 else (False, None)
    except Exception:
        return False, None


def run_cuda_test_in_thread(device_input, expected_device_id):
    """Run CUDA context test in separate thread for isolation."""
    try:
        # New thread should have no CUDA context initially
        valid_before, device_before = check_cuda_context()
        if valid_before:
            return (
                False,
                (
                    "CUDA context should not exist in new thread, "
                    f"got device {device_before}"
                ),
            )

        # Test setting CUDA context
        current_platform.set_device(device_input)

        # Verify context is created correctly
        valid_after, device_id = check_cuda_context()
        if not valid_after:
            return False, "CUDA context should be valid after set_cuda_context"
        if device_id != expected_device_id:
            return False, f"Expected device {expected_device_id}, got {device_id}"

        return True, "Success"
    except Exception as e:
        return False, f"Exception in thread: {str(e)}"


class TestSetCudaContext:
    """Test suite for the set_cuda_context function."""

    @pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA not available")
    @pytest.mark.parametrize(
        argnames="device_input,expected_device_id",
        argvalues=[
            (0, 0),
            (torch.device("cuda:0"), 0),
            ("cuda:0", 0),
        ],
        ids=["int", "torch_device", "string"],
    )
    def test_set_cuda_context_parametrized(self, device_input, expected_device_id):
        """Test setting CUDA context in isolated threads."""
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                run_cuda_test_in_thread, device_input, expected_device_id
            )
            success, message = future.result(timeout=30)
        assert success, message

    @pytest.mark.skipif(
        not current_platform.is_cuda_alike(), reason="CUDA/ROCm not available"
    )
    def test_set_cuda_context_invalid_device_type(self):
        """Test error handling for invalid device type."""
        with pytest.raises(ValueError, match="Expected a cuda device"):
            current_platform.set_device(torch.device("cpu"))


def test_get_device_capability_uses_visible_device_ordinal(monkeypatch):
    import vllm.platforms.interface as platform_interface
    from vllm.platforms.cuda import NvmlCudaPlatform, pynvml

    seen_indices: list[int] = []

    def record_handle(index: int) -> str:
        seen_indices.append(index)
        return f"handle-{index}"

    monkeypatch.setattr(platform_interface, "_assigned_physical_gpu_ids", [1])
    monkeypatch.setenv(NvmlCudaPlatform.device_control_env_var, "0,1")
    monkeypatch.setattr(
        NvmlCudaPlatform,
        "device_control_id_to_physical_device_id",
        classmethod(lambda _cls, device_id: int(device_id)),
    )
    monkeypatch.setattr(pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlShutdown", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetCount", lambda: 2)
    monkeypatch.setattr(
        pynvml,
        "nvmlDeviceGetHandleByIndex",
        record_handle,
    )
    monkeypatch.setattr(
        pynvml,
        "nvmlDeviceGetCudaComputeCapability",
        lambda _handle: (9, 0),
    )
    NvmlCudaPlatform.get_device_capability.cache_clear()

    capability = NvmlCudaPlatform.get_device_capability(device_id=1)

    assert capability is not None
    assert capability.to_int() == 90
    assert seen_indices == [1]


def _stub_nvml(monkeypatch) -> dict[str, int]:
    """Stub NVML to report SM 9.0 and count init/shutdown pairs.

    Pins `NvmlCudaPlatform` rather than the `CudaPlatform` alias: that alias is
    `NonNvmlCudaPlatform` where NVML is unavailable, and that class reads
    `torch.cuda` instead, which needs a real device.
    """
    from vllm.platforms.cuda import NvmlCudaPlatform, pynvml

    calls = {"init": 0, "shutdown": 0}

    monkeypatch.setattr(
        pynvml, "nvmlInit", lambda: calls.__setitem__("init", calls["init"] + 1)
    )
    monkeypatch.setattr(
        pynvml,
        "nvmlShutdown",
        lambda: calls.__setitem__("shutdown", calls["shutdown"] + 1),
    )
    # Pin the visible-device mapping so the test does not depend on whatever
    # CUDA_VISIBLE_DEVICES happens to be set to in the environment.
    monkeypatch.setenv(NvmlCudaPlatform.device_control_env_var, "0")
    monkeypatch.setattr(
        NvmlCudaPlatform,
        "device_control_id_to_physical_device_id",
        classmethod(lambda _cls, device_id: int(device_id)),
    )
    monkeypatch.setattr(
        pynvml, "nvmlDeviceGetHandleByIndex", lambda index: f"handle-{index}"
    )
    monkeypatch.setattr(
        pynvml, "nvmlDeviceGetCudaComputeCapability", lambda _handle: (9, 0)
    )
    NvmlCudaPlatform.get_device_capability.cache_clear()
    return calls


def test_has_device_capability_does_not_reinit_nvml(monkeypatch):
    """Repeated capability checks must not re-enter an NVML context.

    `has_device_capability` only reads the cached `get_device_capability`, which
    carries its own NVML context. Wrapping it in `with_nvml_context` as well
    cost an nvmlInit()/nvmlShutdown() pair per call, and
    `triton_reshape_and_cache_flash` calls it per attention layer per step for
    fp8 and bfloat16 KV caches (issue #50381).
    """
    from vllm.platforms.cuda import NvmlCudaPlatform

    calls = _stub_nvml(monkeypatch)
    try:
        assert NvmlCudaPlatform.has_device_capability(80)
        for _ in range(20):
            NvmlCudaPlatform.has_device_capability(80)
            NvmlCudaPlatform.has_device_capability(89)
            NvmlCudaPlatform.has_device_capability((9, 0))

        assert calls["init"] == 1
        assert calls["shutdown"] == 1
    finally:
        NvmlCudaPlatform.get_device_capability.cache_clear()


def test_has_device_capability_comparisons(monkeypatch):
    """Dropping the redundant NVML context must not change the answers."""
    from vllm.platforms.cuda import NvmlCudaPlatform

    _stub_nvml(monkeypatch)
    try:
        assert NvmlCudaPlatform.has_device_capability(80)
        assert NvmlCudaPlatform.has_device_capability(90)
        assert NvmlCudaPlatform.has_device_capability((9, 0))
        assert not NvmlCudaPlatform.has_device_capability(100)
        assert not NvmlCudaPlatform.has_device_capability((10, 0))
    finally:
        NvmlCudaPlatform.get_device_capability.cache_clear()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA not available")
@create_new_process_for_each_test("spawn")
def test_capability_queries_leave_cuda_uninitialized():
    from vllm.utils.deep_gemm import has_deep_gemm_sparse_mqa

    current_platform.is_arch_support_pdl()
    has_deep_gemm_sparse_mqa()
    assert not torch.cuda.is_initialized()
    assert not check_cuda_context()[0]


@create_new_process_for_each_test("spawn")
def test_sparse_mqa_lookup_configures_pdl_after_cuda_init():
    import vllm.utils.deep_gemm as deep_gemm

    mock_deep_gemm = MagicMock()
    cuda_initialized = False

    with (
        patch.object(deep_gemm, "has_deep_gemm", return_value=True),
        patch.object(deep_gemm, "_import_deep_gemm", return_value=mock_deep_gemm),
        patch.object(
            deep_gemm.current_platform, "is_arch_support_pdl", return_value=True
        ),
        patch.object(
            deep_gemm.torch.cuda,
            "is_initialized",
            side_effect=lambda: cuda_initialized,
        ),
    ):
        assert deep_gemm.has_deep_gemm_sparse_mqa()
        mock_deep_gemm.set_pdl.assert_not_called()

        cuda_initialized = True
        assert deep_gemm.has_deep_gemm_sparse_mqa()
        mock_deep_gemm.set_pdl.assert_called_once_with(True)

        assert deep_gemm.has_deep_gemm_sparse_mqa()
        mock_deep_gemm.set_pdl.assert_called_once_with(True)


def test_mig_devices_resolve_to_their_own_slice(monkeypatch):
    """NVML indexes a MIG device by its slot within the GPU, not by GPU index."""
    from types import SimpleNamespace

    import vllm.platforms.interface as platform_interface
    from vllm.platforms.cuda import NvmlCudaPlatform, pynvml

    # Two MIG devices of GPU 0: slot 1 was looked up as GPU 1 before.
    slots = {"MIG-a": 1, "MIG-b": 2}
    memory = {"MIG-a": 17, "MIG-b": 18}
    monkeypatch.setattr(platform_interface, "_assigned_physical_gpu_ids", None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-a,MIG-b")
    for name, fake in {
        "nvmlInit": lambda: None,
        "nvmlShutdown": lambda: None,
        "nvmlDeviceGetCount": lambda: 2,
        "nvmlDeviceGetHandleByUUID": lambda uuid: uuid,
        "nvmlDeviceGetIndex": lambda h: slots.get(h, 0),
        "nvmlDeviceGetDeviceHandleFromMigDeviceHandle": lambda h: "GPU-0",
        "nvmlDeviceGetName": lambda h: "name-0",
        "nvmlDeviceGetCudaComputeCapability": lambda h: (9, 0),
        "nvmlDeviceGetMemoryInfo": lambda h: SimpleNamespace(total=memory[h]),
    }.items():
        monkeypatch.setattr(pynvml, name, fake)

    platform = NvmlCudaPlatform
    get_capability = platform.get_device_capability.__wrapped__
    for device_id, uuid in enumerate(["MIG-a", "MIG-b"]):
        assert platform.get_device_total_memory(device_id) == memory[uuid]
        assert platform.get_device_name(device_id) == "name-0"
        assert get_capability(platform, device_id) == (9, 0)


def test_unnamed_mig_device_of_one_gpu(monkeypatch):
    """Without a MIG UUID, the device ID is a CUDA ordinal, not a GPU index."""
    from types import SimpleNamespace

    import vllm.platforms.cuda as cuda_platform
    import vllm.platforms.interface as platform_interface

    monkeypatch.setattr(platform_interface, "_assigned_physical_gpu_ids", None)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    for name, fake in {
        "nvmlInit": lambda: None,
        "nvmlShutdown": lambda: None,
        "nvmlDeviceGetCount": lambda: 1,
        "nvmlDeviceGetHandleByIndex": ["GPU-0"].__getitem__,
        "nvmlDeviceGetMigMode": lambda h: [1, 1],
        "nvmlDeviceGetMemoryInfo": lambda h: SimpleNamespace(total=140),
        "nvmlDeviceGetName": lambda h: "name-0",
    }.items():
        monkeypatch.setattr(cuda_platform.pynvml, name, fake)
    monkeypatch.setattr(
        cuda_platform, "cuda_get_device_properties", lambda device, names: (32,)
    )

    # Device 1 is the second MIG device of GPU 0, not GPU 1.
    platform = cuda_platform.NvmlCudaPlatform
    assert platform.get_device_total_memory(1) == 32
    assert platform.get_device_name(1) == "name-0"


def test_devices_sharing_a_physical_id_stay_distinct(monkeypatch):
    """Slot 1 of GPU 0 and GPU 1 both have physical ID 1."""
    import vllm.platforms.interface as platform_interface
    from vllm.engine.arg_utils import EngineArgs
    from vllm.platforms.cuda import NvmlCudaPlatform, pynvml

    platform = NvmlCudaPlatform()
    monkeypatch.setattr("vllm.engine.arg_utils.current_platform", platform)
    monkeypatch.setattr(platform_interface, "_assigned_physical_gpu_ids", None)
    monkeypatch.setattr(platform_interface, "_assigned_visible_device_ids", None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-a,GPU-b")
    monkeypatch.setattr(pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlShutdown", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetHandleByUUID", lambda uuid: uuid)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetIndex", lambda h: 1)

    args = EngineArgs(model="m", device_ids=["GPU-b", "MIG-a"])
    platform_interface.set_assigned_physical_gpu_ids(
        args._resolve_device_ids(), args._resolve_visible_device_ids()
    )

    assert platform.logical_device_id_to_visible_device_id(0) == 1
    assert platform.logical_device_id_to_visible_device_id(1) == 0


class _FakeNVMLError(Exception):
    pass


def _stub_nvml_init_failure(monkeypatch) -> None:
    import vllm.utils.import_utils as import_utils

    def fail_init():
        raise _FakeNVMLError("Driver/library version mismatch")

    monkeypatch.setattr(
        import_utils,
        "import_pynvml",
        lambda: SimpleNamespace(nvmlInit=fail_init),
    )


def test_cuda_platform_plugin_falls_back_to_driver_api_when_nvml_fails(monkeypatch):
    import vllm.platforms as platforms

    _stub_nvml_init_failure(monkeypatch)
    monkeypatch.setattr(os.path, "isfile", lambda _p: False)
    monkeypatch.setattr(os.path, "exists", lambda _p: False)
    monkeypatch.setattr(platforms, "vllm_version_matches_substr", lambda _s: False)
    monkeypatch.setattr(platforms, "_cuda_driver_api_usable", lambda: True)

    assert platforms.cuda_platform_plugin() == "vllm.platforms.cuda.CudaPlatform"


def test_cuda_platform_plugin_skips_driver_api_for_cpu_build(monkeypatch):
    import vllm.platforms as platforms

    _stub_nvml_init_failure(monkeypatch)
    monkeypatch.setattr(os.path, "isfile", lambda _p: False)
    monkeypatch.setattr(os.path, "exists", lambda _p: False)
    monkeypatch.setattr(platforms, "vllm_version_matches_substr", lambda _s: True)
    driver_calls: list[bool] = []
    monkeypatch.setattr(
        platforms,
        "_cuda_driver_api_usable",
        lambda: driver_calls.append(True) or True,
    )

    assert platforms.cuda_platform_plugin() is None
    assert driver_calls == []


def test_cuda_platform_plugin_returns_none_when_driver_api_unusable(monkeypatch):
    import vllm.platforms as platforms

    _stub_nvml_init_failure(monkeypatch)
    monkeypatch.setattr(os.path, "isfile", lambda _p: False)
    monkeypatch.setattr(os.path, "exists", lambda _p: False)
    monkeypatch.setattr(platforms, "vllm_version_matches_substr", lambda _s: False)
    monkeypatch.setattr(platforms, "_cuda_driver_api_usable", lambda: False)

    assert platforms.cuda_platform_plugin() is None


def test_cuda_platform_plugin_jetson_short_circuits_driver_api(monkeypatch):
    import vllm.platforms as platforms

    _stub_nvml_init_failure(monkeypatch)
    monkeypatch.setattr(os.path, "isfile", lambda p: p == "/etc/nv_tegra_release")
    monkeypatch.setattr(os.path, "exists", lambda _p: False)
    driver_calls: list[bool] = []
    monkeypatch.setattr(
        platforms,
        "_cuda_driver_api_usable",
        lambda: driver_calls.append(True) or False,
    )

    assert platforms.cuda_platform_plugin() == "vllm.platforms.cuda.CudaPlatform"
    assert driver_calls == []


def test_cuda_driver_api_usable_subprocess_handling(monkeypatch):
    from vllm.platforms import _cuda_driver_api_usable

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    seen: list[tuple[list[str], dict[str, str]]] = []

    def fake_run_ok(cmd, capture_output, env, timeout):
        seen.append((cmd, env))
        assert capture_output is True
        assert timeout > 0
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run_ok)
    assert _cuda_driver_api_usable() is True
    assert len(seen) == 1
    cmd, env = seen[0]
    assert cmd[:4] == [sys.executable, "-S", "-P", "-c"]
    assert "CUDA_VISIBLE_DEVICES" not in env

    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=1)
    )
    assert _cuda_driver_api_usable() is False

    def raise_timeout(*a, **kw):
        raise subprocess.TimeoutExpired(cmd="probe", timeout=30)

    monkeypatch.setattr(subprocess, "run", raise_timeout)
    assert _cuda_driver_api_usable() is False

    def raise_oserror(*a, **kw):
        raise OSError("spawn failed")

    monkeypatch.setattr(subprocess, "run", raise_oserror)
    assert _cuda_driver_api_usable() is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
