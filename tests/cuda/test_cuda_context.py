# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import os
from concurrent.futures import ThreadPoolExecutor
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


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA not available")
@pytest.mark.parametrize("keep_env_var", [True, False])
@create_new_process_for_each_test("spawn")
def test_total_memory_matches_cuda(keep_env_var):
    """On a MIG device, this must not be the memory of the parent GPU."""
    if not keep_env_var:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    cuda_memory = torch.cuda.get_device_properties(0).total_memory
    # On a full GPU, NVML also counts the memory reserved by the driver.
    expected = pytest.approx(cuda_memory, rel=0.05)
    assert current_platform.get_device_total_memory() == expected


@pytest.mark.parametrize(
    "visible_devices",
    [
        pytest.param("MIG-gpu0-slot1,MIG-gpu0-slot2", id="same-gpu"),
        pytest.param("MIG-gpu0-slot0,MIG-gpu1-slot0", id="same-slot"),
        pytest.param("MIG-gpu0-slot1,GPU-1", id="slot-equals-gpu-index"),
    ],
)
def test_mig_devices_resolve_to_their_own_slice(monkeypatch, visible_devices):
    """NVML indexes a MIG device by its slot, which is not a GPU index."""
    from types import SimpleNamespace

    import vllm.platforms.interface as platform_interface
    from vllm.platforms.cuda import NvmlCudaPlatform, pynvml

    # Handle -> (index, parent GPU, memory)
    devices = {
        "MIG-gpu0-slot0": (0, "GPU-0", 16),
        "MIG-gpu0-slot1": (1, "GPU-0", 17),
        "MIG-gpu0-slot2": (2, "GPU-0", 18),
        "MIG-gpu1-slot0": (0, "GPU-1", 19),
        "GPU-0": (0, "GPU-0", 140),
        "GPU-1": (1, "GPU-1", 141),
    }
    monkeypatch.setattr(platform_interface, "_assigned_physical_gpu_ids", None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible_devices)
    for name, fake in {
        "nvmlInit": lambda: None,
        "nvmlShutdown": lambda: None,
        "nvmlDeviceGetHandleByUUID": lambda uuid: uuid,
        "nvmlDeviceGetIndex": lambda h: devices[h][0],
        "nvmlDeviceGetCount": lambda: 2,
        "nvmlDeviceGetHandleByIndex": ["GPU-0", "GPU-1"].__getitem__,
        "nvmlDeviceGetDeviceHandleFromMigDeviceHandle": lambda h: devices[h][1],
        "nvmlDeviceGetName": {"GPU-0": "name-0", "GPU-1": "name-1"}.__getitem__,
        "nvmlDeviceGetCudaComputeCapability": {
            "GPU-0": (9, 0),
            "GPU-1": (9, 1),
        }.__getitem__,
        "nvmlDeviceGetMemoryInfo": lambda h: SimpleNamespace(total=devices[h][2]),
        "nvmlDeviceGetMigMode": lambda h: [int(h == "GPU-0")] * 2,
    }.items():
        monkeypatch.setattr(pynvml, name, fake)

    platform = NvmlCudaPlatform
    get_capability = platform.get_device_capability.__wrapped__
    for device_id, uuid in enumerate(visible_devices.split(",")):
        _, parent, memory = devices[uuid]
        gpu_index = devices[parent][0]
        assert platform.logical_device_id_to_visible_device_id(device_id) == device_id
        assert platform.get_device_total_memory(device_id) == memory
        assert platform.get_device_name(device_id) == f"name-{gpu_index}"
        assert get_capability(platform, device_id) == (9, gpu_index)


@pytest.mark.parametrize(("visible_devices", "device_id"), [("", 1), ("0", 0)])
def test_unnamed_mig_devices_of_one_gpu(monkeypatch, visible_devices, device_id):
    """Without a MIG UUID, the ID is a CUDA ordinal, not a GPU index."""
    from types import SimpleNamespace

    import vllm.platforms.cuda as cuda_platform
    import vllm.platforms.interface as platform_interface

    monkeypatch.setattr(platform_interface, "_assigned_physical_gpu_ids", None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible_devices)
    for name, fake in {
        "nvmlInit": lambda: None,
        "nvmlShutdown": lambda: None,
        "nvmlDeviceGetCount": lambda: 1,
        "nvmlDeviceGetHandleByIndex": ["GPU-0"].__getitem__,
        "nvmlDeviceGetMigMode": lambda _handle: [1, 1],
        "nvmlDeviceGetMemoryInfo": lambda _handle: SimpleNamespace(total=140),
        "nvmlDeviceGetName": {"GPU-0": "name-0"}.__getitem__,
    }.items():
        monkeypatch.setattr(cuda_platform.pynvml, name, fake)
    monkeypatch.setattr(
        cuda_platform, "cuda_get_device_properties", lambda _device, _names: (32,)
    )

    platform = cuda_platform.NvmlCudaPlatform
    assert platform.get_device_total_memory(device_id) == 32
    assert platform.get_device_name(device_id) == "name-0"


@pytest.mark.parametrize("device_ids", [[1, 0], ["GPU-b", "MIG-a"]])
def test_device_ids_sharing_a_physical_id_stay_distinct(monkeypatch, device_ids):
    """A MIG slot can equal a GPU index, so physical IDs may collide."""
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
    # MIG-a is in slot 1 of GPU 0, and GPU-b is GPU 1.
    monkeypatch.setattr(
        pynvml, "nvmlDeviceGetIndex", {"MIG-a": 1, "GPU-b": 1}.__getitem__
    )

    args = EngineArgs(model="m", device_ids=device_ids)
    platform_interface.set_assigned_physical_gpu_ids(
        args._resolve_device_ids(), args._resolve_visible_device_ids()
    )

    assert platform.logical_device_id_to_visible_device_id(0) == 1
    assert platform.logical_device_id_to_visible_device_id(1) == 0


def test_mig_uuid_needs_env_var_with_several_gpus(monkeypatch):
    """Without the env var, a MIG slot could select a device of another GPU."""
    import vllm.platforms.cuda as cuda_platform
    from vllm.engine.arg_utils import EngineArgs

    platform = cuda_platform.NvmlCudaPlatform()
    monkeypatch.setattr("vllm.engine.arg_utils.current_platform", platform)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr("torch.cuda._device_count_nvml", lambda: 2)
    # Skip the cache, so that other tests do not see the fake count.
    uncached_count = cuda_platform._cuda_device_count_stateless.__wrapped__
    monkeypatch.setattr(cuda_platform, "_cuda_device_count_stateless", uncached_count)

    args = EngineArgs(model="m", device_ids=["MIG-a"])
    with pytest.raises(ValueError, match="to select MIG devices by UUID"):
        args._resolve_device_ids()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
