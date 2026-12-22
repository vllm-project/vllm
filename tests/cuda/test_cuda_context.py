# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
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

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(platform_interface, "_assigned_physical_gpu_ids", [1])
    monkeypatch.setenv(NvmlCudaPlatform.device_control_env_var, "0,1")
    monkeypatch.setattr(
        NvmlCudaPlatform,
        "device_control_id_to_physical_device_id",
        classmethod(lambda _cls, device_id: int(device_id)),
    )
    monkeypatch.setattr(pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlShutdown", lambda: None)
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
    NvmlCudaPlatform.clear_device_capability_cache()

    try:
        capability = NvmlCudaPlatform.get_device_capability(device_id=1)

        assert capability is not None
        assert capability.to_int() == 90
        assert seen_indices == [1]
    finally:
        NvmlCudaPlatform.clear_device_capability_cache()


def _stub_nvml(monkeypatch) -> dict[str, int]:
    """Stub NVML to report SM 9.0 and count init/shutdown pairs.

    Pins `NvmlCudaPlatform` rather than the `CudaPlatform` alias: that alias is
    `NonNvmlCudaPlatform` where NVML is unavailable, and that class reads
    `torch.cuda` instead, which needs a real device.
    """
    from vllm.platforms.cuda import NvmlCudaPlatform, pynvml

    calls = {"init": 0, "shutdown": 0}

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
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
    NvmlCudaPlatform.clear_device_capability_cache()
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
        NvmlCudaPlatform.clear_device_capability_cache()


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
        NvmlCudaPlatform.clear_device_capability_cache()


def test_get_device_capability_uses_torch_after_cuda_init(monkeypatch):
    """Post-init capability queries must use torch, not NVML.

    On heterogeneous GPU systems with default CUDA_DEVICE_ORDER=FASTEST_FIRST,
    NVML index 0 (PCI bus order) can differ from cuda:0. Once CUDA is
    initialized, torch is authoritative for visible ordinals and NVML must not
    be consulted.
    """
    from vllm.platforms.cuda import NvmlCudaPlatform, pynvml

    def fail_nvml(*_args, **_kwargs):
        raise AssertionError("NVML must not be called once CUDA is initialized")

    seen_ordinals: list[int] = []
    torch_caps = {0: (10, 3), 1: (12, 0)}

    def record_torch_cap(device_id: int) -> tuple[int, int]:
        seen_ordinals.append(device_id)
        return torch_caps[device_id]

    monkeypatch.setenv(NvmlCudaPlatform.device_control_env_var, "1,0")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", record_torch_cap)
    monkeypatch.setattr(pynvml, "nvmlInit", fail_nvml)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetHandleByIndex", fail_nvml)
    NvmlCudaPlatform.clear_device_capability_cache()

    try:
        cap0 = NvmlCudaPlatform.get_device_capability(0)
        cap1 = NvmlCudaPlatform.get_device_capability(1)

        assert cap0 is not None
        assert (cap0.major, cap0.minor) == (10, 3)
        assert NvmlCudaPlatform.is_device_capability_family(100, device_id=0)
        assert cap1 is not None
        assert (cap1.major, cap1.minor) == (12, 0)
        # Ordinals are passed directly to torch without NVML remapping, and
        # subsequent queries hit the post-init cache.
        assert seen_ordinals == [0, 1]
    finally:
        NvmlCudaPlatform.clear_device_capability_cache()


def test_get_device_capability_pre_init_cache_does_not_shadow_post_init(monkeypatch):
    """A pre-init NVML cache entry must not shadow the post-init torch answer."""
    from vllm.platforms.cuda import NvmlCudaPlatform, pynvml

    cuda_initialized = False
    torch_calls = 0

    def fake_torch_cap(device_id: int) -> tuple[int, int]:
        nonlocal torch_calls
        torch_calls += 1
        assert device_id == 0
        return (10, 3)

    monkeypatch.delenv(NvmlCudaPlatform.device_control_env_var, raising=False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: cuda_initialized)
    monkeypatch.setattr(torch.cuda, "get_device_capability", fake_torch_cap)
    monkeypatch.setattr(pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlShutdown", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetHandleByIndex", lambda idx: idx)
    # NVML index 0 is RTX PRO 4000 (12.0); cuda:0 is GB300 (10.3).
    monkeypatch.setattr(
        pynvml, "nvmlDeviceGetCudaComputeCapability", lambda _h: (12, 0)
    )
    NvmlCudaPlatform.clear_device_capability_cache()

    try:
        pre_init = NvmlCudaPlatform.get_device_capability(0)
        assert pre_init is not None
        assert (pre_init.major, pre_init.minor) == (12, 0)
        assert torch_calls == 0

        cuda_initialized = True
        post_init = NvmlCudaPlatform.get_device_capability(0)
        assert post_init is not None
        assert (post_init.major, post_init.minor) == (10, 3)
        assert torch_calls == 1

        # Cached post-init lookup should not call torch again until cache_clear.
        assert NvmlCudaPlatform.get_device_capability(0) == post_init
        assert torch_calls == 1

        NvmlCudaPlatform.clear_device_capability_cache()
        assert NvmlCudaPlatform.get_device_capability(0) == post_init
        assert torch_calls == 2
    finally:
        NvmlCudaPlatform.clear_device_capability_cache()


def test_get_device_name_and_total_memory_use_torch_after_cuda_init(monkeypatch):
    """Post-init name and total memory queries must also use torch, not NVML."""
    from types import SimpleNamespace

    from vllm.platforms.cuda import NvmlCudaPlatform, pynvml

    cuda_initialized = False

    monkeypatch.delenv(NvmlCudaPlatform.device_control_env_var, raising=False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: cuda_initialized)
    monkeypatch.setattr(pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlShutdown", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetHandleByIndex", lambda idx: idx)
    monkeypatch.setattr(
        pynvml, "nvmlDeviceGetName", lambda _h: "NVIDIA RTX PRO 4000 Blackwell"
    )
    monkeypatch.setattr(
        pynvml,
        "nvmlDeviceGetMemoryInfo",
        lambda _h: SimpleNamespace(total=20 * 1024**3),
    )

    assert NvmlCudaPlatform.get_device_name(0) == "NVIDIA RTX PRO 4000 Blackwell"
    assert NvmlCudaPlatform.get_device_total_memory(0) == 20 * 1024**3

    def fail_nvml(*_args, **_kwargs):
        raise AssertionError("NVML must not be called once CUDA is initialized")

    cuda_initialized = True
    monkeypatch.setattr(pynvml, "nvmlInit", fail_nvml)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _d: "NVIDIA GB300")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _d: SimpleNamespace(total_memory=288 * 1024**3),
    )

    assert NvmlCudaPlatform.get_device_name(0) == "NVIDIA GB300"
    assert NvmlCudaPlatform.get_device_total_memory(0) == 288 * 1024**3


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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
