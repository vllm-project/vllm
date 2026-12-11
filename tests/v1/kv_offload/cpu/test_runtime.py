# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the CPU offload runtime factory."""

from unittest.mock import MagicMock

import pytest

import vllm.v1.kv_offload.cpu.platforms.factory as platform_module
from vllm.platforms import PlatformEnum, current_platform
from vllm.v1.kv_offload.cpu.engines.factory import CopyEngineFactory
from vllm.v1.kv_offload.cpu.engines.torch import TorchCopyEngine
from vllm.v1.kv_offload.cpu.platforms.base import RuntimeCapabilities
from vllm.v1.kv_offload.cpu.platforms.cuda import CudaRuntime
from vllm.v1.kv_offload.cpu.platforms.factory import UnsupportedRuntime
from vllm.v1.kv_offload.cpu.platforms.rocm import RocmRuntime
from vllm.v1.kv_offload.cpu.platforms.xpu import XPURuntime

PAGE = 0x100


@pytest.mark.parametrize(
    "platform,expected,caps",
    [
        (
            PlatformEnum.CUDA,
            CudaRuntime,
            RuntimeCapabilities(cpu_offload=True, shared_region=True, async_init=True),
        ),
        (
            PlatformEnum.ROCM,
            RocmRuntime,
            RuntimeCapabilities(
                cpu_offload=True, shared_region=True, host_registration_limit=True
            ),
        ),
        (
            PlatformEnum.XPU,
            XPURuntime,
            RuntimeCapabilities(cpu_offload=True, shared_region=True, async_init=True),
        ),
        # TPU is deliberately not registered: CPU offloading is unsupported.
        (PlatformEnum.TPU, UnsupportedRuntime, RuntimeCapabilities()),
        (PlatformEnum.CPU, UnsupportedRuntime, RuntimeCapabilities()),
    ],
    ids=["cuda", "rocm", "xpu", "tpu", "cpu"],
)
def test_runtime_selection_and_capabilities(
    monkeypatch, platform, expected, caps
) -> None:
    monkeypatch.setattr(current_platform, "_enum", platform)

    runtime = platform_module.get_device_runtime()

    assert isinstance(runtime, expected)
    assert runtime.capabilities == caps


def test_copy_engine_factory_selects_torch() -> None:
    assert CopyEngineFactory.get_engine("torch") is TorchCopyEngine
    with pytest.raises(ValueError, match="Unknown copy mechanism"):
        CopyEngineFactory.get_engine("missing")


def test_unsupported_runtime_rejects_copy_engine() -> None:
    with pytest.raises(RuntimeError, match="not implemented"):
        UnsupportedRuntime().create_copy_engine(
            device_to_cpu=True,
            host_memory_is_pinned=True,
            page_sizes=[PAGE],
        )


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="descriptor buffers need an accelerator",
)
def test_descriptor_buffers_use_platform_pointer_dtype() -> None:
    """XPU's DMA op requires uint64 for addresses and sizes; CUDA uses int64."""
    engine = platform_module.get_device_runtime().create_copy_engine(
        device_to_cpu=False,
        host_memory_is_pinned=True,
        page_sizes=[PAGE],
    )
    assert isinstance(engine, TorchCopyEngine)
    src, dst, sizes = engine.new_batch(4).payload
    assert src.dtype == engine.ptr_dtype
    assert dst.dtype == engine.ptr_dtype
    assert sizes.dtype == engine.ptr_dtype


@pytest.mark.parametrize(
    ("mem_total", "no_system_mem_limit", "expected"),
    [
        # mem - mem/64 - 1.5 GiB.
        pytest.param(
            1536 << 30, "N\n", (1536 << 30) - (24 << 30) - (3 << 29), id="large-node"
        ),
        # Below twice the reserve the limit is halved instead.
        pytest.param(2 << 30, "N\n", ((2 << 30) - (32 << 20)) >> 1, id="small-node"),
        pytest.param(1536 << 30, "Y\n", None, id="limit-disabled"),
        pytest.param(
            1536 << 30, None, (1536 << 30) - (24 << 30) - (3 << 29), id="no-amdgpu"
        ),
    ],
)
def test_rocm_kfd_system_mem_limit(
    monkeypatch, tmp_path, mem_total, no_system_mem_limit, expected
):
    import vllm.v1.kv_offload.cpu.platforms.rocm as rocm_platform

    param = tmp_path / "no_system_mem_limit"
    if no_system_mem_limit is not None:
        param.write_text(no_system_mem_limit)
    monkeypatch.setattr(rocm_platform, "_KFD_NO_SYSTEM_MEM_LIMIT", str(param))
    monkeypatch.setattr(
        rocm_platform.psutil, "virtual_memory", lambda: MagicMock(total=mem_total)
    )

    assert rocm_platform._kfd_system_mem_limit() == expected


@pytest.mark.parametrize(
    ("registered_gib", "expected"),
    [
        pytest.param(70, None, id="fits"),
        pytest.param(71, 70 << 30, id="over"),
        pytest.param(0, None, id="nothing-registered"),
    ],
)
def test_rocm_host_registration_over_limit(monkeypatch, registered_gib, expected):
    import vllm.v1.kv_offload.cpu.platforms.rocm as rocm_platform

    # 150 GiB limit, 8 workers x 10 GiB headroom: 70 GiB of registrations fit.
    monkeypatch.setattr(rocm_platform, "_kfd_system_mem_limit", lambda: 150 << 30)
    over = RocmRuntime().host_registration_over_limit(registered_gib << 30, 8)

    if expected is None:
        assert over is None
    else:
        assert over is not None
        assert over.budget_bytes == expected
        assert "amdkfd system memory limit of 150.0 GiB" in over.reason
        assert over.remedy == "boot with amdgpu.no_system_mem_limit=1"
    assert CudaRuntime().host_registration_over_limit(registered_gib << 30, 8) is None
