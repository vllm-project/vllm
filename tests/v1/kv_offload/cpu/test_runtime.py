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
_SOCKET_0 = frozenset({0, 1, 2, 3, 8, 9})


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
            RuntimeCapabilities(cpu_offload=True),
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
        pytest.param(1536 << 30, "Y\n", None, id="limit-disabled"),
        pytest.param(
            1536 << 30, None, (1536 << 30) - (24 << 30) - (3 << 29), id="no-amdgpu"
        ),
    ],
)
def test_rocm_host_registration_budget(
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

    # 10 GiB of the limit is left for each worker's other host allocations.
    budget = RocmRuntime().host_registration_budget(8)
    assert budget == (None if expected is None else expected - 8 * (10 << 30))
    assert CudaRuntime().host_registration_budget(8) is None


@pytest.mark.parametrize(
    ("nodes", "single_socket", "expected"),
    [
        ([0, 1, 2], False, [_SOCKET_0, _SOCKET_0, frozenset({4, 5, 6, 7, 10})]),
        ([-1, -1], True, [_SOCKET_0, _SOCKET_0]),
        ([-1, -1], False, None),
        (None, False, None),
    ],
)
def test_rocm_device_socket_cpus(monkeypatch, nodes, single_socket, expected):
    # Nodes 0 and 1 are on one socket, whose CPUs are not contiguous.
    import vllm.v1.kv_offload.cpu.platforms.rocm as rocm_platform

    first, second = "0-3,8-9\n", "4-7,10\n"
    lists = {
        "node/node0": [first, first],
        "node/node1": [first],
        "node/node2": [second],
        "cpu": [first] if single_socket else [first, second],
    }

    class FakePath:
        def __init__(self, path):
            self.root = path.removeprefix("/sys/devices/system/")

        def glob(self, pattern):
            assert pattern.endswith("/topology/package_cpus_list")
            return (MagicMock(read_text=lambda t=t: t) for t in lists[self.root])

    monkeypatch.setattr(rocm_platform, "Path", FakePath)
    monkeypatch.setattr(
        rocm_platform,
        "current_platform",
        MagicMock(get_all_device_numa_nodes=lambda: nodes),
    )
    assert RocmRuntime().device_socket_cpus() == expected
    assert CudaRuntime().device_socket_cpus() is None
