# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the CPU offload runtime factory."""

import pytest

import vllm.v1.kv_offload.cpu.platforms.factory as platform_module
from vllm.platforms import PlatformEnum, current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.v1.kv_offload.cpu.engines.factory import CopyEngineFactory
from vllm.v1.kv_offload.cpu.engines.torch import TorchCopyEngine
from vllm.v1.kv_offload.cpu.platforms.base import RuntimeCapabilities
from vllm.v1.kv_offload.cpu.platforms.cuda import CudaRuntime, swap_blocks_batch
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


@pytest.mark.skipif(not HAS_TRITON, reason="requires Triton")
@pytest.mark.parametrize(
    "copy_sizes,uses_triton",
    [
        ([2048, 1024], True),
        ([2048] * 16 + [32 * 1024], False),
        ([2048] * 16 + [508], False),
    ],
    ids=["all_small", "one_large", "one_unaligned"],
)
def test_mixed_copy_sizes_share_one_load_path(copy_sizes, uses_triton) -> None:
    """One large or unaligned size keeps every load of the engine on DMA."""
    copy_fn = CudaRuntime()._select_copy_fn(
        device_to_cpu=False,
        host_memory_is_pinned=True,
        page_sizes=[32 * 1024],
        copy_sizes=copy_sizes,
    )
    assert (getattr(copy_fn, "func", None) is swap_blocks_batch) == uses_triton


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
            copy_sizes=[PAGE],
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
        copy_sizes=[PAGE],
    )
    assert isinstance(engine, TorchCopyEngine)
    src, dst, sizes = engine.new_batch(4).payload
    assert src.dtype == engine.ptr_dtype
    assert dst.dtype == engine.ptr_dtype
    assert sizes.dtype == engine.ptr_dtype
