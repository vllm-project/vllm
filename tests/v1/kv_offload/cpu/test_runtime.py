# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the CPU offload runtime factory."""

from unittest.mock import MagicMock

import pytest

import vllm.v1.kv_offload.cpu.engines.torch as torch_engine_module
import vllm.v1.kv_offload.cpu.platforms.factory as platform_module
import vllm.v1.kv_offload.cpu.platforms.xpu as xpu_module
from vllm.platforms import PlatformEnum, current_platform
from vllm.v1.kv_offload.cpu.engines.factory import CopyEngineFactory
from vllm.v1.kv_offload.cpu.engines.torch import TorchCopyEngine, TorchCopyStream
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


def test_xpu_copy_engine_shares_single_non_default_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """XPU shares one non-default stream per engine and skips wait_event."""
    compute_stream = MagicMock(name="compute_stream")
    store_stream = MagicMock(name="store_stream")
    load_stream = MagicMock(name="load_stream")
    fake_xpu = MagicMock()
    fake_xpu.current_stream.return_value = compute_stream
    # First draw aliases current_stream() (PyTorch XPU NORMAL[31]); must advance.
    fake_xpu.Stream.side_effect = [compute_stream, store_stream, load_stream]
    monkeypatch.setattr(xpu_module.torch, "xpu", fake_xpu)
    monkeypatch.setattr(
        torch_engine_module.torch, "Event", lambda enable_timing=False: MagicMock()
    )

    runtime = XPURuntime()
    store_engine = runtime.create_copy_engine(
        device_to_cpu=True, host_memory_is_pinned=True, page_sizes=[PAGE]
    )
    load_engine = runtime.create_copy_engine(
        device_to_cpu=False, host_memory_is_pinned=True, page_sizes=[PAGE]
    )

    s1 = store_engine.new_stream()
    s2 = store_engine.new_stream()
    assert isinstance(s1, TorchCopyStream)
    assert isinstance(s2, TorchCopyStream)
    assert s1._stream is store_stream
    assert s2._stream is store_stream
    assert fake_xpu.Stream.call_count == 2
    s2.wait_for(s1)
    store_stream.wait_event.assert_not_called()

    # A separate direction's engine draws its own independent stream.
    l1 = load_engine.new_stream()
    assert isinstance(l1, TorchCopyStream)
    assert l1._stream is load_stream
    assert fake_xpu.Stream.call_count == 3

    # If the second draw still matches current_stream(), fail loudly.
    fake_xpu.Stream.side_effect = [compute_stream, compute_stream]
    broken_engine = runtime.create_copy_engine(
        device_to_cpu=True, host_memory_is_pinned=True, page_sizes=[PAGE]
    )
    with pytest.raises(AssertionError):
        broken_engine.new_stream()
