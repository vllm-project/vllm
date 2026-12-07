# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the CPU offload runtime factory."""

from unittest.mock import MagicMock

import pytest

import vllm.v1.kv_offload.cpu.engines.torch as torch_engine_module
import vllm.v1.kv_offload.cpu.platforms.factory as platform_module
from vllm.platforms import PlatformEnum, current_platform
from vllm.v1.kv_offload.cpu.engines.factory import CopyEngineFactory
from vllm.v1.kv_offload.cpu.engines.torch import (
    TorchCopyEngine,
    TorchCopyStream,
    TorchEngineConfig,
)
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
    xpu_engine = XPURuntime().create_copy_engine(
        device_to_cpu=True, host_memory_is_pinned=True, page_sizes=[PAGE]
    )
    assert isinstance(xpu_engine, TorchCopyEngine)
    assert xpu_engine.config.share_stream is True

    monkeypatch.setattr(
        torch_engine_module.torch, "Event", lambda enable_timing=False: MagicMock()
    )

    compute_stream = MagicMock(name="compute_stream")
    dedicated_stream = MagicMock(name="dedicated_stream")
    device_module = MagicMock()
    device_module.current_stream.return_value = compute_stream
    # First draw aliases current_stream() (PyTorch XPU NORMAL[31]); must advance.
    device_module.Stream.side_effect = [compute_stream, dedicated_stream]

    shared = TorchCopyEngine(
        TorchEngineConfig(
            device_module=device_module, copy_fn=MagicMock(), share_stream=True
        ),
        device_to_cpu=True,
    )
    s1 = shared.new_stream()
    s2 = shared.new_stream()
    assert isinstance(s1, TorchCopyStream)
    assert isinstance(s2, TorchCopyStream)
    assert s1._stream is dedicated_stream
    assert s2._stream is dedicated_stream
    assert s1._start is not s2._start
    assert s1._end is not s2._end
    assert device_module.Stream.call_count == 2
    s2.wait_for(s1)
    dedicated_stream.wait_event.assert_not_called()
