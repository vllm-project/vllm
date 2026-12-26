# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for the sleep-mode backend abstraction (RFC #34303).

These cover the registry/factory contract and worker dispatch. They do not
touch CUDA - the `cumem` suspend/resume path is exercised end-to-end on GPU
in `tests/basic_correctness/memory/`.
"""

import pytest

from vllm.device_allocator.sleep_mode_backend import (
    CuMemBackend,
    SleepModeBackend,
    SleepModeBackendFactory,
)


def test_cumem_is_the_default_registered_backend():
    backend_cls = SleepModeBackendFactory.get_backend_class("cumem")
    assert backend_cls is CuMemBackend
    assert issubclass(backend_cls, SleepModeBackend)
    assert CuMemBackend.is_supported() is True
    # Constructing a backend must not touch the GPU; only suspend/resume do.
    assert isinstance(CuMemBackend(), CuMemBackend)


@pytest.mark.parametrize("enable_nccl_comm_suspend", [True, False])
def test_worker_drives_communicator_suspension(monkeypatch, enable_nccl_comm_suspend):
    """Comm walkers run around sleep/wake only when explicitly enabled. The
    model's loader is told before memory is freed and after it is restored."""
    from types import SimpleNamespace

    from torch import nn

    from vllm.model_executor.model_loader.base_loader import bind_model_loader
    from vllm.v1.worker.gpu_worker import Worker

    calls: list[tuple[str, object]] = []

    class Backend:
        def suspend(self, discardable=()) -> None:
            calls.append(("backend.suspend", set(discardable)))

        def resume(self, tags: list[str] | None = None) -> None:
            calls.append(("backend.resume", tuple(tags) if tags else None))

    worker = object.__new__(Worker)
    worker._sleep_mode_backend = Backend()
    model = nn.Module()
    bind_model_loader(
        model,
        SimpleNamespace(
            on_sleep=lambda level: calls.append(("loader.on_sleep", level)),
            on_wake_up=lambda tags: calls.append(("loader.on_wake_up", tuple(tags))),
        ),
    )
    worker.model_runner = SimpleNamespace(extensible_kv_cache=None, model=model)
    worker.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(enable_nccl_comm_suspend=enable_nccl_comm_suspend)
    )

    monkeypatch.setattr("torch.accelerator.synchronize", lambda: None)
    monkeypatch.setattr("torch.accelerator.get_memory_info", lambda: (0, 0))
    monkeypatch.setattr(
        "vllm.v1.worker.gpu_worker.suspend_device_comms",
        lambda: calls.append(("comms.suspend", None)),
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu_worker.resume_device_comms",
        lambda: calls.append(("comms.resume", None)),
    )

    worker.sleep(level=1)
    worker.wake_up(tags=["weights"])

    expected: list[tuple[str, object]] = [
        ("loader.on_sleep", 1),
        ("backend.suspend", set()),
        ("comms.suspend", None),
        ("backend.resume", ("weights",)),
        ("comms.resume", None),
        ("loader.on_wake_up", ("weights",)),
    ]
    if not enable_nccl_comm_suspend:
        expected = [c for c in expected if not c[0].startswith("comms.")]
    assert calls == expected


def test_unknown_backend_raises():
    with pytest.raises(ValueError, match="Unsupported sleep-mode backend"):
        SleepModeBackendFactory.get_backend_class("does-not-exist")


def test_duplicate_registration_raises():
    with pytest.raises(ValueError, match="already registered"):
        SleepModeBackendFactory.register_backend(
            "cumem",
            "vllm.device_allocator.sleep_mode_backend",
            "CuMemBackend",
        )


def test_third_party_backend_registration_and_resolution():
    """A plugin registers a backend by name; the factory resolves it lazily."""
    name = "_pytest_dummy_backend"
    try:
        SleepModeBackendFactory.register_backend(
            name,
            "tests.v1.worker.test_sleep_mode_backend",
            "DummyBackend",
        )
        resolved = SleepModeBackendFactory.get_backend_class(name)
        assert resolved is DummyBackend
        assert resolved.is_supported() is True
    finally:
        SleepModeBackendFactory._registry.pop(name, None)


class DummyBackend(SleepModeBackend):
    """A no-GPU backend used to exercise registration in CPU tests."""

    def suspend(self, discardable=()) -> None:
        pass

    def resume(self, tags: list[str] | None = None) -> None:
        pass


def test_backend_graph_pool_offload(monkeypatch):
    from types import SimpleNamespace

    from vllm.compilation import cudagraph_pool
    from vllm.config import CUDAGraphMode, VllmConfig
    from vllm.device_allocator.cumem import CuMemAllocator
    from vllm.platforms import current_platform
    from vllm.v1.worker.gpu_worker import Worker

    created = []

    class DeviceAllocator(CuMemAllocator):
        def _create_graph_pool(self):
            pool = SimpleNamespace(id=(1, 2))
            created.append(pool)
            return pool, object()

    class DeviceBackend(CuMemBackend):
        def __init__(self):
            self.allocator = DeviceAllocator()

        @classmethod
        def supports_graph_offload(cls):
            return True

        def _get_allocator(self):
            return self.allocator

    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: False)
    assert not CuMemBackend.supports_graph_offload()
    assert not DummyBackend.supports_graph_offload()
    monkeypatch.setitem(
        SleepModeBackendFactory._registry, "device", lambda: DeviceBackend
    )
    config = object.__new__(VllmConfig)
    config.model_config = SimpleNamespace(
        enable_sleep_mode=True,
        sleep_mode_offload_cudagraph=True,
        sleep_mode_backend="device",
    )
    config.compilation_config = SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL)
    selected: list[tuple[int, int]] = []
    monkeypatch.setattr(cudagraph_pool, "set_graph_pool_id", selected.append)
    default = (3, 4)
    config.model_config.sleep_mode_offload_cudagraph = False
    assert not config.use_cumem_cudagraph_pool
    config.model_config.sleep_mode_offload_cudagraph = True
    config.model_config.sleep_mode_backend = "cumem"
    assert not config.use_cumem_cudagraph_pool
    config.model_config.sleep_mode_backend = "device"
    assert config.use_cumem_cudagraph_pool
    with (
        cudagraph_pool.capture_outside_cumem_pool(),
        cudagraph_pool.capture_pool(default, config) as pool,
    ):
        assert pool == default
    assert "sleep_mode_backend" not in vars(config)

    with (
        pytest.raises(RuntimeError, match="capture failed"),
        cudagraph_pool.capture_pool(default, config) as pool,
    ):
        assert pool == (1, 2)
        allocator = config.sleep_mode_backend.graph_pool_allocator()
        assert allocator.current_tag == "cudagraph"
        raise RuntimeError("capture failed")
    assert allocator.current_tag == allocator.default_tag
    with cudagraph_pool.capture_pool(default, config) as pool:
        assert pool == (1, 2)
    assert len(created) == 1
    assert selected == [default, (1, 2), (1, 2)]

    worker = object.__new__(Worker)
    worker._sleep_mode_backend = None
    worker.vllm_config = config
    assert worker.sleep_mode_backend.graph_pool_allocator() is allocator
