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


def test_platform_graph_pool_offload(monkeypatch):
    from types import SimpleNamespace

    import vllm.config.vllm as vllm_config_mod
    import vllm.device_allocator as device_allocator_mod
    from vllm.compilation import cudagraph_pool
    from vllm.config import CUDAGraphMode, VllmConfig
    from vllm.device_allocator.cumem import CuMemAllocator
    from vllm.platforms.interface import Platform, PlatformEnum
    from vllm.v1.worker.gpu_worker import Worker

    created: list[object] = []
    sleep_calls: list[object] = []

    class DeviceAllocator(CuMemAllocator):
        def _create_graph_pool(self):
            pool = SimpleNamespace(id=(1, len(created) + 1))
            created.append(pool)
            return pool, object()

        def sleep(self, offload_tags=None, discardable=()):
            sleep_calls.append((offload_tags, tuple(discardable)))

    allocator = DeviceAllocator()

    class DevicePlatform(Platform):
        _enum = PlatformEnum.OOT
        device_type = "device"

        def get_mem_allocator_instance(self):
            return allocator

        def supports_sleep_mode_graph_offload(self, vllm_config: VllmConfig) -> bool:
            return (
                vllm_config.parallel_config.pipeline_parallel_size == 1
                and vllm_config.compilation_config.cudagraph_mode
                == CUDAGraphMode.FULL_DECODE_ONLY
            )

    config = object.__new__(VllmConfig)
    config.model_config = None
    config.compilation_config = SimpleNamespace(
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY
    )
    config.parallel_config = SimpleNamespace(pipeline_parallel_size=1)

    platform = DevicePlatform()
    with pytest.raises(RuntimeError, match="DevicePlatform"):
        Platform.get_mem_allocator_instance(platform)
    assert not Platform.supports_sleep_mode_graph_offload(platform, config)

    for mod in (device_allocator_mod, vllm_config_mod, cudagraph_pool):
        monkeypatch.setattr(mod, "current_platform", platform)

    assert not config.use_cumem_cudagraph_pool
    config.model_config = SimpleNamespace(
        enable_sleep_mode=True,
        sleep_mode_offload_cudagraph=True,
        sleep_mode_backend="other",
    )
    assert not config.use_cumem_cudagraph_pool
    config.model_config.sleep_mode_backend = "cumem"
    config.parallel_config.pipeline_parallel_size = 2
    assert not config.use_cumem_cudagraph_pool
    config.parallel_config.pipeline_parallel_size = 1
    assert config.use_cumem_cudagraph_pool

    selected: list[tuple[int, int]] = []
    monkeypatch.setattr(cudagraph_pool, "set_graph_pool_id", selected.append)
    default = (3, 4)
    with (
        cudagraph_pool.capture_outside_cumem_pool(),
        cudagraph_pool.capture_pool(default, config) as pool,
    ):
        assert pool == default
    assert not created

    with (
        pytest.raises(RuntimeError, match="capture failed"),
        cudagraph_pool.capture_pool(default, config) as pool,
    ):
        assert pool == (1, 1) and allocator.current_tag == "cudagraph"
        raise RuntimeError("capture failed")
    assert allocator.current_tag == allocator.default_tag

    with cudagraph_pool.capture_pool(default, config) as pool:
        assert pool == (1, 1)
    allocator.allocator_and_pools["cudagraph"].clear()
    with cudagraph_pool.capture_pool(default, config) as pool:
        assert pool == (1, 2)
    assert len(created) == 2 and selected == [default, (1, 1), (1, 1), (1, 2)]

    worker = object.__new__(Worker)
    worker._sleep_mode_backend = None
    worker.vllm_config = config
    assert worker.sleep_mode_backend._get_allocator() is allocator
    worker.sleep_mode_backend.suspend()
    assert sleep_calls == [(("weights", "runtime", "cudagraph"), ())]
