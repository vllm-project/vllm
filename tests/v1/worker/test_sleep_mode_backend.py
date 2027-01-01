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


def _make_sleep_worker(monkeypatch, *, enable_nccl_comm_suspend: bool):
    from types import SimpleNamespace

    from torch import nn

    from vllm.distributed import parallel_state
    from vllm.distributed.device_communicators.base_device_communicator import (
        DeviceCommunicatorBase,
    )
    from vllm.model_executor.model_loader.base_loader import bind_model_loader
    from vllm.v1.worker.gpu_worker import Worker

    calls: list[tuple[str, object]] = []

    class Backend:
        def suspend(self, discardable=()) -> None:
            calls.append(("backend.suspend", set(discardable)))

        def resume(self, tags: list[str] | None = None) -> None:
            calls.append(("backend.resume", tuple(tags) if tags else None))

        def discard(self, tags: tuple[str, ...]) -> None:
            calls.append(("backend.discard", tuple(tags)))

    class FakeComm(DeviceCommunicatorBase):
        def checkpoint_prepare(self) -> None:
            calls.append(("comm.checkpoint_prepare", None))

        def checkpoint_restore(self) -> None:
            calls.append(("comm.checkpoint_restore", None))

        def _suspend_workspaces(self) -> None:
            calls.append(("comms.ws_suspend", None))

        def _resume_workspaces(self) -> None:
            calls.append(("comms.ws_resume", None))

        def _suspend_comm(self) -> None:
            calls.append(("comms.suspend", None))

        def _resume_comm(self) -> None:
            calls.append(("comms.resume", None))

    worker = object.__new__(Worker)
    worker._sleep_mode_backend = Backend()
    model = nn.Module()
    bind_model_loader(
        model,
        SimpleNamespace(
            on_sleep=lambda level: calls.append(("loader.on_sleep", level)),
            on_wake_up=lambda tags: calls.append(
                ("loader.on_wake_up", tuple(tags) if tags else None)
            ),
        ),
    )
    model_config = SimpleNamespace(
        enable_nccl_comm_suspend=enable_nccl_comm_suspend,
        sleep_preserve_parameter_names=(),
    )
    worker.model_runner = SimpleNamespace(extensible_kv_cache=None, model=model)
    worker.model_config = model_config
    worker.get_draft_model = lambda: None  # type: ignore[method-assign]
    worker.vllm_config = SimpleNamespace(
        model_config=model_config,
        kv_transfer_config=None,
    )

    comm = FakeComm.__new__(FakeComm)
    monkeypatch.setattr("torch.accelerator.synchronize", lambda: None)
    monkeypatch.setattr("torch.accelerator.get_memory_info", lambda: (0, 0))
    monkeypatch.setattr(parallel_state, "_device_comms_state", "active")
    monkeypatch.setattr(
        parallel_state,
        "_groups",
        {"tp:0": lambda: SimpleNamespace(device_communicator=comm)},
    )
    return worker, calls, comm


@pytest.mark.parametrize("enable_nccl_comm_suspend", [True, False])
def test_worker_drives_communicator_suspension(monkeypatch, enable_nccl_comm_suspend):
    """Comm walkers run around sleep/wake only when explicitly enabled, and a
    staged wake-up resumes communicators once. The model's loader is told
    before memory is freed and after it is restored."""
    worker, calls, comm = _make_sleep_worker(
        monkeypatch, enable_nccl_comm_suspend=enable_nccl_comm_suspend
    )

    worker.sleep(level=1)
    worker.wake_up(tags=["weights"])
    worker.wake_up(tags=["kv_cache"])

    expected: list[tuple[str, object]] = [
        ("loader.on_sleep", 1),
        ("backend.suspend", set()),
        ("comms.ws_suspend", None),
        ("comms.suspend", None),
        ("backend.resume", ("weights",)),
        ("comms.resume", None),
        ("comms.ws_resume", None),
        ("loader.on_wake_up", ("weights",)),
        ("backend.resume", ("kv_cache",)),
        ("loader.on_wake_up", ("kv_cache",)),
    ]
    if not enable_nccl_comm_suspend:
        expected = [c for c in expected if not c[0].startswith("comms.")]
    assert calls == expected


def test_worker_retries_failed_comm_suspend_and_resume(monkeypatch):
    """Failed suspend/resume transitions stay retryable and reversible via
    the shared `parallel_state` suspension state."""
    from unittest.mock import Mock

    worker, calls, comm = _make_sleep_worker(monkeypatch, enable_nccl_comm_suspend=True)
    suspend = Mock(side_effect=[RuntimeError, None, RuntimeError, None, None])
    resume = Mock(side_effect=[RuntimeError, None, None, RuntimeError, None])
    comm._suspend_comm = suspend  # type: ignore[method-assign]
    comm._resume_comm = resume  # type: ignore[method-assign]

    # Failed suspend -> retry succeeds; repeated sleep skips comms.
    with pytest.raises(RuntimeError):
        worker.sleep(level=1)
    worker.sleep(level=1)
    worker.sleep(level=1)
    assert (suspend.call_count, resume.call_count) == (2, 0)

    # Failed resume -> retry succeeds; second staged wake skips comms.
    with pytest.raises(RuntimeError):
        worker.wake_up(tags=["weights"])
    worker.wake_up(tags=["weights"])
    worker.wake_up(tags=["kv_cache"])
    assert (suspend.call_count, resume.call_count) == (2, 2)

    # Reversals: failed suspend -> wake_up, and failed resume -> sleep.
    with pytest.raises(RuntimeError):
        worker.sleep(level=1)
    worker.wake_up()
    assert (suspend.call_count, resume.call_count) == (3, 3)

    worker.sleep(level=1)
    with pytest.raises(RuntimeError):
        worker.wake_up(tags=["weights"])
    worker.sleep(level=1)
    worker.wake_up()
    assert (suspend.call_count, resume.call_count) == (5, 5)
    assert sum(1 for c in calls if c[0] == "comms.ws_suspend") == 5
    assert sum(1 for c in calls if c[0] == "comms.ws_resume") == 3


@pytest.mark.parametrize(
    ("release_weights", "enable_nccl_comm_suspend"),
    [(True, True), (False, True), (True, False)],
    ids=["weights+nccl", "kv-only+nccl", "weights-no-nccl"],
)
def test_worker_checkpoint_lifecycle_suspends_comms_once_in_lifo_order(
    monkeypatch,
    release_weights: bool,
    enable_nccl_comm_suspend: bool,
):
    """Checkpoint hooks own NCCL suspend/resume in LIFO order around the KV
    connector, including KV-only checkpoints, with no duplicate sleep/wake calls."""
    from types import SimpleNamespace

    worker, calls, comm = _make_sleep_worker(
        monkeypatch, enable_nccl_comm_suspend=enable_nccl_comm_suspend
    )
    kv_group = SimpleNamespace(
        unregister_kv_caches=lambda: None,
        restore_kv_caches=lambda: None,
        checkpoint_prepare=lambda: calls.append(("kv.prepare", None)),
        checkpoint_restore=lambda: calls.append(("kv.restore", None)),
    )
    monkeypatch.setattr("vllm.v1.worker.gpu_worker.has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(
        "vllm.v1.worker.gpu_worker.get_kv_transfer_group", lambda: kv_group
    )

    if release_weights:
        worker.sleep(level=2, suspend_comms=not enable_nccl_comm_suspend)
    else:
        worker.discard(("kv_cache",))
    worker.checkpoint_prepare()
    worker.checkpoint_restore()
    if release_weights:
        worker.wake_up(tags=["weights"])
    worker.wake_up(tags=["kv_cache"])

    expected = [
        ("kv.prepare", None),
        ("comm.checkpoint_prepare", None),
        *(
            [("comms.suspend", None), ("comms.resume", None)]
            if enable_nccl_comm_suspend
            else []
        ),
        ("comm.checkpoint_restore", None),
        ("kv.restore", None),
    ]
    assert [c for c in calls if c[0].startswith(("kv.", "comm.", "comms."))] == expected

    # If checkpoint_prepare fails partway through suspending comms (or after
    # suspending comms), wake_up() still recovers via shared parallel_state.
    if release_weights and enable_nccl_comm_suspend:
        from unittest.mock import Mock

        calls.clear()
        orig_suspend = comm._suspend_comm
        comm._suspend_comm = Mock(side_effect=RuntimeError("suspend failed"))  # type: ignore[method-assign]
        worker.sleep(level=2, suspend_comms=False)
        with pytest.raises(RuntimeError, match="suspend failed"):
            worker.checkpoint_prepare()
        comm._suspend_comm = orig_suspend  # type: ignore[method-assign]
        worker.wake_up()
        worker.wake_up()  # already active -> no-op
        assert [c for c in calls if c[0].startswith(("kv.", "comm.", "comms."))] == [
            ("kv.prepare", None),
            ("comm.checkpoint_prepare", None),
            ("comms.resume", None),
            ("comms.ws_resume", None),
        ]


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


def test_platform_get_mem_allocator_instance(monkeypatch):
    from vllm.device_allocator import get_mem_allocator_instance
    from vllm.platforms import Platform, PlatformEnum

    class OOTPlatform(Platform):
        _enum = PlatformEnum.OOT
        device_type = "oot"

    with pytest.raises(RuntimeError, match="Sleep mode allocator is not available"):
        OOTPlatform.get_mem_allocator_instance()

    allocator = object()

    class CustomPlatform(OOTPlatform):
        @classmethod
        def get_mem_allocator_instance(cls):
            return allocator

    monkeypatch.setattr("vllm.platforms.current_platform", CustomPlatform())
    assert get_mem_allocator_instance() is allocator
    assert CuMemBackend()._get_allocator() is allocator
