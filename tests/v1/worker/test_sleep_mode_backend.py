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

    worker = object.__new__(Worker)
    worker._sleep_mode_backend = Backend()
    worker._device_comms_state = "active"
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
    return worker, calls


@pytest.mark.parametrize("enable_nccl_comm_suspend", [True, False])
def test_worker_drives_communicator_suspension(monkeypatch, enable_nccl_comm_suspend):
    """Comm walkers run around sleep/wake only when explicitly enabled, and a
    staged wake-up resumes communicators once. The model's loader is told
    before memory is freed and after it is restored."""
    worker, calls = _make_sleep_worker(
        monkeypatch, enable_nccl_comm_suspend=enable_nccl_comm_suspend
    )

    worker.sleep(level=1)
    worker.wake_up(tags=["weights"])
    worker.wake_up(tags=["kv_cache"])

    expected: list[tuple[str, object]] = [
        ("loader.on_sleep", 1),
        ("backend.suspend", set()),
        ("comms.suspend", None),
        ("backend.resume", ("weights",)),
        ("comms.resume", None),
        ("loader.on_wake_up", ("weights",)),
        ("backend.resume", ("kv_cache",)),
        ("loader.on_wake_up", ("kv_cache",)),
    ]
    if not enable_nccl_comm_suspend:
        expected = [c for c in expected if not c[0].startswith("comms.")]
    assert calls == expected


def test_worker_retries_failed_comm_suspend_and_resume(monkeypatch):
    """Failed suspend/resume transitions leave comms neither active nor
    suspended, so both retries and fallback reversal (sleep -> wake_up or
    wake_up -> sleep) re-invoke the communicator walker."""
    worker, calls = _make_sleep_worker(monkeypatch, enable_nccl_comm_suspend=True)

    def scripted(name: str, outcomes: list[bool]):
        steps = iter(enumerate(outcomes, start=1))

        def fn() -> None:
            idx, should_fail = next(steps)
            calls.append((name, idx))
            if should_fail:
                raise RuntimeError(f"{name} failure")

        return fn

    monkeypatch.setattr(
        "vllm.v1.worker.gpu_worker.suspend_device_comms",
        scripted("comms.suspend", [True, False, True, False, False]),
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu_worker.resume_device_comms",
        scripted("comms.resume", [True, False, False, True, False]),
    )

    # Failed suspend -> retried sleep succeeds; repeated sleep skips comms.
    with pytest.raises(RuntimeError, match="suspend failure"):
        worker.sleep(level=1)
    worker.sleep(level=1)
    worker.sleep(level=1)

    # Failed resume -> retried wake_up succeeds; second partial wake skips.
    with pytest.raises(RuntimeError, match="resume failure"):
        worker.wake_up(tags=["weights"])
    worker.wake_up(tags=["weights"])
    worker.wake_up(tags=["kv_cache"])

    # Failed suspend -> fallback wake_up still resumes partially suspended comms.
    with pytest.raises(RuntimeError, match="suspend failure"):
        worker.sleep(level=1)
    worker.wake_up()

    # Failed resume -> fallback sleep still re-suspends partially resumed comms.
    worker.sleep(level=1)
    with pytest.raises(RuntimeError, match="resume failure"):
        worker.wake_up(tags=["weights"])
    worker.sleep(level=1)
    worker.wake_up()

    assert [c for c in calls if c[0].startswith("comms.")] == [
        ("comms.suspend", 1),
        ("comms.suspend", 2),
        ("comms.resume", 1),
        ("comms.resume", 2),
        ("comms.suspend", 3),
        ("comms.resume", 3),
        ("comms.suspend", 4),
        ("comms.resume", 4),
        ("comms.suspend", 5),
        ("comms.resume", 5),
    ]


@pytest.mark.parametrize(
    ("release_weights", "enable_nccl_comm_suspend", "expected"),
    [
        pytest.param(
            True,
            True,
            [
                ("loader.on_sleep", 2),
                ("kv.unregister", None),
                ("backend.suspend", set()),
                ("kv.checkpoint_prepare", None),
                ("dist.checkpoint_prepare", True),
                ("dist.checkpoint_restore", True),
                ("kv.checkpoint_restore", None),
                ("backend.resume", ("weights",)),
                ("loader.on_wake_up", ("weights",)),
                ("backend.resume", ("kv_cache",)),
                ("kv.restore", None),
                ("loader.on_wake_up", ("kv_cache",)),
            ],
            id="weights+nccl",
        ),
        pytest.param(
            False,
            True,
            [
                ("kv.unregister", None),
                ("backend.discard", ("kv_cache",)),
                ("kv.checkpoint_prepare", None),
                ("dist.checkpoint_prepare", True),
                ("dist.checkpoint_restore", True),
                ("kv.checkpoint_restore", None),
                ("backend.resume", ("kv_cache",)),
                ("kv.restore", None),
                ("loader.on_wake_up", ("kv_cache",)),
            ],
            id="kv-only+nccl",
        ),
        pytest.param(
            True,
            False,
            [
                ("loader.on_sleep", 2),
                ("kv.unregister", None),
                ("backend.suspend", set()),
                ("kv.checkpoint_prepare", None),
                ("dist.checkpoint_prepare", False),
                ("dist.checkpoint_restore", False),
                ("kv.checkpoint_restore", None),
                ("backend.resume", ("weights",)),
                ("loader.on_wake_up", ("weights",)),
                ("backend.resume", ("kv_cache",)),
                ("kv.restore", None),
                ("loader.on_wake_up", ("kv_cache",)),
            ],
            id="weights-no-nccl",
        ),
    ],
)
def test_worker_checkpoint_lifecycle_suspends_comms_once_in_lifo_order(
    monkeypatch,
    release_weights: bool,
    enable_nccl_comm_suspend: bool,
    expected: list[tuple[str, object]],
):
    """Checkpoint prepare suspends NCCL after the KV connector and restore
    resumes NCCL before the KV connector and wake_up, with no duplicate
    sleep/wake communicator calls."""
    from types import SimpleNamespace

    worker, calls = _make_sleep_worker(
        monkeypatch, enable_nccl_comm_suspend=enable_nccl_comm_suspend
    )
    kv_group = SimpleNamespace(
        unregister_kv_caches=lambda: calls.append(("kv.unregister", None)),
        checkpoint_prepare=lambda: calls.append(("kv.checkpoint_prepare", None)),
        checkpoint_restore=lambda: calls.append(("kv.checkpoint_restore", None)),
        restore_kv_caches=lambda: calls.append(("kv.restore", None)),
    )
    monkeypatch.setattr("vllm.v1.worker.gpu_worker.has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(
        "vllm.v1.worker.gpu_worker.get_kv_transfer_group", lambda: kv_group
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu_worker.checkpoint_prepare_distributed_state",
        lambda *, suspend_comms=False: calls.append(
            ("dist.checkpoint_prepare", suspend_comms)
        ),
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu_worker.checkpoint_restore_distributed_state",
        lambda *, resume_comms=False: calls.append(
            ("dist.checkpoint_restore", resume_comms)
        ),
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
