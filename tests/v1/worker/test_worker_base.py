# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from vllm.v1.worker import worker_base
from vllm.v1.worker.worker_base import (
    WorkerBase,
    WorkerWrapperBase,
    cuda_graph_capture_hooks,
)

pytestmark = pytest.mark.skip_global_cleanup


class ExtensionA:
    events: list[str]

    def init_worker_extension(self):
        self.events.append("init-a")

    def destroy_worker_extension(self):
        self.events.append("destroy-a")

    def before_cuda_graph_capture(self):
        self.events.append("before-a")

    def after_cuda_graph_capture(self):
        self.events.append("after-a")


class ExtensionB: ...


class FailingExtension:
    def destroy_worker_extension(self):
        raise RuntimeError("destroy failed")


class FailingBeforeCaptureExtension:
    events: list[str]
    fail_before: bool

    def before_cuda_graph_capture(self):
        self.events.append("before-fail")
        if self.fail_before:
            raise RuntimeError("before failed")

    def after_cuda_graph_capture(self):
        self.events.append("after-fail")


class AfterOnlyCaptureExtension:
    events: list[str]

    def after_cuda_graph_capture(self):
        self.events.append("after-only")


class BeforeOnlyCaptureExtension:
    events: list[str]

    def before_cuda_graph_capture(self):
        self.events.append("before-only")


@pytest.fixture
def make_wrapper(monkeypatch):
    # Fresh worker class per test, since extension injection mutates its bases.
    class Worker(WorkerBase):
        def __init__(self, **_kwargs):
            self.events: list[str] = []

        def init_device(self):
            self.events.append("device")

        def shutdown(self):
            self.events.append("shutdown")

    classes = {
        cls.__name__: cls
        for cls in (
            Worker,
            ExtensionA,
            ExtensionB,
            FailingExtension,
            FailingBeforeCaptureExtension,
            AfterOnlyCaptureExtension,
            BeforeOnlyCaptureExtension,
        )
    }
    monkeypatch.setattr(worker_base, "resolve_obj_by_qualname", classes.__getitem__)
    monkeypatch.setattr(
        worker_base,
        "worker_receiver_cache_from_config",
        lambda *_args, **_kwargs: None,
    )

    def make(extension: str) -> WorkerWrapperBase:
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                worker_cls="Worker", worker_extension_cls=extension
            ),
            enable_trace_function_call_for_thread=lambda: None,
        )
        wrapper = WorkerWrapperBase()
        wrapper.init_worker([{"vllm_config": config}])
        wrapper.init_device()
        return wrapper

    return make


def test_worker_extension_hooks_follow_configured_class(make_wrapper):
    for extension, expected in (
        ("ExtensionA", ["device", "init-a", "destroy-a", "shutdown"]),
        ("ExtensionB", ["device", "shutdown"]),
        ("ExtensionA", ["device", "init-a", "destroy-a", "shutdown"]),
    ):
        wrapper = make_wrapper(extension)
        wrapper.shutdown()
        assert wrapper.worker.events == expected


def test_failing_destroy_hook_is_logged_not_raised(make_wrapper, caplog_vllm):
    wrapper = make_wrapper("FailingExtension")
    wrapper.shutdown()
    assert wrapper.worker.events == ["device", "shutdown"]
    assert "Worker extension destroy hook failed" in caplog_vllm.text


def test_cuda_graph_capture_hooks_follow_configured_class(make_wrapper):
    for extension, expected in (
        ("ExtensionA", ["before-a", "capture", "after-a"]),
        ("ExtensionB", ["capture"]),
        ("", ["capture"]),
        ("ExtensionA", ["before-a", "capture", "after-a"]),
    ):
        wrapper = make_wrapper(extension)
        wrapper.worker.events.clear()
        with cuda_graph_capture_hooks(wrapper.worker):
            wrapper.worker.events.append("capture")
        assert wrapper.worker.events == expected


def test_cuda_graph_capture_hooks_run_after_on_capture_error(make_wrapper):
    wrapper = make_wrapper("ExtensionA")
    wrapper.worker.events.clear()

    with (
        pytest.raises(RuntimeError, match="capture boom"),
        cuda_graph_capture_hooks(wrapper.worker),
    ):
        wrapper.worker.events.append("capture")
        raise RuntimeError("capture boom")

    # Depth is restored, so a later capture phase still fires both hooks.
    with cuda_graph_capture_hooks(wrapper.worker):
        wrapper.worker.events.append("recapture")

    assert wrapper.worker.events == [
        "before-a",
        "capture",
        "after-a",
        "before-a",
        "recapture",
        "after-a",
    ]


def test_cuda_graph_capture_hooks_skip_after_when_before_fails(make_wrapper):
    wrapper = make_wrapper("FailingBeforeCaptureExtension")
    wrapper.worker.events.clear()
    wrapper.worker.fail_before = True

    with (
        pytest.raises(RuntimeError, match="before failed"),
        cuda_graph_capture_hooks(wrapper.worker),
    ):
        wrapper.worker.events.append("capture")

    assert wrapper.worker.events == ["before-fail"]

    wrapper.worker.fail_before = False
    with cuda_graph_capture_hooks(wrapper.worker):
        wrapper.worker.events.append("capture")

    assert wrapper.worker.events == [
        "before-fail",
        "before-fail",
        "capture",
        "after-fail",
    ]


def test_cuda_graph_capture_hooks_support_single_sided_extensions(make_wrapper):
    after_wrapper = make_wrapper("AfterOnlyCaptureExtension")
    after_wrapper.worker.events.clear()
    with (
        pytest.raises(ValueError, match="inner error"),
        cuda_graph_capture_hooks(after_wrapper.worker),
    ):
        after_wrapper.worker.events.append("capture")
        raise ValueError("inner error")
    assert after_wrapper.worker.events == ["capture", "after-only"]

    before_wrapper = make_wrapper("BeforeOnlyCaptureExtension")
    before_wrapper.worker.events.clear()
    with cuda_graph_capture_hooks(before_wrapper.worker):
        before_wrapper.worker.events.append("capture")
    assert before_wrapper.worker.events == ["before-only", "capture"]


def test_cuda_graph_capture_hooks_nested_reentrancy(make_wrapper):
    wrapper = make_wrapper("ExtensionA")
    wrapper.worker.events.clear()

    with cuda_graph_capture_hooks(wrapper.worker):
        wrapper.worker.events.append("outer-start")
        with cuda_graph_capture_hooks(wrapper.worker):
            wrapper.worker.events.append("inner")
        wrapper.worker.events.append("outer-end")

    with (
        pytest.raises(RuntimeError, match="inner boom"),
        cuda_graph_capture_hooks(wrapper.worker),
        cuda_graph_capture_hooks(wrapper.worker),
    ):
        raise RuntimeError("inner boom")

    with cuda_graph_capture_hooks(wrapper.worker):
        wrapper.worker.events.append("after-recovery")

    assert wrapper.worker.events == [
        "before-a",
        "outer-start",
        "inner",
        "outer-end",
        "after-a",
        "before-a",
        "after-a",
        "before-a",
        "after-recovery",
        "after-a",
    ]
