# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Unit tests for `vllm.v1.worker.xpu_model_runner` (XPU worker / CUDA shims)."""

import unittest.mock

import pytest
import torch
from torch._dynamo.variables.torch import TorchInGraphFunctionVariable

from tests.utils import spawn_new_process_for_each_test
from vllm.platforms import current_platform
from vllm.v1.worker.xpu_model_runner import _torch_cuda_wrapper

pytestmark = pytest.mark.skipif(
    not current_platform.is_xpu(), reason="skip for non xpu platform"
)


# Child process: patched torch.cuda must not leak to other tests in the session.
@spawn_new_process_for_each_test
def test_torch_cuda_wrapper_allows_dynamo_handler_registration() -> None:
    """Guard against XPU CUDA shim breaking Torch Dynamo during AOT compile.

    Before the fix, `_torch_cuda_wrapper` assigned
    `torch.cuda.current_stream = torch.xpu.current_stream` (same function object).
    On the first AOT/profile run, Dynamo builds its in-graph handler table and
    registers `torch.cuda.current_stream` and `torch.xpu.current_stream`
    separately; duplicate identity triggers::

        AssertionError: Handler already registered for <function current_stream ...>

    That surfaced as EngineCore failing in `profile_run` / `_get_handlers()`.
    The fix uses distinct shim callables so both can be registered.

    This test replays the post-init state (wrapper applied, patches left on
    `torch.cuda`) and checks that Dynamo's real `_get_handlers()` succeeds.
    """
    # Same entry point as XPUModelRunner.__init__ (patches persist after exit).
    with _torch_cuda_wrapper():
        pass

    # Fresh handler table build, as on first torch.compile / AOT in the worker.
    # Registers torch.cuda.current_stream and torch.xpu.current_stream separately;
    # if they are the same object (pre-fix alias), raises Handler already registered.
    TorchInGraphFunctionVariable._get_handlers.cache_clear()
    TorchInGraphFunctionVariable._get_handlers()


@spawn_new_process_for_each_test
def test_torch_cuda_wrapper_event_is_a_class() -> None:
    """`torch.cuda.Event | None` annotations must evaluate under the shim."""
    with _torch_cuda_wrapper():

        class Prefetcher:  # same annotation as engram.py's `_prefetch_done`
            _prefetch_done: torch.cuda.Event | None = None

        assert isinstance(torch.cuda.Event, type)
        assert Prefetcher.__annotations__["_prefetch_done"] == torch.cuda.Event | None

        orig_new = torch.xpu.Event.__new__
        recorded_kwargs: list[dict[str, object]] = []

        def _spy_new(cls, *args, **kwargs):
            recorded_kwargs.append(kwargs)
            return orig_new(cls, *args, **kwargs)

        with unittest.mock.patch.object(
            torch.xpu.Event, "__new__", staticmethod(_spy_new)
        ):
            event = torch.cuda.Event(blocking=True, external=False)

        assert recorded_kwargs == [{"blocking": True}]
        assert isinstance(event, torch.xpu.Event)
        event.record()
        event.synchronize()
        assert event.query()
