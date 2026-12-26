# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`new_d2h_stream()` keeps the D2H copies on the producer stream on RDNA4.

A side stream that waits on the busy stream slows every kernel on that stream
on gfx12 (https://github.com/ROCm/TheRock/issues/9297).
"""

import sys
import types

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.worker.gpu import async_utils


def _fake_platform(monkeypatch, rocm: bool, rdna4: bool) -> None:
    monkeypatch.setattr(
        type(current_platform), "is_rocm", classmethod(lambda cls: rocm)
    )
    monkeypatch.setattr(
        type(current_platform),
        "is_confidential_compute",
        classmethod(lambda cls: False),
    )
    rocm_module = types.ModuleType("vllm.platforms.rocm")
    rocm_module.on_rdna4 = lambda: rdna4
    monkeypatch.setitem(sys.modules, "vllm.platforms.rocm", rocm_module)


@pytest.mark.parametrize(
    ("rocm", "rdna4", "on_current"),
    [(True, True, True), (True, False, False), (False, False, False)],
)
def test_d2h_on_current_stream_only_on_rdna4(monkeypatch, rocm, rdna4, on_current):
    _fake_platform(monkeypatch, rocm, rdna4)
    assert async_utils._d2h_on_current_stream() is on_current


def test_new_d2h_stream_returns_current_stream_on_rdna4(monkeypatch):
    _fake_platform(monkeypatch, rocm=True, rdna4=True)
    sentinel = object()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: sentinel)
    monkeypatch.setattr(
        torch, "Stream", lambda *a, **k: pytest.fail("created a side stream")
    )
    assert async_utils.new_d2h_stream(0) is sentinel


@pytest.mark.skipif(
    not (current_platform.is_rocm() and torch.cuda.is_available()),
    reason="needs a ROCm GPU",
)
def test_new_d2h_stream_on_real_gpu():
    from vllm.platforms.rocm import on_rdna4

    device = torch.device("cuda", torch.accelerator.current_device_index())
    s = async_utils.new_d2h_stream(device)
    main = torch.cuda.current_stream(device)
    assert (s == main) is on_rdna4()
    # The async output pattern: copy on `s` after `s` waits on the main stream.
    x = torch.arange(1024, device=device)
    with torch.cuda.stream(s):
        s.wait_stream(main)
        host = x.to("cpu", non_blocking=True)
        event = torch.cuda.Event()
        event.record(s)
    event.synchronize()
    assert torch.equal(host, torch.arange(1024))
