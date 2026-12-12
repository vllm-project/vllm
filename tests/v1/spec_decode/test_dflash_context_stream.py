# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DFlash speculator's optional context side stream (`_context_stream`): the
FULL graph's context step forks to a side stream only while capturing, only for a
draft model that offers `context_overlap(num_reqs)` and says yes, and only for a
speculator whose context anchor publishes nothing; the step's event is then handed
to the model's `defer_context_join`. Stock drafters (no hook) are unchanged. CPU
only: the CUDA stream and event objects are stand-ins."""

import contextlib
from types import SimpleNamespace

import pytest
import torch

from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator


class _Stream:
    def __init__(self, device=None):
        self.device, self.waited = device, 0

    def wait_stream(self, other):
        self.waited += 1


class _Event:
    recorded = None

    def record(self, stream):
        self.recorded = stream


def _speculator(model, cls=DFlashSpeculator):
    spec = cls.__new__(cls)
    spec.model = model
    spec.device = torch.device("cpu")
    spec._context_side_stream = None
    return spec


@pytest.fixture
def capturing(monkeypatch):
    state = {"on": True}
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state["on"])
    monkeypatch.setattr(torch.cuda, "Stream", _Stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: _Stream())
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    return state


def test_stock_model_keeps_serial_context_step(capturing):
    assert _speculator(SimpleNamespace())._context_stream(4) is None


def test_hooked_model_forks_while_capturing(capturing):
    asked = []
    model = SimpleNamespace(context_overlap=lambda n: asked.append(n) or n <= 9)
    spec = _speculator(model)
    side = spec._context_stream(4)
    assert isinstance(side, _Stream) and side.waited == 1
    assert spec._context_stream(4) is side  # one side stream, re-forked per graph
    assert side.waited == 2
    assert spec._context_stream(10) is None
    capturing["on"] = False
    assert spec._context_stream(4) is None  # eager: never forks
    assert asked == [4, 4, 10]


def test_publishing_anchor_never_forks(capturing):
    class Anchored(DFlashSpeculator):
        def prepare_context_anchor(self, num_reqs, query_start_loc, num_rejected):
            pass

    model = SimpleNamespace(context_overlap=lambda n: True)
    assert _speculator(model, Anchored)._context_stream(4) is None


def test_graph_forward_hands_the_event_to_the_model(capturing, monkeypatch):
    joined, order = [], []
    model = SimpleNamespace(
        context_overlap=lambda n: True,
        defer_context_join=lambda ev: joined.append(ev),
    )
    spec = _speculator(model)
    spec._aux_staging = None
    spec._num_rejected = None
    spec.supports_decode_metadata_update = False
    spec.target_input_buffers = SimpleNamespace(query_start_loc=None)
    monkeypatch.setattr(spec, "_num_graph_context_tokens", lambda n: 2 * n, False)
    monkeypatch.setattr(
        spec, "_precompute_context_kv", lambda lo, hi: order.append((lo, hi)), False
    )
    spec._prepare_graph_forward(3, None)
    assert order == [(0, 6)]
    (event,) = joined
    assert event.recorded is spec._context_side_stream

    # Without the hook: the same work, no event.
    joined.clear()
    order.clear()
    spec.model = SimpleNamespace(defer_context_join=lambda ev: joined.append(ev))
    spec._prepare_graph_forward(3, None)
    assert order == [(0, 6)] and not joined
