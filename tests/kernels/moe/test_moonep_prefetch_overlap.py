# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU scheduling tests for MoonEP planning-time weight prefetch."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe.prepare_finalize import moonep


class _BaseBuffer:
    def __init__(self, mode):
        self.mode = mode
        self.trace = []
        self.plan = object()

    def _dispatch(self, x, weights, ids, counts, *, after_planning_hook=None):
        self.trace.append("planned")
        if after_planning_hook is not None and self.mode != "ignored":
            after_planning_hook(self.plan)
            if self.mode == "duplicate":
                after_planning_hook(self.plan)
        self.trace.append("transfer")
        if self.mode == "dispatch error":
            raise RuntimeError(self.mode)
        plan = object() if self.mode == "different" else self.plan
        return x, weights.flatten(), torch.tensor([0, len(x)], dtype=torch.int32), plan

    def prefetch_weight(self, plan, *, async_finish=False, **weights):
        assert plan is self.plan
        self.trace.append("launch" if async_finish else "sync")
        if self.mode == "prefetch error":
            raise RuntimeError(self.mode)
        if self.mode == "no event":
            return None

        def publish():
            for w in weights.values():
                w[1].copy_(w[0])

        if async_finish:
            return publish
        publish()

    def wait_event(self, event):
        self.trace.append("wait")
        if self.mode == "wait error":
            raise RuntimeError(self.mode)
        event()

    def combine(self, plan, hidden_nvsh, route_weights_nvs):
        assert plan is self.plan and route_weights_nvs is None
        return hidden_nvsh, None, None


class _Buffer(_BaseBuffer):
    def dispatch(self, x, weights, ids, counts, *, after_planning_hook=None):
        return self._dispatch(
            x, weights, ids, counts, after_planning_hook=after_planning_hook
        )


class _Legacy(_BaseBuffer):
    def dispatch(self, x, weights, ids, counts):
        return self._dispatch(x, weights, ids, counts)


class _SyncOnly(_Buffer):
    def prefetch_weight(self, plan, **weights):
        assert "async_finish" not in weights
        return super().prefetch_weight(plan, **weights)


def _layer(monkeypatch, buf):
    monkeypatch.setattr(moonep, "dbo_enabled", lambda: buf.mode == "dbo")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: buf)
    pool = SimpleNamespace(get=lambda n: (n, buf))
    fulls = [torch.tensor([[[v]], [[0]]], dtype=torch.bfloat16) for v in (2, 3, 4)]
    layout = moonep.MoonEPExpertWeightLayout(*fulls, 1)
    return moonep.MoonEPPrepareAndFinalize(pool, 2, 1, 1, layout)


def _run(layer):
    x = torch.ones((2, 1), dtype=torch.bfloat16)
    ids = torch.zeros((2, 1), dtype=torch.int32)
    weights = torch.ones((2, 1))
    hidden, *_ = layer.prepare(
        x, weights, ids, 1, None, False, SimpleNamespace(quant_dtype=None)
    )
    # An async fake only writes the slots when the consumer stream joins.
    for projection in layer.weight_layout[:3]:
        torch.testing.assert_close(projection[1], projection[0])
    layer.finalize(
        torch.empty_like(x),
        hidden,
        weights,
        ids,
        False,
        moonep.TopKWeightAndReduceNoOP(),
    )


_OVERLAP = ["planned", "launch", "transfer", "wait"]
_SYNC = ["planned", "transfer", "sync"]


@pytest.mark.parametrize(
    "backend,mode,expected",
    [
        (_Buffer, "overlap", _OVERLAP),
        (_Buffer, "dbo", _SYNC),
        (_Buffer, "ignored", _SYNC),
        (_Legacy, "legacy", _SYNC),
        (_SyncOnly, "sync only", _SYNC),
    ],
)
def test_prefetch_schedule(monkeypatch, backend, mode, expected):
    buf = backend(mode)
    for layer in (_layer(monkeypatch, buf), _layer(monkeypatch, buf)):
        buf.plan = object()
        _run(layer)
        assert buf.trace == expected
        buf.trace.clear()


@pytest.mark.parametrize(
    "mode,match,expected",
    [
        ("dispatch error", "dispatch error", _OVERLAP),
        ("different", "different dispatch plan", _OVERLAP),
        ("duplicate", "repeated", ["planned", "launch", "wait"]),
        ("prefetch error", "prefetch error", ["planned", "launch"]),
        ("no event", "no event", ["planned", "launch"]),
        ("wait error", "wait error", _OVERLAP),
    ],
)
def test_prefetch_failure_never_retries(monkeypatch, mode, match, expected):
    buf = _Buffer(mode)
    layer = _layer(monkeypatch, buf)
    with pytest.raises(RuntimeError, match=match):
        _run(layer)
    assert buf.trace == expected
    assert layer._plan is None and layer._cu_seqlens is None
