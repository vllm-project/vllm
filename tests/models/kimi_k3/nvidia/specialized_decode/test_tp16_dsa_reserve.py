# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP16 sparse attention scratch allocation for the specialized backend."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from vllm.models.kimi_k3.nvidia.specialized_decode.runtime.providers import (
    _reserve_tp16_trtllm,
)
from vllm.v1.attention.backends.mla import flashinfer_mla_sparse as fi


@pytest.mark.parametrize("width", [24, 36])
def test_tp16_reserve_before_capture(monkeypatch, width):
    runtime = NS(tp=16, dcp=16, q=6, hybrid=None)
    impl = NS(use_prims_ts=True)
    kernels = {6: "prims_ts", 24: "trtllm", width: "trtllm", 48: "prims_ts"}
    backend = NS(impl=impl, kernels=kernels, heads=128, device="cuda:0")
    size, workspace, counters = Mock(return_value=1234), Mock(), Mock()
    monkeypatch.setattr(fi, "_required_workspace_bytes", size)
    monkeypatch.setattr(fi, "_get_workspace_buffer", workspace)
    monkeypatch.setattr(fi, "_reserve_kv_counters", counters)
    _reserve_tp16_trtllm(runtime, NS(fi=backend, heads=6))
    size.assert_called_once_with(16, 6, width)
    workspace.assert_called_once_with("cuda:0", 1234)
    counters.assert_called_once_with("cuda:0", width, 128)


def test_tp16_skip_unused_backend(monkeypatch):
    workspace, counters = Mock(), Mock()
    monkeypatch.setattr(fi, "_get_workspace_buffer", workspace)
    monkeypatch.setattr(fi, "_reserve_kv_counters", counters)
    runtime = NS(tp=16, dcp=16, q=6, hybrid=None)
    backend = NS(impl=NS(use_prims_ts=True), kernels={24: "prims_ts"})
    core = NS(fi=backend)
    _reserve_tp16_trtllm(runtime, NS(fi=None))
    _reserve_tp16_trtllm(runtime, core)
    backend.kernels[24] = "trtllm"
    for key, value in (("tp", 8), ("dcp", 8), ("q", 8), ("hybrid", object())):
        _reserve_tp16_trtllm(NS(**{**vars(runtime), key: value}), core)
    backend.impl.use_prims_ts = False
    _reserve_tp16_trtllm(runtime, core)
    workspace.assert_not_called()
    counters.assert_not_called()
