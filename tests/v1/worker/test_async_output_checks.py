# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import dataclasses
from contextlib import nullcontext
from unittest.mock import Mock

import pytest
import torch

from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu import async_utils
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from vllm.v1.worker.gpu.sample.output import SamplerOutput


def _sampler_output(sampled, num_sampled):
    fields = {f.name for f in dataclasses.fields(SamplerOutput)}
    kw = {name: None for name in fields}
    kw["sampled_token_ids"] = sampled
    if "num_sampled" in fields:
        kw["num_sampled"] = num_sampled
    if "num_rejected" in fields:
        kw["num_rejected"] = torch.zeros_like(num_sampled)
    return SamplerOutput(**kw)


def _patch_cpu_async(monkeypatch):
    event = Mock()
    monkeypatch.setattr(torch, "Event", lambda **kwargs: event)
    monkeypatch.setattr(async_utils, "stream", lambda *args: nullcontext())
    monkeypatch.setattr(async_utils, "async_copy_to_np", lambda x: x.numpy())
    return event


def test_output_ready_callback_runs_after_copy_sync(monkeypatch):
    calls: list[str] = []
    event = _patch_cpu_async(monkeypatch)
    event.synchronize.side_effect = lambda: calls.append("sync")
    main_stream = Mock()
    copy_stream = Mock()
    sampled = torch.tensor([[7]], dtype=torch.int64)
    num_sampled = torch.tensor([1], dtype=torch.int32)

    out = AsyncOutput(
        ModelRunnerOutput(req_ids=["req"]),
        _sampler_output(sampled, num_sampled),
        num_sampled,
        main_stream=main_stream,
        copy_stream=copy_stream,
        check_ep_fault=False,
        pending_aux_output=None,
        output_ready_callback=lambda: calls.append("check"),
    )

    result = out.get_output()

    assert calls == ["sync", "check"]
    assert result.sampled_token_ids == [[7]]


def test_output_ready_callback_failure_drops_kv_salvage(monkeypatch):
    _patch_cpu_async(monkeypatch)
    main_stream = Mock()
    copy_stream = Mock()
    sampled = torch.tensor([[7]], dtype=torch.int64)
    num_sampled = torch.tensor([1], dtype=torch.int32)
    kv_connector_output = Mock()
    kv_connector_output.is_empty.return_value = False
    model_runner_output = ModelRunnerOutput(req_ids=["req"])
    model_runner_output.kv_connector_output = kv_connector_output

    out = AsyncOutput(
        model_runner_output,
        _sampler_output(sampled, num_sampled),
        num_sampled,
        main_stream=main_stream,
        copy_stream=copy_stream,
        check_ep_fault=False,
        pending_aux_output=None,
        output_ready_callback=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    with pytest.raises(RuntimeError, match="boom"):
        out.get_output()

    assert out.get_kv_connector_output() is None
