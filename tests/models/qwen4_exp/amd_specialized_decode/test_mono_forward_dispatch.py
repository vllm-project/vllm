# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which steps `Qwen4ExpModel.mono_forward` hands to the --monokernel launches."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm.models.qwen4_exp.amd.model import Qwen4ExpModel


def _model():
    mono = MagicMock()
    mono.plan.return_value = "step"
    mono.forward.return_value = torch.ones(4, 8)
    mono.capture_warmup.return_value = False
    return SimpleNamespace(mono=mono)


def _call(model, input_ids, inputs_embeds=None, intermediate_tensors=None):
    return Qwen4ExpModel.mono_forward(
        model,
        input_ids,
        torch.arange(4),
        intermediate_tensors,
        inputs_embeds,
        None,
        None,
    )


def test_takes_step_with_vision_encoder_inputs_embeds():
    """The multimodal runner passes `inputs_embeds` with the token ids on
    every step; the launches embed the ids themselves and must still run."""
    model = _model()
    ids = torch.arange(4)
    out = _call(model, ids, inputs_embeds=torch.zeros(4, 8))
    assert out is model.mono.forward.return_value
    assert model.mono.forward.call_args.args[1] is ids


@pytest.mark.parametrize(
    "input_ids, intermediate_tensors",
    [(None, None), (torch.arange(4), object())],
    ids=["no-token-ids", "pp-intermediate"],
)
def test_declines(input_ids, intermediate_tensors):
    model = _model()
    out = _call(
        model,
        input_ids,
        inputs_embeds=torch.zeros(4, 8),
        intermediate_tensors=intermediate_tensors,
    )
    assert out is None
    model.mono.forward.assert_not_called()


@pytest.mark.parametrize(
    "arch, name, want",
    [
        ("gfx950:sramecc+:xnack-", None, "gfx950"),
        ("gfx942:sramecc+:xnack-", "AMD_Instinct_MI300X", "gfx942"),
        ("gfx942:sramecc+:xnack-", "AMD_Instinct_MI325X", None),
        ("gfx942:sramecc+:xnack-", "AMD_Instinct_MI300X_HF", None),
        ("gfx942:sramecc+:xnack-", "AMD_Instinct_MI308X", None),
        ("gfx942:sramecc+:xnack-", "AMD_Instinct_MI300A", None),
        ("gfx942:sramecc+:xnack-", "", None),
        ("gfx90a:sramecc+:xnack-", "AMD_Instinct_MI250X", None),
    ],
)
def test_launch_arch_is_gfx950_or_an_mi300x(monkeypatch, arch, name, want):
    """The launches run on gfx950, and on gfx942 only on the GPU they were
    validated on (an MI300X as vllm.platforms.rocm names it): the MI325X and the
    other gfx942 GPUs stay refused. The platform's answers are replaced; gfx950
    does not ask for the device name."""
    from vllm.models.qwen4_exp.amd.specialized_decode import runtime
    from vllm.platforms import current_platform

    def device_name(device_id=0):
        assert name is not None, "gfx950 must not need the device name"
        return name

    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(gcnArchName=arch)
    )
    monkeypatch.setattr(current_platform, "get_device_name", device_name, raising=False)
    assert runtime.launch_arch() == want
