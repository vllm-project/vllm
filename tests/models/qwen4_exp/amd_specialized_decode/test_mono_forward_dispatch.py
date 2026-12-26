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
