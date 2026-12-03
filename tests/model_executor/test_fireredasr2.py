# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.model_executor.models import qwen3 as qwen3_mod
from vllm.model_executor.models.fireredasr2 import (
    FireRedASR2ForConditionalGeneration,
    FireRedASR2Model,
)
from vllm.model_executor.models.interfaces import SupportsEagle3

NUM_DECODER_LAYERS = 28  # FireRedASR2-LLM's Qwen2-7B decoder


class AddOneLayer(nn.Module):
    def forward(self, positions, hidden_states, residual):
        del positions
        residual = torch.zeros_like(hidden_states) if residual is None else residual
        return hidden_states + 1, residual


class AddResidualNorm(nn.Module):
    def forward(self, hidden_states, residual):
        return hidden_states + residual, None


def _fireredasr2_with_stub_decoder() -> FireRedASR2ForConditionalGeneration:
    """FireRedASR2 on a stub decoder: each layer adds 1, so layer i gets x + i."""
    backbone = qwen3_mod.Qwen3Model.__new__(qwen3_mod.Qwen3Model)
    nn.Module.__init__(backbone)
    backbone.start_layer = 0
    backbone.end_layer = NUM_DECODER_LAYERS
    backbone.layers = nn.ModuleList(AddOneLayer() for _ in range(NUM_DECODER_LAYERS))
    backbone.norm = AddResidualNorm()
    backbone.do_not_compile = True

    decoder = qwen3_mod.Qwen3ForCausalLM.__new__(
        qwen3_mod.Qwen3ForCausalLM  # type: ignore[type-abstract]  # protocol attrs unset
    )
    nn.Module.__init__(decoder)
    decoder.model = backbone

    inner = FireRedASR2Model.__new__(FireRedASR2Model)
    nn.Module.__init__(inner)
    inner.decoder = decoder

    model = FireRedASR2ForConditionalGeneration.__new__(
        FireRedASR2ForConditionalGeneration  # type: ignore[type-abstract]  # protocol attrs unset
    )
    nn.Module.__init__(model)
    model.model = inner
    # What _mark_composite_model(language_targets=Qwen3ForCausalLM) records.
    model._language_model_names = ("model.decoder",)
    return model


@pytest.mark.cpu_test
def test_fireredasr2_returns_eagle3_aux_hidden_states(monkeypatch):
    model = _fireredasr2_with_stub_decoder()
    monkeypatch.setattr(
        qwen3_mod,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )

    # supports_eagle3() would narrow to a class: nn.Module is Any to mypy
    assert isinstance(model, SupportsEagle3)
    layers = model.get_eagle3_default_aux_hidden_state_layers()
    assert layers == (2, 14, 25)
    model.set_aux_hidden_state_layers(layers)
    assert model.model.decoder.model.aux_hidden_state_layers == layers

    x = torch.tensor([[1.0, 2.0]])
    output, aux_hidden_states = model(
        input_ids=None, positions=torch.tensor([0]), inputs_embeds=x
    )

    torch.testing.assert_close(output, x + NUM_DECODER_LAYERS)
    assert len(aux_hidden_states) == len(layers)
    for layer, aux in zip(layers, aux_hidden_states):
        torch.testing.assert_close(aux, x + layer)
