# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sequence-parallel MoE layout tracking in `DeepseekV2Model.forward`."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from vllm.config import ParallelConfig
from vllm.config.compilation import CompilationMode
from vllm.model_executor.models import deepseek_v2 as deepseek_mod

TP_SIZE = 2
HIDDEN_SIZE = 8


class DummyPPGroup:
    world_size = 1
    is_first_rank = True
    is_last_rank = True


class DummyNorm(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, hidden_states, residual=None):
        return hidden_states, residual


class RecordingLayer(nn.Module):
    def __init__(self, use_sequence_parallel_moe, received):
        super().__init__()
        self.use_sequence_parallel_moe = use_sequence_parallel_moe
        self.received = received

    def forward(
        self,
        positions,
        hidden_states,
        residual,
        llama_4_scaling=None,
        input_is_sequence_parallel=False,
    ):
        self.received.append(input_is_sequence_parallel)
        return hidden_states.clone(), hidden_states.clone()


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("sp_flags", "expected_input_sp", "expected_gathers"),
    [
        # first_k_dense_replace: only the second MoE layer receives a shard,
        # and the trailing shard is gathered before the final norm.
        ([False, True, True], [False, False, True], 1),
        # moe_layer_freq > 1: the full layout is restored before the dense
        # layer and again after the last MoE layer.
        ([True, False, True], [False, False, False], 2),
    ],
)
def test_single_token_sequence_parallel_layout(
    monkeypatch, sp_flags, expected_input_sp, expected_gathers
):
    """With one token and TP=2, a full input and a padded shard both have one
    row, so the layout must be tracked rather than inferred from shapes."""
    received: list[bool] = []
    gathers: list[int] = []
    layer_flags = iter(sp_flags)

    def fake_make_layers(num_hidden_layers, layer_fn, prefix):
        layers = [
            RecordingLayer(next(layer_flags), received)
            for _ in range(num_hidden_layers)
        ]
        return 0, num_hidden_layers, nn.ModuleList(layers)

    def fake_all_gather(x, dim):
        gathers.append(x.shape[0])
        return torch.cat([x] * TP_SIZE, dim=dim)

    monkeypatch.setattr(deepseek_mod, "get_pp_group", lambda: DummyPPGroup())
    monkeypatch.setattr(deepseek_mod, "VocabParallelEmbedding", nn.Identity)
    monkeypatch.setattr(deepseek_mod, "RMSNorm", DummyNorm)
    monkeypatch.setattr(deepseek_mod, "make_layers", fake_make_layers)
    monkeypatch.setattr(
        deepseek_mod, "tensor_model_parallel_all_gather", fake_all_gather
    )

    hf_config = SimpleNamespace(
        model_type="deepseek_v3",
        vocab_size=32,
        hidden_size=HIDDEN_SIZE,
        num_hidden_layers=len(sp_flags),
        rms_norm_eps=1e-5,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config),
        quant_config=None,
        parallel_config=ParallelConfig(),
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
    )
    model = deepseek_mod.DeepseekV2Model(vllm_config=vllm_config)

    output = model(
        None, torch.arange(1), None, inputs_embeds=torch.zeros(1, HIDDEN_SIZE)
    )

    assert received == expected_input_sp
    assert gathers == [1] * expected_gathers
    assert output.shape == (1, HIDDEN_SIZE)
