# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ProjectedParakeet weight loading from a non-dict Mapping.

load_weights accepts either an iterable of (name, tensor) pairs or a
mapping of name -> tensor. A Mapping that is not a dict (e.g.
MappingProxyType) must go through .items(); iterating it directly would
yield bare keys.
"""

from types import MappingProxyType

import torch
from transformers import PreTrainedConfig

from vllm.model_executor.models.parakeet import ProjectedParakeet


def _tiny_projected_parakeet() -> ProjectedParakeet:
    hf_config = PreTrainedConfig(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        num_mel_bins=16,
        projection_hidden_size=16,
        projection_bias=True,
        sampling_rate=16000,
    )
    return ProjectedParakeet(
        hf_config, dtype=torch.float32, llm_hidden_size=24, max_model_len=128
    )


def test_load_weights_accepts_non_dict_mapping(default_vllm_config):
    model = _tiny_projected_parakeet()
    params = dict(model.named_parameters())

    weights = MappingProxyType(
        {
            "sound_projection.linear1.weight": torch.full_like(
                params["projection.linear1.weight"], 0.5
            ),
            "sound_projection.linear2.bias": torch.full_like(
                params["projection.linear2.bias"], -1.25
            ),
        }
    )

    loaded = model.load_weights(weights)

    assert loaded == {"projection.linear1.weight", "projection.linear2.bias"}
    assert torch.all(params["projection.linear1.weight"] == 0.5)
    assert torch.all(params["projection.linear2.bias"] == -1.25)
