# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import pytest
import torch
from safetensors.torch import save_file

HIDDEN, FEATURES, MEMORY = 8, 4, 6


@pytest.fixture
def mingru_probe(tmp_path):
    """A probe directory in the minGRU checkpoint format."""
    generator = torch.Generator().manual_seed(0)

    def randn(*shape):
        return torch.randn(*shape, generator=generator)

    tensors = {
        "input_norm.weight": torch.rand(HIDDEN, generator=generator),
        "feature.weight": randn(FEATURES, HIDDEN),
        "feature.bias": randn(FEATURES),
        "memory.input_norm.weight": torch.rand(FEATURES, generator=generator),
        "memory.gate.weight": randn(MEMORY, FEATURES),
        "memory.gate.bias": randn(MEMORY),
        "memory.candidate.weight": randn(MEMORY, FEATURES),
        "memory.candidate.bias": randn(MEMORY),
        "readout.weight": randn(1, MEMORY),
        "readout.bias": randn(1),
    }
    save_file(tensors, str(tmp_path / "probe.safetensors"))
    config = {
        "format_version": 1,
        "architecture": "mingru",
        "weights": "probe.safetensors",
        "tap_ids": ["layer.1.input"],
        "outputs": [{"name": "cyber_offense", "score_type": "logit"}],
        "hidden_size": HIDDEN,
        "feature_size": FEATURES,
        "memory_size": MEMORY,
        "input_dtype": "bfloat16",
        "compute_dtype": "bfloat16",
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    return tmp_path
