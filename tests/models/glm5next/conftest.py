# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
from transformers import Glm5NextTextConfig


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory) -> str:
    """A one-layer GLM-5.3-Flash config; the layer needs no checkpoint."""
    path = tmp_path_factory.mktemp("glm5next")
    config = Glm5NextTextConfig(
        hidden_size=256, num_hidden_layers=1, layer_types=["linear_attention"]
    )
    config.architectures = ["Glm5NextForCausalLM"]
    config.save_pretrained(path)
    return str(path)
