# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from pathlib import Path

import pytest
import torch

from vllm.config import ModelConfig, VllmConfig
from vllm.model_executor.models.llama import LlamaForCausalLM
from vllm.model_executor.models.registry import ModelRegistry
from vllm.v1.worker.cpu.standalone_model_runner import StandaloneCPUModelRunner


class TokenValuesTestModel(LlamaForCausalLM):
    token_value_names = ("confidence", "frame")


def test_standalone_runner_refuses_token_values(tmp_path: Path, monkeypatch):
    """The standalone CPU runner does not carry `token_values`, so it refuses a
    model that declares columns at startup rather than drop them."""
    monkeypatch.setattr(ModelRegistry, "models", ModelRegistry.models.copy())
    ModelRegistry.register_model("TokenValuesTestModel", TokenValuesTestModel)
    hf_config = {
        "model_type": "llama",
        "architectures": ["TokenValuesTestModel"],
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "max_position_embeddings": 512,
        "vocab_size": 64,
    }
    (tmp_path / "config.json").write_text(json.dumps(hf_config))
    model_config = ModelConfig(
        model=str(tmp_path), skip_tokenizer_init=True, max_model_len=512
    )
    assert model_config.token_value_names == ("confidence", "frame")

    with pytest.raises(NotImplementedError, match="token_values is not supported"):
        StandaloneCPUModelRunner(
            VllmConfig(model_config=model_config), torch.device("cpu")
        )
