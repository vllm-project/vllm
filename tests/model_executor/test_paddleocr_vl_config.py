# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PaddleOCR-VL config handling for `--trust-remote-code`.

The upstream remote-code `PaddleOCRVLConfig` keeps the language-model fields
flat on the top-level object (its `sub_configs` only declares `vision_config`),
while the in-tree transformers config nests them under `text_config`. Model
construction must work with both layouts.
"""

import json
from pathlib import Path

import pytest
import torch
from transformers import (
    PaddleOCRTextConfig,
    PaddleOCRVisionConfig,
    PaddleOCRVLConfig,
    PreTrainedConfig,
)

from vllm.config import (
    DeviceConfig,
    LoadConfig,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.models.paddleocr_vl import (
    PaddleOCRVLForConditionalGeneration,
)

pytestmark = pytest.mark.cpu_test


class _RemoteVisionConfig(PaddleOCRVisionConfig):
    model_type = "paddleocr_vl"


class _RemotePaddleOCRVLConfig(PreTrainedConfig):
    """Mirror of the upstream remote-code config: flat, no `text_config`."""

    model_type = "paddleocr_vl"
    sub_configs = {"vision_config": _RemoteVisionConfig}

    def __init__(self, vision_config=None, **kwargs):
        super().__init__(**kwargs)
        self.vision_config = (
            _RemoteVisionConfig(**vision_config)
            if isinstance(vision_config, dict)
            else _RemoteVisionConfig()
        )
        for key, value in kwargs.items():
            setattr(self, key, value)


def _flat_config_kwargs() -> dict:
    return dict(
        vocab_size=100,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=32,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        tie_word_embeddings=False,
        vision_config={
            "hidden_size": 8,
            "patch_size": 2,
            "spatial_merge_size": 1,
            "num_channels": 3,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "intermediate_size": 16,
            "image_size": 32,
        },
    )


def test_remote_flat_config_has_no_text_config() -> None:
    """Guard the premise: the remote layout returns itself from get_text_config."""
    config = _RemotePaddleOCRVLConfig(**_flat_config_kwargs())
    assert not hasattr(config, "text_config")
    assert config.get_text_config() is config


def test_get_text_config_flattens_remote_layout() -> None:
    config = _RemotePaddleOCRVLConfig(**_flat_config_kwargs())
    text_config = PaddleOCRVLForConditionalGeneration._get_text_config(config)

    assert isinstance(text_config, PaddleOCRTextConfig)
    assert text_config.hidden_size == 8
    assert text_config.num_attention_heads == 1
    # The text config defaults to tied embeddings; the top-level value wins.
    assert text_config.tie_word_embeddings is False


def test_get_text_config_preserves_nested_layout(tmp_path: Path) -> None:
    nested = {
        "architectures": ["PaddleOCRVLForConditionalGeneration"],
        "model_type": "paddleocr_vl",
        "text_config": {
            "vocab_size": 100,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "max_position_embeddings": 32,
            "tie_word_embeddings": False,
        },
        "vision_config": {
            "hidden_size": 8,
            "patch_size": 2,
            "spatial_merge_size": 1,
            "temporal_patch_size": 1,
            "in_channels": 3,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "intermediate_size": 16,
            "image_size": 32,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(nested))
    config = PaddleOCRVLConfig.from_pretrained(tmp_path)

    text_config = PaddleOCRVLForConditionalGeneration._get_text_config(config)

    assert text_config is config.text_config
    assert text_config.hidden_size == 16


@pytest.mark.usefixtures("dist_init")
def test_model_init_accepts_remote_flat_config(tmp_path: Path) -> None:
    """Building the model must not raise on the remote flat config layout."""
    torch.set_default_device("cpu")
    flat = _flat_config_kwargs()
    flat["architectures"] = ["PaddleOCRVLForConditionalGeneration"]
    flat["model_type"] = "paddleocr_vl"
    (tmp_path / "config.json").write_text(json.dumps(flat))

    model_config = ModelConfig(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        dtype="float32",
        runner="pooling",
    )
    # Swap in the remote layout, whose config has no `text_config` attribute.
    remote = _RemotePaddleOCRVLConfig(**flat)
    object.__setattr__(model_config, "hf_config", remote)
    object.__setattr__(model_config, "hf_text_config", remote)
    vllm_config = VllmConfig(
        model_config=model_config,
        device_config=DeviceConfig(device="cpu"),
        load_config=LoadConfig(),
    )

    with set_current_vllm_config(vllm_config):
        model = PaddleOCRVLForConditionalGeneration(vllm_config=vllm_config)

    assert model.mlp_AR.text_config.hidden_size == 8
