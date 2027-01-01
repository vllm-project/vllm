# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for MultiModalRegistry.supports_multimodal_inputs and
Qwen2.5-VL visual component loading behavior.
"""

import json
from types import SimpleNamespace

import pytest

from vllm.config import ModelConfig, VllmConfig
from vllm.models.muse_spark.common.processor import MuseSparkOmniProcessingInfo
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.encoder_budget import MultiModalBudget

pytestmark = pytest.mark.cpu_test


def test_create_processor_error_uses_served_model_name():
    model_config = SimpleNamespace(
        is_multimodal_model=False,
        model="/path/to/model/weights",
        served_model_name="friendly-model-name",
    )

    with pytest.raises(
        ValueError,
        match="friendly-model-name is not a multimodal model",
    ):
        MULTIMODAL_REGISTRY.create_processor(model_config)


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        # No processor is registered for a text-only model.
        ("facebook/opt-125m", False),
        ("Qwen/Qwen2.5-VL-3B-Instruct", False),
        ("zai-org/GLM-5.3-Flash", True),
    ],
)
def test_requires_rust_frontend(model, expected):
    model_config = ModelConfig(model)
    assert MULTIMODAL_REGISTRY.requires_rust_frontend(model_config) is expected


def test_encoder_budget_excludes_modality_with_embeds_disabled():
    def encoder_cache_size(video_limit):
        model_config = ModelConfig(
            "Qwen/Qwen2.5-VL-3B-Instruct",
            limit_mm_per_prompt={"image": 0, "video": video_limit},
            enable_mm_embeds=True,
        )
        vllm_config = VllmConfig(model_config=model_config)
        return MultiModalBudget(vllm_config, MULTIMODAL_REGISTRY).encoder_cache_size

    image_only = encoder_cache_size({"count": 0, "allow_embeds": False})

    assert image_only < encoder_cache_size(0)


def test_muse_spark_per_request_processor_skips_model_dir(tmp_path):
    """Per-request processors must not re-read model files, which hangs the
    API server event loop when the model dir is on unresponsive storage."""
    config = {
        "model_type": "muse_spark",
        "architectures": ["MuseSparkForConditionalGeneration"],
        "text_config": {
            "model_type": "muse_spark_text",
            "hidden_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "intermediate_size": 128,
            "vocab_size": 1024,
            "hidden_act": "silu",
            "attention_bias": False,
            "max_position_embeddings": 4096,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "num_shared_experts": 0,
            "layer_types": ["full_attention"],
            "mlp_layer_types": ["dense"],
            "layer_rope_theta": [10000.0],
        },
        "vision_config": {
            "model_type": "muse_spark_vision",
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "hidden_act": "gelu",
            "rope_parameters": {"rope_type": "axial"},
            "layer_types": ["full_attention"],
            "patch_size": 14,
            "patch_temporal": 2,
            "merge_size": 2,
        },
        "audio_config": {
            "model_type": "muse_spark_audio",
            "hidden_act": "gelu",
            "patch_sizes": [2],
            "depths": [1],
            "hidden_sizes": [32],
            "num_hidden_layers": 1,
            "out_hidden_size": 64,
        },
        "projector_hidden_size": 64,
        "out_hidden_size": 128,
        "projector_hidden_act": "gelu",
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    processor_config = tmp_path / "processor_config.json"
    processor_config.write_text(
        json.dumps(
            {
                "processor_class": "MuseSparkProcessor",
                "feature_extractor": {"sampling_rate": 16000},
            }
        )
    )
    model_config = ModelConfig(str(tmp_path), tokenizer="facebook/opt-125m")
    MULTIMODAL_REGISTRY.create_processor(model_config)

    processor_config.unlink()
    info = MULTIMODAL_REGISTRY.create_processor(model_config).info

    assert isinstance(info, MuseSparkOmniProcessingInfo)
    assert info.audio_sample_rate == 16000
