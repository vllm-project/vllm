# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for PaddleOCR-VL LoRA wiring (mapper / mm mapping / token counts)."""

from dataclasses import dataclass, field

import pytest
import torch

from vllm.lora.utils import parse_fine_tuned_lora_name
from vllm.model_executor.models.interfaces import supports_lora
from vllm.model_executor.models.paddleocr_vl import (
    PaddleOCRVLForConditionalGeneration,
)

pytestmark = pytest.mark.skip_global_cleanup


@pytest.fixture(autouse=True, scope="module")
def _force_cpu_default_device():
    original = torch.get_default_device()
    torch.set_default_device("cpu")
    yield
    torch.set_default_device(original)


@dataclass(slots=True)
class DummyVisionConfig:
    spatial_merge_size: int = 2
    patch_size: int = 14


@dataclass(slots=True)
class DummyConfig:
    vision_config: DummyVisionConfig = field(default_factory=DummyVisionConfig)


@dataclass(slots=True)
class DummyProjector:
    merge_kernel_size: tuple[int, int]


def make_model(
    config: DummyConfig | None = None,
) -> PaddleOCRVLForConditionalGeneration:
    model = object.__new__(
        PaddleOCRVLForConditionalGeneration  # type: ignore[type-abstract]  # protocol attrs unset
    )
    model.config = config or DummyConfig()
    merge = model.config.vision_config.spatial_merge_size
    model.mlp_AR = DummyProjector(merge_kernel_size=(merge, merge))
    return model


@pytest.mark.parametrize(
    ("peft_key", "expected_module"),
    [
        (
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
            "language_model.model.layers.0.self_attn.q_proj",
        ),
        (
            "base_model.model.model.language_model.layers.0.self_attn.o_proj.lora_A.weight",
            "language_model.model.layers.0.self_attn.o_proj",
        ),
        (
            "base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_A.weight",
            "language_model.model.layers.0.mlp.gate_proj",
        ),
        (
            "base_model.model.model.language_model.layers.0.mlp.up_proj.lora_B.weight",
            "language_model.model.layers.0.mlp.up_proj",
        ),
        (
            "base_model.model.model.language_model.embed_tokens.lora_A.weight",
            "language_model.model.embed_tokens",
        ),
        (
            "base_model.model.lm_head.lora_B.weight",
            "language_model.lm_head",
        ),
        (
            "base_model.model.model.visual.vision_model.encoder.layers.0.self_attn.q_proj.lora_A.weight",
            "visual.vision_model.encoder.layers.0.self_attn.q_proj",
        ),
        (
            "base_model.model.model.visual.vision_model.encoder.layers.0.self_attn.k_proj.lora_A.weight",
            "visual.vision_model.encoder.layers.0.self_attn.k_proj",
        ),
        (
            "base_model.model.model.visual.vision_model.encoder.layers.0.self_attn.v_proj.lora_B.weight",
            "visual.vision_model.encoder.layers.0.self_attn.v_proj",
        ),
        (
            "base_model.model.model.visual.vision_model.encoder.layers.0.self_attn.out_proj.lora_A.weight",
            "visual.vision_model.encoder.layers.0.self_attn.out_proj",
        ),
        (
            "base_model.model.model.visual.vision_model.encoder.layers.0.mlp.fc1.lora_A.weight",
            "visual.vision_model.encoder.layers.0.mlp.fc1",
        ),
        (
            "base_model.model.model.visual.vision_model.encoder.layers.0.mlp.fc2.lora_B.weight",
            "visual.vision_model.encoder.layers.0.mlp.fc2",
        ),
        (
            "base_model.model.model.projector.linear_1.lora_A.weight",
            "mlp_AR.linear_1",
        ),
        (
            "base_model.model.model.projector.linear_2.lora_B.weight",
            "mlp_AR.linear_2",
        ),
    ],
)
def test_peft_weight_names_map_to_vllm_modules(peft_key: str, expected_module: str):
    mapper = PaddleOCRVLForConditionalGeneration.hf_to_vllm_mapper
    module_name, is_lora_a = parse_fine_tuned_lora_name(peft_key, mapper)
    assert module_name == expected_module
    assert is_lora_a == peft_key.endswith("lora_A.weight")


def test_generic_model_prefix_does_not_capture_visual_or_projector():
    mapper = PaddleOCRVLForConditionalGeneration.hf_to_vllm_mapper
    assert (
        mapper.map_name("model.visual.vision_model.encoder.layers.0.mlp.fc1.weight")
        == "visual.vision_model.encoder.layers.0.mlp.fc1.weight"
    )
    assert (
        mapper.map_name("model.projector.linear_1.weight") == "mlp_AR.linear_1.weight"
    )
    assert (
        mapper.map_name("model.language_model.layers.0.self_attn.o_proj.weight")
        == "language_model.model.layers.0.self_attn.o_proj.weight"
    )
    # Legacy / non-PEFT language keys still remap via the trailing `model.` rule.
    assert (
        mapper.map_name("model.layers.0.self_attn.o_proj.weight")
        == "language_model.model.layers.0.self_attn.o_proj.weight"
    )
    assert mapper.map_name("lm_head.weight") == "language_model.lm_head.weight"


def test_supports_lora_and_tower_connector_flags():
    assert supports_lora(PaddleOCRVLForConditionalGeneration)
    assert PaddleOCRVLForConditionalGeneration.supports_tower_connector_lora is True
    packed = PaddleOCRVLForConditionalGeneration.packed_modules_mapping
    assert packed["qkv_proj"] == ["q_proj", "k_proj", "v_proj"]
    assert packed["gate_up_proj"] == ["gate_proj", "up_proj"]
    # Match VL peers: leave SupportsLoRA default empty embedding_modules.
    assert PaddleOCRVLForConditionalGeneration.embedding_modules == {}


def test_get_mm_mapping_prefixes():
    model = make_model()
    mm_mapping = model.get_mm_mapping()
    assert mm_mapping.language_model == ["language_model"]
    assert mm_mapping.tower_model == ["visual."]
    assert mm_mapping.connector == ["mlp_AR."]


def test_get_mm_lora_token_counts_uses_spatial_merge():
    model = make_model()
    tower_tokens, connector_tokens = model.get_mm_lora_token_counts(
        modality="image",
        mm_kwargs=None,
        num_mm_embeds=7,
    )
    assert tower_tokens == 7 * 4
    assert connector_tokens == 7


def test_get_mm_lora_token_counts_follows_non_default_merge_size():
    model = make_model(
        DummyConfig(vision_config=DummyVisionConfig(spatial_merge_size=3))
    )
    tower_tokens, connector_tokens = model.get_mm_lora_token_counts(
        modality="image",
        mm_kwargs=None,
        num_mm_embeds=7,
    )
    assert tower_tokens == 7 * 9
    assert connector_tokens == 7
