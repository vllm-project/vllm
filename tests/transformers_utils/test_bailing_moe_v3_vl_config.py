# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from transformers import AutoConfig

from tests.config_utils import create_test_model_config
from vllm.config.speculative import SpeculativeConfig
from vllm.transformers_utils.config import get_config, uses_mrope
from vllm.transformers_utils.configs.bailing_moe_v3_vl import (
    BailingMoeV3TextConfig,
    BailingMoeV3VisionConfig,
    BailingMoeV3VLConfig,
)


def _bailing_v3_vl_config() -> dict[str, Any]:
    return {
        "architectures": ["BailingMoeV3VLForConditionalGeneration"],
        "auto_map": {
            "AutoConfig": ("configuration_bailing_moe_v3_vl.BailingMoeV3VLConfig")
        },
        "model_type": "bailing_moe_v3_vl",
        "mrope_section": [8, 12, 12],
        "text_config": {
            "num_hidden_layers": 42,
            "layer_group_size": 6,
            "rope_theta": 6_000_000,
        },
        "vision_config": {"disable_merger_proj": True},
    }


def _write_config(path: Path, config: dict[str, Any]) -> None:
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")


@pytest.mark.parametrize("disable_merger_proj", [False, True])
def test_bailing_v3_vl_config_loads_without_remote_code(
    tmp_path: Path, disable_merger_proj: bool
):
    model_path = tmp_path / "model"
    config_dict = _bailing_v3_vl_config()
    config_dict["vision_config"]["disable_merger_proj"] = disable_merger_proj
    _write_config(model_path, config_dict)

    config = get_config(model_path, trust_remote_code=False)

    assert isinstance(config, BailingMoeV3VLConfig)
    assert isinstance(config.text_config, BailingMoeV3TextConfig)
    assert isinstance(config.vision_config, BailingMoeV3VisionConfig)
    assert isinstance(
        AutoConfig.from_pretrained(model_path, trust_remote_code=False),
        BailingMoeV3VLConfig,
    )
    assert config.mrope_section == [8, 12, 12]
    assert uses_mrope(config)

    text_config = config.text_config
    assert text_config.model_type == "bailing_hybrid"
    assert text_config.architectures == ["BailingMoeV3ForCausalLM"]
    assert text_config.rope_parameters["mrope_section"] == [8, 12, 12]
    assert text_config.rope_parameters["rope_theta"] == 6_000_000
    assert text_config.layer_types.count("linear_attention") == 35
    assert [
        layer_idx
        for layer_idx, layer_type in enumerate(text_config.layer_types)
        if layer_type == "full_attention"
    ] == [5, 11, 17, 23, 29, 35, 41]
    assert config.vision_config.disable_merger_proj is disable_merger_proj
    assert config.vision_config.out_hidden_size == (
        4608 if disable_merger_proj else 3584
    )
    assert config.vision_config.deepstack_visual_indexes == (
        [] if disable_merger_proj else [8, 16, 24]
    )

    normalized = config.to_dict()
    restored = BailingMoeV3VLConfig.from_dict(normalized)
    assert isinstance(restored.text_config, BailingMoeV3TextConfig)
    assert isinstance(restored.vision_config, BailingMoeV3VisionConfig)
    assert restored.to_dict() == normalized


def test_bailing_v3_vl_config_preserves_explicit_nested_values():
    config_dict = _bailing_v3_vl_config()
    config_dict["architectures"] = ["CustomBailingVLForConditionalGeneration"]
    text_config = config_dict["text_config"]
    text_config["architectures"] = ["CustomBailingForCausalLM"]
    text_config["layer_types"] = (["linear_attention"] * 5 + ["full_attention"]) * 7
    text_config["rope_theta"] = 1_000_000
    text_config["rope_parameters"] = {
        "rope_type": "default",
        "rope_theta": 1_000_000,
        "mrope_section": [8, 12, 12],
    }
    original = copy.deepcopy(config_dict)

    config = BailingMoeV3VLConfig(**config_dict)

    assert config_dict == original
    assert config.architectures == ["CustomBailingVLForConditionalGeneration"]
    assert config.text_config.architectures == ["CustomBailingForCausalLM"]
    assert config.text_config.layer_types == text_config["layer_types"]
    assert config.text_config.rope_parameters["rope_theta"] == 1_000_000
    assert config.text_config.rope_parameters["mrope_section"] == [8, 12, 12]


@pytest.mark.parametrize(
    ("top_sections", "text_sections"),
    [([8, 12, 12], None), (None, [8, 12, 12])],
    ids=["top-level", "inherited"],
)
def test_bailing_v3_vl_config_normalizes_config_instance(top_sections, text_sections):
    text_config = BailingMoeV3TextConfig(mrope_section=text_sections)
    config = BailingMoeV3VLConfig(text_config=text_config, mrope_section=top_sections)

    assert config.text_config is text_config
    assert config.mrope_section == [8, 12, 12]
    assert text_config.rope_parameters["mrope_section"] == [8, 12, 12]


@pytest.mark.parametrize("field", ["mrope_section", "rope_parameters"])
def test_bailing_v3_vl_config_loads_nested_mrope_section(tmp_path: Path, field: str):
    config_dict = _bailing_v3_vl_config()
    sections = config_dict.pop("mrope_section")
    config_dict["text_config"][field] = (
        sections if field == "mrope_section" else {"mrope_section": sections}
    )
    model_path = tmp_path / "model"
    _write_config(model_path, config_dict)

    config = get_config(model_path, trust_remote_code=False)

    assert config.mrope_section == sections
    assert config.text_config.rope_parameters["mrope_section"] == sections


def test_bailing_v3_legacy_text_checkpoint_without_layer_types():
    config = create_test_model_config(
        hf_overrides={
            "architectures": ["BailingMoeV3ForCausalLM"],
            "num_hidden_layers": 42,
            "layer_group_size": 6,
        }
    )
    group = ["linear_attention"] * 5 + ["full_attention"]
    assert config.hf_text_config.layer_types == group * 7


def test_bailing_v3_text_config_trailing_and_legacy_layers():
    expected = ["linear_attention", "linear_attention", "full_attention"] * 2 + [
        "full_attention"
    ] * 2
    text_config = BailingMoeV3TextConfig(
        num_hidden_layers=8,
        layer_group_size=3,
    )
    assert text_config.layer_types == expected

    text_config = BailingMoeV3TextConfig(
        num_hidden_layers=8,
        layer_group_size=[1] * 7 + [0],
    )
    assert text_config.layer_types == ["linear_attention"] * 7 + ["full_attention"]

    text_config = BailingMoeV3TextConfig(
        num_hidden_layers=8,
        layer_group_size=3,
        layers_block_type=["mamba", "mamba", "attention"] * 2 + ["attention"] * 2,
    )
    assert text_config.layer_types == expected


def test_bailing_v3_vl_config_rejects_invalid_values():
    with pytest.raises(ValueError, match="layer_group_size must be positive"):
        BailingMoeV3TextConfig(layer_group_size=0)

    with pytest.raises(ValueError, match="must match the layer_group_size schedule"):
        BailingMoeV3TextConfig(
            num_hidden_layers=8,
            layer_group_size=3,
            layer_types=["full_attention"] * 8,
        )

    for field in ("mrope_section", "rope_parameters"):
        sections = [4, 14, 14]
        value = sections if field == "mrope_section" else {"mrope_section": sections}
        with pytest.raises(ValueError, match="conflicting M-RoPE sections"):
            BailingMoeV3VLConfig(
                text_config={field: value},
                mrope_section=[8, 12, 12],
            )


def _ling_dspark_vl_config() -> dict[str, Any]:
    return {
        "architectures": ["BailingMoeV3VLForConditionalGeneration"],
        "model_type": "bailing_moe_v3_vl",
        "mrope_section": [2, 3, 3],
        "text_config": {
            "num_hidden_layers": 12,
            "layer_group_size": [1, 1, 1, 0] * 3,
            "hidden_size": 64,
            "vocab_size": 256,
            "expert_swiglu_limit_list": [0] * 9 + [10] * 3,
            "share_expert_swiglu_limit_list": [0] * 9 + [10] * 3,
            "index_topk": 64,
            "index_compress_ratio": 4,
            "index_n_heads": 2,
            "index_head_dim": 16,
            "index_weighted_pooling": True,
            "index_k_norm_type": "LayerNorm",
            "index_k_norm_eps": 1e-6,
            "indexer_rope_interleave": True,
        },
        "dspark_config": {
            "architectures": ["LingV3ForCausalLMDSparkMLA"],
            "num_hidden_layers": 3,
            "layer_group_size": 1,
            "num_target_layers": 12,
            "target_layer_ids": [3, 7, 11],
            "mask_token_id": 123,
            "block_size": 5,
            "markov_rank": 256,
            "quantization_config": None,
        },
    }


def test_ling_dspark_hf_config_override_builds_draft_config():
    config = BailingMoeV3VLConfig(**_ling_dspark_vl_config())
    original_text_config = copy.deepcopy(config.text_config.to_dict())
    draft_config = SpeculativeConfig.hf_config_override(config)

    assert draft_config.architectures == ["LingV3ForCausalLMDSparkMLA"]
    assert draft_config.num_hidden_layers == 3
    assert draft_config.layer_types == ["full_attention"] * 3
    assert draft_config.target_layer_ids == [4, 8, 12]
    assert draft_config.num_target_layers == 3
    assert draft_config.target_depth == 12
    assert draft_config.eagle_aux_hidden_state_layer_ids == [4, 8, 12]
    assert draft_config.target_hidden_size == 64
    assert draft_config.draft_vocab_size == 256
    assert draft_config.target_attn_input_strategy == "mixed"
    assert draft_config.mask_token_id == 123
    assert draft_config.expert_swiglu_limit_list == [0, 0, 0]
    assert draft_config.share_expert_swiglu_limit_list == [0, 0, 0]
    assert not hasattr(draft_config, "quantization_config")
    for field in (
        "index_topk",
        "index_compress_ratio",
        "index_n_heads",
        "index_head_dim",
        "index_weighted_pooling",
        "index_k_norm_type",
        "index_k_norm_eps",
        "indexer_rope_interleave",
    ):
        assert not hasattr(draft_config, field)
    assert "mrope_section" not in draft_config.rope_parameters
    assert not uses_mrope(draft_config)
    assert config.text_config.to_dict() == original_text_config


def test_ling_dspark_hf_config_override_keeps_flat_config():
    config = BailingMoeV3TextConfig(
        architectures=["LingV3ForCausalLMDSparkMLA"],
        num_hidden_layers=3,
        layer_group_size=1,
        target_layer_ids=[4, 8, 12],
    )

    overridden = SpeculativeConfig.hf_config_override(config)

    assert overridden is config
    assert overridden.model_type == "bailing_hybrid"
    assert overridden.architectures == ["LingV3ForCausalLMDSparkMLA"]
