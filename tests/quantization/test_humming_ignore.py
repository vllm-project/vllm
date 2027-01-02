# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for humming's is_layer_skipped handling of compressed-tensors
regex ("re:") ignore entries.

Regression test: compressed-tensors checkpoints (e.g. Kimi-K2.6) list ignored
layers as regex patterns prefixed with "re:" (e.g. "re:vision_tower.*").
humming previously substring-matched these literals, so ignored layers were
never skipped and got (incorrectly) quantized -- which then diverged between
the real weight-load path (falls back to unquantized) and the dummy-load path
(stays quantized), breaking any consumer that byte-compares the two.
"""

import copy

import pytest
import torch

from vllm.model_executor.layers.quantization.humming import (
    HummingConfig,
    compressed_tensors_get_config,
)
from vllm.model_executor.models.utils import WeightsMapper

# The real ignore list from Kimi-K2.6's compressed-tensors quantization_config.
K26_IGNORE = [
    "re:.*self_attn.*",
    "re:.*shared_experts.*",
    r"re:.*mlp\.(gate|up|gate_up|down)_proj.*",
    "re:.*lm_head.*",
    "re:vision_tower.*",
    "re:mm_projector.*",
]


@pytest.mark.parametrize(
    "prefix,expected",
    [
        # ignored layers (must be skipped -> stay unquantized)
        ("vision_tower.encoder.blocks.0.mlp.fc0", True),
        ("vision_tower.encoder.blocks.16.wo", True),
        ("mm_projector.linear_1", True),
        ("language_model.model.layers.0.self_attn.o_proj", True),
        ("language_model.model.layers.0.mlp.gate_up_proj", True),
        ("language_model.model.layers.0.mlp.down_proj", True),
        ("language_model.model.layers.3.mlp.shared_experts.gate_proj", True),
        ("model.lm_head", True),
        # routed experts are NOT ignored -> must be quantized
        ("language_model.model.layers.3.mlp.experts.383.up_proj", False),
        ("language_model.model.layers.3.mlp.experts.0.down_proj", False),
    ],
)
def test_is_layer_skipped_regex_ignore(prefix, expected):
    cfg = HummingConfig(full_config={"ignore": K26_IGNORE})
    assert cfg.is_layer_skipped({"ignore": K26_IGNORE}, prefix) is expected


def test_plain_substring_entries_still_work():
    # bitsandbytes-style modules_to_not_convert use plain substrings.
    cfg = HummingConfig()
    cfg_dict = {"modules_to_not_convert": ["lm_head", "vision"]}
    assert cfg.is_layer_skipped(cfg_dict, "model.vision.encoder.fc") is True
    assert cfg.is_layer_skipped(cfg_dict, "model.layers.0.mlp.up_proj") is False


@pytest.fixture
def mixed_target_config():
    return {
        "quant_method": "compressed-tensors",
        "format": "mixed-precision",
        "config_groups": {
            "attention": {
                "targets": [r"re:.*self_attn\.(q|k|v|o)_proj$"],
                "format": "pack-quantized",
                "weights": {"num_bits": 4, "strategy": "group", "group_size": 128},
                "input_activations": None,
            },
            "mlp": {
                "targets": [r"re:.*mlp\.(gate|up|down)_proj$"],
                "format": "int-quantized",
                "weights": {"num_bits": 8, "strategy": "channel"},
                "input_activations": {
                    "num_bits": 8,
                    "strategy": "token",
                    "dynamic": True,
                },
            },
        },
    }


@pytest.mark.parametrize(
    "prefix,strategy,format,input_strategy",
    [
        ("model.layers.0.self_attn.q_proj", "group", "pack-quantized", None),
        ("model.layers.0.self_attn.qkv_proj", "group", "pack-quantized", None),
        ("model.layers.0.mlp.down_proj", "channel", "int-quantized", "token"),
        ("model.layers.0.mlp.gate_up_proj", "channel", "int-quantized", "token"),
    ],
)
def test_humming_uses_matching_checkpoint_group(
    mixed_target_config, prefix, strategy, format, input_strategy
):
    """Named and fused projections retain their group's weight/input format."""
    config = mixed_target_config
    original = copy.deepcopy(config)
    mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }
    layer = torch.nn.Linear(128, 128, bias=False)
    weights = compressed_tensors_get_config(config, "weights", layer, prefix, mapping)
    inputs = compressed_tensors_get_config(
        config, "input_activations", layer, prefix, mapping
    )
    assert weights["strategy"] == strategy
    assert weights["format"] == format
    if input_strategy is None:
        assert inputs is None
    else:
        assert inputs["strategy"] == input_strategy
        assert inputs["format"] == format
    assert config == original


def test_humming_specific_group_precedes_linear_default(mixed_target_config):
    groups = mixed_target_config["config_groups"]
    mixed_target_config["config_groups"] = {
        "default": {"targets": ["Linear"], "weights": {"strategy": "tensor"}},
        **groups,
    }
    layer = torch.nn.Linear(128, 128, bias=False)
    specific = compressed_tensors_get_config(
        mixed_target_config, "weights", layer, "model.layers.0.mlp.down_proj", {}
    )
    default = compressed_tensors_get_config(
        mixed_target_config, "weights", layer, "model.layers.0.other", {}
    )
    assert specific["strategy"] == "channel"
    assert default["strategy"] == "tensor"


def test_humming_unmatched_target_stays_unquantized(mixed_target_config):
    assert (
        compressed_tensors_get_config(
            mixed_target_config, "weights", torch.nn.Linear(2, 2), "other", {}
        )
        is None
    )


def test_humming_fused_ignore_requires_consistent_shards():
    cfg = HummingConfig()
    cfg.packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    prefix = "model.layers.0.self_attn.qkv_proj"
    config = {"quant_method": "compressed-tensors", "ignore": [r"re:.*[qkv]_proj$"]}
    assert cfg.is_layer_skipped(config, prefix)
    config["ignore"] = [r"re:.*q_proj$"]
    with pytest.raises(ValueError, match="different quantization schemes"):
        cfg.is_layer_skipped(config, prefix)


@pytest.mark.parametrize("other_targets", [["Linear"], [r"re:.*\.[kv]_proj$"]])
def test_humming_rejects_incompatible_fused_groups(mixed_target_config, other_targets):
    groups = mixed_target_config["config_groups"]
    groups["attention"]["targets"] = [r"re:.*q_proj$"]
    groups["mlp"]["targets"] = other_targets
    with pytest.raises(ValueError, match="Different quantization schemes"):
        compressed_tensors_get_config(
            mixed_target_config,
            "weights",
            torch.nn.Linear(128, 128),
            "model.layers.0.self_attn.qkv_proj",
            {"qkv_proj": ["q_proj", "k_proj", "v_proj"]},
        )


def test_humming_maps_named_targets_without_mutating_checkpoint(mixed_target_config):
    mixed_target_config["config_groups"]["attention"]["targets"] = [
        "model.layers.0.self_attn.q_proj"
    ]
    original = copy.deepcopy(mixed_target_config)
    cfg = HummingConfig(full_config=mixed_target_config)
    cfg.apply_vllm_mapper(
        WeightsMapper(orig_to_new_prefix={"model.": "language_model.model."})
    )
    weights = compressed_tensors_get_config(
        cfg.full_config,
        "weights",
        torch.nn.Linear(128, 128),
        "language_model.model.layers.0.self_attn.q_proj",
        {},
    )
    assert weights["strategy"] == "group"
    assert (
        cfg.full_config["config_groups"]["mlp"]["targets"]
        == original["config_groups"]["mlp"]["targets"]
    )
    assert mixed_target_config == original


def test_humming_direct_fused_target_precedes_shard_patterns(mixed_target_config):
    groups = mixed_target_config["config_groups"]
    groups["attention"]["targets"] = [r"re:.*\.q_proj$"]
    groups["mlp"]["targets"] = [r"re:.*\.qkv_proj$"]
    weights = compressed_tensors_get_config(
        mixed_target_config,
        "weights",
        torch.nn.Linear(128, 128),
        "model.layers.0.self_attn.qkv_proj",
        {"qkv_proj": ["q_proj", "k_proj", "v_proj"]},
    )
    assert weights["strategy"] == "channel"


@pytest.mark.parametrize("group_size,expected", [(None, 0), (0, 0), (128, 128)])
def test_humming_nullable_input_group_size(mixed_target_config, group_size, expected):
    inputs = mixed_target_config["config_groups"]["mlp"]["input_activations"]
    inputs["group_size"] = group_size
    inputs["strategy"] = "group" if group_size else "token"
    original = copy.deepcopy(mixed_target_config)
    result = compressed_tensors_get_config(
        mixed_target_config,
        "input_activations",
        torch.nn.Linear(128, 128),
        "model.layers.0.mlp.down_proj",
        {},
    )
    assert result["group_size"] == expected
    assert mixed_target_config == original


def test_humming_rejects_missing_grouped_input_size(mixed_target_config):
    inputs = mixed_target_config["config_groups"]["mlp"]["input_activations"]
    inputs.update(strategy="group", group_size=None)
    with pytest.raises(ValueError, match="require a group_size"):
        compressed_tensors_get_config(
            mixed_target_config,
            "input_activations",
            torch.nn.Linear(128, 128),
            "model.layers.0.mlp.down_proj",
            {},
        )


@pytest.fixture
def humming_fused_groups():
    weights = {"num_bits": 4, "type": "int", "strategy": "channel", "symmetric": True}
    return {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "config_groups": {
            "gate": {"targets": [r"re:.*\.gate_proj$"], "weights": weights},
            "up": {"targets": [r"re:.*\.up_proj$"], "weights": weights.copy()},
        },
    }


def _humming_fused_weights(config):
    return compressed_tensors_get_config(
        config,
        "weights",
        torch.nn.Linear(128, 128, bias=False),
        "model.layers.0.mlp.gate_up_proj",
        {"gate_up_proj": ["gate_proj", "up_proj"]},
    )


@pytest.mark.parametrize("group_size", [None, -1], ids=["null", "minus-one"])
def test_humming_accepts_equivalent_channel_groups(humming_fused_groups, group_size):
    config = humming_fused_groups
    config["config_groups"]["up"]["weights"]["group_size"] = group_size
    before = copy.deepcopy(config)
    assert _humming_fused_weights(config) == {
        **config["config_groups"]["gate"]["weights"],
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
    }
    assert config == before


def test_humming_ignores_calibration_only_observer_differences(humming_fused_groups):
    config = humming_fused_groups
    config["config_groups"]["gate"]["weights"]["observer"] = "minmax"
    config["config_groups"]["up"]["weights"]["observer"] = "mse"
    before = copy.deepcopy(config)
    assert _humming_fused_weights(config) == {
        **config["config_groups"]["gate"]["weights"],
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
    }
    assert config == before


@pytest.mark.parametrize("field,value", [("num_bits", 8), ("group_size", 64)])
def test_humming_rejects_different_effective_group_fields(
    humming_fused_groups, field, value
):
    config = humming_fused_groups
    for group in config["config_groups"].values():
        group["weights"].update(strategy="group", group_size=128)
    config["config_groups"]["up"]["weights"][field] = value
    before = copy.deepcopy(config)
    with pytest.raises(ValueError, match="Different quantization schemes"):
        _humming_fused_weights(config)
    assert config == before
