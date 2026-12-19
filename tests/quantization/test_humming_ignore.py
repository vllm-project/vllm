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

import pytest

from vllm.model_executor.layers.quantization.humming import HummingConfig
from vllm.model_executor.layers.quantization.utils.humming.schema import (
    resolve_humming_layer_config,
)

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


@pytest.mark.parametrize("override_key", [r".*\.1\..*", r"+:.*\.1\..*"])
@pytest.mark.parametrize(
    "prefix,expected",
    [
        ("model.layers.0.self_attn.qkv_proj", (4, 128)),
        ("model.layers.1.self_attn.qkv_proj", (8, 32)),
    ],
)
def test_gptq_dynamic_override(override_key, prefix, expected):
    # GPTQModel treats `dynamic` keys without a `+:` prefix as positive, e.g.
    # ModelCloud/Qwen1.5-1.8B-Chat-GPTQ-4bits-dynamic-cfg-with-lm_head-symTrue.
    config = {
        "quant_method": "gptq",
        "bits": 4,
        "group_size": 128,
        "dynamic": {
            r"-:model\.layers\.([2-9]\d*|[1-9]\d+)\..*": {},
            override_key: {"bits": 8, "group_size": 32},
        },
    }
    layer_config = resolve_humming_layer_config(config, prefix)
    assert (layer_config["bits"], layer_config["group_size"]) == expected
