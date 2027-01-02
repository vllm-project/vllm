# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests quantization configuration matching utilities."""

import pytest

from tests.quantization.utils import quant_config_args
from vllm.config.quantization import QuantizationConfigArgs
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
    find_matched_target,
    should_ignore_layer,
)
from vllm.model_executor.layers.quantization.online.base import (
    OnlineQuantizationConfig,
    _find_matching_targets,
)
from vllm.model_executor.layers.quantization.quark.utils import (
    should_ignore_layer as quark_should_ignore_layer,
)
from vllm.model_executor.layers.quantization.utils.config_utils import (
    checkpoint_shard_names,
    find_matching_patterns,
    get_layer_name_after_index,
    is_equal_or_regex_match,
)


def test_is_equal_or_regex_match():
    assert is_equal_or_regex_match(
        "model.layers.0.mlp.down_proj", "model.layers.0.mlp.down_proj"
    )
    assert is_equal_or_regex_match("model.layers.0.mlp.down_proj", r"re:.*down_proj")
    assert not is_equal_or_regex_match("model.layers.0.mlp.down_proj", "other")


def test_fnmatch_is_opt_in():
    layer_name = "model.layers.0.mlp.experts"
    pattern = "*mlp.experts*"

    assert not is_equal_or_regex_match(layer_name, pattern)
    assert is_equal_or_regex_match(layer_name, pattern, use_fnmatch=True)
    assert not should_ignore_layer(layer_name, [pattern])
    assert not quark_should_ignore_layer(layer_name, [pattern])
    assert should_ignore_layer(layer_name, [pattern], use_fnmatch=True)


def test_online_targets_support_fnmatch_patterns():
    layer_name = "model.layers.0.mlp.experts"
    targets = {"*mlp.experts*": "mxfp4"}

    assert _find_matching_targets(layer_name, targets) == ["*mlp.experts*"]


def test_online_ignore_supports_fnmatch_patterns():
    layer_name = "model.layers.0.mlp.experts"
    ignore = ["*mlp.experts*"]
    config = OnlineQuantizationConfig(
        QuantizationConfigArgs(targets={"*mlp.experts*": "mxfp4"}, ignore=ignore)
    )

    with pytest.raises(ValueError, match="matches both quantization_config.ignore"):
        config.resolve_quant_method_cls(LinearBase, layer_name)


@pytest.mark.parametrize(
    "layer_name,expected",
    [
        ("model.layers.1.self_attn.qkv_proj", "self_attn.qkv_proj"),
        ("model.layers.2.mlp.down_proj", "mlp.down_proj"),
        ("lm_head", "lm_head"),
    ],
)
def test_get_layer_name_after_index(layer_name, expected):
    assert get_layer_name_after_index(layer_name) == expected


@pytest.mark.parametrize(
    "patterns",
    [
        [r"re:.*qkv_proj.*"],
        [r"re:.*\.[qkv]_proj$"],
    ],
    ids=["direct_fused_regex", "fused_shard_regexes"],
)
def test_find_matching_patterns_for_fused_regexes(patterns):
    layer_name = "model.layers.0.self_attn.qkv_proj"
    fused_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    matches = find_matching_patterns(layer_name, patterns, fused_mapping)
    assert all(len(shard_matches) == 1 for shard_matches in matches)


@pytest.mark.parametrize(
    "patterns,expected",
    [
        (
            [r"re:.*\.qkv_proj$"],
            [{r"re:.*\.qkv_proj$"}],
        ),
        (
            [r"re:.*\.q_proj$", r"re:.*\.k_proj$", r"re:.*\.v_proj$"],
            [
                {r"re:.*\.q_proj$"},
                {r"re:.*\.k_proj$"},
                {r"re:.*\.v_proj$"},
            ],
        ),
    ],
    ids=["direct_fused_match", "individual_shard_matches"],
)
def test_find_matching_patterns_distinguishes_direct_and_shard_matches(
    patterns, expected
):
    layer_name = "model.layers.0.self_attn.qkv_proj"
    fused_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    assert find_matching_patterns(layer_name, patterns, fused_mapping) == expected
    assert should_ignore_layer(layer_name, patterns, fused_mapping)


def test_should_ignore_layer_rejects_partially_matched_fused_layer():
    layer_name = "model.layers.0.self_attn.qkv_proj"
    patterns = [r"re:.*\.q_proj$"]
    fused_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    assert find_matching_patterns(layer_name, patterns, fused_mapping) == [
        {r"re:.*\.q_proj$"},
        set(),
        set(),
    ]
    with pytest.raises(ValueError, match="different quantization schemes"):
        should_ignore_layer(layer_name, patterns, fused_mapping)


def test_should_ignore_layer_returns_false_when_no_fused_pattern_matches():
    layer_name = "model.layers.0.self_attn.qkv_proj"
    fused_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    assert find_matching_patterns(layer_name, [], fused_mapping) == [
        set(),
        set(),
        set(),
    ]
    assert not should_ignore_layer(layer_name, [], fused_mapping)


@pytest.mark.parametrize(
    "patterns",
    [
        [r"re:.*qkv_proj.*"],
        [r"re:.*\.[qkv]_proj$"],
    ],
    ids=["direct_fused_regex", "fused_shard_regexes"],
)
def test_ignore_and_targets_match_fused_regexes_identically(patterns):
    layer_name = "model.layers.0.self_attn.qkv_proj"
    fused_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    targets = {pattern: "fp8_per_block" for pattern in patterns}

    assert should_ignore_layer(layer_name, patterns, fused_mapping)
    matches = _find_matching_targets(layer_name, targets, fused_mapping)
    assert len(matches) == 1
    assert targets[matches[0]] == "fp8_per_block"


@pytest.mark.parametrize(
    ("q_target", "kv_target", "consistent"),
    [
        ("mxfp4", "mxfp4", True),
        ("mxfp4", {"weight": "mxfp4"}, True),
        ({"weight": "mxfp4"}, {"weight": "mxfp4", "activation": None}, False),
        ("mxfp4", "fp8_per_block", False),
    ],
)
def test_fused_shard_targets_compare_resolved_specs(q_target, kv_target, consistent):
    """An omitted activation (method default) differs from an explicit `null`."""
    layer_name = "model.layers.0.self_attn.qkv_proj"
    fused_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    targets = quant_config_args(
        targets={"*q_proj": q_target, r"re:.*\.[kv]_proj": kv_target}
    ).targets
    assert targets is not None

    if consistent:
        assert _find_matching_targets(layer_name, targets, fused_mapping) == ["*q_proj"]
    else:
        with pytest.raises(ValueError, match="different quantization_config.targets"):
            _find_matching_targets(layer_name, targets, fused_mapping)


def test_ignore_allows_individually_matched_fused_shards():
    layer_name = "model.layers.0.self_attn.qkv_proj"
    patterns = [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
    ]
    fused_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    assert should_ignore_layer(layer_name, patterns, fused_mapping)


@pytest.mark.parametrize(
    "patterns",
    [
        ["model.layers.0.self_attn.qkv_proj"],
        [r"re:.*\.qkv_proj$"],
        [
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.self_attn.k_proj",
            "model.layers.0.self_attn.v_proj",
        ],
    ],
    ids=["direct_fused_name", "direct_fused_regex", "individual_shards"],
)
def test_quark_and_compressed_tensors_ignore_fused_layers_identically(patterns):
    layer_name = "model.layers.0.self_attn.qkv_proj"
    fused_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    assert should_ignore_layer(layer_name, patterns, fused_mapping)
    assert quark_should_ignore_layer(layer_name, patterns, fused_mapping)


# A merged linear whose last logical shard is output padding (Qwen4Exp HC).
_PADDED_LAYER = (
    "model.layers.0.attn_hyper_connection.input_mix_weight_down_block_inject"
)
_PADDED_MAPPING = {
    "input_mix_weight_down_block_inject": [
        "input_mix_weight_down",
        "block_inject_weight",
        "_input_mix_padding",
    ]
}
_PADDED_SHARDS = [
    "model.layers.0.attn_hyper_connection.input_mix_weight_down",
    "model.layers.0.attn_hyper_connection.block_inject_weight",
]


def test_padding_pseudo_shards_take_no_part_in_matching():
    from torch import nn

    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        is_layer_skipped,
    )

    proj = "input_mix_weight_down_block_inject"
    assert checkpoint_shard_names(_PADDED_MAPPING, proj) == [
        "input_mix_weight_down",
        "block_inject_weight",
    ]
    regex = r"re:.*\.(?:input_mix_weight_down|block_inject_weight)$"
    assert find_matching_patterns(_PADDED_LAYER, [regex], _PADDED_MAPPING) == [
        {regex},
        {regex},
    ]
    # Checkpoints list only the real shards: the layer is ignored, not mixed.
    for patterns in ([regex], _PADDED_SHARDS):
        assert should_ignore_layer(_PADDED_LAYER, patterns, _PADDED_MAPPING)
        assert quark_should_ignore_layer(_PADDED_LAYER, patterns, _PADDED_MAPPING)
        assert is_layer_skipped(_PADDED_LAYER, _PADDED_SHARDS, _PADDED_MAPPING)
    assert not should_ignore_layer(_PADDED_LAYER, [], _PADDED_MAPPING)
    assert not is_layer_skipped(_PADDED_LAYER, [], _PADDED_MAPPING)
    # A target naming the real shards selects the whole merged layer.
    assert (
        find_matched_target(_PADDED_LAYER, nn.Linear(1, 1), [regex], _PADDED_MAPPING)
        == regex
    )
