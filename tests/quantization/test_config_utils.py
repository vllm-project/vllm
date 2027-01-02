# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests quantization configuration matching utilities."""

import pytest

from tests.quantization.utils import quant_config_args
from vllm.config.quantization import QuantizationConfigArgs
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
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
    find_matching_patterns,
    get_layer_name_after_index,
    is_equal_or_regex_match,
    is_shared_expert_quant_fse_compatible,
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


@pytest.mark.parametrize(
    ("ignore", "packed_mapping", "expected_compatible"),
    [
        ([], {}, True),
        (["*.shared_experts.down_proj"], {}, False),
        (["*.shared_experts.gate_up_proj"], {}, False),
        (
            ["*.shared_experts.gate_proj"],
            {"gate_up_proj": ["gate_proj", "up_proj"]},
            False,
        ),
        (
            ["*.shared_experts.gate_up_proj", "*.shared_experts.down_proj"],
            {"gate_up_proj": ["gate_proj", "up_proj"]},
            True,
        ),
    ],
    ids=[
        "uniform_mxfp8",
        "mixed_down_proj_excluded",
        "mixed_gate_up_proj_excluded",
        "mixed_single_fused_shard_excluded",
        "uniform_both_projections_excluded",
    ],
)
def test_online_fse_compat_rejects_mixed_shared_expert_stored_formats_modelopt(
    ignore: list[str],
    packed_mapping: dict[str, list[str]],
    expected_compatible: bool,
):
    from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config

    cfg = ModelOptMxFp8Config.from_config({"quant_algo": "MXFP8", "ignore": ignore})
    cfg.packed_modules_mapping = packed_mapping
    cfg.online_quantization_config = OnlineQuantizationConfig(
        QuantizationConfigArgs(
            targets={"*.mlp.experts": "mxfp4", "*.shared_experts.*": "mxfp4"}
        )
    )

    compatible, reason = is_shared_expert_quant_fse_compatible(
        cfg,
        "model.layers.0.mlp.experts",
        "model.layers.0.mlp.shared_experts",
    )
    assert compatible is expected_compatible
    if expected_compatible:
        assert reason is None
    else:
        assert reason is not None
        assert "mixed stored checkpoint formats" in reason


@pytest.mark.parametrize(
    ("layer_quant_pattern", "exclude"),
    [
        ("*shared_experts.gate_proj*", []),
        ("*shared_experts.down_proj*", []),
        (None, ["*shared_experts.gate_proj*"]),
        (None, ["*shared_experts.down_proj*"]),
    ],
    ids=[
        "shard_layer_quant_mismatch",
        "projection_layer_quant_mismatch",
        "shard_exclude_mismatch",
        "projection_exclude_mismatch",
    ],
)
def test_online_fse_compat_rejects_mixed_shared_expert_stored_formats_quark(
    layer_quant_pattern: str | None,
    exclude: list[str],
):
    from vllm.model_executor.layers.quantization.quark.quark import QuarkConfig

    mxfp8_spec = {
        "input_tensors": {
            "dtype": "fp8_e4m3",
            "is_dynamic": True,
            "qscheme": "per_group",
            "ch_axis": -1,
            "group_size": 32,
            "scale_format": "e8m0",
        },
        "output_tensors": None,
        "weight": {
            "dtype": "fp8_e4m3",
            "is_dynamic": False,
            "qscheme": "per_group",
            "ch_axis": -1,
            "group_size": 32,
            "scale_format": "e8m0",
        },
        "bias": None,
        "target_device": None,
    }
    mxfp4_spec = {
        **mxfp8_spec,
        "input_tensors": {**mxfp8_spec["input_tensors"], "dtype": "fp4"},
        "weight": {**mxfp8_spec["weight"], "dtype": "fp4"},
    }
    layer_quant_config = (
        {layer_quant_pattern: mxfp4_spec} if layer_quant_pattern is not None else {}
    )
    cfg = QuarkConfig.from_config(
        {
            "quant_method": "quark",
            "global_quant_config": mxfp8_spec,
            "layer_type_quant_config": {},
            "layer_quant_config": layer_quant_config,
            "exclude": exclude,
            "export": {"kv_cache_group": [], "pack_method": "reorder"},
        }
    )
    cfg.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    cfg.online_quantization_config = OnlineQuantizationConfig(
        QuantizationConfigArgs(
            targets={"*.mlp.experts": "mxfp4", "*.shared_experts.*": "mxfp4"}
        )
    )

    compatible, reason = is_shared_expert_quant_fse_compatible(
        cfg,
        "model.layers.0.mlp.experts",
        "model.layers.0.mlp.shared_experts",
    )
    assert not compatible
    assert reason is not None
    assert "mixed stored checkpoint formats" in reason


@pytest.mark.parametrize(
    "shared_target",
    [
        "mxfp4_hadamard32",
        {"weight": "mxfp4", "hadamard_size": 32},
    ],
    ids=["shorthand_hadamard32", "explicit_spec_hadamard32"],
)
def test_online_fse_compat_rejects_shared_expert_hadamard_targets(shared_target):
    from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config

    cfg = ModelOptMxFp8Config.from_config({"quant_algo": "MXFP8"})
    cfg.online_quantization_config = OnlineQuantizationConfig(
        quant_config_args(
            targets={
                "*.mlp.experts": "mxfp4",
                "*.shared_experts.*": shared_target,
            }
        )
    )

    compatible, reason = is_shared_expert_quant_fse_compatible(
        cfg,
        "model.layers.0.mlp.experts",
        "model.layers.0.mlp.shared_experts",
    )
    assert not compatible
    assert reason is not None
    assert "Hadamard" in reason
