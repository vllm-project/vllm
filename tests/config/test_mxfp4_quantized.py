# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP4 W4A4 detection across the quantization methods that ship it.

The Compressed Tensors dicts below are synthetic: no dense-linear one is published.
"""

import pytest

from vllm.config.model import ModelConfig, _quant_config_has_mxfp4_linear
from vllm.config.model_arch import ModelArchitectureConfig


def _mx_tensor(dynamic: bool) -> dict:
    """A Quark OCP MX tensor spec: fp4 per group of 32 with an e8m0 scale."""
    return {
        "dtype": "fp4",
        "qscheme": "per_group",
        "group_size": 32,
        "scale_format": "e8m0",
        "is_dynamic": dynamic,
        "symmetric": True,
        "ch_axis": -1,
        "round_method": "half_even",
    }


def _quark_entry(weight: dict | list | None, input_tensors: dict | None) -> dict:
    return {
        "weight": weight,
        "input_tensors": input_tensors,
        "output_tensors": None,
        "bias": None,
    }


def _quark_w4a4_entry() -> dict:
    """The W4A4 entry of the real 27B checkpoint quantized with Quark AWQ."""
    return _quark_entry(_mx_tensor(False), _mx_tensor(True))


def _quark_nvfp4_entry() -> dict:
    """NVFP4 groups by 16 with an fp8 scale and lists two weight specs."""
    return _quark_entry(
        [
            {"dtype": "fp4", "qscheme": "per_tensor", "is_dynamic": False},
            {
                "dtype": "fp4",
                "qscheme": "per_group",
                "group_size": 16,
                "scale_format": "fp8_e4m3",
            },
        ],
        {
            "dtype": "fp4",
            "qscheme": "per_group",
            "group_size": 16,
            "scale_format": "fp8_e4m3",
            "is_dynamic": True,
        },
    )


def _quark_fp8_w8a8_entry() -> dict:
    return _quark_entry(
        {"dtype": "fp8", "qscheme": "per_channel", "is_dynamic": False},
        {"dtype": "fp8_e4m3", "qscheme": "per_token", "is_dynamic": True},
    )


def _quark_config(
    global_entry: dict | None,
    layer_entry: dict | None = None,
    layer_type_entry: dict | None = None,
) -> dict:
    return {
        "global_quant_config": global_entry,
        "layer_quant_config": layer_entry or {},
        "layer_type_quant_config": layer_type_entry or {},
        "exclude": ["lm_head"],
    }


def _compressed_tensors_config(fmt: str, targets: list[str]) -> dict:
    return {
        "format": fmt,
        "config_groups": {
            "group_0": {
                "targets": targets,
                "weights": {
                    "num_bits": 4,
                    "type": "float",
                    "strategy": "group",
                    "group_size": 32,
                    "symmetric": True,
                },
                "input_activations": None,
            }
        },
    }


def _model_config(quantization: str | None, quant_config: dict | None) -> ModelConfig:
    """A bare `ModelConfig` whose arch config carries `quant_config`."""
    cfg = object.__new__(ModelConfig)
    cfg.quantization = quantization
    cfg.model_arch_config = ModelArchitectureConfig(
        architectures=["X"],
        model_type="x",
        text_model_type=None,
        hidden_size=64,
        total_num_hidden_layers=1,
        total_num_attention_heads=8,
        head_size=16,
        vocab_size=32,
        total_num_kv_heads=4,
        num_experts=0,
        num_experts_per_token=0,
        quantization_config=quant_config,
        is_deepseek_mla=False,
        is_mm_prefix_lm=False,
        rswa_window=None,
        derived_max_model_len_and_key=(1.0, None),
    )
    return cfg


def test_quark_w4a4_in_the_global_config_is_mxfp4():
    """Shipped shape: MXFP4 weights plus dynamic MXFP4 activations everywhere."""
    quant_config = _quark_config(_quark_w4a4_entry())
    assert _quant_config_has_mxfp4_linear("quark", quant_config)


def test_quark_mxfp4_layer_override_counts_next_to_an_fp8_global_config():
    """A `"*k_proj"` override quantizes one projection W4A4, so it counts."""
    quant_config = _quark_config(
        _quark_fp8_w8a8_entry(), layer_entry={"*k_proj": _quark_w4a4_entry()}
    )
    assert _quant_config_has_mxfp4_linear("quark", quant_config)


def test_quark_mxfp4_layer_type_config_counts():
    """Quark writes a layer type entry as a bare dict; the loader calls `.get` on it."""
    layer_type = {"Linear": _quark_w4a4_entry()}
    quant_config = _quark_config(None, layer_type_entry=layer_type)
    assert _quant_config_has_mxfp4_linear("quark", quant_config)


def test_quark_weight_as_a_one_element_list_is_mxfp4():
    """The parser unwraps a one element weight list, so this loads as W4A4."""
    quant_config = _quark_config(_quark_entry([_mx_tensor(False)], _mx_tensor(True)))
    assert _quant_config_has_mxfp4_linear("quark", quant_config)


def test_quark_input_tensors_as_a_one_element_list_is_mxfp4():
    """Activations unwrap the same way, so a dynamic one element list is W4A4."""
    quant_config = _quark_config(_quark_entry(_mx_tensor(False), [_mx_tensor(True)]))
    assert _quant_config_has_mxfp4_linear("quark", quant_config)


def test_quark_weight_only_mxfp4_is_not_w4a4():
    """No quantized activations means no W4A4 linear for the fusion to target."""
    quant_config = _quark_config(_quark_entry(_mx_tensor(False), None))
    assert not _quant_config_has_mxfp4_linear("quark", quant_config)


def test_quark_mxfp4_weight_with_fp8_dynamic_input_is_not_w4a4():
    """W4A8 keeps activations in fp8, so the W4A4 path does not apply."""
    fp8_input = {"dtype": "fp8_e4m3", "qscheme": "per_tensor", "is_dynamic": True}
    quant_config = _quark_config(_quark_entry(_mx_tensor(False), fp8_input))
    assert not _quant_config_has_mxfp4_linear("quark", quant_config)


def test_quark_mxfp6_weight_with_dynamic_fp4_input_is_not_w4a4():
    """Guard: the dtype check keeps a W6A4 checkpoint out of the W4A4 count."""
    weight = {
        "dtype": "fp6_e3m2",
        "qscheme": "per_group",
        "group_size": 32,
        "scale_format": "e8m0",
        "is_dynamic": False,
        "symmetric": True,
        "ch_axis": -1,
        "round_method": "half_even",
    }
    quant_config = _quark_config(_quark_entry(weight, _mx_tensor(True)))
    assert not _quant_config_has_mxfp4_linear("quark", quant_config)


def test_quark_nvfp4_is_not_mxfp4():
    """NVFP4 uses a group size of 16, which is not an OCP MX group of 32."""
    quant_config = _quark_config(_quark_nvfp4_entry())
    assert not _quant_config_has_mxfp4_linear("quark", quant_config)


def test_quark_static_fp4_input_is_not_w4a4():
    """The AITER kernel accepts only dynamic MXFP4 activations."""
    quant_config = _quark_config(_quark_entry(_mx_tensor(False), _mx_tensor(False)))
    assert not _quant_config_has_mxfp4_linear("quark", quant_config)


def test_compressed_tensors_mxfp4_with_a_linear_target_is_mxfp4():
    """`mxfp4-pack-quantized` on `Linear` quantizes every dense linear W4A4."""
    quant_config = _compressed_tensors_config("mxfp4-pack-quantized", ["Linear"])
    assert _quant_config_has_mxfp4_linear("compressed-tensors", quant_config)


def test_compressed_tensors_mxfp4_with_fp8_dynamic_input_is_not_w4a4():
    """fp8 activations make this W4A8; the AITER kernel accepts only dynamic MXFP4."""
    quant_config = _compressed_tensors_config("mxfp4-pack-quantized", ["Linear"])
    quant_config["config_groups"]["group_0"]["input_activations"] = {
        "num_bits": 8,
        "type": "float",
        "strategy": "token",
        "dynamic": True,
        "symmetric": True,
    }
    assert not _quant_config_has_mxfp4_linear("compressed-tensors", quant_config)


def test_compressed_tensors_mxfp4_with_4_bit_dynamic_input_is_mxfp4():
    """Guard: explicit dynamic MXFP4 activations next to MXFP4 weights still count."""
    quant_config = _compressed_tensors_config("mxfp4-pack-quantized", ["Linear"])
    quant_config["config_groups"]["group_0"]["input_activations"] = {
        "num_bits": 4,
        "type": "float",
        "strategy": "group",
        "group_size": 32,
        "dynamic": True,
        "symmetric": True,
    }
    assert _quant_config_has_mxfp4_linear("compressed-tensors", quant_config)


def test_compressed_tensors_mxfp4_expert_only_targets_are_not_mxfp4():
    """The shipped gpt-oss shape quantizes experts only, never a dense `Linear`."""
    quant_config = _compressed_tensors_config(
        "mxfp4-pack-quantized", ["re:.*experts.*"]
    )
    assert not _quant_config_has_mxfp4_linear("compressed-tensors", quant_config)


def test_compressed_tensors_nvfp4_is_not_mxfp4():
    """An NVFP4 pack format is not MXFP4, whatever the targets say."""
    quant_config = _compressed_tensors_config("nvfp4-pack-quantized", ["Linear"])
    assert not _quant_config_has_mxfp4_linear("compressed-tensors", quant_config)


@pytest.mark.parametrize("quantization", ["mxfp4", "gpt_oss_mxfp4"])
def test_other_methods_do_not_read_the_quark_dict(quantization: str):
    """The method name decides: only `quark` parses tensors this way."""
    quant_config = _quark_config(_quark_w4a4_entry())
    assert not _quant_config_has_mxfp4_linear(quantization, quant_config)


@pytest.mark.parametrize(
    "quantization",
    ["modelopt_fp4", "modelopt_mixed", "fp8", "inc", "mxfp4_hadamard32", None],
)
def test_every_other_quantization_method_is_not_mxfp4(quantization: str | None):
    """Each of these has its own MXFP4/NVFP4 handling, never a fused W4A4 one."""
    quant_config = _quark_config(_quark_w4a4_entry())
    assert not _quant_config_has_mxfp4_linear(quantization, quant_config)


@pytest.mark.parametrize(
    ("quantization", "quant_config"),
    [
        ("quark", None),
        ("quark", {}),
        ("quark", {"global_quant_config": None}),
        ("compressed-tensors", None),
        ("compressed-tensors", {}),
        ("compressed-tensors", {"format": "mxfp4-pack-quantized"}),
    ],
)
def test_absent_or_malformed_config_is_not_mxfp4(
    quantization: str, quant_config: dict | None
):
    """A missing or partial `quantization_config` must not raise or match."""
    assert not _quant_config_has_mxfp4_linear(quantization, quant_config)


@pytest.mark.parametrize(
    ("quantization", "expected"), [("quark", True), ("fp8", False)]
)
def test_is_mxfp4_quantized_reads_the_model_quantization_config(
    quantization: str, expected: bool
):
    """Delegation: `quark` sees the W4A4 linears of the same dict, `fp8` does not."""
    cfg = _model_config(quantization, _quark_config(_quark_w4a4_entry()))
    assert cfg.is_mxfp4_quantized() is expected
