# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The compressed-tensors Ergo checkpoint naming contract.

`RedHatAI/Ergo-NVFP4` quantizes with this implementation's module names, so
its tensors and config targets match without any mapper rules - the BF16
checkpoints' bare `shared_up_proj` names keep mapping through the
pre-existing suffix rules. CPU-only: pins the checkpoint format against the
weight mapper and the scheme resolution without building the model.
"""

import copy

from torch import nn

from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
)
from vllm.models.ergo.nvidia.model import ErgoForCausalLM

# Distilled from RedHatAI/Ergo-NVFP4's config.json: FP8-block attention and
# shared experts, NVFP4 stacked routed experts, everything else ignored.
_QUANT_CONFIG = {
    "config_groups": {
        "group_0": {
            "format": "float-quantized",
            "targets": [
                r"re:.*feed_forward\.shared_expert\.(up|down)_proj$",
                r"re:.*attention\.(wqkv|wo)$",
            ],
            "weights": {
                "block_structure": [128, 128],
                "dynamic": False,
                "group_size": None,
                "num_bits": 8,
                "observer": "memoryless_minmax",
                "strategy": "block",
                "symmetric": True,
                "type": "float",
            },
            "input_activations": {
                "dynamic": True,
                "group_size": 128,
                "num_bits": 8,
                "strategy": "group",
                "symmetric": True,
                "type": "float",
            },
            "output_activations": None,
        },
        "group_1": {
            "format": "nvfp4-pack-quantized",
            "targets": [r"re:.*feed_forward\.experts\.(up|down)_proj.*"],
            "weights": {
                "dynamic": False,
                "group_size": 16,
                "num_bits": 4,
                "observer": "memoryless_minmax",
                "scale_dtype": "torch.float8_e4m3fn",
                "strategy": "tensor_group",
                "symmetric": True,
                "type": "float",
            },
            "input_activations": {
                "dynamic": "local",
                "group_size": 16,
                "num_bits": 4,
                "scale_dtype": "torch.float8_e4m3fn",
                "strategy": "tensor_group",
                "symmetric": True,
                "type": "float",
            },
            "output_activations": None,
        },
    },
    "format": "mixed-precision",
    "ignore": [
        "layers.0.feed_forward.up",
        "layers.0.feed_forward.down",
        "layers.1.feed_forward.gate_kernel",
    ],
    "kv_cache_scheme": None,
    "moe_sparsity_config": None,
    "quant_method": "compressed-tensors",
    "quantization_status": "compressed",
}


def test_compressed_tensors_weight_names_are_mapped():
    mapper = ErgoForCausalLM.hf_to_vllm_mapper
    # The quantized tensors use this implementation's module names and only
    # gain the `model.` prefix.
    assert (
        mapper.map_name("layers.1.feed_forward.shared_expert.up_proj.weight_scale")
        == "model.layers.1.feed_forward.shared_expert.up_proj.weight_scale"
    )
    assert (
        mapper.map_name("layers.1.feed_forward.experts.up_proj.weight_packed")
        == "model.layers.1.feed_forward.experts.up_proj.weight_packed"
    )
    # BF16 checkpoints store the router and the shared expert bare.
    assert (
        mapper.map_name("layers.1.feed_forward.shared_up_proj")
        == "model.layers.1.feed_forward.shared_expert.up_proj.weight"
    )
    assert (
        mapper.map_name("layers.1.feed_forward.gate_kernel")
        == "model.layers.1.feed_forward.gate.weight"
    )


def test_compressed_tensors_config_targets_resolve_schemes():
    config = CompressedTensorsConfig.from_config(copy.deepcopy(_QUANT_CONFIG))
    linear = nn.Linear(8, 8)
    # FP8-block attention and shared expert.
    for name in (
        "model.layers.1.attention.wqkv",
        "model.layers.1.feed_forward.shared_expert.up_proj",
    ):
        scheme = config.get_scheme_dict(linear, name)
        assert scheme is not None, name
        assert scheme["weights"].num_bits == 8
    # NVFP4 stacked routed experts, matched through the stacked probe
    # `experts.{up,down}_proj` that the FusedMoE quant method builds.
    scheme = config.get_scheme_dict(
        linear, "model.layers.1.feed_forward.experts.up_proj"
    )
    assert scheme is not None
    assert scheme["format"] == "nvfp4-pack-quantized"
    # Neither the dense FFN nor the router is targeted.
    assert config.get_scheme_dict(linear, "model.layers.0.feed_forward.up") is None
    assert config.get_scheme_dict(linear, "model.layers.1.feed_forward.gate") is None
