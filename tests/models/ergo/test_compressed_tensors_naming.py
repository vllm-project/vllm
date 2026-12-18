# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Naming support for compressed-tensors Ergo checkpoints.

The quantization config's targets and ignore list use the transformers module
names (`mlp.*`, `self_attn.qkv_proj`/`o_proj`); the mapper's substring
rules rewrite them - via `SupportsQuant` - onto this implementation's names,
together with the older `RedHatAI/Ergo-NVFP4` weight layout that keeps them
for the quantized tensors too. The updated layout keeps the native Ergo base
names for the quantized tensors and appends the compressed-tensors parameter
suffixes. CPU-only: exercises the weight mapper and the `SupportsQuant`
wiring without building the model.
"""

import copy

from torch import nn

from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
)
from vllm.model_executor.models.interfaces import SupportsQuant
from vllm.models.ergo.nvidia.model import ErgoForCausalLM

# Distilled from RedHatAI/Ergo-NVFP4's config.json: FP8-block attention and
# shared experts, NVFP4 stacked routed experts, everything else ignored.
_QUANT_CONFIG = {
    "config_groups": {
        "group_0": {
            "format": "float-quantized",
            "targets": [
                r"re:.*shared_experts\.(up_proj|down_proj)$",
                r"re:.*self_attn\.(qkv_proj|o_proj)$",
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
            "format": "float-quantized",
            "targets": [r"re:.*mlp\.experts\..*"],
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
        "layers.1.mlp.gate",
    ],
    "kv_cache_scheme": None,
    "moe_sparsity_config": None,
    "quant_method": "compressed-tensors",
    "quantization_status": "compressed",
}


class _Model(nn.Module, SupportsQuant):
    """Stands in for ErgoForCausalLM: same mapper contract, no model build."""

    hf_to_vllm_mapper = ErgoForCausalLM.hf_to_vllm_mapper

    def __init__(self, **kwargs):
        super().__init__()


def test_compressed_tensors_weight_names_are_mapped():
    mapper = ErgoForCausalLM.hf_to_vllm_mapper
    # Stacked routed experts (MoEExpertPacker output, transformers names).
    assert (
        mapper.map_name("layers.1.mlp.experts.up_proj.weight_packed")
        == "model.layers.1.feed_forward.experts.up_proj.weight_packed"
    )
    # Shared-expert FP8 block scales.
    assert (
        mapper.map_name("layers.1.mlp.shared_experts.down_proj.weight_scale")
        == "model.layers.1.feed_forward.shared_expert.down_proj.weight_scale"
    )
    # The updated layout keeps the native Ergo base names for the quantized
    # tensors: the stacked experts map through unchanged, and the FP8 shared
    # expert maps like its bare BF16 namesake.
    assert (
        mapper.map_name("layers.1.feed_forward.up_proj.weight_packed")
        == "model.layers.1.feed_forward.up_proj.weight_packed"
    )
    assert (
        mapper.map_name("layers.1.attention.wqkv.weight_scale")
        == "model.layers.1.attention.wqkv.weight_scale"
    )
    assert (
        mapper.map_name("layers.1.feed_forward.shared_up_proj.weight_scale")
        == "model.layers.1.feed_forward.shared_expert.up_proj.weight_scale"
    )
    assert (
        mapper.map_name("layers.1.feed_forward.shared_down_proj.weight")
        == "model.layers.1.feed_forward.shared_expert.down_proj.weight"
    )


def test_ergo_applies_mapper_to_compressed_tensors_config():
    assert issubclass(ErgoForCausalLM, SupportsQuant)
    config = CompressedTensorsConfig.from_config(copy.deepcopy(_QUANT_CONFIG))
    model = _Model(quant_config=config)
    # SupportsQuant.__new__ attaches the config and applies the mapper.
    assert model.quant_config is config
    assert sorted(config.target_scheme_map) == [
        r"re:.*attention\.(wqkv|wo)$",
        r"re:.*feed_forward\.experts\..*",
        r"re:.*shared_expert\.(up_proj|down_proj)$",
    ]
    # Ignore entries are mapped too (a `None` mapping would drop them).
    assert sorted(config.ignore) == [
        "model.layers.0.feed_forward.down",
        "model.layers.0.feed_forward.up",
        "model.layers.1.feed_forward.gate",
    ]
