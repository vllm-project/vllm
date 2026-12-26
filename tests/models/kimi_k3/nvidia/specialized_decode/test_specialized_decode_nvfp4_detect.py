# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The specialized decode picks the NVFP4 path from the checkpoint's quant config
and refuses FP8 weights in the linears it reads itself."""

import pytest
import torch
from torch import nn

decode = pytest.importorskip(
    "vllm.models.kimi_k3.nvidia.specialized_decode.runtime.decode"
)


def _linear(dtype=torch.bfloat16):
    linear = nn.Linear(8, 8, bias=False)
    linear.weight = nn.Parameter(linear.weight.data.to(dtype), requires_grad=False)
    return linear


class _Decoder(nn.Module):
    def __init__(self, index, moe=False, fp8=()):
        super().__init__()
        self.layer_idx, self.is_moe_layer = index, moe
        self.self_attn = nn.Module()
        self.self_attn.fused_qkv_a_proj = _linear()
        self.self_attn.o_proj = _linear()
        self.mlp = nn.Module()
        if moe:
            self.mlp.gate = _linear()
            self.mlp.routed_expert_down_proj = _linear()
            self.mlp.experts = nn.Module()
            self.mlp.experts.routed_experts = nn.Module()
            self.mlp.experts.routed_experts.layer_name = (
                f"model.layers.{index}.mlp.experts"
            )
        for path in fp8:
            parent, name = path.rsplit(".", 1)
            setattr(self.get_submodule(parent), name, _linear(torch.float8_e4m3fn))


def test_nvfp4_routed_from_the_quant_config():
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptMixedPrecisionConfig,
    )

    def mixed(algo):
        layers = {"model.layers.1.mlp.experts": {"quant_algo": algo, "group_size": 16}}
        return ModelOptMixedPrecisionConfig.from_config(
            {
                "quantization": {
                    "quant_algo": "MIXED_PRECISION",
                    "quantized_layers": layers,
                }
            }
        )

    dense, moe = _Decoder(0), _Decoder(1, moe=True)
    assert decode.nvfp4_routed([dense, moe], mixed("NVFP4"))
    assert not decode.nvfp4_routed([dense, moe], mixed("MXFP8"))
    # MXFP4 checkpoints have no ModelOpt per-layer algorithms.
    assert not decode.nvfp4_routed([dense, moe], None)
    assert not decode.nvfp4_routed([dense], mixed("NVFP4"))
    # MegaMoE experts (DEP, hybrid EP) have no `routed_experts`.
    moe.mlp.experts = nn.Module()
    assert not decode.nvfp4_routed([dense, moe], mixed("NVFP4"))


def test_fp8_direct_linears_lists_only_the_linears_read_directly():
    assert decode.fp8_direct_linears([_Decoder(0), _Decoder(1, moe=True)]) == []
    layers = [
        _Decoder(2, True, fp8=("self_attn.fused_qkv_a_proj", "self_attn.o_proj")),
        _Decoder(3, True, fp8=("mlp.routed_expert_down_proj",)),
    ]
    # o_proj runs through the stock layer, so its MXFP8 kernel serves it.
    assert decode.fp8_direct_linears(layers) == [
        "layers.2.self_attn.fused_qkv_a_proj",
        "layers.3.mlp.routed_expert_down_proj",
    ]
