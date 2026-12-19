# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import weakref

import pytest
import torch

from vllm.model_executor.layers.linear import LinearBase, ReplicatedLinear
from vllm.model_executor.models.colultravbert import UltraBertMLP
from vllm.model_executor.models.k2_horizon import K2HorizonMLP
from vllm.model_executor.models.qwen3 import Qwen3MLP
from vllm.model_executor.models.qwen3_moe import Qwen3MoeMLP
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.colultravbert import UltraBertConfig


@pytest.mark.parametrize("mlp_cls", [Qwen3MLP, Qwen3MoeMLP, K2HorizonMLP, UltraBertMLP])
@torch.inference_mode()
def test_gate_up_released_before_down_proj(mlp_cls, default_vllm_config, dist_init):
    expert_gate = None
    with torch.device(current_platform.device_type):
        x = torch.ones(3, 32)
        if mlp_cls is UltraBertMLP:
            config = UltraBertConfig(
                hidden_size=32, intermediate_size=64, hidden_act="silu", mlp_bias=False
            )
            mlp = mlp_cls(config)
        elif mlp_cls is Qwen3MLP:
            mlp = mlp_cls(32, 64, "silu")
        else:
            expert_gate = ReplicatedLinear(32, 1, bias=False)
            mlp = mlp_cls(32, 64, "silu", expert_gate=expert_gate)

    for layer in mlp.modules():
        if isinstance(layer, LinearBase):
            layer.weight.fill_(0.125)
            layer.quant_method.process_weights_after_loading(layer)

    gate_up = None
    released = []
    expert_inputs = []

    def remember_gate_up(_module, _args, output):
        nonlocal gate_up
        gate_up = weakref.ref(output[0])

    def check_gate_up(_module, _args):
        assert gate_up is not None
        released.append(gate_up() is None)

    mlp.gate_up_proj.register_forward_hook(remember_gate_up)
    mlp.down_proj.register_forward_pre_hook(check_gate_up)
    if expert_gate is not None:
        expert_gate.register_forward_pre_hook(
            lambda _module, args: expert_inputs.append(args[0])
        )

    mlp(x)

    assert released == [True]
    if expert_gate is not None:
        assert len(expert_inputs) == 1 and expert_inputs[0] is x
