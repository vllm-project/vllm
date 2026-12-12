# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import partial

import pytest
import torch
import torch.nn as nn
from transformers import ApertusConfig
from transformers.models.apertus.modeling_apertus import (
    ApertusMLP as HfApertusMLP,
)

from vllm.model_executor.layers.activation import GeluAndMul, SiluAndMul
from vllm.model_executor.layers.quantization.base_config import (
    QuantizeMethodBase,
)
from vllm.model_executor.models.apertus import ApertusMLP
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.platforms import CpuArchEnum, current_platform
from vllm.utils.torch_utils import set_default_torch_dtype


@pytest.mark.skipif(
    not current_platform.is_cpu()
    or current_platform.get_cpu_architecture() == CpuArchEnum.POWERPC,
    reason="Native CPU activations require a non-PowerPC CPU platform",
)
@pytest.mark.parametrize(
    "activation_factory,reference",
    [
        (SiluAndMul, nn.SiLU()),
        (GeluAndMul, nn.GELU()),
        (partial(GeluAndMul, approximate="tanh"), nn.GELU(approximate="tanh")),
    ],
    ids=["silu", "gelu", "gelu_tanh"],
)
def test_cpu_act_and_mul_without_compiled_ops(
    default_vllm_config, monkeypatch, activation_factory, reference
):
    """CPU activations must construct and run without compiled wheel operators."""
    default_vllm_config.compilation_config.custom_ops = ["all"]
    monkeypatch.setattr(torch.ops, "_C", object())
    x = torch.tensor([[-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0]], device="cpu")

    layer = activation_factory()

    torch.testing.assert_close(layer(x), reference(x[:, :4]) * x[:, 4:])


@pytest.mark.usefixtures("default_vllm_config", "dist_init")
@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32],
    ids=["fp16", "bf16", "fp32"],
)
def test_apertus_mlp_xielu_respects_default_dtype(dtype: torch.dtype) -> None:
    """XIELU must follow the active default dtype so ApertusMLP works in fp16/fp32."""
    torch.manual_seed(0)
    ckpt_dtype = torch.float32 if dtype is torch.float32 else torch.bfloat16
    cfg = ApertusConfig(
        hidden_size=8,
        intermediate_size=16,
        hidden_act="xielu",
        dtype=ckpt_dtype,
    )
    ckpt_mlp = HfApertusMLP(cfg).to(ckpt_dtype)
    weights = {k: v.clone() for k, v in ckpt_mlp.state_dict().items()}
    weights["act_fn.alpha_p"].fill_(0.37)
    weights["act_fn.alpha_n"].fill_(-0.83)
    ckpt_mlp.load_state_dict(weights)
    hf_mlp = ckpt_mlp.to(device=current_platform.device_type, dtype=dtype)

    with (
        torch.device(current_platform.device_type),
        set_default_torch_dtype(dtype),
    ):
        mlp = ApertusMLP(hidden_size=8, intermediate_size=16, hidden_act="xielu")
    AutoWeightsLoader(mlp).load_weights(weights.items())
    for module in mlp.modules():
        quant_method = getattr(module, "quant_method", None)
        if isinstance(quant_method, QuantizeMethodBase):
            quant_method.process_weights_after_loading(module)

    x = torch.linspace(
        -2.0, 2.0, 16, device=current_platform.device_type, dtype=dtype
    ).view(2, 8)
    out = mlp(x)
    assert out.dtype == dtype
    torch.testing.assert_close(out, hf_mlp(x))
