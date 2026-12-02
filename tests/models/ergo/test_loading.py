# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo checkpoint loading and expert weight preparation."""

import json
from typing import Any

import pytest
import torch
from torch import nn

from tests.kernels.moe.utils import make_dummy_moe_config
from tests.models.ergo.test_model import CONFIG, _random_state, _write_checkpoint
from vllm.config import set_current_vllm_config
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.layers.fused_moe.config import (
    MoEActivation,
    mxfp4_w4a16_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
    MarlinExperts,
)
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    prepare_moe_mxfp4_layer_for_marlin,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.model_loader import get_model_loader
from vllm.model_executor.model_loader.utils import initialize_model
from vllm.models.ergo.nvidia.moe import non_expert_linear_quant_config
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

requires_cuda = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Requires CUDA for Ergo loading tests"
)
TWO_LAYER_CONFIG: dict[str, Any] = {**CONFIG, "num_hidden_layers": 2}


def _dequantized(layer: nn.Module) -> torch.Tensor:
    if layer.weight.dtype == torch.bfloat16:
        return layer.weight.float()
    return layer.weight.t().float() * layer.weight_scale.float()


@pytest.mark.parametrize("linear", [None, "fp8_per_channel"])
@requires_cuda
@pytest.mark.usefixtures("dist_init")
def test_attention_linears_load_the_checkpoint(tmp_path, linear) -> None:
    """The fused wqkv and plain wo retain their weights after loading."""
    state = _random_state(TWO_LAYER_CONFIG)
    _write_checkpoint(tmp_path, TWO_LAYER_CONFIG, state)
    config = EngineArgs(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        moe_backend="triton",
        quantization="online" if linear else None,
        quantization_config={"linear": linear} if linear else None,
    ).create_engine_config()
    with set_current_vllm_config(config):
        model = get_model_loader(config.load_config).load_model(
            config, config.model_config
        )

    attention = model.model.layers[0].attention
    # One e4m3 rounding step is 2^-4 relative; a layer left unloaded is all zero.
    for name in ("wqkv", "wo"):
        layer = getattr(attention, name)
        expected = state[f"layers.0.attention.{name}.weight"]
        if linear is None:
            torch.testing.assert_close(layer.weight.cpu(), expected, rtol=0, atol=0)
        else:
            assert layer.weight.dtype == torch.float8_e4m3fn
            expected = expected.float().cuda()
            error = (_dequantized(layer) - expected).norm() / expected.norm()
            assert error < 2**-4


def test_non_expert_linear_quant_config_skips_prequant_mxfp8() -> None:
    mxfp8_cfg = ModelOptMxFp8Config.from_config(
        {
            "quant_method": "mxfp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [1, 32],
        }
    )
    assert non_expert_linear_quant_config(mxfp8_cfg) is None


@pytest.mark.parametrize("qat_activation_key", [None, kMxfp8Dynamic])
def test_marlin_emulates_mxfp8_activations_from_the_qat_key(
    qat_activation_key,
) -> None:
    """Ergo declares MXFP8 activations for its MXFP4 and MXFP8 experts, as in
    the reference; Marlin emulates them only then."""
    moe_config = make_dummy_moe_config(
        num_experts=4,
        experts_per_token=2,
        hidden_dim=128,
        intermediate_size=64,
        activation=MoEActivation.RELU2_NO_MUL,
    )
    moe_config.qat_activation_key = qat_activation_key
    quant_config = mxfp4_w4a16_moe_quant_config(
        w1_scale=torch.ones(4, 64, 4, dtype=torch.uint8),
        w2_scale=torch.ones(4, 128, 2, dtype=torch.uint8),
    )
    marlin = MarlinExperts(moe_config=moe_config, quant_config=quant_config)
    assert marlin.emulate_mxfp8_activations is (qat_activation_key is not None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA for Marlin")
def test_prepare_moe_mxfp4_layer_for_marlin_non_gated() -> None:
    """A non-gated (ReLU²) w13 of `inter` rows repacks without halving them."""
    num_experts, hidden, inter = 2, 256, 128

    def mxfp4(rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
        weight = torch.zeros(num_experts, rows, cols // 2, dtype=torch.uint8)
        scale = torch.full((num_experts, rows, cols // 32), 127, dtype=torch.uint8)
        return weight.cuda(), scale.cuda()

    (w13, w13_s), (w2, w2_s) = mxfp4(inter, hidden), mxfp4(hidden, inter)
    layer = nn.Module()
    layer.params_dtype = torch.bfloat16
    *prepared, b13, b2 = prepare_moe_mxfp4_layer_for_marlin(
        layer, w13, w2, w13_s, w2_s, None, None
    )
    assert all(t.shape[0] == num_experts for t in prepared)
    assert b13 is None and b2 is None


def _initialize_ergo(tmp_path, *, prequant=False):
    config = TWO_LAYER_CONFIG.copy()
    if prequant:
        config["quantization_config"] = {"quant_method": "mxfp4"}
    (tmp_path / "config.json").write_text(json.dumps(config))
    vllm_config = EngineArgs(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        moe_backend="marlin" if prequant else "triton",
    ).create_engine_config()
    with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
        return initialize_model(vllm_config)


@requires_cuda
@pytest.mark.usefixtures("dist_init")
@pytest.mark.parametrize("prequant", [False, True], ids=["bf16", "mxfp4"])
def test_ergo_loads_whole_layer_experts(tmp_path, prequant) -> None:
    """Whole-layer BF16 experts transpose, while MXFP4 weights and scales do not."""
    model = _initialize_ergo(tmp_path, prequant=prequant)
    hidden = TWO_LAYER_CONFIG["hidden_size"]
    inner = TWO_LAYER_CONFIG["moe_intermediate_size"]
    count = TWO_LAYER_CONFIG["num_experts"]
    rng = torch.Generator().manual_seed(0)
    if prequant:
        tensors = {
            "up_proj": ("w13_weight", (count, inner, hidden // 2)),
            "up_proj_scale": ("w13_weight_scale", (count, inner, hidden // 32)),
            "down_proj": ("w2_weight", (count, hidden, inner // 2)),
            "down_proj_scale": ("w2_weight_scale", (count, hidden, inner // 32)),
        }
        checkpoint = {
            name: torch.randint(1, 255, shape, dtype=torch.uint8, generator=rng)
            for name, (_, shape) in tensors.items()
        }
    else:
        tensors = {
            "up_proj": ("w13_weight", (count, hidden, inner)),
            "down_proj": ("w2_weight", (count, inner, hidden)),
        }
        checkpoint = {
            name: torch.randn(shape, dtype=torch.bfloat16, generator=rng)
            for name, (_, shape) in tensors.items()
        }
    prefix = "layers.1.feed_forward"
    model.load_weights(
        (f"{prefix}.{name}", tensor) for name, tensor in checkpoint.items()
    )

    experts = model.get_submodule(f"model.{prefix}.experts.routed_experts")
    for name, (param, _) in tensors.items():
        expected = checkpoint[name]
        if not prequant:
            expected = expected.transpose(-2, -1)
        torch.testing.assert_close(
            getattr(experts, param).cpu(), expected, rtol=0, atol=0
        )


@pytest.mark.parametrize(
    "name,error,match",
    [
        ("layers.1.feed_forward.up_proj_scale", AttributeError, "w13_weight_scale"),
        ("layers.0.attention.bogus", ValueError, "no module or parameter named"),
    ],
)
@requires_cuda
@pytest.mark.usefixtures("dist_init")
def test_ergo_unexpected_tensor_raises(tmp_path, name, error, match) -> None:
    """Expert scales without a pre-quantized expert config and unknown tensors
    raise with the checkpoint name."""
    model = _initialize_ergo(tmp_path)
    with pytest.raises(error, match=match):
        model.load_weights([(name, torch.ones(4, 64, 4, dtype=torch.uint8))])
