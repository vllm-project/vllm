# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo checkpoint loading and expert weight preparation."""

import importlib
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.kernels.moe.utils import make_dummy_moe_config
from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.quantization import QuantizationConfigArgs
from vllm.model_executor.layers.fused_moe.config import (
    MoEActivation,
    mxfp4_w4a16_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
    MarlinExperts,
)
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.model_executor.layers.quantization.online.base import (
    OnlineQuantizationConfig,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    prepare_moe_mxfp4_layer_for_marlin,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.ergo import ErgoForCausalLM
from vllm.platforms import current_platform

# The platform's own Ergo implementation.
non_expert_linear_quant_config = importlib.import_module(
    f"vllm.models.ergo.{'amd' if current_platform.is_rocm() else 'nvidia'}.moe"
).non_expert_linear_quant_config

HIDDEN, HEADS, KV_HEADS, HEAD_DIM = 128, 4, 2, 32
# `(physical expert, local slot, logical expert)` of this rank's experts.
LOCAL_SLOTS = [(0, 0, 1), (1, 1, 3)]


def _bare_ergo(*layers: nn.Module, prequant: bool = False) -> ErgoForCausalLM:
    """An `ErgoForCausalLM` holding only `layers`, so that its own
    `load_weights` runs on CPU without building the MoE layers."""
    model = ErgoForCausalLM.__new__(ErgoForCausalLM)
    nn.Module.__init__(model)
    model._is_prequant_experts = prequant
    model._initial_slots = LOCAL_SLOTS
    model.model = nn.Module()
    model.model.layers = nn.ModuleList(layers)
    return model


def _moe_layer(experts: nn.Module) -> nn.Module:
    layer = nn.Module()
    layer.feed_forward = nn.Module()
    layer.feed_forward.experts = experts
    return layer


def _record_loads(module: nn.Module, shapes: dict[str, tuple[int, ...]]) -> list:
    """Gives `module` parameters of `shapes` whose loader records
    `(name, shard_id, expert_id, tensor)`."""
    calls: list = []

    def loader(param, loaded_weight, weight_name, shard_id, expert_id):
        calls.append((weight_name, shard_id, expert_id, loaded_weight.clone()))

    for name, shape in shapes.items():
        param = nn.Parameter(torch.zeros(shape), requires_grad=False)
        param.weight_loader = loader
        setattr(module, name, param)
    return calls


def _assert_loads(calls: list, expected: list) -> None:
    assert [c[:3] for c in calls] == [e[:3] for e in expected]
    for call, exp in zip(calls, expected):
        assert torch.equal(call[3], exp[3]), call[:3]


def _routed_expert_model(
    shapes: dict[str, tuple[int, ...]], prequant: bool
) -> tuple[ErgoForCausalLM, list]:
    routed = nn.Module()
    calls = _record_loads(routed, shapes)
    experts = nn.Module()
    experts.routed_experts = routed
    return _bare_ergo(nn.Module(), _moe_layer(experts), prequant=prequant), calls


def _ergo_attention_only(quant_config) -> ErgoForCausalLM:
    attention = nn.Module()
    attention.wqkv = QKVParallelLinear(
        HIDDEN,
        HEAD_DIM,
        HEADS,
        KV_HEADS,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=quant_config,
        prefix="model.layers.0.attention.wqkv",
    )
    attention.wo = RowParallelLinear(
        HEADS * HEAD_DIM,
        HIDDEN,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=quant_config,
        prefix="model.layers.0.attention.wo",
    )
    block = nn.Module()
    block.attention = attention
    return _bare_ergo(block)


def _dequantized(layer: nn.Module) -> torch.Tensor:
    if layer.weight.dtype == torch.bfloat16:
        return layer.weight.float()
    # Per-channel FP8 stores the weight as `[in, out]`.
    return layer.weight.t().float() * layer.weight_scale.float()


@pytest.mark.parametrize("linear", [None, "fp8_per_channel"])
@override_parallel_groups(SingleRankGroup())
def test_attention_linears_load_the_checkpoint(linear) -> None:
    """The fused wqkv and the plain wo hold the checkpoint weights, unquantized
    or quantized online, which processes a layer only through its loaders."""
    config = VllmConfig()
    config.model_config = SimpleNamespace(
        dtype=torch.bfloat16, quantization_config=None
    )
    quant_config = (
        None
        if linear is None
        else OnlineQuantizationConfig(QuantizationConfigArgs(linear=linear))
    )
    g = torch.Generator().manual_seed(0)
    wqkv = torch.randn((HEADS + 2 * KV_HEADS) * HEAD_DIM, HIDDEN, generator=g)
    wo = torch.randn(HIDDEN, HEADS * HEAD_DIM, generator=g)
    with set_current_vllm_config(config):
        model = _ergo_attention_only(quant_config)
        model.load_weights(
            [
                ("layers.0.attention.wqkv.weight", wqkv.bfloat16()),
                ("layers.0.attention.wo.weight", wo.bfloat16()),
            ]
        )

    attention = model.model.layers[0].attention
    # One e4m3 rounding step is 2^-4 relative; a layer left unloaded is all zero.
    for layer, expected in ((attention.wqkv, wqkv), (attention.wo, wo)):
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


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA for Marlin")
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


def test_ergo_mxfp4_weight_loader_routes_weights_and_scales() -> None:
    """MXFP4 experts `[E, out, in // 2]` and UE8M0 scales `[E, out, in // 32]`
    load untransposed into the physical experts of their logical ids."""
    model, calls = _routed_expert_model(
        {
            "w13_weight": (2, 64, 64),
            "w13_weight_scale": (2, 64, 4),
            "w2_weight": (2, 128, 32),
            "w2_weight_scale": (2, 128, 2),
        },
        prequant=True,
    )
    checkpoint = {
        "up_proj": torch.randint(256, (4, 64, 64), dtype=torch.uint8),
        "up_proj_scale": torch.randint(256, (4, 64, 4), dtype=torch.uint8),
        "down_proj": torch.randint(256, (4, 128, 32), dtype=torch.uint8),
        "down_proj_scale": torch.randint(256, (4, 128, 2), dtype=torch.uint8),
    }
    params = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")

    loaded = model.load_weights(
        [(f"layers.1.feed_forward.{name}", t) for name, t in checkpoint.items()]
    )

    prefix = "model.layers.1.feed_forward.experts.routed_experts."
    assert loaded == {prefix + param for param in params}
    _assert_loads(
        calls,
        [
            (
                param,
                "w1" if param.startswith("w13") else "w2",
                physical,
                tensor[logical],
            )
            for param, tensor in zip(params, checkpoint.values())
            for physical, _, logical in LOCAL_SLOTS
        ],
    )


def test_ergo_unslabbed_bf16_weight_loader_transposes_experts() -> None:
    """`Amazon-FMR/Ergo-bf16` stores whole-layer `[E, in, out]` experts without
    `[first:end]` slab suffixes; they load transposed."""
    model, calls = _routed_expert_model(
        {"w13_weight": (2, 64, 128), "w2_weight": (2, 128, 64)}, prequant=False
    )
    up = torch.randn(4, 128, 64).bfloat16()
    down = torch.randn(4, 64, 128).bfloat16()

    loaded = model.load_weights(
        [
            ("layers.1.feed_forward.up_proj", up),
            ("layers.1.feed_forward.down_proj", down),
        ]
    )

    prefix = "model.layers.1.feed_forward.experts.routed_experts."
    assert loaded == {prefix + "w13_weight", prefix + "w2_weight"}
    _assert_loads(
        calls,
        [
            (param, shard, physical, tensor[logical].t())
            for param, shard, tensor in (
                ("w13_weight", "w1", up),
                ("w2_weight", "w2", down),
            )
            for physical, _, logical in LOCAL_SLOTS
        ],
    )


@pytest.mark.parametrize(
    "name,match",
    [
        ("layers.1.feed_forward.up_proj_scale", "Unexpected expert scale"),
        ("layers.0.attention.bogus", "Unknown Ergo tensor layers.0.attention.bogus"),
    ],
)
def test_ergo_unexpected_tensor_raises_value_error(name, match) -> None:
    """Expert scales without a pre-quantized expert config and unknown tensors
    raise with the checkpoint name."""
    model = _bare_ergo(nn.Module(), nn.Module())
    with pytest.raises(ValueError, match=match):
        model.load_weights([(name, torch.ones(4, 64, 4, dtype=torch.uint8))])
