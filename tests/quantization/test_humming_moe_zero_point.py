# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for loading asymmetric MoE zero-point parameters with
HummingMoEMethod (e.g. offline uint3/uint4 GPTQ/AWQ checkpoints).

`HummingWeightSchema` and `AWQWeightSchema` emit `scale_type` on
`weight_scale`/`scales` but omit it on `zero_point`/`qzeros`. Without
inheriting `scale_type` onto zero-point parameters in
`HummingMoEMethod.create_weights`, `prepare_moe_param` never sets
`quant_method` and `RoutedExperts.weight_loader` fails with:
    ValueError: quant method must be one of ['tensor', 'channel', 'group', 'block']
"""

from types import SimpleNamespace

import pytest
import torch

import vllm.model_executor.layers.quantization.humming as humming_mod
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization.humming import (
    HummingConfig,
    HummingLayerQuantizationConfig,
    HummingMoEMethod,
)
from vllm.utils.import_utils import has_humming


def _make_dummy_moe_config():
    return SimpleNamespace(
        in_dtype=torch.bfloat16,
        num_experts=2,
        w13_num_shards=2,
        has_bias=False,
        is_act_and_mul=True,
        tp_rank=0,
        tp_shard_with_padding=False,
        moe_parallel_config=SimpleNamespace(tp_size=1, ep_size=1),
        dp_rank=0,
        ep_rank=0,
    )


def _build_method(monkeypatch, weight_schema):
    from vllm.utils.humming import HummingInputSchema

    monkeypatch.setattr(
        humming_mod,
        "select_humming_moe_experts",
        lambda **kwargs: None,
    )
    monkeypatch.setattr(
        humming_mod,
        "check_and_fallback_input_schema",
        lambda **kwargs: kwargs["input_schema"],
    )
    qcfg = HummingLayerQuantizationConfig(
        weight_schema=weight_schema,
        input_schema=HummingInputSchema(),
    )
    moe_cfg = _make_dummy_moe_config()
    return HummingMoEMethod(qcfg, moe_cfg), moe_cfg


@pytest.mark.skipif(not has_humming(), reason="humming is not installed")
@pytest.mark.parametrize(
    "b_dtype,group_size,is_fp_zero_point,expected_quant_method",
    [
        ("uint3", 128, False, "group"),
        ("uint4", 128, False, "group"),
        ("uint4", 128, True, "group"),
        ("uint4", 0, False, "channel"),
    ],
)
def test_humming_moe_zero_point_inherits_scale_type(
    monkeypatch, b_dtype, group_size, is_fp_zero_point, expected_quant_method
):
    from vllm.utils.humming import HummingWeightSchema

    weight_schema = HummingWeightSchema(
        b_dtype=b_dtype,
        weight_scale_group_size=group_size,
        has_zero_point=True,
        is_fp_zero_point=is_fp_zero_point,
    )
    method, _ = _build_method(monkeypatch, weight_schema)

    layer = torch.nn.Module()
    method.create_weights(
        layer=layer,
        num_experts=2,
        hidden_size=256,
        intermediate_size_per_partition=256,
        params_dtype=torch.bfloat16,
    )

    assert getattr(layer.w13_zero_point, "quant_method", None) == expected_quant_method
    assert getattr(layer.w2_zero_point, "quant_method", None) == expected_quant_method


@pytest.mark.skipif(not has_humming(), reason="humming is not installed")
def test_humming_moe_awq_qzeros_inherits_group_scale_type(monkeypatch):
    from vllm.utils.humming import AWQWeightSchema

    weight_schema = AWQWeightSchema(bits=4, group_size=128, zero_point=True)
    method, _ = _build_method(monkeypatch, weight_schema)

    layer = torch.nn.Module()
    method.create_weights(
        layer=layer,
        num_experts=2,
        hidden_size=256,
        intermediate_size_per_partition=256,
        params_dtype=torch.bfloat16,
    )

    assert getattr(layer.w13_qzeros, "quant_method", None) == "group"
    assert getattr(layer.w2_qzeros, "quant_method", None) == "group"


@pytest.mark.skipif(not has_humming(), reason="humming is not installed")
def test_humming_moe_uint3_zero_point_loads_through_routed_experts(monkeypatch):
    """End-to-end check: RoutedExperts.weight_loader loads w1, w3, and w2
    packed uint3 zero_point shards accurately without raising ValueError."""
    from vllm.utils.humming import HummingWeightSchema

    weight_schema = HummingWeightSchema(
        b_dtype="uint3",
        weight_scale_group_size=128,
        has_zero_point=True,
        is_fp_zero_point=False,
    )
    method, moe_cfg = _build_method(monkeypatch, weight_schema)

    # Minimal RoutedExperts shell without requiring distributed init or GPU.
    layer = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.moe_config = moe_cfg
    layer.quant_config = HummingConfig()
    layer.quant_method = method
    layer.tp_rank = 0
    layer.tp_size = 1
    layer.ep_rank = 0
    layer.ep_size = 1
    layer.register_buffer("_expert_map", None)
    layer.global_num_experts = 2
    layer.local_num_experts = 2
    layer.use_presharded_weights = False
    layer.enable_eplb = False
    layer.layer_name = "test_moe"
    layer.expert_map_manager = SimpleNamespace(num_fused_shared_experts=0)
    layer.shared_expert_online_loader = None
    layer._map_global_expert_id_to_local_expert_id = lambda eid: eid

    method.create_weights(
        layer=layer,
        num_experts=2,
        hidden_size=256,
        intermediate_size_per_partition=512,
        params_dtype=torch.bfloat16,
        weight_loader=layer.weight_loader,
    )

    # For uint3: w1/w3 zero_point per shard is [512*3//32, 256//128] = [48, 2];
    # w2 zero_point is [256*3//32, 512//128] = [24, 4].
    w1_zp = torch.full((48, 2), 11, dtype=torch.int32)
    w3_zp = torch.full((48, 2), 22, dtype=torch.int32)
    w2_zp = torch.full((24, 4), 33, dtype=torch.int32)

    layer.w13_zero_point.weight_loader(
        param=layer.w13_zero_point,
        loaded_weight=w1_zp,
        weight_name="experts.1.gate_proj.zero_point",
        shard_id="w1",
        expert_id=1,
    )
    layer.w13_zero_point.weight_loader(
        param=layer.w13_zero_point,
        loaded_weight=w3_zp,
        weight_name="experts.1.up_proj.zero_point",
        shard_id="w3",
        expert_id=1,
    )
    layer.w2_zero_point.weight_loader(
        param=layer.w2_zero_point,
        loaded_weight=w2_zp,
        weight_name="experts.1.down_proj.zero_point",
        shard_id="w2",
        expert_id=1,
    )

    assert torch.equal(layer.w13_zero_point.data[1, :48], w1_zp)
    assert torch.equal(layer.w13_zero_point.data[1, 48:], w3_zp)
    assert torch.equal(layer.w2_zero_point.data[1], w2_zp)
