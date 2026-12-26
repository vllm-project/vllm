# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for releasing oversized source storage on Humming
`force_requant` (e.g. FP8 -> UINT4/UINT3/MXFP4).

Without tagging pre-requantization parameters with `requantization_source=True`,
`replace_parameter()` copies the smaller requantized tensor into the original
parameter's storage via `_in_own_storage()`, permanently pinning the full
higher-bitwidth allocation in GPU memory.
"""

import pytest
import torch

from vllm.model_executor.layers.quantization.utils.humming.linear import (
    mark_requantization_sources,
    replace_layer_parameters,
)
from vllm.model_executor.layers.quantization.utils.humming.moe import (
    _replace_layer_parameters,
)
from vllm.utils.import_utils import has_humming


def _dummy_loader(param, loaded_weight):
    param.data.copy_(loaded_weight)


def test_linear_force_requant_releases_oversized_storage():
    """Shrinking a linear weight (FP8 -> INT4 bytes) must not pin FP8 storage."""
    layer = torch.nn.Module()
    fp8_weight = torch.nn.Parameter(
        torch.empty((512, 256), dtype=torch.int32), requires_grad=False
    )
    fp8_weight.weight_loader = _dummy_loader
    layer.register_parameter("weight", fp8_weight)
    layer.register_parameter(
        "weight_scale",
        torch.nn.Parameter(
            torch.ones((512, 4), dtype=torch.bfloat16), requires_grad=False
        ),
    )

    orig_storage_bytes = layer.weight.untyped_storage().nbytes()
    int4_weight = torch.empty((512, 128), dtype=torch.int32)
    int4_scale = torch.ones((512, 8), dtype=torch.bfloat16)
    int4_zp = torch.zeros((64, 8), dtype=torch.int32)

    names = [n for n in layer._parameters if n != "bias"]
    mark_requantization_sources(layer, names)
    replace_layer_parameters(
        layer,
        {"weight": int4_weight, "weight_scale": int4_scale, "zero_point": int4_zp},
        names,
    )

    new_storage_bytes = layer.weight.untyped_storage().nbytes()
    assert new_storage_bytes == int4_weight.numel() * int4_weight.element_size()
    assert new_storage_bytes == orig_storage_bytes // 2
    assert layer.weight.weight_loader is _dummy_loader
    # Subsequent transforms (Step 3) must see a clean parameter without the source tag.
    assert not getattr(layer.weight, "requantization_source", False)


def test_moe_force_requant_releases_oversized_storage():
    """Shrinking MoE w13/w2 weights (FP8 -> INT4/INT3) must release FP8 storage."""
    layer = torch.nn.Module()
    w13_fp8 = torch.nn.Parameter(
        torch.empty((8, 256, 128), dtype=torch.int32), requires_grad=False
    )
    w13_fp8.weight_loader = _dummy_loader
    layer.register_parameter("w13_weight", w13_fp8)
    layer.register_parameter(
        "w13_weight_scale",
        torch.nn.Parameter(
            torch.ones((8, 2, 4), dtype=torch.float32), requires_grad=False
        ),
    )
    layer.register_parameter(
        "w13_bias",
        torch.nn.Parameter(
            torch.zeros((8, 256), dtype=torch.bfloat16), requires_grad=False
        ),
    )

    orig_w13_bytes = layer.w13_weight.untyped_storage().nbytes()
    orig_bias_ptr = layer.w13_bias.untyped_storage().data_ptr()

    w13_int4 = torch.empty((8, 256, 64), dtype=torch.int32)
    w13_scale = torch.ones((8, 256, 4), dtype=torch.bfloat16)

    source_names = [
        n for n in layer._parameters if n.startswith("w13_") and not n.endswith("_bias")
    ]
    mark_requantization_sources(layer, source_names)
    _replace_layer_parameters(
        layer,
        "w13",
        {"weight": w13_int4, "weight_scale": w13_scale},
        preserve_bias=True,
    )

    new_w13_bytes = layer.w13_weight.untyped_storage().nbytes()
    assert new_w13_bytes == w13_int4.numel() * w13_int4.element_size()
    assert new_w13_bytes == orig_w13_bytes // 2
    assert layer.w13_weight.weight_loader is _dummy_loader
    # Bias must stay untouched and keep its original storage.
    assert layer.w13_bias.untyped_storage().data_ptr() == orig_bias_ptr
    assert not getattr(layer.w13_bias, "requantization_source", False)


def test_mark_requantization_sources_preserves_direct_reload_ckpt():
    """Parameters carrying direct-reload `_ckpt` metadata must keep storage."""
    layer = torch.nn.Module()
    param = torch.nn.Parameter(
        torch.empty((64, 64), dtype=torch.int32), requires_grad=False
    )
    param._ckpt = object()
    layer.register_parameter("weight", param)

    mark_requantization_sources(layer, ["weight"])
    assert not getattr(layer.weight, "requantization_source", False)


@pytest.mark.skipif(not has_humming(), reason="humming is not installed")
def test_process_single_sublayer_force_requant_frees_source_storage(monkeypatch):
    """End-to-end check on `_process_single_sublayer`: FP8 -> INT4 requant
    must replace the FP8 backing storage instead of pinning it."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.quantization.utils.humming import moe as hmoe
    from vllm.utils.humming import HummingInputSchema, HummingWeightSchema

    layer = torch.nn.Module()
    layer.moe_config = SimpleNamespace(activation=SimpleNamespace(is_gated=True))
    w_fp8 = torch.nn.Parameter(
        torch.empty((4, 256, 128), dtype=torch.int32), requires_grad=False
    )
    w_fp8.weight_loader = _dummy_loader
    layer.register_parameter("w13_weight", w_fp8)
    layer.register_parameter(
        "w13_weight_scale",
        torch.nn.Parameter(
            torch.ones((4, 256, 4), dtype=torch.bfloat16), requires_grad=False
        ),
    )
    orig_bytes = layer.w13_weight.untyped_storage().nbytes()

    src_schema = HummingWeightSchema(b_dtype="float8e4m3", weight_scale_group_size=128)
    dst_schema = HummingWeightSchema(
        b_dtype="uint4", weight_scale_group_size=128, has_zero_point=True
    )

    def _fake_requant(self, tensors, target_weight_schema, param_dtype):
        return {
            "weight": torch.empty((4, 256, 64), dtype=torch.int32),
            "weight_scale": torch.ones((4, 256, 4), dtype=torch.bfloat16),
            "zero_point": torch.zeros((4, 32, 4), dtype=torch.int32),
        }

    def _fake_prepare(**kwargs):
        return SimpleNamespace(tag="dummy_cfg")

    monkeypatch.setattr(HummingWeightSchema, "requant_tensors", _fake_requant)
    monkeypatch.setattr(hmoe, "_prepare_and_transform_sublayer", _fake_prepare)
    monkeypatch.setattr(
        hmoe.humming_schema,
        "check_and_fallback_input_schema",
        lambda **kwargs: kwargs["input_schema"],
    )

    final_w, _, _ = hmoe._process_single_sublayer(
        layer=layer,
        sublayer_name="w13",
        shape_n=256,
        shape_k=512,
        weight_schema=src_schema,
        input_schema=HummingInputSchema(),
        has_bias=False,
        num_experts=4,
        param_dtype=torch.bfloat16,
        force_weight_schema=dst_schema,
    )

    assert final_w == dst_schema
    assert layer.w13_weight.untyped_storage().nbytes() == orig_bytes // 2
    assert layer.w13_weight.weight_loader is _dummy_loader
