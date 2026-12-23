# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight-layout normalization for the FlashInfer CuTeDSL MoE backends."""

import gc
import weakref

import pytest
import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
    NvFp4MoeBackend,
    make_nvfp4_moe_quant_config,
)
from vllm.model_executor.layers.quantization.utils.flashinfer_fp4_moe import (
    nvfp4_swizzled_scale_to_cutedsl_mma_view,
    reorder_w13_to_w31_for_flashinfer_cutedsl,
)
from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
    interleave_w13_up_gate_for_flashinfer_cutedsl_sm90,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
    swizzle_blockscale,
)

_GATE = torch.tensor([[[1], [2], [3], [4]]])
_UP = torch.tensor([[[10], [20], [30], [40]]])
_EXPECTED = torch.cat([_UP, _GATE], dim=1)


def test_reorder_w13_swigluoai_interleaved():
    """gpt-oss w13 is [gate0, up0, gate1, ...] rather than packed [gate; up]."""
    w13 = torch.empty(1, 8, 1, dtype=_GATE.dtype)
    w13[:, 0::2] = _GATE
    w13[:, 1::2] = _UP

    out, out_scale = reorder_w13_to_w31_for_flashinfer_cutedsl(
        MoEActivation.SWIGLUOAI, w13, w13 + 100
    )

    torch.testing.assert_close(out, _EXPECTED)
    torch.testing.assert_close(out_scale, _EXPECTED + 100)


@pytest.mark.parametrize(
    "activation", [MoEActivation.SILU, MoEActivation.SWIGLUOAI_UNINTERLEAVE]
)
def test_reorder_w13_packed_layouts(activation: MoEActivation):
    w13 = torch.cat([_GATE, _UP], dim=1)

    out, out_scale = reorder_w13_to_w31_for_flashinfer_cutedsl(
        activation, w13, w13 + 100
    )

    torch.testing.assert_close(out, _EXPECTED)
    torch.testing.assert_close(out_scale, _EXPECTED + 100)


def test_interleave_w13_up_gate_for_flashinfer_cutedsl_sm90():
    """`[gate; up]` rows are regrouped as 32-row up/gate blocks,
    `[up 0:32 | gate 0:32 | up 32:64 | gate 32:64]`; the intermediate size must
    be a multiple of 32."""
    inter = 64
    gate = torch.arange(inter).reshape(1, inter, 1)
    up = gate + 100
    out = interleave_w13_up_gate_for_flashinfer_cutedsl_sm90(
        torch.cat([gate, up], dim=1)
    )
    expected = torch.cat([up[:, :32], gate[:, :32], up[:, 32:], gate[:, 32:]], dim=1)
    torch.testing.assert_close(out, expected)
    with pytest.raises(ValueError, match="multiple of 32"):
        interleave_w13_up_gate_for_flashinfer_cutedsl_sm90(torch.zeros(1, 2 * 48, 1))


def _swizzled_scale(num_experts: int, offset: int = 0) -> torch.Tensor:
    # (E, 128, 4) is already padded, so swizzling keeps the shape.
    values = (torch.arange(num_experts * 128 * 4) + offset) % 64 / 8
    return swizzle_blockscale(
        values.reshape(num_experts, 128, 4).to(torch.float8_e4m3fn)
    )


def _mma_layout(scale: torch.Tensor) -> torch.Tensor:
    from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout

    e, m, k = scale.shape
    return convert_sf_to_mma_layout(
        scale.clone().reshape(e * m, k), m=m, k=k * 16, num_groups=e, sf_vec_size=16
    )


class _SwizzledScaleLayer(torch.nn.Module):
    """Swizzled NVFP4 MoE block-scales whose Parameters carry the layer's bound
    weight loader, as `RoutedExperts` parameters do."""

    def __init__(self, num_experts: int = 2):
        super().__init__()
        for name in ("w13_weight_scale", "w2_weight_scale"):
            scale = torch.nn.Parameter(
                _swizzled_scale(num_experts), requires_grad=False
            )
            scale.weight_loader = self.weight_loader
            setattr(self, name, scale)

    def weight_loader(self, *args):
        pass


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cutedsl_mma_view_of_swizzled_layer():
    """The MMA view of a swizzled scale Parameter has FlashInfer's layout,
    follows in-place reloads, and does not keep the layer alive."""
    pytest.importorskip("flashinfer.cute_dsl.utils")
    layer = _SwizzledScaleLayer()
    layer.mma_scale = nvfp4_swizzled_scale_to_cutedsl_mma_view(layer.w13_weight_scale)
    expected = _mma_layout(layer.w13_weight_scale.data)
    assert torch.equal(layer.mma_scale.view(torch.uint8), expected.view(torch.uint8))

    layer.w13_weight_scale.copy_(_swizzled_scale(2, offset=1))
    expected = _mma_layout(layer.w13_weight_scale.data)
    assert torch.equal(layer.mma_scale.view(torch.uint8), expected.view(torch.uint8))

    layer_ref = weakref.ref(layer)
    del layer
    gc.collect()
    assert layer_ref() is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cutedsl_nvfp4_quant_config_does_not_leak_layer():
    """The CuTeDSL quant config built by the NVFP4 oracle views the layer's
    scales without keeping the layer alive."""
    pytest.importorskip("flashinfer.cute_dsl.utils")
    layer = _SwizzledScaleLayer()
    ones = torch.ones(2, device="cuda")
    layer.moe_quant_config = make_nvfp4_moe_quant_config(
        backend=NvFp4MoeBackend.FLASHINFER_CUTEDSL,
        w13_scale=layer.w13_weight_scale,
        w2_scale=layer.w2_weight_scale,
        w13_scale_2=ones,
        w2_scale_2=ones,
        a13_scale=ones,
        a2_scale=ones,
        layer=layer,
    )
    qc = layer.moe_quant_config
    assert qc.w1_scale.data_ptr() == layer.w13_weight_scale.data_ptr()
    assert qc.w2_scale.data_ptr() == layer.w2_weight_scale.data_ptr()

    layer_ref = weakref.ref(layer)
    del layer, qc
    gc.collect()
    assert layer_ref() is None
