# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer's batch-invariant MXFP8 and NVFP4 linear kernels (SM10x): close to
the reference, and a row's bits do not depend on the rows around it."""

import pytest
import torch
from nvfp4_utils import FLOAT4_E2M1_MAX, FLOAT8_E4M3_MAX

from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear import (
    FlashInferBatchInvariantMxfp8LinearKernel,
    FlashInferBatchInvariantNvFp4LinearKernel,
    FlashInferCuteDslNvFp4LinearKernel,
    Mxfp8LinearLayerConfig,
)
from vllm.model_executor.kernels.linear.nvfp4 import NvFp4LinearLayerConfig
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    dequant_mxfp8_to_bf16,
    mxfp8_e4m3_quantize,
)
from vllm.utils.flashinfer import has_flashinfer_batch_invariant_gemm

if not has_flashinfer_batch_invariant_gemm():
    pytest.skip(
        reason="FlashInfer's batch-invariant GEMM needs SM10x",
        allow_module_level=True,
    )

ROWS = (1, 7, 64, 256)


@pytest.fixture(autouse=True)
def _batch_invariant_mode(monkeypatch):
    # the kernels report as supported only under the mode
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")


def _relative_rms(out: torch.Tensor, ref: torch.Tensor) -> float:
    ref = ref.float()
    return ((out.float() - ref).pow(2).mean() / ref.pow(2).mean()).sqrt().item()


def _assert_rows_match_full_batch(apply, x: torch.Tensor) -> None:
    full = apply(x)
    for m in ROWS:
        assert torch.equal(apply(x[:m]), full[:m]), f"M={m}"


@pytest.mark.parametrize("n,k", [(2048, 4096), (1036, 512)])
@torch.inference_mode()
def test_mxfp8(n: int, k: int) -> None:
    torch.manual_seed(0)
    weight = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.05
    weight_mxfp8, weight_scale = mxfp8_e4m3_quantize(
        weight, is_sf_swizzled_layout=False
    )
    weight_scale = weight_scale.view(n, k // MXFP8_BLOCK_SIZE)
    weight_dequant = dequant_mxfp8_to_bf16(weight_mxfp8, weight_scale)
    layer = torch.nn.Module()
    layer.params_dtype = torch.bfloat16
    layer.output_size_per_partition = n
    layer.weight = torch.nn.Parameter(weight_mxfp8, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(weight_scale, requires_grad=False)
    kernel = FlashInferBatchInvariantMxfp8LinearKernel(
        Mxfp8LinearLayerConfig(weight_shape=(n, k))
    )
    kernel.process_weights_after_loading(layer)

    x = torch.randn((300, k), dtype=torch.bfloat16, device="cuda")
    x_mxfp8, x_scale = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=False)
    x_dequant = dequant_mxfp8_to_bf16(x_mxfp8, x_scale.view(300, k // 32))
    out = kernel.apply_weights(layer, x)
    assert out.shape == (300, n)
    assert _relative_rms(out, x_dequant.float() @ weight_dequant.float().t()) < 1e-2
    _assert_rows_match_full_batch(lambda rows: kernel.apply_weights(layer, rows), x)


@pytest.mark.parametrize("n,k", [(2048, 4096), (150, 512)])
@torch.inference_mode()
def test_nvfp4(n: int, k: int) -> None:
    torch.manual_seed(0)
    x = torch.randn((300, k), dtype=torch.bfloat16, device="cuda")
    weight = torch.randn((n, k), dtype=torch.bfloat16, device="cuda")
    # static global scales, as in a checkpoint
    input_scale = (FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / x.abs().max()).float()
    weight_scale = (FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / weight.abs().max()).float()
    weight_fp4, weight_blockscale = ops.scaled_fp4_quant(
        weight, weight_scale, is_sf_swizzled_layout=False
    )
    layer = torch.nn.Module()
    layer.input_size_per_partition = k
    layer.output_size_per_partition = n
    layer.weight = weight_fp4
    layer.weight_scale = weight_blockscale
    layer.input_global_scale_inv = input_scale
    layer.alpha = (input_scale * weight_scale).reciprocal()
    kernel = FlashInferBatchInvariantNvFp4LinearKernel(NvFp4LinearLayerConfig())
    # the CuTe-DSL kernel shares the layout, so one processed layer serves both
    kernel.process_weights_after_loading(layer)
    reference = FlashInferCuteDslNvFp4LinearKernel(NvFp4LinearLayerConfig())

    out = kernel.apply_weights(layer, x)
    assert out.shape == (300, n)
    assert _relative_rms(out, reference.apply_weights(layer, x)) < 1e-2
    _assert_rows_match_full_batch(lambda rows: kernel.apply_weights(layer, rows), x)
