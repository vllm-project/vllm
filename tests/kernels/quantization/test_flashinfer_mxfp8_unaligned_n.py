# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.kernels.linear import (
    FlashInferCutedslMxfp8LinearKernel,
    FlashInferCutlassMxfp8LinearKernel,
    Mxfp8LinearKernel,
    Mxfp8LinearLayerConfig,
    init_mxfp8_linear_kernel,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    dequant_mxfp8_to_bf16,
    mxfp8_e4m3_quantize,
)
from vllm.platforms import current_platform
from vllm.utils.flashinfer import autotune, has_flashinfer, has_flashinfer_cutedsl

if not (
    current_platform.is_cuda()
    and current_platform.is_device_capability_family(100)
    and has_flashinfer()
):
    pytest.skip(
        reason="FlashInfer MXFP8 linear kernels require an SM100-family GPU",
        allow_module_level=True,
    )


def _make_layer(weight: torch.Tensor) -> tuple[torch.nn.Module, torch.Tensor]:
    n, k = weight.shape
    weight_mxfp8, weight_scale = mxfp8_e4m3_quantize(
        weight, is_sf_swizzled_layout=False
    )
    weight_scale = weight_scale.view(n, k // MXFP8_BLOCK_SIZE)
    layer = torch.nn.Module()
    # The kernels take the output dtype and N from the layer, as for a real linear
    # layer.
    layer.params_dtype = weight.dtype
    layer.output_size_per_partition = n
    layer.weight = torch.nn.Parameter(weight_mxfp8, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(weight_scale, requires_grad=False)
    return layer, dequant_mxfp8_to_bf16(weight_mxfp8, weight_scale)


def _check_linear_numerics(kernel: Mxfp8LinearKernel, m: int) -> None:
    torch.manual_seed(0)
    n, k = kernel.config.weight_shape
    x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
    weight = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.05
    layer, weight_dequant = _make_layer(weight)
    kernel.process_weights_after_loading(layer)

    output = kernel.apply_weights(layer, x)
    assert output.shape == (m, n)
    assert output.is_contiguous()

    x_mxfp8, x_scale = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=False)
    x_dequant = dequant_mxfp8_to_bf16(x_mxfp8, x_scale.view(m, k // MXFP8_BLOCK_SIZE))
    reference = x_dequant.float() @ weight_dequant.float().t()
    error = (output.float() - reference).pow(2).mean().sqrt()
    assert error / reference.pow(2).mean().sqrt() < 1e-2


@pytest.mark.parametrize(
    "kernel_cls",
    [
        FlashInferCutlassMxfp8LinearKernel,
        pytest.param(
            FlashInferCutedslMxfp8LinearKernel,
            marks=pytest.mark.skipif(
                not has_flashinfer_cutedsl(), reason="requires FlashInfer CuTe-DSL"
            ),
        ),
    ],
)
@pytest.mark.parametrize("m", [1, 64])
@pytest.mark.parametrize("n", [130, 1036, 1048, 2064, 4608])
@torch.inference_mode()
def test_flashinfer_mxfp8_linear_numerics(
    kernel_cls: type[Mxfp8LinearKernel], m: int, n: int
) -> None:
    config = Mxfp8LinearLayerConfig(weight_shape=(n, 256))
    _check_linear_numerics(kernel_cls(config), m)


@pytest.mark.parametrize("m", [1, 64])
@pytest.mark.parametrize("n", [1036, 2072])
@torch.inference_mode()
def test_selected_mxfp8_linear_numerics(m: int, n: int) -> None:
    _check_linear_numerics(init_mxfp8_linear_kernel(weight_shape=(n, 256)), m)


def _cutedsl_layer(m: int, k: int = 2048):
    kernel = FlashInferCutedslMxfp8LinearKernel(Mxfp8LinearLayerConfig((1024, k)))
    torch.manual_seed(0)
    layer, _ = _make_layer(
        torch.randn((1024, k), dtype=torch.bfloat16, device="cuda") * 0.05
    )
    kernel.process_weights_after_loading(layer)
    return kernel, layer, torch.randn((m, k), dtype=torch.bfloat16, device="cuda")


@pytest.mark.skipif(not has_flashinfer_cutedsl(), reason="requires FlashInfer CuTe-DSL")
@pytest.mark.parametrize(
    "m,k,backend",
    [(8, 2048, "cutedsl_low_latency"), (16, 2048, "cute-dsl"), (8, 1024, "cute-dsl")],
)
@torch.inference_mode()
def test_cutedsl_mxfp8_autotune_small_m(m: int, k: int, backend: str) -> None:
    """M <= 8 runs cutedsl_low_latency once warm-up has tuned it (K >= 2048)."""
    from vllm.utils.flashinfer import mm_mxfp8

    kernel, layer, x = _cutedsl_layer(m, k)
    with autotune(tune_mode=True):
        kernel.autotune_small_m(layer)
    x_mxfp8, x_scale = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)
    expected = mm_mxfp8(
        x_mxfp8,
        layer.weight,
        x_scale,
        layer.weight_scale,
        out_dtype=torch.bfloat16,
        backend=backend,
    )
    torch.testing.assert_close(kernel.apply_weights(layer, x), expected, rtol=0, atol=0)
