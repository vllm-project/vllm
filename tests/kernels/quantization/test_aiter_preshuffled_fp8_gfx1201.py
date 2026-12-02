# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util

import pytest
import torch

import vllm.model_executor.kernels.linear.scaled_mm.aiter as aiter_kernels
from vllm.model_executor.kernels.linear.scaled_mm.aiter import (
    AiterPreshuffledPerTokenFp8ScaledMMLinearKernel,
)
from vllm.model_executor.kernels.linear.scaled_mm.ScaledMMLinearKernel import (
    FP8ScaledMMLinearLayerConfig,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_fp8_min_max,
    kFp8DynamicTokenSym,
    kFp8StaticChannelSym,
)
from vllm.platforms import current_platform


def _make_config(weight_shape: tuple[int, int]) -> FP8ScaledMMLinearLayerConfig:
    return FP8ScaledMMLinearLayerConfig(
        weight_quant_key=kFp8StaticChannelSym,
        activation_quant_key=kFp8DynamicTokenSym,
        weight_shape=weight_shape,
        input_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
    )


@pytest.fixture
def on_gfx1201(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(aiter_kernels, "_on_gfx1201", lambda: True)


@pytest.mark.parametrize("weight_shape", [(256, 128), (4096, 4096), (512, 12288)])
def test_can_implement_on_gfx1201(on_gfx1201, weight_shape: tuple[int, int]):
    # gfx1201 has no tuned-config lookup, so any shape within the limits works.
    can_implement, reason = (
        AiterPreshuffledPerTokenFp8ScaledMMLinearKernel.can_implement(
            _make_config(weight_shape)
        )
    )

    assert can_implement
    assert reason is None


@pytest.mark.parametrize("weight_shape", [(4096, 144), (272, 4096), (4096, 64)])
def test_can_implement_rejects_unaligned_shapes_on_gfx1201(
    on_gfx1201, weight_shape: tuple[int, int]
):
    n, k = weight_shape
    can_implement, reason = (
        AiterPreshuffledPerTokenFp8ScaledMMLinearKernel.can_implement(
            _make_config(weight_shape)
        )
    )

    assert not can_implement
    assert reason == (
        "gfx1201 kernel requires N % 256 == 0 and K % 128 == 0, "
        f"received N={n} and K={k}."
    )


@pytest.mark.parametrize(
    ("linear_enabled", "gemm_available", "expected"),
    [
        (True, True, True),
        (True, False, False),
        (False, True, False),
    ],
)
def test_is_supported_on_gfx1201(
    on_gfx1201,
    monkeypatch: pytest.MonkeyPatch,
    linear_enabled: bool,
    gemm_available: bool,
    expected: bool,
):
    # The CDNA-only is_linear_fp8_enabled() must not decide on gfx1201; the RDNA
    # switch and the presence of the gfx1201 GEMM in aiter do.
    monkeypatch.setattr(aiter_kernels.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(
        aiter_kernels.rocm_aiter_ops, "is_rdna_linear_enabled", lambda: linear_enabled
    )
    monkeypatch.setattr(
        aiter_kernels.rocm_aiter_ops, "is_linear_fp8_enabled", lambda: False
    )
    monkeypatch.setattr(
        aiter_kernels, "_gfx1201_gemm_available", lambda: gemm_available
    )

    is_supported, _ = AiterPreshuffledPerTokenFp8ScaledMMLinearKernel.is_supported()

    assert is_supported is expected


def _gfx1201_aiter_available() -> bool:
    if not (current_platform.is_rocm() and current_platform.supports_fp8()):
        return False
    if importlib.util.find_spec("aiter") is None:
        return False
    return importlib.util.find_spec("aiter.ops.gfx1201_gemm_a8w8") is not None


@pytest.mark.skipif(
    not (_gfx1201_aiter_available() and aiter_kernels._on_gfx1201()),
    reason="Requires gfx1201 + aiter with the gfx1201 FP8 GEMM",
)
@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize("bias_scale", [None, 8.0])
def test_forward_accuracy_on_gfx1201(
    monkeypatch: pytest.MonkeyPatch, bias_scale: float | None
):
    """The kernel output should match a GEMM of the dequantized fp8 operands."""
    from vllm._aiter_ops import rocm_aiter_ops

    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_LINEAR", "1")
    rocm_aiter_ops.refresh_env_variables()

    torch.manual_seed(0)
    weight_shape = (512, 4096)  # (N, K)
    fp8_dtype = current_platform.fp8_dtype()
    fp8_max = get_fp8_min_max()[1]
    device = torch.device("cuda")

    w_bf16 = torch.randn(weight_shape, dtype=torch.bfloat16, device=device)
    w_amax = w_bf16.abs().amax(dim=1, keepdim=True).to(torch.float32)
    w_scale = (w_amax / fp8_max).clamp(min=1e-12)
    w_fp8 = (w_bf16.to(torch.float32) / w_scale).clamp(-fp8_max, fp8_max).to(fp8_dtype)
    w_dequant = w_fp8.to(torch.float32) * w_scale

    layer = torch.nn.Module()
    # Before process_weights_after_loading the weight is the [K, N] view.
    layer.weight = torch.nn.Parameter(w_fp8.t(), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(w_scale, requires_grad=False)
    layer.input_scale = None
    layer.input_scale_ub = None

    kernel = AiterPreshuffledPerTokenFp8ScaledMMLinearKernel(
        _make_config(weight_shape),
        layer_param_names=("weight", "weight_scale", "input_scale", "input_scale_ub"),
    )
    kernel.process_weights_after_loading(layer)

    x = torch.randn(32, weight_shape[1], dtype=torch.bfloat16, device=device)
    bias = None
    if bias_scale is not None:
        bias = bias_scale * torch.randn(
            weight_shape[0], dtype=torch.bfloat16, device=device
        )
    out = kernel.apply_weights(layer, x, bias)

    x_scale = (x.float().abs().amax(dim=1, keepdim=True) / fp8_max).clamp(min=1e-12)
    x_fp8 = (x.float() / x_scale).clamp(-fp8_max, fp8_max).to(fp8_dtype)
    expected = (x_fp8.to(torch.float32) * x_scale) @ w_dequant.t()
    if bias is not None:
        expected = expected + bias.to(torch.float32)

    assert out.shape == (32, weight_shape[0])
    assert out.dtype == torch.bfloat16
    if bias is None:
        # Only the bf16 rounding of the result is left.
        torch.testing.assert_close(out.float(), expected, rtol=1e-2, atol=5e-2)
    else:
        # The bias is added after the GEMM has rounded to bf16, so the result
        # carries two roundings; a missing or wrong bias is off by far more.
        assert (out.float() - expected).abs().max() < 3.0
    rocm_aiter_ops.refresh_env_variables()
