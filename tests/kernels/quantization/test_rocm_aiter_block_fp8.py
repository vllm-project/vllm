# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AITER's block-FP8 linear on a pre-quantized (dynamic group-128) input."""

import importlib.util

import pytest
import torch

from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.kernels.linear import init_fp8_linear_kernel
from vllm.model_executor.kernels.linear.fp8.aiter import AiterFp8BlockLinearKernel
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
)
from vllm.platforms import current_platform

aiter_available = importlib.util.find_spec("aiter") is not None

pytestmark = [
    pytest.mark.skipif(
        not (
            current_platform.is_rocm()
            and current_platform.supports_fp8()
            and not current_platform.is_fp8_fnuz()
            and aiter_available
        ),
        reason="Requires ROCm + OCP FP8 support + aiter",
    ),
    pytest.mark.usefixtures("default_vllm_config"),
]


@pytest.fixture
def enable_kernel(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_LINEAR", "1")
    rocm_aiter_ops.refresh_env_variables()
    yield
    monkeypatch.undo()
    rocm_aiter_ops.refresh_env_variables()


def _make_layer(n: int, k: int) -> torch.nn.Module:
    layer = torch.nn.Module()
    w = (torch.randn(n, k, device="cuda") * 4).to(current_platform.fp8_dtype())
    layer.weight = torch.nn.Parameter(w, requires_grad=False)
    layer.weight_scale_inv = torch.nn.Parameter(
        torch.rand(n // 128, k // 128, dtype=torch.float32, device="cuda") * 0.01
        + 0.005,
        requires_grad=False,
    )
    layer.input_scale = None
    layer.input_scale_ub = None
    return layer


# Qwen3.6-27B TP1 (N, K): GDN out_proj and the dense down_proj.
@pytest.mark.parametrize("weight_shape", [(5120, 6144), (5120, 17408)])
@pytest.mark.parametrize("num_tokens", [1, 33, 512])
def test_prequantized_input_matches_self_quantized(
    enable_kernel, weight_shape: tuple[int, int], num_tokens: int
):
    """A producer that writes AITER's row-major group scales gets the product
    the kernel computes when it quantizes the input itself; column-major scales
    of the same values (the CUTLASS layout) give it too. AITER's CK GEMM is not
    run-to-run deterministic for (5120, 17408) at small M, so the outputs are
    compared with the dequantized product rather than with each other."""
    n, k = weight_shape
    kernel = init_fp8_linear_kernel(
        activation_quant_key=kFp8Dynamic128Sym,
        weight_quant_key=kFp8Static128BlockSym,
        input_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        weight_shape=weight_shape,
    )
    assert isinstance(kernel, AiterFp8BlockLinearKernel)
    assert kernel.input_quant_key() == kFp8Dynamic128Sym
    layer = _make_layer(n, k)
    w_dq = layer.weight.float() * layer.weight_scale_inv.repeat_interleave(
        128, 0
    ).repeat_interleave(128, 1)
    kernel.process_weights_after_loading(layer)

    # Spread the group maxima over rows and groups, so that scales read in the
    # wrong layout are far off.
    row_mag = torch.logspace(-1, 1, num_tokens, device="cuda")
    group_mag = torch.logspace(-1, 1, k // 128, device="cuda")
    x = (
        torch.randn(num_tokens, k, device="cuda")
        * row_mag[:, None]
        * group_mag.repeat_interleave(128)
    ).to(torch.bfloat16)
    x_q, x_s = kernel.quant_fp8(x)
    assert x_s.shape == (num_tokens, k // 128) and x_s.is_contiguous()
    ref_dq = (x_q.float() * x_s.repeat_interleave(128, 1)) @ w_dq.t()

    def rel_err(scale: torch.Tensor | None) -> float:
        if scale is None:
            out = kernel.apply_weights(layer, x)
        else:
            qa = QuantizedActivation(
                data=x_q,
                scale=scale,
                orig_dtype=x.dtype,
                orig_shape=x.shape,
                quant_key=kFp8Dynamic128Sym,
            )
            out = kernel.apply_weights(layer, qa)
        return ((out.float() - ref_dq).norm() / ref_dq.norm()).item()

    for scale in (None, x_s, x_s.t().contiguous().t()):
        assert rel_err(scale) < 1e-2
    if num_tokens > 1:
        # Column-major scale memory under a row-major view.
        assert rel_err(x_s.t().contiguous().view(num_tokens, -1)) > 0.3
