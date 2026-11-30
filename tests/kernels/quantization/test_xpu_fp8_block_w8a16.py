# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""XPU block FP8 W8A16 linear kernel vs. a dequantized reference."""

import math

import pytest
import torch

import vllm.envs as envs
from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.kernels.linear import init_fp8_linear_kernel
from vllm.model_executor.kernels.linear.scaled_mm import (
    FP8ScaledMMLinearLayerConfig,
)
from vllm.model_executor.kernels.linear.scaled_mm.xpu import (
    XPUFp8BlockScaledMMKernel,
    XPUFp8BlockScaledW8A16MMKernel,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    create_fp8_quant_key,
)
from vllm.platforms import current_platform

if not current_platform.is_xpu() or not torch.ops._xpu_C.is_xe2_arch():
    pytest.skip("Xe2 XPU only", allow_module_level=True)

BLOCK = 128
ACT_KEY = create_fp8_quant_key(static=False, group_shape=GroupShape(1, BLOCK))
WEIGHT_KEY = create_fp8_quant_key(static=True, group_shape=GroupShape(BLOCK, BLOCK))


def _make_layer(n: int, k: int, dtype: torch.dtype):
    weight = torch.randn(n, k, device="xpu", dtype=dtype) / 10
    n_blocks, k_blocks = math.ceil(n / BLOCK), k // BLOCK
    padded = torch.zeros(n_blocks * BLOCK, k, device="xpu", dtype=torch.float32)
    padded[:n] = weight.float()
    tiles = padded.view(n_blocks, BLOCK, k_blocks, BLOCK)
    amax = tiles.abs().amax(dim=(1, 3)).clamp(min=1e-6)
    scale = amax / torch.finfo(torch.float8_e4m3fn).max
    q = (tiles / scale[:, None, :, None]).to(torch.float8_e4m3fn)
    ref_w = (q.float() * scale[:, None, :, None]).view(-1, k)[:n]
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        q.view(-1, k)[:n].contiguous(), requires_grad=False
    )
    layer.weight_scale_inv = torch.nn.Parameter(scale, requires_grad=False)
    layer.input_scale = None
    return layer, ref_w


def _config(n: int, k: int, dtype: torch.dtype) -> FP8ScaledMMLinearLayerConfig:
    return FP8ScaledMMLinearLayerConfig(
        weight_quant_key=WEIGHT_KEY,
        activation_quant_key=ACT_KEY,
        input_dtype=dtype,
        out_dtype=dtype,
        weight_shape=(n, k),
    )


def test_xpu_block_fp8_kernel_selection(monkeypatch: pytest.MonkeyPatch):
    kwargs = dict(
        activation_quant_key=ACT_KEY,
        weight_quant_key=WEIGHT_KEY,
        input_dtype=torch.float16,
        out_dtype=torch.float16,
        weight_shape=(1024, 1024),
    )
    with set_current_vllm_config(VllmConfig()):
        kernel = init_fp8_linear_kernel(**kwargs)
    assert isinstance(kernel, XPUFp8BlockScaledW8A16MMKernel)

    # --linear-backend=xpu keeps the W8A8 kernel.
    config = VllmConfig(kernel_config=KernelConfig(linear_backend="xpu"))
    with set_current_vllm_config(config):
        kernel = init_fp8_linear_kernel(**kwargs)
    assert type(kernel) is XPUFp8BlockScaledMMKernel

    # VLLM_STRICT_QUANT_SCHEME=1 forbids the W8A16 activation fallback.
    monkeypatch.setattr(envs, "VLLM_STRICT_QUANT_SCHEME", True)
    with set_current_vllm_config(VllmConfig()):
        kernel = init_fp8_linear_kernel(**kwargs)
    assert type(kernel) is XPUFp8BlockScaledMMKernel


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m", [1, 7, 256])
# (1056, 1024): ragged N; (64, 1024) and (128, 128): a single N block.
@pytest.mark.parametrize(
    "n,k", [(1024, 512), (2048, 1536), (1056, 1024), (64, 1024), (128, 128)]
)
@pytest.mark.parametrize(
    "kernel_cls", [XPUFp8BlockScaledW8A16MMKernel, XPUFp8BlockScaledMMKernel]
)
def test_xpu_block_fp8_linear(kernel_cls, n, k, m, dtype):
    torch.manual_seed(0)
    layer, ref_w = _make_layer(n, k, dtype)
    x = torch.randn(m, k, device="xpu", dtype=dtype)
    with set_current_vllm_config(VllmConfig()):
        kernel = kernel_cls(_config(n, k, dtype))
        kernel.process_weights_after_loading(layer)
        out = kernel.apply_weights(layer, x)
    ref = (x.float() @ ref_w.t()).to(dtype)
    assert out.shape == (m, n)
    # W8A8 also quantizes the activation, so it needs a looser bound.
    tol = 2e-2 if kernel_cls is XPUFp8BlockScaledW8A16MMKernel else 6e-2
    torch.testing.assert_close(out, ref, atol=tol * ref.abs().max().item(), rtol=tol)
