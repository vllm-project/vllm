# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for CPU FP8 / MXFP4 scaled-mm GEMM kernels.

Covers:
  * fp8_scaled_mm_cpu (W8A16)
  * fp8_scaled_mm_with_quant (W8A8)
  * mxfp4_scaled_mm_cpu (W4A16)
  * MXFP8 linear kernels

Run `pytest tests/kernels/quantization/test_cpu_fp8_scaled_mm.py -v`.
"""

import pytest
import torch

from vllm import _cpu_ops as ops
from vllm.model_executor.kernels.linear import init_mxfp8_linear_kernel
from vllm.model_executor.kernels.linear.fp8.base import (
    Fp8LinearLayerConfig,
)
from vllm.model_executor.kernels.linear.fp8.cpu import (
    CPUFp8ChannelWiseLinearKernel,
    CPUFp8PerTensorLinearKernel,
    CPUFp8W8A16BlockLinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp4 import MxFp4LinearLayerConfig
from vllm.model_executor.kernels.linear.mxfp4.cpu import CPUMxFp4LinearKernel
from vllm.model_executor.kernels.linear.mxfp8 import Mxfp8LinearLayerConfig
from vllm.model_executor.kernels.linear.mxfp8.cpu import (
    CPUMxfp8LinearKernel,
    CPUMxfp8W8A8LinearKernel,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    dequant_mxfp8_to_bf16,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTensorSym,
    kFp8DynamicTokenSym,
    kFp8Static128BlockSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
    kMxfp4Dynamic,
)
from vllm.model_executor.layers.quantization.utils.w8a8_utils import (
    convert_to_channelwise,
)
from vllm.platforms import current_platform

if not current_platform.is_cpu():
    pytest.skip("skipping CPU-only tests", allow_module_level=True)

requires_cpu_fp8_w8a16 = pytest.mark.skipif(
    not ops._supports_cpu_fp8_w8a16, reason="fp8_scaled_mm_cpu op not available"
)
requires_cpu_fp8_w8a8 = pytest.mark.skipif(
    not ops.cpu_has_amx_fp8(),
    reason="requires native AMX-FP8 hardware",
)

if not torch.cpu._is_amx_tile_supported():
    pytest.skip("requires AMX tile support", allow_module_level=True)

FP8_MAX = torch.finfo(torch.float8_e4m3fn).max
BLOCK_SIZE = [128, 128]
GROUP_SIZE = 128


def cdiv(a: int, b: int) -> int:
    return -(a // -b)


# ---------------------------------------------------------------------------
# W8A16 helpers
# ---------------------------------------------------------------------------


def quantize_weight_block_fp8(
    weight: torch.Tensor,
    block_size: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize weight [N, K] to FP8 with block scales.

    Returns:
        fp8_weight: [N, K] float8_e4m3fn
        scales: [n_tiles, k_tiles] float32

    """
    N, K = weight.shape
    block_n, block_k = block_size
    fp8_max = torch.finfo(torch.float8_e4m3fn).max

    n_tiles = cdiv(N, block_n)
    k_tiles = cdiv(K, block_k)

    # Pad for even blocking
    pad_N = (block_n - (N % block_n)) % block_n
    pad_K = (block_k - (K % block_k)) % block_k
    if pad_N > 0 or pad_K > 0:
        weight = torch.nn.functional.pad(weight, (0, pad_K, 0, pad_N))

    # Reshape into blocks
    w_blocks = weight.view(n_tiles, block_n, k_tiles, block_k)
    w_blocks = w_blocks.permute(0, 2, 1, 3).contiguous()

    # Per-block scale
    abs_max = w_blocks.abs().amax(dim=(-2, -1), keepdim=True)
    scales = abs_max / fp8_max
    scales = torch.where(scales == 0, torch.ones_like(scales), scales)

    # Quantize
    q_fp8 = (w_blocks / scales).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)

    # Reshape back
    fp8_weight = (
        q_fp8.permute(0, 2, 1, 3)
        .contiguous()
        .view(N + pad_N, K + pad_K)[:N, :K]
        .contiguous()
    )

    scales = scales.view(n_tiles, k_tiles)
    return fp8_weight, scales


def dequant_weight_block_fp8(
    fp8_weight: torch.Tensor,
    scales: torch.Tensor,
    block_size: list[int],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize FP8 weight back to float for reference computation."""
    N, K = fp8_weight.shape
    block_n, block_k = block_size
    n_tiles, k_tiles = scales.shape

    pad_N = (block_n - (N % block_n)) % block_n
    pad_K = (block_k - (K % block_k)) % block_k
    if pad_N > 0 or pad_K > 0:
        fp8_padded = torch.nn.functional.pad(fp8_weight.float(), (0, pad_K, 0, pad_N))
    else:
        fp8_padded = fp8_weight.float()

    w_blocks = fp8_padded.view(n_tiles, block_n, k_tiles, block_k)
    w_blocks = w_blocks.permute(0, 2, 1, 3).contiguous()
    dq = w_blocks * scales.view(n_tiles, k_tiles, 1, 1)
    dq = dq.permute(0, 2, 1, 3).contiguous().view(N + pad_N, K + pad_K)
    return dq[:N, :K].to(out_dtype)


def ref_fp8_block_scaled_mm(
    x: torch.Tensor,
    fp8_weight: torch.Tensor,
    scales: torch.Tensor,
    block_size: list[int],
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Reference: dequant FP8→float32, matmul in float32, cast to out_dtype."""
    w_dq = dequant_weight_block_fp8(fp8_weight, scales, block_size, torch.float32)
    out = torch.mm(x.float(), w_dq.t())
    if bias is not None:
        out = out + bias.float()
    return out.to(out_dtype)


# ---------------------------------------------------------------------------
# W8A16 test: fp8_scaled_mm_cpu
# ---------------------------------------------------------------------------
M_SIZES = [1, 4, 16, 64, 128]
# (N, K) — weight shape is [N, K], output has N columns.
NK_SIZES = [
    (128, 256),
    (256, 512),
    (512, 1024),
    (1024, 2048),
    (5120, 5120),
    (17408, 5120),
    (5120, 17408),
]


@requires_cpu_fp8_w8a16
@pytest.mark.parametrize("M", M_SIZES)
@pytest.mark.parametrize("N,K", NK_SIZES)
@pytest.mark.parametrize("use_bias", [False, True])
def test_cpu_fp8_scaled_mm(M: int, N: int, K: int, use_bias: bool):
    """fp8_scaled_mm_cpu correctness against float reference."""
    torch.manual_seed(42)
    out_dtype = torch.bfloat16
    block_size = BLOCK_SIZE

    x = torch.randn(M, K, dtype=out_dtype) / (K**0.5)
    w_f32 = torch.randn(N, K, dtype=torch.float32) / (K**0.5)
    fp8_weight, scales = quantize_weight_block_fp8(w_f32, block_size)

    bias = torch.randn(N, dtype=torch.float32) * 0.1 if use_bias else None

    ref_out = ref_fp8_block_scaled_mm(
        x, fp8_weight, scales, block_size, bias, out_dtype
    )

    packed_weight = torch.ops._C.convert_weight_packed(fp8_weight)
    kernel_out = ops.fp8_scaled_mm_cpu(
        x,
        packed_weight,
        scales,
        block_size,
        bias,
        out_dtype,
        True,
    )

    assert kernel_out.dtype == out_dtype
    torch.testing.assert_close(kernel_out, ref_out, rtol=0.02, atol=0.01)


@requires_cpu_fp8_w8a16
@pytest.mark.parametrize("M", [1, 64])
@pytest.mark.parametrize("N,K", [(128, 256), (160, 320), (5120, 5120)])
@pytest.mark.parametrize("use_bias", [False, True])
def test_cpu_fp8_block_scaled_mm_linear_kernel(
    M: int, N: int, K: int, use_bias: bool, default_vllm_config
):
    """CPUFp8W8A16BlockLinearKernel on the [N, K] weight W8A16 schemes keep."""
    torch.manual_seed(0)
    out_dtype = torch.bfloat16
    x = torch.randn(M, K, dtype=out_dtype) / (K**0.5)
    w_f32 = torch.randn(N, K, dtype=torch.float32) / (K**0.5)
    fp8_weight, scales = quantize_weight_block_fp8(w_f32, BLOCK_SIZE)
    bias = torch.randn(N, dtype=out_dtype) * 0.1 if use_bias else None

    ref_out = ref_fp8_block_scaled_mm(
        x, fp8_weight, scales, BLOCK_SIZE, bias, out_dtype
    )

    config = Fp8LinearLayerConfig(
        weight_quant_key=kFp8Static128BlockSym,
        activation_quant_key=kFp8DynamicTensorSym,
        weight_shape=(N, K),
        input_dtype=out_dtype,
        out_dtype=out_dtype,
    )
    kernel = CPUFp8W8A16BlockLinearKernel(
        config,
        layer_param_names=["weight", "weight_scale", "input_scale", "input_scale_ub"],
    )
    layer = torch.nn.Module()
    layer.register_parameter(
        "weight", torch.nn.Parameter(fp8_weight, requires_grad=False)
    )
    layer.register_parameter(
        "weight_scale", torch.nn.Parameter(scales, requires_grad=False)
    )
    layer.register_parameter(
        "bias", None if bias is None else torch.nn.Parameter(bias, requires_grad=False)
    )
    kernel.process_weights_after_loading(layer)

    kernel_out = kernel.apply_weights(layer, x, layer.bias)

    assert kernel_out.dtype == out_dtype
    torch.testing.assert_close(kernel_out, ref_out, rtol=0.02, atol=0.01)


def quantize_weight_per_tensor_fp8(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize weight [N, K] to FP8 with a single per-tensor scale."""
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    scale = weight.abs().amax() / fp8_max
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    q = (weight / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    return q, scale


def ref_fp8_per_tensor_scaled_mm(
    x: torch.Tensor,
    fp8_weight: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    w_dq = fp8_weight.float() * scale
    out = torch.mm(x.float(), w_dq.t())
    if bias is not None:
        out = out + bias.float()
    return out.to(out_dtype)


# ---------------------------------------------------------------------------
# W8A8 helpers
# ---------------------------------------------------------------------------


def quantize_weight_per_tensor(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize weight [N, K] to FP8 with a single per-tensor scale, broadcast
    to [N, 1] (the shape float8_linear_prepack_cpu expects)."""
    N = weight.shape[0]
    abs_max = weight.abs().max()
    scale = (abs_max / FP8_MAX).clamp(min=1e-7)
    q = (weight.float() / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q, scale.expand(N).contiguous().view(N, 1)


def quantize_weight_per_channel(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize weight [N, K] to FP8 with per-channel (per-row) scales [N, 1]."""
    abs_max = weight.abs().amax(dim=1, keepdim=True)
    scale = (abs_max / FP8_MAX).clamp(min=1e-7)
    q = (weight.float() / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q, scale.float()


def quantize_weight_per_group(
    weight: torch.Tensor,
    group_size: int = GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize weight [N, K] to FP8 with per-group (128-block) scales [N, G]."""
    N, K = weight.shape
    G = K // group_size
    w_groups = weight.view(N, G, group_size)
    abs_max = w_groups.abs().amax(dim=2, keepdim=True)
    scale = (abs_max / FP8_MAX).clamp(min=1e-7)
    q = (w_groups.float() / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.view(N, K), scale.squeeze(2).float()


def quantize_act_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference per-token (row) dynamic FP8 quantization of activations."""
    x_f = x.float()
    scale = (x_f.abs().amax(dim=1, keepdim=True) / FP8_MAX).clamp(min=1e-7)
    scaled = (x_f / scale).clamp(-FP8_MAX, FP8_MAX)
    # Round via fp16 to match the AVX10.2 kernel path.
    q = scaled.half().to(torch.float8_e4m3fn)
    return q, scale


def reference_static_fp8_linear(
    x: torch.Tensor,  # BF16 [M, K]
    weight_fp8: torch.Tensor,  # FP8 [N, K]
    weight_scale: torch.Tensor,  # float32 [N, 1]
    act_scale: torch.Tensor,  # float32 scalar
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Static per-tensor: quantize/dequant x with act_scale, dequant weight, matmul."""
    x_scaled = (x.float() / act_scale.item()).clamp(-FP8_MAX, FP8_MAX)
    # Round via fp16 to match the AVX10.2 kernel path.
    x_q = x_scaled.half().to(torch.float8_e4m3fn)
    x_dq = x_q.float() * act_scale.item()
    w_dq = weight_fp8.float() * weight_scale.view(-1, 1)
    out = torch.mm(x_dq, w_dq.t())
    if bias is not None:
        out = out + bias.float()
    return out.to(out_dtype)


NK_SIZES_PER_TENSOR = [
    (32, 64),
    (5120, 5120),
]


@pytest.mark.parametrize("M", [1, 64])
@pytest.mark.parametrize("N,K", NK_SIZES_PER_TENSOR)
@pytest.mark.parametrize("use_bias", [False, True])
def test_cpu_fp8_per_tensor_scaled_mm_kernel(
    M: int, N: int, K: int, use_bias: bool, default_vllm_config
):
    """CPUFp8PerTensorLinearKernel correctness against float reference.

    Exercises the full kernel class (not just the raw op), including the
    weight-orientation fixup: Fp8LinearMethod stores `layer.weight` as
    [K, N] (torch._scaled_mm convention) before calling
    process_weights_after_loading, so the kernel must transpose back to
    [N, K] before VNNI-packing.
    """
    torch.manual_seed(0)
    out_dtype = torch.bfloat16

    x = torch.randn(M, K, dtype=out_dtype) / (K**0.5)
    w_f32 = torch.randn(N, K, dtype=torch.float32) / (K**0.5)
    fp8_weight, scale = quantize_weight_per_tensor_fp8(w_f32)
    bias = torch.randn(N, dtype=out_dtype) * 0.1 if use_bias else None

    ref_out = ref_fp8_per_tensor_scaled_mm(x, fp8_weight, scale, bias, out_dtype)

    config = Fp8LinearLayerConfig(
        weight_quant_key=kFp8StaticTensorSym,
        activation_quant_key=kFp8StaticTensorSym,
        weight_shape=(N, K),
        input_dtype=out_dtype,
        out_dtype=out_dtype,
    )
    kernel = CPUFp8PerTensorLinearKernel(
        config,
        layer_param_names=["weight", "weight_scale", "input_scale", "input_scale_ub"],
    )

    layer = torch.nn.Module()
    # Fp8LinearMethod stores the weight transposed to [K, N] before calling
    # process_weights_after_loading.
    layer.register_parameter(
        "weight", torch.nn.Parameter(fp8_weight.t().contiguous(), requires_grad=False)
    )
    layer.register_parameter(
        "weight_scale", torch.nn.Parameter(scale.clone(), requires_grad=False)
    )
    layer.register_parameter(
        "bias", None if bias is None else torch.nn.Parameter(bias, requires_grad=False)
    )
    kernel.process_weights_after_loading(layer)

    kernel_out = kernel.apply_weights(layer, x, layer.bias)

    assert kernel_out.dtype == out_dtype
    torch.testing.assert_close(kernel_out, ref_out, rtol=0.02, atol=0.01)


@pytest.mark.parametrize("n", [16, 48])
def test_cpu_fp8_per_tensor_kernel_rejects_non_multiple_of_32_n(n: int):
    """The AMX tinygemm kernel tiles N in chunks of 32 and cannot handle a
    remainder tile smaller than that, so can_implement must reject any N
    that isn't a multiple of 32 rather than let it crash the process.
    """
    config = Fp8LinearLayerConfig(
        weight_quant_key=kFp8StaticTensorSym,
        activation_quant_key=kFp8StaticTensorSym,
        weight_shape=(n, 64),
        input_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
    )
    supported, _ = CPUFp8PerTensorLinearKernel.can_implement(config)
    assert not supported


@pytest.mark.parametrize("M", [1, 64])
@pytest.mark.parametrize("N,K", [(32, 64), (4096, 2560)])
@pytest.mark.parametrize("use_bias", [False, True])
def test_cpu_fp8_channelwise_scaled_mm_kernel(
    M: int, N: int, K: int, use_bias: bool, default_vllm_config
):
    """CPUFp8ChannelWiseLinearKernel against a dequantized reference."""
    torch.manual_seed(0)
    out_dtype = torch.bfloat16
    x = torch.randn(M, K, dtype=out_dtype) / (K**0.5)
    w_f32 = torch.randn(N, K, dtype=torch.float32) / (K**0.5)
    scale = (w_f32.abs().amax(dim=1, keepdim=True) / FP8_MAX).float()
    fp8_weight = (w_f32 / scale).to(torch.float8_e4m3fn)
    bias = torch.randn(N, dtype=out_dtype) * 0.1 if use_bias else None

    ref_out = torch.nn.functional.linear(
        x.float(), fp8_weight.float() * scale, None if bias is None else bias.float()
    ).to(out_dtype)

    config = Fp8LinearLayerConfig(
        weight_quant_key=kFp8StaticChannelSym,
        activation_quant_key=kFp8DynamicTokenSym,
        weight_shape=(N, K),
        input_dtype=out_dtype,
        out_dtype=out_dtype,
    )
    kernel = CPUFp8ChannelWiseLinearKernel(
        config,
        layer_param_names=["weight", "weight_scale", "input_scale", "input_scale_ub"],
    )
    layer = torch.nn.Module()
    layer.register_parameter(
        "weight", torch.nn.Parameter(fp8_weight.t().contiguous(), requires_grad=False)
    )
    layer.register_parameter(
        "weight_scale", torch.nn.Parameter(scale.clone(), requires_grad=False)
    )
    kernel.process_weights_after_loading(layer)

    kernel_out = kernel.apply_weights(layer, x, bias)

    assert kernel_out.dtype == out_dtype
    torch.testing.assert_close(kernel_out, ref_out, rtol=0.02, atol=0.01)


@pytest.mark.parametrize("M", [1, 64])
def test_cpu_fp8_channelwise_kernel_fused_per_tensor_scales(
    M: int, default_vllm_config
):
    """Fused W8A16 layer with one per-tensor scale per shard: the scheme expands
    the shard scales to per-channel, then runs the channel-wise kernel."""
    torch.manual_seed(0)
    out_dtype = torch.bfloat16
    logical_widths = [64, 32, 32]
    K = 256
    x = torch.randn(M, K, dtype=out_dtype) / (K**0.5)
    shards, shard_scales = [], []
    for i, n in enumerate(logical_widths):
        w = torch.randn(n, K, dtype=torch.float32) * (i + 1) / (K**0.5)
        q, scale = quantize_weight_per_tensor_fp8(w)
        shards.append(q)
        shard_scales.append(scale)
    fp8_weight = torch.cat(shards)
    scales = torch.stack(shard_scales)
    channel_scale = convert_to_channelwise(scales, logical_widths)

    ref_out = torch.nn.functional.linear(
        x.float(), fp8_weight.float() * channel_scale
    ).to(out_dtype)

    config = Fp8LinearLayerConfig(
        weight_quant_key=kFp8StaticTensorSym,
        activation_quant_key=kFp8DynamicTensorSym,
        weight_shape=(sum(logical_widths), K),
        input_dtype=out_dtype,
        out_dtype=out_dtype,
    )
    kernel = CPUFp8ChannelWiseLinearKernel(
        config,
        layer_param_names=["weight", "weight_scale", "input_scale", "input_scale_ub"],
    )
    layer = torch.nn.Module()
    layer.register_parameter(
        "weight", torch.nn.Parameter(fp8_weight.t().contiguous(), requires_grad=False)
    )
    layer.register_parameter(
        "weight_scale", torch.nn.Parameter(channel_scale, requires_grad=False)
    )
    kernel.process_weights_after_loading(layer)

    kernel_out = kernel.apply_weights(layer, x)

    torch.testing.assert_close(kernel_out, ref_out, rtol=0.02, atol=0.01)


@pytest.mark.parametrize(
    "input_dtype,out_dtype",
    [(torch.float32, torch.float32), (torch.bfloat16, torch.float32)],
)
def test_cpu_fp8_block_linear_kernel_rejects_unsupported_dtypes(
    input_dtype: torch.dtype, out_dtype: torch.dtype
):
    """fp8_scaled_mm_cpu takes bf16/fp16 input and outputs the input dtype."""
    config = Fp8LinearLayerConfig(
        weight_quant_key=kFp8Static128BlockSym,
        activation_quant_key=kFp8DynamicTensorSym,
        weight_shape=(128, 256),
        input_dtype=input_dtype,
        out_dtype=out_dtype,
    )
    supported, _ = CPUFp8W8A16BlockLinearKernel.can_implement(config)
    assert not supported


def reference_dynamic_fp8_linear(
    x: torch.Tensor,  # BF16 [M, K]
    weight_fp8: torch.Tensor,  # FP8 [N, K]
    weight_scale: torch.Tensor,  # float32 [N, G]
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Dynamic per-token act x per-group weight: quantize x per-token,
    dequant weight per-group, matmul."""
    N, K = weight_fp8.shape
    G = weight_scale.shape[1]
    group_size = K // G
    x_q, x_scale = quantize_act_per_token(x)
    x_dq = x_q.float() * x_scale
    w_dq = (
        weight_fp8.float().view(N, G, group_size) * weight_scale.view(N, G, 1)
    ).view(N, K)
    out = torch.mm(x_dq, w_dq.t())
    if bias is not None:
        out = out + bias.float()
    return out.to(out_dtype)


# ---------------------------------------------------------------------------
# W8A8 tests: fp8_scaled_mm_with_quant
# ---------------------------------------------------------------------------
W8A8_M_SIZES = [1, 4, 16, 64]
W8A8_NK_SIZES = [(128, 256), (256, 512), (64, 128)]


@requires_cpu_fp8_w8a8
@pytest.mark.parametrize("static_activation", [True, False])
@pytest.mark.parametrize("M", W8A8_M_SIZES)
@pytest.mark.parametrize("N,K", W8A8_NK_SIZES)
@pytest.mark.parametrize("use_bias", [False, True])
def test_cpu_fp8_w8a8_per_tensor(
    M: int, N: int, K: int, use_bias: bool, static_activation: bool
):
    """CPUFp8W8A8LinearKernel with per-tensor weight scale."""
    torch.manual_seed(42)
    out_dtype = torch.bfloat16

    x = torch.randn(M, K, dtype=torch.bfloat16)
    weight = torch.randn(N, K, dtype=torch.bfloat16)
    bias = torch.randn(N, dtype=torch.float32) if use_bias else None

    w_fp8, w_scale = quantize_weight_per_tensor(weight)
    packed_weight, packed_scale = torch.ops._C.float8_linear_prepack_cpu(w_fp8, w_scale)

    if static_activation:
        act_scale = (x.float().abs().max() / FP8_MAX).clamp(min=1e-7).view(1)
        kernel_out = ops.fp8_scaled_mm_with_quant(
            x, act_scale, False, packed_weight, packed_scale, bias, out_dtype
        )
        ref_out = reference_static_fp8_linear(
            x, w_fp8, w_scale, act_scale, bias, out_dtype
        )
        atol = 0.05
    else:
        kernel_out = ops.fp8_scaled_mm_with_quant(
            x, None, True, packed_weight, packed_scale, bias, out_dtype
        )
        ref_out = reference_dynamic_fp8_linear(x, w_fp8, w_scale, bias, out_dtype)
        atol = 0.05

    assert kernel_out.dtype == out_dtype
    torch.testing.assert_close(kernel_out, ref_out, rtol=0.05, atol=atol)


@requires_cpu_fp8_w8a8
@pytest.mark.parametrize("static_activation", [True, False])
@pytest.mark.parametrize("M", W8A8_M_SIZES)
@pytest.mark.parametrize("N,K", W8A8_NK_SIZES)
@pytest.mark.parametrize("use_bias", [False, True])
def test_cpu_fp8_w8a8_per_channel(
    M: int, N: int, K: int, use_bias: bool, static_activation: bool
):
    """CPUFp8W8A8LinearKernel with per-channel weight scale."""
    torch.manual_seed(42)
    out_dtype = torch.bfloat16

    x = torch.randn(M, K, dtype=torch.bfloat16)
    weight = torch.randn(N, K, dtype=torch.bfloat16)
    bias = torch.randn(N, dtype=torch.float32) if use_bias else None

    w_fp8, w_scale = quantize_weight_per_channel(weight)
    packed_weight, packed_scale = torch.ops._C.float8_linear_prepack_cpu(w_fp8, w_scale)

    if static_activation:
        act_scale = (x.float().abs().max() / FP8_MAX).clamp(min=1e-7).view(1)
        kernel_out = ops.fp8_scaled_mm_with_quant(
            x, act_scale, False, packed_weight, packed_scale, bias, out_dtype
        )
        ref_out = reference_static_fp8_linear(
            x, w_fp8, w_scale, act_scale, bias, out_dtype
        )
        atol = 0.05
    else:
        kernel_out = ops.fp8_scaled_mm_with_quant(
            x, None, True, packed_weight, packed_scale, bias, out_dtype
        )
        ref_out = reference_dynamic_fp8_linear(x, w_fp8, w_scale, bias, out_dtype)
        atol = 0.05

    assert kernel_out.dtype == out_dtype
    torch.testing.assert_close(kernel_out, ref_out, rtol=0.05, atol=atol)


@requires_cpu_fp8_w8a8
@pytest.mark.parametrize("M", W8A8_M_SIZES)
@pytest.mark.parametrize("N,K", W8A8_NK_SIZES)
@pytest.mark.parametrize("use_bias", [False, True])
def test_cpu_fp8_w8a8_per_group(M: int, N: int, K: int, use_bias: bool):
    """CPUFp8W8A8BlockLinearKernel: per-group (128-block) weight scale +
    dynamic per-token activation scale."""
    torch.manual_seed(42)
    out_dtype = torch.bfloat16

    x = torch.randn(M, K, dtype=torch.bfloat16)
    weight = torch.randn(N, K, dtype=torch.bfloat16)
    bias = torch.randn(N, dtype=torch.float32) if use_bias else None

    w_fp8, w_scale = quantize_weight_per_group(weight)
    packed_weight, packed_scale = torch.ops._C.float8_linear_prepack_cpu(w_fp8, w_scale)
    kernel_out = ops.fp8_scaled_mm_with_quant(
        x, None, True, packed_weight, packed_scale, bias, out_dtype
    )
    ref_out = reference_dynamic_fp8_linear(x, w_fp8, w_scale, bias, out_dtype)

    assert kernel_out.dtype == out_dtype
    torch.testing.assert_close(kernel_out, ref_out, rtol=0.05, atol=0.05)


# ---------------------------------------------------------------------------
# MXFP4 W4A16 tests: mxfp4_scaled_mm_cpu
# ---------------------------------------------------------------------------
E2M1_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def dequantize_mxfp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """[N, K // 2] packed E2M1 (low nibble first) x [N, K // 32] E8M0 -> fp32."""
    nibbles = torch.stack([packed & 0x0F, packed >> 4], dim=-1).flatten(-2)
    lut = torch.tensor(E2M1_VALUES + [-v for v in E2M1_VALUES])
    w = lut[nibbles.long()]
    group_scale = torch.exp2(scale.float() - 127).repeat_interleave(32, dim=-1)
    return w * group_scale


@pytest.mark.skipif(
    not ops._supports_cpu_mxfp4_w4a16, reason="mxfp4_scaled_mm_cpu op not available"
)
@pytest.mark.parametrize("M", [1, 33, 128])
@pytest.mark.parametrize("N,K", [(32, 64), (80, 64), (4096, 2560)])
@pytest.mark.parametrize("use_bias", [False, True])
def test_cpu_mxfp4_linear_kernel(M: int, N: int, K: int, use_bias: bool):
    """CPUMxFp4LinearKernel against a dequantized reference, including N not a
    multiple of the 32-row tile (e.g. a vocab-parallel lm_head shard)."""
    torch.manual_seed(0)
    out_dtype = torch.bfloat16
    x = torch.randn(M, K, dtype=out_dtype)
    packed = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8)
    scale = torch.randint(118, 124, (N, K // 32), dtype=torch.uint8)
    bias = torch.randn(N, dtype=out_dtype) if use_bias else None

    ref_out = torch.nn.functional.linear(
        x.float(),
        dequantize_mxfp4(packed, scale),
        None if bias is None else bias.float(),
    ).to(out_dtype)

    kernel = CPUMxFp4LinearKernel(
        MxFp4LinearLayerConfig(activation_quant_key=kMxfp4Dynamic)
    )
    layer = torch.nn.Module()
    layer.output_size_per_partition = N
    layer.register_parameter(
        "weight", torch.nn.Parameter(packed.clone(), requires_grad=False)
    )
    layer.register_parameter(
        "weight_scale", torch.nn.Parameter(scale.clone(), requires_grad=False)
    )
    layer.register_parameter(
        "bias", None if bias is None else torch.nn.Parameter(bias, requires_grad=False)
    )
    kernel.process_weights_after_loading(layer)

    kernel_out = kernel.apply_weights(layer, x, layer.bias)

    assert kernel_out.dtype == out_dtype
    # TP gathers the output (e.g. lm_head logits), which needs it contiguous.
    assert kernel_out.is_contiguous()
    torch.testing.assert_close(kernel_out, ref_out, rtol=0.02, atol=0.05)


@pytest.mark.skipif(
    not ops._supports_cpu_mxfp4_w4a16, reason="mxfp4_scaled_mm_cpu op not available"
)
def test_cpu_mxfp4_linear_kernel_rejects_fp32():
    """mxfp4_scaled_mm_cpu takes bf16/fp16 input only."""
    kernel = CPUMxFp4LinearKernel(
        MxFp4LinearLayerConfig(activation_quant_key=kMxfp4Dynamic)
    )
    layer = torch.nn.Module()
    layer.params_dtype = torch.float32
    layer.register_parameter(
        "weight",
        torch.nn.Parameter(torch.zeros(32, 32, dtype=torch.uint8), requires_grad=False),
    )
    layer.register_parameter(
        "weight_scale",
        torch.nn.Parameter(torch.zeros(32, 2, dtype=torch.uint8), requires_grad=False),
    )
    with pytest.raises(ValueError, match="bfloat16/float16"):
        kernel.process_weights_after_loading(layer)


def _mxfp8_layer(N: int, K: int, use_bias: bool) -> torch.nn.Module:
    layer = torch.nn.Module()
    layer.params_dtype = torch.bfloat16
    weight = (torch.randn(N, K) * 4).to(torch.float8_e4m3fn)
    scale = torch.randint(118, 126, (N, K // 32), dtype=torch.uint8)
    bias = torch.randn(N, dtype=torch.bfloat16) if use_bias else None
    layer.register_parameter("weight", torch.nn.Parameter(weight, requires_grad=False))
    layer.register_parameter(
        "weight_scale", torch.nn.Parameter(scale, requires_grad=False)
    )
    layer.register_parameter(
        "bias", None if bias is None else torch.nn.Parameter(bias, requires_grad=False)
    )
    return layer


def _mxfp8_reference(layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    weight = dequant_mxfp8_to_bf16(layer.weight, layer.weight_scale).float()
    bias = None if layer.bias is None else layer.bias.float()
    return torch.nn.functional.linear(x.float(), weight, bias).to(x.dtype)


@pytest.mark.parametrize("M", [1, 33, 128])
@pytest.mark.parametrize("N,K", [(32, 64), (4608, 1536)])
@pytest.mark.parametrize("use_bias", [False, True])
def test_cpu_mxfp8_linear_kernel(M: int, N: int, K: int, use_bias: bool):
    """MXFP8 selects a CPU kernel, and the BF16 path is exact up to rounding."""
    torch.manual_seed(0)
    expected = (
        CPUMxfp8W8A8LinearKernel if ops.cpu_has_amx_fp8() else CPUMxfp8LinearKernel
    )
    assert type(init_mxfp8_linear_kernel(weight_shape=(N, K))) is expected

    layer = _mxfp8_layer(N, K, use_bias)
    x = torch.randn(M, K, dtype=torch.bfloat16)
    ref_out = _mxfp8_reference(layer, x)
    kernel = CPUMxfp8LinearKernel(Mxfp8LinearLayerConfig(weight_shape=(N, K)))
    kernel.process_weights_after_loading(layer)

    torch.testing.assert_close(
        kernel.apply_weights(layer, x, layer.bias), ref_out, rtol=1.6e-2, atol=1e-1
    )


@requires_cpu_fp8_w8a8
@pytest.mark.parametrize("M", W8A8_M_SIZES)
@pytest.mark.parametrize("N,K", [(64, 128), (4608, 1536)])
@pytest.mark.parametrize("use_bias", [False, True])
def test_cpu_mxfp8_w8a8_linear_kernel(M: int, N: int, K: int, use_bias: bool):
    """AMX-FP8 MXFP8 path against a reference with the same per-token FP8
    activation quantization."""
    torch.manual_seed(0)
    layer = _mxfp8_layer(N, K, use_bias)
    x = torch.randn(M, K, dtype=torch.bfloat16)
    x_scale = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-12) / FP8_MAX
    x_q = ((x.float() / x_scale).to(torch.float8_e4m3fn).float() * x_scale).to(x.dtype)
    ref_out = _mxfp8_reference(layer, x_q)
    kernel = CPUMxfp8W8A8LinearKernel(Mxfp8LinearLayerConfig(weight_shape=(N, K)))
    kernel.process_weights_after_loading(layer)

    torch.testing.assert_close(
        kernel.apply_weights(layer, x, layer.bias), ref_out, rtol=1.6e-2, atol=1e-1
    )
