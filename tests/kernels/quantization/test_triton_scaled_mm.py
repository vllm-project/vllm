# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the triton_scaled_mm kernel.

Run `pytest tests/kernels/quantization/test_triton_scaled_mm.py`.
"""

import importlib

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

device = current_platform.device_type

triton_scaled_mm_module = importlib.import_module(
    "vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm"
)
triton_scaled_mm = triton_scaled_mm_module.triton_scaled_mm


def torch_scaled_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: type[torch.dtype],
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    out = torch.mm(a.to(torch.float32), b.to(torch.float32))
    out = scale_a * out
    out = scale_b.T * out
    if bias is not None:
        out = out + bias.float()
    return out.to(out_dtype)


def get_8bit_types():
    types = [torch.int8]
    if current_platform.supports_fp8():
        types.append(current_platform.fp8_dtype())
    return types


# This test is to check regressions for int8 support on ROCm.
@pytest.mark.parametrize(
    "model_path",
    [
        "neuralmagic/Llama-3.2-1B-quantized.w8a8",
    ],
)
@pytest.mark.parametrize("max_tokens", [32])
@pytest.mark.parametrize("num_logprobs", [10])
@pytest.mark.skipif(not current_platform.is_rocm(), reason="Should only run on ROCm")
def test_rocm_compressed_tensors_w8a8(
    vllm_runner, example_prompts, model_path, max_tokens, num_logprobs
):
    dtype = "bfloat16"

    with vllm_runner(model_path, dtype=dtype) as vllm_model:
        vllm_model.generate_greedy_logprobs(example_prompts, max_tokens, num_logprobs)


MNK_FACTORS = [
    (1, 256, 128),
    (33, 256, 496),
    (64, 971, 1024),
    (64, 20486, 128),
    (512, 256, 496),
    (512, 20486, 1024),
]


@pytest.mark.parametrize("M,N,K", MNK_FACTORS)
@pytest.mark.parametrize("out_dtype", [torch.bfloat16])
@pytest.mark.parametrize("in_dtype", get_8bit_types())
@pytest.mark.parametrize("use_scalar_scale_a", [True, False])
@pytest.mark.parametrize("use_scalar_scale_b", [True, False])
@pytest.mark.parametrize("use_bias", [True, False])
def test_scaled_mm(
    M, N, K, in_dtype, out_dtype, use_scalar_scale_a, use_scalar_scale_b, use_bias
):
    is_floating_point_type = lambda t: torch.tensor([1, 1], dtype=t).is_floating_point()

    set_random_seed(0)

    # NOTE: There are cases, where if the matrix is large enough, an output
    # like 65504.4 can be produced, and can easily turn into inf when
    # multiplied when using float16/bfloat16.  This means one function, e.g.,
    # testing function, and another function, e.g. golden function, can
    # produce a non-inf value while the other produces an inf value, and
    # will cause assert_close/allclose to fail, even though if overflow
    # wouldn't have occurred, the values would have been "close."
    #
    # So, the values here are kept small enough to avoid this situation.
    if is_floating_point_type(in_dtype):
        a = (0.25 * torch.rand((M, K), dtype=torch.float32, device=device)).to(in_dtype)
        b = (0.25 * torch.rand((K, N), dtype=torch.float32, device=device)).to(in_dtype)
    else:
        a = torch.randint(-32, 32, (M, K), dtype=in_dtype, device=device)
        b = torch.randint(-32, 32, (K, N), dtype=in_dtype, device=device)

    if use_scalar_scale_a:
        scale_a = torch.rand((1, 1), device=device)
    else:
        scale_a = 0.25 * torch.rand((M, 1), device=device)

    if use_scalar_scale_b:
        scale_b = torch.rand((1, 1), device=device)
    else:
        scale_b = 0.25 * torch.rand((N, 1), device=device)

    bias = None
    if use_bias:
        bias = torch.rand((N,), device=device, dtype=out_dtype)

    c_check = triton_scaled_mm(a, b, scale_a, scale_b, out_dtype, bias)

    c_actual = torch_scaled_mm(a, b, scale_a, scale_b, out_dtype, bias)

    torch.testing.assert_close(c_check, c_actual, rtol=1e-1, atol=1e-1)


@pytest.mark.parametrize("in_dtype", get_8bit_types())
@pytest.mark.parametrize("use_heuristic", [True, False])
def test_scaled_mm_adds_bias_before_rounding(in_dtype, use_heuristic):
    # The accumulator is 1 + 3 * 2**-10 and the bias 2**-8. Rounding to bf16
    # first gives 1.0 (1 + 2**-8 is a tie, to even); adding first, 1 + 2**-7.
    a = torch.ones((1, 32), device=device).to(in_dtype)
    col = torch.tensor([64.0] * 16 + [2.0, 1.0] + [0.0] * 14, device=device)
    b = col[:, None].expand(32, 16).to(in_dtype).contiguous()
    scale_a = torch.ones((1, 1), device=device)
    scale_b = torch.full((1, 1), 2**-10, device=device)
    bias = torch.full((16,), 2**-8, device=device, dtype=torch.bfloat16)
    args = (a, b, scale_a, scale_b, torch.bfloat16, bias)

    out = triton_scaled_mm(*args, use_heuristic=use_heuristic)
    expected = torch_scaled_mm(*args)
    assert (expected == 1 + 2**-7).all()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


# TD operand loads must be bit-exact vs the plain masked-load path.
@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="Triton scaled_mm runs on CUDA-alike or XPU.",
)
@pytest.mark.parametrize(
    "M,N,K", [(1, 4096, 4096), (64, 4096, 4096), (256, 2048, 4096)]
)
@pytest.mark.parametrize("in_dtype", get_8bit_types())
@pytest.mark.parametrize("use_scalar_scale_a", [True, False])
@pytest.mark.parametrize("use_bias", [True, False])
def test_scaled_mm_td_matches_plain(M, N, K, in_dtype, use_scalar_scale_a, use_bias):
    dev = current_platform.device_type
    out_dtype = torch.bfloat16
    set_random_seed(0)

    is_fp = torch.tensor([1, 1], dtype=in_dtype).is_floating_point()
    if is_fp:
        a = (0.25 * torch.rand((M, K), dtype=torch.float32, device=dev)).to(in_dtype)
        b = (0.25 * torch.rand((K, N), dtype=torch.float32, device=dev)).to(in_dtype)
    else:
        a = torch.randint(-32, 32, (M, K), dtype=in_dtype, device=dev)
        b = torch.randint(-32, 32, (K, N), dtype=in_dtype, device=dev)

    scale_a = (
        torch.rand((1, 1), device=dev)
        if use_scalar_scale_a
        else 0.25 * torch.rand((M, 1), device=dev)
    )
    scale_b = 0.25 * torch.rand((N, 1), device=dev)
    bias = torch.rand((N,), device=dev, dtype=out_dtype) if use_bias else None

    out_plain = triton_scaled_mm(a, b, scale_a, scale_b, out_dtype, bias, use_td=False)
    out_td = triton_scaled_mm(a, b, scale_a, scale_b, out_dtype, bias, use_td=True)
    torch.testing.assert_close(out_td, out_plain, rtol=0, atol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="Asymmetric int8 activation quantization runs on CUDA-alike.",
)
@pytest.mark.parametrize("M", [1, 300])
@pytest.mark.parametrize("static", [False, True])
def test_triton_int8_linear_asymmetric_matches_exact(M, static):
    # An outlier channel gives a large zero point whose term nearly cancels
    # A_q @ B_q; subtracting it after rounding to bf16 loses the result.
    from vllm.model_executor.kernels.linear.int8 import (
        Int8LinearLayerConfig,
        TritonInt8LinearKernel,
    )

    set_random_seed(0)
    N, K = 1024, 4096
    names = ["weight", "weight_scale", "input_scale", "input_zero_point", "azp_adj"]
    config = Int8LinearLayerConfig(
        is_static_input_scheme=static, is_channelwise=True, input_symmetric=False
    )
    kernel = TritonInt8LinearKernel(config, names)
    layer = torch.nn.Module()
    layer.logical_widths = [N]
    w = torch.randint(-128, 128, (N, K), dtype=torch.int8, device=device)
    layer.weight = torch.nn.Parameter(w, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(
        0.01 * torch.rand((N, 1), device=device) + 1e-4, requires_grad=False
    )
    # Registered by the scheme's create_weights, filled after loading.
    layer.register_parameter("azp_adj", None)
    if static:
        layer.input_scale = torch.nn.Parameter(
            torch.tensor([0.05], device=device), requires_grad=False
        )
        layer.input_zero_point = torch.nn.Parameter(
            torch.tensor([-100], dtype=torch.int8, device=device), requires_grad=False
        )
    kernel.process_weights_after_loading(layer)

    x = torch.randn((M, K), device=device)
    x[:, 0] = 30.0
    x = x.to(torch.bfloat16)
    out = kernel.apply_weights(layer, x)

    w_q, w_s, i_s, i_zp, _ = kernel._get_layer_params(layer)
    x_q, x_s, x_zp = ops.scaled_int8_quant(x, i_s, i_zp, symmetric=False)
    assert x_zp is not None
    acc = (x_q.double() - x_zp.double()) @ w_q.double()
    ref = x_s.double().reshape(-1, 1) * acc * w_s.double().T
    torch.testing.assert_close(out, ref.to(out.dtype), rtol=2**-7, atol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="Asymmetric int8 activation quantization runs on CUDA-alike.",
)
@pytest.mark.parametrize("m,n,k", [(1, 16, 4096), (65, 17, 4097)])
def test_triton_dynamic_int8_large_zero_point_correction(m, n, k):
    x = torch.ones((m, k), device=device, dtype=torch.bfloat16)
    x[:, k // 2 :] = 1.0625
    x[1::3].neg_()
    x[2::3].sub_(1.0)
    a, a_scale, azp = ops.scaled_int8_quant(x, symmetric=False)
    assert azp is not None
    b = torch.full((n, k), 127, device=device, dtype=torch.int8).t()
    b[:, 1::2].neg_()
    b_scale = torch.full((n, 1), 1 / 127, device=device)
    colsum = b.sum(dim=0, dtype=torch.int32)

    out = triton_scaled_mm(a, b, a_scale, b_scale, x.dtype, azp_adj=colsum, azp=azp)
    b_i64 = b.cpu().to(torch.int64)
    azp_i64 = azp.cpu().to(torch.int64)
    assert azp_i64[0, 0] * b_i64[:, 0].sum() < torch.iinfo(torch.int32).min
    acc = (a.cpu().to(torch.int64) - azp_i64) @ b_i64
    ref = acc.double() * a_scale.cpu().double() * b_scale.cpu().double().T
    torch.testing.assert_close(out.cpu(), ref.to(x.dtype), rtol=0, atol=0)


def test_triton_int8_zero_point_correction_before_scaling():
    k, n = 4096, 16
    a = torch.full((2, k), 127, device=device, dtype=torch.int8)
    a[:, 0] = 126
    b = torch.full((n, k), 127, device=device, dtype=torch.int8).t()
    b[0, :] = 1
    # The first row has a corrected dot product of -1 despite both terms
    # exceeding FP32's exact integer precision. The second row overflows
    # INT32 only in the subtraction.
    azp = torch.tensor([[127], [-4096]], device=device, dtype=torch.int32)
    a_scale = torch.full((2, 1), 2**-10, device=device)
    b_scale = torch.full((n, 1), 2**-11, device=device)
    colsum = b.sum(dim=0, dtype=torch.int32)

    out = triton_scaled_mm(
        a, b, a_scale, b_scale, torch.float32, azp_adj=colsum, azp=azp
    )
    centered = a.cpu().to(torch.int64) - azp.cpu().to(torch.int64)
    acc = centered @ b.cpu().to(torch.int64)
    ref = acc.double() * a_scale.cpu().double() * b_scale.cpu().double().T
    torch.testing.assert_close(out.cpu(), ref.float(), rtol=0, atol=0)
