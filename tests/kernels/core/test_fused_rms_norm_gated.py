# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tests that FusedRMSNormGated decomposes correctly under torch.compile,
matching the eager triton kernel output."""

import importlib
import subprocess
import sys

import pytest
import torch

from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
from vllm.config.compilation import CompilationMode
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.fused_norm_gate import (
    FusedRMSNormGated,
)
from vllm.utils.torch_utils import set_random_seed

DEVICE = (
    "xpu:0"
    if current_platform.is_xpu()
    else ("cuda:0" if torch.cuda.is_available() else "cpu")
)

DTYPES = [torch.bfloat16]
HIDDEN_SIZES = [128, 512]
NUM_TOKENS = [64, 128]
ACTIVATIONS = ["swish", "sigmoid"]
ELEMENTWISE_AFFINE = [True, False]
SEEDS = [0]


@pytest.mark.parametrize("first", ["kda", "fused_norm_gate"])
def test_norm_gate_import_order(first):
    second = "fused_norm_gate" if first == "kda" else "kda"
    code = """
import importlib
import sys
from vllm.model_executor.custom_op import op_registry

prefix = "vllm.third_party.flash_linear_attention.ops."
first, second = [importlib.import_module(prefix + name) for name in sys.argv[1:]]
assert first.FusedRMSNormGated is second.FusedRMSNormGated
assert op_registry["fused_rms_norm_gated"] is first.FusedRMSNormGated
"""
    subprocess.run(
        [sys.executable, "-c", code, first, second],
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("activation", ACTIVATIONS)
@pytest.mark.parametrize("elementwise_affine", ELEMENTWISE_AFFINE)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@torch.inference_mode()
def test_compiled_vs_eager(
    default_vllm_config,
    num_tokens: int,
    hidden_size: int,
    activation: str,
    elementwise_affine: bool,
    dtype: torch.dtype,
    seed: int,
) -> None:
    """forward_native decomposition matches forward_cuda triton kernel."""
    torch._dynamo.reset()
    set_random_seed(seed)
    device = torch.device(DEVICE)

    module = FusedRMSNormGated(
        hidden_size,
        elementwise_affine=elementwise_affine,
        eps=1e-5,
        activation=activation,
        device=device,
        dtype=dtype,
    )
    # Model parameters use torch.empty because checkpoint loading overwrites
    # them. Initialize the standalone test module so allocator contents cannot
    # introduce NaNs and make this comparison flaky.
    if module.weight is not None:
        module.weight.uniform_(-1, 1)
    x = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)
    g = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)

    # forward_cuda may modify x in-place, so clone inputs
    cuda_out = module.forward_cuda(x.clone(), g.clone())
    compiled_native = torch.compile(module.forward_native, fullgraph=True)
    native_out = compiled_native(x.clone(), g.clone())

    torch.testing.assert_close(native_out, cuda_out, atol=1e-3, rtol=1e-2)


@pytest.mark.parametrize(
    "shape",
    [
        (1, 16, 32, 128),
        (2, 8, 16, 64),
    ],
)
@pytest.mark.parametrize("activation", ACTIVATIONS)
@pytest.mark.parametrize("elementwise_affine", ELEMENTWISE_AFFINE)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@torch.inference_mode()
def test_compiled_vs_eager_multidim(
    default_vllm_config,
    shape: tuple,
    activation: str,
    elementwise_affine: bool,
    dtype: torch.dtype,
    seed: int,
) -> None:
    """forward_native decomposition handles multi-dimensional inputs."""
    torch._dynamo.reset()
    set_random_seed(seed)
    device = torch.device(DEVICE)
    head_dim = shape[-1]

    module = FusedRMSNormGated(
        head_dim,
        elementwise_affine=elementwise_affine,
        eps=1e-5,
        activation=activation,
        device=device,
        dtype=dtype,
    )
    if module.weight is not None:
        module.weight.uniform_(-1, 1)
    x = torch.randn(*shape, dtype=dtype, device=device)
    g = torch.randn(*shape, dtype=dtype, device=device)

    # forward_cuda may modify x in-place, so clone inputs
    cuda_out = module.forward_cuda(x.clone(), g.clone())
    compiled_native = torch.compile(module.forward_native, fullgraph=True)
    native_out = compiled_native(x.clone(), g.clone())

    torch.testing.assert_close(native_out, cuda_out, atol=1e-3, rtol=1e-2)


@pytest.mark.parametrize("enforce_enable", [False, True])
@pytest.mark.parametrize("num_tokens", [1, 37])
@torch.inference_mode()
def test_enforce_enable_with_custom_ops_off(enforce_enable: bool, num_tokens: int):
    """enforce_enable keeps the fused kernel when Inductor disables custom ops."""
    set_random_seed(0)
    device = torch.device(DEVICE)
    config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE, custom_ops=["none"]
        )
    )
    with set_current_vllm_config(config):
        module = FusedRMSNormGated(
            128,
            activation="sigmoid",
            device=device,
            dtype=torch.bfloat16,
            enforce_enable=enforce_enable,
        )
    is_native = module._forward_method.__func__ is FusedRMSNormGated.forward_native
    assert is_native != enforce_enable

    module.weight.uniform_(-1, 1)
    x = torch.randn(1, num_tokens, 12, 128, dtype=torch.bfloat16, device=device)
    g = torch.randn(num_tokens, 12, 128, dtype=torch.bfloat16, device=device)
    ref = module.forward_native(x, g)
    out = module(x.clone(), g)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


OPS_PREFIX = "vllm.third_party.flash_linear_attention.ops."
NORM_GATE_MODULES = ["kda", "fused_norm_gate"]


def _norm_ops(module_name: str):
    return importlib.import_module(OPS_PREFIX + module_name)


def _reference_layer_norm_gated(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    residual: torch.Tensor | None,
    activation: str,
    eps: float,
    is_rms_norm: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    xf = x.float()
    if residual is not None:
        xf = xf + residual.float()
    if is_rms_norm:
        var = (xf * xf).mean(dim=1, keepdim=True)
        xhat = xf / torch.sqrt(var + eps)
    else:
        mean = xf.mean(dim=1, keepdim=True)
        var = ((xf - mean) ** 2).mean(dim=1, keepdim=True)
        xhat = (xf - mean) / torch.sqrt(var + eps)
    y = xhat * weight.float()[None, :] if weight is not None else xhat
    if bias is not None:
        y = y + bias.float()[None, :]
    gate = g.float().reshape(x.shape[0], -1)
    if activation in ("swish", "silu"):
        y = y * gate * torch.sigmoid(gate)
    elif activation == "sigmoid":
        y = y * torch.sigmoid(gate)
    return y, (xf if residual is not None else None)


@pytest.mark.parametrize("module_name", NORM_GATE_MODULES)
@pytest.mark.parametrize(
    "case",
    [
        "x_strided",
        "x_zero_stride",
        "g_strided",
        "g_zero_stride",
        "weight_strided",
        "bias_strided",
        "residual_strided",
        "x_strided_kernel1",
    ],
)
@torch.inference_mode()
def test_layer_norm_gated_fwd_non_contiguous_operands(
    module_name: str, case: str
) -> None:
    """Non-contiguous or zero-stride operands match the torch reference and
    never write outside the strided input rows."""
    torch.manual_seed(0)
    device = torch.device(DEVICE)
    ops = _norm_ops(module_name)
    t, d = (6, 768) if case == "x_strided_kernel1" else (8, 32)
    x = torch.randn(t, d, device=device)
    g = torch.randn(t, d, device=device)
    weight = torch.randn(d, device=device)
    bias = torch.randn(d, device=device)
    residual = None
    backing = None
    gaps = None

    if case in ("x_strided", "x_strided_kernel1"):
        backing = torch.randn(2 * t, d, device=device)
        x = backing[::2]
        gaps = backing[1::2]
    elif case == "x_zero_stride":
        backing = torch.randn(t + 1, d, device=device)
        x = backing[:1].expand(t, d)
        gaps = backing[1:]
    elif case == "g_strided":
        gb = torch.randn(2 * t, d, device=device)
        g = gb[::2]
    elif case == "g_zero_stride":
        gb = torch.randn(t, d, device=device)
        g = gb[:1].expand(t, d)
    elif case == "weight_strided":
        wb = torch.randn(2 * d, device=device)
        weight = wb[::2]
    elif case == "bias_strided":
        bb = torch.randn(2 * d, device=device)
        bias = bb[::2]
    elif case == "residual_strided":
        rb = torch.randn(2 * t, d, device=device)
        residual = rb[::2]

    gap_before = gaps.clone() if gaps is not None else None
    x_ref = x.detach().clone()
    g_ref = g.detach().clone()
    w_ref = weight.detach().clone()
    b_ref = bias.detach().clone()
    r_ref = residual.detach().clone() if residual is not None else None

    y, _, _, residual_out = ops.layer_norm_gated_fwd(
        x=x,
        g=g,
        weight=weight,
        bias=bias,
        activation="swish",
        eps=1e-5,
        residual=residual,
        is_rms_norm=False,
        H=1,
    )
    ref_y, ref_residual_out = _reference_layer_norm_gated(
        x_ref, g_ref, w_ref, b_ref, r_ref, "swish", 1e-5, False
    )

    torch.testing.assert_close(y, ref_y, atol=1e-5, rtol=1e-5)
    if residual is not None:
        torch.testing.assert_close(
            residual_out, ref_residual_out, atol=1e-5, rtol=1e-5
        )
    if gap_before is not None:
        torch.testing.assert_close(gaps, gap_before, atol=0, rtol=0)


@pytest.mark.parametrize("module_name", NORM_GATE_MODULES)
@torch.inference_mode()
def test_layer_norm_gated_fwd_default_multi_head_gate_stride(
    module_name: str,
) -> None:
    """Omitting g_stride_n with H > 1 reads contiguous gates with stride H * D."""
    torch.manual_seed(0)
    device = torch.device(DEVICE)
    ops = _norm_ops(module_name)
    h, d = 4, 32
    t = 3 * h
    x = torch.randn(t, d, device=device)
    g = torch.randn(t, d, device=device)
    weight = torch.randn(d, device=device)
    x_ref = x.detach().clone()

    y, *_ = ops.layer_norm_gated_fwd(
        x=x, g=g, weight=weight, bias=None, is_rms_norm=True, H=h
    )
    ref_y, _ = _reference_layer_norm_gated(
        x_ref, g, weight, None, None, "swish", 1e-5, True
    )

    torch.testing.assert_close(y, ref_y, atol=1e-5, rtol=1e-5)
