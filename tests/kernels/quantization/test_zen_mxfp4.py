# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the zentorch MXFP4 linear kernel and scale layout.

The expected values come from vLLM's own E2M1 decode, so they check the
contract zentorch's kernel takes: E2M1 codes with the checkpoint's E8M0 bytes
as float8_e8m0fnu {G, N} scales. zentorch_dynamic_qlinear is mocked with that
arithmetic when zentorch is not installed.
"""

import functools
import importlib.metadata

import pytest
import torch

from tests.kernels.moe.test_cpu_fused_moe import _make_moe_config
from tests.kernels.zentorch_utils import flush_zentorch_weight_caches
from vllm.model_executor.kernels.linear import (
    _POSSIBLE_MXFP4_KERNELS,
    zentorch_utils,
)
from vllm.model_executor.kernels.linear.mxfp4.base import MxFp4LinearLayerConfig
from vllm.model_executor.kernels.linear.mxfp4.cpu import CPUMxFp4LinearKernel
from vllm.model_executor.kernels.linear.mxfp4.zentorch import (
    ZentorchMxFp4LinearKernel,
)
from vllm.model_executor.kernels.linear.zentorch_utils import (
    check_w4_group_shape,
    w4_group_scale_from_e8m0,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.zentorch_moe import (
    ZentorchExpertsMxfp4,
)
from vllm.model_executor.layers.fused_moe.oracle import mxfp4 as mxfp4_oracle
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    break_fp4_bytes,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp4Dynamic,
    kMxfp4Static,
)
from vllm.platforms import PlatformEnum, current_platform

if not current_platform.is_cpu():
    pytest.skip("skipping CPU-only tests", allow_module_level=True)

N, K = 64, 256


@pytest.fixture(autouse=True)
def _fresh_zentorch_weight_caches():
    flush_zentorch_weight_caches()


def _random_codes(*shape: int) -> torch.Tensor:
    return torch.randint(0, 256, (*shape, K // 2), dtype=torch.uint8)


def _kernel_weight(codes: torch.Tensor, group_scale: torch.Tensor) -> torch.Tensor:
    """The kernel's view of the weight: E2M1 times its {..., G, N} scales."""
    values = break_fp4_bytes(codes.reshape(-1, K // 2), torch.float32)
    scale = group_scale.float().transpose(-1, -2)
    scale = scale.repeat_interleave(K // scale.shape[-1], dim=-1)
    return values.reshape(*codes.shape[:-1], K) * scale


def _per_token_int8_matmul(x, weight, bias):
    # zentorch rounds activation ties away from zero; with E2M1 weights up to
    # ~20, one int8 step on a tie is visible at the test tolerance.
    x = x.double()
    amax = x.abs().amax(-1, keepdim=True)
    x_q = torch.trunc(x * (127 / amax) + 0.5 * x.sign())
    out = ((x_q @ weight.double().t()) * (amax / 127)).float()
    return out if bias is None else out + bias.float()


@pytest.fixture
def mock_zentorch_ops(monkeypatch):
    """Register a reference zentorch_dynamic_qlinear when zentorch is absent."""
    monkeypatch.setattr(
        "vllm.model_executor.kernels.linear.mxfp4.zentorch.has_zentorch_op",
        lambda ops: True,
    )
    monkeypatch.setattr(
        "vllm.model_executor.kernels.linear.mxfp4.zentorch.is_zentorch_e2m1_supported",
        lambda: (True, None),
    )
    if hasattr(torch.ops.zentorch, "zentorch_dynamic_qlinear"):
        yield
        return

    def _dynamic_qlinear(
        x,
        weight,
        weight_scales,
        bias=None,
        *,
        is_weight_prepacked=False,
        zentorch_op_name="",
    ):
        assert weight_scales.dtype == torch.float8_e8m0fnu
        out = _per_token_int8_matmul(
            x.reshape(-1, K), _kernel_weight(weight, weight_scales), bias
        )
        return out.to(x.dtype).reshape(*x.shape[:-1], weight.shape[0])

    lib_def = torch.library.Library("zentorch", "DEF")
    lib_def.define(
        "zentorch_dynamic_qlinear(Tensor input, Tensor weight, "
        "Tensor weight_scales, Tensor? bias=None, *, "
        "bool is_weight_prepacked=False, "
        "str zentorch_op_name='zentorch::zentorch_dynamic_qlinear') -> Tensor"
    )
    lib_impl = torch.library.Library("zentorch", "IMPL", "CPU")
    lib_impl.impl("zentorch_dynamic_qlinear", _dynamic_qlinear)
    yield
    lib_impl._destroy()
    lib_def._destroy()


def _mxfp4_dequant(codes: torch.Tensor, e8m0: torch.Tensor) -> torch.Tensor:
    values = break_fp4_bytes(codes.reshape(-1, K // 2), torch.float32)
    scale = torch.exp2(e8m0.float() - 127).reshape(-1, e8m0.shape[-1])
    values = values * scale.repeat_interleave(32, dim=-1)
    return values.reshape(*codes.shape[:-1], K)


def _check_e8m0_group_scale(group_scale, e8m0, codes):
    assert group_scale.dtype == torch.float8_e8m0fnu
    assert group_scale.is_contiguous()
    assert torch.equal(group_scale.view(torch.uint8), e8m0.transpose(-1, -2))
    torch.testing.assert_close(
        _kernel_weight(codes, group_scale),
        _mxfp4_dequant(codes, e8m0),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("experts", [None, 3])
def test_e8m0_group_scale_matches_mxfp4_dequant(experts):
    torch.manual_seed(0)
    lead = () if experts is None else (experts,)
    codes = _random_codes(*lead, N)
    e8m0 = torch.randint(118, 136, (*lead, N, K // 32), dtype=torch.uint8)
    group_scale = w4_group_scale_from_e8m0(e8m0)
    assert group_scale.shape == (*lead, K // 32, N)
    _check_e8m0_group_scale(group_scale, e8m0, codes)


# gpt-oss loads through the legacy converter, other MXFP4 MoE models through
# the generic one; both must reach ZentorchExpertsMxfp4.
@pytest.mark.parametrize("gpt_oss", [False, True])
def test_zen_cpu_moe_convert_emits_kernel_scales(gpt_oss):
    torch.manual_seed(0)
    E = 3
    codes = _random_codes(E, N)
    e8m0 = torch.randint(118, 136, (E, N, K // 32), dtype=torch.uint8)
    if gpt_oss:
        convert = mxfp4_oracle.convert_gpt_oss_weight_to_mxfp4_moe_kernel_format
    else:
        convert = functools.partial(
            mxfp4_oracle.convert_weight_to_mxfp4_moe_kernel_format,
            experts_cls=ZentorchExpertsMxfp4,
        )
    _, _, w13_scale, _, _, _ = convert(
        mxfp4_backend=mxfp4_oracle.Mxfp4MoeBackend.ZEN_CPU,
        layer=torch.nn.Module(),
        w13_weight=codes,
        w2_weight=codes,
        w13_weight_scale=e8m0,
        w2_weight_scale=e8m0,
    )
    _check_e8m0_group_scale(w13_scale, e8m0, codes)


def _make_layer(**params: torch.Tensor) -> torch.nn.Module:
    layer = torch.nn.Module()
    for name, t in params.items():
        setattr(layer, name, torch.nn.Parameter(t, requires_grad=False))
    return layer


def _process_keeping_params(kernel, layer: torch.nn.Module) -> None:
    params = dict(layer.named_parameters())
    kernel.process_weights_after_loading(layer)
    # Weight reloading writes through the loaded parameter objects.
    assert all(getattr(layer, name) is p for name, p in params.items())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mxfp4_linear_matches_dequantized_reference(mock_zentorch_ops, dtype):
    torch.manual_seed(0)
    codes = _random_codes(N)
    e8m0 = torch.randint(120, 130, (N, K // 32), dtype=torch.uint8)
    # The {G, N} scales are rewritten into the loaded parameter's own bytes.
    layer = _make_layer(weight=codes, weight_scale=e8m0.clone())
    kernel = ZentorchMxFp4LinearKernel(MxFp4LinearLayerConfig())
    _process_keeping_params(kernel, layer)

    x = torch.randn(5, K, dtype=dtype)
    bias = torch.randn(N, dtype=dtype)
    out = kernel.apply_weights(layer, x, bias)
    assert out.dtype == dtype
    # The kernel computes from bf16, whatever the model's dtype.
    x_bf16, bias_bf16 = x.to(torch.bfloat16), bias.to(torch.bfloat16)
    ref = _per_token_int8_matmul(x_bf16, _mxfp4_dequant(codes, e8m0), bias_bf16)
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize(
    "n,k,groups,ok", [(64, 256, 8, True), (48, 256, 8, False), (64, 256, 64, False)]
)
def test_w4_group_shape_gate(n, k, groups, ok):
    if ok:
        assert check_w4_group_shape(n, k, groups) == k // groups
    else:
        with pytest.raises(ValueError):
            check_w4_group_shape(n, k, groups)


# Each torch series starts E2M1 at its own zentorch patch; the last release
# before it in each series is refused.
@pytest.mark.parametrize(
    "installed,ok",
    [
        ("2.14.0.3", False),
        ("2.14.0.4", True),
        ("2.14.1.1", False),
        ("2.14.1.2", True),
        ("2.15.0.0", False),
        ("2.15.0.1", True),
        ("2.16.0.0", True),
        ("2.14.2.0", True),
        ("2.13.0.9", False),
        (None, False),
    ],
)
def test_e2m1_gate_follows_zentorch_version(monkeypatch, installed, ok):
    def version(name):
        if installed is None:
            raise importlib.metadata.PackageNotFoundError(name)
        return installed

    monkeypatch.setattr(zentorch_utils.importlib.metadata, "version", version)
    zentorch_utils.is_zentorch_e2m1_supported.cache_clear()
    try:
        supported, reason = zentorch_utils.is_zentorch_e2m1_supported()
    finally:
        zentorch_utils.is_zentorch_e2m1_supported.cache_clear()
    assert supported == ok
    assert (reason is None) == ok


def test_zentorch_without_e2m1_is_declined(monkeypatch):
    """A zentorch without E2M1 is declined during selection, with the reason,
    instead of failing on the first forward."""
    declined = lambda: (False, "no E2M1")  # noqa: E731
    monkeypatch.setattr(
        "vllm.model_executor.kernels.linear.mxfp4.zentorch.has_zentorch_op",
        lambda ops: True,
    )
    monkeypatch.setattr(
        "vllm.model_executor.kernels.linear.mxfp4.zentorch.is_zentorch_e2m1_supported",
        declined,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.experts.zentorch_moe.is_zentorch_e2m1_supported",
        declined,
    )
    assert ZentorchMxFp4LinearKernel.is_supported() == (False, "no E2M1")
    moe_config = _make_moe_config(8, 128, 128, 4, torch.bfloat16, MoEActivation.SILU)
    assert ZentorchExpertsMxfp4.is_supported_config(
        ZentorchExpertsMxfp4,
        moe_config,
        kMxfp4Static,
        None,
        ZentorchExpertsMxfp4.activation_format(),
    ) == (False, "no E2M1")


def test_swiglu_clamp_is_declined(monkeypatch):
    """The kernel takes no clamp, so a clamped layer must not select it."""
    monkeypatch.setattr(ZentorchExpertsMxfp4, "_supports_current_device", lambda: True)
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.experts.zentorch_moe.is_zentorch_e2m1_supported",
        lambda: (True, None),
    )
    moe_config = _make_moe_config(8, 128, 128, 4, torch.bfloat16, MoEActivation.SILU)
    args = (kMxfp4Static, None, ZentorchExpertsMxfp4.activation_format())
    supported, reason = ZentorchExpertsMxfp4.is_supported_config(
        ZentorchExpertsMxfp4, moe_config, *args
    )
    assert supported, reason
    moe_config.swiglu_limit = 7.0
    assert ZentorchExpertsMxfp4.is_supported_config(
        ZentorchExpertsMxfp4, moe_config, *args
    ) == (False, "kernel does not support SwiGLU clamp")


def test_auto_prefers_zen_cpu_over_cpu(monkeypatch):
    """ZEN_CPU has no --moe-backend name, so auto's order is its only route."""
    monkeypatch.setattr(mxfp4_oracle.current_platform, "is_cpu", lambda: True)
    monkeypatch.setattr(mxfp4_oracle.current_platform, "is_xpu", lambda: False)
    zen, cpu = mxfp4_oracle.Mxfp4MoeBackend.ZEN_CPU, mxfp4_oracle.Mxfp4MoeBackend.CPU
    assert mxfp4_oracle._get_priority_backends()[:2] == [zen, cpu]
    gpt_oss = mxfp4_oracle._get_priority_backends_for_gpt_oss()
    assert gpt_oss.index(zen) < gpt_oss.index(cpu)


def test_cpu_mxfp4_linear_keeps_both_kernels():
    """The zentorch kernel declines off Zen and the AMX one declines on it, so
    both must stay registered for CPU, zentorch first."""
    assert _POSSIBLE_MXFP4_KERNELS[PlatformEnum.CPU] == [
        ZentorchMxFp4LinearKernel,
        CPUMxFp4LinearKernel,
    ]


def test_mxfp4_activations_are_a_fallback(monkeypatch, mock_zentorch_ops):
    def check(activation_key):
        return ZentorchMxFp4LinearKernel.is_supported_config(
            MxFp4LinearLayerConfig(activation_quant_key=activation_key),
            kMxfp4Static,
            activation_key,
        )

    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", "1")
    assert check(None) == (True, None)
    supported, reason = check(kMxfp4Dynamic)
    assert not supported
    assert reason is not None and "VLLM_STRICT_QUANT_SCHEME" in reason
