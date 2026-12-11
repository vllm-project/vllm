# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for CPU unquantized GEMM dispatch behavior."""

import pytest
import torch

from vllm.model_executor.layers import utils
from vllm.platforms import CpuArchEnum, current_platform
from vllm.utils.torch_utils import set_default_torch_dtype


def test_dispatch_prepacks_arm_bf16_causal_conv(monkeypatch):
    monkeypatch.setattr(
        current_platform, "get_cpu_architecture", lambda: CpuArchEnum.ARM
    )
    monkeypatch.setattr(torch.cpu, "get_capabilities", lambda: {"bf16": True})
    monkeypatch.setattr(torch.cpu, "_is_avx512_bf16_supported", lambda: False)

    packed = torch.randn(32, 4, dtype=torch.bfloat16)
    pack_inputs = []

    def pack(weight):
        pack_inputs.append(weight.clone())
        return packed

    monkeypatch.setattr(utils.cpu_ops, "causal_conv1d_weight_pack", pack)
    original = torch.randn(32, 1, 4, dtype=torch.bfloat16)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(original.clone(), requires_grad=False)

    utils.dispatch_cpu_unquantized_gemm(layer, remove_weight=False)

    assert len(pack_inputs) == 1
    # Check causal_conv1d_weight_pack received the expected weights
    torch.testing.assert_close(pack_inputs[0], original.view(32, 4))
    # Check we have correctly stashed the unpacked weights
    torch.testing.assert_close(layer._cpu_unpacked_conv_weight, original.view(32, 4))
    # Check we have correctly stored the packed weights
    assert layer.weight.data_ptr() == packed.data_ptr()


def test_dispatch_does_not_pack_3d_expert_weight(monkeypatch):
    monkeypatch.setattr(
        current_platform, "get_cpu_architecture", lambda: CpuArchEnum.ARM
    )
    monkeypatch.setattr(torch.cpu, "get_capabilities", lambda: {"bf16": True})
    monkeypatch.setattr(torch.cpu, "_is_avx512_bf16_supported", lambda: False)
    pack_calls = []
    monkeypatch.setattr(
        utils.cpu_ops,
        "causal_conv1d_weight_pack",
        lambda weight: pack_calls.append(weight),
    )

    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        torch.randn(8, 32, 4, dtype=torch.bfloat16), requires_grad=False
    )
    utils.dispatch_cpu_unquantized_gemm(layer, remove_weight=False)
    assert pack_calls == []


@pytest.fixture(autouse=True)
def _fresh_zentorch_weight_caches():
    """Drop zentorch's weight-pack caches. They are keyed by data pointer, so a
    test weight landing on an earlier test's freed address would read a stale
    pack."""
    for name in ("zentorch_flush_moe_weight_cache", "zentorch_clear_weight_cache"):
        if hasattr(torch.ops.zentorch, name):
            getattr(torch.ops.zentorch, name)()


@pytest.fixture(scope="module")
def _mock_zentorch_linear_unary():
    """Register a mock zentorch_linear_unary op when zentorch is not installed.

    Allows the dispatch tests to run in CI without a real zentorch build.
    Skips registration when zentorch is already available.
    """
    if hasattr(torch.ops.zentorch, "zentorch_linear_unary"):
        yield
        return

    lib_def = torch.library.Library("zentorch", "DEF")
    lib_def.define(
        "zentorch_linear_unary("
        "Tensor input, "
        "Tensor weight, "
        "Tensor? bias, "
        "bool is_weight_prepacked=False"
        ") -> Tensor"
    )

    lib_impl = torch.library.Library("zentorch", "IMPL", "CPU")
    lib_impl.impl(
        "zentorch_linear_unary",
        lambda input, weight, bias, is_weight_prepacked=False: (
            torch.nn.functional.linear(input, weight, bias)
        ),
    )

    yield

    lib_impl._destroy()
    lib_def._destroy()


def _zentorch_lacks_fp16() -> bool:
    # fp16 zentorch matmul needs AVX512-FP16 (AMD Venice / 6th Gen EPYC onwards)
    return (
        hasattr(torch.ops.zentorch, "zentorch_is_fp16_supported")
        and not torch.ops.zentorch.zentorch_is_fp16_supported()
    )


@pytest.mark.usefixtures("_mock_zentorch_linear_unary")
def test_dispatch_cpu_unquantized_gemm_uses_zentorch_on_zen(monkeypatch):
    monkeypatch.setattr(current_platform, "is_zen_cpu", lambda: True)

    layer = torch.nn.Linear(16, 8, bias=True)
    x = torch.randn(4, 16)
    expected = torch.nn.functional.linear(x, layer.weight, layer.bias)

    utils.dispatch_cpu_unquantized_gemm(layer, remove_weight=False)
    output = layer.cpu_linear(x, layer.weight, layer.bias)

    torch.testing.assert_close(output, expected)


@pytest.mark.usefixtures("_mock_zentorch_linear_unary")
def test_dispatch_cpu_unquantized_gemm_zen_remove_weight(monkeypatch):
    monkeypatch.setattr(current_platform, "is_zen_cpu", lambda: True)

    layer = torch.nn.Linear(16, 8, bias=True)
    utils.dispatch_cpu_unquantized_gemm(layer, remove_weight=True)

    assert layer.weight.numel() == 0


@pytest.mark.usefixtures("_mock_zentorch_linear_unary")
def test_dispatch_cpu_unquantized_gemm_logs_zentorch_dispatch(monkeypatch):
    monkeypatch.setattr(current_platform, "is_zen_cpu", lambda: True)
    expected_prepacked = bool(utils.envs.VLLM_ZENTORCH_WEIGHT_PREPACK) and hasattr(
        torch.ops.zentorch, "zentorch_weight_prepack_for_linear"
    )

    log_calls = []
    monkeypatch.setattr(
        utils.logger, "debug_once", lambda *args: log_calls.append(args)
    )

    layer = torch.nn.Linear(16, 8, bias=True)
    utils.dispatch_cpu_unquantized_gemm(layer, remove_weight=False)

    assert log_calls == [
        (
            "CPU unquantized GEMM dispatch: using zentorch_linear_unary (prepacked=%s)",
            expected_prepacked,
        )
    ]


@pytest.mark.usefixtures("_mock_zentorch_linear_unary")
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_dispatch_cpu_unquantized_gemm_remove_weight_keeps_dtype(
    monkeypatch, weight_dtype
):
    if weight_dtype is torch.float16 and _zentorch_lacks_fp16():
        pytest.skip("fp16 zentorch matmul needs AVX512-FP16 (Venice+); CPU lacks it")

    monkeypatch.setattr(current_platform, "is_zen_cpu", lambda: True)

    layer = torch.nn.Linear(16, 8, bias=False, dtype=weight_dtype)
    loading_dtype = (
        torch.float32 if weight_dtype is not torch.float32 else torch.bfloat16
    )
    with set_default_torch_dtype(loading_dtype):
        utils.dispatch_cpu_unquantized_gemm(layer, remove_weight=True)

    assert layer.weight.numel() == 0
    assert layer.weight.dtype is weight_dtype

    x = torch.randn(4, 16, dtype=weight_dtype)
    output = layer.cpu_linear(x, layer.weight, None)
    assert not output.isnan().any()


# Room for a different accumulation order (fp32) and output rounding (bf16, fp16).
_LINEAR_TOLERANCES = {
    torch.float32: dict(rtol=1e-4, atol=1e-4),
    torch.bfloat16: dict(rtol=1.6e-2, atol=1e-2),
    torch.float16: dict(rtol=2e-3, atol=2e-3),
}


@pytest.mark.usefixtures("_mock_zentorch_linear_unary")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    ("input_shape", "out_features", "sliced"),
    [
        ((1, 64), 48, False),
        ((7, 1000), 130, False),
        ((2, 5, 256), 64, False),
        ((7, 1000), 130, True),
    ],
)
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("prepack", [False, True])
def test_dispatch_cpu_unquantized_gemm_zentorch_matches_linear(
    monkeypatch, dtype, input_shape, out_features, sliced, bias, prepack
):
    """zentorch_linear_unary matches F.linear across shapes, dtypes and layouts."""
    if dtype is torch.float16 and _zentorch_lacks_fp16():
        pytest.skip("fp16 zentorch matmul needs AVX512-FP16 (Venice+); CPU lacks it")
    if prepack and not hasattr(
        torch.ops.zentorch, "zentorch_weight_prepack_for_linear"
    ):
        pytest.skip("zentorch_weight_prepack_for_linear is not registered")
    monkeypatch.setattr(current_platform, "is_zen_cpu", lambda: True)
    monkeypatch.setattr(utils.envs, "VLLM_ZENTORCH_WEIGHT_PREPACK", prepack)

    torch.manual_seed(0)
    in_features = input_shape[-1]
    layer = torch.nn.Linear(in_features, out_features, bias=bias, dtype=dtype)
    # A column slice of a wider tensor, as left by splitting a fused output.
    padding = 16 if sliced else 0
    x = torch.randn(*input_shape[:-1], in_features + padding, dtype=dtype)
    x = x[..., :in_features]
    expected = torch.nn.functional.linear(
        x.float(), layer.weight.float(), layer.bias.float() if bias else None
    )

    utils.dispatch_cpu_unquantized_gemm(layer, remove_weight=False)
    output = layer.cpu_linear(x, layer.weight, layer.bias)

    assert output.dtype is dtype
    assert output.shape == (*input_shape[:-1], out_features)
    torch.testing.assert_close(output.float(), expected, **_LINEAR_TOLERANCES[dtype])
