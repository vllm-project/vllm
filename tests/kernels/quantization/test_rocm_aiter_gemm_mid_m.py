# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AITER's prebuilt gfx942 linear kernels against the kernels they replace."""

import pytest
import torch

from vllm._aiter_ops import find_gemm_mid_m, has_gemm_mid_m, rocm_aiter_ops
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.kernels.linear import init_fp8_linear_kernel
from vllm.model_executor.kernels.linear.fp8.aiter import (
    AiterMidBatchPerTokenFp8LinearKernel,
)
from vllm.model_executor.kernels.linear.fp8.pytorch import RowWiseTorchFp8LinearKernel
from vllm.model_executor.kernels.linear.fp8.rocm import (
    rocm_per_tensor_float_w8a8_scaled_mm_impl,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    _maybe_pad_fp8_weight,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
    kFp8StaticChannelSym,
)
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
from vllm.platforms import current_platform

SWITCH = "VLLM_ROCM_USE_AITER_GEMM_MID_M"
QKV_LINEAR, QKV, OUT = (20480, 4096), (17408, 4096), (4096, 8192)
BF16, FP8 = torch.bfloat16, current_platform.fp8_dtype()

pytestmark = pytest.mark.skipif(
    not (current_platform.is_rocm() and has_gemm_mid_m("bf16", *OUT)),
    reason="Requires MI300X and an AITER version with gemm_mid_m",
)


@pytest.fixture(autouse=True)
def use_aiter(monkeypatch):
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    rocm_aiter_ops.refresh_env_variables()
    yield
    monkeypatch.undo()
    rocm_aiter_ops.refresh_env_variables()


def _config(mode):
    return set_current_vllm_config(
        VllmConfig(
            device_config=DeviceConfig("cuda"),
            compilation_config=CompilationConfig(mode=mode),
        )
    )


def _captured(fn):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    graph.replay()
    return out.clone()


def _on_and_off(monkeypatch, fn):
    taken = []

    def spy(*args):
        gemm = find_gemm_mid_m(*args)
        taken.append(gemm is not None)
        return gemm

    linear = "vllm.model_executor.kernels.linear.fp8"
    for module in (
        "vllm._aiter_ops",
        "vllm.model_executor.layers.utils",
        f"{linear}.aiter",
        f"{linear}.rocm",
    ):
        monkeypatch.setattr(f"{module}.find_gemm_mid_m", spy)
    on = _captured(fn)
    was_taken = any(taken)
    taken.clear()
    monkeypatch.setenv(SWITCH, "0")
    off = _captured(fn)
    assert not any(taken)
    assert on.isfinite().all()
    assert torch.equal(on, off)
    return was_taken


def _cancelling_operands(m, n, k):
    order = torch.randperm(k, device="cuda")
    x, w = (torch.randn(rows, k // 2, device="cuda") for rows in (m, n))
    return torch.cat([x, -x], 1)[:, order], torch.cat([w, w], 1)[:, order]


def _fp8(*operands):
    return (_maybe_pad_fp8_weight((x * 8).to(FP8)) for x in operands)


def _scale(*shape):
    return torch.rand(shape, device="cuda") * 0.01 + 0.005


@pytest.mark.parametrize(
    "shape, m, taken",
    [
        (QKV_LINEAR, 5, False),
        (QKV_LINEAR, 6, True),
        (QKV_LINEAR, 16, True),
        (QKV_LINEAR, 32, False),
        (QKV_LINEAR, 64, True),
        (QKV_LINEAR, 65, False),
        (QKV, 16, True),
        (QKV, 48, False),
        (QKV, 64, True),
        (OUT, 16, True),
        (OUT, 25, True),
        (OUT, 64, True),
    ],
)
def test_bf16(monkeypatch, shape, m, taken):
    n, k = shape
    x, w = (t.to(BF16) for t in _cancelling_operands(m, n, k))

    def fn():
        return rocm_unquantized_gemm_impl(x, w)

    assert _on_and_off(monkeypatch, fn) == taken


@pytest.mark.parametrize("shape", [QKV_LINEAR, OUT])
@pytest.mark.parametrize("m", [5, 16, 17, 64, 65])
def test_fp8_blocks(monkeypatch, shape, m):
    n, k = shape
    x, w = _fp8(*_cancelling_operands(m, n, k))
    x = x.contiguous()
    xs, ws = _scale(m, k // 128), _scale(n // 128, k // 128)

    def fn():
        return rocm_aiter_ops.gemm_a8w8_blockscale(
            x, w, xs, ws, [128, 128], output_dtype=BF16
        )

    assert _on_and_off(monkeypatch, fn) == (m <= 64)


@pytest.mark.parametrize("shape", [QKV_LINEAR, QKV, OUT])
@pytest.mark.parametrize("m", [4, 5, 16, 32, 40, 64, 65])
def test_fp8_per_tensor(monkeypatch, shape, m):
    n, k = shape
    x, w = _fp8(*_cancelling_operands(m, n, k))
    x, w = x.contiguous(), w.t()
    xs, ws = _scale(), _scale(1)

    def fn():
        return rocm_per_tensor_float_w8a8_scaled_mm_impl(x, w, BF16, xs, ws, None)

    taken = 5 <= m <= 32 or (shape == QKV and 49 <= m <= 64)
    assert _on_and_off(monkeypatch, fn) == taken


def test_input_with_gaps_between_rows(monkeypatch):
    x, w = _fp8(*_cancelling_operands(16, *OUT))
    assert not x.is_contiguous()
    xs, ws = _scale(), _scale(1)

    def fn():
        return rocm_per_tensor_float_w8a8_scaled_mm_impl(x, w.t(), BF16, xs, ws, None)

    assert not _on_and_off(monkeypatch, fn)


def _channel_kernel(weight_shape):
    return init_fp8_linear_kernel(
        activation_quant_key=kFp8DynamicTokenSym,
        weight_quant_key=kFp8StaticChannelSym,
        input_dtype=BF16,
        out_dtype=BF16,
        weight_shape=weight_shape,
    )


@pytest.mark.parametrize("shape", [QKV_LINEAR, QKV, OUT])
@pytest.mark.parametrize("m", [1, 4, 5, 16, 32, 40, 64, 65])
def test_fp8_per_channel(monkeypatch, shape, m):
    n, k = shape
    with _config(CompilationMode.NONE):
        kernel = _channel_kernel(shape)
        assert type(kernel) is AiterMidBatchPerTokenFp8LinearKernel
        layer = torch.nn.Module()
        x, w = _cancelling_operands(m, n, k)
        x, w = x.to(BF16), (w * 8).to(FP8)
        layer.weight = torch.nn.Parameter(w.t(), requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(_scale(n, 1), requires_grad=False)
        layer.input_scale = layer.input_scale_ub = None
        kernel.process_weights_after_loading(layer)
        _on_and_off(monkeypatch, lambda: kernel.apply_weights(layer, x))
        eager = kernel.apply_weights(layer, x)
        torch_kernel = RowWiseTorchFp8LinearKernel(
            kernel.config, kernel.layer_param_names
        )
        assert torch.equal(eager, torch_kernel.apply_weights(layer, x))


def test_not_used(monkeypatch):
    assert find_gemm_mid_m("bf16", 16, *OUT) is None, "used outside graph capture"
    with _config(CompilationMode.VLLM_COMPILE):
        assert type(_channel_kernel(OUT)) is not AiterMidBatchPerTokenFp8LinearKernel
    with _config(CompilationMode.NONE):
        other = _channel_kernel((1232, 4096))
        assert type(other) is not AiterMidBatchPerTokenFp8LinearKernel
        monkeypatch.setenv(SWITCH, "0")
        assert type(_channel_kernel(OUT)) is RowWiseTorchFp8LinearKernel
