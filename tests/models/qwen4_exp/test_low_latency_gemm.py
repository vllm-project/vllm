# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which Qwen4Exp layers get the model's low-latency GEMM (CPU-only)."""

from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vllm.config import (
    KernelConfig,
    VllmConfig,
    get_current_vllm_config_or_none,
    set_current_vllm_config,
)
from vllm.model_executor.layers import linear
from vllm.model_executor.layers import utils as layer_utils
from vllm.model_executor.layers import vocab_parallel_embedding as vocab
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    _use_default_gemm,
)
from vllm.models.qwen4_exp.nvidia import low_latency_gemm
from vllm.platforms import current_platform

BA, QKVZ, OUT, HEAD = (24, 64), (128, 64), (64, 32), (256, 64)


def _flashinfer_dispatch(layer, x, weight, bias=None):
    raise AssertionError("not called")


@pytest.fixture
def cuda_with_flashinfer(monkeypatch: pytest.MonkeyPatch) -> None:
    """A CUDA GPU on which FlashInfer's BF16 dispatch and the skinny GEMM run,
    with plans for the four test shapes."""

    def dispatch(backend: str = "auto"):
        if backend == "flashinfer":
            return _flashinfer_dispatch
        return layer_utils.cuda_unquantized_gemm

    def get_dispatch():
        config = get_current_vllm_config_or_none()
        flashinfer = config is not None and (
            config.kernel_config.linear_backend == "flashinfer"
        )
        return _flashinfer_dispatch if flashinfer else None

    monkeypatch.setattr(linear, "dispatch_unquantized_gemm", dispatch)
    monkeypatch.setattr(
        linear, "uses_flashinfer_bf16_dispatch", lambda b: b == "flashinfer"
    )
    monkeypatch.setattr(vocab, "get_flashinfer_bf16_dispatch", get_dispatch)
    monkeypatch.setattr(low_latency_gemm, "get_flashinfer_bf16_dispatch", get_dispatch)
    skinny = low_latency_gemm.shape_dynamic_skinny_gemm
    monkeypatch.setattr(skinny, "is_available", lambda: True)
    monkeypatch.setattr(skinny, "request_warmup_configs", Mock())
    monkeypatch.setattr(
        low_latency_gemm,
        "QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY",
        {
            current_platform.get_device_capability(): {
                shape: {1: None} for shape in (BA, QKVZ, OUT, HEAD)
            }
        },
    )


def _layer(cls: type[nn.Module], shape: tuple[int, int], method) -> nn.Module:
    layer = cls.__new__(cls)
    nn.Module.__init__(layer)
    layer.weight = nn.Parameter(torch.empty(shape), requires_grad=False)
    layer.quant_method = method
    return layer


@pytest.mark.parametrize("backend", ["auto", "flashinfer"])
def test_low_latency_gemm_layers(cuda_with_flashinfer, backend: str) -> None:
    """GDN ba and qkvz, which leave FlashInfer's BF16 dispatch for the overlap,
    get the model's plans and stay off it; under flashinfer the other linear
    layers and the LM head keep the dispatch. With auto every planned layer
    gets the plans."""
    unified = backend == "flashinfer"
    with set_current_vllm_config(
        VllmConfig(kernel_config=KernelConfig(linear_backend=backend))
    ):
        model = nn.Module()
        model.ba = _layer(linear.LinearBase, BA, linear.UnquantizedLinearMethod())
        model.qkvz = _layer(linear.LinearBase, QKVZ, linear.UnquantizedLinearMethod())
        model.out = _layer(linear.LinearBase, OUT, linear.UnquantizedLinearMethod())
        model.head = _layer(
            vocab.ParallelLMHead, HEAD, vocab.UnquantizedEmbeddingMethod()
        )
        _use_default_gemm(model.ba)
        _use_default_gemm(model.qkvz)
        low_latency_gemm.enable_qwen4_exp_low_latency_gemm(model, torch.bfloat16)

    for name in ("ba", "qkvz"):
        method = getattr(model, name).quant_method
        assert type(method) is low_latency_gemm.Qwen4ExpLowLatencyLinearMethod, name
        assert method._gemm_impl is layer_utils.cuda_unquantized_gemm, name
        assert not method.uses_flashinfer_bf16_dispatch, name
    out, head = model.out.quant_method, model.head.quant_method
    if unified:
        assert type(out) is linear.UnquantizedLinearMethod
        assert out.uses_flashinfer_bf16_dispatch
        assert type(head) is vocab.UnquantizedEmbeddingMethod
    else:
        assert type(out) is low_latency_gemm.Qwen4ExpLowLatencyLinearMethod
        assert type(head) is low_latency_gemm.Qwen4ExpLowLatencyEmbeddingMethod
