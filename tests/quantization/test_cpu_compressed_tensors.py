# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""compressed-tensors weight-only FP8 / MXFP4 checkpoints on the CPU AMX kernels.

Run `pytest tests/quantization/test_cpu_compressed_tensors.py`.
"""

from functools import partial

import pytest
import torch

from vllm.model_executor.kernels.linear.mxfp4.cpu import CPUMxFp4LinearKernel
from vllm.model_executor.kernels.linear.scaled_mm.cpu import (
    CPUFp8ChannelWiseScaledMMLinearKernel,
)
from vllm.platforms import current_platform

if not current_platform.is_cpu():
    pytest.skip("skipping CPU-only tests", allow_module_level=True)

if not torch.cpu._is_amx_tile_supported():
    pytest.skip("requires AMX tile support", allow_module_level=True)


def _check_qkv_kernel(model, kernel_cls):
    scheme = model.model.layers[0].self_attn.qkv_proj.scheme
    kernel = getattr(scheme, "linear_kernel", None) or scheme.kernel
    assert isinstance(kernel, kernel_cls)


@pytest.mark.parametrize(
    "model,kernel_cls",
    [
        (
            "nm-testing/TinyLlama-1.1B-Chat-v1.0-FP8A16_channel-e2e",
            CPUFp8ChannelWiseScaledMMLinearKernel,
        ),
        (
            "nm-testing/TinyLlama-1.1B-Chat-v1.0-FP8A16_tensor-e2e",
            CPUFp8ChannelWiseScaledMMLinearKernel,
        ),
        ("nm-testing/TinyLlama-1.1B-Chat-v1.0-MXFP4", CPUMxFp4LinearKernel),
    ],
)
def test_cpu_compressed_tensors_weight_only_linear(
    vllm_runner, monkeypatch, model, kernel_cls
):
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    with vllm_runner(model, dtype="bfloat16", enforce_eager=True) as llm:
        llm.apply_model(partial(_check_qkv_kernel, kernel_cls=kernel_cls))
        output = llm.generate_greedy(["The capital of France is"], max_tokens=8)
    assert "Paris" in output[0][1]
