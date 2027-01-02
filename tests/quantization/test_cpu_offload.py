# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Expanded quantized model tests for CPU offloading
# Base tests: tests/basic_correctness/cpu_offload/test_cpu_offload.py

import pytest
import torch

from tests.quantization.utils import is_quant_method_supported
from vllm.model_executor.model_loader.utils import device_loading_context
from vllm.model_executor.offloader.uva import UVAOffloader
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform

from ..utils import compare_two_settings


@pytest.mark.skipif(
    not is_quant_method_supported("fp8"),
    reason="fp8 is not supported on this GPU type.",
)
def test_cpu_offload_fp8():
    # Test loading a quantized checkpoint
    compare_two_settings(
        "neuralmagic/Qwen2-1.5B-Instruct-FP8",
        ["--enforce_eager"],
        ["--enforce_eager", "--cpu-offload-gb", "1"],
        max_wait_seconds=480,
    )


@pytest.mark.skipif(
    not is_quant_method_supported("gptq_marlin"),
    reason="gptq_marlin is not supported on this GPU type.",
)
def test_cpu_offload_gptq(monkeypatch):
    # This quant method is sensitive to dummy weights, so we force real weights
    monkeypatch.setenv("VLLM_TEST_FORCE_LOAD_FORMAT", "auto")
    # Test GPTQ Marlin
    compare_two_settings(
        "Qwen/Qwen2-1.5B-Instruct-GPTQ-Int4",
        ["--enforce_eager"],
        ["--enforce_eager", "--cpu-offload-gb", "1"],
        max_wait_seconds=480,
    )


@pytest.mark.skipif(
    not is_quant_method_supported("awq_marlin"),
    reason="awq_marlin is not supported on this GPU type.",
)
def test_cpu_offload_awq(monkeypatch):
    # This quant method is sensitive to dummy weights, so we force real weights
    monkeypatch.setenv("VLLM_TEST_FORCE_LOAD_FORMAT", "auto")
    # Test AWQ Marlin
    compare_two_settings(
        "Qwen/Qwen2-1.5B-Instruct-AWQ",
        ["--enforce_eager"],
        ["--enforce_eager", "--cpu-offload-gb", "1"],
        max_wait_seconds=480,
    )


@pytest.mark.skipif(
    not is_quant_method_supported("gptq_marlin"),
    reason="gptq_marlin is not supported on this GPU type.",
)
def test_cpu_offload_compressed_tensors(monkeypatch):
    # This quant method is sensitive to dummy weights, so we force real weights
    monkeypatch.setenv("VLLM_TEST_FORCE_LOAD_FORMAT", "auto")
    # Test wNa16
    compare_two_settings(
        "nm-testing/Qwen1.5-MoE-A2.7B-Chat-quantized.w4a16",
        ["--enforce_eager"],
        ["--enforce_eager", "--cpu-offload-gb", "1"],
        max_wait_seconds=480,
        include_seeded_sampling=False,
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA UVA")
@pytest.mark.parametrize("repack_grows_weight", [False, True])
def test_uva_offload_after_weight_repack(repack_grows_weight):
    device = torch.device("cuda")
    layer = torch.nn.Linear(4, 4, bias=False, device=device)
    offloader = UVAOffloader(cpu_offload_max_bytes=4096)
    if not (offloader.uva_offloading and offloader.pin_memory):
        pytest.skip("Requires UVA offloading with pinned memory")
    offloader.wrap_modules(module for module in (layer,))
    initial_storage = layer.weight.untyped_storage().data_ptr()

    size = 8 if repack_grows_weight else 4
    repacked_weight = torch.ones((size, 4), device=device)
    with device_loading_context(layer, device):
        replace_parameter(layer, "weight", repacked_weight)
        processed_storage = layer.weight.untyped_storage().data_ptr()

    restored_storage = layer.weight.untyped_storage().data_ptr()
    if repack_grows_weight:
        assert processed_storage == repacked_weight.untyped_storage().data_ptr()
        assert restored_storage != processed_storage
    else:
        assert restored_storage == processed_storage == initial_storage
    torch.testing.assert_close(layer.weight, repacked_weight, rtol=0, atol=0)
