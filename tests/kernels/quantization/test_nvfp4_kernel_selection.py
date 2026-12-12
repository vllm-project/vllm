# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for NVFP4 linear kernel selection order (CPU-only)."""

import pytest

import vllm.model_executor.kernels.linear as linear_mod
from vllm.model_executor.kernels.linear import (
    _POSSIBLE_NVFP4_KERNELS,
    CutlassNvFp4LinearKernel,
    FlashInferB12xNvFp4LinearKernel,
    FlashInferCuteDslNvFp4W4A16LinearKernel,
    FlashInferCutlassNvFp4LinearKernel,
    HummingNvFp4LinearKernel,
    MarlinNvFp4LinearKernel,
    init_nvfp4_linear_kernel,
)
from vllm.platforms.interface import DeviceCapability, PlatformEnum

# W4A4 kernels that run on SM120/121, where the head of the list is gated to
# sm_10x and selection falls through to whatever follows.
W4A4_KERNELS_ON_SM12X = (
    FlashInferCutlassNvFp4LinearKernel,
    FlashInferB12xNvFp4LinearKernel,
    CutlassNvFp4LinearKernel,
)


@pytest.mark.parametrize("w4a4_kernel", W4A4_KERNELS_ON_SM12X)
def test_w4a16_kernel_does_not_precede_w4a4_kernels(w4a4_kernel):
    candidates = _POSSIBLE_NVFP4_KERNELS[PlatformEnum.CUDA]
    w4a16_index = candidates.index(FlashInferCuteDslNvFp4W4A16LinearKernel)
    assert candidates.index(w4a4_kernel) < w4a16_index, (
        f"{w4a4_kernel.__name__} must be preferred over "
        f"{FlashInferCuteDslNvFp4W4A16LinearKernel.__name__}"
    )


@pytest.mark.parametrize(
    ("capability", "linear_backend", "humming_supported", "expected"),
    [
        (DeviceCapability(12, 1), "auto", True, HummingNvFp4LinearKernel),
        (DeviceCapability(12, 1), "marlin", True, MarlinNvFp4LinearKernel),
        (DeviceCapability(12, 1), "auto", False, MarlinNvFp4LinearKernel),
        (DeviceCapability(12, 0), "auto", True, MarlinNvFp4LinearKernel),
    ],
)
def test_w4a16_auto_prefers_humming_on_sm121(
    monkeypatch, capability, linear_backend, humming_supported, expected
):
    monkeypatch.setattr(linear_mod.current_platform, "_enum", PlatformEnum.CUDA)
    monkeypatch.setattr(
        linear_mod, "_get_linear_backend", lambda *, quantization: linear_backend
    )
    monkeypatch.setattr(
        linear_mod.current_platform,
        "get_device_capability",
        lambda device_id=0: capability,
    )
    monkeypatch.setattr(
        HummingNvFp4LinearKernel,
        "is_supported",
        classmethod(
            lambda cls, compute_capability=None: (humming_supported, "no humming")
        ),
    )
    for kernel_cls in (
        MarlinNvFp4LinearKernel,
        FlashInferCuteDslNvFp4W4A16LinearKernel,
    ):
        monkeypatch.setattr(
            kernel_cls,
            "is_supported",
            classmethod(lambda cls, compute_capability=None: (True, None)),
        )

    kernel = init_nvfp4_linear_kernel(use_a16=True)

    assert type(kernel) is expected
