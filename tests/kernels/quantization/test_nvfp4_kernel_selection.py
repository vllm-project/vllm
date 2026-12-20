# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for NVFP4 linear kernel selection order (CPU-only)."""

import pytest

import vllm.model_executor.kernels.linear as linear_mod
from vllm.model_executor.kernels.linear import (
    _POSSIBLE_NVFP4_KERNELS,
    B12xNvFp4W4A16LinearKernel,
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
    ("capability", "disabled", "expected"),
    [
        (
            DeviceCapability(10, 0),
            FlashInferCuteDslNvFp4W4A16LinearKernel,
            MarlinNvFp4LinearKernel,
        ),
        (
            DeviceCapability(12, 1),
            HummingNvFp4LinearKernel,
            MarlinNvFp4LinearKernel,
        ),
    ],
)
def test_w4a16_auto_default_honors_disabled_kernels(
    monkeypatch, capability, disabled, expected
):
    monkeypatch.setattr(linear_mod.current_platform, "_enum", PlatformEnum.CUDA)
    monkeypatch.setattr(
        linear_mod, "_get_linear_backend", lambda *, quantization: "auto"
    )
    monkeypatch.setattr(
        linear_mod.current_platform,
        "get_device_capability",
        lambda device_id=0: capability,
    )
    monkeypatch.setattr("vllm.envs.VLLM_DISABLED_KERNELS", [disabled.__name__])
    candidates = [
        FlashInferCuteDslNvFp4W4A16LinearKernel,
        MarlinNvFp4LinearKernel,
        B12xNvFp4W4A16LinearKernel,
    ]
    monkeypatch.setitem(_POSSIBLE_NVFP4_KERNELS, PlatformEnum.CUDA, candidates)
    for kernel_cls in candidates:
        monkeypatch.setattr(
            kernel_cls,
            "is_supported",
            classmethod(lambda cls, compute_capability=None: (True, None)),
        )
    # Humming is the forced default on SM120/121; make it usable here so only
    # VLLM_DISABLED_KERNELS can keep it from being picked.
    monkeypatch.setattr(
        HummingNvFp4LinearKernel,
        "is_supported",
        classmethod(lambda cls, compute_capability=None: (True, None)),
    )
    monkeypatch.setattr(
        HummingNvFp4LinearKernel,
        "can_implement",
        classmethod(lambda cls, config: (True, None)),
    )

    kernel = init_nvfp4_linear_kernel(use_a16=True)

    assert type(kernel) is expected
