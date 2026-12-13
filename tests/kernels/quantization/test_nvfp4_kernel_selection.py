# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for NVFP4 linear kernel selection (CPU-only)."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import pytest

from vllm.model_executor.kernels.linear import (
    _POSSIBLE_NVFP4_KERNELS,
    CutlassNvFp4LinearKernel,
    FlashInferB12xNvFp4LinearKernel,
    FlashInferCuteDslNvFp4LinearKernel,
    FlashInferCuteDslNvFp4W4A16LinearKernel,
    FlashInferCutlassNvFp4LinearKernel,
    MarlinNvFp4LinearKernel,
    init_nvfp4_linear_kernel,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp8Dynamic,
    kNvfp4Dynamic,
)
from vllm.platforms.interface import DeviceCapability, PlatformEnum

pytestmark = pytest.mark.cpu_test

# W4A4 kernels that run on SM120/121, where the head of the list is gated to
# sm_10x and selection falls through to whatever follows.
W4A4_KERNELS_ON_SM12X = (
    FlashInferCutlassNvFp4LinearKernel,
    FlashInferB12xNvFp4LinearKernel,
    CutlassNvFp4LinearKernel,
)

# Kernels that outrank CUTLASS (W4A4) and Marlin (W4A16). They check support
# through their own `current_platform` binding, which the patched
# `linear.current_platform` does not reach, so they are forced unsupported to
# keep selection independent of the host.
_HIGHER_PRIORITY_NVFP4_KERNELS = (
    FlashInferCuteDslNvFp4LinearKernel,
    FlashInferCutlassNvFp4LinearKernel,
    FlashInferB12xNvFp4LinearKernel,
    FlashInferCuteDslNvFp4W4A16LinearKernel,
)


@pytest.mark.parametrize("w4a4_kernel", W4A4_KERNELS_ON_SM12X)
def test_w4a16_kernel_does_not_precede_w4a4_kernels(w4a4_kernel):
    candidates = _POSSIBLE_NVFP4_KERNELS[PlatformEnum.CUDA]
    w4a16_index = candidates.index(FlashInferCuteDslNvFp4W4A16LinearKernel)
    assert candidates.index(w4a4_kernel) < w4a16_index, (
        f"{w4a4_kernel.__name__} must be preferred over "
        f"{FlashInferCuteDslNvFp4W4A16LinearKernel.__name__}"
    )


@contextmanager
def _cuda_selection(capability: int = 100):
    """Select as on a CUDA GPU where only CUTLASS (W4A4) and Marlin (W4A16)
    are supported, so the requested activation scheme decides the kernel."""
    with (
        patch("vllm.model_executor.kernels.linear.current_platform") as platform,
        patch(
            "vllm.platforms.current_platform.get_device_capability",
            return_value=DeviceCapability(capability // 10, capability % 10),
        ),
        patch.object(
            CutlassNvFp4LinearKernel, "is_supported", return_value=(True, None)
        ),
        patch.object(
            MarlinNvFp4LinearKernel, "is_supported", return_value=(True, None)
        ),
        ExitStack() as stack,
    ):
        for kernel_cls in _HIGHER_PRIORITY_NVFP4_KERNELS:
            stack.enter_context(
                patch.object(
                    kernel_cls, "is_supported", return_value=(False, "patched")
                )
            )
        platform._enum = PlatformEnum.CUDA
        platform.get_device_capability.return_value = DeviceCapability(
            capability // 10, capability % 10
        )
        platform.is_device_capability_family.return_value = False
        yield


@contextmanager
def _linear_activation_override(activation_key):
    """Act as if `--quantization-config.linear.activation` were set."""
    linear = "vllm.model_executor.kernels.linear"
    with (
        patch(
            f"{linear}._user_linear_activation_override", return_value=activation_key
        ),
        patch(f"{linear}._user_linear_activation_override_is_set", return_value=True),
    ):
        yield


def test_default_activation_key_selects_w4a4_kernel():
    """The default request is unchanged from the old `use_a16=False`."""
    with _cuda_selection():
        kernel = init_nvfp4_linear_kernel()
    assert isinstance(kernel, CutlassNvFp4LinearKernel)


def test_none_activation_key_selects_weight_only_kernel():
    """`None` requests weight-only (W4A16), the old `use_a16=True`."""
    with _cuda_selection():
        kernel = init_nvfp4_linear_kernel(activation_quant_key=None)
    assert isinstance(kernel, MarlinNvFp4LinearKernel)
    assert kernel.executed_activation_key(None) is None


def test_null_activation_override_selects_weight_only_kernel():
    with _linear_activation_override(None), _cuda_selection():
        kernel = init_nvfp4_linear_kernel(activation_quant_key=kNvfp4Dynamic)
    assert isinstance(kernel, MarlinNvFp4LinearKernel)


def test_unsupported_activation_override_is_rejected():
    """No NVFP4 kernel runs MXFP8 activations, so selection must fail."""
    with (
        _linear_activation_override(kMxfp8Dynamic),
        _cuda_selection(),
        pytest.raises(ValueError, match="quantization scheme"),
    ):
        init_nvfp4_linear_kernel(activation_quant_key=kNvfp4Dynamic)
