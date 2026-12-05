# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for NVFP4 linear kernel selection order (CPU-only)."""

from unittest.mock import patch

import pytest

from vllm.model_executor.kernels.linear import (
    _POSSIBLE_NVFP4_KERNELS,
    CutlassNvFp4LinearKernel,
    FlashInferB12xNvFp4LinearKernel,
    FlashInferBatchInvariantNvFp4LinearKernel,
    FlashInferCuteDslNvFp4W4A16LinearKernel,
    FlashInferCutlassNvFp4LinearKernel,
    init_nvfp4_linear_kernel,
)
from vllm.platforms.interface import PlatformEnum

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
    ("flashinfer_supported", "expected"),
    [
        (True, FlashInferBatchInvariantNvFp4LinearKernel),
        (False, CutlassNvFp4LinearKernel),
    ],
    ids=["flashinfer", "cutlass-fallback"],
)
def test_batch_invariance_w4a4_kernel(monkeypatch, flashinfer_supported, expected):
    """VLLM_BATCH_INVARIANT forces FlashInfer's batch-invariant class on SM10x,
    and CUTLASS where that class does not run."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    with (
        patch.object(
            FlashInferBatchInvariantNvFp4LinearKernel,
            "is_supported",
            return_value=(flashinfer_supported, None),
        ),
        patch.object(
            CutlassNvFp4LinearKernel, "is_supported", return_value=(True, None)
        ),
    ):
        kernel = init_nvfp4_linear_kernel()
    assert type(kernel) is expected
