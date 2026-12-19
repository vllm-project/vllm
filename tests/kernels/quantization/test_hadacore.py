# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import pytest
import torch
from compressed_tensors.transform import deterministic_hadamard_matrix

from vllm import _custom_ops as ops
from vllm.platforms import current_platform

if current_platform.is_rocm():
    pytest.skip(
        "These tests require hadacore_transform, not supported on ROCm.",
        allow_module_level=True,
    )


@pytest.mark.parametrize("batch_size", [1, 32])
@pytest.mark.parametrize("hidden_dim", [2**n for n in range(10)])
def test_hadacore(batch_size, hidden_dim, dtype=torch.bfloat16, device="cuda"):
    x = torch.eye(hidden_dim, dtype=dtype, device=device)
    hadamard = deterministic_hadamard_matrix(
        hidden_dim, dtype=torch.float64, device="cuda"
    ) / math.sqrt(hidden_dim)

    y = ops.hadacore_transform(x.clone())
    y_true = (x.to(hadamard.dtype) @ hadamard.T).to(y.dtype)
    assert torch.allclose(y, y_true)

    y = ops.hadacore_transform(y)
    assert torch.allclose(y, x)


@pytest.mark.parametrize(
    "num_rows",
    [1, 17, 53, 65, 165, 173, 257, 513, 1025, 1041, 1537, 2049, 4097, 8193],
)
@pytest.mark.parametrize("hidden_dim", [64, 128, 256])
def test_hadacore_odd_row_counts(
    num_rows, hidden_dim, dtype=torch.bfloat16, device="cuda"
):
    """Verify hadacore_transform handles odd row counts without corruption (#63514)."""
    torch.manual_seed(num_rows)
    x = torch.randn(num_rows, hidden_dim, dtype=dtype, device=device)
    hadamard = deterministic_hadamard_matrix(
        hidden_dim, dtype=torch.float64, device=device
    ) / math.sqrt(hidden_dim)

    y = ops.hadacore_transform(x.clone(), inplace=True)
    y_true = (x.to(hadamard.dtype) @ hadamard.T).to(y.dtype)
    torch.testing.assert_close(y, y_true, atol=0.05, rtol=0.02)


@pytest.mark.parametrize("num_rows", [8])
@pytest.mark.parametrize("hidden_dim", [128])
def test_hadacore_cp_async_warp_sync(
    num_rows, hidden_dim, dtype=torch.bfloat16, device="cuda"
):
    """Verify the cp.async cross-lane gather path gives correct results (#70570).

    The 8 rows x 128 bf16 config exercises the
    hadamard_transform_kernel<2, 1, 7, 24, false, bf16> instantiation. The
    race fixed in #70570 is latent (correct on current hardware), so this
    test guards the gather path rather than reproducing a failure.
    """
    torch.manual_seed(0)
    x = torch.randn(num_rows, hidden_dim, dtype=dtype, device=device)
    hadamard = deterministic_hadamard_matrix(
        hidden_dim, dtype=torch.float64, device=device
    ) / math.sqrt(hidden_dim)

    y = ops.hadacore_transform(x.clone(), inplace=True)
    y_true = (x.to(hadamard.dtype) @ hadamard.T).to(y.dtype)
    torch.testing.assert_close(y, y_true, atol=0.05, rtol=0.02)
