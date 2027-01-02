# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test batch-invariant mean and softmax Triton kernels at int64 pointer offsets."""

import math

import pytest
import torch

from vllm.model_executor.determinism.batch_invariant import (
    log_softmax,
    mean_dim,
    softmax,
)
from vllm.platforms import current_platform


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="batch-invariant Triton mean/softmax kernels require CUDA or ROCm",
)
@torch.inference_mode()
def test_mean_dim_int64_pointer_offsets() -> None:
    """Contiguous and strided reductions crossing INT32_MAX must not wrap."""
    free_bytes, _ = torch.accelerator.get_memory_info()
    if free_bytes < 6 * 1024**3:
        pytest.skip("requires at least 6 GiB free GPU memory")

    # Contiguous (M - 1) * N == 2^31 overflows m_idx * input_stride0.
    M, N = 524289, 4096
    x = torch.ones((M, N), dtype=torch.bfloat16, device="cuda")
    x[-1] = 3.0
    out = mean_dim(x, dim=1)
    torch.accelerator.synchronize()
    torch.testing.assert_close(
        out[0], torch.tensor(1.0, dtype=torch.bfloat16, device="cuda")
    )
    torch.testing.assert_close(
        out[-2], torch.tensor(1.0, dtype=torch.bfloat16, device="cuda")
    )
    torch.testing.assert_close(
        out[-1], torch.tensor(3.0, dtype=torch.bfloat16, device="cuda")
    )
    del x, out
    torch.accelerator.empty_cache()

    # Transposed view with stride (1, 32769): 65535 * 32769 > INT32_MAX
    # overflows n_offsets * input_stride1.
    base = torch.ones((65536, 32769), dtype=torch.bfloat16, device="cuda")
    base[:, 1] = 2.0
    x_t = base.T[:2]  # shape (2, 65536), stride (1, 32769)
    out_t = mean_dim(x_t, dim=1)
    torch.accelerator.synchronize()
    torch.testing.assert_close(
        out_t[0], torch.tensor(1.0, dtype=torch.bfloat16, device="cuda")
    )
    torch.testing.assert_close(
        out_t[1], torch.tensor(2.0, dtype=torch.bfloat16, device="cuda")
    )


@pytest.mark.parametrize("use_log", [True, False])
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="batch-invariant Triton mean/softmax kernels require CUDA or ROCm",
)
@torch.inference_mode()
def test_softmax_strided_int64_col_offsets(use_log: bool) -> None:
    """Transposed softmax/log_softmax crossing INT32_MAX must not wrap."""
    free_bytes, _ = torch.accelerator.get_memory_info()
    if free_bytes < 6 * 1024**3:
        pytest.skip("requires at least 6 GiB free GPU memory")

    # Transposed view (2, 65536) with input_col_stride=32769:
    # 65535 * 32769 = 2,147,516,415 > INT32_MAX.
    n_cols = 65536
    base = torch.zeros((n_cols, 32769), dtype=torch.bfloat16, device="cuda")
    x_t = base.T[:2]
    fn = log_softmax if use_log else softmax
    out = fn(x_t, dim=-1)
    torch.accelerator.synchronize()

    expected_val = -math.log(n_cols) if use_log else 1.0 / n_cols
    expected = torch.full((2,), expected_val, dtype=torch.bfloat16, device="cuda")
    torch.testing.assert_close(out[:, 0], expected, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out[:, -1], expected, atol=1e-2, rtol=1e-2)
