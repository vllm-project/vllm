# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test batch-invariant softmax and log_softmax Triton kernels."""

import pytest
import torch
from utils import skip_unsupported

from vllm.model_executor.determinism.batch_invariant import (
    log_softmax,
    softmax,
)
from vllm.platforms import current_platform

DEVICE_TYPE = current_platform.device_type


@skip_unsupported
@pytest.mark.parametrize("n_cols", [1, 7, 128, 256, 1024, 4096, 8192, 16384, 50257])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("log", [False, True])
def test_softmax_matches_torch_and_is_batch_invariant(
    n_cols: int, dtype: torch.dtype, log: bool
):
    device = torch.device(DEVICE_TYPE)
    torch.manual_seed(0)
    x = torch.randn(17, n_cols, dtype=dtype, device=device) * 4
    fn = log_softmax if log else softmax
    ref_fn = torch.log_softmax if log else torch.softmax

    out_full = fn(x, dim=-1)
    out_single = fn(x[9:10], dim=-1)
    ref = ref_fn(x.float(), dim=-1).to(dtype)

    assert out_full.dtype == dtype and out_full.shape == x.shape
    rtol, atol = (1e-2, 1e-2) if dtype == torch.bfloat16 else (1e-3, 1e-3)
    torch.testing.assert_close(out_full, ref, rtol=rtol, atol=atol)
    assert torch.equal(out_single[0], out_full[9])


@skip_unsupported
@pytest.mark.parametrize("n_cols", [256, 1024, 16384, 50257])
def test_softmax_online_special_values(n_cols: int):
    device = torch.device(DEVICE_TYPE)
    torch.manual_seed(0)
    x = torch.randn(6, n_cols, dtype=torch.float32, device=device)
    # Row 0: partial -inf mask
    x[0, ::2] = float("-inf")
    # Row 1: all -inf
    x[1, :] = float("-inf")
    # Row 2: +inf entry
    x[2, n_cols - 1] = float("inf")
    # Row 3: NaN entry
    x[3, n_cols // 3] = float("nan")
    # Row 4: large magnitude shift
    x[4, :] += 1e4
    # Row 5: single finite entry
    x[5, :] = float("-inf")
    x[5, n_cols - 1] = 3.0

    out = softmax(x, dim=-1)
    ref = torch.softmax(x, dim=-1)
    torch.testing.assert_close(out[[0, 4, 5]], ref[[0, 4, 5]], rtol=1e-5, atol=1e-5)
    for idx in (1, 2, 3):
        assert torch.isnan(out[idx]).all(), f"row {idx} expected all NaN"


@skip_unsupported
@pytest.mark.parametrize("width", [512, 1023, 1024, 1025])
def test_softmax_masked_short_and_boundary_rows(width: int):
    """Check masked router scores with negative shifts across the 1024 boundary."""
    x = torch.randn(
        17, width, dtype=torch.float32, generator=torch.Generator().manual_seed(0)
    )
    x[3, ::2] = -torch.inf
    x[3, 1::2] -= 1000.0
    ref = x.double().softmax(dim=-1).float()
    x_dev = x.to(DEVICE_TYPE)
    out = softmax(x_dev, dim=-1)
    torch.testing.assert_close(out.cpu(), ref, atol=1e-6, rtol=4e-6)
    assert torch.equal(out[3:4], softmax(x_dev[3:4], dim=-1))


@skip_unsupported
def test_softmax_strided_and_empty():
    device = torch.device(DEVICE_TYPE)
    torch.manual_seed(0)
    base = torch.randn(8, 20000, dtype=torch.float32, device=device)
    x = base[:, ::2]
    assert x.stride(1) == 2
    torch.testing.assert_close(
        softmax(x, dim=-1), torch.softmax(x, dim=-1), rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
        log_softmax(x, dim=-1), torch.log_softmax(x, dim=-1), rtol=1e-5, atol=1e-5
    )
    for shape in ((0, 128), (4, 0)):
        empty = torch.empty(shape, dtype=torch.bfloat16, device=device)
        assert softmax(empty, dim=-1).shape == shape
        assert log_softmax(empty, dim=-1).shape == shape
