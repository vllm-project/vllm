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


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("outer_shape", "hidden_dim", "pad_cols"),
    [
        ((5,), 4, 8),
        ((5,), 64, 16),
        ((5,), 64, 3),
        ((2, 3), 512, 16),
        ((3,), 4096, 16),
    ],
)
def test_hadacore_strided_views(
    dtype: torch.dtype,
    outer_shape: tuple[int, ...],
    hidden_dim: int,
    pad_cols: int,
) -> None:
    """Regression test for https://github.com/vllm-project/vllm/issues/70383."""
    torch.manual_seed(0)
    canary = -777.0
    full = torch.full(
        (*outer_shape, hidden_dim + pad_cols), canary, dtype=dtype, device="cuda"
    )
    full[..., :hidden_dim] = torch.randn(
        (*outer_shape, hidden_dim), dtype=dtype, device="cuda"
    )
    full_orig = full.clone()

    x_view = full[..., :hidden_dim]
    expected = ops.hadacore_transform(x_view.contiguous(), inplace=False)

    y_out = ops.hadacore_transform(x_view, inplace=False)
    assert torch.equal(y_out, expected)
    assert torch.equal(full, full_orig)

    y_inplace = ops.hadacore_transform(x_view, inplace=True)
    assert y_inplace.data_ptr() == x_view.data_ptr()
    assert torch.equal(x_view, expected)
    assert torch.all(full[..., hidden_dim:] == canary)


def test_hadacore_empty_and_edge_cases() -> None:
    """Verify empty batches, had_size=1, and odd-row inplace mutation (#70383)."""
    torch.manual_seed(0)
    for inplace in (False, True):
        empty = torch.empty((0, 64), dtype=torch.bfloat16, device="cuda")
        out_empty = ops.hadacore_transform(empty, inplace=inplace)
        assert out_empty.shape == (0, 64)

        empty_3d = torch.empty((2, 0, 128), dtype=torch.float16, device="cuda")
        out_empty_3d = ops.hadacore_transform(empty_3d, inplace=inplace)
        assert out_empty_3d.shape == (2, 0, 128)

    x1 = torch.randn((5, 1), dtype=torch.bfloat16, device="cuda")
    x1_orig = x1.clone()
    y1 = ops.hadacore_transform(x1, inplace=False)
    assert torch.equal(y1, x1_orig)
    assert torch.equal(x1, x1_orig)

    x_odd = torch.randn((17, 64), dtype=torch.bfloat16, device="cuda")
    expected_odd = ops.hadacore_transform(x_odd.clone(), inplace=False)
    y_odd = ops.hadacore_transform(x_odd, inplace=True)
    assert y_odd.data_ptr() == x_odd.data_ptr()
    assert torch.equal(x_odd, expected_odd)
