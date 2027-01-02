# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test batch-invariant mean against torch.mean.

Covers correctness and batch invariance (a row's result does not change with the
other rows in the batch).
"""

import pytest
import torch
from utils import skip_unsupported

from vllm.model_executor.determinism.batch_invariant import mean_batch_invariant
from vllm.platforms import current_platform

DEVICE_TYPE = current_platform.device_type


@skip_unsupported
@pytest.mark.parametrize(
    "shape,dim",
    [
        ((16384, 4, 4096), 1),
        ((2048, 4, 4096), 1),
        ((256, 7, 333), 1),
        ((100, 3, 1), 1),
        ((64, 8, 512), 1),
        ((32, 5, 16), 2),
        # N > BLOCK_SIZE: the reduction loop runs more than one iteration.
        ((2, 2048, 16), 1),
        # dim=0, K = 1366 * 3072 > 64 * 65535: k-tiles overflow gridDim.y and
        # must be split over grid[1] and grid[2]. Shape from longcat_flash_ngram.
        ((2, 1366, 3072), 0),
    ],
)
def test_mean_correctness(shape, dim):
    device = torch.device(DEVICE_TYPE)

    torch.manual_seed(42)
    x = torch.rand(shape, dtype=torch.float32, device=device)

    torch.testing.assert_close(
        mean_batch_invariant(x, [dim]),
        x.mean(dim),
        rtol=1e-5,
        atol=1e-6,
        msg=f"mean mismatch for shape {shape} dim {dim}",
    )


@skip_unsupported
@pytest.mark.parametrize("shape", [(8, 4, 200000), (2, 4, 154880), (1, 4, 1000000)])
def test_mean_wide_reduction_axis(shape):
    device = torch.device(DEVICE_TYPE)

    torch.manual_seed(42)
    x = torch.rand(shape, dtype=torch.float32, device=device)

    torch.testing.assert_close(
        mean_batch_invariant(x, [1]),
        x.mean(dim=1),
        rtol=1e-5,
        atol=1e-6,
        msg=f"mean mismatch for shape {shape}",
    )


@skip_unsupported
def test_mean_batch_invariance():
    """A row's mean must not depend on how many other rows are in the batch."""
    device = torch.device(DEVICE_TYPE)

    torch.manual_seed(42)
    rows = 4096
    x = torch.rand((rows, 4, 4096), dtype=torch.float32, device=device)

    batched = mean_batch_invariant(x, [1])
    for row in (0, 1, rows // 2, rows - 1):
        single = mean_batch_invariant(x[row : row + 1], [1])
        assert torch.equal(batched[row], single[0]), (
            f"row {row} is not bitwise identical in a batch of {rows}"
        )


@skip_unsupported
def test_mean_dim0_batch_invariance():
    """A column's mean over dim=0 must not depend on the batch width K."""
    device = torch.device(DEVICE_TYPE)

    torch.manual_seed(42)
    rows = 2048
    cols_big = 128
    x = torch.rand((rows, cols_big), dtype=torch.float32, device=device)

    batched = mean_batch_invariant(x, [0])
    for cols in (1, 2, 8, 16, 32, 64):
        single = mean_batch_invariant(x[:, :cols], [0])
        assert torch.equal(batched[:cols], single), (
            f"column mean changed when K went from {cols} to {cols_big}"
        )


@skip_unsupported
@pytest.mark.parametrize("transpose", [(0, 1), (0, 2), (1, 2)])
def test_mean_non_contiguous_input(transpose):
    device = torch.device(DEVICE_TYPE)

    torch.manual_seed(42)
    x = torch.rand((16, 128, 64), dtype=torch.float32, device=device).transpose(
        *transpose
    )

    assert not x.is_contiguous()
    torch.testing.assert_close(
        mean_batch_invariant(x, [1]),
        x.mean(dim=1),
        rtol=1e-5,
        atol=1e-6,
        msg=f"mean mismatch for transposed input {transpose}",
    )


@skip_unsupported
def test_mean_keepdim_and_reduce_all():
    device = torch.device(DEVICE_TYPE)

    torch.manual_seed(42)
    x = torch.rand((128, 4, 64), dtype=torch.float32, device=device)

    torch.testing.assert_close(
        mean_batch_invariant(x, [1], keepdim=True),
        x.mean(dim=1, keepdim=True),
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        mean_batch_invariant(x, []),
        x.mean(),
        rtol=1e-5,
        atol=1e-6,
    )


@skip_unsupported
@pytest.mark.parametrize(
    "shape,dim",
    [
        ((0, 4, 8), 1),
        ((3, 4, 0), 1),
        ((5, 4, 0), 0),
        ((0, 0, 0), 1),
        ((3, 0, 8), 1),
        ((1, 0, 1), 0),
    ],
)
def test_mean_degenerate_shapes(shape, dim):
    """Empty and zero-width shapes match torch instead of raising."""
    device = torch.device(DEVICE_TYPE)

    x = torch.randn(shape, device=device)
    mean = mean_batch_invariant(x, [dim])
    ref = x.mean(dim)

    assert mean.shape == ref.shape, f"shape {mean.shape} != {ref.shape} for {shape}"
    assert torch.equal(mean.nan_to_num(), ref.nan_to_num()), (
        f"values differ for {shape}"
    )
    assert torch.equal(mean.isnan(), ref.isnan()), f"NaN pattern differs for {shape}"
