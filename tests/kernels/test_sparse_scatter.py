# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.kernels.sparse_scatter import (
    scatter_partial_box_1d,
    scatter_partial_box_2d,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="CUDA is required"
)


def _expected_partial_box(
    indices: torch.Tensor,
    values: torch.Tensor,
    storage_offsets: int | torch.Tensor,
    shape: tuple[int, int],
    box: tuple[tuple[int, int], tuple[int, int]],
    size: int,
) -> torch.Tensor:
    expected = torch.zeros(size, device=values.device, dtype=values.dtype)
    for i, index in enumerate(indices.cpu().tolist()):
        row, col = divmod(index, shape[1])
        if box[0][0] <= row < box[0][1] and box[1][0] <= col < box[1][1]:
            local = (row - box[0][0]) * (box[1][1] - box[1][0])
            local += col - box[1][0]
            offset = (
                storage_offsets
                if isinstance(storage_offsets, int)
                else storage_offsets[i].item()
            )
            expected[offset + local] = values[i]
    return expected


def test_scatter_partial_box_2d_single_offset() -> None:
    """Fused partial-box writes filter indices and remap local coordinates."""
    shape = (4, 8)
    box = ((1, 3), (2, 6))
    indices = torch.tensor([0, 10, 13, 21, 23, 31], device="cuda", dtype=torch.int32)
    values = torch.arange(indices.numel(), device="cuda", dtype=torch.float32)
    dst = torch.zeros(128, device="cuda", dtype=torch.float32)
    expected = _expected_partial_box(indices, values, 3, shape, box, dst.numel())

    assert scatter_partial_box_2d(dst, indices, values, 3, shape, box)
    torch.accelerator.synchronize()
    torch.testing.assert_close(dst, expected, rtol=0, atol=0)


def test_scatter_partial_box_1d_single_offset() -> None:
    """Fused 1D partial-box writes filter and remap indices."""
    indices = torch.tensor([0, 3, 7, 10, 15], device="cuda", dtype=torch.int32)
    values = torch.arange(indices.numel(), device="cuda", dtype=torch.float32)
    dst = torch.zeros(32, device="cuda", dtype=torch.float32)
    expected = torch.zeros_like(dst)
    expected[2] = values[1]
    expected[6] = values[2]

    assert scatter_partial_box_1d(dst, indices, values, 2, (3, 8))
    torch.accelerator.synchronize()
    torch.testing.assert_close(dst, expected, rtol=0, atol=0)


def test_scatter_partial_box_1d_multiple_offsets() -> None:
    """Fused 1D partial-box writes support multiple destinations."""
    indices = torch.tensor([2, 4, 7, 10], device="cuda", dtype=torch.int32)
    values = torch.arange(indices.numel(), device="cuda", dtype=torch.bfloat16)
    storage_offsets = torch.tensor([0, 16, 0, 16], device="cuda", dtype=torch.int64)
    dst = torch.zeros(32, device="cuda", dtype=torch.bfloat16)
    expected = torch.zeros_like(dst)
    expected[0] = values[0]
    expected[18] = values[1]
    expected[5] = values[2]

    assert scatter_partial_box_1d(dst, indices, values, storage_offsets, (2, 8))
    torch.accelerator.synchronize()
    torch.testing.assert_close(dst, expected, rtol=0, atol=0)


def test_scatter_partial_box_2d_multiple_offsets() -> None:
    """Fused partial-box writes support multiple write destinations."""
    shape = (4, 8)
    box = ((1, 3), (2, 6))
    indices = torch.tensor([0, 10, 13, 21, 23, 31], device="cuda", dtype=torch.int32)
    values = torch.arange(indices.numel(), device="cuda", dtype=torch.float32)
    storage_offsets = torch.tensor(
        [0, 32, 0, 32, 0, 32], device="cuda", dtype=torch.int64
    )
    dst = torch.zeros(128, device="cuda", dtype=torch.float32)
    expected = _expected_partial_box(
        indices, values, storage_offsets, shape, box, dst.numel()
    )

    assert scatter_partial_box_2d(dst, indices, values, storage_offsets, shape, box)
    torch.accelerator.synchronize()
    torch.testing.assert_close(dst, expected, rtol=0, atol=0)


def test_scatter_partial_box_rejects_non_contiguous_destination() -> None:
    """Unsupported layouts retain the caller's PyTorch fallback path."""
    shape = (4, 8)
    box = ((1, 3), (2, 6))
    indices = torch.tensor([10, 13], device="cuda", dtype=torch.int32)
    values = torch.ones(2, device="cuda", dtype=torch.float32)
    dst = torch.zeros((16, 8), device="cuda", dtype=torch.float32).t()

    assert not scatter_partial_box_2d(dst, indices, values, 0, shape, box)


def test_scatter_partial_box_2d_rejects_offset_tensor_view() -> None:
    """Non-contiguous offset views retain the caller's fallback path."""
    shape = (5, 9)
    box = ((2, 4), (3, 7))
    indices = torch.tensor(
        [0, 21, 23, 30, 34, 38, 44], device="cuda", dtype=torch.int64
    )
    values = torch.arange(indices.numel(), device="cuda", dtype=torch.bfloat16)
    storage_offsets = torch.tensor(
        [99, 4] * indices.numel(), device="cuda", dtype=torch.int64
    )[1::2]
    dst = torch.zeros(32, device="cuda", dtype=torch.bfloat16)
    assert not scatter_partial_box_2d(dst, indices, values, storage_offsets, shape, box)


def test_scatter_partial_box_2d_all_indices_outside_box() -> None:
    """A partial-box write leaves the destination unchanged when no index hits."""
    shape = (4, 8)
    box = ((1, 3), (2, 6))
    indices = torch.tensor([0, 1, 8, 15, 31], device="cuda", dtype=torch.int32)
    values = torch.full((indices.numel(),), 7, device="cuda", dtype=torch.bfloat16)
    dst = torch.full((128,), 3, device="cuda", dtype=torch.bfloat16)

    assert scatter_partial_box_2d(dst, indices, values, 0, shape, box)
    torch.accelerator.synchronize()
    torch.testing.assert_close(dst, torch.full_like(dst, 3), rtol=0, atol=0)
