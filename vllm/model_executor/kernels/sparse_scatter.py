# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device kernels for sparse checkpoint writes."""

import os

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton

_BLOCK_SIZE = 256
_DISABLE_FUSED_SCATTER = os.getenv("VLLM_DISABLE_FUSED_SPARSE_SCATTER") == "1"


@triton.jit(do_not_specialize=["num_elements", "storage_offset"])
def _scatter_full_box_kernel(
    dst,
    values,
    indices,
    num_elements,
    storage_offset,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    index = tl.load(indices + offsets, mask=mask, other=0).to(tl.int64)
    value = tl.load(values + offsets, mask=mask)
    tl.store(dst + storage_offset + index, value, mask=mask)


@triton.jit(do_not_specialize=["num_elements"])
def _scatter_full_box_offsets_kernel(
    dst,
    values,
    indices,
    storage_offsets,
    num_elements,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    index = tl.load(indices + offsets, mask=mask, other=0).to(tl.int64)
    storage_offset = tl.load(storage_offsets + offsets, mask=mask, other=0).to(tl.int64)
    value = tl.load(values + offsets, mask=mask)
    tl.store(dst + storage_offset + index, value, mask=mask)


@triton.jit(do_not_specialize=["num_elements"])
def _scatter_partial_box_1d_kernel(
    dst,
    values,
    indices,
    num_elements,
    storage_offset,
    box_start,
    box_stop,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    index = tl.load(indices + offsets, mask=mask, other=0).to(tl.int64)
    inside = mask & (index >= box_start) & (index < box_stop)
    value = tl.load(values + offsets, mask=inside)
    tl.store(dst + storage_offset + index - box_start, value, mask=inside)


@triton.jit(do_not_specialize=["num_elements"])
def _scatter_partial_box_1d_offsets_kernel(
    dst,
    values,
    indices,
    storage_offsets,
    num_elements,
    box_start,
    box_stop,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    index = tl.load(indices + offsets, mask=mask, other=0).to(tl.int64)
    inside = mask & (index >= box_start) & (index < box_stop)
    storage_offset = tl.load(storage_offsets + offsets, mask=inside, other=0).to(
        tl.int64
    )
    value = tl.load(values + offsets, mask=inside)
    tl.store(dst + storage_offset + index - box_start, value, mask=inside)


@triton.jit(do_not_specialize=["num_elements", "shape0", "shape1"])
def _scatter_partial_box_2d_kernel(
    dst,
    values,
    indices,
    num_elements,
    storage_offset,
    shape0,
    shape1,
    box0_start,
    box0_stop,
    box1_start,
    box1_stop,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    index = tl.load(indices + offsets, mask=mask, other=0).to(tl.int64)
    row = index // shape1
    col = index % shape1
    inside = mask & (row >= box0_start) & (row < box0_stop)
    inside = inside & (col >= box1_start) & (col < box1_stop)
    local_index = (row - box0_start) * (box1_stop - box1_start) + (col - box1_start)
    value = tl.load(values + offsets, mask=inside)
    tl.store(dst + storage_offset + local_index, value, mask=inside)


@triton.jit(do_not_specialize=["num_elements", "shape0", "shape1"])
def _scatter_partial_box_2d_offsets_kernel(
    dst,
    values,
    indices,
    storage_offsets,
    num_elements,
    shape0,
    shape1,
    box0_start,
    box0_stop,
    box1_start,
    box1_stop,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    index = tl.load(indices + offsets, mask=mask, other=0).to(tl.int64)
    row = index // shape1
    col = index % shape1
    inside = mask & (row >= box0_start) & (row < box0_stop)
    inside = inside & (col >= box1_start) & (col < box1_stop)
    local_index = (row - box0_start) * (box1_stop - box1_start) + (col - box1_start)
    storage_offset = tl.load(storage_offsets + offsets, mask=mask, other=0).to(tl.int64)
    value = tl.load(values + offsets, mask=inside)
    tl.store(dst + storage_offset + local_index, value, mask=inside)


def scatter_full_box(
    dst: torch.Tensor,
    indices: torch.Tensor,
    values: torch.Tensor,
    storage_offset: int | torch.Tensor,
) -> bool:
    """Scatter full-box patches into a contiguous storage view.

    Returns whether the Triton path was launched. Unsupported devices keep the
    caller's PyTorch fallback.
    """
    if _DISABLE_FUSED_SCATTER or not HAS_TRITON or indices.device.type != "cuda":
        return False
    if not dst.is_cuda or not dst.is_contiguous():
        return False
    if not indices.is_cuda or not values.is_cuda:
        return False
    if isinstance(storage_offset, torch.Tensor) and (
        not storage_offset.is_cuda
        or storage_offset.ndim != 1
        or storage_offset.numel() != indices.numel()
        or not storage_offset.is_contiguous()
    ):
        return False
    if not indices.numel():
        return True

    grid = (triton.cdiv(indices.numel(), _BLOCK_SIZE),)
    if isinstance(storage_offset, torch.Tensor):
        _scatter_full_box_offsets_kernel[grid](
            dst,
            values,
            indices,
            storage_offset,
            indices.numel(),
            BLOCK_SIZE=_BLOCK_SIZE,
        )
    else:
        _scatter_full_box_kernel[grid](
            dst,
            values,
            indices,
            indices.numel(),
            storage_offset,
            BLOCK_SIZE=_BLOCK_SIZE,
        )
    return True


def scatter_partial_box_1d(
    dst: torch.Tensor,
    indices: torch.Tensor,
    values: torch.Tensor,
    storage_offset: int | torch.Tensor,
    box: tuple[int, int],
) -> bool:
    """Scatter a 1D partial box into contiguous storage."""
    if _DISABLE_FUSED_SCATTER or not HAS_TRITON or indices.device.type != "cuda":
        return False
    if not dst.is_cuda or not dst.is_contiguous():
        return False
    if not indices.is_cuda or not values.is_cuda:
        return False
    if isinstance(storage_offset, torch.Tensor) and (
        not storage_offset.is_cuda
        or storage_offset.ndim != 1
        or storage_offset.numel() != indices.numel()
        or not storage_offset.is_contiguous()
    ):
        return False
    if not indices.numel():
        return True

    grid = (triton.cdiv(indices.numel(), _BLOCK_SIZE),)
    if isinstance(storage_offset, torch.Tensor):
        _scatter_partial_box_1d_offsets_kernel[grid](
            dst,
            values,
            indices,
            storage_offset,
            indices.numel(),
            box[0],
            box[1],
            BLOCK_SIZE=_BLOCK_SIZE,
        )
    else:
        _scatter_partial_box_1d_kernel[grid](
            dst,
            values,
            indices,
            indices.numel(),
            storage_offset,
            box[0],
            box[1],
            BLOCK_SIZE=_BLOCK_SIZE,
        )
    return True


def scatter_partial_box_2d(
    dst: torch.Tensor,
    indices: torch.Tensor,
    values: torch.Tensor,
    storage_offset: int | torch.Tensor,
    shape: tuple[int, int],
    box: tuple[tuple[int, int], tuple[int, int]],
) -> bool:
    """Scatter a 2D partial box into contiguous storage."""
    if _DISABLE_FUSED_SCATTER or not HAS_TRITON or indices.device.type != "cuda":
        return False
    if not dst.is_cuda or not dst.is_contiguous():
        return False
    if not indices.is_cuda or not values.is_cuda:
        return False
    if isinstance(storage_offset, torch.Tensor) and (
        not storage_offset.is_cuda
        or storage_offset.ndim != 1
        or storage_offset.numel() != indices.numel()
        or not storage_offset.is_contiguous()
    ):
        return False
    if not indices.numel():
        return True

    (box0_start, box0_stop), (box1_start, box1_stop) = box
    grid = (triton.cdiv(indices.numel(), _BLOCK_SIZE),)
    args = (
        dst,
        values,
        indices,
        indices.numel(),
        shape[0],
        shape[1],
        box0_start,
        box0_stop,
        box1_start,
        box1_stop,
    )
    if isinstance(storage_offset, torch.Tensor):
        _scatter_partial_box_2d_offsets_kernel[grid](
            dst,
            values,
            indices,
            storage_offset,
            *args[3:],
            BLOCK_SIZE=_BLOCK_SIZE,
        )
    else:
        _scatter_partial_box_2d_kernel[grid](
            *args[:4],
            storage_offset,
            *args[4:],
            BLOCK_SIZE=_BLOCK_SIZE,
        )
    return True
