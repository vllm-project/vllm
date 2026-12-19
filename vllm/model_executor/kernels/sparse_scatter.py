# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device kernels for sparse checkpoint writes."""

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton

_BLOCK_SIZE = 256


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


def scatter_full_box(
    dst: torch.Tensor,
    indices: torch.Tensor,
    values: torch.Tensor,
    storage_offset: int,
) -> bool:
    """Scatter a full-box patch into a contiguous storage view.

    Returns whether the Triton path was launched. Unsupported devices keep the
    caller's PyTorch fallback.
    """
    if not HAS_TRITON or indices.device.type != "cuda":
        return False
    if not dst.is_cuda or not dst.is_contiguous():
        return False
    if not indices.is_cuda or not values.is_cuda:
        return False
    if not indices.numel():
        return True

    _scatter_full_box_kernel[(triton.cdiv(indices.numel(), _BLOCK_SIZE),)](
        dst,
        values,
        indices,
        indices.numel(),
        storage_offset,
        BLOCK_SIZE=_BLOCK_SIZE,
    )
    return True
