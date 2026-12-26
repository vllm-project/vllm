# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Copy Kimi's final hidden state and five draft taps in a single launch."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _copy_six(x0, x1, x2, x3, x4, x5, y0, y1, y2, y3, y4, y5, BLOCK: tl.constexpr):
    i = tl.program_id(1)
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if i == 0:
        x = x0
        y = y0
    elif i == 1:
        x = x1
        y = y1
    elif i == 2:
        x = x2
        y = y2
    elif i == 3:
        x = x3
        y = y3
    elif i == 4:
        x = x4
        y = y4
    else:
        x = x5
        y = y5
    tl.store(y + offset, tl.load(x + offset))


def copy_k31_outputs(
    rows: int,
    hidden: torch.Tensor,
    taps: list[torch.Tensor],
    output: torch.Tensor,
    buffers: list[torch.Tensor],
) -> bool:
    """The graph manager owns six separate persistent output allocations."""
    if rows not in range(6, 55, 6) or len(taps) != 5 or len(buffers) != 5:
        return False
    sources = (hidden, *taps)
    destinations = (output, *buffers)
    if not hidden.is_cuda or any(t.shape != (rows, 7168) for t in sources):
        return False
    if any(
        t.ndim != 2 or t.shape[0] < rows or t.shape[1] != 7168 for t in destinations
    ):
        return False
    tensors = sources + destinations
    if any(
        t.dtype != torch.bfloat16
        or t.device != hidden.device
        or not t.is_contiguous()
        or t.is_neg()
        for t in tensors
    ):
        return False
    # Preserve every BF16 bit, including NaN payloads. All supported rows
    # contain a whole number of blocks and the unused buffer tail stays intact.
    _copy_six[rows * 7, 6](*(t.view(torch.int16) for t in tensors), 1024, num_warps=4)
    return True
