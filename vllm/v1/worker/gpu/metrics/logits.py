# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm.triton_utils import tl, triton
from vllm.triton_utils import tldevice as libdevice


@triton.jit
def _num_nans_kernel(
    logits_ptr,
    logits_stride,
    cu_num_logits_ptr,
    num_nans_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    block = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < vocab_size
    start = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end = tl.load(cu_num_logits_ptr + req_idx + 1)
    num_nans = 0
    for row in range(start, end):
        logits = tl.load(logits_ptr + row * logits_stride + block, mask=mask, other=0)
        logits = logits.to(tl.float32)
        is_nan = libdevice.isnan(logits).to(tl.int1)
        num_nans += tl.sum(is_nan).to(tl.int32)
    # Vocab chunks of a request accumulate into its zero-initialized slot.
    tl.atomic_add(num_nans_ptr + req_idx, num_nans)


def get_num_nans(logits: torch.Tensor, cu_num_logits: torch.Tensor) -> torch.Tensor:
    """Count NaNs per request, where request j owns logits rows
    `cu_num_logits[j]` to `cu_num_logits[j + 1]` (exclusive)."""
    num_reqs = cu_num_logits.shape[0] - 1
    vocab_size = logits.shape[1]
    BLOCK_SIZE = 2048
    num_nans = torch.zeros(num_reqs, dtype=torch.int32, device=logits.device)
    _num_nans_kernel[(num_reqs, triton.cdiv(vocab_size, BLOCK_SIZE))](
        logits,
        logits.stride(0),
        cu_num_logits,
        num_nans,
        vocab_size,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return num_nans
