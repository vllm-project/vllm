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
    start_row = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_row = tl.load(cu_num_logits_ptr + req_idx + 1)
    num_nans = 0
    for row in range(start_row, end_row):
        for i in range(0, vocab_size, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block < vocab_size
            logits = tl.load(
                logits_ptr + row * logits_stride + block, mask=mask, other=0
            )
            logits = logits.to(tl.float32)
            is_nan = libdevice.isnan(logits).to(tl.int1)
            num_nans += tl.sum(is_nan).to(tl.int32)
    tl.store(num_nans_ptr + req_idx, num_nans)


def get_num_nans(logits: torch.Tensor, cu_num_logits: torch.Tensor) -> torch.Tensor:
    """NaN count per request, summed over the request's logits rows."""
    vocab_size = logits.shape[1]
    num_reqs = cu_num_logits.shape[0] - 1
    BLOCK_SIZE = 8192
    num_nans = torch.empty(num_reqs, dtype=torch.int32, device=logits.device)
    _num_nans_kernel[(num_reqs,)](
        logits,
        logits.stride(0),
        cu_num_logits,
        num_nans,
        vocab_size,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return num_nans
