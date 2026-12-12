# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The target logits' softcap in one pass: `LogitsProcessor(soft_cap=...)`
runs it as three torch kernels (divide, tanh, multiply), each reading and
writing every logit."""

import numpy as np
import torch

from vllm.triton_utils import tl, tldevice, triton


@triton.jit
def _softcap_kernel(X, stride_x, N, inv_softcap, softcap, BLOCK: tl.constexpr):
    row = tl.program_id(1).to(tl.int64)
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    ptr = X + row * stride_x + cols
    x = tl.load(ptr, mask, other=0)
    # torch's ops: its division by a scalar multiplies by the fp32
    # reciprocal (bitwise the same); its tanh and libdevice's differ by one
    # ulp on about 5% of fp32 inputs, both within 1.6 ulps of fp64.
    x = x * inv_softcap
    x = tldevice.tanh(x)
    x = x * softcap
    tl.store(ptr, x, mask)


def softcap_(logits: torch.Tensor, softcap: float) -> torch.Tensor:
    """In place: `logits = tanh(logits / softcap) * softcap` on fp32 logits,
    as `LogitsProcessor`'s three torch ops in one pass."""
    assert logits.dim() == 2 and logits.stride(1) == 1
    assert logits.dtype == torch.float32
    rows, n = logits.shape
    if rows:
        # gfx942, 324 x 201,024: 189 us at 8,192 x 4 warps, 225-292 us at
        # 1,024-4,096 (the torch ops: 344 us).
        block = 8192
        _softcap_kernel[(triton.cdiv(n, block), rows)](
            logits,
            logits.stride(0),
            n,
            float(np.float32(1.0) / np.float32(softcap)),
            softcap,
            BLOCK=block,
            num_warps=4,
        )
    return logits
