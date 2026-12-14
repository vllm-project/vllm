# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Collect TP4 BF16 contributions once, with the same two rounding points as the actor."""

import torch
import torch.distributed as dist
from vllm.triton_utils import tl, triton


@triton.jit
def _sum_four(buf, out, size, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < size
    a = tl.load(buf + i, mask, other=0).to(tl.float32)
    b = tl.load(buf + size + i, mask, other=0).to(tl.float32)
    c = tl.load(buf + 2 * size + i, mask, other=0).to(tl.float32)
    d = tl.load(buf + 3 * size + i, mask, other=0).to(tl.float32)
    ac = (a + c).to(tl.bfloat16).to(tl.float32)
    bd = (b + d).to(tl.bfloat16).to(tl.float32)
    tl.store(out + i, (ac + bd).to(tl.bfloat16), mask)


def gather_pairwise(x, group):
    rows, width = x.shape
    gathered = torch.empty((4 * rows, width), dtype=x.dtype, device=x.device)
    out = torch.empty((rows, width), dtype=x.dtype, device=x.device)
    dist.all_gather_into_tensor(gathered, x.contiguous(), group=group)
    _sum_four[(triton.cdiv(x.numel(), 2048),)](gathered, out, x.numel(), 2048)
    return out
