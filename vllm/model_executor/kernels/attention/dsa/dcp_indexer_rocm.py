# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm DCP candidates ordered by descending FP32 score, then ascending token id."""

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import (
    dcp_local_to_global_index,
)

FP8_DTYPE = current_platform.fp8_dtype()


@triton.jit
def _pack_candidates_kernel(
    logits,
    indices,
    row_starts,
    output,
    rank,
    rows: tl.constexpr,
    k: tl.constexpr,
    width: tl.constexpr,
    logits_stride0: tl.constexpr,
    logits_stride1: tl.constexpr,
    indices_stride0: tl.constexpr,
    indices_stride1: tl.constexpr,
    starts_stride: tl.constexpr,
    world_size: tl.constexpr,
    interleave: tl.constexpr,
    has_offsets: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = offsets // k, offsets % k
    mask = row < rows
    local = tl.load(
        indices + row * indices_stride0 + col * indices_stride1,
        mask=mask,
        other=-1,
    ).to(tl.int64)
    column = local
    if has_offsets:
        column += tl.load(row_starts + row * starts_stride, mask=mask, other=0)
    valid = mask & (local >= 0) & (column >= 0) & (column < width)
    score = tl.load(
        logits + row * logits_stride0 + column * logits_stride1,
        mask=valid,
        other=float("nan"),
    )
    valid &= tl.abs(score) < float("inf")
    bits = score.to(tl.int32, bitcast=True).to(tl.int64)
    bits = tl.where((bits & 0x7FFFFFFF) == 0, 0, bits)
    ordered = tl.where(bits < 0, ~bits, bits ^ 0x80000000) - 0x80000000
    global_ids = dcp_local_to_global_index(local, rank, world_size, interleave)
    packed = (ordered << 32) | (0xFFFFFFFF - global_ids)
    tl.store(output + offsets, tl.where(valid, packed, -9223372036854775808), mask)


def pack_dcp_candidates(
    logits: torch.Tensor,
    indices: torch.Tensor,
    rank: int,
    world_size: int,
    interleave: int,
    row_starts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack each local candidate into one sortable int64 collective element."""
    assert logits.dtype == torch.float32 and indices.dtype == torch.int32
    assert 0 <= rank < world_size and interleave > 0
    invalid = torch.iinfo(torch.int64).min
    if logits.shape[1] == 0:
        return torch.full_like(indices, invalid, dtype=torch.int64)
    output = torch.empty(indices.shape, dtype=torch.int64, device=indices.device)
    if output.numel() == 0:
        return output
    _pack_candidates_kernel[(triton.cdiv(output.numel(), 256),)](
        logits,
        indices,
        row_starts if row_starts is not None else logits,
        output,
        rank,
        *indices.shape,
        logits.shape[1],
        *logits.stride(),
        *indices.stride(),
        row_starts.stride(0) if row_starts is not None else 0,
        world_size,
        interleave,
        row_starts is not None,
        BLOCK=256,
    )
    return output


@triton.jit
def _select_candidates_kernel(
    Keys,
    Output,
    Count,
    KS: tl.constexpr,
    OS: tl.constexpr,
    OCOL: tl.constexpr,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    BW: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BW)
    invalid = -9223372036854775808
    keys = tl.load(Keys + row * KS + col, col < WIDTH, other=invalid)
    # The Count-th largest key, one bit a pass from the sign bit down. Keys are
    # unique (the low word is the token id), so `keys >= threshold` keeps
    # exactly Count of them once that many are valid.
    threshold = tl.full((), invalid, tl.int64)
    if tl.sum((keys >= 0).to(tl.int32)) >= Count:
        threshold = tl.full((), 0, tl.int64)
    for i in tl.static_range(63):
        candidate = threshold + (1 << (62 - i))
        if tl.sum((keys >= candidate).to(tl.int32)) >= Count:
            threshold = candidate
    keep = (keys >= threshold) & (keys != invalid)
    keep_i = keep.to(tl.int32)
    kept = tl.sum(keep_i)
    out_col = tl.arange(0, BK)
    tl.store(
        Output + row * OS + out_col * OCOL,
        tl.full((BK,), -1, tl.int32),
        (out_col >= kept) & (out_col < K),
    )
    ids = (0xFFFFFFFF - (keys & 0xFFFFFFFF)).to(tl.int32)
    slot = tl.cumsum(keep_i, 0) - keep_i
    tl.store(Output + row * OS + slot * OCOL, ids, keep)


def select_dcp_candidates(gathered: torch.Tensor, out: torch.Tensor) -> None:
    """Select global candidates without floating-point conversion of token ids.

    The selected set follows the packed (score, token id) order, but the ids are
    written in no particular order within a row. One launch: a bitwise select
    of the k-th key, then the kept ids compacted to the row's front.
    """
    if not out.numel():
        return
    assert gathered.dtype == torch.int64 and out.dtype == torch.int32
    assert gathered.stride(1) == 1
    width = gathered.shape[1]
    count = min(out.shape[1], width)
    if count == 0:
        out.fill_(-1)
        return
    _select_candidates_kernel[(out.shape[0],)](
        gathered,
        out,
        count,
        gathered.stride(0),
        out.stride(0),
        out.stride(1),
        out.shape[1],
        width,
        triton.next_power_of_2(width),
        triton.next_power_of_2(out.shape[1]),
        num_warps=8,
    )
