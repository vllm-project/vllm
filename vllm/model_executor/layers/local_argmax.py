# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels for the vocab-parallel argmax in `LogitsProcessor.get_top_tokens`.

`pack_top` reduces each rank's vocab shard to one (value, global id) pair per
row, the caller all-gathers the pairs along dim 0, and `select_top` picks the
winner. The result equals `torch.argmax` over the full vocabulary: the first
NaN wins, otherwise the largest value, and ties go to the lowest id.
"""

import torch

from vllm.triton_utils import tl, triton

BLOCK = 4096


@triton.jit
def _pack_top_kernel(
    logits_ptr,
    out_ptr,
    n_cols,
    stride_m,
    stride_n,
    vocab_start,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    base = logits_ptr + row.to(tl.int64) * stride_m
    best_v = float("-inf")
    best_i = 0
    first_nan = n_cols
    for off in range(0, n_cols, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        vals = tl.load(
            base + cols * stride_n, mask=cols < n_cols, other=float("-inf")
        ).to(tl.float32)
        first_nan = tl.minimum(first_nan, tl.min(tl.where(vals != vals, cols, n_cols)))
        blk_v = tl.max(vals, axis=0)
        blk_i = tl.argmax(vals, axis=0) + off
        upd = blk_v > best_v
        best_v = tl.where(upd, blk_v, best_v)
        best_i = tl.where(upd, blk_i, best_i)
    has_nan = first_nan < n_cols
    tl.store(out_ptr + row * 2, tl.where(has_nan, float("nan"), best_v))
    best_i = tl.where(has_nan, first_nan, best_i)
    tl.store(out_ptr + row * 2 + 1, (best_i + vocab_start).to(tl.float32))


@triton.jit
def _select_top_kernel(
    pairs_ptr,
    out_ptr,
    tp_size,
    BLOCK_TP: tl.constexpr,
):
    row = tl.program_id(0)
    ranks = tl.arange(0, BLOCK_TP)
    pair = pairs_ptr + (ranks * tl.num_programs(0) + row) * 2
    live = ranks < tp_size
    vals = tl.load(pair, mask=live, other=float("-inf"))
    idxs = tl.load(pair + 1, mask=live, other=0.0)
    nan_rank = tl.min(tl.where(vals != vals, ranks, BLOCK_TP))
    winner = tl.where(nan_rank < BLOCK_TP, nan_rank, tl.argmax(vals, axis=0))
    tl.store(out_ptr + row, tl.sum(tl.where(ranks == winner, idxs, 0.0)).to(tl.int64))


def pack_top(logits: torch.Tensor, vocab_start: int) -> torch.Tensor:
    """Row-wise argmax of a vocab shard.

    Args:
        logits: `[num_rows, shard_size]` CUDA tensor of any float dtype and
            strides; masked entries must already be -inf.
        vocab_start: Global id of the shard's first column.

    Returns:
        `[num_rows, 2]` contiguous float32 (value, global id). float32 holds
        ids exactly below 2**24.

    """
    assert logits.ndim == 2
    out = torch.empty(logits.shape[0], 2, dtype=torch.float32, device=logits.device)
    if logits.shape[0]:
        _pack_top_kernel[(logits.shape[0],)](
            logits,
            out,
            logits.shape[1],
            logits.stride(0),
            logits.stride(1),
            vocab_start,
            BLOCK=BLOCK,
        )
    return out


def select_top(pairs: torch.Tensor, tp_size: int) -> torch.Tensor:
    """Global argmax from the dim-0 all-gather of every rank's `pack_top`.

    Args:
        pairs: Contiguous `[tp_size * num_rows, 2]` float32, rank-major.
        tp_size: Number of ranks gathered.

    Returns:
        `[num_rows]` int64 token ids.

    """
    assert pairs.is_contiguous() and pairs.shape[0] % tp_size == 0
    out = torch.empty(pairs.shape[0] // tp_size, dtype=torch.int64, device=pairs.device)
    if out.shape[0]:
        _select_top_kernel[(out.shape[0],)](
            pairs,
            out,
            tp_size,
            BLOCK_TP=triton.next_power_of_2(tp_size),
        )
    return out
