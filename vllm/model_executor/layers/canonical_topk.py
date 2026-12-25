# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Canonical form of a sparse-indexer top-k: a deterministic set in ascending order.

The radix top-k kernels (persistent, cooperative, filtered) take output slots by
`atomicAdd`, so the order of the selected indices depends on thread scheduling,
and so does the set when several scores tie with the k-th one: the kernels keep
whichever tied candidates reach the last slots first. `canonicalize_topk_` rewrites
a top-k result so that it depends only on the scores: every candidate scoring above
the k-th score, then the lowest-index candidates that tie with it, all in ascending
index order. Scores are compared by value: -0.0 ties with +0.0 and every NaN ranks
above +inf, as in `torch.topk`. A radix selection, whose key (`convert_to_uint32_v2`)
puts -0.0 below +0.0, is a valid top-k under this order too, so every backend's
result maps to the same set; only a negative NaN, last for the radix key and first
here, can leave a row's set undefined (the writes stay in bounds).

Three kernels, no host synchronization: the k-th key per row, then per-block counts
of candidates above / tied with it, then each block writes its kept candidates at
their ascending positions.

It runs under batch-invariant mode (VLLM_BATCH_INVARIANT), or once a feature that
needs every rank to pick the same tokens calls `require_deterministic_sparse_topk`.
"""

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

# Features (e.g. a TP replication switch) that need a canonical top-k; batch-
# invariant mode (VLLM_BATCH_INVARIANT) turns it on as well.
_required_by: set[str] = set()


def require_deterministic_sparse_topk(reason: str) -> None:
    """Turn the canonical sparse-indexer top-k on for this process.

    Call it while the model is built, before the first forward pass and before
    the attention metadata builders are made: every site reads the flag at call
    time through `deterministic_sparse_topk()`."""
    if reason not in _required_by:
        _required_by.add(reason)
        logger.info("Canonical sparse-indexer top-k turned on by %s.", reason)


def deterministic_sparse_topk() -> bool:
    """Whether the sparse indexer top-k must be canonical (see module docstring)."""
    return envs.VLLM_BATCH_INVARIANT or bool(_required_by)


_BLOCK = 2048
# Blocks summed per step when a block looks up the counts of its row.
_CHUNK = 256
# Largest key, above any score's: marks empty slots when taking the minimum.
_EMPTY_KEY = 2**33


def _ordered_key(scores: torch.Tensor) -> torch.Tensor:
    """Ordered FP32 key as int64 (larger key = larger score), see `_key`."""
    bits = scores.float().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    bits = torch.where(bits == 0x80000000, 0, bits)
    bits = torch.where((bits & 0x7FFFFFFF) > 0x7F800000, 0x7FFFFFFF, bits)
    return torch.where(bits >= 2**31, 0xFFFFFFFF - bits, bits + 2**31)


@triton.jit
def _key(x):
    # Value order: -0.0 is +0.0, and any NaN is the largest NaN (above +inf).
    bits = x.to(tl.float32).to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    bits = tl.where(bits == 2147483648, 0, bits)
    bits = tl.where((bits & 2147483647) > 2139095040, 2147483647, bits)
    return tl.where(bits >= 2147483648, 4294967295 - bits, bits + 2147483648)


@triton.jit(
    do_not_specialize_on_alignment=["row_ends_ptr", "idx_ptr"],
)
def _threshold_kernel(
    logits_ptr,
    stride_row,
    row_ends_ptr,
    idx_ptr,
    stride_idx,
    thresh_ptr,
    num_valid_ptr,
    K: tl.constexpr,
    K_POW2: tl.constexpr,
    EMPTY: tl.constexpr,
):
    """Per row: the smallest key among the selected candidates, and their count."""
    row = tl.program_id(0).to(tl.int64)  # row * stride can pass 2**31
    slots = tl.arange(0, K_POW2)
    idx = tl.load(idx_ptr + row * stride_idx + slots, mask=slots < K, other=-1)
    # An index outside the row is an empty slot, so garbage never reaches a load.
    valid = (idx >= 0) & (idx < tl.load(row_ends_ptr + row))
    x = tl.load(logits_ptr + row * stride_row + idx, mask=valid, other=0.0)
    key = tl.where(valid, _key(x), EMPTY)
    tl.store(thresh_ptr + row, tl.min(key, 0))
    tl.store(num_valid_ptr + row, tl.sum(valid.to(tl.int32), 0))


@triton.jit(
    do_not_specialize=["num_blocks"],
    do_not_specialize_on_alignment=["row_ends_ptr"],
)
def _count_kernel(
    logits_ptr,
    stride_row,
    row_ends_ptr,
    thresh_ptr,
    counts_ptr,
    num_blocks,
    BLOCK: tl.constexpr,
):
    """Per (row, block): candidates above the threshold key and tied with it."""
    row = tl.program_id(0).to(tl.int64)  # row * stride can pass 2**31
    blk = tl.program_id(1)
    cols = blk * BLOCK + tl.arange(0, BLOCK)
    in_row = cols < tl.load(row_ends_ptr + row)
    x = tl.load(logits_ptr + row * stride_row + cols, mask=in_row, other=0.0)
    key = _key(x)
    t = tl.load(thresh_ptr + row)
    base = counts_ptr + (row * num_blocks + blk) * 2
    tl.store(base, tl.sum((in_row & (key > t)).to(tl.int32), 0))
    tl.store(base + 1, tl.sum((in_row & (key == t)).to(tl.int32), 0))


@triton.jit(
    do_not_specialize=["num_blocks"],
    do_not_specialize_on_alignment=["row_ends_ptr", "out_ptr"],
)
def _write_kernel(
    logits_ptr,
    stride_row,
    row_ends_ptr,
    thresh_ptr,
    num_valid_ptr,
    counts_ptr,
    out_ptr,
    stride_out,
    num_blocks,
    K: tl.constexpr,
    K_POW2: tl.constexpr,
    BLOCK: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """Per (row, block): write the kept candidates at their ascending positions."""
    row = tl.program_id(0).to(tl.int64)  # row * stride can pass 2**31
    blk = tl.program_id(1)
    num_valid = tl.load(num_valid_ptr + row)
    # Counts of the whole row and of the blocks before this one, in fixed-size
    # chunks so the kernel does not specialize on the row width.
    above_all = 0
    tied_all = 0
    above_before = 0
    tied_before = 0
    for start in range(0, num_blocks, CHUNK):
        b = start + tl.arange(0, CHUNK)
        in_range = b < num_blocks
        row_counts = counts_ptr + (row * num_blocks + b) * 2
        above_b = tl.load(row_counts, mask=in_range, other=0)
        tied_b = tl.load(row_counts + 1, mask=in_range, other=0)
        above_all += tl.sum(above_b, 0)
        tied_all += tl.sum(tied_b, 0)
        before = b < blk
        above_before += tl.sum(tl.where(before, above_b, 0), 0)
        tied_before += tl.sum(tl.where(before, tied_b, 0), 0)
    need = num_valid - above_all
    if blk == 0:
        # The kept candidates fill [0, kept); clear the rest. kept == num_valid
        # for an exact top-k; on other input (e.g. duplicates) no slot keeps it.
        kept = above_all + tl.maximum(tl.minimum(need, tied_all), 0)
        slots = tl.arange(0, K_POW2)
        tl.store(
            out_ptr + row * stride_out + slots,
            tl.full([K_POW2], -1, tl.int32),
            mask=(slots >= kept) & (slots < K),
        )

    cols = blk * BLOCK + tl.arange(0, BLOCK)
    in_row = cols < tl.load(row_ends_ptr + row)
    x = tl.load(logits_ptr + row * stride_row + cols, mask=in_row, other=0.0)
    key = _key(x)
    t = tl.load(thresh_ptr + row)
    above = in_row & (key > t)
    tied = in_row & (key == t)
    tied_i = tied.to(tl.int32)
    tie_rank = tied_before + tl.cumsum(tied_i, 0) - tied_i
    keep = above | (tied & (tie_rank < need))
    keep_i = keep.to(tl.int32)
    pos = (
        above_before
        + tl.minimum(tl.maximum(need, 0), tied_before)
        + tl.cumsum(keep_i, 0)
        - keep_i
    )
    # Guard the output if `indices` was not an exact top-k of `logits`.
    tl.store(out_ptr + row * stride_out + pos, cols.to(tl.int32), mask=keep & (pos < K))


def canonicalize_topk_(
    logits: torch.Tensor, indices: torch.Tensor, row_ends: torch.Tensor
) -> None:
    """Rewrite `indices` in place into its canonical form (see module docstring).

    logits: [rows, cols] scores the top-k was taken over (fp32/bf16/fp16), with
        unit column stride; row r's candidates are columns [0, row_ends[r]).
    indices: [rows, k] int32 column indices selected per row, -1 for empty slots.
    row_ends: [rows] int32.

    Each row keeps the same number of valid entries; only which tied candidates
    are kept and the order change. Assumes `indices` is an exact top-k of
    `logits` (every selected score >= every unselected one). On any other input
    the result is not a top-k, but every slot ends up a column in [0, row_end)
    or -1 and no access leaves the row: an index outside the row counts as -1.
    """
    rows, k = indices.shape
    if rows == 0 or k == 0 or logits.shape[1] == 0:
        return
    assert logits.stride(1) == 1 and indices.stride(1) == 1
    assert indices.dtype == torch.int32 and row_ends.dtype == torch.int32
    device = logits.device
    num_blocks = triton.cdiv(logits.shape[1], _BLOCK)
    thresh = torch.empty(rows, dtype=torch.int64, device=device)
    num_valid = torch.empty(rows, dtype=torch.int32, device=device)
    counts = torch.empty(rows, num_blocks, 2, dtype=torch.int32, device=device)
    k_pow2 = triton.next_power_of_2(k)
    _threshold_kernel[(rows,)](
        logits,
        logits.stride(0),
        row_ends,
        indices,
        indices.stride(0),
        thresh,
        num_valid,
        K=k,
        K_POW2=k_pow2,
        EMPTY=_EMPTY_KEY,
    )
    grid = (rows, num_blocks)
    _count_kernel[grid](
        logits, logits.stride(0), row_ends, thresh, counts, num_blocks, BLOCK=_BLOCK
    )
    _write_kernel[grid](
        logits,
        logits.stride(0),
        row_ends,
        thresh,
        num_valid,
        counts,
        indices,
        indices.stride(0),
        num_blocks,
        K=k,
        K_POW2=k_pow2,
        BLOCK=_BLOCK,
        CHUNK=_CHUNK,
    )
