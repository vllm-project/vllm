# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DCP sparse-indexer merge by distributed threshold search.

Under DCP each rank holds 1/N of every sequence's keys and computes a local
top-K of its candidates. The global top-K is the set of candidates whose stable
key (score, then smaller token id first) is at least the K-th largest key over
all ranks. Each rank only consumes its own entries of that set (attention is
sharded too), so it only needs that threshold, not the global list.

The key is `score_key << 32 | (num_global_ids - global_id)`: order-preserving
score bits, then smaller token ids first, and 0 only for padding. The threshold
is found by a radix search over it: each round, every rank histograms the next
bits of its candidates that still match the resolved prefix, the histograms
are summed across ranks (all-reduce), and every rank derives the same next
prefix bits. Score bits take 4 rounds of 8 bits; the token-id bits only span
`bit_length(num_global_ids)`. A row stops early once its threshold bin is
entirely selected.

The selected set is identical to `stable_topk_from_gathered_candidates_cutedsl`
over the gathered candidates (same order), but each round exchanges
`rows x 256` int32 counts instead of `N x rows x K` (score, id) pairs, and
no rank sorts the other ranks' candidates.

The three kernels are registered for startup JIT warmup
(`register_threshold_merge_warmup`): only prefill-sized batches reach this
merge, after startup.
"""

from collections.abc import Callable
from typing import Any, Self

import torch

from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    DispatchSpec,
    TritonWarmupTensor,
    triton_kernel_dispatcher_with_warmup,
)
from vllm.triton_utils import tl, triton

HIST_BITS = 8
SCORE_ROUNDS = ((56, 8), (48, 8), (40, 8), (32, 8))


# Layout scalars vary with the batch; not specializing on them keeps one compile
# key per (rank, layout) for warmup.
@triton.jit(do_not_specialize=["logits_stride0", "num_cols", "topk_stride0"])
def _stable_keys_kernel(
    logits: tl.tensor,
    topk_indices: tl.tensor,
    row_starts: tl.tensor,
    keys: tl.tensor,
    logits_stride0: tl.tensor,
    num_cols: tl.tensor,
    topk_stride0: tl.tensor,
    num_global_ids: tl.tensor,
    DCP_RANK: tl.constexpr,
    DCP_WORLD_SIZE: tl.constexpr,
    CP_INTERLEAVE: tl.constexpr,
    HAS_ROW_STARTS: tl.constexpr,
    COMPACT_SCORES: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    """Key of each local candidate (see the module docstring); 0 for padding."""
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < TOPK
    local_idx = tl.load(topk_indices + row * topk_stride0 + cols, mask=mask, other=-1)
    valid = local_idx >= 0
    safe_local_idx = tl.maximum(local_idx, 0)
    if COMPACT_SCORES:
        score_col = cols
    else:
        row_start = 0
        if HAS_ROW_STARTS:
            row_start = tl.load(row_starts + row)
        score_col = tl.minimum(safe_local_idx + row_start, tl.maximum(num_cols - 1, 0))
    score = tl.load(
        logits + row.to(tl.int64) * logits_stride0 + score_col,
        mask=mask & valid,
        other=-float("inf"),
    )
    global_id = (
        (safe_local_idx // CP_INTERLEAVE) * (DCP_WORLD_SIZE * CP_INTERLEAVE)
        + DCP_RANK * CP_INTERLEAVE
        + safe_local_idx % CP_INTERLEAVE
    )
    bits = score.to(tl.uint32, bitcast=True)
    # Negative scores: flip all bits; non-negative: flip the sign bit.
    sign = bits >> 31
    flip = (sign * 0x7FFFFFFF) | 0x80000000
    flip = flip.to(tl.uint32)
    score_key = (bits ^ flip).to(tl.uint64) << 32
    id_key = (num_global_ids - global_id).to(tl.uint64)
    key = tl.where(valid, score_key | id_key, 0)
    tl.store(keys + row.to(tl.int64) * TOPK + cols, key, mask=mask)


@triton.jit
def _resolve_round(
    row: tl.tensor,
    hist_in: tl.tensor,
    prefix_ptr: tl.tensor,
    remaining_ptr: tl.tensor,
    threshold_ptr: tl.tensor,
    PREV_SHIFT: tl.constexpr,
    PREV_BITS: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor]:
    """Fold the summed histogram of the previous round into the row's prefix.

    `remaining` keys are still needed among those matching `prefix`. The bin
    holding the remaining-th largest one extends the prefix; if that bin is
    entirely needed, every key >= prefix is selected and the row is resolved.
    A first-round miss (fewer valid keys than needed) selects every valid key.

    Returns the updated `(prefix, threshold)`: the caller must use these and
    not reload them, since nothing orders this program's stores before its
    loads across threads.
    """
    prefix = tl.load(prefix_ptr + row)
    threshold = tl.load(threshold_ptr + row)
    if threshold == 0:
        nb: tl.constexpr = 1 << PREV_BITS
        bins = tl.arange(0, nb)
        counts = tl.load(hist_in + row.to(tl.int64) * nb + bins)
        total = tl.sum(counts, axis=0)
        above = total - tl.cumsum(counts, axis=0)
        remaining = tl.load(remaining_ptr + row)
        hit = (above < remaining) & (remaining <= above + counts)
        b = tl.max(tl.where(hit, bins, -1), axis=0)
        if b < 0:
            threshold = tl.full((), 1, tl.uint64)
        else:
            remaining -= tl.sum(tl.where(bins == b, above, 0), axis=0)
            count_b = tl.sum(tl.where(bins == b, counts, 0), axis=0)
            prefix = prefix | (b.to(tl.uint64) << PREV_SHIFT)
            tl.store(remaining_ptr + row, remaining)
            if count_b == remaining:
                threshold = prefix
        tl.store(prefix_ptr + row, prefix)
        tl.store(threshold_ptr + row, threshold)
    return prefix, threshold


@triton.jit
def _histogram_round_kernel(
    keys: tl.tensor,
    hist_in: tl.tensor,
    hist_out: tl.tensor,
    prefix_ptr: tl.tensor,
    remaining_ptr: tl.tensor,
    threshold_ptr: tl.tensor,
    TOPK: tl.constexpr,
    SHIFT: tl.constexpr,
    BITS: tl.constexpr,
    FIRST: tl.constexpr,
    PREV_SHIFT: tl.constexpr,
    PREV_BITS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    if FIRST:
        prefix = tl.full((), 0, tl.uint64)
        threshold = tl.full((), 0, tl.uint64)
    else:
        prefix, threshold = _resolve_round(
            row,
            hist_in,
            prefix_ptr,
            remaining_ptr,
            threshold_ptr,
            PREV_SHIFT,
            PREV_BITS,
        )
    nb: tl.constexpr = 1 << BITS
    out = hist_out + row.to(tl.int64) * nb
    if threshold != 0:
        tl.store(out + tl.arange(0, nb), tl.zeros((nb,), tl.int32))
    else:
        key = tl.load(keys + row.to(tl.int64) * TOPK + tl.arange(0, TOPK))
        matched = key != 0
        if not FIRST:
            matched &= (key >> (SHIFT + BITS)) == (prefix >> (SHIFT + BITS))
        bin_idx = ((key >> SHIFT) & (nb - 1)).to(tl.int32)
        tl.store(out + tl.arange(0, nb), tl.histogram(bin_idx, nb, mask=matched))


@triton.jit(do_not_specialize=["topk_stride0"])
def _select_kernel(
    keys: tl.tensor,
    hist_in: tl.tensor,
    topk_indices: tl.tensor,
    topk_stride0: tl.tensor,
    num_global_ids: tl.tensor,
    prefix_ptr: tl.tensor,
    remaining_ptr: tl.tensor,
    threshold_ptr: tl.tensor,
    TOPK: tl.constexpr,
    PREV_SHIFT: tl.constexpr,
    PREV_BITS: tl.constexpr,
) -> None:
    """Resolve the last round and keep this rank's candidates >= threshold,
    written as global token ids in place (-1 elsewhere)."""
    row = tl.program_id(0)
    prefix, threshold = _resolve_round(
        row, hist_in, prefix_ptr, remaining_ptr, threshold_ptr, PREV_SHIFT, PREV_BITS
    )
    if threshold == 0:
        # Keys are unique, so the last round always isolates the K-th key.
        threshold = prefix
    cols = tl.arange(0, TOPK)
    key = tl.load(keys + row.to(tl.int64) * TOPK + cols)
    selected = (key != 0) & (key >= threshold)
    global_id = (num_global_ids - (key & 0xFFFFFFFF)).to(tl.int32)
    tl.store(
        topk_indices + row.to(tl.int64) * topk_stride0 + cols,
        tl.where(selected, global_id, -1),
    )


def _id_rounds(num_global_ids: int) -> list[tuple[int, int]]:
    """Radix rounds over the id key `num_global_ids - global_id` (1..N)."""
    rounds = []
    start = num_global_ids.bit_length()
    while start > 0:
        bits = min(HIST_BITS, start)
        rounds.append((start - bits, bits))
        start -= bits
    return rounds


def _radix_rounds(num_global_ids: int) -> list[tuple[int, int]]:
    return [*SCORE_ROUNDS, *_id_rounds(num_global_ids)]


def _stable_keys_warmup_inputs(
    *,
    topk: int,
    num_global_ids: int,
    dcp_rank: int,
    dcp_world_size: int,
    vllm_config: Any,
) -> list[dict[str, Any]]:
    # Read at warmup: PD+DCP finalizes the interleave after model construction.
    cp_interleave = vllm_config.parallel_config.cp_kv_cache_interleave_size
    return [
        {
            "logits": TritonWarmupTensor(torch.float32, shape=(1, 1)),
            "topk_indices": TritonWarmupTensor(torch.int32, shape=(1, topk)),
            "row_starts": row_starts,
            "keys": TritonWarmupTensor(torch.uint64, shape=(1, topk)),
            "num_global_ids": num_global_ids,
            "dcp_rank": dcp_rank,
            "dcp_world_size": dcp_world_size,
            "cp_interleave": cp_interleave,
            "compact_scores": compact_scores,
        }
        for row_starts, compact_scores in (
            (None, False),
            (TritonWarmupTensor(torch.int32), False),
            (None, True),
        )
    ]


@triton_kernel_dispatcher_with_warmup(
    kernel=_stable_keys_kernel, warmup_inputs=_stable_keys_warmup_inputs
)
def _build_stable_keys(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    row_starts: torch.Tensor | None,
    keys: torch.Tensor,
    num_global_ids: int,
    dcp_rank: int,
    dcp_world_size: int,
    cp_interleave: int,
    compact_scores: bool = False,
) -> DispatchSpec:
    rows, topk = topk_indices.shape
    block = 1024
    return (rows, triton.cdiv(topk, block)), {
        "row_starts": row_starts if row_starts is not None else topk_indices,
        "logits_stride0": logits.stride(0),
        "num_cols": logits.shape[1],
        "topk_stride0": topk_indices.stride(0),
        "DCP_RANK": dcp_rank,
        "DCP_WORLD_SIZE": dcp_world_size,
        "CP_INTERLEAVE": cp_interleave,
        "HAS_ROW_STARTS": row_starts is not None,
        "COMPACT_SCORES": compact_scores,
        "TOPK": topk,
        "BLOCK": block,
    }


def _histogram_round_warmup_inputs(
    *, topk: int, num_global_ids: int
) -> list[dict[str, Any]]:
    rounds = _radix_rounds(num_global_ids)
    hist = TritonWarmupTensor(torch.int32)
    row_state = TritonWarmupTensor(torch.uint64)
    return [
        {
            "keys": TritonWarmupTensor(torch.uint64, shape=(1, topk)),
            "hist_in": hist,
            "hist_out": hist,
            "prefix": row_state,
            "remaining": TritonWarmupTensor(torch.int32),
            "threshold": row_state,
            "round_idx": round_idx,
            "rounds": rounds,
        }
        for round_idx in range(len(rounds))
    ]


@triton_kernel_dispatcher_with_warmup(
    kernel=_histogram_round_kernel, warmup_inputs=_histogram_round_warmup_inputs
)
def _histogram_round(
    keys: torch.Tensor,
    hist_in: torch.Tensor,
    hist_out: torch.Tensor,
    prefix: torch.Tensor,
    remaining: torch.Tensor,
    threshold: torch.Tensor,
    round_idx: int,
    rounds: list[tuple[int, int]],
) -> DispatchSpec:
    shift, bits = rounds[round_idx]
    prev_shift, prev_bits = rounds[max(round_idx - 1, 0)]
    return (keys.shape[0],), {
        "TOPK": keys.shape[1],
        "SHIFT": shift,
        "BITS": bits,
        "FIRST": round_idx == 0,
        "PREV_SHIFT": prev_shift,
        "PREV_BITS": prev_bits,
        "num_warps": 8,
    }


def _select_warmup_inputs(*, topk: int, num_global_ids: int) -> dict[str, Any]:
    row_state = TritonWarmupTensor(torch.uint64)
    return {
        "keys": TritonWarmupTensor(torch.uint64, shape=(1, topk)),
        "hist_in": TritonWarmupTensor(torch.int32),
        "topk_indices": TritonWarmupTensor(torch.int32, shape=(1, topk)),
        "num_global_ids": num_global_ids,
        "prefix": row_state,
        "remaining": TritonWarmupTensor(torch.int32),
        "threshold": row_state,
        "last_round": _radix_rounds(num_global_ids)[-1],
    }


@triton_kernel_dispatcher_with_warmup(
    kernel=_select_kernel, warmup_inputs=_select_warmup_inputs
)
def _select_threshold_members(
    keys: torch.Tensor,
    hist_in: torch.Tensor,
    topk_indices: torch.Tensor,
    num_global_ids: int,
    prefix: torch.Tensor,
    remaining: torch.Tensor,
    threshold: torch.Tensor,
    last_round: tuple[int, int],
) -> DispatchSpec:
    prev_shift, prev_bits = last_round
    return (keys.shape[0],), {
        "topk_stride0": topk_indices.stride(0),
        "TOPK": keys.shape[1],
        "PREV_SHIFT": prev_shift,
        "PREV_BITS": prev_bits,
        "num_warps": 8,
    }


def register_threshold_merge_warmup(
    vllm_config: Any,
    *,
    topk: int,
    num_global_ids: int,
    dcp_rank: int,
    dcp_world_size: int,
) -> None:
    """Register the merge's kernels for startup JIT warmup (metadata only).

    Decode capture never reaches this merge, so without warmup the first large
    prefill would compile every variant.
    """
    _build_stable_keys.register_warmup(
        topk=topk,
        num_global_ids=num_global_ids,
        dcp_rank=dcp_rank,
        dcp_world_size=dcp_world_size,
        vllm_config=vllm_config,
    )
    _histogram_round.register_warmup(topk=topk, num_global_ids=num_global_ids)
    _select_threshold_members.register_warmup(topk=topk, num_global_ids=num_global_ids)


class DCPTopKThresholdMerge:
    """One rank's state for the threshold merge, stepped round by round so a
    single process can drive every rank in lockstep (tests); `run` does the
    whole merge with a real all-reduce.

    The result overwrites `topk_indices` (this rank's local top-K) with the
    global ids of this rank's members of the global top-K, -1 elsewhere: unlike
    the gathered merge, other ranks' members are not returned.
    """

    def __init__(
        self,
        logits: torch.Tensor,
        topk_indices: torch.Tensor,
        row_starts: torch.Tensor | None,
        dcp_rank: int,
        dcp_world_size: int,
        cp_interleave: int,
        num_global_ids: int,
        rounds: list[tuple[int, int]],
        keys: torch.Tensor,
        hists: tuple[torch.Tensor, torch.Tensor],
        prefix: torch.Tensor,
        remaining: torch.Tensor,
        threshold: torch.Tensor,
        compact_scores: bool = False,
    ) -> None:
        self.logits = logits
        self.topk_indices = topk_indices
        self.topk = topk_indices.shape[1]
        self.row_starts = row_starts
        self.rank = dcp_rank
        self.world_size = dcp_world_size
        self.interleave = cp_interleave
        self.num_global_ids = num_global_ids
        self.rounds = rounds
        self.keys = keys
        self.hists = hists
        self.prefix = prefix
        self.remaining = remaining
        self.threshold = threshold
        self.compact_scores = compact_scores

    @classmethod
    def create(
        cls,
        logits: torch.Tensor,
        topk_indices: torch.Tensor,
        row_starts: torch.Tensor | None,
        dcp_rank: int,
        dcp_world_size: int,
        cp_interleave: int,
        num_global_ids: int,
        compact_scores: bool = False,
    ) -> Self:
        """`num_global_ids` bounds every global token id (exclusive) and must
        be the same on all ranks, which then run the same rounds."""
        assert topk_indices.stride(1) == 1 and logits.stride(1) == 1, (
            "Threshold merge needs row-contiguous logits and top-k indices"
        )
        assert 0 < num_global_ids < 2**32, f"Expected a 32-bit {num_global_ids=}"
        rows, topk = topk_indices.shape
        device = topk_indices.device
        # Flat histograms, so each round's [rows, 2**bits] view is contiguous
        # for NCCL.
        hists = (
            torch.empty(rows << HIST_BITS, dtype=torch.int32, device=device),
            torch.empty(rows << HIST_BITS, dtype=torch.int32, device=device),
        )
        return cls(
            logits,
            topk_indices,
            row_starts,
            dcp_rank,
            dcp_world_size,
            cp_interleave,
            num_global_ids=num_global_ids,
            rounds=_radix_rounds(num_global_ids),
            keys=torch.empty((rows, topk), dtype=torch.uint64, device=device),
            hists=hists,
            prefix=torch.zeros(rows, dtype=torch.uint64, device=device),
            remaining=torch.full((rows,), topk, dtype=torch.int32, device=device),
            threshold=torch.zeros(rows, dtype=torch.uint64, device=device),
            compact_scores=compact_scores,
        )

    @property
    def num_rounds(self) -> int:
        return len(self.rounds)

    def build_keys(self) -> None:
        _build_stable_keys(
            self.logits,
            self.topk_indices,
            self.row_starts,
            self.keys,
            self.num_global_ids,
            self.rank,
            self.world_size,
            self.interleave,
            compact_scores=self.compact_scores,
        )

    def histogram(self, round_idx: int) -> torch.Tensor:
        """This rank's histogram for the round; sum it across ranks in place."""
        bits = self.rounds[round_idx][1]
        rows = self.keys.shape[0]
        hist_out = self.hists[round_idx % 2][: rows << bits].view(rows, 1 << bits)
        _histogram_round(
            self.keys,
            self.hists[(round_idx + 1) % 2],
            hist_out,
            self.prefix,
            self.remaining,
            self.threshold,
            round_idx,
            self.rounds,
        )
        return hist_out

    def select(self) -> None:
        last = self.num_rounds - 1
        _select_threshold_members(
            self.keys,
            self.hists[last % 2],
            self.topk_indices,
            self.num_global_ids,
            self.prefix,
            self.remaining,
            self.threshold,
            self.rounds[last],
        )

    def run(self, all_reduce_: Callable[[torch.Tensor], None]) -> None:
        if self.topk_indices.shape[0] == 0:
            return
        self.build_keys()
        for round_idx in range(self.num_rounds):
            hist = self.histogram(round_idx)
            all_reduce_(hist)
        self.select()
