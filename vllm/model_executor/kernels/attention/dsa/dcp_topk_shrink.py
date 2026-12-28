# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shrunk DCP top-k candidate exchange with an exactness certificate.

Sized by `AttentionConfig.indexer_dcp_topk_candidates`. Each DCP rank pushes
at most `send_k` of its `topk` local candidates to every peer instead of all
of them: every candidate at or above a boundary key, or all of them (boundary
0) if it held at most `send_k` valid candidates. Every rank also keeps its
full local list in its own symmetric buffer. Keys are the stable selector's:
score, then smaller token id first, and 0 marks padding.

The selector picks the top `topk` of the sent candidates and exports its
selection threshold: the selected candidates are exactly the sent ones at or
above it. A certificate checks each row: with `B` the largest boundary,
every unsent candidate is below `B`, so if the threshold is at least `B` the
selection equals the full exchange's. Otherwise the row reruns the exact
selection over every rank's full list, read once from the peers' symmetric
buffers. This keeps the decision on the device, so CUDA graphs can capture it.

Candidates move as one 64-bit word each: the score's bits, then the token id's
float bits.

Prior art: the certificate and fallback follow TensorRT-LLM #22858
(`helix_key_shard.py`, `key_shard.py`), which certifies a sent prefix
against a selection threshold and reruns a radix selection on failure.
"""

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

# A padding candidate as one int64 word: score -inf, token id -1.0.
_PAD = tl.constexpr(-0x407FFFFF00800000)  # 0xBF800000_FF800000
# Rows certified (or not) per program of the certificate kernel.
_CERTIFY_ROWS = 16


@triton.jit
def _stable_key(
    score: tl.tensor,
    token_id: tl.tensor,
    score_bits: tl.constexpr,
    id_bits: tl.constexpr,
) -> tl.tensor:
    """uint64 key `(score key << 32) | token id key` of
    `StableTopKFromPingPongCandidatesKernel`; 0 if id < 0."""
    fold_bits: tl.constexpr = id_bits if id_bits < 32 - score_bits else 32 - score_bits
    rest_id_bits: tl.constexpr = id_bits - fold_bits
    bits = score.to(tl.uint32, bitcast=True)
    # Negative scores: flip all bits; non-negative: flip the sign bit.
    flip = ((bits >> 31) * 0x7FFFFFFF) | 0x80000000
    score_key = bits ^ flip.to(tl.uint32)
    if score_bits < 32:
        score_key = (score_key >> (32 - score_bits)) << (32 - score_bits)
    reversed_id = (~token_id).to(tl.uint32)
    if fold_bits > 0:
        if id_bits < 32:
            reversed_id = reversed_id & ((1 << id_bits) - 1)
        score_key |= (reversed_id >> rest_id_bits) << (32 - score_bits - fold_bits)
    key = score_key.to(tl.uint64) << 32
    if rest_id_bits > 0:
        key |= (reversed_id << (32 - rest_id_bits)).to(tl.uint64)
    return tl.where(token_id >= 0, key, 0)


@triton.jit
def _unpack_candidate(word: tl.tensor) -> tuple[tl.tensor, tl.tensor]:
    """The (score, token id) of int64 candidate words."""
    bits = word.to(tl.uint64, bitcast=True)
    score = (bits & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
    token_id = (bits >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    return score, token_id.to(tl.int32)


@triton.jit
def _resolve_digit(
    hist: tl.tensor, needed: tl.tensor
) -> tuple[tl.tensor, tl.tensor, tl.tensor]:
    """Return the bin holding the `needed`-th largest key, how many keys are
    still needed inside it and how many it holds."""
    bins = tl.arange(0, 256)
    above = tl.sum(hist, axis=0) - tl.cumsum(hist, axis=0)
    hit = (above < needed) & (needed <= above + hist)
    digit = tl.max(tl.where(hit, bins, -1), axis=0)
    needed -= tl.sum(tl.where(bins == digit, above, 0), axis=0)
    return digit, needed, tl.sum(tl.where(bins == digit, hist, 0), axis=0)


@triton.jit
def _radix_bound(
    keys: tl.tensor, valid: tl.tensor, k: tl.tensor, slack: tl.constexpr
) -> tl.tensor:
    """A key `T` with `k - slack` to `k` of the valid (unique) keys at or
    above it, `1 <= k <= #valid`; `slack = 0` gives the `k`-th largest.

    Radix passes of 8 bits from the top narrow the bin holding the `k`-th
    largest key, and stop once the keys above the bin fall short of `k` by
    at most `slack` or the bin holds exactly the keys still needed.
    """
    needed = k + tl.zeros((), tl.int32)
    in_bin = tl.sum(valid.to(tl.int32), axis=0)
    prefix = tl.full((), 0, tl.uint64)
    matched = valid
    shift = tl.full((), 56, tl.int32)
    while (needed < in_bin) & (needed > slack) & (shift >= 0):
        digits = ((keys >> shift.to(tl.uint64)) & 0xFF).to(tl.int32)
        digit, needed, in_bin = _resolve_digit(
            tl.histogram(digits, 256, mask=matched), needed
        )
        prefix |= digit.to(tl.uint64) << shift.to(tl.uint64)
        matched &= digits == digit
        shift -= 8
    if needed < in_bin:
        # Hold back the whole bin: the bound is its upper end. It wraps only
        # past all-ones keys (NaN scores); the largest key then fails the row.
        upper = prefix + (tl.full((), 1, tl.uint64) << (shift + 8).to(tl.uint64))
        prefix = tl.where(upper > prefix, upper, 0xFFFFFFFFFFFFFFFF)
    return prefix


@triton.jit
def _shrink_push_kernel(
    peer_inbox_ptrs: tl.tensor,
    peer_bound_ptrs: tl.tensor,
    full: tl.tensor,
    write_seq: tl.tensor,
    packed: tl.tensor,
    my_rank: tl.constexpr,
    world_size: tl.constexpr,
    topk: tl.constexpr,
    send_k: tl.constexpr,
    max_rows: tl.constexpr,
    score_bits: tl.constexpr,
    id_bits: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    """Push this rank's candidates of one row at or above its boundary, and
    the boundary, to every peer, and keep the full row for the exact fallback.
    """
    row = tl.program_id(0).to(tl.int64)
    slot = (tl.load(write_seq) & 1).to(tl.int64)
    # The push may be dispatched before the preceding pack kernel retires.
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    cols = tl.arange(0, topk)
    words = tl.load(packed + row * topk + cols)
    tl.store(full + (slot * max_rows + row) * topk + cols, words)

    score, token_id = _unpack_candidate(words)
    key = _stable_key(score, token_id, score_bits, id_bits)
    valid = key != 0
    # 0: this rank sends every valid candidate, so none is left out.
    bound = tl.full((), 0, tl.uint64)
    if tl.sum(valid.to(tl.int32), axis=0) > send_k:
        # Sending up to send_k / 8 fewer saves radix passes: balanced rows
        # need only about topk / world_size per rank.
        bound = _radix_bound(key, valid, send_k, send_k // 8)
    keep = valid & (key >= bound)
    pos = tl.cumsum(keep.to(tl.int32), axis=0) - 1
    pad = tl.arange(0, send_k)
    pad_mask = pad >= tl.sum(keep.to(tl.int32), axis=0)

    inbox_off = ((slot * max_rows + row) * world_size + my_rank) * send_k
    bound_off = (slot * max_rows + row) * world_size + my_rank
    inbox_ptrs = peer_inbox_ptrs.to(tl.pointer_type(tl.uint64))
    bound_ptrs = peer_bound_ptrs.to(tl.pointer_type(tl.uint64))
    for peer in tl.static_range(world_size):
        inbox = tl.load(inbox_ptrs + peer).to(tl.pointer_type(tl.int64)) + inbox_off
        tl.store(inbox + pos, words, mask=keep)
        tl.store(inbox + pad, _PAD, mask=pad_mask)
        peer_bounds = tl.load(bound_ptrs + peer).to(tl.pointer_type(tl.int64))
        tl.store(peer_bounds + bound_off, bound.to(tl.int64, bitcast=True))
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["num_rows"])
def _certify_and_fallback_kernel(
    kth_keys: tl.tensor,
    bounds: tl.tensor,
    peer_full_ptrs: tl.tensor,
    write_seq: tl.tensor,
    out: tl.tensor,
    out_stride0: tl.tensor,
    stats: tl.tensor,
    num_rows: tl.tensor,
    world_size: tl.constexpr,
    world_size_p2: tl.constexpr,
    topk: tl.constexpr,
    max_rows: tl.constexpr,
    block_rows: tl.constexpr,
    score_bits: tl.constexpr,
    id_bits: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    """Certify `block_rows` rows of the selector's output; rerun failed rows
    exactly.

    `stats` counts [rows merged, rows that fell back].
    """
    pid = tl.program_id(0)
    # Launched early; the selector's rows and thresholds are ready after this.
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    slot = ((tl.load(write_seq) - 1) & 1).to(tl.int64)
    if pid == 0:
        tl.atomic_add(stats, num_rows.to(tl.int64))
    lanes = tl.arange(0, block_rows)
    rows = pid * block_rows + lanes
    in_range = rows < num_rows
    ranks = tl.arange(0, world_size_p2)
    row_bounds = tl.load(
        bounds + ((slot * max_rows + rows) * world_size)[:, None] + ranks[None, :],
        mask=in_range[:, None] & (ranks < world_size)[None, :],
        other=0,
    )
    bound = tl.max(row_bounds.to(tl.uint64, bitcast=True), axis=1)
    threshold = tl.load(kth_keys + rows, mask=in_range, other=0)
    # Every unsent candidate is below ``bound``, and the selector picked the
    # sent candidates at or above ``threshold``: if that is at least
    # ``bound``, no unsent candidate could have displaced one.
    failed = in_range & (threshold.to(tl.uint64, bitcast=True) < bound)
    num_failed = tl.sum(failed.to(tl.int32), axis=0)
    if num_failed > 0:
        tl.atomic_add(stats + 1, num_failed.to(tl.int64))
        for i in range(block_rows):
            if tl.sum(tl.where(lanes == i, failed, 0).to(tl.int32), axis=0) > 0:
                row = (pid * block_rows + i).to(tl.int64)
                _exact_fallback(
                    peer_full_ptrs,
                    (slot * max_rows + row) * topk,
                    out + row * out_stride0,
                    world_size,
                    world_size_p2,
                    topk,
                    score_bits,
                    id_bits,
                )


@triton.jit
def _exact_fallback(
    peer_full_ptrs: tl.tensor,
    row_off: tl.tensor,
    out_row: tl.tensor,
    world_size: tl.constexpr,
    world_size_p2: tl.constexpr,
    topk: tl.constexpr,
    score_bits: tl.constexpr,
    id_bits: tl.constexpr,
) -> None:
    """Overwrite the row with the global top `topk` of every rank's full list.

    The selector already padded the row with -1 past its selection of the sent
    candidates, a subset of these, so no position past this selection holds an
    id.
    """
    idx = tl.arange(0, world_size_p2 * topk)
    rank = idx // topk
    in_world = rank < world_size
    full_ptrs = peer_full_ptrs.to(tl.pointer_type(tl.uint64))
    full = tl.load(full_ptrs + rank, mask=in_world, other=0)
    # Written by the peer before its publish: bypass this GPU's caches.
    words = tl.load(
        full.to(tl.pointer_type(tl.int64)) + row_off + idx % topk,
        mask=in_world,
        cache_modifier=".cv",
    )
    score, token_id = _unpack_candidate(words)
    key = tl.where(in_world, _stable_key(score, token_id, score_bits, id_bits), 0)
    valid = key != 0
    needed = tl.minimum(tl.sum(valid.to(tl.int32), axis=0), topk)
    selected = valid & (key >= _radix_bound(key, valid, needed, 0))
    pos = tl.cumsum(selected.to(tl.int32), axis=0) - 1
    tl.store(out_row + pos, token_id, mask=selected)


def shrink_push(
    packed: torch.Tensor,
    full: torch.Tensor,
    peer_inbox_ptrs: torch.Tensor,
    peer_bound_ptrs: torch.Tensor,
    write_seq: torch.Tensor,
    rank: int,
    world_size: int,
    send_k: int,
    score_bits: int,
    id_bits: int,
    use_pdl: bool,
) -> None:
    """Launch the push for `packed`'s rows ([rows, topk, (score, id)]).

    `full` is this rank's [2, max_rows, topk, 2] buffer; the peer arrays
    point at every rank's [2, max_rows, world_size, send_k, 2] inbox and
    [2, max_rows, world_size] int64 boundaries.
    """
    rows, topk, _ = packed.shape
    # On SM103, num_warps=4 with 2 stages improves large-batch throughput.
    is_sm103 = current_platform.is_cuda() and current_platform.is_device_capability(103)
    launch_kwargs: dict[str, int] = {"num_stages": 2} if is_sm103 else {}
    _shrink_push_kernel[(rows,)](
        peer_inbox_ptrs,
        peer_bound_ptrs,
        full.view(torch.int64),
        write_seq,
        packed.view(torch.int64),
        my_rank=rank,
        world_size=world_size,
        topk=topk,
        send_k=send_k,
        max_rows=full.shape[1],
        score_bits=score_bits,
        id_bits=id_bits,
        launch_pdl=use_pdl,
        num_warps=4 if is_sm103 else 8,
        **launch_kwargs,
    )


def certify_and_fallback(
    kth_keys: torch.Tensor,
    bounds: torch.Tensor,
    peer_full_ptrs: torch.Tensor,
    write_seq: torch.Tensor,
    out: torch.Tensor,
    stats: torch.Tensor,
    score_bits: int,
    id_bits: int,
    use_pdl: bool,
) -> None:
    """Certify the selector's `out` rows; rerun failed rows exactly.

    `kth_keys` holds the selector's [max_rows] int64 thresholds, `bounds`
    this rank's [2, max_rows, world_size] boundaries.
    """
    _, max_rows, world_size = bounds.shape
    rows = out.shape[0]
    _certify_and_fallback_kernel[(triton.cdiv(rows, _CERTIFY_ROWS),)](
        kth_keys,
        bounds,
        peer_full_ptrs,
        write_seq,
        out,
        out.stride(0),
        stats,
        rows,
        world_size=world_size,
        world_size_p2=triton.next_power_of_2(world_size),
        topk=out.shape[1],
        max_rows=max_rows,
        block_rows=_CERTIFY_ROWS,
        score_bits=score_bits,
        id_bits=id_bits,
        launch_pdl=use_pdl,
        num_warps=16,
    )
