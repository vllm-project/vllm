# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Top-p route of the Triton top-k/top-p filter (topk_topp_triton.py) on ROCm gfx950.

Top-p-only calls of up to TOPP_ROWS rows take two launches over (row, vocab slice)
programs after the filter's levels launch, instead of its persistent kernel:
   a. Histogram (_topp_hist, Gluon): each slice's mass and count of logits in
      bins of 1/128 nat below the row max, in integer fixed point, published per slice.
   b. Cut (_topp_cut): each program finds the cut's bin from the published sums,
      collects its slice's logits in that bin and masks those below it; the row's
      last program to arrive masks the bin's logits past the cut.
The kept set is the FP64 nucleus of some p within 1e-6 of the row's (FP32 exp, fixed
point), the same on every run. A row holding +inf keeps no logit, as in the filter.
Runtime ints are not specialized: one compiled variant for slices of one block, one
for longer slices.
"""

import functools
from typing import Any

import torch

from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    DispatchSpec,
    TritonWarmupTensor,
    triton_kernel_dispatcher_with_warmup,
)
from vllm.platforms import current_platform
from vllm.triton_utils import gl, gluon, tl, triton
from vllm.v1.worker.gpu.sample.topk_topp_triton import (
    _MAX_VOCAB_SIZE,
    MAX_SPLITS,
    _bin,
    _key,
    _key_value,
    _ordered,
    _row_stats,
    num_sms,
    num_splits,
    programs_per_sm_rocm,
)
from vllm.v1.worker.gpu.sample.topk_topp_triton import buffers as filter_buffers

TOPP_ROWS = 32
TOPP_WARPS = 8
TOPP_MAX_SLICES = tl.constexpr(32)  # slices per row, a power of two
TOPP_NBIN = tl.constexpr(4096)  # bins of 1/TOPP_BIN_SCALE nat below the row max
TOPP_BIN_SCALE = tl.constexpr(128.0)
TOPP_GROUPS = tl.constexpr(64)  # sums of TOPP_NBIN // TOPP_GROUPS bins
TOPP_GROUP_BINS = tl.constexpr(TOPP_NBIN // TOPP_GROUPS)
TOPP_MASS_SCALE = tl.constexpr(2.0**42)  # vocabs below 2^20 sum to less than 2^62
TOPP_CAP = tl.constexpr(1024)  # cut-bin logits ranked at once; more take a radix select
TOPP_BLOCK = tl.constexpr(8192)
TOPP_ARRIVE_STRIDE = tl.constexpr(32)  # arrival counters a 128 B line apart
assert _MAX_VOCAB_SIZE <= 1 << 20  # select keys hold the index in 20 bits


@functools.cache
def buffers(device: torch.device) -> dict[str, torch.Tensor]:
    """Per program its slice's bin masses, counts and group sums; per row the arrival
    counter, the cut bin's logits and indices, and the select's buckets."""
    programs, rows = num_sms(device), TOPP_ROWS
    nbin, cap, stride = TOPP_NBIN.value, TOPP_CAP.value, TOPP_ARRIVE_STRIDE.value
    empty = functools.partial(torch.empty, device=device)
    return dict(
        tfine=empty(programs * nbin, dtype=torch.int64),
        tcount=empty(programs * nbin, dtype=torch.int32),
        tgroup=empty(programs * TOPP_GROUPS.value, dtype=torch.int64),
        tarrive=torch.zeros(rows * stride, dtype=torch.int32, device=device),
        tvalue=empty(rows * cap, dtype=torch.float32),
        tindex=empty(rows * cap, dtype=torch.int32),
        tbucket=empty(rows * 1024, dtype=torch.int64),
    )


def geometry(rows: int, vocab: int, sms: int) -> tuple[int, int, int]:
    """Slices per row, grid and slice length of the top-p route. Program ids equal
    mod 8 share an XCD (8 or 4 XCDs a partition), so the rows of an XCD split its
    compute units."""
    xcd_rows = triton.cdiv(rows, 8)
    per_row = max(1, sms // 8 // xcd_rows)
    slices = min(TOPP_MAX_SLICES.value, 1 << (per_row.bit_length() - 1))
    length = triton.cdiv(triton.cdiv(vocab, slices), 256) * 256
    return slices, 8 * xcd_rows * slices, length


def _args(logits, p, splits: int, stats) -> tuple[int, dict, dict]:
    """Grid and arguments of the histogram and cut kernels."""
    rows, vocab = logits.shape
    b = buffers(logits.device)
    slices, grid, length = geometry(rows, vocab, num_sms(logits.device))
    common = dict(
        logits_ptr=logits,
        stride=logits.stride(0),
        stats_ptr=stats,
        p_ptr=p,
        rows=rows,
        splits=splits,
        vocab=vocab,
        slice_len=length,
        slices=slices,
        fine_ptr=b["tfine"],
        count_ptr=b["tcount"],
        group_ptr=b["tgroup"],
        arrive_ptr=b["tarrive"],
        bucket_ptr=b["tbucket"],
        MAX_SPLITS=MAX_SPLITS,
        num_warps=TOPP_WARPS,
    )
    hist = dict(
        common,
        NBIN=TOPP_NBIN.value,
        GROUPS=TOPP_GROUPS.value,
        BIN_SCALE=TOPP_BIN_SCALE.value,
        MASS_SCALE=TOPP_MASS_SCALE.value,
        ARRIVE_STRIDE=TOPP_ARRIVE_STRIDE.value,
        BLOCK=TOPP_BLOCK.value,
        WARPS=TOPP_WARPS,
    )
    cut = dict(
        common,
        value_ptr=b["tvalue"],
        index_ptr=b["tindex"],
        ONE_BLOCK=length <= TOPP_BLOCK.value,
    )
    return grid, hist, cut


def apply(
    logits: torch.Tensor, p: torch.Tensor, splits: int, stats: torch.Tensor
) -> bool:
    """Masks a top-p-only call in place after the filter's levels launch (its split
    stats); False if the call does not take the route."""
    if logits.shape[0] > TOPP_ROWS:
        return False
    grid, hist, cut = _args(logits, p, splits, stats)
    # The programs of a row may wait on each other (_topp_select), so the whole grid
    # must be resident at once (one program per compute unit, nothing else holding
    # them), as the filter kernel's.
    if grid > num_sms(logits.device) * programs_per_sm_rocm():
        return False
    _topp_hist[(grid,)](**hist)
    _topp_cut[(grid,)](**cut)
    return True


@gluon.jit
def _row_max(stats_ptr, row, splits, MAX_SPLITS: gl.constexpr, WARPS: gl.constexpr):
    """The row max from the levels kernel's split maxima, as _row_stats reads it."""
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [WARPS], [0])
    split = gl.arange(0, MAX_SPLITS, layout=layout)
    split_max = gl.load(
        stats_ptr + 2 * (row * MAX_SPLITS + split), mask=split < splits, other=-3.0e38
    ).to(gl.float32)
    return gl.max(split_max, axis=0)


@gluon.jit(do_not_specialize=["rows", "splits", "slices"])
def _topp_hist(
    logits_ptr,
    stride,
    stats_ptr,
    p_ptr,
    rows,
    splits,
    vocab,
    slice_len,
    slices,
    fine_ptr,
    count_ptr,
    group_ptr,
    arrive_ptr,
    bucket_ptr,
    MAX_SPLITS: gl.constexpr,
    NBIN: gl.constexpr,
    GROUPS: gl.constexpr,
    BIN_SCALE: gl.constexpr,
    MASS_SCALE: gl.constexpr,
    ARRIVE_STRIDE: gl.constexpr,
    BLOCK: gl.constexpr,
    WARPS: gl.constexpr,
):
    """One program per (row, vocab slice): each finite logit within NBIN / BIN_SCALE
    nats of the row max adds its mass exp(logit - row max), in integer fixed point, and
    a count to its bin of 1 / BIN_SCALE nat, through LDS atomics; integer adds make the
    sums independent of their order. Logits further down carry no mass. The program
    then publishes the slice's bin masses, bin counts and the sums of its GROUPS groups
    of bins for the cut pass, and the row's first program zeroes the row's arrival
    counter and select buckets of that pass."""
    # Program ids equal mod 8 share an XCD (8 or 4 XCDs a partition): a row's slices
    # take one of them.
    pid = gl.program_id(0)
    row = pid % 8 + 8 * (pid // 8 // slices)
    s = pid // 8 % slices
    if row < rows:
        layout: gl.constexpr = gl.BlockedLayout([4], [64], [WARPS], [0])
        out_layout: gl.constexpr = gl.BlockedLayout([8], [64], [WARPS], [0])
        sum_layout: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [WARPS, 1], [1, 0])
        shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
        lo = s * slice_len
        hi = gl.minimum(lo + slice_len, vocab)
        row_ptr = logits_ptr + row.to(gl.int64) * stride
        offs = gl.arange(0, BLOCK, layout=layout)
        # The first block is in flight before p and the row max arrive.
        x_next = gl.load(row_ptr + lo + offs, mask=lo + offs < hi, other=float("-inf"))
        p = gl.load(p_ptr + row)
        row_max = _row_max(stats_ptr, row, splits, MAX_SPLITS, WARPS)
        if (p < 1.0) & (row_max < float("inf")):
            mass = gl.allocate_shared_memory(gl.int64, [NBIN], shared)
            count = gl.allocate_shared_memory(gl.int32, [NBIN], shared)
            mass.store(gl.zeros([NBIN], gl.int64, out_layout))
            count.store(gl.zeros([NBIN], gl.int32, out_layout))
            gl.barrier()
            ones = gl.full([BLOCK], 1, gl.int32, layout)
            for start in range(lo, hi, BLOCK):
                x = x_next
                ahead = start + BLOCK + offs
                x_next = gl.load(row_ptr + ahead, mask=ahead < hi, other=float("-inf"))
                # as _bin(x, row_max, BIN_SCALE, NBIN + 1) in the cut pass
                b = gl.minimum((row_max - x) * BIN_SCALE, NBIN * 1.0).to(gl.int32)
                fine = (x > float("-inf")) & (b < NBIN)
                b = gl.where(fine, b, 0)
                weight = (gl.exp(x - row_max) * MASS_SCALE + 0.5).to(gl.int64)
                mass.atomic_scatter_add(weight, b, 0, mask=fine)
                count.atomic_scatter_add(ones, b, 0, mask=fine)
            gl.barrier()
            program = row.to(gl.int64) * slices + s
            bins = gl.arange(0, NBIN, layout=out_layout)
            gl.store(fine_ptr + program * NBIN + bins, mass.load(out_layout))
            gl.store(count_ptr + program * NBIN + bins, count.load(out_layout))
            sums = gl.sum(
                mass.reshape([GROUPS, NBIN // GROUPS]).load(sum_layout), axis=1
            )
            group = gl.arange(0, GROUPS, layout=gl.SliceLayout(1, sum_layout))
            gl.store(group_ptr + program * GROUPS + group, sums)
            if s == 0:
                gl.store(arrive_ptr + row * ARRIVE_STRIDE, 0)
                slots = gl.arange(0, 1024, layout=out_layout)
                zero = gl.zeros([1024], gl.int64, out_layout)
                gl.store(bucket_ptr + row.to(gl.int64) * 1024 + slots, zero)


@triton.jit(do_not_specialize=["rows", "splits", "slices"])
def _topp_cut(
    logits_ptr,
    stride,
    stats_ptr,
    p_ptr,
    rows,
    splits,
    vocab,
    slice_len,
    slices,
    fine_ptr,
    count_ptr,
    group_ptr,
    arrive_ptr,
    bucket_ptr,
    value_ptr,
    index_ptr,
    MAX_SPLITS: tl.constexpr,
    ONE_BLOCK: tl.constexpr,
):
    """Top-p route, after the histogram kernel: see the module docstring."""
    pid = tl.program_id(0)
    row = pid % 8 + 8 * (pid // 8 // slices)
    s = pid // 8 % slices
    if row >= rows:
        return
    lo = s * slice_len
    hi = tl.minimum(lo + slice_len, vocab)
    row_ptr = logits_ptr + row.to(tl.int64) * stride
    offs = tl.arange(0, TOPP_BLOCK)
    # The slice and the group sums are in flight before p and the row max arrive.
    if ONE_BLOCK:
        x0 = tl.load(row_ptr + lo + offs, mask=lo + offs < hi, other=-float("inf"))
    first = row.to(tl.int64) * slices
    g = tl.arange(0, TOPP_GROUPS)
    sums = tl.zeros([TOPP_GROUPS], tl.int64)
    for q in tl.static_range(TOPP_MAX_SLICES):
        part = group_ptr + (first + q) * TOPP_GROUPS + g
        sums += tl.load(part, mask=(g >= 0) & (q < slices), other=0)
    p = tl.load(p_ptr + row)
    row_max, _ = _row_stats(stats_ptr, row, splits, MAX_SPLITS)
    if (p >= 1.0) | (p != p):  # the rows the histogram kernel skips
        return
    if (row_max != row_max) | (row_max == float("inf")):
        # as in the filter kernel, such a row keeps no logit (NaN stays)
        for start in range(lo, hi, TOPP_BLOCK):
            i = start + offs
            x = tl.load(row_ptr + i, mask=i < hi, other=0.0)
            tl.store(row_ptr + i, -float("inf"), mask=(i < hi) & (x == x))
        return
    total = tl.sum(sums, 0)
    if total == 0:  # no finite logit: the row stays as it is, as in the filter kernel
        return
    # The cut bin is the first whose inclusive mass prefix reaches the target: its
    # group from the group sums, then the bin from that group's bins.
    target = tl.math.ceil(p.to(tl.float64) * total.to(tl.float64)).to(tl.int64)
    target = tl.maximum(target, 1)
    group = tl.min(tl.where(tl.cumsum(sums, 0) >= target, g, TOPP_GROUPS - 1), 0)
    above = tl.sum(tl.where(g < group, sums, 0), 0)
    j = tl.arange(0, TOPP_GROUP_BINS)
    bins = tl.zeros([TOPP_GROUP_BINS], tl.int64)
    for q in tl.static_range(TOPP_MAX_SLICES):
        part = fine_ptr + (first + q) * TOPP_NBIN + group * TOPP_GROUP_BINS + j
        bins += tl.load(part, mask=(j >= 0) & (q < slices), other=0)
    sl = tl.arange(0, TOPP_MAX_SLICES)
    counts = tl.load(
        count_ptr + (first + sl[:, None]) * TOPP_NBIN + group * TOPP_GROUP_BINS + j,
        mask=(sl < slices)[:, None],
        other=0,
    ).to(tl.int32)
    b = tl.min(
        tl.where(above + tl.cumsum(bins, 0) >= target, j, TOPP_GROUP_BINS - 1), 0
    )
    cut_bin = group * TOPP_GROUP_BINS + b
    above += tl.sum(tl.where(j < b, bins, 0), 0)
    per_slice = tl.sum(tl.where(j[None, :] == b, counts, 0), 1)
    n = tl.sum(per_slice, 0)
    counter = arrive_ptr + row * TOPP_ARRIVE_STRIDE
    if n > TOPP_CAP:
        buckets = bucket_ptr + row.to(tl.int64) * 1024  # 13 rounds of 64
        need = target - above
        _topp_select(row_ptr, lo, hi, row_max, cut_bin, need, buckets, counter, slices)
        return
    at = row.to(tl.int64) * TOPP_CAP + tl.sum(tl.where(sl < s, per_slice, 0), 0)
    collect = tl.sum(tl.where(sl == s, per_slice, 0), 0) > 0
    if ONE_BLOCK:
        i = lo + offs
        live = x0 > -float("inf")
        x_bin = _bin(x0, row_max, TOPP_BIN_SCALE, TOPP_NBIN + 1)
        if collect:
            hit = live & (x_bin == cut_bin)
            slot = at + tl.cumsum(hit.to(tl.int32), 0) - 1
            tl.store(value_ptr + slot, x0, mask=hit, cache_modifier=".wt")
            tl.store(index_ptr + slot, i, mask=hit, cache_modifier=".wt")
    else:
        if collect:
            for start in range(lo, hi, TOPP_BLOCK):
                i = start + offs
                x = tl.load(row_ptr + i, mask=i < hi, other=-float("inf"))
                hit = (x > -float("inf")) & (
                    _bin(x, row_max, TOPP_BIN_SCALE, TOPP_NBIN + 1) == cut_bin
                )
                slot = at + tl.cumsum(hit.to(tl.int32), 0) - 1
                tl.store(value_ptr + slot, x, mask=hit, cache_modifier=".wt")
                tl.store(index_ptr + slot, i, mask=hit, cache_modifier=".wt")
                at += tl.sum(hit.to(tl.int32), 0)
    # The candidates are stored write-through (sc0 sc1) and every wave waits for its
    # stores (vmcnt(0); the barrier orders only LDS) before the relaxed arrival. The
    # last program to arrive, on any XCD, reads them with system-scope (sc0 sc1) loads
    # that bypass the non-coherent caches, so no release (an L2 writeback) is needed.
    tl.inline_asm_elementwise(
        "s_waitcnt vmcnt(0)", "=v,v", [s], dtype=tl.int32, is_pure=False, pack=1
    )
    tl.debug_barrier()
    arrived = tl.atomic_add(counter, 1, sem="relaxed", scope="gpu")
    if ONE_BLOCK:
        below = (x0 != x0) | (live & (x_bin > cut_bin))
        tl.store(row_ptr + i, -float("inf"), mask=(i < hi) & below)
    else:
        for start in range(lo, hi, TOPP_BLOCK):
            i = start + offs
            x = tl.load(row_ptr + i, mask=i < hi, other=-float("inf"))
            x_bin = _bin(x, row_max, TOPP_BIN_SCALE, TOPP_NBIN + 1)
            below = (x != x) | ((x > -float("inf")) & (x_bin > cut_bin))
            tl.store(row_ptr + i, -float("inf"), mask=(i < hi) & below)
    if arrived == slices - 1:
        values = value_ptr + row.to(tl.int64) * TOPP_CAP
        indices = index_ptr + row.to(tl.int64) * TOPP_CAP
        need = target - above
        if n <= 64:
            _topp_rank(row_ptr, vocab, values, indices, n, row_max, need, 64, False)
        elif n <= 256:
            _topp_rank(row_ptr, vocab, values, indices, n, row_max, need, 256, True)
        else:
            _topp_rank(
                row_ptr, vocab, values, indices, n, row_max, need, TOPP_CAP, True
            )


@triton.jit
def _topp_mass(x, row_max):
    return (tl.exp(x - row_max) * TOPP_MASS_SCALE + 0.5).to(tl.int64)


@triton.jit
def _topp_rank(
    row_ptr,
    vocab,
    value_ptr,
    index_ptr,
    n,
    row_max,
    need,
    R: tl.constexpr,
    SORT: tl.constexpr,
):
    """Masks the cut bin's logits (n <= R) whose mass before them, in (logit desc,
    index asc) order, reaches need: a rank matrix, or a sort of the keys."""
    i = tl.arange(0, R)
    x = tl.load(value_ptr + i, mask=i < n, other=0.0, cache_modifier=".cv")
    idx = tl.load(index_ptr + i, mask=i < n, other=0, cache_modifier=".cv")
    key = tl.where(i < n, _key(x, idx), 0x7FFFFFFFFFFFFFFF)
    if SORT:
        key = tl.sort(key)
        x = _key_value(key)
        idx = (key & 0xFFFFFFFF).to(tl.int32)
        mass = tl.where(i < n, _topp_mass(x, row_max), 0)
        before = tl.cumsum(mass, 0) - mass
    else:
        mass = tl.where(i < n, _topp_mass(x, row_max), 0)
        before = tl.sum(tl.where(key[None, :] < key[:, None], mass[None, :], 0), 1)
    past = (i < n) & (before >= need) & (idx >= 0) & (idx < vocab)
    tl.store(row_ptr + idx, -float("inf"), mask=past)


@triton.jit
def _topp_select(row_ptr, lo, hi, row_max, cut_bin, need, buckets, counter, slices):
    """Cut bins with more logits than are ranked at once: a radix select over the cut
    bin by all the row's programs, on the key value << 20 | (2^20 - 1 - index). Each
    round adds the slice's mass and count per 4-bit digit, and its key range, to the
    row's buckets (integer atomics, in any order), waits for the row, and picks the
    digit where the mass from the top reaches the need; digits that all the round's keys
    share are skipped. Then each program masks its slice."""
    offs = tl.arange(0, TOPP_BLOCK // 8)
    digits = tl.arange(0, 16)
    prefix = need * 0
    bound = prefix
    remaining = need
    d = 0
    r = 0
    done = 0
    while done == 0:
        shift = 48 - 4 * d
        mass = tl.zeros([16], tl.int64)
        count = tl.zeros([16], tl.int64)
        low = prefix * 0  # max of 2^52 - key: the min key
        high = prefix * 0  # max of key + 1
        for start in range(lo, hi, TOPP_BLOCK // 8):
            idx = start + offs
            x = tl.load(row_ptr + idx, mask=idx < hi, other=-float("inf"))
            key = (_ordered(x) << 20) | (0xFFFFF - idx.to(tl.int64))
            match = (x > -float("inf")) & ((key >> (shift + 4)) == prefix)
            match &= _bin(x, row_max, TOPP_BIN_SCALE, TOPP_NBIN + 1) == cut_bin
            hit = (((key >> shift) & 15)[:, None] == digits[None, :]) & match[:, None]
            mass += tl.sum(tl.where(hit, _topp_mass(x, row_max)[:, None], 0), 0)
            count += tl.sum(hit.to(tl.int64), 0)
            low = tl.maximum(low, tl.max(tl.where(match, (1 << 52) - key, 0), 0))
            high = tl.maximum(high, tl.max(tl.where(match, key + 1, 0), 0))
        round_ = buckets + r * 64
        tl.atomic_add(round_ + digits, mass, sem="relaxed", scope="gpu")
        tl.atomic_add(round_ + 16 + digits, count, sem="relaxed", scope="gpu")
        tl.atomic_max(round_ + 32, low, sem="relaxed", scope="gpu")
        tl.atomic_max(round_ + 33, high, sem="relaxed", scope="gpu")
        # every wave's atomics are done before the arrival (the barrier orders only LDS)
        tl.inline_asm_elementwise(
            "s_waitcnt vmcnt(0)", "=v,v", [r], dtype=tl.int32, is_pure=False, pack=1
        )
        tl.debug_barrier()
        tl.atomic_add(counter, 1, sem="relaxed", scope="gpu")
        while tl.atomic_add(counter, 0, sem="relaxed", scope="gpu") < slices * (r + 1):
            pass
        mass = tl.atomic_add(round_ + digits, 0, sem="relaxed", scope="gpu")
        count = tl.atomic_add(round_ + 16 + digits, 0, sem="relaxed", scope="gpu")
        key_min = (1 << 52) - tl.atomic_add(round_ + 32, 0, sem="relaxed", scope="gpu")
        key_max = tl.atomic_add(round_ + 33, 0, sem="relaxed", scope="gpu") - 1
        from_top = tl.sum(mass) - tl.cumsum(mass, 0) + mass
        chosen = tl.maximum(tl.max(tl.where(from_top >= remaining, digits, -1)), 0)
        remaining -= tl.sum(tl.where(digits > chosen, mass, 0))
        prefix = prefix * 16 + chosen
        if (tl.sum(tl.where(digits == chosen, count, 0)) <= 1) | (d == 12):
            done = 1
            bound = prefix << shift
        else:
            # past the digits that every key of this round shares
            d_next = d
            while (d_next < 12) & (
                (key_min >> (48 - 4 * d_next)) == (key_max >> (48 - 4 * d_next))
            ):
                d_next += 1
            if d_next > d:
                prefix = key_min >> (52 - 4 * d_next)
                d = d_next
            else:
                d += 1
        r += 1
    for start in range(lo, hi, TOPP_BLOCK // 8):
        idx = start + offs
        x = tl.load(row_ptr + idx, mask=idx < hi, other=-float("inf"))
        key = (_ordered(x) << 20) | (0xFFFFF - idx.to(tl.int64))
        x_bin = _bin(x, row_max, TOPP_BIN_SCALE, TOPP_NBIN + 1)
        cut = (x_bin > cut_bin) | ((x_bin == cut_bin) & (key < bound))
        dead = (x != x) | ((x > -float("inf")) & cut)
        tl.store(row_ptr + idx, -float("inf"), mask=(idx < hi) & dead)


def _warmup_inputs(vllm_config: Any) -> list[dict[str, Any]]:
    """The route's variants: one-block slices (few rows) and looped ones."""
    vocab = vllm_config.model_config.get_vocab_size()
    return [
        dict(
            logits=TritonWarmupTensor(torch.float32, shape=(rows, vocab)),
            p=TritonWarmupTensor(torch.float32),
        )
        for rows in (1, TOPP_ROWS)
    ]


def _warmup_args(logits: Any, p: Any) -> tuple[int, dict, dict]:
    rows, vocab = logits.shape
    device = torch.device(current_platform.device_type)
    stats = filter_buffers(device, rows, vocab)["stats"]
    return _args(logits, p, num_splits(rows, num_sms(device)), stats)


@triton_kernel_dispatcher_with_warmup(kernel=_topp_hist, warmup_inputs=_warmup_inputs)
def _hist_warmup(logits: Any, p: Any) -> DispatchSpec:
    grid, hist, _ = _warmup_args(logits, p)
    return (grid,), hist


@triton_kernel_dispatcher_with_warmup(kernel=_topp_cut, warmup_inputs=_warmup_inputs)
def _cut_warmup(logits: Any, p: Any) -> DispatchSpec:
    grid, _, cut = _warmup_args(logits, p)
    return (grid,), cut


def register_warmups() -> None:
    _hist_warmup.register_warmup()
    _cut_warmup.register_warmup()
