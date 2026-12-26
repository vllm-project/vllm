# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Top-p route of the Triton top-k/top-p filter (topk_topp_triton.py) on ROCm gfx950.

Top-p-only calls of up to TOPP_ROWS rows take two launches over (row, vocab slice)
programs after the filter's levels launch, instead of its persistent kernel:
   a. Histogram (_topp_hist, Gluon): each slice's mass and count of logits in
      bins of 1/128 nat below the row max, in integer fixed point, published per slice.
   b. Cut (_topp_cut): each program finds the cut's bin from the published sums,
      collects its slice's logits in that bin and masks those below it; the row's
      last program to arrive masks the bin's logits past the cut. A bin of more than
      TOPP_CAP logits is cut by all the row's programs (_topp_select).
Calls of more than TOPP_ALL_ROWS rows first try the filter's tier for small nuclei on
every row (_topp_tier); the two launches then cut only the rows that missed it, so that
the programs spread over those.
The kept set is the FP64 nucleus of some p within 1e-6 of the row's (FP32 exp, fixed
point), the same on every run. A row holding +inf keeps no logit, as in the filter.
Runtime ints are not specialized, so one compiled variant of each kernel serves every
row count.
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
    BLOCK,
    FILL_SPLITS,
    KEPT,
    MAX_SPLITS,
    NOOP_C,
    WINDOW,
    _bin,
    _fill,
    _grid_exit,
    _grid_sync,
    _key,
    _key_value,
    _ordered,
    _row_stats,
    _tier,
    num_sms,
    num_splits,
    programs_per_sm_rocm,
    split_chunk,
)
from vllm.v1.worker.gpu.sample.topk_topp_triton import buffers as filter_buffers

TOPP_ROWS = 128  # larger calls keep the persistent kernel
TOPP_ALL_ROWS = 32  # up to here the two launches cut every row, without the tier
TOPP_WARPS = 8
TOPP_MAX_SLICES = tl.constexpr(32)  # slices per row, a power of two
TOPP_NBIN = tl.constexpr(4096)  # bins of 1/TOPP_BIN_SCALE nat below the row max
TOPP_BIN_SCALE = tl.constexpr(128.0)
TOPP_GROUPS = tl.constexpr(64)  # sums of TOPP_NBIN // TOPP_GROUPS bins
TOPP_GROUP_BINS = tl.constexpr(TOPP_NBIN // TOPP_GROUPS)
TOPP_MASS_SCALE = tl.constexpr(2.0**42)  # vocabs below 2^20 sum to less than 2^62
TOPP_CAP = tl.constexpr(4096)  # cut-bin logits ranked at once by one program
TOPP_BLOCK = tl.constexpr(8192)
TOPP_ARRIVE_STRIDE = tl.constexpr(32)  # arrival counters a 128 B line apart
TIER_WORKSPACE = ["level1", "level2", "state", "kept", "scratch", "sync"]
assert _MAX_VOCAB_SIZE <= 1 << 20  # select keys hold the index in 20 bits


@functools.cache
def buffers(device: torch.device) -> dict[str, torch.Tensor]:
    """Per program its slice's bin masses, counts and group sums; per row the arrival
    counter, the cut bin's logits and indices, and the select's buckets; the number of
    rows that missed the tier."""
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
        tqueued=empty(1, dtype=torch.int32),
    )


def _args(logits, p, splits: int, b: dict[str, torch.Tensor]) -> tuple[dict, ...]:
    """Arguments of the tier, histogram and cut kernels; b: the filter's workspace."""
    rows, vocab = logits.shape
    own = buffers(logits.device)
    row_args = dict(
        logits_ptr=logits,
        stride=logits.stride(0),
        stats_ptr=b["stats"],
        p_ptr=p,
        queue_ptr=b["queue"],
        queued_ptr=own["tqueued"],
        rows=rows,
        splits=splits,
        vocab=vocab,
        MAX_SPLITS=MAX_SPLITS,
        num_warps=TOPP_WARPS,
    )
    supergroups = triton.cdiv(vocab, 256)
    fill_splits = max(splits, FILL_SPLITS)
    tier = dict(
        row_args,
        **{f"{name}_ptr": b[name] for name in TIER_WORKSPACE},
        groups=triton.cdiv(vocab, 16),
        supergroups=supergroups,
        fchunk=split_chunk(vocab, fill_splits),
        fsplits=fill_splits,
        SUPERGROUPS_P2=max(1024, triton.next_power_of_2(supergroups)),
        BLOCK=BLOCK,
        WINDOW=WINDOW,
        KEPT=KEPT,
    )
    common = dict(
        row_args,
        from_queue=int(rows > TOPP_ALL_ROWS),
        fine_ptr=own["tfine"],
        count_ptr=own["tcount"],
        group_ptr=own["tgroup"],
        arrive_ptr=own["tarrive"],
        bucket_ptr=own["tbucket"],
    )
    hist = dict(
        common,
        NBIN=TOPP_NBIN.value,
        GROUPS=TOPP_GROUPS.value,
        BIN_SCALE=TOPP_BIN_SCALE.value,
        MASS_SCALE=TOPP_MASS_SCALE.value,
        ARRIVE_STRIDE=TOPP_ARRIVE_STRIDE.value,
        MAX_SLICES=TOPP_MAX_SLICES.value,
        BLOCK=TOPP_BLOCK.value,
        WARPS=TOPP_WARPS,
    )
    cut = dict(common, value_ptr=own["tvalue"], index_ptr=own["tindex"])
    return tier, hist, cut


def apply(
    logits: torch.Tensor, p: torch.Tensor, splits: int, b: dict[str, torch.Tensor]
) -> bool:
    """Masks a top-p-only call in place after the filter's levels launch (b: the
    filter's workspace); False if the call does not take the route."""
    rows = logits.shape[0]
    # The programs of a row may wait on each other (_topp_select), so the whole grid
    # must be resident at once (one program per compute unit, nothing else holding
    # them), as the filter kernel's, and hold a program per row.
    grid = num_sms(logits.device) * programs_per_sm_rocm()
    if rows > TOPP_ROWS or triton.cdiv(rows, 8) > grid // 8:
        return False
    tier, hist, cut = _args(logits, p, splits, b)
    if rows > TOPP_ALL_ROWS:
        _topp_tier[(grid,)](**tier)
    _topp_hist[(grid,)](**hist)
    _topp_cut[(grid,)](**cut)
    return True


@triton.jit(do_not_specialize=["rows", "splits", "groups", "supergroups", "fsplits"])
def _topp_tier(
    logits_ptr,
    stride,
    stats_ptr,
    p_ptr,
    queue_ptr,
    queued_ptr,
    rows,
    splits,
    vocab,
    level1_ptr,
    level2_ptr,
    state_ptr,
    kept_ptr,
    scratch_ptr,
    sync_ptr,
    groups,
    supergroups,
    fchunk,
    fsplits,
    MAX_SPLITS: tl.constexpr,
    SUPERGROUPS_P2: tl.constexpr,
    BLOCK: tl.constexpr,
    WINDOW: tl.constexpr,
    KEPT: tl.constexpr,
):
    """The filter kernel's select and fill phases for top-p-only rows: the rows whose
    nucleus fits the tier are cut, the others queued for the next two launches."""
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    for row in range(pid, rows, programs):
        p = tl.load(p_ptr + row)
        state = NOOP_C
        if p < 1.0:
            row_max, row_sum = _row_stats(stats_ptr, row, splits, MAX_SPLITS)
            resolved, kept = _tier(
                logits_ptr + tl.cast(row, tl.int64) * stride,
                level1_ptr + tl.cast(row, tl.int64) * groups,
                kept_ptr + tl.cast(row, tl.int64) * KEPT,
                level2_ptr + tl.cast(row, tl.int64) * supergroups,
                scratch_ptr + tl.cast(row, tl.int64) * WINDOW,
                supergroups,
                vocab,
                p,
                row_max,
                row_sum,
                vocab,
                groups,
                128,
                SUPERGROUPS_P2,
            )
            if resolved:
                state = kept
            else:
                slot = tl.atomic_add(sync_ptr + 2, 1, sem="relaxed", scope="gpu")
                tl.store(queue_ptr + slot, row)
        tl.store(state_ptr + row, state)
    _grid_sync(sync_ptr, programs)
    if pid == 0:
        tl.store(queued_ptr, tl.load(sync_ptr + 2, volatile=True))
    for item in range(pid, rows * fsplits, programs):
        row = item // fsplits
        _fill(
            logits_ptr + row.to(tl.int64) * stride,
            tl.load(state_ptr + row, volatile=True),
            kept_ptr + row.to(tl.int64) * KEPT,
            item % fsplits * fchunk,
            vocab,
            fchunk,
            BLOCK,
        )
    _grid_exit(sync_ptr, programs)


@gluon.jit
def _row_max(stats_ptr, row, splits, MAX_SPLITS: gl.constexpr, WARPS: gl.constexpr):
    """The row max from the levels kernel's split maxima, as _row_stats reads it."""
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [WARPS], [0])
    split = gl.arange(0, MAX_SPLITS, layout=layout)
    split_max = gl.load(
        stats_ptr + 2 * (row * MAX_SPLITS + split), mask=split < splits, other=-3.0e38
    ).to(gl.float32)
    return gl.max(split_max, axis=0)


@gluon.jit(do_not_specialize=["rows", "splits", "from_queue"])
def _topp_hist(
    logits_ptr,
    stride,
    stats_ptr,
    p_ptr,
    queue_ptr,
    queued_ptr,
    rows,
    splits,
    vocab,
    from_queue,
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
    MAX_SLICES: gl.constexpr,
    BLOCK: gl.constexpr,
    WARPS: gl.constexpr,
):
    """One program per (row, vocab slice): each finite logit within NBIN / BIN_SCALE
    nats of the row max adds its mass exp(logit - row max), in integer fixed point, and
    a count to its bin of 1 / BIN_SCALE nat, through LDS atomics; integer adds make the
    sums independent of their order. Logits further down carry no mass. The program
    then publishes the slice's bin masses, bin counts and the sums of its GROUPS groups
    of bins for the cut kernel, whose arrival counter and select buckets the row's first
    program zeroes. from_queue: only the rows that _topp_tier queued."""
    # Program ids equal mod 8 share an XCD (8 or 4 XCDs a partition). A row's slices are
    # programs of one of them: the most, a power of two, that fit beside its other rows.
    pid = gl.program_id(0)
    if from_queue:
        rows = gl.load(queued_ptr)
    slices = MAX_SLICES + 0 * rows
    while (slices > 1) & (slices * gl.cdiv(rows, 8) > gl.num_programs(0) // 8):
        slices = slices // 2
    slice_len = gl.cdiv(gl.cdiv(vocab, slices), 256) * 256
    slot = pid % 8 + 8 * (pid // 8 // slices)  # the row's place in the workspace
    s = pid // 8 % slices
    if slot < rows:
        row = slot
        if from_queue:
            row = gl.load(queue_ptr + slot)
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
                # as _bin(x, row_max, BIN_SCALE, NBIN + 1) in the cut kernel
                b = gl.minimum((row_max - x) * BIN_SCALE, NBIN * 1.0).to(gl.int32)
                fine = (x > float("-inf")) & (b < NBIN)
                b = gl.where(fine, b, 0)
                weight = (gl.exp(x - row_max) * MASS_SCALE + 0.5).to(gl.int64)
                mass.atomic_scatter_add(weight, b, 0, mask=fine)
                count.atomic_scatter_add(ones, b, 0, mask=fine)
            gl.barrier()
            program = slot.to(gl.int64) * slices + s
            bins = gl.arange(0, NBIN, layout=out_layout)
            gl.store(fine_ptr + program * NBIN + bins, mass.load(out_layout))
            gl.store(count_ptr + program * NBIN + bins, count.load(out_layout))
            sums = gl.sum(
                mass.reshape([GROUPS, NBIN // GROUPS]).load(sum_layout), axis=1
            )
            group = gl.arange(0, GROUPS, layout=gl.SliceLayout(1, sum_layout))
            gl.store(group_ptr + program * GROUPS + group, sums)
            if s == 0:
                gl.store(arrive_ptr + slot * ARRIVE_STRIDE, 0)
                slots = gl.arange(0, 1024, layout=out_layout)
                zero = gl.zeros([1024], gl.int64, out_layout)
                gl.store(bucket_ptr + slot.to(gl.int64) * 1024 + slots, zero)


@triton.jit(do_not_specialize=["rows", "splits", "from_queue"])
def _topp_cut(
    logits_ptr,
    stride,
    stats_ptr,
    p_ptr,
    queue_ptr,
    queued_ptr,
    rows,
    splits,
    vocab,
    from_queue,
    fine_ptr,
    count_ptr,
    group_ptr,
    arrive_ptr,
    bucket_ptr,
    value_ptr,
    index_ptr,
    MAX_SPLITS: tl.constexpr,
):
    """Top-p route, after the histogram kernel: see the module docstring."""
    # the histogram kernel's grid
    pid = tl.program_id(0)
    if from_queue:
        rows = tl.load(queued_ptr)
    slices = TOPP_MAX_SLICES + 0 * rows
    while (slices > 1) & (slices * tl.cdiv(rows, 8) > tl.num_programs(0) // 8):
        slices = slices // 2
    slice_len = tl.cdiv(tl.cdiv(vocab, slices), 256) * 256
    slot = pid % 8 + 8 * (pid // 8 // slices)  # the row's place in the workspace
    s = pid // 8 % slices
    if slot >= rows:
        return
    row = slot
    if from_queue:
        row = tl.load(queue_ptr + slot)
    lo = s * slice_len
    hi = tl.minimum(lo + slice_len, vocab)
    row_ptr = logits_ptr + row.to(tl.int64) * stride
    offs = tl.arange(0, TOPP_BLOCK)
    # The slice's first block (all of it at few rows) and the group sums are in flight
    # before p and the row max arrive.
    i0 = lo + offs
    x0 = tl.load(row_ptr + i0, mask=i0 < hi, other=-float("inf"))
    first = slot.to(tl.int64) * slices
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
    counter = arrive_ptr + slot * TOPP_ARRIVE_STRIDE
    # the rank of the slice's first logit in the bin, by index
    rank = tl.sum(tl.where(sl < s, per_slice, 0), 0)
    if n > TOPP_CAP:
        buckets = bucket_ptr + slot.to(tl.int64) * 1024  # 14 rounds of 64
        need = target - above
        _topp_select(
            row_ptr, lo, hi, row_max, cut_bin, need, buckets, counter, slices, rank
        )
        return
    at = slot.to(tl.int64) * TOPP_CAP + rank
    collect = tl.sum(tl.where(sl == s, per_slice, 0), 0) > 0
    bin0 = _bin(x0, row_max, TOPP_BIN_SCALE, TOPP_NBIN + 1)
    if collect:
        at += _topp_collect(x0, bin0, i0, cut_bin, value_ptr + at, index_ptr + at)
        for start in range(lo + TOPP_BLOCK, hi, TOPP_BLOCK):
            i = start + offs
            x = tl.load(row_ptr + i, mask=i < hi, other=-float("inf"))
            x_bin = _bin(x, row_max, TOPP_BIN_SCALE, TOPP_NBIN + 1)
            at += _topp_collect(x, x_bin, i, cut_bin, value_ptr + at, index_ptr + at)
    # The candidates are stored write-through (sc0 sc1) and every wave waits for its
    # stores (vmcnt(0); the barrier orders only LDS) before the relaxed arrival. The
    # last program to arrive, on any XCD, reads them with system-scope (sc0 sc1) loads
    # that bypass the non-coherent caches, so no release (an L2 writeback) is needed.
    tl.inline_asm_elementwise(
        "s_waitcnt vmcnt(0)", "=v,v", [s], dtype=tl.int32, is_pure=False, pack=1
    )
    tl.debug_barrier()
    arrived = tl.atomic_add(counter, 1, sem="relaxed", scope="gpu")
    _topp_mask_below(row_ptr, x0, bin0, i0, hi, cut_bin)
    for start in range(lo + TOPP_BLOCK, hi, TOPP_BLOCK):
        i = start + offs
        x = tl.load(row_ptr + i, mask=i < hi, other=-float("inf"))
        x_bin = _bin(x, row_max, TOPP_BIN_SCALE, TOPP_NBIN + 1)
        _topp_mask_below(row_ptr, x, x_bin, i, hi, cut_bin)
    if arrived == slices - 1:
        values = value_ptr + slot.to(tl.int64) * TOPP_CAP
        indices = index_ptr + slot.to(tl.int64) * TOPP_CAP
        need = target - above
        if n <= 64:
            _topp_rank(row_ptr, vocab, values, indices, n, row_max, need, 64, False)
        elif n <= 256:
            _topp_rank(row_ptr, vocab, values, indices, n, row_max, need, 256, True)
        elif n <= 1024:
            _topp_rank(row_ptr, vocab, values, indices, n, row_max, need, 1024, True)
        else:
            _topp_rank(
                row_ptr, vocab, values, indices, n, row_max, need, TOPP_CAP, True
            )


@triton.jit
def _topp_collect(x, x_bin, i, cut_bin, value_ptr, index_ptr):
    """Stores a block's logits in the cut bin and their indices; returns their count."""
    hit = (x > -float("inf")) & (x_bin == cut_bin)
    slot = tl.cumsum(hit.to(tl.int32), 0) - 1
    tl.store(value_ptr + slot, x, mask=hit, cache_modifier=".wt")
    tl.store(index_ptr + slot, i, mask=hit, cache_modifier=".wt")
    return tl.sum(hit.to(tl.int32), 0)


@triton.jit
def _topp_mask_below(row_ptr, x, x_bin, i, hi, cut_bin):
    """Masks a block's logits below the cut bin, and its NaNs."""
    below = (x != x) | ((x > -float("inf")) & (x_bin > cut_bin))
    tl.store(row_ptr + i, -float("inf"), mask=(i < hi) & below)


@triton.jit
def _topp_mass(x, row_max):
    return (tl.exp(x - row_max) * TOPP_MASS_SCALE + 0.5).to(tl.int64)


@triton.jit(noinline=True)  # one sort per size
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
def _topp_wait(counter, target):
    """Arrive at the row's counter and wait for the row's other programs."""
    # every wave's atomics are done before the arrival (the barrier orders only LDS)
    tl.inline_asm_elementwise(
        "s_waitcnt vmcnt(0)", "=v,v", [target], dtype=tl.int32, is_pure=False, pack=1
    )
    tl.debug_barrier()
    tl.atomic_add(counter, 1, sem="relaxed", scope="gpu")
    while tl.atomic_add(counter, 0, sem="relaxed", scope="gpu") < target:
        pass


@triton.jit
def _topp_select(
    row_ptr, lo, hi, row_max, cut_bin, need, buckets, counter, slices, rank
):
    """Cut bins with more logits than are ranked at once, by all the row's programs, on
    the key value << 20 | (2^20 - 1 - index). A first pass finds the bin's key range. A
    bin of one value (logits rounded to a short format) is cut by index: the slice's
    logits rank from rank on. Else a radix select: each round adds the slice's mass and
    count per 4-bit digit, and its key range, to the row's buckets (integer atomics, in
    any order), waits for the row, and picks the digit where the mass from the top
    reaches the need; digits that all the round's keys share are skipped. Then each
    program masks its slice."""
    wide = tl.arange(0, TOPP_BLOCK)
    low = need * 0  # max of 2^52 - key: the min key
    high = low  # max of key + 1
    for start in range(lo, hi, TOPP_BLOCK):
        idx = start + wide
        x = tl.load(row_ptr + idx, mask=idx < hi, other=-float("inf"))
        key = (_ordered(x) << 20) | (0xFFFFF - idx.to(tl.int64))
        match = x > -float("inf")
        match &= _bin(x, row_max, TOPP_BIN_SCALE, TOPP_NBIN + 1) == cut_bin
        low = tl.maximum(low, tl.max(tl.where(match, (1 << 52) - key, 0), 0))
        high = tl.maximum(high, tl.max(tl.where(match, key + 1, 0), 0))
    tl.atomic_max(buckets + 32, low, sem="relaxed", scope="gpu")
    tl.atomic_max(buckets + 33, high, sem="relaxed", scope="gpu")
    _topp_wait(counter, slices)
    key_min = (1 << 52) - tl.atomic_add(buckets + 32, 0, sem="relaxed", scope="gpu")
    key_max = tl.atomic_add(buckets + 33, 0, sem="relaxed", scope="gpu") - 1
    if (key_min >> 20) == (key_max >> 20):
        value = _key_value((0x7FFFFFFF - (key_min >> 20)) << 32)
        keep = tl.cdiv(need, _topp_mass(value, row_max)).to(tl.int32)
        for start in range(lo, hi, TOPP_BLOCK):
            idx = start + wide
            x = tl.load(row_ptr + idx, mask=idx < hi, other=-float("inf"))
            x_bin = _bin(x, row_max, TOPP_BIN_SCALE, TOPP_NBIN + 1)
            finite = x > -float("inf")
            hit = (finite & (x_bin == cut_bin)).to(tl.int32)
            past = (hit == 1) & (rank + tl.cumsum(hit, 0) > keep)
            dead = (x != x) | (finite & (x_bin > cut_bin)) | past
            tl.store(row_ptr + idx, -float("inf"), mask=(idx < hi) & dead)
            rank += tl.sum(hit, 0)
        return
    offs = tl.arange(0, TOPP_BLOCK // 8)
    digits = tl.arange(0, 16)
    bound = need * 0
    remaining = need
    d = 0  # past the digits that every key shares
    while (d < 12) & ((key_min >> (48 - 4 * d)) == (key_max >> (48 - 4 * d))):
        d += 1
    prefix = key_min >> (52 - 4 * d)
    r = 1
    done = 0
    while done == 0:
        shift = 48 - 4 * d
        mass = tl.zeros([16], tl.int64)
        count = tl.zeros([16], tl.int64)
        low = prefix * 0
        high = prefix * 0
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
        _topp_wait(counter, slices * (r + 1))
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
    for start in range(lo, hi, TOPP_BLOCK):
        idx = start + wide
        x = tl.load(row_ptr + idx, mask=idx < hi, other=-float("inf"))
        key = (_ordered(x) << 20) | (0xFFFFF - idx.to(tl.int64))
        x_bin = _bin(x, row_max, TOPP_BIN_SCALE, TOPP_NBIN + 1)
        cut = (x_bin > cut_bin) | ((x_bin == cut_bin) & (key < bound))
        dead = (x != x) | ((x > -float("inf")) & cut)
        tl.store(row_ptr + idx, -float("inf"), mask=(idx < hi) & dead)


def _warmup_inputs(vllm_config: Any) -> list[dict[str, Any]]:
    vocab = vllm_config.model_config.get_vocab_size()
    return [
        dict(
            logits=TritonWarmupTensor(torch.float32, shape=(1, vocab)),
            p=TritonWarmupTensor(torch.float32),
        )
    ]


def _warmup_args(logits: Any, p: Any) -> tuple[int, tuple[dict, ...]]:
    rows, vocab = logits.shape
    device = torch.device(current_platform.device_type)
    b = filter_buffers(device, rows, vocab)
    sms = num_sms(device)
    return sms, _args(logits, p, num_splits(rows, sms), b)


@triton_kernel_dispatcher_with_warmup(kernel=_topp_tier, warmup_inputs=_warmup_inputs)
def _tier_warmup(logits: Any, p: Any) -> DispatchSpec:
    grid, (tier, _, _) = _warmup_args(logits, p)
    return (grid,), tier


@triton_kernel_dispatcher_with_warmup(kernel=_topp_hist, warmup_inputs=_warmup_inputs)
def _hist_warmup(logits: Any, p: Any) -> DispatchSpec:
    grid, (_, hist, _) = _warmup_args(logits, p)
    return (grid,), hist


@triton_kernel_dispatcher_with_warmup(kernel=_topp_cut, warmup_inputs=_warmup_inputs)
def _cut_warmup(logits: Any, p: Any) -> DispatchSpec:
    grid, (_, _, cut) = _warmup_args(logits, p)
    return (grid,), cut


def register_warmups() -> None:
    _tier_warmup.register_warmup()
    _hist_warmup.register_warmup()
    _cut_warmup.register_warmup()
