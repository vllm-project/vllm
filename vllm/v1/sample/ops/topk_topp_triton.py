# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Top-k/top-p masking of FP32 logits through group maxima, in two launches.

1. Levels (rows x splits): stream each row once and write the max of every group of
   16 logits (level 1) and of every 256 (level 2), the row max, and the sum of exp.
   No compaction, so it runs close to the streaming bandwidth.
2. One persistent cooperative kernel, with phases separated by grid barriers:
   a. Select (per row): exact selection through the levels, in one tier of 32, 64,
      128 or 256 logits (top-p only: 128). At each level a histogram of the maxima
      picks the best bins that hold enough items, at most the tier's: they hold the
      best items of the next level. Only the tier's logits are sorted.
   b. Only if a row missed its tier (k > 256, a larger nucleus, crowded ties): rounds
      over each row's span of finite logits (at first all of them, below the row max;
      a row with fewer than k keeps them all). All programs histogram the spans
      (CUDA: 8192 bins of 1/512 nat at first, the last one open below), with the
      exact count and mass above them, then a plan per row finds the bins that can
      hold the k and p cuts (from counts and mass bounds). If they hold at most 4096
      logits, one pass masks the bins below and gathers the cut bins, and an exact cut
      on the sorted window masks the row. Else the row narrows its span to those bins
      for the next round (to the k cut first if the cuts lie apart, and to the range
      of the open bin's logits). A row left after the last round is cut by one
      program, by an exact radix select.
   c. Fill (rows x splits): -inf, then the kept logits of the rows cut by a tier.
Exactly k logits are kept, ties broken by the lowest index, then the smallest prefix
whose mass reaches p. Runtime ints are not specialized, so one compiled variant serves
every batch size and k/p mix.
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
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax

BLOCK = 4096  # elements per streaming step, a multiple of 256
MAX_SPLITS = 32
HIST_ITEMS = 4  # items per program of the histogram passes (each adds BINS atomics)
FILL_SPLITS = 8  # at least this many splits per row for the fill (balances cut rows)
# Per arch: histogram bins over the 16 nats below the row max, rounds of the histogram
# path (each bins the rows' remaining spans anew), and warps of the persistent kernel
# (more hide the latency of its block syncs). ROCm lowers tl.histogram through wave
# ballots, whose cost grows with the bins, so it refines coarse bins, and its waves of
# 64 have twice the threads.
BINS, ROUNDS, WARPS = (128, 5, 8) if current_platform.is_rocm() else (8192, 4, 16)
assert 4 + 2 * ROUNDS <= 16  # sync slots: barrier, exit, queue, 2/round, fallback
FALLBACK_SLOT = tl.constexpr(3 + 2 * ROUNDS)
CUTOFF_NONE = tl.constexpr(0x7FFFFFFFFFFFFFFF)
BIN_SCALE = BINS / 16.0  # bins per nat below the row max
# A cut in the open last bin narrows to the bin's range if its bins stay at most 1/32
# nat wide (CUDA: 256 nats), else to the 16 nats below its best logit.
TAIL_RANGE = tl.constexpr(BINS / 32.0)
# The floor of an open span: below every finite logit (finfo.min too), above -inf.
LOWEST = tl.constexpr(-3.4028234663852886e38)
MASS_SLACK = tl.constexpr(1e-5)  # relative slack of mass bounds over FP32 rounding
# Rows per launch pair: caps the workspace (117 KB per row at vocab 248k: 480 MB).
MAX_ROWS = 4096
WINDOW = 4096  # logits gathered to resolve a histogram cut
KEPT = 256  # kept logits stored per row by the tiers, also the largest tier
# Keys hold the index in 32 bits.
_MAX_VOCAB_SIZE = 1 << 20  # 1M tokens (1,048,576)
NOOP_C = tl.constexpr(-1)
HIST_C = tl.constexpr(-2)  # row waits for the histogram path
SELF_C = tl.constexpr(-4)  # row already masked by its cut
GATHER_C = tl.constexpr(-5)  # row's cut bins are gathered by every program
ALONE_C = tl.constexpr(-6)  # row is cut by one program
# ROCm serializes atomics to one address: the gather takes one slot range per block.
GATHER_SCAN = tl.constexpr(current_platform.is_rocm())
# ROCm: each acquire poll invalidates caches that the programs still working rely on.
RELAXED_POLL = tl.constexpr(current_platform.is_rocm())
# Span flags: the row's top-k is cut first (its p waits), then its top-p alone.
K_FIRST = tl.constexpr(1)
P_AFTER_K = tl.constexpr(2)
# stride and vocab stay specialized (aligned rows load vectorized), so a vocab that is
# not a multiple of 16 compiles a second variant. Chunks are multiples of BLOCK.
LEVELS_INTS = ["groups", "supergroups", "has_k", "has_p", "splits", "apply_temp"]
FILTER_INTS = LEVELS_INTS + ["rows", "fsplits"]


def is_supported(vocab_size: int) -> bool:
    """Whether the kernel runs on this platform's GPUs for this vocab size. Triton
    specializes a vocab of 1, which does not compile."""
    vocab_ok = 1 < vocab_size < _MAX_VOCAB_SIZE
    return HAS_TRITON and vocab_ok and _supported_device()


def apply_top_k_top_p_triton(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
) -> torch.Tensor:
    """Mask logits outside the per-row top-k, then outside the top-p nucleus.

    Args:
        logits: [batch_size, vocab_size] float32 CUDA tensor.
        k: [batch_size] top-k per row, or None. k >= vocab_size disables it.
        p: [batch_size] top-p per row, or None. p >= 1 disables it.

    Returns:
        The masked logits. They alias the input unless its rows were not
        contiguous.

    """
    assert logits.is_cuda
    assert logits.dtype == torch.float32
    assert logits.ndim == 2
    if (k is None and p is None) or logits.shape[0] == 0:
        return logits
    if logits.stride(1) != 1:
        logits = logits.contiguous()
    rows, vocab = logits.shape
    if rows > MAX_ROWS:
        for start in range(0, rows, MAX_ROWS):
            part = slice(start, start + MAX_ROWS)
            k_part = None if k is None else k[part]
            p_part = None if p is None else p[part]
            apply_top_k_top_p_triton(logits[part], k_part, p_part)
        return logits
    has_k, has_p = k is not None, p is not None
    # An absent k or p: an empty tensor (a null pointer the kernels never read), so the
    # pointer dtypes, and thus the compiled variant, do not change.
    device = logits.device
    empty = functools.partial(torch.empty, 0, device=device)
    k = empty(dtype=torch.int32) if k is None else k.to(torch.int32).contiguous()
    p = empty(dtype=torch.float32) if p is None else p.to(torch.float32).contiguous()
    b = buffers(device, rows, vocab)
    levels_args, filter_args = kernel_args(
        logits, k, p, has_k, has_p, b, num_sms(device)
    )
    _levels_kernel[(rows, levels_args["splits"])](**levels_args, **LEVELS_OPTS)
    capacity_key = (
        device,
        filter_args["SUPERGROUPS_P2"],
        logits.dtype,
        False,
        False,
    )
    programs = min(capacity(capacity_key, filter_args), rows * levels_args["splits"])
    _filter_kernel[(programs,)](**filter_args, **FILTER_OPTS)
    return logits


def sample_top_k_top_p_triton(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    pos: torch.Tensor,
    apply_temperature: bool = False,
    use_fp64: bool = False,
) -> torch.Tensor:
    """Exact top-k/top-p + Gumbel-max sampling without mutating `logits`.

    Tier-resolved rows (top-k <= 256 or top-p nucleus <= 128) sample directly
    from the <= 256 kept keys in registers, skipping both the full-vocab -inf
    fill and the separate Gumbel-sample read pass. When `apply_temperature` is
    True, `logits` may remain in BF16/FP16 and is cast/scaled on load.
    """
    assert logits.is_cuda
    assert logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
    assert logits.ndim == 2
    rows, vocab = logits.shape
    sampled = logits.new_empty(rows, dtype=torch.int64)
    if rows == 0:
        return sampled
    if logits.stride(1) != 1:
        logits = logits.contiguous()
    expanded_idx_mapping = expanded_idx_mapping.contiguous()
    pos = pos.contiguous()
    if rows > MAX_ROWS:
        for start in range(0, rows, MAX_ROWS):
            part = slice(start, start + MAX_ROWS)
            k_part = None if k is None else k[part]
            p_part = None if p is None else p[part]
            sampled[part] = sample_top_k_top_p_triton(
                logits[part],
                k_part,
                p_part,
                expanded_idx_mapping[part],
                temperature,
                seeds,
                pos[part],
                apply_temperature=apply_temperature,
                use_fp64=use_fp64,
            )
        return sampled
    has_k, has_p = k is not None, p is not None
    device = logits.device
    empty = functools.partial(torch.empty, 0, device=device)
    k = empty(dtype=torch.int32) if k is None else k.to(torch.int32).contiguous()
    p = empty(dtype=torch.float32) if p is None else p.to(torch.float32).contiguous()
    b = buffers(device, rows, vocab)
    levels_args, filter_args = kernel_args(
        logits,
        k,
        p,
        has_k,
        has_p,
        b,
        num_sms(device),
        expanded_idx_mapping=expanded_idx_mapping,
        temperature=temperature,
        seeds=seeds,
        pos=pos,
        sampled=sampled,
        sample=True,
        apply_temperature=apply_temperature,
        use_fp64=use_fp64,
    )
    _levels_kernel[(rows, levels_args["splits"])](**levels_args, **LEVELS_OPTS)
    capacity_key = (
        device,
        filter_args["SUPERGROUPS_P2"],
        logits.dtype,
        True,
        use_fp64,
    )
    programs = min(capacity(capacity_key, filter_args), rows * levels_args["splits"])
    _filter_kernel[(programs,)](**filter_args, **FILTER_OPTS)
    return sampled


def reserve_workspace(device: torch.device, rows: int, vocab: int) -> None:
    """Allocate the workspace for rows rows now, e.g. while memory profiling counts
    it, so that serving does not grow it."""
    buffers(device, min(rows, MAX_ROWS), vocab)


def register_warmups() -> None:
    if _supported_device():
        _levels_warmup.register_warmup()
        _filter_warmup.register_warmup()


def reset_buffer_cache() -> None:
    _BUFFERS.clear()


@functools.cache
def _supported_device() -> bool:
    """Tested on SM80, SM90, SM100, SM120, gfx942 (MI325X) and gfx950 (MI355X), and
    needs all programs of its grid resident at once."""
    if current_platform.is_rocm():
        from vllm.platforms.rocm import get_cdna_version

        return get_cdna_version() in (3, 4)
    if not current_platform.is_cuda():
        return False
    capability = current_platform.get_device_capability()
    return capability is not None and capability.major >= 8


LEVELS_OPTS = dict(num_warps=4)
# ROCm puts a cooperative launch on a separate device queue, which slows every kernel
# of the graph replays after it (about 10% per step), so it launches plainly. Its grid
# of one program per CU (programs_per_sm_rocm) fits the GPU at once without that check.
FILTER_OPTS = dict(
    num_warps=WARPS, launch_cooperative_grid=not current_platform.is_rocm()
)
WORKSPACE = [
    "row_stats",
    "state",
    "kept",
    "hist",
    "scratch",
    "window",
    "found",
    "more",
    "span",
    "above",
    "tail",
    "queue",
    "sync",
    "cutoff",
    "fb_queue",
    "fb_max",
    "fb_idx",
]


def kernel_args(
    logits: torch.Tensor,
    k: torch.Tensor,
    p: torch.Tensor,
    has_k: bool,
    has_p: bool,
    b: dict[str, torch.Tensor],
    sms: int,
    *,
    expanded_idx_mapping: torch.Tensor | None = None,
    temperature: torch.Tensor | None = None,
    seeds: torch.Tensor | None = None,
    pos: torch.Tensor | None = None,
    sampled: torch.Tensor | None = None,
    sample: bool = False,
    apply_temperature: bool = False,
    use_fp64: bool = False,
) -> tuple[dict, dict]:
    """Arguments of the levels and the filter kernel."""
    rows, vocab = logits.shape
    splits = num_splits(rows, sms)
    fill_splits = max(splits, FILL_SPLITS)
    supergroups = triton.cdiv(vocab, 256)
    empty = functools.partial(torch.empty, 0, device=b["state"].device)
    if expanded_idx_mapping is None:
        expanded_idx_mapping = empty(dtype=torch.int64)
    if temperature is None:
        temperature = empty(dtype=torch.float32)
    if seeds is None:
        seeds = empty(dtype=torch.int64)
    if pos is None:
        pos = empty(dtype=torch.int64)
    if sampled is None:
        sampled = empty(dtype=torch.int64)
    levels = dict(
        logits_ptr=logits,
        stride=logits.stride(0),
        level1_ptr=b["level1"],
        level2_ptr=b["level2"],
        stats_ptr=b["stats"],
        expanded_idx_mapping_ptr=expanded_idx_mapping,
        temp_ptr=temperature,
        vocab=vocab,
        chunk=split_chunk(vocab, splits),
        groups=triton.cdiv(vocab, 16),
        supergroups=supergroups,
        k_ptr=k,
        p_ptr=p,
        has_k=int(has_k),
        has_p=int(has_p),
        splits=splits,
        apply_temp=int(apply_temperature),
        MAX_SPLITS=MAX_SPLITS,
        BLOCK=BLOCK,
        SAMPLE=sample,
    )
    filter_ = dict(
        **levels,
        **{f"{name}_ptr": b[name] for name in WORKSPACE},
        seeds_ptr=seeds,
        pos_ptr=pos,
        sampled_ptr=sampled,
        rows=rows,
        fchunk=split_chunk(vocab, fill_splits),
        fsplits=fill_splits,
        HIST_ITEMS=HIST_ITEMS,
        # At least 1024 supergroups (vocab up to 256k): common vocabs share a variant.
        SUPERGROUPS_P2=max(1024, triton.next_power_of_2(supergroups)),
        BINS=BINS,
        BIN_SCALE=BIN_SCALE,
        ROUNDS=ROUNDS,
        WINDOW=WINDOW,
        KEPT=KEPT,
        USE_FP64=use_fp64,
    )
    return levels, filter_


_CAPACITY: dict[tuple, int] = {}


def capacity(key: tuple, args: dict) -> int:
    """Programs of the persistent kernel that fit on the GPU at once, so that the
    grid barriers cannot deadlock (the cooperative launch fails otherwise)."""
    if key not in _CAPACITY:
        props = torch.cuda.get_device_properties(key[0])
        if current_platform.is_rocm():
            progs_per_sm = programs_per_sm_rocm()
        else:
            progs_per_sm = programs_per_sm_cuda(props, args)
        _CAPACITY[key] = progs_per_sm * props.multi_processor_count
    return _CAPACITY[key]


def programs_per_sm_rocm() -> int:
    """ROCm launches without the cooperative check and would hang on a grid that does
    not fit, so it takes the one program that always fits a CU
    (hipModuleOccupancyMaxActiveBlocksPerMultiprocessor could tell if more fit)."""
    return 1


def programs_per_sm_cuda(props, args: dict) -> int:
    """An estimate: the cooperative launch fails if it is too high."""
    kernel = _filter_kernel.warmup(**args, **FILTER_OPTS, grid=(1,))
    kernel._init_handles()
    threads = props.warp_size * WARPS
    by_regs = props.regs_per_multiprocessor // (max(kernel.n_regs, 1) * threads)
    by_smem = props.shared_memory_per_multiprocessor // (kernel.metadata.shared + 1024)
    by_threads = props.max_threads_per_multi_processor // threads
    return max(1, min(by_regs, by_smem, by_threads))


_BUFFERS: dict[tuple[torch.device, int], dict[str, torch.Tensor]] = {}
_SYNC: dict[torch.device, torch.Tensor] = {}


def buffers(device: torch.device, rows: int, vocab: int) -> dict[str, torch.Tensor]:
    """Per-row workspace for at least rows rows."""
    key = (device, vocab)
    if key not in _BUFFERS or _BUFFERS[key]["state"].numel() < rows:
        _BUFFERS[key] = allocate(device, rows, vocab)
    return _BUFFERS[key]


def allocate(device: torch.device, rows: int, vocab: int) -> dict[str, torch.Tensor]:
    """Level 1 and 2 maxima, (max, sum of exp) per split and per row, row states, kept
    keys, histograms, per-row gather scratch, windows, gather counts and masses, spans
    (top, floor, scale, flag) with the count and mass above (and mass below) them, the
    best logit in their open last bin and the lowest finite logit, the rows queued for
    the histogram path, and the grid barrier (barrier count, exit
    count, histogram rows per round from 2, rows to cut per round from 8), which is
    zeroed once and reset by each call."""
    empty = functools.partial(torch.empty, device=device)
    if device not in _SYNC:
        _SYNC[device] = torch.zeros(16, dtype=torch.int32, device=device)
    return dict(
        level1=empty(rows * triton.cdiv(vocab, 16), dtype=torch.float32),
        level2=empty(rows * triton.cdiv(vocab, 256), dtype=torch.float32),
        stats=empty(rows * MAX_SPLITS * 2, dtype=torch.float64),
        row_stats=empty(rows * 2, dtype=torch.float64),
        state=empty(rows, dtype=torch.int32),
        kept=empty(rows * KEPT, dtype=torch.int64),
        hist=empty(rows * BINS, dtype=torch.int32),
        scratch=empty(rows * WINDOW, dtype=torch.int32),
        window=empty(rows * 4, dtype=torch.int32),
        found=empty(rows, dtype=torch.int32),
        more=empty(rows * 2, dtype=torch.float64),
        span=empty(rows * 4, dtype=torch.float32),
        above=empty(rows * 4, dtype=torch.float64),
        tail=empty(rows * 2, dtype=torch.float32),
        queue=empty(rows, dtype=torch.int32),
        sync=_SYNC[device],
        cutoff=empty(rows, dtype=torch.int64),
        fb_queue=empty(rows, dtype=torch.int32),
        fb_max=empty(rows * MAX_SPLITS, dtype=torch.float64),
        fb_idx=empty(rows * MAX_SPLITS, dtype=torch.int64),
    )


def split_chunk(vocab: int, splits: int) -> int:
    return triton.cdiv(triton.cdiv(vocab, splits), BLOCK) * BLOCK


def num_splits(rows: int, sms: int) -> int:
    """Split rows for streaming until the grid has about 4 programs per SM."""
    return min(MAX_SPLITS, triton.next_power_of_2(triton.cdiv(4 * sms, rows)))


@functools.cache
def num_sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


@triton.jit
def _row_temp(expanded_idx_mapping_ptr, temp_ptr, row):
    req_idx = tl.load(expanded_idx_mapping_ptr + row).to(tl.int64)
    return req_idx, tl.load(temp_ptr + req_idx).to(tl.float32)


@triton.jit
def _load_logit(
    row_ptr,
    idx,
    mask,
    temp,
    cutoff,
    apply_temp,
    HAS_CUTOFF: tl.constexpr,
):
    x = tl.load(row_ptr + idx, mask=mask, other=-float("inf")).to(tl.float32)
    if (apply_temp != 0) & (temp != 0.0) & (temp != 1.0):
        x = x / temp
    if HAS_CUTOFF and (cutoff != CUTOFF_NONE):
        x = tl.where(_key(x, idx) <= cutoff, x, -float("inf"))
    return x


@triton.jit(do_not_specialize=LEVELS_INTS)
def _levels_kernel(
    logits_ptr,
    k_ptr,
    p_ptr,
    stride,
    level1_ptr,
    level2_ptr,
    stats_ptr,
    expanded_idx_mapping_ptr,
    temp_ptr,
    vocab,
    chunk,
    groups,
    supergroups,
    has_k,
    has_p,
    splits,
    apply_temp,
    MAX_SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
    SAMPLE: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    k, p = _row_params(k_ptr, p_ptr, row, vocab, has_k, has_p)
    temp = tl.cast(1.0, tl.float32)
    if SAMPLE:
        _, temp = _row_temp(expanded_idx_mapping_ptr, temp_ptr, row)
        if (temp == 0.0) | ((k >= vocab) & (p >= 1.0)):
            return
    elif (k >= vocab) & (p >= 1.0):
        return
    row_ptr = logits_ptr + row.to(tl.int64) * stride
    level1_row = level1_ptr + row.to(tl.int64) * groups
    level2_row = level2_ptr + row.to(tl.int64) * supergroups
    with_sum = (p < 1.0) & (k >= vocab)
    offs = tl.arange(0, BLOCK)
    lo = split * chunk
    hi = tl.minimum(lo + chunk, vocab)
    row_max = -3.0e38
    row_sum = (lo * 0).to(tl.float64)
    for start in range(lo, hi, BLOCK):
        idx = start + offs
        x = _load_logit(row_ptr, idx, idx < vocab, temp, CUTOFF_NONE, apply_temp, False)
        group_max = tl.max(tl.reshape(x, [BLOCK // 16, 16]), 1)
        group = start // 16 + tl.arange(0, BLOCK // 16)
        tl.store(level1_row + group, group_max, mask=group < groups)
        supergroup = start // 256 + tl.arange(0, BLOCK // 256)
        supergroup_max = tl.max(tl.reshape(group_max, [BLOCK // 256, 16]), 1)
        tl.store(level2_row + supergroup, supergroup_max, mask=supergroup < supergroups)
        new_max = tl.maximum(row_max, tl.max(supergroup_max))
        if with_sum:
            rescale = tl.exp(row_max - new_max).to(tl.float64)
            row_sum = row_sum * rescale + tl.sum(tl.exp(x - new_max)).to(tl.float64)
        row_max = new_max
    program = row * MAX_SPLITS + split
    tl.store(stats_ptr + 2 * program, tl.cast(row_max, tl.float64))
    tl.store(stats_ptr + 2 * program + 1, row_sum)


@triton.jit(do_not_specialize=FILTER_INTS)
def _filter_kernel(
    logits_ptr,
    k_ptr,
    p_ptr,
    stride,
    level1_ptr,
    level2_ptr,
    stats_ptr,
    expanded_idx_mapping_ptr,
    temp_ptr,
    row_stats_ptr,
    state_ptr,
    kept_ptr,
    hist_ptr,
    scratch_ptr,
    window_ptr,
    found_ptr,
    more_ptr,
    span_ptr,
    above_ptr,
    tail_ptr,
    queue_ptr,
    sync_ptr,
    cutoff_ptr,
    fb_queue_ptr,
    fb_max_ptr,
    fb_idx_ptr,
    seeds_ptr,
    pos_ptr,
    sampled_ptr,
    rows,
    vocab,
    chunk,
    groups,
    supergroups,
    fchunk,
    has_k,
    has_p,
    splits,
    MAX_SPLITS: tl.constexpr,
    fsplits,
    HIST_ITEMS: tl.constexpr,
    SUPERGROUPS_P2: tl.constexpr,
    BLOCK: tl.constexpr,
    BINS: tl.constexpr,
    BIN_SCALE: tl.constexpr,
    ROUNDS: tl.constexpr,
    WINDOW: tl.constexpr,
    KEPT: tl.constexpr,
    SAMPLE: tl.constexpr,
    apply_temp,
    USE_FP64: tl.constexpr,
):
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    for row in range(pid, rows, programs):
        _select_row(
            logits_ptr,
            stride,
            level1_ptr,
            level2_ptr,
            stats_ptr,
            row_stats_ptr,
            state_ptr,
            kept_ptr,
            hist_ptr,
            scratch_ptr,
            span_ptr,
            above_ptr,
            tail_ptr,
            queue_ptr,
            sync_ptr,
            cutoff_ptr,
            fb_queue_ptr,
            expanded_idx_mapping_ptr,
            temp_ptr,
            seeds_ptr,
            pos_ptr,
            sampled_ptr,
            row,
            vocab,
            groups,
            supergroups,
            k_ptr,
            p_ptr,
            has_k,
            has_p,
            splits,
            MAX_SPLITS,
            SUPERGROUPS_P2,
            BINS,
            BIN_SCALE,
            KEPT,
            WINDOW,
            SAMPLE,
            apply_temp,
            USE_FP64,
        )
    _grid_sync(sync_ptr, programs)
    # Rounds of the histogram path: rows whose cut bins hold at most WINDOW logits are
    # masked and gathered by all programs, then one program per row sorts and cuts.
    # Others narrow their span for the next round, or are cut by one program.
    r = 0
    syncs = 1  # barriers so far
    hist_rows = tl.load(sync_ptr + 2, volatile=True)  # rows on the histogram path
    # Histogram, plan and gather go over the rows the select queued, so their items
    # spread over the programs wherever those rows sit in the batch.
    queued = hist_rows
    while hist_rows != 0:
        # Split those rows until there are about HIST_ITEMS items per program.
        hsplits = tl.minimum(MAX_SPLITS, tl.cdiv(HIST_ITEMS * programs, hist_rows))
        hchunk = tl.cdiv(tl.cdiv(vocab, hsplits), BLOCK) * BLOCK
        for item in range(pid, queued * hsplits, programs):
            row = tl.load(queue_ptr + item // hsplits, volatile=True)
            if tl.load(state_ptr + row, volatile=True) == HIST_C:
                k, _ = _row_params(k_ptr, p_ptr, row, vocab, has_k, has_p)
                temp = tl.cast(1.0, tl.float32)
                cutoff = tl.cast(CUTOFF_NONE, tl.int64)
                if SAMPLE:
                    _, temp = _row_temp(expanded_idx_mapping_ptr, temp_ptr, row)
                    cutoff = tl.load(cutoff_ptr + row, volatile=True)
                _histogram(
                    logits_ptr + row.to(tl.int64) * stride,
                    hist_ptr + row.to(tl.int64) * BINS,
                    span_ptr + 4 * row,
                    above_ptr + 4 * row,
                    tail_ptr + 2 * row,
                    tl.load(row_stats_ptr + 2 * row, volatile=True).to(tl.float32),
                    temp,
                    cutoff,
                    k < vocab,
                    r == 0,
                    item % hsplits * hchunk,
                    vocab,
                    hchunk,
                    BINS,
                    BIN_SCALE,
                    BLOCK,
                    SAMPLE,
                    apply_temp,
                )
        syncs += 1
        _grid_sync(sync_ptr, syncs * programs)
        next_rows = sync_ptr + 3 + r
        last = r + 1 == ROUNDS
        for i in range(pid, queued, programs):
            row = tl.load(queue_ptr + i, volatile=True)
            if tl.load(state_ptr + row, volatile=True) == HIST_C:
                k, p = _row_params(k_ptr, p_ptr, row, vocab, has_k, has_p)
                _plan_row(
                    hist_ptr + tl.cast(row, tl.int64) * BINS,
                    state_ptr + row,
                    window_ptr + 4 * row,
                    found_ptr + row,
                    more_ptr + 2 * row,
                    span_ptr + 4 * row,
                    above_ptr + 4 * row,
                    tail_ptr + 2 * row,
                    next_rows,
                    sync_ptr + 3 + ROUNDS + r,
                    k,
                    p,
                    tl.load(row_stats_ptr + 2 * row, volatile=True).to(tl.float32),
                    tl.load(row_stats_ptr + 2 * row + 1, volatile=True),
                    vocab,
                    r == 0,
                    last,
                    BINS,
                    BIN_SCALE,
                    WINDOW,
                )
        syncs += 1
        _grid_sync(sync_ptr, syncs * programs)
        # Rows to gather or cut (else the round skips these phases), and for next round.
        cut_rows = tl.load(sync_ptr + 3 + ROUNDS + r, volatile=True)
        next_hist_rows = tl.load(next_rows, volatile=True)
        for item in range(pid, tl.where(cut_rows != 0, queued * hsplits, 0), programs):
            row = tl.load(queue_ptr + item // hsplits, volatile=True)
            if tl.load(state_ptr + row, volatile=True) == GATHER_C:
                temp = tl.cast(1.0, tl.float32)
                cutoff = tl.cast(CUTOFF_NONE, tl.int64)
                if SAMPLE:
                    _, temp = _row_temp(expanded_idx_mapping_ptr, temp_ptr, row)
                    cutoff = tl.load(cutoff_ptr + row, volatile=True)
                _gather_part(
                    logits_ptr + row.to(tl.int64) * stride,
                    scratch_ptr + row.to(tl.int64) * WINDOW,
                    found_ptr + row,
                    more_ptr + 2 * row,
                    tl.load(row_stats_ptr + 2 * row, volatile=True).to(tl.float32),
                    temp,
                    cutoff,
                    window_ptr + 4 * row,
                    span_ptr + 4 * row,
                    r == 0,
                    item % hsplits * hchunk,
                    vocab,
                    hchunk,
                    BINS,
                    BIN_SCALE,
                    WINDOW,
                    BLOCK,
                    SAMPLE,
                    apply_temp,
                )
        if cut_rows != 0:
            syncs += 1
            _grid_sync(sync_ptr, syncs * programs)
        for row in range(pid, tl.where(cut_rows != 0, rows, 0), programs):
            state = tl.load(state_ptr + row, volatile=True)
            if (state == ALONE_C) | (state == GATHER_C):
                k, p = _row_params(k_ptr, p_ptr, row, vocab, has_k, has_p)
                temp = tl.cast(1.0, tl.float32)
                cutoff = tl.cast(CUTOFF_NONE, tl.int64)
                if SAMPLE:
                    _, temp = _row_temp(expanded_idx_mapping_ptr, temp_ptr, row)
                    cutoff = tl.load(cutoff_ptr + row, volatile=True)
                _resolve_row(
                    logits_ptr + tl.cast(row, tl.int64) * stride,
                    hist_ptr + tl.cast(row, tl.int64) * BINS,
                    scratch_ptr + tl.cast(row, tl.int64) * WINDOW,
                    state_ptr + row,
                    cutoff_ptr + row,
                    span_ptr + 4 * row,
                    above_ptr + 4 * row,
                    tail_ptr + 2 * row,
                    row_stats_ptr + 2 * row,
                    temp,
                    cutoff,
                    k,
                    p,
                    vocab,
                    last,
                    state == GATHER_C,
                    tl.load(found_ptr + row, volatile=True),
                    more_ptr + 2 * row,
                    window_ptr + 4 * row,
                    BINS,
                    BIN_SCALE,
                    WINDOW,
                    BLOCK,
                    SAMPLE,
                    apply_temp,
                )
        if cut_rows != 0:
            syncs += 1
            _grid_sync(sync_ptr, syncs * programs)
        r += 1
        hist_rows = next_hist_rows
    if SAMPLE:
        fb_rows = tl.load(sync_ptr + FALLBACK_SLOT, volatile=True)
        if fb_rows != 0:
            fb_splits = tl.minimum(MAX_SPLITS, tl.cdiv(programs, fb_rows))
            fb_chunk = tl.cdiv(tl.cdiv(vocab, fb_splits), BLOCK) * BLOCK
            for item in range(pid, fb_rows * fb_splits, programs):
                row = tl.load(fb_queue_ptr + item // fb_splits, volatile=True)
                split = item % fb_splits
                _sample_fallback_split(
                    logits_ptr + row.to(tl.int64) * stride,
                    fb_max_ptr + row.to(tl.int64) * MAX_SPLITS + split,
                    fb_idx_ptr + row.to(tl.int64) * MAX_SPLITS + split,
                    expanded_idx_mapping_ptr,
                    temp_ptr,
                    seeds_ptr,
                    pos_ptr,
                    tl.load(cutoff_ptr + row, volatile=True),
                    row,
                    split * fb_chunk,
                    vocab,
                    fb_chunk,
                    BLOCK,
                    apply_temp,
                    USE_FP64,
                )
            syncs += 1
            _grid_sync(sync_ptr, syncs * programs)
            for i in range(pid, fb_rows, programs):
                row = tl.load(fb_queue_ptr + i, volatile=True)
                _reduce_fallback_row(
                    fb_max_ptr + row.to(tl.int64) * MAX_SPLITS,
                    fb_idx_ptr + row.to(tl.int64) * MAX_SPLITS,
                    sampled_ptr + row,
                    fb_splits,
                    MAX_SPLITS,
                )
    else:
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


@triton.jit
def _select_row(
    logits_ptr,
    stride,
    level1_ptr,
    level2_ptr,
    stats_ptr,
    row_stats_ptr,
    state_ptr,
    kept_ptr,
    hist_ptr,
    scratch_ptr,
    span_ptr,
    above_ptr,
    tail_ptr,
    queue_ptr,
    sync_ptr,
    cutoff_ptr,
    fb_queue_ptr,
    expanded_idx_mapping_ptr,
    temp_ptr,
    seeds_ptr,
    pos_ptr,
    sampled_ptr,
    row,
    vocab,
    groups,
    supergroups,
    k_ptr,
    p_ptr,
    has_k,
    has_p,
    splits,
    MAX_SPLITS: tl.constexpr,
    SUPERGROUPS_P2: tl.constexpr,
    BINS: tl.constexpr,
    BIN_SCALE: tl.constexpr,
    KEPT: tl.constexpr,
    WINDOW: tl.constexpr,
    SAMPLE: tl.constexpr,
    apply_temp,
    USE_FP64: tl.constexpr,
):
    k, p = _row_params(k_ptr, p_ptr, row, vocab, has_k, has_p)
    no_k = k >= vocab
    req_idx = tl.cast(0, tl.int64)
    temp = tl.cast(1.0, tl.float32)
    if SAMPLE:
        req_idx, temp = _row_temp(expanded_idx_mapping_ptr, temp_ptr, row)
        noop = (temp == 0.0) | (no_k & (p >= 1.0))
    else:
        noop = no_k & (p >= 1.0)
    resolved = noop
    kept = -1
    if noop:
        if SAMPLE:
            tl.store(cutoff_ptr + row, tl.cast(CUTOFF_NONE, tl.int64))
            fb_slot = tl.atomic_add(
                sync_ptr + FALLBACK_SLOT, 1, sem="relaxed", scope="gpu"
            )
            tl.store(fb_queue_ptr + fb_slot, row)
    else:
        row_max, row_sum = _row_stats(stats_ptr, row, splits, MAX_SPLITS)
        tl.store(row_stats_ptr + 2 * row, row_max.to(tl.float64))
        tl.store(row_stats_ptr + 2 * row + 1, row_sum)
        kept_row = kept_ptr + row.to(tl.int64) * KEPT
        args = (
            logits_ptr + row.to(tl.int64) * stride,
            level1_ptr + row.to(tl.int64) * groups,
            kept_row,
            level2_ptr + row.to(tl.int64) * supergroups,
            scratch_ptr + row.to(tl.int64) * WINDOW,
            supergroups,
            k,
            p,
            row_max,
            row_sum,
            temp,
            vocab,
            groups,
        )
        # Top-p only rows try one tier: each tier's code is fetched cold, and a second
        # one costs about as much as the fallback saves.
        if k <= 32:
            resolved, kept = _tier(*args, 32, SUPERGROUPS_P2, apply_temp)
        if (not resolved) & (k <= 64):
            resolved, kept = _tier(*args, 64, SUPERGROUPS_P2, apply_temp)
        if (not resolved) & (no_k | (k <= 128)):
            resolved, kept = _tier(*args, 128, SUPERGROUPS_P2, apply_temp)
        if (not resolved) & (k <= 256):
            resolved, kept = _tier(*args, 256, SUPERGROUPS_P2, apply_temp)
        if resolved:
            if SAMPLE:
                seed = tl.load(seeds_ptr + req_idx)
                pos = tl.load(pos_ptr + row)
                sampled = _sample_kept_row(
                    kept_row, kept, seed, pos, temp, KEPT, USE_FP64
                )
                tl.store(sampled_ptr + row, sampled)
        else:
            _start_span(
                hist_ptr + row.to(tl.int64) * BINS,
                span_ptr + 4 * row,
                above_ptr + 4 * row,
                tail_ptr + 2 * row,
                row_max,
                LOWEST,
                BIN_SCALE,
                0.0,
                BINS,
            )
            slot = tl.atomic_add(sync_ptr + 2, 1, sem="relaxed", scope="gpu")
            tl.store(queue_ptr + slot, row)
            if SAMPLE:
                tl.store(cutoff_ptr + row, tl.cast(CUTOFF_NONE, tl.int64))
                fb_slot = tl.atomic_add(
                    sync_ptr + FALLBACK_SLOT, 1, sem="relaxed", scope="gpu"
                )
                tl.store(fb_queue_ptr + fb_slot, row)
    tl.store(state_ptr + row, tl.where(noop, NOOP_C, tl.where(resolved, kept, HIST_C)))


@triton.jit
def _start_span(
    hist_row,
    span_row,
    above_row,
    tail_row,
    top,
    floor,
    scale,
    flag,
    BINS: tl.constexpr,
):
    """Queue the row for a histogram round over its logits from top down to floor."""
    tl.store(span_row, top)
    tl.store(span_row + 1, floor)
    tl.store(span_row + 2, scale)
    tl.store(span_row + 3, flag)
    tl.store(above_row + tl.arange(0, 4), tl.zeros([4], tl.float64))
    tl.store(tail_row, -float("inf"))
    tl.store(tail_row + 1, float("inf"))
    tl.debug_barrier()  # this program may just have read the old histogram
    tl.store(hist_row + tl.arange(0, BINS), tl.zeros([BINS], tl.int32))


@triton.jit(noinline=True)  # a call instead of 4 inlined copies: compiles much faster
def _tier(
    row_ptr,
    level1_row,
    kept_row,
    level2_row,
    scratch,
    supergroups,
    k,
    p,
    row_max,
    row_sum,
    temp,
    vocab,
    groups,
    C: tl.constexpr,
    SUPERGROUPS_P2: tl.constexpr,
    apply_temp,
):
    """Store the kept keys if the row's best C logits decide the cutoff, return whether
    they did and how many are kept.
    Each level (supergroup maxima, group maxima, logits) picks the at most C items in
    its best bins that hold at least need: they hold the best need items of the next
    level. Histograms and one sort of C keep the code small (it runs cold, once per
    row)."""
    use_k = k < vocab
    use_p = p < 1.0
    need = tl.where(use_k, k, C // 2)  # top-p only: room for crowded bins at the cut
    s = tl.arange(0, SUPERGROUPS_P2)
    in_row = s < supergroups
    level2 = tl.load(level2_row + s, mask=in_row, other=-float("inf"), volatile=True)
    ok, top2, count2 = _pick(level2, s, in_row, need, row_max, scratch, C)
    rank = tl.arange(0, C)
    group = tl.reshape(top2[:, None] * 16 + tl.arange(0, 16)[None, :], [C * 16])
    in_row = tl.reshape(
        (rank < count2)[:, None] & (tl.arange(0, 16) >= 0)[None, :], [C * 16]
    ) & (group < groups)
    level1 = tl.load(
        level1_row + group, mask=in_row, other=-float("inf"), volatile=True
    )
    ok1, top1, count1 = _pick(level1, group, in_row, need, row_max, scratch + C, C)
    index = tl.reshape(top1[:, None] * 16 + tl.arange(0, 16)[None, :], [C * 16])
    in_row = tl.reshape(
        (rank < count1)[:, None] & (tl.arange(0, 16) >= 0)[None, :], [C * 16]
    ) & (index < vocab)
    x = _load_logit(row_ptr, index, in_row, temp, CUTOFF_NONE, apply_temp, False)
    ok0, top0, count0 = _pick(x, index, in_row, need, row_max, scratch + 2 * C, C)
    ok = ok & ok1 & ok0
    valid = rank < count0
    xs = _load_logit(row_ptr, top0, valid, temp, CUTOFF_NONE, apply_temp, False)
    # Every logit in the picked bins, in exact order (logit descending, then index).
    top = tl.sort(tl.where(valid, _key(xs, top0), 0x7FFFFFFFFFFFFFFF))
    value = _key_value(top)
    keep = valid & (rank < k)
    if use_p:
        best = tl.max(tl.where(valid, value, -float("inf")))
        weight = tl.where(keep, tl.exp(value - best), 0.0)
        kept_mass = tl.sum(weight)
        total = tl.where(
            use_k, kept_mass, row_sum.to(tl.float32) * tl.exp(row_max - best)
        )
        keep = keep & (tl.cumsum(weight, 0) - weight < p * total)
        # A refined pick is complete only for the best need logits.
        nucleus = tl.sum(keep.to(tl.int32))
        ok = ok & (use_k | ((kept_mass >= p * total) & (nucleus <= need)))
    tl.store(kept_row + rank, top, mask=keep & ok)
    return ok, tl.sum(keep.to(tl.int32))


@triton.jit
def _pick(values, items, mask, need, row_max, slots, C: tl.constexpr):
    """The items in the best bins (1/32 nat below the row max, the last bin refined over
    its own value range if crowded) that hold at least need of them, if at most C:
    whether they fit, the items (compacted through slots) and their count. With fewer
    than need finite items, they are all picked."""
    j = tl.arange(0, 512)
    b = _bin(values, row_max, 32.0, 512)
    hist = tl.histogram(b, 512, mask=mask)
    cum = tl.cumsum(hist, 0)
    last = tl.min(tl.where(cum >= need, j, 511))
    count = tl.sum(tl.where(j == last, cum, 0))
    take = mask & (b <= last)
    finite = mask & (values > -float("inf"))
    num_finite = tl.sum(finite.to(tl.int32))
    if num_finite < need:  # the cut falls on -inf (masked logits): every finite item
        count = num_finite
        take = finite
    elif count > C:  # crowded bin (or the open last one): refine it
        above = count - tl.sum(tl.where(j == last, hist, 0))
        inside = mask & (b == last)
        top = tl.max(tl.where(inside, values, -float("inf")))
        low = tl.min(tl.where(inside & (values > -float("inf")), values, float("inf")))
        scale = 511.0 / tl.maximum(top - low, 1e-30)
        b2 = tl.minimum((top - values) * scale, 511.0).to(tl.int32)
        cum2 = tl.cumsum(tl.histogram(b2, 512, mask=inside), 0)
        last2 = tl.min(tl.where(above + cum2 >= need, j, 511))
        count = above + tl.sum(tl.where(j == last2, cum2, 0))
        take = mask & ((b < last) | (inside & (b2 <= last2)))
    pos = tl.cumsum(take.to(tl.int32), 0) - 1
    tl.store(slots + pos, items.to(tl.int32), mask=take & (pos < C))
    tl.debug_barrier()
    rank = tl.arange(0, C)
    picked = tl.load(slots + rank, mask=rank < count, other=0)
    tl.debug_barrier()
    fits = (num_finite < need) | ((count >= need) & (count <= C))
    return fits, picked, count


@triton.jit
def _bin(x, top, scale, BINS: tl.constexpr):
    """Histogram bin of a logit: bins of 1/scale nats below top, the last bin holds
    everything further down (and -inf)."""
    return tl.minimum((top - x) * scale, BINS - 1.0).to(tl.int32)


@triton.jit(noinline=True)
def _histogram(
    row_ptr,
    hist_row,
    span_row,
    above_row,
    tail_row,
    row_max,
    temp,
    cutoff,
    use_k,
    first,
    lo,
    vocab,
    chunk,
    BINS: tl.constexpr,
    BIN_SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
    SAMPLE: tl.constexpr,
    apply_temp,
):
    """Add the chunk's finite logits in the row's span to its histogram. A narrowed span
    also adds the exact count and mass of the logits above it, and the mass below it.
    The first span of a top-k row also tracks its last bin's range."""
    top, floor, scale, _ = _span(span_row, row_max, first, BIN_SCALE)
    offs = tl.arange(0, BLOCK)
    hi = tl.minimum(lo + chunk, vocab)
    counts = tl.zeros([BINS], tl.int32)
    if first:  # the first span: every finite logit is in it
        x_next = _load_logit(
            row_ptr, lo + offs, lo + offs < hi, temp, CUTOFF_NONE, apply_temp, False
        )
        for start in range(lo, hi, BLOCK):
            idx = start + offs
            x = x_next
            x_next = _load_logit(
                row_ptr,
                idx + BLOCK,
                idx + BLOCK < hi,
                temp,
                CUTOFF_NONE,
                apply_temp,
                False,
            )
            # Finite as the gather bins them (NaN below the floor, as -inf).
            counts += tl.histogram(_bin(x, top, scale, BINS), BINS, mask=x >= LOWEST)
        if use_k:
            _track_tail(
                row_ptr, tail_row, top, scale, temp, lo, hi, BINS, BLOCK, apply_temp
            )
    else:
        n_above = tl.zeros([BLOCK], tl.int32)
        m_above = tl.zeros([BLOCK], tl.float32)
        m_below = tl.zeros([BLOCK], tl.float32)
        x_next = _load_logit(
            row_ptr, lo + offs, lo + offs < hi, temp, cutoff, apply_temp, SAMPLE
        )
        for start in range(lo, hi, BLOCK):
            idx = start + offs
            x = x_next
            x_next = _load_logit(
                row_ptr,
                idx + BLOCK,
                idx + BLOCK < hi,
                temp,
                cutoff,
                apply_temp,
                SAMPLE,
            )
            b = _span_bin(x, top, floor, scale, BINS)
            counts += tl.histogram(b, BINS, mask=(idx < hi) & (b >= 0) & (b < BINS))
            up = (idx < hi) & (b < 0)
            n_above += up.to(tl.int32)
            m_above += tl.where(up, tl.exp(x - row_max), 0.0)
            m_below += tl.where((idx < hi) & (b > BINS), tl.exp(x - row_max), 0.0)
        n = tl.sum(n_above).to(tl.float64)
        tl.atomic_add(above_row, n, sem="relaxed", scope="gpu")
        m = tl.sum(m_above).to(tl.float64)
        tl.atomic_add(above_row + 1, m, sem="relaxed", scope="gpu")
        m = tl.sum(m_below).to(tl.float64)
        tl.atomic_add(above_row + 2, m, sem="relaxed", scope="gpu")
    tl.atomic_add(
        hist_row + tl.arange(0, BINS),
        counts,
        mask=counts > 0,
        sem="relaxed",
        scope="gpu",
    )


@triton.jit
def _track_tail(
    row_ptr,
    tail_row,
    top,
    scale,
    temp,
    lo,
    hi,
    BINS: tl.constexpr,
    BLOCK: tl.constexpr,
    apply_temp,
):
    """Update the best logit in the first span's open last bin and the lowest finite
    logit with the chunk's. A pass of its own, so that the histogram's stays lean."""
    offs = tl.arange(0, BLOCK)
    tail = tl.full([BLOCK], -float("inf"), tl.float32)
    low = tl.full([BLOCK], float("inf"), tl.float32)
    for start in range(lo, hi, BLOCK):
        idx = start + offs
        x = _load_logit(row_ptr, idx, idx < hi, temp, CUTOFF_NONE, apply_temp, False)
        finite = x > -float("inf")
        tail = tl.maximum(
            tail, tl.where(finite & (_bin(x, top, scale, BINS) == BINS - 1), x, tail)
        )
        low = tl.minimum(low, tl.where(finite, x, low))
    tl.atomic_max(tail_row, tl.max(tail), sem="relaxed", scope="gpu")
    tl.atomic_min(tail_row + 1, tl.min(low), sem="relaxed", scope="gpu")


@triton.jit
def _span(span_row, row_max, first, BIN_SCALE: tl.constexpr):
    """The row's span (top, floor, scale, flag): every logit below the row max in the
    first round."""
    top = row_max
    floor = row_max * 0.0 + LOWEST
    scale = row_max * 0.0 + BIN_SCALE
    flag = row_max * 0.0
    if not first:
        top = tl.load(span_row, volatile=True)
        floor = tl.load(span_row + 1, volatile=True)
        scale = tl.load(span_row + 2, volatile=True)
        flag = tl.load(span_row + 3, volatile=True)
    return top, floor, scale, flag


@triton.jit
def _span_bin(x, top, floor, scale, BINS: tl.constexpr):
    """Bin of a logit in a span: -1 above it, BINS + 1 below it or NaN (BINS is no
    bin)."""
    b = _bin(x, top, scale, BINS)
    return tl.where(x > top, -1, tl.where(x >= floor, b, BINS + 1))


@triton.jit(noinline=True)
def _plan_row(
    hist_row,
    state_row,
    window_row,
    found_row,
    more_row,
    span_row,
    above_row,
    tail_row,
    next_rows,
    cut_rows,
    k,
    p,
    row_max,
    row_sum,
    vocab,
    first,
    last,
    BINS: tl.constexpr,
    BIN_SCALE: tl.constexpr,
    WINDOW: tl.constexpr,
):
    """From the histogram of the row's span: bin kb holds the k-th logit, bins lo to hi
    the top-p cut (mass bounds from the bin edges, the top-k mass bounded through bin
    kb). If the window and bin kb hold at most WINDOW logits, the row is gathered by
    every program. Else the row narrows its span to them for the next round (to bin kb
    first if it lies apart), or one program cuts it.
    Two levels: sums over blocks of F bins, then the bins of the one block that holds
    each cut."""
    F: tl.constexpr = 128 if BINS >= 128 else BINS
    NC: tl.constexpr = BINS // F
    top, floor, scale, flag = _span(span_row, row_max, first, BIN_SCALE)
    p_row = p
    k, p = _flagged(k, p, vocab, flag)
    use_k = k < vocab
    use_p = p < 1.0
    # Exact count and mass above the span (and mass below), in the first round none.
    # Masses are in units of exp(top - row max).
    unit = tl.exp(row_max - top)
    mass_up = unit * 0.0
    mass_down = mass_up
    if not first:
        k -= tl.load(above_row, volatile=True).to(tl.int32)
        mass_up = tl.load(above_row + 1, volatile=True).to(tl.float32) * unit
        mass_down = tl.load(above_row + 2, volatile=True).to(tl.float32) * unit
    floor_w = tl.exp(floor - top)
    c = tl.arange(0, NC)
    j = c[:, None] * F + tl.arange(0, F)[None, :]
    counts = tl.load(hist_row + j, volatile=True)
    per_block = tl.sum(counts, 1)
    before = tl.cumsum(per_block, 0) - per_block  # logits in the blocks above
    total = tl.sum(per_block)
    if use_k & (k > total):  # fewer finite logits than k: they all stay
        k = total
    kb = BINS  # no k cut
    if use_k:
        block = tl.min(tl.where(before + per_block >= k, c, NC - 1))
        kb = _find(
            hist_row,
            block,
            tl.sum(tl.where(c == block, before, 0)).to(tl.float32),
            k.to(tl.float32),
            0,
            F,
            BINS,
            scale,
            floor_w,
        )
    lo = tl.minimum(kb, BINS - 1)
    hi = lo
    upper = tl.zeros([NC], tl.float32)
    lower = upper
    total_lo = row_sum.to(tl.float32) * unit
    total_hi = total_lo
    if use_p:
        upper = tl.sum(_weights(counts, j, 1, BINS, scale, floor_w), 1)
        lower = tl.sum(_weights(counts, j, 2, BINS, scale, floor_w), 1)
        if use_k:  # the top-k mass: bins above kb, and the best of bin kb
            need = (k - _above(hist_row, before, total, kb, F, NC, BINS)).to(tl.float32)
            least = tl.where(kb == BINS - 1, floor_w, tl.exp(-(kb + 1.0) / scale))
            total_lo = (
                mass_up
                + _mass_above(hist_row, lower, kb, 2, F, NC, BINS, scale, floor_w)
                + need * least
            )
            total_hi = (
                mass_up
                + _mass_above(hist_row, upper, kb, 1, F, NC, BINS, scale, floor_w)
                + need * tl.exp(-kb / scale)
            )
        lo = _reach(
            hist_row,
            upper,
            p * total_lo * (1 - MASS_SLACK) - mass_up,
            1,
            F,
            NC,
            BINS,
            scale,
            floor_w,
        )
        hi = tl.minimum(
            _reach(
                hist_row,
                lower,
                p * total_hi * (1 + MASS_SLACK) - mass_up,
                2,
                F,
                NC,
                BINS,
                scale,
                floor_w,
            ),
            kb,
        )
        lo = tl.minimum(lo, hi)
    apart = use_k & (kb > hi)
    above_lo = _above(hist_row, before, total, lo, F, NC, BINS)
    after_hi = _above(hist_row, before, total, hi + 1, F, NC, BINS)
    at_kb = _above(hist_row, before, total, kb, F, NC, BINS)
    in_kb = _above(hist_row, before, total, kb + 1, F, NC, BINS) - at_kb
    n = after_hi - above_lo + tl.where(apart, in_kb, 0)
    between = tl.where(apart, at_kb - after_hi, 0)
    if (n > WINDOW) & use_p & (use_k == 0):
        # A top-p row's exact mass in the span also bounds the mass below each bin.
        inside = total_lo - mass_up - mass_down
        up_all = tl.sum(upper)
        slack = MASS_SLACK * up_all
        target = p * total_hi * (1 + MASS_SLACK) - mass_up - inside + up_all + slack
        hi = tl.minimum(
            hi, _reach(hist_row, upper, target, 1, F, NC, BINS, scale, floor_w)
        )
        target = (
            p * total_lo * (1 - MASS_SLACK) - mass_up - inside + tl.sum(lower) - slack
        )
        lo = tl.maximum(
            lo, _reach(hist_row, lower, target, 2, F, NC, BINS, scale, floor_w)
        )
        lo = tl.minimum(lo, hi)
        above_lo = _above(hist_row, before, total, lo, F, NC, BINS)
        after_hi = _above(hist_row, before, total, hi + 1, F, NC, BINS)
        n = after_hi - above_lo
    # The bins to narrow to: bin kb alone if it lies apart (its top-k is cut first).
    first_bin = tl.where(apart, kb, lo)
    last_bin = tl.where(apart, kb, hi)
    if first & use_k & (k == total) & (use_p == 0):  # every finite logit stays
        tl.store(state_row, SELF_C)
    elif n <= WINDOW:
        # Position of the k-th logit among the gathered ones, in key order.
        k_at = k - 1 - above_lo - between
        _gather_window(
            window_row, found_row, more_row, state_row, lo, hi, kb, k_at, WINDOW
        )
        tl.atomic_add(cut_rows, 1, sem="relaxed", scope="gpu")
        if (flag == K_FIRST) & (p_row < 1.0) & (last == 0):  # its top-p: next round
            tl.atomic_add(next_rows, 1, sem="relaxed", scope="gpu")
    elif last:
        tl.store(state_row, ALONE_C)
        tl.atomic_add(cut_rows, 1, sem="relaxed", scope="gpu")
    elif apart & (in_kb <= WINDOW):
        tl.store(span_row + 3, K_FIRST * 1.0)
        k_at = k - 1 - at_kb
        _gather_window(
            window_row, found_row, more_row, state_row, kb, kb, kb, k_at, WINDOW
        )
        tl.atomic_add(cut_rows, 1, sem="relaxed", scope="gpu")
        tl.atomic_add(next_rows, 1, sem="relaxed", scope="gpu")  # its top-p
    else:
        new_top = top - (first_bin - 0.5) / scale  # half a bin wider on each side
        new_floor = top - (last_bin + 1.5) / scale
        new_scale = BINS / (new_top - new_floor)
        if (last_bin == BINS - 1) & (floor == LOWEST):
            # The cuts may lie in the open last bin, so the span stays open below: the
            # same bins, from the first bin down (the mass above becomes exact). A top-k
            # cut there starts at the bin's best logit, and spans down to the lowest
            # finite logit if near enough.
            new_floor = floor
            new_scale = scale
            tail = tl.load(tail_row, volatile=True)
            low = tl.load(tail_row + 1, volatile=True)
            if tail >= low:  # tracked (a top-k cut)
                if first_bin == BINS - 1:
                    new_top = tl.minimum(new_top, tail)
                if new_top - low <= TAIL_RANGE:
                    new_floor = low
                    new_scale = BINS / tl.maximum(new_top - low, 1e-30)
        tl.atomic_add(next_rows, 1, sem="relaxed", scope="gpu")
        _start_span(
            hist_row,
            span_row,
            above_row,
            tail_row,
            new_top,
            new_floor,
            new_scale,
            tl.where(apart, K_FIRST * 1.0, flag),
            BINS,
        )


@triton.jit
def _flagged(k, p, vocab, flag):
    """The k and p of a row's current cut."""
    return tl.where(flag == P_AFTER_K, vocab, k), tl.where(flag == K_FIRST, 1.0, p)


@triton.jit
def _gather_window(
    window_row, found_row, more_row, state_row, lo, hi, kb, k_at, WINDOW: tl.constexpr
):
    """Queue the row's window (bins lo to hi, and bin kb) for the gather pass."""
    tl.store(window_row, lo)
    tl.store(window_row + 1, hi)
    tl.store(window_row + 2, kb)
    tl.store(window_row + 3, tl.minimum(k_at, WINDOW))
    tl.store(found_row, 0)
    tl.store(more_row, 0.0)
    tl.store(more_row + 1, 0.0)
    tl.store(state_row, GATHER_C)


@triton.jit
def _weights(counts, j, KIND: tl.constexpr, BINS: tl.constexpr, scale, floor_w):
    """Per bin: the count (KIND 0), or bounds of its mass relative to the span's top,
    from above (1) or below (2, the last bin bounded by the span's floor)."""
    c = counts.to(tl.float32)
    if KIND == 1:
        c = c * tl.exp(-j / scale)
    if KIND == 2:
        c = tl.where(j == BINS - 1, c * floor_w, c * tl.exp(-(j + 1.0) / scale))
    return c


@triton.jit
def _find(
    hist_row,
    block,
    before,
    target,
    KIND: tl.constexpr,
    F: tl.constexpr,
    BINS: tl.constexpr,
    scale,
    floor_w,
):
    """The first bin of the block where the running weight, from before, reaches target
    (else the block's last bin)."""
    j = block * F + tl.arange(0, F)
    w = _weights(tl.load(hist_row + j, volatile=True), j, KIND, BINS, scale, floor_w)
    return tl.min(tl.where(before + tl.cumsum(w, 0) >= target, j, block * F + F - 1))


@triton.jit
def _reach(
    hist_row,
    per_block,
    target,
    KIND: tl.constexpr,
    F: tl.constexpr,
    NC: tl.constexpr,
    BINS: tl.constexpr,
    scale,
    floor_w,
):
    """The first bin where the running weight reaches target (else the last bin)."""
    c = tl.arange(0, NC)
    before = tl.cumsum(per_block, 0) - per_block
    block = tl.min(tl.where(before + per_block >= target, c, NC - 1))
    return _find(
        hist_row,
        block,
        tl.sum(tl.where(c == block, before, 0.0)),
        target,
        KIND,
        F,
        BINS,
        scale,
        floor_w,
    )


@triton.jit
def _above(
    hist_row, before, total, at, F: tl.constexpr, NC: tl.constexpr, BINS: tl.constexpr
):
    """Logits in the bins before bin at (at most BINS)."""
    block = tl.minimum(at, BINS - 1) // F
    f = tl.arange(0, F)
    fine = tl.load(
        hist_row + block * F + f, mask=f < at - block * F, other=0, volatile=True
    )
    inside = tl.sum(tl.where(tl.arange(0, NC) == block, before, 0)) + tl.sum(fine)
    return tl.where(at >= BINS, total, inside)


@triton.jit
def _mass_above(
    hist_row,
    per_block,
    at,
    KIND: tl.constexpr,
    F: tl.constexpr,
    NC: tl.constexpr,
    BINS: tl.constexpr,
    scale,
    floor_w,
):
    """Bound of the mass in the bins before bin at."""
    block = tl.minimum(at, BINS - 1) // F
    j = block * F + tl.arange(0, F)
    w = _weights(tl.load(hist_row + j, volatile=True), j, KIND, BINS, scale, floor_w)
    inside = tl.sum(tl.where(tl.arange(0, NC) < block, per_block, 0.0)) + tl.sum(
        tl.where(j < at, w, 0.0)
    )
    return tl.where(at >= BINS, tl.sum(per_block), inside)


@triton.jit(noinline=True)
def _gather_part(
    row_ptr,
    scratch,
    found_row,
    more_row,
    row_max,
    temp,
    cutoff,
    window_row,
    span_row,
    first,
    start_at,
    vocab,
    chunk,
    BINS: tl.constexpr,
    BIN_SCALE: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
    SAMPLE: tl.constexpr,
    apply_temp,
):
    """One split's share of the window pass: -inf over the bins below the window (but
    bin kb), the indices of the window and of bin kb gathered, and the mass of the bins
    above the window and of those between it and bin kb."""
    lo = tl.load(window_row, volatile=True)
    hi = tl.load(window_row + 1, volatile=True)
    kb = tl.load(window_row + 2, volatile=True)
    top, floor, scale, _ = _span(span_row, row_max, first, BIN_SCALE)
    offs = tl.arange(0, BLOCK)
    end = tl.minimum(start_at + chunk, vocab)
    above = tl.zeros([BLOCK], tl.float32)
    between = tl.zeros([BLOCK], tl.float32)
    # The next block is loaded before this one is processed: its layout conversions sync
    # the warps, which would otherwise expose the load latency once per block.
    x_next = _load_logit(
        row_ptr,
        start_at + offs,
        start_at + offs < end,
        temp,
        cutoff,
        apply_temp,
        SAMPLE,
    )
    for start in range(start_at, end, BLOCK):
        idx = start + offs
        valid = idx < end
        x = x_next
        x_next = _load_logit(
            row_ptr,
            idx + BLOCK,
            idx + BLOCK < end,
            temp,
            cutoff,
            apply_temp,
            SAMPLE,
        )
        b = _span_bin(x, top, floor, scale, BINS)
        weight = tl.exp(x - row_max)
        above += tl.where(valid & (b < lo), weight, 0.0)
        between += tl.where(valid & (b > hi) & (b < kb), weight, 0.0)
        hit = valid & (((b >= lo) & (b <= hi)) | (b == kb))
        if GATHER_SCAN:  # one atomic per block (ROCm serializes them per address)
            hits = hit.to(tl.int32)
            pos = tl.cumsum(hits, 0) - 1
            if tl.sum(hits) > 0:
                pos += tl.atomic_add(
                    found_row, tl.sum(hits), sem="relaxed", scope="gpu"
                )
        else:  # one slot per hit: no block-wide scan, so warps never wait on each other
            pos = tl.atomic_add(
                found_row + offs * 0, 1, mask=hit, sem="relaxed", scope="gpu"
            )
        # The index alone: each scattered tensor costs layout conversions. The gathered
        # logits keep their values (bin kb's are masked by the cut).
        tl.store(scratch + pos, idx, mask=hit & (pos < WINDOW))
        if not SAMPLE:
            below = valid & (b > hi) & (b != kb) & (x > -float("inf"))
            tl.store(row_ptr + idx, -float("inf"), mask=below)
    tl.atomic_add(more_row, tl.sum(above).to(tl.float64), sem="relaxed", scope="gpu")
    tl.atomic_add(
        more_row + 1, tl.sum(between).to(tl.float64), sem="relaxed", scope="gpu"
    )


@triton.jit(noinline=True)
def _resolve_row(
    row_ptr,
    hist_row,
    scratch,
    state_row,
    cutoff_row,
    span_row,
    above_row,
    tail_row,
    stats_row,
    temp,
    cutoff,
    k,
    p,
    vocab,
    last,
    gathered,
    found,
    more_row,
    window_row,
    BINS: tl.constexpr,
    BIN_SCALE: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
    SAMPLE: tl.constexpr,
    apply_temp,
):
    """A gathered row: the exact cut among its window, which masks the row (after a
    top-k cut, the top-p cut is queued over the kept mass). Else one program cuts the
    row by radix select."""
    row_max = tl.load(stats_row, volatile=True).to(tl.float32)
    row_sum = tl.load(stats_row + 1, volatile=True)
    flag = tl.load(span_row + 3, volatile=True)
    if gathered:
        k_cut, p_cut = _flagged(k, p, vocab, flag)
        args = (
            row_ptr,
            scratch,
            cutoff_row,
            found,
            tl.load(more_row, volatile=True),
            tl.load(more_row + 1, volatile=True),
            tl.load(window_row + 3, volatile=True),
            k_cut,
            p_cut,
            row_max,
            row_sum,
            temp,
            cutoff,
            vocab,
            flag == K_FIRST,
        )
        if found <= 512:
            kept = _cut_window(*args, 512, WINDOW, SAMPLE, apply_temp)
        elif found <= 1024:
            kept = _cut_window(*args, 1024, WINDOW, SAMPLE, apply_temp)
        elif found <= 2048:
            kept = _cut_window(*args, 2048, WINDOW, SAMPLE, apply_temp)
        else:
            kept = _cut_window(*args, WINDOW, WINDOW, SAMPLE, apply_temp)
        tl.store(state_row, SELF_C)
        if (flag == K_FIRST) & (p < 1.0):
            if last:
                next_cutoff = (
                    tl.load(cutoff_row, volatile=True) if SAMPLE else CUTOFF_NONE
                )
                _radix_row(
                    row_ptr,
                    cutoff_row,
                    vocab,
                    vocab,
                    p,
                    temp,
                    next_cutoff,
                    False,
                    True,
                    BLOCK // 4,
                    SAMPLE,
                    apply_temp,
                )
            else:
                tl.store(stats_row + 1, kept)
                _start_span(
                    hist_row,
                    span_row,
                    above_row,
                    tail_row,
                    row_max,
                    LOWEST,
                    BIN_SCALE,
                    P_AFTER_K * 1.0,
                    BINS,
                )
                tl.store(state_row, HIST_C)
    else:
        k = tl.where(flag == P_AFTER_K, vocab, k)
        _radix_row(
            row_ptr,
            cutoff_row,
            vocab,
            k,
            p,
            temp,
            cutoff,
            k < vocab,
            p < 1.0,
            BLOCK // 4,
            SAMPLE,
            apply_temp,
        )
        tl.store(state_row, SELF_C)


@triton.jit(noinline=True)  # one sort per size
def _cut_window(
    row_ptr,
    scratch,
    cutoff_row,
    found,
    above,
    between,
    k_at,
    k,
    p,
    row_max,
    row_sum,
    temp,
    cutoff,
    vocab,
    want_kept,
    N: tl.constexpr,
    WINDOW: tl.constexpr,
    SAMPLE: tl.constexpr,
    apply_temp,
):
    """Sort the gathered keys (the window, then bin kb), keep those up to the k-th and
    up to where the mass from the top reaches p of the kept mass, -inf over the rest.
    Returns the kept mass, if wanted."""
    use_k = k < vocab
    use_p = p < 1.0
    rank = tl.arange(0, N)
    valid = rank < found
    # Volatile: other programs gathered these, and this program's L1 may hold stale
    # lines of the same scratch (its tier's slots).
    idx = tl.load(scratch + rank, mask=valid, other=0, volatile=True)
    x = _load_logit(row_ptr, idx, valid, temp, cutoff, apply_temp, SAMPLE)
    key = tl.sort(tl.where(valid, _key(x, idx), 0x7FFFFFFFFFFFFFFF))
    last = tl.where(use_k, k_at, N)
    if use_p:
        weight = tl.where(valid, tl.exp(_key_value(key) - row_max), 0.0).to(tl.float64)
        total = row_sum
        if use_k:
            total = above + between + tl.sum(tl.where(rank <= k_at, weight, 0.0))
        reached = valid & (above + tl.cumsum(weight, 0) >= p.to(tl.float64) * total)
        last = tl.minimum(last, tl.min(tl.where(reached, rank, N)))
    if SAMPLE:
        if found > 0:
            cut_rank = tl.minimum(last, found - 1)
            cut_key = tl.sum(tl.where(rank == cut_rank, key, tl.cast(0, tl.int64)))
            tl.store(cutoff_row, cut_key)
    else:
        index = (key & 0xFFFFFFFF).to(tl.int32)
        tl.store(row_ptr + index, -float("inf"), mask=valid & (rank > last))
    kept = above * 0.0
    if want_kept:
        weight = tl.exp(_key_value(key) - row_max)
        kept = above + between + tl.sum(tl.where(valid & (rank <= last), weight, 0.0))
    return kept


# Last resort (cut bins that still hold more than WINDOW logits after the last round,
# e.g. huge exact ties): radix
# select over the 64-bit key (ordered logit, inverted index), 4 bits per pass, by one
# program over the row. Slow, but exact.


@triton.jit
def _radix_row(
    row_ptr,
    cutoff_row,
    vocab,
    k,
    p,
    temp,
    cutoff,
    use_k,
    use_p,
    BLOCK: tl.constexpr,
    SAMPLE: tl.constexpr,
    apply_temp,
):
    bound_hi = vocab.to(tl.int64) * 0
    bound_lo = vocab.to(tl.int64) * 0
    if use_k:
        bound_hi, bound_lo = _radix_select(
            row_ptr,
            vocab,
            bound_hi,
            bound_lo,
            k.to(tl.float64),
            0.0,
            temp,
            cutoff,
            False,
            BLOCK,
            SAMPLE,
            apply_temp,
        )
    if use_p:
        row_max = _plain_max(row_ptr, vocab, temp, cutoff, BLOCK, SAMPLE, apply_temp)
        mass = _bounded_mass(
            row_ptr,
            vocab,
            bound_hi,
            bound_lo,
            row_max,
            temp,
            cutoff,
            BLOCK,
            SAMPLE,
            apply_temp,
        )
        bound_hi, bound_lo = _radix_select(
            row_ptr,
            vocab,
            bound_hi,
            bound_lo,
            p.to(tl.float64) * mass,
            row_max,
            temp,
            cutoff,
            True,
            BLOCK,
            SAMPLE,
            apply_temp,
        )
    if SAMPLE:
        cut_key = ((0x7FFFFFFF - bound_hi) << 32) | (
            (0xFFFFFFFF - bound_lo) & 0xFFFFFFFF
        )
        tl.store(cutoff_row, cut_key)
    else:
        offs = tl.arange(0, BLOCK)
        for start in range(0, vocab, BLOCK):
            idx = start + offs
            x = tl.load(row_ptr + idx, mask=idx < vocab)
            keep = _at_least(
                _ordered(x), 0xFFFFFFFF - idx.to(tl.int64), bound_hi, bound_lo
            )
            tl.store(row_ptr + idx, tl.where(keep, x, -float("inf")), mask=idx < vocab)


@triton.jit
def _radix_select(
    row_ptr,
    vocab,
    bound_hi,
    bound_lo,
    target,
    row_max,
    temp,
    cutoff,
    MASS: tl.constexpr,
    BLOCK: tl.constexpr,
    SAMPLE: tl.constexpr,
    apply_temp,
):
    """The largest key whose keys at or above it, within the bound, reach target
    elements (or mass)."""
    bins = tl.arange(0, 16)
    prefix_hi = bound_hi * 0
    prefix_lo = bound_hi * 0
    out_hi = bound_hi
    out_lo = bound_lo
    remaining = target
    digit = 0
    done = 0
    while (digit < 16) & (done == 0):
        counts, masses = _digit_histogram(
            row_ptr,
            vocab,
            bound_hi,
            bound_lo,
            prefix_hi,
            prefix_lo,
            digit,
            row_max,
            temp,
            cutoff,
            MASS,
            BLOCK,
            SAMPLE,
            apply_temp,
        )
        hist = masses if MASS else counts
        from_top = tl.sum(hist) - tl.cumsum(hist, 0) + hist
        chosen = tl.maximum(tl.max(tl.where(from_top >= remaining, bins, -1)), 0)
        remaining -= tl.sum(tl.where(bins > chosen, hist, 0.0))
        in_bucket = tl.sum(tl.where(bins == chosen, counts, 0.0))
        if digit < 8:
            prefix_hi = prefix_hi * 16 + chosen
        else:
            prefix_lo = prefix_lo * 16 + chosen
        stop = (in_bucket <= 1) | (digit == 15)
        if not MASS:
            stop = stop | (in_bucket == remaining)
        if stop:
            done = 1
            pad_hi = tl.where(
                digit < 8, prefix_hi << (28 - 4 * tl.minimum(digit, 7)), prefix_hi
            )
            pad_lo = tl.where(
                digit < 8, 0, prefix_lo << (28 - 4 * tl.maximum(digit - 8, 0))
            )
            above = (pad_hi > bound_hi) | ((pad_hi == bound_hi) & (pad_lo > bound_lo))
            out_hi = tl.where(above, pad_hi, bound_hi)
            out_lo = tl.where(above, pad_lo, bound_lo)
        digit += 1
    return out_hi, out_lo


@triton.jit
def _digit_histogram(
    row_ptr,
    vocab,
    bound_hi,
    bound_lo,
    prefix_hi,
    prefix_lo,
    digit,
    row_max,
    temp,
    cutoff,
    MASS: tl.constexpr,
    BLOCK: tl.constexpr,
    SAMPLE: tl.constexpr,
    apply_temp,
):
    offs = tl.arange(0, BLOCK)
    bins = tl.arange(0, 16)
    in_hi = digit < 8
    match_hi_shift = tl.where(in_hi, 32 - 4 * digit, 0)
    match_lo_shift = tl.where(in_hi, 32, 32 - 4 * (digit - 8))
    digit_shift = tl.where(
        in_hi, 28 - 4 * tl.minimum(digit, 7), 28 - 4 * tl.maximum(digit - 8, 0)
    )
    counts = tl.zeros([16], tl.float64)
    masses = tl.zeros([16], tl.float64)
    for start in range(0, vocab, BLOCK):
        idx = start + offs
        x = _load_logit(row_ptr, idx, idx < vocab, temp, cutoff, apply_temp, SAMPLE)
        hi = _ordered(x)
        lo = 0xFFFFFFFF - idx.to(tl.int64)
        match = ((hi >> match_hi_shift) == prefix_hi) & (
            (lo >> match_lo_shift) == prefix_lo
        )
        sel = (idx < vocab) & match & _at_least(hi, lo, bound_hi, bound_lo)
        value = tl.where(in_hi, hi, lo)
        onehot = (((value >> digit_shift) & 15)[:, None] == bins[None, :]) & sel[
            :, None
        ]
        counts += tl.sum(onehot.to(tl.float32), 0).to(tl.float64)
        if MASS:
            weight = tl.exp(x - row_max)
            masses += tl.sum(tl.where(onehot, weight[:, None], 0.0), 0).to(tl.float64)
    return counts, masses


@triton.jit
def _at_least(hi, lo, bound_hi, bound_lo):
    return (hi > bound_hi) | ((hi == bound_hi) & (lo >= bound_lo))


@triton.jit
def _plain_max(
    row_ptr,
    vocab,
    temp,
    cutoff,
    BLOCK: tl.constexpr,
    SAMPLE: tl.constexpr,
    apply_temp,
):
    offs = tl.arange(0, BLOCK)
    best = tl.full([BLOCK], -float("inf"), tl.float32)
    for start in range(0, vocab, BLOCK):
        idx = start + offs
        best = tl.maximum(
            best,
            _load_logit(row_ptr, idx, idx < vocab, temp, cutoff, apply_temp, SAMPLE),
        )
    return tl.max(best)


@triton.jit
def _bounded_mass(
    row_ptr,
    vocab,
    bound_hi,
    bound_lo,
    row_max,
    temp,
    cutoff,
    BLOCK: tl.constexpr,
    SAMPLE: tl.constexpr,
    apply_temp,
):
    offs = tl.arange(0, BLOCK)
    total = tl.zeros([BLOCK], tl.float64)
    for start in range(0, vocab, BLOCK):
        idx = start + offs
        x = _load_logit(row_ptr, idx, idx < vocab, temp, cutoff, apply_temp, SAMPLE)
        keep = _at_least(_ordered(x), 0xFFFFFFFF - idx.to(tl.int64), bound_hi, bound_lo)
        total += tl.where(keep, tl.exp(x - row_max), 0.0).to(tl.float64)
    return tl.sum(total)


@triton.jit(noinline=True)
def _sample_kept_row(
    kept_row,
    state,
    seed,
    pos,
    temp,
    KEPT: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    """Gumbel-max sample directly from the <= KEPT sorted keys in registers."""
    tl.debug_barrier()
    slots = tl.arange(0, KEPT)
    valid = slots < state
    key = tl.load(kept_row + slots, mask=valid, other=0)
    token_ids = (key & 0xFFFFFFFF).to(tl.int32)
    vals = tl.where(valid, _key_value(key), -float("inf"))
    _, winner_slot = gumbel_noised_argmax(
        vals,
        token_ids,
        valid,
        seed,
        pos,
        temp,
        IS_DRAFTING=False,
        USE_FP64=USE_FP64,
        APPLY_TEMPERATURE=False,
    )
    token = tl.sum(tl.where(slots == winner_slot, token_ids, 0)).to(tl.int64)
    return tl.where(state > 0, token, tl.cast(0, tl.int64))


@triton.jit(noinline=True)
def _sample_fallback_split(
    row_ptr,
    fb_max_slot,
    fb_idx_slot,
    expanded_idx_mapping_ptr,
    temp_ptr,
    seeds_ptr,
    pos_ptr,
    cutoff,
    row,
    lo,
    vocab,
    chunk,
    BLOCK: tl.constexpr,
    apply_temp,
    USE_FP64: tl.constexpr,
):
    """Partial Gumbel-max reduction for a non-tier row (NOOP or histogram/radix cut)."""
    req_idx, temp = _row_temp(expanded_idx_mapping_ptr, temp_ptr, row)
    seed = tl.load(seeds_ptr + req_idx)
    pos = tl.load(pos_ptr + row)
    hi = tl.minimum(lo + chunk, vocab)
    offs = tl.arange(0, BLOCK)
    val_dtype: tl.constexpr = tl.float64 if USE_FP64 else tl.float32
    has_nan = tl.cast(0, tl.int32)
    best_val = tl.cast(-float("inf"), val_dtype)
    best_idx = tl.cast(lo, tl.int64)
    for start in range(lo, hi, BLOCK):
        idx = start + offs
        valid = idx < hi
        x = _load_logit(row_ptr, idx, valid, temp, cutoff, apply_temp, True)
        val, local_i = gumbel_noised_argmax(
            x,
            idx,
            valid,
            seed,
            pos,
            temp,
            IS_DRAFTING=False,
            USE_FP64=USE_FP64,
            APPLY_TEMPERATURE=False,
        )
        tok = (start + local_i).to(tl.int64)
        is_nan = val != val
        take = (has_nan == 0) & (is_nan | (val > best_val))
        best_val = tl.where(take, val, best_val)
        best_idx = tl.where(take, tok, best_idx)
        has_nan = tl.where(is_nan, 1, has_nan)
    tl.store(fb_max_slot, best_val.to(tl.float64))
    tl.store(fb_idx_slot, best_idx)


@triton.jit
def _reduce_fallback_row(
    fb_max_row,
    fb_idx_row,
    sampled_slot,
    fb_splits,
    MAX_SPLITS: tl.constexpr,
):
    """Combine partial Gumbel-max splits (first NaN wins, else first max)."""
    s = tl.arange(0, MAX_SPLITS)
    m = s < fb_splits
    vals = tl.load(fb_max_row + s, mask=m, other=-float("inf"), volatile=True)
    nan_s = tl.min(tl.where(m & (vals != vals), s, MAX_SPLITS), axis=0)
    if nan_s < MAX_SPLITS:
        winner = nan_s
    else:
        mx = tl.max(vals, axis=0)
        winner = tl.min(tl.where(m & (vals == mx), s, MAX_SPLITS), axis=0)
    sampled = tl.load(fb_idx_row + winner, volatile=True)
    tl.store(sampled_slot, sampled)


@triton.jit(noinline=True)
def _fill(row_ptr, state, kept_row, lo, vocab, chunk, BLOCK: tl.constexpr):
    """Mask the split's chunk from the kept keys (state >= 0)."""
    hi = tl.minimum(lo + chunk, vocab)
    offs = tl.arange(0, BLOCK)
    if state >= 0:
        for start in range(lo, hi, BLOCK):
            tl.store(row_ptr + start + offs, -float("inf"), mask=start + offs < hi)
        tl.debug_barrier()
        slots = tl.arange(0, 256)
        key = tl.load(kept_row + slots, mask=slots < state, other=0, volatile=True)
        index = (key & 0xFFFFFFFF).to(tl.int32)
        valid = (slots < state) & (index >= lo) & (index < hi)
        tl.store(row_ptr + index, _key_value(key), mask=valid)


@triton.jit
def _grid_sync(sync_ptr, target):
    """Wait until target arrivals (every program, once per barrier so far)."""
    tl.debug_barrier()
    tl.atomic_add(sync_ptr, 1, sem="release", scope="gpu")
    if RELAXED_POLL:
        while tl.atomic_add(sync_ptr, 0, sem="relaxed", scope="gpu") < target:
            pass
        tl.atomic_add(sync_ptr, 0, sem="acquire", scope="gpu")
    else:
        while tl.atomic_add(sync_ptr, 0, sem="acquire", scope="gpu") < target:
            pass
    tl.debug_barrier()


@triton.jit
def _grid_exit(sync_ptr, programs):
    """The last program to leave resets the barrier, the exit and the row counts."""
    tl.debug_barrier()
    if tl.atomic_add(sync_ptr + 1, 1, sem="acq_rel", scope="gpu") == programs - 1:
        tl.store(sync_ptr + tl.arange(0, 16), tl.zeros([16], tl.int32))


@triton.jit
def _row_params(k_ptr, p_ptr, row, vocab, has_k, has_p):
    """The row's k and p, or the values that disable them (an absent k or p is a null
    pointer)."""
    k = vocab
    p = vocab.to(tl.float32) * 0.0 + 1.0
    if has_k:
        k = tl.load(k_ptr + row).to(tl.int32)
    if has_p:
        p = tl.load(p_ptr + row).to(tl.float32)
    return k, p


@triton.jit
def _row_stats(stats_ptr, row, splits, MAX_SPLITS: tl.constexpr):
    """The row's max and sum of exp(logit - max), from the per-split partials."""
    split = tl.arange(0, MAX_SPLITS)
    program = row * MAX_SPLITS + split
    split_max = tl.load(stats_ptr + 2 * program, mask=split < splits, other=-3.0e38).to(
        tl.float32
    )
    split_sum = tl.load(stats_ptr + 2 * program + 1, mask=split < splits, other=0.0)
    row_max = tl.max(split_max)
    return row_max, tl.sum(split_sum * tl.exp(split_max - row_max).to(tl.float64))


@triton.jit
def _key(x, idx):
    """Ascending order is logit descending, then index ascending."""
    return ((0x7FFFFFFF - _ordered(x)) << 32) | idx.to(tl.int64)


@triton.jit
def _ordered(x):
    """Order-preserving uint32 of the logit, in an int64."""
    bits = tl.where(x == 0, 0.0, x).to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    return tl.where(bits >= 0x80000000, 0xFFFFFFFF - bits, bits + 0x80000000)


@triton.jit
def _key_value(key):
    ordered = 0x7FFFFFFF - (key >> 32)
    bits = tl.where(ordered >= 0x80000000, ordered - 0x80000000, 0xFFFFFFFF - ordered)
    return bits.to(tl.uint32).to(tl.float32, bitcast=True)


# JIT warmup: compile both kernels at startup for the model's vocab (one variant
# each, every batch size and k/p mix share it).


def _warmup_inputs(vllm_config: Any) -> dict[str, Any]:
    vocab = vllm_config.model_config.get_vocab_size()
    return dict(
        logits=TritonWarmupTensor(torch.float32, shape=(1, vocab)),
        k=TritonWarmupTensor(torch.int32),
        p=TritonWarmupTensor(torch.float32),
    )


@triton_kernel_dispatcher_with_warmup(
    kernel=_levels_kernel, warmup_inputs=_warmup_inputs
)
def _levels_warmup(logits: Any, k: Any, p: Any) -> DispatchSpec:
    levels, _ = _warmup_args(logits, k, p)
    return (1,), dict(**levels, **LEVELS_OPTS)


@triton_kernel_dispatcher_with_warmup(
    kernel=_filter_kernel, warmup_inputs=_warmup_inputs
)
def _filter_warmup(logits: Any, k: Any, p: Any) -> DispatchSpec:
    _, filter_ = _warmup_args(logits, k, p)
    return (1,), dict(**filter_, **FILTER_OPTS)


def _warmup_args(logits: Any, k: Any, p: Any) -> tuple[dict, dict]:
    rows, vocab = logits.shape
    device = torch.device(current_platform.device_type)
    b = buffers(device, rows, vocab)
    return kernel_args(logits, k, p, True, True, b, num_sms(device))
