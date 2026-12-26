# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-launch fused FP8 MQA-logits + top-k prefill selection (SM100 family)"""

import functools
import os
import sys
import time

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

# Current restrictions of the fused_mqa_topk kernel:
FUSED_MQA_TOPK_HEADS = 32
FUSED_MQA_TOPK_HEAD_DIM = 128
FUSED_MQA_TOPK_TOPKS = (512, 1024, 2048)
# Most gathered keys (all requests of a chunk) one call accepts: candidates
# store the key index in 20 bits (kMaxKeys in csrc/fused_mqa_topk/constants.h).
# Chunks with more keys take the dense path; the planner never packs past it.
# 24-bit key indices in the candidate records (IDX-PF): the fused planner packs
# multi-request chunks up to 16M gathered keys (fewer, fuller waves).
FUSED_MQA_TOPK_MAX_KEYS = 1 << 24
# Rows per fused_mqa_topk call. The kernel has no row limit, but prefill chunks above
# 16384 rows (--max-num-batched-tokens > 16384) are not validated end to end yet,
# so the chunk planner splits fused_mqa_topk chunks at this many rows.
FUSED_MQA_TOPK_MAX_ROWS = 16384


def fused_mqa_topk_min_keys(topk: int) -> int:
    """Longest-row key count from which fused_mqa_topk beats the dense path
    on SM100f (shorter chunks stay dense): 32K, or 64K for top-2048."""
    return 1 << 16 if topk > 1024 else 1 << 15


# Mirrors csrc/fused_mqa_topk/constants.h (the op checks the workspace shapes).
# IDX-PF v2: one candidate slab row per query row, `cap` entries wide (a row
# with more candidates than this, or fewer than the top-k, is rescanned
# exactly, on one CTA, which stalls the rank): measured counts at the gate
# target are ~3.2-4.4K, and rows of long requests reach ~13K when a batch of
# requests puts > 512K keys in one call. 6 bytes per entry: 8192 rows x 16384 =
# 805 MB of transient workspace per call (8192 wide: 403 MB).
_CANDIDATES_PER_ROW = envs.VLLM_K31_FUSED_TOPK_CAP
_RETAINED_PER_ROW = 4096  # kRetainedPerRow
_SLOTS_PER_SM = 2  # candidate slots per persistent CTA
_BLOCK_ROWS = 8  # kBlockRows: query rows per block, one block per CTA at a time


@functools.cache
def _sm_count(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def _toggle(name: str, default: str) -> str:
    try:
        from vllm import k31_toggles

        return k31_toggles.get(name, default)
    except ImportError:
        return os.environ.get(name, default)


# Dev hook: IDXPF_FUSED_SO=<path to a standalone fused_mqa_topk build>:<torch
# namespace> runs that build instead of torch.ops._C (same op contract).
_ALT = os.environ.get("IDXPF_FUSED_SO", "")


@functools.cache
def _fused_op():
    if _ALT:
        path, _, ns = _ALT.rpartition(":")
        torch.ops.load_library(path)
        logger.info("fused_mqa_topk: using the standalone build %s (%s)", path, ns)
        return getattr(torch.ops, ns).prefill
    return torch.ops._C.fused_mqa_topk_prefill


@functools.cache
def fused_mqa_topk_available() -> bool:
    """True when the fused_mqa_topk op is compiled in and the GPU is SM100-family."""
    return (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(100)
        and (bool(_ALT) or hasattr(torch.ops._C, "fused_mqa_topk_prefill"))
    )


def use_fused_mqa_topk(
    *,
    query_shape: tuple[int, ...],
    topk: int,
    fp4_cache: bool,
    full_context: bool,
    candidate_selection: bool = False,
) -> bool:
    """Whether an indexer may use the fused_mqa_topk kernel: the single
    eligibility rule of the prefill chunk planner and the indexer layers (each
    prefill chunk then also needs fused_mqa_topk_chunk).

    query_shape: one token's indexer queries, (heads, head_dim) = (32, 128);
    topk: the per-row top-k (pools for kpool indexers) in {512, 1024, 2048};
    fp4_cache: the MXFP4 indexer cache (and its FP4 queries) stays dense;
    full_context: every rank ranks its rows over the whole context (no DCP, or
    PCP after the KV all-gather); pure DCP needs the per-shard top-k merge;
    candidate_selection: v4.1 two-level selection needs the logits.
    VLLM_BATCH_INVARIANT keeps the dense path: the fused gate depends on the
    chunk's total keys, and ties at the k-th score are taken in atomic order.
    """
    return (
        envs.VLLM_USE_FUSED_MQA_TOPK
        # Dev same-server A/B: K31_FUSED_TOPK=0 sends chunks to the dense path
        # at run time (the chunk planner still plans for fused_mqa_topk).
        and _toggle("K31_FUSED_TOPK", "1") != "0"
        and not envs.VLLM_BATCH_INVARIANT
        and not fp4_cache
        and full_context
        and not candidate_selection
        and tuple(query_shape) == (FUSED_MQA_TOPK_HEADS, FUSED_MQA_TOPK_HEAD_DIM)
        and topk in FUSED_MQA_TOPK_TOPKS
        and fused_mqa_topk_available()
    )


def fused_mqa_topk_chunk(
    max_seqlen_k: int, keys: int, topk: int, rows: int, dense_rows: int
) -> bool:
    """Whether a prefill chunk of a fused_mqa_topk-eligible layer takes the
    fused_mqa_topk kernel: its longest row sees at least fused_mqa_topk_min_keys
    keys (the dense path is as fast below), its gathered keys fit the kernel,
    and its rows keep the SMs busy.

    Each SM scans every key of one 8-row block at a time, so the blocks run in
    waves of one per SM. A last wave that fills less than half the SMs costs a
    whole wave and makes the kernel slower than dense, unless dense needs more
    than one logits call (rows > dense_rows, its rows per call).
    """
    sms = _sm_count(torch.accelerator.current_device_index())
    last_wave = (-(-rows // _BLOCK_ROWS) - 1) % sms + 1  # blocks, 1..sms
    return (
        max_seqlen_k >= fused_mqa_topk_min_keys(topk)
        and keys <= FUSED_MQA_TOPK_MAX_KEYS
        and (rows > dense_rows or 2 * last_wave >= sms)
    )


def get_fused_mqa_topk_workspaces(
    device: torch.device, rows: int, ctas: int | None = None
) -> list[torch.Tensor]:
    """The workspaces of one fused_mqa_topk call over `rows` query rows, in the
    op's argument order (see fused_mqa_topk.cu), all fresh: the zeroed block
    counter, then the scratch. `ctas` (default: one per SM) sizes the retained
    slots, which caps the persistent grid (TOPK-RACE split guard)."""
    index = (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index()
    )
    blocks = -(-rows // _BLOCK_ROWS)
    # One persistent CTA per SM; S = 2 slots per CTA (the exact rescan's
    # retained sets). Every SM gets a slot pair: a call with few blocks splits
    # them by key range over all SMs.
    slot_rows = _BLOCK_ROWS * _SLOTS_PER_SM * (ctas or _sm_count(index))
    empty = functools.partial(torch.empty, device=device)
    return [
        # block counter, the select kernel's per-block ready flags, split
        # blocks' finished-part counts and per-row slab extents (zeroed; the
        # kernels leave them zeroed)
        torch.zeros(2 + 2 * blocks + _BLOCK_ROWS * blocks, dtype=torch.int32, device=device),
        # candidate slabs, one row per query row: fp24 lows, indices
        empty((blocks * _BLOCK_ROWS, _CANDIDATES_PER_ROW), dtype=torch.uint16),
        empty((blocks * _BLOCK_ROWS, _CANDIDATES_PER_ROW), dtype=torch.int32),
        empty((slot_rows, _RETAINED_PER_ROW), dtype=torch.float32),  # retained
        empty((slot_rows, _RETAINED_PER_ROW), dtype=torch.int32),  # their indices
        empty(blocks * _BLOCK_ROWS, dtype=torch.int32),  # per-row candidate counts
        empty(blocks, dtype=torch.int32),  # blocks queued for the exact rescan
    ]


# ---------------------------------------------------------------------------
# TOPK-IMA: the P-IMA. The kernel's KV producer
# (warp 9, persistent_epoch_v2.inc) prefetches the sample scales of tile t + 1
# into registers after staging tile t, including after the LAST sample tile.
# That dead prefetch evaluates sample pass `passes` (one past the last), whose
# centre ((P + 1) s) / (2 P) exceeds s / 2 (s = sample_stride), and when the
# block's sample window starts in the grid's last 256-group tile it reads up
# to ceil(s / 2) fp32 past scales[keys - 1]. The values are never used, but a
# `scales` tensor that ends at the end of a mapped allocator segment faults
# (CUDBG_EXCEPTION_WARP_MMU_FAULT at the `__ldg(scales + ...)`; core
# nvl72d221-T04 19:42 PT 11-30: samples 1, passes 1, sample_stride 47).
# Host fix (no _C rebuild, bit-exact: the kernel and its inputs are
# unchanged): `scales` always has FUSED_MQA_TOPK_SCALES_PAD(keys) mapped fp32
# past its end inside its own storage. The kernel fix (skip the dead
# prefetch) rides the next _C rebuild; this pad stays as defense.
def fused_mqa_topk_scales_pad(keys: int) -> int:
    """fp32 elements past scales[keys - 1] that must be mapped.

    sample_stride s = max(1, ceil(keys / (256 * sample_tiles))) <= ceil(keys /
    256) for any sample_tiles >= 1, and the dead prefetch reads at most index
    keys - 1 + ceil(s / 2), i.e. <= ceil(keys / 512) past the end; twice that
    plus 16 (a multiple of 4: keeps 16-B granularity), <= 0.4% of keys.
    """
    return (keys // 256 + 20) & ~3


def _scales_have_tail(scales: torch.Tensor, keys: int) -> bool:
    """True when the pad past scales[keys - 1] lies inside scales' storage."""
    need = (scales.storage_offset() + keys + fused_mqa_topk_scales_pad(keys)) * (
        scales.element_size()
    )
    return scales.untyped_storage().nbytes() >= need


def fused_mqa_topk_padded_scales(scales: torch.Tensor) -> torch.Tensor:
    """`scales` itself if its storage holds the tail pad, else a padded copy."""
    keys = scales.shape[0]
    if _scales_have_tail(scales, keys):
        return scales
    buf = torch.empty(
        keys + fused_mqa_topk_scales_pad(keys), dtype=scales.dtype, device=scales.device
    )
    head = buf[:keys]
    head.copy_(scales)
    return head


def fused_mqa_topk_key_scales(scales: torch.Tensor) -> torch.Tensor:
    """Per-key fp32 scales from the gathered indexer K-cache scales.

    scales: [keys, 4] uint8. SM100 caches store each power-of-two scale as four
    equal UE8M0 bytes; the fp32 value 2**(e - 127) has bit pattern `e << 23`.

    The result is a [keys] view of a buffer with the TOPK-IMA tail pad (same
    values as `((s & 0xFF) << 23).view(float32)`).
    """
    keys = scales.shape[0]
    buf = torch.empty(
        keys + fused_mqa_topk_scales_pad(keys), dtype=torch.int32, device=scales.device
    )
    head = buf[:keys]
    torch.bitwise_and(scales.view(torch.int32).squeeze(-1), 0xFF, out=head)
    head.bitwise_left_shift_(23)
    return head.view(torch.float32)


# ---------------------------------------------------------------------------
# TOPK-RACE split guard. The kernel's IDXPF_SPLITK
# tail (a last wave of r <= ctas / 2 blocks, run as P = min(16, ctas / r)
# key-range parts each) can claim a part with ZERO scan tiles when a block spans
# few tiles. Its emitter warps then skip every stage wait: warp 8 overwrites the
# single-buffered emit_counts[4..7] while the math warps still finalize the
# previous block (rows 4-7 of that block are never written), and can arrive
# twice on the 320-thread drain barrier before warp 11 is done (rows 0-3 get a
# stale count). Some part of a block of s tiles is empty iff
# (P - 1) * ceil(s / P) >= s, which needs s <= (P - 1)^2; a block that is not
# all-short spans more than max(min visible keys, top-k) keys. So a call is
# safe when P < 2 (no split) or ceil(max(min_visible, topk + 1) / 256) >
# (P - 1)^2. Otherwise the call runs on fewer CTAs, chosen so the kernel does
# not split (same kernel, whole blocks; sets exact up to ties as before).
# VLLM_K31_FUSED_TOPK_GUARD: 1 (default) as above; "all" = guard every split
# call; 0 = stock launch (repro / A/B only).
_GUARD = os.environ.get("VLLM_K31_FUSED_TOPK_GUARD", "1")
# Lost-row census: rows that see >= 1 key but whose first output slot is still
# negative after the call (the kernel writes slot 0 >= 0 for every such row;
# callers pre-fill -1). Rescanned rows: rows that see more than top-k keys but
# whose candidate count is final (-1), i.e. their block took the exact rescan;
# rescanned keys: what those rows see, summed (the rescan's cost).
# VLLM_K31_FUSED_TOPK_CENSUS=0 disables it.
_CENSUS_ON = os.environ.get("VLLM_K31_FUSED_TOPK_CENSUS", "1") != "0"
_TILE_KEYS = 256  # kTileKeys
_MAX_PARTS = 16  # the kernel's tail part cap


def _tail_parts(blocks: int, ctas: int) -> int:
    """The tail split the host wrapper picks (fused_mqa_topk.cu, IDXPF_SPLITK):
    parts per tail block, 1 = no split. Mirrors the C++ exactly."""
    r = blocks if blocks < ctas else blocks % ctas
    return min(_MAX_PARTS, ctas // r) if r > 0 else 1


# Modelled cost of a tail part beyond its share of the block's tiles (its own
# sample phase and setup), in blocks; used only to rank guarded launches.
_PART_OVERHEAD = 0.1


def _split_safe(parts: int, tiles_floor: int) -> bool:
    """No part of a block of >= tiles_floor scan tiles is empty."""
    return parts < 2 or tiles_floor > (parts - 1) ** 2


def _launch_cost(blocks: int, ctas: int) -> float:
    """Rounds of block time of a launch on `ctas` CTAs (whole rounds, then the
    tail: one more round unsplit, or a 1 / P part each)."""
    r = blocks if blocks < ctas else blocks % ctas
    parts = _tail_parts(blocks, ctas)
    tail = 0.0 if r == 0 else (1.0 if parts < 2 else 1.0 / parts + _PART_OVERHEAD)
    return (blocks - r) / ctas + tail


def fused_mqa_topk_launch_ctas(
    rows: int, topk: int, sms: int, min_visible_keys: int | None
) -> tuple[int, bool]:
    """(persistent CTAs, guarded) for a call: `sms` unless the tail split could
    hold a zero-tile part (see the TOPK-RACE note above); then the CTA count
    <= sms of lowest modelled cost whose split is safe (or that does not split).
    min_visible_keys: a lower bound on every row's visible keys (None =
    unknown: only the top-k floor of non-all-short blocks is used)."""
    blocks = -(-rows // _BLOCK_ROWS)
    if _GUARD == "0":
        return sms, False
    floor_keys = topk + 1
    if _GUARD != "all" and min_visible_keys is not None:
        floor_keys = max(int(min_visible_keys), floor_keys)
    tiles_floor = -(-floor_keys // _TILE_KEYS)
    if _tail_parts(blocks, sms) < 2 or (
        _GUARD != "all" and _split_safe(_tail_parts(blocks, sms), tiles_floor)
    ):
        return sms, False
    best, best_cost = 1, float("inf")
    for c in range(sms, 0, -1):
        parts = _tail_parts(blocks, c)
        if parts >= 2 and (_GUARD == "all" or not _split_safe(parts, tiles_floor)):
            continue
        cost = _launch_cost(blocks, c)
        if cost < best_cost - 1e-9:
            best, best_cost = c, cost
    return best, True


class _Census:
    """Per-process counters of the fused calls, logged without host syncs: the
    device lost-row count is copied to pinned memory asynchronously and read
    once the copy's event has completed."""

    def __init__(self) -> None:
        self.calls = self.guarded = self.lost_seen = 0
        self.rescanned = self.rescanned_keys = 0
        self.dev: torch.Tensor | None = None
        self.host: torch.Tensor | None = None
        self.event: torch.cuda.Event | None = None
        self.t_copy = self.t_log = 0.0
        self.announced = False

    def line(self, lost: int) -> str:
        return (
            f"[k31 fused-topk census] pid={os.getpid()} calls={self.calls} "
            f"split_guarded={self.guarded} lost_rows={lost} "
            f"rescanned_rows={self.rescanned} "
            f"rescanned_keys={self.rescanned_keys} guard={_GUARD} "
            f"census={int(_CENSUS_ON)}"
        )

    def note(self, guarded: bool) -> None:
        self.calls += 1
        self.guarded += int(guarded)
        if not self.announced:
            self.announced = True
            print(self.line(0) + " (first call)", file=sys.stderr, flush=True)

    def count(self, starts, ends, output, keys: int, row_counts) -> None:
        if torch.cuda.is_current_stream_capturing():
            return
        dev = output.device
        if self.dev is None:
            self.dev = torch.zeros(3, dtype=torch.int64, device=dev)
            self.host = torch.zeros(3, dtype=torch.int64, pin_memory=True)
        rows = output.shape[0]
        block = 1024
        _census_kernel()[(-(-rows // block),)](
            starts, ends, output, output.stride(0), row_counts, output.shape[1],
            rows, keys, self.dev, BLOCK=block
        )
        now = time.monotonic()
        if self.event is not None and self.event.query():
            lost, self.rescanned, self.rescanned_keys = self.host.tolist()
            if lost != self.lost_seen or now - self.t_log >= 60.0:
                if lost != self.lost_seen:
                    logger.warning("fused_mqa_topk: %d lost (unwritten) rows so far", lost)
                self.lost_seen = lost
                self.t_log = now
                print(self.line(lost), file=sys.stderr, flush=True)
            self.event = None
        if self.event is None and now - self.t_copy >= 5.0:
            self.host.copy_(self.dev, non_blocking=True)
            self.event = torch.cuda.Event()
            self.event.record()
            self.t_copy = now


_CENSUS = _Census()


def _census_at_exit() -> None:
    if _CENSUS.calls:
        lost = int(_CENSUS.host[0]) if _CENSUS.host is not None else 0
        print(_CENSUS.line(lost) + " (exit; lost_rows as of the last completed read)",
              file=sys.stderr, flush=True)


import atexit  # noqa: E402

atexit.register(_census_at_exit)


@functools.cache
def _census_kernel():
    from vllm.triton_utils import tl, triton

    @triton.jit
    def _k31_fused_topk_census(
        starts_ptr, ends_ptr, out_ptr, out_stride, counts_ptr, topk, rows, keys,
        lost_ptr, BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < rows
        s = tl.load(starts_ptr + offs, mask=m, other=0)
        e = tl.load(ends_ptr + offs, mask=m, other=0)
        # The kernel's clamps: negative = keys, then [start, end) in [0, keys].
        s = tl.where(s < 0, keys, tl.minimum(s, keys))
        e = tl.where(e < 0, keys, tl.minimum(e, keys))
        o = tl.load(out_ptr + offs.to(tl.int64) * out_stride, mask=m, other=0)
        lost = m & (e > s) & (o < 0)
        tl.atomic_add(lost_ptr, tl.sum(lost.to(tl.int64), axis=0))
        c = tl.load(counts_ptr + offs, mask=m, other=0)
        rescanned = m & (e - s > topk) & (c == -1)
        tl.atomic_add(lost_ptr + 1, tl.sum(rescanned.to(tl.int64), axis=0))
        seen = tl.where(rescanned, e - s, 0).to(tl.int64)
        tl.atomic_add(lost_ptr + 2, tl.sum(seen, axis=0))

    return _k31_fused_topk_census


def fused_mqa_topk_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    scales: torch.Tensor,
    weights: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    output: torch.Tensor,
    min_visible_keys: int | None = None,
) -> None:
    """Fused replacement of `fp8_fp4_mqa_logits` + `top_k_per_row_prefill`.

    q: [rows, 32, 128] fp8 e4m3; k: [keys, 128] fp8 e4m3 (keys <=
    FUSED_MQA_TOPK_MAX_KEYS); scales: [keys] fp32; weights: [rows, 32] fp32;
    starts/ends: [rows] int32, the visible key range `[start, end)` of each
    row; output: [rows, k] int32 with k (the top-k) 512, 1024 or 2048. All
    contiguous; q, k, scales, weights and output 16-byte aligned (the op checks
    the contract).

    Writes the same convention as `ops.top_k_per_row_prefill`: indices
    relative to the row's `start` (i.e. `key - start`), unordered, `-1`
    padded when fewer than k keys are visible.

    min_visible_keys: a host lower bound on every row's visible keys (None =
    unknown); it lets the TOPK-RACE split guard keep the tail split when no
    split part can be empty.
    """
    logger.info_once(
        "Using the single-launch fused MQA+top-k prefill kernel "
        "(FP8, 32 heads, top-k %d).",
        output.shape[1],
    )
    index = (
        q.device.index
        if q.device.index is not None
        else torch.accelerator.current_device_index()
    )
    if torch.cuda.is_current_stream_capturing():
        # A captured launch is replayed with other rows: no per-call bound.
        min_visible_keys = None
    ctas, guarded = fused_mqa_topk_launch_ctas(
        q.shape[0], output.shape[1], _sm_count(index), min_visible_keys
    )
    _CENSUS.note(guarded)
    # TOPK-IMA: the kernel may read up to fused_mqa_topk_scales_pad(keys) fp32
    # past scales[keys - 1] (dead prefetch); keep that inside our storage.
    scales = fused_mqa_topk_padded_scales(scales)
    if _CENSUS_ON and not torch.cuda.is_current_stream_capturing():
        # The census needs slot 0 of unwritten rows negative whatever the
        # caller pre-filled (the kernel writes slot 0 of every row it writes).
        output[:, 0].fill_(-1)
    workspaces = get_fused_mqa_topk_workspaces(q.device, q.shape[0], ctas)
    _fused_op()(q, k, scales, weights, starts, ends, output, *workspaces)
    if _CENSUS_ON:
        _CENSUS.count(starts, ends, output, k.shape[0], workspaces[5])
