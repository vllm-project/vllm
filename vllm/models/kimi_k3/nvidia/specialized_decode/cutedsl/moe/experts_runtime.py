# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Persistent routed experts for B<=WIDE_ROWS (B>8: grouped units of <=8 tokens per
expert; B>64: the wide grouped engine, always pregrouped, over its own wide
workspace) over one shared core and model-owned workspace. The entry wait completes
the predecessor (incl. workspace rearm/counters) before shared state is read; output
rows keep the caller's top16 order.

Rubin (cc 10.7) TP16 verify rows can run the Rubin experts kernels instead
(`rubin_experts`: the 8-row, 64-row grouped and wide engines). Their dispatch
predicates (`rubin`, `rubin64`, `polled`, `polled64`, `WIDE`) are False without
those kernels, and their builders reach the kernels only through
`rubin_experts.require`. Every experts kernel takes the same three SiTU scalars
(beta * linear beta, 1 / beta, 1 / linear beta: `common.primitives.situ`, the dev
branch's form), so the Rubin and generic kernels compute bitwise-identical hidden
activations. Where the Rubin kernels run (`DENSE_W2`), every experts kernel of the
layer reads the routed w2 as dense rows (`dense_w2`)."""

import functools

import cuda.bindings.driver as cuda
import cutlass as c
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream

from vllm.logger import init_logger

from ..common import tensormap
from ..common.host import check_residency, fake, stream, tensor_maps, to_cute
from ..common.policy import batch_table
from . import rubin_experts
from .experts import (
    LIST_WORDS,
    PLAN_BYTES,
    PREFETCH_ROWS,
    WIDE_ROWS,
    ExpertsGeometry,
    ExpertsGroupKernel,
    ExpertsKernel,
    ExpertsPlanKernel,
    fc2_pairs,
    plan_bytes,
    plan_rows,
)

logger = init_logger(__name__)


def tensor(value, align=16):
    return to_cute(value.reshape(-1), align)


def streamed(batch):
    """B<=8 on the incremental producer: ~1-1.5% at B4-8, neutral at B1-2, which keep
    the previous producer."""
    return bool(batch_table("4-8:1").get(batch, 0))


def pregrouped(tp, batch):
    """B>8 experts read the unit table a one-CTA kernel builds after routing, beside
    the fused shared expert (hidden at B9-32; at B64 its ~2.3 us after routing outlast
    the shared expert)."""
    table = batch_table(PREGROUP[tp])
    return batch > 64 or batch > 8 and bool(table.get(batch, 0))


PREGROUP = {8: "9-32:1", 16: "9-32:1"}
# With the shared join skipped (moe.prepared.JOIN), TP8 B16 releases at entry.
EARLY = {8: "9-16:1", 16: ""}


def early_group(tp, batch):
    """Pregrouped batches whose unit-table kernel releases the experts at its entry."""
    table = batch_table(EARLY[tp])
    return pregrouped(tp, batch) and bool(table.get(batch, 0))


def stealing(batch):
    """B>8 experts balance the FC2(B) tail by claims."""
    return batch > 8 and bool(batch_table(STEAL).get(batch, 0))


STEAL = "9-64:1"


def static(batch):
    """Streamed B<=8 with TP8 FC2 pairs: the MMA warp walks the producer's static
    schedule (`ExpertsKernel.consume_static`). The grouped engines keep the slot
    metadata: walking their FC1 stages gained 1-1.5% alone but lost 0.25% of the
    TP8 R4 step."""
    return bool(batch_table(STATIC).get(batch, 0))


STATIC = "4-8:1"


def dynamic(batch):
    """Static B<=8: FC2 tile-pair jobs claimed from a grid-wide counter
    (`ExpertsKernel.dynamic`): CTA stream rates vary by a few us per call, so a
    static FC2 slice leaves the slowest CTA as the kernel's tail."""
    return static(batch) and bool(batch_table(DYNAMIC).get(batch, 0))


DYNAMIC = "4-8:1"

# The wide engine (B > 64) keeps 160 workspace slots on every part: its routing
# kernels (`moe.wide`) lay out the wide workspace with the default geometry.
WIDE_SLOTS = 160


def workspace_slots(device):
    """Per-CTA workspace entries of the device's experts (B <= 64): 160 covers every
    grid up to 160 SMs; larger devices round their SM count up to a multiple of 32."""
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return max(WIDE_SLOTS, -(-sms // 32) * 32)


@functools.cache
def compile_experts(
    tp, experts, batch, grid, device, publish=False, *knobs, slots=WIDE_SLOTS
):  # fmt: skip
    """Only code and geometry are cached; no owner tensors or descriptors. `knobs`:
    (B<=8 stream, pregrouped, steal, listed, ahead, static, dynamic); `slots`:
    `workspace_slots` (B <= 64) or `WIDE_SLOTS`. `publish` "push": as True, then
    this rank's shared-expert rows, the TP RS mailbox bases and the capacity."""
    defaults: tuple = (streamed(batch), False, False, False, False, static(batch))
    defaults += (dynamic(batch),)
    stream, grouped, steal, listed, ahead, walk, claims = knobs + defaults[len(knobs) :]
    capacity = 1 << (batch - 1).bit_length()
    moe = ExpertsKernel(
        tp, capacity, experts, grid, publish, stream, grouped, steal, listed, ahead,
        walk, claims, slots,
    )  # fmt: skip
    flat = lambda n, dtype=c.Uint8, align=16: fake((n,), (1,), dtype, align)
    box = (c.Int64(0), c.Int32(0), c.Int32(0)) if publish else ()
    if publish == "push":  # + shared rows, the RS mailbox bases, capacity
        box += (flat(batch * 7168, c.BFloat16), fake((tp,), None, c.Int64), c.Int32(0))
    if publish == "twoshot":  # receive slots, owners' bases, parity x TP + rank
        box = (fake((3 * tp, 64, 3584 // tp)), fake((tp,), None, c.Int64), c.Int32(0))
    x, ids = fake((batch, 3584), (3584, 1)), flat(batch * 16, c.Int32)
    ids = flat(LIST_WORDS, c.Int32) if moe.listed else ids  # the routing lists
    x = flat(plan_bytes(moe.plan_rows)) if moe.grouped else x  # grouped: MXFP8 plan
    scales = (flat(experts * n) for n in (moe.w13_scale_bytes, moe.w2_scale_bytes))
    out = flat(batch * 16 * (1 if publish else 3584), c.BFloat16)
    maps = flat(768 if moe.paired else 256, align=64)
    tensors = (x, ids, maps, *scales, flat(moe.workspace_bytes), out)
    scalars = (c.Int32(batch), *map(c.Float32, (100, 0.25, 0.04)), *box)
    if ahead:  # the next weights' (address, bytes) table
        scalars += (fake((PREFETCH_ROWS, 2), (2, 1), c.Int64),)
    with torch.accelerator.device_index(device):
        return cute.compile(moe, *tensors, *scalars, make_fake_stream())


# Rubin (cc 10.7) TP16 batches on `RubinExpertsKernel`: the routing kernel writes
# the latent as the experts' MXFP8 SMEM image (`experts_rubin.image_chunk`), which
# they bulk-copy, and the last quarter of FC2(B) is claimed tile by tile. B8 only
# (the image needs every token row), on the grid that spans every SM (`GRID`).
RUBIN = {16: "8:1"}


def rubin(tp, batch, device):
    """Batches on the Rubin experts kernel; the routing kernel then writes the plan."""
    if torch.cuda.get_device_capability(device) != (10, 7):
        return False
    if not rubin_experts.available():
        return False
    if not every_sm(tp, batch, device):  # other SM counts: the 152-SM grids
        return False
    return bool(batch_table(RUBIN.get(tp, "")).get(batch, 0))


# Rubin TP16 batches whose routing kernel publishes the ids and the image plan's
# completion into the experts' route mailbox, so the experts dedupe, partition and
# stream their first weights while routing (and the shared expert) still run
# (`RubinExpertsKernel.polled`; the routing kernel's `signal`).
POLLED = {16: "8:1"}
# Verify steps (q > 1), by TP: batches whose experts CTAs reserve only the named
# barriers they use (`ExpertsKernel.static_groups`; `RubinExpertsKernel` at 8 rows,
# `RubinGroupedExpertsKernel` above), so the CTAs already on an SM at their launch
# (routing's, the shared down GEMM's) no longer keep them off it.
STATIC_GROUPS = {16: "8-64:1"}
# Verify steps (q > 1), by TP: batches whose K-split exchange runs through the
# parity-buffered peer slots (`RubinExpertsKernel.fast_exchange`; the same sums).
FAST_EXCHANGE = {16: "8:1"}
# Verify steps (q > 1), by TP: rows on `RubinGroupedExpertsKernel` whose FC2 tail
# pool zone (the jobs at the end of every FC2(B) range that go into the pool) is not
# the default 12. A claim and a new unit's hidden image cost more than the pool saves
# when the FC2(B) ranges are short. One GPU, two-shot publish, real verify routes, vs
# zone 12: M16 zone 0 -1.42, M24 zone 6 -0.53, M32 zone 6 -0.20 us per call (M40-64:
# zone 6 within 0.15, zone 0 +0.7 to +1.0).
# 17-24 rows (B3) zone 0: B3 -0.019 cold / -0.030 warm ms per step (bitwise);
# in-step read on the development branch (4 nodes DCP16 k7, B3 -0.037 ms/step).
POOL_ZONE = {16: "9-16:0,17-24:0,25-32:6"}
# The 8-row `RubinExpertsKernel`'s FC2 tiles per claim of its FC2(B) tail pool, and
# whether warp 0 loads the route mailbox's ids at entry, before its setup, as its
# poll's first read (both bitwise-neutral: same tiles, ids and outputs). The served
# Rubin tuning (`tuning.VERSION`, formerly K31E2_EX8_GRAIN / K31E2_EX8_EARLYIDS).
EX8_GRAIN = 4
EX8_EARLY_IDS = True


def polled64(tp, batch, q=1):
    """Grouped-kernel rows whose experts poll the grouped ids mailbox (`POLLED64`);
    the caller checks the rows run `RubinGroupedExpertsKernel`."""
    return q > 1 and bool(batch_table(POLLED64.get(tp, "")).get(batch, 0))


def polled(tp, batch, device):
    """Batches whose experts poll the route mailbox (routing must then signal)."""
    if not rubin(tp, batch, device):
        return False
    return bool(batch_table(POLLED.get(tp, "")).get(batch, 0))


def route_mailbox(workspace):
    """The route mailbox words (int32) of a `scratch` workspace (Rubin)."""
    rubin16 = rubin_experts.require("the route mailbox").experts_rubin
    geometry = ExpertsGeometry(16, slots=workspace_slots(workspace.device))
    start = geometry.ws_xflag + rubin16.ROUTE_IDS
    return workspace[start : start + 4 * rubin16.ROUTE_WORDS].view(torch.int32)


@functools.cache
def compile_rubin(
    experts, batch, grid, device, publish, slots, polled=False, dies=(), static=False,
    fast=False, grain=EX8_GRAIN, early_ids=EX8_EARLY_IDS, w2_pitch=128,
):  # fmt: skip
    """`publish`: `compile_experts`' modes False / True / "push" (not two-shot).
    The w13 / w2 descriptors are grid-constant parameters encoded at launch from the
    two weight addresses passed last (`RubinExpertsKernel.grid_maps`); `polled`:
    the routing kernel signals the route mailbox (`polled`); `dies`: the SMs' dies
    when w2 was `place`d (FC2 die matching); `static`: constant epilogue-group
    barrier ids (`RubinExpertsKernel.static_groups`); `fast`: the peer-slot K-split
    exchange (`RubinExpertsKernel.fast_exchange`); `w2_pitch`: the w2 row bytes
    (`dense_w2`: `experts_rubin.W2_PITCH`)."""
    assert batch == 8, "the image plan holds every token row only at capacity"
    assert publish != "twoshot"
    kernels = rubin_experts.require("the 8-row Rubin experts")
    moe = kernels.experts_rubin.RubinExpertsKernel(
        experts, grid, slots, publish=publish, grid_maps=True, polled=polled,
        dies=dies, static_groups=static, fast_exchange=fast, grain=grain,
        early_ids=early_ids, w2_pitch=w2_pitch,
    )  # fmt: skip
    assert tensormap.AVAILABLE, "grid-constant descriptors need CuTe DSL >= 4.8"
    flat = lambda n, dtype=c.Uint8, align=16: fake((n,), (1,), dtype, align)
    ids = flat(batch * 16, c.Int32)
    scales = (flat(experts * n) for n in (moe.w13_scale_bytes, moe.w2_scale_bytes))
    out = flat(batch * 16 * (1 if publish else 3584), c.BFloat16)
    box = (c.Int64(0), c.Int32(0), c.Int32(0)) if publish else ()
    if publish == "push":  # + shared rows, the RS mailbox bases, capacity
        box += (flat(batch * 7168, c.BFloat16), fake((16,), None, c.Int64), c.Int32(0))
    tensors = (flat(PLAN_BYTES), ids, flat(256, align=64), *scales)
    tensors += (flat(moe.workspace_bytes), out)
    scalars = (c.Int32(batch), *map(c.Float32, (100, 0.25, 0.04)), *box)
    scalars += (c.Int64(0), c.Int64(0))  # the w13 / w2 addresses
    with torch.accelerator.device_index(device):
        return cute.compile(moe, *tensors, *scalars, make_fake_stream())


# Rubin TP16 batches of 64 tokens (B8 verify steps) on `RubinGroupedExpertsKernel`
# (packed weights, K64 MMAs, grid-constant maps, static FC2), with the plan written by
# the routing kernel. One GPU, cold weights, real DSpark verify routes (~385 distinct
# experts / call): 48.6 -> 45.1 us per call.
RUBIN64 = {16: "64:1"}
# Verify steps (q > 1), by TP: row counts below 64 on the same kernel (its grouping,
# partition and finalize take the row count at run time; routing writes the plan above
# 8 rows), when B64 runs it (the weights are then `place`d). One GPU, real verify
# routes (first M rows), placed and die-matched vs the grouped `ExpertsKernel`: M16
# 25.9 -> 22.4, M32 37.0 -> 30.9, M48 44.4 -> 35.1 us per call.
RUBIN64_VERIFY = {16: "9-63:1"}
# Verify steps (q > 1), by TP: rows on `RubinGroupedExpertsKernel` whose routing
# kernel also writes the ids into the grouped ids mailbox (`scratch`'s "ids"), which
# the experts poll: they group, partition and start their weight stream as soon as the
# ids land instead of after routing's grid completes
# (`RubinGroupedExpertsKernel.polled`); `prepared.POLL64_RELEASE` picks when routing
# releases them. Same ids, plan and arithmetic: bitwise-identical outputs. The
# served Rubin tuning (`tuning.VERSION`, formerly K31E2_POLL64).
POLLED64 = {16: "9-63:1"}
# Verify steps (q > 1), by TP: rows on `RubinGroupedExpertsKernel` with its FC2
# variants (`RubinGroupedExpertsKernel`'s `fc2`): bit 0 the unpublished FC2 rows
# through the shared transpose (one 16 B store per lane per job), bits 1-2 a second
# FC2 weight issuer (1: up to the pool's kick, the claims on its lane after it; 2:
# every static job, the claims on warp 3 lane 1). The same jobs, slots, order and
# bits: bitwise-identical outputs. The served low-latency DCP16 rows 33-64 (B5-B8;
# 4n DCP16 k7: B5 -0.024 / -0.029, B6 -0.034 / -0.038, B7 -0.030 / -0.033, B8 -0.039
# / -0.042 ms/step; 17-32:5 was slower and 9-16:1 null, so only these rows), formerly
# K31EXH_FC2.
FC2_MODE = {16: "33-64:3"}

# Verify steps (q > 1), by TP: row counts above 64 on the Rubin wide grouped engines
# at capacity ceil(rows / 64) x 64 (out: this rank's partial latent rows, `publish`
# "local") when B64 runs the grouped kernel (the weights are placed), by stream width:
# 8 = `RubinWideExpertsKernel` (8-token units), 16 / 32 = `RubinVWExpertsKernel`
# (each expert's weights once per up to 16 / 32 tokens). One GPU, WideExperts with the
# plan written in front, real verify routes of all 92 MoE layers, us per call, width 8
# / 16: M72 38.55 / 38.68, M96 44.86 / 44.34, M128 52.62 / 50.54, M160 60.08 / 56.32,
# M192 66.07 / 60.73, M224 72.25 / 65.69, M256 78.17 / 70.18. 513-768 rows (k3 q4
# B129-192; capacity up to `experts_wide.WIDE_MAX`): width 16, 1 GPU, q4 routes of
# independent real requests (all 92 layers x 2 draws), us per call: M576 115.0, M640
# 123.9, M704 131.9, M768 138.6 (M512 106.4). Open-ended: rows above WIDE_MAX run
# `wide_chunks` launches of at most WIDE_MAX rows (width 16 each).
WIDE = {16: "65-80:8,81-:16"}


# Wide rows' FC2 tail pool zone (`RubinGroupedExpertsKernel`'s pool = (zone, grain 6):
# the jobs at the end of every FC2(B) range that go into the pool), by rows; other
# wide rows keep (12, 6). Pool claims move whole FC2 jobs: bitwise (zone 48 vs 12, 28
# real calls each at M256 / 512 / 768). Longer FC2 ranges leave larger late-CTA
# excesses. 1 GPU, W16 front-planned, real q4 routes (92 layers x 2 draws), two
# allocations per arm, us per call 12 -> 48: M192 66.2 -> 65.7, M256 73.9 / 73.8 ->
# 73.4 / 73.2, M384 88.7 / 88.2 -> 87.4 / 87.0, M512 106.1 / 107.4 -> 105.0 / 104.9,
# M640 123.8 -> 121.9, M768 138.6 / 138.6 -> 136.0 / 136.1 (36: equal to 48 at <= 512,
# +0.8 at 768; M128: -0.1).
# 65-80 rows (DCP16 k7 B9-B10, the w8 engine): zone 0, no tail pool. The w8 FC2
# ranges are short there, so warp 0's pool claims cost more than the late-CTA balance
# they buy (1 GPU, 8 served route sets x 2 publish modes, bitwise:
# 72 rows -3.45 / -3.39 us per call, 80 rows -2.85 / -2.64; zone 0 at <= 64 rows on
# the grouped engine regresses, so it stays there).
# 81-96 rows (B11-B12) too (96 rows: -0.38 us/call mean, per-call sd
# 0.77 -> 0.44 us; bitwise).
WIDE_POOL = {16: "65-96:0,257-:48"}
# Wide rows' weight-ring stages (``RubinWideExpertsKernel`` stages; served 7, VW its
# own default), by rows. 65-80 rows (w8, B9-B10): 8 stages with zone 0 above, w8 rows
# 72 / 80 -3.3..-3.6 / -2.9..-3.3 us per call vs stock (1 GPU, bitwise);
# stages 8 do not fit the VW engines' shared memory, so rows above 80 keep their own.
WIDE_STAGES = {16: "65-80:8"}

# The Rubin wide engines' rows per launch (`experts_wide.WIDE_MAX`; the wide MoE
# tail's two-shot push and launches are sized by it).
WIDE_MAX = 768


def wide_capacity(rows):
    return (rows + 63) // 64 * 64


def wide_chunks(rows):
    """The launches (first row, rows) a wide batch runs in: one up to WIDE_MAX rows,
    above it as few as hold WIDE_MAX rows each, equal up to whole 64-row plan blocks
    (each launch starts on a block of the plan routing wrote for the whole batch).
    Every token's work (its plan rows, units of its experts, finalize FMA chain in
    slot order) is the token's own: the launches give the one launch's rows bitwise.
    TODO(tune): equal chunks vs WIDE_MAX + remainder at 832-2048 rows (1 GPU, real q4 /
    q8 routes, us per call)."""
    if rows <= WIDE_MAX:
        return ((0, rows),)
    count = -(-rows // WIDE_MAX)
    size = (-(-rows // count) + 63) // 64 * 64  # <= WIDE_MAX (a multiple of 64)
    return tuple((start, min(size, rows - start)) for start in range(0, rows, size))


def wide_kernel(experts, grid, slots, rows, width, **kwargs):
    """The Rubin wide engine for `rows` at stream `width` (`WIDE`)."""
    kernels = rubin_experts.require("the Rubin wide experts")
    cap = wide_capacity(rows)
    if width == 8:
        return kernels.experts_wide.RubinWideExpertsKernel(
            experts, grid, slots, cap, **kwargs
        )
    return kernels.experts_vw.RubinVWExpertsKernel(
        experts, grid, slots, cap, width=width, **kwargs
    )


def wide_bytes(slots, rows, tp=16):
    """The wide kernels' workspace bytes for up to `rows` (`scratch`): the largest
    over `WIDE`'s widths."""
    widths = set(batch_table(WIDE.get(tp, "")).values()) | {8}
    rows = min(rows, WIDE_MAX)  # (above: launches of at most WIDE_MAX rows)
    return max(wide_kernel(896, slots, slots, rows, w).workspace_bytes for w in widths)


@functools.cache
def compile_wide_plan(batch, device):
    """`WidePlanKernel`: the 64-row plans of `batch` rows from x (no routing kernel
    in front)."""
    kernels = rubin_experts.require("the Rubin wide experts' plan")
    plan = fake((wide_capacity(batch) // 64 * PLAN_BYTES,), (1,), c.Uint8)
    args = (fake((batch, 3584)), plan, make_fake_stream())
    with torch.accelerator.device_index(device):
        return cute.compile(kernels.experts_wide.WidePlanKernel(batch), *args)


@functools.cache
def compile_wide(
    experts, batch, grid, device, slots, dies=(), static=False, width=8,
    publish="local", cap=0, pool=(12, 6), w2_pitch=128, stages=None,
):  # fmt: skip
    """The Rubin wide engine (`wide_kernel`) at `batch` rows: the plan (64-row
    blocks), ids, the maps, scales, workspace, the routing weights, the SiTU scalars,
    the partial latent's address (`publish` "twoshot": the wide tail's receive slots
    [3 x 16, `cap`, 224], the owners' bases and this rank's slot instead), then the
    w13 / w2 addresses."""
    more = {} if stages is None else {"stages": stages}  # (`WIDE_STAGES`)
    moe = wide_kernel(
        experts, grid, slots, batch, width, publish=publish, dies=dies,
        static_groups=static, pool=pool, w2_pitch=w2_pitch, **more,
    )  # fmt: skip
    flat = lambda n, dtype=c.Uint8, align=16: fake((n,), (1,), dtype, align)
    scales = (flat(experts * n) for n in (moe.w13_scale_bytes, moe.w2_scale_bytes))
    tensors = (flat(moe.plan_bytes), flat(batch * 16, c.Int32), flat(256, align=64))
    tensors += (*scales, flat(moe.workspace_bytes), flat(batch * 16, c.BFloat16))
    scalars = (c.Int32(batch), *map(c.Float32, (100, 0.25, 0.04)))
    if publish == "twoshot":  # receive slots, owners' bases, parity x TP + rank
        scalars += (fake((48, cap, 224)), fake((16,), None, c.Int64), c.Int32(0))
    else:
        scalars += (c.Int64(0),)
    scalars += (c.Int64(0), c.Int64(0))  # the w13 / w2 addresses
    with torch.accelerator.device_index(device):
        return cute.compile(moe, *tensors, *scalars, make_fake_stream())


def rubin64(tp, batch, device):
    """Batches on the Rubin grouped experts kernel (routing writes the plan)."""
    if torch.cuda.get_device_capability(device) != (10, 7):
        return False
    if not rubin_experts.available():
        return False
    return bool(batch_table(RUBIN64.get(tp, "")).get(batch, 0))


# Chunks of each placed weight whose home die `place` measures; passes over the
# chunks measured off their requested die (4 timing SMs a die, then 8, then 16);
# sampled chunks a weight may still leave unclear after them (one timing probe can stay
# noisy, e.g. beside another process's startup probe, while a misplaced allocation
# shows on about half of them).
PLACE_SAMPLES, PLACE_PASSES, PLACE_UNCLEAR = 8, 5, 1


def place(routed):
    """Rubin TP16 with M64 experts (`RUBIN64`): re-home one MoE layer's routed w13
    and w2 in runs of `2^HOME_RUN` 2 MiB chunks alternately on die 0 / 1
    (`experts_rubin.HOME_SHIFT`; `dies.localized_like`: the same bytes and
    layout, so every reader sees the same values; the originals are released) and
    return the die of every SM for the experts kernels' die matching (`dies`: FC1 +
    FC2 at M64, FC2 at M8), or () (no trusted die map, other devices or TP, or no
    Rubin experts kernels: parameters untouched)."""
    from ..common import dies

    device = routed.w13_weight.device
    if routed.w13_weight.shape[1] != 512 or not rubin64(16, 64, device):
        return ()
    if dies.domain_count(device.index) < 2:
        return ()
    try:
        table = tuple(dies.sm_domains(device.index))
    except RuntimeError:  # no trusted die map: stay die-oblivious
        return ()
    # The map must also hold for streaming: every SM reads its own die's memory
    # faster than the other die's (once per device).
    wrong = dies.stream_check(device.index)
    if wrong:
        logger.warning_once(
            "Kimi K3 MoE: die map and streaming disagree on SMs %s; die-oblivious "
            "routed experts", wrong, scope="process",
        )  # fmt: skip
        return ()
    home_run = rubin_experts.require("die placement").experts_rubin.HOME_RUN
    placed, run = ([], 1 << home_run)
    for weight in (routed.w13_weight, routed.w2_weight):
        copy = dies.localized_like(weight.data, [0] * run + [1] * run)
        chunks = -(-copy.numel() * copy.element_size() // dies.CHUNK)
        picks = {chunks * i // PLACE_SAMPLES for i in range(PLACE_SAMPLES)}
        sample = tuple(sorted(picks))
        # A few percent of single measurements are unclear (or, rarely, wrong):
        # chunks off their requested die are measured again with more SMs a die.
        wrong, sms = sample, 4
        for attempt in range(PLACE_PASSES):
            homes = dies.chunk_homes(copy, wrong, sms)
            wrong = tuple(c for c, home in zip(wrong, homes) if home != c // run % 2)
            if not wrong:
                break
            sms = 8 if attempt < 2 else 16
        if len(wrong) > PLACE_UNCLEAR:
            logger.warning(
                "Kimi K3 MoE: die-localized weights not homed as requested (chunks "
                "%s of %s); die-oblivious routed experts for this layer", wrong, sample,
            )  # fmt: skip
            return ()
        if wrong:
            logger.info(
                "Kimi K3 MoE: die-localized chunk(s) %s of %s still unclear after %d "
                "passes; kept placed", wrong, sample, PLACE_PASSES,
            )  # fmt: skip
        placed.append(copy)
    for weight, copy in zip((routed.w13_weight, routed.w2_weight), placed):
        weight.data = copy
        torch.accelerator.empty_cache()  # the original
    return table


# By TP: decodes whose experts kernels read the routed w2 as dense rows of its data
# bytes (`dense_w2`), where the Rubin experts kernels run (cc 10.7 with those kernels;
# their descriptors and FC2 home dies use `experts_rubin.W2_PITCH`). The dev branch's
# K31EX_W2_DENSE=1, served on every Rubin point; other devices keep the parameter's
# padded rows.
DENSE_W2 = {16: True}


def dense_w2_wanted(tp, device):
    """Whether this TP's routed experts on `device` read dense w2 rows (`DENSE_W2`):
    cc 10.7 with the Rubin experts kernels."""
    if not DENSE_W2.get(tp, False):
        return False
    if torch.cuda.get_device_capability(device) != (10, 7):
        return False
    return rubin_experts.available()


# The padded w2 the stock paths read, one per device and shape, shared by the MoE
# layers (`dense_w2`).
_STOCK_W2: dict = {}
# The routed-experts entry points that read the w2 parameter (`dense_w2` refreshes
# the shared padded copy first).
_STOCK_ENTRIES = ("forward_modular", "forward_monolithic", "forward_monolithic_routed")


def dense_w2(routed, table=()):
    """One MoE layer's routed w2 (uint8 rows: the E2M1 data bytes, then padding) as
    dense rows of the data bytes for the experts kernels (row pitch
    `experts_rubin.W2_PITCH`), placed like `place`'s w2 when `table` (its die map)
    is given. The same bytes reach the MMAs. The parameter then views one padded
    copy per device shared by the layers (zero padding, as the checkpoint loader
    leaves it); the stock paths (`_STOCK_ENTRIES`) copy this layer's rows into it
    first (`routed._dense_w2_refresh`)."""
    from ..common import dies

    rubin16 = rubin_experts.require("dense w2 rows").experts_rubin
    pitch = rubin16.W2_PITCH
    weight = routed.w2_weight
    e, rows, width = weight.shape
    shape = (tuple(weight.shape), weight.dtype)
    assert width == 128 and weight.element_size() == 1, shape
    device = weight.device
    free0 = torch.cuda.mem_get_info(device)[0]
    nbytes = e * rows * pitch
    if table:
        run = 1 << rubin16.HOME_RUN
        raw = dies.localized_empty(nbytes, [0] * run + [1] * run, device)
        chunks = -(-nbytes // dies.CHUNK)
        picks = {chunks * i // PLACE_SAMPLES for i in range(PLACE_SAMPLES)}
        sample = tuple(sorted(picks))
        wrong, sms = sample, 4
        for attempt in range(PLACE_PASSES):
            homes = dies.chunk_homes(raw, wrong, sms)
            wrong = tuple(c for c, home in zip(wrong, homes) if home != c // run % 2)
            if not wrong:
                break
            sms = 8 if attempt < 2 else 16
        if len(wrong) > PLACE_UNCLEAR:  # still correct; only the FC2 die match is off
            logger.warning(
                "Kimi K3 MoE: dense w2 chunks %s of %s not homed as requested",
                wrong, sample,
            )  # fmt: skip
    else:
        raw = torch.empty(nbytes, dtype=torch.uint8, device=device)
    dense = raw[:nbytes].view(e, rows, pitch)
    flat = dense.view(e * rows, pitch)
    flat.copy_(weight.data.view(torch.uint8).view(e * rows, width)[:, :pitch])
    key = (device, tuple(weight.shape), weight.dtype)
    if key not in _STOCK_W2:
        _STOCK_W2[key] = torch.zeros_like(weight.data)
    stock = _STOCK_W2[key]
    data = stock.view(torch.uint8).view(e * rows, width)[:, :pitch]

    def refresh():
        data.copy_(flat)

    weight.data = stock  # the padded original goes (`place`'s copy or the loader's)
    routed._dense_w2_refresh = refresh
    for name in _STOCK_ENTRIES:
        original = getattr(routed, name, None)
        if original is None:
            continue

        def call(*args, _original=original, **kwargs):
            refresh()
            return _original(*args, **kwargs)

        setattr(routed, name, call)
    torch.cuda.synchronize(device)
    logger.info_once(
        "Kimi K3 MoE: routed w2 as dense rows (%.0f MB a layer, placed %s); free "
        "memory %.2f -> %.2f GiB over the first layer",
        nbytes / 1e6, bool(table), free0 / 2**30,
        torch.cuda.mem_get_info(device)[0] / 2**30, scope="process",
    )  # fmt: skip
    return dense


@functools.cache
def compile_rubin64(
    experts, batch, grid, device, publish, slots, dies=(), static=False, zone=12,
    polled=False, w2_pitch=128, fc2=0,
):  # fmt: skip
    """`compile_experts`' arguments (plan, publish modes incl. two-shot) for
    `RubinGroupedExpertsKernel`, then the w13 / w2 addresses; `dies`: the SMs'
    dies when the weights were `place`d; `static`: constant epilogue-group
    barrier ids (`ExpertsKernel.static_groups`); `zone`: the FC2 tail pool's
    (`POOL_ZONE`); `polled`: ids are the grouped ids mailbox (`POLLED64`); `fc2`:
    the FC2 variants (`FC2_MODE`)."""
    kernels = rubin_experts.require("the 64-row Rubin experts")
    moe = kernels.experts_rubin64.RubinGroupedExpertsKernel(
        experts, grid, slots, publish=publish, pool=(zone, 6), dies=dies,
        static_groups=static, polled=polled, w2_pitch=w2_pitch, fc2=fc2,
    )  # fmt: skip
    flat = lambda n, dtype=c.Uint8, align=16: fake((n,), (1,), dtype, align)
    box = (c.Int64(0), c.Int32(0), c.Int32(0)) if publish else ()
    if publish == "push":  # + shared rows, the RS mailbox bases, capacity
        box += (flat(batch * 7168, c.BFloat16), fake((16,), None, c.Int64), c.Int32(0))
    if publish == "twoshot":  # receive slots, owners' bases, parity x TP + rank
        box = (fake((48, 64, 224)), fake((16,), None, c.Int64), c.Int32(0))
    scales = (flat(experts * n) for n in (moe.w13_scale_bytes, moe.w2_scale_bytes))
    out = flat(batch * 16 * (1 if publish else 3584), c.BFloat16)
    ids_words = kernels.experts_rubin64.IDS_WORDS if polled else batch * 16
    tensors = (flat(PLAN_BYTES), flat(ids_words, c.Int32), flat(256, align=64))
    tensors += (*scales, flat(moe.workspace_bytes), out)
    scalars = (c.Int32(batch), *map(c.Float32, (100, 0.25, 0.04)), *box)
    scalars += (c.Int64(0), c.Int64(0))  # the w13 / w2 addresses
    with torch.accelerator.device_index(device):
        return cute.compile(moe, *tensors, *scalars, make_fake_stream())


@functools.cache
def compile_image_plan(batch, device):
    """Image-plan writer for callers without the routing kernel in front (Rubin)."""
    kernels = rubin_experts.require("the Rubin experts' image plan")
    args = (fake((batch, 3584)), fake((PLAN_BYTES,), (1,), c.Uint8))
    kernel = kernels.experts_rubin.ImagePlanKernel(batch)
    with torch.accelerator.device_index(device):
        return cute.compile(kernel, *args, make_fake_stream())


@functools.cache
def compile_group(tp, experts, batch, grid, device, early=False, slots=WIDE_SLOTS):
    """The pregrouped experts' unit-table kernel: (ids, workspace, batch); `early`:
    it releases the experts at entry."""
    capacity = 1 << (batch - 1).bit_length()
    kernel = ExpertsGroupKernel(tp, capacity, experts, grid, early=early, slots=slots)
    flat = lambda n, dtype=c.Uint8: fake((n,), (1,), dtype, 16)
    args = (flat(batch * 16, c.Int32), flat(kernel.workspace_bytes), c.Int32(batch))
    with torch.accelerator.device_index(device):
        return cute.compile(kernel, *args, make_fake_stream())


@functools.cache
def compile_plan(batch, device):
    """Plan writer for callers without the routing kernel's copy role in front."""
    plan = fake((plan_bytes(plan_rows(batch)),), (1,), c.Uint8)
    args = (fake((batch, 3584)), plan, make_fake_stream())
    with torch.accelerator.device_index(device):
        return cute.compile(ExpertsPlanKernel(batch), *args)


def stage_homes(workspace, kernel):
    """The home die bit c of each 2 MiB chunk under the Rubin wide kernels' staged
    rows (`dies.page_domains`), into the two workspace words at `kernel.ws_homes`:
    bit k for the k-th chunk from the one holding the first staged byte (word k //
    32), 0 for a chunk without a clear answer. Only the die-local finalize's locality
    depends on them. Outside CUDA graph captures (probe launches)."""
    from ..common import dies

    bits = 0
    if dies.domain_count(workspace.device.index) > 1:
        span = 16 * WIDE_MAX * 7168  # the staged rows at the largest capacity
        stage = workspace[kernel.ws_stage : kernel.ws_stage + span]
        homes = dies.page_domains(stage)  # probes the staged rows' bytes only
        chunks = -(-(stage.data_ptr() % dies.CHUNK + span) // dies.CHUNK)
        assert chunks <= 63
        chunks = min(chunks, homes.numel() * dies.PAGE // dies.CHUNK)
        for k in range(chunks):
            if int(homes[k * (dies.CHUNK // dies.PAGE)]) == 1:  # page 0: parity 0
                bits |= 1 << k
    words = [
        (bits >> s & 0xFFFFFFFF) - ((bits >> s & 0x80000000) << 1) for s in (0, 32)
    ]
    homes = workspace[kernel.ws_homes : kernel.ws_homes + 8].view(torch.int32)
    homes.copy_(torch.tensor(words, dtype=torch.int32))
    return bits


def scratch(tp, device, wide=False, rows=64):
    """Model-owned expert buffers: the workspace and the grouped plan (MXFP8 x, written
    by the routing kernel or `compile_plan`). `wide`: the wide engine's own
    workspace and plan (B > 64, `moe.wide`), never shared with the B <= 64 engines.
    With the Rubin experts kernels (`rubin_experts`), the B <= 64 workspace also holds
    their route mailbox, die census, peer slots and generations, the grouped ids
    mailbox ("ids"), and `rows` above 64 size it and the plan (ceil(rows / 64) 64-row
    plans) for the Rubin wide engines."""
    if wide:
        geometry = ExpertsGeometry(tp, WIDE_ROWS)  # `WIDE_SLOTS`
        size, u8 = (geometry.workspace_bytes, torch.uint8)
        workspace = torch.full((size,), 255, device=device, dtype=u8)
        plan = torch.empty(plan_bytes(geometry.plan_rows), device=device, dtype=u8)
        # the listed engines' routing lists (counts start at 0)
        lists = torch.zeros(LIST_WORDS, device=device, dtype=torch.int32)
        return {"workspace": workspace, "plan": plan, "lists": lists}
    slots = workspace_slots(device)
    geometry = ExpertsGeometry(tp, slots=slots)
    size, u8 = (geometry.workspace_bytes, torch.uint8)
    size_plan = plan_bytes(geometry.plan_rows)
    kernels = rubin_experts.kernels()
    ids = None
    if kernels is not None:
        rubin16, rubin64_ = kernels.experts_rubin, kernels.experts_rubin64
        # The route mailbox lies inside the 64-row workspace, below every region
        # past it; then the grouped kernel's die census, the 8-row kernel's peer
        # slots (`fast_exchange`; armed by the 0xFF fill) and generations.
        assert geometry.ws_xflag + rubin16.ROUTE_IDS + 4 * rubin16.ROUTE_WORDS <= size
        size = rubin16.peers_offset(size, rubin64_.CENSUS_BYTES)
        size += rubin16.peers_bytes(slots) + rubin16.generation_bytes(slots)
        if rows > 64:
            size = max(size, wide_bytes(slots, rows, tp))
            size_plan = wide_capacity(rows) // 64 * PLAN_BYTES
        # The grouped ids mailbox (`POLLED64`): ids armed all ones, then the count.
        ids = torch.full((rubin64_.IDS_WORDS,), -1, device=device, dtype=torch.int32)
        ids[rubin64_.IDS_COUNT :] = 0
    # 2 MiB-aligned: the Rubin wide kernels' staged units sit on whole 4 KiB pages,
    # each pair on one die apiece (`RubinWideExpertsKernel.finalize`).
    chunk = 2 << 20 if rows > 64 and kernels is not None else 256
    workspace = torch.full((size + chunk,), 255, device=device, dtype=u8)
    start = -workspace.data_ptr() % chunk
    workspace = workspace[start : start + size]
    plan = torch.empty(size_plan, device=device, dtype=u8)
    buffers = {"workspace": workspace, "plan": plan}
    if ids is not None:
        buffers["ids"] = ids
    return buffers


# Persistent grid and per-batch overrides by (TP, SMs); other SM counts take the
# 152-SM entries. 152 SMs: TP8 B3-4 on 148 CTAs; B5-8 publish on 128-136 CTAs,
# leaving SMs for the one-wave tail; grouped B9-64 on 152; TP16 B8 on 144 CTAs, which
# leave SMs for the shared expert beside the routed experts (chosen by an end-to-end
# A/B at c = 1, k = 7). 212 SMs (TP16): B5-64 on every SM (B5-8: the shared expert
# then finishes first; split batches leave their down SMs, see `moe.prepared`); B2-4
# on 192 with the shared expert's down rows beside them (B3-4 ~0.7 us per layer
# faster than 212); B1 on 152 (TP16 B1-2 run the small-batch chain).
GRID = {(8, 152): 136, (8, 212): 212, (16, 152): 152, (16, 212): 212}
GRIDS = {
    (8, 152): "3-4:148,5-6:128,7:132,9-64:152",
    (16, 152): "8:144",
    (8, 212): "1:152,2-4:192",
    (16, 212): "1:152,2-4:192",
}
# The wide engines fit one CTA per SM and every CTA must be resident: their grid is
# the SM count, capped at the tuned 152 (their FC2 partial slots hold `WIDE_SLOTS`).
WIDE_GRID = 152


def grids(tp, device):
    """The persistent grid and its per-batch overrides for the device's SM count
    (wide rows: one CTA per SM up to `WIDE_GRID`)."""
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    key = (tp, sms) if (tp, sms) in GRID else (tp, 152)
    table = GRIDS.get(key, "")
    table += f"{',' if table else ''}65-{WIDE_ROWS}:{min(WIDE_GRID, sms)}"
    return GRID[key], batch_table(table)


def every_sm(tp, batch, device):
    """Whether the persistent grid at `batch` spans every SM of the device (before
    `moe.prepared` gives a split shared expert's down rows their SMs, B>8)."""
    grid, overrides = grids(tp, device)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return overrides.get(batch, grid) >= sms


class PersistentExperts:
    def __init__(
        self, w13, s13, w2, s2, *, beta=4.0, linear_beta=25.0, dies=(), q=1
    ):  # fmt: skip
        """`dies`: the SMs' dies when the weights were `place`d (Rubin M64 die-aware
        experts); `q`: the deployment's verify length (the verify-only tables)."""
        experts, rows, _ = w13.shape
        self.tp = 8 if rows == 768 else 16
        self.device, self.experts = w13.device, experts
        self.grid, self.grids = grids(self.tp, self.device)
        self.dies = tuple(dies)
        # verify steps: `STATIC_GROUPS` batches
        self.static = batch_table(STATIC_GROUPS.get(self.tp, "") if q > 1 else "")
        self.fast = batch_table(FAST_EXCHANGE.get(self.tp, "") if q > 1 else "")
        self.rows64 = batch_table(RUBIN64_VERIFY.get(self.tp, "") if q > 1 else "")
        self.q = q
        self.ids_box: dict = {}  # polled grouped rows: the ids mailbox (`POLLED64`)
        self.zones = batch_table(POOL_ZONE.get(self.tp, "") if q > 1 else "")
        self.fc2_modes = batch_table(FC2_MODE.get(self.tp, "") if q > 1 else "")
        self.wide = batch_table(WIDE.get(self.tp, "") if q > 1 else "")
        self.wide_pool = batch_table(WIDE_POOL.get(self.tp, "") if q > 1 else "")
        self.wide_stages = batch_table(WIDE_STAGES.get(self.tp, "") if q > 1 else "")
        self.slots = workspace_slots(self.device)
        self.weights = (w13, s13, w2, s2)
        # The SiTU scalars of every experts kernel, the Rubin ones included: the
        # dev branch's three, for its bitwise hidden activations.
        scalars = (beta * linear_beta, 1 / beta, 1 / linear_beta)
        self.scalars = tuple(map(c.Float32, scalars))
        # The experts kernel uses maps 0-1 (L2 promotion on w13); the TP8 B1 cluster
        # experts use maps 2-4 (w13, w2 two-chunk and one-chunk boxes, promoted); TP8
        # FC2 pairs (B4-64) use map 5 (w2 chunk 2 of 256 rows).
        # TP16 w2 rows: 128 bytes (the parameter's padded rows), or the dense rows of
        # `dense_w2` (`DENSE_W2`: 96 bytes, `experts_rubin.W2_PITCH`); every experts
        # kernel reads the pitch it is given.
        self.w2_pitch = w2.shape[-1] if self.tp == 16 else 128
        assert self.tp == 8 or self.w2_pitch in (96, 128), tuple(w2.shape)
        w2_tile = (192, 3, 64) if self.tp == 8 else (self.w2_pitch, 2, 32)
        specs = [(w13, rows, 1792, 28, 64, 2, True), (w2, 3584, *w2_tile, 2, False)]
        if self.tp == 8:
            specs += [specs[0]] + [(w2, 3584, 192, 3, 64, box, True) for box in (2, 1)]
        dtype = cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B
        swizzle = cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B
        l2 = cuda.CUtensorMapL2promotion
        l2 = (l2.CU_TENSOR_MAP_L2_PROMOTION_NONE, l2.CU_TENSOR_MAP_L2_PROMOTION_L2_256B)
        maps = [
            (weight.data_ptr(), dtype, (128, experts * n, chunks), (row_bytes, stride))
            + ((128, 128, box), swizzle, l2[promote])
            for weight, n, row_bytes, chunks, stride, box, promote in specs
        ]
        if self.tp == 8:
            shape = (128, experts * 3584, 3), (192, 64), (128, 256, 1)
            maps.append((w2.data_ptr(), dtype, *shape, swizzle, l2[False]))
        self.maps = tensor_maps(maps, self.device)
        scales = (tensor(s.view(torch.uint8)) for s in (s13, s2))
        self.views = (to_cute(self.maps[:256], 64), *scales)
        self.all_maps = to_cute(self.maps, 64)  # TP8 FC2 pairs: maps 0-5
        self.rubin: set[int] = set()  # batches on RubinExpertsKernel
        self.addresses: dict = {}  # Rubin launches' w13 / w2 descriptor sources
        self.prepared: dict = {}
        self.ahead: dict = {}
        # Rubin wide batches above WIDE_MAX rows: their launches ((first row, rows),
        # keyed (batch, first row) in `prepared`) and the whole partial
        self.chunks: dict[int, tuple] = {}  # batch -> (launches, partial[:batch])
        # Verify steps with fast-exchange `RubinExpertsKernel` batches
        # (`FAST_EXCHANGE`)
        self.fast_rubin = any(rubin(self.tp, b, self.device) for b in self.fast)

    def kernel_workspace(self, buffers):
        """The workspace of `ExpertsKernel` batches. `ExpertsKernel` keys its hidden
        images on the call counter's parity, the fast-exchange `RubinExpertsKernel` on
        its own generation: on one workspace, a call of either between two of the other
        leaves stale images (Rubin TP16 verify: M8 and B1-7 rows wrong). With fast
        Rubin batches, `ExpertsKernel` batches take a second workspace (one per
        `scratch`, shared by the layers like the first); else the shared one."""
        if not self.fast_rubin:
            return buffers["workspace"]
        if "kernel_workspace" not in buffers:
            buffers["kernel_workspace"] = scratch(self.tp, self.device)["workspace"]
        return buffers["kernel_workspace"]

    def prepare(
        self, batch, buffers, out, publish=(), planned=False, twoshot=False,
        early=False, ahead=False, listed=False,
    ):  # fmt: skip
        """`publish`: (multicast, parity, rank) of the WaveMoeTail latent slot to
        publish (`twoshot`: the `common.twoshot` push box; three more entries: the
        "push" mode's shared rows, RS mailbox bases and capacity); `planned`: B>8
        calls (and `rubin` batches, which then run `RubinExpertsKernel`) find the
        plan written by the routing kernel, else run writes it from x first;
        `early`: the caller runs `group` (pregrouped batches) before `run`;
        `listed` (wide): the routing kernel appended the routing lists
        (`buffers["lists"]`, passed to `run` as `ids`) and wrote the plan; no
        unit-table kernel runs. Rubin rows above 64 (`WIDE`, a "local" or
        "twoshot" `publish`) run `prepare_wide`."""
        if batch > 64 and publish and isinstance(publish[0], str):
            # ("local" | "twoshot", ...): the Rubin wide engines (`prepare_wide`);
            # the generic wide engine (`moe.wide`) publishes nothing.
            self.prepare_wide(batch, buffers, out, publish, planned)
            return
        mode = "twoshot" if twoshot else "push" if len(publish) > 3 else bool(publish)
        if planned and not twoshot and rubin(self.tp, batch, self.device):
            self.prepare_rubin(batch, buffers, out, publish, mode)
            return
        if planned and 8 < batch <= 64 and self.grouped64(batch):
            self.prepare_rubin64(batch, buffers, out, publish, mode)
            return
        grouped = pregrouped(self.tp, batch)
        listed = listed and batch > 64
        slots = self.slots if batch <= 64 else WIDE_SLOTS
        args: tuple = (batch, self.grid_for(batch), self.device.index, mode)
        ahead = ahead and (batch > 8 or streamed(batch))  # the stream() producer
        args += (streamed(batch), grouped, stealing(batch), listed, ahead)
        args += (static(batch), dynamic(batch))
        code = compile_experts(self.tp, self.experts, *args, slots=slots)
        # CTAs wait on other clusters' partials: the whole grid must be resident.
        check_residency(code, self.device.index, args[1], 384, "Kimi K3 MoE experts")
        workspace = buffers["workspace"]
        if batch <= 64:
            workspace = self.kernel_workspace(buffers)
        ws, maps = tensor(workspace), self.views[0]
        plan: tuple | None = None
        capacity = 1 << (batch - 1).bit_length()
        if fc2_pairs(self.tp, capacity, batch > 8 or streamed(batch)):
            maps = self.all_maps
        group = None
        if batch > 8:
            need = plan_bytes(plan_rows(capacity))
            if buffers["plan"].numel() < need:
                raise ValueError(f"B{batch} needs the wide expert scratch")
            plan = (tensor(buffers["plan"]), compile_plan(batch, self.device.index))
            plan = plan[:1] if planned else plan
        if grouped and not listed:
            release = early_group(self.tp, batch)
            grouping = compile_group(
                self.tp, self.experts, *args[:3], release, slots=slots
            )
            group = grouping, ws, early
        self.prepared[batch] = (out, tensor(out), ws, code, publish, plan, maps, group)
        self.ahead[batch] = ahead

    def prepare_rubin(self, batch, buffers, out, publish, mode):
        """`rubin` batches on `RubinExpertsKernel` (the plan is the routing kernel's
        SMEM image)."""
        args = (self.experts, batch, self.grid_for(batch), self.device.index)
        poll = polled(self.tp, batch, self.device)
        dies = self.dies if args[2] == len(self.dies) else ()  # one CTA per SM
        static_groups = bool(self.static.get(batch))
        fast = bool(self.fast.get(batch))
        if fast:
            rubin16 = rubin_experts.require("the fast exchange").experts_rubin
            census = rubin_experts.require("the fast exchange").experts_rubin64
            need = ExpertsGeometry(self.tp, slots=self.slots).workspace_bytes
            need = rubin16.peers_offset(need, census.CENSUS_BYTES)
            need += rubin16.peers_bytes(self.slots)
            need += rubin16.generation_bytes(self.slots)
            assert buffers["workspace"].numel() >= need, "no peer slots (scratch)"
        code = compile_rubin(
            *args, mode, self.slots, poll, dies, static_groups, fast,
            w2_pitch=self.w2_pitch,
        )  # fmt: skip
        check_residency(code, self.device.index, args[2], 384, "Kimi K3 MoE experts")
        self.rubin.add(batch)
        ws, plan = (tensor(buffers[k]) for k in ("workspace", "plan"))
        work = (code, publish, (plan,), self.views[0], None)
        self.prepared[batch] = (out, tensor(out), ws, *work)
        weights = (self.weights[0], self.weights[2])
        self.addresses[batch] = tuple(c.Int64(w.data_ptr()) for w in weights)

    def prepare_rubin64(self, batch, buffers, out, publish, mode):
        """`grouped64` rows on `RubinGroupedExpertsKernel` (routing wrote the plan)."""
        grid = self.grid_for(batch)
        poll = polled64(self.tp, batch, self.q) and "ids" in buffers
        code = compile_rubin64(
            self.experts, batch, grid, self.device.index, mode, self.slots,
            self.dies, bool(self.static.get(batch)), self.zones.get(batch, 12),
            poll, w2_pitch=self.w2_pitch, fc2=self.fc2_modes.get(batch, 0),
        )  # fmt: skip
        if poll:
            self.ids_box[batch] = tensor(buffers["ids"])
        check_residency(code, self.device.index, grid, 384, "Kimi K3 MoE experts")
        ws = tensor(buffers["workspace"])
        plan = (tensor(buffers["plan"]),)
        work = (code, publish, plan, self.views[0], None)
        self.prepared[batch] = (out, tensor(out), ws, *work)
        weights = (self.weights[0], self.weights[2])
        self.addresses[batch] = tuple(c.Int64(w.data_ptr()) for w in weights)

    def group(self, ids):
        """Pregrouped batches prepared `early`: the unit-table kernel (run it on the
        stream after routing; `run` then skips it)."""
        group = self.prepared[ids.shape[0]][7]
        if group is not None and group[2]:
            self.launch_group(ids, group)

    def launch_group(self, ids, group):
        code, ws, _ = group
        code(tensor(ids), ws, c.Int32(ids.shape[0]), stream(self.device))

    def grid_for(self, batch):
        return self.grids.get(batch, self.grid)

    def prepare_wide(self, batch, buffers, out, publish, planned):
        """Rubin `WIDE` rows: the Rubin wide engine at `WIDE`'s stream width with
        `publish` = ("local", partial): this rank's partial latent rows into
        partial[:batch] (BF16 [>= batch, 3584]; `run` returns it), the routing
        weights passed to `run`; the plan (64-row blocks) as the routing kernel
        wrote it (`planned`) or written by `run` from x first. `publish` (): the
        pair rows into `out` is not offered (16 x the bytes). Above WIDE_MAX rows: the
        `wide_chunks` launches, each into its rows of the local partial (a
        "twoshot" push needs one launch: `tail_rows.EXPERTS_PUSH` stops at
        WIDE_MAX)."""
        if not (self.wide.get(batch) and rubin64(self.tp, 64, self.device)):
            raise ValueError(f"B{batch}: no Rubin wide experts at these rows")
        twoshot = len(publish) == 4 and publish[0] == "twoshot"
        if not (twoshot or (len(publish) == 2 and publish[0] == "local")):
            raise ValueError(f"B{batch}: wide experts publish into a local box")
        partial = out if twoshot else publish[1]
        assert partial.shape[0] >= batch and partial.shape[1] == 3584
        plan = buffers["plan"]
        assert plan.numel() >= wide_capacity(batch) // 64 * PLAN_BYTES
        chunks = wide_chunks(batch)
        if len(chunks) == 1:
            self.prepared[batch] = self.wide_work(
                batch, batch, buffers, out, publish, planned, plan
            )
            return
        if twoshot:
            raise ValueError(f"B{batch}: wide experts push from one launch only")
        for start, rows in chunks:
            part = ("local", partial[start : start + rows])
            blocks = plan[start // 64 * PLAN_BYTES :]
            key = (batch, start)
            self.prepared[key] = self.wide_work(
                key, rows, buffers, part[1], part, planned, blocks
            )
        self.chunks[batch] = chunks, partial[:batch]
        logger.info_once(
            "Kimi K3 MoE wide experts: %d rows in %d launches of %s rows",
            batch, len(chunks), "/".join(str(n) for _, n in chunks), scope="global",
        )  # fmt: skip

    def wide_work(self, key, batch, buffers, out, publish, planned, plan):
        """One Rubin wide engine launch of `batch` rows (at most WIDE_MAX): its
        `prepared` entry (and `addresses` under `key`); `plan`: the plan bytes
        from its first row's 64-row block."""
        twoshot = publish[0] == "twoshot"
        partial = out if twoshot else publish[1]
        grid = self.grid_for(batch)
        static_groups = bool(self.static.get(batch))
        mode, cap = ("twoshot", publish[1].shape[1]) if twoshot else ("local", 0)
        pool = (self.wide_pool.get(batch, 12), 6)
        stages = self.wide_stages.get(batch)
        code = compile_wide(
            self.experts, batch, grid, self.device.index, self.slots, self.dies,
            static_groups, self.wide[batch], mode, cap, pool, w2_pitch=self.w2_pitch,
            stages=stages,
        )  # fmt: skip
        check_residency(code, self.device.index, grid, 384, "Kimi K3 MoE experts")
        width, slots = (self.wide[batch], self.slots)
        kernel = wide_kernel(self.experts, slots, slots, batch, width)
        assert buffers["workspace"].numel() >= kernel.workspace_bytes, (
            "scratch too small"
        )
        if self.dies and "homes" not in buffers:  # once per scratch (every capacity)
            buffers["homes"] = stage_homes(buffers["workspace"], kernel)
        ws = tensor(buffers["workspace"])
        box: tuple = (c.Int64(partial.data_ptr()),)
        if twoshot:  # ("twoshot", receive slots, owners' bases, this rank's slot)
            recv, peers, rslot = publish[1:]
            box = (to_cute(recv), to_cute(peers, 16), c.Int32(rslot))
        writer = () if planned else (compile_wide_plan(batch, self.device.index),)
        work = (code, box, (tensor(plan), *writer), self.views[0], None)
        weights = (self.weights[0], self.weights[2])
        self.addresses[key] = tuple(c.Int64(w.data_ptr()) for w in weights)
        return (partial[:batch], tensor(out), ws, *work)

    def grouped64(self, batch):
        """Rows on `RubinGroupedExpertsKernel` (`RUBIN64`, `RUBIN64_VERIFY`)."""
        if rubin64(self.tp, batch, self.device):
            return True
        return bool(self.rows64.get(batch)) and rubin64(self.tp, 64, self.device)

    def run(self, x, ids, weights=None, ahead=None):
        """`ahead`: the next weights' [PREFETCH_ROWS, 2] (address, bytes) table, for
        batches prepared `ahead`."""
        batch = x.shape[0]
        if batch not in self.chunks:
            return self.launch(batch, x, ids, weights, ahead)
        chunks, partial = self.chunks[batch]
        for start, rows in chunks:  # (Rubin wide rows above WIDE_MAX: `wide_chunks`)
            end = start + rows
            flat = weights[16 * start : 16 * end]  # (`WideExperts`: [M * 16])
            self.launch((batch, start), x[start:end], ids[start:end], flat)
        return partial

    def launch(self, key, x, ids, weights=None, ahead=None):
        batch = x.shape[0]
        out, output, workspace, code, box, plan, maps, group = self.prepared[key]
        output = tensor(weights) if box else output
        source = to_cute(x, 16)
        if plan is not None:
            if len(plan) > 1:
                plan[1](source, plan[0], stream(self.device))
            source = plan[0]
        if group is not None and not group[2]:
            self.launch_group(ids, group)
        mailbox = self.ids_box.get(key)  # polled grouped rows read the ids mailbox
        ids = mailbox if mailbox is not None else tensor(ids)
        args = (source, ids, maps, *self.views[1:], workspace, output)
        extra = self.addresses.get(key, ())  # Rubin launches: the weight addresses
        tail = (to_cute(ahead, 16),) if self.ahead.get(key) else ()
        code(
            *args, c.Int32(batch), *self.scalars, *box, *extra, *tail,
            stream(self.device),
        )  # fmt: skip
        return out


class WideExperts:
    """Seam S5's routed experts (`run(latent, topk_weights, topk_ids)` -> partial) on
    the Rubin wide engines for TP16 verify rows above 64 (`WIDE`): `run` writes this
    rank's routed partial [M, 3584] BF16 (the top-k weighted sum over the rank's share
    of the intermediate dimension, before the TP reduction; the finalize's FP32 FMA
    chain in slot order) into the partial buffer its row count was prepared with.
    Numerics: the 64-row experts' (MXFP8 activations, K64 MMA grouping), not bitwise
    equal to the stock kernel. Prepare outside CUDA graph captures."""

    def __init__(self, experts, buffers, partials, *, planned, pushed=None):
        """`experts`: the layer's `PersistentExperts` (q > 1, weights `place`d);
        `buffers`: `scratch(tp, device, rows=)` for the largest row count;
        `partials`: {rows: BF16 [>= rows, 3584], written at every call};
        `planned`: the routing in front wrote the plan (MXFP8 latent, 64-row blocks)
        into buffers["plan"] (`front_rows.FrontRows`), else `run` writes it from
        `latent` first (`WidePlanKernel`); `pushed`: {rows: (receive slots,
        owners' bases, this rank's slot)} of the wide tail's two-shot latent box
        (`tail_rows`' `experts_box`): those rows' finalize pushes the latent
        columns to their owners, so the tail only reduces; the partial buffer is then
        not written."""
        self.experts, self.partials = experts, dict(partials)
        pushed = pushed or {}
        # (the grid each wide row launches on: the persistent grid less SharedDown's
        # SMs, `moe.prepared`; frozen build: 208 at rows 72-96, 212 at 104-128)
        logger.info_once(
            "Kimi K3 MoE wide experts grid per row: %s",
            ", ".join(f"{r}:{experts.grid_for(r)}" for r in sorted(self.partials)),
            scope="global",
        )  # fmt: skip
        for rows, partial in self.partials.items():
            publish = (
                ("twoshot", *pushed[rows]) if rows in pushed else ("local", partial)
            )
            experts.prepare_wide(rows, buffers, partial, publish, planned)

    def run(self, latent, topk_weights, topk_ids, out=None):
        """`latent` [M, 3584] BF16, `topk_weights` [M, 16] BF16, `topk_ids`
        [M, 16] int32 (as the front's routing writes them: no conversion launches)."""
        rows = latent.shape[0]
        partial = self.partials[rows][:rows]
        if out is not None and out.data_ptr() != partial.data_ptr():
            raise ValueError(f"B{rows}: wide experts write the prepared partial only")
        if topk_weights.dtype != torch.bfloat16 or topk_ids.dtype != torch.int32:
            raise ValueError("wide experts take BF16 top-k weights and int32 ids")
        return self.experts.run(latent, topk_ids, topk_weights.reshape(-1))
