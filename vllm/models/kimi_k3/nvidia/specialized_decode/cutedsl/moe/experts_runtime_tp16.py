# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
"""Persistent routed experts for B<=WIDE_ROWS (B>8: grouped units of <=8 tokens per
expert; B>64: the wide grouped engine, always pregrouped, over its own wide
workspace) over one shared core and model-owned workspace. The entry wait completes
the predecessor (incl. workspace rearm/counters) before shared state is read; output
rows keep the caller's top16 order."""

import functools

import cuda.bindings.driver as cuda
import cutlass as c
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import (
    check_residency,
    fake,
    stream,
    tensor_maps,
    to_cute,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.policy import (
    STEP_CAP,
    W112,
    batch_table,
)

from .experts_tp16 import (
    LIST_WORDS,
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


def tensor(value, align=16):
    return to_cute(value.reshape(-1), align)


def streamed(batch):
    """B<=8 on the incremental producer at B4-8 (measured faster in A/B); B1-2 keep
    the previous producer."""
    return bool(batch_table("4-8:1").get(batch, 0))


def pregrouped(tp, batch):
    """B>8 experts read the unit table a one-CTA kernel builds after routing, beside
    the fused shared expert."""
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
# K31_W112 (`policy.W112`): the full step's 65-112 rows (the wide listed engine)
# balance their FC2(B) tail by claims too (`ExpertsKernel.list_windows` gives window 3
# the victims' units). A stolen grain is computed exactly as by its owner.
if W112:
    STEAL = "9-112:1"


def static(batch):
    """Streamed B<=8 with TP8 FC2 pairs: the MMA warp walks the producer's static
    schedule (`ExpertsKernel.consume_static`). The grouped engines keep the slot
    metadata."""
    return bool(batch_table(STATIC).get(batch, 0))


STATIC = "4-8:1"


def dynamic(batch):
    """Static B<=8: FC2 tile-pair jobs claimed from a grid-wide counter
    (`ExpertsKernel.dynamic`): CTA stream rates vary per call, so a static FC2
    slice would leave the slowest CTA as the kernel's tail."""
    return static(batch) and bool(batch_table(DYNAMIC).get(batch, 0))


DYNAMIC = "4-8:1"


def tables(spec, default):
    """Per-TP batch tables from "<tp>=<table>;..." ("1": `default`)."""
    out: dict[int, dict] = {8: {}, 16: {}}
    spec = default if spec == "1" else "" if spec == "0" else spec
    for part in filter(None, spec.split(";")):
        tp, _, table = part.partition("=")
        out[int(tp)] = batch_table(table)
    return out


# EXP8: batches whose experts run the claimed work list (`ExpertsKernel.claimed`:
# FC2 tile pairs (TP16: tiles) per claim; bit-identical outputs). CLAIMED: the TP8
# verify batches of two and three requests at k = 4. Empty here; TP16 B8 is claimed
# by `PersistentExperts.prepare`.
# EXP8_GRID: their launch grids (default: the static engine's grid, whose split
# cuts the FC1 tiles either way).
CLAIMED = "8=10:1,15:2"
EXP8 = tables("", CLAIMED)
EXP8_GRID = tables("", "")
# CLAIMED_WIDE: more claimed batches (the TP8 verify batches of four to nine requests
# at k = 4), added to EXP8's tables when enabled; empty here.
CLAIMED_WIDE = "8=20:1,25:2,30:1,35:2,40:2,45:2"
for _tp, _table in tables("", CLAIMED_WIDE).items():
    EXP8[_tp].update(_table)
# Claimed grouped batches release the experts at the routing kernel's entry
# (front.EARLY_ROUTE; here the standalone plan writer's), so their launch and the
# prologue's pre-wait pass overlap routing as they did the unit-table kernel.
EXP8_EARLY = True


def splitfin():
    """SPLITFIN: the B8 finalize runs as its own kernel (`compile_final`); off."""
    return False


def ahead_mode(claimed8=False):
    """The ahead-prefetch mode. T8 dyn16 (AHEAD_EARLY off): "end" = bulk L2 prefetch
    after the producer's last
    weight TMA (the default path); "touch" = warp 3's throttled line touches during the
    stream (AHEAD_TOUCH3 in
    flight per lane), no bulk prefetch; "both". Claimed T8 ("lsu"): "lsu" = the producer
    warp's 32 lanes prefetch
    the CTA's share as 128 B LSU line prefetches right after its last weight TMA; "end"
    = lane 0's 16 KB bulk
    prefetches there; "none"."""
    return "lsu" if claimed8 else "end"


# Per-engine options set on the dyn16 and claimed TP16 B8 engines (`_compile_experts`).
# Claimed T8 epilogue bits: 1 = stage only present tokens; 2 = claim final lines from
# the eight counters (ws_lines). The scheduler uses ws_claim + 4.
# CLAIM_WALK reads metadata once per claimed item and walks its known stages;
# all weight/activation waits and the static FC1 reduction boundaries are retained.
# EARLY_EXIT (walked T8): warp 3 frees TMEM once the MMA and epilogue warps are done
# with it (named barrier 6),
# and no CTA-wide teardown barrier follows the finalize: each warp exits on its own.
# STARTPATH (bit mask, `ExpertsKernel.start_knob`): 512 = load and quantize each x round
# before loading the next;
# 256 defers rounds 1-2 as a pair; 0 loads all rounds up front.
# ITEM_META + FC2_LATE=3: acquire claimed-item metadata before its weight bytes, and
# prepare FC2 operands
# before the retained data waits. The issued barriers use the existing misc region; no
# additional shared
# memory is needed.
# EPI_MASK/EPI_PICK: pack the FC2 present-token mask with two multiply reductions and
# select its token value
# with a balanced tree. Same bits, stores, waits, and resource sizes.
# `ptxas`: extra ptxas options for the experts kernel (cute.PtxasOptions; "" = none).
PREPARE_KNOBS = (
    ("ahead_wait", 0),
    ("ahead_hold", 0),
    ("claimed_epilogue", 3),
    ("claim_walk", 1),
    ("early_exit", 1),
    ("startpath", 512),
    ("tail_pf", 0),
    ("fastfirst", 4),
    ("fc2_late", 3),
    ("item_meta", 1),
    ("epi_mask", 1),
    ("epi_pick", 1),
    ("ahead_evl", 0),
    ("ahead_lateskip", 32),
    ("fc2_ready", 0),
    ("desc32", 0),
    ("fc1_unroll", 1),
    ("first_burst", 0),
    ("fc1_xonce", 0),
    ("cut_walk", 0),
    ("stayfin", 0),
    ("staycut", 0),
    ("claim_at", 0),
    ("endk", 0),
    ("ahead_w3", 0),
    ("claim_fc1", 9),
    ("claim_fc2", 0),
    ("claim_depth", 1),
    ("xearly0", 0),
    ("ahead_pre2", 0),
    ("ahead_pre2_sleep", 0),
    ("ahead_w12", 0),
    ("ahead_w12_ctas", 136),
    ("split2", 0),
    ("x_roll", 0),
    ("burst_gap", 0),
    ("first_warm", 0),
    ("first_warm_ctas", 96),
    ("first_direct", 0),
    ("first_pf", 41),
    ("first_pf_ctas", 48),
    ("first_pf_stride", 2),
    ("burst_mode", 0),
    ("ptxas", ""),
    ("mma2", 0),
    ("mma2_spin", 0),
)


def compile_experts(tp, experts, batch, grid, device, publish=False, *knobs):
    extra = PREPARE_KNOBS
    claimed8 = tp == 16 and batch == 8 and len(knobs) > 7 and bool(knobs[7])
    return _compile_experts(
        tp,
        experts,
        batch,
        grid,
        device,
        publish,
        splitfin(),
        ahead_mode(claimed8),
        extra,
        *knobs,
    )


@functools.cache
def _compile_experts(
    tp, experts, batch, grid, device, publish, split, amode, extra, *knobs
):
    """Only code and geometry are cached; no owner tensors or descriptors. `knobs`:
    (B<=8 stream, pregrouped, steal, listed, ahead, static, dynamic[, claimed, the
    static grid that cuts FC1 tiles])."""
    defaults: tuple = (streamed(batch), False, False, False, False, static(batch))
    defaults += (dynamic(batch), 0, 0)
    stream, grouped, steal, listed, ahead, walk, claims, claimed, cuts = (
        knobs + defaults[len(knobs) :]
    )
    capacity = 1 << (batch - 1).bit_length()
    moe = ExpertsKernel(
        tp, capacity, experts, grid, publish, stream, grouped, steal, listed, ahead,
        walk, claims, claimed, cuts,
    )  # fmt: skip
    from .experts_tp16 import FEATURE_BATCHES

    # the default path (static FC2, end-of-stream ahead prefetch)
    if batch not in FEATURE_BATCHES:
        moe.dyn16 = moe.shpf = moe.ahead_early = moe.atmem = moe.pipe = moe.two = False
    # SPLITFIN: the dyn16 engine and the claimed T8 engine.
    moe.splitfin = split and (
        moe.dyn16 or (bool(claimed) and tp == 16 and batch == 8 and not grouped)
    )
    moe.ahead_mode = (
        amode if moe.dyn16 or (moe.claimed and tp == 16 and batch == 8) else "end"
    )
    if moe.dyn16 or (moe.claimed and tp == 16 and batch == 8):
        for attr, value in extra:
            setattr(moe, attr, value)
        # ENDK: the end kernel finalizes (and prefetches the ahead)
        if getattr(moe, "endk", 0):
            moe.splitfin = True
    if (
        moe.claimed
        and not moe.grouped
        and (
            int(getattr(moe, "fastfirst", 0)) == 1
            or int(getattr(moe, "first_warm", 0)) > 0
            or int(getattr(moe, "first_direct", 0)) > 0
        )
    ):
        # Early first-item TMAs overlap `route`: move its first-occurrence table
        # out of weight ring slot 0 into 3584 B appended to the SMEM block.
        if int(getattr(moe, "first_direct", 0)) in (3, 13):
            assert int(getattr(moe, "first_burst", 0)) == 1
            # Three early stages occupy slots 0..2. Slot 4 remains untouched
            # until route's final CTA fence/barrier, so its hash table can live
            # there without appending shared memory to the kernel.
            moe.off_rtable = 4 * 32768
        else:
            moe.off_rtable = (moe.smem_bytes + 127) // 128 * 128
            moe.smem_bytes = moe.off_rtable + 4 * 896
    if (
        moe.claimed
        and tp == 16
        and batch == 8
        and moe.hbuf == 2
        and not moe.overlay
        and getattr(moe, "claim_walk", 0)
    ):
        moe.walked = True
    if int(getattr(moe, "fastfirst", 0)) in (3, 4) and not getattr(
        moe, "walked", False
    ):
        # FASTFIRST=3 publishes the first item's early stages with a placeholder segment
        # mask that only the
        # walker (`consume_claimed`, which reads an item's first record alone) replaces.
        moe.fastfirst = 2
    if (
        getattr(moe, "item_meta", 0)
        and getattr(moe, "walked", False)
        and getattr(moe, "fastfirst", 0) == 4
        and not moe.grouped
    ):
        moe.pipe = True
    flat = lambda n, dtype=c.Uint8, align=16: fake((n,), (1,), dtype, align)
    box = (c.Int64(0), c.Int32(0), c.Int32(0)) if publish else ()
    if publish == "twoshot":  # receive slots, owners' bases, parity x TP + rank
        recv = fake((3 * tp, STEP_CAP, 3584 // tp))
        box = (recv, fake((tp,), None, c.Int64), c.Int32(0))
    x, ids = fake((batch, 3584), (3584, 1)), flat(batch * 16, c.Int32)
    ids = flat(LIST_WORDS, c.Int32) if moe.listed else ids  # the routing lists
    x = flat(plan_bytes(moe.plan_rows)) if moe.grouped else x  # grouped: MXFP8 plan
    scales = (flat(experts * n) for n in (moe.w13_scale_bytes, moe.w2_scale_bytes))
    out = flat(batch * 16 * (1 if publish else 3584), c.BFloat16)
    maps = flat(768 if moe.paired else 256, align=64)
    tensors = (x, ids, maps, *scales, flat(moe.workspace_bytes), out)
    scalars = (c.Int32(batch), *map(c.Float32, (4, 25, 0.25, 0.04)), *box)
    if ahead:  # the next weights' (address, bytes) table
        scalars += (fake((PREFETCH_ROWS, 2), (2, 1), c.Int64),)
        if moe.shpf:  # the shared expert's (address, bytes) rows
            scalars += (fake((2, 2), (2, 1), c.Int64),)
    ptxas = str(getattr(moe, "ptxas", "") or "")
    with torch.accelerator.device_index(device):
        if ptxas:
            return cute.compile[cute.PtxasOptions(ptxas)](
                moe, *tensors, *scalars, make_fake_stream()
            )
        return cute.compile(moe, *tensors, *scalars, make_fake_stream())


def compile_final(tp, capacity, batch, device):
    """SPLITFIN: the B8 finalize kernel (experts_final_tp16.ExpertsFinal); args
    (workspace, weights, mc, parity,
    rank)."""
    knobs = (0, 0, 1, 8)  # wait, sleep, release, warps
    return _compile_final(tp, capacity, batch, device, *knobs)


@functools.cache
def _compile_final(tp, capacity, batch, device, wait, sleep, release, warps):
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import (
        prepare_shared_carveout,
    )

    from .experts_final_tp16 import ExpertsFinal

    geometry = ExpertsGeometry(tp, capacity)
    kernel = ExpertsFinal(
        tp,
        capacity,
        batch,
        geometry.ws_stage,
        warps=warps,
        wait=bool(wait),
        sleep=sleep,
        release=bool(release),
    )
    flat = lambda n, dtype=c.Uint8: fake((n,), (1,), dtype, 16)
    args = (
        flat(geometry.workspace_bytes),
        flat(capacity * 16, c.BFloat16),
        c.Int64(0),
        c.Int32(0),
        c.Int32(0),
    )
    with torch.accelerator.device_index(device):
        code = cute.compile(kernel, *args, make_fake_stream())
    # Request the maximum shared-memory carveout for this kernel.
    return prepare_shared_carveout(code, device, 100)


class EndLauncher:
    """ENDK: the compiled `experts_final_tp16.ExpertsEnd`; called as (workspace,
    weights, mc, parity, rank, ahead, stream)."""

    def __init__(self, code):
        self.code = code

    def __call__(self, *args):
        return self.code(*args)


def compile_end(tp, capacity, batch, device):
    """ENDK: the end kernel (experts_final_tp16.ExpertsEnd)."""
    knobs = (4, 0, 32, 0, 0)  # fwarps, sleep, lateskip, split, grid
    return EndLauncher(_compile_end(tp, capacity, batch, device, *knobs))


@functools.cache
def _compile_end(tp, capacity, batch, device, fwarps, sleep, lateskip, split, grid):
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import (
        prepare_shared_carveout,
    )

    from .experts_final_tp16 import ExpertsEnd

    geometry = ExpertsGeometry(tp, capacity)
    kernel = ExpertsEnd(
        tp,
        capacity,
        batch,
        geometry.ws_stage,
        geometry.ws_end,
        geometry.ws_stay,
        shares=136,
        lateskip=lateskip,
        fwarps=fwarps,
        sleep=sleep,
        split=bool(split),
        grid=grid,
    )
    flat = lambda n, dtype=c.Uint8: fake((n,), (1,), dtype, 16)
    args = (
        flat(geometry.workspace_bytes),
        flat(capacity * 16, c.BFloat16),
        c.Int64(0),
        c.Int32(0),
        c.Int32(0),
        fake((PREFETCH_ROWS, 2), (2, 1), c.Int64),
    )
    with torch.accelerator.device_index(device):
        code = cute.compile(kernel, *args, make_fake_stream())
    return prepare_shared_carveout(code, device, 100)


@functools.cache
def compile_group(tp, experts, batch, grid, device, early=False):
    """The pregrouped experts' unit-table kernel: (ids, workspace, batch); `early`:
    it releases the experts at entry."""
    capacity = 1 << (batch - 1).bit_length()
    kernel = ExpertsGroupKernel(tp, capacity, experts, grid, early=early)
    flat = lambda n, dtype=c.Uint8: fake((n,), (1,), dtype, 16)
    args = (flat(batch * 16, c.Int32), flat(kernel.workspace_bytes), c.Int32(batch))
    with torch.accelerator.device_index(device):
        return cute.compile(kernel, *args, make_fake_stream())


@functools.cache
def compile_plan(batch, device, early=False):
    """Plan writer for callers without the routing kernel's copy role in front."""
    plan = fake((plan_bytes(plan_rows(batch)),), (1,), c.Uint8)
    args = (fake((batch, 3584)), plan, make_fake_stream())
    kernel = ExpertsPlanKernel(batch, early) if early else ExpertsPlanKernel(batch)
    with torch.accelerator.device_index(device):
        return cute.compile(kernel, *args)


def scratch(tp, device, wide=False):
    """Model-owned expert buffers: the workspace and the grouped plan (MXFP8 x, written
    by the routing kernel or `compile_plan`). `wide`: the wide engines' own
    workspace and plan (B > 64), never shared with the B <= 64 engines."""
    geometry = ExpertsGeometry(tp, WIDE_ROWS if wide else 8)
    size, u8 = (geometry.workspace_bytes, torch.uint8)
    workspace = torch.full((size,), 255, device=device, dtype=u8)
    plan = torch.empty(plan_bytes(geometry.plan_rows), device=device, dtype=u8)
    buffers = {"workspace": workspace, "plan": plan}
    if wide:  # the listed engines' routing lists (counts start at 0)
        buffers["lists"] = torch.zeros(LIST_WORDS, device=device, dtype=torch.int32)
    return buffers


# The wide engines fit one CTA per SM and every CTA must be resident: their grid is
# the SM count, capped at the tuned 152 (the FC2 partial slots hold 160 CTAs).
WIDE_GRID = 152


class PersistentExperts:
    def __init__(self, w13, s13, w2, s2, *, beta=4.0, linear_beta=25.0):
        experts, rows, _ = w13.shape
        self.tp, self.grid = (8, 136) if rows == 768 else (16, 152)
        self.device, self.experts = w13.device, experts
        self.weights = (w13, s13, w2, s2)
        # TP8: B3-4 on 148 CTAs; B5-8 publish on 128-136 CTAs, leaving SMs for the
        # one-wave tail; grouped B9-64 on 152.
        # TP16 B8: claimed FC1 tiles and FC2 tile jobs on 136 CTAs (measured faster in
        # A/B), leaving SMs
        # for the shared expert. Its FC1 reduction cuts stay at 144 CTAs, independently
        # of the launch grid.
        grids = "3-4:148,5-6:128,7:132,9-64:152" if self.tp == 8 else "8:136"
        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        grids += f",65-{WIDE_ROWS}:{min(WIDE_GRID, sms)}"  # wide: one CTA per SM
        self.grids = batch_table(grids)
        scalars = (beta, linear_beta, 1 / beta, 1 / linear_beta)
        self.scalars = tuple(map(c.Float32, scalars))
        # The experts kernel uses maps 0-1 (L2 promotion on w13); the TP8 B1 cluster
        # experts use maps 2-4 (w13, w2 two-chunk and one-chunk boxes, promoted); TP8
        # FC2 pairs (B4-64) use map 5 (w2 chunk 2 of 256 rows).
        from .experts_tp16 import W2FULL

        w2_tile = (192, 3, 64) if self.tp == 8 else (128, 2, 64 if W2FULL else 32)
        specs = [(w13, rows, 1792, 28, 64, 2, True), (w2, 3584, *w2_tile, 2, False)]
        if self.tp == 8:
            specs += [specs[0]] + [(w2, 3584, 192, 3, 64, box, True) for box in (2, 1)]
        dtype = cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B
        swizzle = cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B
        l2 = cuda.CUtensorMapL2promotion
        l2 = (l2.CU_TENSOR_MAP_L2_PROMOTION_NONE, l2.CU_TENSOR_MAP_L2_PROMOTION_L2_256B)
        promo = cuda.CUtensorMapL2promotion
        w2_promo = promo.CU_TENSOR_MAP_L2_PROMOTION_NONE
        maps = [
            (weight.data_ptr(), dtype, (128, experts * n, chunks), (row_bytes, stride))
            + (
                (128, 128, box),
                swizzle,
                l2[promote] if i == 0 or self.tp == 8 else w2_promo,
            )
            for i, (weight, n, row_bytes, chunks, stride, box, promote) in enumerate(
                specs
            )
        ]
        if self.tp == 8:
            shape = (128, experts * 3584, 3), (192, 64), (128, 256, 1)
            maps.append((w2.data_ptr(), dtype, *shape, swizzle, l2[False]))
        self.maps = tensor_maps(maps, self.device)
        scales = (tensor(s.view(torch.uint8)) for s in (s13, s2))
        self.views = (to_cute(self.maps[:256], 64), *scales)
        self.all_maps = to_cute(self.maps, 64)  # TP8 FC2 pairs: maps 0-5
        self.prepared, self.ahead = {}, {}

    def prepare(
        self, batch, buffers, out, publish=(), planned=False, twoshot=False,
        early=False, ahead=False, listed=False, claimed=None, release=None,
    ):  # fmt: skip
        """`publish`: (multicast, parity, rank) of the WaveMoeTail latent slot to
        publish (`twoshot`: the `common.twoshot` push box); `planned`: B>8 calls
        find the plan written (by the routing kernel), else run writes it from x first;
        `early`: the caller runs `group` (pregrouped batches) before `run`;
        `listed` (wide): the routing kernel appended the routing lists
        (`buffers["lists"]`, passed to `run` as `ids`) and wrote the plan; no
        unit-table kernel runs. `claimed`: FC2 tile pairs per claim of the claimed
        work list (default: EXP8, TP16 B8: 2; 0: the static engine); `release`: claimed
        grouped batches' plan writer releases them at entry (default EXP8_EARLY)."""
        mode = "twoshot" if twoshot else bool(publish)
        grouped = pregrouped(self.tp, batch)
        listed = listed and batch > 64
        args: tuple = (batch, self.grid_for(batch), self.device.index, mode)
        ahead = ahead and (batch > 8 or streamed(batch))  # the stream() producer
        if claimed is None:
            claimed = EXP8[self.tp].get(batch, 0)
            if self.tp == 16 and batch == 8:
                claimed = int(EXP8[self.tp].get(batch, 2))
        claimed = claimed if (batch > 8 or streamed(batch)) and batch <= 64 else 0
        if claimed:
            # The grouped batches group the routes in the experts kernel itself.
            grouped, cuts = (False, args[1])
            grid = EXP8_GRID[self.tp].get(batch, cuts)
            if self.tp == 16 and batch == 8:
                # Whole tiles retain the static engine's segment boundaries and ordered
                # FP32 additions, even when the scheduler launches fewer CTAs.
                cuts = 144
            args = (batch, grid, self.device.index, mode, streamed(batch), False)
            args += (False, False, ahead, False, False, claimed, cuts)
        else:
            args += (streamed(batch), grouped, stealing(batch), listed, ahead)
            args += (static(batch), dynamic(batch))
        code = compile_experts(self.tp, self.experts, *args)
        # CTAs wait on other clusters' partials: the whole grid must be resident.
        from .experts_tp16 import ATMEM, FEATURE_BATCHES

        threads = (
            512
            if ATMEM
            and self.tp == 16
            and batch in FEATURE_BATCHES
            and streamed(batch)
            and not claimed
            else 384
        )
        if (
            claimed
            and self.tp == 16
            and batch == 8
            and ahead
            and ahead_mode(True) == "lsu"
            and dict(PREPARE_KNOBS)["ahead_w12"] > 0
        ):
            threads = 416  # AHEAD_W12's extra prefetch warp
        check_residency(
            code, self.device.index, args[1], threads, "Kimi K3 MoE experts"
        )
        ws, maps = tensor(buffers["workspace"]), self.views[0]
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
            if claimed and (EXP8_EARLY if release is None else release):
                plan = (plan[0], compile_plan(batch, self.device.index, True))
            plan = plan[:1] if planned else plan
        if grouped and not listed:
            release = early_group(self.tp, batch)
            grouping = compile_group(self.tp, self.experts, *args[:3], release)
            group = grouping, ws, early
        self.prepared[batch] = (out, tensor(out), ws, code, publish, plan, maps, group)
        from .experts_tp16 import DYN

        self.finals = getattr(self, "finals", {})
        if (
            splitfin()
            and DYN > 0
            and mode is True
            and self.tp == 16
            and batch in FEATURE_BATCHES
            and streamed(batch)
            and (not claimed or batch == 8)
            and not grouped
        ):
            self.finals[batch] = compile_final(
                self.tp, capacity, batch, self.device.index
            )
        if (
            dict(PREPARE_KNOBS)["endk"]
            and claimed
            and batch == 8
            and self.tp == 16
            and not grouped
            and ahead
            and publish
        ):
            self.finals[batch] = compile_end(
                self.tp, capacity, batch, self.device.index
            )
        self.ahead[batch] = ahead
        from .experts_tp16 import FEATURE_BATCHES, SHPF

        self.shpf_batches = getattr(self, "shpf_batches", set())
        if SHPF and ahead and batch in FEATURE_BATCHES:
            self.shpf_batches.add(batch)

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

    def run(self, x, ids, weights=None, ahead=None):
        """`ahead`: the next weights' [PREFETCH_ROWS, 2] (address, bytes) table, for
        batches prepared `ahead`."""
        batch = x.shape[0]
        out, output, workspace, code, box, plan, maps, group = self.prepared[batch]
        output = tensor(weights) if box else output
        source = to_cute(x, 16)
        if plan is not None:
            if len(plan) > 1:
                plan[1](source, plan[0], stream(self.device))
            source = plan[0]
        if group is not None and not group[2]:
            self.launch_group(ids, group)
        args = (source, tensor(ids), maps, *self.views[1:], workspace, output)
        tail = (to_cute(ahead, 16),) if self.ahead.get(batch) else ()
        if tail and batch in getattr(self, "shpf_batches", ()):
            tail += (self.shared_view,)
        code(*args, c.Int32(batch), *self.scalars, *box, *tail, stream(self.device))
        final = getattr(self, "finals", {}).get(batch)
        if isinstance(final, EndLauncher):
            final(workspace, output, *box, tail[0], stream(self.device))
        elif final is not None:
            final(workspace, output, *box, stream(self.device))
        return out
