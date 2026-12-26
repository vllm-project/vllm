# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent routed experts for B<=WIDE_ROWS (B>8: grouped units of <=8 tokens per
expert; B>64: the wide grouped engine, always pregrouped, over its own wide
workspace) over one shared core and model-owned workspace. The entry wait completes
the predecessor (incl. workspace rearm/counters) before shared state is read; output
rows keep the caller's top16 order."""

import functools
import os

import cuda.bindings.driver as cuda
import cutlass as c
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream

from ..common.host import check_residency, fake, stream, tensor_maps, to_cute
from ..common.policy import (
    REMAP_ROWS,
    STEP_CAP,
    W112,
    W112_ROWS,
    batch_table,
    low_latency,
    tp16_low_latency,
)
from .experts import (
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
# `policy.W112`: the full step's 65-112 rows (the wide listed engine)
# balance their FC2(B) tail by claims too (`ExpertsKernel.list_windows` gives window 3
# the victims' units). A stolen grain is computed exactly as by its owner.
# K31_W112_STEAL=0 keeps them static.
if W112 and os.environ.get("K31_W112_STEAL", "1") == "1":
    STEAL = f"9-{W112_ROWS}:1"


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


def tables(spec, default):
    """Per-TP batch tables from "<tp>=<table>;..." ("1": `default`)."""
    out: dict[int, dict] = {8: {}, 16: {}, 32: {}}
    spec = default if spec == "1" else "" if spec == "0" else spec
    for part in filter(None, spec.split(";")):
        tp, _, table = part.partition("=")
        out[int(tp)] = batch_table(table)
    return out


# K31_EXP8: batches whose experts run the claimed work list (`ExpertsKernel.claimed`:
# FC2 tile pairs (TP16: tiles) per claim; bit-identical outputs); "1" = CLAIMED, the TP8
# verify batches of two and three requests at k = 4 (measured faster in A/B: exp8 1-GPU
# bench and 8-rank layer chain). Default on with VLLM_KIMI_K3_LOW_LATENCY_DECODE, else
# off. K31_EXP8_GRID: their launch grids (default: the static engine's grid, whose split
# cuts the FC1 tiles either way).
CLAIMED = "8=10:1,15:2"
EXP8 = tables(low_latency("K31_EXP8", "1", ""), CLAIMED)
EXP8_GRID = tables(os.environ.get("K31_EXP8_GRID", ""), "")
# K31_EXP8W: more claimed batches, added to K31_EXP8's tables ("1" = CLAIMED_WIDE, the
# TP8 verify batches of four to nine requests at k = 4, measured faster in A/B: exp8
# 1-GPU bench and 8-rank layer chain). Default on with VLLM_KIMI_K3_LOW_LATENCY_DECODE,
# else off.
CLAIMED_WIDE = "8=20:1,25:2,30:1,35:2,40:2,45:2"
for _tp, _table in tables(low_latency("K31_EXP8W", "1", ""), CLAIMED_WIDE).items():
    EXP8[_tp].update(_table)
# Claimed grouped batches release the experts at the routing kernel's entry
# (front.EARLY_ROUTE; here the standalone plan writer's), so their launch and the
# prologue's pre-wait pass overlap routing as they did the unit-table kernel.
# K31_EXP8_EARLY=0 keeps the late release.
EXP8_EARLY = os.environ.get("K31_EXP8_EARLY", "1") == "1"


@functools.cache
def compile_experts(
    tp, experts, batch, grid, device, publish=False, *knobs, direct=False,
    single_verify=False,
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
    # Standalone TP8 k5 on GB300. REMAP_ROWS is populated only at six
    # verification rows per request. Keep all other claimed paths unchanged.
    compact = (
        tp == 8
        and experts == 896
        and bool(claimed)
        and bool(REMAP_ROWS)
        and batch in (12, 30, 36, 42)
        and torch.cuda.get_device_capability(device) == (10, 3)
    )
    if direct:
        assert batch in (12, 18, 24, 30)
    moe = ExpertsKernel(
        tp, capacity, experts, grid, publish, stream, grouped, steal, listed, ahead,
        walk, claims, claimed, cuts, compact=compact or direct, direct=direct,
    )  # fmt: skip
    # Only the dedicated q=6 provider opts in. A q=1 graph can also have six rows.
    moe.half_prefetch = moe.packed_b2 or (
        single_verify
        and batch == 6
        and grid == 128
        and tp == 8
        and experts == 896
        and claimed == 1
        and ahead
        and not direct
    )
    moe.scan_map = direct and batch in (18, 24, 30)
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
    with torch.accelerator.device_index(device):
        return cute.compile(moe, *tensors, *scalars, make_fake_stream())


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
        # TP16 B8: 144 CTAs leave SMs for the shared expert, which runs beside the
        # routed experts (chosen by an end-to-end A/B at c = 1, k = 7).
        grids = "3-4:148,5-6:128,7:132,9-64:152" if self.tp == 8 else "8:144"
        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        grids += f",65-{WIDE_ROWS}:{min(WIDE_GRID, sms)}"  # wide: one CTA per SM
        self.grids = batch_table(grids)
        scalars = (beta, linear_beta, 1 / beta, 1 / linear_beta)
        self.scalars = tuple(map(c.Float32, scalars))
        # The experts kernel uses maps 0-1 (L2 promotion on w13); the TP8 B1 cluster
        # experts use maps 2-4 (w13, w2 two-chunk and one-chunk boxes, promoted); TP8
        # FC2 pairs (B4-64) use map 5 (w2 chunk 2 of 256 rows).
        w2_tile = (192, 3, 64) if self.tp == 8 else (128, 2, 32)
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
        self.prepared, self.ahead = {}, {}

    def prepare(
        self, batch, buffers, out, publish=(), planned=False, twoshot=False,
        early=False, ahead=False, listed=False, claimed=None, release=None,
        direct=False, single_verify=False,
    ):  # fmt: skip
        """`publish`: (multicast, parity, rank) of the WaveMoeTail latent slot to
        publish (`twoshot`: the `common.twoshot` push box); `planned`: B>8 calls
        find the plan written (by the routing kernel), else run writes it from x first;
        `early`: the caller runs `group` (pregrouped batches) before `run`;
        `listed` (wide): the routing kernel appended the routing lists
        (`buffers["lists"]`, passed to `run` as `ids`) and wrote the plan; no
        unit-table kernel runs. `claimed`: FC2 tile pairs per claim of the claimed
        work list (default: K31_EXP8; 0: the static engine); `release`: claimed
        grouped batches' plan writer releases them at entry (default K31_EXP8_EARLY)."""
        mode = "twoshot" if twoshot else bool(publish)
        grouped = pregrouped(self.tp, batch)
        listed = listed and batch > 64
        args: tuple = (batch, self.grid_for(batch), self.device.index, mode)
        ahead = ahead and (batch > 8 or streamed(batch))  # the stream() producer
        if claimed is None:
            claimed = EXP8[self.tp].get(batch, 0)
            # The direct TP8 k5 B5 graph uses two FC2 tile pairs per claim.
            if direct and batch == 30:
                claimed = 2
        claimed = claimed if (batch > 8 or streamed(batch)) and batch <= 64 else 0
        if claimed:
            # The grouped batches group the routes in the experts kernel itself.
            grouped, cuts = (False, args[1])
            grid = EXP8_GRID[self.tp].get(batch, cuts)
            args = (batch, grid, self.device.index, mode, streamed(batch), False)
            args += (False, False, ahead, False, False, claimed, cuts)
        else:
            args += (streamed(batch), grouped, stealing(batch), listed, ahead)
            args += (static(batch), dynamic(batch))
        code = compile_experts(
            self.tp, self.experts, *args, direct=direct, single_verify=single_verify
        )
        # CTAs wait on other clusters' partials: the whole grid must be resident.
        check_residency(code, self.device.index, args[1], 384, "Kimi K3 MoE experts")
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
        self.ahead[batch] = ahead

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
        code(*args, c.Int32(batch), *self.scalars, *box, *tail, stream(self.device))
        return out


# K31_TP16_EXPERTS: TP16 engines take this module's names from experts_runtime_tp16
# (the routed experts of experts_tp16 at 8 rows, bitwise equal to the experts above;
# other batches keep the same code). Its experts publish for tail_tp16's FastTail7,
# so they are used only with K31_TP16_TAIL (with the default tails the decode step
# stalls). Default on with VLLM_KIMI_K3_LOW_LATENCY_DECODE at TP16.
_TP16_EXPERTS = tp16_low_latency("K31_TP16_EXPERTS")
if _TP16_EXPERTS and not tp16_low_latency("K31_TP16_TAIL"):
    from vllm.logger import init_logger  # noqa: E402

    init_logger(__name__).warning_once(
        "Kimi K3 TP16: K31_TP16_EXPERTS needs K31_TP16_TAIL; default experts kept"
    )
elif _TP16_EXPERTS:
    from . import experts_runtime_tp16 as _tp16  # noqa: E402
    from .experts_runtime_tp16 import *  # type: ignore[assignment]  # noqa: E402, F401, F403

    class PersistentExperts(_tp16.PersistentExperts):  # type: ignore[no-redef]  # noqa: F811
        def attach_shared_down(self, down):
            """The shared expert's down weight [7168, 384] BF16."""
            self.shared_down = down
            self.shared_table = torch.tensor(
                [[down.data_ptr(), down.numel() * down.element_size()], [0, 0]],
                dtype=torch.int64,
                device=down.device,
            )
            self.shared_view = to_cute(self.shared_table, 16)

    scratch = _tp16.scratch  # noqa: F811
