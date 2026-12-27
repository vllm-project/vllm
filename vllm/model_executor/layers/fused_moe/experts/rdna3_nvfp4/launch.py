# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from .common import _cached_launch, _launch_palette_impl, _output_coordinates
from .config import BLOCK, BLOCK_M, DOWN, TAIL_ROWS, THREADS, situ_config_error
from .cooperative import _launch_cooperative_impl
from .dot import (
    _launch_direct_impl,
    _launch_direct_reduce_impl,
    _launch_dot_gate_impl,
)
from .grouped import _launch_wave_impl
from .schedule import _launch_schedule_impl, _launch_worklist_impl
from .selector import Schedule
from .workspace import workspace_plan


def moe_nvfp4(
    x,
    w1,
    w2,
    s1,
    s2,
    g1,
    g2,
    topk_weights,
    topk_ids,
    out,
    activated,
    workspace,
    *,
    activation: MoEActivation = MoEActivation.SILU,
    situ_beta: float | None = None,
    situ_linear_beta: float | None = None,
):
    if activation == MoEActivation.SITU:
        reason = situ_config_error(situ_beta, situ_linear_beta)
        if reason:
            raise ValueError(reason)
    gate_act = (activation.value, situ_beta or 0.0, situ_linear_beta or 0.0)
    T, H = x.shape
    E, intermediate, TOP_K = w1.size(0), w1.size(1) // 2, topk_ids.size(1)
    if not T:
        return
    shape = H, E, intermediate, TOP_K
    plan = workspace_plan(T, TOP_K, E, H, intermediate)
    R, schedule = plan.routes, plan.schedule
    s1, s2 = s1.view(torch.uint8), s2.view(torch.uint8)
    storage = plan.views(activated, workspace)
    act, parts = storage["activated"], storage["parts"]
    table = storage["palette"]
    ids, weights = topk_ids.view(-1), topk_weights.view(-1)
    with torch.accelerator.device_index(x.device.index):
        stream = fx.Stream(torch.cuda.current_stream(x.device))
        if schedule is Schedule.STRIPS:
            banks = min(E, R)
            strips = not plan.direct_order
            _launch_palette_impl(g1, g2, table, ids, E, False, stream)
            _launch_direct_impl(
                x,
                w1,
                s1,
                table[:banks],
                weights,
                ids,
                act,
                E,
                intermediate,
                H,
                TOP_K,
                gate_act,
                plan.gate_dot,
                _aligned(x, w1, s1, 4),
                strips,
                stream,
            )
            _launch_direct_impl(
                act,
                w2,
                s2,
                table[banks:],
                weights,
                ids,
                parts,
                E,
                H,
                intermediate,
                TOP_K,
                DOWN,
                plan.down_dot,
                _aligned(act, w2, s2, 4),
                strips,
                stream,
            )
            _launch_direct_reduce_impl(parts, ids, out, H, E, TOP_K, stream)
        else:
            _schedule(ids, storage, E, plan, stream)
            # A sparse global worklist already has per-expert counts.
            sparse = R < E and "counts" in storage
            _launch_palette_impl(
                g1,
                g2,
                table,
                storage["counts"] if sparse else ids,
                E,
                sparse,
                stream,
            )
            _gate(x, w1, s1, weights, storage, shape, plan, gate_act, stream)
            _down(w2, s2, weights, storage, shape, plan, stream)
            wide = schedule is Schedule.LONG and H == 2048 and TOP_K == 8
            workers = 768 if wide else THREADS
            _launch_moe_nvfp4(
                parts, ids, out, storage["total"], H, E, TOP_K, workers, stream
            )


def _aligned(a, w, scales, width):
    return (
        a.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
        and scales.data_ptr() % width == 0
    )


def _schedule(ids, storage, experts, plan, stream):
    rows, schedule = plan.rows, plan.schedule
    mixed = schedule is Schedule.MIXED
    sorted_ids, tiles, total = storage["sorted_ids"], storage["tiles"], storage["total"]
    # The JIT removes unused lists. Pass an existing rank-two
    # tensor for each absent argument, without allocating extra descriptors.
    gate_tiles = storage.get("light", storage.get("gate_tiles", tiles))
    if "counts" not in storage:
        _launch_schedule_impl(
            ids,
            sorted_ids,
            tiles,
            gate_tiles,
            total,
            experts,
            rows,
            plan.gate_rows,
            mixed,
            stream,
        )
    else:
        _launch_worklist_impl(
            ids,
            storage["counts"],
            storage["offsets"],
            storage["cursors"],
            sorted_ids,
            tiles,
            gate_tiles,
            storage.get("short_down", tiles),
            total,
            experts,
            rows,
            plan.gate_rows,
            mixed,
            stream,
        )


def _gate(x, w1, s1, weights, storage, shape, plan, activation, stream):
    H, E, intermediate, TOP_K = shape
    rows, schedule = plan.rows, plan.schedule
    act, table = storage["activated"], storage["palette"]
    ids, tiles, total = storage["sorted_ids"], storage["tiles"], storage["total"]
    if schedule is Schedule.LONG:
        rows, tiles, total = plan.gate_rows, storage["gate_tiles"], total[2:]
    if schedule is Schedule.LONG and rows != BLOCK_M:
        _launch_cooperative_impl(
            x,
            w1,
            s1,
            table[:E],
            weights,
            ids,
            tiles,
            total,
            act,
            intermediate,
            H,
            TOP_K,
            activation,
            rows,
            _aligned(x, w1, s1, 2),
            stream,
        )
    elif schedule is not Schedule.BATCHED:
        _launch_wave_impl(
            x,
            w1,
            s1,
            table[:E],
            weights,
            ids,
            tiles,
            tiles,
            total,
            act,
            intermediate,
            H,
            TOP_K,
            activation,
            _aligned(x, w1, s1, 8),
            rows,
            False,
            w1.numel() >= 2**31,
            stream,
        )
    if schedule in (Schedule.BATCHED, Schedule.MIXED):
        dots = storage["light"] if schedule is Schedule.MIXED else storage["gate_tiles"]
        stride = 16 if schedule is Schedule.MIXED and plan.routes > 5 * E else 0
        _launch_dot_gate_impl(
            x,
            w1,
            s1,
            table[:E],
            ids,
            dots,
            total[2:],
            act,
            intermediate,
            H,
            TOP_K,
            activation,
            plan.gate_dot,
            _aligned(x, w1, s1, 4),
            stride,
            stream,
        )


def _down(w2, s2, weights, storage, shape, plan, stream):
    H, E, intermediate, TOP_K = shape
    act, parts, table = storage["activated"], storage["parts"], storage["palette"]
    ids, tiles, total = storage["sorted_ids"], storage["tiles"], storage["total"]
    if plan.schedule is not Schedule.LONG:
        _launch_wave_impl(
            act,
            w2,
            s2,
            table[E:],
            weights,
            ids,
            tiles,
            storage.get("light", tiles),
            total,
            parts,
            H,
            intermediate,
            TOP_K,
            DOWN,
            _aligned(act, w2, s2, 8),
            plan.rows,
            plan.schedule is Schedule.MIXED,
            w2.numel() >= 2**31,
            stream,
        )
        return
    for work, count, height in (
        (tiles, total, BLOCK),
        (storage["short_down"], total[3:], TAIL_ROWS),
    ):
        _launch_cooperative_impl(
            act,
            w2,
            s2,
            table[E:],
            weights,
            ids,
            work,
            count,
            parts,
            H,
            intermediate,
            TOP_K,
            DOWN,
            height,
            _aligned(act, w2, s2, 2),
            stream,
        )


@flyc.kernel
def _moe_nvfp4(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    tile_count: fx.Tensor,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    WORKERS: fx.Constexpr,
):
    T = fx.get_scalar(out.shape[0])
    token, channel = _output_coordinates(T, H, WORKERS)
    if channel < H:
        total = fx.Float32(0)
        # A full worklist proves that down wrote every route. This test
        # is uniform for the whole grid and uses the current replay's count.
        all_valid = tile_count[1] == T * TOP_K
        if all_valid:
            for slot in fx.range_constexpr(TOP_K):
                route = token * TOP_K + slot
                contribution = contributions[route, channel].to(fx.Float32)
                total = total + contribution
        else:
            # Invalid routes have no initialized contribution. Skip them
            # even when the caller reuses a buffer from a previous replay.
            for slot in fx.range_constexpr(TOP_K):
                route = token * TOP_K + slot
                expert = ids[route]
                if (expert >= 0) & (expert < E):
                    contribution = contributions[route, channel].to(fx.Float32)
                    total = total + contribution
        out[token, channel] = total.to(fx.BFloat16)


@flyc.jit
def _moe_launcher(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    tile_count: fx.Tensor,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    WORKERS: fx.Constexpr,
    stream: fx.Stream,
):
    T = fx.get_scalar(out.shape[0])
    _moe_nvfp4(contributions, ids, out, tile_count, H, E, TOP_K, WORKERS).launch(
        grid=(fx.ceildiv(H, WORKERS), T, 1),
        block=(WORKERS, 1, 1),
        stream=stream,
    )


_COMPILED_MOE = {}


def _launch_moe_nvfp4(
    contributions,
    ids,
    out,
    tile_count,
    H,
    E,
    TOP_K,
    WORKERS,
    stream,
):
    _cached_launch(
        _COMPILED_MOE,
        _moe_launcher,
        (contributions, ids, out, tile_count),
        ((0,), (0,), (0,), ()),
        (H, E, TOP_K, WORKERS),
        stream,
    )
