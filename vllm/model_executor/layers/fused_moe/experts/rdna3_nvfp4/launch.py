# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .common import _launch_palette_impl, _output_coordinates
from .config import THREADS, WAVE, Config
from .cooperative import _launch_cooperative_impl
from .direct import (
    _launch_direct_impl,
    _launch_direct_reduce_impl,
)
from .grouped import _launch_dot_gate_impl, _launch_wave_impl
from .schedule import _launch_schedule_impl, _launch_worklist_impl
from .workspace import workspace_plan


def moe_nvfp4(
    x, w1, w2, s1, s2, g1, g2, topk_weights, topk_ids, out, activated, workspace
):
    T, H = x.shape
    E, intermediate, TOP_K = w1.size(0), w1.size(1) // 2, topk_ids.size(1)
    if not T:
        return
    shape = T, H, E, intermediate, TOP_K
    plan = workspace_plan(T, TOP_K, E, H, intermediate)
    R, preset = plan.routes, plan.schedule
    s1, s2 = s1.view(torch.uint8), s2.view(torch.uint8)
    storage = plan.views(activated, workspace)
    act, parts = storage["activated"], storage["parts"]
    table = storage["palette"]
    ids, weights = topk_ids.view(-1), topk_weights.view(-1)
    with torch.accelerator.device_index(x.device.index):
        stream = fx.Stream(torch.cuda.current_stream(x.device))
        if preset in (Config.DIRECT, Config.STRIPS):
            banks = min(E, R)
            strips = preset is Config.STRIPS
            _launch_palette_impl(g1, g2, table, ids, E, banks, False, stream)
            _launch_direct_impl(
                x,
                w1,
                s1,
                table[:banks],
                weights,
                ids,
                R,
                E,
                act,
                intermediate,
                H,
                TOP_K,
                True,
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
                R,
                E,
                parts,
                H,
                intermediate,
                TOP_K,
                False,
                _aligned(act, w2, s2, 4),
                strips,
                stream,
            )
            _launch_direct_reduce_impl(parts, ids, out, T, H, E, TOP_K, stream)
        else:
            _schedule(ids, storage, R, E, plan, stream)
            # A sparse global worklist already has per-expert counts.
            sparse = R < E and "counts" in storage
            _launch_palette_impl(
                g1,
                g2,
                table,
                storage["counts"] if sparse else ids,
                E,
                E,
                sparse,
                stream,
            )
            if preset is Config.LONG:
                _cooperative(x, w1, w2, s1, s2, weights, storage, shape, stream)
            else:
                _grouped(x, w1, w2, s1, s2, weights, storage, shape, plan, stream)
            _launch_moe_nvfp4(parts, ids, out, storage["total"], T, H, E, TOP_K, stream)


def _aligned(a, w, scales, width):
    return (
        a.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
        and scales.data_ptr() % width == 0
    )


def _schedule(ids, storage, routes, experts, plan, stream):
    rows, preset = plan.rows, plan.schedule
    mixed = preset is Config.MIXED
    sorted_ids, tiles, total = storage["sorted_ids"], storage["tiles"], storage["total"]
    # The JIT removes unused lists. Pass an existing rank-two
    # tensor for each absent argument, without allocating extra descriptors.
    gate_tiles = storage.get("light", storage.get("gate_tiles", tiles))
    if "counts" not in storage:
        threads = WAVE * math.ceil(max(routes, experts) / WAVE)
        _launch_schedule_impl(
            ids,
            sorted_ids,
            tiles,
            gate_tiles,
            total,
            routes,
            experts,
            rows,
            mixed,
            threads,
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
            routes,
            experts,
            rows,
            mixed,
            stream,
        )


def _grouped(x, w1, w2, s1, s2, weights, storage, shape, plan, stream):
    _, H, E, intermediate, TOP_K = shape
    rows, preset = plan.rows, plan.schedule
    act, parts, table = storage["activated"], storage["parts"], storage["palette"]
    ids, tiles, total = storage["sorted_ids"], storage["tiles"], storage["total"]
    mixed = preset is Config.MIXED
    light = storage.get("light", tiles)
    # MEDIUM uses only WMMA. BATCHED uses only dot for gate/up.
    # MIXED issues both gates against disjoint subsets of the same worklist.
    if preset is not Config.BATCHED:
        _launch_wave_impl(
            x,
            w1,
            s1,
            table[:E],
            weights,
            ids,
            tiles,
            light,
            total,
            act,
            intermediate,
            H,
            TOP_K,
            True,
            _aligned(x, w1, s1, 8),
            rows,
            False,
            w1.numel() >= 2**31,
            tiles.shape[0],
            stream,
        )
    if preset is not Config.MEDIUM:
        dots = light if mixed else storage["gate_tiles"]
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
            _aligned(x, w1, s1, 4),
            dots.shape[0],
            stream,
        )
    _launch_wave_impl(
        act,
        w2,
        s2,
        table[E:],
        weights,
        ids,
        tiles,
        light,
        total,
        parts,
        H,
        intermediate,
        TOP_K,
        False,
        _aligned(act, w2, s2, 8),
        rows,
        mixed,
        w2.numel() >= 2**31,
        tiles.shape[0],
        stream,
    )


def _cooperative(x, w1, w2, s1, s2, weights, storage, shape, stream):
    _, H, E, intermediate, TOP_K = shape
    act, parts, table = storage["activated"], storage["parts"], storage["palette"]
    ids, tiles, total = storage["sorted_ids"], storage["tiles"], storage["total"]
    gate_tiles = storage["gate_tiles"]
    _launch_cooperative_impl(
        x,
        w1,
        s1,
        table[:E],
        weights,
        ids,
        gate_tiles,
        total[2:],
        act,
        intermediate,
        H,
        TOP_K,
        True,
        False,
        _aligned(x, w1, s1, 2),
        gate_tiles.shape[0],
        stream,
    )
    for work, count, tail in (
        (tiles, total, False),
        (storage["short_down"], total[3:], True),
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
            False,
            tail,
            _aligned(act, w2, s2, 2),
            work.shape[0],
            stream,
        )


@flyc.kernel
def _moe_nvfp4(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    tile_count: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
):
    token, channel = _output_coordinates(T, H, THREADS)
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
def _launch_moe_nvfp4(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    tile_count: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    stream: fx.Stream,
):
    _moe_nvfp4(contributions, ids, out, tile_count, T, H, E, TOP_K).launch(
        grid=(fx.ceildiv(H, THREADS), T, 1),
        block=(THREADS, 1, 1),
        stream=stream,
    )
