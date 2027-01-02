# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import flydsl.compiler as flyc
import flydsl.expr as fx

from .common import _cached_launch
from .config import (
    BLOCK,
    DOT_LIMIT,
    MAX_LOCAL_ROUTES,
    TAIL_ROWS,
    THREADS,
    WAVE,
)

ROW_BASE = 2 * MAX_LOCAL_ROUTES
DOT_BASE = ROW_BASE * MAX_LOCAL_ROUTES
SCAN_THREADS = 256
SCAN_WAVES = SCAN_THREADS // WAVE


def _dot_rows(rows):
    return (rows <= DOT_LIMIT).select(rows, fx.Int32(0))


def _tail_rows(count, span):
    last = count % span
    return (last <= TAIL_ROWS).select(last, fx.Int32(0))


def _wave_sum(value, lane):
    for j in fx.range_constexpr(WAVE.bit_length() - 1):
        delta = 1 << j
        other = fx.shuffle_up(value, delta, WAVE)
        value = (lane >= delta).select(value + other, value)
    return value


@flyc.kernel
def _schedule_impl(
    ids: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    gate_tiles: fx.Tensor,
    total: fx.Tensor,
    E: fx.Constexpr,
    BM: fx.Constexpr,
    GATE_ROWS: fx.Constexpr,
    MIXED: fx.Constexpr,
):
    # A workgroup-local histogram gives each route a unique row.
    tid = fx.thread_idx.x
    routes = fx.get_scalar(ids.shape[0])
    wave = tid // WAVE
    lane = tid % WAVE
    alloc = fx.SharedAllocator()
    WAVES = (E + WAVE - 1) // WAVE
    PADDED = WAVES * WAVE
    hist = (
        alloc.allocate(fx.Array[fx.Int32, PADDED, 16])
        .peek()
        .view(fx.make_layout(PADDED, 1))
    )
    ends = (
        alloc.allocate(fx.Array[fx.Int32, WAVES, 16])
        .peek()
        .view(fx.make_layout(WAVES, 1))
    )
    if tid < PADDED:
        hist[tid] = fx.Int32(0)
    fx.barrier()
    index = fx.Int32(-1)
    rank = fx.Int32(0)
    if tid < routes:
        index = ids[tid]
        if (index >= 0) & (index < E):
            rank = fx.atomic_add(
                fx.get_iter(hist) + index, 1, syncscope=fx.rocdl.SyncScope.Workgroup
            )
    fx.barrier()

    # Pack rows, WMMA tiles and dot tiles into 11, 10 and 10 bits.
    # With fewer than 1024 experts, at least two of 1024 routes
    # must share a tile. A gate without a descriptor list uses only the first
    # two fields.
    size = fx.Int32(0)
    count = fx.Int32(0)
    inclusive = fx.Int32(0)
    if tid < PADDED:
        size = hist[tid]
        count = fx.ceildiv(size, BM)
        dots = fx.Int32(0)
        if fx.const_expr(GATE_ROWS > 0):
            small = _dot_rows(size) if MIXED else size
            if fx.const_expr(MIXED):
                count = fx.ceildiv(size - small, BM)
            dots = fx.ceildiv(small, GATE_ROWS)
        inclusive = _wave_sum(size + count * ROW_BASE + dots * DOT_BASE, lane)
        if lane == WAVE - 1:
            ends[wave] = inclusive
    fx.barrier()
    if tid < PADDED:
        end = inclusive
        for previous in range(wave):
            end = end + ends[previous]
        first_row = end % ROW_BASE - size
        first_tile = end // ROW_BASE % MAX_LOCAL_ROUTES - count
        if fx.const_expr(GATE_ROWS > 0):
            ng = fx.ceildiv(_dot_rows(size) if MIXED else size, GATE_ROWS)
            base = end // DOT_BASE - ng
            for j in range(ng):
                gate_tiles[base + j, 0] = tid
                gate_tiles[base + j, 1] = first_row + j * GATE_ROWS
                gate_tiles[base + j, 2] = fx.min(GATE_ROWS, size - j * GATE_ROWS)
        hist[tid] = first_row
        for batch in range(count):
            tiles[first_tile + batch, 0] = tid
            tiles[first_tile + batch, 1] = first_row + batch * BM
            tiles[first_tile + batch, 2] = fx.min(BM, size - batch * BM)
        if tid == PADDED - 1:
            total[0] = first_tile + count
            total[1] = end % ROW_BASE
            if fx.const_expr(GATE_ROWS > 0):
                total[2] = end // DOT_BASE
    fx.barrier()
    if (index >= 0) & (index < E):
        sorted_ids[hist[index] + rank] = tid


@flyc.jit
def _schedule_launcher(
    ids: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    gate_tiles: fx.Tensor,
    total: fx.Tensor,
    E: fx.Constexpr,
    BM: fx.Constexpr,
    GATE_ROWS: fx.Constexpr,
    MIXED: fx.Constexpr,
    stream: fx.Stream,
):
    _schedule_impl(
        ids, sorted_ids, tiles, gate_tiles, total, E, BM, GATE_ROWS, MIXED
    ).launch(grid=(1, 1, 1), block=(MAX_LOCAL_ROUTES, 1, 1), stream=stream)


_COMPILED_SCHEDULE = {}


def _launch_schedule_impl(
    ids,
    sorted_ids,
    tiles,
    gate_tiles,
    total,
    E,
    BM,
    GATE_ROWS,
    MIXED,
    stream,
):
    _cached_launch(
        _COMPILED_SCHEDULE,
        _schedule_launcher,
        (ids, sorted_ids, tiles, gate_tiles, total),
        ((0,), (0,), (0,), (0,), ()),
        (E, BM, GATE_ROWS, MIXED),
        stream,
    )


@flyc.kernel
def _clear_impl(counts: fx.Tensor, E: fx.Constexpr):
    expert = fx.block_idx.x * THREADS + fx.thread_idx.x
    if expert < E:
        counts[expert] = fx.Int32(0)


@flyc.kernel
def _count_impl(ids: fx.Tensor, counts: fx.Tensor, E: fx.Constexpr):
    route = fx.block_idx.x * THREADS + fx.thread_idx.x
    routes = fx.get_scalar(ids.shape[0])
    if route < routes:
        expert = ids[route]
        if (expert >= 0) & (expert < E):
            fx.atomic_add(
                fx.get_iter(counts) + expert, 1, syncscope=fx.rocdl.SyncScope.Agent
            )


@flyc.kernel
def _index_impl(
    counts: fx.Tensor,
    offsets: fx.Tensor,
    cursors: fx.Tensor,
    tiles: fx.Tensor,
    gate_tiles: fx.Tensor,
    short_down: fx.Tensor,
    tile_count: fx.Tensor,
    E: fx.Constexpr,
    BM: fx.Constexpr,
    GATE_ROWS: fx.Constexpr,
    MIXED: fx.Constexpr,
):
    # One block scans successive tiles of experts. All lanes participate,
    # including zero-count experts and padding in the last wave.
    tid = fx.thread_idx.x
    scratch = (
        fx.SharedAllocator()
        .allocate(fx.Array[fx.Int32, SCAN_WAVES, 16])
        .peek()
        .view(fx.make_layout(SCAN_WAVES, 1))
    )

    def _scan_tile(value, carry, scratch):
        """Exclusive prefix per expert and cumulative count through this tile."""
        lane = tid % WAVE
        wave = tid // WAVE
        inclusive = _wave_sum(value, lane)
        if lane == WAVE - 1:
            scratch[wave] = inclusive
        fx.barrier()
        if wave == 0:
            subtotal = fx.Int32(0)
            if lane < SCAN_WAVES:
                subtotal = scratch[lane]
            prefix = _wave_sum(subtotal, lane)
            if lane < SCAN_WAVES:
                scratch[lane] = prefix
        fx.barrier()
        offset = carry + inclusive - value
        if wave > 0:
            offset = offset + scratch[wave - 1]
        total = carry + scratch[SCAN_WAVES - 1]
        fx.barrier()
        return offset, total

    rows_total = fx.Int32(0)
    tiles_total = fx.Int32(0)
    gates_total = fx.Int32(0)
    tails_total = fx.Int32(0)
    for batch in range(fx.ceildiv(E, SCAN_THREADS)):
        expert = batch * SCAN_THREADS + tid
        size = fx.Int32(0)
        if expert < E:
            size = counts[expert]
        extra = fx.Int32(0)
        if fx.const_expr(BM == BLOCK):
            extra = _tail_rows(size, BM)
        elif fx.const_expr(MIXED):
            extra = _dot_rows(size)
        num_tiles = fx.ceildiv(size - extra, BM)
        start, rows_total = _scan_tile(size, rows_total, scratch)
        first_tile, tiles_total = _scan_tile(num_tiles, tiles_total, scratch)
        if fx.const_expr(BM == BLOCK):
            has_tail = (extra > 0).select(fx.Int32(1), fx.Int32(0))
            tail, tails_total = _scan_tile(has_tail, tails_total, scratch)
            if extra > 0:
                short_down[tail, 0] = expert
                short_down[tail, 1] = start + size - extra
                short_down[tail, 2] = extra
        if fx.const_expr(GATE_ROWS > 0):
            ng = fx.ceildiv(extra if MIXED else size, GATE_ROWS)
            gate_base, gates_total = _scan_tile(ng, gates_total, scratch)
            for j in range(ng):
                gate_tiles[gate_base + j, 0] = expert
                gate_tiles[gate_base + j, 1] = start + j * GATE_ROWS
                gate_tiles[gate_base + j, 2] = fx.min(size - j * GATE_ROWS, GATE_ROWS)
        if expert < E:
            offsets[expert] = start
            cursors[expert] = fx.Int32(0)
        for tile in range(num_tiles):
            local_start = tile * BM
            tiles[first_tile + tile, 0] = expert
            tiles[first_tile + tile, 1] = start + local_start
            tiles[first_tile + tile, 2] = fx.min(size - local_start, BM)
    if tid == 0:
        tile_count[0] = tiles_total
        tile_count[1] = rows_total
        if fx.const_expr(GATE_ROWS > 0):
            tile_count[2] = gates_total
        if fx.const_expr(BM == BLOCK):
            tile_count[3] = tails_total


@flyc.kernel
def _scatter_impl(
    ids: fx.Tensor,
    offsets: fx.Tensor,
    cursors: fx.Tensor,
    sorted_ids: fx.Tensor,
    E: fx.Constexpr,
):
    route = fx.block_idx.x * THREADS + fx.thread_idx.x
    routes = fx.get_scalar(ids.shape[0])
    if route < routes:
        expert = ids[route]
        if (expert >= 0) & (expert < E):
            ordinal = fx.atomic_add(
                fx.get_iter(cursors) + expert, 1, syncscope=fx.rocdl.SyncScope.Agent
            )
            position = offsets[expert] + ordinal
            sorted_ids[position] = route


@flyc.jit
def _worklist_launcher(
    ids: fx.Tensor,
    counts: fx.Tensor,
    offsets: fx.Tensor,
    cursors: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    gate_tiles: fx.Tensor,
    short_down: fx.Tensor,
    tile_count: fx.Tensor,
    E: fx.Constexpr,
    BM: fx.Constexpr,
    GATE_ROWS: fx.Constexpr,
    MIXED: fx.Constexpr,
    stream: fx.Stream,
):
    routes = fx.get_scalar(ids.shape[0])
    expert_grid = (fx.ceildiv(E, THREADS), 1, 1)
    route_grid = (fx.ceildiv(routes, THREADS), 1, 1)
    block = (THREADS, 1, 1)
    _clear_impl(counts, E).launch(grid=expert_grid, block=block, stream=stream)
    _count_impl(ids, counts, E).launch(grid=route_grid, block=block, stream=stream)
    _index_impl(
        counts,
        offsets,
        cursors,
        tiles,
        gate_tiles,
        short_down,
        tile_count,
        E,
        BM,
        GATE_ROWS,
        MIXED,
    ).launch(grid=(1, 1, 1), block=(SCAN_THREADS, 1, 1), stream=stream)
    _scatter_impl(ids, offsets, cursors, sorted_ids, E).launch(
        grid=route_grid, block=block, stream=stream
    )


_COMPILED_WORKLIST = {}


def _launch_worklist_impl(
    ids,
    counts,
    offsets,
    cursors,
    sorted_ids,
    tiles,
    gate_tiles,
    short_down,
    tile_count,
    E,
    BM,
    GATE_ROWS,
    MIXED,
    stream,
):
    _cached_launch(
        _COMPILED_WORKLIST,
        _worklist_launcher,
        (
            ids,
            counts,
            offsets,
            cursors,
            sorted_ids,
            tiles,
            gate_tiles,
            short_down,
            tile_count,
        ),
        ((0,), (), (), (), (0,), (0,), (0,), (0,), ()),
        (E, BM, GATE_ROWS, MIXED),
        stream,
    )
