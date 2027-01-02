# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm

from .common import (
    _activate_and_mul,
    _cached_launch,
    _decode_word,
    _expert_rows,
    _lookup_palette,
    _output_coordinates,
)
from .config import DOT_ROWS, DOWN, GROUP_K, THREADS, WAVE


def _dot_bf16_pair(left, right, acc):
    pair_type = ir.VectorType.get([2], fx.BFloat16.ir_type)
    left = llvm.bitcast(pair_type, fx.Uint32(left).ir_value())
    right = llvm.bitcast(pair_type, fx.Uint32(right).ir_value())
    return fx.Float32(
        fx.rocdl.fdot2_f32_bf16_(fx.Float32.ir_type, left, right, acc.ir_value())
    )


def _dot_loads(a, STEPS, ALIGNED):
    # K group j spans 16 activations, eight checkpoint bytes and one scale.
    # A single lane per column can give the entire wave a common address.
    # Offset BF16 rows still need a 16-bit load at the exact byte address.
    source_a = a if ALIGNED else fx.rocdl.make_buffer_tensor(a, max_size=False)
    a_groups = fx.flat_divide(source_a, (1, GROUP_K))
    load_a = fx.make_copy_atom(
        fx.UniversalCopy128b() if ALIGNED else fx.rocdl.BufferCopy16b(0), fx.BFloat16
    )
    load_w = fx.make_copy_atom(
        (fx.UniversalCopy128b() if STEPS > 1 else fx.UniversalCopy64b())
        if ALIGNED
        else fx.UniversalCopy8b(),
        fx.Uint8,
    )
    load_s = fx.make_copy_atom(
        (fx.UniversalCopy16b() if STEPS == 2 else fx.UniversalCopy32b())
        if ALIGNED and STEPS > 1
        else fx.UniversalCopy8b(),
        fx.Uint8,
    )
    return a_groups, load_a, load_w, load_s


def _read_group(groups, scales_view, col, block, load_w, load_s, octets, codes):
    coord = (0, None, col, block)
    fx.copy(load_w, fx.slice(groups, coord), octets)
    fx.copy(load_s, fx.slice(scales_view, coord), codes)


def _gather_group(a_groups, row, stage, load_a, aligned):
    gathered = fx.make_rmem_tensor(GROUP_K, fx.BFloat16)
    src = fx.slice(a_groups, (0, None, row, stage))
    if aligned:
        fx.copy(load_a, src, gathered)
    else:
        for j in fx.range_constexpr(GROUP_K):
            fx.copy(
                load_a,
                fx.slice(fx.flat_divide(src, (1,)), (None, j)),
                fx.slice(fx.flat_divide(gathered, (1,)), (None, j)),
            )
    return gathered.load().bitcast(fx.Uint32)


def _combine(result, row, lanes):
    value = result[2 * row] + result[2 * row + 1]
    for i in fx.range_constexpr(lanes.bit_length() - 1):
        value = value + fx.Float32(fx.shuffle_xor(value, 1 << i, WAVE))
    return value


@flyc.kernel
def _dot_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    routing,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    ACT: fx.Constexpr,
    LAYOUT: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    STRIPS: fx.Constexpr,
    GROUPED: fx.Constexpr,
    TILE_STRIDE: fx.Constexpr,
    E: fx.Constexpr,
):
    # Direct waves receive (ids, weights), grouped waves (sorted_ids, tiles, total).
    BM = DOT_ROWS if GROUPED else 1
    PAIR = ACT != DOWN
    STEPS, SUB = LAYOUT
    routes = fx.get_scalar(routing[0].shape[0])
    a_groups, load_a, load_w, load_s = _dot_loads(a, STEPS, ALIGNED)
    lane = fx.thread_idx.x
    COLS = WAVE // SUB
    limb = lane % SUB
    if fx.const_expr(STRIPS):
        WIDTH = 64
        COLUMNS = (N + COLS - 1) // COLS
        SPAN = min(WIDTH, COLUMNS & -COLUMNS)
        band = fx.block_idx.x // SPAN
        tile = band % routes
        panel = (band // routes) * SPAN + fx.block_idx.x % SPAN
        requested = panel * COLS + lane // SUB
    else:
        tile = fx.block_idx.x // fx.ceildiv(N, COLS)
        requested = (fx.block_idx.x % fx.ceildiv(N, COLS)) * COLS + lane // SUB
    column = requested if N % COLS == 0 else fx.min(requested, N - 1)

    def project(expert, bank, first, rows, output):
        activation = fx.make_rmem_tensor(BM * 8, fx.Uint32)
        main_sum = fx.make_rmem_tensor(BM * 2, fx.Float32)
        up_sum = fx.make_rmem_tensor(BM * 2, fx.Float32)
        palette_rows = fx.flat_divide(palette, (1, 1, 4))
        load_palette = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
        row_ids = fx.make_rmem_tensor(BM, fx.Int32)

        def project_group(octets, codes, step, expert, result):
            words = octets.load().bitcast(fx.Uint32)
            values = _lookup_palette(palette_rows, load_palette, expert, codes[step])
            for word in fx.range_constexpr(2):
                weight = _decode_word(words[step * 2 + word], values).bitcast(fx.Uint32)
                for row in fx.range_constexpr(BM):
                    base = row * 8 + word * 4
                    for pair in fx.range_constexpr(4):
                        idx = row * 2 + pair % 2
                        result[idx] = _dot_bf16_pair(
                            activation[base + pair], weight[pair], result[idx]
                        )

        weight_rows, scale_rows = _expert_rows(packed, scales, expert)
        groups = fx.flat_divide(weight_rows, (1, 8 * STEPS))
        scales_view = fx.flat_divide(scale_rows, (1, STEPS))
        if fx.const_expr(GROUPED):
            for row in fx.range_constexpr(BM):
                position = first + fx.min(fx.Int32(row), rows - 1)
                row_ids[row] = routing[0][position] // TOP_K
        else:
            row_ids[0] = first // TOP_K if PAIR else first
        main_sum.fill(0)
        up_sum.fill(0)
        main = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
        up_data = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        up_codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
        for chunk in range(K // (GROUP_K * STEPS * SUB)):
            block = chunk * SUB + limb
            _read_group(groups, scales_view, column, block, load_w, load_s, main, codes)
            if fx.const_expr(PAIR):
                _read_group(
                    groups,
                    scales_view,
                    column + N,
                    block,
                    load_w,
                    load_s,
                    up_data,
                    up_codes,
                )
            for step in fx.range_constexpr(STEPS):
                stage = block * STEPS + step
                for row in fx.range_constexpr(BM):
                    packed_a = _gather_group(
                        a_groups, row_ids[row], stage, load_a, ALIGNED
                    )
                    for j in fx.range_constexpr(8):
                        activation[row * 8 + j] = packed_a[j]
                project_group(main, codes, step, bank, main_sum)
                if fx.const_expr(PAIR):
                    project_group(up_data, up_codes, step, bank, up_sum)

        for row in fx.range_constexpr(BM):
            projected = _combine(main_sum, row, SUB)
            other = fx.Float32(0)
            if fx.const_expr(PAIR):
                other = _combine(up_sum, row, SUB)
            if (limb == 0) & (rows > row) & (requested < N):
                if fx.const_expr(PAIR):
                    output[first + row, column] = _activate_and_mul(
                        projected, other, ACT
                    )
                else:
                    output[first, column] = (projected * routing[1][first]).to(
                        fx.BFloat16
                    )

    if fx.const_expr(GROUPED):
        _, tiles, total = routing
        if fx.const_expr(TILE_STRIDE > 0):
            for work in range(tile, total[0], TILE_STRIDE):
                expert = tiles[work, 0]
                project(expert, expert, tiles[work, 1], tiles[work, 2], output)
        else:
            if tile < total[0]:
                expert = tiles[tile, 0]
                project(expert, expert, tiles[tile, 1], tiles[tile, 2], output)
    else:
        ids, _ = routing
        expert = ids[tile]
        if (expert >= 0) & (expert < E):
            bank = (routes < E).select(tile, expert)
            project(expert, bank, tile, fx.Int32(1), output)


@flyc.jit
def _direct_launcher(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    weights: fx.Tensor,
    ids: fx.Tensor,
    output: fx.Tensor,
    E: fx.Constexpr,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    ACT: fx.Constexpr,
    LAYOUT: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    STRIPS: fx.Constexpr,
    stream: fx.Stream,
):
    _, SUB = LAYOUT
    routes = fx.get_scalar(ids.shape[0])
    _dot_impl(
        a,
        packed,
        scales,
        palette,
        (ids, weights),
        output,
        N,
        K,
        TOP_K,
        ACT,
        LAYOUT,
        ALIGNED,
        STRIPS,
        False,
        0,
        E,
    ).launch(
        grid=(routes * fx.ceildiv(N, WAVE // SUB), 1, 1),
        block=(WAVE, 1, 1),
        stream=stream,
    )


_COMPILED_DIRECT = {}


def _launch_direct_impl(
    a,
    packed,
    scales,
    palette,
    weights,
    ids,
    output,
    E,
    N,
    K,
    TOP_K,
    ACT,
    LAYOUT,
    ALIGNED,
    STRIPS,
    stream,
):
    _cached_launch(
        _COMPILED_DIRECT,
        _direct_launcher,
        (a, packed, scales, palette, weights, ids, output),
        ((0,), (), (), (0,), (0,), (0,), (0,)),
        (E, N, K, TOP_K, ACT, LAYOUT, ALIGNED, STRIPS),
        stream,
    )


@flyc.jit
def _dot_gate_launcher(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    total: fx.Tensor,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    ACT: fx.Constexpr,
    LAYOUT: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    TILE_STRIDE: fx.Constexpr,
    stream: fx.Stream,
):
    _, SUB = LAYOUT
    grid_tiles = fx.get_scalar(tiles.shape[0]) if TILE_STRIDE == 0 else TILE_STRIDE
    _dot_impl(
        a,
        packed,
        scales,
        palette,
        (sorted_ids, tiles, total),
        output,
        N,
        K,
        TOP_K,
        ACT,
        LAYOUT,
        ALIGNED,
        False,
        True,
        TILE_STRIDE,
        0,
    ).launch(
        grid=(grid_tiles * fx.ceildiv(N, WAVE // SUB), 1, 1),
        block=(WAVE, 1, 1),
        stream=stream,
    )


_COMPILED_DOT_GATE = {}


def _launch_dot_gate_impl(
    a,
    packed,
    scales,
    palette,
    sorted_ids,
    tiles,
    total,
    output,
    N,
    K,
    TOP_K,
    ACT,
    LAYOUT,
    ALIGNED,
    TILE_STRIDE,
    stream,
):
    _cached_launch(
        _COMPILED_DOT_GATE,
        _dot_gate_launcher,
        (a, packed, scales, palette, sorted_ids, tiles, total, output),
        ((0,), (), (), (), (0,), (0,), (), (0,)),
        (N, K, TOP_K, ACT, LAYOUT, ALIGNED, TILE_STRIDE),
        stream,
    )


@flyc.kernel
def _direct_reduce_impl(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
):
    T = fx.get_scalar(out.shape[0])
    token, channel = _output_coordinates(T, H, THREADS)
    if channel < H:
        total = fx.Float32(0)
        for slot in fx.range_constexpr(TOP_K):
            route = token * TOP_K + slot
            expert = ids[route]
            if (expert >= 0) & (expert < E):
                total = total + contributions[route, channel].to(fx.Float32)
        out[token, channel] = total.to(fx.BFloat16)


@flyc.jit
def _direct_reduce_launcher(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    stream: fx.Stream,
):
    T = fx.get_scalar(out.shape[0])
    _direct_reduce_impl(contributions, ids, out, H, E, TOP_K).launch(
        grid=(fx.ceildiv(H, THREADS), T, 1),
        block=(THREADS, 1, 1),
        stream=stream,
    )


_COMPILED_DIRECT_REDUCE = {}


def _launch_direct_reduce_impl(
    contributions,
    ids,
    out,
    H,
    E,
    TOP_K,
    stream,
):
    _cached_launch(
        _COMPILED_DIRECT_REDUCE,
        _direct_reduce_launcher,
        (contributions, ids, out),
        ((0,), (0,), (0,)),
        (H, E, TOP_K),
        stream,
    )
