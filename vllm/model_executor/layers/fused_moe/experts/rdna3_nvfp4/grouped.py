# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import flydsl.compiler as flyc
import flydsl.expr as fx

from .common import (
    _activate_and_mul,
    _cached_launch,
    _decode_word,
    _expert_rows,
    _lookup_palette,
)
from .config import BLOCK_M, DOWN, MMA, WAVE, wave_layout


@flyc.kernel
def _wave_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    weights: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    light: fx.Tensor,
    total: fx.Tensor,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    ACT: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    ROWS: fx.Constexpr,
    JOIN: fx.Constexpr,
    REBASE: fx.Constexpr,
):
    PAIR = ACT != DOWN
    # K group j spans 16 activations, eight checkpoint bytes and one scale.
    source_a = fx.rocdl.make_buffer_tensor(a, max_size=False) if ALIGNED else a
    a_groups = fx.flat_divide(source_a, (1, MMA))
    # The 768-wide down projection spilled registers with eight K16
    # groups per lane and three live row bands. Keep the half-wave exchange.
    if fx.const_expr(ROWS == BLOCK_M and not PAIR and K == 768):
        STEPS, HALVES = 4, 2
    else:
        STEPS, HALVES = wave_layout(K)
    SHARED = HALVES == 2
    WIDE = STEPS > 1 and ALIGNED
    # Keep one buffer descriptor for the whole projection when it fits.
    if fx.const_expr(not REBASE):
        source_w = (
            fx.rocdl.make_buffer_tensor(packed, max_size=False) if WIDE else packed
        )
        source_s = (
            fx.rocdl.make_buffer_tensor(scales, max_size=False) if WIDE else scales
        )
        all_groups = fx.flat_divide(source_w, (1, 1, 8 * STEPS))
        all_scales = fx.flat_divide(source_s, (1, 1, STEPS))
    load_a = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b(0) if ALIGNED else fx.UniversalCopy16b(), fx.BFloat16
    )
    load_w = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b(0) if WIDE else fx.UniversalCopy8b(), fx.Uint8
    )
    scale_copy = fx.rocdl.BufferCopy64b if STEPS == 8 else fx.rocdl.BufferCopy32b
    load_s = fx.make_copy_atom(
        scale_copy(0) if WIDE else fx.UniversalCopy8b(), fx.Uint8
    )
    lane = fx.thread_idx.x
    tile = fx.block_idx.x // (N // MMA)
    n_base = (fx.block_idx.x % (N // MMA)) * MMA

    def project(height, expert, first, rows, output):
        # The shape model determines fragment ownership. Its storage is never read.
        FOLD = height // MMA
        BM = MMA * FOLD
        model = fx.make_view(fx.get_iter(a), fx.make_layout((BM, MMA), (MMA, 1)))
        right = fx.make_view(fx.get_iter(a), fx.make_layout((MMA, MMA), (MMA, 1)))
        atom = fx.make_mma_atom(fx.rocdl.WMMA(MMA, MMA, MMA, fx.BFloat16, fx.Float32))
        mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 1, 0)))
        thread_mma = mma.thr_slice(lane)
        a_reg = thread_mma.make_fragment_A(model)
        b_reg = thread_mma.make_fragment_B(right)
        accum = thread_mma.make_fragment_C(model)
        up_accum = fx.make_fragment_like(accum)
        fp32 = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        c_copy = fx.make_tiled_copy_C(fp32, mma).get_slice(lane)
        coordinates = fx.make_view(
            fx.make_int_tuple((0, 0)), fx.make_identity_layout((BM, MMA))
        )
        owned = c_copy.partition_D(coordinates)
        values = c_copy.retile(accum)
        up_values = c_copy.retile(up_accum)
        ELEMENTS = fx.size(owned.layout).to_py_value()

        def duplicate(local, remote, output, half, length):
            u32 = local.load().bitcast(fx.Uint32)
            temp = fx.make_rmem_tensor(length, fx.Uint32)
            for i in fx.range_constexpr(length):
                if fx.const_expr(half == 0):
                    remote[i] = fx.shuffle_xor(u32[i], MMA, WAVE)
                temp[i] = (lane // MMA == half).select(u32[i], remote[i])
            output.store(temp.load().bitcast(fx.Uint8))

        def read_group(groups, scales_view, expert, column, block, octets, codes):
            coord = (
                (0, None, column, block)
                if REBASE
                else (0, 0, None, expert, column, block)
            )
            source = fx.slice(groups, coord)
            if fx.const_expr(WIDE):
                pieces = fx.flat_divide(source, (16,))
                destinations = fx.flat_divide(octets, (16,))
                for part in fx.range_constexpr(STEPS // 2):
                    fx.copy(
                        load_w,
                        fx.slice(pieces, (None, part)),
                        fx.slice(destinations, (None, part)),
                    )
            else:
                fx.copy(load_w, source, octets)
            src = fx.slice(scales_view, coord)
            fx.copy(load_s, src, codes)

        palette_rows = fx.flat_divide(
            fx.rocdl.make_buffer_tensor(palette, max_size=False), (1, 1, 4)
        )
        load_palette = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.Int32)

        def project_group(octets, codes, step, expert, result):
            words = octets.load().bitcast(fx.Uint32)
            values = _lookup_palette(palette_rows, load_palette, expert, codes[step])
            for word in fx.range_constexpr(2):
                decoded = _decode_word(words[step * 2 + word], values)
                for offset in fx.range_constexpr(8):
                    b_reg[8 * word + offset] = decoded[offset]
            fx.gemm(atom, result, a_reg, b_reg, result)

        if fx.const_expr(REBASE):
            weight_rows, scale_rows = _expert_rows(packed, scales, expert)
            if fx.const_expr(WIDE):
                weight_rows = fx.rocdl.make_buffer_tensor(weight_rows, max_size=False)
                scale_rows = fx.rocdl.make_buffer_tensor(scale_rows, max_size=False)
            groups = fx.flat_divide(weight_rows, (1, 8 * STEPS))
            scales_view = fx.flat_divide(scale_rows, (1, STEPS))
        else:
            groups = all_groups
            scales_view = all_scales
        column = n_base + lane % MMA
        # Repeat the final valid row in any padding lanes. Mask their stores.
        input_rows = fx.make_rmem_tensor(FOLD, fx.Int32)
        for band in fx.range_constexpr(FOLD):
            position = first + fx.min(band * MMA + lane % MMA, rows - 1)
            if fx.const_expr(PAIR):
                input_rows[band] = sorted_ids[position] // TOP_K
            else:
                input_rows[band] = position
        accum.fill(0)
        up_accum.fill(0)
        main = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
        up_data = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        up_codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
        for block in range(K // (MMA * STEPS * HALVES)):
            source_block = block * 2 + lane // MMA if SHARED else block
            read_group(groups, scales_view, expert, column, source_block, main, codes)
            if fx.const_expr(PAIR):
                read_group(
                    groups,
                    scales_view,
                    expert,
                    column + N,
                    source_block,
                    up_data,
                    up_codes,
                )
            other_m = fx.make_rmem_tensor(STEPS * 2, fx.Uint32)
            other_u = fx.make_rmem_tensor(STEPS * 2, fx.Uint32)
            other_s = fx.make_rmem_tensor(STEPS // 4 if SHARED else 1, fx.Uint32)
            other_t = fx.make_rmem_tensor(STEPS // 4 if SHARED else 1, fx.Uint32)
            group_m = fx.make_rmem_tensor(STEPS * 8, fx.Uint8)
            group_u = fx.make_rmem_tensor(STEPS * 8, fx.Uint8)
            group_s = fx.make_rmem_tensor(STEPS, fx.Uint8)
            group_t = fx.make_rmem_tensor(STEPS, fx.Uint8)
            for half in fx.range_constexpr(HALVES):
                if fx.const_expr(SHARED):
                    duplicate(main, other_m, group_m, half, STEPS * 2)
                    duplicate(codes, other_s, group_s, half, STEPS // 4)
                    if fx.const_expr(PAIR):
                        duplicate(up_data, other_u, group_u, half, STEPS * 2)
                        duplicate(up_codes, other_t, group_t, half, STEPS // 4)
                else:
                    group_m.store(main.load())
                    group_s.store(codes.load())
                    if fx.const_expr(PAIR):
                        group_u.store(up_data.load())
                        group_t.store(up_codes.load())
                for step in fx.range_constexpr(STEPS):
                    stage = (block * HALVES + half) * STEPS + step
                    for band in fx.range_constexpr(FOLD):
                        gathered = fx.make_rmem_tensor(MMA, fx.BFloat16)
                        src = fx.slice(a_groups, (0, None, input_rows[band], stage))
                        if fx.const_expr(ALIGNED):
                            for part in fx.range_constexpr(MMA // 8):
                                src8 = fx.slice(fx.flat_divide(src, (8,)), (None, part))
                                dst8 = fx.slice(
                                    fx.flat_divide(gathered, (8,)), (None, part)
                                )
                                fx.copy(load_a, src8, dst8)
                        else:
                            fx.copy(load_a, src, gathered)
                        for j in fx.range_constexpr(MMA):
                            a_reg[MMA * band + j] = gathered[j]
                    project_group(group_m, group_s, step, expert, accum)
                    if fx.const_expr(PAIR):
                        project_group(group_u, group_t, step, expert, up_accum)

        for element in fx.range_constexpr(ELEMENTS):
            row = fx.get_scalar(owned[element][0])
            channel = n_base + fx.get_scalar(owned[element][1])
            if row < rows:
                if fx.const_expr(PAIR):
                    output[first + row, channel] = _activate_and_mul(
                        values[element], up_values[element], ACT
                    )
                else:
                    route = sorted_ids[first + row]
                    output[route, channel] = (values[element] * weights[route]).to(
                        fx.BFloat16
                    )

    # JOIN is true only on MIXED down. Both gates wrote one contiguous
    # activation table, so this grid can consume both descriptor lists.
    tasks = total[0]
    if fx.const_expr(JOIN):
        tasks = tasks + total[2]
    if tile < tasks:
        if fx.const_expr(JOIN):
            expert = fx.Int32(0)
            first = fx.Int32(0)
            rows = fx.Int32(0)
            if tile < total[0]:
                expert = tiles[tile, 0]
                first = tiles[tile, 1]
                rows = tiles[tile, 2]
            else:
                index = tile - total[0]
                expert = light[index, 0]
                first = light[index, 1]
                rows = light[index, 2]
        else:
            expert = tiles[tile, 0]
            first = tiles[tile, 1]
            rows = tiles[tile, 2]
        # The row count is uniform within a wave and can change on replay.
        # Each live band of 16 rows consumes the same decoded B fragment.
        if fx.const_expr(ROWS == BLOCK_M):
            if rows <= MMA:
                project(MMA, expert, first, rows, output)
            elif rows <= 2 * MMA:
                project(2 * MMA, expert, first, rows, output)
            else:
                project(ROWS, expert, first, rows, output)
        else:
            project(ROWS, expert, first, rows, output)


@flyc.jit
def _wave_launcher(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    weights: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    light: fx.Tensor,
    total: fx.Tensor,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    ACT: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    ROWS: fx.Constexpr,
    JOIN: fx.Constexpr,
    REBASE: fx.Constexpr,
    stream: fx.Stream,
):
    capacity = fx.get_scalar(tiles.shape[0])
    _wave_impl(
        a,
        packed,
        scales,
        palette,
        weights,
        sorted_ids,
        tiles,
        light,
        total,
        output,
        N,
        K,
        TOP_K,
        ACT,
        ALIGNED,
        ROWS,
        JOIN,
        REBASE,
    ).launch(grid=(capacity * (N // MMA), 1, 1), block=(WAVE, 1, 1), stream=stream)


_COMPILED_WAVE = {}


def _launch_wave_impl(
    a,
    packed,
    scales,
    palette,
    weights,
    sorted_ids,
    tiles,
    light,
    total,
    output,
    N,
    K,
    TOP_K,
    ACT,
    ALIGNED,
    ROWS,
    JOIN,
    REBASE,
    stream,
):
    _cached_launch(
        _COMPILED_WAVE,
        _wave_launcher,
        (
            a,
            packed,
            scales,
            palette,
            weights,
            sorted_ids,
            tiles,
            light,
            total,
            output,
        ),
        (
            (0,),
            (),
            (),
            (),
            (0,),
            (0,),
            (0,),
            (0,),
            (),
            (0,),
        ),
        (N, K, TOP_K, ACT, ALIGNED, ROWS, JOIN, REBASE),
        stream,
    )
