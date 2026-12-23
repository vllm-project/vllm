# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import flydsl.compiler as flyc
import flydsl.expr as fx

from .common import (
    _combine,
    _decode_word,
    _dot_bf16_pair,
    _dot_layout,
    _dot_loads,
    _expert_rows,
    _gather_group,
    _lookup_palette,
    _read_group,
    _silu,
)
from .config import DOT_ROWS, MMA, WAVE


@flyc.kernel
def _dot_gate_impl(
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
    ALIGNED: fx.Constexpr,
):
    STEPS, SUB = _dot_layout(K, True)
    a_groups, load_a, load_w, load_s = _dot_loads(a, STEPS, ALIGNED)
    lane = fx.thread_idx.x
    BM = DOT_ROWS
    COLS = WAVE // SUB
    limb = lane % SUB
    tile = fx.block_idx.x // fx.ceildiv(N, COLS)
    requested = (fx.block_idx.x % fx.ceildiv(N, COLS)) * COLS + lane // SUB
    column = requested if N % COLS == 0 else fx.min(requested, N - 1)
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

    if tile < total[0]:
        expert = tiles[tile, 0]
        weight_rows, scale_rows = _expert_rows(packed, scales, expert)
        groups = fx.flat_divide(weight_rows, (1, 8 * STEPS))
        scales_view = fx.flat_divide(scale_rows, (1, STEPS))
        first = tiles[tile, 1]
        rows = tiles[tile, 2]
        for row in fx.range_constexpr(BM):
            position = first + fx.min(fx.Int32(row), rows - 1)
            row_ids[row] = sorted_ids[position] // TOP_K
        main_sum.fill(0)
        up_sum.fill(0)
        main = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
        up_data = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        up_codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
        for chunk in range(K // (MMA * STEPS * SUB)):
            block = chunk * SUB + limb
            _read_group(groups, scales_view, column, block, load_w, load_s, main, codes)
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
                project_group(main, codes, step, expert, main_sum)
                project_group(up_data, up_codes, step, expert, up_sum)

        for row in fx.range_constexpr(BM):
            projected = _combine(main_sum, row, SUB)
            other = _combine(up_sum, row, SUB)
            if (limb == 0) & (rows > row) & (requested < N):
                gate = projected.to(fx.BFloat16).to(fx.Float32)
                up = other.to(fx.BFloat16).to(fx.Float32)
                output[first + row, column] = (_silu(gate) * up).to(fx.BFloat16)


@flyc.jit
def _launch_dot_gate_impl(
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
    ALIGNED: fx.Constexpr,
    CAPACITY: fx.Constexpr,
    stream: fx.Stream,
):
    _, SUB = _dot_layout(K, True)
    _dot_gate_impl(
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
        ALIGNED,
    ).launch(
        grid=(CAPACITY * fx.ceildiv(N, WAVE // SUB), 1, 1),
        block=(WAVE, 1, 1),
        stream=stream,
    )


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
    PAIR: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    ROWS: fx.Constexpr,
    JOIN: fx.Constexpr,
    REBASE: fx.Constexpr,
):
    # K group j spans 16 activations, eight checkpoint bytes and one scale.
    source_a = fx.rocdl.make_buffer_tensor(a, max_size=False) if ALIGNED else a
    a_groups = fx.flat_divide(source_a, (1, MMA))
    # If K has no complete pair of windows, issue a single K16 at a time.
    SHARED = K % 256 == 0
    STEPS = 8 if SHARED else 1
    HALVES = 2 if SHARED else 1
    # A 128-bit buffer atom transfers exactly 16 bytes. Keep the ordinary
    # scalar path for unaligned offsets and the single-group shape fallback.
    WIDE = SHARED and ALIGNED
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
    load_s = fx.make_copy_atom(
        fx.rocdl.BufferCopy64b(0) if WIDE else fx.UniversalCopy8b(), fx.Uint8
    )
    lane = fx.thread_idx.x
    tile = fx.block_idx.x // (N // MMA)
    n_base = (fx.block_idx.x % (N // MMA)) * MMA
    # The shape model determines fragment ownership. Its storage is never read.
    FOLD = ROWS // MMA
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
            (0, None, column, block) if REBASE else (0, 0, None, expert, column, block)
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
                    gate = values[element].to(fx.BFloat16).to(fx.Float32)
                    up = up_values[element].to(fx.BFloat16).to(fx.Float32)
                    output[first + row, channel] = (_silu(gate) * up).to(fx.BFloat16)
                else:
                    route = sorted_ids[first + row]
                    output[route, channel] = (values[element] * weights[route]).to(
                        fx.BFloat16
                    )


@flyc.jit
def _launch_wave_impl(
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
    PAIR: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    ROWS: fx.Constexpr,
    JOIN: fx.Constexpr,
    REBASE: fx.Constexpr,
    CAPACITY: fx.Constexpr,
    stream: fx.Stream,
):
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
        PAIR,
        ALIGNED,
        ROWS,
        JOIN,
        REBASE,
    ).launch(grid=(CAPACITY * (N // MMA), 1, 1), block=(WAVE, 1, 1), stream=stream)
