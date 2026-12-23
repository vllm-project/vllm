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
    _output_coordinates,
    _read_group,
    _silu,
)
from .config import GROUP_K, THREADS, WAVE


@flyc.kernel
def _direct_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    weights: fx.Tensor,
    ids: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    PAIR: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    STRIPS: fx.Constexpr,
):
    STEPS, SUB = _dot_layout(K, PAIR)
    a_groups, load_a, load_w, load_s = _dot_loads(a, STEPS, ALIGNED)
    lane = fx.thread_idx.x
    COLS = WAVE // SUB
    limb = lane % SUB
    if fx.const_expr(STRIPS):
        WIDTH = 64
        COLUMNS = (N + COLS - 1) // COLS
        SPAN = min(WIDTH, COLUMNS & -COLUMNS)
        band = fx.block_idx.x // SPAN
        route = band % R
        panel = (band // R) * SPAN + fx.block_idx.x % SPAN
        requested = panel * COLS + lane // SUB
    else:
        route = fx.block_idx.x // fx.ceildiv(N, COLS)
        requested = (fx.block_idx.x % fx.ceildiv(N, COLS)) * COLS + lane // SUB
    column = requested if N % COLS == 0 else fx.min(requested, N - 1)
    activation = fx.make_rmem_tensor(8, fx.Uint32)
    main_sum = fx.make_rmem_tensor(2, fx.Float32)
    up_sum = fx.make_rmem_tensor(2, fx.Float32)
    palette_rows = fx.flat_divide(palette, (1, 1, 4))
    load_palette = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)

    def project_group(octets, codes, step, bank, result):
        words = octets.load().bitcast(fx.Uint32)
        values = _lookup_palette(palette_rows, load_palette, bank, codes[step])
        for word in fx.range_constexpr(2):
            weight = _decode_word(words[step * 2 + word], values).bitcast(fx.Uint32)
            for pair in fx.range_constexpr(4):
                idx = pair % 2
                result[idx] = _dot_bf16_pair(
                    activation[word * 4 + pair], weight[pair], result[idx]
                )

    expert = ids[route]
    if (expert >= 0) & (expert < E):
        weight_rows, scale_rows = _expert_rows(packed, scales, expert)
        groups = fx.flat_divide(weight_rows, (1, 8 * STEPS))
        scales_view = fx.flat_divide(scale_rows, (1, STEPS))
        bank = route if R < E else expert
        input_row = route // TOP_K if PAIR else route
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
                packed_a = _gather_group(a_groups, input_row, stage, load_a, ALIGNED)
                for j in fx.range_constexpr(8):
                    activation[j] = packed_a[j]
                project_group(main, codes, step, bank, main_sum)
                if fx.const_expr(PAIR):
                    project_group(up_data, up_codes, step, bank, up_sum)

        projected = _combine(main_sum, 0, SUB)
        other = fx.Float32(0)
        if fx.const_expr(PAIR):
            other = _combine(up_sum, 0, SUB)
        if (limb == 0) & (requested < N):
            if fx.const_expr(PAIR):
                gate = projected.to(fx.BFloat16).to(fx.Float32)
                up = other.to(fx.BFloat16).to(fx.Float32)
                output[route, column] = (_silu(gate) * up).to(fx.BFloat16)
            else:
                output[route, column] = (projected * weights[route]).to(fx.BFloat16)


@flyc.jit
def _launch_direct_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    weights: fx.Tensor,
    ids: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    PAIR: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    STRIPS: fx.Constexpr,
    stream: fx.Stream,
):
    _, SUB = _dot_layout(K, PAIR)
    _direct_impl(
        a,
        packed,
        scales,
        palette,
        weights,
        ids,
        R,
        E,
        output,
        N,
        K,
        TOP_K,
        PAIR,
        ALIGNED,
        STRIPS,
    ).launch(
        grid=(R * fx.ceildiv(N, WAVE // SUB), 1, 1),
        block=(WAVE, 1, 1),
        stream=stream,
    )


@flyc.kernel
def _direct_reduce_impl(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
):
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
def _launch_direct_reduce_impl(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    stream: fx.Stream,
):
    _direct_reduce_impl(contributions, ids, out, T, H, E, TOP_K).launch(
        grid=(fx.ceildiv(H, THREADS), T, 1),
        block=(THREADS, 1, 1),
        stream=stream,
    )
