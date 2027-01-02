# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Quantize intermediate rows to FP8 with optional route metadata."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu

from ..common import WAVE, _pack_fp8, _slab_pos, _slab_view, _wave_max


@flyc.kernel
def _fp8_quant_impl(
    x: fx.Tensor,
    codes: fx.Tensor,
    scales: fx.Tensor,
    order: fx.Tensor,
    weights: fx.Tensor,
    total: fx.Tensor,
    ids: fx.Tensor,
    factors: fx.Tensor,
    K: fx.Constexpr,
    STYLE: fx.Constexpr,
    FOLD: fx.Constexpr,
    SLAB: fx.Constexpr,
):
    NT, SHUFFLE, READ_HINT, WRITE_HINT, ROWS = STYLE
    # Map a whole row to one or several waves. Each lane owns K8 groups.
    if fx.const_expr(ROWS > 1):
        # A wave owns each row. The top-k fanout guarantees a full block.
        row = fx.block_idx.x * ROWS + fx.thread_idx.x // WAVE
        tid = fx.thread_idx.x % WAVE
    else:
        row, tid = fx.block_idx.x, fx.thread_idx.x
    wave, lane = tid // WAVE, tid % WAVE
    REPS = (K // 8 + NT - 1) // NT
    WAVES = NT // WAVE
    if fx.const_expr(READ_HINT):
        src = fx.flat_divide(fx.rocdl.make_buffer_tensor(x, max_size=False), (1, 8))
        read = fx.make_copy_atom(fx.rocdl.BufferCopy128b(READ_HINT - 1), fx.BFloat16)
    else:
        src = fx.flat_divide(x, (1, 8))
        read = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    if fx.const_expr(WRITE_HINT):
        write = fx.make_copy_atom(
            fx.rocdl.BufferCopy64b(WRITE_HINT - 1), fx.Float8E4M3FN
        )
    else:
        write = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Float8E4M3FN)
    # Interleave equal-width K intervals across independent rows.
    if fx.const_expr(SLAB):
        dst = fx.flat_divide(_slab_view(codes, K, SLAB), (1, 8))
    else:
        if fx.const_expr(WRITE_HINT):
            dst = fx.flat_divide(
                fx.rocdl.make_buffer_tensor(codes, max_size=False), (1, 8)
            )
        else:
            dst = fx.flat_divide(codes, (1, 8))
    regs = fx.make_rmem_tensor(REPS * 8, fx.BFloat16)
    regs.fill(0)
    chunks = fx.flat_divide(regs, (8,))
    peak = fx.Float32(0)
    for rep in fx.range_constexpr(REPS):
        group = tid + rep * NT
        if group < K // 8:
            fx.copy(
                read,
                fx.slice(src, (0, None, row, group)),
                fx.slice(chunks, (None, rep)),
            )
        for j in fx.range_constexpr(8):
            peak = fx.maximumf(peak, fx.absf(regs[8 * rep + j].to(fx.Float32)))
    peak = _wave_max(peak)
    if fx.const_expr(WAVES > 1):
        shared = (
            fx.SharedAllocator()
            .allocate(fx.Array[fx.Float32, WAVES, 16])
            .peek()
            .view(fx.make_layout(WAVES, 1))
        )
        if lane == 0:
            shared[wave] = peak
        spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)
        if fx.const_expr(not SHUFFLE):
            peak = shared[0]
            for j in fx.range_constexpr(1, WAVES):
                peak = fx.maximumf(peak, shared[j])
        else:
            idx = fx.min(lane % (1 << (WAVES - 1).bit_length()), fx.Int32(WAVES - 1))
            peak = shared[idx]
            for bit in fx.range_constexpr((WAVES - 1).bit_length()):
                peak = fx.maximumf(peak, fx.shuffle_xor(peak, 1 << bit, WAVE))
    scale = (peak == 0.0).select(fx.Float32(1.0), peak * (1.0 / 448.0))
    if fx.const_expr(FOLD):
        if (tid == 0) & (row < total[2]):
            route = order[row]
            wt = weights[route]
            if fx.const_expr(FOLD == 1):
                scales[row] = scale * wt
            elif fx.const_expr(FOLD == 2):
                scales[row] = (scale * factors[ids[route]]) * wt
            else:
                scales[row] = factors[ids[route]] * (scale * wt)
    elif tid == 0:
        scales[row] = scale
    inv = 1.0 / scale
    for rep in fx.range_constexpr(REPS):
        group = tid + rep * NT
        if group < K // 8:
            result = fx.make_rmem_tensor(2, fx.Uint32)
            for parity in fx.range_constexpr(2):
                base = rep * 8 + parity
                result[parity] = _pack_fp8(
                    regs[base].to(fx.Float32) * inv,
                    regs[base + 2].to(fx.Float32) * inv,
                    regs[base + 4].to(fx.Float32) * inv,
                    regs[base + 6].to(fx.Float32) * inv,
                )
            out = fx.make_rmem_tensor(8, fx.Float8E4M3FN)
            out.store(result.load().bitcast(fx.Float8E4M3FN))
            if fx.const_expr(SLAB):
                r, c = _slab_pos(row, group, fx.get_scalar(codes.shape[0]), K, 8, SLAB)
                fx.copy(write, out, fx.slice(dst, (0, None, r, c)))
            else:
                fx.copy(write, out, fx.slice(dst, (0, None, row, group)))


@flyc.jit
def launch_fp8_quant(
    x,
    codes,
    scales,
    K: fx.Constexpr,
    STYLE: fx.Constexpr,
    SLAB: fx.Constexpr,
    stream: fx.Stream,
):
    NT, ROWS = STYLE[0], STYLE[4]
    _fp8_quant_impl(x, codes, scales, x, x, x, x, x, K, STYLE, 0, SLAB).launch(
        grid=(fx.get_scalar(x.shape[0]) // ROWS, 1, 1),
        block=(NT * ROWS, 1, 1),
        stream=stream,
    )


@flyc.jit
def launch_fp8_quant_with_metadata(
    x,
    codes,
    scales,
    order,
    weights,
    total,
    ids,
    factors,
    K: fx.Constexpr,
    STYLE: fx.Constexpr,
    FOLD: fx.Constexpr,
    stream: fx.Stream,
):
    NT = STYLE[0]
    _fp8_quant_impl(
        x, codes, scales, order, weights, total, ids, factors, K, STYLE, FOLD, 0
    ).launch(grid=(fx.get_scalar(x.shape[0]), 1, 1), block=(NT, 1, 1), stream=stream)
