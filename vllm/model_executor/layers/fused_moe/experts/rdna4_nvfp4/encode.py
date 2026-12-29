# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Per-route FP8 conversion and the final weighted BF16 sum."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm

from .ops import WAVE, _pack_fp8, _slab_pos, _slab_view, _wave_max


@flyc.kernel
def _finish_impl(
    parts: fx.Tensor,
    ids: fx.Tensor,
    counts: fx.Tensor,
    out: fx.Tensor,
    E: fx.Constexpr,
    H: fx.Constexpr,
    TOP: fx.Constexpr,
    STYLE: fx.Constexpr,
):
    WIDTH, NT, POLICY, BUFFER, UNIFORM_ROW, CHECK, OOB, SORTED = STYLE
    VEC = H // WIDTH
    wave = fx.block_idx.x * (NT // WAVE) + fx.thread_idx.x // WAVE
    row = wave // (VEC // WAVE)
    if fx.const_expr(UNIFORM_ROW):
        row = fx.Int32(
            llvm.call_intrinsic(
                fx.Int32.ir_type, "llvm.amdgcn.readfirstlane", [row.ir_value()], [], []
            )
        )
    col = wave % (VEC // WAVE) * WAVE + fx.thread_idx.x % WAVE
    total = fx.make_rmem_tensor(WIDTH, fx.Float32)
    total.fill(0)
    if fx.const_expr(BUFFER):
        v = fx.rocdl.make_buffer_tensor(parts, max_size=False)
        target = fx.rocdl.make_buffer_tensor(out, max_size=False)
        load = fx.make_copy_atom(
            fx.rocdl.BufferCopy128b(POLICY)
            if WIDTH == 8
            else fx.rocdl.BufferCopy64b(POLICY)
            if WIDTH == 4
            else fx.rocdl.BufferCopy32b(POLICY),
            fx.BFloat16,
        )
    else:
        v, target = parts, out
        load = fx.make_copy_atom(fx.UniversalCopy(WIDTH * 16), fx.BFloat16)
    inputs = fx.flat_divide(v, (1, WIDTH))
    outputs = fx.flat_divide(target, (1, WIDTH))
    regs = fx.make_rmem_tensor(WIDTH, fx.BFloat16)

    def accumulate(full):
        for slot in fx.range_constexpr(TOP):
            route = row * TOP + slot
            if fx.const_expr(full):
                pos = ids[route] if SORTED else route
            else:
                index = ids[route]
                if fx.const_expr(SORTED):
                    pos = (index >= 0).select(index, fx.Int32(0))
                    live = index >= 0
                else:
                    pos = route
                    live = (index >= 0) & (index < E)
            if fx.const_expr(OOB and not full):
                # Row -1 lies outside the buffer descriptor and loads as zero.
                pos = live.select(pos, fx.Int32(-1))
            fx.copy(load, fx.slice(inputs, (0, None, pos, col)), regs)
            for j in fx.range_constexpr(WIDTH):
                if fx.const_expr(full or OOB):
                    total[j] = total[j] + regs[j].to(fx.Float32)
                else:
                    total[j] = total[j] + live.select(
                        regs[j].to(fx.Float32), fx.Float32(0)
                    )

    # The GPU scheduler already records the number of live routes.
    # Test it at replay time so invalid slots continue to be masked.
    if row < fx.get_scalar(out.shape[0]):
        if fx.const_expr(CHECK):
            if counts[2] == fx.get_scalar(ids.shape):
                accumulate(True)
            else:
                accumulate(False)
        else:
            accumulate(False)
        for j in fx.range_constexpr(WIDTH):
            regs[j] = total[j].to(fx.BFloat16)
        fx.copy(load, regs, fx.slice(outputs, (0, None, row, col)))


@flyc.jit
def launch_reduce(
    parts,
    ids,
    counts,
    out,
    E: fx.Constexpr,
    H: fx.Constexpr,
    TOP: fx.Constexpr,
    STYLE: fx.Constexpr,
    stream: fx.Stream,
):
    WIDTH, NT = STYLE[:2]
    rows = fx.get_scalar(out.shape[0])
    grid = (fx.ceildiv(rows * (H // WIDTH), NT), 1, 1)
    _finish_impl(parts, ids, counts, out, E, H, TOP, STYLE).launch(
        grid=grid, block=(NT, 1, 1), stream=stream
    )


@flyc.kernel
def _encode_impl(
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
    NT, SHUFFLE, READ_HINT, WRITE_HINT = STYLE
    # Map a whole row to one or several waves. Each lane owns K8 groups.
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
def launch_encode(
    x,
    codes,
    scales,
    K: fx.Constexpr,
    STYLE: fx.Constexpr,
    SLAB: fx.Constexpr,
    stream: fx.Stream,
):
    NT = STYLE[0]
    _encode_impl(x, codes, scales, x, x, x, x, x, K, STYLE, 0, SLAB).launch(
        grid=(fx.get_scalar(x.shape[0]), 1, 1), block=(NT, 1, 1), stream=stream
    )


@flyc.jit
def launch_metadata(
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
    _encode_impl(
        x, codes, scales, order, weights, total, ids, factors, K, STYLE, FOLD, 0
    ).launch(grid=(fx.get_scalar(x.shape[0]), 1, 1), block=(NT, 1, 1), stream=stream)


@flyc.kernel
def _batch_impl(
    x: fx.Tensor,
    codes: fx.Tensor,
    scales: fx.Tensor,
    K: fx.Constexpr,
    ROWS: fx.Constexpr,
):
    # Each wave owns one row of eight-element groups.
    WIDTH = 8
    GROUPS = K // WIDTH
    REPS = (GROUPS + WAVE - 1) // WAVE
    row = fx.block_idx.x * ROWS + fx.thread_idx.x // WAVE
    lane = fx.thread_idx.x % WAVE
    src = fx.flat_divide(x, (1, 8))
    dst = fx.flat_divide(codes, (1, WIDTH))
    regs = fx.make_rmem_tensor(REPS * WIDTH, fx.BFloat16)
    chunks = fx.flat_divide(regs, (8,))
    read = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    write = fx.make_copy_atom(fx.UniversalCopy(WIDTH * 8), fx.Float8E4M3FN)
    if row < fx.get_scalar(x.shape[0]):
        regs.fill(0)
        for rep in fx.range_constexpr(REPS):
            group = lane + rep * WAVE
            if group < GROUPS:
                fx.copy(
                    read,
                    fx.slice(src, (0, None, row, group)),
                    fx.slice(chunks, (None, rep)),
                )
        peak = fx.Float32(0)
        for j in fx.range_constexpr(REPS * WIDTH):
            peak = fx.maximumf(peak, fx.absf(regs[j].to(fx.Float32)))
        peak = _wave_max(peak)
        scale = (peak == 0.0).select(fx.Float32(1.0), peak * (1.0 / 448.0))
        if lane == 0:
            scales[row] = scale
        inv = 1.0 / scale
        for rep in fx.range_constexpr(REPS):
            group = lane + rep * WAVE
            if group < GROUPS:
                result = fx.make_rmem_tensor(2, fx.Uint32)
                for j in fx.range_constexpr(2):
                    base = rep * WIDTH + j
                    result[j] = _pack_fp8(
                        regs[base].to(fx.Float32) * inv,
                        regs[base + 2].to(fx.Float32) * inv,
                        regs[base + 4].to(fx.Float32) * inv,
                        regs[base + 6].to(fx.Float32) * inv,
                    )
                out = fx.make_rmem_tensor(WIDTH, fx.Float8E4M3FN)
                out.store(result.load().bitcast(fx.Float8E4M3FN))
                fx.copy(write, out, fx.slice(dst, (0, None, row, group)))


@flyc.jit
def launch_batch(x, codes, scales, K: fx.Constexpr, stream: fx.Stream):
    ROWS = 4
    _batch_impl(x, codes, scales, K, ROWS).launch(
        grid=(fx.ceildiv(fx.get_scalar(x.shape[0]), ROWS), 1, 1),
        block=(32 * ROWS, 1, 1),
        stream=stream,
    )
