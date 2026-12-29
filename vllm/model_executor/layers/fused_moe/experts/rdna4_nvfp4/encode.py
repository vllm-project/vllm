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
    WIDTH, NT, BUFFER, VARIANT, SORTED, STRIPE, ZIP = STYLE
    CHECK = 10 <= VARIANT < 21
    OOB = VARIANT >= 21
    MODE = (
        (0, 1, 4, 5, 6, 7, 8, 0)[VARIANT - 21]
        if OOB
        else (0, 0, 0, 1, 1, 4, 4, 4, 5, 7, 7)[VARIANT - 10]
        if CHECK
        else VARIANT
    )
    POLICY = (0, 0, 0, 0, 2, 5, 1, 2, 0, 5)[MODE]
    VEC = H // WIDTH
    # Separate row and column grids require an exact multiple of NT vectors.
    if fx.const_expr(MODE in (2, 3, 9)):
        row = fx.block_idx.x if MODE == 3 else fx.block_idx.y
        group = fx.block_idx.y if MODE == 3 else fx.block_idx.x
        col = group * NT + fx.thread_idx.x
    else:
        wave = fx.block_idx.x * (NT // WAVE) + fx.thread_idx.x // WAVE
        row = wave // (VEC // WAVE)
        if fx.const_expr(MODE in (1, 7)):
            row = fx.Int32(
                llvm.call_intrinsic(
                    fx.Int32.ir_type,
                    "llvm.amdgcn.readfirstlane",
                    [row.ir_value()],
                    [],
                    [],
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
        if fx.const_expr(MODE >= 8):
            VP = 4 if TOP % 4 == 0 else 2 if TOP % 2 == 0 else 1
            index_regs = fx.make_rmem_tensor(TOP, fx.Int32)
            words = fx.flat_divide(index_regs, (VP,))
            packed = fx.flat_divide(ids, (VP,))
            read = fx.make_copy_atom(fx.UniversalCopy(VP * 32), fx.Int32)
            for j in fx.range_constexpr(TOP // VP):
                fx.copy(
                    read,
                    fx.slice(packed, (None, row * (TOP // VP) + j)),
                    fx.slice(words, (None, j)),
                )
        for slot in fx.range_constexpr(TOP):
            route = row * TOP + slot
            if fx.const_expr(full):
                pos = ids[route] if SORTED else route
            else:
                index = index_regs[slot] if MODE >= 8 else ids[route]
                if fx.const_expr(SORTED):
                    pos = (index >= 0).select(index, fx.Int32(0))
                    live = index >= 0
                else:
                    pos = route
                    live = (index >= 0) & (index < E)
            if fx.const_expr(STRIPE):
                src = pos + (col // (STRIPE // WIDTH)) * fx.get_scalar(ids.shape)
                segment = col % (STRIPE // WIDTH)
            else:
                src, segment = pos, col
            if fx.const_expr(OOB and not full):
                # Select the offset after adding any stripe displacement.
                # The descriptor ends before the unsigned offset of row -1.
                src = live.select(src, fx.Int32(-1))
            fx.copy(load, fx.slice(inputs, (0, None, src, segment)), regs)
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
        if fx.const_expr(ZIP):
            width = WIDTH // 2
            dest = fx.flat_divide(out, (1, width))
            store = fx.make_copy_atom(fx.UniversalCopy(width * 16), fx.BFloat16)
            region = 32 // WIDTH
            base = col // region * (region * 2) + col % region
            for j in fx.range_constexpr(2):
                piece = fx.make_rmem_tensor(width, fx.BFloat16)
                for i in fx.range_constexpr(width):
                    piece[i] = total[2 * i + j].to(fx.BFloat16)
                fx.copy(store, piece, fx.slice(dest, (0, None, row, base + j * region)))
        else:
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
    WIDTH, NT, _, MODE, _, _, _ = STYLE
    VEC = H // WIDTH
    rows = fx.get_scalar(out.shape[0])
    if fx.const_expr(MODE == 3):
        grid = (rows, VEC // NT, 1)
    elif fx.const_expr(MODE in (2, 9)):
        grid = (VEC // NT, rows, 1)
    else:
        grid = (fx.ceildiv(rows * VEC, NT), 1, 1)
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
    META: fx.Constexpr,
    FOLD: fx.Constexpr,
    SLAB: fx.Constexpr,
):
    NT, SHUFFLE, WIDE = STYLE[:3]
    # Route encoding can set separate buffer hints on BF16 reads and FP8 writes.
    READ_HINT = STYLE[3] if len(STYLE) == 5 else 0
    WRITE_HINT = STYLE[4] if len(STYLE) == 5 else 0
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
    if fx.const_expr(META):
        # Keep both factors or fold the coefficient into the activation scale.
        if (tid == 0) & (row < total[2]):
            if fx.const_expr(FOLD):
                route = order[row]
                wt = weights[route]
                if fx.const_expr(FOLD == 1):
                    scales[row] = scale * wt
                elif fx.const_expr(FOLD == 2):
                    scales[row] = (scale * factors[ids[route]]) * wt
                else:
                    scales[row] = factors[ids[route]] * (scale * wt)
            else:
                refs = fx.flat_divide(scales, (2,))
                info = fx.make_rmem_tensor(2, fx.Float32)
                info[0] = scale
                info[1] = weights[order[row]]
                fx.copy(
                    fx.make_copy_atom(fx.UniversalCopy64b(), fx.Float32),
                    info,
                    fx.slice(refs, (None, row)),
                )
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
            dest = group // 8 * 8 + group % 2 * 4 + group % 8 // 2 if WIDE else group
            if fx.const_expr(SLAB):
                r, c = _slab_pos(row, dest, fx.get_scalar(codes.shape[0]), K, 8, SLAB)
                fx.copy(write, out, fx.slice(dst, (0, None, r, c)))
            else:
                fx.copy(write, out, fx.slice(dst, (0, None, row, dest)))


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
    _encode_impl(x, codes, scales, x, x, x, x, x, K, STYLE, False, 0, SLAB).launch(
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
        x, codes, scales, order, weights, total, ids, factors, K, STYLE, True, FOLD, 0
    ).launch(grid=(fx.get_scalar(x.shape[0]), 1, 1), block=(NT, 1, 1), stream=stream)


@flyc.kernel
def _batch_impl(
    x: fx.Tensor,
    codes: fx.Tensor,
    scales: fx.Tensor,
    K: fx.Constexpr,
    STYLE: fx.Constexpr,
):
    # A wave owns a row. Pair two adjacent output groups in a dwordx4 store.
    _, _, WIDE, ROWS, WIDTH, SHORT = STYLE
    PAIRS = WIDTH // 8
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
                for q in fx.range_constexpr(PAIRS):
                    if fx.const_expr(WIDE and PAIRS == 2):
                        source = (
                            group // 4 * 8 + 4 * (group % 2) + group % 4 // 2 + 2 * q
                        )
                    else:
                        source = group * PAIRS + q
                    fx.copy(
                        read,
                        fx.slice(src, (0, None, row, source)),
                        fx.slice(chunks, (None, rep * PAIRS + q)),
                    )
        if fx.const_expr(SHORT):
            # BF16 magnitudes are ordered by their unsigned fields.
            packed = fx.Uint32(0)
            words = regs.load().bitcast(fx.Uint32)
            for j in fx.range_constexpr(REPS * WIDTH // 2):
                val = fx.Uint32(words[j]) & 0x7FFF7FFF
                packed = fx.Uint32(
                    llvm.inline_asm(
                        fx.Uint32.ir_type,
                        [packed.ir_value(), val.ir_value()],
                        "v_pk_max_u16 $0, $1, $2",
                        "=v,v,v",
                        has_side_effects=False,
                    )
                )
            word = fx.make_rmem_tensor(1, fx.Uint32)
            word[0] = packed
            pair = fx.make_rmem_tensor(2, fx.BFloat16)
            pair.store(word.load().bitcast(fx.BFloat16))
            peak = fx.maximumf(pair[0].to(fx.Float32), pair[1].to(fx.Float32))
        else:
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
                result = fx.make_rmem_tensor(2 * PAIRS, fx.Uint32)
                for j in fx.range_constexpr(2 * PAIRS):
                    base = rep * WIDTH + j // 2 * 8 + j % 2
                    result[j] = _pack_fp8(
                        regs[base].to(fx.Float32) * inv,
                        regs[base + 2].to(fx.Float32) * inv,
                        regs[base + 4].to(fx.Float32) * inv,
                        regs[base + 6].to(fx.Float32) * inv,
                    )
                out = fx.make_rmem_tensor(WIDTH, fx.Float8E4M3FN)
                out.store(result.load().bitcast(fx.Float8E4M3FN))
                dest = (
                    group // 8 * 8 + group % 2 * 4 + group % 8 // 2
                    if WIDE and PAIRS == 1
                    else group
                )
                fx.copy(write, out, fx.slice(dst, (0, None, row, dest)))


@flyc.jit
def launch_batch(
    x, codes, scales, K: fx.Constexpr, STYLE: fx.Constexpr, stream: fx.Stream
):
    ROWS = STYLE[3]
    _batch_impl(x, codes, scales, K, STYLE).launch(
        grid=(fx.ceildiv(fx.get_scalar(x.shape[0]), ROWS), 1, 1),
        block=(32 * ROWS, 1, 1),
        stream=stream,
    )
