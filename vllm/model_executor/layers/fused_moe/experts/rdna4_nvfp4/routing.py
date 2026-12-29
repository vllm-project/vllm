# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Build the two expert worklists and quantize input rows on the same grid."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu

from .ops import WAVE, _pack_fp8, _wave_max


def _wave_sum(value, lane):
    for j in fx.range_constexpr(WAVE.bit_length() - 1):
        delta = 1 << j
        other = fx.shuffle_up(value, delta, WAVE)
        value = (lane >= delta).select(value + other, value)
    return value


@flyc.kernel
def _front_impl(
    x: fx.Tensor,
    codes: fx.Tensor,
    scales: fx.Tensor,
    ids: fx.Tensor,
    order: fx.Tensor,
    gate: fx.Tensor,
    down: fx.Tensor,
    total: fx.Tensor,
    reverse: fx.Tensor,
    gate_acc: fx.Tensor,
    down_acc: fx.Tensor,
    slots: fx.Tensor,
    answers: fx.Tensor,
    CLEAR: fx.Constexpr,
    BLOCKS: fx.Constexpr,
    TOP: fx.Constexpr,
    CAPACITY: fx.Constexpr,
    E: fx.Constexpr,
    GM: fx.Constexpr,
    DM: fx.Constexpr,
    K: fx.Constexpr,
    FORMAT: fx.Constexpr,
    NT: fx.Constexpr,
    RETAIN: fx.Constexpr,
    INVERSE: fx.Constexpr,
):
    alloc = fx.SharedAllocator()

    def _front_token(x, codes, scales, K, NT, STYLE, row, tid):
        wave, lane = tid // WAVE, tid % WAVE
        REPS = (K // 8 + NT - 1) // NT
        WAVES = NT // WAVE
        src = fx.flat_divide(x, (1, 8))
        dst = fx.flat_divide(codes, (1, 8))
        regs = fx.make_rmem_tensor(REPS * 8, fx.BFloat16)
        regs.fill(0)
        chunks = fx.flat_divide(regs, (8,))
        read = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
        write = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Float8E4M3FN)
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
                alloc.allocate(fx.Array[fx.Float32, WAVES, 16])
                .peek()
                .view(fx.make_layout(WAVES, 1))
            )
            if lane == 0:
                shared[wave] = peak
            spaces = ir.ArrayAttr.get(
                [ir.Attribute.parse("#gpu.address_space<workgroup>")]
            )
            fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)
            if fx.const_expr(STYLE % 16 < 8):
                peak = shared[0]
                for j in fx.range_constexpr(1, WAVES):
                    peak = fx.maximumf(peak, shared[j])
            else:
                idx = fx.min(
                    lane % (1 << (WAVES - 1).bit_length()), fx.Int32(WAVES - 1)
                )
                peak = shared[idx]
                for bit in fx.range_constexpr((WAVES - 1).bit_length()):
                    peak = fx.maximumf(peak, fx.shuffle_xor(peak, 1 << bit, WAVE))
        scale = (peak == 0.0).select(fx.Float32(1.0), peak * (1.0 / 448.0))
        if tid == 0:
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
                dest = (
                    group // 8 * 8 + group % 2 * 4 + group % 8 // 2
                    if STYLE >= 16
                    else group
                )
                fx.copy(write, out, fx.slice(dst, (0, None, row, dest)))

    # CAPACITY is rounded up to share compiled kernels across nearby M.
    # Mask memory accesses with the live count on each graph replay.
    def _front_schedule(
        ids, order, gate, down, total, reverse, CAPACITY, E, GM, DM, NT, RETAIN, INVERSE
    ):
        tid = fx.thread_idx.x
        wave, lane = tid // WAVE, tid % WAVE
        WAVES = (E + 31) // 32
        PADDED = WAVES * WAVE
        route_count = fx.get_scalar(ids.shape[0])
        GROUPS = (CAPACITY + NT - 1) // NT if RETAIN else fx.ceildiv(route_count, NT)
        STRATEGY = FORMAT // 32
        # Bound the sum of descriptor counts even if every slot
        # goes to a different expert. Allow a signed 31-bit prefix.
        ACTIVE = min(E, CAPACITY)
        RB = CAPACITY.bit_length()
        GB = (ACTIVE + (CAPACITY - ACTIVE) // GM).bit_length()
        DB = 0 if GM == DM else (ACTIVE + (CAPACITY - ACTIVE) // DM).bit_length()
        COMPACT = STRATEGY & 1 and (RB + GB + DB <= 31)
        FLAT = STRATEGY & 2
        FIRST = STRATEGY & 4
        TOKEN = STRATEGY & 8

        def location(group):
            return tid * GROUPS + group if TOKEN else group * NT + tid

        hist = (
            alloc.allocate(fx.Array[fx.Int32, PADDED, 16])
            .peek()
            .view(fx.make_layout(PADDED, 1))
        )
        ends = (
            alloc.allocate(fx.Array[fx.Int32, 2 * WAVES, 16])
            .peek()
            .view(fx.make_layout(2 * WAVES, 1))
        )
        spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

        def sync():
            fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

        def increment(index):
            return fx.atomic_add(
                fx.get_iter(hist) + index, 1, syncscope=fx.rocdl.SyncScope.Workgroup
            )

        if tid < PADDED:
            hist[tid] = fx.Int32(0)
        sync()
        if fx.const_expr(RETAIN):
            selected = fx.make_rmem_tensor(GROUPS, fx.Int32)
            ranks = fx.make_rmem_tensor(GROUPS, fx.Int32)
            for group in fx.range_constexpr(GROUPS):
                route = location(group)
                index = fx.Int32(-1)
                rank = fx.Int32(0)
                if route < route_count:
                    index = ids[route]
                    if (index >= 0) & (index < E):
                        rank = increment(index)
                selected[group] = index
                ranks[group] = rank
        else:
            for group in range(GROUPS):
                route = location(group)
                if route < route_count:
                    index = ids[route]
                    if (index >= 0) & (index < E):
                        increment(index)
        sync()
        size = fx.Int32(0)
        ng = fx.Int32(0)
        nd = fx.Int32(0)
        rows = fx.Int32(0)
        tiles = fx.Int32(0)
        if tid < PADDED:
            size = hist[tid]
            ng = fx.ceildiv(size, GM)
            nd = fx.ceildiv(size, DM)
            if fx.const_expr(COMPACT):
                counts = size + (ng << RB)
                if fx.const_expr(GM != DM):
                    counts = counts + (nd << (RB + GB))
                rows = _wave_sum(counts, lane)
            else:
                rows = _wave_sum(size, lane)
                tiles = _wave_sum(ng + 65536 * nd, lane)
            if lane == 31:
                ends[wave] = rows
                if fx.const_expr(not COMPACT):
                    ends[wave + WAVES] = tiles
        sync()

        def emit(view, start, first, count, num, height):
            if fx.const_expr(FIRST):
                has_tile = count > 0
                if has_tile:
                    view[start, 0] = tid
                    view[start, 1] = first
                    view[start, 2] = fx.min(height, num)
            for j in range(1 if FIRST else 0, count):
                view[start + j, 0] = tid
                view[start + j, 1] = first + j * height
                view[start + j, 2] = fx.min(height, num - j * height)

        if tid < PADDED:
            if fx.const_expr(FLAT):
                for j in fx.range_constexpr(WAVES - 1):
                    rows = rows + (wave > j).select(ends[j], fx.Int32(0))
                    if fx.const_expr(not COMPACT):
                        tiles = tiles + (wave > j).select(ends[j + WAVES], fx.Int32(0))
            else:
                for j in range(wave):
                    rows = rows + ends[j]
                    if fx.const_expr(not COMPACT):
                        tiles = tiles + ends[j + WAVES]
            if fx.const_expr(COMPACT):
                gates = (rows >> RB) & ((1 << GB) - 1)
                downs = gates if GM == DM else rows >> (RB + GB)
                rows = rows & ((1 << RB) - 1)
            else:
                gates = tiles % 65536
                downs = tiles // 65536
            first = rows - size
            hist[tid] = first
            emit(gate, gates - ng, first, ng, size, GM)
            if fx.const_expr(GM != DM):
                emit(down, downs - nd, first, nd, size, DM)
            if tid == PADDED - 1:
                total[0] = gates
                total[1] = downs
                total[2] = rows
        sync()
        if fx.const_expr(RETAIN):
            for group in fx.range_constexpr(GROUPS):
                index = selected[group]
                route = location(group)
                if (index >= 0) & (index < E):
                    pos = hist[index] + ranks[group]
                    order[pos] = route
                    if fx.const_expr(INVERSE):
                        reverse[route] = pos
                elif fx.const_expr(INVERSE):  # noqa: SIM102 - specialize before the lane check
                    if route < route_count:
                        reverse[route] = fx.Int32(-1)
        else:
            for group in range(GROUPS):
                route = location(group)
                if route < route_count:
                    index = ids[route]
                    if (index >= 0) & (index < E):
                        pos = increment(index)
                        order[pos] = route
                        if fx.const_expr(INVERSE):
                            reverse[route] = pos
                    elif fx.const_expr(INVERSE):
                        reverse[route] = fx.Int32(-1)

    # Other workgroups can convert independent token rows at the same time.
    def prepare_token(row, tid, counts, rows, slots, answers):
        if fx.const_expr(CLEAR):
            point = row * NT + tid
            if point < fx.get_scalar(counts.shape):
                counts[point] = fx.Int32(0)
        if fx.const_expr(BLOCKS):
            # Start with one credit for each missing expert. Empty tokens
            # never get a producer. Clear only their final rows.
            zero = fx.make_rmem_tensor(8, fx.BFloat16)
            zero.fill(0)
            store = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
            partial = fx.flat_divide(slots, (1, 8))
            result = fx.flat_divide(answers, (1, 8))
            inactive = fx.Int32(0)
            for position in fx.range_constexpr(TOP):
                index = ids[row * TOP + position]
                invalid = (index < 0) | (index >= E)
                inactive = inactive + invalid.to(fx.Int32)
                if invalid & (tid < K // 8):
                    span = fx.get_scalar(slots.shape[1]) // 8
                    location = (
                        tid // span * fx.get_scalar(ids.shape[0]) + row * TOP + position
                    )
                    fx.copy(
                        store, zero, fx.slice(partial, (0, None, location, tid % span))
                    )
            if tid < BLOCKS:
                rows[row * BLOCKS + tid] = inactive
            if (inactive == TOP) & (tid < K // 8):
                fx.copy(store, zero, fx.slice(result, (0, None, row, tid)))

    if fx.block_idx.x == 0:
        _front_schedule(
            ids,
            order,
            gate,
            down,
            total,
            reverse,
            CAPACITY,
            E,
            GM,
            DM,
            NT,
            RETAIN,
            INVERSE,
        )
    else:
        if fx.const_expr(CLEAR or BLOCKS):
            prepare_token(
                fx.block_idx.x - 1,
                fx.thread_idx.x,
                gate_acc,
                down_acc,
                slots,
                answers,
            )
        _front_token(
            x,
            codes,
            scales,
            K,
            NT,
            FORMAT % 32,
            fx.block_idx.x - 1,
            fx.thread_idx.x,
        )


@flyc.jit
def launch_routing(
    x,
    codes,
    scales,
    ids,
    order,
    gate,
    down,
    total,
    reverse,
    gate_acc,
    down_acc,
    slots,
    answers,
    CLEAR: fx.Constexpr,
    BLOCKS: fx.Constexpr,
    TOP: fx.Constexpr,
    CAPACITY: fx.Constexpr,
    E: fx.Constexpr,
    GM: fx.Constexpr,
    DM: fx.Constexpr,
    K: fx.Constexpr,
    FORMAT: fx.Constexpr,
    NT: fx.Constexpr,
    RETAIN: fx.Constexpr,
    INVERSE: fx.Constexpr,
    stream: fx.Stream,
):
    blocks = 1 + fx.get_scalar(x.shape[0])
    _front_impl(
        x,
        codes,
        scales,
        ids,
        order,
        gate,
        down,
        total,
        reverse,
        gate_acc,
        down_acc,
        slots,
        answers,
        CLEAR,
        BLOCKS,
        TOP,
        CAPACITY,
        E,
        GM,
        DM,
        K,
        FORMAT,
        NT,
        RETAIN,
        INVERSE,
    ).launch(grid=(blocks, 1, 1), block=(NT, 1, 1), stream=stream)
