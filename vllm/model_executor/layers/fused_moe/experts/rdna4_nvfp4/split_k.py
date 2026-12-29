# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Share K64 packets across cooperating waves for short grouped batches."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm

from .ops import (
    WAVE,
    _fma,
    _optimized_activation,
    _restore_value,
    _scale_lane,
    _weight_codes,
)


def _exchange(a, b, half):
    # Exchange word 1 from the low half with word 0 from the high half.
    remote = (half == 0).select(b, a).ir_value()
    lo = fx.Int32(0x76543210).ir_value()
    hi = fx.Int32(-0x01234568).ir_value()
    peer = fx.Uint32(
        fx.rocdl.permlanex16(remote.type, remote, remote, lo, hi, False, False)
    )
    return (half == 0).select(a, peer), (half == 0).select(peer, b)


def _read_k64(weights, codes, expert, n, group, half, mode):
    """Issue one vector scale read for four consecutive K16 groups."""
    short = fx.make_copy_atom(fx.rocdl.BufferCopy32b(5), fx.Uint8)
    long = fx.make_copy_atom(fx.rocdl.BufferCopy128b(5), fx.Uint8)
    scales = fx.make_rmem_tensor(4, fx.Uint8)
    fx.copy(short, fx.slice(codes, (0, 0, None, expert, n, group)), scales)
    packed = fx.make_rmem_tensor(4, fx.Uint32)
    if mode == 1:
        for j in fx.range_constexpr(4):
            b = fx.make_rmem_tensor(4, fx.Uint8)
            fx.copy(
                short,
                fx.slice(weights, (0, 0, None, expert, n, 8 * group + 2 * j + half)),
                b,
            )
            packed[j] = b.load().bitcast(fx.Uint32)[0]
    else:
        b = fx.make_rmem_tensor(16, fx.Uint8)
        fx.copy(long, fx.slice(weights, (0, 0, None, expert, n, 2 * group + half)), b)
        words = b.load().bitcast(fx.Uint32)
        for j in fx.range_constexpr(2):
            low, high = _exchange(
                fx.Uint32(words[2 * j]), fx.Uint32(words[2 * j + 1]), half
            )
            packed[j] = low
            packed[j + 2] = high
    return (packed, scales)


@flyc.kernel
def _stripe_impl(
    a: fx.Tensor,
    scale_a: fx.Tensor,
    w: fx.Tensor,
    scales: fx.Tensor,
    factors: fx.Tensor,
    order: fx.Tensor,
    tiles: fx.Tensor,
    total: fx.Tensor,
    out: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP: fx.Constexpr,
    ACT: fx.Constexpr,
    LAYOUT: fx.Constexpr,
):
    CAP, MODE, SPLIT, WIDE, BUFFER, FLEX, ROLLS, CODE = LAYOUT
    # All split-K schedules are gate/up on the K=2560, top-10 geometry.
    COLS = 2
    tile = fx.block_idx.x // (N // 16)
    ordinal = fx.block_idx.x % (N // 16)
    lane = fx.thread_idx.x % WAVE
    split = fx.thread_idx.x // WAVE
    half = lane // 16
    area = (
        fx.SharedAllocator()
        .allocate(fx.Array[fx.Float32, CAP // 2 * COLS * WAVE * SPLIT, 16])
        .peek()
        .view(fx.make_layout(CAP // 2 * COLS * WAVE * SPLIT, 1))
    )
    NROWS = N * 2
    E = fx.get_scalar(factors.shape)
    w = fx.make_view(
        fx.get_iter(w),
        fx.make_layout((E, NROWS, K // 2), (NROWS * (K // 2), K // 2, 1)),
    )
    scales = fx.make_view(
        fx.get_iter(scales),
        fx.make_layout((E, NROWS, K // 16), (NROWS * (K // 16), K // 16, 1)),
    )
    a = fx.make_view(
        fx.get_iter(a), fx.make_layout((fx.get_scalar(a.shape[0]), K), (K, 1))
    )
    out = fx.make_view(
        fx.get_iter(out), fx.make_layout((fx.get_scalar(out.shape[0]), N), (N, 1))
    )
    tiles = fx.make_view(
        fx.get_iter(tiles),
        fx.make_layout((fx.get_scalar(tiles.shape[0]), 3), (3, 1)),
    )

    def sync():
        spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

    def project(BM, expert, first, rows, out):
        BANDS = BM // 16
        channel = ordinal * 16 + lane % 16
        factor = factors[expert]
        AW = 16 if WIDE else 8
        if fx.const_expr(BUFFER):
            a_words = fx.flat_divide(
                fx.rocdl.make_buffer_tensor(a, max_size=False), (1, AW)
            )
            sa = fx.make_copy_atom(
                fx.rocdl.BufferCopy128b(0) if WIDE else fx.rocdl.BufferCopy64b(0),
                fx.Float8E4M3FN,
            )
        else:
            a_words = fx.flat_divide(a, (1, AW))
            sa = fx.make_copy_atom(fx.UniversalCopy(AW * 8), fx.Float8E4M3FN)
        b_words = fx.flat_divide(
            fx.rocdl.make_buffer_tensor(w, max_size=False),
            (1, 1, 4 if MODE == 1 else 16),
        )
        scale_words = fx.flat_divide(
            fx.rocdl.make_buffer_tensor(scales, max_size=False), (1, 1, 4)
        )
        model = fx.make_view(fx.get_iter(a), fx.make_layout((BM, 16), (16, 1)))
        right = fx.make_view(fx.get_iter(a), fx.make_layout((16, 16), (16, 1)))
        atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.Float8E4M3FN, fx.Float32))
        mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 1, 0)))
        thread = mma.thr_slice(lane)
        left = thread.make_fragment_A(model)
        b = thread.make_fragment_B(right)
        partial = thread.make_fragment_C(model)
        acc = fx.make_rmem_tensor(COLS * 8 * BANDS, fx.Float32)
        acc.fill(0)
        indices = fx.make_rmem_tensor(BANDS, fx.Int32)
        for band in fx.range_constexpr(BANDS):
            pos = first + fx.min(16 * band + lane % 16, rows - 1)
            indices[band] = order[pos] // TOP
        PARTS = K // (64 * SPLIT)
        WIDTH = 8 * BANDS

        # Each split sees every SPLIT-th K64 packet of this route.
        def update(acc, b, partial, left, part):
            stage = part * SPLIT + split
            blocks = fx.make_rmem_tensor(COLS * 4, fx.Uint32)
            scales4 = fx.make_rmem_tensor(COLS * 4, fx.Uint8)
            for col in fx.range_constexpr(COLS):
                idx = channel + N * col
                data, codes = _read_k64(
                    b_words, scale_words, expert, idx, stage, half, MODE
                )
                for j in fx.range_constexpr(4):
                    blocks[4 * col + j] = data[j]
                    scales4[4 * col + j] = codes[j]
            if fx.const_expr(WIDE):
                registers = fx.make_rmem_tensor(BANDS * 32, fx.Float8E4M3FN)
                chunks = fx.flat_divide(registers, (16,))
                for band in fx.range_constexpr(BANDS):
                    for chunk in fx.range_constexpr(2):
                        src = fx.slice(
                            a_words,
                            (0, None, indices[band], 4 * stage + 2 * half + chunk),
                        )
                        fx.copy(sa, src, fx.slice(chunks, (None, 2 * band + chunk)))
                fragments = fx.flat_divide(registers, (8,))
            for j in fx.range_constexpr(4):
                for band in fx.range_constexpr(BANDS):
                    if fx.const_expr(WIDE):
                        src = fx.slice(fragments, (None, 4 * band + j))
                        fx.copy(
                            fx.make_copy_atom(fx.UniversalCopy64b(), fx.Float8E4M3FN),
                            src,
                            fx.slice(left, (None, band, 0)),
                        )
                    else:
                        src = fx.slice(
                            a_words,
                            (0, None, indices[band], 8 * stage + 2 * j + half),
                        )
                        fx.copy(sa, src, fx.slice(left, (None, band, 0)))
                for col in fx.range_constexpr(COLS):
                    pair = fx.make_rmem_tensor(2, fx.Uint32)
                    pair[0], pair[1] = _weight_codes(blocks[4 * col + j], CODE)
                    b.store(pair.load().bitcast(fx.Float8E4M3FN))
                    partial.fill(0)
                    fx.gemm(atom, partial, left, b, partial)
                    scale = _scale_lane(
                        fx.Uint32(scales4.load().bitcast(fx.Uint32)[col]), j
                    )
                    for row in fx.range_constexpr(WIDTH):
                        index = col * WIDTH + row
                        acc[index] = _fma(partial[row], scale, acc[index])

        if fx.const_expr(ROLLS):
            for block in range(PARTS // 2):
                for j in fx.range_constexpr(2):
                    update(acc, b, partial, left, block * 2 + j)
            if fx.const_expr(PARTS % 2):
                update(acc, b, partial, left, PARTS - 1)
        else:
            for part in range(PARTS):
                update(acc, b, partial, left, part)

        # Keep each WMMA vector together before the inter-wave reduction.
        for i in fx.range_constexpr(COLS * BANDS):
            z = fx.make_rmem_tensor(8, fx.Float32)
            for j in fx.range_constexpr(8):
                z[j] = acc[i * 8 + j]
            v = z.load()
            z.store(llvm.inline_asm(v.type, [v], "", "=v,0", has_side_effects=True))
            for j in fx.range_constexpr(8):
                acc[8 * i + j] = z[j]
        OUTPUTS = WIDTH // SPLIT
        values = fx.make_rmem_tensor(COLS * OUTPUTS, fx.Float32)
        # All waves write their partials. Partition the output among
        # them so every wave participates in reduction and gating.
        ELEMENTS = WIDTH * COLS
        for j in fx.range_constexpr(ELEMENTS):
            area[(split * ELEMENTS + j) * WAVE + lane] = acc[j]
        sync()
        for j in fx.range_constexpr(COLS * OUTPUTS):
            base = (j * SPLIT + split) * WAVE + lane
            value = area[base]
            for source in fx.range_constexpr(1, SPLIT):
                value = value + area[base + source * ELEMENTS * WAVE]
            values[j] = value
        copy = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        writer = fx.make_tiled_copy_C(copy, mma).get_slice(lane)
        coords = fx.make_view(
            fx.make_int_tuple((0, 0)), fx.make_identity_layout((BM, 16))
        )
        owned = writer.partition_D(coords)
        stride = fx.get_scalar(owned[1][0]) - fx.get_scalar(owned[0][0])
        for slot in fx.range_constexpr(OUTPUTS):
            row = fx.get_scalar(owned[slot * SPLIT][0]) + split * stride
            if row < rows:
                pos = first + row
                mult = scale_a[order[pos] // TOP]
                g = _restore_value(values[slot], CODE) * factor * mult
                u = _restore_value(values[OUTPUTS + slot], CODE) * factor * mult
                out[pos, channel] = _optimized_activation(
                    g, u, ACT, False, False, False
                )

    if tile < total[0]:
        expert, first, rows = (tiles[tile, 0], tiles[tile, 1], tiles[tile, 2])
        if fx.const_expr(FLEX and CAP == 32):
            if rows <= 16:
                project(16, expert, first, rows, out)
            else:
                project(32, expert, first, rows, out)
        else:
            project(CAP, expert, first, rows, out)


@flyc.jit
def launch_split_k(
    a,
    scale_a,
    w,
    scales,
    factors,
    order,
    tiles,
    total,
    out,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP: fx.Constexpr,
    ACT: fx.Constexpr,
    LAYOUT: fx.Constexpr,
    stream: fx.Stream,
):
    SPLIT = LAYOUT[2]
    _stripe_impl(
        a,
        scale_a,
        w,
        scales,
        factors,
        order,
        tiles,
        total,
        out,
        N,
        K,
        TOP,
        ACT,
        LAYOUT,
    ).launch(
        grid=(fx.get_scalar(tiles.shape[0]) * (N // 16), 1, 1),
        block=(32 * SPLIT, 1, 1),
        stream=stream,
    )
