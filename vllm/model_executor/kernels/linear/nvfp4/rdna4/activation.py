# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Dynamic per-token FP8 conversion and fused NVFP4 projections on RDNA 4."""

from collections.abc import Callable

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, llvm, math

from .config import (
    NvFp4GemmConfig,
    overlap_tile,
    pair_partials,
    prefetch_dot,
    small_wmma_rows,
    stream_activation,
)
from .wmma import (
    _decode_word,
    _load_multiplier,
    _lookup,
    _scale_value,
    _tile_params,
    _wmma_tile,
    packed_wmma,
)


def _maximum(x, y):
    return fx.Float32(arith.maxnumf(x.ir_value(), y.ir_value()))


def _packed_max(x, width):
    # Positive BF16 bit patterns sort as unsigned integers. Reduce both
    # halves in parallel before expanding the largest value to FP32.
    words = x.load().bitcast(fx.Uint32)
    pair_type = ir.VectorType.get([2], ir.IntegerType.get_signless(16))

    def maximum(a, b):
        pair = arith.maxui(
            llvm.bitcast(pair_type, a.ir_value()), llvm.bitcast(pair_type, b.ir_value())
        )
        return fx.Uint32(llvm.bitcast(fx.Uint32.ir_type, pair))

    peaks = fx.make_rmem_tensor(4, fx.Uint32)
    peaks.fill(0)
    for i in fx.range_constexpr(width // 2):
        word = fx.Uint32(words[i]) & 0x7FFF7FFF
        peaks[i % 4] = maximum(fx.Uint32(peaks[i % 4]), word)
    result = fx.Uint32(peaks[0])
    for i in fx.range_constexpr(3):
        result = maximum(result, fx.Uint32(peaks[i + 1]))
    lo = fx.Uint32(result << 16)
    hi = fx.Uint32(result & 0xFFFF0000)
    bits = arith.maxui(lo.ir_value(), hi.ir_value())
    return fx.Float32(arith.bitcast(fx.Float32.ir_type, bits))


@flyc.jit
def _row_scale(
    x,
    waves: fx.Constexpr,
    scratch,
    lds_spaces,
    width: fx.Constexpr,
    rows: fx.Constexpr,
    parts: fx.Constexpr,
    packed_max: fx.Constexpr,
    spread: fx.Constexpr,
    compact: fx.Constexpr = False,
):
    if fx.const_expr(packed_max):
        mx = _packed_max(x, width)
    else:
        # Independent maxima shorten the dependency chain on narrow WMMA grids.
        maxima = fx.make_rmem_tensor(parts, fx.Float32)
        maxima.fill(0)
        for i in fx.range_constexpr(width):
            v = x[i].to(fx.Float32)
            maxima[i % parts] = _maximum(
                fx.Float32(maxima[i % parts]), fx.Float32(math.absf(v.ir_value()))
            )
        mx = fx.Float32(maxima[0])
        for i in fx.range_constexpr(parts - 1):
            mx = _maximum(mx, fx.Float32(maxima[i + 1]))
    lane = fx.thread_idx.x % 32
    if fx.const_expr(spread):
        mx = _maximum(mx, fx.Float32(fx.gpu.shuffle_xor(mx, 4, 32)))
        mx = _maximum(mx, fx.Float32(fx.gpu.shuffle_xor(mx, 16, 32)))
        row = lane % 4 + lane % 16 // 8 * 4
        leader = (lane < 16) & (lane % 8 < 4)
    else:
        for step in fx.range_constexpr((32 // rows).bit_length() - 1):
            mx = _maximum(mx, fx.Float32(fx.gpu.shuffle_xor(mx, rows << step, 32)))
        row = fx.thread_idx.x % rows
        leader = lane < rows
    if leader:
        wave = fx.thread_idx.x // 32
        if fx.const_expr(compact):
            # The largest magnitude is itself a BF16 input magnitude.
            scratch[row * waves + wave] = mx.to(fx.BFloat16)
        else:
            scratch[wave * rows + row] = mx
    fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
    # Match the E4M3 scaling floor in dynamic_per_token_scaled_fp8_quant.
    peak = fx.Float32(1.0 / 512.0)
    if fx.const_expr(compact):
        values = fx.make_view(
            fx.get_iter(scratch) + row * waves, fx.make_layout(waves, 1)
        )
        peak = _maximum(peak, _packed_max(values, waves))
    else:
        for i in fx.range_constexpr(waves):
            peak = _maximum(peak, fx.Float32(scratch[i * rows + row]))
    return peak / fx.Float32(448.0)


def _rescale(x, scale, inverse):
    # Correct the shared reciprocal's rounding error at FP8 midpoints.
    q = x * inverse
    error = fx.Float32(llvm.intr_fma(q.ir_value(), scale.ir_value(), (-x).ir_value()))
    return fx.Float32(
        llvm.intr_fma((-error).ir_value(), inverse.ir_value(), q.ir_value())
    )


def _pack(x, scale, width, split=False):
    if split:
        inverse = fx.Float32(
            llvm.call_intrinsic(
                fx.Float32.ir_type, "llvm.amdgcn.rcp.f32", [scale.ir_value()], [], []
            )
        )
        # Keep 16 significant bits so BF16 times hi is exact in FP32.
        # Round down strictly to keep both products the same sign at zero.
        bits = fx.Int32(arith.bitcast(fx.Int32.ir_type, inverse.ir_value()))
        hi = fx.Float32(
            arith.bitcast(fx.Float32.ir_type, ((bits - 1) & -256).ir_value())
        )
        error = fx.Float32(
            llvm.intr_fma(
                (-hi).ir_value(), scale.ir_value(), fx.Float32(1.0).ir_value()
            )
        )
        lo = error * inverse
    else:
        inverse = fx.Float32(1.0) / scale

    def convert(value):
        x32 = value.to(fx.Float32)
        if split:
            return fx.Float32(
                llvm.intr_fma(x32.ir_value(), lo.ir_value(), (x32 * hi).ir_value())
            )
        return _rescale(x32, scale, inverse)

    packed = fx.make_rmem_tensor(width // 4, fx.Uint32)
    for i in fx.range_constexpr(width // 4):
        bits = fx.Int32(0)
        for j in fx.range_constexpr(2):
            low = convert(x[i * 4 + j * 2])
            high = convert(x[i * 4 + j * 2 + 1])
            bits = fx.Int32(
                llvm.call_intrinsic(
                    fx.Int32.ir_type,
                    "llvm.amdgcn.cvt.pk.fp8.f32",
                    [
                        low.ir_value(),
                        high.ir_value(),
                        bits.ir_value(),
                        fx.Boolean(j == 1).ir_value(),
                    ],
                    [],
                    [],
                )
            )
        packed[i] = fx.Uint32(bits)
    return packed


def _dot4(left, right, acc):
    return fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type,
            "llvm.amdgcn.dot4.f32.fp8.fp8",
            [fx.Uint32(left).ir_value(), right.ir_value(), acc.ir_value()],
            [],
            [],
        )
    )


@flyc.kernel
def _activation(
    a: fx.Tensor,
    out: fx.Tensor,
    token_scales,
    counters,
    weights,
    scales,
    factor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    width: fx.Constexpr,
    columns: fx.Constexpr,
    stream_input: fx.Constexpr,
    clear_counters: fx.Constexpr,
    prefetch: fx.Constexpr,
):
    t = fx.thread_idx.x
    row = fx.block_idx.x
    waves = (k // width + 31) // 32
    shared = fx.SharedAllocator()
    lds = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    scratch = (
        shared.allocate(fx.Array[fx.Float32, waves, 16])
        .peek()
        .view(fx.make_layout(waves, 1))
    )
    if fx.const_expr(stream_input):
        # Each buffer copy reads exactly eight BF16 values.
        buf = fx.rocdl.make_buffer_tensor(a, max_size=False)
        layout = fx.make_layout((8, k // 8, fx.get_scalar(a.shape[0])), (1, 8, k))
        view = fx.make_view(fx.get_iter(buf), layout)
        load = fx.make_copy_atom(fx.rocdl.BufferCopy128b(6), fx.BFloat16)
        x = fx.make_rmem_tensor(width, fx.BFloat16)
        for part in fx.range_constexpr(width // 8):
            src = fx.slice(view, (None, t * (width // 8) + part, row))
            values = fx.make_fragment_like(src)
            fx.copy(load, src, values)
            for i in fx.range_constexpr(8):
                x[part * 8 + i] = values[i]
    else:
        vec = fx.make_view(
            fx.get_iter(a) + row * k + t * width, fx.make_layout(width, 1)
        )
        load = fx.make_copy_atom(fx.UniversalCopy(128), fx.BFloat16)
        x = fx.make_fragment_like(vec)
        if fx.const_expr(k % (width * 32)):
            # Keep a full wave for the shuffles without reading the next row.
            x.fill(0)
            if t < k // width:
                fx.copy(load, vec, x)
        else:
            fx.copy(load, vec, x)
    if fx.const_expr(clear_counters):
        # Each output group has a whole number of waves, so no partial store.
        first = (row * (waves * 32) + t) * 4
        if first < fx.get_scalar(counters.shape):
            zeros = fx.make_rmem_tensor(4, fx.Int32)
            zeros.fill(0)
            dst = fx.make_view(fx.get_iter(counters) + first, fx.make_layout(4, 1))
            dst.store(zeros.load())
    # Each lane of a one-column tile reads one complete K16 group.
    # Start that read before reducing the per-token maximum.
    single = prefetch and columns == 1
    consecutive = (
        columns == 16
        and n <= 1024
        and k % 512 == 0
        and k <= (6144 if n < 256 else 8192)
    )
    panel = prefetch and columns == 16
    if fx.const_expr(single):
        col = fx.block_idx.y
        ix = ((col // 64) * (k // 64) + t // 4) * 256 + (col % 64) * 4 + t % 4
        pair = fx.make_view(fx.get_iter(weights) + ix * 2, fx.make_layout(2, 1)).load()
        raw = scales[ix]
    scale = _row_scale(x, waves, scratch, lds, width, 1, 1, prefetch, False)
    packed = _pack(x, scale, width, prefetch)
    # Four adjacent K16 groups form a K64 panel. Read all four
    # assigned columns before starting the dot products.
    if fx.const_expr(panel):
        dot_col = fx.block_idx.y * columns
        all_words = fx.make_rmem_tensor(32, fx.Int32)
        all_scales = fx.make_rmem_tensor(16, fx.Uint8)
        for j in fx.range_constexpr(4):
            column = dot_col % 64 + t % 4 + 4 * j
            ix = ((dot_col // 64) * (k // 64) + t // 4) * 256 + column * 4
            words = fx.make_view(
                fx.get_iter(weights) + ix * 2, fx.make_layout(8, 1)
            ).load()
            scale_bytes = fx.make_view(
                fx.get_iter(scales) + ix, fx.make_layout(4, 1)
            ).load()
            for d in fx.range_constexpr(4):
                all_words[j * 8 + d * 2] = words[d * 2]
                all_words[j * 8 + d * 2 + 1] = words[d * 2 + 1]
                all_scales[j * 4 + d] = scale_bytes[d]
    if fx.const_expr(columns == 0):
        dst = fx.make_view(
            fx.get_iter(out) + (row * k + t * width) // 4, fx.make_layout(width // 4, 1)
        )
        dst.store(packed.load().bitcast(fx.Int32))
        if t == 0:
            token_scales[row] = scale
    else:
        # Adjacent lanes read adjacent columns of the same packed K16 group.
        # Each wave still covers all 32 groups by exchanging packed activations.
        lanes = 8 if columns == 8 else min(columns, 4)
        groups = 32 // lanes
        wave = t // 32
        lane = t % 32
        col = fx.block_idx.y * columns
        partials = (
            shared.allocate(fx.Array[fx.Float32, waves * columns, 16])
            .peek()
            .view(fx.make_layout((columns, waves), (waves, 1)))
        )
        # Stream the packed K16 groups on wide dot grids. Use separate hints
        # for the scale byte and the pair of weight words.
        size = n * k
        stream_dot = n >= 2048 and (
            columns == 4 or (columns == 8 and k <= 6144 and size <= 35 * 1024**2)
        )
        if fx.const_expr(stream_dot):
            wptr = fx.get_iter(fx.rocdl.make_buffer_tensor(weights, max_size=False))
            sptr = fx.get_iter(fx.rocdl.make_buffer_tensor(scales, max_size=False))
            middle = 23 * 1024**2 <= size <= 35 * 1024**2
            weight_hint = 6 if middle and columns == 8 else 1
            scale_hint = (5 if columns == 8 else 0) if middle else 1
            load_pair = fx.make_copy_atom(fx.rocdl.BufferCopy64b(weight_hint), fx.Int32)
            load_byte = fx.make_copy_atom(fx.rocdl.BufferCopy8b(scale_hint), fx.Uint8)
        multiplier = _load_multiplier(factor)
        for j in fx.range_constexpr(columns // lanes):
            offset = j * lanes + lane % lanes
            column = col % 64 + offset
            total = fx.Float32(0.0)
            for part in fx.range_constexpr(lanes):
                if fx.const_expr(consecutive):
                    # Four consecutive K16 groups occupy one packed K64 panel.
                    source = lane // lanes * lanes + part
                else:
                    source = lane // lanes + part * groups
                if fx.const_expr(single):
                    first, second, byte = pair[0], pair[1], raw
                elif fx.const_expr(panel):
                    slot = j * 4 + part
                    first, second = all_words[2 * slot], all_words[2 * slot + 1]
                    byte = all_scales[slot]
                else:
                    group = wave * 32 + source
                    if fx.const_expr(k % (width * 32)):
                        # Padded activations are zero. Redirect their weight loads.
                        group = (group < k // width).select(group, fx.Int32(0))
                    base = (
                        ((col // 64) * (k // 64) + group // 4) * 256
                        + column * 4
                        + group % 4
                    )
                    if fx.const_expr(stream_dot):
                        src = fx.make_view(wptr + base * 2, fx.make_layout(2, 1))
                        words = fx.make_fragment_like(src)
                        fx.copy(load_pair, src, words)
                        first, second = words[0], words[1]
                        src = fx.make_view(sptr + base, fx.make_layout(1, 1))
                        raw_scale = fx.make_fragment_like(src)
                        fx.copy(load_byte, src, raw_scale)
                        byte = raw_scale[0]
                    else:
                        first, second = weights[base * 2], weights[base * 2 + 1]
                        byte = scales[base]
                lo, hi = _lookup(fx.Uint32(first))
                lo2, hi2 = _lookup(fx.Uint32(second))
                block_scale = _scale_value(fx.Int32(byte) & 255)
                p = fx.Float32(0.0)
                for i, word in enumerate((lo, hi, lo2, hi2)):
                    value = packed[i]
                    if fx.const_expr(lanes > 1):
                        value = fx.Uint32(fx.gpu.shuffle_idx(value, source, 32))
                    p = _dot4(value, word, p)
                total = total + p * block_scale
            for step in fx.range_constexpr(groups.bit_length() - 1):
                total = total + fx.Float32(fx.gpu.shuffle_xor(total, lanes << step, 32))
            if lane < lanes:
                partials[offset, wave] = total
        fx.barrier(address_spaces=lds, scope=gpu.BarrierScope.Workgroup)
        if t < columns:
            result = fx.Float32(0.0)
            for i in fx.range_constexpr(waves):
                result += partials[t, i]
            out[row * n + col + t] = (result * multiplier * scale).to(fx.BFloat16)


def _word_buffer(tensor, count):
    buf = fx.rocdl.make_buffer_tensor(tensor, max_size=False)
    return fx.make_view(fx.get_iter(buf), fx.make_layout((1, count), (1, 1)))


def _load_word(view, index, cache):
    word = fx.make_rmem_tensor(1, fx.Int32)
    load = fx.make_copy_atom(fx.rocdl.BufferCopy32b(cache), fx.Int32)
    fx.copy(load, fx.slice(view, (None, index)), word)
    return fx.Int32(word[0])


@flyc.kernel
def _short_wmma(
    a: fx.Tensor,
    out: fx.Tensor,
    weights,
    scales,
    factor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    width: fx.Constexpr,
    rows: fx.Constexpr,
    waves: fx.Constexpr,
    columns: fx.Constexpr,
    paired: fx.Constexpr,
):
    # A 96-column block reuses the packed input and LDS across three passes.
    band = 32 if columns == 96 else columns
    tiles = band // 16
    packed_scales = k != 2048 or columns >= 32
    groups = width // 8
    stride = 16 // rows
    ba_tile = n == 96 and columns == 16
    short_ba = ba_tile and rows == 8
    spread = short_ba or (rows == 8 and columns == 32 and (k != 7168 or n <= 640))
    slots = rows // 2 if spread else min(rows, 8)
    t = fx.thread_idx.x
    wave, lane = t // 32, t % 32
    pos, half = lane % 16, lane // 16
    m = fx.get_scalar(a.shape[0])
    # Narrow projections may have multiple row blocks.
    first_row = fx.block_idx.y * rows if n < 256 else 0
    if fx.const_expr(n < 256):
        remaining = m - first_row
        m = (remaining < rows).select(remaining, fx.Int32(rows))
    first_col = fx.block_idx.x * columns
    shared = fx.SharedAllocator()
    lds = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    compact = short_ba or (rows == 16 and waves == 28) or (spread and width == 112)
    peak_type = fx.BFloat16 if compact else fx.Float32
    peaks = (
        shared.allocate(fx.Array[peak_type, waves * rows, 16])
        .peek()
        .view(fx.make_layout(waves * rows, 1))
    )
    tokens = (
        shared.allocate(fx.Array[fx.Float32, 16, 16]).peek().view(fx.make_layout(16, 1))
    )
    # The BA tile packs four partial rows per half-wave into LDS.
    partial_rows = rows if short_ba else 16
    partials = (
        shared.allocate(fx.Array[fx.Float32, waves * partial_rows * band, 16])
        .peek()
        .view(
            fx.make_layout((waves, partial_rows, band), (partial_rows * band, band, 1))
        )
    )

    # Map eight rows to WMMA rows 0-3 and 8-11. Each half-wave now
    # accumulates four slots and the lanes four apart exchange K16 groups.
    if fx.const_expr(spread):
        row = pos % 4 + pos // 8 * 4
        first_group = pos % 8 // 4
        leader = (t < 16) & (pos % 8 < 4)
    else:
        row = pos % rows
        first_group = pos // rows
        leader = t < rows
    x = fx.make_rmem_tensor(width, fx.BFloat16)
    x.fill(0)
    if row < m:
        first = wave * groups * stride + first_group
        if fx.const_expr(ba_tile and rows == 16):
            src_iter = fx.get_iter(fx.rocdl.make_buffer_tensor(a, max_size=False))
            load_op = fx.rocdl.BufferCopy128b(6)
        else:
            src_iter = fx.get_iter(a)
            load_op = fx.UniversalCopy(128)
        start = src_iter + (row + first_row) * k + first * 16 + half * 8
        load = fx.make_copy_atom(load_op, fx.BFloat16)
        for part in fx.range_constexpr(groups):
            src = fx.make_view(start + part * 16 * stride, fx.make_layout(8, 1))
            values = fx.make_fragment_like(src)
            fx.copy(load, src, values)
            for i in fx.range_constexpr(8):
                x[part * 8 + i] = values[i]
    # Retain the 48-column panels in cache for reuse across row tiles.
    cache = 0 if columns == 48 else 6
    # These narrow grids read each K64 panel in just one row tile.
    short = (k == 8192 and rows == 4 and n >= 1024) or (k == 2048 and rows == 8)
    if fx.const_expr(short):
        cache = 1
    if fx.const_expr(k == 7168 and columns == 32 and n <= 1024):
        cache = 5
    buffer_words = (
        short
        or ba_tile
        or (n >= 4096 and 3072 <= k <= 6144)
        or (columns in (32, 48) and k in (5120, 7168))
    )
    # Stream BA weights and full batches of 32 groups. Preserve the scale hint.
    stream_weights = short_ba or (
        3840 <= k <= 6144
        and n % 1024 == 0
        and 12 * 1024**2 <= n * k // 2 < 18 * 1024**2
    )
    if fx.const_expr(buffer_words):
        weight_cache = 1 if stream_weights else cache
        padded_n = (n + 63) // 64 * 64
        weight_view = _word_buffer(weights, padded_n * k // 8)
        scale_view = _word_buffer(scales, padded_n * k // 64)

    def load_scales(col):
        # Each K64 panel stores four adjacent FP8 scales per column.
        panels = groups * stride // 4
        scale_words = fx.make_rmem_tensor(panels * tiles, fx.Int32)
        for p in fx.range_constexpr(panels):
            # Aligned tiles share one scale-panel address per K64.
            panel = (col // 64) * (k // 64) + wave * panels + p
            for j in fx.range_constexpr(tiles):
                if fx.const_expr(columns == 48):
                    column = col + j * 16
                    tile_panel = (column // 64) * (k // 64) + wave * panels + p
                    idx = tile_panel * 64 + column % 64 + pos
                else:
                    idx = panel * 64 + col % 64 + pos + j * 16
                if fx.const_expr(buffer_words):
                    scale_words[p * tiles + j] = _load_word(scale_view, idx, cache)
                else:
                    scale_words[p * tiles + j] = scales[idx]
        return scale_words

    # Keep only one pass of scales live for a full 96-column block.
    if fx.const_expr(packed_scales and columns != 96):
        prefetched = load_scales(first_col)
    narrow = n <= 640
    # At K=4096 partially filled batches of 32 workgroups between
    # 5K and 8K columns can lose more than the packed reduction saves.
    packed_max = columns == 32 and (
        rows == 8
        or width == 256
        or (k == 3840 and n >= 6144)
        or (k == 4096 and n >= 4352 and (n <= 5120 or n >= 8192 or (-n) % 1024 <= 256))
        or (k in (5120, 6144) and n >= 1024)
    )
    scale = _row_scale(
        x,
        waves,
        peaks,
        lds,
        width,
        rows,
        8 if narrow else 1,
        rows == 2 or packed_max,
        spread,
        compact,
    )
    if leader:
        tokens[row] = scale
    packed = _pack(x, scale, width, narrow or (k == 8192 and width == 256))

    # One packed scale word covers four consecutive K16 groups.
    fence = (
        rows == 16
        and width == 128
        and (
            (k == 2048 and columns == 64)
            or (k == 4096 and 3840 <= n <= 8192)
            or (k == 6144 and 4096 <= n <= 5120)
        )
    )
    for step in fx.range_constexpr(columns // band):
        col = first_col + step * band
        # All waves must finish reading the previous partials before reuse.
        if fx.const_expr(step > 0):
            fx.barrier(address_spaces=lds, scope=gpu.BarrierScope.Workgroup)
        if fx.const_expr(packed_scales):
            scale_words = load_scales(col) if columns == 96 else prefetched
        atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.Float8E4M3FN, fx.Float32))
        mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 1, 0)))
        coordinates = fx.make_view(
            fx.make_int_tuple((0, 0)), fx.make_identity_layout((16, 16))
        )
        coords = mma.thr_slice(lane).partition_C(coordinates)
        left = fx.make_rmem_tensor((8, 1, 1), fx.Float8E4M3FN)
        right = fx.make_fragment_like(left)
        pair = fx.make_rmem_tensor(2, fx.Uint32)
        total = fx.make_rmem_tensor(slots * tiles, fx.Float32)
        total.fill(0)
        for part in fx.range_constexpr(groups * stride):
            group = wave * groups * stride + part
            index = (
                ((col // 64) * (k // 64) + group // 4) * 256
                + (col % 64 + pos) * 4
                + group % 4
            )
            for i in fx.range_constexpr(2):
                value = fx.Uint32(packed[part // stride * 2 + i])
                if fx.const_expr(part % stride):
                    value = fx.Uint32(
                        fx.gpu.shuffle_xor(value, (part % stride) * slots, 32)
                    )
                pair[i] = value
            left.store(pair.load().bitcast(fx.Float8E4M3FN))
            for j in fx.range_constexpr(tiles):
                if fx.const_expr(columns == 48):
                    # A 48-column block can span two repacked N64 panels.
                    column = col + j * 16
                    panel = column // 64 * (k // 64) + group // 4
                    idx = (panel * 256 + (column % 64 + pos) * 4 + group % 4) * 2 + half
                else:
                    idx = (index + j * 64) * 2 + half
                if fx.const_expr(buffer_words):
                    word = fx.Uint32(_load_word(weight_view, idx, weight_cache))
                else:
                    word = fx.Uint32(weights[idx])
                right.store(_decode_word(word).load())
                if fx.const_expr(packed_scales):
                    scale_word = fx.Int32(scale_words[part // 4 * tiles + j])
                    byte = (scale_word >> (8 * (part % 4))) & 255
                else:
                    byte = fx.Int32(scales[index]) & 255
                block_scale = _scale_value(byte)
                piece = fx.make_rmem_tensor((8, 1, 1), fx.Float32)
                piece.fill(0)
                fx.gemm(atom, piece, left, right, piece)
                for i in fx.range_constexpr(slots):
                    idx = slots * j + i
                    total[idx] = fx.Float32(total[idx]) + piece[i] * block_scale
            if fx.const_expr(fence and part % 4 == 3):
                fx.rocdl.sched_barrier(0)

        if fx.const_expr(paired):
            # Store columns j and j+16 side by side, in WMMA fragment order.
            for i in fx.range_constexpr(8):
                dest = fx.make_view(
                    fx.get_iter(partials) + (((wave * 8 + i) * 32 + lane) * 2),
                    fx.make_layout(2, 1),
                )
                pair = fx.make_rmem_tensor(2, fx.Float32)
                pair[0] = total[i]
                pair[1] = total[8 + i]
                dest.store(pair.load())
            fx.barrier(address_spaces=lds, scope=gpu.BarrierScope.Workgroup)
            # Wave i reduces slot i of every wave. Each half covers one row.
            if wave < 8:
                result = fx.make_rmem_tensor(2, fx.Float32)
                result.fill(0)
                for w in fx.range_constexpr(waves):
                    src = fx.make_view(
                        fx.get_iter(partials) + ((w * 256 + t) * 2),
                        fx.make_layout(2, 1),
                    )
                    pair = fx.make_rmem_tensor(2, fx.Float32)
                    pair.store(src.load())
                    for j in fx.range_constexpr(2):
                        result[j] = fx.Float32(result[j]) + fx.Float32(pair[j])
                for j in fx.range_constexpr(2):
                    row = half * 8 + wave
                    output_col = pos + j * 16
                    if row < m:
                        value = (
                            fx.Float32(result[j])
                            * _load_multiplier(factor)
                            * fx.Float32(tokens[row])
                        )
                        out[(first_row + row) * n + col + output_col] = value.to(
                            fx.BFloat16
                        )
        else:
            for j in fx.range_constexpr(tiles):
                for i in fx.range_constexpr(slots):
                    target = half * slots + i if spread else fx.get_scalar(coords[i][0])
                    partials[wave, target, pos + 16 * j] = total[slots * j + i]
            fx.barrier(address_spaces=lds, scope=gpu.BarrierScope.Workgroup)
            # A pass can end partway through a row with 48 columns.
            threads = waves * 32
            for part in fx.range_constexpr((rows * band + threads - 1) // threads):
                index = t + part * threads
                row = index // band
                output_col = index % band
                if row < m:
                    result = fx.Float32(0.0)
                    for w in fx.range_constexpr(waves):
                        result += partials[w, row, output_col]
                    result = result * _load_multiplier(factor) * fx.Float32(tokens[row])
                    out[(first_row + row) * n + col + output_col] = result.to(
                        fx.BFloat16
                    )


@flyc.jit
def _launch(
    a: fx.Tensor,
    out: fx.Tensor,
    token_scales,
    counters,
    weights,
    scales,
    factor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    width: fx.Constexpr,
    columns: fx.Constexpr,
    stream_input: fx.Constexpr,
    clear_counters: fx.Constexpr,
    prefetch: fx.Constexpr,
    paired: fx.Constexpr,
    small_rows: fx.Constexpr,
    stream: fx.Stream,
):
    if fx.const_expr(columns >= 16 and width > 16):
        rows = small_rows or (
            16
            if k == 2048 or columns in (32, 48, 96) or (n == 96 and width == 160)
            else 8
        )
        waves = k // (width * (32 // rows))
        blocks_m = (
            fx.get_scalar(fx.ceil_div(fx.get_scalar(a.shape[0]), rows))
            if n < 256
            else 1
        )
        _short_wmma(
            a, out, weights, scales, factor, n, k, width, rows, waves, columns, paired
        ).launch(
            grid=(n // columns, blocks_m, 1), block=(waves * 32, 1, 1), stream=stream
        )
    else:
        _activation(
            a,
            out,
            token_scales,
            counters,
            weights,
            scales,
            factor,
            n,
            k,
            width,
            columns,
            stream_input,
            clear_counters,
            prefetch,
        ).launch(
            grid=(fx.get_scalar(a.shape[0]), n // columns if columns else 1, 1),
            block=((k // width + 31) // 32 * 32, 1, 1),
            stream=stream,
        )


_compiled: dict[
    tuple[torch.device, int, int, int, int, bool, bool, bool, bool, int],
    Callable[..., None],
] = {}


def quantize_or_dot(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    factor: torch.Tensor,
    out: torch.Tensor,
    width: int,
    columns: int,
    counters: torch.Tensor | None = None,
    *,
    workspace: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Write a fused projection directly or return packed inputs for WMMA."""
    m, k = x.shape
    n = out.shape[1] if columns else 0
    stream_input = not columns and stream_activation(
        m, out.shape[1], k, chunk=workspace is not None
    )
    if columns:
        packed_scales = width > 16 and (k != 2048 or columns >= 32)
        args = (
            x,
            out.flatten(),
            None,
            None,
            weight.view(torch.int32).flatten(),
            scales.view(torch.int32 if packed_scales else torch.uint8).flatten(),
            factor,
        )
        result = None
    else:
        if workspace is None:
            a = torch.empty_like(x, dtype=torch.float8_e4m3fn)
            tokens = torch.empty(m, device=x.device, dtype=torch.float32)
        else:
            a, tokens = workspace
        args = (x, a.view(torch.int32).flatten(), tokens, counters, None, None, None)
        result = a, tokens
    stream = fx.Stream(torch.cuda.current_stream(x.device))
    params = (
        n,
        k,
        width,
        columns,
        stream_input,
        counters is not None,
        width == 16 and prefetch_dot(m, n, k, columns),
        pair_partials(m, columns),
        small_wmma_rows(m, n, k),
    )
    key = (x.device, *params)
    compiled = _compiled.get(key)
    if compiled is None:
        tensors = [
            fx.Empty()
            if v is None
            else flyc.from_torch_tensor(v, use_32bit_stride=True).mark_shape_dynamic(0)
            for v in args
        ]
        _compiled[key] = flyc.compile(_launch, *tensors, *params, stream)
    else:
        compiled(*args, *params, stream)
    return result


@flyc.kernel
def _project_and_convert(
    a: fx.Tensor,
    weights: fx.Tensor,
    scales: fx.Tensor,
    factor: fx.Tensor,
    tokens: fx.Tensor,
    out: fx.Tensor,
    x: fx.Tensor,
    packed_out: fx.Tensor,
    next_tokens: fx.Tensor,
    params: fx.Constexpr,
):
    # Queue the projection tiles first. The remaining groups prepare
    # disjoint rows for the next launch.
    shared = fx.SharedAllocator()

    tile = NvFp4GemmConfig(*params)
    threads = tile.group_threads

    def project(index):
        _wmma_tile(
            a,
            weights,
            scales,
            factor,
            tokens,
            out,
            fx.Empty(),
            fx.Empty(),
            576,
            7168,
            params,
            index,
            shared,
        )

    def convert(row):
        # Short grids traverse a column at a time with K4 copies.
        # Otherwise use K8 copies and finish any remaining K4 vector.
        width = 7168 // threads
        short = threads == 256 and tile.traversal_group_m > 1
        vectors = 0 if short else width // 8
        singles = width // 4 - vectors * 2
        waves = threads // 32
        lane = fx.thread_idx.x
        lds = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
        scratch = (
            shared.allocate(fx.Array[fx.Float32, waves, 16])
            .peek()
            .view(fx.make_layout(waves, 1))
        )
        values = fx.make_rmem_tensor(width, fx.BFloat16)
        src = fx.get_iter(fx.rocdl.make_buffer_tensor(x, max_size=False))
        load = fx.make_copy_atom(fx.rocdl.BufferCopy128b(3), fx.BFloat16)
        for j in fx.range_constexpr(vectors):
            offset = row * 7168 + (lane + j * threads) * 8
            vec = fx.make_view(src + offset, fx.make_layout(8, 1))
            part = fx.make_fragment_like(vec)
            fx.copy(load, vec, part)
            for i in fx.range_constexpr(8):
                values[j * 8 + i] = part[i]
        for j in fx.range_constexpr(singles):
            offset = row * 7168 + ((vectors * 2 + j) * threads + lane) * 4
            vec = fx.make_view(src + offset, fx.make_layout(4, 1))
            part = fx.make_fragment_like(vec)
            small = fx.make_copy_atom(fx.rocdl.BufferCopy64b(3), fx.BFloat16)
            fx.copy(small, vec, part)
            for i in fx.range_constexpr(4):
                values[vectors * 8 + j * 4 + i] = part[i]
        scale = _row_scale(values, waves, scratch, lds, width, 1, 1, False, False)
        packed = _pack(values, scale, width)
        for j in fx.range_constexpr(vectors):
            offset = row * (7168 // 4) + (lane + j * threads) * 2
            dst = fx.make_view(fx.get_iter(packed_out) + offset, fx.make_layout(2, 1))
            pair = fx.make_rmem_tensor(2, fx.Int32)
            pair[0] = fx.Int32(packed[j * 2])
            pair[1] = fx.Int32(packed[j * 2 + 1])
            dst.store(pair.load())
        for j in fx.range_constexpr(singles):
            offset = row * (7168 // 4) + (vectors * 2 + j) * threads + lane
            packed_out[offset] = fx.Int32(packed[vectors * 2 + j])
        token_dst = next_tokens
        if lane == 0:
            token_dst[row] = scale

    index = fx.block_idx.x
    tiles = fx.get_scalar(a.shape[0]) // tile.group_tile_m * 9
    if index < tiles:
        project(index)
    else:
        convert(index - tiles)


@flyc.jit
def _launch_overlap(
    a: fx.Tensor,
    weights: fx.Tensor,
    scales: fx.Tensor,
    factor: fx.Tensor,
    tokens: fx.Tensor,
    out: fx.Tensor,
    x: fx.Tensor,
    packed: fx.Tensor,
    next_tokens: fx.Tensor,
    params: fx.Constexpr,
    stream: fx.Stream,
):
    tile = NvFp4GemmConfig(*params)
    blocks = fx.get_scalar(a.shape[0]) // tile.group_tile_m * 9 + fx.get_scalar(
        x.shape[0]
    )
    _project_and_convert(
        a, weights, scales, factor, tokens, out, x, packed, next_tokens, params
    ).launch(grid=(blocks, 1, 1), block=(tile.group_threads, 1, 1), stream=stream)


_overlap_cache: dict[tuple[torch.device, NvFp4GemmConfig], Callable[..., None]] = {}


def overlap_prefill(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    factor: torch.Tensor,
    out: torch.Tensor,
    config: NvFp4GemmConfig,
    rows: tuple[int, ...],
) -> None:
    """Project each prepared chunk while converting the next chunk."""
    mixed = overlap_tile(x.shape[0]) or config
    assert sum(rows) == x.shape[0]
    assert all(r % mixed.group_tile_m == 0 for r in rows[:-1])
    first = rows[0]
    # Only adjacent chunks are live. Reuse each buffer two launches later.
    buffers = [
        (
            x.new_empty((max(chunk_sizes), x.shape[1]), dtype=torch.float8_e4m3fn),
            x.new_empty(max(chunk_sizes), dtype=torch.float32),
        )
        for chunk_sizes in (rows[::2], rows[1::2])
    ]
    a, tokens = buffers[0]
    a, tokens = a[:first], tokens[:first]
    quantize_or_dot(
        x[:first], weight, scales, factor, out[:first], 16, 0, workspace=(a, tokens)
    )
    params = _tile_params(mixed)
    stream = fx.Stream(torch.cuda.current_stream(x.device))
    key = (x.device, mixed)
    compiled = _overlap_cache.get(key)
    start = 0
    for i, size in enumerate(rows[1:], 1):
        end = start + rows[i - 1]
        packed, next_tokens = buffers[i % 2]
        packed = packed[:size]
        next_tokens = next_tokens[:size]
        args = (
            a,
            weight,
            scales,
            factor,
            tokens,
            out[start:end],
            x[end : end + size],
            packed.view(torch.int32).flatten(),
            next_tokens,
        )
        if compiled is None:
            assert mixed.group_tile_n == 64 and mixed.group_threads in (128, 256)
            assert mixed.wave_groups_m == mixed.wave_groups_n == 1
            assert mixed.workgroup_split_k == mixed.split_k == 1
            tensors = [
                flyc.from_torch_tensor(v, use_32bit_stride=True).mark_shape_dynamic(0)
                for v in args
            ]
            compiled = flyc.compile(_launch_overlap, *tensors, params, stream)
            _overlap_cache[key] = compiled
        else:
            compiled(*args, params, stream)
        a, tokens = packed, next_tokens
        start = end
    packed_wmma(a, weight, scales, factor, tokens, out[start:], config)
