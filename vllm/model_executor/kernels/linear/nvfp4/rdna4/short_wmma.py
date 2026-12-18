# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""BF16 activation quantization fused with short FP8 WMMA tiles."""

from collections.abc import Callable

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu

from .activation_quant import _pack, _row_scale
from .types import NvFp4ShortWmmaConfig
from .wmma import _decode_word, _load_multiplier, _scale_value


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
def _launch_short_wmma(
    a: fx.Tensor,
    out: fx.Tensor,
    weights,
    scales,
    factor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    width: fx.Constexpr,
    columns: fx.Constexpr,
    paired: fx.Constexpr,
    small_rows: fx.Constexpr,
    stream: fx.Stream,
):
    rows = small_rows or (
        16 if k == 2048 or columns in (32, 48, 96) or (n == 96 and width == 160) else 8
    )
    waves = k // (width * (32 // rows))
    blocks_m = (
        fx.get_scalar(fx.ceil_div(fx.get_scalar(a.shape[0]), rows)) if n < 256 else 1
    )
    _short_wmma(
        a, out, weights, scales, factor, n, k, width, rows, waves, columns, paired
    ).launch(grid=(n // columns, blocks_m, 1), block=(waves * 32, 1, 1), stream=stream)


_compiled_short_wmmas: dict[
    tuple[torch.device, int, int, NvFp4ShortWmmaConfig], Callable[..., None]
] = {}


def short_wmma(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    factor: torch.Tensor,
    out: torch.Tensor,
    config: NvFp4ShortWmmaConfig,
) -> None:
    n, k = out.shape[1], x.shape[1]
    args = (
        x,
        out.flatten(),
        weight.view(torch.int32).flatten(),
        scales.view(
            torch.int32 if k != 2048 or config.columns >= 32 else torch.uint8
        ).flatten(),
        factor,
    )
    stream = fx.Stream(torch.cuda.current_stream(x.device))
    key = (x.device, n, k, config)
    compiled = _compiled_short_wmmas.get(key)
    if compiled is not None:
        compiled(*args, n, k, *config, stream)
        return

    tensors = [
        flyc.from_torch_tensor(v, use_32bit_stride=True).mark_shape_dynamic(0)
        for v in args
    ]
    _compiled_short_wmmas[key] = flyc.compile(
        _launch_short_wmma, *tensors, n, k, *config, stream
    )
