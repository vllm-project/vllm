# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm

from .config import GROUP_K, PALETTE_WORDS, SCALE_CODES, WAVE


def _expert_rows(packed, scales, expert):
    # Widen before applying the expert stride, before any buffer descriptor
    # is built. Offsets within the resulting matrices still fit in int32.
    index64 = expert.to(fx.Int64)
    weights = fx.slice(packed, (index64, None, None))
    factors = fx.slice(scales, (index64, None, None))
    return weights, factors


def _silu(gate):
    # vLLM's pointwise activation rounds SiLU before multiplying by up.
    value = gate / (1.0 + fx.exp2(gate * -1.4426950408889634))
    return value.to(fx.BFloat16).to(fx.Float32)


def _output_coordinates(rows, columns, threads):
    coordinates = fx.make_view(
        fx.make_int_tuple((0, 0)), fx.make_identity_layout((rows, columns))
    )
    coordinate_tiles = fx.flat_divide(coordinates, (1, threads))
    block_coordinates = fx.slice(
        coordinate_tiles, (0, None, fx.block_idx.y, fx.block_idx.x)
    )
    coordinate = block_coordinates[fx.thread_idx.x]
    return fx.get_scalar(coordinate[0]), fx.get_scalar(coordinate[1])


def _decode_e4m3_scale(b_scale_byte):
    """Decode E4M3FN scale bits into FP32, including subnormals and NaN."""
    magnitude = (b_scale_byte & 127).to(fx.Uint32)
    normal_bits = fx.Uint32(0x3C000000) + (magnitude << 20)
    subnormal = (magnitude & 7).to(fx.Float32) * (2.0**-9)
    bits = (magnitude < 8).select(subnormal.bitcast(fx.Uint32), normal_bits)
    sign = (b_scale_byte.to(fx.Uint32) & 128) << 24
    bits = (magnitude == 127).select(fx.Uint32(0x7FC00000), bits | sign)
    return bits.bitcast(fx.Float32)


def _permute(hi, lo, selector):
    return fx.Uint32(
        fx.rocdl.perm_b32(fx.Uint32(hi), fx.Uint32(lo), fx.Uint32(selector))
    )


def _decode_word(word, palette):
    # Interleave the two nibble streams into selectors for four adjacent K.
    decoded = fx.make_rmem_tensor(4, fx.Uint32)
    for half in fx.range_constexpr(2):
        codes = _permute(word >> 4, word, 0x05010400 + half * 0x02020202)
        indices = codes & 0x07070707
        low = _permute(palette[1], palette[0], indices)
        signs = (codes << 4) & 0x80808080
        high = _permute(palette[3], palette[2], indices) ^ signs
        decoded[2 * half] = _permute(high, low, 0x05010400)
        decoded[2 * half + 1] = _permute(high, low, 0x07030602)
    return decoded.load().bitcast(fx.BFloat16)


def _dot_bf16_pair(left, right, acc):
    pair_type = ir.VectorType.get([2], fx.BFloat16.ir_type)
    left = llvm.bitcast(pair_type, fx.Uint32(left).ir_value())
    right = llvm.bitcast(pair_type, fx.Uint32(right).ir_value())
    return fx.Float32(
        fx.rocdl.fdot2_f32_bf16_(fx.Float32.ir_type, left, right, acc.ir_value())
    )


def _write_palette(table, row, key, scale, factor):
    level = scale * factor
    values = fx.make_rmem_tensor(8, fx.BFloat16)
    levels = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    for i in fx.range_constexpr(8):
        values[i] = (level * levels[i]).to(fx.BFloat16)
    pairs = values.load().bitcast(fx.Uint32)
    registers = fx.make_rmem_tensor(4, fx.Int32)
    for j in fx.range_constexpr(2):
        low = _permute(pairs[2 * j + 1], pairs[2 * j], 0x06040200)
        high = _permute(pairs[2 * j + 1], pairs[2 * j], 0x07050301)
        registers[j] = low.bitcast(fx.Int32)
        registers[j + 2] = high.bitcast(fx.Int32)
    rows = fx.flat_divide(table, (1, 1, 4))
    dest = fx.slice(rows, (0, 0, None, row, key, 0))
    fx.copy(fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32), registers, dest)


@flyc.kernel
def _palette_impl(
    g1: fx.Tensor,
    g2: fx.Tensor,
    table: fx.Tensor,
    routing: fx.Tensor,
    E: fx.Constexpr,
    BANKS: fx.Constexpr,
    USE_COUNTS: fx.Constexpr,
):
    # Short direct batches own one bank per route, including duplicate IDs.
    bank = fx.block_idx.x % BANKS
    expert = routing[bank] if BANKS < E else bank
    valid = (expert >= 0) & (expert < E)
    if fx.const_expr(USE_COUNTS):
        valid = routing[bank] > 0
    if valid:
        key = fx.thread_idx.x
        factor = (fx.block_idx.x < BANKS).select(g1[expert], g2[expert])
        _write_palette(table, fx.block_idx.x, key, _decode_e4m3_scale(key), factor)


@flyc.jit
def _launch_palette_impl(
    g1: fx.Tensor,
    g2: fx.Tensor,
    table: fx.Tensor,
    routing: fx.Tensor,
    E: fx.Constexpr,
    BANKS: fx.Constexpr,
    USE_COUNTS: fx.Constexpr,
    stream: fx.Stream,
):
    _palette_impl(g1, g2, table, routing, E, BANKS, USE_COUNTS).launch(
        grid=(2 * BANKS, 1, 1), block=(SCALE_CODES, 1, 1), stream=stream
    )


def _lookup_palette(rows, load, bank, code):
    key = fx.Int32(code) & 255
    source = fx.slice(rows, (0, 0, None, bank, key, 0))
    entry = fx.make_rmem_tensor(PALETTE_WORDS, fx.Int32)
    fx.copy(load, source, entry)
    return entry.load().bitcast(fx.Uint32)


def _dot_layout(k, pair):
    # A power-of-two lane group must partition the complete K windows.
    steps = 4 if k % (4 * GROUP_K) == 0 else 1
    chunks = k // (GROUP_K * steps)
    return steps, min(WAVE if pair else 8, chunks & -chunks)


def _dot_loads(a, STEPS, ALIGNED):
    # K group j spans 16 activations, eight checkpoint bytes and one scale.
    # A single lane per column can give the entire wave a common address.
    # Offset BF16 rows still need a 16-bit load at the exact byte address.
    source_a = a if ALIGNED else fx.rocdl.make_buffer_tensor(a, max_size=False)
    a_groups = fx.flat_divide(source_a, (1, GROUP_K))
    load_a = fx.make_copy_atom(
        fx.UniversalCopy128b() if ALIGNED else fx.rocdl.BufferCopy16b(0), fx.BFloat16
    )
    load_w = fx.make_copy_atom(
        (fx.UniversalCopy128b() if STEPS > 1 else fx.UniversalCopy64b())
        if ALIGNED
        else fx.UniversalCopy8b(),
        fx.Uint8,
    )
    load_s = fx.make_copy_atom(
        fx.UniversalCopy32b() if ALIGNED and STEPS > 1 else fx.UniversalCopy8b(),
        fx.Uint8,
    )
    return a_groups, load_a, load_w, load_s


def _read_group(groups, scales_view, col, block, load_w, load_s, octets, codes):
    coord = (0, None, col, block)
    fx.copy(load_w, fx.slice(groups, coord), octets)
    fx.copy(load_s, fx.slice(scales_view, coord), codes)


def _gather_group(a_groups, row, stage, load_a, aligned):
    gathered = fx.make_rmem_tensor(GROUP_K, fx.BFloat16)
    src = fx.slice(a_groups, (0, None, row, stage))
    if aligned:
        fx.copy(load_a, src, gathered)
    else:
        for j in fx.range_constexpr(GROUP_K):
            fx.copy(
                load_a,
                fx.slice(fx.flat_divide(src, (1,)), (None, j)),
                fx.slice(fx.flat_divide(gathered, (1,)), (None, j)),
            )
    return gathered.load().bitcast(fx.Uint32)


def _combine(result, row, lanes):
    value = result[2 * row] + result[2 * row + 1]
    for i in fx.range_constexpr(lanes.bit_length() - 1):
        value = value + fx.Float32(fx.shuffle_xor(value, 1 << i, WAVE))
    return value
