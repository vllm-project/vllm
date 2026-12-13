# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fused NVFP4 decode and BF16 pair dots for small row tiles on RDNA 3."""

from collections.abc import Callable

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm

from .config import NvFp4GemmConfig

_compiled_dots: dict[
    tuple[torch.device, int, int, int, int, NvFp4GemmConfig], Callable[..., None]
] = {}


def _dot_bf16_pair(left, right, acc):
    pair_type = ir.VectorType.get([2], fx.BFloat16.ir_type)
    left = llvm.bitcast(pair_type, fx.Uint32(left).ir_value())
    right = llvm.bitcast(pair_type, fx.Uint32(right).ir_value())
    return fx.Float32(
        fx.rocdl.fdot2_f32_bf16_(fx.Float32.ir_type, left, right, acc.ir_value())
    )


def _permute_bytes(hi, lo, selector):
    return fx.Uint32(
        fx.rocdl.perm_b32(fx.Uint32(hi), fx.Uint32(lo), fx.Uint32(selector))
    )


def _decode_word(word, lo0, lo1, hi0, hi1):
    # Each packed word stores the first four K positions in its low nibbles.
    even = word & 0x07070707
    odd = (word >> 4) & 0x07070707
    even_lo = _permute_bytes(lo1, lo0, even)
    signs = fx.Uint32(0x80808080)
    even_hi = _permute_bytes(hi1, hi0, even) ^ ((word << 4) & signs)
    odd_lo = _permute_bytes(lo1, lo0, odd)
    odd_hi = _permute_bytes(hi1, hi0, odd) ^ (word & signs)
    return (
        _permute_bytes(even_hi, even_lo, 0x05010400),
        _permute_bytes(odd_hi, odd_lo, 0x05010400),
        _permute_bytes(even_hi, even_lo, 0x07030602),
        _permute_bytes(odd_hi, odd_lo, 0x07030602),
    )


@flyc.kernel
def _rdna3_nvfp4_dot(
    a: fx.Tensor,
    weights: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    out: fx.Tensor,
    m: fx.Constexpr,
    n: fx.Constexpr,
    k: fx.Constexpr,
    *,
    GROUP_TILE_M: fx.Constexpr,
    GROUP_TILE_N: fx.Constexpr,
    STAGE_K: fx.Constexpr,
    WAVES_PER_GROUP_N: fx.Constexpr,
    K_UNROLL: fx.Constexpr,
    RIGHT_CACHE_MODIFIER: fx.Constexpr,
    SCALE_CACHE_MODIFIER: fx.Constexpr,
    LEFT_CACHE_MODIFIER: fx.Constexpr,
    LANES_PER_COLUMN: fx.Constexpr,
):
    columns_per_wave = 32 // LANES_PER_COLUMN
    waves_n = min(WAVES_PER_GROUP_N, GROUP_TILE_N // columns_per_wave)
    waves_k = WAVES_PER_GROUP_N // waves_n
    rows_per_wave_m = min(m, GROUP_TILE_M)
    # Use buffer bounds when the cost of the row predicates repeats across
    # several four-row tiles. Shorter grids skip the inactive loads.
    use_row_bounds = GROUP_TILE_M == 4 and m > 4 * GROUP_TILE_M
    mask_m = not use_row_bounds and m % GROUP_TILE_M != 0 and m > GROUP_TILE_M

    lane = fx.thread_idx.x % 32
    wave = fx.thread_idx.x // 32
    wave_k = wave // waves_n
    wave_n = wave % waves_n
    lane_k = lane % LANES_PER_COLUMN
    lane_n = lane // LANES_PER_COLUMN
    columns_per_slot = columns_per_wave * waves_n
    column_slots = GROUP_TILE_N // columns_per_slot
    accumulator_slots = rows_per_wave_m * column_slots
    k_lanes = LANES_PER_COLUMN * waves_k
    groups_per_stage = STAGE_K // 16
    chunks_per_stage = groups_per_stage // k_lanes
    n_panels = fx.get_scalar(fx.ceil_div(n, 64))
    k_tiles = fx.get_scalar(fx.ceil_div(k, 64))
    k_groups = k // 16
    blocks_m = fx.get_scalar(fx.ceil_div(m, GROUP_TILE_M))
    blocks_n = fx.get_scalar(fx.ceil_div(n, GROUP_TILE_N))
    block_layout = fx.make_ordered_layout((blocks_m, blocks_n), (1, 0))
    block_coords = fx.idx2crd(fx.block_idx.x, block_layout)
    output_group_row = fx.get_scalar(block_coords[0])
    output_group_column = fx.get_scalar(block_coords[1])
    first_row = output_group_row * GROUP_TILE_M
    column_start = output_group_column * GROUP_TILE_N
    local_column = wave_n * columns_per_wave + lane_n
    first_column = column_start + local_column
    lane_group = wave_k * LANES_PER_COLUMN + lane_k

    # Bind each operand to its full logical view before selecting block tiles.
    a_buffer = fx.rocdl.make_buffer_tensor(a, max_size=False)
    weight_buffer = fx.rocdl.make_buffer_tensor(weights, max_size=False)
    scale_buffer = fx.rocdl.make_buffer_tensor(scales, max_size=False)
    palette_buffer = fx.rocdl.make_buffer_tensor(palette, max_size=False)
    out_buffer = fx.rocdl.make_buffer_tensor(out, max_size=False)
    a_global_view = fx.make_view(fx.get_iter(a_buffer), fx.make_layout((m, k), (k, 1)))
    c_global_view = fx.make_view(
        fx.get_iter(out_buffer), fx.make_layout((m, n), (n, 1))
    )
    palette_global_view = fx.make_view(
        fx.get_iter(palette_buffer), fx.make_layout((256, 4), (4, 1))
    )
    # Columns run within an N64 panel first, and scale groups within a K64 tile.
    packed_columns = (64, n_panels)
    packed_k_groups = (4, k_tiles)
    b_global_view = fx.make_view(
        fx.get_iter(weight_buffer),
        fx.make_layout(
            (packed_columns, packed_k_groups, 8),
            ((32, k_tiles * 2048), (8, 2048), 1),
        ),
    )
    scale_global_view = fx.make_view(
        fx.get_iter(scale_buffer),
        fx.make_layout(
            (packed_columns, packed_k_groups, 1),
            ((4, k_tiles * 256), (1, 256), 1),
        ),
    )

    # Expose one K16 group as the innermost axis for the activation copy.
    a_k16_view = fx.make_view(
        fx.get_iter(a_global_view),
        fx.make_layout((m, k_groups, 16), (k, 16, 1)),
    )
    a_global_tiles = fx.flat_divide(a_k16_view, (1, k_lanes, 16))
    b_global_tiles = fx.flat_divide(b_global_view, (GROUP_TILE_N, k_lanes, 8))
    scale_global_tiles = fx.flat_divide(scale_global_view, (GROUP_TILE_N, k_lanes, 1))
    palette_rows = fx.flat_divide(palette_global_view, (1, 4))
    c_global_tiles = fx.flat_divide(c_global_view, (GROUP_TILE_M, GROUP_TILE_N))
    c_group_view = fx.slice(
        c_global_tiles, (None, None, output_group_row, output_group_column)
    )
    c_scalar_tiles = fx.flat_divide(c_group_view, (1, 1))
    load_a = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b(LEFT_CACHE_MODIFIER), fx.BFloat16
    )
    load_weight = fx.make_copy_atom(
        fx.rocdl.BufferCopy64b(RIGHT_CACHE_MODIFIER), fx.Uint8
    )
    load_scale = fx.make_copy_atom(
        fx.rocdl.BufferCopy8b(SCALE_CACHE_MODIFIER), fx.Uint8
    )
    load_palette = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Int32)
    store_c = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)

    # A's K thread slice is shared by all lanes with the same K16 group.
    a_thread_layout = fx.make_ordered_layout((k_lanes, 1), (0, 1))
    a_value_layout = fx.make_ordered_layout((1, 8), (1, 0))
    a_tile, a_tv = fx.make_layout_tv(a_thread_layout, a_value_layout)
    a_thread_copy = fx.make_tiled_copy(load_a, a_tv, a_tile).get_slice(lane_group)
    a_model = fx.slice(a_global_tiles, (0, None, None, 0, 0, 0))
    a_registers = fx.make_fragment_like(a_thread_copy.partition_S(a_model))
    a_destination = a_thread_copy.retile(a_registers)

    # K16 groups come in fours inside each physical K64 tile of the repack.
    b_thread_layout = fx.make_ordered_layout((columns_per_slot, k_lanes, 1), (1, 0, 2))
    b_value_layout = fx.make_ordered_layout((1, 1, 8), (2, 1, 0))
    b_tile, b_tv = fx.make_layout_tv(b_thread_layout, b_value_layout)
    copy_lane = local_column * k_lanes + lane_group
    weight_thread_copy = fx.make_tiled_copy(load_weight, b_tv, b_tile).get_slice(
        copy_lane
    )
    s_value_layout = fx.make_ordered_layout((1, 1, 1), (2, 1, 0))
    s_tile, s_tv = fx.make_layout_tv(b_thread_layout, s_value_layout)
    scale_thread_copy = fx.make_tiled_copy(load_scale, s_tv, s_tile).get_slice(
        copy_lane
    )
    weight_model = fx.slice(b_global_tiles, (None, None, None, 0, 0, 0))
    scale_model = fx.slice(scale_global_tiles, (None, None, None, 0, 0, 0))
    weight_registers = fx.make_fragment_like(
        weight_thread_copy.partition_S(weight_model)
    )
    scale_registers = fx.make_fragment_like(scale_thread_copy.partition_S(scale_model))
    weight_destination = weight_thread_copy.retile(weight_registers)
    scale_destination = scale_thread_copy.retile(scale_registers)
    palette_registers = fx.make_rmem_tensor(4, fx.Int32)

    if fx.const_expr(waves_k > 1):
        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
    even_acc = fx.make_rmem_tensor(accumulator_slots, fx.Float32)
    odd_acc = fx.make_rmem_tensor(accumulator_slots, fx.Float32)
    activation = fx.make_rmem_tensor(rows_per_wave_m * 8, fx.Uint32)
    even_acc.fill(0)
    odd_acc.fill(0)

    def load_a_row(row, k_chunk):
        source = fx.slice(a_global_tiles, (0, None, None, first_row + row, k_chunk, 0))
        fx.copy(load_a, a_thread_copy.partition_S(source), a_destination)

    def pack_a_pairs(row):
        pairs = a_registers.load().bitcast(fx.Uint32)
        for word in fx.range_constexpr(2):
            # vLLM packs K=0..3 in the low nibbles and K=4..7 in the high nibbles.
            first = word * 4
            activation[row * 8 + first] = pairs[first]
            activation[row * 8 + first + 1] = pairs[first + 2]
            activation[row * 8 + first + 2] = pairs[first + 1]
            activation[row * 8 + first + 3] = pairs[first + 3]

    def load_a_register_rows(k_chunk):
        if fx.const_expr(mask_m):
            activation.fill(0)
        for row in fx.range_constexpr(rows_per_wave_m):
            if fx.const_expr(mask_m):
                if first_row + row < m:
                    load_a_row(row, k_chunk)
                    pack_a_pairs(row)
            else:
                load_a_row(row, k_chunk)
                pack_a_pairs(row)

    def load_packed_b(k_chunk):
        weight_source = fx.slice(
            b_global_tiles, (None, None, None, output_group_column, k_chunk, 0)
        )
        scale_source = fx.slice(
            scale_global_tiles, (None, None, None, output_group_column, k_chunk, 0)
        )
        fx.copy(
            load_weight,
            weight_thread_copy.partition_S(weight_source),
            weight_destination,
        )
        fx.copy(
            load_scale, scale_thread_copy.partition_S(scale_source), scale_destination
        )

    def load_scale_palette(scale_byte):
        scale = fx.Int32(scale_byte) & 255
        fx.copy(
            load_palette, fx.slice(palette_rows, (0, None, scale, 0)), palette_registers
        )
        return palette_registers.load().bitcast(fx.Uint32)

    def compute_chunk(first_k_group):
        k_chunk = first_k_group // k_lanes
        load_a_register_rows(k_chunk)
        load_packed_b(k_chunk)
        words = weight_registers.load().bitcast(fx.Uint32)
        scale_bytes = scale_registers.load()

        for slot in fx.range_constexpr(column_slots):
            values = load_scale_palette(scale_bytes[slot])
            for word in fx.range_constexpr(2):
                w0, w1, w2, w3 = _decode_word(
                    words[slot * 2 + word],
                    values[0],
                    values[1],
                    values[2],
                    values[3],
                )
                # Reuse the decoded weight pairs across all active rows.
                for row in fx.range_constexpr(rows_per_wave_m):
                    row_pair = row * 8 + word * 4
                    acc_index = row * column_slots + slot
                    even = _dot_bf16_pair(activation[row_pair], w0, even_acc[acc_index])
                    odd = _dot_bf16_pair(
                        activation[row_pair + 1], w1, odd_acc[acc_index]
                    )
                    even_acc[acc_index] = _dot_bf16_pair(
                        activation[row_pair + 2], w2, even
                    )
                    odd_acc[acc_index] = _dot_bf16_pair(
                        activation[row_pair + 3], w3, odd
                    )

    def compute_stage(first_group, chunk_count, mask_k):
        for slot in fx.range_constexpr(chunk_count):
            first_k_group = first_group + slot * k_lanes
            if fx.const_expr(mask_k):
                if first_k_group + lane_group < k_groups:
                    compute_chunk(first_k_group)
            else:
                compute_chunk(first_k_group)

    full_stages, tail_groups = divmod(k_groups, groups_per_stage)
    unrolled_groups, tail_stages = divmod(full_stages, K_UNROLL)
    for stage_group in range(unrolled_groups):
        for step in fx.range_constexpr(K_UNROLL):
            compute_stage(
                (stage_group * K_UNROLL + step) * groups_per_stage,
                chunks_per_stage,
                False,
            )
    for step in fx.range_constexpr(tail_stages):
        compute_stage(
            (unrolled_groups * K_UNROLL + step) * groups_per_stage,
            chunks_per_stage,
            False,
        )
    if fx.const_expr(tail_groups != 0):
        first_tail_group = full_stages * groups_per_stage
        tail_chunks = fx.get_scalar(fx.ceil_div(tail_groups, k_lanes))
        compute_stage(first_tail_group, tail_chunks, True)

    for row in fx.range_constexpr(rows_per_wave_m):
        for slot in fx.range_constexpr(column_slots):
            total = (
                even_acc[row * column_slots + slot] + odd_acc[row * column_slots + slot]
            )
            for step in fx.range_constexpr(LANES_PER_COLUMN.bit_length() - 1):
                total = total + fx.Float32(fx.gpu.shuffle_xor(total, 1 << step, 32))
            even_acc[row * column_slots + slot] = total

    def store_result(row, column_in_block, value):
        fragment = fx.make_rmem_tensor(1, fx.BFloat16)
        fragment[0] = value.to(fx.BFloat16)
        destination = fx.slice(c_scalar_tiles, (None, 0, row, column_in_block))
        fx.copy(store_c, fragment, destination)

    def store_output():
        for row in fx.range_constexpr(rows_per_wave_m):
            for slot in fx.range_constexpr(column_slots):
                column_offset = slot * columns_per_slot
                if fx.const_expr(use_row_bounds):
                    # C discards whole rows beyond M. N tails can alias
                    # the next row and still require a predicate.
                    valid = fx.Boolean(True)
                    if fx.const_expr(n % GROUP_TILE_N != 0):
                        valid = first_column + column_offset < n
                else:
                    valid = (first_row + row < m) & (first_column + column_offset < n)
                if valid:
                    store_result(
                        row,
                        local_column + column_offset,
                        even_acc[row * column_slots + slot],
                    )

    if fx.const_expr(waves_k == 1):
        if lane_k == 0:
            store_output()
    else:
        # One LDS exchange combines K partials from different waves.
        storage = shared.allocate(
            fx.Array[fx.Float32, waves_k * GROUP_TILE_M * GROUP_TILE_N, 16]
        ).peek()
        wave_partials = storage.view(
            fx.make_layout(
                (waves_k, GROUP_TILE_M, GROUP_TILE_N),
                (
                    GROUP_TILE_M * GROUP_TILE_N,
                    GROUP_TILE_N,
                    1,
                ),
            )
        )
        if lane_k == 0:
            for row in fx.range_constexpr(rows_per_wave_m):
                for slot in fx.range_constexpr(column_slots):
                    wave_partials[
                        wave_k,
                        row,
                        local_column + slot * columns_per_slot,
                    ] = even_acc[row * column_slots + slot]
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
        if (wave_k == 0) & (lane_k == 0):
            for row in fx.range_constexpr(rows_per_wave_m):
                for slot in fx.range_constexpr(column_slots):
                    total = fx.Float32(0)
                    for part in fx.range_constexpr(waves_k):
                        total += wave_partials[
                            part,
                            row,
                            local_column + slot * columns_per_slot,
                        ]
                    even_acc[row * column_slots + slot] = total
            store_output()


@flyc.jit
def _launch_nvfp4_dot(
    a: fx.Tensor,
    weights: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    out: fx.Tensor,
    m: fx.Constexpr,
    n: fx.Constexpr,
    k: fx.Constexpr,
    stream: fx.Stream,
    *,
    GROUP_TILE_M: fx.Constexpr,
    GROUP_TILE_N: fx.Constexpr,
    STAGE_K: fx.Constexpr,
    WAVES_PER_GROUP_N: fx.Constexpr,
    K_UNROLL: fx.Constexpr,
    RIGHT_CACHE_MODIFIER: fx.Constexpr,
    SCALE_CACHE_MODIFIER: fx.Constexpr,
    LEFT_CACHE_MODIFIER: fx.Constexpr,
    LANES_PER_COLUMN: fx.Constexpr,
):
    blocks_n = fx.get_scalar(fx.ceil_div(n, GROUP_TILE_N))
    blocks_m = fx.get_scalar(fx.ceil_div(m, GROUP_TILE_M))
    _rdna3_nvfp4_dot(
        a,
        weights,
        scales,
        palette,
        out,
        m,
        n,
        k,
        GROUP_TILE_M=GROUP_TILE_M,
        GROUP_TILE_N=GROUP_TILE_N,
        STAGE_K=STAGE_K,
        WAVES_PER_GROUP_N=WAVES_PER_GROUP_N,
        K_UNROLL=K_UNROLL,
        RIGHT_CACHE_MODIFIER=RIGHT_CACHE_MODIFIER,
        SCALE_CACHE_MODIFIER=SCALE_CACHE_MODIFIER,
        LEFT_CACHE_MODIFIER=LEFT_CACHE_MODIFIER,
        LANES_PER_COLUMN=LANES_PER_COLUMN,
    ).launch(
        grid=(blocks_m * blocks_n, 1, 1),
        block=(
            32 * WAVES_PER_GROUP_N,
            1,
            1,
        ),
        stream=stream,
    )


def packed_bf16_dot(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    table: torch.Tensor,
    out: torch.Tensor,
    config: NvFp4GemmConfig,
) -> None:
    m, k = x.shape
    n = out.shape[1]
    stream = fx.Stream(torch.cuda.current_stream(x.device))
    args = (x, weight, scales, table, out)
    key = (x.device, m, n, k, x.stride(0), config)
    compiled = _compiled_dots.get(key)
    if compiled is not None:
        compiled(*args, m, n, k, stream)
        return

    tensors = [flyc.from_torch_tensor(tensor, use_32bit_stride=True) for tensor in args]
    compiled = flyc.compile(
        _launch_nvfp4_dot,
        *tensors,
        m,
        n,
        k,
        stream,
        GROUP_TILE_M=config.group_tile_m,
        GROUP_TILE_N=config.group_tile_n,
        STAGE_K=config.stage_k,
        WAVES_PER_GROUP_N=config.waves_per_group_n,
        K_UNROLL=config.k_unroll,
        RIGHT_CACHE_MODIFIER=config.right_cache_modifier,
        SCALE_CACHE_MODIFIER=config.scale_cache_modifier
        if config.scale_cache_modifier is not None
        else config.right_cache_modifier,
        LEFT_CACHE_MODIFIER=config.left_cache_modifier,
        LANES_PER_COLUMN=config.lanes_per_column,
    )
    if compiled is not None:
        _compiled_dots[key] = compiled
