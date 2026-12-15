# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fused NVFP4 decode and wave32 FP8 WMMA on RDNA 4."""

from collections.abc import Callable

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm, scf

from vllm.utils.math_utils import cdiv

from .config import NVFP4_GROUP_SIZE, NvFp4GemmConfig


def _lookup(word):
    low, high = fx.Uint32(0x3C383000), fx.Uint32(0x4C484440)
    selectors = word & 0x07070707
    first = fx.Uint32(fx.rocdl.perm_b32(high, low, selectors)) | (
        (word & 0x08080808) << 4
    )
    second = fx.Uint32(fx.rocdl.perm_b32(high, low, (word >> 4) & 0x07070707)) | (
        word & fx.Uint32(0x80808080)
    )
    return first, second


def _load_multiplier(multiplier):
    multiplier = fx.make_view(fx.get_iter(multiplier), fx.make_layout(1, 1))
    factor = fx.make_fragment_like(multiplier)
    fx.copy(fx.make_copy_atom(fx.UniversalCopy(32), fx.Float32), multiplier, factor)
    return fx.Float32(factor[0])


def _decode_word(word):
    pair = fx.make_rmem_tensor(2, fx.Uint32)
    first, second = _lookup(word)
    pair[0] = first
    pair[1] = second
    decoded = fx.make_rmem_tensor(8, fx.Float8E4M3FN)
    decoded.store(pair.load().bitcast(fx.Float8E4M3FN))
    return decoded


def _scale_value(byte):
    return fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type,
            "llvm.amdgcn.cvt.f32.fp8",
            [byte.ir_value(), fx.Int32(0).ir_value()],
            [],
            [],
        )
    )


_compiled_wmmas: dict[
    tuple[torch.device, torch.dtype, int, int, int, NvFp4GemmConfig],
    Callable[..., None],
] = {}


def _uses_xor(mode, width):
    return mode == "swizzle" and width in (64, 128)


def _lds_rows(rows, width, mode, is_b):
    """The A and decoded B arrays both store one byte per FP8 element."""
    if _uses_xor(mode, width):
        return rows, width, width
    pitch = width + 8
    if mode == "swizzle" and width == 32:
        # K32 has four A producers and two single-group B producers per row.
        if is_b:
            b_strides = (pitch, 4 * pitch, 2 * pitch, 8 * pitch)
            return (2, 2, 2, rows // 8), b_strides, pitch
        a_strides = (4 * pitch, 2 * pitch, pitch, 8 * pitch)
        return (2, 2, 2, rows // 8), a_strides, pitch
    return rows, pitch, pitch


def _chunk_bits(width):
    # The K8 fragment stays contiguous. Offset bit 7 starts the next 128 bytes.
    return 3 if width == 64 else 4


def _stage_layout(tile, mode, width):
    if fx.const_expr(not _uses_xor(mode, width)):
        return tile
    bits = _chunk_bits(width)
    xor = fx.static(fx.SwizzleType.get(bits, 3, 4))
    layout = fx.make_composed_layout(xor, 0, tile.layout)
    return fx.make_view(fx.get_iter(tile), layout)


def _copy_valid_columns(atom, source, destination, coordinates, extent, width):
    """Guard the contiguous axis with one predicate per copy atom."""
    values = fx.size(coordinates.shape[0]).to_py_value()
    rest_rows = fx.size(coordinates.shape[1]).to_py_value()
    rest_columns = fx.size(coordinates.shape[2]).to_py_value()
    atoms = values // width
    # The leading value mode stores a predicate for each copy atom.
    predicate = fx.make_rmem_tensor(
        fx.make_layout(
            ((1, atoms), rest_rows, rest_columns), ((0, 1), atoms, atoms * rest_rows)
        ),
        fx.Boolean,
    )
    for z in fx.range_constexpr(rest_columns):
        for y in fx.range_constexpr(rest_rows):
            for x in fx.range_constexpr(atoms):
                coordinate = coordinates[(x * width, y, z)]
                column = fx.get_scalar(coordinate[1])
                predicate[(x, y, z)] = column + width <= extent
    fx.copy(atom, source, destination, pred=predicate)


def _slot_view(view, index, stride):
    # Move the base pointer, leaving the XOR relative to the selected slot.
    return fx.make_view(fx.get_iter(view) + index * stride, view.layout)


def _lds_slot(relative_tile, buffers):
    return relative_tile % buffers


def _create_staging_views(
    a_group_global_view,
    GROUP_TILE_M,
    GROUP_TILE_N,
    STAGE_K,
    LEFT_IN_REGISTERS,
    WAVE_GROUPS_M,
    WAVE_GROUPS_N,
    group_row,
    group_col,
    RIGHT_IN_REGISTERS,
    a_lds_row_layout,
    b_lds_row_layout,
    element_type,
    shared,
    LDS_BUFFERS,
):
    WAVE_GROUPS = WAVE_GROUPS_M * WAVE_GROUPS_N
    a_rows, a_strides, a_pitch = a_lds_row_layout

    @fx.struct
    class ASharedStorage:
        a: fx.Array[
            element_type, LDS_BUFFERS * WAVE_GROUPS * GROUP_TILE_M * a_pitch, 16
        ]

    if fx.const_expr(not RIGHT_IN_REGISTERS):
        row_shape, row_strides, row_pitch = b_lds_row_layout
        b_group_size = row_pitch * GROUP_TILE_N

        @fx.struct
        class BSharedStorage:
            b: fx.Array[element_type, LDS_BUFFERS * WAVE_GROUPS * b_group_size, 16]

        @fx.struct
        class BothSharedStorage:
            a: fx.Array[
                element_type,
                LDS_BUFFERS * WAVE_GROUPS * GROUP_TILE_M * a_pitch,
                16,
            ]
            b: fx.Array[element_type, LDS_BUFFERS * WAVE_GROUPS * b_group_size, 16]

    if fx.const_expr(not LEFT_IN_REGISTERS and not RIGHT_IN_REGISTERS):
        lds = shared.allocate(BothSharedStorage).peek()
    elif fx.const_expr(not LEFT_IN_REGISTERS):
        lds = shared.allocate(ASharedStorage).peek()
    elif fx.const_expr(not RIGHT_IN_REGISTERS):
        lds = shared.allocate(BSharedStorage).peek()

    a_group_staging_view = a_group_global_view
    if fx.const_expr(not LEFT_IN_REGISTERS):
        a_lds_all = lds.a.view(
            fx.make_layout(
                (WAVE_GROUPS_M, WAVE_GROUPS_N, a_rows, STAGE_K),
                (
                    WAVE_GROUPS_N * GROUP_TILE_M * a_pitch,
                    GROUP_TILE_M * a_pitch,
                    a_strides,
                    1,
                ),
            )
        )
        a_group_staging_view = fx.slice(a_lds_all, (group_row, group_col, None, None))
    b_group_staging_view = None
    if fx.const_expr(not RIGHT_IN_REGISTERS):
        # B always has logical (N, K) order within one slot.
        b_lds_all = lds.b.view(
            fx.make_layout(
                (WAVE_GROUPS_M, WAVE_GROUPS_N, row_shape, STAGE_K),
                (WAVE_GROUPS_N * b_group_size, b_group_size, row_strides, 1),
            )
        )
        b_group_staging_view = fx.slice(b_lds_all, (group_row, group_col, None, None))
    return a_group_staging_view, b_group_staging_view


def _paired_tile(rows, cols, depth, waves_m, waves_n, unroll, reg_a, buffers):
    """Choose the global-to-LDS copy width before lowering the kernel."""
    # A pair spans K32 and stays within one column. Require full copy rounds.
    pair_k = 2 * NVFP4_GROUP_SIZE
    threads = 32 * waves_m * waves_n
    if depth % pair_k or (cols * (depth // pair_k)) % threads:
        return False
    # The R9700 sweep favored one group per load on taller tiles and K32
    # tiles above 64 rows, even when the pairs divided evenly.
    if rows <= 64 or (rows in (96, 128) and depth == 64):
        return True
    # K128 keeps both operands in LDS and needs one full round per pair.
    return (
        (rows, cols, depth) == (128, 64, 128)
        and (waves_m, waves_n) == (2, 2)
        and unroll == 1
        and not reg_a
        and buffers == 1
    )


@flyc.kernel
def _rdna4_nvfp4_wmma(
    a: fx.Tensor,
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    tensor_factor: fx.Tensor,
    token_scales: fx.Tensor,
    c: fx.Tensor,
    partials,
    counters,
    n: fx.Constexpr,
    k: fx.Constexpr,
    *,
    GROUP_TILE_M: fx.Constexpr,
    GROUP_TILE_N: fx.Constexpr,
    STAGE_K: fx.Constexpr,
    WAVES_M: fx.Constexpr,
    WAVES_N: fx.Constexpr,
    WAVE_GROUPS_M: fx.Constexpr,
    WAVE_GROUPS_N: fx.Constexpr,
    K_UNROLL: fx.Constexpr,
    RIGHT_CACHE_MODIFIER: fx.Constexpr,
    LEFT_CACHE_MODIFIER: fx.Constexpr,
    LEFT_IN_REGISTERS: fx.Constexpr,
    RIGHT_IN_REGISTERS: fx.Constexpr,
    LDS_MODE: fx.Constexpr,
    GROUP_M: fx.Constexpr,
    SPLIT_K: fx.Constexpr,
    WORKGROUP_SPLIT_K: fx.Constexpr,
    LDS_BUFFERS: fx.Constexpr,
):
    MMA_M, MMA_N, MMA_K = 16, 16, 16
    WAVE_GROUPS = WAVE_GROUPS_M * WAVE_GROUPS_N
    BLOCK_M = GROUP_TILE_M * WAVE_GROUPS_M
    BLOCK_N = GROUP_TILE_N * WAVE_GROUPS_N
    THREADS_PER_GROUP = 32 * WAVES_M * WAVES_N
    staging_group = fx.thread_idx.x // THREADS_PER_GROUP
    wave_group = staging_group // WORKGROUP_SPLIT_K
    workgroup_split = staging_group % WORKGROUP_SPLIT_K
    thread_id_in_wave_group = fx.thread_idx.x % THREADS_PER_GROUP
    lds_address_spaces = ir.ArrayAttr.get(
        [ir.Attribute.parse("#gpu.address_space<workgroup>")]
    )
    if fx.const_expr(WORKGROUP_SPLIT_K > 1):
        barrier_scope = (
            gpu.BarrierScope.Subgroup
            if THREADS_PER_GROUP == 32
            else gpu.BarrierScope.Workgroup
        )
    else:
        barrier_scope = (
            gpu.BarrierScope.Subgroup
            if WAVE_GROUPS > 1 and THREADS_PER_GROUP == 32
            else gpu.BarrierScope.Workgroup
        )

    def lds_barrier():
        # LDS-only ordering; global split-K publication keeps its agent atomics.
        if fx.const_expr(not LEFT_IN_REGISTERS or not RIGHT_IN_REGISTERS):
            fx.barrier(address_spaces=lds_address_spaces, scope=barrier_scope)

    m = fx.get_scalar(a.shape[0])
    element_type = a.element_type

    # 1. Bound the physical buffers. Whole rows past M or K land beyond them.
    a_buffer = fx.rocdl.make_buffer_tensor(a, max_size=False)
    SCALE_ROWS = k // NVFP4_GROUP_SIZE
    c_buffer = fx.rocdl.make_buffer_tensor(c, max_size=False)
    a_global_view = fx.make_view(
        fx.get_iter(a_buffer),
        fx.make_layout((m, k), (k, 1)),
    )
    c_global_view = fx.make_view(
        fx.get_iter(c_buffer),
        fx.make_layout((m, n), (n, 1)),
    )
    # Coordinate views are needed only where a contiguous axis can cross rows.
    REAL_K_STAGES = fx.ceildiv(k, STAGE_K).value
    HAS_EMPTY_K_STAGES = REAL_K_STAGES % (SPLIT_K * WORKGROUP_SPLIT_K) != 0
    HAS_K_TAIL = k % STAGE_K != 0
    HAS_N_TAIL = n % BLOCK_N != 0
    # Register staging always reads the 32-bit half owned by the lane.
    groups_per_load = 1
    if fx.const_expr(
        not RIGHT_IN_REGISTERS
        and _paired_tile(
            GROUP_TILE_M,
            GROUP_TILE_N,
            STAGE_K,
            WAVES_M,
            WAVES_N,
            K_UNROLL,
            LEFT_IN_REGISTERS,
            LDS_BUFFERS,
        )
        and not HAS_N_TAIL
        and k % (STAGE_K * K_UNROLL * SPLIT_K * WORKGROUP_SPLIT_K) == 0
    ):
        # Two K16 groups share one vector weight load and one scale load.
        groups_per_load = 2

    # Each physical N64 x K64 panel contains four K16 groups per channel.
    weight_buffer = fx.rocdl.make_buffer_tensor(b_packed, max_size=False)
    scale_buffer = fx.rocdl.make_buffer_tensor(b_scales, max_size=False)
    n_panels = fx.get_scalar(fx.ceil_div(n, 64))
    k_tiles = fx.get_scalar(fx.ceil_div(k, 64))
    packed_columns = (64, n_panels)
    packed_k_groups = (4 // groups_per_load, k_tiles)
    packed_width = 8 * groups_per_load
    b_global_view = fx.make_view(
        fx.get_iter(weight_buffer),
        fx.make_layout(
            (packed_columns, packed_k_groups, packed_width),
            ((32, k_tiles * 2048), (packed_width, 2048), 1),
        ),
    )
    scale_global_view = fx.make_view(
        fx.get_iter(scale_buffer),
        fx.make_layout(
            (packed_columns, packed_k_groups, groups_per_load),
            ((4, k_tiles * 256), (groups_per_load, 256), 1),
        ),
    )
    REPACKED_K_GROUPS = STAGE_K // NVFP4_GROUP_SIZE
    loads_k = REPACKED_K_GROUPS // groups_per_load
    b_global_tiles = fx.flat_divide(
        b_global_view, (GROUP_TILE_N, loads_k, 8 * groups_per_load)
    )
    scale_global_tiles = fx.flat_divide(
        scale_global_view, (GROUP_TILE_N, loads_k, groups_per_load)
    )
    if fx.const_expr(HAS_K_TAIL):
        a_coordinates = fx.make_view(
            fx.make_int_tuple((0, 0)), fx.make_identity_layout((m, k))
        )
        a_coordinate_tiles = fx.flat_divide(a_coordinates, (BLOCK_M, STAGE_K))
    if fx.const_expr(HAS_N_TAIL):
        c_coordinates = fx.make_view(
            fx.make_int_tuple((0, 0)), fx.make_identity_layout((m, n))
        )
        c_coordinate_tiles = fx.flat_divide(c_coordinates, (BLOCK_M, BLOCK_N))
    # 2. Decode block traversal separately from groups inside the block.
    group_layout = fx.make_layout((WAVE_GROUPS_M, WAVE_GROUPS_N), (WAVE_GROUPS_N, 1))
    group_coords = fx.idx2crd(wave_group, group_layout)
    group_row = fx.get_scalar(group_coords[0])
    group_col = fx.get_scalar(group_coords[1])

    c_block_tiles = fx.flat_divide(c_global_view, (BLOCK_M, BLOCK_N))
    blocks_m = fx.ceildiv(m, BLOCK_M)
    blocks_n = (n + BLOCK_N - 1) // BLOCK_N
    # Splits are consecutive. Within each row group M advances before N.
    group_count = fx.ceildiv(blocks_m, GROUP_M)
    block_layout = fx.make_ordered_layout(
        (SPLIT_K, GROUP_M * blocks_n, group_count), (0, 1, 2)
    )
    block_coords = fx.idx2crd(fx.block_idx.x, block_layout)
    split_id = fx.get_scalar(block_coords[0])
    tile_in_group = fx.get_scalar(block_coords[1])
    first_row = fx.get_scalar(block_coords[2]) * GROUP_M
    if fx.const_expr(GROUP_M == 1):
        block_row = first_row
        block_col = fx.Int32(tile_in_group)
    else:
        rows_left = blocks_m - first_row
        row_count = (rows_left < GROUP_M).select(rows_left, fx.Int32(GROUP_M))
        row_group_layout = fx.make_ordered_layout((row_count, blocks_n), (0, 1))
        tile_coords = fx.idx2crd(tile_in_group, row_group_layout)
        block_row = first_row + fx.get_scalar(tile_coords[0])
        block_col = fx.Int32(fx.get_scalar(tile_coords[1]))

    # Select the complete block output, then this group's output tile.
    c_block_view = fx.slice(c_block_tiles, (None, None, block_row, block_col))
    c_group_tiles = fx.flat_divide(c_block_view, (GROUP_TILE_M, GROUP_TILE_N))
    c_group_view = fx.slice(c_group_tiles, (None, None, group_row, group_col))

    output_group_row = block_row * WAVE_GROUPS_M + group_row
    output_group_col = block_col * WAVE_GROUPS_N + group_col
    flat_group_id = output_group_row * (blocks_n * WAVE_GROUPS_N) + output_group_col

    # A block tiles cover the output rows for one K stage.
    a_block_tiles = fx.flat_divide(a_global_view, (BLOCK_M, STAGE_K))

    mma_atom = fx.make_mma_atom(
        fx.rocdl.WMMA(MMA_M, MMA_N, MMA_K, element_type, fx.Float32)
    )
    mma = fx.make_tiled_mma(
        mma_atom, fx.make_layout((WAVES_M, WAVES_N, 1), (1, WAVES_M, 0))
    )
    copy_64b = fx.make_copy_atom(fx.UniversalCopy(64), element_type)
    copy_8b = fx.make_copy_atom(fx.UniversalCopy(8), element_type)

    # The first global A tile supplies the full-stage shape (GROUP_TILE_M, STAGE_K).
    # load_stage selects the actual source using block_row, group_row, and tile_k.
    a_block_model = fx.slice(a_block_tiles, (None, None, 0, 0))
    a_group_models = fx.flat_divide(a_block_model, (GROUP_TILE_M, STAGE_K))
    a_group_global_view = fx.slice(a_group_models, (None, None, 0, 0))

    a_lds_row_layout = _lds_rows(GROUP_TILE_M, STAGE_K, LDS_MODE, False)
    b_lds_row_layout = _lds_rows(GROUP_TILE_N, STAGE_K, LDS_MODE, True)
    read_a = (
        copy_64b if _uses_xor(LDS_MODE, STAGE_K) and not LEFT_IN_REGISTERS else copy_8b
    )
    read_b = (
        copy_64b if _uses_xor(LDS_MODE, STAGE_K) and not RIGHT_IN_REGISTERS else copy_8b
    )

    # Direct A uses the global shape model and skips LDS allocation for A.
    shared = fx.SharedAllocator()
    a_group_staging_view, b_group_staging_view = _create_staging_views(
        a_group_global_view,
        GROUP_TILE_M,
        GROUP_TILE_N,
        STAGE_K,
        LEFT_IN_REGISTERS,
        WAVE_GROUPS_M * WORKGROUP_SPLIT_K,
        WAVE_GROUPS_N,
        group_row * WORKGROUP_SPLIT_K + workgroup_split,
        group_col,
        RIGHT_IN_REGISTERS,
        a_lds_row_layout,
        b_lds_row_layout,
        element_type,
        shared,
        LDS_BUFFERS,
    )

    if fx.const_expr(not LEFT_IN_REGISTERS):
        a_group_staging_view = _stage_layout(a_group_staging_view, LDS_MODE, STAGE_K)
    if fx.const_expr(not RIGHT_IN_REGISTERS):
        b_group_staging_view = _stage_layout(b_group_staging_view, LDS_MODE, STAGE_K)

    thread_mma = mma.thr_slice(thread_id_in_wave_group)
    c_accum = thread_mma.make_fragment_C(c_group_view)
    ACCUMULATOR_VALUES = fx.size(c_accum.shape).to_py_value()
    c_accum.fill(0)

    # Copy A from global memory into the staging registers.
    staging_value_layout = fx.make_ordered_layout((1, 8), (1, 0))
    a_gmem_load = fx.make_copy_atom(
        fx.rocdl.BufferCopy64b(LEFT_CACHE_MODIFIER), element_type
    )
    if fx.const_expr(LEFT_IN_REGISTERS):
        # Allocate per-thread registers for two full A stages in WMMA layout.
        # Staging holds the next load while compute holds the current stage.
        a_staging_fragment = thread_mma.make_fragment_A(a_group_global_view)
        a_compute_fragment = fx.make_fragment_like(a_staging_fragment)
        a_global_thread_copy = fx.make_tiled_copy_A(a_gmem_load, mma).get_slice(
            thread_id_in_wave_group
        )
    else:
        # Cooperatively load contiguous K chunks for the selected A layout in LDS.
        a_staging_thread_layout = fx.make_ordered_layout(
            (THREADS_PER_GROUP // (STAGE_K // 8), STAGE_K // 8),
            (1, 0),
        )
        a_staging_copy_tile, a_staging_copy_tv = fx.make_layout_tv(
            a_staging_thread_layout, staging_value_layout
        )
        a_staging_thread_copy = fx.make_tiled_copy(
            copy_64b, a_staging_copy_tv, a_staging_copy_tile
        ).get_slice(thread_id_in_wave_group)
        a_staging_destination = a_staging_thread_copy.partition_D(a_group_staging_view)
        a_staging_fragment = fx.make_fragment_like(a_staging_destination)
        a_global_thread_copy = fx.make_tiled_copy(
            a_gmem_load, a_staging_copy_tv, a_staging_copy_tile
        ).get_slice(thread_id_in_wave_group)

    a_global_destination = a_global_thread_copy.retile(a_staging_fragment)

    # A copy slice owns one column and one K16 group (two for paired loads).
    b_thread_layout = fx.make_ordered_layout((GROUP_TILE_N, loads_k, 1), (1, 0, 2))
    if fx.const_expr(groups_per_load == 2):
        weight_atom = fx.make_copy_atom(
            fx.rocdl.BufferCopy128b(RIGHT_CACHE_MODIFIER), fx.Uint8
        )
        scale_atom = fx.make_copy_atom(
            fx.rocdl.BufferCopy16b(RIGHT_CACHE_MODIFIER), fx.Uint8
        )
    else:
        weight_atom = fx.make_copy_atom(
            fx.rocdl.BufferCopy64b(RIGHT_CACHE_MODIFIER), fx.Uint8
        )
        scale_atom = fx.make_copy_atom(
            fx.rocdl.BufferCopy8b(RIGHT_CACHE_MODIFIER), fx.Uint8
        )
    weight_value_layout = fx.make_ordered_layout((1, 1, 8 * groups_per_load), (2, 1, 0))
    weight_tile, weight_tv = fx.make_layout_tv(b_thread_layout, weight_value_layout)
    weight_plan = fx.make_tiled_copy(weight_atom, weight_tv, weight_tile)
    scale_value_layout = fx.make_ordered_layout((1, 1, groups_per_load), (2, 1, 0))
    scale_tile, scale_tv = fx.make_layout_tv(b_thread_layout, scale_value_layout)
    scale_plan = fx.make_tiled_copy(scale_atom, scale_tv, scale_tile)

    if fx.const_expr(not RIGHT_IN_REGISTERS):
        # Each lane stages whole scale blocks. Adjacent blocks of one column
        # are consecutive within a packed tile and in the stage's LDS layout.
        REPACKED_GROUPS = GROUP_TILE_N * REPACKED_K_GROUPS
        GROUPS_PER_WAVE_GROUP_LOAD = THREADS_PER_GROUP * groups_per_load
        LOADS_PER_THREAD = fx.ceildiv(REPACKED_GROUPS, GROUPS_PER_WAVE_GROUP_LOAD).value
        GROUPS_PER_THREAD = LOADS_PER_THREAD * groups_per_load
        repacked_words = fx.make_rmem_tensor(2 * GROUPS_PER_THREAD, fx.Uint32)
        repacked_scales = fx.make_rmem_tensor(GROUPS_PER_THREAD, fx.Uint8)

    # MMA copies for A and B.
    a_group_staging_tiled = fx.flat_divide(a_group_staging_view, (GROUP_TILE_M, MMA_K))
    a_group_staging_mma_initial_view = fx.slice(
        a_group_staging_tiled, (None, None, 0, 0)
    )
    # WMMA consumes one MMA_K step at a time.
    a_r_tile = thread_mma.make_fragment_A(a_group_staging_mma_initial_view)
    if fx.const_expr(LEFT_IN_REGISTERS):
        # Divide the three fragment axes into three inner and three outer axes.
        # For example, (8, 2, 2) becomes (8, 2, 1, 1, 1, 2) for two K steps.
        a_compute_tiled = fx.flat_divide(
            a_compute_fragment, (8, GROUP_TILE_M // (MMA_M * WAVES_M), 1)
        )
        a_r_destination = a_r_tile
    else:
        a_lds2reg_thread_copy = fx.make_tiled_copy_A(read_a, mma).get_slice(
            thread_id_in_wave_group
        )
        a_r_destination = a_lds2reg_thread_copy.retile(a_r_tile)

    # gfx12 lanes 0 and 16 own different K8 halves of the same channel.
    B_COLUMNS_PER_THREAD = GROUP_TILE_N // (MMA_N * WAVES_N)
    wave_n = thread_id_in_wave_group // 32 // WAVES_M
    b_first_column = wave_n * MMA_N + thread_id_in_wave_group % MMA_N
    if fx.const_expr(RIGHT_IN_REGISTERS):
        # A typed shape model gives the WMMA register layout of (N,K).
        b_group_model = fx.make_view(
            fx.get_iter(a_group_staging_view),
            fx.make_layout((GROUP_TILE_N, STAGE_K), (1, GROUP_TILE_N)),
        )
        b_stage_model = fx.flat_divide(b_group_model, (GROUP_TILE_N, MMA_K))
        b_r_tile = thread_mma.make_fragment_B(
            fx.slice(b_stage_model, (None, None, 0, 0))
        )
        b_r_destination = b_r_tile
        b_compute_fragment = thread_mma.make_fragment_B(b_group_model)
        B_REGISTER_SCALE_SLOTS = STAGE_K // NVFP4_GROUP_SIZE
        b_register_codes = fx.make_rmem_tensor(
            B_REGISTER_SCALE_SLOTS * B_COLUMNS_PER_THREAD, fx.Uint32
        )
        b_register_scale_bytes = fx.make_rmem_tensor(
            B_REGISTER_SCALE_SLOTS * B_COLUMNS_PER_THREAD, fx.Uint8
        )
        b_compute_tiled = fx.flat_divide(
            b_compute_fragment, (8, B_COLUMNS_PER_THREAD, 1)
        )
        current_scales = fx.make_fragment_like(b_register_scale_bytes)
    else:
        row_shape, row_strides, _ = b_lds_row_layout
        # Publish the matching block scales with the decoded words.
        scale_count = GROUP_TILE_N * REPACKED_K_GROUPS
        scale_storage = shared.allocate(
            fx.Array[
                fx.Uint8,
                LDS_BUFFERS * WAVE_GROUPS * WORKGROUP_SPLIT_K * scale_count,
                16,
            ]
        ).peek()
        scale_stage = scale_storage.view(
            fx.make_layout(
                (
                    LDS_BUFFERS * WAVE_GROUPS * WORKGROUP_SPLIT_K,
                    GROUP_TILE_N,
                    REPACKED_K_GROUPS,
                ),
                (scale_count, REPACKED_K_GROUPS, 1),
            )
        )
        # Publish one decoded K8 word at a time into the existing LDS layout.
        b_lds_view = fx.make_view(
            fx.get_iter(b_group_staging_view),
            fx.make_layout((row_shape, REPACKED_K_GROUPS, 16), (row_strides, 16, 1)),
        )
        b_lds_view = _stage_layout(b_lds_view, LDS_MODE, STAGE_K)
        b_lds_words = fx.flat_divide(b_lds_view, (GROUP_TILE_N, REPACKED_K_GROUPS, 8))
        b_lds_thread_layout = fx.make_ordered_layout(
            (GROUP_TILE_N, REPACKED_K_GROUPS, 1), (1, 0, 2)
        )
        b_lds_value_layout = fx.make_ordered_layout((1, 1, 8), (2, 1, 0))
        b_lds_tile, b_lds_tv = fx.make_layout_tv(
            b_lds_thread_layout, b_lds_value_layout
        )
        b_lds_plan = fx.make_tiled_copy(copy_64b, b_lds_tv, b_lds_tile)
        b_group_staging_tiled = fx.flat_divide(
            b_group_staging_view, (GROUP_TILE_N, MMA_K)
        )

        # One K=16 slice of B determines the operand register shape.
        b_group_staging_initial_view = fx.slice(
            b_group_staging_tiled, (None, None, 0, 0)
        )

        b_group_staging2reg_copy_plan = fx.make_tiled_copy_B(read_b, mma)

        b_lds2reg_thread_copy = b_group_staging2reg_copy_plan.get_slice(
            thread_id_in_wave_group
        )

        b_r_tile = thread_mma.make_fragment_B(b_group_staging_initial_view)

        b_r_destination = b_lds2reg_thread_copy.retile(b_r_tile)

    def load_repacked(tile_k, copy_lane):
        stage = (None, None, None, output_group_col, tile_k, 0)
        weight_stage = fx.slice(b_global_tiles, stage)
        scale_input = fx.slice(scale_global_tiles, stage)
        weight_copy = weight_plan.get_slice(copy_lane)
        scale_copy = scale_plan.get_slice(copy_lane)
        weight_source = weight_copy.partition_S(weight_stage)
        scale_source = scale_copy.partition_S(scale_input)
        codes = fx.make_fragment_like(weight_source)
        scales = fx.make_fragment_like(scale_source)

        def load_group():
            fx.copy(weight_atom, weight_source, weight_copy.retile(codes))
            fx.copy(scale_atom, scale_source, scale_copy.retile(scales))

        if fx.const_expr(HAS_N_TAIL or HAS_K_TAIL):
            coords = fx.idx2crd(copy_lane, b_thread_layout)
            column = output_group_col * GROUP_TILE_N + fx.get_scalar(coords[0])
            k_group = (
                tile_k * REPACKED_K_GROUPS + fx.get_scalar(coords[1]) * groups_per_load
            )
            codes.fill(0)
            scales.fill(0)
            if (column < n) & (k_group < SCALE_ROWS):
                load_group()
        else:
            load_group()
        return codes.load().bitcast(fx.Uint32), scales

    if fx.const_expr(RIGHT_IN_REGISTERS):
        # Direct B consumes only the four bytes owned by this half-wave.
        b_half_words = fx.flat_divide(b_global_view, (1, 1, 4))
        scale_bytes = fx.flat_divide(scale_global_view, (1, 1, 1))
        half_load = fx.make_copy_atom(
            fx.rocdl.BufferCopy32b(RIGHT_CACHE_MODIFIER), fx.Uint8
        )

    def load_repacked_registers(tile_k):
        half = thread_id_in_wave_group % 32 // 16
        for column_slot in fx.range_constexpr(B_COLUMNS_PER_THREAD):
            column = (
                output_group_col * GROUP_TILE_N
                + b_first_column
                + column_slot * MMA_N * WAVES_N
            )
            for scale_slot in fx.range_constexpr(B_REGISTER_SCALE_SLOTS):
                group = tile_k * REPACKED_K_GROUPS + scale_slot
                slot = column_slot * B_REGISTER_SCALE_SLOTS + scale_slot
                source = fx.slice(b_half_words, (0, 0, None, column, group, half))
                scale_source = fx.slice(scale_bytes, (0, 0, None, column, group, 0))
                word = fx.make_fragment_like(source)
                scale = fx.make_fragment_like(scale_source)
                if fx.const_expr(HAS_N_TAIL or HAS_K_TAIL):
                    word.fill(0)
                    scale.fill(0)
                    if (column < n) & (group < SCALE_ROWS):
                        fx.copy(half_load, source, word)
                        fx.copy(scale_atom, scale_source, scale)
                else:
                    fx.copy(half_load, source, word)
                    fx.copy(scale_atom, scale_source, scale)
                b_register_codes[slot] = word.load().bitcast(fx.Uint32)[0]
                b_register_scale_bytes[slot] = scale[0]

    b_lane = thread_id_in_wave_group
    if fx.const_expr(LDS_MODE == "lanes" and STAGE_K == 64 and groups_per_load == 2):
        # Exchange lane bits 3 and 4 in both producer operations.
        flip = (b_lane ^ (b_lane >> 1)) & 8
        b_lane = b_lane ^ flip ^ (flip << 1)

    def load_tiled_stage(tile_k, repacked_words, repacked_scales):
        for load in fx.range_constexpr(LOADS_PER_THREAD):
            copy_lane = b_lane + load * THREADS_PER_GROUP
            valid = (
                True
                if REPACKED_GROUPS % GROUPS_PER_WAVE_GROUP_LOAD == 0
                else copy_lane * groups_per_load < REPACKED_GROUPS
            )
            if valid:
                slot = load * groups_per_load
                words, scales = load_repacked(tile_k, copy_lane)
                for word in fx.range_constexpr(2 * groups_per_load):
                    repacked_words[2 * slot + word] = words[word]
                for group in fx.range_constexpr(groups_per_load):
                    repacked_scales[slot + group] = scales[group]

    def load_nonempty_stage(tile_k):
        a_block_view = fx.slice(a_block_tiles, (None, None, block_row, tile_k))
        a_group_tiles = fx.flat_divide(a_block_view, (GROUP_TILE_M, STAGE_K))
        a_group_view = fx.slice(a_group_tiles, (None, None, group_row, 0))
        a_source = a_global_thread_copy.partition_S(a_group_view)

        if fx.const_expr(RIGHT_IN_REGISTERS):
            load_repacked_registers(tile_k)
        else:
            load_tiled_stage(tile_k, repacked_words, repacked_scales)

        if fx.const_expr(HAS_K_TAIL):
            # A's extra K columns can alias the next row, including nonfinite values.
            is_k_tail = tile_k == REAL_K_STAGES - 1
            tail = scf.IfOp(is_k_tail.ir_value(), [], has_else=True)
            with ir.InsertionPoint(tail.then_block):
                coordinate_block = fx.slice(
                    a_coordinate_tiles, (None, None, block_row, tile_k)
                )
                coordinate_groups = fx.flat_divide(
                    coordinate_block, (GROUP_TILE_M, STAGE_K)
                )
                group_coordinates = fx.slice(
                    coordinate_groups, (None, None, group_row, 0)
                )
                a_global_destination.fill(0)
                thread_coordinates = a_global_thread_copy.partition_S(group_coordinates)
                _copy_valid_columns(
                    a_gmem_load,
                    a_source,
                    a_global_destination,
                    thread_coordinates,
                    k,
                    8,
                )
                scf.yield_([])
            with ir.InsertionPoint(tail.else_block):
                fx.copy(a_gmem_load, a_source, a_global_destination)
                scf.yield_([])
        else:
            fx.copy(a_gmem_load, a_source, a_global_destination)

    def load_stage(tile_k):
        if fx.const_expr(HAS_EMPTY_K_STAGES):
            # Check the stage before slicing. A singleton K-stage stride can be zero.
            stage_exists = tile_k < REAL_K_STAGES
            a_global_destination.fill(0)
            if fx.const_expr(RIGHT_IN_REGISTERS):
                b_register_codes.fill(0)
                b_register_scale_bytes.fill(0)
            else:
                repacked_words.fill(0)
                repacked_scales.fill(0)
            if stage_exists:
                load_nonempty_stage(tile_k)
        else:
            load_nonempty_stage(tile_k)

    groups_per_slot = WAVE_GROUPS * WORKGROUP_SPLIT_K
    a_slot_stride = groups_per_slot * GROUP_TILE_M * a_lds_row_layout[2]
    b_slot_stride = groups_per_slot * GROUP_TILE_N * b_lds_row_layout[2]

    def save_scale(group_id, byte, buffer):
        coords = fx.idx2crd(group_id, b_lds_thread_layout)
        scale_stage[
            staging_group + buffer * groups_per_slot,
            fx.get_scalar(coords[0]),
            fx.get_scalar(coords[1]),
        ] = byte

    def publish_tiled_stage(buffer, b_lds_plan):
        dest_words = _slot_view(b_lds_words, buffer, b_slot_stride)
        for load in fx.range_constexpr(LOADS_PER_THREAD):
            first_group = (b_lane + load * THREADS_PER_GROUP) * groups_per_load
            valid = (
                True
                if REPACKED_GROUPS % GROUPS_PER_WAVE_GROUP_LOAD == 0
                else first_group < REPACKED_GROUPS
            )
            if valid:
                for group in fx.range_constexpr(groups_per_load):
                    group_id = first_group + group
                    b_lds_copy = b_lds_plan.get_slice(group_id)
                    slot = load * groups_per_load + group
                    save_scale(group_id, repacked_scales[slot], buffer)
                    for word_slot in fx.range_constexpr(2):
                        word = fx.Uint32(repacked_words[2 * slot + word_slot])
                        decoded = _decode_word(word)
                        word_view = fx.slice(
                            dest_words, (None, None, None, 0, 0, word_slot)
                        )
                        b_lds_destination = b_lds_copy.partition_D(word_view)
                        fx.copy(copy_64b, decoded, b_lds_destination)

    def publish_b_registers():
        for column_slot in fx.range_constexpr(B_COLUMNS_PER_THREAD):
            for scale_slot in fx.range_constexpr(B_REGISTER_SCALE_SLOTS):
                slot = column_slot * B_REGISTER_SCALE_SLOTS + scale_slot
                current_scales[slot] = b_register_scale_bytes[slot]
                decoded = _decode_word(fx.Uint32(b_register_codes[slot]))
                for value_id in fx.range_constexpr(8):
                    b_compute_fragment[value_id, column_slot, scale_slot] = decoded[
                        value_id
                    ]

    def publish_stage(buffer):
        if fx.const_expr(LEFT_IN_REGISTERS):
            # Make the prefetched A stage current within each lane. This frees
            # the staging registers for the next global load.
            fx.copy(copy_8b, a_staging_fragment, a_compute_fragment)
        else:
            fx.copy(
                copy_64b,
                a_staging_fragment,
                _slot_view(a_staging_destination, buffer, a_slot_stride),
            )
        if fx.const_expr(RIGHT_IN_REGISTERS):
            publish_b_registers()
        else:
            publish_tiled_stage(buffer, b_lds_plan)
        lds_barrier()

    # One K16 group contributes to one 16-column fragment at a time.
    slots_per_column = ACCUMULATOR_VALUES // B_COLUMNS_PER_THREAD

    def compute_stage(buffer):
        for inner_k in fx.range_constexpr(STAGE_K // MMA_K):
            if fx.const_expr(LEFT_IN_REGISTERS):
                # Keep the three inner axes that match a_r_tile. The outer
                # register-slot and M axes have one tile each, so only K varies.
                # The copy below moves this chunk into a_r_tile within the lane.
                a_source = fx.slice(a_compute_tiled, (None, None, None, 0, 0, inner_k))
            else:
                a_mma_view = fx.slice(
                    _slot_view(a_group_staging_tiled, buffer, a_slot_stride),
                    (None, None, 0, inner_k),
                )
                a_source = a_lds2reg_thread_copy.partition_S(a_mma_view)
            if fx.const_expr(RIGHT_IN_REGISTERS):
                b_source = fx.slice(b_compute_tiled, (None, None, None, 0, 0, inner_k))
            else:
                b_mma_view = fx.slice(
                    _slot_view(b_group_staging_tiled, buffer, b_slot_stride),
                    (None, None, 0, inner_k),
                )
                b_source = b_lds2reg_thread_copy.partition_S(b_mma_view)
            fx.copy(read_a, a_source, a_r_destination)
            fx.copy(read_b, b_source, b_r_destination)
            for col in fx.range_constexpr(B_COLUMNS_PER_THREAD):
                if fx.const_expr(RIGHT_IN_REGISTERS):
                    byte = current_scales[col * REPACKED_K_GROUPS + inner_k]
                else:
                    column = b_first_column + col * MMA_N * WAVES_N
                    byte = scale_stage[
                        staging_group + buffer * groups_per_slot, column, inner_k
                    ]
                block_scale = _scale_value(fx.Uint8(byte).to(fx.Int32))
                piece = fx.make_rmem_tensor((8, slots_per_column // 8, 1), fx.Float32)
                piece.fill(0)
                b_piece = fx.make_rmem_tensor((8, 1, 1), fx.Float8E4M3FN)
                for i in fx.range_constexpr(8):
                    b_piece[i] = b_r_tile[8 * col + i]
                fx.gemm(mma_atom, piece, a_r_tile, b_piece, piece)
                for item in fx.range_constexpr(slots_per_column):
                    slot = col * slots_per_column + item
                    c_accum[slot] = fx.Float32(
                        llvm.intr_fma(
                            piece[item].ir_value(),
                            block_scale.ir_value(),
                            c_accum[slot].ir_value(),
                        )
                    )

    # Prime one stage, then prefetch the next stage before consuming the current one.
    # Equal ceiling-counted slots cover K once. Surplus stages load zeros.
    tiles_per_split = fx.ceildiv(k, STAGE_K * SPLIT_K * WORKGROUP_SPLIT_K).value
    initial_tile_k = (split_id * WORKGROUP_SPLIT_K + workgroup_split) * tiles_per_split
    load_stage(initial_tile_k)
    publish_stage(0)

    def advance(relative_tile, slot_tile):
        load_stage(initial_tile_k + relative_tile)
        compute_stage(_lds_slot(slot_tile - 1, LDS_BUFFERS))
        if fx.const_expr(LDS_BUFFERS == 1):
            lds_barrier()
        publish_stage(_lds_slot(slot_tile, LDS_BUFFERS))

    full_groups, tail_stages = divmod(tiles_per_split - 1, K_UNROLL)
    for group_k in range(full_groups):
        for step in fx.range_constexpr(K_UNROLL):
            relative_tile = group_k * K_UNROLL + step + 1
            if fx.const_expr(K_UNROLL % LDS_BUFFERS == 0):
                advance(relative_tile, step + 1)
            else:
                advance(relative_tile, relative_tile)
    for tail in fx.range_constexpr(tail_stages):
        relative_tile = full_groups * K_UNROLL + tail + 1
        advance(relative_tile, relative_tile)

    # Drain the last published stage.
    compute_stage(_lds_slot(tiles_per_split - 1, LDS_BUFFERS))
    lds_barrier()

    def store_output():
        factor = _load_multiplier(tensor_factor)

        coordinates = fx.make_view(
            fx.make_int_tuple((0, 0)),
            fx.make_identity_layout((GROUP_TILE_M, GROUP_TILE_N)),
        )
        rows = thread_mma.partition_C(coordinates)
        # The bounded descriptor supplies zero for lanes past the last token.
        row_buffer = fx.rocdl.make_buffer_tensor(token_scales, max_size=False)
        scales_by_row = fx.flat_divide(
            fx.make_view(fx.get_iter(row_buffer), fx.make_layout(m, 1)), (1,)
        )
        load_scale = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
        scale = fx.make_rmem_tensor(1, fx.Float32)
        c_registers = fx.make_rmem_tensor(c_accum.layout, c.element_type)
        for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
            row = output_group_row * GROUP_TILE_M + fx.get_scalar(rows[slot][0])
            fx.copy(load_scale, fx.slice(scales_by_row, (None, row)), scale)
            c_registers[slot] = (c_accum[slot] * factor * scale[0]).to(c.element_type)
        # The MMA C plan stores into this group's selected output view.
        gmem_store_16b = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), c.element_type)
        reg2gmem_copy_plan = fx.make_tiled_copy_C(gmem_store_16b, mma)
        reg2gmem_thread_copy = reg2gmem_copy_plan.get_slice(thread_id_in_wave_group)
        reg2gmem_source = reg2gmem_thread_copy.retile(c_registers)
        reg2gmem_dest = reg2gmem_thread_copy.partition_D(c_group_view)
        # Complete groups store through C's descriptor, which also handles M tails.
        if fx.const_expr(HAS_N_TAIL):
            complete_n = (output_group_col + 1) * GROUP_TILE_N <= n
            n_tile = scf.IfOp(complete_n.ir_value(), [], has_else=True)
            with ir.InsertionPoint(n_tile.then_block):
                fx.copy(gmem_store_16b, reg2gmem_source, reg2gmem_dest)
                scf.yield_([])
            with ir.InsertionPoint(n_tile.else_block):
                coordinate_block = fx.slice(
                    c_coordinate_tiles, (None, None, block_row, block_col)
                )
                coordinate_groups = fx.flat_divide(
                    coordinate_block, (GROUP_TILE_M, GROUP_TILE_N)
                )
                group_coordinates = fx.slice(
                    coordinate_groups, (None, None, group_row, group_col)
                )
                output_thread_coordinates = reg2gmem_thread_copy.partition_D(
                    group_coordinates
                )
                _copy_valid_columns(
                    gmem_store_16b,
                    reg2gmem_source,
                    reg2gmem_dest,
                    output_thread_coordinates,
                    n,
                    1,
                )
                scf.yield_([])
        else:
            fx.copy(gmem_store_16b, reg2gmem_source, reg2gmem_dest)

    def finalize_output():
        if fx.const_expr(SPLIT_K == 1):
            store_output()
        else:
            # Publish each thread's FP32 slots to the group's distinct split plane.
            tile_values = GROUP_TILE_M * GROUP_TILE_N
            thread_offset = thread_id_in_wave_group * ACCUMULATOR_VALUES
            partial_offset = (
                flat_group_id * SPLIT_K + split_id
            ) * tile_values + thread_offset
            partial_view = fx.make_view(
                fx.get_iter(partials) + partial_offset, c_accum.layout
            )
            copy_128b_f32 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
            fx.copy(copy_128b_f32, c_accum, partial_view)

            # One counter per (output tile, thread), shared by its split-K peers.
            # AcqRel publishes this thread's stores and acquires all earlier arrivals.
            counter_ptr = (
                fx.get_iter(counters)
                + flat_group_id * THREADS_PER_GROUP
                + thread_id_in_wave_group
            )
            arrived = fx.atomic_add(
                counter_ptr,
                1,
                ordering=fx.AtomicOrdering.AcqRel,
                syncscope=fx.rocdl.SyncScope.Agent,
            )
            last_arrival = arrived == SPLIT_K - 1
            finalizer = scf.IfOp(last_arrival.ir_value(), [], has_else=False)
            with ir.InsertionPoint(finalizer.then_block):
                # No polling: only the last thread for these output slots reduces.
                c_accum.fill(0)
                partial_registers = fx.make_fragment_like(c_accum)
                for part in fx.range_constexpr(SPLIT_K):
                    source_offset = (
                        flat_group_id * SPLIT_K + part
                    ) * tile_values + thread_offset
                    partial_source = fx.make_view(
                        fx.get_iter(partials) + source_offset, c_accum.layout
                    )
                    fx.copy(copy_128b_f32, partial_source, partial_registers)
                    for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                        c_accum[slot] = c_accum[slot] + partial_registers[slot]
                store_output()
                scf.yield_([])

    if fx.const_expr(WORKGROUP_SPLIT_K > 1):
        tile_values = THREADS_PER_GROUP * ACCUMULATOR_VALUES
        partial_elements = WAVE_GROUPS * WORKGROUP_SPLIT_K * tile_values
        partial_storage = shared.allocate(
            fx.Array[fx.Float32, partial_elements, 16]
        ).peek()
        shared_partials = partial_storage.view(fx.make_layout(partial_elements, 1))
        thread_offset = (
            wave_group * WORKGROUP_SPLIT_K * tile_values
            + thread_id_in_wave_group * ACCUMULATOR_VALUES
        )
        first_partial = fx.get_iter(shared_partials) + thread_offset
        destination = fx.make_view(
            first_partial + workgroup_split * tile_values, c_accum.layout
        )
        copy_partial = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
        fx.copy(copy_partial, c_accum, destination)
        fx.barrier(address_spaces=lds_address_spaces, scope=gpu.BarrierScope.Workgroup)
        if workgroup_split == 0:
            c_accum.fill(0)
            registers = fx.make_fragment_like(c_accum)
            for part in fx.range_constexpr(WORKGROUP_SPLIT_K):
                source = fx.make_view(
                    first_partial + part * tile_values, c_accum.layout
                )
                fx.copy(copy_partial, source, registers)
                for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                    c_accum[slot] = c_accum[slot] + registers[slot]
            finalize_output()
    else:
        finalize_output()


@flyc.jit
def _launch_nvfp4_wmma(
    a: fx.Tensor,
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    tensor_factor: fx.Tensor,
    token_scales: fx.Tensor,
    c: fx.Tensor,
    partials,
    counters,
    n: fx.Constexpr,
    k: fx.Constexpr,
    stream: fx.Stream = fx.Stream(None),  # noqa: B008 -- native stream default
    *,
    GROUP_TILE_M: fx.Constexpr,
    GROUP_TILE_N: fx.Constexpr,
    STAGE_K: fx.Constexpr,
    WAVES_M: fx.Constexpr,
    WAVES_N: fx.Constexpr,
    WAVE_GROUPS_M: fx.Constexpr,
    WAVE_GROUPS_N: fx.Constexpr,
    K_UNROLL: fx.Constexpr,
    RIGHT_CACHE_MODIFIER: fx.Constexpr,
    LEFT_CACHE_MODIFIER: fx.Constexpr,
    LEFT_IN_REGISTERS: fx.Constexpr,
    RIGHT_IN_REGISTERS: fx.Constexpr,
    LDS_MODE: fx.Constexpr,
    GROUP_M: fx.Constexpr,
    SPLIT_K: fx.Constexpr,
    WORKGROUP_SPLIT_K: fx.Constexpr,
    LDS_BUFFERS: fx.Constexpr,
):
    m = fx.get_scalar(a.shape[0])
    WAVE_GROUPS = WAVE_GROUPS_M * WAVE_GROUPS_N
    BLOCK_M = GROUP_TILE_M * WAVE_GROUPS_M
    BLOCK_N = GROUP_TILE_N * WAVE_GROUPS_N
    THREADS_PER_GROUP = 32 * WAVES_M * WAVES_N
    THREADS_PER_BLOCK = THREADS_PER_GROUP * WAVE_GROUPS * WORKGROUP_SPLIT_K
    blocks_m = fx.ceildiv(m, BLOCK_M)
    blocks_n = fx.ceildiv(n, BLOCK_N)
    _rdna4_nvfp4_wmma(
        a,
        b_packed,
        b_scales,
        tensor_factor,
        token_scales,
        c,
        partials,
        counters,
        n,
        k,
        GROUP_TILE_M=GROUP_TILE_M,
        GROUP_TILE_N=GROUP_TILE_N,
        STAGE_K=STAGE_K,
        WAVES_M=WAVES_M,
        WAVES_N=WAVES_N,
        WAVE_GROUPS_M=WAVE_GROUPS_M,
        WAVE_GROUPS_N=WAVE_GROUPS_N,
        K_UNROLL=K_UNROLL,
        RIGHT_CACHE_MODIFIER=RIGHT_CACHE_MODIFIER,
        LEFT_CACHE_MODIFIER=LEFT_CACHE_MODIFIER,
        LEFT_IN_REGISTERS=LEFT_IN_REGISTERS,
        RIGHT_IN_REGISTERS=RIGHT_IN_REGISTERS,
        LDS_MODE=LDS_MODE,
        GROUP_M=GROUP_M,
        SPLIT_K=SPLIT_K,
        WORKGROUP_SPLIT_K=WORKGROUP_SPLIT_K,
        LDS_BUFFERS=LDS_BUFFERS,
    ).launch(
        grid=(blocks_m * blocks_n * SPLIT_K, 1, 1),
        block=(THREADS_PER_BLOCK, 1, 1),
        stream=stream,
    )


def packed_wmma(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    factor: torch.Tensor,
    token_scales: torch.Tensor,
    out: torch.Tensor,
    config: NvFp4GemmConfig,
) -> None:
    m, k = x.shape
    n = out.shape[1]
    current_stream = torch.cuda.current_stream(x.device)
    partials, counters = None, None
    if config.split_k > 1:
        # Each op owns its scratch. The clear is captured along with the launch,
        # so concurrent eager streams and separate graph pools cannot alias it.
        groups = (
            cdiv(m, config.block_m)
            * config.wave_groups_m
            * cdiv(n, config.block_n)
            * config.wave_groups_n
        )
        partials = torch.empty(
            groups * config.split_k * config.group_tile_m * config.group_tile_n,
            dtype=torch.float32,
            device=x.device,
        )
        counters = torch.zeros(
            groups * config.group_threads, dtype=torch.int32, device=x.device
        )
    stream = fx.Stream(current_stream)
    key = (x.device, out.dtype, n, k, x.stride(0), config)
    compiled = _compiled_wmmas.get(key)
    if compiled is not None:
        compiled(
            x,
            weight,
            scales,
            factor,
            token_scales,
            out,
            partials,
            counters,
            n,
            k,
            stream,
        )
        return

    # A compiled callable skips FlyDSL's Python tracing. M and scratch lengths
    # stay dynamic so layers with the same projection can share the callable.
    args = [
        flyc.from_torch_tensor(tensor, use_32bit_stride=True)
        for tensor in (x, weight, scales, factor, token_scales, out)
    ]
    args[0].mark_shape_dynamic(0)
    args[4].mark_shape_dynamic(0)
    args[5].mark_shape_dynamic(0)
    if partials is None:
        split_args = (fx.Empty(), fx.Empty())
    else:
        split_args = tuple(
            flyc.from_torch_tensor(tensor, use_32bit_stride=True).mark_shape_dynamic(0)
            for tensor in (partials, counters)
        )
    # flyc.compile also runs the kernel on this first call.
    compiled = flyc.compile(
        _launch_nvfp4_wmma,
        *args,
        *split_args,
        n,
        k,
        stream,
        GROUP_TILE_M=config.group_tile_m,
        GROUP_TILE_N=config.group_tile_n,
        STAGE_K=config.stage_k,
        WAVES_M=config.waves_per_group_m,
        WAVES_N=config.waves_per_group_n,
        WAVE_GROUPS_M=config.wave_groups_m,
        WAVE_GROUPS_N=config.wave_groups_n,
        K_UNROLL=config.k_unroll,
        RIGHT_CACHE_MODIFIER=config.right_cache_modifier,
        LEFT_CACHE_MODIFIER=config.left_cache_modifier,
        LEFT_IN_REGISTERS=config.left_in_registers,
        RIGHT_IN_REGISTERS=config.right_in_registers,
        LDS_MODE=config.lds_mode,
        GROUP_M=config.traversal_group_m,
        SPLIT_K=config.split_k,
        WORKGROUP_SPLIT_K=config.workgroup_split_k,
        LDS_BUFFERS=config.lds_buffers,
    )
    if compiled is not None:
        _compiled_wmmas[key] = compiled
