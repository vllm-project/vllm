# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fused NVFP4 tile decode and wave32 WMMA on RDNA 3."""

from collections.abc import Callable

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm, scf

from vllm.utils.math_utils import cdiv

from .config import NVFP4_GROUP_SIZE, NvFp4GemmConfig
from .dequant import decode_palette_word

_compiled_wmmas: dict[
    tuple[torch.device, torch.dtype, int, int, int, NvFp4GemmConfig],
    Callable[..., None],
] = {}


def _a_lds_row_layout(rows, pitch, permute):
    if not permute:
        return rows, pitch
    # Four lanes per A row. Swap bits 0 and 2 to write rows 0 and 4.
    return (2, 2, 2, rows // 8), (4 * pitch, 2 * pitch, pitch, 8 * pitch)


def _b_lds_row_layout(rows, pitch, permute):
    if not permute:
        return rows, pitch
    # Two lanes per unpaired B row. Swap bits 1 and 2 so eight
    # consecutive lanes write rows 0, 1, 4, 5 on distinct banks.
    return (2, 2, 2, rows // 8), (pitch, 4 * pitch, 2 * pitch, 8 * pitch)


def _uses_chunk_swizzle(mode, stage_k):
    return mode == "swizzle" and stage_k in (64, 128)


def _slice_stage(staging_view, stage, mode, stage_k):
    # Slice first so a dynamic slot offset stays outside the XOR transform.
    view = fx.slice(staging_view, (stage, None, None))
    if fx.const_expr(not _uses_chunk_swizzle(mode, stage_k)):
        return view
    # XOR the low three row bits into the 16-byte chunk index. The
    # source bits start at bit 6 for K64 and bit 7 for K128.
    shift = 3 if stage_k == 64 else 4
    swizzle = fx.static(fx.SwizzleType.get(3, 3, shift))
    layout = fx.make_composed_layout(swizzle, 0, view.layout)
    return fx.make_view(fx.get_iter(view), layout)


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


def _create_staging_views(
    GROUP_TILE_M,
    GROUP_TILE_N,
    STAGE_K,
    LDS_MODE,
    LDS_STAGES,
    LEFT_IN_REGISTERS,
    RIGHT_IN_REGISTERS,
    WAVE_GROUPS_M,
    WAVE_GROUPS_N,
    group_row,
    group_col,
    element_type,
    shared,
):
    """Return LDS views indexed by (stage, row, K) for the active wave group."""
    stage_groups = WAVE_GROUPS_M * WAVE_GROUPS_N
    WAVE_GROUPS = stage_groups * LDS_STAGES
    swizzle_chunks = _uses_chunk_swizzle(LDS_MODE, STAGE_K)
    permute_rows = LDS_MODE == "swizzle" and STAGE_K == 32
    pitch = STAGE_K if LDS_MODE == "baseline" or swizzle_chunks else STAGE_K + 8
    a_group_size = GROUP_TILE_M * pitch
    b_group_size = GROUP_TILE_N * pitch

    @fx.struct
    class ASharedStorage:
        a: fx.Array[element_type, WAVE_GROUPS * a_group_size, 16]

    if fx.const_expr(not RIGHT_IN_REGISTERS):

        @fx.struct
        class BSharedStorage:
            b: fx.Array[element_type, WAVE_GROUPS * b_group_size, 16]

        @fx.struct
        class BothSharedStorage:
            a: fx.Array[element_type, WAVE_GROUPS * a_group_size, 16]
            b: fx.Array[element_type, WAVE_GROUPS * b_group_size, 16]

    if fx.const_expr(not LEFT_IN_REGISTERS and not RIGHT_IN_REGISTERS):
        lds = shared.allocate(BothSharedStorage).peek()
    elif fx.const_expr(not LEFT_IN_REGISTERS):
        lds = shared.allocate(ASharedStorage).peek()
    elif fx.const_expr(not RIGHT_IN_REGISTERS):
        lds = shared.allocate(BSharedStorage).peek()

    a_group_staging_view = None
    if fx.const_expr(not LEFT_IN_REGISTERS):
        a_rows, a_strides = _a_lds_row_layout(GROUP_TILE_M, pitch, permute_rows)
        a_lds_all = lds.a.view(
            fx.make_layout(
                (LDS_STAGES, WAVE_GROUPS_M, WAVE_GROUPS_N, a_rows, STAGE_K),
                (
                    stage_groups * a_group_size,
                    WAVE_GROUPS_N * a_group_size,
                    a_group_size,
                    a_strides,
                    1,
                ),
            )
        )
        a_group_staging_view = fx.slice(
            a_lds_all, (None, group_row, group_col, None, None)
        )

    b_group_staging_view = None
    if fx.const_expr(not RIGHT_IN_REGISTERS):
        b_rows, b_strides = _b_lds_row_layout(GROUP_TILE_N, pitch, permute_rows)
        b_lds_all = lds.b.view(
            fx.make_layout(
                (LDS_STAGES, WAVE_GROUPS_M, WAVE_GROUPS_N, b_rows, STAGE_K),
                (
                    stage_groups * b_group_size,
                    WAVE_GROUPS_N * b_group_size,
                    b_group_size,
                    b_strides,
                    1,
                ),
            )
        )
        b_group_staging_view = fx.slice(
            b_lds_all, (None, group_row, group_col, None, None)
        )

    return a_group_staging_view, b_group_staging_view


def _b_word_view(tile, row, col, word_slot, swizzle_chunks):
    if fx.const_expr(swizzle_chunks):
        offset = fx.crd2idx((row, col + word_slot * 8), tile.layout)
        ptr = fx.get_iter(tile) + fx.get_scalar(offset)
    else:
        # Keep the column stride explicit for linear rows.
        rows = fx.slice(tile, (None, 0))
        offset = fx.crd2idx(row, rows.layout)
        ptr = fx.get_iter(tile) + fx.get_scalar(offset) + col + word_slot * 8
    return fx.make_view(ptr, fx.make_layout(8, 1))


@flyc.kernel
def _rdna3_nvfp4_wmma(
    a: fx.Tensor,
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    scale_table: fx.Tensor,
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
    LDS_STAGES: fx.Constexpr,
    RIGHT_CACHE_MODIFIER: fx.Constexpr,
    PACKED_STAGE_OFFSET: fx.Constexpr,
    LEFT_CACHE_MODIFIER: fx.Constexpr,
    LEFT_IN_REGISTERS: fx.Constexpr,
    RIGHT_IN_REGISTERS: fx.Constexpr,
    LDS_MODE: fx.Constexpr,
    GROUP_M: fx.Constexpr,
    SPLIT_K: fx.Constexpr,
    WORKGROUP_SPLIT_K: fx.Constexpr,
    PALETTE_IN_LDS: fx.Constexpr,
    PAIRED_WEIGHT_LOADS: fx.Constexpr,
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
            gpu.BarrierScope.Subgroup if WAVE_GROUPS > 1 else gpu.BarrierScope.Workgroup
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
    b_packed_buffer = fx.rocdl.make_buffer_tensor(b_packed, max_size=False)
    b_scale_buffer = fx.rocdl.make_buffer_tensor(b_scales, max_size=False)
    # A 64-channel × K64 block keeps all 16-weight scale groups contiguous.
    packed_groups = fx.flat_divide(b_packed_buffer, (1, 1, 1, 8))
    scale_groups = fx.flat_divide(b_scale_buffer, (1, 1, 1, 1))
    group_packed_copy = fx.make_copy_atom(
        fx.rocdl.BufferCopy64b(RIGHT_CACHE_MODIFIER),
        fx.Uint8,
    )
    group_scale_copy = fx.make_copy_atom(
        fx.rocdl.BufferCopy8b(RIGHT_CACHE_MODIFIER), fx.Uint8
    )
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
    groups_per_load = 1
    if fx.const_expr(
        PAIRED_WEIGHT_LOADS
        and not RIGHT_IN_REGISTERS
        and not HAS_N_TAIL
        and STAGE_K % (2 * NVFP4_GROUP_SIZE) == 0
        and k % (STAGE_K * K_UNROLL * SPLIT_K * WORKGROUP_SPLIT_K) == 0
    ):
        # Two K16 groups share one vector weight load and one scale load.
        groups_per_load = 2
        packed_pairs = fx.flat_divide(b_packed_buffer, (1, 1, 1, 16))
        scale_pairs = fx.flat_divide(b_scale_buffer, (1, 1, 1, 2))
        packed_pair_copy = fx.make_copy_atom(
            fx.rocdl.BufferCopy128b(RIGHT_CACHE_MODIFIER), fx.Uint8
        )
        scale_pair_copy = fx.make_copy_atom(
            fx.rocdl.BufferCopy16b(RIGHT_CACHE_MODIFIER), fx.Uint8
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
    tile_id = fx.block_idx.x // SPLIT_K
    split_id = fx.block_idx.x % SPLIT_K
    if fx.const_expr(GROUP_M == 1):
        block_row = tile_id // blocks_n
        block_col = tile_id % blocks_n
    else:
        group_size = GROUP_M * blocks_n
        first_row = (tile_id // group_size) * GROUP_M
        rows_left = blocks_m - first_row
        row_count = (rows_left < GROUP_M).select(rows_left, fx.Int32(GROUP_M))
        tile_in_group = tile_id % group_size
        block_row = first_row + tile_in_group % row_count
        block_col = tile_in_group // row_count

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
    copy_128b = fx.make_copy_atom(fx.UniversalCopy128b(), element_type)
    copy_16b = fx.make_copy_atom(fx.UniversalCopy16b(), element_type)

    # The first global A tile supplies the full-stage shape (GROUP_TILE_M, STAGE_K).
    # load_stage selects the actual source using block_row, group_row, and tile_k.
    a_block_model = fx.slice(a_block_tiles, (None, None, 0, 0))
    a_group_models = fx.flat_divide(a_block_model, (GROUP_TILE_M, STAGE_K))
    a_group_global_view = fx.slice(a_group_models, (None, None, 0, 0))

    shared = fx.SharedAllocator()
    a_group_staging_view, b_group_staging_view = _create_staging_views(
        GROUP_TILE_M,
        GROUP_TILE_N,
        STAGE_K,
        LDS_MODE,
        LDS_STAGES,
        LEFT_IN_REGISTERS,
        RIGHT_IN_REGISTERS,
        WAVE_GROUPS_M * WORKGROUP_SPLIT_K,
        WAVE_GROUPS_N,
        group_row * WORKGROUP_SPLIT_K + workgroup_split,
        group_col,
        element_type,
        shared,
    )
    a_group_model = a_group_global_view
    if fx.const_expr(not LEFT_IN_REGISTERS):
        a_group_model = _slice_stage(a_group_staging_view, 0, LDS_MODE, STAGE_K)

    thread_mma = mma.thr_slice(thread_id_in_wave_group)
    c_accum = thread_mma.make_fragment_C(c_group_view)
    ACCUMULATOR_VALUES = fx.size(c_accum.shape).to_py_value()
    c_accum.fill(0)

    # Copy A from global memory into the staging registers.
    staging_value_layout = fx.make_ordered_layout((1, 8), (1, 0))
    a_gmem_load = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b(LEFT_CACHE_MODIFIER), element_type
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
        # Cooperatively load contiguous K chunks for the padded A tile in LDS.
        a_staging_thread_layout = fx.make_ordered_layout(
            (THREADS_PER_GROUP // (STAGE_K // 8), STAGE_K // 8),
            (1, 0),
        )
        a_staging_copy_tile, a_staging_copy_tv = fx.make_layout_tv(
            a_staging_thread_layout, staging_value_layout
        )
        a_staging_thread_copy = fx.make_tiled_copy(
            copy_128b, a_staging_copy_tv, a_staging_copy_tile
        ).get_slice(thread_id_in_wave_group)
        a_staging_destination = a_staging_thread_copy.partition_D(a_group_model)
        a_staging_fragment = fx.make_fragment_like(a_staging_destination)
        a_global_thread_copy = fx.make_tiled_copy(
            a_gmem_load, a_staging_copy_tv, a_staging_copy_tile
        ).get_slice(thread_id_in_wave_group)

    a_global_destination = a_global_thread_copy.retile(a_staging_fragment)

    if fx.const_expr(not RIGHT_IN_REGISTERS):
        # Each lane stages whole scale blocks. Adjacent blocks of one column
        # are consecutive within a packed tile and in the stage's LDS layout.
        REPACKED_K_GROUPS = STAGE_K // NVFP4_GROUP_SIZE
        REPACKED_GROUPS = GROUP_TILE_N * REPACKED_K_GROUPS
        GROUPS_PER_WAVE_GROUP_LOAD = THREADS_PER_GROUP * groups_per_load
        LOADS_PER_THREAD = fx.ceildiv(REPACKED_GROUPS, GROUPS_PER_WAVE_GROUP_LOAD).value
        GROUPS_PER_THREAD = LOADS_PER_THREAD * groups_per_load
        repacked_words = fx.make_rmem_tensor(2 * GROUPS_PER_THREAD, fx.Uint32)
        repacked_scales = fx.make_rmem_tensor(GROUPS_PER_THREAD, fx.Uint8)

    # MMA copies for A and B.
    # Explicit 128-bit reads keep the composed layout vectorized.
    swizzle_chunks = _uses_chunk_swizzle(LDS_MODE, STAGE_K)
    read_a = copy_128b if swizzle_chunks and not LEFT_IN_REGISTERS else copy_16b
    read_b = copy_128b if swizzle_chunks and not RIGHT_IN_REGISTERS else copy_16b
    a_group_staging_tiled = fx.flat_divide(a_group_model, (GROUP_TILE_M, MMA_K))
    a_group_staging_mma_initial_view = fx.slice(
        a_group_staging_tiled, (None, None, 0, 0)
    )
    # WMMA consumes one MMA_K step at a time.
    a_r_tile = thread_mma.make_fragment_A(a_group_staging_mma_initial_view)
    if fx.const_expr(LEFT_IN_REGISTERS):
        # Divide the three fragment axes into three inner and three outer axes.
        # For example, (16, 2, 2) becomes (16, 2, 1, 1, 1, 2) for two K steps.
        a_compute_tiled = fx.flat_divide(
            a_compute_fragment, (MMA_K, GROUP_TILE_M // (MMA_M * WAVES_M), 1)
        )
        a_r_destination = a_r_tile
    else:
        a_lds2reg_thread_copy = fx.make_tiled_copy_A(read_a, mma).get_slice(
            thread_id_in_wave_group
        )
        a_r_destination = a_lds2reg_thread_copy.retile(a_r_tile)

    if fx.const_expr(RIGHT_IN_REGISTERS):
        # A typed shape model gives the WMMA register layout of (N,K).
        b_group_model = fx.make_view(
            fx.get_iter(a_group_model),
            fx.make_layout((GROUP_TILE_N, STAGE_K), (1, GROUP_TILE_N)),
        )
        b_stage_model = fx.flat_divide(b_group_model, (GROUP_TILE_N, MMA_K))
        b_r_tile = thread_mma.make_fragment_B(
            fx.slice(b_stage_model, (None, None, 0, 0))
        )
        b_r_destination = b_r_tile
        b_compute_fragment = thread_mma.make_fragment_B(b_group_model)
        B_COLUMNS_PER_THREAD = GROUP_TILE_N // (MMA_N * WAVES_N)
        B_REGISTER_SCALE_SLOTS = STAGE_K // NVFP4_GROUP_SIZE
        b_register_codes = fx.make_rmem_tensor(
            (STAGE_K // 8) * B_COLUMNS_PER_THREAD, fx.Uint32
        )
        b_register_scale_bytes = fx.make_rmem_tensor(
            B_REGISTER_SCALE_SLOTS * B_COLUMNS_PER_THREAD, fx.Uint8
        )
        b_compute_tiled = fx.flat_divide(
            b_compute_fragment, (MMA_K, B_COLUMNS_PER_THREAD, 1)
        )
        # gfx11 WMMA duplicates each lane's B column in the other half-wave.
        wave_n = thread_id_in_wave_group // 32 // WAVES_M
        b_first_column = output_group_col * GROUP_TILE_N + wave_n * MMA_N
        b_first_column = b_first_column + thread_id_in_wave_group % MMA_N
    else:
        b_group_model = _slice_stage(b_group_staging_view, 0, LDS_MODE, STAGE_K)
        b_group_staging_tiled = fx.flat_divide(b_group_model, (GROUP_TILE_N, MMA_K))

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

    def copy_repacked_group(column, k_group, packed_bytes, scale_byte):
        packed_source = fx.slice(
            packed_groups,
            (0, 0, 0, None, column // 64, k_group // 4, column % 64, k_group % 4),
        )
        scale_source = fx.slice(
            scale_groups,
            (0, 0, 0, None, column // 64, k_group // 4, column % 64, k_group % 4),
        )
        fx.copy(group_packed_copy, packed_source, packed_bytes)
        fx.copy(group_scale_copy, scale_source, scale_byte)

    def load_repacked_group(column, k_group):
        packed_bytes = fx.make_rmem_tensor(NVFP4_GROUP_SIZE // 2, fx.Uint8)
        scale_byte = fx.make_rmem_tensor(1, fx.Uint8)
        if fx.const_expr(HAS_N_TAIL or HAS_K_TAIL):
            packed_bytes.fill(0)
            scale_byte.fill(0)
            if (column < n) & (k_group < SCALE_ROWS):
                copy_repacked_group(column, k_group, packed_bytes, scale_byte)
        else:
            copy_repacked_group(column, k_group, packed_bytes, scale_byte)
        return packed_bytes.load().bitcast(fx.Uint32), fx.Uint8(scale_byte[0])

    def load_repacked_registers(tile_k):
        for column_slot in fx.range_constexpr(B_COLUMNS_PER_THREAD):
            column = b_first_column + column_slot * MMA_N * WAVES_N
            for scale_slot in fx.range_constexpr(B_REGISTER_SCALE_SLOTS):
                words, scale = load_repacked_group(
                    column, tile_k * B_REGISTER_SCALE_SLOTS + scale_slot
                )
                slot = column_slot * B_REGISTER_SCALE_SLOTS + scale_slot
                b_register_codes[2 * slot] = words[0]
                b_register_codes[2 * slot + 1] = words[1]
                b_register_scale_bytes[slot] = scale

    def load_packed_bits(ptr, lane_offset, stage_offset, bits):
        result_type = ir.IntegerType.get_signless(bits)
        return llvm.call_intrinsic(
            result_type,
            f"llvm.amdgcn.raw.ptr.buffer.load.i{bits}",
            [
                fx.rocdl.get_buffer_rsrc(ptr),
                fx.Int32(lane_offset).ir_value(),
                fx.Int32(stage_offset).ir_value(),
                fx.Int32(RIGHT_CACHE_MODIFIER).ir_value(),
            ],
            [],
            [],
        )

    def copy_scalar_stage(tile_k, group_in_stage, packed_bytes, scale_bytes, pair):
        # Each packed N64 x K64 tile contains 256 K16 scale groups.
        n_tiles_per_block = 64 // GROUP_TILE_N
        col_block = output_group_col // n_tiles_per_block
        local_columns = output_group_col % n_tiles_per_block * GROUP_TILE_N
        stage_groups = (
            col_block * fx.ceildiv(SCALE_ROWS, 4).value + tile_k
        ) * 256 + local_columns * 4
        if fx.const_expr(pair):
            packed_bits = 128
            scale_bits = 16
        else:
            packed_bits = 64
            scale_bits = 8
        packed = load_packed_bits(
            fx.get_iter(b_packed_buffer),
            group_in_stage * 8,
            stage_groups * 8,
            packed_bits,
        )
        scales = load_packed_bits(
            fx.get_iter(b_scale_buffer), group_in_stage, stage_groups, scale_bits
        )
        vec_type = ir.VectorType.get([packed_bits // 8], ir.IntegerType.get_signless(8))
        packed_bytes.store(fx.Vector(llvm.bitcast(vec_type, packed), dtype=fx.Uint8))
        if fx.const_expr(pair):
            scale_bytes[0] = fx.Uint16(scales).to(fx.Uint8)
            scale_bytes[1] = (fx.Uint16(scales) >> fx.Uint16(8)).to(fx.Uint8)
        else:
            scale_bytes[0] = fx.Uint8(scales)

    b_lane = thread_id_in_wave_group
    if fx.const_expr(LDS_MODE == "swizzle" and STAGE_K == 128):
        # K128 stores wrap around the banks within a row. Flip lane bit 3
        # on alternate groups of four producers (two for paired loads).
        # Use the same permutation for the global load and the LDS store.
        b_lane = b_lane ^ ((b_lane & (4 // groups_per_load)) * (2 * groups_per_load))

    def load_tiled_stage(tile_k, repacked_words, repacked_scales):
        for load in fx.range_constexpr(LOADS_PER_THREAD):
            group_id = (b_lane + load * THREADS_PER_GROUP) * groups_per_load
            local_column = group_id // REPACKED_K_GROUPS
            local_k_group = group_id % REPACKED_K_GROUPS
            column = output_group_col * GROUP_TILE_N + local_column
            k_group = tile_k * REPACKED_K_GROUPS + local_k_group
            valid = (
                True
                if REPACKED_GROUPS % GROUPS_PER_WAVE_GROUP_LOAD == 0
                else group_id < REPACKED_GROUPS
            )
            if valid:
                slot = load * groups_per_load
                if fx.const_expr(PACKED_STAGE_OFFSET):
                    packed = fx.make_rmem_tensor(8 * groups_per_load, fx.Uint8)
                    scales = fx.make_rmem_tensor(groups_per_load, fx.Uint8)
                    copy_scalar_stage(
                        tile_k, group_id, packed, scales, groups_per_load == 2
                    )
                    words = packed.load().bitcast(fx.Uint32)
                    for word in fx.range_constexpr(2 * groups_per_load):
                        repacked_words[2 * slot + word] = words[word]
                    for i in fx.range_constexpr(groups_per_load):
                        repacked_scales[slot + i] = scales[i]
                elif fx.const_expr(groups_per_load == 2):
                    coord = (
                        0,
                        0,
                        0,
                        None,
                        column // 64,
                        k_group // 4,
                        column % 64,
                        k_group % 4 // 2,
                    )
                    packed = fx.make_rmem_tensor(16, fx.Uint8)
                    scales = fx.make_rmem_tensor(2, fx.Uint8)
                    fx.copy(packed_pair_copy, fx.slice(packed_pairs, coord), packed)
                    fx.copy(scale_pair_copy, fx.slice(scale_pairs, coord), scales)
                    words = packed.load().bitcast(fx.Uint32)
                    for word in fx.range_constexpr(4):
                        repacked_words[2 * slot + word] = words[word]
                    repacked_scales[slot] = scales[0]
                    repacked_scales[slot + 1] = scales[1]
                else:
                    words, scale = load_repacked_group(column, k_group)
                    repacked_words[2 * slot] = words[0]
                    repacked_words[2 * slot + 1] = words[1]
                    repacked_scales[slot] = scale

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

    palette_buffer = fx.rocdl.make_buffer_tensor(scale_table, max_size=False)
    palettes = fx.flat_divide(palette_buffer, (1, 4))
    palette_copy = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Int32)

    if fx.const_expr(PALETTE_IN_LDS):
        PALETTE_ROWS = 256
        palette_storage = shared.allocate(
            fx.Array[fx.Int32, PALETTE_ROWS * 4, 16]
        ).peek()
        palette_lds_view = palette_storage.view(
            fx.make_layout((PALETTE_ROWS, 4), (4, 1))
        )
        palette_lds_copy = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)

        def copy_palette_row(row):
            values = fx.make_rmem_tensor(4, fx.Int32)
            fx.copy(palette_copy, fx.slice(palettes, (0, None, row, 0)), values)
            fx.copy(palette_lds_copy, values, fx.slice(palette_lds_view, (row, None)))

        def populate_palette():
            block_threads = THREADS_PER_GROUP * WAVE_GROUPS * WORKGROUP_SPLIT_K
            for batch in fx.range_constexpr(
                fx.ceildiv(PALETTE_ROWS, block_threads).value
            ):
                row = fx.thread_idx.x + batch * block_threads
                if fx.const_expr(PALETTE_ROWS % block_threads):
                    if row < PALETTE_ROWS:
                        copy_palette_row(row)
                else:
                    copy_palette_row(row)

    def load_palette_row(scale_byte):
        # Preserve the unsigned byte index for signed E4M3 scales.
        row = fx.Int32(scale_byte) & 255
        palette = fx.make_rmem_tensor(4, fx.Int32)
        if fx.const_expr(PALETTE_IN_LDS):
            fx.copy(palette_lds_copy, fx.slice(palette_lds_view, (row, None)), palette)
        else:
            fx.copy(palette_copy, fx.slice(palettes, (0, None, row, 0)), palette)
        lo0, lo1 = fx.Uint32(palette[0]), fx.Uint32(palette[1])
        hi0, hi1 = fx.Uint32(palette[2]), fx.Uint32(palette[3])
        return lo0, lo1, hi0, hi1

    def publish_tiled_stage(tile_k, stage):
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
                    slot = load * groups_per_load + group
                    lo0, lo1, hi0, hi1 = load_palette_row(repacked_scales[slot])
                    valid_k = None
                    if fx.const_expr(HAS_K_TAIL or HAS_EMPTY_K_STAGES):
                        k_group = (
                            tile_k * REPACKED_K_GROUPS + group_id % REPACKED_K_GROUPS
                        )
                        valid_k = k_group < SCALE_ROWS
                    # The scale row supplies both eight-weight words of this group.
                    for word_slot in fx.range_constexpr(2):
                        word = fx.Uint32(repacked_words[2 * slot + word_slot])
                        decoded = decode_palette_word(
                            word, lo0, lo1, hi0, hi1, element_type, valid_k
                        )
                        row = group_id // REPACKED_K_GROUPS
                        col = (group_id % REPACKED_K_GROUPS) * NVFP4_GROUP_SIZE
                        tile = _slice_stage(
                            b_group_staging_view, stage, LDS_MODE, STAGE_K
                        )
                        destination = _b_word_view(
                            tile, row, col, word_slot, swizzle_chunks
                        )
                        fx.copy(copy_128b, decoded, destination)

    def publish_b_registers(tile_k):
        for column_slot in fx.range_constexpr(B_COLUMNS_PER_THREAD):
            for scale_slot in fx.range_constexpr(B_REGISTER_SCALE_SLOTS):
                scale_byte = fx.Uint8(
                    b_register_scale_bytes[
                        column_slot * B_REGISTER_SCALE_SLOTS + scale_slot
                    ]
                ).to(fx.Int32)
                lo0, lo1, hi0, hi1 = load_palette_row(scale_byte)
                for chunk_in_scale in fx.range_constexpr(NVFP4_GROUP_SIZE // 8):
                    chunk = scale_slot * (NVFP4_GROUP_SIZE // 8) + chunk_in_scale
                    word = fx.Uint32(
                        b_register_codes[column_slot * (STAGE_K // 8) + chunk]
                    )
                    valid_k = None
                    if fx.const_expr(HAS_K_TAIL or HAS_EMPTY_K_STAGES):
                        valid_k = tile_k * STAGE_K + chunk * 8 < k
                    decoded = decode_palette_word(
                        word, lo0, lo1, hi0, hi1, element_type, valid_k
                    )
                    for value_id in fx.range_constexpr(8):
                        local_k = chunk * 8 + value_id
                        b_compute_fragment[
                            (local_k % MMA_K, column_slot, local_k // MMA_K)
                        ] = decoded[value_id]

    def publish_stage(tile_k, stage):
        if fx.const_expr(LEFT_IN_REGISTERS):
            # Make the prefetched A stage current within each lane. This frees
            # the staging registers for the next global load.
            fx.copy(copy_16b, a_staging_fragment, a_compute_fragment)
        else:
            fx.copy(
                copy_128b,
                a_staging_fragment,
                a_staging_thread_copy.partition_D(
                    _slice_stage(a_group_staging_view, stage, LDS_MODE, STAGE_K)
                ),
            )
        if fx.const_expr(RIGHT_IN_REGISTERS):
            publish_b_registers(tile_k)
        else:
            publish_tiled_stage(tile_k, stage)
        lds_barrier()

    def compute_stage(stage):
        if fx.const_expr(not LEFT_IN_REGISTERS):
            a_tiled = fx.flat_divide(
                _slice_stage(a_group_staging_view, stage, LDS_MODE, STAGE_K),
                (GROUP_TILE_M, MMA_K),
            )
        if fx.const_expr(not RIGHT_IN_REGISTERS):
            b_tiled = fx.flat_divide(
                _slice_stage(b_group_staging_view, stage, LDS_MODE, STAGE_K),
                (GROUP_TILE_N, MMA_K),
            )
        for inner_k in fx.range_constexpr(STAGE_K // MMA_K):
            if fx.const_expr(LEFT_IN_REGISTERS):
                # Keep the three inner axes that match a_r_tile. The outer
                # register-slot and M axes have one tile each, so only K varies.
                # The copy below moves this chunk into a_r_tile within the lane.
                a_source = fx.slice(a_compute_tiled, (None, None, None, 0, 0, inner_k))
            else:
                a_mma_view = fx.slice(a_tiled, (None, None, 0, inner_k))
                a_source = a_lds2reg_thread_copy.partition_S(a_mma_view)
            if fx.const_expr(RIGHT_IN_REGISTERS):
                b_source = fx.slice(b_compute_tiled, (None, None, None, 0, 0, inner_k))
            else:
                b_mma_view = fx.slice(b_tiled, (None, None, 0, inner_k))
                b_source = b_lds2reg_thread_copy.partition_S(b_mma_view)
            fx.copy(read_a, a_source, a_r_destination)
            fx.copy(read_b, b_source, b_r_destination)
            fx.gemm(mma_atom, c_accum, a_r_tile, b_r_tile, c_accum)

    # Prime one stage, then prefetch the next stage before consuming the current one.
    # Equal ceiling-counted slots cover K once. Surplus stages load zeros.
    tiles_per_split = fx.ceildiv(k, STAGE_K * SPLIT_K * WORKGROUP_SPLIT_K).value
    initial_tile_k = (split_id * WORKGROUP_SPLIT_K + workgroup_split) * tiles_per_split
    if fx.const_expr(PALETTE_IN_LDS):
        populate_palette()
    load_stage(initial_tile_k)
    if fx.const_expr(PALETTE_IN_LDS):
        fx.barrier(address_spaces=lds_address_spaces, scope=gpu.BarrierScope.Workgroup)
    publish_stage(initial_tile_k, 0)

    def advance(next_tile_k, step):
        load_stage(next_tile_k)
        compute_stage(step % LDS_STAGES)
        # With two slots the publication barrier also protects the previous
        # slot from reuse. One slot needs a separate read-before-write fence.
        if fx.const_expr(LDS_STAGES == 1):
            lds_barrier()
        publish_stage(next_tile_k, (step + 1) % LDS_STAGES)

    last = tiles_per_split - 1
    full_groups, tail_stages = divmod(last, K_UNROLL)
    for group_k in range(full_groups):
        for step in fx.range_constexpr(K_UNROLL):
            next_tile_k = initial_tile_k + group_k * K_UNROLL + step + 1
            # Whole cycles use constant offsets. Odd unrolls alternate slots
            # across loop iterations without duplicating the loop body.
            if fx.const_expr(K_UNROLL % LDS_STAGES == 0):
                advance(next_tile_k, step)
            else:
                advance(next_tile_k, group_k * K_UNROLL + step)
    for tail in fx.range_constexpr(tail_stages):
        current = full_groups * K_UNROLL + tail
        advance(initial_tile_k + full_groups * K_UNROLL + tail + 1, current)

    compute_stage(last % LDS_STAGES)
    lds_barrier()

    def store_output():
        c_registers = fx.make_rmem_tensor(c_accum.layout, element_type)
        for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
            c_registers[slot] = c_accum[slot].to(element_type)
        # The MMA C plan stores into this group's selected output view.
        gmem_store_16b = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), element_type)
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

    if fx.const_expr(shared.allocated_bytes > 64 * 1024):
        raise ValueError("NVFP4 WMMA workgroup exceeds 64 KiB of LDS")


@flyc.jit
def _launch_nvfp4_wmma(
    a: fx.Tensor,
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    scale_table: fx.Tensor,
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
    LDS_STAGES: fx.Constexpr,
    RIGHT_CACHE_MODIFIER: fx.Constexpr,
    PACKED_STAGE_OFFSET: fx.Constexpr,
    LEFT_CACHE_MODIFIER: fx.Constexpr,
    LEFT_IN_REGISTERS: fx.Constexpr,
    RIGHT_IN_REGISTERS: fx.Constexpr,
    LDS_MODE: fx.Constexpr,
    GROUP_M: fx.Constexpr,
    SPLIT_K: fx.Constexpr,
    WORKGROUP_SPLIT_K: fx.Constexpr,
    PALETTE_IN_LDS: fx.Constexpr,
    PAIRED_WEIGHT_LOADS: fx.Constexpr,
):
    m = fx.get_scalar(a.shape[0])
    WAVE_GROUPS = WAVE_GROUPS_M * WAVE_GROUPS_N
    BLOCK_M = GROUP_TILE_M * WAVE_GROUPS_M
    BLOCK_N = GROUP_TILE_N * WAVE_GROUPS_N
    THREADS_PER_GROUP = 32 * WAVES_M * WAVES_N
    THREADS_PER_BLOCK = THREADS_PER_GROUP * WAVE_GROUPS * WORKGROUP_SPLIT_K
    _rdna3_nvfp4_wmma(
        a,
        b_packed,
        b_scales,
        scale_table,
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
        LDS_STAGES=LDS_STAGES,
        RIGHT_CACHE_MODIFIER=RIGHT_CACHE_MODIFIER,
        PACKED_STAGE_OFFSET=PACKED_STAGE_OFFSET,
        LEFT_CACHE_MODIFIER=LEFT_CACHE_MODIFIER,
        LEFT_IN_REGISTERS=LEFT_IN_REGISTERS,
        RIGHT_IN_REGISTERS=RIGHT_IN_REGISTERS,
        LDS_MODE=LDS_MODE,
        GROUP_M=GROUP_M,
        SPLIT_K=SPLIT_K,
        WORKGROUP_SPLIT_K=WORKGROUP_SPLIT_K,
        PALETTE_IN_LDS=PALETTE_IN_LDS,
        PAIRED_WEIGHT_LOADS=PAIRED_WEIGHT_LOADS,
    ).launch(
        grid=(
            fx.ceildiv(m, BLOCK_M) * fx.ceildiv(n, BLOCK_N) * SPLIT_K,
            1,
            1,
        ),
        block=(THREADS_PER_BLOCK, 1, 1),
        stream=stream,
    )


def packed_wmma(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    table: torch.Tensor,
    out: torch.Tensor,
    config: NvFp4GemmConfig,
) -> None:
    m, k = x.shape
    n = out.shape[1]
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
    stream = fx.Stream(torch.cuda.current_stream(x.device))
    key = (x.device, x.dtype, n, k, x.stride(0), config)
    compiled = _compiled_wmmas.get(key)
    if compiled is not None:
        compiled(x, weight, scales, table, out, partials, counters, n, k, stream)
        return

    # A compiled callable skips FlyDSL's Python tracing. M and scratch lengths
    # stay dynamic so layers with the same projection can share the callable.
    args = [
        flyc.from_torch_tensor(tensor, use_32bit_stride=True)
        for tensor in (x, weight, scales, table, out)
    ]
    args[0].mark_shape_dynamic(0)
    args[4].mark_shape_dynamic(0)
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
        LDS_STAGES=config.lds_stages,
        RIGHT_CACHE_MODIFIER=config.right_cache_modifier,
        PACKED_STAGE_OFFSET=config.packed_stage_offset,
        LEFT_CACHE_MODIFIER=config.left_cache_modifier,
        LEFT_IN_REGISTERS=config.left_in_registers,
        RIGHT_IN_REGISTERS=config.right_in_registers,
        LDS_MODE=config.lds_mode,
        GROUP_M=config.traversal_group_m,
        SPLIT_K=config.split_k,
        WORKGROUP_SPLIT_K=config.workgroup_split_k,
        PALETTE_IN_LDS=config.palette_in_lds,
        PAIRED_WEIGHT_LOADS=config.paired_weight_loads,
    )
    if compiled is not None:
        _compiled_wmmas[key] = compiled
