# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fused NVFP4 decode and wave32 FP8 WMMA on RDNA 4."""

from collections.abc import Callable
from dataclasses import astuple
from functools import lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm, scf

from .config_selector import interleave_local_k
from .types import NVFP4_GROUP_SIZE, NvFp4GemmConfig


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


def _scale_value(word, byte=0):
    return fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type,
            "llvm.amdgcn.cvt.f32.fp8",
            [word.ir_value(), fx.Int32(byte).ir_value()],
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


def _stage_layout(tile, mode, width, vector=8):
    if fx.const_expr(not _uses_xor(mode, width)):
        return tile
    bits = _chunk_bits(width)
    # XOR whole copy atoms within each 128-byte span.
    if fx.const_expr(vector == 16):
        xor = fx.static(fx.SwizzleType.get(bits - 1, 4, 3))
    else:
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


def _short_qkv(config, n, k):
    return (
        config.group_tile_m == 64
        and config.group_tile_n == 64
        and config.stage_k == 128
        and config.waves_per_group_n == 4
        and config.right_cache_modifier == 5
        and 4096 < n < 8192
        and k == 2048
    )


def _packed_lds_scales(config, n, k, fence):
    """Use aligned words for four K16 scales on selected WMMA tiles."""
    if config.group_tile_m == 128:
        return fence == "pair"
    if config.group_tile_m != 64 or config.right_in_registers:
        return False
    if config.workgroup_split_k == 2:
        return (
            fence == "scale" and config.stage_k == 64 and 6144 < n <= 7168 and k >= 3072
        )
    if config.stage_k != 128 or config.group_tile_n != 64:
        return False
    if config.waves_per_group_n == 2:
        return fence == "pair"
    # Match the cache policies for a single row tile.
    if _short_qkv(config, n, k):
        return True
    if config.right_cache_modifier != (5 if n >= 24576 else 1):
        return False
    if config.split_k == 2:
        return k >= 6144
    return 3072 <= k <= 8192 and (5120 < n <= 12288 or n >= 24576)


def _fence_wmma(config, n, k):
    """Choose the scheduling boundary within a K16 step at compile time."""
    # Keep two K16 steps together on full-height, unsplit QKV and MLP tiles.
    if (
        config.group_tile_m == 128
        and config.group_tile_n == 64
        and config.stage_k == 128
        and config.split_k == 1
        and config.right_cache_modifier == 5
        and (
            (6144 <= n <= 8192 and 3840 <= k <= 4352)
            or (n > 8192 and 3072 <= k <= 5120)
        )
    ):
        return "pair"
    if config.right_cache_modifier != 1 or config.split_k != 1:
        return None
    rows = config.group_tile_m
    if rows == 64 and config.workgroup_split_k == 2:
        return "scale"
    if config.stage_k != 128 or config.group_tile_n != 64:
        return None
    if rows in (32, 48) and 5120 <= n <= 8192 and 3840 <= k <= 8192:
        return "wmma"
    if rows == 64:
        if n == 8192 and config.waves_per_group_m == 2:
            if k % 2048 or (k >= 14336 and k % 8192):
                return "pair"
        elif 5120 < n <= 12288 and 4096 <= k <= 8192 and k % 1024 == 0:
            return "read"
    return None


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
        (rows, cols, depth, waves_m, waves_n)
        in (
            (80, 64, 128, 1, 4),
            (96, 64, 128, 2, 2),
            (128, 64, 128, 2, 2),
            (256, 64, 128, 4, 2),
        )
        and unroll == 1
        and not reg_a
        and buffers == 1
    )


@flyc.jit
def _wmma_tile(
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
    params: fx.Constexpr,
    block_index,
    shared: fx.Constexpr,
):
    config = NvFp4GemmConfig(*params)
    GROUP_TILE_M = config.group_tile_m
    GROUP_TILE_N = config.group_tile_n
    STAGE_K = config.stage_k
    WAVES_M = config.waves_per_group_m
    WAVES_N = config.waves_per_group_n
    WAVE_GROUPS_M = config.wave_groups_m
    WAVE_GROUPS_N = config.wave_groups_n
    K_UNROLL = config.k_unroll
    RIGHT_CACHE_MODIFIER = config.right_cache_modifier
    LEFT_CACHE_MODIFIER = config.left_cache_modifier
    LEFT_IN_REGISTERS = config.left_in_registers
    RIGHT_IN_REGISTERS = config.right_in_registers
    LDS_MODE = config.lds_mode
    GROUP_M = config.traversal_group_m
    SPLIT_K = config.split_k
    WORKGROUP_SPLIT_K = config.workgroup_split_k
    LDS_BUFFERS = config.lds_buffers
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
    block_coords = fx.idx2crd(block_index, block_layout)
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

    # KV-A shares the K128 stage across four row waves during conversion.
    wide_a = (
        not LEFT_IN_REGISTERS
        and LDS_MODE == "swizzle"
        and STAGE_K == 128
        and not HAS_K_TAIL
        and not HAS_N_TAIL
        and (
            (GROUP_TILE_M, WAVES_M, WAVES_N) == (256, 4, 2)
            or (
                (WAVES_M, WAVES_N) == (2, 2)
                and (GROUP_TILE_M == 64 or (n >= 4096 and n % 4096 != 0))
            )
        )
    )
    a_width = 16 if wide_a else 8
    if fx.const_expr(not LEFT_IN_REGISTERS):
        a_group_staging_view = _stage_layout(
            a_group_staging_view, LDS_MODE, STAGE_K, a_width
        )
    if fx.const_expr(not RIGHT_IN_REGISTERS):
        b_group_staging_view = _stage_layout(b_group_staging_view, LDS_MODE, STAGE_K)

    thread_mma = mma.thr_slice(thread_id_in_wave_group)
    c_accum = thread_mma.make_fragment_C(c_group_view)
    ACCUMULATOR_VALUES = fx.size(c_accum.shape).to_py_value()
    c_accum.fill(0)

    # Copy A from global memory into the staging registers.
    staging_value_layout = fx.make_ordered_layout((1, a_width), (1, 0))
    a_gmem_load = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b(LEFT_CACHE_MODIFIER)
        if wide_a
        else fx.rocdl.BufferCopy64b(LEFT_CACHE_MODIFIER),
        element_type,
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
        a_store = fx.make_copy_atom(fx.UniversalCopy(8 * a_width), element_type)
        chunks = STAGE_K // a_width
        a_staging_thread_layout = fx.make_ordered_layout(
            (THREADS_PER_GROUP // chunks, chunks),
            (1, 0),
        )
        a_staging_copy_tile, a_staging_copy_tv = fx.make_layout_tv(
            a_staging_thread_layout, staging_value_layout
        )
        a_staging_thread_copy = fx.make_tiled_copy(
            a_store, a_staging_copy_tv, a_staging_copy_tile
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

    # Each K64 panel has four contiguous scale bytes for a column.
    packed_scale = (
        GROUP_TILE_M == 32
        and STAGE_K == 64
        and RIGHT_CACHE_MODIFIER == 1
        and k == 2048
        and 4608 <= n <= 12288
        and not HAS_N_TAIL
    )

    def load_repacked_registers(tile_k):
        half = thread_id_in_wave_group % 32 // 16
        for column_slot in fx.range_constexpr(B_COLUMNS_PER_THREAD):
            column = (
                output_group_col * GROUP_TILE_N
                + b_first_column
                + column_slot * MMA_N * WAVES_N
            )
            if fx.const_expr(packed_scale):
                vec = fx.slice(scale_global_view, (column, (None, tile_k), 0))
                four = fx.make_fragment_like(vec)
                fx.copy(half_load, vec, four)
                for r in fx.range_constexpr(4):
                    b_register_scale_bytes[column_slot * 4 + r] = four[r]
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
                    if fx.const_expr(not packed_scale):
                        fx.copy(scale_atom, scale_source, scale)
                b_register_codes[slot] = word.load().bitcast(fx.Uint32)[0]
                if fx.const_expr(not packed_scale):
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
                a_store,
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

    # These compiler fences leave wave synchronization to the LDS barriers.
    fence = _fence_wmma(config, n, k)
    # Reverse independent updates within each eight-register fragment.
    reverse_fragment = _short_qkv(config, n, k) or (
        RIGHT_CACHE_MODIFIER == 1
        and (
            GROUP_TILE_M,
            STAGE_K,
            WAVES_N,
            K_UNROLL,
        )
        == (64, 64, 4, 2)
    )

    # On 128-row tiles, read each word on demand to shorten its lifetime.
    packed_lds = _packed_lds_scales(config, n, k, fence)
    preload = packed_lds and GROUP_TILE_M == 64 and B_COLUMNS_PER_THREAD > 1
    words_per_column = REPACKED_K_GROUPS // 4

    def compute_stage(buffer):
        if fx.const_expr(packed_lds):
            scale_base = (
                fx.get_iter(scale_stage)
                + (staging_group + buffer * groups_per_slot) * scale_count
            )
        if fx.const_expr(preload):
            scale_words = fx.make_rmem_tensor(
                B_COLUMNS_PER_THREAD * words_per_column, fx.Int32
            )
            for col in fx.range_constexpr(B_COLUMNS_PER_THREAD):
                column = b_first_column + col * MMA_N * WAVES_N
                view = fx.make_view(
                    scale_base + column * REPACKED_K_GROUPS,
                    fx.make_layout(REPACKED_K_GROUPS, 1),
                )
                packed = view.load().bitcast(fx.Int32)
                for w in fx.range_constexpr(words_per_column):
                    scale_words[col * words_per_column + w] = packed[w]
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
            if fx.const_expr(
                (fence == "pair" and inner_k % 2 == 1)
                or (fence == "read" and inner_k + 1 < STAGE_K // MMA_K)
            ):
                fx.rocdl.sched_barrier(0)
            for col in fx.range_constexpr(B_COLUMNS_PER_THREAD):
                column = b_first_column + col * MMA_N * WAVES_N
                if fx.const_expr(packed_lds):
                    if fx.const_expr(preload):
                        word = scale_words[col * words_per_column + inner_k // 4]
                    else:
                        offset = column * REPACKED_K_GROUPS + (inner_k // 4) * 4
                        view = fx.make_view(scale_base + offset, fx.make_layout(4, 1))
                        word = view.load().bitcast(fx.Int32)[0]
                    block_scale = _scale_value(fx.Int32(word), inner_k % 4)
                else:
                    if fx.const_expr(RIGHT_IN_REGISTERS):
                        byte = current_scales[col * REPACKED_K_GROUPS + inner_k]
                    else:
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
                if fx.const_expr(fence == "wmma"):
                    fx.rocdl.sched_barrier(0)
                for index in fx.range_constexpr(slots_per_column):
                    item = index ^ 7 if reverse_fragment else index
                    slot = col * slots_per_column + item
                    c_accum[slot] = fx.Float32(
                        llvm.intr_fma(
                            piece[item].ir_value(),
                            block_scale.ir_value(),
                            c_accum[slot].ir_value(),
                        )
                    )

            if fx.const_expr(fence == "scale"):
                fx.rocdl.sched_barrier(0)

    # Prime one stage, then prefetch the next stage before consuming the current one.
    # Equal ceiling-counted slots cover K once. Surplus stages load zeros.
    tiles_per_split = fx.ceildiv(k, STAGE_K * SPLIT_K * WORKGROUP_SPLIT_K).value
    # Interleaved splits read adjacent K stages. LDS slots always advance
    # by one local stage, independently of the distance between reads.
    striped = SPLIT_K == 2 and GROUP_TILE_M in (48, 64) and WORKGROUP_SPLIT_K == 1
    interleaved = striped or interleave_local_k(n, k, config)
    stage_stride = SPLIT_K * WORKGROUP_SPLIT_K if interleaved else 1
    partition = split_id * WORKGROUP_SPLIT_K + workgroup_split
    initial_tile_k = partition if interleaved else partition * tiles_per_split
    load_stage(initial_tile_k)
    publish_stage(0)

    def advance(relative_tile, slot_tile):
        load_stage(initial_tile_k + relative_tile * stage_stride)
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

    def output_scale_view():
        coordinates = fx.make_view(
            fx.make_int_tuple((0, 0)),
            fx.make_identity_layout((GROUP_TILE_M, GROUP_TILE_N)),
        )
        rows = thread_mma.partition_C(coordinates)
        # The bounded descriptor supplies zero for lanes past the last token.
        row_buffer = fx.rocdl.make_buffer_tensor(token_scales, max_size=False)
        return rows, row_buffer

    # Striped partitions can overlap the token reads with the last stage.
    # A lane owns eight contiguous rows in each WMMA output fragment.
    if fx.const_expr(striped):
        early_factor = _load_multiplier(tensor_factor)
        rows, row_buffer = output_scale_view()
        scale_iter = fx.get_iter(row_buffer)
        load_scale = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.Float32)
        scale = fx.make_rmem_tensor(2, fx.Float32)
        row_values = fx.make_rmem_tensor(ACCUMULATOR_VALUES, fx.Float32)
        for group in fx.range_constexpr(ACCUMULATOR_VALUES // 2):
            row = output_group_row * GROUP_TILE_M + fx.get_scalar(rows[group * 2][0])
            src = fx.make_view(scale_iter + row, fx.make_layout(2, 1))
            fx.copy(load_scale, src, scale)
            for j in fx.range_constexpr(2):
                row_values[group * 2 + j] = scale[j]

    # Drain the last published stage.
    compute_stage(_lds_slot(tiles_per_split - 1, LDS_BUFFERS))
    # No later stage writes to LDS. Skip the final scheduling barrier
    # on the five-fragment wave and selected four-fragment grids.
    skip_barrier = GROUP_TILE_M == 80 or (
        (GROUP_TILE_M, STAGE_K, WAVES_M, WAVES_N, SPLIT_K) == (64, 128, 1, 4, 1)
        and 5120 < n <= 14336
        and (k >= 4096 or n > 12288)
        and k % 512 == 0
    )
    if fx.const_expr(not skip_barrier):
        lds_barrier()

    def store_output():
        if fx.const_expr(striped):
            factor = early_factor
        else:
            factor = _load_multiplier(tensor_factor)
            rows, row_buffer = output_scale_view()
            scales_by_row = fx.flat_divide(
                fx.make_view(fx.get_iter(row_buffer), fx.make_layout(m, 1)), (1,)
            )
            load_scale = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
            scale = fx.make_rmem_tensor(1, fx.Float32)
        c_registers = fx.make_rmem_tensor(c_accum.layout, c.element_type)
        for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
            if fx.const_expr(striped):
                value = row_values[slot]
            else:
                row = output_group_row * GROUP_TILE_M + fx.get_scalar(rows[slot][0])
                fx.copy(load_scale, fx.slice(scales_by_row, (None, row)), scale)
                value = scale[0]
            c_registers[slot] = (c_accum[slot] * factor * value).to(c.element_type)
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

    # Stripe the partials in four-float vectors, so neighboring lanes
    # access adjacent vectors in both LDS and device memory.
    partial_shape = (4, ACCUMULATOR_VALUES // 4)
    # On three-fragment row tiles, keep each wave's six vectors
    # contiguous in the global split-K workspace.
    wave_planes = GROUP_TILE_M == 48 and SPLIT_K > 1
    stripe = 32 if wave_planes else THREADS_PER_GROUP
    plane = fx.make_layout(partial_shape, (1, 4 * stripe))
    copy_partial = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
    tile_values = GROUP_TILE_M * GROUP_TILE_N
    thread_offset = thread_id_in_wave_group * 4
    if fx.const_expr(wave_planes):
        wave = thread_id_in_wave_group // 32
        thread_offset = (
            wave * 32 * ACCUMULATOR_VALUES + thread_id_in_wave_group % 32 * 4
        )

    def publish_partial(ptr):
        values = fx.make_rmem_tensor(partial_shape, fx.Float32)
        for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
            values[slot] = c_accum[slot]
        fx.copy(copy_partial, values, fx.make_view(ptr, plane))

    def add_partial(ptr):
        values = fx.make_rmem_tensor(partial_shape, fx.Float32)
        fx.copy(copy_partial, fx.make_view(ptr, plane), values)
        for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
            c_accum[slot] = c_accum[slot] + values[slot]

    def finalize_output():
        if fx.const_expr(SPLIT_K == 1):
            store_output()
        else:
            base = fx.get_iter(partials) + flat_group_id * SPLIT_K * tile_values
            first = base + thread_offset
            publish_partial(first + split_id * tile_values)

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
                # With two splits the last arrival already owns half of the sum.
                if fx.const_expr(SPLIT_K != 2):
                    c_accum.fill(0)
                for part in fx.range_constexpr(1 if SPLIT_K == 2 else SPLIT_K):
                    peer = 1 - split_id if SPLIT_K == 2 else part
                    add_partial(first + peer * tile_values)
                store_output()
                scf.yield_([])

    if fx.const_expr(WORKGROUP_SPLIT_K > 1):
        # Split zero keeps its own partial in registers across the barrier.
        peers = WORKGROUP_SPLIT_K - 1
        partial_storage = shared.allocate(
            fx.Array[fx.Float32, WAVE_GROUPS * peers * tile_values, 16]
        ).peek()
        shared_partials = partial_storage.view(
            fx.make_layout(WAVE_GROUPS * peers * tile_values, 1)
        )
        base = fx.get_iter(shared_partials) + wave_group * peers * tile_values
        first_partial = base + thread_offset
        if workgroup_split != 0:
            publish_partial(first_partial + (workgroup_split - 1) * tile_values)
        fx.barrier(address_spaces=lds_address_spaces, scope=gpu.BarrierScope.Workgroup)
        if workgroup_split == 0:
            for part in fx.range_constexpr(peers):
                add_partial(first_partial + part * tile_values)
            finalize_output()
    else:
        finalize_output()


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
    params: fx.Constexpr,
):
    _wmma_tile(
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
        params,
        fx.block_idx.x,
        fx.SharedAllocator(),
    )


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
    params: fx.Constexpr,
    stream: fx.Stream,
):
    m = fx.get_scalar(a.shape[0])
    config = NvFp4GemmConfig(*params)
    blocks_m = fx.ceildiv(m, config.block_m)
    blocks_n = fx.ceildiv(n, config.block_n)
    threads = (
        config.group_threads
        * config.wave_groups_m
        * config.wave_groups_n
        * config.workgroup_split_k
    )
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
        params,
    ).launch(
        grid=(blocks_m * blocks_n * config.split_k, 1, 1),
        block=(threads, 1, 1),
        stream=stream,
    )


@lru_cache(maxsize=512)
def _tile_params(config: NvFp4GemmConfig) -> tuple:
    # FlyDSL 0.4.1 supports tuples of scalars as compile-time arguments.
    return astuple(config)


def packed_wmma(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    factor: torch.Tensor,
    token_scales: torch.Tensor,
    out: torch.Tensor,
    config: NvFp4GemmConfig,
    counters: torch.Tensor | None = None,
) -> None:
    m, k = x.shape
    n = out.shape[1]
    current_stream = torch.cuda.current_stream(x.device)
    partials = None
    if config.split_k > 1:
        groups = config.output_groups(m, n)
        partials = torch.empty(
            groups * config.split_k * config.group_tile_m * config.group_tile_n,
            dtype=torch.float32,
            device=x.device,
        )
        # Prepared FP8 inputs and fallback converters need a separate clear.
        if counters is None:
            counters = torch.zeros(
                groups * config.group_threads, dtype=torch.int32, device=x.device
            )
    stream = fx.Stream(current_stream)
    params = _tile_params(config)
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
            params,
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
        params,
        stream,
    )
    if compiled is not None:
        _compiled_wmmas[key] = compiled
