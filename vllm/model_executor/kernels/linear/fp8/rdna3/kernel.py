# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dynamic-M FP8 weight-only GEMM for gfx1151 wave32 BF16 WMMA."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu
from flydsl.expr.typing import Vector

WAVE_SIZE = 32
MMA_K = 16


def _perm(hi, lo, indices):
    return fx.Uint32(
        fx.rocdl.perm_b32(fx.Uint32(hi), fx.Uint32(lo), fx.Uint32(indices))
    )


def _to_pair(bits):
    a = (bits & 65535).to(fx.Uint16).bitcast(fx.Float16).to(fx.Float32) * 256.0
    b = (bits >> 16).to(fx.Uint16).bitcast(fx.Float16).to(fx.Float32) * 256.0
    return _perm(b.bitcast(fx.Uint32), a.bitcast(fx.Uint32), 0x07060302)


def _expand(word):
    # Embed each E4M3 code in FP16. The exponent bias differs by eight,
    # so multiplying by 256 recovers its value before packing BF16 pairs.
    top = fx.Uint32(0x80808080)
    hi = (word & top) | ((word >> 1) & 0x3F3F3F3F)
    lo = (word << 7) & top
    return _to_pair(_perm(hi, lo, 0x05010400)), _to_pair(_perm(hi, lo, 0x07030602))


def _load_scales(scales, block_col, block_n, owner, owners):
    """One multiplier per output column, or one shared by the whole tensor."""
    scale_global = fx.rocdl.make_buffer_tensor(scales, max_size=False)
    scale_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
    if fx.size(scales.shape).to_py_value() == 1:
        source = scale_global
    else:
        n = fx.size(scales.shape).to_py_value()
        scale_row = fx.make_view(
            fx.get_iter(scale_global), fx.make_layout((1, n), (n, 1))
        )
        scale_tiles = fx.flat_divide(scale_row, (1, block_n))
        scale_block = fx.slice(scale_tiles, (None, None, 0, block_col))
        scale_thread_layout = fx.make_ordered_layout((1, owners), (1, 0))
        scale_value_layout = fx.make_ordered_layout((1, 1), (1, 0))
        scale_copy_tile, scale_copy_tv = fx.make_layout_tv(
            scale_thread_layout, scale_value_layout
        )
        scale_copy_plan = fx.make_tiled_copy(scale_atom, scale_copy_tv, scale_copy_tile)
        scale_thread_copy = scale_copy_plan.get_slice(owner)
        source = scale_thread_copy.partition_S(scale_block)
    fragment = fx.make_fragment_like(source)
    fx.copy(scale_atom, source, fragment)
    return fragment


def _panels(view, n, k, bn, bk, pn, pk):
    # Physical order [n//pn,k//pk,pn,pk]. Group each logical tile axis
    # or its outer grid axis wherever a panel boundary splits its stride.
    if bn >= pn:
        rows, row_steps = (pn, bn // pn), (pk, pn * k)
        groups, group_steps = n // bn, bn * k
    else:
        rows, row_steps = bn, pk
        groups, group_steps = (pn // bn, n // pn), (bn * pk, pn * k)
    if bk >= pk:
        cols, col_steps = (pk, bk // pk), (1, pn * pk)
        chunks, chunk_steps = k // bk, pn * bk
    else:
        cols, col_steps = bk, 1
        chunks, chunk_steps = (pk // bk, k // pk), (bk, pn * pk)
    layout = fx.make_layout(
        (rows, cols, groups, chunks), (row_steps, col_steps, group_steps, chunk_steps)
    )
    return fx.make_view(fx.get_iter(view), layout)


def _store_columns(atom, writer, source, dest, block_col, n, padded_n, bm, bn):
    # Hardware bounds cover the final M rows. An N tail can alias the
    # beginning of the next row and needs a predicate on each 16-bit write.
    if n == padded_n:
        fx.copy(atom, source, dest)
        return
    coords = fx.make_view(
        fx.make_int_tuple((0, block_col * bn)), fx.make_identity_layout((bm, bn))
    )
    coordinates = writer.partition_D(coords)
    atoms = fx.size(coordinates.shape[0]).to_py_value()
    rest_rows = fx.size(coordinates.shape[1]).to_py_value()
    rest_columns = fx.size(coordinates.shape[2]).to_py_value()
    predicate = fx.make_rmem_tensor(
        fx.make_layout(
            ((1, atoms), rest_rows, rest_columns), ((0, 1), atoms, atoms * rest_rows)
        ),
        fx.Boolean,
    )
    for z in fx.range_constexpr(rest_columns):
        for y in fx.range_constexpr(rest_rows):
            for x in fx.range_constexpr(atoms):
                coordinate = coordinates[(x, y, z)]
                column = fx.get_scalar(coordinate[1])
                predicate[(x, y, z)] = column < n
    fx.copy(atom, source, dest, pred=predicate)


def _weight_tiles(view, bn, bk):
    ng, kg, pn, pk = [fx.size(view.shape[i]).to_py_value() for i in range(4)]
    return _panels(view, ng * pn, kg * pk, bn, bk, pn, pk)


def _create_staging_views(
    shared,
    BLOCK_M,
    BLOCK_N,
    STAGE_K,
    SPLIT_K,
    LDS_BUFFER_STAGES,
    LDS_MODE,
    split_id,
    direct_a,
    model,
    arena,
):
    """A and decoded B share a K layout. Each split has its own buffer slots."""
    pitch = STAGE_K + 8 if LDS_MODE == "padding" else STAGE_K

    def panel(rows, offset=0):
        slot_stride = rows * pitch
        split_stride = LDS_BUFFER_STAGES * slot_stride
        layout = fx.make_layout(
            (SPLIT_K, LDS_BUFFER_STAGES, rows, STAGE_K),
            (split_stride, slot_stride, pitch, 1),
        )
        if arena is None:
            storage = shared.allocate(
                fx.Array[fx.BFloat16, SPLIT_K * split_stride, 16]
            ).peek()
            all_slots = storage.view(layout)
        else:
            all_slots = fx.make_view(fx.get_iter(arena) + offset, layout)
        first = fx.slice(all_slots, (split_id, 0, None, None))
        if LDS_MODE == "swizzle":
            shift = {32: 2, 64: 3, 128: 4}[STAGE_K]
            swizzle = fx.static(fx.SwizzleType.get(min(3, shift), 3, shift))
            swizzled = fx.make_composed_layout(swizzle, 0, first.layout)
            first = fx.make_view(fx.get_iter(first), swizzled)
        return first, slot_stride

    # Direct operands use the BF16 model only to infer the WMMA layout.
    def register_model(rows):
        return fx.make_view(
            fx.get_iter(model), fx.make_layout((rows, STAGE_K), (STAGE_K, 1))
        ), 0

    a_view, a_stride = register_model(BLOCK_M) if direct_a else panel(BLOCK_M)
    b_view, b_stride = panel(
        BLOCK_N, 0 if direct_a else BLOCK_M * STAGE_K * LDS_BUFFER_STAGES
    )
    return a_view, b_view, a_stride, b_stride


def _lds_slot_view(first, slot, stride, slots):
    if slots == 1:
        return first
    return fx.make_view(fx.get_iter(first) + slot * stride, first.layout)


def _copy_threads(threads, rows, per_row):
    """Use whole waves that can publish a whole number of rows to LDS."""
    if rows * per_row <= threads:
        return rows * per_row
    for count in range(threads, 0, -WAVE_SIZE):
        if count % per_row == 0 and rows * per_row % count == 0:
            return count
    raise ValueError("no whole-wave partition for this copy")


def _irregular_width(width, extent):
    # Non-power-of-two groups can cross a panel inside a thread's copy.
    # An incomplete last group also needs bounded K16 loads.
    return (width & (width - 1)) != 0 or extent % width != 0


@flyc.jit
def _matmul_tile(
    a: fx.Tensor,
    b: fx.Tensor,
    scales: fx.Tensor,
    c: fx.Tensor,
    shared,
    arena,
    block_row,
    block_col,
    *,
    BLOCK_M: fx.Constexpr,
    BLOCK_N: fx.Constexpr,
    STAGE_K: fx.Constexpr,
    RIGHT_CACHE_MODIFIER: fx.Constexpr,
    K_UNROLL: fx.Constexpr,
    ACCUMULATION_K: fx.Constexpr,
    WAVES_M: fx.Constexpr,
    WAVES_N: fx.Constexpr,
    OPERAND_PATH: fx.Constexpr,
    PREFETCH: fx.Constexpr,
    SPLIT_K: fx.Constexpr,
    LDS_BUFFER_STAGES: fx.Constexpr,
    LDS_MODE: fx.Constexpr,
    OVERLAP: fx.Constexpr,
    DECODE_ORDER: fx.Constexpr,
    STAGGER_K: fx.Constexpr,
):
    THREADS_PER_SPLIT = WAVE_SIZE * WAVES_M * WAVES_N
    A_THREADS = _copy_threads(THREADS_PER_SPLIT, BLOCK_M, STAGE_K // 8)
    k = fx.size(b.shape[1]).to_py_value() * 32
    n = fx.size(c.shape[1]).to_py_value()
    per_channel = fx.size(scales.shape).to_py_value() != 1

    # A 48-, 144- or 320-column tile can straddle weight panels.
    # Round only the grid. The buffer descriptor still bounds loads to B.
    PANEL_N = fx.size(b.shape[2]).to_py_value()
    CROSS = _irregular_width(BLOCK_N, n)
    padded_n = (n + BLOCK_N - 1) // BLOCK_N * BLOCK_N

    # Interpret persistent B panels as logical tiles. A and B share the K axis.
    a_global_view = fx.rocdl.make_buffer_tensor(a, max_size=False)
    b_global_view = fx.rocdl.make_buffer_tensor(b, max_size=False)
    c_global_view = fx.rocdl.make_buffer_tensor(c, max_size=False)
    c_block_tiles = fx.flat_divide(c_global_view, (BLOCK_M, BLOCK_N))

    split_id = fx.thread_idx.x // THREADS_PER_SPLIT
    c_block_view = fx.slice(c_block_tiles, (None, None, block_row, block_col))
    thread = fx.thread_idx.x % THREADS_PER_SPLIT
    a_thread = thread % A_THREADS if A_THREADS < THREADS_PER_SPLIT else thread
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

    def lds_barrier():
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

    # WMMA owns the accumulator and determines both operand fragments.
    mma_atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, MMA_K, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(
        mma_atom, fx.make_layout((WAVES_M, WAVES_N, 1), (1, WAVES_M, 0))
    )
    thread_mma = mma.thr_slice(thread)
    c_accum = thread_mma.make_fragment_C(c_block_view)
    c_accum.fill(0)

    # On long reductions, add short WMMA partials in FP32 to limit the
    # rounding error of a long dependency chain. Each split runs its own sum.
    if fx.const_expr(ACCUMULATION_K):
        running = thread_mma.make_fragment_C(c_block_view)
        running.fill(0)

    def combine_chunk():
        for idx in fx.range_constexpr(fx.size(c_accum.shape).to_py_value()):
            running[idx] = running[idx] + c_accum[idx]
        c_accum.fill(0)

    def run_groups(groups, body):
        if fx.const_expr(ACCUMULATION_K):
            chunk = ACCUMULATION_K // (K_UNROLL * STAGE_K)
            cycles, left = divmod(groups, chunk)
            for part in range(cycles):
                for within in range(chunk):
                    for step in fx.range_constexpr(K_UNROLL):
                        body((part * chunk + within) * K_UNROLL + step)
                combine_chunk()
            if fx.const_expr(left > 0):
                for group in range(left):
                    for step in fx.range_constexpr(K_UNROLL):
                        body((cycles * chunk + group) * K_UNROLL + step)
        else:
            for group in range(groups):
                for step in fx.range_constexpr(K_UNROLL):
                    body(group * K_UNROLL + step)

    def decode_direct(codes_tile, b_r_tile):
        for col in fx.range_constexpr(BLOCK_N // (16 * WAVES_N)):
            codes = fx.slice(codes_tile, (None, col, 0))
            words = codes.load().bitcast(fx.Uint32)
            x0, x1 = _expand(words[0])
            x2, x3 = _expand(words[1])
            x4, x5 = _expand(words[2])
            x6, x7 = _expand(words[3])
            dest = fx.slice(b_r_tile, (None, col, 0))
            dest.store(
                Vector.from_elements(
                    [x0, x1, x2, x3, x4, x5, x6, x7], fx.Uint32
                ).bitcast(fx.BFloat16)
            )

    if fx.const_expr(OPERAND_PATH == "registers"):
        # One wave per split. Both half-waves need
        # the same K16 input. Let the MMA partition select the replicated rows.
        a_steps = fx.flat_divide(a_global_view, (BLOCK_M, MMA_K))
        b_steps = _weight_tiles(b_global_view, BLOCK_N, MMA_K)
        a_model = fx.slice(a_steps, (None, None, 0, 0))
        # Only the BF16 shape and type are needed to allocate the B fragment.
        b_model = fx.make_view(
            fx.get_iter(a_global_view),
            fx.make_layout((BLOCK_N, MMA_K), (MMA_K, 1)),
        )
        a_r_tile = thread_mma.make_fragment_A(a_model)
        b_r_tile = thread_mma.make_fragment_B(b_model)
        a_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
        b_atom = fx.make_copy_atom(
            fx.rocdl.BufferCopy128b(RIGHT_CACHE_MODIFIER), fx.Uint8
        )
        read_a = fx.make_tiled_copy_A(a_atom, mma).get_slice(thread)
        read_b = fx.make_tiled_copy_B(b_atom, mma).get_slice(thread)
        a_dest = read_a.retile(a_r_tile)
        b_codes = fx.make_rmem_tensor(b_r_tile.layout, fx.Uint8)
        b_dest = read_b.retile(b_codes)

        def compute_direct(stage):
            for step in fx.range_constexpr(STAGE_K // MMA_K):
                panel = (stage * SPLIT_K + split_id) * (STAGE_K // MMA_K) + step
                a_step = fx.slice(a_steps, (None, None, block_row, panel))
                b_step = fx.slice(b_steps, (None, None, block_col, panel))
                fx.copy(a_atom, read_a.partition_S(a_step), a_dest)
                fx.copy(b_atom, read_b.partition_S(b_step), b_dest)
                decode_direct(b_codes, b_r_tile)
                fx.gemm(mma_atom, c_accum, a_r_tile, b_r_tile, c_accum)

        stages = k // (STAGE_K * SPLIT_K)
        run_groups(stages, compute_direct)
    else:
        DIRECT_A = OPERAND_PATH == "a_registers"
        a_block_tiles = fx.flat_divide(a_global_view, (BLOCK_M, STAGE_K))
        if fx.const_expr(CROSS):
            b_vectors = fx.make_view(
                fx.get_iter(b_global_view),
                fx.make_layout((16, k * padded_n // 16), (1, 16)),
            )
        else:
            b_block_tiles = _weight_tiles(b_global_view, BLOCK_N, STAGE_K)
        a_lds_view, b_lds_view, a_slot_stride, b_slot_stride = _create_staging_views(
            shared,
            BLOCK_M,
            BLOCK_N,
            STAGE_K,
            SPLIT_K,
            LDS_BUFFER_STAGES,
            LDS_MODE,
            split_id,
            DIRECT_A,
            a_global_view,
            arena,
        )
        a_gmem_load = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
        B_LOAD_K = 16
        b_gmem_load = fx.make_copy_atom(
            fx.rocdl.BufferCopy128b(RIGHT_CACHE_MODIFIER), fx.Uint8
        )
        lds_store = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)

        # A thread moves eight contiguous BF16 values on both sides of the copy.
        if fx.const_expr(not DIRECT_A):
            a_staging_thread_layout = fx.make_ordered_layout(
                (A_THREADS // (STAGE_K // 8), STAGE_K // 8), (1, 0)
            )
            a_staging_value_layout = fx.make_ordered_layout((1, 8), (1, 0))
            a_staging_copy_tile, a_staging_copy_tv = fx.make_layout_tv(
                a_staging_thread_layout, a_staging_value_layout
            )
            a_global_copy_plan = fx.make_tiled_copy(
                a_gmem_load, a_staging_copy_tv, a_staging_copy_tile
            )
            a_global_thread_copy = a_global_copy_plan.get_slice(a_thread)
            a_staging_copy_plan = fx.make_tiled_copy(
                lds_store, a_staging_copy_tv, a_staging_copy_tile
            )
            a_thread_staging_copy = a_staging_copy_plan.get_slice(a_thread)
            a_lds_destination = a_thread_staging_copy.partition_D(a_lds_view)
            a_staging_fragment = fx.make_fragment_like(a_lds_destination)
            a_global_destination = a_global_thread_copy.retile(a_staging_fragment)

        else:
            a_global_thread_copy = fx.make_tiled_copy_A(a_gmem_load, mma).get_slice(
                thread
            )
            a_staging_fragment = thread_mma.make_fragment_A(a_lds_view)
            a_global_destination = a_global_thread_copy.retile(a_staging_fragment)
            a_current = fx.make_fragment_like(a_staging_fragment)
            a_repeat = BLOCK_M // (16 * WAVES_M)
            a_chunks = fx.flat_divide(a_current, (MMA_K, a_repeat, 1))

        # A K16 load supplies two BF16 vector stores.
        B_COPY_THREADS = _copy_threads(THREADS_PER_SPLIT, BLOCK_N, STAGE_K // B_LOAD_K)
        b_thread = thread % B_COPY_THREADS
        b_staging_thread_layout = fx.make_ordered_layout(
            (B_COPY_THREADS // (STAGE_K // B_LOAD_K), STAGE_K // B_LOAD_K), (1, 0)
        )
        b_staging_value_layout = fx.make_ordered_layout((1, B_LOAD_K), (1, 0))
        b_staging_copy_tile, b_staging_copy_tv = fx.make_layout_tv(
            b_staging_thread_layout, b_staging_value_layout
        )
        b_global_copy_plan = fx.make_tiled_copy(
            b_gmem_load, b_staging_copy_tv, b_staging_copy_tile
        )
        b_global_thread_copy = b_global_copy_plan.get_slice(b_thread)
        b_staging_copy_plan = fx.make_tiled_copy(
            lds_store, b_staging_copy_tv, b_staging_copy_tile
        )
        b_thread_staging_copy = b_staging_copy_plan.get_slice(b_thread)
        # The model tile supplies only the shape. load_stage selects the live panel.
        if fx.const_expr(CROSS):
            b_block_model = fx.make_view(
                fx.get_iter(b_global_view),
                fx.make_layout((BLOCK_N, STAGE_K), (STAGE_K, 1)),
            )
        else:
            b_block_model = fx.slice(b_block_tiles, (None, None, 0, 0))
        b_thread_model = b_global_thread_copy.partition_S(b_block_model)
        b_code_fragment = fx.make_fragment_like(b_thread_model)
        b_lds_destination = b_thread_staging_copy.partition_D(b_lds_view)
        b_staging_fragment = fx.make_fragment_like(b_lds_destination)
        B_CHUNKS = fx.size(b_code_fragment.shape).to_py_value() // 8
        b_staging_halves = fx.flat_divide(b_staging_fragment, (8, 1, 1))

        # Partition each LDS panel into the K16 fragments owned by WMMA.
        a_lds_k_tiles = fx.flat_divide(a_lds_view, (BLOCK_M, MMA_K))
        b_lds_k_tiles = fx.flat_divide(b_lds_view, (BLOCK_N, MMA_K))
        a_mma_lds_view = fx.slice(a_lds_k_tiles, (None, None, 0, 0))
        a_r_tile = thread_mma.make_fragment_A(a_mma_lds_view)
        b_mma_lds_view = fx.slice(b_lds_k_tiles, (None, None, 0, 0))
        b_r_tile = thread_mma.make_fragment_B(b_mma_lds_view)
        lds_load = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
        a_lds2reg_copy_plan = fx.make_tiled_copy_A(lds_load, mma)
        a_lds2reg_thread_copy = a_lds2reg_copy_plan.get_slice(thread)
        b_lds2reg_copy_plan = fx.make_tiled_copy_B(lds_load, mma)
        b_lds2reg_thread_copy = b_lds2reg_copy_plan.get_slice(thread)
        a_r_destination = a_lds2reg_thread_copy.retile(a_r_tile)
        b_r_destination = b_lds2reg_thread_copy.retile(b_r_tile)

        def panel_index(stage):
            # Adjacent columns start at different K panels. One wrap suffices.
            if fx.const_expr(STAGGER_K > 0 and k >= 16 * STAGGER_K):
                first = (block_col % 16) * (STAGGER_K // STAGE_K)
                count = k // STAGE_K
                index = stage + first
                panel = (index < count).select(index, index - count)
            else:
                panel = stage * SPLIT_K + split_id
            return panel

        # Keep the following panel in registers while computing the current
        # one and expanding the next. The number of LDS slots is unchanged.
        last = k // (STAGE_K * SPLIT_K) - 1
        LOOKAHEAD = PREFETCH != "none" and last > 0
        if fx.const_expr(LOOKAHEAD):
            future_b = fx.make_fragment_like(b_code_fragment)
            if fx.const_expr(PREFETCH == "both"):
                future_a = fx.make_fragment_like(a_staging_fragment)
                future_a_view = a_global_thread_copy.retile(future_a)

        def load_activation_tile(panel, destination):
            view = fx.slice(a_block_tiles, (None, None, block_row, panel))
            fx.copy(
                a_gmem_load,
                a_global_thread_copy.partition_S(view),
                destination,
            )

        def load_codes(panel, destination):
            if fx.const_expr(CROSS):
                # Address K16 vectors in [N/P,K/32,P,2,16]. Row-to-panel
                # carries vary per lane and cannot use the regular affine tile.
                width = STAGE_K // 16
                step = B_COPY_THREADS // width
                first = block_col * BLOCK_N + b_thread // width
                col = b_thread % width
                k_pos = panel * (width * PANEL_N) + (col // 2) * (2 * PANEL_N) + col % 2
                for idx in fx.range_constexpr(BLOCK_N // step):
                    row = first + idx * step
                    base = (row // PANEL_N) * (k * PANEL_N // 16)
                    pos = base + (row % PANEL_N) * 2 + k_pos
                    source = fx.slice(b_vectors, (None, pos))
                    dest = fx.slice(destination, (None, idx, 0))
                    fx.copy(b_gmem_load, source, dest)
            else:
                view = fx.slice(b_block_tiles, (None, None, block_col, panel))
                fx.copy(
                    b_gmem_load, b_global_thread_copy.partition_S(view), destination
                )

        def load_stage(stage, future):
            panel = panel_index(stage)
            if fx.const_expr(future):
                load_codes(panel, future_b)
                if fx.const_expr(PREFETCH == "both"):
                    load_activation_tile(panel, future_a_view)
            else:
                load_codes(panel, b_code_fragment)
                load_activation_tile(panel, a_global_destination)

        def decode_half(chunk):
            vector, half = divmod(chunk, B_LOAD_K // 8)
            b_vector = fx.slice(b_code_fragment, (None, vector, 0))
            words = b_vector.load().bitcast(fx.Uint32)
            x0, x1 = _expand(words[2 * half])
            y0, y1 = _expand(words[2 * half + 1])
            result = Vector.from_elements([x0, x1, y0, y1], fx.Uint32).bitcast(
                fx.BFloat16
            )
            b_half = fx.slice(b_staging_halves, (None, 0, 0, half, vector, 0))
            b_half.store(result)

        def decode_during_step(step):
            # Partition the next load over K16 steps without changing K order.
            steps = STAGE_K // MMA_K
            chunks = B_CHUNKS
            if fx.const_expr(DECODE_ORDER in ("late", "mid")):
                steps = steps // 2
                step = step - steps
            if fx.const_expr(DECODE_ORDER == "word"):
                # Expand four bytes at a time, half the original chunk size.
                parts = fx.flat_divide(b_staging_fragment, (4, 1, 1))
                for idx in fx.range_constexpr(
                    step * 2 * chunks // steps, (step + 1) * 2 * chunks // steps
                ):
                    vector, word = divmod(idx, 4)
                    codes = fx.slice(b_code_fragment, (None, vector, 0))
                    x, y = _expand(codes.load().bitcast(fx.Uint32)[word])
                    values = Vector.from_elements([x, y], fx.Uint32).bitcast(
                        fx.BFloat16
                    )
                    dest = fx.slice(parts, (None, 0, 0, word, vector, 0))
                    dest.store(values)
            else:
                if fx.const_expr(step >= 0):
                    for chunk in fx.range_constexpr(
                        step * chunks // steps, (step + 1) * chunks // steps
                    ):
                        decode_half(chunk)

        def decode_all():
            for chunk in fx.range_constexpr(B_CHUNKS):
                decode_half(chunk)

        move_codes = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Uint8)

        def publish_stage(slot):
            if fx.const_expr(OPERAND_PATH == "a_registers"):
                fx.copy(lds_store, a_staging_fragment, a_current)
            else:
                a_slot_destination = _lds_slot_view(
                    a_lds_destination, slot, a_slot_stride, LDS_BUFFER_STAGES
                )
                if fx.const_expr(A_THREADS < THREADS_PER_SPLIT):
                    if thread < A_THREADS:
                        fx.copy(lds_store, a_staging_fragment, a_slot_destination)
                else:
                    fx.copy(lds_store, a_staging_fragment, a_slot_destination)
            b_slot_destination = _lds_slot_view(
                b_lds_destination, slot, b_slot_stride, LDS_BUFFER_STAGES
            )
            if fx.const_expr(B_COPY_THREADS < THREADS_PER_SPLIT):
                if thread < B_COPY_THREADS:
                    fx.copy(lds_store, b_staging_fragment, b_slot_destination)
                    if fx.const_expr(DIRECT_A):
                        # With no unconditional A store, the last LDS write
                        # can still be pending at the workgroup barrier.
                        # Release it on the publishing waves before merging.
                        fx.memory_fence(
                            syncscope="workgroup",
                            ordering=fx.AtomicOrdering.Release,
                        )
            else:
                fx.copy(lds_store, b_staging_fragment, b_slot_destination)
            lds_barrier()

        def compute_stage(stage, has_next):
            slot = stage % LDS_BUFFER_STAGES
            if fx.const_expr(not DIRECT_A):
                a_panel = _lds_slot_view(
                    a_lds_k_tiles, slot, a_slot_stride, LDS_BUFFER_STAGES
                )
            b_panel = _lds_slot_view(
                b_lds_k_tiles, slot, b_slot_stride, LDS_BUFFER_STAGES
            )
            for inner_k in fx.range_constexpr(STAGE_K // MMA_K):
                if fx.const_expr(DIRECT_A):
                    a_chunk = fx.slice(a_chunks, (None, None, None, 0, 0, inner_k))
                    fx.copy(lds_load, a_chunk, a_r_tile)
                else:
                    a_step = fx.slice(a_panel, (None, None, 0, inner_k))
                    fx.copy(
                        lds_load,
                        a_lds2reg_thread_copy.partition_S(a_step),
                        a_r_destination,
                    )
                b_step = fx.slice(b_panel, (None, None, 0, inner_k))
                fx.copy(
                    lds_load,
                    b_lds2reg_thread_copy.partition_S(b_step),
                    b_r_destination,
                )
                if fx.const_expr(
                    has_next
                    and DECODE_ORDER == "mid"
                    and inner_k == STAGE_K // (2 * MMA_K)
                ):
                    # Delay conversion until half the WMMA steps finish.
                    fx.rocdl.sched_barrier(0)
                if fx.const_expr(has_next and OVERLAP and DECODE_ORDER != "post"):
                    decode_during_step(inner_k)
                fx.gemm(mma_atom, c_accum, a_r_tile, b_r_tile, c_accum)
                if fx.const_expr(has_next and OVERLAP and DECODE_ORDER == "post"):
                    decode_during_step(inner_k)
                if fx.const_expr(SPLIT_K > 1 or (not has_next and OVERLAP)):
                    fx.rocdl.sched_barrier(0)

        # Prime LDS, overlap loads and conversion with WMMA, then drain.
        # A single slot needs a read barrier before it can be overwritten.
        load_stage(0, False)
        if fx.const_expr(LOOKAHEAD):
            fx.rocdl.sched_barrier(0)
            load_stage(1, True)
        decode_all()
        publish_stage(0)

        def advance(stage, has_future):
            if fx.const_expr(LOOKAHEAD):
                fx.copy(move_codes, future_b, b_code_fragment)
                if fx.const_expr(PREFETCH == "both"):
                    fx.copy(lds_store, future_a, a_staging_fragment)
                else:
                    load_activation_tile(panel_index(stage + 1), a_global_destination)
                    fx.rocdl.sched_barrier(0)
                if fx.const_expr(has_future):
                    load_stage(stage + 2, True)
            else:
                load_stage(stage + 1, False)
            if fx.const_expr(OVERLAP or SPLIT_K > 1):
                fx.rocdl.sched_barrier(0)
            compute_stage(stage, True)
            if fx.const_expr(not OVERLAP):
                decode_all()
            if fx.const_expr(LDS_BUFFER_STAGES == 1):
                lds_barrier()
            publish_stage((stage + 1) % LDS_BUFFER_STAGES)

        # Drain the prefetched panel without issuing a load past the end of K.
        stop = last - 1 if LOOKAHEAD else last
        groups, tail = divmod(stop, K_UNROLL)

        def step_stage(stage):
            advance(stage, True)

        run_groups(groups, step_stage)
        for step in fx.range_constexpr(tail):
            advance(groups * K_UNROLL + step, True)
        if fx.const_expr(LOOKAHEAD):
            advance(last - 1, False)
        compute_stage(last, False)

    if fx.const_expr(ACCUMULATION_K):
        for idx in fx.range_constexpr(fx.size(c_accum.shape).to_py_value()):
            c_accum[idx] = running[idx] + c_accum[idx]

    # The C copy follows the MMA accumulator's channel and row ownership.
    def store_output():
        # The identity tensor gives the actual (row, channel) of each C slot.
        coordinates = fx.make_view(
            fx.make_int_tuple((0, 0)), fx.make_identity_layout((BLOCK_M, BLOCK_N))
        )
        owned = thread_mma.partition_C(coordinates)
        owner = fx.get_scalar(owned[0][1])
        values = fx.size(c_accum.shape[0]).to_py_value()
        rows = fx.size(c_accum.shape[1]).to_py_value()
        columns = fx.size(c_accum.shape[2]).to_py_value()
        multipliers = _load_scales(
            scales, block_col, BLOCK_N, owner, BLOCK_N // columns
        )
        c_registers = fx.make_rmem_tensor(c_accum.layout, fx.BFloat16)
        for j in fx.range_constexpr(columns):
            scale = multipliers[j if per_channel else 0]
            for i in fx.range_constexpr(rows):
                for v in fx.range_constexpr(values):
                    c_registers[v, i, j] = (c_accum[v, i, j] * scale).to(fx.BFloat16)
        c_store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
        c_store_copy_plan = fx.make_tiled_copy_C(c_store, mma)
        c_store_thread_copy = c_store_copy_plan.get_slice(thread)
        c_register_source = c_store_thread_copy.retile(c_registers)
        c_global_destination = c_store_thread_copy.partition_D(c_block_view)
        _store_columns(
            c_store,
            c_store_thread_copy,
            c_register_source,
            c_global_destination,
            block_col,
            n,
            padded_n,
            BLOCK_M,
            BLOCK_N,
        )

    if fx.const_expr(SPLIT_K == 1):
        store_output()
    else:
        # Each thread publishes its FP32 fragment in a private [part, thread] row.
        count = fx.size(c_accum.shape).to_py_value()
        part_size = THREADS_PER_SPLIT * count
        scratch = shared.allocate(fx.Array[fx.Float32, SPLIT_K * part_size, 16]).peek()
        partials = scratch.view(
            fx.make_layout((SPLIT_K, THREADS_PER_SPLIT, count), (part_size, count, 1))
        )
        exchange = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
        part_thread_layout = fx.make_ordered_layout((THREADS_PER_SPLIT, 1), (1, 0))
        part_value_layout = fx.make_ordered_layout((1, count), (1, 0))
        part_copy_tile, part_copy_tv = fx.make_layout_tv(
            part_thread_layout, part_value_layout
        )
        part_copy_plan = fx.make_tiled_copy(exchange, part_copy_tv, part_copy_tile)
        part_thread_copy = part_copy_plan.get_slice(thread)
        part_view = fx.slice(partials, (split_id, None, None))
        part_destination = part_thread_copy.partition_D(part_view)
        # Preserve register order across all M repeats of this lane's fragment.
        part_source = fx.make_view(fx.get_iter(c_accum), part_destination.layout)
        fx.copy(exchange, part_source, part_destination)
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

        def reduce_and_store():
            c_partial = fx.make_fragment_like(c_accum)
            c_partial_destination = fx.make_view(
                fx.get_iter(c_partial), part_destination.layout
            )
            for part in fx.range_constexpr(1, SPLIT_K):
                peer_view = fx.slice(partials, (part, None, None))
                peer_source = part_thread_copy.partition_S(peer_view)
                fx.copy(exchange, peer_source, c_partial_destination)
                for idx in fx.range_constexpr(count):
                    c_accum[idx] = c_accum[idx] + c_partial[idx]
            store_output()

        if split_id == 0:
            reduce_and_store()


@flyc.jit
def launch(
    a: fx.Tensor,
    b: fx.Tensor,
    scales: fx.Tensor,
    c: fx.Tensor,
    stream: fx.Stream,
    *,
    BLOCK_M: fx.Constexpr,
    BLOCK_N: fx.Constexpr,
    STAGE_K: fx.Constexpr,
    RIGHT_CACHE_MODIFIER: fx.Constexpr,
    K_UNROLL: fx.Constexpr,
    ACCUMULATION_K: fx.Constexpr,
    WAVES_M: fx.Constexpr,
    WAVES_N: fx.Constexpr,
    OPERAND_PATH: fx.Constexpr,
    PREFETCH: fx.Constexpr,
    SPLIT_K: fx.Constexpr,
    GROUP_M: fx.Constexpr,
    LDS_BUFFER_STAGES: fx.Constexpr,
    LDS_MODE: fx.Constexpr,
    OVERLAP: fx.Constexpr,
    DECODE_ORDER: fx.Constexpr,
    STAGGER_K: fx.Constexpr,
    EDGE_START: fx.Constexpr,
    EDGE_M: fx.Constexpr,
    EDGE_N: fx.Constexpr,
):
    m = fx.get_scalar(a.shape[0])
    n = fx.size(b.shape[0]).to_py_value() * fx.size(b.shape[2]).to_py_value()
    THREADS_PER_SPLIT = WAVE_SIZE * WAVES_M * WAVES_N
    THREADS_PER_BLOCK = THREADS_PER_SPLIT * SPLIT_K
    if fx.const_expr(EDGE_START):
        columns = EDGE_START // BLOCK_N + ((n - EDGE_START) // EDGE_N) * (
            BLOCK_M // EDGE_M
        )
    else:
        columns = (n + BLOCK_N - 1) // BLOCK_N * GROUP_M
    grid = (
        columns,
        fx.ceildiv(m, BLOCK_M * GROUP_M),
        1,
    )
    block = (THREADS_PER_BLOCK, 1, 1)

    @flyc.kernel
    def _matmul_fp8(
        a: fx.Tensor,
        b: fx.Tensor,
        scales: fx.Tensor,
        c: fx.Tensor,
    ):
        shared = fx.SharedAllocator()
        # Each block takes only one path. Both shapes fit in the same
        # LDS allocation, sized for the larger interior tile.
        if fx.const_expr(EDGE_START):
            rows = BLOCK_N + (0 if OPERAND_PATH == "a_registers" else BLOCK_M)
            size = rows * STAGE_K * LDS_BUFFER_STAGES
            storage = shared.allocate(fx.Array[fx.BFloat16, size, 16]).peek()
            arena = storage.view(fx.make_layout((size,), (1,)))
        else:
            arena = None

        def run(bm, bn, row, column):
            _matmul_tile(
                a,
                b,
                scales,
                c,
                shared,
                arena,
                row,
                column,
                BLOCK_M=bm,
                BLOCK_N=bn,
                STAGE_K=STAGE_K,
                RIGHT_CACHE_MODIFIER=RIGHT_CACHE_MODIFIER,
                K_UNROLL=K_UNROLL,
                ACCUMULATION_K=ACCUMULATION_K,
                WAVES_M=WAVES_M,
                WAVES_N=WAVES_N,
                OPERAND_PATH=OPERAND_PATH,
                PREFETCH=PREFETCH,
                SPLIT_K=SPLIT_K,
                LDS_BUFFER_STAGES=LDS_BUFFER_STAGES,
                LDS_MODE=LDS_MODE,
                OVERLAP=OVERLAP,
                DECODE_ORDER=DECODE_ORDER,
                STAGGER_K=STAGGER_K,
            )

        if fx.const_expr(EDGE_START):
            # Full-width blocks precede the subdivided region in x.
            # The latter enumerates all row pieces of one column first.
            full = EDGE_START // BLOCK_N
            groups = BLOCK_M // EDGE_M
            if fx.block_idx.x < full:
                run(BLOCK_M, BLOCK_N, fx.block_idx.y, fx.block_idx.x)
            else:
                offset = fx.block_idx.x - full
                run(
                    EDGE_M,
                    EDGE_N,
                    fx.block_idx.y * groups + offset % groups,
                    EDGE_START // EDGE_N + offset // groups,
                )
        else:
            row = fx.block_idx.y * GROUP_M + fx.block_idx.x % GROUP_M
            run(BLOCK_M, BLOCK_N, row, fx.block_idx.x // GROUP_M)

    _matmul_fp8(a, b, scales, c).launch(grid=grid, block=block, stream=stream)
