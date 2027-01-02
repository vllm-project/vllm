# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu

from .common import _activate_and_mul, _cached_launch, _decode_word, _expert_rows
from .config import BLOCK, DOWN, MMA, WAVE


def _row_waves(height):
    """Number of wave groups along M. Two waves in each group cover N."""
    groups = 4 if height == 128 else 2
    return groups


def _row_in_stage(thread, iteration, threads, steps):
    stage_row = thread // steps + iteration * (threads // steps)
    return stage_row


@flyc.kernel
def _cooperative_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    weights: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    total: fx.Tensor,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    ACT: fx.Constexpr,
    BM: fx.Constexpr,
    ALIGNED: fx.Constexpr,
):
    PAIR = ACT != DOWN
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

    def sync():
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

    # Stage one block of the packed checkpoint at a time.
    BN = BLOCK
    BK = BLOCK
    # Keep 32 rows per wave group on both 64- and 128-row tiles.
    RW = _row_waves(BM)
    GN = 32
    CW = BN // GN
    NT = WAVE * RW * CW
    GM = BM // RW
    STEPS = BK // MMA
    PITCH = BK + 8
    A_LOADS = BM * STEPS // NT
    B_LOADS = BN * STEPS // NT
    REPS = 2 if PAIR else 1
    tid = fx.thread_idx.x
    lane = tid % WAVE
    wave = tid // WAVE
    tile = fx.block_idx.x // fx.ceildiv(N, BN)
    n_base = (fx.block_idx.x % fx.ceildiv(N, BN)) * BN
    m_offset = wave // CW * GM
    n_offset = wave % CW * GN
    source_a = fx.rocdl.make_buffer_tensor(a, max_size=False) if ALIGNED else a
    a_groups = fx.flat_divide(source_a, (1, MMA))
    palette_rows = fx.flat_divide(
        fx.rocdl.make_buffer_tensor(palette, max_size=False), (1, 1, 4)
    )
    load_w = fx.make_copy_atom(
        fx.UniversalCopy64b() if ALIGNED else fx.UniversalCopy8b(), fx.Uint8
    )
    load_palette = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.Int32)
    load_a = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b(0) if ALIGNED else fx.UniversalCopy16b(), fx.BFloat16
    )
    vector = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)

    alloc = fx.SharedAllocator()
    sa = (
        alloc.allocate(fx.Array[fx.BFloat16, BM * PITCH, 16])
        .peek()
        .view(fx.make_layout((BM, BK), (PITCH, 1)))
    )
    sb = (
        alloc.allocate(fx.Array[fx.BFloat16, REPS * BN * PITCH, 16])
        .peek()
        .view(fx.make_layout((REPS * BN, BK), (PITCH, 1)))
    )
    sa_tiles = fx.flat_divide(sa, (1, MMA))
    sb_tiles = fx.flat_divide(sb, (1, MMA))
    sb_words = fx.flat_divide(sb, (1, MMA // 2))
    atom = fx.make_mma_atom(fx.rocdl.WMMA(MMA, MMA, MMA, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 1, 0)))
    thread_mma = mma.thr_slice(lane)
    model = fx.slice(fx.flat_divide(sa, (GM, MMA)), (None, None, 0, 0))
    c_model = fx.make_view(fx.get_iter(sa), fx.make_layout((GM, GN), (GN, 1)))
    right = fx.slice(fx.flat_divide(sb, (GN, MMA)), (None, None, 0, 0))
    a_reg = thread_mma.make_fragment_A(model)
    b_reg = thread_mma.make_fragment_B(right)
    accum = thread_mma.make_fragment_C(c_model)
    up_accum = fx.make_fragment_like(accum)
    fp32 = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
    c_copy = fx.make_tiled_copy_C(fp32, mma).get_slice(lane)
    coordinates = fx.make_view(
        fx.make_int_tuple((0, 0)), fx.make_identity_layout((GM, GN))
    )
    owned = c_copy.partition_D(coordinates)
    values = c_copy.retile(accum)
    up_values = c_copy.retile(up_accum)
    ELEMENTS = fx.size(owned.layout).to_py_value()

    a_rows = fx.make_rmem_tensor(A_LOADS, fx.Int32)
    a_buffer = fx.make_rmem_tensor(A_LOADS * MMA, fx.BFloat16)
    b_buffer = fx.make_rmem_tensor(B_LOADS * REPS * 8, fx.Uint8)
    keys = fx.make_rmem_tensor(B_LOADS * REPS, fx.Uint8)
    lookups = fx.make_rmem_tensor(B_LOADS * REPS * 4, fx.Int32)
    a_dst = fx.flat_divide(a_buffer, (MMA,))
    b_dst = fx.flat_divide(b_buffer, (8,))
    t_dst = fx.flat_divide(lookups, (4,))
    chunk = tid % STEPS
    row0 = tid // STEPS

    def load_chunk(groups, scale_rows, stage):
        for plane in fx.range_constexpr(REPS):
            for j in fx.range_constexpr(B_LOADS):
                offset = n_base + _row_in_stage(tid, j, NT, STEPS)
                if fx.const_expr(N % BN != 0):
                    offset = fx.min(offset, N - 1)
                col = plane * N + offset
                idx = plane * B_LOADS + j
                source = fx.slice(groups, (0, None, col, stage))
                fx.copy(load_w, source, fx.slice(b_dst, (None, idx)))
                keys[idx] = scale_rows[col, stage]
        for j in fx.range_constexpr(A_LOADS):
            src = fx.slice(a_groups, (0, None, a_rows[j], stage))
            gathered = fx.slice(a_dst, (None, j))
            if fx.const_expr(ALIGNED):
                for part in fx.range_constexpr(MMA // 8):
                    src8 = fx.slice(fx.flat_divide(src, (8,)), (None, part))
                    dst8 = fx.slice(fx.flat_divide(gathered, (8,)), (None, part))
                    fx.copy(load_a, src8, dst8)
            else:
                fx.copy(load_a, src, gathered)

    def fetch(groups, scale_rows, block):
        stage = block * STEPS + chunk
        if fx.const_expr(K % BK == 0):
            load_chunk(groups, scale_rows, stage)
        else:
            # A partial K stage still has to reach both workgroup barriers.
            a_buffer.fill(0)
            b_buffer.fill(0)
            keys.fill(0)
            if stage < K // MMA:
                load_chunk(groups, scale_rows, stage)

    def lookup(expert):
        for item in fx.range_constexpr(B_LOADS * REPS):
            key = fx.Int32(keys[item]) & 255
            source = fx.slice(palette_rows, (0, 0, None, expert, key, 0))
            fx.copy(load_palette, source, fx.slice(t_dst, (None, item)))

    def stage_values():
        for j in fx.range_constexpr(A_LOADS):
            row = _row_in_stage(tid, j, NT, STEPS)
            dest = fx.slice(sa_tiles, (0, None, row, chunk))
            fx.copy(vector, fx.slice(a_dst, (None, j)), dest)
        words = b_buffer.load().bitcast(fx.Uint32)
        for item in fx.range_constexpr(B_LOADS * REPS):
            cached = fx.make_rmem_tensor(4, fx.Int32)
            for q in fx.range_constexpr(4):
                cached[q] = lookups[item * 4 + q]
            entry = cached.load().bitcast(fx.Uint32)
            for word in fx.range_constexpr(2):
                vals = _decode_word(words[item * 2 + word], entry)
                tmp = fx.make_rmem_tensor(8, fx.BFloat16)
                tmp.store(vals)
                dest = fx.slice(
                    sb_words, (0, None, row0 + item * (NT // STEPS), 2 * chunk + word)
                )
                fx.copy(vector, tmp, dest)

    def project_group(step, plane, result):
        for band in fx.range_constexpr(GN // MMA):
            col = n_offset + lane % MMA + plane * BN + band * MMA
            reg = fx.make_rmem_tensor(MMA, fx.BFloat16)
            fx.copy(vector, fx.slice(sb_tiles, (0, None, col, step)), reg)
            for j in fx.range_constexpr(MMA):
                b_reg[band * MMA + j] = reg[j]
        fx.gemm(atom, result, a_reg, b_reg, result)

    def compute():
        for step in fx.range_constexpr(STEPS):
            for band in fx.range_constexpr(GM // MMA):
                row = m_offset + lane % MMA + band * MMA
                reg = fx.make_rmem_tensor(MMA, fx.BFloat16)
                fx.copy(vector, fx.slice(sa_tiles, (0, None, row, step)), reg)
                for j in fx.range_constexpr(MMA):
                    a_reg[band * MMA + j] = reg[j]
            project_group(step, 0, accum)
            if fx.const_expr(PAIR):
                project_group(step, 1, up_accum)

    if tile < total[0]:
        expert = tiles[tile, 0]
        first = tiles[tile, 1]
        rows = tiles[tile, 2]
        for j in fx.range_constexpr(A_LOADS):
            row = _row_in_stage(tid, j, NT, STEPS)
            position = first + fx.min(row, rows - 1)
            if fx.const_expr(PAIR):
                a_rows[j] = sorted_ids[position] // TOP_K
            else:
                a_rows[j] = position
        accum.fill(0)
        up_accum.fill(0)
        weight_rows, scale_rows = _expert_rows(packed, scales, expert)
        groups = fx.flat_divide(weight_rows, (1, 8))
        fetch(groups, scale_rows, 0)
        lookup(expert)
        # The next fetch uses private registers. Neither barrier has to
        # wait for unrelated global traffic to retire.
        for block in range(fx.ceildiv(K, BK) - 1):
            sync()
            stage_values()
            sync()
            fetch(groups, scale_rows, block + 1)
            # A wave-row can skip private WMMA operations. It still helps
            # the other waves fill LDS and must reach both barriers.
            if fx.const_expr(PAIR):
                if m_offset < rows:
                    compute()
            else:
                compute()
            lookup(expert)
        # Drain the last stage without requesting a nonexistent successor.
        sync()
        stage_values()
        sync()
        if fx.const_expr(PAIR):
            if m_offset < rows:
                compute()
        else:
            compute()

        if fx.const_expr(not PAIR and N % BN == 0):
            # C owns the same rows in both 16-column panels. Read each
            # route and coefficient once, before the masked stores.
            PANELS = GN // MMA
            PER_PANEL = ELEMENTS // PANELS
            routes = fx.make_rmem_tensor(PER_PANEL, fx.Int32)
            coefficients = fx.make_rmem_tensor(PER_PANEL, fx.Float32)
            for i in fx.range_constexpr(PER_PANEL):
                row = m_offset + fx.get_scalar(owned[i][0])
                # A padded row may read the last valid route, never the next one.
                route = sorted_ids[first + fx.min(rows - 1, row)]
                routes[i] = route
                coefficients[i] = weights[route]
            for i in fx.range_constexpr(PER_PANEL):
                row = m_offset + fx.get_scalar(owned[i][0])
                if row < rows:
                    route = routes[i]
                    coefficient = coefficients[i]
                    for panel in fx.range_constexpr(PANELS):
                        element = i + panel * PER_PANEL
                        channel = n_base + n_offset + fx.get_scalar(owned[element][1])
                        output[route, channel] = (values[element] * coefficient).to(
                            fx.BFloat16
                        )
        else:
            for element in fx.range_constexpr(ELEMENTS):
                row = m_offset + fx.get_scalar(owned[element][0])
                channel = n_base + n_offset + fx.get_scalar(owned[element][1])
                if (row < rows) & (channel < N):
                    if fx.const_expr(PAIR):
                        output[first + row, channel] = _activate_and_mul(
                            values[element], up_values[element], ACT
                        )
                    else:
                        route = sorted_ids[first + row]
                        output[route, channel] = (values[element] * weights[route]).to(
                            fx.BFloat16
                        )


@flyc.jit
def _cooperative_launcher(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    weights: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    total: fx.Tensor,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    ACT: fx.Constexpr,
    BM: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    stream: fx.Stream,
):
    BN = BLOCK
    WORKERS = WAVE * _row_waves(BM) * (BN // 32)
    capacity = fx.get_scalar(tiles.shape[0])
    _cooperative_impl(
        a,
        packed,
        scales,
        palette,
        weights,
        sorted_ids,
        tiles,
        total,
        output,
        N,
        K,
        TOP_K,
        ACT,
        BM,
        ALIGNED,
    ).launch(
        grid=(capacity * fx.ceildiv(N, BN), 1, 1),
        block=(WORKERS, 1, 1),
        stream=stream,
    )


_COMPILED_COOPERATIVE = {}


def _launch_cooperative_impl(
    a,
    packed,
    scales,
    palette,
    weights,
    sorted_ids,
    tiles,
    total,
    output,
    N,
    K,
    TOP_K,
    ACT,
    BM,
    ALIGNED,
    stream,
):
    _cached_launch(
        _COMPILED_COOPERATIVE,
        _cooperative_launcher,
        (a, packed, scales, palette, weights, sorted_ids, tiles, total, output),
        ((0,), (), (), (), (0,), (0,), (0,), (), (0,)),
        (N, K, TOP_K, ACT, BM, ALIGNED),
        stream,
    )
