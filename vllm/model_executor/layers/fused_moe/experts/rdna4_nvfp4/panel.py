# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""WMMA expert tiles with K16 scaling and optional fused output stages."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm

from .ops import (
    DOWN,
    WAVE,
    _fma,
    _output_pair,
    _pack_fp8,
    _rescale,
    _restore_value,
    _scale_lane,
    _scale_value,
    _slab_pos,
    _slab_view,
    _store_bf16,
    _weight_codes,
    _weighted,
)


def _swizzle(tile, width):
    # Leave K8 fragments intact. XOR with bits starting at bit 7, so at
    # most four lower bits can be permuted without overlapping the source.
    bits = min(width.bit_length() - 4, 4)
    xor = fx.static(fx.SwizzleType.get(bits, 3, 4))
    return fx.make_view(fx.get_iter(tile), fx.make_composed_layout(xor, 0, tile.layout))


def _stage(space, which, stride):
    return fx.make_view(fx.get_iter(space) + which * stride, space.layout)


def _visit(tile, q, tiles, cols, policy):
    if not policy:
        return tile, q
    if policy == 1:
        return tile, (q + tile) % cols
    if policy == 9:
        return tile, q ^ (tile % 2)
    # A complete rectangle changes only the order of dispatches.
    # The last, possibly partial group keeps its ordinary order.
    level = policy - 13
    height = 2 << (level // 4)
    width = 1 << (level % 4)
    base = tile // height * height
    linear = (tile % height) * cols + q
    updated_row = base + (linear // width) % height
    updated_col = linear // (width * height) * width + linear % width
    inside = base + height <= tiles
    return inside.select(updated_row, tile), inside.select(updated_col, q)


def _neighbor(word, step, quad):
    if quad and step <= 2:
        pat = 0xB1 if step == 1 else 0x4E
        bits = word.ir_value()
        return fx.Uint32(fx.rocdl.update_dpp(bits.type, bits, bits, pat, 15, 15, True))
    return fx.shuffle_xor(word, step, 32)


def _transpose(data, lane, width, quad):
    # The even lane takes both low halves. The odd lane takes both high
    # halves. The next exchange doubles the span of each stored vector.
    words = data.load().bitcast(fx.Uint32)
    regs = fx.make_rmem_tensor(width // 2, fx.Uint32)
    select = (lane % 2 == 0).select(fx.Int32(0x05040100), fx.Int32(0x03020706))
    for j in fx.range_constexpr(width // 2):
        mine = fx.Uint32(words[j])
        other = _neighbor(mine, 1, quad)
        regs[j] = fx.Uint32(fx.rocdl.perm_b32(other, mine, select))
    for stage in fx.range_constexpr(1, width.bit_length() - 1):
        distance = 1 << stage
        upper = (lane & distance) != 0
        for base in fx.range_constexpr(0, width // 2, distance):
            for j in fx.range_constexpr(distance // 2):
                start = base + j
                low = regs[start]
                high = regs[start + distance // 2]
                incoming = _neighbor(upper.select(low, high), distance, quad)
                regs[start] = upper.select(incoming, low)
                regs[start + distance // 2] = upper.select(high, incoming)
    result = fx.make_rmem_tensor(width, fx.BFloat16)
    result.store(regs.load().bitcast(fx.BFloat16))
    return result


def _matrix_schedule(rows, cols, repeat, width, bk, rule, full_rows, first_row):
    """Generate the selected interleaving of LDS reads, WMMA and FP32 scaling.

    Each read stage has two addresses and one scale per output fragment.
    Adjacent VGPR pairs hold consecutive accumulator components for VOPD.
    All selected schedules use double buffering and a fixed register base.
    """
    n = cols * repeat
    products = rows * n
    # Tie the complete register tuple on every path, including a
    # partial wave. Only the active range receives new products.
    pitch = full_rows
    assert first_row + rows <= pitch
    size = pitch * n * 8
    steps = bk // 16
    style = rule - 1
    dual = style % 2
    kind = style // 2 % 4
    issue = style // 8 % 4
    # All measured schedules place accumulators at v0, with two pad VGPRs.
    begin, offset = 0, 2
    stride = 2 * (rows + n)
    width_a = (rows + 1) // 2 if dual else rows
    width_b = (n + 1) // 2 if dual else n
    depth = 2
    if products in (6, 12):
        chunk = 3 if kind & 2 else 6
    elif products == 16:
        chunk = 4 if kind & 2 else 8
    else:
        chunk = min(products, 4) if kind & 2 else products
    acc = begin
    work = acc + size + offset
    buf = work + chunk * 8
    end = buf + depth * stride
    length = 16 if size == 48 else min(size, 32)
    assert size % length == 0
    items = [
        f"=&{{v[{r}:{r + length - 1}]}}" for r in range(begin, begin + size, length)
    ]
    first = 2 * len(items)
    binding = ",".join(items + [str(index) for index in range(len(items))])
    binding += ",v" * (steps * (n + 2))
    binding += ",~{memory}" + "".join(f",~{{v{j}}}" for j in range(work, end))

    def address(t):
        return first + t * (n + 2)

    def operand(t):
        return buf + (t % depth) * stride

    def lines_for_load(t):
        start = operand(t)
        result = []
        for side, length in ((0, rows), (1, n)):
            ptr = address(t) + side
            for j in range(0, length, 2 if dual else 1):
                index = start + 2 * j

                def distance(h, side=side):
                    row = h * 16 if not side else h % cols * 16 + h // cols * width
                    return row * bk

                if dual and j + 1 < length:
                    a, b = distance(j) // 512, distance(j + 1) // 512
                    result.append(
                        f"ds_load_2addr_stride64_b64 v[{index}:{index + 3}], $"
                        + str(ptr)
                        + f" offset0:{a} offset1:{b}"
                    )
                else:
                    result.append(
                        f"ds_load_b64 v[{index}:{index + 1}], $"
                        + str(ptr)
                        + f" offset:{distance(j)}"
                    )
            start += length * 2
        return result

    def emit_compute(t):
        pairs = []
        for j in range(products):
            if kind & 1:
                row, col = divmod(j, n)
            else:
                col, row = divmod(j, rows)
            pairs.append((t, row, col))
        block = []
        for j in range(0, len(pairs), chunk):
            group = pairs[j : j + chunk]
            for i, (k, row, col) in enumerate(group):
                a = operand(k) + 2 * row
                b = operand(k) + 2 * (rows + col)
                w = work + 8 * i
                block.append(
                    f"v_wmma_f32_16x16x16_fp8_fp8 v[{w}:{w + 7}], "
                    f"v[{a}:{a + 1}], v[{b}:{b + 1}], 0"
                )
            # Retire the K16 results in order, pairing adjacent FP32 lanes.
            for pos in range(len(group) * 4):
                i, pair = divmod(pos, 4)
                k, row, col = group[i]
                scale = address(k) + 2 + col
                c = acc + 8 * (col * pitch + first_row + row) + 2 * pair
                r = work + 8 * i + 2 * pair
                block.append(
                    f"v_dual_fmac_f32 v{c}, v{r}, $"
                    + str(scale)
                    + f" :: v_dual_fmac_f32 v{c + 1}, v{r + 1}, $"
                    + str(scale)
                )
        return block

    result = []
    for t in range(depth - 1):
        result.extend(lines_for_load(t))
    for t in range(steps):
        ahead = t + depth - 1
        load = lines_for_load(ahead) if ahead < steps else []
        if issue == 0:
            result.extend(load)
            load = []
            keep = min(depth - 1, steps - 1 - t)
        else:
            keep = min(depth - 2, steps - 1 - t)
        result.append(f"s_wait_dscnt {keep * (width_a + width_b)}")
        part = emit_compute(t)
        if issue == 1:
            result.extend(load)
            load = []
        for i, line in enumerate(part):
            result.append(line)
            if load and i % 2 == 0:
                result.append(load.pop(0))
        result.extend(load)
    return "\n".join(result), binding


def _scale_pair(word, index):
    # Each word has four adjacent K16 scales. One conversion returns two
    # FP32 numbers and the neighboring K16 steps share that instruction.
    values = fx.make_rmem_tensor(2, fx.Float32)
    if fx.const_expr(index < 2):
        asm = "v_cvt_pk_f32_fp8_e64 $0, $1 op_sel:[0,0]"
    else:
        asm = "v_cvt_pk_f32_fp8_e64 $0, $1 op_sel:[1,0]"
    pair = llvm.inline_asm(
        ir.VectorType.get([2], fx.Float32.ir_type),
        [word.ir_value()],
        asm,
        "=v,v",
        has_side_effects=False,
    )
    values.store(pair)
    return values[index % 2]


@flyc.kernel
def _panel_impl(
    a: fx.Tensor,
    scale_a: fx.Tensor,
    w: fx.Tensor,
    scales: fx.Tensor,
    factors: fx.Tensor,
    order: fx.Tensor,
    tiles: fx.Tensor,
    total: fx.Tensor,
    weights: fx.Tensor,
    out: fx.Tensor,
    arrivals: fx.Tensor,
    encoded: fx.Tensor,
    dynamic: fx.Tensor,
    route_ids: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP: fx.Constexpr,
    ACT: fx.Constexpr,
    LAYOUT: fx.Constexpr,
):
    (
        BM,
        BN,
        BK,
        GM,
        GN,
        MASKED,
        TIE,
        LANES,
        SORTED,
        STRIPE,
        WINDOWS,
        APOL,
        WPOL,
        SPOL,
        UNROLL,
        DOUBLE,
        FAST,
        ROUND,
        STATIC,
        GRID,
        EARLY,
        SHIFT,
        PACK_OUT,
        SKIP,
        FLEX,
        TRANSFER,
        FETCH,
        WHOLE,
        CACHE,
        DISTANCE,
        META,
        STAGGER,
        DPOL,
        WAVE_MAP,
        BANK,
        ISSUE,
        _,
        CVT_PAIR,
        CODE,
        VECTOR,
        TAIL,
        VISIT,
        SLAB,
        FOLD,
        OFFSET,
        FRINGE,
        MODE,
        SPLIT_BANDS,
        HEIGHT_TAG,
        READ_ORDER,
    ) = LAYOUT
    AHEAD = 1 if DISTANCE else 0
    PAIR = ACT != DOWN
    REPS = 2 if PAIR else 1
    NC = N
    CW, RW = (BN // GN, BM // GM)
    NT = CW * RW * WAVE
    GROUPS = BK // 16
    RESIDUE = K % BK
    SCALE_WIDTH = (8 if FRINGE & 1 else 4) if RESIDUE else GROUPS
    B_GROUPS = BK // 32
    A_GROUPS = BK // 16
    A_COUNT = BM * A_GROUPS
    B_COUNT = BN * REPS * B_GROUPS
    A_LOADS = (A_COUNT + NT - 1) // NT
    B_LOADS = (B_COUNT + NT - 1) // NT
    S_COUNT = BN * REPS
    COLS = GN // 16
    BANDS = GM // 16
    SLOTS = GM // 2
    S_LOADS = COLS * REPS
    STRIDE_A = BM * BK
    STRIDE_B = BN * REPS * BK
    BUFFERS = 2 if DOUBLE else 1
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

    def sync():
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

    STEPS = K // BK
    tid = fx.thread_idx.x
    lane, wave = (tid % WAVE, tid // WAVE)
    if fx.const_expr(WAVE_MAP):
        wave = (RW - 1 - wave // CW) * CW + wave % CW
    half = lane // 16

    def height(rows):
        if fx.const_expr(SPLIT_BANDS):
            # Divide only the live 16-row bands among waves. The first
            # waves take one extra band when the division has a remainder.
            group = wave // CW
            bands = fx.ceildiv(rows, 16)
            return (
                bands // RW + (group < bands % RW).select(fx.Int32(1), fx.Int32(0))
            ) * 16
        if fx.const_expr(FLEX == 3):
            current = (rows <= RW * 16).select(fx.Int32(16), fx.Int32(GM))
            if fx.const_expr(GM > 32):
                current = (rows <= RW * 32).select(
                    fx.min(current, fx.Int32(32)), current
                )
            return current
        return fx.Int32(GM)

    def begin(rows):
        if fx.const_expr(SPLIT_BANDS):
            group = wave // CW
            bands = fx.ceildiv(rows, 16)
            return (bands // RW * group + fx.min(group, bands % RW)) * 16
        if fx.const_expr(FLEX == 3):
            return wave // CW * height(rows)
        return wave // CW * GM

    n_base = wave % CW * GN

    def scale_col(num):
        return n_base + lane % 16 + num % COLS * 16

    if fx.const_expr(GRID):
        tile = fx.block_idx.y
        ordinal = fx.block_idx.x
    else:
        tile = fx.block_idx.x // (NC // BN)
        ordinal = fx.block_idx.x % (NC // BN)
    extent = fx.get_scalar(tiles.shape[0])
    if fx.const_expr(PAIR or MODE <= 8):
        tile, ordinal = _visit(tile, ordinal, extent, NC // BN, VISIT)
    COMPACT = MODE > 4 and (not PAIR)
    SWEEP = MODE > 8 and (not PAIR)
    ROLL = max(1, STRIPE // BN)
    if fx.const_expr(SWEEP):
        tile = fx.block_idx.x // ROLL
        group_index = fx.block_idx.y
        ordinal = group_index * ROLL + fx.block_idx.x % ROLL
    column_base = ordinal * BN
    if fx.const_expr(STATIC):
        NROWS = 2 * N if PAIR else N * WINDOWS
        WIDTH = 2 * N if PAIR else N
        E = fx.get_scalar(factors.shape)
        w = fx.make_view(
            fx.get_iter(w),
            fx.make_layout((E, WIDTH, K // 2), (NROWS * (K // 2), K // 2, 1)),
        )
        scales = fx.make_view(
            fx.get_iter(scales),
            fx.make_layout((E, WIDTH, K // 16), (NROWS * (K // 16), K // 16, 1)),
        )
        a = fx.make_view(
            fx.get_iter(a), fx.make_layout((fx.get_scalar(a.shape[0]), K), (K, 1))
        )
        WOUT = STRIPE if STRIPE else N
        out = fx.make_view(
            fx.get_iter(out),
            fx.make_layout((fx.get_scalar(out.shape[0]), WOUT), (WOUT, 1)),
        )
        tiles = fx.make_view(
            fx.get_iter(tiles),
            fx.make_layout((fx.get_scalar(tiles.shape[0]), 3), (3, 1)),
        )

    def broadcast(value, slot):
        if fx.const_expr(FETCH == 1):
            remote = value.ir_value()
            pattern = 286331153 * (slot % 16)
            code = fx.Int32(
                pattern if pattern < 2147483648 else pattern - 4294967296
            ).ir_value()
            return fx.Int32(
                fx.rocdl.permlanex16(
                    remote.type, remote, remote, code, code, True, False
                )
            )
        return fx.shuffle_idx(value, half * 16 + slot % 16, WAVE)

    def token(route):
        return (
            route >> TOP.bit_length() - 1
            if SHIFT and TOP & TOP - 1 == 0
            else route // TOP
        )

    def route_values(pos):
        if fx.const_expr(FOLD):
            mult = scale_a[pos]
            coeff = fx.Float32(1.0)
        else:
            pair = fx.make_rmem_tensor(2, fx.Float32)
            refs = fx.flat_divide(scale_a, (2,))
            fx.copy(
                fx.make_copy_atom(fx.UniversalCopy64b(), fx.Float32),
                fx.slice(refs, (None, pos)),
                pair,
            )
            mult = pair[0]
            coeff = pair[1]
        return (mult, coeff)

    activations = _slab_view(a, K, SLAB) if SLAB else a
    av = fx.flat_divide(
        fx.rocdl.make_buffer_tensor(activations, max_size=False), (1, 16)
    )
    bv = fx.flat_divide(fx.rocdl.make_buffer_tensor(w, max_size=False), (1, 1, 16))
    sv = fx.flat_divide(
        fx.rocdl.make_buffer_tensor(scales, max_size=False), (1, 1, SCALE_WIDTH)
    )
    read_a = fx.make_copy_atom(fx.rocdl.BufferCopy128b(APOL), fx.Float8E4M3FN)
    read_b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(WPOL), fx.Uint8)
    read_s = fx.make_copy_atom(
        fx.rocdl.BufferCopy16b(SPOL)
        if GROUPS == 2
        else fx.rocdl.BufferCopy32b(SPOL)
        if SCALE_WIDTH == 4
        else fx.rocdl.BufferCopy64b(SPOL)
        if SCALE_WIDTH == 8
        else fx.rocdl.BufferCopy128b(SPOL),
        fx.Uint8,
    )
    if fx.const_expr(CACHE):
        span = UNROLL * GROUPS
        reserved = fx.make_rmem_tensor(span * S_LOADS, fx.Uint8)
        full_scales = fx.flat_divide(reserved, (span,))
        scaled = fx.flat_divide(reserved, (GROUPS,))
        if fx.const_expr(CACHE and STEPS % UNROLL):
            sw = fx.make_view(
                fx.get_iter(scales),
                fx.make_layout(
                    (E, WIDTH, STEPS - UNROLL + 1, span),
                    (NROWS * (K // 16), K // 16, GROUPS, 1),
                ),
            )
            sv_pack = fx.rocdl.make_buffer_tensor(sw, max_size=False)
        else:
            sv_pack = fx.flat_divide(
                fx.rocdl.make_buffer_tensor(scales, max_size=False), (1, 1, span)
            )
        scale_load = fx.make_copy_atom(
            fx.rocdl.BufferCopy64b(SPOL)
            if span == 8
            else fx.rocdl.BufferCopy128b(SPOL),
            fx.Uint8,
        )
    copy_a = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Float8E4M3FN)
    copy_b = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Uint8)
    copy_s = fx.make_copy_atom(fx.UniversalCopy(GROUPS * 8), fx.Uint8)
    alloc = fx.SharedAllocator()

    lhs = (
        alloc.allocate(fx.Array[fx.Float8E4M3FN, STRIDE_A * BUFFERS, 16])
        .peek()
        .view(fx.make_layout((BM, BK), (BK, 1)))
    )
    rhs = (
        alloc.allocate(fx.Array[fx.Uint8, STRIDE_B * BUFFERS, 16])
        .peek()
        .view(fx.make_layout((BN * REPS, BK), (BK, 1)))
    )
    lhs = _swizzle(lhs, BK)
    rhs = _swizzle(rhs, BK)
    length = 1 + NT // 32 if PAIR else BM + 1 if COMPACT else BM
    finished = (
        alloc.allocate(fx.Array[fx.Int32, length, 16])
        .peek()
        .view(fx.make_layout(length, 1))
        if MODE
        else arrivals
    )
    storage_spaces = ir.ArrayAttr.get(
        [
            ir.Attribute.parse("#gpu.address_space<global>"),
            ir.Attribute.parse("#gpu.address_space<workgroup>"),
        ]
    )

    def publish_global():
        fx.barrier(address_spaces=storage_spaces, scope=gpu.BarrierScope.Workgroup)

    A_ROWS = A_LOADS
    a_indices = fx.make_rmem_tensor(A_ROWS, fx.Int32)
    buf_a = fx.make_rmem_tensor(A_LOADS * 16, fx.Float8E4M3FN)
    buf_b = fx.make_rmem_tensor(B_LOADS * 16, fx.Uint8)
    buf_s = fx.make_rmem_tensor(S_LOADS * GROUPS, fx.Uint8)
    active_s = fx.make_rmem_tensor(COLS * REPS * GROUPS, fx.Uint8)
    dst_a = fx.flat_divide(buf_a, (16,))
    dst_b = fx.flat_divide(buf_b, (16,))
    dst_s = fx.flat_divide(buf_s, (GROUPS,))
    if fx.const_expr(AHEAD):
        incoming_a = fx.make_rmem_tensor(A_LOADS * 16, fx.Float8E4M3FN)
        incoming_b = fx.make_rmem_tensor(B_LOADS * 16, fx.Uint8)
        incoming_s = fx.make_rmem_tensor(S_LOADS * GROUPS, fx.Uint8)
        target_a = fx.flat_divide(incoming_a, (16,))
        target_b = fx.flat_divide(incoming_b, (16,))
        target_s = fx.flat_divide(incoming_s, (GROUPS,))
    else:
        target_a, target_b, target_s = dst_a, dst_b, dst_s

    def advance():
        buf_a.store(incoming_a.load())
        buf_b.store(incoming_b.load())
        buf_s.store(incoming_s.load())

    right = fx.make_view(fx.get_iter(a), fx.make_layout((16, 16), (16, 1)))
    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.Float8E4M3FN, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 1, 0)))
    thread = mma.thr_slice(lane)
    b = thread.make_fragment_B(right)
    acc = fx.make_rmem_tensor(COLS * REPS * SLOTS, fx.Float32)
    if fx.const_expr(BANK):
        bank_levels = K // BK
        bank_span = (1, 2, 4, 1)[TRANSFER % 4]
        bank_vector = bank_span * GROUPS
        bank_gap = 1 if TRANSFER % 4 == 3 else 0
        if fx.const_expr(TRANSFER < 4):
            bank_size = (S_COUNT + bank_gap) * bank_levels * GROUPS
            bank_stride = (GROUPS, (S_COUNT + bank_gap) * GROUPS, 1)
        else:
            bank_size = S_COUNT * (bank_levels + bank_gap) * GROUPS
            bank_stride = ((bank_levels + bank_gap) * GROUPS, GROUPS, 1)
        bank = (
            alloc.allocate(fx.Array[fx.Uint8, bank_size, 16])
            .peek()
            .view(fx.make_layout((S_COUNT, bank_levels, GROUPS), bank_stride))
        )
        scale_rows = fx.flat_divide(
            fx.rocdl.make_buffer_tensor(scales, max_size=False), (1, 1, bank_vector)
        )
        scale_read = fx.make_copy_atom(
            fx.rocdl.BufferCopy32b(SPOL)
            if bank_vector == 4
            else fx.rocdl.BufferCopy64b(SPOL)
            if bank_vector == 8
            else fx.rocdl.BufferCopy128b(SPOL),
            fx.Uint8,
        )

    def place(row, stage):
        return row

    def load_bank(expert):
        count = S_COUNT * (bank_levels // bank_span)

        def put(point):
            row = point // (bank_levels // bank_span)
            chunk = point % (bank_levels // bank_span)
            column = column_base + row % BN + row // BN * N
            packed = fx.make_rmem_tensor(bank_vector, fx.Uint8)
            source = fx.slice(scale_rows, (0, 0, None, expert, column, chunk))
            fx.copy(scale_read, source, packed)
            pieces = fx.flat_divide(packed, (GROUPS,))
            for off in fx.range_constexpr(bank_span):
                target = fx.slice(
                    bank,
                    (
                        place(row, chunk * bank_span + off),
                        chunk * bank_span + off,
                        None,
                    ),
                )
                fx.copy(copy_s, fx.slice(pieces, (None, off)), target)

        for j in fx.range_constexpr((count + NT - 1) // NT):
            point = tid + j * NT
            if True if (j + 1) * NT <= count else point < count:
                put(point)

    def rotate(expert, stage):
        if fx.const_expr(STAGGER):
            steps = K // BK
            shift = (STAGGER - 1) % 4
            policy = (STAGGER - 1) // 4
            q = column_base // BN
            if fx.const_expr(policy == 0):
                start = (q << shift) % steps
            elif fx.const_expr(policy == 1):
                start = (tile << shift) % steps
            elif fx.const_expr(policy == 2):
                start = (q + tile << shift) % steps
            else:
                start = ((q ^ expert << 1) << shift) % steps
            raw = stage + start
            stage = (raw >= steps).select(raw - steps, raw)
        return stage

    def read_bank(expert, stage):
        if fx.const_expr(STAGGER):
            stage = rotate(expert, stage)
        codes = fx.flat_divide(active_s, (GROUPS,))
        for j in fx.range_constexpr(COLS * REPS):
            row = scale_col(j) + j // COLS * BN
            fx.copy(
                copy_s,
                fx.slice(bank, (place(row, stage), stage, None)),
                fx.slice(codes, (None, j)),
            )

    def offset_copy(view, target, row, col, vector, scalar, width, policy, split):
        if fx.const_expr(split):
            point = fx.make_coord(row, column_base, 0)
            base = fx.get_scalar(fx.crd2idx(point, view.layout))
            step = fx.get_scalar(
                fx.crd2idx(fx.make_coord(0, col - column_base, 0), view.layout)
            )
            address = step + vector
            common = base + scalar
        else:
            point = fx.make_coord(row, col, 0)
            address = fx.get_scalar(fx.crd2idx(point, view.layout)) + vector
            common = scalar
        data = fx.rocdl.make_buffer_tensor(view, max_size=False)
        resource = fx.rocdl.get_buffer_rsrc(fx.get_iter(data))
        if fx.const_expr(width == 4):
            word = fx.rocdl.raw_ptr_buffer_load(
                fx.Uint32.ir_type,
                resource,
                fx.Int32(address),
                fx.Int32(common),
                aux=policy,
            )
            words = fx.make_rmem_tensor(1, fx.Uint32)
            words[0] = fx.Uint32(word)
        else:
            words = fx.make_rmem_tensor(width // 4, fx.Uint32)
            value = fx.rocdl.raw_ptr_buffer_load(
                words.load().type,
                resource,
                fx.Int32(address),
                fx.Int32(common),
                aux=policy,
            )
            words.store(value)
        target.store(words.load().bitcast(fx.Uint8))

    def offset_input(target, row, chunk, stage):
        data = fx.rocdl.make_buffer_tensor(a, max_size=False)
        resource = fx.rocdl.get_buffer_rsrc(fx.get_iter(data))
        point = fx.make_coord(row, chunk * 16)
        address = fx.get_scalar(fx.crd2idx(point, a.layout))
        width = 4
        words = fx.make_rmem_tensor(width, fx.Uint32)
        value = fx.rocdl.raw_ptr_buffer_load(
            words.load().type,
            resource,
            fx.Int32(address),
            fx.Int32(stage * BK),
            aux=APOL,
        )
        words.store(value)
        target.store(words.load().bitcast(fx.Float8E4M3FN))

    # Read a K panel of checkpoint bytes, matching scales and routed FP8 rows.
    def fetch(expert, stage, which, last=False):
        if fx.const_expr(STAGGER and (not last)):
            stage = rotate(expert, stage)
        for j in fx.range_constexpr(B_LOADS):
            point = tid + j * NT
            row = point // B_GROUPS
            col = column_base + row % BN + row // BN * N
            chunk = stage * B_GROUPS + tid % B_GROUPS
            if fx.const_expr(last):
                chunk = fx.min(chunk, fx.Int32(K // 32 - 1))
            src = fx.slice(bv, (0, 0, None, expert, col, chunk))
            if True if (j + 1) * NT <= B_COUNT else point < B_COUNT:
                if fx.const_expr(OFFSET & 2):
                    offset_copy(
                        w,
                        fx.slice(target_b, (None, j)),
                        expert,
                        col,
                        tid % B_GROUPS * 16,
                        stage * (BK // 2),
                        16,
                        WPOL,
                        OFFSET & 8,
                    )
                else:
                    fx.copy(read_b, src, fx.slice(target_b, (None, j)))
        if fx.const_expr(RESIDUE):
            chunks = fx.flat_divide(buf_s, (SCALE_WIDTH,))
            units = GROUPS // SCALE_WIDTH
            for j in fx.range_constexpr(S_LOADS):
                col = column_base + scale_col(j) + j // COLS * N
                for unit in fx.range_constexpr(units):
                    pos = stage * units + unit
                    if fx.const_expr(last and unit >= RESIDUE // (16 * SCALE_WIDTH)):
                        pos = K // (16 * SCALE_WIDTH) - 1
                    src = fx.slice(sv, (0, 0, None, expert, col, pos))
                    fx.copy(read_s, src, fx.slice(chunks, (None, j * units + unit)))
        elif fx.const_expr(CACHE):
            for j in fx.range_constexpr(S_LOADS):
                col = column_base + scale_col(j) + j // COLS * N
                if fx.const_expr(which % UNROLL == 0):
                    if fx.const_expr(STEPS % UNROLL):
                        src = fx.slice(sv_pack, (expert, col, stage, None))
                    else:
                        src = fx.slice(
                            sv_pack, (0, 0, None, expert, col, stage // UNROLL)
                        )
                    if fx.const_expr(OFFSET & 4):
                        offset_copy(
                            scales,
                            fx.slice(full_scales, (None, j)),
                            expert,
                            col,
                            0,
                            stage * GROUPS,
                            span,
                            SPOL,
                            OFFSET & 8,
                        )
                    else:
                        fx.copy(scale_load, src, fx.slice(full_scales, (None, j)))
                fx.copy(
                    copy_s,
                    fx.slice(scaled, (None, j * UNROLL + which % UNROLL)),
                    fx.slice(target_s, (None, j)),
                )
        elif fx.const_expr(not BANK):
            for j in fx.range_constexpr(S_LOADS):
                col = column_base + scale_col(j) + j // COLS * N
                src = fx.slice(sv, (0, 0, None, expert, col, stage))
                if fx.const_expr(OFFSET & 4):
                    offset_copy(
                        scales,
                        fx.slice(target_s, (None, j)),
                        expert,
                        col,
                        0,
                        stage * GROUPS,
                        GROUPS,
                        SPOL,
                        OFFSET & 8,
                    )
                else:
                    fx.copy(read_s, src, fx.slice(target_s, (None, j)))
        for j in fx.range_constexpr(A_LOADS):
            point = tid + j * NT
            chunk = stage * A_GROUPS + tid % A_GROUPS
            if fx.const_expr(last):
                chunk = fx.min(chunk, fx.Int32(K // 16 - 1))
            if fx.const_expr(SLAB):
                r, c = _slab_pos(
                    a_indices[j], chunk, fx.get_scalar(a.shape[0]), K, 16, SLAB
                )
                if fx.const_expr(SKIP == 1):
                    r = (a_indices[j] >= 0).select(r, fx.Int32(-1))
                src = fx.slice(av, (0, None, r, c))
            else:
                src = fx.slice(av, (0, None, a_indices[j], chunk))
            if fx.const_expr(SKIP >= 2):
                if a_indices[j] >= 0:
                    if fx.const_expr(OFFSET & 1):
                        offset_input(
                            fx.slice(target_a, (None, j)),
                            a_indices[j],
                            tid % A_GROUPS,
                            stage,
                        )
                    else:
                        fx.copy(read_a, src, fx.slice(target_a, (None, j)))
            elif True if (j + 1) * NT <= A_COUNT else point < A_COUNT:
                if fx.const_expr(OFFSET & 1):
                    offset_input(
                        fx.slice(target_a, (None, j)),
                        a_indices[j],
                        tid % A_GROUPS,
                        stage,
                    )
                else:
                    fx.copy(read_a, src, fx.slice(target_a, (None, j)))

    def publish_b(target, j, point):
        row = point // B_GROUPS
        chunk = point % B_GROUPS
        words = buf_b.load().bitcast(fx.Uint32)
        for word in fx.range_constexpr(4):
            pair = fx.make_rmem_tensor(2, fx.Uint32)
            pair[0], pair[1] = _weight_codes(fx.Uint32(words[j * 4 + word]), CODE)
            codes = fx.make_rmem_tensor(8, fx.Uint8)
            codes.store(pair.load().bitcast(fx.Uint8))
            fx.copy(copy_b, codes, fx.slice(target, (0, None, row, chunk * 4 + word)))

    def publish_a(target, j, point):
        source = fx.flat_divide(buf_a, (8,))
        for word in fx.range_constexpr(2):
            src = fx.slice(source, (None, j * 2 + word))
            dst = fx.slice(
                target, (0, None, point // A_GROUPS, point % A_GROUPS * 2 + word)
            )
            fx.copy(copy_a, src, dst)

    def put_weights(which):
        target_b = fx.flat_divide(_stage(rhs, which, STRIDE_B), (1, 8))
        for j in fx.range_constexpr(B_LOADS):
            point = tid + j * NT
            if True if (j + 1) * NT <= B_COUNT else point < B_COUNT:
                publish_b(target_b, j, point)

    def put_rows(which):
        target_a = fx.flat_divide(_stage(lhs, which, STRIDE_A), (1, 8))
        for j in fx.range_constexpr(A_LOADS):
            point = tid + j * NT
            if fx.const_expr(SKIP == 3):
                if a_indices[j] >= 0:
                    publish_a(target_a, j, point)
            elif True if (j + 1) * NT <= A_COUNT else point < A_COUNT:
                publish_a(target_a, j, point)

    def publish(which, finish):
        if fx.const_expr(not BANK):
            active_s.store(buf_s.load())
        put_weights(which)
        put_rows(which)
        if fx.const_expr(finish):
            sync()

    def read_scale(word, index):
        if fx.const_expr(CVT_PAIR):
            return _scale_pair(word, index)
        else:
            return _scale_lane(word, index)

    # Accumulate each group of 16 with its own scale before advancing K.
    def multiply(which, base, live, sums, end=GROUPS, first=0, write_next=False):
        model = fx.make_view(fx.get_iter(a), fx.make_layout((live, 16), (16, 1)))
        left = thread.make_fragment_A(model)
        partial = thread.make_fragment_C(model)
        source_a = fx.flat_divide(_stage(lhs, which, STRIDE_A), (1, 8))
        source_b = fx.flat_divide(_stage(rhs, which, STRIDE_B), (1, 8))
        if fx.const_expr(READ_ORDER and end == GROUPS):
            COUNT_REGS = SLOTS * COLS * REPS
            LENGTH = 16 if COUNT_REGS == 48 else min(32, COUNT_REGS)
            PORTIONS = COUNT_REGS // LENGTH
            split_regs = fx.flat_divide(sums, (LENGTH,))
            args = []
            for block in fx.range_constexpr(PORTIONS):
                args.append(fx.slice(split_regs, (None, block)).load())
            x_base = fx.Uint32(fx.ptrtoint(fx.get_iter(_stage(lhs, which, STRIDE_A))))
            w_base = fx.Uint32(fx.ptrtoint(fx.get_iter(_stage(rhs, which, STRIDE_B))))
            x_row = (base + lane % 16) * BK
            w_row = (n_base + lane % 16) * BK
            x_shift = x_row >> 4 & BK - 8 ^ half * 8
            w_shift = w_row >> 4 & BK - 8 ^ half * 8
            for step in fx.range_constexpr(GROUPS):
                args.append(
                    (x_base + fx.Uint32(x_row + (x_shift ^ step * 16))).ir_value()
                )
                args.append(
                    (w_base + fx.Uint32(w_row + (w_shift ^ step * 16))).ir_value()
                )
                for col in fx.range_constexpr(COLS * REPS):
                    if fx.const_expr(LANES):
                        sw = active_s.load().bitcast(fx.Uint32)
                        scale = read_scale(
                            fx.Uint32(sw[(col * GROUPS + step) // 4]),
                            (col * GROUPS + step) % 4,
                        )
                    else:
                        scale = _scale_value(active_s[col * GROUPS + step].to(fx.Int32))
                    args.append(scale.ir_value())
            asm, bindings = _matrix_schedule(
                live // 16, COLS, REPS, BN, BK, READ_ORDER, BANDS, first // 16
            )
            if fx.const_expr(PORTIONS == 1):
                sums.store(
                    llvm.inline_asm(
                        args[0].type, args, asm, bindings, has_side_effects=True
                    )
                )
            else:
                if fx.const_expr(PORTIONS == 4):
                    result_type = ir.Type.parse(
                        "!llvm.struct<(vector<32xf32>, vector<32xf32>, "
                        "vector<32xf32>, vector<32xf32>)>"
                    )
                elif fx.const_expr(PORTIONS == 3 and LENGTH == 32):
                    result_type = ir.Type.parse(
                        "!llvm.struct<(vector<32xf32>, vector<32xf32>, vector<32xf32>)>"
                    )
                elif fx.const_expr(PORTIONS == 3):
                    result_type = ir.Type.parse(
                        "!llvm.struct<(vector<16xf32>, vector<16xf32>, vector<16xf32>)>"
                    )
                else:
                    result_type = ir.Type.parse(
                        "!llvm.struct<(vector<32xf32>, vector<32xf32>)>"
                    )
                result = llvm.inline_asm(
                    result_type, args, asm, bindings, has_side_effects=True
                )
                for block in fx.range_constexpr(PORTIONS):
                    fx.slice(split_regs, (None, block)).store(
                        llvm.extractvalue(args[0].type, result, [block])
                    )
        else:
            for step in fx.range_constexpr(end):
                for band in fx.range_constexpr(live // 16):
                    src = fx.slice(
                        source_a,
                        (0, None, base + lane % 16 + band * 16, step * 2 + half),
                    )
                    fx.copy(copy_a, src, fx.slice(left, (None, band, 0)))
                for col in fx.range_constexpr(COLS * REPS):
                    n = scale_col(col) + col // COLS * BN
                    src = fx.slice(source_b, (0, None, n, step * 2 + half))
                    data = fx.make_rmem_tensor(8, fx.Uint8)
                    fx.copy(copy_b, src, data)
                    b.store(data.load().bitcast(fx.Float8E4M3FN))
                    if fx.const_expr(LANES):
                        sw = active_s.load().bitcast(fx.Uint32)
                        scale = read_scale(
                            fx.Uint32(sw[(col * GROUPS + step) // 4]),
                            (col * GROUPS + step) % 4,
                        )
                    else:
                        scale = _scale_value(active_s[col * GROUPS + step].to(fx.Int32))
                    partial.fill(0)
                    fx.gemm(atom, partial, left, b, partial)
                    for slot in fx.range_constexpr(live // 2):
                        index = col * SLOTS + slot + first // 2
                        sums[index] = _fma(partial[slot], scale, sums[index])

    def compute(which, rows, sums):
        base = begin(rows)
        count = (
            fx.min(rows - base, height(rows))
            if SPLIT_BANDS
            else height(rows)
            if FLEX == 3
            else rows - base
        )
        if fx.const_expr(SPLIT_BANDS):
            # This schedule uses GM=48. Keep the K16 order for each band.
            if count > 32:
                multiply(which, base, 48, sums)
            elif count > 16:
                multiply(which, base, 32, sums)
            else:
                multiply(which, base, 16, sums)
        elif fx.const_expr(FLEX >= 2 and GM > 32):
            if count <= 16:
                multiply(which, base, 16, sums)
            elif count <= 32:
                multiply(which, base, 32, sums)
            else:
                multiply(which, base, GM, sums)
        elif fx.const_expr(FLEX and GM > 16):
            if count <= 16:
                multiply(which, base, 16, sums)
            else:
                multiply(which, base, GM, sums)
        else:
            multiply(which, base, GM, sums)

    # Overlap the next read with matrix work on the staged operands.
    def step_panel(expert, rows, stage, which, more=True, live=0):
        if fx.const_expr(AHEAD):
            advance()
            if fx.const_expr(more):
                # Select the scale bytes for the prefetched panel.
                fetch(expert, stage + AHEAD, which + AHEAD)
                fx.rocdl.sched_barrier(0)
        else:
            fetch(expert, stage, which)
        if fx.const_expr(BANK):
            read_bank(expert, stage - 1)
        if fx.const_expr(live):
            multiply((which - 1) % BUFFERS, begin(rows), live, acc)
        elif begin(rows) < rows:
            compute((which - 1) % BUFFERS, rows, acc)
        if fx.const_expr(ISSUE):
            width = 1 << (ISSUE - 1) % 4
            pattern = (ISSUE - 1) // 4
            calls = BANDS * COLS * REPS * GROUPS
            for _ in fx.range_constexpr(calls // width):
                if fx.const_expr(pattern == 5):
                    fx.rocdl.sched_group_barrier(8, width, 0)
                if fx.const_expr(pattern >= 2):
                    fx.rocdl.sched_group_barrier(256, width, 0)
                if fx.const_expr(pattern != 2):
                    count = (4, 8, 0, 4, 8, 6)[pattern]
                    fx.rocdl.sched_group_barrier(2, width * count, 0)
                if fx.const_expr(pattern != 5):
                    fx.rocdl.sched_group_barrier(8, width, 0)
        if fx.const_expr(not DOUBLE):
            sync()
        publish(which % BUFFERS, True)

    active = tile < total[0 if PAIR else 1]
    if active:
        expert, first, rows = (tiles[tile, 0], tiles[tile, 1], tiles[tile, 2])
        m_base = begin(rows)
        limit = (
            fx.min(m_base + height(rows), rows) if FLEX == 3 or SPLIT_BANDS else rows
        )
        factor = fx.Float32(1.0) if FOLD >= 2 else factors[expert]
        if fx.const_expr(CODE >= 5):
            factor = factor * 64.0
        for j in fx.range_constexpr(A_ROWS):
            row = (tid + j * NT) // A_GROUPS
            pos = first + fx.min(row, rows - 1)
            index = token(order[pos]) if PAIR else pos
            if fx.const_expr(SKIP):
                a_indices[j] = (row < rows).select(index, fx.Int32(-1))
            else:
                a_indices[j] = index
        copy = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        writer = fx.make_tiled_copy_C(copy, mma).get_slice(lane)
        coords = fx.make_view(
            fx.make_int_tuple((0, 0)), fx.make_identity_layout((GM, 16))
        )
        owned = writer.partition_D(coords)
        if fx.const_expr(FETCH):
            count = (SLOTS + 15) // 16
            routes = fx.make_rmem_tensor(count, fx.Int32)
            row_factors = fx.make_rmem_tensor(count, fx.Float32)
            mixing = fx.make_rmem_tensor(count, fx.Float32)

            def gather(routes, row_factors, mixing):
                stride = fx.get_scalar(owned[1][0]) - fx.get_scalar(owned[0][0])
                base = fx.get_scalar(owned[0][0])
                if fx.const_expr(FETCH == 1):
                    base = fx.shuffle_xor(base, 16, WAVE)
                for batch in fx.range_constexpr(count):
                    step = 16 * batch + lane % 16
                    row = m_base + base + step // 8 * 16 + step % 8 * stride
                    pos = first + fx.min(row, rows - 1)
                    route = order[pos]
                    routes[batch] = route
                    one_scale = scale_a[token(route) if PAIR else pos]
                    if fx.const_expr(PAIR):
                        row_factors[batch] = one_scale
                    else:
                        one_weight = weights[route]
                        row_factors[batch] = one_scale
                        mixing[batch] = one_weight

            if fx.const_expr(EARLY):
                gather(routes, row_factors, mixing)
        elif fx.const_expr(EARLY):
            routed = fx.make_rmem_tensor(SLOTS, fx.Int32)
            row_scales = fx.make_rmem_tensor(SLOTS, fx.Float32)
            route_weights = fx.make_rmem_tensor(SLOTS, fx.Float32)
            for slot in fx.range_constexpr(SLOTS):
                local_row = m_base + fx.get_scalar(owned[slot][0])
                position = first + fx.min(local_row, rows - 1)
                idx = order[position]
                routed[slot] = idx
                if fx.const_expr(META):
                    row_scales[slot], route_weights[slot] = route_values(position)
                else:
                    row_scales[slot] = scale_a[token(idx) if PAIR else position]
                    if fx.const_expr(not PAIR):
                        route_weights[slot] = weights[idx]
        acc.fill(0)
        if fx.const_expr(BANK):
            load_bank(expert)
        fetch(expert, 0, 0)
        if fx.const_expr(HEIGHT_TAG):

            def fixed_loop(live):
                if fx.const_expr(CACHE and STEPS % UNROLL):
                    prefix = STEPS % UNROLL
                    for off in fx.range_constexpr(1, prefix):
                        step_panel(expert, rows, off, off, True, live)
                    for loop in range(STEPS // UNROLL):
                        for off in fx.range_constexpr(UNROLL):
                            step_panel(
                                expert,
                                rows,
                                prefix + loop * UNROLL + off,
                                off,
                                True,
                                live,
                            )
                else:
                    for loop in range((STEPS - 1) // UNROLL):
                        for off in fx.range_constexpr(UNROLL):
                            step_panel(
                                expert,
                                rows,
                                loop * UNROLL + off + 1,
                                off + 1,
                                True,
                                live,
                            )
                    for off in fx.range_constexpr((STEPS - 1) % UNROLL):
                        step_panel(
                            expert,
                            rows,
                            (STEPS - 1) // UNROLL * UNROLL + off + 1,
                            off + 1,
                            True,
                            live,
                        )

            publish(0, True)
            if rows <= RW * 16:
                fixed_loop(16)
            elif rows <= RW * 32:
                fixed_loop(32)
            else:
                fixed_loop(GM)
        elif fx.const_expr(AHEAD):
            advance()
            publish(0, True)
            fetch(expert, 1, 1)
            for loop in range((STEPS - 1 - AHEAD) // UNROLL):
                for off in fx.range_constexpr(UNROLL):
                    step_panel(expert, rows, loop * UNROLL + off + 1, off + 1)
            for off in fx.range_constexpr((STEPS - 1 - AHEAD) % UNROLL):
                step_panel(
                    expert,
                    rows,
                    (STEPS - 1 - AHEAD) // UNROLL * UNROLL + off + 1,
                    off + 1,
                )
            for off in fx.range_constexpr(AHEAD):
                step_panel(
                    expert, rows, STEPS - AHEAD + off, STEPS - AHEAD + off, False
                )
        else:
            publish(0, True)
            if fx.const_expr(CACHE and STEPS % UNROLL):
                prefix = STEPS % UNROLL
                for off in fx.range_constexpr(1, prefix):
                    step_panel(expert, rows, off, off)
                for loop in range(STEPS // UNROLL):
                    for off in fx.range_constexpr(UNROLL):
                        step_panel(expert, rows, prefix + loop * UNROLL + off, off)
            else:
                for loop in range((STEPS - 1) // UNROLL):
                    for off in fx.range_constexpr(UNROLL):
                        step_panel(expert, rows, loop * UNROLL + off + 1, off + 1)
                for off in fx.range_constexpr((STEPS - 1) % UNROLL):
                    step_panel(
                        expert, rows, (STEPS - 1) // UNROLL * UNROLL + off + 1, off + 1
                    )
        if fx.const_expr(BANK):
            read_bank(expert, STEPS - 1)
        if fx.const_expr(RESIDUE):
            if fx.const_expr(FRINGE & 6):
                last_b = RESIDUE // 32 if FRINGE & 2 else B_GROUPS
                last_a = RESIDUE // 16 if FRINGE & 4 else A_GROUPS
                count_b = BN * last_b
                count_a = BM * last_a
                read_rows = (count_a + NT - 1) // NT
                read_cols = (count_b + NT - 1) // NT
                for j in fx.range_constexpr(read_cols):
                    point = tid + j * NT
                    live = True if (j + 1) * NT <= count_b else point < count_b
                    if live:
                        col = column_base + point // last_b
                        word = point % last_b
                        if fx.const_expr(not FRINGE & 2):
                            word = fx.min(word, fx.Int32(RESIDUE // 32 - 1))
                        chunk = (K - RESIDUE) // 32 + word
                        src = fx.slice(bv, (0, 0, None, expert, col, chunk))
                        fx.copy(read_b, src, fx.slice(target_b, (None, j)))
                groups = RESIDUE // (SCALE_WIDTH * 16)
                chunks = fx.flat_divide(buf_s, (SCALE_WIDTH,))
                for j in fx.range_constexpr(S_LOADS):
                    col = column_base + n_base + lane % 16 + j * 16
                    for unit in fx.range_constexpr(groups):
                        pos = (K - RESIDUE) // (16 * SCALE_WIDTH) + unit
                        src = fx.slice(sv, (0, 0, None, expert, col, pos))
                        fx.copy(
                            read_s,
                            src,
                            fx.slice(
                                chunks, (None, j * (GROUPS // SCALE_WIDTH) + unit)
                            ),
                        )
                for j in fx.range_constexpr(read_rows):
                    point = tid + j * NT
                    live = True if (j + 1) * NT <= count_a else point < count_a
                    if live:
                        pos = first + fx.min(point // last_a, rows - 1)
                        word = point % last_a
                        if fx.const_expr(not FRINGE & 4):
                            word = fx.min(word, fx.Int32(RESIDUE // 16 - 1))
                        chunk = (K - RESIDUE) // 16 + word
                        src = fx.slice(av, (0, None, pos, chunk))
                        fx.copy(read_a, src, fx.slice(target_a, (None, j)))
                if begin(rows) < rows:
                    compute(0, rows, acc)
                sync()
                active_s.store(buf_s.load())
                short_w = fx.flat_divide(rhs, (1, 8))
                short_x = fx.flat_divide(lhs, (1, 8))
                for j in fx.range_constexpr(read_cols):
                    point = tid + j * NT
                    live = True if (j + 1) * NT <= count_b else point < count_b
                    if live:
                        publish_b(
                            short_w, j, point // last_b * B_GROUPS + point % last_b
                        )
                for j in fx.range_constexpr(read_rows):
                    point = tid + j * NT
                    live = True if (j + 1) * NT <= count_a else point < count_a
                    if live:
                        publish_a(
                            short_x, j, point // last_a * A_GROUPS + point % last_a
                        )
                sync()
            else:
                fetch(expert, STEPS, 0, True)
                if begin(rows) < rows:
                    compute(0, rows, acc)
                sync()
                publish(0, True)
            if begin(rows) < rows:
                multiply(0, begin(rows), GM, acc, RESIDUE // 16)
        elif begin(rows) < rows:
            compute((STEPS - 1) % BUFFERS, rows, acc)

        # Return only the rows named by the worklist entry.
        def finish(acc, out, weights):
            if fx.const_expr(TIE):
                PACK = TIE
                for i in fx.range_constexpr(COLS * REPS * SLOTS // PACK):
                    z = fx.make_rmem_tensor(PACK, fx.Float32)
                    for j in fx.range_constexpr(PACK):
                        z[j] = acc[i * PACK + j]
                    v = z.load()
                    z.store(
                        llvm.inline_asm(v.type, [v], "", "=v,0", has_side_effects=True)
                    )
                    for j in fx.range_constexpr(PACK):
                        acc[i * PACK + j] = z[j]
            if fx.const_expr(VECTOR):
                V = 2 << (VECTOR - 1) % 3
                if fx.const_expr(MASKED):
                    result = fx.flat_divide(
                        fx.rocdl.make_buffer_tensor(out, max_size=False), (1, V)
                    )
                    store = fx.make_copy_atom(
                        fx.rocdl.BufferCopy32b(DPOL)
                        if V == 2
                        else fx.rocdl.BufferCopy64b(DPOL)
                        if V == 4
                        else fx.rocdl.BufferCopy128b(DPOL),
                        fx.BFloat16,
                    )
                else:
                    result = fx.flat_divide(out, (1, V))
                    store = fx.make_copy_atom(fx.UniversalCopy(V * 16), fx.BFloat16)
                if fx.const_expr(FETCH and (not EARLY)):
                    gather(routes, row_factors, mixing)

                def stripe_output(complete):
                    for group in fx.range_constexpr(SLOTS // V):
                        raw = fx.make_rmem_tensor(COLS * V, fx.BFloat16)
                        dest = fx.Int32(0)
                        for j in fx.range_constexpr(V):
                            slot = group * V + j
                            row = m_base + fx.get_scalar(owned[slot][0])
                            pos = (
                                first + row
                                if complete
                                else first + fx.min(row, rows - 1)
                            )
                            if fx.const_expr(FETCH):
                                route = broadcast(routes[slot // 16], slot)
                                mult = broadcast(
                                    row_factors[slot // 16].bitcast(fx.Int32), slot
                                ).bitcast(fx.Float32)
                                if fx.const_expr(not PAIR):
                                    wt = broadcast(
                                        mixing[slot // 16].bitcast(fx.Int32), slot
                                    ).bitcast(fx.Float32)
                            elif fx.const_expr(EARLY):
                                route = routed[slot]
                                mult = row_scales[slot]
                                if fx.const_expr(not PAIR):
                                    wt = route_weights[slot]
                            else:
                                route = order[pos]
                                if fx.const_expr(META):
                                    mult, wt = route_values(pos)
                                else:
                                    mult = scale_a[token(route) if PAIR else pos]
                                    if fx.const_expr(not PAIR):
                                        wt = weights[route]
                            to = pos if PAIR or SORTED else route
                            if fx.const_expr(not complete):
                                to = (row < limit).select(to, fx.Int32(-1))
                            dest = (lane % V == j).select(to, dest)
                            for col in fx.range_constexpr(COLS):
                                index = col * SLOTS + slot
                                if fx.const_expr(PAIR):
                                    g = _rescale(
                                        _restore_value(acc[index], CODE),
                                        factor,
                                        mult,
                                        TAIL,
                                    )
                                    u = _rescale(
                                        _restore_value(acc[COLS * SLOTS + index], CODE),
                                        factor,
                                        mult,
                                        TAIL,
                                    )
                                    raw[col * V + j] = _output_pair(
                                        g, u, ACT, FAST, ROUND, PACK_OUT, TAIL
                                    )
                                else:
                                    raw[col * V + j] = _store_bf16(
                                        _weighted(
                                            _restore_value(acc[index], CODE),
                                            factor,
                                            mult,
                                            wt,
                                            TAIL,
                                        ),
                                        PACK_OUT,
                                    )
                        for col in fx.range_constexpr(COLS):
                            channel = column_base + n_base + col * 16 + lane % 16
                            data = fx.make_rmem_tensor(V, fx.BFloat16)
                            for j in fx.range_constexpr(V):
                                data[j] = raw[col * V + j]
                            packed = _transpose(data, lane, V, VECTOR >= 4)
                            if fx.const_expr(STRIPE):
                                row = (dest >= 0).select(
                                    dest
                                    + channel // STRIPE * fx.get_scalar(order.shape),
                                    fx.Int32(-1),
                                )
                                channel = channel % STRIPE
                            else:
                                row = dest
                            if True if MASKED or complete else row >= 0:
                                fx.copy(
                                    store,
                                    packed,
                                    fx.slice(result, (0, None, row, channel // V)),
                                )

                if fx.const_expr(WHOLE):
                    if m_base + GM <= limit:
                        stripe_output(True)
                    else:
                        stripe_output(False)
                else:
                    stripe_output(False)
            else:
                if fx.const_expr(MASKED):
                    result = fx.flat_divide(
                        fx.rocdl.make_buffer_tensor(out, max_size=False), (1, 1)
                    )
                    store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(DPOL), fx.BFloat16)
                if fx.const_expr(FETCH and (not EARLY)):
                    gather(routes, row_factors, mixing)

                def emit(slot, row, complete):
                    pos = first + row if complete else first + fx.min(row, rows - 1)
                    if fx.const_expr(FETCH):
                        route = broadcast(routes[slot // 16], slot)
                        multiplier = broadcast(
                            row_factors[slot // 16].bitcast(fx.Int32), slot
                        ).bitcast(fx.Float32)
                        if fx.const_expr(not PAIR):
                            coefficient = broadcast(
                                mixing[slot // 16].bitcast(fx.Int32), slot
                            ).bitcast(fx.Float32)
                    else:
                        route = routed[slot] if EARLY else order[pos]
                        if fx.const_expr(META):
                            if fx.const_expr(EARLY):
                                multiplier, coefficient = (
                                    row_scales[slot],
                                    route_weights[slot],
                                )
                            else:
                                multiplier, coefficient = route_values(pos)
                    for col in fx.range_constexpr(COLS):
                        index = col * SLOTS + slot
                        channel = column_base + n_base + col * 16 + lane % 16
                        if fx.const_expr(PAIR):
                            x_scale = (
                                multiplier
                                if FETCH or META
                                else row_scales[slot]
                                if EARLY
                                else scale_a[token(route)]
                            )
                            g = _rescale(
                                _restore_value(acc[index], CODE), factor, x_scale, TAIL
                            )
                            u = _rescale(
                                _restore_value(acc[COLS * SLOTS + index], CODE),
                                factor,
                                x_scale,
                                TAIL,
                            )
                            answer = _output_pair(
                                g, u, ACT, FAST, ROUND, PACK_OUT, TAIL
                            )
                            dest = pos
                        else:
                            scale = (
                                multiplier
                                if FETCH or META
                                else row_scales[slot]
                                if EARLY
                                else scale_a[pos]
                            )
                            coeff = (
                                coefficient
                                if FETCH or META
                                else route_weights[slot]
                                if EARLY
                                else weights[route]
                            )
                            weighted = _weighted(
                                _restore_value(acc[index], CODE),
                                factor,
                                scale,
                                coeff,
                                TAIL,
                            )
                            answer = _store_bf16(weighted, PACK_OUT)
                            dest = pos if SORTED else route
                            if fx.const_expr(STRIPE):
                                dest = dest + channel // STRIPE * fx.get_scalar(
                                    order.shape
                                )
                                channel = channel % STRIPE
                        if fx.const_expr(MASKED):
                            at = (
                                dest
                                if complete
                                else (row < limit).select(dest, fx.Int32(-1))
                            )
                            reg = fx.make_rmem_tensor(1, fx.BFloat16)
                            reg[0] = answer
                            fx.copy(
                                store, reg, fx.slice(result, (0, None, at, channel))
                            )
                        else:
                            out[dest, channel] = answer

                def output(complete):
                    for slot in fx.range_constexpr(SLOTS):
                        row = m_base + fx.get_scalar(owned[slot][0])
                        if True if complete or MASKED else row < limit:
                            emit(slot, row, complete)

                if fx.const_expr(WHOLE):
                    if m_base + GM <= limit:
                        output(True)
                    else:
                        output(False)
                else:
                    output(False)

        finish(acc, out, weights)
        if fx.const_expr(MODE):
            if tid == 0 if COMPACT else False:
                finished[BM] = fx.Int32(0)

            def finalize(finished, dynamic):
                publish_global()
                if fx.const_expr(PAIR):
                    GRAIN = (32, 16, 64)[(MODE - 1) % 3]
                    RECORD = (N // 8 + GRAIN - 1) // GRAIN
                    RING = NT // GRAIN
                    if tid == 0:
                        ticket = fx.atomic_add(
                            fx.get_iter(arrivals) + tile,
                            1,
                            ordering=fx.AtomicOrdering.AcqRel,
                            syncscope=fx.rocdl.SyncScope.Agent,
                        )
                        finished[0] = ticket
                    publish_global()
                    if finished[0] == N // BN - 1:
                        vec = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
                        write = fx.make_copy_atom(
                            fx.UniversalCopy64b(), fx.Float8E4M3FN
                        )
                        values = fx.flat_divide(out, (1, 8))
                        codes = fx.flat_divide(encoded, (1, 8))
                        pos = tid // GRAIN
                        enc_lane = tid % GRAIN
                        for start in range(0, BM, RING):
                            rel = pos + start
                            live = rel < rows
                            at = first + fx.min(rel, rows - 1)
                            vals = fx.make_rmem_tensor(8 * RECORD, fx.BFloat16)
                            vals.fill(0)
                            result_subview = fx.flat_divide(vals, (8,))
                            amax = fx.Float32(0)
                            if live:
                                for rep in fx.range_constexpr(RECORD):
                                    g = enc_lane + GRAIN * rep
                                    if g < N // 8:
                                        fx.copy(
                                            vec,
                                            fx.slice(values, (0, None, at, g)),
                                            fx.slice(result_subview, (None, rep)),
                                        )
                                    if fx.const_expr(MODE <= 3):
                                        for octet in fx.range_constexpr(8):
                                            amax = fx.maximumf(
                                                amax,
                                                fx.absf(
                                                    vals[rep * 8 + octet].to(fx.Float32)
                                                ),
                                            )
                                if fx.const_expr(MODE > 3):
                                    pairbits = vals.load().bitcast(fx.Uint32)
                                    both = fx.Uint32(0)
                                    for item in fx.range_constexpr(4 * RECORD):
                                        val = fx.Uint32(pairbits[item]) & 2147450879
                                        both = fx.Uint32(
                                            llvm.inline_asm(
                                                fx.Uint32.ir_type,
                                                [both.ir_value(), val.ir_value()],
                                                "v_pk_max_u16 $0, $1, $2",
                                                "=v,v,v",
                                                has_side_effects=False,
                                            )
                                        )
                                    amax = fx.maximumf(
                                        (both << 16).bitcast(fx.Float32),
                                        (both & fx.Uint32(4294901760)).bitcast(
                                            fx.Float32
                                        ),
                                    )
                            for bit in fx.range_constexpr(4 if GRAIN == 16 else 5):
                                amax = fx.maximumf(
                                    amax, fx.shuffle_xor(amax, 1 << bit, WAVE)
                                )
                            if fx.const_expr(GRAIN > 32):
                                if lane == 0:
                                    finished[tid // WAVE + 1] = amax.bitcast(fx.Int32)
                                sync()
                                amax = fx.maximumf(
                                    amax,
                                    finished[(tid // WAVE ^ 1) + 1].bitcast(fx.Float32),
                                )
                                sync()
                            factor_out = (amax == 0.0).select(
                                fx.Float32(1.0), amax * 0.002232142857142857
                            )
                            inv = 1.0 / factor_out
                            if live:
                                if enc_lane == 0:
                                    dynamic[at] = factor_out
                                for rep in fx.range_constexpr(RECORD):
                                    g = enc_lane + GRAIN * rep
                                    if g < N // 8:
                                        pair = fx.make_rmem_tensor(2, fx.Uint32)
                                        for parity in fx.range_constexpr(2):
                                            off = 8 * rep + parity
                                            pair[parity] = _pack_fp8(
                                                vals[off].to(fx.Float32) * inv,
                                                vals[off + 2].to(fx.Float32) * inv,
                                                vals[off + 4].to(fx.Float32) * inv,
                                                vals[off + 6].to(fx.Float32) * inv,
                                            )
                                        packed = fx.make_rmem_tensor(8, fx.Float8E4M3FN)
                                        packed.store(
                                            pair.load().bitcast(fx.Float8E4M3FN)
                                        )
                                        fx.copy(
                                            write,
                                            packed,
                                            fx.slice(codes, (0, None, at, g)),
                                        )
                else:
                    for batch in fx.range_constexpr((BM + NT - 1) // NT):
                        row = tid + NT * batch
                        if row < rows:
                            route = order[first + row]
                            token_id = token(route)
                            offset = token_id * (N // BN) + column_base // BN
                            ticket_down = fx.atomic_add(
                                fx.get_iter(arrivals) + offset,
                                1,
                                ordering=fx.AtomicOrdering.AcqRel,
                                syncscope=fx.rocdl.SyncScope.Agent,
                            )
                            if fx.const_expr(COMPACT):
                                if ticket_down == TOP - 1:
                                    final_index = fx.atomic_add(
                                        fx.get_iter(finished) + BM,
                                        1,
                                        syncscope=fx.rocdl.SyncScope.Workgroup,
                                    )
                                    finished[final_index] = token_id
                            else:
                                finished[row] = (ticket_down == TOP - 1).select(
                                    token_id, fx.Int32(-1)
                                )
                    publish_global()
                    RESULT_VEC = 1 << (MODE - 1) % 4
                    GROUP = BN // RESULT_VEC
                    ROWS = NT // GROUP
                    block = tid // GROUP
                    col = column_base // RESULT_VEC + tid % GROUP
                    atom = fx.make_copy_atom(
                        fx.UniversalCopy(16 * RESULT_VEC), fx.BFloat16
                    )
                    partials = fx.flat_divide(out, (1, RESULT_VEC))
                    final = fx.flat_divide(encoded, (1, RESULT_VEC))
                    count = finished[BM] if COMPACT else rows
                    input_column = col % (STRIPE // RESULT_VEC) if STRIPE else col
                    bias = (
                        column_base // STRIPE * fx.get_scalar(route_ids.shape)
                        if STRIPE
                        else 0
                    )
                    for start in range(0, count, ROWS):
                        rel = start + block
                        if rel < count:
                            chosen = finished[rel]
                            if True if COMPACT else chosen >= 0:
                                values = fx.make_rmem_tensor(
                                    TOP * RESULT_VEC, fx.BFloat16
                                )
                                result_subview = fx.flat_divide(values, (RESULT_VEC,))
                                for j in fx.range_constexpr(TOP):
                                    fx.copy(
                                        atom,
                                        fx.slice(
                                            partials,
                                            (
                                                0,
                                                None,
                                                bias + chosen * TOP + j,
                                                input_column,
                                            ),
                                        ),
                                        fx.slice(result_subview, (None, j)),
                                    )
                                reduced = fx.make_rmem_tensor(RESULT_VEC, fx.Float32)
                                reduced.fill(0)
                                for j in fx.range_constexpr(TOP):
                                    for q in fx.range_constexpr(RESULT_VEC):
                                        value = values[j * RESULT_VEC + q].to(
                                            fx.Float32
                                        )
                                        reduced[q] = reduced[q] + value
                                result = fx.make_rmem_tensor(RESULT_VEC, fx.BFloat16)
                                for q in fx.range_constexpr(RESULT_VEC):
                                    result[q] = reduced[q].to(fx.BFloat16)
                                fx.copy(
                                    atom,
                                    result,
                                    fx.slice(final, (0, None, chosen, col)),
                                )

            finalize(finished, dynamic)


@flyc.jit
def launch_panel(
    a,
    scale_a,
    w,
    scales,
    factors,
    order,
    tiles,
    total,
    weights,
    out,
    arrivals,
    encoded,
    dynamic,
    route_ids,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP: fx.Constexpr,
    ACT: fx.Constexpr,
    LAYOUT: fx.Constexpr,
    GRID: fx.Constexpr,
    MODE: fx.Constexpr,
    STRIPE: fx.Constexpr,
    stream: fx.Stream,
):
    BM, BN, _, GM, GN = LAYOUT[:5]
    EXTENT = fx.get_scalar(tiles.shape[0])
    ROW_GROUPS = BM // GM
    POINTS = N // BN
    SWEEP = MODE > 8 and ACT == DOWN
    ROLL = max(1, STRIPE // BN)
    _panel_impl(
        a,
        scale_a,
        w,
        scales,
        factors,
        order,
        tiles,
        total,
        weights,
        out,
        arrivals,
        encoded,
        dynamic,
        route_ids,
        N,
        K,
        TOP,
        ACT,
        LAYOUT,
    ).launch(
        grid=(EXTENT * ROLL, N // BN // ROLL, 1)
        if SWEEP
        else (POINTS, EXTENT, 1)
        if GRID
        else (EXTENT * POINTS, 1, 1),
        block=(32 * ROW_GROUPS * (BN // GN), 1, 1),
        stream=stream,
    )
