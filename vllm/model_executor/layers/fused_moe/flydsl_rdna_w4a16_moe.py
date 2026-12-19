# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/ROCm/aiter/pull/8608
"""FlyDSL W4A16 grouped MoE GEMM for gfx11 (RDNA3 / RDNA3.5, wave32).

One kernel serves both MoE GEMMs: `out[r, :] = W[expert(r)] @ x[row(r), :]`
for every routed row `r`, with rows grouped by expert into `BLOCK_M`-row
blocks by `moe_align_block_size`. It reads the weights of
`RDNAHybridW4A16Experts`: int32 `[E, N, K // 8]` in ExLlama shuffle order
(rows may be padded) and `[E, N, K // group]` scales in the activation dtype.

A wave computes a 16 x (16 * REG_N) output tile with WMMA. Weights stay
packed int4 until the WMMA operand: a nibble `q` is placed in the mantissa
of the value `1 + q / 16` by shift/mask/or, so no int->float conversion
is needed. Per quantization group the kernel therefore accumulates
`P = sum_k x_k * (1 + q_k / 16)` and `S = sum_k x_k` (WMMA against ones),
and folds the scale and the symmetric zero point 8 in f32:

    sum_k x_k * s * (q_k - 8) = (16 * s) * P - 24 * s * S
"""

import functools

import torch

BLOCK_M = 16
REG_N = 4
TILE_N = 16 * REG_N

# A packed dword holds the nibbles of elements 2p and 2p + 1 at bits 4p and
# 4p + 16 (the ExLlama shuffle). In an operand pair a nibble sits in the top
# mantissa bits of 1.0: (1.0, lowest mantissa bit used) for bf16 and float16.
_OPERAND_FORMAT = {False: (0x3F80, 3), True: (0x3C00, 6)}

# slc | dlc: data read once is loaded without being kept in the caches.
_NON_TEMPORAL = 6


def _operand_ops(fp16: bool):
    """`(unpack, wmma, ones)` for bf16 or float16 activations: `unpack`
    turns two packed dwords into the WMMA operand `1 + q / 16`."""
    import flydsl.expr as fx

    one, lsb = _OPERAND_FORMAT[fp16]
    one_pair = one << 16 | one
    mask = (0xF << lsb) * 0x10001
    elem = fx.Float16 if fp16 else fx.BFloat16
    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, elem))

    def unpack(wv):
        words = []
        for i in range(2):
            for p in range(4):
                sh = lsb - 4 * p
                w = wv[i] << sh if sh >= 0 else wv[i] >> -sh
                words.append((w & mask) | one_pair)
        return fx.Vector.from_elements(words, fx.Int32).bitcast(fx.Int16)

    def wmma(a, b, acc):
        frag_a = fx.make_rmem_tensor(16, elem)
        frag_a.store(a.bitcast(elem))
        frag_b = fx.make_rmem_tensor(16, elem)
        frag_b.store(b.bitcast(elem))
        frag_c = fx.make_rmem_tensor(8, fx.Float32)
        frag_c.store(acc)
        fx.gemm(atom, frag_c, frag_a, frag_b, frag_c)
        return fx.Vector(frag_c.load())

    return unpack, wmma, fx.full(16, one, fx.Int16)


def _buffer_ptr(t, dtype):
    """Buffer resource over `t` addressed in `dtype` elements. RDNA
    buffer resources of `max_size` are not bounds checked, so callers keep
    offsets in range. bf16/f16 activations are read as dwords; the resource
    addresses bytes, and the pointer alignment only has to admit `dtype`
    for the recast (the generated buffer loads do not depend on it)."""
    import flydsl.expr as fx

    src = fx.get_iter(fx.rocdl.make_buffer_tensor(t, max_size=True))
    align = max(src.alignment, dtype.width // 8)
    return fx.recast_iter(fx.PointerType.get(dtype.ir_type, src.memspace, align), src)


def _buffer_slice(ptr, dtype, off, vec: int, cache_modifier: int):
    """Copy atom and the `vec` elements of `ptr` from element `off`."""
    import flydsl.expr as fx

    # The unit-stride second mode turns a flat element offset into a slice.
    view = fx.make_view(ptr, fx.make_layout((vec, 1), (1, 1)))
    copy = fx.rocdl.BufferCopy(dtype.width * vec, cache_modifier)
    return fx.make_copy_atom(copy, dtype), fx.slice(view, (None, off))


def _buffer_load(ptr, dtype, off, vec: int = 1, cache_modifier: int = 0):
    import flydsl.expr as fx

    atom, src = _buffer_slice(ptr, dtype, off, vec, cache_modifier)
    frag = fx.make_rmem_tensor(vec, dtype)
    fx.copy(atom, src, frag)
    v = fx.Vector(frag.load())
    return v[0] if vec == 1 else v


def _buffer_store(ptr, dtype, value, off, vec: int = 1) -> None:
    import flydsl.expr as fx

    atom, dst = _buffer_slice(ptr, dtype, off, vec, 0)
    frag = fx.make_rmem_tensor(vec, dtype)
    frag.store(fx.Vector.from_elements([value], dtype) if vec == 1 else value)
    fx.copy(atom, frag, dst)


def _lds_dwords(n_dwords: int):
    """Pointer to `n_dwords` of LDS, 16 B aligned."""
    import flydsl.expr as fx

    @fx.struct
    class Lds:
        buf: fx.Array[fx.Int32, n_dwords, 16]

    return fx.SharedAllocator().allocate(Lds).peek().buf.ptr


def _lds_load(ptr, dword, n: int):
    import flydsl.expr as fx

    vec = fx.Vector.make_type(n, fx.Int32)
    return fx.Vector(fx.ptr_load(ptr + dword, result_type=vec))


def _lds_store(ptr, dword, value) -> None:
    import flydsl.expr as fx

    fx.ptr_store(value, ptr + dword)


# Padding of the LDS rows in dwords. Weight rows are read 8 B per lane from
# 16 consecutive rows, which 2 dwords of padding put in distinct banks.
_W_LDS_PAD = 2
_X_LDS_PAD = 4


@functools.cache
def _build_gemm(
    K: int,
    N: int,
    x_row_div: int,
    group: int,
    silu_mul: bool,
    w_expert: int,
    w_row: int,
    fp16: bool,
):
    """`K` is the contraction, `N` the number of weight rows; strides of
    the weights in dwords. With `silu_mul` rows `[0, N / 2)` are the gate
    and `[N / 2, N)` the up projection.

    Per quantization group the wave loads the group's slice of its BLOCK_M
    activation rows and TILE_N weight rows with 16 B per lane, rows
    contiguous, and stores it to LDS one group later, so the loads of group
    `g + 1` are in flight while group `g` is computed from LDS.
    """
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import range_constexpr

    # A load covers 2-16 weight rows (one register tile at most) and 1-16
    # activation rows.
    assert 64 <= group <= 256 and K % group == 0 and N % TILE_N == 0
    dtype = fx.Float16 if fp16 else fx.BFloat16
    n_groups = K // group
    steps = group // 16  # WMMA K-steps per group
    g_dwords = group // 8  # weight dwords of one row and group
    xg_dwords = group // 2  # activation dwords of one row and group
    k_dwords = K // 2
    # Loads per lane and group: 16 B each.
    w_loads = TILE_N * g_dwords // (32 * 4)
    x_loads = BLOCK_M * xg_dwords // (32 * 4)
    w_lanes_per_row = g_dwords // 4
    x_lanes_per_row = xg_dwords // 4
    w_stride = g_dwords + _W_LDS_PAD
    x_stride = xg_dwords + _X_LDS_PAD
    w_lds = TILE_N * w_stride
    # With ``silu_mul`` a tile computes 32 gate columns and the matching up
    # columns.
    out_reg = REG_N // 2 if silu_mul else REG_N
    n_out = N // 2 if silu_mul else N
    tile_cols = 16 * out_reg
    # Weight row of register tile rn, less tile_n * tile_cols.
    if silu_mul:
        rn_rows = [(rn // 2) * n_out + (rn % 2) * 16 for rn in range(REG_N)]
    else:
        rn_rows = [rn * 16 for rn in range(REG_N)]
    w_rows_per_load = 32 // w_lanes_per_row
    x_rows_per_load = 32 // x_lanes_per_row
    name = f"flydsl_rdna_moe_gemm_k{K}_n{N}_g{group}"
    name += ("_silu" if silu_mul else "") + ("_f16" if fp16 else "")

    @flyc.kernel(name=name)
    def gemm_kernel(
        arg_out: fx.Tensor,
        arg_x: fx.Tensor,
        arg_w: fx.Tensor,
        arg_scale: fx.Tensor,
        arg_ids: fx.Tensor,
        arg_expert_ids: fx.Tensor,
        arg_num_valid: fx.Tensor,
        n_rows: fx.Int32,
    ):
        lane = fx.thread_idx.x
        tile_n = fx.block_idx.x
        block_m = fx.block_idx.y
        lane16 = lane % 16
        klane = lane // 16

        out_ptr = _buffer_ptr(arg_out, dtype)
        x_ptr = _buffer_ptr(arg_x, fx.Int32)
        w_ptr = _buffer_ptr(arg_w, fx.Int32)
        s_ptr = _buffer_ptr(arg_scale, dtype)
        ids_ptr = _buffer_ptr(arg_ids, fx.Int32)
        eid_ptr = _buffer_ptr(arg_expert_ids, fx.Int32)
        nv_ptr = _buffer_ptr(arg_num_valid, fx.Int32)

        num_valid = _buffer_load(nv_ptr, fx.Int32, 0)
        row0 = block_m * BLOCK_M
        # Padding blocks and blocks without an expert (id -1) run zero groups
        # and store nothing.
        expert = _buffer_load(eid_ptr, fx.Int32, block_m)
        block_valid = (row0 < num_valid) & (expert >= 0)
        expert = block_valid.select(expert, fx.Int32(0))

        # Global offsets of this lane's loads, and where they go in LDS.
        x_part = lane % x_lanes_per_row * 4
        x_src, x_dst = [], []
        for j in range_constexpr(x_loads):
            r = j * x_rows_per_load + lane // x_lanes_per_row
            rid = _buffer_load(ids_ptr, fx.Int32, row0 + r)
            x_row = (block_valid & (rid < n_rows)).select(rid // x_row_div, fx.Int32(0))
            x_src.append(x_row * k_dwords + x_part)
            x_dst.append(w_lds + r * x_stride + x_part)
        w_part = lane % w_lanes_per_row * 4
        w_src, w_dst = [], []
        for j in range_constexpr(w_loads):
            r = j * w_rows_per_load + lane // w_lanes_per_row
            row = tile_n * tile_cols + rn_rows[j * w_rows_per_load // 16] + r % 16
            w_src.append(expert * w_expert + row * w_row + w_part)
            w_dst.append(r * w_stride + w_part)
        s_base = [
            (expert * N + tile_n * tile_cols + rn_rows[rn] + lane16) * n_groups
            for rn in range_constexpr(REG_N)
        ]

        lds = _lds_dwords(w_lds + BLOCK_M * x_stride)

        def load_group(g):
            xs = [
                _buffer_load(x_ptr, fx.Int32, x_src[j] + g * xg_dwords, vec=4)
                for j in range_constexpr(x_loads)
            ]
            ws = [
                _buffer_load(w_ptr, fx.Int32, w_src[j] + g * g_dwords, vec=4)
                for j in range_constexpr(w_loads)
            ]
            return xs + ws

        def store_group(vecs):
            for j in range_constexpr(x_loads):
                _lds_store(lds, x_dst[j], vecs[j])
            for j in range_constexpr(w_loads):
                v = vecs[x_loads + j]
                # 8 B aligned: the weight stride is not a multiple of 4.
                _lds_store(lds, w_dst[j], v.shuffle(v, [0, 1]))
                _lds_store(lds, w_dst[j] + 2, v.shuffle(v, [2, 3]))

        def load_scale(g):
            return [
                _buffer_load(s_ptr, dtype, s_base[rn] + g)
                for rn in range_constexpr(REG_N)
            ]

        unpack, wmma, ones = _operand_ops(fp16)
        zero = fx.full(8, 0.0, fx.Float32)

        n_iter = block_valid.select(fx.Int32(n_groups), fx.Int32(0))
        init = [zero for _ in range_constexpr(REG_N)]
        init = init + load_group(fx.Int32(0)) + load_scale(fx.Int32(0))
        n_loads = x_loads + w_loads
        for i, state in range(0, n_iter, 1, init=init):  # ty: ignore[no-matching-overload, not-iterable]
            tot = list(state[:REG_N])
            cur = list(state[REG_N : REG_N + n_loads])
            scale = list(state[REG_N + n_loads :])
            g = fx.Int32(i)
            store_group(cur)
            # Lanes read what other lanes stored.
            fx.gpu.barrier()
            # Past the end the last group is loaded again; it is cached.
            g_next = (g + 1 < n_groups).select(g + 1, g)
            nxt = load_group(g_next)
            scale_next = load_scale(g_next)

            acc = [zero for _ in range_constexpr(REG_N)]
            xsum = zero
            for ks in range_constexpr(steps):
                a = _lds_load(lds, w_lds + lane16 * x_stride + ks * 8, 8)
                a = a.bitcast(fx.Int16)
                xsum = wmma(a, ones, xsum)
                for rn in range_constexpr(REG_N):
                    wv = _lds_load(lds, (rn * 16 + lane16) * w_stride + ks * 2, 2)
                    acc[rn] = wmma(a, unpack(wv), acc[rn])
            for rn in range_constexpr(REG_N):
                # (16 s) * P - 24 s * S, see the module docstring.
                s16 = dtype(scale[rn]).to(fx.Float32) * 16.0
                szp = fx.full(8, s16 * -1.5, fx.Float32)
                s16 = fx.full(8, s16, fx.Float32)
                tot[rn] = fx.fma(acc[rn], s16, fx.fma(xsum, szp, tot[rn]))
            results = yield tot + nxt + scale_next
        tot = list(results[:REG_N])
        if silu_mul:
            tot = [
                tot[rn] / (1.0 + fx.exp(-tot[rn])) * tot[rn + out_reg]
                for rn in range_constexpr(out_reg)
            ]

        for si in range_constexpr(8):
            out_rid = _buffer_load(ids_ptr, fx.Int32, row0 + 2 * si + klane)
            # RDNA buffer resources are not bounds checked, so padding rows
            # have to be skipped rather than masked.
            if block_valid & (out_rid < n_rows):
                out_base = out_rid * n_out + tile_n * tile_cols + lane16
                for rn in range_constexpr(out_reg):
                    _buffer_store(
                        out_ptr, dtype, tot[rn][si].to(dtype), out_base + rn * 16
                    )

    @flyc.jit
    def launch(
        arg_out: fx.Tensor,
        arg_x: fx.Tensor,
        arg_w: fx.Tensor,
        arg_scale: fx.Tensor,
        arg_ids: fx.Tensor,
        arg_expert_ids: fx.Tensor,
        arg_num_valid: fx.Tensor,
        n_rows: fx.Int32,
        n_blocks: fx.Int32,
        stream: fx.Stream,
    ):
        gemm_kernel(
            arg_out,
            arg_x,
            arg_w,
            arg_scale,
            arg_ids,
            arg_expert_ids,
            arg_num_valid,
            n_rows,
        ).launch(grid=(N // TILE_N, n_blocks, 1), block=(32, 1, 1), stream=stream)

    return launch


# Columns of one top-k-sum workgroup: one wave, 8 elements (16 B) per lane.
# More waves per workgroup measured no faster, and up to 13% slower on
# gfx1150.
TOPK_SUM_COLS = 32 * 8


@functools.cache
def _build_topk_sum(top_k: int, fp16: bool):
    """`out[t] = sum_k w[t, k] * rows[t * top_k + k]` in f32 for one block of
    `TOPK_SUM_COLS` columns per workgroup. Routes with a negative id add
    nothing, even if their row or weight is not finite."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import range_constexpr

    dtype = fx.Float16 if fp16 else fx.BFloat16
    name = f"flydsl_rdna_moe_topk_sum_k{top_k}" + ("_f16" if fp16 else "")

    @flyc.kernel(name=name)
    def topk_sum_kernel(
        arg_out: fx.Tensor,
        arg_rows: fx.Tensor,
        arg_weights: fx.Tensor,
        arg_ids: fx.Tensor,
        K: fx.Int32,
        out_stride: fx.Int32,
        rows_stride: fx.Int32,
    ):
        lane = fx.thread_idx.x
        # Column blocks are the fastest grid axis: workgroups in flight then
        # read different 256 B DRAM channels, not the same offset of
        # 4 KB-strided rows.
        token = fx.block_idx.y
        col = (fx.block_idx.x * 32 + lane) * 8
        in_range = col < K
        # The buffers are not bounds checked: lanes past K load the last
        # 8 columns and store nothing.
        col_ld = in_range.select(col, K - 8)

        out_ptr = _buffer_ptr(arg_out, fx.Int32)
        rows_ptr = _buffer_ptr(arg_rows, fx.Int32)
        w_ptr = _buffer_ptr(arg_weights, fx.Int32)
        ids_ptr = _buffer_ptr(arg_ids, fx.Int32)

        acc = fx.full(8, 0.0, fx.Float32)
        for k in range_constexpr(top_k):
            r = token * top_k + k
            # Weights and ids are wave-uniform: scalar loads keep them out of
            # the vector memory queue of the row loads.
            w = fx.rocdl.s_buffer_load(w_ptr, r).bitcast(fx.Float32)
            raw = _buffer_load(
                rows_ptr,
                fx.Int32,
                (r * rows_stride + col_ld) // 2,
                vec=4,
                # Each row is read once. Non-temporal loads measured up to
                # 40-49% faster than plain ones at 64-512 tokens.
                cache_modifier=_NON_TEMPORAL,
            )
            valid = fx.rocdl.s_buffer_load(ids_ptr, r) >= 0
            # Zero bits and a zero weight: a NaN or inf row of a route
            # without an expert cannot leak through 0 * x.
            raw = raw & valid.select(fx.Int32(-1), fx.Int32(0))
            w = valid.select(w, fx.Float32(0.0))
            x = raw.bitcast(dtype).to(fx.Float32)
            acc = acc + x * fx.full(8, w, fx.Float32)
        if in_range:
            _buffer_store(
                out_ptr,
                fx.Int32,
                acc.to(dtype).bitcast(fx.Int32),
                (token * out_stride + col) // 2,
                vec=4,
            )

    @flyc.jit
    def launch(
        arg_out: fx.Tensor,
        arg_rows: fx.Tensor,
        arg_weights: fx.Tensor,
        arg_ids: fx.Tensor,
        K: fx.Int32,
        out_stride: fx.Int32,
        rows_stride: fx.Int32,
        n_col_blocks: fx.Int32,
        n_tokens: fx.Int32,
        stream: fx.Stream,
    ):
        topk_sum_kernel(
            arg_out, arg_rows, arg_weights, arg_ids, K, out_stride, rows_stride
        ).launch(grid=(n_col_blocks, n_tokens, 1), block=(32, 1, 1), stream=stream)

    return launch


def _launch(launch, *args) -> None:
    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    _run_compiled(launch, *args, torch.cuda.current_stream())


def fits_int32_offsets(act_bytes: int, *weights: torch.Tensor) -> bool:
    """Whether activations of `act_bytes` and `weights` (`[E, N, K // 8]`
    views, rows may be padded) are in reach of the kernels' 32-bit offsets."""
    spans = [w.size(0) * w.stride(0) * w.element_size() for w in weights]
    return max(act_bytes, *spans) < 2**31


def moe_gemm(
    out: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    scale: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_valid: torch.Tensor,
    x_row_div: int,
    group: int,
    silu_mul: bool,
) -> None:
    """`out[r] = W[expert(r)] @ x[r // x_row_div]` for the `out.size(0)`
    routed rows that `sorted_ids` / `expert_ids` / `num_valid` (from
    `moe_align_block_size` with `BLOCK_M`) assign to an expert. With
    `silu_mul`, `out` gets `silu(gate) * up`, half of `w`'s rows."""
    n_rows = out.size(0)
    if n_rows == 0:
        return
    # The kernel indexes the scales densely.
    assert scale.is_contiguous() and scale.dtype == x.dtype
    E, N, k8 = w.shape
    launch = _build_gemm(
        k8 * 8,
        N,
        x_row_div,
        group,
        silu_mul,
        w.stride(0),
        w.stride(1),
        x.dtype == torch.float16,
    )
    _launch(
        launch,
        out,
        x,
        w,
        scale,
        sorted_ids,
        expert_ids,
        num_valid,
        n_rows,
        expert_ids.numel(),
    )


def topk_sum(
    out: torch.Tensor,
    rows: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
) -> None:
    """`out[t] = sum_k weights[t, k] * rows[t * top_k + k]` in f32; routes
    with a negative id add nothing. `out` and `rows` have 16 B aligned
    rows of a multiple of 8 elements."""
    M, top_k = weights.shape
    if M == 0:
        return
    K = out.size(1)
    _launch(
        _build_topk_sum(top_k, out.dtype == torch.float16),
        out,
        rows,
        weights.float().contiguous(),
        ids,
        K,
        out.stride(0),
        rows.stride(0),
        -(-K // TOPK_SUM_COLS),
        M,
    )
