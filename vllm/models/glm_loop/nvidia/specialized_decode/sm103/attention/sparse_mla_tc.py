# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""NVFP4 sparse MLA decode on tcgen05 (UMMA, TMEM accumulators) for batches of many
rows: the inputs, outputs and call arguments of `SparseMlaDecodeStreamed(nvfp4=True)`
(one bank).

Per 128-entry tile of a row's Top-K list, with K and V^T dequantized straight into
TMEM as the A operands of TMEM x SMEM MMAs (kind::f16, M 128, N 16):

    S^T [128 entries x 16]  = K   [128 x 576] (TMEM)   x Q^T [576 x 16]  (SMEM)
    O^T [512 dims x 16]    += V^T [512 x 128] (TMEM)   x P^T [128 x 16]  (SMEM)

N 16: the row's 8 heads, then 8 zero query vectors. Dequantizing to F16 (E2M1 x the
block's E4M3 scale, exact; RoPE E4M3) in registers and storing into TMEM keeps the
MMAs' A operands off shared memory, whose bandwidth an N-16 MMA reading A from
shared memory would be bound by.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, Uint64

from ..primitives import ptx_core as ptx
from ..primitives import ptx_tc
from .sparse_mla_decode import (
    HEADS,
    LN2,
    NEG_INF,
    NVFP4_PITCH,
    NVFP4_ROPE,
    NVFP4_ROW,
    NVFP4_SF,
    QK_DIM,
    TOPK,
    V_DIM,
    _bar_sync_named,
    _bf16x2_to_f16x2,
    _e2m1_nibble_pairs,
    _e2m1x8_to_f16x8,
    _e4m3_pair_f16x2,
    _e4m3x4_to_f16x4,
    _f16x2_f32,
    _f16x2_to_f32x2,
    _hmul2,
    _ld_shared_u8,
    _ld_shared_v2_u32,
    _lg2_approx,
)

TC_TILE = 128  # list entries a tile: the M of the S^T MMAs (TMEM lanes)
TC_QUARTER = 32  # tokens of a V^T quarter (4 blocks x 16 TMEM columns)
TC_VCOLS = 4 * (TC_QUARTER // 2)
TC_P_SBO = (TC_TILE // 8) * 128  # P^T: bytes between 8-query groups
# warp roles: 4 K, 4 V^T, 4 softmax, the S^T MMAs, the O^T MMAs, then the gathers
TC_KW0, TC_VW0, TC_SW0, TC_MW, TC_PV, TC_PW = 0, 4, 8, 12, 13, 14
TC_SLACK = 7.0  # the running maximum moves only past this (P = 2^(s - M + 8) < 2^15)
TC_BAR_SW = 1  # named barrier of the softmax warps


@ptx.ptx_arith(Float32)
def _ceil_f32(a):
    """`cvt.rpi.f32.f32`: the least integer >= `a` (-inf stays -inf)."""
    return "cvt.rpi.f32.f32 $0, $1;", "=f,f", (a,)


@ptx.ptx_arith(Uint32)
def _e4m3_byte_f16x2(word, idx: int):
    """Byte `idx` of `word` (an E4M3 code) as F16x2 (both halves), exact."""
    sel = idx | (idx << 4)
    code = (
        "{ .reg .b32 t; .reg .b16 h; "
        f"prmt.b32 t, $1, 0, {sel}; cvt.u16.u32 h, t; cvt.rn.f16x2.e4m3x2 $0, h; }}"
    )
    return code, "=r,r", (word,)


@ptx.ptx_op()
def _bulk_copy_s2c(dst, src, size, bar):
    """Bulk copy of `size` bytes from this CTA's shared memory to a cluster peer's
    (`dst` and `bar` its addresses), completing on the peer's `bar`."""
    code = (
        "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes "
        "[$0], [$1], $2, [$3];"
    )
    return code, "r,r,r,r", (Uint32(dst), Uint32(src), Int32(size), Uint32(bar))


def idesc_f16(m: int, n: int, b_mn_major: bool = False) -> int:
    """kind::f16 instruction descriptor: D FP32, A and B F16, A K-major (TMEM)."""
    return (1 << 4) | (int(b_mn_major) << 16) | ((n >> 3) << 17) | ((m >> 4) << 24)


@ptx.ptx_op()
def mma_ts_burst(lead, d, a, bdesc, idesc, first, *, ops):
    """`tcgen05.mma ... kind::f16 [d], [a], bdesc` (A from TMEM) several times in
    one asm block, issued by the lane with `lead` set (the warp converged, the
    operands warp-uniform): `ops` = (d column offset, a column offset, b byte
    offset, accumulate) with accumulate 1, 0 or "first" (the `first` operand)."""
    n = len(ops)
    lines = [
        "{",
        ".reg .pred e, pf, pt, p0;",
        f".reg .b32 d<{n}>, a<{n}>;",
        f".reg .b64 b<{n}>;",
        "setp.ne.b32 e, $0, 0;",
        "setp.ne.b32 pf, $5, 0;",
        "setp.eq.b32 pt, 0, 0;",
        "setp.ne.b32 p0, 0, 0;",
    ]
    for i, (do, ao, bo, _acc) in enumerate(ops):
        lines.append(
            f"add.u32 d{i}, $1, {do}; add.u32 a{i}, $2, {ao}; "
            f"add.s64 b{i}, $3, {bo >> 4};"
        )
    for i, (_do, _ao, _bo, acc) in enumerate(ops):
        p = {"first": "pf", 1: "pt", 0: "p0"}[acc]
        lines.append(
            f"@e tcgen05.mma.cta_group::1.kind::f16 [d{i}], [a{i}], b{i}, $4, {p};"
        )
    lines.append("}")
    operands = (
        Int32(lead),
        Uint32(d),
        Uint32(a),
        Uint64(bdesc),
        Uint32(idesc),
        Int32(first),
    )
    return "\n".join(lines), "r,r,r,l,r,r", operands


@ptx.ptx_op()
def tm_st_32x32b_x16(taddr, v):
    regs = ", ".join(f"${i + 1}" for i in range(16))
    code = f"tcgen05.st.sync.aligned.32x32b.x16.b32 [$0], {{{regs}}};"
    return code, "r" + ",r" * 16, (Uint32(taddr), *[Uint32(x) for x in v])


@ptx.ptx_op()
def tm_st_32x32b_xn_f32(taddr, v):
    n = len(v)
    regs = ", ".join(f"${i + 1}" for i in range(n))
    code = f"tcgen05.st.sync.aligned.32x32b.x{n}.b32 [$0], {{{regs}}};"
    return code, "r" + ",f" * n, (Uint32(taddr), *v)


@ptx.ptx_op()
def tm_st_16x256b_x2(taddr, v):
    regs = ", ".join(f"${i + 1}" for i in range(8))
    code = f"tcgen05.st.sync.aligned.16x256b.x2.b32 [$0], {{{regs}}};"
    return code, "r" + ",r" * 8, (Uint32(taddr), *[Uint32(x) for x in v])


@ptx.ptx_op()
def tm_wait_st():
    return "tcgen05.wait::st.sync.aligned;", "", ()


@ptx.ptx_op(tuple([Float32] * 16))
def tm_ld_32x32b_x16(taddr):
    """16 FP32 columns of this thread's TMEM lane, waited."""
    regs = ", ".join(f"${i}" for i in range(16))
    code = (
        f"tcgen05.ld.sync.aligned.32x32b.x16.b32 {{{regs}}}, [$16];\n"
        "tcgen05.wait::ld.sync.aligned;"
    )
    return code, ",".join(["=f"] * 16 + ["r"]), (Uint32(taddr),)


def tmem(lane, col):
    """TMEM address offset of (lane, column)."""
    return (Int32(lane) << Int32(16)) | Int32(col)


# ----------------------------------------------------------------- operand writers
@cute.jit
def k_chunk_to_tmem(rw, c: cutlass.Constexpr, tk, kchunk: cutlass.Constexpr):
    """K of one entry (thread = TMEM lane): dims `[kchunk c, +kchunk)` of the NVFP4
    row at shared address `rw` as F16 (E2M1 x the block's E4M3 scale, exact; RoPE
    E4M3), `kchunk / 2` columns at `tk`: column `i` holds dims `kchunk c + 2 i`
    (low half) and `+ 1`."""
    npc = kchunk // 32
    p0 = npc * c
    sw = []
    if cutlass.const_expr(p0 < V_DIM // 32):
        sw = [ptx.ld_shared_v4(rw + NVFP4_SF + 16 * h) for h in range(2)]
    words = []
    for pi in cutlass.range_constexpr(npc):
        p = p0 + pi
        if cutlass.const_expr(p < V_DIM // 32):
            words.append(ptx.ld_shared_v4(rw + 16 * p))
        else:
            r = p - V_DIM // 32
            words.append(
                tuple(
                    ptx.ld_shared_v4(rw + NVFP4_ROPE + 32 * r + 16 * h)
                    for h in range(2)
                )
            )
    for pi in cutlass.range_constexpr(npc):
        p = p0 + pi
        vals = []
        if cutlass.const_expr(p < V_DIM // 32):
            for half in cutlass.range_constexpr(2):
                # block of 16 dims; its scale at byte 8 (s % 4) + s // 4
                s = 2 * p + half
                off = 8 * (s % 4) + s // 4
                sc = _e4m3_byte_f16x2(sw[off // 16][(off % 16) // 4], off % 4)
                for k in cutlass.range_constexpr(2):
                    for x in _e2m1x8_to_f16x8(words[pi][2 * half + k]):
                        vals.append(_hmul2(x, sc))
        else:
            for h in cutlass.range_constexpr(2):
                for k in cutlass.range_constexpr(4):
                    lo, hi = _e4m3x4_to_f16x4(words[pi][h][k])
                    vals.append(lo)
                    vals.append(hi)
        tm_st_32x32b_x16(tk + 16 * pi, vals)


@cute.jit
def v_quarter_to_tmem(sq, quad, g, t4, tv):
    """V^T of a 32-token quarter (stage rows `sq + [0, 32) * pitch`) for this warp's
    TMEM quadrant `quad`, lane (g, t4): dims `16 (8 quad + g) + [0, 16)` of tokens
    `{4 t4 + [0, 4), 16 + 4 t4 + [0, 4)}` as F16x2 token pairs (two tokens' nibbles
    of a dim paired before the conversion) into the 4 blocks x 16 columns at `tv`
    (16x256b stores). Block `b` lane `32 quad + 16 m2 + 8 s + g` holds dim `128
    quad + 16 g + 4 b + 2 m2 + s` (`v_dim`); column `i` holds tokens `2 i` (low
    half) and `2 i + 1`."""
    j = 8 * quad + g
    sfo = NVFP4_SF + 8 * (j % 4) + j // 4
    raw = []
    for p in cutlass.range_constexpr(4):
        row = 16 * (p // 2) + 4 * t4 + 2 * (p % 2)
        ra = sq + row * NVFP4_PITCH
        rb = ra + NVFP4_PITCH
        la, ha = _ld_shared_v2_u32(ra + 8 * j)
        lb, hb = _ld_shared_v2_u32(rb + 8 * j)
        raw.append((la, ha, lb, hb, _ld_shared_u8(ra + sfo), _ld_shared_u8(rb + sfo)))
    vals = []
    for p in cutlass.range_constexpr(4):
        la, ha, lb, hb, sa, sb = raw[p]
        scp = _e4m3_pair_f16x2(sa, sb)
        ev_l, od_l = _e2m1_nibble_pairs(la, lb)
        ev_h, od_h = _e2m1_nibble_pairs(ha, hb)
        e_vals = [None] * 16
        for i, x in enumerate(_e2m1x8_to_f16x8(ev_l)):
            e_vals[2 * i] = _hmul2(x, scp)
        for i, x in enumerate(_e2m1x8_to_f16x8(od_l)):
            e_vals[2 * i + 1] = _hmul2(x, scp)
        for i, x in enumerate(_e2m1x8_to_f16x8(ev_h)):
            e_vals[8 + 2 * i] = _hmul2(x, scp)
        for i, x in enumerate(_e2m1x8_to_f16x8(od_h)):
            e_vals[9 + 2 * i] = _hmul2(x, scp)
        vals.append(e_vals)
    for b in cutlass.range_constexpr(4):
        for m2 in cutlass.range_constexpr(2):
            e0 = 4 * b + 2 * m2
            e1 = e0 + 1
            regs = [
                vals[0][e0],
                vals[1][e0],
                vals[0][e1],
                vals[1][e1],
                vals[2][e0],
                vals[3][e0],
                vals[2][e1],
                vals[3][e1],
            ]
            tm_st_16x256b_x2(tv + ((16 * m2) << 16) + 16 * b, regs)


def v_dim(lane, b):
    """The output dim of V^T / O^T block `b`, TMEM lane `lane` (0-127)."""
    quad = lane // 32
    rem = lane % 32
    return 128 * quad + 16 * (rem % 8) + 4 * b + 2 * (rem // 16) + (rem % 16) // 8


def q_desc_addr(s_qt, nq: int, j):
    """Start address of K step `j` (dims `[16 j, +16)`) of the K-major SW128 Q^T."""
    return s_qt + (j // 4) * (nq * 128) + (j % 4) * 32


@cute.jit
def write_qt(
    s_qt,
    q,
    q_heads,
    r0,
    nvalid,
    nq: cutlass.Constexpr,
    tid,
    nthreads: cutlass.Constexpr,
):
    """Q^T as the K-major 128-byte-swizzled B operand of the S^T MMAs: query vector
    `n = 8 r + h` (row `r0 + r`, head `h` of the BF16 query [rows, q_heads,
    576]) as F16 (saturating), zero past `nvalid` rows; 9 blocks of 64 dims, `nq`
    rows of 128 bytes each."""
    n_items = nq * (QK_DIM // 8)
    for e0 in cutlass.range_constexpr(0, n_items, nthreads):
        e = e0 + tid
        if e < n_items:
            n = e // (QK_DIM // 8)
            c8 = e % (QK_DIM // 8)
            w0 = Uint32(0)
            w1 = Uint32(0)
            w2 = Uint32(0)
            w3 = Uint32(0)
            if n // 8 < nvalid:
                src = (
                    q
                    + (
                        (Int64(r0 + n // 8) * q_heads + Int64(n % 8)) * QK_DIM
                        + Int64(c8 * 8)
                    )
                    * 2
                )
                a = ptx.ld_global_v4(src)
                w0 = _bf16x2_to_f16x2(a[0])
                w1 = _bf16x2_to_f16x2(a[1])
                w2 = _bf16x2_to_f16x2(a[2])
                w3 = _bf16x2_to_f16x2(a[3])
            dst = s_qt + (c8 // 8) * (nq * 128) + n * 128 + (((c8 % 8) ^ (n % 8)) * 16)
            ptx.st_shared_v4(dst, (w0, w1, w2, w3))


def p_store_addr(s_pt, n8, k):
    """Address of P^T's 16 bytes (queries `8 n8 .. +7`) of tile entry `k`: the
    MN-major no-swizzle B operand (core matrices of 8 entries x 8 queries)."""
    return s_pt + n8 * TC_P_SBO + (k // 8) * 128 + (k % 8) * 16


# ----------------------------------------------------------------- the kernel
class SparseMlaDecodeTc:
    """NVFP4 sparse MLA decode on tcgen05 (one bank): the inputs, outputs and call
    arguments of `SparseMlaDecodeStreamed(nvfp4=True)`, with `splits` CTAs per row
    (one cluster) that each stream the row's 128-entry tiles `j = t splits + c`.

    TMEM (480 of 512 columns): O^T 4 x 16, S^T 2 x 16, a V^T ring of `vslots`
    32-entry quarters (4 blocks x 16 columns each), a K ring of `kslots`
    `kchunk`-dim chunks. Warps (one tile's stage in shared memory read by both
    dequantizing groups, released by both):

      * 0-3 (TMEM quadrant q: entries `32 q + lane`): each entry's K chunk by chunk
        (`k_chunk_to_tmem`), each chunk handed to warp 12;
      * 4-7: V^T quarter by quarter (`v_quarter_to_tmem`), each handed to warp 13;
      * 12 (the elected lane issues): `S^T = K Q^T` of each tile (B = Q^T in shared
        memory, K-major 128-byte swizzle) into the tile's S slot;
      * 13: `O^T += V^T P^T` of each tile once its P is written (B = P^T in shared
        memory, MN-major), then the final commit;
      * 8-11 (entry lanes): the softmax: masked base-2 scores `x`, a running maximum
        `M` per head that moves (to an integer) only where some score of the tile
        exceeds `M + TC_SLACK` (the tile's maximum then found across the 4 warps; O^T
        rescaled in TMEM once the previous tile's PV completed), `P = 2^(x - M + 8)`
        (F16) into the tile's P^T slot, and per-lane sums of the F16-rounded P;
      * 14-17: tile `t` into stage `t % stages` (one bulk copy per selected row;
        else zero block scales: V = 0, its score masked).

    The cluster's partials (O^T and (M, L) per head) are merged as in
    `SparseMlaDecodeStreamed`: per-owner bulk copies into the owner's receive
    region, rescaled and summed in source order; with `lse` the natural-log LSE (or
    base 2 with `lse_base2`).

    Ordering: every TMEM write (tcgen05.st + wait::st) is followed by
    `tcgen05.fence::before_thread_sync` before the mbarrier arrive that hands it to
    an MMA warp, which waits and runs `tcgen05.fence::after_thread_sync` before its
    MMAs; MMA completion reaches readers through `tcgen05.commit` and their
    after-fences; P^T stores are fenced to the async proxy before their arrive; the
    gathers zero-fill before a release arrive and fence the async proxy before a later
    bulk copy into a zero-filled row. The grid dependency wait precedes the TMEM
    allocation (no TMEM is held across a wait on the predecessor), and the dependents
    launch after it.
    """

    def __init__(
        self,
        splits: int,
        logical_ids: bool = False,
        early_trigger: bool = True,
        lse_base2: bool = False,
        stages: int = 3,
        q_heads: int = HEADS,
        prod_warps: int = 4,
        kchunk: int = 192,
        kslots: int = 2,
        vslots: int = 3,
    ):
        if splits not in (1, 2, 4, 8, 16):
            raise ValueError(f"splits must be 1, 2, 4, 8 or 16, got {splits}")
        assert QK_DIM % kchunk == 0 and kchunk % 32 == 0
        assert prod_warps in (1, 2, 4)
        self.splits = splits
        self.logical_ids = logical_ids
        self.early_trigger = early_trigger
        self.lse_base2 = lse_base2
        self.stages = stages
        self.q_heads = q_heads
        self.prod_warps = prod_warps
        self.threads = (TC_PW + prod_warps) * 32
        self.nq = 16  # query vectors of the MMAs (the 8 heads, 8 zero)
        self.nqr = HEADS
        self.n_tiles = TOPK // (splits * TC_TILE)
        self.kchunk = kchunk
        self.kcols = kchunk // 2
        self.kchunks = QK_DIM // kchunk
        self.kslots = kslots
        self.vslots = vslots
        self.dims_per_cta = V_DIM // splits
        # TMEM columns
        self.ocol = 0
        self.scol = 4 * self.nq
        self.vcol = self.scol + 2 * self.nq
        self.kcol = self.vcol + vslots * TC_VCOLS
        assert self.kcol + kslots * self.kcols <= 512
        # shared memory
        self.stage_bytes = TC_TILE * NVFP4_PITCH
        self.off_qt = -(-(stages * self.stage_bytes) // 1024) * 1024
        self.off_pt = self.off_qt + (QK_DIM // 64) * self.nq * 128
        self.off_ids = self.off_pt + 2 * (self.nq // 8) * TC_P_SBO
        self.off_flag = self.off_ids + self.n_tiles * TC_TILE * 4
        self.off_red = self.off_flag + 2 * 4 * 4
        # [3 slots][4 warps][head]: tile maxima (slots 0, 1), the final sums (2)
        self.off_fin = self.off_red + 3 * 4 * self.nqr * 4
        self.off_tm = self.off_fin + 2 * self.nqr * 4
        self.off_bar = self.off_tm + 16
        nb = 0
        self.bar_full = nb
        nb += stages
        self.bar_empty = nb
        nb += stages
        self.bar_kfull = nb
        nb += kslots
        self.bar_kempty = nb
        nb += kslots
        self.bar_vfull = nb
        nb += vslots
        self.bar_vempty = nb
        nb += vslots
        self.bar_sfull = nb
        nb += 2
        self.bar_sempty = nb
        nb += 2
        self.bar_pfull = nb
        nb += 2
        self.bar_pempty = nb
        nb += 2
        self.bar_ofin = nb
        nb += 1
        self.bar_combine = nb
        nb += 1
        end = self.off_bar + nb * 8
        # partials (floats): per owner [dim][head] (pitch nqr + 1), then (M, L)
        self.pitch = self.nqr + 1
        self.chunk = self.dims_per_cta * self.pitch + 2 * self.nqr
        self.chunk += (-self.chunk) % 4
        self.off_recv = -(-end // 128) * 128
        self.recv_bytes = splits * self.chunk * 4
        self.smem_bytes = self.off_recv + (self.recv_bytes if splits > 1 else 0)
        assert splits * self.chunk * 4 <= self.off_qt
        assert self.smem_bytes <= 227 * 1024, self.smem_bytes

    @cute.jit
    def __call__(
        self,
        q: Int64,
        kv: Int64,
        ids: Int64,
        out: Int64,
        kv_rows: Int64,
        rows: Int32,
        scale_log2: Float32,
        bmm2_scale: Float32,
        request_of_row: Int64,
        block_table: Int64,
        block_table_stride: Int64,
        max_blocks: Int32,
        block_shift: Int32,
        block_rows: Int64,
        phys_out: Int64,
        lse: Int64,
        stream: cuda.CUstream,
    ):
        args = (q, kv, ids, out, kv_rows, scale_log2, bmm2_scale, request_of_row)
        args2 = (
            block_table,
            block_table_stride,
            max_blocks,
            block_shift,
            block_rows,
            lse,
        )
        if cutlass.const_expr(self.splits > 1):
            self.kernel(*args, *args2).launch(
                grid=[self.splits, rows, 1],
                block=[self.threads, 1, 1],
                cluster=[self.splits, 1, 1],
                stream=stream,
                use_pdl=True,
                max_number_threads=[self.threads, 1, 1],
                min_blocks_per_mp=1,
            )
        else:
            self.kernel(*args, *args2).launch(
                grid=[1, rows, 1],
                block=[self.threads, 1, 1],
                stream=stream,
                use_pdl=True,
                max_number_threads=[self.threads, 1, 1],
                min_blocks_per_mp=1,
            )

    @cute.kernel
    def kernel(
        self,
        q: Int64,
        kv: Int64,
        ids: Int64,
        out: Int64,
        kv_rows: Int64,
        scale_log2: Float32,
        bmm2_scale: Float32,
        request_of_row: Int64,
        block_table: Int64,
        block_table_stride: Int64,
        max_blocks: Int32,
        block_shift: Int32,
        block_rows: Int64,
        lse: Int64,
    ):
        splits = self.splits
        tid_, _, _ = cute.arch.thread_idx()
        crank_, r_, _ = cute.arch.block_idx()
        tid = Int32(tid_)
        crank = Int32(crank_)
        r = Int32(r_)
        warp = cute.arch.make_warp_uniform(tid // 32)
        lane = tid % 32

        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(
            cutlass.Uint8, cute.make_layout(self.smem_bytes), byte_alignment=1024
        )
        base = ptx.shared_address(buf.iterator)
        s_qt = base + self.off_qt
        s_ids = base + self.off_ids
        s_tm = base + self.off_tm
        s_bar = base + self.off_bar

        if tid == 0:
            for i in cutlass.range_constexpr(self.stages):
                ptx.mbarrier_init(s_bar + (self.bar_full + i) * 8, self.prod_warps)
                ptx.mbarrier_init(s_bar + (self.bar_empty + i) * 8, 8)
            for i in cutlass.range_constexpr(self.kslots):
                ptx.mbarrier_init(s_bar + (self.bar_kfull + i) * 8, 4)
                ptx.mbarrier_init(s_bar + (self.bar_kempty + i) * 8, 1)
            for i in cutlass.range_constexpr(self.vslots):
                ptx.mbarrier_init(s_bar + (self.bar_vfull + i) * 8, 4)
                ptx.mbarrier_init(s_bar + (self.bar_vempty + i) * 8, 1)
            for i in cutlass.range_constexpr(2):
                ptx.mbarrier_init(s_bar + (self.bar_sfull + i) * 8, 1)
                ptx.mbarrier_init(s_bar + (self.bar_sempty + i) * 8, 4)
                ptx.mbarrier_init(s_bar + (self.bar_pfull + i) * 8, 4)
                ptx.mbarrier_init(s_bar + (self.bar_pempty + i) * 8, 1)
            ptx.mbarrier_init(s_bar + self.bar_ofin * 8, 1)
            ptx.mbarrier_init(s_bar + self.bar_combine * 8, 1)
            ptx.fence_mbarrier_init_release_cluster()
            if cutlass.const_expr(splits > 1):
                # owner side of the merge: expect every peer's partial
                ptx.mbarrier_arrive_expect_tx(
                    s_bar + self.bar_combine * 8, self.recv_bytes, ".release.cluster"
                )
            ptx.fence_proxy_async_shared_cta()
        ptx.sync_threads()
        if cutlass.const_expr(splits > 1):
            ptx.cluster_arrive_relaxed()

        ptx.pdl_wait()
        if warp == TC_MW:
            ptx_tc.tmem_alloc(s_tm, 512)
        if cutlass.const_expr(self.early_trigger):
            ptx.pdl_launch_dependents()
        ptx.fence_proxy_async_global()

        # this CTA's ids as cache rows (-1: not selected), and Q^T
        req = Int32(0)
        if cutlass.const_expr(self.logical_ids):
            req = ptx.ld_global_s32(request_of_row + Int64(r) * 4)
        n_ids = self.n_tiles * TC_TILE
        for i0 in cutlass.range_constexpr(0, n_ids, self.threads):
            i = i0 + tid
            if i < n_ids:
                t = i // TC_TILE
                k = i % TC_TILE
                j = (t * splits + crank) * TC_TILE + k
                tok = ptx.ld_global_s32(ids + (Int64(r) * TOPK + Int64(j)) * 4)
                row = Int32(-1)
                if tok >= 0:
                    mask = ~(Int32(-1) << block_shift)
                    if cutlass.const_expr(self.logical_ids):
                        blk = Int32(Uint32(tok) >> Uint32(block_shift))
                        if blk < max_blocks:
                            page = ptx.ld_global_s32(
                                block_table
                                + (Int64(block_table_stride) * Int64(req) + Int64(blk))
                                * 4
                            )
                            row = page * Int32(block_rows) + (tok & mask)
                    else:
                        row = Int32(Uint32(tok) >> Uint32(block_shift)) * Int32(
                            block_rows
                        ) + (tok & mask)
                if (row < 0) | (Int64(row) >= kv_rows):
                    row = Int32(-1)
                ptx.st_shared_u32(s_ids + i * 4, row)
        write_qt(s_qt, q, Int64(self.q_heads), r, Int32(1), self.nq, tid, self.threads)
        ptx.fence_proxy_async_shared_cta()
        ptx_tc.tc_fence_before()
        ptx.sync_threads()
        ptx_tc.tc_fence_after()
        tbase = Int32(ptx.ld_shared_u32(s_tm))

        if warp < TC_VW0:
            self.k_role(base, s_bar, tbase, warp, lane)
        elif warp < TC_SW0:
            self.v_role(base, s_bar, tbase, warp - TC_VW0, lane)
        elif warp < TC_MW:
            self.s_role(base, s_bar, tbase, warp - TC_SW0, lane, scale_log2)
        elif warp == TC_MW:
            self.qk_role(base, s_bar, tbase)
        elif warp == TC_PV:
            self.pv_role(base, s_bar, tbase)
        else:
            self.produce(base, s_bar, kv, warp - TC_PW, lane)
        ptx.sync_threads()

        # partials: this CTA's O^T by owner [dim][head], then (M, L)
        dpc = self.dims_per_cta
        chunk = self.chunk
        s_part = base
        s_fin = base + self.off_fin
        if (warp >= TC_SW0) & (warp < TC_MW):
            quad = warp - TC_SW0
            ptx.mbarrier_wait_parity(s_bar + self.bar_ofin * 8, 0, ".acquire.cta")
            ptx_tc.tc_fence_after()
            ln = 32 * quad + lane
            for b in cutlass.range_constexpr(4):
                v = tm_ld_32x32b_x16(tbase + tmem(32 * quad, self.ocol + self.nq * b))
                d = v_dim(ln, b)
                at = s_part + ((d // dpc) * chunk + (d % dpc) * self.pitch) * 4
                for n in cutlass.range_constexpr(self.nqr):
                    ptx.st_shared_f32(at + n * 4, v[n])
            if quad == 0:
                for o in cutlass.range_constexpr(splits):
                    if lane < self.nqr:
                        st = s_part + (o * chunk + dpc * self.pitch) * 4
                        ptx.st_shared_f32(
                            st + lane * 4, ptx.ld_shared_f32(s_fin + lane * 4)
                        )
                        ptx.st_shared_f32(
                            st + (self.nqr + lane) * 4,
                            ptx.ld_shared_f32(s_fin + (self.nqr + lane) * 4),
                        )
        s_src = s_part
        if cutlass.const_expr(splits > 1):
            s_src = base + self.off_recv
            ptx.cluster_wait_acquire()
            ptx.fence_proxy_async_shared_cta()
            ptx.sync_threads()
            if tid < splits:
                _bulk_copy_s2c(
                    ptx.mapa_shared_cluster(s_src + crank * (chunk * 4), tid),
                    s_part + tid * (chunk * 4),
                    chunk * 4,
                    ptx.mapa_shared_cluster(s_bar + self.bar_combine * 8, tid),
                )
            ptx.mbarrier_wait_parity(
                s_bar + self.bar_combine * 8, 0, ".acquire.cluster"
            )
        else:
            ptx.sync_threads()

        # owner: rescale and sum the partials of its dims, 8 dims of a head a thread
        ninf = Float32(NEG_INF)
        zero = Float32(0.0)
        nqr = self.nqr
        n_items = nqr * (dpc // 8)
        for e0 in cutlass.range_constexpr(0, n_items, self.threads):
            e = e0 + tid
            if e < n_items:
                h = e % nqr
                l8 = e // nqr
                mi = [
                    ptx.ld_shared_f32(s_src + (i * chunk + dpc * self.pitch + h) * 4)
                    for i in range(splits)
                ]
                mx = ninf
                for i in cutlass.range_constexpr(splits):
                    mx = ptx.max_nan(mx, mi[i])
                lsum = zero
                vals = cute.make_rmem_tensor((8,), Float32)
                for k in cutlass.range_constexpr(8):
                    vals[k] = zero
                if mx != ninf:
                    for i in cutlass.range_constexpr(splits):
                        w = ptx.ex2_approx(ptx.sub_rn(mi[i], mx))
                        src = s_src + i * (chunk * 4)
                        lsum = ptx.fma_rn(
                            w,
                            ptx.ld_shared_f32(src + (dpc * self.pitch + nqr + h) * 4),
                            lsum,
                        )
                        for k in cutlass.range_constexpr(8):
                            vals[k] = ptx.fma_rn(
                                w,
                                ptx.ld_shared_f32(
                                    src + ((l8 * 8 + k) * self.pitch + h) * 4
                                ),
                                vals[k],
                            )
                f = zero
                if lsum != zero:
                    f = ptx.div_rn(bmm2_scale, lsum)
                words = [
                    ptx.cvt_rn_bf16x2_f32(
                        ptx.mul_rn(vals[2 * k], f), ptx.mul_rn(vals[2 * k + 1], f)
                    )
                    for k in range(4)
                ]
                dst = (
                    out
                    + (
                        (Int64(r) * HEADS + Int64(h)) * V_DIM
                        + Int64(crank * dpc + l8 * 8)
                    )
                    * 2
                )
                ptx.st_global_v4(dst, words)
                if lse != Int64(0):  # noqa: SIM102
                    if (crank == 0) & (l8 == 0):
                        lse_v = ninf
                        if lsum != zero:
                            lse_v = ptx.add_rn(
                                ptx.sub_rn(mx, Float32(8.0)), _lg2_approx(lsum)
                            )
                            if cutlass.const_expr(not self.lse_base2):
                                lse_v = ptx.mul_rn(lse_v, Float32(LN2))
                        ptx.st_global_f32(
                            lse + (Int64(r) * HEADS + Int64(h)) * 4, lse_v
                        )
        ptx.fence_proxy_async_global()
        ptx_tc.tc_fence_before()
        if cutlass.const_expr(splits > 1):
            # no CTA exits while a peer's copy may still read or write it
            ptx.cluster_arrive_relaxed()
            ptx.cluster_wait_acquire()
        else:
            ptx.sync_threads()
        if warp == TC_MW:
            ptx_tc.tc_fence_after()
            ptx_tc.tmem_free(tbase, 512)

    # ------------------------------------------------------------------ roles
    @cute.jit
    def produce(self, base, s_bar, kv, pw, lane):
        """Gather warp `pw`: rows `[rpw pw, +rpw)` of tile `t` into stage `t %
        stages` once its readers released it: one bulk copy per selected row, else
        zero block scales (V = 0); then a release arrive with the bytes."""
        stages = self.stages
        s_ids = base + self.off_ids
        rpw = TC_TILE // self.prod_warps
        for t in cutlass.range(self.n_tiles, unroll=1):
            st = t % stages
            if t >= stages:
                ptx.mbarrier_wait_parity(
                    s_bar + (self.bar_empty + st) * 8,
                    (t // stages + 1) % 2,
                    ".acquire.cta",
                )
            full = s_bar + (self.bar_full + st) * 8
            n_ok = Int32(0)
            for i in cutlass.range_constexpr(rpw // 32):
                k = rpw * pw + 32 * i + lane
                tok = Int32(ptx.ld_shared_u32(s_ids + (t * TC_TILE + k) * 4))
                ok = tok >= 0
                n_ok = n_ok + Int32(
                    cute.arch.popc(Uint32(cute.arch.vote_ballot_sync(ok)))
                )
                dst = base + st * self.stage_bytes + k * NVFP4_PITCH
                if ok:
                    ptx.bulk_copy_g2s(dst, kv + Int64(tok) * NVFP4_ROW, NVFP4_ROW, full)
                else:
                    zero4 = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                    ptx.st_shared_v4(dst + NVFP4_SF, zero4)
                    ptx.st_shared_v4(dst + NVFP4_SF + 16, zero4)
                    # a later bulk copy into this row (async proxy) after these stores
                    ptx.fence_proxy_async_shared_cta()
            cute.arch.sync_warp()
            if lane == 0:
                ptx.mbarrier_arrive_expect_tx(full, n_ok * NVFP4_ROW, ".release.cta")

    @cute.jit
    def k_role(self, base, s_bar, tbase, quad, lane):
        """Warps 0-3: K of entry `32 quad + lane` of each tile, chunk by chunk."""
        stages = self.stages
        ks = self.kslots
        for t in cutlass.range(self.n_tiles, unroll=1):
            st = t % stages
            ptx.mbarrier_wait_parity(
                s_bar + (self.bar_full + st) * 8, (t // stages) % 2, ".acquire.cta"
            )
            rw = base + st * self.stage_bytes + (32 * quad + lane) * NVFP4_PITCH
            for c in cutlass.range_constexpr(self.kchunks):
                kidx = t * self.kchunks + c
                slot = kidx % ks
                if kidx >= ks:
                    ptx.mbarrier_wait_parity(
                        s_bar + (self.bar_kempty + slot) * 8,
                        (kidx // ks + 1) % 2,
                        ".acquire.cta",
                    )
                ptx_tc.tc_fence_after()
                k_chunk_to_tmem(
                    rw,
                    c,
                    tbase + tmem(32 * quad, self.kcol + self.kcols * slot),
                    self.kchunk,
                )
                tm_wait_st()
                ptx_tc.tc_fence_before()
                cute.arch.sync_warp()
                if lane == 0:
                    ptx.mbarrier_arrive(
                        s_bar + (self.bar_kfull + slot) * 8, ".release.cta"
                    )
            if lane == 0:
                ptx.mbarrier_arrive(s_bar + (self.bar_empty + st) * 8, ".release.cta")

    @cute.jit
    def v_role(self, base, s_bar, tbase, quad, lane):
        """Warps 4-7: V^T of each tile for TMEM quadrant `quad`, quarter by
        quarter."""
        stages = self.stages
        vsl = self.vslots
        g = lane // 4
        t4 = lane % 4
        for t in cutlass.range(self.n_tiles, unroll=1):
            st = t % stages
            ptx.mbarrier_wait_parity(
                s_bar + (self.bar_full + st) * 8, (t // stages) % 2, ".acquire.cta"
            )
            for h in cutlass.range_constexpr(4):
                vidx = t * 4 + h
                vs = vidx % vsl
                if vidx >= vsl:
                    ptx.mbarrier_wait_parity(
                        s_bar + (self.bar_vempty + vs) * 8,
                        (vidx // vsl + 1) % 2,
                        ".acquire.cta",
                    )
                ptx_tc.tc_fence_after()
                v_quarter_to_tmem(
                    base + st * self.stage_bytes + TC_QUARTER * h * NVFP4_PITCH,
                    quad,
                    g,
                    t4,
                    tbase + tmem(32 * quad, self.vcol + TC_VCOLS * vs),
                )
                tm_wait_st()
                ptx_tc.tc_fence_before()
                cute.arch.sync_warp()
                if lane == 0:
                    ptx.mbarrier_arrive(
                        s_bar + (self.bar_vfull + vs) * 8, ".release.cta"
                    )
            if lane == 0:
                ptx.mbarrier_arrive(s_bar + (self.bar_empty + st) * 8, ".release.cta")

    @cute.jit
    def qk_role(self, base, s_bar, tbase):
        """Warp 12 (converged; the elected lane issues): `S^T = K Q^T` of each tile,
        a burst a K chunk."""
        ks = self.kslots
        nq = self.nq
        uni = cute.arch.make_warp_uniform
        lead = ptx_tc.elect_leader()
        tb = uni(tbase)
        idq = Uint32(idesc_f16(TC_TILE, nq))
        qdesc = ptx_tc.smem_desc(uni(base + self.off_qt), 0, 1024, 2)
        for t in cutlass.range(self.n_tiles, unroll=1):
            ss = uni(t % 2)
            if t >= 2:
                ptx.mbarrier_wait_parity(
                    s_bar + (self.bar_sempty + ss) * 8, (t // 2 + 1) % 2, ".acquire.cta"
                )
            for c in cutlass.range_constexpr(self.kchunks):
                kidx = t * self.kchunks + c
                slot = uni(kidx % ks)
                ptx.mbarrier_wait_parity(
                    s_bar + (self.bar_kfull + slot) * 8,
                    (kidx // ks) % 2,
                    ".acquire.cta",
                )
                ptx_tc.tc_fence_after()
                ops = []
                for jj in cutlass.range_constexpr(self.kcols // 8):
                    j = (self.kchunk // 16) * c + jj
                    ops.append((0, 8 * jj, q_desc_addr(0, nq, j), 1 if j > 0 else 0))
                mma_ts_burst(
                    lead,
                    uni(tb + self.scol + nq * ss),
                    uni(tb + self.kcol + self.kcols * slot),
                    qdesc,
                    idq,
                    Int32(0),
                    ops=tuple(ops),
                )
                ptx_tc.tc_commit(lead, s_bar + (self.bar_kempty + slot) * 8)
            ptx_tc.tc_commit(lead, s_bar + (self.bar_sfull + ss) * 8)

    @cute.jit
    def pv_role(self, base, s_bar, tbase):
        """Warp 13 (converged; the elected lane issues): `O^T += V^T P^T` of each
        tile, a burst a V^T quarter, then the final commit."""
        nq = self.nq
        vsl = self.vslots
        uni = cute.arch.make_warp_uniform
        lead = ptx_tc.elect_leader()
        tb = uni(tbase)
        idp = Uint32(idesc_f16(TC_TILE, nq, True))
        for u in cutlass.range(self.n_tiles, unroll=1):
            ps = uni(u % 2)
            pdesc = ptx_tc.smem_desc(
                uni(base + self.off_pt + ps * ((nq // 8) * TC_P_SBO)), 128, TC_P_SBO, 0
            )
            ptx.mbarrier_wait_parity(
                s_bar + (self.bar_pfull + ps) * 8, (u // 2) % 2, ".acquire.cta"
            )
            for h in cutlass.range_constexpr(4):
                vidx = u * 4 + h
                vs = uni(vidx % vsl)
                ptx.mbarrier_wait_parity(
                    s_bar + (self.bar_vfull + vs) * 8, (vidx // vsl) % 2, ".acquire.cta"
                )
                ptx_tc.tc_fence_after()
                ops = []
                for b in cutlass.range_constexpr(4):
                    for kk in cutlass.range_constexpr(2):
                        acc = "first" if (h == 0 and kk == 0) else 1
                        ops.append(
                            (nq * b, 16 * b + 8 * kk, (4 * h + 2 * kk) * 128, acc)
                        )
                mma_ts_burst(
                    lead,
                    uni(tb + self.ocol),
                    uni(tb + self.vcol + TC_VCOLS * vs),
                    pdesc,
                    idp,
                    Int32(u > 0),
                    ops=tuple(ops),
                )
                ptx_tc.tc_commit(lead, s_bar + (self.bar_vempty + vs) * 8)
            ptx_tc.tc_commit(lead, s_bar + (self.bar_pempty + ps) * 8)
        ptx_tc.tc_commit(lead, s_bar + self.bar_ofin * 8)

    @cute.jit
    def s_role(self, base, s_bar, tbase, quad, lane, scale_log2):
        """Warps 8-11: the softmax of entry `32 quad + lane` of each tile (see the
        class docstring); finally (M, L) per head into `s_fin`."""
        nq = self.nq
        nqr = self.nqr
        s_ids = base + self.off_ids
        s_flag = base + self.off_flag
        s_red = base + self.off_red
        s_fin = base + self.off_fin
        k = 32 * quad + lane
        ninf = Float32(NEG_INF)
        zero = Float32(0.0)
        one = Float32(1.0)
        mrun = cute.make_rmem_tensor((nqr,), Float32)
        lp = cute.make_rmem_tensor((nqr,), Float32)
        x = cute.make_rmem_tensor((nqr,), Float32)
        alpha = cute.make_rmem_tensor((nqr,), Float32)
        for n in cutlass.range_constexpr(nqr):
            mrun[n] = ninf
            lp[n] = zero
        for t in cutlass.range(self.n_tiles, unroll=1):
            ss = t % 2
            ptx.mbarrier_wait_parity(
                s_bar + (self.bar_sfull + ss) * 8, (t // 2) % 2, ".acquire.cta"
            )
            ptx_tc.tc_fence_after()
            sv = tm_ld_32x32b_x16(tbase + tmem(32 * quad, self.scol + nq * ss))
            ptx_tc.tc_fence_before()
            cute.arch.sync_warp()
            if lane == 0:
                ptx.mbarrier_arrive(s_bar + (self.bar_sempty + ss) * 8, ".release.cta")
            tok = Int32(ptx.ld_shared_u32(s_ids + (t * TC_TILE + k) * 4))
            ovf = Int32(0)
            for n in cutlass.range_constexpr(nqr):
                v = ninf
                if tok >= 0:
                    v = ptx.mul_rn(sv[n], scale_log2)
                x[n] = v
                if ptx.sub_rn(v, mrun[n]) > Float32(TC_SLACK):
                    ovf = Int32(1)
            anyw = Int32(0)
            if cute.arch.vote_any_sync(ovf != Int32(0)):
                anyw = Int32(1)
            if lane == 0:
                ptx.st_shared_u32(s_flag + (ss * 4 + quad) * 4, anyw)
            _bar_sync_named(TC_BAR_SW, 128)
            anyc = Int32(0)
            for w in cutlass.range_constexpr(4):
                anyc = anyc | Int32(ptx.ld_shared_u32(s_flag + (ss * 4 + w) * 4))
            if anyc != Int32(0):
                # the tile maximum per head across the 4 warps
                for n in cutlass.range_constexpr(nqr):
                    m = x[n]
                    for o in cutlass.range_constexpr(5):
                        m = ptx.max_nan(m, cute.arch.shuffle_sync_bfly(m, 1 << o))
                    if lane == 0:
                        ptx.st_shared_f32(s_red + ((ss * 4 + quad) * nqr + n) * 4, m)
                _bar_sync_named(TC_BAR_SW, 128)
                moved = Int32(0)
                for n in cutlass.range_constexpr(nqr):
                    m = ninf
                    for w in cutlass.range_constexpr(4):
                        m = ptx.max_nan(
                            m, ptx.ld_shared_f32(s_red + ((ss * 4 + w) * nqr + n) * 4)
                        )
                    old = mrun[n]
                    a = one
                    if ptx.sub_rn(m, old) > Float32(TC_SLACK):
                        nm = _ceil_f32(m)
                        a = ptx.ex2_approx(ptx.sub_rn(old, nm))
                        mrun[n] = nm
                        moved = Int32(1)
                    alpha[n] = a
                    lp[n] = ptx.mul_rn(lp[n], a)
                if (moved != Int32(0)) & (t > 0):
                    # O^T *= alpha once the previous tile's PV completed
                    pu = t - 1
                    ptx.mbarrier_wait_parity(
                        s_bar + (self.bar_pempty + pu % 2) * 8,
                        (pu // 2) % 2,
                        ".acquire.cta",
                    )
                    ptx_tc.tc_fence_after()
                    for b in cutlass.range_constexpr(4):
                        ta = tbase + tmem(32 * quad, self.ocol + nq * b)
                        ov = tm_ld_32x32b_x16(ta)
                        nv = [
                            ptx.mul_rn(ov[n], alpha[n]) if n < nqr else ov[n]
                            for n in range(nq)
                        ]
                        tm_st_32x32b_xn_f32(ta, nv)
                    tm_wait_st()
            # P = 2^(x - M + 8) (F16) and the sums of the rounded values
            words = []
            for i in cutlass.range_constexpr(nqr // 2):
                ps = []
                for e in cutlass.range_constexpr(2):
                    n = 2 * i + e
                    ms = mrun[n]
                    if ms == ninf:
                        ms = zero
                    ps.append(
                        ptx.ex2_approx(ptx.add_rn(ptx.sub_rn(x[n], ms), Float32(8.0)))
                    )
                hw = _f16x2_f32(ps[0], ps[1])
                f0, f1 = _f16x2_to_f32x2(hw)
                lp[2 * i] = ptx.add_rn(lp[2 * i], f0)
                lp[2 * i + 1] = ptx.add_rn(lp[2 * i + 1], f1)
                words.append(hw)
            if t >= 2:
                ptx.mbarrier_wait_parity(
                    s_bar + (self.bar_pempty + ss) * 8, (t // 2 + 1) % 2, ".acquire.cta"
                )
            s_pt = base + self.off_pt + ss * (nq // 8) * TC_P_SBO
            for n8 in cutlass.range_constexpr(nqr // 8):
                ptx.st_shared_v4(
                    p_store_addr(s_pt, n8, k), tuple(words[4 * n8 : 4 * n8 + 4])
                )
            ptx.fence_proxy_async_shared_cta()
            ptx_tc.tc_fence_before()
            cute.arch.sync_warp()
            if lane == 0:
                ptx.mbarrier_arrive(s_bar + (self.bar_pfull + ss) * 8, ".release.cta")
        # (M, L) per head: the lanes' sums over the CTA's entries (fixed order)
        for n in cutlass.range_constexpr(nqr):
            s = lp[n]
            for o in cutlass.range_constexpr(5):
                s = ptx.add_rn(s, cute.arch.shuffle_sync_bfly(s, 1 << o))
            if lane == 0:
                ptx.st_shared_f32(s_red + ((8 + quad) * nqr + n) * 4, s)
        _bar_sync_named(TC_BAR_SW, 128)
        if (quad == 0) & (lane < nqr):
            tot = zero
            for w in cutlass.range_constexpr(4):
                tot = ptx.add_rn(
                    tot, ptx.ld_shared_f32(s_red + ((8 + w) * nqr + lane) * 4)
                )
            mv = mrun[0]
            for n in cutlass.range_constexpr(1, nqr):
                if lane == n:
                    mv = mrun[n]
            ptx.st_shared_f32(s_fin + lane * 4, mv)
            ptx.st_shared_f32(s_fin + (nqr + lane) * 4, tot)
