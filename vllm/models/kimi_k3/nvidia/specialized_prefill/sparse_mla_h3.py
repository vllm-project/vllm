# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""WIP, NOT USABLE: the split QK / PV issue warps (mma_qk / mma_pv) hang; the
single-MMA-warp version of this file was correct but slower, 4.2 ms at F16K.
Kept for the next iteration; excluded from tests and the bench.

Kimi K3.1 DSA prefill sparse MLA on Rubin (sm_107): hybrid orientation, S
double-buffered, one warpgroup per subtile (h3; h2 + the changes below).

h3 vs h2: TMEM Q latent atoms 0-1 (64 cols, .ts) with atoms 2-3 as SS operands,
which frees 64 columns for a second S buffer (64 + 2 x 64 + 384 = 576); warpgroup
u % 2 owns subtile u with the full 64-column rows (no per-subtile cross-WG
barrier); only the lazy-max shift of the previous subtile is handed over.

h2 description:

One CTA per SM and per token (every top-k row is delivered into one SM once: the
delivered-bytes gather floor). The shared-memory operand traffic of
the all-transposed form (Q^T and P^T re-fetched by every SS MMA) and
its cross-lane softmax are removed by mixing orientations per GEMM:

* QK heads on M, A from TMEM: S [128 (96 heads) x 64 keys] = Q_lat (TMEM, .ts)
  K_lat^T + Q_rope K_rope^T (SS); only the K rows are read from shared memory.
* softmax row per thread (thread = head): max, lazy-max test, exp2, l all
  thread-local; P [96 heads x 64 keys] E4M3 written K-major (SW64) to SMEM.
* PV keys on M: O^T [4 x 128 dims x 96 heads] += V^T (SS, MN-major) P^T with the
  P^T operand held in the Rubin B collector across the 4 O^T blocks.
TMEM (exclusive 576 columns): Q latent 128 + S 64 + O^T 384. Gathers (TMA
gather4, 3-stage ring of 128-key stages), epilogue (BF16 staging + TMA store with
per-block O^T release) as in ``sparse_mla_sol``.
"""

import math
from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint32, Uint64

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common import tensormap
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import asm
from vllm.models.kimi_k3.nvidia.specialized_prefill.sparse_mla import (
    D_NOPE,
    H,
    LOG2E,
    ROW,
    SDESC_SW64,
    SDESC_SW128,
    cvt_e4m3x2,
    ex2,
    fence_async_smem,
    gather4,
    ld_shared_f32,
    ld_shared_u32,
    ld_shared_v4f,
    mbar_arrive,
    mbar_arrive_tx,
    mbar_init,
    mbar_wait,
    named_bar,
    st_shared_f32,
    st_shared_u32,
    st_global_b16,
    st_shared_v4,
    stamp_clock,
    tc_commit,
    tc_fence_after,
    tc_fence_before,
    tc_mma,
    tma_tile2d,
    tmem_alloc_exclusive,
    tmem_free_exclusive,
    tmem_ld,
    tmem_st,
)
from vllm.models.kimi_k3.nvidia.specialized_prefill.sparse_mla_sol import tc_mma_cb

P_PRE, THR = 4, 4.5  # P = 2^(s - m + P_PRE) <= 2^(P_PRE + THR) = 362 < 448 (E4M3 max)
LOADERS = 16  # gather warps, one 4-row quad each per 64-key stage (gather4 issue
# costs ~200 clk per instruction per warp under load, so the quads are spread)
NS = 6  # 64-key KV stages (one per subtile: released after its PV)
IDX_BYTES = 2048 * 4  # one token's slot row (top-k <= 2048), double-buffered in smem
STAGE64 = 4 * 64 * 128 + 64 * 64  # 36864: 4 latent SW128 atoms + RoPE SW64
# warps: 0-7 softmax (2 WG x 32 columns, thread = head; lanes 96-127 = padding rows),
# 8-11 epilogue, 12 MMA, 13-28 gather, 29 Q + slot rows, 30-31 idle
W_EPI, W_MMA, W_LD = 8, 12, 13
THREADS = 32 * 32
REG_LAUNCH = 65536 // THREADS // 8 * 8  # 64
REG_SOFTMAX, REG_LOAD = 144, 32
assert 256 * REG_SOFTMAX + 128 * REG_LAUNCH + 640 * REG_LOAD <= THREADS * REG_LAUNCH

# shared memory (bytes)
OFF_QN = 0  # Q latent: 4 x [96 x 128 B] SW128; atoms 0-1 copied to TMEM, 2-3 SS A
OFF_QR = OFF_QN + 4 * H * 128  # Q RoPE: [128 rows x 64 B] SW64 (A of the SS RoPE MMA)
OFF_P = OFF_QR + 128 * 64  # 2 x P [96 heads x 64 keys] E4M3, K-major SW64
P_BYTES = H * 64
OFF_AL = OFF_P + 2 * P_BYTES  # [2 parity][128] alpha of a growing subtile
OFF_DLT = OFF_AL + 2 * 128 * 4  # [2 parity][128] max shift d of subtile u (0: none)
OFF_FLAG = OFF_DLT + 2 * 128 * 4  # [2 parity] u32: subtile u grew (= u + 1)
OFF_LS = OFF_FLAG + 16  # [2 token parity][2 WG][128] l partials at the final max
OFF_BAR = OFF_LS + 2 * 2 * 128 * 4
OFF_TMEM = OFF_BAR + 40 * 8  # barriers 0-39
OFF_IDX = (OFF_TMEM + 16 + 1023) // 1024 * 1024  # 2 x slot rows (bulk-copied per token)
OFF_KV = OFF_IDX + 2 * IDX_BYTES
SMEM_BYTES = OFF_KV + NS * STAGE64

B_QFULL, B_QEMPTY, B_QTM, B_OFULL = 0, 1, 2, 9
B_PVDONE = 36  # [2] by subtile parity (P buffer reuse, O^T rescale)
B_EPIDONE = 38  # [2] by token parity: the epilogue has read the token's l (LS)
W_PV = 30  # PV issuing warp (warp W_MMA issues the QKs)
B_SFULL, B_SFREE, B_PFULL, B_MREADY = 3, 5, 7, 11  # [2] each, by subtile parity
B_IDXFULL, B_INV = 14, 22  # [2] by token parity
B_KVFULL, B_KVEMPTY = 16, 24  # [NS]
B_IDXEMPTY = 30  # [2]
B_OFREE = 32  # [4] O^T blocks
C_Q, C_S, C_O = 0, 64, 192  # TMEM: Q latent atoms 0-1 (64), S 2 x 64, O^T 4 x 96

# instruction descriptors (dense kind::f8f6f4, E4M3 x E4M3 -> FP32, Rubin K64 bit 29)
IDESC_QK = (1 << 4) | (64 >> 3 << 17) | (128 >> 4 << 24) | (1 << 29)  # M128 N64
IDESC_PV = (1 << 4) | (H >> 3 << 17) | (128 >> 4 << 24) | (1 << 29) | (1 << 15)  # A MN

STAMP_CTAS, STAMP_TILES, STAMP_EV = 8, 64, 8


@asm()
def tc_mma_ts(d, a_tmem, b, idesc, acc):
    code = ("{ .reg .pred p; setp.ne.b32 p, $4, 0; "
            "tcgen05.mma.cta_group::1.kind::f8f6f4 [$0], [$1], $2, $3, p; }")
    return code, "r,r,l,r,r,~{memory}", (Uint32(d), Uint32(a_tmem), Uint64(b),
                                          Uint32(idesc), Uint32(acc))


@asm()
def tmem_st_u32(addr, vals):
    n = len(vals)
    regs = ",".join(f"${i + 1}" for i in range(n))
    code = (f"tcgen05.st.sync.aligned.32x32b.x{n}.b32 [$0], {{{regs}}}; "
            "tcgen05.wait::st.sync.aligned;")
    return code, "r" + ",r" * n + ",~{memory}", (Uint32(addr), *[Uint32(v) for v in vals])


@asm()
def bulk_g2s(dst, src, nbytes, bar):
    return ("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
            "r,l,r,r,~{memory}", (Uint32(dst), Int64(src), Uint32(nbytes), Uint32(bar)))


@asm()
def ld_shared_v4s(addr):
    return ("ld.shared.v4.b32 {$0,$1,$2,$3}, [$4];", "=r,=r,=r,=r,r,~{memory}",
            (Uint32(addr),), (Int32,) * 4)


@asm()
def ld_shared_v4u(addr):
    return ("ld.shared.v4.b32 {$0,$1,$2,$3}, [$4];", "=r,=r,=r,=r,r,~{memory}",
            (Uint32(addr),), (Uint32,) * 4)


def _bar(base, i):
    return base + Uint32(OFF_BAR + 8 * i)


@cute.jit
def _subs(n):
    """64-key subtiles of a row (at least one: empty rows still write zeros)."""
    t = (n + 63) // 64
    if t < 1:
        t = Int32(1)
    return t


class SparseMlaPrefillH3:
    def __init__(self, grid: int, stamps: bool = False, knobs: tuple = (0, 0)):
        self.grid, self.stamps = grid, stamps
        # diagnostics: no_store (epilogue skips staging stores + TMA stores),
        # no_mma (MMA warp only commits its barriers)
        knobs = tuple(knobs) + (0,) * (3 - len(knobs))
        # mode: 0 full; 1 gather only (MMA warp releases stages, softmax and
        # epilogue idle); 2 gather + QK/PV MMAs without softmax dependencies
        self.no_store, self.no_mma, self.mode = knobs
        # softmax sub-step stamps (WG 0, thread 0) in place of the pipeline stamps:
        # 2 S ready, 0 S in registers, 1 max + adopted shift, 4 decision published,
        # 5 P stored, 6 fenced, 3 P arrive
        self.sstamps = stamps
        self.stamps = False

    @cute.jit
    def __call__(self, q8: Int64, rows: Int32, kv: Int64, unit_rows: Int32, slots: Int64,
                 slot_stride: Int32, lengths: Int64, out: Int64, scale_log2: Float32,
                 out_scale: Float32, kv_count: Int32, stamp: Int64,
                 stream: cuda.CUstream):
        u8 = cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8
        bf16 = cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16
        l2 = cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B
        sw = cuda.CUtensorMapSwizzle
        qn = tensormap.encode_map(q8, u8, (D_NOPE, rows * H), (ROW,), (128, H),
                                  sw.CU_TENSOR_MAP_SWIZZLE_128B, l2)
        qr = tensormap.encode_map(q8 + D_NOPE, u8, (64, rows * H), (ROW,), (64, H),
                                  sw.CU_TENSOR_MAP_SWIZZLE_64B, l2)
        kvm = tensormap.encode_map(kv, u8, (ROW, kv_count), (ROW,), (128, 1),
                                   sw.CU_TENSOR_MAP_SWIZZLE_128B, l2)
        kvr = tensormap.encode_map(kv, u8, (ROW, kv_count), (ROW,), (64, 1),
                                   sw.CU_TENSOR_MAP_SWIZZLE_64B, l2)
        om = tensormap.encode_map(out, bf16, (D_NOPE, rows * H), (D_NOPE * 2,), (128, H),
                                  sw.CU_TENSOR_MAP_SWIZZLE_NONE, l2)
        self.kernel(qn, qr, kvm, kvr, om, out, rows, unit_rows, slots, slot_stride,
                    lengths, scale_log2, out_scale, stamp).launch(
            grid=(self.grid, 1, 1), block=(THREADS, 1, 1), smem=SMEM_BYTES,
            stream=stream)

    @cute.kernel
    def kernel(self, qn: tensormap.GridMap, qr: tensormap.GridMap,
               kvm: tensormap.GridMap, kvr: tensormap.GridMap, om: tensormap.GridMap,
               out: Int64, rows: Int32, unit_rows: Int32, slots: Int64, slot_stride: Int32,
               lengths: Int64, scale_log2: Float32, out_scale: Float32, stamp: Int64):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        lane = tid % 32
        smem = cutlass.utils.SmemAllocator()
        raw = smem.allocate_array(Uint8, SMEM_BYTES, byte_alignment=1024)
        base = Uint32(raw.toint())
        if tid == 0:
            for i, cnt in ((B_QFULL, 1), (B_QEMPTY, 1), (B_QTM, 4), (B_OFULL, 1),
                           (B_SFULL, 1), (B_SFULL + 1, 1), (B_SFREE, 4),
                           (B_SFREE + 1, 4), (B_PFULL, 4), (B_PFULL + 1, 4),
                           (B_MREADY, 4), (B_MREADY + 1, 4), (B_INV, 8), (B_INV + 1, 8),
                           (B_IDXFULL, 1), (B_IDXFULL + 1, 1),
                           (B_IDXEMPTY, LOADERS), (B_IDXEMPTY + 1, LOADERS),
                           (B_OFREE, 4), (B_OFREE + 1, 4), (B_OFREE + 2, 4),
                           (B_OFREE + 3, 4), (B_PVDONE, 1), (B_PVDONE + 1, 1),
                           (B_EPIDONE, 4), (B_EPIDONE + 1, 4)):
                mbar_init(_bar(base, i), Uint32(cnt))
            for s in cutlass.range_constexpr(NS):
                mbar_init(_bar(base, B_KVFULL + s), Uint32(1))
                mbar_init(_bar(base, B_KVEMPTY + s), Uint32(1))
            cute.arch.mbarrier_init_fence()
        if warp == 0:
            tmem_alloc_exclusive(base + Uint32(OFF_TMEM))
        tc_fence_before()
        cute.arch.sync_threads()
        tc_fence_after()
        taddr = ld_shared_u32(base + Uint32(OFF_TMEM))
        n_mine = (rows - cta + self.grid - 1) // self.grid
        xv = cute.make_rmem_tensor((64,), Float32)
        if warp < W_EPI:
            cute.arch.warpgroup_reg_alloc(REG_SOFTMAX)
            if cutlass.const_expr(self.mode == 0):
                self.softmax(base, tid, warp, lane, taddr, n_mine, lengths, cta,
                             scale_log2, out_scale, xv, stamp)
        elif warp < W_MMA:
            if cutlass.const_expr(self.mode == 0):
                    self.epilogue(base, tid, warp, lane, taddr, n_mine, cta, out, out_scale,
                              stamp)
        else:
            cute.arch.warpgroup_reg_dealloc(REG_LOAD)
            if warp == W_MMA:
                if cutlass.const_expr(self.mode == 0):
                    self.mma_qk(base, lane, taddr, n_mine, lengths, cta, stamp)
                else:
                    self.mma_diag(base, lane, taddr, n_mine, lengths, cta, stamp)
            elif warp == W_PV:
                if cutlass.const_expr(self.mode == 0):
                    self.mma_pv(base, lane, taddr, n_mine, lengths, cta, stamp)
            else:
                self.loader(base, warp - W_LD, lane, cta, n_mine,
                            tensormap.map_address(qn), tensormap.map_address(qr),
                            tensormap.map_address(kvm), tensormap.map_address(kvr),
                            unit_rows, slots, slot_stride, lengths, stamp)
        tc_fence_before()
        cute.arch.sync_threads()
        if warp == 0:
            tc_fence_after()
            tmem_free_exclusive(taddr)

    @cute.jit
    def stamp(self, ptr, cta, g, ev: cutlass.Constexpr):
        if cta < STAMP_CTAS and g < STAMP_TILES:
            stamp_clock(ptr + Int64(((cta * STAMP_TILES + g) * STAMP_EV + ev) * 8))

    # ------------------------------------------------------------------ gather
    @cute.jit
    def loader(self, base, pw, lane, cta, n_mine, tm_qn, tm_qr, tm_kv, tm_kr, unit_rows,
               slots, slot_stride, lengths, stamp):
        quads = (16 - pw + LOADERS - 1) // LOADERS
        lptr = cute.make_ptr(Int32, lengths, cute.AddressSpace.gmem, assumed_align=4)
        lens = cute.make_tensor(lptr, cute.make_layout(1 << 30))
        if pw == LOADERS:
            # Q warp: the next token's Q waits for this token's last QK (QEMPTY);
            # kept off the gather warps so the KV ring runs ahead across tokens
            if lane == 0:
                if n_mine > 0:
                    self.idx_copy(base, cta, Int32(0), lens, slots, slot_stride)
                for qi in range(n_mine):
                    row = cta + qi * self.grid
                    # the next token's slot row first (it only waits for the gathers
                    # of token qi - 1), then this token's Q (waits for its last QK)
                    if qi + 1 < n_mine:
                        self.idx_copy(base, cta, qi + 1, lens, slots, slot_stride)
                    mbar_wait(_bar(base, B_QEMPTY), Uint32((qi & 1) ^ 1))
                    mbar_arrive_tx(_bar(base, B_QFULL), Uint32(4 * H * 128 + H * 64))
                    for j in cutlass.range_constexpr(4):
                        tma_tile2d(base + Uint32(OFF_QN + j * H * 128), tm_qn,
                                   _bar(base, B_QFULL), Int32(128 * j), row * H)
                    tma_tile2d(base + Uint32(OFF_QR), tm_qr, _bar(base, B_QFULL),
                               Int32(0), row * H)
        elif pw < LOADERS:
            g = Int32(0)
            for qi in range(n_mine):
                row = cta + qi * self.grid
                n = lens[row]
                subs = _subs(n)
                par = qi % 2
                ibuf = base + Uint32(OFF_IDX) + Uint32(par) * Uint32(IDX_BYTES)
                mbar_wait(_bar(base, B_IDXFULL + par), Uint32((qi // 2) & 1))
                for t in range(subs):
                    s = g % NS
                    st = base + Uint32(OFF_KV) + Uint32(s) * Uint32(STAGE64)
                    full = _bar(base, B_KVFULL + s)
                    q = pw + LOADERS * lane
                    if lane >= quads:
                        q = pw  # idle lanes read a valid slot of the tile (unused)
                    key = t * 64 + 4 * q
                    r = ld_shared_v4s(ibuf + Uint32(key * 4))
                    if lane == 0:
                        mbar_wait(_bar(base, B_KVEMPTY + s), Uint32(((g // NS) & 1) ^ 1))
                        if pw == 0:
                            mbar_arrive_tx(full, Uint32(STAGE64))
                            if cutlass.const_expr(self.stamps):
                                self.stamp(stamp, cta, g, 0)
                    cute.arch.sync_warp()
                    if lane < quads:
                        r0 = (r[0] >> 6) * unit_rows + (r[0] & 63)
                        r1 = (r[1] >> 6) * unit_rows + (r[1] & 63)
                        r2 = (r[2] >> 6) * unit_rows + (r[2] & 63)
                        r3 = (r[3] >> 6) * unit_rows + (r[3] & 63)
                        if r[0] < 0 or key >= n:
                            r0 = Int32(-1)
                        if r[1] < 0 or key + 1 >= n:
                            r1 = Int32(-1)
                        if r[2] < 0 or key + 2 >= n:
                            r2 = Int32(-1)
                        if r[3] < 0 or key + 3 >= n:
                            r3 = Int32(-1)
                        for a in cutlass.range_constexpr(4):
                            gather4(st + Uint32(a * 8192) + Uint32(q) * Uint32(512), tm_kv,
                                    full, 128 * a, r0, r1, r2, r3)
                        gather4(st + Uint32(4 * 8192) + Uint32(q) * Uint32(256), tm_kr,
                                full, D_NOPE, r0, r1, r2, r3)
                    if cutlass.const_expr(self.stamps):
                        if pw == 0 and lane == 0:
                            self.stamp(stamp, cta, g, 7)
                    g = g + 1
                cute.arch.sync_warp()
                if lane == 0:
                    mbar_arrive(_bar(base, B_IDXEMPTY + par))

    @cute.jit
    def idx_copy(self, base, cta, qi, lens, slots, slot_stride):
        """Slot row of token qi -> smem buffer qi % 2 (one bulk copy), so the gather
        warps read indices without a global-load latency per subtile."""
        row = cta + qi * self.grid
        par = qi % 2
        mbar_wait(_bar(base, B_IDXEMPTY + par), Uint32(((qi // 2) & 1) ^ 1))
        nb = Uint32(_subs(lens[row]) * 256)
        mbar_arrive_tx(_bar(base, B_IDXFULL + par), nb)
        bulk_g2s(base + Uint32(OFF_IDX) + Uint32(par) * Uint32(IDX_BYTES),
                 slots + Int64(row) * Int64(slot_stride) * Int64(4), nb,
                 _bar(base, B_IDXFULL + par))

    # ------------------------------------------------------------------ MMA
    @cute.jit
    def mma_diag(self, base, lane, taddr, n_mine, lengths, cta, stamp):
        """Diagnostic modes 1/2: per token wait for Q, per subtile wait for the KV
        stage, (mode 2: QK + PV MMAs on it), release it."""
        lptr = cute.make_ptr(Int32, lengths, cute.AddressSpace.gmem, assumed_align=4)
        lens = cute.make_tensor(lptr, cute.make_layout(1 << 30))
        u = Int32(0)
        for qi in range(n_mine):
            row = cta + qi * self.grid
            subs = _subs(lens[row])
            mbar_wait(_bar(base, B_QFULL), Uint32(qi & 1))
            for i in range(subs):
                s = u % NS
                st = base + Uint32(OFF_KV) + Uint32(s) * Uint32(STAGE64)
                mbar_wait(_bar(base, B_KVFULL + s), Uint32((u // NS) & 1))
                if cutlass.const_expr(self.stamps):
                    if lane == 0:
                        self.stamp(stamp, cta, u, 1)
                tc_fence_after()
                if lane == 0:
                    if cutlass.const_expr(self.mode == 2):
                        for j in cutlass.range_constexpr(4):
                            bd = Uint64(SDESC_SW128) | Uint64((st + Uint32(j * 8192)) >> Uint32(4))
                            for k2 in cutlass.range_constexpr(2):
                                tc_mma_ts(taddr + Uint32(C_S),
                                          taddr + Uint32(C_Q + 32 * j + 16 * k2),
                                          bd + Uint64(k2 * 4), Uint32(IDESC_QK), Uint32(1))
                        bd = Uint64(SDESC_SW64) | Uint64((base + Uint32(OFF_P)) >> Uint32(4))
                        for b in cutlass.range_constexpr(4):
                            ad = Uint64(SDESC_SW128) | Uint64((st + Uint32(b * 8192)) >> Uint32(4))
                            op = "fill" if b == 0 else ("lastuse" if b == 3 else "use")
                            tc_mma_cb(taddr + Uint32(C_O + 96 * b), ad, bd, Uint32(IDESC_PV),
                                      Uint32(1), op)
                    tc_commit(_bar(base, B_KVEMPTY + s))
                    if i == subs - 1:
                        tc_commit(_bar(base, B_QEMPTY))
                cute.arch.sync_warp()
                u = u + 1

    @cute.jit
    def mma_qk(self, base, lane, taddr, n_mine, lengths, cta, stamp):
        """QK issuing warp: QK(u) into S buffer u % 2 as soon as the stage landed and
        that buffer was read (SFREE u - 2): never waits for a P."""
        lptr = cute.make_ptr(Int32, lengths, cute.AddressSpace.gmem, assumed_align=4)
        lens = cute.make_tensor(lptr, cute.make_layout(1 << 30))
        u = Int32(0)
        for qi in range(n_mine):
            row = cta + qi * self.grid
            subs = _subs(lens[row])
            mbar_wait(_bar(base, B_QTM), Uint32(qi & 1))
            tc_fence_after()
            for i in range(subs):
                if u >= 2:
                    mbar_wait(_bar(base, B_SFREE + u % 2), Uint32(((u - 2) // 2) & 1))
                    tc_fence_after()
                self.qk(base, lane, taddr, u, i == subs - 1, cta, stamp)
                u = u + 1

    @cute.jit
    def mma_pv(self, base, lane, taddr, n_mine, lengths, cta, stamp):
        """PV issuing warp: PV(u) once P(u) is ready; releases the KV stage."""
        lptr = cute.make_ptr(Int32, lengths, cute.AddressSpace.gmem, assumed_align=4)
        lens = cute.make_tensor(lptr, cute.make_layout(1 << 30))
        u = Int32(0)
        for qi in range(n_mine):
            row = cta + qi * self.grid
            subs = _subs(lens[row])
            for i in range(subs):
                self.pv(base, lane, taddr, u, i, i == subs - 1, qi, cta, stamp)
                u = u + 1

    @cute.jit
    def qk(self, base, lane, taddr, u, last, cta, stamp):
        """S(u) [128 x 64] = Q_lat atoms 0-1 (TMEM, .ts) + atoms 2-3 (SS) + RoPE (SS)
        against the stage's 64 K rows."""
        s = u % NS
        st = base + Uint32(OFF_KV) + Uint32(s) * Uint32(STAGE64)
        mbar_wait(_bar(base, B_KVFULL + s), Uint32((u // NS) & 1))
        if cutlass.const_expr(self.stamps):
            if lane == 0:
                self.stamp(stamp, cta, u, 1)
        fence_async_smem()
        tc_fence_after()
        cs = taddr + Uint32(C_S) + Uint32(64) * Uint32(u % 2)
        if lane == 0:
            for j in cutlass.range_constexpr(4):
                bd = Uint64(SDESC_SW128) | Uint64((st + Uint32(j * 8192)) >> Uint32(4))
                ad = Uint64(SDESC_SW128) | Uint64(
                    (base + Uint32(OFF_QN + j * H * 128)) >> Uint32(4))
                for k2 in cutlass.range_constexpr(2):
                    acc = Uint32(1 if (j + k2) > 0 else 0)
                    if cutlass.const_expr(j < 2):
                        tc_mma_ts(cs, taddr + Uint32(C_Q + 32 * j + 16 * k2),
                                  bd + Uint64(k2 * 4), Uint32(IDESC_QK), acc)
                    else:
                        tc_mma(cs, ad + Uint64(k2 * 4), bd + Uint64(k2 * 4),
                               Uint32(IDESC_QK), acc)
            ad = Uint64(SDESC_SW64) | Uint64((base + Uint32(OFF_QR)) >> Uint32(4))
            bd = Uint64(SDESC_SW64) | Uint64((st + Uint32(4 * 8192)) >> Uint32(4))
            tc_mma(cs, ad, bd, Uint32(IDESC_QK), Uint32(1))
            tc_commit(_bar(base, B_SFULL + u % 2))
            if last:
                tc_commit(_bar(base, B_QEMPTY))
        cute.arch.sync_warp()

    @cute.jit
    def pv(self, base, lane, taddr, u, i, last, qi, cta, stamp):
        """O^T += V^T (the stage's 64 keys) P^T(u); P^T in the B collector for the
        4 O^T blocks."""
        s = u % NS
        st = base + Uint32(OFF_KV) + Uint32(s) * Uint32(STAGE64)
        mbar_wait(_bar(base, B_PFULL + u % 2), Uint32((u // 2) & 1))
        if cutlass.const_expr(self.stamps):
            if lane == 0:
                self.stamp(stamp, cta, u, 4)
        tc_fence_after()
        pbuf = base + Uint32(OFF_P) + Uint32(u % 2) * Uint32(P_BYTES)
        if lane == 0:
            bd = Uint64(SDESC_SW64) | Uint64(pbuf >> Uint32(4))
            for b in cutlass.range_constexpr(4):
                if i == 0:
                    mbar_wait(_bar(base, B_OFREE + b), Uint32((qi & 1) ^ 1))
                    tc_fence_after()
                ad = Uint64(SDESC_SW128) | Uint64((st + Uint32(b * 8192)) >> Uint32(4))
                acc = Uint32(1)
                if i == 0:
                    acc = Uint32(0)
                op = "fill" if b == 0 else ("lastuse" if b == 3 else "use")
                tc_mma_cb(taddr + Uint32(C_O + 96 * b), ad, bd, Uint32(IDESC_PV), acc, op)
            tc_commit(_bar(base, B_KVEMPTY + s))
            tc_commit(_bar(base, B_PVDONE + u % 2))
            if last:
                tc_commit(_bar(base, B_OFULL))
        cute.arch.sync_warp()

    # ------------------------------------------------------------------ softmax
    @cute.jit
    def softmax(self, base, tid, warp, lane, taddr, n_mine, lengths, cta, scale_log2,
                out_scale, xv, stamp):
        """Warpgroup w owns the subtiles u with u % 2 == w (S buffer w); thread h =
        head h (TMEM lane h; lanes 96-127, warp 3 of each WG, are padding rows).
        Each WG keeps its own view of m (as m - P_PRE) and l; the only cross-WG
        dependency is the previous subtile's lazy-max shift d (MREADY), applied to
        the view before this subtile's own decision."""
        lptr = cute.make_ptr(Int32, lengths, cute.AddressSpace.gmem, assumed_align=4)
        lens = cute.make_tensor(lptr, cute.make_layout(1 << 30))
        w = warp // 4
        h = tid % 128
        lane_addr = taddr + (Uint32((warp % 4) * 32) << Uint32(16))
        real = h < H
        lim = Float32(P_PRE + THR)
        u = Int32(0)  # global subtile counter (all tokens, both WGs)
        for qi in range(n_mine):
            row = cta + qi * self.grid
            n = lens[row]
            subs = _subs(n)
            # ---- Q latent atoms 0-1 -> TMEM, by the owner of the previous token's
            # last subtile (it has seen that S: every QK of the token is done)
            copier = Int32(0)
            if u > 0:
                copier = (u - 1) % 2
            if w == copier:
                mbar_wait(_bar(base, B_QFULL), Uint32(qi & 1))
                if real:
                    for j in cutlass.range_constexpr(2):
                        words = []
                        for c in cutlass.range_constexpr(8):
                            a = base + Uint32(OFF_QN + j * H * 128) + Uint32(h * 128) + (
                                (Uint32(c) ^ Uint32(h % 8)) << Uint32(4))
                            w4 = ld_shared_v4u(a)
                            words.extend([w4[0], w4[1], w4[2], w4[3]])
                        tmem_st_u32(lane_addr + Uint32(C_Q + 32 * j), words)
                tc_fence_before()
                cute.arch.sync_warp()
                if lane == 0:
                    mbar_arrive(_bar(base, B_QTM))
            mp = Float32(0.0)
            lsum = Float32(0.0)
            for i in range(subs):
                if u % 2 == w:
                    mbar_wait(_bar(base, B_SFULL + w), Uint32((u // 2) & 1))
                    if cutlass.const_expr(self.sstamps):
                        if tid == 0:
                            self.stamp(stamp, cta, u, 2)
                    tc_fence_after()
                    cs = lane_addr + Uint32(C_S + 64 * w)
                    sa = tmem_ld(cs, 32)
                    sb = tmem_ld(cs + Uint32(32), 32)
                    if cutlass.const_expr(self.sstamps):
                        if tid == 0:
                            self.stamp(stamp, cta, u, 0)
                    tc_fence_before()
                    cute.arch.sync_warp()
                    if lane == 0:
                        mbar_arrive(_bar(base, B_SFREE + w))
                    for k in cutlass.range_constexpr(64):
                        v = sa[k] if k < 32 else sb[k - 32]
                        xv[k] = v * scale_log2 - mp
                    key0 = 64 * i
                    if key0 + 64 > n:
                        for k in cutlass.range_constexpr(64):
                            if key0 + k >= n:
                                xv[k] = Float32(-math.inf)
                    m16 = [cute.arch.fmax(cute.arch.fmax(xv[4 * q], xv[4 * q + 1]),
                                          cute.arch.fmax(xv[4 * q + 2], xv[4 * q + 3]))
                           for q in range(16)]
                    m4 = [cute.arch.fmax(cute.arch.fmax(m16[4 * q], m16[4 * q + 1]),
                                         cute.arch.fmax(m16[4 * q + 2], m16[4 * q + 3]))
                          for q in range(4)]
                    xm = cute.arch.fmax(cute.arch.fmax(m4[0], m4[1]),
                                        cute.arch.fmax(m4[2], m4[3]))
                    # adopt the previous subtile's (other WG) max shift
                    if i > 0:
                        pu = u - 1
                        mbar_wait(_bar(base, B_MREADY + pu % 2), Uint32((pu // 2) & 1))
                        if ld_shared_u32(base + Uint32(OFF_FLAG + (pu % 2) * 4)) == Uint32(u):
                            dd = ld_shared_f32(base + Uint32(OFF_DLT + ((pu % 2) * 128 + h) * 4))
                            if dd != Float32(0.0):
                                mp = mp + dd
                                xm = xm - dd
                                lsum = lsum * ex2(-dd)
                                for k in cutlass.range_constexpr(64):
                                    xv[k] = xv[k] - dd
                    if cutlass.const_expr(self.sstamps):
                        if tid == 0:
                            self.stamp(stamp, cta, u, 1)
                    d = Float32(0.0)
                    grow = Int32(0)
                    if real:
                        if i == 0:
                            if xm > Float32(-1e30):
                                d = xm - Float32(P_PRE)
                        elif xm > lim:
                            d = xm - Float32(P_PRE)
                            grow = Int32(1)
                    alpha = Float32(1.0)
                    if d != Float32(0.0):
                        mp = mp + d
                        for k in cutlass.range_constexpr(64):
                            xv[k] = xv[k] - d
                    if grow != 0:
                        alpha = ex2(-d)
                        lsum = lsum * alpha
                    st_shared_f32(base + Uint32(OFF_DLT + (w * 128 + h) * 4), d)
                    alb = base + Uint32(OFF_AL + w * 512)
                    st_shared_f32(alb + Uint32(h * 4), alpha)
                    fl = base + Uint32(OFF_FLAG + w * 4)
                    if cute.arch.vote_any_sync(d != Float32(0.0)) and lane == 0:
                        st_shared_u32(fl, Uint32(u + 1))
                    named_bar(1 + w, 128)
                    gflag = ld_shared_u32(fl) == Uint32(u + 1)
                    if lane == 0:
                        mbar_arrive(_bar(base, B_MREADY + w))
                    if cutlass.const_expr(self.sstamps):
                        if tid == 0:
                            self.stamp(stamp, cta, u, 4)
                    if gflag and i > 0:
                        # O^T rescale (this WG's 4 warps: lanes = dims, all 4 blocks)
                        # after PV(u - 1), before PV(u)
                        pu = u - 1
                        mbar_wait(_bar(base, B_PVDONE + pu % 2), Uint32((pu // 2) & 1))
                        tc_fence_after()
                        for b in cutlass.range_constexpr(4):
                            for c in cutlass.range_constexpr(6):
                                col = lane_addr + Uint32(C_O + 96 * b + 16 * c)
                                oa = tmem_ld(col, 16)
                                a4s = [ld_shared_v4f(alb + Uint32(64 * c + 16 * q))
                                       for q in range(4)]
                                tmem_st(col, [oa[k] * a4s[k // 4][k % 4] for k in range(16)])
                        tc_fence_before()
                    # P row h (64 keys, E4M3) -> P buffer w (K-major SW64); l += P.
                    # The buffer's previous reader is PV(u - 2) (issued by another warp
                    # than the QK, so wait for it explicitly)
                    if u >= 2:
                        mbar_wait(_bar(base, B_PVDONE + w), Uint32(((u - 2) // 2) & 1))
                    if real:
                        pbuf = base + Uint32(OFF_P + w * P_BYTES)
                        for c in cutlass.range_constexpr(4):
                            wd = []
                            ps = []
                            for q in cutlass.range_constexpr(4):
                                k = 16 * c + 4 * q
                                p0 = ex2(xv[k])
                                p1 = ex2(xv[k + 1])
                                p2 = ex2(xv[k + 2])
                                p3 = ex2(xv[k + 3])
                                ps.append((p0 + p1) + (p2 + p3))
                                wd.append(cvt_e4m3x2(p0, p1)
                                          | (cvt_e4m3x2(p2, p3) << Uint32(16)))
                            lsum = lsum + ((ps[0] + ps[1]) + (ps[2] + ps[3]))
                            st_shared_v4(pbuf + Uint32(h * 64) + (
                                (Uint32(c) ^ ((Uint32(h) >> Uint32(1)) & Uint32(3)))
                                << Uint32(4)), wd[0], wd[1], wd[2], wd[3])
                    if cutlass.const_expr(self.sstamps):
                        if tid == 0:
                            self.stamp(stamp, cta, u, 5)
                    fence_async_smem()
                    tc_fence_before()
                    cute.arch.sync_warp()
                    if cutlass.const_expr(self.sstamps):
                        if tid == 0:
                            self.stamp(stamp, cta, u, 6)
                            self.stamp(stamp, cta, u, 3)
                    if lane == 0:
                        mbar_arrive(_bar(base, B_PFULL + w))
                u = u + 1
            # ---- token end: adopt the last subtile's shift if the other WG owns it,
            # then this WG's l (at the token's final max) -> LS for the epilogue
            ul = u - 1
            if ul % 2 != w:
                mbar_wait(_bar(base, B_MREADY + ul % 2), Uint32((ul // 2) & 1))
                if ld_shared_u32(base + Uint32(OFF_FLAG + (ul % 2) * 4)) == Uint32(ul + 1):
                    dd = ld_shared_f32(base + Uint32(OFF_DLT + ((ul % 2) * 128 + h) * 4))
                    lsum = lsum * ex2(-dd)
            # the QK warp no longer waits for PV: the softmax can run two short
            # tokens ahead of the epilogue; LS / INV of this parity must be consumed
            if qi >= 2:
                mbar_wait(_bar(base, B_EPIDONE + qi % 2), Uint32(((qi - 2) // 2) & 1))
            st_shared_f32(base + Uint32(OFF_LS + (((qi % 2) * 2 + w) * 128 + h) * 4), lsum)
            cute.arch.sync_warp()
            if lane == 0:
                mbar_arrive(_bar(base, B_INV + qi % 2))

    # ------------------------------------------------------------------ epilogue
    @cute.jit
    def epilogue(self, base, tid, warp, lane, taddr, n_mine, cta, out, out_scale, stamp):
        """Thread = dim e of a 128-dim O^T block: O * (s / l) -> BF16 stored straight
        to global (a warp writes 64 contiguous bytes per head); block b's TMEM is
        released (OFREE b) as soon as it has been read."""
        e = tid - 32 * W_EPI
        wq = warp - W_EPI
        lane_addr = taddr + (Uint32(wq * 32) << Uint32(16))
        for qi in range(n_mine):
            row = cta + qi * self.grid
            mbar_wait(_bar(base, B_OFULL), Uint32(qi & 1))
            mbar_wait(_bar(base, B_INV + qi % 2), Uint32((qi // 2) & 1))
            ls0 = base + Uint32(OFF_LS) + Uint32((qi % 2) * 1024)
            # 1/l per head once per token (into the WG-1 half of this token's LS)
            if e < H:
                lt = ld_shared_f32(ls0 + Uint32(e * 4)) + ld_shared_f32(
                    ls0 + Uint32(512 + e * 4))
                ivh = Float32(0.0)
                if lt > Float32(0.0):
                    ivh = out_scale / lt
                st_shared_f32(ls0 + Uint32(512 + e * 4), ivh)
            named_bar(3, 128)
            tc_fence_after()
            if cutlass.const_expr(self.stamps):
                if e == 0:
                    self.stamp(stamp, cta, Int32(qi), 5)
            orow = out + Int64(row) * Int64(H * D_NOPE * 2) + Int64(e * 2)
            for b in cutlass.range_constexpr(4):
                for c in cutlass.range_constexpr(3):
                    o = tmem_ld(lane_addr + Uint32(C_O + 96 * b + 32 * c), 32)
                    if c == 2:
                        tc_fence_before()
                        cute.arch.sync_warp()
                        if lane == 0:
                            mbar_arrive(_bar(base, B_OFREE + b))
                    for k8 in cutlass.range_constexpr(8):
                        iv = ld_shared_v4f(ls0 + Uint32(512 + (32 * c + 4 * k8) * 4))
                        for q in cutlass.range_constexpr(4):
                            hh = 32 * c + 4 * k8 + q
                            if cutlass.const_expr(not self.no_store):
                                st_global_b16(orow + Int64((hh * D_NOPE + 128 * b) * 2),
                                              o[4 * k8 + q] * iv[q])
            cute.arch.sync_warp()
            if lane == 0:
                mbar_arrive(_bar(base, B_EPIDONE + qi % 2))
            if cutlass.const_expr(self.stamps):
                if e == 0:
                    self.stamp(stamp, cta, Int32(qi), 6)


@cache
def _compiled(grid: int, stamps: bool, knobs: tuple = (0, 0)):
    kernel = SparseMlaPrefillH3(grid, stamps, knobs)
    args = (Int64(0), Int32(1), Int64(0), Int32(64), Int64(0), Int32(1), Int64(0), Int64(0),
            Float32(1.0), Float32(1.0), Int32(64), Int64(0), cuda.CUstream(0))
    return cute.compile(kernel, *args, options=f"--ptxas-options -maxrregcount={REG_LAUNCH}")


def sparse_mla_prefill_h3(q8: torch.Tensor, kv_rows: torch.Tensor, slots: torch.Tensor,
                          lengths: torch.Tensor, scale: float, out_scale: float,
                          unit_rows: int = 64, out: torch.Tensor | None = None,
                          stamps: torch.Tensor | None = None,
                          knobs: tuple = (0, 0)) -> torch.Tensor:
    """Same contract as ``sparse_mla_sol.sparse_mla_prefill_sol``."""
    t = q8.shape[0]
    if q8.shape[1:] != (H, ROW) or not q8.is_contiguous():
        raise ValueError(f"sparse_mla_prefill_h3: q8 must be contiguous [T, {H}, {ROW}]")
    if out is None:
        out = torch.empty((t, H, D_NOPE), dtype=torch.bfloat16, device=q8.device)
    if not out.is_contiguous() or out.shape != (t, H, D_NOPE):
        raise ValueError("sparse_mla_prefill_h3: out must be contiguous [T, 96, 512]")
    if t == 0:
        return out
    sms = torch.cuda.get_device_properties(q8.device).multi_processor_count
    grid = min(sms, t)
    fn = _compiled(grid, stamps is not None, tuple(knobs))
    stream = cuda.CUstream(torch.cuda.current_stream(q8.device).cuda_stream)
    fn(Int64(q8.data_ptr()), Int32(t), Int64(kv_rows.data_ptr()), Int32(unit_rows),
       Int64(slots.data_ptr()), Int32(slots.stride(0)), Int64(lengths.data_ptr()),
       Int64(out.data_ptr()), Float32(scale * LOG2E), Float32(out_scale),
       Int32(kv_rows.shape[0]), Int64(0 if stamps is None else stamps.data_ptr()), stream)
    return out
