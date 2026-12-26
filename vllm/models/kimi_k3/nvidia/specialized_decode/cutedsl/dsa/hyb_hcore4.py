#!/usr/bin/env python3
"""hcore v4 (DSA-CORE-3, k31-ll2): v3 + ORDERED output sum (HC4_ORD=1, default). The 16 CTAs of a row no longer
red.add their 32-latent partial h into out32. Each CTA s owns columns [8H s, +8H) of the row's H x 128 outputs; every
lane st.async's its 4 partial columns (v4) into the owner's receive buffer [16 src][8H] (mbarrier complete_tx, no
cluster barrier); the owner waits on its mbarrier (expect_tx 16 x 8H x 4 B, armed in the prologue), sums the 16
sources in fixed order src 0..15 and writes h with plain st.global.v4. Bitwise run-to-run. No parity zeroing needed
(plain stores overwrite); the parity argument is kept for double buffering. HC4_ORD=0 = v3 (atomic red).

hcore v3 (DSA-CORE-2, k31-ll2): v2 + (a) gather as 3 cp.async groups (atoms 0-1 | atoms 2-3 as full-warp row-pair
copies | RoPE dense, 8 rows per instruction: 36 copy instructions per thread instead of 64), QK MMAs issued per landed
group (4 + 4 + 1, one commit); (b) merge + W_UV fused per warp (warp = head, lane = latent, merged O broadcast by
shfl, lane = 4 output columns, one vector red.global.add per lane); (c) the 4 O^T TMEM loads under one wait::ld.
VRED: 1 = red.global.add.v4.f32, 2 = red.global.v4.f32.add (alt spelling), 0 = scalar red (fallback).

hcore v2 (DSA-CORE lane, k31-ll2): v1 + row-major cp.async gather (v0), BF16-packed O^T pushes (stock split-partial
rounding), 192 threads at H > 4 (one-pass merge, all merge loads issued before use), W_UV 2 columns per thread.

hcore v1 (DSA-CORE lane, k31-ll2): the hybrid head-parallel sparse MLA core, v0 + the named fixes.

Same contract as hcore.py v0 (H heads x R rows x 2048 global slot ids into a replicated FP8 576-B latent KV), except
the output: h is accumulated in FP32 by red.global.add into out32[parity][R][H x 128] (atomic order = Q2), and the
kernel zeroes out32[1 - parity] for the next call (the consumer reads parity p before the call after next).

Changes vs v0:
  * gather: TMA tile::gather4 (lane q of warp 0 = keys 4q..4q+3), one mbarrier per SW128 latent atom + one for RoPE;
    the QK MMAs of atom a issue as soon as atom a lands (QK overlaps the gather).
  * push 1: each thread's H O^T values are one vector remote store (receive layout [src][32 lat][NL]); stats by 16
    threads, vector stores.
  * ONE cluster exchange: after it, CTA s merges latent [32 s, +32) of all H heads (O -> BF16, as served), applies
    W_UV over those 32 latents for all H x 128 columns (thread = column, W_UV slice staged before the PDL wait) and
    red.global.add.f32 the partial h. No second barrier, no O fetch.
Arms: ARM 0 sync/exchange only, 1 gather + exchange (no math), 2 full.

Usage (cluster, 1 GPU): python3 -I hcore1.py OUTDIR [--heads 3,6] [--arms 0,1,2] [--patterns cold,hot,overlap,real]
  [--check] [--realsel FILE]
"""
import argparse
import json
import math
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cuda.bindings.driver as cuda  # noqa: E402
import cutlass  # noqa: E402
import cutlass.cute as cute  # noqa: E402
import torch  # noqa: E402
from cutlass import Float32, Int32, Int64, Uint8, Uint32, Uint64  # noqa: E402

import hyb_hcore as H0  # noqa: E402
from hyb_hcore import (  # noqa: E402
    asm, bar_sync, bf16_bits, bf16x2_f32, cp_rows4, cluster_arrive, cluster_arrive_relaxed, cluster_rank, cluster_wait, commit_e,
    cp16, cp_commit, cp_wait_all, cvt_e4m3x2, ex2, fmax, fence_async_smem, fence_mbar_init, griddep_launch,
    griddep_wait, ld_global_s32, ld_global_s32_pred, ld_global_v4, ld_shared_f32, ld_shared_u32, ld_shared_v4u,
    mapa, mbar_init, mbar_wait, mma_e, redux_max_f32, shfl_bfly, st_shared_f32, st_shared_v4, stamp_clk,
    stamp_gt, tc_fence_after, tc_fence_before, tmem_alloc, tmem_free, tmem_ld, LOG2E, ROW, TOPK, NT, NPAD,
    THREADS, SDESC_SW128, SDESC_SW64, P_DESC, IDESC_QK, IDESC_PV, NSTAMP,
)

import hyb_tensormap as tensormap  # noqa: E402

MMA_K = int(os.environ.get('HC_MMA_K', '32'))  # FP8 tcgen05 K per MMA: 32 on sm_100/103
DM = 0x3FFF  # UMMA descriptor start-address field (cluster launch: SMEM base carries rank << 24)


@asm()
def mbar_arrive_tx(bar, nbytes):
    return ("mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;", "r,r,~{memory}",
            (Uint32(bar), Uint32(nbytes)))


@asm()
def gather4(dst, desc, bar, col, r0, r1, r2, r3):
    code = ("cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
            ".mbarrier::complete_tx::bytes [$0],[$1,{$3,$4,$5,$6,$7}],[$2];")
    return code, "r,l,r,r,r,r,r,r,~{memory}", (Uint32(dst), Int64(desc), Uint32(bar), Int32(col), Int32(r0),
                                                Int32(r1), Int32(r2), Int32(r3))


@asm()
def st_dsmem_v4(addr, a, b, c, d):
    return ("st.shared::cluster.v4.f32 [$0], {$1,$2,$3,$4};", "r,f,f,f,f,~{memory}",
            (Uint32(addr), Float32(a), Float32(b), Float32(c), Float32(d)))


@asm(Int32, pure=True)
def shfl_idx(v, src):
    return "shfl.sync.idx.b32 $0, $1, $2, 31, -1;", "=r,r,r", (Int32(v), Int32(src))


@asm()
def cp16z(dst, src, nb):
    return "cp.async.cg.shared.global [$0], [$1], 16, $2;", "r,l,r,~{memory}", (Uint32(dst), Int64(src), Uint32(nb))


@asm()
def cp_wait_n(n: int):
    return f"cp.async.wait_group {n};", "~{memory}", ()


@asm(Uint32, pure=True)
def pack_bf16x2(lo, hi):
    return "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", (Float32(lo), Float32(hi))


@asm()
def st_dsmem_v2u(addr, a, b):
    return "st.shared::cluster.v2.b32 [$0], {$1,$2};", "r,r,r,~{memory}", (Uint32(addr), Uint32(a), Uint32(b))


@asm()
def st_dsmem_v4u(addr, a, b, c, d):
    return ("st.shared::cluster.v4.b32 [$0], {$1,$2,$3,$4};", "r,r,r,r,r,~{memory}",
            (Uint32(addr), Uint32(a), Uint32(b), Uint32(c), Uint32(d)))


@asm()
def red_add_f32(ptr, v):
    return "red.global.add.f32 [$0], $1;", "l,f,~{memory}", (Int64(ptr), Float32(v))


@asm()
def st_global_f32(ptr, v):
    return "st.global.f32 [$0], $1;", "l,f,~{memory}", (Int64(ptr), Float32(v))


@asm(Float32, pure=True)
def bf16_round(v):
    return ("{ .reg .b16 t; cvt.rn.bf16.f32 t, $1; cvt.u32.u16 $0, t; shl.b32 $0, $0, 16; }",
            "=f,f", (Float32(v),))


@asm(Float32)
def ld_shared_bf16(addr):
    return ("{ .reg .b16 t; .reg .b32 u; ld.shared.b16 t, [$1]; cvt.u32.u16 u, t; shl.b32 $0, u, 16; }",
            "=f,r,~{memory}", (Uint32(addr),))


@asm()
def red_add_v4(ptr, a, b, c, d, form: int):
    op = {1: "red.global.add.v4.f32", 2: "red.global.v4.f32.add"}[form]
    return (op + " [$0], {$1,$2,$3,$4};", "l,f,f,f,f,~{memory}",
            (Int64(ptr), Float32(a), Float32(b), Float32(c), Float32(d)))


@asm(Float32, pure=True)
def shfl_idx_f(v, src):
    return "shfl.sync.idx.b32 $0, $1, $2, 31, -1;", "=f,f,r", (Float32(v), Int32(src))


@asm()
def ld_shared_v2u(addr):
    return "ld.shared.v2.b32 {$0,$1}, [$2];", "=r,=r,r,~{memory}", (Uint32(addr),), (Uint32, Uint32)


@asm()
def tmem_ld4(a0, a1, a2, a3, n: int):
    """4 x tcgen05.ld 32x32b.x<n> (one per address), then ONE wait::ld. Returns 4n floats (block-major)."""
    code = ""
    for b in range(4):
        regs = ",".join(f"${b * n + i}" for i in range(n))
        code += f"tcgen05.ld.sync.aligned.32x32b.x{n}.b32 {{{regs}}}, [${4 * n + b}]; "
    code += "tcgen05.wait::ld.sync.aligned;"
    return code, ",".join(["=f"] * (4 * n) + ["r"] * 4 + ["~{memory}"]), (Uint32(a0), Uint32(a1), Uint32(a2),
                                                                         Uint32(a3)), (Float32,) * (4 * n)


@asm()
def ld_merge16(am, ao):
    """One block of 48 shared loads (issued back to back): m_r at am + 64 r, l_r at am + 64 r + 32 (f32), O_r at
    ao + 512 r (bf16 -> f32). Returns m[16], l[16], o[16]."""
    code = "{ .reg .b16 t<16>; .reg .b32 u<16>; "
    for r in range(16):
        code += (f"ld.shared.f32 ${r}, [$48+{64 * r}]; ld.shared.f32 ${16 + r}, [$48+{64 * r + 32}]; "
                 f"ld.shared.b16 t{r}, [$49+{512 * r}]; ")
    for r in range(16):
        code += f"cvt.u32.u16 u{r}, t{r}; shl.b32 ${32 + r}, u{r}, 16; "
    code += "}"
    return code, ",".join(["=f"] * 48 + ["r", "r", "~{memory}"]), (Uint32(am), Uint32(ao)), (Float32,) * 48


@asm()
def ld_w16(a):
    """16 x ld.shared.v2.b32 at a + 256 k (one W_UV latent row each), back to back. Returns 32 words."""
    code = " ".join(f"ld.shared.v2.b32 {{${2 * k},${2 * k + 1}}}, [$32+{256 * k}];" for k in range(16))
    return code, ",".join(["=r"] * 32 + ["r", "~{memory}"]), (Uint32(a),), (Uint32,) * 32


@asm()
def ld_wg32(ptr):
    """32 x ld.global.nc.v2.b32 at ptr + 256 k (W_UV rows of 128 BF16 columns), into registers. 64 words."""
    code = " ".join(f"ld.global.nc.v2.b32 {{${2 * k},${2 * k + 1}}}, [$64+{256 * k}];" for k in range(32))
    return code, ",".join(["=r"] * 64 + ["l", "~{memory}"]), (Int64(ptr),), (Uint32,) * 64


@asm(Float32, pure=True)
def bf16_half(w, sh):
    return "{ .reg .b32 t; shr.b32 t, $1, $2; shl.b32 $0, t, 16; }", "=f,r,r", (Uint32(w), Uint32(sh))


@asm()
def st_async_v4(addr, a, b, c, d, bar):
    return ("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [$0], {$1,$2,$3,$4}, [$5];",
            "r,f,f,f,f,r,~{memory}", (Uint32(addr), Float32(a), Float32(b), Float32(c), Float32(d), Uint32(bar)))


@asm()
def st_global_v4f(ptr, a, b, c, d):
    return ("st.global.v4.f32 [$0], {$1,$2,$3,$4};", "l,f,f,f,f,~{memory}",
            (Int64(ptr), Float32(a), Float32(b), Float32(c), Float32(d)))


@asm()
def done_inc(ptr):
    return "fence.acq_rel.gpu; red.relaxed.gpu.global.add.u32 [$0], 1;", "l,~{memory}", (Int64(ptr),)


@asm(Int32)
def ld_acq_s32(ptr):
    return "ld.acquire.gpu.global.s32 $0, [$1];", "=r,l,~{memory}", (Int64(ptr),)


@asm()
def st_dsmem_u32(addr, w):
    return "st.shared::cluster.b32 [$0], $1;", "r,r,~{memory}", (Uint32(addr), Uint32(w))


@asm(Float32, pure=True)
def sigmoid_base(g):
    """sigmoid(g) exactly as the served core (sparse_dcp_tp16.cu sigmoid_base) and the default kernels compute it."""
    code = ("{ .reg .b32 t, e, d, rc, err, nerr, bits; .reg .pred regular; "
            "mul.rn.f32 t, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 e, t; add.rn.f32 d, e, 0f3F800000; "
            "mov.b32 bits, d; add.u32 bits, bits, 0x01800000; and.b32 bits, bits, 0x7f800000; "
            "setp.gt.u32 regular, bits, 0x01ffffff; rcp.approx.ftz.f32 rc, d; fma.rn.f32 err, d, rc, 0fbf800000; "
            "neg.f32 nerr, err; fma.rn.f32 $0, rc, nerr, rc; @!regular div.rn.f32 $0, 0f3f800000, d; }")
    return code, "=f,f", (Float32(g),)


@asm(Float32, pure=True)
def fma_rn(a, b, c):
    return "fma.rn.f32 $0, $1, $2, $3;", "=f,f,f,f", (Float32(a), Float32(b), Float32(c))


@asm()
def ld_global_v2u(ptr):
    return "ld.global.nc.v2.b32 {$0,$1}, [$2];", "=r,=r,l", (Int64(ptr),), (Uint32, Uint32)


@asm()
def st_global_v2u(ptr, a, b):
    return "st.global.v2.b32 [$0], {$1,$2};", "l,r,r,~{memory}", (Int64(ptr), Uint32(a), Uint32(b))


QRS = int(os.environ.get("HC5_QRS", "0")) or 6 * ROW  # q row stride, bytes (served mailbox: 128 x 576)
GATE = [os.environ.get("HC5_GATE", "1") == "1"]  # served epilogue: out = BF16(sigmoid(gate) x BF16(h)), BF16 [R][H x 128]
PROJ = [0]  # projected rows BF16 [R][PITCH] (gate columns at GATE_COL + 128 h)
PITCH, GATE_COL = 3040, 2112


# SMEM (bytes)
OFF_KV = 0  # 4 x [128 x 128 B] SW128 + [128 x 64 B] SW64
OFF_QN = 73728
OFF_QR = OFF_QN + 4 * NPAD * 128
OFF_P = OFF_QR + NPAD * 64
OFF_OP = OFF_P + 2048  # [16 src][32 lat][8] f32 pushed O^T (unnormalized)
OFF_W = OFF_OP + 16 * 32 * 8 * 4  # [H][32 lat][128] bf16 W_UV slice (<= 48 KB)
W_SZ = 0 if os.environ.get('HC3_WREG', '0') == '1' else 48 * 1024  # GB300: WREG drops the SMEM slice (<= 113 KB -> 2 CTAs/SM fit, 14 clusters of 16)
OFF_OM = OFF_W + W_SZ  # [8][32] f32 merged O (BF16-rounded values)
OFF_RED = OFF_OM + 8 * 32 * 4  # [4][16] f32 maxima
OFF_RED2 = OFF_RED + 384  # [6][16] f32 sums
OFF_ST = OFF_RED2 + 384  # m[16], l[16]
OFF_STR = OFF_ST + 128  # [16 src][2][8] f32 pushed stats (m, l)
OFF_BAR = OFF_STR + 16 * 2 * 8 * 4  # 8 mbarriers: 0-4 atoms, 5 QK, 6 PV
OFF_TMEM = OFF_BAR + 64
OFF_HS = OFF_TMEM + 16  # [16 src][8H <= 48] f32 received partial h (ordered sum)
SMEM = (OFF_HS + 16 * 48 * 4 + 1023) // 1024 * 1024
SUB = os.environ.get("HC5_SUB", "1") == "1"  # 32-key softmax sub-blocks (one per warp = one MMA K step): P quantized at
# each sub-block's max and the 4 sub-accumulators merged in FP32 in split order, as the served DCP core's 4 splits per rank
C_S, C_O = 0, (0 if SUB else 16)  # SUB: O sub-accumulator (j, b) at columns 16 (4 j + b); S (cols 0-15) is dead by then
TMEM_COLS = 256 if SUB else 128


class HCore1:
    def __init__(self, heads: int, rows: int, arm: int, stamps: bool, vred: int = 1, batch: bool = True):
        self.batch = batch
        self.wreg, self.mstat, self.tpush = (os.environ.get(k, d) == "1" for k, d in
                                             (("HC3_WREG", "0"), ("HC3_MSTAT", "1"), ("HC3_TPUSH", "1")))
        self.ord = os.environ.get("HC4_ORD", "1") == "1"
        self.done = os.environ.get("HC4_DONE", "0") == "1"
        self.gate = GATE[0]
        # DSA-5: where the PDL dependents are released: pro = prologue (default), post = after the first cluster
        # barrier, end = never (dependents launch at grid completion)
        self.trig = os.environ.get("HC6_TRIG", "pro")
        assert self.trig in ("pro", "post", "end")
        # DSA-6 (real data): q rows loaded after griddepcontrol.wait (issued beside the gather; the predecessor
        # chain guarantees the query), and selected rows >= nkv read as empty (a pool bound guard). 0 = off.
        self.qpost = os.environ.get("HC7_QPOST", "0") == "1"

        assert heads in (1, 2, 3, 4, 6)  # fused merge + W_UV needs one warp per head
        self.vred = vred
        self.nth = 192 if heads > 4 else 128
        self.h, self.rows, self.arm, self.stamps = heads, rows, arm, stamps
        self.nl = 4 if heads <= 4 else 8

    @cute.jit
    def __call__(self, q8: Int64, sel: Int64, cnt: Int64, kv: Int64, nkv: Int32, wuv: Int64, out32: Int64,
                 par: Int32, stamp: Int64, s2scale: Float32, vs448: Float32, proj: Int64, stream: cuda.CUstream):
        u8 = cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8
        l2 = cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B
        sw = cuda.CUtensorMapSwizzle
        kvm = tensormap.encode_map(kv, u8, (ROW, nkv), (ROW,), (128, 1), sw.CU_TENSOR_MAP_SWIZZLE_128B, l2)
        kvr = tensormap.encode_map(kv, u8, (ROW, nkv), (ROW,), (64, 1), sw.CU_TENSOR_MAP_SWIZZLE_64B, l2)
        self.kernel(kvm, kvr, kv, q8, sel, cnt, wuv, out32, par, stamp, s2scale, vs448, proj, nkv).launch(
            grid=(NT, self.rows, 1), block=(self.nth, 1, 1), cluster=(NT, 1, 1), smem=SMEM, stream=stream,
            use_pdl=True)

    @cute.kernel
    def kernel(self, kvm: tensormap.GridMap, kvr: tensormap.GridMap, kv: Int64, q8: Int64, sel: Int64, cnt: Int64,
               wuv: Int64, out32: Int64, par: Int32, stamp: Int64, s2scale: Float32, vs448: Float32, proj: Int64,
               nkv: Int32):
        H: cutlass.Constexpr = self.h
        NL: cutlass.Constexpr = self.nl
        ARM: cutlass.Constexpr = self.arm
        ST: cutlass.Constexpr = self.stamps
        R: cutlass.Constexpr = self.rows
        VRED: cutlass.Constexpr = self.vred
        BATCH: cutlass.Constexpr = self.batch
        WREG: cutlass.Constexpr = self.wreg
        MSTAT: cutlass.Constexpr = self.mstat
        TPUSH: cutlass.Constexpr = self.tpush
        ORD: cutlass.Constexpr = self.ord
        DONE: cutlass.Constexpr = self.done
        GT: cutlass.Constexpr = self.gate
        TRIG: cutlass.Constexpr = self.trig
        QPOST: cutlass.Constexpr = self.qpost
        SB: cutlass.Constexpr = SUB
        CPO: cutlass.Constexpr = 8 * H  # output columns owned per CTA (H x 128 / 16)
        NTH: cutlass.Constexpr = self.nth
        NW: cutlass.Constexpr = (H + 1) // 2  # packed BF16 words per pushed O^T row
        tid, _, _ = cute.arch.thread_idx()
        _, t, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        lane = tid % 32
        s = cluster_rank()
        smem = cutlass.memory.SmemAllocator()
        raw = smem.allocate_array(Uint8, SMEM, byte_alignment=1024)
        base = Uint32(raw.toint())
        tm_kv = tensormap.map_address(kvm)
        tm_kr = tensormap.map_address(kvr)
        sp = stamp + Int64((t * NT + Int32(s)) * NSTAMP * 8)
        if cutlass.const_expr(ST):
            if tid == 0:
                stamp_gt(sp)
                stamp_clk(sp + Int64(16))
        # ---- prologue
        if tid == 0:
            for i in cutlass.range_constexpr(8 if ORD else 7):
                mbar_init(base + Uint32(OFF_BAR + 8 * i), Uint32(1))
            fence_mbar_init()
            if cutlass.const_expr(ORD):
                # receive barrier: one local arrival + 16 sources x CPO x 4 B of st.async bytes
                mbar_arrive_tx(base + Uint32(OFF_BAR + 56), Uint32(16 * CPO * 4))
        if warp == 0:
            tmem_alloc(base + Uint32(OFF_TMEM), Uint32(TMEM_COLS))
        if tid == 32:
            tensormap.prefetch_map(tm_kv)
            tensormap.prefetch_map(tm_kr)
        if cutlass.const_expr(not QPOST):
            for k in cutlass.range_constexpr((NPAD * 36 + NTH - 1) // NTH):
                c = tid + k * NTH
                if c < NPAD * 36:
                    h = c // 36
                    ch = c % 36
                    w0 = Uint32(0)
                    w1 = Uint32(0)
                    w2 = Uint32(0)
                    w3 = Uint32(0)
                    if h < H:
                        v = ld_global_v4(q8 + Int64(t * QRS + h * ROW + ch * 16))
                        w0 = v[0]
                        w1 = v[1]
                        w2 = v[2]
                        w3 = v[3]
                    dst = base + Uint32(OFF_QR) + Uint32(h * 64) + ((Uint32(ch % 4) ^ Uint32((h >> 1) % 4)) << Uint32(4))
                    if ch < 32:
                        dst = (base + Uint32(OFF_QN) + Uint32((ch // 8) * NPAD * 128) + Uint32(h * 128)
                               + ((Uint32(ch % 8) ^ Uint32(h % 8)) << Uint32(4)))
                    st_shared_v4(dst, w0, w1, w2, w3)
        # W_UV slice: WREG = registers (warp = head, lane = 4 columns, 32 latents = 64 words), else SMEM by cp.async
        hw = warp
        if warp >= H:
            hw = Int32(H - 1)
        wr = [Uint32(0)] * 64
        if cutlass.const_expr(WREG):
            wr = ld_wg32(wuv + Int64(((hw * 512 + Int32(s) * 32) * 128 + 4 * lane) * 2))
        for k in cutlass.range_constexpr(0 if WREG else H * 512 // NTH):
            c = tid + k * NTH
            hh = c // 512
            cc = c % 512
            cp16(base + Uint32(OFF_W) + Uint32(c * 16),
                 wuv + Int64((hh * 512 + Int32(s) * 32) * 256) + Int64(cc * 16))
        cp_commit()
        if cutlass.const_expr(TRIG == "pro"):
            griddep_launch()
        bar_sync()
        cluster_arrive_relaxed()
        tc_fence_after()
        taddr = ld_shared_u32(base + Uint32(OFF_TMEM))
        griddep_wait()
        if cutlass.const_expr(ST):
            if tid == 0:
                stamp_clk(sp + Int64(24))
        n = ld_global_s32(cnt + Int64(t * 4))
        key = Int32(s) * 128 + tid
        slot = ld_global_s32_pred(sel + Int64((t * TOPK + key) * 4), Int32(key < n) & Int32(tid < 128))
        if cutlass.const_expr(QPOST):
            if slot >= nkv:
                slot = Int32(-1)
        # gather: G1 = latent atoms 0-1, G2 = atoms 2-3 (row pairs: lane // 16 = row of the pair, lane % 16 = chunk),
        # G3 = RoPE (8 rows per instruction: lane // 4 = row, lane % 4 = chunk). Invalid rows (slot < 0) zero-fill.
        if cutlass.const_expr(ARM >= 1):
            for g in cutlass.range_constexpr(2):
                if warp < 4:
                    for p2 in cutlass.range_constexpr(16):
                        sl = shfl_idx(slot, Int32(2 * p2) + lane // 16)
                        r = warp * 32 + 2 * p2 + lane // 16
                        ch = g * 16 + lane % 16
                        dst = (base + Uint32(OFF_KV) + Uint32((ch // 8) * 16384) + Uint32(r * 128)
                               + ((Uint32(ch % 8) ^ Uint32(r % 8)) << Uint32(4)))
                        src = kv + Int64(sl) * Int64(ROW) + Int64(ch * 16)
                        nb = Uint32(16)
                        if sl < 0:
                            src = kv
                            nb = Uint32(0)
                        cp16z(dst, src, nb)
                cp_commit()
            if warp < 4:
                for p4 in cutlass.range_constexpr(4):
                    sl = shfl_idx(slot, Int32(8 * p4) + lane // 4)
                    r = warp * 32 + 8 * p4 + lane // 4
                    c4 = lane % 4
                    dst = (base + Uint32(OFF_KV + 4 * 16384) + Uint32(r * 64)
                           + ((Uint32(c4) ^ Uint32((r >> 1) % 4)) << Uint32(4)))
                    src = kv + Int64(sl) * Int64(ROW) + Int64(512 + c4 * 16)
                    nb = Uint32(16)
                    if sl < 0:
                        src = kv
                        nb = Uint32(0)
                    cp16z(dst, src, nb)
            cp_commit()
        if cutlass.const_expr(QPOST):
            for k in cutlass.range_constexpr((NPAD * 36 + NTH - 1) // NTH):
                c = tid + k * NTH
                if c < NPAD * 36:
                    h = c // 36
                    ch = c % 36
                    w0 = Uint32(0)
                    w1 = Uint32(0)
                    w2 = Uint32(0)
                    w3 = Uint32(0)
                    if h < H:
                        v = ld_global_v4(q8 + Int64(t * QRS + h * ROW + ch * 16))
                        w0 = v[0]
                        w1 = v[1]
                        w2 = v[2]
                        w3 = v[3]
                    dst = base + Uint32(OFF_QR) + Uint32(h * 64) + ((Uint32(ch % 4) ^ Uint32((h >> 1) % 4)) << Uint32(4))
                    if ch < 32:
                        dst = (base + Uint32(OFF_QN) + Uint32((ch // 8) * NPAD * 128) + Uint32(h * 128)
                               + ((Uint32(ch % 8) ^ Uint32(h % 8)) << Uint32(4)))
                    st_shared_v4(dst, w0, w1, w2, w3)
        lane_addr = taddr + (Uint32((warp % 4) * 32) << Uint32(16))
        if cutlass.const_expr(ARM == 2):
            # ---- QK per landed group: atoms 0-1 after G1, atoms 2-3 after G2, RoPE after G3, one commit
            for g in cutlass.range_constexpr(2):
                cp_wait_n(2 - g)
                fence_async_smem()
                bar_sync()
                if warp == 0:
                    tc_fence_after()
                    for a in cutlass.range_constexpr(2 * g, 2 * g + 2):
                        ad = Uint64(SDESC_SW128) | (Uint64((base + Uint32(OFF_KV + a * 16384)) >> Uint32(4)) & Uint64(DM))
                        bd = Uint64(SDESC_SW128) | (Uint64((base + Uint32(OFF_QN + a * NPAD * 128)) >> Uint32(4)) & Uint64(DM))
                        for kk in cutlass.range_constexpr(128 // MMA_K):
                            mma_e(taddr + Uint32(C_S), ad + Uint64(kk * (MMA_K // 16)), bd + Uint64(kk * (MMA_K // 16)),
                                  Uint32(IDESC_QK), Uint32(1 if (a + kk) > 0 else 0))
            cp_wait_all()
            fence_async_smem()
            bar_sync()
            if cutlass.const_expr(ST):
                if tid == 0:
                    stamp_clk(sp + Int64(32))
            if warp == 0:
                tc_fence_after()
                ad = Uint64(SDESC_SW64) | (Uint64((base + Uint32(OFF_KV + 4 * 16384)) >> Uint32(4)) & Uint64(DM))
                bd = Uint64(SDESC_SW64) | (Uint64((base + Uint32(OFF_QR)) >> Uint32(4)) & Uint64(DM))
                for kk in cutlass.range_constexpr(64 // MMA_K):
                    mma_e(taddr + Uint32(C_S), ad + Uint64(kk * (MMA_K // 16)), bd + Uint64(kk * (MMA_K // 16)),
                          Uint32(IDESC_QK), Uint32(1))
                commit_e(base + Uint32(OFF_BAR + 40))
            mbar_wait(base + Uint32(OFF_BAR + 40), Uint32(0))
            tc_fence_after()
            if cutlass.const_expr(ST):
                if tid == 0:
                    stamp_clk(sp + Int64(40))
            sv = []  # python list of registers (no rmem tensor: v3c)
            a4 = tmem_ld(lane_addr + Uint32(C_S), NL)
            for k in cutlass.range_constexpr(NL):
                x = a4[k] * s2scale
                if slot < 0:
                    x = Float32(-math.inf)
                sv.append(x)
            mxs = []
            for k in cutlass.range_constexpr(H):
                mx = redux_max_f32(sv[k])
                mxs.append(mx)
                if lane == 0:
                    st_shared_f32(base + Uint32(OFF_RED + (warp * 16 + k) * 4), mx)
            ev = [Float32(0.0)] * NL
            if cutlass.const_expr(SB):
                # the warp's 32 keys are one softmax sub-block: P at the sub-block max (no CTA-wide max round)
                for k in cutlass.range_constexpr(H):
                    b0 = mxs[k]
                    if b0 == Float32(-math.inf):
                        b0 = Float32(0.0)
                    ev[k] = ex2(sv[k] - b0)
            if cutlass.const_expr(not SB):
                bar_sync()
                for k in cutlass.range_constexpr(H):
                    m = ld_shared_f32(base + Uint32(OFF_RED + k * 4))
                    for w in cutlass.range_constexpr(1, 4):
                        m = fmax(m, ld_shared_f32(base + Uint32(OFF_RED + (w * 16 + k) * 4)))
                    b0 = m
                    if m == Float32(-math.inf):
                        b0 = Float32(0.0)
                    ev[k] = ex2(sv[k] - b0)
                    if tid == 0:
                        st_shared_f32(base + Uint32(OFF_ST + k * 4), m)
            words = [Uint32(0), Uint32(0), Uint32(0), Uint32(0)]
            for i in cutlass.range_constexpr((H + 1) // 2):
                lo2 = ev[2 * i] * Float32(448.0)
                hi2 = Float32(0.0)
                if cutlass.const_expr(2 * i + 1 < H):
                    hi2 = ev[2 * i + 1] * Float32(448.0)
                pw = cvt_e4m3x2(lo2, hi2)
                if cutlass.const_expr(i % 2 == 0):
                    words[i // 2] = pw
                else:
                    words[i // 2] = words[i // 2] | (pw << Uint32(16))
            if tid < 128:
                st_shared_v4(base + Uint32(OFF_P) + Uint32((tid // 8) * 128 + (tid % 8) * 16),
                             words[0], words[1], words[2], words[3])
            for k in cutlass.range_constexpr(H):
                x = ev[k]
                for sh in cutlass.range_constexpr(5):
                    x = x + shfl_bfly(x, Int32(16 >> sh))
                if lane == 0:
                    st_shared_f32(base + Uint32(OFF_RED2 + (warp * 16 + k) * 4), x)
            fence_async_smem()
            tc_fence_before()
            bar_sync()
            if cutlass.const_expr(ST):
                if tid == 0:
                    stamp_clk(sp + Int64(48))
            if warp == 0:
                tc_fence_after()
                bd0 = Uint64(P_DESC) | (Uint64((base + Uint32(OFF_P)) >> Uint32(4)) & Uint64(DM))
                for b in cutlass.range_constexpr(4):
                    ad0 = Uint64(SDESC_SW128) | (Uint64((base + Uint32(OFF_KV + b * 16384)) >> Uint32(4)) & Uint64(DM))
                    for kk in cutlass.range_constexpr(128 // MMA_K):
                        if cutlass.const_expr(SB):
                            mma_e(taddr + Uint32(C_O + 16 * (4 * kk + b)), ad0 + Uint64(kk * MMA_K * 8),
                                  bd0 + Uint64(kk * MMA_K), Uint32(IDESC_PV), Uint32(0))
                        else:
                            mma_e(taddr + Uint32(C_O + 16 * b), ad0 + Uint64(kk * MMA_K * 8), bd0 + Uint64(kk * MMA_K),
                                  Uint32(IDESC_PV), Uint32(1 if kk > 0 else 0))
                commit_e(base + Uint32(OFF_BAR + 48))
            if tid < H:
                if cutlass.const_expr(SB):
                    # tile statistics from the 4 sub-blocks: M = max m_j, w_j = 2^(m_j - M), L = sum w_j l_j (split order)
                    mj = [ld_shared_f32(base + Uint32(OFF_RED + (j * 16 + tid) * 4)) for j in range(4)]
                    lj = [ld_shared_f32(base + Uint32(OFF_RED2 + (j * 16 + tid) * 4)) for j in range(4)]
                    mm4 = fmax(fmax(mj[0], mj[1]), fmax(mj[2], mj[3]))
                    lsum = Float32(0.0)
                    for j in cutlass.range_constexpr(4):
                        wj = Float32(0.0)
                        if mj[j] != Float32(-math.inf):
                            wj = ex2(mj[j] - mm4)
                        lsum = fma_rn(lj[j], wj, lsum)
                        st_shared_f32(base + Uint32(OFF_RED + (j * 16 + tid) * 4), wj)
                    st_shared_f32(base + Uint32(OFF_ST + tid * 4), mm4)
                    st_shared_f32(base + Uint32(OFF_ST + 64 + tid * 4), lsum)
                else:
                    l = ld_shared_f32(base + Uint32(OFF_RED2 + tid * 4))
                    for w in cutlass.range_constexpr(1, 4):
                        l = l + ld_shared_f32(base + Uint32(OFF_RED2 + (w * 16 + tid) * 4))
                    st_shared_f32(base + Uint32(OFF_ST + 64 + tid * 4), l)
            mbar_wait(base + Uint32(OFF_BAR + 48), Uint32(0))
            tc_fence_after()
            bar_sync()
            if cutlass.const_expr(ST):
                if tid == 0:
                    stamp_clk(sp + Int64(56))
        else:
            cp_wait_all()  # W_UV slice + KV tile (no-math arms)
            fence_async_smem()
            bar_sync()
            if cutlass.const_expr(ST):
                if tid == 0:
                    stamp_clk(sp + Int64(32))
            if tid < H:
                st_shared_f32(base + Uint32(OFF_ST + tid * 4), Float32(0.0))
                st_shared_f32(base + Uint32(OFF_ST + 64 + tid * 4), Float32(1.0))
            bar_sync()
        # ---- push: O^T (thread = latent 128 b + 32 warp + lane; owner CTA 4 b + warp), stats to all 16
        cluster_wait()
        if cutlass.const_expr(TRIG == "post"):
            griddep_launch()  # DSA-5: release the dependents only after the whole cluster has met (placement done)
        if warp < 4:
            oall = [Float32(0.0)] * (4 * NL)
            if cutlass.const_expr(ARM == 2):
                if cutlass.const_expr(SB):
                    # O = sum_j w_j O_j from +0 in sub-block order (FP32), then x vs448
                    accs = [Float32(0.0)] * (4 * NL)
                    for j in cutlass.range_constexpr(4):
                        wj = [ld_shared_f32(base + Uint32(OFF_RED + (j * 16 + k) * 4)) for k in range(H)]
                        o16 = tmem_ld4(lane_addr + Uint32(16 * (4 * j)), lane_addr + Uint32(16 * (4 * j + 1)),
                                       lane_addr + Uint32(16 * (4 * j + 2)), lane_addr + Uint32(16 * (4 * j + 3)), NL)
                        accs = [fma_rn(wj[i % NL], o16[i], accs[i]) if (i % NL) < H else accs[i] for i in range(4 * NL)]
                    oall = [accs[k] * vs448 for k in range(4 * NL)]
                else:
                    o16 = tmem_ld4(lane_addr + Uint32(C_O), lane_addr + Uint32(C_O + 16), lane_addr + Uint32(C_O + 32),
                                   lane_addr + Uint32(C_O + 48), NL)
                    oall = [o16[k] * vs448 for k in range(4 * NL)]
            for b in cutlass.range_constexpr(4):
                ov = [oall[b * NL + k] for k in range(NL)]
                wv = [pack_bf16x2(ov[2 * q], ov[2 * q + 1] if 2 * q + 1 < H else Float32(0.0)) for q in range(NW)]
                if cutlass.const_expr(TPUSH):
                    # receive layout [src][NW words][32 lat]: warp-contiguous 128-B stores, conflict-free merge loads
                    for qw in cutlass.range_constexpr(NW):
                        st_dsmem_u32(mapa(base + Uint32(OFF_OP) + Uint32(Int32(s) * 512 + qw * 128 + lane * 4),
                                          Uint32(4 * b + warp)), wv[qw])
                if cutlass.const_expr(not TPUSH):
                    dst = mapa(base + Uint32(OFF_OP) + Uint32((Int32(s) * 32 + lane) * 16), Uint32(4 * b + warp))
                    if cutlass.const_expr(NW <= 2):
                        st_dsmem_v2u(dst, wv[0], wv[1] if NW > 1 else Uint32(0))
                    else:
                        st_dsmem_v4u(dst, wv[0], wv[1], wv[2], wv[3] if NW > 3 else Uint32(0))
        if tid < NT:
            msrc = base + Uint32(OFF_ST)
            dst = mapa(base + Uint32(OFF_STR) + Uint32(Int32(s) * 64), Uint32(tid))
            for j in cutlass.range_constexpr(NL // 4):
                mv = ld_shared_v4u(msrc + Uint32(16 * j))
                lv = ld_shared_v4u(msrc + Uint32(64 + 16 * j))
                st_dsmem_v4(dst + Uint32(16 * j), cvt_f(mv[0]),
                            cvt_f(mv[1]), cvt_f(mv[2]), cvt_f(mv[3]))
                st_dsmem_v4(dst + Uint32(32 + 16 * j), cvt_f(lv[0]), cvt_f(lv[1]), cvt_f(lv[2]), cvt_f(lv[3]))
        tc_fence_before()
        cluster_arrive()
        cluster_wait()
        if cutlass.const_expr(ST):
            if tid == 0:
                stamp_clk(sp + Int64(64))
        # ---- fused merge + W_UV (local): warp = head hk, lane = latent 32 s + lane; merged O rounded to BF16 (as
        # served), broadcast by shfl; lane = output columns [4 lane, +4) of head hk; FP32 atomic sum into h.
        obase = out32 + Int64((par * R + t) * H * 128 * 4)
        if warp < H:
            hk = warp
            i = lane
            if cutlass.const_expr(MSTAT):
                # stats once per source: lanes r16 = lane % 16 hold source r16; max / sum by xor-butterfly within 16
                r16 = lane % 16
                m_r = ld_shared_f32(base + Uint32(OFF_STR) + Uint32(r16 * 64 + hk * 4))
                l_r = ld_shared_f32(base + Uint32(OFF_STR + 32) + Uint32(r16 * 64 + hk * 4))
                if cutlass.const_expr(TPUSH):
                    orr = [bf16_half(ld_shared_u32(base + Uint32(OFF_OP + r * 512) + Uint32((hk // 2) * 128 + i * 4)),
                                     Uint32((hk % 2) * 16)) for r in range(NT)]
                else:
                    orr = [ld_shared_bf16(base + Uint32(OFF_OP + r * 512) + Uint32(i * 16 + hk * 2)) for r in range(NT)]
                mm = m_r
                for sh in cutlass.range_constexpr(4):
                    mm = fmax(mm, shfl_bfly(mm, Int32(8 >> sh)))
                w_r = Float32(0.0)
                if m_r != Float32(-math.inf):
                    w_r = ex2(m_r - mm)
                L = l_r * w_r
                for sh in cutlass.range_constexpr(4):
                    L = L + shfl_bfly(L, Int32(8 >> sh))
                acc = Float32(0.0)
                for r in cutlass.range_constexpr(NT):
                    acc = acc + orr[r] * shfl_idx_f(w_r, Int32(r))
            else:
                v48 = ld_merge16(base + Uint32(OFF_STR) + Uint32(hk * 4), base + Uint32(OFF_OP) + Uint32(i * 16 + hk * 2))
                mr = [v48[r] for r in range(NT)]
                lr = [v48[16 + r] for r in range(NT)]
                orr = [v48[32 + r] for r in range(NT)]
                mm = mr[0]
                for r in cutlass.range_constexpr(1, NT):
                    mm = fmax(mm, mr[r])
                L = Float32(0.0)
                acc = Float32(0.0)
                for r in cutlass.range_constexpr(NT):
                    wgt = Float32(0.0)
                    if mr[r] != Float32(-math.inf):
                        wgt = ex2(mr[r] - mm)
                    L = L + lr[r] * wgt
                    acc = acc + orr[r] * wgt
            o = Float32(0.0)
            if L > Float32(0.0):
                o = acc / L
            ob = bf16_round(o)
            if cutlass.const_expr(ST):
                if tid == 0:
                    stamp_clk(sp + Int64(72))
            c0 = Float32(0.0)
            c1 = Float32(0.0)
            c2 = Float32(0.0)
            c3 = Float32(0.0)
            if cutlass.const_expr(ARM == 2 and WREG):
                for ii in cutlass.range_constexpr(32):
                    oi = shfl_idx_f(ob, Int32(ii))
                    w01 = bf16x2_f32(wr[2 * ii])
                    w23 = bf16x2_f32(wr[2 * ii + 1])
                    c0 = c0 + oi * w01[0]
                    c1 = c1 + oi * w01[1]
                    c2 = c2 + oi * w23[0]
                    c3 = c3 + oi * w23[1]
            if cutlass.const_expr(ARM == 2 and BATCH and not WREG):
                for half in cutlass.range_constexpr(2):
                    w32 = ld_w16(base + Uint32(OFF_W) + Uint32(((hk * 32 + 16 * half) * 128) * 2) + Uint32(lane * 8))
                    for k in cutlass.range_constexpr(16):
                        oi = shfl_idx_f(ob, Int32(16 * half + k))
                        w01 = bf16x2_f32(w32[2 * k])
                        w23 = bf16x2_f32(w32[2 * k + 1])
                        c0 = c0 + oi * w01[0]
                        c1 = c1 + oi * w01[1]
                        c2 = c2 + oi * w23[0]
                        c3 = c3 + oi * w23[1]
            if cutlass.const_expr(ARM == 2 and not BATCH and not WREG):
                for ii in cutlass.range_constexpr(32):
                    oi = shfl_idx_f(ob, Int32(ii))
                    wv = ld_shared_v2u(base + Uint32(OFF_W) + Uint32(((hk * 32 + ii) * 128) * 2) + Uint32(lane * 8))
                    w01 = bf16x2_f32(wv[0])
                    w23 = bf16x2_f32(wv[1])
                    c0 = c0 + oi * w01[0]
                    c1 = c1 + oi * w01[1]
                    c2 = c2 + oi * w23[0]
                    c3 = c3 + oi * w23[1]
            optr = obase + Int64((hk * 128 + 4 * lane) * 4)
            if cutlass.const_expr(ORD):
                col = hk * 128 + 4 * lane
                own = col // CPO
                dsta = mapa(base + Uint32(OFF_HS) + Uint32((Int32(s) * CPO + col - own * CPO) * 4), Uint32(own))
                bara = mapa(base + Uint32(OFF_BAR + 56), Uint32(own))
                st_async_v4(dsta, c0, c1, c2, c3, bara)
            if cutlass.const_expr(not ORD and VRED > 0):
                red_add_v4(optr, c0, c1, c2, c3, VRED)
            if cutlass.const_expr(not ORD and VRED == 0):
                red_add_f32(optr, c0)
                red_add_f32(optr + Int64(4), c1)
                red_add_f32(optr + Int64(8), c2)
                red_add_f32(optr + Int64(12), c3)
        if cutlass.const_expr(ORD):
            # owner: wait for the 16 sources' partial columns, sum in fixed order src 0..15, plain store
            if tid < CPO // 4:
                gw = (Uint32(0), Uint32(0))
                if cutlass.const_expr(GT):
                    gw = ld_global_v2u(proj + Int64((t * PITCH + GATE_COL + Int32(s) * CPO + 4 * tid) * 2))
                mbar_wait(base + Uint32(OFF_BAR + 56), Uint32(0))
                pv = [ld_shared_v4u(base + Uint32(OFF_HS) + Uint32((r * CPO + 4 * tid) * 4)) for r in range(NT)]
                a0 = cvt_f(pv[0][0])
                a1 = cvt_f(pv[0][1])
                a2 = cvt_f(pv[0][2])
                a3 = cvt_f(pv[0][3])
                for r in cutlass.range_constexpr(1, NT):
                    a0 = a0 + cvt_f(pv[r][0])
                    a1 = a1 + cvt_f(pv[r][1])
                    a2 = a2 + cvt_f(pv[r][2])
                    a3 = a3 + cvt_f(pv[r][3])
                if cutlass.const_expr(GT):
                    # served epilogue (sparse_dcp_tp16.cu mma_gate): o = sigmoid(gate) x BF16(h), stored as BF16
                    g01 = bf16x2_f32(gw[0])
                    g23 = bf16x2_f32(gw[1])
                    o0 = sigmoid_base(g01[0]) * bf16_round(a0)
                    o1 = sigmoid_base(g01[1]) * bf16_round(a1)
                    o2 = sigmoid_base(g23[0]) * bf16_round(a2)
                    o3 = sigmoid_base(g23[1]) * bf16_round(a3)
                    ob2 = out32 + Int64(((par * R + t) * H * 128 + Int32(s) * CPO + 4 * tid) * 2)
                    st_global_v2u(ob2, pack_bf16x2(o0, o1), pack_bf16x2(o2, o3))
                if cutlass.const_expr(not GT):
                    st_global_v4f(obase + Int64((Int32(s) * CPO + 4 * tid) * 4), a0, a1, a2, a3)
        if cutlass.const_expr(not ORD):
            # zero this row's slice of the other parity buffer (next call's target)
            zb = out32 + Int64(((1 - par) * R + t) * H * 128 * 4)
            if tid < H * 8:
                st_global_f32(zb + Int64((Int32(s) * H * 8 + tid) * 4), Float32(0.0))
        if cutlass.const_expr(DONE):
            # persistent-form completion flag: done[row] += 1 per CTA after its output writes (release via fence)
            bar_sync()
            if tid == 0:
                done_inc(out32 + Int64(2 * R * H * 128 * 4) + Int64(t * 4))
        if cutlass.const_expr(ST):
            if tid == 0:
                stamp_clk(sp + Int64(80))
        tc_fence_after()
        if warp == 0:
            tmem_free(taddr, Uint32(TMEM_COLS))
        if cutlass.const_expr(ST):
            if tid == 0:
                stamp_clk(sp + Int64(88))
                stamp_gt(sp + Int64(8))


@asm(Float32, pure=True)
def cvt_f(u):
    return "mov.b32 $0, $1;", "=f,r", (Uint32(u),)


_CACHE = {}


class Consumer:
    """PDL successor stand-in: CTA r polls done[r] >= target (acquire), then stamps %globaltimer."""

    @cute.jit
    def __call__(self, done: Int64, target: Int32, cst: Int64, rows: cutlass.Constexpr, stream: cuda.CUstream):
        self.kernel(done, target, cst).launch(grid=(rows, 1, 1), block=(32, 1, 1), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, done: Int64, target: Int32, cst: Int64):
        tid, _, _ = cute.arch.thread_idx()
        r, _, _ = cute.arch.block_idx()
        if tid == 0:
            v = ld_acq_s32(done + Int64(r * 4))
            while v < target:
                v = ld_acq_s32(done + Int64(r * 4))
            stamp_gt(cst + Int64(r * 8))


VRED_FORM = [None]
BATCH_LD = [os.environ.get("HC3_BATCH", "1") == "1"]


def compiled(heads, rows, arm, stamps):
    key = (heads, rows, arm, stamps)
    if key not in _CACHE:
        args = (Int64(0), Int64(0), Int64(0), Int64(0), Int32(1 << 20), Int64(0), Int64(0), Int32(0), Int64(0),
                Float32(1.0), Float32(1.0), Int64(0), cuda.CUstream(0))
        forms = [VRED_FORM[0]] if VRED_FORM[0] is not None else [1, 2, 0]
        err = None
        for f in forms:
            try:
                _CACHE[key] = cute.compile(HCore1(heads, rows, arm, stamps, f, BATCH_LD[0]), *args)
                VRED_FORM[0] = f
                print("VRED form", f, flush=True)
                break
            except Exception as e:  # noqa: BLE001
                err = e
                print("VRED form", f, "failed:", str(e)[:300], flush=True)
        if key not in _CACHE:
            raise err
    return _CACHE[key]


def run(fn, q8, sel, cnt, kv, wuv, out32, par, stamp, s2scale, vs448):
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    fn(Int64(q8.data_ptr()), Int64(sel.data_ptr()), Int64(cnt.data_ptr()), Int64(kv.data_ptr()), Int32(kv.shape[0]),
       Int64(wuv.data_ptr()), Int64(out32.data_ptr()), Int32(par), Int64(0 if stamp is None else stamp.data_ptr()),
       Float32(s2scale), Float32(vs448), Int64(PROJ[0]), stream)


def stamp_summary(st, clk_ghz):
    st = st.cpu()
    g0 = int(st[:, 0][st[:, 0] > 0].min())
    g1 = int(st[:, 1].max())
    names = ["pre", "slots", "qk", "sm", "pv", "xchg", "merge", "wuv", "end"]
    cols = list(range(2, 12))
    out = {"span_gt_us": round((g1 - g0) / 1e3, 3)}
    prev = 2
    for nm, c in zip(names, cols[1:]):
        v = st[:, c]
        p = st[:, prev]
        ok = (v > 0) & (p > 0)
        if ok.any():
            out[nm] = round(float(((v[ok] - p[ok]).double() / (1e3 * clk_ghz)).median()), 3)
            prev = c
    st0 = st[:, 0].double()
    rows_start = [(float(st0[r * NT:(r + 1) * NT].min()) - g0) / 1e3 for r in range(st.shape[0] // NT)]
    out["row_start_us"] = [round(x, 2) for x in rows_start]
    out["row_end_us"] = [round((float(st[r * NT:(r + 1) * NT, 1].max()) - g0) / 1e3, 2) for r in range(st.shape[0] // NT)]
    tot = (st[:, 11] - st[:, 2]).double() / (1e3 * clk_ghz)
    out["cta_total_med"] = round(float(tot.median()), 3)
    out["cta_total_max"] = round(float(tot.max()), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--heads", default="6,3")
    ap.add_argument("--arms", default="0,1,2")
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--patterns", default="cold,hot,overlap")
    ap.add_argument("--inner", type=int, default=24)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--realsel", default="")
    ap.add_argument("--tag", default="v4")
    ap.add_argument("--dettest", type=int, default=0)
    ap.add_argument("--consumer", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fout = open(os.path.join(a.out, "hcore4.jsonl"), "a")
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    clk = float(os.environ.get("K2_CLK_GHZ", "2.36"))

    def emit(rec):
        rec["time"] = time.strftime("%F %T")
        rec["tag"] = a.tag
        line = json.dumps(rec)
        print("REC " + line, flush=True)
        fout.write(line + "\n")
        fout.flush()

    R = a.rows
    NKV = 1 << 20
    gen = torch.Generator(device=dev).manual_seed(7)
    kvf = torch.randn(NKV, ROW, generator=gen, device=dev) * 0.5
    k_scale = float(kvf.abs().max()) / 448.0
    kv8 = (kvf / k_scale).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    del kvf
    real = None
    if a.realsel:
        real = torch.load(a.realsel, map_location="cpu")  # {"sel": [nreq, 8, 2048] global positions, "ctx": [nreq]}

    def make_sel(pattern, seed):
        g2 = torch.Generator(device=dev).manual_seed(seed)
        if pattern == "overlap":
            pool = torch.randint(0, NKV, (6000,), generator=g2, device=dev)
            sel = torch.stack([pool[torch.randperm(6000, generator=g2, device=dev)[:TOPK]] for _ in range(R)])
        elif pattern == "real":
            i = seed % real["sel"].shape[0]
            pos = real["sel"][i, :R].to(dev).long()
            off = int(torch.randint(0, NKV - int(real["ctx"][i]) - 1, (1,), generator=g2, device=dev))
            sel = pos + off  # one request's context contiguous in the pool (block order kept)
        else:
            sel = torch.randint(0, NKV, (R, TOPK), generator=g2, device=dev)
        return sel.int().contiguous()

    for H in [int(x) for x in a.heads.split(",")]:
        q = torch.randn(R, H, ROW, generator=gen, device=dev)
        q_scale = float(q.abs().max()) / 448.0
        q8 = (q / q_scale).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
        wt = (torch.randn(H * 128, 512, generator=gen, device=dev) * 0.05).to(torch.bfloat16).contiguous()
        wuv = wt.view(H, 128, 512).transpose(1, 2).contiguous()  # [H][512 lat][128 col]
        s2scale = (1.0 / math.sqrt(192)) * q_scale * k_scale * LOG2E
        vs448 = k_scale / 448.0
        cnt = torch.full((R,), TOPK, dtype=torch.int32, device=dev)
        out32 = torch.zeros(2, R, H * 128, dtype=torch.float32, device=dev)
        if a.check:
            pats = ["cold", "overlap", "short"] + (["real"] if real is not None else [])
            for pattern in pats:
                sel = make_sel("cold" if pattern == "short" else pattern, 1234 + H)
                c2 = cnt.clone()
                if pattern == "short":
                    c2 = torch.tensor([2048, 1500, 129, 128, 1, 0, 2047, 700][:R], dtype=torch.int32, device=dev)
                    sel[1, 10:20] = -1
                fn = compiled(H, R, 2, False)
                out32.zero_()
                run(fn, q8, sel, c2, kv8, wuv, out32, 0, None, s2scale, vs448)
                torch.cuda.synchronize()
                Ob, outr, O64, out64 = H0.reference(q8, sel, c2, kv8, wt, s2scale, vs448, H)
                # exact-order FP32 reference of v1's output: sum over lat of bf16(O) x W (FP32) -> compare FP32
                outf = torch.einsum("rhd,hcd->rhc", Ob.float(), wt.float().view(H, 128, 512)).reshape(R, H * 128)
                o = out32[0]
                rec = dict(bench="hcore4_check", ord=os.environ.get("HC4_ORD", "1"), H=H, rows=R, pattern=pattern,
                           out_maxabs_vs_emul_fp32=float((o - outf).abs().max()), out_absmax=float(outf.abs().max()),
                           out_bf16_bitwise_vs_emul=round(float((o.to(torch.bfloat16).view(torch.int16) ==
                                                                 outr.view(torch.int16)).float().mean()), 6),
                           out_relrms_vs_fp64=float(((o.double() - out64).norm() / out64.norm())),
                           emul_relrms_vs_fp64=float(((outf.double() - out64).norm() / out64.norm())),
                           other_parity_zero=bool((out32[1] == 0).all()), finite=bool(torch.isfinite(o).all()))
                emit(rec)
                if a.dettest:
                    ref = o.clone()
                    ndiff = 0
                    maxd = 0.0
                    for it in range(a.dettest):
                        out32.zero_()
                        run(fn, q8, sel, c2, kv8, wuv, out32, it % 2, None, s2scale, vs448)
                        torch.cuda.synchronize()
                        oi = out32[it % 2]
                        if not torch.equal(oi.view(torch.int32), ref.view(torch.int32)):
                            ndiff += 1
                            maxd = max(maxd, float((oi - ref).abs().max()))
                    # graph replays (as deployed): capture one call, replay N times
                    gs = torch.cuda.Stream()
                    gs.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(gs):
                        run(fn, q8, sel, c2, kv8, wuv, out32, 0, None, s2scale, vs448)
                    torch.cuda.current_stream().wait_stream(gs)
                    torch.cuda.synchronize()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        run(fn, q8, sel, c2, kv8, wuv, out32, 0, None, s2scale, vs448)
                    gdiff = 0
                    for it in range(a.dettest):
                        out32.zero_()
                        g.replay()
                        torch.cuda.synchronize()
                        if not torch.equal(out32[0].view(torch.int32), ref.view(torch.int32)):
                            gdiff += 1
                            maxd = max(maxd, float((out32[0] - ref).abs().max()))
                    del g
                    emit(dict(bench="hcore4_det", H=H, rows=R, pattern=pattern, ord=os.environ.get("HC4_ORD", "1"),
                              n=a.dettest, eager_runs_differing=ndiff, graph_replays_differing=gdiff,
                              max_absdiff=maxd))
        if a.consumer:
            assert os.environ.get("HC4_DONE") == "1"
            fs = compiled(H, R, 2, True)
            cfn = cute.compile(Consumer(), Int64(0), Int32(0), Int64(0), R, cuda.CUstream(0))
            ob = torch.zeros(2 * R * H * 128 + R, dtype=torch.float32, device=dev)
            o32 = ob[:2 * R * H * 128].view(2, R, H * 128)
            done = ob[2 * R * H * 128:]
            st = torch.zeros(R * NT, NSTAMP, dtype=torch.int64, device=dev)
            cst = torch.zeros(R, dtype=torch.int64, device=dev)
            for pattern in a.patterns.split(","):
                if pattern == "real" and real is None:
                    continue
                sels = [make_sel(pattern, 100 + i) for i in range(1 if pattern == "hot" else a.inner)]
                vis, spans, lag = [], [], []
                for i in range(a.consumer):
                    done.zero_()
                    st.zero_()
                    cst.zero_()
                    torch.cuda.synchronize()
                    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
                    run(fs, q8, sels[i % len(sels)], cnt, kv8, wuv, o32, i % 2, st, s2scale, vs448)
                    cfn(Int64(done.data_ptr()), Int32(NT), Int64(cst.data_ptr()), stream)
                    torch.cuda.synchronize()
                    s_ = st.cpu()
                    c_ = cst.cpu()
                    g0 = int(s_[:, 0][s_[:, 0] > 0].min())
                    pre = float(((s_[:, 3] - s_[:, 2]).double() / (1e3 * clk)).median())
                    vis.append((int(c_.max()) - g0) / 1e3 - pre)
                    spans.append((int(s_[:, 1].max()) - g0) / 1e3 - pre)
                    lag.append(max((int(c_[r]) - int(s_[r * NT:(r + 1) * NT, 1].max())) / 1e3 for r in range(R)))
                emit(dict(bench="hcore4_consumer", ord=os.environ.get("HC4_ORD", "1"), H=H, pattern=pattern,
                          n=a.consumer, visible_postwait_med=round(statistics.median(vis), 3),
                          visible_postwait_min=round(min(vis), 3), span_postwait_med=round(statistics.median(spans), 3),
                          consumer_lag_after_last_cta_end_med=round(statistics.median(lag), 3)))
        for arm in [int(x) for x in a.arms.split(",")]:
            for pattern in a.patterns.split(","):
                if pattern == "real" and real is None:
                    continue
                sels = [make_sel(pattern, 100 + i) for i in range(1 if pattern == "hot" else a.inner)]
                fn = compiled(H, R, arm, False)
                rec = dict(bench="hcore4", ord=os.environ.get("HC4_ORD", "1"), vred=VRED_FORM[0], batch=BATCH_LD[0],
                           env={k: os.environ.get(k) for k in ("HC3_WREG", "HC3_MSTAT", "HC3_TPUSH")}, H=H, rows=R, arm=arm, pattern=pattern, nsets=len(sels))
                try:
                    def call(i):
                        run(fn, q8, sels[i % len(sels)], cnt, kv8, wuv, out32, i % 2, None, s2scale, vs448)
                    g, med, mn = H0.graph_time(call, a.inner, a.reps)
                    rec["graph_us"], rec["graph_min_us"] = round(med, 3), round(mn, 3)
                    del g
                    fs = compiled(H, R, arm, True)
                    st = torch.zeros(R * NT, NSTAMP, dtype=torch.int64, device=dev)
                    sums = []
                    for i in range(9):
                        st.zero_()
                        torch.cuda.synchronize()
                        run(fs, q8, sels[(i + 3) % len(sels)], cnt, kv8, wuv, out32, i % 2, st, s2scale, vs448)
                        torch.cuda.synchronize()
                        sums.append(stamp_summary(st, clk))
                    rec["stamps"] = {k: round(statistics.median([x[k] for x in sums if k in x]), 3) for k in sums[0] if not isinstance(sums[0][k], list)}
                    rec["rows_start"] = sums[len(sums) // 2]["row_start_us"]
                    rec["rows_end"] = sums[len(sums) // 2]["row_end_us"]
                    rec["status"] = "ok"
                except Exception as e:  # noqa: BLE001
                    rec["status"] = "fail"
                    rec["err"] = f"{type(e).__name__}: {e}"[:600]
                    emit(rec)
                    if "CUDA" in rec["err"] or "illegal" in rec["err"]:
                        os._exit(3)
                    continue
                emit(rec)
    print("HCORE4 done", time.strftime("%FT%T"), flush=True)


if __name__ == "__main__":
    main()
