#!/usr/bin/env python3
"""hcore v0 (DSA core): head-parallel sparse MLA decode core for hybrid DSA, CuTe DSL
+ inline PTX. One rank's H query heads (3 at TP32, 6 at TP16) x R rows x 2048 selected keys (global ids into a
replicated per-tensor FP8 latent KV, 576 B rows) -> the W_UV output h [R, H x 128] BF16 (o-proj input, before gate).

Grid (16 key tiles, R rows), cluster (16, 1, 1) = one row; 128 threads; 1 CTA / SM.
  prologue (before griddepcontrol.wait): mbarriers, TMEM (128 cols), q (B of QK: 16 rows, H real; SW128 latent atoms
    + SW64 RoPE), this CTA's W_UV^T slice [8H cols x 512] BF16 (cp.async).
  thread = key: slot load, 4-row cp.async copies (lane = 16-B latent chunk, lanes 0-3 RoPE) into the KV tile.
  QK  S^T[128 keys, 16] = K Q^T: 4 SW128 atoms x 2 K64 + 1 SW64 RoPE (kind::f8f6f4, FP32 accumulate).
  softmax: x = S * s2scale (log2 units), m = tile max, e = 2^(x - m), l = sum e, P = E4M3(448 e) -> P^T (MN-major).
  PV  O^T[512 latent, 16] = V^T P^T: 4 blocks x 2 K64.
  merge 1 (DSMEM): CTA s, latent [32 s, +32) x H heads over the 16 tiles -> O BF16 (x vscale / 448 / L).
  merge 2 (DSMEM): CTA s, W_UV output columns [8H s, +8H) from O [<= 2 heads x 512] -> out BF16.
Arms: ARM 0 = no gather, no math (sync / exchange floor); 1 = gather, no math (data-movement floor); 2 = full.

Usage (cluster, 1 GPU): python3 -I hcore.py OUTDIR [--heads 3,6] [--arms 0,1,2] [--check] [--served]
No signal handlers. Records -> OUTDIR/hcore.jsonl.
"""
import argparse
import json
import math
import os
import statistics
import sys
import time
from functools import wraps

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

LOG2E = 1.4426950408889634
ROW = 576
TOPK = 2048
NT = 16  # key tiles per row = cluster size
NPAD = 16  # MMA N (heads padded)
THREADS = 128


# ---------------------------------------------------------------- inline PTX
def ptx(assembly, constraints, operands=(), result=None, *, effects, loc=None, ip=None):
    if result is None:
        ir_type = None
    elif isinstance(result, tuple):
        ir_type = llvm.StructType.get_literal([d.mlir_type for d in result])
    else:
        ir_type = result.mlir_type
    value = llvm.inline_asm(ir_type, [o.ir_value(loc=loc, ip=ip) for o in operands], assembly, constraints,
                            has_side_effects=effects, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
                            loc=loc, ip=ip)
    if result is None:
        return None
    if isinstance(result, tuple):
        return tuple(d(llvm.extractvalue(d.mlir_type, value, [i], loc=loc, ip=ip)) for i, d in enumerate(result))
    return result(value)


def asm(result=None, *, pure=False):
    def wrap(fn):
        @dsl_user_op
        @wraps(fn)
        def op(*args, loc=None, ip=None, **kwargs):
            code, constraints, operands, *rest = fn(*args, **kwargs)
            res = rest[0] if rest else result
            return ptx(code, constraints, list(operands), res, effects=not pure, loc=loc, ip=ip)
        return op
    return wrap


@asm()
def mbar_init(bar, count):
    return "mbarrier.init.shared::cta.b64 [$0], $1;", "r,r,~{memory}", (Uint32(bar), Uint32(count))


@asm()
def mbar_wait(bar, parity):
    code = ("{ .reg .pred p; WAIT_${:uid}: mbarrier.try_wait.parity.shared::cta.b64 "
            "p, [$0], $1; @!p bra WAIT_${:uid}; }")
    return code, "r,r,~{memory}", (Uint32(bar), Uint32(parity))


@asm()
def fence_mbar_init():
    return "fence.mbarrier_init.release.cluster;", "~{memory}", ()


@asm()
def tc_fence_after():
    return "tcgen05.fence::after_thread_sync;", "~{memory}", ()


@asm()
def tc_fence_before():
    return "tcgen05.fence::before_thread_sync;", "~{memory}", ()


@asm()
def fence_async_smem():
    return "fence.proxy.async.shared::cta;", "~{memory}", ()


_ELECT = "elect.sync _|e, 0xffffffff; "


@asm()
def mma_e(d, a, b, idesc, acc):
    code = ("{ .reg .pred p, e; " + _ELECT + "setp.ne.b32 p, $4, 0; "
            "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [$0], $1, $2, $3, p; }")
    return code, "r,l,l,r,r,~{memory}", (Uint32(d), Uint64(a), Uint64(b), Uint32(idesc), Uint32(acc))


@asm()
def commit_e(bar):
    code = ("{ .reg .pred e; " + _ELECT + "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one"
            ".shared::cluster.b64 [$0]; }")
    return code, "r,~{memory}", (Uint32(bar),)


@asm()
def tmem_alloc(dst, ncols):
    code = ("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$0], $1; "
            "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;")
    return code, "r,r,~{memory}", (Uint32(dst), Uint32(ncols))


@asm()
def tmem_free(taddr, ncols):
    return "tcgen05.dealloc.cta_group::1.sync.aligned.b32 $0, $1;", "r,r,~{memory}", (Uint32(taddr), Uint32(ncols))


@asm()
def tmem_ld(addr, n):
    regs = ",".join(f"${i}" for i in range(n))
    code = (f"tcgen05.ld.sync.aligned.32x32b.x{n}.b32 {{{regs}}}, [${n}]; "
            "tcgen05.wait::ld.sync.aligned;")
    return code, ",".join(["=f"] * n + ["r", "~{memory}"]), (Uint32(addr),), (Float32,) * n


@asm(Float32)
def ld_shared_f32(addr):
    return "ld.shared.f32 $0, [$1];", "=f,r,~{memory}", (Uint32(addr),)


@asm(Uint32)
def ld_shared_u32(addr):
    return "ld.shared.b32 $0, [$1];", "=r,r,~{memory}", (Uint32(addr),)


@asm()
def ld_shared_v4u(addr):
    return ("ld.shared.v4.b32 {$0,$1,$2,$3}, [$4];", "=r,=r,=r,=r,r,~{memory}", (Uint32(addr),), (Uint32,) * 4)


@asm()
def st_shared_f32(addr, v):
    return "st.shared.f32 [$0], $1;", "r,f,~{memory}", (Uint32(addr), Float32(v))


@asm()
def st_shared_u32(addr, w):
    return "st.shared.b32 [$0], $1;", "r,r,~{memory}", (Uint32(addr), Uint32(w))


@asm()
def st_shared_u16(addr, w):
    return "{ .reg .b16 t; cvt.u16.u32 t, $1; st.shared.b16 [$0], t; }", "r,r,~{memory}", (Uint32(addr), Uint32(w))


@asm()
def st_shared_v4(addr, w0, w1, w2, w3):
    return ("st.shared.v4.b32 [$0], {$1,$2,$3,$4};", "r,r,r,r,r,~{memory}",
            (Uint32(addr), Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3)))


@asm()
def ld_global_v4(ptr):
    return "ld.global.nc.v4.b32 {$0,$1,$2,$3}, [$4];", "=r,=r,=r,=r,l", (Int64(ptr),), (Uint32,) * 4


@asm(Int32)
def ld_global_s32_pred(ptr, ok):
    code = ("{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, -1; "
            "@p ld.global.nc.s32 $0, [$1]; }")
    return code, "=r,l,r", (Int64(ptr), Int32(ok))


@asm(Int32)
def ld_global_s32(ptr):
    return "ld.global.nc.s32 $0, [$1];", "=r,l", (Int64(ptr),)


@asm()
def st_global_u32(ptr, v):
    return "st.global.b32 [$0], $1;", "l,r,~{memory}", (Int64(ptr), Uint32(v))


@asm()
def st_global_f32(ptr, v):
    return "st.global.f32 [$0], $1;", "l,f,~{memory}", (Int64(ptr), Float32(v))


@asm()
def st_global_bf16(ptr, v):
    return ("{ .reg .b16 t; cvt.rn.bf16.f32 t, $1; st.global.b16 [$0], t; }", "l,f,~{memory}",
            (Int64(ptr), Float32(v)))


@asm(Uint32, pure=True)
def bf16_bits(v):
    return "{ .reg .b16 t; cvt.rn.bf16.f32 t, $1; cvt.u32.u16 $0, t; }", "=r,f", (Float32(v),)


@asm(Float32, pure=True)
def ex2(v):
    return "ex2.approx.f32 $0, $1;", "=f,f", (Float32(v),)


@asm(Float32, pure=True)
def redux_max_f32(v):
    return "redux.sync.max.f32 $0, $1, 0xffffffff;", "=f,f", (Float32(v),)


@asm(Float32, pure=True)
def fmax(a, b):
    return "max.f32 $0, $1, $2;", "=f,f,f", (Float32(a), Float32(b))


@asm(Float32, pure=True)
def shfl_bfly(v, m):
    return "shfl.sync.bfly.b32 $0, $1, $2, 31, -1;", "=f,f,r", (Float32(v), Int32(m))


@asm(Uint32, pure=True)
def cvt_e4m3x2(lo, hi):
    return ("{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, $2, $1; cvt.u32.u16 $0, t; }",
            "=r,f,f", (Float32(lo), Float32(hi)))


@asm((Float32, Float32), pure=True)
def bf16x2_f32(w):
    return ("{ shl.b32 $0, $2, 16; and.b32 $1, $2, 0xFFFF0000; }", "=f,=f,r", (Uint32(w),))


@asm()
def cp_rows4(lo, hi, src_lanes, dsts, lane16, rope_dsts, lane):
    """4 rows: row byte offset (lo, hi) from lane src_lanes[k]; hi < 0 = invalid (zero fill). Lane = 16-B latent
    chunk to dsts[k]; lanes 0-3 also the RoPE chunk to rope_dsts[k]."""
    code = "{ .reg .b32 l<4>, h<4>, n<4>; .reg .b64 a<4>; .reg .pred p<4>, q; "
    code += "setp.lt.u32 q, $11, 4; "
    for k in range(4):
        code += (f"shfl.sync.idx.b32 l{k}, $0, {src_lanes[k]}, 31, -1; "
                 f"shfl.sync.idx.b32 h{k}, $1, {src_lanes[k]}, 31, -1; ")
    for k in range(4):
        code += (f"setp.lt.s32 p{k}, h{k}, 0; selp.b32 n{k}, 0, 16, p{k}; "
                 f"mov.b64 a{k}, {{l{k}, h{k}}}; @p{k} mov.b64 a{k}, 0; "
                 f"add.s64 a{k}, a{k}, $2; ")
        code += f"cp.async.cg.shared.global [${3 + k}], [a{k}], 16, n{k}; "
        code += f"@q cp.async.cg.shared.global [${7 + k}], [a{k}+512], 16, n{k}; "
    code += "}"
    ops = (Int32(lo), Int32(hi), Int64(lane16), *[Uint32(d) for d in dsts], *[Uint32(d) for d in rope_dsts],
           Uint32(lane))
    return code, "r,r,l,r,r,r,r,r,r,r,r,r,~{memory}", ops


@asm()
def cp16(dst, src):
    return "cp.async.cg.shared.global [$0], [$1], 16;", "r,l,~{memory}", (Uint32(dst), Int64(src))


@asm()
def cp_commit():
    return "cp.async.commit_group;", "~{memory}", ()


@asm()
def cp_wait_all():
    return "cp.async.wait_group 0;", "~{memory}", ()


@asm(Uint32, pure=True)
def mapa(addr, rank):
    return "mapa.shared::cluster.u32 $0, $1, $2;", "=r,r,r", (Uint32(addr), Uint32(rank))


@asm(Float32)
def ld_dsmem_f32(addr):
    return "ld.shared::cluster.f32 $0, [$1];", "=f,r,~{memory}", (Uint32(addr),)


@asm()
def ld_dsmem_v4(addr):
    return ("ld.shared::cluster.v4.b32 {$0,$1,$2,$3}, [$4];", "=r,=r,=r,=r,r,~{memory}", (Uint32(addr),),
            (Uint32,) * 4)


@asm()
def st_dsmem_f32(addr, v):
    return "st.shared::cluster.f32 [$0], $1;", "r,f,~{memory}", (Uint32(addr), Float32(v))


@asm()
def st_dsmem_u16(addr, w):
    return "{ .reg .b16 t; cvt.u16.u32 t, $1; st.shared::cluster.b16 [$0], t; }", "r,r,~{memory}", (Uint32(addr), Uint32(w))


@asm()
def cluster_arrive_relaxed():
    return "barrier.cluster.arrive.relaxed.aligned;", "~{memory}", ()


@asm()
def cluster_arrive():
    return "barrier.cluster.arrive.release.aligned;", "~{memory}", ()


@asm()
def cluster_wait():
    return "barrier.cluster.wait.acquire.aligned;", "~{memory}", ()


@asm(Uint32)
def cluster_rank():
    return "mov.u32 $0, %cluster_ctarank;", "=r", ()


@asm()
def bar_sync():
    return "bar.sync 0;", "~{memory}", ()


@asm()
def nanosleep(ns):
    return "nanosleep.u32 $0;", "r,~{memory}", (Uint32(ns),)


@asm()
def griddep_wait():
    return "griddepcontrol.wait;", "~{memory}", ()


@asm()
def griddep_launch():
    return "griddepcontrol.launch_dependents;", "~{memory}", ()


@asm()
def stamp_gt(ptr):
    return ("{ .reg .u64 t; mov.u64 t, %globaltimer; st.global.u64 [$0], t; }", "l,~{memory}", (Int64(ptr),))


@asm()
def stamp_clk(ptr):
    return ("{ .reg .u64 c; mov.u64 c, %clock64; st.global.u64 [$0], c; }", "l,~{memory}", (Int64(ptr),))


# ---------------------------------------------------------------- layout
SDESC_SW128 = (1024 >> 4 << 32) | (1 << 46) | (2 << 61)  # 8 rows x 128 B
SDESC_SW64 = (512 >> 4 << 32) | (1 << 46) | (4 << 61)  # 8 rows x 64 B
P_DESC = (int(os.environ.get('HC_PLBO', '128')) >> 4 << 16) | (int(os.environ.get('HC_PSBO', '2048')) >> 4 << 32) | (1 << 46)  # P^T MN-major no swizzle: 8 keys x 16 heads cores
B29 = int(os.environ.get('HC_B29', '0')) << 29  # GB300 sm_103a: bit 29 stays 0 for kind::f8f6f4
IDESC_QK = (1 << 4) | (NPAD >> 3 << 17) | (128 >> 4 << 24) | B29  # M128 N16 K64 E4M3 -> F32
NPV = int(os.environ.get("HC_NPV", "16"))  # PV MMA N (P^T heads padded)
IDESC_PV = (1 << 4) | (NPV >> 3 << 17) | (128 >> 4 << 24) | B29 | (1 << 15) | (1 << 16)  # A = V^T MN, B = P^T MN

OFF_KV = 0  # 4 x [128 keys x 128 B] SW128 latent atoms + [128 x 64 B] SW64 RoPE
OFF_QN = 73728  # 4 x [16 rows x 128 B] SW128
OFF_QR = OFF_QN + 4 * NPAD * 128  # [16 x 64 B] SW64
OFF_P = OFF_QR + NPAD * 64  # P^T [128 keys x 16] FP8, cores (8 keys x 16 B) along K at 128 B
OFF_OP = OFF_P + 4096  # [16 src][H][32] f32 pushed partial O slices (unnormalized), <= 16 KB
OFF_W = OFF_OP + 8 * 512 * 4  # [8H cols][512] bf16 W_UV^T slice (H <= 6: <= 48 KB)
OFF_OF = OFF_W + 48 * 1024  # [2][512] bf16 full O of the (<= 2) heads of this CTA's columns
OFF_OM = OFF_OF + 2 * 512 * 2  # [8][32] bf16 merged O slice
OFF_RED = OFF_OM + 8 * 32 * 2  # [4 warps][16] f32 maxima
OFF_RED2 = OFF_RED + 256  # [4 warps][16] f32 sums
OFF_ST = OFF_RED2 + 256  # m[16], l[16]
OFF_STR = OFF_ST + 128  # [16 src][2 (m, l)][16] f32 pushed stats
OFF_BAR = OFF_STR + 16 * 2 * 16 * 4  # 2 mbarriers
OFF_TMEM = OFF_BAR + 16
SMEM = max((OFF_TMEM + 16 + 1023) // 1024 * 1024, int(os.environ.get('HC_SMEM', '0')))
C_S = 0  # TMEM columns: S^T 16, O^T 4 blocks at C_O + OSTR b
C_O = int(os.environ.get("HC_CO", "16"))
OSTR = int(os.environ.get("HC_OSTR", "16"))
TMEM_COLS = int(os.environ.get('HC_TMEM', '128'))
NSTAMP = 16


class HCore:
    def __init__(self, heads: int, rows: int, arm: int, stamps: bool, debug: bool = False):
        self.debug = debug
        assert heads in (1, 2, 3, 4, 6, 8) and 8 * heads <= 48
        self.h, self.rows, self.arm, self.stamps = heads, rows, arm, stamps
        self.cw = 8 * heads  # W_UV output columns per CTA (H x 128 / 16)
        self.nl = 4 if heads <= 4 else 8  # TMEM ld width

    @cute.jit
    def __call__(self, q8: Int64, sel: Int64, cnt: Int64, kv: Int64, wt: Int64, out: Int64, dbg: Int64,
                 stamp: Int64, s2scale: Float32, vs448: Float32, stream: cuda.CUstream):
        self.kernel(q8, sel, cnt, kv, wt, out, dbg, stamp, s2scale, vs448).launch(
            grid=(NT, self.rows, 1), block=(THREADS, 1, 1), cluster=(NT, 1, 1), smem=SMEM, stream=stream,
            use_pdl=True)

    @cute.kernel
    def kernel(self, q8: Int64, sel: Int64, cnt: Int64, kv: Int64, wt: Int64, out: Int64, dbg: Int64,
               stamp: Int64, s2scale: Float32, vs448: Float32):
        H: cutlass.Constexpr = self.h
        CW: cutlass.Constexpr = self.cw
        NL: cutlass.Constexpr = self.nl
        ARM: cutlass.Constexpr = self.arm
        ST: cutlass.Constexpr = self.stamps
        tid, _, _ = cute.arch.thread_idx()
        _, t, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        lane = tid % 32
        s = cluster_rank()
        smem = cutlass.memory.SmemAllocator()
        raw = smem.allocate_array(Uint8, SMEM, byte_alignment=1024)
        base_raw = Uint32(raw.toint())
        base = base_raw & Uint32(int(os.environ.get("HC_BMASK", "0xFFFFFFFF"), 16))
        sp = stamp + Int64((t * NT + Int32(s)) * NSTAMP * 8)
        if cutlass.const_expr(ST):
            if tid == 0:
                stamp_gt(sp)
                stamp_clk(sp + Int64(16))
        # ---- prologue (independent of the predecessor)
        if tid == 0:
            mbar_init(base + Uint32(OFF_BAR), Uint32(1))
            mbar_init(base + Uint32(OFF_BAR + 8), Uint32(1))
            mbar_init(base + Uint32(OFF_OM), Uint32(1))
            fence_mbar_init()
        if warp == 0:
            tmem_alloc(base + Uint32(OFF_TMEM), Uint32(TMEM_COLS))
        # q: 16 rows x 36 chunks; rows >= H zero
        for k in cutlass.range_constexpr((NPAD * 36 + THREADS - 1) // THREADS):
            c = tid + k * THREADS
            if c < NPAD * 36:
                h = c // 36
                ch = c % 36
                w0 = Uint32(0)
                w1 = Uint32(0)
                w2 = Uint32(0)
                w3 = Uint32(0)
                if h < H:
                    v = ld_global_v4(q8 + Int64((t * H + h) * ROW + ch * 16))
                    w0 = v[0]
                    w1 = v[1]
                    w2 = v[2]
                    w3 = v[3]
                dst = base + Uint32(OFF_QR) + Uint32(h * 64) + ((Uint32(ch % 4) ^ Uint32((h >> 1) % 4)) << Uint32(4))
                if ch < 32:
                    dst = (base + Uint32(OFF_QN) + Uint32((ch // 8) * NPAD * 128) + Uint32(h * 128)
                           + ((Uint32(ch % 8) ^ Uint32(h % 8)) << Uint32(4)))
                st_shared_v4(dst, w0, w1, w2, w3)
        # W_UV^T slice: CW rows x 1024 B, contiguous
        wsrc = wt + Int64(Int32(s) * CW * 1024)
        for k in cutlass.range_constexpr(CW * 64 // THREADS):
            c = tid + k * THREADS
            cp16(base + Uint32(OFF_W) + Uint32(c * 16), wsrc + Int64(c * 16))
        if cutlass.const_expr(NPV > 16):
            st_shared_v4(base + Uint32(OFF_P + 2048 + tid * 16), Uint32(0), Uint32(0), Uint32(0), Uint32(0))
        cp_commit()
        griddep_launch()
        bar_sync()
        cluster_arrive_relaxed()
        tc_fence_after()
        taddr = ld_shared_u32(base + Uint32(OFF_TMEM))
        griddep_wait()
        if cutlass.const_expr(ST):
            if tid == 0:
                stamp_clk(sp + Int64(24))
        # ---- slots of this tile: thread tid = key 128 s + tid
        n = ld_global_s32(cnt + Int64(t * 4))
        key = Int32(s) * 128 + tid
        slot = ld_global_s32_pred(sel + Int64((t * TOPK + key) * 4), Int32(key < n))
        if cutlass.const_expr(ST):
            if tid == 0:
                stamp_clk(sp + Int64(32))
        if cutlass.const_expr(ARM >= 1):
            off = Int64(slot) * Int64(ROW)
            if slot < 0:
                off = Int64(-1) << Int64(40)
            lo = Int32(off & Int64(0xFFFFFFFF))
            hi = Int32(off >> Int64(32))
            cc = Uint32(lane % 8)
            j = lane // 8
            for i0 in cutlass.range_constexpr(0, 32, 4):
                rr = [warp * 32 + i0 + k for k in (0, 1, 2, 3)]
                dsts = [base + Uint32(OFF_KV) + Uint32(j * 16384) + Uint32(r * 128)
                        + ((cc ^ Uint32(r % 8)) << Uint32(4)) for r in rr]
                rds = [base + Uint32(OFF_KV + 4 * 16384) + Uint32(r * 64)
                       + ((Uint32(lane % 4) ^ Uint32((r >> 1) % 4)) << Uint32(4)) for r in rr]
                cp_rows4(lo, hi, [i0 + k for k in (0, 1, 2, 3)], dsts, kv + Int64(lane * 16), rds, lane)
            cp_commit()
        cp_wait_all()
        fence_async_smem()
        bar_sync()
        if cutlass.const_expr(ST):
            if tid == 0:
                stamp_clk(sp + Int64(40))
        lane_addr = taddr + (Uint32(warp * 32) << Uint32(16))
        sv = cute.make_rmem_tensor((NL,), Float32)
        for k in cutlass.range_constexpr(NL):
            sv[k] = Float32(0.0)
        if cutlass.const_expr(ARM == 2):
            # ---- QK
            if warp == 0:
                tc_fence_after()
                for a in cutlass.range_constexpr(4):
                    ad = Uint64(SDESC_SW128) | Uint64((base + Uint32(OFF_KV + a * 16384)) >> Uint32(4)) & Uint64(0x3FFF)
                    bd = Uint64(SDESC_SW128) | Uint64((base + Uint32(OFF_QN + a * NPAD * 128)) >> Uint32(4)) & Uint64(0x3FFF)
                    for kk in cutlass.range_constexpr(2):
                        mma_e(taddr + Uint32(C_S), ad + Uint64(kk * 4), bd + Uint64(kk * 4), Uint32(IDESC_QK),
                              Uint32(1 if (a + kk) > 0 else 0))
                ad = Uint64(SDESC_SW64) | Uint64((base + Uint32(OFF_KV + 4 * 16384)) >> Uint32(4)) & Uint64(0x3FFF)
                bd = Uint64(SDESC_SW64) | Uint64((base + Uint32(OFF_QR)) >> Uint32(4)) & Uint64(0x3FFF)
                mma_e(taddr + Uint32(C_S), ad, bd, Uint32(IDESC_QK), Uint32(1))
                commit_e(base + Uint32(OFF_BAR))
            mbar_wait(base + Uint32(OFF_BAR), Uint32(0))
            tc_fence_after()
            if cutlass.const_expr(ST):
                if tid == 0:
                    stamp_clk(sp + Int64(48))
            a4 = tmem_ld(lane_addr + Uint32(C_S), NL)
            if cutlass.const_expr(self.debug):
                dS = dbg + Int64(self.rows * H * 1024)
                for k in cutlass.range_constexpr(NL):
                    st_global_f32(dS + Int64((((t * NT + Int32(s)) * 128 + tid) * NL + k) * 4), a4[k])
            for k in cutlass.range_constexpr(NL):
                x = a4[k] * s2scale
                if slot < 0:
                    x = Float32(-math.inf)
                sv[k] = x
            for k in cutlass.range_constexpr(H):
                mx = redux_max_f32(sv[k])
                if lane == 0:
                    st_shared_f32(base + Uint32(OFF_RED + (warp * 16 + k) * 4), mx)
            bar_sync()
            words = [Uint32(0), Uint32(0), Uint32(0), Uint32(0)]
            ev = cute.make_rmem_tensor((NL,), Float32)
            for k in cutlass.range_constexpr(NL):
                ev[k] = Float32(0.0)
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
            st_shared_v4(base + Uint32(OFF_P) + Uint32((tid // 8) * 128 + (tid % 8) * 16),
                         words[0], words[1], words[2], words[3])
            # row sums: warp butterfly, then 4 warps in order (thread k < H)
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
                    stamp_clk(sp + Int64(56))
            # ---- PV
            if warp == 0:
                tc_fence_after()
                bd0 = Uint64(P_DESC) | Uint64((base + Uint32(OFF_P)) >> Uint32(4)) & Uint64(0x3FFF)
                for b in cutlass.range_constexpr(4):
                    ad0 = Uint64(SDESC_SW128) | Uint64((base + Uint32(OFF_KV + b * 16384)) >> Uint32(4)) & Uint64(0x3FFF)
                    for kk in cutlass.range_constexpr(2):
                        mma_e(taddr + Uint32(C_O + OSTR * b), ad0 + Uint64(kk * 512), bd0 + Uint64(kk * 64),
                              Uint32(IDESC_PV), Uint32(1 if kk > 0 else 0))
                commit_e(base + Uint32(OFF_BAR + 8))
            mbar_wait(base + Uint32(OFF_BAR + 8), Uint32(0))
            tc_fence_after()
            if cutlass.const_expr(self.debug and os.environ.get("HC_SLEEP", "0") != "0"):
                for _ in cutlass.range_constexpr(int(os.environ.get("HC_SLEEP", "0"))):
                    nanosleep(Uint32(1000))
            if cutlass.const_expr(self.debug and os.environ.get("HC_PV2") == "1"):
                tc_fence_before()
                bar_sync()
                if warp == 0:
                    tc_fence_after()
                    bd0 = Uint64(P_DESC) | Uint64((base + Uint32(OFF_P)) >> Uint32(4)) & Uint64(0x3FFF)
                    for b in cutlass.range_constexpr(4):
                        ad0 = Uint64(SDESC_SW128) | Uint64((base + Uint32(OFF_KV + b * 16384)) >> Uint32(4)) & Uint64(0x3FFF)
                        for kk in cutlass.range_constexpr(2):
                            mma_e(taddr + Uint32(C_O + OSTR * b), ad0 + Uint64(kk * 512), bd0 + Uint64(kk * 64),
                                  Uint32(IDESC_PV), Uint32(1 if kk > 0 else 0))
                    commit_e(base + Uint32(OFF_OM))
                mbar_wait(base + Uint32(OFF_OM), Uint32(0))
                tc_fence_after()
            if cutlass.const_expr(ST):
                if tid == 0:
                    stamp_clk(sp + Int64(64))
        if cutlass.const_expr(self.debug and os.environ.get("HC_NOPUSH") == "1"):
            cluster_arrive()
            cluster_wait()
        # ---- push 1: partial O^T slices to their latent owners (CTA lat // 32), stats to every CTA
        cluster_wait()  # (relaxed arrive in the prologue): every CTA of the cluster is running
        for b in cutlass.range_constexpr(4):
            if cutlass.const_expr(ARM == 2):
                o4 = tmem_ld(lane_addr + Uint32(C_O + OSTR * b), NL)
                if cutlass.const_expr(self.debug):
                    dO = dbg + Int64(self.rows * H * 1024 + self.rows * NT * 128 * NL * 4)
                    for k in cutlass.range_constexpr(NL):
                        st_global_f32(dO + Int64((((t * NT + Int32(s)) * 512 + 128 * b + tid) * NL + k) * 4), o4[k])
                    dP = dO + Int64(self.rows * NT * 512 * NL * 4)
                    dPP = dP + Int64(self.rows * NT * 64)
                    w4 = ld_shared_v4u(base + Uint32(OFF_P + tid * 16))
                    for u in cutlass.range_constexpr(4):
                        st_global_u32(dPP + Int64(((t * NT + Int32(s)) * 512 + tid * 4 + u) * 4), w4[u])
                    dKV = dPP + Int64(self.rows * NT * 2048)
                    for u in cutlass.range_constexpr(73728 // 16 // THREADS):
                        wk = ld_shared_v4u(base + Uint32(OFF_KV + (u * THREADS + tid) * 16))
                        for e in cutlass.range_constexpr(4):
                            st_global_u32(dKV + Int64((((t * NT + Int32(s)) * 73728) + (u * THREADS + tid) * 16 + e * 4)), wk[e])
                    if tid == 0:
                        st_global_u32(dP + Int64(((t * NT + Int32(s)) * 16 + 15) * 4), base_raw)
                    if tid < 15:
                        st_global_f32(dP + Int64(((t * NT + Int32(s)) * 16 + tid) * 4),
                                      ld_shared_f32(base + Uint32(OFF_ST + tid * 4)))
            for k in cutlass.range_constexpr(H):
                ov = Float32(0.0)
                if cutlass.const_expr(ARM == 2):
                    ov = o4[k]
                st_dsmem_f32(mapa(base + Uint32(OFF_OP) + Uint32(((Int32(s) * H + k) * 32 + lane) * 4),
                                  Uint32(4 * b + warp)), ov)
        if tid < NT * H:
            dst = tid // H
            k = tid % H
            mv = Float32(0.0)
            lv = Float32(1.0)
            if cutlass.const_expr(ARM == 2):
                mv = ld_shared_f32(base + Uint32(OFF_ST + k * 4))
                lv = ld_shared_f32(base + Uint32(OFF_RED2 + k * 4))
                for w in cutlass.range_constexpr(1, 4):
                    lv = lv + ld_shared_f32(base + Uint32(OFF_RED2 + (w * 16 + k) * 4))
            st_dsmem_f32(mapa(base + Uint32(OFF_STR) + Uint32((Int32(s) * 32 + k) * 4), Uint32(dst)), mv)
            st_dsmem_f32(mapa(base + Uint32(OFF_STR) + Uint32((Int32(s) * 32 + 16 + k) * 4), Uint32(dst)), lv)
        tc_fence_before()
        cluster_arrive()
        cluster_wait()
        if cutlass.const_expr(ST):
            if tid == 0:
                stamp_clk(sp + Int64(72))
        # ---- merge 1 (local): latent [32 s, +32) of H heads over the 16 tiles; push 2: O BF16 to column owners
        for mp in cutlass.range_constexpr((H * 32 + THREADS - 1) // THREADS):
            mt = tid + mp * THREADS
            if mt < H * 32:
                hk = mt // 32
                i = mt % 32
                lat = Int32(s) * 32 + i
                mr = cute.make_rmem_tensor((NT,), Float32)
                for r in cutlass.range_constexpr(NT):
                    mr[r] = ld_shared_f32(base + Uint32(OFF_STR + (r * 32) * 4) + Uint32(hk * 4))
                mm = mr[0]
                for r in cutlass.range_constexpr(1, NT):
                    mm = fmax(mm, mr[r])
                L = Float32(0.0)
                acc = Float32(0.0)
                for r in cutlass.range_constexpr(NT):
                    wgt = Float32(0.0)
                    if mr[r] != Float32(-math.inf):
                        wgt = ex2(mr[r] - mm)
                    lr = ld_shared_f32(base + Uint32(OFF_STR + (r * 32 + 16) * 4) + Uint32(hk * 4))
                    orr = ld_shared_f32(base + Uint32(OFF_OP + r * H * 32 * 4) + Uint32((hk * 32 + i) * 4))
                    L = L + lr * wgt
                    acc = acc + orr * wgt
                o = Float32(0.0)
                if L > Float32(0.0):
                    o = acc * (vs448 / L)
                ob = bf16_bits(o)
                for c in cutlass.range_constexpr(NT):
                    hac: cutlass.Constexpr = (c * CW) // 128
                    hbc: cutlass.Constexpr = (c * CW + CW - 1) // 128
                    if hk >= hac:
                        if hk <= hbc:
                            st_dsmem_u16(mapa(base + Uint32(OFF_OF) + Uint32(((hk - hac) * 512 + lat) * 2), Uint32(c)), ob)
                if dbg != Int64(0):
                    st_global_bf16(dbg + Int64(((t * H + hk) * 512 + lat) * 2), o)
        cluster_arrive()
        cluster_wait()
        c0 = Int32(s) * CW
        ha = c0 // 128
        if cutlass.const_expr(ST):
            if tid == 0:
                stamp_clk(sp + Int64(80))
        CPW: cutlass.Constexpr = CW // 4
        ofa = cute.make_rmem_tensor((16,), Float32)
        ofb = cute.make_rmem_tensor((16,), Float32)
        for q in cutlass.range_constexpr(2):
            va = ld_shared_v4u(base + Uint32(OFF_OF) + Uint32((lane * 16 + q * 8) * 2))
            vb = ld_shared_v4u(base + Uint32(OFF_OF) + Uint32((512 + lane * 16 + q * 8) * 2))
            for u in cutlass.range_constexpr(4):
                fa = bf16x2_f32(va[u])
                fb = bf16x2_f32(vb[u])
                ofa[q * 8 + 2 * u] = fa[0]
                ofa[q * 8 + 2 * u + 1] = fa[1]
                ofb[q * 8 + 2 * u] = fb[0]
                ofb[q * 8 + 2 * u + 1] = fb[1]
        if cutlass.const_expr(ST):
            if tid == 0:
                stamp_clk(sp + Int64(88))
        for ci in cutlass.range_constexpr(CPW):
            cl = warp * CPW + ci
            c = c0 + cl
            useb = (c // 128) != ha
            acc = Float32(0.0)
            if cutlass.const_expr(ARM == 2):
                for q in cutlass.range_constexpr(2):
                    wv = ld_shared_v4u(base + Uint32(OFF_W) + Uint32((cl * 512 + lane * 16 + q * 8) * 2))
                    for u in cutlass.range_constexpr(4):
                        fw = bf16x2_f32(wv[u])
                        for e in cutlass.range_constexpr(2):
                            xo = ofa[q * 8 + 2 * u + e]
                            if useb:
                                xo = ofb[q * 8 + 2 * u + e]
                            acc = acc + xo * fw[e]
                for sh in cutlass.range_constexpr(5):
                    acc = acc + shfl_bfly(acc, Int32(16 >> sh))
            if lane == 0:
                st_global_bf16(out + Int64((t * H * 128 + c) * 2), acc)
        if cutlass.const_expr(ST):
            if tid == 0:
                stamp_clk(sp + Int64(96))
        tc_fence_after()
        if warp == 0:
            tmem_free(taddr, Uint32(TMEM_COLS))
        if cutlass.const_expr(ST):
            if tid == 0:
                stamp_clk(sp + Int64(104))
                stamp_gt(sp + Int64(8))


_CACHE = {}


def compiled(heads, rows, arm, stamps, debug=False):
    key = (heads, rows, arm, stamps, debug)
    if key not in _CACHE:
        k = HCore(heads, rows, arm, stamps, debug)
        args = (Int64(0),) * 8 + (Float32(1.0), Float32(1.0), cuda.CUstream(0))
        _CACHE[key] = cute.compile(k, *args)
    return _CACHE[key]


def run(fn, q8, sel, cnt, kv, wt, out, dbg, stamp, s2scale, vs448):
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    fn(Int64(q8.data_ptr()), Int64(sel.data_ptr()), Int64(cnt.data_ptr()), Int64(kv.data_ptr()),
       Int64(wt.data_ptr()), Int64(out.data_ptr()), Int64(0 if dbg is None else dbg.data_ptr()),
       Int64(0 if stamp is None else stamp.data_ptr()), Float32(s2scale), Float32(vs448), stream)


# ---------------------------------------------------------------- reference (the kernel's arithmetic, FP32 torch)
def e4m3(x):
    return x.to(torch.float8_e4m3fn).float()


def reference(q8, sel, cnt, kv8, wt, s2scale, vs448, H):
    """q8 [R,H,576] u8, sel [R,2048] i32, kv8 [N,576] u8, wt [H*128,512] bf16 -> (O [R,H,512] bf16, out [R,H*128])."""
    R = q8.shape[0]
    qf = q8.view(torch.float8_e4m3fn).float()
    O = torch.zeros(R, H, 512, dtype=torch.float32, device=q8.device)
    O64 = torch.zeros(R, H, 512, dtype=torch.float64, device=q8.device)
    for t in range(R):
        n = int(cnt[t])
        ids = sel[t, :].long()
        ok = (torch.arange(TOPK, device=q8.device) < n) & (ids >= 0)
        kf = kv8[ids.clamp(min=0)].view(torch.float8_e4m3fn).float() * ok[:, None]
        S = (qf[t] @ kf.T) * s2scale  # [H, 2048]
        S = torch.where(ok[None, :], S, torch.full_like(S, -math.inf))
        St = S.view(H, NT, 128)
        m = St.amax(-1)  # [H, NT]
        b0 = torch.where(torch.isinf(m), torch.zeros_like(m), m)
        e = torch.exp2(St - b0[..., None])
        l = e.sum(-1)
        P = e4m3(e * 448.0)
        V = kf[:, :512].view(NT, 128, 512)
        pv = torch.einsum("htk,tkd->htd", P, V)  # [H, NT, 512]
        M = m.amax(-1, keepdim=True)
        w = torch.where(torch.isinf(m), torch.zeros_like(m), torch.exp2(m - M))
        L = (l * w).sum(-1)
        acc = (pv * w[..., None]).sum(1)
        O[t] = torch.where(L[:, None] > 0, acc * (vs448 / L[:, None]), torch.zeros_like(acc))
        # exact FP64 softmax (no P quantization), the accuracy anchor
        S64 = (qf[t].double() @ kf.double().T) * s2scale
        S64 = torch.where(ok[None, :], S64, torch.full_like(S64, -math.inf))
        p64 = torch.softmax(S64 * math.log(2.0), -1)
        O64[t] = (p64 @ kf[:, :512].double()) * (vs448 * 448.0)
    Ob = O.to(torch.bfloat16)
    W = wt.float().view(H, 128, 512)
    out = torch.einsum("rhd,hcd->rhc", Ob.float(), W).reshape(R, H * 128)
    out64 = torch.einsum("rhd,hcd->rhc", O64, W.double()).reshape(R, H * 128)
    return Ob, out.to(torch.bfloat16), O64, out64


# ---------------------------------------------------------------- harness
def graph_time(fn, inner, reps):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for i in range(2):
            fn(i)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(inner):
            fn(i)
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000 / inner)
    return g, statistics.median(ts), min(ts)


def cupti_us(g, sub):
    from torch.profiler import ProfilerActivity, profile
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        g.replay()
        torch.cuda.synchronize()
    d = [ev.device_time if hasattr(ev, "device_time") else ev.cuda_time for ev in prof.events()
         if sub in ev.name and ev.device_type.name == "CUDA"]
    return (statistics.median(d) if d else None), len(d)


def stamp_summary(st, clk_ghz):
    """st [R*16, NSTAMP] int64 -> span (globaltimer, us) and per-phase medians (clock64, us)."""
    st = st.cpu()
    g0 = int(st[:, 0][st[:, 0] > 0].min())
    g1 = int(st[:, 1].max())
    names = ["pre", "slots", "gather", "qk", "sm", "pv", "bar1", "bar2", "of", "dot", "end"]
    cols = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]  # clock slots 16,24,..,104 -> idx 2..13
    out = {"span_gt_us": round((g1 - g0) / 1e3, 3)}
    prev = 2
    for nm, c in zip(names, cols[1:]):
        v = st[:, c]
        p = st[:, prev]
        ok = (v > 0) & (p > 0)
        if ok.any():
            out[nm] = round(float(((v[ok] - p[ok]).double() / (1e3 * clk_ghz)).median()), 3)
            prev = c
    tot = (st[:, 13] - st[:, 2]).double() / (1e3 * clk_ghz)
    out["cta_total_med"] = round(float(tot.median()), 3)
    out["cta_total_max"] = round(float(tot.max()), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--heads", default="3,6")
    ap.add_argument("--arms", default="0,1,2")
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--patterns", default="cold,hot,overlap")
    ap.add_argument("--inner", type=int, default=24)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--served", action="store_true")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--tag", default="v0")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fout = open(os.path.join(a.out, "hcore.jsonl"), "a")
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    props = torch.cuda.get_device_properties(dev)
    clk = float(os.environ.get("K2_CLK_GHZ", "2.36"))
    print("HCORE", props.name, "sms", props.multi_processor_count, "cap", torch.cuda.get_device_capability(dev),
          "L2", getattr(props, "L2_cache_size", None), "cutlass", getattr(cutlass, "__version__", "?"), flush=True)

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
    kv8 = (kvf / k_scale).to(torch.float8_e4m3fn).view(torch.uint8)
    del kvf
    NSETS = a.inner

    def make_sel(pattern, seed):
        g2 = torch.Generator(device=dev).manual_seed(seed)
        if pattern == "overlap":
            pool = torch.randint(0, NKV, (6000,), generator=g2, device=dev)
            sel = torch.stack([pool[torch.randperm(6000, generator=g2, device=dev)[:TOPK]] for _ in range(R)])
        else:
            sel = torch.randint(0, NKV, (R, TOPK), generator=g2, device=dev)
        return sel.int().contiguous()

    for H in [int(x) for x in a.heads.split(",")]:
        q = torch.randn(R, H, ROW, generator=gen, device=dev)
        q_scale = float(q.abs().max()) / 448.0
        q8 = (q / q_scale).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
        wt = (torch.randn(H * 128, 512, generator=gen, device=dev) * 0.05).to(torch.bfloat16).contiguous()
        s2scale = (1.0 / math.sqrt(192)) * q_scale * k_scale * LOG2E
        vs448 = k_scale / 448.0
        cnt = torch.full((R,), TOPK, dtype=torch.int32, device=dev)
        out = torch.zeros(R, H * 128, dtype=torch.bfloat16, device=dev)
        dbg = torch.zeros(R, H, 512, dtype=torch.bfloat16, device=dev)
        if a.debug:
            sel = make_sel("cold", 1234 + H)
            NL = 4 if H <= 4 else 8
            big = torch.zeros(R * H * 512 + (R * NT * 128 * NL * 4 + R * NT * 512 * NL * 4 + R * NT * 64 + R * NT * 2048 + R * NT * 73728) // 2 + 64,
                              dtype=torch.bfloat16, device=dev)
            fn = compiled(H, R, 2, False, True)
            run(fn, q8, sel, cnt, kv8, wt, out, big, None, s2scale, vs448)
            torch.cuda.synchronize()
            fb = big.view(torch.float32)
            o0 = R * H * 512 // 2
            Sk = fb[o0:o0 + R * NT * 128 * NL].view(R, NT, 128, NL)
            o1 = o0 + R * NT * 128 * NL
            Ok = fb[o1:o1 + R * NT * 512 * NL].view(R, NT, 512, NL)
            o2 = o1 + R * NT * 512 * NL
            Mk = fb[o2:o2 + R * NT * 16].view(R, NT, 16)
            qf = q8.view(torch.float8_e4m3fn).float()
            kf = kv8[sel[0].long()].view(torch.float8_e4m3fn).float()
            Sr = (qf[0] @ kf.T).view(H, NT, 128)
            print("DBG S kernel t0 s0 keys0-3", Sk[0, 0, :4, :H].tolist(), flush=True)
            print("DBG S ref", Sr[:, 0, :4].T.tolist(), flush=True)
            print("DBG S maxdiff", float((Sk[0, :, :, :H].permute(2, 0, 1) - Sr).abs().max()), "nan", int(Sk.isnan().sum()),
                  flush=True)
            print("DBG base_raw per rank", [hex(int(x)) for x in Mk[0, :, 15].view(torch.int32)], flush=True)
            print("DBG m", Mk[0, 0, :H].tolist(), "ref", (Sr[:, 0] * s2scale).amax(-1).tolist(), flush=True)
            print("DBG O^T t0 s0 lat0-3", Ok[0, 0, :4, :H].tolist(), "nan", int(Ok.isnan().sum()), flush=True)
            x = Sr * s2scale
            m = x.amax(-1)
            P = e4m3(torch.exp2(x - m[..., None]) * 448.0)
            pv = torch.einsum("htk,tkd->htd", P, kf[:, :512].view(NT, 128, 512))
            print("DBG O^T ref", pv[:, 0, :4].T.tolist(), flush=True)
            nn = Ok.isnan()
            print("DBG nan by col", nn.sum((0, 1, 2)).tolist(), "by lat block", nn.view(R, NT, 4, 128, NL).sum((0, 1, 3, 4)).tolist(),
                  "by lane%32", nn.view(R, NT, 4, 4, 32, NL).sum((0, 1, 2, 4, 5))[:8].tolist(), "by warp", nn.view(R, NT, 4, 4, 32, NL).sum((0, 1, 2, 4, 5)).tolist() if False else nn.view(R, NT, 4, 4, 32, NL).sum((0, 1, 2, 4, 5)).tolist(),
                  "by tile", nn.sum((0, 2, 3)).tolist(), "by row", nn.sum((1, 2, 3)).tolist(), flush=True)
            o3 = (o2 + R * NT * 16) * 4
            Pk = big.view(torch.uint8)[o3:o3 + R * NT * 2048].view(R, NT, 16, 8, 16)  # [kgroup][key%8][head]
            Pk = Pk.view(R, NT, 128, 16)
            Pf = Pk.view(torch.float8_e4m3fn).float()
            print("DBG P nan", int(Pf.isnan().sum()), "P nonzero pad heads", int((Pk[..., H:] != 0).sum()),
                  "P nan by tile", Pf.isnan().sum((0, 2, 3)).tolist(), flush=True)
            Sx = Sk[..., :H] * s2scale
            mref = Sx.amax(2, keepdim=True)
            Pref = e4m3(torch.exp2(Sx - mref) * 448.0)
            o4b = o3 + R * NT * 2048
            KVk = big.view(torch.uint8)[o4b:o4b + R * NT * 73728].view(R, NT, 73728)
            for (tt, ss) in [x for x in ((0, 0), (0, 15), (3, 7)) if x[0] < R]:
                ids = sel[tt, ss * 128:(ss + 1) * 128].long()
                rows_ = kv8[ids]  # [128, 576]
                exp = torch.zeros(73728, dtype=torch.uint8, device=dev)
                r_ = torch.arange(128, device=dev)
                for c in range(32):
                    j_, cc_ = c // 8, c % 8
                    off = j_ * 16384 + r_ * 128 + ((cc_ ^ (r_ % 8)) * 16)
                    for b_ in range(16):
                        exp[off + b_] = rows_[:, c * 16 + b_]
                for c in range(4):
                    off = 65536 + r_ * 64 + ((c ^ ((r_ >> 1) % 4)) * 16)
                    for b_ in range(16):
                        exp[off + b_] = rows_[:, 512 + c * 16 + b_]
                bad = (KVk[tt, ss] != exp)
                print("DBG KV tile", tt, ss, "bad bytes", int(bad.sum()), "first bad", bad.nonzero()[:5].flatten().tolist(), flush=True)
            print("DBG P mismatch", int((Pf[..., :H] != Pref).sum()), "of", Pref.numel(), flush=True)
            print("DBG Sk col3 absmax", float(Sk[..., 3].abs().max()) if NL > H else None, flush=True)
            err_t = (Ok[0, :, :, :H].permute(2, 0, 1) - pv).abs().amax((0, 2))
            print("DBG O^T row0 per-tile maxerr", [round(float(x), 2) for x in err_t], flush=True)
            okm = ~(Ok[0, :, :, :H].permute(2, 0, 1).isnan())
            print("DBG O^T maxdiff non-nan", float((Ok[0, :, :, :H].permute(2, 0, 1) - pv).abs()[okm].max()), flush=True)
            print("DBG O^T maxdiff", float((Ok[0, :, :, :H].permute(2, 0, 1) - pv).abs().max()), flush=True)
            continue
        if a.check:
            for pattern in ("cold", "overlap", "short"):
                sel = make_sel("overlap" if pattern == "overlap" else "cold", 1234 + H)
                c2 = cnt.clone()
                if pattern == "short":
                    c2 = torch.tensor([2048, 1500, 129, 128, 1, 0, 2047, 700][:R], dtype=torch.int32, device=dev)
                    sel[1, 10:20] = -1
                fn = compiled(H, R, 2, False)
                out.zero_()
                dbg.zero_()
                run(fn, q8, sel, c2, kv8, wt, out, dbg, None, s2scale, vs448)
                torch.cuda.synchronize()
                Ob, outr, O64, out64 = reference(q8, sel, c2, kv8, wt, s2scale, vs448, H)
                dO = (dbg.float() - Ob.float()).abs()
                rec = dict(bench="hcore_check", H=H, rows=R, pattern=pattern,
                           O_bitwise_frac=round(float((dbg.view(torch.int16) == Ob.view(torch.int16)).float().mean()), 6),
                           O_maxabs_vs_emul=float(dO.max()), O_maxabs=float(Ob.float().abs().max()),
                           O_err_vs_fp64_kernel=float((dbg.double() - O64).abs().max()),
                           O_err_vs_fp64_emul=float((Ob.double() - O64).abs().max()),
                           O_relrms_vs_fp64_kernel=float(((dbg.double() - O64).norm() / O64.norm())),
                           out_bitwise_frac=round(float((out.view(torch.int16) == outr.view(torch.int16)).float().mean()), 6),
                           out_maxabs_vs_emul=float((out.float() - outr.float()).abs().max()),
                           out_relrms_vs_fp64=float(((out.double() - out64).norm() / out64.norm())),
                           finite=bool(torch.isfinite(out.float()).all()))
                if a.served:
                    rec.update(served_compare(q8, sel, c2, kv8, wt, s2scale, vs448, H, R, dbg, out, O64, out64, dev))
                emit(rec)
        for arm in [int(x) for x in a.arms.split(",")]:
            for pattern in a.patterns.split(","):
                sels = [make_sel(pattern, 100 + i) for i in range(1 if pattern == "hot" else NSETS)]
                fn = compiled(H, R, arm, False)
                rec = dict(bench="hcore", H=H, rows=R, arm=arm, pattern=pattern, nsets=len(sels))
                try:
                    def call(i):
                        run(fn, q8, sels[i % len(sels)], cnt, kv8, wt, out, None, None, s2scale, vs448)
                    g, med, mn = graph_time(call, a.inner, a.reps)
                    rec["graph_us"], rec["graph_min_us"] = round(med, 3), round(mn, 3)
                    ku, nk = cupti_us(g, "kernel")
                    rec["cupti_us"], rec["cupti_n"] = (round(ku, 3) if ku else None), nk
                    del g
                    # stamps: isolated calls (sync between), a cold set each
                    fs = compiled(H, R, arm, True)
                    st = torch.zeros(R * NT, NSTAMP, dtype=torch.int64, device=dev)
                    sums = []
                    for i in range(7):
                        st.zero_()
                        torch.cuda.synchronize()
                        run(fs, q8, sels[(i + 3) % len(sels)], cnt, kv8, wt, out, None, st, s2scale, vs448)
                        torch.cuda.synchronize()
                        sums.append(stamp_summary(st, clk))
                    rec["stamps"] = {k: round(statistics.median([x[k] for x in sums if k in x]), 3) for k in sums[0]}
                    rec["status"] = "ok"
                except Exception as e:  # noqa: BLE001
                    rec["status"] = "fail"
                    rec["err"] = f"{type(e).__name__}: {e}"[:600]
                    emit(rec)
                    if "CUDA" in rec["err"] or "illegal" in rec["err"]:
                        os._exit(3)
                    continue
                emit(rec)
    print("HCORE done", time.strftime("%FT%T"), flush=True)


def served_compare(q8, sel, cnt, kv8, wt, s2scale, vs448, H, R, dbg, out, O64, out64, dev):
    """Served DsaCore (csrc/dsa_core.cu) on the same rows: 32 gathered heads (our H in heads 0..H-1, rest zero),
    DCP 16, 2 heads per owner, rank 5; its normalized O of heads 0..H-1 vs ours."""
    from vllm.models.kimi_k3.nvidia.dsa_kernels.dsa_core import decode, ops
    GATH, HPR, DCP, CAP, QH = 32, 2, 16, 64, 128
    res = {}
    try:
        qbox = torch.zeros(2, CAP, QH, ROW, dtype=torch.uint8, device=dev)
        qbox[0, :R, :H] = q8
        core = ops.DsaCore(dev, cap=CAP, heads=GATH, max_splits=8)
        shape = (DCP, 2, DCP, CAP, HPR)
        part = torch.zeros(*shape, 512, dtype=torch.bfloat16, device=dev)
        lse = torch.zeros(shape, dtype=torch.float32, device=dev)
        peers = torch.tensor([p.data_ptr() for p in part], device=dev)
        lpeers = torch.tensor([v.data_ptr() for v in lse], device=dev)
        vname = "1x16"
        vv = decode.VARIANT
        vv = vv.get(8, vv) if isinstance(vv, dict) else vv
        for part_ in str(vv).split(","):
            rng, v_ = part_.split(":")
            lo_, hi_ = (int(x) for x in rng.split("-"))
            if lo_ <= R <= hi_:
                vname = v_
        S, HG, smin = decode.parse_variant(vname)
        k_scale = vs448 * 448.0
        bmm1 = s2scale / LOG2E
        core.run(qbox[0], sel, cnt, kv8, bmm1_scale=bmm1, bmm2_scale=k_scale, part_peers=peers, lse_peers=lpeers,
                 box_cap=CAP, hpr=HPR, parity=0, rank=5, rows=R, splits=S, split_min=smin, heads_per_cta=HG,
                 lse_wide=False, pdl=False, dbg=None)
        torch.cuda.synchronize()
        Os = torch.stack([part[h // HPR, 0, 5, :R, h % HPR] for h in range(H)], 1)  # [R, H, 512]
        W = wt.float().view(H, 128, 512)
        outs = torch.einsum("rhd,hcd->rhc", Os.float(), W).reshape(R, H * 128).to(torch.bfloat16)
        res = dict(served_variant=vname,
                   served_O_bitwise_frac=round(float((dbg.view(torch.int16) == Os.view(torch.int16)).float().mean()), 6),
                   served_O_maxabs_diff=float((dbg.float() - Os.float()).abs().max()),
                   served_O_err_vs_fp64=float((Os.double() - O64).abs().max()),
                   served_O_relrms_vs_fp64=float(((Os.double() - O64).norm() / O64.norm())),
                   served_out_relrms_vs_fp64=float(((outs.double() - out64).norm() / out64.norm())),
                   ours_vs_served_out_maxabs=float((out.float() - outs.float()).abs().max()))
    except Exception as e:  # noqa: BLE001
        res = dict(served_err=f"{type(e).__name__}: {e}"[:400])
    return res


if __name__ == "__main__":
    main()
