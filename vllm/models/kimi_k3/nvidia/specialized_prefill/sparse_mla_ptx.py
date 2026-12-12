# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""PTX helpers and shape constants of the Kimi K3.1 sm_107 sparse MLA kernels.

The specialized prefill's sparse MLA (`sparse_mla.py`) and the specialized
decode's latent-Q-in-TMEM form (`specialized_decode/cutedsl/dsa/sparse_mla_ts.py`)
share these inline-PTX wrappers (mbarriers, TMA, tcgen05 TMEM loads / stores,
packed FP32 math, E4M3 / BF16 conversions) and the MLA row constants. They were
spread over the research forms of the kernel (`sparse_mla`, `_h2`, `_h5`,
`_sol` on the dev branch); only the helpers the served forms use are kept.
"""

import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import asm

H = 96  # query heads per GPU (DEP16: TP1)

ROW = 576

D_NOPE = 512

LOG2E = 1.4426950408889634

SDESC_SW128 = (1024 >> 4 << 32) | (1 << 46) | (2 << 61)  # 8 rows x 128 B

SDESC_SW64 = (512 >> 4 << 32) | (1 << 46) | (4 << 61)  # 8 rows x 64 B

@asm()
def mbar_init(bar, count):
    return "mbarrier.init.shared::cta.b64 [$0], $1;", "r,r,~{memory}", (
        Uint32(bar), Uint32(count))

@asm()
def mbar_arrive(bar):
    return "mbarrier.arrive.shared::cta.b64 _, [$0];", "r,~{memory}", (Uint32(bar),)

@asm()
def mbar_arrive_tx(bar, nbytes):
    return ("mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;", "r,r,~{memory}",
            (Uint32(bar), Uint32(nbytes)))

@asm()
def mbar_wait(bar, parity):
    code = ("{ .reg .pred p; WAIT_${:uid}: mbarrier.try_wait.parity.shared::cta.b64 "
            "p, [$0], $1; @!p bra WAIT_${:uid}; }")
    return code, "r,r,~{memory}", (Uint32(bar), Uint32(parity))

@asm()
def named_bar(bid, n):
    return "bar.sync $0, $1;", "r,r,~{memory}", (Uint32(bid), Uint32(n))

@asm()
def tma_tile2d(dst, tmap, bar, col, row):
    code = ("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx"
            "::bytes [$0], [$1, {$3, $4}], [$2];")
    return code, "r,l,r,r,r,~{memory}", (Uint32(dst), Int64(tmap), Uint32(bar),
                                          Int32(col), Int32(row))

@asm()
def tc_fence_after():
    return "tcgen05.fence::after_thread_sync;", "~{memory}", ()

@asm()
def tc_fence_before():
    return "tcgen05.fence::before_thread_sync;", "~{memory}", ()

@asm()
def fence_async_smem():
    return "fence.proxy.async.shared::cta;", "~{memory}", ()

@asm()
def tmem_ld(addr, n):
    regs = ",".join(f"${i}" for i in range(n))
    code = (f"tcgen05.ld.sync.aligned.32x32b.x{n}.b32 {{{regs}}}, [${n}]; "
            "tcgen05.wait::ld.sync.aligned;")
    return code, ",".join(["=f"] * n + ["r", "~{memory}"]), (Uint32(addr),), (Float32,) * n

@asm()
def tmem_st(addr, vals):
    n = len(vals)
    regs = ",".join(f"${i + 1}" for i in range(n))
    code = (f"tcgen05.st.sync.aligned.32x32b.x{n}.b32 [$0], {{{regs}}}; "
            "tcgen05.wait::st.sync.aligned;")
    return code, "r" + ",f" * n + ",~{memory}", (Uint32(addr), *[Float32(v) for v in vals])

@asm()
def ld_shared_f32(addr):
    return "ld.shared.f32 $0, [$1];", "=f,r,~{memory}", (Uint32(addr),), Float32

@asm(Uint32, pure=False)
def ld_shared_u32(addr):
    return "ld.shared.b32 $0, [$1];", "=r,r,~{memory}", (Uint32(addr),)

@asm()
def st_shared_f32(addr, v):
    return "st.shared.f32 [$0], $1;", "r,f,~{memory}", (Uint32(addr), Float32(v))

@asm()
def st_shared_u32(addr, w):
    return "st.shared.b32 [$0], $1;", "r,r,~{memory}", (Uint32(addr), Uint32(w))

@asm()
def st_shared_v4(addr, w0, w1, w2, w3):
    return ("st.shared.v4.b32 [$0], {$1,$2,$3,$4};", "r,r,r,r,r,~{memory}",
            (Uint32(addr), Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3)))

@asm(Float32, pure=True)
def ex2(v):
    return "ex2.approx.ftz.f32 $0, $1;", "=f,f", (Float32(v),)

@asm(Uint32, pure=True)
def cvt_e4m3x2(lo, hi):
    return ("{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, $2, $1; cvt.u32.u16 $0, t; }",
            "=r,f,f", (Float32(lo), Float32(hi)))

@asm(Int32, pure=False)
def ld_global_s32_pred(ptr, ok):
    """`*ptr` if ok else -1 (no load issued when not ok)."""
    code = ("{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, -1; "
            "@p ld.global.nc.s32 $0, [$1]; }")
    return code, "=r,l,r", (Int64(ptr), Int32(ok))

@asm()
def gather4(dst, desc, bar, col, r0, r1, r2, r3):
    """TMA tile::gather4: rows r0..r3 (out of range, e.g. -1: zero fill) of one box."""
    code = ("cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
            ".mbarrier::complete_tx::bytes [$0],[$1,{$3,$4,$5,$6,$7}],[$2];")
    ops = (Uint32(dst), Int64(desc), Uint32(bar), Int32(col), Int32(r0), Int32(r1),
           Int32(r2), Int32(r3))
    return code, "r,l,r,r,r,r,r,r,~{memory}", ops

@asm()
def ld_global_v4_s32(ptr):
    return ("ld.global.nc.v4.b32 {$0,$1,$2,$3}, [$4];", "=r,=r,=r,=r,l", (Int64(ptr),),
            (Int32,) * 4)

@asm()
def cp_async_arrive(bar):
    return "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];", "r,~{memory}", (
        Uint32(bar),)

@asm()
def tmem_alloc_exclusive(dst):
    """All 576 TMEM columns (Rubin exclusive allocation: one CTA per SM)."""
    code = ("tcgen05.alloc.exclusive.cta_group::1.sync.aligned.shared::cta.b32 [$0], 576; "
            "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;")
    return code, "r,~{memory}", (Uint32(dst),)

@asm()
def tmem_free_exclusive(taddr):
    return ("tcgen05.dealloc.exclusive.cta_group::1.sync.aligned.b32 $0, 576;",
            "r,~{memory}", (Uint32(taddr),))

@asm()
def bulk_g2s(dst, src, nbytes, bar):
    return ("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
            "r,l,r,r,~{memory}", (Uint32(dst), Int64(src), Uint32(nbytes), Uint32(bar)))

@asm()
def ld_shared_v4u(addr):
    return ("ld.shared.v4.b32 {$0,$1,$2,$3}, [$4];", "=r,=r,=r,=r,r,~{memory}",
            (Uint32(addr),), (Uint32,) * 4)

def _tree_max(vals):
    """Max of a list of traced values as a 4-ary tree (trace-time Python)."""
    vals = list(vals)
    while len(vals) > 1:
        vals = [cute.arch.fmax(cute.arch.fmax(vals[q], vals[q + 1]),
                               cute.arch.fmax(vals[q + 2], vals[q + 3]))
                if q + 3 < len(vals) else cute.arch.fmax(vals[q], vals[q + 1])
                for q in range(0, len(vals), 4)]
    return vals[0]

@asm()
def tmem_ld16x256(addr):
    """tcgen05.ld 16x256b.x4: thread t gets, for column groups g = 0..3 (8 columns
    each), (lane t / 4, cols 8 g + 2 (t % 4) + {0, 1}) and (lane 8 + t / 4, same)."""
    regs = ",".join(f"${i}" for i in range(16))
    code = (f"tcgen05.ld.sync.aligned.16x256b.x4.b32 {{{regs}}}, [$16]; "
            "tcgen05.wait::ld.sync.aligned;")
    return code, ",".join(["=f"] * 16 + ["r", "~{memory}"]), (Uint32(addr),), (Float32,) * 16

@asm(Uint32, pure=True)
def bf16x2(lo, hi):
    return "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", (Float32(lo), Float32(hi))

@asm()
def stmatrix_t4(addr, r0, r1, r2, r3):
    """Stmatrix m8n8.x4.trans b16: matrix k's stored row j at the address of thread
    8 k + j holds column j of the fragment matrix k."""
    return ("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [$0], {$1, $2, $3, $4};",
            "r,r,r,r,r,~{memory}", (Uint32(addr), Uint32(r0), Uint32(r1), Uint32(r2),
                                     Uint32(r3)))

@asm()
def ld_shared_v2f(addr):
    return ("ld.shared.v2.f32 {$0, $1}, [$2];", "=f,=f,r,~{memory}", (Uint32(addr),),
            (Float32, Float32))

@asm()
def st_global_u32(ptr, v):
    return "st.global.u32 [$0], $1;", "l,r,~{memory}", (Int64(ptr), Uint32(v))

@asm()
def sstamp_clock(addr):
    return ("{ .reg .b32 c; mov.u32 c, %clock; st.shared.u32 [$0], c; }", "r,~{memory}",
            (Uint32(addr),))

@asm()
def named_bar_arrive(bid, n):
    return "bar.arrive $0, $1;", "r,r,~{memory}", (Uint32(bid), Uint32(n))

@asm((Float32, Float32), pure=True)
def ffma2(a0, a1, b0, b1, c0, c1):
    """(a0 * b0 + c0, a1 * b1 + c1): one packed FFMA2 (same rounding as two FFMAs)."""
    code = ("{ .reg .b64 a, b, c, d; mov.b64 a, {$2, $3}; mov.b64 b, {$4, $5}; "
            "mov.b64 c, {$6, $7}; fma.rn.f32x2 d, a, b, c; mov.b64 {$0, $1}, d; }")
    return code, "=f,=f,f,f,f,f,f,f", tuple(Float32(v) for v in (a0, a1, b0, b1, c0, c1))

@asm((Float32, Float32), pure=True)
def fadd2(a0, a1, b0, b1):
    """(a0 + b0, a1 + b1): one packed FADD2."""
    code = ("{ .reg .b64 a, b, d; mov.b64 a, {$2, $3}; mov.b64 b, {$4, $5}; "
            "add.rn.f32x2 d, a, b; mov.b64 {$0, $1}, d; }")
    return code, "=f,=f,f,f,f,f", tuple(Float32(v) for v in (a0, a1, b0, b1))

@asm()
def tma_store2d(tmap, src, col, row):
    code = ("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [$0, {$2, $3}], [$1];"
            " cp.async.bulk.commit_group;")
    return code, "l,r,r,r,~{memory}", (Int64(tmap), Uint32(src), Int32(col), Int32(row))

@asm()
def bulk_wait_read0():
    return "cp.async.bulk.wait_group.read 0;", "~{memory}", ()
