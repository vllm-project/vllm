# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CuTeDSL Single-Launch Persistent FP8 Markov kernel for ZAYA drafting (SM100).

Fuses all `k_steps` Markov draft steps into one persistent CTA grid launch:
- FP8 E4M3 x E4M3 -> FP32 Tensor Core MMA (`mma.sync.aligned.m16n8k32`),
  K-outer / N-inner pipelined `ldmatrix` -> `mma` (0B spill at B=4..32)
- Warp-transpose (`shfl.bfly(4)` + `prmt`) fused bias+base epilogue with
  bank-conflict-free 32-bit shared access and SM100 `add.rn.bf16x2`
- Warp-local cache writeback and scoring (`bar.warp.sync` only, single CTA
  `bar.sync` per vocab tile)
- L1-cached (`ld.global.nc.v4.b32`) `w1q` staging to avoid L2 partition
  contention when batch requests share `prev` tokens
- Static strided vocab-tile traversal with NaN-exact left-tie-breaking argmax,
  greedy `max.NaN.bf16x2` skip, and bitwise-exact bound-pruned Gumbel-max
- Double-buffered parity GPU-scope grid barrier + `red.relaxed.gpu.global.max.u64`
  reduction (CUDA-graph safe across unlimited replays) and PDL `w2` staging
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint16, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from vllm.cute_utils import _tcgen05
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import (
    dynamic_view,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import (
    stream as launch_stream,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import (
    alloc,
    asm,
    bf16x2,
    bits_float,
    float_bits,
    launch,
    ldmatrix,
    load_words,
    mma,
    mul2,
    store_words,
    unpack_bf16,
)

DRAFT_NOISE_SALT = 1 << 30
MAX_STEPS = 16
MAX_WIDTH = 64

# ---------------------------------------------------------------------------
# Bitwise-exact PTX Gumbel-max noise + mathematically exact bound pruning
# ---------------------------------------------------------------------------

_MIX = (
    "mul.lo.u32 k,{key},0xCC9E2D51;"
    "shf.l.wrap.b32 k,k,k,15;"
    "mul.lo.u32 k,k,0x1B873593;"
    "xor.b32 h,h,k;"
    "shf.l.wrap.b32 h,h,h,13;"
    "mad.lo.u32 h,h,5,0xE6546B64;"
)

# __nv_logf (ftz) for strictly positive finite normal x in [2^-33, 17].
_LOGF_NORM = (
    "add.s32 ei,{x},-1059760811;"
    "and.b32 ei,ei,-8388608;"
    "sub.s32 mb,{x},ei;"
    "cvt.rn.f32.s32 e,ei;"
    "mul.rn.ftz.f32 i,e,0f34000000;"
    "add.f32 f,mb,0fBF800000;"
    "fma.rn.ftz.f32 q,0fBE055027,f,0f3E1039F6;"
    "fma.rn.ftz.f32 q,q,f,0fBDF8CDCC;"
    "fma.rn.ftz.f32 q,q,f,0f3E0F2955;"
    "fma.rn.ftz.f32 q,q,f,0fBE2AD8B9;"
    "fma.rn.ftz.f32 q,q,f,0f3E4CED0B;"
    "fma.rn.ftz.f32 q,q,f,0fBE7FFF22;"
    "fma.rn.ftz.f32 q,q,f,0f3EAAAA78;"
    "fma.rn.ftz.f32 q,q,f,0fBF000000;"
    "mul.f32 q,f,q;"
    "fma.rn.ftz.f32 q,q,f,f;"
    "fma.rn.ftz.f32 {out},i,0f3F317218,q;"
)


@asm(Uint32, pure=True)
def murmur_prefix(seed_lo, seed_hi, pos_lo):
    code = (
        "{.reg .b32 h,k; mov.b32 h,0;"
        + _MIX.format(key="$1")
        + _MIX.format(key="$2")
        + _MIX.format(key="$3")
        + "mov.b32 $0,h;}"
    )
    return code, "=r,r,r,r", (Uint32(seed_lo), Uint32(seed_hi), Uint32(pos_lo))


@cute.jit
def request_prefix(seed, pos):
    s = Uint64(seed)
    return murmur_prefix(Uint32(s), Uint32(s >> Uint64(32)), Uint32(Uint64(pos)))


@asm((Uint32, Float32), pure=True)
def murmur_and_ub(prefix, index):
    """Return `(hash h, strict upper bound on -log(-log1p(-u(h))))`.

    For any uint32 `h` with `lz = clz(h) in 0..32`, `u >= 2^-(lz+1)`, so
    `-log(1-u) > u >= 2^-(lz+1)` and `g = -log(-log(1-u)) < (lz+1)*ln(2)`.
    Adding `1e-3` covers all FP32 rounding error across all 2^32 hashes.
    """
    code = (
        "{.reg .b32 h,k,r,lz; .reg .f32 fz;"
        "mov.b32 h,$2;" + _MIX.format(key="$3") + "xor.b32 h,h,16;"
        "shr.u32 r,h,16; xor.b32 h,h,r;"
        "mul.lo.u32 h,h,0x85EBCA6B;"
        "shr.u32 r,h,13; xor.b32 h,h,r;"
        "mul.lo.u32 h,h,0xC2B2AE35;"
        "shr.u32 r,h,16; xor.b32 h,h,r;"
        "clz.b32 lz,h;"
        "add.u32 lz,lz,1;"
        "cvt.rn.f32.u32 fz,lz;"
        "fma.rn.f32 $1,fz,0f3F317218,0f3A83126F;"
        "mov.b32 $0,h;}"
    )
    return code, "=r,=f,r,r", (Uint32(prefix), Uint32(index))


@asm(Float32, pure=False)
def gumbel_log_from_hash(h):
    """Exact `log(-_log1p_neg_stable(u(h)))`; `pure=False` keeps it inside branch."""
    code = (
        "{.reg .b32 hi,lo,a,b,u,p,s,d,ld,x,y,ei,mb,e,i,f,q,L;"
        ".reg .pred lt;"
        "shr.u32 hi,$1,16; and.b32 lo,$1,65535;"
        "cvt.rn.f32.u32 a,hi; cvt.rn.f32.u32 b,lo;"
        "fma.rn.f32 b,b,0f2F800000,0f2F000000;"
        "fma.rn.f32 u,a,0f37800000,b;"
        "fma.rn.f32 p,u,0f3E000000,0f3E124925;"
        "fma.rn.f32 p,u,p,0f3E2AAAAB;"
        "fma.rn.f32 p,u,p,0f3E4CCCCD;"
        "fma.rn.f32 p,u,p,0f3E800000;"
        "fma.rn.f32 p,u,p,0f3EAAAAAB;"
        "fma.rn.f32 p,u,p,0f3F000000;"
        "fma.rn.f32 p,u,p,0f3F800000;"
        "neg.f32 s,u;"
        "mul.f32 s,p,s;"
        "sub.f32 d,0f3F800000,u;"
        "max.f32 d,d,0f33800000;"
        + _LOGF_NORM.format(x="d", out="ld")
        + "setp.lt.f32 lt,u,0f3E800000;"
        "selp.f32 x,s,ld,lt;"
        "neg.f32 y,x;" + _LOGF_NORM.format(x="y", out="L") + "mov.b32 $0,L;}"
    )
    return code, "=f,r", (Uint32(h),)


@asm(Int32, pure=False)
def warp_any_ge4(u0, u1, u2, u3, th):
    """Activemask-safe warp vote: 1 iff any active lane has any u_k >= th or NaN."""
    code = (
        "{.reg .b32 m; .reg .pred p0, p1, p2, p3, pany;"
        "activemask.b32 m;"
        "setp.geu.f32 p0, $1, $5;"
        "setp.geu.f32 p1, $2, $5;"
        "setp.geu.f32 p2, $3, $5;"
        "setp.geu.f32 p3, $4, $5;"
        "or.pred p0, p0, p1;"
        "or.pred p2, p2, p3;"
        "or.pred p0, p0, p2;"
        "vote.sync.any.pred pany, p0, m;"
        "selp.s32 $0, 1, 0, pany;}"
    )
    return (
        code,
        "=r,f,f,f,f,f",
        (Float32(u0), Float32(u1), Float32(u2), Float32(u3), Float32(th)),
    )


@asm(Int32, pure=False)
def warp_any_ge2(u0, u1, th):
    code = (
        "{.reg .b32 m; .reg .pred p0, p1, pany;"
        "activemask.b32 m;"
        "setp.geu.f32 p0, $1, $3;"
        "setp.geu.f32 p1, $2, $3;"
        "or.pred p0, p0, p1;"
        "vote.sync.any.pred pany, p0, m;"
        "selp.s32 $0, 1, 0, pany;}"
    )
    return code, "=r,f,f,f", (Float32(u0), Float32(u1), Float32(th))


@asm(Int32, pure=True)
def geu_f32(a, b):
    """Unordered >= (returns 1 if a >= b or either operand is NaN)."""
    return (
        "{.reg .pred p; setp.geu.f32 p, $1, $2; selp.s32 $0, 1, 0, p;}",
        "=r,f,f",
        (Float32(a), Float32(b)),
    )


@asm(Int32, pure=False)
def greedy_words4_any_gt(w0, w1, w2, w3, bv):
    """3-inst SM100 max.NaN.bf16x2 fast-skip for greedy mode."""
    code = (
        "{.reg .b32 m01, m23, m, f0, f1, mask; .reg .pred p0, p1, pany;"
        "max.NaN.bf16x2 m01, $1, $2;"
        "max.NaN.bf16x2 m23, $3, $4;"
        "max.NaN.bf16x2 m, m01, m23;"
        "shl.b32 f0, m, 16;"
        "and.b32 f1, m, 0xFFFF0000;"
        "activemask.b32 mask;"
        "setp.gtu.f32 p0, f0, $5;"
        "setp.gtu.f32 p1, f1, $5;"
        "or.pred p0, p0, p1;"
        "vote.sync.any.pred pany, p0, mask;"
        "selp.s32 $0, 1, 0, pany;}"
    )
    return (
        code,
        "=r,r,r,r,r,f",
        (Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3), Float32(bv)),
    )


@asm(Uint32, pure=True)
def add_bf16x2(a, b):
    """SM100 native bf16x2 add (bitwise identical to bf16x2(add_rn(fp32, fp32)))."""
    return "add.rn.bf16x2 $0, $1, $2;", "=r,r,r", (Uint32(a), Uint32(b))


@asm(Uint32, pure=True)
def pack_u16x2(lo16, hi16):
    code = (
        "{.reg .b32 a, b; cvt.u32.u16 a, $1; cvt.u32.u16 b, $2; "
        "prmt.b32 $0, a, b, 0x5410;}"
    )
    return (
        code,
        "=r,h,h",
        (Uint16(lo16), Uint16(hi16)),
    )


@asm(Uint32, pure=False)
def transpose_bf16x2_pair(b_word, is_odd):
    """2x2 warp-transpose via shfl.bfly(4): (row_g, req0/1) -> (row_2k/2k+1, my_req)."""
    code = (
        "{.reg .b32 peer, lo, hi; .reg .pred podd;"
        "shfl.sync.bfly.b32 peer, $1, 4, 31, 0xFFFFFFFF;"
        "setp.ne.s32 podd, $2, 0;"
        "prmt.b32 lo, $1, peer, 0x5410;"
        "prmt.b32 hi, peer, $1, 0x7632;"
        "selp.b32 $0, hi, lo, podd;}"
    )
    return code, "=r,r,r", (Uint32(b_word), Int32(is_odd))


@asm(None, pure=False)
def syncwarp():
    return "bar.warp.sync 0xFFFFFFFF;", "", ()


@asm(Uint32, pure=False)
def ld_shared_u32(ptr):
    return "ld.shared.u32 $0, [$1];", "=r,r", (ptr.toint(),)


@asm(None, pure=False)
def st_shared_u32(ptr, val):
    return "st.shared.u32 [$0], $1;", "r,r", (ptr.toint(), Uint32(val))


@asm(Uint16, pure=False)
def ld_shared_u16(ptr):
    return "ld.shared.u16 $0, [$1];", "=h,r", (ptr.toint(),)


@asm(None, pure=False)
def st_shared_u16(ptr, val):
    return "st.shared.u16 [$0], $1;", "r,h", (ptr.toint(), Uint16(val))


@asm(None, pure=False)
def copy_g2s_l1_v4(dst_smem_ptr, src_gmem_ptr):
    """L1-cached 16B copy for w1q (coalesces shared prev tokens in per-SM L1!)."""
    code = (
        "{.reg .b32 r0, r1, r2, r3;"
        "ld.global.nc.v4.b32 {r0, r1, r2, r3}, [$1];"
        "st.shared.v4.b32 [$0], {r0, r1, r2, r3};}"
    )
    return code, "r,l", (dst_smem_ptr.toint(), src_gmem_ptr.toint())


@asm(Float32, pure=True)
def div_full(a, b):
    return "div.full.f32 $0,$1,$2;", "=f,f,f", (Float32(a), Float32(b))


@asm(Float32, pure=True)
def sub_f32(a, b):
    return "sub.rn.f32 $0,$1,$2;", "=f,f,f", (Float32(a), Float32(b))


@asm(Uint32, pure=True)
def ordered32(value):
    """Map IEEE-754 FP32 (flushing -0 to +0, NaN to top) to monotone uint32."""
    code = (
        "{.reg .b32 b,m,neg,pos,o; .reg .pred z,s,nan;"
        "mov.b32 b,$1;"
        "setp.eq.u32 z,b,0x80000000;"
        "selp.b32 b,0,b,z;"
        "and.b32 m,b,0x7FFFFFFF;"
        "setp.gt.u32 nan,m,0x7F800000;"
        "setp.ne.u32 s,m,b;"
        "not.b32 neg,b;"
        "or.b32 pos,b,0x80000000;"
        "selp.b32 o,neg,pos,s;"
        "selp.b32 $0,0xFFFFFFFF,o,nan;}"
    )
    return code, "=r,r", (float_bits(Float32(value)),)


@asm(Float32, pure=True)
def key_to_lower_bound_f32(key):
    """Extract finite FP32 lower bound from packed uint64 key (-inf if empty or NaN)."""
    code = (
        "{.reg .b32 lo, o, neg, pos, bits; .reg .pred p_empty, p_nan, p_skip, p_pos;"
        "mov.b64 {lo, o}, $1;"
        "setp.eq.u64 p_empty, $1, 0;"
        "setp.eq.u32 p_nan, o, 0xFFFFFFFF;"
        "or.pred p_skip, p_empty, p_nan;"
        "and.b32 pos, o, 0x7FFFFFFF;"
        "not.b32 neg, o;"
        "setp.ne.u32 p_pos, pos, o;"
        "selp.b32 bits, pos, neg, p_pos;"
        "selp.b32 bits, 0xFF800000, bits, p_skip;"
        "mov.b32 $0, bits;}"
    )
    return code, "=f,l", (Uint64(key),)


@cute.jit
def pack_key_f32(value: Float32, index: Int32) -> Uint64:
    """Pack `(FP32 score, lowest vocab index wins)` into a nonzero uint64."""
    hi = Uint64(ordered32(value)) << Uint64(32)
    lo = Uint64(Uint32(0xFFFFFFFF) - Uint32(index))
    return hi | lo


@asm((Float32, Int32), pure=True)
def update_best_mono(bv, bi, score, idx):
    """5-inst NaN-exact left-tie-broken argmax for strictly increasing `idx`."""
    code = (
        "{.reg .pred p_gt, p_bn, p_take;"
        "setp.gtu.f32 p_gt, $4, $2;"
        "setp.num.f32 p_bn, $2, $2;"
        "and.pred p_take, p_gt, p_bn;"
        "selp.f32 $0, $4, $2, p_take;"
        "selp.s32 $1, $5, $3, p_take;}"
    )
    return (
        code,
        "=f,=r,f,r,f,r",
        (Float32(bv), Int32(bi), Float32(score), Int32(idx)),
    )


# ---------------------------------------------------------------------------
# Cache-hinted memory ops, GPU-scope atomics & barrier
# ---------------------------------------------------------------------------


@asm(None, pure=False)
def copy_g2s_evict_last(dst_smem_ptr, src_gmem_ptr):
    """16B async copy with L2::evict_last + 256B prefetch (for L2-resident w2)."""
    code = (
        "{.reg .b64 p;"
        "createpolicy.fractional.L2::evict_last.b64 p, 1.0;"
        "cp.async.cg.shared.global.L2::256B.L2::cache_hint [$0], [$1], 16, p;}"
    )
    return code, "r,l", (dst_smem_ptr.toint(), src_gmem_ptr.toint())


@asm(None, pure=False)
def copy_g2s_evict_first(dst_smem_ptr, src_gmem_ptr):
    """16B async copy with L2::evict_first (streaming base_logits)."""
    code = (
        "{.reg .b64 p;"
        "createpolicy.fractional.L2::evict_first.b64 p, 1.0;"
        "cp.async.cg.shared.global.L2::cache_hint [$0], [$1], 16, p;}"
    )
    return code, "r,l", (dst_smem_ptr.toint(), src_gmem_ptr.toint())


@asm(Float32, pure=False)
def load_f32_evict_last(ptr):
    return "ld.global.ca.f32 $0, [$1];", "=f,l", (ptr.toint(),)


@asm(Uint16, pure=False)
def load_u16_evict_first(ptr):
    return "ld.global.cs.u16 $0, [$1];", "=h,l", (ptr.toint(),)


@asm(None, pure=False)
def store_words_cs(ptr, words):
    """16B streaming store (evict-first in L2) for cache writeback."""
    return (
        "st.global.cs.v4.b32 [$0], {$1,$2,$3,$4};",
        "l,r,r,r,r",
        (ptr.toint(), *(Uint32(w) for w in words)),
    )


@asm(None, pure=False)
def store_u16_cs(ptr, val):
    return "st.global.cs.u16 [$0], $1;", "l,h", (ptr.toint(), Uint16(val))


@asm(Uint64, pure=True)
def shuffle_max(key, offset):
    code = (
        "{.reg .b32 a,b,c,d; .reg .u64 peer;"
        "mov.b64 {a,b},$1;"
        "shfl.sync.bfly.b32 c,a,$2,31,0xFFFFFFFF;"
        "shfl.sync.bfly.b32 d,b,$2,31,0xFFFFFFFF;"
        "mov.b64 peer,{c,d};"
        "max.u64 $0,$1,peer;}"
    )
    return code, "=l,l,r", (Uint64(key), Int32(offset))


@asm(None, pure=False)
def red_max_u64(ptr, key):
    return (
        "red.relaxed.gpu.global.max.u64 [$0], $1;",
        "l,l",
        (ptr.toint(), Uint64(key)),
    )


@asm(Uint64, pure=False)
def load_key_u64_gpu(ptr):
    return "ld.relaxed.gpu.global.u64 $0, [$1];", "=l,l", (ptr.toint(),)


@asm(None, pure=False)
def store_key_u64_gpu(ptr, key):
    return (
        "st.relaxed.gpu.global.u64 [$0], $1;",
        "l,l",
        (ptr.toint(), Uint64(key)),
    )


@asm(Int32, pure=False)
def load_i32_cg(ptr):
    return "ld.global.cg.s32 $0, [$1];", "=r,l", (ptr.toint(),)


@asm(None, pure=False)
def store_i32_gpu(ptr, val):
    return "st.relaxed.gpu.global.s32 [$0], $1;", "l,r", (ptr.toint(), Int32(val))


@asm(None, pure=False)
def grid_barrier_lane0(counter_ptr, epoch_ptr, last_arr, target_epoch):
    code = (
        "{.reg .u32 t, arr, cur; .reg .pred p0, plast, pwait;"
        "mov.u32 t, %tid.x; mov.u32 arr, 0; mov.u32 cur, 0;"
        "setp.eq.u32 p0, t, 0;"
        "@p0 fence.acq_rel.gpu;"
        "@p0 atom.relaxed.gpu.global.add.u32 arr, [$0], 1;"
        "setp.eq.u32 plast, arr, $2;"
        "and.pred plast, p0, plast;"
        "@plast st.release.gpu.global.u32 [$1], $3;"
        "L_spin:"
        "@p0 ld.acquire.gpu.global.u32 cur, [$1];"
        "setp.lt.u32 pwait, cur, $3;"
        "and.pred pwait, p0, pwait;"
        "@pwait bra L_spin;}"
    )
    return (
        code,
        "l,l,r,r",
        (
            counter_ptr.toint(),
            epoch_ptr.toint(),
            Int32(last_arr),
            Int32(target_epoch),
        ),
    )


# ---------------------------------------------------------------------------
# Persistent FP8 Markov Kernel (Single-Launch, B=1..64, 0B register spill)
# ---------------------------------------------------------------------------


class PersistentFp8Markov:
    """Single-launch persistent FP8 Markov chain across all `k_steps` steps."""

    def __init__(
        self,
        width: int,
        rank: int = 256,
        warps: int = 8,
        stages: int = 2,
        calibrate: bool = False,
        has_row_map: bool = False,
        pdl: bool = True,
    ):
        assert width in (1, 4, 8, 16, 32, 64)
        assert rank % 32 == 0 and rank >= 64
        assert warps in (4, 8)
        assert stages in (1, 2)
        self.width = width
        self.w1_rows_pad = max(8, width)
        self.tiles = self.w1_rows_pad // 8
        self.rank = rank
        self.k_steps_mma = rank // 32
        self.warps = warps
        self.threads = warps * 32
        self.rows = warps * 16
        self.stages = stages
        self.calibrate = calibrate
        self.has_row_map = has_row_map
        self.pdl = pdl
        self.w_pitch = rank + 16
        self.base_pitch = self.rows + 8
        # Warp-local Pass 3: each warp owns 16 rows = 2 16B chunks per request.
        # 32 lanes/warp -> 16 requests/pass -> warp_passes = max(1, W // 16).
        self.warp_passes = max(1, width // 16)

    def smem_bytes(self) -> int:
        def align_up(x: int, a: int) -> int:
            return (x + a - 1) // a * a

        off = 0
        off = align_up(off, 128) + self.stages * self.rows * self.w_pitch
        off = align_up(off, 16) + self.stages * self.rows * 4
        off = align_up(off, 128) + self.stages * self.width * self.base_pitch * 2
        off = align_up(off, 128) + self.w1_rows_pad * self.w_pitch
        for _ in range(3):
            off = align_up(off, 16) + self.w1_rows_pad * 4
        for _ in range(2):
            off = align_up(off, 16) + self.w1_rows_pad * 8
        for _ in range(3):
            off = align_up(off, 16) + self.w1_rows_pad * 4
        off = align_up(off, 16) + self.warps * self.width * 8
        return align_up(off + 128, 128)

    @cute.jit
    def __call__(self, *args):
        num_ctas = args[21]
        launch(self.kernel, args, num_ctas, self.threads, pdl=self.pdl)

    @cute.jit
    def stage_w2(self, w2q, w2s, w2_buf, w2s_buf, first, vocab, tid):
        ROWS = self.rows
        RANK = self.rank
        THREADS = self.threads
        W_PITCH = self.w_pitch
        chunks_per_row = RANK // 16
        if first + Int32(ROWS) <= vocab:
            for c in cutlass.range_constexpr(0, ROWS * chunks_per_row, THREADS):
                idx = c + tid
                if idx < Int32(ROWS * chunks_per_row):
                    r = idx // chunks_per_row
                    j = idx % chunks_per_row
                    src = w2q.iterator + Int64(first + r) * Int64(RANK) + Int64(j * 16)
                    dst = w2_buf + r * W_PITCH + j * 16
                    copy_g2s_evict_last(dst, src)
            if tid < Int32(ROWS // 4):
                copy_g2s_evict_last(
                    w2s_buf + tid * 4,
                    w2s.iterator + Int64(first + tid * 4),
                )
        else:
            last_v = vocab - Int32(1)
            for c in cutlass.range_constexpr(0, ROWS * chunks_per_row, THREADS):
                idx = c + tid
                if idx < Int32(ROWS * chunks_per_row):
                    r = idx // chunks_per_row
                    j = idx % chunks_per_row
                    vr = min(first + r, last_v)
                    src = w2q.iterator + Int64(vr) * Int64(RANK) + Int64(j * 16)
                    dst = w2_buf + r * W_PITCH + j * 16
                    copy_g2s_evict_last(dst, src)
            if tid < Int32(ROWS):
                vr = min(first + tid, last_v)
                w2s_buf_t = cute.make_tensor(w2s_buf, cute.make_layout(ROWS))
                w2s_buf_t[tid] = load_f32_evict_last(w2s.iterator + Int64(vr))

    @cute.jit
    def stage_base(
        self,
        base,
        base_buf,
        first,
        step,
        num_reqs,
        vocab,
        base_stride0,
        base_stride1,
        tid,
    ):
        ROWS = self.rows
        THREADS = self.threads
        BASE_PITCH = self.base_pitch
        chunks_per_req = ROWS // 8
        step_off = Int64(step) * base_stride1
        if (
            (first + Int32(ROWS) <= vocab)
            & ((base_stride0 & Int64(7)) == Int64(0))
            & ((base_stride1 & Int64(7)) == Int64(0))
        ):
            total_chunks = num_reqs * Int32(chunks_per_req)
            for c in range(tid, total_chunks, THREADS):
                req = c // Int32(chunks_per_req)
                j = c % Int32(chunks_per_req)
                src = (
                    base.iterator
                    + Int64(req) * base_stride0
                    + step_off
                    + Int64(first + j * Int32(8))
                )
                dst = base_buf + req * Int32(BASE_PITCH) + j * Int32(8)
                copy_g2s_evict_first(dst, src)
        else:
            base_t = cute.make_tensor(
                base_buf,
                cute.make_layout((self.width, BASE_PITCH), stride=(BASE_PITCH, 1)),
            )
            total_elems = num_reqs * Int32(ROWS)
            for c in range(tid, total_elems, THREADS):
                req = c // Int32(ROWS)
                col = c % Int32(ROWS)
                v = first + col
                val = Uint16(0)
                if v < vocab:
                    val = load_u16_evict_first(
                        base.iterator + Int64(req) * base_stride0 + step_off + Int64(v)
                    )
                base_t[req, col] = val

    @cute.jit
    def score_batch4_pruned(
        self,
        l0: Float32,
        l1: Float32,
        l2: Float32,
        l3: Float32,
        t_val: Float32,
        pref: Uint32,
        v0: Int32,
        bv: Float32,
        bi: Int32,
        prune_th: Float32,
        vocab: Int32,
    ):
        """100%-bitwise-exact Gumbel-max over 4 consecutive tokens."""
        sc0, sc1, sc2, sc3 = l0, l1, l2, l3
        if t_val != Float32(1.0):
            sc0 = div_full(l0, t_val)
            sc1 = div_full(l1, t_val)
            sc2 = div_full(l2, t_val)
            sc3 = div_full(l3, t_val)
        v1 = v0 + Int32(1)
        v2 = v0 + Int32(2)
        v3 = v0 + Int32(3)
        h0, ub0 = murmur_and_ub(pref, v0)
        h1, ub1 = murmur_and_ub(pref, v1)
        h2, ub2 = murmur_and_ub(pref, v2)
        h3, ub3 = murmur_and_ub(pref, v3)
        u0 = sc0 + ub0
        u1 = sc1 + ub1
        u2 = sc2 + ub2
        u3 = sc3 + ub3
        if warp_any_ge4(u0, u1, u2, u3, prune_th) != Int32(0):
            if (geu_f32(u0, prune_th) != Int32(0)) & (v0 < vocab):
                bv, bi = update_best_mono(
                    bv, bi, sub_f32(sc0, gumbel_log_from_hash(h0)), v0
                )
            if (geu_f32(u1, prune_th) != Int32(0)) & (v1 < vocab):
                bv, bi = update_best_mono(
                    bv, bi, sub_f32(sc1, gumbel_log_from_hash(h1)), v1
                )
            if (geu_f32(u2, prune_th) != Int32(0)) & (v2 < vocab):
                bv, bi = update_best_mono(
                    bv, bi, sub_f32(sc2, gumbel_log_from_hash(h2)), v2
                )
            if (geu_f32(u3, prune_th) != Int32(0)) & (v3 < vocab):
                bv, bi = update_best_mono(
                    bv, bi, sub_f32(sc3, gumbel_log_from_hash(h3)), v3
                )
        return bv, bi

    @cute.jit
    def score_words4(
        self,
        words,
        t_val: Float32,
        pref: Uint32,
        v_base: Int32,
        bv: Float32,
        bi: Int32,
        prune_th: Float32,
        vocab: Int32,
        full_tile: cutlass.Boolean,
    ):
        """Score 8 packed BF16 logits."""
        if t_val == Float32(0.0):
            if full_tile:
                if greedy_words4_any_gt(
                    words[0], words[1], words[2], words[3], bv
                ) != Int32(0):
                    for w_i in cutlass.range_constexpr(4):
                        l0, l1 = unpack_bf16(words[w_i])
                        v0 = v_base + Int32(2 * w_i)
                        bv, bi = update_best_mono(bv, bi, l0, v0)
                        bv, bi = update_best_mono(bv, bi, l1, v0 + Int32(1))
            else:
                for w_i in cutlass.range_constexpr(4):
                    l0, l1 = unpack_bf16(words[w_i])
                    v0 = v_base + Int32(2 * w_i)
                    v1 = v0 + Int32(1)
                    if v0 < vocab:
                        bv, bi = update_best_mono(bv, bi, l0, v0)
                    if v1 < vocab:
                        bv, bi = update_best_mono(bv, bi, l1, v1)
        else:
            l0, l1 = unpack_bf16(words[0])
            l2, l3 = unpack_bf16(words[1])
            bv, bi = self.score_batch4_pruned(
                l0, l1, l2, l3, t_val, pref, v_base, bv, bi, prune_th, vocab
            )
            l4, l5 = unpack_bf16(words[2])
            l6, l7 = unpack_bf16(words[3])
            bv, bi = self.score_batch4_pruned(
                l4,
                l5,
                l6,
                l7,
                t_val,
                pref,
                v_base + Int32(4),
                bv,
                bi,
                prune_th,
                vocab,
            )
        return bv, bi

    @cute.jit
    def score_words2(
        self,
        words,
        t_val: Float32,
        pref: Uint32,
        v_base: Int32,
        bv: Float32,
        bi: Int32,
        prune_th: Float32,
        vocab: Int32,
    ):
        """Score 4 packed BF16 logits."""
        l0, l1 = unpack_bf16(words[0])
        l2, l3 = unpack_bf16(words[1])
        if t_val == Float32(0.0):
            if v_base < vocab:
                bv, bi = update_best_mono(bv, bi, l0, v_base)
            if v_base + Int32(1) < vocab:
                bv, bi = update_best_mono(bv, bi, l1, v_base + Int32(1))
            if v_base + Int32(2) < vocab:
                bv, bi = update_best_mono(bv, bi, l2, v_base + Int32(2))
            if v_base + Int32(3) < vocab:
                bv, bi = update_best_mono(bv, bi, l3, v_base + Int32(3))
        else:
            bv, bi = self.score_batch4_pruned(
                l0, l1, l2, l3, t_val, pref, v_base, bv, bi, prune_th, vocab
            )
        return bv, bi

    @cute.jit
    def score_word1(
        self,
        word: Uint32,
        t_val: Float32,
        pref: Uint32,
        v0: Int32,
        bv: Float32,
        bi: Int32,
        prune_th: Float32,
        vocab: Int32,
    ):
        """Score 2 packed BF16 logits."""
        l0, l1 = unpack_bf16(word)
        v1 = v0 + Int32(1)
        if t_val == Float32(0.0):
            if v0 < vocab:
                bv, bi = update_best_mono(bv, bi, l0, v0)
            if v1 < vocab:
                bv, bi = update_best_mono(bv, bi, l1, v1)
        else:
            sc0, sc1 = l0, l1
            if t_val != Float32(1.0):
                sc0 = div_full(l0, t_val)
                sc1 = div_full(l1, t_val)
            h0, ub0 = murmur_and_ub(pref, v0)
            h1, ub1 = murmur_and_ub(pref, v1)
            u0 = sc0 + ub0
            u1 = sc1 + ub1
            if warp_any_ge2(u0, u1, prune_th) != Int32(0):
                if (geu_f32(u0, prune_th) != Int32(0)) & (v0 < vocab):
                    bv, bi = update_best_mono(
                        bv, bi, sub_f32(sc0, gumbel_log_from_hash(h0)), v0
                    )
                if (geu_f32(u1, prune_th) != Int32(0)) & (v1 < vocab):
                    bv, bi = update_best_mono(
                        bv, bi, sub_f32(sc1, gumbel_log_from_hash(h1)), v1
                    )
        return bv, bi

    @cute.jit
    def write_logits_tile(
        self,
        acc0: Float32,
        acc1: Float32,
        acc2: Float32,
        acc3: Float32,
        ws0: Float32,
        ws1: Float32,
        base_buf_ptr,
        emb_scale_s,
        inv_scale_s,
        req0: Int32,
        req1: Int32,
        my_req: Int32,
        my_row0: Int32,
        is_odd: Int32,
        num_reqs: Int32,
    ):
        """Warp-transposed 32-bit bf16x2 epilogue (0-way SMEM bank conflicts!)."""
        BASE_PITCH = self.base_pitch
        es0, es1 = emb_scale_s[req0], emb_scale_s[req1]
        rb0, rb1 = mul2((acc0, acc1), (es0, es1))
        rb0, rb1 = mul2((rb0, rb1), (ws0, ws0))
        b0 = bf16x2(rb0, rb1)

        rb2, rb3 = mul2((acc2, acc3), (es0, es1))
        rb2, rb3 = mul2((rb2, rb3), (ws1, ws1))
        b1 = bf16x2(rb2, rb3)

        pair0 = transpose_bf16x2_pair(b0, is_odd)
        pair1 = transpose_bf16x2_pair(b1, is_odd)

        if my_req < num_reqs:
            p0 = base_buf_ptr + my_req * Int32(BASE_PITCH) + my_row0
            p1 = p0 + Int32(8)
            lp0 = add_bf16x2(ld_shared_u32(p0), pair0)
            lp1 = add_bf16x2(ld_shared_u32(p1), pair1)
            if cutlass.const_expr(self.calibrate):
                inv = inv_scale_s[my_req]
                f0, f1 = unpack_bf16(lp0)
                c0, c1 = mul2((f0, f1), (inv, inv))
                lp0 = bf16x2(c0, c1)
                f2, f3 = unpack_bf16(lp1)
                c2, c3 = mul2((f2, f3), (inv, inv))
                lp1 = bf16x2(c2, c3)
            st_shared_u32(p0, lp0)
            st_shared_u32(p1, lp1)

    @cute.jit
    def process_warp_pass_w16(
        self,
        p: int,
        req_id: Int32,
        col0: Int32,
        v_base: Int32,
        base_buf_ptr,
        base_smem,
        buf: Int32,
        cache,
        crows_s,
        temps_s,
        prefixes_s,
        step_keys_ptr,
        cache_stride0: Int64,
        step_cache_off: Int64,
        cache_aligned: cutlass.Boolean,
        full_tile: cutlass.Boolean,
        num_reqs: Int32,
        vocab: Int32,
        iter_i: Int32,
        warp: Int32,
        j_w: Int32,
        cta: Int32,
        best_val,
        best_idx,
        prune_th,
    ):
        """Cache store + exact bound-pruned Gumbel for one 16-request warp pass."""
        BASE_PITCH = self.base_pitch
        if req_id < num_reqs:
            words = load_words(
                base_buf_ptr + req_id * Int32(BASE_PITCH) + col0,
                count=4,
                shared=True,
            )
            crow = crows_s[req_id]
            if crow >= Int32(0):
                if full_tile & cache_aligned:
                    dst = (
                        cache.iterator
                        + Int64(crow) * cache_stride0
                        + step_cache_off
                        + Int64(v_base)
                    )
                    store_words_cs(dst, words)
                else:
                    for c_i in cutlass.range_constexpr(8):
                        vc = v_base + Int32(c_i)
                        if vc < vocab:
                            dst = (
                                cache.iterator
                                + Int64(crow) * cache_stride0
                                + step_cache_off
                                + Int64(vc)
                            )
                            store_u16_cs(dst, base_smem[buf, req_id, col0 + Int32(c_i)])
            t_val = temps_s[req_id]
            pref = prefixes_s[req_id]
            bv = best_val[p]
            bi = best_idx[p]
            pth = prune_th[p]
            if ((iter_i == Int32(1)) | (iter_i == Int32(2))) & (t_val != Float32(0.0)):
                gk = load_key_u64_gpu(step_keys_ptr + Int64(req_id * Int32(2)))
                glb = key_to_lower_bound_f32(gk)
                if glb > pth:
                    pth = glb
            bv, bi = self.score_words4(
                words, t_val, pref, v_base, bv, bi, pth, vocab, full_tile
            )
            best_val[p] = bv
            best_idx[p] = bi
            if bv > pth:
                pth = bv
            if (
                (iter_i == Int32(0))
                & (t_val != Float32(0.0))
                & (warp == Int32(0))
                & (j_w == Int32(0))
                & ((cta & Int32(1)) == Int32(0))
                & (bi >= Int32(0))
            ):
                red_max_u64(
                    step_keys_ptr + Int64(req_id * Int32(2)),
                    pack_key_f32(bv, bi),
                )
            prune_th[p] = pth

    @cute.kernel
    def kernel(self, args):
        (
            prev_in,
            tokens,
            w1q,
            w1s,
            w2q,
            w2s,
            base,
            cache,
            row_map,
            inv_scale,
            idx_map,
            pos,
            temperature,
            seeds,
            ordinal,
            bar,
            max_keys,
            num_reqs,
            vocab,
            w1_rows,
            k_steps,
            num_ctas,
            tokens_stride,
            base_stride0,
            base_stride1,
            cache_stride0,
            cache_stride1,
            inv_scale_stride,
        ) = args

        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        lane = tid % 32
        warp = tid // 32
        group = lane // 4
        quarter = lane % 4
        is_odd = group & Int32(1)

        W = self.width
        W1_PAD = self.w1_rows_pad
        ROWS = self.rows
        RANK = self.rank
        THREADS = self.threads
        W_PITCH = self.w_pitch
        BASE_PITCH = self.base_pitch
        STAGES = self.stages
        K_MMA = self.k_steps_mma
        N_TILES = self.tiles
        WARP_PASSES = self.warp_passes

        smem = cutlass.memory.SmemAllocator()
        w2_smem = alloc(smem, Uint8, (STAGES, ROWS, W_PITCH), 128)
        w2s_smem = alloc(smem, Float32, (STAGES, ROWS), 16)
        base_smem = alloc(smem, Uint16, (STAGES, W, BASE_PITCH), 128)
        w1_smem = alloc(smem, Uint8, (W1_PAD, W_PITCH), 128)
        emb_scale_s = alloc(smem, Float32, W1_PAD, 16)
        inv_scale_s = alloc(smem, Float32, W1_PAD, 16)
        temps_s = alloc(smem, Float32, W1_PAD, 16)
        seeds_s = alloc(smem, Int64, W1_PAD, 16)
        base_pos_s = alloc(smem, Int64, W1_PAD, 16)
        prefixes_s = alloc(smem, Uint32, W1_PAD, 16)
        crows_s = alloc(smem, Int32, W1_PAD, 16)
        previous_s = alloc(smem, Int32, W1_PAD, 16)
        best_s = alloc(smem, Uint64, (self.warps, W), 16)

        total_tiles = (vocab + Int32(ROWS - 1)) // Int32(ROWS)

        # Zero w1_smem and stage static w2(cta) BEFORE PDL wait
        w1_chunks = W1_PAD * W_PITCH // 16
        for c in cutlass.range_constexpr(0, w1_chunks, THREADS):
            idx_c = c + tid
            if idx_c < Int32(w1_chunks):
                store_words(
                    w1_smem.iterator + idx_c * 16, (Uint32(0),) * 4, shared=True
                )

        if cta < total_tiles:
            self.stage_w2(
                w2q,
                w2s,
                w2_smem.iterator,
                w2s_smem.iterator,
                cta * Int32(ROWS),
                vocab,
                tid,
            )
        cute.arch.cp_async_commit_group()

        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()

        launch_ordinal = load_i32_cg(ordinal.iterator)
        parity = launch_ordinal & Int32(1)
        other_parity = Int32(1) - parity

        # Re-arm the other parity (barrier + max_keys)
        if cta == Int32(0):
            if tid == Int32(0):
                store_i32_gpu(bar.iterator + other_parity * Int32(2), Int32(0))
                store_i32_gpu(
                    bar.iterator + other_parity * Int32(2) + Int32(1), Int32(0)
                )
            other_base = max_keys.iterator + Int64(
                other_parity * Int32(MAX_STEPS * MAX_WIDTH * 2)
            )
            reset_elems = Int32(MAX_STEPS * MAX_WIDTH)
            for idx_r in range(tid, reset_elems, THREADS):
                store_key_u64_gpu(
                    other_base + Int64(idx_r * Int32(2)),
                    Uint64(0),
                )

        # Load per-request metadata once into shared memory
        if tid < Int32(W1_PAD):
            anchor = Int32(0)
            crow = Int32(-1)
            temp = Float32(0.0)
            seed = Int64(0)
            bpos = Int64(0)
            if tid < num_reqs:
                anchor = Int32(prev_in[tid])
                req = Int32(idx_map[tid])
                bpos = Int64(pos[tid]) + Int64(DRAFT_NOISE_SALT)
                if req >= Int32(0):
                    temp = Float32(temperature[req])
                    seed = Int64(seeds[req])
                    if cutlass.const_expr(self.has_row_map):
                        crow = Int32(row_map[req])
                    else:
                        crow = req
            previous_s[tid] = min(max(anchor, Int32(0)), w1_rows - Int32(1))
            crows_s[tid] = crow
            temps_s[tid] = temp
            seeds_s[tid] = seed
            base_pos_s[tid] = bpos
            inv_scale_s[tid] = Float32(1.0)

        cute.arch.sync_threads()

        tile_row = warp * 16 + (lane % 8) + 8 * ((lane // 8) % 2)
        a_lane_off = tile_row * W_PITCH + 16 * (lane // 16)
        b_lane_off = (lane % 8) * W_PITCH + 16 * (lane // 8)
        w1_chunks_per_row = RANK // 16
        w_row0 = warp * 16
        lrow0 = w_row0 + group
        lrow1 = lrow0 + 8
        my_row0 = w_row0 + (group - is_odd)

        counter_ptr = bar.iterator + parity * Int32(2)
        epoch_ptr = bar.iterator + parity * Int32(2) + Int32(1)
        parity_keys_ptr = max_keys.iterator + Int64(
            parity * Int32(MAX_STEPS * MAX_WIDTH * 2)
        )

        for step in cutlass.range(k_steps, unroll=1):
            step_keys_ptr = parity_keys_ptr + Int64(step * Int32(MAX_WIDTH * 2))

            # 1. Stage w1q[prev] via L1-cached ld.global.nc.v4 to avoid L2 contention
            #    when multiple batch requests share the same previous token.
            total_w1_chunks = num_reqs * Int32(w1_chunks_per_row)
            for c in range(tid, total_w1_chunks, THREADS):
                r = c // Int32(w1_chunks_per_row)
                j = c % Int32(w1_chunks_per_row)
                tok_id = previous_s[r]
                src = w1q.iterator + Int64(tok_id) * Int64(RANK) + Int64(j * Int32(16))
                dst = w1_smem.iterator + r * Int32(W_PITCH) + j * Int32(16)
                copy_g2s_l1_v4(dst, src)

            if tid < Int32(W1_PAD):
                if tid < num_reqs:
                    tok_id = previous_s[tid]
                    emb_scale_s[tid] = Float32(w1s[tok_id])
                    if cutlass.const_expr(self.calibrate):
                        inv_scale_s[tid] = Float32(
                            inv_scale[Int64(tid) * inv_scale_stride + Int64(step)]
                        )
                    step_seed = seeds_s[tid] ^ (Int64(step) << Int64(32))
                    prefixes_s[tid] = request_prefix(
                        step_seed, base_pos_s[tid] + Int64(step)
                    )
                else:
                    emb_scale_s[tid] = Float32(0.0)
                    prefixes_s[tid] = Uint32(0)

            if (step == Int32(0)) & (cta < total_tiles):
                self.stage_base(
                    base,
                    base_smem.iterator,
                    cta * Int32(ROWS),
                    step,
                    num_reqs,
                    vocab,
                    base_stride0,
                    base_stride1,
                    tid,
                )
                cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            # Running per-thread argmax + request-scoped lower bound
            best_val = cute.make_rmem_tensor(WARP_PASSES, Float32)
            best_idx = cute.make_rmem_tensor(WARP_PASSES, Int32)
            prune_th = cute.make_rmem_tensor(WARP_PASSES, Float32)
            for p in cutlass.range_constexpr(WARP_PASSES):
                best_val[p] = Float32(float("-inf"))
                best_idx[p] = Int32(-1)
                prune_th[p] = Float32(float("-inf"))

            step_cache_off = Int64(step) * cache_stride1
            cache_aligned = ((cache_stride0 & Int64(7)) == Int64(0)) & (
                (cache_stride1 & Int64(7)) == Int64(0)
            )

            # 2. Pure static strided vocab-tile loop (single CTA bar.sync per tile)
            cur_tile = cta
            buf = Int32(0)
            iter_i = Int32(0)
            while cur_tile < total_tiles:
                next_tile = cur_tile + num_ctas
                next_buf = Int32(0)
                if cutlass.const_expr(STAGES == 2):
                    next_buf = Int32(1) - buf
                    if next_tile < total_tiles:
                        next_first = next_tile * Int32(ROWS)
                        self.stage_w2(
                            w2q,
                            w2s,
                            w2_smem.iterator + next_buf * Int32(ROWS * W_PITCH),
                            w2s_smem.iterator + next_buf * Int32(ROWS),
                            next_first,
                            vocab,
                            tid,
                        )
                        self.stage_base(
                            base,
                            base_smem.iterator + next_buf * Int32(W * BASE_PITCH),
                            next_first,
                            step,
                            num_reqs,
                            vocab,
                            base_stride0,
                            base_stride1,
                            tid,
                        )
                        cute.arch.cp_async_commit_group()
                else:
                    if iter_i > Int32(0):
                        self.stage_w2(
                            w2q,
                            w2s,
                            w2_smem.iterator,
                            w2s_smem.iterator,
                            cur_tile * Int32(ROWS),
                            vocab,
                            tid,
                        )
                        self.stage_base(
                            base,
                            base_smem.iterator,
                            cur_tile * Int32(ROWS),
                            step,
                            num_reqs,
                            vocab,
                            base_stride0,
                            base_stride1,
                            tid,
                        )
                        cute.arch.cp_async_commit_group()
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.sync_threads()

                first = cur_tile * Int32(ROWS)
                a_tile_ptr = w2_smem.iterator + buf * Int32(ROWS * W_PITCH) + a_lane_off
                base_buf_ptr = base_smem.iterator + buf * Int32(W * BASE_PITCH)
                ws0 = w2s_smem[buf, lrow0]
                ws1 = w2s_smem[buf, lrow1]
                full_tile = first + Int32(ROWS) <= vocab

                # 2a + 2b: Specialized MMA + epilogue + warp-local scoring per width
                if cutlass.const_expr(W == 1):
                    # Lean B=1 path: no transpose, straight-line Gumbel
                    acc0 = Float32(0.0)
                    acc1 = Float32(0.0)
                    acc2 = Float32(0.0)
                    acc3 = Float32(0.0)
                    for q in cutlass.range_constexpr(K_MMA // 2):
                        a0 = ldmatrix(a_tile_ptr + 64 * q)
                        a1 = ldmatrix(a_tile_ptr + 64 * q + 32)
                        b_f = ldmatrix(w1_smem.iterator + b_lane_off + 64 * q)
                        acc0, acc1, acc2, acc3 = mma(
                            a0, (b_f[0], b_f[1]), (acc0, acc1, acc2, acc3), fp8=True
                        )
                        acc0, acc1, acc2, acc3 = mma(
                            a1, (b_f[2], b_f[3]), (acc0, acc1, acc2, acc3), fp8=True
                        )
                    if quarter == Int32(0):
                        es0 = emb_scale_s[0]
                        rb0, rb2 = mul2((acc0, acc2), (es0, es0))
                        rb0, rb2 = mul2((rb0, rb2), (ws0, ws1))
                        p0 = base_buf_ptr + lrow0
                        p1 = p0 + Int32(8)
                        bp = pack_u16x2(ld_shared_u16(p0), ld_shared_u16(p1))
                        lp = add_bf16x2(bp, bf16x2(rb0, rb2))
                        if cutlass.const_expr(self.calibrate):
                            inv0 = inv_scale_s[0]
                            f0, f2 = unpack_bf16(lp)
                            c0, c2 = mul2((f0, f2), (inv0, inv0))
                            lp = bf16x2(c0, c2)
                        st_shared_u16(p0, Uint16(lp & Uint32(0xFFFF)))
                        st_shared_u16(p1, Uint16(lp >> 16))
                    syncwarp()
                    if full_tile & cache_aligned:
                        if lane < Int32(2):
                            crow = crows_s[0]
                            if crow >= Int32(0):
                                c_col = Int32(w_row0) + lane * Int32(8)
                                words = load_words(
                                    base_buf_ptr + c_col, count=4, shared=True
                                )
                                dst = (
                                    cache.iterator
                                    + Int64(crow) * cache_stride0
                                    + step_cache_off
                                    + Int64(first + c_col)
                                )
                                store_words_cs(dst, words)
                    else:
                        if lane < Int32(16):
                            c_col = Int32(w_row0) + lane
                            vc = first + c_col
                            if vc < vocab:
                                crow = crows_s[0]
                                if crow >= Int32(0):
                                    store_u16_cs(
                                        cache.iterator
                                        + Int64(crow) * cache_stride0
                                        + step_cache_off
                                        + Int64(vc),
                                        base_smem[buf, 0, c_col],
                                    )
                    if lane < Int32(16):
                        col0 = Int32(w_row0) + lane
                        v0 = first + col0
                        if v0 < vocab:
                            u0 = ld_shared_u16(base_buf_ptr + col0)
                            l0 = bits_float(Uint32(u0) << 16)
                            t_val = temps_s[0]
                            sc = l0
                            if t_val != Float32(0.0):
                                if t_val != Float32(1.0):
                                    sc = div_full(l0, t_val)
                                h0, _ = murmur_and_ub(prefixes_s[0], v0)
                                sc = sub_f32(sc, gumbel_log_from_hash(h0))
                            bv, bi = update_best_mono(best_val[0], best_idx[0], sc, v0)
                            best_val[0], best_idx[0] = bv, bi
                elif cutlass.const_expr(W >= 32):
                    # Single-pass K-outer/N-inner MMA (loads A once, <= 128 regs)
                    acc = cute.make_rmem_tensor((N_TILES, 4), Float32)
                    for t in cutlass.range_constexpr(N_TILES):
                        for r_i in cutlass.range_constexpr(4):
                            acc[t, r_i] = Float32(0.0)
                    for q in cutlass.range_constexpr(K_MMA // 2):
                        a0 = ldmatrix(a_tile_ptr + 64 * q)
                        a1 = ldmatrix(a_tile_ptr + 64 * q + 32)
                        for t in cutlass.range_constexpr(N_TILES):
                            b_f = ldmatrix(
                                w1_smem.iterator
                                + (8 * t) * W_PITCH
                                + b_lane_off
                                + 64 * q
                            )
                            c0, c1, c2, c3 = mma(
                                a0,
                                (b_f[0], b_f[1]),
                                (acc[t, 0], acc[t, 1], acc[t, 2], acc[t, 3]),
                                fp8=True,
                            )
                            c0, c1, c2, c3 = mma(
                                a1, (b_f[2], b_f[3]), (c0, c1, c2, c3), fp8=True
                            )
                            acc[t, 0], acc[t, 1], acc[t, 2], acc[t, 3] = c0, c1, c2, c3
                    for t in cutlass.range_constexpr(N_TILES):
                        self.write_logits_tile(
                            acc[t, 0],
                            acc[t, 1],
                            acc[t, 2],
                            acc[t, 3],
                            ws0,
                            ws1,
                            base_buf_ptr,
                            emb_scale_s,
                            inv_scale_s,
                            Int32(8 * t + 2 * quarter),
                            Int32(8 * t + 2 * quarter + 1),
                            Int32(8 * t + 2 * quarter) + is_odd,
                            Int32(my_row0),
                            is_odd,
                            num_reqs,
                        )
                    syncwarp()
                    req_base = lane // Int32(2)
                    j_w = lane & Int32(1)
                    col0 = Int32(w_row0) + j_w * Int32(8)
                    v_base = first + col0
                    for p in cutlass.range_constexpr(WARP_PASSES):
                        self.process_warp_pass_w16(
                            p,
                            req_base + Int32(16 * p),
                            col0,
                            v_base,
                            base_buf_ptr,
                            base_smem,
                            buf,
                            cache,
                            crows_s,
                            temps_s,
                            prefixes_s,
                            step_keys_ptr,
                            cache_stride0,
                            step_cache_off,
                            cache_aligned,
                            full_tile,
                            num_reqs,
                            vocab,
                            iter_i,
                            warp,
                            j_w,
                            cta,
                            best_val,
                            best_idx,
                            prune_th,
                        )
                else:
                    # W in (4, 8, 16): single-pass K-outer / N-inner MMA
                    if cutlass.const_expr(N_TILES == 1):
                        acc0 = Float32(0.0)
                        acc1 = Float32(0.0)
                        acc2 = Float32(0.0)
                        acc3 = Float32(0.0)
                        for q in cutlass.range_constexpr(K_MMA // 2):
                            a0 = ldmatrix(a_tile_ptr + 64 * q)
                            a1 = ldmatrix(a_tile_ptr + 64 * q + 32)
                            b_f = ldmatrix(w1_smem.iterator + b_lane_off + 64 * q)
                            acc0, acc1, acc2, acc3 = mma(
                                a0, (b_f[0], b_f[1]), (acc0, acc1, acc2, acc3), fp8=True
                            )
                            acc0, acc1, acc2, acc3 = mma(
                                a1, (b_f[2], b_f[3]), (acc0, acc1, acc2, acc3), fp8=True
                            )
                        self.write_logits_tile(
                            acc0,
                            acc1,
                            acc2,
                            acc3,
                            ws0,
                            ws1,
                            base_buf_ptr,
                            emb_scale_s,
                            inv_scale_s,
                            Int32(2 * quarter),
                            Int32(2 * quarter + 1),
                            Int32(2 * quarter) + is_odd,
                            Int32(my_row0),
                            is_odd,
                            num_reqs,
                        )
                    else:
                        acc = cute.make_rmem_tensor((2, 4), Float32)
                        for t in cutlass.range_constexpr(2):
                            for r_i in cutlass.range_constexpr(4):
                                acc[t, r_i] = Float32(0.0)
                        for q in cutlass.range_constexpr(K_MMA // 2):
                            a0 = ldmatrix(a_tile_ptr + 64 * q)
                            a1 = ldmatrix(a_tile_ptr + 64 * q + 32)
                            b0 = ldmatrix(w1_smem.iterator + b_lane_off + 64 * q)
                            b1 = ldmatrix(
                                w1_smem.iterator + 8 * W_PITCH + b_lane_off + 64 * q
                            )
                            c0, c1, c2, c3 = mma(
                                a0,
                                (b0[0], b0[1]),
                                (acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3]),
                                fp8=True,
                            )
                            c0, c1, c2, c3 = mma(
                                a1, (b0[2], b0[3]), (c0, c1, c2, c3), fp8=True
                            )
                            acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3] = c0, c1, c2, c3
                            d0, d1, d2, d3 = mma(
                                a0,
                                (b1[0], b1[1]),
                                (acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3]),
                                fp8=True,
                            )
                            d0, d1, d2, d3 = mma(
                                a1, (b1[2], b1[3]), (d0, d1, d2, d3), fp8=True
                            )
                            acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3] = d0, d1, d2, d3
                        for t in cutlass.range_constexpr(2):
                            self.write_logits_tile(
                                acc[t, 0],
                                acc[t, 1],
                                acc[t, 2],
                                acc[t, 3],
                                ws0,
                                ws1,
                                base_buf_ptr,
                                emb_scale_s,
                                inv_scale_s,
                                Int32(8 * t + 2 * quarter),
                                Int32(8 * t + 2 * quarter + 1),
                                Int32(8 * t + 2 * quarter) + is_odd,
                                Int32(my_row0),
                                is_odd,
                                num_reqs,
                            )
                    syncwarp()

                    if cutlass.const_expr(W == 16):
                        req_base = lane // Int32(2)
                        j_w = lane & Int32(1)
                        col0 = Int32(w_row0) + j_w * Int32(8)
                        v_base = first + col0
                        self.process_warp_pass_w16(
                            0,
                            req_base,
                            col0,
                            v_base,
                            base_buf_ptr,
                            base_smem,
                            buf,
                            cache,
                            crows_s,
                            temps_s,
                            prefixes_s,
                            step_keys_ptr,
                            cache_stride0,
                            step_cache_off,
                            cache_aligned,
                            full_tile,
                            num_reqs,
                            vocab,
                            iter_i,
                            warp,
                            j_w,
                            cta,
                            best_val,
                            best_idx,
                            prune_th,
                        )
                    elif cutlass.const_expr(W == 8):
                        if full_tile & cache_aligned:
                            if lane < num_reqs * Int32(2):
                                c_req = lane // Int32(2)
                                c_j = lane & Int32(1)
                                crow = crows_s[c_req]
                                if crow >= Int32(0):
                                    c_col = Int32(w_row0) + c_j * Int32(8)
                                    words = load_words(
                                        base_buf_ptr
                                        + c_req * Int32(BASE_PITCH)
                                        + c_col,
                                        count=4,
                                        shared=True,
                                    )
                                    dst = (
                                        cache.iterator
                                        + Int64(crow) * cache_stride0
                                        + step_cache_off
                                        + Int64(first + c_col)
                                    )
                                    store_words_cs(dst, words)
                        else:
                            for c_e in range(lane, num_reqs * Int32(16), 32):
                                c_req = c_e // Int32(16)
                                c_col = Int32(w_row0) + (c_e % Int32(16))
                                vc = first + c_col
                                if vc < vocab:
                                    crow = crows_s[c_req]
                                    if crow >= Int32(0):
                                        store_u16_cs(
                                            cache.iterator
                                            + Int64(crow) * cache_stride0
                                            + step_cache_off
                                            + Int64(vc),
                                            base_smem[buf, c_req, c_col],
                                        )
                        req_id = lane // Int32(4)
                        j_w = lane & Int32(3)
                        if req_id < num_reqs:
                            col0 = Int32(w_row0) + j_w * Int32(4)
                            w2 = load_words(
                                base_buf_ptr + req_id * Int32(BASE_PITCH) + col0,
                                count=2,
                                shared=True,
                            )
                            t_val = temps_s[req_id]
                            pref = prefixes_s[req_id]
                            bv, bi, pth = best_val[0], best_idx[0], prune_th[0]
                            if ((iter_i == Int32(1)) | (iter_i == Int32(2))) & (
                                t_val != Float32(0.0)
                            ):
                                gk = load_key_u64_gpu(
                                    step_keys_ptr + Int64(req_id * Int32(2))
                                )
                                glb = key_to_lower_bound_f32(gk)
                                if glb > pth:
                                    pth = glb
                            v0 = first + col0
                            bv, bi = self.score_words2(
                                w2, t_val, pref, v0, bv, bi, pth, vocab
                            )
                            best_val[0], best_idx[0] = bv, bi
                            if bv > pth:
                                pth = bv
                            if (
                                (iter_i == Int32(0))
                                & (t_val != Float32(0.0))
                                & (warp == Int32(0))
                                & (j_w == Int32(0))
                                & ((cta & Int32(1)) == Int32(0))
                                & (bi >= Int32(0))
                            ):
                                red_max_u64(
                                    step_keys_ptr + Int64(req_id * Int32(2)),
                                    pack_key_f32(bv, bi),
                                )
                            prune_th[0] = pth
                    else:
                        # W == 4
                        if full_tile & cache_aligned:
                            if lane < num_reqs * Int32(2):
                                c_req = lane // Int32(2)
                                c_j = lane & Int32(1)
                                crow = crows_s[c_req]
                                if crow >= Int32(0):
                                    c_col = Int32(w_row0) + c_j * Int32(8)
                                    words = load_words(
                                        base_buf_ptr
                                        + c_req * Int32(BASE_PITCH)
                                        + c_col,
                                        count=4,
                                        shared=True,
                                    )
                                    dst = (
                                        cache.iterator
                                        + Int64(crow) * cache_stride0
                                        + step_cache_off
                                        + Int64(first + c_col)
                                    )
                                    store_words_cs(dst, words)
                        else:
                            for c_e in range(lane, num_reqs * Int32(16), 32):
                                c_req = c_e // Int32(16)
                                c_col = Int32(w_row0) + (c_e % Int32(16))
                                vc = first + c_col
                                if vc < vocab:
                                    crow = crows_s[c_req]
                                    if crow >= Int32(0):
                                        store_u16_cs(
                                            cache.iterator
                                            + Int64(crow) * cache_stride0
                                            + step_cache_off
                                            + Int64(vc),
                                            base_smem[buf, c_req, c_col],
                                        )
                        req_id = lane // Int32(8)
                        j_w = lane & Int32(7)
                        if req_id < num_reqs:
                            col0 = Int32(w_row0) + j_w * Int32(2)
                            w1_pair = load_words(
                                base_buf_ptr + req_id * Int32(BASE_PITCH) + col0,
                                count=1,
                                shared=True,
                            )[0]
                            t_val = temps_s[req_id]
                            pref = prefixes_s[req_id]
                            bv, bi, pth = best_val[0], best_idx[0], prune_th[0]
                            v0 = first + col0
                            bv, bi = self.score_word1(
                                w1_pair, t_val, pref, v0, bv, bi, pth, vocab
                            )
                            best_val[0], best_idx[0] = bv, bi
                            if bv > pth:
                                pth = bv
                            prune_th[0] = pth

                # Single CTA sync per tile: wait for next_buf cp.async & release buf
                if cutlass.const_expr(STAGES == 2):  # noqa: SIM102
                    if next_tile < total_tiles:
                        cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

                cur_tile = next_tile
                buf = next_buf
                iter_i = iter_i + Int32(1)

            # 3. Unified warp -> CTA reduction -> 1 red_max_u64 per request per CTA
            if cutlass.const_expr(W >= 16):
                req_base = lane // Int32(2)
                j_w = lane & Int32(1)
                for p in cutlass.range_constexpr(WARP_PASSES):
                    req_id = req_base + Int32(16 * p)
                    k_val = Uint64(0)
                    if best_idx[p] >= Int32(0):
                        k_val = pack_key_f32(best_val[p], best_idx[p])
                    k_val = shuffle_max(k_val, 1)
                    if j_w == Int32(0):
                        best_s[warp, req_id] = k_val
            elif cutlass.const_expr(W == 8):
                req_id = lane // Int32(4)
                j_w = lane & Int32(3)
                k_val = Uint64(0)
                if best_idx[0] >= Int32(0):
                    k_val = pack_key_f32(best_val[0], best_idx[0])
                k_val = shuffle_max(k_val, 2)
                k_val = shuffle_max(k_val, 1)
                if j_w == Int32(0):
                    best_s[warp, req_id] = k_val
            elif cutlass.const_expr(W == 4):
                req_id = lane // Int32(8)
                j_w = lane & Int32(7)
                k_val = Uint64(0)
                if best_idx[0] >= Int32(0):
                    k_val = pack_key_f32(best_val[0], best_idx[0])
                k_val = shuffle_max(k_val, 4)
                k_val = shuffle_max(k_val, 2)
                k_val = shuffle_max(k_val, 1)
                if j_w == Int32(0):
                    best_s[warp, req_id] = k_val
            else:
                k_val = Uint64(0)
                if best_idx[0] >= Int32(0):
                    k_val = pack_key_f32(best_val[0], best_idx[0])
                for off in (8, 4, 2, 1):
                    k_val = shuffle_max(k_val, off)
                if lane == Int32(0):
                    best_s[warp, 0] = k_val

            cute.arch.sync_threads()

            if tid < num_reqs:
                mv = best_s[0, tid]
                for w_i in cutlass.range_constexpr(1, self.warps):
                    cand = best_s[w_i, tid]
                    if cand > mv:
                        mv = cand
                if mv != Uint64(0):
                    red_max_u64(step_keys_ptr + Int64(tid * Int32(2)), mv)

            # Overlap step+1's first static tile (w2 + base) WITH the GPU barrier!
            next_step = step + Int32(1)
            if (next_step < k_steps) & (cta < total_tiles):
                self.stage_w2(
                    w2q,
                    w2s,
                    w2_smem.iterator,
                    w2s_smem.iterator,
                    cta * Int32(ROWS),
                    vocab,
                    tid,
                )
                self.stage_base(
                    base,
                    base_smem.iterator,
                    cta * Int32(ROWS),
                    next_step,
                    num_reqs,
                    vocab,
                    base_stride0,
                    base_stride1,
                    tid,
                )
                cute.arch.cp_async_commit_group()

            cute.arch.sync_threads()

            # 4. GPU-scope grid barrier
            last_arr = (step + Int32(1)) * num_ctas - Int32(1)
            target_epoch = step + Int32(1)
            grid_barrier_lane0(counter_ptr, epoch_ptr, last_arr, target_epoch)
            cute.arch.sync_threads()

            # 5. Read winning tokens, write draft_tokens[:, step], update previous_s
            if tid < num_reqs:
                win_key = load_key_u64_gpu(step_keys_ptr + Int64(tid * Int32(2)))
                win_tok = Int32(0)
                if win_key != Uint64(0):
                    win_tok = Int32(Uint32(0xFFFFFFFF) - Uint32(win_key))
                if cta == Int32(0):
                    tokens[Int64(tid) * tokens_stride + Int64(step)] = Int64(win_tok)
                previous_s[tid] = min(max(win_tok, Int32(0)), w1_rows - Int32(1))

            cute.arch.sync_threads()

        # Advance launch ordinal for next CUDA graph replay
        if (cta == Int32(0)) & (tid == Int32(0)):
            store_i32_gpu(ordinal.iterator, launch_ordinal + Int32(1))

        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# Compilation, hardware occupancy inspection & runner wrapper
# ---------------------------------------------------------------------------


def _width_for_rows(num_rows: int) -> int:
    for w in (1, 4, 8, 16, 32, 64):
        if num_rows <= w:
            return w
    raise ValueError(f"CuTeDSLFp8Markov supports num_rows <= 64, got {num_rows}")


def _default_tile_config(width: int) -> tuple[int, int]:
    """Return `(warps, stages)` tuned for B200 SM100 per width bucket (all 0B spill)."""
    if width >= 32:
        return (4, 1)
    return (4, 2)


def _flat_view(t: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Zero-copy 1D flat view from `storage_offset` for arbitrary strided tensors."""
    v = t if dtype is None else t.view(dtype)
    if v.is_contiguous() and v.numel() <= 0x7FFFFFFF:
        return v.reshape(-1)
    n = v.untyped_storage().nbytes() // v.element_size() - v.storage_offset()
    return torch.as_strided(v, (min(n, 0x7FFFFFFF),), (1,), v.storage_offset())


def _dummy_args(
    vocab: int,
    rank: int,
    width: int,
    k_steps: int,
    device: torch.device,
    idx_dtype: torch.dtype = torch.int32,
):
    prev = torch.zeros(width, dtype=torch.int64, device=device)
    tokens = torch.zeros(width, k_steps, dtype=torch.int64, device=device)
    w1q = torch.zeros(vocab, rank, dtype=torch.float8_e4m3fn, device=device)
    w1s = torch.ones(vocab, dtype=torch.float32, device=device)
    w2q = torch.zeros(vocab, rank, dtype=torch.float8_e4m3fn, device=device)
    w2s = torch.ones(vocab, dtype=torch.float32, device=device)
    base = torch.zeros(width, k_steps, vocab, dtype=torch.bfloat16, device=device)
    cache = torch.zeros(width, k_steps, vocab, dtype=torch.bfloat16, device=device)
    row_map = torch.zeros(width, dtype=torch.int32, device=device)
    inv_scale = torch.ones(width, k_steps, dtype=torch.float32, device=device)
    idx_map = torch.arange(width, dtype=idx_dtype, device=device)
    pos = torch.zeros(width, dtype=torch.int64, device=device)
    temp = torch.ones(width, dtype=torch.float32, device=device)
    seeds = torch.zeros(width, dtype=torch.int64, device=device)
    ordinal = torch.zeros(1, dtype=torch.int32, device=device)
    bar = torch.zeros(4, dtype=torch.int32, device=device)
    max_keys = torch.zeros(
        2 * MAX_STEPS * MAX_WIDTH * 2, dtype=torch.int32, device=device
    )
    return (
        prev,
        tokens,
        w1q,
        w1s,
        w2q,
        w2s,
        base,
        cache,
        row_map,
        inv_scale,
        idx_map,
        pos,
        temp,
        seeds,
        ordinal,
        bar,
        max_keys,
    )


def _pack_cute_args(
    prev,
    tokens,
    w1q,
    w1s,
    w2q,
    w2s,
    base,
    cache,
    row_map,
    inv_scale,
    idx_map,
    pos,
    temp,
    seeds,
    ordinal,
    bar,
    max_keys,
    *,
    num_reqs: int,
    vocab: int,
    w1_rows: int,
    k_steps: int,
    num_ctas: int,
    stream,
):
    return (
        dynamic_view(prev, 16),
        dynamic_view(_flat_view(tokens), 8),
        dynamic_view(_flat_view(w1q, torch.uint8), 16),
        dynamic_view(w1s, 16),
        dynamic_view(_flat_view(w2q, torch.uint8), 16),
        dynamic_view(w2s, 16),
        dynamic_view(_flat_view(base, torch.uint16), 16),
        dynamic_view(_flat_view(cache, torch.uint16), 16),
        dynamic_view(row_map, 16),
        dynamic_view(_flat_view(inv_scale), 4),
        dynamic_view(idx_map, 1),
        dynamic_view(pos, 16),
        dynamic_view(temp, 16),
        dynamic_view(seeds, 16),
        dynamic_view(ordinal, 16),
        dynamic_view(bar, 16),
        dynamic_view(max_keys, 16),
        Int32(num_reqs),
        Int32(vocab),
        Int32(w1_rows),
        Int32(k_steps),
        Int32(num_ctas),
        Int64(tokens.stride(0)),
        Int64(base.stride(0)),
        Int64(base.stride(1)),
        Int64(cache.stride(0)),
        Int64(cache.stride(1)),
        Int64(inv_scale.stride(0)),
        stream,
    )


def inspect_compiled_kernel(
    compiled, kernel: PersistentFp8Markov, compile_args=None
) -> dict[str, int]:
    """Query CUDA driver for register count, local spill, SMEM, and blocks/SM."""
    import cuda.bindings.driver as cuda

    info = {
        "num_regs": -1,
        "local_bytes": -1,
        "smem_bytes": kernel.smem_bytes(),
        "blocks_per_sm": 2,
    }
    try:
        lib = compiled.library
    except Exception:
        lib = None
    if lib is None and compile_args is not None:
        probe = cute.compile(kernel, *compile_args)
        try:
            lib = probe.library
        except Exception:
            lib = None
    if lib is None:
        return info
    err, kernels = cuda.cuLibraryEnumerateKernels(1, lib)
    if err != cuda.CUresult.CUDA_SUCCESS or not kernels:
        return info
    err, fn = cuda.cuKernelGetFunction(kernels[0])
    if err != cuda.CUresult.CUDA_SUCCESS:
        return info
    err, regs = cuda.cuFuncGetAttribute(
        cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, fn
    )
    if err == cuda.CUresult.CUDA_SUCCESS:
        info["num_regs"] = int(regs)
    err, loc = cuda.cuFuncGetAttribute(
        cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn
    )
    if err == cuda.CUresult.CUDA_SUCCESS:
        info["local_bytes"] = int(loc)
    smem = kernel.smem_bytes()
    err, bps = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
        fn, kernel.threads, smem
    )
    if err == cuda.CUresult.CUDA_SUCCESS and bps > 0:
        info["blocks_per_sm"] = int(bps)
    return info


class CuTeDSLFp8Markov:
    """Drop-in single-launch persistent CuTeDSL runner matching `Fp8FusedMarkov.run`."""

    def __init__(
        self,
        vocab: int,
        rank: int,
        device: torch.device,
        *,
        warps: int | None = None,
        stages: int | None = None,
        pdl: bool = True,
        ctas_per_sm: int | None = None,
    ):
        self.vocab = vocab
        self.rank = rank
        self.device = torch.device(device)
        self.warps_override = warps
        self.stages_override = stages
        self.pdl = pdl
        self.ctas_per_sm_override = ctas_per_sm
        self.sm_count = torch.cuda.get_device_properties(
            self.device
        ).multi_processor_count

        # Persistent double-buffered GPU scratch (zero host resets during graph replay)
        self._ordinal = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.ordinal = self._ordinal
        self._bar = torch.zeros(4, dtype=torch.int32, device=self.device)
        self._max_keys = torch.zeros(
            2 * MAX_STEPS * MAX_WIDTH * 2, dtype=torch.int32, device=self.device
        )
        self._dummy_row_map = torch.zeros(1, dtype=torch.int32, device=self.device)
        self._dummy_inv_scale = torch.ones(
            1, 1, dtype=torch.float32, device=self.device
        )

        # Cache: (width, calibrate, has_row_map, idx_dtype) ->
        # (compiled_fn, kernel_obj, num_ctas, stats)
        self._compiled: dict[tuple[int, bool, bool, torch.dtype], tuple] = {}

    def _get_or_compile(
        self,
        width: int,
        calibrate: bool,
        has_row_map: bool,
        idx_dtype: torch.dtype = torch.int32,
    ) -> tuple:
        key = (width, calibrate, has_row_map, idx_dtype)
        if key in self._compiled:
            return self._compiled[key]

        def_w, def_s = _default_tile_config(width)
        warps = def_w if self.warps_override is None else self.warps_override
        stages = def_s if self.stages_override is None else self.stages_override

        kernel = PersistentFp8Markov(
            width=width,
            rank=self.rank,
            warps=warps,
            stages=stages,
            calibrate=calibrate,
            has_row_map=has_row_map,
            pdl=self.pdl,
        )
        tensors = _dummy_args(
            vocab=max(self.vocab, kernel.rows),
            rank=self.rank,
            width=width,
            k_steps=1,
            device=self.device,
            idx_dtype=idx_dtype,
        )
        compile_args = _pack_cute_args(
            *tensors,
            num_reqs=width,
            vocab=self.vocab,
            w1_rows=self.vocab,
            k_steps=1,
            num_ctas=self.sm_count,
            stream=launch_stream(self.device),
        )
        compiled = cute.compile(kernel, *compile_args, options="--enable-tvm-ffi")
        stats = inspect_compiled_kernel(compiled, kernel, compile_args=compile_args)
        bps = (
            self.ctas_per_sm_override
            if self.ctas_per_sm_override is not None
            else stats["blocks_per_sm"]
        )
        max_tiles = (self.vocab + kernel.rows - 1) // kernel.rows
        num_ctas = min(self.sm_count * max(1, bps), max_tiles)
        entry = (compiled, kernel, num_ctas, stats)
        self._compiled[key] = entry
        return entry

    def compile(
        self,
        widths: tuple[int, ...] = (1, 4, 8, 16, 32),
        calibrate: bool = True,
        has_row_map: bool = False,
    ) -> dict[int, dict[str, int]]:
        """Pre-compile kernels ahead of CUDA graph capture and return stats."""
        out = {}
        for w in widths:
            _, _, num_ctas, stats = self._get_or_compile(w, calibrate, has_row_map)
            out[w] = {**stats, "num_ctas": num_ctas}
        return out

    def stats(
        self, num_rows: int, calibrate: bool = True, has_row_map: bool = False
    ) -> dict[str, int]:
        w = _width_for_rows(num_rows)
        _, _, num_ctas, st = self._get_or_compile(w, calibrate, has_row_map)
        return {**st, "num_ctas": num_ctas}

    def run(
        self,
        num_rows: int,
        prev_in: torch.Tensor,
        base_logits: torch.Tensor,
        markov_w1: tuple[torch.Tensor, torch.Tensor],
        markov_w2: tuple[torch.Tensor, torch.Tensor],
        cache: torch.Tensor,
        row_mapping: torch.Tensor | None,
        idx_mapping: torch.Tensor,
        pos: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        draft_tokens: torch.Tensor,
        inv_scale: torch.Tensor | None = None,
    ) -> None:
        if num_rows == 0:
            return
        k_steps = base_logits.shape[1]
        assert 1 <= k_steps <= MAX_STEPS, f"k_steps={k_steps} > MAX_STEPS={MAX_STEPS}"
        w1q, w1s = markov_w1
        w2q, w2s = markov_w2
        width = _width_for_rows(num_rows)
        calibrate = inv_scale is not None
        has_row_map = row_mapping is not None

        idx_map = (
            idx_mapping
            if idx_mapping.dtype in (torch.int32, torch.int64)
            else idx_mapping.to(torch.int32)
        )
        compiled, _, num_ctas, _ = self._get_or_compile(
            width, calibrate, has_row_map, idx_map.dtype
        )
        rmap = row_mapping if row_mapping is not None else self._dummy_row_map
        if rmap.dtype != torch.int32:
            rmap = rmap.to(torch.int32)
        prev_i64 = prev_in if prev_in.dtype == torch.int64 else prev_in.to(torch.int64)
        pos_i64 = pos if pos.dtype == torch.int64 else pos.to(torch.int64)
        seeds_i64 = seeds if seeds.dtype == torch.int64 else seeds.to(torch.int64)
        temp_f32 = (
            temperature
            if temperature.dtype == torch.float32
            else temperature.to(torch.float32)
        )
        iscale = inv_scale if inv_scale is not None else self._dummy_inv_scale
        if iscale.dtype != torch.float32:
            iscale = iscale.to(torch.float32)

        compiled(
            prev_i64,
            _flat_view(draft_tokens),
            _flat_view(w1q, torch.uint8),
            w1s.reshape(-1),
            _flat_view(w2q, torch.uint8),
            w2s.reshape(-1),
            _flat_view(base_logits, torch.uint16),
            _flat_view(cache, torch.uint16),
            rmap,
            _flat_view(iscale),
            idx_map,
            pos_i64,
            temp_f32,
            seeds_i64,
            self._ordinal,
            self._bar,
            self._max_keys,
            Int32(num_rows),
            Int32(self.vocab),
            Int32(w1q.shape[0]),
            Int32(k_steps),
            Int32(num_ctas),
            Int64(draft_tokens.stride(0)),
            Int64(base_logits.stride(0)),
            Int64(base_logits.stride(1)),
            Int64(cache.stride(0)),
            Int64(cache.stride(1)),
            Int64(iscale.stride(0)),
            launch_stream(self.device),
        )


# ---------------------------------------------------------------------------
# High-B (B > 16) SM100 tcgen05 Two-Stage FP8 Markov Kernel
# ---------------------------------------------------------------------------

_HB_ROWS_TCGEN = 128
_HB_RANK_FIXED = 256
_HB_N_TILE = 32
_HB_EPI_PITCH = 136
_HB_K_BLOCK_BYTES = _HB_ROWS_TCGEN * 128
_HB_SDESC_K = ((0 >> 4) << 16) | ((1024 >> 4) << 32) | (1 << 46) | (2 << 61)
_HB_LOG2E_F32 = 1.4426950408889634


@asm((Uint32, Uint32, Uint32, Uint32), pure=False)
def _hb_ld_evict_first_v4(ptr):
    code = (
        "{.reg .b64 p;"
        "createpolicy.fractional.L2::evict_first.b64 p, 1.0;"
        "ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.b32 "
        "{$0,$1,$2,$3}, [$4], p;}"
    )
    return code, "=r,=r,=r,=r,l", (ptr.toint(),)


@asm(Uint16, pure=True)
def _hb_cvt_rn_bf16(val):
    return "cvt.rn.bf16.f32 $0, $1;", "=h,f", (Float32(val),)


@asm(Float32, pure=True)
def _hb_ex2_approx_ftz(x):
    return "ex2.approx.ftz.f32 $0, $1;", "=f,f", (Float32(x),)


@asm(Float32, pure=True)
def _hb_words4_max_f32(w0, w1, w2, w3):
    code = (
        "{.reg .b32 m01, m23, m, f0, f1;"
        "max.NaN.bf16x2 m01, $1, $2;"
        "max.NaN.bf16x2 m23, $3, $4;"
        "max.NaN.bf16x2 m, m01, m23;"
        "shl.b32 f0, m, 16;"
        "and.b32 f1, m, 0xFFFF0000;"
        "max.NaN.f32 $0, f0, f1;}"
    )
    return code, "=f,r,r,r,r", (Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3))


@asm(Float32, pure=False)
def _hb_shfl_bfly_f32(val, offset):
    return (
        "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
        "=f,f,r",
        (Float32(val), Int32(offset)),
    )


@asm(Int32, pure=False)
def _hb_shfl_bfly_i32(val, offset):
    return (
        "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
        "=r,r,r",
        (Int32(val), Int32(offset)),
    )


@dsl_user_op
def _hb_mma_f8_cta1(
    d_tmem: Int32,
    adesc: Uint64,
    bdesc: Uint64,
    idesc: Uint32,
    accumulate: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(d_tmem).ir_value(loc=loc, ip=ip),
            Uint64(adesc).ir_value(loc=loc, ip=ip),
            Uint64(bdesc).ir_value(loc=loc, ip=ip),
            Uint32(idesc).ir_value(loc=loc, ip=ip),
            Int32(accumulate).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, $4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f8f6f4 [$0], $1, $2, $3, p;\n\t}",
        "r,l,l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _hb_online_stats_words4(
    w0: Uint32,
    w1: Uint32,
    w2: Uint32,
    w3: Uint32,
    v_base: Int32,
    inv_t: Float32,
    inv_t_l2: Float32,
    is_greedy: cutlass.Boolean,
    acc_m: Float32,
    acc_s: Float32,
    acc_i: Int32,
    vocab: Int32,
    full_tile: cutlass.Boolean,
):
    if is_greedy:
        if full_tile:
            cm = _hb_words4_max_f32(w0, w1, w2, w3)
            if (cm >= acc_m) | (cm != cm):
                for j, w in ((0, w0), (2, w1), (4, w2), (6, w3)):
                    f0, f1 = unpack_bf16(w)
                    v0 = v_base + Int32(j)
                    v1 = v0 + Int32(1)
                    if (f0 > acc_m) | ((f0 == acc_m) & (v0 < acc_i)):
                        acc_m = f0
                        acc_i = v0
                    if (f1 > acc_m) | ((f1 == acc_m) & (v1 < acc_i)):
                        acc_m = f1
                        acc_i = v1
        else:
            for j, w in ((0, w0), (2, w1), (4, w2), (6, w3)):
                f0, f1 = unpack_bf16(w)
                v0 = v_base + Int32(j)
                v1 = v0 + Int32(1)
                if (v0 < vocab) & ((f0 > acc_m) | ((f0 == acc_m) & (v0 < acc_i))):
                    acc_m = f0
                    acc_i = v0
                if (v1 < vocab) & ((f1 > acc_m) | ((f1 == acc_m) & (v1 < acc_i))):
                    acc_m = f1
                    acc_i = v1
    else:
        if full_tile:
            cm = _hb_words4_max_f32(w0, w1, w2, w3) * inv_t
            if cm > acc_m:
                acc_s = acc_s * _hb_ex2_approx_ftz(
                    (acc_m - cm) * Float32(_HB_LOG2E_F32)
                )
                acc_m = cm
                acc_i = Int32(0x7FFFFFFF)
                for j, w in ((0, w0), (2, w1), (4, w2), (6, w3)):
                    f0, f1 = unpack_bf16(w)
                    x0 = f0 * inv_t
                    x1 = f1 * inv_t
                    v0 = v_base + Int32(j)
                    v1 = v0 + Int32(1)
                    if (x0 == acc_m) & (v0 < acc_i):
                        acc_i = v0
                    if (x1 == acc_m) & (v1 < acc_i):
                        acc_i = v1
            shift_l2 = acc_m * Float32(_HB_LOG2E_F32)
            for w in (w0, w1, w2, w3):
                f0, f1 = unpack_bf16(w)
                acc_s = acc_s + _hb_ex2_approx_ftz(f0 * inv_t_l2 - shift_l2)
                acc_s = acc_s + _hb_ex2_approx_ftz(f1 * inv_t_l2 - shift_l2)
        else:
            for j, w in ((0, w0), (2, w1), (4, w2), (6, w3)):
                f0, f1 = unpack_bf16(w)
                v0 = v_base + Int32(j)
                v1 = v0 + Int32(1)
                if v0 < vocab:
                    x0 = f0 * inv_t
                    if x0 > acc_m:
                        acc_s = acc_s * _hb_ex2_approx_ftz(
                            (acc_m - x0) * Float32(_HB_LOG2E_F32)
                        ) + Float32(1.0)
                        acc_m = x0
                        acc_i = v0
                    else:
                        acc_s = acc_s + _hb_ex2_approx_ftz(
                            (x0 - acc_m) * Float32(_HB_LOG2E_F32)
                        )
                        if (x0 == acc_m) & (v0 < acc_i):
                            acc_i = v0
                if v1 < vocab:
                    x1 = f1 * inv_t
                    if x1 > acc_m:
                        acc_s = acc_s * _hb_ex2_approx_ftz(
                            (acc_m - x1) * Float32(_HB_LOG2E_F32)
                        ) + Float32(1.0)
                        acc_m = x1
                        acc_i = v1
                    else:
                        acc_s = acc_s + _hb_ex2_approx_ftz(
                            (x1 - acc_m) * Float32(_HB_LOG2E_F32)
                        )
                        if (x1 == acc_m) & (v1 < acc_i):
                            acc_i = v1
    return acc_m, acc_s, acc_i


@cute.jit
def _hb_half_warp_reduce_stats(m: Float32, s: Float32, idx: Int32):
    """4-shuffle reduction across 16 consecutive lanes (zero SMEM, zero barriers)."""
    for off in (8, 4, 2, 1):
        om = _hb_shfl_bfly_f32(m, off)
        os_ = _hb_shfl_bfly_f32(s, off)
        oi = _hb_shfl_bfly_i32(idx, off)
        nm = max(m, om)
        if m == Float32(float("-inf")):
            s = os_
        elif om == Float32(float("-inf")):
            s = s
        else:
            s = s * _hb_ex2_approx_ftz(
                (m - nm) * Float32(_HB_LOG2E_F32)
            ) + os_ * _hb_ex2_approx_ftz((om - nm) * Float32(_HB_LOG2E_F32))
        if (om > m) | ((om == m) & (oi < idx)):
            idx = oi
        m = nm
    return m, s, idx


class Fp8MarkovTcgen05TwoStageKernel:
    """SM100 tcgen05 fused Stage-1 kernel for high-B two-stage FP8 Markov.

    Fuses FP8 dot (`tcgen05.mma.cta_group::1.kind::f8f6f4`, M=128, N=32, K=256)
    + base add + optional calibration + cache writeback + online block-softmax
    statistics `(out_max, out_sum, out_arg)` into a single launch per step,
    overlapping chunk `base` HBM loads with Tensor Core MMA and keeping running
    statistics in registers (4 CTAs/SM, 0B spill).
    """

    def __init__(
        self,
        vb: int = 1024,
        calibrate: bool = True,
        pdl: bool = True,
    ):
        assert vb % _HB_ROWS_TCGEN == 0
        self.n_tile = _HB_N_TILE
        self.vb = vb
        self.tiles_per_chunk = vb // _HB_ROWS_TCGEN
        self.calibrate = calibrate
        self.pdl = pdl
        self.threads = 128
        self.req_pt = self.n_tile // 8  # 4 rows/thread
        self.w1_block_bytes = self.n_tile * 128
        self.tmem_cols = self.n_tile
        self.idesc = (
            (1 << 4)
            | (0 << 7)
            | (0 << 10)
            | ((self.n_tile >> 3) << 17)
            | ((_HB_ROWS_TCGEN >> 4) << 24)
        )

    @cute.jit
    def __call__(
        self,
        prev_in: cute.Tensor,
        w1q: cute.Tensor,
        w1s: cute.Tensor,
        w2q: cute.Tensor,
        w2s: cute.Tensor,
        base: cute.Tensor,
        cache: cute.Tensor,
        inv_scale: cute.Tensor,
        idx_map: cute.Tensor,
        temperature: cute.Tensor,
        out_max: cute.Tensor,
        out_sum: cute.Tensor,
        out_arg: cute.Tensor,
        num_reqs: Int32,
        vocab: Int32,
        w1_rows: Int32,
        step_idx: Int32,
        num_req_blks: Int32,
        nb: Int32,
        base_stride0: Int64,
        base_stride1: Int64,
        cache_stride0: Int64,
        cache_stride1: Int64,
        inv_scale_stride: Int64,
        out_nb_stride: Int64,
        stream,
    ):
        self.kernel(
            (
                prev_in,
                w1q,
                w1s,
                w2q,
                w2s,
                base,
                cache,
                inv_scale,
                idx_map,
                temperature,
                out_max,
                out_sum,
                out_arg,
                num_reqs,
                vocab,
                w1_rows,
                step_idx,
                num_req_blks,
                nb,
                base_stride0,
                base_stride1,
                cache_stride0,
                cache_stride1,
                inv_scale_stride,
                out_nb_stride,
            )
        ).launch(
            grid=(num_req_blks, nb, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.jit
    def stage_w2_swizzled(
        self, w2q, w2s, w2_ptr, w2s_ptr, first: Int32, vocab: Int32, tid: Int32
    ):
        piece = tid & Int32(7)
        row_in_step = tid >> Int32(3)
        if first + Int32(_HB_ROWS_TCGEN) <= vocab:
            for kb in cutlass.range_constexpr(2):
                kb_dst = Int32(kb * _HB_K_BLOCK_BYTES)
                kb_src_col = Int64(kb * 128) + Int64(piece * Int32(16))
                for s in cutlass.range_constexpr(8):
                    r = Int32(s * 16) + row_in_step
                    dst_off = (
                        kb_dst + r * Int32(128) + ((piece ^ (r & Int32(7))) * Int32(16))
                    )
                    src_ptr = (
                        w2q.iterator
                        + Int64(first + r) * Int64(_HB_RANK_FIXED)
                        + kb_src_col
                    )
                    copy_g2s_evict_last(w2_ptr + dst_off, src_ptr)
            if tid < Int32(_HB_ROWS_TCGEN // 4):
                copy_g2s_evict_last(
                    w2s_ptr + tid * Int32(4),
                    w2s.iterator + Int64(first + tid * Int32(4)),
                )
        else:
            last_v = vocab - Int32(1)
            for kb in cutlass.range_constexpr(2):
                kb_dst = Int32(kb * _HB_K_BLOCK_BYTES)
                kb_src_col = Int64(kb * 128) + Int64(piece * Int32(16))
                for s in cutlass.range_constexpr(8):
                    r = Int32(s * 16) + row_in_step
                    vr = min(first + r, last_v)
                    dst_off = (
                        kb_dst + r * Int32(128) + ((piece ^ (r & Int32(7))) * Int32(16))
                    )
                    src_ptr = (
                        w2q.iterator + Int64(vr) * Int64(_HB_RANK_FIXED) + kb_src_col
                    )
                    copy_g2s_evict_last(w2_ptr + dst_off, src_ptr)
            vr_s = min(first + tid, last_v)
            w2s_t = cute.make_tensor(w2s_ptr, cute.make_layout(_HB_ROWS_TCGEN))
            w2s_t[tid] = load_f32_evict_last(w2s.iterator + Int64(vr_s))

    @cute.jit
    def issue_mma(self, tmem_col: Int32, w2_base: Uint32, w1_base: Uint32, mbar):
        _tcgen05.fence_after_thread_sync()
        for kb in cutlass.range_constexpr(2):
            for k4 in cutlass.range_constexpr(4):
                adesc = Uint64(_HB_SDESC_K) | Uint64(
                    (w2_base + Uint32(kb * _HB_K_BLOCK_BYTES + k4 * 32)) >> Uint32(4)
                )
                bdesc = Uint64(_HB_SDESC_K) | Uint64(
                    (w1_base + Uint32(kb * self.w1_block_bytes + k4 * 32)) >> Uint32(4)
                )
                with cute.arch.elect_one():
                    _hb_mma_f8_cta1(
                        tmem_col,
                        adesc,
                        bdesc,
                        Uint32(self.idesc),
                        Int32(1 if (kb + k4) > 0 else 0),
                    )
        _tcgen05.commit(mbar)

    @cute.jit
    def load_base_scalar(
        self,
        base_iter,
        req_g: Int32,
        base_stride0: Int64,
        step_base_off: Int64,
        v_base: Int32,
        vocab: Int32,
    ):
        b_row = base_iter + Int64(req_g) * base_stride0 + step_base_off
        a0 = Uint32(0)
        a1 = Uint32(0)
        a2 = Uint32(0)
        a3 = Uint32(0)
        if v_base < vocab:
            u0 = load_u16_evict_first(b_row + Int64(v_base))
            u1 = (
                load_u16_evict_first(b_row + Int64(v_base + Int32(1)))
                if (v_base + Int32(1) < vocab)
                else Uint16(0)
            )
            a0 = Uint32(u0) | (Uint32(u1) << Uint32(16))
        if v_base + Int32(2) < vocab:
            u2 = load_u16_evict_first(b_row + Int64(v_base + Int32(2)))
            u3 = (
                load_u16_evict_first(b_row + Int64(v_base + Int32(3)))
                if (v_base + Int32(3) < vocab)
                else Uint16(0)
            )
            a1 = Uint32(u2) | (Uint32(u3) << Uint32(16))
        if v_base + Int32(4) < vocab:
            u4 = load_u16_evict_first(b_row + Int64(v_base + Int32(4)))
            u5 = (
                load_u16_evict_first(b_row + Int64(v_base + Int32(5)))
                if (v_base + Int32(5) < vocab)
                else Uint16(0)
            )
            a2 = Uint32(u4) | (Uint32(u5) << Uint32(16))
        if v_base + Int32(6) < vocab:
            u6 = load_u16_evict_first(b_row + Int64(v_base + Int32(6)))
            u7 = (
                load_u16_evict_first(b_row + Int64(v_base + Int32(7)))
                if (v_base + Int32(7) < vocab)
                else Uint16(0)
            )
            a3 = Uint32(u6) | (Uint32(u7) << Uint32(16))
        return a0, a1, a2, a3

    @cute.jit
    def load_tile_base(
        self,
        base_iter,
        req_base: Int32,
        blk_reqs: Int32,
        req_grp: Int32,
        base_stride0: Int64,
        step_base_off: Int64,
        v_base: Int32,
        vocab: Int32,
        full_aligned,
    ):
        buf = cute.make_rmem_tensor((self.req_pt, 4), Uint32)
        for p in cutlass.range_constexpr(self.req_pt):
            buf[p, 0] = Uint32(0)
            buf[p, 1] = Uint32(0)
            buf[p, 2] = Uint32(0)
            buf[p, 3] = Uint32(0)
        if full_aligned:
            for p in cutlass.range_constexpr(self.req_pt):
                r_loc = Int32(p * 8) + req_grp
                if r_loc < blk_reqs:
                    rg = req_base + r_loc
                    w0, w1, w2, w3 = _hb_ld_evict_first_v4(
                        base_iter
                        + Int64(rg) * base_stride0
                        + step_base_off
                        + Int64(v_base)
                    )
                    buf[p, 0] = w0
                    buf[p, 1] = w1
                    buf[p, 2] = w2
                    buf[p, 3] = w3
        else:
            for p in cutlass.range_constexpr(self.req_pt):
                r_loc = Int32(p * 8) + req_grp
                if r_loc < blk_reqs:
                    rg = req_base + r_loc
                    w0, w1, w2, w3 = self.load_base_scalar(
                        base_iter, rg, base_stride0, step_base_off, v_base, vocab
                    )
                    buf[p, 0] = w0
                    buf[p, 1] = w1
                    buf[p, 2] = w2
                    buf[p, 3] = w3
        return buf

    @cute.kernel
    def kernel(self, args):
        (
            prev_in,
            w1q,
            w1s,
            w2q,
            w2s,
            base,
            cache,
            inv_scale,
            idx_map,
            temperature,
            out_max,
            out_sum,
            out_arg,
            num_reqs,
            vocab,
            w1_rows,
            step_idx,
            _num_req_blks,
            _nb,
            base_stride0,
            base_stride1,
            cache_stride0,
            cache_stride1,
            inv_scale_stride,
            out_nb_stride,
        ) = args

        tid, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        v_lane = tid & Int32(15)
        req_grp = tid >> Int32(4)

        NT = self.n_tile
        req_blk = Int32(bx)
        chunk_idx = Int32(by)
        req_base = req_blk * Int32(NT)
        blk_reqs = min(Int32(NT), max(Int32(0), num_reqs - req_base))
        total_tiles = (vocab + Int32(_HB_ROWS_TCGEN - 1)) // Int32(_HB_ROWS_TCGEN)
        t_start = chunk_idx * Int32(self.tiles_per_chunk)
        t_end = min(t_start + Int32(self.tiles_per_chunk), total_tiles)

        smem = cutlass.memory.SmemAllocator()
        w2_arr = smem.allocate_array(Uint8, 2 * _HB_K_BLOCK_BYTES, byte_alignment=1024)
        w1_arr = smem.allocate_array(
            Uint8, 2 * self.w1_block_bytes, byte_alignment=1024
        )
        epi_smem = alloc(smem, Uint16, (NT, _HB_EPI_PITCH), 128)
        w2s_smem = alloc(smem, Float32, (2, _HB_ROWS_TCGEN), 16)
        emb_scale_s = alloc(smem, Float32, NT, 16)
        inv_scale_s = alloc(smem, Float32, NT, 16)
        temps_s = alloc(smem, Float32, NT, 16)
        inv_t_s = alloc(smem, Float32, NT, 16)
        crows_s = alloc(smem, Int32, NT, 16)
        previous_s = alloc(smem, Int32, NT, 16)
        mbars = smem.allocate_array(Int64, 2, byte_alignment=8)
        taddr = smem.allocate_array(Int32, 4, byte_alignment=16)

        mbar = mbars
        w2_base = w2_arr.toint()
        w1_base = w1_arr.toint()

        if tid == Int32(0):
            cute.arch.mbarrier_init(mbar, 1)
            cute.arch.mbarrier_init_fence()

        stat_m = cute.make_rmem_tensor((self.req_pt,), Float32)
        stat_s = cute.make_rmem_tensor((self.req_pt,), Float32)
        stat_i = cute.make_rmem_tensor((self.req_pt,), Int32)
        for sl in cutlass.range_constexpr(self.req_pt):
            stat_m[sl] = Float32(float("-inf"))
            stat_s[sl] = Float32(0.0)
            stat_i[sl] = Int32(0x7FFFFFFF)

        # Zero w1_smem and prefetch tile 0 of w2 before PDL wait
        w1_vec_iters = (NT * _HB_RANK_FIXED) // (16 * 128)
        for c in cutlass.range_constexpr(w1_vec_iters):
            store_words(
                w1_arr + (Int32(c * 128) + tid) * Int32(16),
                (Uint32(0),) * 4,
                shared=True,
            )

        if t_start < t_end:
            self.stage_w2_swizzled(
                w2q,
                w2s,
                w2_arr,
                w2s_smem.iterator,
                t_start * Int32(_HB_ROWS_TCGEN),
                vocab,
                tid,
            )
        cute.arch.cp_async_commit_group()

        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()

        if warp == Int32(0):
            cute.arch.alloc_tmem(self.tmem_cols, taddr)
            cute.arch.relinquish_tmem_alloc_permit()

        if tid < Int32(NT):
            tok_id = Int32(0)
            crow = Int32(-1)
            temp = Float32(0.0)
            inv_t = Float32(1.0)
            es = Float32(0.0)
            isc = Float32(1.0)
            if tid < blk_reqs:
                req_g = req_base + tid
                tok_id = min(max(Int32(prev_in[req_g]), Int32(0)), w1_rows - Int32(1))
                es = Float32(w1s[tok_id])
                if cutlass.const_expr(self.calibrate):
                    isc = Float32(
                        inv_scale[Int64(req_g) * inv_scale_stride + Int64(step_idx)]
                    )
                req = Int32(idx_map[req_g])
                if req >= Int32(0):
                    temp = Float32(temperature[req])
                    if temp != Float32(0.0):
                        inv_t = div_full(Float32(1.0), temp)
                    crow = req
            previous_s[tid] = tok_id
            emb_scale_s[tid] = es
            inv_scale_s[tid] = isc
            crows_s[tid] = crow
            temps_s[tid] = temp
            inv_t_s[tid] = inv_t

        cute.arch.sync_threads()
        tmem_base = cute.make_tensor(taddr, cute.make_layout(1))[0]

        piece = tid & Int32(7)
        r_step = tid >> Int32(3)
        for kb in cutlass.range_constexpr(2):
            kb_dst = Int32(kb * self.w1_block_bytes)
            kb_col = Int64(kb * 128) + Int64(piece * Int32(16))
            for s in cutlass.range_constexpr(NT // 16):
                r = Int32(s * 16) + r_step
                if r < blk_reqs:
                    tok_id = previous_s[r]
                    src = w1q.iterator + Int64(tok_id) * Int64(_HB_RANK_FIXED) + kb_col
                    dst_off = (
                        kb_dst + r * Int32(128) + ((piece ^ (r & Int32(7))) * Int32(16))
                    )
                    copy_g2s_l1_v4(w1_arr + dst_off, src)
        cute.arch.cp_async_commit_group()

        base_aligned = ((base_stride0 & Int64(7)) == Int64(0)) & (
            (base_stride1 & Int64(7)) == Int64(0)
        )
        cache_aligned = ((cache_stride0 & Int64(7)) == Int64(0)) & (
            (cache_stride1 & Int64(7)) == Int64(0)
        )
        step_base_off = Int64(step_idx) * base_stride1
        step_cache_off = Int64(step_idx) * cache_stride1
        v_off = v_lane * Int32(8)

        phase = Int32(0)
        cur_tile = t_start
        while cur_tile < t_end:
            next_tile = cur_tile + Int32(1)
            first = cur_tile * Int32(_HB_ROWS_TCGEN)
            full_tile = first + Int32(_HB_ROWS_TCGEN) <= vocab
            v_base = first + v_off
            full_base_aligned = full_tile & base_aligned

            cute.arch.cp_async_wait_group(0)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()
            if warp == Int32(0):
                self.issue_mma(tmem_base, w2_base, w1_base, mbar)
            ws_row = w2s_smem[phase, tid]

            # Overlap base HBM loads with Tensor Core MMA
            a_cur = self.load_tile_base(
                base.iterator,
                req_base,
                blk_reqs,
                req_grp,
                base_stride0,
                step_base_off,
                v_base,
                vocab,
                full_base_aligned,
            )

            cute.arch.mbarrier_wait(mbar, phase)
            phase = phase ^ Int32(1)
            _tcgen05.fence_after_thread_sync()

            if next_tile < t_end:
                self.stage_w2_swizzled(
                    w2q,
                    w2s,
                    w2_arr,
                    w2s_smem.iterator + phase * Int32(_HB_ROWS_TCGEN),
                    next_tile * Int32(_HB_ROWS_TCGEN),
                    vocab,
                    tid,
                )
                cute.arch.cp_async_commit_group()

            acc_vec = cute.make_rmem_tensor((NT,), Float32)
            acc_vec.store(_tcgen05.ld(warp * Int32(32), tmem_base, "32x32b", NT))
            _tcgen05.wait_ld()
            for r_i in cutlass.range_constexpr(NT):
                st_shared_u16(
                    epi_smem.iterator + Int32(r_i * _HB_EPI_PITCH) + tid,
                    _hb_cvt_rn_bf16(acc_vec[r_i] * emb_scale_s[r_i] * ws_row),
                )
            cute.arch.sync_threads()

            for p in cutlass.range_constexpr(self.req_pt):
                r_loc = req_grp + Int32(p * 8)
                if r_loc < blk_reqs:
                    b_words = load_words(
                        epi_smem.iterator + r_loc * Int32(_HB_EPI_PITCH) + v_off,
                        count=4,
                        shared=True,
                    )
                    lw0 = add_bf16x2(a_cur[p, 0], b_words[0])
                    lw1 = add_bf16x2(a_cur[p, 1], b_words[1])
                    lw2 = add_bf16x2(a_cur[p, 2], b_words[2])
                    lw3 = add_bf16x2(a_cur[p, 3], b_words[3])
                    if cutlass.const_expr(self.calibrate):
                        inv = inv_scale_s[r_loc]
                        f0, f1 = unpack_bf16(lw0)
                        c0, c1 = mul2((f0, f1), (inv, inv))
                        lw0 = bf16x2(c0, c1)
                        f2, f3 = unpack_bf16(lw1)
                        c2, c3 = mul2((f2, f3), (inv, inv))
                        lw1 = bf16x2(c2, c3)
                        f4, f5 = unpack_bf16(lw2)
                        c4, c5 = mul2((f4, f5), (inv, inv))
                        lw2 = bf16x2(c4, c5)
                        f6, f7 = unpack_bf16(lw3)
                        c6, c7 = mul2((f6, f7), (inv, inv))
                        lw3 = bf16x2(c6, c7)
                    crow = crows_s[r_loc]
                    if crow >= Int32(0):
                        if full_tile & cache_aligned:
                            store_words_cs(
                                cache.iterator
                                + Int64(crow) * cache_stride0
                                + step_cache_off
                                + Int64(v_base),
                                (lw0, lw1, lw2, lw3),
                            )
                        else:
                            c_row = (
                                cache.iterator
                                + Int64(crow) * cache_stride0
                                + step_cache_off
                            )
                            for wi, wv in ((0, lw0), (2, lw1), (4, lw2), (6, lw3)):
                                vc0 = v_base + Int32(wi)
                                vc1 = vc0 + Int32(1)
                                if vc0 < vocab:
                                    store_u16_cs(
                                        c_row + Int64(vc0),
                                        Uint16(wv & Uint32(0xFFFF)),
                                    )
                                if vc1 < vocab:
                                    store_u16_cs(
                                        c_row + Int64(vc1),
                                        Uint16(wv >> Uint32(16)),
                                    )
                    t_val = temps_s[r_loc]
                    inv_t = inv_t_s[r_loc]
                    inv_t_l2 = inv_t * Float32(_HB_LOG2E_F32)
                    am, as_, ai = _hb_online_stats_words4(
                        lw0,
                        lw1,
                        lw2,
                        lw3,
                        v_base,
                        inv_t,
                        inv_t_l2,
                        t_val == Float32(0.0),
                        stat_m[p],
                        stat_s[p],
                        stat_i[p],
                        vocab,
                        full_tile,
                    )
                    stat_m[p] = am
                    stat_s[p] = as_
                    stat_i[p] = ai

            _tcgen05.fence_before_thread_sync()
            cur_tile = next_tile

        # Unconditional warp-uniform shuffle reduction (safe for odd blk_reqs!)
        for sl in cutlass.range_constexpr(self.req_pt):
            r_loc = Int32(sl * 8) + req_grp
            m, s, idx = _hb_half_warp_reduce_stats(stat_m[sl], stat_s[sl], stat_i[sl])
            if (r_loc < blk_reqs) & (v_lane == Int32(0)):
                req_g = req_base + r_loc
                out_off = Int64(req_g) * out_nb_stride + Int64(chunk_idx)
                out_max[out_off] = m
                out_sum[out_off] = s
                out_arg[out_off] = Int64(idx)

        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()

        _tcgen05.fence_before_thread_sync()
        cute.arch.sync_threads()
        if warp == Int32(0):
            _tcgen05.fence_after_thread_sync()
            cute.arch.dealloc_tmem(
                cute.make_ptr(Float32, tmem_base, cute.AddressSpace.tmem),
                self.tmem_cols,
            )


@asm(None, pure=False)
def _hb_st_evict_first_v4(ptr, w0, w1, w2, w3):
    return (
        (
            "{.reg .b64 p;"
            "createpolicy.fractional.L2::evict_first.b64 p, 1.0;"
            "st.global.L1::no_allocate.L2::cache_hint.v4.b32 [$0], {$1,$2,$3,$4}, p;}"
        ),
        "l,r,r,r,r",
        (ptr.toint(), Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3)),
    )


@asm((Float32, Float32, Float32, Float32), pure=False)
def _hb_ld_shared_f32x4(ptr):
    return "ld.shared.v4.f32 {$0,$1,$2,$3}, [$4];", "=f,=f,=f,=f,r", (ptr.toint(),)


@cute.jit
def _hb_merge_stats(fm, fs, fi, gm, gs, gi, is_greedy):
    if is_greedy:
        if (gm > fm) | ((gm == fm) & (gi < fi)):
            fm = gm
            fi = gi
    else:
        nm = max(fm, gm)
        if (gm > fm) | ((gm == fm) & (gi < fi)):
            fi = gi
        ea = (
            _hb_ex2_approx_ftz((fm - nm) * Float32(_HB_LOG2E_F32))
            if fm > Float32(float("-inf"))
            else Float32(0.0)
        )
        eb = (
            _hb_ex2_approx_ftz((gm - nm) * Float32(_HB_LOG2E_F32))
            if gm > Float32(float("-inf"))
            else Float32(0.0)
        )
        fs = fs * ea + gs * eb
        fm = nm
    return fm, fs, fi


class Fp8MarkovTcgen05FlippedExactGridKernel:
    """Flipped SM100 tcgen05 Stage-1 (`A = w1[M_req, 256]`, `B = w2[N_vocab, 256]`)
    for high concurrency (`B > 32`):
    - Reads `w2` once per step with `L2::evict_last` so `w2` stays L2-resident.
    - Streams `base_logits` (double-buffered `cp.async` `L2::evict_first`) and
      `logits_cache` (128B coalesced `L1::no_allocate.L2::evict_first`) so
      streaming I/O never evicts `w2` from L2.
    - Wave-aligned `grid_y` with a 2-segment outer loop keeps registers <= 64
      (0B local spill) and full multi-CTA/SM occupancy.
    """

    def __init__(
        self,
        m_tile: int,
        n_vocab: int,
        vb: int,
        num_wg: int,
        max_slots: int,
        *,
        calibrate: bool = False,
        pdl: bool = True,
    ):
        assert m_tile in (64, 128)
        assert n_vocab in (64, 128)
        assert vb % n_vocab == 0
        assert n_vocab % (num_wg * 8) == 0
        self.m_tile = m_tile
        self.n_vocab = n_vocab
        self.vb = vb
        self.chunk_tiles = vb // n_vocab
        self.n_chunks = n_vocab // 8
        self.num_wg = num_wg
        self.threads = 128 * num_wg
        self.cols_per_wg = n_vocab // num_wg
        self.chunks_per_wg = self.cols_per_wg // 8
        self.max_slots = max_slots
        self.calibrate = calibrate
        self.pdl = pdl
        self.tmem_cols = n_vocab
        self.w1_block_bytes = m_tile * 128
        self.w2_block_bytes = n_vocab * 128
        self.idesc = (1 << 4) | ((n_vocab >> 3) << 17) | ((m_tile >> 4) << 24)

    @cute.jit
    def _make_sdesc(self, addr: Int32) -> Uint64:
        return Uint64(_HB_SDESC_K) | Uint64(Uint32((addr >> Int32(4)) & Int32(0x3FFF)))

    @cute.jit
    def issue_mma(self, tmem_base: Int32, w1_base: Int32, w2_base: Int32, mbar):
        _tcgen05.fence_after_thread_sync()
        for kb in cutlass.range_constexpr(2):
            w1_kb = w1_base + Int32(kb * self.w1_block_bytes)
            w2_kb = w2_base + Int32(kb * self.w2_block_bytes)
            for ks in cutlass.range_constexpr(4):
                a_desc = self._make_sdesc(w1_kb + Int32(ks * 32))
                b_desc = self._make_sdesc(w2_kb + Int32(ks * 32))
                with cute.arch.elect_one():
                    _hb_mma_f8_cta1(
                        tmem_base,
                        a_desc,
                        b_desc,
                        Uint32(self.idesc),
                        Int32(1 if (kb + ks) > 0 else 0),
                    )
        _tcgen05.commit(mbar)

    @cute.jit
    def stage_w2_swizzled(
        self, w2q, w2s, w2_ptr, w2s_ptr, first: Int32, vocab: Int32, tid: Int32
    ):
        piece = tid & Int32(7)
        row_in_step = tid >> Int32(3)
        row_stride = self.threads // 8
        n_steps = max(1, self.n_vocab // row_stride)
        if first + Int32(self.n_vocab) <= vocab:
            for kb in cutlass.range_constexpr(2):
                kb_dst = Int32(kb * self.w2_block_bytes)
                kb_src_col = Int64(kb * 128) + Int64(piece * Int32(16))
                for s in cutlass.range_constexpr(n_steps):
                    r = Int32(s * row_stride) + row_in_step
                    if r < Int32(self.n_vocab):
                        dst_off = (
                            kb_dst
                            + r * Int32(128)
                            + ((piece ^ (r & Int32(7))) * Int32(16))
                        )
                        src_ptr = (
                            w2q.iterator
                            + Int64(first + r) * Int64(_HB_RANK_FIXED)
                            + kb_src_col
                        )
                        copy_g2s_evict_last(w2_ptr + dst_off, src_ptr)
            if tid < Int32(self.n_vocab // 4):
                copy_g2s_evict_last(
                    w2s_ptr + tid * Int32(4),
                    w2s.iterator + Int64(first) + Int64(tid * Int32(4)),
                )
        else:
            last_v = vocab - Int32(1)
            for kb in cutlass.range_constexpr(2):
                kb_dst = Int32(kb * self.w2_block_bytes)
                kb_src_col = Int64(kb * 128) + Int64(piece * Int32(16))
                for s in cutlass.range_constexpr(n_steps):
                    r = Int32(s * row_stride) + row_in_step
                    if r < Int32(self.n_vocab):
                        vr = min(first + r, last_v)
                        dst_off = (
                            kb_dst
                            + r * Int32(128)
                            + ((piece ^ (r & Int32(7))) * Int32(16))
                        )
                        src_ptr = (
                            w2q.iterator
                            + Int64(vr) * Int64(_HB_RANK_FIXED)
                            + kb_src_col
                        )
                        copy_g2s_evict_last(w2_ptr + dst_off, src_ptr)
            if tid < Int32(self.n_vocab):
                vr_s = min(first + tid, last_v)
                w2s_t = cute.make_tensor(w2s_ptr, cute.make_layout(self.n_vocab))
                w2s_t[tid] = load_f32_evict_last(w2s.iterator + Int64(vr_s))

    @cute.jit
    def stage_base_swizzled(
        self,
        base_iter,
        base_smem_ptr,
        req_base: Int32,
        blk_reqs: Int32,
        base_stride0: Int64,
        step_base_off: Int64,
        first: Int32,
        vocab: Int32,
        full_aligned,
        tid: Int32,
    ):
        NC = self.n_chunks
        c = tid & Int32(NC - 1)
        r0 = tid >> Int32(3 if NC == 8 else 4)
        r_stride = self.threads // NC
        n_r = max(1, self.m_tile // r_stride)
        if full_aligned:
            for s in cutlass.range_constexpr(n_r):
                r = Int32(s * r_stride) + r0
                if r < blk_reqs:
                    sw_c = c ^ (r & Int32(7))
                    dst = base_smem_ptr + (r * Int32(NC) + sw_c) * Int32(8)
                    src = (
                        base_iter
                        + Int64(req_base + r) * base_stride0
                        + step_base_off
                        + Int64(first + c * Int32(8))
                    )
                    copy_g2s_evict_first(dst, src)
        else:
            b_t = cute.make_tensor(
                base_smem_ptr, cute.make_layout(self.m_tile * self.n_vocab)
            )
            for s in cutlass.range_constexpr(n_r):
                r = Int32(s * r_stride) + r0
                if r < blk_reqs:
                    sw_c = c ^ (r & Int32(7))
                    b_row = (
                        base_iter + Int64(req_base + r) * base_stride0 + step_base_off
                    )
                    for e in cutlass.range_constexpr(8):
                        v = first + c * Int32(8) + Int32(e)
                        val = Uint16(0)
                        if v < vocab:
                            val = load_u16_evict_first(b_row + Int64(v))
                        b_t[(r * Int32(NC) + sw_c) * Int32(8) + Int32(e)] = val

    @cute.jit
    def store_cache_swizzled(
        self,
        cache_iter,
        base_smem_ptr,
        crows_s,
        blk_reqs: Int32,
        cache_stride0: Int64,
        step_cache_off: Int64,
        first: Int32,
        vocab: Int32,
        full_aligned,
        tid: Int32,
    ):
        NC = self.n_chunks
        c = tid & Int32(NC - 1)
        r0 = tid >> Int32(3 if NC == 8 else 4)
        r_stride = self.threads // NC
        n_r = max(1, self.m_tile // r_stride)
        if full_aligned:
            for s in cutlass.range_constexpr(n_r):
                r = Int32(s * r_stride) + r0
                if r < blk_reqs:
                    crow = crows_s[r]
                    if crow >= Int32(0):
                        sw_c = c ^ (r & Int32(7))
                        words = load_words(
                            base_smem_ptr + (r * Int32(NC) + sw_c) * Int32(8),
                            count=4,
                            shared=True,
                        )
                        dst = (
                            cache_iter
                            + Int64(crow) * cache_stride0
                            + step_cache_off
                            + Int64(first + c * Int32(8))
                        )
                        _hb_st_evict_first_v4(
                            dst, words[0], words[1], words[2], words[3]
                        )
        else:
            b_t = cute.make_tensor(
                base_smem_ptr, cute.make_layout(self.m_tile * self.n_vocab)
            )
            for s in cutlass.range_constexpr(n_r):
                r = Int32(s * r_stride) + r0
                if r < blk_reqs:
                    crow = crows_s[r]
                    if crow >= Int32(0):
                        sw_c = c ^ (r & Int32(7))
                        c_row = (
                            cache_iter + Int64(crow) * cache_stride0 + step_cache_off
                        )
                        for e in cutlass.range_constexpr(8):
                            v = first + c * Int32(8) + Int32(e)
                            if v < vocab:
                                store_u16_cs(
                                    c_row + Int64(v),
                                    b_t[(r * Int32(NC) + sw_c) * Int32(8) + Int32(e)],
                                )

    @cute.jit
    def process_chunk_8(
        self,
        acc,
        k_c: int,
        c: Int32,
        cur_base_ptr,
        cur_w2s_ptr,
        my_req: Int32,
        my_es: Float32,
        my_isc: Float32,
        my_inv_t: Float32,
        my_inv_t_l2: Float32,
        my_greedy,
        first: Int32,
        vocab: Int32,
        full_tile,
        stat_m: Float32,
        stat_s: Float32,
        stat_i: Int32,
    ):
        NC = self.n_chunks
        col0 = c * Int32(8)
        ws0, ws1, ws2, ws3 = _hb_ld_shared_f32x4(cur_w2s_ptr + col0)
        ws4, ws5, ws6, ws7 = _hb_ld_shared_f32x4(cur_w2s_ptr + col0 + Int32(4))
        sw_c = c ^ (my_req & Int32(7))
        b_ptr = cur_base_ptr + (my_req * Int32(NC) + sw_c) * Int32(8)
        bw = load_words(b_ptr, count=4, shared=True)

        a0, a1 = mul2((acc[k_c * 8 + 0], acc[k_c * 8 + 1]), (my_es, my_es))
        a0, a1 = mul2((a0, a1), (ws0, ws1))
        lw0 = add_bf16x2(bw[0], bf16x2(a0, a1))

        a2, a3 = mul2((acc[k_c * 8 + 2], acc[k_c * 8 + 3]), (my_es, my_es))
        a2, a3 = mul2((a2, a3), (ws2, ws3))
        lw1 = add_bf16x2(bw[1], bf16x2(a2, a3))

        a4, a5 = mul2((acc[k_c * 8 + 4], acc[k_c * 8 + 5]), (my_es, my_es))
        a4, a5 = mul2((a4, a5), (ws4, ws5))
        lw2 = add_bf16x2(bw[2], bf16x2(a4, a5))

        a6, a7 = mul2((acc[k_c * 8 + 6], acc[k_c * 8 + 7]), (my_es, my_es))
        a6, a7 = mul2((a6, a7), (ws6, ws7))
        lw3 = add_bf16x2(bw[3], bf16x2(a6, a7))

        if cutlass.const_expr(self.calibrate):
            f0, f1 = unpack_bf16(lw0)
            c0, c1 = mul2((f0, f1), (my_isc, my_isc))
            lw0 = bf16x2(c0, c1)
            f2, f3 = unpack_bf16(lw1)
            c2, c3 = mul2((f2, f3), (my_isc, my_isc))
            lw1 = bf16x2(c2, c3)
            f4, f5 = unpack_bf16(lw2)
            c4, c5 = mul2((f4, f5), (my_isc, my_isc))
            lw2 = bf16x2(c4, c5)
            f6, f7 = unpack_bf16(lw3)
            c6, c7 = mul2((f6, f7), (my_isc, my_isc))
            lw3 = bf16x2(c6, c7)

        store_words(b_ptr, (lw0, lw1, lw2, lw3), shared=True)
        return _hb_online_stats_words4(
            lw0,
            lw1,
            lw2,
            lw3,
            first + col0,
            my_inv_t,
            my_inv_t_l2,
            my_greedy,
            stat_m,
            stat_s,
            stat_i,
            vocab,
            full_tile,
        )

    @cute.jit
    def run_segment(
        self,
        seg_start: Int32,
        seg_end: Int32,
        w1_base: Int32,
        w2_base: Int32,
        w2_arr,
        w2s_smem,
        base_smem,
        tmem_base: Int32,
        mbar,
        w2q,
        w2s,
        base,
        cache,
        crows_s,
        req_base: Int32,
        blk_reqs: Int32,
        base_stride0: Int64,
        step_base_off: Int64,
        cache_stride0: Int64,
        step_cache_off: Int64,
        base_aligned,
        cache_aligned,
        vocab: Int32,
        tid: Int32,
        warp: Int32,
        warp_in_wg: Int32,
        wg_c0: Int32,
        wg_col0: Int32,
        my_req: Int32,
        my_active,
        my_es: Float32,
        my_isc: Float32,
        my_inv_t: Float32,
        my_inv_t_l2: Float32,
        my_greedy,
        phase: Int32,
        b_idx: Int32,
        t_end: Int32,
    ):
        MT = self.m_tile
        NV = self.n_vocab
        stat_m = Float32(float("-inf"))
        stat_s = Float32(0.0)
        stat_i = Int32(0x7FFFFFFF)
        cur_tile = seg_start
        while cur_tile < seg_end:
            next_tile = cur_tile + Int32(1)
            first = cur_tile * Int32(NV)
            full_tile = first + Int32(NV) <= vocab
            full_cache_aligned = full_tile & cache_aligned
            cur_base_ptr = base_smem.iterator + b_idx * Int32(MT * NV)

            cute.arch.cp_async_wait_group(0)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()

            if warp == Int32(0):
                self.issue_mma(tmem_base, w1_base, w2_base, mbar)

            next_b = b_idx ^ Int32(1)
            if next_tile < t_end:
                nf = next_tile * Int32(NV)
                self.stage_base_swizzled(
                    base.iterator,
                    base_smem.iterator + next_b * Int32(MT * NV),
                    req_base,
                    blk_reqs,
                    base_stride0,
                    step_base_off,
                    nf,
                    vocab,
                    (nf + Int32(NV) <= vocab) & base_aligned,
                    tid,
                )
                cute.arch.cp_async_commit_group()

            cute.arch.mbarrier_wait(mbar, phase)
            cur_w2s_ptr = w2s_smem.iterator + phase * Int32(NV)
            phase = phase ^ Int32(1)
            _tcgen05.fence_after_thread_sync()

            if next_tile < t_end:
                self.stage_w2_swizzled(
                    w2q,
                    w2s,
                    w2_arr,
                    w2s_smem.iterator + phase * Int32(NV),
                    next_tile * Int32(NV),
                    vocab,
                    tid,
                )
                cute.arch.cp_async_commit_group()
            b_idx = next_b

            if cutlass.const_expr(self.cols_per_wg <= 16):
                acc = cute.make_rmem_tensor((self.cols_per_wg,), Float32)
                acc.store(
                    _tcgen05.ld(
                        warp_in_wg * Int32(32),
                        tmem_base + wg_col0,
                        "32x32b",
                        self.cols_per_wg,
                    )
                )
                _tcgen05.wait_ld()
                if my_active:
                    for k_c in cutlass.range_constexpr(self.chunks_per_wg):
                        stat_m, stat_s, stat_i = self.process_chunk_8(
                            acc,
                            k_c,
                            wg_c0 + Int32(k_c),
                            cur_base_ptr,
                            cur_w2s_ptr,
                            my_req,
                            my_es,
                            my_isc,
                            my_inv_t,
                            my_inv_t_l2,
                            my_greedy,
                            first,
                            vocab,
                            full_tile,
                            stat_m,
                            stat_s,
                            stat_i,
                        )
            else:
                for p in cutlass.range_constexpr(self.cols_per_wg // 16):
                    p_col0 = wg_col0 + Int32(p * 16)
                    acc = cute.make_rmem_tensor((16,), Float32)
                    acc.store(
                        _tcgen05.ld(
                            warp_in_wg * Int32(32), tmem_base + p_col0, "32x32b", 16
                        )
                    )
                    _tcgen05.wait_ld()
                    if my_active:
                        for k_c in cutlass.range_constexpr(2):
                            stat_m, stat_s, stat_i = self.process_chunk_8(
                                acc,
                                k_c,
                                wg_c0 + Int32(p * 2 + k_c),
                                cur_base_ptr,
                                cur_w2s_ptr,
                                my_req,
                                my_es,
                                my_isc,
                                my_inv_t,
                                my_inv_t_l2,
                                my_greedy,
                                first,
                                vocab,
                                full_tile,
                                stat_m,
                                stat_s,
                                stat_i,
                            )

            _tcgen05.fence_before_thread_sync()
            cute.arch.sync_threads()

            self.store_cache_swizzled(
                cache.iterator,
                cur_base_ptr,
                crows_s,
                blk_reqs,
                cache_stride0,
                step_cache_off,
                first,
                vocab,
                full_cache_aligned,
                tid,
            )
            cur_tile = next_tile
        return stat_m, stat_s, stat_i, phase, b_idx

    @cute.jit
    def __call__(
        self,
        prev_in: cute.Tensor,
        w1q: cute.Tensor,
        w1s: cute.Tensor,
        w2q: cute.Tensor,
        w2s: cute.Tensor,
        base: cute.Tensor,
        cache: cute.Tensor,
        inv_scale: cute.Tensor,
        idx_map: cute.Tensor,
        temperature: cute.Tensor,
        part_max: cute.Tensor,
        part_sum: cute.Tensor,
        part_arg: cute.Tensor,
        num_reqs: Int32,
        vocab: Int32,
        w1_rows: Int32,
        step_idx: Int32,
        grid_y: Int32,
        base_stride0: Int64,
        base_stride1: Int64,
        cache_stride0: Int64,
        cache_stride1: Int64,
        inv_scale_stride: Int64,
        part_stride: Int64,
        stream,
    ):
        grid_x = (num_reqs + Int32(self.m_tile - 1)) // Int32(self.m_tile)
        self.kernel(
            (
                prev_in,
                w1q,
                w1s,
                w2q,
                w2s,
                base,
                cache,
                inv_scale,
                idx_map,
                temperature,
                part_max,
                part_sum,
                part_arg,
                num_reqs,
                vocab,
                w1_rows,
                step_idx,
                grid_y,
                base_stride0,
                base_stride1,
                cache_stride0,
                cache_stride1,
                inv_scale_stride,
                part_stride,
            )
        ).launch(
            grid=(grid_x, grid_y, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(self, args):
        (
            prev_in,
            w1q,
            w1s,
            w2q,
            w2s,
            base,
            cache,
            inv_scale,
            idx_map,
            temperature,
            part_max,
            part_sum,
            part_arg,
            num_reqs,
            vocab,
            w1_rows,
            step_idx,
            grid_y,
            base_stride0,
            base_stride1,
            cache_stride0,
            cache_stride1,
            inv_scale_stride,
            part_stride,
        ) = args

        tid, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        lane = tid & Int32(31)
        wg = cute.arch.make_warp_uniform(warp // 4)
        warp_in_wg = cute.arch.make_warp_uniform(warp & Int32(3))

        MT = self.m_tile
        NV = self.n_vocab
        CT = self.chunk_tiles
        MS = self.max_slots

        req_base = Int32(bx) * Int32(MT)
        blk_reqs = min(Int32(MT), max(Int32(0), num_reqs - req_base))
        total_tiles = (vocab + Int32(NV - 1)) // Int32(NV)
        base_t = total_tiles // grid_y
        rem_t = total_tiles - base_t * grid_y
        t_start = Int32(by) * (base_t + Int32(1))
        t_end = t_start + base_t + Int32(1)
        if Int32(by) >= rem_t:
            t_start = rem_t * (base_t + Int32(1)) + (Int32(by) - rem_t) * base_t
            t_end = t_start + base_t

        smem = cutlass.memory.SmemAllocator()
        w2_arr = smem.allocate_array(
            Uint8, 2 * self.w2_block_bytes, byte_alignment=1024
        )
        w1_arr = smem.allocate_array(
            Uint8, 2 * self.w1_block_bytes, byte_alignment=1024
        )
        base_smem = alloc(smem, Uint16, (2, MT * NV), 128)
        w2s_smem = alloc(smem, Float32, (2, NV), 16)
        red_f32 = alloc(smem, Float32, (self.num_wg, 2, MT), 16)
        red_i32 = alloc(smem, Int32, (self.num_wg, MT), 16)
        emb_scale_s = alloc(smem, Float32, MT, 16)
        inv_scale_s = alloc(smem, Float32, MT, 16)
        temps_s = alloc(smem, Float32, MT, 16)
        inv_t_s = alloc(smem, Float32, MT, 16)
        crows_s = alloc(smem, Int32, MT, 16)
        previous_s = alloc(smem, Int32, MT, 16)
        mbars = smem.allocate_array(Int64, 2, byte_alignment=8)
        taddr = smem.allocate_array(Int32, 4, byte_alignment=16)

        mbar = mbars
        w2_base = w2_arr.toint()
        w1_base = w1_arr.toint()

        if tid == Int32(0):
            cute.arch.mbarrier_init(mbar, 1)
            cute.arch.mbarrier_init_fence()

        w1_vec_iters = (MT * _HB_RANK_FIXED) // (16 * self.threads)
        for c in cutlass.range_constexpr(w1_vec_iters):
            store_words(
                w1_arr + (Int32(c * self.threads) + tid) * Int32(16),
                (Uint32(0),) * 4,
                shared=True,
            )

        if t_start < t_end:
            self.stage_w2_swizzled(
                w2q,
                w2s,
                w2_arr,
                w2s_smem.iterator,
                t_start * Int32(NV),
                vocab,
                tid,
            )
            cute.arch.cp_async_commit_group()

        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()

        if warp == Int32(0):
            cute.arch.alloc_tmem(self.tmem_cols, taddr)
            cute.arch.relinquish_tmem_alloc_permit()

        if tid < Int32(MT):
            tok_id = Int32(0)
            crow = Int32(-1)
            temp = Float32(0.0)
            inv_t = Float32(1.0)
            es = Float32(0.0)
            isc = Float32(1.0)
            if tid < blk_reqs:
                req_g = req_base + tid
                tok_id = min(max(Int32(prev_in[req_g]), Int32(0)), w1_rows - Int32(1))
                es = Float32(w1s[tok_id])
                if cutlass.const_expr(self.calibrate):
                    isc = Float32(
                        inv_scale[Int64(req_g) * inv_scale_stride + Int64(step_idx)]
                    )
                req = Int32(idx_map[req_g])
                if req >= Int32(0):
                    temp = Float32(temperature[req])
                    if temp != Float32(0.0):
                        inv_t = div_full(Float32(1.0), temp)
                    crow = req
            previous_s[tid] = tok_id
            emb_scale_s[tid] = es
            inv_scale_s[tid] = isc
            crows_s[tid] = crow
            temps_s[tid] = temp
            inv_t_s[tid] = inv_t

        cute.arch.sync_threads()
        tmem_base = cute.make_tensor(taddr, cute.make_layout(1))[0]

        base_aligned = ((base_stride0 & Int64(7)) == Int64(0)) & (
            (base_stride1 & Int64(7)) == Int64(0)
        )
        cache_aligned = ((cache_stride0 & Int64(7)) == Int64(0)) & (
            (cache_stride1 & Int64(7)) == Int64(0)
        )
        step_base_off = Int64(step_idx) * base_stride1
        step_cache_off = Int64(step_idx) * cache_stride1

        piece = tid & Int32(7)
        r_step = tid >> Int32(3)
        r_stride = self.threads // 8
        for kb in cutlass.range_constexpr(2):
            kb_dst = Int32(kb * self.w1_block_bytes)
            kb_col = Int64(kb * 128) + Int64(piece * Int32(16))
            for s in cutlass.range_constexpr(max(1, MT // r_stride)):
                r = Int32(s * r_stride) + r_step
                if r < blk_reqs:
                    src = (
                        w1q.iterator
                        + Int64(previous_s[r]) * Int64(_HB_RANK_FIXED)
                        + kb_col
                    )
                    dst_off = (
                        kb_dst + r * Int32(128) + ((piece ^ (r & Int32(7))) * Int32(16))
                    )
                    copy_g2s_l1_v4(w1_arr + dst_off, src)

        if t_start < t_end:
            f0 = t_start * Int32(NV)
            self.stage_base_swizzled(
                base.iterator,
                base_smem.iterator,
                req_base,
                blk_reqs,
                base_stride0,
                step_base_off,
                f0,
                vocab,
                (f0 + Int32(NV) <= vocab) & base_aligned,
                tid,
            )
        cute.arch.cp_async_commit_group()

        if cutlass.const_expr(MT == 128):
            my_req = warp_in_wg * Int32(32) + lane
            my_active = my_req < blk_reqs
        else:
            my_req = warp_in_wg * Int32(16) + lane
            my_active = (lane < Int32(16)) & (my_req < blk_reqs)
        my_es = emb_scale_s[my_req] if my_active else Float32(0.0)
        my_isc = inv_scale_s[my_req] if my_active else Float32(1.0)
        my_greedy = (
            (temps_s[my_req] == Float32(0.0)) if my_active else cutlass.Boolean(True)
        )
        my_inv_t = inv_t_s[my_req] if my_active else Float32(1.0)
        my_inv_t_l2 = my_inv_t * Float32(_HB_LOG2E_F32)

        wg_c0 = wg * Int32(self.chunks_per_wg)
        wg_col0 = wg_c0 * Int32(8)
        phase = Int32(0)
        b_idx = Int32(0)

        seg_cur = t_start
        slot = Int32(0)
        while seg_cur < t_end:
            seg_end = min(t_end, (seg_cur // Int32(CT) + Int32(1)) * Int32(CT))
            sm, ss, si, phase, b_idx = self.run_segment(
                seg_cur,
                seg_end,
                w1_base,
                w2_base,
                w2_arr,
                w2s_smem,
                base_smem,
                tmem_base,
                mbar,
                w2q,
                w2s,
                base,
                cache,
                crows_s,
                req_base,
                blk_reqs,
                base_stride0,
                step_base_off,
                cache_stride0,
                step_cache_off,
                base_aligned,
                cache_aligned,
                vocab,
                tid,
                warp,
                warp_in_wg,
                wg_c0,
                wg_col0,
                my_req,
                my_active,
                my_es,
                my_isc,
                my_inv_t,
                my_inv_t_l2,
                my_greedy,
                phase,
                b_idx,
                t_end,
            )
            if my_active:
                red_f32[wg, Int32(0), my_req] = sm
                red_f32[wg, Int32(1), my_req] = ss
                red_i32[wg, my_req] = si
            cute.arch.sync_threads()
            if (wg == Int32(0)) & my_active:
                fm = red_f32[Int32(0), Int32(0), my_req]
                fs = red_f32[Int32(0), Int32(1), my_req]
                fi = red_i32[Int32(0), my_req]
                for w_i in cutlass.range_constexpr(1, self.num_wg):
                    fm, fs, fi = _hb_merge_stats(
                        fm,
                        fs,
                        fi,
                        red_f32[Int32(w_i), Int32(0), my_req],
                        red_f32[Int32(w_i), Int32(1), my_req],
                        red_i32[Int32(w_i), my_req],
                        my_greedy,
                    )
                off_g = Int64(req_base + my_req) * part_stride + Int64(
                    Int32(by) * Int32(MS) + slot
                )
                part_max[off_g] = fm
                part_sum[off_g] = fs
                part_arg[off_g] = fi
            seg_cur = seg_end
            slot = slot + Int32(1)

        _tcgen05.fence_before_thread_sync()
        cute.arch.sync_threads()
        if warp == Int32(0):
            _tcgen05.fence_after_thread_sync()
            cute.arch.dealloc_tmem(
                cute.make_ptr(Int32, tmem_base, cute.AddressSpace.tmem), self.tmem_cols
            )

        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()


def _high_b_vb(num_reqs: int) -> int:
    """Adaptive vocab chunk size targeting ~514 CTAs (~3.48 CTAs/SM on B200)."""
    if num_reqs <= 32:
        return 512
    if num_reqs <= 64:
        return 1024
    return 2048


def _flipped_grid_config(
    num_reqs: int, vocab: int, vb: int, sm_count: int
) -> tuple[int, int, int, int, int, int] | None:
    """Return `(m_tile, n_vocab, num_wg, grid_y, max_slots, max_span)` for the
    flipped SM100 tcgen05 kernel (`B > 32`), or `None` to use the non-flipped
    `M=128v, N=32r` kernel (`B <= 32` or small vocab).
    """
    if num_reqs <= 32 or sm_count <= 0:
        return None
    if num_reqs <= 64:
        m_tile, n_vocab, num_wg, target_gy = 64, 64, 2, 4 * sm_count
    else:
        m_tile, n_vocab, num_wg, target_gy = 128, 64, 4, 2 * sm_count
    if vb % n_vocab != 0:
        return None
    total_tiles = (vocab + n_vocab - 1) // n_vocab
    if total_tiles < 4:
        return None
    grid_y = min(target_gy, total_tiles // 4)
    if grid_y <= 0:
        return None
    ct = vb // n_vocab
    max_t = (total_tiles + grid_y - 1) // grid_y
    min_t = total_tiles // grid_y
    max_slots = 2 + max(0, max_t - 2) // ct if max_t >= 2 else 1
    max_span = 2 + max(0, ct - 2) // min_t if ct >= 2 else 1
    return m_tile, n_vocab, num_wg, grid_y, max_slots, max_span


class CuTeDSLFp8MarkovHighB:
    """SM100 tcgen05 two-stage runner for high-concurrency FP8 Markov (`B > 16`)."""

    def __init__(
        self,
        vocab: int,
        rank: int,
        max_rows: int,
        device: torch.device,
        *,
        pdl: bool = True,
    ):
        assert rank == _HB_RANK_FIXED
        self.vocab = vocab
        self.rank = rank
        self.max_rows = max_rows
        self.device = torch.device(device)
        self.pdl = pdl
        self.sm_count = torch.cuda.get_device_properties(
            self.device
        ).multi_processor_count
        max_stride = (vocab + 511) // 512
        for probe_b in (64, 128):
            cfg = _flipped_grid_config(
                probe_b, vocab, _high_b_vb(probe_b), self.sm_count
            )
            if cfg is not None:
                max_stride = max(max_stride, cfg[3] * cfg[4])
        self._out_max_buf = torch.empty(
            max_rows * max_stride, dtype=torch.float32, device=self.device
        )
        self._out_sum_buf = torch.empty(
            max_rows * max_stride, dtype=torch.float32, device=self.device
        )
        self._out_arg_buf = torch.empty(
            max_rows * max_stride, dtype=torch.int64, device=self.device
        )
        self._part_arg_i32_buf = torch.empty(
            max_rows * max_stride, dtype=torch.int32, device=self.device
        )
        self._prev_buf = torch.empty(max_rows, dtype=torch.int64, device=self.device)
        self._dummy_inv_scale = torch.ones(
            1, 1, dtype=torch.float32, device=self.device
        )
        self._compiled: dict[tuple[int, bool, torch.dtype], object] = {}
        self._compiled_flipped: dict[
            tuple[int, int, int, int, int, bool, torch.dtype], object
        ] = {}

    def _get(self, vb: int, calibrate: bool, idx_dtype: torch.dtype = torch.int32):
        key = (vb, calibrate, idx_dtype)
        fn = self._compiled.get(key)
        if fn is not None:
            return fn
        kern = Fp8MarkovTcgen05TwoStageKernel(vb=vb, calibrate=calibrate, pdl=self.pdl)
        d = self.device
        nt = _HB_N_TILE
        nb = (self.vocab + vb - 1) // vb
        prev = torch.zeros(nt, dtype=torch.int64, device=d)
        w1q = torch.zeros(self.vocab, self.rank, dtype=torch.float8_e4m3fn, device=d)
        w1s = torch.ones(self.vocab, dtype=torch.float32, device=d)
        w2q = torch.zeros(self.vocab, self.rank, dtype=torch.float8_e4m3fn, device=d)
        w2s = torch.ones(self.vocab, dtype=torch.float32, device=d)
        base = torch.zeros(nt, 1, self.vocab, dtype=torch.bfloat16, device=d)
        cache = torch.zeros(nt, 1, self.vocab, dtype=torch.bfloat16, device=d)
        iscale = torch.ones(nt, 1, dtype=torch.float32, device=d)
        imap = torch.zeros(nt, dtype=idx_dtype, device=d)
        temp = torch.ones(nt, dtype=torch.float32, device=d)
        om = torch.zeros(nt * nb, dtype=torch.float32, device=d)
        os_ = torch.zeros(nt * nb, dtype=torch.float32, device=d)
        oa = torch.zeros(nt * nb, dtype=torch.int64, device=d)
        fn = cute.compile(
            kern,
            dynamic_view(prev, 8),
            dynamic_view(_flat_view(w1q, torch.uint8), 16),
            dynamic_view(w1s, 4),
            dynamic_view(_flat_view(w2q, torch.uint8), 16),
            dynamic_view(w2s, 16),
            dynamic_view(_flat_view(base, torch.uint16), 16),
            dynamic_view(_flat_view(cache, torch.uint16), 16),
            dynamic_view(_flat_view(iscale), 4),
            dynamic_view(imap, 4),
            dynamic_view(temp, 4),
            dynamic_view(om, 16),
            dynamic_view(os_, 16),
            dynamic_view(oa, 16),
            Int32(nt),
            Int32(self.vocab),
            Int32(self.vocab),
            Int32(0),
            Int32(1),
            Int32(nb),
            Int64(self.vocab),
            Int64(self.vocab),
            Int64(self.vocab),
            Int64(self.vocab),
            Int64(1),
            Int64(nb),
            launch_stream(d),
            options="--enable-tvm-ffi",
        )
        self._compiled[key] = fn
        return fn

    def _get_flipped(
        self,
        m_tile: int,
        n_vocab: int,
        vb: int,
        num_wg: int,
        max_slots: int,
        calibrate: bool,
        idx_dtype: torch.dtype = torch.int32,
    ):
        key = (m_tile, n_vocab, vb, num_wg, max_slots, calibrate, idx_dtype)
        fn = self._compiled_flipped.get(key)
        if fn is not None:
            return fn
        kern = Fp8MarkovTcgen05FlippedExactGridKernel(
            m_tile=m_tile,
            n_vocab=n_vocab,
            vb=vb,
            num_wg=num_wg,
            max_slots=max_slots,
            calibrate=calibrate,
            pdl=self.pdl,
        )
        d = self.device
        gy = 1
        pstride = gy * max_slots
        prev = torch.zeros(m_tile, dtype=torch.int64, device=d)
        w1q = torch.zeros(self.vocab, self.rank, dtype=torch.float8_e4m3fn, device=d)
        w1s = torch.ones(self.vocab, dtype=torch.float32, device=d)
        w2q = torch.zeros(self.vocab, self.rank, dtype=torch.float8_e4m3fn, device=d)
        w2s = torch.ones(self.vocab, dtype=torch.float32, device=d)
        base = torch.zeros(m_tile, 1, self.vocab, dtype=torch.bfloat16, device=d)
        cache = torch.zeros(m_tile, 1, self.vocab, dtype=torch.bfloat16, device=d)
        iscale = torch.ones(m_tile, 1, dtype=torch.float32, device=d)
        imap = torch.zeros(m_tile, dtype=idx_dtype, device=d)
        temp = torch.ones(m_tile, dtype=torch.float32, device=d)
        pm = torch.zeros(m_tile * pstride, dtype=torch.float32, device=d)
        ps = torch.zeros(m_tile * pstride, dtype=torch.float32, device=d)
        pa = torch.zeros(m_tile * pstride, dtype=torch.int32, device=d)
        fn = cute.compile(
            kern,
            dynamic_view(prev, 8),
            dynamic_view(_flat_view(w1q, torch.uint8), 16),
            dynamic_view(w1s, 4),
            dynamic_view(_flat_view(w2q, torch.uint8), 16),
            dynamic_view(w2s, 16),
            dynamic_view(_flat_view(base, torch.uint16), 16),
            dynamic_view(_flat_view(cache, torch.uint16), 16),
            dynamic_view(_flat_view(iscale), 4),
            dynamic_view(imap, 4),
            dynamic_view(temp, 4),
            dynamic_view(pm, 16),
            dynamic_view(ps, 16),
            dynamic_view(pa, 16),
            Int32(m_tile),
            Int32(self.vocab),
            Int32(self.vocab),
            Int32(0),
            Int32(gy),
            Int64(self.vocab),
            Int64(self.vocab),
            Int64(self.vocab),
            Int64(self.vocab),
            Int64(1),
            Int64(pstride),
            launch_stream(d),
            options="--enable-tvm-ffi",
        )
        self._compiled_flipped[key] = fn
        return fn

    def run(
        self,
        num_reqs: int,
        prev: torch.Tensor,
        base_logits: torch.Tensor,
        w1: tuple[torch.Tensor, torch.Tensor],
        w2: tuple[torch.Tensor, torch.Tensor],
        cache: torch.Tensor,
        idx_mapping: torch.Tensor,
        pos: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        tokens: torch.Tensor,
        inv_scale: torch.Tensor | None = None,
    ) -> None:
        from vllm.triton_utils import triton

        from .fp8_markov import (
            _DRAFT_NOISE_SALT,
            _fp8_markov_two_stage_select_kernel,
        )

        n_spec = base_logits.shape[1]
        if n_spec <= 0 or num_reqs <= 0:
            return
        vb = _high_b_vb(num_reqs)
        nb = (self.vocab + vb - 1) // vb
        pnb = triton.next_power_of_2(nb)

        w1_q, w1_s = w1
        w2_q, w2_s = w2
        w1_s_flat = w1_s.reshape(-1)
        w2_s_flat = w2_s.reshape(-1)
        calibrate = inv_scale is not None
        prev_i64 = prev if prev.dtype == torch.int64 else prev.to(torch.int64)
        idx_t = (
            idx_mapping
            if idx_mapping.dtype in (torch.int32, torch.int64)
            else idx_mapping.to(torch.int32)
        )
        temp_f32 = (
            temperature
            if temperature.dtype == torch.float32
            else temperature.to(torch.float32)
        )
        iscale_t = inv_scale if inv_scale is not None else self._dummy_inv_scale
        if iscale_t.dtype != torch.float32:
            iscale_t = iscale_t.to(torch.float32)
        iscale_s0 = iscale_t.stride(0) if calibrate else 1

        w1_u8 = _flat_view(w1_q, torch.uint8)
        w2_u8 = _flat_view(w2_q, torch.uint8)
        base_u16 = _flat_view(base_logits, torch.uint16)
        cache_u16 = _flat_view(cache, torch.uint16)
        iscale_flat = _flat_view(iscale_t)

        b_s0, b_s1 = base_logits.stride(0), base_logits.stride(1)
        c_s0, c_s1 = cache.stride(0), cache.stride(1)

        s = launch_stream(self.device)
        sel_launch_pdl = {"launch_pdl": True} if self.pdl else {}
        cur_prev = prev_i64
        w1_rows = w1_q.shape[0]
        vocab = self.vocab

        fcfg = _flipped_grid_config(num_reqs, vocab, vb, self.sm_count)
        if fcfg is not None:
            m_tile, n_vocab, num_wg, grid_y, max_slots, max_span = fcfg
            step_fn = self._get_flipped(
                m_tile, n_vocab, vb, num_wg, max_slots, calibrate, idx_t.dtype
            )
            part_stride = grid_y * max_slots
            n_elems = num_reqs * part_stride
            om_flat = self._out_max_buf[:n_elems]
            os_flat = self._out_sum_buf[:n_elems]
            oa_flat = self._part_arg_i32_buf[:n_elems]
            out_max = om_flat.view(num_reqs, part_stride)
            out_sum = os_flat.view(num_reqs, part_stride)
            out_arg = oa_flat.view(num_reqs, part_stride)
            for step in range(n_spec):
                step_fn(
                    cur_prev,
                    w1_u8,
                    w1_s_flat,
                    w2_u8,
                    w2_s_flat,
                    base_u16,
                    cache_u16,
                    iscale_flat,
                    idx_t,
                    temp_f32,
                    om_flat,
                    os_flat,
                    oa_flat,
                    num_reqs,
                    vocab,
                    w1_rows,
                    step,
                    grid_y,
                    b_s0,
                    b_s1,
                    c_s0,
                    c_s1,
                    iscale_s0,
                    part_stride,
                    s,
                )
                last = step == n_spec - 1
                _fp8_markov_two_stage_select_kernel[(num_reqs,)](
                    out_max,
                    out_sum,
                    out_arg,
                    self._prev_buf,
                    tokens,
                    tokens.stride(0),
                    cache,
                    c_s0,
                    c_s1,
                    idx_t,
                    pos,
                    temp_f32,
                    seeds,
                    self.vocab,
                    STEP=step,
                    NB=nb,
                    PNB=pnb,
                    VB=vb,
                    SALT=_DRAFT_NOISE_SALT,
                    WRITE_PREV=not last,
                    PDL=self.pdl,
                    GRID_Y=grid_y,
                    MAX_SLOTS=max_slots,
                    N_VOCAB=n_vocab,
                    MAX_SPAN=max_span,
                    num_warps=4,
                    **sel_launch_pdl,
                )
                cur_prev = self._prev_buf
            return

        step_fn = self._get(vb, calibrate, idx_t.dtype)
        n_elems = num_reqs * nb
        om_flat = self._out_max_buf[:n_elems]
        os_flat = self._out_sum_buf[:n_elems]
        oa_flat = self._out_arg_buf[:n_elems]
        out_max = om_flat.view(num_reqs, nb)
        out_sum = os_flat.view(num_reqs, nb)
        out_arg = oa_flat.view(num_reqs, nb)
        num_req_blks = (num_reqs + _HB_N_TILE - 1) // _HB_N_TILE
        for step in range(n_spec):
            step_fn(
                cur_prev,
                w1_u8,
                w1_s_flat,
                w2_u8,
                w2_s_flat,
                base_u16,
                cache_u16,
                iscale_flat,
                idx_t,
                temp_f32,
                om_flat,
                os_flat,
                oa_flat,
                num_reqs,
                vocab,
                w1_rows,
                step,
                num_req_blks,
                nb,
                b_s0,
                b_s1,
                c_s0,
                c_s1,
                iscale_s0,
                nb,
                s,
            )
            last = step == n_spec - 1
            _fp8_markov_two_stage_select_kernel[(num_reqs,)](
                out_max,
                out_sum,
                out_arg,
                self._prev_buf,
                tokens,
                tokens.stride(0),
                cache,
                c_s0,
                c_s1,
                idx_t,
                pos,
                temp_f32,
                seeds,
                self.vocab,
                STEP=step,
                NB=nb,
                PNB=pnb,
                VB=vb,
                SALT=_DRAFT_NOISE_SALT,
                WRITE_PREV=not last,
                PDL=self.pdl,
                num_warps=4,
                **sel_launch_pdl,
            )
            cur_prev = self._prev_buf
