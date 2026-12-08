# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo global-layer verify-decode attention with a tcgen05 main loop.

Same problem, API, workspace and merge tail as ergo_attn.py (9 query tokens x
8 heads of one KV head = 72 rows, head_dim 128, FP8 E4M3 paged cache, BF16 q
and output, causal over the 9 new tokens, NCL clusters of 8 CTAs).

Main loop, A and B swapped (tokens are M), 128-token tiles (one page):
  S^T [128 tokens, 144] = K [128, 128 dims] . Qhl^T       (kind::f8f6f4)
  O^T [128 dims, 144]  += V^T [128 dims, 128] . Phl^T     (A, B MN-major)
K and V go straight from the TMA ring (no conversion). The 144 columns are
the 72 rows as (hi, lo) FP8 pairs, ordered (hi r, hi r+1, lo r, lo r+1)
for even r so packed f32x2 math reads aligned register pairs: x ~ hi + lo / 16 with
hi = e4m3(x), lo = e4m3(16 (x - hi)), which keeps Q (scaled per row by a
power of two) nearly exact and P at ~8 significant bits.

Softmax: warp w < 8 owns tensor-memory lanes 32 (w % 4) + [0, 32) (one token
a thread) and rows 36 (w // 4) + [0, 36). The running max per row is lazy:
it moves only when a tile's score exceeds it by more than RESCALE (log2)
anywhere in the 128 tokens (votes over the 4 warps of a row half); then the
exact tile max is reduced, l and O rescaled. l is summed per thread and
reduced once at the end.
"""

import os
from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental.cuda import (
    TensorMap,
    TensorMapFloatOOBFill,
    TensorMapL2Promotion,
    TensorMapSwizzle,
    create_tensor_map_tiled,
)

from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.primitives import (  # noqa: E501
    _asm,
    _ir,
    _ordered,
    _unpack,
    add_ftz_f32,
    atomic_add1_acq_rel_u32_address,
    atomic_exch_zero_u32_address,
    bf16x2_to_f32x2,
    ex2_approx_ftz,
    fence_mbarrier_init_cluster,
    fma_ftz_f32,
    global_timer_ns,
    load_global_nc_s32_or,
    load_shared_f32_address,
    load_shared_f32x2_address,
    load_shared_f32x4_address,
    load_shared_u32x4_unpacked,
    map_shared_address_to_peer,
    max_ftz_f32,
    mbarrier_arrive_address,
    mbarrier_arrive_expect_tx_address,
    mbarrier_init_address,
    mbarrier_try_wait_phase0_cluster,
    mbarrier_wait_address,
    mul_ftz_f32,
    pack_bf16x2_rn,
    rcp_approx_ftz,
    store_global_f32_address,
    store_shared_f32_address,
    sub_ftz_f32,
    tma_load_2d,
)

# --- Shared PTX & merge helpers (inlined for self-containment) ---
SLOT_BYTES = 272
LSE = 256


@dsl_user_op
def prmt(a: Uint32, b: Uint32, selector: int, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            _ir((Uint32(a), Uint32(b)), loc=loc, ip=ip),
            f"prmt.b32 $0, $1, $2, {selector};",
            "=r,r,r",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def pack_f16x2_rn(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            _ir((Float32(hi), Float32(lo)), loc=loc, ip=ip),
            "cvt.rn.f16x2.f32 $0, $1, $2;",
            "=r,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def load_global_u32x4(address: Int64, *, loc=None, ip=None) -> tuple:
    """A coherent 16-byte load in program order (after griddepcontrol.wait)."""
    struct = _ordered(
        "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        (Int64(address),),
        loc,
        ip,
        llvm.StructType.get_literal([T.i32()] * 4),
    )
    return _unpack(struct, Uint32, 4, loc=loc, ip=ip)


@dsl_user_op
def store_global_u32x4_words(address: Int64, words, *, loc=None, ip=None):
    _ordered(
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        (Int64(address), *(Uint32(w) for w in words)),
        loc,
        ip,
    )


@dsl_user_op
def fence_proxy_async_shared(*, loc=None, ip=None) -> None:
    """Make this thread's shared-memory writes visible to the async proxy."""
    _ordered("fence.proxy.async.shared::cta;", "~{memory}", (), loc, ip)


@dsl_user_op
def bulk_copy_to_peer(
    dst: Int32, src: Int32, size: Int32, bar: Int32, *, loc=None, ip=None
):
    """Bulk-copy `size` bytes of this CTA's shared `src` to cluster address
    `dst`, completing on the cluster mbarrier `bar`."""
    _ordered(
        "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes "
        "[$0], [$1], $2, [$3];",
        "r,r,r,r,~{memory}",
        (Int32(dst), Int32(src), Int32(size), Int32(bar)),
        loc,
        ip,
    )


@dsl_user_op
def mask_score(x: Float32, key: Int32, last: Int32, *, loc=None, ip=None) -> Float32:
    """X for key <= last, else -inf."""
    return Float32(
        _asm(
            T.f32(),
            _ir((Float32(x), Int32(key), Int32(last)), loc=loc, ip=ip),
            "{\n\t.reg .pred p;\n\tsetp.le.s32 p, $2, $3;\n\t"
            "selp.f32 $0, $1, 0fFF800000, p;\n\t}",
            "=f,f,r,r",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def warp_any(pred: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            _ir((Int32(pred),), loc=loc, ip=ip),
            "{\n\t.reg .pred p, q;\n\tsetp.ne.s32 p, $1, 0;\n\t"
            "vote.sync.any.pred q, p, 0xffffffff;\n\tselp.u32 $0, 1, 0, q;\n\t}",
            "=r,r",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def lg2_approx_ftz(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            _ir((Float32(x),), loc=loc, ip=ip),
            "lg2.approx.ftz.f32 $0, $1;",
            "=f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def positive_or_zero(x: Float32, y: Float32, *, loc=None, ip=None) -> Float32:
    """Y where x > 0, else 0."""
    return Float32(
        _asm(
            T.f32(),
            _ir((Float32(x), Float32(y)), loc=loc, ip=ip),
            "{\n\t.reg .pred p;\n\tsetp.gt.f32 p, $1, 0f00000000;\n\t"
            "selp.f32 $0, $2, 0f00000000, p;\n\t}",
            "=f,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f16x2_to_f32x2(word: Uint32, *, loc=None, ip=None) -> tuple:
    pair = _asm(
        llvm.StructType.get_literal([T.f32()] * 2),
        [Uint32(word).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b16 lo, hi;\n\tmov.b32 {lo, hi}, $2;\n\t"
        "cvt.f32.f16 $0, lo;\n\tcvt.f32.f16 $1, hi;\n\t}",
        "=f,=f,r",
        side_effects=False,
        loc=loc,
        ip=ip,
    )
    return _unpack(pair, Float32, 2, loc=loc, ip=ip)


@dsl_user_op
def load_global_cg_u32x4(address: Int64, *, loc=None, ip=None) -> tuple:
    struct = _ordered(
        "ld.global.cg.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        (Int64(address),),
        loc,
        ip,
        llvm.StructType.get_literal([T.i32()] * 4),
    )
    return _unpack(struct, Uint32, 4, loc=loc, ip=ip)


@dsl_user_op
def load_global_cg_f32(address: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _ordered(
            "ld.global.cg.f32 $0, [$1];", "=f,l", (Int64(address),), loc, ip, T.f32()
        )
    )


@cute.jit
def _wait_phase0(bar: Int32) -> None:
    done = Int32(0)
    while done == Int32(0):
        done = mbarrier_try_wait_phase0_cluster(bar)


D = 128
HEADS = 8
QT = 9
ROWS = QT * HEADS  # 72
NCOL = 2 * ROWS  # 144: (hi, lo) per row
TILE = 128
STAGES = 4
CLUSTER = HEADS
SOFT = 16  # softmax warps: warp w owns lanes 32*(w%4)+[0,32), rows RH*(w//4)+[0,RH)
GROUPS = SOFT // 4
RH = ROWS // GROUPS  # 18 rows per softmax warp
BAR_SOFT = 1 + GROUPS  # named barrier of all softmax warps (1 .. GROUPS: a row group)
PRODUCER = SOFT
MMA_WARP = SOFT + 1  # QK issuer, owns the tensor memory
PV_WARP = SOFT + 2  # PV issuer
WARPS = SOFT + 3
THREADS = 32 * WARPS
NEG_BIG = -1e30
NEG_INF = float("-inf")
EX2_F16 = os.environ.get("EX2_F16", "1") == "1"  # A/B switch
RESCALE = 8.0  # P <= 256 < 448 (E4M3 max)
LOG2E = 1.4426950408889634

# Shared memory (1024-aligned base).
STAGE_BYTES = 2 * TILE * 128  # K | V, 16 KiB each
P_BYTES = 9 * 2048  # P^T: [9 chunks of 16 columns][128 tokens][16 B]
PBUF = 2  # P buffers: softmax(i) waits only for PV(i - PBUF)
S_RING = 0
S_Q = S_RING + STAGES * STAGE_BYTES  # [144 rows][128 B] SW128 K-major
S_P = S_Q + NCOL * 128
S_RECV = S_P + PBUF * P_BYTES
S_C = S_RECV + CLUSTER * QT * SLOT_BYTES  # per-row score factor [72] f32
S_VOTE = S_C + 4 * ROWS  # [2 parity][GROUPS][4 warps] u32
S_RMAX = S_VOTE + 2 * GROUPS * 16  # [GROUPS][RH][4 warps] f32
S_LSUM = S_RMAX + GROUPS * 4 * RH * 4  # [ROWS] f32
S_BT = S_LSUM + 4 * ROWS  # this CTA's tile rows (<= MAX_TILES)
DEBUG_CTA_BYTES = 4096  # debug: tile events, loop and staging cycles a CTA
MAX_TILES = 256  # tiles a CTA: seq_len <= 256 * 128 * 8 NCL
S_BARS = S_BT + 4 * MAX_TILES
B_FULL = S_BARS
B_EMPTY = B_FULL + 8 * STAGES
B_SFULL = B_EMPTY + 8 * STAGES
B_SEMPTY = B_SFULL + 16
B_PFULL = B_SEMPTY + 16
B_PEMPTY = B_PFULL + 8 * PBUF
B_QFULL = B_PEMPTY + 8 * PBUF
B_ODONE = B_QFULL + 8
B_TMEM = B_ODONE + 8
B_RECV = B_TMEM + 8
S_TADDR = B_RECV + 8
S_FLAG = S_TADDR + 8
S_EV = S_FLAG + 8
SMEM_BYTES = S_EV + 16
assert S_Q % 1024 == 0 and S_P % 1024 == 0
assert CLUSTER * QT * SLOT_BYTES <= STAGES * STAGE_BYTES
assert SMEM_BYTES <= 232448

# Tensor memory columns: S double buffer, then O.
T_S = 0
T_O = 2 * NCOL

IDESC_QK = (1 << 4) | ((NCOL >> 3) << 17) | ((TILE >> 4) << 24)  # E4M3 x E4M3 -> F32
IDESC_PV = IDESC_QK | (1 << 15) | (1 << 16)  # A, B MN-major
SW128 = 2


def _desc(lbo: int, sbo: int, swizzle: int) -> int:
    return ((lbo >> 4) << 16) | ((sbo >> 4) << 32) | (1 << 46) | (swizzle << 61)


DESC_KMAJ = _desc(16, 1024, SW128)  # K tile, Q: 8-row groups 1024 B apart
DESC_V = _desc(8192, 1024, SW128)  # V^T: dims contiguous, 8 tokens 1024 B apart
DESC_P = _desc(
    128, 2048, 0
)  # P^T: 8-token core matrices 128 B, 16-column chunks 2048 B


# --- PTX wrappers ------------------------------------------------------------


@dsl_user_op
def bar_sync(bar_id: Int32, count: int, *, loc=None, ip=None) -> None:
    _ordered(f"bar.sync $0, {count};", "r", (Int32(bar_id),), loc, ip)


@dsl_user_op
def tmem_alloc(dst: Int32, *, loc=None, ip=None) -> None:
    _ordered(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$0], 512;",
        "r",
        (Int32(dst),),
        loc,
        ip,
    )


@dsl_user_op
def tmem_relinquish(*, loc=None, ip=None) -> None:
    _ordered(
        "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;", "", (), loc, ip
    )


@dsl_user_op
def tmem_dealloc(taddr: Int32, *, loc=None, ip=None) -> None:
    _ordered(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 $0, 512;",
        "r",
        (Int32(taddr),),
        loc,
        ip,
    )


@dsl_user_op
def tc_fence_before(*, loc=None, ip=None) -> None:
    _ordered("tcgen05.fence::before_thread_sync;", "~{memory}", (), loc, ip)


@dsl_user_op
def tc_fence_after(*, loc=None, ip=None) -> None:
    _ordered("tcgen05.fence::after_thread_sync;", "~{memory}", (), loc, ip)


@dsl_user_op
def tmem_wait_ld(*, loc=None, ip=None) -> None:
    _ordered("tcgen05.wait::ld.sync.aligned;", "~{memory}", (), loc, ip)


@dsl_user_op
def tmem_wait_st(*, loc=None, ip=None) -> None:
    _ordered("tcgen05.wait::st.sync.aligned;", "~{memory}", (), loc, ip)


@dsl_user_op
def tmem_ld8(taddr: Int32, *, loc=None, ip=None) -> tuple:
    struct = _ordered(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=f,=f,=f,=f,=f,=f,=f,=f,r",
        (Int32(taddr),),
        loc,
        ip,
        llvm.StructType.get_literal([T.f32()] * 8),
    )
    return _unpack(struct, Float32, 8, loc=loc, ip=ip)


@dsl_user_op
def tmem_ld4(taddr: Int32, *, loc=None, ip=None) -> tuple:
    struct = _ordered(
        "tcgen05.ld.sync.aligned.32x32b.x4.b32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        (Int32(taddr),),
        loc,
        ip,
        llvm.StructType.get_literal([T.f32()] * 4),
    )
    return _unpack(struct, Float32, 4, loc=loc, ip=ip)


@dsl_user_op
def tmem_st4(taddr: Int32, values, *, loc=None, ip=None) -> None:
    _ordered(
        "tcgen05.st.sync.aligned.32x32b.x4.b32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f",
        (Int32(taddr), *(Float32(v) for v in values)),
        loc,
        ip,
    )


@dsl_user_op
def tmem_st8(taddr: Int32, values, *, loc=None, ip=None) -> None:
    _ordered(
        "tcgen05.st.sync.aligned.32x32b.x8.b32 [$0], {$1, $2, $3, $4, $5, $6, $7, $8};",
        "r,f,f,f,f,f,f,f,f",
        (Int32(taddr), *(Float32(v) for v in values)),
        loc,
        ip,
    )


@dsl_user_op
def umma(
    dtmem: Int32,
    adesc: Int64,
    bdesc: Int64,
    idesc: int,
    acc: Int32,
    *,
    loc=None,
    ip=None,
):
    _ordered(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, $3, 0;\n\t"
        f"tcgen05.mma.cta_group::1.kind::f8f6f4 [$0], $1, $2, {idesc}, p;\n\t}}",
        "r,l,l,r",
        (Int32(dtmem), Int64(adesc), Int64(bdesc), Int32(acc)),
        loc,
        ip,
    )


@dsl_user_op
def umma_commit(bar: Int32, *, loc=None, ip=None) -> None:
    _ordered(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$0];",
        "r",
        (Int32(bar),),
        loc,
        ip,
    )


@dsl_user_op
def quant_hilo_f32(x0: Float32, x1: Float32, *, loc=None, ip=None) -> tuple:
    """(hi, lo) E4M3 pairs (low byte = x0) with lo = e4m3(16 (x - hi)), the
    residual taken exactly in FP32."""
    pair = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        _ir((Float32(x0), Float32(x1)), loc=loc, ip=ip),
        "{\n\t.reg .b16 h, l, a, b;\n\t.reg .b32 hf;\n\t.reg .f32 h0, h1, r0, r1;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 h, $3, $2;\n\t"
        "cvt.rn.f16x2.e4m3x2 hf, h;\n\tmov.b32 {a, b}, hf;\n\t"
        "cvt.f32.f16 h0, a;\n\tcvt.f32.f16 h1, b;\n\t"
        "sub.f32 r0, $2, h0;\n\tsub.f32 r1, $3, h1;\n\t"
        "mul.f32 r0, r0, 0f41800000;\n\tmul.f32 r1, r1, 0f41800000;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 l, r1, r0;\n\t"
        "cvt.u32.u16 $0, h;\n\tcvt.u32.u16 $1, l;\n\t}",
        "=r,=r,f,f",
        side_effects=False,
        loc=loc,
        ip=ip,
    )
    return _unpack(pair, Uint32, 2, loc=loc, ip=ip)


@dsl_user_op
def p_hilo_word(p0: Float32, p1: Float32, *, loc=None, ip=None) -> Uint32:
    """Bytes (hi(p0), lo(p0), hi(p1), lo(p1)); the residual is exact in F16."""
    return Uint32(
        _asm(
            T.i32(),
            _ir((Float32(p0), Float32(p1)), loc=loc, ip=ip),
            "{\n\t.reg .b16 h, l;\n\t.reg .b32 hf, pf, d, w;\n\t"
            "cvt.rn.satfinite.e4m3x2.f32 h, $2, $1;\n\t"
            "cvt.rn.f16x2.e4m3x2 hf, h;\n\t"
            "cvt.rn.f16x2.f32 pf, $2, $1;\n\t"
            "sub.rn.f16x2 d, pf, hf;\n\t"
            "mov.b32 w, 0x4C004C00;\n\tmul.rn.f16x2 d, d, w;\n\t"
            "cvt.rn.satfinite.e4m3x2.f16x2 l, d;\n\t"
            "mov.b32 w, {h, l};\n\t"
            "prmt.b32 $0, w, 0, 0x3120;\n\t}",
            "=r,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f32_from_bits(bits: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            _ir((Int32(bits),), loc=loc, ip=ip),
            "mov.b32 $0, $1;",
            "=f,r",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f32_to_bits(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            _ir((Float32(x),), loc=loc, ip=ip),
            "mov.b32 $0, $1;",
            "=r,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def max_abs(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            _ir((Float32(a), Float32(b)), loc=loc, ip=ip),
            "{\n\t.reg .f32 t;\n\tabs.f32 t, $2;\n\tmax.f32 $0, $1, t;\n\t}",
            "=f,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def store_shared_u32x2(
    address: Int32, w0: Uint32, w1: Uint32, *, loc=None, ip=None
) -> None:
    _ordered(
        "st.shared.v2.u32 [$0], {$1, $2};",
        "r,r,r",
        (Int32(address), Uint32(w0), Uint32(w1)),
        loc,
        ip,
    )


@dsl_user_op
def store_shared_u32x4(address: Int32, words, *, loc=None, ip=None) -> None:
    _ordered(
        "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        (Int32(address), *(Uint32(w) for w in words)),
        loc,
        ip,
    )


@dsl_user_op
def store_shared_u32(address: Int32, w: Uint32, *, loc=None, ip=None) -> None:
    _ordered("st.shared.u32 [$0], $1;", "r,r", (Int32(address), Uint32(w)), loc, ip)


@dsl_user_op
def store_shared_f16(address: Int32, x: Float32, *, loc=None, ip=None) -> None:
    _ordered(
        "{\n\t.reg .b16 h;\n\tcvt.rn.f16.f32 h, $1;\n\tst.shared.b16 [$0], h;\n\t}",
        "r,f",
        (Int32(address), Float32(x)),
        loc,
        ip,
    )


@dsl_user_op
def load_shared_u32_address(address: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _ordered("ld.shared.u32 $0, [$1];", "=r,r", (Int32(address),), loc, ip, T.i32())
    )


@dsl_user_op
def store_global_f32x4(address: Int64, values, *, loc=None, ip=None) -> None:
    _ordered(
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        (Int64(address), *(Float32(v) for v in values)),
        loc,
        ip,
    )


@dsl_user_op
def clock64(*, loc=None, ip=None) -> Int64:
    return Int64(_ordered("mov.u64 $0, %clock64;", "=l", (), loc, ip, T.i64()))


@dsl_user_op
def fma2(a0, a1, b0, b1, c0, c1, *, loc=None, ip=None) -> tuple:
    """(a0 b0 + c0, a1 b1 + c1) as one fma.f32x2."""
    pair = _asm(
        llvm.StructType.get_literal([T.f32()] * 2),
        _ir(tuple(Float32(x) for x in (a0, a1, b0, b1, c0, c1)), loc=loc, ip=ip),
        "{\n\t.reg .b64 a, b, c, d;\n\tmov.b64 a, {$2, $3};\n\tmov.b64 b, {$4, $5};\n\t"
        "mov.b64 c, {$6, $7};\n\tfma.rn.ftz.f32x2 d, a, b, c;\n\t"
        "mov.b64 {$0, $1}, d;\n\t}",
        "=f,=f,f,f,f,f,f,f",
        side_effects=False,
        loc=loc,
        ip=ip,
    )
    return _unpack(pair, Float32, 2, loc=loc, ip=ip)


@dsl_user_op
def add2(a0, a1, b0, b1, *, loc=None, ip=None) -> tuple:
    pair = _asm(
        llvm.StructType.get_literal([T.f32()] * 2),
        _ir(tuple(Float32(x) for x in (a0, a1, b0, b1)), loc=loc, ip=ip),
        "{\n\t.reg .b64 a, b, d;\n\tmov.b64 a, {$2, $3};\n\tmov.b64 b, {$4, $5};\n\t"
        "add.rn.ftz.f32x2 d, a, b;\n\tmov.b64 {$0, $1}, d;\n\t}",
        "=f,=f,f,f,f,f",
        side_effects=False,
        loc=loc,
        ip=ip,
    )
    return _unpack(pair, Float32, 2, loc=loc, ip=ip)


@dsl_user_op
def max3(a, b, c, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            _ir((Float32(a), Float32(b), Float32(c)), loc=loc, ip=ip),
            "max.ftz.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def redux_max(x, *, loc=None, ip=None) -> Float32:
    return Float32(
        _ordered(
            "redux.sync.max.f32 $0, $1, 0xffffffff;",
            "=f,f",
            (Float32(x),),
            loc,
            ip,
            T.f32(),
        )
    )


@dsl_user_op
def p_hilo_word2(p0: Float32, p1: Float32, k16: Uint32, *, loc=None, ip=None) -> Uint32:
    """Bytes (hi(p0), hi(p1), lo(p0), lo(p1)) through F16: hi = e4m3(p),
    lo = e4m3(16 (p - hi)), the residual exact in F16."""
    return Uint32(
        _asm(
            T.i32(),
            _ir((Float32(p0), Float32(p1), Uint32(k16)), loc=loc, ip=ip),
            "{\n\t.reg .b16 h, l;\n\t.reg .b32 hf, pf, d;\n\t"
            "cvt.rn.f16x2.f32 pf, $2, $1;\n\t"
            "cvt.rn.satfinite.e4m3x2.f16x2 h, pf;\n\t"
            "cvt.rn.f16x2.e4m3x2 hf, h;\n\t"
            "sub.rn.f16x2 d, pf, hf;\n\t"
            "mul.rn.f16x2 d, d, $3;\n\t"
            "cvt.rn.satfinite.e4m3x2.f16x2 l, d;\n\t"
            "mov.b32 $0, {h, l};\n\t}",
            "=r,f,f,r",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def p_ex2_hilo(s0, s1, l0, l1, k16: Uint32, *, loc=None, ip=None) -> tuple:
    """P = 2^s as one ex2.f16x2 (f16 error 2^-9.9, below the ~8 bits P keeps);
    returns (P word as in p_hilo_word2, as f32 bits; l0 + p0; l1 + p1)."""
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 3),
        _ir(
            (Float32(s0), Float32(s1), Float32(l0), Float32(l1), Uint32(k16)),
            loc=loc,
            ip=ip,
        ),
        "{\n\t.reg .b16 h, l, e0, e1;\n\t.reg .b32 hf, pf, d;\n\t"
        "cvt.rn.f16x2.f32 pf, $4, $3;\n\t"
        "ex2.approx.f16x2 pf, pf;\n\t"
        "mov.b32 {e0, e1}, pf;\n\t"
        "add.rn.f32.f16 $1, e0, $5;\n\t"
        "add.rn.f32.f16 $2, e1, $6;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 h, pf;\n\t"
        "cvt.rn.f16x2.e4m3x2 hf, h;\n\t"
        "sub.rn.f16x2 d, pf, hf;\n\t"
        "mul.rn.f16x2 d, d, $7;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 l, d;\n\t"
        "mov.b32 $0, {h, l};\n\t}",
        "=f,=f,=f,f,f,f,f,r",
        side_effects=False,
        loc=loc,
        ip=ip,
    )
    return _unpack(out, Float32, 3, loc=loc, ip=ip)


# --- the kernel ----------------------------------------------------------------


class ErgoAttnTcKernel:
    def __init__(
        self,
        ncl: int,
        page: int,
        early_trigger: bool,
        debug: bool = False,
        trigger_end: bool = False,
    ) -> None:
        assert page % TILE == 0
        self.ncl, self.page, self.early, self.debug = ncl, page, early_trigger, debug
        self.end = trigger_end  # trigger dependents only after the output is written

    @cute.jit
    def __call__(
        self,
        q: Int64,
        kv: Int64,
        kv_rows: Int32,
        bt: Int64,
        seq_len: Int64,
        out: Int64,
        workspace: Int64,
        scale_log2: Float32,
        v_scale: Float32,
        stream: cuda.CUstream,
    ) -> None:
        tm = create_tensor_map_tiled(
            kv,
            Uint8,
            [2 * D, kv_rows],
            [2 * D // 16],
            [D, TILE],
            swizzle=TensorMapSwizzle.s128b,
            l2_promotion=TensorMapL2Promotion.l2_256b,
            oob_fill=TensorMapFloatOOBFill.none,
        )
        self.kernel(tm, q, bt, seq_len, out, workspace, scale_log2, v_scale).launch(
            grid=(CLUSTER * self.ncl, 1, 1),
            block=(THREADS, 1, 1),
            cluster=(CLUSTER, 1, 1),
            smem=SMEM_BYTES,
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        tm: cutlass.GridConstant[TensorMap],
        q: Int64,
        bt: Int64,
        seq_len_ptr: Int64,
        out: Int64,
        workspace: Int64,
        scale_log2: Float32,
        v_scale: Float32,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tid >> 5
        lane = tid & 31
        rank = cute.arch.block_idx_in_cluster()
        cl = bidx // CLUSTER
        smem = Int32(cute.arch.get_dyn_smem(Uint8, alignment=1024).toint())
        ring = smem + S_RING
        full = smem + B_FULL
        empty = smem + B_EMPTY
        recv_bar = smem + B_RECV
        tm_ptr = tm.get_ptr().toint()
        stamps = (
            workspace
            + 64
            + Int64(HEADS * self.ncl * QT * SLOT_BYTES)
            + Int64(bidx) * 128
        )
        self.stamp(stamps, 0, tid == Int32(0))

        if tid == Int32(PRODUCER * 32):
            for s in cutlass.range_constexpr(STAGES):
                mbarrier_init_address(full + 8 * s, 1)
                mbarrier_init_address(empty + 8 * s, 1)
            for b in cutlass.range_constexpr(2):
                mbarrier_init_address(smem + B_SFULL + 8 * b, 1)
                mbarrier_init_address(smem + B_SEMPTY + 8 * b, SOFT)
            for b in cutlass.range_constexpr(PBUF):
                mbarrier_init_address(smem + B_PFULL + 8 * b, SOFT)
                mbarrier_init_address(smem + B_PEMPTY + 8 * b, 1)
            mbarrier_init_address(smem + B_QFULL, SOFT)
            mbarrier_init_address(smem + B_ODONE, 1)
            mbarrier_init_address(smem + B_TMEM, 1)
            mbarrier_init_address(recv_bar, 1)
            if const_expr(self.debug):
                evb = (
                    workspace
                    + 64
                    + Int64(HEADS * self.ncl * QT * SLOT_BYTES)
                    + Int64(CLUSTER * self.ncl * 128)
                    + Int64(bidx) * DEBUG_CTA_BYTES
                )
                store_shared_u32(smem + S_EV, Uint32(evb & 0xFFFFFFFF))
                store_shared_u32(smem + S_EV + 4, Uint32(evb >> 32))
            fence_mbarrier_init_cluster()
            mbarrier_arrive_expect_tx_address(
                recv_bar, Int32(CLUSTER * QT * SLOT_BYTES), clobber_memory=True
            )
        cute.arch.barrier()
        cute.arch.cluster_arrive_relaxed()
        if const_expr(self.early):
            cute.arch.griddepcontrol_launch_dependents()

        seq_len = load_global_nc_s32_or(seq_len_ptr, Int32(1), Int32(0))
        ntiles = (seq_len + TILE - 1) // TILE
        nctas = Int32(CLUSTER * self.ncl)
        t_begin = (bidx * ntiles) // nctas
        t_end = ((bidx + 1) * ntiles) // nctas
        count = t_end - t_begin
        new_from = seq_len - QT

        if warp == Int32(PRODUCER):
            # The warp gathers the tiles' cache rows first (one load latency,
            # not one a tile), lane 0 then streams the ring.
            tiles_per_page = self.page // TILE
            for base in range(0, count, 32):
                idx = base + lane
                if idx < count:
                    tile = t_begin + idx
                    entry = load_global_nc_s32_or(
                        bt + Int64(tile // tiles_per_page) * 4, Int32(1), Int32(0)
                    )
                    store_shared_u32(
                        smem + S_BT + 4 * idx,
                        Uint32(entry * self.page + (tile % tiles_per_page) * TILE),
                    )
            cute.arch.sync_warp()
            if lane == Int32(0):
                for i in range(count):
                    s = i % STAGES
                    if i >= STAGES:
                        mbarrier_wait_address(empty + 8 * s, ((i // STAGES) - 1) & 1)
                    tile = t_begin + i
                    if (tile + 1) * TILE > new_from:
                        cute.arch.griddepcontrol_wait()
                    row = Int32(load_shared_u32_address(smem + S_BT + 4 * i))
                    bar = full + 8 * s
                    dst = ring + s * STAGE_BYTES
                    mbarrier_arrive_expect_tx_address(bar, Int32(STAGE_BYTES))
                    tma_load_2d(dst, tm_ptr, Int32(0), row, bar)
                    tma_load_2d(dst + TILE * 128, tm_ptr, Int32(D), row, bar)
                    self.ev(smem, i, 7, Int32(1))
        elif warp == Int32(MMA_WARP):
            # Tensor memory only after the wait: an earlier kernel on this SM
            # may still need columns.
            cute.arch.griddepcontrol_wait()
            tmem_alloc(smem + S_TADDR)
            tmem_relinquish()
            tc_fence_before()
            if lane == Int32(0):
                mbarrier_arrive_address(smem + B_TMEM)
                tbase = Int32(load_shared_u32_address(smem + S_TADDR))
                self.qk_loop(smem, tbase, count)
            cute.arch.sync_warp()
        elif warp == Int32(PV_WARP):
            if lane == Int32(0):
                mbarrier_wait_address(smem + B_TMEM, 0)
                tc_fence_after()
                tbase = Int32(load_shared_u32_address(smem + S_TADDR))
                self.pv_loop(smem, tbase, count)
            cute.arch.sync_warp()
        else:
            cute.arch.griddepcontrol_wait()
            self.stamp(stamps, 10, tid == Int32(0))
            self.prep_q(smem, q, tid, warp, lane, scale_log2)
            self.stamp(stamps, 11, tid == Int32(0))
            fence_proxy_async_shared()
            cute.arch.sync_warp()
            if lane == Int32(0):
                mbarrier_arrive_address(smem + B_QFULL)
            bar_sync(Int32(BAR_SOFT), 32 * SOFT)  # S_C
            mbarrier_wait_address(smem + B_TMEM, 0)
            tc_fence_after()
            tbase = Int32(load_shared_u32_address(smem + S_TADDR))
            self.softmax(smem, tbase, warp, lane, count, t_begin, new_from, stamps)

        if const_expr(not self.early and not self.end):
            cute.arch.griddepcontrol_launch_dependents()
        self.stamp(stamps, 13, tid == Int32(0))
        fence_proxy_async_shared()
        tc_fence_before()
        cute.arch.barrier()
        if warp == Int32(MMA_WARP):
            tc_fence_after()
            tmem_dealloc(Int32(load_shared_u32_address(smem + S_TADDR)))
        self.stamp(stamps, 9, tid == Int32(0))

        # --- merge tail (as ergo_attn.py) ---
        stage_a = ring
        cute.arch.cluster_wait()  # peers' receive barriers initialized
        if tid == Int32(0):
            for h in cutlass.range_constexpr(HEADS):
                bulk_copy_to_peer(
                    map_shared_address_to_peer(
                        smem + S_RECV + rank * (QT * SLOT_BYTES), Int32(h)
                    ),
                    stage_a + h * (QT * SLOT_BYTES),
                    Int32(QT * SLOT_BYTES),
                    map_shared_address_to_peer(recv_bar, Int32(h)),
                )
        self.stamp(stamps, 4, tid == Int32(0))
        _wait_phase0(recv_bar)
        cute.arch.cluster_arrive_relaxed()  # this CTA's incoming copies are done
        self.stamp(stamps, 5, tid == Int32(0))
        part = workspace + 64 + (Int64(rank) * self.ncl + Int64(cl)) * (QT * SLOT_BYTES)
        for item in cutlass.range(tid, QT * 16, THREADS, unroll=1):
            qt = item // 16
            d8 = item % 16
            rows = [
                smem + S_RECV + (src * QT + qt) * SLOT_BYTES for src in range(CLUSTER)
            ]
            lses = [load_shared_f32_address(row + LSE) for row in rows]
            vs = [load_shared_u32x4_unpacked(row + 16 * d8) for row in rows]
            dst = part + Int64(qt * SLOT_BYTES)
            self.merge8(lses, vs, dst + Int64(16 * d8), dst + LSE, d8 == Int32(0))
        cute.arch.barrier()
        counter = workspace + Int64(4 * rank)
        flag = smem + S_FLAG
        if tid == Int32(0):
            arrived = atomic_add1_acq_rel_u32_address(counter)
            store_shared_f32_address(
                flag, Float32(1.0), Int32(arrived == Uint32(self.ncl - 1))
            )
            store_shared_f32_address(
                flag, Float32(0.0), Int32(arrived != Uint32(self.ncl - 1))
            )
        cute.arch.barrier()
        self.stamp(stamps, 6, tid == Int32(0))
        if load_shared_f32_address(flag) != Float32(0.0):
            head_parts = workspace + 64 + Int64(rank) * self.ncl * (QT * SLOT_BYTES)
            for item in cutlass.range(tid, QT * 16, THREADS, unroll=1):
                qt = item // 16
                d8 = item % 16
                rows = [
                    head_parts + Int64(z * QT + qt) * SLOT_BYTES
                    for z in range(self.ncl)
                ]
                lses = [load_global_cg_f32(row + LSE) for row in rows]
                vs = [load_global_cg_u32x4(row + Int64(16 * d8)) for row in rows]
                mx = Float32(NEG_BIG)
                for z in cutlass.range_constexpr(self.ncl):
                    mx = max_ftz_f32(mx, lses[z])
                acc = [Float32(0.0)] * 8
                sw = Float32(0.0)
                for z in cutlass.range_constexpr(self.ncl):
                    w = ex2_approx_ftz(sub_ftz_f32(lses[z], mx))
                    sw = add_ftz_f32(sw, w)
                    for k in cutlass.range_constexpr(4):
                        x0, x1 = f16x2_to_f32x2(vs[z][k])
                        acc[2 * k] = fma_ftz_f32(w, x0, acc[2 * k])
                        acc[2 * k + 1] = fma_ftz_f32(w, x1, acc[2 * k + 1])
                inv = mul_ftz_f32(rcp_approx_ftz(sw), v_scale)
                dst = out + (Int64(qt) * (HEADS * D) + Int64(rank * D + 8 * d8)) * 2
                packed = [
                    pack_bf16x2_rn(
                        mul_ftz_f32(acc[2 * k], inv), mul_ftz_f32(acc[2 * k + 1], inv)
                    )
                    for k in range(4)
                ]
                store_global_u32x4_words(dst, packed)
            if tid == Int32(0):
                atomic_exch_zero_u32_address(counter)
            self.stamp(stamps, 7, tid == Int32(0))
        if const_expr(self.end):
            cute.arch.griddepcontrol_launch_dependents()
        cute.arch.cluster_wait()  # no CTA exits while a peer's copy reads it

    # --- roles ----------------------------------------------------------------

    @cute.jit
    def qk_loop(self, smem: Int32, tbase: Int32, count: Int32) -> None:
        """One thread: QK(i) once tile i landed and softmax(i - 2) read its S."""
        q_desc = Int64(DESC_KMAJ) | Int64(((smem + S_Q) >> 4) & 0x3FFF)
        mbarrier_wait_address(smem + B_QFULL, 0)
        tc_fence_after()
        for i in range(count):
            if i >= 2:
                mbarrier_wait_address(smem + B_SEMPTY + 8 * (i % 2), ((i - 2) // 2) & 1)
            self.issue_qk(smem, tbase, q_desc, i)

    @cute.jit
    def pv_loop(self, smem: Int32, tbase: Int32, count: Int32) -> None:
        """One thread: PV(j) once softmax(j) wrote P; frees the ring stage."""
        for j in range(count):
            b = j % PBUF
            sj = j % STAGES
            mbarrier_wait_address(smem + B_PFULL + 8 * b, (j // PBUF) & 1)
            self.ev(smem, j, 5, Int32(1))
            tc_fence_after()
            v_desc = Int64(DESC_V) | Int64(
                ((smem + S_RING + sj * STAGE_BYTES + TILE * 128) >> 4) & 0x3FFF
            )
            p_desc = Int64(DESC_P) | Int64(((smem + S_P + b * P_BYTES) >> 4) & 0x3FFF)
            for k in cutlass.range_constexpr(4):
                acc = Int32(k > 0)
                if j > 0:
                    acc = Int32(1)
                umma(tbase + T_O, v_desc + 256 * k, p_desc + 32 * k, IDESC_PV, acc)
            umma_commit(smem + B_EMPTY + 8 * sj)
            umma_commit(smem + B_PEMPTY + 8 * b)
        umma_commit(smem + B_ODONE)

    @cute.jit
    def issue_qk(self, smem, tbase, q_desc, i) -> None:
        s = i % STAGES
        b = i % 2
        mbarrier_wait_address(smem + B_FULL + 8 * s, (i // STAGES) & 1)
        self.ev(smem, i, 6, Int32(1))
        tc_fence_after()
        k_desc = Int64(DESC_KMAJ) | Int64(
            ((smem + S_RING + s * STAGE_BYTES) >> 4) & 0x3FFF
        )
        for k in cutlass.range_constexpr(4):
            umma(
                tbase + T_S + b * NCOL,
                k_desc + 2 * k,
                q_desc + 2 * k,
                IDESC_QK,
                Int32(k > 0),
            )
        umma_commit(smem + B_SFULL + 8 * b)
        self.ev(smem, i, 4, Int32(1))

    @cute.jit
    def prep_q(self, smem, q, tid, warp, lane, scale_log2) -> None:
        """Q rows (hi, lo) into [144][128 B] (SW128 K-major, column order
        above), all scaled by one power of two sigma (max |x sigma| in
        [128, 256)): every BF16 value within 13 binades of the max is exact as
        hi + lo / 16. S_C gets (c, c / 16) with c = scale_log2 / sigma."""
        item = tid  # (row, 32-dim quarter): 288 of the softmax threads
        r = item // 4
        if item >= Int32(4 * ROWS):
            r = Int32(0)
        qc = item % 4
        src = q + Int64(r * D + 32 * qc) * 2  # row r = qt * 8 + h
        words = []
        for j in cutlass.range_constexpr(4):
            words.extend(load_global_u32x4(src + 16 * j))
        xs = []
        for w in words:
            x0, x1 = bf16x2_to_f32x2(w)
            xs += [x0, x1]
        amax = Float32(0.0)
        for k in cutlass.range_constexpr(16):
            amax = max_abs(max_abs(amax, xs[2 * k]), xs[2 * k + 1])
        if item >= Int32(4 * ROWS):
            amax = Float32(0.0)
        amax = redux_max(amax)
        if lane == Int32(0):
            store_shared_f32_address(smem + S_C + 16 + 4 * warp, amax, Int32(1))
        bar_sync(Int32(BAR_SOFT), 32 * SOFT)
        am = []
        for k in cutlass.range_constexpr(SOFT // 4):
            am.extend(load_shared_f32x4_address(smem + S_C + 16 + 16 * k))
        gm = Float32(0.0)
        for k in cutlass.range_constexpr(SOFT // 2):
            gm = max3(gm, am[2 * k], am[2 * k + 1])
        e = (f32_to_bits(gm) >> 23) & 0xFF  # biased exponent of the max
        sig_e = Int32(127 + 127 + 7) - e
        if sig_e > Int32(254):
            sig_e = Int32(254)
        sigma = f32_from_bits(sig_e << 23)
        if item < Int32(4 * ROWS):
            his = []
            los = []
            for k in cutlass.range_constexpr(16):
                h, l_ = quant_hilo_f32(
                    mul_ftz_f32(xs[2 * k], sigma), mul_ftz_f32(xs[2 * k + 1], sigma)
                )
                his.append(h)
                los.append(l_)
            hw = [prmt(his[2 * k], his[2 * k + 1], 0x5410) for k in range(8)]
            lw = [prmt(los[2 * k], los[2 * k + 1], 0x5410) for k in range(8)]
            for part, ws in ((0, hw), (2, lw)):
                n = 4 * (r // 2) + (r % 2) + part
                rowbase = smem + S_Q + (n // 8) * 1024 + (n % 8) * 128
                for jj in cutlass.range_constexpr(2):
                    chunk = 2 * qc + jj
                    store_shared_u32x4(
                        rowbase + ((chunk ^ (n % 8)) * 16), ws[4 * jj : 4 * jj + 4]
                    )
        if tid == Int32(0):
            c = mul_ftz_f32(scale_log2, rcp_approx_ftz(sigma))
            store_shared_f32_address(smem + S_C, c, Int32(1))
            store_shared_f32_address(
                smem + S_C + 4, mul_ftz_f32(c, Float32(1.0 / 16)), Int32(1)
            )

    def ld_rows(self, taddr) -> list:
        """RH rows' (hi, lo) columns of this thread's lane: 2 RH values."""
        v = []
        for k in range(2 * RH // 8):
            v.extend(tmem_ld8(taddr + 8 * k))
        if (2 * RH) % 8:
            v.extend(tmem_ld4(taddr + 8 * (2 * RH // 8)))
        return v

    @cute.jit
    def softmax(
        self, smem, tbase, warp, lane, count, t_begin, new_from, stamps
    ) -> None:
        """S holds x = score - m (log2) between steps; negm = -m."""
        qw = warp % 4
        rg = warp // 4
        t = 32 * qw + lane  # token in the tile, and tensor-memory lane
        lane_t = tbase + ((32 * qw) << 16)
        negm = cute.make_rmem_tensor(cute.make_layout((RH,)), Float32)
        lsum = cute.make_rmem_tensor(cute.make_layout((RH,)), Float32)
        s = cute.make_rmem_tensor(cute.make_layout((RH,)), Float32)
        for j in cutlass.range_constexpr(RH):
            negm[j] = Float32(0.0)
            lsum[j] = Float32(0.0)
        cc = load_shared_f32_address(smem + S_C)
        c16 = load_shared_f32_address(smem + S_C + 4)
        k16 = Uint32(0x4C004C00)  # 16.0 in F16 x2
        vote_at = smem + S_VOTE + rg * 16
        p_off = []  # P^T byte offset of each row pair (column bytes 4 pair .. + 3)
        for jp in cutlass.range_constexpr(RH // 2):
            n0 = 2 * RH * rg + 4 * jp
            p_off.append(t * 16 + (n0 // 16) * 2048 + (n0 % 16))
        cyc = cute.make_rmem_tensor(cute.make_layout((8,)), Int64)
        for e in cutlass.range_constexpr(8):
            cyc[e] = Int64(0)
        ck = self.tick()
        for i in range(count):
            b = i % 2
            mbarrier_wait_address(smem + B_SFULL + 8 * b, (i // 2) & 1)
            tc_fence_after()
            ck = self.lap(cyc, 0, ck)
            if i == 0:
                self.stamp(stamps, 1, warp * 32 + lane == Int32(0))
            self.ev(smem, i, 0, Int32(warp * 32 + lane == 0))
            v = self.ld_rows(lane_t + T_S + b * NCOL + 2 * RH * rg)
            tmem_wait_ld()
            self.ev(smem, i, 1, Int32(warp * 32 + lane == 0))
            ck = self.lap(cyc, 1, ck)
            tc_fence_before()
            cute.arch.sync_warp()
            if lane == Int32(0):
                mbarrier_arrive_address(smem + B_SEMPTY + 8 * b)
            for jp in cutlass.range_constexpr(RH // 2):
                j = 2 * jp
                a0, a1 = fma2(v[4 * jp], v[4 * jp + 1], cc, cc, negm[j], negm[j + 1])
                x0, x1 = fma2(v[4 * jp + 2], v[4 * jp + 3], c16, c16, a0, a1)
                s[j] = x0
                s[j + 1] = x1
            key = (t_begin + i) * TILE + t
            if (t_begin + i + 1) * TILE > new_from:
                for j in cutlass.range_constexpr(RH):
                    s[j] = mask_score(s[j], key, new_from + (RH * rg + j) // 8)
            worst = Float32(NEG_INF)
            for jp in cutlass.range_constexpr(RH // 2):
                worst = max3(worst, s[2 * jp], s[2 * jp + 1])
            ck = self.lap(cyc, 2, ck)
            need = Int32(worst > Float32(RESCALE))
            if i == 0:
                need = Int32(1)
            vote = warp_any(need)
            if lane == Int32(0):
                store_shared_u32(
                    vote_at + (i % 2) * (GROUPS * 16) + 4 * qw, Uint32(vote)
                )
            bar_sync(1 + rg, 128)
            votes = load_shared_u32x4_unpacked(vote_at + (i % 2) * (GROUPS * 16))
            self.ev(smem, i, 2, Int32(warp * 32 + lane == 0))
            ck = self.lap(cyc, 3, ck)
            if (votes[0] | votes[1] | votes[2] | votes[3]) != Uint32(0):
                self.rescale(smem, lane_t, rg, qw, lane, i, negm, lsum, s)
            ck = self.lap(cyc, 4, ck)
            # P^T for this tile, once PV(i - 2) freed the buffer.
            pb = i % PBUF
            if i >= PBUF:
                mbarrier_wait_address(
                    smem + B_PEMPTY + 8 * pb, ((i - PBUF) // PBUF) & 1
                )
            ck = self.lap(cyc, 5, ck)
            pbase = smem + S_P + pb * P_BYTES
            for jp in cutlass.range_constexpr(RH // 2):
                j = 2 * jp
                if const_expr(EX2_F16):
                    w, l0, l1 = p_ex2_hilo(s[j], s[j + 1], lsum[j], lsum[j + 1], k16)
                    word = Uint32(f32_to_bits(w))
                else:
                    p0 = ex2_approx_ftz(s[j])
                    p1 = ex2_approx_ftz(s[j + 1])
                    l0, l1 = add2(lsum[j], lsum[j + 1], p0, p1)
                    word = p_hilo_word2(p0, p1, k16)
                lsum[j] = l0
                lsum[j + 1] = l1
                store_shared_u32(pbase + p_off[jp], word)
            self.ev(smem, i, 3, Int32(warp * 32 + lane == 0))
            ck = self.lap(cyc, 6, ck)
            fence_proxy_async_shared()
            tc_fence_before()
            cute.arch.sync_warp()
            if lane == Int32(0):
                mbarrier_arrive_address(smem + B_PFULL + 8 * pb)
            ck = self.lap(cyc, 7, ck)
        if const_expr(self.debug):
            base = Int64(load_shared_u32_address(smem + S_EV)) | (
                Int64(load_shared_u32_address(smem + S_EV + 4)) << 32
            )
            for e in cutlass.range_constexpr(8):
                _ordered(
                    "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\t"
                    "@p st.global.u64 [$0], $1;\n\t}",
                    "l,l,r",
                    (
                        base + Int64(16 * 8 * 8 + (warp * 8 + e) * 8),
                        cyc[e],
                        Int32(lane == 0),
                    ),
                    None,
                    None,
                )

        # l per row over the 128 tokens (transposed through the free ring),
        # then O / l (F16) and lse into stage_a.
        mbarrier_wait_address(smem + B_ODONE, 0)
        tc_fence_after()
        self.stamp(stamps, 12, warp * 32 + lane == Int32(0))
        cy2 = cute.make_rmem_tensor(cute.make_layout((8,)), Int64)
        for e in cutlass.range_constexpr(8):
            cy2[e] = Int64(0)
        ck = self.tick()
        lt = smem + S_RING + 32768 + rg * (RH * 128 * 4)
        for j in cutlass.range_constexpr(RH):
            store_shared_f32_address(lt + (j * 128 + t) * 4, lsum[j], Int32(1))
        self.stamp(stamps, 8, warp * 32 + lane == Int32(0))
        bar_sync(1 + rg, 128)
        self.stamp(stamps, 2, warp * 32 + lane == Int32(0))
        ck = self.lap(cy2, 0, ck)
        # Row sums: 4 threads a row (32 tokens each, 8 LDS.128), two shuffle
        # levels; 1 / l and log2 l once per row (S_LSUM, S_RMAX). Shuffles
        # and LDS share the MIO pipe, so fewer shuffles is the point.
        item = 32 * qw + lane
        jr = item // 4
        x = Float32(0.0)
        if item < Int32(4 * RH):
            row = lt + (jr * 128 + 32 * (item % 4)) * 4
            rot = lane % 8  # lanes of one LDS phase on distinct banks
            v = []
            for k in cutlass.range_constexpr(8):
                v.extend(load_shared_f32x4_address(row + 16 * ((k + rot) % 8)))
            for _ in cutlass.range_constexpr(5):
                v = [add_ftz_f32(v[2 * k], v[2 * k + 1]) for k in range(len(v) // 2)]
            x = v[0]
        x = add_ftz_f32(x, cute.arch.shuffle_sync_bfly(x, offset=1))
        x = add_ftz_f32(x, cute.arch.shuffle_sync_bfly(x, offset=2))
        ok = Int32((item % 4 == Int32(0)) & (item < Int32(4 * RH)))
        inv = positive_or_zero(x, rcp_approx_ftz(x))
        store_shared_f32_address(smem + S_LSUM + 4 * (RH * rg + jr), inv, ok)
        # log2 l into this group's own (now idle) row-max scratch
        store_shared_f32_address(
            smem + S_RMAX + 4 * (4 * RH * rg + jr), lg2_approx_ftz(x), ok
        )
        self.stamp(stamps, 3, warp * 32 + lane == Int32(0))
        ck = self.lap(cy2, 1, ck)
        bar_sync(1 + rg, 128)
        invs = []
        for k in cutlass.range_constexpr(RH // 2):
            invs.extend(
                load_shared_f32x2_address(smem + S_LSUM + 4 * (RH * rg + 2 * k))
            )
        self.stamp(stamps, 14, warp * 32 + lane == Int32(0))
        ck = self.lap(cy2, 2, ck)
        o = self.ld_rows(lane_t + T_O + 2 * RH * rg)
        tmem_wait_ld()
        self.stamp(stamps, 15, warp * 32 + lane == Int32(0))
        ck = self.lap(cy2, 3, ck)
        stage_a = smem + S_RING
        have = Float32(count)
        for j in cutlass.range_constexpr(RH):
            r = RH * rg + j
            hi_at = 4 * (j // 2) + (j % 2)
            val = mul_ftz_f32(
                fma_ftz_f32(o[hi_at + 2], Float32(1.0 / 16), o[hi_at]), invs[j]
            )
            val = positive_or_zero(have, val)
            slot = stage_a + ((r % 8) * QT + r // 8) * SLOT_BYTES
            store_shared_f16(slot + 2 * t, val)
        ck = self.lap(cy2, 4, ck)
        if t == Int32(0):
            for j in cutlass.range_constexpr(RH):
                r = RH * rg + j
                slot = stage_a + ((r % 8) * QT + r // 8) * SLOT_BYTES
                lg2l = load_shared_f32_address(smem + S_RMAX + 4 * (4 * RH * rg + j))
                store_shared_f32_address(
                    slot + LSE, sub_ftz_f32(lg2l, negm[j]), Int32(1)
                )
        ck = self.lap(cy2, 5, ck)
        if const_expr(self.debug):
            base = Int64(load_shared_u32_address(smem + S_EV)) | (
                Int64(load_shared_u32_address(smem + S_EV + 4)) << 32
            )
            for e in cutlass.range_constexpr(8):
                _ordered(
                    "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\t"
                    "@p st.global.u64 [$0], $1;\n\t}",
                    "l,l,r",
                    (
                        base + Int64(16 * 8 * 8 + 16 * 8 * 8 + (warp * 8 + e) * 8),
                        cy2[e],
                        Int32(lane == 0),
                    ),
                    None,
                    None,
                )

    @cute.jit
    def rescale(self, smem, lane_t, rg, qw, lane, i, negm, lsum, s) -> None:
        """Exact tile max per row over the 128 tokens; move m (from scratch on
        the first tile), rescale l and (after PV(i - 1)) this group's O."""
        rmax = smem + S_RMAX + 4 * (rg * 4 * RH)
        for j in cutlass.range_constexpr(RH):
            mx = redux_max(sub_ftz_f32(s[j], negm[j]))
            store_shared_f32_address(rmax + 4 * (4 * j + qw), mx, Int32(lane == 0))
        bar_sync(1 + rg, 128)
        first = i == 0
        corr = []
        for j in cutlass.range_constexpr(RH):
            parts = load_shared_f32x4_address(rmax + 16 * j)
            tmax = max3(parts[0], parts[1], max_ftz_f32(parts[2], parts[3]))
            m_cur = sub_ftz_f32(Float32(0.0), negm[j])
            floor = m_cur
            if first:
                floor = Float32(NEG_BIG)
            m_new = max_ftz_f32(tmax, floor)
            delta = sub_ftz_f32(m_cur, m_new)
            s[j] = add_ftz_f32(s[j], delta)
            c = ex2_approx_ftz(delta)
            if first:
                # l is still 0; a row with no visible key in this tile has
                # m_new = NEG_BIG, where 0 * ex2(1e30) would be NaN.
                c = Float32(0.0)
            lsum[j] = mul_ftz_f32(lsum[j], c)
            negm[j] = sub_ftz_f32(Float32(0.0), m_new)
            corr.append(c)
        if i > 0:
            mbarrier_wait_address(
                smem + B_PEMPTY + 8 * ((i - 1) % PBUF), ((i - 1) // PBUF) & 1
            )
            tc_fence_after()
            ocol = lane_t + T_O + 2 * RH * rg
            o = self.ld_rows(ocol)
            tmem_wait_ld()
            row_of = [2 * (q // 4) + q % 2 for q in range(2 * RH)]
            for k in cutlass.range_constexpr(2 * RH // 8):
                tmem_st8(
                    ocol + 8 * k,
                    [
                        mul_ftz_f32(o[8 * k + e], corr[row_of[8 * k + e]])
                        for e in range(8)
                    ],
                )
            if const_expr((2 * RH) % 8):
                k = 2 * RH // 8
                tmem_st4(
                    ocol + 8 * k,
                    [
                        mul_ftz_f32(o[8 * k + e], corr[row_of[8 * k + e]])
                        for e in range(4)
                    ],
                )
            tmem_wait_st()

    def merge8(self, lses, vs, dst, dst_lse, write_lse) -> None:
        mx = Float32(NEG_BIG)
        for z in range(CLUSTER):
            mx = max_ftz_f32(mx, lses[z])
        acc = [Float32(0.0)] * 8
        sw = Float32(0.0)
        for z in range(CLUSTER):
            w = ex2_approx_ftz(sub_ftz_f32(lses[z], mx))
            sw = add_ftz_f32(sw, w)
            for k in range(4):
                x0, x1 = f16x2_to_f32x2(vs[z][k])
                acc[2 * k] = fma_ftz_f32(w, x0, acc[2 * k])
                acc[2 * k + 1] = fma_ftz_f32(w, x1, acc[2 * k + 1])
        inv = positive_or_zero(sw, rcp_approx_ftz(sw))
        store_global_u32x4_words(
            dst,
            [
                pack_f16x2_rn(
                    mul_ftz_f32(acc[2 * k], inv), mul_ftz_f32(acc[2 * k + 1], inv)
                )
                for k in range(4)
            ],
        )
        store_global_f32_address(
            dst_lse, add_ftz_f32(mx, lg2_approx_ftz(sw)), Int32(write_lse)
        )

    def ev(self, smem, i, k: int, pred) -> None:
        """Per-tile event k of tile i (debug): global address kept in smem S_EV."""
        if const_expr(self.debug):
            base = Int64(load_shared_u32_address(smem + S_EV)) | (
                Int64(load_shared_u32_address(smem + S_EV + 4)) << 32
            )
            t = global_timer_ns()
            _ordered(
                "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\t"
                "@p st.global.u64 [$0], $1;\n\t}",
                "l,l,r",
                (
                    base + Int64(((i % 16) * 8 + k) * 8),
                    Int64(t),
                    Int32(pred & (i < 16)),
                ),
                None,
                None,
            )

    def tick(self):
        return clock64() if const_expr(self.debug) else Int64(0)

    def lap(self, cyc, k: int, ck):
        """Debug: add the cycles since `ck` to phase k."""
        if const_expr(self.debug):
            now = clock64()
            cyc[k] = cyc[k] + (now - ck)
            return now
        return ck

    def stamp(self, stamps, k: int, pred) -> None:
        if const_expr(self.debug):
            t = global_timer_ns()
            _ordered(
                "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\t"
                "@p st.global.u64 [$0], $1;\n\t}",
                "l,l,r",
                (stamps + 8 * k, Int64(t), Int32(pred)),
                None,
                None,
            )


@cache
def compile_ergo_attn(
    ncl: int,
    page: int,
    early_trigger: bool = False,
    debug: bool = False,
    trigger_end: bool = False,
):
    address = Int64(0)
    return cute.compile(
        ErgoAttnTcKernel(ncl, page, early_trigger, debug, trigger_end),
        address,
        address,
        Int32(1),
        address,
        address,
        address,
        address,
        Float32(1.0),
        Float32(1.0),
        make_fake_stream(),
        # ptxas 13.3/13.4 segfault on this kernel at -O3 (the default).
        options="--enable-tvm-ffi --ptxas-options=-O2",
    )


def workspace_bytes(ncl: int) -> int:
    return 64 + HEADS * ncl * QT * SLOT_BYTES + CLUSTER * ncl * 128  # + debug stamps


def ergo_attn(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
    scale: float,
    k_scale: float,
    v_scale: float,
    ncl: int,
    early_trigger: bool = False,
    debug: bool = False,
    trigger_end: bool = False,
) -> torch.Tensor:
    assert kv_cache.shape[1] == 1 and kv_cache.shape[3] == 2 * D
    page = kv_cache.shape[2]
    assert kv_cache.stride(0) == page * 2 * D, "pages must be dense (HKV = 1)"
    kernel = compile_ergo_attn(ncl, page, early_trigger, debug, trigger_end)
    kernel(
        q.data_ptr(),
        kv_cache.data_ptr(),
        kv_cache.shape[0] * page,
        block_table.data_ptr(),
        seq_lens.data_ptr(),
        out.data_ptr(),
        workspace.data_ptr(),
        scale * k_scale * LOG2E,
        v_scale,
        torch.cuda.current_stream().cuda_stream,
    )
    return out


def default_ncl(num_sms: int) -> int:
    return min(15, max(1, (num_sms // CLUSTER) - 1))


def max_supported_seq_len(ncl: int) -> int:
    return 256 * TILE * CLUSTER * ncl


def unsupported(kv_cache: torch.Tensor, query_rows: int) -> str | None:
    if query_rows != QT:
        return f"query_rows={query_rows} != {QT}"
    if kv_cache.dim() != 4 or kv_cache.dtype not in (torch.float8_e4m3fn, torch.uint8):
        return f"kv_cache {kv_cache.dtype} {tuple(kv_cache.shape)}"
    _, hkv, page, row = kv_cache.shape
    stride = kv_cache.stride()
    if not (
        hkv == 1
        and row == 2 * D
        and page >= TILE
        and page % TILE == 0
        and stride == (page * row, page * row, row, 1)
        and kv_cache.data_ptr() % 16 == 0
    ):
        return f"kv_cache layout {tuple(kv_cache.shape)} {stride}"
    return None


def prepare(ncl: int, page: int) -> None:
    compile_ergo_attn(ncl, page, False, False, False)


def ergo_global_attn(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
    scale: float,
    k_scale: float,
    v_scale: float,
    ncl: int,
) -> torch.Tensor:
    return ergo_attn(
        q,
        kv_cache,
        block_table,
        seq_lens,
        out,
        workspace,
        scale,
        k_scale,
        v_scale,
        ncl,
        early_trigger=False,
        debug=False,
        trigger_end=False,
    )
