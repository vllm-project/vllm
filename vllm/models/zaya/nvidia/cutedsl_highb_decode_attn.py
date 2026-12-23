# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM100 (Blackwell B200) Stream-K Persistent CuTeDSL High-B Decode Attention.

Single TVM-FFI-compiled 2-kernel PDL-chained SM100 CuTeDSL pipeline for high-
concurrency BF16 decode batches (`B >= 33`, or any `B <= 512`):

- Exact geometry: `Hq=8, Hkv=2, GROUP=4, D=128`, BF16 Q/K/V/O, `page_size in
  {16, 64}`, ALL 4 KV cache layouts (`LBHNC` ZAYA interleaved, `LBNHC`
  interleaved, `NHD`, `HND`) loaded directly via hardware 2D-TMA (`SWIZZLE_128B`).
- **Stream-K Persistent 148-CTA Scheduler (Zero Wave Quantization, Zero Ragged
  Straggler Stall, Zero Atomics, 100% Stateless across CUDA Graph Replays)**:
  - Each CTA computes the request tile prefix-sum in SMEM during the PDL
    prologue (hidden behind `CCA_qkv`) and slices `[0, total_tiles)` evenly
    across `num_ctas` (148 on B200).
  - Units contained completely inside one CTA write **directly to final BF16
    output** with zero partial writes and zero combine work.
  - Only boundary/straggler units (`<= num_ctas`) write BF16 partials into a
    fixed `2 * num_ctas` (`<= 7.1 MB`) L2-resident scratch buffer (slot
    `2 * cta + 1` for left-end partial `t_lo == 0`, slot `2 * cta + 0` for
    continuation/right-end partial `t_lo > 0`).
- **Three specialized decode modes**:
  - `MODE_SF (0)`: SF Joint Decode (`ROWS=16` canvas + `1..8` verify, `M=128`,
    fused canvas self-attention on `COL_S1` overlapped with KV page 0, direct
    canvas attendance through `anchor` with zero KV-tail re-reads).
  - `MODE_TF_VERIFY (1)`: TF Verify (`1..16` causal decode rows, `M=64` exact
    `tcgen05` tile with 0% wasted Q rows, 11-slot KV TMA ring, 0 canvas).
  - `MODE_TF_DRAFT (2)`: TF Draft (`ROWS=17`, `CAUSAL_LEAD=True`, non-causal KV
    through `context_lens`, fused `17x17` canvas self-attention via `N=32`
    `tcgen05` tile on `COL_S1`).
"""

from __future__ import annotations

import ctypes
import math
from collections import OrderedDict

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op

from vllm.platforms import current_platform

_IS_ROCM = current_platform.is_rocm()
_LOG2E = math.log2(math.e)

# Problem constants (ZAYA1.5-8B-Diffusion)
HQ = 8
HKV = 2
HEAD_DIM = 128
TILE_KV = 64
MAX_REQS = 512

MODE_SF = 0
MODE_TF_VERIFY = 1
MODE_TF_DRAFT = 2

THREADS = 256  # 8 warps
COMBINE_THREADS = 128  # 4 warps = 8 half-warps (16 lanes x 8 BF16 = 128 cols)

# TMEM column layout (256 cols total)
TMEM_COLS = 256
COL_S0 = 0
COL_S1 = 64
COL_O = 128

# tcgen05.mma.cta_group::1.kind::f16 instruction descriptors (BF16 x BF16 -> FP32)
#   bits [5:4]   = 1 (FP32 accum)
#   bits [9:7]   = 1 (BF16 A)
#   bits [12:10] = 1 (BF16 B)
#   bit  [16]    = 1 (transpose B for MN-major V)
#   bits [22:17] = N // 8
#   bits [28:24] = M // 16
IDESC_QK_M128 = (
    (1 << 4) | (1 << 7) | (1 << 10) | ((64 // 8) << 17) | ((128 // 16) << 24)
)
IDESC_QK_M64 = (1 << 4) | (1 << 7) | (1 << 10) | ((64 // 8) << 17) | ((64 // 16) << 24)
IDESC_OWN_QK_N16 = (
    (1 << 4) | (1 << 7) | (1 << 10) | ((16 // 8) << 17) | ((128 // 16) << 24)
)
IDESC_OWN_QK_N32 = (
    (1 << 4) | (1 << 7) | (1 << 10) | ((32 // 8) << 17) | ((128 // 16) << 24)
)
IDESC_PV_M128_N128 = (
    (1 << 4)
    | (1 << 7)
    | (1 << 10)
    | (1 << 16)
    | ((128 // 8) << 17)
    | ((128 // 16) << 24)
)
IDESC_PV_M64_N128 = (
    (1 << 4)
    | (1 << 7)
    | (1 << 10)
    | (1 << 16)
    | ((128 // 8) << 17)
    | ((64 // 16) << 24)
)

# Module-level caches (CUDA-graph safe: populated eagerly outside capture)
_BUFFERS: dict[torch.device, dict] = {}
_TMA_DESC_CACHE: OrderedDict[tuple, tuple] = OrderedDict()
_TMA_DESC_CACHE_MAX = 256
_COMPILED_CACHE: dict[tuple, tuple] = {}

_LIBCUDA: ctypes.CDLL | None = None

_CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 = 9
_CU_TENSOR_MAP_INTERLEAVE_NONE = 0
_CU_TENSOR_MAP_SWIZZLE_128B = 3
_CU_TENSOR_MAP_L2_PROMOTION_L2_256B = 3
_CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE = 0


def _get_libcuda() -> ctypes.CDLL:
    global _LIBCUDA
    if _LIBCUDA is None:
        _LIBCUDA = ctypes.CDLL("libcuda.so.1")
        _LIBCUDA.cuTensorMapEncodeTiled.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        _LIBCUDA.cuTensorMapEncodeTiled.restype = ctypes.c_int
    return _LIBCUDA


# ---------------------------------------------------------------------------
# Low-level MLIR / Inline PTX Helpers (SM100 Blackwell tcgen05 + 2D-TMA)
# ---------------------------------------------------------------------------


def _mlir_type(ty):
    if ty is Int32 or ty is Uint32:
        return T.i32()
    if ty is Int64 or ty is Uint64:
        return T.i64()
    if ty is Float32:
        return T.f32()
    raise TypeError(f"Unsupported inline-asm type: {ty}")


def _ptx(
    code: str,
    constraints: str,
    args: tuple,
    result_types=None,
    *,
    has_side_effects: bool = True,
    loc=None,
    ip=None,
):
    ir_args = [a.ir_value(loc=loc, ip=ip) for a in args]
    if result_types is None:
        llvm.inline_asm(
            None,
            ir_args,
            code,
            constraints,
            has_side_effects=has_side_effects,
            loc=loc,
            ip=ip,
        )
        return None
    if isinstance(result_types, tuple):
        res_ty = llvm.StructType.get_literal([_mlir_type(t) for t in result_types])
        res = llvm.inline_asm(
            res_ty,
            ir_args,
            code,
            constraints,
            has_side_effects=has_side_effects,
            loc=loc,
            ip=ip,
        )
        return tuple(
            ty(llvm.extractvalue(_mlir_type(ty), res, [i], loc=loc, ip=ip))
            for i, ty in enumerate(result_types)
        )
    res = llvm.inline_asm(
        _mlir_type(result_types),
        ir_args,
        code,
        constraints,
        has_side_effects=has_side_effects,
        loc=loc,
        ip=ip,
    )
    return result_types(res)


def _asm(result=None, *, pure: bool = False):
    def decorator(fn):
        @dsl_user_op
        def wrapper(*args, loc=None, ip=None, **kwargs):
            code, constraints, ptx_args = fn(*args, **kwargs)
            return _ptx(
                code,
                constraints,
                ptx_args,
                result,
                has_side_effects=not pure,
                loc=loc,
                ip=ip,
            )

        return wrapper

    return decorator


@_asm()
def syncwarp():
    return "bar.warp.sync 0xffffffff;", "~{memory}", ()


@_asm()
def bar_sync_64(bar_id: Int32):
    return "bar.sync $0, 64;", "r,~{memory}", (Int32(bar_id),)


@_asm(Int32, pure=False)
def ld_global_nc_i32(addr: Int64):
    return "ld.global.nc.s32 $0, [$1];", "=r,l,~{memory}", (Int64(addr),)


@_asm(Int32, pure=False)
def ld_global_cg_i32(addr: Int64):
    return "ld.global.cg.s32 $0, [$1];", "=r,l,~{memory}", (Int64(addr),)


@_asm()
def st_global_cg_i32(addr: Int64, val: Int32):
    return "st.global.cg.s32 [$0], $1;", "l,r,~{memory}", (Int64(addr), Int32(val))


@_asm(Float32, pure=False)
def ld_global_f32(addr: Int64):
    return "ld.global.cg.f32 $0, [$1];", "=f,l,~{memory}", (Int64(addr),)


@_asm((Uint32, Uint32, Uint32, Uint32), pure=False)
def ld_global_cg_u32x4(addr: Int64):
    return (
        "ld.global.cg.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        (Int64(addr),),
    )


@_asm()
def st_global_u32x4(addr: Int64, w0, w1, w2, w3):
    return (
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        (Int64(addr), Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3)),
    )


@_asm()
def st_global_cg_u32x4(addr: Int64, w0, w1, w2, w3):
    return (
        "st.global.cg.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        (Int64(addr), Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3)),
    )


@_asm()
def st_global_cg_f32(addr: Int64, val: Float32):
    return "st.global.cg.f32 [$0], $1;", "l,f,~{memory}", (Int64(addr), Float32(val))


@_asm()
def cp_async_16(smem_addr: Int32, gmem_addr: Int64):
    return (
        "cp.async.cg.shared.global.L2::256B [$0], [$1], 16;",
        "r,l,~{memory}",
        (Int32(smem_addr), Int64(gmem_addr)),
    )


@_asm()
def cp_async_wait_all():
    return "cp.async.wait_all;", "~{memory}", ()


@_asm()
def st_shared_u32x4(smem_addr: Int32, w0, w1, w2, w3):
    return (
        "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r,~{memory}",
        (Int32(smem_addr), Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3)),
    )


@_asm((Uint32, Uint32, Uint32, Uint32), pure=False)
def ld_shared_u32x4(smem_addr: Int32):
    return (
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
        (Int32(smem_addr),),
    )


@_asm(Uint32, pure=False)
def ld_shared_u32(smem_addr: Int32):
    return "ld.shared.u32 $0, [$1];", "=r,r,~{memory}", (Int32(smem_addr),)


@_asm(Int32, pure=False)
def ld_shared_i32(smem_addr: Int32):
    return "ld.shared.s32 $0, [$1];", "=r,r,~{memory}", (Int32(smem_addr),)


@_asm()
def st_shared_i32(smem_addr: Int32, val: Int32):
    return "st.shared.s32 [$0], $1;", "r,r,~{memory}", (Int32(smem_addr), Int32(val))


@_asm()
def st_shared_f32(smem_addr: Int32, val: Float32):
    return (
        "st.shared.f32 [$0], $1;",
        "r,f,~{memory}",
        (Int32(smem_addr), Float32(val)),
    )


@_asm(Float32, pure=False)
def ld_shared_f32(smem_addr: Int32):
    return "ld.shared.f32 $0, [$1];", "=f,r,~{memory}", (Int32(smem_addr),)


@_asm()
def st_shared_f32x4(smem_addr: Int32, v0, v1, v2, v3):
    return (
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f,~{memory}",
        (Int32(smem_addr), Float32(v0), Float32(v1), Float32(v2), Float32(v3)),
    )


@_asm((Float32, Float32, Float32, Float32), pure=False)
def ld_shared_f32x4(smem_addr: Int32):
    return (
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r,~{memory}",
        (Int32(smem_addr),),
    )


@_asm(Int32, pure=False)
def shfl_up_i32(val: Int32, delta: int):
    return (
        f"shfl.sync.up.b32 $0, $1, {delta}, 0, 0xffffffff;",
        "=r,r",
        (Int32(val),),
    )


@_asm(Int32, pure=False)
def shfl_idx_i32(val: Int32, lane_idx: int):
    return (
        f"shfl.sync.idx.b32 $0, $1, {lane_idx}, 31, 0xffffffff;",
        "=r,r",
        (Int32(val),),
    )


@_asm(Float32, pure=False)
def shfl_bfly_f32(val: Float32, offset: int):
    return (
        f"shfl.sync.bfly.b32 $0, $1, {offset}, 31, 0xffffffff;",
        "=f,f",
        (Float32(val),),
    )


@_asm(Int32, pure=False)
def shfl_bfly_i32(val: Int32, offset: int):
    return (
        f"shfl.sync.bfly.b32 $0, $1, {offset}, 31, 0xffffffff;",
        "=r,r",
        (Int32(val),),
    )


@_asm(Float32, pure=False)
def shfl_idx_f32_lo16(val: Float32):
    return (
        "shfl.sync.idx.b32 $0, $1, 0, 31, 0x0000ffff;",
        "=f,f",
        (Float32(val),),
    )


@_asm(Float32, pure=False)
def shfl_idx_f32_hi16(val: Float32):
    return (
        "shfl.sync.idx.b32 $0, $1, 16, 31, 0xffff0000;",
        "=f,f",
        (Float32(val),),
    )


@_asm(Float32, pure=True)
def fma_f32(a: Float32, b: Float32, c: Float32):
    return (
        "fma.rn.f32 $0, $1, $2, $3;",
        "=f,f,f,f",
        (Float32(a), Float32(b), Float32(c)),
    )


@_asm((Float32, Float32), pure=True)
def fma2_f32(a0, a1, b0, b1, c0, c1):
    code = (
        "{ .reg .b64 va, vb, vc, vd; "
        "mov.b64 va, {$2,$3}; mov.b64 vb, {$4,$5}; mov.b64 vc, {$6,$7}; "
        "fma.rn.f32x2 vd, va, vb, vc; mov.b64 {$0,$1}, vd; }"
    )
    return (
        code,
        "=f,=f,f,f,f,f,f,f",
        (
            Float32(a0),
            Float32(a1),
            Float32(b0),
            Float32(b1),
            Float32(c0),
            Float32(c1),
        ),
    )


@_asm((Float32, Float32), pure=True)
def add2_f32(a0, a1, b0, b1):
    code = (
        "{ .reg .b64 va, vb, vd; "
        "mov.b64 va, {$2,$3}; mov.b64 vb, {$4,$5}; "
        "add.rn.f32x2 vd, va, vb; mov.b64 {$0,$1}, vd; }"
    )
    return (
        code,
        "=f,=f,f,f,f,f",
        (Float32(a0), Float32(a1), Float32(b0), Float32(b1)),
    )


@_asm((Float32, Float32), pure=True)
def mul2_f32(a0, a1, b0, b1):
    code = (
        "{ .reg .b64 va, vb, vd; "
        "mov.b64 va, {$2,$3}; mov.b64 vb, {$4,$5}; "
        "mul.rn.f32x2 vd, va, vb; mov.b64 {$0,$1}, vd; }"
    )
    return (
        code,
        "=f,=f,f,f,f,f",
        (Float32(a0), Float32(a1), Float32(b0), Float32(b1)),
    )


@_asm(Float32, pure=True)
def exp2_f32(x: Float32):
    return "ex2.approx.ftz.f32 $0, $1;", "=f,f", (Float32(x),)


@_asm(Float32, pure=True)
def log2_f32(x: Float32):
    return "lg2.approx.ftz.f32 $0, $1;", "=f,f", (Float32(x),)


@_asm(Float32, pure=True)
def max_f32(a: Float32, b: Float32):
    return "max.f32 $0, $1, $2;", "=f,f,f", (Float32(a), Float32(b))


@_asm(Float32, pure=True)
def rcp_f32(x: Float32):
    return "rcp.rn.f32 $0, $1;", "=f,f", (Float32(x),)


@_asm(Uint32, pure=True)
def pack_bf16x2(lo: Float32, hi: Float32):
    return "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", (Float32(lo), Float32(hi))


@_asm((Float32, Float32), pure=True)
def unpack_bf16x2(word: Uint32):
    return (
        "shl.b32 $0, $2, 16; and.b32 $1, $2, 0xffff0000;",
        "=f,=f,r",
        (Uint32(word),),
    )


@_asm(Float32, pure=True)
def sel_lt_f32(idx: Int32, bound: Int32, val: Float32, other: Float32):
    code = "{ .reg .pred p; setp.lt.s32 p, $1, $2; selp.f32 $0, $3, $4, p; }"
    return (
        code,
        "=f,r,r,f,f",
        (Int32(idx), Int32(bound), Float32(val), Float32(other)),
    )


@_asm(Int32, pure=False)
def warp_any_ne(cond: Int32):
    code = (
        "{ .reg .pred p, pa; setp.ne.s32 p, $1, 0; "
        "vote.sync.any.pred pa, p, 0xffffffff; selp.s32 $0, 1, 0, pa; }"
    )
    return code, "=r,r", (Int32(cond),)


@_asm()
def acquire_tensormap(ptr: Int64):
    code = (
        "fence.proxy.tensormap::generic.acquire.sys [$0], 128; prefetch.tensormap [$0];"
    )
    return code, "l", (Int64(ptr),)


@_asm()
def proxy_async_fence():
    return "fence.proxy.async.shared::cta;", "~{memory}", ()


@_asm()
def mbar_init(bar_smem: Int32, count: int):
    return (
        f"mbarrier.init.shared::cta.b64 [$0], {count};",
        "r,~{memory}",
        (Int32(bar_smem),),
    )


@_asm()
def mbar_init_fence():
    return "fence.mbarrier_init.release.cluster;", "~{memory}", ()


@_asm()
def mbar_arrive(bar_smem: Int32):
    return (
        "{ .reg .b64 state; mbarrier.arrive.shared::cta.b64 state, [$0]; }",
        "r,~{memory}",
        (Int32(bar_smem),),
    )


@_asm()
def mbar_expect_tx(bar_smem: Int32, tx_bytes: int):
    return (
        f"mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], {tx_bytes};",
        "r,~{memory}",
        (Int32(bar_smem),),
    )


@_asm()
def mbar_wait(bar_smem: Int32, phase: Int32):
    code = (
        "{ .reg .pred p; "
        "L_mbar_wait: "
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [$0], $1; "
        "@!p bra L_mbar_wait; }"
    )
    return code, "r,r,~{memory}", (Int32(bar_smem), Int32(phase))


@_asm()
def tma_load_2d(
    dst_smem: Int32,
    tma_desc: Int64,
    bar_smem: Int32,
    c0: Int32,
    c1: Int32,
    evict_first: bool = False,
):
    if evict_first:
        code = (
            "{ .reg .u64 ch; "
            "createpolicy.fractional.L2::evict_first.b64 ch, 1.0; "
            "cp.async.bulk.tensor.2d.shared::cta.global.tile"
            ".mbarrier::complete_tx::bytes.L2::cache_hint "
            "[$0], [$1, {$3, $4}], [$2], ch; }"
        )
    else:
        code = (
            "cp.async.bulk.tensor.2d.shared::cta.global.tile"
            ".mbarrier::complete_tx::bytes [$0], [$1, {$3, $4}], [$2];"
        )
    return (
        code,
        "r,l,r,r,r,~{memory}",
        (Int32(dst_smem), Int64(tma_desc), Int32(bar_smem), Int32(c0), Int32(c1)),
    )


@_asm()
def tmem_alloc(dst_smem: Int32):
    return (
        f"tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$0], {TMEM_COLS};",
        "r,~{memory}",
        (Int32(dst_smem),),
    )


@_asm()
def tmem_dealloc(tmem_addr: Uint32):
    return (
        f"tcgen05.dealloc.cta_group::1.sync.aligned.b32 $0, {TMEM_COLS};",
        "r,~{memory}",
        (Uint32(tmem_addr),),
    )


@_asm()
def tc_fence_before():
    return "tcgen05.fence::before_thread_sync;", "~{memory}", ()


@_asm()
def tc_fence_after():
    return "tcgen05.fence::after_thread_sync;", "~{memory}", ()


@_asm()
def tc_wait_st():
    return "tcgen05.wait::st.sync.aligned;", "~{memory}", ()


@_asm((Float32,) * 16, pure=False)
def tmem_ld_x16(tmem_addr: Uint32):
    regs = ", ".join(f"${i}" for i in range(16))
    code = (
        f"tcgen05.ld.sync.aligned.32x32b.x16.b32 {{{regs}}}, [$16]; "
        "tcgen05.wait::ld.sync.aligned;"
    )
    return code, ",".join(["=f"] * 16) + ",r,~{memory}", (Uint32(tmem_addr),)


@_asm((Float32,) * 32, pure=False)
def tmem_ld_x32(tmem_addr: Uint32):
    regs = ", ".join(f"${i}" for i in range(32))
    code = (
        f"tcgen05.ld.sync.aligned.32x32b.x32.b32 {{{regs}}}, [$32]; "
        "tcgen05.wait::ld.sync.aligned;"
    )
    return code, ",".join(["=f"] * 32) + ",r,~{memory}", (Uint32(tmem_addr),)


@_asm()
def tmem_st_f32_x32(tmem_addr: Uint32, vals):
    regs = ", ".join(f"${i + 1}" for i in range(32))
    code = f"tcgen05.st.sync.aligned.32x32b.x32.b32 [$0], {{{regs}}};"
    return (
        code,
        "r," + ",".join(["f"] * 32) + ",~{memory}",
        (Uint32(tmem_addr), *[Float32(v) for v in vals]),
    )


@_asm()
def tmem_st_u32_x8(tmem_addr: Uint32, vals):
    regs = ", ".join(f"${i + 1}" for i in range(8))
    code = (
        f"tcgen05.st.sync.aligned.32x32b.x8.b32 [$0], {{{regs}}}; "
        "tcgen05.wait::st.sync.aligned;"
    )
    return (
        code,
        "r," + ",".join(["r"] * 8) + ",~{memory}",
        (Uint32(tmem_addr), *[Uint32(v) for v in vals]),
    )


@_asm()
def tmem_st_u32_x16(tmem_addr: Uint32, vals):
    regs = ", ".join(f"${i + 1}" for i in range(16))
    code = (
        f"tcgen05.st.sync.aligned.32x32b.x16.b32 [$0], {{{regs}}}; "
        "tcgen05.wait::st.sync.aligned;"
    )
    return (
        code,
        "r," + ",".join(["r"] * 16) + ",~{memory}",
        (Uint32(tmem_addr), *[Uint32(v) for v in vals]),
    )


@_asm()
def umma_ss_k64(
    d_tmem: Uint32, a_desc: Uint64, b_desc: Uint64, accum0: Int32, idesc: int
):
    code = (
        "{ .reg .pred p, p1, pe; .reg .b32 id; .reg .b64 da, db; "
        "elect.sync _|pe, 0xffffffff; "
        "@!pe bra L_ss_done; "
        f"mov.b32 id, {idesc}; "
        "setp.ne.s32 p, $3, 0; "
        "setp.eq.u32 p1, 0, 0; "
        "tcgen05.mma.cta_group::1.kind::f16 [$0], $1, $2, id, p; "
        "add.u64 da, $1, 2; add.u64 db, $2, 2; "
        "tcgen05.mma.cta_group::1.kind::f16 [$0], da, db, id, p1; "
        "add.u64 da, $1, 4; add.u64 db, $2, 4; "
        "tcgen05.mma.cta_group::1.kind::f16 [$0], da, db, id, p1; "
        "add.u64 da, $1, 6; add.u64 db, $2, 6; "
        "tcgen05.mma.cta_group::1.kind::f16 [$0], da, db, id, p1; "
        "L_ss_done: }"
    )
    return (
        code,
        "r,l,l,r,~{memory}",
        (Uint32(d_tmem), Uint64(a_desc), Uint64(b_desc), Int32(accum0)),
    )


@_asm()
def umma_ts_k16(
    d_tmem: Uint32, a_tmem: Uint32, b_desc: Uint64, accum0: Int32, idesc: int
):
    code = (
        "{ .reg .pred p, pe; .reg .b32 id; "
        "elect.sync _|pe, 0xffffffff; "
        "@!pe bra L_ts16_done; "
        f"mov.b32 id, {idesc}; "
        "setp.ne.s32 p, $3, 0; "
        "tcgen05.mma.cta_group::1.kind::f16 [$0], [$1], $2, id, p; "
        "L_ts16_done: }"
    )
    return (
        code,
        "r,r,l,r,~{memory}",
        (Uint32(d_tmem), Uint32(a_tmem), Uint64(b_desc), Int32(accum0)),
    )


@_asm()
def umma_ts_k32(
    d_tmem: Uint32, a_tmem: Uint32, b_desc: Uint64, accum0: Int32, idesc: int
):
    code = (
        "{ .reg .pred p, p1, pe; .reg .b32 id, ta; .reg .b64 db; "
        "elect.sync _|pe, 0xffffffff; "
        "@!pe bra L_ts32_done; "
        f"mov.b32 id, {idesc}; "
        "setp.ne.s32 p, $3, 0; "
        "setp.eq.u32 p1, 0, 0; "
        "tcgen05.mma.cta_group::1.kind::f16 [$0], [$1], $2, id, p; "
        "add.u32 ta, $1, 8; add.u64 db, $2, 128; "
        "tcgen05.mma.cta_group::1.kind::f16 [$0], [ta], db, id, p1; "
        "L_ts32_done: }"
    )
    return (
        code,
        "r,r,l,r,~{memory}",
        (Uint32(d_tmem), Uint32(a_tmem), Uint64(b_desc), Int32(accum0)),
    )


@_asm()
def umma_ts_k64(
    d_tmem: Uint32, a_tmem: Uint32, b_desc: Uint64, accum0: Int32, idesc: int
):
    code = (
        "{ .reg .pred p, p1, pe; .reg .b32 id, ta; .reg .b64 db; "
        "elect.sync _|pe, 0xffffffff; "
        "@!pe bra L_ts64_done; "
        f"mov.b32 id, {idesc}; "
        "setp.ne.s32 p, $3, 0; "
        "setp.eq.u32 p1, 0, 0; "
        "tcgen05.mma.cta_group::1.kind::f16 [$0], [$1], $2, id, p; "
        "add.u32 ta, $1, 8; add.u64 db, $2, 128; "
        "tcgen05.mma.cta_group::1.kind::f16 [$0], [ta], db, id, p1; "
        "add.u32 ta, $1, 16; add.u64 db, $2, 256; "
        "tcgen05.mma.cta_group::1.kind::f16 [$0], [ta], db, id, p1; "
        "add.u32 ta, $1, 24; add.u64 db, $2, 384; "
        "tcgen05.mma.cta_group::1.kind::f16 [$0], [ta], db, id, p1; "
        "L_ts64_done: }"
    )
    return (
        code,
        "r,r,l,r,~{memory}",
        (Uint32(d_tmem), Uint32(a_tmem), Uint64(b_desc), Int32(accum0)),
    )


@_asm()
def umma_commit(bar_smem: Int32):
    code = (
        "{ .reg .pred pe; "
        "elect.sync _|pe, 0xffffffff; "
        "@pe tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [$0]; }"
    )
    return code, "r,~{memory}", (Int32(bar_smem),)


@cute.jit
def make_sdesc_k_sw128(smem_addr: Int32) -> Uint64:
    base_hi = Uint64((2 << 61) | (1 << 46) | (64 << 32) | (1 << 16))
    return base_hi | Uint64((smem_addr >> Int32(4)) & Int32(0x3FFF))


@cute.jit
def make_sdesc_mn_sw128(smem_addr: Int32, lbo_16b: cutlass.Constexpr[int]) -> Uint64:
    base_hi = Uint64((2 << 61) | (1 << 46) | (64 << 32) | (lbo_16b << 16))
    return base_hi | Uint64((smem_addr >> Int32(4)) & Int32(0x3FFF))


# ---------------------------------------------------------------------------
# Stream-K Persistent SM100 tcgen05 + 2D-TMA High-B Decode Attention Kernel
# ---------------------------------------------------------------------------


class CuteDslHighBDecodeAttnKernel:
    """2-launch PDL SM100 Stream-K Persistent Split-KV + L2 Boundary Combine."""

    def __init__(
        self,
        mode: int = MODE_SF,
        page_size: int = 64,
        stages: int = 11,
        enable_pdl: bool = True,
        evict_first_kv: bool = True,
        use_m64_for_tfv: bool = False,
    ):
        assert mode in (MODE_SF, MODE_TF_VERIFY, MODE_TF_DRAFT)
        assert page_size in (16, 32, 64)
        assert stages >= 4
        self.mode = mode
        self.page_size = page_size
        self.pages_per_tile = TILE_KV // page_size
        self.ring_slots = stages
        self.enable_pdl = enable_pdl
        self.evict_first_kv = evict_first_kv
        self.use_m64 = (mode == MODE_TF_VERIFY) and use_m64_for_tfv

        self.rows_per_kvh = 64 if mode == MODE_TF_VERIFY else 96
        self.num_softmax_warps = 4 if mode == MODE_TF_VERIFY else 6
        self.q_half_bytes = 8 * 1024 if self.use_m64 else 16 * 1024
        self.qo_region_bytes = 18 * 1024 if self.use_m64 else 32 * 1024
        self.ck_bytes = (
            4 * 1024 if mode == MODE_SF else (8 * 1024 if mode == MODE_TF_DRAFT else 0)
        )

        # All tensor SMEM buffers are 1024B-aligned for SWIZZLE_128B!
        self.off_q = 0
        self.off_ring = self.qo_region_bytes
        self.off_ck = self.off_ring + stages * 16 * 1024
        self.off_cv = self.off_ck + self.ck_bytes
        self.off_exch = self.off_cv + self.ck_bytes
        self.off_prefix = (
            self.off_exch + 1024
        )  # 2,056 B -> 2,176 B for B <= 512 + max_w
        self.off_mbar = self.off_prefix + 2176
        self.num_mbars = 2 * stages + 10
        self.off_tmem = self.off_mbar + self.num_mbars * 8
        self.total_smem = ((self.off_tmem + 16 + 127) // 128) * 128
        assert self.total_smem <= 227 * 1024, f"SMEM overflow: {self.total_smem}"

        # Persistent 592-CTA (4 CTAs/SM) Combine SMEM (ZERO divisions!):
        #   meta (1024 B) + u_fast (1024 B) + u_big (1024 B) + counts (64 B)
        #   + weights (1024 B) + warp_smem (128 B) + red_smem (4096 B) = 8384 B
        self.combine_off_meta = 0
        self.combine_off_u_fast = 1024
        self.combine_off_u_big = 2048
        self.combine_off_counts = 3072
        self.combine_off_w = 3072 + 64
        self.combine_off_warp = self.combine_off_w + 1024
        self.combine_off_red = self.combine_off_warp + 128
        self.combine_smem = self.combine_off_red + 4096

    @cute.jit
    def __call__(
        self,
        q_ptr: Int64,
        ck_ptr: Int64,
        cv_ptr: Int64,
        tma_kv_ptr: Int64,
        bt_ptr: Int64,
        seq_lens_ptr: Int64,
        anchor_ptr: Int64,
        cstart_ptr: Int64,
        sstart_ptr: Int64,
        po_ptr: Int64,
        pl_ptr: Int64,
        split_meta_ptr: Int64,
        out_sched_ptr: Int64,
        out_canvas_ptr: Int64,
        stride_qt: Int32,
        stride_qh: Int32,
        stride_ckt: Int32,
        stride_ckh: Int32,
        stride_cvt: Int32,
        stride_cvh: Int32,
        stride_bt: Int32,
        stride_ost: Int32,
        stride_osh: Int32,
        stride_oct: Int32,
        stride_och: Int32,
        tma_blk_row_mul: Int32,
        tma_kvh_row_mul: Int32,
        tma_kvh_col_mul: Int32,
        anchor_elem_bytes: Int32,
        cstart_elem_bytes: Int32,
        scale_log2: Float32,
        num_reqs: Int32,
        num_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.persistent_kernel(
            q_ptr,
            ck_ptr,
            cv_ptr,
            tma_kv_ptr,
            bt_ptr,
            seq_lens_ptr,
            anchor_ptr,
            cstart_ptr,
            sstart_ptr,
            po_ptr,
            pl_ptr,
            split_meta_ptr,
            out_sched_ptr,
            out_canvas_ptr,
            stride_qt,
            stride_qh,
            stride_ckt,
            stride_ckh,
            stride_cvt,
            stride_cvh,
            stride_bt,
            stride_ost,
            stride_osh,
            stride_oct,
            stride_och,
            tma_blk_row_mul,
            tma_kvh_row_mul,
            tma_kvh_col_mul,
            anchor_elem_bytes,
            cstart_elem_bytes,
            scale_log2,
            num_reqs,
            num_ctas,
        ).launch(
            grid=(num_ctas, 1, 1),
            block=(THREADS, 1, 1),
            smem=self.total_smem,
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.enable_pdl,
        )
        self.combine_kernel(
            sstart_ptr,
            po_ptr,
            pl_ptr,
            split_meta_ptr,
            out_sched_ptr,
            out_canvas_ptr,
            stride_ost,
            stride_osh,
            stride_oct,
            stride_och,
            num_ctas,
        ).launch(
            grid=(num_ctas * Int32(4), 1, 1),
            block=(COMBINE_THREADS, 1, 1),
            smem=self.combine_smem,
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.jit
    def _req_kv_len_and_work_tiles(
        self,
        b_idx: Int32,
        seq_lens_ptr: Int64,
        anchor_ptr: Int64,
        sstart_ptr: Int64,
        anchor_elem_bytes: Int32,
    ):
        MODE: cutlass.Constexpr[int] = self.mode
        seq_len = ld_global_nc_i32(seq_lens_ptr + Int64(b_idx) * Int64(4))
        if cutlass.const_expr(MODE == MODE_SF):
            anchor = ld_global_nc_i32(
                anchor_ptr + Int64(b_idx) * Int64(anchor_elem_bytes)
            )
            sstart = ld_global_nc_i32(sstart_ptr + Int64(b_idx) * Int64(4))
            send = ld_global_nc_i32(sstart_ptr + Int64(b_idx + Int32(1)) * Int64(4))
            qlen = send - sstart
            v_kv = seq_len if qlen > Int32(0) else Int32(0)
            c_kv = anchor + Int32(1)
            kv_len = v_kv if v_kv > c_kv else c_kv
        elif cutlass.const_expr(MODE == MODE_TF_VERIFY):
            sstart = ld_global_nc_i32(sstart_ptr + Int64(b_idx) * Int64(4))
            send = ld_global_nc_i32(sstart_ptr + Int64(b_idx + Int32(1)) * Int64(4))
            qlen = send - sstart
            kv_len = seq_len if qlen > Int32(0) else Int32(0)
        else:
            # MODE_TF_DRAFT: seq_lens_ptr holds context_lens
            kv_len = seq_len
        if kv_len < Int32(0):
            kv_len = Int32(0)
        real_tiles = (kv_len + Int32(TILE_KV - 1)) // Int32(TILE_KV)
        work_tiles = real_tiles if real_tiles > Int32(0) else Int32(1)
        return kv_len, real_tiles, work_tiles

    @cute.jit
    def _build_req_prefix_warp0(
        self,
        lane: Int32,
        prefix_smem: Int32,
        num_reqs: Int32,
        seq_lens_ptr: Int64,
        anchor_ptr: Int64,
        sstart_ptr: Int64,
        anchor_elem_bytes: Int32,
    ):
        running = Int32(0)
        max_w = Int32(0)
        if lane == Int32(0):
            st_shared_i32(prefix_smem, Int32(0))
        base_b = Int32(0)
        while base_b < num_reqs:
            b_idx = base_b + lane
            val = Int32(0)
            if b_idx < num_reqs:
                _, _, val = self._req_kv_len_and_work_tiles(
                    b_idx, seq_lens_ptr, anchor_ptr, sstart_ptr, anchor_elem_bytes
                )
            if val > max_w:
                max_w = val
            t1 = shfl_up_i32(val, 1)
            if lane >= Int32(1):
                val = val + t1
            t2 = shfl_up_i32(val, 2)
            if lane >= Int32(2):
                val = val + t2
            t4 = shfl_up_i32(val, 4)
            if lane >= Int32(4):
                val = val + t4
            t8 = shfl_up_i32(val, 8)
            if lane >= Int32(8):
                val = val + t8
            t16 = shfl_up_i32(val, 16)
            if lane >= Int32(16):
                val = val + t16
            inc = running + val
            if b_idx < num_reqs:
                st_shared_i32(prefix_smem + (b_idx + Int32(1)) * Int32(4), inc)
            running = shfl_idx_i32(inc, 31)
            base_b = base_b + Int32(32)
        m16 = shfl_bfly_i32(max_w, 16)
        if m16 > max_w:
            max_w = m16
        m8 = shfl_bfly_i32(max_w, 8)
        if m8 > max_w:
            max_w = m8
        m4 = shfl_bfly_i32(max_w, 4)
        if m4 > max_w:
            max_w = m4
        m2 = shfl_bfly_i32(max_w, 2)
        if m2 > max_w:
            max_w = m2
        m1 = shfl_bfly_i32(max_w, 1)
        if m1 > max_w:
            max_w = m1
        if lane == Int32(0):
            st_shared_i32(prefix_smem + Int32((MAX_REQS + 1) * 4), max_w)

    @cute.jit
    def _find_start_unit(
        self, prefix_smem: Int32, num_reqs: Int32, g_lo: Int32
    ) -> Int32:
        lo = Int32(0)
        hi = num_reqs
        while lo + Int32(1) < hi:
            mid = (lo + hi) >> Int32(1)
            p_mid = ld_shared_i32(prefix_smem + mid * Int32(4)) * Int32(2)
            if p_mid <= g_lo:
                lo = mid
            else:
                hi = mid
        p_lo = ld_shared_i32(prefix_smem + lo * Int32(4))
        p_next = ld_shared_i32(prefix_smem + (lo + Int32(1)) * Int32(4))
        w_t = p_next - p_lo
        u_mid = p_lo * Int32(2) + w_t
        return lo * Int32(2) + (Int32(1) if g_lo >= u_mid else Int32(0))

    @cute.jit
    def issue_qk_mma(
        self,
        d_tmem: Uint32,
        q_base: Int32,
        k_base: Int32,
        q_half_bytes: cutlass.Constexpr[int],
        k_half_bytes: cutlass.Constexpr[int],
        idesc: cutlass.Constexpr[int],
    ):
        a0 = make_sdesc_k_sw128(q_base)
        b0 = make_sdesc_k_sw128(k_base)
        umma_ss_k64(d_tmem, a0, b0, Int32(0), idesc)
        a1 = make_sdesc_k_sw128(q_base + Int32(q_half_bytes))
        b1 = make_sdesc_k_sw128(k_base + Int32(k_half_bytes))
        umma_ss_k64(d_tmem, a1, b1, Int32(1), idesc)

    @cute.jit
    def issue_pv_mma(
        self,
        o_tmem: Uint32,
        p_tmem: Uint32,
        v_base: Int32,
        accum: Int32,
        idesc: cutlass.Constexpr[int],
    ):
        b_desc = make_sdesc_mn_sw128(v_base, 512)
        umma_ts_k64(o_tmem, p_tmem, b_desc, accum, idesc)

    @cute.jit
    def rescale_tmem_o_half(self, lane_o_half_tmem: Uint32, alpha: Float32):
        for c_blk in cutlass.range_constexpr(2):
            col_addr = lane_o_half_tmem + Uint32(c_blk * 32)
            ov = tmem_ld_x32(col_addr)
            scaled = []
            for j in cutlass.range_constexpr(0, 32, 2):
                s0, s1 = mul2_f32(ov[j], ov[j + 1], alpha, alpha)
                scaled.append(s0)
                scaled.append(s1)
            tmem_st_f32_x32(col_addr, scaled)
        tc_wait_st()

    @cute.kernel
    def persistent_kernel(
        self,
        q_ptr: Int64,
        ck_ptr: Int64,
        cv_ptr: Int64,
        tma_kv_ptr: Int64,
        bt_ptr: Int64,
        seq_lens_ptr: Int64,
        anchor_ptr: Int64,
        cstart_ptr: Int64,
        sstart_ptr: Int64,
        po_ptr: Int64,
        pl_ptr: Int64,
        split_meta_ptr: Int64,
        out_sched_ptr: Int64,
        out_canvas_ptr: Int64,
        stride_qt: Int32,
        stride_qh: Int32,
        stride_ckt: Int32,
        stride_ckh: Int32,
        stride_cvt: Int32,
        stride_cvh: Int32,
        stride_bt: Int32,
        stride_ost: Int32,
        stride_osh: Int32,
        stride_oct: Int32,
        stride_och: Int32,
        tma_blk_row_mul: Int32,
        tma_kvh_row_mul: Int32,
        tma_kvh_col_mul: Int32,
        anchor_elem_bytes: Int32,
        cstart_elem_bytes: Int32,
        scale_log2: Float32,
        num_reqs: Int32,
        num_ctas: Int32,
    ):
        MODE: cutlass.Constexpr[int] = self.mode
        RSLOTS: cutlass.Constexpr[int] = self.ring_slots
        EVICT_KV: cutlass.Constexpr[bool] = self.evict_first_kv
        PAGES_PER_TILE: cutlass.Constexpr[int] = self.pages_per_tile
        PAGE_SZ: cutlass.Constexpr[int] = self.page_size
        USE_M64: cutlass.Constexpr[bool] = self.use_m64
        Q_HALF_B: cutlass.Constexpr[int] = self.q_half_bytes
        IDESC_QK: cutlass.Constexpr[int] = IDESC_QK_M64 if USE_M64 else IDESC_QK_M128
        IDESC_PV: cutlass.Constexpr[int] = (
            IDESC_PV_M64_N128 if USE_M64 else IDESC_PV_M128_N128
        )
        N_SM_WARPS: cutlass.Constexpr[int] = self.num_softmax_warps
        ROWS_KVH: cutlass.Constexpr[int] = self.rows_per_kvh

        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        smem = cutlass.memory.SmemAllocator()
        smem_raw = smem.allocate_tensor(
            cutlass.Uint8, cute.make_layout(self.total_smem), 1024
        )
        smem_base = Int32(smem_raw.iterator.toint())

        q_smem = smem_base + Int32(self.off_q)
        kv_ring = smem_base + Int32(self.off_ring)
        ck_smem = smem_base + Int32(self.off_ck)
        cv_smem = smem_base + Int32(self.off_cv)
        exch_smem = smem_base + Int32(self.off_exch)
        prefix_smem = smem_base + Int32(self.off_prefix)
        mbar_base = smem_base + Int32(self.off_mbar)
        tmem_slot_addr = smem_base + Int32(self.off_tmem)

        bar_kv_full = mbar_base
        bar_kv_empty = mbar_base + Int32(RSLOTS * 8)
        bar_s_full = mbar_base + Int32(2 * RSLOTS * 8)
        bar_p_ready = mbar_base + Int32((2 * RSLOTS + 2) * 8)
        bar_o_ready = mbar_base + Int32((2 * RSLOTS + 4) * 8)
        bar_q_ready = mbar_base + Int32((2 * RSLOTS + 6) * 8)
        bar_own_s = mbar_base + Int32((2 * RSLOTS + 7) * 8)
        bar_own_p = mbar_base + Int32((2 * RSLOTS + 8) * 8)
        bar_own_o = mbar_base + Int32((2 * RSLOTS + 9) * 8)

        tma_k_desc = tma_kv_ptr
        tma_v_desc = tma_kv_ptr + Int64(128)

        # ------------------------------------------------------------------
        # 1. PROLOGUE BEFORE griddepcontrol_wait():
        #    Build request tile prefix-sum, acquire tensormaps, alloc TMEM!
        # ------------------------------------------------------------------
        if warp == Int32(0):
            self._build_req_prefix_warp0(
                lane,
                prefix_smem,
                num_reqs,
                seq_lens_ptr,
                anchor_ptr,
                sstart_ptr,
                anchor_elem_bytes,
            )
        if (warp == Int32(3)) & (lane == Int32(0)):
            acquire_tensormap(tma_k_desc)
            acquire_tensormap(tma_v_desc)
        if warp == Int32(7):
            tmem_alloc(tmem_slot_addr)

        cute.arch.sync_threads()
        tmem_base = ld_shared_u32(tmem_slot_addr)

        total_tiles = ld_shared_i32(prefix_smem + num_reqs * Int32(4)) * Int32(2)
        max_w = ld_shared_i32(prefix_smem + Int32((MAX_REQS + 1) * 4))
        base = total_tiles // num_ctas
        rem = total_tiles - base * num_ctas
        split2_mode = (
            (Int32(4) * num_reqs <= num_ctas)
            & (max_w >= Int32(8))
            & (max_w <= (base * Int32(2) + Int32(4)))
        )
        whole_unit_mode = (
            (~split2_mode)
            & (Int32(2) * num_reqs <= num_ctas)
            & (max_w <= Int32(48))
            & (max_w <= (base + Int32(14)))
        )
        g_lo = cta * base + (cta if cta < rem else rem)
        g_hi = g_lo + base + (Int32(1) if cta < rem else Int32(0))
        u_left_split = Int32(0)
        u_right_split = Int32(0)

        # ------------------------------------------------------------------
        # 2. STRICT PDL WAIT before reading ANY Q / KV / Canvas data!
        #    (launch_dependents is emitted at CTA epilogue to avoid SM contention!)
        # ------------------------------------------------------------------
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()

        has_work = g_lo < g_hi
        if split2_mode:
            if cta < Int32(4) * num_reqs:
                b_s2 = cta >> Int32(2)
                w_s2 = ld_shared_i32(
                    prefix_smem + (b_s2 + Int32(1)) * Int32(4)
                ) - ld_shared_i32(prefix_smem + b_s2 * Int32(4))
                has_work = ((cta & Int32(1)) == Int32(0)) | (w_s2 > Int32(1))
            else:
                has_work = cutlass.Boolean(False)
        elif whole_unit_mode:
            has_work = cta < Int32(2) * num_reqs

        if has_work:
            u = (
                (cta >> Int32(1))
                if split2_mode
                else (
                    cta
                    if whole_unit_mode
                    else self._find_start_unit(prefix_smem, num_reqs, g_lo)
                )
            )
            u_last = (
                (cta >> Int32(1))
                if split2_mode
                else (
                    cta
                    if whole_unit_mode
                    else self._find_start_unit(prefix_smem, num_reqs, g_hi - Int32(1))
                )
            )

            while u <= u_last:
                b = u >> Int32(1)
                kvh = u & Int32(1)
                p_b = ld_shared_i32(prefix_smem + b * Int32(4))
                p_next = ld_shared_i32(prefix_smem + (b + Int32(1)) * Int32(4))
                w_tiles = p_next - p_b
                u_lo = p_b * Int32(2) + kvh * w_tiles
                u_hi = u_lo + w_tiles

                t_lo = Int32(0)
                t_hi = w_tiles
                if split2_mode:
                    mid_s2 = (w_tiles + Int32(1)) >> Int32(1)
                    if (cta & Int32(1)) == Int32(0):
                        t_lo = Int32(0)
                        t_hi = mid_s2
                    else:
                        t_lo = mid_s2
                        t_hi = w_tiles
                elif whole_unit_mode:
                    t_lo = Int32(0)
                    t_hi = w_tiles
                else:
                    t_lo = (g_lo - u_lo) if g_lo > u_lo else Int32(0)
                    t_hi = (g_hi - u_lo) if g_hi < u_hi else w_tiles
                is_full_unit = (t_lo == Int32(0)) & (t_hi == w_tiles)

                # Load per-request metadata
                seq_len = ld_global_nc_i32(seq_lens_ptr + Int64(b) * Int64(4))
                anchor = Int32(0)
                sstart = Int32(0)
                qlen = Int32(0)
                cstart = Int32(0)
                kv_len = Int32(0)
                if cutlass.const_expr(MODE == MODE_SF):
                    anchor = ld_global_nc_i32(
                        anchor_ptr + Int64(b) * Int64(anchor_elem_bytes)
                    )
                    sstart = ld_global_nc_i32(sstart_ptr + Int64(b) * Int64(4))
                    send = ld_global_nc_i32(sstart_ptr + Int64(b + Int32(1)) * Int64(4))
                    qlen = send - sstart
                    cstart = ld_global_nc_i32(
                        cstart_ptr + Int64(b) * Int64(cstart_elem_bytes)
                    )
                    v_kv = seq_len if qlen > Int32(0) else Int32(0)
                    c_kv = anchor + Int32(1)
                    kv_len = v_kv if v_kv > c_kv else c_kv
                elif cutlass.const_expr(MODE == MODE_TF_VERIFY):
                    sstart = ld_global_nc_i32(sstart_ptr + Int64(b) * Int64(4))
                    send = ld_global_nc_i32(sstart_ptr + Int64(b + Int32(1)) * Int64(4))
                    qlen = send - sstart
                    kv_len = seq_len if qlen > Int32(0) else Int32(0)
                else:
                    cstart = ld_global_nc_i32(
                        cstart_ptr + Int64(b) * Int64(cstart_elem_bytes)
                    )
                    kv_len = seq_len

                if kv_len < Int32(0):
                    kv_len = Int32(0)
                real_tiles = (kv_len + Int32(TILE_KV - 1)) // Int32(TILE_KV)
                real_hi = t_hi if t_hi < real_tiles else real_tiles
                num_iters = (real_hi - t_lo) if real_hi > t_lo else Int32(0)
                do_own = (
                    (Int32(1) if t_lo == Int32(0) else Int32(0))
                    if cutlass.const_expr(MODE != MODE_TF_VERIFY)
                    else Int32(0)
                )

                # Re-init mbarriers cleanly per unit (sync_threads also fences
                # previous unit's O_smem stores before Q_smem reuse!)
                if tid == Int32(0):
                    for i in cutlass.range_constexpr(RSLOTS):
                        mbar_init(bar_kv_full + Int32(i * 8), 1)
                        mbar_init(bar_kv_empty + Int32(i * 8), 1)
                    mbar_init(bar_s_full, 1)
                    mbar_init(bar_s_full + Int32(8), 1)
                    mbar_init(bar_p_ready, N_SM_WARPS)
                    mbar_init(bar_p_ready + Int32(8), N_SM_WARPS)
                    mbar_init(bar_o_ready, 1)
                    mbar_init(bar_o_ready + Int32(8), 1)
                    mbar_init(bar_q_ready, 7)
                    mbar_init(bar_own_s, 1)
                    mbar_init(bar_own_p, 3)
                    mbar_init(bar_own_o, 1)
                    mbar_init_fence()
                cute.arch.sync_threads()

                # ----------------------------------------------------------
                # 3. LOAD Q (+ canvas_k/v if do_own) CONCURRENTLY WITH TMA!
                # ----------------------------------------------------------
                if warp != Int32(3):
                    ltid = tid if warp < Int32(3) else (tid - Int32(32))
                    h_base = kvh * Int32(4)

                    if cutlass.const_expr(MODE == MODE_TF_VERIFY):
                        # 64 rows x 128 BF16 = 1024 16B chunks -> 5 iters of 224 threads
                        for it_q in cutlass.range_constexpr(5):
                            c_idx = it_q * Int32(224) + ltid
                            if c_idx < Int32(1024):
                                r = c_idx >> Int32(4)
                                ch = c_idx & Int32(15)
                                half = ch >> Int32(3)
                                ch8 = ch & Int32(7)
                                sw_ch = ch8 ^ (r & Int32(7))
                                dst_s = (
                                    q_smem
                                    + half * Int32(Q_HALF_B)
                                    + r * Int32(128)
                                    + sw_ch * Int32(16)
                                )
                                gi = r >> Int32(4)
                                jv = r & Int32(15)
                                if jv < qlen:
                                    src_g = q_ptr + (
                                        Int64(sstart + jv) * Int64(stride_qt)
                                        + Int64(h_base + gi) * Int64(stride_qh)
                                        + Int64(ch * Int32(8))
                                    ) * Int64(2)
                                    cp_async_16(dst_s, src_g)
                                else:
                                    st_shared_u32x4(
                                        dst_s,
                                        Uint32(0),
                                        Uint32(0),
                                        Uint32(0),
                                        Uint32(0),
                                    )
                    else:
                        # MODE_SF or MODE_TF_DRAFT: 96 rows x 128 BF16 = 1536 chunks
                        for it_q in cutlass.range_constexpr(7):
                            c_idx = it_q * Int32(224) + ltid
                            if c_idx < Int32(1536):
                                r = c_idx >> Int32(4)
                                ch = c_idx & Int32(15)
                                half = ch >> Int32(3)
                                ch8 = ch & Int32(7)
                                sw_ch = ch8 ^ (r & Int32(7))
                                dst_s = (
                                    q_smem
                                    + half * Int32(16384)
                                    + r * Int32(128)
                                    + sw_ch * Int32(16)
                                )
                                if r < Int32(64):
                                    gi = r >> Int32(4)
                                    ic = r & Int32(15)
                                    src_g = q_ptr + (
                                        Int64(cstart + ic) * Int64(stride_qt)
                                        + Int64(h_base + gi) * Int64(stride_qh)
                                        + Int64(ch * Int32(8))
                                    ) * Int64(2)
                                    cp_async_16(dst_s, src_g)
                                else:
                                    vr = r - Int32(64)
                                    gi = vr >> Int32(3)
                                    jv = vr & Int32(7)
                                    if cutlass.const_expr(MODE == MODE_SF):
                                        if jv < qlen:
                                            src_g = q_ptr + (
                                                Int64(cstart + Int32(16) + jv)
                                                * Int64(stride_qt)
                                                + Int64(h_base + gi) * Int64(stride_qh)
                                                + Int64(ch * Int32(8))
                                            ) * Int64(2)
                                            cp_async_16(dst_s, src_g)
                                        else:
                                            st_shared_u32x4(
                                                dst_s,
                                                Uint32(0),
                                                Uint32(0),
                                                Uint32(0),
                                                Uint32(0),
                                            )
                                    else:
                                        # MODE_TF_DRAFT: row 16 lives at jv == 0
                                        if jv == Int32(0):
                                            src_g = q_ptr + (
                                                Int64(cstart + Int32(16))
                                                * Int64(stride_qt)
                                                + Int64(h_base + gi) * Int64(stride_qh)
                                                + Int64(ch * Int32(8))
                                            ) * Int64(2)
                                            cp_async_16(dst_s, src_g)
                                        else:
                                            st_shared_u32x4(
                                                dst_s,
                                                Uint32(0),
                                                Uint32(0),
                                                Uint32(0),
                                                Uint32(0),
                                            )

                    if cutlass.const_expr(MODE == MODE_SF):
                        if do_own != Int32(0):
                            for it_c in cutlass.range_constexpr(2):
                                c_idx = it_c * Int32(224) + ltid
                                if c_idx < Int32(256):
                                    r = c_idx >> Int32(4)
                                    ch = c_idx & Int32(15)
                                    half = ch >> Int32(3)
                                    ch8 = ch & Int32(7)
                                    sw_ch = ch8 ^ (r & Int32(7))
                                    c_row = b * Int32(16) + r
                                    dst_ck = (
                                        ck_smem
                                        + half * Int32(2048)
                                        + r * Int32(128)
                                        + sw_ch * Int32(16)
                                    )
                                    src_ck = ck_ptr + (
                                        Int64(c_row) * Int64(stride_ckt)
                                        + Int64(kvh) * Int64(stride_ckh)
                                        + Int64(ch * Int32(8))
                                    ) * Int64(2)
                                    cp_async_16(dst_ck, src_ck)

                                    dst_cv = (
                                        cv_smem
                                        + half * Int32(2048)
                                        + r * Int32(128)
                                        + sw_ch * Int32(16)
                                    )
                                    src_cv = cv_ptr + (
                                        Int64(c_row) * Int64(stride_cvt)
                                        + Int64(kvh) * Int64(stride_cvh)
                                        + Int64(ch * Int32(8))
                                    ) * Int64(2)
                                    cp_async_16(dst_cv, src_cv)
                    elif cutlass.const_expr(MODE == MODE_TF_DRAFT):  # noqa: SIM102
                        if do_own != Int32(0):
                            # 32 rows x 128 BF16 = 512 chunks -> 3 iters of 224 threads
                            for it_c in cutlass.range_constexpr(3):
                                c_idx = it_c * Int32(224) + ltid
                                if c_idx < Int32(512):
                                    r = c_idx >> Int32(4)
                                    ch = c_idx & Int32(15)
                                    half = ch >> Int32(3)
                                    ch8 = ch & Int32(7)
                                    sw_ch = ch8 ^ (r & Int32(7))
                                    dst_ck = (
                                        ck_smem
                                        + half * Int32(4096)
                                        + r * Int32(128)
                                        + sw_ch * Int32(16)
                                    )
                                    dst_cv = (
                                        cv_smem
                                        + half * Int32(4096)
                                        + r * Int32(128)
                                        + sw_ch * Int32(16)
                                    )
                                    if r < Int32(17):
                                        c_row = b * Int32(17) + r
                                        src_ck = ck_ptr + (
                                            Int64(c_row) * Int64(stride_ckt)
                                            + Int64(kvh) * Int64(stride_ckh)
                                            + Int64(ch * Int32(8))
                                        ) * Int64(2)
                                        cp_async_16(dst_ck, src_ck)
                                        src_cv = cv_ptr + (
                                            Int64(c_row) * Int64(stride_cvt)
                                            + Int64(kvh) * Int64(stride_cvh)
                                            + Int64(ch * Int32(8))
                                        ) * Int64(2)
                                        cp_async_16(dst_cv, src_cv)
                                    else:
                                        st_shared_u32x4(
                                            dst_ck,
                                            Uint32(0),
                                            Uint32(0),
                                            Uint32(0),
                                            Uint32(0),
                                        )
                                        st_shared_u32x4(
                                            dst_cv,
                                            Uint32(0),
                                            Uint32(0),
                                            Uint32(0),
                                            Uint32(0),
                                        )

                    cp_async_wait_all()
                    proxy_async_fence()
                    syncwarp()
                    if lane == Int32(0):
                        mbar_arrive(bar_q_ready)

                # ----------------------------------------------------------
                # 4. WARP-SPECIALIZED MAIN EXECUTION
                # ----------------------------------------------------------
                m_i = Float32(float("-inf"))
                l_i = Float32(0.0)

                if warp == Int32(3):
                    # --- WARP 3: Dedicated 2D TMA Producer ---
                    if lane == Int32(0):
                        bt_row = bt_ptr + Int64(b) * Int64(stride_bt) * Int64(4)
                        col_base = kvh * tma_kvh_col_mul
                        last_page = (kv_len - Int32(1)) // Int32(PAGE_SZ)
                        if last_page < Int32(0):
                            last_page = Int32(0)
                        t_idx = Int32(0)
                        while t_idx < num_iters:
                            t_abs = t_lo + t_idx

                            # K[t_idx] -> ring entry idx_k = 2 * t_idx
                            idx_k = t_idx * Int32(2)
                            sk = idx_k % Int32(RSLOTS)
                            ek_phase = ((idx_k // Int32(RSLOTS)) & Int32(1)) ^ Int32(1)
                            if idx_k >= Int32(RSLOTS):
                                mbar_wait(bar_kv_empty + sk * Int32(8), ek_phase)
                            kf_bar = bar_kv_full + sk * Int32(8)
                            k_dst = kv_ring + sk * Int32(16384)
                            mbar_expect_tx(kf_bar, 16384)

                            if cutlass.const_expr(PAGES_PER_TILE == 1):
                                blk = ld_global_nc_i32(bt_row + Int64(t_abs) * Int64(4))
                                row0 = blk * tma_blk_row_mul + kvh * tma_kvh_row_mul
                                tma_load_2d(
                                    k_dst,
                                    tma_k_desc,
                                    kf_bar,
                                    col_base,
                                    row0,
                                    evict_first=EVICT_KV,
                                )
                                tma_load_2d(
                                    k_dst + Int32(8192),
                                    tma_k_desc,
                                    kf_bar,
                                    col_base + Int32(64),
                                    row0,
                                    evict_first=EVICT_KV,
                                )
                            else:
                                sub_bytes: cutlass.Constexpr[int] = (
                                    8192 // PAGES_PER_TILE
                                )
                                for p_sub in cutlass.range_constexpr(PAGES_PER_TILE):
                                    pg = t_abs * Int32(PAGES_PER_TILE) + Int32(p_sub)
                                    if pg > last_page:
                                        pg = last_page
                                    blk = ld_global_nc_i32(
                                        bt_row + Int64(pg) * Int64(4)
                                    )
                                    row0 = blk * tma_blk_row_mul + kvh * tma_kvh_row_mul
                                    tma_load_2d(
                                        k_dst + Int32(p_sub * sub_bytes),
                                        tma_k_desc,
                                        kf_bar,
                                        col_base,
                                        row0,
                                        evict_first=EVICT_KV,
                                    )
                                    tma_load_2d(
                                        k_dst + Int32(8192 + p_sub * sub_bytes),
                                        tma_k_desc,
                                        kf_bar,
                                        col_base + Int32(64),
                                        row0,
                                        evict_first=EVICT_KV,
                                    )

                            # V[t_idx] -> ring entry idx_v = 2 * t_idx + 1
                            idx_v = idx_k + Int32(1)
                            sv = idx_v % Int32(RSLOTS)
                            ev_phase = ((idx_v // Int32(RSLOTS)) & Int32(1)) ^ Int32(1)
                            if idx_v >= Int32(RSLOTS):
                                mbar_wait(bar_kv_empty + sv * Int32(8), ev_phase)
                            vf_bar = bar_kv_full + sv * Int32(8)
                            v_dst = kv_ring + sv * Int32(16384)
                            mbar_expect_tx(vf_bar, 16384)

                            if cutlass.const_expr(PAGES_PER_TILE == 1):
                                blk = ld_global_nc_i32(bt_row + Int64(t_abs) * Int64(4))
                                row0 = blk * tma_blk_row_mul + kvh * tma_kvh_row_mul
                                tma_load_2d(
                                    v_dst,
                                    tma_v_desc,
                                    vf_bar,
                                    col_base,
                                    row0,
                                    evict_first=EVICT_KV,
                                )
                                tma_load_2d(
                                    v_dst + Int32(8192),
                                    tma_v_desc,
                                    vf_bar,
                                    col_base + Int32(64),
                                    row0,
                                    evict_first=EVICT_KV,
                                )
                            else:
                                sub_bytes: cutlass.Constexpr[int] = (  # type: ignore[no-redef]
                                    8192 // PAGES_PER_TILE
                                )
                                for p_sub in cutlass.range_constexpr(PAGES_PER_TILE):
                                    pg = t_abs * Int32(PAGES_PER_TILE) + Int32(p_sub)
                                    if pg > last_page:
                                        pg = last_page
                                    blk = ld_global_nc_i32(
                                        bt_row + Int64(pg) * Int64(4)
                                    )
                                    row0 = blk * tma_blk_row_mul + kvh * tma_kvh_row_mul
                                    tma_load_2d(
                                        v_dst + Int32(p_sub * sub_bytes),
                                        tma_v_desc,
                                        vf_bar,
                                        col_base,
                                        row0,
                                        evict_first=EVICT_KV,
                                    )
                                    tma_load_2d(
                                        v_dst + Int32(8192 + p_sub * sub_bytes),
                                        tma_v_desc,
                                        vf_bar,
                                        col_base + Int32(64),
                                        row0,
                                        evict_first=EVICT_KV,
                                    )

                            t_idx = t_idx + Int32(1)

                        # Drain trailing umma_commit(bar_kv_empty) arrivals before
                        # the next persistent unit reinitializes mbarriers.
                        total_entries = num_iters * Int32(2)
                        q_parity = (total_entries // Int32(RSLOTS)) & Int32(1)
                        rem = total_entries % Int32(RSLOTS)
                        for s in cutlass.range_constexpr(RSLOTS):
                            d_phase = (
                                q_parity if Int32(s) < rem else (q_parity ^ Int32(1))
                            )
                            mbar_wait(bar_kv_empty + Int32(s * 8), d_phase)

                elif warp == Int32(7):
                    # --- WARP 7: Dedicated tcgen05 UMMA Issuer ---
                    if lane == Int32(0):
                        mbar_wait(bar_q_ready, Int32(0))
                    syncwarp()
                    tc_fence_after()

                    if cutlass.const_expr(MODE != MODE_TF_VERIFY):  # noqa: SIM102
                        if do_own != Int32(0):
                            if cutlass.const_expr(MODE == MODE_SF):
                                self.issue_qk_mma(
                                    tmem_base + Uint32(COL_S1),
                                    q_smem,
                                    ck_smem,
                                    16384,
                                    2048,
                                    IDESC_OWN_QK_N16,
                                )
                            else:
                                self.issue_qk_mma(
                                    tmem_base + Uint32(COL_S1),
                                    q_smem,
                                    ck_smem,
                                    16384,
                                    4096,
                                    IDESC_OWN_QK_N32,
                                )
                            umma_commit(bar_own_s)

                    if num_iters > Int32(0):
                        if lane == Int32(0):
                            mbar_wait(bar_kv_full, Int32(0))
                        syncwarp()
                        tc_fence_after()
                        self.issue_qk_mma(
                            tmem_base + Uint32(COL_S0),
                            q_smem,
                            kv_ring,
                            Q_HALF_B,
                            8192,
                            IDESC_QK,
                        )
                        umma_commit(bar_s_full)
                        umma_commit(bar_kv_empty)

                    if cutlass.const_expr(MODE != MODE_TF_VERIFY):  # noqa: SIM102
                        if do_own != Int32(0):
                            if lane == Int32(0):
                                mbar_wait(bar_own_p, Int32(0))
                            syncwarp()
                            tc_fence_after()
                            if cutlass.const_expr(MODE == MODE_SF):
                                b_desc = make_sdesc_mn_sw128(cv_smem, 128)
                                umma_ts_k16(
                                    tmem_base + Uint32(COL_O),
                                    tmem_base + Uint32(COL_S1),
                                    b_desc,
                                    Int32(0),
                                    IDESC_PV_M128_N128,
                                )
                            else:
                                b_desc = make_sdesc_mn_sw128(cv_smem, 256)
                                umma_ts_k32(
                                    tmem_base + Uint32(COL_O),
                                    tmem_base + Uint32(COL_S1),
                                    b_desc,
                                    Int32(0),
                                    IDESC_PV_M128_N128,
                                )
                            umma_commit(bar_own_o)

                    if num_iters > Int32(0):
                        it = Int32(0)
                        while it < num_iters:
                            sb = it & Int32(1)
                            s_phase = (it >> Int32(1)) & Int32(1)
                            next_it = it + Int32(1)

                            if next_it < num_iters:
                                n_idx = next_it * Int32(2)
                                n_slot = n_idx % Int32(RSLOTS)
                                n_fphase = (n_idx // Int32(RSLOTS)) & Int32(1)
                                n_sb = next_it & Int32(1)
                                n_s_col = (
                                    Uint32(COL_S0)
                                    if n_sb == Int32(0)
                                    else Uint32(COL_S1)
                                )
                                if lane == Int32(0):
                                    mbar_wait(bar_kv_full + n_slot * Int32(8), n_fphase)
                                syncwarp()
                                tc_fence_after()
                                self.issue_qk_mma(
                                    tmem_base + n_s_col,
                                    q_smem,
                                    kv_ring + n_slot * Int32(16384),
                                    Q_HALF_B,
                                    8192,
                                    IDESC_QK,
                                )
                                umma_commit(bar_s_full + n_sb * Int32(8))
                                umma_commit(bar_kv_empty + n_slot * Int32(8))

                            v_idx = it * Int32(2) + Int32(1)
                            v_slot = v_idx % Int32(RSLOTS)
                            v_fphase = (v_idx // Int32(RSLOTS)) & Int32(1)
                            p_col = Uint32(COL_S0) if sb == Int32(0) else Uint32(COL_S1)
                            if lane == Int32(0):
                                mbar_wait(
                                    bar_o_ready + sb * Int32(8), s_phase ^ Int32(1)
                                )
                                mbar_wait(bar_p_ready + sb * Int32(8), s_phase)
                                mbar_wait(bar_kv_full + v_slot * Int32(8), v_fphase)
                            syncwarp()
                            tc_fence_after()

                            accum = (
                                Int32(1)
                                if ((it > Int32(0)) | (do_own != Int32(0)))
                                else Int32(0)
                            )
                            self.issue_pv_mma(
                                tmem_base + Uint32(COL_O),
                                tmem_base + p_col,
                                kv_ring + v_slot * Int32(16384),
                                accum,
                                IDESC_PV,
                            )
                            umma_commit(bar_o_ready + sb * Int32(8))
                            umma_commit(bar_kv_empty + v_slot * Int32(8))
                            it = next_it

                        # Drain final bar_o_ready arrivals (even when rescales are
                        # skipped) before the next unit reinitializes mbarriers.
                        if lane == Int32(0):
                            o_parity = (num_iters >> Int32(1)) & Int32(1)
                            o_rem = num_iters & Int32(1)
                            for sb in cutlass.range_constexpr(2):
                                d_phase = (
                                    o_parity
                                    if Int32(sb) < o_rem
                                    else (o_parity ^ Int32(1))
                                )
                                mbar_wait(bar_o_ready + Int32(sb * 8), d_phase)
                        syncwarp()

                    if cutlass.const_expr(MODE != MODE_TF_VERIFY):  # noqa: SIM102
                        if do_own != Int32(0):
                            if lane == Int32(0):
                                mbar_wait(bar_own_o, Int32(0))
                            syncwarp()

                else:
                    # --- Softmax + Half-O Rescale & Epilogue Warps ---
                    w_grp = warp >> Int32(2)  # 0 (left) or 1 (right)
                    w_loc = warp & Int32(3)  # 0, 1, (2)
                    active_sm_warp = (
                        (w_loc < Int32(2))
                        if cutlass.const_expr(MODE == MODE_TF_VERIFY)
                        else cutlass.Boolean(True)
                    )
                    if active_sm_warp:
                        row_id = w_loc * Int32(32) + lane
                        pair_bar = w_loc + Int32(1)
                        col_s_off = Uint32(w_grp * Int32(32))
                        col_p_off = Uint32(w_grp * Int32(16))
                        col_base = w_grp * Int32(32)

                        lane_tmem = tmem_base + (
                            Uint32(w_loc * Int32(32)) << Uint32(16)
                        )
                        lane_o_half_tmem = (
                            lane_tmem + Uint32(COL_O) + Uint32(w_grp * Int32(64))
                        )

                        my_upper = Int32(0)
                        min_upper = Int32(0)
                        if cutlass.const_expr(MODE == MODE_SF):
                            is_canvas_row = w_loc < Int32(2)
                            jv_row = (row_id - Int32(64)) & Int32(7)
                            row_valid = is_canvas_row | (jv_row < qlen)
                            upper_c = anchor + Int32(1)
                            if upper_c < Int32(0):
                                upper_c = Int32(0)
                            upper_v = seq_len - qlen + jv_row + Int32(1)
                            if upper_v < Int32(0):
                                upper_v = Int32(0)
                            my_upper = (
                                upper_c
                                if is_canvas_row
                                else (upper_v if row_valid else Int32(0))
                            )
                            min_v_upper = seq_len - qlen + Int32(1)
                            if min_v_upper < Int32(0):
                                min_v_upper = Int32(0)
                            min_upper = upper_c
                            if (qlen > Int32(0)) & (min_v_upper < min_upper):
                                min_upper = min_v_upper
                        elif cutlass.const_expr(MODE == MODE_TF_VERIFY):
                            jv_row = row_id & Int32(15)
                            row_valid = jv_row < qlen
                            upper_v = seq_len - qlen + jv_row + Int32(1)
                            if upper_v < Int32(0):
                                upper_v = Int32(0)
                            my_upper = upper_v if row_valid else Int32(0)
                            min_upper = seq_len - qlen + Int32(1)
                            if min_upper < Int32(0):
                                min_upper = Int32(0)
                        else:
                            # MODE_TF_DRAFT: all 17 rows attend to 0..kv_len-1
                            is_c16 = w_loc < Int32(2)
                            jv_row = (row_id - Int32(64)) & Int32(7)
                            row_valid = is_c16 | (jv_row == Int32(0))
                            my_upper = kv_len if row_valid else Int32(0)
                            min_upper = kv_len

                        neg_inf = Float32(float("-inf"))
                        my_exch = exch_smem + (w_grp * Int32(96) + row_id) * Int32(4)
                        other_exch = exch_smem + (
                            (Int32(1) - w_grp) * Int32(96) + row_id
                        ) * Int32(4)

                        # 4a. Canvas self-attention softmax (SF or TFD)
                        if cutlass.const_expr(MODE == MODE_SF):
                            if do_own != Int32(0):
                                if w_grp == Int32(0):
                                    if lane == Int32(0):
                                        mbar_wait(bar_own_s, Int32(0))
                                    syncwarp()
                                    tc_fence_after()

                                    if w_loc < Int32(2):
                                        s_own = tmem_ld_x16(lane_tmem + Uint32(COL_S1))
                                        m0 = max_f32(
                                            max_f32(s_own[0], s_own[1]),
                                            max_f32(s_own[2], s_own[3]),
                                        )
                                        m1 = max_f32(
                                            max_f32(s_own[4], s_own[5]),
                                            max_f32(s_own[6], s_own[7]),
                                        )
                                        m2 = max_f32(
                                            max_f32(s_own[8], s_own[9]),
                                            max_f32(s_own[10], s_own[11]),
                                        )
                                        m3 = max_f32(
                                            max_f32(s_own[12], s_own[13]),
                                            max_f32(s_own[14], s_own[15]),
                                        )
                                        rmax = max_f32(max_f32(m0, m1), max_f32(m2, m3))
                                        m_i = rmax * scale_log2
                                        neg_m = -m_i
                                        p_u32 = []
                                        ls0 = Float32(0.0)
                                        ls1 = Float32(0.0)
                                        for k in cutlass.range_constexpr(0, 16, 2):
                                            e0, e1 = fma2_f32(
                                                s_own[k],
                                                s_own[k + 1],
                                                scale_log2,
                                                scale_log2,
                                                neg_m,
                                                neg_m,
                                            )
                                            p0 = exp2_f32(e0)
                                            p1 = exp2_f32(e1)
                                            ls0, ls1 = add2_f32(ls0, ls1, p0, p1)
                                            p_u32.append(pack_bf16x2(p0, p1))
                                        l_i = ls0 + ls1
                                        tmem_st_u32_x8(
                                            lane_tmem + Uint32(COL_S1), p_u32
                                        )
                                    else:
                                        z8 = [Uint32(0)] * 8
                                        tmem_st_u32_x8(lane_tmem + Uint32(COL_S1), z8)

                                    tc_fence_before()
                                    syncwarp()
                                    if lane == Int32(0):
                                        mbar_arrive(bar_own_p)
                                    st_shared_f32(exch_smem + row_id * Int32(4), m_i)

                                bar_sync_64(pair_bar)
                                if w_grp == Int32(1):
                                    m_i = ld_shared_f32(exch_smem + row_id * Int32(4))

                        elif cutlass.const_expr(MODE == MODE_TF_DRAFT):  # noqa: SIM102
                            if do_own != Int32(0):
                                if w_grp == Int32(0):
                                    if lane == Int32(0):
                                        mbar_wait(bar_own_s, Int32(0))
                                    syncwarp()
                                    tc_fence_after()

                                    is_c16 = w_loc < Int32(2)
                                    ic_row = row_id & Int32(15)
                                    jv_row = (row_id - Int32(64)) & Int32(7)
                                    row_valid_tfd = is_c16 | (jv_row == Int32(0))
                                    is_lead = is_c16 & (ic_row == Int32(0))

                                    # Unconditional warp-sync TMEM load/store!
                                    s_own = tmem_ld_x32(lane_tmem + Uint32(COL_S1))
                                    s_masked = []
                                    for k in cutlass.range_constexpr(32):
                                        if cutlass.const_expr(k == 0):
                                            s_masked.append(s_own[0])
                                        elif cutlass.const_expr(k < 17):
                                            sv = neg_inf if is_lead else s_own[k]
                                            s_masked.append(sv)
                                        else:
                                            s_masked.append(neg_inf)
                                    mx = [s_masked[i] for i in range(4)]
                                    for g in cutlass.range_constexpr(1, 4):
                                        for i in cutlass.range_constexpr(4):
                                            mx[i] = max_f32(mx[i], s_masked[g * 4 + i])
                                    rmax = max_f32(
                                        max_f32(
                                            max_f32(mx[0], mx[1]),
                                            max_f32(mx[2], mx[3]),
                                        ),
                                        s_masked[16],
                                    )
                                    m_row = rmax * scale_log2
                                    neg_m = -m_row
                                    p_u32 = []
                                    ls0 = Float32(0.0)
                                    ls1 = Float32(0.0)
                                    for k in cutlass.range_constexpr(0, 32, 2):
                                        if cutlass.const_expr(k < 16):
                                            e0, e1 = fma2_f32(
                                                s_masked[k],
                                                s_masked[k + 1],
                                                scale_log2,
                                                scale_log2,
                                                neg_m,
                                                neg_m,
                                            )
                                            p0 = exp2_f32(e0)
                                            p1 = exp2_f32(e1)
                                            ls0, ls1 = add2_f32(ls0, ls1, p0, p1)
                                            pw = (
                                                pack_bf16x2(p0, p1)
                                                if row_valid_tfd
                                                else Uint32(0)
                                            )
                                            p_u32.append(pw)
                                        elif cutlass.const_expr(k == 16):
                                            e0 = fma_f32(
                                                s_masked[16], scale_log2, neg_m
                                            )
                                            p0 = exp2_f32(e0)
                                            ls0 = ls0 + p0
                                            pw = (
                                                pack_bf16x2(p0, Float32(0.0))
                                                if row_valid_tfd
                                                else Uint32(0)
                                            )
                                            p_u32.append(pw)
                                        else:
                                            p_u32.append(Uint32(0))
                                    if row_valid_tfd:
                                        m_i = m_row
                                        l_i = ls0 + ls1
                                    tmem_st_u32_x16(lane_tmem + Uint32(COL_S1), p_u32)

                                    tc_fence_before()
                                    syncwarp()
                                    if lane == Int32(0):
                                        mbar_arrive(bar_own_p)
                                    st_shared_f32(exch_smem + row_id * Int32(4), m_i)

                                bar_sync_64(pair_bar)
                                if w_grp == Int32(1):
                                    m_i = ld_shared_f32(exch_smem + row_id * Int32(4))

                        # 4b. Main Split-KV Split-Column Softmax + Lazy O-Rescale loop
                        it = Int32(0)
                        while it < num_iters:
                            sb = it & Int32(1)
                            s_phase = (it >> Int32(1)) & Int32(1)
                            s_col = Uint32(COL_S0) if sb == Int32(0) else Uint32(COL_S1)
                            s_tmem = lane_tmem + s_col

                            if lane == Int32(0):
                                mbar_wait(bar_s_full + sb * Int32(8), s_phase)
                            syncwarp()
                            tc_fence_after()

                            s_raw = tmem_ld_x32(s_tmem + col_s_off)

                            t_abs = t_lo + it
                            tile_end = (t_abs + Int32(1)) * Int32(TILE_KV)
                            needs_mask = tile_end > min_upper

                            s_vals = list(s_raw)
                            if needs_mask:
                                valid_cols = (
                                    my_upper - t_abs * Int32(TILE_KV) - col_base
                                )
                                s_vals = [
                                    sel_lt_f32(Int32(k), valid_cols, s_raw[k], neg_inf)
                                    for k in range(32)
                                ]

                            mx = [s_vals[i] for i in range(8)]
                            for g in cutlass.range_constexpr(1, 4):
                                for i in cutlass.range_constexpr(8):
                                    mx[i] = max_f32(mx[i], s_vals[g * 8 + i])
                            m01 = max_f32(mx[0], mx[1])
                            m23 = max_f32(mx[2], mx[3])
                            m45 = max_f32(mx[4], mx[5])
                            m67 = max_f32(mx[6], mx[7])
                            rmax_half = max_f32(max_f32(m01, m23), max_f32(m45, m67))

                            st_shared_f32(my_exch, rmax_half)
                            bar_sync_64(pair_bar)
                            rmax_other = ld_shared_f32(other_exch)
                            rmax = max_f32(rmax_half, rmax_other)

                            m_cur = rmax * scale_log2
                            has_prev = m_i > neg_inf
                            do_rescale = has_prev & (m_cur > (m_i + Float32(8.0)))
                            m_new = m_cur if ((~has_prev) | do_rescale) else m_i
                            m_safe = m_new if m_new > neg_inf else Float32(0.0)
                            neg_m = -m_safe

                            alpha = (
                                exp2_f32(m_i - m_safe) if do_rescale else Float32(1.0)
                            )

                            p_u32 = []
                            sa0 = Float32(0.0)
                            sa1 = Float32(0.0)
                            sb0 = Float32(0.0)
                            sb1 = Float32(0.0)
                            sc0 = Float32(0.0)
                            sc1 = Float32(0.0)
                            sd0 = Float32(0.0)
                            sd1 = Float32(0.0)
                            for k in cutlass.range_constexpr(0, 32, 8):
                                e0, e1 = fma2_f32(
                                    s_vals[k],
                                    s_vals[k + 1],
                                    scale_log2,
                                    scale_log2,
                                    neg_m,
                                    neg_m,
                                )
                                e2, e3 = fma2_f32(
                                    s_vals[k + 2],
                                    s_vals[k + 3],
                                    scale_log2,
                                    scale_log2,
                                    neg_m,
                                    neg_m,
                                )
                                e4, e5 = fma2_f32(
                                    s_vals[k + 4],
                                    s_vals[k + 5],
                                    scale_log2,
                                    scale_log2,
                                    neg_m,
                                    neg_m,
                                )
                                e6, e7 = fma2_f32(
                                    s_vals[k + 6],
                                    s_vals[k + 7],
                                    scale_log2,
                                    scale_log2,
                                    neg_m,
                                    neg_m,
                                )
                                p0 = exp2_f32(e0)
                                p1 = exp2_f32(e1)
                                p2 = exp2_f32(e2)
                                p3 = exp2_f32(e3)
                                p4 = exp2_f32(e4)
                                p5 = exp2_f32(e5)
                                p6 = exp2_f32(e6)
                                p7 = exp2_f32(e7)
                                sa0, sa1 = add2_f32(sa0, sa1, p0, p1)
                                sb0, sb1 = add2_f32(sb0, sb1, p2, p3)
                                sc0, sc1 = add2_f32(sc0, sc1, p4, p5)
                                sd0, sd1 = add2_f32(sd0, sd1, p6, p7)
                                p_u32.append(pack_bf16x2(p0, p1))
                                p_u32.append(pack_bf16x2(p2, p3))
                                p_u32.append(pack_bf16x2(p4, p5))
                                p_u32.append(pack_bf16x2(p6, p7))

                            sa0, sa1 = add2_f32(sa0, sa1, sb0, sb1)
                            sc0, sc1 = add2_f32(sc0, sc1, sd0, sd1)
                            sa0, sa1 = add2_f32(sa0, sa1, sc0, sc1)
                            l_i = fma_f32(l_i, alpha, sa0 + sa1)

                            tmem_st_u32_x16(s_tmem + col_p_off, p_u32)

                            if (it > Int32(0)) | (do_own != Int32(0)):
                                need_rescale = Int32(1) if do_rescale else Int32(0)
                                if warp_any_ne(need_rescale) != Int32(0):
                                    if it == Int32(0):
                                        if lane == Int32(0):
                                            mbar_wait(bar_own_o, Int32(0))
                                    else:
                                        prev_it = it - Int32(1)
                                        prev_sb = prev_it & Int32(1)
                                        prev_phase = (prev_it >> Int32(1)) & Int32(1)
                                        if lane == Int32(0):
                                            mbar_wait(
                                                bar_o_ready + prev_sb * Int32(8),
                                                prev_phase,
                                            )
                                    syncwarp()
                                    tc_fence_after()
                                    self.rescale_tmem_o_half(lane_o_half_tmem, alpha)

                            tc_fence_before()
                            syncwarp()
                            if lane == Int32(0):
                                mbar_arrive(bar_p_ready + sb * Int32(8))

                            m_i = m_new
                            it = it + Int32(1)

                        # Wait for final P @ V before reading O in Epilogue
                        if num_iters > Int32(0):
                            last_it = num_iters - Int32(1)
                            last_sb = last_it & Int32(1)
                            last_phase = (last_it >> Int32(1)) & Int32(1)
                            if lane == Int32(0):
                                mbar_wait(bar_o_ready + last_sb * Int32(8), last_phase)
                            syncwarp()
                            tc_fence_after()
                        elif do_own != Int32(0):
                            if lane == Int32(0):
                                mbar_wait(bar_own_o, Int32(0))
                            syncwarp()
                            tc_fence_after()

                        # 5. EPILOGUE: normalize into O_smem (reuses Q_smem)
                        o_smem = q_smem
                        lse_smem = q_smem + Int32(ROWS_KVH * 256)

                        st_shared_f32(my_exch, l_i)
                        bar_sync_64(pair_bar)
                        l_other = ld_shared_f32(other_exch)
                        l_tot = l_i + l_other
                        has_l = l_tot > Float32(0.0)
                        inv_l = rcp_f32(l_tot) if has_l else Float32(0.0)
                        if w_grp == Int32(0):
                            lse_val = (m_i + log2_f32(l_tot)) if has_l else neg_inf
                            st_shared_f32(lse_smem + row_id * Int32(4), lse_val)

                        row_smem = o_smem + row_id * Int32(256) + w_grp * Int32(128)
                        for c_blk in cutlass.range_constexpr(2):
                            # Unconditional warp-sync TMEM load across all 32 lanes!
                            ov = tmem_ld_x32(lane_o_half_tmem + Uint32(c_blk * 32))
                            if has_l:
                                for q_i in cutlass.range_constexpr(4):
                                    base_j = q_i * 8
                                    w0_a, w0_b = mul2_f32(
                                        ov[base_j], ov[base_j + 1], inv_l, inv_l
                                    )
                                    w1_a, w1_b = mul2_f32(
                                        ov[base_j + 2], ov[base_j + 3], inv_l, inv_l
                                    )
                                    w2_a, w2_b = mul2_f32(
                                        ov[base_j + 4], ov[base_j + 5], inv_l, inv_l
                                    )
                                    w3_a, w3_b = mul2_f32(
                                        ov[base_j + 6], ov[base_j + 7], inv_l, inv_l
                                    )
                                    st_shared_u32x4(
                                        row_smem + Int32(c_blk * 64 + q_i * 16),
                                        pack_bf16x2(w0_a, w0_b),
                                        pack_bf16x2(w1_a, w1_b),
                                        pack_bf16x2(w2_a, w2_b),
                                        pack_bf16x2(w3_a, w3_b),
                                    )
                            else:
                                for q_i in cutlass.range_constexpr(4):
                                    st_shared_u32x4(
                                        row_smem + Int32(c_blk * 64 + q_i * 16),
                                        Uint32(0),
                                        Uint32(0),
                                        Uint32(0),
                                        Uint32(0),
                                    )
                        tc_fence_before()

                # Store O_smem -> final output (if full unit) or L2 partial slot
                o_smem = q_smem
                lse_smem = q_smem + Int32(ROWS_KVH * 256)
                cute.arch.sync_threads()

                h_base = kvh * Int32(4)
                total_chunks: cutlass.Constexpr[int] = ROWS_KVH * 16

                if is_full_unit:
                    c_idx = tid
                    while c_idx < Int32(total_chunks):
                        r = c_idx >> Int32(4)
                        ch = c_idx & Int32(15)
                        w0, w1, w2, w3 = ld_shared_u32x4(
                            o_smem + r * Int32(256) + ch * Int32(16)
                        )
                        if cutlass.const_expr(MODE == MODE_TF_VERIFY):
                            gi = r >> Int32(4)
                            jv = r & Int32(15)
                            if jv < qlen:
                                dst_g = out_sched_ptr + (
                                    Int64(sstart + jv) * Int64(stride_ost)
                                    + Int64(h_base + gi) * Int64(stride_osh)
                                    + Int64(ch * Int32(8))
                                ) * Int64(2)
                                st_global_u32x4(dst_g, w0, w1, w2, w3)
                        elif cutlass.const_expr(MODE == MODE_SF):
                            if r < Int32(64):
                                gi = r >> Int32(4)
                                ic = r & Int32(15)
                                dst_g = out_canvas_ptr + (
                                    Int64(b * Int32(16) + ic) * Int64(stride_oct)
                                    + Int64(h_base + gi) * Int64(stride_och)
                                    + Int64(ch * Int32(8))
                                ) * Int64(2)
                                st_global_u32x4(dst_g, w0, w1, w2, w3)
                            else:
                                vr = r - Int32(64)
                                gi = vr >> Int32(3)
                                jv = vr & Int32(7)
                                if jv < qlen:
                                    dst_g = out_sched_ptr + (
                                        Int64(sstart + jv) * Int64(stride_ost)
                                        + Int64(h_base + gi) * Int64(stride_osh)
                                        + Int64(ch * Int32(8))
                                    ) * Int64(2)
                                    st_global_u32x4(dst_g, w0, w1, w2, w3)
                        else:
                            # MODE_TF_DRAFT
                            if r < Int32(64):
                                gi = r >> Int32(4)
                                ic = r & Int32(15)
                                dst_g = out_canvas_ptr + (
                                    Int64(b * Int32(17) + ic) * Int64(stride_oct)
                                    + Int64(h_base + gi) * Int64(stride_och)
                                    + Int64(ch * Int32(8))
                                ) * Int64(2)
                                st_global_u32x4(dst_g, w0, w1, w2, w3)
                            else:
                                vr = r - Int32(64)
                                gi = vr >> Int32(3)
                                jv = vr & Int32(7)
                                if jv == Int32(0):
                                    dst_g = out_canvas_ptr + (
                                        Int64(b * Int32(17) + Int32(16))
                                        * Int64(stride_oct)
                                        + Int64(h_base + gi) * Int64(stride_och)
                                        + Int64(ch * Int32(8))
                                    ) * Int64(2)
                                    st_global_u32x4(dst_g, w0, w1, w2, w3)
                        c_idx = c_idx + Int32(THREADS)
                else:
                    # Stream-K L2 partial slot:
                    #   t_lo == 0 -> slot 2*cta + 1 (right boundary of cta)
                    #   t_lo >  0 -> slot 2*cta + 0 (left boundary / middle of cta)
                    # Zero-division split metadata: record u+1 for left/right splits!
                    if tid == Int32(0):
                        if t_lo == Int32(0):
                            u_right_split = u + Int32(1)
                        else:
                            u_left_split = u + Int32(1)
                    slot_id = cta * Int32(2) + (
                        Int32(1) if t_lo == Int32(0) else Int32(0)
                    )
                    po_slot_base = po_ptr + Int64(slot_id) * Int64(ROWS_KVH * 256)
                    pl_slot_base = pl_ptr + Int64(slot_id) * Int64(ROWS_KVH * 4)

                    c_idx = tid
                    while c_idx < Int32(total_chunks):
                        r = c_idx >> Int32(4)
                        valid_r = cutlass.Boolean(True)
                        if cutlass.const_expr(MODE == MODE_TF_VERIFY):
                            valid_r = (r & Int32(15)) < qlen
                        elif cutlass.const_expr(MODE == MODE_SF):
                            valid_r = (r < Int32(64)) | (
                                ((r - Int32(64)) & Int32(7)) < qlen
                            )
                        else:
                            valid_r = (r < Int32(64)) | (
                                ((r - Int32(64)) & Int32(7)) == Int32(0)
                            )
                        if valid_r:
                            w0, w1, w2, w3 = ld_shared_u32x4(o_smem + c_idx * Int32(16))
                            st_global_cg_u32x4(
                                po_slot_base + Int64(c_idx * Int32(16)), w0, w1, w2, w3
                            )
                        c_idx = c_idx + Int32(THREADS)

                    if tid < Int32(ROWS_KVH):
                        valid_r = cutlass.Boolean(True)
                        if cutlass.const_expr(MODE == MODE_TF_VERIFY):
                            valid_r = (tid & Int32(15)) < qlen
                        elif cutlass.const_expr(MODE == MODE_SF):
                            valid_r = (tid < Int32(64)) | (
                                ((tid - Int32(64)) & Int32(7)) < qlen
                            )
                        else:
                            valid_r = (tid < Int32(64)) | (
                                ((tid - Int32(64)) & Int32(7)) == Int32(0)
                            )
                        if valid_r:
                            lse_v = ld_shared_f32(lse_smem + tid * Int32(4))
                            st_global_cg_f32(
                                pl_slot_base + Int64(tid * Int32(4)), lse_v
                            )

                u = u + Int32(1)

        if tid == Int32(0):
            st_global_cg_i32(
                split_meta_ptr + Int64(cta) * Int64(4),
                u_left_split | (u_right_split << Int32(16)),
            )
        cute.arch.sync_threads()
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()
        if warp == Int32(7):
            tc_fence_after()
            tmem_dealloc(tmem_base)

    @cute.kernel
    def combine_kernel(
        self,
        sstart_ptr: Int64,
        po_ptr: Int64,
        pl_ptr: Int64,
        split_meta_ptr: Int64,
        out_sched_ptr: Int64,
        out_canvas_ptr: Int64,
        stride_ost: Int32,
        stride_osh: Int32,
        stride_oct: Int32,
        stride_och: Int32,
        num_ctas: Int32,
    ):
        """PDL-chained 4-CTA/SM (592-CTA) L2 boundary reduction (ZERO divisions!)."""
        MODE: cutlass.Constexpr[int] = self.mode
        ROWS_KVH: cutlass.Constexpr[int] = self.rows_per_kvh
        ROW_GRPS_8: cutlass.Constexpr[int] = ROWS_KVH // 8

        tid, _, _ = cute.arch.thread_idx()
        cta_id, _, _ = cute.arch.block_idx()
        num_combine_ctas = num_ctas * Int32(4)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        smem = cutlass.memory.SmemAllocator()
        smem_raw = smem.allocate_tensor(
            cutlass.Uint8, cute.make_layout(self.combine_smem), 128
        )
        smem_base = Int32(smem_raw.iterator.toint())
        meta_smem = smem_base + Int32(self.combine_off_meta)
        u_fast_smem = smem_base + Int32(self.combine_off_u_fast)
        u_big_smem = smem_base + Int32(self.combine_off_u_big)
        counts_smem = smem_base + Int32(self.combine_off_counts)
        w_smem = smem_base + Int32(self.combine_off_w)
        warp_smem = smem_base + Int32(self.combine_off_warp)
        red_smem = smem_base + Int32(self.combine_off_red)

        # STRICT PDL WAIT before reading split_meta / po / pl!
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()

        # Load split_meta[0..num_ctas-1] into SMEM (2 coalesced L2 reads!)
        m0_raw = (
            ld_global_cg_i32(split_meta_ptr + Int64(tid) * Int64(4))
            if tid < num_ctas
            else Int32(0)
        )
        m1_raw = (
            ld_global_cg_i32(split_meta_ptr + Int64(tid + Int32(128)) * Int64(4))
            if (tid + Int32(128)) < num_ctas
            else Int32(0)
        )
        st_shared_i32(meta_smem + tid * Int32(4), m0_raw)
        st_shared_i32(meta_smem + (tid + Int32(128)) * Int32(4), m1_raw)
        cute.arch.sync_threads()

        # Reconstruct (u, n_splits) from SMEM in parallel (ZERO divisions!)
        u0_r = m0_raw >> Int32(16)
        ns0 = Int32(0)
        if u0_r != Int32(0):
            ns0 = Int32(1)
            c2 = tid + Int32(1)
            while (c2 < num_ctas) & (
                (
                    ld_shared_i32(meta_smem + (c2 & Int32(255)) * Int32(4))
                    & Int32(0xFFFF)
                )
                == u0_r
            ):
                ns0 = ns0 + Int32(1)
                c2 = c2 + Int32(1)

        u1_r = m1_raw >> Int32(16)
        ns1 = Int32(0)
        if u1_r != Int32(0):
            ns1 = Int32(1)
            c2 = tid + Int32(129)
            while (c2 < num_ctas) & (
                (
                    ld_shared_i32(meta_smem + (c2 & Int32(255)) * Int32(4))
                    & Int32(0xFFFF)
                )
                == u1_r
            ):
                ns1 = ns1 + Int32(1)
                c2 = c2 + Int32(1)

        cf0 = Int32(1) if ((ns0 >= Int32(2)) & (ns0 <= Int32(8))) else Int32(0)
        cf1 = Int32(1) if ((ns1 >= Int32(2)) & (ns1 <= Int32(8))) else Int32(0)
        cb0 = Int32(1) if (ns0 >= Int32(9)) else Int32(0)
        cb1 = Int32(1) if (ns1 >= Int32(9)) else Int32(0)

        ft = cf0 + cf1
        bt = cb0 + cb1
        for sh in cutlass.range_constexpr(5):
            off = 1 << sh
            tf = shfl_up_i32(ft, off)
            tb = shfl_up_i32(bt, off)
            if lane >= Int32(off):
                ft = ft + tf
                bt = bt + tb
        if lane == Int32(31):
            st_shared_i32(counts_smem + warp * Int32(4), ft)
            st_shared_i32(counts_smem + (warp + Int32(4)) * Int32(4), bt)
        cute.arch.sync_threads()

        wf0 = ld_shared_i32(counts_smem)
        wf1 = ld_shared_i32(counts_smem + Int32(4))
        wf2 = ld_shared_i32(counts_smem + Int32(8))
        wf3 = ld_shared_i32(counts_smem + Int32(12))
        n_fast = wf0 + wf1 + wf2 + wf3
        f_warp_base = (
            Int32(0)
            if warp == Int32(0)
            else (
                wf0
                if warp == Int32(1)
                else ((wf0 + wf1) if warp == Int32(2) else (wf0 + wf1 + wf2))
            )
        )

        wb0 = ld_shared_i32(counts_smem + Int32(16))
        wb1 = ld_shared_i32(counts_smem + Int32(20))
        wb2 = ld_shared_i32(counts_smem + Int32(24))
        wb3 = ld_shared_i32(counts_smem + Int32(28))
        n_big = wb0 + wb1 + wb2 + wb3
        b_warp_base = (
            Int32(0)
            if warp == Int32(0)
            else (
                wb0
                if warp == Int32(1)
                else ((wb0 + wb1) if warp == Int32(2) else (wb0 + wb1 + wb2))
            )
        )

        if (n_fast + n_big) > Int32(0):
            f_pos = f_warp_base + ft - (cf0 + cf1)
            b_pos = b_warp_base + bt - (cb0 + cb1)
            if cf0 != Int32(0):
                st_shared_i32(
                    u_fast_smem + f_pos * Int32(4),
                    (u0_r - Int32(1))
                    | (tid << Int32(10))
                    | ((ns0 - Int32(1)) << Int32(20)),
                )
                f_pos = f_pos + Int32(1)
            if cf1 != Int32(0):
                st_shared_i32(
                    u_fast_smem + f_pos * Int32(4),
                    (u1_r - Int32(1))
                    | ((tid + Int32(128)) << Int32(10))
                    | ((ns1 - Int32(1)) << Int32(20)),
                )
            if cb0 != Int32(0):
                st_shared_i32(
                    u_big_smem + b_pos * Int32(4),
                    (u0_r - Int32(1))
                    | (tid << Int32(10))
                    | ((ns0 - Int32(1)) << Int32(20)),
                )
                b_pos = b_pos + Int32(1)
            if cb1 != Int32(0):
                st_shared_i32(
                    u_big_smem + b_pos * Int32(4),
                    (u1_r - Int32(1))
                    | ((tid + Int32(128)) << Int32(10))
                    | ((ns1 - Int32(1)) << Int32(20)),
                )
            cute.arch.sync_threads()

            hw = tid >> Int32(4)  # 0..7
            hw_odd = hw & Int32(1)
            lane16 = tid & Int32(15)  # 0..15 (8 BF16 elems = 16 B)
            neg_inf = Float32(float("-inf"))

            # --------------------------------------------------------------
            # Phase A: 2 <= n_splits <= 8 -> 8 independent rows/CTA, ZERO sync!
            # --------------------------------------------------------------
            total_fast_tasks = n_fast * Int32(ROW_GRPS_8)
            task = cta_id
            while task < total_fast_tasks:
                idx = task // Int32(ROW_GRPS_8)
                rg = task - idx * Int32(ROW_GRPS_8)
                packed = ld_shared_i32(u_fast_smem + idx * Int32(4))
                u = packed & Int32(0x3FF)
                c_first = (packed >> Int32(10)) & Int32(0x3FF)
                n_splits = ((packed >> Int32(20)) & Int32(0xFF)) + Int32(1)

                b = u >> Int32(1)
                kvh = u & Int32(1)
                h_base = kvh * Int32(4)
                sstart = Int32(0)
                qlen = Int32(0)
                if cutlass.const_expr(MODE != MODE_TF_DRAFT):
                    sstart = ld_global_nc_i32(sstart_ptr + Int64(b) * Int64(4))
                    send = ld_global_nc_i32(sstart_ptr + Int64(b + Int32(1)) * Int64(4))
                    qlen = send - sstart

                r = rg * Int32(8) + hw
                valid_r = cutlass.Boolean(True)
                if cutlass.const_expr(MODE == MODE_TF_VERIFY):
                    valid_r = (r & Int32(15)) < qlen
                elif cutlass.const_expr(MODE == MODE_SF):
                    valid_r = (r < Int32(64)) | (((r - Int32(64)) & Int32(7)) < qlen)
                else:
                    valid_r = (r < Int32(64)) | (
                        ((r - Int32(64)) & Int32(7)) == Int32(0)
                    )

                if valid_r:
                    off_rc = Int64(r * Int32(256) + lane16 * Int32(16))
                    if n_splits == Int32(2):
                        # Fast 2-split path: lane16==0 computes (w0, w1)
                        # and broadcasts to the half-warp (16x less pl L2).
                        slot0 = c_first * Int32(2) + Int32(1)
                        slot1 = (c_first + Int32(1)) * Int32(2)
                        p00, p01, p02, p03 = ld_global_cg_u32x4(
                            po_ptr + Int64(slot0) * Int64(ROWS_KVH * 256) + off_rc
                        )
                        p10, p11, p12, p13 = ld_global_cg_u32x4(
                            po_ptr + Int64(slot1) * Int64(ROWS_KVH * 256) + off_rc
                        )
                        w0 = Float32(0.0)
                        w1 = Float32(0.0)
                        if lane16 == Int32(0):
                            l0 = ld_global_f32(
                                pl_ptr
                                + Int64(slot0) * Int64(ROWS_KVH * 4)
                                + Int64(r * Int32(4))
                            )
                            l1 = ld_global_f32(
                                pl_ptr
                                + Int64(slot1) * Int64(ROWS_KVH * 4)
                                + Int64(r * Int32(4))
                            )
                            m_max = max_f32(l0, l1)
                            m_safe = m_max if m_max > neg_inf else Float32(0.0)
                            e0 = exp2_f32(l0 - m_safe)
                            e1 = exp2_f32(l1 - m_safe)
                            w_sum = e0 + e1
                            inv_w = (
                                rcp_f32(w_sum) if w_sum > Float32(0.0) else Float32(0.0)
                            )
                            w0 = e0 * inv_w
                            w1 = e1 * inv_w
                        if hw_odd == Int32(0):
                            w0 = shfl_idx_f32_lo16(w0)
                            w1 = shfl_idx_f32_lo16(w1)
                        else:
                            w0 = shfl_idx_f32_hi16(w0)
                            w1 = shfl_idx_f32_hi16(w1)

                        f00, f01 = unpack_bf16x2(p00)
                        f02, f03 = unpack_bf16x2(p01)
                        f04, f05 = unpack_bf16x2(p02)
                        f06, f07 = unpack_bf16x2(p03)
                        f10, f11 = unpack_bf16x2(p10)
                        f12, f13 = unpack_bf16x2(p11)
                        f14, f15 = unpack_bf16x2(p12)
                        f16, f17 = unpack_bf16x2(p13)
                        a0, a1 = mul2_f32(f00, f01, w0, w0)
                        a2, a3 = mul2_f32(f02, f03, w0, w0)
                        a4, a5 = mul2_f32(f04, f05, w0, w0)
                        a6, a7 = mul2_f32(f06, f07, w0, w0)
                        a0, a1 = fma2_f32(f10, f11, w1, w1, a0, a1)
                        a2, a3 = fma2_f32(f12, f13, w1, w1, a2, a3)
                        a4, a5 = fma2_f32(f14, f15, w1, w1, a4, a5)
                        a6, a7 = fma2_f32(f16, f17, w1, w1, a6, a7)
                        self._store_final_row(
                            r,
                            b,
                            h_base,
                            sstart,
                            lane16,
                            out_sched_ptr,
                            out_canvas_ptr,
                            stride_ost,
                            stride_osh,
                            stride_oct,
                            stride_och,
                            pack_bf16x2(a0, a1),
                            pack_bf16x2(a2, a3),
                            pack_bf16x2(a4, a5),
                            pack_bf16x2(a6, a7),
                        )
                    else:
                        # General 3..8-split path
                        m_max = neg_inf
                        s_i = Int32(0)
                        while s_i < n_splits:
                            slot_s = (c_first + s_i) * Int32(2) + (
                                Int32(1) if s_i == Int32(0) else Int32(0)
                            )
                            lv = ld_global_f32(
                                pl_ptr
                                + Int64(slot_s) * Int64(ROWS_KVH * 4)
                                + Int64(r * Int32(4))
                            )
                            m_max = max_f32(m_max, lv)
                            s_i = s_i + Int32(1)
                        m_safe = m_max if m_max > neg_inf else Float32(0.0)

                        w_sum = Float32(0.0)
                        a0 = Float32(0.0)
                        a1 = Float32(0.0)
                        a2 = Float32(0.0)
                        a3 = Float32(0.0)
                        a4 = Float32(0.0)
                        a5 = Float32(0.0)
                        a6 = Float32(0.0)
                        a7 = Float32(0.0)

                        s_i = Int32(0)
                        while s_i < n_splits:
                            slot_s = (c_first + s_i) * Int32(2) + (
                                Int32(1) if s_i == Int32(0) else Int32(0)
                            )
                            lv = ld_global_f32(
                                pl_ptr
                                + Int64(slot_s) * Int64(ROWS_KVH * 4)
                                + Int64(r * Int32(4))
                            )
                            e_s = exp2_f32(lv - m_safe)
                            w_sum = w_sum + e_s
                            p00, p01, p02, p03 = ld_global_cg_u32x4(
                                po_ptr + Int64(slot_s) * Int64(ROWS_KVH * 256) + off_rc
                            )
                            f0, f1 = unpack_bf16x2(p00)
                            f2, f3 = unpack_bf16x2(p01)
                            f4, f5 = unpack_bf16x2(p02)
                            f6, f7 = unpack_bf16x2(p03)
                            a0, a1 = fma2_f32(f0, f1, e_s, e_s, a0, a1)
                            a2, a3 = fma2_f32(f2, f3, e_s, e_s, a2, a3)
                            a4, a5 = fma2_f32(f4, f5, e_s, e_s, a4, a5)
                            a6, a7 = fma2_f32(f6, f7, e_s, e_s, a6, a7)
                            s_i = s_i + Int32(1)

                        inv_w = rcp_f32(w_sum) if w_sum > Float32(0.0) else Float32(0.0)
                        a0, a1 = mul2_f32(a0, a1, inv_w, inv_w)
                        a2, a3 = mul2_f32(a2, a3, inv_w, inv_w)
                        a4, a5 = mul2_f32(a4, a5, inv_w, inv_w)
                        a6, a7 = mul2_f32(a6, a7, inv_w, inv_w)
                        self._store_final_row(
                            r,
                            b,
                            h_base,
                            sstart,
                            lane16,
                            out_sched_ptr,
                            out_canvas_ptr,
                            stride_ost,
                            stride_osh,
                            stride_oct,
                            stride_och,
                            pack_bf16x2(a0, a1),
                            pack_bf16x2(a2, a3),
                            pack_bf16x2(a4, a5),
                            pack_bf16x2(a6, a7),
                        )
                task = task + num_combine_ctas

            # --------------------------------------------------------------
            # Phase B: n_splits >= 9 (e.g. rag32k straggler) -> 1 row per CTA
            # --------------------------------------------------------------
            total_big_tasks = n_big * Int32(ROWS_KVH)
            task = cta_id
            while task < total_big_tasks:
                idx = task // Int32(ROWS_KVH)
                r = task - idx * Int32(ROWS_KVH)
                packed = ld_shared_i32(u_big_smem + idx * Int32(4))
                u = packed & Int32(0x3FF)
                c_first = (packed >> Int32(10)) & Int32(0x3FF)
                n_splits = ((packed >> Int32(20)) & Int32(0xFF)) + Int32(1)

                b = u >> Int32(1)
                kvh = u & Int32(1)
                h_base = kvh * Int32(4)
                sstart = Int32(0)
                qlen = Int32(0)
                if cutlass.const_expr(MODE != MODE_TF_DRAFT):
                    sstart = ld_global_nc_i32(sstart_ptr + Int64(b) * Int64(4))
                    send = ld_global_nc_i32(sstart_ptr + Int64(b + Int32(1)) * Int64(4))
                    qlen = send - sstart

                valid_r = cutlass.Boolean(True)
                if cutlass.const_expr(MODE == MODE_TF_VERIFY):
                    valid_r = (r & Int32(15)) < qlen
                elif cutlass.const_expr(MODE == MODE_SF):
                    valid_r = (r < Int32(64)) | (((r - Int32(64)) & Int32(7)) < qlen)
                else:
                    valid_r = (r < Int32(64)) | (
                        ((r - Int32(64)) & Int32(7)) == Int32(0)
                    )

                if valid_r:
                    lv0 = neg_inf
                    lv1 = neg_inf
                    if tid < n_splits:
                        s0_id = (c_first + tid) * Int32(2) + (
                            Int32(1) if tid == Int32(0) else Int32(0)
                        )
                        lv0 = ld_global_f32(
                            pl_ptr
                            + Int64(s0_id) * Int64(ROWS_KVH * 4)
                            + Int64(r * Int32(4))
                        )
                    if tid + Int32(128) < n_splits:
                        s1_id = (c_first + tid + Int32(128)) * Int32(2)
                        lv1 = ld_global_f32(
                            pl_ptr
                            + Int64(s1_id) * Int64(ROWS_KVH * 4)
                            + Int64(r * Int32(4))
                        )
                    wm = max_f32(lv0, lv1)
                    wm = max_f32(wm, shfl_bfly_f32(wm, 16))
                    wm = max_f32(wm, shfl_bfly_f32(wm, 8))
                    wm = max_f32(wm, shfl_bfly_f32(wm, 4))
                    wm = max_f32(wm, shfl_bfly_f32(wm, 2))
                    wm = max_f32(wm, shfl_bfly_f32(wm, 1))
                    if lane == Int32(0):
                        st_shared_f32(warp_smem + warp * Int32(4), wm)
                    cute.arch.sync_threads()

                    m0 = ld_shared_f32(warp_smem)
                    m1 = ld_shared_f32(warp_smem + Int32(4))
                    m2 = ld_shared_f32(warp_smem + Int32(8))
                    m3 = ld_shared_f32(warp_smem + Int32(12))
                    m_max = max_f32(max_f32(m0, m1), max_f32(m2, m3))
                    m_safe = m_max if m_max > neg_inf else Float32(0.0)

                    wv0 = exp2_f32(lv0 - m_safe) if tid < n_splits else Float32(0.0)
                    wv1 = (
                        exp2_f32(lv1 - m_safe)
                        if tid + Int32(128) < n_splits
                        else Float32(0.0)
                    )
                    ws = wv0 + wv1
                    ws = ws + shfl_bfly_f32(ws, 16)
                    ws = ws + shfl_bfly_f32(ws, 8)
                    ws = ws + shfl_bfly_f32(ws, 4)
                    ws = ws + shfl_bfly_f32(ws, 2)
                    ws = ws + shfl_bfly_f32(ws, 1)
                    if lane == Int32(0):
                        st_shared_f32(warp_smem + warp * Int32(4), ws)
                    cute.arch.sync_threads()

                    s0 = ld_shared_f32(warp_smem)
                    s1 = ld_shared_f32(warp_smem + Int32(4))
                    s2 = ld_shared_f32(warp_smem + Int32(8))
                    s3 = ld_shared_f32(warp_smem + Int32(12))
                    w_sum = (s0 + s1) + (s2 + s3)
                    inv_w = rcp_f32(w_sum) if w_sum > Float32(0.0) else Float32(0.0)
                    if tid < n_splits:
                        st_shared_f32(w_smem + tid * Int32(4), wv0 * inv_w)
                    if tid + Int32(128) < n_splits:
                        st_shared_f32(
                            w_smem + (tid + Int32(128)) * Int32(4), wv1 * inv_w
                        )
                    cute.arch.sync_threads()

                    a0 = Float32(0.0)
                    a1 = Float32(0.0)
                    a2 = Float32(0.0)
                    a3 = Float32(0.0)
                    a4 = Float32(0.0)
                    a5 = Float32(0.0)
                    a6 = Float32(0.0)
                    a7 = Float32(0.0)
                    off_rc = Int64(r * Int32(256) + lane16 * Int32(16))

                    s_i = hw
                    while s_i < n_splits:
                        w_s = ld_shared_f32(w_smem + s_i * Int32(4))
                        slot_s = (c_first + s_i) * Int32(2) + (
                            Int32(1) if s_i == Int32(0) else Int32(0)
                        )
                        p00, p01, p02, p03 = ld_global_cg_u32x4(
                            po_ptr + Int64(slot_s) * Int64(ROWS_KVH * 256) + off_rc
                        )
                        f0, f1 = unpack_bf16x2(p00)
                        f2, f3 = unpack_bf16x2(p01)
                        f4, f5 = unpack_bf16x2(p02)
                        f6, f7 = unpack_bf16x2(p03)
                        a0, a1 = fma2_f32(f0, f1, w_s, w_s, a0, a1)
                        a2, a3 = fma2_f32(f2, f3, w_s, w_s, a2, a3)
                        a4, a5 = fma2_f32(f4, f5, w_s, w_s, a4, a5)
                        a6, a7 = fma2_f32(f6, f7, w_s, w_s, a6, a7)
                        s_i = s_i + Int32(8)

                    my_red = red_smem + hw * Int32(512) + lane16 * Int32(32)
                    st_shared_f32x4(my_red, a0, a1, a2, a3)
                    st_shared_f32x4(my_red + Int32(16), a4, a5, a6, a7)
                    cute.arch.sync_threads()

                    if hw == Int32(0):
                        for h in cutlass.range_constexpr(1, 8):
                            h_addr = red_smem + Int32(h * 512) + lane16 * Int32(32)
                            b0, b1, b2, b3 = ld_shared_f32x4(h_addr)
                            b4, b5, b6, b7 = ld_shared_f32x4(h_addr + Int32(16))
                            a0, a1 = add2_f32(a0, a1, b0, b1)
                            a2, a3 = add2_f32(a2, a3, b2, b3)
                            a4, a5 = add2_f32(a4, a5, b4, b5)
                            a6, a7 = add2_f32(a6, a7, b6, b7)
                        self._store_final_row(
                            r,
                            b,
                            h_base,
                            sstart,
                            lane16,
                            out_sched_ptr,
                            out_canvas_ptr,
                            stride_ost,
                            stride_osh,
                            stride_oct,
                            stride_och,
                            pack_bf16x2(a0, a1),
                            pack_bf16x2(a2, a3),
                            pack_bf16x2(a4, a5),
                            pack_bf16x2(a6, a7),
                        )
                    cute.arch.sync_threads()
                task = task + num_combine_ctas

        # Signal downstream O_proj / next layer only AFTER combine stores finish!
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _store_final_row(
        self,
        r: Int32,
        b: Int32,
        h_base: Int32,
        sstart: Int32,
        lane16: Int32,
        out_sched_ptr: Int64,
        out_canvas_ptr: Int64,
        stride_ost: Int32,
        stride_osh: Int32,
        stride_oct: Int32,
        stride_och: Int32,
        ow0: Uint32,
        ow1: Uint32,
        ow2: Uint32,
        ow3: Uint32,
    ):
        MODE: cutlass.Constexpr[int] = self.mode
        if cutlass.const_expr(MODE == MODE_TF_VERIFY):
            gi = r >> Int32(4)
            jv = r & Int32(15)
            dst_g = out_sched_ptr + (
                Int64(sstart + jv) * Int64(stride_ost)
                + Int64(h_base + gi) * Int64(stride_osh)
                + Int64(lane16 * Int32(8))
            ) * Int64(2)
            st_global_u32x4(dst_g, ow0, ow1, ow2, ow3)
        elif cutlass.const_expr(MODE == MODE_SF):
            if r < Int32(64):
                gi = r >> Int32(4)
                ic = r & Int32(15)
                dst_g = out_canvas_ptr + (
                    Int64(b * Int32(16) + ic) * Int64(stride_oct)
                    + Int64(h_base + gi) * Int64(stride_och)
                    + Int64(lane16 * Int32(8))
                ) * Int64(2)
                st_global_u32x4(dst_g, ow0, ow1, ow2, ow3)
            else:
                vr = r - Int32(64)
                gi = vr >> Int32(3)
                jv = vr & Int32(7)
                dst_g = out_sched_ptr + (
                    Int64(sstart + jv) * Int64(stride_ost)
                    + Int64(h_base + gi) * Int64(stride_osh)
                    + Int64(lane16 * Int32(8))
                ) * Int64(2)
                st_global_u32x4(dst_g, ow0, ow1, ow2, ow3)
        else:
            if r < Int32(64):
                gi = r >> Int32(4)
                ic = r & Int32(15)
                dst_g = out_canvas_ptr + (
                    Int64(b * Int32(17) + ic) * Int64(stride_oct)
                    + Int64(h_base + gi) * Int64(stride_och)
                    + Int64(lane16 * Int32(8))
                ) * Int64(2)
                st_global_u32x4(dst_g, ow0, ow1, ow2, ow3)
            else:
                vr = r - Int32(64)
                gi = vr >> Int32(3)
                dst_g = out_canvas_ptr + (
                    Int64(b * Int32(17) + Int32(16)) * Int64(stride_oct)
                    + Int64(h_base + gi) * Int64(stride_och)
                    + Int64(lane16 * Int32(8))
                ) * Int64(2)
                st_global_u32x4(dst_g, ow0, ow1, ow2, ow3)


# ---------------------------------------------------------------------------
# TMA Descriptor Cache, Persistent Scratch Buffer & Public Launch Wrappers
# ---------------------------------------------------------------------------


def _is_sm100_ready(device: torch.device) -> bool:
    if _IS_ROCM or not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major == 10


def _detect_kv_tma_geometry(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
) -> tuple[int, int, int, int, int, int, int] | None:
    """Detect `(page_size, total_rows, width_elems, row_stride_bytes,
    blk_row_mul, kvh_row_mul, kvh_col_mul)` across all 4 BF16 KV layouts."""
    if (
        key_cache.ndim != 4
        or value_cache.ndim != 4
        or key_cache.dtype != torch.bfloat16
        or value_cache.dtype != torch.bfloat16
        or key_cache.shape != value_cache.shape
    ):
        return None
    num_blocks, page_size, hkv, d = key_cache.shape
    if num_blocks <= 0 or page_size not in (16, 32, 64) or hkv != HKV or d != HEAD_DIM:
        return None
    if (key_cache.data_ptr() % 16) != 0 or (value_cache.data_ptr() % 16) != 0:
        return None
    st = key_cache.stride()
    if value_cache.stride() != st:
        return None

    P = page_size
    # Layout 0: ZAYA LBHNC interleaved [num_blocks, Hkv=2, P, 2*128] -> (B, P, 2, 128)
    if st == (2 * P * 256, 256, P * 256, 1):
        return (P, num_blocks * HKV * P, 128, 256 * 2, 2 * P, P, 0)
    # Layout 1: LBNHC interleaved [num_blocks, P, Hkv=2, 2*128]
    if st == (P * 2 * 256, 2 * 256, 256, 1):
        return (P, num_blocks * P, 384, 512 * 2, P, 0, 256)
    # Layout 2: NHD separate [num_blocks, P, Hkv=2, 128]
    if st == (P * 2 * 128, 2 * 128, 128, 1):
        return (P, num_blocks * P, 256, 256 * 2, P, 0, 128)
    # Layout 3: HND separate [num_blocks, Hkv=2, P, 128] -> (B, P, 2, 128)
    if st == (2 * P * 128, 128, P * 128, 1):
        return (P, num_blocks * HKV * P, 128, 128 * 2, 2 * P, P, 0)
    return None


def _encode_tma_maps_device(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    page_size: int,
    total_rows: int,
    width_elems: int,
    row_stride_bytes: int,
) -> torch.Tensor:
    lib = _get_libcuda()
    host_buf = (ctypes.c_ubyte * 256)()
    gdim = (ctypes.c_uint64 * 2)(width_elems, total_rows)
    gstr = (ctypes.c_uint64 * 1)(row_stride_bytes)
    bdim = (ctypes.c_uint32 * 2)(64, page_size)
    estr = (ctypes.c_uint32 * 2)(1, 1)

    for idx, ptr in enumerate((key_cache.data_ptr(), value_cache.data_ptr())):
        dst_ptr = ctypes.addressof(host_buf) + idx * 128
        rc = lib.cuTensorMapEncodeTiled(
            ctypes.c_void_p(dst_ptr),
            _CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
            2,
            ctypes.c_void_p(ptr),
            gdim,
            gstr,
            bdim,
            estr,
            _CU_TENSOR_MAP_INTERLEAVE_NONE,
            _CU_TENSOR_MAP_SWIZZLE_128B,
            _CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            _CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
        if rc != 0:
            raise RuntimeError(f"cuTensorMapEncodeTiled failed with error {rc}")

    host_tensor = torch.frombuffer(bytearray(host_buf), dtype=torch.uint8)
    return host_tensor.to(device=key_cache.device)


def _get_tma_kv_maps(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    geom: tuple[int, int, int, int, int, int, int],
) -> tuple[torch.Tensor, int, int, int, int] | None:
    (
        page_size,
        total_rows,
        width_elems,
        row_stride_bytes,
        blk_mul,
        kvh_r_mul,
        kvh_c_mul,
    ) = geom
    key = (
        key_cache.data_ptr(),
        value_cache.data_ptr(),
        key_cache.shape,
        key_cache.stride(),
    )
    cached = _TMA_DESC_CACHE.get(key)
    if cached is not None:
        _TMA_DESC_CACHE.move_to_end(key)
        return cached
    if torch.cuda.is_current_stream_capturing():
        return None
    dev_buf = _encode_tma_maps_device(
        key_cache, value_cache, page_size, total_rows, width_elems, row_stride_bytes
    )
    entry = (dev_buf, page_size, blk_mul, kvh_r_mul, kvh_c_mul)
    _TMA_DESC_CACHE[key] = entry
    if len(_TMA_DESC_CACHE) > _TMA_DESC_CACHE_MAX:
        _TMA_DESC_CACHE.popitem(last=False)
    return entry


def _default_stages(mode: int, use_m64_for_tfv: bool = False) -> int:
    if mode == MODE_TF_VERIFY:
        return 11
    if mode == MODE_TF_DRAFT:
        return 10
    return 11


def compile_cutedsl_highb_decode_attn(
    mode: int = MODE_SF,
    page_size: int = 64,
    stages: int | None = None,
    enable_pdl: bool = True,
    evict_first_kv: bool = True,
    use_m64_for_tfv: bool = False,
):
    if stages is None:
        stages = _default_stages(mode, use_m64_for_tfv)
    key = (
        mode,
        page_size,
        stages,
        enable_pdl,
        evict_first_kv,
        use_m64_for_tfv,
    )
    cached = _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached
    kernel = CuteDslHighBDecodeAttnKernel(
        mode=mode,
        page_size=page_size,
        stages=stages,
        enable_pdl=enable_pdl,
        evict_first_kv=evict_first_kv,
        use_m64_for_tfv=use_m64_for_tfv,
    )
    compiled = cute.compile(
        kernel,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(4),
        Int32(4),
        Float32(0.0),
        Int32(1),
        Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi",
    )
    entry = (compiled, kernel)
    _COMPILED_CACHE[key] = entry
    return entry


def ensure_cutedsl_highb_buffers(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None:
    """Allocate or reuse fixed `2 * num_sms` L2-resident Stream-K scratch buffers."""
    buf = _BUFFERS.get(device)
    if buf is not None:
        return buf["po"], buf["pl"], buf["split_meta"], buf["num_ctas"]
    if torch.cuda.is_current_stream_capturing():
        return None
    num_ctas = int(torch.cuda.get_device_properties(device).multi_processor_count)
    # 2 * num_ctas slots x 96 rows x 128 BF16 = 7.1 MB on B200 (148 SMs)!
    po = torch.empty((2 * num_ctas, 96, HEAD_DIM), dtype=torch.bfloat16, device=device)
    pl = torch.empty((2 * num_ctas, 96), dtype=torch.float32, device=device)
    split_meta = torch.empty((num_ctas,), dtype=torch.int32, device=device)
    _BUFFERS[device] = {
        "po": po,
        "pl": pl,
        "split_meta": split_meta,
        "num_ctas": num_ctas,
    }
    return po, pl, split_meta, num_ctas


def _is_bf16_3d_ok(t: torch.Tensor, expected_heads: int) -> bool:
    return (
        t.ndim == 3
        and t.dtype == torch.bfloat16
        and t.shape[1] == expected_heads
        and t.shape[2] == HEAD_DIM
        and t.stride(2) == 1
        and (t.data_ptr() % 16) == 0
        and ((t.stride(0) * 2) % 16) == 0
        and ((t.stride(1) * 2) % 16) == 0
    )


def _is_i32_1d_ok(t: torch.Tensor, min_len: int) -> bool:
    return (
        t.ndim == 1
        and t.dtype == torch.int32
        and t.shape[0] >= min_len
        and t.stride(0) == 1
    )


def _is_int_1d_ok(t: torch.Tensor, min_len: int) -> bool:
    return (
        t.ndim == 1
        and t.dtype in (torch.int32, torch.int64)
        and t.shape[0] >= min_len
        and t.stride(0) == 1
    )


def _is_i32_2d_bt_ok(t: torch.Tensor, min_reqs: int) -> bool:
    return (
        t.ndim == 2
        and t.dtype == torch.int32
        and t.shape[0] >= min_reqs
        and t.stride(1) == 1
    )


def warm_cutedsl_highb_tma_maps(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
) -> bool:
    """Pre-encode and cache a layer's 2D TMA KV descriptors outside capture."""
    if not _is_sm100_ready(key_cache.device):
        return False
    geom = _detect_kv_tma_geometry(key_cache, value_cache)
    if geom is None:
        return False
    return _get_tma_kv_maps(key_cache, value_cache, geom) is not None


def warm_cutedsl_highb_decode_kernels(
    device: torch.device,
    page_size: int = 64,
    *,
    enable_pdl: bool = True,
) -> None:
    if not _is_sm100_ready(device) or page_size not in (16, 32, 64):
        return
    ensure_cutedsl_highb_buffers(device)
    for mode in (MODE_SF, MODE_TF_VERIFY, MODE_TF_DRAFT):
        compile_cutedsl_highb_decode_attn(
            mode=mode, page_size=page_size, enable_pdl=enable_pdl
        )


def launch_highb_sf_tensors(
    packed_queries: torch.Tensor,
    canvas_k: torch.Tensor,
    canvas_v: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    anchor_positions: torch.Tensor,
    packed_canvas_start: torch.Tensor,
    scheduled_query_start_loc: torch.Tensor,
    out_scheduled: torch.Tensor,
    out_canvas: torch.Tensor,
    *,
    scale: float,
    num_reqs: int | None = None,
    enable_pdl: bool = True,
    evict_first_kv: bool = True,
    stages: int | None = None,
) -> bool:
    device = packed_queries.device
    if num_reqs is None:
        num_reqs = int(anchor_positions.shape[0])
    if num_reqs == 0:
        return True
    if num_reqs > MAX_REQS:
        return False
    if not (
        _is_bf16_3d_ok(packed_queries, HQ)
        and _is_bf16_3d_ok(canvas_k, HKV)
        and _is_bf16_3d_ok(canvas_v, HKV)
        and _is_bf16_3d_ok(out_scheduled, HQ)
        and _is_bf16_3d_ok(out_canvas, HQ)
        and _is_i32_2d_bt_ok(block_table, num_reqs)
        and _is_i32_1d_ok(seq_lens, num_reqs)
        and _is_int_1d_ok(anchor_positions, num_reqs)
        and _is_int_1d_ok(packed_canvas_start, num_reqs)
        and _is_i32_1d_ok(scheduled_query_start_loc, num_reqs + 1)
    ):
        return False
    geom = _detect_kv_tma_geometry(key_cache, value_cache)
    if geom is None:
        return False
    tma_entry = _get_tma_kv_maps(key_cache, value_cache, geom)
    if tma_entry is None:
        return False
    tma_dev_buf, page_size, blk_row_mul, kvh_row_mul, kvh_col_mul = tma_entry
    bufs = ensure_cutedsl_highb_buffers(device)
    if bufs is None:
        return False
    po, pl, split_meta, num_ctas = bufs
    compiled, _ = compile_cutedsl_highb_decode_attn(
        mode=MODE_SF,
        page_size=page_size,
        stages=stages,
        enable_pdl=enable_pdl,
        evict_first_kv=evict_first_kv,
    )
    compiled(
        Int64(packed_queries.data_ptr()),
        Int64(canvas_k.data_ptr()),
        Int64(canvas_v.data_ptr()),
        Int64(tma_dev_buf.data_ptr()),
        Int64(block_table.data_ptr()),
        Int64(seq_lens.data_ptr()),
        Int64(anchor_positions.data_ptr()),
        Int64(packed_canvas_start.data_ptr()),
        Int64(scheduled_query_start_loc.data_ptr()),
        Int64(po.data_ptr()),
        Int64(pl.data_ptr()),
        Int64(split_meta.data_ptr()),
        Int64(out_scheduled.data_ptr()),
        Int64(out_canvas.data_ptr()),
        Int32(packed_queries.stride(0)),
        Int32(packed_queries.stride(1)),
        Int32(canvas_k.stride(0)),
        Int32(canvas_k.stride(1)),
        Int32(canvas_v.stride(0)),
        Int32(canvas_v.stride(1)),
        Int32(block_table.stride(0)),
        Int32(out_scheduled.stride(0)),
        Int32(out_scheduled.stride(1)),
        Int32(out_canvas.stride(0)),
        Int32(out_canvas.stride(1)),
        Int32(blk_row_mul),
        Int32(kvh_row_mul),
        Int32(kvh_col_mul),
        Int32(anchor_positions.element_size()),
        Int32(packed_canvas_start.element_size()),
        Float32(scale * _LOG2E),
        Int32(num_reqs),
        Int32(num_ctas),
        cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
    )
    return True


def launch_highb_tf_verify_tensors(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    out: torch.Tensor,
    *,
    scale: float,
    num_reqs: int | None = None,
    enable_pdl: bool = True,
    evict_first_kv: bool = True,
    use_m64: bool = False,
    stages: int | None = None,
) -> bool:
    device = query.device
    if num_reqs is None:
        num_reqs = int(query_start_loc.shape[0]) - 1
    if num_reqs == 0:
        return True
    if num_reqs > MAX_REQS:
        return False
    if not (
        _is_bf16_3d_ok(query, HQ)
        and _is_bf16_3d_ok(out, HQ)
        and _is_i32_2d_bt_ok(block_table, num_reqs)
        and _is_i32_1d_ok(seq_lens, num_reqs)
        and _is_i32_1d_ok(query_start_loc, num_reqs + 1)
    ):
        return False
    geom = _detect_kv_tma_geometry(key_cache, value_cache)
    if geom is None:
        return False
    tma_entry = _get_tma_kv_maps(key_cache, value_cache, geom)
    if tma_entry is None:
        return False
    tma_dev_buf, page_size, blk_row_mul, kvh_row_mul, kvh_col_mul = tma_entry
    bufs = ensure_cutedsl_highb_buffers(device)
    if bufs is None:
        return False
    po, pl, split_meta, num_ctas = bufs
    compiled, _ = compile_cutedsl_highb_decode_attn(
        mode=MODE_TF_VERIFY,
        page_size=page_size,
        stages=stages,
        enable_pdl=enable_pdl,
        evict_first_kv=evict_first_kv,
        use_m64_for_tfv=use_m64,
    )
    compiled(
        Int64(query.data_ptr()),
        Int64(0),
        Int64(0),
        Int64(tma_dev_buf.data_ptr()),
        Int64(block_table.data_ptr()),
        Int64(seq_lens.data_ptr()),
        Int64(0),
        Int64(0),
        Int64(query_start_loc.data_ptr()),
        Int64(po.data_ptr()),
        Int64(pl.data_ptr()),
        Int64(split_meta.data_ptr()),
        Int64(out.data_ptr()),
        Int64(0),
        Int32(query.stride(0)),
        Int32(query.stride(1)),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(block_table.stride(0)),
        Int32(out.stride(0)),
        Int32(out.stride(1)),
        Int32(0),
        Int32(0),
        Int32(blk_row_mul),
        Int32(kvh_row_mul),
        Int32(kvh_col_mul),
        Int32(4),
        Int32(4),
        Float32(scale * _LOG2E),
        Int32(num_reqs),
        Int32(num_ctas),
        cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
    )
    return True


def launch_highb_tf_draft_tensors(
    query: torch.Tensor,
    canvas_k: torch.Tensor,
    canvas_v: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    out: torch.Tensor,
    *,
    scale: float,
    num_reqs: int | None = None,
    enable_pdl: bool = True,
    evict_first_kv: bool = True,
    stages: int | None = None,
) -> bool:
    device = query.device
    if num_reqs is None:
        num_reqs = int(context_lens.shape[0])
    if num_reqs == 0:
        return True
    if num_reqs > MAX_REQS:
        return False
    if not (
        _is_bf16_3d_ok(query, HQ)
        and _is_bf16_3d_ok(canvas_k, HKV)
        and _is_bf16_3d_ok(canvas_v, HKV)
        and _is_bf16_3d_ok(out, HQ)
        and _is_i32_2d_bt_ok(block_table, num_reqs)
        and _is_i32_1d_ok(context_lens, num_reqs)
        and _is_int_1d_ok(query_start_loc, num_reqs)
    ):
        return False
    geom = _detect_kv_tma_geometry(key_cache, value_cache)
    if geom is None:
        return False
    tma_entry = _get_tma_kv_maps(key_cache, value_cache, geom)
    if tma_entry is None:
        return False
    tma_dev_buf, page_size, blk_row_mul, kvh_row_mul, kvh_col_mul = tma_entry
    bufs = ensure_cutedsl_highb_buffers(device)
    if bufs is None:
        return False
    po, pl, split_meta, num_ctas = bufs
    compiled, _ = compile_cutedsl_highb_decode_attn(
        mode=MODE_TF_DRAFT,
        page_size=page_size,
        stages=stages,
        enable_pdl=enable_pdl,
        evict_first_kv=evict_first_kv,
    )
    compiled(
        Int64(query.data_ptr()),
        Int64(canvas_k.data_ptr()),
        Int64(canvas_v.data_ptr()),
        Int64(tma_dev_buf.data_ptr()),
        Int64(block_table.data_ptr()),
        Int64(context_lens.data_ptr()),
        Int64(0),
        Int64(query_start_loc.data_ptr()),
        Int64(0),
        Int64(po.data_ptr()),
        Int64(pl.data_ptr()),
        Int64(split_meta.data_ptr()),
        Int64(0),
        Int64(out.data_ptr()),
        Int32(query.stride(0)),
        Int32(query.stride(1)),
        Int32(canvas_k.stride(0)),
        Int32(canvas_k.stride(1)),
        Int32(canvas_v.stride(0)),
        Int32(canvas_v.stride(1)),
        Int32(block_table.stride(0)),
        Int32(0),
        Int32(0),
        Int32(out.stride(0)),
        Int32(out.stride(1)),
        Int32(blk_row_mul),
        Int32(kvh_row_mul),
        Int32(kvh_col_mul),
        Int32(4),
        Int32(query_start_loc.element_size()),
        Float32(scale * _LOG2E),
        Int32(num_reqs),
        Int32(num_ctas),
        cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
    )
    return True
