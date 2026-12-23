# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM100 (Blackwell B200) CuTeDSL Joint KV + Canvas Attention.

Single TVM-FFI-compiled 2-kernel PDL-chained SM100 CuTeDSL pipeline for small
BF16 decode batches (`1 <= B <= 4`):

- Exact geometry: `Hq=8, Hkv=2, GROUP=4, D=128, page_size=64, ROWS=16 (canvas),
  1 <= qlen <= MAX_V=8 (verify), 1 <= B <= 4`, BF16 KV cache.
- **Kernel 1 (`SplitKV`, 8 warps / 256 threads, `min_blocks_per_mp=1`, `0 B` spill)**:
  - 10-slot unified KV 2D-TMA (`SWIZZLE_128B`) ring (`5.0` full KV stages =
    `160 KB`) + `Q_smem` (`32 KB`) + dedicated `canvas_k/v` (`8 KB`) = `206 KB`.
  - 6-warp split-column softmax (warps `{0,1,2}` cols `0..31` & `{4,5,6}` cols
    `32..63`, warp `3` TMA producer, warp `7` `tcgen05` UMMA issuer).
  - FlashAttention-4 lazy `O`-rescale threshold (`8.0` log2 = `256x`) with
    2-buffered `bar_o_ready[0..1]` skipping TMEM `O`-wait/rescale on >99.5% of
    KV pages; `canvas_own` `QK` on `COL_S1` overlaps with KV page 0 `QK(0)`.
  - Direct BF16 store when `total_active == 1`; contiguous `24 KB` per-split
    `po` + `384 B` `pl` write with zero GPU-scope spin barrier when split.
- **Kernel 2 (`Combine`, 4 warps / 128 threads, `31` regs, `0 B` spill)**:
  - Chained via hardware CUDA PDL (`griddepcontrol_wait()` /
    `griddepcontrol_launch_dependents()`), 1 CTA per `(kvh, b, row)`, 8-way
    parallel split reduction in L2, 100% stateless across CUDA Graph replays.
- Strict CUDA PDL ordering: static step metadata, `tmem_alloc`, `mbar_init`,
  and `acquire_tensormap` run before `griddepcontrol_wait()`; ALL reads of
  `packed_queries`, `canvas_k`, `canvas_v`, `key_cache`, and `value_cache`
  occur strictly after `griddepcontrol_wait()`.
"""

from __future__ import annotations

import ctypes
import math
from collections import OrderedDict
from typing import TYPE_CHECKING

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op

from vllm.platforms import current_platform

if TYPE_CHECKING:
    from .attention import ZayaAttention
    from .canvas import ZayaCanvas

_IS_ROCM = current_platform.is_rocm()
_LOG2E = math.log2(math.e)

# Problem constants (ZAYA1.5-8B-Diffusion SF Decode)
HQ = 8
HKV = 2
GROUP = 4
HEAD_DIM = 128
PAGE_SIZE = 64
CANVAS_ROWS = 16
MAX_VERIFY = 8
ROWS_PER_KVH = GROUP * (CANVAS_ROWS + MAX_VERIFY)  # 96
THREADS = 256  # 8 warps: {0,1,2}+{4,5,6} split-col softmax, 3 TMA, 7 UMMA
COMBINE_THREADS = 128  # 4 warps = 8 half-warps (8-way parallel split reduce)
COMBINE_SMEM = 5120  # 512B weights + 512B warp scratch + 4096B red_smem

# TMEM column layout (256 cols total)
TMEM_COLS = 256
COL_S0 = 0
COL_S1 = 64
COL_O = 128

# tcgen05.mma.cta_group::1.kind::f16 instruction descriptors (BF16 x BF16 -> FP32)
#   bits [5:4]   = 1 (FP32 accum)
#   bits [9:7]   = 1 (BF16 A)
#   bits [12:10] = 1 (BF16 B)
#   bits [22:17] = N // 8
#   bits [28:24] = M // 16
IDESC_QK = (1 << 4) | (1 << 7) | (1 << 10) | ((64 // 8) << 17) | ((128 // 16) << 24)
IDESC_OWN_QK = (1 << 4) | (1 << 7) | (1 << 10) | ((16 // 8) << 17) | ((128 // 16) << 24)
IDESC_PV_N128 = (
    (1 << 4)
    | (1 << 7)
    | (1 << 10)
    | (1 << 16)  # transpose B (V is row-major [K, N], tcgen05 expects MN-major)
    | ((128 // 8) << 17)
    | ((128 // 16) << 24)
)

# Persistent scratch sizing & split budget (1 CTA/SM on SM100 tcgen05, 148 SMs!)
MAX_SPLITS = 72
_SPLITS_BY_B: dict[int, int] = {
    1: 64,  # 2 * 64 = 128 CTAs
    2: 36,  # 4 * 36 = 144 CTAs
    3: 24,  # 6 * 24 = 144 CTAs
    4: 18,  # 8 * 18 = 144 CTAs
}

# Module-level caches (CUDA-graph safe: populated eagerly outside capture)
_BUFFERS: dict[torch.device, dict] = {}
_TMA_DESC_CACHE: OrderedDict[tuple, tuple] = OrderedDict()
_TMA_DESC_CACHE_MAX = 64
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


# --- Sync & Memory helpers ---


@_asm()
def syncwarp():
    return "bar.warp.sync 0xffffffff;", "~{memory}", ()


@_asm()
def bar_sync_64(bar_id: Int32):
    return "bar.sync $0, 64;", "r,~{memory}", (Int32(bar_id),)


@_asm(Int32, pure=False)
def ld_global_nc_i32(addr: Int64):
    return "ld.global.nc.s32 $0, [$1];", "=r,l,~{memory}", (Int64(addr),)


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


# --- Math helpers (SM100 packed f32x2) ---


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


@_asm(Float32, pure=False)
def shfl_bfly_f32(val: Float32, offset: int):
    return (
        f"shfl.sync.bfly.b32 $0, $1, {offset}, 31, 0xffffffff;",
        "=f,f",
        (Float32(val),),
    )


# --- TMA & MBarrier helpers ---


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


# --- SM100 tcgen05 TMEM & UMMA helpers ---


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


# --- tcgen05 SMEM Matrix Descriptors (SWIZZLE_128B) ---


@cute.jit
def make_sdesc_k_sw128(smem_addr: Int32) -> Uint64:
    """K-major SWIZZLE_128B descriptor: SBO=64 (1024B = 8 rows x 128B), LBO=1."""
    base_hi = Uint64((2 << 61) | (1 << 46) | (64 << 32) | (1 << 16))
    return base_hi | Uint64((smem_addr >> Int32(4)) & Int32(0x3FFF))


@cute.jit
def make_sdesc_mn_sw128(smem_addr: Int32, lbo_16b: cutlass.Constexpr[int]) -> Uint64:
    """MN-major SWIZZLE_128B descriptor for V: SBO=64 (1024B), LBO=`lbo_16b`."""
    base_hi = Uint64((2 << 61) | (1 << 46) | (64 << 32) | (lbo_16b << 16))
    return base_hi | Uint64((smem_addr >> Int32(4)) & Int32(0x3FFF))


# ---------------------------------------------------------------------------
# Single-Launch 2-CTA/SM SM100 tcgen05 + Unified 3-Slot TMA Ring Kernel
# ---------------------------------------------------------------------------


class CuteDslShortJointAttnKernel:
    """2-launch PDL SM100 tcgen05 Split-KV + 8-Way Parallel-Split Combine."""

    def __init__(
        self,
        stages: int = 10,
        causal_lead: bool = False,
        enable_pdl: bool = True,
        min_tiles_per_split: int = 1,
        evict_first_kv: bool = False,
        single_split_max_tiles: int = 1,
    ):
        # `stages` is the number of 16 KB slots in the unified KV TMA ring:
        #   stages = 10 -> 160 KB ring (5.0 full KV stages) + 32 KB Q + 8 KB canvas
        assert stages >= 3
        self.ring_slots = stages
        self.causal_lead = causal_lead
        self.enable_pdl = enable_pdl
        self.min_tiles_per_split = min_tiles_per_split
        self.evict_first_kv = evict_first_kv
        self.single_split_max_tiles = single_split_max_tiles

        # All tensor SMEM buffers are 1024B-aligned for SWIZZLE_128B!
        self.off_q = 0  # 32,768 B (Q [128, 128] BF16)
        self.off_ring = 32 * 1024  # ring_slots * 16,384 B (unified K & V ring)
        self.off_ck = self.off_ring + stages * 16 * 1024  # 4,096 B (canvas_k)
        self.off_cv = self.off_ck + 4 * 1024  # 4,096 B (canvas_v)
        self.off_exch = self.off_cv + 4 * 1024  # 1,024 B (2 x 96 f32 warp-pair exch)
        self.off_mbar = self.off_exch + 1024
        self.num_mbars = 2 * stages + 10
        self.off_tmem = self.off_mbar + self.num_mbars * 8
        self.total_smem = ((self.off_tmem + 16 + 127) // 128) * 128

    def smem_bytes(self) -> int:
        return self.total_smem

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
        po_max_splits: Int32,
        scale_log2: Float32,
        num_reqs: Int32,
        num_splits: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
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
            po_max_splits,
            scale_log2,
            num_splits,
        ).launch(
            grid=(HKV, num_reqs, num_splits),
            block=(THREADS, 1, 1),
            smem=self.total_smem,
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.enable_pdl,
        )
        self.combine_kernel(
            seq_lens_ptr,
            anchor_ptr,
            sstart_ptr,
            po_ptr,
            pl_ptr,
            out_sched_ptr,
            out_canvas_ptr,
            stride_ost,
            stride_osh,
            stride_oct,
            stride_och,
            anchor_elem_bytes,
            po_max_splits,
            num_splits,
        ).launch(
            grid=(HKV, num_reqs, ROWS_PER_KVH),
            block=(COMBINE_THREADS, 1, 1),
            smem=COMBINE_SMEM,
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.jit
    def _compute_split_schedule(
        self,
        seq_len: Int32,
        anchor: Int32,
        qlen: Int32,
        num_splits: Int32,
    ):
        v_kv = seq_len if qlen > Int32(0) else Int32(0)
        c_kv = anchor + Int32(1)
        kv_len = v_kv if v_kv > c_kv else c_kv
        if kv_len < Int32(0):
            kv_len = Int32(0)
        num_tiles = (kv_len + Int32(PAGE_SIZE - 1)) // Int32(PAGE_SIZE)

        single_max: cutlass.Constexpr[int] = self.single_split_max_tiles
        min_tps: cutlass.Constexpr[int] = self.min_tiles_per_split
        tps = (num_tiles + num_splits - Int32(1)) // num_splits
        if tps < Int32(min_tps):
            tps = Int32(min_tps)
        kv_splits = (num_tiles + tps - Int32(1)) // tps
        if kv_splits < Int32(1):
            kv_splits = Int32(1)
        if num_tiles <= Int32(single_max):
            kv_splits = Int32(1)
            tps = num_tiles if num_tiles > Int32(1) else Int32(1)

        separate_canvas = (kv_splits > Int32(1)) & (kv_splits < num_splits)
        total_active = kv_splits + (Int32(1) if separate_canvas else Int32(0))
        return num_tiles, tps, kv_splits, separate_canvas, total_active

    @cute.jit
    def issue_qk_mma(
        self,
        d_tmem: Uint32,
        q_base: Int32,
        k_base: Int32,
        k_half_bytes: cutlass.Constexpr[int],
        idesc: cutlass.Constexpr[int],
    ):
        a0 = make_sdesc_k_sw128(q_base)
        b0 = make_sdesc_k_sw128(k_base)
        umma_ss_k64(d_tmem, a0, b0, Int32(0), idesc)
        a1 = make_sdesc_k_sw128(q_base + Int32(16384))
        b1 = make_sdesc_k_sw128(k_base + Int32(k_half_bytes))
        umma_ss_k64(d_tmem, a1, b1, Int32(1), idesc)

    @cute.jit
    def issue_pv_mma(
        self,
        o_tmem: Uint32,
        p_tmem: Uint32,
        v_base: Int32,
        accum: Int32,
    ):
        b_desc = make_sdesc_mn_sw128(v_base, 512)
        umma_ts_k64(o_tmem, p_tmem, b_desc, accum, IDESC_PV_N128)

    @cute.jit
    def issue_own_pv_mma(
        self,
        o_tmem: Uint32,
        p_tmem: Uint32,
        cv_base: Int32,
    ):
        # canvas_v is 2 halves of [16, 64] BF16 (2,048 B each -> LBO = 2048/16 = 128)
        b_desc = make_sdesc_mn_sw128(cv_base, 128)
        umma_ts_k16(o_tmem, p_tmem, b_desc, Int32(0), IDESC_PV_N128)

    @cute.jit
    def rescale_tmem_o_half(self, lane_o_half_tmem: Uint32, alpha: Float32):
        """Rescale 64 FP32 columns (half of O) in TMEM (2 x 32-col chunks)."""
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
    def kernel(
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
        po_max_splits: Int32,
        scale_log2: Float32,
        num_splits: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        kvh, b, sp = cute.arch.block_idx()
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        # ------------------------------------------------------------------
        # 1. PROLOGUE BEFORE griddepcontrol_wait():
        #    Read static host-written step metadata & compute split schedule!
        # ------------------------------------------------------------------
        seq_len = ld_global_nc_i32(seq_lens_ptr + Int64(b) * Int64(4))
        anchor = ld_global_nc_i32(anchor_ptr + Int64(b) * Int64(anchor_elem_bytes))
        sstart = ld_global_nc_i32(sstart_ptr + Int64(b) * Int64(4))
        send = ld_global_nc_i32(sstart_ptr + Int64(b + Int32(1)) * Int64(4))
        qlen = send - sstart
        cstart = ld_global_nc_i32(cstart_ptr + Int64(b) * Int64(cstart_elem_bytes))

        num_tiles, tps, kv_splits, separate_canvas, total_active = (
            self._compute_split_schedule(seq_len, anchor, qlen, num_splits)
        )

        smem = cutlass.memory.SmemAllocator()
        smem_raw = smem.allocate_tensor(
            cutlass.Uint8, cute.make_layout(self.total_smem), 1024
        )
        smem_base = Int32(smem_raw.iterator.toint())

        if sp < total_active:
            do_own = (sp == kv_splits) if separate_canvas else (sp == Int32(0))
            t_start = sp * tps if sp < kv_splits else num_tiles
            t_end = t_start + tps
            if t_end > num_tiles:
                t_end = num_tiles
            num_iters = t_end - t_start
            if num_iters < Int32(0):
                num_iters = Int32(0)

            self._run_active(
                tid,
                warp,
                lane,
                kvh,
                b,
                sp,
                smem_base,
                seq_len,
                anchor,
                sstart,
                qlen,
                cstart,
                t_start,
                num_iters,
                total_active,
                Int32(1) if do_own else Int32(0),
                q_ptr,
                ck_ptr,
                cv_ptr,
                tma_kv_ptr,
                bt_ptr,
                po_ptr,
                pl_ptr,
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
                po_max_splits,
                scale_log2,
            )

    @cute.jit
    def _run_active(
        self,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        kvh: Int32,
        b: Int32,
        sp: Int32,
        smem_base: Int32,
        seq_len: Int32,
        anchor: Int32,
        sstart: Int32,
        qlen: Int32,
        cstart: Int32,
        t_start: Int32,
        num_iters: Int32,
        total_active: Int32,
        do_own: Int32,
        q_ptr: Int64,
        ck_ptr: Int64,
        cv_ptr: Int64,
        tma_kv_ptr: Int64,
        bt_ptr: Int64,
        po_ptr: Int64,
        pl_ptr: Int64,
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
        po_max_splits: Int32,
        scale_log2: Float32,
    ):
        RSLOTS: cutlass.Constexpr[int] = self.ring_slots
        EVICT_KV: cutlass.Constexpr[bool] = self.evict_first_kv

        q_smem = smem_base + Int32(self.off_q)
        kv_ring = smem_base + Int32(self.off_ring)
        ck_smem = smem_base + Int32(self.off_ck)
        cv_smem = smem_base + Int32(self.off_cv)
        exch_smem = smem_base + Int32(self.off_exch)
        mbar_base = smem_base + Int32(self.off_mbar)
        tmem_slot_addr = smem_base + Int32(self.off_tmem)

        # MBarrier layout (8 bytes each):
        #   [0 .. R-1]       : kv_full[0..R-1]  (count=1)
        #   [R .. 2R-1]      : kv_empty[0..R-1] (count=1)
        #   [2R + 0, 2R + 1] : s_full[0..1]     (count=1)
        #   [2R + 2, 2R + 3] : p_ready[0..1]    (count=6: warps 0,1,2,4,5,6)
        #   [2R + 4, 2R + 5] : o_ready[0..1]    (count=1, 2-buffered!)
        #   [2R + 6]         : q_ready          (count=7: all except TMA warp 3)
        #   [2R + 7]         : own_s_full       (count=1)
        #   [2R + 8]         : own_p_ready      (count=3: warps 0,1,2)
        #   [2R + 9]         : own_o_ready      (count=1)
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

        # Allocate TMEM, init mbarriers, and acquire tensormaps BEFORE gdc_wait!
        if warp == Int32(7):
            tmem_alloc(tmem_slot_addr)
        if tid == Int32(0):
            for i in cutlass.range_constexpr(RSLOTS):
                mbar_init(bar_kv_full + Int32(i * 8), 1)
                mbar_init(bar_kv_empty + Int32(i * 8), 1)
            mbar_init(bar_s_full, 1)
            mbar_init(bar_s_full + Int32(8), 1)
            mbar_init(bar_p_ready, 6)
            mbar_init(bar_p_ready + Int32(8), 6)
            mbar_init(bar_o_ready, 1)
            mbar_init(bar_o_ready + Int32(8), 1)
            mbar_init(bar_q_ready, 7)
            mbar_init(bar_own_s, 1)
            mbar_init(bar_own_p, 3)
            mbar_init(bar_own_o, 1)
            mbar_init_fence()
        if (warp == Int32(3)) & (lane == Int32(0)):
            acquire_tensormap(tma_k_desc)
            acquire_tensormap(tma_v_desc)

        cute.arch.sync_threads()
        tmem_base = ld_shared_u32(tmem_slot_addr)

        # ------------------------------------------------------------------
        # 2. STRICT PDL WAIT before reading ANY CCA_qkv / KV data!
        # ------------------------------------------------------------------
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        # ------------------------------------------------------------------
        # 3. LOAD Q (+ canvas_k/v if do_own) CONCURRENTLY WITH TMA WARP 3!
        #    7 warps (224 threads) -> only 7 iters for Q, 2 iters for canvas!
        # ------------------------------------------------------------------
        if warp != Int32(3):
            ltid = tid if warp < Int32(3) else (tid - Int32(32))
            h_base = kvh * Int32(4)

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
                        if jv < qlen:
                            src_g = q_ptr + (
                                Int64(cstart + Int32(16) + jv) * Int64(stride_qt)
                                + Int64(h_base + gi) * Int64(stride_qh)
                                + Int64(ch * Int32(8))
                            ) * Int64(2)
                            cp_async_16(dst_s, src_g)
                        else:
                            st_shared_u32x4(
                                dst_s, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                            )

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

            cp_async_wait_all()
            proxy_async_fence()
            syncwarp()
            if lane == Int32(0):
                mbar_arrive(bar_q_ready)

        # ------------------------------------------------------------------
        # 4. WARP-SPECIALIZED MAIN EXECUTION (Unified 3-Slot KV Ring!)
        # ------------------------------------------------------------------
        m_i = Float32(float("-inf"))
        l_i = Float32(0.0)

        if warp == Int32(3):
            # --- WARP 3: Dedicated 2D TMA Producer (K[t] at 2t, V[t] at 2t+1) ---
            if lane == Int32(0):
                bt_row = bt_ptr + Int64(b) * Int64(stride_bt) * Int64(4)
                col_base = kvh * tma_kvh_col_mul
                t_idx = Int32(0)
                while t_idx < num_iters:
                    blk = ld_global_nc_i32(bt_row + Int64(t_start + t_idx) * Int64(4))
                    row0 = blk * tma_blk_row_mul + kvh * tma_kvh_row_mul

                    # K[t_idx] -> ring entry idx_k = 2 * t_idx
                    idx_k = t_idx * Int32(2)
                    sk = idx_k % Int32(RSLOTS)
                    ek_phase = ((idx_k // Int32(RSLOTS)) & Int32(1)) ^ Int32(1)
                    if idx_k >= Int32(RSLOTS):
                        mbar_wait(bar_kv_empty + sk * Int32(8), ek_phase)
                    kf_bar = bar_kv_full + sk * Int32(8)
                    k_dst = kv_ring + sk * Int32(16384)
                    mbar_expect_tx(kf_bar, 16384)
                    tma_load_2d(
                        k_dst, tma_k_desc, kf_bar, col_base, row0, evict_first=EVICT_KV
                    )
                    tma_load_2d(
                        k_dst + Int32(8192),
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
                    tma_load_2d(
                        v_dst, tma_v_desc, vf_bar, col_base, row0, evict_first=EVICT_KV
                    )
                    tma_load_2d(
                        v_dst + Int32(8192),
                        tma_v_desc,
                        vf_bar,
                        col_base + Int32(64),
                        row0,
                        evict_first=EVICT_KV,
                    )

                    t_idx = t_idx + Int32(1)

                # Drain trailing umma_commit(bar_kv_empty) arrivals before exit.
                total_entries = num_iters * Int32(2)
                q_parity = (total_entries // Int32(RSLOTS)) & Int32(1)
                rem = total_entries % Int32(RSLOTS)
                for s in cutlass.range_constexpr(RSLOTS):
                    d_phase = q_parity if Int32(s) < rem else (q_parity ^ Int32(1))
                    mbar_wait(bar_kv_empty + Int32(s * 8), d_phase)

        elif warp == Int32(7):
            # --- WARP 7: Dedicated tcgen05 UMMA Issuer ---
            if lane == Int32(0):
                mbar_wait(bar_q_ready, Int32(0))
            syncwarp()
            tc_fence_after()

            # Overlap own_QK (on COL_S1!) with KV QK(0) (on COL_S0!)!
            if do_own != Int32(0):
                self.issue_qk_mma(
                    tmem_base + Uint32(COL_S1), q_smem, ck_smem, 2048, IDESC_OWN_QK
                )
                umma_commit(bar_own_s)

            if num_iters > Int32(0):
                if lane == Int32(0):
                    mbar_wait(bar_kv_full, Int32(0))
                syncwarp()
                tc_fence_after()
                self.issue_qk_mma(
                    tmem_base + Uint32(COL_S0), q_smem, kv_ring, 8192, IDESC_QK
                )
                umma_commit(bar_s_full)
                umma_commit(bar_kv_empty)

            if do_own != Int32(0):
                if lane == Int32(0):
                    mbar_wait(bar_own_p, Int32(0))
                syncwarp()
                tc_fence_after()
                self.issue_own_pv_mma(
                    tmem_base + Uint32(COL_O), tmem_base + Uint32(COL_S1), cv_smem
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
                        n_s_col = Uint32(COL_S0) if n_sb == Int32(0) else Uint32(COL_S1)
                        if lane == Int32(0):
                            mbar_wait(bar_kv_full + n_slot * Int32(8), n_fphase)
                        syncwarp()
                        tc_fence_after()
                        self.issue_qk_mma(
                            tmem_base + n_s_col,
                            q_smem,
                            kv_ring + n_slot * Int32(16384),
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
                        mbar_wait(bar_o_ready + sb * Int32(8), s_phase ^ Int32(1))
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
                    )
                    umma_commit(bar_o_ready + sb * Int32(8))
                    umma_commit(bar_kv_empty + v_slot * Int32(8))
                    it = next_it

                # Drain final bar_o_ready arrivals (even when rescales are
                # skipped) before TMEM dealloc and CTA exit.
                if lane == Int32(0):
                    o_parity = (num_iters >> Int32(1)) & Int32(1)
                    o_rem = num_iters & Int32(1)
                    for sb in cutlass.range_constexpr(2):
                        d_phase = (
                            o_parity if Int32(sb) < o_rem else (o_parity ^ Int32(1))
                        )
                        mbar_wait(bar_o_ready + Int32(sb * 8), d_phase)
                syncwarp()

            if do_own != Int32(0):
                if lane == Int32(0):
                    mbar_wait(bar_own_o, Int32(0))
                syncwarp()

        else:
            # --- WARPS {0,1,2} (cols 0..31) & {4,5,6} (cols 32..63):
            #     6-Warp Split-Column Softmax + Half-O Rescale & Epilogue! ---
            w_grp = warp >> Int32(2)  # 0 (left half) or 1 (right half)
            w_loc = warp & Int32(3)  # 0, 1, 2 (row group 0..31, 32..63, 64..95)
            row_id = w_loc * Int32(32) + lane  # 0..95
            pair_bar = w_loc + Int32(1)  # named bar.sync 1, 2, 3 (64 threads)
            col_s_off = Uint32(w_grp * Int32(32))  # 0 or 32
            col_p_off = Uint32(w_grp * Int32(16))  # 0 or 16
            col_base = w_grp * Int32(32)  # 0 or 32

            lane_tmem = tmem_base + (Uint32(w_loc * Int32(32)) << Uint32(16))
            lane_o_half_tmem = lane_tmem + Uint32(COL_O) + Uint32(w_grp * Int32(64))

            is_canvas_row = w_loc < Int32(2)
            ic_row = row_id & Int32(15)
            jv_row = (row_id - Int32(64)) & Int32(7)
            row_valid = is_canvas_row | (jv_row < qlen)

            upper_c = anchor + Int32(1)
            if upper_c < Int32(0):
                upper_c = Int32(0)
            upper_v = seq_len - qlen + jv_row + Int32(1)
            if upper_v < Int32(0):
                upper_v = Int32(0)
            my_upper = (
                upper_c if is_canvas_row else (upper_v if row_valid else Int32(0))
            )

            min_v_upper = seq_len - qlen + Int32(1)
            if min_v_upper < Int32(0):
                min_v_upper = Int32(0)
            min_upper = upper_c
            if (qlen > Int32(0)) & (min_v_upper < min_upper):
                min_upper = min_v_upper

            neg_inf = Float32(float("-inf"))
            my_exch = exch_smem + (w_grp * Int32(96) + row_id) * Int32(4)
            other_exch = exch_smem + ((Int32(1) - w_grp) * Int32(96) + row_id) * Int32(
                4
            )

            # 4a. Canvas self-attention softmax (on COL_S1, 16 cols -> w_grp == 0)
            if do_own != Int32(0):
                if w_grp == Int32(0):
                    if lane == Int32(0):
                        mbar_wait(bar_own_s, Int32(0))
                    syncwarp()
                    tc_fence_after()

                    if is_canvas_row:
                        s_own = tmem_ld_x16(lane_tmem + Uint32(COL_S1))
                        is_lead = (
                            (ic_row == Int32(0))
                            if cutlass.const_expr(self.causal_lead)
                            else cutlass.Boolean(False)
                        )
                        s_masked = []
                        for k in cutlass.range_constexpr(16):
                            sv = s_own[k]
                            if cutlass.const_expr(self.causal_lead and k > 0):  # noqa: SIM102
                                if is_lead:
                                    sv = neg_inf
                            s_masked.append(sv)
                        m0 = max_f32(
                            max_f32(s_masked[0], s_masked[1]),
                            max_f32(s_masked[2], s_masked[3]),
                        )
                        m1 = max_f32(
                            max_f32(s_masked[4], s_masked[5]),
                            max_f32(s_masked[6], s_masked[7]),
                        )
                        m2 = max_f32(
                            max_f32(s_masked[8], s_masked[9]),
                            max_f32(s_masked[10], s_masked[11]),
                        )
                        m3 = max_f32(
                            max_f32(s_masked[12], s_masked[13]),
                            max_f32(s_masked[14], s_masked[15]),
                        )
                        rmax = max_f32(max_f32(m0, m1), max_f32(m2, m3))
                        m_i = rmax * scale_log2
                        neg_m = -m_i
                        p_u32 = []
                        ls0 = Float32(0.0)
                        ls1 = Float32(0.0)
                        for k in cutlass.range_constexpr(0, 16, 2):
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
                            p_u32.append(pack_bf16x2(p0, p1))
                        l_i = ls0 + ls1
                        tmem_st_u32_x8(lane_tmem + Uint32(COL_S1), p_u32)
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

            # 4b. Main Split-KV 6-Warp Split-Column Softmax + Lazy O-Rescale loop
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

                # Each warp loads ONLY 32 cols of S (half of 64!)
                s_raw = tmem_ld_x32(s_tmem + col_s_off)

                t_abs = t_start + it
                tile_end = (t_abs + Int32(1)) * Int32(PAGE_SIZE)
                needs_mask = tile_end > min_upper

                s_vals = list(s_raw)
                if needs_mask:
                    valid_cols = my_upper - t_abs * Int32(PAGE_SIZE) - col_base
                    s_vals = [
                        sel_lt_f32(Int32(k), valid_cols, s_raw[k], neg_inf)
                        for k in range(32)
                    ]

                # 8-way parallel tree max over 32 cols
                mx = [s_vals[i] for i in range(8)]
                for g in cutlass.range_constexpr(1, 4):
                    for i in cutlass.range_constexpr(8):
                        mx[i] = max_f32(mx[i], s_vals[g * 8 + i])
                m01 = max_f32(mx[0], mx[1])
                m23 = max_f32(mx[2], mx[3])
                m45 = max_f32(mx[4], mx[5])
                m67 = max_f32(mx[6], mx[7])
                rmax_half = max_f32(max_f32(m01, m23), max_f32(m45, m67))

                # Exchange half-row max across warp pair (w_loc, w_loc + 4).
                # bar_sync_64 also guarantees w_grp==0 finished tmem_ld_x32 on
                # cols 0..31 BEFORE w_grp==1 writes P to cols 16..31!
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

                alpha = exp2_f32(m_i - m_safe) if do_rescale else Float32(1.0)

                # ONLY 32 ex2s per thread (2x SFU throughput!)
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
                        s_vals[k], s_vals[k + 1], scale_log2, scale_log2, neg_m, neg_m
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

                # Skip BOTH bar_o_ready wait and half-O rescale unless outlier!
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
                                mbar_wait(bar_o_ready + prev_sb * Int32(8), prev_phase)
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

            # --------------------------------------------------------------
            # 5. EPILOGUE: Sum l_lo + l_hi across warp pair, normalize
            #    half-O (64 cols/warp!) directly into O_smem (reuses Q_smem!)
            # --------------------------------------------------------------
            o_smem = q_smem
            lse_smem = q_smem + Int32(24576)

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
                ov = tmem_ld_x32(lane_o_half_tmem + Uint32(c_blk * 32))
                for q_i in cutlass.range_constexpr(4):
                    base_j = q_i * 8
                    w0_a, w0_b = mul2_f32(ov[base_j], ov[base_j + 1], inv_l, inv_l)
                    w1_a, w1_b = mul2_f32(ov[base_j + 2], ov[base_j + 3], inv_l, inv_l)
                    w2_a, w2_b = mul2_f32(ov[base_j + 4], ov[base_j + 5], inv_l, inv_l)
                    w3_a, w3_b = mul2_f32(ov[base_j + 6], ov[base_j + 7], inv_l, inv_l)
                    st_shared_u32x4(
                        row_smem + Int32(c_blk * 64 + q_i * 16),
                        pack_bf16x2(w0_a, w0_b),
                        pack_bf16x2(w1_a, w1_b),
                        pack_bf16x2(w2_a, w2_b),
                        pack_bf16x2(w3_a, w3_b),
                    )
            tc_fence_before()

        o_smem = q_smem
        lse_smem = q_smem + Int32(24576)

        cute.arch.sync_threads()
        if warp == Int32(7):
            tc_fence_after()
            tmem_dealloc(tmem_base)

        h_base = kvh * Int32(4)

        if total_active == Int32(1):
            c_idx = tid
            while c_idx < Int32(1536):
                r = c_idx >> Int32(4)
                ch = c_idx & Int32(15)
                w0, w1, w2, w3 = ld_shared_u32x4(
                    o_smem + r * Int32(256) + ch * Int32(16)
                )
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
                c_idx = c_idx + Int32(THREADS)
        else:
            # Contiguous per-split write: po[slot, sp, 0..95, 0..127] (24 KB)
            # and pl[slot, sp, 0..95] (384 B). Zero GPU spin barrier!
            slot_id = b * Int32(2) + kvh
            po_sp_base = po_ptr + (
                Int64(slot_id) * Int64(po_max_splits) + Int64(sp)
            ) * Int64(96 * 256)
            pl_sp_base = pl_ptr + (
                Int64(slot_id) * Int64(po_max_splits) + Int64(sp)
            ) * Int64(96 * 4)

            c_idx = tid
            while c_idx < Int32(1536):
                r = c_idx >> Int32(4)
                valid_r = (r < Int32(64)) | (((r - Int32(64)) & Int32(7)) < qlen)
                if valid_r:
                    w0, w1, w2, w3 = ld_shared_u32x4(o_smem + c_idx * Int32(16))
                    st_global_cg_u32x4(
                        po_sp_base + Int64(c_idx * Int32(16)), w0, w1, w2, w3
                    )
                c_idx = c_idx + Int32(THREADS)

            if tid < Int32(96):
                valid_r = (tid < Int32(64)) | (((tid - Int32(64)) & Int32(7)) < qlen)
                if valid_r:
                    lse_v = ld_shared_f32(lse_smem + tid * Int32(4))
                    st_global_cg_f32(pl_sp_base + Int64(tid * Int32(4)), lse_v)

    @cute.kernel
    def combine_kernel(
        self,
        seq_lens_ptr: Int64,
        anchor_ptr: Int64,
        sstart_ptr: Int64,
        po_ptr: Int64,
        pl_ptr: Int64,
        out_sched_ptr: Int64,
        out_canvas_ptr: Int64,
        stride_ost: Int32,
        stride_osh: Int32,
        stride_oct: Int32,
        stride_och: Int32,
        anchor_elem_bytes: Int32,
        po_max_splits: Int32,
        num_splits: Int32,
    ):
        """PDL-chained 8-way parallel-split L2 reduction (1 CTA per output row)."""
        tid, _, _ = cute.arch.thread_idx()
        kvh, b, r = cute.arch.block_idx()

        # Read static step metadata BEFORE gdc_wait() (overlapped with SplitKV!)
        seq_len = ld_global_nc_i32(seq_lens_ptr + Int64(b) * Int64(4))
        anchor = ld_global_nc_i32(anchor_ptr + Int64(b) * Int64(anchor_elem_bytes))
        sstart = ld_global_nc_i32(sstart_ptr + Int64(b) * Int64(4))
        send = ld_global_nc_i32(sstart_ptr + Int64(b + Int32(1)) * Int64(4))
        qlen = send - sstart

        _, _, _, _, total_active = self._compute_split_schedule(
            seq_len, anchor, qlen, num_splits
        )
        valid_r = (r < Int32(64)) | (((r - Int32(64)) & Int32(7)) < qlen)

        smem = cutlass.memory.SmemAllocator()
        smem_raw = smem.allocate_tensor(
            cutlass.Uint8, cute.make_layout(COMBINE_SMEM), 128
        )
        smem_base = Int32(smem_raw.iterator.toint())

        # STRICT PDL ORDERING: wait for SplitKV before reading po/pl OR allowing
        # downstream kernels to read out_canvas/out_sched!
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        if (total_active > Int32(1)) & valid_r:
            w_smem = smem_base  # 512 B (normalized split weights)
            warp_smem = smem_base + Int32(512)  # 16 B (4-warp reduction)
            red_smem = smem_base + Int32(1024)  # 4,096 B (8 x 128 f32)

            warp = tid >> Int32(5)
            lane = tid & Int32(31)
            hw = tid >> Int32(4)  # 0..7
            lane16 = tid & Int32(15)  # 0..15 (8 BF16 elems = 16 B)

            slot_id = b * Int32(2) + kvh
            po_slot_base = po_ptr + Int64(slot_id) * Int64(po_max_splits) * Int64(
                96 * 256
            )
            pl_slot_base = pl_ptr + Int64(slot_id) * Int64(po_max_splits) * Int64(
                96 * 4
            )

            neg_inf = Float32(float("-inf"))

            # Step 1: 128-thread single-shot LSE max + normalized weights
            lv = neg_inf
            if tid < total_active:
                lv = ld_global_f32(
                    pl_slot_base + Int64(tid) * Int64(96 * 4) + Int64(r * Int32(4))
                )
            wm = max_f32(lv, shfl_bfly_f32(lv, 16))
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

            wv = exp2_f32(lv - m_safe) if tid < total_active else Float32(0.0)
            ws = wv + shfl_bfly_f32(wv, 16)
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
            if tid < total_active:
                st_shared_f32(w_smem + tid * Int32(4), wv * inv_w)
            cute.arch.sync_threads()

            # Step 2: 8-half-warp parallel split accumulation (2x unrolled!)
            a0 = Float32(0.0)
            a1 = Float32(0.0)
            a2 = Float32(0.0)
            a3 = Float32(0.0)
            a4 = Float32(0.0)
            a5 = Float32(0.0)
            a6 = Float32(0.0)
            a7 = Float32(0.0)

            po_rc = po_slot_base + Int64(r * Int32(256) + lane16 * Int32(16))
            po_sp_stride = Int64(96 * 256)

            s_i = hw
            while s_i + Int32(8) < total_active:
                w0 = ld_shared_f32(w_smem + s_i * Int32(4))
                w1 = ld_shared_f32(w_smem + (s_i + Int32(8)) * Int32(4))
                p00, p01, p02, p03 = ld_global_cg_u32x4(
                    po_rc + Int64(s_i) * po_sp_stride
                )
                p10, p11, p12, p13 = ld_global_cg_u32x4(
                    po_rc + Int64(s_i + Int32(8)) * po_sp_stride
                )

                f0, f1 = unpack_bf16x2(p00)
                f2, f3 = unpack_bf16x2(p01)
                f4, f5 = unpack_bf16x2(p02)
                f6, f7 = unpack_bf16x2(p03)
                a0, a1 = fma2_f32(f0, f1, w0, w0, a0, a1)
                a2, a3 = fma2_f32(f2, f3, w0, w0, a2, a3)
                a4, a5 = fma2_f32(f4, f5, w0, w0, a4, a5)
                a6, a7 = fma2_f32(f6, f7, w0, w0, a6, a7)

                f0, f1 = unpack_bf16x2(p10)
                f2, f3 = unpack_bf16x2(p11)
                f4, f5 = unpack_bf16x2(p12)
                f6, f7 = unpack_bf16x2(p13)
                a0, a1 = fma2_f32(f0, f1, w1, w1, a0, a1)
                a2, a3 = fma2_f32(f2, f3, w1, w1, a2, a3)
                a4, a5 = fma2_f32(f4, f5, w1, w1, a4, a5)
                a6, a7 = fma2_f32(f6, f7, w1, w1, a6, a7)
                s_i = s_i + Int32(16)

            if s_i < total_active:
                w0 = ld_shared_f32(w_smem + s_i * Int32(4))
                p00, p01, p02, p03 = ld_global_cg_u32x4(
                    po_rc + Int64(s_i) * po_sp_stride
                )
                f0, f1 = unpack_bf16x2(p00)
                f2, f3 = unpack_bf16x2(p01)
                f4, f5 = unpack_bf16x2(p02)
                f6, f7 = unpack_bf16x2(p03)
                a0, a1 = fma2_f32(f0, f1, w0, w0, a0, a1)
                a2, a3 = fma2_f32(f2, f3, w0, w0, a2, a3)
                a4, a5 = fma2_f32(f4, f5, w0, w0, a4, a5)
                a6, a7 = fma2_f32(f6, f7, w0, w0, a6, a7)

            # Step 3: Reduce 8 half-warps in SMEM -> final BF16 global store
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

                ow0 = pack_bf16x2(a0, a1)
                ow1 = pack_bf16x2(a2, a3)
                ow2 = pack_bf16x2(a4, a5)
                ow3 = pack_bf16x2(a6, a7)

                h_base = kvh * Int32(4)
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


# ---------------------------------------------------------------------------
# Public Configuration, TMA Descriptor Cache, Buffer & Launch Wrappers
# ---------------------------------------------------------------------------


_SHORT_JOINT_MAX_REQS = 4


def cutedsl_short_joint_max_reqs() -> int:
    """Return max decode requests handled by the CuTeDSL short joint attention
    kernel (0 disables)."""
    if (
        _IS_ROCM
        or not current_platform.is_cuda()
        or not current_platform.is_device_capability_family(100)
    ):
        return 0
    return _SHORT_JOINT_MAX_REQS


def _is_sm100_ready(device: torch.device) -> bool:
    if _IS_ROCM or not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major == 10


def _num_splits_for_batch(num_reqs: int, device: torch.device) -> int:
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    max_wave = max(1, sm_count // max(1, num_reqs * HKV))
    target = _SPLITS_BY_B.get(num_reqs, max_wave)
    return max(1, min(MAX_SPLITS, target, max_wave))


def _detect_kv_tma_geometry(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
) -> tuple[int, int, int, int, int, int] | None:
    if (
        key_cache.ndim != 4
        or value_cache.ndim != 4
        or key_cache.dtype != torch.bfloat16
        or value_cache.dtype != torch.bfloat16
        or key_cache.shape != value_cache.shape
    ):
        return None
    num_blocks, page_size, hkv, d = key_cache.shape
    if num_blocks <= 0 or page_size != PAGE_SIZE or hkv != HKV or d != HEAD_DIM:
        return None
    if (key_cache.data_ptr() % 16) != 0 or (value_cache.data_ptr() % 16) != 0:
        return None
    st = key_cache.stride()
    if value_cache.stride() != st:
        return None

    # Layout 0: ZAYA interleaved [num_blocks, Hkv=2, 64, 2*128] -> view (B, 64, 2, 128)
    if st == (2 * 64 * 256, 256, 64 * 256, 1):
        return (num_blocks * HKV * PAGE_SIZE, 128, 256 * 2, 128, 64, 0)
    # Layout 1: LBNHC interleaved [num_blocks, 64, Hkv=2, 2*128]
    if st == (64 * 2 * 256, 2 * 256, 256, 1):
        return (num_blocks * PAGE_SIZE, 384, 512 * 2, 64, 0, 256)
    # Layout 2: NHD separate [num_blocks, 64, Hkv=2, 128]
    if st == (64 * 2 * 128, 2 * 128, 128, 1):
        return (num_blocks * PAGE_SIZE, 256, 256 * 2, 64, 0, 128)
    # Layout 3: HND separate [num_blocks, Hkv=2, 64, 128] -> view (B, 64, 2, 128)
    if st == (2 * 64 * 128, 128, 64 * 128, 1):
        return (num_blocks * HKV * PAGE_SIZE, 128, 128 * 2, 128, 64, 0)
    return None


def _encode_tma_maps_device(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    total_rows: int,
    width_elems: int,
    row_stride_bytes: int,
) -> torch.Tensor:
    lib = _get_libcuda()
    host_buf = (ctypes.c_ubyte * 256)()
    gdim = (ctypes.c_uint64 * 2)(width_elems, total_rows)
    gstr = (ctypes.c_uint64 * 1)(row_stride_bytes)
    bdim = (ctypes.c_uint32 * 2)(64, 64)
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
    geom: tuple[int, int, int, int, int, int],
) -> tuple[torch.Tensor, int, int, int] | None:
    total_rows, width_elems, row_stride_bytes, blk_mul, kvh_r_mul, kvh_c_mul = geom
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
        key_cache, value_cache, total_rows, width_elems, row_stride_bytes
    )
    entry = (dev_buf, blk_mul, kvh_r_mul, kvh_c_mul)
    _TMA_DESC_CACHE[key] = entry
    if len(_TMA_DESC_CACHE) > _TMA_DESC_CACHE_MAX:
        _TMA_DESC_CACHE.popitem(last=False)
    return entry


def compile_cutedsl_short_joint_attn(
    stages: int = 10,
    causal_lead: bool = False,
    enable_pdl: bool = True,
    min_tiles_per_split: int = 1,
    evict_first_kv: bool = False,
    single_split_max_tiles: int = 1,
):
    """Compile and cache the TVM-FFI SM100 CuTeDSL SplitKV + Combine pipeline."""
    key = (
        stages,
        causal_lead,
        enable_pdl,
        min_tiles_per_split,
        evict_first_kv,
        single_split_max_tiles,
    )
    cached = _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached
    kernel = CuteDslShortJointAttnKernel(
        stages=stages,
        causal_lead=causal_lead,
        enable_pdl=enable_pdl,
        min_tiles_per_split=min_tiles_per_split,
        evict_first_kv=evict_first_kv,
        single_split_max_tiles=single_split_max_tiles,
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
        Int32(0),
        Int32(0),
        Int32(0),
        Float32(0.0),
        Int32(1),
        Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi",
    )
    entry = (compiled, kernel)
    _COMPILED_CACHE[key] = entry
    return entry


def ensure_cutedsl_short_joint_buffers(
    device: torch.device,
    max_reqs: int,
    num_q_heads: int = HQ,
    max_packed_rows: int = CANVAS_ROWS + MAX_VERIFY,
    head_dim: int = HEAD_DIM,
    num_splits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Allocate or reuse persistent `(partial_o, partial_lse)` buffers."""
    if num_splits is None:
        num_splits = MAX_SPLITS
    else:
        num_splits = min(MAX_SPLITS, max(1, num_splits))
    buf = _BUFFERS.get(device)
    if buf is None or (
        buf["max_reqs"] < max_reqs
        or buf["num_splits"] < num_splits
        or buf["head_dim"] != head_dim
    ):
        if torch.cuda.is_current_stream_capturing():
            return None
        new_reqs = max(max_reqs, buf["max_reqs"] if buf else 0)
        new_splits = max(num_splits, buf["num_splits"] if buf else 0)
        # Contiguous per-split layout: 24 KB po + 384 B pl per CTA
        po = torch.empty(
            (new_reqs * HKV, new_splits, ROWS_PER_KVH, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        pl = torch.empty(
            (new_reqs * HKV, new_splits, ROWS_PER_KVH),
            dtype=torch.float32,
            device=device,
        )
        buf = _BUFFERS[device] = {
            "max_reqs": new_reqs,
            "num_q_heads": num_q_heads,
            "max_packed_rows": max_packed_rows,
            "num_splits": new_splits,
            "head_dim": head_dim,
            "po": po,
            "pl": pl,
        }
    return buf["po"], buf["pl"]


def cutedsl_short_joint_attn_tensors(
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
    causal_lead: bool = False,
    canvas_rows: int = CANVAS_ROWS,
    max_verify_rows: int = MAX_VERIFY,
    num_reqs: int | None = None,
    stages: int = 10,
    enable_pdl: bool = True,
    min_tiles_per_split: int = 1,
    evict_first_kv: bool = False,
    single_split_max_tiles: int = 1,
    num_splits: int | None = None,
) -> bool:
    """Launch the 2-kernel PDL SM100 CuTeDSL Joint KV + Canvas Attention."""
    device = packed_queries.device
    if canvas_rows != CANVAS_ROWS or max_verify_rows > MAX_VERIFY:
        return False
    if num_reqs is None:
        num_reqs = int(anchor_positions.shape[0])
    if num_reqs == 0:
        return True

    geom = _detect_kv_tma_geometry(key_cache, value_cache)
    if geom is None:
        return False
    tma_entry = _get_tma_kv_maps(key_cache, value_cache, geom)
    if tma_entry is None:
        return False
    tma_dev_buf, blk_row_mul, kvh_row_mul, kvh_col_mul = tma_entry

    compiled, _ = compile_cutedsl_short_joint_attn(
        stages=stages,
        causal_lead=causal_lead,
        enable_pdl=enable_pdl,
        min_tiles_per_split=min_tiles_per_split,
        evict_first_kv=evict_first_kv,
        single_split_max_tiles=single_split_max_tiles,
    )

    if num_splits is None:
        num_splits = _num_splits_for_batch(num_reqs, device)
    else:
        num_splits = min(MAX_SPLITS, max(1, num_splits))
    bufs = ensure_cutedsl_short_joint_buffers(device, num_reqs, num_splits=num_splits)
    if bufs is None:
        return False
    po, pl = bufs
    po_max_splits = int(po.shape[1])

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
        Int32(po_max_splits),
        Float32(scale * _LOG2E),
        Int32(num_reqs),
        Int32(num_splits),
        cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
    )
    return True


def cutedsl_short_joint_attention(
    attention: ZayaAttention,
    packed_queries: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    has_descales: bool = False,
    layer=None,
) -> bool:
    """SM100 CuTeDSL fast path for `_joint_attention` on small BF16 decode batches."""
    canvas: ZayaCanvas = attention.canvas  # type: ignore[assignment]
    max_reqs = cutedsl_short_joint_max_reqs()
    if max_reqs <= 0 or has_descales:
        return False
    if canvas.mixed_plan is not None or canvas.block_table is None:
        return False
    if not (1 <= canvas.num_reqs <= max_reqs):
        return False
    if (
        packed_queries.dtype != torch.bfloat16
        or key_cache.dtype != torch.bfloat16
        or value_cache.dtype != torch.bfloat16
    ):
        return False
    if (
        attention.num_q_heads != HQ
        or attention.num_kv_heads != HKV
        or attention.head_dim != HEAD_DIM
    ):
        return False
    if not _is_sm100_ready(key_cache.device):
        return False
    max_verify_rows = canvas.max_packed_rows - canvas.segment_rows
    if canvas.segment_rows != CANVAS_ROWS or not (1 <= max_verify_rows <= MAX_VERIFY):
        return False
    if layer is not None:
        impl = layer.impl
        if tuple(getattr(impl, "sliding_window", (-1, -1))) != (-1, -1):
            return False
        if getattr(impl, "alibi_slopes", None) is not None:
            return False
        if getattr(impl, "sinks", None) is not None:
            return False
        if getattr(impl, "logits_soft_cap", 0):
            return False
    n = canvas.num_tokens
    return cutedsl_short_joint_attn_tensors(
        packed_queries=packed_queries,
        canvas_k=key[n:],
        canvas_v=value[n:],
        key_cache=key_cache,
        value_cache=value_cache,
        block_table=canvas.block_table,  # type: ignore[arg-type]
        seq_lens=seq_lens,
        anchor_positions=canvas.anchor_positions,  # type: ignore[arg-type]
        packed_canvas_start=canvas.packed_canvas_start,  # type: ignore[arg-type]
        scheduled_query_start_loc=canvas.scheduled_query_start_loc,  # type: ignore[arg-type]
        out_scheduled=output[:n],
        out_canvas=output[n:],
        scale=scale,
        canvas_rows=canvas.segment_rows,
        max_verify_rows=max_verify_rows,
        causal_lead=bool(canvas.leading_token),
        num_reqs=canvas.num_reqs,
    )
