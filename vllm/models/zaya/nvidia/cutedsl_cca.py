# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CuTeDSL (SM100 / Blackwell) fused CCA QKV kernel for ZAYA single-forward decode.

Replaces Triton `_cca_qkv_kernel` on the single-forward decode hot path
(Hq=8, Hkv=2, D=128, partial NeoX RoPE 64/128, 2-tap depthwise + 2-tap grouped
conv, residual, L2 QK-norm with learned K temperature, Delayed-V, and in-place
ring-buffer recurrent state updates).

Key design points:
- Weight-stationary SMEM staging of `grouped_weight[head]` (64 KB, XOR-swizzled)
  via `cp.async.cg.shared.global.L2::256B` issued BEFORE `griddepcontrol_wait()`
  so static weight loads overlap with the predecessor QKV GEMM tail (PDL).
- `griddepcontrol_launch_dependents()` issued right after `griddepcontrol_wait()`
  to hide dependent kernel launch latency.
- `ldmatrix.m8n8.x4.trans` + `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
  with output channels (D=128) on MMA-M and tokens (8 or 24 = 3x8) on MMA-N
  for zero padding waste.
- Zero-SMEM, zero-shuffle in-register NeoX RoPE: each warp owns two 16-channel
  M-tiles separated by 32 channels (`c` and `c+32` live in the same thread's
  registers); warps 2..3 (channels 64..127) skip RoPE completely.
- Depthwise conv deduplication: a 24-row request produces 25 unique depthwise
  vectors (instead of 48) shared across `d_prev` and `d_cur` via `ldmatrix`
  per-row indirection.
- Optional 8-warp tap-split (warps 0..3 compute tap 0, warps 4..7 compute tap 1
  and fuse into `Res_smem`) and chunk8 vs multi-request CTA tiling.
"""

from __future__ import annotations

import functools
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_stream
from cutlass.cutlass_dsl import dsl_user_op

from vllm.cute_utils import _tcgen05

# Fixed ZAYA1.5-8B-Diffusion CCA geometry
NUM_Q = 8
NUM_KV = 2
QK_HEADS = NUM_Q + NUM_KV  # 10
GROUP = NUM_Q // NUM_KV  # 4
HEAD_DIM = 128
ROT_DIM = 64
HALF_ROT = ROT_DIM // 2  # 32
HALF_V = NUM_KV * HEAD_DIM // 2  # 128
QK_DIM = QK_HEADS * HEAD_DIM  # 1280
DELAYED_OFF = QK_DIM + HALF_V  # 1408
SQRT_HEAD_DIM = math.sqrt(float(HEAD_DIM))

# Padded SMEM row strides (bank-conflict-free)
RES_STRIDE_F32 = 132  # 132 * 4 = 528 B (16B aligned, stride % 32 banks = 4)
OUT_STRIDE_BF16 = 136  # 136 * 2 = 272 B (16B aligned, stride % 32 banks = 4)


# ---------------------------------------------------------------------------
# Inline PTX primitives
# ---------------------------------------------------------------------------


def _ptx(
    assembly, constraints, operands=(), result=None, *, effects, loc=None, ip=None
):
    if isinstance(result, tuple) and len(result) == 1:
        return (
            _ptx(
                assembly,
                constraints,
                operands,
                result[0],
                effects=effects,
                loc=loc,
                ip=ip,
            ),
        )
    if result is None:
        ir_type = None
    elif isinstance(result, tuple):
        ir_type = llvm.StructType.get_literal([dt.mlir_type for dt in result])
    else:
        ir_type = result.mlir_type
    val = llvm.inline_asm(
        ir_type,
        [op.ir_value(loc=loc, ip=ip) for op in operands],
        assembly,
        constraints,
        has_side_effects=effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    if result is None:
        return None
    if isinstance(result, tuple):
        return tuple(
            dt(llvm.extractvalue(dt.mlir_type, val, [i], loc=loc, ip=ip))
            for i, dt in enumerate(result)
        )
    return result(val)


def _asm(result=None, *, pure=False):
    def wrap(fn):
        @dsl_user_op
        @functools.wraps(fn)
        def op(*args, loc=None, ip=None, **kwargs):
            code, constraints, operands, *rest = fn(*args, **kwargs)
            res, fx = (*rest, pure)[:2] if rest else (result, pure)
            return _ptx(
                code, constraints, operands, res, effects=not fx, loc=loc, ip=ip
            )

        return op

    return wrap


@_asm()
def cp_async_16(smem_addr: Int32, gmem_addr: Int64):
    return (
        "cp.async.cg.shared.global.L2::256B [$0], [$1], 16;",
        "r,l,~{memory}",
        (Int32(smem_addr), Int64(gmem_addr)),
    )


@_asm()
def cp_async_commit():
    return "cp.async.commit_group;", "~{memory}", ()


@_asm()
def cp_async_wait_all():
    return "cp.async.wait_all;", "~{memory}", ()


@_asm((Uint32, Uint32, Uint32, Uint32))
def ldmatrix_x4_trans(smem_addr: Int32):
    return (
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0,$1,$2,$3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
        (Int32(smem_addr),),
    )


@_asm((Uint32, Uint32, Uint32, Uint32))
def ldmatrix_x4(smem_addr: Int32):
    return (
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0,$1,$2,$3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
        (Int32(smem_addr),),
    )


@_asm((Uint32, Uint32))
def ldmatrix_x2(smem_addr: Int32):
    return (
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {$0,$1}, [$2];",
        "=r,=r,r,~{memory}",
        (Int32(smem_addr),),
    )


@_asm((Float32, Float32, Float32, Float32), pure=True)
def mma_m16n8k16_bf16(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3):
    return (
        (
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{$0,$1,$2,$3},{$4,$5,$6,$7},{$8,$9},{$10,$11,$12,$13};"
        ),
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        (
            Uint32(a0),
            Uint32(a1),
            Uint32(a2),
            Uint32(a3),
            Uint32(b0),
            Uint32(b1),
            Float32(c0),
            Float32(c1),
            Float32(c2),
            Float32(c3),
        ),
    )


@_asm((Uint32, Uint32, Uint32, Uint32))
def ld_global_u32x4(addr: Int64):
    return "ld.global.v4.u32 {$0,$1,$2,$3}, [$4];", "=r,=r,=r,=r,l", (Int64(addr),)


@_asm((Uint32, Uint32, Uint32, Uint32), pure=True)
def ld_global_nc_u32x4(addr: Int64):
    return "ld.global.nc.v4.u32 {$0,$1,$2,$3}, [$4];", "=r,=r,=r,=r,l", (Int64(addr),)


@_asm(Float32, pure=True)
def ld_global_nc_f32(addr: Int64):
    return "ld.global.nc.f32 $0, [$1];", "=f,l", (Int64(addr),)


@_asm(Float32, pure=True)
def ld_global_nc_bf16_as_f32(addr: Int64):
    return (
        "{ .reg .b16 b; ld.global.nc.b16 b, [$1]; cvt.f32.bf16 $0, b; }",
        "=f,l",
        (Int64(addr),),
    )


@_asm(Int32)
def ld_global_i32(addr: Int64):
    return "ld.global.s32 $0, [$1];", "=r,l", (Int64(addr),)


@_asm(Int64)
def ld_global_i64(addr: Int64):
    return "ld.global.s64 $0, [$1];", "=l,l", (Int64(addr),)


@_asm()
def st_global_u32x4(addr: Int64, w0, w1, w2, w3):
    return (
        "st.global.v4.u32 [$0], {$1,$2,$3,$4};",
        "l,r,r,r,r,~{memory}",
        (Int64(addr), Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3)),
    )


@_asm()
def st_global_u32x2(addr: Int64, w0, w1):
    return (
        "st.global.v2.u32 [$0], {$1,$2};",
        "l,r,r,~{memory}",
        (Int64(addr), Uint32(w0), Uint32(w1)),
    )


@_asm((Uint32, Uint32, Uint32, Uint32))
def ld_shared_u32x4(addr: Int32):
    return (
        "ld.shared.v4.u32 {$0,$1,$2,$3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
        (Int32(addr),),
    )


@_asm()
def st_shared_u32x4(addr: Int32, w0, w1, w2, w3):
    return (
        "st.shared.v4.u32 [$0], {$1,$2,$3,$4};",
        "r,r,r,r,r,~{memory}",
        (Int32(addr), Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3)),
    )


@_asm()
def st_shared_f32x4(addr: Int32, v0, v1, v2, v3):
    return (
        "st.shared.v4.f32 [$0], {$1,$2,$3,$4};",
        "r,f,f,f,f,~{memory}",
        (Int32(addr), Float32(v0), Float32(v1), Float32(v2), Float32(v3)),
    )


@_asm(Float32)
def ld_shared_f32(addr: Int32):
    return "ld.shared.f32 $0, [$1];", "=f,r,~{memory}", (Int32(addr),)


@_asm()
def st_shared_f32(addr: Int32, val: Float32):
    return "st.shared.f32 [$0], $1;", "r,f,~{memory}", (Int32(addr), Float32(val))


@_asm(Int64)
def ld_shared_i64(addr: Int32):
    return "ld.shared.s64 $0, [$1];", "=l,r,~{memory}", (Int32(addr),)


@_asm()
def st_shared_i64(addr: Int32, val: Int64):
    return "st.shared.s64 [$0], $1;", "r,l,~{memory}", (Int32(addr), Int64(val))


@_asm()
def st_shared_bf16(addr: Int32, val: Float32):
    return (
        "{ .reg .b16 b; cvt.rn.bf16.f32 b, $1; st.shared.b16 [$0], b; }",
        "r,f,~{memory}",
        (Int32(addr), Float32(val)),
    )


@_asm((Float32, Float32), pure=True)
def unpack_bf16x2(word: Uint32):
    return "shl.b32 $0, $2, 16; and.b32 $1, $2, 0xffff0000;", "=f,=f,r", (Uint32(word),)


@_asm(Uint32, pure=True)
def pack_bf16x2(lo: Float32, hi: Float32):
    return "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", (Float32(lo), Float32(hi))


@_asm(Uint32, pure=True)
def pack_fp8x4(v0: Float32, v1: Float32, v2: Float32, v3: Float32):
    return (
        (
            "{ .reg .b16 lo, hi; "
            "cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1; "
            "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3; "
            "mov.b32 $0, {lo, hi}; }"
        ),
        "=r,f,f,f,f",
        (Float32(v0), Float32(v1), Float32(v2), Float32(v3)),
    )


@_asm(Float32, pure=True)
def fma_f32(a: Float32, b: Float32, c: Float32):
    return (
        "fma.rn.f32 $0, $1, $2, $3;",
        "=f,f,f,f",
        (Float32(a), Float32(b), Float32(c)),
    )


@_asm(Float32, pure=True)
def sqrt_rn_f32(val: Float32):
    return "sqrt.rn.f32 $0, $1;", "=f,f", (Float32(val),)


@_asm(Float32, pure=True)
def div_rn_f32(a: Float32, b: Float32):
    return "div.rn.f32 $0, $1, $2;", "=f,f,f", (Float32(a), Float32(b))


@_asm()
def bar_sync(bar_id: int, count: int):
    return f"bar.sync {bar_id}, {count};", "~{memory}", ()


@_asm()
def cp_async_wait_1():
    return "cp.async.wait_group 1;", "~{memory}", ()


@_asm(Float32)
def ld_shared_f32_nc(addr: Int32):
    return "ld.shared.f32 $0, [$1];", "=f,r", (Int32(addr),)


@_asm(Float32)
def ld_shared_bf16_as_f32_nc(addr: Int32):
    return (
        "{ .reg .b16 b; ld.shared.b16 b, [$1]; cvt.f32.bf16 $0, b; }",
        "=f,r",
        (Int32(addr),),
    )


@_asm((Uint32, Uint32, Uint32, Uint32))
def ld_shared_u32x4_nc(addr: Int32):
    return "ld.shared.v4.u32 {$0,$1,$2,$3}, [$4];", "=r,=r,=r,=r,r", (Int32(addr),)


@_asm((Float32, Float32, Float32, Float32))
def ld_shared_f32x4_nc(addr: Int32):
    return "ld.shared.v4.f32 {$0,$1,$2,$3}, [$4];", "=f,=f,=f,=f,r", (Int32(addr),)


@_asm(Int32)
def ld_shared_i32(addr: Int32):
    return "ld.shared.s32 $0, [$1];", "=r,r,~{memory}", (Int32(addr),)


@_asm()
def st_shared_u32(addr: Int32, val: Uint32):
    return "st.shared.u32 [$0], $1;", "r,r,~{memory}", (Int32(addr), Uint32(val))


@_asm(Float32, pure=True)
def max_f32(a: Float32, b: Float32):
    return "max.f32 $0, $1, $2;", "=f,f,f", (Float32(a), Float32(b))


@_asm(Float32, pure=True)
def shfl_idx_f32(val: Float32, src_lane: Int32):
    return (
        "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
        "=f,f,r",
        (Float32(val), Int32(src_lane)),
    )


@_asm()
def tmem_alloc_64(smem_taddr: Int32):
    return (
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$0], 64;",
        "r,~{memory}",
        (Int32(smem_taddr),),
    )


@_asm()
def tmem_dealloc_64(taddr_val: Int32):
    return (
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 $0, 64;",
        "r,~{memory}",
        (Int32(taddr_val),),
    )


def _make_sdesc_k_sw128(
    smem_addr: Int32, lbo_16b: int = 1, sbo_16b: int = 64
) -> Uint64:
    base = Uint64(Uint32(smem_addr) >> Uint32(4)) & Uint64(0x3FFF)
    return (
        base
        | (Uint64(lbo_16b) << Uint64(16))
        | (Uint64(sbo_16b) << Uint64(32))
        | (Uint64(1) << Uint64(46))
        | (Uint64(2) << Uint64(61))
    )


def _make_sdesc_mn_sw128(
    smem_addr: Int32, lbo_16b: int = 512, sbo_16b: int = 64
) -> Uint64:
    base = Uint64(Uint32(smem_addr) >> Uint32(4)) & Uint64(0x3FFF)
    return (
        base
        | (Uint64(lbo_16b) << Uint64(16))
        | (Uint64(sbo_16b) << Uint64(32))
        | (Uint64(1) << Uint64(46))
        | (Uint64(2) << Uint64(61))
    )


def _perm_chunk(c):
    if isinstance(c, int):
        return (c & 9) | ((c & 2) << 1) | ((c & 4) >> 1) if c < 8 else c
    p = (c & Int32(9)) | ((c & Int32(2)) << Int32(1)) | ((c & Int32(4)) >> Int32(1))
    mask = Int32(0) - ((c >> Int32(3)) & Int32(1))
    return (c & mask) | (p & (mask ^ Int32(-1)))


@functools.cache
def _get_device_sm_info(device_index: int) -> tuple[int, int]:
    props = torch.cuda.get_device_properties(device_index)
    return (props.major, props.multi_processor_count)


def _is_sm100(device_index: int | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    idx = (
        torch.accelerator.current_device_index()
        if device_index is None
        else device_index
    )
    major, _ = _get_device_sm_info(idx)
    return major == 10


def _get_sm_count(device_index: int | None = None) -> int:
    idx = (
        torch.accelerator.current_device_index()
        if device_index is None
        else device_index
    )
    _, sm_count = _get_device_sm_info(idx)
    return sm_count


def _select_tcgen05_grid(total_tiles: int, num_sms: int = 148) -> tuple[int, int]:
    """Select `(q_cph, k_cph)` fitting 1 CTA/SM wave (`8*q + 2*k <= num_sms`).

    Balances Q (1 K-head residual read) vs K (4 Q-head residual reads + fused V).
    """
    best_key = (10**9, 10**9)
    best_pair = (13, 22)
    max_q = min(total_tiles, (num_sms - 2) // NUM_Q)
    for q in range(1, max_q + 1):
        k = min(total_tiles, (num_sms - NUM_Q * q) // NUM_KV)
        if k < 1:
            continue
        q_iters = (total_tiles + q - 1) // q
        k_iters = (total_tiles + k - 1) // k
        # Measured per-tile cost ratio on B200: Q ~2.0 us, K ~3.1 us
        key = (max(q_iters * 20, k_iters * 31), q_iters + k_iters)
        if key < best_key:
            best_key = key
            best_pair = (q, k)
    return best_pair


# ---------------------------------------------------------------------------
# CuTeDSL Kernel
# ---------------------------------------------------------------------------


class ZayaCcaKernel:
    """Fused single-forward decode CCA QKV kernel for ZAYA1.5-8B-Diffusion on SM100.

    Supports two CTA tiling modes:
    - `chunk8`: 8 rows per CTA (`grid = (3 * B, 11)`).
      Chunk 0 = verify `0..7`, Chunk 1 = canvas `0..7`, Chunk 2 = canvas `8..15`.
      Requires `STATE_W > DECODE_ROWS` when `commit=True` (guaranteed for ZAYA
      where `STATE_W = 2 + num_spec = 9` and `DECODE_ROWS = 8`).
    - `req`: `reqs_per_cta` full 24-row requests per CTA
      (`grid = (cdiv(B, reqs_per_cta), 11)`). Loads `grouped_weight[head]` once
      into SMEM and reuses it across all `reqs_per_cta` requests.
    """

    def __init__(
        self,
        *,
        tile_mode: str = "req",
        reqs_per_cta: int = 1,
        tap_split: bool = True,
        decode_rows: int = 8,
        canvas_rows: int = 16,
        state_w: int = 9,
        pack_q: bool = False,
        fp8_q: bool = False,
        kv_cache: bool = False,
        fp8_kv: bool = False,
        cache_block_size: int = 16,
        commit: bool = True,
        enable_pdl: bool = True,
        cos_sin_bf16: bool = False,
        wd_fp32: bool = False,
        k_temp_fp32: bool = False,
    ):
        assert tile_mode in ("chunk8", "req")
        assert decode_rows == 8 and canvas_rows == 16, (
            "Single-forward decode kernel expects decode_rows=8, canvas_rows=16"
        )
        if tile_mode == "chunk8" and commit:
            assert state_w > decode_rows, "chunk8 commit requires state_w > decode_rows"
        self.tile_mode = tile_mode
        self.reqs_per_cta = 1 if tile_mode == "chunk8" else reqs_per_cta
        self.tap_split = tap_split
        self.num_warps = 8 if tap_split else 4
        self.threads = self.num_warps * 32
        self.decode_rows = decode_rows
        self.req_rows = decode_rows + canvas_rows  # 24
        self.tile_rows = 8 if tile_mode == "chunk8" else self.req_rows
        self.n_tiles = self.tile_rows // 8  # 1 or 3
        self.state_w = state_w
        self.delayed_w = state_w - 1
        self.pack_q = pack_q
        self.fp8_q = fp8_q
        self.kv_cache = kv_cache
        self.fp8_kv = fp8_kv
        self.cache_block_size = cache_block_size
        self.commit = commit
        self.enable_pdl = enable_pdl
        self.cos_sin_bf16 = cos_sin_bf16
        self.wd_fp32 = wd_fp32
        self.k_temp_fp32 = k_temp_fp32

        # Shared memory byte layout (all 16B aligned):
        # 1. W_smem: [256, 128] bf16 = 65536 B (XOR-swizzled)
        self.off_w = 0
        self.bytes_w = 2 * HEAD_DIM * HEAD_DIM * 2  # 65536
        # 2. D_smem: [d_rows, 128] bf16 (XOR-swizzled)
        #    chunk8: 9 rows (2304 B); req: 25 rows (6400 B)
        self.d_rows = 9 if tile_mode == "chunk8" else 25
        self.off_d = self.off_w + self.bytes_w
        self.bytes_d = self.d_rows * HEAD_DIM * 2
        # 3. Res_smem: [tile_rows, RES_STRIDE_F32] f32
        #    chunk8: 8 * 528 = 4224 B; req: 24 * 528 = 12672 B
        self.off_res = self.off_d + self.bytes_d
        self.bytes_res = self.tile_rows * RES_STRIDE_F32 * 4
        # 4. X0_smem: [x0_rows, 128] bf16 (linear, 16B aligned)
        #    chunk8: 10 rows (2560 B); req: 26 rows (6656 B)
        #    Out_smem ([tile_rows, OUT_STRIDE_BF16] bf16: 2176 B or 6528 B)
        #    aliases X0_smem once D_smem & Res_smem are computed!
        self.x0_rows = 10 if tile_mode == "chunk8" else 26
        self.off_x0 = self.off_res + self.bytes_res
        self.bytes_x0 = max(
            self.x0_rows * HEAD_DIM * 2,
            self.tile_rows * OUT_STRIDE_BF16 * 2,
        )
        self.off_out = self.off_x0
        # 5. Norm_smem: [tile_rows, 4] f32 (128 B or 384 B)
        self.off_norm = self.off_x0 + self.bytes_x0
        self.bytes_norm = self.tile_rows * 4 * 4
        # 6. Pos_smem: [tile_rows] i64 (64 B or 192 B)
        self.off_pos = self.off_norm + self.bytes_norm
        self.bytes_pos = self.tile_rows * 8
        # 7. Qrow_smem: [tile_rows] i64 (only if pack_q)
        self.off_qrow = self.off_pos + self.bytes_pos
        self.bytes_qrow = self.tile_rows * 8 if pack_q else 0
        # 8. Slot_smem: [tile_rows] i64 (only if kv_cache)
        self.off_slot = self.off_qrow + self.bytes_qrow
        self.bytes_slot = self.tile_rows * 8 if kv_cache else 0

        total = self.off_slot + self.bytes_slot
        self.smem_bytes = (total + 255) & ~255

    @cute.jit
    def __call__(
        self,
        proj_ptr: Int64,
        out_ptr: Int64,
        q_out_ptr: Int64,
        q_rows_ptr: Int64,
        q_scale_ptr: Int64,
        positions_ptr: Int64,
        cos_sin_ptr: Int64,
        wd_ptr: Int64,
        bd_ptr: Int64,
        wg_ptr: Int64,
        bg_ptr: Int64,
        temp_ptr: Int64,
        conv_state_ptr: Int64,
        delayed_state_ptr: Int64,
        slot_d_ptr: Int64,
        key_cache_ptr: Int64,
        value_cache_ptr: Int64,
        k_scale_ptr: Int64,
        v_scale_ptr: Int64,
        slot_mapping_ptr: Int64,
        stride_proj: Int32,
        stride_out: Int32,
        stride_q_out: Int32,
        stride_cos_sin: Int32,
        stride_conv_state: Int32,
        stride_delayed_state: Int32,
        stride_slot_d: Int32,
        stride_cache_block: Int32,
        stride_cache_pos: Int32,
        stride_cache_head: Int32,
        num_decodes: Int32,
        canvas_start: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            proj_ptr,
            out_ptr,
            q_out_ptr,
            q_rows_ptr,
            q_scale_ptr,
            positions_ptr,
            cos_sin_ptr,
            wd_ptr,
            bd_ptr,
            wg_ptr,
            bg_ptr,
            temp_ptr,
            conv_state_ptr,
            delayed_state_ptr,
            slot_d_ptr,
            key_cache_ptr,
            value_cache_ptr,
            k_scale_ptr,
            v_scale_ptr,
            slot_mapping_ptr,
            stride_proj,
            stride_out,
            stride_q_out,
            stride_cos_sin,
            stride_conv_state,
            stride_delayed_state,
            stride_slot_d,
            stride_cache_block,
            stride_cache_pos,
            stride_cache_head,
            num_decodes,
            canvas_start,
        ).launch(
            grid=(grid_x, QK_HEADS + 1, 1),
            block=(self.threads, 1, 1),
            smem=self.smem_bytes,
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.jit
    def _load_static_f32(
        self, ptr: Int64, idx: Int32, is_fp32: cutlass.Constexpr[bool]
    ) -> Float32:
        if cutlass.const_expr(is_fp32):
            return ld_global_nc_f32(ptr + Int64(idx) * Int64(4))
        return ld_global_nc_bf16_as_f32(ptr + Int64(idx) * Int64(2))

    @cute.jit
    def _load_cos_sin(
        self, cos_sin_ptr: Int64, pos: Int64, stride_cs: Int32, col: Int32
    ):
        if cutlass.const_expr(self.cos_sin_bf16):
            off = (pos * Int64(stride_cs) + Int64(col)) * Int64(2)
            c = ld_global_nc_bf16_as_f32(cos_sin_ptr + off)
            s = ld_global_nc_bf16_as_f32(cos_sin_ptr + off + Int64(HALF_ROT * 2))
            return c, s
        off = (pos * Int64(stride_cs) + Int64(col)) * Int64(4)
        c = ld_global_nc_f32(cos_sin_ptr + off)
        s = ld_global_nc_f32(cos_sin_ptr + off + Int64(HALF_ROT * 4))
        return c, s

    @cute.jit
    def _store_kv_cache_8(
        self,
        cache_ptr: Int64,
        inv_scale: Float32,
        cache_slot: Int64,
        kv_head: Int32,
        col_chunk: Int32,
        w0: Uint32,
        w1: Uint32,
        w2: Uint32,
        w3: Uint32,
        stride_block: Int32,
        stride_pos: Int32,
        stride_head: Int32,
    ):
        if cache_slot >= Int64(0):
            blk = cache_slot // Int64(self.cache_block_size)
            off_in_blk = cache_slot % Int64(self.cache_block_size)
            elem_off = (
                blk * Int64(stride_block)
                + off_in_blk * Int64(stride_pos)
                + Int64(kv_head) * Int64(stride_head)
                + Int64(col_chunk * 8)
            )
            if cutlass.const_expr(self.fp8_kv):
                f0, f1 = unpack_bf16x2(w0)
                f2, f3 = unpack_bf16x2(w1)
                f4, f5 = unpack_bf16x2(w2)
                f6, f7 = unpack_bf16x2(w3)
                p0 = pack_fp8x4(
                    f0 * inv_scale, f1 * inv_scale, f2 * inv_scale, f3 * inv_scale
                )
                p1 = pack_fp8x4(
                    f4 * inv_scale, f5 * inv_scale, f6 * inv_scale, f7 * inv_scale
                )
                st_global_u32x2(cache_ptr + elem_off, p0, p1)
            else:
                st_global_u32x4(cache_ptr + elem_off * Int64(2), w0, w1, w2, w3)

    @cute.kernel
    def kernel(
        self,
        proj_ptr: Int64,
        out_ptr: Int64,
        q_out_ptr: Int64,
        q_rows_ptr: Int64,
        q_scale_ptr: Int64,
        positions_ptr: Int64,
        cos_sin_ptr: Int64,
        wd_ptr: Int64,
        bd_ptr: Int64,
        wg_ptr: Int64,
        bg_ptr: Int64,
        temp_ptr: Int64,
        conv_state_ptr: Int64,
        delayed_state_ptr: Int64,
        slot_d_ptr: Int64,
        key_cache_ptr: Int64,
        value_cache_ptr: Int64,
        k_scale_ptr: Int64,
        v_scale_ptr: Int64,
        slot_mapping_ptr: Int64,
        stride_proj: Int32,
        stride_out: Int32,
        stride_q_out: Int32,
        stride_cos_sin: Int32,
        stride_conv_state: Int32,
        stride_delayed_state: Int32,
        stride_slot_d: Int32,
        stride_cache_block: Int32,
        stride_cache_pos: Int32,
        stride_cache_head: Int32,
        num_decodes: Int32,
        canvas_start: Int32,
    ) -> None:
        cta_x, head, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        g = lane >> 2  # 0..7
        q = lane & 3  # 0..3

        smem = cutlass.memory.SmemAllocator()
        smem_base = Int32(smem.allocate_array(Uint32, self.smem_bytes // 4).toint())

        # =====================================================================
        # VALUE HEAD PATH (head == QK_HEADS == 10) vs Q / K HEAD PATH (0..9)
        # =====================================================================
        if head == Int32(QK_HEADS):
            self._run_v_head(
                cta_x,
                tid,
                proj_ptr,
                out_ptr,
                positions_ptr,
                delayed_state_ptr,
                slot_d_ptr,
                value_cache_ptr,
                v_scale_ptr,
                slot_mapping_ptr,
                stride_proj,
                stride_out,
                stride_delayed_state,
                stride_slot_d,
                stride_cache_block,
                stride_cache_pos,
                stride_cache_head,
                num_decodes,
                canvas_start,
            )
        else:
            self._run_qk_head(
                cta_x,
                head,
                tid,
                warp,
                lane,
                g,
                q,
                smem_base,
                proj_ptr,
                out_ptr,
                q_out_ptr,
                q_rows_ptr,
                q_scale_ptr,
                positions_ptr,
                cos_sin_ptr,
                wd_ptr,
                bd_ptr,
                wg_ptr,
                bg_ptr,
                temp_ptr,
                conv_state_ptr,
                slot_d_ptr,
                key_cache_ptr,
                k_scale_ptr,
                slot_mapping_ptr,
                stride_proj,
                stride_out,
                stride_q_out,
                stride_cos_sin,
                stride_conv_state,
                stride_slot_d,
                stride_cache_block,
                stride_cache_pos,
                stride_cache_head,
                num_decodes,
                canvas_start,
            )

    @cute.jit
    def _run_v_head(
        self,
        cta_x: Int32,
        tid: Int32,
        proj_ptr: Int64,
        out_ptr: Int64,
        positions_ptr: Int64,
        delayed_state_ptr: Int64,
        slot_d_ptr: Int64,
        value_cache_ptr: Int64,
        v_scale_ptr: Int64,
        slot_mapping_ptr: Int64,
        stride_proj: Int32,
        stride_out: Int32,
        stride_delayed_state: Int32,
        stride_slot_d: Int32,
        stride_cache_block: Int32,
        stride_cache_pos: Int32,
        stride_cache_head: Int32,
        num_decodes: Int32,
        canvas_start: Int32,
    ) -> None:
        if cutlass.const_expr(True):
            if cutlass.const_expr(self.enable_pdl):
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()

            v_inv_scale = Float32(1.0)
            if cutlass.const_expr(self.kv_cache and self.fp8_kv):
                v_inv_scale = div_rn_f32(Float32(1.0), ld_global_nc_f32(v_scale_ptr))

            col_chunk = tid & 15  # 0..15 (8 bf16 per chunk = 128 elems total)
            row_w = tid >> 4  # 0..7 (4 warps) or 0..15 (8 warps)
            n_rw: cutlass.Constexpr = self.threads // 16

            if cutlass.const_expr(self.tile_mode == "chunk8"):
                req = cta_x // Int32(3)
                chunk_id = cta_x % Int32(3)
                if req < num_decodes:
                    start = req * Int32(8)
                    slot = ld_global_i32(
                        slot_d_ptr + Int64(req) * Int64(stride_slot_d) * Int64(4)
                    )
                    slot64 = Int64(slot if slot > Int32(0) else Int32(0))
                    start_pos = Int32(
                        ld_global_i64(positions_ptr + Int64(start) * Int64(8))
                    )
                    if chunk_id == Int32(0):
                        # Verify rows 0..7: read delayed_state BEFORE writing it!
                        v_saved_ring = (start_pos + Int32(self.state_w - 2)) % Int32(
                            self.delayed_w
                        )
                        if row_w < Int32(8):
                            t = start + row_w
                            row_in = proj_ptr + Int64(t) * Int64(stride_proj) * Int64(2)
                            vc0, vc1, vc2, vc3 = ld_global_u32x4(
                                row_in + Int64((QK_DIM + col_chunk * 8) * 2)
                            )
                            vd0, vd1, vd2, vd3 = ld_global_u32x4(
                                row_in + Int64((DELAYED_OFF + col_chunk * 8) * 2)
                            )
                            vp_addr = Int64(0)
                            if row_w == Int32(0):
                                vp_addr = delayed_state_ptr + (
                                    slot64 * Int64(stride_delayed_state)
                                    + Int64(v_saved_ring * HALF_V + col_chunk * 8)
                                ) * Int64(2)
                            else:
                                vp_addr = proj_ptr + (
                                    Int64(t - Int32(1)) * Int64(stride_proj)
                                    + Int64(DELAYED_OFF + col_chunk * 8)
                                ) * Int64(2)
                            vp0, vp1, vp2, vp3 = ld_global_u32x4(vp_addr)
                            row_out = out_ptr + Int64(t) * Int64(stride_out) * Int64(2)
                            st_global_u32x4(
                                row_out + Int64((QK_DIM + col_chunk * 8) * 2),
                                vc0,
                                vc1,
                                vc2,
                                vc3,
                            )
                            st_global_u32x4(
                                row_out + Int64((DELAYED_OFF + col_chunk * 8) * 2),
                                vp0,
                                vp1,
                                vp2,
                                vp3,
                            )
                            if cutlass.const_expr(self.kv_cache):
                                cslot = ld_global_i64(
                                    slot_mapping_ptr + Int64(t) * Int64(8)
                                )
                                self._store_kv_cache_8(
                                    value_cache_ptr,
                                    v_inv_scale,
                                    cslot,
                                    Int32(0),
                                    col_chunk,
                                    vc0,
                                    vc1,
                                    vc2,
                                    vc3,
                                    stride_cache_block,
                                    stride_cache_pos,
                                    stride_cache_head,
                                )
                                self._store_kv_cache_8(
                                    value_cache_ptr,
                                    v_inv_scale,
                                    cslot,
                                    Int32(1),
                                    col_chunk,
                                    vp0,
                                    vp1,
                                    vp2,
                                    vp3,
                                    stride_cache_block,
                                    stride_cache_pos,
                                    stride_cache_head,
                                )
                        # Ensure row 0 finished reading delayed_state before row 7
                        # overwrites it
                        cute.arch.sync_threads()
                        if cutlass.const_expr(self.commit):  # noqa: SIM102
                            if slot >= Int32(0) and row_w < Int32(8):
                                t = start + row_w
                                row_in = proj_ptr + Int64(t) * Int64(
                                    stride_proj
                                ) * Int64(2)
                                vd0, vd1, vd2, vd3 = ld_global_u32x4(
                                    row_in + Int64((DELAYED_OFF + col_chunk * 8) * 2)
                                )
                                w_ring = (start_pos + row_w) % Int32(self.delayed_w)
                                dst_del = delayed_state_ptr + (
                                    slot64 * Int64(stride_delayed_state)
                                    + Int64(w_ring * HALF_V + col_chunk * 8)
                                ) * Int64(2)
                                st_global_u32x4(dst_del, vd0, vd1, vd2, vd3)
                    else:
                        # Canvas chunk 1 (c=0..7) or chunk 2 (c=8..15)
                        c_base = (chunk_id - Int32(1)) * Int32(8)
                        if row_w < Int32(8):
                            c = c_base + row_w
                            t = canvas_start + req * Int32(16) + c
                            row_in = proj_ptr + Int64(t) * Int64(stride_proj) * Int64(2)
                            vc0, vc1, vc2, vc3 = ld_global_u32x4(
                                row_in + Int64((QK_DIM + col_chunk * 8) * 2)
                            )
                            src1 = start if c == Int32(0) else (t - Int32(1))
                            vp_addr = proj_ptr + (
                                Int64(src1) * Int64(stride_proj)
                                + Int64(DELAYED_OFF + col_chunk * 8)
                            ) * Int64(2)
                            vp0, vp1, vp2, vp3 = ld_global_u32x4(vp_addr)
                            row_out = out_ptr + Int64(t) * Int64(stride_out) * Int64(2)
                            st_global_u32x4(
                                row_out + Int64((QK_DIM + col_chunk * 8) * 2),
                                vc0,
                                vc1,
                                vc2,
                                vc3,
                            )
                            st_global_u32x4(
                                row_out + Int64((DELAYED_OFF + col_chunk * 8) * 2),
                                vp0,
                                vp1,
                                vp2,
                                vp3,
                            )
            else:
                # tile_mode == "req": loop over reqs_per_cta requests
                for ri in cutlass.range_constexpr(self.reqs_per_cta):
                    req = cta_x * Int32(self.reqs_per_cta) + Int32(ri)
                    if req < num_decodes:
                        start = req * Int32(8)
                        c_req_base = canvas_start + req * Int32(16)
                        slot = ld_global_i32(
                            slot_d_ptr + Int64(req) * Int64(stride_slot_d) * Int64(4)
                        )
                        slot64 = Int64(slot if slot > Int32(0) else Int32(0))
                        start_pos = Int32(
                            ld_global_i64(positions_ptr + Int64(start) * Int64(8))
                        )
                        v_saved_ring = (start_pos + Int32(self.state_w - 2)) % Int32(
                            self.delayed_w
                        )
                        # Process all 24 rows (0..7 verify, 8..23 canvas)
                        for r_step in cutlass.range_constexpr(
                            (self.req_rows + n_rw - 1) // n_rw
                        ):
                            t_loc = r_step * n_rw + row_w
                            if t_loc < Int32(self.req_rows):
                                is_v = t_loc < Int32(8)
                                t = (
                                    (start + t_loc)
                                    if is_v
                                    else (c_req_base + (t_loc - Int32(8)))
                                )
                                row_in = proj_ptr + Int64(t) * Int64(
                                    stride_proj
                                ) * Int64(2)
                                vc0, vc1, vc2, vc3 = ld_global_u32x4(
                                    row_in + Int64((QK_DIM + col_chunk * 8) * 2)
                                )
                                vp_addr = Int64(0)
                                if t_loc == Int32(0):
                                    vp_addr = delayed_state_ptr + (
                                        slot64 * Int64(stride_delayed_state)
                                        + Int64(v_saved_ring * HALF_V + col_chunk * 8)
                                    ) * Int64(2)
                                else:
                                    src1 = (
                                        start if t_loc == Int32(8) else (t - Int32(1))
                                    )
                                    vp_addr = proj_ptr + (
                                        Int64(src1) * Int64(stride_proj)
                                        + Int64(DELAYED_OFF + col_chunk * 8)
                                    ) * Int64(2)
                                vp0, vp1, vp2, vp3 = ld_global_u32x4(vp_addr)
                                row_out = out_ptr + Int64(t) * Int64(
                                    stride_out
                                ) * Int64(2)
                                st_global_u32x4(
                                    row_out + Int64((QK_DIM + col_chunk * 8) * 2),
                                    vc0,
                                    vc1,
                                    vc2,
                                    vc3,
                                )
                                st_global_u32x4(
                                    row_out + Int64((DELAYED_OFF + col_chunk * 8) * 2),
                                    vp0,
                                    vp1,
                                    vp2,
                                    vp3,
                                )
                                if cutlass.const_expr(self.kv_cache):  # noqa: SIM102
                                    if is_v:
                                        cslot = ld_global_i64(
                                            slot_mapping_ptr + Int64(t) * Int64(8)
                                        )
                                        self._store_kv_cache_8(
                                            value_cache_ptr,
                                            v_inv_scale,
                                            cslot,
                                            Int32(0),
                                            col_chunk,
                                            vc0,
                                            vc1,
                                            vc2,
                                            vc3,
                                            stride_cache_block,
                                            stride_cache_pos,
                                            stride_cache_head,
                                        )
                                        self._store_kv_cache_8(
                                            value_cache_ptr,
                                            v_inv_scale,
                                            cslot,
                                            Int32(1),
                                            col_chunk,
                                            vp0,
                                            vp1,
                                            vp2,
                                            vp3,
                                            stride_cache_block,
                                            stride_cache_pos,
                                            stride_cache_head,
                                        )
                        cute.arch.sync_threads()
                        if cutlass.const_expr(self.commit):  # noqa: SIM102
                            if slot >= Int32(0) and row_w < Int32(8):
                                t = start + row_w
                                row_in = proj_ptr + Int64(t) * Int64(
                                    stride_proj
                                ) * Int64(2)
                                vd0, vd1, vd2, vd3 = ld_global_u32x4(
                                    row_in + Int64((DELAYED_OFF + col_chunk * 8) * 2)
                                )
                                w_ring = (start_pos + row_w) % Int32(self.delayed_w)
                                dst_del = delayed_state_ptr + (
                                    slot64 * Int64(stride_delayed_state)
                                    + Int64(w_ring * HALF_V + col_chunk * 8)
                                ) * Int64(2)
                                st_global_u32x4(dst_del, vd0, vd1, vd2, vd3)

    @cute.jit
    def _run_qk_head(
        self,
        cta_x: Int32,
        head: Int32,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        g: Int32,
        q: Int32,
        smem_base: Int32,
        proj_ptr: Int64,
        out_ptr: Int64,
        q_out_ptr: Int64,
        q_rows_ptr: Int64,
        q_scale_ptr: Int64,
        positions_ptr: Int64,
        cos_sin_ptr: Int64,
        wd_ptr: Int64,
        bd_ptr: Int64,
        wg_ptr: Int64,
        bg_ptr: Int64,
        temp_ptr: Int64,
        conv_state_ptr: Int64,
        slot_d_ptr: Int64,
        key_cache_ptr: Int64,
        k_scale_ptr: Int64,
        slot_mapping_ptr: Int64,
        stride_proj: Int32,
        stride_out: Int32,
        stride_q_out: Int32,
        stride_cos_sin: Int32,
        stride_conv_state: Int32,
        stride_slot_d: Int32,
        stride_cache_block: Int32,
        stride_cache_pos: Int32,
        stride_cache_head: Int32,
        num_decodes: Int32,
        canvas_start: Int32,
    ) -> None:
        # =====================================================================
        # Q / K HEAD PATH (head in 0..9)
        # =====================================================================
        # 1. PROLOGUE BEFORE griddepcontrol_wait(): load static weights!
        #    - grouped_weight[head]: [256, 128] bf16 -> XOR-swizzled W_smem (64 KB)
        wg_head = wg_ptr + Int64(head) * Int64(2 * HEAD_DIM * HEAD_DIM * 2)
        w_smem_base = smem_base + Int32(self.off_w)
        # 4096 chunks of 16B = 256 rows x 16 chunks/row
        chunks_per_thread: cutlass.Constexpr = (2 * HEAD_DIM * 16) // self.threads
        for ci in cutlass.range_constexpr(chunks_per_thread):
            idx = ci * self.threads + tid
            k_row = idx >> 4  # 0..255
            c_col = idx & 15  # 0..15
            swiz_c = c_col ^ (k_row & 7)
            dst_s = w_smem_base + ((k_row << 4) + swiz_c) * Int32(16)
            src_g = wg_head + Int64(idx * 16)
            cp_async_16(dst_s, src_g)
        cp_async_commit()

        # Preload this thread's 8 depthwise weights & biases (for col_chunk = tid & 15)
        col_chunk = tid & 15  # 0..15 -> channels col_chunk*8 .. col_chunk*8+7
        row_w = tid >> 4  # 0..7 (4w) or 0..15 (8w)
        n_rw: cutlass.Constexpr = self.threads // 16
        head_ch_base = head * Int32(HEAD_DIM)

        # Load 8 channels of wd_prev, wd_cur, bd into registers (vectorized for BF16!)
        wd_prev = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
        wd_cur = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
        bd_reg = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
        ch_base = head_ch_base + col_chunk * Int32(8)
        if cutlass.const_expr(not self.wd_fp32):
            wda0, wda1, wda2, wda3 = ld_global_nc_u32x4(
                wd_ptr + Int64(ch_base * Int32(2)) * Int64(2)
            )
            wdb0, wdb1, wdb2, wdb3 = ld_global_nc_u32x4(
                wd_ptr + Int64(ch_base * Int32(2) + Int32(8)) * Int64(2)
            )
            wd_prev[0], wd_cur[0] = unpack_bf16x2(wda0)
            wd_prev[1], wd_cur[1] = unpack_bf16x2(wda1)
            wd_prev[2], wd_cur[2] = unpack_bf16x2(wda2)
            wd_prev[3], wd_cur[3] = unpack_bf16x2(wda3)
            wd_prev[4], wd_cur[4] = unpack_bf16x2(wdb0)
            wd_prev[5], wd_cur[5] = unpack_bf16x2(wdb1)
            wd_prev[6], wd_cur[6] = unpack_bf16x2(wdb2)
            wd_prev[7], wd_cur[7] = unpack_bf16x2(wdb3)
            bd0, bd1, bd2, bd3 = ld_global_nc_u32x4(bd_ptr + Int64(ch_base) * Int64(2))
            bd_reg[0], bd_reg[1] = unpack_bf16x2(bd0)
            bd_reg[2], bd_reg[3] = unpack_bf16x2(bd1)
            bd_reg[4], bd_reg[5] = unpack_bf16x2(bd2)
            bd_reg[6], bd_reg[7] = unpack_bf16x2(bd3)
        else:
            for i in cutlass.range_constexpr(8):
                ch_i = ch_base + Int32(i)
                wd_prev[i] = self._load_static_f32(wd_ptr, ch_i * Int32(2), True)
                wd_cur[i] = self._load_static_f32(
                    wd_ptr, ch_i * Int32(2) + Int32(1), True
                )
                bd_reg[i] = self._load_static_f32(bd_ptr, ch_i, True)

        # Warp's M-tiles (two 16-channel tiles separated by 32 channels for NeoX RoPE!)
        w_eff = (warp & Int32(3)) if cutlass.const_expr(self.tap_split) else warp
        tap_id = (warp >> Int32(2)) if cutlass.const_expr(self.tap_split) else Int32(0)
        m0 = (w_eff & Int32(1)) + (w_eff >> Int32(1)) * Int32(4)  # 0, 1, 4, 5
        m1 = m0 + Int32(2)  # 2, 3, 6, 7

        c_m0_lo = m0 * Int32(16) + g
        c_m0_hi = c_m0_lo + Int32(8)
        c_m1_lo = m1 * Int32(16) + g
        c_m1_hi = c_m1_lo + Int32(8)

        bg0_lo = self._load_static_f32(bg_ptr, head_ch_base + c_m0_lo, self.wd_fp32)
        bg0_hi = self._load_static_f32(bg_ptr, head_ch_base + c_m0_hi, self.wd_fp32)
        bg1_lo = self._load_static_f32(bg_ptr, head_ch_base + c_m1_lo, self.wd_fp32)
        bg1_hi = self._load_static_f32(bg_ptr, head_ch_base + c_m1_hi, self.wd_fp32)

        temp_scale = Float32(SQRT_HEAD_DIM)
        if head >= Int32(NUM_Q):
            k_t = self._load_static_f32(temp_ptr, head - Int32(NUM_Q), self.k_temp_fp32)
            temp_scale = Float32(SQRT_HEAD_DIM) * k_t

        q_inv_scale = Float32(1.0)
        if cutlass.const_expr(self.pack_q and self.fp8_q):  # noqa: SIM102
            if head < Int32(NUM_Q):
                q_inv_scale = div_rn_f32(Float32(1.0), ld_global_nc_f32(q_scale_ptr))
        k_inv_scale = Float32(1.0)
        if cutlass.const_expr(self.kv_cache and self.fp8_kv):  # noqa: SIM102
            if head >= Int32(NUM_Q):
                k_inv_scale = div_rn_f32(Float32(1.0), ld_global_nc_f32(k_scale_ptr))

        # 2. PDL WAIT & EARLY DEPENDENT LAUNCH
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        d_smem_base = smem_base + Int32(self.off_d)
        res_smem_base = smem_base + Int32(self.off_res)
        x0_smem_base = smem_base + Int32(self.off_x0)
        out_smem_base = smem_base + Int32(self.off_out)
        norm_smem_base = smem_base + Int32(self.off_norm)
        pos_smem_base = smem_base + Int32(self.off_pos)
        qrow_smem_base = smem_base + Int32(self.off_qrow)
        slot_smem_base = smem_base + Int32(self.off_slot)

        # Precompute ldmatrix lane geometry for A (W_smem)
        mat_idx = lane >> Int32(3)  # 0..3
        k_off_ldm = (lane & Int32(7)) + (mat_idx >> Int32(1)) * Int32(8)  # 0..15
        n_sub_ldm = mat_idx & Int32(1)  # 0..1
        n_chunk_m0 = m0 * Int32(2) + n_sub_ldm
        n_chunk_m1 = m1 * Int32(2) + n_sub_ldm

        # Precompute ldmatrix lane geometry for B (D_smem)
        b_lane_row = lane & Int32(7)  # 0..7
        b_lane_ksub = (lane >> Int32(3)) & Int32(1)  # 0..1 (k 0..7 vs 8..15)
        b_lane_ntile = lane >> Int32(4)  # 0..1 (for x4: N-tile 0 vs 1)

        # =====================================================================
        # REQUEST / CHUNK LOOP
        # =====================================================================
        for ri in cutlass.range_constexpr(self.reqs_per_cta):
            if cutlass.const_expr(self.tile_mode == "chunk8"):
                req = cta_x // Int32(3)
                chunk_id = cta_x % Int32(3)
            else:
                req = cta_x * Int32(self.reqs_per_cta) + Int32(ri)
                chunk_id = Int32(0)

            if req < num_decodes:
                start = req * Int32(8)
                c_req_base = canvas_start + req * Int32(16)
                slot = ld_global_i32(
                    slot_d_ptr + Int64(req) * Int64(stride_slot_d) * Int64(4)
                )
                slot64 = Int64(slot if slot > Int32(0) else Int32(0))
                start_pos = Int32(
                    ld_global_i64(positions_ptr + Int64(start) * Int64(8))
                )
                h_m2_ring = (start_pos + Int32(self.state_w - 2)) % Int32(self.state_w)
                h_m1_ring = (start_pos + Int32(self.state_w - 1)) % Int32(self.state_w)

                # Stage positions (and optional q_rows / cache slots) into SMEM
                if tid < Int32(self.tile_rows):
                    t_row = Int32(0)
                    if cutlass.const_expr(self.tile_mode == "chunk8"):
                        if chunk_id == Int32(0):
                            t_row = start + tid
                        else:
                            t_row = c_req_base + (chunk_id - Int32(1)) * Int32(8) + tid
                    else:
                        t_row = (
                            (start + tid)
                            if tid < Int32(8)
                            else (c_req_base + (tid - Int32(8)))
                        )
                    st_shared_i64(
                        pos_smem_base + tid * Int32(8),
                        ld_global_i64(positions_ptr + Int64(t_row) * Int64(8)),
                    )
                    if cutlass.const_expr(self.pack_q):
                        st_shared_i64(
                            qrow_smem_base + tid * Int32(8),
                            ld_global_i64(q_rows_ptr + Int64(t_row) * Int64(8)),
                        )
                    if cutlass.const_expr(self.kv_cache):
                        is_sched = (
                            (chunk_id == Int32(0))
                            if cutlass.const_expr(self.tile_mode == "chunk8")
                            else (tid < Int32(8))
                        )
                        cslot = (
                            ld_global_i64(slot_mapping_ptr + Int64(t_row) * Int64(8))
                            if is_sched
                            else Int64(-1)
                        )
                        st_shared_i64(slot_smem_base + tid * Int32(8), cslot)

                # Step A: Load X0_smem (x0_rows = 10 for chunk8, 26 for req)
                #   chunk8: [x[-2], x[-1], x[0..7]]
                #   req:    [h_m2, h_m1, x0_v[0..7], x0_c[0..15]]
                for r_step in cutlass.range_constexpr(
                    (self.x0_rows + n_rw - 1) // n_rw
                ):
                    xr = r_step * n_rw + row_w
                    if xr < Int32(self.x0_rows):
                        src_addr = Int64(0)
                        if cutlass.const_expr(self.tile_mode == "chunk8"):
                            if chunk_id == Int32(0):
                                if xr == Int32(0):
                                    src_addr = conv_state_ptr + (
                                        slot64 * Int64(stride_conv_state)
                                        + Int64(h_m2_ring * QK_DIM)
                                        + Int64(ch_base)
                                    ) * Int64(2)
                                elif xr == Int32(1):
                                    src_addr = conv_state_ptr + (
                                        slot64 * Int64(stride_conv_state)
                                        + Int64(h_m1_ring * QK_DIM)
                                        + Int64(ch_base)
                                    ) * Int64(2)
                                else:
                                    t_in = start + (xr - Int32(2))
                                    src_addr = proj_ptr + (
                                        Int64(t_in) * Int64(stride_proj)
                                        + Int64(ch_base)
                                    ) * Int64(2)
                            elif chunk_id == Int32(1):
                                if xr == Int32(0):
                                    src_addr = conv_state_ptr + (
                                        slot64 * Int64(stride_conv_state)
                                        + Int64(h_m1_ring * QK_DIM)
                                        + Int64(ch_base)
                                    ) * Int64(2)
                                elif xr == Int32(1):
                                    src_addr = proj_ptr + (
                                        Int64(start) * Int64(stride_proj)
                                        + Int64(ch_base)
                                    ) * Int64(2)
                                else:
                                    t_in = c_req_base + (xr - Int32(2))
                                    src_addr = proj_ptr + (
                                        Int64(t_in) * Int64(stride_proj)
                                        + Int64(ch_base)
                                    ) * Int64(2)
                            else:
                                # chunk_id == 2: canvas rows 6..15
                                t_in = c_req_base + Int32(6) + xr
                                src_addr = proj_ptr + (
                                    Int64(t_in) * Int64(stride_proj) + Int64(ch_base)
                                ) * Int64(2)
                        else:
                            # req mode: [h_m2, h_m1, x0_v[0..7], x0_c[0..15]]
                            if xr == Int32(0):
                                src_addr = conv_state_ptr + (
                                    slot64 * Int64(stride_conv_state)
                                    + Int64(h_m2_ring * QK_DIM)
                                    + Int64(ch_base)
                                ) * Int64(2)
                            elif xr == Int32(1):
                                src_addr = conv_state_ptr + (
                                    slot64 * Int64(stride_conv_state)
                                    + Int64(h_m1_ring * QK_DIM)
                                    + Int64(ch_base)
                                ) * Int64(2)
                            elif xr < Int32(10):
                                t_in = start + (xr - Int32(2))
                                src_addr = proj_ptr + (
                                    Int64(t_in) * Int64(stride_proj) + Int64(ch_base)
                                ) * Int64(2)
                            else:
                                t_in = c_req_base + (xr - Int32(10))
                                src_addr = proj_ptr + (
                                    Int64(t_in) * Int64(stride_proj) + Int64(ch_base)
                                ) * Int64(2)
                        w0, w1, w2, w3 = ld_global_u32x4(src_addr)
                        st_shared_u32x4(
                            x0_smem_base + (xr * Int32(16) + col_chunk) * Int32(16),
                            w0,
                            w1,
                            w2,
                            w3,
                        )

                cute.arch.sync_threads()

                # Step B: Commit conv_state (verify rows 0..7) AFTER h_m2/h_m1 are in
                # X0_smem!
                if cutlass.const_expr(self.commit):
                    do_commit = (
                        (chunk_id == Int32(0))
                        if cutlass.const_expr(self.tile_mode == "chunk8")
                        else (Int32(1) == Int32(1))
                    )
                    if do_commit:  # noqa: SIM102
                        if slot >= Int32(0) and row_w < Int32(8):
                            xr = row_w + Int32(2)
                            w0, w1, w2, w3 = ld_shared_u32x4(
                                x0_smem_base + (xr * Int32(16) + col_chunk) * Int32(16)
                            )
                            w_ring = (start_pos + row_w) % Int32(self.state_w)
                            dst_st = conv_state_ptr + (
                                slot64 * Int64(stride_conv_state)
                                + Int64(w_ring * QK_DIM)
                                + Int64(ch_base)
                            ) * Int64(2)
                            st_global_u32x4(dst_st, w0, w1, w2, w3)

                # Step C: Compute D_smem (depthwise conv, XOR-swizzled)
                #   chunk8: d[i] = dw(X0[i], X0[i+1]) for i = 0..8
                #   req:    d[0..8] = dw(X0[i], X0[i+1]) for i = 0..8
                #           d[9]    = dw(X0[2] (anchor!), X0[10] (c0))
                #           d[10..24] = dw(X0[i], X0[i+1]) for i = 10..24
                for r_step in cutlass.range_constexpr((self.d_rows + n_rw - 1) // n_rw):
                    dr = r_step * n_rw + row_w
                    if dr < Int32(self.d_rows):
                        if cutlass.const_expr(self.tile_mode == "chunk8"):
                            r_prev = dr
                            r_cur = dr + Int32(1)
                        else:
                            r_prev = Int32(2) if dr == Int32(9) else dr
                            r_cur = dr + Int32(1)
                        p0, p1, p2, p3 = ld_shared_u32x4(
                            x0_smem_base + (r_prev * Int32(16) + col_chunk) * Int32(16)
                        )
                        c0, c1, c2, c3 = ld_shared_u32x4(
                            x0_smem_base + (r_cur * Int32(16) + col_chunk) * Int32(16)
                        )
                        # Unpack 8 bf16 -> f32, compute w_prev*x_prev + w_cur*x_cur +
                        # bd, pack bf16
                        pf0, pf1 = unpack_bf16x2(p0)
                        cf0, cf1 = unpack_bf16x2(c0)
                        o0 = pack_bf16x2(
                            fma_f32(
                                wd_cur[0], cf0, fma_f32(wd_prev[0], pf0, bd_reg[0])
                            ),
                            fma_f32(
                                wd_cur[1], cf1, fma_f32(wd_prev[1], pf1, bd_reg[1])
                            ),
                        )
                        pf2, pf3 = unpack_bf16x2(p1)
                        cf2, cf3 = unpack_bf16x2(c1)
                        o1 = pack_bf16x2(
                            fma_f32(
                                wd_cur[2], cf2, fma_f32(wd_prev[2], pf2, bd_reg[2])
                            ),
                            fma_f32(
                                wd_cur[3], cf3, fma_f32(wd_prev[3], pf3, bd_reg[3])
                            ),
                        )
                        pf4, pf5 = unpack_bf16x2(p2)
                        cf4, cf5 = unpack_bf16x2(c2)
                        o2 = pack_bf16x2(
                            fma_f32(
                                wd_cur[4], cf4, fma_f32(wd_prev[4], pf4, bd_reg[4])
                            ),
                            fma_f32(
                                wd_cur[5], cf5, fma_f32(wd_prev[5], pf5, bd_reg[5])
                            ),
                        )
                        pf6, pf7 = unpack_bf16x2(p3)
                        cf6, cf7 = unpack_bf16x2(c3)
                        o3 = pack_bf16x2(
                            fma_f32(
                                wd_cur[6], cf6, fma_f32(wd_prev[6], pf6, bd_reg[6])
                            ),
                            fma_f32(
                                wd_cur[7], cf7, fma_f32(wd_prev[7], pf7, bd_reg[7])
                            ),
                        )
                        swiz_dc = col_chunk ^ (dr & Int32(7))
                        st_shared_u32x4(
                            d_smem_base + (dr * Int32(16) + swiz_dc) * Int32(16),
                            o0,
                            o1,
                            o2,
                            o3,
                        )

                # Step D: Compute Res_smem[tile_rows, RES_STRIDE_F32] (FP32)
                for r_step in cutlass.range_constexpr(
                    (self.tile_rows + n_rw - 1) // n_rw
                ):
                    t_loc = r_step * n_rw + row_w
                    if t_loc < Int32(self.tile_rows):
                        t_row = Int32(0)
                        if cutlass.const_expr(self.tile_mode == "chunk8"):
                            if chunk_id == Int32(0):
                                t_row = start + t_loc
                            else:
                                t_row = (
                                    c_req_base
                                    + (chunk_id - Int32(1)) * Int32(8)
                                    + t_loc
                                )
                        else:
                            t_row = (
                                (start + t_loc)
                                if t_loc < Int32(8)
                                else (c_req_base + (t_loc - Int32(8)))
                            )
                        # Own x0 from X0_smem[t_loc + 2]
                        x0w0, x0w1, x0w2, x0w3 = ld_shared_u32x4(
                            x0_smem_base
                            + ((t_loc + Int32(2)) * Int32(16) + col_chunk) * Int32(16)
                        )
                        xf0, xf1 = unpack_bf16x2(x0w0)
                        xf2, xf3 = unpack_bf16x2(x0w1)
                        xf4, xf5 = unpack_bf16x2(x0w2)
                        xf6, xf7 = unpack_bf16x2(x0w3)
                        row_base_g = proj_ptr + Int64(t_row) * Int64(
                            stride_proj
                        ) * Int64(2)
                        r0 = Float32(0.0)
                        r1 = Float32(0.0)
                        r2 = Float32(0.0)
                        r3 = Float32(0.0)
                        r4 = Float32(0.0)
                        r5 = Float32(0.0)
                        r6 = Float32(0.0)
                        r7 = Float32(0.0)
                        if head < Int32(NUM_Q):
                            k_off = (Int32(NUM_Q) + (head // Int32(GROUP))) * Int32(
                                HEAD_DIM
                            ) + col_chunk * Int32(8)
                            kw0, kw1, kw2, kw3 = ld_global_u32x4(
                                row_base_g + Int64(k_off * 2)
                            )
                            kf0, kf1 = unpack_bf16x2(kw0)
                            kf2, kf3 = unpack_bf16x2(kw1)
                            kf4, kf5 = unpack_bf16x2(kw2)
                            kf6, kf7 = unpack_bf16x2(kw3)
                            r0 = Float32(0.5) * (xf0 + kf0)
                            r1 = Float32(0.5) * (xf1 + kf1)
                            r2 = Float32(0.5) * (xf2 + kf2)
                            r3 = Float32(0.5) * (xf3 + kf3)
                            r4 = Float32(0.5) * (xf4 + kf4)
                            r5 = Float32(0.5) * (xf5 + kf5)
                            r6 = Float32(0.5) * (xf6 + kf6)
                            r7 = Float32(0.5) * (xf7 + kf7)
                        else:
                            # K head: 0.5 * (mean(q0..q3) + x0)
                            a0 = Float32(0.0)
                            a1 = Float32(0.0)
                            a2 = Float32(0.0)
                            a3 = Float32(0.0)
                            a4 = Float32(0.0)
                            a5 = Float32(0.0)
                            a6 = Float32(0.0)
                            a7 = Float32(0.0)
                            q_grp_base = (head - Int32(NUM_Q)) * Int32(GROUP) * Int32(
                                HEAD_DIM
                            ) + col_chunk * Int32(8)
                            for gi in cutlass.range_constexpr(GROUP):
                                q_off = q_grp_base + Int32(gi * HEAD_DIM)
                                qw0, qw1, qw2, qw3 = ld_global_u32x4(
                                    row_base_g + Int64(q_off * 2)
                                )
                                qf0, qf1 = unpack_bf16x2(qw0)
                                qf2, qf3 = unpack_bf16x2(qw1)
                                qf4, qf5 = unpack_bf16x2(qw2)
                                qf6, qf7 = unpack_bf16x2(qw3)
                                a0 = a0 + qf0
                                a1 = a1 + qf1
                                a2 = a2 + qf2
                                a3 = a3 + qf3
                                a4 = a4 + qf4
                                a5 = a5 + qf5
                                a6 = a6 + qf6
                                a7 = a7 + qf7
                            inv_g = Float32(1.0 / float(GROUP))
                            r0 = Float32(0.5) * fma_f32(a0, inv_g, xf0)
                            r1 = Float32(0.5) * fma_f32(a1, inv_g, xf1)
                            r2 = Float32(0.5) * fma_f32(a2, inv_g, xf2)
                            r3 = Float32(0.5) * fma_f32(a3, inv_g, xf3)
                            r4 = Float32(0.5) * fma_f32(a4, inv_g, xf4)
                            r5 = Float32(0.5) * fma_f32(a5, inv_g, xf5)
                            r6 = Float32(0.5) * fma_f32(a6, inv_g, xf6)
                            r7 = Float32(0.5) * fma_f32(a7, inv_g, xf7)
                        res_dst = res_smem_base + (
                            t_loc * Int32(RES_STRIDE_F32) + col_chunk * Int32(8)
                        ) * Int32(4)
                        st_shared_f32x4(res_dst, r0, r1, r2, r3)
                        st_shared_f32x4(res_dst + Int32(16), r4, r5, r6, r7)

                if cutlass.const_expr(ri == 0):
                    cp_async_wait_all()
                cute.arch.sync_threads()

                # =============================================================
                # Step E: Grouped Conv MMA Loop
                #   A = W^T [128_out, 256_k], B = D^T [256_k, tile_rows]
                #   Each warp owns m0 and m1 = m0 + 2 (channels separated by 32)
                # =============================================================
                acc = cute.make_rmem_tensor(
                    cute.make_layout((2, self.n_tiles, 4)), Float32
                )
                for mi in cutlass.range_constexpr(2):
                    for ni in cutlass.range_constexpr(self.n_tiles):
                        for fi in cutlass.range_constexpr(4):
                            acc[mi, ni, fi] = Float32(0.0)

                if cutlass.const_expr(self.tap_split):
                    # 8 warps: warps 0..3 do tap 0 (d_prev), warps 4..7 do tap 1 (d_cur)
                    tap_k_base = tap_id * Int32(HEAD_DIM)
                    # Precompute D_smem row indices for this lane (depends on tap_id)
                    if cutlass.const_expr(self.tile_mode == "chunk8"):
                        b_row_0 = b_lane_row + tap_id
                    else:
                        # For req mode:
                        # tap 0 (d_prev): t_loc 0..7 -> 0..7; t_loc 8 -> 1; t_loc 9..15
                        # -> 9..15; t_loc 16..23 -> 16..23
                        # tap 1 (d_cur):  t_loc 0..23 -> t_loc + 1
                        t_loc_01 = b_lane_ntile * Int32(8) + b_lane_row
                        b_row_01 = Int32(0)
                        b_row_2 = Int32(0)
                        if tap_id == Int32(0):
                            b_row_01 = Int32(1) if t_loc_01 == Int32(8) else t_loc_01
                            b_row_2 = Int32(16) + b_lane_row
                        else:
                            b_row_01 = t_loc_01 + Int32(1)
                            b_row_2 = Int32(17) + b_lane_row

                    for ks in cutlass.range_constexpr(HEAD_DIM // 16):
                        k_cur = tap_k_base + Int32(ks * 16) + k_off_ldm
                        k_swiz = k_cur & Int32(7)
                        a0_addr = w_smem_base + (
                            (k_cur << Int32(4)) + (n_chunk_m0 ^ k_swiz)
                        ) * Int32(16)
                        a1_addr = w_smem_base + (
                            (k_cur << Int32(4)) + (n_chunk_m1 ^ k_swiz)
                        ) * Int32(16)
                        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4_trans(a0_addr)
                        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4_trans(a1_addr)
                        k_chunk = Int32(ks * 2) + b_lane_ksub
                        if cutlass.const_expr(self.tile_mode == "chunk8"):
                            b0_addr = d_smem_base + (
                                (b_row_0 << Int32(4)) + (k_chunk ^ (b_row_0 & Int32(7)))
                            ) * Int32(16)
                            b0_0, b0_1 = ldmatrix_x2(b0_addr)
                            d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                a0_0,
                                a0_1,
                                a0_2,
                                a0_3,
                                b0_0,
                                b0_1,
                                acc[0, 0, 0],
                                acc[0, 0, 1],
                                acc[0, 0, 2],
                                acc[0, 0, 3],
                            )
                            acc[0, 0, 0], acc[0, 0, 1], acc[0, 0, 2], acc[0, 0, 3] = (
                                d0,
                                d1,
                                d2,
                                d3,
                            )
                            d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                a1_0,
                                a1_1,
                                a1_2,
                                a1_3,
                                b0_0,
                                b0_1,
                                acc[1, 0, 0],
                                acc[1, 0, 1],
                                acc[1, 0, 2],
                                acc[1, 0, 3],
                            )
                            acc[1, 0, 0], acc[1, 0, 1], acc[1, 0, 2], acc[1, 0, 3] = (
                                d0,
                                d1,
                                d2,
                                d3,
                            )
                        else:
                            b01_addr = d_smem_base + (
                                (b_row_01 << Int32(4))
                                + (k_chunk ^ (b_row_01 & Int32(7)))
                            ) * Int32(16)
                            b2_addr = d_smem_base + (
                                (b_row_2 << Int32(4)) + (k_chunk ^ (b_row_2 & Int32(7)))
                            ) * Int32(16)
                            b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(b01_addr)
                            b2_0, b2_1 = ldmatrix_x2(b2_addr)
                            # N-tile 0
                            d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                a0_0,
                                a0_1,
                                a0_2,
                                a0_3,
                                b0_0,
                                b0_1,
                                acc[0, 0, 0],
                                acc[0, 0, 1],
                                acc[0, 0, 2],
                                acc[0, 0, 3],
                            )
                            acc[0, 0, 0], acc[0, 0, 1], acc[0, 0, 2], acc[0, 0, 3] = (
                                d0,
                                d1,
                                d2,
                                d3,
                            )
                            d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                a1_0,
                                a1_1,
                                a1_2,
                                a1_3,
                                b0_0,
                                b0_1,
                                acc[1, 0, 0],
                                acc[1, 0, 1],
                                acc[1, 0, 2],
                                acc[1, 0, 3],
                            )
                            acc[1, 0, 0], acc[1, 0, 1], acc[1, 0, 2], acc[1, 0, 3] = (
                                d0,
                                d1,
                                d2,
                                d3,
                            )
                            # N-tile 1
                            d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                a0_0,
                                a0_1,
                                a0_2,
                                a0_3,
                                b1_0,
                                b1_1,
                                acc[0, 1, 0],
                                acc[0, 1, 1],
                                acc[0, 1, 2],
                                acc[0, 1, 3],
                            )
                            acc[0, 1, 0], acc[0, 1, 1], acc[0, 1, 2], acc[0, 1, 3] = (
                                d0,
                                d1,
                                d2,
                                d3,
                            )
                            d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                a1_0,
                                a1_1,
                                a1_2,
                                a1_3,
                                b1_0,
                                b1_1,
                                acc[1, 1, 0],
                                acc[1, 1, 1],
                                acc[1, 1, 2],
                                acc[1, 1, 3],
                            )
                            acc[1, 1, 0], acc[1, 1, 1], acc[1, 1, 2], acc[1, 1, 3] = (
                                d0,
                                d1,
                                d2,
                                d3,
                            )
                            # N-tile 2
                            d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                a0_0,
                                a0_1,
                                a0_2,
                                a0_3,
                                b2_0,
                                b2_1,
                                acc[0, 2, 0],
                                acc[0, 2, 1],
                                acc[0, 2, 2],
                                acc[0, 2, 3],
                            )
                            acc[0, 2, 0], acc[0, 2, 1], acc[0, 2, 2], acc[0, 2, 3] = (
                                d0,
                                d1,
                                d2,
                                d3,
                            )
                            d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                a1_0,
                                a1_1,
                                a1_2,
                                a1_3,
                                b2_0,
                                b2_1,
                                acc[1, 2, 0],
                                acc[1, 2, 1],
                                acc[1, 2, 2],
                                acc[1, 2, 3],
                            )
                            acc[1, 2, 0], acc[1, 2, 1], acc[1, 2, 2], acc[1, 2, 3] = (
                                d0,
                                d1,
                                d2,
                                d3,
                            )
                else:
                    # 4 warps: each warp runs both tap 0 and tap 1
                    for tap in cutlass.range_constexpr(2):
                        tap_k_base = Int32(tap * HEAD_DIM)
                        if cutlass.const_expr(self.tile_mode == "chunk8"):
                            b_row_0 = b_lane_row + Int32(tap)
                        else:
                            t_loc_01 = b_lane_ntile * Int32(8) + b_lane_row
                            if cutlass.const_expr(tap == 0):
                                b_row_01 = (
                                    Int32(1) if t_loc_01 == Int32(8) else t_loc_01
                                )
                                b_row_2 = Int32(16) + b_lane_row
                            else:
                                b_row_01 = t_loc_01 + Int32(1)
                                b_row_2 = Int32(17) + b_lane_row

                        for ks in cutlass.range_constexpr(HEAD_DIM // 16):
                            k_cur = tap_k_base + Int32(ks * 16) + k_off_ldm
                            k_swiz = k_cur & Int32(7)
                            a0_addr = w_smem_base + (
                                (k_cur << Int32(4)) + (n_chunk_m0 ^ k_swiz)
                            ) * Int32(16)
                            a1_addr = w_smem_base + (
                                (k_cur << Int32(4)) + (n_chunk_m1 ^ k_swiz)
                            ) * Int32(16)
                            a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4_trans(a0_addr)
                            a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4_trans(a1_addr)
                            k_chunk = Int32(ks * 2) + b_lane_ksub
                            if cutlass.const_expr(self.tile_mode == "chunk8"):
                                b0_addr = d_smem_base + (
                                    (b_row_0 << Int32(4))
                                    + (k_chunk ^ (b_row_0 & Int32(7)))
                                ) * Int32(16)
                                b0_0, b0_1 = ldmatrix_x2(b0_addr)
                                d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                    a0_0,
                                    a0_1,
                                    a0_2,
                                    a0_3,
                                    b0_0,
                                    b0_1,
                                    acc[0, 0, 0],
                                    acc[0, 0, 1],
                                    acc[0, 0, 2],
                                    acc[0, 0, 3],
                                )
                                (
                                    acc[0, 0, 0],
                                    acc[0, 0, 1],
                                    acc[0, 0, 2],
                                    acc[0, 0, 3],
                                ) = (
                                    d0,
                                    d1,
                                    d2,
                                    d3,
                                )
                                d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                    a1_0,
                                    a1_1,
                                    a1_2,
                                    a1_3,
                                    b0_0,
                                    b0_1,
                                    acc[1, 0, 0],
                                    acc[1, 0, 1],
                                    acc[1, 0, 2],
                                    acc[1, 0, 3],
                                )
                                (
                                    acc[1, 0, 0],
                                    acc[1, 0, 1],
                                    acc[1, 0, 2],
                                    acc[1, 0, 3],
                                ) = (
                                    d0,
                                    d1,
                                    d2,
                                    d3,
                                )
                            else:
                                b01_addr = d_smem_base + (
                                    (b_row_01 << Int32(4))
                                    + (k_chunk ^ (b_row_01 & Int32(7)))
                                ) * Int32(16)
                                b2_addr = d_smem_base + (
                                    (b_row_2 << Int32(4))
                                    + (k_chunk ^ (b_row_2 & Int32(7)))
                                ) * Int32(16)
                                b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(b01_addr)
                                b2_0, b2_1 = ldmatrix_x2(b2_addr)
                                d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                    a0_0,
                                    a0_1,
                                    a0_2,
                                    a0_3,
                                    b0_0,
                                    b0_1,
                                    acc[0, 0, 0],
                                    acc[0, 0, 1],
                                    acc[0, 0, 2],
                                    acc[0, 0, 3],
                                )
                                (
                                    acc[0, 0, 0],
                                    acc[0, 0, 1],
                                    acc[0, 0, 2],
                                    acc[0, 0, 3],
                                ) = (
                                    d0,
                                    d1,
                                    d2,
                                    d3,
                                )
                                d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                    a1_0,
                                    a1_1,
                                    a1_2,
                                    a1_3,
                                    b0_0,
                                    b0_1,
                                    acc[1, 0, 0],
                                    acc[1, 0, 1],
                                    acc[1, 0, 2],
                                    acc[1, 0, 3],
                                )
                                (
                                    acc[1, 0, 0],
                                    acc[1, 0, 1],
                                    acc[1, 0, 2],
                                    acc[1, 0, 3],
                                ) = (
                                    d0,
                                    d1,
                                    d2,
                                    d3,
                                )
                                d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                    a0_0,
                                    a0_1,
                                    a0_2,
                                    a0_3,
                                    b1_0,
                                    b1_1,
                                    acc[0, 1, 0],
                                    acc[0, 1, 1],
                                    acc[0, 1, 2],
                                    acc[0, 1, 3],
                                )
                                (
                                    acc[0, 1, 0],
                                    acc[0, 1, 1],
                                    acc[0, 1, 2],
                                    acc[0, 1, 3],
                                ) = (
                                    d0,
                                    d1,
                                    d2,
                                    d3,
                                )
                                d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                    a1_0,
                                    a1_1,
                                    a1_2,
                                    a1_3,
                                    b1_0,
                                    b1_1,
                                    acc[1, 1, 0],
                                    acc[1, 1, 1],
                                    acc[1, 1, 2],
                                    acc[1, 1, 3],
                                )
                                (
                                    acc[1, 1, 0],
                                    acc[1, 1, 1],
                                    acc[1, 1, 2],
                                    acc[1, 1, 3],
                                ) = (
                                    d0,
                                    d1,
                                    d2,
                                    d3,
                                )
                                d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                    a0_0,
                                    a0_1,
                                    a0_2,
                                    a0_3,
                                    b2_0,
                                    b2_1,
                                    acc[0, 2, 0],
                                    acc[0, 2, 1],
                                    acc[0, 2, 2],
                                    acc[0, 2, 3],
                                )
                                (
                                    acc[0, 2, 0],
                                    acc[0, 2, 1],
                                    acc[0, 2, 2],
                                    acc[0, 2, 3],
                                ) = (
                                    d0,
                                    d1,
                                    d2,
                                    d3,
                                )
                                d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                    a1_0,
                                    a1_1,
                                    a1_2,
                                    a1_3,
                                    b2_0,
                                    b2_1,
                                    acc[1, 2, 0],
                                    acc[1, 2, 1],
                                    acc[1, 2, 2],
                                    acc[1, 2, 3],
                                )
                                (
                                    acc[1, 2, 0],
                                    acc[1, 2, 1],
                                    acc[1, 2, 2],
                                    acc[1, 2, 3],
                                ) = (
                                    d0,
                                    d1,
                                    d2,
                                    d3,
                                )

                # =============================================================
                # Step F: Tap reduction (if 8w) + Bias + Residual + L2 Norm + RoPE
                # =============================================================
                if cutlass.const_expr(self.tap_split):
                    # Warps 4..7 add their tap-1 result into Res_smem
                    if tap_id == Int32(1):
                        for ni in cutlass.range_constexpr(self.n_tiles):
                            t0 = Int32(ni * 8) + q * Int32(2)
                            t1 = t0 + Int32(1)
                            b0 = res_smem_base + t0 * Int32(RES_STRIDE_F32 * 4)
                            b1 = res_smem_base + t1 * Int32(RES_STRIDE_F32 * 4)
                            st_shared_f32(
                                b0 + c_m0_lo * Int32(4),
                                ld_shared_f32(b0 + c_m0_lo * Int32(4)) + acc[0, ni, 0],
                            )
                            st_shared_f32(
                                b1 + c_m0_lo * Int32(4),
                                ld_shared_f32(b1 + c_m0_lo * Int32(4)) + acc[0, ni, 1],
                            )
                            st_shared_f32(
                                b0 + c_m0_hi * Int32(4),
                                ld_shared_f32(b0 + c_m0_hi * Int32(4)) + acc[0, ni, 2],
                            )
                            st_shared_f32(
                                b1 + c_m0_hi * Int32(4),
                                ld_shared_f32(b1 + c_m0_hi * Int32(4)) + acc[0, ni, 3],
                            )
                            st_shared_f32(
                                b0 + c_m1_lo * Int32(4),
                                ld_shared_f32(b0 + c_m1_lo * Int32(4)) + acc[1, ni, 0],
                            )
                            st_shared_f32(
                                b1 + c_m1_lo * Int32(4),
                                ld_shared_f32(b1 + c_m1_lo * Int32(4)) + acc[1, ni, 1],
                            )
                            st_shared_f32(
                                b0 + c_m1_hi * Int32(4),
                                ld_shared_f32(b0 + c_m1_hi * Int32(4)) + acc[1, ni, 2],
                            )
                            st_shared_f32(
                                b1 + c_m1_hi * Int32(4),
                                ld_shared_f32(b1 + c_m1_hi * Int32(4)) + acc[1, ni, 3],
                            )
                    cute.arch.sync_threads()

                # Warps 0..3 hold all 128 channels (32 channels per warp: m0 and
                # m1=m0+2)
                is_epilogue_warp = (
                    (tap_id == Int32(0))
                    if cutlass.const_expr(self.tap_split)
                    else (Int32(1) == Int32(1))
                )
                if is_epilogue_warp:
                    # 1. Add bg + Res_smem (which also holds tap-1 if tap_split) &
                    # compute partial sum_sq
                    for ni in cutlass.range_constexpr(self.n_tiles):
                        t0 = Int32(ni * 8) + q * Int32(2)
                        t1 = t0 + Int32(1)
                        b0 = res_smem_base + t0 * Int32(RES_STRIDE_F32 * 4)
                        b1 = res_smem_base + t1 * Int32(RES_STRIDE_F32 * 4)

                        y00 = (
                            acc[0, ni, 0]
                            + bg0_lo
                            + ld_shared_f32(b0 + c_m0_lo * Int32(4))
                        )
                        y01 = (
                            acc[0, ni, 1]
                            + bg0_lo
                            + ld_shared_f32(b1 + c_m0_lo * Int32(4))
                        )
                        y02 = (
                            acc[0, ni, 2]
                            + bg0_hi
                            + ld_shared_f32(b0 + c_m0_hi * Int32(4))
                        )
                        y03 = (
                            acc[0, ni, 3]
                            + bg0_hi
                            + ld_shared_f32(b1 + c_m0_hi * Int32(4))
                        )
                        y10 = (
                            acc[1, ni, 0]
                            + bg1_lo
                            + ld_shared_f32(b0 + c_m1_lo * Int32(4))
                        )
                        y11 = (
                            acc[1, ni, 1]
                            + bg1_lo
                            + ld_shared_f32(b1 + c_m1_lo * Int32(4))
                        )
                        y12 = (
                            acc[1, ni, 2]
                            + bg1_hi
                            + ld_shared_f32(b0 + c_m1_hi * Int32(4))
                        )
                        y13 = (
                            acc[1, ni, 3]
                            + bg1_hi
                            + ld_shared_f32(b1 + c_m1_hi * Int32(4))
                        )

                        acc[0, ni, 0], acc[0, ni, 1], acc[0, ni, 2], acc[0, ni, 3] = (
                            y00,
                            y01,
                            y02,
                            y03,
                        )
                        acc[1, ni, 0], acc[1, ni, 1], acc[1, ni, 2], acc[1, ni, 3] = (
                            y10,
                            y11,
                            y12,
                            y13,
                        )

                        # Partial L2 norm squared across this lane's 4 channels per
                        # token
                        sq0 = fma_f32(
                            y00, y00, fma_f32(y02, y02, fma_f32(y10, y10, y12 * y12))
                        )
                        sq1 = fma_f32(
                            y01, y01, fma_f32(y03, y03, fma_f32(y11, y11, y13 * y13))
                        )
                        # Reduce across 8 lanes with same q (offsets 4, 8, 16)
                        sq0 = sq0 + cute.arch.shuffle_sync_bfly(sq0, 4)
                        sq0 = sq0 + cute.arch.shuffle_sync_bfly(sq0, 8)
                        sq0 = sq0 + cute.arch.shuffle_sync_bfly(sq0, 16)
                        sq1 = sq1 + cute.arch.shuffle_sync_bfly(sq1, 4)
                        sq1 = sq1 + cute.arch.shuffle_sync_bfly(sq1, 8)
                        sq1 = sq1 + cute.arch.shuffle_sync_bfly(sq1, 16)
                        if g == Int32(0):
                            st_shared_f32(
                                norm_smem_base + (t0 * Int32(4) + w_eff) * Int32(4), sq0
                            )
                            st_shared_f32(
                                norm_smem_base + (t1 * Int32(4) + w_eff) * Int32(4), sq1
                            )

                    # Only warps 0..3 (128 threads) synchronize for L2 norm!
                    bar_sync(1, 128)

                    # 2. Apply L2 QK-norm + In-Register Partial NeoX RoPE + write
                    # Out_smem
                    for ni in cutlass.range_constexpr(self.n_tiles):
                        t0 = Int32(ni * 8) + q * Int32(2)
                        t1 = t0 + Int32(1)
                        n0 = norm_smem_base + t0 * Int32(16)
                        n1 = norm_smem_base + t1 * Int32(16)
                        s0 = (
                            ld_shared_f32(n0)
                            + ld_shared_f32(n0 + Int32(4))
                            + ld_shared_f32(n0 + Int32(8))
                            + ld_shared_f32(n0 + Int32(12))
                        )
                        s1 = (
                            ld_shared_f32(n1)
                            + ld_shared_f32(n1 + Int32(4))
                            + ld_shared_f32(n1 + Int32(8))
                            + ld_shared_f32(n1 + Int32(12))
                        )
                        rms0 = sqrt_rn_f32(s0)
                        rms1 = sqrt_rn_f32(s1)
                        eps = Float32(1e-12)
                        rms0 = rms0 if rms0 > eps else eps
                        rms1 = rms1 if rms1 > eps else eps
                        inv0 = div_rn_f32(temp_scale, rms0)
                        inv1 = div_rn_f32(temp_scale, rms1)

                        y00 = acc[0, ni, 0] * inv0
                        y01 = acc[0, ni, 1] * inv1
                        y02 = acc[0, ni, 2] * inv0
                        y03 = acc[0, ni, 3] * inv1
                        y10 = acc[1, ni, 0] * inv0
                        y11 = acc[1, ni, 1] * inv1
                        y12 = acc[1, ni, 2] * inv0
                        y13 = acc[1, ni, 3] * inv1

                        # Partial NeoX RoPE: ONLY warps 0 and 1 (channels 0..63)!
                        # c_m0_lo in 0..31 pairs directly with c_m1_lo = c_m0_lo + 32!
                        if w_eff < Int32(2):
                            pos0 = ld_shared_i64(pos_smem_base + t0 * Int32(8))
                            pos1 = ld_shared_i64(pos_smem_base + t1 * Int32(8))
                            c0_lo, s0_lo = self._load_cos_sin(
                                cos_sin_ptr, pos0, stride_cos_sin, c_m0_lo
                            )
                            c0_hi, s0_hi = self._load_cos_sin(
                                cos_sin_ptr, pos0, stride_cos_sin, c_m0_hi
                            )
                            c1_lo, s1_lo = self._load_cos_sin(
                                cos_sin_ptr, pos1, stride_cos_sin, c_m0_lo
                            )
                            c1_hi, s1_hi = self._load_cos_sin(
                                cos_sin_ptr, pos1, stride_cos_sin, c_m0_hi
                            )
                            r00 = fma_f32(y00, c0_lo, -(y10 * s0_lo))
                            r10 = fma_f32(y10, c0_lo, y00 * s0_lo)
                            r02 = fma_f32(y02, c0_hi, -(y12 * s0_hi))
                            r12 = fma_f32(y12, c0_hi, y02 * s0_hi)
                            r01 = fma_f32(y01, c1_lo, -(y11 * s1_lo))
                            r11 = fma_f32(y11, c1_lo, y01 * s1_lo)
                            r03 = fma_f32(y03, c1_hi, -(y13 * s1_hi))
                            r13 = fma_f32(y13, c1_hi, y03 * s1_hi)
                            y00, y10, y02, y12 = r00, r10, r02, r12
                            y01, y11, y03, y13 = r01, r11, r03, r13

                        # Store BF16 to Out_smem[tile_rows, OUT_STRIDE_BF16]
                        ob0 = out_smem_base + t0 * Int32(OUT_STRIDE_BF16 * 2)
                        ob1 = out_smem_base + t1 * Int32(OUT_STRIDE_BF16 * 2)
                        st_shared_bf16(ob0 + c_m0_lo * Int32(2), y00)
                        st_shared_bf16(ob1 + c_m0_lo * Int32(2), y01)
                        st_shared_bf16(ob0 + c_m0_hi * Int32(2), y02)
                        st_shared_bf16(ob1 + c_m0_hi * Int32(2), y03)
                        st_shared_bf16(ob0 + c_m1_lo * Int32(2), y10)
                        st_shared_bf16(ob1 + c_m1_lo * Int32(2), y11)
                        st_shared_bf16(ob0 + c_m1_hi * Int32(2), y12)
                        st_shared_bf16(ob1 + c_m1_hi * Int32(2), y13)

                cute.arch.sync_threads()

                # =============================================================
                # Step G: Coalesced 128-bit Global Stores (all threads!)
                # =============================================================
                for r_step in cutlass.range_constexpr(
                    (self.tile_rows + n_rw - 1) // n_rw
                ):
                    t_loc = r_step * n_rw + row_w
                    if t_loc < Int32(self.tile_rows):
                        w0, w1, w2, w3 = ld_shared_u32x4(
                            out_smem_base
                            + (t_loc * Int32(OUT_STRIDE_BF16) + col_chunk * Int32(8))
                            * Int32(2)
                        )
                        t_row = Int32(0)
                        if cutlass.const_expr(self.tile_mode == "chunk8"):
                            if chunk_id == Int32(0):
                                t_row = start + t_loc
                            else:
                                t_row = (
                                    c_req_base
                                    + (chunk_id - Int32(1)) * Int32(8)
                                    + t_loc
                                )
                        else:
                            t_row = (
                                (start + t_loc)
                                if t_loc < Int32(8)
                                else (c_req_base + (t_loc - Int32(8)))
                            )
                        if cutlass.const_expr(self.pack_q):
                            if head < Int32(NUM_Q):
                                q_row = ld_shared_i64(qrow_smem_base + t_loc * Int32(8))
                                q_elem = q_row * Int64(stride_q_out) + Int64(
                                    head_ch_base + col_chunk * Int32(8)
                                )
                                if cutlass.const_expr(self.fp8_q):
                                    # Out_smem already holds BF16-rounded values!
                                    f0, f1 = unpack_bf16x2(w0)
                                    f2, f3 = unpack_bf16x2(w1)
                                    f4, f5 = unpack_bf16x2(w2)
                                    f6, f7 = unpack_bf16x2(w3)
                                    p0 = pack_fp8x4(
                                        f0 * q_inv_scale,
                                        f1 * q_inv_scale,
                                        f2 * q_inv_scale,
                                        f3 * q_inv_scale,
                                    )
                                    p1 = pack_fp8x4(
                                        f4 * q_inv_scale,
                                        f5 * q_inv_scale,
                                        f6 * q_inv_scale,
                                        f7 * q_inv_scale,
                                    )
                                    st_global_u32x2(q_out_ptr + q_elem, p0, p1)
                                else:
                                    st_global_u32x4(
                                        q_out_ptr + q_elem * Int64(2),
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                    )
                            else:
                                dst_g = out_ptr + (
                                    Int64(t_row) * Int64(stride_out)
                                    + Int64(head_ch_base + col_chunk * Int32(8))
                                ) * Int64(2)
                                st_global_u32x4(dst_g, w0, w1, w2, w3)
                                if cutlass.const_expr(self.kv_cache):
                                    cslot = ld_shared_i64(
                                        slot_smem_base + t_loc * Int32(8)
                                    )
                                    self._store_kv_cache_8(
                                        key_cache_ptr,
                                        k_inv_scale,
                                        cslot,
                                        head - Int32(NUM_Q),
                                        col_chunk,
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                        stride_cache_block,
                                        stride_cache_pos,
                                        stride_cache_head,
                                    )
                        else:
                            dst_g = out_ptr + (
                                Int64(t_row) * Int64(stride_out)
                                + Int64(head_ch_base + col_chunk * Int32(8))
                            ) * Int64(2)
                            st_global_u32x4(dst_g, w0, w1, w2, w3)
                            if cutlass.const_expr(self.kv_cache):  # noqa: SIM102
                                if head >= Int32(NUM_Q):
                                    cslot = ld_shared_i64(
                                        slot_smem_base + t_loc * Int32(8)
                                    )
                                    self._store_kv_cache_8(
                                        key_cache_ptr,
                                        k_inv_scale,
                                        cslot,
                                        head - Int32(NUM_Q),
                                        col_chunk,
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                        stride_cache_block,
                                        stride_cache_pos,
                                        stride_cache_head,
                                    )

                if cutlass.const_expr(self.reqs_per_cta > 1):
                    cute.arch.sync_threads()


# ---------------------------------------------------------------------------
# Multi-Chunk N-Split MMA Kernel (BLOCK_T = 16 or 32, 8 warps = 256 threads)
# ---------------------------------------------------------------------------


class ZayaCcaMultiChunkKernel:
    """High-occupancy 8-warp N-split MMA CCA QKV kernel for BLOCK_T in {16, 32}.

    Groups `chunks_per_cta` (2 -> BLOCK_T=16, 4 -> BLOCK_T=32) consecutive 8-row
    chunks (verify chunks `0..B-1`, canvas chunks `B..3*B-1`) into ONE CTA:
      - 64 KB XOR-swizzled W_smem loaded ONCE by all 256 threads via cp.async
        BEFORE griddepcontrol_wait() -> 2x-4x weight reuse vs chunk8!
      - Total SMEM = 83 KB (chunk16) / 101 KB (chunk32) <= 112 KB -> 2 CTAs/SM
        (296 resident CTAs on B200 148 SMs), so B=16 and B=32 run in ONE wave!
      - 2 warp-groups (warps 0..3 and 4..7) split the N-dimension (tokens),
        eliminating tap-split reduction SMEM & barriers completely!
      - For chunk32 (2 N-tiles per warp-group), W fragments are loaded ONCE
        and reused across both N-tiles, and B uses a single ldmatrix.x4!
      - Zero-SMEM in-register NeoX RoPE (each warp owns M-tiles m0 and m0+2).
      - Out_smem aliases X_smem (dead before MMA), keeping SMEM minimal.
      - Independent 128-thread bar_sync per warp-group in the epilogue.
    """

    def __init__(
        self,
        chunks_per_cta: int = 2,
        num_warps: int = 8,
        decode_rows: int = 8,
        canvas_rows: int = 16,
        state_w: int = 9,
        pack_q: bool = False,
        fp8_q: bool = False,
        kv_cache: bool = False,
        fp8_kv: bool = False,
        cache_block_size: int = 16,
        commit: bool = True,
        enable_pdl: bool = True,
        cos_sin_bf16: bool = False,
        wd_fp32: bool = False,
        k_temp_fp32: bool = False,
    ):
        assert chunks_per_cta in (2, 4, 8), (
            f"Unsupported chunks_per_cta={chunks_per_cta}"
        )
        assert num_warps in (4, 8), f"Unsupported num_warps={num_warps}"
        assert decode_rows == 8 and canvas_rows == 16
        self.num_warps = num_warps
        self.threads = num_warps * 32
        self.n_wgs = num_warps // 4  # 1 (4w) or 2 (8w)
        self.chunks_per_cta = chunks_per_cta
        self.chunks_per_wg = chunks_per_cta // self.n_wgs  # 1, 2, or 4
        assert self.chunks_per_wg in (1, 2, 4)
        self.n_passes = chunks_per_cta // self.n_wgs
        self.w_cp_iters = 4096 // self.threads  # 32 (4w) or 16 (8w)
        self.tile_rows = chunks_per_cta * 8  # 16, 32, or 64
        self.decode_rows = decode_rows
        self.state_w = state_w
        self.delayed_w = decode_rows
        self.pack_q = pack_q
        self.fp8_q = fp8_q
        self.kv_cache = kv_cache
        self.fp8_kv = fp8_kv
        self.cache_block_size = cache_block_size
        self.commit = commit
        self.enable_pdl = enable_pdl
        self.cos_sin_bf16 = cos_sin_bf16
        self.wd_fp32 = wd_fp32
        self.k_temp_fp32 = k_temp_fp32

        off = 0
        self.off_w = off
        off += 2 * HEAD_DIM * HEAD_DIM * 2  # 65536
        self.off_d = off
        self.d_chunk_bytes = 9 * HEAD_DIM * 2  # 2304
        off += ((chunks_per_cta * self.d_chunk_bytes + 127) // 128) * 128
        self.off_x0 = off
        self.off_out = off  # Aliased! X_smem dead before MMA; Out_smem used after MMA
        self.x0_chunk_bytes = 10 * HEAD_DIM * 2  # 2560
        self.out_chunk_bytes = 8 * OUT_STRIDE_BF16 * 2  # 2176 <= 2560
        off += ((chunks_per_cta * self.x0_chunk_bytes + 127) // 128) * 128
        self.off_res = off
        self.res_chunk_bytes = 8 * RES_STRIDE_F32 * 4  # 4352
        off += ((chunks_per_cta * self.res_chunk_bytes + 127) // 128) * 128
        self.off_norm = off
        off += 256
        self.off_pos = off
        off += ((self.tile_rows * 8 + 127) // 128) * 128
        self.off_qrow = off
        off += ((self.tile_rows * 8 + 127) // 128) * 128
        self.off_slot = off
        off += ((self.tile_rows * 8 + 127) // 128) * 128
        self.smem_bytes = off

    @cute.jit
    def __call__(
        self,
        proj_ptr: Int64,
        out_ptr: Int64,
        q_out_ptr: Int64,
        q_rows_ptr: Int64,
        q_scale_ptr: Int64,
        positions_ptr: Int64,
        cos_sin_ptr: Int64,
        wd_ptr: Int64,
        bd_ptr: Int64,
        wg_ptr: Int64,
        bg_ptr: Int64,
        temp_ptr: Int64,
        conv_state_ptr: Int64,
        delayed_state_ptr: Int64,
        slot_d_ptr: Int64,
        key_cache_ptr: Int64,
        value_cache_ptr: Int64,
        k_scale_ptr: Int64,
        v_scale_ptr: Int64,
        slot_mapping_ptr: Int64,
        stride_proj: Int32,
        stride_out: Int32,
        stride_q_out: Int32,
        stride_cos_sin: Int32,
        stride_conv_state: Int32,
        stride_delayed_state: Int32,
        stride_slot_d: Int32,
        stride_cache_block: Int32,
        stride_cache_pos: Int32,
        stride_cache_head: Int32,
        num_decodes: Int32,
        canvas_start: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            proj_ptr,
            out_ptr,
            q_out_ptr,
            q_rows_ptr,
            q_scale_ptr,
            positions_ptr,
            cos_sin_ptr,
            wd_ptr,
            bd_ptr,
            wg_ptr,
            bg_ptr,
            temp_ptr,
            conv_state_ptr,
            delayed_state_ptr,
            slot_d_ptr,
            key_cache_ptr,
            value_cache_ptr,
            k_scale_ptr,
            v_scale_ptr,
            slot_mapping_ptr,
            stride_proj,
            stride_out,
            stride_q_out,
            stride_cos_sin,
            stride_conv_state,
            stride_delayed_state,
            stride_slot_d,
            stride_cache_block,
            stride_cache_pos,
            stride_cache_head,
            num_decodes,
            canvas_start,
        ).launch(
            grid=(grid_x, QK_HEADS + 1, 1),
            block=(self.threads, 1, 1),
            smem=self.smem_bytes,
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.jit
    def _load_static_f32(self, ptr: Int64, elem_idx: Int32, is_fp32: bool) -> Float32:
        if cutlass.const_expr(is_fp32):
            return ld_global_nc_f32(ptr + Int64(elem_idx) * Int64(4))
        return ld_global_nc_bf16_as_f32(ptr + Int64(elem_idx) * Int64(2))

    @cute.jit
    def _load_cos_sin(self, ptr: Int64, elem_idx: Int64) -> Float32:
        if cutlass.const_expr(self.cos_sin_bf16):
            return ld_global_nc_bf16_as_f32(ptr + elem_idx * Int64(2))
        return ld_global_nc_f32(ptr + elem_idx * Int64(4))

    @cute.jit
    def _store_kv_cache_8(
        self,
        cache_ptr: Int64,
        inv_scale: Float32,
        slot: Int64,
        kv_head: Int32,
        col_chunk: Int32,
        w0: Uint32,
        w1: Uint32,
        w2: Uint32,
        w3: Uint32,
        stride_block: Int32,
        stride_pos: Int32,
        stride_head: Int32,
    ) -> None:
        if slot >= Int64(0):
            blk = slot // Int64(self.cache_block_size)
            pos = slot % Int64(self.cache_block_size)
            elem_off = (
                blk * Int64(stride_block)
                + pos * Int64(stride_pos)
                + Int64(kv_head) * Int64(stride_head)
                + Int64(col_chunk * 8)
            )
            if cutlass.const_expr(self.fp8_kv):
                f0, f1 = unpack_bf16x2(w0)
                f2, f3 = unpack_bf16x2(w1)
                f4, f5 = unpack_bf16x2(w2)
                f6, f7 = unpack_bf16x2(w3)
                p0 = pack_fp8x4(
                    f0 * inv_scale,
                    f1 * inv_scale,
                    f2 * inv_scale,
                    f3 * inv_scale,
                )
                p1 = pack_fp8x4(
                    f4 * inv_scale,
                    f5 * inv_scale,
                    f6 * inv_scale,
                    f7 * inv_scale,
                )
                st_global_u32x2(cache_ptr + elem_off, p0, p1)
            else:
                st_global_u32x4(cache_ptr + elem_off * Int64(2), w0, w1, w2, w3)

    @cute.kernel
    def kernel(
        self,
        proj_ptr: Int64,
        out_ptr: Int64,
        q_out_ptr: Int64,
        q_rows_ptr: Int64,
        q_scale_ptr: Int64,
        positions_ptr: Int64,
        cos_sin_ptr: Int64,
        wd_ptr: Int64,
        bd_ptr: Int64,
        wg_ptr: Int64,
        bg_ptr: Int64,
        temp_ptr: Int64,
        conv_state_ptr: Int64,
        delayed_state_ptr: Int64,
        slot_d_ptr: Int64,
        key_cache_ptr: Int64,
        value_cache_ptr: Int64,
        k_scale_ptr: Int64,
        v_scale_ptr: Int64,
        slot_mapping_ptr: Int64,
        stride_proj: Int32,
        stride_out: Int32,
        stride_q_out: Int32,
        stride_cos_sin: Int32,
        stride_conv_state: Int32,
        stride_delayed_state: Int32,
        stride_slot_d: Int32,
        stride_cache_block: Int32,
        stride_cache_pos: Int32,
        stride_cache_head: Int32,
        num_decodes: Int32,
        canvas_start: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cta_x, head, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        g_mma = lane >> Int32(2)
        q_mma = lane & Int32(3)
        smem = cutlass.memory.SmemAllocator()
        smem_base = Int32(smem.allocate_array(Uint32, self.smem_bytes // 4).toint())

        if head == Int32(QK_HEADS):
            self._run_v_head(
                cta_x,
                tid,
                proj_ptr,
                out_ptr,
                positions_ptr,
                delayed_state_ptr,
                slot_d_ptr,
                value_cache_ptr,
                v_scale_ptr,
                slot_mapping_ptr,
                stride_proj,
                stride_out,
                stride_delayed_state,
                stride_slot_d,
                stride_cache_block,
                stride_cache_pos,
                stride_cache_head,
                num_decodes,
                canvas_start,
            )
        else:
            self._run_qk_head(
                cta_x,
                head,
                tid,
                warp,
                lane,
                g_mma,
                q_mma,
                smem_base,
                proj_ptr,
                out_ptr,
                q_out_ptr,
                q_rows_ptr,
                q_scale_ptr,
                positions_ptr,
                cos_sin_ptr,
                wd_ptr,
                bd_ptr,
                wg_ptr,
                bg_ptr,
                temp_ptr,
                conv_state_ptr,
                slot_d_ptr,
                key_cache_ptr,
                k_scale_ptr,
                slot_mapping_ptr,
                stride_proj,
                stride_out,
                stride_q_out,
                stride_cos_sin,
                stride_conv_state,
                stride_slot_d,
                stride_cache_block,
                stride_cache_pos,
                stride_cache_head,
                num_decodes,
                canvas_start,
            )

    @cute.jit
    def _run_v_head(
        self,
        cta_x: Int32,
        tid: Int32,
        proj_ptr: Int64,
        out_ptr: Int64,
        positions_ptr: Int64,
        delayed_state_ptr: Int64,
        slot_d_ptr: Int64,
        value_cache_ptr: Int64,
        v_scale_ptr: Int64,
        slot_mapping_ptr: Int64,
        stride_proj: Int32,
        stride_out: Int32,
        stride_delayed_state: Int32,
        stride_slot_d: Int32,
        stride_cache_block: Int32,
        stride_cache_pos: Int32,
        stride_cache_head: Int32,
        num_decodes: Int32,
        canvas_start: Int32,
    ) -> None:
        v_inv_scale = Float32(1.0)
        if cutlass.const_expr(self.kv_cache and self.fp8_kv):
            v_inv_scale = div_rn_f32(Float32(1.0), ld_global_nc_f32(v_scale_ptr))

        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        total_chunks = num_decodes * Int32(3)
        col_chunk = tid & Int32(15)
        row16 = tid >> Int32(4)
        c_sub = row16 >> Int32(3)
        r_in = row16 & Int32(7)

        for p in cutlass.range_constexpr(self.n_passes):
            ci = Int32(p * self.n_wgs) + c_sub
            g_idx = cta_x * Int32(self.chunks_per_cta) + ci
            if g_idx < total_chunks:
                is_verify = g_idx < num_decodes
                req = Int32(0)
                t_row = Int32(0)
                is_canvas_h0 = Int32(0)
                if is_verify:
                    req = g_idx
                    t_row = req * Int32(8) + r_in
                else:
                    c_rel = g_idx - num_decodes
                    req = c_rel >> Int32(1)
                    half = c_rel & Int32(1)
                    t_row = canvas_start + req * Int32(16) + half * Int32(8) + r_in
                    is_canvas_h0 = Int32(1) if half == Int32(0) else Int32(0)
                start = req * Int32(8)
                row_in = proj_ptr + Int64(t_row) * Int64(stride_proj) * Int64(2)
                vc0, vc1, vc2, vc3 = ld_global_u32x4(
                    row_in + Int64((QK_DIM + col_chunk * Int32(8)) * Int32(2))
                )
                vp_addr = Int64(0)
                if is_verify and r_in == Int32(0):
                    slot = ld_global_i32(
                        slot_d_ptr + Int64(req) * Int64(stride_slot_d) * Int64(4)
                    )
                    slot64 = Int64(slot if slot > Int32(0) else Int32(0))
                    start_pos = Int32(
                        ld_global_i64(positions_ptr + Int64(start) * Int64(8))
                    )
                    v_saved_ring = (start_pos + Int32(self.state_w - 2)) % Int32(
                        self.delayed_w
                    )
                    vp_addr = delayed_state_ptr + (
                        slot64 * Int64(stride_delayed_state)
                        + Int64(v_saved_ring * HALF_V + col_chunk * Int32(8))
                    ) * Int64(2)
                else:
                    src1 = (
                        start
                        if (is_canvas_h0 == Int32(1) and r_in == Int32(0))
                        else (t_row - Int32(1))
                    )
                    vp_addr = proj_ptr + (
                        Int64(src1) * Int64(stride_proj)
                        + Int64(DELAYED_OFF + col_chunk * Int32(8))
                    ) * Int64(2)
                vp0, vp1, vp2, vp3 = ld_global_u32x4(vp_addr)
                row_out = out_ptr + Int64(t_row) * Int64(stride_out) * Int64(2)
                st_global_u32x4(
                    row_out + Int64((QK_DIM + col_chunk * Int32(8)) * Int32(2)),
                    vc0,
                    vc1,
                    vc2,
                    vc3,
                )
                st_global_u32x4(
                    row_out + Int64((DELAYED_OFF + col_chunk * Int32(8)) * Int32(2)),
                    vp0,
                    vp1,
                    vp2,
                    vp3,
                )
                if cutlass.const_expr(self.kv_cache):  # noqa: SIM102
                    if is_verify:
                        cslot = ld_global_i64(
                            slot_mapping_ptr + Int64(t_row) * Int64(8)
                        )
                        self._store_kv_cache_8(
                            value_cache_ptr,
                            v_inv_scale,
                            cslot,
                            Int32(0),
                            col_chunk,
                            vc0,
                            vc1,
                            vc2,
                            vc3,
                            stride_cache_block,
                            stride_cache_pos,
                            stride_cache_head,
                        )
                        self._store_kv_cache_8(
                            value_cache_ptr,
                            v_inv_scale,
                            cslot,
                            Int32(1),
                            col_chunk,
                            vp0,
                            vp1,
                            vp2,
                            vp3,
                            stride_cache_block,
                            stride_cache_pos,
                            stride_cache_head,
                        )

        if cutlass.const_expr(self.commit):
            cute.arch.sync_threads()
            for p in cutlass.range_constexpr(self.n_passes):
                ci = Int32(p * self.n_wgs) + c_sub
                g_idx = cta_x * Int32(self.chunks_per_cta) + ci
                if g_idx < num_decodes:
                    req = g_idx
                    start = req * Int32(8)
                    slot = ld_global_i32(
                        slot_d_ptr + Int64(req) * Int64(stride_slot_d) * Int64(4)
                    )
                    if slot >= Int32(0):
                        start_pos = Int32(
                            ld_global_i64(positions_ptr + Int64(start) * Int64(8))
                        )
                        t_row = start + r_in
                        vd0, vd1, vd2, vd3 = ld_global_u32x4(
                            proj_ptr
                            + (
                                Int64(t_row) * Int64(stride_proj)
                                + Int64(DELAYED_OFF + col_chunk * Int32(8))
                            )
                            * Int64(2)
                        )
                        w_ring = (start_pos + r_in) % Int32(self.delayed_w)
                        dst_del = delayed_state_ptr + (
                            Int64(slot) * Int64(stride_delayed_state)
                            + Int64(w_ring * HALF_V + col_chunk * Int32(8))
                        ) * Int64(2)
                        st_global_u32x4(dst_del, vd0, vd1, vd2, vd3)

    @cute.jit
    def _run_qk_head(
        self,
        cta_x: Int32,
        head: Int32,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        g_mma: Int32,
        q_mma: Int32,
        smem_base: Int32,
        proj_ptr: Int64,
        out_ptr: Int64,
        q_out_ptr: Int64,
        q_rows_ptr: Int64,
        q_scale_ptr: Int64,
        positions_ptr: Int64,
        cos_sin_ptr: Int64,
        wd_ptr: Int64,
        bd_ptr: Int64,
        wg_ptr: Int64,
        bg_ptr: Int64,
        temp_ptr: Int64,
        conv_state_ptr: Int64,
        slot_d_ptr: Int64,
        key_cache_ptr: Int64,
        k_scale_ptr: Int64,
        slot_mapping_ptr: Int64,
        stride_proj: Int32,
        stride_out: Int32,
        stride_q_out: Int32,
        stride_cos_sin: Int32,
        stride_conv_state: Int32,
        stride_slot_d: Int32,
        stride_cache_block: Int32,
        stride_cache_pos: Int32,
        stride_cache_head: Int32,
        num_decodes: Int32,
        canvas_start: Int32,
    ) -> None:
        # 1. PROLOGUE BEFORE griddepcontrol_wait(): cp.async W[head] (64 KB)
        wg_head = wg_ptr + Int64(head) * Int64(2 * HEAD_DIM * HEAD_DIM * 2)
        w_smem_base = smem_base + Int32(self.off_w)
        for ci in cutlass.range_constexpr(self.w_cp_iters):
            idx = Int32(ci * self.threads) + tid
            k_row = idx >> Int32(4)
            c_col = idx & Int32(15)
            swiz_c = c_col ^ (k_row & Int32(7))
            dst_s = w_smem_base + ((k_row << Int32(4)) + swiz_c) * Int32(16)
            cp_async_16(dst_s, wg_head + Int64(idx * Int32(16)))
        cp_async_commit()

        col_chunk = tid & Int32(15)
        row16 = tid >> Int32(4)
        c_sub = row16 >> Int32(3)
        r_in = row16 & Int32(7)
        head_ch_base = head * Int32(HEAD_DIM)

        wd_prev = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
        wd_cur = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
        bd_reg = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
        ch_base = head_ch_base + col_chunk * Int32(8)
        if cutlass.const_expr(not self.wd_fp32):
            wda0, wda1, wda2, wda3 = ld_global_nc_u32x4(
                wd_ptr + Int64(ch_base * Int32(2)) * Int64(2)
            )
            wdb0, wdb1, wdb2, wdb3 = ld_global_nc_u32x4(
                wd_ptr + Int64(ch_base * Int32(2) + Int32(8)) * Int64(2)
            )
            wd_prev[0], wd_cur[0] = unpack_bf16x2(wda0)
            wd_prev[1], wd_cur[1] = unpack_bf16x2(wda1)
            wd_prev[2], wd_cur[2] = unpack_bf16x2(wda2)
            wd_prev[3], wd_cur[3] = unpack_bf16x2(wda3)
            wd_prev[4], wd_cur[4] = unpack_bf16x2(wdb0)
            wd_prev[5], wd_cur[5] = unpack_bf16x2(wdb1)
            wd_prev[6], wd_cur[6] = unpack_bf16x2(wdb2)
            wd_prev[7], wd_cur[7] = unpack_bf16x2(wdb3)
            bd0, bd1, bd2, bd3 = ld_global_nc_u32x4(bd_ptr + Int64(ch_base) * Int64(2))
            bd_reg[0], bd_reg[1] = unpack_bf16x2(bd0)
            bd_reg[2], bd_reg[3] = unpack_bf16x2(bd1)
            bd_reg[4], bd_reg[5] = unpack_bf16x2(bd2)
            bd_reg[6], bd_reg[7] = unpack_bf16x2(bd3)
        else:
            for i in cutlass.range_constexpr(8):
                ch_i = ch_base + Int32(i)
                wd_prev[i] = self._load_static_f32(wd_ptr, ch_i * Int32(2), True)
                wd_cur[i] = self._load_static_f32(
                    wd_ptr, ch_i * Int32(2) + Int32(1), True
                )
                bd_reg[i] = self._load_static_f32(bd_ptr, ch_i, True)

        wg = warp >> Int32(2)
        w_eff = warp & Int32(3)
        tid_in_wg = tid & Int32(127)
        m0 = (w_eff & Int32(1)) + (w_eff >> Int32(1)) * Int32(4)
        m1 = m0 + Int32(2)

        c_m0_lo = m0 * Int32(16) + g_mma
        c_m0_hi = c_m0_lo + Int32(8)
        c_m1_lo = m1 * Int32(16) + g_mma
        c_m1_hi = c_m1_lo + Int32(8)

        bg0_lo = self._load_static_f32(bg_ptr, head_ch_base + c_m0_lo, self.wd_fp32)
        bg0_hi = self._load_static_f32(bg_ptr, head_ch_base + c_m0_hi, self.wd_fp32)
        bg1_lo = self._load_static_f32(bg_ptr, head_ch_base + c_m1_lo, self.wd_fp32)
        bg1_hi = self._load_static_f32(bg_ptr, head_ch_base + c_m1_hi, self.wd_fp32)

        temp_scale = Float32(SQRT_HEAD_DIM)
        if head >= Int32(NUM_Q):
            k_t = self._load_static_f32(temp_ptr, head - Int32(NUM_Q), self.k_temp_fp32)
            temp_scale = Float32(SQRT_HEAD_DIM) * k_t

        q_inv_scale = Float32(1.0)
        if cutlass.const_expr(self.pack_q and self.fp8_q):  # noqa: SIM102
            if head < Int32(NUM_Q):
                q_inv_scale = div_rn_f32(Float32(1.0), ld_global_nc_f32(q_scale_ptr))
        k_inv_scale = Float32(1.0)
        if cutlass.const_expr(self.kv_cache and self.fp8_kv):  # noqa: SIM102
            if head >= Int32(NUM_Q):
                k_inv_scale = div_rn_f32(Float32(1.0), ld_global_nc_f32(k_scale_ptr))

        # 2. PDL WAIT & EARLY DEPENDENT LAUNCH
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        d_smem_base = smem_base + Int32(self.off_d)
        x0_smem_base = smem_base + Int32(self.off_x0)
        out_smem_base = smem_base + Int32(self.off_out)
        res_smem_base = smem_base + Int32(self.off_res)
        norm_smem_base = smem_base + Int32(self.off_norm)
        pos_smem_base = smem_base + Int32(self.off_pos)
        qrow_smem_base = smem_base + Int32(self.off_qrow)
        slot_smem_base = smem_base + Int32(self.off_slot)

        total_chunks = num_decodes * Int32(3)

        # Step A + B: Load X_smem (10 rows/chunk), compute Res_smem, cache metadata
        for p in cutlass.range_constexpr(self.n_passes):
            ci = Int32(p * self.n_wgs) + c_sub
            g_idx = cta_x * Int32(self.chunks_per_cta) + ci
            if g_idx < total_chunks:
                is_verify = g_idx < num_decodes
                req = Int32(0)
                row_base = Int32(0)
                is_canvas_h0 = Int32(0)
                if is_verify:
                    req = g_idx
                    row_base = req * Int32(8)
                else:
                    c_rel = g_idx - num_decodes
                    req = c_rel >> Int32(1)
                    half = c_rel & Int32(1)
                    row_base = canvas_start + req * Int32(16) + half * Int32(8)
                    is_canvas_h0 = Int32(1) if half == Int32(0) else Int32(0)
                start = req * Int32(8)
                t_row = row_base + r_in
                t_all = ci * Int32(8) + r_in
                slot = ld_global_i32(
                    slot_d_ptr + Int64(req) * Int64(stride_slot_d) * Int64(4)
                )
                start_pos = Int32(
                    ld_global_i64(positions_ptr + Int64(start) * Int64(8))
                )

                row_base_g = proj_ptr + Int64(t_row) * Int64(stride_proj) * Int64(2)
                x0w0, x0w1, x0w2, x0w3 = ld_global_u32x4(
                    row_base_g + Int64(ch_base * Int32(2))
                )
                x_chunk_s = x0_smem_base + ci * Int32(self.x0_chunk_bytes)
                st_shared_u32x4(
                    x_chunk_s + ((r_in + Int32(2)) * Int32(16) + col_chunk) * Int32(16),
                    x0w0,
                    x0w1,
                    x0w2,
                    x0w3,
                )

                xf0, xf1 = unpack_bf16x2(x0w0)
                xf2, xf3 = unpack_bf16x2(x0w1)
                xf4, xf5 = unpack_bf16x2(x0w2)
                xf6, xf7 = unpack_bf16x2(x0w3)
                r0 = Float32(0.0)
                r1 = Float32(0.0)
                r2 = Float32(0.0)
                r3 = Float32(0.0)
                r4 = Float32(0.0)
                r5 = Float32(0.0)
                r6 = Float32(0.0)
                r7 = Float32(0.0)
                if head < Int32(NUM_Q):
                    k_off = (Int32(NUM_Q) + (head // Int32(GROUP))) * Int32(
                        HEAD_DIM
                    ) + col_chunk * Int32(8)
                    kw0, kw1, kw2, kw3 = ld_global_u32x4(
                        row_base_g + Int64(k_off * Int32(2))
                    )
                    kf0, kf1 = unpack_bf16x2(kw0)
                    kf2, kf3 = unpack_bf16x2(kw1)
                    kf4, kf5 = unpack_bf16x2(kw2)
                    kf6, kf7 = unpack_bf16x2(kw3)
                    r0 = Float32(0.5) * (xf0 + kf0)
                    r1 = Float32(0.5) * (xf1 + kf1)
                    r2 = Float32(0.5) * (xf2 + kf2)
                    r3 = Float32(0.5) * (xf3 + kf3)
                    r4 = Float32(0.5) * (xf4 + kf4)
                    r5 = Float32(0.5) * (xf5 + kf5)
                    r6 = Float32(0.5) * (xf6 + kf6)
                    r7 = Float32(0.5) * (xf7 + kf7)
                else:
                    a0 = Float32(0.0)
                    a1 = Float32(0.0)
                    a2 = Float32(0.0)
                    a3 = Float32(0.0)
                    a4 = Float32(0.0)
                    a5 = Float32(0.0)
                    a6 = Float32(0.0)
                    a7 = Float32(0.0)
                    q_grp_base = (head - Int32(NUM_Q)) * Int32(GROUP) * Int32(
                        HEAD_DIM
                    ) + col_chunk * Int32(8)
                    for gi in cutlass.range_constexpr(GROUP):
                        q_off = q_grp_base + Int32(gi * HEAD_DIM)
                        qw0, qw1, qw2, qw3 = ld_global_u32x4(
                            row_base_g + Int64(q_off * Int32(2))
                        )
                        qf0, qf1 = unpack_bf16x2(qw0)
                        qf2, qf3 = unpack_bf16x2(qw1)
                        qf4, qf5 = unpack_bf16x2(qw2)
                        qf6, qf7 = unpack_bf16x2(qw3)
                        a0 = a0 + qf0
                        a1 = a1 + qf1
                        a2 = a2 + qf2
                        a3 = a3 + qf3
                        a4 = a4 + qf4
                        a5 = a5 + qf5
                        a6 = a6 + qf6
                        a7 = a7 + qf7
                    inv_g = Float32(1.0 / float(GROUP))
                    r0 = Float32(0.5) * fma_f32(a0, inv_g, xf0)
                    r1 = Float32(0.5) * fma_f32(a1, inv_g, xf1)
                    r2 = Float32(0.5) * fma_f32(a2, inv_g, xf2)
                    r3 = Float32(0.5) * fma_f32(a3, inv_g, xf3)
                    r4 = Float32(0.5) * fma_f32(a4, inv_g, xf4)
                    r5 = Float32(0.5) * fma_f32(a5, inv_g, xf5)
                    r6 = Float32(0.5) * fma_f32(a6, inv_g, xf6)
                    r7 = Float32(0.5) * fma_f32(a7, inv_g, xf7)
                res_dst = (
                    res_smem_base
                    + ci * Int32(self.res_chunk_bytes)
                    + (r_in * Int32(RES_STRIDE_F32) + col_chunk * Int32(8)) * Int32(4)
                )
                st_shared_f32x4(res_dst, r0, r1, r2, r3)
                st_shared_f32x4(res_dst + Int32(16), r4, r5, r6, r7)

                if col_chunk == Int32(0):
                    st_shared_i64(
                        pos_smem_base + t_all * Int32(8),
                        ld_global_i64(positions_ptr + Int64(t_row) * Int64(8)),
                    )
                    if cutlass.const_expr(self.pack_q):  # noqa: SIM102
                        if head < Int32(NUM_Q):
                            st_shared_i64(
                                qrow_smem_base + t_all * Int32(8),
                                ld_global_i64(q_rows_ptr + Int64(t_row) * Int64(8)),
                            )
                    if cutlass.const_expr(self.kv_cache):  # noqa: SIM102
                        if head >= Int32(NUM_Q):
                            cslot = (
                                ld_global_i64(
                                    slot_mapping_ptr + Int64(t_row) * Int64(8)
                                )
                                if is_verify
                                else Int64(-1)
                            )
                            st_shared_i64(slot_smem_base + t_all * Int32(8), cslot)

                if r_in < Int32(2):
                    hw0 = Uint32(0)
                    hw1 = Uint32(0)
                    hw2 = Uint32(0)
                    hw3 = Uint32(0)
                    if is_verify:
                        dist = Int32(2) - r_in
                        if slot >= Int32(0):
                            ring = (start_pos + Int32(self.state_w) - dist) % Int32(
                                self.state_w
                            )
                            cs_addr = conv_state_ptr + (
                                Int64(slot) * Int64(stride_conv_state)
                                + Int64(ring * QK_DIM + ch_base)
                            ) * Int64(2)
                            hw0, hw1, hw2, hw3 = ld_global_u32x4(cs_addr)
                    elif is_canvas_h0 == Int32(1):
                        if r_in == Int32(0):
                            if slot >= Int32(0):
                                ring = (start_pos + Int32(self.state_w - 1)) % Int32(
                                    self.state_w
                                )
                                cs_addr = conv_state_ptr + (
                                    Int64(slot) * Int64(stride_conv_state)
                                    + Int64(ring * QK_DIM + ch_base)
                                ) * Int64(2)
                                hw0, hw1, hw2, hw3 = ld_global_u32x4(cs_addr)
                        else:
                            hw0, hw1, hw2, hw3 = ld_global_u32x4(
                                proj_ptr
                                + (Int64(start) * Int64(stride_proj) + Int64(ch_base))
                                * Int64(2)
                            )
                    else:
                        src_r = row_base - Int32(2) + r_in
                        hw0, hw1, hw2, hw3 = ld_global_u32x4(
                            proj_ptr
                            + (Int64(src_r) * Int64(stride_proj) + Int64(ch_base))
                            * Int64(2)
                        )
                    st_shared_u32x4(
                        x_chunk_s + (r_in * Int32(16) + col_chunk) * Int32(16),
                        hw0,
                        hw1,
                        hw2,
                        hw3,
                    )

        # BARRIER #1: X_smem complete & all conv_state reads finished
        cute.arch.sync_threads()

        # Step C: Depthwise Conv (9 rows/chunk -> D_smem, XOR-swizzled) + State Commit
        for p in cutlass.range_constexpr(self.n_passes):
            ci = Int32(p * self.n_wgs) + c_sub
            g_idx = cta_x * Int32(self.chunks_per_cta) + ci
            if g_idx < total_chunks:
                x_chunk_s = x0_smem_base + ci * Int32(self.x0_chunk_bytes)
                d_chunk_s = d_smem_base + ci * Int32(self.d_chunk_bytes)

                if cutlass.const_expr(self.commit):  # noqa: SIM102
                    if g_idx < num_decodes:
                        req = g_idx
                        slot = ld_global_i32(
                            slot_d_ptr + Int64(req) * Int64(stride_slot_d) * Int64(4)
                        )
                        if slot >= Int32(0):
                            start_pos = Int32(
                                ld_global_i64(
                                    positions_ptr + Int64(req * Int32(8)) * Int64(8)
                                )
                            )
                            cw0, cw1, cw2, cw3 = ld_shared_u32x4(
                                x_chunk_s
                                + ((r_in + Int32(2)) * Int32(16) + col_chunk)
                                * Int32(16)
                            )
                            w_ring = (start_pos + r_in) % Int32(self.state_w)
                            cs_dst = conv_state_ptr + (
                                Int64(slot) * Int64(stride_conv_state)
                                + Int64(w_ring * QK_DIM + ch_base)
                            ) * Int64(2)
                            st_global_u32x4(cs_dst, cw0, cw1, cw2, cw3)

                pw0, pw1, pw2, pw3 = ld_shared_u32x4(
                    x_chunk_s + (r_in * Int32(16) + col_chunk) * Int32(16)
                )
                cw0, cw1, cw2, cw3 = ld_shared_u32x4(
                    x_chunk_s + ((r_in + Int32(1)) * Int32(16) + col_chunk) * Int32(16)
                )
                pf0, pf1 = unpack_bf16x2(pw0)
                pf2, pf3 = unpack_bf16x2(pw1)
                pf4, pf5 = unpack_bf16x2(pw2)
                pf6, pf7 = unpack_bf16x2(pw3)
                cf0, cf1 = unpack_bf16x2(cw0)
                cf2, cf3 = unpack_bf16x2(cw1)
                cf4, cf5 = unpack_bf16x2(cw2)
                cf6, cf7 = unpack_bf16x2(cw3)

                dw0 = pack_bf16x2(
                    fma_f32(cf0, wd_cur[0], fma_f32(pf0, wd_prev[0], bd_reg[0])),
                    fma_f32(cf1, wd_cur[1], fma_f32(pf1, wd_prev[1], bd_reg[1])),
                )
                dw1 = pack_bf16x2(
                    fma_f32(cf2, wd_cur[2], fma_f32(pf2, wd_prev[2], bd_reg[2])),
                    fma_f32(cf3, wd_cur[3], fma_f32(pf3, wd_prev[3], bd_reg[3])),
                )
                dw2 = pack_bf16x2(
                    fma_f32(cf4, wd_cur[4], fma_f32(pf4, wd_prev[4], bd_reg[4])),
                    fma_f32(cf5, wd_cur[5], fma_f32(pf5, wd_prev[5], bd_reg[5])),
                )
                dw3 = pack_bf16x2(
                    fma_f32(cf6, wd_cur[6], fma_f32(pf6, wd_prev[6], bd_reg[6])),
                    fma_f32(cf7, wd_cur[7], fma_f32(pf7, wd_prev[7], bd_reg[7])),
                )
                swiz_c = col_chunk ^ (r_in & Int32(7))
                st_shared_u32x4(
                    d_chunk_s + (r_in * Int32(16) + swiz_c) * Int32(16),
                    dw0,
                    dw1,
                    dw2,
                    dw3,
                )

                if r_in == Int32(7):
                    nw0, nw1, nw2, nw3 = ld_shared_u32x4(
                        x_chunk_s + (Int32(9) * Int32(16) + col_chunk) * Int32(16)
                    )
                    nf0, nf1 = unpack_bf16x2(nw0)
                    nf2, nf3 = unpack_bf16x2(nw1)
                    nf4, nf5 = unpack_bf16x2(nw2)
                    nf6, nf7 = unpack_bf16x2(nw3)
                    dw0_8 = pack_bf16x2(
                        fma_f32(nf0, wd_cur[0], fma_f32(cf0, wd_prev[0], bd_reg[0])),
                        fma_f32(nf1, wd_cur[1], fma_f32(cf1, wd_prev[1], bd_reg[1])),
                    )
                    dw1_8 = pack_bf16x2(
                        fma_f32(nf2, wd_cur[2], fma_f32(cf2, wd_prev[2], bd_reg[2])),
                        fma_f32(nf3, wd_cur[3], fma_f32(cf3, wd_prev[3], bd_reg[3])),
                    )
                    dw2_8 = pack_bf16x2(
                        fma_f32(nf4, wd_cur[4], fma_f32(cf4, wd_prev[4], bd_reg[4])),
                        fma_f32(nf5, wd_cur[5], fma_f32(cf5, wd_prev[5], bd_reg[5])),
                    )
                    dw3_8 = pack_bf16x2(
                        fma_f32(nf6, wd_cur[6], fma_f32(cf6, wd_prev[6], bd_reg[6])),
                        fma_f32(nf7, wd_cur[7], fma_f32(cf7, wd_prev[7], bd_reg[7])),
                    )
                    st_shared_u32x4(
                        d_chunk_s + (Int32(8) * Int32(16) + col_chunk) * Int32(16),
                        dw0_8,
                        dw1_8,
                        dw2_8,
                        dw3_8,
                    )

        # BARRIER #2: W_smem (cp.async) AND D_smem ready! (X_smem dead -> Out_smem)
        cp_async_wait_all()
        cute.arch.sync_threads()

        # Step D: Grouped Conv MMA (N-split across 2 warp-groups, full K=256)
        mat_idx = lane >> Int32(3)
        k_off_ldm = (lane & Int32(7)) + (mat_idx >> Int32(1)) * Int32(8)
        n_sub_ldm = mat_idx & Int32(1)
        n_chunk_m0 = m0 * Int32(2) + n_sub_ldm
        n_chunk_m1 = m1 * Int32(2) + n_sub_ldm

        b_lane_row = lane & Int32(7)
        b_lane_ksub = (lane >> Int32(3)) & Int32(1)
        b_lane_ntile = lane >> Int32(4)

        ci_base = wg * Int32(self.chunks_per_wg)
        d_wg_base = d_smem_base + ci_base * Int32(self.d_chunk_bytes)

        acc = cute.make_rmem_tensor(
            cute.make_layout((2, self.chunks_per_wg, 4)), Float32
        )
        for mi in cutlass.range_constexpr(2):
            for ni in cutlass.range_constexpr(self.chunks_per_wg):
                for fi in cutlass.range_constexpr(4):
                    acc[mi, ni, fi] = Float32(0.0)

        for tap in cutlass.range_constexpr(2):
            tap_k_base = Int32(tap * HEAD_DIM)
            b_row = b_lane_row + Int32(tap)
            b_swiz_row = b_row & Int32(7)
            for ks in cutlass.range_constexpr(HEAD_DIM // 16):
                k_cur = tap_k_base + Int32(ks * 16) + k_off_ldm
                k_swiz = k_cur & Int32(7)
                a0_addr = w_smem_base + (
                    (k_cur << Int32(4)) + (n_chunk_m0 ^ k_swiz)
                ) * Int32(16)
                a1_addr = w_smem_base + (
                    (k_cur << Int32(4)) + (n_chunk_m1 ^ k_swiz)
                ) * Int32(16)
                a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4_trans(a0_addr)
                a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4_trans(a1_addr)
                k_chunk = Int32(ks * 2) + b_lane_ksub

                if cutlass.const_expr(self.chunks_per_wg == 1):
                    b0_addr = d_wg_base + (
                        (b_row << Int32(4)) + (k_chunk ^ b_swiz_row)
                    ) * Int32(16)
                    b0_0, b0_1 = ldmatrix_x2(b0_addr)
                    d0, d1, d2, d3 = mma_m16n8k16_bf16(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        b0_0,
                        b0_1,
                        acc[0, 0, 0],
                        acc[0, 0, 1],
                        acc[0, 0, 2],
                        acc[0, 0, 3],
                    )
                    acc[0, 0, 0], acc[0, 0, 1], acc[0, 0, 2], acc[0, 0, 3] = (
                        d0,
                        d1,
                        d2,
                        d3,
                    )
                    d0, d1, d2, d3 = mma_m16n8k16_bf16(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        b0_0,
                        b0_1,
                        acc[1, 0, 0],
                        acc[1, 0, 1],
                        acc[1, 0, 2],
                        acc[1, 0, 3],
                    )
                    acc[1, 0, 0], acc[1, 0, 1], acc[1, 0, 2], acc[1, 0, 3] = (
                        d0,
                        d1,
                        d2,
                        d3,
                    )
                else:
                    # chunks_per_wg in {2, 4}: 2 N-tiles per ldmatrix.x4 + W reuse!
                    for nb in cutlass.range_constexpr(self.chunks_per_wg // 2):
                        n0: cutlass.Constexpr = nb * 2
                        n1: cutlass.Constexpr = nb * 2 + 1
                        b_addr = (
                            d_wg_base
                            + (Int32(n0) + b_lane_ntile) * Int32(self.d_chunk_bytes)
                            + ((b_row << Int32(4)) + (k_chunk ^ b_swiz_row)) * Int32(16)
                        )
                        b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(b_addr)
                        d0, d1, d2, d3 = mma_m16n8k16_bf16(
                            a0_0,
                            a0_1,
                            a0_2,
                            a0_3,
                            b0_0,
                            b0_1,
                            acc[0, n0, 0],
                            acc[0, n0, 1],
                            acc[0, n0, 2],
                            acc[0, n0, 3],
                        )
                        acc[0, n0, 0], acc[0, n0, 1], acc[0, n0, 2], acc[0, n0, 3] = (
                            d0,
                            d1,
                            d2,
                            d3,
                        )
                        d0, d1, d2, d3 = mma_m16n8k16_bf16(
                            a1_0,
                            a1_1,
                            a1_2,
                            a1_3,
                            b0_0,
                            b0_1,
                            acc[1, n0, 0],
                            acc[1, n0, 1],
                            acc[1, n0, 2],
                            acc[1, n0, 3],
                        )
                        acc[1, n0, 0], acc[1, n0, 1], acc[1, n0, 2], acc[1, n0, 3] = (
                            d0,
                            d1,
                            d2,
                            d3,
                        )
                        d0, d1, d2, d3 = mma_m16n8k16_bf16(
                            a0_0,
                            a0_1,
                            a0_2,
                            a0_3,
                            b1_0,
                            b1_1,
                            acc[0, n1, 0],
                            acc[0, n1, 1],
                            acc[0, n1, 2],
                            acc[0, n1, 3],
                        )
                        acc[0, n1, 0], acc[0, n1, 1], acc[0, n1, 2], acc[0, n1, 3] = (
                            d0,
                            d1,
                            d2,
                            d3,
                        )
                        d0, d1, d2, d3 = mma_m16n8k16_bf16(
                            a1_0,
                            a1_1,
                            a1_2,
                            a1_3,
                            b1_0,
                            b1_1,
                            acc[1, n1, 0],
                            acc[1, n1, 1],
                            acc[1, n1, 2],
                            acc[1, n1, 3],
                        )
                        acc[1, n1, 0], acc[1, n1, 1], acc[1, n1, 2], acc[1, n1, 3] = (
                            d0,
                            d1,
                            d2,
                            d3,
                        )

        # Step E: Independent Warp-Group Epilogue
        norm_wg_base = norm_smem_base + wg * Int32(128)
        t0 = q_mma * Int32(2)
        t1 = t0 + Int32(1)
        st_row8 = tid_in_wg >> Int32(4)
        st_col16 = tid_in_wg & Int32(15)

        for s in cutlass.range_constexpr(self.chunks_per_wg):
            ci = ci_base + Int32(s)
            g_idx = cta_x * Int32(self.chunks_per_cta) + ci
            if g_idx < total_chunks:
                res_c_base = res_smem_base + ci * Int32(self.res_chunk_bytes)
                out_c_base = out_smem_base + wg * Int32(self.out_chunk_bytes)
                _ = d_smem_base + ci * Int32(self.d_chunk_bytes)
                rb0 = res_c_base + t0 * Int32(RES_STRIDE_F32 * 4)
                rb1 = res_c_base + t1 * Int32(RES_STRIDE_F32 * 4)

                y00 = acc[0, s, 0] + bg0_lo + ld_shared_f32(rb0 + c_m0_lo * Int32(4))
                y01 = acc[0, s, 1] + bg0_lo + ld_shared_f32(rb1 + c_m0_lo * Int32(4))
                y02 = acc[0, s, 2] + bg0_hi + ld_shared_f32(rb0 + c_m0_hi * Int32(4))
                y03 = acc[0, s, 3] + bg0_hi + ld_shared_f32(rb1 + c_m0_hi * Int32(4))
                y10 = acc[1, s, 0] + bg1_lo + ld_shared_f32(rb0 + c_m1_lo * Int32(4))
                y11 = acc[1, s, 1] + bg1_lo + ld_shared_f32(rb1 + c_m1_lo * Int32(4))
                y12 = acc[1, s, 2] + bg1_hi + ld_shared_f32(rb0 + c_m1_hi * Int32(4))
                y13 = acc[1, s, 3] + bg1_hi + ld_shared_f32(rb1 + c_m1_hi * Int32(4))

                sq0 = y00 * y00 + y02 * y02 + y10 * y10 + y12 * y12
                sq1 = y01 * y01 + y03 * y03 + y11 * y11 + y13 * y13
                sq0 = sq0 + cute.arch.shuffle_sync_bfly(sq0, 4)
                sq0 = sq0 + cute.arch.shuffle_sync_bfly(sq0, 8)
                sq0 = sq0 + cute.arch.shuffle_sync_bfly(sq0, 16)
                sq1 = sq1 + cute.arch.shuffle_sync_bfly(sq1, 4)
                sq1 = sq1 + cute.arch.shuffle_sync_bfly(sq1, 8)
                sq1 = sq1 + cute.arch.shuffle_sync_bfly(sq1, 16)

                if g_mma == Int32(0):
                    st_shared_f32(
                        norm_wg_base + (w_eff * Int32(8) + t0) * Int32(4), sq0
                    )
                    st_shared_f32(
                        norm_wg_base + (w_eff * Int32(8) + t1) * Int32(4), sq1
                    )
                if cutlass.const_expr(self.n_wgs == 1):
                    cute.arch.sync_threads()
                else:
                    if wg == Int32(0):
                        bar_sync(1, 128)
                    else:
                        bar_sync(2, 128)

                tot0 = (
                    ld_shared_f32(norm_wg_base + t0 * Int32(4))
                    + ld_shared_f32(norm_wg_base + (Int32(8) + t0) * Int32(4))
                    + ld_shared_f32(norm_wg_base + (Int32(16) + t0) * Int32(4))
                    + ld_shared_f32(norm_wg_base + (Int32(24) + t0) * Int32(4))
                )
                tot1 = (
                    ld_shared_f32(norm_wg_base + t1 * Int32(4))
                    + ld_shared_f32(norm_wg_base + (Int32(8) + t1) * Int32(4))
                    + ld_shared_f32(norm_wg_base + (Int32(16) + t1) * Int32(4))
                    + ld_shared_f32(norm_wg_base + (Int32(24) + t1) * Int32(4))
                )
                rms0 = sqrt_rn_f32(tot0)
                rms1 = sqrt_rn_f32(tot1)
                eps = Float32(1e-12)
                rms0 = rms0 if rms0 > eps else eps
                rms1 = rms1 if rms1 > eps else eps
                inv0 = div_rn_f32(temp_scale, rms0)
                inv1 = div_rn_f32(temp_scale, rms1)

                y00 = y00 * inv0
                y02 = y02 * inv0
                y10 = y10 * inv0
                y12 = y12 * inv0
                y01 = y01 * inv1
                y03 = y03 * inv1
                y11 = y11 * inv1
                y13 = y13 * inv1

                if w_eff < Int32(2):
                    pos0 = ld_shared_i64(
                        pos_smem_base + (ci * Int32(8) + t0) * Int32(8)
                    )
                    pos1 = ld_shared_i64(
                        pos_smem_base + (ci * Int32(8) + t1) * Int32(8)
                    )
                    cs_base0 = pos0 * Int64(stride_cos_sin)
                    cs_base1 = pos1 * Int64(stride_cos_sin)
                    c0_lo = self._load_cos_sin(cos_sin_ptr, cs_base0 + Int64(c_m0_lo))
                    s0_lo = self._load_cos_sin(
                        cos_sin_ptr, cs_base0 + Int64(HALF_ROT) + Int64(c_m0_lo)
                    )
                    c0_hi = self._load_cos_sin(cos_sin_ptr, cs_base0 + Int64(c_m0_hi))
                    s0_hi = self._load_cos_sin(
                        cos_sin_ptr, cs_base0 + Int64(HALF_ROT) + Int64(c_m0_hi)
                    )
                    c1_lo = self._load_cos_sin(cos_sin_ptr, cs_base1 + Int64(c_m0_lo))
                    s1_lo = self._load_cos_sin(
                        cos_sin_ptr, cs_base1 + Int64(HALF_ROT) + Int64(c_m0_lo)
                    )
                    c1_hi = self._load_cos_sin(cos_sin_ptr, cs_base1 + Int64(c_m0_hi))
                    s1_hi = self._load_cos_sin(
                        cos_sin_ptr, cs_base1 + Int64(HALF_ROT) + Int64(c_m0_hi)
                    )
                    r00 = fma_f32(y00, c0_lo, -(y10 * s0_lo))
                    r10 = fma_f32(y10, c0_lo, y00 * s0_lo)
                    r02 = fma_f32(y02, c0_hi, -(y12 * s0_hi))
                    r12 = fma_f32(y12, c0_hi, y02 * s0_hi)
                    r01 = fma_f32(y01, c1_lo, -(y11 * s1_lo))
                    r11 = fma_f32(y11, c1_lo, y01 * s1_lo)
                    r03 = fma_f32(y03, c1_hi, -(y13 * s1_hi))
                    r13 = fma_f32(y13, c1_hi, y03 * s1_hi)
                    y00, y10, y02, y12 = r00, r10, r02, r12
                    y01, y11, y03, y13 = r01, r11, r03, r13

                ob0 = out_c_base + t0 * Int32(OUT_STRIDE_BF16 * 2)
                ob1 = out_c_base + t1 * Int32(OUT_STRIDE_BF16 * 2)
                st_shared_bf16(ob0 + c_m0_lo * Int32(2), y00)
                st_shared_bf16(ob1 + c_m0_lo * Int32(2), y01)
                st_shared_bf16(ob0 + c_m0_hi * Int32(2), y02)
                st_shared_bf16(ob1 + c_m0_hi * Int32(2), y03)
                st_shared_bf16(ob0 + c_m1_lo * Int32(2), y10)
                st_shared_bf16(ob1 + c_m1_lo * Int32(2), y11)
                st_shared_bf16(ob0 + c_m1_hi * Int32(2), y12)
                st_shared_bf16(ob1 + c_m1_hi * Int32(2), y13)

                if cutlass.const_expr(self.n_wgs == 1):
                    cute.arch.sync_threads()
                else:
                    if wg == Int32(0):
                        bar_sync(1, 128)
                    else:
                        bar_sync(2, 128)

                w0, w1, w2, w3 = ld_shared_u32x4(
                    out_c_base
                    + (st_row8 * Int32(OUT_STRIDE_BF16) + st_col16 * Int32(8))
                    * Int32(2)
                )
                t_all_st = ci * Int32(8) + st_row8
                t_row_st = Int32(0)
                if g_idx < num_decodes:
                    t_row_st = g_idx * Int32(8) + st_row8
                else:
                    c_rel = g_idx - num_decodes
                    req_st = c_rel >> Int32(1)
                    half_st = c_rel & Int32(1)
                    t_row_st = (
                        canvas_start + req_st * Int32(16) + half_st * Int32(8) + st_row8
                    )
                if cutlass.const_expr(self.pack_q):
                    if head < Int32(NUM_Q):
                        q_row = ld_shared_i64(qrow_smem_base + t_all_st * Int32(8))
                        q_elem = q_row * Int64(stride_q_out) + Int64(
                            head_ch_base + st_col16 * Int32(8)
                        )
                        if cutlass.const_expr(self.fp8_q):
                            f0, f1 = unpack_bf16x2(w0)
                            f2, f3 = unpack_bf16x2(w1)
                            f4, f5 = unpack_bf16x2(w2)
                            f6, f7 = unpack_bf16x2(w3)
                            p0 = pack_fp8x4(
                                f0 * q_inv_scale,
                                f1 * q_inv_scale,
                                f2 * q_inv_scale,
                                f3 * q_inv_scale,
                            )
                            p1 = pack_fp8x4(
                                f4 * q_inv_scale,
                                f5 * q_inv_scale,
                                f6 * q_inv_scale,
                                f7 * q_inv_scale,
                            )
                            st_global_u32x2(q_out_ptr + q_elem, p0, p1)
                        else:
                            st_global_u32x4(
                                q_out_ptr + q_elem * Int64(2), w0, w1, w2, w3
                            )
                    else:
                        dst_g = out_ptr + (
                            Int64(t_row_st) * Int64(stride_out)
                            + Int64(head_ch_base + st_col16 * Int32(8))
                        ) * Int64(2)
                        st_global_u32x4(dst_g, w0, w1, w2, w3)
                        if cutlass.const_expr(self.kv_cache):
                            cslot = ld_shared_i64(slot_smem_base + t_all_st * Int32(8))
                            self._store_kv_cache_8(
                                key_cache_ptr,
                                k_inv_scale,
                                cslot,
                                head - Int32(NUM_Q),
                                st_col16,
                                w0,
                                w1,
                                w2,
                                w3,
                                stride_cache_block,
                                stride_cache_pos,
                                stride_cache_head,
                            )
                else:
                    dst_g = out_ptr + (
                        Int64(t_row_st) * Int64(stride_out)
                        + Int64(head_ch_base + st_col16 * Int32(8))
                    ) * Int64(2)
                    st_global_u32x4(dst_g, w0, w1, w2, w3)
                    if cutlass.const_expr(self.kv_cache):  # noqa: SIM102
                        if head >= Int32(NUM_Q):
                            cslot = ld_shared_i64(slot_smem_base + t_all_st * Int32(8))
                            self._store_kv_cache_8(
                                key_cache_ptr,
                                k_inv_scale,
                                cslot,
                                head - Int32(NUM_Q),
                                st_col16,
                                w0,
                                w1,
                                w2,
                                w3,
                                stride_cache_block,
                                stride_cache_pos,
                                stride_cache_head,
                            )


# ---------------------------------------------------------------------------
# High-Throughput 8-Warp N-Split Tile Kernel for TF (BLOCK_T in {16, 32})
# ---------------------------------------------------------------------------


class ZayaCcaTfTileKernel:
    """High-occupancy 8-warp N-split TF CCA QKV kernel (`block_t` in {16, 32}).

    Tiles all `num_decodes * decode_rows` tokens uniformly across CTAs of
    `block_t` rows (zero wasted MMA columns even for `decode_rows = 17`!):
    - 64 KB XOR-swizzled `W_smem` loaded ONCE via `cp.async` before PDL wait.
    - 2 warp-groups (warps 0..3 and 4..7) split `block_t` in half:
      - `block_t = 16`: 1 N-tile (8 rows) per warp-group (`ldmatrix.x2`).
      - `block_t = 32`: 2 N-tiles (16 rows) per warp-group (`ldmatrix.x4`,
        reusing W fragments across both N-tiles and `W_smem` across 2 requests).
    - Zero tap-split SMEM reduction and 2x parallel epilogue throughput.
    - `Out_smem` reuses each warp-group's own `Res_smem` slice after its
      128-thread `bar_sync` -> total SMEM <= 97.5 KB (2 CTAs/SM on B200).
    - When `commit=True`, requires `block_t % decode_rows == 0` and
      `state_w > decode_rows` so every request is wholly owned by one CTA.
    """

    def __init__(
        self,
        *,
        block_t: int = 16,
        decode_rows: int = 16,
        state_w: int = 17,
        kv_cache: bool = False,
        cache_block_size: int = 64,
        commit: bool = True,
        enable_pdl: bool = True,
        cos_sin_bf16: bool = False,
        wd_fp32: bool = False,
        k_temp_fp32: bool = False,
    ):
        assert block_t in (16, 32)
        assert decode_rows >= 1
        if commit:
            assert block_t % decode_rows == 0, (
                f"in-place commit requires block_t ({block_t}) % "
                f"decode_rows ({decode_rows}) == 0"
            )
            assert state_w > decode_rows, (
                f"in-place commit requires state_w ({state_w}) > "
                f"decode_rows ({decode_rows})"
            )
        self.block_t = block_t
        self.decode_rows = decode_rows
        self.n_tiles_wg = block_t // 16  # 1 for block_t=16, 2 for block_t=32
        self.num_warps = 8
        self.threads = 256
        self.state_w = state_w
        self.delayed_w = state_w - 1
        self.kv_cache = kv_cache
        self.cache_block_size = cache_block_size
        self.commit = commit
        self.enable_pdl = enable_pdl
        self.cos_sin_bf16 = cos_sin_bf16
        self.wd_fp32 = wd_fp32
        self.k_temp_fp32 = k_temp_fp32

        # Shared memory layout (all 16B aligned):
        # 1. W_smem: [256, 128] bf16 = 65536 B (XOR-swizzled)
        self.off_w = 0
        self.bytes_w = 2 * HEAD_DIM * HEAD_DIM * 2
        # 2. D_smem: [2 * block_t, 128] bf16 (XOR-swizzled; tap0 then tap1)
        self.off_d = self.off_w + self.bytes_w
        self.bytes_d = 2 * block_t * HEAD_DIM * 2
        # 3. Res_smem: [block_t, RES_STRIDE_F32] f32 (also holds Out bf16 after
        #    per-warp-group bar_sync at row stride RES_STRIDE_F32 * 4 = 528 B)
        self.off_res = self.off_d + self.bytes_d
        self.bytes_res = block_t * RES_STRIDE_F32 * 4
        # 4. Norm_smem: [block_t, 4] f32
        self.off_norm = self.off_res + self.bytes_res
        self.bytes_norm = block_t * 4 * 4
        # 5. Pos_smem: [block_t] i64
        self.off_pos = self.off_norm + self.bytes_norm
        self.bytes_pos = block_t * 8

        total = self.off_pos + self.bytes_pos
        self.smem_bytes = (total + 255) & ~255

    @cute.jit
    def __call__(
        self,
        proj_ptr: Int64,
        out_ptr: Int64,
        positions_ptr: Int64,
        cos_sin_ptr: Int64,
        wd_ptr: Int64,
        bd_ptr: Int64,
        wg_ptr: Int64,
        bg_ptr: Int64,
        temp_ptr: Int64,
        conv_state_ptr: Int64,
        delayed_state_ptr: Int64,
        slot_d_ptr: Int64,
        key_cache_ptr: Int64,
        value_cache_ptr: Int64,
        slot_mapping_ptr: Int64,
        stride_proj: Int32,
        stride_out: Int32,
        stride_cos_sin: Int32,
        stride_conv_state: Int32,
        stride_delayed_state: Int32,
        stride_slot_d: Int32,
        stride_cache_block: Int32,
        stride_cache_pos: Int32,
        stride_cache_head: Int32,
        num_decodes: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            proj_ptr,
            out_ptr,
            positions_ptr,
            cos_sin_ptr,
            wd_ptr,
            bd_ptr,
            wg_ptr,
            bg_ptr,
            temp_ptr,
            conv_state_ptr,
            delayed_state_ptr,
            slot_d_ptr,
            key_cache_ptr,
            value_cache_ptr,
            slot_mapping_ptr,
            stride_proj,
            stride_out,
            stride_cos_sin,
            stride_conv_state,
            stride_delayed_state,
            stride_slot_d,
            stride_cache_block,
            stride_cache_pos,
            stride_cache_head,
            num_decodes,
        ).launch(
            grid=(grid_x, QK_HEADS + 1, 1),
            block=(self.threads, 1, 1),
            smem=self.smem_bytes,
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.jit
    def _load_static_f32(
        self, ptr: Int64, idx: Int32, is_fp32: cutlass.Constexpr[bool]
    ) -> Float32:
        if cutlass.const_expr(is_fp32):
            return ld_global_nc_f32(ptr + Int64(idx) * Int64(4))
        return ld_global_nc_bf16_as_f32(ptr + Int64(idx) * Int64(2))

    @cute.jit
    def _load_cos_sin(
        self, cos_sin_ptr: Int64, pos: Int64, stride_cs: Int32, col: Int32
    ):
        if cutlass.const_expr(self.cos_sin_bf16):
            off = (pos * Int64(stride_cs) + Int64(col)) * Int64(2)
            c = ld_global_nc_bf16_as_f32(cos_sin_ptr + off)
            s = ld_global_nc_bf16_as_f32(cos_sin_ptr + off + Int64(HALF_ROT * 2))
            return c, s
        off = (pos * Int64(stride_cs) + Int64(col)) * Int64(4)
        c = ld_global_nc_f32(cos_sin_ptr + off)
        s = ld_global_nc_f32(cos_sin_ptr + off + Int64(HALF_ROT * 4))
        return c, s

    @cute.jit
    def _store_kv_cache_8_bf16(
        self,
        cache_ptr: Int64,
        cache_slot: Int64,
        kv_head: Int32,
        col_chunk: Int32,
        w0: Uint32,
        w1: Uint32,
        w2: Uint32,
        w3: Uint32,
        stride_block: Int32,
        stride_pos: Int32,
        stride_head: Int32,
    ):
        if cache_slot >= Int64(0):
            blk = cache_slot // Int64(self.cache_block_size)
            off_in_blk = cache_slot % Int64(self.cache_block_size)
            elem_off = (
                blk * Int64(stride_block)
                + off_in_blk * Int64(stride_pos)
                + Int64(kv_head) * Int64(stride_head)
                + Int64(col_chunk * 8)
            )
            st_global_u32x4(cache_ptr + elem_off * Int64(2), w0, w1, w2, w3)

    @cute.kernel
    def kernel(
        self,
        proj_ptr: Int64,
        out_ptr: Int64,
        positions_ptr: Int64,
        cos_sin_ptr: Int64,
        wd_ptr: Int64,
        bd_ptr: Int64,
        wg_ptr: Int64,
        bg_ptr: Int64,
        temp_ptr: Int64,
        conv_state_ptr: Int64,
        delayed_state_ptr: Int64,
        slot_d_ptr: Int64,
        key_cache_ptr: Int64,
        value_cache_ptr: Int64,
        slot_mapping_ptr: Int64,
        stride_proj: Int32,
        stride_out: Int32,
        stride_cos_sin: Int32,
        stride_conv_state: Int32,
        stride_delayed_state: Int32,
        stride_slot_d: Int32,
        stride_cache_block: Int32,
        stride_cache_pos: Int32,
        stride_cache_head: Int32,
        num_decodes: Int32,
    ) -> None:
        cta_x, head, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        g = lane >> 2
        q = lane & 3

        smem = cutlass.memory.SmemAllocator()
        smem_base = Int32(smem.allocate_array(Uint32, self.smem_bytes // 4).toint())
        total_tokens = num_decodes * Int32(self.decode_rows)
        t_tile_base = cta_x * Int32(self.block_t)

        if head == Int32(QK_HEADS):
            self._run_v_head(
                t_tile_base,
                total_tokens,
                tid,
                proj_ptr,
                out_ptr,
                positions_ptr,
                delayed_state_ptr,
                slot_d_ptr,
                value_cache_ptr,
                slot_mapping_ptr,
                stride_proj,
                stride_out,
                stride_delayed_state,
                stride_slot_d,
                stride_cache_block,
                stride_cache_pos,
                stride_cache_head,
            )
        else:
            self._run_qk_head(
                t_tile_base,
                total_tokens,
                head,
                tid,
                warp,
                lane,
                g,
                q,
                smem_base,
                proj_ptr,
                out_ptr,
                positions_ptr,
                cos_sin_ptr,
                wd_ptr,
                bd_ptr,
                wg_ptr,
                bg_ptr,
                temp_ptr,
                conv_state_ptr,
                slot_d_ptr,
                key_cache_ptr,
                slot_mapping_ptr,
                stride_proj,
                stride_out,
                stride_cos_sin,
                stride_conv_state,
                stride_slot_d,
                stride_cache_block,
                stride_cache_pos,
                stride_cache_head,
            )

    @cute.jit
    def _run_v_head(
        self,
        t_tile_base: Int32,
        total_tokens: Int32,
        tid: Int32,
        proj_ptr: Int64,
        out_ptr: Int64,
        positions_ptr: Int64,
        delayed_state_ptr: Int64,
        slot_d_ptr: Int64,
        value_cache_ptr: Int64,
        slot_mapping_ptr: Int64,
        stride_proj: Int32,
        stride_out: Int32,
        stride_delayed_state: Int32,
        stride_slot_d: Int32,
        stride_cache_block: Int32,
        stride_cache_pos: Int32,
        stride_cache_head: Int32,
    ) -> None:
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        col_chunk = tid & 15
        row_w = tid >> 4  # 0..15
        n_steps: cutlass.Constexpr = self.block_t // 16  # 1 or 2

        vd_buf = cute.make_rmem_tensor(cute.make_layout((n_steps, 4)), Uint32)
        dst_del_buf = cute.make_rmem_tensor(cute.make_layout((n_steps,)), Int64)
        valid_del = cute.make_rmem_tensor(cute.make_layout((n_steps,)), Int32)

        for si in cutlass.range_constexpr(n_steps):
            t_loc = Int32(si * 16) + row_w
            t_abs = t_tile_base + t_loc
            valid_del[si] = Int32(0)
            if t_abs < total_tokens:
                req = t_abs // Int32(self.decode_rows)
                start = req * Int32(self.decode_rows)
                loc = t_abs - start
                slot = ld_global_i32(
                    slot_d_ptr + Int64(req) * Int64(stride_slot_d) * Int64(4)
                )
                slot64 = Int64(slot if slot > Int32(0) else Int32(0))
                start_pos = Int32(
                    ld_global_i64(positions_ptr + Int64(start) * Int64(8))
                )
                row_in = proj_ptr + Int64(t_abs) * Int64(stride_proj) * Int64(2)
                vc0, vc1, vc2, vc3 = ld_global_u32x4(
                    row_in + Int64((QK_DIM + col_chunk * 8) * 2)
                )
                vp_addr = Int64(0)
                if loc == Int32(0):
                    v_saved_ring = (start_pos + Int32(self.state_w - 2)) % Int32(
                        self.delayed_w
                    )
                    vp_addr = delayed_state_ptr + (
                        slot64 * Int64(stride_delayed_state)
                        + Int64(v_saved_ring * HALF_V + col_chunk * 8)
                    ) * Int64(2)
                else:
                    vp_addr = proj_ptr + (
                        Int64(t_abs - Int32(1)) * Int64(stride_proj)
                        + Int64(DELAYED_OFF + col_chunk * 8)
                    ) * Int64(2)
                vp0, vp1, vp2, vp3 = ld_global_u32x4(vp_addr)
                row_out = out_ptr + Int64(t_abs) * Int64(stride_out) * Int64(2)
                st_global_u32x4(
                    row_out + Int64((QK_DIM + col_chunk * 8) * 2),
                    vc0,
                    vc1,
                    vc2,
                    vc3,
                )
                st_global_u32x4(
                    row_out + Int64((DELAYED_OFF + col_chunk * 8) * 2),
                    vp0,
                    vp1,
                    vp2,
                    vp3,
                )
                if cutlass.const_expr(self.kv_cache):
                    cslot = ld_global_i64(slot_mapping_ptr + Int64(t_abs) * Int64(8))
                    self._store_kv_cache_8_bf16(
                        value_cache_ptr,
                        cslot,
                        Int32(0),
                        col_chunk,
                        vc0,
                        vc1,
                        vc2,
                        vc3,
                        stride_cache_block,
                        stride_cache_pos,
                        stride_cache_head,
                    )
                    self._store_kv_cache_8_bf16(
                        value_cache_ptr,
                        cslot,
                        Int32(1),
                        col_chunk,
                        vp0,
                        vp1,
                        vp2,
                        vp3,
                        stride_cache_block,
                        stride_cache_pos,
                        stride_cache_head,
                    )
                if cutlass.const_expr(self.commit):  # noqa: SIM102
                    if slot >= Int32(0):
                        vd0, vd1, vd2, vd3 = ld_global_u32x4(
                            row_in + Int64((DELAYED_OFF + col_chunk * 8) * 2)
                        )
                        vd_buf[si, 0] = vd0
                        vd_buf[si, 1] = vd1
                        vd_buf[si, 2] = vd2
                        vd_buf[si, 3] = vd3
                        w_ring = (start_pos + loc) % Int32(self.delayed_w)
                        dst_del_buf[si] = delayed_state_ptr + (
                            slot64 * Int64(stride_delayed_state)
                            + Int64(w_ring * HALF_V + col_chunk * 8)
                        ) * Int64(2)
                        valid_del[si] = Int32(1)

        if cutlass.const_expr(self.commit):
            cute.arch.sync_threads()
            for si in cutlass.range_constexpr(n_steps):
                if valid_del[si] != Int32(0):
                    st_global_u32x4(
                        dst_del_buf[si],
                        vd_buf[si, 0],
                        vd_buf[si, 1],
                        vd_buf[si, 2],
                        vd_buf[si, 3],
                    )

    @cute.jit
    def _run_qk_head(
        self,
        t_tile_base: Int32,
        total_tokens: Int32,
        head: Int32,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        g: Int32,
        q: Int32,
        smem_base: Int32,
        proj_ptr: Int64,
        out_ptr: Int64,
        positions_ptr: Int64,
        cos_sin_ptr: Int64,
        wd_ptr: Int64,
        bd_ptr: Int64,
        wg_ptr: Int64,
        bg_ptr: Int64,
        temp_ptr: Int64,
        conv_state_ptr: Int64,
        slot_d_ptr: Int64,
        key_cache_ptr: Int64,
        slot_mapping_ptr: Int64,
        stride_proj: Int32,
        stride_out: Int32,
        stride_cos_sin: Int32,
        stride_conv_state: Int32,
        stride_slot_d: Int32,
        stride_cache_block: Int32,
        stride_cache_pos: Int32,
        stride_cache_head: Int32,
    ) -> None:
        # 1. PROLOGUE BEFORE griddepcontrol_wait(): stage W_smem (64 KB)
        wg_head = wg_ptr + Int64(head) * Int64(2 * HEAD_DIM * HEAD_DIM * 2)
        w_smem_base = smem_base + Int32(self.off_w)
        chunks_per_thread: cutlass.Constexpr = (2 * HEAD_DIM * 16) // self.threads
        for ci in cutlass.range_constexpr(chunks_per_thread):
            idx = ci * self.threads + tid
            k_row = idx >> 4
            c_col = idx & 15
            swiz_c = c_col ^ (k_row & 7)
            dst_s = w_smem_base + ((k_row << 4) + swiz_c) * Int32(16)
            src_g = wg_head + Int64(idx * 16)
            cp_async_16(dst_s, src_g)
        cp_async_commit()

        col_chunk = tid & 15
        row_w = tid >> 4  # 0..15
        head_ch_base = head * Int32(HEAD_DIM)
        ch_base = head_ch_base + col_chunk * Int32(8)

        wd_prev = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
        wd_cur = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
        bd_reg = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
        if cutlass.const_expr(not self.wd_fp32):
            wda0, wda1, wda2, wda3 = ld_global_nc_u32x4(
                wd_ptr + Int64(ch_base * Int32(2)) * Int64(2)
            )
            wdb0, wdb1, wdb2, wdb3 = ld_global_nc_u32x4(
                wd_ptr + Int64(ch_base * Int32(2) + Int32(8)) * Int64(2)
            )
            wd_prev[0], wd_cur[0] = unpack_bf16x2(wda0)
            wd_prev[1], wd_cur[1] = unpack_bf16x2(wda1)
            wd_prev[2], wd_cur[2] = unpack_bf16x2(wda2)
            wd_prev[3], wd_cur[3] = unpack_bf16x2(wda3)
            wd_prev[4], wd_cur[4] = unpack_bf16x2(wdb0)
            wd_prev[5], wd_cur[5] = unpack_bf16x2(wdb1)
            wd_prev[6], wd_cur[6] = unpack_bf16x2(wdb2)
            wd_prev[7], wd_cur[7] = unpack_bf16x2(wdb3)
            bd0, bd1, bd2, bd3 = ld_global_nc_u32x4(bd_ptr + Int64(ch_base) * Int64(2))
            bd_reg[0], bd_reg[1] = unpack_bf16x2(bd0)
            bd_reg[2], bd_reg[3] = unpack_bf16x2(bd1)
            bd_reg[4], bd_reg[5] = unpack_bf16x2(bd2)
            bd_reg[6], bd_reg[7] = unpack_bf16x2(bd3)
        else:
            for i in cutlass.range_constexpr(8):
                ch_i = ch_base + Int32(i)
                wd_prev[i] = self._load_static_f32(wd_ptr, ch_i * Int32(2), True)
                wd_cur[i] = self._load_static_f32(
                    wd_ptr, ch_i * Int32(2) + Int32(1), True
                )
                bd_reg[i] = self._load_static_f32(bd_ptr, ch_i, True)

        w_eff = warp & Int32(3)
        wg_id = warp >> Int32(2)
        m0 = (w_eff & Int32(1)) + (w_eff >> Int32(1)) * Int32(4)
        m1 = m0 + Int32(2)

        c_m0_lo = m0 * Int32(16) + g
        c_m0_hi = c_m0_lo + Int32(8)
        c_m1_lo = m1 * Int32(16) + g
        c_m1_hi = c_m1_lo + Int32(8)

        bg0_lo = self._load_static_f32(bg_ptr, head_ch_base + c_m0_lo, self.wd_fp32)
        bg0_hi = self._load_static_f32(bg_ptr, head_ch_base + c_m0_hi, self.wd_fp32)
        bg1_lo = self._load_static_f32(bg_ptr, head_ch_base + c_m1_lo, self.wd_fp32)
        bg1_hi = self._load_static_f32(bg_ptr, head_ch_base + c_m1_hi, self.wd_fp32)

        temp_scale = Float32(SQRT_HEAD_DIM)
        if head >= Int32(NUM_Q):
            k_t = self._load_static_f32(temp_ptr, head - Int32(NUM_Q), self.k_temp_fp32)
            temp_scale = Float32(SQRT_HEAD_DIM) * k_t

        # 2. PDL WAIT & EARLY DEPENDENT LAUNCH
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        d_smem_base = smem_base + Int32(self.off_d)
        res_smem_base = smem_base + Int32(self.off_res)
        norm_smem_base = smem_base + Int32(self.off_norm)
        pos_smem_base = smem_base + Int32(self.off_pos)

        # Stage positions for all block_t rows
        if tid < Int32(self.block_t):
            t_p = t_tile_base + tid
            p_val = (
                ld_global_i64(positions_ptr + Int64(t_p) * Int64(8))
                if t_p < total_tokens
                else Int64(0)
            )
            st_shared_i64(pos_smem_base + tid * Int32(8), p_val)

        # Step A+C+D combined: load x0/x1/x2 -> compute D_smem[tap0, tap1] and
        # Res_smem directly (no X0_smem roundtrip!). Save x0 for commit if needed.
        n_steps: cutlass.Constexpr = self.block_t // 16  # 1 or 2
        x0_save = cute.make_rmem_tensor(cute.make_layout((n_steps, 4)), Uint32)
        dst_st_save = cute.make_rmem_tensor(cute.make_layout((n_steps,)), Int64)
        valid_st = cute.make_rmem_tensor(cute.make_layout((n_steps,)), Int32)

        for si in cutlass.range_constexpr(n_steps):
            t_loc = Int32(si * 16) + row_w
            t_abs = t_tile_base + t_loc
            valid_st[si] = Int32(0)
            res_dst = res_smem_base + (
                t_loc * Int32(RES_STRIDE_F32) + col_chunk * Int32(8)
            ) * Int32(4)
            if t_abs < total_tokens:
                req = t_abs // Int32(self.decode_rows)
                start = req * Int32(self.decode_rows)
                loc = t_abs - start
                slot = ld_global_i32(
                    slot_d_ptr + Int64(req) * Int64(stride_slot_d) * Int64(4)
                )
                slot64 = Int64(slot if slot > Int32(0) else Int32(0))
                start_pos = Int32(
                    ld_global_i64(positions_ptr + Int64(start) * Int64(8))
                )
                row_base_g = proj_ptr + Int64(t_abs) * Int64(stride_proj) * Int64(2)
                x0w0, x0w1, x0w2, x0w3 = ld_global_u32x4(
                    row_base_g + Int64(ch_base * 2)
                )

                x1_addr = Int64(0)
                if loc >= Int32(1):
                    x1_addr = proj_ptr + (
                        Int64(t_abs - Int32(1)) * Int64(stride_proj) + Int64(ch_base)
                    ) * Int64(2)
                else:
                    r1 = (start_pos + Int32(self.state_w - 1)) % Int32(self.state_w)
                    x1_addr = conv_state_ptr + (
                        slot64 * Int64(stride_conv_state)
                        + Int64(r1 * QK_DIM)
                        + Int64(ch_base)
                    ) * Int64(2)
                x1w0, x1w1, x1w2, x1w3 = ld_global_u32x4(x1_addr)

                x2_addr = Int64(0)
                if loc >= Int32(2):
                    x2_addr = proj_ptr + (
                        Int64(t_abs - Int32(2)) * Int64(stride_proj) + Int64(ch_base)
                    ) * Int64(2)
                else:
                    r2 = (start_pos + Int32(self.state_w - 2) + loc) % Int32(
                        self.state_w
                    )
                    x2_addr = conv_state_ptr + (
                        slot64 * Int64(stride_conv_state)
                        + Int64(r2 * QK_DIM)
                        + Int64(ch_base)
                    ) * Int64(2)
                x2w0, x2w1, x2w2, x2w3 = ld_global_u32x4(x2_addr)

                if cutlass.const_expr(self.commit):  # noqa: SIM102
                    if slot >= Int32(0):
                        x0_save[si, 0] = x0w0
                        x0_save[si, 1] = x0w1
                        x0_save[si, 2] = x0w2
                        x0_save[si, 3] = x0w3
                        w_ring = (start_pos + loc) % Int32(self.state_w)
                        dst_st_save[si] = conv_state_ptr + (
                            slot64 * Int64(stride_conv_state)
                            + Int64(w_ring * QK_DIM)
                            + Int64(ch_base)
                        ) * Int64(2)
                        valid_st[si] = Int32(1)

                # Unpack x0, x1, x2 and compute d_prev & d_cur
                f0_0, f0_1 = unpack_bf16x2(x0w0)
                f0_2, f0_3 = unpack_bf16x2(x0w1)
                f0_4, f0_5 = unpack_bf16x2(x0w2)
                f0_6, f0_7 = unpack_bf16x2(x0w3)
                f1_0, f1_1 = unpack_bf16x2(x1w0)
                f1_2, f1_3 = unpack_bf16x2(x1w1)
                f1_4, f1_5 = unpack_bf16x2(x1w2)
                f1_6, f1_7 = unpack_bf16x2(x1w3)
                f2_0, f2_1 = unpack_bf16x2(x2w0)
                f2_2, f2_3 = unpack_bf16x2(x2w1)
                f2_4, f2_5 = unpack_bf16x2(x2w2)
                f2_6, f2_7 = unpack_bf16x2(x2w3)

                dp0 = pack_bf16x2(
                    fma_f32(wd_cur[0], f1_0, fma_f32(wd_prev[0], f2_0, bd_reg[0])),
                    fma_f32(wd_cur[1], f1_1, fma_f32(wd_prev[1], f2_1, bd_reg[1])),
                )
                dp1 = pack_bf16x2(
                    fma_f32(wd_cur[2], f1_2, fma_f32(wd_prev[2], f2_2, bd_reg[2])),
                    fma_f32(wd_cur[3], f1_3, fma_f32(wd_prev[3], f2_3, bd_reg[3])),
                )
                dp2 = pack_bf16x2(
                    fma_f32(wd_cur[4], f1_4, fma_f32(wd_prev[4], f2_4, bd_reg[4])),
                    fma_f32(wd_cur[5], f1_5, fma_f32(wd_prev[5], f2_5, bd_reg[5])),
                )
                dp3 = pack_bf16x2(
                    fma_f32(wd_cur[6], f1_6, fma_f32(wd_prev[6], f2_6, bd_reg[6])),
                    fma_f32(wd_cur[7], f1_7, fma_f32(wd_prev[7], f2_7, bd_reg[7])),
                )
                dc0 = pack_bf16x2(
                    fma_f32(wd_cur[0], f0_0, fma_f32(wd_prev[0], f1_0, bd_reg[0])),
                    fma_f32(wd_cur[1], f0_1, fma_f32(wd_prev[1], f1_1, bd_reg[1])),
                )
                dc1 = pack_bf16x2(
                    fma_f32(wd_cur[2], f0_2, fma_f32(wd_prev[2], f1_2, bd_reg[2])),
                    fma_f32(wd_cur[3], f0_3, fma_f32(wd_prev[3], f1_3, bd_reg[3])),
                )
                dc2 = pack_bf16x2(
                    fma_f32(wd_cur[4], f0_4, fma_f32(wd_prev[4], f1_4, bd_reg[4])),
                    fma_f32(wd_cur[5], f0_5, fma_f32(wd_prev[5], f1_5, bd_reg[5])),
                )
                dc3 = pack_bf16x2(
                    fma_f32(wd_cur[6], f0_6, fma_f32(wd_prev[6], f1_6, bd_reg[6])),
                    fma_f32(wd_cur[7], f0_7, fma_f32(wd_prev[7], f1_7, bd_reg[7])),
                )
                swiz_p = col_chunk ^ (t_loc & Int32(7))
                st_shared_u32x4(
                    d_smem_base + (t_loc * Int32(16) + swiz_p) * Int32(16),
                    dp0,
                    dp1,
                    dp2,
                    dp3,
                )
                dr_c = t_loc + Int32(self.block_t)
                swiz_c = col_chunk ^ (dr_c & Int32(7))
                st_shared_u32x4(
                    d_smem_base + (dr_c * Int32(16) + swiz_c) * Int32(16),
                    dc0,
                    dc1,
                    dc2,
                    dc3,
                )

                # Residual into Res_smem
                r0 = Float32(0.0)
                r1 = Float32(0.0)
                r2 = Float32(0.0)
                r3 = Float32(0.0)
                r4 = Float32(0.0)
                r5 = Float32(0.0)
                r6 = Float32(0.0)
                r7 = Float32(0.0)
                if head < Int32(NUM_Q):
                    k_off = (Int32(NUM_Q) + (head // Int32(GROUP))) * Int32(
                        HEAD_DIM
                    ) + col_chunk * Int32(8)
                    kw0, kw1, kw2, kw3 = ld_global_u32x4(row_base_g + Int64(k_off * 2))
                    kf0, kf1 = unpack_bf16x2(kw0)
                    kf2, kf3 = unpack_bf16x2(kw1)
                    kf4, kf5 = unpack_bf16x2(kw2)
                    kf6, kf7 = unpack_bf16x2(kw3)
                    r0 = Float32(0.5) * (f0_0 + kf0)
                    r1 = Float32(0.5) * (f0_1 + kf1)
                    r2 = Float32(0.5) * (f0_2 + kf2)
                    r3 = Float32(0.5) * (f0_3 + kf3)
                    r4 = Float32(0.5) * (f0_4 + kf4)
                    r5 = Float32(0.5) * (f0_5 + kf5)
                    r6 = Float32(0.5) * (f0_6 + kf6)
                    r7 = Float32(0.5) * (f0_7 + kf7)
                else:
                    a0 = Float32(0.0)
                    a1 = Float32(0.0)
                    a2 = Float32(0.0)
                    a3 = Float32(0.0)
                    a4 = Float32(0.0)
                    a5 = Float32(0.0)
                    a6 = Float32(0.0)
                    a7 = Float32(0.0)
                    q_grp_base = (head - Int32(NUM_Q)) * Int32(GROUP) * Int32(
                        HEAD_DIM
                    ) + col_chunk * Int32(8)
                    for gi in cutlass.range_constexpr(GROUP):
                        q_off = q_grp_base + Int32(gi * HEAD_DIM)
                        qw0, qw1, qw2, qw3 = ld_global_u32x4(
                            row_base_g + Int64(q_off * 2)
                        )
                        qf0, qf1 = unpack_bf16x2(qw0)
                        qf2, qf3 = unpack_bf16x2(qw1)
                        qf4, qf5 = unpack_bf16x2(qw2)
                        qf6, qf7 = unpack_bf16x2(qw3)
                        a0 = a0 + qf0
                        a1 = a1 + qf1
                        a2 = a2 + qf2
                        a3 = a3 + qf3
                        a4 = a4 + qf4
                        a5 = a5 + qf5
                        a6 = a6 + qf6
                        a7 = a7 + qf7
                    inv_g = Float32(1.0 / float(GROUP))
                    r0 = Float32(0.5) * fma_f32(a0, inv_g, f0_0)
                    r1 = Float32(0.5) * fma_f32(a1, inv_g, f0_1)
                    r2 = Float32(0.5) * fma_f32(a2, inv_g, f0_2)
                    r3 = Float32(0.5) * fma_f32(a3, inv_g, f0_3)
                    r4 = Float32(0.5) * fma_f32(a4, inv_g, f0_4)
                    r5 = Float32(0.5) * fma_f32(a5, inv_g, f0_5)
                    r6 = Float32(0.5) * fma_f32(a6, inv_g, f0_6)
                    r7 = Float32(0.5) * fma_f32(a7, inv_g, f0_7)
                st_shared_f32x4(res_dst, r0, r1, r2, r3)
                st_shared_f32x4(res_dst + Int32(16), r4, r5, r6, r7)
            else:
                z0 = Uint32(0)
                swiz_p = col_chunk ^ (t_loc & Int32(7))
                st_shared_u32x4(
                    d_smem_base + (t_loc * Int32(16) + swiz_p) * Int32(16),
                    z0,
                    z0,
                    z0,
                    z0,
                )
                dr_c = t_loc + Int32(self.block_t)
                swiz_c = col_chunk ^ (dr_c & Int32(7))
                st_shared_u32x4(
                    d_smem_base + (dr_c * Int32(16) + swiz_c) * Int32(16),
                    z0,
                    z0,
                    z0,
                    z0,
                )
                zf = Float32(0.0)
                st_shared_f32x4(res_dst, zf, zf, zf, zf)
                st_shared_f32x4(res_dst + Int32(16), zf, zf, zf, zf)

        cp_async_wait_all()
        cute.arch.sync_threads()

        # Fire-and-forget conv_state commit AFTER all conv_state reads completed
        if cutlass.const_expr(self.commit):
            for si in cutlass.range_constexpr(n_steps):
                if valid_st[si] != Int32(0):
                    st_global_u32x4(
                        dst_st_save[si],
                        x0_save[si, 0],
                        x0_save[si, 1],
                        x0_save[si, 2],
                        x0_save[si, 3],
                    )

        # Step E: 8-warp N-split Grouped Conv MMA
        mat_idx = lane >> Int32(3)
        k_off_ldm = (lane & Int32(7)) + (mat_idx >> Int32(1)) * Int32(8)
        n_sub_ldm = mat_idx & Int32(1)
        n_chunk_m0 = m0 * Int32(2) + n_sub_ldm
        n_chunk_m1 = m1 * Int32(2) + n_sub_ldm
        b_lane_row = lane & Int32(7)
        b_lane_ksub = (lane >> Int32(3)) & Int32(1)
        b_lane_ntile = lane >> Int32(4)

        acc = cute.make_rmem_tensor(cute.make_layout((2, self.n_tiles_wg, 4)), Float32)
        for mi in cutlass.range_constexpr(2):
            for ni in cutlass.range_constexpr(self.n_tiles_wg):
                for fi in cutlass.range_constexpr(4):
                    acc[mi, ni, fi] = Float32(0.0)

        for tap in cutlass.range_constexpr(2):
            tap_k_base = Int32(tap * HEAD_DIM)
            if cutlass.const_expr(self.n_tiles_wg == 1):
                b_row = Int32(tap * self.block_t) + wg_id * Int32(8) + b_lane_row
            else:
                b_row = (
                    Int32(tap * self.block_t)
                    + wg_id * Int32(16)
                    + b_lane_ntile * Int32(8)
                    + b_lane_row
                )
            for ks in cutlass.range_constexpr(HEAD_DIM // 16):
                k_cur = tap_k_base + Int32(ks * 16) + k_off_ldm
                k_swiz = k_cur & Int32(7)
                a0_addr = w_smem_base + (
                    (k_cur << Int32(4)) + (n_chunk_m0 ^ k_swiz)
                ) * Int32(16)
                a1_addr = w_smem_base + (
                    (k_cur << Int32(4)) + (n_chunk_m1 ^ k_swiz)
                ) * Int32(16)
                a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4_trans(a0_addr)
                a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4_trans(a1_addr)
                k_chunk = Int32(ks * 2) + b_lane_ksub
                b_addr = d_smem_base + (
                    (b_row << Int32(4)) + (k_chunk ^ (b_row & Int32(7)))
                ) * Int32(16)
                if cutlass.const_expr(self.n_tiles_wg == 1):
                    b0_0, b0_1 = ldmatrix_x2(b_addr)
                    d0, d1, d2, d3 = mma_m16n8k16_bf16(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        b0_0,
                        b0_1,
                        acc[0, 0, 0],
                        acc[0, 0, 1],
                        acc[0, 0, 2],
                        acc[0, 0, 3],
                    )
                    acc[0, 0, 0], acc[0, 0, 1], acc[0, 0, 2], acc[0, 0, 3] = (
                        d0,
                        d1,
                        d2,
                        d3,
                    )
                    d0, d1, d2, d3 = mma_m16n8k16_bf16(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        b0_0,
                        b0_1,
                        acc[1, 0, 0],
                        acc[1, 0, 1],
                        acc[1, 0, 2],
                        acc[1, 0, 3],
                    )
                    acc[1, 0, 0], acc[1, 0, 1], acc[1, 0, 2], acc[1, 0, 3] = (
                        d0,
                        d1,
                        d2,
                        d3,
                    )
                else:
                    b0_0, b0_1, b1_0, b1_1 = ldmatrix_x4(b_addr)
                    d0, d1, d2, d3 = mma_m16n8k16_bf16(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        b0_0,
                        b0_1,
                        acc[0, 0, 0],
                        acc[0, 0, 1],
                        acc[0, 0, 2],
                        acc[0, 0, 3],
                    )
                    acc[0, 0, 0], acc[0, 0, 1], acc[0, 0, 2], acc[0, 0, 3] = (
                        d0,
                        d1,
                        d2,
                        d3,
                    )
                    d0, d1, d2, d3 = mma_m16n8k16_bf16(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        b0_0,
                        b0_1,
                        acc[1, 0, 0],
                        acc[1, 0, 1],
                        acc[1, 0, 2],
                        acc[1, 0, 3],
                    )
                    acc[1, 0, 0], acc[1, 0, 1], acc[1, 0, 2], acc[1, 0, 3] = (
                        d0,
                        d1,
                        d2,
                        d3,
                    )
                    d0, d1, d2, d3 = mma_m16n8k16_bf16(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        b1_0,
                        b1_1,
                        acc[0, 1, 0],
                        acc[0, 1, 1],
                        acc[0, 1, 2],
                        acc[0, 1, 3],
                    )
                    acc[0, 1, 0], acc[0, 1, 1], acc[0, 1, 2], acc[0, 1, 3] = (
                        d0,
                        d1,
                        d2,
                        d3,
                    )
                    d0, d1, d2, d3 = mma_m16n8k16_bf16(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        b1_0,
                        b1_1,
                        acc[1, 1, 0],
                        acc[1, 1, 1],
                        acc[1, 1, 2],
                        acc[1, 1, 3],
                    )
                    acc[1, 1, 0], acc[1, 1, 1], acc[1, 1, 2], acc[1, 1, 3] = (
                        d0,
                        d1,
                        d2,
                        d3,
                    )

        # Step F: Parallel 8-warp Epilogue (Bias + Res + L2 Norm + NeoX RoPE)
        wg_row_base = wg_id * Int32(self.n_tiles_wg * 8)
        for ni in cutlass.range_constexpr(self.n_tiles_wg):
            t0 = wg_row_base + Int32(ni * 8) + q * Int32(2)
            t1 = t0 + Int32(1)
            b0 = res_smem_base + t0 * Int32(RES_STRIDE_F32 * 4)
            b1 = res_smem_base + t1 * Int32(RES_STRIDE_F32 * 4)
            y00 = acc[0, ni, 0] + bg0_lo + ld_shared_f32(b0 + c_m0_lo * Int32(4))
            y01 = acc[0, ni, 1] + bg0_lo + ld_shared_f32(b1 + c_m0_lo * Int32(4))
            y02 = acc[0, ni, 2] + bg0_hi + ld_shared_f32(b0 + c_m0_hi * Int32(4))
            y03 = acc[0, ni, 3] + bg0_hi + ld_shared_f32(b1 + c_m0_hi * Int32(4))
            y10 = acc[1, ni, 0] + bg1_lo + ld_shared_f32(b0 + c_m1_lo * Int32(4))
            y11 = acc[1, ni, 1] + bg1_lo + ld_shared_f32(b1 + c_m1_lo * Int32(4))
            y12 = acc[1, ni, 2] + bg1_hi + ld_shared_f32(b0 + c_m1_hi * Int32(4))
            y13 = acc[1, ni, 3] + bg1_hi + ld_shared_f32(b1 + c_m1_hi * Int32(4))
            acc[0, ni, 0], acc[0, ni, 1], acc[0, ni, 2], acc[0, ni, 3] = (
                y00,
                y01,
                y02,
                y03,
            )
            acc[1, ni, 0], acc[1, ni, 1], acc[1, ni, 2], acc[1, ni, 3] = (
                y10,
                y11,
                y12,
                y13,
            )
            sq0 = fma_f32(y00, y00, fma_f32(y02, y02, fma_f32(y10, y10, y12 * y12)))
            sq1 = fma_f32(y01, y01, fma_f32(y03, y03, fma_f32(y11, y11, y13 * y13)))
            sq0 = sq0 + cute.arch.shuffle_sync_bfly(sq0, 4)
            sq0 = sq0 + cute.arch.shuffle_sync_bfly(sq0, 8)
            sq0 = sq0 + cute.arch.shuffle_sync_bfly(sq0, 16)
            sq1 = sq1 + cute.arch.shuffle_sync_bfly(sq1, 4)
            sq1 = sq1 + cute.arch.shuffle_sync_bfly(sq1, 8)
            sq1 = sq1 + cute.arch.shuffle_sync_bfly(sq1, 16)
            if g == Int32(0):
                st_shared_f32(norm_smem_base + (t0 * Int32(4) + w_eff) * Int32(4), sq0)
                st_shared_f32(norm_smem_base + (t1 * Int32(4) + w_eff) * Int32(4), sq1)

        # Per-warp-group 128-thread barrier: also marks this warp-group's
        # Res_smem slice dead so we can reuse it in-place for BF16 Out_smem!
        if wg_id == Int32(0):
            bar_sync(1, 128)
        else:
            bar_sync(2, 128)

        for ni in cutlass.range_constexpr(self.n_tiles_wg):
            t0 = wg_row_base + Int32(ni * 8) + q * Int32(2)
            t1 = t0 + Int32(1)
            n0 = norm_smem_base + t0 * Int32(16)
            n1 = norm_smem_base + t1 * Int32(16)
            s0 = (
                ld_shared_f32(n0)
                + ld_shared_f32(n0 + Int32(4))
                + ld_shared_f32(n0 + Int32(8))
                + ld_shared_f32(n0 + Int32(12))
            )
            s1 = (
                ld_shared_f32(n1)
                + ld_shared_f32(n1 + Int32(4))
                + ld_shared_f32(n1 + Int32(8))
                + ld_shared_f32(n1 + Int32(12))
            )
            rms0 = sqrt_rn_f32(s0)
            rms1 = sqrt_rn_f32(s1)
            eps = Float32(1e-12)
            rms0 = rms0 if rms0 > eps else eps
            rms1 = rms1 if rms1 > eps else eps
            inv0 = div_rn_f32(temp_scale, rms0)
            inv1 = div_rn_f32(temp_scale, rms1)

            y00 = acc[0, ni, 0] * inv0
            y01 = acc[0, ni, 1] * inv1
            y02 = acc[0, ni, 2] * inv0
            y03 = acc[0, ni, 3] * inv1
            y10 = acc[1, ni, 0] * inv0
            y11 = acc[1, ni, 1] * inv1
            y12 = acc[1, ni, 2] * inv0
            y13 = acc[1, ni, 3] * inv1

            if w_eff < Int32(2):
                pos0 = ld_shared_i64(pos_smem_base + t0 * Int32(8))
                pos1 = ld_shared_i64(pos_smem_base + t1 * Int32(8))
                c0_lo, s0_lo = self._load_cos_sin(
                    cos_sin_ptr, pos0, stride_cos_sin, c_m0_lo
                )
                c0_hi, s0_hi = self._load_cos_sin(
                    cos_sin_ptr, pos0, stride_cos_sin, c_m0_hi
                )
                c1_lo, s1_lo = self._load_cos_sin(
                    cos_sin_ptr, pos1, stride_cos_sin, c_m0_lo
                )
                c1_hi, s1_hi = self._load_cos_sin(
                    cos_sin_ptr, pos1, stride_cos_sin, c_m0_hi
                )
                r00 = fma_f32(y00, c0_lo, -(y10 * s0_lo))
                r10 = fma_f32(y10, c0_lo, y00 * s0_lo)
                r02 = fma_f32(y02, c0_hi, -(y12 * s0_hi))
                r12 = fma_f32(y12, c0_hi, y02 * s0_hi)
                r01 = fma_f32(y01, c1_lo, -(y11 * s1_lo))
                r11 = fma_f32(y11, c1_lo, y01 * s1_lo)
                r03 = fma_f32(y03, c1_hi, -(y13 * s1_hi))
                r13 = fma_f32(y13, c1_hi, y03 * s1_hi)
                y00, y10, y02, y12 = r00, r10, r02, r12
                y01, y11, y03, y13 = r01, r11, r03, r13

            # Reuse Res_smem row slot (528 B stride, bank-conflict-free)
            ob0 = res_smem_base + t0 * Int32(RES_STRIDE_F32 * 4)
            ob1 = res_smem_base + t1 * Int32(RES_STRIDE_F32 * 4)
            st_shared_bf16(ob0 + c_m0_lo * Int32(2), y00)
            st_shared_bf16(ob1 + c_m0_lo * Int32(2), y01)
            st_shared_bf16(ob0 + c_m0_hi * Int32(2), y02)
            st_shared_bf16(ob1 + c_m0_hi * Int32(2), y03)
            st_shared_bf16(ob0 + c_m1_lo * Int32(2), y10)
            st_shared_bf16(ob1 + c_m1_lo * Int32(2), y11)
            st_shared_bf16(ob0 + c_m1_hi * Int32(2), y12)
            st_shared_bf16(ob1 + c_m1_hi * Int32(2), y13)

        cute.arch.sync_threads()

        # Step G: Coalesced 128-bit Global Stores
        for si in cutlass.range_constexpr(n_steps):
            t_loc = Int32(si * 16) + row_w
            t_abs = t_tile_base + t_loc
            if t_abs < total_tokens:
                w0, w1, w2, w3 = ld_shared_u32x4(
                    res_smem_base
                    + t_loc * Int32(RES_STRIDE_F32 * 4)
                    + col_chunk * Int32(16)
                )
                dst_g = out_ptr + (
                    Int64(t_abs) * Int64(stride_out)
                    + Int64(head_ch_base + col_chunk * Int32(8))
                ) * Int64(2)
                st_global_u32x4(dst_g, w0, w1, w2, w3)
                if cutlass.const_expr(self.kv_cache):  # noqa: SIM102
                    if head >= Int32(NUM_Q):
                        cslot = ld_global_i64(
                            slot_mapping_ptr + Int64(t_abs) * Int64(8)
                        )
                        self._store_kv_cache_8_bf16(
                            key_cache_ptr,
                            cslot,
                            head - Int32(NUM_Q),
                            col_chunk,
                            w0,
                            w1,
                            w2,
                            w3,
                            stride_cache_block,
                            stride_cache_pos,
                            stride_cache_head,
                        )


# ---------------------------------------------------------------------------
# SM100 tcgen05 512-Thread 2-Stage Warp-Specialized Persistent Kernels
# ---------------------------------------------------------------------------


class ZayaCcaTfTcgen05Kernel:
    """SM100 512-thread 2-stage WS persistent tcgen05 kernel for high-B TF.

    Runs 1 CTA/SM (up to 148 CTAs = 1 wave on B200), loading `W_smem` (64 KB)
    once per CTA and fusing the V head onto K CTAs (zero dedicated V CTAs).
    Warps 0..7 produce `D_smem[2]` / `Res_smem[2]` and issue `tcgen05` UMMA
    (`128x32x256`) into double-buffered TMEM (`64` cols); warps 8..15 overlap
    `cos_sin` prefetch, L2 QK-norm, RoPE, output store, and optional paged
    BF16 KV-cache writes.
    """

    def __init__(
        self,
        *,
        decode_rows: int = 16,
        state_w: int = 17,
        kv_cache: bool = False,
        cache_block_size: int = 64,
        commit: bool = True,
        enable_pdl: bool = True,
        cos_sin_bf16: bool = False,
        wd_fp32: bool = False,
        k_temp_fp32: bool = False,
    ):
        assert decode_rows == 16 or not commit, (
            "ZayaCcaTfTcgen05Kernel requires decode_rows == 16 when commit=True"
        )
        self.decode_rows = decode_rows
        self.state_w = state_w
        self.delayed_w = state_w - 1
        self.kv_cache = kv_cache
        self.cache_block_size = cache_block_size
        self.commit = commit
        self.enable_pdl = enable_pdl
        self.cos_sin_bf16 = cos_sin_bf16
        self.wd_fp32 = wd_fp32
        self.k_temp_fp32 = k_temp_fp32
        self.threads = 512

        # SMEM layout (165 KB total, 1 CTA/SM on B200 228 KB SMEM)
        self.off_w = 0  # 65,536 B (64 KB) persistent W_smem
        self.off_d = 65536  # 2 * 16,384 = 32,768 B double-buffered D_smem
        self.off_res = 65536 + 32768  # 2 * 16,384 = 32,768 B Res_smem (FP32)
        self.off_x = 131072  # 10,240 B Producer-private X_smem (2 * 20 * 256)
        self.x_slot_bytes = 5120
        self.off_cs = 131072 + 10240  # 2 * 8,192 = 16,384 B double-buffered CS
        self.off_out = 131072 + 10240 + 16384  # 8,192 B Epilogue-private Out
        self.off_stat = 165888  # 2,048 B static wd/bd/bg
        self.off_norm = 165888 + 2048  # 512 B Epilogue-private norm partials
        self.smem_buf_bytes = 165888 + 2560  # 168,448 B
        self.smem_bytes = self.smem_buf_bytes + 512  # 168,960 B = 165.0 KB

    def _load_static_f32(self, ptr: Int64, idx: Int32, is_fp32: bool) -> Float32:
        if cutlass.const_expr(is_fp32):
            return ld_global_nc_f32(ptr + Int64(idx) * Int64(4))
        return ld_global_nc_bf16_as_f32(ptr + Int64(idx) * Int64(2))

    @cute.jit
    def _prefetch_cs(
        self,
        cs_dst: Int32,
        cos_sin_ptr: Int64,
        positions_ptr: Int64,
        stride_cos_sin: Int32,
        t_abs_cs: Int32,
        total_tokens: Int32,
        t_cs: Int32,
        cs_chunk: Int32,
    ) -> None:
        if t_abs_cs < total_tokens:
            pos_cs = ld_global_i64(positions_ptr + Int64(t_abs_cs) * Int64(8))
            if cutlass.const_expr(self.cos_sin_bf16):
                cb_g = cos_sin_ptr + (
                    pos_cs * Int64(stride_cos_sin) + Int64(cs_chunk * Int32(8))
                ) * Int64(2)
                cp_async_16(cs_dst + (t_cs * Int32(8) + cs_chunk) * Int32(16), cb_g)
            else:
                cb_g = cos_sin_ptr + (
                    pos_cs * Int64(stride_cos_sin) + Int64(cs_chunk * Int32(4))
                ) * Int64(4)
                cp_async_16(cs_dst + (t_cs * Int32(16) + cs_chunk) * Int32(16), cb_g)
                cp_async_16(
                    cs_dst + (t_cs * Int32(16) + Int32(8) + cs_chunk) * Int32(16),
                    cb_g + Int64(HALF_ROT * 4),
                )
        cp_async_commit()

    @cute.jit
    def _store_kv_cache_8_bf16(
        self,
        cache_ptr: Int64,
        cache_slot: Int64,
        kv_head: Int32,
        col_chunk: Int32,
        w0: Uint32,
        w1: Uint32,
        w2: Uint32,
        w3: Uint32,
        stride_block: Int32,
        stride_pos: Int32,
        stride_head: Int32,
    ) -> None:
        if cache_slot >= Int64(0):
            blk = cache_slot // Int64(self.cache_block_size)
            off_in_blk = cache_slot % Int64(self.cache_block_size)
            elem_off = (
                blk * Int64(stride_block)
                + off_in_blk * Int64(stride_pos)
                + Int64(kv_head) * Int64(stride_head)
                + Int64(col_chunk * Int32(8))
            )
            st_global_u32x4(cache_ptr + elem_off * Int64(2), w0, w1, w2, w3)

    @cute.jit
    def __call__(
        self,
        proj_ptr: Int64,
        out_ptr: Int64,
        positions_ptr: Int64,
        cos_sin_ptr: Int64,
        wd_ptr: Int64,
        bd_ptr: Int64,
        wg_ptr: Int64,
        bg_ptr: Int64,
        temp_ptr: Int64,
        conv_state_ptr: Int64,
        delayed_state_ptr: Int64,
        slot_d_ptr: Int64,
        key_cache_ptr: Int64,
        value_cache_ptr: Int64,
        slot_mapping_ptr: Int64,
        stride_proj: Int32,
        stride_out: Int32,
        stride_cos_sin: Int32,
        stride_conv_state: Int32,
        stride_delayed_state: Int32,
        stride_slot_d: Int32,
        stride_cache_block: Int32,
        stride_cache_pos: Int32,
        stride_cache_head: Int32,
        num_decodes: Int32,
        q_cph: Int32,
        k_cph: Int32,
        stream: cuda.CUstream,
    ) -> None:
        total_ctas = Int32(NUM_Q) * q_cph + Int32(NUM_KV) * k_cph
        self.kernel(
            proj_ptr,
            out_ptr,
            positions_ptr,
            cos_sin_ptr,
            wd_ptr,
            bd_ptr,
            wg_ptr,
            bg_ptr,
            temp_ptr,
            conv_state_ptr,
            delayed_state_ptr,
            slot_d_ptr,
            key_cache_ptr,
            value_cache_ptr,
            slot_mapping_ptr,
            stride_proj,
            stride_out,
            stride_cos_sin,
            stride_conv_state,
            stride_delayed_state,
            stride_slot_d,
            stride_cache_block,
            stride_cache_pos,
            stride_cache_head,
            num_decodes,
            q_cph,
            k_cph,
        ).launch(
            grid=(total_ctas, 1, 1),
            block=(self.threads, 1, 1),
            smem=self.smem_bytes,
            use_pdl=self.enable_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        proj_ptr: Int64,
        out_ptr: Int64,
        positions_ptr: Int64,
        cos_sin_ptr: Int64,
        wd_ptr: Int64,
        bd_ptr: Int64,
        wg_ptr: Int64,
        bg_ptr: Int64,
        temp_ptr: Int64,
        conv_state_ptr: Int64,
        delayed_state_ptr: Int64,
        slot_d_ptr: Int64,
        key_cache_ptr: Int64,
        value_cache_ptr: Int64,
        slot_mapping_ptr: Int64,
        stride_proj: Int32,
        stride_out: Int32,
        stride_cos_sin: Int32,
        stride_conv_state: Int32,
        stride_delayed_state: Int32,
        stride_slot_d: Int32,
        stride_cache_block: Int32,
        stride_cache_pos: Int32,
        stride_cache_head: Int32,
        num_decodes: Int32,
        q_cph: Int32,
        k_cph: Int32,
    ) -> None:
        cta_id, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()

        smem = cutlass.memory.SmemAllocator()
        buf_ptr = smem.allocate_array(Uint32, self.smem_buf_bytes // 4)
        mbar_mma0 = smem.allocate(Int64, 8)
        mbar_mma1 = smem.allocate(Int64, 8)
        mbar_emp0 = smem.allocate(Int64, 8)
        mbar_emp1 = smem.allocate(Int64, 8)
        taddr = smem.allocate(Int32, 4)

        smem_base = Int32(buf_ptr.toint())
        q_ctas_total = Int32(NUM_Q) * q_cph

        head = Int32(0)
        worker = Int32(0)
        my_cph = Int32(0)
        if cta_id < q_ctas_total:
            head = cta_id // q_cph
            worker = cta_id - head * q_cph
            my_cph = q_cph
        else:
            k_idx = cta_id - q_ctas_total
            head = Int32(NUM_Q) + (k_idx // k_cph)
            worker = k_idx - (k_idx // k_cph) * k_cph
            my_cph = k_cph

        total_tokens = num_decodes * Int32(self.decode_rows)
        total_tiles = (total_tokens + Int32(31)) >> Int32(5)

        if warp == Int32(0):
            tmem_alloc_64(Int32(taddr.toint()))
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(mbar_mma0, 1)
                cute.arch.mbarrier_init(mbar_mma1, 1)
                cute.arch.mbarrier_init(mbar_emp0, 1)
                cute.arch.mbarrier_init(mbar_emp1, 1)
                cute.arch.mbarrier_init_fence()

        # Load W_smem (64 KB) ONCE per CTA BEFORE PDL wait
        w_smem_base = smem_base + Int32(self.off_w)
        wg_head = wg_ptr + Int64(head) * Int64(2 * HEAD_DIM * HEAD_DIM * 2)
        for ci in cutlass.range_constexpr(8):
            idx = Int32(ci * 512) + tid
            k_row = idx >> Int32(4)
            c_dst = _perm_chunk(idx & Int32(15))
            kblk = k_row >> Int32(6)
            k_in = k_row & Int32(63)
            swiz_c = (c_dst & Int32(7)) ^ (k_in & Int32(7))
            s_off = (
                kblk * Int32(1024)
                + (c_dst >> Int32(3)) * Int32(512)
                + k_in * Int32(8)
                + swiz_c
            ) * Int32(16)
            cp_async_16(w_smem_base + s_off, wg_head + Int64(idx * Int32(16)))
        cp_async_commit()

        stat_base = smem_base + Int32(self.off_stat)
        head_ch_base = head * Int32(HEAD_DIM)
        if tid < Int32(128):
            ch = head_ch_base + tid
            st_shared_f32(
                stat_base + tid * Int32(4),
                self._load_static_f32(wd_ptr, ch * Int32(2), self.wd_fp32),
            )
        elif tid < Int32(256):
            ch_loc = tid - Int32(128)
            ch = head_ch_base + ch_loc
            st_shared_f32(
                stat_base + (Int32(128) + ch_loc) * Int32(4),
                self._load_static_f32(wd_ptr, ch * Int32(2) + Int32(1), self.wd_fp32),
            )
        elif tid < Int32(384):
            ch_loc = tid - Int32(256)
            ch = head_ch_base + ch_loc
            st_shared_f32(
                stat_base + (Int32(256) + ch_loc) * Int32(4),
                self._load_static_f32(bd_ptr, ch, self.wd_fp32),
            )
        else:
            ch_loc = tid - Int32(384)
            ch = head_ch_base + ch_loc
            st_shared_f32(
                stat_base + (Int32(384) + ch_loc) * Int32(4),
                self._load_static_f32(bg_ptr, ch, self.wd_fp32),
            )

        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        cp_async_wait_all()
        # tcgen05.mma reads W_smem through the async proxy; cp.async wrote it
        # through the generic proxy
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()
        tmem_base = ld_shared_i32(Int32(taddr.toint()))

        d_smem_root = smem_base + Int32(self.off_d)
        res_smem_root = smem_base + Int32(self.off_res)

        if warp < Int32(8):
            # --- PRODUCER + UMMA ISSUER (warps 0..7, 256 threads) ---
            wg = warp >> Int32(2)
            e_tid = tid & Int32(127)
            col_chunk = e_tid & Int32(15)
            row8 = e_tid >> Int32(4)
            ch_base = head_ch_base + col_chunk * Int32(8)
            col_chunk_perm = _perm_chunk(col_chunk)
            x_buf = smem_base + Int32(self.off_x) + wg * Int32(self.x_slot_bytes)

            c_off_b = col_chunk * Int32(32)
            wp0, wp1, wp2, wp3 = ld_shared_f32x4_nc(stat_base + c_off_b)
            wp4, wp5, wp6, wp7 = ld_shared_f32x4_nc(stat_base + c_off_b + Int32(16))
            wc0, wc1, wc2, wc3 = ld_shared_f32x4_nc(stat_base + Int32(512) + c_off_b)
            wc4, wc5, wc6, wc7 = ld_shared_f32x4_nc(
                stat_base + Int32(512) + c_off_b + Int32(16)
            )
            bd0, bd1, bd2, bd3 = ld_shared_f32x4_nc(stat_base + Int32(1024) + c_off_b)
            bd4, bd5, bd6, bd7 = ld_shared_f32x4_nc(
                stat_base + Int32(1024) + c_off_b + Int32(16)
            )
            kblk_d0 = col_chunk >> Int32(3)
            kblk_d1 = Int32(2) + (col_chunk >> Int32(3))
            c_sub_d = col_chunk & Int32(7)
            idesc = _tcgen05.make_bf16_idesc(128, 32, transpose_A=True)

            tile_idx = worker
            it = Int32(0)
            while tile_idx < total_tiles:
                stage = it & Int32(1)
                if it >= Int32(2):
                    if tid == Int32(0):
                        prev_ph = ((it - Int32(2)) >> Int32(1)) & Int32(1)
                        if stage == Int32(0):
                            cute.arch.mbarrier_wait(mbar_emp0, prev_ph)
                        else:
                            cute.arch.mbarrier_wait(mbar_emp1, prev_ph)
                    bar_sync(1, 256)

                d_smem_base = d_smem_root + stage * Int32(16384)
                res_smem_base = res_smem_root + stage * Int32(16384)

                if cutlass.const_expr(self.decode_rows == 16):
                    req = tile_idx * Int32(2) + wg
                    if req < num_decodes:
                        start = req * Int32(16)
                        row_g0 = proj_ptr + Int64(start + row8) * Int64(
                            stride_proj
                        ) * Int64(2)
                        row_g1 = proj_ptr + Int64(start + Int32(8) + row8) * Int64(
                            stride_proj
                        ) * Int64(2)
                        xa0, xa1, xa2, xa3 = ld_global_u32x4(
                            row_g0 + Int64(ch_base * Int32(2))
                        )
                        xb0, xb1, xb2, xb3 = ld_global_u32x4(
                            row_g1 + Int64(ch_base * Int32(2))
                        )
                        slot = ld_global_i32(
                            slot_d_ptr + Int64(req) * Int64(stride_slot_d) * Int64(4)
                        )
                        slot64 = Int64(slot if slot > Int32(0) else Int32(0))
                        start_pos = Int32(
                            ld_global_i64(positions_ptr + Int64(start) * Int64(8))
                        )

                        if head < Int32(NUM_Q):
                            k_off = (Int32(NUM_Q) + (head // Int32(GROUP))) * Int32(
                                HEAD_DIM
                            ) + col_chunk * Int32(8)
                            ka0, ka1, ka2, ka3 = ld_global_u32x4(
                                row_g0 + Int64(k_off * Int32(2))
                            )
                            kb0, kb1, kb2, kb3 = ld_global_u32x4(
                                row_g1 + Int64(k_off * Int32(2))
                            )
                            hw0 = Uint32(0)
                            hw1 = Uint32(0)
                            hw2 = Uint32(0)
                            hw3 = Uint32(0)
                            if row8 < Int32(2):
                                ring = (
                                    start_pos + Int32(self.state_w - 2) + row8
                                ) % Int32(self.state_w)
                                hw0, hw1, hw2, hw3 = ld_global_u32x4(
                                    conv_state_ptr
                                    + (
                                        slot64 * Int64(stride_conv_state)
                                        + Int64(ring * QK_DIM + ch_base)
                                    )
                                    * Int64(2)
                                )
                            st_shared_u32x4(
                                x_buf
                                + ((row8 + Int32(2)) * Int32(16) + col_chunk)
                                * Int32(16),
                                xa0,
                                xa1,
                                xa2,
                                xa3,
                            )
                            st_shared_u32x4(
                                x_buf
                                + ((row8 + Int32(10)) * Int32(16) + col_chunk)
                                * Int32(16),
                                xb0,
                                xb1,
                                xb2,
                                xb3,
                            )
                            f0, f1 = unpack_bf16x2(xa0)
                            f2, f3 = unpack_bf16x2(xa1)
                            f4, f5 = unpack_bf16x2(xa2)
                            f6, f7 = unpack_bf16x2(xa3)
                            g0, g1 = unpack_bf16x2(ka0)
                            g2, g3 = unpack_bf16x2(ka1)
                            g4, g5 = unpack_bf16x2(ka2)
                            g6, g7 = unpack_bf16x2(ka3)
                            res0 = res_smem_base + (
                                (wg * Int32(16) + row8) * Int32(128)
                                + col_chunk_perm * Int32(8)
                            ) * Int32(4)
                            st_shared_f32x4(
                                res0,
                                Float32(0.5) * (f0 + g0),
                                Float32(0.5) * (f1 + g1),
                                Float32(0.5) * (f2 + g2),
                                Float32(0.5) * (f3 + g3),
                            )
                            st_shared_f32x4(
                                res0 + Int32(16),
                                Float32(0.5) * (f4 + g4),
                                Float32(0.5) * (f5 + g5),
                                Float32(0.5) * (f6 + g6),
                                Float32(0.5) * (f7 + g7),
                            )
                            f0, f1 = unpack_bf16x2(xb0)
                            f2, f3 = unpack_bf16x2(xb1)
                            f4, f5 = unpack_bf16x2(xb2)
                            f6, f7 = unpack_bf16x2(xb3)
                            g0, g1 = unpack_bf16x2(kb0)
                            g2, g3 = unpack_bf16x2(kb1)
                            g4, g5 = unpack_bf16x2(kb2)
                            g6, g7 = unpack_bf16x2(kb3)
                            res1 = res_smem_base + (
                                (wg * Int32(16) + Int32(8) + row8) * Int32(128)
                                + col_chunk_perm * Int32(8)
                            ) * Int32(4)
                            st_shared_f32x4(
                                res1,
                                Float32(0.5) * (f0 + g0),
                                Float32(0.5) * (f1 + g1),
                                Float32(0.5) * (f2 + g2),
                                Float32(0.5) * (f3 + g3),
                            )
                            st_shared_f32x4(
                                res1 + Int32(16),
                                Float32(0.5) * (f4 + g4),
                                Float32(0.5) * (f5 + g5),
                                Float32(0.5) * (f6 + g6),
                                Float32(0.5) * (f7 + g7),
                            )
                            if row8 < Int32(2):
                                st_shared_u32x4(
                                    x_buf + (row8 * Int32(16) + col_chunk) * Int32(16),
                                    hw0,
                                    hw1,
                                    hw2,
                                    hw3,
                                )
                        else:
                            q_grp_base = (head - Int32(NUM_Q)) * Int32(GROUP) * Int32(
                                HEAD_DIM
                            ) + col_chunk * Int32(8)
                            inv_g = Float32(1.0 / float(GROUP))
                            q00, q01, q02, q03 = ld_global_u32x4(
                                row_g0 + Int64((q_grp_base + Int32(0)) * Int32(2))
                            )
                            q10, q11, q12, q13 = ld_global_u32x4(
                                row_g0
                                + Int64((q_grp_base + Int32(HEAD_DIM)) * Int32(2))
                            )
                            q20, q21, q22, q23 = ld_global_u32x4(
                                row_g0
                                + Int64((q_grp_base + Int32(2 * HEAD_DIM)) * Int32(2))
                            )
                            q30, q31, q32, q33 = ld_global_u32x4(
                                row_g0
                                + Int64((q_grp_base + Int32(3 * HEAD_DIM)) * Int32(2))
                            )
                            hw0 = Uint32(0)
                            hw1 = Uint32(0)
                            hw2 = Uint32(0)
                            hw3 = Uint32(0)
                            if row8 < Int32(2):
                                ring = (
                                    start_pos + Int32(self.state_w - 2) + row8
                                ) % Int32(self.state_w)
                                hw0, hw1, hw2, hw3 = ld_global_u32x4(
                                    conv_state_ptr
                                    + (
                                        slot64 * Int64(stride_conv_state)
                                        + Int64(ring * QK_DIM + ch_base)
                                    )
                                    * Int64(2)
                                )
                            st_shared_u32x4(
                                x_buf
                                + ((row8 + Int32(2)) * Int32(16) + col_chunk)
                                * Int32(16),
                                xa0,
                                xa1,
                                xa2,
                                xa3,
                            )
                            st_shared_u32x4(
                                x_buf
                                + ((row8 + Int32(10)) * Int32(16) + col_chunk)
                                * Int32(16),
                                xb0,
                                xb1,
                                xb2,
                                xb3,
                            )
                            a0, a1 = unpack_bf16x2(q00)
                            a2, a3 = unpack_bf16x2(q01)
                            a4, a5 = unpack_bf16x2(q02)
                            a6, a7 = unpack_bf16x2(q03)
                            b0, b1 = unpack_bf16x2(q10)
                            b2, b3 = unpack_bf16x2(q11)
                            b4, b5 = unpack_bf16x2(q12)
                            b6, b7 = unpack_bf16x2(q13)
                            a0 += b0
                            a1 += b1
                            a2 += b2
                            a3 += b3
                            a4 += b4
                            a5 += b5
                            a6 += b6
                            a7 += b7
                            b0, b1 = unpack_bf16x2(q20)
                            b2, b3 = unpack_bf16x2(q21)
                            b4, b5 = unpack_bf16x2(q22)
                            b6, b7 = unpack_bf16x2(q23)
                            a0 += b0
                            a1 += b1
                            a2 += b2
                            a3 += b3
                            a4 += b4
                            a5 += b5
                            a6 += b6
                            a7 += b7
                            b0, b1 = unpack_bf16x2(q30)
                            b2, b3 = unpack_bf16x2(q31)
                            b4, b5 = unpack_bf16x2(q32)
                            b6, b7 = unpack_bf16x2(q33)
                            a0 += b0
                            a1 += b1
                            a2 += b2
                            a3 += b3
                            a4 += b4
                            a5 += b5
                            a6 += b6
                            a7 += b7
                            q00, q01, q02, q03 = ld_global_u32x4(
                                row_g1 + Int64((q_grp_base + Int32(0)) * Int32(2))
                            )
                            q10, q11, q12, q13 = ld_global_u32x4(
                                row_g1
                                + Int64((q_grp_base + Int32(HEAD_DIM)) * Int32(2))
                            )
                            q20, q21, q22, q23 = ld_global_u32x4(
                                row_g1
                                + Int64((q_grp_base + Int32(2 * HEAD_DIM)) * Int32(2))
                            )
                            q30, q31, q32, q33 = ld_global_u32x4(
                                row_g1
                                + Int64((q_grp_base + Int32(3 * HEAD_DIM)) * Int32(2))
                            )
                            f0, f1 = unpack_bf16x2(xa0)
                            f2, f3 = unpack_bf16x2(xa1)
                            f4, f5 = unpack_bf16x2(xa2)
                            f6, f7 = unpack_bf16x2(xa3)
                            res0 = res_smem_base + (
                                (wg * Int32(16) + row8) * Int32(128)
                                + col_chunk_perm * Int32(8)
                            ) * Int32(4)
                            st_shared_f32x4(
                                res0,
                                Float32(0.5) * fma_f32(a0, inv_g, f0),
                                Float32(0.5) * fma_f32(a1, inv_g, f1),
                                Float32(0.5) * fma_f32(a2, inv_g, f2),
                                Float32(0.5) * fma_f32(a3, inv_g, f3),
                            )
                            st_shared_f32x4(
                                res0 + Int32(16),
                                Float32(0.5) * fma_f32(a4, inv_g, f4),
                                Float32(0.5) * fma_f32(a5, inv_g, f5),
                                Float32(0.5) * fma_f32(a6, inv_g, f6),
                                Float32(0.5) * fma_f32(a7, inv_g, f7),
                            )
                            a0, a1 = unpack_bf16x2(q00)
                            a2, a3 = unpack_bf16x2(q01)
                            a4, a5 = unpack_bf16x2(q02)
                            a6, a7 = unpack_bf16x2(q03)
                            b0, b1 = unpack_bf16x2(q10)
                            b2, b3 = unpack_bf16x2(q11)
                            b4, b5 = unpack_bf16x2(q12)
                            b6, b7 = unpack_bf16x2(q13)
                            a0 += b0
                            a1 += b1
                            a2 += b2
                            a3 += b3
                            a4 += b4
                            a5 += b5
                            a6 += b6
                            a7 += b7
                            b0, b1 = unpack_bf16x2(q20)
                            b2, b3 = unpack_bf16x2(q21)
                            b4, b5 = unpack_bf16x2(q22)
                            b6, b7 = unpack_bf16x2(q23)
                            a0 += b0
                            a1 += b1
                            a2 += b2
                            a3 += b3
                            a4 += b4
                            a5 += b5
                            a6 += b6
                            a7 += b7
                            b0, b1 = unpack_bf16x2(q30)
                            b2, b3 = unpack_bf16x2(q31)
                            b4, b5 = unpack_bf16x2(q32)
                            b6, b7 = unpack_bf16x2(q33)
                            a0 += b0
                            a1 += b1
                            a2 += b2
                            a3 += b3
                            a4 += b4
                            a5 += b5
                            a6 += b6
                            a7 += b7
                            f0, f1 = unpack_bf16x2(xb0)
                            f2, f3 = unpack_bf16x2(xb1)
                            f4, f5 = unpack_bf16x2(xb2)
                            f6, f7 = unpack_bf16x2(xb3)
                            res1 = res_smem_base + (
                                (wg * Int32(16) + Int32(8) + row8) * Int32(128)
                                + col_chunk_perm * Int32(8)
                            ) * Int32(4)
                            st_shared_f32x4(
                                res1,
                                Float32(0.5) * fma_f32(a0, inv_g, f0),
                                Float32(0.5) * fma_f32(a1, inv_g, f1),
                                Float32(0.5) * fma_f32(a2, inv_g, f2),
                                Float32(0.5) * fma_f32(a3, inv_g, f3),
                            )
                            st_shared_f32x4(
                                res1 + Int32(16),
                                Float32(0.5) * fma_f32(a4, inv_g, f4),
                                Float32(0.5) * fma_f32(a5, inv_g, f5),
                                Float32(0.5) * fma_f32(a6, inv_g, f6),
                                Float32(0.5) * fma_f32(a7, inv_g, f7),
                            )
                            if row8 < Int32(2):
                                st_shared_u32x4(
                                    x_buf + (row8 * Int32(16) + col_chunk) * Int32(16),
                                    hw0,
                                    hw1,
                                    hw2,
                                    hw3,
                                )

                        if wg == Int32(0):
                            bar_sync(3, 128)
                        else:
                            bar_sync(4, 128)

                        if cutlass.const_expr(self.commit):  # noqa: SIM102
                            if slot >= Int32(0):
                                w_ring0 = (start_pos + row8) % Int32(self.state_w)
                                w_ring1 = (start_pos + Int32(8) + row8) % Int32(
                                    self.state_w
                                )
                                st_global_u32x4(
                                    conv_state_ptr
                                    + (
                                        Int64(slot) * Int64(stride_conv_state)
                                        + Int64(w_ring0 * QK_DIM + ch_base)
                                    )
                                    * Int64(2),
                                    xa0,
                                    xa1,
                                    xa2,
                                    xa3,
                                )
                                st_global_u32x4(
                                    conv_state_ptr
                                    + (
                                        Int64(slot) * Int64(stride_conv_state)
                                        + Int64(w_ring1 * QK_DIM + ch_base)
                                    )
                                    * Int64(2),
                                    xb0,
                                    xb1,
                                    xb2,
                                    xb3,
                                )

                        for hi in cutlass.range_constexpr(2):
                            j = Int32(hi * 8) + row8
                            pw0, pw1, pw2, pw3 = ld_shared_u32x4_nc(
                                x_buf + (j * Int32(16) + col_chunk) * Int32(16)
                            )
                            cw0, cw1, cw2, cw3 = ld_shared_u32x4_nc(
                                x_buf
                                + ((j + Int32(1)) * Int32(16) + col_chunk) * Int32(16)
                            )
                            pf0, pf1 = unpack_bf16x2(pw0)
                            pf2, pf3 = unpack_bf16x2(pw1)
                            pf4, pf5 = unpack_bf16x2(pw2)
                            pf6, pf7 = unpack_bf16x2(pw3)
                            cf0, cf1 = unpack_bf16x2(cw0)
                            cf2, cf3 = unpack_bf16x2(cw1)
                            cf4, cf5 = unpack_bf16x2(cw2)
                            cf6, cf7 = unpack_bf16x2(cw3)
                            dw0 = pack_bf16x2(
                                fma_f32(wc0, cf0, fma_f32(wp0, pf0, bd0)),
                                fma_f32(wc1, cf1, fma_f32(wp1, pf1, bd1)),
                            )
                            dw1 = pack_bf16x2(
                                fma_f32(wc2, cf2, fma_f32(wp2, pf2, bd2)),
                                fma_f32(wc3, cf3, fma_f32(wp3, pf3, bd3)),
                            )
                            dw2 = pack_bf16x2(
                                fma_f32(wc4, cf4, fma_f32(wp4, pf4, bd4)),
                                fma_f32(wc5, cf5, fma_f32(wp5, pf5, bd5)),
                            )
                            dw3 = pack_bf16x2(
                                fma_f32(wc6, cf6, fma_f32(wp6, pf6, bd6)),
                                fma_f32(wc7, cf7, fma_f32(wp7, pf7, bd7)),
                            )
                            t_row0 = wg * Int32(16) + j
                            sw0 = c_sub_d ^ (t_row0 & Int32(7))
                            st_shared_u32x4(
                                d_smem_base
                                + (kblk_d0 * Int32(256) + t_row0 * Int32(8) + sw0)
                                * Int32(16),
                                dw0,
                                dw1,
                                dw2,
                                dw3,
                            )
                            if j >= Int32(1):
                                t_row1 = t_row0 - Int32(1)
                                sw1 = c_sub_d ^ (t_row1 & Int32(7))
                                st_shared_u32x4(
                                    d_smem_base
                                    + (kblk_d1 * Int32(256) + t_row1 * Int32(8) + sw1)
                                    * Int32(16),
                                    dw0,
                                    dw1,
                                    dw2,
                                    dw3,
                                )
                        if row8 == Int32(7):
                            pw0, pw1, pw2, pw3 = ld_shared_u32x4_nc(
                                x_buf + (Int32(16) * Int32(16) + col_chunk) * Int32(16)
                            )
                            cw0, cw1, cw2, cw3 = ld_shared_u32x4_nc(
                                x_buf + (Int32(17) * Int32(16) + col_chunk) * Int32(16)
                            )
                            pf0, pf1 = unpack_bf16x2(pw0)
                            pf2, pf3 = unpack_bf16x2(pw1)
                            pf4, pf5 = unpack_bf16x2(pw2)
                            pf6, pf7 = unpack_bf16x2(pw3)
                            cf0, cf1 = unpack_bf16x2(cw0)
                            cf2, cf3 = unpack_bf16x2(cw1)
                            cf4, cf5 = unpack_bf16x2(cw2)
                            cf6, cf7 = unpack_bf16x2(cw3)
                            dw0 = pack_bf16x2(
                                fma_f32(wc0, cf0, fma_f32(wp0, pf0, bd0)),
                                fma_f32(wc1, cf1, fma_f32(wp1, pf1, bd1)),
                            )
                            dw1 = pack_bf16x2(
                                fma_f32(wc2, cf2, fma_f32(wp2, pf2, bd2)),
                                fma_f32(wc3, cf3, fma_f32(wp3, pf3, bd3)),
                            )
                            dw2 = pack_bf16x2(
                                fma_f32(wc4, cf4, fma_f32(wp4, pf4, bd4)),
                                fma_f32(wc5, cf5, fma_f32(wp5, pf5, bd5)),
                            )
                            dw3 = pack_bf16x2(
                                fma_f32(wc6, cf6, fma_f32(wp6, pf6, bd6)),
                                fma_f32(wc7, cf7, fma_f32(wp7, pf7, bd7)),
                            )
                            t_row1 = wg * Int32(16) + Int32(15)
                            sw1 = c_sub_d ^ (t_row1 & Int32(7))
                            st_shared_u32x4(
                                d_smem_base
                                + (kblk_d1 * Int32(256) + t_row1 * Int32(8) + sw1)
                                * Int32(16),
                                dw0,
                                dw1,
                                dw2,
                                dw3,
                            )
                else:
                    # General decode_rows path (e.g. TF Draft DR=17, commit=False)
                    t_half_base = tile_idx * Int32(32) + wg * Int32(16)
                    t_a = t_half_base + row8
                    t_b = t_half_base + Int32(8) + row8
                    has_a = t_a < total_tokens
                    has_b = t_b < total_tokens
                    rg_a = proj_ptr + Int64(t_a) * Int64(stride_proj) * Int64(2)
                    rg_b = proj_ptr + Int64(t_b) * Int64(stride_proj) * Int64(2)

                    xa0 = Uint32(0)
                    xa1 = Uint32(0)
                    xa2 = Uint32(0)
                    xa3 = Uint32(0)
                    xb0 = Uint32(0)
                    xb1 = Uint32(0)
                    xb2 = Uint32(0)
                    xb3 = Uint32(0)
                    if has_a:
                        xa0, xa1, xa2, xa3 = ld_global_u32x4(
                            rg_a + Int64(ch_base * Int32(2))
                        )
                    if has_b:
                        xb0, xb1, xb2, xb3 = ld_global_u32x4(
                            rg_b + Int64(ch_base * Int32(2))
                        )

                    req0_h = Int32(0)
                    loc0_h = Int32(0)
                    j_b = Int32(32)
                    hw0 = Uint32(0)
                    hw1 = Uint32(0)
                    hw2 = Uint32(0)
                    hw3 = Uint32(0)
                    hwb0 = Uint32(0)
                    hwb1 = Uint32(0)
                    hwb2 = Uint32(0)
                    hwb3 = Uint32(0)
                    if t_half_base < total_tokens:
                        req0_h = t_half_base // Int32(self.decode_rows)
                        start0_h = req0_h * Int32(self.decode_rows)
                        loc0_h = t_half_base - start0_h
                        j_b = Int32(self.decode_rows) - loc0_h
                        if row8 < Int32(2):
                            if loc0_h + row8 >= Int32(2):
                                hw0, hw1, hw2, hw3 = ld_global_u32x4(
                                    proj_ptr
                                    + (
                                        Int64(t_half_base - Int32(2) + row8)
                                        * Int64(stride_proj)
                                        + Int64(ch_base)
                                    )
                                    * Int64(2)
                                )
                            else:
                                slot0_h = ld_global_i32(
                                    slot_d_ptr
                                    + Int64(req0_h) * Int64(stride_slot_d) * Int64(4)
                                )
                                slot0_64 = Int64(
                                    slot0_h if slot0_h > Int32(0) else Int32(0)
                                )
                                sp0 = Int32(
                                    ld_global_i64(
                                        positions_ptr + Int64(start0_h) * Int64(8)
                                    )
                                )
                                ring0 = (
                                    sp0 + Int32(self.state_w - 2) + loc0_h + row8
                                ) % Int32(self.state_w)
                                hw0, hw1, hw2, hw3 = ld_global_u32x4(
                                    conv_state_ptr
                                    + (
                                        slot0_64 * Int64(stride_conv_state)
                                        + Int64(ring0 * QK_DIM + ch_base)
                                    )
                                    * Int64(2)
                                )
                            if cutlass.const_expr(self.decode_rows >= 16):  # noqa: SIM102
                                if j_b < Int32(16) and (
                                    req0_h + Int32(1) < num_decodes
                                ):
                                    req1_h = req0_h + Int32(1)
                                    start1_h = req1_h * Int32(self.decode_rows)
                                    slot1_h = ld_global_i32(
                                        slot_d_ptr
                                        + Int64(req1_h)
                                        * Int64(stride_slot_d)
                                        * Int64(4)
                                    )
                                    slot1_64 = Int64(
                                        slot1_h if slot1_h > Int32(0) else Int32(0)
                                    )
                                    sp1 = Int32(
                                        ld_global_i64(
                                            positions_ptr + Int64(start1_h) * Int64(8)
                                        )
                                    )
                                    ring1 = (
                                        sp1 + Int32(self.state_w - 2) + row8
                                    ) % Int32(self.state_w)
                                    hwb0, hwb1, hwb2, hwb3 = ld_global_u32x4(
                                        conv_state_ptr
                                        + (
                                            slot1_64 * Int64(stride_conv_state)
                                            + Int64(ring1 * QK_DIM + ch_base)
                                        )
                                        * Int64(2)
                                    )

                    if head < Int32(NUM_Q):
                        k_off = (Int32(NUM_Q) + (head // Int32(GROUP))) * Int32(
                            HEAD_DIM
                        ) + col_chunk * Int32(8)
                        ka0 = Uint32(0)
                        ka1 = Uint32(0)
                        ka2 = Uint32(0)
                        ka3 = Uint32(0)
                        kb0 = Uint32(0)
                        kb1 = Uint32(0)
                        kb2 = Uint32(0)
                        kb3 = Uint32(0)
                        if has_a:
                            ka0, ka1, ka2, ka3 = ld_global_u32x4(
                                rg_a + Int64(k_off * Int32(2))
                            )
                        if has_b:
                            kb0, kb1, kb2, kb3 = ld_global_u32x4(
                                rg_b + Int64(k_off * Int32(2))
                            )
                        if has_a:
                            st_shared_u32x4(
                                x_buf
                                + ((row8 + Int32(2)) * Int32(16) + col_chunk)
                                * Int32(16),
                                xa0,
                                xa1,
                                xa2,
                                xa3,
                            )
                            f0, f1 = unpack_bf16x2(xa0)
                            f2, f3 = unpack_bf16x2(xa1)
                            f4, f5 = unpack_bf16x2(xa2)
                            f6, f7 = unpack_bf16x2(xa3)
                            g0, g1 = unpack_bf16x2(ka0)
                            g2, g3 = unpack_bf16x2(ka1)
                            g4, g5 = unpack_bf16x2(ka2)
                            g6, g7 = unpack_bf16x2(ka3)
                            res0 = res_smem_base + (
                                (wg * Int32(16) + row8) * Int32(128)
                                + col_chunk_perm * Int32(8)
                            ) * Int32(4)
                            st_shared_f32x4(
                                res0,
                                Float32(0.5) * (f0 + g0),
                                Float32(0.5) * (f1 + g1),
                                Float32(0.5) * (f2 + g2),
                                Float32(0.5) * (f3 + g3),
                            )
                            st_shared_f32x4(
                                res0 + Int32(16),
                                Float32(0.5) * (f4 + g4),
                                Float32(0.5) * (f5 + g5),
                                Float32(0.5) * (f6 + g6),
                                Float32(0.5) * (f7 + g7),
                            )
                        if has_b:
                            st_shared_u32x4(
                                x_buf
                                + ((row8 + Int32(10)) * Int32(16) + col_chunk)
                                * Int32(16),
                                xb0,
                                xb1,
                                xb2,
                                xb3,
                            )
                            f0, f1 = unpack_bf16x2(xb0)
                            f2, f3 = unpack_bf16x2(xb1)
                            f4, f5 = unpack_bf16x2(xb2)
                            f6, f7 = unpack_bf16x2(xb3)
                            g0, g1 = unpack_bf16x2(kb0)
                            g2, g3 = unpack_bf16x2(kb1)
                            g4, g5 = unpack_bf16x2(kb2)
                            g6, g7 = unpack_bf16x2(kb3)
                            res1 = res_smem_base + (
                                (wg * Int32(16) + Int32(8) + row8) * Int32(128)
                                + col_chunk_perm * Int32(8)
                            ) * Int32(4)
                            st_shared_f32x4(
                                res1,
                                Float32(0.5) * (f0 + g0),
                                Float32(0.5) * (f1 + g1),
                                Float32(0.5) * (f2 + g2),
                                Float32(0.5) * (f3 + g3),
                            )
                            st_shared_f32x4(
                                res1 + Int32(16),
                                Float32(0.5) * (f4 + g4),
                                Float32(0.5) * (f5 + g5),
                                Float32(0.5) * (f6 + g6),
                                Float32(0.5) * (f7 + g7),
                            )
                    else:
                        q_grp_base = (head - Int32(NUM_Q)) * Int32(GROUP) * Int32(
                            HEAD_DIM
                        ) + col_chunk * Int32(8)
                        inv_g = Float32(1.0 / float(GROUP))
                        if has_a:
                            q00, q01, q02, q03 = ld_global_u32x4(
                                rg_a + Int64((q_grp_base + Int32(0)) * Int32(2))
                            )
                            q10, q11, q12, q13 = ld_global_u32x4(
                                rg_a + Int64((q_grp_base + Int32(HEAD_DIM)) * Int32(2))
                            )
                            q20, q21, q22, q23 = ld_global_u32x4(
                                rg_a
                                + Int64((q_grp_base + Int32(2 * HEAD_DIM)) * Int32(2))
                            )
                            q30, q31, q32, q33 = ld_global_u32x4(
                                rg_a
                                + Int64((q_grp_base + Int32(3 * HEAD_DIM)) * Int32(2))
                            )
                            st_shared_u32x4(
                                x_buf
                                + ((row8 + Int32(2)) * Int32(16) + col_chunk)
                                * Int32(16),
                                xa0,
                                xa1,
                                xa2,
                                xa3,
                            )
                            a0, a1 = unpack_bf16x2(q00)
                            a2, a3 = unpack_bf16x2(q01)
                            a4, a5 = unpack_bf16x2(q02)
                            a6, a7 = unpack_bf16x2(q03)
                            b0, b1 = unpack_bf16x2(q10)
                            b2, b3 = unpack_bf16x2(q11)
                            b4, b5 = unpack_bf16x2(q12)
                            b6, b7 = unpack_bf16x2(q13)
                            a0 += b0
                            a1 += b1
                            a2 += b2
                            a3 += b3
                            a4 += b4
                            a5 += b5
                            a6 += b6
                            a7 += b7
                            b0, b1 = unpack_bf16x2(q20)
                            b2, b3 = unpack_bf16x2(q21)
                            b4, b5 = unpack_bf16x2(q22)
                            b6, b7 = unpack_bf16x2(q23)
                            a0 += b0
                            a1 += b1
                            a2 += b2
                            a3 += b3
                            a4 += b4
                            a5 += b5
                            a6 += b6
                            a7 += b7
                            b0, b1 = unpack_bf16x2(q30)
                            b2, b3 = unpack_bf16x2(q31)
                            b4, b5 = unpack_bf16x2(q32)
                            b6, b7 = unpack_bf16x2(q33)
                            a0 += b0
                            a1 += b1
                            a2 += b2
                            a3 += b3
                            a4 += b4
                            a5 += b5
                            a6 += b6
                            a7 += b7
                            f0, f1 = unpack_bf16x2(xa0)
                            f2, f3 = unpack_bf16x2(xa1)
                            f4, f5 = unpack_bf16x2(xa2)
                            f6, f7 = unpack_bf16x2(xa3)
                            res0 = res_smem_base + (
                                (wg * Int32(16) + row8) * Int32(128)
                                + col_chunk_perm * Int32(8)
                            ) * Int32(4)
                            st_shared_f32x4(
                                res0,
                                Float32(0.5) * fma_f32(a0, inv_g, f0),
                                Float32(0.5) * fma_f32(a1, inv_g, f1),
                                Float32(0.5) * fma_f32(a2, inv_g, f2),
                                Float32(0.5) * fma_f32(a3, inv_g, f3),
                            )
                            st_shared_f32x4(
                                res0 + Int32(16),
                                Float32(0.5) * fma_f32(a4, inv_g, f4),
                                Float32(0.5) * fma_f32(a5, inv_g, f5),
                                Float32(0.5) * fma_f32(a6, inv_g, f6),
                                Float32(0.5) * fma_f32(a7, inv_g, f7),
                            )
                        if has_b:
                            q00, q01, q02, q03 = ld_global_u32x4(
                                rg_b + Int64((q_grp_base + Int32(0)) * Int32(2))
                            )
                            q10, q11, q12, q13 = ld_global_u32x4(
                                rg_b + Int64((q_grp_base + Int32(HEAD_DIM)) * Int32(2))
                            )
                            q20, q21, q22, q23 = ld_global_u32x4(
                                rg_b
                                + Int64((q_grp_base + Int32(2 * HEAD_DIM)) * Int32(2))
                            )
                            q30, q31, q32, q33 = ld_global_u32x4(
                                rg_b
                                + Int64((q_grp_base + Int32(3 * HEAD_DIM)) * Int32(2))
                            )
                            st_shared_u32x4(
                                x_buf
                                + ((row8 + Int32(10)) * Int32(16) + col_chunk)
                                * Int32(16),
                                xb0,
                                xb1,
                                xb2,
                                xb3,
                            )
                            a0, a1 = unpack_bf16x2(q00)
                            a2, a3 = unpack_bf16x2(q01)
                            a4, a5 = unpack_bf16x2(q02)
                            a6, a7 = unpack_bf16x2(q03)
                            b0, b1 = unpack_bf16x2(q10)
                            b2, b3 = unpack_bf16x2(q11)
                            b4, b5 = unpack_bf16x2(q12)
                            b6, b7 = unpack_bf16x2(q13)
                            a0 += b0
                            a1 += b1
                            a2 += b2
                            a3 += b3
                            a4 += b4
                            a5 += b5
                            a6 += b6
                            a7 += b7
                            b0, b1 = unpack_bf16x2(q20)
                            b2, b3 = unpack_bf16x2(q21)
                            b4, b5 = unpack_bf16x2(q22)
                            b6, b7 = unpack_bf16x2(q23)
                            a0 += b0
                            a1 += b1
                            a2 += b2
                            a3 += b3
                            a4 += b4
                            a5 += b5
                            a6 += b6
                            a7 += b7
                            b0, b1 = unpack_bf16x2(q30)
                            b2, b3 = unpack_bf16x2(q31)
                            b4, b5 = unpack_bf16x2(q32)
                            b6, b7 = unpack_bf16x2(q33)
                            a0 += b0
                            a1 += b1
                            a2 += b2
                            a3 += b3
                            a4 += b4
                            a5 += b5
                            a6 += b6
                            a7 += b7
                            f0, f1 = unpack_bf16x2(xb0)
                            f2, f3 = unpack_bf16x2(xb1)
                            f4, f5 = unpack_bf16x2(xb2)
                            f6, f7 = unpack_bf16x2(xb3)
                            res1 = res_smem_base + (
                                (wg * Int32(16) + Int32(8) + row8) * Int32(128)
                                + col_chunk_perm * Int32(8)
                            ) * Int32(4)
                            st_shared_f32x4(
                                res1,
                                Float32(0.5) * fma_f32(a0, inv_g, f0),
                                Float32(0.5) * fma_f32(a1, inv_g, f1),
                                Float32(0.5) * fma_f32(a2, inv_g, f2),
                                Float32(0.5) * fma_f32(a3, inv_g, f3),
                            )
                            st_shared_f32x4(
                                res1 + Int32(16),
                                Float32(0.5) * fma_f32(a4, inv_g, f4),
                                Float32(0.5) * fma_f32(a5, inv_g, f5),
                                Float32(0.5) * fma_f32(a6, inv_g, f6),
                                Float32(0.5) * fma_f32(a7, inv_g, f7),
                            )

                    if row8 < Int32(2):
                        st_shared_u32x4(
                            x_buf + (row8 * Int32(16) + col_chunk) * Int32(16),
                            hw0,
                            hw1,
                            hw2,
                            hw3,
                        )
                        if cutlass.const_expr(self.decode_rows >= 16):
                            st_shared_u32x4(
                                x_buf
                                + ((Int32(18) + row8) * Int32(16) + col_chunk)
                                * Int32(16),
                                hwb0,
                                hwb1,
                                hwb2,
                                hwb3,
                            )
                    if wg == Int32(0):
                        bar_sync(3, 128)
                    else:
                        bar_sync(4, 128)

                    for hi in cutlass.range_constexpr(2):
                        j = Int32(hi * 8) + row8
                        t_cur = t_half_base + j
                        t_row = wg * Int32(16) + j
                        sw = c_sub_d ^ (t_row & Int32(7))
                        if t_cur < total_tokens:
                            p0, p1, p2, p3 = ld_shared_u32x4_nc(
                                x_buf + (j * Int32(16) + col_chunk) * Int32(16)
                            )
                            m0, m1, m2, m3 = ld_shared_u32x4_nc(
                                x_buf
                                + ((j + Int32(1)) * Int32(16) + col_chunk) * Int32(16)
                            )
                            c0, c1, c2, c3 = ld_shared_u32x4_nc(
                                x_buf
                                + ((j + Int32(2)) * Int32(16) + col_chunk) * Int32(16)
                            )
                            if cutlass.const_expr(self.decode_rows >= 16):
                                if j == j_b:
                                    p0, p1, p2, p3 = ld_shared_u32x4_nc(
                                        x_buf
                                        + (Int32(18) * Int32(16) + col_chunk)
                                        * Int32(16)
                                    )
                                    m0, m1, m2, m3 = ld_shared_u32x4_nc(
                                        x_buf
                                        + (Int32(19) * Int32(16) + col_chunk)
                                        * Int32(16)
                                    )
                                elif j == j_b + Int32(1):
                                    p0, p1, p2, p3 = ld_shared_u32x4_nc(
                                        x_buf
                                        + (Int32(19) * Int32(16) + col_chunk)
                                        * Int32(16)
                                    )
                            else:
                                req_j = t_cur // Int32(self.decode_rows)
                                start_j = req_j * Int32(self.decode_rows)
                                loc_j = t_cur - start_j
                                if j > Int32(0) and loc_j < Int32(2):
                                    slot_j = ld_global_i32(
                                        slot_d_ptr
                                        + Int64(req_j) * Int64(stride_slot_d) * Int64(4)
                                    )
                                    slot_j64 = Int64(
                                        slot_j if slot_j > Int32(0) else Int32(0)
                                    )
                                    sp_j = Int32(
                                        ld_global_i64(
                                            positions_ptr + Int64(start_j) * Int64(8)
                                        )
                                    )
                                    r2_j = (
                                        sp_j + Int32(self.state_w - 2) + loc_j
                                    ) % Int32(self.state_w)
                                    p0, p1, p2, p3 = ld_global_u32x4(
                                        conv_state_ptr
                                        + (
                                            slot_j64 * Int64(stride_conv_state)
                                            + Int64(r2_j * QK_DIM + ch_base)
                                        )
                                        * Int64(2)
                                    )
                                    if loc_j == Int32(0):
                                        r1_j = (sp_j + Int32(self.state_w - 1)) % Int32(
                                            self.state_w
                                        )
                                        m0, m1, m2, m3 = ld_global_u32x4(
                                            conv_state_ptr
                                            + (
                                                slot_j64 * Int64(stride_conv_state)
                                                + Int64(r1_j * QK_DIM + ch_base)
                                            )
                                            * Int64(2)
                                        )
                            pf0, pf1 = unpack_bf16x2(p0)
                            pf2, pf3 = unpack_bf16x2(p1)
                            pf4, pf5 = unpack_bf16x2(p2)
                            pf6, pf7 = unpack_bf16x2(p3)
                            mf0, mf1 = unpack_bf16x2(m0)
                            mf2, mf3 = unpack_bf16x2(m1)
                            mf4, mf5 = unpack_bf16x2(m2)
                            mf6, mf7 = unpack_bf16x2(m3)
                            cf0, cf1 = unpack_bf16x2(c0)
                            cf2, cf3 = unpack_bf16x2(c1)
                            cf4, cf5 = unpack_bf16x2(c2)
                            cf6, cf7 = unpack_bf16x2(c3)
                            dw0_0 = pack_bf16x2(
                                fma_f32(wc0, mf0, fma_f32(wp0, pf0, bd0)),
                                fma_f32(wc1, mf1, fma_f32(wp1, pf1, bd1)),
                            )
                            dw0_1 = pack_bf16x2(
                                fma_f32(wc2, mf2, fma_f32(wp2, pf2, bd2)),
                                fma_f32(wc3, mf3, fma_f32(wp3, pf3, bd3)),
                            )
                            dw0_2 = pack_bf16x2(
                                fma_f32(wc4, mf4, fma_f32(wp4, pf4, bd4)),
                                fma_f32(wc5, mf5, fma_f32(wp5, pf5, bd5)),
                            )
                            dw0_3 = pack_bf16x2(
                                fma_f32(wc6, mf6, fma_f32(wp6, pf6, bd6)),
                                fma_f32(wc7, mf7, fma_f32(wp7, pf7, bd7)),
                            )
                            dw1_0 = pack_bf16x2(
                                fma_f32(wc0, cf0, fma_f32(wp0, mf0, bd0)),
                                fma_f32(wc1, cf1, fma_f32(wp1, mf1, bd1)),
                            )
                            dw1_1 = pack_bf16x2(
                                fma_f32(wc2, cf2, fma_f32(wp2, mf2, bd2)),
                                fma_f32(wc3, cf3, fma_f32(wp3, mf3, bd3)),
                            )
                            dw1_2 = pack_bf16x2(
                                fma_f32(wc4, cf4, fma_f32(wp4, mf4, bd4)),
                                fma_f32(wc5, cf5, fma_f32(wp5, mf5, bd5)),
                            )
                            dw1_3 = pack_bf16x2(
                                fma_f32(wc6, cf6, fma_f32(wp6, mf6, bd6)),
                                fma_f32(wc7, cf7, fma_f32(wp7, mf7, bd7)),
                            )
                            st_shared_u32x4(
                                d_smem_base
                                + (kblk_d0 * Int32(256) + t_row * Int32(8) + sw)
                                * Int32(16),
                                dw0_0,
                                dw0_1,
                                dw0_2,
                                dw0_3,
                            )
                            st_shared_u32x4(
                                d_smem_base
                                + (kblk_d1 * Int32(256) + t_row * Int32(8) + sw)
                                * Int32(16),
                                dw1_0,
                                dw1_1,
                                dw1_2,
                                dw1_3,
                            )

                # Make this thread's D_smem stores visible to tcgen05.mma
                cute.arch.fence_proxy("async.shared", space="cta")
                bar_sync(1, 256)

                if warp == Int32(0):
                    _tcgen05.fence_after_thread_sync()
                    tmem_s = tmem_base + stage * Int32(32)
                    for kblk in cutlass.range_constexpr(4):
                        a_desc = _make_sdesc_mn_sw128(
                            w_smem_base + Int32(kblk * 16384), 512
                        )
                        b_desc = _make_sdesc_k_sw128(d_smem_base + Int32(kblk * 4096))
                        for ks in cutlass.range_constexpr(4):
                            en_d = (kblk > 0) or (ks > 0)
                            _tcgen05.mma_f16(
                                tmem_s,
                                a_desc + Uint64(ks * 128),
                                b_desc + Uint64(ks * 2),
                                idesc,
                                en_d,
                            )
                    if stage == Int32(0):
                        _tcgen05.commit(mbar_mma0)
                    else:
                        _tcgen05.commit(mbar_mma1)

                tile_idx = tile_idx + my_cph
                it = it + Int32(1)
        else:
            # --- EPILOGUE (warps 8..15, 256 threads) ---
            tid_e = tid - Int32(256)
            wg = tid_e >> Int32(7)
            w_loc = (tid_e >> Int32(5)) & Int32(3)
            e_tid = tid_e & Int32(127)
            col_chunk = e_tid & Int32(15)
            row8 = e_tid >> Int32(4)
            ch_base = head_ch_base + col_chunk * Int32(8)
            c_orig = _perm_chunk(e_tid >> Int32(3)) * Int32(8) + (e_tid & Int32(7))
            bg_reg = ld_shared_f32_nc(stat_base + (Int32(384) + c_orig) * Int32(4))
            temp_scale = Float32(SQRT_HEAD_DIM)
            if head >= Int32(NUM_Q):
                temp_scale = Float32(SQRT_HEAD_DIM) * self._load_static_f32(
                    temp_ptr, head - Int32(NUM_Q), self.k_temp_fp32
                )

            cs_smem_root = smem_base + Int32(self.off_cs)
            out_smem_base = smem_base + Int32(self.off_out)
            norm_smem_base = smem_base + Int32(self.off_norm)
            out_buf = out_smem_base + wg * Int32(4096)
            t_cs = tid_e >> Int32(3)
            cs_chunk = tid_e & Int32(7)
            c_rope = w_loc * Int32(16) + (lane & Int32(15))
            is_hi_rope = lane >= Int32(16)

            tile_idx = worker
            it = Int32(0)
            if tile_idx < total_tiles:
                self._prefetch_cs(
                    cs_smem_root,
                    cos_sin_ptr,
                    positions_ptr,
                    stride_cos_sin,
                    tile_idx * Int32(32) + t_cs,
                    total_tokens,
                    t_cs,
                    cs_chunk,
                )

            while tile_idx < total_tiles:
                stage = it & Int32(1)
                next_tile = tile_idx + my_cph
                next_stage = stage ^ Int32(1)
                cs_smem_base = cs_smem_root + stage * Int32(8192)
                t_half_base = tile_idx * Int32(32) + wg * Int32(16)

                if next_tile < total_tiles:
                    self._prefetch_cs(
                        cs_smem_root + next_stage * Int32(8192),
                        cos_sin_ptr,
                        positions_ptr,
                        stride_cos_sin,
                        next_tile * Int32(32) + t_cs,
                        total_tokens,
                        t_cs,
                        cs_chunk,
                    )
                    cp_async_wait_1()
                else:
                    cp_async_wait_all()

                if tid_e == Int32(0):
                    ph = (it >> Int32(1)) & Int32(1)
                    if stage == Int32(0):
                        cute.arch.mbarrier_wait(mbar_mma0, ph)
                    else:
                        cute.arch.mbarrier_wait(mbar_mma1, ph)
                bar_sync(2, 256)
                _tcgen05.fence_after_thread_sync()

                res_smem_base = res_smem_root + stage * Int32(16384)
                tmem_s = tmem_base + stage * Int32(32)

                y = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
                if t_half_base < total_tokens:
                    vals = _tcgen05.ld(
                        w_loc * Int32(32), tmem_s + wg * Int32(16), "32x32b", 16
                    )
                    _tcgen05.wait_ld()
                    for j0 in cutlass.range_constexpr(0, 16, 8):
                        sq = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
                        for k in cutlass.range_constexpr(8):
                            r_v = ld_shared_f32_nc(
                                res_smem_base
                                + (
                                    (wg * Int32(16) + Int32(j0 + k)) * Int32(128)
                                    + e_tid
                                )
                                * Int32(4)
                            )
                            yv = vals[j0 + k] + bg_reg + r_v
                            y[j0 + k] = yv
                            sq[k] = yv * yv
                        for k in cutlass.range_constexpr(8):
                            sq[k] = sq[k] + cute.arch.shuffle_sync_bfly(sq[k], 16)
                        for k in cutlass.range_constexpr(8):
                            sq[k] = sq[k] + cute.arch.shuffle_sync_bfly(sq[k], 8)
                        for k in cutlass.range_constexpr(8):
                            sq[k] = sq[k] + cute.arch.shuffle_sync_bfly(sq[k], 4)
                        for k in cutlass.range_constexpr(8):
                            sq[k] = sq[k] + cute.arch.shuffle_sync_bfly(sq[k], 2)
                        for k in cutlass.range_constexpr(8):
                            sq[k] = sq[k] + cute.arch.shuffle_sync_bfly(sq[k], 1)
                        if lane == Int32(0):
                            for k in cutlass.range_constexpr(8):
                                st_shared_f32(
                                    norm_smem_base
                                    + (
                                        (wg * Int32(16) + Int32(j0 + k)) * Int32(4)
                                        + w_loc
                                    )
                                    * Int32(4),
                                    sq[k],
                                )

                _tcgen05.fence_before_thread_sync()
                bar_sync(2, 256)
                if tid_e == Int32(0):
                    if stage == Int32(0):
                        cute.arch.mbarrier_arrive(mbar_emp0)
                    else:
                        cute.arch.mbarrier_arrive(mbar_emp1)

                if t_half_base < total_tokens:
                    inv_lane = Float32(0.0)
                    if lane < Int32(16):
                        n_off = norm_smem_base + (wg * Int32(16) + lane) * Int32(16)
                        s0, s1, s2, s3 = ld_shared_f32x4_nc(n_off)
                        s_tot = max_f32(s0 + s1 + s2 + s3, Float32(1e-24))
                        inv_lane = div_rn_f32(temp_scale, sqrt_rn_f32(s_tot))

                    for j0 in cutlass.range_constexpr(0, 16, 4):
                        yr = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
                        for k in cutlass.range_constexpr(4):
                            yr[k] = y[j0 + k] * shfl_idx_f32(inv_lane, Int32(j0 + k))
                        if w_loc < Int32(2):
                            yp = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
                            for k in cutlass.range_constexpr(4):
                                yp[k] = cute.arch.shuffle_sync_bfly(yr[k], 16)
                            for k in cutlass.range_constexpr(4):
                                if cutlass.const_expr(self.cos_sin_bf16):
                                    cs_row = cs_smem_base + (
                                        (wg * Int32(16) + Int32(j0 + k)) * Int32(64)
                                    ) * Int32(2)
                                    c_v = ld_shared_bf16_as_f32_nc(
                                        cs_row + c_rope * Int32(2)
                                    )
                                    s_v = ld_shared_bf16_as_f32_nc(
                                        cs_row + (c_rope + Int32(HALF_ROT)) * Int32(2)
                                    )
                                else:
                                    cs_row = cs_smem_base + (
                                        (wg * Int32(16) + Int32(j0 + k)) * Int32(64)
                                    ) * Int32(4)
                                    c_v = ld_shared_f32_nc(cs_row + c_rope * Int32(4))
                                    s_v = ld_shared_f32_nc(
                                        cs_row + (c_rope + Int32(HALF_ROT)) * Int32(4)
                                    )
                                if is_hi_rope:
                                    yr[k] = fma_f32(yr[k], c_v, yp[k] * s_v)
                                else:
                                    yr[k] = fma_f32(yr[k], c_v, -(yp[k] * s_v))
                        yo = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
                        for k in cutlass.range_constexpr(4):
                            yo[k] = cute.arch.shuffle_sync_bfly(yr[k], 1)
                        if (lane & Int32(1)) == Int32(0):
                            for k in cutlass.range_constexpr(4):
                                st_shared_u32(
                                    out_buf + Int32((j0 + k) * 256) + c_orig * Int32(2),
                                    pack_bf16x2(yr[k], yo[k]),
                                )
                    if wg == Int32(0):
                        bar_sync(5, 128)
                    else:
                        bar_sync(6, 128)

                    ta = t_half_base + row8
                    tb = t_half_base + Int32(8) + row8
                    w0a, w1a, w2a, w3a = ld_shared_u32x4_nc(
                        out_buf + row8 * Int32(256) + col_chunk * Int32(16)
                    )
                    w0b, w1b, w2b, w3b = ld_shared_u32x4_nc(
                        out_buf + (row8 + Int32(8)) * Int32(256) + col_chunk * Int32(16)
                    )
                    if ta < total_tokens:
                        st_global_u32x4(
                            out_ptr
                            + (Int64(ta) * Int64(stride_out) + Int64(ch_base))
                            * Int64(2),
                            w0a,
                            w1a,
                            w2a,
                            w3a,
                        )
                        if cutlass.const_expr(self.kv_cache):  # noqa: SIM102
                            if head >= Int32(NUM_Q):
                                cslot_a = ld_global_i64(
                                    slot_mapping_ptr + Int64(ta) * Int64(8)
                                )
                                self._store_kv_cache_8_bf16(
                                    key_cache_ptr,
                                    cslot_a,
                                    head - Int32(NUM_Q),
                                    col_chunk,
                                    w0a,
                                    w1a,
                                    w2a,
                                    w3a,
                                    stride_cache_block,
                                    stride_cache_pos,
                                    stride_cache_head,
                                )
                    if tb < total_tokens:
                        st_global_u32x4(
                            out_ptr
                            + (Int64(tb) * Int64(stride_out) + Int64(ch_base))
                            * Int64(2),
                            w0b,
                            w1b,
                            w2b,
                            w3b,
                        )
                        if cutlass.const_expr(self.kv_cache):  # noqa: SIM102
                            if head >= Int32(NUM_Q):
                                cslot_b = ld_global_i64(
                                    slot_mapping_ptr + Int64(tb) * Int64(8)
                                )
                                self._store_kv_cache_8_bf16(
                                    key_cache_ptr,
                                    cslot_b,
                                    head - Int32(NUM_Q),
                                    col_chunk,
                                    w0b,
                                    w1b,
                                    w2b,
                                    w3b,
                                    stride_cache_block,
                                    stride_cache_pos,
                                    stride_cache_head,
                                )

                tile_idx = next_tile
                it = it + Int32(1)

        cute.arch.sync_threads()
        if warp == Int32(0):
            tmem_dealloc_64(tmem_base)

        # --- FUSED V HEAD ON ALL K CTAs (zero dedicated V CTAs!) ---
        if cta_id >= q_ctas_total:
            v_worker = cta_id - q_ctas_total
            v_workers = Int32(NUM_KV) * k_cph
            sub_req = tid >> Int32(8)
            t_in = tid & Int32(255)
            col_chunk = t_in & Int32(15)
            row_w = t_in >> Int32(4)
            if cutlass.const_expr(self.decode_rows == 16):
                req = v_worker * Int32(2) + sub_req
                stride_req = v_workers * Int32(2)
                while req < num_decodes:
                    start = req * Int32(16)
                    t_abs = start + row_w
                    row_in = proj_ptr + Int64(t_abs) * Int64(stride_proj) * Int64(2)
                    vc0, vc1, vc2, vc3 = ld_global_u32x4(
                        row_in + Int64((QK_DIM + col_chunk * Int32(8)) * Int32(2))
                    )
                    slot = ld_global_i32(
                        slot_d_ptr + Int64(req) * Int64(stride_slot_d) * Int64(4)
                    )
                    slot64 = Int64(slot if slot > Int32(0) else Int32(0))
                    start_pos = Int32(
                        ld_global_i64(positions_ptr + Int64(start) * Int64(8))
                    )
                    vp_addr = Int64(0)
                    if row_w == Int32(0):
                        v_saved_ring = (start_pos + Int32(self.state_w - 2)) % Int32(
                            self.delayed_w
                        )
                        vp_addr = delayed_state_ptr + (
                            slot64 * Int64(stride_delayed_state)
                            + Int64(v_saved_ring * HALF_V + col_chunk * Int32(8))
                        ) * Int64(2)
                    else:
                        vp_addr = proj_ptr + (
                            Int64(t_abs - Int32(1)) * Int64(stride_proj)
                            + Int64(DELAYED_OFF + col_chunk * Int32(8))
                        ) * Int64(2)
                    vp0, vp1, vp2, vp3 = ld_global_u32x4(vp_addr)
                    if cutlass.const_expr(self.commit):
                        vd0, vd1, vd2, vd3 = ld_global_u32x4(
                            row_in
                            + Int64((DELAYED_OFF + col_chunk * Int32(8)) * Int32(2))
                        )
                    row_out = out_ptr + Int64(t_abs) * Int64(stride_out) * Int64(2)
                    st_global_u32x4(
                        row_out + Int64((QK_DIM + col_chunk * Int32(8)) * Int32(2)),
                        vc0,
                        vc1,
                        vc2,
                        vc3,
                    )
                    st_global_u32x4(
                        row_out
                        + Int64((DELAYED_OFF + col_chunk * Int32(8)) * Int32(2)),
                        vp0,
                        vp1,
                        vp2,
                        vp3,
                    )
                    if cutlass.const_expr(self.kv_cache):
                        cslot = ld_global_i64(
                            slot_mapping_ptr + Int64(t_abs) * Int64(8)
                        )
                        self._store_kv_cache_8_bf16(
                            value_cache_ptr,
                            cslot,
                            Int32(0),
                            col_chunk,
                            vc0,
                            vc1,
                            vc2,
                            vc3,
                            stride_cache_block,
                            stride_cache_pos,
                            stride_cache_head,
                        )
                        self._store_kv_cache_8_bf16(
                            value_cache_ptr,
                            cslot,
                            Int32(1),
                            col_chunk,
                            vp0,
                            vp1,
                            vp2,
                            vp3,
                            stride_cache_block,
                            stride_cache_pos,
                            stride_cache_head,
                        )
                    if cutlass.const_expr(self.commit):  # noqa: SIM102
                        if slot >= Int32(0):
                            if sub_req == Int32(0):
                                bar_sync(1, 256)
                            else:
                                bar_sync(2, 256)
                            w_ring = (start_pos + row_w) % Int32(self.delayed_w)
                            st_global_u32x4(
                                delayed_state_ptr
                                + (
                                    slot64 * Int64(stride_delayed_state)
                                    + Int64(w_ring * HALF_V + col_chunk * Int32(8))
                                )
                                * Int64(2),
                                vd0,
                                vd1,
                                vd2,
                                vd3,
                            )
                    req = req + stride_req
            else:
                v_tile = v_worker
                while v_tile < total_tiles:
                    t_abs = v_tile * Int32(32) + sub_req * Int32(16) + row_w
                    if t_abs < total_tokens:
                        req = t_abs // Int32(self.decode_rows)
                        start = req * Int32(self.decode_rows)
                        loc = t_abs - start
                        row_in = proj_ptr + Int64(t_abs) * Int64(stride_proj) * Int64(2)
                        vc0, vc1, vc2, vc3 = ld_global_u32x4(
                            row_in + Int64((QK_DIM + col_chunk * Int32(8)) * Int32(2))
                        )
                        vp_addr = Int64(0)
                        if loc == Int32(0):
                            slot = ld_global_i32(
                                slot_d_ptr
                                + Int64(req) * Int64(stride_slot_d) * Int64(4)
                            )
                            slot64 = Int64(slot if slot > Int32(0) else Int32(0))
                            start_pos = Int32(
                                ld_global_i64(positions_ptr + Int64(start) * Int64(8))
                            )
                            v_saved_ring = (
                                start_pos + Int32(self.state_w - 2)
                            ) % Int32(self.delayed_w)
                            vp_addr = delayed_state_ptr + (
                                slot64 * Int64(stride_delayed_state)
                                + Int64(v_saved_ring * HALF_V + col_chunk * Int32(8))
                            ) * Int64(2)
                        else:
                            vp_addr = proj_ptr + (
                                Int64(t_abs - Int32(1)) * Int64(stride_proj)
                                + Int64(DELAYED_OFF + col_chunk * Int32(8))
                            ) * Int64(2)
                        vp0, vp1, vp2, vp3 = ld_global_u32x4(vp_addr)
                        row_out = out_ptr + Int64(t_abs) * Int64(stride_out) * Int64(2)
                        st_global_u32x4(
                            row_out + Int64((QK_DIM + col_chunk * Int32(8)) * Int32(2)),
                            vc0,
                            vc1,
                            vc2,
                            vc3,
                        )
                        st_global_u32x4(
                            row_out
                            + Int64((DELAYED_OFF + col_chunk * Int32(8)) * Int32(2)),
                            vp0,
                            vp1,
                            vp2,
                            vp3,
                        )
                        if cutlass.const_expr(self.kv_cache):
                            cslot = ld_global_i64(
                                slot_mapping_ptr + Int64(t_abs) * Int64(8)
                            )
                            self._store_kv_cache_8_bf16(
                                value_cache_ptr,
                                cslot,
                                Int32(0),
                                col_chunk,
                                vc0,
                                vc1,
                                vc2,
                                vc3,
                                stride_cache_block,
                                stride_cache_pos,
                                stride_cache_head,
                            )
                            self._store_kv_cache_8_bf16(
                                value_cache_ptr,
                                cslot,
                                Int32(1),
                                col_chunk,
                                vp0,
                                vp1,
                                vp2,
                                vp3,
                                stride_cache_block,
                                stride_cache_pos,
                                stride_cache_head,
                            )
                    v_tile = v_tile + v_workers


class ZayaCcaSfTcgen05Kernel:
    """SM100 512-thread 2-stage WS persistent tcgen05 kernel for high-B SF.

    Handles single-forward (`decode_rows=8, canvas_rows=16, state_w > 8`)
    with 4 chunks (32 tokens) per tile, 1 CTA/SM (up to 148 CTAs = 1 wave),
    fused V on K CTAs, optional `pack_q` (BF16/FP8), and paged `kv_cache`
    (BF16/FP8) on verify rows.
    """

    def __init__(
        self,
        *,
        decode_rows: int = 8,
        canvas_rows: int = 16,
        state_w: int = 9,
        pack_q: bool = False,
        fp8_q: bool = False,
        kv_cache: bool = False,
        fp8_kv: bool = False,
        cache_block_size: int = 16,
        commit: bool = True,
        enable_pdl: bool = True,
        cos_sin_bf16: bool = False,
        wd_fp32: bool = False,
        k_temp_fp32: bool = False,
    ):
        assert decode_rows == 8 and canvas_rows == 16 and state_w > decode_rows
        self.decode_rows = decode_rows
        self.state_w = state_w
        self.delayed_w = state_w - 1
        self.pack_q = pack_q
        self.fp8_q = fp8_q
        self.kv_cache = kv_cache
        self.fp8_kv = fp8_kv
        self.cache_block_size = cache_block_size
        self.commit = commit
        self.enable_pdl = enable_pdl
        self.cos_sin_bf16 = cos_sin_bf16
        self.wd_fp32 = wd_fp32
        self.k_temp_fp32 = k_temp_fp32
        self.threads = 512

        # SMEM layout (165 KB total, 1 CTA/SM on B200 228 KB SMEM)
        self.off_w = 0  # 65,536 B persistent W_smem
        self.off_d = 65536  # 2 * 16,384 = 32,768 B double-buffered D_smem
        self.off_res = 65536 + 32768  # 2 * 16,384 = 32,768 B Res_smem (FP32)
        self.off_x = 131072  # 4 * 2,560 = 10,240 B Producer X_smem
        self.x_chunk_bytes = 2560  # 10 * 256 B
        self.off_cs = 131072 + 10240  # 2 * 8,192 = 16,384 B double-buffered CS
        self.off_out = 131072 + 10240 + 16384  # 8,192 B Epilogue Out_smem
        self.off_stat = 165888  # 2,048 B static wd/bd/bg
        self.off_norm = 165888 + 2048  # 512 B Epilogue norm partials
        self.smem_buf_bytes = 165888 + 2560  # 168,448 B
        self.smem_bytes = self.smem_buf_bytes + 512  # 168,960 B = 165.0 KB

    def _load_static_f32(self, ptr: Int64, idx: Int32, is_fp32: bool) -> Float32:
        if cutlass.const_expr(is_fp32):
            return ld_global_nc_f32(ptr + Int64(idx) * Int64(4))
        return ld_global_nc_bf16_as_f32(ptr + Int64(idx) * Int64(2))

    @cute.jit
    def _store_kv_cache_8(
        self,
        cache_ptr: Int64,
        inv_scale: Float32,
        slot: Int64,
        kv_head: Int32,
        col_chunk: Int32,
        w0: Uint32,
        w1: Uint32,
        w2: Uint32,
        w3: Uint32,
        stride_block: Int32,
        stride_pos: Int32,
        stride_head: Int32,
    ) -> None:
        if slot >= Int64(0):
            blk = slot // Int64(self.cache_block_size)
            pos = slot % Int64(self.cache_block_size)
            elem_off = (
                blk * Int64(stride_block)
                + pos * Int64(stride_pos)
                + Int64(kv_head) * Int64(stride_head)
                + Int64(col_chunk * Int32(8))
            )
            if cutlass.const_expr(self.fp8_kv):
                f0, f1 = unpack_bf16x2(w0)
                f2, f3 = unpack_bf16x2(w1)
                f4, f5 = unpack_bf16x2(w2)
                f6, f7 = unpack_bf16x2(w3)
                p0 = pack_fp8x4(
                    f0 * inv_scale,
                    f1 * inv_scale,
                    f2 * inv_scale,
                    f3 * inv_scale,
                )
                p1 = pack_fp8x4(
                    f4 * inv_scale,
                    f5 * inv_scale,
                    f6 * inv_scale,
                    f7 * inv_scale,
                )
                st_global_u32x2(cache_ptr + elem_off, p0, p1)
            else:
                st_global_u32x4(cache_ptr + elem_off * Int64(2), w0, w1, w2, w3)

    @cute.jit
    def _prefetch_cs_sf(
        self,
        cs_dst: Int32,
        cos_sin_ptr: Int64,
        positions_ptr: Int64,
        stride_cos_sin: Int32,
        tile_idx: Int32,
        num_decodes: Int32,
        total_chunks: Int32,
        canvas_start: Int32,
        t_cs: Int32,
        cs_chunk: Int32,
    ) -> None:
        c_cs = tile_idx * Int32(4) + (t_cs >> Int32(3))
        if c_cs < total_chunks:
            r_cs = t_cs & Int32(7)
            t_row_cs = Int32(0)
            if c_cs < num_decodes:
                t_row_cs = c_cs * Int32(8) + r_cs
            else:
                c_rel = c_cs - num_decodes
                t_row_cs = (
                    canvas_start
                    + (c_rel >> Int32(1)) * Int32(16)
                    + (c_rel & Int32(1)) * Int32(8)
                    + r_cs
                )
            pos_cs = ld_global_i64(positions_ptr + Int64(t_row_cs) * Int64(8))
            if cutlass.const_expr(self.cos_sin_bf16):
                cb_g = cos_sin_ptr + (
                    pos_cs * Int64(stride_cos_sin) + Int64(cs_chunk * Int32(8))
                ) * Int64(2)
                cp_async_16(cs_dst + (t_cs * Int32(8) + cs_chunk) * Int32(16), cb_g)
            else:
                cb_g = cos_sin_ptr + (
                    pos_cs * Int64(stride_cos_sin) + Int64(cs_chunk * Int32(4))
                ) * Int64(4)
                cp_async_16(cs_dst + (t_cs * Int32(16) + cs_chunk) * Int32(16), cb_g)
                cp_async_16(
                    cs_dst + (t_cs * Int32(16) + Int32(8) + cs_chunk) * Int32(16),
                    cb_g + Int64(HALF_ROT * 4),
                )
        cp_async_commit()

    @cute.jit
    def _store_sf_row(
        self,
        c_idx: Int32,
        num_decodes: Int32,
        total_chunks: Int32,
        canvas_start: Int32,
        row8: Int32,
        head: Int32,
        head_ch_base: Int32,
        col_chunk: Int32,
        w0: Uint32,
        w1: Uint32,
        w2: Uint32,
        w3: Uint32,
        out_ptr: Int64,
        q_out_ptr: Int64,
        q_rows_ptr: Int64,
        q_inv_scale: Float32,
        key_cache_ptr: Int64,
        k_inv_scale: Float32,
        slot_mapping_ptr: Int64,
        stride_out: Int32,
        stride_q_out: Int32,
        stride_cache_block: Int32,
        stride_cache_pos: Int32,
        stride_cache_head: Int32,
    ) -> None:
        if c_idx < total_chunks:
            is_verify = c_idx < num_decodes
            t_row = Int32(0)
            if is_verify:
                t_row = c_idx * Int32(8) + row8
            else:
                c_rel = c_idx - num_decodes
                t_row = (
                    canvas_start
                    + (c_rel >> Int32(1)) * Int32(16)
                    + (c_rel & Int32(1)) * Int32(8)
                    + row8
                )
            ch_base = head_ch_base + col_chunk * Int32(8)
            if cutlass.const_expr(self.pack_q):
                if head < Int32(NUM_Q):
                    q_row = ld_global_i64(q_rows_ptr + Int64(t_row) * Int64(8))
                    q_elem = q_row * Int64(stride_q_out) + Int64(ch_base)
                    if cutlass.const_expr(self.fp8_q):
                        f0, f1 = unpack_bf16x2(w0)
                        f2, f3 = unpack_bf16x2(w1)
                        f4, f5 = unpack_bf16x2(w2)
                        f6, f7 = unpack_bf16x2(w3)
                        p0 = pack_fp8x4(
                            f0 * q_inv_scale,
                            f1 * q_inv_scale,
                            f2 * q_inv_scale,
                            f3 * q_inv_scale,
                        )
                        p1 = pack_fp8x4(
                            f4 * q_inv_scale,
                            f5 * q_inv_scale,
                            f6 * q_inv_scale,
                            f7 * q_inv_scale,
                        )
                        st_global_u32x2(q_out_ptr + q_elem, p0, p1)
                    else:
                        st_global_u32x4(q_out_ptr + q_elem * Int64(2), w0, w1, w2, w3)
                else:
                    st_global_u32x4(
                        out_ptr
                        + (Int64(t_row) * Int64(stride_out) + Int64(ch_base))
                        * Int64(2),
                        w0,
                        w1,
                        w2,
                        w3,
                    )
                    if cutlass.const_expr(self.kv_cache):  # noqa: SIM102
                        if is_verify:
                            cslot = ld_global_i64(
                                slot_mapping_ptr + Int64(t_row) * Int64(8)
                            )
                            self._store_kv_cache_8(
                                key_cache_ptr,
                                k_inv_scale,
                                cslot,
                                head - Int32(NUM_Q),
                                col_chunk,
                                w0,
                                w1,
                                w2,
                                w3,
                                stride_cache_block,
                                stride_cache_pos,
                                stride_cache_head,
                            )
            else:
                st_global_u32x4(
                    out_ptr
                    + (Int64(t_row) * Int64(stride_out) + Int64(ch_base)) * Int64(2),
                    w0,
                    w1,
                    w2,
                    w3,
                )
                if cutlass.const_expr(self.kv_cache):  # noqa: SIM102
                    if head >= Int32(NUM_Q) and is_verify:
                        cslot = ld_global_i64(
                            slot_mapping_ptr + Int64(t_row) * Int64(8)
                        )
                        self._store_kv_cache_8(
                            key_cache_ptr,
                            k_inv_scale,
                            cslot,
                            head - Int32(NUM_Q),
                            col_chunk,
                            w0,
                            w1,
                            w2,
                            w3,
                            stride_cache_block,
                            stride_cache_pos,
                            stride_cache_head,
                        )

    @cute.jit
    def __call__(
        self,
        proj_ptr: Int64,
        out_ptr: Int64,
        q_out_ptr: Int64,
        q_rows_ptr: Int64,
        q_scale_ptr: Int64,
        positions_ptr: Int64,
        cos_sin_ptr: Int64,
        wd_ptr: Int64,
        bd_ptr: Int64,
        wg_ptr: Int64,
        bg_ptr: Int64,
        temp_ptr: Int64,
        conv_state_ptr: Int64,
        delayed_state_ptr: Int64,
        slot_d_ptr: Int64,
        key_cache_ptr: Int64,
        value_cache_ptr: Int64,
        k_scale_ptr: Int64,
        v_scale_ptr: Int64,
        slot_mapping_ptr: Int64,
        stride_proj: Int32,
        stride_out: Int32,
        stride_q_out: Int32,
        stride_cos_sin: Int32,
        stride_conv_state: Int32,
        stride_delayed_state: Int32,
        stride_slot_d: Int32,
        stride_cache_block: Int32,
        stride_cache_pos: Int32,
        stride_cache_head: Int32,
        num_decodes: Int32,
        canvas_start: Int32,
        q_cph: Int32,
        k_cph: Int32,
        stream: cuda.CUstream,
    ) -> None:
        total_ctas = Int32(NUM_Q) * q_cph + Int32(NUM_KV) * k_cph
        self.kernel(
            proj_ptr,
            out_ptr,
            q_out_ptr,
            q_rows_ptr,
            q_scale_ptr,
            positions_ptr,
            cos_sin_ptr,
            wd_ptr,
            bd_ptr,
            wg_ptr,
            bg_ptr,
            temp_ptr,
            conv_state_ptr,
            delayed_state_ptr,
            slot_d_ptr,
            key_cache_ptr,
            value_cache_ptr,
            k_scale_ptr,
            v_scale_ptr,
            slot_mapping_ptr,
            stride_proj,
            stride_out,
            stride_q_out,
            stride_cos_sin,
            stride_conv_state,
            stride_delayed_state,
            stride_slot_d,
            stride_cache_block,
            stride_cache_pos,
            stride_cache_head,
            num_decodes,
            canvas_start,
            q_cph,
            k_cph,
        ).launch(
            grid=(total_ctas, 1, 1),
            block=(self.threads, 1, 1),
            smem=self.smem_bytes,
            use_pdl=self.enable_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        proj_ptr: Int64,
        out_ptr: Int64,
        q_out_ptr: Int64,
        q_rows_ptr: Int64,
        q_scale_ptr: Int64,
        positions_ptr: Int64,
        cos_sin_ptr: Int64,
        wd_ptr: Int64,
        bd_ptr: Int64,
        wg_ptr: Int64,
        bg_ptr: Int64,
        temp_ptr: Int64,
        conv_state_ptr: Int64,
        delayed_state_ptr: Int64,
        slot_d_ptr: Int64,
        key_cache_ptr: Int64,
        value_cache_ptr: Int64,
        k_scale_ptr: Int64,
        v_scale_ptr: Int64,
        slot_mapping_ptr: Int64,
        stride_proj: Int32,
        stride_out: Int32,
        stride_q_out: Int32,
        stride_cos_sin: Int32,
        stride_conv_state: Int32,
        stride_delayed_state: Int32,
        stride_slot_d: Int32,
        stride_cache_block: Int32,
        stride_cache_pos: Int32,
        stride_cache_head: Int32,
        num_decodes: Int32,
        canvas_start: Int32,
        q_cph: Int32,
        k_cph: Int32,
    ) -> None:
        cta_id, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()

        smem = cutlass.memory.SmemAllocator()
        buf_ptr = smem.allocate_array(Uint32, self.smem_buf_bytes // 4)
        mbar_mma0 = smem.allocate(Int64, 8)
        mbar_mma1 = smem.allocate(Int64, 8)
        mbar_emp0 = smem.allocate(Int64, 8)
        mbar_emp1 = smem.allocate(Int64, 8)
        taddr = smem.allocate(Int32, 4)

        smem_base = Int32(buf_ptr.toint())
        q_ctas_total = Int32(NUM_Q) * q_cph

        head = Int32(0)
        worker = Int32(0)
        my_cph = Int32(0)
        if cta_id < q_ctas_total:
            head = cta_id // q_cph
            worker = cta_id - head * q_cph
            my_cph = q_cph
        else:
            k_idx = cta_id - q_ctas_total
            head = Int32(NUM_Q) + (k_idx // k_cph)
            worker = k_idx - (k_idx // k_cph) * k_cph
            my_cph = k_cph

        total_chunks = num_decodes * Int32(3)
        total_tiles = (total_chunks + Int32(3)) >> Int32(2)

        if warp == Int32(0):
            tmem_alloc_64(Int32(taddr.toint()))
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(mbar_mma0, 1)
                cute.arch.mbarrier_init(mbar_mma1, 1)
                cute.arch.mbarrier_init(mbar_emp0, 1)
                cute.arch.mbarrier_init(mbar_emp1, 1)
                cute.arch.mbarrier_init_fence()

        w_smem_base = smem_base + Int32(self.off_w)
        wg_head = wg_ptr + Int64(head) * Int64(2 * HEAD_DIM * HEAD_DIM * 2)
        for ci in cutlass.range_constexpr(8):
            idx = Int32(ci * 512) + tid
            k_row = idx >> Int32(4)
            c_dst = _perm_chunk(idx & Int32(15))
            kblk = k_row >> Int32(6)
            k_in = k_row & Int32(63)
            swiz_c = (c_dst & Int32(7)) ^ (k_in & Int32(7))
            s_off = (
                kblk * Int32(1024)
                + (c_dst >> Int32(3)) * Int32(512)
                + k_in * Int32(8)
                + swiz_c
            ) * Int32(16)
            cp_async_16(w_smem_base + s_off, wg_head + Int64(idx * Int32(16)))
        cp_async_commit()

        stat_base = smem_base + Int32(self.off_stat)
        head_ch_base = head * Int32(HEAD_DIM)
        if tid < Int32(128):
            ch = head_ch_base + tid
            st_shared_f32(
                stat_base + tid * Int32(4),
                self._load_static_f32(wd_ptr, ch * Int32(2), self.wd_fp32),
            )
        elif tid < Int32(256):
            ch_loc = tid - Int32(128)
            ch = head_ch_base + ch_loc
            st_shared_f32(
                stat_base + (Int32(128) + ch_loc) * Int32(4),
                self._load_static_f32(wd_ptr, ch * Int32(2) + Int32(1), self.wd_fp32),
            )
        elif tid < Int32(384):
            ch_loc = tid - Int32(256)
            ch = head_ch_base + ch_loc
            st_shared_f32(
                stat_base + (Int32(256) + ch_loc) * Int32(4),
                self._load_static_f32(bd_ptr, ch, self.wd_fp32),
            )
        else:
            ch_loc = tid - Int32(384)
            ch = head_ch_base + ch_loc
            st_shared_f32(
                stat_base + (Int32(384) + ch_loc) * Int32(4),
                self._load_static_f32(bg_ptr, ch, self.wd_fp32),
            )

        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        cp_async_wait_all()
        # tcgen05.mma reads W_smem through the async proxy; cp.async wrote it
        # through the generic proxy
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()
        tmem_base = ld_shared_i32(Int32(taddr.toint()))

        d_smem_root = smem_base + Int32(self.off_d)
        res_smem_root = smem_base + Int32(self.off_res)

        if warp < Int32(8):
            # --- PRODUCER + UMMA ISSUER (warps 0..7, 256 threads) ---
            wg = warp >> Int32(2)
            e_tid = tid & Int32(127)
            col_chunk = e_tid & Int32(15)
            row8 = e_tid >> Int32(4)
            ch_base = head_ch_base + col_chunk * Int32(8)
            col_chunk_perm = _perm_chunk(col_chunk)
            x_wg_base = (
                smem_base + Int32(self.off_x) + wg * Int32(2 * self.x_chunk_bytes)
            )

            c_off_b = col_chunk * Int32(32)
            wp0, wp1, wp2, wp3 = ld_shared_f32x4_nc(stat_base + c_off_b)
            wp4, wp5, wp6, wp7 = ld_shared_f32x4_nc(stat_base + c_off_b + Int32(16))
            wc0, wc1, wc2, wc3 = ld_shared_f32x4_nc(stat_base + Int32(512) + c_off_b)
            wc4, wc5, wc6, wc7 = ld_shared_f32x4_nc(
                stat_base + Int32(512) + c_off_b + Int32(16)
            )
            bd0, bd1, bd2, bd3 = ld_shared_f32x4_nc(stat_base + Int32(1024) + c_off_b)
            bd4, bd5, bd6, bd7 = ld_shared_f32x4_nc(
                stat_base + Int32(1024) + c_off_b + Int32(16)
            )
            kblk_d0 = col_chunk >> Int32(3)
            kblk_d1 = Int32(2) + (col_chunk >> Int32(3))
            c_sub_d = col_chunk & Int32(7)
            idesc = _tcgen05.make_bf16_idesc(128, 32, transpose_A=True)

            tile_idx = worker
            it = Int32(0)
            while tile_idx < total_tiles:
                stage = it & Int32(1)
                if it >= Int32(2):
                    if tid == Int32(0):
                        prev_ph = ((it - Int32(2)) >> Int32(1)) & Int32(1)
                        if stage == Int32(0):
                            cute.arch.mbarrier_wait(mbar_emp0, prev_ph)
                        else:
                            cute.arch.mbarrier_wait(mbar_emp1, prev_ph)
                    bar_sync(1, 256)

                d_smem_base = d_smem_root + stage * Int32(16384)
                res_smem_base = res_smem_root + stage * Int32(16384)

                c_a = tile_idx * Int32(4) + wg * Int32(2)
                c_b = c_a + Int32(1)
                has_a = c_a < total_chunks
                has_b = c_b < total_chunks

                is_v_a = c_a < num_decodes
                req_a = Int32(0)
                rb_a = Int32(0)
                h0_a = Int32(0)
                if is_v_a:
                    req_a = c_a
                    rb_a = req_a * Int32(8)
                else:
                    cr_a = c_a - num_decodes
                    req_a = cr_a >> Int32(1)
                    hf_a = cr_a & Int32(1)
                    rb_a = canvas_start + req_a * Int32(16) + hf_a * Int32(8)
                    h0_a = Int32(1) - hf_a
                start_a = req_a * Int32(8)
                rg_a = proj_ptr + Int64(rb_a + row8) * Int64(stride_proj) * Int64(2)

                is_v_b = c_b < num_decodes
                req_b = Int32(0)
                rb_b = Int32(0)
                h0_b = Int32(0)
                if is_v_b:
                    req_b = c_b
                    rb_b = req_b * Int32(8)
                else:
                    cr_b = c_b - num_decodes
                    req_b = cr_b >> Int32(1)
                    hf_b = cr_b & Int32(1)
                    rb_b = canvas_start + req_b * Int32(16) + hf_b * Int32(8)
                    h0_b = Int32(1) - hf_b
                start_b = req_b * Int32(8)
                rg_b = proj_ptr + Int64(rb_b + row8) * Int64(stride_proj) * Int64(2)

                xa0 = Uint32(0)
                xa1 = Uint32(0)
                xa2 = Uint32(0)
                xa3 = Uint32(0)
                xb0 = Uint32(0)
                xb1 = Uint32(0)
                xb2 = Uint32(0)
                xb3 = Uint32(0)
                slot_a = Int32(-1)
                sp_a = Int32(0)
                slot_b = Int32(-1)
                sp_b = Int32(0)
                if has_a:
                    xa0, xa1, xa2, xa3 = ld_global_u32x4(
                        rg_a + Int64(ch_base * Int32(2))
                    )
                    if is_v_a or (h0_a == Int32(1) and row8 == Int32(0)):
                        slot_a = ld_global_i32(
                            slot_d_ptr + Int64(req_a) * Int64(stride_slot_d) * Int64(4)
                        )
                        sp_a = Int32(
                            ld_global_i64(positions_ptr + Int64(start_a) * Int64(8))
                        )
                if has_b:
                    xb0, xb1, xb2, xb3 = ld_global_u32x4(
                        rg_b + Int64(ch_base * Int32(2))
                    )
                    if is_v_b or (h0_b == Int32(1) and row8 == Int32(0)):
                        slot_b = ld_global_i32(
                            slot_d_ptr + Int64(req_b) * Int64(stride_slot_d) * Int64(4)
                        )
                        sp_b = Int32(
                            ld_global_i64(positions_ptr + Int64(start_b) * Int64(8))
                        )

                hwa0 = Uint32(0)
                hwa1 = Uint32(0)
                hwa2 = Uint32(0)
                hwa3 = Uint32(0)
                hwb0 = Uint32(0)
                hwb1 = Uint32(0)
                hwb2 = Uint32(0)
                hwb3 = Uint32(0)
                if row8 < Int32(2):
                    if has_a:
                        if is_v_a:
                            if slot_a >= Int32(0):
                                ring = (sp_a + Int32(self.state_w - 2) + row8) % Int32(
                                    self.state_w
                                )
                                hwa0, hwa1, hwa2, hwa3 = ld_global_u32x4(
                                    conv_state_ptr
                                    + (
                                        Int64(slot_a) * Int64(stride_conv_state)
                                        + Int64(ring * QK_DIM + ch_base)
                                    )
                                    * Int64(2)
                                )
                        elif h0_a == Int32(1):
                            if row8 == Int32(0):
                                if slot_a >= Int32(0):
                                    ring = (sp_a + Int32(self.state_w - 1)) % Int32(
                                        self.state_w
                                    )
                                    hwa0, hwa1, hwa2, hwa3 = ld_global_u32x4(
                                        conv_state_ptr
                                        + (
                                            Int64(slot_a) * Int64(stride_conv_state)
                                            + Int64(ring * QK_DIM + ch_base)
                                        )
                                        * Int64(2)
                                    )
                            else:
                                hwa0, hwa1, hwa2, hwa3 = ld_global_u32x4(
                                    proj_ptr
                                    + (
                                        Int64(start_a) * Int64(stride_proj)
                                        + Int64(ch_base)
                                    )
                                    * Int64(2)
                                )
                        else:
                            hwa0, hwa1, hwa2, hwa3 = ld_global_u32x4(
                                proj_ptr
                                + (
                                    Int64(rb_a - Int32(2) + row8) * Int64(stride_proj)
                                    + Int64(ch_base)
                                )
                                * Int64(2)
                            )
                    if has_b:
                        if is_v_b:
                            if slot_b >= Int32(0):
                                ring = (sp_b + Int32(self.state_w - 2) + row8) % Int32(
                                    self.state_w
                                )
                                hwb0, hwb1, hwb2, hwb3 = ld_global_u32x4(
                                    conv_state_ptr
                                    + (
                                        Int64(slot_b) * Int64(stride_conv_state)
                                        + Int64(ring * QK_DIM + ch_base)
                                    )
                                    * Int64(2)
                                )
                        elif h0_b == Int32(1):
                            if row8 == Int32(0):
                                if slot_b >= Int32(0):
                                    ring = (sp_b + Int32(self.state_w - 1)) % Int32(
                                        self.state_w
                                    )
                                    hwb0, hwb1, hwb2, hwb3 = ld_global_u32x4(
                                        conv_state_ptr
                                        + (
                                            Int64(slot_b) * Int64(stride_conv_state)
                                            + Int64(ring * QK_DIM + ch_base)
                                        )
                                        * Int64(2)
                                    )
                            else:
                                hwb0, hwb1, hwb2, hwb3 = ld_global_u32x4(
                                    proj_ptr
                                    + (
                                        Int64(start_b) * Int64(stride_proj)
                                        + Int64(ch_base)
                                    )
                                    * Int64(2)
                                )
                        else:
                            hwb0, hwb1, hwb2, hwb3 = ld_global_u32x4(
                                proj_ptr
                                + (
                                    Int64(rb_b - Int32(2) + row8) * Int64(stride_proj)
                                    + Int64(ch_base)
                                )
                                * Int64(2)
                            )

                x_chunk0 = x_wg_base
                x_chunk1 = x_wg_base + Int32(self.x_chunk_bytes)
                if head < Int32(NUM_Q):
                    k_off = (Int32(NUM_Q) + (head // Int32(GROUP))) * Int32(
                        HEAD_DIM
                    ) + col_chunk * Int32(8)
                    ka0 = Uint32(0)
                    ka1 = Uint32(0)
                    ka2 = Uint32(0)
                    ka3 = Uint32(0)
                    kb0 = Uint32(0)
                    kb1 = Uint32(0)
                    kb2 = Uint32(0)
                    kb3 = Uint32(0)
                    if has_a:
                        ka0, ka1, ka2, ka3 = ld_global_u32x4(
                            rg_a + Int64(k_off * Int32(2))
                        )
                    if has_b:
                        kb0, kb1, kb2, kb3 = ld_global_u32x4(
                            rg_b + Int64(k_off * Int32(2))
                        )
                    if has_a:
                        st_shared_u32x4(
                            x_chunk0
                            + ((row8 + Int32(2)) * Int32(16) + col_chunk) * Int32(16),
                            xa0,
                            xa1,
                            xa2,
                            xa3,
                        )
                        f0, f1 = unpack_bf16x2(xa0)
                        f2, f3 = unpack_bf16x2(xa1)
                        f4, f5 = unpack_bf16x2(xa2)
                        f6, f7 = unpack_bf16x2(xa3)
                        g0, g1 = unpack_bf16x2(ka0)
                        g2, g3 = unpack_bf16x2(ka1)
                        g4, g5 = unpack_bf16x2(ka2)
                        g6, g7 = unpack_bf16x2(ka3)
                        res0 = res_smem_base + (
                            (wg * Int32(16) + row8) * Int32(128)
                            + col_chunk_perm * Int32(8)
                        ) * Int32(4)
                        st_shared_f32x4(
                            res0,
                            Float32(0.5) * (f0 + g0),
                            Float32(0.5) * (f1 + g1),
                            Float32(0.5) * (f2 + g2),
                            Float32(0.5) * (f3 + g3),
                        )
                        st_shared_f32x4(
                            res0 + Int32(16),
                            Float32(0.5) * (f4 + g4),
                            Float32(0.5) * (f5 + g5),
                            Float32(0.5) * (f6 + g6),
                            Float32(0.5) * (f7 + g7),
                        )
                    if has_b:
                        st_shared_u32x4(
                            x_chunk1
                            + ((row8 + Int32(2)) * Int32(16) + col_chunk) * Int32(16),
                            xb0,
                            xb1,
                            xb2,
                            xb3,
                        )
                        f0, f1 = unpack_bf16x2(xb0)
                        f2, f3 = unpack_bf16x2(xb1)
                        f4, f5 = unpack_bf16x2(xb2)
                        f6, f7 = unpack_bf16x2(xb3)
                        g0, g1 = unpack_bf16x2(kb0)
                        g2, g3 = unpack_bf16x2(kb1)
                        g4, g5 = unpack_bf16x2(kb2)
                        g6, g7 = unpack_bf16x2(kb3)
                        res1 = res_smem_base + (
                            (wg * Int32(16) + Int32(8) + row8) * Int32(128)
                            + col_chunk_perm * Int32(8)
                        ) * Int32(4)
                        st_shared_f32x4(
                            res1,
                            Float32(0.5) * (f0 + g0),
                            Float32(0.5) * (f1 + g1),
                            Float32(0.5) * (f2 + g2),
                            Float32(0.5) * (f3 + g3),
                        )
                        st_shared_f32x4(
                            res1 + Int32(16),
                            Float32(0.5) * (f4 + g4),
                            Float32(0.5) * (f5 + g5),
                            Float32(0.5) * (f6 + g6),
                            Float32(0.5) * (f7 + g7),
                        )
                else:
                    q_grp_base = (head - Int32(NUM_Q)) * Int32(GROUP) * Int32(
                        HEAD_DIM
                    ) + col_chunk * Int32(8)
                    inv_g = Float32(1.0 / float(GROUP))
                    if has_a:
                        q00, q01, q02, q03 = ld_global_u32x4(
                            rg_a + Int64((q_grp_base + Int32(0)) * Int32(2))
                        )
                        q10, q11, q12, q13 = ld_global_u32x4(
                            rg_a + Int64((q_grp_base + Int32(HEAD_DIM)) * Int32(2))
                        )
                        q20, q21, q22, q23 = ld_global_u32x4(
                            rg_a + Int64((q_grp_base + Int32(2 * HEAD_DIM)) * Int32(2))
                        )
                        q30, q31, q32, q33 = ld_global_u32x4(
                            rg_a + Int64((q_grp_base + Int32(3 * HEAD_DIM)) * Int32(2))
                        )
                        st_shared_u32x4(
                            x_chunk0
                            + ((row8 + Int32(2)) * Int32(16) + col_chunk) * Int32(16),
                            xa0,
                            xa1,
                            xa2,
                            xa3,
                        )
                        a0, a1 = unpack_bf16x2(q00)
                        a2, a3 = unpack_bf16x2(q01)
                        a4, a5 = unpack_bf16x2(q02)
                        a6, a7 = unpack_bf16x2(q03)
                        b0, b1 = unpack_bf16x2(q10)
                        b2, b3 = unpack_bf16x2(q11)
                        b4, b5 = unpack_bf16x2(q12)
                        b6, b7 = unpack_bf16x2(q13)
                        a0 += b0
                        a1 += b1
                        a2 += b2
                        a3 += b3
                        a4 += b4
                        a5 += b5
                        a6 += b6
                        a7 += b7
                        b0, b1 = unpack_bf16x2(q20)
                        b2, b3 = unpack_bf16x2(q21)
                        b4, b5 = unpack_bf16x2(q22)
                        b6, b7 = unpack_bf16x2(q23)
                        a0 += b0
                        a1 += b1
                        a2 += b2
                        a3 += b3
                        a4 += b4
                        a5 += b5
                        a6 += b6
                        a7 += b7
                        b0, b1 = unpack_bf16x2(q30)
                        b2, b3 = unpack_bf16x2(q31)
                        b4, b5 = unpack_bf16x2(q32)
                        b6, b7 = unpack_bf16x2(q33)
                        a0 += b0
                        a1 += b1
                        a2 += b2
                        a3 += b3
                        a4 += b4
                        a5 += b5
                        a6 += b6
                        a7 += b7
                        f0, f1 = unpack_bf16x2(xa0)
                        f2, f3 = unpack_bf16x2(xa1)
                        f4, f5 = unpack_bf16x2(xa2)
                        f6, f7 = unpack_bf16x2(xa3)
                        res0 = res_smem_base + (
                            (wg * Int32(16) + row8) * Int32(128)
                            + col_chunk_perm * Int32(8)
                        ) * Int32(4)
                        st_shared_f32x4(
                            res0,
                            Float32(0.5) * fma_f32(a0, inv_g, f0),
                            Float32(0.5) * fma_f32(a1, inv_g, f1),
                            Float32(0.5) * fma_f32(a2, inv_g, f2),
                            Float32(0.5) * fma_f32(a3, inv_g, f3),
                        )
                        st_shared_f32x4(
                            res0 + Int32(16),
                            Float32(0.5) * fma_f32(a4, inv_g, f4),
                            Float32(0.5) * fma_f32(a5, inv_g, f5),
                            Float32(0.5) * fma_f32(a6, inv_g, f6),
                            Float32(0.5) * fma_f32(a7, inv_g, f7),
                        )
                    if has_b:
                        q00, q01, q02, q03 = ld_global_u32x4(
                            rg_b + Int64((q_grp_base + Int32(0)) * Int32(2))
                        )
                        q10, q11, q12, q13 = ld_global_u32x4(
                            rg_b + Int64((q_grp_base + Int32(HEAD_DIM)) * Int32(2))
                        )
                        q20, q21, q22, q23 = ld_global_u32x4(
                            rg_b + Int64((q_grp_base + Int32(2 * HEAD_DIM)) * Int32(2))
                        )
                        q30, q31, q32, q33 = ld_global_u32x4(
                            rg_b + Int64((q_grp_base + Int32(3 * HEAD_DIM)) * Int32(2))
                        )
                        st_shared_u32x4(
                            x_chunk1
                            + ((row8 + Int32(2)) * Int32(16) + col_chunk) * Int32(16),
                            xb0,
                            xb1,
                            xb2,
                            xb3,
                        )
                        a0, a1 = unpack_bf16x2(q00)
                        a2, a3 = unpack_bf16x2(q01)
                        a4, a5 = unpack_bf16x2(q02)
                        a6, a7 = unpack_bf16x2(q03)
                        b0, b1 = unpack_bf16x2(q10)
                        b2, b3 = unpack_bf16x2(q11)
                        b4, b5 = unpack_bf16x2(q12)
                        b6, b7 = unpack_bf16x2(q13)
                        a0 += b0
                        a1 += b1
                        a2 += b2
                        a3 += b3
                        a4 += b4
                        a5 += b5
                        a6 += b6
                        a7 += b7
                        b0, b1 = unpack_bf16x2(q20)
                        b2, b3 = unpack_bf16x2(q21)
                        b4, b5 = unpack_bf16x2(q22)
                        b6, b7 = unpack_bf16x2(q23)
                        a0 += b0
                        a1 += b1
                        a2 += b2
                        a3 += b3
                        a4 += b4
                        a5 += b5
                        a6 += b6
                        a7 += b7
                        b0, b1 = unpack_bf16x2(q30)
                        b2, b3 = unpack_bf16x2(q31)
                        b4, b5 = unpack_bf16x2(q32)
                        b6, b7 = unpack_bf16x2(q33)
                        a0 += b0
                        a1 += b1
                        a2 += b2
                        a3 += b3
                        a4 += b4
                        a5 += b5
                        a6 += b6
                        a7 += b7
                        f0, f1 = unpack_bf16x2(xb0)
                        f2, f3 = unpack_bf16x2(xb1)
                        f4, f5 = unpack_bf16x2(xb2)
                        f6, f7 = unpack_bf16x2(xb3)
                        res1 = res_smem_base + (
                            (wg * Int32(16) + Int32(8) + row8) * Int32(128)
                            + col_chunk_perm * Int32(8)
                        ) * Int32(4)
                        st_shared_f32x4(
                            res1,
                            Float32(0.5) * fma_f32(a0, inv_g, f0),
                            Float32(0.5) * fma_f32(a1, inv_g, f1),
                            Float32(0.5) * fma_f32(a2, inv_g, f2),
                            Float32(0.5) * fma_f32(a3, inv_g, f3),
                        )
                        st_shared_f32x4(
                            res1 + Int32(16),
                            Float32(0.5) * fma_f32(a4, inv_g, f4),
                            Float32(0.5) * fma_f32(a5, inv_g, f5),
                            Float32(0.5) * fma_f32(a6, inv_g, f6),
                            Float32(0.5) * fma_f32(a7, inv_g, f7),
                        )

                if row8 < Int32(2):
                    if has_a:
                        st_shared_u32x4(
                            x_chunk0 + (row8 * Int32(16) + col_chunk) * Int32(16),
                            hwa0,
                            hwa1,
                            hwa2,
                            hwa3,
                        )
                    if has_b:
                        st_shared_u32x4(
                            x_chunk1 + (row8 * Int32(16) + col_chunk) * Int32(16),
                            hwb0,
                            hwb1,
                            hwb2,
                            hwb3,
                        )

                if wg == Int32(0):
                    bar_sync(3, 128)
                else:
                    bar_sync(4, 128)

                if cutlass.const_expr(self.commit):
                    if has_a and is_v_a and slot_a >= Int32(0):
                        w_ring_a = (sp_a + row8) % Int32(self.state_w)
                        st_global_u32x4(
                            conv_state_ptr
                            + (
                                Int64(slot_a) * Int64(stride_conv_state)
                                + Int64(w_ring_a * QK_DIM + ch_base)
                            )
                            * Int64(2),
                            xa0,
                            xa1,
                            xa2,
                            xa3,
                        )
                    if has_b and is_v_b and slot_b >= Int32(0):
                        w_ring_b = (sp_b + row8) % Int32(self.state_w)
                        st_global_u32x4(
                            conv_state_ptr
                            + (
                                Int64(slot_b) * Int64(stride_conv_state)
                                + Int64(w_ring_b * QK_DIM + ch_base)
                            )
                            * Int64(2),
                            xb0,
                            xb1,
                            xb2,
                            xb3,
                        )

                for hi in cutlass.range_constexpr(2):
                    c_idx = tile_idx * Int32(4) + wg * Int32(2) + Int32(hi)
                    if c_idx < total_chunks:
                        x_chunk = x_wg_base + Int32(hi * self.x_chunk_bytes)
                        pw0, pw1, pw2, pw3 = ld_shared_u32x4_nc(
                            x_chunk + (row8 * Int32(16) + col_chunk) * Int32(16)
                        )
                        cw0, cw1, cw2, cw3 = ld_shared_u32x4_nc(
                            x_chunk
                            + ((row8 + Int32(1)) * Int32(16) + col_chunk) * Int32(16)
                        )
                        pf0, pf1 = unpack_bf16x2(pw0)
                        pf2, pf3 = unpack_bf16x2(pw1)
                        pf4, pf5 = unpack_bf16x2(pw2)
                        pf6, pf7 = unpack_bf16x2(pw3)
                        cf0, cf1 = unpack_bf16x2(cw0)
                        cf2, cf3 = unpack_bf16x2(cw1)
                        cf4, cf5 = unpack_bf16x2(cw2)
                        cf6, cf7 = unpack_bf16x2(cw3)
                        dw0 = pack_bf16x2(
                            fma_f32(wc0, cf0, fma_f32(wp0, pf0, bd0)),
                            fma_f32(wc1, cf1, fma_f32(wp1, pf1, bd1)),
                        )
                        dw1 = pack_bf16x2(
                            fma_f32(wc2, cf2, fma_f32(wp2, pf2, bd2)),
                            fma_f32(wc3, cf3, fma_f32(wp3, pf3, bd3)),
                        )
                        dw2 = pack_bf16x2(
                            fma_f32(wc4, cf4, fma_f32(wp4, pf4, bd4)),
                            fma_f32(wc5, cf5, fma_f32(wp5, pf5, bd5)),
                        )
                        dw3 = pack_bf16x2(
                            fma_f32(wc6, cf6, fma_f32(wp6, pf6, bd6)),
                            fma_f32(wc7, cf7, fma_f32(wp7, pf7, bd7)),
                        )
                        t_row0 = wg * Int32(16) + Int32(hi * 8) + row8
                        sw0 = c_sub_d ^ (t_row0 & Int32(7))
                        st_shared_u32x4(
                            d_smem_base
                            + (kblk_d0 * Int32(256) + t_row0 * Int32(8) + sw0)
                            * Int32(16),
                            dw0,
                            dw1,
                            dw2,
                            dw3,
                        )
                        if row8 >= Int32(1):
                            t_row1 = t_row0 - Int32(1)
                            sw1 = c_sub_d ^ (t_row1 & Int32(7))
                            st_shared_u32x4(
                                d_smem_base
                                + (kblk_d1 * Int32(256) + t_row1 * Int32(8) + sw1)
                                * Int32(16),
                                dw0,
                                dw1,
                                dw2,
                                dw3,
                            )
                        if row8 == Int32(7):
                            pw0, pw1, pw2, pw3 = ld_shared_u32x4_nc(
                                x_chunk + (Int32(8) * Int32(16) + col_chunk) * Int32(16)
                            )
                            cw0, cw1, cw2, cw3 = ld_shared_u32x4_nc(
                                x_chunk + (Int32(9) * Int32(16) + col_chunk) * Int32(16)
                            )
                            pf0, pf1 = unpack_bf16x2(pw0)
                            pf2, pf3 = unpack_bf16x2(pw1)
                            pf4, pf5 = unpack_bf16x2(pw2)
                            pf6, pf7 = unpack_bf16x2(pw3)
                            cf0, cf1 = unpack_bf16x2(cw0)
                            cf2, cf3 = unpack_bf16x2(cw1)
                            cf4, cf5 = unpack_bf16x2(cw2)
                            cf6, cf7 = unpack_bf16x2(cw3)
                            dw0 = pack_bf16x2(
                                fma_f32(wc0, cf0, fma_f32(wp0, pf0, bd0)),
                                fma_f32(wc1, cf1, fma_f32(wp1, pf1, bd1)),
                            )
                            dw1 = pack_bf16x2(
                                fma_f32(wc2, cf2, fma_f32(wp2, pf2, bd2)),
                                fma_f32(wc3, cf3, fma_f32(wp3, pf3, bd3)),
                            )
                            dw2 = pack_bf16x2(
                                fma_f32(wc4, cf4, fma_f32(wp4, pf4, bd4)),
                                fma_f32(wc5, cf5, fma_f32(wp5, pf5, bd5)),
                            )
                            dw3 = pack_bf16x2(
                                fma_f32(wc6, cf6, fma_f32(wp6, pf6, bd6)),
                                fma_f32(wc7, cf7, fma_f32(wp7, pf7, bd7)),
                            )
                            t_row1 = wg * Int32(16) + Int32(hi * 8 + 7)
                            sw1 = c_sub_d ^ (t_row1 & Int32(7))
                            st_shared_u32x4(
                                d_smem_base
                                + (kblk_d1 * Int32(256) + t_row1 * Int32(8) + sw1)
                                * Int32(16),
                                dw0,
                                dw1,
                                dw2,
                                dw3,
                            )

                # Make this thread's D_smem stores visible to tcgen05.mma
                cute.arch.fence_proxy("async.shared", space="cta")
                bar_sync(1, 256)

                if warp == Int32(0):
                    _tcgen05.fence_after_thread_sync()
                    tmem_s = tmem_base + stage * Int32(32)
                    for kblk in cutlass.range_constexpr(4):
                        a_desc = _make_sdesc_mn_sw128(
                            w_smem_base + Int32(kblk * 16384), 512
                        )
                        b_desc = _make_sdesc_k_sw128(d_smem_base + Int32(kblk * 4096))
                        for ks in cutlass.range_constexpr(4):
                            en_d = (kblk > 0) or (ks > 0)
                            _tcgen05.mma_f16(
                                tmem_s,
                                a_desc + Uint64(ks * 128),
                                b_desc + Uint64(ks * 2),
                                idesc,
                                en_d,
                            )
                    if stage == Int32(0):
                        _tcgen05.commit(mbar_mma0)
                    else:
                        _tcgen05.commit(mbar_mma1)

                tile_idx = tile_idx + my_cph
                it = it + Int32(1)
        else:
            # --- EPILOGUE (warps 8..15, 256 threads) ---
            tid_e = tid - Int32(256)
            wg = tid_e >> Int32(7)
            w_loc = (tid_e >> Int32(5)) & Int32(3)
            e_tid = tid_e & Int32(127)
            col_chunk = e_tid & Int32(15)
            row8 = e_tid >> Int32(4)
            c_orig = _perm_chunk(e_tid >> Int32(3)) * Int32(8) + (e_tid & Int32(7))
            bg_reg = ld_shared_f32_nc(stat_base + (Int32(384) + c_orig) * Int32(4))
            temp_scale = Float32(SQRT_HEAD_DIM)
            if head >= Int32(NUM_Q):
                temp_scale = Float32(SQRT_HEAD_DIM) * self._load_static_f32(
                    temp_ptr, head - Int32(NUM_Q), self.k_temp_fp32
                )
            q_inv_scale = Float32(1.0)
            if cutlass.const_expr(self.pack_q and self.fp8_q):
                q_inv_scale = div_rn_f32(Float32(1.0), ld_global_nc_f32(q_scale_ptr))
            k_inv_scale = Float32(1.0)
            if cutlass.const_expr(self.kv_cache and self.fp8_kv):
                k_inv_scale = div_rn_f32(Float32(1.0), ld_global_nc_f32(k_scale_ptr))

            cs_smem_root = smem_base + Int32(self.off_cs)
            out_smem_base = smem_base + Int32(self.off_out)
            norm_smem_base = smem_base + Int32(self.off_norm)
            out_buf = out_smem_base + wg * Int32(4096)
            t_cs = tid_e >> Int32(3)
            cs_chunk = tid_e & Int32(7)
            c_rope = w_loc * Int32(16) + (lane & Int32(15))
            is_hi_rope = lane >= Int32(16)

            tile_idx = worker
            it = Int32(0)
            if tile_idx < total_tiles:
                self._prefetch_cs_sf(
                    cs_smem_root,
                    cos_sin_ptr,
                    positions_ptr,
                    stride_cos_sin,
                    tile_idx,
                    num_decodes,
                    total_chunks,
                    canvas_start,
                    t_cs,
                    cs_chunk,
                )

            while tile_idx < total_tiles:
                stage = it & Int32(1)
                next_tile = tile_idx + my_cph
                next_stage = stage ^ Int32(1)
                cs_smem_base = cs_smem_root + stage * Int32(8192)
                c_base = tile_idx * Int32(4) + wg * Int32(2)

                if next_tile < total_tiles:
                    self._prefetch_cs_sf(
                        cs_smem_root + next_stage * Int32(8192),
                        cos_sin_ptr,
                        positions_ptr,
                        stride_cos_sin,
                        next_tile,
                        num_decodes,
                        total_chunks,
                        canvas_start,
                        t_cs,
                        cs_chunk,
                    )
                    cp_async_wait_1()
                else:
                    cp_async_wait_all()

                if tid_e == Int32(0):
                    ph = (it >> Int32(1)) & Int32(1)
                    if stage == Int32(0):
                        cute.arch.mbarrier_wait(mbar_mma0, ph)
                    else:
                        cute.arch.mbarrier_wait(mbar_mma1, ph)
                bar_sync(2, 256)
                _tcgen05.fence_after_thread_sync()

                res_smem_base = res_smem_root + stage * Int32(16384)
                tmem_s = tmem_base + stage * Int32(32)

                y = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
                if c_base < total_chunks:
                    vals = _tcgen05.ld(
                        w_loc * Int32(32), tmem_s + wg * Int32(16), "32x32b", 16
                    )
                    _tcgen05.wait_ld()
                    for j0 in cutlass.range_constexpr(0, 16, 8):
                        sq = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
                        for k in cutlass.range_constexpr(8):
                            r_v = ld_shared_f32_nc(
                                res_smem_base
                                + (
                                    (wg * Int32(16) + Int32(j0 + k)) * Int32(128)
                                    + e_tid
                                )
                                * Int32(4)
                            )
                            yv = vals[j0 + k] + bg_reg + r_v
                            y[j0 + k] = yv
                            sq[k] = yv * yv
                        for k in cutlass.range_constexpr(8):
                            sq[k] = sq[k] + cute.arch.shuffle_sync_bfly(sq[k], 16)
                        for k in cutlass.range_constexpr(8):
                            sq[k] = sq[k] + cute.arch.shuffle_sync_bfly(sq[k], 8)
                        for k in cutlass.range_constexpr(8):
                            sq[k] = sq[k] + cute.arch.shuffle_sync_bfly(sq[k], 4)
                        for k in cutlass.range_constexpr(8):
                            sq[k] = sq[k] + cute.arch.shuffle_sync_bfly(sq[k], 2)
                        for k in cutlass.range_constexpr(8):
                            sq[k] = sq[k] + cute.arch.shuffle_sync_bfly(sq[k], 1)
                        if lane == Int32(0):
                            for k in cutlass.range_constexpr(8):
                                st_shared_f32(
                                    norm_smem_base
                                    + (
                                        (wg * Int32(16) + Int32(j0 + k)) * Int32(4)
                                        + w_loc
                                    )
                                    * Int32(4),
                                    sq[k],
                                )

                _tcgen05.fence_before_thread_sync()
                bar_sync(2, 256)
                if tid_e == Int32(0):
                    if stage == Int32(0):
                        cute.arch.mbarrier_arrive(mbar_emp0)
                    else:
                        cute.arch.mbarrier_arrive(mbar_emp1)

                if c_base < total_chunks:
                    inv_lane = Float32(0.0)
                    if lane < Int32(16):
                        n_off = norm_smem_base + (wg * Int32(16) + lane) * Int32(16)
                        s0, s1, s2, s3 = ld_shared_f32x4_nc(n_off)
                        s_tot = max_f32(s0 + s1 + s2 + s3, Float32(1e-24))
                        inv_lane = div_rn_f32(temp_scale, sqrt_rn_f32(s_tot))

                    for j0 in cutlass.range_constexpr(0, 16, 4):
                        yr = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
                        for k in cutlass.range_constexpr(4):
                            yr[k] = y[j0 + k] * shfl_idx_f32(inv_lane, Int32(j0 + k))
                        if w_loc < Int32(2):
                            yp = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
                            for k in cutlass.range_constexpr(4):
                                yp[k] = cute.arch.shuffle_sync_bfly(yr[k], 16)
                            for k in cutlass.range_constexpr(4):
                                if cutlass.const_expr(self.cos_sin_bf16):
                                    cs_row = cs_smem_base + (
                                        (wg * Int32(16) + Int32(j0 + k)) * Int32(64)
                                    ) * Int32(2)
                                    c_v = ld_shared_bf16_as_f32_nc(
                                        cs_row + c_rope * Int32(2)
                                    )
                                    s_v = ld_shared_bf16_as_f32_nc(
                                        cs_row + (c_rope + Int32(HALF_ROT)) * Int32(2)
                                    )
                                else:
                                    cs_row = cs_smem_base + (
                                        (wg * Int32(16) + Int32(j0 + k)) * Int32(64)
                                    ) * Int32(4)
                                    c_v = ld_shared_f32_nc(cs_row + c_rope * Int32(4))
                                    s_v = ld_shared_f32_nc(
                                        cs_row + (c_rope + Int32(HALF_ROT)) * Int32(4)
                                    )
                                if is_hi_rope:
                                    yr[k] = fma_f32(yr[k], c_v, yp[k] * s_v)
                                else:
                                    yr[k] = fma_f32(yr[k], c_v, -(yp[k] * s_v))
                        yo = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
                        for k in cutlass.range_constexpr(4):
                            yo[k] = cute.arch.shuffle_sync_bfly(yr[k], 1)
                        if (lane & Int32(1)) == Int32(0):
                            for k in cutlass.range_constexpr(4):
                                st_shared_u32(
                                    out_buf + Int32((j0 + k) * 256) + c_orig * Int32(2),
                                    pack_bf16x2(yr[k], yo[k]),
                                )
                    if wg == Int32(0):
                        bar_sync(5, 128)
                    else:
                        bar_sync(6, 128)

                    w0a, w1a, w2a, w3a = ld_shared_u32x4_nc(
                        out_buf + row8 * Int32(256) + col_chunk * Int32(16)
                    )
                    w0b, w1b, w2b, w3b = ld_shared_u32x4_nc(
                        out_buf + (row8 + Int32(8)) * Int32(256) + col_chunk * Int32(16)
                    )
                    self._store_sf_row(
                        c_base,
                        num_decodes,
                        total_chunks,
                        canvas_start,
                        row8,
                        head,
                        head_ch_base,
                        col_chunk,
                        w0a,
                        w1a,
                        w2a,
                        w3a,
                        out_ptr,
                        q_out_ptr,
                        q_rows_ptr,
                        q_inv_scale,
                        key_cache_ptr,
                        k_inv_scale,
                        slot_mapping_ptr,
                        stride_out,
                        stride_q_out,
                        stride_cache_block,
                        stride_cache_pos,
                        stride_cache_head,
                    )
                    self._store_sf_row(
                        c_base + Int32(1),
                        num_decodes,
                        total_chunks,
                        canvas_start,
                        row8,
                        head,
                        head_ch_base,
                        col_chunk,
                        w0b,
                        w1b,
                        w2b,
                        w3b,
                        out_ptr,
                        q_out_ptr,
                        q_rows_ptr,
                        q_inv_scale,
                        key_cache_ptr,
                        k_inv_scale,
                        slot_mapping_ptr,
                        stride_out,
                        stride_q_out,
                        stride_cache_block,
                        stride_cache_pos,
                        stride_cache_head,
                    )

                tile_idx = next_tile
                it = it + Int32(1)

        cute.arch.sync_threads()
        if warp == Int32(0):
            tmem_dealloc_64(tmem_base)

        # --- FUSED V HEAD ON ALL K CTAs (512 threads = 4 SF chunks/iter!) ---
        if cta_id >= q_ctas_total:
            v_inv_scale = Float32(1.0)
            if cutlass.const_expr(self.kv_cache and self.fp8_kv):
                v_inv_scale = div_rn_f32(Float32(1.0), ld_global_nc_f32(v_scale_ptr))
            v_worker = cta_id - q_ctas_total
            v_workers = Int32(NUM_KV) * k_cph
            sub_c = tid >> Int32(7)  # 0..3
            t_in = tid & Int32(127)
            col_chunk = t_in & Int32(15)
            r_in = t_in >> Int32(4)  # 0..7
            g_idx = v_worker * Int32(4) + sub_c
            stride_c = v_workers * Int32(4)
            while g_idx < total_chunks:
                is_verify = g_idx < num_decodes
                req = Int32(0)
                t_row = Int32(0)
                is_canvas_h0 = Int32(0)
                if is_verify:
                    req = g_idx
                    t_row = req * Int32(8) + r_in
                else:
                    c_rel = g_idx - num_decodes
                    req = c_rel >> Int32(1)
                    half = c_rel & Int32(1)
                    t_row = canvas_start + req * Int32(16) + half * Int32(8) + r_in
                    is_canvas_h0 = Int32(1) - half
                start = req * Int32(8)
                row_in = proj_ptr + Int64(t_row) * Int64(stride_proj) * Int64(2)
                vc0, vc1, vc2, vc3 = ld_global_u32x4(
                    row_in + Int64((QK_DIM + col_chunk * Int32(8)) * Int32(2))
                )
                slot = Int32(-1)
                slot64 = Int64(0)
                start_pos = Int32(0)
                if is_verify:
                    slot = ld_global_i32(
                        slot_d_ptr + Int64(req) * Int64(stride_slot_d) * Int64(4)
                    )
                    slot64 = Int64(slot if slot > Int32(0) else Int32(0))
                    start_pos = Int32(
                        ld_global_i64(positions_ptr + Int64(start) * Int64(8))
                    )
                vp_addr = Int64(0)
                if is_verify and r_in == Int32(0):
                    v_saved_ring = (start_pos + Int32(self.state_w - 2)) % Int32(
                        self.delayed_w
                    )
                    vp_addr = delayed_state_ptr + (
                        slot64 * Int64(stride_delayed_state)
                        + Int64(v_saved_ring * HALF_V + col_chunk * Int32(8))
                    ) * Int64(2)
                else:
                    src1 = (
                        start
                        if (is_canvas_h0 == Int32(1) and r_in == Int32(0))
                        else (t_row - Int32(1))
                    )
                    vp_addr = proj_ptr + (
                        Int64(src1) * Int64(stride_proj)
                        + Int64(DELAYED_OFF + col_chunk * Int32(8))
                    ) * Int64(2)
                vp0, vp1, vp2, vp3 = ld_global_u32x4(vp_addr)
                vd0 = Uint32(0)
                vd1 = Uint32(0)
                vd2 = Uint32(0)
                vd3 = Uint32(0)
                if cutlass.const_expr(self.commit):  # noqa: SIM102
                    if is_verify and slot >= Int32(0):
                        vd0, vd1, vd2, vd3 = ld_global_u32x4(
                            row_in
                            + Int64((DELAYED_OFF + col_chunk * Int32(8)) * Int32(2))
                        )
                row_out = out_ptr + Int64(t_row) * Int64(stride_out) * Int64(2)
                st_global_u32x4(
                    row_out + Int64((QK_DIM + col_chunk * Int32(8)) * Int32(2)),
                    vc0,
                    vc1,
                    vc2,
                    vc3,
                )
                st_global_u32x4(
                    row_out + Int64((DELAYED_OFF + col_chunk * Int32(8)) * Int32(2)),
                    vp0,
                    vp1,
                    vp2,
                    vp3,
                )
                if cutlass.const_expr(self.kv_cache):  # noqa: SIM102
                    if is_verify:
                        cslot = ld_global_i64(
                            slot_mapping_ptr + Int64(t_row) * Int64(8)
                        )
                        self._store_kv_cache_8(
                            value_cache_ptr,
                            v_inv_scale,
                            cslot,
                            Int32(0),
                            col_chunk,
                            vc0,
                            vc1,
                            vc2,
                            vc3,
                            stride_cache_block,
                            stride_cache_pos,
                            stride_cache_head,
                        )
                        self._store_kv_cache_8(
                            value_cache_ptr,
                            v_inv_scale,
                            cslot,
                            Int32(1),
                            col_chunk,
                            vp0,
                            vp1,
                            vp2,
                            vp3,
                            stride_cache_block,
                            stride_cache_pos,
                            stride_cache_head,
                        )
                if cutlass.const_expr(self.commit):  # noqa: SIM102
                    if is_verify and slot >= Int32(0):
                        if sub_c == Int32(0):
                            bar_sync(3, 128)
                        elif sub_c == Int32(1):
                            bar_sync(4, 128)
                        elif sub_c == Int32(2):
                            bar_sync(5, 128)
                        else:
                            bar_sync(6, 128)
                        w_ring = (start_pos + r_in) % Int32(self.delayed_w)
                        st_global_u32x4(
                            delayed_state_ptr
                            + (
                                slot64 * Int64(stride_delayed_state)
                                + Int64(w_ring * HALF_V + col_chunk * Int32(8))
                            )
                            * Int64(2),
                            vd0,
                            vd1,
                            vd2,
                            vd3,
                        )
                g_idx = g_idx + stride_c


# ---------------------------------------------------------------------------
# Compilation & Launch Runtime
# ---------------------------------------------------------------------------


@functools.cache
def compile_zaya_cca_tf(
    tile_mode: str = "tf_tile16",
    decode_rows: int = 16,
    state_w: int = 17,
    kv_cache: bool = False,
    cache_block_size: int = 64,
    commit: bool = True,
    enable_pdl: bool = True,
    cos_sin_bf16: bool = False,
    wd_fp32: bool = False,
    k_temp_fp32: bool = False,
):
    """Compile and cache one TF/AR CCA kernel variant."""
    assert tile_mode in ("tf_tile16", "tf_tile32", "tf_tcgen05"), (
        f"unknown TF tactic {tile_mode}"
    )
    addr = Int64(0)
    i32 = Int32(1)
    kernel: ZayaCcaTfTcgen05Kernel | ZayaCcaTfTileKernel
    if tile_mode == "tf_tcgen05":
        kernel = ZayaCcaTfTcgen05Kernel(
            decode_rows=decode_rows,
            state_w=state_w,
            kv_cache=kv_cache,
            cache_block_size=cache_block_size,
            commit=commit,
            enable_pdl=enable_pdl,
            cos_sin_bf16=cos_sin_bf16,
            wd_fp32=wd_fp32,
            k_temp_fp32=k_temp_fp32,
        )
        return cute.compile(
            kernel,
            *(addr,) * 15,
            *(i32,) * 12,
            make_fake_stream(),
            options="--enable-tvm-ffi",
        )
    kernel = ZayaCcaTfTileKernel(
        block_t=16 if tile_mode == "tf_tile16" else 32,
        decode_rows=decode_rows,
        state_w=state_w,
        kv_cache=kv_cache,
        cache_block_size=cache_block_size,
        commit=commit,
        enable_pdl=enable_pdl,
        cos_sin_bf16=cos_sin_bf16,
        wd_fp32=wd_fp32,
        k_temp_fp32=k_temp_fp32,
    )
    return cute.compile(
        kernel,
        *(addr,) * 15,
        *(i32,) * 11,
        make_fake_stream(),
        options="--enable-tvm-ffi",
    )


def select_tf_tactic(
    num_decodes: int,
    decode_rows: int,
    *,
    commit: bool = True,
    state_w: int | None = None,
) -> tuple[str, int, bool]:
    """Select `(tile_mode, reqs_per_cta, tap_split)` for TF/AR decode on B200."""
    total_tokens = num_decodes * decode_rows
    total_tiles = (total_tokens + 31) // 32
    can_tcgen05 = (
        _is_sm100()
        and total_tokens >= 512
        and (
            (decode_rows == 16 and (not commit or state_w is None or state_w > 16))
            or (
                not commit
                and (total_tiles <= 24 or total_tiles * 11 > 2 * _get_sm_count())
            )
        )
    )
    if can_tcgen05:
        return ("tf_tcgen05", 1, False)
    if total_tokens >= 384:
        return ("tf_tile32", 1, False)
    return ("tf_tile16", 1, False)


@functools.cache
def compile_zaya_cca(
    tile_mode: str = "chunk8",
    reqs_per_cta: int = 1,
    tap_split: bool = True,
    decode_rows: int = 8,
    canvas_rows: int = 16,
    state_w: int = 9,
    pack_q: bool = False,
    fp8_q: bool = False,
    kv_cache: bool = False,
    fp8_kv: bool = False,
    cache_block_size: int = 16,
    commit: bool = True,
    enable_pdl: bool = True,
    cos_sin_bf16: bool = False,
    wd_fp32: bool = False,
    k_temp_fp32: bool = False,
):
    """Compile and cache one CCA kernel variant (call before CUDA graph capture)."""
    addr = Int64(0)
    i32 = Int32(1)
    kernel: ZayaCcaSfTcgen05Kernel | ZayaCcaMultiChunkKernel | ZayaCcaKernel
    if tile_mode == "sf_tcgen05":
        kernel = ZayaCcaSfTcgen05Kernel(
            decode_rows=decode_rows,
            canvas_rows=canvas_rows,
            state_w=state_w,
            pack_q=pack_q,
            fp8_q=fp8_q,
            kv_cache=kv_cache,
            fp8_kv=fp8_kv,
            cache_block_size=cache_block_size,
            commit=commit,
            enable_pdl=enable_pdl,
            cos_sin_bf16=cos_sin_bf16,
            wd_fp32=wd_fp32,
            k_temp_fp32=k_temp_fp32,
        )
        return cute.compile(
            kernel,
            *(addr,) * 20,
            *(i32,) * 14,
            make_fake_stream(),
            options="--enable-tvm-ffi",
        )
    if tile_mode in ("chunk16", "chunk32"):
        chunks_per_cta = 2 if tile_mode == "chunk16" else 4
        kernel = ZayaCcaMultiChunkKernel(
            chunks_per_cta=chunks_per_cta,
            num_warps=8,
            decode_rows=decode_rows,
            canvas_rows=canvas_rows,
            state_w=state_w,
            pack_q=pack_q,
            fp8_q=fp8_q,
            kv_cache=kv_cache,
            fp8_kv=fp8_kv,
            cache_block_size=cache_block_size,
            commit=commit,
            enable_pdl=enable_pdl,
            cos_sin_bf16=cos_sin_bf16,
            wd_fp32=wd_fp32,
            k_temp_fp32=k_temp_fp32,
        )
    else:
        kernel = ZayaCcaKernel(
            tile_mode=tile_mode,
            reqs_per_cta=reqs_per_cta,
            tap_split=tap_split,
            decode_rows=decode_rows,
            canvas_rows=canvas_rows,
            state_w=state_w,
            pack_q=pack_q,
            fp8_q=fp8_q,
            kv_cache=kv_cache,
            fp8_kv=fp8_kv,
            cache_block_size=cache_block_size,
            commit=commit,
            enable_pdl=enable_pdl,
            cos_sin_bf16=cos_sin_bf16,
            wd_fp32=wd_fp32,
            k_temp_fp32=k_temp_fp32,
        )
    return cute.compile(
        kernel,
        *(addr,) * 20,
        *(i32,) * 13,
        make_fake_stream(),
        options="--enable-tvm-ffi",
    )


def select_tactic(
    num_decodes: int,
    state_w: int,
    decode_rows: int = 8,
    *,
    canvas_rows: int = 16,
) -> tuple[str, int, bool]:
    """Select `(tile_mode, reqs_per_cta, tap_split)` for B200 (148 SMs)."""
    if num_decodes <= 8 and state_w > decode_rows:
        return ("chunk8", 1, True)
    if num_decodes <= 16 and state_w > decode_rows:
        return ("chunk16", 1, False)
    if (
        _is_sm100()
        and num_decodes >= 32
        and decode_rows == 8
        and canvas_rows == 16
        and state_w > decode_rows
    ):
        return ("sf_tcgen05", 1, False)
    if state_w > decode_rows:
        return ("chunk32", 1, False)
    return ("req", 1, True)


def cutedsl_cca_qkv(
    proj: torch.Tensor,
    out: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    depthwise_weight: torch.Tensor,
    depthwise_bias: torch.Tensor,
    grouped_weight: torch.Tensor,
    grouped_bias: torch.Tensor,
    k_temperature: torch.Tensor,
    conv_state: torch.Tensor,
    delayed_state: torch.Tensor,
    state_indices_d: torch.Tensor,
    num_decodes: int,
    *,
    decode_rows: int = 8,
    canvas_start: int | None = None,
    canvas_rows: int = 16,
    q_out: torch.Tensor | None = None,
    q_rows: torch.Tensor | None = None,
    q_scale: torch.Tensor | None = None,
    kv_cache: tuple[torch.Tensor, ...] | None = None,
    commit: bool = True,
    enable_pdl: bool = True,
    tactic: tuple[str, int, bool] | None = None,
) -> bool:
    """Launch the CuTeDSL CCA QKV kernel for single-forward decode.

    Returns True (decode states committed in-place when `commit=True`).
    """
    if num_decodes == 0:
        return True
    state_w = conv_state.shape[-2]
    cos_sin_bf16 = cos_sin_cache.dtype == torch.bfloat16
    wd_fp32 = depthwise_weight.dtype == torch.float32
    k_temp_fp32 = k_temperature.dtype == torch.float32

    if canvas_rows == 0:
        assert q_out is None, "TF/AR CuTeDSL CCA does not take q_out"
        has_kv = kv_cache is not None
        if kv_cache is not None:
            key_cache, value_cache, _k_scale, _v_scale, slot_mapping = kv_cache
            assert key_cache.dtype == torch.bfloat16, (
                "TF/AR CuTeDSL CCA fused KV store supports BF16 caches"
            )
            cache_block_size = key_cache.shape[1]
            s_cb, s_cp, s_ch = (
                key_cache.stride(0),
                key_cache.stride(1),
                key_cache.stride(2),
            )
            kc_ptr, vc_ptr = key_cache.data_ptr(), value_cache.data_ptr()
            sm_ptr = slot_mapping.data_ptr()
        else:
            cache_block_size = 64
            s_cb = s_cp = s_ch = 0
            kc_ptr = vc_ptr = sm_ptr = 0
        if tactic is None:
            tile_mode, _, _ = select_tf_tactic(
                num_decodes, decode_rows, commit=commit, state_w=state_w
            )
        else:
            tile_mode, _, _ = tactic
        fn = compile_zaya_cca_tf(
            tile_mode=tile_mode,
            decode_rows=decode_rows,
            state_w=state_w,
            kv_cache=has_kv,
            cache_block_size=cache_block_size,
            commit=commit,
            enable_pdl=enable_pdl,
            cos_sin_bf16=cos_sin_bf16,
            wd_fp32=wd_fp32,
            k_temp_fp32=k_temp_fp32,
        )
        stream = torch._C._cuda_getCurrentRawStream(proj.device.index)
        if tile_mode == "tf_tcgen05":
            total_tiles = (num_decodes * decode_rows + 31) // 32
            q_cph, k_cph = _select_tcgen05_grid(
                total_tiles, _get_sm_count(proj.device.index)
            )
            fn(
                proj.data_ptr(),
                out.data_ptr(),
                positions.data_ptr(),
                cos_sin_cache.data_ptr(),
                depthwise_weight.data_ptr(),
                depthwise_bias.data_ptr(),
                grouped_weight.data_ptr(),
                grouped_bias.data_ptr(),
                k_temperature.data_ptr(),
                conv_state.data_ptr(),
                delayed_state.data_ptr(),
                state_indices_d.data_ptr(),
                kc_ptr,
                vc_ptr,
                sm_ptr,
                proj.stride(0),
                out.stride(0),
                cos_sin_cache.stride(0),
                conv_state.stride(0),
                delayed_state.stride(0),
                state_indices_d.stride(0),
                s_cb,
                s_cp,
                s_ch,
                num_decodes,
                q_cph,
                k_cph,
                stream,
            )
            return commit
        block_t = 16 if tile_mode == "tf_tile16" else 32
        grid_x = (num_decodes * decode_rows + block_t - 1) // block_t
        fn(
            proj.data_ptr(),
            out.data_ptr(),
            positions.data_ptr(),
            cos_sin_cache.data_ptr(),
            depthwise_weight.data_ptr(),
            depthwise_bias.data_ptr(),
            grouped_weight.data_ptr(),
            grouped_bias.data_ptr(),
            k_temperature.data_ptr(),
            conv_state.data_ptr(),
            delayed_state.data_ptr(),
            state_indices_d.data_ptr(),
            kc_ptr,
            vc_ptr,
            sm_ptr,
            proj.stride(0),
            out.stride(0),
            cos_sin_cache.stride(0),
            conv_state.stride(0),
            delayed_state.stride(0),
            state_indices_d.stride(0),
            s_cb,
            s_cp,
            s_ch,
            num_decodes,
            grid_x,
            stream,
        )
        return commit

    if canvas_start is None:
        canvas_start = num_decodes * decode_rows

    if tactic is None:
        tile_mode, reqs_per_cta, tap_split = select_tactic(
            num_decodes, state_w, decode_rows, canvas_rows=canvas_rows
        )
    else:
        tile_mode, reqs_per_cta, tap_split = tactic

    pack_q = q_out is not None
    fp8_q = q_out is not None and q_out.dtype == torch.float8_e4m3fn
    has_kv = kv_cache is not None
    if kv_cache is not None:
        key_cache, value_cache, k_scale, v_scale, slot_mapping = kv_cache
        fp8_kv = key_cache.dtype == torch.float8_e4m3fn
        cache_block_size = key_cache.shape[1]
        s_cb, s_cp, s_ch = (
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
        )
        kc_ptr, vc_ptr = key_cache.data_ptr(), value_cache.data_ptr()
        ks_ptr = k_scale.data_ptr() if k_scale is not None else 0
        vs_ptr = v_scale.data_ptr() if v_scale is not None else 0
        sm_ptr = slot_mapping.data_ptr()
    else:
        fp8_kv = False
        cache_block_size = 16
        s_cb = s_cp = s_ch = 0
        kc_ptr = vc_ptr = ks_ptr = vs_ptr = sm_ptr = 0

    fn = compile_zaya_cca(
        tile_mode=tile_mode,
        reqs_per_cta=reqs_per_cta,
        tap_split=tap_split,
        decode_rows=decode_rows,
        canvas_rows=canvas_rows,
        state_w=state_w,
        pack_q=pack_q,
        fp8_q=fp8_q,
        kv_cache=has_kv,
        fp8_kv=fp8_kv,
        cache_block_size=cache_block_size,
        commit=commit,
        enable_pdl=enable_pdl,
        cos_sin_bf16=cos_sin_bf16,
        wd_fp32=wd_fp32,
        k_temp_fp32=k_temp_fp32,
    )

    stream = torch._C._cuda_getCurrentRawStream(proj.device.index)
    if tile_mode == "sf_tcgen05":
        total_tiles = (num_decodes * 3 + 3) // 4
        q_cph, k_cph = _select_tcgen05_grid(
            total_tiles, _get_sm_count(proj.device.index)
        )
        fn(
            proj.data_ptr(),
            out.data_ptr(),
            q_out.data_ptr() if q_out is not None else 0,
            q_rows.data_ptr() if pack_q and q_rows is not None else 0,
            q_scale.data_ptr() if fp8_q and q_scale is not None else 0,
            positions.data_ptr(),
            cos_sin_cache.data_ptr(),
            depthwise_weight.data_ptr(),
            depthwise_bias.data_ptr(),
            grouped_weight.data_ptr(),
            grouped_bias.data_ptr(),
            k_temperature.data_ptr(),
            conv_state.data_ptr(),
            delayed_state.data_ptr(),
            state_indices_d.data_ptr(),
            kc_ptr,
            vc_ptr,
            ks_ptr,
            vs_ptr,
            sm_ptr,
            proj.stride(0),
            out.stride(0),
            q_out.stride(0) if q_out is not None else 0,
            cos_sin_cache.stride(0),
            conv_state.stride(0),
            delayed_state.stride(0),
            state_indices_d.stride(0),
            s_cb,
            s_cp,
            s_ch,
            num_decodes,
            canvas_start,
            q_cph,
            k_cph,
            stream,
        )
        return commit

    if tile_mode == "chunk8":
        grid_x = num_decodes * 3
    elif tile_mode == "chunk16":
        grid_x = (num_decodes * 3 + 1) // 2
    elif tile_mode == "chunk32":
        grid_x = (num_decodes * 3 + 3) // 4
    else:
        grid_x = (num_decodes + reqs_per_cta - 1) // reqs_per_cta

    fn(
        proj.data_ptr(),
        out.data_ptr(),
        q_out.data_ptr() if q_out is not None else 0,
        q_rows.data_ptr() if pack_q and q_rows is not None else 0,
        q_scale.data_ptr() if fp8_q and q_scale is not None else 0,
        positions.data_ptr(),
        cos_sin_cache.data_ptr(),
        depthwise_weight.data_ptr(),
        depthwise_bias.data_ptr(),
        grouped_weight.data_ptr(),
        grouped_bias.data_ptr(),
        k_temperature.data_ptr(),
        conv_state.data_ptr(),
        delayed_state.data_ptr(),
        state_indices_d.data_ptr(),
        kc_ptr,
        vc_ptr,
        ks_ptr,
        vs_ptr,
        sm_ptr,
        proj.stride(0),
        out.stride(0),
        q_out.stride(0) if q_out is not None else 0,
        cos_sin_cache.stride(0),
        conv_state.stride(0),
        delayed_state.stride(0),
        state_indices_d.stride(0),
        s_cb,
        s_cp,
        s_ch,
        num_decodes,
        canvas_start,
        grid_x,
        stream,
    )
    return commit
