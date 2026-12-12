# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM100 (Blackwell) CuTeDSL TVM-FFI fused canvas kernels for the BF16
`trtllm-gen` context paths, in place of the Triton
`_canvas_self_attention_kernel`:

- `launch_trtllm_canvas_sf`: Single-stream PDL SF canvas self-attention +
  KV-cache tail + base-2 LSE context merge + scheduled copy for `trtllm-gen`.
- `launch_trtllm_canvas_tf`: Single-stream PDL TF draft canvas self-attention
  + strict KV-cache tail + base-2 LSE context merge for `trtllm-gen`.
"""

from __future__ import annotations

import math

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

_LOG2E = 1.4426950408889634
_SF_CANVAS_ROWS = 16
_TF_DRAFT_ROWS = 17

_SmemAllocator = getattr(
    getattr(cutlass, "memory", None),
    "SmemAllocator",
    cutlass.utils.SmemAllocator,
)


def _mlir_type(ty):
    if ty is Int32 or ty is Uint32:
        return T.i32()
    if ty is Int64:
        return T.i64()
    if ty is Float32:
        return T.f32()
    raise TypeError(f"Unsupported inline-asm type: {ty}")


def _ptx(code, constraints, args, result_types=None, pure=False, loc=None, ip=None):
    ir_args = [a.ir_value(loc=loc, ip=ip) for a in args]
    if result_types is None:
        llvm.inline_asm(
            None,
            ir_args,
            code,
            constraints,
            has_side_effects=not pure,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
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
            has_side_effects=not pure,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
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
        has_side_effects=not pure,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return result_types(res)


def _asm(result_types=None, pure=False):
    def decorator(fn):
        @dsl_user_op
        def wrapper(*args, loc=None, ip=None, **kwargs):
            code, constraints, ptx_args = fn(*args, **kwargs)
            return _ptx(
                code,
                constraints,
                ptx_args,
                result_types=result_types,
                pure=pure,
                loc=loc,
                ip=ip,
            )

        return wrapper

    return decorator


@_asm(Int32, pure=False)
def ld_global_nc_i32(addr: Int64):
    return "ld.global.nc.s32 $0, [$1];", "=r,l,~{memory}", (Int64(addr),)


@_asm(Int64, pure=False)
def ld_global_nc_i64(addr: Int64):
    return "ld.global.nc.s64 $0, [$1];", "=l,l,~{memory}", (Int64(addr),)


@_asm(Float32, pure=False)
def ld_global_f32(addr: Int64):
    return "ld.global.f32 $0, [$1];", "=f,l,~{memory}", (Int64(addr),)


@_asm((Uint32, Uint32, Uint32, Uint32), pure=False)
def ld_global_u32x4(addr: Int64):
    return (
        "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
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
def cp_async_wait_1():
    return "cp.async.wait_group 1;", "~{memory}", ()


@_asm()
def cp_async_wait_0():
    return "cp.async.wait_group 0;", "~{memory}", ()


@_asm(Uint32, pure=False)
def ld_shared_u32(smem_addr: Int32):
    return "ld.shared.u32 $0, [$1];", "=r,r,~{memory}", (Int32(smem_addr),)


@_asm()
def st_shared_u32(smem_addr: Int32, val: Uint32):
    return (
        "st.shared.u32 [$0], $1;",
        "r,r,~{memory}",
        (Int32(smem_addr), Uint32(val)),
    )


@_asm()
def st_shared_u32x4(smem_addr: Int32, w0, w1, w2, w3):
    return (
        "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r,~{memory}",
        (Int32(smem_addr), Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3)),
    )


@_asm()
def st_shared_f32(smem_addr: Int32, val: Float32):
    return "st.shared.f32 [$0], $1;", "r,f,~{memory}", (Int32(smem_addr), Float32(val))


@_asm(Float32, pure=False)
def ld_shared_f32(smem_addr: Int32):
    return "ld.shared.f32 $0, [$1];", "=f,r,~{memory}", (Int32(smem_addr),)


@_asm((Uint32, Uint32, Uint32, Uint32), pure=False)
def ld_shared_u32x4(smem_addr: Int32):
    return (
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
        (Int32(smem_addr),),
    )


@_asm((Uint32, Uint32, Uint32, Uint32), pure=False)
def ldmatrix_x4(smem_addr: Int32):
    return (
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
        (Int32(smem_addr),),
    )


@_asm((Uint32, Uint32), pure=False)
def ldmatrix_x2(smem_addr: Int32):
    return (
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {$0, $1}, [$2];",
        "=r,=r,r,~{memory}",
        (Int32(smem_addr),),
    )


@_asm((Uint32, Uint32, Uint32, Uint32), pure=False)
def ldmatrix_x4_trans(smem_addr: Int32):
    return (
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
        (Int32(smem_addr),),
    )


@_asm((Float32, Float32, Float32, Float32), pure=True)
def mma_m16n8k16_bf16(
    a0, a1, a2, a3, b0, b1, c0: Float32, c1: Float32, c2: Float32, c3: Float32
):
    return (
        (
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};"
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


@_asm(Float32, pure=False)
def shfl_bfly_f32(val: Float32, offset: int):
    return (
        f"shfl.sync.bfly.b32 $0, $1, {offset}, 31, 0xffffffff;",
        "=f,f",
        (Float32(val),),
    )


@cute.jit
def _swizzle_ch(row: Int32, ch: Int32) -> Int32:
    """Bank-conflict-free 16B-chunk swizzle for [rows, 128] BF16 (256B/row)."""
    return (ch & Int32(8)) | ((ch & Int32(7)) ^ (row & Int32(7)))


@cute.jit
def _ld_idx_i32_or_i64(ptr: Int64, idx: Int32, elem_bytes: Int32) -> Int32:
    res = Int32(0)
    if elem_bytes == Int32(8):
        res = Int32(ld_global_nc_i64(ptr + Int64(idx) * Int64(8)))
    else:
        res = ld_global_nc_i32(ptr + Int64(idx) * Int64(4))
    return res


class CuteDslTrtllmCanvasSFKernel:
    """4-warp SM100 CuTeDSL PDL SF Canvas Self-Attn + KV-Tail + Context Merge.

    Grid: `(B, Hq, 1)`, Block: `128` threads (4 warps).
    SMEM: `24,704 B` (~24.1 KB), 0 B register spill.
    Issues `cp.async` for Q/K/V and KV-cache tail before
    `griddepcontrol_wait()`, signals `griddepcontrol_launch_dependents()`
    for PDL overlap with the dependent grid, pipelines `sCtx` L2/HBM loads
    behind QK MMA + softmax + PV MMA, merges directly in registers before
    vectorized 128-bit stores, and copies scheduled verify rows in the same CTA.
    """

    def __init__(self, block_size: int = 64):
        self.block_size = block_size
        self.block_shift = int(math.log2(block_size))
        self.block_mask = block_size - 1

    @cute.jit
    def __call__(
        self,
        q_ptr: Int64,
        ck_ptr: Int64,
        cv_ptr: Int64,
        kc_ptr: Int64,
        vc_ptr: Int64,
        bt_ptr: Int64,
        anchor_ptr: Int64,
        cstart_ptr: Int64,
        sstart_ptr: Int64,
        ctx_ptr: Int64,
        lse_ptr: Int64,
        out_canvas_ptr: Int64,
        out_sched_ptr: Int64,
        stride_qt: Int64,
        stride_qh: Int64,
        stride_kt: Int64,
        stride_kh: Int64,
        stride_vt: Int64,
        stride_vh: Int64,
        stride_kc_b: Int64,
        stride_kc_s: Int64,
        stride_kc_h: Int64,
        stride_bt_r: Int64,
        stride_ct: Int64,
        stride_ch: Int64,
        stride_lse_h: Int64,
        stride_lse_q: Int64,
        stride_oct: Int64,
        stride_och: Int64,
        stride_ost: Int64,
        stride_osh: Int64,
        scale_log2e: Float32,
        cstart_bytes: Int32,
        anchor_bytes: Int32,
        q_at_context: Int32,
        batch_size: Int32,
        num_q_heads: Int32,
        stream: cuda_drv.CUstream,
    ):
        self.kernel(
            q_ptr,
            ck_ptr,
            cv_ptr,
            kc_ptr,
            vc_ptr,
            bt_ptr,
            anchor_ptr,
            cstart_ptr,
            sstart_ptr,
            ctx_ptr,
            lse_ptr,
            out_canvas_ptr,
            out_sched_ptr,
            stride_qt,
            stride_qh,
            stride_kt,
            stride_kh,
            stride_vt,
            stride_vh,
            stride_kc_b,
            stride_kc_s,
            stride_kc_h,
            stride_bt_r,
            stride_ct,
            stride_ch,
            stride_lse_h,
            stride_lse_q,
            stride_oct,
            stride_och,
            stride_ost,
            stride_osh,
            scale_log2e,
            cstart_bytes,
            anchor_bytes,
            q_at_context,
        ).launch(
            grid=[batch_size, num_q_heads, 1],
            block=[128, 1, 1],
            smem=24704,
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        q_ptr: Int64,
        ck_ptr: Int64,
        cv_ptr: Int64,
        kc_ptr: Int64,
        vc_ptr: Int64,
        bt_ptr: Int64,
        anchor_ptr: Int64,
        cstart_ptr: Int64,
        sstart_ptr: Int64,
        ctx_ptr: Int64,
        lse_ptr: Int64,
        out_canvas_ptr: Int64,
        out_sched_ptr: Int64,
        stride_qt: Int64,
        stride_qh: Int64,
        stride_kt: Int64,
        stride_kh: Int64,
        stride_vt: Int64,
        stride_vh: Int64,
        stride_kc_b: Int64,
        stride_kc_s: Int64,
        stride_kc_h: Int64,
        stride_bt_r: Int64,
        stride_ct: Int64,
        stride_ch: Int64,
        stride_lse_h: Int64,
        stride_lse_q: Int64,
        stride_oct: Int64,
        stride_och: Int64,
        stride_ost: Int64,
        stride_osh: Int64,
        scale_log2e: Float32,
        cstart_bytes: Int32,
        anchor_bytes: Int32,
        q_at_context: Int32,
    ):
        tid = cute.arch.thread_idx()[0]
        w_sub = tid >> Int32(5)
        lane = tid & Int32(31)
        sub_r = tid >> Int32(4)
        lane16 = tid & Int32(15)
        b = cute.arch.block_idx()[0]
        h = cute.arch.block_idx()[1]
        kv_h = h >> Int32(2)

        smem_alloc = _SmemAllocator()
        smem_buf = smem_alloc.allocate(24704, byte_alignment=128)
        smem_base = Int32(smem_buf.toint())

        # [0..4096)     : sQ[16, 128] BF16 (swizzled)
        # [4096..12288) : sK[32, 128] BF16 (swizzled); [4096..8192) reused as sOut
        # [12288..20480): sV[32, 128] BF16 (swizzled)
        # [20480..24576): sCtx[16, 128] BF16 (linear)
        # [24576..24640): sTailValid[16] FP32
        # [24640..24704): sCtxLse[16] FP32
        sQ_base = smem_base
        sK_base = smem_base + Int32(4096)
        sV_base = smem_base + Int32(12288)
        sCtx_base = smem_base + Int32(20480)
        sOut_base = smem_base + Int32(4096)
        sTailValid_base = smem_base + Int32(24576)
        sCtxLse_base = smem_base + Int32(24640)

        col_off_b = Int64(lane16 * Int32(16))
        neg_inf = Float32(float("-inf"))
        cstart = _ld_idx_i32_or_i64(cstart_ptr, b, cstart_bytes)
        anchor = _ld_idx_i32_or_i64(anchor_ptr, b, anchor_bytes)
        s0 = ld_global_nc_i32(sstart_ptr + Int64(b) * Int64(4))
        s1 = ld_global_nc_i32(sstart_ptr + Int64(b + Int32(1)) * Int64(4))
        qlen = s1 - s0
        seg_row0 = b * Int32(_SF_CANVAS_ROWS)
        q_row0 = seg_row0
        if q_at_context != Int32(0):
            q_row0 = cstart

        for it in cutlass.range_constexpr(2):
            idx = tid + Int32(it * 128)
            qr = idx >> Int32(4)
            qch = idx & Int32(15)
            sw = _swizzle_ch(qr, qch)
            cp_async_16(
                sQ_base + qr * Int32(256) + sw * Int32(16),
                q_ptr
                + (Int64(q_row0 + qr) * stride_qt + Int64(h) * stride_qh) * Int64(2)
                + Int64(qch * Int32(16)),
            )
            cp_async_16(
                sK_base + qr * Int32(256) + sw * Int32(16),
                ck_ptr
                + (Int64(seg_row0 + qr) * stride_kt + Int64(kv_h) * stride_kh)
                * Int64(2)
                + Int64(qch * Int32(16)),
            )
            cp_async_16(
                sV_base + qr * Int32(256) + sw * Int32(16),
                cv_ptr
                + (Int64(seg_row0 + qr) * stride_vt + Int64(kv_h) * stride_vh)
                * Int64(2)
                + Int64(qch * Int32(16)),
            )
            # SF KV-tail (TAIL_STRICT=False): pos = anchor - 15 + qr, tc >= r
            pos = anchor - Int32(15) + qr
            valid_t = pos >= Int32(0)
            if qch == Int32(0):
                tv_f = Float32(0.0)
                if valid_t:
                    tv_f = Float32(1.0)
                st_shared_f32(sTailValid_base + qr * Int32(4), tv_f)
            sw_t = _swizzle_ch(qr + Int32(16), qch)
            off_t = (qr + Int32(16)) * Int32(256) + sw_t * Int32(16)
            if valid_t:
                page = pos >> Int32(self.block_shift)
                slot = pos & Int32(self.block_mask)
                blk = ld_global_nc_i32(
                    bt_ptr + (Int64(b) * stride_bt_r + Int64(page)) * Int64(4)
                )
                kv_off = (
                    Int64(blk) * stride_kc_b
                    + Int64(slot) * stride_kc_s
                    + Int64(kv_h) * stride_kc_h
                ) * Int64(2) + Int64(qch * Int32(16))
                cp_async_16(sK_base + off_t, kc_ptr + kv_off)
                cp_async_16(sV_base + off_t, vc_ptr + kv_off)
            else:
                z = Uint32(0)
                st_shared_u32x4(sK_base + off_t, z, z, z, z)
                st_shared_u32x4(sV_base + off_t, z, z, z, z)
        cp_async_commit()

        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()

        if tid < Int32(16):
            lv = ld_global_f32(
                lse_ptr
                + (Int64(h) * stride_lse_h + Int64(cstart + tid) * stride_lse_q)
                * Int64(4)
            )
            st_shared_f32(sCtxLse_base + tid * Int32(4), lv)
        for it in cutlass.range_constexpr(2):
            cr = sub_r + Int32(it * 8)
            cp_async_16(
                sCtx_base + cr * Int32(256) + lane16 * Int32(16),
                ctx_ptr
                + (Int64(cstart + cr) * stride_ct + Int64(h) * stride_ch) * Int64(2)
                + col_off_b,
            )
        cp_async_commit()
        cp_async_wait_1()
        cute.arch.sync_threads()

        s_acc = [Float32(0.0) for _ in range(16)]
        ldm_q_row = lane & Int32(15)
        ldm_q_sub = (lane >> Int32(4)) & Int32(1)
        ldm_k_row = lane & Int32(7)
        ldm_k_sub = (lane >> Int32(3)) & Int32(1)

        for k_step in cutlass.range_constexpr(8):
            ch_q = Int32(k_step * 2) + ldm_q_sub
            sw_q = _swizzle_ch(ldm_q_row, ch_q)
            qa0, qa1, qa2, qa3 = ldmatrix_x4(
                sQ_base + ldm_q_row * Int32(256) + sw_q * Int32(16)
            )
            ch_k = Int32(k_step * 2) + ldm_k_sub
            for nt in cutlass.range_constexpr(4):
                kr = Int32(nt * 8) + ldm_k_row
                sw_k = _swizzle_ch(kr, ch_k)
                kb0, kb1 = ldmatrix_x2(sK_base + kr * Int32(256) + sw_k * Int32(16))
                i0 = nt * 4
                (
                    s_acc[i0],
                    s_acc[i0 + 1],
                    s_acc[i0 + 2],
                    s_acc[i0 + 3],
                ) = mma_m16n8k16_bf16(
                    qa0,
                    qa1,
                    qa2,
                    qa3,
                    kb0,
                    kb1,
                    s_acc[i0],
                    s_acc[i0 + 1],
                    s_acc[i0 + 2],
                    s_acc[i0 + 3],
                )

        r0 = lane >> Int32(2)
        r1 = r0 + Int32(8)
        tg = lane & Int32(3)
        s_r0 = []
        s_r1 = []
        for nt in cutlass.range_constexpr(4):
            i0 = nt * 4
            v0 = s_acc[i0] * scale_log2e
            v1 = s_acc[i0 + 1] * scale_log2e
            v2 = s_acc[i0 + 2] * scale_log2e
            v3 = s_acc[i0 + 3] * scale_log2e
            if const_expr(nt >= 2):
                tc0 = Int32((nt - 2) * 8) + tg * Int32(2)
                tc1 = tc0 + Int32(1)
                tv0 = ld_shared_f32(sTailValid_base + tc0 * Int32(4))
                tv1 = ld_shared_f32(sTailValid_base + tc1 * Int32(4))
                if tv0 == Float32(0.0) or tc0 < r0:
                    v0 = neg_inf
                if tv0 == Float32(0.0) or tc0 < r1:
                    v2 = neg_inf
                if tv1 == Float32(0.0) or tc1 < r0:
                    v1 = neg_inf
                if tv1 == Float32(0.0) or tc1 < r1:
                    v3 = neg_inf
            s_r0.append(v0)
            s_r0.append(v1)
            s_r1.append(v2)
            s_r1.append(v3)

        m0 = s_r0[0]
        m1 = s_r1[0]
        for j in cutlass.range_constexpr(1, 8):
            m0 = max_f32(m0, s_r0[j])
            m1 = max_f32(m1, s_r1[j])
        m0 = max_f32(m0, shfl_bfly_f32(m0, 1))
        m0 = max_f32(m0, shfl_bfly_f32(m0, 2))
        m1 = max_f32(m1, shfl_bfly_f32(m1, 1))
        m1 = max_f32(m1, shfl_bfly_f32(m1, 2))

        p_r0 = []
        p_r1 = []
        sum0 = Float32(0.0)
        sum1 = Float32(0.0)
        for j in cutlass.range_constexpr(8):
            e0 = exp2_f32(s_r0[j] - m0)
            e1 = exp2_f32(s_r1[j] - m1)
            p_r0.append(e0)
            p_r1.append(e1)
            sum0 = sum0 + e0
            sum1 = sum1 + e1
        sum0 = sum0 + shfl_bfly_f32(sum0, 1)
        sum0 = sum0 + shfl_bfly_f32(sum0, 2)
        sum1 = sum1 + shfl_bfly_f32(sum1, 1)
        sum1 = sum1 + shfl_bfly_f32(sum1, 2)

        pa0_0 = pack_bf16x2(p_r0[0], p_r0[1])
        pa0_1 = pack_bf16x2(p_r1[0], p_r1[1])
        pa0_2 = pack_bf16x2(p_r0[2], p_r0[3])
        pa0_3 = pack_bf16x2(p_r1[2], p_r1[3])
        pa1_0 = pack_bf16x2(p_r0[4], p_r0[5])
        pa1_1 = pack_bf16x2(p_r1[4], p_r1[5])
        pa1_2 = pack_bf16x2(p_r0[6], p_r0[7])
        pa1_3 = pack_bf16x2(p_r1[6], p_r1[7])

        o_acc = [Float32(0.0) for _ in range(16)]
        ldm_v_r = lane & Int32(15)
        ldm_v_half = (lane >> Int32(4)) & Int32(1)
        ch_base = w_sub * Int32(4)

        for nt_pair in cutlass.range_constexpr(2):
            v_ch = ch_base + Int32(nt_pair * 2) + ldm_v_half
            sw_v0 = _swizzle_ch(ldm_v_r, v_ch)
            vb0, vb1, vb2, vb3 = ldmatrix_x4_trans(
                sV_base + ldm_v_r * Int32(256) + sw_v0 * Int32(16)
            )
            i0 = nt_pair * 8
            (
                o_acc[i0],
                o_acc[i0 + 1],
                o_acc[i0 + 2],
                o_acc[i0 + 3],
            ) = mma_m16n8k16_bf16(
                pa0_0,
                pa0_1,
                pa0_2,
                pa0_3,
                vb0,
                vb1,
                o_acc[i0],
                o_acc[i0 + 1],
                o_acc[i0 + 2],
                o_acc[i0 + 3],
            )
            (
                o_acc[i0 + 4],
                o_acc[i0 + 5],
                o_acc[i0 + 6],
                o_acc[i0 + 7],
            ) = mma_m16n8k16_bf16(
                pa0_0,
                pa0_1,
                pa0_2,
                pa0_3,
                vb2,
                vb3,
                o_acc[i0 + 4],
                o_acc[i0 + 5],
                o_acc[i0 + 6],
                o_acc[i0 + 7],
            )

            vr1 = ldm_v_r + Int32(16)
            sw_v1 = _swizzle_ch(vr1, v_ch)
            vb0, vb1, vb2, vb3 = ldmatrix_x4_trans(
                sV_base + vr1 * Int32(256) + sw_v1 * Int32(16)
            )
            (
                o_acc[i0],
                o_acc[i0 + 1],
                o_acc[i0 + 2],
                o_acc[i0 + 3],
            ) = mma_m16n8k16_bf16(
                pa1_0,
                pa1_1,
                pa1_2,
                pa1_3,
                vb0,
                vb1,
                o_acc[i0],
                o_acc[i0 + 1],
                o_acc[i0 + 2],
                o_acc[i0 + 3],
            )
            (
                o_acc[i0 + 4],
                o_acc[i0 + 5],
                o_acc[i0 + 6],
                o_acc[i0 + 7],
            ) = mma_m16n8k16_bf16(
                pa1_0,
                pa1_1,
                pa1_2,
                pa1_3,
                vb2,
                vb3,
                o_acc[i0 + 4],
                o_acc[i0 + 5],
                o_acc[i0 + 6],
                o_acc[i0 + 7],
            )

        cp_async_wait_0()
        cute.arch.sync_threads()

        olse0 = m0 + log2_f32(sum0)
        clse0 = ld_shared_f32(sCtxLse_base + r0 * Int32(4))
        ok0 = (anchor + r0 >= Int32(16)) and (clse0 > neg_inf)
        ml0 = olse0
        if ok0:
            ml0 = max_f32(olse0, clse0)
        wo_u0 = exp2_f32(m0 - ml0)
        wo_n0 = exp2_f32(olse0 - ml0)
        wc0 = Float32(0.0)
        if ok0:
            wc0 = exp2_f32(clse0 - ml0)
        inv_d0 = rcp_f32(wo_n0 + wc0)
        so0 = wo_u0 * inv_d0
        sc0 = wc0 * inv_d0

        olse1 = m1 + log2_f32(sum1)
        clse1 = ld_shared_f32(sCtxLse_base + r1 * Int32(4))
        ok1 = (anchor + r1 >= Int32(16)) and (clse1 > neg_inf)
        ml1 = olse1
        if ok1:
            ml1 = max_f32(olse1, clse1)
        wo_u1 = exp2_f32(m1 - ml1)
        wo_n1 = exp2_f32(olse1 - ml1)
        wc1 = Float32(0.0)
        if ok1:
            wc1 = exp2_f32(clse1 - ml1)
        inv_d1 = rcp_f32(wo_n1 + wc1)
        so1 = wo_u1 * inv_d1
        sc1 = wc1 * inv_d1

        col_base = w_sub * Int32(32)
        for nt in cutlass.range_constexpr(4):
            col = col_base + Int32(nt * 8) + tg * Int32(2)
            i0 = nt * 4
            a0, a1 = mul2_f32(o_acc[i0], o_acc[i0 + 1], so0, so0)
            if ok0:
                f0, f1 = unpack_bf16x2(
                    ld_shared_u32(sCtx_base + r0 * Int32(256) + col * Int32(2))
                )
                a0, a1 = fma2_f32(f0, f1, sc0, sc0, a0, a1)
            st_shared_u32(
                sOut_base + r0 * Int32(256) + col * Int32(2),
                pack_bf16x2(a0, a1),
            )

            b0, b1 = mul2_f32(o_acc[i0 + 2], o_acc[i0 + 3], so1, so1)
            if ok1:
                g0, g1 = unpack_bf16x2(
                    ld_shared_u32(sCtx_base + r1 * Int32(256) + col * Int32(2))
                )
                b0, b1 = fma2_f32(g0, g1, sc1, sc1, b0, b1)
            st_shared_u32(
                sOut_base + r1 * Int32(256) + col * Int32(2),
                pack_bf16x2(b0, b1),
            )

        cute.arch.sync_threads()
        w0 = Uint32(0)
        w1 = Uint32(0)
        w2 = Uint32(0)
        w3 = Uint32(0)
        if sub_r < qlen:
            q_row = Int64(cstart + Int32(_SF_CANVAS_ROWS) + sub_r)
            w0, w1, w2, w3 = ld_global_u32x4(
                ctx_ptr
                + (q_row * stride_ct + Int64(h) * stride_ch) * Int64(2)
                + col_off_b
            )
        for it in cutlass.range_constexpr(2):
            rk = sub_r + Int32(it * 8)
            p0, p1, p2, p3 = ld_shared_u32x4(
                sOut_base + rk * Int32(256) + lane16 * Int32(16)
            )
            st_global_u32x4(
                out_canvas_ptr
                + (Int64(seg_row0 + rk) * stride_oct + Int64(h) * stride_och) * Int64(2)
                + col_off_b,
                p0,
                p1,
                p2,
                p3,
            )

        if sub_r < qlen:
            st_global_u32x4(
                out_sched_ptr
                + (Int64(s0 + sub_r) * stride_ost + Int64(h) * stride_osh) * Int64(2)
                + col_off_b,
                w0,
                w1,
                w2,
                w3,
            )
        r = sub_r + Int32(8)
        while r < qlen:
            q_row = Int64(cstart + Int32(_SF_CANVAS_ROWS) + r)
            w0, w1, w2, w3 = ld_global_u32x4(
                ctx_ptr
                + (q_row * stride_ct + Int64(h) * stride_ch) * Int64(2)
                + col_off_b
            )
            st_global_u32x4(
                out_sched_ptr
                + (Int64(s0 + r) * stride_ost + Int64(h) * stride_osh) * Int64(2)
                + col_off_b,
                w0,
                w1,
                w2,
                w3,
            )
            r = r + Int32(8)


class CuteDslTrtllmCanvasTFKernel:
    """4-warp SM100 CuTeDSL PDL TF Draft Canvas Self-Attn + Strict KV-Tail + Merge.

    Grid: `(B, Hq, 1)`, Block: `128` threads (4 warps).
    SMEM: `25,984 B` (~25.4 KB), 0 B register spill. Handles `ROWS=17`,
    `CAUSAL_LEAD=True`, `CACHE_TAIL=True`, `TAIL_STRICT=True`, and short
    `context_lens < 17` safely without NaNs or stale-LSE contamination.
    """

    def __init__(self, block_size: int = 64):
        self.block_size = block_size
        self.block_shift = int(math.log2(block_size))
        self.block_mask = block_size - 1

    @cute.jit
    def __call__(
        self,
        q_ptr: Int64,
        k_ptr: Int64,
        v_ptr: Int64,
        kc_ptr: Int64,
        vc_ptr: Int64,
        bt_ptr: Int64,
        ctx_len_ptr: Int64,
        cstart_ptr: Int64,
        ctx_ptr: Int64,
        lse_ptr: Int64,
        out_ptr: Int64,
        stride_qt: Int64,
        stride_qh: Int64,
        stride_kt: Int64,
        stride_kh: Int64,
        stride_vt: Int64,
        stride_vh: Int64,
        stride_kc_b: Int64,
        stride_kc_s: Int64,
        stride_kc_h: Int64,
        stride_bt_r: Int64,
        stride_ct: Int64,
        stride_ch: Int64,
        stride_lse_h: Int64,
        stride_lse_q: Int64,
        stride_ot: Int64,
        stride_oh: Int64,
        scale_log2e: Float32,
        cstart_bytes: Int32,
        ctx_len_bytes: Int32,
        batch_size: Int32,
        num_q_heads: Int32,
        stream: cuda_drv.CUstream,
    ):
        self.kernel(
            q_ptr,
            k_ptr,
            v_ptr,
            kc_ptr,
            vc_ptr,
            bt_ptr,
            ctx_len_ptr,
            cstart_ptr,
            ctx_ptr,
            lse_ptr,
            out_ptr,
            stride_qt,
            stride_qh,
            stride_kt,
            stride_kh,
            stride_vt,
            stride_vh,
            stride_kc_b,
            stride_kc_s,
            stride_kc_h,
            stride_bt_r,
            stride_ct,
            stride_ch,
            stride_lse_h,
            stride_lse_q,
            stride_ot,
            stride_oh,
            scale_log2e,
            cstart_bytes,
            ctx_len_bytes,
        ).launch(
            grid=[batch_size, num_q_heads, 1],
            block=[128, 1, 1],
            smem=25984,
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        q_ptr: Int64,
        k_ptr: Int64,
        v_ptr: Int64,
        kc_ptr: Int64,
        vc_ptr: Int64,
        bt_ptr: Int64,
        ctx_len_ptr: Int64,
        cstart_ptr: Int64,
        ctx_ptr: Int64,
        lse_ptr: Int64,
        out_ptr: Int64,
        stride_qt: Int64,
        stride_qh: Int64,
        stride_kt: Int64,
        stride_kh: Int64,
        stride_vt: Int64,
        stride_vh: Int64,
        stride_kc_b: Int64,
        stride_kc_s: Int64,
        stride_kc_h: Int64,
        stride_bt_r: Int64,
        stride_ct: Int64,
        stride_ch: Int64,
        stride_lse_h: Int64,
        stride_lse_q: Int64,
        stride_ot: Int64,
        stride_oh: Int64,
        scale_log2e: Float32,
        cstart_bytes: Int32,
        ctx_len_bytes: Int32,
    ):
        tid = cute.arch.thread_idx()[0]
        w_sub = tid >> Int32(5)
        lane = tid & Int32(31)
        sub_r = tid >> Int32(4)
        lane16 = tid & Int32(15)
        b = cute.arch.block_idx()[0]
        h = cute.arch.block_idx()[1]
        kv_h = h >> Int32(2)

        smem_alloc = _SmemAllocator()
        smem_buf = smem_alloc.allocate(25984, byte_alignment=128)
        smem_base = Int32(smem_buf.toint())

        # [0..4096)     : sQ[16, 128] BF16 (rows 1..16, swizzled)
        # [4096..12288) : sK[32, 128] BF16 (0..16 canvas, 17..31 tail t=1..15)
        #                 reused as sOut[16, 128] ([4096..8192)) + sOut0 ([8192..8448))
        # [12288..20480): sV[32, 128] BF16 (0..16 canvas, 17..31 tail t=1..15)
        # [20480..24832): sCtx[17, 128] BF16 (linear, 4352 B)
        # [24832..25088): sQ0[128] BF16 (row 0, linear)
        # [25088..25344): sKt0[128] BF16 (tail t=0, linear)
        # [25344..25600): sVt0[128] BF16 (tail t=0, linear)
        # [25600..25664): sTailValid[16] FP32 (t=0..15)
        # [25664..25792): sCtxLse[17] FP32 (padded to 128 B)
        # [25792..25920): sS0[17] FP32 (row 0 scores: 0=canvas 0, 1..16=tail t=0..15)
        sQ_base = smem_base
        sK_base = smem_base + Int32(4096)
        sV_base = smem_base + Int32(12288)
        sOut_base = smem_base + Int32(4096)
        sOut0_base = smem_base + Int32(8192)
        sCtx_base = smem_base + Int32(20480)
        sQ0_base = smem_base + Int32(24832)
        sKt0_base = smem_base + Int32(25088)
        sVt0_base = smem_base + Int32(25344)
        sTailValid_base = smem_base + Int32(25600)
        sCtxLse_base = smem_base + Int32(25664)
        sS0_base = smem_base + Int32(25792)

        col_off_b = Int64(lane16 * Int32(16))
        neg_inf = Float32(float("-inf"))
        cstart = _ld_idx_i32_or_i64(cstart_ptr, b, cstart_bytes)
        ctx_len = _ld_idx_i32_or_i64(ctx_len_ptr, b, ctx_len_bytes)
        seg_row0 = b * Int32(_TF_DRAFT_ROWS)

        for it in cutlass.range_constexpr(2):
            idx = tid + Int32(it * 128)
            qr = idx >> Int32(4)
            qch = idx & Int32(15)
            sw_q = _swizzle_ch(qr, qch)
            cp_async_16(
                sQ_base + qr * Int32(256) + sw_q * Int32(16),
                q_ptr
                + (Int64(seg_row0 + Int32(1) + qr) * stride_qt + Int64(h) * stride_qh)
                * Int64(2)
                + Int64(qch * Int32(16)),
            )
            cp_async_16(
                sK_base + qr * Int32(256) + sw_q * Int32(16),
                k_ptr
                + (Int64(seg_row0 + qr) * stride_kt + Int64(kv_h) * stride_kh)
                * Int64(2)
                + Int64(qch * Int32(16)),
            )
            cp_async_16(
                sV_base + qr * Int32(256) + sw_q * Int32(16),
                v_ptr
                + (Int64(seg_row0 + qr) * stride_vt + Int64(kv_h) * stride_vh)
                * Int64(2)
                + Int64(qch * Int32(16)),
            )
            # Strict KV-tail: t = qr (0..15) -> pos = ctx_len - 16 + t.
            pos = ctx_len - Int32(16) + qr
            valid_t = pos >= Int32(0)
            if qch == Int32(0):
                tv_f = Float32(0.0)
                if valid_t:
                    tv_f = Float32(1.0)
                st_shared_f32(sTailValid_base + qr * Int32(4), tv_f)
            if qr == Int32(0):
                cp_async_16(
                    sQ0_base + qch * Int32(16),
                    q_ptr
                    + (Int64(seg_row0) * stride_qt + Int64(h) * stride_qh) * Int64(2)
                    + Int64(qch * Int32(16)),
                )
                sw16 = _swizzle_ch(Int32(16), qch)
                cp_async_16(
                    sK_base + Int32(16 * 256) + sw16 * Int32(16),
                    k_ptr
                    + (
                        Int64(seg_row0 + Int32(16)) * stride_kt
                        + Int64(kv_h) * stride_kh
                    )
                    * Int64(2)
                    + Int64(qch * Int32(16)),
                )
                cp_async_16(
                    sV_base + Int32(16 * 256) + sw16 * Int32(16),
                    v_ptr
                    + (
                        Int64(seg_row0 + Int32(16)) * stride_vt
                        + Int64(kv_h) * stride_vh
                    )
                    * Int64(2)
                    + Int64(qch * Int32(16)),
                )
                if valid_t:
                    page = pos >> Int32(self.block_shift)
                    slot = pos & Int32(self.block_mask)
                    blk = ld_global_nc_i32(
                        bt_ptr + (Int64(b) * stride_bt_r + Int64(page)) * Int64(4)
                    )
                    kv_off = (
                        Int64(blk) * stride_kc_b
                        + Int64(slot) * stride_kc_s
                        + Int64(kv_h) * stride_kc_h
                    ) * Int64(2) + Int64(qch * Int32(16))
                    cp_async_16(sKt0_base + qch * Int32(16), kc_ptr + kv_off)
                    cp_async_16(sVt0_base + qch * Int32(16), vc_ptr + kv_off)
                else:
                    z = Uint32(0)
                    st_shared_u32x4(sKt0_base + qch * Int32(16), z, z, z, z)
                    st_shared_u32x4(sVt0_base + qch * Int32(16), z, z, z, z)
            else:
                kr_t = Int32(16) + qr
                sw_t = _swizzle_ch(kr_t, qch)
                off_t = kr_t * Int32(256) + sw_t * Int32(16)
                if valid_t:
                    page = pos >> Int32(self.block_shift)
                    slot = pos & Int32(self.block_mask)
                    blk = ld_global_nc_i32(
                        bt_ptr + (Int64(b) * stride_bt_r + Int64(page)) * Int64(4)
                    )
                    kv_off = (
                        Int64(blk) * stride_kc_b
                        + Int64(slot) * stride_kc_s
                        + Int64(kv_h) * stride_kc_h
                    ) * Int64(2) + Int64(qch * Int32(16))
                    cp_async_16(sK_base + off_t, kc_ptr + kv_off)
                    cp_async_16(sV_base + off_t, vc_ptr + kv_off)
                else:
                    z = Uint32(0)
                    st_shared_u32x4(sK_base + off_t, z, z, z, z)
                    st_shared_u32x4(sV_base + off_t, z, z, z, z)
        cp_async_commit()

        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()

        if tid < Int32(_TF_DRAFT_ROWS):
            lv = ld_global_f32(
                lse_ptr
                + (Int64(h) * stride_lse_h + Int64(cstart + tid) * stride_lse_q)
                * Int64(4)
            )
            st_shared_f32(sCtxLse_base + tid * Int32(4), lv)
        for it in cutlass.range_constexpr(2):
            cr = sub_r + Int32(it * 8)
            cp_async_16(
                sCtx_base + cr * Int32(256) + lane16 * Int32(16),
                ctx_ptr
                + (Int64(cstart + cr) * stride_ct + Int64(h) * stride_ch) * Int64(2)
                + col_off_b,
            )
        if sub_r == Int32(0):
            cp_async_16(
                sCtx_base + Int32(16 * 256) + lane16 * Int32(16),
                ctx_ptr
                + (Int64(cstart + Int32(16)) * stride_ct + Int64(h) * stride_ch)
                * Int64(2)
                + col_off_b,
            )
        cp_async_commit()
        cp_async_wait_1()
        cute.arch.sync_threads()

        # Row 0 (CAUSAL_LEAD) QK dot products across 4 warps: canvas 0 + tail t=0..15
        d4 = lane * Int32(4)
        qf0, qf1 = unpack_bf16x2(ld_shared_u32(sQ0_base + d4 * Int32(2)))
        qf2, qf3 = unpack_bf16x2(ld_shared_u32(sQ0_base + d4 * Int32(2) + Int32(4)))
        ch_d = lane >> Int32(1)
        in_ch = (lane & Int32(1)) * Int32(8)

        if w_sub == Int32(0):
            sw0 = _swizzle_ch(Int32(0), ch_d)
            k0_addr = sK_base + sw0 * Int32(16) + in_ch
            kf0, kf1 = unpack_bf16x2(ld_shared_u32(k0_addr))
            kf2, kf3 = unpack_bf16x2(ld_shared_u32(k0_addr + Int32(4)))
            dot = qf0 * kf0 + qf1 * kf1 + qf2 * kf2 + qf3 * kf3
            dot = dot + shfl_bfly_f32(dot, 16)
            dot = dot + shfl_bfly_f32(dot, 8)
            dot = dot + shfl_bfly_f32(dot, 4)
            dot = dot + shfl_bfly_f32(dot, 2)
            dot = dot + shfl_bfly_f32(dot, 1)
            if lane == Int32(0):
                st_shared_f32(sS0_base, dot * scale_log2e)

        for k_it in cutlass.range_constexpr(4):
            t_idx = w_sub + Int32(k_it * 4)
            tv = ld_shared_f32(sTailValid_base + t_idx * Int32(4))
            if tv == Float32(0.0):
                if lane == Int32(0):
                    st_shared_f32(sS0_base + (Int32(1) + t_idx) * Int32(4), neg_inf)
            else:
                kf0 = Float32(0.0)
                kf1 = Float32(0.0)
                kf2 = Float32(0.0)
                kf3 = Float32(0.0)
                if t_idx == Int32(0):
                    kf0, kf1 = unpack_bf16x2(ld_shared_u32(sKt0_base + d4 * Int32(2)))
                    kf2, kf3 = unpack_bf16x2(
                        ld_shared_u32(sKt0_base + d4 * Int32(2) + Int32(4))
                    )
                else:
                    kr_t = Int32(16) + t_idx
                    sw_t = _swizzle_ch(kr_t, ch_d)
                    kt_addr = sK_base + kr_t * Int32(256) + sw_t * Int32(16) + in_ch
                    kf0, kf1 = unpack_bf16x2(ld_shared_u32(kt_addr))
                    kf2, kf3 = unpack_bf16x2(ld_shared_u32(kt_addr + Int32(4)))
                dot = qf0 * kf0 + qf1 * kf1 + qf2 * kf2 + qf3 * kf3
                dot = dot + shfl_bfly_f32(dot, 16)
                dot = dot + shfl_bfly_f32(dot, 8)
                dot = dot + shfl_bfly_f32(dot, 4)
                dot = dot + shfl_bfly_f32(dot, 2)
                dot = dot + shfl_bfly_f32(dot, 1)
                if lane == Int32(0):
                    st_shared_f32(
                        sS0_base + (Int32(1) + t_idx) * Int32(4), dot * scale_log2e
                    )

        # Rows 1..16 QK MMA against sK[0..31] (0..16 canvas, 17..31 tail t=1..15)
        s_acc = [Float32(0.0) for _ in range(16)]
        ldm_q_row = lane & Int32(15)
        ldm_q_sub = (lane >> Int32(4)) & Int32(1)
        ldm_k_row = lane & Int32(7)
        ldm_k_sub = (lane >> Int32(3)) & Int32(1)

        for k_step in cutlass.range_constexpr(8):
            ch_q = Int32(k_step * 2) + ldm_q_sub
            sw_q = _swizzle_ch(ldm_q_row, ch_q)
            qa0, qa1, qa2, qa3 = ldmatrix_x4(
                sQ_base + ldm_q_row * Int32(256) + sw_q * Int32(16)
            )
            ch_k = Int32(k_step * 2) + ldm_k_sub
            for nt in cutlass.range_constexpr(4):
                kr = Int32(nt * 8) + ldm_k_row
                sw_k = _swizzle_ch(kr, ch_k)
                kb0, kb1 = ldmatrix_x2(sK_base + kr * Int32(256) + sw_k * Int32(16))
                i0 = nt * 4
                (
                    s_acc[i0],
                    s_acc[i0 + 1],
                    s_acc[i0 + 2],
                    s_acc[i0 + 3],
                ) = mma_m16n8k16_bf16(
                    qa0,
                    qa1,
                    qa2,
                    qa3,
                    kb0,
                    kb1,
                    s_acc[i0],
                    s_acc[i0 + 1],
                    s_acc[i0 + 2],
                    s_acc[i0 + 3],
                )

        r0 = lane >> Int32(2)
        r1 = r0 + Int32(8)
        tg = lane & Int32(3)
        s_r0 = []
        s_r1 = []
        for nt in cutlass.range_constexpr(4):
            i0 = nt * 4
            v0 = s_acc[i0] * scale_log2e
            v1 = s_acc[i0 + 1] * scale_log2e
            v2 = s_acc[i0 + 2] * scale_log2e
            v3 = s_acc[i0 + 3] * scale_log2e
            if const_expr(nt == 2):
                # col 16 is canvas 16 (always visible); cols 17..23 are tail t=1..7
                tc0 = tg * Int32(2)
                tc1 = tc0 + Int32(1)
                if tc0 > Int32(0):
                    tv0 = ld_shared_f32(sTailValid_base + tc0 * Int32(4))
                    if tv0 == Float32(0.0) or tc0 <= r0:
                        v0 = neg_inf
                    if tv0 == Float32(0.0) or tc0 <= r1:
                        v2 = neg_inf
                tv1 = ld_shared_f32(sTailValid_base + tc1 * Int32(4))
                if tv1 == Float32(0.0) or tc1 <= r0:
                    v1 = neg_inf
                if tv1 == Float32(0.0) or tc1 <= r1:
                    v3 = neg_inf
            elif const_expr(nt == 3):
                # cols 24..31 are tail t=8..15
                tc0 = Int32(8) + tg * Int32(2)
                tc1 = tc0 + Int32(1)
                tv0 = ld_shared_f32(sTailValid_base + tc0 * Int32(4))
                tv1 = ld_shared_f32(sTailValid_base + tc1 * Int32(4))
                if tv0 == Float32(0.0) or tc0 <= r0:
                    v0 = neg_inf
                if tv0 == Float32(0.0) or tc0 <= r1:
                    v2 = neg_inf
                if tv1 == Float32(0.0) or tc1 <= r0:
                    v1 = neg_inf
                if tv1 == Float32(0.0) or tc1 <= r1:
                    v3 = neg_inf
            s_r0.append(v0)
            s_r0.append(v1)
            s_r1.append(v2)
            s_r1.append(v3)

        m0 = s_r0[0]
        m1 = s_r1[0]
        for j in cutlass.range_constexpr(1, 8):
            m0 = max_f32(m0, s_r0[j])
            m1 = max_f32(m1, s_r1[j])
        m0 = max_f32(m0, shfl_bfly_f32(m0, 1))
        m0 = max_f32(m0, shfl_bfly_f32(m0, 2))
        m1 = max_f32(m1, shfl_bfly_f32(m1, 1))
        m1 = max_f32(m1, shfl_bfly_f32(m1, 2))

        p_r0 = []
        p_r1 = []
        sum0 = Float32(0.0)
        sum1 = Float32(0.0)
        for j in cutlass.range_constexpr(8):
            e0 = exp2_f32(s_r0[j] - m0)
            e1 = exp2_f32(s_r1[j] - m1)
            p_r0.append(e0)
            p_r1.append(e1)
            sum0 = sum0 + e0
            sum1 = sum1 + e1
        sum0 = sum0 + shfl_bfly_f32(sum0, 1)
        sum0 = sum0 + shfl_bfly_f32(sum0, 2)
        sum1 = sum1 + shfl_bfly_f32(sum1, 1)
        sum1 = sum1 + shfl_bfly_f32(sum1, 2)

        pa0_0 = pack_bf16x2(p_r0[0], p_r0[1])
        pa0_1 = pack_bf16x2(p_r1[0], p_r1[1])
        pa0_2 = pack_bf16x2(p_r0[2], p_r0[3])
        pa0_3 = pack_bf16x2(p_r1[2], p_r1[3])
        pa1_0 = pack_bf16x2(p_r0[4], p_r0[5])
        pa1_1 = pack_bf16x2(p_r1[4], p_r1[5])
        pa1_2 = pack_bf16x2(p_r0[6], p_r0[7])
        pa1_3 = pack_bf16x2(p_r1[6], p_r1[7])

        o_acc = [Float32(0.0) for _ in range(16)]
        ldm_v_r = lane & Int32(15)
        ldm_v_half = (lane >> Int32(4)) & Int32(1)
        ch_base = w_sub * Int32(4)

        for nt_pair in cutlass.range_constexpr(2):
            v_ch = ch_base + Int32(nt_pair * 2) + ldm_v_half
            sw_v0 = _swizzle_ch(ldm_v_r, v_ch)
            vb0, vb1, vb2, vb3 = ldmatrix_x4_trans(
                sV_base + ldm_v_r * Int32(256) + sw_v0 * Int32(16)
            )
            i0 = nt_pair * 8
            (
                o_acc[i0],
                o_acc[i0 + 1],
                o_acc[i0 + 2],
                o_acc[i0 + 3],
            ) = mma_m16n8k16_bf16(
                pa0_0,
                pa0_1,
                pa0_2,
                pa0_3,
                vb0,
                vb1,
                o_acc[i0],
                o_acc[i0 + 1],
                o_acc[i0 + 2],
                o_acc[i0 + 3],
            )
            (
                o_acc[i0 + 4],
                o_acc[i0 + 5],
                o_acc[i0 + 6],
                o_acc[i0 + 7],
            ) = mma_m16n8k16_bf16(
                pa0_0,
                pa0_1,
                pa0_2,
                pa0_3,
                vb2,
                vb3,
                o_acc[i0 + 4],
                o_acc[i0 + 5],
                o_acc[i0 + 6],
                o_acc[i0 + 7],
            )

            vr1 = ldm_v_r + Int32(16)
            sw_v1 = _swizzle_ch(vr1, v_ch)
            vb0, vb1, vb2, vb3 = ldmatrix_x4_trans(
                sV_base + vr1 * Int32(256) + sw_v1 * Int32(16)
            )
            (
                o_acc[i0],
                o_acc[i0 + 1],
                o_acc[i0 + 2],
                o_acc[i0 + 3],
            ) = mma_m16n8k16_bf16(
                pa1_0,
                pa1_1,
                pa1_2,
                pa1_3,
                vb0,
                vb1,
                o_acc[i0],
                o_acc[i0 + 1],
                o_acc[i0 + 2],
                o_acc[i0 + 3],
            )
            (
                o_acc[i0 + 4],
                o_acc[i0 + 5],
                o_acc[i0 + 6],
                o_acc[i0 + 7],
            ) = mma_m16n8k16_bf16(
                pa1_0,
                pa1_1,
                pa1_2,
                pa1_3,
                vb2,
                vb3,
                o_acc[i0 + 4],
                o_acc[i0 + 5],
                o_acc[i0 + 6],
                o_acc[i0 + 7],
            )

        cp_async_wait_0()
        cute.arch.sync_threads()

        # Direct register merge for rows 1..16 -> sOut (reusing sK_base)
        olse0 = m0 + log2_f32(sum0)
        clse0 = ld_shared_f32(sCtxLse_base + (Int32(1) + r0) * Int32(4))
        ok0 = (ctx_len + r0 >= Int32(16)) and (clse0 > neg_inf)
        ml0 = olse0
        if ok0:
            ml0 = max_f32(olse0, clse0)
        wo_u0 = exp2_f32(m0 - ml0)
        wo_n0 = exp2_f32(olse0 - ml0)
        wc0 = Float32(0.0)
        if ok0:
            wc0 = exp2_f32(clse0 - ml0)
        inv_d0 = rcp_f32(wo_n0 + wc0)
        so0 = wo_u0 * inv_d0
        sc0 = wc0 * inv_d0

        olse1 = m1 + log2_f32(sum1)
        clse1 = ld_shared_f32(sCtxLse_base + (Int32(1) + r1) * Int32(4))
        ok1 = (ctx_len + r1 >= Int32(16)) and (clse1 > neg_inf)
        ml1 = olse1
        if ok1:
            ml1 = max_f32(olse1, clse1)
        wo_u1 = exp2_f32(m1 - ml1)
        wo_n1 = exp2_f32(olse1 - ml1)
        wc1 = Float32(0.0)
        if ok1:
            wc1 = exp2_f32(clse1 - ml1)
        inv_d1 = rcp_f32(wo_n1 + wc1)
        so1 = wo_u1 * inv_d1
        sc1 = wc1 * inv_d1

        col_base = w_sub * Int32(32)
        for nt in cutlass.range_constexpr(4):
            col = col_base + Int32(nt * 8) + tg * Int32(2)
            i0 = nt * 4
            a0, a1 = mul2_f32(o_acc[i0], o_acc[i0 + 1], so0, so0)
            if ok0:
                f0, f1 = unpack_bf16x2(
                    ld_shared_u32(
                        sCtx_base + (Int32(1) + r0) * Int32(256) + col * Int32(2)
                    )
                )
                a0, a1 = fma2_f32(f0, f1, sc0, sc0, a0, a1)
            st_shared_u32(
                sOut_base + r0 * Int32(256) + col * Int32(2),
                pack_bf16x2(a0, a1),
            )

            b0, b1 = mul2_f32(o_acc[i0 + 2], o_acc[i0 + 3], so1, so1)
            if ok1:
                g0, g1 = unpack_bf16x2(
                    ld_shared_u32(
                        sCtx_base + (Int32(1) + r1) * Int32(256) + col * Int32(2)
                    )
                )
                b0, b1 = fma2_f32(g0, g1, sc1, sc1, b0, b1)
            st_shared_u32(
                sOut_base + r1 * Int32(256) + col * Int32(2),
                pack_bf16x2(b0, b1),
            )

        # Row 0 softmax + PV + merge (threads 0..63 compute 2 cols each -> sOut0)
        if tid < Int32(64):
            s0_vals = [
                ld_shared_f32(sS0_base + Int32(k * 4)) for k in range(_TF_DRAFT_ROWS)
            ]
            m_r0 = s0_vals[0]
            for k in cutlass.range_constexpr(1, _TF_DRAFT_ROWS):
                m_r0 = max_f32(m_r0, s0_vals[k])
            p0_vals = []
            sum_r0 = Float32(0.0)
            for k in cutlass.range_constexpr(_TF_DRAFT_ROWS):
                ek = exp2_f32(s0_vals[k] - m_r0)
                p0_vals.append(ek)
                sum_r0 = sum_r0 + ek
            col2 = tid * Int32(2)
            ch_v = tid >> Int32(2)
            in_v = (tid & Int32(3)) * Int32(4)
            sw0_v = _swizzle_ch(Int32(0), ch_v)
            vf0, vf1 = unpack_bf16x2(ld_shared_u32(sV_base + sw0_v * Int32(16) + in_v))
            acc0, acc1 = mul2_f32(vf0, vf1, p0_vals[0], p0_vals[0])
            if p0_vals[1] > Float32(0.0):
                vt0, vt1 = unpack_bf16x2(ld_shared_u32(sVt0_base + col2 * Int32(2)))
                acc0, acc1 = fma2_f32(vt0, vt1, p0_vals[1], p0_vals[1], acc0, acc1)
            for k in cutlass.range_constexpr(2, _TF_DRAFT_ROWS):
                if p0_vals[k] > Float32(0.0):
                    vr_t = Int32(15 + k)
                    sw_vt = _swizzle_ch(vr_t, ch_v)
                    vt0, vt1 = unpack_bf16x2(
                        ld_shared_u32(
                            sV_base + vr_t * Int32(256) + sw_vt * Int32(16) + in_v
                        )
                    )
                    acc0, acc1 = fma2_f32(vt0, vt1, p0_vals[k], p0_vals[k], acc0, acc1)

            olse_r0 = m_r0 + log2_f32(sum_r0)
            clse_r0 = ld_shared_f32(sCtxLse_base)
            ok_r0 = (ctx_len >= Int32(_TF_DRAFT_ROWS)) and (clse_r0 > neg_inf)
            ml_r0 = olse_r0
            if ok_r0:
                ml_r0 = max_f32(olse_r0, clse_r0)
            wo_u_r0 = exp2_f32(m_r0 - ml_r0)
            wo_n_r0 = exp2_f32(olse_r0 - ml_r0)
            wc_r0 = Float32(0.0)
            if ok_r0:
                wc_r0 = exp2_f32(clse_r0 - ml_r0)
            inv_d_r0 = rcp_f32(wo_n_r0 + wc_r0)
            so_r0 = wo_u_r0 * inv_d_r0
            acc0, acc1 = mul2_f32(acc0, acc1, so_r0, so_r0)
            if ok_r0:
                sc_r0 = wc_r0 * inv_d_r0
                c0, c1 = unpack_bf16x2(ld_shared_u32(sCtx_base + col2 * Int32(2)))
                acc0, acc1 = fma2_f32(c0, c1, sc_r0, sc_r0, acc0, acc1)
            st_shared_u32(sOut0_base + col2 * Int32(2), pack_bf16x2(acc0, acc1))

        cute.arch.sync_threads()

        for it in cutlass.range_constexpr(2):
            rk = sub_r + Int32(it * 8)
            p0, p1, p2, p3 = ld_shared_u32x4(
                sOut_base + rk * Int32(256) + lane16 * Int32(16)
            )
            st_global_u32x4(
                out_ptr
                + (Int64(seg_row0 + Int32(1) + rk) * stride_ot + Int64(h) * stride_oh)
                * Int64(2)
                + col_off_b,
                p0,
                p1,
                p2,
                p3,
            )
        if sub_r == Int32(0):
            p0, p1, p2, p3 = ld_shared_u32x4(sOut0_base + lane16 * Int32(16))
            st_global_u32x4(
                out_ptr
                + (Int64(seg_row0) * stride_ot + Int64(h) * stride_oh) * Int64(2)
                + col_off_b,
                p0,
                p1,
                p2,
                p3,
            )


_COMPILED_CACHE: dict[tuple, object] = {}


def _get_trtllm_canvas_sf_fn(block_size: int):
    key = ("trtllm_canvas_sf", block_size)
    cached = _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached
    k = CuteDslTrtllmCanvasSFKernel(block_size=block_size)
    compiled = cute.compile(
        k,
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
        Int64(0),
        Int64(0),
        Int64(0),
        Float32(0.0),
        Int32(8),
        Int32(8),
        Int32(1),
        Int32(1),
        Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi",
    )
    _COMPILED_CACHE[key] = compiled
    return compiled


def _get_trtllm_canvas_tf_fn(block_size: int):
    key = ("trtllm_canvas_tf", block_size)
    cached = _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached
    k = CuteDslTrtllmCanvasTFKernel(block_size=block_size)
    compiled = cute.compile(
        k,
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
        Float32(0.0),
        Int32(4),
        Int32(4),
        Int32(1),
        Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi",
    )
    _COMPILED_CACHE[key] = compiled
    return compiled


def warm_trtllm_canvas_kernels(block_size: int = 64) -> None:
    """Compile TVM-FFI trtllm-gen PDL canvas kernels ahead of CUDA graph capture."""
    if block_size > 0 and (block_size & (block_size - 1)) == 0:
        _get_trtllm_canvas_sf_fn(block_size=block_size)
        _get_trtllm_canvas_tf_fn(block_size=block_size)


def launch_trtllm_canvas_sf(
    q: torch.Tensor,
    ck: torch.Tensor,
    cv: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    anchors: torch.Tensor,
    cstart: torch.Tensor,
    sstart: torch.Tensor,
    context: torch.Tensor,
    context_lse: torch.Tensor,
    out_canvas: torch.Tensor,
    out_sched: torch.Tensor,
    *,
    scale: float,
    queries_packed: bool = True,
    num_reqs: int | None = None,
) -> None:
    """Single-stream PDL SF canvas self-attn + KV-tail + trtllm-gen context merge."""
    block_size = int(k_cache.shape[1])
    fn = _get_trtllm_canvas_sf_fn(block_size=block_size)
    batch_size = (
        int(out_canvas.shape[0]) // _SF_CANVAS_ROWS if num_reqs is None else num_reqs
    )
    num_q_heads = int(out_canvas.shape[1])
    fn(
        Int64(q.data_ptr()),
        Int64(ck.data_ptr()),
        Int64(cv.data_ptr()),
        Int64(k_cache.data_ptr()),
        Int64(v_cache.data_ptr()),
        Int64(block_table.data_ptr()),
        Int64(anchors.data_ptr()),
        Int64(cstart.data_ptr()),
        Int64(sstart.data_ptr()),
        Int64(context.data_ptr()),
        Int64(context_lse.data_ptr()),
        Int64(out_canvas.data_ptr()),
        Int64(out_sched.data_ptr()),
        Int64(q.stride(0)),
        Int64(q.stride(1)),
        Int64(ck.stride(0)),
        Int64(ck.stride(1)),
        Int64(cv.stride(0)),
        Int64(cv.stride(1)),
        Int64(k_cache.stride(0)),
        Int64(k_cache.stride(1)),
        Int64(k_cache.stride(2)),
        Int64(block_table.stride(0)),
        Int64(context.stride(0)),
        Int64(context.stride(1)),
        Int64(context_lse.stride(0)),
        Int64(context_lse.stride(1)),
        Int64(out_canvas.stride(0)),
        Int64(out_canvas.stride(1)),
        Int64(out_sched.stride(0)),
        Int64(out_sched.stride(1)),
        Float32(scale * _LOG2E),
        Int32(cstart.element_size()),
        Int32(anchors.element_size()),
        Int32(1 if queries_packed else 0),
        Int32(batch_size),
        Int32(num_q_heads),
        cuda_drv.CUstream(torch.cuda.current_stream(out_canvas.device).cuda_stream),
    )


def launch_trtllm_canvas_tf(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    cstart: torch.Tensor,
    context: torch.Tensor,
    context_lse: torch.Tensor,
    out: torch.Tensor,
    *,
    scale: float,
    num_reqs: int | None = None,
) -> None:
    """Single-stream PDL TF draft canvas self-attn + strict KV-tail + merge."""
    block_size = int(k_cache.shape[1])
    fn = _get_trtllm_canvas_tf_fn(block_size=block_size)
    batch_size = int(out.shape[0]) // _TF_DRAFT_ROWS if num_reqs is None else num_reqs
    num_q_heads = int(out.shape[1])
    fn(
        Int64(q.data_ptr()),
        Int64(k.data_ptr()),
        Int64(v.data_ptr()),
        Int64(k_cache.data_ptr()),
        Int64(v_cache.data_ptr()),
        Int64(block_table.data_ptr()),
        Int64(context_lens.data_ptr()),
        Int64(cstart.data_ptr()),
        Int64(context.data_ptr()),
        Int64(context_lse.data_ptr()),
        Int64(out.data_ptr()),
        Int64(q.stride(0)),
        Int64(q.stride(1)),
        Int64(k.stride(0)),
        Int64(k.stride(1)),
        Int64(v.stride(0)),
        Int64(v.stride(1)),
        Int64(k_cache.stride(0)),
        Int64(k_cache.stride(1)),
        Int64(k_cache.stride(2)),
        Int64(block_table.stride(0)),
        Int64(context.stride(0)),
        Int64(context.stride(1)),
        Int64(context_lse.stride(0)),
        Int64(context_lse.stride(1)),
        Int64(out.stride(0)),
        Int64(out.stride(1)),
        Float32(scale * _LOG2E),
        Int32(cstart.element_size()),
        Int32(context_lens.element_size()),
        Int32(batch_size),
        Int32(num_q_heads),
        cuda_drv.CUstream(torch.cuda.current_stream(out.device).cuda_stream),
    )
