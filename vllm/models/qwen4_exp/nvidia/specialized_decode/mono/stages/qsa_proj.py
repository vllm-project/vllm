# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90 CuTe-DSL QSA `qkv_proj` (+ fused indexer Q/K) projection stage.

Runs immediately after `trail_mix` (`attn_hc.combine_and_mix`) inside the same
persistent launch while `blk_in` is L2-resident, eliminating standalone QSA
`qkv_proj` / `index_qk_proj` GEMMs and FP8 dynamic activation quantization
launches across all 10 QSA layers (and MTP draft layers).

Supports BF16 (`fp8_mode == 0`), per-tensor FP8 (`fp8_mode == 1`), and
block-128x128 FP8 (`fp8_mode == 2`) strictly in-place for `TP=1, 2, 4, 8`.
"""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32

from ..config import HIDDEN
from ..sync import (
    dot8_bf16,
    dot16_bf16_fp8,
    f32_to_bf16_u32,
    fp8x4_to_bf16x4,
    ld_global_f32,
    ld_global_v2_nc,
    ld_global_v4,
    ld_global_v4_nc,
    mma_m16n8k16_bf16,
    st_global_u16,
    warp_reduce_sum_f32,
)

_ZERO_I64 = Int64(0)


@cute.jit
def stage_qsa_qkv_proj(
    x_addr: Int64,
    w_qkv_addr: Int64,
    qkv_out_addr: Int64,
    smem_f32: cute.Tensor,
    bidx: Int32,
    tidx: Int32,
    num_tokens: cutlass.Constexpr[int],
    num_blocks: cutlass.Constexpr[int],
    qkv_out_dim: cutlass.Constexpr[int],
    s_qkv_addr: Int64 = _ZERO_I64,
    fp8_mode: cutlass.Constexpr[int] = 0,
) -> None:
    """Compute `qkv_out [M, qkv_out_dim]` = `x [M, 2048] @ W_qkv.T` (BF16/FP8).

    `qkv_out_dim` is a multiple of 128 across all Qwen4-35B-A3B TP sizes
    (9856, 5248, 3200, 2176 for TP=1, 2, 4, 8 with fused indexer Q/K).
    """
    row_stride: cutlass.Constexpr[int] = HIDDEN * 2  # 4096 bytes (BF16)
    w_row_stride: cutlass.Constexpr[int] = HIDDEN if fp8_mode != 0 else HIDDEN * 2

    if cutlass.const_expr(num_tokens == 1):
        # 1 warp = 2 rows simultaneously across K=2048 (2x MLP, 1x x-load/pair,
        # ZERO SMEM, ZERO sync_threads()!).
        warp_id = tidx >> Int32(5)
        lane_id = tidx & Int32(31)
        k_lane_w = Int64(lane_id) * Int64(16)
        k_lane_x = Int64(lane_id) * Int64(32)
        k_blk_lane = lane_id >> Int32(3)

        row = (warp_id * Int32(num_blocks) + bidx) * Int32(2)
        while row < Int32(qkv_out_dim):
            w0_row = w_qkv_addr + Int64(row) * Int64(w_row_stride) + k_lane_w
            w1_row = w0_row + Int64(w_row_stride)
            acc0 = Float32(0.0)
            acc1 = Float32(0.0)
            if cutlass.const_expr(fp8_mode == 0):
                for kc in cutlass.range_constexpr(8):
                    ko = Int64(kc * 512)
                    x0, x1, x2, x3 = ld_global_v4(x_addr + ko + k_lane_w)
                    wa0, wa1, wa2, wa3 = ld_global_v4_nc(w0_row + ko)
                    wb0, wb1, wb2, wb3 = ld_global_v4_nc(w1_row + ko)
                    acc0 = dot8_bf16(x0, x1, x2, x3, wa0, wa1, wa2, wa3, acc0)
                    acc1 = dot8_bf16(x0, x1, x2, x3, wb0, wb1, wb2, wb3, acc1)
            elif cutlass.const_expr(fp8_mode == 1):
                sc = ld_global_f32(s_qkv_addr)
                for kc in cutlass.range_constexpr(4):
                    kw = Int64(kc * 512)
                    kx = Int64(kc * 1024) + k_lane_x
                    xa0, xa1, xa2, xa3 = ld_global_v4(x_addr + kx)
                    xb0, xb1, xb2, xb3 = ld_global_v4(x_addr + kx + Int64(16))
                    wa0, wa1, wa2, wa3 = ld_global_v4_nc(w0_row + kw)
                    wb0, wb1, wb2, wb3 = ld_global_v4_nc(w1_row + kw)
                    acc0 = dot16_bf16_fp8(
                        xa0,
                        xa1,
                        xa2,
                        xa3,
                        xb0,
                        xb1,
                        xb2,
                        xb3,
                        wa0,
                        wa1,
                        wa2,
                        wa3,
                        acc0,
                    )
                    acc1 = dot16_bf16_fp8(
                        xa0,
                        xa1,
                        xa2,
                        xa3,
                        xb0,
                        xb1,
                        xb2,
                        xb3,
                        wb0,
                        wb1,
                        wb2,
                        wb3,
                        acc1,
                    )
                acc0 = acc0 * sc
                acc1 = acc1 * sc
            else:
                n_blk = row >> Int32(7)
                for kc in cutlass.range_constexpr(4):
                    kw = Int64(kc * 512)
                    kx = Int64(kc * 1024) + k_lane_x
                    k_blk = Int32(kc * 4) + k_blk_lane
                    sc = ld_global_f32(
                        s_qkv_addr + Int64(n_blk * Int32(16) + k_blk) * Int64(4)
                    )
                    xa0, xa1, xa2, xa3 = ld_global_v4(x_addr + kx)
                    xb0, xb1, xb2, xb3 = ld_global_v4(x_addr + kx + Int64(16))
                    wa0, wa1, wa2, wa3 = ld_global_v4_nc(w0_row + kw)
                    wb0, wb1, wb2, wb3 = ld_global_v4_nc(w1_row + kw)
                    acc0 = (
                        acc0
                        + dot16_bf16_fp8(
                            xa0,
                            xa1,
                            xa2,
                            xa3,
                            xb0,
                            xb1,
                            xb2,
                            xb3,
                            wa0,
                            wa1,
                            wa2,
                            wa3,
                            Float32(0.0),
                        )
                        * sc
                    )
                    acc1 = (
                        acc1
                        + dot16_bf16_fp8(
                            xa0,
                            xa1,
                            xa2,
                            xa3,
                            xb0,
                            xb1,
                            xb2,
                            xb3,
                            wb0,
                            wb1,
                            wb2,
                            wb3,
                            Float32(0.0),
                        )
                        * sc
                    )
            tot0 = warp_reduce_sum_f32(acc0)
            tot1 = warp_reduce_sum_f32(acc1)
            if lane_id == Int32(0):
                st_global_u16(
                    qkv_out_addr + Int64(row) * Int64(2), f32_to_bf16_u32(tot0)
                )
                st_global_u16(
                    qkv_out_addr + Int64(row + Int32(1)) * Int64(2),
                    f32_to_bf16_u32(tot1),
                )
            row = row + Int32(num_blocks * 32)
    else:
        warp_id = tidx >> Int32(5)  # 0..15 (Split-K = 16 -> K=128/warp)
        lane_id = tidx & Int32(31)
        grp = lane_id >> Int32(2)  # 0..7
        tid = lane_id & Int32(3)  # 0..3

        k_base = warp_id * Int32(128) + tid * Int32(8)
        xb_base = x_addr + Int64(grp) * Int64(row_stride) + Int64(k_base) * Int64(2)
        xb_base1 = (
            x_addr
            + Int64(Int32(8) + grp) * Int64(row_stride)
            + Int64(k_base) * Int64(2)
        )
        has_nt1: cutlass.Constexpr[bool] = num_tokens > 8

        total_tasks: cutlass.Constexpr[int] = qkv_out_dim // 16
        w_elem_bytes: cutlass.Constexpr[int] = 1 if fp8_mode != 0 else 2

        task = bidx
        while task < Int32(total_tasks):
            row_base = task * Int32(16)
            w0_p = (
                w_qkv_addr
                + Int64(row_base + grp) * Int64(w_row_stride)
                + Int64(k_base) * Int64(w_elem_bytes)
            )
            w8_p = w0_p + Int64(8 * w_row_stride)

            c0 = Float32(0.0)
            c1 = Float32(0.0)
            c2 = Float32(0.0)
            c3 = Float32(0.0)
            d0 = Float32(0.0)
            d1 = Float32(0.0)
            d2 = Float32(0.0)
            d3 = Float32(0.0)
            for k_it in cutlass.range_constexpr(2):
                off = Int64(k_it * 128)
                if cutlass.const_expr(fp8_mode == 0):
                    a00, a01, a02, a03 = ld_global_v4_nc(w0_p + off)
                    a10, a11, a12, a13 = ld_global_v4_nc(w0_p + off + Int64(64))
                    b00, b01, b02, b03 = ld_global_v4_nc(w8_p + off)
                    b10, b11, b12, b13 = ld_global_v4_nc(w8_p + off + Int64(64))
                else:
                    off_w = Int64(k_it * 64)
                    u0, u1 = ld_global_v2_nc(w0_p + off_w)
                    a00, a01 = fp8x4_to_bf16x4(u0)
                    a02, a03 = fp8x4_to_bf16x4(u1)
                    u2, u3 = ld_global_v2_nc(w0_p + off_w + Int64(32))
                    a10, a11 = fp8x4_to_bf16x4(u2)
                    a12, a13 = fp8x4_to_bf16x4(u3)
                    v0, v1 = ld_global_v2_nc(w8_p + off_w)
                    b00, b01 = fp8x4_to_bf16x4(v0)
                    b02, b03 = fp8x4_to_bf16x4(v1)
                    v2, v3 = ld_global_v2_nc(w8_p + off_w + Int64(32))
                    b10, b11 = fp8x4_to_bf16x4(v2)
                    b12, b13 = fp8x4_to_bf16x4(v3)

                x00 = Uint32(0)
                x01 = Uint32(0)
                x02 = Uint32(0)
                x03 = Uint32(0)
                if grp < Int32(num_tokens):
                    x00, x01, x02, x03 = ld_global_v4(xb_base + off)
                c0, c1, c2, c3 = mma_m16n8k16_bf16(
                    a00, b00, a01, b01, x00, x01, c0, c1, c2, c3
                )
                c0, c1, c2, c3 = mma_m16n8k16_bf16(
                    a02, b02, a03, b03, x02, x03, c0, c1, c2, c3
                )
                if cutlass.const_expr(has_nt1):
                    y00 = Uint32(0)
                    y01 = Uint32(0)
                    y02 = Uint32(0)
                    y03 = Uint32(0)
                    if Int32(8) + grp < Int32(num_tokens):
                        y00, y01, y02, y03 = ld_global_v4(xb_base1 + off)
                    d0, d1, d2, d3 = mma_m16n8k16_bf16(
                        a00, b00, a01, b01, y00, y01, d0, d1, d2, d3
                    )
                    d0, d1, d2, d3 = mma_m16n8k16_bf16(
                        a02, b02, a03, b03, y02, y03, d0, d1, d2, d3
                    )

                if grp < Int32(num_tokens):
                    x00, x01, x02, x03 = ld_global_v4(xb_base + off + Int64(64))
                c0, c1, c2, c3 = mma_m16n8k16_bf16(
                    a10, b10, a11, b11, x00, x01, c0, c1, c2, c3
                )
                c0, c1, c2, c3 = mma_m16n8k16_bf16(
                    a12, b12, a13, b13, x02, x03, c0, c1, c2, c3
                )
                if cutlass.const_expr(has_nt1):
                    y00 = Uint32(0)
                    y01 = Uint32(0)
                    y02 = Uint32(0)
                    y03 = Uint32(0)
                    if Int32(8) + grp < Int32(num_tokens):
                        y00, y01, y02, y03 = ld_global_v4(xb_base1 + off + Int64(64))
                    d0, d1, d2, d3 = mma_m16n8k16_bf16(
                        a10, b10, a11, b11, y00, y01, d0, d1, d2, d3
                    )
                    d0, d1, d2, d3 = mma_m16n8k16_bf16(
                        a12, b12, a13, b13, y02, y03, d0, d1, d2, d3
                    )

            if cutlass.const_expr(fp8_mode != 0):
                sc = Float32(1.0)
                if cutlass.const_expr(fp8_mode == 1):
                    sc = ld_global_f32(s_qkv_addr)
                else:
                    sc = ld_global_f32(
                        s_qkv_addr
                        + Int64((row_base >> Int32(7)) * Int32(16) + warp_id) * Int64(4)
                    )
                c0 = c0 * sc
                c1 = c1 * sc
                c2 = c2 * sc
                c3 = c3 * sc
                if cutlass.const_expr(has_nt1):
                    d0 = d0 * sc
                    d1 = d1 * sc
                    d2 = d2 * sc
                    d3 = d3 * sc

            sbase = (warp_id * Int32(32) + lane_id) * Int32(4)
            smem_f32[sbase] = c0
            smem_f32[sbase + Int32(1)] = c1
            smem_f32[sbase + Int32(2)] = c2
            smem_f32[sbase + Int32(3)] = c3
            cute.arch.sync_threads()

            if tidx < Int32(128):
                ln = tidx >> Int32(2)
                el = tidx & Int32(3)
                out_t = (ln & Int32(3)) * Int32(2) + (el & Int32(1))
                out_row = row_base + (ln >> Int32(2)) + ((el >> Int32(1)) * Int32(8))
                if out_t < Int32(num_tokens):
                    tot = Float32(0.0)
                    for w in cutlass.range_constexpr(16):
                        tot = (
                            tot + smem_f32[(Int32(w) * Int32(32) + ln) * Int32(4) + el]
                        )
                    st_global_u16(
                        qkv_out_addr
                        + (Int64(out_t) * Int64(qkv_out_dim) + Int64(out_row))
                        * Int64(2),
                        f32_to_bf16_u32(tot),
                    )
            cute.arch.sync_threads()

            if cutlass.const_expr(has_nt1):
                smem_f32[sbase] = d0
                smem_f32[sbase + Int32(1)] = d1
                smem_f32[sbase + Int32(2)] = d2
                smem_f32[sbase + Int32(3)] = d3
                cute.arch.sync_threads()

                if tidx < Int32(128):
                    ln = tidx >> Int32(2)
                    el = tidx & Int32(3)
                    out_t = Int32(8) + (ln & Int32(3)) * Int32(2) + (el & Int32(1))
                    out_row = (
                        row_base + (ln >> Int32(2)) + ((el >> Int32(1)) * Int32(8))
                    )
                    if out_t < Int32(num_tokens):
                        tot = Float32(0.0)
                        for w in cutlass.range_constexpr(16):
                            tot = (
                                tot
                                + smem_f32[(Int32(w) * Int32(32) + ln) * Int32(4) + el]
                            )
                        st_global_u16(
                            qkv_out_addr
                            + (Int64(out_t) * Int64(qkv_out_dim) + Int64(out_row))
                            * Int64(2),
                            f32_to_bf16_u32(tot),
                        )
                cute.arch.sync_threads()
            task = task + Int32(num_blocks)
