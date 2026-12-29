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
        if cutlass.const_expr(fp8_mode == 0):
            sub = tidx >> Int32(8)
            sub_tidx = tidx & Int32(255)
            sub_warp = sub_tidx >> Int32(5)
            lane_id = tidx & Int32(31)
            k_byte = Int64(sub_tidx) * Int64(16)

            x0, x1, x2, x3 = ld_global_v4(x_addr + k_byte)

            total_tasks: cutlass.Constexpr[int] = qkv_out_dim // 8
            task = bidx
            while task < Int32(total_tasks):
                row_base = task * Int32(8) + sub * Int32(4)
                w_base = w_qkv_addr + Int64(row_base) * Int64(row_stride) + k_byte
                w00, w01, w02, w03 = ld_global_v4_nc(w_base)
                w10, w11, w12, w13 = ld_global_v4_nc(w_base + Int64(row_stride))
                w20, w21, w22, w23 = ld_global_v4_nc(w_base + Int64(2 * row_stride))
                w30, w31, w32, w33 = ld_global_v4_nc(w_base + Int64(3 * row_stride))

                d0 = warp_reduce_sum_f32(
                    dot8_bf16(x0, x1, x2, x3, w00, w01, w02, w03, Float32(0.0))
                )
                d1 = warp_reduce_sum_f32(
                    dot8_bf16(x0, x1, x2, x3, w10, w11, w12, w13, Float32(0.0))
                )
                d2 = warp_reduce_sum_f32(
                    dot8_bf16(x0, x1, x2, x3, w20, w21, w22, w23, Float32(0.0))
                )
                d3 = warp_reduce_sum_f32(
                    dot8_bf16(x0, x1, x2, x3, w30, w31, w32, w33, Float32(0.0))
                )
                if lane_id == Int32(0):
                    sbase = sub * Int32(32) + sub_warp
                    smem_f32[sbase] = d0
                    smem_f32[sbase + Int32(8)] = d1
                    smem_f32[sbase + Int32(16)] = d2
                    smem_f32[sbase + Int32(24)] = d3
                cute.arch.sync_threads()

                if tidx < Int32(8):
                    sbase = tidx * Int32(8)
                    tot = Float32(0.0)
                    for w in cutlass.range_constexpr(8):
                        tot = tot + smem_f32[sbase + Int32(w)]
                    st_global_u16(
                        qkv_out_addr + Int64(task * Int32(8) + tidx) * Int64(2),
                        f32_to_bf16_u32(tot),
                    )
                cute.arch.sync_threads()
                task = task + Int32(num_blocks)
        else:
            # FP8 M==1: 16 FP8/thr (128 thr/row, 4 groups x 4 rows = 16 rows/CTA)
            grp = tidx >> Int32(7)  # 0..3
            gtid = tidx & Int32(127)  # 0..127
            gwarp = gtid >> Int32(5)  # 0..3
            lane_id = tidx & Int32(31)
            k_byte_w = Int64(gtid) * Int64(16)
            k_byte_x = Int64(gtid) * Int64(32)
            k_blk = gtid >> Int32(3)  # 0..15

            xa0, xa1, xa2, xa3 = ld_global_v4(x_addr + k_byte_x)
            xb0, xb1, xb2, xb3 = ld_global_v4(x_addr + k_byte_x + Int64(16))

            total_tasks: cutlass.Constexpr[int] = qkv_out_dim // 16
            task = bidx
            while task < Int32(total_tasks):
                row_base = task * Int32(16) + grp * Int32(4)
                sc = Float32(1.0)
                if cutlass.const_expr(fp8_mode == 1):
                    sc = ld_global_f32(s_qkv_addr)
                else:
                    sc = ld_global_f32(
                        s_qkv_addr
                        + Int64((row_base >> Int32(7)) * Int32(16) + k_blk) * Int64(4)
                    )

                w_base = w_qkv_addr + Int64(row_base) * Int64(w_row_stride) + k_byte_w
                w00, w01, w02, w03 = ld_global_v4_nc(w_base)
                w10, w11, w12, w13 = ld_global_v4_nc(w_base + Int64(w_row_stride))
                w20, w21, w22, w23 = ld_global_v4_nc(w_base + Int64(2 * w_row_stride))
                w30, w31, w32, w33 = ld_global_v4_nc(w_base + Int64(3 * w_row_stride))

                d0 = warp_reduce_sum_f32(
                    dot16_bf16_fp8(
                        xa0,
                        xa1,
                        xa2,
                        xa3,
                        xb0,
                        xb1,
                        xb2,
                        xb3,
                        w00,
                        w01,
                        w02,
                        w03,
                        Float32(0.0),
                    )
                    * sc
                )
                d1 = warp_reduce_sum_f32(
                    dot16_bf16_fp8(
                        xa0,
                        xa1,
                        xa2,
                        xa3,
                        xb0,
                        xb1,
                        xb2,
                        xb3,
                        w10,
                        w11,
                        w12,
                        w13,
                        Float32(0.0),
                    )
                    * sc
                )
                d2 = warp_reduce_sum_f32(
                    dot16_bf16_fp8(
                        xa0,
                        xa1,
                        xa2,
                        xa3,
                        xb0,
                        xb1,
                        xb2,
                        xb3,
                        w20,
                        w21,
                        w22,
                        w23,
                        Float32(0.0),
                    )
                    * sc
                )
                d3 = warp_reduce_sum_f32(
                    dot16_bf16_fp8(
                        xa0,
                        xa1,
                        xa2,
                        xa3,
                        xb0,
                        xb1,
                        xb2,
                        xb3,
                        w30,
                        w31,
                        w32,
                        w33,
                        Float32(0.0),
                    )
                    * sc
                )
                if lane_id == Int32(0):
                    sbase = grp * Int32(16) + gwarp
                    smem_f32[sbase] = d0
                    smem_f32[sbase + Int32(4)] = d1
                    smem_f32[sbase + Int32(8)] = d2
                    smem_f32[sbase + Int32(12)] = d3
                cute.arch.sync_threads()

                if tidx < Int32(16):
                    sbase = tidx * Int32(4)
                    tot = (
                        smem_f32[sbase]
                        + smem_f32[sbase + Int32(1)]
                        + smem_f32[sbase + Int32(2)]
                        + smem_f32[sbase + Int32(3)]
                    )
                    st_global_u16(
                        qkv_out_addr + Int64(task * Int32(16) + tidx) * Int64(2),
                        f32_to_bf16_u32(tot),
                    )
                cute.arch.sync_threads()
                task = task + Int32(num_blocks)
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
