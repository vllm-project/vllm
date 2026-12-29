# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP8 (E4M3FN) SM90 CuTe-DSL MoE FC1 and FC2 stages for Qwen4-35B-A3B.

Reads vLLM's FP8 `w13_weight` and `w2_weight` strictly in-place (zero extra
weight copies) and performs in-register W8A16 dequantization via SM90 hardware
`cvt.rn.f16x2.e4m3x2`:
  - `fp8_mode == 1`: per-expert / per-tensor FP8 (`weight_scale`)
  - `fp8_mode == 2`: block-128x128 FP8 (`weight_scale_inv`)

Supports TP=1, 2, 4, 8 across both pure decode (`M == 1`) and MTP verify (`M >= 2`).
"""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32

from ..config import HIDDEN, MOE_INTER, N_EXPERTS
from ..sync import (
    ctz_u32,
    dot16_bf16_fp8,
    f32_round_bf16,
    f32_to_bf16_u32,
    fp8x4_to_bf16x4,
    ld_global_f32,
    ld_global_i32,
    ld_global_u32,
    ld_global_v2_nc,
    ld_global_v4,
    ld_global_v4_nc,
    mma_m16n8k16_bf16,
    red_add_global_f32,
    silu_f32,
    st_global_u16,
    warp_reduce_sum_f32,
)

SHARED_EID = N_EXPERTS  # 256


@cute.jit
def stage_moe_fc1_silu_fp8(
    x_addr: Int64,
    w13_addr: Int64,
    w_sh13_addr: Int64,
    s_w13_addr: Int64,
    s_sh13_addr: Int64,
    unique_experts_addr: Int64,
    num_unique_addr: Int64,
    slot_row_mask_addr: Int64,
    moe_mid_addr: Int64,
    smem_f32: cute.Tensor,
    smem_i32: cute.Tensor,
    bidx: Int32,
    tidx: Int32,
    num_tokens: cutlass.Constexpr[int],
    num_blocks: cutlass.Constexpr[int],
    tp_size: cutlass.Constexpr[int],
    fp8_mode: cutlass.Constexpr[int],
) -> None:
    """Fused FP8 MoE FC1 (gate + up + SiLU(gate)*up) for TP=1/2/4/8."""
    moe_inter: cutlass.Constexpr[int] = MOE_INTER // tp_size  # 512, 256, 128, 64
    w13_exp_bytes: cutlass.Constexpr[int] = 2 * moe_inter * HIDDEN
    w_row_stride: cutlass.Constexpr[int] = HIDDEN  # 2048 bytes
    x_row_stride: cutlass.Constexpr[int] = HIDDEN * 2  # 4096 bytes
    n_blks_shard: cutlass.Constexpr[int] = moe_inter // 128 if moe_inter >= 128 else 1
    s_exp_bytes: cutlass.Constexpr[int] = (2 * n_blks_shard) * 16 * 4
    num_u = ld_global_i32(num_unique_addr)

    if cutlass.const_expr(num_tokens == 1):
        # 2 sub-CTAs (gate/up) x 2 groups x 128 thr/row (4 warps, 16 FP8/thr)
        # -> 8 gate + 8 up rows simultaneously per CTA task
        sub = tidx >> Int32(8)  # 0 or 1
        grp = (tidx >> Int32(7)) & Int32(1)  # 0 or 1
        gtid = tidx & Int32(127)  # 0..127
        gwarp = gtid >> Int32(5)  # 0..3
        lane_id = tidx & Int32(31)
        k_byte_w = Int64(gtid) * Int64(16)
        k_byte_x = Int64(gtid) * Int64(32)
        k_blk = gtid >> Int32(3)  # 0..15

        xa0, xa1, xa2, xa3 = ld_global_v4(x_addr + k_byte_x)
        xb0, xb1, xb2, xb3 = ld_global_v4(x_addr + k_byte_x + Int64(16))
        tiles_per_expert: cutlass.Constexpr[int] = moe_inter // 8  # 64, 32, 16, 8
        total_tasks = num_u * Int32(tiles_per_expert)

        task = bidx
        while task < total_tasks:
            slot = task // Int32(tiles_per_expert)
            n_base = (task % Int32(tiles_per_expert)) * Int32(8)
            eid = ld_global_i32(unique_experts_addr + Int64(slot) * Int64(4))

            w_exp = w13_addr + Int64(eid) * Int64(w13_exp_bytes)
            s_exp = s_w13_addr + Int64(eid) * Int64(4 if fp8_mode == 1 else s_exp_bytes)
            if eid == Int32(SHARED_EID):
                w_exp = w_sh13_addr
                s_exp = s_sh13_addr

            row_in_shard = n_base + grp * Int32(4)
            sc = Float32(1.0)
            if cutlass.const_expr(fp8_mode == 1):
                sc = ld_global_f32(s_exp)
            else:
                n_blk = sub * Int32(n_blks_shard) + (row_in_shard >> Int32(7))
                sc = ld_global_f32(s_exp + Int64(n_blk * Int32(16) + k_blk) * Int64(4))

            w_row0 = (
                w_exp
                + Int64(sub * Int32(moe_inter) + row_in_shard) * Int64(w_row_stride)
                + k_byte_w
            )
            w00, w01, w02, w03 = ld_global_v4_nc(w_row0)
            w10, w11, w12, w13 = ld_global_v4_nc(w_row0 + Int64(w_row_stride))
            w20, w21, w22, w23 = ld_global_v4_nc(w_row0 + Int64(2 * w_row_stride))
            w30, w31, w32, w33 = ld_global_v4_nc(w_row0 + Int64(3 * w_row_stride))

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
                sb = (sub * Int32(8) + grp * Int32(4)) * Int32(4) + gwarp
                smem_f32[sb] = d0
                smem_f32[sb + Int32(4)] = d1
                smem_f32[sb + Int32(8)] = d2
                smem_f32[sb + Int32(12)] = d3
            cute.arch.sync_threads()

            if tidx < Int32(8):
                gb = tidx * Int32(4)
                ub = (Int32(8) + tidx) * Int32(4)
                g_sum = (
                    smem_f32[gb]
                    + smem_f32[gb + Int32(1)]
                    + smem_f32[gb + Int32(2)]
                    + smem_f32[gb + Int32(3)]
                )
                u_sum = (
                    smem_f32[ub]
                    + smem_f32[ub + Int32(1)]
                    + smem_f32[ub + Int32(2)]
                    + smem_f32[ub + Int32(3)]
                )
                mid = silu_f32(f32_round_bf16(g_sum)) * f32_round_bf16(u_sum)
                st_global_u16(
                    moe_mid_addr
                    + (Int64(slot) * Int64(moe_inter) + Int64(n_base + tidx))
                    * Int64(2),
                    f32_to_bf16_u32(mid),
                )
            cute.arch.sync_threads()
            task = task + Int32(num_blocks)
    else:
        warp_id = tidx >> Int32(5)  # 0..15
        lane_id = tidx & Int32(31)
        sub = warp_id >> Int32(3)  # 0 (gate) or 1 (up)
        sk = warp_id & Int32(7)  # 0..7 (K-slice of 256)
        grp = lane_id >> Int32(2)  # 0..7
        tid = lane_id & Int32(3)  # 0..3

        # Streaming GEMV coords (16 FP8/thr -> 2 groups of 4 rows x 2 iters = 16 rows)
        g_grp = (tidx >> Int32(7)) & Int32(1)
        gtid = tidx & Int32(127)
        gwarp = gtid >> Int32(5)
        k_byte_w = Int64(gtid) * Int64(16)
        k_byte_x = Int64(gtid) * Int64(32)
        k_blk_g = gtid >> Int32(3)

        k_base = sk * Int32(256) + tid * Int32(8)
        tiles_per_expert: cutlass.Constexpr[int] = moe_inter // 16  # 32, 16, 8, 4
        total_tasks = num_u * Int32(tiles_per_expert)

        task = bidx
        while task < total_tasks:
            slot = task // Int32(tiles_per_expert)
            n_base = (task % Int32(tiles_per_expert)) * Int32(16)

            eid = ld_global_i32(unique_experts_addr + Int64(slot) * Int64(4))
            mask = ld_global_u32(slot_row_mask_addr + Int64(slot) * Int64(4))

            w_exp = w13_addr + Int64(eid) * Int64(w13_exp_bytes)
            s_exp = s_w13_addr + Int64(eid) * Int64(4 if fp8_mode == 1 else s_exp_bytes)
            if eid == Int32(SHARED_EID):
                w_exp = w_sh13_addr
                s_exp = s_sh13_addr

            t0 = ctz_u32(mask)
            rem1 = mask & (mask - Uint32(1))
            if rem1 == Uint32(0):
                # Fast path (n_act == 1): 16 FP8/thr 512B/warp streaming GEMV
                xa0, xa1, xa2, xa3 = ld_global_v4(
                    x_addr + Int64(t0) * Int64(x_row_stride) + k_byte_x
                )
                xb0, xb1, xb2, xb3 = ld_global_v4(
                    x_addr + Int64(t0) * Int64(x_row_stride) + k_byte_x + Int64(16)
                )
                sc = Float32(1.0)
                if cutlass.const_expr(fp8_mode == 1):
                    sc = ld_global_f32(s_exp)
                else:
                    n_blk = sub * Int32(n_blks_shard) + (n_base >> Int32(7))
                    sc = ld_global_f32(
                        s_exp + Int64(n_blk * Int32(16) + k_blk_g) * Int64(4)
                    )
                for rb in cutlass.range_constexpr(2):
                    r_off = Int32(rb * 8) + g_grp * Int32(4)
                    w_r = (
                        w_exp
                        + Int64(sub * Int32(moe_inter) + n_base + r_off)
                        * Int64(w_row_stride)
                        + k_byte_w
                    )
                    w00, w01, w02, w03 = ld_global_v4_nc(w_r)
                    w10, w11, w12, w13 = ld_global_v4_nc(w_r + Int64(w_row_stride))
                    w20, w21, w22, w23 = ld_global_v4_nc(w_r + Int64(2 * w_row_stride))
                    w30, w31, w32, w33 = ld_global_v4_nc(w_r + Int64(3 * w_row_stride))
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
                        sb = (sub * Int32(16) + r_off) * Int32(4) + gwarp
                        smem_f32[sb] = d0
                        smem_f32[sb + Int32(4)] = d1
                        smem_f32[sb + Int32(8)] = d2
                        smem_f32[sb + Int32(12)] = d3
                cute.arch.sync_threads()

                if tidx < Int32(16):
                    gb = tidx * Int32(4)
                    ub = (Int32(16) + tidx) * Int32(4)
                    g_sum = (
                        smem_f32[gb]
                        + smem_f32[gb + Int32(1)]
                        + smem_f32[gb + Int32(2)]
                        + smem_f32[gb + Int32(3)]
                    )
                    u_sum = (
                        smem_f32[ub]
                        + smem_f32[ub + Int32(1)]
                        + smem_f32[ub + Int32(2)]
                        + smem_f32[ub + Int32(3)]
                    )
                    mid = silu_f32(f32_round_bf16(g_sum)) * f32_round_bf16(u_sum)
                    st_global_u16(
                        moe_mid_addr
                        + (
                            (Int64(slot) * Int64(num_tokens) + Int64(t0))
                            * Int64(moe_inter)
                            + Int64(n_base + tidx)
                        )
                        * Int64(2),
                        f32_to_bf16_u32(mid),
                    )
                cute.arch.sync_threads()
            else:
                t1 = ctz_u32(rem1)
                rem2 = rem1 & (rem1 - Uint32(1))
                if rem2 == Uint32(0):
                    # Fast path (n_act == 2): load FP8 weights ONCE at 512B/warp
                    xa0, xa1, xa2, xa3 = ld_global_v4(
                        x_addr + Int64(t0) * Int64(x_row_stride) + k_byte_x
                    )
                    xb0, xb1, xb2, xb3 = ld_global_v4(
                        x_addr + Int64(t0) * Int64(x_row_stride) + k_byte_x + Int64(16)
                    )
                    ya0, ya1, ya2, ya3 = ld_global_v4(
                        x_addr + Int64(t1) * Int64(x_row_stride) + k_byte_x
                    )
                    yb0, yb1, yb2, yb3 = ld_global_v4(
                        x_addr + Int64(t1) * Int64(x_row_stride) + k_byte_x + Int64(16)
                    )
                    sc = Float32(1.0)
                    if cutlass.const_expr(fp8_mode == 1):
                        sc = ld_global_f32(s_exp)
                    else:
                        n_blk = sub * Int32(n_blks_shard) + (n_base >> Int32(7))
                        sc = ld_global_f32(
                            s_exp + Int64(n_blk * Int32(16) + k_blk_g) * Int64(4)
                        )
                    for rb in cutlass.range_constexpr(2):
                        r_off = Int32(rb * 8) + g_grp * Int32(4)
                        w_r = (
                            w_exp
                            + Int64(sub * Int32(moe_inter) + n_base + r_off)
                            * Int64(w_row_stride)
                            + k_byte_w
                        )
                        w00, w01, w02, w03 = ld_global_v4_nc(w_r)
                        w10, w11, w12, w13 = ld_global_v4_nc(w_r + Int64(w_row_stride))
                        w20, w21, w22, w23 = ld_global_v4_nc(
                            w_r + Int64(2 * w_row_stride)
                        )
                        w30, w31, w32, w33 = ld_global_v4_nc(
                            w_r + Int64(3 * w_row_stride)
                        )
                        da0 = warp_reduce_sum_f32(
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
                        da1 = warp_reduce_sum_f32(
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
                        da2 = warp_reduce_sum_f32(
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
                        da3 = warp_reduce_sum_f32(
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
                        db0 = warp_reduce_sum_f32(
                            dot16_bf16_fp8(
                                ya0,
                                ya1,
                                ya2,
                                ya3,
                                yb0,
                                yb1,
                                yb2,
                                yb3,
                                w00,
                                w01,
                                w02,
                                w03,
                                Float32(0.0),
                            )
                            * sc
                        )
                        db1 = warp_reduce_sum_f32(
                            dot16_bf16_fp8(
                                ya0,
                                ya1,
                                ya2,
                                ya3,
                                yb0,
                                yb1,
                                yb2,
                                yb3,
                                w10,
                                w11,
                                w12,
                                w13,
                                Float32(0.0),
                            )
                            * sc
                        )
                        db2 = warp_reduce_sum_f32(
                            dot16_bf16_fp8(
                                ya0,
                                ya1,
                                ya2,
                                ya3,
                                yb0,
                                yb1,
                                yb2,
                                yb3,
                                w20,
                                w21,
                                w22,
                                w23,
                                Float32(0.0),
                            )
                            * sc
                        )
                        db3 = warp_reduce_sum_f32(
                            dot16_bf16_fp8(
                                ya0,
                                ya1,
                                ya2,
                                ya3,
                                yb0,
                                yb1,
                                yb2,
                                yb3,
                                w30,
                                w31,
                                w32,
                                w33,
                                Float32(0.0),
                            )
                            * sc
                        )
                        if lane_id == Int32(0):
                            sb = (sub * Int32(16) + r_off) * Int32(4) + gwarp
                            smem_f32[sb] = da0
                            smem_f32[sb + Int32(4)] = da1
                            smem_f32[sb + Int32(8)] = da2
                            smem_f32[sb + Int32(12)] = da3
                            smem_f32[Int32(128) + sb] = db0
                            smem_f32[Int32(128) + sb + Int32(4)] = db1
                            smem_f32[Int32(128) + sb + Int32(8)] = db2
                            smem_f32[Int32(128) + sb + Int32(12)] = db3
                    cute.arch.sync_threads()

                    if tidx < Int32(32):
                        tok_i = tidx >> Int32(4)
                        r_out = tidx & Int32(15)
                        real_t = t0 if tok_i == Int32(0) else t1
                        t_off = tok_i * Int32(128)
                        gb = t_off + r_out * Int32(4)
                        ub = t_off + (Int32(16) + r_out) * Int32(4)
                        g_sum = (
                            smem_f32[gb]
                            + smem_f32[gb + Int32(1)]
                            + smem_f32[gb + Int32(2)]
                            + smem_f32[gb + Int32(3)]
                        )
                        u_sum = (
                            smem_f32[ub]
                            + smem_f32[ub + Int32(1)]
                            + smem_f32[ub + Int32(2)]
                            + smem_f32[ub + Int32(3)]
                        )
                        mid = silu_f32(f32_round_bf16(g_sum)) * f32_round_bf16(u_sum)
                        st_global_u16(
                            moe_mid_addr
                            + (
                                (Int64(slot) * Int64(num_tokens) + Int64(real_t))
                                * Int64(moe_inter)
                                + Int64(n_base + r_out)
                            )
                            * Int64(2),
                            f32_to_bf16_u32(mid),
                        )
                    cute.arch.sync_threads()
                else:
                    # General path (n_act >= 3): Tensor Core MMA with block-128 scales
                    my_tok = Int32(-1)
                    idx = Int32(0)
                    rem = mask
                    while rem != Uint32(0):
                        t = ctz_u32(rem)
                        rem = rem & (rem - Uint32(1))
                        if idx == grp:
                            my_tok = t
                        if tidx == Int32(0):
                            smem_i32[idx] = t
                        idx = idx + Int32(1)
                    if tidx == Int32(0):
                        smem_i32[Int32(8)] = idx

                    w0_p = (
                        w_exp
                        + Int64(sub * Int32(moe_inter) + n_base + grp)
                        * Int64(w_row_stride)
                        + Int64(k_base)
                    )
                    w8_p = w0_p + Int64(8 * w_row_stride)

                    c0 = Float32(0.0)
                    c1 = Float32(0.0)
                    c2 = Float32(0.0)
                    c3 = Float32(0.0)
                    xb_base = (
                        x_addr
                        + Int64(my_tok) * Int64(x_row_stride)
                        + Int64(k_base) * Int64(2)
                    )
                    for kb in cutlass.range_constexpr(2):
                        p0 = Float32(0.0)
                        p1 = Float32(0.0)
                        p2 = Float32(0.0)
                        p3 = Float32(0.0)
                        for sub_c in cutlass.range_constexpr(2):
                            ch: cutlass.Constexpr[int] = kb * 2 + sub_c
                            off_x = Int64(ch * 128)
                            off_w = Int64(ch * 64)
                            u0, u1 = ld_global_v2_nc(w0_p + off_w)
                            a00, a01 = fp8x4_to_bf16x4(u0)
                            a02, a03 = fp8x4_to_bf16x4(u1)
                            v0, v1 = ld_global_v2_nc(w8_p + off_w)
                            b00, b01 = fp8x4_to_bf16x4(v0)
                            b02, b03 = fp8x4_to_bf16x4(v1)
                            u2, u3 = ld_global_v2_nc(w0_p + off_w + Int64(32))
                            a10, a11 = fp8x4_to_bf16x4(u2)
                            a12, a13 = fp8x4_to_bf16x4(u3)
                            v2, v3 = ld_global_v2_nc(w8_p + off_w + Int64(32))
                            b10, b11 = fp8x4_to_bf16x4(v2)
                            b12, b13 = fp8x4_to_bf16x4(v3)

                            x00 = Uint32(0)
                            x01 = Uint32(0)
                            x02 = Uint32(0)
                            x03 = Uint32(0)
                            if my_tok >= Int32(0):
                                x00, x01, x02, x03 = ld_global_v4(xb_base + off_x)
                            p0, p1, p2, p3 = mma_m16n8k16_bf16(
                                a00, b00, a01, b01, x00, x01, p0, p1, p2, p3
                            )
                            p0, p1, p2, p3 = mma_m16n8k16_bf16(
                                a02, b02, a03, b03, x02, x03, p0, p1, p2, p3
                            )

                            if my_tok >= Int32(0):
                                x00, x01, x02, x03 = ld_global_v4(
                                    xb_base + off_x + Int64(64)
                                )
                            p0, p1, p2, p3 = mma_m16n8k16_bf16(
                                a10, b10, a11, b11, x00, x01, p0, p1, p2, p3
                            )
                            p0, p1, p2, p3 = mma_m16n8k16_bf16(
                                a12, b12, a13, b13, x02, x03, p0, p1, p2, p3
                            )
                        sc = Float32(1.0)
                        if cutlass.const_expr(fp8_mode == 1):
                            sc = ld_global_f32(s_exp)
                        else:
                            n_blk = sub * Int32(n_blks_shard) + (n_base >> Int32(7))
                            sc = ld_global_f32(
                                s_exp
                                + Int64(n_blk * Int32(16) + sk * Int32(2) + Int32(kb))
                                * Int64(4)
                            )
                        c0 = c0 + p0 * sc
                        c1 = c1 + p1 * sc
                        c2 = c2 + p2 * sc
                        c3 = c3 + p3 * sc

                    sbase = (warp_id * Int32(32) + lane_id) * Int32(4)
                    smem_f32[sbase] = c0
                    smem_f32[sbase + Int32(1)] = c1
                    smem_f32[sbase + Int32(2)] = c2
                    smem_f32[sbase + Int32(3)] = c3
                    cute.arch.sync_threads()

                    if tidx < Int32(128):
                        ln = tidx >> Int32(2)
                        el = tidx & Int32(3)
                        j = (ln & Int32(3)) * Int32(2) + (el & Int32(1))
                        if j < smem_i32[Int32(8)]:
                            real_t = smem_i32[j]
                            g_sum = Float32(0.0)
                            u_sum = Float32(0.0)
                            for w in cutlass.range_constexpr(8):
                                g_sum = (
                                    g_sum
                                    + smem_f32[
                                        (Int32(w) * Int32(32) + ln) * Int32(4) + el
                                    ]
                                )
                                u_sum = (
                                    u_sum
                                    + smem_f32[
                                        (Int32(8 + w) * Int32(32) + ln) * Int32(4) + el
                                    ]
                                )
                            mid = silu_f32(f32_round_bf16(g_sum)) * f32_round_bf16(
                                u_sum
                            )
                            rr = (ln >> Int32(2)) + ((el >> Int32(1)) * Int32(8))
                            st_global_u16(
                                moe_mid_addr
                                + (
                                    (Int64(slot) * Int64(num_tokens) + Int64(real_t))
                                    * Int64(moe_inter)
                                    + Int64(n_base + rr)
                                )
                                * Int64(2),
                                f32_to_bf16_u32(mid),
                            )
                    cute.arch.sync_threads()
            task = task + Int32(num_blocks)


@cute.jit
def stage_moe_fc2_reduce_fp8(
    w2_addr: Int64,
    w_sh2_addr: Int64,
    s_w2_addr: Int64,
    s_sh2_addr: Int64,
    unique_experts_addr: Int64,
    num_unique_addr: Int64,
    slot_row_mask_addr: Int64,
    slot_row_weight_addr: Int64,
    moe_mid_addr: Int64,
    moe_acc_addr: Int64,
    smem_f32: cute.Tensor,
    smem_i32: cute.Tensor,
    bidx: Int32,
    tidx: Int32,
    num_tokens: cutlass.Constexpr[int],
    num_blocks: cutlass.Constexpr[int],
    tp_size: cutlass.Constexpr[int],
    fp8_mode: cutlass.Constexpr[int],
) -> None:
    """Fused FP8 MoE FC2 + L2 FP32 reduction into `moe_acc` or local P2P slot.

    For `M == 1` and `n_act <= 2`: 16 FP8 weights/thr gives `thr_per_row <= 32`
    for ALL TP=1/2/4/8 -> 100% in-warp butterfly reduction, ZERO SMEM, ZERO sync!
    """
    moe_inter: cutlass.Constexpr[int] = MOE_INTER // tp_size  # 512, 256, 128, 64
    w2_exp_bytes: cutlass.Constexpr[int] = HIDDEN * moe_inter
    w_row_stride: cutlass.Constexpr[int] = moe_inter  # 512, 256, 128, 64 bytes
    m_row_stride: cutlass.Constexpr[int] = moe_inter * 2  # 1024, 512, 256, 128 bytes
    k_blks: cutlass.Constexpr[int] = moe_inter // 128 if moe_inter >= 128 else 1
    s_exp_bytes: cutlass.Constexpr[int] = 16 * k_blks * 4
    num_u = ld_global_i32(num_unique_addr)

    thr_per_row_g: cutlass.Constexpr[int] = moe_inter // 16  # 32, 16, 8, 4
    grps_g: cutlass.Constexpr[int] = 512 // thr_per_row_g  # 16, 32, 64, 128
    shfl_steps_g: cutlass.Constexpr[int] = (
        5 if tp_size == 1 else (4 if tp_size == 2 else (3 if tp_size == 4 else 2))
    )

    if cutlass.const_expr(num_tokens == 1):
        cols_per_task: cutlass.Constexpr[int] = grps_g * 4  # 64, 128, 256, 512
        tiles_per_expert: cutlass.Constexpr[int] = HIDDEN // cols_per_task
        grp_g = tidx // Int32(thr_per_row_g)
        gtid_g = tidx % Int32(thr_per_row_g)
        k_byte_w = Int64(gtid_g) * Int64(16)
        k_byte_m = Int64(gtid_g) * Int64(32)
        k_blk_g = gtid_g >> Int32(3)
        total_tasks = num_u * Int32(tiles_per_expert)

        task = bidx
        while task < total_tasks:
            slot = task // Int32(tiles_per_expert)
            col_base = (task % Int32(tiles_per_expert)) * Int32(cols_per_task)
            col0 = col_base + grp_g * Int32(4)

            eid = ld_global_i32(unique_experts_addr + Int64(slot) * Int64(4))
            w2_exp = w2_addr + Int64(eid) * Int64(w2_exp_bytes)
            s_exp = s_w2_addr + Int64(eid) * Int64(4 if fp8_mode == 1 else s_exp_bytes)
            if eid == Int32(SHARED_EID):
                w2_exp = w_sh2_addr
                s_exp = s_sh2_addr

            sc = Float32(1.0)
            if cutlass.const_expr(fp8_mode == 1):
                sc = ld_global_f32(s_exp)
            else:
                sc = ld_global_f32(
                    s_exp
                    + Int64((col0 >> Int32(7)) * Int32(k_blks) + k_blk_g) * Int64(4)
                )

            w_row0 = w2_exp + Int64(col0) * Int64(w_row_stride) + k_byte_w
            w00, w01, w02, w03 = ld_global_v4_nc(w_row0)
            w10, w11, w12, w13 = ld_global_v4_nc(w_row0 + Int64(w_row_stride))
            w20, w21, w22, w23 = ld_global_v4_nc(w_row0 + Int64(2 * w_row_stride))
            w30, w31, w32, w33 = ld_global_v4_nc(w_row0 + Int64(3 * w_row_stride))

            m_base = moe_mid_addr + Int64(slot) * Int64(m_row_stride) + k_byte_m
            ma0, ma1, ma2, ma3 = ld_global_v4(m_base)
            mb0, mb1, mb2, mb3 = ld_global_v4(m_base + Int64(16))

            p0 = (
                dot16_bf16_fp8(
                    ma0,
                    ma1,
                    ma2,
                    ma3,
                    mb0,
                    mb1,
                    mb2,
                    mb3,
                    w00,
                    w01,
                    w02,
                    w03,
                    Float32(0.0),
                )
                * sc
            )
            p1 = (
                dot16_bf16_fp8(
                    ma0,
                    ma1,
                    ma2,
                    ma3,
                    mb0,
                    mb1,
                    mb2,
                    mb3,
                    w10,
                    w11,
                    w12,
                    w13,
                    Float32(0.0),
                )
                * sc
            )
            p2 = (
                dot16_bf16_fp8(
                    ma0,
                    ma1,
                    ma2,
                    ma3,
                    mb0,
                    mb1,
                    mb2,
                    mb3,
                    w20,
                    w21,
                    w22,
                    w23,
                    Float32(0.0),
                )
                * sc
            )
            p3 = (
                dot16_bf16_fp8(
                    ma0,
                    ma1,
                    ma2,
                    ma3,
                    mb0,
                    mb1,
                    mb2,
                    mb3,
                    w30,
                    w31,
                    w32,
                    w33,
                    Float32(0.0),
                )
                * sc
            )
            for s_i in cutlass.range_constexpr(shfl_steps_g):
                off_sh: cutlass.Constexpr[int] = (thr_per_row_g >> 1) >> s_i
                p0 = p0 + cute.arch.shuffle_sync_bfly(p0, offset=off_sh)
                p1 = p1 + cute.arch.shuffle_sync_bfly(p1, offset=off_sh)
                p2 = p2 + cute.arch.shuffle_sync_bfly(p2, offset=off_sh)
                p3 = p3 + cute.arch.shuffle_sync_bfly(p3, offset=off_sh)

            if gtid_g == Int32(0):
                w_tok = ld_global_f32(slot_row_weight_addr + Int64(slot) * Int64(4))
                red_add_global_f32(moe_acc_addr + Int64(col0) * Int64(4), w_tok * p0)
                red_add_global_f32(
                    moe_acc_addr + Int64(col0 + Int32(1)) * Int64(4), w_tok * p1
                )
                red_add_global_f32(
                    moe_acc_addr + Int64(col0 + Int32(2)) * Int64(4), w_tok * p2
                )
                red_add_global_f32(
                    moe_acc_addr + Int64(col0 + Int32(3)) * Int64(4), w_tok * p3
                )
            task = task + Int32(num_blocks)
    else:
        sk_warps: cutlass.Constexpr[int] = (
            4 if tp_size == 1 else (2 if tp_size == 2 else 1)
        )
        rt_per_cta: cutlass.Constexpr[int] = 16 // sk_warps  # 4, 8, 16, 16
        cols_per_task: cutlass.Constexpr[int] = rt_per_cta * 16  # 64, 128, 256, 256
        k_per_warp: cutlass.Constexpr[int] = moe_inter // sk_warps  # 128, 128, 128, 64
        k_chunks: cutlass.Constexpr[int] = k_per_warp // 64  # 2, 2, 2, 1
        rows_per_grp_g: cutlass.Constexpr[int] = cols_per_task // grps_g  # 4, 4, 4, 2

        grp_g = tidx // Int32(thr_per_row_g)
        gtid_g = tidx % Int32(thr_per_row_g)
        k_byte_w = Int64(gtid_g) * Int64(16)
        k_byte_m = Int64(gtid_g) * Int64(32)
        k_blk_g = gtid_g >> Int32(3)

        warp_id = tidx >> Int32(5)
        lane_id = tidx & Int32(31)
        rt = warp_id // Int32(sk_warps)
        sk = warp_id % Int32(sk_warps)
        grp = lane_id >> Int32(2)
        tid = lane_id & Int32(3)

        k_base = sk * Int32(k_per_warp) + tid * Int32(8)
        tiles_per_expert: cutlass.Constexpr[int] = HIDDEN // cols_per_task
        total_tasks = num_u * Int32(tiles_per_expert)

        task = bidx
        while task < total_tasks:
            slot = task // Int32(tiles_per_expert)
            col_base = (task % Int32(tiles_per_expert)) * Int32(cols_per_task)

            eid = ld_global_i32(unique_experts_addr + Int64(slot) * Int64(4))
            mask = ld_global_u32(slot_row_mask_addr + Int64(slot) * Int64(4))

            w2_exp = w2_addr + Int64(eid) * Int64(w2_exp_bytes)
            s_exp = s_w2_addr + Int64(eid) * Int64(4 if fp8_mode == 1 else s_exp_bytes)
            if eid == Int32(SHARED_EID):
                w2_exp = w_sh2_addr
                s_exp = s_sh2_addr

            t0 = ctz_u32(mask)
            rem1 = mask & (mask - Uint32(1))
            if rem1 == Uint32(0):
                # Fast path (n_act == 1): ZERO SMEM, ZERO sync_threads()!
                c0_col = col_base + grp_g * Int32(rows_per_grp_g)
                sc = Float32(1.0)
                if cutlass.const_expr(fp8_mode == 1):
                    sc = ld_global_f32(s_exp)
                else:
                    sc = ld_global_f32(
                        s_exp
                        + Int64((c0_col >> Int32(7)) * Int32(k_blks) + k_blk_g)
                        * Int64(4)
                    )
                m_base = (
                    moe_mid_addr
                    + (Int64(slot) * Int64(num_tokens) + Int64(t0))
                    * Int64(m_row_stride)
                    + k_byte_m
                )
                ma0, ma1, ma2, ma3 = ld_global_v4(m_base)
                mb0, mb1, mb2, mb3 = ld_global_v4(m_base + Int64(16))
                w_row0 = w2_exp + Int64(c0_col) * Int64(w_row_stride) + k_byte_w
                w_tok = ld_global_f32(
                    slot_row_weight_addr
                    + (Int64(slot) * Int64(num_tokens) + Int64(t0)) * Int64(4)
                )
                acc_row = moe_acc_addr + Int64(t0) * Int64(HIDDEN) * Int64(4)
                for rr in cutlass.range_constexpr(rows_per_grp_g):
                    w0, w1, w2, w3 = ld_global_v4_nc(w_row0 + Int64(rr * w_row_stride))
                    p = (
                        dot16_bf16_fp8(
                            ma0,
                            ma1,
                            ma2,
                            ma3,
                            mb0,
                            mb1,
                            mb2,
                            mb3,
                            w0,
                            w1,
                            w2,
                            w3,
                            Float32(0.0),
                        )
                        * sc
                    )
                    for s_i in cutlass.range_constexpr(shfl_steps_g):
                        off_sh: cutlass.Constexpr[int] = (thr_per_row_g >> 1) >> s_i
                        p = p + cute.arch.shuffle_sync_bfly(p, offset=off_sh)
                    if gtid_g == Int32(0):
                        red_add_global_f32(
                            acc_row + Int64(c0_col + Int32(rr)) * Int64(4), w_tok * p
                        )
            else:
                t1 = ctz_u32(rem1)
                rem2 = rem1 & (rem1 - Uint32(1))
                if rem2 == Uint32(0):
                    # Fast path (n_act == 2): load FP8 weights ONCE, ZERO SMEM/sync!
                    c0_col = col_base + grp_g * Int32(rows_per_grp_g)
                    sc = Float32(1.0)
                    if cutlass.const_expr(fp8_mode == 1):
                        sc = ld_global_f32(s_exp)
                    else:
                        sc = ld_global_f32(
                            s_exp
                            + Int64((c0_col >> Int32(7)) * Int32(k_blks) + k_blk_g)
                            * Int64(4)
                        )
                    m_base0 = (
                        moe_mid_addr
                        + (Int64(slot) * Int64(num_tokens) + Int64(t0))
                        * Int64(m_row_stride)
                        + k_byte_m
                    )
                    m_base1 = (
                        moe_mid_addr
                        + (Int64(slot) * Int64(num_tokens) + Int64(t1))
                        * Int64(m_row_stride)
                        + k_byte_m
                    )
                    ma0, ma1, ma2, ma3 = ld_global_v4(m_base0)
                    mb0, mb1, mb2, mb3 = ld_global_v4(m_base0 + Int64(16))
                    na0, na1, na2, na3 = ld_global_v4(m_base1)
                    nb0, nb1, nb2, nb3 = ld_global_v4(m_base1 + Int64(16))
                    w_row0 = w2_exp + Int64(c0_col) * Int64(w_row_stride) + k_byte_w
                    wa = ld_global_f32(
                        slot_row_weight_addr
                        + (Int64(slot) * Int64(num_tokens) + Int64(t0)) * Int64(4)
                    )
                    wb = ld_global_f32(
                        slot_row_weight_addr
                        + (Int64(slot) * Int64(num_tokens) + Int64(t1)) * Int64(4)
                    )
                    aa = moe_acc_addr + Int64(t0) * Int64(HIDDEN) * Int64(4)
                    ab = moe_acc_addr + Int64(t1) * Int64(HIDDEN) * Int64(4)
                    for rr in cutlass.range_constexpr(rows_per_grp_g):
                        w0, w1, w2, w3 = ld_global_v4_nc(
                            w_row0 + Int64(rr * w_row_stride)
                        )
                        pa = (
                            dot16_bf16_fp8(
                                ma0,
                                ma1,
                                ma2,
                                ma3,
                                mb0,
                                mb1,
                                mb2,
                                mb3,
                                w0,
                                w1,
                                w2,
                                w3,
                                Float32(0.0),
                            )
                            * sc
                        )
                        pb = (
                            dot16_bf16_fp8(
                                na0,
                                na1,
                                na2,
                                na3,
                                nb0,
                                nb1,
                                nb2,
                                nb3,
                                w0,
                                w1,
                                w2,
                                w3,
                                Float32(0.0),
                            )
                            * sc
                        )
                        for s_i in cutlass.range_constexpr(shfl_steps_g):
                            off_sh: cutlass.Constexpr[int] = (thr_per_row_g >> 1) >> s_i
                            pa = pa + cute.arch.shuffle_sync_bfly(pa, offset=off_sh)
                            pb = pb + cute.arch.shuffle_sync_bfly(pb, offset=off_sh)
                        if gtid_g == Int32(0):
                            red_add_global_f32(
                                aa + Int64(c0_col + Int32(rr)) * Int64(4), wa * pa
                            )
                            red_add_global_f32(
                                ab + Int64(c0_col + Int32(rr)) * Int64(4), wb * pb
                            )
                else:
                    # General path (n_act >= 3): Tensor Core MMA (1 K-block per warp)
                    my_tok = Int32(-1)
                    idx = Int32(0)
                    rem = mask
                    while rem != Uint32(0):
                        t = ctz_u32(rem)
                        rem = rem & (rem - Uint32(1))
                        if idx == grp:
                            my_tok = t
                        if tidx == Int32(0):
                            smem_i32[idx] = t
                        idx = idx + Int32(1)
                    if tidx == Int32(0):
                        smem_i32[Int32(8)] = idx

                    col_tile_base = col_base + rt * Int32(16)
                    col0 = col_tile_base + grp
                    w0_p = w2_exp + Int64(col0) * Int64(w_row_stride) + Int64(k_base)
                    w8_p = w0_p + Int64(8 * w_row_stride)

                    mb_base = (
                        moe_mid_addr
                        + (Int64(slot) * Int64(num_tokens) + Int64(my_tok))
                        * Int64(m_row_stride)
                        + Int64(k_base) * Int64(2)
                    )
                    c0 = Float32(0.0)
                    c1 = Float32(0.0)
                    c2 = Float32(0.0)
                    c3 = Float32(0.0)
                    for k_it in cutlass.range_constexpr(k_chunks):
                        off_x = Int64(k_it * 128)
                        off_w = Int64(k_it * 64)
                        u0, u1 = ld_global_v2_nc(w0_p + off_w)
                        a00, a01 = fp8x4_to_bf16x4(u0)
                        a02, a03 = fp8x4_to_bf16x4(u1)
                        v0, v1 = ld_global_v2_nc(w8_p + off_w)
                        b00, b01 = fp8x4_to_bf16x4(v0)
                        b02, b03 = fp8x4_to_bf16x4(v1)
                        u2, u3 = ld_global_v2_nc(w0_p + off_w + Int64(32))
                        a10, a11 = fp8x4_to_bf16x4(u2)
                        a12, a13 = fp8x4_to_bf16x4(u3)
                        v2, v3 = ld_global_v2_nc(w8_p + off_w + Int64(32))
                        b10, b11 = fp8x4_to_bf16x4(v2)
                        b12, b13 = fp8x4_to_bf16x4(v3)

                        x00 = Uint32(0)
                        x01 = Uint32(0)
                        x02 = Uint32(0)
                        x03 = Uint32(0)
                        if my_tok >= Int32(0):
                            x00, x01, x02, x03 = ld_global_v4(mb_base + off_x)
                        c0, c1, c2, c3 = mma_m16n8k16_bf16(
                            a00, b00, a01, b01, x00, x01, c0, c1, c2, c3
                        )
                        c0, c1, c2, c3 = mma_m16n8k16_bf16(
                            a02, b02, a03, b03, x02, x03, c0, c1, c2, c3
                        )

                        if my_tok >= Int32(0):
                            x00, x01, x02, x03 = ld_global_v4(
                                mb_base + off_x + Int64(64)
                            )
                        c0, c1, c2, c3 = mma_m16n8k16_bf16(
                            a10, b10, a11, b11, x00, x01, c0, c1, c2, c3
                        )
                        c0, c1, c2, c3 = mma_m16n8k16_bf16(
                            a12, b12, a13, b13, x02, x03, c0, c1, c2, c3
                        )

                    sc = Float32(1.0)
                    if cutlass.const_expr(fp8_mode == 1):
                        sc = ld_global_f32(s_exp)
                    else:
                        sc = ld_global_f32(
                            s_exp
                            + Int64((col_tile_base >> Int32(7)) * Int32(k_blks) + sk)
                            * Int64(4)
                        )
                    c0 = c0 * sc
                    c1 = c1 * sc
                    c2 = c2 * sc
                    c3 = c3 * sc

                    if cutlass.const_expr(sk_warps == 1):
                        cute.arch.sync_threads()
                        j0 = tid * Int32(2)
                        j1 = j0 + Int32(1)
                        n_act = smem_i32[Int32(8)]
                        if j0 < n_act:
                            rt0 = smem_i32[j0]
                            wt0 = ld_global_f32(
                                slot_row_weight_addr
                                + (Int64(slot) * Int64(num_tokens) + Int64(rt0))
                                * Int64(4)
                            )
                            red_add_global_f32(
                                moe_acc_addr
                                + (Int64(rt0) * Int64(HIDDEN) + Int64(col0)) * Int64(4),
                                wt0 * c0,
                            )
                            red_add_global_f32(
                                moe_acc_addr
                                + (Int64(rt0) * Int64(HIDDEN) + Int64(col0 + Int32(8)))
                                * Int64(4),
                                wt0 * c2,
                            )
                        if j1 < n_act:
                            rt1 = smem_i32[j1]
                            wt1 = ld_global_f32(
                                slot_row_weight_addr
                                + (Int64(slot) * Int64(num_tokens) + Int64(rt1))
                                * Int64(4)
                            )
                            red_add_global_f32(
                                moe_acc_addr
                                + (Int64(rt1) * Int64(HIDDEN) + Int64(col0)) * Int64(4),
                                wt1 * c1,
                            )
                            red_add_global_f32(
                                moe_acc_addr
                                + (Int64(rt1) * Int64(HIDDEN) + Int64(col0 + Int32(8)))
                                * Int64(4),
                                wt1 * c3,
                            )
                        cute.arch.sync_threads()
                    else:
                        sbase = (warp_id * Int32(32) + lane_id) * Int32(4)
                        smem_f32[sbase] = c0
                        smem_f32[sbase + Int32(1)] = c1
                        smem_f32[sbase + Int32(2)] = c2
                        smem_f32[sbase + Int32(3)] = c3
                        cute.arch.sync_threads()

                        passes: cutlass.Constexpr[int] = rt_per_cta // 4
                        for p_i in cutlass.range_constexpr(passes):
                            rt_out = Int32(p_i * 4) + (tidx >> Int32(7))
                            ln = (tidx >> Int32(2)) & Int32(31)
                            el = tidx & Int32(3)
                            j = (ln & Int32(3)) * Int32(2) + (el & Int32(1))
                            if j < smem_i32[Int32(8)]:
                                real_t = smem_i32[j]
                                w_tok = ld_global_f32(
                                    slot_row_weight_addr
                                    + (Int64(slot) * Int64(num_tokens) + Int64(real_t))
                                    * Int64(4)
                                )
                                w0_i = rt_out * Int32(sk_warps)
                                v = Float32(0.0)
                                for w in cutlass.range_constexpr(sk_warps):
                                    v = (
                                        v
                                        + smem_f32[
                                            ((w0_i + Int32(w)) * Int32(32) + ln)
                                            * Int32(4)
                                            + el
                                        ]
                                    )
                                out_col = (
                                    col_base
                                    + rt_out * Int32(16)
                                    + (ln >> Int32(2))
                                    + ((el >> Int32(1)) * Int32(8))
                                )
                                red_add_global_f32(
                                    moe_acc_addr
                                    + (Int64(real_t) * Int64(HIDDEN) + Int64(out_col))
                                    * Int64(4),
                                    w_tok * v,
                                )
                        cute.arch.sync_threads()
            task = task + Int32(num_blocks)
