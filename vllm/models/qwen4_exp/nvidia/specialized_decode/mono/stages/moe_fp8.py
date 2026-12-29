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
    dot8_bf16,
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
        # 1 warp = 1 (gate, up) row pair across K=2048 (4 x 512B/warp coalesced):
        # ZERO SMEM, ZERO sync_threads() -> 2.25x faster than 4-warp+sync!
        warp_id = tidx >> Int32(5)
        lane_id = tidx & Int32(31)
        k_lane_w = Int64(lane_id) * Int64(16)
        k_lane_x = Int64(lane_id) * Int64(32)
        k_blk_lane = lane_id >> Int32(3)  # 0..3
        total_rows = num_u * Int32(moe_inter)

        r = bidx * Int32(16) + warp_id
        while r < total_rows:
            slot = r // Int32(moe_inter)
            row = r % Int32(moe_inter)
            eid = ld_global_i32(unique_experts_addr + Int64(slot) * Int64(4))

            w_exp = w13_addr + Int64(eid) * Int64(w13_exp_bytes)
            s_exp = s_w13_addr + Int64(eid) * Int64(4 if fp8_mode == 1 else s_exp_bytes)
            if eid == Int32(SHARED_EID):
                w_exp = w_sh13_addr
                s_exp = s_sh13_addr

            wg_row = w_exp + Int64(row) * Int64(w_row_stride) + k_lane_w
            wu_row = wg_row + Int64(moe_inter * w_row_stride)
            g_acc = Float32(0.0)
            u_acc = Float32(0.0)
            if cutlass.const_expr(fp8_mode == 1):
                sc = ld_global_f32(s_exp)
                for kc in cutlass.range_constexpr(4):
                    kw = Int64(kc * 512)
                    kx = Int64(kc * 1024) + k_lane_x
                    xa0, xa1, xa2, xa3 = ld_global_v4(x_addr + kx)
                    xb0, xb1, xb2, xb3 = ld_global_v4(x_addr + kx + Int64(16))
                    g0, g1, g2, g3 = ld_global_v4_nc(wg_row + kw)
                    u0, u1, u2, u3 = ld_global_v4_nc(wu_row + kw)
                    g_acc = dot16_bf16_fp8(
                        xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, g0, g1, g2, g3, g_acc
                    )
                    u_acc = dot16_bf16_fp8(
                        xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, u0, u1, u2, u3, u_acc
                    )
                g_acc = g_acc * sc
                u_acc = u_acc * sc
            else:
                n_blk_g = row >> Int32(7)
                n_blk_u = Int32(n_blks_shard) + n_blk_g
                for kc in cutlass.range_constexpr(4):
                    kw = Int64(kc * 512)
                    kx = Int64(kc * 1024) + k_lane_x
                    k_blk = Int32(kc * 4) + k_blk_lane
                    sg = ld_global_f32(
                        s_exp + Int64(n_blk_g * Int32(16) + k_blk) * Int64(4)
                    )
                    su = ld_global_f32(
                        s_exp + Int64(n_blk_u * Int32(16) + k_blk) * Int64(4)
                    )
                    xa0, xa1, xa2, xa3 = ld_global_v4(x_addr + kx)
                    xb0, xb1, xb2, xb3 = ld_global_v4(x_addr + kx + Int64(16))
                    g0, g1, g2, g3 = ld_global_v4_nc(wg_row + kw)
                    u0, u1, u2, u3 = ld_global_v4_nc(wu_row + kw)
                    g_acc = (
                        g_acc
                        + dot16_bf16_fp8(
                            xa0,
                            xa1,
                            xa2,
                            xa3,
                            xb0,
                            xb1,
                            xb2,
                            xb3,
                            g0,
                            g1,
                            g2,
                            g3,
                            Float32(0.0),
                        )
                        * sg
                    )
                    u_acc = (
                        u_acc
                        + dot16_bf16_fp8(
                            xa0,
                            xa1,
                            xa2,
                            xa3,
                            xb0,
                            xb1,
                            xb2,
                            xb3,
                            u0,
                            u1,
                            u2,
                            u3,
                            Float32(0.0),
                        )
                        * su
                    )
            g_sum = warp_reduce_sum_f32(g_acc)
            u_sum = warp_reduce_sum_f32(u_acc)
            if lane_id == Int32(0):
                mid = silu_f32(f32_round_bf16(g_sum)) * f32_round_bf16(u_sum)
                st_global_u16(moe_mid_addr + Int64(r) * Int64(2), f32_to_bf16_u32(mid))
            r = r + Int32(num_blocks * 16)
    else:
        warp_id = tidx >> Int32(5)  # 0..15
        lane_id = tidx & Int32(31)
        sub = warp_id >> Int32(3)  # 0 (gate) or 1 (up)
        sk = warp_id & Int32(7)  # 0..7 (K-slice of 256)
        grp = lane_id >> Int32(2)  # 0..7
        tid = lane_id & Int32(3)  # 0..3

        # 1-warp-per-(gate,up)-row coords (16 warps = 16 rows in tile, ZERO SMEM/sync!)
        k_lane_w = Int64(lane_id) * Int64(16)
        k_lane_x = Int64(lane_id) * Int64(32)
        k_blk_lane = lane_id >> Int32(3)  # 0..3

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
                # Fast path (n_act == 1, ~85-94% of routed experts at M=2/4):
                # 1 warp = 1 (gate, up) row, 512B/warp coalesced, ZERO SMEM/sync!
                row = n_base + warp_id
                wg_row = w_exp + Int64(row) * Int64(w_row_stride) + k_lane_w
                wu_row = wg_row + Int64(moe_inter * w_row_stride)
                x0_base = x_addr + Int64(t0) * Int64(x_row_stride) + k_lane_x
                g_acc = Float32(0.0)
                u_acc = Float32(0.0)
                if cutlass.const_expr(fp8_mode == 1):
                    sc = ld_global_f32(s_exp)
                    for kc in cutlass.range_constexpr(4):
                        kw = Int64(kc * 512)
                        kx = Int64(kc * 1024)
                        xa0, xa1, xa2, xa3 = ld_global_v4(x0_base + kx)
                        xb0, xb1, xb2, xb3 = ld_global_v4(x0_base + kx + Int64(16))
                        g0, g1, g2, g3 = ld_global_v4_nc(wg_row + kw)
                        u0, u1, u2, u3 = ld_global_v4_nc(wu_row + kw)
                        g_acc = dot16_bf16_fp8(
                            xa0,
                            xa1,
                            xa2,
                            xa3,
                            xb0,
                            xb1,
                            xb2,
                            xb3,
                            g0,
                            g1,
                            g2,
                            g3,
                            g_acc,
                        )
                        u_acc = dot16_bf16_fp8(
                            xa0,
                            xa1,
                            xa2,
                            xa3,
                            xb0,
                            xb1,
                            xb2,
                            xb3,
                            u0,
                            u1,
                            u2,
                            u3,
                            u_acc,
                        )
                    g_acc = g_acc * sc
                    u_acc = u_acc * sc
                else:
                    n_blk_g = row >> Int32(7)
                    n_blk_u = Int32(n_blks_shard) + n_blk_g
                    for kc in cutlass.range_constexpr(4):
                        kw = Int64(kc * 512)
                        kx = Int64(kc * 1024)
                        k_blk = Int32(kc * 4) + k_blk_lane
                        sg = ld_global_f32(
                            s_exp + Int64(n_blk_g * Int32(16) + k_blk) * Int64(4)
                        )
                        su = ld_global_f32(
                            s_exp + Int64(n_blk_u * Int32(16) + k_blk) * Int64(4)
                        )
                        xa0, xa1, xa2, xa3 = ld_global_v4(x0_base + kx)
                        xb0, xb1, xb2, xb3 = ld_global_v4(x0_base + kx + Int64(16))
                        g0, g1, g2, g3 = ld_global_v4_nc(wg_row + kw)
                        u0, u1, u2, u3 = ld_global_v4_nc(wu_row + kw)
                        g_acc = (
                            g_acc
                            + dot16_bf16_fp8(
                                xa0,
                                xa1,
                                xa2,
                                xa3,
                                xb0,
                                xb1,
                                xb2,
                                xb3,
                                g0,
                                g1,
                                g2,
                                g3,
                                Float32(0.0),
                            )
                            * sg
                        )
                        u_acc = (
                            u_acc
                            + dot16_bf16_fp8(
                                xa0,
                                xa1,
                                xa2,
                                xa3,
                                xb0,
                                xb1,
                                xb2,
                                xb3,
                                u0,
                                u1,
                                u2,
                                u3,
                                Float32(0.0),
                            )
                            * su
                        )
                g_sum = warp_reduce_sum_f32(g_acc)
                u_sum = warp_reduce_sum_f32(u_acc)
                if lane_id == Int32(0):
                    mid = silu_f32(f32_round_bf16(g_sum)) * f32_round_bf16(u_sum)
                    st_global_u16(
                        moe_mid_addr
                        + (
                            (Int64(slot) * Int64(num_tokens) + Int64(t0))
                            * Int64(moe_inter)
                            + Int64(row)
                        )
                        * Int64(2),
                        f32_to_bf16_u32(mid),
                    )
            else:
                t1 = ctz_u32(rem1)
                rem2 = rem1 & (rem1 - Uint32(1))
                t2 = t0
                has_t2 = Int32(0)
                rem3 = Uint32(0)
                if rem2 != Uint32(0):
                    t2 = ctz_u32(rem2)
                    rem3 = rem2 & (rem2 - Uint32(1))
                    has_t2 = Int32(1)
                t3 = t0
                has_t3 = Int32(0)
                rem4 = Uint32(0)
                if rem3 != Uint32(0):
                    t3 = ctz_u32(rem3)
                    rem4 = rem3 & (rem3 - Uint32(1))
                    has_t3 = Int32(1)
                if rem4 == Uint32(0):
                    # Fast path (2 <= n_act <= 4): 1 warp = 1 (gate, up) row,
                    # 512B/warp coalesced, dequant FP8 ONCE for all tokens,
                    # ZERO SMEM, ZERO sync_threads()!
                    row = n_base + warp_id
                    wg_row = w_exp + Int64(row) * Int64(w_row_stride) + k_lane_w
                    wu_row = wg_row + Int64(moe_inter * w_row_stride)
                    x0_base = x_addr + Int64(t0) * Int64(x_row_stride) + k_lane_x
                    x1_base = x_addr + Int64(t1) * Int64(x_row_stride) + k_lane_x
                    x2_base = x_addr + Int64(t2) * Int64(x_row_stride) + k_lane_x
                    x3_base = x_addr + Int64(t3) * Int64(x_row_stride) + k_lane_x

                    g_acc0 = Float32(0.0)
                    u_acc0 = Float32(0.0)
                    g_acc1 = Float32(0.0)
                    u_acc1 = Float32(0.0)
                    g_acc2 = Float32(0.0)
                    u_acc2 = Float32(0.0)
                    g_acc3 = Float32(0.0)
                    u_acc3 = Float32(0.0)

                    n_blk_g = row >> Int32(7)
                    n_blk_u = Int32(n_blks_shard) + n_blk_g
                    for kc in cutlass.range_constexpr(4):
                        kw = Int64(kc * 512)
                        kx = Int64(kc * 1024)
                        g0, g1, g2, g3 = ld_global_v4_nc(wg_row + kw)
                        u0, u1, u2, u3 = ld_global_v4_nc(wu_row + kw)
                        ga0, ga1 = fp8x4_to_bf16x4(g0)
                        ga2, ga3 = fp8x4_to_bf16x4(g1)
                        gb0, gb1 = fp8x4_to_bf16x4(g2)
                        gb2, gb3 = fp8x4_to_bf16x4(g3)
                        ua0, ua1 = fp8x4_to_bf16x4(u0)
                        ua2, ua3 = fp8x4_to_bf16x4(u1)
                        ub0, ub1 = fp8x4_to_bf16x4(u2)
                        ub2, ub3 = fp8x4_to_bf16x4(u3)

                        xa0, xa1, xa2, xa3 = ld_global_v4(x0_base + kx)
                        xb0, xb1, xb2, xb3 = ld_global_v4(x0_base + kx + Int64(16))
                        dg0 = dot8_bf16(
                            xa0, xa1, xa2, xa3, ga0, ga1, ga2, ga3, Float32(0.0)
                        )
                        dg0 = dot8_bf16(xb0, xb1, xb2, xb3, gb0, gb1, gb2, gb3, dg0)
                        du0 = dot8_bf16(
                            xa0, xa1, xa2, xa3, ua0, ua1, ua2, ua3, Float32(0.0)
                        )
                        du0 = dot8_bf16(xb0, xb1, xb2, xb3, ub0, ub1, ub2, ub3, du0)

                        xa0, xa1, xa2, xa3 = ld_global_v4(x1_base + kx)
                        xb0, xb1, xb2, xb3 = ld_global_v4(x1_base + kx + Int64(16))
                        dg1 = dot8_bf16(
                            xa0, xa1, xa2, xa3, ga0, ga1, ga2, ga3, Float32(0.0)
                        )
                        dg1 = dot8_bf16(xb0, xb1, xb2, xb3, gb0, gb1, gb2, gb3, dg1)
                        du1 = dot8_bf16(
                            xa0, xa1, xa2, xa3, ua0, ua1, ua2, ua3, Float32(0.0)
                        )
                        du1 = dot8_bf16(xb0, xb1, xb2, xb3, ub0, ub1, ub2, ub3, du1)

                        dg2 = Float32(0.0)
                        du2 = Float32(0.0)
                        if has_t2 != Int32(0):
                            xa0, xa1, xa2, xa3 = ld_global_v4(x2_base + kx)
                            xb0, xb1, xb2, xb3 = ld_global_v4(x2_base + kx + Int64(16))
                            dg2 = dot8_bf16(
                                xa0, xa1, xa2, xa3, ga0, ga1, ga2, ga3, Float32(0.0)
                            )
                            dg2 = dot8_bf16(xb0, xb1, xb2, xb3, gb0, gb1, gb2, gb3, dg2)
                            du2 = dot8_bf16(
                                xa0, xa1, xa2, xa3, ua0, ua1, ua2, ua3, Float32(0.0)
                            )
                            du2 = dot8_bf16(xb0, xb1, xb2, xb3, ub0, ub1, ub2, ub3, du2)

                        dg3 = Float32(0.0)
                        du3 = Float32(0.0)
                        if has_t3 != Int32(0):
                            xa0, xa1, xa2, xa3 = ld_global_v4(x3_base + kx)
                            xb0, xb1, xb2, xb3 = ld_global_v4(x3_base + kx + Int64(16))
                            dg3 = dot8_bf16(
                                xa0, xa1, xa2, xa3, ga0, ga1, ga2, ga3, Float32(0.0)
                            )
                            dg3 = dot8_bf16(xb0, xb1, xb2, xb3, gb0, gb1, gb2, gb3, dg3)
                            du3 = dot8_bf16(
                                xa0, xa1, xa2, xa3, ua0, ua1, ua2, ua3, Float32(0.0)
                            )
                            du3 = dot8_bf16(xb0, xb1, xb2, xb3, ub0, ub1, ub2, ub3, du3)

                        if cutlass.const_expr(fp8_mode == 1):
                            g_acc0 = g_acc0 + dg0
                            u_acc0 = u_acc0 + du0
                            g_acc1 = g_acc1 + dg1
                            u_acc1 = u_acc1 + du1
                            g_acc2 = g_acc2 + dg2
                            u_acc2 = u_acc2 + du2
                            g_acc3 = g_acc3 + dg3
                            u_acc3 = u_acc3 + du3
                        else:
                            k_blk = Int32(kc * 4) + k_blk_lane
                            sg = ld_global_f32(
                                s_exp + Int64(n_blk_g * Int32(16) + k_blk) * Int64(4)
                            )
                            su = ld_global_f32(
                                s_exp + Int64(n_blk_u * Int32(16) + k_blk) * Int64(4)
                            )
                            g_acc0 = g_acc0 + dg0 * sg
                            u_acc0 = u_acc0 + du0 * su
                            g_acc1 = g_acc1 + dg1 * sg
                            u_acc1 = u_acc1 + du1 * su
                            g_acc2 = g_acc2 + dg2 * sg
                            u_acc2 = u_acc2 + du2 * su
                            g_acc3 = g_acc3 + dg3 * sg
                            u_acc3 = u_acc3 + du3 * su

                    if cutlass.const_expr(fp8_mode == 1):
                        sc = ld_global_f32(s_exp)
                        g_acc0 = g_acc0 * sc
                        u_acc0 = u_acc0 * sc
                        g_acc1 = g_acc1 * sc
                        u_acc1 = u_acc1 * sc
                        g_acc2 = g_acc2 * sc
                        u_acc2 = u_acc2 * sc
                        g_acc3 = g_acc3 * sc
                        u_acc3 = u_acc3 * sc

                    gs0 = warp_reduce_sum_f32(g_acc0)
                    us0 = warp_reduce_sum_f32(u_acc0)
                    gs1 = warp_reduce_sum_f32(g_acc1)
                    us1 = warp_reduce_sum_f32(u_acc1)
                    gs2 = warp_reduce_sum_f32(g_acc2)
                    us2 = warp_reduce_sum_f32(u_acc2)
                    gs3 = warp_reduce_sum_f32(g_acc3)
                    us3 = warp_reduce_sum_f32(u_acc3)
                    if lane_id == Int32(0):
                        m_slot = Int64(slot) * Int64(num_tokens)
                        mid0 = silu_f32(f32_round_bf16(gs0)) * f32_round_bf16(us0)
                        st_global_u16(
                            moe_mid_addr
                            + ((m_slot + Int64(t0)) * Int64(moe_inter) + Int64(row))
                            * Int64(2),
                            f32_to_bf16_u32(mid0),
                        )
                        mid1 = silu_f32(f32_round_bf16(gs1)) * f32_round_bf16(us1)
                        st_global_u16(
                            moe_mid_addr
                            + ((m_slot + Int64(t1)) * Int64(moe_inter) + Int64(row))
                            * Int64(2),
                            f32_to_bf16_u32(mid1),
                        )
                        if has_t2 != Int32(0):
                            mid2 = silu_f32(f32_round_bf16(gs2)) * f32_round_bf16(us2)
                            st_global_u16(
                                moe_mid_addr
                                + ((m_slot + Int64(t2)) * Int64(moe_inter) + Int64(row))
                                * Int64(2),
                                f32_to_bf16_u32(mid2),
                            )
                        if has_t3 != Int32(0):
                            mid3 = silu_f32(f32_round_bf16(gs3)) * f32_round_bf16(us3)
                            st_global_u16(
                                moe_mid_addr
                                + ((m_slot + Int64(t3)) * Int64(moe_inter) + Int64(row))
                                * Int64(2),
                                f32_to_bf16_u32(mid3),
                            )
                elif cutlass.const_expr(num_tokens > 4):
                    # General path (n_act >= 5): Tensor Core MMA (dequant W once!)
                    has_nt1: cutlass.Constexpr[bool] = num_tokens > 8
                    my_tok = Int32(-1)
                    my_tok1 = Int32(-1)
                    idx = Int32(0)
                    rem = mask
                    while rem != Uint32(0):
                        t = ctz_u32(rem)
                        rem = rem & (rem - Uint32(1))
                        if idx == grp:
                            my_tok = t
                        if cutlass.const_expr(has_nt1):  # noqa: SIM102
                            if idx == (Int32(8) + grp):
                                my_tok1 = t
                        if tidx == Int32(0):
                            smem_i32[idx] = t
                        idx = idx + Int32(1)
                    if tidx == Int32(0):
                        smem_i32[Int32(16)] = idx
                    has_hi_tok = idx > Int32(8)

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
                    d0 = Float32(0.0)
                    d1 = Float32(0.0)
                    d2 = Float32(0.0)
                    d3 = Float32(0.0)
                    xb_base = (
                        x_addr
                        + Int64(my_tok) * Int64(x_row_stride)
                        + Int64(k_base) * Int64(2)
                    )
                    xb_base1 = (
                        x_addr
                        + Int64(my_tok1) * Int64(x_row_stride)
                        + Int64(k_base) * Int64(2)
                    )
                    for kb in cutlass.range_constexpr(2):
                        p0 = Float32(0.0)
                        p1 = Float32(0.0)
                        p2 = Float32(0.0)
                        p3 = Float32(0.0)
                        q0 = Float32(0.0)
                        q1 = Float32(0.0)
                        q2 = Float32(0.0)
                        q3 = Float32(0.0)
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
                            if cutlass.const_expr(has_nt1):  # noqa: SIM102
                                if has_hi_tok:
                                    y00 = Uint32(0)
                                    y01 = Uint32(0)
                                    y02 = Uint32(0)
                                    y03 = Uint32(0)
                                    if my_tok1 >= Int32(0):
                                        y00, y01, y02, y03 = ld_global_v4(
                                            xb_base1 + off_x
                                        )
                                    q0, q1, q2, q3 = mma_m16n8k16_bf16(
                                        a00, b00, a01, b01, y00, y01, q0, q1, q2, q3
                                    )
                                    q0, q1, q2, q3 = mma_m16n8k16_bf16(
                                        a02, b02, a03, b03, y02, y03, q0, q1, q2, q3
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
                            if cutlass.const_expr(has_nt1):  # noqa: SIM102
                                if has_hi_tok:
                                    y00 = Uint32(0)
                                    y01 = Uint32(0)
                                    y02 = Uint32(0)
                                    y03 = Uint32(0)
                                    if my_tok1 >= Int32(0):
                                        y00, y01, y02, y03 = ld_global_v4(
                                            xb_base1 + off_x + Int64(64)
                                        )
                                    q0, q1, q2, q3 = mma_m16n8k16_bf16(
                                        a10, b10, a11, b11, y00, y01, q0, q1, q2, q3
                                    )
                                    q0, q1, q2, q3 = mma_m16n8k16_bf16(
                                        a12, b12, a13, b13, y02, y03, q0, q1, q2, q3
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
                        if cutlass.const_expr(has_nt1):  # noqa: SIM102
                            d0 = d0 + q0 * sc
                            d1 = d1 + q1 * sc
                            d2 = d2 + q2 * sc
                            d3 = d3 + q3 * sc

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
                        if j < smem_i32[Int32(16)]:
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

                    if cutlass.const_expr(has_nt1):  # noqa: SIM102
                        if has_hi_tok:
                            smem_f32[sbase] = d0
                            smem_f32[sbase + Int32(1)] = d1
                            smem_f32[sbase + Int32(2)] = d2
                            smem_f32[sbase + Int32(3)] = d3
                            cute.arch.sync_threads()

                            if tidx < Int32(128):
                                ln = tidx >> Int32(2)
                                el = tidx & Int32(3)
                                j = (
                                    Int32(8)
                                    + (ln & Int32(3)) * Int32(2)
                                    + (el & Int32(1))
                                )
                                if j < smem_i32[Int32(16)]:
                                    real_t = smem_i32[j]
                                    g_sum = Float32(0.0)
                                    u_sum = Float32(0.0)
                                    for w in cutlass.range_constexpr(8):
                                        g_sum = (
                                            g_sum
                                            + smem_f32[
                                                (Int32(w) * Int32(32) + ln) * Int32(4)
                                                + el
                                            ]
                                        )
                                        u_sum = (
                                            u_sum
                                            + smem_f32[
                                                (Int32(8 + w) * Int32(32) + ln)
                                                * Int32(4)
                                                + el
                                            ]
                                        )
                                    mid = silu_f32(
                                        f32_round_bf16(g_sum)
                                    ) * f32_round_bf16(u_sum)
                                    rr = (ln >> Int32(2)) + (
                                        (el >> Int32(1)) * Int32(8)
                                    )
                                    st_global_u16(
                                        moe_mid_addr
                                        + (
                                            (
                                                Int64(slot) * Int64(num_tokens)
                                                + Int64(real_t)
                                            )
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
                t2 = t0
                has_t2 = Int32(0)
                rem3 = Uint32(0)
                if rem2 != Uint32(0):
                    t2 = ctz_u32(rem2)
                    rem3 = rem2 & (rem2 - Uint32(1))
                    has_t2 = Int32(1)
                t3 = t0
                has_t3 = Int32(0)
                rem4 = Uint32(0)
                if rem3 != Uint32(0):
                    t3 = ctz_u32(rem3)
                    rem4 = rem3 & (rem3 - Uint32(1))
                    has_t3 = Int32(1)
                if rem4 == Uint32(0):
                    # Fast path (2 <= n_act <= 4): 512B/warp coalesced,
                    # dequant FP8 ONCE for all active tokens, ZERO SMEM/sync!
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
                    m_slot_base = Int64(slot) * Int64(num_tokens)
                    m0_p = (
                        moe_mid_addr
                        + (m_slot_base + Int64(t0)) * Int64(m_row_stride)
                        + k_byte_m
                    )
                    m0a0, m0a1, m0a2, m0a3 = ld_global_v4(m0_p)
                    m0b0, m0b1, m0b2, m0b3 = ld_global_v4(m0_p + Int64(16))
                    m1_p = (
                        moe_mid_addr
                        + (m_slot_base + Int64(t1)) * Int64(m_row_stride)
                        + k_byte_m
                    )
                    m1a0, m1a1, m1a2, m1a3 = ld_global_v4(m1_p)
                    m1b0, m1b1, m1b2, m1b3 = ld_global_v4(m1_p + Int64(16))

                    m2a0 = Uint32(0)
                    m2a1 = Uint32(0)
                    m2a2 = Uint32(0)
                    m2a3 = Uint32(0)
                    m2b0 = Uint32(0)
                    m2b1 = Uint32(0)
                    m2b2 = Uint32(0)
                    m2b3 = Uint32(0)
                    if has_t2 != Int32(0):
                        m2_p = (
                            moe_mid_addr
                            + (m_slot_base + Int64(t2)) * Int64(m_row_stride)
                            + k_byte_m
                        )
                        m2a0, m2a1, m2a2, m2a3 = ld_global_v4(m2_p)
                        m2b0, m2b1, m2b2, m2b3 = ld_global_v4(m2_p + Int64(16))

                    m3a0 = Uint32(0)
                    m3a1 = Uint32(0)
                    m3a2 = Uint32(0)
                    m3a3 = Uint32(0)
                    m3b0 = Uint32(0)
                    m3b1 = Uint32(0)
                    m3b2 = Uint32(0)
                    m3b3 = Uint32(0)
                    if has_t3 != Int32(0):
                        m3_p = (
                            moe_mid_addr
                            + (m_slot_base + Int64(t3)) * Int64(m_row_stride)
                            + k_byte_m
                        )
                        m3a0, m3a1, m3a2, m3a3 = ld_global_v4(m3_p)
                        m3b0, m3b1, m3b2, m3b3 = ld_global_v4(m3_p + Int64(16))

                    wt0 = ld_global_f32(
                        slot_row_weight_addr + (m_slot_base + Int64(t0)) * Int64(4)
                    )
                    wt1 = ld_global_f32(
                        slot_row_weight_addr + (m_slot_base + Int64(t1)) * Int64(4)
                    )
                    wt2 = ld_global_f32(
                        slot_row_weight_addr + (m_slot_base + Int64(t2)) * Int64(4)
                    )
                    wt3 = ld_global_f32(
                        slot_row_weight_addr + (m_slot_base + Int64(t3)) * Int64(4)
                    )
                    acc0_row = moe_acc_addr + Int64(t0) * Int64(HIDDEN) * Int64(4)
                    acc1_row = moe_acc_addr + Int64(t1) * Int64(HIDDEN) * Int64(4)
                    acc2_row = moe_acc_addr + Int64(t2) * Int64(HIDDEN) * Int64(4)
                    acc3_row = moe_acc_addr + Int64(t3) * Int64(HIDDEN) * Int64(4)
                    w_row0 = w2_exp + Int64(c0_col) * Int64(w_row_stride) + k_byte_w

                    for rr in cutlass.range_constexpr(rows_per_grp_g):
                        w0, w1, w2, w3 = ld_global_v4_nc(
                            w_row0 + Int64(rr * w_row_stride)
                        )
                        wa0, wa1 = fp8x4_to_bf16x4(w0)
                        wa2, wa3 = fp8x4_to_bf16x4(w1)
                        wb0, wb1 = fp8x4_to_bf16x4(w2)
                        wb2, wb3 = fp8x4_to_bf16x4(w3)

                        p0 = (
                            dot8_bf16(
                                m0b0,
                                m0b1,
                                m0b2,
                                m0b3,
                                wb0,
                                wb1,
                                wb2,
                                wb3,
                                dot8_bf16(
                                    m0a0,
                                    m0a1,
                                    m0a2,
                                    m0a3,
                                    wa0,
                                    wa1,
                                    wa2,
                                    wa3,
                                    Float32(0.0),
                                ),
                            )
                            * sc
                        )
                        p1 = (
                            dot8_bf16(
                                m1b0,
                                m1b1,
                                m1b2,
                                m1b3,
                                wb0,
                                wb1,
                                wb2,
                                wb3,
                                dot8_bf16(
                                    m1a0,
                                    m1a1,
                                    m1a2,
                                    m1a3,
                                    wa0,
                                    wa1,
                                    wa2,
                                    wa3,
                                    Float32(0.0),
                                ),
                            )
                            * sc
                        )
                        p2 = Float32(0.0)
                        if has_t2 != Int32(0):
                            p2 = (
                                dot8_bf16(
                                    m2b0,
                                    m2b1,
                                    m2b2,
                                    m2b3,
                                    wb0,
                                    wb1,
                                    wb2,
                                    wb3,
                                    dot8_bf16(
                                        m2a0,
                                        m2a1,
                                        m2a2,
                                        m2a3,
                                        wa0,
                                        wa1,
                                        wa2,
                                        wa3,
                                        Float32(0.0),
                                    ),
                                )
                                * sc
                            )
                        p3 = Float32(0.0)
                        if has_t3 != Int32(0):
                            p3 = (
                                dot8_bf16(
                                    m3b0,
                                    m3b1,
                                    m3b2,
                                    m3b3,
                                    wb0,
                                    wb1,
                                    wb2,
                                    wb3,
                                    dot8_bf16(
                                        m3a0,
                                        m3a1,
                                        m3a2,
                                        m3a3,
                                        wa0,
                                        wa1,
                                        wa2,
                                        wa3,
                                        Float32(0.0),
                                    ),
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
                            col_byte = Int64(c0_col + Int32(rr)) * Int64(4)
                            red_add_global_f32(acc0_row + col_byte, wt0 * p0)
                            red_add_global_f32(acc1_row + col_byte, wt1 * p1)
                            if has_t2 != Int32(0):
                                red_add_global_f32(acc2_row + col_byte, wt2 * p2)
                            if has_t3 != Int32(0):
                                red_add_global_f32(acc3_row + col_byte, wt3 * p3)
                elif cutlass.const_expr(num_tokens > 4):
                    # General path (n_act >= 5): Tensor Core MMA (dequant W once!)
                    has_nt1: cutlass.Constexpr[bool] = num_tokens > 8
                    my_tok = Int32(-1)
                    my_tok1 = Int32(-1)
                    idx = Int32(0)
                    rem = mask
                    while rem != Uint32(0):
                        t = ctz_u32(rem)
                        rem = rem & (rem - Uint32(1))
                        if idx == grp:
                            my_tok = t
                        if cutlass.const_expr(has_nt1):  # noqa: SIM102
                            if idx == (Int32(8) + grp):
                                my_tok1 = t
                        if tidx == Int32(0):
                            smem_i32[idx] = t
                        idx = idx + Int32(1)
                    if tidx == Int32(0):
                        smem_i32[Int32(16)] = idx
                    has_hi_tok = idx > Int32(8)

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
                    mb_base1 = (
                        moe_mid_addr
                        + (Int64(slot) * Int64(num_tokens) + Int64(my_tok1))
                        * Int64(m_row_stride)
                        + Int64(k_base) * Int64(2)
                    )
                    c0 = Float32(0.0)
                    c1 = Float32(0.0)
                    c2 = Float32(0.0)
                    c3 = Float32(0.0)
                    d0 = Float32(0.0)
                    d1 = Float32(0.0)
                    d2 = Float32(0.0)
                    d3 = Float32(0.0)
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
                        if cutlass.const_expr(has_nt1):  # noqa: SIM102
                            if has_hi_tok:
                                y00 = Uint32(0)
                                y01 = Uint32(0)
                                y02 = Uint32(0)
                                y03 = Uint32(0)
                                if my_tok1 >= Int32(0):
                                    y00, y01, y02, y03 = ld_global_v4(mb_base1 + off_x)
                                d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                    a00, b00, a01, b01, y00, y01, d0, d1, d2, d3
                                )
                                d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                    a02, b02, a03, b03, y02, y03, d0, d1, d2, d3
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
                        if cutlass.const_expr(has_nt1):  # noqa: SIM102
                            if has_hi_tok:
                                y00 = Uint32(0)
                                y01 = Uint32(0)
                                y02 = Uint32(0)
                                y03 = Uint32(0)
                                if my_tok1 >= Int32(0):
                                    y00, y01, y02, y03 = ld_global_v4(
                                        mb_base1 + off_x + Int64(64)
                                    )
                                d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                    a10, b10, a11, b11, y00, y01, d0, d1, d2, d3
                                )
                                d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                    a12, b12, a13, b13, y02, y03, d0, d1, d2, d3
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
                    if cutlass.const_expr(has_nt1):  # noqa: SIM102
                        d0 = d0 * sc
                        d1 = d1 * sc
                        d2 = d2 * sc
                        d3 = d3 * sc

                    if cutlass.const_expr(sk_warps == 1):
                        cute.arch.sync_threads()
                        j0 = tid * Int32(2)
                        j1 = j0 + Int32(1)
                        n_act = smem_i32[Int32(16)]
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
                        if cutlass.const_expr(has_nt1):  # noqa: SIM102
                            if has_hi_tok:
                                j2 = Int32(8) + j0
                                j3 = Int32(8) + j1
                                if j2 < n_act:
                                    rt0 = smem_i32[j2]
                                    wt0 = ld_global_f32(
                                        slot_row_weight_addr
                                        + (Int64(slot) * Int64(num_tokens) + Int64(rt0))
                                        * Int64(4)
                                    )
                                    red_add_global_f32(
                                        moe_acc_addr
                                        + (Int64(rt0) * Int64(HIDDEN) + Int64(col0))
                                        * Int64(4),
                                        wt0 * d0,
                                    )
                                    red_add_global_f32(
                                        moe_acc_addr
                                        + (
                                            Int64(rt0) * Int64(HIDDEN)
                                            + Int64(col0 + Int32(8))
                                        )
                                        * Int64(4),
                                        wt0 * d2,
                                    )
                                if j3 < n_act:
                                    rt1 = smem_i32[j3]
                                    wt1 = ld_global_f32(
                                        slot_row_weight_addr
                                        + (Int64(slot) * Int64(num_tokens) + Int64(rt1))
                                        * Int64(4)
                                    )
                                    red_add_global_f32(
                                        moe_acc_addr
                                        + (Int64(rt1) * Int64(HIDDEN) + Int64(col0))
                                        * Int64(4),
                                        wt1 * d1,
                                    )
                                    red_add_global_f32(
                                        moe_acc_addr
                                        + (
                                            Int64(rt1) * Int64(HIDDEN)
                                            + Int64(col0 + Int32(8))
                                        )
                                        * Int64(4),
                                        wt1 * d3,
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
                            if j < smem_i32[Int32(16)]:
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

                        if cutlass.const_expr(has_nt1):  # noqa: SIM102
                            if has_hi_tok:
                                smem_f32[sbase] = d0
                                smem_f32[sbase + Int32(1)] = d1
                                smem_f32[sbase + Int32(2)] = d2
                                smem_f32[sbase + Int32(3)] = d3
                                cute.arch.sync_threads()

                                for p_i in cutlass.range_constexpr(passes):
                                    rt_out = Int32(p_i * 4) + (tidx >> Int32(7))
                                    ln = (tidx >> Int32(2)) & Int32(31)
                                    el = tidx & Int32(3)
                                    j = (
                                        Int32(8)
                                        + (ln & Int32(3)) * Int32(2)
                                        + (el & Int32(1))
                                    )
                                    if j < smem_i32[Int32(16)]:
                                        real_t = smem_i32[j]
                                        w_tok = ld_global_f32(
                                            slot_row_weight_addr
                                            + (
                                                Int64(slot) * Int64(num_tokens)
                                                + Int64(real_t)
                                            )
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
                                            + (
                                                Int64(real_t) * Int64(HIDDEN)
                                                + Int64(out_col)
                                            )
                                            * Int64(4),
                                            w_tok * v,
                                        )
                                cute.arch.sync_threads()
            task = task + Int32(num_blocks)
