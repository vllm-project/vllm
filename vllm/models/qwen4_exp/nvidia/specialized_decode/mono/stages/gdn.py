# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent SM90 CuTe-DSL Gated DeltaNet (GDN) stage for Qwen4-35B-A3B.

Fuses an entire GDN attention sublayer inside a persistent multi-CTA launch:
  1. Fused `in_proj_qkvz` [12288, 2048] + `in_proj_ba` [64, 2048] (zero aux stream)
  2. In-place `causal_conv1d_update` + SiLU on `qkv [T, 8192]` with in-place
     rolling of vLLM's `conv_state` (supports both decode L=1 and MTP verify L=2..4)
  3. Register-resident GDN Recurrence + Q/K L2-norm + Softplus/Exp/Sigmoid gating
     + in-place `ssm_state` update + FUSED `RMSNormGated(o, z)` (zero extra barrier!)
  4. `out_proj` [2048, 4096] -> `blk_out [T, 2048]`.
"""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, Uint64

from ..config import (
    EPS,
    GDN_CONV_DIM,
    GDN_DK,
    GDN_DV,
    GDN_HV,
    GDN_KEY_DIM,
    GDN_QKVZ,
    GDN_VAL_DIM,
    HIDDEN,
)
from ..sync import (
    bf16_u32_to_f32,
    bf16x2_to_f32x2,
    dot8_bf16,
    dot16_bf16_fp8,
    f32_round_bf16,
    f32_to_bf16_u32,
    f32x2_to_bf16x2,
    fp8x4_to_bf16x4,
    grid_barrier,
    ld_global_f32,
    ld_global_i32,
    ld_global_u16,
    ld_global_v2_nc,
    ld_global_v4,
    ld_global_v4_nc,
    mma_m16n8k16_bf16,
    sigmoid_f32,
    silu_f32,
    st_global_f32,
    st_global_u16,
    st_global_v4,
    warp_reduce_sum_f32,
)

GDN_BA_DIM = 2 * GDN_HV  # 64
GDN_IN_TOTAL = GDN_QKVZ + GDN_BA_DIM  # 12352
GDN_SCALE = 1.0 / (GDN_DK**0.5)  # 1 / sqrt(128) = 0.0883883476
_ZERO_I64 = Int64(0)


@cute.jit
def stage_gdn_in_proj(
    x_addr: Int64,
    w_qkvz_addr: Int64,
    w_ba_addr: Int64,
    qkvz_addr: Int64,
    ba_addr: Int64,
    smem_f32: cute.Tensor,
    bidx: Int32,
    tidx: Int32,
    num_tokens: cutlass.Constexpr[int],
    num_blocks: cutlass.Constexpr[int],
    tp_size: cutlass.Constexpr[int] = 1,
    s_qkvz_addr: Int64 = _ZERO_I64,
    s_ba_addr: Int64 = _ZERO_I64,
    fp8_mode: cutlass.Constexpr[int] = 0,
) -> None:
    """Fused `in_proj_qkvz` [12288/TP, 2048] + `in_proj_ba` [64/TP, 2048].

    Supports BF16 (`fp8_mode == 0`), per-tensor FP8 (`fp8_mode == 1`), and
    block-128x128 FP8 (`fp8_mode == 2`) strictly in-place:
      - `M == 1`: contiguous-row streaming GEMV (512B/warp bursts; 16 FP8/thr)
      - `M >= 2`: 128-bit coalesced permuted-K `mma_m16n8k16_bf16` Tensor Core
    """
    row_stride: cutlass.Constexpr[int] = HIDDEN * 2  # 4096 bytes (BF16)
    w_row_stride: cutlass.Constexpr[int] = (
        HIDDEN if fp8_mode != 0 else HIDDEN * 2
    )  # 2048B (FP8) or 4096B (BF16)
    gdn_qkvz: cutlass.Constexpr[int] = GDN_QKVZ // tp_size
    gdn_ba_dim: cutlass.Constexpr[int] = GDN_BA_DIM // tp_size
    gdn_in_total: cutlass.Constexpr[int] = gdn_qkvz + gdn_ba_dim

    if cutlass.const_expr(num_tokens == 1):
        if cutlass.const_expr(fp8_mode == 0):
            sub = tidx >> Int32(8)
            sub_tidx = tidx & Int32(255)
            sub_warp = sub_tidx >> Int32(5)
            lane_id = tidx & Int32(31)
            k_byte = Int64(sub_tidx) * Int64(16)

            x0, x1, x2, x3 = ld_global_v4(x_addr + k_byte)

            total_tasks: cutlass.Constexpr[int] = gdn_in_total // 8
            task = bidx
            while task < Int32(total_tasks):
                row_base = task * Int32(8) + sub * Int32(4)
                w_base = w_qkvz_addr + Int64(row_base) * Int64(row_stride) + k_byte
                if row_base >= Int32(gdn_qkvz):
                    w_base = (
                        w_ba_addr
                        + Int64(row_base - Int32(gdn_qkvz)) * Int64(row_stride)
                        + k_byte
                    )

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
                    out_row = task * Int32(8) + tidx
                    if out_row < Int32(gdn_qkvz):
                        st_global_u16(
                            qkvz_addr + Int64(out_row) * Int64(2), f32_to_bf16_u32(tot)
                        )
                    else:
                        st_global_u16(
                            ba_addr + Int64(out_row - Int32(gdn_qkvz)) * Int64(2),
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

            total_tasks: cutlass.Constexpr[int] = (gdn_in_total + 15) // 16
            task = bidx
            while task < Int32(total_tasks):
                row_base = task * Int32(16) + grp * Int32(4)
                if row_base < Int32(gdn_in_total):
                    local_row = row_base
                    w_src = w_qkvz_addr
                    s_src = s_qkvz_addr
                    if row_base >= Int32(gdn_qkvz):
                        local_row = row_base - Int32(gdn_qkvz)
                        w_src = w_ba_addr
                        s_src = s_ba_addr

                    sc = Float32(1.0)
                    if cutlass.const_expr(fp8_mode == 1):
                        sc = ld_global_f32(s_src)
                    else:
                        sc = ld_global_f32(
                            s_src
                            + Int64((local_row >> Int32(7)) * Int32(16) + k_blk)
                            * Int64(4)
                        )

                    w_base = w_src + Int64(local_row) * Int64(w_row_stride) + k_byte_w
                    w00, w01, w02, w03 = ld_global_v4_nc(w_base)
                    w10, w11, w12, w13 = ld_global_v4_nc(w_base + Int64(w_row_stride))
                    w20, w21, w22, w23 = ld_global_v4_nc(
                        w_base + Int64(2 * w_row_stride)
                    )
                    w30, w31, w32, w33 = ld_global_v4_nc(
                        w_base + Int64(3 * w_row_stride)
                    )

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
                    out_row = task * Int32(16) + tidx
                    if out_row < Int32(gdn_in_total):
                        sbase = tidx * Int32(4)
                        tot = (
                            smem_f32[sbase]
                            + smem_f32[sbase + Int32(1)]
                            + smem_f32[sbase + Int32(2)]
                            + smem_f32[sbase + Int32(3)]
                        )
                        if out_row < Int32(gdn_qkvz):
                            st_global_u16(
                                qkvz_addr + Int64(out_row) * Int64(2),
                                f32_to_bf16_u32(tot),
                            )
                        else:
                            st_global_u16(
                                ba_addr + Int64(out_row - Int32(gdn_qkvz)) * Int64(2),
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

        total_tasks: cutlass.Constexpr[int] = (gdn_in_total + 15) // 16
        qkvz_tasks: cutlass.Constexpr[int] = gdn_qkvz // 16

        task = bidx
        while task < Int32(total_tasks):
            row_base = task * Int32(16)
            w_src = w_qkvz_addr
            s_src = s_qkvz_addr
            local_row_base = row_base
            local_row0 = row_base + grp
            has_hi8 = Int32(1)
            if task >= Int32(qkvz_tasks):
                w_src = w_ba_addr
                s_src = s_ba_addr
                local_row_base = row_base - Int32(gdn_qkvz)
                local_row0 = local_row_base + grp
                if cutlass.const_expr(gdn_ba_dim < 16):
                    has_hi8 = Int32(0)

            w_elem_bytes: cutlass.Constexpr[int] = 1 if fp8_mode != 0 else 2
            w0_p = (
                w_src
                + Int64(local_row0) * Int64(w_row_stride)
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
                    b00 = Uint32(0)
                    b01 = Uint32(0)
                    b02 = Uint32(0)
                    b03 = Uint32(0)
                    b10 = Uint32(0)
                    b11 = Uint32(0)
                    b12 = Uint32(0)
                    b13 = Uint32(0)
                    if has_hi8 != Int32(0):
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
                    b00 = Uint32(0)
                    b01 = Uint32(0)
                    b02 = Uint32(0)
                    b03 = Uint32(0)
                    b10 = Uint32(0)
                    b11 = Uint32(0)
                    b12 = Uint32(0)
                    b13 = Uint32(0)
                    if has_hi8 != Int32(0):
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
                    sc = ld_global_f32(s_src)
                else:
                    sc = ld_global_f32(
                        s_src
                        + Int64((local_row_base >> Int32(7)) * Int32(16) + warp_id)
                        * Int64(4)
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
                if (out_t < Int32(num_tokens)) and (out_row < Int32(gdn_in_total)):
                    tot = Float32(0.0)
                    for w in cutlass.range_constexpr(16):
                        tot = (
                            tot + smem_f32[(Int32(w) * Int32(32) + ln) * Int32(4) + el]
                        )
                    if task < Int32(qkvz_tasks):
                        st_global_u16(
                            qkvz_addr
                            + (Int64(out_t) * Int64(gdn_qkvz) + Int64(out_row))
                            * Int64(2),
                            f32_to_bf16_u32(tot),
                        )
                    else:
                        st_global_u16(
                            ba_addr
                            + (
                                Int64(out_t) * Int64(gdn_ba_dim)
                                + Int64(out_row - Int32(gdn_qkvz))
                            )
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
                    if (out_t < Int32(num_tokens)) and (out_row < Int32(gdn_in_total)):
                        tot = Float32(0.0)
                        for w in cutlass.range_constexpr(16):
                            tot = (
                                tot
                                + smem_f32[(Int32(w) * Int32(32) + ln) * Int32(4) + el]
                            )
                        if task < Int32(qkvz_tasks):
                            st_global_u16(
                                qkvz_addr
                                + (Int64(out_t) * Int64(gdn_qkvz) + Int64(out_row))
                                * Int64(2),
                                f32_to_bf16_u32(tot),
                            )
                        else:
                            st_global_u16(
                                ba_addr
                                + (
                                    Int64(out_t) * Int64(gdn_ba_dim)
                                    + Int64(out_row - Int32(gdn_qkvz))
                                )
                                * Int64(2),
                                f32_to_bf16_u32(tot),
                            )
                cute.arch.sync_threads()
            task = task + Int32(num_blocks)


@cute.jit
def stage_gdn_conv1d(
    qkvz_addr: Int64,
    conv_w_addr: Int64,
    conv_state_addr: Int64,
    state_indices_addr: Int64,
    num_accepted_addr: Int64,
    bidx: Int32,
    tidx: Int32,
    nreq: cutlass.Constexpr[int],
    ntok: cutlass.Constexpr[int],
    num_blocks: cutlass.Constexpr[int],
    conv_slot_stride: cutlass.Constexpr[int],
    conv_ch_stride: cutlass.Constexpr[int],
    conv_win_stride: cutlass.Constexpr[int],
    sidx_row_stride: cutlass.Constexpr[int],
    is_spec: cutlass.Constexpr[bool],
    tp_size: cutlass.Constexpr[int] = 1,
) -> None:
    """In-place causal conv1d (K=4) + SiLU on `qkvz[:, :8192/TP]` and state roll."""
    gdn_conv_dim: cutlass.Constexpr[int] = GDN_CONV_DIM // tp_size
    gdn_qkvz: cutlass.Constexpr[int] = GDN_QKVZ // tp_size
    ch_tiles: cutlass.Constexpr[int] = gdn_conv_dim // 512  # 16, 8, 4, 2
    total_tasks: cutlass.Constexpr[int] = nreq * ch_tiles
    ws_bytes: cutlass.Constexpr[int] = conv_win_stride * 2

    task = bidx
    while task < Int32(total_tasks):
        r = task // Int32(ch_tiles)
        ch = (task % Int32(ch_tiles)) * Int32(512) + tidx

        slot = ld_global_i32(
            state_indices_addr + Int64(r) * Int64(sidx_row_stride) * Int64(4)
        )
        if slot > Int32(0):
            w_ptr = conv_w_addr + Int64(ch) * Int64(8)
            w0 = bf16_u32_to_f32(ld_global_u16(w_ptr))
            w1 = bf16_u32_to_f32(ld_global_u16(w_ptr + Int64(2)))
            w2 = bf16_u32_to_f32(ld_global_u16(w_ptr + Int64(4)))
            w3 = bf16_u32_to_f32(ld_global_u16(w_ptr + Int64(6)))

            win_off = Int32(0)
            if cutlass.const_expr(is_spec):
                win_off = ld_global_i32(
                    num_accepted_addr + Int64(r) * Int64(4)
                ) - Int32(1)

            cs_base = conv_state_addr + (
                Int64(slot) * Int64(conv_slot_stride)
                + Int64(ch) * Int64(conv_ch_stride)
            ) * Int64(2)

            h0 = bf16_u32_to_f32(
                ld_global_u16(cs_base + Int64(win_off) * Int64(ws_bytes))
            )
            h1 = bf16_u32_to_f32(
                ld_global_u16(cs_base + Int64(win_off + Int32(1)) * Int64(ws_bytes))
            )
            h2 = bf16_u32_to_f32(
                ld_global_u16(cs_base + Int64(win_off + Int32(2)) * Int64(ws_bytes))
            )

            if cutlass.const_expr(is_spec):
                st_global_u16(cs_base, f32_to_bf16_u32(h1))
                st_global_u16(cs_base + Int64(ws_bytes), f32_to_bf16_u32(h2))

            for step in cutlass.range_constexpr(ntok):
                t = r * Int32(ntok) + Int32(step)
                qkv_ptr = qkvz_addr + (Int64(t) * Int64(gdn_qkvz) + Int64(ch)) * Int64(
                    2
                )
                x_u16 = ld_global_u16(qkv_ptr)
                x_val = bf16_u32_to_f32(x_u16)

                acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x_val
                out_val = silu_f32(acc)
                st_global_u16(qkv_ptr, f32_to_bf16_u32(out_val))

                if cutlass.const_expr(is_spec):
                    st_global_u16(cs_base + Int64(2 + step) * Int64(ws_bytes), x_u16)
                h0 = h1
                h1 = h2
                h2 = x_val

            if cutlass.const_expr(not is_spec):
                st_global_u16(cs_base, f32_to_bf16_u32(h0))
                st_global_u16(cs_base + Int64(ws_bytes), f32_to_bf16_u32(h1))
                st_global_u16(cs_base + Int64(2 * ws_bytes), f32_to_bf16_u32(h2))

        task = task + Int32(num_blocks)


@cute.jit
def stage_gdn_recurrent_norm(
    qkvz_addr: Int64,
    ba_addr: Int64,
    a_log_addr: Int64,
    dt_bias_addr: Int64,
    norm_w_addr: Int64,
    ssm_state_addr: Int64,
    state_indices_addr: Int64,
    num_accepted_addr: Int64,
    gdn_out_addr: Int64,
    smem_f32: cute.Tensor,
    bidx: Int32,
    tidx: Int32,
    nreq: cutlass.Constexpr[int],
    ntok: cutlass.Constexpr[int],
    num_blocks: cutlass.Constexpr[int],
    ssm_slot_stride: cutlass.Constexpr[int],
    sidx_row_stride: cutlass.Constexpr[int],
    ssm_bf16: cutlass.Constexpr[bool],
    is_spec: cutlass.Constexpr[bool],
    gate_sigmoid: cutlass.Constexpr[bool],
    tp_size: cutlass.Constexpr[int] = 1,
) -> None:
    """Register-resident GDN recurrence + `ssm_state` update + fused RMSNormGated."""
    gdn_hv: cutlass.Constexpr[int] = GDN_HV // tp_size
    gdn_key_dim: cutlass.Constexpr[int] = GDN_KEY_DIM // tp_size
    gdn_val_dim: cutlass.Constexpr[int] = GDN_VAL_DIM // tp_size
    gdn_conv_dim: cutlass.Constexpr[int] = GDN_CONV_DIM // tp_size
    gdn_qkvz: cutlass.Constexpr[int] = GDN_QKVZ // tp_size
    gdn_ba_dim: cutlass.Constexpr[int] = GDN_BA_DIM // tp_size

    v_row = tidx >> Int32(2)  # 0..127
    kl = tidx & Int32(3)  # 0..3 (each owns 32 K elements: kl*32 .. kl*32+31)
    warp_id = tidx >> Int32(5)  # 0..15
    lane_id = tidx & Int32(31)

    h_reg = cute.make_rmem_tensor((32,), Float32)

    total_tasks: cutlass.Constexpr[int] = nreq * gdn_hv
    task = bidx
    while task < Int32(total_tasks):
        r = task // Int32(gdn_hv)
        hv = task % Int32(gdn_hv)
        hk = hv >> Int32(1)  # HV/HK = 2 preserved for TP=1,2,4,8

        init_step = Int32(0)
        if cutlass.const_expr(is_spec):
            init_step = ld_global_i32(num_accepted_addr + Int64(r) * Int64(4)) - Int32(
                1
            )
        init_slot = ld_global_i32(
            state_indices_addr
            + (Int64(r) * Int64(sidx_row_stride) + Int64(init_step)) * Int64(4)
        )

        if init_slot > Int32(0):
            # 1. Load H[v_row, kl*32 .. kl*32+31] into registers
            h_elem_base = (
                Int64(init_slot) * Int64(ssm_slot_stride)
                + Int64(hv) * Int64(GDN_DV * GDN_DK)
                + Int64(v_row) * Int64(GDN_DK)
                + Int64(kl * Int32(32))
            )
            if cutlass.const_expr(ssm_bf16):
                h_ptr = ssm_state_addr + h_elem_base * Int64(2)
                for c in cutlass.range_constexpr(4):
                    w0, w1, w2, w3 = ld_global_v4(h_ptr + Int64(c * 16))
                    f0, f1 = bf16x2_to_f32x2(w0)
                    f2, f3 = bf16x2_to_f32x2(w1)
                    f4, f5 = bf16x2_to_f32x2(w2)
                    f6, f7 = bf16x2_to_f32x2(w3)
                    h_reg[c * 8 + 0] = f0
                    h_reg[c * 8 + 1] = f1
                    h_reg[c * 8 + 2] = f2
                    h_reg[c * 8 + 3] = f3
                    h_reg[c * 8 + 4] = f4
                    h_reg[c * 8 + 5] = f5
                    h_reg[c * 8 + 6] = f6
                    h_reg[c * 8 + 7] = f7
            else:
                h_ptr = ssm_state_addr + h_elem_base * Int64(4)
                for i in cutlass.range_constexpr(32):
                    h_reg[i] = ld_global_f32(h_ptr + Int64(i * 4))

            a_log_val = ld_global_f32(a_log_addr + Int64(hv) * Int64(4))
            neg_exp_a = -cute.math.exp(a_log_val)
            dt_bias_val = ld_global_f32(dt_bias_addr + Int64(hv) * Int64(4))

            # 2. Step through ntok tokens of request `r`
            for step in cutlass.range_constexpr(ntok):
                t = r * Int32(ntok) + Int32(step)
                qkvz_row = qkvz_addr + Int64(t) * Int64(gdn_qkvz) * Int64(2)

                if tidx < Int32(128):
                    qv = bf16_u32_to_f32(
                        ld_global_u16(
                            qkvz_row
                            + (Int64(hk * Int32(GDN_DK)) + Int64(tidx)) * Int64(2)
                        )
                    )
                    smem_f32[tidx] = qv
                    q_sq = warp_reduce_sum_f32(qv * qv)
                    if lane_id == Int32(0):
                        smem_f32[Int32(384) + warp_id] = q_sq
                elif tidx < Int32(256):
                    ki = tidx - Int32(128)
                    kv = bf16_u32_to_f32(
                        ld_global_u16(
                            qkvz_row
                            + (
                                Int64(gdn_key_dim)
                                + Int64(hk * Int32(GDN_DK))
                                + Int64(ki)
                            )
                            * Int64(2)
                        )
                    )
                    smem_f32[Int32(128) + ki] = kv
                    k_sq = warp_reduce_sum_f32(kv * kv)
                    if lane_id == Int32(0):
                        smem_f32[Int32(384) + warp_id] = k_sq
                cute.arch.sync_threads()

                if tidx == Int32(0):
                    qs = smem_f32[384] + smem_f32[385] + smem_f32[386] + smem_f32[387]
                    ks = smem_f32[388] + smem_f32[389] + smem_f32[390] + smem_f32[391]
                    smem_f32[392] = cute.math.rsqrt(
                        qs + Float32(EPS), approx=False
                    ) * Float32(GDN_SCALE)
                    smem_f32[393] = cute.math.rsqrt(ks + Float32(EPS), approx=False)

                    ba_row = ba_addr + Int64(t) * Int64(gdn_ba_dim) * Int64(2)
                    b_val = bf16_u32_to_f32(
                        ld_global_u16(ba_row + Int64(hv) * Int64(2))
                    )
                    a_val = bf16_u32_to_f32(
                        ld_global_u16(ba_row + Int64(gdn_hv + hv) * Int64(2))
                    )
                    x_sp = a_val + dt_bias_val
                    sp = x_sp
                    if x_sp <= Float32(20.0):
                        sp = cute.math.log(Float32(1.0) + cute.math.exp(x_sp))
                    smem_f32[400] = cute.math.exp(neg_exp_a * sp)
                    smem_f32[401] = sigmoid_f32(b_val)
                cute.arch.sync_threads()

                if tidx < Int32(128):
                    smem_f32[tidx] = smem_f32[tidx] * smem_f32[392]
                elif tidx < Int32(256):
                    smem_f32[tidx] = smem_f32[tidx] * smem_f32[393]
                cute.arch.sync_threads()

                decay = smem_f32[400]
                beta = smem_f32[401]

                k_base = Int32(128) + kl * Int32(32)
                hk_part = Float32(0.0)
                for i in cutlass.range_constexpr(32):
                    hv_i = h_reg[i] * decay
                    h_reg[i] = hv_i
                    hk_part = hk_part + hv_i * smem_f32[k_base + Int32(i)]

                hk_sum = hk_part + cute.arch.shuffle_sync_bfly(hk_part, offset=2)
                hk_sum = hk_sum + cute.arch.shuffle_sync_bfly(hk_sum, offset=1)

                v_val = bf16_u32_to_f32(
                    ld_global_u16(
                        qkvz_row
                        + (Int64(2 * gdn_key_dim) + Int64(hv * Int32(GDN_DV) + v_row))
                        * Int64(2)
                    )
                )
                v_err = (v_val - hk_sum) * beta

                q_base = kl * Int32(32)
                o_part = Float32(0.0)
                for i in cutlass.range_constexpr(32):
                    hv_new = h_reg[i] + v_err * smem_f32[k_base + Int32(i)]
                    h_reg[i] = hv_new
                    o_part = o_part + hv_new * smem_f32[q_base + Int32(i)]

                o_sum = o_part + cute.arch.shuffle_sync_bfly(o_part, offset=2)
                o_sum = o_sum + cute.arch.shuffle_sync_bfly(o_sum, offset=1)

                final_slot = init_slot
                if cutlass.const_expr(is_spec):
                    final_slot = ld_global_i32(
                        state_indices_addr
                        + (Int64(r) * Int64(sidx_row_stride) + Int64(step)) * Int64(4)
                    )
                if final_slot > Int32(0):
                    ht_elem_base = (
                        Int64(final_slot) * Int64(ssm_slot_stride)
                        + Int64(hv) * Int64(GDN_DV * GDN_DK)
                        + Int64(v_row) * Int64(GDN_DK)
                        + Int64(kl * Int32(32))
                    )
                    if cutlass.const_expr(ssm_bf16):
                        ht_ptr = ssm_state_addr + ht_elem_base * Int64(2)
                        for c in cutlass.range_constexpr(4):
                            st_global_v4(
                                ht_ptr + Int64(c * 16),
                                f32x2_to_bf16x2(h_reg[c * 8 + 0], h_reg[c * 8 + 1]),
                                f32x2_to_bf16x2(h_reg[c * 8 + 2], h_reg[c * 8 + 3]),
                                f32x2_to_bf16x2(h_reg[c * 8 + 4], h_reg[c * 8 + 5]),
                                f32x2_to_bf16x2(h_reg[c * 8 + 6], h_reg[c * 8 + 7]),
                            )
                    else:
                        ht_ptr = ssm_state_addr + ht_elem_base * Int64(4)
                        for i in cutlass.range_constexpr(32):
                            st_global_f32(ht_ptr + Int64(i * 4), h_reg[i])

                if kl == Int32(0):
                    smem_f32[Int32(256) + v_row] = f32_round_bf16(o_sum)
                cute.arch.sync_threads()

                if tidx < Int32(128):
                    ov = smem_f32[Int32(256) + tidx]
                    osq = warp_reduce_sum_f32(ov * ov)
                    if lane_id == Int32(0):
                        smem_f32[Int32(384) + warp_id] = osq
                cute.arch.sync_threads()

                if tidx == Int32(0):
                    oss = smem_f32[384] + smem_f32[385] + smem_f32[386] + smem_f32[387]
                    smem_f32[402] = cute.math.rsqrt(
                        oss * Float32(1.0 / GDN_DV) + Float32(EPS), approx=False
                    )
                cute.arch.sync_threads()

                if tidx < Int32(128):
                    ov = smem_f32[Int32(256) + tidx]
                    nw = ld_global_f32(norm_w_addr + Int64(tidx) * Int64(4))
                    z_val = bf16_u32_to_f32(
                        ld_global_u16(
                            qkvz_row
                            + (
                                Int64(gdn_conv_dim)
                                + Int64(hv * Int32(GDN_DV))
                                + Int64(tidx)
                            )
                            * Int64(2)
                        )
                    )
                    if cutlass.const_expr(gate_sigmoid):
                        g_val = sigmoid_f32(z_val)
                    else:
                        g_val = silu_f32(z_val)
                    normed = ov * smem_f32[402] * nw * g_val
                    st_global_u16(
                        gdn_out_addr
                        + (
                            Int64(t) * Int64(gdn_val_dim)
                            + Int64(hv * Int32(GDN_DV))
                            + Int64(tidx)
                        )
                        * Int64(2),
                        f32_to_bf16_u32(normed),
                    )
                cute.arch.sync_threads()

        task = task + Int32(num_blocks)


@cute.jit
def stage_gdn_out_proj(
    gdn_out_addr: Int64,
    w_out_addr: Int64,
    blk_out_addr: Int64,
    smem_f32: cute.Tensor,
    bidx: Int32,
    tidx: Int32,
    num_tokens: cutlass.Constexpr[int],
    num_blocks: cutlass.Constexpr[int],
    tp_size: cutlass.Constexpr[int] = 1,
    s_out_addr: Int64 = _ZERO_I64,
    fp8_mode: cutlass.Constexpr[int] = 0,
) -> None:
    """`out_proj` [2048, 4096/TP] BF16/FP8 -> local partial `blk_out` [T, 2048] BF16."""
    gdn_val_dim: cutlass.Constexpr[int] = GDN_VAL_DIM // tp_size
    row_stride: cutlass.Constexpr[int] = gdn_val_dim * 2
    w_row_stride: cutlass.Constexpr[int] = (
        gdn_val_dim if fp8_mode != 0 else gdn_val_dim * 2
    )

    if cutlass.const_expr(num_tokens == 1):
        if cutlass.const_expr(fp8_mode == 0):
            threads_per_row: cutlass.Constexpr[int] = gdn_val_dim // 8  # 512..64
            groups: cutlass.Constexpr[int] = 512 // threads_per_row  # 1, 2, 4, 8
            warps_per_grp: cutlass.Constexpr[int] = threads_per_row // 32  # 16, 8, 4, 2
            rows_per_cta: cutlass.Constexpr[int] = groups * 4  # 4, 8, 16, 32

            grp_id = tidx // Int32(threads_per_row)
            gtid = tidx % Int32(threads_per_row)
            gwarp = gtid >> Int32(5)
            lane_id = tidx & Int32(31)
            k_byte = Int64(gtid) * Int64(16)
            x0, x1, x2, x3 = ld_global_v4(gdn_out_addr + k_byte)

            total_tasks: cutlass.Constexpr[int] = HIDDEN // rows_per_cta
            task = bidx
            while task < Int32(total_tasks):
                row_base = task * Int32(rows_per_cta)
                row0 = row_base + grp_id * Int32(4)
                w_base = w_out_addr + Int64(row0) * Int64(row_stride) + k_byte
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
                    sbase = (grp_id * Int32(4)) * Int32(warps_per_grp) + gwarp
                    smem_f32[sbase] = d0
                    smem_f32[sbase + Int32(warps_per_grp)] = d1
                    smem_f32[sbase + Int32(2 * warps_per_grp)] = d2
                    smem_f32[sbase + Int32(3 * warps_per_grp)] = d3
                cute.arch.sync_threads()

                if tidx < Int32(rows_per_cta):
                    sbase = tidx * Int32(warps_per_grp)
                    tot = Float32(0.0)
                    for w in cutlass.range_constexpr(warps_per_grp):
                        tot = tot + smem_f32[sbase + Int32(w)]
                    st_global_u16(
                        blk_out_addr + Int64(row_base + tidx) * Int64(2),
                        f32_to_bf16_u32(tot),
                    )
                cute.arch.sync_threads()
                task = task + Int32(num_blocks)
        else:
            # FP8 M==1: 16 FP8 weights/thr (256, 128, 64, 32 thr/row for TP=1,2,4,8)
            threads_per_row: cutlass.Constexpr[int] = gdn_val_dim // 16
            groups: cutlass.Constexpr[int] = 512 // threads_per_row  # 2, 4, 8, 16
            warps_per_grp: cutlass.Constexpr[int] = threads_per_row // 32  # 8, 4, 2, 1
            rows_per_cta: cutlass.Constexpr[int] = groups * 4  # 8, 16, 32, 64
            k_blks: cutlass.Constexpr[int] = gdn_val_dim // 128  # 32, 16, 8, 4

            grp_id = tidx // Int32(threads_per_row)
            gtid = tidx % Int32(threads_per_row)
            gwarp = gtid >> Int32(5)
            lane_id = tidx & Int32(31)
            k_byte_w = Int64(gtid) * Int64(16)
            k_byte_x = Int64(gtid) * Int64(32)
            k_blk = gtid >> Int32(3)

            xa0, xa1, xa2, xa3 = ld_global_v4(gdn_out_addr + k_byte_x)
            xb0, xb1, xb2, xb3 = ld_global_v4(gdn_out_addr + k_byte_x + Int64(16))

            total_tasks: cutlass.Constexpr[int] = HIDDEN // rows_per_cta
            task = bidx
            while task < Int32(total_tasks):
                row_base = task * Int32(rows_per_cta)
                row0 = row_base + grp_id * Int32(4)
                sc = Float32(1.0)
                if cutlass.const_expr(fp8_mode == 1):
                    sc = ld_global_f32(s_out_addr)
                else:
                    sc = ld_global_f32(
                        s_out_addr
                        + Int64((row0 >> Int32(7)) * Int32(k_blks) + k_blk) * Int64(4)
                    )

                w_base = w_out_addr + Int64(row0) * Int64(w_row_stride) + k_byte_w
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
                if cutlass.const_expr(warps_per_grp == 1):
                    # TP=8: 1 warp/row -> ZERO SMEM, ZERO sync_threads()!
                    if lane_id == Int32(0):
                        st_global_u16(
                            blk_out_addr + Int64(row0) * Int64(2), f32_to_bf16_u32(d0)
                        )
                        st_global_u16(
                            blk_out_addr + Int64(row0 + Int32(1)) * Int64(2),
                            f32_to_bf16_u32(d1),
                        )
                        st_global_u16(
                            blk_out_addr + Int64(row0 + Int32(2)) * Int64(2),
                            f32_to_bf16_u32(d2),
                        )
                        st_global_u16(
                            blk_out_addr + Int64(row0 + Int32(3)) * Int64(2),
                            f32_to_bf16_u32(d3),
                        )
                else:
                    if lane_id == Int32(0):
                        sbase = (grp_id * Int32(4)) * Int32(warps_per_grp) + gwarp
                        smem_f32[sbase] = d0
                        smem_f32[sbase + Int32(warps_per_grp)] = d1
                        smem_f32[sbase + Int32(2 * warps_per_grp)] = d2
                        smem_f32[sbase + Int32(3 * warps_per_grp)] = d3
                    cute.arch.sync_threads()

                    if tidx < Int32(rows_per_cta):
                        sbase = tidx * Int32(warps_per_grp)
                        tot = Float32(0.0)
                        for w in cutlass.range_constexpr(warps_per_grp):
                            tot = tot + smem_f32[sbase + Int32(w)]
                        st_global_u16(
                            blk_out_addr + Int64(row_base + tidx) * Int64(2),
                            f32_to_bf16_u32(tot),
                        )
                    cute.arch.sync_threads()
                task = task + Int32(num_blocks)
    else:
        sk_warps: cutlass.Constexpr[int] = (
            16 if tp_size <= 2 else (8 if tp_size == 4 else 4)
        )
        rt_per_cta: cutlass.Constexpr[int] = 16 // sk_warps  # 1, 1, 2, 4
        rows_per_cta: cutlass.Constexpr[int] = rt_per_cta * 16  # 16, 16, 32, 64
        k_per_warp: cutlass.Constexpr[int] = (
            gdn_val_dim // sk_warps
        )  # 256, 128, 128, 128
        k_chunks: cutlass.Constexpr[int] = k_per_warp // 64  # 4, 2, 2, 2
        k_blks_per_warp: cutlass.Constexpr[int] = k_per_warp // 128  # 2, 1, 1, 1
        k_blks_total: cutlass.Constexpr[int] = gdn_val_dim // 128  # 32, 16, 8, 4

        warp_id = tidx >> Int32(5)
        lane_id = tidx & Int32(31)
        rt = warp_id // Int32(sk_warps)
        sk = warp_id % Int32(sk_warps)
        grp = lane_id >> Int32(2)
        tid = lane_id & Int32(3)

        k_base = sk * Int32(k_per_warp) + tid * Int32(8)
        xb = gdn_out_addr + Int64(grp) * Int64(row_stride) + Int64(k_base) * Int64(2)
        xb1 = (
            gdn_out_addr
            + Int64(Int32(8) + grp) * Int64(row_stride)
            + Int64(k_base) * Int64(2)
        )
        has_nt1: cutlass.Constexpr[bool] = num_tokens > 8

        total_tasks: cutlass.Constexpr[int] = HIDDEN // rows_per_cta
        w_elem_bytes: cutlass.Constexpr[int] = 1 if fp8_mode != 0 else 2
        task = bidx
        while task < Int32(total_tasks):
            row_tile_base = task * Int32(rows_per_cta) + rt * Int32(16)
            row0 = row_tile_base + grp
            w0_p = (
                w_out_addr
                + Int64(row0) * Int64(w_row_stride)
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
            if cutlass.const_expr(fp8_mode == 0):
                for chunk in cutlass.range_constexpr(k_chunks):
                    off = Int64(chunk * 128)
                    a00, a01, a02, a03 = ld_global_v4_nc(w0_p + off)
                    b00, b01, b02, b03 = ld_global_v4_nc(w8_p + off)
                    a10, a11, a12, a13 = ld_global_v4_nc(w0_p + off + Int64(64))
                    b10, b11, b12, b13 = ld_global_v4_nc(w8_p + off + Int64(64))

                    x00 = Uint32(0)
                    x01 = Uint32(0)
                    x02 = Uint32(0)
                    x03 = Uint32(0)
                    if grp < Int32(num_tokens):
                        x00, x01, x02, x03 = ld_global_v4(xb + off)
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
                            y00, y01, y02, y03 = ld_global_v4(xb1 + off)
                        d0, d1, d2, d3 = mma_m16n8k16_bf16(
                            a00, b00, a01, b01, y00, y01, d0, d1, d2, d3
                        )
                        d0, d1, d2, d3 = mma_m16n8k16_bf16(
                            a02, b02, a03, b03, y02, y03, d0, d1, d2, d3
                        )

                    if grp < Int32(num_tokens):
                        x00, x01, x02, x03 = ld_global_v4(xb + off + Int64(64))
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
                            y00, y01, y02, y03 = ld_global_v4(xb1 + off + Int64(64))
                        d0, d1, d2, d3 = mma_m16n8k16_bf16(
                            a10, b10, a11, b11, y00, y01, d0, d1, d2, d3
                        )
                        d0, d1, d2, d3 = mma_m16n8k16_bf16(
                            a12, b12, a13, b13, y02, y03, d0, d1, d2, d3
                        )
            else:
                for kb in cutlass.range_constexpr(k_blks_per_warp):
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
                        if grp < Int32(num_tokens):
                            x00, x01, x02, x03 = ld_global_v4(xb + off_x)
                        p0, p1, p2, p3 = mma_m16n8k16_bf16(
                            a00, b00, a01, b01, x00, x01, p0, p1, p2, p3
                        )
                        p0, p1, p2, p3 = mma_m16n8k16_bf16(
                            a02, b02, a03, b03, x02, x03, p0, p1, p2, p3
                        )
                        if cutlass.const_expr(has_nt1):
                            y00 = Uint32(0)
                            y01 = Uint32(0)
                            y02 = Uint32(0)
                            y03 = Uint32(0)
                            if Int32(8) + grp < Int32(num_tokens):
                                y00, y01, y02, y03 = ld_global_v4(xb1 + off_x)
                            q0, q1, q2, q3 = mma_m16n8k16_bf16(
                                a00, b00, a01, b01, y00, y01, q0, q1, q2, q3
                            )
                            q0, q1, q2, q3 = mma_m16n8k16_bf16(
                                a02, b02, a03, b03, y02, y03, q0, q1, q2, q3
                            )

                        if grp < Int32(num_tokens):
                            x00, x01, x02, x03 = ld_global_v4(xb + off_x + Int64(64))
                        p0, p1, p2, p3 = mma_m16n8k16_bf16(
                            a10, b10, a11, b11, x00, x01, p0, p1, p2, p3
                        )
                        p0, p1, p2, p3 = mma_m16n8k16_bf16(
                            a12, b12, a13, b13, x02, x03, p0, p1, p2, p3
                        )
                        if cutlass.const_expr(has_nt1):
                            y00 = Uint32(0)
                            y01 = Uint32(0)
                            y02 = Uint32(0)
                            y03 = Uint32(0)
                            if Int32(8) + grp < Int32(num_tokens):
                                y00, y01, y02, y03 = ld_global_v4(
                                    xb1 + off_x + Int64(64)
                                )
                            q0, q1, q2, q3 = mma_m16n8k16_bf16(
                                a10, b10, a11, b11, y00, y01, q0, q1, q2, q3
                            )
                            q0, q1, q2, q3 = mma_m16n8k16_bf16(
                                a12, b12, a13, b13, y02, y03, q0, q1, q2, q3
                            )
                    sc = Float32(1.0)
                    if cutlass.const_expr(fp8_mode == 1):
                        sc = ld_global_f32(s_out_addr)
                    else:
                        sc = ld_global_f32(
                            s_out_addr
                            + Int64(
                                (row_tile_base >> Int32(7)) * Int32(k_blks_total)
                                + sk * Int32(k_blks_per_warp)
                                + Int32(kb)
                            )
                            * Int64(4)
                        )
                    c0 = c0 + p0 * sc
                    c1 = c1 + p1 * sc
                    c2 = c2 + p2 * sc
                    c3 = c3 + p3 * sc
                    if cutlass.const_expr(has_nt1):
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

            if tidx < Int32(rt_per_cta * 128):
                rt_out = tidx >> Int32(7)
                ln = (tidx >> Int32(2)) & Int32(31)
                el = tidx & Int32(3)
                out_t = (ln & Int32(3)) * Int32(2) + (el & Int32(1))
                if out_t < Int32(num_tokens):
                    tot = Float32(0.0)
                    w0_i = rt_out * Int32(sk_warps)
                    for w in cutlass.range_constexpr(sk_warps):
                        tot = (
                            tot
                            + smem_f32[
                                ((w0_i + Int32(w)) * Int32(32) + ln) * Int32(4) + el
                            ]
                        )
                    out_row = (
                        task * Int32(rows_per_cta)
                        + rt_out * Int32(16)
                        + (ln >> Int32(2))
                        + ((el >> Int32(1)) * Int32(8))
                    )
                    st_global_u16(
                        blk_out_addr
                        + (Int64(out_t) * Int64(HIDDEN) + Int64(out_row)) * Int64(2),
                        f32_to_bf16_u32(tot),
                    )
            cute.arch.sync_threads()

            if cutlass.const_expr(has_nt1):
                smem_f32[sbase] = d0
                smem_f32[sbase + Int32(1)] = d1
                smem_f32[sbase + Int32(2)] = d2
                smem_f32[sbase + Int32(3)] = d3
                cute.arch.sync_threads()

                if tidx < Int32(rt_per_cta * 128):
                    rt_out = tidx >> Int32(7)
                    ln = (tidx >> Int32(2)) & Int32(31)
                    el = tidx & Int32(3)
                    out_t = Int32(8) + (ln & Int32(3)) * Int32(2) + (el & Int32(1))
                    if out_t < Int32(num_tokens):
                        tot = Float32(0.0)
                        w0_i = rt_out * Int32(sk_warps)
                        for w in cutlass.range_constexpr(sk_warps):
                            tot = (
                                tot
                                + smem_f32[
                                    ((w0_i + Int32(w)) * Int32(32) + ln) * Int32(4) + el
                                ]
                            )
                        out_row = (
                            task * Int32(rows_per_cta)
                            + rt_out * Int32(16)
                            + (ln >> Int32(2))
                            + ((el >> Int32(1)) * Int32(8))
                        )
                        st_global_u16(
                            blk_out_addr
                            + (Int64(out_t) * Int64(HIDDEN) + Int64(out_row))
                            * Int64(2),
                            f32_to_bf16_u32(tot),
                        )
                cute.arch.sync_threads()
            task = task + Int32(num_blocks)


@cute.jit
def run_gdn_stage(
    x_addr: Int64,
    w_qkvz_addr: Int64,
    w_ba_addr: Int64,
    conv_w_addr: Int64,
    a_log_addr: Int64,
    dt_bias_addr: Int64,
    norm_w_addr: Int64,
    w_out_addr: Int64,
    conv_state_addr: Int64,
    ssm_state_addr: Int64,
    state_indices_addr: Int64,
    num_accepted_addr: Int64,
    qkvz_addr: Int64,
    ba_addr: Int64,
    gdn_out_addr: Int64,
    blk_out_addr: Int64,
    sync_addr: Int64,
    phase: Uint64,
    smem_f32: cute.Tensor,
    bidx: Int32,
    tidx: Int32,
    nreq: cutlass.Constexpr[int],
    ntok: cutlass.Constexpr[int],
    num_blocks: cutlass.Constexpr[int],
    conv_slot_stride: cutlass.Constexpr[int],
    conv_ch_stride: cutlass.Constexpr[int],
    conv_win_stride: cutlass.Constexpr[int],
    ssm_slot_stride: cutlass.Constexpr[int],
    sidx_row_stride: cutlass.Constexpr[int],
    ssm_bf16: cutlass.Constexpr[bool],
    is_spec: cutlass.Constexpr[bool],
    gate_sigmoid: cutlass.Constexpr[bool],
    tp_size: cutlass.Constexpr[int] = 1,
    s_qkvz_addr: Int64 = _ZERO_I64,
    s_ba_addr: Int64 = _ZERO_I64,
    s_out_addr: Int64 = _ZERO_I64,
    fp8_mode: cutlass.Constexpr[int] = 0,
) -> Uint64:
    """Execute one complete fused GDN attention sublayer (TP=1/2/4/8, BF16/FP8)."""
    num_tokens: cutlass.Constexpr[int] = nreq * ntok

    stage_gdn_in_proj(
        x_addr,
        w_qkvz_addr,
        w_ba_addr,
        qkvz_addr,
        ba_addr,
        smem_f32,
        bidx,
        tidx,
        num_tokens,
        num_blocks,
        tp_size,
        s_qkvz_addr,
        s_ba_addr,
        fp8_mode,
    )
    phase = grid_barrier(sync_addr, phase, num_blocks, bidx, tidx)

    stage_gdn_conv1d(
        qkvz_addr,
        conv_w_addr,
        conv_state_addr,
        state_indices_addr,
        num_accepted_addr,
        bidx,
        tidx,
        nreq,
        ntok,
        num_blocks,
        conv_slot_stride,
        conv_ch_stride,
        conv_win_stride,
        sidx_row_stride,
        is_spec,
        tp_size,
    )
    phase = grid_barrier(sync_addr, phase, num_blocks, bidx, tidx)

    stage_gdn_recurrent_norm(
        qkvz_addr,
        ba_addr,
        a_log_addr,
        dt_bias_addr,
        norm_w_addr,
        ssm_state_addr,
        state_indices_addr,
        num_accepted_addr,
        gdn_out_addr,
        smem_f32,
        bidx,
        tidx,
        nreq,
        ntok,
        num_blocks,
        ssm_slot_stride,
        sidx_row_stride,
        ssm_bf16,
        is_spec,
        gate_sigmoid,
        tp_size,
    )
    phase = grid_barrier(sync_addr, phase, num_blocks, bidx, tidx)

    stage_gdn_out_proj(
        gdn_out_addr,
        w_out_addr,
        blk_out_addr,
        smem_f32,
        bidx,
        tidx,
        num_tokens,
        num_blocks,
        tp_size,
        s_out_addr,
        fp8_mode,
    )
    return phase
