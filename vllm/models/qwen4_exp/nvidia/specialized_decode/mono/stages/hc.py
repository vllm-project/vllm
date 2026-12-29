# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent SM90 CuTe-DSL HyperConnection stage (`combine+norm+down+up+mix`).

Tuned for SM90 (Hopper H20/H100/H200) with `THREADS = 512` (16 warps/SM, 1 CTA/SM)
and multi-row / multi-tile memory-level parallelism (>= 32 KB/SM in flight) so
bandwidth-bound HC projections saturate HBM3 without kernel-launch overhead.
"""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, Uint64

from ..config import EPS, HC, HC_DIM, HC_LOWRANK, HIDDEN
from ..sync import (
    bf16_u32_to_f32,
    bf16x2_to_f32x2,
    dot8_bf16,
    f32_round_bf16,
    f32_to_bf16_u32,
    f32x2_to_bf16x2,
    grid_barrier,
    ld_global_f32,
    ld_global_i64,
    ld_global_u16,
    ld_global_v4,
    ld_global_v4_nc,
    mma_m16n8k16_bf16,
    sigmoid_f32,
    silu_f32,
    st_global_u16,
    st_global_v4,
    warp_reduce_sum_f32,
)

_ZERO_I64 = Int64(0)


@cute.jit
def stage_hc_combine_norm(
    h_in_addr: Int64,
    h_out_addr: Int64,
    blk_out_addr: Int64,
    prev_inj_addr: Int64,
    norm_w_addr: Int64,
    xn_addr: Int64,
    smem_f32: cute.Tensor,
    bidx: Int32,
    tidx: Int32,
    num_tokens: cutlass.Constexpr[int],
    num_blocks: cutlass.Constexpr[int],
    has_combine: cutlass.Constexpr[bool],
    has_prev_inj: cutlass.Constexpr[bool],
    blk_is_f32: cutlass.Constexpr[bool] = False,
    tp_size: cutlass.Constexpr[int] = 1,
    p2p_reduce: cutlass.Constexpr[bool] = False,
    peer_bases_addr: Int64 = _ZERO_I64,
    p2p_slot_off: Int64 = _ZERO_I64,
) -> None:
    """Fused HC residual combine + GroupedGemmaRMSNorm (512 threads = 2 streams/CTA).

    Supports three block-output sources with zero extra kernels or barriers:
      - local BF16 (`blk_is_f32=False, p2p_reduce=False`)
      - local FP32 `moe_acc` (`blk_is_f32=True, p2p_reduce=False`)
      - multi-GPU NVLink P2P AllReduce (`p2p_reduce=True, tp_size > 1`): directly
        reads and sums all TP ranks' BF16 or FP32 partial outputs over NVLink!
    """
    sub = tidx >> Int32(8)  # 0 or 1
    sub_tidx = tidx & Int32(255)
    sub_warp = sub_tidx >> Int32(5)  # 0..7
    lane_id = tidx & Int32(31)
    col_byte = Int64(sub_tidx) * Int64(16)
    col_f32_byte = Int64(sub_tidx) * Int64(32)
    total_tasks: cutlass.Constexpr[int] = num_tokens * HC

    pair = bidx
    while pair * Int32(2) < Int32(total_tasks):
        task = pair * Int32(2) + sub
        active = task < Int32(total_tasks)

        h0a = Float32(0.0)
        h0b = Float32(0.0)
        h1a = Float32(0.0)
        h1b = Float32(0.0)
        h2a = Float32(0.0)
        h2b = Float32(0.0)
        h3a = Float32(0.0)
        h3b = Float32(0.0)
        stream_byte = Int64(0)
        s = Int32(0)

        if active:
            t = task >> Int32(2)
            s = task & Int32(3)
            stream_byte = (Int64(t) * Int64(HC_DIM) + Int64(s) * Int64(HIDDEN)) * Int64(
                2
            )

            h0, h1, h2, h3 = ld_global_v4(h_in_addr + stream_byte + col_byte)
            h0a, h0b = bf16x2_to_f32x2(h0)
            h1a, h1b = bf16x2_to_f32x2(h1)
            h2a, h2b = bf16x2_to_f32x2(h2)
            h3a, h3b = bf16x2_to_f32x2(h3)

            if cutlass.const_expr(has_combine):
                b0a = Float32(0.0)
                b0b = Float32(0.0)
                b1a = Float32(0.0)
                b1b = Float32(0.0)
                b2a = Float32(0.0)
                b2b = Float32(0.0)
                b3a = Float32(0.0)
                b3b = Float32(0.0)

                if cutlass.const_expr(p2p_reduce and tp_size > 1):
                    # Fused NVLink P2P One-Shot AllReduce across all TP ranks!
                    for pr in cutlass.range_constexpr(tp_size):
                        peer_blk = (
                            ld_global_i64(peer_bases_addr + Int64(pr * 8))
                            + p2p_slot_off
                        )
                        if cutlass.const_expr(blk_is_f32):
                            pf = (
                                peer_blk
                                + Int64(t) * Int64(HIDDEN) * Int64(4)
                                + col_f32_byte
                            )
                            b0a = b0a + ld_global_f32(pf)
                            b0b = b0b + ld_global_f32(pf + Int64(4))
                            b1a = b1a + ld_global_f32(pf + Int64(8))
                            b1b = b1b + ld_global_f32(pf + Int64(12))
                            b2a = b2a + ld_global_f32(pf + Int64(16))
                            b2b = b2b + ld_global_f32(pf + Int64(20))
                            b3a = b3a + ld_global_f32(pf + Int64(24))
                            b3b = b3b + ld_global_f32(pf + Int64(28))
                        else:
                            pb = (
                                peer_blk
                                + Int64(t) * Int64(HIDDEN) * Int64(2)
                                + col_byte
                            )
                            q0, q1, q2, q3 = ld_global_v4(pb)
                            q0a, q0b = bf16x2_to_f32x2(q0)
                            q1a, q1b = bf16x2_to_f32x2(q1)
                            q2a, q2b = bf16x2_to_f32x2(q2)
                            q3a, q3b = bf16x2_to_f32x2(q3)
                            b0a = b0a + q0a
                            b0b = b0b + q0b
                            b1a = b1a + q1a
                            b1b = b1b + q1b
                            b2a = b2a + q2a
                            b2b = b2b + q2b
                            b3a = b3a + q3a
                            b3b = b3b + q3b
                    b0a = f32_round_bf16(b0a)
                    b0b = f32_round_bf16(b0b)
                    b1a = f32_round_bf16(b1a)
                    b1b = f32_round_bf16(b1b)
                    b2a = f32_round_bf16(b2a)
                    b2b = f32_round_bf16(b2b)
                    b3a = f32_round_bf16(b3a)
                    b3b = f32_round_bf16(b3b)
                elif cutlass.const_expr(blk_is_f32):
                    bf_base = (
                        blk_out_addr
                        + Int64(t) * Int64(HIDDEN) * Int64(4)
                        + col_f32_byte
                    )
                    b0a = f32_round_bf16(ld_global_f32(bf_base))
                    b0b = f32_round_bf16(ld_global_f32(bf_base + Int64(4)))
                    b1a = f32_round_bf16(ld_global_f32(bf_base + Int64(8)))
                    b1b = f32_round_bf16(ld_global_f32(bf_base + Int64(12)))
                    b2a = f32_round_bf16(ld_global_f32(bf_base + Int64(16)))
                    b2b = f32_round_bf16(ld_global_f32(bf_base + Int64(20)))
                    b3a = f32_round_bf16(ld_global_f32(bf_base + Int64(24)))
                    b3b = f32_round_bf16(ld_global_f32(bf_base + Int64(28)))
                else:
                    blk_byte = Int64(t) * Int64(HIDDEN) * Int64(2) + col_byte
                    b0, b1, b2, b3 = ld_global_v4(blk_out_addr + blk_byte)
                    b0a, b0b = bf16x2_to_f32x2(b0)
                    b1a, b1b = bf16x2_to_f32x2(b1)
                    b2a, b2b = bf16x2_to_f32x2(b2)
                    b3a, b3b = bf16x2_to_f32x2(b3)

                scale = Float32(1.0)
                if cutlass.const_expr(has_prev_inj):
                    inj_u16 = ld_global_u16(
                        prev_inj_addr + (Int64(t) * Int64(HC) + Int64(s)) * Int64(2)
                    )
                    inj_f = bf16_u32_to_f32(inj_u16)
                    scale = Float32(2.0) * sigmoid_f32(inj_f * Float32(0.25))

                h0a = f32_round_bf16(h0a + scale * b0a)
                h0b = f32_round_bf16(h0b + scale * b0b)
                h1a = f32_round_bf16(h1a + scale * b1a)
                h1b = f32_round_bf16(h1b + scale * b1b)
                h2a = f32_round_bf16(h2a + scale * b2a)
                h2b = f32_round_bf16(h2b + scale * b2b)
                h3a = f32_round_bf16(h3a + scale * b3a)
                h3b = f32_round_bf16(h3b + scale * b3b)

                st_global_v4(
                    h_out_addr + stream_byte + col_byte,
                    f32x2_to_bf16x2(h0a, h0b),
                    f32x2_to_bf16x2(h1a, h1b),
                    f32x2_to_bf16x2(h2a, h2b),
                    f32x2_to_bf16x2(h3a, h3b),
                )
            else:
                if h_out_addr != h_in_addr:
                    st_global_v4(h_out_addr + stream_byte + col_byte, h0, h1, h2, h3)

            ssq = (
                h0a * h0a
                + h0b * h0b
                + h1a * h1a
                + h1b * h1b
                + h2a * h2a
                + h2b * h2b
                + h3a * h3a
                + h3b * h3b
            )
            ssq = warp_reduce_sum_f32(ssq)
            if lane_id == Int32(0):
                smem_f32[sub * Int32(8) + sub_warp] = ssq
        cute.arch.sync_threads()

        if sub_warp == Int32(0) and active:
            v = (
                smem_f32[sub * Int32(8) + lane_id]
                if lane_id < Int32(8)
                else Float32(0.0)
            )
            v = v + cute.arch.shuffle_sync_bfly(v, offset=4)
            v = v + cute.arch.shuffle_sync_bfly(v, offset=2)
            v = v + cute.arch.shuffle_sync_bfly(v, offset=1)
            if lane_id == Int32(0):
                smem_f32[sub * Int32(8)] = cute.math.rsqrt(
                    v * Float32(1.0 / HIDDEN) + Float32(EPS), approx=True
                )
        cute.arch.sync_threads()

        if active:
            rrms = smem_f32[sub * Int32(8)]
            w0, w1, w2, w3 = ld_global_v4_nc(
                norm_w_addr + Int64(s) * Int64(HIDDEN) * Int64(2) + col_byte
            )
            w0a, w0b = bf16x2_to_f32x2(w0)
            w1a, w1b = bf16x2_to_f32x2(w1)
            w2a, w2b = bf16x2_to_f32x2(w2)
            w3a, w3b = bf16x2_to_f32x2(w3)

            y0a = h0a * rrms
            y0a = y0a + y0a * w0a
            y0b = h0b * rrms
            y0b = y0b + y0b * w0b
            y1a = h1a * rrms
            y1a = y1a + y1a * w1a
            y1b = h1b * rrms
            y1b = y1b + y1b * w1b
            y2a = h2a * rrms
            y2a = y2a + y2a * w2a
            y2b = h2b * rrms
            y2b = y2b + y2b * w2b
            y3a = h3a * rrms
            y3a = y3a + y3a * w3a
            y3b = h3b * rrms
            y3b = y3b + y3b * w3b

            st_global_v4(
                xn_addr + stream_byte + col_byte,
                f32x2_to_bf16x2(y0a, y0b),
                f32x2_to_bf16x2(y1a, y1b),
                f32x2_to_bf16x2(y2a, y2b),
                f32x2_to_bf16x2(y3a, y3b),
            )
        cute.arch.sync_threads()
        pair = pair + Int32(num_blocks)


@cute.jit
def stage_hc_down_silu(
    xn_addr: Int64,
    w_down_addr: Int64,
    low_addr: Int64,
    inj_out_addr: Int64,
    smem_f32: cute.Tensor,
    bidx: Int32,
    tidx: Int32,
    num_tokens: cutlass.Constexpr[int],
    num_blocks: cutlass.Constexpr[int],
    use_combine_out: cutlass.Constexpr[bool],
) -> None:
    """Fused HC down+inject GEMV/low-row GEMM + SiLU epilogue (512 threads).

    With 512 threads (`512 * 8 BF16 = 4096`), `K = 8192` is only 2 K-tiles!
    Each CTA processes 2 output rows simultaneously (`4 * 16B * 512 = 32 KB/SM`
    in flight), saturating H20 HBM3 with only 1-2 iterations per CTA.
    """
    warp_id = tidx >> Int32(5)  # 0..15
    lane_id = tidx & Int32(31)
    n_out: cutlass.Constexpr[int] = (
        HC_LOWRANK + HC if cutlass.const_expr(use_combine_out) else HC_LOWRANK
    )
    k0_byte = Int64(tidx) * Int64(16)
    k1_byte = (Int64(512) + Int64(tidx)) * Int64(16)

    # Preload xn[0..M-1] for both K halves once into registers (8 * M uint32 regs)
    # Wait: for M <= 8 that's <= 64 regs; for M = 16 load from L2 per row-pair.
    acc0 = cute.make_rmem_tensor((num_tokens,), Float32)
    acc1 = cute.make_rmem_tensor((num_tokens,), Float32)

    row0 = bidx
    while row0 < Int32(n_out):
        row1 = row0 + Int32(num_blocks)
        has_r1 = row1 < Int32(n_out)

        # Issue all 4 weight vector loads up front for maximum MLP (32 KB/SM)
        w0_addr = w_down_addr + Int64(row0) * Int64(HC_DIM) * Int64(2)
        wa0, wa1, wa2, wa3 = ld_global_v4_nc(w0_addr + k0_byte)
        wb0, wb1, wb2, wb3 = ld_global_v4_nc(w0_addr + k1_byte)

        wc0 = Uint32(0)
        wc1 = Uint32(0)
        wc2 = Uint32(0)
        wc3 = Uint32(0)
        wd0 = Uint32(0)
        wd1 = Uint32(0)
        wd2 = Uint32(0)
        wd3 = Uint32(0)
        if has_r1:
            w1_addr = w_down_addr + Int64(row1) * Int64(HC_DIM) * Int64(2)
            wc0, wc1, wc2, wc3 = ld_global_v4_nc(w1_addr + k0_byte)
            wd0, wd1, wd2, wd3 = ld_global_v4_nc(w1_addr + k1_byte)

        for t in cutlass.range_constexpr(num_tokens):
            x_base = xn_addr + Int64(t) * Int64(HC_DIM) * Int64(2)
            xa0, xa1, xa2, xa3 = ld_global_v4(x_base + k0_byte)
            xb0, xb1, xb2, xb3 = ld_global_v4(x_base + k1_byte)
            a0 = dot8_bf16(xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3, Float32(0.0))
            a0 = dot8_bf16(xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3, a0)
            acc0[t] = a0
            if has_r1:
                a1 = dot8_bf16(xa0, xa1, xa2, xa3, wc0, wc1, wc2, wc3, Float32(0.0))
                a1 = dot8_bf16(xb0, xb1, xb2, xb3, wd0, wd1, wd2, wd3, a1)
                acc1[t] = a1

        # Reduce both rows across 16 warps in ONE sync_threads
        for t in cutlass.range_constexpr(num_tokens):
            s0 = warp_reduce_sum_f32(acc0[t])
            if lane_id == Int32(0):
                smem_f32[t * 16 + warp_id] = s0
            if has_r1:
                s1 = warp_reduce_sum_f32(acc1[t])
                if lane_id == Int32(0):
                    smem_f32[(num_tokens + t) * 16 + warp_id] = s1
        cute.arch.sync_threads()

        # First `2 * num_tokens` threads finish the 16-warp reduction + epilogue
        if tidx < Int32(2 * num_tokens):
            which = tidx // Int32(num_tokens)  # 0 or 1
            t_idx = tidx % Int32(num_tokens)
            cur_row = row0 if which == Int32(0) else row1
            if cur_row < Int32(n_out):
                base = (which * Int32(num_tokens) + t_idx) * Int32(16)
                tot = Float32(0.0)
                for w in cutlass.range_constexpr(16):
                    tot = tot + smem_f32[base + Int32(w)]
                v = f32_round_bf16(tot)
                if cur_row < Int32(HC_LOWRANK):
                    y = silu_f32(v * Float32(0.25))
                    st_global_u16(
                        low_addr
                        + (Int64(t_idx) * Int64(HC_LOWRANK) + Int64(cur_row))
                        * Int64(2),
                        f32_to_bf16_u32(y),
                    )
                else:
                    if cutlass.const_expr(use_combine_out):
                        st_global_u16(
                            inj_out_addr
                            + (
                                Int64(t_idx) * Int64(HC)
                                + Int64(cur_row - Int32(HC_LOWRANK))
                            )
                            * Int64(2),
                            f32_to_bf16_u32(v),
                        )
        cute.arch.sync_threads()
        row0 = row0 + Int32(2 * num_blocks)


@cute.jit
def stage_hc_up_gate_mix(
    low_addr: Int64,
    xn_addr: Int64,
    w_up_addr: Int64,
    blk_in_addr: Int64,
    smem_f32: cute.Tensor,
    bidx: Int32,
    tidx: Int32,
    num_tokens: cutlass.Constexpr[int],
    num_blocks: cutlass.Constexpr[int],
) -> None:
    """Fused HC up-projection + sigmoid gate + 4-stream mean.

    - `M == 1`: 512B/warp contiguous-row streaming GEMV (1 warp = 1 column,
      K=256 BF16 = 512B/warp -> 100% in-warp reduction, ZERO SMEM, ZERO sync!).
    - `2 <= M <= 16`: SM90 `mma_m16n8k16_bf16` (4 streams x 4 Split-K slices),
      reusing loaded `w_up` across N-tiles for `M = 9..16`.
    """
    warp_id = tidx >> Int32(5)  # 0..15
    lane_id = tidx & Int32(31)
    row_stride: cutlass.Constexpr[int] = HC_LOWRANK * 2  # 512 bytes

    if cutlass.const_expr(num_tokens == 1):
        # 1 warp = 1 column of HIDDEN=2048; 32 threads x 16B = exact 512B row!
        # Issue all 4 streams' weight loads up front (4x MLP = 32 KB/CTA in flight).
        k_byte = Int64(lane_id) * Int64(16)
        l0, l1, l2, l3 = ld_global_v4(low_addr + k_byte)
        st_stride: cutlass.Constexpr[int] = HIDDEN * row_stride
        col = bidx * Int32(16) + warp_id
        while col < Int32(HIDDEN):
            w_p0 = w_up_addr + Int64(col) * Int64(row_stride) + k_byte
            wa0, wa1, wa2, wa3 = ld_global_v4_nc(w_p0)
            wb0, wb1, wb2, wb3 = ld_global_v4_nc(w_p0 + Int64(st_stride))
            wc0, wc1, wc2, wc3 = ld_global_v4_nc(w_p0 + Int64(2 * st_stride))
            wd0, wd1, wd2, wd3 = ld_global_v4_nc(w_p0 + Int64(3 * st_stride))
            g0 = warp_reduce_sum_f32(
                dot8_bf16(l0, l1, l2, l3, wa0, wa1, wa2, wa3, Float32(0.0))
            )
            g1 = warp_reduce_sum_f32(
                dot8_bf16(l0, l1, l2, l3, wb0, wb1, wb2, wb3, Float32(0.0))
            )
            g2 = warp_reduce_sum_f32(
                dot8_bf16(l0, l1, l2, l3, wc0, wc1, wc2, wc3, Float32(0.0))
            )
            g3 = warp_reduce_sum_f32(
                dot8_bf16(l0, l1, l2, l3, wd0, wd1, wd2, wd3, Float32(0.0))
            )
            if lane_id == Int32(0):
                c_off = Int64(col) * Int64(2)
                x0 = bf16_u32_to_f32(ld_global_u16(xn_addr + c_off))
                x1 = bf16_u32_to_f32(ld_global_u16(xn_addr + Int64(HIDDEN * 2) + c_off))
                x2 = bf16_u32_to_f32(
                    ld_global_u16(xn_addr + Int64(2 * HIDDEN * 2) + c_off)
                )
                x3 = bf16_u32_to_f32(
                    ld_global_u16(xn_addr + Int64(3 * HIDDEN * 2) + c_off)
                )
                acc_mean = (
                    sigmoid_f32(f32_round_bf16(g0)) * x0
                    + sigmoid_f32(f32_round_bf16(g1)) * x1
                    + sigmoid_f32(f32_round_bf16(g2)) * x2
                    + sigmoid_f32(f32_round_bf16(g3)) * x3
                )
                st_global_u16(
                    blk_in_addr + c_off,
                    f32_to_bf16_u32(acc_mean * Float32(0.25)),
                )
            col = col + Int32(num_blocks * 16)
    else:
        s = warp_id >> Int32(2)  # 0..3 (stream)
        sk = warp_id & Int32(3)  # 0..3 (K-slice of 64)
        grp = lane_id >> Int32(2)  # 0..7
        tid = lane_id & Int32(3)  # 0..3
        n_ntiles: cutlass.Constexpr[int] = (num_tokens + 7) // 8

        k_base = sk * Int32(64) + tid * Int32(8)

        # Preload low[grp, k_base..k_base+63] for tile 0 (and tile 1 if M > 8)
        x00 = Uint32(0)
        x01 = Uint32(0)
        x02 = Uint32(0)
        x03 = Uint32(0)
        x10 = Uint32(0)
        x11 = Uint32(0)
        x12 = Uint32(0)
        x13 = Uint32(0)
        if grp < Int32(num_tokens):
            xb = low_addr + Int64(grp) * Int64(row_stride) + Int64(k_base) * Int64(2)
            x00, x01, x02, x03 = ld_global_v4(xb)
            x10, x11, x12, x13 = ld_global_v4(xb + Int64(64))

        tile = bidx
        while tile < Int32(HIDDEN // 16):
            col0 = tile * Int32(16) + grp
            col8 = col0 + Int32(8)
            w0_p = (
                w_up_addr
                + (Int64(s) * Int64(HIDDEN) + Int64(col0)) * Int64(row_stride)
                + Int64(k_base) * Int64(2)
            )
            w8_p = (
                w_up_addr
                + (Int64(s) * Int64(HIDDEN) + Int64(col8)) * Int64(row_stride)
                + Int64(k_base) * Int64(2)
            )

            a00, a01, a02, a03 = ld_global_v4_nc(w0_p)
            b00, b01, b02, b03 = ld_global_v4_nc(w8_p)
            a10, a11, a12, a13 = ld_global_v4_nc(w0_p + Int64(64))
            b10, b11, b12, b13 = ld_global_v4_nc(w8_p + Int64(64))

            for nt in cutlass.range_constexpr(n_ntiles):
                t_off: cutlass.Constexpr[int] = nt * 8
                c0 = Float32(0.0)
                c1 = Float32(0.0)
                c2 = Float32(0.0)
                c3 = Float32(0.0)
                if cutlass.const_expr(nt == 0):
                    c0, c1, c2, c3 = mma_m16n8k16_bf16(
                        a00, b00, a01, b01, x00, x01, c0, c1, c2, c3
                    )
                    c0, c1, c2, c3 = mma_m16n8k16_bf16(
                        a02, b02, a03, b03, x02, x03, c0, c1, c2, c3
                    )
                    c0, c1, c2, c3 = mma_m16n8k16_bf16(
                        a10, b10, a11, b11, x10, x11, c0, c1, c2, c3
                    )
                    c0, c1, c2, c3 = mma_m16n8k16_bf16(
                        a12, b12, a13, b13, x12, x13, c0, c1, c2, c3
                    )
                else:
                    y00 = Uint32(0)
                    y01 = Uint32(0)
                    y02 = Uint32(0)
                    y03 = Uint32(0)
                    y10 = Uint32(0)
                    y11 = Uint32(0)
                    y12 = Uint32(0)
                    y13 = Uint32(0)
                    if Int32(t_off) + grp < Int32(num_tokens):
                        yb = (
                            low_addr
                            + Int64(Int32(t_off) + grp) * Int64(row_stride)
                            + Int64(k_base) * Int64(2)
                        )
                        y00, y01, y02, y03 = ld_global_v4(yb)
                        y10, y11, y12, y13 = ld_global_v4(yb + Int64(64))
                    c0, c1, c2, c3 = mma_m16n8k16_bf16(
                        a00, b00, a01, b01, y00, y01, c0, c1, c2, c3
                    )
                    c0, c1, c2, c3 = mma_m16n8k16_bf16(
                        a02, b02, a03, b03, y02, y03, c0, c1, c2, c3
                    )
                    c0, c1, c2, c3 = mma_m16n8k16_bf16(
                        a10, b10, a11, b11, y10, y11, c0, c1, c2, c3
                    )
                    c0, c1, c2, c3 = mma_m16n8k16_bf16(
                        a12, b12, a13, b13, y12, y13, c0, c1, c2, c3
                    )

                # Store partial sums: [s (4), sk (4), lane (32), 4] = 2048 floats
                sbase = (warp_id * Int32(32) + lane_id) * Int32(4)
                smem_f32[sbase] = c0
                smem_f32[sbase + Int32(1)] = c1
                smem_f32[sbase + Int32(2)] = c2
                smem_f32[sbase + Int32(3)] = c3
                cute.arch.sync_threads()

                # Threads 0..127 reduce 4 streams x 4 split-K slices -> mean BF16
                if tidx < Int32(128):
                    ln = tidx >> Int32(2)  # 0..31
                    el = tidx & Int32(3)  # 0..3
                    out_t = Int32(t_off) + (ln & Int32(3)) * Int32(2) + (el & Int32(1))
                    if out_t < Int32(num_tokens):
                        out_c = (ln >> Int32(2)) + ((el >> Int32(1)) * Int32(8))
                        out_col = tile * Int32(16) + out_c
                        acc_mean = Float32(0.0)
                        for st_i in cutlass.range_constexpr(HC):
                            w0_i = Int32(st_i * 4)
                            g_val = (
                                smem_f32[
                                    ((w0_i + Int32(0)) * Int32(32) + ln) * Int32(4) + el
                                ]
                                + smem_f32[
                                    ((w0_i + Int32(1)) * Int32(32) + ln) * Int32(4) + el
                                ]
                                + smem_f32[
                                    ((w0_i + Int32(2)) * Int32(32) + ln) * Int32(4) + el
                                ]
                                + smem_f32[
                                    ((w0_i + Int32(3)) * Int32(32) + ln) * Int32(4) + el
                                ]
                            )
                            xn_val = bf16_u32_to_f32(
                                ld_global_u16(
                                    xn_addr
                                    + (
                                        Int64(out_t) * Int64(HC_DIM)
                                        + Int64(st_i * HIDDEN)
                                        + Int64(out_col)
                                    )
                                    * Int64(2)
                                )
                            )
                            acc_mean = (
                                acc_mean + sigmoid_f32(f32_round_bf16(g_val)) * xn_val
                            )
                        st_global_u16(
                            blk_in_addr
                            + (Int64(out_t) * Int64(HIDDEN) + Int64(out_col))
                            * Int64(2),
                            f32_to_bf16_u32(acc_mean * Float32(0.25)),
                        )
                cute.arch.sync_threads()
            tile = tile + Int32(num_blocks)


@cute.jit
def run_hc_stage(
    h_in_addr: Int64,
    h_out_addr: Int64,
    blk_out_addr: Int64,
    prev_inj_addr: Int64,
    norm_w_addr: Int64,
    w_down_addr: Int64,
    w_up_addr: Int64,
    xn_addr: Int64,
    low_addr: Int64,
    inj_out_addr: Int64,
    blk_in_addr: Int64,
    sync_addr: Int64,
    phase: Uint64,
    smem_f32: cute.Tensor,
    bidx: Int32,
    tidx: Int32,
    num_tokens: cutlass.Constexpr[int],
    num_blocks: cutlass.Constexpr[int],
    has_combine: cutlass.Constexpr[bool],
    has_prev_inj: cutlass.Constexpr[bool],
    use_combine_out: cutlass.Constexpr[bool],
    blk_is_f32: cutlass.Constexpr[bool] = False,
    tp_size: cutlass.Constexpr[int] = 1,
    p2p_reduce: cutlass.Constexpr[bool] = False,
    peer_bases_addr: Int64 = _ZERO_I64,
    p2p_slot_off: Int64 = _ZERO_I64,
) -> Uint64:
    """Execute one full HyperConnection `combine_and_mix` (or `mix`) stage."""
    stage_hc_combine_norm(
        h_in_addr,
        h_out_addr,
        blk_out_addr,
        prev_inj_addr,
        norm_w_addr,
        xn_addr,
        smem_f32,
        bidx,
        tidx,
        num_tokens,
        num_blocks,
        has_combine,
        has_prev_inj,
        blk_is_f32,
        tp_size,
        p2p_reduce,
        peer_bases_addr,
        p2p_slot_off,
    )
    phase = grid_barrier(sync_addr, phase, num_blocks, bidx, tidx)

    stage_hc_down_silu(
        xn_addr,
        w_down_addr,
        low_addr,
        inj_out_addr,
        smem_f32,
        bidx,
        tidx,
        num_tokens,
        num_blocks,
        use_combine_out,
    )
    phase = grid_barrier(sync_addr, phase, num_blocks, bidx, tidx)

    stage_hc_up_gate_mix(
        low_addr,
        xn_addr,
        w_up_addr,
        blk_in_addr,
        smem_f32,
        bidx,
        tidx,
        num_tokens,
        num_blocks,
    )
    return phase
