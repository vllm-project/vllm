# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent SM90 CuTe-DSL MTP pre-FC fusion stage.

Fuses the entire MTP draft pre-attention prelude directly into MTP Launch 1:
  1. `stage_mtp_pre_fc_norm`: GemmaRMSNorm on `inputs_embeds[M, 2048]` AND
     `hidden_states[M, 8192]` (matching `fused_pre_fc_norms_split` bit-for-bit).
  2. `stage_mtp_fc_proj`: `fc_embedding(emb_norm)` (`[M, 2048/TP]`) and
     `fc_hidden(hid_norm.view(M*4, 2048))` (`[M*4, 2048/TP]`) in BF16 or FP8
     (per-tensor / block-128x128), reading weights strictly in-place:
       - `M == 1`: 2-row/warp zero-SMEM, zero-`sync_threads()` 512B/warp GEMV
         (loads `w_fc_hidden` ONCE across all 4 HC streams!).
       - `M >= 2`: 128-bit permuted-K `mma_m16n8k16_bf16` Tensor Core MMA
         (loads `w_fc_hidden` ONCE across up to 8 stream-tokens per N-tile!).
  3. `stage_mtp_fc_gather_p2p`: On `TP=2/4/8`, gathers the column-parallel
     `fc_embedding` and `fc_hidden` shards directly over NVLink P2P (`4.46 us`),
     eliminating 2 NCCL AllGathers per draft step (6 per MTP3 step!).
"""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32

from ..config import EPS, HC, HC_DIM, HIDDEN
from ..sync import (
    bf16x2_to_f32x2,
    dot8_bf16,
    dot16_bf16_fp8,
    f32_to_bf16_u32,
    f32x2_to_bf16x2,
    fp8x4_to_bf16x4,
    ld_global_f32,
    ld_global_i64,
    ld_global_v2_nc,
    ld_global_v4,
    ld_global_v4_nc,
    mma_m16n8k16_bf16,
    st_global_u16,
    st_global_v4,
    warp_reduce_sum_f32,
)

_ZERO_I64 = Int64(0)


@cute.jit
def stage_mtp_pre_fc_norm(
    emb_in_addr: Int64,
    hid_in_addr: Int64,
    emb_w_addr: Int64,
    hid_w_addr: Int64,
    emb_out_addr: Int64,
    hid_out_addr: Int64,
    smem_f32: cute.Tensor,
    bidx: Int32,
    tidx: Int32,
    num_tokens: cutlass.Constexpr[int],
    num_blocks: cutlass.Constexpr[int],
) -> None:
    """Fused GemmaRMSNorm on `emb_in[M, 2048]` and `hid_in[M, 8192]`.

    CTAs `0..M-1` process `emb_in[t]` (first 256 threads, 8 BF16/thr = 2048),
    and CTAs `M..2*M-1` process `hid_in[t]` (all 512 threads, 16 BF16/thr = 8192),
    matching `fused_pre_fc_norms_split` in FP32 (`x * rrms * (1 + w)`).
    """
    warp_id = tidx >> Int32(5)  # 0..15
    lane_id = tidx & Int32(31)
    total_tasks: cutlass.Constexpr[int] = num_tokens * 2

    task = bidx
    while task < Int32(total_tasks):
        if task < Int32(num_tokens):
            # GemmaRMSNorm(2048) using threads 0..255 (8 warps x 32 thr x 8 BF16)
            t = task
            row_off = Int64(t) * Int64(HIDDEN) * Int64(2)
            col_byte = Int64(tidx) * Int64(16)
            e0a = Float32(0.0)
            e0b = Float32(0.0)
            e1a = Float32(0.0)
            e1b = Float32(0.0)
            e2a = Float32(0.0)
            e2b = Float32(0.0)
            e3a = Float32(0.0)
            e3b = Float32(0.0)
            if tidx < Int32(256):
                v0, v1, v2, v3 = ld_global_v4(emb_in_addr + row_off + col_byte)
                e0a, e0b = bf16x2_to_f32x2(v0)
                e1a, e1b = bf16x2_to_f32x2(v1)
                e2a, e2b = bf16x2_to_f32x2(v2)
                e3a, e3b = bf16x2_to_f32x2(v3)
                ssq = warp_reduce_sum_f32(
                    e0a * e0a
                    + e0b * e0b
                    + e1a * e1a
                    + e1b * e1b
                    + e2a * e2a
                    + e2b * e2b
                    + e3a * e3a
                    + e3b * e3b
                )
                if lane_id == Int32(0):
                    smem_f32[warp_id] = ssq
            cute.arch.sync_threads()
            if tidx < Int32(256):
                tot = (
                    smem_f32[0]
                    + smem_f32[1]
                    + smem_f32[2]
                    + smem_f32[3]
                    + smem_f32[4]
                    + smem_f32[5]
                    + smem_f32[6]
                    + smem_f32[7]
                )
                rrms = cute.math.rsqrt(
                    tot * Float32(1.0 / HIDDEN) + Float32(EPS), approx=False
                )
                w0, w1, w2, w3 = ld_global_v4_nc(emb_w_addr + col_byte)
                w0a, w0b = bf16x2_to_f32x2(w0)
                w1a, w1b = bf16x2_to_f32x2(w1)
                w2a, w2b = bf16x2_to_f32x2(w2)
                w3a, w3b = bf16x2_to_f32x2(w3)
                st_global_v4(
                    emb_out_addr + row_off + col_byte,
                    f32x2_to_bf16x2(
                        (e0a * rrms) * (w0a + Float32(1.0)),
                        (e0b * rrms) * (w0b + Float32(1.0)),
                    ),
                    f32x2_to_bf16x2(
                        (e1a * rrms) * (w1a + Float32(1.0)),
                        (e1b * rrms) * (w1b + Float32(1.0)),
                    ),
                    f32x2_to_bf16x2(
                        (e2a * rrms) * (w2a + Float32(1.0)),
                        (e2b * rrms) * (w2b + Float32(1.0)),
                    ),
                    f32x2_to_bf16x2(
                        (e3a * rrms) * (w3a + Float32(1.0)),
                        (e3b * rrms) * (w3b + Float32(1.0)),
                    ),
                )
            cute.arch.sync_threads()
        else:
            # GemmaRMSNorm(8192) using all 512 threads (16 BF16/thr = 2 x 16B)
            t = task - Int32(num_tokens)
            row_off = Int64(t) * Int64(HC_DIM) * Int64(2)
            c0_byte = Int64(tidx) * Int64(16)
            c1_byte = Int64(tidx + Int32(512)) * Int64(16)

            a0, a1, a2, a3 = ld_global_v4(hid_in_addr + row_off + c0_byte)
            b0, b1, b2, b3 = ld_global_v4(hid_in_addr + row_off + c1_byte)
            a0a, a0b = bf16x2_to_f32x2(a0)
            a1a, a1b = bf16x2_to_f32x2(a1)
            a2a, a2b = bf16x2_to_f32x2(a2)
            a3a, a3b = bf16x2_to_f32x2(a3)
            b0a, b0b = bf16x2_to_f32x2(b0)
            b1a, b1b = bf16x2_to_f32x2(b1)
            b2a, b2b = bf16x2_to_f32x2(b2)
            b3a, b3b = bf16x2_to_f32x2(b3)

            ssq = warp_reduce_sum_f32(
                a0a * a0a
                + a0b * a0b
                + a1a * a1a
                + a1b * a1b
                + a2a * a2a
                + a2b * a2b
                + a3a * a3a
                + a3b * a3b
                + b0a * b0a
                + b0b * b0b
                + b1a * b1a
                + b1b * b1b
                + b2a * b2a
                + b2b * b2b
                + b3a * b3a
                + b3b * b3b
            )
            if lane_id == Int32(0):
                smem_f32[warp_id] = ssq
            cute.arch.sync_threads()

            tot = Float32(0.0)
            for w in cutlass.range_constexpr(16):
                tot = tot + smem_f32[Int32(w)]
            rrms = cute.math.rsqrt(
                tot * Float32(1.0 / HC_DIM) + Float32(EPS), approx=False
            )

            wa0, wa1, wa2, wa3 = ld_global_v4_nc(hid_w_addr + c0_byte)
            wb0, wb1, wb2, wb3 = ld_global_v4_nc(hid_w_addr + c1_byte)
            wa0a, wa0b = bf16x2_to_f32x2(wa0)
            wa1a, wa1b = bf16x2_to_f32x2(wa1)
            wa2a, wa2b = bf16x2_to_f32x2(wa2)
            wa3a, wa3b = bf16x2_to_f32x2(wa3)
            wb0a, wb0b = bf16x2_to_f32x2(wb0)
            wb1a, wb1b = bf16x2_to_f32x2(wb1)
            wb2a, wb2b = bf16x2_to_f32x2(wb2)
            wb3a, wb3b = bf16x2_to_f32x2(wb3)

            st_global_v4(
                hid_out_addr + row_off + c0_byte,
                f32x2_to_bf16x2(
                    (a0a * rrms) * (wa0a + Float32(1.0)),
                    (a0b * rrms) * (wa0b + Float32(1.0)),
                ),
                f32x2_to_bf16x2(
                    (a1a * rrms) * (wa1a + Float32(1.0)),
                    (a1b * rrms) * (wa1b + Float32(1.0)),
                ),
                f32x2_to_bf16x2(
                    (a2a * rrms) * (wa2a + Float32(1.0)),
                    (a2b * rrms) * (wa2b + Float32(1.0)),
                ),
                f32x2_to_bf16x2(
                    (a3a * rrms) * (wa3a + Float32(1.0)),
                    (a3b * rrms) * (wa3b + Float32(1.0)),
                ),
            )
            st_global_v4(
                hid_out_addr + row_off + c1_byte,
                f32x2_to_bf16x2(
                    (b0a * rrms) * (wb0a + Float32(1.0)),
                    (b0b * rrms) * (wb0b + Float32(1.0)),
                ),
                f32x2_to_bf16x2(
                    (b1a * rrms) * (wb1a + Float32(1.0)),
                    (b1b * rrms) * (wb1b + Float32(1.0)),
                ),
                f32x2_to_bf16x2(
                    (b2a * rrms) * (wb2a + Float32(1.0)),
                    (b2b * rrms) * (wb2b + Float32(1.0)),
                ),
                f32x2_to_bf16x2(
                    (b3a * rrms) * (wb3a + Float32(1.0)),
                    (b3b * rrms) * (wb3b + Float32(1.0)),
                ),
            )
            cute.arch.sync_threads()
        task = task + Int32(num_blocks)


@cute.jit
def _project_rows_2048(
    x_addr: Int64,
    w_addr: Int64,
    out_addr: Int64,
    smem_f32: cute.Tensor,
    bidx: Int32,
    tidx: Int32,
    n_vecs: cutlass.Constexpr[int],
    n_out: cutlass.Constexpr[int],
    num_blocks: cutlass.Constexpr[int],
    s_addr: Int64,
    fp8_mode: cutlass.Constexpr[int],
) -> None:
    """Compute `[n_vecs, 2048] @ [n_out, 2048]^T -> [n_vecs, n_out]` BF16/FP8."""
    warp_id = tidx >> Int32(5)  # 0..15
    lane_id = tidx & Int32(31)
    x_stride: cutlass.Constexpr[int] = HIDDEN * 2  # 4096 bytes
    w_stride: cutlass.Constexpr[int] = HIDDEN if fp8_mode != 0 else HIDDEN * 2

    if cutlass.const_expr(n_vecs == 1):
        # 2 rows/warp, ZERO SMEM, ZERO sync_threads()!
        num_pairs: cutlass.Constexpr[int] = n_out // 2
        pair = warp_id * Int32(num_blocks) + bidx
        if cutlass.const_expr(fp8_mode == 0):
            k_lane = Int64(lane_id) * Int64(16)
            while pair < Int32(num_pairs):
                r0 = pair * Int32(2)
                w0_p = w_addr + Int64(r0) * Int64(w_stride) + k_lane
                w1_p = w0_p + Int64(w_stride)
                a0 = Float32(0.0)
                a1 = Float32(0.0)
                for kc in cutlass.range_constexpr(8):
                    ko = Int64(kc * 512)
                    x0, x1, x2, x3 = ld_global_v4(x_addr + ko + k_lane)
                    u0, u1, u2, u3 = ld_global_v4_nc(w0_p + ko)
                    v0, v1, v2, v3 = ld_global_v4_nc(w1_p + ko)
                    a0 = dot8_bf16(x0, x1, x2, x3, u0, u1, u2, u3, a0)
                    a1 = dot8_bf16(x0, x1, x2, x3, v0, v1, v2, v3, a1)
                s0 = warp_reduce_sum_f32(a0)
                s1 = warp_reduce_sum_f32(a1)
                if lane_id == Int32(0):
                    st_global_u16(out_addr + Int64(r0) * Int64(2), f32_to_bf16_u32(s0))
                    st_global_u16(
                        out_addr + Int64(r0 + Int32(1)) * Int64(2), f32_to_bf16_u32(s1)
                    )
                pair = pair + Int32(num_blocks * 16)
        else:
            k_lane_w = Int64(lane_id) * Int64(16)
            k_lane_x = Int64(lane_id) * Int64(32)
            k_blk_lane = lane_id >> Int32(3)
            sc_pt = (
                ld_global_f32(s_addr)
                if cutlass.const_expr(fp8_mode == 1)
                else Float32(1.0)
            )
            while pair < Int32(num_pairs):
                r0 = pair * Int32(2)
                w0_p = w_addr + Int64(r0) * Int64(w_stride) + k_lane_w
                w1_p = w0_p + Int64(w_stride)
                a0 = Float32(0.0)
                a1 = Float32(0.0)
                if cutlass.const_expr(fp8_mode == 1):
                    for kc in cutlass.range_constexpr(4):
                        kw = Int64(kc * 512)
                        kx = Int64(kc * 1024) + k_lane_x
                        xa0, xa1, xa2, xa3 = ld_global_v4(x_addr + kx)
                        xb0, xb1, xb2, xb3 = ld_global_v4(x_addr + kx + Int64(16))
                        u0, u1, u2, u3 = ld_global_v4_nc(w0_p + kw)
                        v0, v1, v2, v3 = ld_global_v4_nc(w1_p + kw)
                        a0 = dot16_bf16_fp8(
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
                            a0,
                        )
                        a1 = dot16_bf16_fp8(
                            xa0,
                            xa1,
                            xa2,
                            xa3,
                            xb0,
                            xb1,
                            xb2,
                            xb3,
                            v0,
                            v1,
                            v2,
                            v3,
                            a1,
                        )
                    a0 = a0 * sc_pt
                    a1 = a1 * sc_pt
                else:
                    n_blk = r0 >> Int32(7)
                    for kc in cutlass.range_constexpr(4):
                        kw = Int64(kc * 512)
                        kx = Int64(kc * 1024) + k_lane_x
                        k_blk = Int32(kc * 4) + k_blk_lane
                        sc = ld_global_f32(
                            s_addr + Int64(n_blk * Int32(16) + k_blk) * Int64(4)
                        )
                        xa0, xa1, xa2, xa3 = ld_global_v4(x_addr + kx)
                        xb0, xb1, xb2, xb3 = ld_global_v4(x_addr + kx + Int64(16))
                        u0, u1, u2, u3 = ld_global_v4_nc(w0_p + kw)
                        v0, v1, v2, v3 = ld_global_v4_nc(w1_p + kw)
                        a0 = (
                            a0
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
                            * sc
                        )
                        a1 = (
                            a1
                            + dot16_bf16_fp8(
                                xa0,
                                xa1,
                                xa2,
                                xa3,
                                xb0,
                                xb1,
                                xb2,
                                xb3,
                                v0,
                                v1,
                                v2,
                                v3,
                                Float32(0.0),
                            )
                            * sc
                        )
                s0 = warp_reduce_sum_f32(a0)
                s1 = warp_reduce_sum_f32(a1)
                if lane_id == Int32(0):
                    st_global_u16(out_addr + Int64(r0) * Int64(2), f32_to_bf16_u32(s0))
                    st_global_u16(
                        out_addr + Int64(r0 + Int32(1)) * Int64(2), f32_to_bf16_u32(s1)
                    )
                pair = pair + Int32(num_blocks * 16)
    else:
        # General Tensor Core MMA across arbitrary `n_vecs` (2..64) in 8-vec N-tiles!
        # 2 row tiles (32 rows) x 8 Split-K warps per CTA (256 K/warp = 2x128 blocks).
        rt = warp_id >> Int32(3)  # 0 or 1
        sk = warp_id & Int32(7)  # 0..7
        grp = lane_id >> Int32(2)  # 0..7
        tid = lane_id & Int32(3)  # 0..3
        k_base = sk * Int32(256) + tid * Int32(8)
        w_elem_bytes: cutlass.Constexpr[int] = 1 if fp8_mode != 0 else 2
        n_ntiles: cutlass.Constexpr[int] = (n_vecs + 7) // 8
        total_tiles: cutlass.Constexpr[int] = n_out // 32

        tile = bidx
        while tile < Int32(total_tiles):
            row_tile_base = tile * Int32(32) + rt * Int32(16)
            row0 = row_tile_base + grp
            w0_p = (
                w_addr
                + Int64(row0) * Int64(w_stride)
                + Int64(k_base) * Int64(w_elem_bytes)
            )
            w8_p = w0_p + Int64(8 * w_stride)

            for nt in cutlass.range_constexpr(n_ntiles):
                v_off: cutlass.Constexpr[int] = nt * 8
                xb = (
                    x_addr
                    + Int64(Int32(v_off) + grp) * Int64(x_stride)
                    + Int64(k_base) * Int64(2)
                )
                c0 = Float32(0.0)
                c1 = Float32(0.0)
                c2 = Float32(0.0)
                c3 = Float32(0.0)
                if cutlass.const_expr(fp8_mode == 0):
                    for chunk in cutlass.range_constexpr(4):
                        off = Int64(chunk * 128)
                        a00, a01, a02, a03 = ld_global_v4_nc(w0_p + off)
                        b00, b01, b02, b03 = ld_global_v4_nc(w8_p + off)
                        a10, a11, a12, a13 = ld_global_v4_nc(w0_p + off + Int64(64))
                        b10, b11, b12, b13 = ld_global_v4_nc(w8_p + off + Int64(64))
                        x00 = Uint32(0)
                        x01 = Uint32(0)
                        x02 = Uint32(0)
                        x03 = Uint32(0)
                        if Int32(v_off) + grp < Int32(n_vecs):
                            x00, x01, x02, x03 = ld_global_v4(xb + off)
                        c0, c1, c2, c3 = mma_m16n8k16_bf16(
                            a00, b00, a01, b01, x00, x01, c0, c1, c2, c3
                        )
                        c0, c1, c2, c3 = mma_m16n8k16_bf16(
                            a02, b02, a03, b03, x02, x03, c0, c1, c2, c3
                        )
                        if Int32(v_off) + grp < Int32(n_vecs):
                            x00, x01, x02, x03 = ld_global_v4(xb + off + Int64(64))
                        c0, c1, c2, c3 = mma_m16n8k16_bf16(
                            a10, b10, a11, b11, x00, x01, c0, c1, c2, c3
                        )
                        c0, c1, c2, c3 = mma_m16n8k16_bf16(
                            a12, b12, a13, b13, x02, x03, c0, c1, c2, c3
                        )
                else:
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
                            if Int32(v_off) + grp < Int32(n_vecs):
                                x00, x01, x02, x03 = ld_global_v4(xb + off_x)
                            p0, p1, p2, p3 = mma_m16n8k16_bf16(
                                a00, b00, a01, b01, x00, x01, p0, p1, p2, p3
                            )
                            p0, p1, p2, p3 = mma_m16n8k16_bf16(
                                a02, b02, a03, b03, x02, x03, p0, p1, p2, p3
                            )
                            if Int32(v_off) + grp < Int32(n_vecs):
                                x00, x01, x02, x03 = ld_global_v4(
                                    xb + off_x + Int64(64)
                                )
                            p0, p1, p2, p3 = mma_m16n8k16_bf16(
                                a10, b10, a11, b11, x00, x01, p0, p1, p2, p3
                            )
                            p0, p1, p2, p3 = mma_m16n8k16_bf16(
                                a12, b12, a13, b13, x02, x03, p0, p1, p2, p3
                            )
                        sc = Float32(1.0)
                        if cutlass.const_expr(fp8_mode == 1):
                            sc = ld_global_f32(s_addr)
                        else:
                            sc = ld_global_f32(
                                s_addr
                                + Int64(
                                    (row_tile_base >> Int32(7)) * Int32(16)
                                    + sk * Int32(2)
                                    + Int32(kb)
                                )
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

                if tidx < Int32(256):
                    rt_out = tidx >> Int32(7)
                    ln = (tidx >> Int32(2)) & Int32(31)
                    el = tidx & Int32(3)
                    out_v = Int32(v_off) + (ln & Int32(3)) * Int32(2) + (el & Int32(1))
                    if out_v < Int32(n_vecs):
                        tot = Float32(0.0)
                        w0_i = rt_out * Int32(8)
                        for w in cutlass.range_constexpr(8):
                            tot = (
                                tot
                                + smem_f32[
                                    ((w0_i + Int32(w)) * Int32(32) + ln) * Int32(4) + el
                                ]
                            )
                        out_row = (
                            tile * Int32(32)
                            + rt_out * Int32(16)
                            + (ln >> Int32(2))
                            + ((el >> Int32(1)) * Int32(8))
                        )
                        st_global_u16(
                            out_addr
                            + (Int64(out_v) * Int64(n_out) + Int64(out_row)) * Int64(2),
                            f32_to_bf16_u32(tot),
                        )
                cute.arch.sync_threads()
            tile = tile + Int32(num_blocks)


@cute.jit
def stage_mtp_fc_proj(
    emb_norm_addr: Int64,
    hid_norm_addr: Int64,
    w_fc_emb_addr: Int64,
    w_fc_hid_addr: Int64,
    emb_out_addr: Int64,
    hid_out_addr: Int64,
    smem_f32: cute.Tensor,
    bidx: Int32,
    tidx: Int32,
    num_tokens: cutlass.Constexpr[int],
    num_blocks: cutlass.Constexpr[int],
    tp_size: cutlass.Constexpr[int] = 1,
    s_fc_emb_addr: Int64 = _ZERO_I64,
    s_fc_hid_addr: Int64 = _ZERO_I64,
    fp8_mode: cutlass.Constexpr[int] = 0,
) -> None:
    """Compute local shards of `fc_embedding` and `fc_hidden`."""
    n_local: cutlass.Constexpr[int] = HIDDEN // tp_size
    _project_rows_2048(
        emb_norm_addr,
        w_fc_emb_addr,
        emb_out_addr,
        smem_f32,
        bidx,
        tidx,
        num_tokens,
        n_local,
        num_blocks,
        s_fc_emb_addr,
        fp8_mode,
    )
    _project_rows_2048(
        hid_norm_addr,
        w_fc_hid_addr,
        hid_out_addr,
        smem_f32,
        bidx,
        tidx,
        num_tokens * HC,
        n_local,
        num_blocks,
        s_fc_hid_addr,
        fp8_mode,
    )


@cute.jit
def stage_mtp_fc_gather_p2p(
    peer_bases_addr: Int64,
    p2p_slot_off: Int64,
    emb_dst_addr: Int64,
    hid_dst_addr: Int64,
    bidx: Int32,
    tidx: Int32,
    num_tokens: cutlass.Constexpr[int],
    num_blocks: cutlass.Constexpr[int],
    tp_size: cutlass.Constexpr[int],
) -> None:
    """AllGather column-parallel `fc_embedding` + `fc_hidden` shards over NVLink P2P."""
    n_local: cutlass.Constexpr[int] = HIDDEN // tp_size  # 1024, 512, 256
    shard_bytes: cutlass.Constexpr[int] = n_local * 2  # 2048, 1024, 512
    emb_shard_total: cutlass.Constexpr[int] = num_tokens * shard_bytes
    v4_per_shard: cutlass.Constexpr[int] = shard_bytes // 16  # 128, 64, 32
    total_vecs: cutlass.Constexpr[int] = num_tokens * (1 + HC)

    task = bidx
    while task < Int32(total_vecs):
        if tidx < Int32(tp_size * v4_per_shard):
            pr = tidx // Int32(v4_per_shard)
            c_idx = tidx % Int32(v4_per_shard)
            peer_slot = ld_global_i64(peer_bases_addr + Int64(pr * 8)) + p2p_slot_off
            if task < Int32(num_tokens):
                src = (
                    peer_slot
                    + Int64(task) * Int64(shard_bytes)
                    + Int64(c_idx) * Int64(16)
                )
                dst = (
                    emb_dst_addr
                    + Int64(task) * Int64(HIDDEN * 2)
                    + Int64(pr * n_local) * Int64(2)
                    + Int64(c_idx) * Int64(16)
                )
                v0, v1, v2, v3 = ld_global_v4(src)
                st_global_v4(dst, v0, v1, v2, v3)
            else:
                hv = task - Int32(num_tokens)
                src = (
                    peer_slot
                    + Int64(emb_shard_total)
                    + Int64(hv) * Int64(shard_bytes)
                    + Int64(c_idx) * Int64(16)
                )
                dst = (
                    hid_dst_addr
                    + Int64(hv) * Int64(HIDDEN * 2)
                    + Int64(pr * n_local) * Int64(2)
                    + Int64(c_idx) * Int64(16)
                )
                v0, v1, v2, v3 = ld_global_v4(src)
                st_global_v4(dst, v0, v1, v2, v3)
        task = task + Int32(num_blocks)
