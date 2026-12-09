# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ManifoldKV-v2 planar head-major paged store, DC-gated unpack, and dequantization ops.

Implements the complete ManifoldKV-v2 wire format in-tree (CUDA & Intel XPU):
  - Planar head-major sub-blocks `(num_blocks * n_sub, Hk, sub_bytes)` (zero-copy
  view)
  - Per-sub-block FP8 E4M3FN rotated DC means `(k_mu, v_mu)`
  - 0-byte sign-bit per-token DC gate `g_t` encoded in bit 15 of `int16`-bitcast
  FP16 scale
  - Exact finite-D projection scale `s_t* = ||y_t||_2^2 / <q_t, y_t>` (0 extra bits)
  - Optional fused post-RoPE Cauchy-Schwarz key preconditioning `R_k = diag(d_inv) @
  R`
  - Optional exact BF16/FP16 sink preservation for positions 0..3
"""

from __future__ import annotations

import torch

from vllm.logger import init_logger
from vllm.v1.attention.ops.manifold.format import (
    LM_DELTA,
    NUM_EXACT_SINKS,
    ManifoldPreset,
    dc_subblock_size,
    get_lloyd_max_5b_pos,
    get_lloyd_max_codebook,
    pack_bits,
    pack_scale_gate_u16,
    slot_size,
    subblock_layout,
    unpack_bits,
    unpack_scale_gate_u16,
)

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except Exception:
    HAVE_TRITON = False

logger = init_logger(__name__)


def _is_graph_capturing(device: torch.device) -> bool:
    if device.type == "cuda":
        return torch.cuda.is_current_stream_capturing()
    if device.type == "xpu":
        fn = getattr(torch.xpu, "is_current_stream_capturing", None)
        return bool(fn()) if fn is not None else False
    return False


if HAVE_TRITON:

    @triton.jit
    def _fp8_e4m3_to_fp32(b):
        """Hardware-independent IEEE/OCP float8_e4m3fn uint8 -> fp32 (guards NaN
        0x7F/0xFF)."""
        bi = b.to(tl.int32)
        e = (bi >> 3) & 15
        m = bi & 7
        s = (bi >> 7) & 1
        nrm = ((s << 31) | ((e + 120) << 23) | (m << 20)).to(tl.float32, bitcast=True)
        sub = m.to(tl.float32) * 0.001953125
        val = tl.where(e == 0, tl.where(s == 1, -sub, sub), nrm)
        return tl.where((e == 15) & (m == 7), 0.0, val)

    @triton.jit
    def _fp32_to_fp8_e4m3_u8(x):
        """Portable IEEE-754 fp32 -> FP8 E4M3FN uint8 (round-to-nearest-even, clamp
        ±448)."""
        xf = tl.maximum(tl.minimum(x.to(tl.float32), 448.0), -448.0)
        bits = xf.to(tl.uint32, bitcast=True)
        sign = (bits >> 24) & 0x80
        abs_b = bits & 0x7FFFFFFF
        exp = (abs_b >> 23).to(tl.int32) - 127
        mant = abs_b & 0x7FFFFF

        e_norm = exp + 7
        lsb = (mant >> 20) & 1
        m_round = (mant + 0x7FFFF + lsb) >> 20
        carry = m_round >> 3
        e_out = e_norm + carry.to(tl.int32)
        m_out = tl.where(carry != 0, 0, m_round & 7)
        m_out = tl.where((e_out >= 15) & (m_out > 6), 6, m_out)
        e_out = tl.minimum(e_out, 15)
        norm_u8 = ((e_out.to(tl.uint32) << 3) | m_out).to(tl.uint32)

        full_m = 0x800000 | mant
        sh = tl.maximum(tl.minimum(14 - exp, 24), 1).to(tl.uint32)
        half = (1 << (sh - 1)).to(tl.uint32)
        sub_lsb = (full_m >> sh) & 1
        m_sub = (full_m + half - 1 + sub_lsb) >> sh
        sub_u8 = tl.where(m_sub >= 8, 8, m_sub)

        mag_u8 = tl.where(
            exp >= -6,
            norm_u8,
            tl.where(exp >= -10, sub_u8, 0),
        )
        return (sign | mag_u8).to(tl.uint8)

    @triton.jit
    def _dc_compute_gate_and_mu_tiled(
        k_ptr,
        v_ptr,
        sink_mask_ptr,
        sub_tok_idx_ptr,
        sub_base,
        pid_m,
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        pid_h,
        KMU_OFF: tl.constexpr,
        VMU_OFF: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        CONTIG_TOK: tl.constexpr,
        HAS_SINK_MASK: tl.constexpr,
    ):
        """Compute FP16 rotated DC means (written to sub_base) without holding full
        (SUB_BLK, HEAD_DIM) FP32 tiles for both K and V simultaneously."""
        offs_d = tl.arange(0, HEAD_DIM)
        USE_SPLIT: tl.constexpr = (HEAD_DIM >= 256) and (SUB_BLK >= 32)
        if not USE_SPLIT:
            offs_t = tl.arange(0, SUB_BLK)
            if CONTIG_TOK:
                tok_idx = (pid_m * SUB_BLK + offs_t).to(tl.int64)
            else:
                tok_idx = tl.load(sub_tok_idx_ptr + pid_m * SUB_BLK + offs_t).to(
                    tl.int64
                )
            k = tl.load(
                k_ptr
                + tok_idx[:, None] * stride_kn
                + pid_h * stride_kh
                + offs_d[None, :]
            ).to(tl.float32)
            k_e = tl.sum(k * k, axis=1)
            if HAS_SINK_MASK:
                w = tl.where(tl.load(sink_mask_ptr + tok_idx) != 0, 0.0, 1.0)
            else:
                k_norm = tl.sqrt(tl.maximum(k_e, 1e-12))
                m0 = tl.sum(k_norm, axis=0) / SUB_BLK
                w0 = tl.where(k_norm <= 2.0 * tl.maximum(m0, 1e-6), 1.0, 0.0)
                c0 = tl.maximum(tl.sum(w0, axis=0), 1.0)
                m1 = tl.sum(k_norm * w0, axis=0) / c0
                w = tl.where(k_norm <= 3.0 * tl.maximum(m1, 1e-6), 1.0, 0.0)
            cnt = tl.maximum(tl.sum(w, axis=0), 1.0)
            k_mean = tl.sum(k * w[:, None], axis=0) / cnt
            k_mu_f16 = tl.maximum(tl.minimum(k_mean, 65504.0), -65504.0).to(tl.float16)
            tl.store(
                (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d,
                k_mu_f16,
            )
            v = tl.load(
                v_ptr
                + tok_idx[:, None] * stride_vn
                + pid_h * stride_vh
                + offs_d[None, :]
            ).to(tl.float32)
            v_mean = tl.sum(v * w[:, None], axis=0) / cnt
            v_mu_f16 = tl.maximum(tl.minimum(v_mean, 65504.0), -65504.0).to(tl.float16)
            tl.store(
                (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d,
                v_mu_f16,
            )
            return k_mu_f16.to(tl.float32), v_mu_f16.to(tl.float32)

        # Split SUB_BLK into 2 halves so peak live tile <= (32, D) (~32 KiB @ D=256)
        HALF_T: tl.constexpr = SUB_BLK // 2
        offs_h = tl.arange(0, HALF_T)
        if CONTIG_TOK:
            tok0 = (pid_m * SUB_BLK + offs_h).to(tl.int64)
            tok1 = (pid_m * SUB_BLK + HALF_T + offs_h).to(tl.int64)
        else:
            tok0 = tl.load(sub_tok_idx_ptr + pid_m * SUB_BLK + offs_h).to(tl.int64)
            tok1 = tl.load(sub_tok_idx_ptr + pid_m * SUB_BLK + HALF_T + offs_h).to(
                tl.int64
            )
        k0 = tl.load(
            k_ptr + tok0[:, None] * stride_kn + pid_h * stride_kh + offs_d[None, :]
        ).to(tl.float32)
        ke0 = tl.sum(k0 * k0, axis=1)
        k1 = tl.load(
            k_ptr + tok1[:, None] * stride_kn + pid_h * stride_kh + offs_d[None, :]
        ).to(tl.float32)
        ke1 = tl.sum(k1 * k1, axis=1)
        if HAS_SINK_MASK:
            w_lo = tl.where(tl.load(sink_mask_ptr + tok0) != 0, 0.0, 1.0)
            w_hi = tl.where(tl.load(sink_mask_ptr + tok1) != 0, 0.0, 1.0)
        else:
            kn0 = tl.sqrt(tl.maximum(ke0, 1e-12))
            kn1 = tl.sqrt(tl.maximum(ke1, 1e-12))
            m0 = (tl.sum(kn0, axis=0) + tl.sum(kn1, axis=0)) / SUB_BLK
            t0_thr = 2.0 * tl.maximum(m0, 1e-6)
            w0_lo = tl.where(kn0 <= t0_thr, 1.0, 0.0)
            w0_hi = tl.where(kn1 <= t0_thr, 1.0, 0.0)
            c0 = tl.maximum(tl.sum(w0_lo, axis=0) + tl.sum(w0_hi, axis=0), 1.0)
            m1 = (tl.sum(kn0 * w0_lo, axis=0) + tl.sum(kn1 * w0_hi, axis=0)) / c0
            t1_thr = 3.0 * tl.maximum(m1, 1e-6)
            w_lo = tl.where(kn0 <= t1_thr, 1.0, 0.0)
            w_hi = tl.where(kn1 <= t1_thr, 1.0, 0.0)
        cnt = tl.maximum(tl.sum(w_lo, axis=0) + tl.sum(w_hi, axis=0), 1.0)
        k_mean = (
            tl.sum(k0 * w_lo[:, None], axis=0) + tl.sum(k1 * w_hi[:, None], axis=0)
        ) / cnt
        k_mu_f16 = tl.maximum(tl.minimum(k_mean, 65504.0), -65504.0).to(tl.float16)
        tl.store(
            (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d,
            k_mu_f16,
        )
        v0 = tl.load(
            v_ptr + tok0[:, None] * stride_vn + pid_h * stride_vh + offs_d[None, :]
        ).to(tl.float32)
        v1 = tl.load(
            v_ptr + tok1[:, None] * stride_vn + pid_h * stride_vh + offs_d[None, :]
        ).to(tl.float32)
        v_mean = (
            tl.sum(v0 * w_lo[:, None], axis=0) + tl.sum(v1 * w_hi[:, None], axis=0)
        ) / cnt
        v_mu_f16 = tl.maximum(tl.minimum(v_mean, 65504.0), -65504.0).to(tl.float16)
        tl.store(
            (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d,
            v_mu_f16,
        )
        return k_mu_f16.to(tl.float32), v_mu_f16.to(tl.float32)

    @triton.jit
    def _manifold_dc_scatter_kernel(
        k_rot_ptr,  # (N, Hk, D) fp32/bf16/fp16 (modified in-place)
        v_rot_ptr,  # (N, Hk, D) fp32/bf16/fp16 (modified in-place)
        k_gate_ptr,  # (N, Hk) uint8
        v_gate_ptr,  # (N, Hk) uint8
        kv_sub_ptr,  # (num_blocks, n_sub, Hk, sub_bytes) uint8
        sub_tok_idx_ptr,  # (M, SUB_BLK) int32 (unused if CONTIG_TOK)
        sub_ids_ptr,  # (M,) int64/int32
        sink_mask_ptr,  # (N,) uint8 (unused if not HAS_SINK_MASK)
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        stride_gn,
        stride_gh,
        stride_cb,
        stride_cs,
        stride_ch,
        KMU_OFF: tl.constexpr,
        VMU_OFF: tl.constexpr,
        N_SUB: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        CONTIG_TOK: tl.constexpr,
        HAS_SINK_MASK: tl.constexpr,
    ):
        """Fused per-sub-block FP16 rotated DC mean, outlier-safe averaging, and
        sign-bit gating (tiled along SUB_BLK to stay spill-free up to D=256)."""
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)

        sub_id = tl.load(sub_ids_ptr + pid_m).to(tl.int64)
        blk = sub_id // N_SUB
        sib = sub_id - blk * N_SUB
        sub_base = kv_sub_ptr + blk * stride_cb + sib * stride_cs + pid_h * stride_ch

        k_mu_f, v_mu_f = _dc_compute_gate_and_mu_tiled(
            k_rot_ptr,
            v_rot_ptr,
            sink_mask_ptr,
            sub_tok_idx_ptr,
            sub_base,
            pid_m,
            stride_kn,
            stride_kh,
            stride_vn,
            stride_vh,
            pid_h,
            KMU_OFF=KMU_OFF,
            VMU_OFF=VMU_OFF,
            SUB_BLK=SUB_BLK,
            HEAD_DIM=HEAD_DIM,
            CONTIG_TOK=CONTIG_TOK,
            HAS_SINK_MASK=HAS_SINK_MASK,
        )

        offs_d = tl.arange(0, HEAD_DIM)
        TILE_T: tl.constexpr = 16 if (HEAD_DIM >= 256 and SUB_BLK >= 32) else SUB_BLK
        for tb in tl.static_range(0, SUB_BLK, TILE_T):
            offs_t = tb + tl.arange(0, TILE_T)
            if CONTIG_TOK:
                tok_idx = (pid_m * SUB_BLK + offs_t).to(tl.int64)
            else:
                tok_idx = tl.load(sub_tok_idx_ptr + pid_m * SUB_BLK + offs_t).to(
                    tl.int64
                )
            k_ptrs = (
                k_rot_ptr
                + tok_idx[:, None] * stride_kn
                + pid_h * stride_kh
                + offs_d[None, :]
            )
            k = tl.load(k_ptrs).to(tl.float32)
            k_e = tl.sum(k * k, axis=1)
            kd = k - k_mu_f[None, :]
            gk = tl.sum(kd * kd, axis=1) < k_e
            k_res = tl.where(gk[:, None], kd, k)
            tl.store(k_ptrs, k_res.to(k_rot_ptr.dtype.element_ty))
            tl.store(
                k_gate_ptr + tok_idx * stride_gn + pid_h * stride_gh,
                gk.to(tl.uint8),
            )

            v_ptrs = (
                v_rot_ptr
                + tok_idx[:, None] * stride_vn
                + pid_h * stride_vh
                + offs_d[None, :]
            )
            v = tl.load(v_ptrs).to(tl.float32)
            v_e = tl.sum(v * v, axis=1)
            vd = v - v_mu_f[None, :]
            gv = tl.sum(vd * vd, axis=1) < v_e
            v_res = tl.where(gv[:, None], vd, v)
            tl.store(v_ptrs, v_res.to(v_rot_ptr.dtype.element_ty))
            tl.store(
                v_gate_ptr + tok_idx * stride_gn + pid_h * stride_gh,
                gv.to(tl.uint8),
            )

    @triton.jit
    def _pack_sc_gate_i16(sc_f32, gate_u8):
        """Encode positive FP16 scale (bits 0..14) + 1-bit gate (bit 15) into int16."""
        sc_pos = tl.minimum(tl.maximum(tl.abs(sc_f32), 0.0), 65504.0).to(tl.float16)
        sc_bits = sc_pos.to(tl.int16, bitcast=True).to(tl.int32) & 0x7FFF
        g_bits = (gate_u8.to(tl.int32) & 1) << 15
        return (sc_bits | g_bits).to(tl.int16)

    @triton.jit
    def _decode_sc_gate_i16(raw_i16):
        """Unpack (positive_fp32_scale, float32_gate_0_or_1) from int16."""
        ui = raw_i16.to(tl.int32)
        gate = ((ui >> 15) & 1).to(tl.float32)
        mag_i16 = (ui & 0x7FFF).to(tl.int16)
        sc = mag_i16.to(tl.float16, bitcast=True).to(tl.float32)
        return sc, gate

    @triton.jit
    def _load_thr15(thr_ptr):
        return (
            tl.load(thr_ptr + 0),
            tl.load(thr_ptr + 1),
            tl.load(thr_ptr + 2),
            tl.load(thr_ptr + 3),
            tl.load(thr_ptr + 4),
            tl.load(thr_ptr + 5),
            tl.load(thr_ptr + 6),
            tl.load(thr_ptr + 7),
            tl.load(thr_ptr + 8),
            tl.load(thr_ptr + 9),
            tl.load(thr_ptr + 10),
            tl.load(thr_ptr + 11),
            tl.load(thr_ptr + 12),
            tl.load(thr_ptr + 13),
            tl.load(thr_ptr + 14),
        )

    @triton.jit
    def _bsearch_4b_reg(
        z, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14
    ):
        """Branchless 4-level balanced decision tree in registers -> [0..15]."""
        r3 = z >= t7
        idx = tl.where(r3, 8, 0)
        r2 = z >= tl.where(r3, t11, t3)
        idx = idx + tl.where(r2, 4, 0)
        r1 = z >= tl.where(r3, tl.where(r2, t13, t9), tl.where(r2, t5, t1))
        idx = idx + tl.where(r1, 2, 0)
        t_leaf = tl.where(
            r3,
            tl.where(r2, tl.where(r1, t14, t12), tl.where(r1, t10, t8)),
            tl.where(r2, tl.where(r1, t6, t4), tl.where(r1, t2, t0)),
        )
        return idx + tl.where(z >= t_leaf, 1, 0)

    @triton.jit
    def _bsearch_4b(z, thr_ptr):
        """Compatibility wrapper using branchless register threshold tree."""
        t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14 = _load_thr15(
            thr_ptr
        )
        return _bsearch_4b_reg(
            z, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14
        )

    @triton.jit
    def _fused_store_2b_side(
        src_ptr,
        stride_n,
        stride_h,
        pid_m,
        pid_h,
        sub_base,
        cb_ptr,
        thr_ptr,
        CODES_OFF: tl.constexpr,
        SC_OFF: tl.constexpr,
        MU_OFF: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        INV_ONE_MINUS_DELTA: tl.constexpr,
    ):
        PACK_D: tl.constexpr = HEAD_DIM // 4
        offs_p = tl.arange(0, PACK_D)
        c0 = tl.load(cb_ptr + 0)
        c1 = tl.load(cb_ptr + 1)
        c2 = tl.load(cb_ptr + 2)
        c3 = tl.load(cb_ptr + 3)
        t0 = tl.load(thr_ptr + 0)
        t1 = tl.load(thr_ptr + 1)
        t2 = tl.load(thr_ptr + 2)
        mu_ptr = (sub_base + MU_OFF).to(tl.pointer_type(tl.float16))
        mu0 = tl.load(mu_ptr + offs_p * 4 + 0).to(tl.float32)
        mu1 = tl.load(mu_ptr + offs_p * 4 + 1).to(tl.float32)
        mu2 = tl.load(mu_ptr + offs_p * 4 + 2).to(tl.float32)
        mu3 = tl.load(mu_ptr + offs_p * 4 + 3).to(tl.float32)

        TILE_T: tl.constexpr = (
            8
            if (HEAD_DIM >= 256 and SUB_BLK >= 8)
            else (16 if SUB_BLK >= 16 else SUB_BLK)
        )
        for tb in tl.static_range(0, SUB_BLK, TILE_T):
            offs_t = tb + tl.arange(0, TILE_T)
            tok_idx = (pid_m * SUB_BLK + offs_t).to(tl.int64)
            base_p = (
                src_ptr
                + tok_idx[:, None] * stride_n
                + pid_h * stride_h
                + offs_p[None, :] * 4
            )
            x0 = tl.load(base_p + 0).to(tl.float32)
            x1 = tl.load(base_p + 1).to(tl.float32)
            x2 = tl.load(base_p + 2).to(tl.float32)
            x3 = tl.load(base_p + 3).to(tl.float32)
            x_sq = tl.sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3, axis=1)
            d0 = x0 - mu0[None, :]
            d1 = x1 - mu1[None, :]
            d2 = x2 - mu2[None, :]
            d3 = x3 - mu3[None, :]
            d_sq = tl.sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3, axis=1)
            g = d_sq < x_sq
            u0 = tl.where(g[:, None], d0, x0)
            u1 = tl.where(g[:, None], d1, x1)
            u2 = tl.where(g[:, None], d2, x2)
            u3 = tl.where(g[:, None], d3, x3)
            u_sq = tl.where(g, d_sq, x_sq)
            inv_rms = 1.0 / tl.sqrt(u_sq / HEAD_DIM + 1e-12)
            z0 = u0 * inv_rms[:, None]
            z1 = u1 * inv_rms[:, None]
            z2 = u2 * inv_rms[:, None]
            z3 = u3 * inv_rms[:, None]
            q0 = (
                (z0 >= t0).to(tl.uint32)
                + (z0 >= t1).to(tl.uint32)
                + (z0 >= t2).to(tl.uint32)
            )
            q1 = (
                (z1 >= t0).to(tl.uint32)
                + (z1 >= t1).to(tl.uint32)
                + (z1 >= t2).to(tl.uint32)
            )
            q2 = (
                (z2 >= t0).to(tl.uint32)
                + (z2 >= t1).to(tl.uint32)
                + (z2 >= t2).to(tl.uint32)
            )
            q3 = (
                (z3 >= t0).to(tl.uint32)
                + (z3 >= t1).to(tl.uint32)
                + (z3 >= t2).to(tl.uint32)
            )
            qv0 = tl.where(
                q0 == 0, c0, tl.where(q0 == 1, c1, tl.where(q0 == 2, c2, c3))
            )
            qv1 = tl.where(
                q1 == 0, c0, tl.where(q1 == 1, c1, tl.where(q1 == 2, c2, c3))
            )
            qv2 = tl.where(
                q2 == 0, c0, tl.where(q2 == 1, c1, tl.where(q2 == 2, c2, c3))
            )
            qv3 = tl.where(
                q3 == 0, c0, tl.where(q3 == 1, c1, tl.where(q3 == 2, c2, c3))
            )
            num = tl.sum(u0 * qv0 + u1 * qv1 + u2 * qv2 + u3 * qv3, axis=1)
            if USE_PROJ_EXACT:
                sc = tl.where(num > 1e-12, u_sq / (num + 1e-12), 0.0)
            else:
                den = (
                    tl.sum(qv0 * qv0 + qv1 * qv1 + qv2 * qv2 + qv3 * qv3, axis=1)
                    + 1e-12
                )
                sc = (num / den) * INV_ONE_MINUS_DELTA
            packed = (q0 | (q1 << 2) | (q2 << 4) | (q3 << 6)).to(tl.uint8)
            tl.store(
                sub_base + CODES_OFF + offs_t[:, None] * PACK_D + offs_p[None, :],
                packed,
            )
            tl.store(
                (sub_base + SC_OFF).to(tl.pointer_type(tl.int16)) + offs_t,
                _pack_sc_gate_i16(sc, g.to(tl.uint8)),
            )

    @triton.jit
    def _fused_store_4b_side(
        src_ptr,
        stride_n,
        stride_h,
        pid_m,
        pid_h,
        sub_base,
        cb_ptr,
        thr_ptr,
        CODES_OFF: tl.constexpr,
        SC_OFF: tl.constexpr,
        MU_OFF: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        INV_ONE_MINUS_DELTA: tl.constexpr,
    ):
        PACK_D: tl.constexpr = HEAD_DIM // 2
        offs_p = tl.arange(0, PACK_D)
        t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14 = _load_thr15(
            thr_ptr
        )
        mu_ptr = (sub_base + MU_OFF).to(tl.pointer_type(tl.float16))
        mu0 = tl.load(mu_ptr + offs_p * 2 + 0).to(tl.float32)
        mu1 = tl.load(mu_ptr + offs_p * 2 + 1).to(tl.float32)

        TILE_T: tl.constexpr = (
            8
            if (HEAD_DIM >= 256 and SUB_BLK >= 8)
            else (16 if SUB_BLK >= 16 else SUB_BLK)
        )
        for tb in tl.static_range(0, SUB_BLK, TILE_T):
            offs_t = tb + tl.arange(0, TILE_T)
            tok_idx = (pid_m * SUB_BLK + offs_t).to(tl.int64)
            base_p = (
                src_ptr
                + tok_idx[:, None] * stride_n
                + pid_h * stride_h
                + offs_p[None, :] * 2
            )
            x0 = tl.load(base_p + 0).to(tl.float32)
            x1 = tl.load(base_p + 1).to(tl.float32)
            x_sq = tl.sum(x0 * x0 + x1 * x1, axis=1)
            d0 = x0 - mu0[None, :]
            d1 = x1 - mu1[None, :]
            d_sq = tl.sum(d0 * d0 + d1 * d1, axis=1)
            g = d_sq < x_sq
            u0 = tl.where(g[:, None], d0, x0)
            u1 = tl.where(g[:, None], d1, x1)
            u_sq = tl.where(g, d_sq, x_sq)
            inv_rms = 1.0 / tl.sqrt(u_sq / HEAD_DIM + 1e-12)
            q0 = _bsearch_4b_reg(
                u0 * inv_rms[:, None],
                t0,
                t1,
                t2,
                t3,
                t4,
                t5,
                t6,
                t7,
                t8,
                t9,
                t10,
                t11,
                t12,
                t13,
                t14,
            )
            q1 = _bsearch_4b_reg(
                u1 * inv_rms[:, None],
                t0,
                t1,
                t2,
                t3,
                t4,
                t5,
                t6,
                t7,
                t8,
                t9,
                t10,
                t11,
                t12,
                t13,
                t14,
            )
            qv0 = tl.load(cb_ptr + q0)
            qv1 = tl.load(cb_ptr + q1)
            num = tl.sum(u0 * qv0 + u1 * qv1, axis=1)
            if USE_PROJ_EXACT:
                sc = tl.where(num > 1e-12, u_sq / (num + 1e-12), 0.0)
            else:
                den = tl.sum(qv0 * qv0 + qv1 * qv1, axis=1) + 1e-12
                sc = (num / den) * INV_ONE_MINUS_DELTA
            tl.store(
                sub_base + CODES_OFF + offs_t[:, None] * PACK_D + offs_p[None, :],
                (q0 | (q1 << 4)).to(tl.uint8),
            )
            tl.store(
                (sub_base + SC_OFF).to(tl.pointer_type(tl.int16)) + offs_t,
                _pack_sc_gate_i16(sc, g.to(tl.uint8)),
            )

    @triton.jit
    def _fused_store_5b_side(
        src_ptr,
        stride_n,
        stride_h,
        pid_m,
        pid_h,
        sub_base,
        cb_pos_ptr,
        thr_pos_ptr,
        CODES_OFF: tl.constexpr,
        SC_OFF: tl.constexpr,
        MU_OFF: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        INV_ONE_MINUS_DELTA: tl.constexpr,
    ):
        N_GRP: tl.constexpr = HEAD_DIM // 8
        HALF_D: tl.constexpr = HEAD_DIM // 2
        PACK_D: tl.constexpr = (HEAD_DIM * 5) // 8
        g_idx = tl.arange(0, N_GRP)
        t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14 = _load_thr15(
            thr_pos_ptr
        )
        mu_ptr = (sub_base + MU_OFF).to(tl.pointer_type(tl.float16))
        mu0 = tl.load(mu_ptr + g_idx * 8 + 0).to(tl.float32)
        mu1 = tl.load(mu_ptr + g_idx * 8 + 1).to(tl.float32)
        mu2 = tl.load(mu_ptr + g_idx * 8 + 2).to(tl.float32)
        mu3 = tl.load(mu_ptr + g_idx * 8 + 3).to(tl.float32)
        mu4 = tl.load(mu_ptr + g_idx * 8 + 4).to(tl.float32)
        mu5 = tl.load(mu_ptr + g_idx * 8 + 5).to(tl.float32)
        mu6 = tl.load(mu_ptr + g_idx * 8 + 6).to(tl.float32)
        mu7 = tl.load(mu_ptr + g_idx * 8 + 7).to(tl.float32)

        TILE_T: tl.constexpr = (
            8
            if (HEAD_DIM >= 256 and SUB_BLK >= 8)
            else (16 if SUB_BLK >= 16 else SUB_BLK)
        )
        for tb in tl.static_range(0, SUB_BLK, TILE_T):
            offs_t = tb + tl.arange(0, TILE_T)
            tok_idx = (pid_m * SUB_BLK + offs_t).to(tl.int64)
            base_p = (
                src_ptr
                + tok_idx[:, None] * stride_n
                + pid_h * stride_h
                + g_idx[None, :] * 8
            )
            x0 = tl.load(base_p + 0).to(tl.float32)
            x1 = tl.load(base_p + 1).to(tl.float32)
            x2 = tl.load(base_p + 2).to(tl.float32)
            x3 = tl.load(base_p + 3).to(tl.float32)
            x4 = tl.load(base_p + 4).to(tl.float32)
            x5 = tl.load(base_p + 5).to(tl.float32)
            x6 = tl.load(base_p + 6).to(tl.float32)
            x7 = tl.load(base_p + 7).to(tl.float32)
            x_sq = tl.sum(
                x0 * x0
                + x1 * x1
                + x2 * x2
                + x3 * x3
                + x4 * x4
                + x5 * x5
                + x6 * x6
                + x7 * x7,
                axis=1,
            )
            d0 = x0 - mu0[None, :]
            d1 = x1 - mu1[None, :]
            d2 = x2 - mu2[None, :]
            d3 = x3 - mu3[None, :]
            d4 = x4 - mu4[None, :]
            d5 = x5 - mu5[None, :]
            d6 = x6 - mu6[None, :]
            d7 = x7 - mu7[None, :]
            d_sq = tl.sum(
                d0 * d0
                + d1 * d1
                + d2 * d2
                + d3 * d3
                + d4 * d4
                + d5 * d5
                + d6 * d6
                + d7 * d7,
                axis=1,
            )
            gt = d_sq < x_sq
            u0 = tl.where(gt[:, None], d0, x0)
            u1 = tl.where(gt[:, None], d1, x1)
            u2 = tl.where(gt[:, None], d2, x2)
            u3 = tl.where(gt[:, None], d3, x3)
            u4 = tl.where(gt[:, None], d4, x4)
            u5 = tl.where(gt[:, None], d5, x5)
            u6 = tl.where(gt[:, None], d6, x6)
            u7 = tl.where(gt[:, None], d7, x7)
            u_sq = tl.where(gt, d_sq, x_sq)
            inv_rms = 1.0 / tl.sqrt(u_sq / HEAD_DIM + 1e-12)
            s0 = (u0 < 0.0).to(tl.uint32)
            m0 = _bsearch_4b_reg(
                tl.abs(u0) * inv_rms[:, None],
                t0,
                t1,
                t2,
                t3,
                t4,
                t5,
                t6,
                t7,
                t8,
                t9,
                t10,
                t11,
                t12,
                t13,
                t14,
            )
            s1 = (u1 < 0.0).to(tl.uint32)
            m1 = _bsearch_4b_reg(
                tl.abs(u1) * inv_rms[:, None],
                t0,
                t1,
                t2,
                t3,
                t4,
                t5,
                t6,
                t7,
                t8,
                t9,
                t10,
                t11,
                t12,
                t13,
                t14,
            )
            s2 = (u2 < 0.0).to(tl.uint32)
            m2 = _bsearch_4b_reg(
                tl.abs(u2) * inv_rms[:, None],
                t0,
                t1,
                t2,
                t3,
                t4,
                t5,
                t6,
                t7,
                t8,
                t9,
                t10,
                t11,
                t12,
                t13,
                t14,
            )
            s3 = (u3 < 0.0).to(tl.uint32)
            m3 = _bsearch_4b_reg(
                tl.abs(u3) * inv_rms[:, None],
                t0,
                t1,
                t2,
                t3,
                t4,
                t5,
                t6,
                t7,
                t8,
                t9,
                t10,
                t11,
                t12,
                t13,
                t14,
            )
            s4 = (u4 < 0.0).to(tl.uint32)
            m4 = _bsearch_4b_reg(
                tl.abs(u4) * inv_rms[:, None],
                t0,
                t1,
                t2,
                t3,
                t4,
                t5,
                t6,
                t7,
                t8,
                t9,
                t10,
                t11,
                t12,
                t13,
                t14,
            )
            s5 = (u5 < 0.0).to(tl.uint32)
            m5 = _bsearch_4b_reg(
                tl.abs(u5) * inv_rms[:, None],
                t0,
                t1,
                t2,
                t3,
                t4,
                t5,
                t6,
                t7,
                t8,
                t9,
                t10,
                t11,
                t12,
                t13,
                t14,
            )
            s6 = (u6 < 0.0).to(tl.uint32)
            m6 = _bsearch_4b_reg(
                tl.abs(u6) * inv_rms[:, None],
                t0,
                t1,
                t2,
                t3,
                t4,
                t5,
                t6,
                t7,
                t8,
                t9,
                t10,
                t11,
                t12,
                t13,
                t14,
            )
            s7 = (u7 < 0.0).to(tl.uint32)
            m7 = _bsearch_4b_reg(
                tl.abs(u7) * inv_rms[:, None],
                t0,
                t1,
                t2,
                t3,
                t4,
                t5,
                t6,
                t7,
                t8,
                t9,
                t10,
                t11,
                t12,
                t13,
                t14,
            )
            qv0 = tl.where(s0 != 0, -tl.load(cb_pos_ptr + m0), tl.load(cb_pos_ptr + m0))
            qv1 = tl.where(s1 != 0, -tl.load(cb_pos_ptr + m1), tl.load(cb_pos_ptr + m1))
            qv2 = tl.where(s2 != 0, -tl.load(cb_pos_ptr + m2), tl.load(cb_pos_ptr + m2))
            qv3 = tl.where(s3 != 0, -tl.load(cb_pos_ptr + m3), tl.load(cb_pos_ptr + m3))
            qv4 = tl.where(s4 != 0, -tl.load(cb_pos_ptr + m4), tl.load(cb_pos_ptr + m4))
            qv5 = tl.where(s5 != 0, -tl.load(cb_pos_ptr + m5), tl.load(cb_pos_ptr + m5))
            qv6 = tl.where(s6 != 0, -tl.load(cb_pos_ptr + m6), tl.load(cb_pos_ptr + m6))
            qv7 = tl.where(s7 != 0, -tl.load(cb_pos_ptr + m7), tl.load(cb_pos_ptr + m7))
            num = tl.sum(
                u0 * qv0
                + u1 * qv1
                + u2 * qv2
                + u3 * qv3
                + u4 * qv4
                + u5 * qv5
                + u6 * qv6
                + u7 * qv7,
                axis=1,
            )
            if USE_PROJ_EXACT:
                sc = tl.where(num > 1e-12, u_sq / (num + 1e-12), 0.0)
            else:
                den = (
                    tl.sum(
                        qv0 * qv0
                        + qv1 * qv1
                        + qv2 * qv2
                        + qv3 * qv3
                        + qv4 * qv4
                        + qv5 * qv5
                        + qv6 * qv6
                        + qv7 * qv7,
                        axis=1,
                    )
                    + 1e-12
                )
                sc = (num / den) * INV_ONE_MINUS_DELTA
            dst = sub_base + CODES_OFF + offs_t[:, None] * PACK_D
            tl.store(dst + g_idx[None, :] * 4 + 0, (m0 | (m1 << 4)).to(tl.uint8))
            tl.store(dst + g_idx[None, :] * 4 + 1, (m2 | (m3 << 4)).to(tl.uint8))
            tl.store(dst + g_idx[None, :] * 4 + 2, (m4 | (m5 << 4)).to(tl.uint8))
            tl.store(dst + g_idx[None, :] * 4 + 3, (m6 | (m7 << 4)).to(tl.uint8))
            sgn = (
                s0
                | (s1 << 1)
                | (s2 << 2)
                | (s3 << 3)
                | (s4 << 4)
                | (s5 << 5)
                | (s6 << 6)
                | (s7 << 7)
            ).to(tl.uint8)
            tl.store(dst + HALF_D + g_idx[None, :], sgn)
            tl.store(
                (sub_base + SC_OFF).to(tl.pointer_type(tl.int16)) + offs_t,
                _pack_sc_gate_i16(sc, gt.to(tl.uint8)),
            )

    @triton.jit
    def _manifold_store_fused_subblock_kernel(
        k_rot_ptr,
        v_rot_ptr,
        kv_sub_ptr,
        sub_ids_ptr,
        sink_mask_ptr,
        cb_ptr,
        thr_ptr,
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        stride_cb,
        stride_cs,
        stride_ch,
        K_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        KMU_OFF: tl.constexpr,
        VMU_OFF: tl.constexpr,
        N_SUB: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        V_USE_PROJ_EXACT: tl.constexpr,
        INV_ONE_MINUS_DELTA_K: tl.constexpr,
        INV_ONE_MINUS_DELTA_V: tl.constexpr,
        HAS_SINK_MASK: tl.constexpr,
    ):
        """Single-pass fused DC-mean + gating + quantize + planar store for full
        contiguous sub-blocks (zero global residual/gate buffers)."""
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        sub_id = tl.load(sub_ids_ptr + pid_m).to(tl.int64)
        blk = sub_id // N_SUB
        sib = sub_id - blk * N_SUB
        sub_base = kv_sub_ptr + blk * stride_cb + sib * stride_cs + pid_h * stride_ch

        _dc_compute_gate_and_mu_tiled(
            k_rot_ptr,
            v_rot_ptr,
            sink_mask_ptr,
            sub_ids_ptr,
            sub_base,
            pid_m,
            stride_kn,
            stride_kh,
            stride_vn,
            stride_vh,
            pid_h,
            KMU_OFF=KMU_OFF,
            VMU_OFF=VMU_OFF,
            SUB_BLK=SUB_BLK,
            HEAD_DIM=HEAD_DIM,
            CONTIG_TOK=True,
            HAS_SINK_MASK=HAS_SINK_MASK,
        )
        if BITS == 2:
            _fused_store_2b_side(
                k_rot_ptr,
                stride_kn,
                stride_kh,
                pid_m,
                pid_h,
                sub_base,
                cb_ptr,
                thr_ptr,
                CODES_OFF=K_OFF,
                SC_OFF=KSC_OFF,
                MU_OFF=KMU_OFF,
                SUB_BLK=SUB_BLK,
                HEAD_DIM=HEAD_DIM,
                USE_PROJ_EXACT=USE_PROJ_EXACT,
                INV_ONE_MINUS_DELTA=INV_ONE_MINUS_DELTA_K,
            )
            _fused_store_2b_side(
                v_rot_ptr,
                stride_vn,
                stride_vh,
                pid_m,
                pid_h,
                sub_base,
                cb_ptr,
                thr_ptr,
                CODES_OFF=V_OFF,
                SC_OFF=VSC_OFF,
                MU_OFF=VMU_OFF,
                SUB_BLK=SUB_BLK,
                HEAD_DIM=HEAD_DIM,
                USE_PROJ_EXACT=V_USE_PROJ_EXACT,
                INV_ONE_MINUS_DELTA=INV_ONE_MINUS_DELTA_V,
            )
        elif BITS == 4:
            _fused_store_4b_side(
                k_rot_ptr,
                stride_kn,
                stride_kh,
                pid_m,
                pid_h,
                sub_base,
                cb_ptr,
                thr_ptr,
                CODES_OFF=K_OFF,
                SC_OFF=KSC_OFF,
                MU_OFF=KMU_OFF,
                SUB_BLK=SUB_BLK,
                HEAD_DIM=HEAD_DIM,
                USE_PROJ_EXACT=USE_PROJ_EXACT,
                INV_ONE_MINUS_DELTA=INV_ONE_MINUS_DELTA_K,
            )
            _fused_store_4b_side(
                v_rot_ptr,
                stride_vn,
                stride_vh,
                pid_m,
                pid_h,
                sub_base,
                cb_ptr,
                thr_ptr,
                CODES_OFF=V_OFF,
                SC_OFF=VSC_OFF,
                MU_OFF=VMU_OFF,
                SUB_BLK=SUB_BLK,
                HEAD_DIM=HEAD_DIM,
                USE_PROJ_EXACT=V_USE_PROJ_EXACT,
                INV_ONE_MINUS_DELTA=INV_ONE_MINUS_DELTA_V,
            )
        else:
            _fused_store_5b_side(
                k_rot_ptr,
                stride_kn,
                stride_kh,
                pid_m,
                pid_h,
                sub_base,
                cb_ptr,
                thr_ptr,
                CODES_OFF=K_OFF,
                SC_OFF=KSC_OFF,
                MU_OFF=KMU_OFF,
                SUB_BLK=SUB_BLK,
                HEAD_DIM=HEAD_DIM,
                USE_PROJ_EXACT=USE_PROJ_EXACT,
                INV_ONE_MINUS_DELTA=INV_ONE_MINUS_DELTA_K,
            )
            _fused_store_5b_side(
                v_rot_ptr,
                stride_vn,
                stride_vh,
                pid_m,
                pid_h,
                sub_base,
                cb_ptr,
                thr_ptr,
                CODES_OFF=V_OFF,
                SC_OFF=VSC_OFF,
                MU_OFF=VMU_OFF,
                SUB_BLK=SUB_BLK,
                HEAD_DIM=HEAD_DIM,
                USE_PROJ_EXACT=V_USE_PROJ_EXACT,
                INV_ONE_MINUS_DELTA=INV_ONE_MINUS_DELTA_V,
            )

    @triton.jit
    def _manifold_store_2b_planar_kernel(
        k_rot_ptr,  # (N, Hk, D) fp32 (DC-residual already subtracted where k_gate==1)
        v_rot_ptr,  # (N, Hk, D) fp32
        k_gate_ptr,  # (N, Hk) uint8 (unused when HAS_GATES=False)
        v_gate_ptr,  # (N, Hk) uint8
        kv_sub_ptr,  # (num_subs, Hk, sub_bytes) uint8
        slot_mapping_ptr,  # (N,) int64/int32
        cb_ptr,  # (4,) fp32
        thr_ptr,  # (3,) fp32
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        stride_gn,
        stride_gh,
        stride_cb,
        stride_cs,
        stride_ch,
        K_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        V_USE_PROJ_EXACT: tl.constexpr,
        INV_ONE_MINUS_DELTA_K: tl.constexpr,
        INV_ONE_MINUS_DELTA_V: tl.constexpr,
        HAS_GATES: tl.constexpr,
    ):
        """Fused graph-safe 2-bit planar ManifoldKV-v2 quantize + pack + scatter."""
        pid_n = tl.program_id(0)
        pid_h = tl.program_id(1)
        slot = tl.load(slot_mapping_ptr + pid_n).to(tl.int64)
        if slot < 0:
            return

        phys_blk = slot // BLOCK_SIZE
        rem = slot - phys_blk * BLOCK_SIZE
        sub_in_blk = rem // SUB_BLK
        off_t = rem - sub_in_blk * SUB_BLK
        sub_base = (
            kv_sub_ptr
            + phys_blk * stride_cb
            + sub_in_blk * stride_cs
            + pid_h * stride_ch
        )

        PACK_D: tl.constexpr = HEAD_DIM // 4
        offs_p = tl.arange(0, PACK_D)

        c0 = tl.load(cb_ptr + 0)
        c1 = tl.load(cb_ptr + 1)
        c2 = tl.load(cb_ptr + 2)
        c3 = tl.load(cb_ptr + 3)
        t0 = tl.load(thr_ptr + 0)
        t1 = tl.load(thr_ptr + 1)
        t2 = tl.load(thr_ptr + 2)

        gk = (
            tl.load(k_gate_ptr + pid_n * stride_gn + pid_h * stride_gh)
            if HAS_GATES
            else 0
        )
        gv = (
            tl.load(v_gate_ptr + pid_n * stride_gn + pid_h * stride_gh)
            if HAS_GATES
            else 0
        )

        # --- Keys ---
        kb = k_rot_ptr + pid_n * stride_kn + pid_h * stride_kh
        x0 = tl.load(kb + offs_p * 4 + 0).to(tl.float32)
        x1 = tl.load(kb + offs_p * 4 + 1).to(tl.float32)
        x2 = tl.load(kb + offs_p * 4 + 2).to(tl.float32)
        x3 = tl.load(kb + offs_p * 4 + 3).to(tl.float32)
        x_sq = tl.sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3, axis=0)
        inv_rms = 1.0 / tl.sqrt(x_sq / HEAD_DIM + 1e-12)
        z0 = x0 * inv_rms
        z1 = x1 * inv_rms
        z2 = x2 * inv_rms
        z3 = x3 * inv_rms
        q0 = (
            (z0 >= t0).to(tl.uint32)
            + (z0 >= t1).to(tl.uint32)
            + (z0 >= t2).to(tl.uint32)
        )
        q1 = (
            (z1 >= t0).to(tl.uint32)
            + (z1 >= t1).to(tl.uint32)
            + (z1 >= t2).to(tl.uint32)
        )
        q2 = (
            (z2 >= t0).to(tl.uint32)
            + (z2 >= t1).to(tl.uint32)
            + (z2 >= t2).to(tl.uint32)
        )
        q3 = (
            (z3 >= t0).to(tl.uint32)
            + (z3 >= t1).to(tl.uint32)
            + (z3 >= t2).to(tl.uint32)
        )
        qv0 = tl.where(q0 == 0, c0, tl.where(q0 == 1, c1, tl.where(q0 == 2, c2, c3)))
        qv1 = tl.where(q1 == 0, c0, tl.where(q1 == 1, c1, tl.where(q1 == 2, c2, c3)))
        qv2 = tl.where(q2 == 0, c0, tl.where(q2 == 1, c1, tl.where(q2 == 2, c2, c3)))
        qv3 = tl.where(q3 == 0, c0, tl.where(q3 == 1, c1, tl.where(q3 == 2, c2, c3)))
        k_num = tl.sum(x0 * qv0 + x1 * qv1 + x2 * qv2 + x3 * qv3, axis=0)
        if USE_PROJ_EXACT:
            k_sc = tl.where(k_num > 1e-12, x_sq / (k_num + 1e-12), 0.0)
        else:
            k_den = (
                tl.sum(qv0 * qv0 + qv1 * qv1 + qv2 * qv2 + qv3 * qv3, axis=0) + 1e-12
            )
            k_sc = (k_num / k_den) * INV_ONE_MINUS_DELTA_K
        packed_k = (q0 | (q1 << 2) | (q2 << 4) | (q3 << 6)).to(tl.uint8)
        tl.store(sub_base + K_OFF + off_t * PACK_D + offs_p, packed_k)
        tl.store(
            (sub_base + KSC_OFF + off_t * 2).to(tl.pointer_type(tl.int16)),
            _pack_sc_gate_i16(k_sc, gk),
        )

        # --- Values ---
        vb = v_rot_ptr + pid_n * stride_vn + pid_h * stride_vh
        y0 = tl.load(vb + offs_p * 4 + 0).to(tl.float32)
        y1 = tl.load(vb + offs_p * 4 + 1).to(tl.float32)
        y2 = tl.load(vb + offs_p * 4 + 2).to(tl.float32)
        y3 = tl.load(vb + offs_p * 4 + 3).to(tl.float32)
        y_sq = tl.sum(y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3, axis=0)
        inv_vrms = 1.0 / tl.sqrt(y_sq / HEAD_DIM + 1e-12)
        vz0 = y0 * inv_vrms
        vz1 = y1 * inv_vrms
        vz2 = y2 * inv_vrms
        vz3 = y3 * inv_vrms
        vq0 = (
            (vz0 >= t0).to(tl.uint32)
            + (vz0 >= t1).to(tl.uint32)
            + (vz0 >= t2).to(tl.uint32)
        )
        vq1 = (
            (vz1 >= t0).to(tl.uint32)
            + (vz1 >= t1).to(tl.uint32)
            + (vz1 >= t2).to(tl.uint32)
        )
        vq2 = (
            (vz2 >= t0).to(tl.uint32)
            + (vz2 >= t1).to(tl.uint32)
            + (vz2 >= t2).to(tl.uint32)
        )
        vq3 = (
            (vz3 >= t0).to(tl.uint32)
            + (vz3 >= t1).to(tl.uint32)
            + (vz3 >= t2).to(tl.uint32)
        )
        vv0 = tl.where(vq0 == 0, c0, tl.where(vq0 == 1, c1, tl.where(vq0 == 2, c2, c3)))
        vv1 = tl.where(vq1 == 0, c0, tl.where(vq1 == 1, c1, tl.where(vq1 == 2, c2, c3)))
        vv2 = tl.where(vq2 == 0, c0, tl.where(vq2 == 1, c1, tl.where(vq2 == 2, c2, c3)))
        vv3 = tl.where(vq3 == 0, c0, tl.where(vq3 == 1, c1, tl.where(vq3 == 2, c2, c3)))
        v_num = tl.sum(y0 * vv0 + y1 * vv1 + y2 * vv2 + y3 * vv3, axis=0)
        if V_USE_PROJ_EXACT:
            v_sc = tl.where(v_num > 1e-12, y_sq / (v_num + 1e-12), 0.0)
        else:
            v_den = (
                tl.sum(vv0 * vv0 + vv1 * vv1 + vv2 * vv2 + vv3 * vv3, axis=0) + 1e-12
            )
            v_sc = (v_num / v_den) * INV_ONE_MINUS_DELTA_V
        packed_v = (vq0 | (vq1 << 2) | (vq2 << 4) | (vq3 << 6)).to(tl.uint8)
        tl.store(sub_base + V_OFF + off_t * PACK_D + offs_p, packed_v)
        tl.store(
            (sub_base + VSC_OFF + off_t * 2).to(tl.pointer_type(tl.int16)),
            _pack_sc_gate_i16(v_sc, gv),
        )

    @triton.jit
    def _manifold_store_4b_planar_kernel(
        k_rot_ptr,
        v_rot_ptr,
        k_gate_ptr,
        v_gate_ptr,
        kv_sub_ptr,
        slot_mapping_ptr,
        cb_ptr,
        thr_ptr,
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        stride_gn,
        stride_gh,
        stride_cb,
        stride_cs,
        stride_ch,
        K_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        V_USE_PROJ_EXACT: tl.constexpr,
        INV_ONE_MINUS_DELTA_K: tl.constexpr,
        INV_ONE_MINUS_DELTA_V: tl.constexpr,
        HAS_GATES: tl.constexpr,
    ):
        """Fused graph-safe 4-bit planar ManifoldKV-v2 nibble-packed store."""
        pid_n = tl.program_id(0)
        pid_h = tl.program_id(1)
        slot = tl.load(slot_mapping_ptr + pid_n).to(tl.int64)
        if slot < 0:
            return

        phys_blk = slot // BLOCK_SIZE
        rem = slot - phys_blk * BLOCK_SIZE
        sub_in_blk = rem // SUB_BLK
        off_t = rem - sub_in_blk * SUB_BLK
        sub_base = (
            kv_sub_ptr
            + phys_blk * stride_cb
            + sub_in_blk * stride_cs
            + pid_h * stride_ch
        )

        PACK_D: tl.constexpr = HEAD_DIM // 2
        offs_p = tl.arange(0, PACK_D)
        gk = (
            tl.load(k_gate_ptr + pid_n * stride_gn + pid_h * stride_gh)
            if HAS_GATES
            else 0
        )
        gv = (
            tl.load(v_gate_ptr + pid_n * stride_gn + pid_h * stride_gh)
            if HAS_GATES
            else 0
        )

        t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14 = _load_thr15(
            thr_ptr
        )
        kb = k_rot_ptr + pid_n * stride_kn + pid_h * stride_kh
        x0 = tl.load(kb + offs_p * 2 + 0).to(tl.float32)
        x1 = tl.load(kb + offs_p * 2 + 1).to(tl.float32)
        x_sq = tl.sum(x0 * x0 + x1 * x1, axis=0)
        inv_rms = 1.0 / tl.sqrt(x_sq / HEAD_DIM + 1e-12)
        q0 = _bsearch_4b_reg(
            x0 * inv_rms,
            t0,
            t1,
            t2,
            t3,
            t4,
            t5,
            t6,
            t7,
            t8,
            t9,
            t10,
            t11,
            t12,
            t13,
            t14,
        )
        q1 = _bsearch_4b_reg(
            x1 * inv_rms,
            t0,
            t1,
            t2,
            t3,
            t4,
            t5,
            t6,
            t7,
            t8,
            t9,
            t10,
            t11,
            t12,
            t13,
            t14,
        )
        qv0 = tl.load(cb_ptr + q0)
        qv1 = tl.load(cb_ptr + q1)
        k_num = tl.sum(x0 * qv0 + x1 * qv1, axis=0)
        if USE_PROJ_EXACT:
            k_sc = tl.where(k_num > 1e-12, x_sq / (k_num + 1e-12), 0.0)
        else:
            k_den = tl.sum(qv0 * qv0 + qv1 * qv1, axis=0) + 1e-12
            k_sc = (k_num / k_den) * INV_ONE_MINUS_DELTA_K
        tl.store(
            sub_base + K_OFF + off_t * PACK_D + offs_p, (q0 | (q1 << 4)).to(tl.uint8)
        )
        tl.store(
            (sub_base + KSC_OFF + off_t * 2).to(tl.pointer_type(tl.int16)),
            _pack_sc_gate_i16(k_sc, gk),
        )

        vb = v_rot_ptr + pid_n * stride_vn + pid_h * stride_vh
        y0 = tl.load(vb + offs_p * 2 + 0).to(tl.float32)
        y1 = tl.load(vb + offs_p * 2 + 1).to(tl.float32)
        y_sq = tl.sum(y0 * y0 + y1 * y1, axis=0)
        inv_vrms = 1.0 / tl.sqrt(y_sq / HEAD_DIM + 1e-12)
        vq0 = _bsearch_4b_reg(
            y0 * inv_vrms,
            t0,
            t1,
            t2,
            t3,
            t4,
            t5,
            t6,
            t7,
            t8,
            t9,
            t10,
            t11,
            t12,
            t13,
            t14,
        )
        vq1 = _bsearch_4b_reg(
            y1 * inv_vrms,
            t0,
            t1,
            t2,
            t3,
            t4,
            t5,
            t6,
            t7,
            t8,
            t9,
            t10,
            t11,
            t12,
            t13,
            t14,
        )
        vv0 = tl.load(cb_ptr + vq0)
        vv1 = tl.load(cb_ptr + vq1)
        v_num = tl.sum(y0 * vv0 + y1 * vv1, axis=0)
        if V_USE_PROJ_EXACT:
            v_sc = tl.where(v_num > 1e-12, y_sq / (v_num + 1e-12), 0.0)
        else:
            v_den = tl.sum(vv0 * vv0 + vv1 * vv1, axis=0) + 1e-12
            v_sc = (v_num / v_den) * INV_ONE_MINUS_DELTA_V
        tl.store(
            sub_base + V_OFF + off_t * PACK_D + offs_p, (vq0 | (vq1 << 4)).to(tl.uint8)
        )
        tl.store(
            (sub_base + VSC_OFF + off_t * 2).to(tl.pointer_type(tl.int16)),
            _pack_sc_gate_i16(v_sc, gv),
        )

    @triton.jit
    def _manifold_store_5b_planar_kernel(
        k_rot_ptr,
        v_rot_ptr,
        k_gate_ptr,
        v_gate_ptr,
        kv_sub_ptr,
        slot_mapping_ptr,
        cb_pos_ptr,
        thr_pos_ptr,
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        stride_gn,
        stride_gh,
        stride_cb,
        stride_cs,
        stride_ch,
        K_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        V_USE_PROJ_EXACT: tl.constexpr,
        INV_ONE_MINUS_DELTA_K: tl.constexpr,
        INV_ONE_MINUS_DELTA_V: tl.constexpr,
        HAS_GATES: tl.constexpr,
    ):
        """Fused graph-safe 4+1 sign-magnitude bit-sliced 5-bit planar store."""
        pid_n = tl.program_id(0)
        pid_h = tl.program_id(1)
        slot = tl.load(slot_mapping_ptr + pid_n).to(tl.int64)
        if slot < 0:
            return

        phys_blk = slot // BLOCK_SIZE
        rem = slot - phys_blk * BLOCK_SIZE
        sub_in_blk = rem // SUB_BLK
        off_t = rem - sub_in_blk * SUB_BLK
        sub_base = (
            kv_sub_ptr
            + phys_blk * stride_cb
            + sub_in_blk * stride_cs
            + pid_h * stride_ch
        )

        N_GRP: tl.constexpr = HEAD_DIM // 8
        HALF_D: tl.constexpr = HEAD_DIM // 2
        PACK_D: tl.constexpr = (HEAD_DIM * 5) // 8
        g = tl.arange(0, N_GRP)
        gk = (
            tl.load(k_gate_ptr + pid_n * stride_gn + pid_h * stride_gh)
            if HAS_GATES
            else 0
        )
        gv = (
            tl.load(v_gate_ptr + pid_n * stride_gn + pid_h * stride_gh)
            if HAS_GATES
            else 0
        )

        t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14 = _load_thr15(
            thr_pos_ptr
        )
        kb = k_rot_ptr + pid_n * stride_kn + pid_h * stride_kh
        x0 = tl.load(kb + g * 8 + 0).to(tl.float32)
        x1 = tl.load(kb + g * 8 + 1).to(tl.float32)
        x2 = tl.load(kb + g * 8 + 2).to(tl.float32)
        x3 = tl.load(kb + g * 8 + 3).to(tl.float32)
        x4 = tl.load(kb + g * 8 + 4).to(tl.float32)
        x5 = tl.load(kb + g * 8 + 5).to(tl.float32)
        x6 = tl.load(kb + g * 8 + 6).to(tl.float32)
        x7 = tl.load(kb + g * 8 + 7).to(tl.float32)
        x_sq = tl.sum(
            x0 * x0
            + x1 * x1
            + x2 * x2
            + x3 * x3
            + x4 * x4
            + x5 * x5
            + x6 * x6
            + x7 * x7,
            axis=0,
        )
        inv_rms = 1.0 / tl.sqrt(x_sq / HEAD_DIM + 1e-12)
        s0 = (x0 < 0.0).to(tl.uint32)
        m0 = _bsearch_4b_reg(
            tl.abs(x0) * inv_rms,
            t0,
            t1,
            t2,
            t3,
            t4,
            t5,
            t6,
            t7,
            t8,
            t9,
            t10,
            t11,
            t12,
            t13,
            t14,
        )
        s1 = (x1 < 0.0).to(tl.uint32)
        m1 = _bsearch_4b_reg(
            tl.abs(x1) * inv_rms,
            t0,
            t1,
            t2,
            t3,
            t4,
            t5,
            t6,
            t7,
            t8,
            t9,
            t10,
            t11,
            t12,
            t13,
            t14,
        )
        s2 = (x2 < 0.0).to(tl.uint32)
        m2 = _bsearch_4b_reg(
            tl.abs(x2) * inv_rms,
            t0,
            t1,
            t2,
            t3,
            t4,
            t5,
            t6,
            t7,
            t8,
            t9,
            t10,
            t11,
            t12,
            t13,
            t14,
        )
        s3 = (x3 < 0.0).to(tl.uint32)
        m3 = _bsearch_4b_reg(
            tl.abs(x3) * inv_rms,
            t0,
            t1,
            t2,
            t3,
            t4,
            t5,
            t6,
            t7,
            t8,
            t9,
            t10,
            t11,
            t12,
            t13,
            t14,
        )
        s4 = (x4 < 0.0).to(tl.uint32)
        m4 = _bsearch_4b_reg(
            tl.abs(x4) * inv_rms,
            t0,
            t1,
            t2,
            t3,
            t4,
            t5,
            t6,
            t7,
            t8,
            t9,
            t10,
            t11,
            t12,
            t13,
            t14,
        )
        s5 = (x5 < 0.0).to(tl.uint32)
        m5 = _bsearch_4b_reg(
            tl.abs(x5) * inv_rms,
            t0,
            t1,
            t2,
            t3,
            t4,
            t5,
            t6,
            t7,
            t8,
            t9,
            t10,
            t11,
            t12,
            t13,
            t14,
        )
        s6 = (x6 < 0.0).to(tl.uint32)
        m6 = _bsearch_4b_reg(
            tl.abs(x6) * inv_rms,
            t0,
            t1,
            t2,
            t3,
            t4,
            t5,
            t6,
            t7,
            t8,
            t9,
            t10,
            t11,
            t12,
            t13,
            t14,
        )
        s7 = (x7 < 0.0).to(tl.uint32)
        m7 = _bsearch_4b_reg(
            tl.abs(x7) * inv_rms,
            t0,
            t1,
            t2,
            t3,
            t4,
            t5,
            t6,
            t7,
            t8,
            t9,
            t10,
            t11,
            t12,
            t13,
            t14,
        )
        qv0 = tl.where(s0 != 0, -tl.load(cb_pos_ptr + m0), tl.load(cb_pos_ptr + m0))
        qv1 = tl.where(s1 != 0, -tl.load(cb_pos_ptr + m1), tl.load(cb_pos_ptr + m1))
        qv2 = tl.where(s2 != 0, -tl.load(cb_pos_ptr + m2), tl.load(cb_pos_ptr + m2))
        qv3 = tl.where(s3 != 0, -tl.load(cb_pos_ptr + m3), tl.load(cb_pos_ptr + m3))
        qv4 = tl.where(s4 != 0, -tl.load(cb_pos_ptr + m4), tl.load(cb_pos_ptr + m4))
        qv5 = tl.where(s5 != 0, -tl.load(cb_pos_ptr + m5), tl.load(cb_pos_ptr + m5))
        qv6 = tl.where(s6 != 0, -tl.load(cb_pos_ptr + m6), tl.load(cb_pos_ptr + m6))
        qv7 = tl.where(s7 != 0, -tl.load(cb_pos_ptr + m7), tl.load(cb_pos_ptr + m7))
        k_num = tl.sum(
            x0 * qv0
            + x1 * qv1
            + x2 * qv2
            + x3 * qv3
            + x4 * qv4
            + x5 * qv5
            + x6 * qv6
            + x7 * qv7,
            axis=0,
        )
        if USE_PROJ_EXACT:
            k_sc = tl.where(k_num > 1e-12, x_sq / (k_num + 1e-12), 0.0)
        else:
            k_den = (
                tl.sum(
                    qv0 * qv0
                    + qv1 * qv1
                    + qv2 * qv2
                    + qv3 * qv3
                    + qv4 * qv4
                    + qv5 * qv5
                    + qv6 * qv6
                    + qv7 * qv7,
                    axis=0,
                )
                + 1e-12
            )
            k_sc = (k_num / k_den) * INV_ONE_MINUS_DELTA_K
        k_dst = sub_base + K_OFF + off_t * PACK_D
        tl.store(k_dst + g * 4 + 0, (m0 | (m1 << 4)).to(tl.uint8))
        tl.store(k_dst + g * 4 + 1, (m2 | (m3 << 4)).to(tl.uint8))
        tl.store(k_dst + g * 4 + 2, (m4 | (m5 << 4)).to(tl.uint8))
        tl.store(k_dst + g * 4 + 3, (m6 | (m7 << 4)).to(tl.uint8))
        k_sgn = (
            s0
            | (s1 << 1)
            | (s2 << 2)
            | (s3 << 3)
            | (s4 << 4)
            | (s5 << 5)
            | (s6 << 6)
            | (s7 << 7)
        ).to(tl.uint8)
        tl.store(k_dst + HALF_D + g, k_sgn)
        tl.store(
            (sub_base + KSC_OFF + off_t * 2).to(tl.pointer_type(tl.int16)),
            _pack_sc_gate_i16(k_sc, gk),
        )

        vb = v_rot_ptr + pid_n * stride_vn + pid_h * stride_vh
        y0 = tl.load(vb + g * 8 + 0).to(tl.float32)
        y1 = tl.load(vb + g * 8 + 1).to(tl.float32)
        y2 = tl.load(vb + g * 8 + 2).to(tl.float32)
        y3 = tl.load(vb + g * 8 + 3).to(tl.float32)
        y4 = tl.load(vb + g * 8 + 4).to(tl.float32)
        y5 = tl.load(vb + g * 8 + 5).to(tl.float32)
        y6 = tl.load(vb + g * 8 + 6).to(tl.float32)
        y7 = tl.load(vb + g * 8 + 7).to(tl.float32)
        y_sq = tl.sum(
            y0 * y0
            + y1 * y1
            + y2 * y2
            + y3 * y3
            + y4 * y4
            + y5 * y5
            + y6 * y6
            + y7 * y7,
            axis=0,
        )
        inv_vrms = 1.0 / tl.sqrt(y_sq / HEAD_DIM + 1e-12)
        vs0 = (y0 < 0.0).to(tl.uint32)
        vm0 = _bsearch_4b_reg(
            tl.abs(y0) * inv_vrms,
            t0,
            t1,
            t2,
            t3,
            t4,
            t5,
            t6,
            t7,
            t8,
            t9,
            t10,
            t11,
            t12,
            t13,
            t14,
        )
        vs1 = (y1 < 0.0).to(tl.uint32)
        vm1 = _bsearch_4b_reg(
            tl.abs(y1) * inv_vrms,
            t0,
            t1,
            t2,
            t3,
            t4,
            t5,
            t6,
            t7,
            t8,
            t9,
            t10,
            t11,
            t12,
            t13,
            t14,
        )
        vs2 = (y2 < 0.0).to(tl.uint32)
        vm2 = _bsearch_4b_reg(
            tl.abs(y2) * inv_vrms,
            t0,
            t1,
            t2,
            t3,
            t4,
            t5,
            t6,
            t7,
            t8,
            t9,
            t10,
            t11,
            t12,
            t13,
            t14,
        )
        vs3 = (y3 < 0.0).to(tl.uint32)
        vm3 = _bsearch_4b_reg(
            tl.abs(y3) * inv_vrms,
            t0,
            t1,
            t2,
            t3,
            t4,
            t5,
            t6,
            t7,
            t8,
            t9,
            t10,
            t11,
            t12,
            t13,
            t14,
        )
        vs4 = (y4 < 0.0).to(tl.uint32)
        vm4 = _bsearch_4b_reg(
            tl.abs(y4) * inv_vrms,
            t0,
            t1,
            t2,
            t3,
            t4,
            t5,
            t6,
            t7,
            t8,
            t9,
            t10,
            t11,
            t12,
            t13,
            t14,
        )
        vs5 = (y5 < 0.0).to(tl.uint32)
        vm5 = _bsearch_4b_reg(
            tl.abs(y5) * inv_vrms,
            t0,
            t1,
            t2,
            t3,
            t4,
            t5,
            t6,
            t7,
            t8,
            t9,
            t10,
            t11,
            t12,
            t13,
            t14,
        )
        vs6 = (y6 < 0.0).to(tl.uint32)
        vm6 = _bsearch_4b_reg(
            tl.abs(y6) * inv_vrms,
            t0,
            t1,
            t2,
            t3,
            t4,
            t5,
            t6,
            t7,
            t8,
            t9,
            t10,
            t11,
            t12,
            t13,
            t14,
        )
        vs7 = (y7 < 0.0).to(tl.uint32)
        vm7 = _bsearch_4b_reg(
            tl.abs(y7) * inv_vrms,
            t0,
            t1,
            t2,
            t3,
            t4,
            t5,
            t6,
            t7,
            t8,
            t9,
            t10,
            t11,
            t12,
            t13,
            t14,
        )
        vv0 = tl.where(vs0 != 0, -tl.load(cb_pos_ptr + vm0), tl.load(cb_pos_ptr + vm0))
        vv1 = tl.where(vs1 != 0, -tl.load(cb_pos_ptr + vm1), tl.load(cb_pos_ptr + vm1))
        vv2 = tl.where(vs2 != 0, -tl.load(cb_pos_ptr + vm2), tl.load(cb_pos_ptr + vm2))
        vv3 = tl.where(vs3 != 0, -tl.load(cb_pos_ptr + vm3), tl.load(cb_pos_ptr + vm3))
        vv4 = tl.where(vs4 != 0, -tl.load(cb_pos_ptr + vm4), tl.load(cb_pos_ptr + vm4))
        vv5 = tl.where(vs5 != 0, -tl.load(cb_pos_ptr + vm5), tl.load(cb_pos_ptr + vm5))
        vv6 = tl.where(vs6 != 0, -tl.load(cb_pos_ptr + vm6), tl.load(cb_pos_ptr + vm6))
        vv7 = tl.where(vs7 != 0, -tl.load(cb_pos_ptr + vm7), tl.load(cb_pos_ptr + vm7))
        v_num = tl.sum(
            y0 * vv0
            + y1 * vv1
            + y2 * vv2
            + y3 * vv3
            + y4 * vv4
            + y5 * vv5
            + y6 * vv6
            + y7 * vv7,
            axis=0,
        )
        if V_USE_PROJ_EXACT:
            v_sc = tl.where(v_num > 1e-12, y_sq / (v_num + 1e-12), 0.0)
        else:
            v_den = (
                tl.sum(
                    vv0 * vv0
                    + vv1 * vv1
                    + vv2 * vv2
                    + vv3 * vv3
                    + vv4 * vv4
                    + vv5 * vv5
                    + vv6 * vv6
                    + vv7 * vv7,
                    axis=0,
                )
                + 1e-12
            )
            v_sc = (v_num / v_den) * INV_ONE_MINUS_DELTA_V
        v_dst = sub_base + V_OFF + off_t * PACK_D
        tl.store(v_dst + g * 4 + 0, (vm0 | (vm1 << 4)).to(tl.uint8))
        tl.store(v_dst + g * 4 + 1, (vm2 | (vm3 << 4)).to(tl.uint8))
        tl.store(v_dst + g * 4 + 2, (vm4 | (vm5 << 4)).to(tl.uint8))
        tl.store(v_dst + g * 4 + 3, (vm6 | (vm7 << 4)).to(tl.uint8))
        v_sgn = (
            vs0
            | (vs1 << 1)
            | (vs2 << 2)
            | (vs3 << 3)
            | (vs4 << 4)
            | (vs5 << 5)
            | (vs6 << 6)
            | (vs7 << 7)
        ).to(tl.uint8)
        tl.store(v_dst + HALF_D + g, v_sgn)
        tl.store(
            (sub_base + VSC_OFF + off_t * 2).to(tl.pointer_type(tl.int16)),
            _pack_sc_gate_i16(v_sc, gv),
        )

    @triton.jit
    def _manifold_unpack_paged_2b_planar_kernel(
        kv_sub_ptr,  # (num_subs, Hk, sub_bytes) uint8
        block_table_ptr,  # (max_num_blocks,) int32
        cb_k_ptr,  # (4,) fp32
        cb_v_ptr,  # (4,) fp32
        k_out_ptr,  # (kv_len, Hk, D) bf16
        v_out_ptr,  # (kv_len, Hk, D) bf16
        kv_len,
        stride_cb,
        stride_cs,
        stride_ch,
        stride_ot,
        stride_oh,
        K_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        KMU_OFF: tl.constexpr,
        VMU_OFF: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """Single-launch planar 2-bit unpack (+ gated FP8 DC mean) -> rotated BF16
        scratch."""
        pid_sub = tl.program_id(0)
        pid_h = tl.program_id(1)
        pos0 = pid_sub * SUB_BLK
        offs_t = tl.arange(0, SUB_BLK)
        pos = pos0 + offs_t
        valid = pos < kv_len

        blk_idx = pos0 // BLOCK_SIZE
        sub_in_blk = (pos0 - blk_idx * BLOCK_SIZE) // SUB_BLK
        phys_blk = tl.load(block_table_ptr + blk_idx).to(tl.int64)
        sub_base = (
            kv_sub_ptr
            + phys_blk * stride_cb
            + sub_in_blk * stride_cs
            + pid_h * stride_ch
        )

        PACK_D: tl.constexpr = HEAD_DIM // 4
        offs_p = tl.arange(0, PACK_D)

        c0 = tl.load(cb_k_ptr + 0)
        c1 = tl.load(cb_k_ptr + 1)
        c2 = tl.load(cb_k_ptr + 2)
        c3 = tl.load(cb_k_ptr + 3)
        ksc_i16 = tl.load(
            (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16)) + offs_t,
            mask=valid,
            other=0,
        )
        k_sc, g_k = _decode_sc_gate_i16(ksc_i16)
        kb = tl.load(
            sub_base + K_OFF + offs_t[:, None] * PACK_D + offs_p[None, :],
            mask=valid[:, None],
            other=0,
        ).to(tl.uint32)
        ko = k_out_ptr + pos[:, None] * stride_ot + pid_h * stride_oh
        for i in tl.static_range(4):
            ci = (kb >> (i * 2)) & 3
            kmu_i = tl.load(
                (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_p * 4 + i
            ).to(tl.float32)
            vi = (
                tl.where(ci == 0, c0, tl.where(ci == 1, c1, tl.where(ci == 2, c2, c3)))
                * k_sc[:, None]
                + g_k[:, None] * kmu_i[None, :]
            )
            tl.store(
                ko + offs_p[None, :] * 4 + i, vi.to(tl.bfloat16), mask=valid[:, None]
            )

        vc0 = tl.load(cb_v_ptr + 0)
        vc1 = tl.load(cb_v_ptr + 1)
        vc2 = tl.load(cb_v_ptr + 2)
        vc3 = tl.load(cb_v_ptr + 3)
        vsc_i16 = tl.load(
            (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + offs_t,
            mask=valid,
            other=0,
        )
        v_sc, g_v = _decode_sc_gate_i16(vsc_i16)
        vb = tl.load(
            sub_base + V_OFF + offs_t[:, None] * PACK_D + offs_p[None, :],
            mask=valid[:, None],
            other=0,
        ).to(tl.uint32)
        vo = v_out_ptr + pos[:, None] * stride_ot + pid_h * stride_oh
        for i in tl.static_range(4):
            ci = (vb >> (i * 2)) & 3
            vmu_i = tl.load(
                (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_p * 4 + i
            ).to(tl.float32)
            vi = (
                tl.where(
                    ci == 0, vc0, tl.where(ci == 1, vc1, tl.where(ci == 2, vc2, vc3))
                )
                * v_sc[:, None]
                + g_v[:, None] * vmu_i[None, :]
            )
            tl.store(
                vo + offs_p[None, :] * 4 + i, vi.to(tl.bfloat16), mask=valid[:, None]
            )

    @triton.jit
    def _manifold_unpack_paged_4b_planar_kernel(
        kv_sub_ptr,
        block_table_ptr,
        cb_k_ptr,
        cb_v_ptr,
        k_out_ptr,
        v_out_ptr,
        kv_len,
        stride_cb,
        stride_cs,
        stride_ch,
        stride_ot,
        stride_oh,
        K_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        KMU_OFF: tl.constexpr,
        VMU_OFF: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """Single-launch planar 4-bit unpack (+ gated FP8 DC mean) -> rotated BF16
        scratch."""
        pid_sub = tl.program_id(0)
        pid_h = tl.program_id(1)
        pos0 = pid_sub * SUB_BLK
        offs_t = tl.arange(0, SUB_BLK)
        pos = pos0 + offs_t
        valid = pos < kv_len

        blk_idx = pos0 // BLOCK_SIZE
        sub_in_blk = (pos0 - blk_idx * BLOCK_SIZE) // SUB_BLK
        phys_blk = tl.load(block_table_ptr + blk_idx).to(tl.int64)
        sub_base = (
            kv_sub_ptr
            + phys_blk * stride_cb
            + sub_in_blk * stride_cs
            + pid_h * stride_ch
        )

        PACK_D: tl.constexpr = HEAD_DIM // 2
        offs_p = tl.arange(0, PACK_D)

        ksc_i16 = tl.load(
            (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16)) + offs_t,
            mask=valid,
            other=0,
        )
        k_sc, g_k = _decode_sc_gate_i16(ksc_i16)
        kb = tl.load(
            sub_base + K_OFF + offs_t[:, None] * PACK_D + offs_p[None, :],
            mask=valid[:, None],
            other=0,
        ).to(tl.int32)
        kmu0 = tl.load(
            (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_p * 2 + 0
        ).to(tl.float32)
        kmu1 = tl.load(
            (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_p * 2 + 1
        ).to(tl.float32)
        ko = k_out_ptr + pos[:, None] * stride_ot + pid_h * stride_oh
        tl.store(
            ko + offs_p[None, :] * 2 + 0,
            (
                tl.load(cb_k_ptr + (kb & 0x0F)) * k_sc[:, None]
                + g_k[:, None] * kmu0[None, :]
            ).to(tl.bfloat16),
            mask=valid[:, None],
        )
        tl.store(
            ko + offs_p[None, :] * 2 + 1,
            (
                tl.load(cb_k_ptr + ((kb >> 4) & 0x0F)) * k_sc[:, None]
                + g_k[:, None] * kmu1[None, :]
            ).to(tl.bfloat16),
            mask=valid[:, None],
        )

        vsc_i16 = tl.load(
            (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + offs_t,
            mask=valid,
            other=0,
        )
        v_sc, g_v = _decode_sc_gate_i16(vsc_i16)
        vb = tl.load(
            sub_base + V_OFF + offs_t[:, None] * PACK_D + offs_p[None, :],
            mask=valid[:, None],
            other=0,
        ).to(tl.int32)
        vmu0 = tl.load(
            (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_p * 2 + 0
        ).to(tl.float32)
        vmu1 = tl.load(
            (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_p * 2 + 1
        ).to(tl.float32)
        vo = v_out_ptr + pos[:, None] * stride_ot + pid_h * stride_oh
        tl.store(
            vo + offs_p[None, :] * 2 + 0,
            (
                tl.load(cb_v_ptr + (vb & 0x0F)) * v_sc[:, None]
                + g_v[:, None] * vmu0[None, :]
            ).to(tl.bfloat16),
            mask=valid[:, None],
        )
        tl.store(
            vo + offs_p[None, :] * 2 + 1,
            (
                tl.load(cb_v_ptr + ((vb >> 4) & 0x0F)) * v_sc[:, None]
                + g_v[:, None] * vmu1[None, :]
            ).to(tl.bfloat16),
            mask=valid[:, None],
        )

    @triton.jit
    def _manifold_unpack_paged_5b_planar_kernel(
        kv_sub_ptr,
        block_table_ptr,
        cb_pos_ptr,
        k_out_ptr,
        v_out_ptr,
        kv_len,
        stride_cb,
        stride_cs,
        stride_ch,
        stride_ot,
        stride_oh,
        K_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        KMU_OFF: tl.constexpr,
        VMU_OFF: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """Single-launch planar 4+1 bit-sliced 5-bit unpack (+ gated FP8 DC mean) ->
        rotated BF16 scratch."""
        pid_sub = tl.program_id(0)
        pid_h = tl.program_id(1)
        pos0 = pid_sub * SUB_BLK
        offs_t = tl.arange(0, SUB_BLK)
        pos = pos0 + offs_t
        valid = pos < kv_len

        blk_idx = pos0 // BLOCK_SIZE
        sub_in_blk = (pos0 - blk_idx * BLOCK_SIZE) // SUB_BLK
        phys_blk = tl.load(block_table_ptr + blk_idx).to(tl.int64)
        sub_base = (
            kv_sub_ptr
            + phys_blk * stride_cb
            + sub_in_blk * stride_cs
            + pid_h * stride_ch
        )

        HALF_D: tl.constexpr = HEAD_DIM // 2
        PACK_D: tl.constexpr = (HEAD_DIM * 5) // 8
        offs_p = tl.arange(0, HALF_D)
        sgn_byte_idx = offs_p >> 2
        sgn_bit0 = (offs_p & 3) * 2
        sgn_bit1 = sgn_bit0 + 1

        ksc_i16 = tl.load(
            (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16)) + offs_t,
            mask=valid,
            other=0,
        )
        k_sc, g_k = _decode_sc_gate_i16(ksc_i16)
        kb = tl.load(
            sub_base + K_OFF + offs_t[:, None] * PACK_D + offs_p[None, :],
            mask=valid[:, None],
            other=0,
        ).to(tl.int32)
        ksb = tl.load(
            sub_base
            + K_OFF
            + offs_t[:, None] * PACK_D
            + HALF_D
            + sgn_byte_idx[None, :],
            mask=valid[:, None],
            other=0,
        ).to(tl.int32)
        km0 = tl.load(cb_pos_ptr + (kb & 0x0F))
        km1 = tl.load(cb_pos_ptr + ((kb >> 4) & 0x0F))
        kmu0 = tl.load(
            (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_p * 2 + 0
        ).to(tl.float32)
        kmu1 = tl.load(
            (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_p * 2 + 1
        ).to(tl.float32)
        kv0 = (
            tl.where(((ksb >> sgn_bit0[None, :]) & 1) != 0, -km0, km0) * k_sc[:, None]
            + g_k[:, None] * kmu0[None, :]
        )
        kv1 = (
            tl.where(((ksb >> sgn_bit1[None, :]) & 1) != 0, -km1, km1) * k_sc[:, None]
            + g_k[:, None] * kmu1[None, :]
        )
        ko = k_out_ptr + pos[:, None] * stride_ot + pid_h * stride_oh
        tl.store(ko + offs_p[None, :] * 2 + 0, kv0.to(tl.bfloat16), mask=valid[:, None])
        tl.store(ko + offs_p[None, :] * 2 + 1, kv1.to(tl.bfloat16), mask=valid[:, None])

        vsc_i16 = tl.load(
            (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + offs_t,
            mask=valid,
            other=0,
        )
        v_sc, g_v = _decode_sc_gate_i16(vsc_i16)
        vb = tl.load(
            sub_base + V_OFF + offs_t[:, None] * PACK_D + offs_p[None, :],
            mask=valid[:, None],
            other=0,
        ).to(tl.int32)
        vsb = tl.load(
            sub_base
            + V_OFF
            + offs_t[:, None] * PACK_D
            + HALF_D
            + sgn_byte_idx[None, :],
            mask=valid[:, None],
            other=0,
        ).to(tl.int32)
        vm0 = tl.load(cb_pos_ptr + (vb & 0x0F))
        vm1 = tl.load(cb_pos_ptr + ((vb >> 4) & 0x0F))
        vmu0 = tl.load(
            (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_p * 2 + 0
        ).to(tl.float32)
        vmu1 = tl.load(
            (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_p * 2 + 1
        ).to(tl.float32)
        vv0 = (
            tl.where(((vsb >> sgn_bit0[None, :]) & 1) != 0, -vm0, vm0) * v_sc[:, None]
            + g_v[:, None] * vmu0[None, :]
        )
        vv1 = (
            tl.where(((vsb >> sgn_bit1[None, :]) & 1) != 0, -vm1, vm1) * v_sc[:, None]
            + g_v[:, None] * vmu1[None, :]
        )
        vo = v_out_ptr + pos[:, None] * stride_ot + pid_h * stride_oh
        tl.store(vo + offs_p[None, :] * 2 + 0, vv0.to(tl.bfloat16), mask=valid[:, None])
        tl.store(vo + offs_p[None, :] * 2 + 1, vv1.to(tl.bfloat16), mask=valid[:, None])


def _quantize_rotated_tensor_cpu(
    x_rot: torch.Tensor,  # (N, Hk, D) float32
    bits: int,
    preset: ManifoldPreset,
    gate: torch.Tensor | None = None,  # (N, Hk) uint8
    is_value: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    cb, thr = get_lloyd_max_codebook(bits, x_rot.device)
    x_sq = x_rot.pow(2).sum(dim=-1, keepdim=True)
    rms = (x_sq / float(x_rot.shape[-1]) + 1e-12).sqrt()
    z = x_rot / rms
    codes = torch.bucketize(z.contiguous(), thr)
    q_z = cb[codes]
    num = (x_rot * q_z).sum(dim=-1, keepdim=True)
    use_proj = preset.v_use_proj_exact if is_value else preset.use_proj_exact
    unb = preset.v_unbiased if is_value else preset.k_unbiased
    if use_proj:
        sc = torch.where(
            num > 1e-12, x_sq / num.clamp_min(1e-12), torch.zeros_like(x_sq)
        )
    else:
        den = q_z.pow(2).sum(dim=-1, keepdim=True).add(1e-12)
        sc = (num / den) / ((1.0 - LM_DELTA[bits]) if unb else 1.0)
    g_t = (
        gate
        if gate is not None
        else torch.zeros(x_rot.shape[:2], device=x_rot.device, dtype=torch.uint8)
    )
    sc_u16 = pack_scale_gate_u16(sc.squeeze(-1), g_t)
    return pack_bits(codes, bits), sc_u16.view(torch.uint8).reshape(*x_rot.shape[:2], 2)


def as_planar_subblocks(kv_cache: torch.Tensor, sub_blk: int) -> torch.Tensor:
    """View `(num_blocks, block_size, Hk, ss)` uint8 — contiguous within each block,
    with
    arbitrary padded inter-block `stride(0)` on hybrid DeltaNet/Mamba models — as 4D
    `(num_blocks, n_sub, Hk, sub_blk * ss)` uint8 with zero copy."""
    num_blocks, block_size, Hk, ss = kv_cache.shape
    if (
        kv_cache.stride(3) != 1
        or kv_cache.stride(2) != ss
        or kv_cache.stride(1) != Hk * ss
    ):
        raise ValueError(
            f"ManifoldKV requires block-local contiguous (N, H, C) layout, "
            f"got shape={tuple(kv_cache.shape)} strides={kv_cache.stride()}"
        )
    if kv_cache.stride(0) < block_size * Hk * ss:
        raise ValueError(
            f"ManifoldKV block stride {kv_cache.stride(0)} < dense page {block_size * Hk * ss}"  # noqa: E501
        )
    n_sub = block_size // sub_blk
    sub_bytes = sub_blk * ss
    return torch.as_strided(
        kv_cache,
        size=(num_blocks, n_sub, Hk, sub_bytes),
        stride=(kv_cache.stride(0), Hk * sub_bytes, sub_bytes, 1),
    )


def _compute_full_subblock_dc(
    k_rot: torch.Tensor,  # (N, Hk, D) fp32 (modified in-place where gated)
    v_rot: torch.Tensor,  # (N, Hk, D) fp32
    kv_sub4d: torch.Tensor,  # (num_blocks, n_sub, Hk, sub_bytes) uint8
    slot_mapping: torch.Tensor,  # (N,) int64
    block_size: int,
    sub_blk: int,
    layout: dict[str, tuple[int, int]],
    sink_token_mask: torch.Tensor | None = None,  # (N,) bool: True for positions 0..3
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Compute per-sub-block FP8 rotated DC means + 0-byte sign-bit gates for every
    complete `sub_blk`-token sub-block present in `slot_mapping`."""
    N, Hk, D = k_rot.shape
    device = k_rot.device
    n_sub = block_size // sub_blk
    kmu0, kmu1 = layout["k_mu"]
    vmu0, vmu1 = layout["v_mu"]
    on_gpu = k_rot.is_cuda or getattr(k_rot, "is_xpu", False)
    can_triton_dc = (
        HAVE_TRITON and on_gpu and (D & (D - 1)) == 0 and (sub_blk & (sub_blk - 1)) == 0
    )

    # Fast zero-sort path for contiguous aligned full sub-blocks (standard chunked
    # prefill)
    if can_triton_dc and sub_blk <= N and (N % sub_blk == 0):
        M_fast = N // sub_blk
        sm_2d = slot_mapping.view(M_fast, sub_blk)
        first = sm_2d[:, 0]
        ar = torch.arange(sub_blk, device=device, dtype=slot_mapping.dtype)
        is_all_contig = bool(
            (
                (first >= 0)
                & ((first % sub_blk) == 0)
                & ((sm_2d - first.unsqueeze(1)) == ar.unsqueeze(0)).all(dim=1)
            ).all()
        )
        if is_all_contig:
            k_gate = torch.empty((N, Hk), device=device, dtype=torch.uint8)
            v_gate = torch.empty((N, Hk), device=device, dtype=torch.uint8)
            fast_subs = (first // sub_blk).contiguous()
            has_sm = sink_token_mask is not None
            sm_u8 = (
                sink_token_mask.to(torch.uint8).contiguous()
                if sink_token_mask is not None
                else k_gate
            )
            _manifold_dc_scatter_kernel[(M_fast, Hk)](
                k_rot,
                v_rot,
                k_gate,
                v_gate,
                kv_sub4d,
                fast_subs,
                fast_subs,
                sm_u8,
                k_rot.stride(0),
                k_rot.stride(1),
                v_rot.stride(0),
                v_rot.stride(1),
                k_gate.stride(0),
                k_gate.stride(1),
                kv_sub4d.stride(0),
                kv_sub4d.stride(1),
                kv_sub4d.stride(2),
                KMU_OFF=kmu0,
                VMU_OFF=vmu0,
                N_SUB=n_sub,
                SUB_BLK=sub_blk,
                HEAD_DIM=D,
                CONTIG_TOK=True,
                HAS_SINK_MASK=has_sm,
            )
            return k_gate, v_gate

    valid = slot_mapping >= 0
    if not bool(valid.any()):
        return None
    sub_ids = torch.where(
        valid, slot_mapping // sub_blk, torch.full_like(slot_mapping, -1)
    )
    valid_subs = sub_ids[valid]
    uniq, inv, counts = torch.unique(
        valid_subs, return_inverse=True, return_counts=True
    )
    full_mask = counts == sub_blk
    if not bool(full_mask.any()):
        return None

    k_gate = torch.zeros((N, Hk), device=device, dtype=torch.uint8)
    v_gate = torch.zeros((N, Hk), device=device, dtype=torch.uint8)

    # Map each token in full sub-blocks to its dense full-subblock index
    full_subs = uniq[full_mask]  # (M,)
    M = int(full_subs.shape[0])

    # Build token indices per full sub-block (fast vectorized sort on sub_ids)
    # Only tokens belonging to full_subs participate
    tok_is_full_valid = full_mask[inv]
    full_tok_idx = valid.nonzero(as_tuple=False).squeeze(-1)[
        tok_is_full_valid
    ]  # (M * sub_blk,)
    full_sub_of_tok = sub_ids[full_tok_idx]
    order = torch.argsort(full_sub_of_tok, stable=True)
    sorted_idx = full_tok_idx[order].view(M, sub_blk)
    sorted_subs = full_sub_of_tok[order].view(M, sub_blk)[:, 0]  # (M,)

    if can_triton_dc:
        si32 = sorted_idx.to(torch.int32).contiguous()
        ss64 = sorted_subs.contiguous()
        has_sm = sink_token_mask is not None
        sm_u8 = (
            sink_token_mask.to(torch.uint8).contiguous()
            if sink_token_mask is not None
            else k_gate
        )
        _manifold_dc_scatter_kernel[(M, Hk)](
            k_rot,
            v_rot,
            k_gate,
            v_gate,
            kv_sub4d,
            si32,
            ss64,
            sm_u8,
            k_rot.stride(0),
            k_rot.stride(1),
            v_rot.stride(0),
            v_rot.stride(1),
            k_gate.stride(0),
            k_gate.stride(1),
            kv_sub4d.stride(0),
            kv_sub4d.stride(1),
            kv_sub4d.stride(2),
            KMU_OFF=kmu0,
            VMU_OFF=vmu0,
            N_SUB=n_sub,
            SUB_BLK=sub_blk,
            HEAD_DIM=D,
            CONTIG_TOK=False,
            HAS_SINK_MASK=has_sm,
        )
        return k_gate, v_gate

    k_grp = k_rot[sorted_idx]  # (M, sub_blk, Hk, D)
    v_grp = v_rot[sorted_idx]  # (M, sub_blk, Hk, D)

    if sink_token_mask is not None:
        is_sk = sink_token_mask[sorted_idx]  # (M, sub_blk) bool
        w = (~is_sk).float().unsqueeze(-1).unsqueeze(-1)  # (M, sub_blk, 1, 1)
    else:
        # Automatically exclude massive-activation sinks (Prop 4(1): ||x|| > 3x
        # sub-block median)
        # so block-0 sinks never pollute the sub-block DC mean even without logical pos
        # metadata.
        k_norm = k_grp.square().sum(dim=-1).sqrt()  # (M, sub_blk, Hk)
        k_med = k_norm.median(dim=1, keepdim=True).values.clamp_min(1e-6)
        w = (k_norm <= 3.0 * k_med).float().unsqueeze(-1)  # (M, sub_blk, Hk, 1)
    cnt = w.sum(dim=1).clamp_min(1.0)
    k_mean = (k_grp * w).sum(dim=1) / cnt  # (M, Hk, D)
    v_mean = (v_grp * w).sum(dim=1) / cnt

    k_mu_fp16 = k_mean.clamp(-65504.0, 65504.0).to(torch.float16).contiguous()
    v_mu_fp16 = v_mean.clamp(-65504.0, 65504.0).to(torch.float16).contiguous()
    sorted_blks = sorted_subs // n_sub
    sorted_sib = sorted_subs - sorted_blks * n_sub
    kv_sub4d[sorted_blks, sorted_sib, :, kmu0:kmu1] = k_mu_fp16.view(torch.uint8)
    kv_sub4d[sorted_blks, sorted_sib, :, vmu0:vmu1] = v_mu_fp16.view(torch.uint8)

    k_mu_f = k_mu_fp16.float().unsqueeze(1)  # (M, 1, Hk, D)
    v_mu_f = v_mu_fp16.float().unsqueeze(1)

    kd = k_grp - k_mu_f
    vd = v_grp - v_mu_f
    gk_grp = kd.square().sum(dim=-1) < k_grp.square().sum(dim=-1)  # (M, sub_blk, Hk)
    gv_grp = vd.square().sum(dim=-1) < v_grp.square().sum(dim=-1)

    k_res = torch.where(gk_grp.unsqueeze(-1), kd, k_grp)
    v_res = torch.where(gv_grp.unsqueeze(-1), vd, v_grp)

    flat_idx = sorted_idx.reshape(-1)
    k_rot[flat_idx] = k_res.reshape(-1, Hk, D)
    v_rot[flat_idx] = v_res.reshape(-1, Hk, D)
    k_gate[flat_idx] = gk_grp.reshape(-1, Hk).to(torch.uint8)
    v_gate[flat_idx] = gv_grp.reshape(-1, Hk).to(torch.uint8)
    return k_gate, v_gate


def manifold_store(
    key: torch.Tensor,  # (N, Hk, D)
    value: torch.Tensor,  # (N, Hk, D)
    kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, slot_size) uint8
    slot_mapping: torch.Tensor,  # (N,) int64/int32, -1 for padding
    R_mat: torch.Tensor,  # (D, D) orthonormal RHT matrix (values & default keys)
    preset: ManifoldPreset,
    R_k_mat: torch.Tensor
    | None = None,  # optional (D, D) diag(d_inv) @ R for QK-norm CS
    sink_token_mask: torch.Tensor
    | None = None,  # optional (N,) bool for positions 0..3
    R_v_work: torch.Tensor
    | None = None,  # optional pre-cast rotation matrix (key.dtype)
    R_k_work: torch.Tensor | None = None,
    contig_hint: bool
    | None = None,  # optional caller hint: prefix N//sub_blk contiguous
    return_rotated: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Rotate K & V, compute per-sub-block FP8 DC means + sign-bit gates (when full
    sub-blocks
    arrive), Lloyd-Max quantize with exact projection scale, and scatter-store into
    planar kv_cache."""
    N, Hk, D = key.shape
    if N == 0:
        return (None, None) if return_rotated else None  # type: ignore[return-value]
    num_blocks, block_size, _, ss = kv_cache.shape
    sub_blk = dc_subblock_size(block_size)
    expected_ss = slot_size(D, preset, block_size=block_size)
    if ss < expected_ss:
        raise ValueError(
            f"kv_cache slot_size={ss} < expected {expected_ss} for {preset.name} (block_size={block_size})"  # noqa: E501
        )

    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
    layout = subblock_layout(D, preset, sub_blk=sub_blk)

    on_gpu = key.is_cuda or getattr(key, "is_xpu", False)
    r_dtype = torch.float32
    R_v = (
        R_v_work
        if (
            R_v_work is not None
            and R_v_work.dtype == r_dtype
            and R_v_work.device == key.device
        )
        else R_mat.to(device=key.device, dtype=r_dtype)
    )
    if (
        R_k_work is not None
        and R_k_work.dtype == r_dtype
        and R_k_work.device == key.device
    ):
        R_k = R_k_work
    elif R_k_mat is not None:
        R_k = R_k_mat.to(device=key.device, dtype=r_dtype)
    else:
        R_k = R_v

    k_rot = torch.matmul(key.float(), R_k).contiguous()
    v_rot = torch.matmul(value.float(), R_v).contiguous()

    sm = (
        slot_mapping
        if slot_mapping.dtype == torch.int64 and slot_mapping.is_contiguous()
        else slot_mapping.to(torch.int64).contiguous()
    )
    can_triton = (
        HAVE_TRITON and on_gpu and (D & (D - 1)) == 0 and preset.k_bits == preset.v_bits
    )
    if can_triton:
        if preset.k_bits == 2:
            cb, thr = get_lloyd_max_codebook(2, key.device)
            kernel = _manifold_store_2b_planar_kernel
        elif preset.k_bits == 4:
            cb, thr = get_lloyd_max_codebook(4, key.device)
            kernel = _manifold_store_4b_planar_kernel
        else:
            cb, thr = get_lloyd_max_5b_pos(key.device)
            kernel = _manifold_store_5b_planar_kernel
        inv_k = (1.0 / (1.0 - LM_DELTA[preset.k_bits])) if preset.k_unbiased else 1.0
        inv_v = (1.0 / (1.0 - LM_DELTA[preset.v_bits])) if preset.v_unbiased else 1.0

        # Single-pass fused DC + quantize + store for contiguous prefix sub-blocks
        if (
            preset.use_dc_gate
            and sub_blk <= N
            and (sub_blk & (sub_blk - 1)) == 0
            and contig_hint is not False
            and not _is_graph_capturing(key.device)
        ):
            M_fast = N // sub_blk
            aligned_n = M_fast * sub_blk
            sm_prefix = sm[:aligned_n].view(M_fast, sub_blk)
            first = sm_prefix[:, 0]
            if contig_hint is True:
                is_prefix_contig = True
            else:
                ar = torch.arange(sub_blk, device=key.device, dtype=sm.dtype)
                is_prefix_contig = bool(
                    (
                        (first >= 0)
                        & ((first % sub_blk) == 0)
                        & ((sm_prefix - first.unsqueeze(1)) == ar.unsqueeze(0)).all(
                            dim=1
                        )
                    ).all()
                )
            if is_prefix_contig:
                fast_subs = (first // sub_blk).contiguous()
                has_sm = sink_token_mask is not None
                sm_u8 = (
                    sink_token_mask[:aligned_n].to(torch.uint8).contiguous()
                    if sink_token_mask is not None
                    else kv_sub4d
                )
                n_sub = block_size // sub_blk
                _manifold_store_fused_subblock_kernel[(M_fast, Hk)](
                    k_rot,
                    v_rot,
                    kv_sub4d,
                    fast_subs,
                    sm_u8,
                    cb,
                    thr,
                    k_rot.stride(0),
                    k_rot.stride(1),
                    v_rot.stride(0),
                    v_rot.stride(1),
                    kv_sub4d.stride(0),
                    kv_sub4d.stride(1),
                    kv_sub4d.stride(2),
                    K_OFF=layout["k_codes"][0],
                    V_OFF=layout["v_codes"][0],
                    KSC_OFF=layout["k_sc"][0],
                    VSC_OFF=layout["v_sc"][0],
                    KMU_OFF=layout["k_mu"][0],
                    VMU_OFF=layout["v_mu"][0],
                    N_SUB=n_sub,
                    SUB_BLK=sub_blk,
                    HEAD_DIM=D,
                    BITS=preset.k_bits,
                    USE_PROJ_EXACT=preset.use_proj_exact,
                    V_USE_PROJ_EXACT=preset.v_use_proj_exact,
                    INV_ONE_MINUS_DELTA_K=inv_k,
                    INV_ONE_MINUS_DELTA_V=inv_v,
                    HAS_SINK_MASK=has_sm,
                )
                rem_n = N - aligned_n
                if rem_n > 0:
                    k_tail = k_rot[aligned_n:]
                    v_tail = v_rot[aligned_n:]
                    sm_tail = sm[aligned_n:]
                    kernel[(rem_n, Hk)](
                        k_tail,
                        v_tail,
                        kv_sub4d,
                        kv_sub4d,
                        kv_sub4d,
                        sm_tail,
                        cb,
                        thr,
                        k_tail.stride(0),
                        k_tail.stride(1),
                        v_tail.stride(0),
                        v_tail.stride(1),
                        0,
                        0,
                        kv_sub4d.stride(0),
                        kv_sub4d.stride(1),
                        kv_sub4d.stride(2),
                        K_OFF=layout["k_codes"][0],
                        V_OFF=layout["v_codes"][0],
                        KSC_OFF=layout["k_sc"][0],
                        VSC_OFF=layout["v_sc"][0],
                        BLOCK_SIZE=block_size,
                        SUB_BLK=sub_blk,
                        HEAD_DIM=D,
                        USE_PROJ_EXACT=preset.use_proj_exact,
                        V_USE_PROJ_EXACT=preset.v_use_proj_exact,
                        INV_ONE_MINUS_DELTA_K=inv_k,
                        INV_ONE_MINUS_DELTA_V=inv_v,
                        HAS_GATES=False,
                    )
                return (k_rot, v_rot) if return_rotated else None

    k_gate: torch.Tensor | None = None
    v_gate: torch.Tensor | None = None
    k_rot_work = k_rot
    v_rot_work = v_rot
    if preset.use_dc_gate and sub_blk <= N and not _is_graph_capturing(key.device):
        if return_rotated:
            # _compute_full_subblock_dc mutates k_rot/v_rot in-place for full sub-blocks
            k_rot_work = k_rot.clone()
            v_rot_work = v_rot.clone()
        gates = _compute_full_subblock_dc(
            k_rot_work,
            v_rot_work,
            kv_sub4d,
            sm,
            block_size,
            sub_blk,
            layout,
            sink_token_mask=sink_token_mask,
        )
        if gates is not None:
            k_gate, v_gate = gates

    if can_triton:
        has_gates = k_gate is not None and v_gate is not None
        dummy_g = (
            k_gate if k_gate is not None else kv_sub4d
        )  # never dereferenced when HAS_GATES=False
        dummy_vg = v_gate if v_gate is not None else kv_sub4d
        kernel[(N, Hk)](
            k_rot_work,
            v_rot_work,
            dummy_g,
            dummy_vg,
            kv_sub4d,
            sm,
            cb,
            thr,
            k_rot_work.stride(0),
            k_rot_work.stride(1),
            v_rot_work.stride(0),
            v_rot_work.stride(1),
            dummy_g.stride(0) if has_gates else 0,
            dummy_g.stride(1) if has_gates else 0,
            kv_sub4d.stride(0),
            kv_sub4d.stride(1),
            kv_sub4d.stride(2),
            K_OFF=layout["k_codes"][0],
            V_OFF=layout["v_codes"][0],
            KSC_OFF=layout["k_sc"][0],
            VSC_OFF=layout["v_sc"][0],
            BLOCK_SIZE=block_size,
            SUB_BLK=sub_blk,
            HEAD_DIM=D,
            USE_PROJ_EXACT=preset.use_proj_exact,
            V_USE_PROJ_EXACT=preset.v_use_proj_exact,
            INV_ONE_MINUS_DELTA_K=inv_k,
            INV_ONE_MINUS_DELTA_V=inv_v,
            HAS_GATES=has_gates,
        )
        return (k_rot, v_rot) if return_rotated else None

    # Exact CPU / PyTorch reference fallback
    k_codes, k_sc_b = _quantize_rotated_tensor_cpu(
        k_rot_work.float(), preset.k_bits, preset, gate=k_gate, is_value=False
    )
    v_codes, v_sc_b = _quantize_rotated_tensor_cpu(
        v_rot_work.float(), preset.v_bits, preset, gate=v_gate, is_value=True
    )
    k_pack = (D * preset.k_bits) // 8
    v_pack = (D * preset.v_bits) // 8
    k0, v0 = layout["k_codes"][0], layout["v_codes"][0]
    ksc0, vsc0 = layout["k_sc"][0], layout["v_sc"][0]

    valid_idx = (sm >= 0).nonzero(as_tuple=False).squeeze(-1)
    if valid_idx.numel() > 0:
        slots = sm[valid_idx]
        phys_blks = slots // block_size
        rems = slots - phys_blks * block_size
        sibs = rems // sub_blk
        offs = rems - sibs * sub_blk
        for i in range(valid_idx.numel()):
            vi = int(valid_idx[i].item())
            pb = int(phys_blks[i].item())
            sb = int(sibs[i].item())
            ot = int(offs[i].item())
            kv_sub4d[pb, sb, :, k0 + ot * k_pack : k0 + (ot + 1) * k_pack] = k_codes[vi]
            kv_sub4d[pb, sb, :, v0 + ot * v_pack : v0 + (ot + 1) * v_pack] = v_codes[vi]
            kv_sub4d[pb, sb, :, ksc0 + ot * 2 : ksc0 + (ot + 1) * 2] = k_sc_b[vi]
            kv_sub4d[pb, sb, :, vsc0 + ot * 2 : vsc0 + (ot + 1) * 2] = v_sc_b[vi]
    return (k_rot, v_rot) if return_rotated else None


def _dequant_planar_subblock(
    kv_sub_slice: torch.Tensor,  # (M, Hk, sub_bytes) uint8
    head_dim: int,
    sub_blk: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    R_k_inv_mat: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    rotated_space: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize planar sub-blocks `(M, Hk, sub_bytes) -> (M, sub_blk, Hk, D)`."""
    M, Hk, _ = kv_sub_slice.shape
    layout = subblock_layout(head_dim, preset, sub_blk=sub_blk)
    cb_k, _ = get_lloyd_max_codebook(preset.k_bits, kv_sub_slice.device)
    cb_v, _ = get_lloyd_max_codebook(preset.v_bits, kv_sub_slice.device)
    k_pack = (head_dim * preset.k_bits) // 8
    v_pack = (head_dim * preset.v_bits) // 8

    k_raw = kv_sub_slice[:, :, layout["k_codes"][0] : layout["k_codes"][1]].reshape(
        M, Hk, sub_blk, k_pack
    )
    v_raw = kv_sub_slice[:, :, layout["v_codes"][0] : layout["v_codes"][1]].reshape(
        M, Hk, sub_blk, v_pack
    )
    k_c = unpack_bits(k_raw, preset.k_bits, head_dim)
    v_c = unpack_bits(v_raw, preset.v_bits, head_dim)

    ksc_u16 = (
        kv_sub_slice[:, :, layout["k_sc"][0] : layout["k_sc"][1]]
        .contiguous()
        .view(torch.uint16)
        .reshape(M, Hk, sub_blk)
    )
    vsc_u16 = (
        kv_sub_slice[:, :, layout["v_sc"][0] : layout["v_sc"][1]]
        .contiguous()
        .view(torch.uint16)
        .reshape(M, Hk, sub_blk)
    )
    k_sc, g_k = unpack_scale_gate_u16(ksc_u16)
    v_sc, g_v = unpack_scale_gate_u16(vsc_u16)

    k_mu = (
        kv_sub_slice[:, :, layout["k_mu"][0] : layout["k_mu"][1]]
        .contiguous()
        .view(torch.float16)
        .float()
    )  # (M, Hk, D)
    v_mu = (
        kv_sub_slice[:, :, layout["v_mu"][0] : layout["v_mu"][1]]
        .contiguous()
        .view(torch.float16)
        .float()
    )

    k_rot = cb_k[k_c] * k_sc.unsqueeze(-1) + g_k.unsqueeze(-1) * k_mu.unsqueeze(2)
    v_rot = cb_v[v_c] * v_sc.unsqueeze(-1) + g_v.unsqueeze(-1) * v_mu.unsqueeze(2)

    k_rot = k_rot.transpose(1, 2).contiguous()  # (M, sub_blk, Hk, D)
    v_rot = v_rot.transpose(1, 2).contiguous()

    if rotated_space:
        return k_rot.to(out_dtype), v_rot.to(out_dtype)

    R_T = R_mat.to(device=kv_sub_slice.device, dtype=torch.float32).T.contiguous()
    R_k_inv = (
        R_k_inv_mat.to(device=kv_sub_slice.device, dtype=torch.float32)
        if R_k_inv_mat is not None
        else R_T
    )
    k = torch.matmul(k_rot, R_k_inv).to(out_dtype)
    v = torch.matmul(v_rot, R_T).to(out_dtype)
    return k, v


def manifold_dequant_slots(
    kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, slot_size) uint8
    slot_indices: torch.Tensor,  # (N,) int64
    head_dim: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    R_k_inv_mat: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize specific slot indices from planar `kv_cache` -> `(K, V)` of shape
    `(N, Hk, D)`."""
    num_blocks, block_size, Hk, ss = kv_cache.shape
    sub_blk = dc_subblock_size(block_size)
    n_sub = block_size // sub_blk
    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
    slots = slot_indices.to(torch.int64)
    phys_subs = slots // sub_blk
    offs = slots - phys_subs * sub_blk
    uniq_subs, inv = torch.unique(phys_subs, return_inverse=True)
    u_blks = uniq_subs // n_sub
    u_sibs = uniq_subs - u_blks * n_sub
    k_u, v_u = _dequant_planar_subblock(
        kv_sub4d[u_blks, u_sibs],
        head_dim,
        sub_blk,
        R_mat,
        preset,
        R_k_inv_mat=R_k_inv_mat,
        out_dtype=out_dtype,
    )
    return k_u[inv, offs], v_u[inv, offs]


def manifold_dequant_kv(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    head_dim: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    R_k_inv_mat: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    sink_k: torch.Tensor | None = None,  # (max_sink_slots, 4, Hk, D) rotated BF16/FP16
    sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,  # (num_blocks,) int32
    rotated_space: bool = False,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Gather & dequantize per-sequence `(K_b, V_b)` tensors of shape `(seq_len_b,
    Hk, D)`."""
    num_blocks, block_size, Hk, ss = kv_cache.shape
    sub_blk = dc_subblock_size(block_size)
    n_sub = block_size // sub_blk
    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)

    R_T = R_mat.to(device=kv_cache.device, dtype=torch.float32).T.contiguous()
    R_k_inv = (
        R_k_inv_mat.to(device=kv_cache.device, dtype=torch.float32)
        if R_k_inv_mat is not None
        else R_T
    )

    ks: list[torch.Tensor] = []
    vs: list[torch.Tensor] = []
    for b in range(seq_lens.shape[0]):
        L = int(seq_lens[b].item())
        if L == 0:
            ks.append(
                torch.empty((0, Hk, head_dim), device=kv_cache.device, dtype=out_dtype)
            )
            vs.append(
                torch.empty((0, Hk, head_dim), device=kv_cache.device, dtype=out_dtype)
            )
            continue
        n_blk = (L + block_size - 1) // block_size
        blks = block_table[b, :n_blk].long()
        n_subs_needed = (L + sub_blk - 1) // sub_blk
        b_idx = blks.unsqueeze(1).expand(n_blk, n_sub).reshape(-1)[:n_subs_needed]
        s_idx = (
            torch.arange(n_sub, device=kv_cache.device)
            .unsqueeze(0)
            .expand(n_blk, n_sub)
            .reshape(-1)[:n_subs_needed]
        )
        kb, vb = _dequant_planar_subblock(
            kv_sub4d[b_idx, s_idx],
            head_dim,
            sub_blk,
            R_mat,
            preset,
            R_k_inv_mat=R_k_inv_mat,
            out_dtype=out_dtype,
            rotated_space=rotated_space,
        )
        kb = kb.reshape(n_subs_needed * sub_blk, Hk, head_dim)[:L]
        vb = vb.reshape(n_subs_needed * sub_blk, Hk, head_dim)[:L]
        if sink_k is not None and sink_v is not None and blk_to_sink is not None:
            s_slot = int(blk_to_sink[int(blks[0].item())].item())
            if s_slot >= 0:
                ns = min(NUM_EXACT_SINKS, L)
                sk = sink_k[s_slot, :ns].float()
                sv = sink_v[s_slot, :ns].float()
                if not rotated_space:
                    sk = torch.matmul(sk, R_k_inv)
                    sv = torch.matmul(sv, R_T)
                kb[:ns] = sk.to(out_dtype)
                vb[:ns] = sv.to(out_dtype)
        ks.append(kb)
        vs.append(vb)
    return ks, vs


def manifold_unpack_paged_to_bf16(
    kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, slot_size) uint8
    block_table_row: torch.Tensor,  # (max_num_blocks,) int32
    kv_len: int,
    head_dim: int,
    preset: ManifoldPreset,
    k_out: torch.Tensor,  # (kv_len, Hk, D) bfloat16 (rotated space)
    v_out: torch.Tensor,  # (kv_len, Hk, D) bfloat16 (rotated space)
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    sink_slot: int | None = None,
) -> None:
    """Single-launch fused Triton unpack of planar ManifoldKV-v2 (+ DC mean & exact
    sinks)
    directly into rotated BF16 scratch."""
    num_blocks, block_size, Hk, ss = kv_cache.shape
    sub_blk = dc_subblock_size(block_size)
    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
    layout = subblock_layout(head_dim, preset, sub_blk=sub_blk)
    bt = (
        block_table_row
        if block_table_row.dtype == torch.int32 and block_table_row.is_contiguous()
        else block_table_row.to(torch.int32).contiguous()
    )
    grid = ((kv_len + sub_blk - 1) // sub_blk, Hk)

    if preset.k_bits == 2:
        cb_k, _ = get_lloyd_max_codebook(2, kv_cache.device)
        cb_v, _ = get_lloyd_max_codebook(2, kv_cache.device)
        _manifold_unpack_paged_2b_planar_kernel[grid](
            kv_sub4d,
            bt,
            cb_k,
            cb_v,
            k_out,
            v_out,
            kv_len,
            kv_sub4d.stride(0),
            kv_sub4d.stride(1),
            kv_sub4d.stride(2),
            k_out.stride(0),
            k_out.stride(1),
            K_OFF=layout["k_codes"][0],
            V_OFF=layout["v_codes"][0],
            KSC_OFF=layout["k_sc"][0],
            VSC_OFF=layout["v_sc"][0],
            KMU_OFF=layout["k_mu"][0],
            VMU_OFF=layout["v_mu"][0],
            BLOCK_SIZE=block_size,
            SUB_BLK=sub_blk,
            HEAD_DIM=head_dim,
            num_warps=4,
        )
    elif preset.k_bits == 4:
        cb_k, _ = get_lloyd_max_codebook(4, kv_cache.device)
        cb_v, _ = get_lloyd_max_codebook(4, kv_cache.device)
        _manifold_unpack_paged_4b_planar_kernel[grid](
            kv_sub4d,
            bt,
            cb_k,
            cb_v,
            k_out,
            v_out,
            kv_len,
            kv_sub4d.stride(0),
            kv_sub4d.stride(1),
            kv_sub4d.stride(2),
            k_out.stride(0),
            k_out.stride(1),
            K_OFF=layout["k_codes"][0],
            V_OFF=layout["v_codes"][0],
            KSC_OFF=layout["k_sc"][0],
            VSC_OFF=layout["v_sc"][0],
            KMU_OFF=layout["k_mu"][0],
            VMU_OFF=layout["v_mu"][0],
            BLOCK_SIZE=block_size,
            SUB_BLK=sub_blk,
            HEAD_DIM=head_dim,
            num_warps=4,
        )
    else:
        cb_pos, _ = get_lloyd_max_5b_pos(kv_cache.device)
        _manifold_unpack_paged_5b_planar_kernel[grid](
            kv_sub4d,
            bt,
            cb_pos,
            k_out,
            v_out,
            kv_len,
            kv_sub4d.stride(0),
            kv_sub4d.stride(1),
            kv_sub4d.stride(2),
            k_out.stride(0),
            k_out.stride(1),
            K_OFF=layout["k_codes"][0],
            V_OFF=layout["v_codes"][0],
            KSC_OFF=layout["k_sc"][0],
            VSC_OFF=layout["v_sc"][0],
            KMU_OFF=layout["k_mu"][0],
            VMU_OFF=layout["v_mu"][0],
            BLOCK_SIZE=block_size,
            SUB_BLK=sub_blk,
            HEAD_DIM=head_dim,
            num_warps=4,
        )

    if sink_k is not None and sink_v is not None and kv_len > 0:
        if sink_slot is not None:
            s_slot = sink_slot
        elif blk_to_sink is not None:
            b0 = int(bt[0].item())
            s_slot = int(blk_to_sink[b0].item())
        else:
            s_slot = -1
        if s_slot >= 0:
            ns = min(NUM_EXACT_SINKS, kv_len)
            k_out[:ns].copy_(
                sink_k[s_slot, :ns]
                if sink_k.dtype == k_out.dtype
                else sink_k[s_slot, :ns].to(k_out.dtype)
            )
            v_out[:ns].copy_(
                sink_v[s_slot, :ns]
                if sink_v.dtype == v_out.dtype
                else sink_v[s_slot, :ns].to(v_out.dtype)
            )
