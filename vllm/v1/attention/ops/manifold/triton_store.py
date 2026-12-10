# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ManifoldKV-v2 planar head-major paged store, DC-gated unpack, and dequant ops.

Implements the complete ManifoldKV-v2 wire format in-tree (CUDA & Intel XPU):
  - Planar head-major sub-blocks `(num_blocks, n_sub, Hk, sub_bytes)` (zero-copy view)
  - Per-sub-block FP16 rotated DC means `(k_mu, v_mu)`
  - 0-byte sign-bit per-token DC gate `g_t` encoded in bit 15 of `int16`-bitcast FP16
  - Exact finite-D projection scale `s_t* = ||y_t||_2^2 / <q_t, y_t>` (0 extra bits)
  - Optional fused post-RoPE Cauchy-Schwarz key preconditioning `R_k = diag(d_inv) @ R`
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
_UNPACK_CB5_CACHE: dict[tuple[str, int | None], torch.Tensor] = {}


def _is_graph_capturing(device: torch.device) -> bool:
    if device.type == "cuda":
        return torch.cuda.is_current_stream_capturing()
    if device.type == "xpu":
        fn = getattr(torch.xpu, "is_current_stream_capturing", None)
        return bool(fn()) if fn is not None else False
    return False


def _get_unpack_cb_f32(bits: int, device: torch.device) -> torch.Tensor:
    if bits != 5:
        return get_lloyd_max_codebook(bits, device)[0]
    key = (device.type, device.index)
    cb = _UNPACK_CB5_CACHE.get(key)
    if cb is None:
        cb_pos, _ = get_lloyd_max_5b_pos(device)
        cb = torch.cat([cb_pos, -cb_pos], dim=0).contiguous()
        _UNPACK_CB5_CACHE[key] = cb
    return cb


if HAVE_TRITON:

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
    def _bsearch_4b(z, thr_ptr):
        """Branchless 4-level balanced decision tree in registers -> [0..15]."""
        t0, t1, t2, t3 = (
            tl.load(thr_ptr + 0),
            tl.load(thr_ptr + 1),
            tl.load(thr_ptr + 2),
            tl.load(thr_ptr + 3),
        )
        t4, t5, t6, t7 = (
            tl.load(thr_ptr + 4),
            tl.load(thr_ptr + 5),
            tl.load(thr_ptr + 6),
            tl.load(thr_ptr + 7),
        )
        t8, t9, t10, t11 = (
            tl.load(thr_ptr + 8),
            tl.load(thr_ptr + 9),
            tl.load(thr_ptr + 10),
            tl.load(thr_ptr + 11),
        )
        t12, t13, t14 = (
            tl.load(thr_ptr + 12),
            tl.load(thr_ptr + 13),
            tl.load(thr_ptr + 14),
        )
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
    def _q2b_elem(u, inv_rms, t0, t1, t2, c0, c1, c2, c3):
        z = u * inv_rms
        q = (z >= t0).to(tl.uint32) + (z >= t1).to(tl.uint32) + (z >= t2).to(tl.uint32)
        qv = tl.where(q == 0, c0, tl.where(q == 1, c1, tl.where(q == 2, c2, c3)))
        return q, qv

    @triton.jit
    def _quant_pack_2d(
        x_ptr,
        tok_idx,
        stride_n,
        pid_h,
        stride_h,
        mu_ptr,
        sub_base,
        offs_t,
        cb_ptr,
        thr_ptr,
        CODES_OFF: tl.constexpr,
        SC_OFF: tl.constexpr,
        TILE_T: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        INV_ONE_MINUS_DELTA: tl.constexpr,
        HAS_MU: tl.constexpr,
        BP_TAIL_MODE: tl.constexpr = False,
        TAIL_BLK_PTR=None,
        PID_B=0,
        STRIDE_TBT: tl.constexpr = 8,
        TOKS_PER_BLK: tl.constexpr = 1,
        STRIDE_TS: tl.constexpr = 0,
        STRIDE_TT: tl.constexpr = 0,
        STRIDE_TH: tl.constexpr = 0,
        V_OFFSET: tl.constexpr = 0,
    ):
        """Spill-free, zero-3D-reshape quantize + bit-pack + scale store."""
        if BP_TAIL_MODE:
            tb_i = offs_t // TOKS_PER_BLK
            tb_off = offs_t - tb_i * TOKS_PER_BLK
            t_phys = tl.load(TAIL_BLK_PTR + PID_B * STRIDE_TBT + tb_i).to(tl.int64)
            row_base = (
                x_ptr
                + t_phys[:, None] * STRIDE_TS
                + tb_off[:, None] * STRIDE_TT
                + pid_h * STRIDE_TH
                + V_OFFSET
            )
        else:
            row_base = x_ptr + tok_idx[:, None] * stride_n + pid_h * stride_h

        if BITS == 2:
            PACK_D: tl.constexpr = HEAD_DIM // 4
            op = tl.arange(0, PACK_D)
            t0, t1, t2 = (
                tl.load(thr_ptr + 0),
                tl.load(thr_ptr + 1),
                tl.load(thr_ptr + 2),
            )
            c0, c1, c2, c3 = (
                tl.load(cb_ptr + 0),
                tl.load(cb_ptr + 1),
                tl.load(cb_ptr + 2),
                tl.load(cb_ptr + 3),
            )
            x0 = tl.load(row_base + op[None, :] * 4 + 0).to(tl.float32)
            x1 = tl.load(row_base + op[None, :] * 4 + 1).to(tl.float32)
            x2 = tl.load(row_base + op[None, :] * 4 + 2).to(tl.float32)
            x3 = tl.load(row_base + op[None, :] * 4 + 3).to(tl.float32)
            x_sq = tl.sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3, axis=1)
            if HAS_MU:
                d0 = x0 - tl.load(mu_ptr + op * 4 + 0).to(tl.float32)[None, :]
                d1 = x1 - tl.load(mu_ptr + op * 4 + 1).to(tl.float32)[None, :]
                d2 = x2 - tl.load(mu_ptr + op * 4 + 2).to(tl.float32)[None, :]
                d3 = x3 - tl.load(mu_ptr + op * 4 + 3).to(tl.float32)[None, :]
                d_sq = tl.sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3, axis=1)
                g = d_sq < x_sq
                u0, u1 = tl.where(g[:, None], d0, x0), tl.where(g[:, None], d1, x1)
                u2, u3 = tl.where(g[:, None], d2, x2), tl.where(g[:, None], d3, x3)
                u_sq = tl.where(g, d_sq, x_sq)
            else:
                g = tl.zeros((TILE_T,), dtype=tl.int1)
                u0, u1, u2, u3, u_sq = x0, x1, x2, x3, x_sq
            inv_rms = (1.0 / tl.sqrt(u_sq / HEAD_DIM + 1e-12))[:, None]
            q0, qv0 = _q2b_elem(u0, inv_rms, t0, t1, t2, c0, c1, c2, c3)
            q1, qv1 = _q2b_elem(u1, inv_rms, t0, t1, t2, c0, c1, c2, c3)
            q2, qv2 = _q2b_elem(u2, inv_rms, t0, t1, t2, c0, c1, c2, c3)
            q3, qv3 = _q2b_elem(u3, inv_rms, t0, t1, t2, c0, c1, c2, c3)
            num = tl.sum(u0 * qv0 + u1 * qv1 + u2 * qv2 + u3 * qv3, axis=1)
            if USE_PROJ_EXACT:
                sc = tl.where(num > 1e-12, u_sq / (num + 1e-12), 0.0)
            else:
                den = (
                    tl.sum(qv0 * qv0 + qv1 * qv1 + qv2 * qv2 + qv3 * qv3, axis=1)
                    + 1e-12
                )
                sc = (num / den) * INV_ONE_MINUS_DELTA
            tl.store(
                sub_base + CODES_OFF + offs_t[:, None] * PACK_D + op[None, :],
                (q0 | (q1 << 2) | (q2 << 4) | (q3 << 6)).to(tl.uint8),
            )
        else:
            HALF_D: tl.constexpr = HEAD_DIM // 2
            op = tl.arange(0, HALF_D)
            x0 = tl.load(row_base + op[None, :] * 2 + 0).to(tl.float32)
            x1 = tl.load(row_base + op[None, :] * 2 + 1).to(tl.float32)
            x_sq = tl.sum(x0 * x0 + x1 * x1, axis=1)
            if HAS_MU:
                d0 = x0 - tl.load(mu_ptr + op * 2 + 0).to(tl.float32)[None, :]
                d1 = x1 - tl.load(mu_ptr + op * 2 + 1).to(tl.float32)[None, :]
                d_sq = tl.sum(d0 * d0 + d1 * d1, axis=1)
                g = d_sq < x_sq
                u0, u1 = tl.where(g[:, None], d0, x0), tl.where(g[:, None], d1, x1)
                u_sq = tl.where(g, d_sq, x_sq)
            else:
                g = tl.zeros((TILE_T,), dtype=tl.int1)
                u0, u1, u_sq = x0, x1, x_sq
            inv_rms = (1.0 / tl.sqrt(u_sq / HEAD_DIM + 1e-12))[:, None]
            if BITS == 4:
                q0 = _bsearch_4b(u0 * inv_rms, thr_ptr).to(tl.uint32)
                q1 = _bsearch_4b(u1 * inv_rms, thr_ptr).to(tl.uint32)
                qv0, qv1 = tl.load(cb_ptr + q0), tl.load(cb_ptr + q1)
                tl.store(
                    sub_base + CODES_OFF + offs_t[:, None] * HALF_D + op[None, :],
                    (q0 | (q1 << 4)).to(tl.uint8),
                )
            else:
                N_GRP: tl.constexpr = HEAD_DIM // 8
                PACK5: tl.constexpr = (HEAD_DIM * 5) // 8
                s0, s1 = (u0 < 0.0).to(tl.uint32), (u1 < 0.0).to(tl.uint32)
                m0 = _bsearch_4b(tl.abs(u0) * inv_rms, thr_ptr).to(tl.uint32)
                m1 = _bsearch_4b(tl.abs(u1) * inv_rms, thr_ptr).to(tl.uint32)
                qv0 = tl.where(s0 != 0, -tl.load(cb_ptr + m0), tl.load(cb_ptr + m0))
                qv1 = tl.where(s1 != 0, -tl.load(cb_ptr + m1), tl.load(cb_ptr + m1))
                dst = sub_base + CODES_OFF + offs_t[:, None] * PACK5
                tl.store(dst + op[None, :], (m0 | (m1 << 4)).to(tl.uint8))
                sa, sb = tl.split(tl.reshape(s0 | (s1 << 1), (TILE_T, N_GRP * 2, 2)))
                sc_, sd_ = tl.split(tl.reshape(sa | (sb << 2), (TILE_T, N_GRP, 2)))
                tl.store(
                    dst + HALF_D + tl.arange(0, N_GRP)[None, :],
                    (sc_ | (sd_ << 4)).to(tl.uint8),
                )
            num = tl.sum(u0 * qv0 + u1 * qv1, axis=1)
            if USE_PROJ_EXACT:
                sc = tl.where(num > 1e-12, u_sq / (num + 1e-12), 0.0)
            else:
                den = tl.sum(qv0 * qv0 + qv1 * qv1, axis=1) + 1e-12
                sc = (num / den) * INV_ONE_MINUS_DELTA
        tl.store(
            (sub_base + SC_OFF).to(tl.pointer_type(tl.int16)) + offs_t,
            _pack_sc_gate_i16(sc, g.to(tl.uint8)),
        )

    @triton.jit
    def _pack_u8_1d(v, OUT_D: tl.constexpr, W: tl.constexpr):
        """Pack `8 // W` values of width `W` bits into uint8 (1D) via `tl.split`."""
        a, b = tl.split(tl.reshape(v, ((OUT_D * (8 // W)) // 2, 2)))
        r = a | (b << W)
        if W <= 2:
            a, b = tl.split(tl.reshape(r, ((OUT_D * (4 // W)) // 2, 2)))
            r = a | (b << (2 * W))
        if W == 1:
            a, b = tl.split(tl.reshape(r, (OUT_D, 2)))
            r = a | (b << 4)
        return r.to(tl.uint8)

    @triton.jit
    def _quant_pack_1d(
        x,
        g_u8,
        sub_base,
        off_t,
        cb_ptr,
        thr_ptr,
        CODES_OFF: tl.constexpr,
        SC_OFF: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        INV_ONE_MINUS_DELTA: tl.constexpr,
    ):
        """Vectorized quantize + bit-pack + scale store for a single `(HEAD_DIM,)`."""
        x_sq = tl.sum(x * x, axis=0)
        inv_rms = 1.0 / tl.sqrt(x_sq / HEAD_DIM + 1e-12)
        if BITS == 2:
            z = x * inv_rms
            t0, t1, t2 = (
                tl.load(thr_ptr + 0),
                tl.load(thr_ptr + 1),
                tl.load(thr_ptr + 2),
            )
            c0, c1, c2, c3 = (
                tl.load(cb_ptr + 0),
                tl.load(cb_ptr + 1),
                tl.load(cb_ptr + 2),
                tl.load(cb_ptr + 3),
            )
            q = (
                (z >= t0).to(tl.uint32)
                + (z >= t1).to(tl.uint32)
                + (z >= t2).to(tl.uint32)
            )
            qv = tl.where(q == 0, c0, tl.where(q == 1, c1, tl.where(q == 2, c2, c3)))
            PACK2: tl.constexpr = HEAD_DIM // 4
            tl.store(
                sub_base + CODES_OFF + off_t * PACK2 + tl.arange(0, PACK2),
                _pack_u8_1d(q, PACK2, 2),
            )
        elif BITS == 4:
            q = _bsearch_4b(x * inv_rms, thr_ptr).to(tl.uint32)
            qv = tl.load(cb_ptr + q)
            PACK4: tl.constexpr = HEAD_DIM // 2
            tl.store(
                sub_base + CODES_OFF + off_t * PACK4 + tl.arange(0, PACK4),
                _pack_u8_1d(q, PACK4, 4),
            )
        else:
            s = (x < 0.0).to(tl.uint32)
            m = _bsearch_4b(tl.abs(x) * inv_rms, thr_ptr).to(tl.uint32)
            qv_abs = tl.load(cb_ptr + m)
            qv = tl.where(s != 0, -qv_abs, qv_abs)
            HALF_D: tl.constexpr = HEAD_DIM // 2
            N_GRP: tl.constexpr = HEAD_DIM // 8
            PACK5: tl.constexpr = (HEAD_DIM * 5) // 8
            dst = sub_base + CODES_OFF + off_t * PACK5
            tl.store(dst + tl.arange(0, HALF_D), _pack_u8_1d(m, HALF_D, 4))
            tl.store(dst + HALF_D + tl.arange(0, N_GRP), _pack_u8_1d(s, N_GRP, 1))

        num = tl.sum(x * qv, axis=0)
        if USE_PROJ_EXACT:
            sc = tl.where(num > 1e-12, x_sq / (num + 1e-12), 0.0)
        else:
            den = tl.sum(qv * qv, axis=0) + 1e-12
            sc = (num / den) * INV_ONE_MINUS_DELTA
        tl.store(
            (sub_base + SC_OFF + off_t * 2).to(tl.pointer_type(tl.int16)),
            _pack_sc_gate_i16(sc, g_u8),
        )

    @triton.jit
    def _unpack_codes_2d(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        valid,
        cb_ptr,
        TILE_T: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
    ):
        """Unpack planar codes `(TILE_T, PACK_D)` -> `(TILE_T, D)` with zero 3D ops."""
        if BITS == 2:
            PACK2: tl.constexpr = HEAD_DIM // 4
            c0, c1, c2, c3 = (
                tl.load(cb_ptr + 0),
                tl.load(cb_ptr + 1),
                tl.load(cb_ptr + 2),
                tl.load(cb_ptr + 3),
            )
            b = tl.load(
                sub_base
                + CODES_OFF
                + (sub_off0 + offs_t[:, None]) * PACK2
                + tl.arange(0, PACK2)[None, :],
                mask=valid[:, None],
                other=0,
            ).to(tl.int32)
            q0, q1, q2, q3 = b & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3
            v0 = tl.where(q0 == 0, c0, tl.where(q0 == 1, c1, tl.where(q0 == 2, c2, c3)))
            v1 = tl.where(q1 == 0, c0, tl.where(q1 == 1, c1, tl.where(q1 == 2, c2, c3)))
            v2 = tl.where(q2 == 0, c0, tl.where(q2 == 1, c1, tl.where(q2 == 2, c2, c3)))
            v3 = tl.where(q3 == 0, c0, tl.where(q3 == 1, c1, tl.where(q3 == 2, c2, c3)))
            return tl.interleave(tl.interleave(v0, v2), tl.interleave(v1, v3))
        elif BITS == 4:
            PACK4: tl.constexpr = HEAD_DIM // 2
            b = tl.load(
                sub_base
                + CODES_OFF
                + (sub_off0 + offs_t[:, None]) * PACK4
                + tl.arange(0, PACK4)[None, :],
                mask=valid[:, None],
                other=0,
            ).to(tl.int32)
            return tl.interleave(
                tl.load(cb_ptr + (b & 0x0F)), tl.load(cb_ptr + ((b >> 4) & 0x0F))
            )
        else:
            HALF_D: tl.constexpr = HEAD_DIM // 2
            PACK5: tl.constexpr = (HEAD_DIM * 5) // 8
            op = tl.arange(0, HALF_D)
            tbase = sub_base + CODES_OFF + (sub_off0 + offs_t[:, None]) * PACK5
            b = tl.load(tbase + op[None, :], mask=valid[:, None], other=0).to(tl.int32)
            sb = tl.load(
                tbase + HALF_D + (op >> 2)[None, :], mask=valid[:, None], other=0
            ).to(tl.int32)
            sbit0 = (op & 3) * 2
            v0 = tl.load(cb_ptr + ((((sb >> sbit0[None, :]) & 1) << 4) | (b & 0x0F)))
            v1 = tl.load(
                cb_ptr + ((((sb >> (sbit0[None, :] + 1)) & 1) << 4) | ((b >> 4) & 0x0F))
            )
            return tl.interleave(v0, v1)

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
        """Compute FP16 rotated DC means (written to sub_base) using tiled passes so
        peak live tile stays <= (32, D) up to D=256."""
        offs_d = tl.arange(0, HEAD_DIM)
        USE_SPLIT: tl.constexpr = (HEAD_DIM >= 256) and (SUB_BLK >= 32)
        if not USE_SPLIT:
            offs_t = tl.arange(0, SUB_BLK)
            tok_idx = (
                (pid_m * SUB_BLK + offs_t).to(tl.int64)
                if CONTIG_TOK
                else tl.load(sub_tok_idx_ptr + pid_m * SUB_BLK + offs_t).to(tl.int64)
            )
            k = tl.load(
                k_ptr
                + tok_idx[:, None] * stride_kn
                + pid_h * stride_kh
                + offs_d[None, :]
            ).to(tl.float32)
            if HAS_SINK_MASK:
                w = tl.where(tl.load(sink_mask_ptr + tok_idx) != 0, 0.0, 1.0)
            else:
                k_norm = tl.sqrt(tl.maximum(tl.sum(k * k, axis=1), 1e-12))
                m0 = tl.sum(k_norm, axis=0) / SUB_BLK
                w0 = tl.where(k_norm <= 2.0 * tl.maximum(m0, 1e-6), 1.0, 0.0)
                m1 = tl.sum(k_norm * w0, axis=0) / tl.maximum(tl.sum(w0, axis=0), 1.0)
                w = tl.where(k_norm <= 3.0 * tl.maximum(m1, 1e-6), 1.0, 0.0)
            cnt = tl.maximum(tl.sum(w, axis=0), 1.0)
            k_mu_f16 = tl.maximum(
                tl.minimum(tl.sum(k * w[:, None], axis=0) / cnt, 65504.0), -65504.0
            ).to(tl.float16)
            tl.store(
                (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d, k_mu_f16
            )
            v = tl.load(
                v_ptr
                + tok_idx[:, None] * stride_vn
                + pid_h * stride_vh
                + offs_d[None, :]
            ).to(tl.float32)
            v_mu_f16 = tl.maximum(
                tl.minimum(tl.sum(v * w[:, None], axis=0) / cnt, 65504.0), -65504.0
            ).to(tl.float16)
            tl.store(
                (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d, v_mu_f16
            )
            return k_mu_f16.to(tl.float32), v_mu_f16.to(tl.float32)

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
        k1 = tl.load(
            k_ptr + tok1[:, None] * stride_kn + pid_h * stride_kh + offs_d[None, :]
        ).to(tl.float32)
        if HAS_SINK_MASK:
            w_lo = tl.where(tl.load(sink_mask_ptr + tok0) != 0, 0.0, 1.0)
            w_hi = tl.where(tl.load(sink_mask_ptr + tok1) != 0, 0.0, 1.0)
        else:
            kn0 = tl.sqrt(tl.maximum(tl.sum(k0 * k0, axis=1), 1e-12))
            kn1 = tl.sqrt(tl.maximum(tl.sum(k1 * k1, axis=1), 1e-12))
            t0_thr = 2.0 * tl.maximum(
                (tl.sum(kn0, axis=0) + tl.sum(kn1, axis=0)) / SUB_BLK, 1e-6
            )
            w0_lo = tl.where(kn0 <= t0_thr, 1.0, 0.0)
            w0_hi = tl.where(kn1 <= t0_thr, 1.0, 0.0)
            c0 = tl.maximum(tl.sum(w0_lo, axis=0) + tl.sum(w0_hi, axis=0), 1.0)
            t1_thr = 3.0 * tl.maximum(
                (tl.sum(kn0 * w0_lo, axis=0) + tl.sum(kn1 * w0_hi, axis=0)) / c0, 1e-6
            )
            w_lo = tl.where(kn0 <= t1_thr, 1.0, 0.0)
            w_hi = tl.where(kn1 <= t1_thr, 1.0, 0.0)
        cnt = tl.maximum(tl.sum(w_lo, axis=0) + tl.sum(w_hi, axis=0), 1.0)
        k_mean = (
            tl.sum(k0 * w_lo[:, None], axis=0) + tl.sum(k1 * w_hi[:, None], axis=0)
        ) / cnt
        k_mu_f16 = tl.maximum(tl.minimum(k_mean, 65504.0), -65504.0).to(tl.float16)
        tl.store(
            (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d, k_mu_f16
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
            (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d, v_mu_f16
        )
        return k_mu_f16.to(tl.float32), v_mu_f16.to(tl.float32)

    @triton.jit
    def _manifold_dc_scatter_kernel(
        k_rot_ptr,
        v_rot_ptr,
        k_gate_ptr,
        v_gate_ptr,
        kv_sub_ptr,
        sub_tok_idx_ptr,
        sub_ids_ptr,
        sink_mask_ptr,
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
        """Fused per-sub-block FP16 rotated DC mean + sign-bit gating."""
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
            tok_idx = (
                (pid_m * SUB_BLK + offs_t).to(tl.int64)
                if CONTIG_TOK
                else tl.load(sub_tok_idx_ptr + pid_m * SUB_BLK + offs_t).to(tl.int64)
            )
            k_ptrs = (
                k_rot_ptr
                + tok_idx[:, None] * stride_kn
                + pid_h * stride_kh
                + offs_d[None, :]
            )
            k = tl.load(k_ptrs).to(tl.float32)
            kd = k - k_mu_f[None, :]
            gk = tl.sum(kd * kd, axis=1) < tl.sum(k * k, axis=1)
            tl.store(
                k_ptrs, tl.where(gk[:, None], kd, k).to(k_rot_ptr.dtype.element_ty)
            )
            tl.store(
                k_gate_ptr + tok_idx * stride_gn + pid_h * stride_gh, gk.to(tl.uint8)
            )

            v_ptrs = (
                v_rot_ptr
                + tok_idx[:, None] * stride_vn
                + pid_h * stride_vh
                + offs_d[None, :]
            )
            v = tl.load(v_ptrs).to(tl.float32)
            vd = v - v_mu_f[None, :]
            gv = tl.sum(vd * vd, axis=1) < tl.sum(v * v, axis=1)
            tl.store(
                v_ptrs, tl.where(gv[:, None], vd, v).to(v_rot_ptr.dtype.element_ty)
            )
            tl.store(
                v_gate_ptr + tok_idx * stride_gn + pid_h * stride_gh, gv.to(tl.uint8)
            )

    @triton.jit
    def _fused_store_side(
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
        BITS: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        INV_ONE_MINUS_DELTA: tl.constexpr,
    ):
        mu_ptr = (sub_base + MU_OFF).to(tl.pointer_type(tl.float16))
        TILE_T: tl.constexpr = (
            8
            if (HEAD_DIM >= 256 and SUB_BLK >= 8)
            else (16 if SUB_BLK >= 16 else SUB_BLK)
        )
        for tb in tl.static_range(0, SUB_BLK, TILE_T):
            offs_t = tb + tl.arange(0, TILE_T)
            tok_idx = (pid_m * SUB_BLK + offs_t).to(tl.int64)
            _quant_pack_2d(
                src_ptr,
                tok_idx,
                stride_n,
                pid_h,
                stride_h,
                mu_ptr,
                sub_base,
                offs_t,
                cb_ptr,
                thr_ptr,
                CODES_OFF=CODES_OFF,
                SC_OFF=SC_OFF,
                TILE_T=TILE_T,
                HEAD_DIM=HEAD_DIM,
                BITS=BITS,
                USE_PROJ_EXACT=USE_PROJ_EXACT,
                INV_ONE_MINUS_DELTA=INV_ONE_MINUS_DELTA,
                HAS_MU=True,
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
        contiguous sub-blocks."""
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
        _fused_store_side(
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
            BITS=BITS,
            USE_PROJ_EXACT=USE_PROJ_EXACT,
            INV_ONE_MINUS_DELTA=INV_ONE_MINUS_DELTA_K,
        )
        _fused_store_side(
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
            BITS=BITS,
            USE_PROJ_EXACT=V_USE_PROJ_EXACT,
            INV_ONE_MINUS_DELTA=INV_ONE_MINUS_DELTA_V,
        )

    @triton.jit
    def _manifold_store_planar_kernel(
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
        BITS: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        V_USE_PROJ_EXACT: tl.constexpr,
        INV_ONE_MINUS_DELTA_K: tl.constexpr,
        INV_ONE_MINUS_DELTA_V: tl.constexpr,
        HAS_GATES: tl.constexpr,
    ):
        """Fused graph-safe 2/4/5-bit planar ManifoldKV-v2 quantize + pack + scatter."""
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
        offs_d = tl.arange(0, HEAD_DIM)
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
        xk = tl.load(k_rot_ptr + pid_n * stride_kn + pid_h * stride_kh + offs_d).to(
            tl.float32
        )
        _quant_pack_1d(
            xk,
            gk,
            sub_base,
            off_t,
            cb_ptr,
            thr_ptr,
            CODES_OFF=K_OFF,
            SC_OFF=KSC_OFF,
            HEAD_DIM=HEAD_DIM,
            BITS=BITS,
            USE_PROJ_EXACT=USE_PROJ_EXACT,
            INV_ONE_MINUS_DELTA=INV_ONE_MINUS_DELTA_K,
        )
        xv = tl.load(v_rot_ptr + pid_n * stride_vn + pid_h * stride_vh + offs_d).to(
            tl.float32
        )
        _quant_pack_1d(
            xv,
            gv,
            sub_base,
            off_t,
            cb_ptr,
            thr_ptr,
            CODES_OFF=V_OFF,
            SC_OFF=VSC_OFF,
            HEAD_DIM=HEAD_DIM,
            BITS=BITS,
            USE_PROJ_EXACT=V_USE_PROJ_EXACT,
            INV_ONE_MINUS_DELTA=INV_ONE_MINUS_DELTA_V,
        )

    @triton.jit
    def _unpack_side_to_bf16(
        sub_base,
        cb_ptr,
        out_ptr,
        pos0,
        kv_len,
        pid_h,
        stride_ot,
        stride_oh,
        CODES_OFF: tl.constexpr,
        SC_OFF: tl.constexpr,
        MU_OFF: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
    ):
        offs_d = tl.arange(0, HEAD_DIM)
        mu = tl.load((sub_base + MU_OFF).to(tl.pointer_type(tl.float16)) + offs_d).to(
            tl.float32
        )
        TILE_T: tl.constexpr = 32 if (HEAD_DIM >= 256 and SUB_BLK >= 32) else SUB_BLK
        for tb in tl.static_range(0, SUB_BLK, TILE_T):
            offs_t = tl.arange(0, TILE_T)
            sub_t = tb + offs_t
            pos = pos0 + sub_t
            valid = pos < kv_len
            sc_i16 = tl.load(
                (sub_base + SC_OFF).to(tl.pointer_type(tl.int16)) + sub_t,
                mask=valid,
                other=0,
            )
            sc, gate = _decode_sc_gate_i16(sc_i16)
            vals = _unpack_codes_2d(
                sub_base,
                CODES_OFF,
                tb,
                offs_t,
                valid,
                cb_ptr,
                TILE_T=TILE_T,
                HEAD_DIM=HEAD_DIM,
                BITS=BITS,
            ).to(tl.float32)
            out = vals * sc[:, None] + gate[:, None] * mu[None, :]
            tl.store(
                out_ptr
                + pos[:, None] * stride_ot
                + pid_h * stride_oh
                + offs_d[None, :],
                out.to(tl.bfloat16),
                mask=valid[:, None],
            )

    @triton.jit
    def _manifold_unpack_paged_planar_kernel(
        kv_sub_ptr,
        block_table_ptr,
        cb_ptr,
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
        BITS: tl.constexpr,
    ):
        """Single-launch planar 2/4/5-bit unpack (+ gated FP16 DC mean) -> BF16."""
        pid_sub = tl.program_id(0)
        pid_h = tl.program_id(1)
        pos0 = pid_sub * SUB_BLK
        blk_idx = pos0 // BLOCK_SIZE
        sub_in_blk = (pos0 - blk_idx * BLOCK_SIZE) // SUB_BLK
        phys_blk = tl.load(block_table_ptr + blk_idx).to(tl.int64)
        sub_base = (
            kv_sub_ptr
            + phys_blk * stride_cb
            + sub_in_blk * stride_cs
            + pid_h * stride_ch
        )
        _unpack_side_to_bf16(
            sub_base,
            cb_ptr,
            k_out_ptr,
            pos0,
            kv_len,
            pid_h,
            stride_ot,
            stride_oh,
            CODES_OFF=K_OFF,
            SC_OFF=KSC_OFF,
            MU_OFF=KMU_OFF,
            SUB_BLK=SUB_BLK,
            HEAD_DIM=HEAD_DIM,
            BITS=BITS,
        )
        _unpack_side_to_bf16(
            sub_base,
            cb_ptr,
            v_out_ptr,
            pos0,
            kv_len,
            pid_h,
            stride_ot,
            stride_oh,
            CODES_OFF=V_OFF,
            SC_OFF=VSC_OFF,
            MU_OFF=VMU_OFF,
            SUB_BLK=SUB_BLK,
            HEAD_DIM=HEAD_DIM,
            BITS=BITS,
        )


def _quantize_rotated_tensor_cpu(
    x_rot: torch.Tensor,
    bits: int,
    preset: ManifoldPreset,
    gate: torch.Tensor | None = None,
    is_value: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    cb, thr = get_lloyd_max_codebook(bits, x_rot.device)
    x_sq = x_rot.pow(2).sum(dim=-1, keepdim=True)
    rms = (x_sq / float(x_rot.shape[-1]) + 1e-12).sqrt()
    codes = torch.bucketize((x_rot / rms).contiguous(), thr)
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
    """View `(num_blocks, block_size, Hk, ss)` uint8 (allowing padded inter-block
    `stride(0)` on hybrid models) as 4D `(num_blocks, n_sub, Hk, sub_blk * ss)`."""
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
    k_rot: torch.Tensor,
    v_rot: torch.Tensor,
    kv_sub4d: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int,
    sub_blk: int,
    layout: dict[str, tuple[int, int]],
    sink_token_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Compute per-sub-block FP16 rotated DC means + 0-byte sign-bit gates for every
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

    valid = slot_mapping >= 0
    if not bool(valid.any()):
        return None
    sub_ids = torch.where(
        valid, slot_mapping // sub_blk, torch.full_like(slot_mapping, -1)
    )
    uniq, inv, counts = torch.unique(
        sub_ids[valid], return_inverse=True, return_counts=True
    )
    full_mask = counts == sub_blk
    if not bool(full_mask.any()):
        return None

    k_gate = torch.zeros((N, Hk), device=device, dtype=torch.uint8)
    v_gate = torch.zeros((N, Hk), device=device, dtype=torch.uint8)
    M = int(full_mask.sum().item())

    full_tok_idx = valid.nonzero(as_tuple=False).squeeze(-1)[full_mask[inv]]
    full_sub_of_tok = sub_ids[full_tok_idx]
    order = torch.argsort(full_sub_of_tok, stable=True)
    sorted_idx = full_tok_idx[order].view(M, sub_blk)
    sorted_subs = full_sub_of_tok[order].view(M, sub_blk)[:, 0]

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

    k_grp, v_grp = k_rot[sorted_idx], v_rot[sorted_idx]
    if sink_token_mask is not None:
        w = (~sink_token_mask[sorted_idx]).float().unsqueeze(-1).unsqueeze(-1)
    else:
        k_norm = k_grp.square().sum(dim=-1).sqrt()
        k_med = k_norm.median(dim=1, keepdim=True).values.clamp_min(1e-6)
        w = (k_norm <= 3.0 * k_med).float().unsqueeze(-1)
    cnt = w.sum(dim=1).clamp_min(1.0)
    k_mu_fp16 = (
        ((k_grp * w).sum(dim=1) / cnt).clamp(-65504.0, 65504.0).to(torch.float16)
    ).contiguous()
    v_mu_fp16 = (
        ((v_grp * w).sum(dim=1) / cnt).clamp(-65504.0, 65504.0).to(torch.float16)
    ).contiguous()
    sorted_blks = sorted_subs // n_sub
    sorted_sib = sorted_subs - sorted_blks * n_sub
    kv_sub4d[sorted_blks, sorted_sib, :, kmu0:kmu1] = k_mu_fp16.view(torch.uint8)
    kv_sub4d[sorted_blks, sorted_sib, :, vmu0:vmu1] = v_mu_fp16.view(torch.uint8)

    kd = k_grp - k_mu_fp16.float().unsqueeze(1)
    vd = v_grp - v_mu_fp16.float().unsqueeze(1)
    gk_grp = kd.square().sum(dim=-1) < k_grp.square().sum(dim=-1)
    gv_grp = vd.square().sum(dim=-1) < v_grp.square().sum(dim=-1)
    flat_idx = sorted_idx.reshape(-1)
    k_rot[flat_idx] = torch.where(gk_grp.unsqueeze(-1), kd, k_grp).reshape(-1, Hk, D)
    v_rot[flat_idx] = torch.where(gv_grp.unsqueeze(-1), vd, v_grp).reshape(-1, Hk, D)
    k_gate[flat_idx] = gk_grp.reshape(-1, Hk).to(torch.uint8)
    v_gate[flat_idx] = gv_grp.reshape(-1, Hk).to(torch.uint8)
    return k_gate, v_gate


def _launch_planar_store(
    k_rot: torch.Tensor,
    v_rot: torch.Tensor,
    kv_sub4d: torch.Tensor,
    sm: torch.Tensor,
    cb: torch.Tensor,
    thr: torch.Tensor,
    layout: dict[str, tuple[int, int]],
    block_size: int,
    sub_blk: int,
    preset: ManifoldPreset,
    inv_k: float,
    inv_v: float,
    k_gate: torch.Tensor | None = None,
    v_gate: torch.Tensor | None = None,
) -> None:
    N, Hk, D = k_rot.shape
    has_gates = k_gate is not None and v_gate is not None
    dg = k_gate if k_gate is not None else kv_sub4d
    dvg = v_gate if v_gate is not None else kv_sub4d
    _manifold_store_planar_kernel[(N, Hk)](
        k_rot,
        v_rot,
        dg,
        dvg,
        kv_sub4d,
        sm,
        cb,
        thr,
        k_rot.stride(0),
        k_rot.stride(1),
        v_rot.stride(0),
        v_rot.stride(1),
        dg.stride(0) if has_gates else 0,
        dg.stride(1) if has_gates else 0,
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
        BITS=preset.k_bits,
        USE_PROJ_EXACT=preset.use_proj_exact,
        V_USE_PROJ_EXACT=preset.v_use_proj_exact,
        INV_ONE_MINUS_DELTA_K=inv_k,
        INV_ONE_MINUS_DELTA_V=inv_v,
        HAS_GATES=has_gates,
    )


def manifold_store(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    R_k_mat: torch.Tensor | None = None,
    sink_token_mask: torch.Tensor | None = None,
    R_v_work: torch.Tensor | None = None,
    R_k_work: torch.Tensor | None = None,
    contig_hint: bool | None = None,
    return_rotated: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Rotate K & V, compute per-sub-block FP16 DC means + sign-bit gates, Lloyd-Max
    quantize with exact projection scale, and scatter-store into planar kv_cache."""
    N, Hk, D = key.shape
    if N == 0:
        return (None, None) if return_rotated else None  # type: ignore[return-value]
    _, block_size, _, ss = kv_cache.shape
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
        cb, thr = (
            get_lloyd_max_5b_pos(key.device)
            if preset.k_bits == 5
            else get_lloyd_max_codebook(preset.k_bits, key.device)
        )
        inv_k = (1.0 / (1.0 - LM_DELTA[preset.k_bits])) if preset.k_unbiased else 1.0
        inv_v = (1.0 / (1.0 - LM_DELTA[preset.v_bits])) if preset.v_unbiased else 1.0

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
                    N_SUB=block_size // sub_blk,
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
                    _launch_planar_store(
                        k_rot[aligned_n:],
                        v_rot[aligned_n:],
                        kv_sub4d,
                        sm[aligned_n:],
                        cb,
                        thr,
                        layout,
                        block_size,
                        sub_blk,
                        preset,
                        inv_k,
                        inv_v,
                    )
                return (k_rot, v_rot) if return_rotated else None

    k_gate: torch.Tensor | None = None
    v_gate: torch.Tensor | None = None
    k_rot_work, v_rot_work = k_rot, v_rot
    if preset.use_dc_gate and sub_blk <= N and not _is_graph_capturing(key.device):
        if return_rotated:
            k_rot_work, v_rot_work = k_rot.clone(), v_rot.clone()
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
        _launch_planar_store(
            k_rot_work,
            v_rot_work,
            kv_sub4d,
            sm,
            cb,
            thr,
            layout,
            block_size,
            sub_blk,
            preset,
            inv_k,
            inv_v,
            k_gate=k_gate,
            v_gate=v_gate,
        )
        return (k_rot, v_rot) if return_rotated else None

    k_codes, k_sc_b = _quantize_rotated_tensor_cpu(
        k_rot_work.float(), preset.k_bits, preset, gate=k_gate, is_value=False
    )
    v_codes, v_sc_b = _quantize_rotated_tensor_cpu(
        v_rot_work.float(), preset.v_bits, preset, gate=v_gate, is_value=True
    )
    k_pack, v_pack = (D * preset.k_bits) // 8, (D * preset.v_bits) // 8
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
            vi, pb, sb, ot = (
                int(valid_idx[i].item()),
                int(phys_blks[i].item()),
                int(sibs[i].item()),
                int(offs[i].item()),
            )
            kv_sub4d[pb, sb, :, k0 + ot * k_pack : k0 + (ot + 1) * k_pack] = k_codes[vi]
            kv_sub4d[pb, sb, :, v0 + ot * v_pack : v0 + (ot + 1) * v_pack] = v_codes[vi]
            kv_sub4d[pb, sb, :, ksc0 + ot * 2 : ksc0 + (ot + 1) * 2] = k_sc_b[vi]
            kv_sub4d[pb, sb, :, vsc0 + ot * 2 : vsc0 + (ot + 1) * 2] = v_sc_b[vi]
    return (k_rot, v_rot) if return_rotated else None


def _dequant_planar_subblock(
    kv_sub_slice: torch.Tensor,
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
    k_pack, v_pack = (head_dim * preset.k_bits) // 8, (head_dim * preset.v_bits) // 8

    k_c = unpack_bits(
        kv_sub_slice[:, :, layout["k_codes"][0] : layout["k_codes"][1]].reshape(
            M, Hk, sub_blk, k_pack
        ),
        preset.k_bits,
        head_dim,
    )
    v_c = unpack_bits(
        kv_sub_slice[:, :, layout["v_codes"][0] : layout["v_codes"][1]].reshape(
            M, Hk, sub_blk, v_pack
        ),
        preset.v_bits,
        head_dim,
    )
    k_sc, g_k = unpack_scale_gate_u16(
        kv_sub_slice[:, :, layout["k_sc"][0] : layout["k_sc"][1]]
        .contiguous()
        .view(torch.uint16)
        .reshape(M, Hk, sub_blk)
    )
    v_sc, g_v = unpack_scale_gate_u16(
        kv_sub_slice[:, :, layout["v_sc"][0] : layout["v_sc"][1]]
        .contiguous()
        .view(torch.uint16)
        .reshape(M, Hk, sub_blk)
    )
    k_mu = (
        kv_sub_slice[:, :, layout["k_mu"][0] : layout["k_mu"][1]]
        .contiguous()
        .view(torch.float16)
        .float()
    )
    v_mu = (
        kv_sub_slice[:, :, layout["v_mu"][0] : layout["v_mu"][1]]
        .contiguous()
        .view(torch.float16)
        .float()
    )

    k_rot = (
        (cb_k[k_c] * k_sc.unsqueeze(-1) + g_k.unsqueeze(-1) * k_mu.unsqueeze(2))
        .transpose(1, 2)
        .contiguous()
    )
    v_rot = (
        (cb_v[v_c] * v_sc.unsqueeze(-1) + g_v.unsqueeze(-1) * v_mu.unsqueeze(2))
        .transpose(1, 2)
        .contiguous()
    )
    if rotated_space:
        return k_rot.to(out_dtype), v_rot.to(out_dtype)

    R_T = R_mat.to(device=kv_sub_slice.device, dtype=torch.float32).T.contiguous()
    R_k_inv = (
        R_k_inv_mat.to(device=kv_sub_slice.device, dtype=torch.float32)
        if R_k_inv_mat is not None
        else R_T
    )
    return torch.matmul(k_rot, R_k_inv).to(out_dtype), torch.matmul(v_rot, R_T).to(
        out_dtype
    )


def manifold_dequant_slots(
    kv_cache: torch.Tensor,
    slot_indices: torch.Tensor,
    head_dim: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    R_k_inv_mat: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize specific slot indices from planar `kv_cache` -> `(N, Hk, D)`."""
    _, block_size, _, _ = kv_cache.shape
    sub_blk = dc_subblock_size(block_size)
    n_sub = block_size // sub_blk
    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
    slots = slot_indices.to(torch.int64)
    phys_subs = slots // sub_blk
    offs = slots - phys_subs * sub_blk
    uniq_subs, inv = torch.unique(phys_subs, return_inverse=True)
    k_u, v_u = _dequant_planar_subblock(
        kv_sub4d[uniq_subs // n_sub, uniq_subs % n_sub],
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
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    rotated_space: bool = False,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Gather & dequantize per-sequence `(K_b, V_b)` tensors of shape
    `(seq_len_b, Hk, D)`."""
    _, block_size, Hk, _ = kv_cache.shape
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
            empty = torch.empty(
                (0, Hk, head_dim), device=kv_cache.device, dtype=out_dtype
            )
            ks.append(empty)
            vs.append(empty.clone())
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
                sk, sv = sink_k[s_slot, :ns].float(), sink_v[s_slot, :ns].float()
                if not rotated_space:
                    sk, sv = torch.matmul(sk, R_k_inv), torch.matmul(sv, R_T)
                kb[:ns], vb[:ns] = sk.to(out_dtype), sv.to(out_dtype)
        ks.append(kb)
        vs.append(vb)
    return ks, vs


def manifold_unpack_paged_to_bf16(
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    kv_len: int,
    head_dim: int,
    preset: ManifoldPreset,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    sink_slot: int | None = None,
) -> None:
    """Single-launch fused Triton unpack of planar ManifoldKV-v2 (+ DC mean & sinks)."""
    _, block_size, Hk, _ = kv_cache.shape
    sub_blk = dc_subblock_size(block_size)
    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
    layout = subblock_layout(head_dim, preset, sub_blk=sub_blk)
    bt = (
        block_table_row
        if block_table_row.dtype == torch.int32 and block_table_row.is_contiguous()
        else block_table_row.to(torch.int32).contiguous()
    )
    grid = ((kv_len + sub_blk - 1) // sub_blk, Hk)
    cb = _get_unpack_cb_f32(preset.k_bits, kv_cache.device)
    _manifold_unpack_paged_planar_kernel[grid](
        kv_sub4d,
        bt,
        cb,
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
        BITS=preset.k_bits,
        num_warps=4,
    )

    if sink_k is not None and sink_v is not None and kv_len > 0:
        if sink_slot is not None:
            s_slot = sink_slot
        elif blk_to_sink is not None:
            s_slot = int(blk_to_sink[int(bt[0].item())].item())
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
