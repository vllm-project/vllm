# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified ManifoldKV-v2 planar head-major split-K FlashDecoding & Speculative-Verify
Triton kernels (CUDA and Intel XPU)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from vllm.logger import init_logger
from vllm.v1.attention.ops.manifold.format import (
    ManifoldPreset,
    dc_subblock_size,
    get_lloyd_max_5b_pos,
    get_lloyd_max_codebook,
    subblock_layout,
)
from vllm.v1.attention.ops.manifold.tail_ring import (
    bp_tail_read_slice,
    compute_bp_tail_layout,
)
from vllm.v1.attention.ops.manifold.triton_store import (
    as_planar_subblocks,
    manifold_dequant_kv,
)

logger = init_logger(__name__)

try:
    import triton
    import triton.language as tl

    from vllm.v1.attention.ops.manifold.triton_store import _decode_sc_gate_i16

    HAVE_TRITON = True
except Exception:
    HAVE_TRITON = False


_CB_FP16_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def _get_cb_fp16(bits: int, device: torch.device) -> torch.Tensor:
    """Cached L1-resident FP16 Lloyd-Max lookup table (4/16/32 entries)."""
    key = (bits, str(device))
    t = _CB_FP16_CACHE.get(key)
    if t is None:
        if bits in (2, 4):
            cb, _ = get_lloyd_max_codebook(bits, device)
            t = cb.to(torch.float16).contiguous()
        elif bits == 5:
            cb_pos, _ = get_lloyd_max_5b_pos(device)
            t = torch.cat([cb_pos, -cb_pos], dim=0).to(torch.float16).contiguous()
        else:
            raise ValueError(f"Unsupported bits={bits}")
        _CB_FP16_CACHE[key] = t
    return t


def _choose_num_splits(
    B: int, Hk: int, max_seq_len: int, tile_t: int, is_xpu: bool = False
) -> int:
    n_tiles = max(1, (max_seq_len + tile_t - 1) // tile_t)
    if n_tiles <= 2:
        return 1
    if max_seq_len < 1024:
        ns = 8 if B * Hk <= 32 else 4
    elif max_seq_len < 4096:
        ns = 16 if B * Hk <= 32 else 8
    elif max_seq_len < 65536:
        ns = 32 if (B * Hk <= 64 or is_xpu) else 16
    else:
        ns = 64 if (B * Hk <= 64 or is_xpu) else 32
    return min(ns, n_tiles)


if HAVE_TRITON:

    @triton.jit
    def _manifold_splitk_combine_kernel(
        mid_o_ptr,
        mid_lse_ptr,
        sinks_ptr,
        out_rot_ptr,
        stride_moq,
        stride_moh,
        stride_mos,
        stride_lq,
        stride_lh,
        stride_oq,
        stride_oh,
        NUM_SPLITS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HAS_SINKS: tl.constexpr,
    ):
        """Fused single-launch Split-K LSE softmax + weighted value combine."""
        pid_bq = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_s = tl.arange(0, NUM_SPLITS)
        offs_d = tl.arange(0, HEAD_DIM)
        lse = tl.load(mid_lse_ptr + pid_bq * stride_lq + pid_h * stride_lh + offs_s)
        max_lse = tl.max(lse, axis=0)
        if HAS_SINKS:
            sink_v = tl.load(sinks_ptr + pid_h).to(tl.float32)
            max_lse = tl.maximum(max_lse, sink_v)
        valid_any = max_lse > -1e30
        ex = tl.where(valid_any, tl.exp(lse - max_lse), 0.0)
        denom = tl.sum(ex, axis=0)
        if HAS_SINKS:
            denom = denom + tl.where(valid_any, tl.exp(sink_v - max_lse), 0.0)
        w = ex * tl.where(denom > 0.0, 1.0 / tl.maximum(denom, 1e-30), 0.0)

        mo_base = mid_o_ptr + pid_bq * stride_moq + pid_h * stride_moh
        acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        for s in tl.static_range(NUM_SPLITS):
            ws = tl.sum(tl.where(offs_s == s, w, 0.0), axis=0)
            acc += ws * tl.load(mo_base + s * stride_mos + offs_d)
        tl.store(out_rot_ptr + pid_bq * stride_oq + pid_h * stride_oh + offs_d, acc)

    @triton.jit
    def _online_softmax_step(
        raw_logits,
        valid,
        pos,
        past_len,
        q_step,
        m_i,
        l_i,
        Q_LEN: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
    ):
        if Q_LEN > 1:
            pv = valid[None, :] & (pos[None, :] <= (past_len + q_step[:, None]))
            if SLIDING_WINDOW > 0:
                pv = pv & (
                    pos[None, :] >= (past_len + q_step[:, None] - SLIDING_WINDOW + 1)
                )
            logits = tl.where(pv, raw_logits, -float("inf"))
        else:
            logits = tl.where(valid[None, :], raw_logits, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(logits, axis=1))
        alpha = tl.where(m_new > -1e30, tl.exp(m_i - m_new), 0.0)
        p = tl.where(m_new[:, None] > -1e30, tl.exp(logits - m_new[:, None]), 0.0)
        return p, alpha, m_new, l_i * alpha + tl.sum(p, axis=1)

    @triton.jit
    def _unpack_2way(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        offs_p,
        valid,
        cb_ptr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
    ):
        """Zero-shuffle 2-way (even/odd) planar unpack for 4-bit and 5-bit."""
        if BITS == 4:
            PACK4: tl.constexpr = HEAD_DIM // 2
            b = tl.load(
                sub_base
                + CODES_OFF
                + (sub_off0 + offs_t[:, None]) * PACK4
                + offs_p[None, :],
                mask=valid[:, None],
                other=0,
            ).to(tl.int32)
            return tl.load(cb_ptr + (b & 0x0F)), tl.load(cb_ptr + ((b >> 4) & 0x0F))
        else:
            HALF_D: tl.constexpr = HEAD_DIM // 2
            PACK5: tl.constexpr = (HEAD_DIM * 5) // 8
            tbase = sub_base + CODES_OFF + (sub_off0 + offs_t[:, None]) * PACK5
            b = tl.load(tbase + offs_p[None, :], mask=valid[:, None], other=0).to(
                tl.int32
            )
            sb = tl.load(
                tbase + HALF_D + (offs_p >> 2)[None, :], mask=valid[:, None], other=0
            ).to(tl.int32)
            sbit0 = (offs_p & 3) * 2
            v0 = tl.load(cb_ptr + ((((sb >> sbit0[None, :]) & 1) << 4) | (b & 0x0F)))
            v1 = tl.load(
                cb_ptr + ((((sb >> (sbit0[None, :] + 1)) & 1) << 4) | ((b >> 4) & 0x0F))
            )
            return v0, v1

    @triton.jit
    def _unpack_4way_2b(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        offs_p,
        valid,
        c0,
        c1,
        c2,
        c3,
        HEAD_DIM: tl.constexpr,
    ):
        """Zero-gather, zero-shuffle 4-way register-LUT unpack for 2-bit."""
        PACK_D: tl.constexpr = HEAD_DIM // 4
        b = tl.load(
            sub_base
            + CODES_OFF
            + (sub_off0 + offs_t[:, None]) * PACK_D
            + offs_p[None, :],
            mask=valid[:, None],
            other=0,
        ).to(tl.int32)
        q0, q1, q2, q3 = b & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3
        v0 = tl.where(q0 == 0, c0, tl.where(q0 == 1, c1, tl.where(q0 == 2, c2, c3)))
        v1 = tl.where(q1 == 0, c0, tl.where(q1 == 1, c1, tl.where(q1 == 2, c2, c3)))
        v2 = tl.where(q2 == 0, c0, tl.where(q2 == 1, c1, tl.where(q2 == 2, c2, c3)))
        v3 = tl.where(q3 == 0, c0, tl.where(q3 == 1, c1, tl.where(q3 == 2, c2, c3)))
        return v0, v1, v2, v3

    @triton.jit
    def _sink_softmax(
        dot_s, st, past_len, q_step, m_i, l_i, Q_LEN: tl.constexpr, SW: tl.constexpr
    ):
        if Q_LEN > 1:
            sv_m = st <= (past_len + q_step)
            if SW > 0:
                sv_m = sv_m & (st >= (past_len + q_step - SW + 1))
            dot_s = tl.where(sv_m, dot_s, -float("inf"))
        m_new = tl.maximum(m_i, dot_s)
        alpha = tl.where(m_new > -1e30, tl.exp(m_i - m_new), 0.0)
        ps = tl.where(m_new > -1e30, tl.exp(dot_s - m_new), 0.0)
        return alpha, ps, m_new, l_i * alpha + ps

    @triton.jit
    def _tail_addrs(
        tail_off,
        offs_t,
        tail_start,
        tail_rem,
        start_all,
        seq_len,
        has_seq_sink,
        tail_blk_table_ptr,
        kv_bf16_ptr,
        pid_b,
        pid_kv,
        stride_ts,
        stride_tt,
        stride_th,
        HAS_EXACT_SINKS: tl.constexpr,
        TOKS_PER_BLK: tl.constexpr,
        STRIDE_TBT: tl.constexpr,
        MAX_TBT_IDX: tl.constexpr,
    ):
        t_idx = tail_off + offs_t
        pos_t = tail_start + t_idx
        valid_t = (t_idx < tail_rem) & (pos_t >= start_all) & (pos_t < seq_len)
        if HAS_EXACT_SINKS:  # noqa: SIM102
            if has_seq_sink:
                valid_t = valid_t & (pos_t >= 4)
        tb_i = tl.minimum(t_idx // TOKS_PER_BLK, MAX_TBT_IDX)
        tb_off = t_idx - tb_i * TOKS_PER_BLK
        t_phys = tl.load(
            tail_blk_table_ptr + pid_b * STRIDE_TBT + tb_i, mask=valid_t, other=0
        ).to(tl.int64)
        tk_b = (
            kv_bf16_ptr
            + t_phys[:, None] * stride_ts
            + tb_off[:, None] * stride_tt
            + pid_kv * stride_th
        )
        return pos_t, valid_t, tk_b

    @triton.jit
    def _quant_tile_meta(
        tile_idx,
        offs_t,
        start_all,
        quant_end,
        has_seq_sink,
        block_table_ptr,
        kv_sub_ptr,
        pid_b,
        pid_kv,
        stride_btb,
        stride_cb,
        stride_cs,
        stride_ch,
        TILE_T: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
    ):
        pos0 = tile_idx * TILE_T
        pos = pos0 + offs_t
        valid = (pos >= start_all) & (pos < quant_end)
        if HAS_EXACT_SINKS:  # noqa: SIM102
            if has_seq_sink:
                valid = valid & (pos >= 4)
        blk_idx = pos0 // BLOCK_SIZE
        blk_off0 = pos0 - blk_idx * BLOCK_SIZE
        sub_in_blk = blk_off0 // SUB_BLK
        sub_off0 = blk_off0 - sub_in_blk * SUB_BLK
        phys_blk = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx).to(tl.int64)
        sub_base = (
            kv_sub_ptr
            + phys_blk * stride_cb
            + sub_in_blk * stride_cs
            + pid_kv * stride_ch
        )
        return pos, valid, sub_off0, sub_base

    @triton.jit
    def _manifold_paged_decode_splitk_kernel(
        q_rot_ptr,
        kv_sub_ptr,
        block_table_ptr,
        seq_lens_ptr,
        cb_ptr,
        sink_k_ptr,
        sink_v_ptr,
        blk_to_sink_ptr,
        kv_bf16_ptr,
        tail_blk_table_ptr,
        mid_o_ptr,
        mid_lse_ptr,
        scale,
        stride_qb,
        stride_qq,
        stride_qh,
        stride_cb,
        stride_cs,
        stride_ch,
        stride_btb,
        stride_sks,
        stride_skt,
        stride_skh,
        stride_ts,
        stride_tt,
        stride_th,
        stride_mob,
        stride_moq,
        stride_moh,
        stride_mos,
        stride_lb,
        stride_lq,
        stride_lh,
        K_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        KMU_OFF: tl.constexpr,
        VMU_OFF: tl.constexpr,
        NUM_KV_GROUPS: tl.constexpr,
        Q_LEN: tl.constexpr,
        NUM_M_TILES: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
        TILE_T: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
        HAS_EXACT_TAIL: tl.constexpr,
        TOKS_PER_BLK: tl.constexpr,
        STRIDE_TBT: tl.constexpr,
        HK_CONST: tl.constexpr,
        MAX_TBT_IDX: tl.constexpr,
    ):
        """Unified 2/4/5-bit zero-shuffle planar split-K FlashDecoding + Verify."""
        pid_bm = tl.program_id(0)
        pid_b = pid_bm // NUM_M_TILES
        pid_m = pid_bm - pid_b * NUM_M_TILES
        pid_kv = tl.program_id(1)
        pid_s = tl.program_id(2)

        M_ACT: tl.constexpr = Q_LEN * NUM_KV_GROUPS
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_valid = offs_m < M_ACT
        q_step = tl.minimum(offs_m // NUM_KV_GROUPS, Q_LEN - 1)
        offs_g = tl.minimum(
            offs_m - (offs_m // NUM_KV_GROUPS) * NUM_KV_GROUPS, NUM_KV_GROUPS - 1
        )
        q_heads = pid_kv * NUM_KV_GROUPS + offs_g

        seq_len = tl.load(seq_lens_ptr + pid_b)
        past_len = seq_len - Q_LEN
        start_all = (
            tl.maximum(0, past_len - SLIDING_WINDOW + 1) if SLIDING_WINDOW > 0 else 0
        )
        eff_len = tl.maximum(0, seq_len - start_all)

        use_tail = False
        tail_start = seq_len
        tail_rem = 0
        quant_end = seq_len
        if HAS_EXACT_TAIL and (SUB_BLK == 64):  # noqa: SIM102
            if eff_len > 0:
                cur_sub = (seq_len - 1) // 64
                t_rem = seq_len - cur_sub * 64
                if (t_rem < 64) and (
                    tl.load(tail_blk_table_ptr + pid_b * STRIDE_TBT) > 0
                ):
                    use_tail, tail_start, tail_rem, quant_end = (
                        True,
                        cur_sub * 64,
                        t_rem,
                        cur_sub * 64,
                    )

        t_start_all = start_all // TILE_T
        t_end_all = (quant_end + TILE_T - 1) // TILE_T
        n_tiles = tl.maximum(0, t_end_all - t_start_all)
        tiles_per_split = (n_tiles + NUM_SPLITS - 1) // NUM_SPLITS
        tile_lo = t_start_all + pid_s * tiles_per_split
        tile_hi = tl.minimum(t_end_all, tile_lo + tiles_per_split)
        if eff_len <= 0:
            tile_hi = tile_lo

        offs_t = tl.arange(0, TILE_T)
        q_base = (
            q_rot_ptr
            + pid_b * stride_qb
            + q_step[:, None] * stride_qq
            + q_heads[:, None] * stride_qh
        )
        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)

        has_seq_sink = False
        sink_slot = -1
        if HAS_EXACT_SINKS:  # noqa: SIM102
            if eff_len > 0:
                blk0 = tl.load(block_table_ptr + pid_b * stride_btb).to(tl.int64)
                sink_slot = tl.load(blk_to_sink_ptr + blk0)
                has_seq_sink = (sink_slot >= 0) and (start_all < 4)

        mo_base = (
            mid_o_ptr
            + pid_b * stride_mob
            + q_step[:, None] * stride_moq
            + q_heads[:, None] * stride_moh
            + pid_s * stride_mos
        )

        if BITS == 2:
            PACK_D: tl.constexpr = HEAD_DIM // 4
            op = tl.arange(0, PACK_D)
            c0, c1, c2, c3 = (
                tl.load(cb_ptr + 0),
                tl.load(cb_ptr + 1),
                tl.load(cb_ptr + 2),
                tl.load(cb_ptr + 3),
            )
            q0 = tl.load(
                q_base + op[None, :] * 4 + 0, mask=m_valid[:, None], other=0.0
            ).to(tl.float16)
            q1 = tl.load(
                q_base + op[None, :] * 4 + 1, mask=m_valid[:, None], other=0.0
            ).to(tl.float16)
            q2 = tl.load(
                q_base + op[None, :] * 4 + 2, mask=m_valid[:, None], other=0.0
            ).to(tl.float16)
            q3 = tl.load(
                q_base + op[None, :] * 4 + 3, mask=m_valid[:, None], other=0.0
            ).to(tl.float16)
            qf0, qf1, qf2, qf3 = (
                q0.to(tl.float32),
                q1.to(tl.float32),
                q2.to(tl.float32),
                q3.to(tl.float32),
            )
            acc0 = tl.zeros((BLOCK_M, PACK_D), dtype=tl.float32)
            acc1 = tl.zeros((BLOCK_M, PACK_D), dtype=tl.float32)
            acc2 = tl.zeros((BLOCK_M, PACK_D), dtype=tl.float32)
            acc3 = tl.zeros((BLOCK_M, PACK_D), dtype=tl.float32)

            if HAS_EXACT_SINKS and pid_s == 0:  # noqa: SIM102
                if has_seq_sink:
                    for st in tl.static_range(4):
                        if (st >= start_all) and (st < seq_len):
                            so = (
                                sink_slot * stride_sks
                                + st * stride_skt
                                + pid_kv * stride_skh
                            )
                            skp, svp = sink_k_ptr + so, sink_v_ptr + so
                            dot_s = scale * tl.sum(
                                qf0 * tl.load(skp + op * 4 + 0).to(tl.float32)[None, :]
                                + qf1
                                * tl.load(skp + op * 4 + 1).to(tl.float32)[None, :]
                                + qf2
                                * tl.load(skp + op * 4 + 2).to(tl.float32)[None, :]
                                + qf3
                                * tl.load(skp + op * 4 + 3).to(tl.float32)[None, :],
                                axis=1,
                            )
                            alpha, ps, m_i, l_i = _sink_softmax(
                                dot_s,
                                st,
                                past_len,
                                q_step,
                                m_i,
                                l_i,
                                Q_LEN,
                                SLIDING_WINDOW,
                            )
                            acc0 = (
                                acc0 * alpha[:, None]
                                + ps[:, None]
                                * tl.load(svp + op * 4 + 0).to(tl.float32)[None, :]
                            )
                            acc1 = (
                                acc1 * alpha[:, None]
                                + ps[:, None]
                                * tl.load(svp + op * 4 + 1).to(tl.float32)[None, :]
                            )
                            acc2 = (
                                acc2 * alpha[:, None]
                                + ps[:, None]
                                * tl.load(svp + op * 4 + 2).to(tl.float32)[None, :]
                            )
                            acc3 = (
                                acc3 * alpha[:, None]
                                + ps[:, None]
                                * tl.load(svp + op * 4 + 3).to(tl.float32)[None, :]
                            )

            if HAS_EXACT_TAIL and (SUB_BLK == 64) and pid_s == 0:  # noqa: SIM102
                if use_tail:
                    for tail_off in tl.static_range(0, 64, TILE_T):
                        if tail_off < tail_rem:
                            pos_t, valid_t, tk_b = _tail_addrs(
                                tail_off,
                                offs_t,
                                tail_start,
                                tail_rem,
                                start_all,
                                seq_len,
                                has_seq_sink,
                                tail_blk_table_ptr,
                                kv_bf16_ptr,
                                pid_b,
                                pid_kv,
                                stride_ts,
                                stride_tt,
                                stride_th,
                                HAS_EXACT_SINKS,
                                TOKS_PER_BLK,
                                STRIDE_TBT,
                                MAX_TBT_IDX,
                            )
                            dt = tl.dot(
                                q0,
                                tl.trans(
                                    tl.load(
                                        tk_b + op[None, :] * 4 + 0,
                                        mask=valid_t[:, None],
                                        other=0.0,
                                    ).to(tl.float16)
                                ),
                            )
                            dt = tl.dot(
                                q1,
                                tl.trans(
                                    tl.load(
                                        tk_b + op[None, :] * 4 + 1,
                                        mask=valid_t[:, None],
                                        other=0.0,
                                    ).to(tl.float16)
                                ),
                                dt,
                            )
                            dt = tl.dot(
                                q2,
                                tl.trans(
                                    tl.load(
                                        tk_b + op[None, :] * 4 + 2,
                                        mask=valid_t[:, None],
                                        other=0.0,
                                    ).to(tl.float16)
                                ),
                                dt,
                            )
                            dt = tl.dot(
                                q3,
                                tl.trans(
                                    tl.load(
                                        tk_b + op[None, :] * 4 + 3,
                                        mask=valid_t[:, None],
                                        other=0.0,
                                    ).to(tl.float16)
                                ),
                                dt,
                            )
                            pt, alpha, m_i, l_i = _online_softmax_step(
                                scale * dt,
                                valid_t,
                                pos_t,
                                past_len,
                                q_step,
                                m_i,
                                l_i,
                                Q_LEN,
                                SLIDING_WINDOW,
                            )
                            pt16, tv_b = pt.to(tl.float16), tk_b + HK_CONST * HEAD_DIM
                            acc0 = tl.dot(
                                pt16,
                                tl.load(
                                    tv_b + op[None, :] * 4 + 0,
                                    mask=valid_t[:, None],
                                    other=0.0,
                                ).to(tl.float16),
                                acc0 * alpha[:, None],
                            )
                            acc1 = tl.dot(
                                pt16,
                                tl.load(
                                    tv_b + op[None, :] * 4 + 1,
                                    mask=valid_t[:, None],
                                    other=0.0,
                                ).to(tl.float16),
                                acc1 * alpha[:, None],
                            )
                            acc2 = tl.dot(
                                pt16,
                                tl.load(
                                    tv_b + op[None, :] * 4 + 2,
                                    mask=valid_t[:, None],
                                    other=0.0,
                                ).to(tl.float16),
                                acc2 * alpha[:, None],
                            )
                            acc3 = tl.dot(
                                pt16,
                                tl.load(
                                    tv_b + op[None, :] * 4 + 3,
                                    mask=valid_t[:, None],
                                    other=0.0,
                                ).to(tl.float16),
                                acc3 * alpha[:, None],
                            )

            for tile_idx in range(tile_lo, tile_hi):
                pos, valid, sub_off0, sub_base = _quant_tile_meta(
                    tile_idx,
                    offs_t,
                    start_all,
                    quant_end,
                    has_seq_sink,
                    block_table_ptr,
                    kv_sub_ptr,
                    pid_b,
                    pid_kv,
                    stride_btb,
                    stride_cb,
                    stride_cs,
                    stride_ch,
                    TILE_T,
                    BLOCK_SIZE,
                    SUB_BLK,
                    HAS_EXACT_SINKS,
                )
                kmu_p = (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16))
                q_dot_kmu = tl.sum(
                    qf0 * tl.load(kmu_p + op * 4 + 0).to(tl.float32)[None, :]
                    + qf1 * tl.load(kmu_p + op * 4 + 1).to(tl.float32)[None, :]
                    + qf2 * tl.load(kmu_p + op * 4 + 2).to(tl.float32)[None, :]
                    + qf3 * tl.load(kmu_p + op * 4 + 3).to(tl.float32)[None, :],
                    axis=1,
                )
                k_sc, g_k = _decode_sc_gate_i16(
                    tl.load(
                        (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16))
                        + sub_off0
                        + offs_t,
                        mask=valid,
                        other=0,
                    )
                )
                kv0, kv1, kv2, kv3 = _unpack_4way_2b(
                    sub_base,
                    K_OFF,
                    sub_off0,
                    offs_t,
                    op,
                    valid,
                    c0,
                    c1,
                    c2,
                    c3,
                    HEAD_DIM,
                )
                dz = tl.dot(
                    q3,
                    tl.trans(kv3),
                    tl.dot(
                        q2,
                        tl.trans(kv2),
                        tl.dot(q1, tl.trans(kv1), tl.dot(q0, tl.trans(kv0))),
                    ),
                )
                p, alpha, m_i, l_i = _online_softmax_step(
                    scale * (dz * k_sc[None, :] + q_dot_kmu[:, None] * g_k[None, :]),
                    valid,
                    pos,
                    past_len,
                    q_step,
                    m_i,
                    l_i,
                    Q_LEN,
                    SLIDING_WINDOW,
                )
                v_sc, g_v = _decode_sc_gate_i16(
                    tl.load(
                        (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16))
                        + sub_off0
                        + offs_t,
                        mask=valid,
                        other=0,
                    )
                )
                vv0, vv1, vv2, vv3 = _unpack_4way_2b(
                    sub_base,
                    V_OFF,
                    sub_off0,
                    offs_t,
                    op,
                    valid,
                    c0,
                    c1,
                    c2,
                    c3,
                    HEAD_DIM,
                )
                pv, pgs = (
                    (p * v_sc[None, :]).to(tl.float16),
                    tl.sum(p * g_v[None, :], axis=1)[:, None],
                )
                vmu_p = (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16))
                acc0 = (
                    tl.dot(pv, vv0, acc0 * alpha[:, None])
                    + pgs * tl.load(vmu_p + op * 4 + 0).to(tl.float32)[None, :]
                )
                acc1 = (
                    tl.dot(pv, vv1, acc1 * alpha[:, None])
                    + pgs * tl.load(vmu_p + op * 4 + 1).to(tl.float32)[None, :]
                )
                acc2 = (
                    tl.dot(pv, vv2, acc2 * alpha[:, None])
                    + pgs * tl.load(vmu_p + op * 4 + 2).to(tl.float32)[None, :]
                )
                acc3 = (
                    tl.dot(pv, vv3, acc3 * alpha[:, None])
                    + pgs * tl.load(vmu_p + op * 4 + 3).to(tl.float32)[None, :]
                )

            inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
            tl.store(mo_base + op[None, :] * 4 + 0, acc0 * inv_l, mask=m_valid[:, None])
            tl.store(mo_base + op[None, :] * 4 + 1, acc1 * inv_l, mask=m_valid[:, None])
            tl.store(mo_base + op[None, :] * 4 + 2, acc2 * inv_l, mask=m_valid[:, None])
            tl.store(mo_base + op[None, :] * 4 + 3, acc3 * inv_l, mask=m_valid[:, None])
        else:
            HALF_D: tl.constexpr = HEAD_DIM // 2
            op = tl.arange(0, HALF_D)
            q0 = tl.load(
                q_base + op[None, :] * 2 + 0, mask=m_valid[:, None], other=0.0
            ).to(tl.float16)
            q1 = tl.load(
                q_base + op[None, :] * 2 + 1, mask=m_valid[:, None], other=0.0
            ).to(tl.float16)
            qf0, qf1 = q0.to(tl.float32), q1.to(tl.float32)
            acc0 = tl.zeros((BLOCK_M, HALF_D), dtype=tl.float32)
            acc1 = tl.zeros((BLOCK_M, HALF_D), dtype=tl.float32)

            if HAS_EXACT_SINKS and pid_s == 0:  # noqa: SIM102
                if has_seq_sink:
                    for st in tl.static_range(4):
                        if (st >= start_all) and (st < seq_len):
                            so = (
                                sink_slot * stride_sks
                                + st * stride_skt
                                + pid_kv * stride_skh
                            )
                            skp, svp = sink_k_ptr + so, sink_v_ptr + so
                            dot_s = scale * tl.sum(
                                qf0 * tl.load(skp + op * 2 + 0).to(tl.float32)[None, :]
                                + qf1
                                * tl.load(skp + op * 2 + 1).to(tl.float32)[None, :],
                                axis=1,
                            )
                            alpha, ps, m_i, l_i = _sink_softmax(
                                dot_s,
                                st,
                                past_len,
                                q_step,
                                m_i,
                                l_i,
                                Q_LEN,
                                SLIDING_WINDOW,
                            )
                            acc0 = (
                                acc0 * alpha[:, None]
                                + ps[:, None]
                                * tl.load(svp + op * 2 + 0).to(tl.float32)[None, :]
                            )
                            acc1 = (
                                acc1 * alpha[:, None]
                                + ps[:, None]
                                * tl.load(svp + op * 2 + 1).to(tl.float32)[None, :]
                            )

            if HAS_EXACT_TAIL and (SUB_BLK == 64) and pid_s == 0:  # noqa: SIM102
                if use_tail:
                    for tail_off in tl.static_range(0, 64, TILE_T):
                        if tail_off < tail_rem:
                            pos_t, valid_t, tk_b = _tail_addrs(
                                tail_off,
                                offs_t,
                                tail_start,
                                tail_rem,
                                start_all,
                                seq_len,
                                has_seq_sink,
                                tail_blk_table_ptr,
                                kv_bf16_ptr,
                                pid_b,
                                pid_kv,
                                stride_ts,
                                stride_tt,
                                stride_th,
                                HAS_EXACT_SINKS,
                                TOKS_PER_BLK,
                                STRIDE_TBT,
                                MAX_TBT_IDX,
                            )
                            dt = tl.dot(
                                q0,
                                tl.trans(
                                    tl.load(
                                        tk_b + op[None, :] * 2 + 0,
                                        mask=valid_t[:, None],
                                        other=0.0,
                                    ).to(tl.float16)
                                ),
                            )
                            dt = tl.dot(
                                q1,
                                tl.trans(
                                    tl.load(
                                        tk_b + op[None, :] * 2 + 1,
                                        mask=valid_t[:, None],
                                        other=0.0,
                                    ).to(tl.float16)
                                ),
                                dt,
                            )
                            pt, alpha, m_i, l_i = _online_softmax_step(
                                scale * dt,
                                valid_t,
                                pos_t,
                                past_len,
                                q_step,
                                m_i,
                                l_i,
                                Q_LEN,
                                SLIDING_WINDOW,
                            )
                            pt16, tv_b = pt.to(tl.float16), tk_b + HK_CONST * HEAD_DIM
                            acc0 = tl.dot(
                                pt16,
                                tl.load(
                                    tv_b + op[None, :] * 2 + 0,
                                    mask=valid_t[:, None],
                                    other=0.0,
                                ).to(tl.float16),
                                acc0 * alpha[:, None],
                            )
                            acc1 = tl.dot(
                                pt16,
                                tl.load(
                                    tv_b + op[None, :] * 2 + 1,
                                    mask=valid_t[:, None],
                                    other=0.0,
                                ).to(tl.float16),
                                acc1 * alpha[:, None],
                            )

            for tile_idx in range(tile_lo, tile_hi):
                pos, valid, sub_off0, sub_base = _quant_tile_meta(
                    tile_idx,
                    offs_t,
                    start_all,
                    quant_end,
                    has_seq_sink,
                    block_table_ptr,
                    kv_sub_ptr,
                    pid_b,
                    pid_kv,
                    stride_btb,
                    stride_cb,
                    stride_cs,
                    stride_ch,
                    TILE_T,
                    BLOCK_SIZE,
                    SUB_BLK,
                    HAS_EXACT_SINKS,
                )
                kmu_p = (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16))
                q_dot_kmu = tl.sum(
                    qf0 * tl.load(kmu_p + op * 2 + 0).to(tl.float32)[None, :]
                    + qf1 * tl.load(kmu_p + op * 2 + 1).to(tl.float32)[None, :],
                    axis=1,
                )
                k_sc, g_k = _decode_sc_gate_i16(
                    tl.load(
                        (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16))
                        + sub_off0
                        + offs_t,
                        mask=valid,
                        other=0,
                    )
                )
                kv0, kv1 = _unpack_2way(
                    sub_base, K_OFF, sub_off0, offs_t, op, valid, cb_ptr, HEAD_DIM, BITS
                )
                dz = tl.dot(q1, tl.trans(kv1), tl.dot(q0, tl.trans(kv0)))
                p, alpha, m_i, l_i = _online_softmax_step(
                    scale * (dz * k_sc[None, :] + q_dot_kmu[:, None] * g_k[None, :]),
                    valid,
                    pos,
                    past_len,
                    q_step,
                    m_i,
                    l_i,
                    Q_LEN,
                    SLIDING_WINDOW,
                )
                v_sc, g_v = _decode_sc_gate_i16(
                    tl.load(
                        (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16))
                        + sub_off0
                        + offs_t,
                        mask=valid,
                        other=0,
                    )
                )
                vv0, vv1 = _unpack_2way(
                    sub_base, V_OFF, sub_off0, offs_t, op, valid, cb_ptr, HEAD_DIM, BITS
                )
                pv, pgs = (
                    (p * v_sc[None, :]).to(tl.float16),
                    tl.sum(p * g_v[None, :], axis=1)[:, None],
                )
                vmu_p = (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16))
                acc0 = (
                    tl.dot(pv, vv0, acc0 * alpha[:, None])
                    + pgs * tl.load(vmu_p + op * 2 + 0).to(tl.float32)[None, :]
                )
                acc1 = (
                    tl.dot(pv, vv1, acc1 * alpha[:, None])
                    + pgs * tl.load(vmu_p + op * 2 + 1).to(tl.float32)[None, :]
                )

            inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
            tl.store(mo_base + op[None, :] * 2 + 0, acc0 * inv_l, mask=m_valid[:, None])
            tl.store(mo_base + op[None, :] * 2 + 1, acc1 * inv_l, mask=m_valid[:, None])

        tl.store(
            mid_lse_ptr
            + pid_b * stride_lb
            + q_step * stride_lq
            + q_heads * stride_lh
            + pid_s,
            tl.where(l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1e-30)), -float("inf")),
            mask=m_valid,
        )


def _launch_splitk(
    q_rot: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    R_v: torch.Tensor,
    preset: ManifoldPreset,
    scale: float,
    sw: int,
    sinks: torch.Tensor | None,
    num_splits: int | None,
    max_seq_len: int | None,
    out_dtype: torch.dtype,
    exact_sink_k: torch.Tensor | None = None,
    exact_sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    tail_blk_table: torch.Tensor | None = None,
) -> torch.Tensor:
    B, q_len, Hq, D = q_rot.shape
    _, block_size, Hk, ss = kv_cache.shape
    num_kv_groups = Hq // Hk
    is_xpu = getattr(q_rot, "is_xpu", False)

    sub_blk = dc_subblock_size(block_size)
    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
    layout = subblock_layout(D, preset, sub_blk=sub_blk)
    bt = block_table.to(torch.int32).contiguous()
    sl = seq_lens.to(torch.int32).contiguous()

    tile_t = min(sub_blk, 32) if D >= 256 or is_xpu else min(sub_blk, 64)
    if num_splits is not None:
        ns = num_splits
    elif max_seq_len is not None:
        ns = _choose_num_splits(B, Hk, max_seq_len, tile_t, is_xpu=is_xpu)
    else:
        ns = 32 if is_xpu else 16

    block_m = 16
    num_m_tiles = (q_len * num_kv_groups + block_m - 1) // block_m
    mid_o = torch.empty((B, q_len, Hq, ns, D), device=q_rot.device, dtype=torch.float32)
    mid_lse = torch.empty((B, q_len, Hq, ns), device=q_rot.device, dtype=torch.float32)
    cb = _get_cb_fp16(preset.k_bits, q_rot.device)

    has_exact_sinks = (
        exact_sink_k is not None
        and exact_sink_v is not None
        and blk_to_sink is not None
        and sinks is None
    )
    sk_ptr = exact_sink_k if has_exact_sinks and exact_sink_k is not None else q_rot
    sv_ptr = exact_sink_v if has_exact_sinks and exact_sink_v is not None else q_rot
    b2s_ptr = blk_to_sink if has_exact_sinks and blk_to_sink is not None else sl

    k_tail, toks_per_blk = (
        compute_bp_tail_layout(block_size, ss, D)
        if (tail_blk_table is not None and sub_blk == 64)
        else (0, 1)
    )
    has_exact_tail = k_tail > 0 and toks_per_blk > 0 and tail_blk_table is not None
    if has_exact_tail and tail_blk_table is not None:
        kv_bf16 = kv_cache.view(torch.bfloat16)
        tbt = tail_blk_table.to(torch.int32).contiguous()
        t_stride_s, t_stride_t, t_stride_h = (block_size * Hk * ss) // 2, 2 * Hk * D, D
        stride_tbt, max_tbt_idx = tbt.stride(0), max(0, k_tail - 1)
    else:
        kv_bf16, tbt = q_rot, sl
        t_stride_s = t_stride_t = t_stride_h = 0
        stride_tbt, max_tbt_idx = 8, 7

    _manifold_paged_decode_splitk_kernel[(B * num_m_tiles, Hk, ns)](
        q_rot,
        kv_sub4d,
        bt,
        sl,
        cb,
        sk_ptr,
        sv_ptr,
        b2s_ptr,
        kv_bf16,
        tbt,
        mid_o,
        mid_lse,
        scale,
        q_rot.stride(0),
        q_rot.stride(1),
        q_rot.stride(2),
        kv_sub4d.stride(0),
        kv_sub4d.stride(1),
        kv_sub4d.stride(2),
        bt.stride(0),
        sk_ptr.stride(0) if has_exact_sinks else 0,
        sk_ptr.stride(1) if has_exact_sinks else 0,
        sk_ptr.stride(2) if has_exact_sinks else 0,
        t_stride_s,
        t_stride_t,
        t_stride_h,
        mid_o.stride(0),
        mid_o.stride(1),
        mid_o.stride(2),
        mid_o.stride(3),
        mid_lse.stride(0),
        mid_lse.stride(1),
        mid_lse.stride(2),
        K_OFF=layout["k_codes"][0],
        V_OFF=layout["v_codes"][0],
        KSC_OFF=layout["k_sc"][0],
        VSC_OFF=layout["v_sc"][0],
        KMU_OFF=layout["k_mu"][0],
        VMU_OFF=layout["v_mu"][0],
        NUM_KV_GROUPS=num_kv_groups,
        Q_LEN=q_len,
        NUM_M_TILES=num_m_tiles,
        BLOCK_M=block_m,
        BLOCK_SIZE=block_size,
        SUB_BLK=sub_blk,
        HEAD_DIM=D,
        BITS=preset.k_bits,
        NUM_SPLITS=ns,
        SLIDING_WINDOW=sw,
        TILE_T=tile_t,
        HAS_EXACT_SINKS=has_exact_sinks,
        HAS_EXACT_TAIL=has_exact_tail,
        TOKS_PER_BLK=toks_per_blk,
        STRIDE_TBT=stride_tbt,
        HK_CONST=Hk,
        MAX_TBT_IDX=max_tbt_idx,
        num_warps=4,
    )

    if (ns & (ns - 1)) == 0 and ns <= 64:
        out_rot = torch.empty(
            (B, q_len, Hq, D), device=q_rot.device, dtype=torch.float32
        )
        mo_flat = mid_o.view(B * q_len, Hq, ns, D)
        ml_flat = mid_lse.view(B * q_len, Hq, ns)
        or_flat = out_rot.view(B * q_len, Hq, D)
        has_s = sinks is not None
        s_ptr = (
            sinks.to(device=q_rot.device, dtype=torch.float32).contiguous()
            if sinks is not None
            else ml_flat
        )
        _manifold_splitk_combine_kernel[(B * q_len, Hq)](
            mo_flat,
            ml_flat,
            s_ptr,
            or_flat,
            mo_flat.stride(0),
            mo_flat.stride(1),
            mo_flat.stride(2),
            ml_flat.stride(0),
            ml_flat.stride(1),
            or_flat.stride(0),
            or_flat.stride(1),
            NUM_SPLITS=ns,
            HEAD_DIM=D,
            HAS_SINKS=has_s,
            num_warps=4,
        )
    else:
        if sinks is not None:
            sink_lse = (
                sinks.to(device=q_rot.device, dtype=torch.float32)
                .view(1, 1, Hq, 1)
                .expand(B, q_len, Hq, 1)
            )
            probs = torch.softmax(torch.cat([mid_lse, sink_lse], dim=-1), dim=-1)[
                ..., :ns
            ]
        else:
            probs = torch.softmax(mid_lse, dim=-1)
        out_rot = torch.sum(
            mid_o * torch.nan_to_num(probs, nan=0.0).unsqueeze(-1), dim=3
        )
    return torch.matmul(out_rot, R_v.T).to(out_dtype)


def manifold_paged_verify_attention(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    kv_len: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    scale: float,
    sliding_window: int | None = None,
    sinks: torch.Tensor | None = None,
    seq_len_tensor: torch.Tensor | None = None,
    R_q_mat: torch.Tensor | None = None,
    exact_sink_k: torch.Tensor | None = None,
    exact_sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-pass Xe2/CUDA Split-K verify attention for 1 <= q_len <= 16."""
    sw = (
        int(sliding_window)
        if (sliding_window is not None and sliding_window > 0)
        else 0
    )
    R_v = R_mat.to(device=query.device, dtype=torch.float32)
    R_q = (
        R_q_mat.to(device=query.device, dtype=torch.float32)
        if R_q_mat is not None
        else R_v
    )
    q_rot = torch.matmul(query.float(), R_q).unsqueeze(0).contiguous()
    sl = (
        seq_len_tensor
        if seq_len_tensor is not None
        else torch.tensor([kv_len], device=query.device, dtype=torch.int32)
    )
    return _launch_splitk(
        q_rot=q_rot,
        kv_cache=kv_cache,
        block_table=block_table_row.unsqueeze(0),
        seq_lens=sl,
        R_v=R_v,
        preset=preset,
        scale=scale,
        sw=sw,
        sinks=sinks,
        num_splits=None,
        max_seq_len=kv_len,
        out_dtype=query.dtype,
        exact_sink_k=exact_sink_k,
        exact_sink_v=exact_sink_v,
        blk_to_sink=blk_to_sink,
    ).squeeze(0)


def manifold_paged_decode_attention(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    scale: float,
    sliding_window: int | None = None,
    sinks: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
    max_seq_len: int | None = None,
    R_q_mat: torch.Tensor | None = None,
    exact_sink_k: torch.Tensor | None = None,
    exact_sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    tail_blk_table: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused planar head-major split-K FlashDecoding for ManifoldKV-v2."""
    B, Hq, D = query.shape
    _, block_size, Hk, ss = kv_cache.shape
    num_kv_groups = Hq // Hk
    sw = (
        int(sliding_window)
        if (sliding_window is not None and sliding_window > 0)
        else 0
    )

    on_gpu = query.is_cuda or getattr(query, "is_xpu", False)
    R_v = R_mat.to(device=query.device, dtype=torch.float32)
    R_q = (
        R_q_mat.to(device=query.device, dtype=torch.float32)
        if R_q_mat is not None
        else R_v
    )
    if (
        HAVE_TRITON
        and on_gpu
        and (D & (D - 1)) == 0
        and preset.k_bits == preset.v_bits
        and (block_size % 16 == 0)
        and D >= 64
    ):
        q_rot = torch.matmul(query.float(), R_q).unsqueeze(1).contiguous()
        res = _launch_splitk(
            q_rot=q_rot,
            kv_cache=kv_cache,
            block_table=block_table,
            seq_lens=seq_lens,
            R_v=R_v,
            preset=preset,
            scale=scale,
            sw=sw,
            sinks=sinks,
            num_splits=num_splits,
            max_seq_len=max_seq_len,
            out_dtype=query.dtype,
            exact_sink_k=exact_sink_k,
            exact_sink_v=exact_sink_v,
            blk_to_sink=blk_to_sink,
            tail_blk_table=tail_blk_table,
        ).squeeze(1)
    else:
        ks, vs = manifold_dequant_kv(
            kv_cache,
            block_table,
            seq_lens,
            D,
            R_v,
            preset,
            out_dtype=torch.float32,
            sink_k=exact_sink_k,
            sink_v=exact_sink_v,
            blk_to_sink=blk_to_sink,
            rotated_space=True,
        )
        k_tail, toks_per_blk = (
            compute_bp_tail_layout(block_size, ss, D)
            if (tail_blk_table is not None and dc_subblock_size(block_size) == 64)
            else (0, 0)
        )
        res = torch.zeros((B, Hq, D), device=query.device, dtype=query.dtype)
        for b in range(B):
            kb, vb = ks[b], vs[b]
            L = kb.shape[0]
            if L == 0:
                continue
            if (
                tail_blk_table is not None
                and k_tail > 0
                and toks_per_blk > 0
                and (L & 63) != 0
                and int(tail_blk_table[b, 0].item()) > 0
            ):
                cur_sub = (L - 1) // 64
                t_start = cur_sub * 64
                t_rem = L - t_start
                c0 = (
                    4
                    if (cur_sub == 0 and exact_sink_k is not None and sinks is None)
                    else 0
                )
                if t_rem > c0:
                    kt_tmp = torch.empty(
                        (t_rem - c0, Hk, D), device=query.device, dtype=torch.bfloat16
                    )
                    vt_tmp = torch.empty_like(kt_tmp)
                    if bp_tail_read_slice(
                        kv_cache,
                        tail_blk_table[b],
                        c0,
                        t_rem,
                        kt_tmp,
                        vt_tmp,
                        toks_per_blk,
                    ):
                        kb, vb = kb.clone(), vb.clone()
                        kb[t_start + c0 : L] = kt_tmp.float()
                        vb[t_start + c0 : L] = vt_tmp.float()
            if sw > 0 and sw < L:
                kb, vb = kb[-sw:], vb[-sw:]
            kh = kb.transpose(0, 1).repeat_interleave(num_kv_groups, dim=0)
            vh = vb.transpose(0, 1).repeat_interleave(num_kv_groups, dim=0)
            qb = torch.matmul(query[b].float(), R_q).unsqueeze(1)
            logits = torch.bmm(qb, kh.transpose(1, 2)).squeeze(1) * scale
            if sinks is not None:
                sink_col = sinks.to(device=query.device, dtype=torch.float32).view(
                    Hq, 1
                )
                probs = F.softmax(torch.cat([logits, sink_col], dim=-1), dim=-1)[:, :-1]
            else:
                probs = F.softmax(logits, dim=-1)
            ob_rot = torch.bmm(probs.unsqueeze(1), vh).squeeze(1)
            res[b] = torch.matmul(ob_rot, R_v.T.contiguous()).to(query.dtype)

    if out is not None:
        out.copy_(res)
        return out
    return res
