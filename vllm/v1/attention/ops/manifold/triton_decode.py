# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified ManifoldKV-v2 planar head-major split-K FlashDecoding & Speculative-Verify
Triton kernels.

Implements the complete ManifoldKV-v2 wire format natively on CUDA and Intel XPU:
  - Planar head-major coalesced sub-blocks `(num_blocks * n_sub, Hk, sub_bytes)`
  - Per-sub-block FP16 rotated DC means `(k_mu, v_mu)` loaded ONCE per tile:
      logits = scale * (dot_z * k_sc + g_k * <q_rot, k_mu>)
      acc   += sum_t(p_t * g_v,t) * v_mu
  - 0-byte sign-bit per-token DC gate `g_t` unpacked from bit 15 of `int16`-bitcast
  FP16 scale
  - 0-byte post-RoPE Cauchy-Schwarz preconditioning fused into `q_rot = query @ R_q`
  - Exact BF16 attention-sink preservation for positions 0..3 in split 0 (when no
  learned sink logit)
  - Unified decode (`Q_LEN = 1`) & speculative verify (`Q_LEN = 2..16`, MTP / DSpark
  / DFlash)
  - 2-bit (register LUT), 4-bit (nibble), and 4+1 bit-sliced 5-bit (16-entry positive
  LUT + sign flip)
"""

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
from vllm.v1.attention.ops.manifold.tail_ring import compute_bp_tail_layout
from vllm.v1.attention.ops.manifold.triton_store import (
    _decode_sc_gate_i16,
    as_planar_subblocks,
    manifold_dequant_kv,
)

logger = init_logger(__name__)

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except Exception:
    HAVE_TRITON = False


_CB_FP16_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def _get_cb_fp16(bits: int, device: torch.device) -> torch.Tensor:
    """Cached L1-resident FP16 Lloyd-Max lookup table (4/16/32 entries -> half a cache
    line)."""
    key = (bits, str(device))
    t = _CB_FP16_CACHE.get(key)
    if t is None:
        if bits == 2:
            cb, _ = get_lloyd_max_codebook(2, device)
            t = cb.to(torch.float16).contiguous()
        elif bits == 4:
            cb, _ = get_lloyd_max_codebook(4, device)
            t = cb.to(torch.float16).contiguous()
        elif bits == 5:
            cb_pos, _ = get_lloyd_max_5b_pos(device)
            # 32-entry signed LUT indexed by ((sign_bit << 4) | mag4) -> 0 tl.where ops!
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
        mid_o_ptr,  # (B, Q_LEN, Hq, NUM_SPLITS, D) fp32
        mid_lse_ptr,  # (B, Q_LEN, Hq, NUM_SPLITS) fp32
        sinks_ptr,  # (Hq,) fp32 (unused if HAS_SINKS=False)
        out_rot_ptr,  # (B, Q_LEN, Hq, D) fp32
        stride_mob,
        stride_moq,
        stride_moh,
        stride_mos,
        stride_lb,
        stride_lq,
        stride_lh,
        stride_ob,
        stride_oq,
        stride_oh,
        NUM_SPLITS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HAS_SINKS: tl.constexpr,
    ):
        """Fused single-launch Split-K LSE softmax + weighted value combine."""
        pid_bq = tl.program_id(0)
        pid_h = tl.program_id(1)
        # Reconstruct (b, q) from flat pid_bq using strides (out_rot is contiguous
        # (B*Q_LEN, Hq, D))
        # Passed with stride_moq = stride of dim 1 in (B*Q_LEN, Hq, S, D) view
        offs_s = tl.arange(0, NUM_SPLITS)
        offs_d = tl.arange(0, HEAD_DIM)
        lse_base = mid_lse_ptr + pid_bq * stride_lq + pid_h * stride_lh
        lse = tl.load(lse_base + offs_s)
        max_lse = tl.max(lse, axis=0)
        if HAS_SINKS:
            sink_v = tl.load(sinks_ptr + pid_h).to(tl.float32)
            max_lse = tl.maximum(max_lse, sink_v)
        valid_any = max_lse > -1e30
        ex = tl.where(valid_any, tl.exp(lse - max_lse), 0.0)
        denom = tl.sum(ex, axis=0)
        if HAS_SINKS:
            denom = denom + tl.where(valid_any, tl.exp(sink_v - max_lse), 0.0)
        inv_denom = tl.where(denom > 0.0, 1.0 / tl.maximum(denom, 1e-30), 0.0)
        w = ex * inv_denom  # (NUM_SPLITS,)

        mo_base = mid_o_ptr + pid_bq * stride_moq + pid_h * stride_moh
        acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        for s in tl.static_range(NUM_SPLITS):
            ws = tl.sum(tl.where(offs_s == s, w, 0.0), axis=0)
            vs = tl.load(mo_base + s * stride_mos + offs_d)
            acc += ws * vs
        tl.store(out_rot_ptr + pid_bq * stride_oq + pid_h * stride_oh + offs_d, acc)

    @triton.jit
    def _manifold_paged_decode_2b_splitk_kernel(
        q_rot_ptr,  # (B, Q_LEN, Hq, D) fp32
        kv_sub_ptr,  # (num_subs, Hk, sub_bytes) uint8
        block_table_ptr,  # (B, max_num_blocks) int32
        seq_lens_ptr,  # (B,) int32
        cb_k_ptr,  # (4,) fp32
        cb_v_ptr,  # (4,) fp32
        sink_k_ptr,  # (max_sinks, 4, Hk, D) bf16/fp16 (unused if HAS_EXACT_SINKS=False)
        sink_v_ptr,  # (max_sinks, 4, Hk, D)
        blk_to_sink_ptr,  # (num_blocks,) int32
        tail_k_ptr,  # (TAIL_SLOTS, 64, Hk, D) bf16 (unused if HAS_EXACT_TAIL=False)
        tail_v_ptr,  # (TAIL_SLOTS, 64, Hk, D) bf16
        tail_owner_blk_ptr,  # (TAIL_SLOTS,) int32
        tail_valid_sub_ptr,  # (TAIL_SLOTS,) int32
        # (B,) int32 (collision-free dense slot id when HAS_SLOT_IDS=True)
        tail_slot_ids_ptr,
        mid_o_ptr,  # (B, Q_LEN, Hq, NUM_SPLITS, D) fp32
        mid_lse_ptr,  # (B, Q_LEN, Hq, NUM_SPLITS) fp32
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
        NUM_SPLITS: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
        TILE_T: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
        HAS_EXACT_TAIL: tl.constexpr,
        TAIL_SLOTS: tl.constexpr,
        HAS_SLOT_IDS: tl.constexpr,
        HAS_PAGED_TAIL: tl.constexpr = False,
        HAS_BP_TAIL: tl.constexpr = False,
        TOKS_PER_BLK: tl.constexpr = 1,
        STRIDE_TBT: tl.constexpr = 8,
        HK_CONST: tl.constexpr = 1,
        MAX_TBT_IDX: tl.constexpr = 7,
    ):
        """Planar head-major 2-bit ManifoldKV-v2 split-K FlashDecoding + Speculative
        Verify."""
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
        start_all = 0
        if SLIDING_WINDOW > 0:
            start_all = tl.maximum(0, past_len - SLIDING_WINDOW + 1)
        eff_len = tl.maximum(0, seq_len - start_all)

        # Check 64-token exact BF16 recent-token tail (partial trailing sub-block)
        use_tail = False
        tail_slot = 0
        tail_start = seq_len
        tail_rem = 0
        quant_end = seq_len
        if HAS_EXACT_TAIL and (SUB_BLK == 64):  # noqa: SIM102
            if eff_len > 0:
                pos_last = seq_len - 1
                cur_sub = pos_last // 64
                t_rem = seq_len - cur_sub * 64
                if t_rem < 64:
                    if HAS_BP_TAIL:
                        if tl.load(tail_v_ptr + pid_b * STRIDE_TBT) > 0:
                            use_tail = True
                            tail_start = cur_sub * 64
                            tail_rem = t_rem
                            quant_end = tail_start
                    else:
                        t_blk_idx = pos_last // BLOCK_SIZE
                        t_phys_blk = tl.load(
                            block_table_ptr + pid_b * stride_btb + t_blk_idx
                        )
                        t_sl = (
                            tl.load(tail_slot_ids_ptr + pid_b)
                            if HAS_SLOT_IDS
                            else (t_phys_blk % TAIL_SLOTS)
                        )
                        if (t_sl >= 0) and (t_sl < TAIL_SLOTS):  # noqa: SIM102
                            if (tl.load(tail_owner_blk_ptr + t_sl) == t_phys_blk) and (
                                tl.load(tail_valid_sub_ptr + t_sl) == cur_sub
                            ):
                                use_tail = True
                                tail_slot = t_sl
                                tail_start = cur_sub * 64
                                tail_rem = t_rem
                                quant_end = tail_start

        t_start_all = start_all // TILE_T
        t_end_all = (quant_end + TILE_T - 1) // TILE_T
        n_tiles = tl.maximum(0, t_end_all - t_start_all)
        tiles_per_split = (n_tiles + NUM_SPLITS - 1) // NUM_SPLITS
        tile_lo = t_start_all + pid_s * tiles_per_split
        tile_hi = tl.minimum(t_end_all, tile_lo + tiles_per_split)
        if eff_len <= 0:
            tile_hi = tile_lo

        PACK_D: tl.constexpr = HEAD_DIM // 4
        offs_p = tl.arange(0, PACK_D)
        offs_t = tl.arange(0, TILE_T)

        q_base = (
            q_rot_ptr
            + pid_b * stride_qb
            + q_step[:, None] * stride_qq
            + q_heads[:, None] * stride_qh
        )
        q0 = tl.load(
            q_base + offs_p[None, :] * 4 + 0, mask=m_valid[:, None], other=0.0
        ).to(tl.float16)
        q1 = tl.load(
            q_base + offs_p[None, :] * 4 + 1, mask=m_valid[:, None], other=0.0
        ).to(tl.float16)
        q2 = tl.load(
            q_base + offs_p[None, :] * 4 + 2, mask=m_valid[:, None], other=0.0
        ).to(tl.float16)
        q3 = tl.load(
            q_base + offs_p[None, :] * 4 + 3, mask=m_valid[:, None], other=0.0
        ).to(tl.float16)

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc0 = tl.zeros((BLOCK_M, PACK_D), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_M, PACK_D), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_M, PACK_D), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_M, PACK_D), dtype=tl.float32)

        # Check exact BF16 sinks 0..3 (active only if block 0 has an exact sink slot)
        has_seq_sink = False
        sink_slot = -1
        if HAS_EXACT_SINKS:  # noqa: SIM102
            if eff_len > 0:
                blk0 = tl.load(block_table_ptr + pid_b * stride_btb).to(tl.int64)
                sink_slot = tl.load(blk_to_sink_ptr + blk0)
                has_seq_sink = (sink_slot >= 0) and (start_all < 4)

        if HAS_EXACT_SINKS and pid_s == 0:  # noqa: SIM102
            if has_seq_sink:
                qf0 = q0.to(tl.float32)
                qf1 = q1.to(tl.float32)
                qf2 = q2.to(tl.float32)
                qf3 = q3.to(tl.float32)
                for st in tl.static_range(4):
                    st_vis = (st >= start_all) and (st < seq_len)
                    if st_vis:
                        sb_k = (
                            sink_k_ptr
                            + sink_slot * stride_sks
                            + st * stride_skt
                            + pid_kv * stride_skh
                        )
                        ek0 = tl.load(sb_k + offs_p * 4 + 0).to(tl.float32)
                        ek1 = tl.load(sb_k + offs_p * 4 + 1).to(tl.float32)
                        ek2 = tl.load(sb_k + offs_p * 4 + 2).to(tl.float32)
                        ek3 = tl.load(sb_k + offs_p * 4 + 3).to(tl.float32)
                        dot_s = scale * tl.sum(
                            qf0 * ek0[None, :]
                            + qf1 * ek1[None, :]
                            + qf2 * ek2[None, :]
                            + qf3 * ek3[None, :],
                            axis=1,
                        )
                        if Q_LEN > 1:
                            sv_m = st <= (past_len + q_step)
                            if SLIDING_WINDOW > 0:
                                sv_m = sv_m & (
                                    st >= (past_len + q_step - SLIDING_WINDOW + 1)
                                )
                            logit_s = tl.where(sv_m, dot_s, -float("inf"))
                        else:
                            logit_s = dot_s
                        m_new = tl.maximum(m_i, logit_s)
                        alpha = tl.where(m_new > -1e30, tl.exp(m_i - m_new), 0.0)
                        ps = tl.where(m_new > -1e30, tl.exp(logit_s - m_new), 0.0)
                        l_i = l_i * alpha + ps
                        m_i = m_new
                        sb_v = (
                            sink_v_ptr
                            + sink_slot * stride_sks
                            + st * stride_skt
                            + pid_kv * stride_skh
                        )
                        ev0 = tl.load(sb_v + offs_p * 4 + 0).to(tl.float32)
                        ev1 = tl.load(sb_v + offs_p * 4 + 1).to(tl.float32)
                        ev2 = tl.load(sb_v + offs_p * 4 + 2).to(tl.float32)
                        ev3 = tl.load(sb_v + offs_p * 4 + 3).to(tl.float32)
                        acc0 = acc0 * alpha[:, None] + ps[:, None] * ev0[None, :]
                        acc1 = acc1 * alpha[:, None] + ps[:, None] * ev1[None, :]
                        acc2 = acc2 * alpha[:, None] + ps[:, None] * ev2[None, :]
                        acc3 = acc3 * alpha[:, None] + ps[:, None] * ev3[None, :]

        if HAS_EXACT_TAIL and (SUB_BLK == 64) and pid_s == 0:  # noqa: SIM102
            if use_tail:
                ts_i64 = tail_slot.to(tl.int64)  # type: ignore[attr-defined]
                if not HAS_BP_TAIL:
                    if HAS_PAGED_TAIL:
                        tk_slot_base = (
                            tl.load(tail_k_ptr + (ts_i64 >> 3)).to(
                                tl.pointer_type(tl.bfloat16)
                            )
                            + (ts_i64 & 7) * stride_ts
                        )
                        tv_slot_base = (
                            tl.load(tail_v_ptr + (ts_i64 >> 3)).to(
                                tl.pointer_type(tl.bfloat16)
                            )
                            + (ts_i64 & 7) * stride_ts
                        )
                    else:
                        tk_slot_base = tail_k_ptr + ts_i64 * stride_ts
                        tv_slot_base = tail_v_ptr + ts_i64 * stride_ts
                for tail_off in tl.static_range(0, 64, TILE_T):
                    if tail_off < tail_rem:
                        t_idx = tail_off + offs_t
                        pos_t = tail_start + t_idx
                        valid_t = (
                            (t_idx < tail_rem)
                            & (pos_t >= start_all)
                            & (pos_t < seq_len)
                        )
                        if HAS_EXACT_SINKS:  # noqa: SIM102
                            if has_seq_sink:
                                valid_t = valid_t & (pos_t >= 4)
                        if HAS_BP_TAIL:
                            tb_i = tl.minimum(t_idx // TOKS_PER_BLK, MAX_TBT_IDX)
                            tb_off = t_idx - tb_i * TOKS_PER_BLK
                            t_phys = tl.load(
                                tail_v_ptr + pid_b * STRIDE_TBT + tb_i,
                                mask=valid_t,
                                other=0,
                            ).to(tl.int64)
                            tk_base = (
                                tail_k_ptr
                                + t_phys[:, None] * stride_ts
                                + tb_off[:, None] * stride_tt
                                + pid_kv * stride_th
                            )
                            tv_base_bp = tk_base + HK_CONST * HEAD_DIM
                        else:
                            tk_base = (
                                tk_slot_base
                                + t_idx[:, None] * stride_tt
                                + pid_kv * stride_th
                            )
                            tv_base_bp = (
                                tv_slot_base
                                + t_idx[:, None] * stride_tt
                                + pid_kv * stride_th
                            )
                        tk0 = tl.load(
                            tk_base + offs_p[None, :] * 4 + 0,
                            mask=valid_t[:, None],
                            other=0.0,
                        ).to(tl.float16)
                        tk1 = tl.load(
                            tk_base + offs_p[None, :] * 4 + 1,
                            mask=valid_t[:, None],
                            other=0.0,
                        ).to(tl.float16)
                        tk2 = tl.load(
                            tk_base + offs_p[None, :] * 4 + 2,
                            mask=valid_t[:, None],
                            other=0.0,
                        ).to(tl.float16)
                        tk3 = tl.load(
                            tk_base + offs_p[None, :] * 4 + 3,
                            mask=valid_t[:, None],
                            other=0.0,
                        ).to(tl.float16)
                        dot_t = tl.zeros((BLOCK_M, TILE_T), dtype=tl.float32)
                        dot_t = tl.dot(q0, tl.trans(tk0), dot_t)
                        dot_t = tl.dot(q1, tl.trans(tk1), dot_t)
                        dot_t = tl.dot(q2, tl.trans(tk2), dot_t)
                        dot_t = tl.dot(q3, tl.trans(tk3), dot_t)
                        raw_lt = scale * dot_t
                        if Q_LEN > 1:
                            pv_t = valid_t[None, :] & (
                                pos_t[None, :] <= (past_len + q_step[:, None])
                            )
                            if SLIDING_WINDOW > 0:
                                pv_t = pv_t & (
                                    pos_t[None, :]
                                    >= (past_len + q_step[:, None] - SLIDING_WINDOW + 1)
                                )
                            lt = tl.where(pv_t, raw_lt, -float("inf"))
                        else:
                            lt = tl.where(valid_t[None, :], raw_lt, -float("inf"))
                        t_max = tl.max(lt, axis=1)
                        m_new = tl.maximum(m_i, t_max)
                        alpha = tl.where(m_new > -1e30, tl.exp(m_i - m_new), 0.0)
                        pt = tl.where(
                            m_new[:, None] > -1e30, tl.exp(lt - m_new[:, None]), 0.0
                        )
                        l_i = l_i * alpha + tl.sum(pt, axis=1)
                        m_i = m_new
                        tv_base = tv_base_bp
                        tv0 = tl.load(
                            tv_base + offs_p[None, :] * 4 + 0,
                            mask=valid_t[:, None],
                            other=0.0,
                        ).to(tl.float16)
                        tv1 = tl.load(
                            tv_base + offs_p[None, :] * 4 + 1,
                            mask=valid_t[:, None],
                            other=0.0,
                        ).to(tl.float16)
                        tv2 = tl.load(
                            tv_base + offs_p[None, :] * 4 + 2,
                            mask=valid_t[:, None],
                            other=0.0,
                        ).to(tl.float16)
                        tv3 = tl.load(
                            tv_base + offs_p[None, :] * 4 + 3,
                            mask=valid_t[:, None],
                            other=0.0,
                        ).to(tl.float16)
                        pt16 = pt.to(tl.float16)
                        acc0 = tl.dot(pt16, tv0, acc0 * alpha[:, None])
                        acc1 = tl.dot(pt16, tv1, acc1 * alpha[:, None])
                        acc2 = tl.dot(pt16, tv2, acc2 * alpha[:, None])
                        acc3 = tl.dot(pt16, tv3, acc3 * alpha[:, None])

        for tile_idx in range(tile_lo, tile_hi):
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
            phys_blk = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx).to(
                tl.int64
            )
            sub_base = (
                kv_sub_ptr
                + phys_blk * stride_cb
                + sub_in_blk * stride_cs
                + pid_kv * stride_ch
            )

            # Coalesced per-sub-block FP16 K DC mean -> ONE dot product for the entire
            # tile
            kmu_p = (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16))
            km0 = tl.load(kmu_p + offs_p * 4 + 0).to(tl.float32)
            km1 = tl.load(kmu_p + offs_p * 4 + 1).to(tl.float32)
            km2 = tl.load(kmu_p + offs_p * 4 + 2).to(tl.float32)
            km3 = tl.load(kmu_p + offs_p * 4 + 3).to(tl.float32)
            q_dot_kmu = tl.sum(
                q0.to(tl.float32) * km0[None, :]
                + q1.to(tl.float32) * km1[None, :]
                + q2.to(tl.float32) * km2[None, :]
                + q3.to(tl.float32) * km3[None, :],
                axis=1,
            )

            # Coalesced load of k_sc + 0-byte sign-bit gate g_k
            ksc_i16 = tl.load(
                (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16)) + sub_off0 + offs_t,
                mask=valid,
                other=0,
            )
            k_sc, g_k = _decode_sc_gate_i16(ksc_i16)

            # Coalesced load of planar k_codes[TILE_T, PACK_D] + L1-cached FP16 codebook
            # gather
            kb = tl.load(
                sub_base
                + K_OFF
                + (sub_off0 + offs_t[:, None]) * PACK_D
                + offs_p[None, :],
                mask=valid[:, None],
                other=0,
            ).to(tl.int32)
            kv0 = tl.load(cb_k_ptr + (kb & 3))
            kv1 = tl.load(cb_k_ptr + ((kb >> 2) & 3))
            kv2 = tl.load(cb_k_ptr + ((kb >> 4) & 3))
            kv3 = tl.load(cb_k_ptr + ((kb >> 6) & 3))

            dot_z = tl.zeros((BLOCK_M, TILE_T), dtype=tl.float32)
            dot_z = tl.dot(q0, tl.trans(kv0), dot_z)
            dot_z = tl.dot(q1, tl.trans(kv1), dot_z)
            dot_z = tl.dot(q2, tl.trans(kv2), dot_z)
            dot_z = tl.dot(q3, tl.trans(kv3), dot_z)

            raw_logits = scale * (
                dot_z * k_sc[None, :] + q_dot_kmu[:, None] * g_k[None, :]
            )
            if Q_LEN > 1:
                pair_valid = valid[None, :] & (
                    pos[None, :] <= (past_len + q_step[:, None])
                )
                if SLIDING_WINDOW > 0:
                    pair_valid = pair_valid & (
                        pos[None, :]
                        >= (past_len + q_step[:, None] - SLIDING_WINDOW + 1)
                    )
                logits = tl.where(pair_valid, raw_logits, -float("inf"))
            else:
                logits = tl.where(valid[None, :], raw_logits, -float("inf"))

            tile_max = tl.max(logits, axis=1)
            m_new = tl.maximum(m_i, tile_max)
            alpha = tl.where(m_new > -1e30, tl.exp(m_i - m_new), 0.0)
            p = tl.where(m_new[:, None] > -1e30, tl.exp(logits - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

            vsc_i16 = tl.load(
                (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + sub_off0 + offs_t,
                mask=valid,
                other=0,
            )
            v_sc, g_v = _decode_sc_gate_i16(vsc_i16)
            vb = tl.load(
                sub_base
                + V_OFF
                + (sub_off0 + offs_t[:, None]) * PACK_D
                + offs_p[None, :],
                mask=valid[:, None],
                other=0,
            ).to(tl.int32)
            vv0 = tl.load(cb_v_ptr + (vb & 3))
            vv1 = tl.load(cb_v_ptr + ((vb >> 2) & 3))
            vv2 = tl.load(cb_v_ptr + ((vb >> 4) & 3))
            vv3 = tl.load(cb_v_ptr + ((vb >> 6) & 3))

            pv = (p * v_sc[None, :]).to(tl.float16)
            acc0 = tl.dot(pv, vv0, acc0 * alpha[:, None])
            acc1 = tl.dot(pv, vv1, acc1 * alpha[:, None])
            acc2 = tl.dot(pv, vv2, acc2 * alpha[:, None])
            acc3 = tl.dot(pv, vv3, acc3 * alpha[:, None])

            p_g_sum = tl.sum(p * g_v[None, :], axis=1)
            vmu_p = (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16))
            vm0 = tl.load(vmu_p + offs_p * 4 + 0).to(tl.float32)
            vm1 = tl.load(vmu_p + offs_p * 4 + 1).to(tl.float32)
            vm2 = tl.load(vmu_p + offs_p * 4 + 2).to(tl.float32)
            vm3 = tl.load(vmu_p + offs_p * 4 + 3).to(tl.float32)
            acc0 += p_g_sum[:, None] * vm0[None, :]
            acc1 += p_g_sum[:, None] * vm1[None, :]
            acc2 += p_g_sum[:, None] * vm2[None, :]
            acc3 += p_g_sum[:, None] * vm3[None, :]

        inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
        mo_base = (
            mid_o_ptr
            + pid_b * stride_mob
            + q_step[:, None] * stride_moq
            + q_heads[:, None] * stride_moh
            + pid_s * stride_mos
        )
        tl.store(mo_base + offs_p[None, :] * 4 + 0, acc0 * inv_l, mask=m_valid[:, None])
        tl.store(mo_base + offs_p[None, :] * 4 + 1, acc1 * inv_l, mask=m_valid[:, None])
        tl.store(mo_base + offs_p[None, :] * 4 + 2, acc2 * inv_l, mask=m_valid[:, None])
        tl.store(mo_base + offs_p[None, :] * 4 + 3, acc3 * inv_l, mask=m_valid[:, None])
        lse_addrs = (
            mid_lse_ptr
            + pid_b * stride_lb
            + q_step * stride_lq
            + q_heads * stride_lh
            + pid_s
        )
        tl.store(
            lse_addrs,
            tl.where(l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1e-30)), -float("inf")),
            mask=m_valid,
        )

    @triton.jit
    def _manifold_paged_decode_4b_splitk_kernel(
        q_rot_ptr,
        kv_sub_ptr,
        block_table_ptr,
        seq_lens_ptr,
        cb_k_ptr,
        cb_v_ptr,
        sink_k_ptr,
        sink_v_ptr,
        blk_to_sink_ptr,
        tail_k_ptr,
        tail_v_ptr,
        tail_owner_blk_ptr,
        tail_valid_sub_ptr,
        tail_slot_ids_ptr,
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
        NUM_SPLITS: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
        TILE_T: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
        HAS_EXACT_TAIL: tl.constexpr,
        TAIL_SLOTS: tl.constexpr,
        HAS_SLOT_IDS: tl.constexpr,
        HAS_PAGED_TAIL: tl.constexpr = False,
        HAS_BP_TAIL: tl.constexpr = False,
        TOKS_PER_BLK: tl.constexpr = 1,
        STRIDE_TBT: tl.constexpr = 8,
        HK_CONST: tl.constexpr = 1,
        MAX_TBT_IDX: tl.constexpr = 7,
    ):
        """Planar head-major 4-bit ManifoldKV-v2 split-K FlashDecoding + Speculative
        Verify."""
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
        start_all = 0
        if SLIDING_WINDOW > 0:
            start_all = tl.maximum(0, past_len - SLIDING_WINDOW + 1)
        eff_len = tl.maximum(0, seq_len - start_all)

        use_tail = False
        tail_slot = 0
        tail_start = seq_len
        tail_rem = 0
        quant_end = seq_len
        if HAS_EXACT_TAIL and (SUB_BLK == 64):  # noqa: SIM102
            if eff_len > 0:
                pos_last = seq_len - 1
                cur_sub = pos_last // 64
                t_rem = seq_len - cur_sub * 64
                if t_rem < 64:
                    if HAS_BP_TAIL:
                        if tl.load(tail_v_ptr + pid_b * STRIDE_TBT) > 0:
                            use_tail = True
                            tail_start = cur_sub * 64
                            tail_rem = t_rem
                            quant_end = tail_start
                    else:
                        t_blk_idx = pos_last // BLOCK_SIZE
                        t_phys_blk = tl.load(
                            block_table_ptr + pid_b * stride_btb + t_blk_idx
                        )
                        t_sl = (
                            tl.load(tail_slot_ids_ptr + pid_b)
                            if HAS_SLOT_IDS
                            else (t_phys_blk % TAIL_SLOTS)
                        )
                        if (t_sl >= 0) and (t_sl < TAIL_SLOTS):  # noqa: SIM102
                            if (tl.load(tail_owner_blk_ptr + t_sl) == t_phys_blk) and (
                                tl.load(tail_valid_sub_ptr + t_sl) == cur_sub
                            ):
                                use_tail = True
                                tail_slot = t_sl
                                tail_start = cur_sub * 64
                                tail_rem = t_rem
                                quant_end = tail_start

        t_start_all = start_all // TILE_T
        t_end_all = (quant_end + TILE_T - 1) // TILE_T
        n_tiles = tl.maximum(0, t_end_all - t_start_all)
        tiles_per_split = (n_tiles + NUM_SPLITS - 1) // NUM_SPLITS
        tile_lo = t_start_all + pid_s * tiles_per_split
        tile_hi = tl.minimum(t_end_all, tile_lo + tiles_per_split)
        if eff_len <= 0:
            tile_hi = tile_lo

        PACK_D: tl.constexpr = HEAD_DIM // 2
        offs_p = tl.arange(0, PACK_D)
        offs_t = tl.arange(0, TILE_T)

        q_base = (
            q_rot_ptr
            + pid_b * stride_qb
            + q_step[:, None] * stride_qq
            + q_heads[:, None] * stride_qh
        )
        q0 = tl.load(
            q_base + offs_p[None, :] * 2 + 0, mask=m_valid[:, None], other=0.0
        ).to(tl.float16)
        q1 = tl.load(
            q_base + offs_p[None, :] * 2 + 1, mask=m_valid[:, None], other=0.0
        ).to(tl.float16)

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc0 = tl.zeros((BLOCK_M, PACK_D), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_M, PACK_D), dtype=tl.float32)

        has_seq_sink = False
        sink_slot = -1
        if HAS_EXACT_SINKS:  # noqa: SIM102
            if eff_len > 0:
                blk0 = tl.load(block_table_ptr + pid_b * stride_btb).to(tl.int64)
                sink_slot = tl.load(blk_to_sink_ptr + blk0)
                has_seq_sink = (sink_slot >= 0) and (start_all < 4)

        if HAS_EXACT_SINKS and pid_s == 0:  # noqa: SIM102
            if has_seq_sink:
                qf0 = q0.to(tl.float32)
                qf1 = q1.to(tl.float32)
                for st in tl.static_range(4):
                    if (st >= start_all) and (st < seq_len):
                        sb_k = (
                            sink_k_ptr
                            + sink_slot * stride_sks
                            + st * stride_skt
                            + pid_kv * stride_skh
                        )
                        ek0 = tl.load(sb_k + offs_p * 2 + 0).to(tl.float32)
                        ek1 = tl.load(sb_k + offs_p * 2 + 1).to(tl.float32)
                        dot_s = scale * tl.sum(
                            qf0 * ek0[None, :] + qf1 * ek1[None, :], axis=1
                        )
                        if Q_LEN > 1:
                            sv_m = st <= (past_len + q_step)
                            if SLIDING_WINDOW > 0:
                                sv_m = sv_m & (
                                    st >= (past_len + q_step - SLIDING_WINDOW + 1)
                                )
                            logit_s = tl.where(sv_m, dot_s, -float("inf"))
                        else:
                            logit_s = dot_s
                        m_new = tl.maximum(m_i, logit_s)
                        alpha = tl.where(m_new > -1e30, tl.exp(m_i - m_new), 0.0)
                        ps = tl.where(m_new > -1e30, tl.exp(logit_s - m_new), 0.0)
                        l_i = l_i * alpha + ps
                        m_i = m_new
                        sb_v = (
                            sink_v_ptr
                            + sink_slot * stride_sks
                            + st * stride_skt
                            + pid_kv * stride_skh
                        )
                        ev0 = tl.load(sb_v + offs_p * 2 + 0).to(tl.float32)
                        ev1 = tl.load(sb_v + offs_p * 2 + 1).to(tl.float32)
                        acc0 = acc0 * alpha[:, None] + ps[:, None] * ev0[None, :]
                        acc1 = acc1 * alpha[:, None] + ps[:, None] * ev1[None, :]

        if HAS_EXACT_TAIL and (SUB_BLK == 64) and pid_s == 0:  # noqa: SIM102
            if use_tail:
                ts_i64 = tail_slot.to(tl.int64)  # type: ignore[attr-defined]
                if not HAS_BP_TAIL:
                    if HAS_PAGED_TAIL:
                        tk_slot_base = (
                            tl.load(tail_k_ptr + (ts_i64 >> 3)).to(
                                tl.pointer_type(tl.bfloat16)
                            )
                            + (ts_i64 & 7) * stride_ts
                        )
                        tv_slot_base = (
                            tl.load(tail_v_ptr + (ts_i64 >> 3)).to(
                                tl.pointer_type(tl.bfloat16)
                            )
                            + (ts_i64 & 7) * stride_ts
                        )
                    else:
                        tk_slot_base = tail_k_ptr + ts_i64 * stride_ts
                        tv_slot_base = tail_v_ptr + ts_i64 * stride_ts
                for tail_off in tl.static_range(0, 64, TILE_T):
                    if tail_off < tail_rem:
                        t_idx = tail_off + offs_t
                        pos_t = tail_start + t_idx
                        valid_t = (
                            (t_idx < tail_rem)
                            & (pos_t >= start_all)
                            & (pos_t < seq_len)
                        )
                        if HAS_EXACT_SINKS:  # noqa: SIM102
                            if has_seq_sink:
                                valid_t = valid_t & (pos_t >= 4)
                        if HAS_BP_TAIL:
                            tb_i = tl.minimum(t_idx // TOKS_PER_BLK, MAX_TBT_IDX)
                            tb_off = t_idx - tb_i * TOKS_PER_BLK
                            t_phys = tl.load(
                                tail_v_ptr + pid_b * STRIDE_TBT + tb_i,
                                mask=valid_t,
                                other=0,
                            ).to(tl.int64)
                            tk_base = (
                                tail_k_ptr
                                + t_phys[:, None] * stride_ts
                                + tb_off[:, None] * stride_tt
                                + pid_kv * stride_th
                            )
                            tv_base_bp = tk_base + HK_CONST * HEAD_DIM
                        else:
                            tk_base = (
                                tk_slot_base
                                + t_idx[:, None] * stride_tt
                                + pid_kv * stride_th
                            )
                            tv_base_bp = (
                                tv_slot_base
                                + t_idx[:, None] * stride_tt
                                + pid_kv * stride_th
                            )
                        tk0 = tl.load(
                            tk_base + offs_p[None, :] * 2 + 0,
                            mask=valid_t[:, None],
                            other=0.0,
                        ).to(tl.float16)
                        tk1 = tl.load(
                            tk_base + offs_p[None, :] * 2 + 1,
                            mask=valid_t[:, None],
                            other=0.0,
                        ).to(tl.float16)
                        dot_t = tl.zeros((BLOCK_M, TILE_T), dtype=tl.float32)
                        dot_t = tl.dot(q0, tl.trans(tk0), dot_t)
                        dot_t = tl.dot(q1, tl.trans(tk1), dot_t)
                        raw_lt = scale * dot_t
                        if Q_LEN > 1:
                            pv_t = valid_t[None, :] & (
                                pos_t[None, :] <= (past_len + q_step[:, None])
                            )
                            if SLIDING_WINDOW > 0:
                                pv_t = pv_t & (
                                    pos_t[None, :]
                                    >= (past_len + q_step[:, None] - SLIDING_WINDOW + 1)
                                )
                            lt = tl.where(pv_t, raw_lt, -float("inf"))
                        else:
                            lt = tl.where(valid_t[None, :], raw_lt, -float("inf"))
                        t_max = tl.max(lt, axis=1)
                        m_new = tl.maximum(m_i, t_max)
                        alpha = tl.where(m_new > -1e30, tl.exp(m_i - m_new), 0.0)
                        pt = tl.where(
                            m_new[:, None] > -1e30, tl.exp(lt - m_new[:, None]), 0.0
                        )
                        l_i = l_i * alpha + tl.sum(pt, axis=1)
                        m_i = m_new
                        tv_base = tv_base_bp
                        tv0 = tl.load(
                            tv_base + offs_p[None, :] * 2 + 0,
                            mask=valid_t[:, None],
                            other=0.0,
                        ).to(tl.float16)
                        tv1 = tl.load(
                            tv_base + offs_p[None, :] * 2 + 1,
                            mask=valid_t[:, None],
                            other=0.0,
                        ).to(tl.float16)
                        pt16 = pt.to(tl.float16)
                        acc0 = tl.dot(pt16, tv0, acc0 * alpha[:, None])
                        acc1 = tl.dot(pt16, tv1, acc1 * alpha[:, None])

        for tile_idx in range(tile_lo, tile_hi):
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
            phys_blk = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx).to(
                tl.int64
            )
            sub_base = (
                kv_sub_ptr
                + phys_blk * stride_cb
                + sub_in_blk * stride_cs
                + pid_kv * stride_ch
            )

            kmu_p = (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16))
            km0 = tl.load(kmu_p + offs_p * 2 + 0).to(tl.float32)
            km1 = tl.load(kmu_p + offs_p * 2 + 1).to(tl.float32)
            q_dot_kmu = tl.sum(
                q0.to(tl.float32) * km0[None, :] + q1.to(tl.float32) * km1[None, :],
                axis=1,
            )

            ksc_i16 = tl.load(
                (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16)) + sub_off0 + offs_t,
                mask=valid,
                other=0,
            )
            k_sc, g_k = _decode_sc_gate_i16(ksc_i16)

            kb = tl.load(
                sub_base
                + K_OFF
                + (sub_off0 + offs_t[:, None]) * PACK_D
                + offs_p[None, :],
                mask=valid[:, None],
                other=0,
            ).to(tl.int32)
            kv0 = tl.load(cb_k_ptr + (kb & 0x0F))
            kv1 = tl.load(cb_k_ptr + ((kb >> 4) & 0x0F))

            dot_z = tl.zeros((BLOCK_M, TILE_T), dtype=tl.float32)
            dot_z = tl.dot(q0, tl.trans(kv0), dot_z)
            dot_z = tl.dot(q1, tl.trans(kv1), dot_z)

            raw_logits = scale * (
                dot_z * k_sc[None, :] + q_dot_kmu[:, None] * g_k[None, :]
            )
            if Q_LEN > 1:
                pair_valid = valid[None, :] & (
                    pos[None, :] <= (past_len + q_step[:, None])
                )
                if SLIDING_WINDOW > 0:
                    pair_valid = pair_valid & (
                        pos[None, :]
                        >= (past_len + q_step[:, None] - SLIDING_WINDOW + 1)
                    )
                logits = tl.where(pair_valid, raw_logits, -float("inf"))
            else:
                logits = tl.where(valid[None, :], raw_logits, -float("inf"))

            tile_max = tl.max(logits, axis=1)
            m_new = tl.maximum(m_i, tile_max)
            alpha = tl.where(m_new > -1e30, tl.exp(m_i - m_new), 0.0)
            p = tl.where(m_new[:, None] > -1e30, tl.exp(logits - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

            vsc_i16 = tl.load(
                (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + sub_off0 + offs_t,
                mask=valid,
                other=0,
            )
            v_sc, g_v = _decode_sc_gate_i16(vsc_i16)
            vb = tl.load(
                sub_base
                + V_OFF
                + (sub_off0 + offs_t[:, None]) * PACK_D
                + offs_p[None, :],
                mask=valid[:, None],
                other=0,
            ).to(tl.int32)
            vv0 = tl.load(cb_v_ptr + (vb & 0x0F))
            vv1 = tl.load(cb_v_ptr + ((vb >> 4) & 0x0F))

            pv = (p * v_sc[None, :]).to(tl.float16)
            acc0 = tl.dot(pv, vv0, acc0 * alpha[:, None])
            acc1 = tl.dot(pv, vv1, acc1 * alpha[:, None])

            p_g_sum = tl.sum(p * g_v[None, :], axis=1)
            vmu_p = (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16))
            vm0 = tl.load(vmu_p + offs_p * 2 + 0).to(tl.float32)
            vm1 = tl.load(vmu_p + offs_p * 2 + 1).to(tl.float32)
            acc0 += p_g_sum[:, None] * vm0[None, :]
            acc1 += p_g_sum[:, None] * vm1[None, :]

        inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
        mo_base = (
            mid_o_ptr
            + pid_b * stride_mob
            + q_step[:, None] * stride_moq
            + q_heads[:, None] * stride_moh
            + pid_s * stride_mos
        )
        tl.store(mo_base + offs_p[None, :] * 2 + 0, acc0 * inv_l, mask=m_valid[:, None])
        tl.store(mo_base + offs_p[None, :] * 2 + 1, acc1 * inv_l, mask=m_valid[:, None])
        lse_addrs = (
            mid_lse_ptr
            + pid_b * stride_lb
            + q_step * stride_lq
            + q_heads * stride_lh
            + pid_s
        )
        tl.store(
            lse_addrs,
            tl.where(l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1e-30)), -float("inf")),
            mask=m_valid,
        )

    @triton.jit
    def _manifold_paged_decode_5b_splitk_kernel(
        q_rot_ptr,
        kv_sub_ptr,
        block_table_ptr,
        seq_lens_ptr,
        cb_pos_ptr,
        _unused_ptr,
        sink_k_ptr,
        sink_v_ptr,
        blk_to_sink_ptr,
        tail_k_ptr,
        tail_v_ptr,
        tail_owner_blk_ptr,
        tail_valid_sub_ptr,
        tail_slot_ids_ptr,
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
        NUM_SPLITS: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
        TILE_T: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
        HAS_EXACT_TAIL: tl.constexpr,
        TAIL_SLOTS: tl.constexpr,
        HAS_SLOT_IDS: tl.constexpr,
        HAS_PAGED_TAIL: tl.constexpr = False,
        HAS_BP_TAIL: tl.constexpr = False,
        TOKS_PER_BLK: tl.constexpr = 1,
        STRIDE_TBT: tl.constexpr = 8,
        HK_CONST: tl.constexpr = 1,
        MAX_TBT_IDX: tl.constexpr = 7,
    ):
        """Planar head-major 4+1 bit-sliced 5-bit ManifoldKV-v2 split-K FlashDecoding +
        Verify."""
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
        start_all = 0
        if SLIDING_WINDOW > 0:
            start_all = tl.maximum(0, past_len - SLIDING_WINDOW + 1)
        eff_len = tl.maximum(0, seq_len - start_all)

        use_tail = False
        tail_slot = 0
        tail_start = seq_len
        tail_rem = 0
        quant_end = seq_len
        if HAS_EXACT_TAIL and (SUB_BLK == 64):  # noqa: SIM102
            if eff_len > 0:
                pos_last = seq_len - 1
                cur_sub = pos_last // 64
                t_rem = seq_len - cur_sub * 64
                if t_rem < 64:
                    if HAS_BP_TAIL:
                        if tl.load(tail_v_ptr + pid_b * STRIDE_TBT) > 0:
                            use_tail = True
                            tail_start = cur_sub * 64
                            tail_rem = t_rem
                            quant_end = tail_start
                    else:
                        t_blk_idx = pos_last // BLOCK_SIZE
                        t_phys_blk = tl.load(
                            block_table_ptr + pid_b * stride_btb + t_blk_idx
                        )
                        t_sl = (
                            tl.load(tail_slot_ids_ptr + pid_b)
                            if HAS_SLOT_IDS
                            else (t_phys_blk % TAIL_SLOTS)
                        )
                        if (t_sl >= 0) and (t_sl < TAIL_SLOTS):  # noqa: SIM102
                            if (tl.load(tail_owner_blk_ptr + t_sl) == t_phys_blk) and (
                                tl.load(tail_valid_sub_ptr + t_sl) == cur_sub
                            ):
                                use_tail = True
                                tail_slot = t_sl
                                tail_start = cur_sub * 64
                                tail_rem = t_rem
                                quant_end = tail_start

        t_start_all = start_all // TILE_T
        t_end_all = (quant_end + TILE_T - 1) // TILE_T
        n_tiles = tl.maximum(0, t_end_all - t_start_all)
        tiles_per_split = (n_tiles + NUM_SPLITS - 1) // NUM_SPLITS
        tile_lo = t_start_all + pid_s * tiles_per_split
        tile_hi = tl.minimum(t_end_all, tile_lo + tiles_per_split)
        if eff_len <= 0:
            tile_hi = tile_lo

        HALF_D: tl.constexpr = HEAD_DIM // 2
        PACK_D: tl.constexpr = (HEAD_DIM * 5) // 8
        offs_p = tl.arange(0, HALF_D)
        sgn_byte_idx = offs_p >> 2
        sgn_bit0 = (offs_p & 3) * 2
        sgn_bit1 = sgn_bit0 + 1
        offs_t = tl.arange(0, TILE_T)

        q_base = (
            q_rot_ptr
            + pid_b * stride_qb
            + q_step[:, None] * stride_qq
            + q_heads[:, None] * stride_qh
        )
        q0 = tl.load(
            q_base + offs_p[None, :] * 2 + 0, mask=m_valid[:, None], other=0.0
        ).to(tl.float16)
        q1 = tl.load(
            q_base + offs_p[None, :] * 2 + 1, mask=m_valid[:, None], other=0.0
        ).to(tl.float16)

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc0 = tl.zeros((BLOCK_M, HALF_D), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_M, HALF_D), dtype=tl.float32)

        has_seq_sink = False
        sink_slot = -1
        if HAS_EXACT_SINKS:  # noqa: SIM102
            if eff_len > 0:
                blk0 = tl.load(block_table_ptr + pid_b * stride_btb).to(tl.int64)
                sink_slot = tl.load(blk_to_sink_ptr + blk0)
                has_seq_sink = (sink_slot >= 0) and (start_all < 4)

        if HAS_EXACT_SINKS and pid_s == 0:  # noqa: SIM102
            if has_seq_sink:
                qf0 = q0.to(tl.float32)
                qf1 = q1.to(tl.float32)
                for st in tl.static_range(4):
                    if (st >= start_all) and (st < seq_len):
                        sb_k = (
                            sink_k_ptr
                            + sink_slot * stride_sks
                            + st * stride_skt
                            + pid_kv * stride_skh
                        )
                        ek0 = tl.load(sb_k + offs_p * 2 + 0).to(tl.float32)
                        ek1 = tl.load(sb_k + offs_p * 2 + 1).to(tl.float32)
                        dot_s = scale * tl.sum(
                            qf0 * ek0[None, :] + qf1 * ek1[None, :], axis=1
                        )
                        if Q_LEN > 1:
                            sv_m = st <= (past_len + q_step)
                            if SLIDING_WINDOW > 0:
                                sv_m = sv_m & (
                                    st >= (past_len + q_step - SLIDING_WINDOW + 1)
                                )
                            logit_s = tl.where(sv_m, dot_s, -float("inf"))
                        else:
                            logit_s = dot_s
                        m_new = tl.maximum(m_i, logit_s)
                        alpha = tl.where(m_new > -1e30, tl.exp(m_i - m_new), 0.0)
                        ps = tl.where(m_new > -1e30, tl.exp(logit_s - m_new), 0.0)
                        l_i = l_i * alpha + ps
                        m_i = m_new
                        sb_v = (
                            sink_v_ptr
                            + sink_slot * stride_sks
                            + st * stride_skt
                            + pid_kv * stride_skh
                        )
                        ev0 = tl.load(sb_v + offs_p * 2 + 0).to(tl.float32)
                        ev1 = tl.load(sb_v + offs_p * 2 + 1).to(tl.float32)
                        acc0 = acc0 * alpha[:, None] + ps[:, None] * ev0[None, :]
                        acc1 = acc1 * alpha[:, None] + ps[:, None] * ev1[None, :]

        if HAS_EXACT_TAIL and (SUB_BLK == 64) and pid_s == 0:  # noqa: SIM102
            if use_tail:
                ts_i64 = tail_slot.to(tl.int64)  # type: ignore[attr-defined]
                if not HAS_BP_TAIL:
                    if HAS_PAGED_TAIL:
                        tk_slot_base = (
                            tl.load(tail_k_ptr + (ts_i64 >> 3)).to(
                                tl.pointer_type(tl.bfloat16)
                            )
                            + (ts_i64 & 7) * stride_ts
                        )
                        tv_slot_base = (
                            tl.load(tail_v_ptr + (ts_i64 >> 3)).to(
                                tl.pointer_type(tl.bfloat16)
                            )
                            + (ts_i64 & 7) * stride_ts
                        )
                    else:
                        tk_slot_base = tail_k_ptr + ts_i64 * stride_ts
                        tv_slot_base = tail_v_ptr + ts_i64 * stride_ts
                for tail_off in tl.static_range(0, 64, TILE_T):
                    if tail_off < tail_rem:
                        t_idx = tail_off + offs_t
                        pos_t = tail_start + t_idx
                        valid_t = (
                            (t_idx < tail_rem)
                            & (pos_t >= start_all)
                            & (pos_t < seq_len)
                        )
                        if HAS_EXACT_SINKS:  # noqa: SIM102
                            if has_seq_sink:
                                valid_t = valid_t & (pos_t >= 4)
                        if HAS_BP_TAIL:
                            tb_i = tl.minimum(t_idx // TOKS_PER_BLK, MAX_TBT_IDX)
                            tb_off = t_idx - tb_i * TOKS_PER_BLK
                            t_phys = tl.load(
                                tail_v_ptr + pid_b * STRIDE_TBT + tb_i,
                                mask=valid_t,
                                other=0,
                            ).to(tl.int64)
                            tk_base = (
                                tail_k_ptr
                                + t_phys[:, None] * stride_ts
                                + tb_off[:, None] * stride_tt
                                + pid_kv * stride_th
                            )
                            tv_base_bp = tk_base + HK_CONST * HEAD_DIM
                        else:
                            tk_base = (
                                tk_slot_base
                                + t_idx[:, None] * stride_tt
                                + pid_kv * stride_th
                            )
                            tv_base_bp = (
                                tv_slot_base
                                + t_idx[:, None] * stride_tt
                                + pid_kv * stride_th
                            )
                        tk0 = tl.load(
                            tk_base + offs_p[None, :] * 2 + 0,
                            mask=valid_t[:, None],
                            other=0.0,
                        ).to(tl.float16)
                        tk1 = tl.load(
                            tk_base + offs_p[None, :] * 2 + 1,
                            mask=valid_t[:, None],
                            other=0.0,
                        ).to(tl.float16)
                        dot_t = tl.zeros((BLOCK_M, TILE_T), dtype=tl.float32)
                        dot_t = tl.dot(q0, tl.trans(tk0), dot_t)
                        dot_t = tl.dot(q1, tl.trans(tk1), dot_t)
                        raw_lt = scale * dot_t
                        if Q_LEN > 1:
                            pv_t = valid_t[None, :] & (
                                pos_t[None, :] <= (past_len + q_step[:, None])
                            )
                            if SLIDING_WINDOW > 0:
                                pv_t = pv_t & (
                                    pos_t[None, :]
                                    >= (past_len + q_step[:, None] - SLIDING_WINDOW + 1)
                                )
                            lt = tl.where(pv_t, raw_lt, -float("inf"))
                        else:
                            lt = tl.where(valid_t[None, :], raw_lt, -float("inf"))
                        t_max = tl.max(lt, axis=1)
                        m_new = tl.maximum(m_i, t_max)
                        alpha = tl.where(m_new > -1e30, tl.exp(m_i - m_new), 0.0)
                        pt = tl.where(
                            m_new[:, None] > -1e30, tl.exp(lt - m_new[:, None]), 0.0
                        )
                        l_i = l_i * alpha + tl.sum(pt, axis=1)
                        m_i = m_new
                        tv_base = tv_base_bp
                        tv0 = tl.load(
                            tv_base + offs_p[None, :] * 2 + 0,
                            mask=valid_t[:, None],
                            other=0.0,
                        ).to(tl.float16)
                        tv1 = tl.load(
                            tv_base + offs_p[None, :] * 2 + 1,
                            mask=valid_t[:, None],
                            other=0.0,
                        ).to(tl.float16)
                        pt16 = pt.to(tl.float16)
                        acc0 = tl.dot(pt16, tv0, acc0 * alpha[:, None])
                        acc1 = tl.dot(pt16, tv1, acc1 * alpha[:, None])

        for tile_idx in range(tile_lo, tile_hi):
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
            phys_blk = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx).to(
                tl.int64
            )
            sub_base = (
                kv_sub_ptr
                + phys_blk * stride_cb
                + sub_in_blk * stride_cs
                + pid_kv * stride_ch
            )

            kmu_p = (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16))
            km0 = tl.load(kmu_p + offs_p * 2 + 0).to(tl.float32)
            km1 = tl.load(kmu_p + offs_p * 2 + 1).to(tl.float32)
            q_dot_kmu = tl.sum(
                q0.to(tl.float32) * km0[None, :] + q1.to(tl.float32) * km1[None, :],
                axis=1,
            )

            ksc_i16 = tl.load(
                (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16)) + sub_off0 + offs_t,
                mask=valid,
                other=0,
            )
            k_sc, g_k = _decode_sc_gate_i16(ksc_i16)

            k_tbase = sub_base + K_OFF + (sub_off0 + offs_t[:, None]) * PACK_D
            kb = tl.load(k_tbase + offs_p[None, :], mask=valid[:, None], other=0).to(
                tl.int32
            )
            ksb = tl.load(
                k_tbase + HALF_D + sgn_byte_idx[None, :], mask=valid[:, None], other=0
            ).to(tl.int32)
            kv0 = tl.load(
                cb_pos_ptr + ((((ksb >> sgn_bit0[None, :]) & 1) << 4) | (kb & 0x0F))
            )
            kv1 = tl.load(
                cb_pos_ptr
                + ((((ksb >> sgn_bit1[None, :]) & 1) << 4) | ((kb >> 4) & 0x0F))
            )

            dot_z = tl.zeros((BLOCK_M, TILE_T), dtype=tl.float32)
            dot_z = tl.dot(q0, tl.trans(kv0), dot_z)
            dot_z = tl.dot(q1, tl.trans(kv1), dot_z)

            raw_logits = scale * (
                dot_z * k_sc[None, :] + q_dot_kmu[:, None] * g_k[None, :]
            )
            if Q_LEN > 1:
                pair_valid = valid[None, :] & (
                    pos[None, :] <= (past_len + q_step[:, None])
                )
                if SLIDING_WINDOW > 0:
                    pair_valid = pair_valid & (
                        pos[None, :]
                        >= (past_len + q_step[:, None] - SLIDING_WINDOW + 1)
                    )
                logits = tl.where(pair_valid, raw_logits, -float("inf"))
            else:
                logits = tl.where(valid[None, :], raw_logits, -float("inf"))

            tile_max = tl.max(logits, axis=1)
            m_new = tl.maximum(m_i, tile_max)
            alpha = tl.where(m_new > -1e30, tl.exp(m_i - m_new), 0.0)
            p = tl.where(m_new[:, None] > -1e30, tl.exp(logits - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

            vsc_i16 = tl.load(
                (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + sub_off0 + offs_t,
                mask=valid,
                other=0,
            )
            v_sc, g_v = _decode_sc_gate_i16(vsc_i16)
            v_tbase = sub_base + V_OFF + (sub_off0 + offs_t[:, None]) * PACK_D
            vb = tl.load(v_tbase + offs_p[None, :], mask=valid[:, None], other=0).to(
                tl.int32
            )
            vsb = tl.load(
                v_tbase + HALF_D + sgn_byte_idx[None, :], mask=valid[:, None], other=0
            ).to(tl.int32)
            vv0 = tl.load(
                cb_pos_ptr + ((((vsb >> sgn_bit0[None, :]) & 1) << 4) | (vb & 0x0F))
            )
            vv1 = tl.load(
                cb_pos_ptr
                + ((((vsb >> sgn_bit1[None, :]) & 1) << 4) | ((vb >> 4) & 0x0F))
            )

            pv = (p * v_sc[None, :]).to(tl.float16)
            acc0 = tl.dot(pv, vv0, acc0 * alpha[:, None])
            acc1 = tl.dot(pv, vv1, acc1 * alpha[:, None])

            p_g_sum = tl.sum(p * g_v[None, :], axis=1)
            vmu_p = (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16))
            vm0 = tl.load(vmu_p + offs_p * 2 + 0).to(tl.float32)
            vm1 = tl.load(vmu_p + offs_p * 2 + 1).to(tl.float32)
            acc0 += p_g_sum[:, None] * vm0[None, :]
            acc1 += p_g_sum[:, None] * vm1[None, :]

        inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
        mo_base = (
            mid_o_ptr
            + pid_b * stride_mob
            + q_step[:, None] * stride_moq
            + q_heads[:, None] * stride_moh
            + pid_s * stride_mos
        )
        tl.store(mo_base + offs_p[None, :] * 2 + 0, acc0 * inv_l, mask=m_valid[:, None])
        tl.store(mo_base + offs_p[None, :] * 2 + 1, acc1 * inv_l, mask=m_valid[:, None])
        lse_addrs = (
            mid_lse_ptr
            + pid_b * stride_lb
            + q_step * stride_lq
            + q_heads * stride_lh
            + pid_s
        )
        tl.store(
            lse_addrs,
            tl.where(l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1e-30)), -float("inf")),
            mask=m_valid,
        )


def _launch_splitk(
    q_rot: torch.Tensor,  # (B, Q_LEN, Hq, D) fp32 contiguous
    kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, slot_size) uint8
    block_table: torch.Tensor,  # (B, max_num_blocks) int32
    seq_lens: torch.Tensor,  # (B,) int32
    R_v: torch.Tensor,  # (D, D) orthonormal RHT matrix (output unrotation uses R_v.T)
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
    exact_tail_k: torch.Tensor | None = None,
    exact_tail_v: torch.Tensor | None = None,
    tail_owner_blk: torch.Tensor | None = None,
    tail_valid_sub: torch.Tensor | None = None,
    tail_slot_ids: torch.Tensor | None = None,
    tail_blk_table: torch.Tensor | None = None,
) -> torch.Tensor:
    B, q_len, Hq, D = q_rot.shape
    num_blocks, block_size, Hk, ss = kv_cache.shape
    num_kv_groups = Hq // Hk
    is_xpu = getattr(q_rot, "is_xpu", False)

    sub_blk = dc_subblock_size(block_size)
    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
    layout = subblock_layout(D, preset, sub_blk=sub_blk)

    bt = block_table.to(torch.int32).contiguous()
    sl = seq_lens.to(torch.int32).contiguous()

    # Register-pressure-safe TILE_T: 32 for D>=256 or Intel XPU (eliminates Xe2 128-GRF
    # spills!), else 64
    tile_t = min(sub_blk, 32) if D >= 256 or is_xpu else min(sub_blk, 64)
    if num_splits is not None:
        ns = num_splits
    elif max_seq_len is not None:
        ns = _choose_num_splits(B, Hk, max_seq_len, tile_t, is_xpu=is_xpu)
    else:
        ns = 32 if is_xpu else 16

    m_act = q_len * num_kv_groups
    block_m = 16
    num_m_tiles = (m_act + block_m - 1) // block_m
    n_warps = 4

    mid_o = torch.empty((B, q_len, Hq, ns, D), device=q_rot.device, dtype=torch.float32)
    mid_lse = torch.empty((B, q_len, Hq, ns), device=q_rot.device, dtype=torch.float32)

    if preset.k_bits == 2:
        cb_k = _get_cb_fp16(2, q_rot.device)
        cb_v = cb_k
        kernel = _manifold_paged_decode_2b_splitk_kernel
    elif preset.k_bits == 4:
        cb_k = _get_cb_fp16(4, q_rot.device)
        cb_v = cb_k
        kernel = _manifold_paged_decode_4b_splitk_kernel
    else:
        cb_k = _get_cb_fp16(5, q_rot.device)
        cb_v = cb_k
        kernel = _manifold_paged_decode_5b_splitk_kernel

    has_exact_sinks = (
        exact_sink_k is not None
        and exact_sink_v is not None
        and blk_to_sink is not None
        and sinks is None
    )
    sk_ptr = exact_sink_k if has_exact_sinks else q_rot
    sv_ptr = exact_sink_v if has_exact_sinks else q_rot
    b2s_ptr = blk_to_sink if has_exact_sinks else sl

    has_bp_tail = (tail_blk_table is not None) and (sub_blk == 64)
    if has_bp_tail:
        k_tail, toks_per_blk = compute_bp_tail_layout(block_size, ss, D)
        has_bp_tail = k_tail > 0 and toks_per_blk > 0
    else:
        k_tail, toks_per_blk = 0, 1

    has_paged_tail = (
        (not has_bp_tail)
        and exact_tail_k is not None
        and exact_tail_v is not None
        and exact_tail_k.ndim == 1
        and exact_tail_k.dtype == torch.uint64
    )
    has_exact_tail = has_bp_tail or (
        exact_tail_k is not None
        and exact_tail_v is not None
        and tail_owner_blk is not None
        and tail_valid_sub is not None
        and sub_blk == 64
        and (
            tail_owner_blk.shape[0] > 0 if has_paged_tail else exact_tail_k.shape[0] > 0
        )
    )
    if has_bp_tail and tail_blk_table is not None:
        tk_ptr = kv_cache.view(torch.bfloat16)
        tv_ptr = tail_blk_table.to(torch.int32).contiguous()
        tob_ptr = sl
        tvs_ptr = sl
        has_slot_ids = False
        ts_ptr = sl
        tail_slots = 1
        t_stride_s = (block_size * Hk * ss) // 2
        t_stride_t = 2 * Hk * D
        t_stride_h = D
        stride_tbt = tv_ptr.stride(0)
        max_tbt_idx = max(0, k_tail - 1)
    elif (
        has_exact_tail
        and exact_tail_k is not None
        and exact_tail_v is not None
        and tail_owner_blk is not None
        and tail_valid_sub is not None
    ):
        tk_ptr = exact_tail_k
        tv_ptr = exact_tail_v
        tob_ptr = tail_owner_blk
        tvs_ptr = tail_valid_sub
        has_slot_ids = tail_slot_ids is not None
        ts_ptr = (
            tail_slot_ids.to(torch.int32).contiguous()
            if tail_slot_ids is not None
            else sl
        )
        tail_slots = (
            tail_owner_blk.shape[0] if has_paged_tail else exact_tail_k.shape[0]
        )
        t_stride_s = (64 * Hk * D) if has_paged_tail else tk_ptr.stride(0)
        t_stride_t = (Hk * D) if has_paged_tail else tk_ptr.stride(1)
        t_stride_h = D if has_paged_tail else tk_ptr.stride(2)
        stride_tbt = 8
        max_tbt_idx = 7
    else:
        tk_ptr = q_rot
        tv_ptr = q_rot
        tob_ptr = sl
        tvs_ptr = sl
        has_slot_ids = False
        ts_ptr = sl
        tail_slots = 1
        t_stride_s = 0
        t_stride_t = 0
        t_stride_h = 0
        stride_tbt = 8
        max_tbt_idx = 7

    kernel[(B * num_m_tiles, Hk, ns)](
        q_rot,
        kv_sub4d,
        bt,
        sl,
        cb_k,
        cb_v,
        sk_ptr,
        sv_ptr,
        b2s_ptr,
        tk_ptr,
        tv_ptr,
        tob_ptr,
        tvs_ptr,
        ts_ptr,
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
        sk_ptr.stride(0) if (has_exact_sinks and sk_ptr is not None) else 0,
        sk_ptr.stride(1) if (has_exact_sinks and sk_ptr is not None) else 0,
        sk_ptr.stride(2) if (has_exact_sinks and sk_ptr is not None) else 0,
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
        NUM_SPLITS=ns,
        SLIDING_WINDOW=sw,
        TILE_T=tile_t,
        HAS_EXACT_SINKS=has_exact_sinks,
        HAS_EXACT_TAIL=has_exact_tail,
        TAIL_SLOTS=tail_slots,
        HAS_SLOT_IDS=has_slot_ids,
        HAS_PAGED_TAIL=has_paged_tail,
        HAS_BP_TAIL=has_bp_tail,
        TOKS_PER_BLK=toks_per_blk,
        STRIDE_TBT=stride_tbt,
        HK_CONST=Hk,
        MAX_TBT_IDX=max_tbt_idx,
        num_warps=n_warps,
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
            0,
            mo_flat.stride(0),
            mo_flat.stride(1),
            mo_flat.stride(2),
            0,
            ml_flat.stride(0),
            ml_flat.stride(1),
            0,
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
            all_lse = torch.cat([mid_lse, sink_lse], dim=-1)
            probs = torch.softmax(all_lse, dim=-1)[..., :ns]
        else:
            probs = torch.softmax(mid_lse, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0)
        out_rot = torch.sum(mid_o * probs.unsqueeze(-1), dim=3)
    return torch.matmul(out_rot, R_v.T).to(out_dtype)


def manifold_paged_verify_attention(
    query: torch.Tensor,  # (q_len, Hq, D)
    kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, slot_size) uint8
    block_table_row: torch.Tensor,  # (max_num_blocks,) int32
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
    q_len, Hq, D = query.shape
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
    bt = block_table_row.unsqueeze(0)
    sl = (
        seq_len_tensor
        if seq_len_tensor is not None
        else torch.tensor([kv_len], device=query.device, dtype=torch.int32)
    )
    out = _launch_splitk(
        q_rot=q_rot,
        kv_cache=kv_cache,
        block_table=bt,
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
    )
    return out.squeeze(0)


def manifold_paged_decode_attention(
    query: torch.Tensor,  # (B, Hq, D)
    kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, slot_size) uint8
    block_table: torch.Tensor,  # (B, max_num_blocks) int32
    seq_lens: torch.Tensor,  # (B,) int32
    R_mat: torch.Tensor,  # (D, D) orthonormal RHT matrix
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
    exact_tail_k: torch.Tensor | None = None,
    exact_tail_v: torch.Tensor | None = None,
    tail_owner_blk: torch.Tensor | None = None,
    tail_valid_sub: torch.Tensor | None = None,
    tail_slot_ids: torch.Tensor | None = None,
    tail_blk_table: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused planar head-major split-K FlashDecoding for ManifoldKV-v2."""
    B, Hq, D = query.shape
    Hk = kv_cache.shape[2]
    num_kv_groups = Hq // Hk
    block_size = kv_cache.shape[1]
    sw = (
        int(sliding_window)
        if (sliding_window is not None and sliding_window > 0)
        else 0
    )

    on_gpu = query.is_cuda or getattr(query, "is_xpu", False)
    if (
        HAVE_TRITON
        and on_gpu
        and (D & (D - 1)) == 0
        and preset.k_bits == preset.v_bits
        and (block_size % 16 == 0)
        and D >= 64
    ):
        R_v = R_mat.to(device=query.device, dtype=torch.float32)
        R_q = (
            R_q_mat.to(device=query.device, dtype=torch.float32)
            if R_q_mat is not None
            else R_v
        )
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
            exact_tail_k=exact_tail_k,
            exact_tail_v=exact_tail_v,
            tail_owner_blk=tail_owner_blk,
            tail_valid_sub=tail_valid_sub,
            tail_slot_ids=tail_slot_ids,
            tail_blk_table=tail_blk_table,
        ).squeeze(1)
        if out is not None:
            out.copy_(res)
            return out
        return res

    # Exact CPU / PyTorch reference fallback (runs directly in rotated space for R_q
    # parity!)
    R_v = R_mat.to(device=query.device, dtype=torch.float32)
    R_q = (
        R_q_mat.to(device=query.device, dtype=torch.float32)
        if R_q_mat is not None
        else R_v
    )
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
    has_tail_cpu = (
        exact_tail_k is not None
        and exact_tail_v is not None
        and tail_owner_blk is not None
        and tail_valid_sub is not None
        and dc_subblock_size(block_size) == 64
    )
    res = torch.zeros((B, Hq, D), device=query.device, dtype=query.dtype)
    for b in range(B):
        kb, vb = ks[b], vs[b]
        L = kb.shape[0]
        if L == 0:
            continue
        if (
            has_tail_cpu
            and exact_tail_k is not None
            and exact_tail_v is not None
            and tail_owner_blk is not None
            and tail_valid_sub is not None
            and (L & 63) != 0
        ):
            cur_sub = (L - 1) // 64
            t_phys_blk = int(block_table[b, (L - 1) // block_size].item())
            t_sl = (
                int(tail_slot_ids[b].item())
                if tail_slot_ids is not None
                else (t_phys_blk % exact_tail_k.shape[0])
            )
            if (
                0 <= t_sl < exact_tail_k.shape[0]
                and int(tail_owner_blk[t_sl].item()) == t_phys_blk
                and int(tail_valid_sub[t_sl].item()) == cur_sub
            ):
                t_start = cur_sub * 64
                t_rem = L - t_start
                kb = kb.clone()
                vb = vb.clone()
                # Preserve exact sinks 0..3 when cur_sub == 0
                c0 = (
                    4
                    if (cur_sub == 0 and exact_sink_k is not None and sinks is None)
                    else 0
                )
                if t_rem > c0:
                    kb[t_start + c0 : L] = exact_tail_k[t_sl, c0:t_rem].float()
                    vb[t_start + c0 : L] = exact_tail_v[t_sl, c0:t_rem].float()
        if sw > 0 and sw < L:
            kb = kb[-sw:]
            vb = vb[-sw:]
        kh = kb.transpose(0, 1).repeat_interleave(num_kv_groups, dim=0)
        vh = vb.transpose(0, 1).repeat_interleave(num_kv_groups, dim=0)
        qb = torch.matmul(query[b].float(), R_q).unsqueeze(1)
        logits = torch.bmm(qb, kh.transpose(1, 2)).squeeze(1) * scale
        if sinks is not None:
            sink_col = sinks.to(device=query.device, dtype=torch.float32).view(Hq, 1)
            probs = F.softmax(torch.cat([logits, sink_col], dim=-1), dim=-1)[:, :-1]
        else:
            probs = F.softmax(logits, dim=-1)
        ob_rot = torch.bmm(probs.unsqueeze(1), vh).squeeze(1)
        res[b] = torch.matmul(ob_rot, R_v.T.contiguous()).to(query.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res
