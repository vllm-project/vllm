# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multi-layer persistent SM90 CuTe-DSL monokernel for Qwen4-35B-A3B.

Composes the HyperConnection, Gated DeltaNet, and Low-Row MoE stages into a
single persistent `grid=(num_blocks, 1, 1), block=(512, 1, 1)` launch that runs:
  - optional leading QSA tail: `mlp_hc.combine_and_mix -> MoE` (`lead_moe=True`)
  - `n_gdn` consecutive GDN layers (dynamic loop over pointer table, each running
    `attn_hc -> GDN -> mlp_hc -> MoE`)
  - optional trailing QSA head: `attn_hc.combine_and_mix` (`trail_mix=True`), OR
    optional model-level `final_mix` (`final_mix=True`).

All stages communicate strictly through the L2-resident scratch arena using our
zero-reset, CUDA-graph-safe monotonic acquire/release grid barrier with hardware
deadline guard.
"""

import cutlass
import cutlass.cute as cute
from cuda.bindings.driver import CUstream
from cutlass import Float32, Int32, Int64, Uint64

from .config import HIDDEN, THREADS
from .layout import compute_scratch_layout
from .stages.gdn import run_gdn_stage, stage_gdn_out_proj
from .stages.hc import run_hc_stage
from .stages.lm_head import stage_lm_head, stage_lm_head_argmax
from .stages.moe import run_moe_stage, stage_moe_p2p_acc_to_bf16
from .stages.mtp_pre import (
    stage_mtp_fc_gather_p2p,
    stage_mtp_fc_proj,
    stage_mtp_pre_fc_norm,
)
from .stages.qsa_proj import stage_qsa_qkv_proj
from .sync import (
    P2P_PAYLOAD_OFF,
    P2P_SLOT_BYTES,
    barrier_init,
    grid_barrier,
    ld_global_i64,
    p2p_barrier_init,
    p2p_sync_all_ranks,
)

# Pointer table row layout (33 x int64 = 264 bytes per layer row):
#   0..2   : attn_hc (norm_w, w_down, w_up)
#   3..11  : gdn (qkvz, ba, conv_w, a_log, dt_bias, norm_w, w_out, conv_s, ssm_s)
#   12..14 : mlp_hc  (norm_w, w_down, w_up)
#   15..20 : moe     (w_gate, w_sh_gate, w13, w2, w_sh13, w_sh2)
#   21     : gdn     sidx_addr (per-KV-group state_indices buffer pointer)
#   22..24 : fp8     gdn weight scales (s_qkvz, s_ba, s_gdn_out)
#   25..28 : fp8     moe weight scales (s_w13, s_w2, s_sh13, s_sh2)
#   29..32 : qsa     projections + scales (w_qsa_qkv, s_qsa_qkv, w_qsa_o, s_qsa_o)
PTRS_PER_LAYER = 33
PTR_ROW_BYTES = PTRS_PER_LAYER * 8


def build_mono_launcher(
    *,
    nreq: int,
    ntok: int,
    num_blocks: int,
    min_blocks_per_mp: int,
    lead_moe: bool,
    lead_combine: bool,
    trail_mix: bool,
    final_mix: bool,
    conv_slot_stride: int,
    conv_ch_stride: int,
    conv_win_stride: int,
    ssm_slot_stride: int,
    sidx_row_stride: int,
    ssm_bf16: bool,
    gate_sigmoid: bool,
    tp_size: int = 1,
    fp8_mode: int = 0,
    lead_qsa_o: bool = False,
    lead_unit_inj: bool = False,
    trail_qsa_qkv: bool = False,
    qsa_qkv_dim: int = 0,
    has_gdn: bool = True,
    fuse_lm_head: bool = False,
    lm_head_vocab: int = 0,
    lm_head_fp8_mode: int = 0,
    lm_head_argmax: bool = False,
    lead_mtp_pre: bool = False,
    mtp_fc_fp8_mode: int = 0,
    w13_layout: int = 0,
):
    """Build and return a `@cute.jit` launcher for one specialized launch topology."""
    num_tokens = nreq * ntok
    is_spec = ntok > 1
    use_p2p = tp_size > 1
    lay = compute_scratch_layout(num_tokens)

    @cute.kernel
    def qwen4_sm90_mono_kernel(
        h_in_addr: Int64,  # [M, 8192] bf16 input multi-stream state
        h_out_addr: Int64,  # [M, 8192] bf16 output multi-stream state
        blk_in_ext_addr: Int64,  # [M, 2048] bf16: QSA attn_out when lead_moe
        inj_in_ext_addr: Int64,  # [M, 4] bf16: QSA attn_hc inj when lead_moe
        blk_out_ext_addr: Int64,  # [M, 2048] bf16: next QSA/final/MoE out
        inj_out_ext_addr: Int64,  # [M, 4] bf16: pending injection out
        ptrs_addr: Int64,  # int64[num_rows, 22] per-layer weight + state pointers
        n_gdn: Int32,  # number of consecutive GDN layers in this launch
        sidx_addr: Int64,  # int32[nreq, sidx_row_stride] GDN state indices
        nacc_addr: Int64,  # int32[nreq] num_accepted_tokens (spec decode)
        scratch_addr: Int64,  # uint8 scratch arena
        sync_addr: Int64,  # uint64[4] monotonic barrier state
        peer_bases_addr: Int64,  # int64[tp_size] symmetric NVLink P2P bases (TP>1)
        tp_rank: Int32,  # local TP rank (0..tp_size-1)
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        allocator = cutlass.memory.SmemAllocator()
        # 2048 floats (8 KB) + 512 ints (2 KB) = 10 KB SMEM/CTA (fits 2 CTAs/SM easily!)
        smem_f32 = allocator.allocate_tensor(
            Float32, cute.make_layout((2048,)), byte_alignment=16
        )
        smem_i32 = allocator.allocate_tensor(
            Int32, cute.make_layout((512,)), byte_alignment=16
        )

        # Scratch sub-buffer addresses
        xn_addr = scratch_addr + Int64(lay.xn_off)
        low_addr = scratch_addr + Int64(lay.low_off)
        inj_sc_addr = scratch_addr + Int64(lay.inj_off)
        blk_in_sc = scratch_addr + Int64(lay.blk_in_off)
        blk_out_sc = scratch_addr + Int64(lay.blk_out_off)
        qkvz_addr = scratch_addr + Int64(lay.qkvz_off)
        ba_addr = scratch_addr + Int64(lay.ba_off)
        gdn_out_addr = scratch_addr + Int64(lay.gdn_out_off)
        router_logits_addr = scratch_addr + Int64(lay.router_logits_off)
        shared_gate_addr = scratch_addr + Int64(lay.shared_gate_off)
        unique_experts_addr = scratch_addr + Int64(lay.unique_experts_off)
        num_unique_addr = scratch_addr + Int64(lay.num_unique_off)
        slot_row_mask_addr = scratch_addr + Int64(lay.slot_row_mask_off)
        slot_row_weight_addr = scratch_addr + Int64(lay.slot_row_weight_off)
        moe_mid_addr = scratch_addr + Int64(lay.moe_mid_off)
        moe_acc_addr = scratch_addr + Int64(lay.moe_acc_off)

        phase = barrier_init(sync_addr)
        p2p_phase = Uint64(0)
        my_p2p_base = Int64(0)
        if cutlass.const_expr(use_p2p):
            p2p_phase = p2p_barrier_init(peer_bases_addr, tp_rank)
            my_p2p_base = ld_global_i64(peer_bases_addr + Int64(tp_rank) * Int64(8))

        row_idx = Int32(0)
        cur_h = h_in_addr
        p = ptrs_addr
        moe_dst = blk_out_sc
        src_blk = blk_out_sc
        mlp_inj_dst = inj_sc_addr
        last_slot_off = Int64(P2P_PAYLOAD_OFF)
        gdn_slot_off = Int64(P2P_PAYLOAD_OFF)
        moe_acc_target = moe_acc_addr
        gdn_out_target = blk_out_sc

        # Fuse FP32 `moe_acc` directly into the next HC stage whenever this launch
        # ends with `trail_mix` or `final_mix` (all 11 launches in Qwen4-35B-A3B!),
        # eliminating 40 `stage_moe_acc_to_bf16` passes and 40 grid barriers.
        fuse_moe_f32: cutlass.Constexpr[bool] = trail_mix or final_mix

        # ------------------------------------------------------------------
        # 1. Optional leading QSA tail: [qsa.o_proj -> P2P] -> mlp_hc -> MoE
        # ------------------------------------------------------------------
        if cutlass.const_expr(lead_moe):
            p = ptrs_addr
            if cutlass.const_expr(lead_qsa_o):
                o_slot_off = Int64(P2P_PAYLOAD_OFF) + Int64(
                    Int32(p2p_phase & Uint64(3))
                ) * Int64(P2P_SLOT_BYTES)
                o_out_target = (
                    my_p2p_base + o_slot_off
                    if cutlass.const_expr(use_p2p)
                    else blk_out_sc
                )
                stage_gdn_out_proj(
                    blk_in_ext_addr,
                    ld_global_i64(p + Int64(31 * 8)),
                    o_out_target,
                    smem_f32,
                    bidx,
                    tidx,
                    num_tokens,
                    num_blocks,
                    tp_size,
                    ld_global_i64(p + Int64(32 * 8)),
                    fp8_mode,
                )
                if cutlass.const_expr(use_p2p):
                    phase, p2p_phase = p2p_sync_all_ranks(
                        sync_addr,
                        phase,
                        peer_bases_addr,
                        tp_rank,
                        p2p_phase,
                        tp_size,
                        num_blocks,
                        bidx,
                        tidx,
                    )
                else:
                    phase = grid_barrier(sync_addr, phase, num_blocks, bidx, tidx)
                phase = run_hc_stage(
                    cur_h,
                    h_out_addr,
                    blk_out_sc,
                    inj_in_ext_addr,
                    ld_global_i64(p + Int64(12 * 8)),
                    ld_global_i64(p + Int64(13 * 8)),
                    ld_global_i64(p + Int64(14 * 8)),
                    xn_addr,
                    low_addr,
                    inj_sc_addr,
                    blk_in_sc,
                    sync_addr,
                    phase,
                    smem_f32,
                    bidx,
                    tidx,
                    num_tokens,
                    num_blocks,
                    True,
                    True,
                    True,
                    False,
                    tp_size,
                    use_p2p,
                    peer_bases_addr,
                    o_slot_off,
                )
            else:
                phase = run_hc_stage(
                    cur_h,
                    h_out_addr,
                    blk_in_ext_addr,
                    inj_in_ext_addr,
                    ld_global_i64(p + Int64(12 * 8)),
                    ld_global_i64(p + Int64(13 * 8)),
                    ld_global_i64(p + Int64(14 * 8)),
                    xn_addr,
                    low_addr,
                    inj_sc_addr,
                    blk_in_sc,
                    sync_addr,
                    phase,
                    smem_f32,
                    bidx,
                    tidx,
                    num_tokens,
                    num_blocks,
                    True,
                    True,
                    True,
                    False,
                    tp_size,
                    False,
                    peer_bases_addr,
                    last_slot_off,
                )
            phase = grid_barrier(sync_addr, phase, num_blocks, bidx, tidx)

            moe_dst = blk_out_sc
            if cutlass.const_expr(not fuse_moe_f32) and (n_gdn == Int32(0)):
                moe_dst = blk_out_ext_addr

            last_slot_off = Int64(P2P_PAYLOAD_OFF) + Int64(
                Int32(p2p_phase & Uint64(3))
            ) * Int64(P2P_SLOT_BYTES)
            moe_acc_target = (
                my_p2p_base + last_slot_off
                if cutlass.const_expr(use_p2p)
                else moe_acc_addr
            )

            phase = run_moe_stage(
                blk_in_sc,
                ld_global_i64(p + Int64(15 * 8)),
                ld_global_i64(p + Int64(16 * 8)),
                ld_global_i64(p + Int64(17 * 8)),
                ld_global_i64(p + Int64(18 * 8)),
                ld_global_i64(p + Int64(19 * 8)),
                ld_global_i64(p + Int64(20 * 8)),
                router_logits_addr,
                shared_gate_addr,
                unique_experts_addr,
                num_unique_addr,
                slot_row_mask_addr,
                slot_row_weight_addr,
                moe_mid_addr,
                moe_acc_target,
                moe_dst,
                sync_addr,
                phase,
                smem_f32,
                smem_i32,
                bidx,
                tidx,
                num_tokens,
                num_blocks,
                not fuse_moe_f32 and not use_p2p,
                tp_size,
                ld_global_i64(p + Int64(25 * 8)),
                ld_global_i64(p + Int64(26 * 8)),
                ld_global_i64(p + Int64(27 * 8)),
                ld_global_i64(p + Int64(28 * 8)),
                fp8_mode,
                w13_layout,
            )
            cur_h = h_out_addr
            row_idx = Int32(1)
            if (n_gdn > Int32(0)) or cutlass.const_expr(trail_mix or final_mix):
                if cutlass.const_expr(use_p2p):
                    phase, p2p_phase = p2p_sync_all_ranks(
                        sync_addr,
                        phase,
                        peer_bases_addr,
                        tp_rank,
                        p2p_phase,
                        tp_size,
                        num_blocks,
                        bidx,
                        tidx,
                    )
                else:
                    phase = grid_barrier(sync_addr, phase, num_blocks, bidx, tidx)
            elif cutlass.const_expr(use_p2p):
                phase, p2p_phase = p2p_sync_all_ranks(
                    sync_addr,
                    phase,
                    peer_bases_addr,
                    tp_rank,
                    p2p_phase,
                    tp_size,
                    num_blocks,
                    bidx,
                    tidx,
                )
                stage_moe_p2p_acc_to_bf16(
                    peer_bases_addr,
                    last_slot_off,
                    moe_dst,
                    bidx,
                    tidx,
                    num_tokens,
                    num_blocks,
                    tp_size,
                )

        # ------------------------------------------------------------------
        # 2. Consecutive GDN layers (dynamic loop: 0..n_gdn-1)
        # ------------------------------------------------------------------
        if cutlass.const_expr(has_gdn):
            g = Int32(0)
            while g < n_gdn:
                p = ptrs_addr + Int64(row_idx) * Int64(PTR_ROW_BYTES)

                if (g == Int32(0)) and cutlass.const_expr(
                    (not lead_moe) and (not lead_combine)
                ):
                    phase = run_hc_stage(
                        cur_h,
                        h_out_addr,
                        blk_out_sc,
                        inj_sc_addr,
                        ld_global_i64(p + Int64(0 * 8)),
                        ld_global_i64(p + Int64(1 * 8)),
                        ld_global_i64(p + Int64(2 * 8)),
                        xn_addr,
                        low_addr,
                        inj_sc_addr,
                        blk_in_sc,
                        sync_addr,
                        phase,
                        smem_f32,
                        bidx,
                        tidx,
                        num_tokens,
                        num_blocks,
                        False,
                        False,
                        True,
                        False,
                        tp_size,
                        False,
                        peer_bases_addr,
                        last_slot_off,
                    )
                elif (g == Int32(0)) and cutlass.const_expr(
                    (not lead_moe) and lead_combine
                ):
                    phase = run_hc_stage(
                        cur_h,
                        h_out_addr,
                        blk_in_ext_addr,
                        inj_in_ext_addr,
                        ld_global_i64(p + Int64(0 * 8)),
                        ld_global_i64(p + Int64(1 * 8)),
                        ld_global_i64(p + Int64(2 * 8)),
                        xn_addr,
                        low_addr,
                        inj_sc_addr,
                        blk_in_sc,
                        sync_addr,
                        phase,
                        smem_f32,
                        bidx,
                        tidx,
                        num_tokens,
                        num_blocks,
                        True,
                        True,
                        True,
                        False,
                        tp_size,
                        False,
                        peer_bases_addr,
                        last_slot_off,
                    )
                else:
                    src_blk = (
                        moe_acc_addr if cutlass.const_expr(fuse_moe_f32) else blk_out_sc
                    )
                    phase = run_hc_stage(
                        cur_h,
                        h_out_addr,
                        src_blk,
                        inj_sc_addr,
                        ld_global_i64(p + Int64(0 * 8)),
                        ld_global_i64(p + Int64(1 * 8)),
                        ld_global_i64(p + Int64(2 * 8)),
                        xn_addr,
                        low_addr,
                        inj_sc_addr,
                        blk_in_sc,
                        sync_addr,
                        phase,
                        smem_f32,
                        bidx,
                        tidx,
                        num_tokens,
                        num_blocks,
                        True,
                        True,
                        True,
                        fuse_moe_f32 or use_p2p,
                        tp_size,
                        use_p2p,
                        peer_bases_addr,
                        last_slot_off,
                    )
                cur_h = h_out_addr
                phase = grid_barrier(sync_addr, phase, num_blocks, bidx, tidx)

                # GDN attention (writes partial BF16 into P2P ring slot when TP > 1)
                gdn_slot_off = Int64(P2P_PAYLOAD_OFF) + Int64(
                    Int32(p2p_phase & Uint64(3))
                ) * Int64(P2P_SLOT_BYTES)
                gdn_out_target = (
                    my_p2p_base + gdn_slot_off
                    if cutlass.const_expr(use_p2p)
                    else blk_out_sc
                )
                phase = run_gdn_stage(
                    blk_in_sc,
                    ld_global_i64(p + Int64(3 * 8)),
                    ld_global_i64(p + Int64(4 * 8)),
                    ld_global_i64(p + Int64(5 * 8)),
                    ld_global_i64(p + Int64(6 * 8)),
                    ld_global_i64(p + Int64(7 * 8)),
                    ld_global_i64(p + Int64(8 * 8)),
                    ld_global_i64(p + Int64(9 * 8)),
                    ld_global_i64(p + Int64(10 * 8)),
                    ld_global_i64(p + Int64(11 * 8)),
                    ld_global_i64(p + Int64(21 * 8)),
                    nacc_addr,
                    qkvz_addr,
                    ba_addr,
                    gdn_out_addr,
                    gdn_out_target,
                    sync_addr,
                    phase,
                    smem_f32,
                    bidx,
                    tidx,
                    nreq,
                    ntok,
                    num_blocks,
                    conv_slot_stride,
                    conv_ch_stride,
                    conv_win_stride,
                    ssm_slot_stride,
                    sidx_row_stride,
                    ssm_bf16,
                    is_spec,
                    gate_sigmoid,
                    tp_size,
                    ld_global_i64(p + Int64(22 * 8)),
                    ld_global_i64(p + Int64(23 * 8)),
                    ld_global_i64(p + Int64(24 * 8)),
                    fp8_mode,
                )
                if cutlass.const_expr(use_p2p):
                    phase, p2p_phase = p2p_sync_all_ranks(
                        sync_addr,
                        phase,
                        peer_bases_addr,
                        tp_rank,
                        p2p_phase,
                        tp_size,
                        num_blocks,
                        bidx,
                        tidx,
                    )
                else:
                    phase = grid_barrier(sync_addr, phase, num_blocks, bidx, tidx)

                # MLP HC combine_and_mix (fuses NVLink P2P AllReduce of GDN out_proj)
                is_last_no_tail = (g + Int32(1) == n_gdn) and cutlass.const_expr(
                    not fuse_moe_f32
                )
                mlp_inj_dst = inj_out_ext_addr if is_last_no_tail else inj_sc_addr
                phase = run_hc_stage(
                    cur_h,
                    h_out_addr,
                    blk_out_sc,
                    inj_sc_addr,
                    ld_global_i64(p + Int64(12 * 8)),
                    ld_global_i64(p + Int64(13 * 8)),
                    ld_global_i64(p + Int64(14 * 8)),
                    xn_addr,
                    low_addr,
                    mlp_inj_dst,
                    blk_in_sc,
                    sync_addr,
                    phase,
                    smem_f32,
                    bidx,
                    tidx,
                    num_tokens,
                    num_blocks,
                    True,
                    True,
                    True,
                    False,
                    tp_size,
                    use_p2p,
                    peer_bases_addr,
                    gdn_slot_off,
                )
                phase = grid_barrier(sync_addr, phase, num_blocks, bidx, tidx)

                # MoE block (accumulates partial FP32 into P2P ring slot when TP > 1)
                moe_dst = blk_out_ext_addr if is_last_no_tail else blk_out_sc
                last_slot_off = Int64(P2P_PAYLOAD_OFF) + Int64(
                    Int32(p2p_phase & Uint64(3))
                ) * Int64(P2P_SLOT_BYTES)
                moe_acc_target = (
                    my_p2p_base + last_slot_off
                    if cutlass.const_expr(use_p2p)
                    else moe_acc_addr
                )
                phase = run_moe_stage(
                    blk_in_sc,
                    ld_global_i64(p + Int64(15 * 8)),
                    ld_global_i64(p + Int64(16 * 8)),
                    ld_global_i64(p + Int64(17 * 8)),
                    ld_global_i64(p + Int64(18 * 8)),
                    ld_global_i64(p + Int64(19 * 8)),
                    ld_global_i64(p + Int64(20 * 8)),
                    router_logits_addr,
                    shared_gate_addr,
                    unique_experts_addr,
                    num_unique_addr,
                    slot_row_mask_addr,
                    slot_row_weight_addr,
                    moe_mid_addr,
                    moe_acc_target,
                    moe_dst,
                    sync_addr,
                    phase,
                    smem_f32,
                    smem_i32,
                    bidx,
                    tidx,
                    num_tokens,
                    num_blocks,
                    not fuse_moe_f32 and not use_p2p,
                    tp_size,
                    ld_global_i64(p + Int64(25 * 8)),
                    ld_global_i64(p + Int64(26 * 8)),
                    ld_global_i64(p + Int64(27 * 8)),
                    ld_global_i64(p + Int64(28 * 8)),
                    fp8_mode,
                    w13_layout,
                )
                g = g + Int32(1)
                row_idx = row_idx + Int32(1)
                if (g < n_gdn) or cutlass.const_expr(trail_mix or final_mix):
                    if cutlass.const_expr(use_p2p):
                        phase, p2p_phase = p2p_sync_all_ranks(
                            sync_addr,
                            phase,
                            peer_bases_addr,
                            tp_rank,
                            p2p_phase,
                            tp_size,
                            num_blocks,
                            bidx,
                            tidx,
                        )
                    else:
                        phase = grid_barrier(sync_addr, phase, num_blocks, bidx, tidx)
                elif cutlass.const_expr(use_p2p):
                    phase, p2p_phase = p2p_sync_all_ranks(
                        sync_addr,
                        phase,
                        peer_bases_addr,
                        tp_rank,
                        p2p_phase,
                        tp_size,
                        num_blocks,
                        bidx,
                        tidx,
                    )
                    stage_moe_p2p_acc_to_bf16(
                        peer_bases_addr,
                        last_slot_off,
                        moe_dst,
                        bidx,
                        tidx,
                        num_tokens,
                        num_blocks,
                        tp_size,
                    )

        # ------------------------------------------------------------------
        # 3. Optional trailing QSA attn_hc [+ qkv_proj] OR model final_mix
        # ------------------------------------------------------------------
        if cutlass.const_expr(trail_mix):
            p = ptrs_addr + Int64(row_idx) * Int64(PTR_ROW_BYTES)
            trail_hc_out = (
                blk_in_sc if cutlass.const_expr(trail_qsa_qkv) else blk_out_ext_addr
            )
            if cutlass.const_expr(lead_unit_inj):
                # Standalone MTP draft opening:
                # Optional fused pre_fc_norms + fc_embedding + fc_hidden (+ P2P gather)
                mtp_h_in = cur_h
                mtp_blk_in = blk_in_ext_addr
                if cutlass.const_expr(lead_mtp_pre):
                    stage_mtp_pre_fc_norm(
                        blk_in_ext_addr,
                        cur_h,
                        ld_global_i64(p + Int64(3 * 8)),
                        ld_global_i64(p + Int64(4 * 8)),
                        blk_in_sc,
                        xn_addr,
                        smem_f32,
                        bidx,
                        tidx,
                        num_tokens,
                        num_blocks,
                    )
                    phase = grid_barrier(sync_addr, phase, num_blocks, bidx, tidx)
                    fc_slot_off = Int64(P2P_PAYLOAD_OFF) + Int64(
                        Int32(p2p_phase & Uint64(3))
                    ) * Int64(P2P_SLOT_BYTES)
                    fc_emb_dst = (
                        my_p2p_base + fc_slot_off
                        if cutlass.const_expr(use_p2p)
                        else blk_out_sc
                    )
                    fc_hid_dst = (
                        my_p2p_base
                        + fc_slot_off
                        + Int64(num_tokens * (HIDDEN // tp_size) * 2)
                        if cutlass.const_expr(use_p2p)
                        else qkvz_addr
                    )
                    stage_mtp_fc_proj(
                        blk_in_sc,
                        xn_addr,
                        ld_global_i64(p + Int64(5 * 8)),
                        ld_global_i64(p + Int64(6 * 8)),
                        fc_emb_dst,
                        fc_hid_dst,
                        smem_f32,
                        bidx,
                        tidx,
                        num_tokens,
                        num_blocks,
                        tp_size,
                        ld_global_i64(p + Int64(22 * 8)),
                        ld_global_i64(p + Int64(23 * 8)),
                        mtp_fc_fp8_mode,
                    )
                    if cutlass.const_expr(use_p2p):
                        phase, p2p_phase = p2p_sync_all_ranks(
                            sync_addr,
                            phase,
                            peer_bases_addr,
                            tp_rank,
                            p2p_phase,
                            tp_size,
                            num_blocks,
                            bidx,
                            tidx,
                        )
                        stage_mtp_fc_gather_p2p(
                            peer_bases_addr,
                            fc_slot_off,
                            blk_out_sc,
                            qkvz_addr,
                            bidx,
                            tidx,
                            num_tokens,
                            num_blocks,
                            tp_size,
                        )
                    phase = grid_barrier(sync_addr, phase, num_blocks, bidx, tidx)
                    mtp_h_in = qkvz_addr
                    mtp_blk_in = blk_out_sc

                # Unit-weight combine(h_in + prev_block_output) -> attn_hc
                phase = run_hc_stage(
                    mtp_h_in,
                    h_out_addr,
                    mtp_blk_in,
                    inj_in_ext_addr,
                    ld_global_i64(p + Int64(0 * 8)),
                    ld_global_i64(p + Int64(1 * 8)),
                    ld_global_i64(p + Int64(2 * 8)),
                    xn_addr,
                    low_addr,
                    inj_out_ext_addr,
                    trail_hc_out,
                    sync_addr,
                    phase,
                    smem_f32,
                    bidx,
                    tidx,
                    num_tokens,
                    num_blocks,
                    True,
                    False,
                    True,
                    False,
                    tp_size,
                    False,
                    peer_bases_addr,
                    last_slot_off,
                )
            else:
                phase = run_hc_stage(
                    cur_h,
                    h_out_addr,
                    moe_acc_addr,
                    inj_sc_addr,
                    ld_global_i64(p + Int64(0 * 8)),
                    ld_global_i64(p + Int64(1 * 8)),
                    ld_global_i64(p + Int64(2 * 8)),
                    xn_addr,
                    low_addr,
                    inj_out_ext_addr,
                    trail_hc_out,
                    sync_addr,
                    phase,
                    smem_f32,
                    bidx,
                    tidx,
                    num_tokens,
                    num_blocks,
                    True,
                    True,
                    True,
                    True,
                    tp_size,
                    use_p2p,
                    peer_bases_addr,
                    last_slot_off,
                )
            if cutlass.const_expr(trail_qsa_qkv):
                phase = grid_barrier(sync_addr, phase, num_blocks, bidx, tidx)
                stage_qsa_qkv_proj(
                    blk_in_sc,
                    ld_global_i64(p + Int64(29 * 8)),
                    blk_out_ext_addr,
                    smem_f32,
                    bidx,
                    tidx,
                    num_tokens,
                    num_blocks,
                    qsa_qkv_dim,
                    ld_global_i64(p + Int64(30 * 8)),
                    fp8_mode,
                )
        elif cutlass.const_expr(final_mix):
            p = ptrs_addr + Int64(row_idx) * Int64(PTR_ROW_BYTES)
            phase = run_hc_stage(
                cur_h,
                h_out_addr,
                moe_acc_addr,
                inj_sc_addr,
                ld_global_i64(p + Int64(0 * 8)),
                ld_global_i64(p + Int64(1 * 8)),
                ld_global_i64(p + Int64(2 * 8)),
                xn_addr,
                low_addr,
                inj_out_ext_addr,
                blk_out_ext_addr,
                sync_addr,
                phase,
                smem_f32,
                bidx,
                tidx,
                num_tokens,
                num_blocks,
                True,
                True,
                False,
                True,
                tp_size,
                use_p2p,
                peer_bases_addr,
                last_slot_off,
            )
            if cutlass.const_expr(fuse_lm_head and lm_head_vocab > 0):
                phase = grid_barrier(sync_addr, phase, num_blocks, bidx, tidx)
                if cutlass.const_expr(lm_head_argmax):
                    phase, p2p_phase = stage_lm_head_argmax(
                        blk_out_ext_addr,
                        ld_global_i64(p + Int64(29 * 8)),
                        ld_global_i64(p + Int64(31 * 8)),
                        moe_mid_addr,
                        ld_global_i64(p + Int64(32 * 8)),
                        sync_addr,
                        phase,
                        smem_f32,
                        bidx,
                        tidx,
                        num_blocks,
                        lm_head_vocab,
                        ld_global_i64(p + Int64(30 * 8)),
                        lm_head_fp8_mode,
                        tp_size,
                        peer_bases_addr,
                        tp_rank,
                        p2p_phase,
                        num_tokens,
                        smem_i32,
                    )
                else:
                    stage_lm_head(
                        blk_out_ext_addr,
                        ld_global_i64(p + Int64(29 * 8)),
                        ld_global_i64(p + Int64(31 * 8)),
                        smem_f32,
                        bidx,
                        tidx,
                        num_blocks,
                        lm_head_vocab,
                        ld_global_i64(p + Int64(30 * 8)),
                        lm_head_fp8_mode,
                        num_tokens,
                    )

    @cute.jit
    def launcher(
        h_in_addr: Int64,
        h_out_addr: Int64,
        blk_in_ext_addr: Int64,
        inj_in_ext_addr: Int64,
        blk_out_ext_addr: Int64,
        inj_out_ext_addr: Int64,
        ptrs_addr: Int64,
        n_gdn: Int32,
        sidx_addr: Int64,
        nacc_addr: Int64,
        scratch_addr: Int64,
        sync_addr: Int64,
        peer_bases_addr: Int64,
        tp_rank: Int32,
        stream: CUstream,
    ):
        qwen4_sm90_mono_kernel(
            h_in_addr,
            h_out_addr,
            blk_in_ext_addr,
            inj_in_ext_addr,
            blk_out_ext_addr,
            inj_out_ext_addr,
            ptrs_addr,
            n_gdn,
            sidx_addr,
            nacc_addr,
            scratch_addr,
            sync_addr,
            peer_bases_addr,
            tp_rank,
        ).launch(
            grid=(num_blocks, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            min_blocks_per_mp=min_blocks_per_mp,
        )

    return launcher
