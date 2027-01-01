# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile-time scratch arena layout for the SM90 Qwen4-35B-A3B monokernel.

Pure Python (no GPU / CuTe-DSL import) so it is fast and unit-testable on CPU.
All regions are 128-byte aligned to avoid false sharing across L2 cache lines.
"""

from dataclasses import dataclass

from .config import (
    GDN_HV,
    GDN_QKVZ,
    GDN_VAL_DIM,
    HC,
    HC_DIM,
    HC_LOWRANK,
    HIDDEN,
    MAX_T,
    MOE_INTER,
    N_EXPERTS,
    TOPK,
)

ALIGN_BYTES = 128


def align_up(n: int, align: int = ALIGN_BYTES) -> int:
    return (n + align - 1) // align * align


@dataclass(frozen=True)
class ScratchLayout:
    """Byte offsets into a single contiguous uint8 scratch buffer on GPU."""

    # Multi-stream HC hidden state [T, 8192] bf16 (ping/pong or in-place)
    h_off: int
    # Normalized multi-stream HC state [T, 8192] bf16
    xn_off: int
    # HC low-rank SiLU activation [T, 256] bf16
    low_off: int
    # HC injection logits [T, 4] bf16
    inj_off: int
    # Sublayer input [T, 2048] bf16
    blk_in_off: int
    # Sublayer output [T, 2048] bf16
    blk_out_off: int
    # GDN projections: qkvz [T, 12288] bf16, ba [T, 64] bf16, core out [T, 4096] bf16
    qkvz_off: int
    ba_off: int
    gdn_out_off: int
    # MoE router logits [T, 256] f32, shared gate [T] f32
    router_logits_off: int
    shared_gate_off: int
    # MoE routing plan:
    #   topk_ids [T, 8] i32, topk_weights [T, 8] f32
    #   unique_experts [MAX_SLOTS] i32, num_unique [1] i32
    #   slot_row_mask [MAX_SLOTS] u32 (bit t set iff token t routes to this expert)
    #   slot_row_weight [MAX_SLOTS, T] f32 (routing weight for (slot, token))
    topk_ids_off: int
    topk_weights_off: int
    unique_experts_off: int
    num_unique_off: int
    slot_row_mask_off: int
    slot_row_weight_off: int
    # MoE FC1 intermediate (SiLU(gate)*up) [MAX_ACTIVE_PAIRS, 512] bf16
    # Wait: storing [T, TOPK + 1, 512] bf16 is tiny!
    # At T=16: 16 * 9 * 512 * 2B = 144 KB (fits 100% in L2!).
    moe_mid_off: int
    # MoE FP32 output accumulator [T, 2048] f32 (deterministic FP32 reduction)
    moe_acc_off: int
    # Total scratch bytes
    total_bytes: int


def compute_scratch_layout(max_tokens: int = MAX_T) -> ScratchLayout:
    max_slots = min(max_tokens * TOPK, N_EXPERTS) + 1  # +1 for shared expert
    off = 0

    def alloc(nbytes: int) -> int:
        nonlocal off
        start = off
        off = align_up(off + nbytes)
        return start

    h_off = alloc(max_tokens * HC_DIM * 2)
    xn_off = alloc(max_tokens * HC_DIM * 2)
    # HC low-rank activation: BF16 [T, 256] for M < 4, or FP32 Split-K accum [T, 260]
    # (low_256 + inj_4) for M >= 4 Tensor Core `stage_hc_down_silu`
    low_off = alloc(max_tokens * (HC_LOWRANK + HC) * 4)
    inj_off = alloc(max_tokens * HC * 2)
    blk_in_off = alloc(max_tokens * HIDDEN * 2)
    blk_out_off = alloc(max_tokens * HIDDEN * 2)
    qkvz_off = alloc(max_tokens * GDN_QKVZ * 2)
    ba_off = alloc(max_tokens * 2 * GDN_HV * 2)
    gdn_out_off = alloc(max_tokens * GDN_VAL_DIM * 2)
    router_logits_off = alloc(max_tokens * N_EXPERTS * 4)
    shared_gate_off = alloc(max_tokens * 4)
    topk_ids_off = alloc(max_tokens * TOPK * 4)
    topk_weights_off = alloc(max_tokens * TOPK * 4)
    unique_experts_off = alloc(max_slots * 4)
    num_unique_off = alloc(4)
    slot_row_mask_off = alloc(max_slots * 4)
    slot_row_weight_off = alloc(max_slots * max_tokens * 4)
    # Indexed by (slot * max_tokens + t) -> [max_slots * T, 512] bf16 (L2-resident)
    moe_mid_off = alloc(max_slots * max_tokens * MOE_INTER * 2)
    moe_acc_off = alloc(max_tokens * HIDDEN * 4)

    return ScratchLayout(
        h_off=h_off,
        xn_off=xn_off,
        low_off=low_off,
        inj_off=inj_off,
        blk_in_off=blk_in_off,
        blk_out_off=blk_out_off,
        qkvz_off=qkvz_off,
        ba_off=ba_off,
        gdn_out_off=gdn_out_off,
        router_logits_off=router_logits_off,
        shared_gate_off=shared_gate_off,
        topk_ids_off=topk_ids_off,
        topk_weights_off=topk_weights_off,
        unique_experts_off=unique_experts_off,
        num_unique_off=num_unique_off,
        slot_row_mask_off=slot_row_mask_off,
        slot_row_weight_off=slot_row_weight_off,
        moe_mid_off=moe_mid_off,
        moe_acc_off=moe_acc_off,
        total_bytes=off,
    )
