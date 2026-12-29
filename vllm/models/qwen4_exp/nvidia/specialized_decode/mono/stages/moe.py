# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent SM90 CuTe-DSL Low-Row MoE stage for Qwen4-35B-A3B.

Fuses the ENTIRE MoE block into one persistent multi-CTA stage:
  1. Router GEMM (256 routed + 1 shared gate, K=2048)
  2. Warp-parallel FP32 Softmax + Top-8 + Renormalization + O(M*8) Unique Expert Union
     on CTA 0, overlapped with zeroing L2-resident `moe_acc[M, 2048]` on CTAs 1..N-1
  3. Flat `(slot, row_tile4)` Fused FC1 (gate + up + SiLU(gate) * up) reading vLLM's
     w13_weight IN-PLACE (`32 KB/SM` in flight, `ctz_u32` active-token iteration)
  4. Flat `(slot, col_tile32)` Fused FC2 (down_proj + routing-weight scale + L2
     `red.global.add.f32` accumulation into `moe_acc[M, 2048]`, `32 KB/SM` in flight,
     zero local-memory spills, zero wave-tail imbalance)
  5. Vectorized FP32 `moe_acc` -> BF16 `blk_out` store (can be fused into next HC).

Zero extra memory copies for the 256 routed experts (reads vLLM w13/w2 in place).
"""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, Uint64

from ..config import HIDDEN, MOE_INTER, N_EXPERTS, TOPK
from ..sync import (
    ctz_u32,
    dot8_bf16,
    f32_round_bf16,
    f32_to_bf16_u32,
    f32x2_to_bf16x2,
    grid_barrier,
    ld_global_f32,
    ld_global_i32,
    ld_global_i64,
    ld_global_u32,
    ld_global_v4,
    ld_global_v4_f32,
    ld_global_v4_nc,
    mma_m16n8k16_bf16,
    red_add_global_f32,
    sigmoid_f32,
    silu_f32,
    st_global_f32,
    st_global_i32,
    st_global_u16,
    st_global_u32,
    st_global_v4,
    warp_reduce_sum_f32,
)
from .moe_fp8 import stage_moe_fc1_silu_fp8, stage_moe_fc2_reduce_fp8

SHARED_EID = N_EXPERTS  # 256
W13_EXPERT_BYTES = 2 * MOE_INTER * HIDDEN * 2  # 4,194,304 bytes
W2_EXPERT_BYTES = HIDDEN * MOE_INTER * 2  # 2,097,152 bytes
_ZERO_I64 = Int64(0)


@cute.jit
def _warp_reduce_max_f32(val: Float32) -> Float32:
    for off in cutlass.range_constexpr(5):
        other = cute.arch.shuffle_sync_bfly(val, offset=16 >> off)
        if other > val:
            val = other
    return val


@cute.jit
def _warp_argmax_f32(val: Float32, idx: Int32) -> tuple[Float32, Int32]:
    for off in cutlass.range_constexpr(5):
        step: cutlass.Constexpr[int] = 16 >> off
        o_val = cute.arch.shuffle_sync_bfly(val, offset=step)
        o_idx = cute.arch.shuffle_sync_bfly(idx, offset=step)
        if (o_val > val) or ((o_val == val) and (o_idx < idx)):
            val = o_val
            idx = o_idx
    return val, idx


@cute.jit
def stage_moe_router(
    x_addr: Int64,
    w_gate_addr: Int64,
    w_sh_gate_addr: Int64,
    router_logits_addr: Int64,
    shared_gate_addr: Int64,
    smem_f32: cute.Tensor,
    bidx: Int32,
    tidx: Int32,
    num_tokens: cutlass.Constexpr[int],
    num_blocks: cutlass.Constexpr[int],
) -> None:
    """Compute 256 routed logits + 1 shared-expert sigmoid gate (2 rows/CTA)."""
    sub = tidx >> Int32(8)  # 0 or 1
    sub_tidx = tidx & Int32(255)
    sub_warp = sub_tidx >> Int32(5)  # 0..7
    lane_id = tidx & Int32(31)
    k_byte = Int64(sub_tidx) * Int64(16)

    preload_x: cutlass.Constexpr[bool] = num_tokens <= 8
    x_regs = cute.make_rmem_tensor((num_tokens if preload_x else 1, 4), Uint32)
    if cutlass.const_expr(preload_x):
        for t in cutlass.range_constexpr(num_tokens):
            x0, x1, x2, x3 = ld_global_v4(
                x_addr + Int64(t) * Int64(HIDDEN) * Int64(2) + k_byte
            )
            x_regs[t, 0] = x0
            x_regs[t, 1] = x1
            x_regs[t, 2] = x2
            x_regs[t, 3] = x3

    total_rows: cutlass.Constexpr[int] = N_EXPERTS + 1  # 257
    pair = bidx
    while pair * Int32(2) < Int32(total_rows):
        row = pair * Int32(2) + sub
        active = row < Int32(total_rows)

        if active:
            w_addr = w_sh_gate_addr + k_byte
            if row < Int32(N_EXPERTS):
                w_addr = w_gate_addr + Int64(row) * Int64(HIDDEN) * Int64(2) + k_byte
            w0, w1, w2, w3 = ld_global_v4_nc(w_addr)

            for t in cutlass.range_constexpr(num_tokens):
                if cutlass.const_expr(preload_x):
                    rx0 = x_regs[t, 0]
                    rx1 = x_regs[t, 1]
                    rx2 = x_regs[t, 2]
                    rx3 = x_regs[t, 3]
                else:
                    rx0, rx1, rx2, rx3 = ld_global_v4(
                        x_addr + Int64(t) * Int64(HIDDEN) * Int64(2) + k_byte
                    )
                dot = dot8_bf16(rx0, rx1, rx2, rx3, w0, w1, w2, w3, Float32(0.0))
                dot = warp_reduce_sum_f32(dot)
                if lane_id == Int32(0):
                    smem_f32[
                        (sub * Int32(num_tokens) + Int32(t)) * Int32(8) + sub_warp
                    ] = dot
        cute.arch.sync_threads()

        if tidx < Int32(2 * num_tokens):
            which = tidx // Int32(num_tokens)
            t_idx = tidx % Int32(num_tokens)
            cur_row = pair * Int32(2) + which
            if cur_row < Int32(total_rows):
                base = (which * Int32(num_tokens) + t_idx) * Int32(8)
                tot = Float32(0.0)
                for w in cutlass.range_constexpr(8):
                    tot = tot + smem_f32[base + Int32(w)]
                v = f32_round_bf16(tot)
                if cur_row < Int32(N_EXPERTS):
                    st_global_f32(
                        router_logits_addr
                        + (Int64(t_idx) * Int64(N_EXPERTS) + Int64(cur_row)) * Int64(4),
                        v,
                    )
                else:
                    st_global_f32(
                        shared_gate_addr + Int64(t_idx) * Int64(4),
                        sigmoid_f32(v),
                    )
        cute.arch.sync_threads()
        pair = pair + Int32(num_blocks)


@cute.jit
def stage_moe_topk_and_zero_acc(
    router_logits_addr: Int64,
    shared_gate_addr: Int64,
    unique_experts_addr: Int64,
    num_unique_addr: Int64,
    slot_row_mask_addr: Int64,
    slot_row_weight_addr: Int64,
    moe_acc_addr: Int64,
    smem_f32: cute.Tensor,
    smem_i32: cute.Tensor,
    bidx: Int32,
    tidx: Int32,
    num_tokens: cutlass.Constexpr[int],
    num_blocks: cutlass.Constexpr[int],
) -> None:
    """CTA 0 computes Softmax + Top-8 + Renorm + Unique Expert Union while
    CTAs 1..num_blocks-1 zero `moe_acc[M, 2048]` in parallel (zero extra time!)."""
    if bidx == Int32(0):
        warp_id = tidx >> Int32(5)
        lane_id = tidx & Int32(31)
        neg_inf = Float32(-3.0e38)

        if cutlass.const_expr(num_tokens == 1):
            # M == 1 fast path: 8 routed + 1 shared expert, ZERO SMEM, ZERO sync,
            # ZERO 256-way exp() (renorm(softmax_256)[top8] == softmax_8(raw[top8])).
            if warp_id == Int32(0):
                base_addr = router_logits_addr + Int64(lane_id) * Int64(32)
                v0, v1, v2, v3 = ld_global_v4_f32(base_addr)
                v4, v5, v6, v7 = ld_global_v4_f32(base_addr + Int64(16))

                my_eid = Int32(0)
                my_logit = Float32(0.0)
                base_idx = lane_id * Int32(8)

                for k in cutlass.range_constexpr(TOPK):
                    b_val = neg_inf
                    b_idx = Int32(N_EXPERTS)
                    if v0 > b_val:
                        b_val = v0
                        b_idx = base_idx
                    if v1 > b_val:
                        b_val = v1
                        b_idx = base_idx + Int32(1)
                    if v2 > b_val:
                        b_val = v2
                        b_idx = base_idx + Int32(2)
                    if v3 > b_val:
                        b_val = v3
                        b_idx = base_idx + Int32(3)
                    if v4 > b_val:
                        b_val = v4
                        b_idx = base_idx + Int32(4)
                    if v5 > b_val:
                        b_val = v5
                        b_idx = base_idx + Int32(5)
                    if v6 > b_val:
                        b_val = v6
                        b_idx = base_idx + Int32(6)
                    if v7 > b_val:
                        b_val = v7
                        b_idx = base_idx + Int32(7)

                    win_val, win_idx = _warp_argmax_f32(b_val, b_idx)
                    if (win_idx < Int32(0)) or (win_idx >= Int32(N_EXPERTS)):
                        win_idx = Int32(k)
                        win_val = Float32(0.0)
                    if (win_idx >> Int32(3)) == lane_id:
                        lp = win_idx & Int32(7)
                        if lp == Int32(0):
                            v0 = neg_inf
                        elif lp == Int32(1):
                            v1 = neg_inf
                        elif lp == Int32(2):
                            v2 = neg_inf
                        elif lp == Int32(3):
                            v3 = neg_inf
                        elif lp == Int32(4):
                            v4 = neg_inf
                        elif lp == Int32(5):
                            v5 = neg_inf
                        elif lp == Int32(6):
                            v6 = neg_inf
                        else:
                            v7 = neg_inf
                    if lane_id == Int32(k):
                        my_eid = win_idx
                        my_logit = win_val

                max_logit = cute.arch.shuffle_sync(my_logit, offset=0)
                e_val = (
                    cute.math.exp(my_logit - max_logit)
                    if lane_id < Int32(TOPK)
                    else Float32(0.0)
                )
                w_sum = e_val + cute.arch.shuffle_sync_bfly(e_val, offset=4)
                w_sum = w_sum + cute.arch.shuffle_sync_bfly(w_sum, offset=2)
                w_sum = w_sum + cute.arch.shuffle_sync_bfly(w_sum, offset=1)
                inv_w = (
                    cute.math.rcp(w_sum, approx=False)
                    if w_sum > Float32(0.0)
                    else Float32(0.0)
                )

                if lane_id < Int32(TOPK):
                    st_global_i32(
                        unique_experts_addr + Int64(lane_id) * Int64(4), my_eid
                    )
                    st_global_u32(
                        slot_row_mask_addr + Int64(lane_id) * Int64(4), Uint32(1)
                    )
                    st_global_f32(
                        slot_row_weight_addr + Int64(lane_id) * Int64(4), e_val * inv_w
                    )
                elif lane_id == Int32(TOPK):
                    st_global_i32(
                        unique_experts_addr + Int64(TOPK * 4), Int32(SHARED_EID)
                    )
                    st_global_u32(slot_row_mask_addr + Int64(TOPK * 4), Uint32(1))
                    st_global_f32(
                        slot_row_weight_addr + Int64(TOPK * 4),
                        ld_global_f32(shared_gate_addr),
                    )
                    st_global_i32(num_unique_addr, Int32(TOPK + 1))
        else:
            # smem_i32 layout (512 ints):
            #   [0..127]   : topk_eid[t * 8 + k]
            #   [128..383] : eid_to_slot[0..255] (-1 init)
            #   [384..511] : slot_mask[0..127] (SMEM-resident, zero global RMW!)
            if tidx < Int32(N_EXPERTS):
                smem_i32[Int32(128) + tidx] = Int32(-1)

            if warp_id < Int32(num_tokens):
                t = warp_id
                base_addr = router_logits_addr + (
                    Int64(t) * Int64(N_EXPERTS) + Int64(lane_id) * Int64(8)
                ) * Int64(4)
                v0, v1, v2, v3 = ld_global_v4_f32(base_addr)
                v4, v5, v6, v7 = ld_global_v4_f32(base_addr + Int64(16))

                my_eid = Int32(0)
                my_logit = Float32(0.0)
                base_idx = lane_id * Int32(8)

                for k in cutlass.range_constexpr(TOPK):
                    b_val = neg_inf
                    b_idx = Int32(N_EXPERTS)
                    if v0 > b_val:
                        b_val = v0
                        b_idx = base_idx
                    if v1 > b_val:
                        b_val = v1
                        b_idx = base_idx + Int32(1)
                    if v2 > b_val:
                        b_val = v2
                        b_idx = base_idx + Int32(2)
                    if v3 > b_val:
                        b_val = v3
                        b_idx = base_idx + Int32(3)
                    if v4 > b_val:
                        b_val = v4
                        b_idx = base_idx + Int32(4)
                    if v5 > b_val:
                        b_val = v5
                        b_idx = base_idx + Int32(5)
                    if v6 > b_val:
                        b_val = v6
                        b_idx = base_idx + Int32(6)
                    if v7 > b_val:
                        b_val = v7
                        b_idx = base_idx + Int32(7)

                    win_val, win_idx = _warp_argmax_f32(b_val, b_idx)
                    if (win_idx < Int32(0)) or (win_idx >= Int32(N_EXPERTS)):
                        win_idx = Int32(k)
                        win_val = Float32(0.0)
                    if (win_idx >> Int32(3)) == lane_id:
                        lp = win_idx & Int32(7)
                        if lp == Int32(0):
                            v0 = neg_inf
                        elif lp == Int32(1):
                            v1 = neg_inf
                        elif lp == Int32(2):
                            v2 = neg_inf
                        elif lp == Int32(3):
                            v3 = neg_inf
                        elif lp == Int32(4):
                            v4 = neg_inf
                        elif lp == Int32(5):
                            v5 = neg_inf
                        elif lp == Int32(6):
                            v6 = neg_inf
                        else:
                            v7 = neg_inf
                    if lane_id == Int32(k):
                        my_eid = win_idx
                        my_logit = win_val

                max_logit = cute.arch.shuffle_sync(my_logit, offset=0)
                e_val = (
                    cute.math.exp(my_logit - max_logit)
                    if lane_id < Int32(TOPK)
                    else Float32(0.0)
                )
                w_sum = e_val + cute.arch.shuffle_sync_bfly(e_val, offset=4)
                w_sum = w_sum + cute.arch.shuffle_sync_bfly(w_sum, offset=2)
                w_sum = w_sum + cute.arch.shuffle_sync_bfly(w_sum, offset=1)
                inv_w = (
                    cute.math.rcp(w_sum, approx=False)
                    if w_sum > Float32(0.0)
                    else Float32(0.0)
                )
                if lane_id < Int32(TOPK):
                    smem_i32[t * Int32(TOPK) + lane_id] = my_eid
                    smem_f32[t * Int32(TOPK) + lane_id] = e_val * inv_w

            cute.arch.sync_threads()

            if tidx == Int32(0):
                num_u = Int32(0)
                if cutlass.const_expr(num_tokens <= 8):
                    # 100% SMEM-resident dedup (ZERO global stores in thread-0 loop!):
                    #   smem_i32[0..63]    : topk_eid
                    #   smem_i32[64..127]  : unique_eids[0..63]
                    #   smem_i32[128..383] : eid_to_slot[0..255]
                    #   smem_i32[384..447] : slot_mask[0..63]
                    #   smem_f32[128..639] : slot_w[slot * M + t]
                    for t in cutlass.range_constexpr(num_tokens):
                        for k in cutlass.range_constexpr(TOPK):
                            eid = smem_i32[Int32(t * TOPK + k)]
                            w = smem_f32[Int32(t * TOPK + k)]
                            slot = smem_i32[Int32(128) + eid]
                            if slot < Int32(0):
                                slot = num_u
                                num_u = num_u + Int32(1)
                                smem_i32[Int32(128) + eid] = slot
                                smem_i32[Int32(64) + slot] = eid
                                smem_i32[Int32(384) + slot] = Int32(1 << t)
                            else:
                                smem_i32[Int32(384) + slot] = smem_i32[
                                    Int32(384) + slot
                                ] | Int32(1 << t)
                            smem_f32[
                                Int32(128) + slot * Int32(num_tokens) + Int32(t)
                            ] = w
                    smem_i32[Int32(0)] = num_u
                else:
                    for t in cutlass.range_constexpr(num_tokens):
                        for k in cutlass.range_constexpr(TOPK):
                            eid = smem_i32[Int32(t * TOPK + k)]
                            w = smem_f32[Int32(t * TOPK + k)]
                            slot = smem_i32[Int32(128) + eid]
                            if slot < Int32(0):
                                slot = num_u
                                num_u = num_u + Int32(1)
                                smem_i32[Int32(128) + eid] = slot
                                smem_i32[Int32(384) + slot] = Int32(1 << t)
                                st_global_i32(
                                    unique_experts_addr + Int64(slot) * Int64(4), eid
                                )
                            else:
                                smem_i32[Int32(384) + slot] = smem_i32[
                                    Int32(384) + slot
                                ] | Int32(1 << t)
                            st_global_f32(
                                slot_row_weight_addr
                                + (Int64(slot) * Int64(num_tokens) + Int64(t))
                                * Int64(4),
                                w,
                            )
                    smem_i32[Int32(0)] = num_u
                st_global_i32(num_unique_addr, num_u + Int32(1))
            cute.arch.sync_threads()

            num_routed_u = smem_i32[Int32(0)]
            if cutlass.const_expr(num_tokens <= 8):
                # Parallel coalesced flush of unique_experts, slot_row_mask,
                # shared expert, and all slot_row_weight entries across 512 threads!
                if tidx < num_routed_u:
                    st_global_i32(
                        unique_experts_addr + Int64(tidx) * Int64(4),
                        smem_i32[Int32(64) + tidx],
                    )
                    st_global_u32(
                        slot_row_mask_addr + Int64(tidx) * Int64(4),
                        Uint32(smem_i32[Int32(384) + tidx]),
                    )
                elif tidx == num_routed_u:
                    st_global_i32(
                        unique_experts_addr + Int64(num_routed_u) * Int64(4),
                        Int32(SHARED_EID),
                    )
                    all_mask: cutlass.Constexpr[int] = (1 << num_tokens) - 1
                    st_global_u32(
                        slot_row_mask_addr + Int64(num_routed_u) * Int64(4),
                        Uint32(all_mask),
                    )
                # Flush routed weights (up to 64 * 8 = 512 floats -> 1 parallel step!)
                total_rw = num_routed_u * Int32(num_tokens)
                if tidx < total_rw:
                    s_idx = tidx // Int32(num_tokens)
                    t_idx = tidx % Int32(num_tokens)
                    if ((smem_i32[Int32(384) + s_idx] >> t_idx) & Int32(1)) != Int32(0):
                        st_global_f32(
                            slot_row_weight_addr + Int64(tidx) * Int64(4),
                            smem_f32[Int32(128) + tidx],
                        )
                if tidx < Int32(num_tokens):
                    st_global_f32(
                        slot_row_weight_addr
                        + (Int64(num_routed_u) * Int64(num_tokens) + Int64(tidx))
                        * Int64(4),
                        ld_global_f32(shared_gate_addr + Int64(tidx) * Int64(4)),
                    )
            else:
                if tidx < num_routed_u:
                    st_global_u32(
                        slot_row_mask_addr + Int64(tidx) * Int64(4),
                        Uint32(smem_i32[Int32(384) + tidx]),
                    )
                elif tidx == num_routed_u:
                    st_global_i32(
                        unique_experts_addr + Int64(num_routed_u) * Int64(4),
                        Int32(SHARED_EID),
                    )
                    all_mask16: cutlass.Constexpr[int] = (1 << num_tokens) - 1
                    st_global_u32(
                        slot_row_mask_addr + Int64(num_routed_u) * Int64(4),
                        Uint32(all_mask16),
                    )
                if tidx < Int32(num_tokens):
                    st_global_f32(
                        slot_row_weight_addr
                        + (Int64(num_routed_u) * Int64(num_tokens) + Int64(tidx))
                        * Int64(4),
                        ld_global_f32(shared_gate_addr + Int64(tidx) * Int64(4)),
                    )
    else:
        # CTAs 1..num_blocks-1 zero `moe_acc[M, 2048]` FP32 in 16-byte chunks
        # Total 16B chunks = M * 2048 / 4 = M * 512 (1 CTA = 512 threads = 1 token!)
        t = bidx - Int32(1)
        z = Uint32(0)
        while t < Int32(num_tokens):
            st_global_v4(
                moe_acc_addr
                + (Int64(t) * Int64(HIDDEN) * Int64(4))
                + Int64(tidx) * Int64(16),
                z,
                z,
                z,
                z,
            )
            t = t + Int32(num_blocks - 1)


@cute.jit
def _bf16_w13_gate_up_rows(
    eid: Int32,
    row: Int32,
    moe_inter: cutlass.Constexpr[int],
    w13_layout: cutlass.Constexpr[int],
) -> tuple[Int32, Int32]:
    """Map logical `(eid, row)` -> physical `(gate_row, up_row)` in `w13`.

    - `w13_layout == 0`: standard `[gate; up]` (Triton / vLLM CUTLASS / shared).
    - `w13_layout == 1`: swapped `[up; gate]` (FlashInfer CUTLASS).
    - `w13_layout == 2`: 32-row interleaved `[up 0:32 | gate 0:32 | ...]`
      (FlashInfer CuTe-DSL SM90 BF16 MoE).
    Shared expert (`eid == SHARED_EID`) always uses standard `[gate; up]`.
    """
    g_row = row
    u_row = row + Int32(moe_inter)
    if cutlass.const_expr(w13_layout == 1):
        if eid != Int32(SHARED_EID):
            u_row = row
            g_row = row + Int32(moe_inter)
    elif cutlass.const_expr(w13_layout == 2):  # noqa: SIM102
        if eid != Int32(SHARED_EID):
            u_row = ((row >> Int32(5)) << Int32(6)) + (row & Int32(31))
            g_row = u_row + Int32(32)
    return g_row, u_row


@cute.jit
def stage_moe_fc1_silu(
    x_addr: Int64,
    w13_addr: Int64,
    w_sh13_addr: Int64,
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
    tp_size: cutlass.Constexpr[int] = 1,
    w13_layout: cutlass.Constexpr[int] = 0,
) -> None:
    """Fused MoE FC1 (gate + up + SiLU(gate)*up) for TP=1/2/4/8.

    `M == 1`: flat `(slot, row_tile4)` contiguous-row streaming GEMV.
    `M >= 2`: flat `(slot, row_tile16)` 128-bit permuted-K `mma_m16n8k16_bf16` MMA.
    """
    moe_inter: cutlass.Constexpr[int] = MOE_INTER // tp_size  # 512, 256, 128, 64
    w13_exp_bytes: cutlass.Constexpr[int] = 2 * moe_inter * HIDDEN * 2
    row_stride: cutlass.Constexpr[int] = HIDDEN * 2  # 4096 bytes
    num_u = ld_global_i32(num_unique_addr)

    if cutlass.const_expr(num_tokens == 1):
        # 1 warp = 1 (gate, up) row pair across K=2048 BF16 (8 x 512B/warp):
        # ZERO SMEM, ZERO sync_threads()!
        warp_id = tidx >> Int32(5)
        lane_id = tidx & Int32(31)
        k_lane = Int64(lane_id) * Int64(16)
        total_rows = num_u * Int32(moe_inter)

        r = bidx * Int32(16) + warp_id
        while r < total_rows:
            slot = r // Int32(moe_inter)
            row = r % Int32(moe_inter)
            eid = ld_global_i32(unique_experts_addr + Int64(slot) * Int64(4))

            w_exp = w13_addr + Int64(eid) * Int64(w13_exp_bytes)
            if eid == Int32(SHARED_EID):
                w_exp = w_sh13_addr

            g_row, u_row = _bf16_w13_gate_up_rows(eid, row, moe_inter, w13_layout)
            wg_row = w_exp + Int64(g_row) * Int64(row_stride) + k_lane
            wu_row = w_exp + Int64(u_row) * Int64(row_stride) + k_lane
            g_acc = Float32(0.0)
            u_acc = Float32(0.0)
            for kc in cutlass.range_constexpr(8):
                ko = Int64(kc * 512)
                x0, x1, x2, x3 = ld_global_v4(x_addr + ko + k_lane)
                g0, g1, g2, g3 = ld_global_v4_nc(wg_row + ko)
                u0, u1, u2, u3 = ld_global_v4_nc(wu_row + ko)
                g_acc = dot8_bf16(x0, x1, x2, x3, g0, g1, g2, g3, g_acc)
                u_acc = dot8_bf16(x0, x1, x2, x3, u0, u1, u2, u3, u_acc)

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
        grp = lane_id >> Int32(2)  # 0..7 (active token slot)
        tid = lane_id & Int32(3)  # 0..3

        # 1-warp-per-(gate,up)-row coords (16 warps = 16 rows in tile, ZERO SMEM/sync!)
        k_lane = Int64(lane_id) * Int64(16)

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
            if eid == Int32(SHARED_EID):
                w_exp = w_sh13_addr

            t0 = ctz_u32(mask)
            rem1 = mask & (mask - Uint32(1))
            if rem1 == Uint32(0):
                # Fast path (n_act == 1, ~90% of routed experts at M=2/4):
                # 1 warp = 1 (gate, up) row, 8x512B/warp coalesced, ZERO SMEM/sync!
                row = n_base + warp_id
                g_row, u_row = _bf16_w13_gate_up_rows(eid, row, moe_inter, w13_layout)
                wg_row = w_exp + Int64(g_row) * Int64(row_stride) + k_lane
                wu_row = w_exp + Int64(u_row) * Int64(row_stride) + k_lane
                x0_base = x_addr + Int64(t0) * Int64(row_stride) + k_lane
                g_acc = Float32(0.0)
                u_acc = Float32(0.0)
                for kc in cutlass.range_constexpr(8):
                    ko = Int64(kc * 512)
                    x0, x1, x2, x3 = ld_global_v4(x0_base + ko)
                    g0, g1, g2, g3 = ld_global_v4_nc(wg_row + ko)
                    u0, u1, u2, u3 = ld_global_v4_nc(wu_row + ko)
                    g_acc = dot8_bf16(x0, x1, x2, x3, g0, g1, g2, g3, g_acc)
                    u_acc = dot8_bf16(x0, x1, x2, x3, u0, u1, u2, u3, u_acc)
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
                    # load weights ONCE at 512B/warp, ZERO SMEM, ZERO sync_threads()!
                    row = n_base + warp_id
                    g_row, u_row = _bf16_w13_gate_up_rows(
                        eid, row, moe_inter, w13_layout
                    )
                    wg_row = w_exp + Int64(g_row) * Int64(row_stride) + k_lane
                    wu_row = w_exp + Int64(u_row) * Int64(row_stride) + k_lane
                    x0_base = x_addr + Int64(t0) * Int64(row_stride) + k_lane
                    x1_base = x_addr + Int64(t1) * Int64(row_stride) + k_lane
                    x2_base = x_addr + Int64(t2) * Int64(row_stride) + k_lane
                    x3_base = x_addr + Int64(t3) * Int64(row_stride) + k_lane

                    g0_acc = Float32(0.0)
                    u0_acc = Float32(0.0)
                    g1_acc = Float32(0.0)
                    u1_acc = Float32(0.0)
                    g2_acc = Float32(0.0)
                    u2_acc = Float32(0.0)
                    g3_acc = Float32(0.0)
                    u3_acc = Float32(0.0)
                    for kc in cutlass.range_constexpr(8):
                        ko = Int64(kc * 512)
                        g0, g1, g2, g3 = ld_global_v4_nc(wg_row + ko)
                        u0, u1, u2, u3 = ld_global_v4_nc(wu_row + ko)

                        x0, x1, x2, x3 = ld_global_v4(x0_base + ko)
                        g0_acc = dot8_bf16(x0, x1, x2, x3, g0, g1, g2, g3, g0_acc)
                        u0_acc = dot8_bf16(x0, x1, x2, x3, u0, u1, u2, u3, u0_acc)

                        x0, x1, x2, x3 = ld_global_v4(x1_base + ko)
                        g1_acc = dot8_bf16(x0, x1, x2, x3, g0, g1, g2, g3, g1_acc)
                        u1_acc = dot8_bf16(x0, x1, x2, x3, u0, u1, u2, u3, u1_acc)

                        if has_t2 != Int32(0):
                            x0, x1, x2, x3 = ld_global_v4(x2_base + ko)
                            g2_acc = dot8_bf16(x0, x1, x2, x3, g0, g1, g2, g3, g2_acc)
                            u2_acc = dot8_bf16(x0, x1, x2, x3, u0, u1, u2, u3, u2_acc)

                        if has_t3 != Int32(0):
                            x0, x1, x2, x3 = ld_global_v4(x3_base + ko)
                            g3_acc = dot8_bf16(x0, x1, x2, x3, g0, g1, g2, g3, g3_acc)
                            u3_acc = dot8_bf16(x0, x1, x2, x3, u0, u1, u2, u3, u3_acc)

                    gs0 = warp_reduce_sum_f32(g0_acc)
                    us0 = warp_reduce_sum_f32(u0_acc)
                    gs1 = warp_reduce_sum_f32(g1_acc)
                    us1 = warp_reduce_sum_f32(u1_acc)
                    gs2 = warp_reduce_sum_f32(g2_acc)
                    us2 = warp_reduce_sum_f32(u2_acc)
                    gs3 = warp_reduce_sum_f32(g3_acc)
                    us3 = warp_reduce_sum_f32(u3_acc)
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
                    # General path (n_act >= 5, e.g. shared expert at M=8..16): MMA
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

                    g_base_r, u_base_r = _bf16_w13_gate_up_rows(
                        eid, n_base, moe_inter, w13_layout
                    )
                    phys_row0 = (g_base_r if sub == Int32(0) else u_base_r) + grp
                    w0_p = (
                        w_exp
                        + Int64(phys_row0) * Int64(row_stride)
                        + Int64(k_base) * Int64(2)
                    )
                    w8_p = w0_p + Int64(8 * row_stride)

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
                        + Int64(my_tok) * Int64(row_stride)
                        + Int64(k_base) * Int64(2)
                    )
                    xb_base1 = (
                        x_addr
                        + Int64(my_tok1) * Int64(row_stride)
                        + Int64(k_base) * Int64(2)
                    )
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
                        if my_tok >= Int32(0):
                            x00, x01, x02, x03 = ld_global_v4(xb_base + off)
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
                                    y00, y01, y02, y03 = ld_global_v4(xb_base1 + off)
                                d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                    a00, b00, a01, b01, y00, y01, d0, d1, d2, d3
                                )
                                d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                    a02, b02, a03, b03, y02, y03, d0, d1, d2, d3
                                )

                        if my_tok >= Int32(0):
                            x00, x01, x02, x03 = ld_global_v4(xb_base + off + Int64(64))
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
                                        xb_base1 + off + Int64(64)
                                    )
                                d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                    a10, b10, a11, b11, y00, y01, d0, d1, d2, d3
                                )
                                d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                    a12, b12, a13, b13, y02, y03, d0, d1, d2, d3
                                )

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
def stage_moe_fc2_reduce(
    w2_addr: Int64,
    w_sh2_addr: Int64,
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
    tp_size: cutlass.Constexpr[int] = 1,
) -> None:
    """Fused MoE FC2 + L2 FP32 reduction into `moe_acc` or local P2P slot."""
    moe_inter: cutlass.Constexpr[int] = MOE_INTER // tp_size  # 512, 256, 128, 64
    w2_exp_bytes: cutlass.Constexpr[int] = HIDDEN * moe_inter * 2
    row_stride: cutlass.Constexpr[int] = moe_inter * 2  # 1024, 512, 256, 128
    num_u = ld_global_i32(num_unique_addr)

    if cutlass.const_expr(num_tokens == 1):
        if cutlass.const_expr(tp_size == 1):
            grp = tidx >> Int32(6)
            gtid = tidx & Int32(63)
            gwarp = (tidx >> Int32(5)) & Int32(1)
            lane_id = tidx & Int32(31)
            k_byte = Int64(gtid) * Int64(16)

            tiles_per_expert: cutlass.Constexpr[int] = HIDDEN // 32  # 64
            total_tasks = num_u * Int32(tiles_per_expert)

            task = bidx
            while task < total_tasks:
                slot = task >> Int32(6)
                col_base = (task & Int32(63)) * Int32(32)
                col0 = col_base + grp * Int32(4)

                eid = ld_global_i32(unique_experts_addr + Int64(slot) * Int64(4))
                w2_exp = w2_addr + Int64(eid) * Int64(w2_exp_bytes)
                if eid == Int32(SHARED_EID):
                    w2_exp = w_sh2_addr

                w_row0 = w2_exp + Int64(col0) * Int64(row_stride) + k_byte
                w00, w01, w02, w03 = ld_global_v4_nc(w_row0)
                w10, w11, w12, w13 = ld_global_v4_nc(w_row0 + Int64(row_stride))
                w20, w21, w22, w23 = ld_global_v4_nc(w_row0 + Int64(2 * row_stride))
                w30, w31, w32, w33 = ld_global_v4_nc(w_row0 + Int64(3 * row_stride))

                m0, m1, m2, m3 = ld_global_v4(
                    moe_mid_addr + Int64(slot) * Int64(row_stride) + k_byte
                )
                p0 = warp_reduce_sum_f32(
                    dot8_bf16(m0, m1, m2, m3, w00, w01, w02, w03, Float32(0.0))
                )
                p1 = warp_reduce_sum_f32(
                    dot8_bf16(m0, m1, m2, m3, w10, w11, w12, w13, Float32(0.0))
                )
                p2 = warp_reduce_sum_f32(
                    dot8_bf16(m0, m1, m2, m3, w20, w21, w22, w23, Float32(0.0))
                )
                p3 = warp_reduce_sum_f32(
                    dot8_bf16(m0, m1, m2, m3, w30, w31, w32, w33, Float32(0.0))
                )
                if lane_id == Int32(0):
                    sbase = (grp * Int32(2) + gwarp) * Int32(4)
                    smem_f32[sbase] = p0
                    smem_f32[sbase + Int32(1)] = p1
                    smem_f32[sbase + Int32(2)] = p2
                    smem_f32[sbase + Int32(3)] = p3
                cute.arch.sync_threads()

                if tidx < Int32(32):
                    g_out = tidx >> Int32(2)
                    r = tidx & Int32(3)
                    w_tok = ld_global_f32(slot_row_weight_addr + Int64(slot) * Int64(4))
                    v = (
                        smem_f32[(g_out * Int32(2)) * Int32(4) + r]
                        + smem_f32[(g_out * Int32(2) + Int32(1)) * Int32(4) + r]
                    )
                    red_add_global_f32(
                        moe_acc_addr + Int64(col_base + tidx) * Int64(4),
                        w_tok * v,
                    )
                cute.arch.sync_threads()
                task = task + Int32(num_blocks)
        else:
            # TP=2 (32 thr/row), TP=4 (16 thr/row), TP=8 (8 thr/row):
            # 100% in-warp butterfly reduction -> ZERO SMEM, ZERO sync_threads()!
            thr_per_row: cutlass.Constexpr[int] = moe_inter // 8  # 32, 16, 8
            grps: cutlass.Constexpr[int] = 512 // thr_per_row  # 16, 32, 64
            cols_per_task: cutlass.Constexpr[int] = grps * 4  # 64, 128, 256
            tiles_per_expert: cutlass.Constexpr[int] = HIDDEN // cols_per_task
            shfl_steps: cutlass.Constexpr[int] = (
                5 if tp_size == 2 else (4 if tp_size == 4 else 3)
            )

            grp = tidx // Int32(thr_per_row)
            gtid = tidx % Int32(thr_per_row)
            k_byte = Int64(gtid) * Int64(16)
            total_tasks = num_u * Int32(tiles_per_expert)

            task = bidx
            while task < total_tasks:
                slot = task // Int32(tiles_per_expert)
                col_base = (task % Int32(tiles_per_expert)) * Int32(cols_per_task)
                col0 = col_base + grp * Int32(4)

                eid = ld_global_i32(unique_experts_addr + Int64(slot) * Int64(4))
                w2_exp = w2_addr + Int64(eid) * Int64(w2_exp_bytes)
                if eid == Int32(SHARED_EID):
                    w2_exp = w_sh2_addr

                w_row0 = w2_exp + Int64(col0) * Int64(row_stride) + k_byte
                w00, w01, w02, w03 = ld_global_v4_nc(w_row0)
                w10, w11, w12, w13 = ld_global_v4_nc(w_row0 + Int64(row_stride))
                w20, w21, w22, w23 = ld_global_v4_nc(w_row0 + Int64(2 * row_stride))
                w30, w31, w32, w33 = ld_global_v4_nc(w_row0 + Int64(3 * row_stride))

                m0, m1, m2, m3 = ld_global_v4(
                    moe_mid_addr + Int64(slot) * Int64(row_stride) + k_byte
                )
                p0 = dot8_bf16(m0, m1, m2, m3, w00, w01, w02, w03, Float32(0.0))
                p1 = dot8_bf16(m0, m1, m2, m3, w10, w11, w12, w13, Float32(0.0))
                p2 = dot8_bf16(m0, m1, m2, m3, w20, w21, w22, w23, Float32(0.0))
                p3 = dot8_bf16(m0, m1, m2, m3, w30, w31, w32, w33, Float32(0.0))
                for s_i in cutlass.range_constexpr(shfl_steps):
                    off_sh: cutlass.Constexpr[int] = (thr_per_row >> 1) >> s_i
                    p0 = p0 + cute.arch.shuffle_sync_bfly(p0, offset=off_sh)
                    p1 = p1 + cute.arch.shuffle_sync_bfly(p1, offset=off_sh)
                    p2 = p2 + cute.arch.shuffle_sync_bfly(p2, offset=off_sh)
                    p3 = p3 + cute.arch.shuffle_sync_bfly(p3, offset=off_sh)

                if gtid == Int32(0):
                    w_tok = ld_global_f32(slot_row_weight_addr + Int64(slot) * Int64(4))
                    red_add_global_f32(
                        moe_acc_addr + Int64(col0) * Int64(4), w_tok * p0
                    )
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

        # Contiguous-row streaming GEMV coordinates (for n_act == 1 or 2)
        thr_per_row_g: cutlass.Constexpr[int] = moe_inter // 8  # 64, 32, 16, 8
        grps_g: cutlass.Constexpr[int] = 512 // thr_per_row_g  # 8, 16, 32, 64
        cols_per_iter_g: cutlass.Constexpr[int] = grps_g * 4  # 32, 64, 128, 256
        col_iters_g: cutlass.Constexpr[int] = (
            cols_per_task // cols_per_iter_g
        )  # 2, 2, 2, 1
        shfl_steps_g: cutlass.Constexpr[int] = (
            5 if tp_size <= 2 else (4 if tp_size == 4 else 3)
        )
        grp_g = tidx // Int32(thr_per_row_g)
        gtid_g = tidx % Int32(thr_per_row_g)
        gwarp_g = (tidx >> Int32(5)) & Int32(1)
        k_byte_g = Int64(gtid_g) * Int64(16)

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
            if eid == Int32(SHARED_EID):
                w2_exp = w_sh2_addr

            t0 = ctz_u32(mask)
            rem1 = mask & (mask - Uint32(1))
            if rem1 == Uint32(0):
                # Fast path (n_act == 1): 512B/warp contiguous-row streaming GEMV
                m0, m1, m2, m3 = ld_global_v4(
                    moe_mid_addr
                    + (Int64(slot) * Int64(num_tokens) + Int64(t0)) * Int64(row_stride)
                    + k_byte_g
                )
                if cutlass.const_expr(tp_size == 1):
                    for cb in cutlass.range_constexpr(col_iters_g):
                        c0_col = (
                            col_base + Int32(cb * cols_per_iter_g) + grp_g * Int32(4)
                        )
                        w_row0 = w2_exp + Int64(c0_col) * Int64(row_stride) + k_byte_g
                        w00, w01, w02, w03 = ld_global_v4_nc(w_row0)
                        w10, w11, w12, w13 = ld_global_v4_nc(w_row0 + Int64(row_stride))
                        w20, w21, w22, w23 = ld_global_v4_nc(
                            w_row0 + Int64(2 * row_stride)
                        )
                        w30, w31, w32, w33 = ld_global_v4_nc(
                            w_row0 + Int64(3 * row_stride)
                        )
                        p0 = warp_reduce_sum_f32(
                            dot8_bf16(m0, m1, m2, m3, w00, w01, w02, w03, Float32(0.0))
                        )
                        p1 = warp_reduce_sum_f32(
                            dot8_bf16(m0, m1, m2, m3, w10, w11, w12, w13, Float32(0.0))
                        )
                        p2 = warp_reduce_sum_f32(
                            dot8_bf16(m0, m1, m2, m3, w20, w21, w22, w23, Float32(0.0))
                        )
                        p3 = warp_reduce_sum_f32(
                            dot8_bf16(m0, m1, m2, m3, w30, w31, w32, w33, Float32(0.0))
                        )
                        if lane_id == Int32(0):
                            sb = (Int32(cb * 32) + grp_g * Int32(4)) * Int32(
                                2
                            ) + gwarp_g
                            smem_f32[sb] = p0
                            smem_f32[sb + Int32(2)] = p1
                            smem_f32[sb + Int32(4)] = p2
                            smem_f32[sb + Int32(6)] = p3
                    cute.arch.sync_threads()

                    if tidx < Int32(cols_per_task):
                        w_tok = ld_global_f32(
                            slot_row_weight_addr
                            + (Int64(slot) * Int64(num_tokens) + Int64(t0)) * Int64(4)
                        )
                        v = (
                            smem_f32[tidx * Int32(2)]
                            + smem_f32[tidx * Int32(2) + Int32(1)]
                        )
                        red_add_global_f32(
                            moe_acc_addr
                            + (Int64(t0) * Int64(HIDDEN) + Int64(col_base + tidx))
                            * Int64(4),
                            w_tok * v,
                        )
                    cute.arch.sync_threads()
                else:
                    w_tok = ld_global_f32(
                        slot_row_weight_addr
                        + (Int64(slot) * Int64(num_tokens) + Int64(t0)) * Int64(4)
                    )
                    for cb in cutlass.range_constexpr(col_iters_g):
                        c0_col = (
                            col_base + Int32(cb * cols_per_iter_g) + grp_g * Int32(4)
                        )
                        w_row0 = w2_exp + Int64(c0_col) * Int64(row_stride) + k_byte_g
                        w00, w01, w02, w03 = ld_global_v4_nc(w_row0)
                        w10, w11, w12, w13 = ld_global_v4_nc(w_row0 + Int64(row_stride))
                        w20, w21, w22, w23 = ld_global_v4_nc(
                            w_row0 + Int64(2 * row_stride)
                        )
                        w30, w31, w32, w33 = ld_global_v4_nc(
                            w_row0 + Int64(3 * row_stride)
                        )
                        p0 = dot8_bf16(m0, m1, m2, m3, w00, w01, w02, w03, Float32(0.0))
                        p1 = dot8_bf16(m0, m1, m2, m3, w10, w11, w12, w13, Float32(0.0))
                        p2 = dot8_bf16(m0, m1, m2, m3, w20, w21, w22, w23, Float32(0.0))
                        p3 = dot8_bf16(m0, m1, m2, m3, w30, w31, w32, w33, Float32(0.0))
                        for s_i in cutlass.range_constexpr(shfl_steps_g):
                            off_sh: cutlass.Constexpr[int] = (thr_per_row_g >> 1) >> s_i
                            p0 = p0 + cute.arch.shuffle_sync_bfly(p0, offset=off_sh)
                            p1 = p1 + cute.arch.shuffle_sync_bfly(p1, offset=off_sh)
                            p2 = p2 + cute.arch.shuffle_sync_bfly(p2, offset=off_sh)
                            p3 = p3 + cute.arch.shuffle_sync_bfly(p3, offset=off_sh)
                        if gtid_g == Int32(0):
                            acc_row = moe_acc_addr + Int64(t0) * Int64(HIDDEN) * Int64(
                                4
                            )
                            red_add_global_f32(
                                acc_row + Int64(c0_col) * Int64(4), w_tok * p0
                            )
                            red_add_global_f32(
                                acc_row + Int64(c0_col + Int32(1)) * Int64(4),
                                w_tok * p1,
                            )
                            red_add_global_f32(
                                acc_row + Int64(c0_col + Int32(2)) * Int64(4),
                                w_tok * p2,
                            )
                            red_add_global_f32(
                                acc_row + Int64(c0_col + Int32(3)) * Int64(4),
                                w_tok * p3,
                            )
            else:
                t1 = ctz_u32(rem1)
                rem2 = rem1 & (rem1 - Uint32(1))
                if rem2 == Uint32(0):
                    # Fast path (n_act == 2): load weights ONCE at 512B/warp!
                    ma0, ma1, ma2, ma3 = ld_global_v4(
                        moe_mid_addr
                        + (Int64(slot) * Int64(num_tokens) + Int64(t0))
                        * Int64(row_stride)
                        + k_byte_g
                    )
                    mb0, mb1, mb2, mb3 = ld_global_v4(
                        moe_mid_addr
                        + (Int64(slot) * Int64(num_tokens) + Int64(t1))
                        * Int64(row_stride)
                        + k_byte_g
                    )
                    if cutlass.const_expr(tp_size == 1):
                        for cb in cutlass.range_constexpr(col_iters_g):
                            c0_col = (
                                col_base
                                + Int32(cb * cols_per_iter_g)
                                + grp_g * Int32(4)
                            )
                            w_row0 = (
                                w2_exp + Int64(c0_col) * Int64(row_stride) + k_byte_g
                            )
                            w00, w01, w02, w03 = ld_global_v4_nc(w_row0)
                            w10, w11, w12, w13 = ld_global_v4_nc(
                                w_row0 + Int64(row_stride)
                            )
                            w20, w21, w22, w23 = ld_global_v4_nc(
                                w_row0 + Int64(2 * row_stride)
                            )
                            w30, w31, w32, w33 = ld_global_v4_nc(
                                w_row0 + Int64(3 * row_stride)
                            )
                            pa0 = warp_reduce_sum_f32(
                                dot8_bf16(
                                    ma0, ma1, ma2, ma3, w00, w01, w02, w03, Float32(0.0)
                                )
                            )
                            pa1 = warp_reduce_sum_f32(
                                dot8_bf16(
                                    ma0, ma1, ma2, ma3, w10, w11, w12, w13, Float32(0.0)
                                )
                            )
                            pa2 = warp_reduce_sum_f32(
                                dot8_bf16(
                                    ma0, ma1, ma2, ma3, w20, w21, w22, w23, Float32(0.0)
                                )
                            )
                            pa3 = warp_reduce_sum_f32(
                                dot8_bf16(
                                    ma0, ma1, ma2, ma3, w30, w31, w32, w33, Float32(0.0)
                                )
                            )
                            pb0 = warp_reduce_sum_f32(
                                dot8_bf16(
                                    mb0, mb1, mb2, mb3, w00, w01, w02, w03, Float32(0.0)
                                )
                            )
                            pb1 = warp_reduce_sum_f32(
                                dot8_bf16(
                                    mb0, mb1, mb2, mb3, w10, w11, w12, w13, Float32(0.0)
                                )
                            )
                            pb2 = warp_reduce_sum_f32(
                                dot8_bf16(
                                    mb0, mb1, mb2, mb3, w20, w21, w22, w23, Float32(0.0)
                                )
                            )
                            pb3 = warp_reduce_sum_f32(
                                dot8_bf16(
                                    mb0, mb1, mb2, mb3, w30, w31, w32, w33, Float32(0.0)
                                )
                            )
                            if lane_id == Int32(0):
                                sb = (Int32(cb * 32) + grp_g * Int32(4)) * Int32(
                                    2
                                ) + gwarp_g
                                smem_f32[sb] = pa0
                                smem_f32[sb + Int32(2)] = pa1
                                smem_f32[sb + Int32(4)] = pa2
                                smem_f32[sb + Int32(6)] = pa3
                                smem_f32[Int32(128) + sb] = pb0
                                smem_f32[Int32(128) + sb + Int32(2)] = pb1
                                smem_f32[Int32(128) + sb + Int32(4)] = pb2
                                smem_f32[Int32(128) + sb + Int32(6)] = pb3
                        cute.arch.sync_threads()

                        if tidx < Int32(128):
                            tok_i = tidx >> Int32(6)
                            c_off = tidx & Int32(63)
                            real_t = t0 if tok_i == Int32(0) else t1
                            w_tok = ld_global_f32(
                                slot_row_weight_addr
                                + (Int64(slot) * Int64(num_tokens) + Int64(real_t))
                                * Int64(4)
                            )
                            sb = tok_i * Int32(128) + c_off * Int32(2)
                            v = smem_f32[sb] + smem_f32[sb + Int32(1)]
                            red_add_global_f32(
                                moe_acc_addr
                                + (
                                    Int64(real_t) * Int64(HIDDEN)
                                    + Int64(col_base + c_off)
                                )
                                * Int64(4),
                                w_tok * v,
                            )
                        cute.arch.sync_threads()
                    else:
                        wa = ld_global_f32(
                            slot_row_weight_addr
                            + (Int64(slot) * Int64(num_tokens) + Int64(t0)) * Int64(4)
                        )
                        wb = ld_global_f32(
                            slot_row_weight_addr
                            + (Int64(slot) * Int64(num_tokens) + Int64(t1)) * Int64(4)
                        )
                        for cb in cutlass.range_constexpr(col_iters_g):
                            c0_col = (
                                col_base
                                + Int32(cb * cols_per_iter_g)
                                + grp_g * Int32(4)
                            )
                            w_row0 = (
                                w2_exp + Int64(c0_col) * Int64(row_stride) + k_byte_g
                            )
                            w00, w01, w02, w03 = ld_global_v4_nc(w_row0)
                            w10, w11, w12, w13 = ld_global_v4_nc(
                                w_row0 + Int64(row_stride)
                            )
                            w20, w21, w22, w23 = ld_global_v4_nc(
                                w_row0 + Int64(2 * row_stride)
                            )
                            w30, w31, w32, w33 = ld_global_v4_nc(
                                w_row0 + Int64(3 * row_stride)
                            )
                            pa0 = dot8_bf16(
                                ma0, ma1, ma2, ma3, w00, w01, w02, w03, Float32(0.0)
                            )
                            pa1 = dot8_bf16(
                                ma0, ma1, ma2, ma3, w10, w11, w12, w13, Float32(0.0)
                            )
                            pa2 = dot8_bf16(
                                ma0, ma1, ma2, ma3, w20, w21, w22, w23, Float32(0.0)
                            )
                            pa3 = dot8_bf16(
                                ma0, ma1, ma2, ma3, w30, w31, w32, w33, Float32(0.0)
                            )
                            pb0 = dot8_bf16(
                                mb0, mb1, mb2, mb3, w00, w01, w02, w03, Float32(0.0)
                            )
                            pb1 = dot8_bf16(
                                mb0, mb1, mb2, mb3, w10, w11, w12, w13, Float32(0.0)
                            )
                            pb2 = dot8_bf16(
                                mb0, mb1, mb2, mb3, w20, w21, w22, w23, Float32(0.0)
                            )
                            pb3 = dot8_bf16(
                                mb0, mb1, mb2, mb3, w30, w31, w32, w33, Float32(0.0)
                            )
                            for s_i in cutlass.range_constexpr(shfl_steps_g):
                                off_sh: cutlass.Constexpr[int] = (
                                    thr_per_row_g >> 1
                                ) >> s_i
                                pa0 = pa0 + cute.arch.shuffle_sync_bfly(
                                    pa0, offset=off_sh
                                )
                                pa1 = pa1 + cute.arch.shuffle_sync_bfly(
                                    pa1, offset=off_sh
                                )
                                pa2 = pa2 + cute.arch.shuffle_sync_bfly(
                                    pa2, offset=off_sh
                                )
                                pa3 = pa3 + cute.arch.shuffle_sync_bfly(
                                    pa3, offset=off_sh
                                )
                                pb0 = pb0 + cute.arch.shuffle_sync_bfly(
                                    pb0, offset=off_sh
                                )
                                pb1 = pb1 + cute.arch.shuffle_sync_bfly(
                                    pb1, offset=off_sh
                                )
                                pb2 = pb2 + cute.arch.shuffle_sync_bfly(
                                    pb2, offset=off_sh
                                )
                                pb3 = pb3 + cute.arch.shuffle_sync_bfly(
                                    pb3, offset=off_sh
                                )
                            if gtid_g == Int32(0):
                                aa = moe_acc_addr + Int64(t0) * Int64(HIDDEN) * Int64(4)
                                ab = moe_acc_addr + Int64(t1) * Int64(HIDDEN) * Int64(4)
                                red_add_global_f32(
                                    aa + Int64(c0_col) * Int64(4), wa * pa0
                                )
                                red_add_global_f32(
                                    aa + Int64(c0_col + Int32(1)) * Int64(4), wa * pa1
                                )
                                red_add_global_f32(
                                    aa + Int64(c0_col + Int32(2)) * Int64(4), wa * pa2
                                )
                                red_add_global_f32(
                                    aa + Int64(c0_col + Int32(3)) * Int64(4), wa * pa3
                                )
                                red_add_global_f32(
                                    ab + Int64(c0_col) * Int64(4), wb * pb0
                                )
                                red_add_global_f32(
                                    ab + Int64(c0_col + Int32(1)) * Int64(4), wb * pb1
                                )
                                red_add_global_f32(
                                    ab + Int64(c0_col + Int32(2)) * Int64(4), wb * pb2
                                )
                                red_add_global_f32(
                                    ab + Int64(c0_col + Int32(3)) * Int64(4), wb * pb3
                                )
                else:
                    t2 = ctz_u32(rem2)
                    rem3 = rem2 & (rem2 - Uint32(1))
                    t3 = t0
                    has_t3 = Int32(0)
                    rem4 = Uint32(0)
                    if rem3 != Uint32(0):
                        t3 = ctz_u32(rem3)
                        rem4 = rem3 & (rem3 - Uint32(1))
                        has_t3 = Int32(1)
                    if rem4 == Uint32(0):
                        # Fast path (n_act == 3 or 4): load weights ONCE at 512B/warp!
                        m00, m01, m02, m03 = ld_global_v4(
                            moe_mid_addr
                            + (Int64(slot) * Int64(num_tokens) + Int64(t0))
                            * Int64(row_stride)
                            + k_byte_g
                        )
                        m10, m11, m12, m13 = ld_global_v4(
                            moe_mid_addr
                            + (Int64(slot) * Int64(num_tokens) + Int64(t1))
                            * Int64(row_stride)
                            + k_byte_g
                        )
                        m20, m21, m22, m23 = ld_global_v4(
                            moe_mid_addr
                            + (Int64(slot) * Int64(num_tokens) + Int64(t2))
                            * Int64(row_stride)
                            + k_byte_g
                        )
                        m30, m31, m32, m33 = ld_global_v4(
                            moe_mid_addr
                            + (Int64(slot) * Int64(num_tokens) + Int64(t3))
                            * Int64(row_stride)
                            + k_byte_g
                        )
                        if cutlass.const_expr(tp_size == 1):
                            for cb in cutlass.range_constexpr(col_iters_g):
                                c0_col = (
                                    col_base
                                    + Int32(cb * cols_per_iter_g)
                                    + grp_g * Int32(4)
                                )
                                w_row0 = (
                                    w2_exp
                                    + Int64(c0_col) * Int64(row_stride)
                                    + k_byte_g
                                )
                                for rr in cutlass.range_constexpr(4):
                                    w0, w1, w2, w3 = ld_global_v4_nc(
                                        w_row0 + Int64(rr * row_stride)
                                    )
                                    p0 = warp_reduce_sum_f32(
                                        dot8_bf16(
                                            m00,
                                            m01,
                                            m02,
                                            m03,
                                            w0,
                                            w1,
                                            w2,
                                            w3,
                                            Float32(0.0),
                                        )
                                    )
                                    p1 = warp_reduce_sum_f32(
                                        dot8_bf16(
                                            m10,
                                            m11,
                                            m12,
                                            m13,
                                            w0,
                                            w1,
                                            w2,
                                            w3,
                                            Float32(0.0),
                                        )
                                    )
                                    p2 = warp_reduce_sum_f32(
                                        dot8_bf16(
                                            m20,
                                            m21,
                                            m22,
                                            m23,
                                            w0,
                                            w1,
                                            w2,
                                            w3,
                                            Float32(0.0),
                                        )
                                    )
                                    p3 = warp_reduce_sum_f32(
                                        dot8_bf16(
                                            m30,
                                            m31,
                                            m32,
                                            m33,
                                            w0,
                                            w1,
                                            w2,
                                            w3,
                                            Float32(0.0),
                                        )
                                    )
                                    if lane_id == Int32(0):
                                        sb = (
                                            Int32(cb * 32)
                                            + grp_g * Int32(4)
                                            + Int32(rr)
                                        ) * Int32(2) + gwarp_g
                                        smem_f32[sb] = p0
                                        smem_f32[Int32(128) + sb] = p1
                                        smem_f32[Int32(256) + sb] = p2
                                        smem_f32[Int32(384) + sb] = p3
                            cute.arch.sync_threads()

                            if tidx < Int32(256):
                                tok_i = tidx >> Int32(6)
                                c_off = tidx & Int32(63)
                                if (tok_i < Int32(3)) or (has_t3 != Int32(0)):
                                    real_t = t0
                                    if tok_i == Int32(1):
                                        real_t = t1
                                    elif tok_i == Int32(2):
                                        real_t = t2
                                    elif tok_i == Int32(3):
                                        real_t = t3
                                    w_tok = ld_global_f32(
                                        slot_row_weight_addr
                                        + (
                                            Int64(slot) * Int64(num_tokens)
                                            + Int64(real_t)
                                        )
                                        * Int64(4)
                                    )
                                    sb = tok_i * Int32(128) + c_off * Int32(2)
                                    v = smem_f32[sb] + smem_f32[sb + Int32(1)]
                                    red_add_global_f32(
                                        moe_acc_addr
                                        + (
                                            Int64(real_t) * Int64(HIDDEN)
                                            + Int64(col_base + c_off)
                                        )
                                        * Int64(4),
                                        w_tok * v,
                                    )
                            cute.arch.sync_threads()
                        else:
                            w0_t = ld_global_f32(
                                slot_row_weight_addr
                                + (Int64(slot) * Int64(num_tokens) + Int64(t0))
                                * Int64(4)
                            )
                            w1_t = ld_global_f32(
                                slot_row_weight_addr
                                + (Int64(slot) * Int64(num_tokens) + Int64(t1))
                                * Int64(4)
                            )
                            w2_t = ld_global_f32(
                                slot_row_weight_addr
                                + (Int64(slot) * Int64(num_tokens) + Int64(t2))
                                * Int64(4)
                            )
                            w3_t = ld_global_f32(
                                slot_row_weight_addr
                                + (Int64(slot) * Int64(num_tokens) + Int64(t3))
                                * Int64(4)
                            )
                            a0 = moe_acc_addr + Int64(t0) * Int64(HIDDEN) * Int64(4)
                            a1 = moe_acc_addr + Int64(t1) * Int64(HIDDEN) * Int64(4)
                            a2 = moe_acc_addr + Int64(t2) * Int64(HIDDEN) * Int64(4)
                            a3 = moe_acc_addr + Int64(t3) * Int64(HIDDEN) * Int64(4)
                            for cb in cutlass.range_constexpr(col_iters_g):
                                c0_col = (
                                    col_base
                                    + Int32(cb * cols_per_iter_g)
                                    + grp_g * Int32(4)
                                )
                                w_row0 = (
                                    w2_exp
                                    + Int64(c0_col) * Int64(row_stride)
                                    + k_byte_g
                                )
                                for rr in cutlass.range_constexpr(4):
                                    w0, w1, w2, w3 = ld_global_v4_nc(
                                        w_row0 + Int64(rr * row_stride)
                                    )
                                    p0 = dot8_bf16(
                                        m00, m01, m02, m03, w0, w1, w2, w3, Float32(0.0)
                                    )
                                    p1 = dot8_bf16(
                                        m10, m11, m12, m13, w0, w1, w2, w3, Float32(0.0)
                                    )
                                    p2 = dot8_bf16(
                                        m20, m21, m22, m23, w0, w1, w2, w3, Float32(0.0)
                                    )
                                    p3 = dot8_bf16(
                                        m30, m31, m32, m33, w0, w1, w2, w3, Float32(0.0)
                                    )
                                    for s_i in cutlass.range_constexpr(shfl_steps_g):
                                        off_sh: cutlass.Constexpr[int] = (
                                            thr_per_row_g >> 1
                                        ) >> s_i
                                        p0 = p0 + cute.arch.shuffle_sync_bfly(
                                            p0, offset=off_sh
                                        )
                                        p1 = p1 + cute.arch.shuffle_sync_bfly(
                                            p1, offset=off_sh
                                        )
                                        p2 = p2 + cute.arch.shuffle_sync_bfly(
                                            p2, offset=off_sh
                                        )
                                        p3 = p3 + cute.arch.shuffle_sync_bfly(
                                            p3, offset=off_sh
                                        )
                                    if gtid_g == Int32(0):
                                        col_b = Int64(c0_col + Int32(rr)) * Int64(4)
                                        red_add_global_f32(a0 + col_b, w0_t * p0)
                                        red_add_global_f32(a1 + col_b, w1_t * p1)
                                        red_add_global_f32(a2 + col_b, w2_t * p2)
                                        if has_t3 != Int32(0):
                                            red_add_global_f32(a3 + col_b, w3_t * p3)
                    elif cutlass.const_expr(num_tokens > 4):
                        # General path (n_act >= 5): Tensor Core MMA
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

                        col0 = col_base + rt * Int32(16) + grp
                        w0_p = (
                            w2_exp
                            + Int64(col0) * Int64(row_stride)
                            + Int64(k_base) * Int64(2)
                        )
                        w8_p = w0_p + Int64(8 * row_stride)

                        mb_base = (
                            moe_mid_addr
                            + (Int64(slot) * Int64(num_tokens) + Int64(my_tok))
                            * Int64(row_stride)
                            + Int64(k_base) * Int64(2)
                        )
                        mb_base1 = (
                            moe_mid_addr
                            + (Int64(slot) * Int64(num_tokens) + Int64(my_tok1))
                            * Int64(row_stride)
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
                            off = Int64(k_it * 128)
                            a00, a01, a02, a03 = ld_global_v4_nc(w0_p + off)
                            b00, b01, b02, b03 = ld_global_v4_nc(w8_p + off)
                            a10, a11, a12, a13 = ld_global_v4_nc(w0_p + off + Int64(64))
                            b10, b11, b12, b13 = ld_global_v4_nc(w8_p + off + Int64(64))

                            x00 = Uint32(0)
                            x01 = Uint32(0)
                            x02 = Uint32(0)
                            x03 = Uint32(0)
                            if my_tok >= Int32(0):
                                x00, x01, x02, x03 = ld_global_v4(mb_base + off)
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
                                        y00, y01, y02, y03 = ld_global_v4(
                                            mb_base1 + off
                                        )
                                    d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                        a00, b00, a01, b01, y00, y01, d0, d1, d2, d3
                                    )
                                    d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                        a02, b02, a03, b03, y02, y03, d0, d1, d2, d3
                                    )

                            if my_tok >= Int32(0):
                                x00, x01, x02, x03 = ld_global_v4(
                                    mb_base + off + Int64(64)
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
                                            mb_base1 + off + Int64(64)
                                        )
                                    d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                        a10, b10, a11, b11, y00, y01, d0, d1, d2, d3
                                    )
                                    d0, d1, d2, d3 = mma_m16n8k16_bf16(
                                        a12, b12, a13, b13, y02, y03, d0, d1, d2, d3
                                    )

                        if cutlass.const_expr(sk_warps == 1):
                            cute.arch.sync_threads()
                            n_act = smem_i32[Int32(16)]
                            j0 = tid * Int32(2)
                            j1 = j0 + Int32(1)
                            if j0 < n_act:
                                rt0 = smem_i32[j0]
                                wt0 = ld_global_f32(
                                    slot_row_weight_addr
                                    + (Int64(slot) * Int64(num_tokens) + Int64(rt0))
                                    * Int64(4)
                                )
                                red_add_global_f32(
                                    moe_acc_addr
                                    + (Int64(rt0) * Int64(HIDDEN) + Int64(col0))
                                    * Int64(4),
                                    wt0 * c0,
                                )
                                red_add_global_f32(
                                    moe_acc_addr
                                    + (
                                        Int64(rt0) * Int64(HIDDEN)
                                        + Int64(col0 + Int32(8))
                                    )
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
                                    + (Int64(rt1) * Int64(HIDDEN) + Int64(col0))
                                    * Int64(4),
                                    wt1 * c1,
                                )
                                red_add_global_f32(
                                    moe_acc_addr
                                    + (
                                        Int64(rt1) * Int64(HIDDEN)
                                        + Int64(col0 + Int32(8))
                                    )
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
                                            + (
                                                Int64(slot) * Int64(num_tokens)
                                                + Int64(rt0)
                                            )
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
                                            + (
                                                Int64(slot) * Int64(num_tokens)
                                                + Int64(rt1)
                                            )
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
                                                        (
                                                            (w0_i + Int32(w))
                                                            * Int32(32)
                                                            + ln
                                                        )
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


@cute.jit
def stage_moe_acc_to_bf16(
    moe_acc_addr: Int64,
    blk_out_addr: Int64,
    bidx: Int32,
    tidx: Int32,
    num_tokens: cutlass.Constexpr[int],
    num_blocks: cutlass.Constexpr[int],
) -> None:
    """Convert L2-resident FP32 `moe_acc[M, 2048]` to BF16 `blk_out[M, 2048]`."""
    # Each CTA processes 1 token (512 threads * 4 floats = 2048!)
    t = bidx
    while t < Int32(num_tokens):
        col = tidx * Int32(4)
        base_f32 = moe_acc_addr + (Int64(t) * Int64(HIDDEN) + Int64(col)) * Int64(4)
        f0 = ld_global_f32(base_f32)
        f1 = ld_global_f32(base_f32 + Int64(4))
        f2 = ld_global_f32(base_f32 + Int64(8))
        f3 = ld_global_f32(base_f32 + Int64(12))
        base_bf = blk_out_addr + (Int64(t) * Int64(HIDDEN) + Int64(col)) * Int64(2)
        st_global_u32(base_bf, f32x2_to_bf16x2(f0, f1))
        st_global_u32(base_bf + Int64(4), f32x2_to_bf16x2(f2, f3))
        t = t + Int32(num_blocks)


@cute.jit
def stage_moe_p2p_acc_to_bf16(
    peer_bases_addr: Int64,
    p2p_slot_off: Int64,
    blk_out_addr: Int64,
    bidx: Int32,
    tidx: Int32,
    num_tokens: cutlass.Constexpr[int],
    num_blocks: cutlass.Constexpr[int],
    tp_size: cutlass.Constexpr[int],
) -> None:
    """One-shot NVLink P2P AllReduce of FP32 `moe_acc` -> BF16 `blk_out[M, 2048]`."""
    t = bidx
    while t < Int32(num_tokens):
        col = tidx * Int32(4)
        elem_off = (Int64(t) * Int64(HIDDEN) + Int64(col)) * Int64(4)
        f0 = Float32(0.0)
        f1 = Float32(0.0)
        f2 = Float32(0.0)
        f3 = Float32(0.0)
        for pr in cutlass.range_constexpr(tp_size):
            peer_f32 = (
                ld_global_i64(peer_bases_addr + Int64(pr * 8)) + p2p_slot_off + elem_off
            )
            f0 = f0 + ld_global_f32(peer_f32)
            f1 = f1 + ld_global_f32(peer_f32 + Int64(4))
            f2 = f2 + ld_global_f32(peer_f32 + Int64(8))
            f3 = f3 + ld_global_f32(peer_f32 + Int64(12))
        base_bf = blk_out_addr + (Int64(t) * Int64(HIDDEN) + Int64(col)) * Int64(2)
        st_global_u32(base_bf, f32x2_to_bf16x2(f0, f1))
        st_global_u32(base_bf + Int64(4), f32x2_to_bf16x2(f2, f3))
        t = t + Int32(num_blocks)


@cute.jit
def run_moe_stage(
    x_addr: Int64,
    w_gate_addr: Int64,
    w_sh_gate_addr: Int64,
    w13_addr: Int64,
    w2_addr: Int64,
    w_sh13_addr: Int64,
    w_sh2_addr: Int64,
    router_logits_addr: Int64,
    shared_gate_addr: Int64,
    unique_experts_addr: Int64,
    num_unique_addr: Int64,
    slot_row_mask_addr: Int64,
    slot_row_weight_addr: Int64,
    moe_mid_addr: Int64,
    moe_acc_addr: Int64,
    blk_out_addr: Int64,
    sync_addr: Int64,
    phase: Uint64,
    smem_f32: cute.Tensor,
    smem_i32: cute.Tensor,
    bidx: Int32,
    tidx: Int32,
    num_tokens: cutlass.Constexpr[int],
    num_blocks: cutlass.Constexpr[int],
    emit_bf16: cutlass.Constexpr[bool] = True,
    tp_size: cutlass.Constexpr[int] = 1,
    s_w13_addr: Int64 = _ZERO_I64,
    s_w2_addr: Int64 = _ZERO_I64,
    s_sh13_addr: Int64 = _ZERO_I64,
    s_sh2_addr: Int64 = _ZERO_I64,
    fp8_mode: cutlass.Constexpr[int] = 0,
    w13_layout: cutlass.Constexpr[int] = 0,
) -> Uint64:
    """Execute one complete fused MoE block (Router + Top8 + FC1 + FC2 + Shared)."""
    stage_moe_router(
        x_addr,
        w_gate_addr,
        w_sh_gate_addr,
        router_logits_addr,
        shared_gate_addr,
        smem_f32,
        bidx,
        tidx,
        num_tokens,
        num_blocks,
    )
    phase = grid_barrier(sync_addr, phase, num_blocks, bidx, tidx)

    stage_moe_topk_and_zero_acc(
        router_logits_addr,
        shared_gate_addr,
        unique_experts_addr,
        num_unique_addr,
        slot_row_mask_addr,
        slot_row_weight_addr,
        moe_acc_addr,
        smem_f32,
        smem_i32,
        bidx,
        tidx,
        num_tokens,
        num_blocks,
    )
    phase = grid_barrier(sync_addr, phase, num_blocks, bidx, tidx)

    if cutlass.const_expr(fp8_mode == 0):
        stage_moe_fc1_silu(
            x_addr,
            w13_addr,
            w_sh13_addr,
            unique_experts_addr,
            num_unique_addr,
            slot_row_mask_addr,
            moe_mid_addr,
            smem_f32,
            smem_i32,
            bidx,
            tidx,
            num_tokens,
            num_blocks,
            tp_size,
            w13_layout,
        )
    else:
        stage_moe_fc1_silu_fp8(
            x_addr,
            w13_addr,
            w_sh13_addr,
            s_w13_addr,
            s_sh13_addr,
            unique_experts_addr,
            num_unique_addr,
            slot_row_mask_addr,
            moe_mid_addr,
            smem_f32,
            smem_i32,
            bidx,
            tidx,
            num_tokens,
            num_blocks,
            tp_size,
            fp8_mode,
        )
    phase = grid_barrier(sync_addr, phase, num_blocks, bidx, tidx)

    if cutlass.const_expr(fp8_mode == 0):
        stage_moe_fc2_reduce(
            w2_addr,
            w_sh2_addr,
            unique_experts_addr,
            num_unique_addr,
            slot_row_mask_addr,
            slot_row_weight_addr,
            moe_mid_addr,
            moe_acc_addr,
            smem_f32,
            smem_i32,
            bidx,
            tidx,
            num_tokens,
            num_blocks,
            tp_size,
        )
    else:
        stage_moe_fc2_reduce_fp8(
            w2_addr,
            w_sh2_addr,
            s_w2_addr,
            s_sh2_addr,
            unique_experts_addr,
            num_unique_addr,
            slot_row_mask_addr,
            slot_row_weight_addr,
            moe_mid_addr,
            moe_acc_addr,
            smem_f32,
            smem_i32,
            bidx,
            tidx,
            num_tokens,
            num_blocks,
            tp_size,
            fp8_mode,
        )
    if cutlass.const_expr(emit_bf16):
        phase = grid_barrier(sync_addr, phase, num_blocks, bidx, tidx)
        stage_moe_acc_to_bf16(
            moe_acc_addr,
            blk_out_addr,
            bidx,
            tidx,
            num_tokens,
            num_blocks,
        )
    return phase
