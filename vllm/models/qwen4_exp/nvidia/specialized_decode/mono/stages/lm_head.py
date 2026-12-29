# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent SM90 CuTe-DSL LM Head projection stage (`[vocab_local, 2048]`).

Fused directly at the tail of Launch 10 (`SM90MonoDecode`, `final_mix=True`) and
MTP Draft Launch 2 (`SM90MonoMTP`, `final_mix=True`) for `M == 1` so
`Final HC Combine -> Final HC GemmaRMSNorm -> Final HC Mix -> LM Head` executes
inside a single persistent SM90 kernel with zero standalone `lm_head` launch and
zero `sample_out` HBM3 roundtrip.

- BF16 (`lm_head_fp8_mode == 0`): 256 threads/row (2 groups x 8 rows = 16 rows/CTA,
  64 KB/CTA in flight, `x` resident in 4 uint32 regs), sustaining ~3.72-3.75 TB/s
  on H20 (matching/beating standalone cuBLAS across TP=1/2/4/8).
- FP8 (`lm_head_fp8_mode == 1` per-tensor or `2` block-128x128): 128 threads/row
  (4 groups x 4 rows = 16 rows/CTA, 16 FP8/thr hardware `cvt.rn.f16x2.e4m3x2`,
  `x` resident in 8 uint32 regs).
"""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint64

from ..config import HIDDEN
from ..sync import (
    P2P_PAYLOAD_OFF,
    P2P_SLOT_BYTES,
    dot8_bf16,
    dot16_bf16_fp8,
    f32_round_bf16,
    f32_to_bf16_u32,
    grid_barrier,
    ld_global_f32,
    ld_global_i32,
    ld_global_i64,
    ld_global_v4,
    ld_global_v4_nc,
    p2p_sync_all_ranks,
    st_global_f32,
    st_global_i32,
    st_global_i64,
    st_global_u16,
    warp_reduce_sum_f32,
)

_ZERO_I32 = Int32(0)
_ZERO_I64 = Int64(0)
_ZERO_U64 = Uint64(0)


@cute.jit
def stage_lm_head(
    x_addr: Int64,
    w_addr: Int64,
    out_addr: Int64,
    smem_f32: cute.Tensor,
    bidx: Int32,
    tidx: Int32,
    num_blocks: cutlass.Constexpr[int],
    vocab_local: cutlass.Constexpr[int],
    s_addr: Int64 = _ZERO_I64,
    fp8_mode: cutlass.Constexpr[int] = 0,
) -> None:
    """Compute `M == 1` LM Head `[1, 2048] @ [vocab_local, 2048]^T`."""
    lane_id = tidx & Int32(31)
    num_tasks: cutlass.Constexpr[int] = (vocab_local + 15) // 16
    has_tail: cutlass.Constexpr[bool] = (vocab_local % 16) != 0

    if cutlass.const_expr(fp8_mode == 0):
        # 256 threads/row (2 groups/CTA), 8 rows/group = 16 rows/CTA
        grp = tidx >> Int32(8)  # 0 or 1
        gtid = tidx & Int32(255)  # 0..255
        gwarp = gtid >> Int32(5)  # 0..7
        k_byte = Int64(gtid) * Int64(16)
        x0, x1, x2, x3 = ld_global_v4(x_addr + k_byte)
        row_stride: cutlass.Constexpr[int] = HIDDEN * 2  # 4096 bytes

        task = bidx
        while task < Int32(num_tasks):
            rbase = task * Int32(16)
            row0 = rbase + grp * Int32(8)
            for h in cutlass.range_constexpr(2):
                r_cur = row0 + Int32(h * 4)
                if cutlass.const_expr(not has_tail) or (
                    r_cur + Int32(3) < Int32(vocab_local)
                ):
                    w0 = w_addr + Int64(r_cur) * Int64(row_stride) + k_byte
                    u00, u01, u02, u03 = ld_global_v4_nc(w0)
                    u10, u11, u12, u13 = ld_global_v4_nc(w0 + Int64(row_stride))
                    u20, u21, u22, u23 = ld_global_v4_nc(w0 + Int64(2 * row_stride))
                    u30, u31, u32, u33 = ld_global_v4_nc(w0 + Int64(3 * row_stride))
                    d0 = warp_reduce_sum_f32(
                        dot8_bf16(x0, x1, x2, x3, u00, u01, u02, u03, Float32(0.0))
                    )
                    d1 = warp_reduce_sum_f32(
                        dot8_bf16(x0, x1, x2, x3, u10, u11, u12, u13, Float32(0.0))
                    )
                    d2 = warp_reduce_sum_f32(
                        dot8_bf16(x0, x1, x2, x3, u20, u21, u22, u23, Float32(0.0))
                    )
                    d3 = warp_reduce_sum_f32(
                        dot8_bf16(x0, x1, x2, x3, u30, u31, u32, u33, Float32(0.0))
                    )
                    if lane_id == Int32(0):
                        sb = (grp * Int32(8) + Int32(h * 4)) * Int32(8) + gwarp
                        smem_f32[sb] = d0
                        smem_f32[sb + Int32(8)] = d1
                        smem_f32[sb + Int32(16)] = d2
                        smem_f32[sb + Int32(24)] = d3
                else:
                    for rr in cutlass.range_constexpr(4):
                        row_i = r_cur + Int32(rr)
                        d = Float32(0.0)
                        if row_i < Int32(vocab_local):
                            w_p = w_addr + Int64(row_i) * Int64(row_stride) + k_byte
                            u0, u1, u2, u3 = ld_global_v4_nc(w_p)
                            d = warp_reduce_sum_f32(
                                dot8_bf16(x0, x1, x2, x3, u0, u1, u2, u3, Float32(0.0))
                            )
                        if lane_id == Int32(0):
                            sb = (grp * Int32(8) + Int32(h * 4 + rr)) * Int32(8) + gwarp
                            smem_f32[sb] = d
            cute.arch.sync_threads()
            if tidx < Int32(16):
                out_row = rbase + tidx
                if cutlass.const_expr(not has_tail) or (out_row < Int32(vocab_local)):
                    sb = tidx * Int32(8)
                    tot = (
                        smem_f32[sb]
                        + smem_f32[sb + Int32(1)]
                        + smem_f32[sb + Int32(2)]
                        + smem_f32[sb + Int32(3)]
                        + smem_f32[sb + Int32(4)]
                        + smem_f32[sb + Int32(5)]
                        + smem_f32[sb + Int32(6)]
                        + smem_f32[sb + Int32(7)]
                    )
                    st_global_u16(
                        out_addr + Int64(out_row) * Int64(2), f32_to_bf16_u32(tot)
                    )
            cute.arch.sync_threads()
            task = task + Int32(num_blocks)
    else:
        # FP8 (per-tensor / block-128): 128 thr/row (4 groups x 4 rows = 16 rows/CTA)
        grp = tidx >> Int32(7)  # 0..3
        gtid = tidx & Int32(127)  # 0..127
        gwarp = gtid >> Int32(5)  # 0..3
        k_byte_w = Int64(gtid) * Int64(16)
        k_byte_x = Int64(gtid) * Int64(32)
        k_blk = gtid >> Int32(3)  # 0..15
        xa0, xa1, xa2, xa3 = ld_global_v4(x_addr + k_byte_x)
        xb0, xb1, xb2, xb3 = ld_global_v4(x_addr + k_byte_x + Int64(16))
        row_stride: cutlass.Constexpr[int] = HIDDEN  # 2048 bytes
        sc_pt = (
            ld_global_f32(s_addr) if cutlass.const_expr(fp8_mode == 1) else Float32(1.0)
        )

        task = bidx
        while task < Int32(num_tasks):
            rbase = task * Int32(16)
            r_cur = rbase + grp * Int32(4)
            sc = sc_pt
            if cutlass.const_expr(fp8_mode == 2):  # noqa: SIM102
                if cutlass.const_expr(not has_tail) or (r_cur < Int32(vocab_local)):
                    sc = ld_global_f32(
                        s_addr
                        + Int64((r_cur >> Int32(7)) * Int32(16) + k_blk) * Int64(4)
                    )
            if cutlass.const_expr(not has_tail) or (
                r_cur + Int32(3) < Int32(vocab_local)
            ):
                w0 = w_addr + Int64(r_cur) * Int64(row_stride) + k_byte_w
                u00, u01, u02, u03 = ld_global_v4_nc(w0)
                u10, u11, u12, u13 = ld_global_v4_nc(w0 + Int64(row_stride))
                u20, u21, u22, u23 = ld_global_v4_nc(w0 + Int64(2 * row_stride))
                u30, u31, u32, u33 = ld_global_v4_nc(w0 + Int64(3 * row_stride))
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
                        u00,
                        u01,
                        u02,
                        u03,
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
                        u10,
                        u11,
                        u12,
                        u13,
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
                        u20,
                        u21,
                        u22,
                        u23,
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
                        u30,
                        u31,
                        u32,
                        u33,
                        Float32(0.0),
                    )
                    * sc
                )
                if lane_id == Int32(0):
                    sb = (grp * Int32(4)) * Int32(4) + gwarp
                    smem_f32[sb] = d0
                    smem_f32[sb + Int32(4)] = d1
                    smem_f32[sb + Int32(8)] = d2
                    smem_f32[sb + Int32(12)] = d3
            else:
                for rr in cutlass.range_constexpr(4):
                    row_i = r_cur + Int32(rr)
                    d = Float32(0.0)
                    if row_i < Int32(vocab_local):
                        w_p = w_addr + Int64(row_i) * Int64(row_stride) + k_byte_w
                        u0, u1, u2, u3 = ld_global_v4_nc(w_p)
                        sc_r = sc
                        if cutlass.const_expr(fp8_mode == 2):  # noqa: SIM102
                            sc_r = ld_global_f32(
                                s_addr
                                + Int64((row_i >> Int32(7)) * Int32(16) + k_blk)
                                * Int64(4)
                            )
                        d = warp_reduce_sum_f32(
                            dot16_bf16_fp8(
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
                            * sc_r
                        )
                    if lane_id == Int32(0):
                        sb = (grp * Int32(4) + Int32(rr)) * Int32(4) + gwarp
                        smem_f32[sb] = d
            cute.arch.sync_threads()
            if tidx < Int32(16):
                out_row = rbase + tidx
                if cutlass.const_expr(not has_tail) or (out_row < Int32(vocab_local)):
                    sb = tidx * Int32(4)
                    tot = (
                        smem_f32[sb]
                        + smem_f32[sb + Int32(1)]
                        + smem_f32[sb + Int32(2)]
                        + smem_f32[sb + Int32(3)]
                    )
                    st_global_u16(
                        out_addr + Int64(out_row) * Int64(2), f32_to_bf16_u32(tot)
                    )
            cute.arch.sync_threads()
            task = task + Int32(num_blocks)


@cute.jit
def _warp_argmax_16(val: Float32, idx: Int32) -> tuple[Float32, Int32]:
    for off in cutlass.range_constexpr(4):
        step: cutlass.Constexpr[int] = 8 >> off
        o_val = cute.arch.shuffle_sync_bfly(val, offset=step)
        o_idx = cute.arch.shuffle_sync_bfly(idx, offset=step)
        if (o_val > val) or ((o_val == val) and (o_idx < idx)):
            val = o_val
            idx = o_idx
    return val, idx


@cute.jit
def _warp_argmax_32(val: Float32, idx: Int32) -> tuple[Float32, Int32]:
    for off in cutlass.range_constexpr(5):
        step: cutlass.Constexpr[int] = 16 >> off
        o_val = cute.arch.shuffle_sync_bfly(val, offset=step)
        o_idx = cute.arch.shuffle_sync_bfly(idx, offset=step)
        if (o_val > val) or ((o_val == val) and (o_idx < idx)):
            val = o_val
            idx = o_idx
    return val, idx


@cute.jit
def stage_lm_head_argmax(
    x_addr: Int64,
    w_addr: Int64,
    argmax_out_addr: Int64,
    partial_buf_addr: Int64,
    vocab_meta: Int64,
    sync_addr: Int64,
    phase: Uint64,
    smem_f32: cute.Tensor,
    bidx: Int32,
    tidx: Int32,
    num_blocks: cutlass.Constexpr[int],
    vocab_local: cutlass.Constexpr[int],
    s_addr: Int64 = _ZERO_I64,
    fp8_mode: cutlass.Constexpr[int] = 0,
    tp_size: cutlass.Constexpr[int] = 1,
    peer_bases_addr: Int64 = _ZERO_I64,
    tp_rank: Int32 = _ZERO_I32,
    p2p_phase: Uint64 = _ZERO_U64,
) -> tuple[Uint64, Uint64]:
    """Fused `M == 1` LM Head + in-kernel local/NVLink-P2P global argmax.

    Skips writing the 496 KB logits tensor and skips standalone `greedy_argmax`
    and NCCL AllGather entirely: each CTA tracks its running `(best_val, best_idx)`
    in registers (matching BF16 logit rounding, NaN -> -inf, first-index tie break),
    reduces across CTAs in L2 scratch, and (for `TP > 1`) exchanges only 8 bytes
    per rank over NVLink P2P (`4.46 us`) to emit the final `int64` global token ID.
    """
    lane_id = tidx & Int32(31)
    num_tasks: cutlass.Constexpr[int] = (vocab_local + 15) // 16
    has_tail: cutlass.Constexpr[bool] = (vocab_local % 16) != 0
    vocab_start = Int32(vocab_meta & Int64(0xFFFFFFFF))
    valid_local = Int32((vocab_meta >> Int64(32)) & Int64(0xFFFFFFFF))

    best_val = Float32(-1e38)
    best_idx = Int32(0x7FFFFFFF)

    if cutlass.const_expr(fp8_mode == 0):
        grp = tidx >> Int32(8)
        gtid = tidx & Int32(255)
        gwarp = gtid >> Int32(5)
        k_byte = Int64(gtid) * Int64(16)
        x0, x1, x2, x3 = ld_global_v4(x_addr + k_byte)
        row_stride: cutlass.Constexpr[int] = HIDDEN * 2

        task = bidx
        while task < Int32(num_tasks):
            rbase = task * Int32(16)
            row0 = rbase + grp * Int32(8)
            for h in cutlass.range_constexpr(2):
                r_cur = row0 + Int32(h * 4)
                if cutlass.const_expr(not has_tail) or (
                    r_cur + Int32(3) < Int32(vocab_local)
                ):
                    w0 = w_addr + Int64(r_cur) * Int64(row_stride) + k_byte
                    u00, u01, u02, u03 = ld_global_v4_nc(w0)
                    u10, u11, u12, u13 = ld_global_v4_nc(w0 + Int64(row_stride))
                    u20, u21, u22, u23 = ld_global_v4_nc(w0 + Int64(2 * row_stride))
                    u30, u31, u32, u33 = ld_global_v4_nc(w0 + Int64(3 * row_stride))
                    d0 = warp_reduce_sum_f32(
                        dot8_bf16(x0, x1, x2, x3, u00, u01, u02, u03, Float32(0.0))
                    )
                    d1 = warp_reduce_sum_f32(
                        dot8_bf16(x0, x1, x2, x3, u10, u11, u12, u13, Float32(0.0))
                    )
                    d2 = warp_reduce_sum_f32(
                        dot8_bf16(x0, x1, x2, x3, u20, u21, u22, u23, Float32(0.0))
                    )
                    d3 = warp_reduce_sum_f32(
                        dot8_bf16(x0, x1, x2, x3, u30, u31, u32, u33, Float32(0.0))
                    )
                    if lane_id == Int32(0):
                        sb = (grp * Int32(8) + Int32(h * 4)) * Int32(8) + gwarp
                        smem_f32[sb] = d0
                        smem_f32[sb + Int32(8)] = d1
                        smem_f32[sb + Int32(16)] = d2
                        smem_f32[sb + Int32(24)] = d3
                else:
                    for rr in cutlass.range_constexpr(4):
                        row_i = r_cur + Int32(rr)
                        d = Float32(0.0)
                        if row_i < Int32(vocab_local):
                            w_p = w_addr + Int64(row_i) * Int64(row_stride) + k_byte
                            u0, u1, u2, u3 = ld_global_v4_nc(w_p)
                            d = warp_reduce_sum_f32(
                                dot8_bf16(x0, x1, x2, x3, u0, u1, u2, u3, Float32(0.0))
                            )
                        if lane_id == Int32(0):
                            sb = (grp * Int32(8) + Int32(h * 4 + rr)) * Int32(8) + gwarp
                            smem_f32[sb] = d
            cute.arch.sync_threads()
            if tidx < Int32(16):
                out_row = rbase + tidx
                if out_row < valid_local:
                    sb = tidx * Int32(8)
                    tot = f32_round_bf16(
                        smem_f32[sb]
                        + smem_f32[sb + Int32(1)]
                        + smem_f32[sb + Int32(2)]
                        + smem_f32[sb + Int32(3)]
                        + smem_f32[sb + Int32(4)]
                        + smem_f32[sb + Int32(5)]
                        + smem_f32[sb + Int32(6)]
                        + smem_f32[sb + Int32(7)]
                    )
                    g_idx = vocab_start + out_row
                    if (tot == tot) and (
                        (tot > best_val) or ((tot == best_val) and (g_idx < best_idx))
                    ):
                        best_val = tot
                        best_idx = g_idx
            cute.arch.sync_threads()
            task = task + Int32(num_blocks)
    else:
        grp = tidx >> Int32(7)
        gtid = tidx & Int32(127)
        gwarp = gtid >> Int32(5)
        k_byte_w = Int64(gtid) * Int64(16)
        k_byte_x = Int64(gtid) * Int64(32)
        k_blk = gtid >> Int32(3)
        xa0, xa1, xa2, xa3 = ld_global_v4(x_addr + k_byte_x)
        xb0, xb1, xb2, xb3 = ld_global_v4(x_addr + k_byte_x + Int64(16))
        row_stride: cutlass.Constexpr[int] = HIDDEN
        sc_pt = (
            ld_global_f32(s_addr) if cutlass.const_expr(fp8_mode == 1) else Float32(1.0)
        )

        task = bidx
        while task < Int32(num_tasks):
            rbase = task * Int32(16)
            r_cur = rbase + grp * Int32(4)
            sc = sc_pt
            if cutlass.const_expr(fp8_mode == 2):  # noqa: SIM102
                if cutlass.const_expr(not has_tail) or (r_cur < Int32(vocab_local)):
                    sc = ld_global_f32(
                        s_addr
                        + Int64((r_cur >> Int32(7)) * Int32(16) + k_blk) * Int64(4)
                    )
            if cutlass.const_expr(not has_tail) or (
                r_cur + Int32(3) < Int32(vocab_local)
            ):
                w0 = w_addr + Int64(r_cur) * Int64(row_stride) + k_byte_w
                u00, u01, u02, u03 = ld_global_v4_nc(w0)
                u10, u11, u12, u13 = ld_global_v4_nc(w0 + Int64(row_stride))
                u20, u21, u22, u23 = ld_global_v4_nc(w0 + Int64(2 * row_stride))
                u30, u31, u32, u33 = ld_global_v4_nc(w0 + Int64(3 * row_stride))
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
                        u00,
                        u01,
                        u02,
                        u03,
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
                        u10,
                        u11,
                        u12,
                        u13,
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
                        u20,
                        u21,
                        u22,
                        u23,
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
                        u30,
                        u31,
                        u32,
                        u33,
                        Float32(0.0),
                    )
                    * sc
                )
                if lane_id == Int32(0):
                    sb = (grp * Int32(4)) * Int32(4) + gwarp
                    smem_f32[sb] = d0
                    smem_f32[sb + Int32(4)] = d1
                    smem_f32[sb + Int32(8)] = d2
                    smem_f32[sb + Int32(12)] = d3
            else:
                for rr in cutlass.range_constexpr(4):
                    row_i = r_cur + Int32(rr)
                    d = Float32(0.0)
                    if row_i < Int32(vocab_local):
                        w_p = w_addr + Int64(row_i) * Int64(row_stride) + k_byte_w
                        u0, u1, u2, u3 = ld_global_v4_nc(w_p)
                        sc_r = sc
                        if cutlass.const_expr(fp8_mode == 2):
                            sc_r = ld_global_f32(
                                s_addr
                                + Int64((row_i >> Int32(7)) * Int32(16) + k_blk)
                                * Int64(4)
                            )
                        d = warp_reduce_sum_f32(
                            dot16_bf16_fp8(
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
                            * sc_r
                        )
                    if lane_id == Int32(0):
                        sb = (grp * Int32(4) + Int32(rr)) * Int32(4) + gwarp
                        smem_f32[sb] = d
            cute.arch.sync_threads()
            if tidx < Int32(16):
                out_row = rbase + tidx
                if out_row < valid_local:
                    sb = tidx * Int32(4)
                    tot = f32_round_bf16(
                        smem_f32[sb]
                        + smem_f32[sb + Int32(1)]
                        + smem_f32[sb + Int32(2)]
                        + smem_f32[sb + Int32(3)]
                    )
                    g_idx = vocab_start + out_row
                    if (tot == tot) and (
                        (tot > best_val) or ((tot == best_val) and (g_idx < best_idx))
                    ):
                        best_val = tot
                        best_idx = g_idx
            cute.arch.sync_threads()
            task = task + Int32(num_blocks)

    # Reduce 16 lanes in warp 0 -> 1 (val, global_idx) pair per CTA
    if tidx < Int32(32):
        cta_v, cta_i = _warp_argmax_16(best_val, best_idx)
        if lane_id == Int32(0):
            st_global_f32(partial_buf_addr + Int64(bidx) * Int64(8), cta_v)
            st_global_i32(partial_buf_addr + Int64(bidx) * Int64(8) + Int64(4), cta_i)

    phase = grid_barrier(sync_addr, phase, num_blocks, bidx, tidx)

    # CTA 0 reduces all `num_blocks` CTA partials in warp 0
    if cutlass.const_expr(tp_size == 1):
        if bidx == Int32(0) and tidx < Int32(32):
            v = Float32(-1e38)
            ix = Int32(0x7FFFFFFF)
            c = lane_id
            while c < Int32(num_blocks):
                cv = ld_global_f32(partial_buf_addr + Int64(c) * Int64(8))
                ci = ld_global_i32(partial_buf_addr + Int64(c) * Int64(8) + Int64(4))
                if (cv > v) or ((cv == v) and (ci < ix)):
                    v = cv
                    ix = ci
                c = c + Int32(32)
            _, win_i = _warp_argmax_32(v, ix)
            if lane_id == Int32(0):
                st_global_i64(
                    argmax_out_addr,
                    Int64(win_i if win_i < Int32(0x7FFFFFFF) else Int32(0)),
                )
    else:
        arg_slot_off = Int64(P2P_PAYLOAD_OFF) + Int64(
            Int32(p2p_phase & Uint64(3))
        ) * Int64(P2P_SLOT_BYTES)
        if bidx == Int32(0) and tidx < Int32(32):
            v = Float32(-1e38)
            ix = Int32(0x7FFFFFFF)
            c = lane_id
            while c < Int32(num_blocks):
                cv = ld_global_f32(partial_buf_addr + Int64(c) * Int64(8))
                ci = ld_global_i32(partial_buf_addr + Int64(c) * Int64(8) + Int64(4))
                if (cv > v) or ((cv == v) and (ci < ix)):
                    v = cv
                    ix = ci
                c = c + Int32(32)
            win_v, win_i = _warp_argmax_32(v, ix)
            if lane_id == Int32(0):
                my_slot = (
                    ld_global_i64(peer_bases_addr + Int64(tp_rank) * Int64(8))
                    + arg_slot_off
                )
                st_global_f32(my_slot, win_v)
                st_global_i32(my_slot + Int64(4), win_i)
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
        if bidx == Int32(0) and tidx == Int32(0):
            gv = Float32(-1e38)
            gi = Int32(0x7FFFFFFF)
            for pr in cutlass.range_constexpr(tp_size):
                pslot = ld_global_i64(peer_bases_addr + Int64(pr * 8)) + arg_slot_off
                pv = ld_global_f32(pslot)
                pi = ld_global_i32(pslot + Int64(4))
                if (pv > gv) or ((pv == gv) and (pi < gi)):
                    gv = pv
                    gi = pi
            st_global_i64(
                argmax_out_addr,
                Int64(gi if gi < Int32(0x7FFFFFFF) else Int32(0)),
            )

    return phase, p2p_phase
