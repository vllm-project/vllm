# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent SM90 CuTe-DSL LM Head projection stage (`[vocab_local, 2048]`).

Fused directly at the tail of Launch 10 (`SM90MonoDecode`, `final_mix=True`) and
MTP Draft Launch 2 (`SM90MonoMTP`, `final_mix=True`) for `M = 1..16` so
`Final HC Combine -> Final HC GemmaRMSNorm -> Final HC Mix -> LM Head (+ P2P Argmax)`
executes inside a single persistent SM90 kernel with zero standalone `lm_head` launch
and zero `sample_out` HBM3 roundtrip:

- `M == 1`:
  - BF16 (`fp8_mode == 0`): 256 thr/row (2 groups x 8 rows = 16 rows/CTA, 64 KB/CTA
    in flight, `x` resident in 4 uint32 regs), sustaining ~3.72-3.75 TB/s on H20.
  - FP8 (`fp8_mode == 1` per-tensor or `2` block-128x128): 128 thr/row (4 groups x
    4 rows = 16 rows/CTA, 16 FP8/thr hardware `cvt.rn.f16x2.e4m3x2`).
- `2 <= M <= 8`:
  - 16 Split-K warps x 128 K/warp SM90 Tensor Core `mma.sync.m16n8k16` (16 vocab
    rows/CTA = 64 KB/CTA in flight) with `X[M, 2048]` **100% register-resident**
    (16 uint32 regs/thread, zero `X` global loads across all 62K-124K vocab rows!).
- `9 <= M <= 16`:
  - 2 row tiles (32 vocab rows/CTA) x 8 Split-K warps dual-N-tile `mma.sync.m16n8k16`
    reading `W_lm_head` strictly once across all `M` tokens.
- For `stage_lm_head_argmax`, epilogue threads are permanently pinned to a fixed
  token `v`, tracking running `(best_val, best_idx)` in registers and reducing all
  `M` tokens in parallel across warps/CTAs and NVLink P2P (`8 * M` bytes/rank).
"""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, Uint64

from ..config import HIDDEN
from ..sync import (
    P2P_PAYLOAD_OFF,
    P2P_SLOT_BYTES,
    dot8_bf16,
    dot16_bf16_fp8,
    f32_round_bf16,
    f32_to_bf16_u32,
    fp8x4_to_bf16x4,
    grid_barrier,
    ld_global_f32,
    ld_global_i32,
    ld_global_i64,
    ld_global_v2_nc,
    ld_global_v4,
    ld_global_v4_nc,
    mma_m16n8k16_bf16,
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
def _lm_head_mma_16sk_tile(
    w_addr: Int64,
    s_addr: Int64,
    row_tile_base: Int32,
    row0: Int32,
    sk: Int32,
    k_base: Int32,
    x00: Uint32,
    x01: Uint32,
    x02: Uint32,
    x03: Uint32,
    x10: Uint32,
    x11: Uint32,
    x12: Uint32,
    x13: Uint32,
    x20: Uint32,
    x21: Uint32,
    x22: Uint32,
    x23: Uint32,
    x30: Uint32,
    x31: Uint32,
    x32: Uint32,
    x33: Uint32,
    vocab_local: cutlass.Constexpr[int],
    fp8_mode: cutlass.Constexpr[int],
    has_tail: cutlass.Constexpr[bool],
) -> tuple[Float32, Float32, Float32, Float32]:
    """Compute one 16-row x `M<=8` tile (`128 K/warp`) using register-resident `X`."""
    w_stride: cutlass.Constexpr[int] = HIDDEN if fp8_mode != 0 else HIDDEN * 2
    w_elem_bytes: cutlass.Constexpr[int] = 1 if fp8_mode != 0 else 2

    row8 = row0 + Int32(8)
    valid0 = cutlass.const_expr(not has_tail) or (row0 < Int32(vocab_local))
    valid8 = cutlass.const_expr(not has_tail) or (row8 < Int32(vocab_local))
    w0_p = w_addr + Int64(row0) * Int64(w_stride) + Int64(k_base) * Int64(w_elem_bytes)
    w8_p = w0_p + Int64(8 * w_stride)

    c0 = Float32(0.0)
    c1 = Float32(0.0)
    c2 = Float32(0.0)
    c3 = Float32(0.0)

    if cutlass.const_expr(fp8_mode == 0):
        # Chunk 0 + 1 (64 K = 128 B/row)
        a00 = Uint32(0)
        a01 = Uint32(0)
        a02 = Uint32(0)
        a03 = Uint32(0)
        a10 = Uint32(0)
        a11 = Uint32(0)
        a12 = Uint32(0)
        a13 = Uint32(0)
        if valid0:
            a00, a01, a02, a03 = ld_global_v4_nc(w0_p)
            a10, a11, a12, a13 = ld_global_v4_nc(w0_p + Int64(64))
        b00 = Uint32(0)
        b01 = Uint32(0)
        b02 = Uint32(0)
        b03 = Uint32(0)
        b10 = Uint32(0)
        b11 = Uint32(0)
        b12 = Uint32(0)
        b13 = Uint32(0)
        if valid8:
            b00, b01, b02, b03 = ld_global_v4_nc(w8_p)
            b10, b11, b12, b13 = ld_global_v4_nc(w8_p + Int64(64))
        c0, c1, c2, c3 = mma_m16n8k16_bf16(a00, b00, a01, b01, x00, x01, c0, c1, c2, c3)
        c0, c1, c2, c3 = mma_m16n8k16_bf16(a02, b02, a03, b03, x02, x03, c0, c1, c2, c3)
        # Software-pipeline chunk 2 (+128) while chunk 1 MMAs run
        if valid0:
            a00, a01, a02, a03 = ld_global_v4_nc(w0_p + Int64(128))
        if valid8:
            b00, b01, b02, b03 = ld_global_v4_nc(w8_p + Int64(128))
        c0, c1, c2, c3 = mma_m16n8k16_bf16(a10, b10, a11, b11, x10, x11, c0, c1, c2, c3)
        c0, c1, c2, c3 = mma_m16n8k16_bf16(a12, b12, a13, b13, x12, x13, c0, c1, c2, c3)
        # Software-pipeline chunk 3 (+192) while chunk 2 MMAs run
        if valid0:
            a10, a11, a12, a13 = ld_global_v4_nc(w0_p + Int64(192))
        if valid8:
            b10, b11, b12, b13 = ld_global_v4_nc(w8_p + Int64(192))
        c0, c1, c2, c3 = mma_m16n8k16_bf16(a00, b00, a01, b01, x20, x21, c0, c1, c2, c3)
        c0, c1, c2, c3 = mma_m16n8k16_bf16(a02, b02, a03, b03, x22, x23, c0, c1, c2, c3)
        c0, c1, c2, c3 = mma_m16n8k16_bf16(a10, b10, a11, b11, x30, x31, c0, c1, c2, c3)
        c0, c1, c2, c3 = mma_m16n8k16_bf16(a12, b12, a13, b13, x32, x33, c0, c1, c2, c3)
    else:
        # Exactly 1x 128-K block per warp -> single scale multiply!
        a00 = Uint32(0)
        a01 = Uint32(0)
        a02 = Uint32(0)
        a03 = Uint32(0)
        a10 = Uint32(0)
        a11 = Uint32(0)
        a12 = Uint32(0)
        a13 = Uint32(0)
        if valid0:
            u0, u1 = ld_global_v2_nc(w0_p)
            a00, a01 = fp8x4_to_bf16x4(u0)
            a02, a03 = fp8x4_to_bf16x4(u1)
            u2, u3 = ld_global_v2_nc(w0_p + Int64(32))
            a10, a11 = fp8x4_to_bf16x4(u2)
            a12, a13 = fp8x4_to_bf16x4(u3)
        b00 = Uint32(0)
        b01 = Uint32(0)
        b02 = Uint32(0)
        b03 = Uint32(0)
        b10 = Uint32(0)
        b11 = Uint32(0)
        b12 = Uint32(0)
        b13 = Uint32(0)
        if valid8:
            v0, v1 = ld_global_v2_nc(w8_p)
            b00, b01 = fp8x4_to_bf16x4(v0)
            b02, b03 = fp8x4_to_bf16x4(v1)
            v2, v3 = ld_global_v2_nc(w8_p + Int64(32))
            b10, b11 = fp8x4_to_bf16x4(v2)
            b12, b13 = fp8x4_to_bf16x4(v3)
        c0, c1, c2, c3 = mma_m16n8k16_bf16(a00, b00, a01, b01, x00, x01, c0, c1, c2, c3)
        c0, c1, c2, c3 = mma_m16n8k16_bf16(a02, b02, a03, b03, x02, x03, c0, c1, c2, c3)
        c0, c1, c2, c3 = mma_m16n8k16_bf16(a10, b10, a11, b11, x10, x11, c0, c1, c2, c3)
        c0, c1, c2, c3 = mma_m16n8k16_bf16(a12, b12, a13, b13, x12, x13, c0, c1, c2, c3)
        if valid0:
            u0, u1 = ld_global_v2_nc(w0_p + Int64(64))
            a00, a01 = fp8x4_to_bf16x4(u0)
            a02, a03 = fp8x4_to_bf16x4(u1)
            u2, u3 = ld_global_v2_nc(w0_p + Int64(96))
            a10, a11 = fp8x4_to_bf16x4(u2)
            a12, a13 = fp8x4_to_bf16x4(u3)
        if valid8:
            v0, v1 = ld_global_v2_nc(w8_p + Int64(64))
            b00, b01 = fp8x4_to_bf16x4(v0)
            b02, b03 = fp8x4_to_bf16x4(v1)
            v2, v3 = ld_global_v2_nc(w8_p + Int64(96))
            b10, b11 = fp8x4_to_bf16x4(v2)
            b12, b13 = fp8x4_to_bf16x4(v3)
        c0, c1, c2, c3 = mma_m16n8k16_bf16(a00, b00, a01, b01, x20, x21, c0, c1, c2, c3)
        c0, c1, c2, c3 = mma_m16n8k16_bf16(a02, b02, a03, b03, x22, x23, c0, c1, c2, c3)
        c0, c1, c2, c3 = mma_m16n8k16_bf16(a10, b10, a11, b11, x30, x31, c0, c1, c2, c3)
        c0, c1, c2, c3 = mma_m16n8k16_bf16(a12, b12, a13, b13, x32, x33, c0, c1, c2, c3)
        sc = Float32(1.0)
        if cutlass.const_expr(fp8_mode == 1):
            sc = ld_global_f32(s_addr)
        else:
            if cutlass.const_expr(not has_tail) or (row_tile_base < Int32(vocab_local)):
                sc = ld_global_f32(
                    s_addr
                    + Int64((row_tile_base >> Int32(7)) * Int32(16) + sk) * Int64(4)
                )
        c0 = c0 * sc
        c1 = c1 * sc
        c2 = c2 * sc
        c3 = c3 * sc

    return c0, c1, c2, c3


@cute.jit
def _lm_head_mma_tile_k(
    x_addr: Int64,
    w_addr: Int64,
    s_addr: Int64,
    row_tile_base: Int32,
    row0: Int32,
    sk: Int32,
    grp: Int32,
    k_base: Int32,
    num_tokens: cutlass.Constexpr[int],
    vocab_local: cutlass.Constexpr[int],
    fp8_mode: cutlass.Constexpr[int],
    has_tail: cutlass.Constexpr[bool],
) -> tuple[Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32]:
    """Compute one 16-row x `M>8` dual-N-tile (`256 K/warp`) reading `W` once."""
    x_stride: cutlass.Constexpr[int] = HIDDEN * 2  # 4096 bytes
    w_stride: cutlass.Constexpr[int] = HIDDEN if fp8_mode != 0 else HIDDEN * 2
    w_elem_bytes: cutlass.Constexpr[int] = 1 if fp8_mode != 0 else 2

    row8 = row0 + Int32(8)
    valid0 = cutlass.const_expr(not has_tail) or (row0 < Int32(vocab_local))
    valid8 = cutlass.const_expr(not has_tail) or (row8 < Int32(vocab_local))
    w0_p = w_addr + Int64(row0) * Int64(w_stride) + Int64(k_base) * Int64(w_elem_bytes)
    w8_p = w0_p + Int64(8 * w_stride)
    xb0 = x_addr + Int64(grp) * Int64(x_stride) + Int64(k_base) * Int64(2)
    xb1 = x_addr + Int64(grp + Int32(8)) * Int64(x_stride) + Int64(k_base) * Int64(2)
    need_x1 = cutlass.const_expr(num_tokens >= 16) or (
        grp + Int32(8) < Int32(num_tokens)
    )

    c0 = Float32(0.0)
    c1 = Float32(0.0)
    c2 = Float32(0.0)
    c3 = Float32(0.0)
    d0 = Float32(0.0)
    d1 = Float32(0.0)
    d2 = Float32(0.0)
    d3 = Float32(0.0)

    if cutlass.const_expr(fp8_mode == 0):
        for chunk in cutlass.range_constexpr(4):
            off = Int64(chunk * 128)
            a00 = Uint32(0)
            a01 = Uint32(0)
            a02 = Uint32(0)
            a03 = Uint32(0)
            a10 = Uint32(0)
            a11 = Uint32(0)
            a12 = Uint32(0)
            a13 = Uint32(0)
            if valid0:
                a00, a01, a02, a03 = ld_global_v4_nc(w0_p + off)
                a10, a11, a12, a13 = ld_global_v4_nc(w0_p + off + Int64(64))

            b00 = Uint32(0)
            b01 = Uint32(0)
            b02 = Uint32(0)
            b03 = Uint32(0)
            b10 = Uint32(0)
            b11 = Uint32(0)
            b12 = Uint32(0)
            b13 = Uint32(0)
            if valid8:
                b00, b01, b02, b03 = ld_global_v4_nc(w8_p + off)
                b10, b11, b12, b13 = ld_global_v4_nc(w8_p + off + Int64(64))

            x00, x01, x02, x03 = ld_global_v4(xb0 + off)
            c0, c1, c2, c3 = mma_m16n8k16_bf16(
                a00, b00, a01, b01, x00, x01, c0, c1, c2, c3
            )
            c0, c1, c2, c3 = mma_m16n8k16_bf16(
                a02, b02, a03, b03, x02, x03, c0, c1, c2, c3
            )
            y00 = Uint32(0)
            y01 = Uint32(0)
            y02 = Uint32(0)
            y03 = Uint32(0)
            if need_x1:
                y00, y01, y02, y03 = ld_global_v4(xb1 + off)
            d0, d1, d2, d3 = mma_m16n8k16_bf16(
                a00, b00, a01, b01, y00, y01, d0, d1, d2, d3
            )
            d0, d1, d2, d3 = mma_m16n8k16_bf16(
                a02, b02, a03, b03, y02, y03, d0, d1, d2, d3
            )

            x00, x01, x02, x03 = ld_global_v4(xb0 + off + Int64(64))
            c0, c1, c2, c3 = mma_m16n8k16_bf16(
                a10, b10, a11, b11, x00, x01, c0, c1, c2, c3
            )
            c0, c1, c2, c3 = mma_m16n8k16_bf16(
                a12, b12, a13, b13, x02, x03, c0, c1, c2, c3
            )
            if need_x1:
                y00, y01, y02, y03 = ld_global_v4(xb1 + off + Int64(64))
            d0, d1, d2, d3 = mma_m16n8k16_bf16(
                a10, b10, a11, b11, y00, y01, d0, d1, d2, d3
            )
            d0, d1, d2, d3 = mma_m16n8k16_bf16(
                a12, b12, a13, b13, y02, y03, d0, d1, d2, d3
            )
    else:
        sc_pt = (
            ld_global_f32(s_addr) if cutlass.const_expr(fp8_mode == 1) else Float32(1.0)
        )
        for kb in cutlass.range_constexpr(2):
            p0 = Float32(0.0)
            p1 = Float32(0.0)
            p2 = Float32(0.0)
            p3 = Float32(0.0)
            q0 = Float32(0.0)
            q1 = Float32(0.0)
            q2 = Float32(0.0)
            q3 = Float32(0.0)
            for sub_c in cutlass.range_constexpr(2):
                ch: cutlass.Constexpr[int] = kb * 2 + sub_c
                off_x = Int64(ch * 128)
                off_w = Int64(ch * 64)
                a00 = Uint32(0)
                a01 = Uint32(0)
                a02 = Uint32(0)
                a03 = Uint32(0)
                a10 = Uint32(0)
                a11 = Uint32(0)
                a12 = Uint32(0)
                a13 = Uint32(0)
                if valid0:
                    u0, u1 = ld_global_v2_nc(w0_p + off_w)
                    a00, a01 = fp8x4_to_bf16x4(u0)
                    a02, a03 = fp8x4_to_bf16x4(u1)
                    u2, u3 = ld_global_v2_nc(w0_p + off_w + Int64(32))
                    a10, a11 = fp8x4_to_bf16x4(u2)
                    a12, a13 = fp8x4_to_bf16x4(u3)

                b00 = Uint32(0)
                b01 = Uint32(0)
                b02 = Uint32(0)
                b03 = Uint32(0)
                b10 = Uint32(0)
                b11 = Uint32(0)
                b12 = Uint32(0)
                b13 = Uint32(0)
                if valid8:
                    v0, v1 = ld_global_v2_nc(w8_p + off_w)
                    b00, b01 = fp8x4_to_bf16x4(v0)
                    b02, b03 = fp8x4_to_bf16x4(v1)
                    v2, v3 = ld_global_v2_nc(w8_p + off_w + Int64(32))
                    b10, b11 = fp8x4_to_bf16x4(v2)
                    b12, b13 = fp8x4_to_bf16x4(v3)

                x00, x01, x02, x03 = ld_global_v4(xb0 + off_x)
                p0, p1, p2, p3 = mma_m16n8k16_bf16(
                    a00, b00, a01, b01, x00, x01, p0, p1, p2, p3
                )
                p0, p1, p2, p3 = mma_m16n8k16_bf16(
                    a02, b02, a03, b03, x02, x03, p0, p1, p2, p3
                )
                y00 = Uint32(0)
                y01 = Uint32(0)
                y02 = Uint32(0)
                y03 = Uint32(0)
                if need_x1:
                    y00, y01, y02, y03 = ld_global_v4(xb1 + off_x)
                q0, q1, q2, q3 = mma_m16n8k16_bf16(
                    a00, b00, a01, b01, y00, y01, q0, q1, q2, q3
                )
                q0, q1, q2, q3 = mma_m16n8k16_bf16(
                    a02, b02, a03, b03, y02, y03, q0, q1, q2, q3
                )

                x00, x01, x02, x03 = ld_global_v4(xb0 + off_x + Int64(64))
                p0, p1, p2, p3 = mma_m16n8k16_bf16(
                    a10, b10, a11, b11, x00, x01, p0, p1, p2, p3
                )
                p0, p1, p2, p3 = mma_m16n8k16_bf16(
                    a12, b12, a13, b13, x02, x03, p0, p1, p2, p3
                )
                if need_x1:
                    y00, y01, y02, y03 = ld_global_v4(xb1 + off_x + Int64(64))
                q0, q1, q2, q3 = mma_m16n8k16_bf16(
                    a10, b10, a11, b11, y00, y01, q0, q1, q2, q3
                )
                q0, q1, q2, q3 = mma_m16n8k16_bf16(
                    a12, b12, a13, b13, y02, y03, q0, q1, q2, q3
                )
            sc = sc_pt
            if cutlass.const_expr(fp8_mode == 2):  # noqa: SIM102
                if cutlass.const_expr(not has_tail) or (
                    row_tile_base < Int32(vocab_local)
                ):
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
            d0 = d0 + q0 * sc
            d1 = d1 + q1 * sc
            d2 = d2 + q2 * sc
            d3 = d3 + q3 * sc

    return c0, c1, c2, c3, d0, d1, d2, d3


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
    num_tokens: cutlass.Constexpr[int] = 1,
) -> None:
    """Compute `M = 1..16` LM Head `[M, 2048] @ [vocab_local, 2048]^T`."""
    lane_id = tidx & Int32(31)

    if cutlass.const_expr(num_tokens == 1):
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
                                    dot8_bf16(
                                        x0, x1, x2, x3, u0, u1, u2, u3, Float32(0.0)
                                    )
                                )
                            if lane_id == Int32(0):
                                sb = (grp * Int32(8) + Int32(h * 4 + rr)) * Int32(
                                    8
                                ) + gwarp
                                smem_f32[sb] = d
                cute.arch.sync_threads()
                if tidx < Int32(16):
                    out_row = rbase + tidx
                    if cutlass.const_expr(not has_tail) or (
                        out_row < Int32(vocab_local)
                    ):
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
            # FP8 (per-tensor/block-128): 128 thr/row (4 groups x 4 rows = 16 rows/CTA)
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
                ld_global_f32(s_addr)
                if cutlass.const_expr(fp8_mode == 1)
                else Float32(1.0)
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
                    if cutlass.const_expr(not has_tail) or (
                        out_row < Int32(vocab_local)
                    ):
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
    elif cutlass.const_expr(num_tokens <= 8):
        # 2 <= M <= 8: 16 Split-K warps (128 K/warp), X 100% register-resident!
        sk = tidx >> Int32(5)  # 0..15
        grp = lane_id >> Int32(2)  # 0..7
        tid = lane_id & Int32(3)  # 0..3
        k_base = sk * Int32(128) + tid * Int32(8)
        sbase = (sk * Int32(32) + lane_id) * Int32(4)

        total_tiles: cutlass.Constexpr[int] = (vocab_local + 15) // 16
        has_tail: cutlass.Constexpr[bool] = (vocab_local % 16) != 0
        need_x0 = cutlass.const_expr(num_tokens >= 8) or (grp < Int32(num_tokens))
        xb = x_addr + Int64(grp) * Int64(HIDDEN * 2) + Int64(k_base) * Int64(2)
        x00 = Uint32(0)
        x01 = Uint32(0)
        x02 = Uint32(0)
        x03 = Uint32(0)
        x10 = Uint32(0)
        x11 = Uint32(0)
        x12 = Uint32(0)
        x13 = Uint32(0)
        x20 = Uint32(0)
        x21 = Uint32(0)
        x22 = Uint32(0)
        x23 = Uint32(0)
        x30 = Uint32(0)
        x31 = Uint32(0)
        x32 = Uint32(0)
        x33 = Uint32(0)
        if need_x0:
            x00, x01, x02, x03 = ld_global_v4(xb)
            x10, x11, x12, x13 = ld_global_v4(xb + Int64(64))
            x20, x21, x22, x23 = ld_global_v4(xb + Int64(128))
            x30, x31, x32, x33 = ld_global_v4(xb + Int64(192))

        ln = (tidx >> Int32(2)) & Int32(31)
        el = tidx & Int32(3)
        out_v = (ln & Int32(3)) * Int32(2) + (el & Int32(1))
        row_in_tile = (ln >> Int32(2)) + ((el >> Int32(1)) * Int32(8))

        tile = bidx
        while tile < Int32(total_tiles):
            row_tile_base = tile * Int32(16)
            row0 = row_tile_base + grp
            c0, c1, c2, c3 = _lm_head_mma_16sk_tile(
                w_addr,
                s_addr,
                row_tile_base,
                row0,
                sk,
                k_base,
                x00,
                x01,
                x02,
                x03,
                x10,
                x11,
                x12,
                x13,
                x20,
                x21,
                x22,
                x23,
                x30,
                x31,
                x32,
                x33,
                vocab_local,
                fp8_mode,
                has_tail,
            )

            smem_f32[sbase] = c0
            smem_f32[sbase + Int32(1)] = c1
            smem_f32[sbase + Int32(2)] = c2
            smem_f32[sbase + Int32(3)] = c3
            cute.arch.sync_threads()

            if tidx < Int32(128):
                out_row = row_tile_base + row_in_tile
                if (
                    cutlass.const_expr(num_tokens >= 8) or (out_v < Int32(num_tokens))
                ) and (
                    cutlass.const_expr(not has_tail) or (out_row < Int32(vocab_local))
                ):
                    tot = Float32(0.0)
                    for w in cutlass.range_constexpr(16):
                        tot = (
                            tot + smem_f32[(Int32(w) * Int32(32) + ln) * Int32(4) + el]
                        )
                    st_global_u16(
                        out_addr
                        + (Int64(out_v) * Int64(vocab_local) + Int64(out_row))
                        * Int64(2),
                        f32_to_bf16_u32(tot),
                    )
            cute.arch.sync_threads()
            tile = tile + Int32(num_blocks)
    else:
        # 9 <= M <= 16: dual-N-tile SM90 Tensor Core MMA (32 rows/CTA, 8 Split-K warps)
        warp_id = tidx >> Int32(5)  # 0..15
        rt = warp_id >> Int32(3)  # 0 or 1
        sk = warp_id & Int32(7)  # 0..7
        grp = lane_id >> Int32(2)  # 0..7
        tid = lane_id & Int32(3)  # 0..3
        k_base = sk * Int32(256) + tid * Int32(8)
        sbase = (warp_id * Int32(32) + lane_id) * Int32(4)

        total_tiles: cutlass.Constexpr[int] = (vocab_local + 31) // 32
        has_tail: cutlass.Constexpr[bool] = (vocab_local % 32) != 0

        rt_out = tidx >> Int32(7)
        ln = (tidx >> Int32(2)) & Int32(31)
        el = tidx & Int32(3)
        out_v = (ln & Int32(3)) * Int32(2) + (el & Int32(1))
        row_in_tile = (
            rt_out * Int32(16) + (ln >> Int32(2)) + ((el >> Int32(1)) * Int32(8))
        )
        w0_i = rt_out * Int32(8)

        tile = bidx
        while tile < Int32(total_tiles):
            row_tile_base = tile * Int32(32) + rt * Int32(16)
            row0 = row_tile_base + grp
            c0, c1, c2, c3, d0, d1, d2, d3 = _lm_head_mma_tile_k(
                x_addr,
                w_addr,
                s_addr,
                row_tile_base,
                row0,
                sk,
                grp,
                k_base,
                num_tokens,
                vocab_local,
                fp8_mode,
                has_tail,
            )

            smem_f32[sbase] = c0
            smem_f32[sbase + Int32(1)] = c1
            smem_f32[sbase + Int32(2)] = c2
            smem_f32[sbase + Int32(3)] = c3
            cute.arch.sync_threads()

            if tidx < Int32(256):
                out_row = tile * Int32(32) + row_in_tile
                if cutlass.const_expr(not has_tail) or (out_row < Int32(vocab_local)):
                    tot = Float32(0.0)
                    for w in cutlass.range_constexpr(8):
                        tot = (
                            tot
                            + smem_f32[
                                ((w0_i + Int32(w)) * Int32(32) + ln) * Int32(4) + el
                            ]
                        )
                    st_global_u16(
                        out_addr
                        + (Int64(out_v) * Int64(vocab_local) + Int64(out_row))
                        * Int64(2),
                        f32_to_bf16_u32(tot),
                    )
            cute.arch.sync_threads()

            smem_f32[sbase] = d0
            smem_f32[sbase + Int32(1)] = d1
            smem_f32[sbase + Int32(2)] = d2
            smem_f32[sbase + Int32(3)] = d3
            cute.arch.sync_threads()

            if tidx < Int32(256):
                out_row = tile * Int32(32) + row_in_tile
                out_v_hi = out_v + Int32(8)
                if (
                    cutlass.const_expr(num_tokens >= 16)
                    or (out_v_hi < Int32(num_tokens))
                ) and (
                    cutlass.const_expr(not has_tail) or (out_row < Int32(vocab_local))
                ):
                    tot = Float32(0.0)
                    for w in cutlass.range_constexpr(8):
                        tot = (
                            tot
                            + smem_f32[
                                ((w0_i + Int32(w)) * Int32(32) + ln) * Int32(4) + el
                            ]
                        )
                    st_global_u16(
                        out_addr
                        + (Int64(out_v_hi) * Int64(vocab_local) + Int64(out_row))
                        * Int64(2),
                        f32_to_bf16_u32(tot),
                    )
            cute.arch.sync_threads()
            tile = tile + Int32(num_blocks)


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
    num_tokens: cutlass.Constexpr[int] = 1,
    smem_i32=None,
) -> tuple[Uint64, Uint64]:
    """Fused `M = 1..16` LM Head + in-kernel local/NVLink-P2P global argmax.

    Skips writing the `[M, vocab_local]` logits tensor and skips standalone
    `greedy_argmax` and NCCL AllGather entirely: each CTA tracks running
    `(best_val, best_idx)` per token in registers (matching BF16 logit rounding,
    NaN -> -inf, first-index tie break), reduces across CTAs in L2 scratch, and
    (for `TP > 1`) exchanges only `8 * M` bytes per rank over NVLink P2P
    (`4.46 us`) to emit final `int64[M]` global token IDs.
    """
    warp_id = tidx >> Int32(5)
    lane_id = tidx & Int32(31)
    vocab_start = Int32(vocab_meta & Int64(0xFFFFFFFF))
    valid_local = Int32((vocab_meta >> Int64(32)) & Int64(0xFFFFFFFF))

    if cutlass.const_expr(num_tokens == 1):
        num_tasks: cutlass.Constexpr[int] = (vocab_local + 15) // 16
        has_tail: cutlass.Constexpr[bool] = (vocab_local % 16) != 0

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
                                    dot8_bf16(
                                        x0, x1, x2, x3, u0, u1, u2, u3, Float32(0.0)
                                    )
                                )
                            if lane_id == Int32(0):
                                sb = (grp * Int32(8) + Int32(h * 4 + rr)) * Int32(
                                    8
                                ) + gwarp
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
                            (tot > best_val)
                            or ((tot == best_val) and (g_idx < best_idx))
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
                ld_global_f32(s_addr)
                if cutlass.const_expr(fp8_mode == 1)
                else Float32(1.0)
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
                            (tot > best_val)
                            or ((tot == best_val) and (g_idx < best_idx))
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
                st_global_i32(
                    partial_buf_addr + Int64(bidx) * Int64(8) + Int64(4), cta_i
                )
    elif cutlass.const_expr(num_tokens <= 8):
        # 2 <= M <= 8: 16 Split-K warps (128 K/warp), X 100% register-resident!
        sk = warp_id  # 0..15
        grp = lane_id >> Int32(2)  # 0..7
        tid = lane_id & Int32(3)  # 0..3
        k_base = sk * Int32(128) + tid * Int32(8)
        sbase = (sk * Int32(32) + lane_id) * Int32(4)

        total_tiles: cutlass.Constexpr[int] = (vocab_local + 15) // 16
        has_tail: cutlass.Constexpr[bool] = (vocab_local % 16) != 0
        need_x0 = cutlass.const_expr(num_tokens >= 8) or (grp < Int32(num_tokens))
        xb = x_addr + Int64(grp) * Int64(HIDDEN * 2) + Int64(k_base) * Int64(2)
        x00 = Uint32(0)
        x01 = Uint32(0)
        x02 = Uint32(0)
        x03 = Uint32(0)
        x10 = Uint32(0)
        x11 = Uint32(0)
        x12 = Uint32(0)
        x13 = Uint32(0)
        x20 = Uint32(0)
        x21 = Uint32(0)
        x22 = Uint32(0)
        x23 = Uint32(0)
        x30 = Uint32(0)
        x31 = Uint32(0)
        x32 = Uint32(0)
        x33 = Uint32(0)
        if need_x0:
            x00, x01, x02, x03 = ld_global_v4(xb)
            x10, x11, x12, x13 = ld_global_v4(xb + Int64(64))
            x20, x21, x22, x23 = ld_global_v4(xb + Int64(128))
            x30, x31, x32, x33 = ld_global_v4(xb + Int64(192))

        ln = (tidx >> Int32(2)) & Int32(31)
        el = tidx & Int32(3)
        out_v = (ln & Int32(3)) * Int32(2) + (el & Int32(1))
        row_in_tile = (ln >> Int32(2)) + ((el >> Int32(1)) * Int32(8))

        best_val = Float32(-1e38)
        best_idx = Int32(0x7FFFFFFF)

        tile = bidx
        while tile < Int32(total_tiles):
            row_tile_base = tile * Int32(16)
            row0 = row_tile_base + grp
            c0, c1, c2, c3 = _lm_head_mma_16sk_tile(
                w_addr,
                s_addr,
                row_tile_base,
                row0,
                sk,
                k_base,
                x00,
                x01,
                x02,
                x03,
                x10,
                x11,
                x12,
                x13,
                x20,
                x21,
                x22,
                x23,
                x30,
                x31,
                x32,
                x33,
                vocab_local,
                fp8_mode,
                has_tail,
            )

            smem_f32[sbase] = c0
            smem_f32[sbase + Int32(1)] = c1
            smem_f32[sbase + Int32(2)] = c2
            smem_f32[sbase + Int32(3)] = c3
            cute.arch.sync_threads()

            if tidx < Int32(128):
                out_row = row_tile_base + row_in_tile
                if (
                    cutlass.const_expr(num_tokens >= 8) or (out_v < Int32(num_tokens))
                ) and (out_row < valid_local):
                    tot = Float32(0.0)
                    for w in cutlass.range_constexpr(16):
                        tot = (
                            tot + smem_f32[(Int32(w) * Int32(32) + ln) * Int32(4) + el]
                        )
                    tot = f32_round_bf16(tot)
                    g_idx = vocab_start + out_row
                    if (tot == tot) and (
                        (tot > best_val) or ((tot == best_val) and (g_idx < best_idx))
                    ):
                        best_val = tot
                        best_idx = g_idx
            cute.arch.sync_threads()
            tile = tile + Int32(num_blocks)

        # Reduce 16 threads per token in parallel across warps 0..num_tokens-1
        if tidx < Int32(128):
            slot_in_v = (ln >> Int32(2)) * Int32(2) + (el >> Int32(1))
            smem_f32[out_v * Int32(16) + slot_in_v] = best_val
            smem_i32[out_v * Int32(16) + slot_in_v] = best_idx
        cute.arch.sync_threads()

        if warp_id < Int32(num_tokens):
            lv = (
                smem_f32[warp_id * Int32(16) + lane_id]
                if lane_id < Int32(16)
                else Float32(-1e38)
            )
            li = (
                smem_i32[warp_id * Int32(16) + lane_id]
                if lane_id < Int32(16)
                else Int32(0x7FFFFFFF)
            )
            cta_v, cta_i = _warp_argmax_16(lv, li)
            if lane_id == Int32(0):
                off_p = (Int64(warp_id) * Int64(num_blocks) + Int64(bidx)) * Int64(8)
                st_global_f32(partial_buf_addr + off_p, cta_v)
                st_global_i32(partial_buf_addr + off_p + Int64(4), cta_i)
    else:
        # 9 <= M <= 16: dual-N-tile SM90 Tensor Core MMA + per-thread pinned argmax
        rt = warp_id >> Int32(3)  # 0 or 1
        sk = warp_id & Int32(7)  # 0..7
        grp = lane_id >> Int32(2)  # 0..7
        tid = lane_id & Int32(3)  # 0..3
        k_base = sk * Int32(256) + tid * Int32(8)
        sbase = (warp_id * Int32(32) + lane_id) * Int32(4)

        total_tiles: cutlass.Constexpr[int] = (vocab_local + 31) // 32
        has_tail: cutlass.Constexpr[bool] = (vocab_local % 32) != 0

        rt_out = tidx >> Int32(7)
        ln = (tidx >> Int32(2)) & Int32(31)
        el = tidx & Int32(3)
        out_v = (ln & Int32(3)) * Int32(2) + (el & Int32(1))
        row_in_tile = (
            rt_out * Int32(16) + (ln >> Int32(2)) + ((el >> Int32(1)) * Int32(8))
        )
        w0_i = rt_out * Int32(8)

        best_val_lo = Float32(-1e38)
        best_idx_lo = Int32(0x7FFFFFFF)
        best_val_hi = Float32(-1e38)
        best_idx_hi = Int32(0x7FFFFFFF)

        tile = bidx
        while tile < Int32(total_tiles):
            row_tile_base = tile * Int32(32) + rt * Int32(16)
            row0 = row_tile_base + grp
            c0, c1, c2, c3, d0, d1, d2, d3 = _lm_head_mma_tile_k(
                x_addr,
                w_addr,
                s_addr,
                row_tile_base,
                row0,
                sk,
                grp,
                k_base,
                num_tokens,
                vocab_local,
                fp8_mode,
                has_tail,
            )

            smem_f32[sbase] = c0
            smem_f32[sbase + Int32(1)] = c1
            smem_f32[sbase + Int32(2)] = c2
            smem_f32[sbase + Int32(3)] = c3
            cute.arch.sync_threads()

            if tidx < Int32(256):
                out_row = tile * Int32(32) + row_in_tile
                if out_row < valid_local:
                    tot = Float32(0.0)
                    for w in cutlass.range_constexpr(8):
                        tot = (
                            tot
                            + smem_f32[
                                ((w0_i + Int32(w)) * Int32(32) + ln) * Int32(4) + el
                            ]
                        )
                    tot = f32_round_bf16(tot)
                    g_idx = vocab_start + out_row
                    if (tot == tot) and (
                        (tot > best_val_lo)
                        or ((tot == best_val_lo) and (g_idx < best_idx_lo))
                    ):
                        best_val_lo = tot
                        best_idx_lo = g_idx
            cute.arch.sync_threads()

            smem_f32[sbase] = d0
            smem_f32[sbase + Int32(1)] = d1
            smem_f32[sbase + Int32(2)] = d2
            smem_f32[sbase + Int32(3)] = d3
            cute.arch.sync_threads()

            if tidx < Int32(256):
                out_row = tile * Int32(32) + row_in_tile
                out_v_hi = out_v + Int32(8)
                if (
                    cutlass.const_expr(num_tokens >= 16)
                    or (out_v_hi < Int32(num_tokens))
                ) and (out_row < valid_local):
                    tot = Float32(0.0)
                    for w in cutlass.range_constexpr(8):
                        tot = (
                            tot
                            + smem_f32[
                                ((w0_i + Int32(w)) * Int32(32) + ln) * Int32(4) + el
                            ]
                        )
                    tot = f32_round_bf16(tot)
                    g_idx = vocab_start + out_row
                    if (tot == tot) and (
                        (tot > best_val_hi)
                        or ((tot == best_val_hi) and (g_idx < best_idx_hi))
                    ):
                        best_val_hi = tot
                        best_idx_hi = g_idx
            cute.arch.sync_threads()

            tile = tile + Int32(num_blocks)

        # Reduce 32 threads per token in parallel across warps 0..num_tokens-1
        if tidx < Int32(256):
            slot_in_v = (
                rt_out * Int32(16) + (ln >> Int32(2)) * Int32(2) + (el >> Int32(1))
            )
            smem_f32[out_v * Int32(32) + slot_in_v] = best_val_lo
            smem_i32[out_v * Int32(32) + slot_in_v] = best_idx_lo
            smem_f32[(out_v + Int32(8)) * Int32(32) + slot_in_v] = best_val_hi
            smem_i32[(out_v + Int32(8)) * Int32(32) + slot_in_v] = best_idx_hi
        cute.arch.sync_threads()

        if warp_id < Int32(num_tokens):
            cta_v, cta_i = _warp_argmax_32(
                smem_f32[warp_id * Int32(32) + lane_id],
                smem_i32[warp_id * Int32(32) + lane_id],
            )
            if lane_id == Int32(0):
                off_p = (Int64(warp_id) * Int64(num_blocks) + Int64(bidx)) * Int64(8)
                st_global_f32(partial_buf_addr + off_p, cta_v)
                st_global_i32(partial_buf_addr + off_p + Int64(4), cta_i)

    phase = grid_barrier(sync_addr, phase, num_blocks, bidx, tidx)

    # CTA 0 reduces all `num_blocks` CTA partials for all `num_tokens` in parallel
    if cutlass.const_expr(tp_size == 1):
        if bidx == Int32(0) and warp_id < Int32(num_tokens):
            v = Float32(-1e38)
            ix = Int32(0x7FFFFFFF)
            base_p = partial_buf_addr + Int64(warp_id) * Int64(num_blocks) * Int64(8)
            c = lane_id
            while c < Int32(num_blocks):
                cv = ld_global_f32(base_p + Int64(c) * Int64(8))
                ci = ld_global_i32(base_p + Int64(c) * Int64(8) + Int64(4))
                if (cv > v) or ((cv == v) and (ci < ix)):
                    v = cv
                    ix = ci
                c = c + Int32(32)
            _, win_i = _warp_argmax_32(v, ix)
            if lane_id == Int32(0):
                st_global_i64(
                    argmax_out_addr + Int64(warp_id) * Int64(8),
                    Int64(win_i if win_i < Int32(0x7FFFFFFF) else Int32(0)),
                )
    else:
        arg_slot_off = Int64(P2P_PAYLOAD_OFF) + Int64(
            Int32(p2p_phase & Uint64(3))
        ) * Int64(P2P_SLOT_BYTES)
        if bidx == Int32(0) and warp_id < Int32(num_tokens):
            v = Float32(-1e38)
            ix = Int32(0x7FFFFFFF)
            base_p = partial_buf_addr + Int64(warp_id) * Int64(num_blocks) * Int64(8)
            c = lane_id
            while c < Int32(num_blocks):
                cv = ld_global_f32(base_p + Int64(c) * Int64(8))
                ci = ld_global_i32(base_p + Int64(c) * Int64(8) + Int64(4))
                if (cv > v) or ((cv == v) and (ci < ix)):
                    v = cv
                    ix = ci
                c = c + Int32(32)
            win_v, win_i = _warp_argmax_32(v, ix)
            if lane_id == Int32(0):
                my_slot = (
                    ld_global_i64(peer_bases_addr + Int64(tp_rank) * Int64(8))
                    + arg_slot_off
                    + Int64(warp_id) * Int64(8)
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
        if bidx == Int32(0) and tidx < Int32(num_tokens):
            gv = Float32(-1e38)
            gi = Int32(0x7FFFFFFF)
            tok_off = arg_slot_off + Int64(tidx) * Int64(8)
            for pr in cutlass.range_constexpr(tp_size):
                pslot = ld_global_i64(peer_bases_addr + Int64(pr * 8)) + tok_off
                pv = ld_global_f32(pslot)
                pi = ld_global_i32(pslot + Int64(4))
                if (pv > gv) or ((pv == gv) and (pi < gi)):
                    gv = pv
                    gi = pi
            st_global_i64(
                argmax_out_addr + Int64(tidx) * Int64(8),
                Int64(gi if gi < Int32(0x7FFFFFFF) else Int32(0)),
            )

    return phase, p2p_phase
