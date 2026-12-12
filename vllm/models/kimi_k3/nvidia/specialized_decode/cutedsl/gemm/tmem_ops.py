# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inline-PTX tcgen05 helpers of the Rubin tensor-memory split-K GEMMs
(`splitk_tmem`, `splitk_tmem64`): BF16 M128 N8 K16 MMAs from shared or tensor memory,
the shared -> tensor memory copy of one A slice, and the canonical BF16 store.

They live with the GEMMs; the KDA heads, which run the same tiles, import them from
here."""

from cutlass import Float32, Int32

from ..common.primitives import asm

# tcgen05 BF16 M128 N8 K16 (FP32 D, K-major A and B) and the upper words of the SW128
# K-major shared-memory descriptors (SBO 1024 / unused, version 1, 128-byte swizzle):
# the values cute emits for these tiles.
IDESC_M128_N8 = 0x08020490
A_DESC_HIGH, B_DESC_HIGH = 0x40004040, 0x40004000


@asm()
def store_bf16_canonical(pointer, value):
    """BF16 (RN) of `value` at `pointer`; a 0xFFFF NaN becomes 0x7FFF."""
    code = "{ .reg .b16 h; .reg .pred p; cvt.rn.bf16.f32 h,$1; "
    code += "setp.eq.b16 p,h,0xFFFF; @p mov.b16 h,0x7FFF; st.global.b16 [$0],h; }"
    return code, "l,f,~{memory}", (pointer, Float32(value))


@asm()
def _mma_smem(d, a_desc, b_desc, accumulate):
    """D[tmem] (+)= A[smem] B[smem]^T (low descriptor words)."""
    code = "{ .reg .pred p; .reg .b64 ad, bd; .reg .b32 ah, bh; setp.ne.b32 p, $3, 0; "
    code += f"mov.b32 ah, {A_DESC_HIGH}; mov.b32 bh, {B_DESC_HIGH}; "
    code += "mov.b64 ad, {$1, ah}; mov.b64 bd, {$2, bh}; "
    code += f"tcgen05.mma.cta_group::1.kind::f16 [$0], ad, bd, {IDESC_M128_N8}, p; }}"
    operands = (Int32(d), Int32(a_desc), Int32(b_desc), Int32(accumulate))
    return code, "r,r,r,r,~{memory}", operands


@asm()
def _mma_tmem(d, a, b_desc, accumulate):
    """D[tmem] (+)= A[tmem] B[smem]^T."""
    code = "{ .reg .pred p; .reg .b64 bd; .reg .b32 bh; setp.ne.b32 p, $3, 0; "
    code += f"mov.b32 bh, {B_DESC_HIGH}; mov.b64 bd, {{$2, bh}}; "
    code += f"tcgen05.mma.cta_group::1.kind::f16 [$0], [$1], bd, {IDESC_M128_N8}, p; }}"
    operands = (Int32(d), Int32(a), Int32(b_desc), Int32(accumulate))
    return code, "r,r,r,r,~{memory}", operands


@asm()
def _copy_to_tmem(t, a_desc):
    """128 rows x 32 bytes of A (one K16 slice) from shared to tensor memory."""
    code = f"{{ .reg .b64 sd; .reg .b32 sh; mov.b32 sh, {A_DESC_HIGH}; "
    code += "mov.b64 sd, {$1, sh}; tcgen05.cp.cta_group::1.128x256b [$0], sd; }"
    return code, "r,r,~{memory}", (Int32(t), Int32(a_desc))
