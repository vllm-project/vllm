# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""In-register MXFP4 (E2M1 + E8M0) weight dequantization inside Triton MoE GEMM.

Eliminates full-expert and routed-expert BF16/FP16 weight materialization to HBM
when running OCP MXFP4 MoE emulation on GPUs without native MXFP4 tensor cores,
while preserving exact activation quantize-dequantize (QDQ) and FP32
accumulation semantics.
"""

import torch

from vllm.triton_utils import tl, triton

# OCP MX v1.0 format constants: 32 elements per E8M0 scale group, 2 E2M1
# nibbles packed per byte (16 packed bytes per scale group), IEEE-754 FP32
# exponent bit shift = 23 and E8M0 bias = 127.
OCP_MX_GROUP_SIZE = 32
MXFP4_NIBBLES_PER_BYTE = 2
MXFP4_PACKED_BYTES_PER_GROUP = OCP_MX_GROUP_SIZE // MXFP4_NIBBLES_PER_BYTE
_FP32_EXPONENT_SHIFT = 23
_E8M0_EXPONENT_BIAS = 127

# Tensor-core MMA minimum tile size along M (16) and K (2 scale groups = 64
# elements = 32 packed bytes per row for coalesced 32-byte HBM transactions).
_MMA_MIN_TILE_M = 16
_MMA_MAX_TILE_M = 64
_TILE_N_DEFAULT = 64
_TILE_K_ELEMENTS = 2 * OCP_MX_GROUP_SIZE


@triton.jit
def _dequant_e2m1_nibbles(nib):
    """Decode unsigned 4-bit OCP E2M1 nibbles (0..15) to exact FP32 values."""
    sign = tl.where((nib & 8) != 0, -1.0, 1.0)
    mag = nib & 7
    val = tl.where(
        mag == 0,
        0.0,
        tl.where(
            mag == 1,
            0.5,
            tl.where(
                mag == 2,
                1.0,
                tl.where(
                    mag == 3,
                    1.5,
                    tl.where(
                        mag == 4,
                        2.0,
                        tl.where(mag == 5, 3.0, tl.where(mag == 6, 4.0, 6.0)),
                    ),
                ),
            ),
        ),
    )
    return sign * val


@triton.jit
def _mxfp4_inreg_moe_gemm_kernel(
    A_ptr,
    W_packed_ptr,
    W_scale_ptr,
    B_bias_ptr,
    C_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N,
    K,
    EM_total_tokens,
    stride_am,
    stride_ak,
    stride_we,
    stride_wn,
    stride_wk_pack,
    stride_se,
    stride_sn,
    stride_sk_grp,
    stride_be,
    stride_bn,
    stride_cm,
    stride_cn,
    TOP_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PACKED_PER_GROUP: tl.constexpr,
    FP32_EXP_SHIFT: tl.constexpr,
    E8M0_BIAS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_M >= num_tokens_post_padded:
        return

    expert_id = tl.load(expert_ids_ptr + pid_m)
    if expert_id == -1:
        return
    expert_id_i64 = expert_id.to(tl.int64)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_n_i64 = offs_n.to(tl.int64)
    tok_ids = tl.load(sorted_token_ids_ptr + offs_m)
    mask_m = tok_ids < EM_total_tokens
    mask_n = offs_n < N

    tok_ids_i64 = tok_ids.to(tl.int64)
    a_tok_ids_i64 = (tok_ids // TOP_K).to(tl.int64)
    compute_dtype = A_ptr.dtype.element_ty
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    HALF_K: tl.constexpr = BLOCK_K // 2
    offs_k_half = tl.arange(0, HALF_K)
    k_pack_limit = K // 2
    k_grp_limit = K // (2 * PACKED_PER_GROUP)

    for k_start in range(0, K, BLOCK_K):
        # Split A into even/odd columns to match low/high E2M1 nibbles without
        # interleave shuffles in registers.
        offs_k_lo = k_start + offs_k_half * 2
        offs_k_hi = offs_k_lo + 1
        a_lo = tl.load(
            A_ptr
            + a_tok_ids_i64[:, None] * stride_am
            + offs_k_lo[None, :].to(tl.int64) * stride_ak,
            mask=mask_m[:, None] & (offs_k_lo[None, :] < K),
            other=0.0,
        )
        a_hi = tl.load(
            A_ptr
            + a_tok_ids_i64[:, None] * stride_am
            + offs_k_hi[None, :].to(tl.int64) * stride_ak,
            mask=mask_m[:, None] & (offs_k_hi[None, :] < K),
            other=0.0,
        )

        k_pack_offs = (k_start // 2) + offs_k_half
        w_u8 = tl.load(
            W_packed_ptr
            + expert_id_i64 * stride_we
            + offs_n_i64[:, None] * stride_wn
            + k_pack_offs[None, :].to(tl.int64) * stride_wk_pack,
            mask=mask_n[:, None] & (k_pack_offs[None, :] < k_pack_limit),
            other=0,
        )

        grp_offs = (k_start // (2 * PACKED_PER_GROUP)) + (
            offs_k_half // PACKED_PER_GROUP
        )
        s_u8 = tl.load(
            W_scale_ptr
            + expert_id_i64 * stride_se
            + offs_n_i64[:, None] * stride_sn
            + grp_offs[None, :].to(tl.int64) * stride_sk_grp,
            mask=mask_n[:, None] & (grp_offs[None, :] < k_grp_limit),
            other=E8M0_BIAS,
        ).to(tl.int32)
        # E8M0 scale: value = 2^(s_u8 - 127); handle s_u8 == 0 as 2^-127.
        scale = tl.where(
            s_u8 == 0,
            2.0**-127,
            (s_u8 << FP32_EXP_SHIFT).to(tl.float32, bitcast=True),
        )

        w_lo = (_dequant_e2m1_nibbles(w_u8 & 0xF) * scale).to(compute_dtype)
        w_hi = (_dequant_e2m1_nibbles((w_u8 >> 4) & 0xF) * scale).to(compute_dtype)

        acc += tl.dot(a_lo, tl.trans(w_lo))
        acc += tl.dot(a_hi, tl.trans(w_hi))

    if HAS_BIAS:
        bias = tl.load(
            B_bias_ptr + expert_id_i64 * stride_be + offs_n_i64 * stride_bn,
            mask=mask_n,
            other=0.0,
        ).to(tl.float32)
        acc += bias[None, :]

    if MUL_ROUTED_WEIGHT:
        rw = tl.load(topk_weights_ptr + tok_ids_i64, mask=mask_m, other=0.0).to(
            tl.float32
        )
        acc *= rw[:, None]

    tl.store(
        C_ptr + tok_ids_i64[:, None] * stride_cm + offs_n_i64[None, :] * stride_cn,
        acc.to(C_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


def select_mxfp4_block_m(num_tokens: int, top_k: int, num_experts: int) -> int:
    """Choose BLOCK_M as a power of 2 in [16, 64] from expected tokens/expert."""
    avg_tokens_per_expert = triton.cdiv(max(1, num_tokens) * top_k, max(1, num_experts))
    block_m = triton.next_power_of_2(avg_tokens_per_expert)
    return max(_MMA_MIN_TILE_M, min(_MMA_MAX_TILE_M, block_m))


def invoke_mxfp4_inreg_moe_gemm(
    a: torch.Tensor,
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    c: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    mul_routed_weight: bool,
    block_m: int,
    bias: torch.Tensor | None = None,
) -> None:
    """Launch the in-register MXFP4 dequantizing Triton MoE GEMM kernel.

    Args:
        a: Input activations ``[M_in, K]`` in BF16 or FP16.
        w_packed: Packed MXFP4 weights ``[E, N, K // 2]`` in uint8.
        w_scale: E8M0 block scales ``[E, N, K // 32]`` in uint8.
        c: Output tensor ``[num_tokens, top_k, N]`` (or ``[num_tokens * top_k, N]``).
        topk_weights: Router weights ``[num_tokens, top_k]``.
        sorted_token_ids: Output of ``moe_align_block_size``.
        expert_ids: Per-M-block expert IDs from ``moe_align_block_size``.
        num_tokens_post_padded: 0-D int32 tensor from ``moe_align_block_size``.
        top_k: ``topk`` for GEMM1 (maps routed slot to token row) or ``1`` for GEMM2.
        mul_routed_weight: Multiply GEMM output by ``topk_weights``.
        block_m: M tile size matching ``moe_align_block_size``.
        bias: Optional per-expert bias ``[E, N]``.
    """
    c_2d = c.view(-1, c.shape[-1])
    em_total_tokens = c_2d.shape[0]
    n = w_packed.shape[1]
    k = a.shape[1]
    block_n = _TILE_N_DEFAULT
    block_k = _TILE_K_ELEMENTS
    topk_weights_flat = topk_weights.contiguous().view(-1)

    has_bias = bias is not None
    bias_ptr = bias if bias is not None else a  # unused placeholder when HAS_BIAS=False
    stride_be = bias.stride(0) if bias is not None else 0
    stride_bn = bias.stride(1) if bias is not None else 0

    grid = (
        triton.cdiv(sorted_token_ids.shape[0], block_m),
        triton.cdiv(n, block_n),
    )
    _mxfp4_inreg_moe_gemm_kernel[grid](
        a,
        w_packed,
        w_scale,
        bias_ptr,
        c_2d,
        topk_weights_flat,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        n,
        k,
        em_total_tokens,
        a.stride(0),
        a.stride(1),
        w_packed.stride(0),
        w_packed.stride(1),
        w_packed.stride(2),
        w_scale.stride(0),
        w_scale.stride(1),
        w_scale.stride(2),
        stride_be,
        stride_bn,
        c_2d.stride(0),
        c_2d.stride(1),
        TOP_K=top_k,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        HAS_BIAS=has_bias,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        PACKED_PER_GROUP=MXFP4_PACKED_BYTES_PER_GROUP,
        FP32_EXP_SHIFT=_FP32_EXPONENT_SHIFT,
        E8M0_BIAS=_E8M0_EXPONENT_BIAS,
        num_warps=4,
        num_stages=2,
    )
