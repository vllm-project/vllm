# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused on-the-fly MXFP4 (W4A16) Triton MoE GEMV and GEMM kernels.

Unpacks E2M1 nibbles and E8M0 block scales (block size 32) directly in
registers inside the MoE GEMV/GEMM kernels, avoiding materializing BF16
expert weights in HBM. Works on any Triton-supported GPU (ROCm RDNA/CDNA
and CUDA) and is CUDA/HIP-graph safe (no host synchronization).
"""

import torch

from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.triton_utils import tl, triton


@triton.jit
def _e2m1_to_f32(code):
    exp = (code >> 1) & 0x3
    mantissa = code & 0x1
    nonzero = (exp > 0) | (mantissa > 0)
    f32_exp = tl.where(nonzero, exp + 126, 0)
    f32_mantissa = tl.where(exp > 0, mantissa, 0)
    bits = ((code >> 3) << 31) | (f32_exp << 23) | (f32_mantissa << 22)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _e8m0_to_f32(scale_u8):
    s = scale_u8.to(tl.int32)
    # Per OCP MX v1.0 / torch.float8_e8m0fnu: 0x00 -> 2^-127, 0xFF -> quiet NaN.
    bits = tl.where(s == 255, 0x7FC00000, tl.where(s == 0, 0x00400000, s << 23))
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _fused_mxfp4_moe_gemv_kernel(
    a_ptr,
    b_ptr,
    bs_ptr,
    c_ptr,
    topk_ids_ptr,
    topk_w_ptr,
    expert_map_ptr,
    b_cold_ptr,
    bs_cold_ptr,
    n_cold,
    N,
    K,
    stride_am,
    stride_ak,
    stride_be,
    stride_bn,
    stride_bk,
    stride_bse,
    stride_bsn,
    stride_bsk,
    stride_cm,
    stride_cn,
    top_k: tl.constexpr,
    A_IS_EXPANDED: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
    HAS_COLD: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    slot = tl.program_id(0)
    pid_n = tl.program_id(1)

    expert_id = tl.load(topk_ids_ptr + slot).to(tl.int64)
    if HAS_EXPERT_MAP and expert_id >= 0:
        expert_id = tl.load(expert_map_ptr + expert_id).to(tl.int64)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    if expert_id < 0:
        tl.store(
            c_ptr + slot.to(tl.int64) * stride_cm + offs_n * stride_cn,
            tl.zeros((BLOCK_N,), dtype=c_ptr.dtype.element_ty),
            mask=mask_n,
        )
        return

    a_row = slot if A_IS_EXPANDED else (slot // top_k)
    a_base = a_ptr + a_row.to(tl.int64) * stride_am
    if HAS_COLD:
        if expert_id < n_cold:
            b_base = (
                b_cold_ptr
                + expert_id * stride_be
                + offs_n[:, None].to(tl.int64) * stride_bn
            )
            bs_base = (
                bs_cold_ptr
                + expert_id * stride_bse
                + offs_n[:, None].to(tl.int64) * stride_bsn
            )
        else:
            hot_id = expert_id - n_cold
            b_base = (
                b_ptr + hot_id * stride_be + offs_n[:, None].to(tl.int64) * stride_bn
            )
            bs_base = (
                bs_ptr + hot_id * stride_bse + offs_n[:, None].to(tl.int64) * stride_bsn
            )
    else:
        b_base = (
            b_ptr + expert_id * stride_be + offs_n[:, None].to(tl.int64) * stride_bn
        )
        bs_base = (
            bs_ptr + expert_id * stride_bse + offs_n[:, None].to(tl.int64) * stride_bsn
        )

    HALF_K: tl.constexpr = BLOCK_K // 2
    NUM_SCALES: tl.constexpr = BLOCK_K // 32
    offs_k_full = tl.arange(0, BLOCK_K)
    offs_k_half = tl.arange(0, HALF_K)
    offs_k_scale = tl.arange(0, NUM_SCALES)

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for k in range(0, K, BLOCK_K):
        k_full = k + offs_k_full
        a_vec = tl.load(a_base + k_full * stride_ak, mask=k_full < K, other=0.0).to(
            tl.float32
        )
        a_lo, a_hi = tl.split(tl.reshape(a_vec, (HALF_K, 2)))

        k_half = (k // 2) + offs_k_half
        packed = tl.load(
            b_base + k_half[None, :] * stride_bk,
            mask=mask_n[:, None] & (k_half[None, :] < (K // 2)),
            other=0,
        ).to(tl.int32)

        k_sc = (k // 32) + offs_k_scale
        sc = _e8m0_to_f32(
            tl.load(
                bs_base + k_sc[None, :] * stride_bsk,
                mask=mask_n[:, None] & (k_sc[None, :] < (K // 32)),
                other=127,
            )
        )
        sc_rep = tl.reshape(
            tl.broadcast_to(sc[:, :, None], (BLOCK_N, NUM_SCALES, 16)),
            (BLOCK_N, HALF_K),
        )

        w_lo = _e2m1_to_f32(packed & 0xF) * sc_rep
        w_hi = _e2m1_to_f32(packed >> 4) * sc_rep

        acc += tl.sum(w_lo * a_lo[None, :] + w_hi * a_hi[None, :], axis=1)

    if MUL_ROUTED_WEIGHT:
        rw = tl.load(topk_w_ptr + slot).to(tl.float32)
        acc = acc * rw

    tl.store(
        c_ptr + slot.to(tl.int64) * stride_cm + offs_n * stride_cn,
        acc.to(c_ptr.dtype.element_ty),
        mask=mask_n,
    )


@triton.jit
def _fused_mxfp4_moe_gemm_kernel(
    a_ptr,
    b_ptr,
    bs_ptr,
    c_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    expert_map_ptr,
    b_cold_ptr,
    bs_cold_ptr,
    n_cold,
    N,
    K,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bn,
    stride_bk,
    stride_bse,
    stride_bsn,
    stride_bsk,
    stride_cm,
    stride_cn,
    top_k_div: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    MAP_EXPERTS: tl.constexpr,
    HAS_COLD: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return

    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if MAP_EXPERTS and off_experts >= 0:
        off_experts = tl.load(expert_map_ptr + off_experts).to(tl.int64)
    offs_n = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

    if off_experts == -1:
        c_ptrs = c_ptr + offs_token[:, None] * stride_cm + offs_cn[None, :] * stride_cn
        tl.store(
            c_ptrs,
            tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=c_ptr.dtype.element_ty),
            mask=token_mask[:, None] & (offs_cn[None, :] < N),
        )
        return

    HALF_K: tl.constexpr = BLOCK_SIZE_K // 2
    NUM_SCALES: tl.constexpr = BLOCK_SIZE_K // 32
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    offs_kh = tl.arange(0, HALF_K)
    offs_ks = tl.arange(0, NUM_SCALES)

    a_ptrs = (
        a_ptr
        + (offs_token[:, None] // top_k_div) * stride_am
        + offs_k[None, :] * stride_ak
    )
    if HAS_COLD:
        if off_experts < n_cold:
            b_base = (
                b_cold_ptr
                + off_experts * stride_be
                + offs_n[:, None].to(tl.int64) * stride_bn
            )
            bs_base = (
                bs_cold_ptr
                + off_experts * stride_bse
                + offs_n[:, None].to(tl.int64) * stride_bsn
            )
        else:
            hot_id = off_experts - n_cold
            b_base = (
                b_ptr + hot_id * stride_be + offs_n[:, None].to(tl.int64) * stride_bn
            )
            bs_base = (
                bs_ptr + hot_id * stride_bse + offs_n[:, None].to(tl.int64) * stride_bsn
            )
    else:
        b_base = (
            b_ptr + off_experts * stride_be + offs_n[:, None].to(tl.int64) * stride_bn
        )
        bs_base = (
            bs_ptr
            + off_experts * stride_bse
            + offs_n[:, None].to(tl.int64) * stride_bsn
        )

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        k_off = k * BLOCK_SIZE_K
        a = tl.load(
            a_ptrs + k_off * stride_ak,
            mask=token_mask[:, None] & ((k_off + offs_k[None, :]) < K),
            other=0.0,
        )
        kh = (k_off // 2) + offs_kh
        packed = tl.load(
            b_base + kh[None, :] * stride_bk,
            mask=kh[None, :] < (K // 2),
            other=0,
        ).to(tl.int32)
        ks = (k_off // 32) + offs_ks
        sc = _e8m0_to_f32(
            tl.load(
                bs_base + ks[None, :] * stride_bsk,
                mask=ks[None, :] < (K // 32),
                other=127,
            )
        )
        sc_rep = tl.reshape(
            tl.broadcast_to(sc[:, :, None], (BLOCK_SIZE_N, NUM_SCALES, 16)),
            (BLOCK_SIZE_N, HALF_K),
        )
        w_lo = (_e2m1_to_f32(packed & 0xF) * sc_rep).to(a.dtype)
        w_hi = (_e2m1_to_f32(packed >> 4) * sc_rep).to(a.dtype)
        b_nk = tl.reshape(tl.join(w_lo, w_hi), (BLOCK_SIZE_N, BLOCK_SIZE_K))
        b_kn = tl.trans(b_nk)
        accumulator = tl.dot(a, b_kn, accumulator)

    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0)
        accumulator = accumulator * moe_weight[:, None]

    c_ptrs = c_ptr + offs_token[:, None] * stride_cm + offs_cn[None, :] * stride_cn
    tl.store(
        c_ptrs,
        accumulator.to(c_ptr.dtype.element_ty),
        mask=token_mask[:, None] & (offs_cn[None, :] < N),
    )


def invoke_fused_mxfp4_moe_gemv(
    a: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    c: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    a_is_expanded: bool,
    mul_routed_weight: bool,
    expert_map: torch.Tensor | None = None,
    cold_b: torch.Tensor | None = None,
    cold_b_scale: torch.Tensor | None = None,
    n_cold: int = 0,
) -> None:
    num_tokens, top_k = topk_ids.shape
    num_slots = num_tokens * top_k
    if num_slots == 0:
        return
    N = b.shape[1]
    K = b.shape[2] * 2
    if b_scale.ndim == 2:
        b_scale = b_scale.view(b.shape[0], N, K // 32)
    flat_ids = topk_ids.reshape(-1)
    flat_w = topk_weights.reshape(-1)
    c_2d = c.view(num_slots, N)
    a_2d = a.view(-1, K)

    if a_is_expanded and num_tokens == 1 and K >= 1024 and N <= 1024:
        block_n, block_k = 16, 256
    else:
        block_n, block_k = 32, 128

    grid = (num_slots, triton.cdiv(N, block_n))
    _fused_mxfp4_moe_gemv_kernel[grid](
        a_2d,
        b,
        b_scale,
        c_2d,
        flat_ids,
        flat_w,
        expert_map if expert_map is not None else flat_ids,
        cold_b if cold_b is not None else b,
        cold_b_scale if cold_b_scale is not None else b_scale,
        n_cold,
        N,
        K,
        a_2d.stride(0),
        a_2d.stride(1),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        b_scale.stride(0),
        b_scale.stride(1),
        b_scale.stride(2),
        c_2d.stride(0),
        c_2d.stride(1),
        top_k=top_k,
        A_IS_EXPANDED=a_is_expanded,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        HAS_EXPERT_MAP=expert_map is not None,
        HAS_COLD=cold_b is not None,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
    )


def invoke_fused_mxfp4_moe_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    c: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    *,
    top_k_div: int,
    num_valid_tokens: int,
    mul_routed_weight: bool,
    block_size_m: int = 16,
    block_size_n: int = 64,
    block_size_k: int = 64,
    expert_map: torch.Tensor | None = None,
    cold_b: torch.Tensor | None = None,
    cold_b_scale: torch.Tensor | None = None,
    n_cold: int = 0,
) -> None:
    N = b.shape[1]
    K = b.shape[2] * 2
    if b_scale.ndim == 2:
        b_scale = b_scale.view(b.shape[0], N, K // 32)
    if cold_b is not None and cold_b_scale is not None and cold_b_scale.ndim == 2:
        cold_b_scale = cold_b_scale.view(cold_b.shape[0], N, K // 32)
    em = sorted_token_ids.shape[0]
    c_2d = c.view(-1, N)
    a_2d = a.view(-1, K)
    flat_w = topk_weights.reshape(-1)
    grid = (triton.cdiv(em, block_size_m) * triton.cdiv(N, block_size_n),)
    _fused_mxfp4_moe_gemm_kernel[grid](
        a_2d,
        b,
        b_scale,
        c_2d,
        flat_w,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        expert_map if expert_map is not None else expert_ids,
        cold_b if cold_b is not None else b,
        cold_b_scale if cold_b_scale is not None else b_scale,
        n_cold,
        N,
        K,
        em,
        num_valid_tokens,
        a_2d.stride(0),
        a_2d.stride(1),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        b_scale.stride(0),
        b_scale.stride(1),
        b_scale.stride(2),
        c_2d.stride(0),
        c_2d.stride(1),
        top_k_div=top_k_div,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        MAP_EXPERTS=expert_map is not None,
        HAS_COLD=cold_b is not None,
        BLOCK_SIZE_M=block_size_m,
        BLOCK_SIZE_N=block_size_n,
        BLOCK_SIZE_K=block_size_k,
        GROUP_SIZE_M=8,
        num_warps=4,
    )


def fused_mxfp4_moe_align(
    topk_ids: torch.Tensor,
    block_size_m: int,
    num_experts: int,
    expert_map: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return moe_align_block_size(topk_ids, block_size_m, num_experts, expert_map)
