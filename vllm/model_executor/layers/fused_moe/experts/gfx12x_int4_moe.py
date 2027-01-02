# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Symmetric int4 (W4A16) Triton MoE experts for RDNA 4 (gfx12x).

`Gfx12xInt4Experts` is `TritonWNA16Experts` with its own kernel for symmetric
int4 weights and bf16 activations, on the same packed uint8 `[E, N, K // 2]`
layout. Launches the kernel does not cover, and any tuned config, stay on the
generic kernel.
"""

from typing import Any

import torch

import vllm.envs as envs
from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
    TritonWNA16Experts,
)
from vllm.model_executor.layers.fused_moe.fused_moe import write_zeros_to_output
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kInt4Static,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


@triton.jit
def _magic_words_to_tile(
    p0,
    p1,
    p2,
    p3,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    PAIRED: tl.constexpr,
):
    # p_i: [K/8, N] uint32, low half = bf16 of k = 8j+i, high half = k = 8j+4+i.
    # Returns the [K, N] bf16 tile in true k order, or with PAIRED, with row
    # 8j + 2i + h holding k = 8j + 4h + i so every 32-bit word stays one
    # register pair (no 16-bit repacking); A must then be permuted to match.
    l0 = (p0 & 0xFFFF).to(tl.uint16)
    l1 = (p1 & 0xFFFF).to(tl.uint16)
    l2 = (p2 & 0xFFFF).to(tl.uint16)
    l3 = (p3 & 0xFFFF).to(tl.uint16)
    h0 = (p0 >> 16).to(tl.uint16)
    h1 = (p1 >> 16).to(tl.uint16)
    h2 = (p2 >> 16).to(tl.uint16)
    h3 = (p3 >> 16).to(tl.uint16)
    if PAIRED:
        lo = tl.join(tl.join(l0, l2), tl.join(l1, l3))
        hi = tl.join(tl.join(h0, h2), tl.join(h1, h3))
        t = tl.join(lo, hi)
    else:
        b00 = tl.join(l0, h0)
        b01 = tl.join(l2, h2)
        b10 = tl.join(l1, h1)
        b11 = tl.join(l3, h3)
        a0 = tl.join(b00, b01)
        a1 = tl.join(b10, b11)
        t = tl.join(a0, a1)
    t = tl.reshape(t, (BLOCK_SIZE_K // 8, BLOCK_SIZE_N, 8))
    t = tl.permute(t, (0, 2, 1))
    t = tl.reshape(t, (BLOCK_SIZE_K, BLOCK_SIZE_N))
    return t.to(tl.bfloat16, bitcast=True)


@triton.jit
def _gptq_magic_tile(
    w,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    PAIRED: tl.constexpr,
):
    # w: [K/8, N] int32 words of packed nibbles (nibble i = k 8j+i).
    # bf16 bit pattern 0x4300 | q is exactly 128 + q, so one and-or builds
    # two values per word. Returns bf16 (128 + q) [K, N].
    w = w.to(tl.uint32, bitcast=True)
    p0 = (w & 0x000F000F) | 0x43004300
    p1 = ((w >> 4) & 0x000F000F) | 0x43004300
    p2 = ((w >> 8) & 0x000F000F) | 0x43004300
    p3 = ((w >> 12) & 0x000F000F) | 0x43004300
    return _magic_words_to_tile(p0, p1, p2, p3, BLOCK_SIZE_K, BLOCK_SIZE_N, PAIRED)


@triton.jit
def _pair_permute_a(a, ROWS: tl.constexpr, SUB_K: tl.constexpr, PAIRED: tl.constexpr):
    # Column 8j + 2i + h <- k = 8j + 4h + i (matches PAIRED B tiles).
    if PAIRED:
        a = tl.reshape(
            tl.permute(tl.reshape(a, (ROWS, SUB_K // 8, 2, 4)), (0, 1, 3, 2)),
            (ROWS, SUB_K),
        )
    return a


@triton.jit
def _gptq_int4_rows_tile(
    a_ptr,
    b_ptr,
    c_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    row_start,
    off_experts,
    pid_n,
    num_valid_tokens,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am,
    stride_ak,
    stride_be,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bse,
    stride_bsk,
    stride_bsn,
    group_size: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
):
    offs_m = tl.arange(0, ROWS).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + row_start + offs_m).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    SUB_K: tl.constexpr = (
        64
        if (ROWS >= 64 and BLOCK_SIZE_K > 64)
        else (BLOCK_SIZE_K if group_size > BLOCK_SIZE_K else group_size)
    )
    PAIRED: tl.constexpr = ROWS * 8 <= BLOCK_SIZE_N
    offs_k = tl.arange(0, SUB_K)
    a_ptrs = a_ptr + (
        offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak
    )
    offs_kw = tl.arange(0, SUB_K // 8).to(tl.int64)
    bw_ptrs = (
        b_ptr
        + off_experts * stride_be
        + offs_kw[:, None]
        + offs_bn[None, :] * stride_bn
    )
    s_ptrs = b_scale_ptr + off_experts * stride_bse + offs_bn[None, :] * stride_bsn

    GROUP_K: tl.constexpr = BLOCK_SIZE_K if group_size > BLOCK_SIZE_K else group_size
    accumulator = tl.zeros((ROWS, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, K // BLOCK_SIZE_K):
        for gi in tl.static_range(BLOCK_SIZE_K // GROUP_K):
            b_scale = tl.load(
                s_ptrs + ((BLOCK_SIZE_K * k + gi * GROUP_K) // group_size) * stride_bsk
            )
            b_scale = b_scale.to(tl.float32)
            a = tl.load(
                a_ptrs + gi * GROUP_K * stride_ak,
                mask=token_mask[:, None],
                other=0.0,
            )
            wm = _gptq_magic_tile(
                tl.load(bw_ptrs + gi * (GROUP_K // 8)), SUB_K, BLOCK_SIZE_N, PAIRED
            )
            t = tl.dot(_pair_permute_a(a, ROWS, SUB_K, PAIRED), wm)
            rs = tl.sum(a.to(tl.float32), axis=1)
            for kk in tl.static_range(1, GROUP_K // SUB_K):
                a = tl.load(
                    a_ptrs + (gi * GROUP_K + kk * SUB_K) * stride_ak,
                    mask=token_mask[:, None],
                    other=0.0,
                )
                wm = _gptq_magic_tile(
                    tl.load(bw_ptrs + (gi * GROUP_K + kk * SUB_K) // 8),
                    SUB_K,
                    BLOCK_SIZE_N,
                    PAIRED,
                )
                t = tl.dot(_pair_permute_a(a, ROWS, SUB_K, PAIRED), wm, acc=t)
                rs += tl.sum(a.to(tl.float32), axis=1)
            # (q - 8) * s == ((128 + q) - 136) * s, scale applied after the dot.
            accumulator = tl.fma(t - 136.0 * rs[:, None], b_scale, accumulator)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        bw_ptrs += BLOCK_SIZE_K // 8

    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0)
        accumulator = accumulator * moe_weight[:, None]
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator.to(compute_type), mask=c_mask)


@triton.jit
def fused_moe_kernel_gptq_int4_adaptive(
    a_ptr,
    b_ptr,
    c_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bse,
    stride_bsk,
    stride_bsn,
    group_size: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
):
    """Symmetric int4 GPTQ MoE GEMM with adaptive row tiling.

    Each program inspects how many leading rows of its BLOCK_SIZE_M expert block
    contain valid routed tokens and runs the K-loop with a BLOCK_SIZE_M,
    BLOCK_SIZE_M/2, or BLOCK_SIZE_M/4 (>= 16) row tile so partially filled
    blocks avoid computing padded WMMA rows.
    """
    pid = tl.program_id(axis=0)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    offs_m = tl.arange(0, BLOCK_SIZE_M)
    row_start = pid_m * BLOCK_SIZE_M
    offs_token = tl.load(sorted_token_ids_ptr + row_start + offs_m.to(tl.int64))
    token_mask = offs_token < num_valid_tokens
    rows_needed = tl.max(tl.where(token_mask, offs_m + 1, 0), axis=0)
    if rows_needed == 0:
        return

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts == -1:
        write_zeros_to_output(
            c_ptr,
            stride_cm,
            stride_cn,
            pid_n,
            N,
            offs_token.to(tl.int64),
            token_mask,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            compute_type,
        )
        return

    R_HALF: tl.constexpr = BLOCK_SIZE_M // 2 if BLOCK_SIZE_M >= 32 else BLOCK_SIZE_M
    R_QUART: tl.constexpr = BLOCK_SIZE_M // 4 if BLOCK_SIZE_M >= 64 else R_HALF
    if rows_needed > R_HALF:
        _gptq_int4_rows_tile(
            a_ptr,
            b_ptr,
            c_ptr,
            b_scale_ptr,
            topk_weights_ptr,
            sorted_token_ids_ptr,
            row_start,
            off_experts,
            pid_n,
            num_valid_tokens,
            N,
            K,
            stride_am,
            stride_ak,
            stride_be,
            stride_bn,
            stride_cm,
            stride_cn,
            stride_bse,
            stride_bsk,
            stride_bsn,
            group_size,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            MUL_ROUTED_WEIGHT,
            top_k,
            compute_type,
        )
    elif rows_needed > R_QUART:
        _gptq_int4_rows_tile(
            a_ptr,
            b_ptr,
            c_ptr,
            b_scale_ptr,
            topk_weights_ptr,
            sorted_token_ids_ptr,
            row_start,
            off_experts,
            pid_n,
            num_valid_tokens,
            N,
            K,
            stride_am,
            stride_ak,
            stride_be,
            stride_bn,
            stride_cm,
            stride_cn,
            stride_bse,
            stride_bsk,
            stride_bsn,
            group_size,
            R_HALF,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            MUL_ROUTED_WEIGHT,
            top_k,
            compute_type,
        )
    else:
        _gptq_int4_rows_tile(
            a_ptr,
            b_ptr,
            c_ptr,
            b_scale_ptr,
            topk_weights_ptr,
            sorted_token_ids_ptr,
            row_start,
            off_experts,
            pid_n,
            num_valid_tokens,
            N,
            K,
            stride_am,
            stride_ak,
            stride_be,
            stride_bn,
            stride_cm,
            stride_cn,
            stride_bse,
            stride_bsk,
            stride_bsn,
            group_size,
            R_QUART,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            MUL_ROUTED_WEIGHT,
            top_k,
            compute_type,
        )


def _try_launch(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    B_scale: torch.Tensor,
    B_zp: torch.Tensor | None,
    topk_weights: torch.Tensor | None,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    top_k: int,
    config: dict[str, Any],
    compute_type: tl.dtype,
    block_shape: list[int],
) -> bool:
    """Launch the kernel above if it covers this GEMM; otherwise return False
    without launching anything."""
    num_experts, N, K = B.size(0), B.size(1), A.size(1)
    group_size = block_shape[1]
    block_m = config["BLOCK_SIZE_M"]
    block_k = 128 if group_size % 128 == 0 else 64
    if not (
        B_zp is None
        # Only the default config: the launch below sets every other field itself,
        # so it would ignore a tuned one.
        and config == {"BLOCK_SIZE_M": block_m, "GROUP_SIZE_M": 1, "SPLIT_K": 1}
        and block_m in (16, 32, 64)
        and compute_type == tl.bfloat16
        and A.stride(1) == 1
        and K % block_k == 0
        and group_size % block_k == 0
        and B.element_size() == 1
        and B.stride(2) == 1
        and B.size(2) % 4 == 0
        and B.stride(1) % 4 == 0
        and B.stride(0) % 4 == 0
        and B.storage_offset() % 4 == 0
    ):
        return False

    num_tokens = A.size(0) * top_k
    sparse = num_tokens < 4 * num_experts
    block_n = 64 if sparse and K >= 1024 else 128
    if sparse and K % 256 == 0 and (256 % group_size == 0 or group_size % 256 == 0):
        block_k = 256

    grid = (triton.cdiv(sorted_token_ids.size(0), block_m) * triton.cdiv(N, block_n),)
    b32 = B.view(torch.int32)
    fused_moe_kernel_gptq_int4_adaptive[grid](
        A,
        b32,
        C,
        B_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        N,
        K,
        num_tokens,
        A.stride(0),
        A.stride(1),
        b32.stride(0),
        b32.stride(1),
        C.stride(1),
        C.stride(2),
        B_scale.stride(0),
        B_scale.stride(2),
        B_scale.stride(1),
        group_size=group_size,
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=block_k,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=top_k,
        compute_type=compute_type,
        num_warps=4,
        num_stages=1,
    )
    return True


class Gfx12xInt4Experts(TritonWNA16Experts):
    """Triton WNA16 experts with a symmetric int4 kernel for gfx12x."""

    @staticmethod
    def _supports_current_device() -> bool:
        # Not under batch invariance: the tiles depend on the batch size.
        if not current_platform.is_rocm() or envs.VLLM_BATCH_INVARIANT:
            return False
        from vllm.platforms.rocm import on_gfx12x

        return on_gfx12x()

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return weight_key == kInt4Static and activation_key is None

    def _invoke_gemm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        B_scale: torch.Tensor,
        B_zp: torch.Tensor | None,
        topk_weights: torch.Tensor | None,
        sorted_token_ids: torch.Tensor,
        expert_ids: torch.Tensor,
        num_tokens_post_padded: torch.Tensor,
        mul_routed_weight: bool,
        top_k: int,
        config: dict[str, Any],
        compute_type: tl.dtype,
        num_input_tokens: int | None = None,
    ) -> None:
        assert self.block_shape is not None
        if not _try_launch(
            A,
            B,
            C,
            B_scale,
            B_zp,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            mul_routed_weight,
            top_k,
            config,
            compute_type,
            self.block_shape,
        ):
            super()._invoke_gemm(
                A,
                B,
                C,
                B_scale,
                B_zp,
                topk_weights,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                mul_routed_weight,
                top_k,
                config,
                compute_type,
                num_input_tokens,
            )
