# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Symmetric int4 (W4A16) Triton MoE experts for RDNA 3.5 (gfx115x).

`Gfx115xInt4Experts` is `TritonWNA16Experts` with its own kernel for symmetric
int4 weights and bf16 activations. The kernel reads the same uint8
`[E, N, K // 2]` layout as u32 words and dequantizes in registers:
`(x >> 4j) & 0x000F000F | 0x43004300` is an exact bf16 pair `128 + q`, so a
group needs one dot, one row sum of A and one scale. Launches it does not cover
stay on the generic kernel, and the first one for each reason is logged.
"""

from collections.abc import Sequence
from typing import Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
    TritonWNA16Experts,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kInt4Static,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)


@triton.jit
def _int4_group_dot(
    x,
    a,
    s,
    acc,
    SUB_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """Acc += (a @ dequant(x)^T) for one quantization group.

    x: [BLOCK_SIZE_N, BLOCK_SIZE_K // 8] uint32, 8 int4 values per word (low
    nibble = even k). (x >> 4j) & 0x000F000F | 0x43004300 is an exact bf16
    pair (128 + q[8i+j], 128 + q[8i+j+4]), so packed position p = 8i + 2j + h
    holds k = 8i + j + 4h. A is permuted the same way, which leaves the dot
    unchanged. The +136 offset (128 + zero point 8) is removed in fp32 with the
    row sum of A, and the group scale s [BLOCK_SIZE_N] is applied once.
    """
    w0 = (x & 0x000F000F) | 0x43004300
    w1 = ((x >> 4) & 0x000F000F) | 0x43004300
    w2 = ((x >> 8) & 0x000F000F) | 0x43004300
    w3 = ((x >> 12) & 0x000F000F) | 0x43004300
    z = tl.join(tl.join(w0, w2), tl.join(w1, w3))
    z = z.reshape(BLOCK_SIZE_N, BLOCK_SIZE_K // 8, 4)
    w = tl.join((z & 0xFFFF).to(tl.uint16), (z >> 16).to(tl.uint16))
    w = w.reshape(BLOCK_SIZE_N, BLOCK_SIZE_K).to(tl.bfloat16, bitcast=True)
    rs = tl.sum(a.to(tl.float32), axis=1) * 136.0
    ap = a.reshape(SUB_M, BLOCK_SIZE_K // 8, 2, 4)
    ap = tl.permute(ap, (0, 1, 3, 2)).reshape(SUB_M, BLOCK_SIZE_K)
    part = tl.dot(ap.to(tl.bfloat16), tl.trans(w))
    return acc + (part - rs[:, None]) * s[None, :]


@triton.jit
def fused_moe_kernel_gptq_int4(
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
    stride_be,
    stride_bn,
    stride_cm,
    stride_bse,
    stride_bsk,
    stride_bsn,
    group_size: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    SUB_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    STAGGER: tl.constexpr,
    SUBGRID: tl.constexpr,
):
    """Symmetric int4 (no zero point) MoE GEMM in SUB_M-row sub-blocks.

    1-D grid ordered sub-block fastest (SUBGRID only), then N tile, then
    aligned BLOCK_SIZE_M block (one expert). With SUBGRID each program computes
    one sub-block, and its siblings re-read the same weight tile from L2;
    otherwise a program walks its block's sub-blocks. Sub-blocks that hold only
    padding are skipped. The host guarantees N % BLOCK_SIZE_N == 0,
    K % BLOCK_SIZE_K == 0, group_size % BLOCK_SIZE_K == 0, contiguous K for A,
    B and C, a bf16 output laid out as [rows, 1 or top_k, N] with a flat row
    index, a contiguous routed-weight vector, tensor extents below 2**31
    elements (per expert for B) and 16-byte aligned weights.
    """
    NSUB: tl.constexpr = BLOCK_SIZE_M // SUB_M
    NPN: tl.constexpr = N // BLOCK_SIZE_N
    pid = tl.program_id(axis=0)
    if SUBGRID:
        sub_lo = pid % NSUB
        sub_cnt = 1
        pid_nm = pid // NSUB
    else:
        sub_lo = 0
        sub_cnt = NSUB
        pid_nm = pid
    pid_n = pid_nm % NPN
    pid_m = pid_nm // NPN
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M + sub_lo * SUB_M >= num_tokens_post_padded:
        return

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    # Scalar 64-bit bases + 32-bit offset tensors keep the per-element address
    # registers small.
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    offs_kw = tl.arange(0, BLOCK_SIZE_K // 8)
    s_ptrs = (b_scale_ptr + off_experts * stride_bse) + offs_n * stride_bsn
    b_ptrs = (b_ptr.to(tl.pointer_type(tl.uint32)) + off_experts * (stride_be // 4)) + (
        offs_n[:, None] * (stride_bn // 4) + offs_kw[None, :]
    )
    KW: tl.constexpr = BLOCK_SIZE_K // 8
    GPB: tl.constexpr = group_size // BLOCK_SIZE_K
    NKI: tl.constexpr = K // BLOCK_SIZE_K

    for si in range(0, sub_cnt):
        sub = sub_lo + si
        offs_token_id = pid_m * BLOCK_SIZE_M + sub * SUB_M + tl.arange(0, SUB_M)
        offs_token = tl.load(sorted_token_ids_ptr + offs_token_id)
        token_mask = offs_token < num_valid_tokens
        n_valid = tl.sum(token_mask.to(tl.int32), axis=0)
        if n_valid > 0:
            c_ptrs = c_ptr + (stride_cm * offs_token[:, None] + offs_n[None, :])
            if off_experts == -1:
                zeros = tl.zeros((SUB_M, BLOCK_SIZE_N), dtype=compute_type)
                tl.store(c_ptrs, zeros, mask=token_mask[:, None])
            else:
                a_ptrs = a_ptr + (
                    (offs_token // top_k)[:, None] * stride_am + offs_k[None, :]
                )
                amask = token_mask[:, None]
                acc = tl.zeros((SUB_M, BLOCK_SIZE_N), dtype=tl.float32)
                for kk in range(0, NKI):
                    # STAGGER rotates each program's K start so concurrent
                    # programs do not all hit the same column of 1 KB-strided
                    # rows.
                    k0 = (kk + pid_n + pid_m) % NKI if STAGGER else kk
                    x = tl.load(b_ptrs + k0 * KW)
                    a = tl.load(a_ptrs + k0 * BLOCK_SIZE_K, mask=amask, other=0.0)
                    sc = tl.load(s_ptrs + (k0 // GPB) * stride_bsk).to(tl.float32)
                    acc = _int4_group_dot(
                        x, a, sc, acc, SUB_M, BLOCK_SIZE_N, BLOCK_SIZE_K
                    )
                if MUL_ROUTED_WEIGHT:
                    mw = tl.load(
                        topk_weights_ptr + offs_token, mask=token_mask, other=0
                    )
                    acc = acc * mw[:, None]
                tl.store(c_ptrs, acc.to(compute_type), mask=token_mask[:, None])


_INT32_LIMIT = 2**31


def _extent(shape: Sequence[int], strides: Sequence[int]) -> int:
    """Elements from the first to one past the last addressed element."""
    if 0 in shape:
        return 0
    return 1 + sum((n - 1) * st for n, st in zip(shape, strides))


def _decline_reason(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    topk_weights: torch.Tensor | None,
    B_zp: torch.Tensor | None,
    mul_routed_weight: bool,
    compute_type: tl.dtype,
    group_size: int,
    block_m: int,
    sub_m: int,
    block_n: int,
    block_k: int,
) -> str | None:
    """Why the kernel cannot take this launch, or None if it can."""
    if B_zp is not None:
        return "zero points are not supported (symmetric int4 only)"
    if A.dtype != torch.bfloat16 or C.dtype != torch.bfloat16:
        return f"activations and output must be bfloat16, got {A.dtype}/{C.dtype}"
    if compute_type != tl.bfloat16:
        return f"compute type must be bfloat16, got {compute_type}"
    if group_size % block_k != 0:
        return f"group size {group_size} is not a multiple of {block_k}"
    K, N = A.size(1), B.size(1)
    if block_m % sub_m != 0:
        return f"BLOCK_SIZE_M {block_m} is not a multiple of {sub_m}"
    if K % block_k != 0:
        return f"K={K} is not a multiple of {block_k}"
    if N % block_n != 0:
        return f"N={N} is not a multiple of {block_n}"
    if (
        B.dtype != torch.uint8
        or B.ndim != 3
        or B.size(2) * 2 != K
        or B.stride(2) != 1
        or B.stride(1) % 4 != 0
        or B.stride(0) % 4 != 0
        or B.data_ptr() % 16 != 0
    ):
        return "weights are not a packed uint8 [E, N, K // 2] tensor aligned to 16 B"
    if A.stride(1) != 1:
        return "activations are not contiguous along K"
    if (
        C.ndim != 3
        or C.stride(2) != 1
        or C.stride(0) != C.size(1) * C.stride(1)
        or C.stride(1) < N
    ):
        return "output is not laid out as [rows, 1 or top_k, N] with a flat row index"
    if mul_routed_weight and (topk_weights is None or not topk_weights.is_contiguous()):
        return "routed weights are missing or not contiguous"
    if (
        _extent(A.shape, A.stride()) >= _INT32_LIMIT
        or _extent(B.shape[1:], B.stride()[1:]) >= _INT32_LIMIT
        or _extent(C.shape, C.stride()) >= _INT32_LIMIT
    ):
        return "a tensor addresses 2**31 or more elements (per expert for weights)"
    return None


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
    without launching anything.

    Only BLOCK_SIZE_M (the alignment of `sorted_token_ids`) is taken from
    `config`: its N and K tiles target the generic kernel.
    """
    group_size = block_shape[1]
    E, N, K = B.size(0), B.size(1), A.size(1)  # E: local experts
    num_tokens = A.size(0) * top_k
    block_m = config["BLOCK_SIZE_M"]
    block_k = 128
    short_k = K // block_k <= 4
    # Tiles measured on gfx1151 (Radeon 8060S), E=256, group 128. Up to 32
    # routed rows per expert on average: one wave per program and a 32-wide N
    # tile; short K loops get one program per sub-block, long ones 2 stages.
    # Larger batches: one 2-wave program per sub-block, no pipelining (deeper
    # pipelines and wider sub-blocks spill), a 128-wide N tile for short K.
    if num_tokens <= 32 * E:
        sub_m, block_n, num_warps = min(16, block_m), 32, 1
        subgrid, stagger = short_k and block_m > sub_m, not short_k
        num_stages = 1 if short_k else 2
    else:
        sub_m, num_warps, num_stages, subgrid = 16, 2, 1, True
        block_n, stagger = (128, False) if K <= 512 else (64, True)
    reason = _decline_reason(
        A,
        B,
        C,
        topk_weights,
        B_zp,
        mul_routed_weight,
        compute_type,
        group_size,
        block_m,
        sub_m,
        block_n,
        block_k,
    )
    if reason is not None:
        logger.info_once(
            "gfx115x int4 MoE kernel not used, falling back to the generic "
            "Triton WNA16 kernel: %s",
            reason,
        )
        return False

    # Each aligned block holds one expert, so at most
    # num_tokens + cdiv(num_tokens, block_m) blocks are non-empty.
    num_m_blocks = min(
        triton.cdiv(sorted_token_ids.size(0), block_m),
        num_tokens + triton.cdiv(num_tokens, block_m),
    )
    nsub = block_m // sub_m if subgrid else 1
    fused_moe_kernel_gptq_int4[(nsub * (N // block_n) * num_m_blocks,)](
        A,
        B,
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
        B.stride(0),
        B.stride(1),
        C.stride(1),
        B_scale.stride(0),
        B_scale.stride(2),
        B_scale.stride(1),
        group_size=group_size,
        BLOCK_SIZE_M=block_m,
        SUB_M=sub_m,
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=block_k,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=top_k,
        compute_type=compute_type,
        STAGGER=stagger,
        SUBGRID=subgrid,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return True


class Gfx115xInt4Experts(TritonWNA16Experts):
    """Triton WNA16 experts with a symmetric int4 kernel for gfx115x."""

    @staticmethod
    def _supports_current_device() -> bool:
        # Not under batch invariance: the tiles depend on the batch size.
        if not current_platform.is_rocm() or envs.VLLM_BATCH_INVARIANT:
            return False
        from vllm.platforms.rocm import on_gfx115x

        return on_gfx115x()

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
