# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unquantized fp16/bf16 Triton GEMM for medium prefill batches on gfx1201."""

import torch

from vllm import envs
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["M"])
def _gfx1201_prefill_gemm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_bn,
    stride_cm,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """C[M, N] = A[M, K] @ B[N, K]^T, bf16/fp16 in, fp32 accumulate (WMMA).

    Partial M and N tiles wrap around instead of masking the loads, and K must be
    a multiple of BLOCK_K: masked loads make this kernel many times slower.
    """
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    width = GROUP_M * num_pid_n
    group_id = pid // width
    first_m = group_id * GROUP_M
    group_size = min(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + ((pid % width) % group_size)
    pid_n = (pid % width) // group_size

    om = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    on = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + (om % M)[:, None] * stride_am + rk[None, :]
    b_ptrs = b_ptr + (on % N)[None, :] * stride_bn + rk[:, None]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K // BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K

    c = acc.to(c_ptr.dtype.element_ty)
    c_ptrs = c_ptr + om[:, None] * stride_cm + on[None, :]
    tl.store(c_ptrs, c, mask=(om[:, None] < M) & (on[None, :] < N))


def use_gfx1201_prefill_gemm(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> bool:
    """Whether `gfx1201_prefill_gemm` replaces `F.linear` for this call on gfx1201.

    The bounds come from a sweep against `F.linear` on a Radeon AI PRO R9700
    (torch 2.14, Triton 3.8): `F.linear` often wins at N = 4096 and at K = 2048,
    and in part of the window when K is a multiple of 8192. N = 32768 is the
    largest output measured.
    """
    if not (
        envs.VLLM_ROCM_USE_SKINNY_GEMM
        and bias is None
        and x.dtype in (torch.float16, torch.bfloat16)
        and weight.dtype == x.dtype
        and x.dim() == 2
        and x.shape[1] == weight.shape[1]
        and x.stride(1) == 1
        and weight.stride(1) == 1
    ):
        return False

    M, K = x.shape
    N = weight.shape[0]
    return (
        256 < M <= 384
        and 5120 <= N <= 32768
        and K >= 3584
        and K % 64 == 0  # the kernel's K tile
        and K % 8192 != 0
        # The kernel computes 32-bit row offsets.
        and max(M, N) * max(weight.stride(0), x.stride(0)) < 1 << 31
    )


def gfx1201_prefill_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    M, K = x.shape
    N = weight.shape[0]
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    BLOCK_M, BLOCK_N, BLOCK_K = 128, 128, 64
    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
    _gfx1201_prefill_gemm_kernel[grid](
        x,
        weight,
        out,
        M,
        N,
        K,
        x.stride(0),
        weight.stride(0),
        out.stride(0),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        GROUP_M=8,
        num_warps=4,
        num_stages=1,
        waves_per_eu=2,
    )
    return out
