# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""bf16 linears: small batches on FlashInfer's CuTe DSL low-M kernels, and the
reference `linear` with fp32 accumulation in ordered 1024-wide K groups."""

import torch

from vllm import envs
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.flashinfer import is_flashinfer_autotuning
from vllm.utils.mem_utils import get_max_shared_memory_bytes

from . import use_sm100_kernels
from .ll_gemm_sm120 import sm12x_bf16_ll_gemm, use_sm12x_bf16_ll_gemm

# Up to this many rows, FlashInfer's CuTe DSL low-M kernels run near HBM
# bandwidth (cuBLAS is up to 2x slower); larger batches use cuBLAS.
LOW_M_MAX_TOKENS = 32
# Batch-invariant mode on SM100: weights of at most this many rows run the
# reference K groups (batch invariant; at decode sizes faster than cuBLAS
# without split-K), wider ones cuBLAS.
BI_K_GROUPS_MAX_N = 4096


def use_bi_k_groups(weight: torch.Tensor) -> bool:
    return (
        envs.VLLM_BATCH_INVARIANT
        and use_sm100_kernels()
        and weight.shape[0] <= BI_K_GROUPS_MAX_N
    )


def linear(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    """bf16 `x @ weight.T` with fp32 accumulation (into `out` if given,
    batches over LOW_M_MAX_TOKENS only)."""
    if use_bi_k_groups(weight):
        y = linear_k_groups(x.contiguous(), weight, x.dtype)
        return y if out is None else out.copy_(y)
    if out is not None:
        assert x.shape[0] > LOW_M_MAX_TOKENS
        return torch.mm(x, weight.t(), out=out)
    if use_sm12x_bf16_ll_gemm(x, weight):
        return sm12x_bf16_ll_gemm(x, weight)
    # Autotuning would profile the CuTe DSL kernels past their 32-row limit.
    # Batch-invariant mode keeps every M on the batch-invariant matmul: the
    # CuTe DSL kernels pick a split-K tactic per M bucket.
    if (
        x.shape[0] > LOW_M_MAX_TOKENS
        or is_flashinfer_autotuning()
        or not use_sm100_kernels()
        or envs.VLLM_BATCH_INVARIANT
    ):
        return torch.nn.functional.linear(x, weight)
    from flashinfer import mm_bf16

    return mm_bf16(x, weight.t(), pdl=True, backend="cute-dsl")


@triton.jit
def _unfused(acc):
    # Adding to a tl.dot result folds the addend into its MMA, which changes
    # the rounding order; this keeps the add separate.
    return tl.inline_asm_elementwise(
        "mov.b32 $0, $1;", "=f,f", [acc], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _k_group_tile(
    X,
    W,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SPLIT: tl.constexpr,
    pid_n,
    pid_m,
    pid_k,
    Bias=None,
    group_rows=None,
):
    # Row tiles of at most 64 keep tl.dot on the same mma.sync instruction
    # sequence as the reference's 16x32x32 tiling. With SPLIT, each program computes one
    # K group's partial (`group_rows` rows apart); otherwise it sums the groups
    # in order.
    if group_rows is None:
        group_rows = M
    cols = pid_n * BN + tl.arange(0, BN)
    rows = pid_m * BM + tl.arange(0, BM)
    ks = tl.arange(0, 128)
    first = pid_k if SPLIT else 0
    NUM_GROUPS: tl.constexpr = 1 if SPLIT else (K + 1023) // 1024
    total = tl.zeros((BM, BN), tl.float32)
    for g in tl.static_range(NUM_GROUPS):
        group = first + g
        partial = tl.zeros((BM, BN), tl.float32)
        for tile in range(tl.minimum(8, tl.cdiv(K - group * 1024, 128))):
            k = group * 1024 + tile * 128 + ks
            x = tl.load(
                X + rows[:, None] * K + k[None, :],
                (rows[:, None] < M) & (k[None, :] < K),
                other=0,
            )
            w = tl.load(
                W + cols[None, :] * K + k[:, None],
                (cols[None, :] < N) & (k[:, None] < K),
                other=0,
            )
            partial = tl.dot(x, w, partial)
        if g > 0:
            # Keep a short tail's dot separate from the preceding 1024-wide
            # groups.
            partial = _unfused(partial)
        total = partial if g == 0 else total + partial
    if Bias is not None:
        total = _unfused(total) + tl.load(Bias + cols, cols < N, other=0)[None, :]
    tl.store(
        Y + (first * group_rows + rows[:, None]) * N + cols[None, :],
        total.to(Y.dtype.element_ty),
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit
def _prefetch_k_group_tile(
    W, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, pid_n, pid_k
):
    # Pulls one K group's weight tile into L2, one 128-byte line per element.
    cols = pid_n * BN + tl.arange(0, BN)
    k = pid_k * 1024 + tl.arange(0, 16) * 64
    mask = (cols[:, None] < N) & (k[None, :] < K)
    tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; "
        "@p prefetch.global.L2 [$1]; mov.b32 $0, 0; }",
        "=r,l,r",
        [W + cols[:, None] * K + k[None, :], mask.to(tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _k_group_kernel(
    X,
    W,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SPLIT: tl.constexpr,
    launch_pdl: tl.constexpr,
    Bias=None,
):
    if SPLIT and tl.program_id(1) == 0:
        _prefetch_k_group_tile(W, N, K, BN, tl.program_id(0), tl.program_id(2))
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    _k_group_tile(
        X,
        W,
        Y,
        M,
        N,
        K,
        BM,
        BN,
        SPLIT,
        tl.program_id(0),
        tl.program_id(1),
        tl.program_id(2),
        Bias=Bias,
    )


@triton.jit
def _k_group_bmm_kernel(
    X,
    W,
    Y,
    M,
    num_batches,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    GROUPS: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    # Batch b's K group g: its partial at rows `(g * num_batches + b) * M`.
    b = tl.program_id(2) // GROUPS
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    _k_group_tile(
        X + b * M * K,
        W + b * N * K,
        Y + b * M * N,
        M,
        N,
        K,
        BM,
        BN,
        GROUPS > 1,
        tl.program_id(0),
        tl.program_id(1),
        tl.program_id(2) % GROUPS,
        Bias=None,
        group_rows=num_batches * M,
    )


@triton.jit
def _k_group_sum_kernel(
    Partials,
    Y,
    MN,
    GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
    launch_pdl: tl.constexpr,
    Bias=None,
    N: tl.constexpr = 1,
):
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < MN
    total = tl.load(Partials + offs, mask)
    for group in range(1, GROUPS):
        total = total + tl.load(Partials + group * MN + offs, mask)
    if Bias is not None:
        total += tl.load(Bias + offs % N)
    tl.store(Y + offs, total, mask)


@triton.jit
def _k_group_tma_kernel(
    XDesc,
    WDesc,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    LAUNCH_DEPENDENTS: tl.constexpr,
    Bias=None,
):
    # One output tile over all of K: each group's partial accumulates on the
    # tensor cores and is added to the running sum in order.
    TILES: tl.constexpr = (K + BK - 1) // BK
    GROUP_TILES: tl.constexpr = 1024 // BK
    rows = tl.program_id(1) * BM
    cols = tl.program_id(0) * BN
    tl.extra.cuda.gdc_wait()
    if LAUNCH_DEPENDENTS:
        tl.extra.cuda.gdc_launch_dependents()
    total = tl.zeros((BM, BN), tl.float32)
    partial = tl.zeros((BM, BN), tl.float32)
    for tile in tl.range(TILES, warp_specialize=True):
        x = XDesc.load([rows, tile * BK])
        w = WDesc.load([cols, tile * BK])
        partial = tl.dot(x, w.T, partial)
        if tile % GROUP_TILES == GROUP_TILES - 1 or tile == TILES - 1:
            total = total + partial
            partial = tl.zeros((BM, BN), tl.float32)
    r = rows + tl.arange(0, BM)[:, None]
    c = cols + tl.arange(0, BN)[None, :]
    if Bias is not None:
        total = _unfused(total) + tl.load(Bias + c, c < N, other=0)
    tl.store(Y + r * N + c, total.to(Y.dtype.element_ty), (r < M) & (c < N))


# From this many rows, 128-row TMA tiles over all of K fill the GPU.
TMA_MIN_TOKENS = 2048


def k_group_partials(
    x: torch.Tensor,
    weight: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
    launch_dependents: bool = False,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """fp32 partials [G, T, N] of `x @ weight.T` whose in-order sum over G is
    the reference `linear`. G is 1 (already summed, in `out_dtype`) when
    there are enough rows to fill the GPU without splitting K. With
    `launch_dependents`, the next kernel may start (and must wait) while
    the TMA kernel runs. `bias` is added in fp32 when G is 1."""
    assert x.is_contiguous() and weight.is_contiguous()
    tokens, hidden = x.shape
    n = weight.shape[0]
    # SM86/89 and SM12x allow ~99 KiB of shared memory per block; SM80 and
    # SM90+ allow 163-227 KiB.
    small_smem = get_max_shared_memory_bytes() < 128 * 1024
    if tokens >= TMA_MIN_TOKENS and current_platform.has_device_capability(90):
        from triton.tools.tensor_descriptor import TensorDescriptor

        out = torch.empty((1, tokens, n), dtype=out_dtype, device=x.device)
        # With ~99 KiB, two 48 KiB stages fit.
        block_n = 64 if tokens < 4096 or small_smem else 128
        _k_group_tma_kernel[(triton.cdiv(n, block_n), triton.cdiv(tokens, 128))](
            TensorDescriptor.from_tensor(x, [128, 128]),
            TensorDescriptor.from_tensor(weight, [block_n, 128]),
            out,
            tokens,
            n,
            hidden,
            128,
            block_n,
            128,
            launch_dependents,
            bias,
            num_warps=4 if block_n == 64 else 8,
            num_stages=2 if small_smem else 4 if block_n == 64 else 3,
            enable_fp_fusion=False,
            launch_pdl=True,
        )
        return out
    block_m = 16 if tokens <= 128 else 64
    block_n = 32 if tokens <= 16 else 64 if tokens <= 256 else 128
    groups = triton.cdiv(hidden, 1024)
    split = groups > 1 and tokens < 4096
    num_warps = 4 if block_n <= 64 else 8
    num_stages = 4 if not split else 3 if block_n <= 64 else 2
    if small_smem:
        num_stages = min(num_stages, 2)
    out = torch.empty(
        (groups if split else 1, tokens, n),
        dtype=torch.float32 if split else out_dtype,
        device=x.device,
    )
    grid = (
        triton.cdiv(n, block_n),
        triton.cdiv(tokens, block_m),
        groups if split else 1,
    )
    _k_group_kernel[grid](
        x,
        weight,
        out,
        tokens,
        n,
        hidden,
        block_m,
        block_n,
        split,
        Bias=None if split else bias,
        num_warps=num_warps,
        num_stages=num_stages,
        enable_fp_fusion=False,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    return out


def bmm_k_groups(
    x: torch.Tensor, weight: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    """`x[b] @ weight[b].T` for bf16 `x` [B, T, K] and `weight` [B, N, K], as
    `linear_k_groups` (each 1024-wide K group in fp32, summed in order).
    A row's result does not depend on T."""
    assert x.is_contiguous() and weight.is_contiguous()
    batches, tokens, hidden = x.shape
    n = weight.shape[1]
    groups = triton.cdiv(hidden, 1024)
    block_m = 16 if tokens <= 128 else 64
    block_n = 32 if tokens <= 16 else 64 if tokens <= 256 else 128
    out = torch.empty(
        (groups, batches, tokens, n),
        dtype=torch.float32 if groups > 1 else out_dtype,
        device=x.device,
    )
    if tokens == 0:
        return out[0]
    _k_group_bmm_kernel[
        (triton.cdiv(n, block_n), triton.cdiv(tokens, block_m), batches * groups)
    ](
        x,
        weight,
        out,
        tokens,
        batches,
        n,
        hidden,
        block_m,
        block_n,
        groups,
        num_warps=4 if block_n <= 64 else 8,
        num_stages=3 if block_n <= 64 else 2,
        enable_fp_fusion=False,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    if groups == 1:
        return out[0]
    total = torch.empty(out.shape[1:], dtype=out_dtype, device=x.device)
    _k_group_sum_kernel[(triton.cdiv(total.numel(), 1024),)](
        out,
        total,
        total.numel(),
        groups,
        1024,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    return total


def linear_k_groups(
    x: torch.Tensor,
    weight: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """`x @ weight.T + bias` for bf16 `x` [T, K], `weight` [N, K], `bias` [N].

    Each 1024-wide K group is accumulated in fp32 and the partials are summed in
    order, as in the reference `linear`; `bias` is added before the output cast.
    """
    partials = k_group_partials(x, weight, out_dtype, bias=bias)
    if partials.shape[0] == 1:
        return partials[0]
    out = torch.empty(partials.shape[1:], dtype=out_dtype, device=x.device)
    _k_group_sum_kernel[(triton.cdiv(out.numel(), 1024),)](
        partials,
        out,
        out.numel(),
        partials.shape[0],
        1024,
        launch_pdl=current_platform.is_arch_support_pdl(),
        Bias=bias,
        N=1 if bias is None else out.shape[1],
    )
    return out
