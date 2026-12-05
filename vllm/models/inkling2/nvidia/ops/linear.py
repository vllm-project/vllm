# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""bf16 linears: small batches on FlashInfer's CuTe DSL low-M kernels, and the
reference `linear` with fp32 accumulation in ordered 1024-wide K groups."""

from typing import Any

import torch

from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    TritonWarmupTensor,
    triton_kernel_dispatcher_with_warmup,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.flashinfer import is_flashinfer_autotuning
from vllm.utils.mem_utils import get_max_shared_memory_bytes

from . import use_sm100_kernels
from .ll_gemm_sm120 import sm12x_bf16_ll_gemm, use_sm12x_bf16_ll_gemm

# Up to this many rows, FlashInfer's CuTe DSL low-M kernels run near HBM
# bandwidth (cuBLAS is up to 2x slower); larger batches use cuBLAS.
LOW_M_MAX_TOKENS = 32


def linear(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    """bf16 `x @ weight.T` with fp32 accumulation (into `out` if given,
    batches over LOW_M_MAX_TOKENS only)."""
    if out is not None:
        assert x.shape[0] > LOW_M_MAX_TOKENS
        return torch.mm(x, weight.t(), out=out)
    if use_sm12x_bf16_ll_gemm(x, weight):
        return sm12x_bf16_ll_gemm(x, weight)
    # Autotuning would profile the CuTe DSL kernels past their 32-row limit.
    if (
        x.shape[0] > LOW_M_MAX_TOKENS
        or is_flashinfer_autotuning()
        or not use_sm100_kernels()
    ):
        return torch.nn.functional.linear(x, weight)
    from flashinfer import mm_bf16

    return mm_bf16(x, weight.t(), pdl=True, backend="cute-dsl")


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
):
    # Row tiles of at most 64 keep tl.dot on the same mma.sync instruction
    # sequence as the reference's 16x32x32 tiling. With SPLIT, each program computes one
    # K group's partial; otherwise it sums the groups in order.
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
            # groups; folding total into its MMA changes the rounding order.
            partial = tl.inline_asm_elementwise(
                "mov.b32 $0, $1;",
                "=f,f",
                [partial],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
        total = partial if g == 0 else total + partial
    tl.store(
        Y + (first * M + rows[:, None]) * N + cols[None, :],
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


def _k_group_options(tokens: int, hidden: int) -> dict[str, Any]:
    """Tile sizes and launch options of `_k_group_kernel` for `tokens` rows."""
    block_n = 32 if tokens <= 16 else 64 if tokens <= 256 else 128
    split = hidden > 1024 and tokens < 4096
    num_stages = 4 if not split else 3 if block_n <= 64 else 2
    if get_max_shared_memory_bytes() < 128 * 1024:
        num_stages = min(num_stages, 2)
    return dict(
        BM=16 if tokens <= 128 else 64,
        BN=block_n,
        SPLIT=split,
        num_warps=4 if block_n <= 64 else 8,
        num_stages=num_stages,
        enable_fp_fusion=False,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )


def _k_group_warmup_inputs(*, n: int, k: int) -> list[dict[str, Any]]:
    # One case per tile configuration below TMA_MIN_TOKENS rows.
    return [
        dict(
            grid=(1, 1, 1),
            X=TritonWarmupTensor(torch.bfloat16),
            W=TritonWarmupTensor(torch.bfloat16),
            Y=TritonWarmupTensor(torch.float32),
            M=tokens,
            N=n,
            K=k,
            **_k_group_options(tokens, k),
        )
        for tokens in (16, 128, 256, TMA_MIN_TOKENS - 1)
    ]


@triton_kernel_dispatcher_with_warmup(warmup_inputs=_k_group_warmup_inputs)
@triton.jit(do_not_specialize=["M"])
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
    )


def _k_group_sum_warmup_inputs(*, groups: int) -> dict[str, Any]:
    return dict(
        grid=(1,),
        Partials=TritonWarmupTensor(torch.float32),
        Y=TritonWarmupTensor(torch.float32),
        # Layer widths are multiples of 16, so M * N always is too.
        MN=16,
        GROUPS=groups,
        BLOCK=1024,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )


@triton_kernel_dispatcher_with_warmup(warmup_inputs=_k_group_sum_warmup_inputs)
@triton.jit
def _k_group_sum_kernel(
    Partials, Y, MN, GROUPS: tl.constexpr, BLOCK: tl.constexpr, launch_pdl: tl.constexpr
):
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < MN
    total = tl.load(Partials + offs, mask)
    for group in range(1, GROUPS):
        total = total + tl.load(Partials + group * MN + offs, mask)
    tl.store(Y + offs, total, mask)


@triton.jit(do_not_specialize=["M"])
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
    tl.store(Y + r * N + c, total.to(Y.dtype.element_ty), (r < M) & (c < N))


# From this many rows, 128-row TMA tiles over all of K fill the GPU.
TMA_MIN_TOKENS = 2048


def k_group_partials(
    x: torch.Tensor,
    weight: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
    launch_dependents: bool = False,
) -> torch.Tensor:
    """fp32 partials [G, T, N] of `x @ weight.T` whose in-order sum over G is
    the reference `linear`. G is 1 (already summed, in `out_dtype`) when
    there are enough rows to fill the GPU without splitting K. With
    `launch_dependents`, the next kernel may start (and must wait) while
    the TMA kernel runs."""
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
            num_warps=4 if block_n == 64 else 8,
            num_stages=2 if small_smem else 4 if block_n == 64 else 3,
            enable_fp_fusion=False,
            launch_pdl=True,
        )
        return out
    options = _k_group_options(tokens, hidden)
    groups = triton.cdiv(hidden, 1024) if options["SPLIT"] else 1
    out = torch.empty(
        (groups, tokens, n),
        dtype=torch.float32 if options["SPLIT"] else out_dtype,
        device=x.device,
    )
    grid = (
        triton.cdiv(n, options["BN"]),
        triton.cdiv(tokens, options["BM"]),
        groups,
    )
    _k_group_kernel[grid](x, weight, out, tokens, n, hidden, **options)
    return out


def warm_linear_k_groups(n: int, k: int) -> None:
    """Registers the kernels `linear_k_groups` runs for an `[n, k]` weight
    with fp32 output below `TMA_MIN_TOKENS` rows for JIT warmup."""
    _k_group_kernel.register_warmup(n=n, k=k)
    if k > 1024:
        _k_group_sum_kernel.register_warmup(groups=triton.cdiv(k, 1024))


def linear_k_groups(
    x: torch.Tensor, weight: torch.Tensor, out_dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """`x @ weight.T` for bf16 `x` [T, K] and `weight` [N, K].

    Each 1024-wide K group is accumulated in fp32 and the partials are summed in
    order, as in the reference `linear`.
    """
    partials = k_group_partials(x, weight, out_dtype)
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
    )
    return out
