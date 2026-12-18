# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Blackwell (SM100/SM103) fused separate-input QKV projection (`M <= 128`)."""

import torch

import vllm.envs as envs
from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units

from . import use_sm100_kernels

_LOW_M_MAX_TOKENS = 32
# Above 128 tokens, separate-input QKV becomes compute-bound and cuBLAS wins.
QKV_MAX_TOKENS = 128


def _segment_tiles(
    k_start: int, v_start: int, out_features: int, block_n: int
) -> tuple[int, int, int]:
    return (
        triton.cdiv(k_start, block_n),
        triton.cdiv(v_start - k_start, block_n),
        triton.cdiv(out_features - v_start, block_n),
    )


@triton.jit(
    do_not_specialize=["M", "N", "k_start", "v_start", "num_q_tiles", "num_k_tiles"]
)
def _separate_qkv_low_m_kernel(
    x_q_ptr,
    x_k_ptr,
    x_v_ptr,
    weight_desc,
    out_ptr,
    M,
    N,
    K: tl.constexpr,
    k_start,
    v_start,
    stride_xq_m,
    stride_xk_m,
    stride_xv_m,
    num_q_tiles,
    num_k_tiles,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """Low-M (`1 <= M <= 32`) separate-input QKV with TMA weight loads."""
    tl.extra.cuda.gdc_wait()
    pid_n = tl.program_id(axis=0)
    pid_m = tl.program_id(axis=1)
    if pid_n < num_q_tiles:
        seg_col_offset = pid_n * BLOCK_SIZE_N
        seg_col_start = 0
        seg_num_cols = k_start
        x_ptr = x_q_ptr
        stride_x_m = stride_xq_m
    elif pid_n < num_q_tiles + num_k_tiles:
        seg_col_offset = (pid_n - num_q_tiles) * BLOCK_SIZE_N
        seg_col_start = k_start
        seg_num_cols = v_start - k_start
        x_ptr = x_k_ptr
        stride_x_m = stride_xk_m
    else:
        seg_col_offset = (pid_n - num_q_tiles - num_k_tiles) * BLOCK_SIZE_N
        seg_col_start = v_start
        seg_num_cols = N - v_start
        x_ptr = x_v_ptr
        stride_x_m = stride_xv_m

    row_start = pid_m * BLOCK_SIZE_M
    weight_row_start = seg_col_start + seg_col_offset
    offs_m = row_start + tl.arange(0, BLOCK_SIZE_M)
    seg_offs_n = seg_col_offset + tl.arange(0, BLOCK_SIZE_N)
    row_mask = offs_m[:, None] < M
    col_mask = seg_offs_n[None, :] < seg_num_cols
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k_offset in range(0, K, BLOCK_SIZE_K):
        offs_k = k_offset + tl.arange(0, BLOCK_SIZE_K)
        weight_tile = weight_desc.load([weight_row_start, k_offset])
        x_tile = tl.load(
            x_ptr + offs_m[:, None].to(tl.int64) * stride_x_m + offs_k[None, :],
            mask=row_mask & (offs_k[None, :] < K),
            other=0.0,
        )
        accumulator = tl.dot(x_tile, weight_tile.T, accumulator)

    tl.store(
        out_ptr
        + offs_m[:, None].to(tl.int64) * N
        + (seg_col_start + seg_offs_n)[None, :],
        accumulator.to(out_ptr.dtype.element_ty),
        mask=row_mask & col_mask,
    )
    tl.extra.cuda.gdc_launch_dependents()


@triton.jit(
    do_not_specialize=["M", "N", "k_start", "v_start", "num_q_tiles", "num_k_tiles"]
)
def _separate_qkv_tcgen05_kernel(
    x_q_desc,
    x_k_desc,
    x_v_desc,
    weight_desc,
    out_ptr,
    M,
    N,
    K: tl.constexpr,
    k_start,
    v_start,
    num_q_tiles,
    num_k_tiles,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """Mid-M (`33 <= M <= 128`) separate-input QKV with 4 TMA descriptors."""
    tl.extra.cuda.gdc_wait()
    pid_n = tl.program_id(axis=0)
    pid_m = tl.program_id(axis=1)
    row_start = pid_m * BLOCK_SIZE_M
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    NUM_K_TILES: tl.constexpr = (K + BLOCK_SIZE_K - 1) // BLOCK_SIZE_K
    # Triton requires each TMA descriptor to be loaded in its own static branch
    # rather than selected into a single variable across dynamic control flow.
    if pid_n < num_q_tiles:
        seg_col_offset = pid_n * BLOCK_SIZE_N
        seg_col_start = 0
        seg_num_cols = k_start
        for k_tile_idx in tl.range(NUM_K_TILES, warp_specialize=True):
            k_offset = k_tile_idx * BLOCK_SIZE_K
            x_tile = x_q_desc.load([row_start, k_offset])
            weight_tile = weight_desc.load([seg_col_offset, k_offset])
            accumulator = tl.dot(x_tile, weight_tile.T, accumulator)
    elif pid_n < num_q_tiles + num_k_tiles:
        seg_col_offset = (pid_n - num_q_tiles) * BLOCK_SIZE_N
        seg_col_start = k_start
        seg_num_cols = v_start - k_start
        weight_row_start = k_start + seg_col_offset
        for k_tile_idx in tl.range(NUM_K_TILES, warp_specialize=True):
            k_offset = k_tile_idx * BLOCK_SIZE_K
            x_tile = x_k_desc.load([row_start, k_offset])
            weight_tile = weight_desc.load([weight_row_start, k_offset])
            accumulator = tl.dot(x_tile, weight_tile.T, accumulator)
    else:
        seg_col_offset = (pid_n - num_q_tiles - num_k_tiles) * BLOCK_SIZE_N
        seg_col_start = v_start
        seg_num_cols = N - v_start
        weight_row_start = v_start + seg_col_offset
        for k_tile_idx in tl.range(NUM_K_TILES, warp_specialize=True):
            k_offset = k_tile_idx * BLOCK_SIZE_K
            x_tile = x_v_desc.load([row_start, k_offset])
            weight_tile = weight_desc.load([weight_row_start, k_offset])
            accumulator = tl.dot(x_tile, weight_tile.T, accumulator)

    offs_m = row_start + tl.arange(0, BLOCK_SIZE_M)[:, None]
    seg_offs_n = seg_col_offset + tl.arange(0, BLOCK_SIZE_N)[None, :]
    tl.store(
        out_ptr + offs_m.to(tl.int64) * N + (seg_col_start + seg_offs_n),
        accumulator.to(out_ptr.dtype.element_ty),
        mask=(offs_m < M) & (seg_offs_n < seg_num_cols),
    )
    tl.extra.cuda.gdc_launch_dependents()


def use_qkv_linear(
    x_q: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    weight: torch.Tensor,
    k_start: int,
    v_start: int,
) -> bool:
    """Whether Blackwell fused separate-input QKV serves these operands."""
    if not use_sm100_kernels() or envs.VLLM_BATCH_INVARIANT:
        return False
    if not (
        x_q.is_cuda
        and x_q.ndim == 2
        and weight.ndim == 2
        and x_q.shape == x_k.shape == x_v.shape
        and weight.shape[1] == x_q.shape[1]
        and x_q.device == x_k.device == x_v.device == weight.device
        and x_q.dtype == x_k.dtype == x_v.dtype == weight.dtype == torch.bfloat16
    ):
        return False
    num_tokens, hidden_size = x_q.shape
    out_features = weight.shape[0]
    if not (
        0 < num_tokens <= QKV_MAX_TOKENS and hidden_size >= 16 and hidden_size % 8 == 0
    ):
        return False
    if not (0 < k_start < v_start < out_features):
        return False
    # For tiny batches on narrow TP shards, FlashInfer's CuTe-DSL GEMV splits
    # K across SMs and stays faster than a split-free fused launch.
    if num_tokens <= 2:
        total_tiles_bn64 = sum(_segment_tiles(k_start, v_start, out_features, 64))
        num_sms = num_compute_units()
        if (num_tokens == 1 and total_tiles_bn64 < num_sms // 2) or (
            num_tokens == 2 and total_tiles_bn64 < num_sms // 4
        ):
            return False
    # TMA requires 16-byte aligned base addresses and inner-dimension strides.
    return all(
        tensor.stride(1) == 1
        and tensor.stride(0) % 8 == 0
        and tensor.data_ptr() % 16 == 0
        for tensor in (x_q, x_k, x_v, weight)
    )


def qkv_linear(
    x_q: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    weight: torch.Tensor,
    k_start: int,
    v_start: int,
) -> torch.Tensor:
    """Fused Blackwell separate-input QKV projection for `1 <= M <= 128`.

    Computes three consecutive column segments of `[M, N]` in one launch:
    `[0, k_start)` from `x_q`, `[k_start, v_start)` from `x_k`, and
    `[v_start, N)` from `x_v`, each `[M, K]` in bf16 with fp32 accumulation.
    """
    from triton.tools.tensor_descriptor import TensorDescriptor

    num_tokens, hidden_size = x_q.shape
    out_features = weight.shape[0]
    assert 0 < num_tokens <= QKV_MAX_TOKENS and 0 < k_start < v_start < out_features
    out = torch.empty((num_tokens, out_features), dtype=x_q.dtype, device=x_q.device)
    num_sms = num_compute_units()
    total_tiles_bn64 = sum(_segment_tiles(k_start, v_start, out_features, 64))

    if num_tokens <= _LOW_M_MAX_TOKENS:
        block_m = 16 if num_tokens <= 16 else 32
        # Size BLOCK_SIZE_N to fill ~1 SM wave without split-K (validated on
        # SM100/SM103): use BLOCK_SIZE_K=128 on multi-wave shapes to preserve
        # occupancy, and BLOCK_SIZE_K=256 on single-wave/narrow shapes to halve
        # K-loop iterations.
        if total_tiles_bn64 > num_sms:
            block_n, target_block_k, max_stages = 64, 128, 5
        elif total_tiles_bn64 >= num_sms // 2:
            block_n, target_block_k, max_stages = 64, 256, 4
        elif total_tiles_bn64 >= num_sms // 4:
            block_n, target_block_k, max_stages = 32, 256, 4
        else:
            block_n, target_block_k, max_stages = 16, 256, 4
        block_k = (
            target_block_k
            if hidden_size >= target_block_k
            else (
                128
                if hidden_size >= 128
                else max(16, triton.next_power_of_2(hidden_size))
            )
        )
        num_q_tiles, num_k_tiles, num_v_tiles = _segment_tiles(
            k_start, v_start, out_features, block_n
        )
        num_stages = min(max_stages, max(2, triton.cdiv(hidden_size, block_k)))
        grid = (
            num_q_tiles + num_k_tiles + num_v_tiles,
            triton.cdiv(num_tokens, block_m),
        )
        _separate_qkv_low_m_kernel[grid](
            x_q,
            x_k,
            x_v,
            TensorDescriptor.from_tensor(weight, [block_n, block_k]),
            out,
            num_tokens,
            out_features,
            hidden_size,
            k_start,
            v_start,
            x_q.stride(0),
            x_k.stride(0),
            x_v.stride(0),
            num_q_tiles,
            num_k_tiles,
            BLOCK_SIZE_M=block_m,
            BLOCK_SIZE_N=block_n,
            BLOCK_SIZE_K=block_k,
            num_warps=4,
            num_stages=num_stages,
            launch_pdl=True,
        )
        return out

    block_m = 64 if num_tokens <= 64 else 128
    block_n = 128 if total_tiles_bn64 > num_sms else 64
    block_k = (
        128 if hidden_size >= 128 else max(16, triton.next_power_of_2(hidden_size))
    )
    num_q_tiles, num_k_tiles, num_v_tiles = _segment_tiles(
        k_start, v_start, out_features, block_n
    )
    num_warps = 8 if block_n == 128 else 4
    max_stages = (
        (4 if block_m == 64 else 3) if block_n == 128 else (5 if block_m == 64 else 4)
    )
    num_stages = min(max_stages, max(2, triton.cdiv(hidden_size, block_k)))
    grid = (
        num_q_tiles + num_k_tiles + num_v_tiles,
        triton.cdiv(num_tokens, block_m),
    )
    _separate_qkv_tcgen05_kernel[grid](
        TensorDescriptor.from_tensor(x_q, [block_m, block_k]),
        TensorDescriptor.from_tensor(x_k, [block_m, block_k]),
        TensorDescriptor.from_tensor(x_v, [block_m, block_k]),
        TensorDescriptor.from_tensor(weight, [block_n, block_k]),
        out,
        num_tokens,
        out_features,
        hidden_size,
        k_start,
        v_start,
        num_q_tiles,
        num_k_tiles,
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
        launch_pdl=True,
    )
    return out
