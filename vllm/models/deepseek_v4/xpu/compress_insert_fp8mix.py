# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_SYCL_COMPRESS_OP_NAME = "fused_kv_compress_norm_rope_insert_sparse_attn"


def _can_use_sycl_compress(kv_cache: torch.Tensor, use_fp4_cache: bool) -> bool:
    if getattr(torch.ops._xpu_C, _SYCL_COMPRESS_OP_NAME, None) is None:
        return False
    # The op writes only the paged [num_blocks, block_size, 584] uint8 layout.
    return (
        kv_cache.ndim == 3
        and kv_cache.dtype == torch.uint8
        and kv_cache.shape[-1] == 584
        and not use_fp4_cache
    )


def compress_norm_rope_store_sycl_fp8mix(
    state_cache: torch.Tensor,
    token_to_req_indices: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    kv_cache: torch.Tensor,
    k_cache_metadata: Any,
    compress_ratio: int,
    overlap: bool,
    rope_head_dim: int,
    rms_norm_weight: torch.Tensor,
    rms_norm_eps: float,
    token_stride: int,
    scale_dim: int,
) -> None:
    """SYCL launcher for DeepSeekV4 fp8mix cache insert on XPU.

    This path targets the sparse-attn layout (head=512, nope=448 fp8 + rope bf16).
    It writes the same paged cache layout as the Triton sparse kernel.
    """
    op = getattr(torch.ops._xpu_C, _SYCL_COMPRESS_OP_NAME, None)
    if op is None:
        raise RuntimeError(
            f"This vllm_xpu_kernels build does not provide {_SYCL_COMPRESS_OP_NAME}."
        )

    if kv_cache.ndim != 3 or kv_cache.dtype != torch.uint8 or kv_cache.shape[-1] != 584:
        raise ValueError(
            "SYCL fp8mix path expects uint8 kv_cache layout "
            "[num_blocks, block_size, 584], "
            f"got shape={tuple(kv_cache.shape)}, dtype={kv_cache.dtype}."
        )

    # The SYCL op accepts fp32 or bf16 RMSNorm weight and upcasts to fp32
    # inside the kernel (matching Triton). Only convert exotic dtypes
    # (e.g. fp16) that the kernel does not support, to avoid a hot-path .float().
    if rms_norm_weight.dtype not in (torch.float32, torch.bfloat16):
        rms_norm_weight = rms_norm_weight.float()

    op(
        state_cache,
        token_to_req_indices,
        positions,
        slot_mapping,
        block_table,
        rms_norm_weight,
        rms_norm_eps,
        cos_sin_cache,
        kv_cache,
        k_cache_metadata.slot_mapping,
        kv_cache.shape[1],
        compress_ratio,
        overlap,
        rope_head_dim,
        token_stride,
        scale_dim,
        int(kv_cache.stride(0)),
    )


def _fused_kv_compress_norm_rope_insert_sparse_attn_xpu(
    state_cache: torch.Tensor,
    token_to_req_indices: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    kv_cache: torch.Tensor,
    k_cache_metadata: Any,
    compress_ratio: int,
    overlap: bool,
    rope_head_dim: int,
    rms_norm_weight: torch.Tensor,
    rms_norm_eps: float,
    token_stride: int,
    scale_dim: int,
    head_dim: int,
    use_fp4_cache: bool,
) -> bool:
    """Handle XPU sparse-attn dispatch for head_dim=512.

    The SYCL kernel is used whenever the installed `vllm_xpu_kernels` build
    exposes it and the cache layout it supports is in use; otherwise the caller
    falls back to Triton.

    Returns True when SYCL path completes and caller should return early.
    Returns False when caller should continue with Triton launch.
    """
    if _can_use_sycl_compress(kv_cache, use_fp4_cache):
        logger.info_once(
            "XPU fused KV insert path: sparse_attn_sycl (head_dim=%d)",
            head_dim,
        )
        compress_norm_rope_store_sycl_fp8mix(
            state_cache=state_cache,
            token_to_req_indices=token_to_req_indices,
            positions=positions,
            slot_mapping=slot_mapping,
            block_table=block_table,
            cos_sin_cache=cos_sin_cache,
            kv_cache=kv_cache,
            k_cache_metadata=k_cache_metadata,
            compress_ratio=compress_ratio,
            overlap=overlap,
            rope_head_dim=rope_head_dim,
            rms_norm_weight=rms_norm_weight,
            rms_norm_eps=rms_norm_eps,
            token_stride=token_stride,
            scale_dim=scale_dim,
        )
        return True

    logger.info_once(
        "XPU fused KV insert path: sparse_attn_triton (head_dim=%d, use_fp4_cache=%s)",
        head_dim,
        use_fp4_cache,
    )
    return False
