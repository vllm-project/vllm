# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""kpool indexer ops for GLM-5.3-Flash on XPU, backed by DeepKLOX SYCL kernels.

DeepKLOX must be built with the `kpool` kernel group; there is no fallback.
"""

from __future__ import annotations

import torch

from vllm._xpu_ops import xpu_ops
from vllm.models.glm5next.nvidia.ops.kpool_compress import INDEX_HEAD_DIM

__all__ = [
    "INDEX_HEAD_DIM",
    "expand_pools_and_append_tail",
    "fwht128_quant_fp8",
    "kpool_compress_prefill_and_write_cache",
    "kpool_decode_update_and_maybe_write_cache_batched",
    "kpool_seed_tail_cache",
]


def _check_head_dim(head_dim: int) -> None:
    if head_dim != INDEX_HEAD_DIM:
        raise ValueError(
            f"DeepKLOX kpool kernels support head_dim={INDEX_HEAD_DIM}, got {head_dim}."
        )


def fwht128_quant_fp8(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate each 128-wide row by Hadamard-128, then FP8-quantize.

    Args:
        q: `[rows, 128]` bf16 — one head vector per row.

    Returns:
        (q_fp8 `[rows, 128]` float8_e4m3fn, scale `[rows, 1]` float32).

    """
    _check_head_dim(q.shape[-1])
    return xpu_ops.kpool_fwht_quant_fp8(q.contiguous())


def kpool_compress_prefill_and_write_cache(
    kv_cache: torch.Tensor,
    k: torch.Tensor,
    gate_score: torch.Tensor,
    ape: torch.Tensor,
    slot_mapping: torch.Tensor,
    pool_size: int,
    head_dim: int = INDEX_HEAD_DIM,
    round_scale: bool = True,
) -> None:
    """Compress every completed pool of a flat prefill batch into the cache.

    DeepKLOX builds each pool's window in-kernel.

    Args:
        kv_cache: indexer K cache `[num_blocks, block_size, head_dim+4]` uint8.
        k: `[n, head_dim]` bf16 — raw per-token K.
        gate_score: `[n, head_dim]` — per-token gate score.
        ape: `[pool_size, head_dim]` fp32 — per-slot position bias.
        slot_mapping: `[n]` — pool-granular slot on each pool's last token,
            -1 elsewhere.
        pool_size: tokens per pool.
        head_dim: indexer head dimension.
        round_scale: use a power-of-two (ue8m0) scale.

    """
    n = slot_mapping.shape[0]
    if n < pool_size:
        return
    _check_head_dim(head_dim)
    xpu_ops.kpool_compress_prefill_and_write_cache(
        kv_cache, k, gate_score, ape, slot_mapping, pool_size, round_scale
    )


def kpool_seed_tail_cache(
    tail_kv_cache: torch.Tensor,
    key: torch.Tensor,
    gate_score: torch.Tensor,
    tslot: torch.Tensor,
    kpool: int,
    head_dim: int = INDEX_HEAD_DIM,
) -> None:
    """Seed each request's incomplete trailing pool into its paged tail.

    Args:
        tail_kv_cache: `[num_blocks, 2, kpool, head_dim]` bf16.
        key: `[n_tokens, head_dim]` bf16.
        gate_score: `[n_tokens, head_dim]` bf16.
        tslot: `[n_tokens]` — `block * kpool + pos % kpool`, or < 0.
        kpool: tokens per pool.
        head_dim: indexer head dimension.

    """
    _check_head_dim(head_dim)
    xpu_ops.kpool_seed_tail_cache(tail_kv_cache, key, gate_score, tslot, kpool)


def kpool_decode_update_and_maybe_write_cache_batched(
    kv_cache: torch.Tensor,
    tail_kv_cache: torch.Tensor,
    tail_slot_mapping: torch.Tensor,
    key: torch.Tensor,
    slot_score: torch.Tensor,
    ape: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    pool_size: int,
    head_dim: int = INDEX_HEAD_DIM,
    round_scale: bool = True,
) -> None:
    """Batched decode-step kpool update; see the NVIDIA module for semantics.

    Args:
        kv_cache: indexer K cache `[num_blocks, block_size, head_dim+4]` uint8.
        tail_kv_cache: `[num_blocks, 2, pool_size, head_dim]` bf16.
        tail_slot_mapping: `[num_requests, next_n]` int32.
        key: `[num_requests, next_n, head_dim]` bf16.
        slot_score: `[num_requests, next_n, head_dim]` bf16.
        ape: `[pool_size, head_dim]` fp32.
        slot_mapping: `[num_requests, next_n]` int32, pool-granular.
        positions: `[num_requests, next_n]` int32, token-granular.
        pool_size: tokens per pool.
        head_dim: indexer head dimension.
        round_scale: use a power-of-two (ue8m0) scale.

    """
    _check_head_dim(head_dim)
    xpu_ops.kpool_decode_update_and_write_cache(
        kv_cache,
        tail_kv_cache,
        tail_slot_mapping,
        key,
        slot_score,
        ape,
        slot_mapping,
        positions,
        pool_size,
        round_scale=round_scale,
    )


def expand_pools_and_append_tail(
    pool_ids: torch.Tensor,
    seq_lens: torch.Tensor,
    pool_size: int,
) -> torch.Tensor:
    """Expand selected pool ids to token ids and append the trailing pool.

    Args:
        pool_ids: `[rows, n_groups]` int32 or int64 — selected pools, -1
            when unfilled.
        seq_lens: `[rows]` int32 — token-granular sequence length.
        pool_size: tokens per pool.

    Returns:
        `[rows, n_groups * pool_size + pool_size - 1]` int32.

    """
    return xpu_ops.kpool_expand_pools_and_append_tail(pool_ids, seq_lens, pool_size)
