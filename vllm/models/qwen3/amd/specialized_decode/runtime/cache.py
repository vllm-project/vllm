# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV-cache binding helpers for the Qwen3 ROCm specialized decode."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class KVCacheBinding:
    key_caches: tuple[torch.Tensor, ...]
    value_caches: tuple[torch.Tensor, ...]
    key_ptrs: tuple[int, ...]
    value_ptrs: tuple[int, ...]
    block_size: int
    num_blocks: int


def _qualified_rocm_attention(attn) -> bool:
    backend = getattr(attn, "attn_backend", None)
    if backend is None or backend.get_name() != "ROCM_ATTN":
        return False
    if getattr(attn, "kv_sharing_target_layer_name", None) is not None:
        return False
    impl = getattr(attn, "impl", None)
    return impl is not None and not getattr(impl, "_use_interleaved_v_cache", False)


def _gather_one_layer_binding(
    kv: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, int, int, int, int] | None:
    if (
        not isinstance(kv, torch.Tensor)
        or kv.dtype != torch.bfloat16
        or kv.dim() != 4
        or kv.shape[1] != 2
        or kv.shape[3] != num_kv_heads * head_dim
        or kv.stride(3) != 1
        or kv.stride(2) != kv.shape[3]
        or kv.stride(0) != kv.shape[2] * kv.shape[3]
    ):
        return None

    # Keep the two views alive for the lifetime of the native binding.
    key_cache = kv[:, 0]
    value_cache = kv[:, 1]
    return (
        key_cache,
        value_cache,
        key_cache.data_ptr(),
        value_cache.data_ptr(),
        kv.shape[2],
        kv.shape[0],
    )


def gather_kv_bindings(
    model,
    num_kv_heads: int,
    head_dim: int,
) -> KVCacheBinding | None:
    key_caches: list[torch.Tensor] = []
    value_caches: list[torch.Tensor] = []
    keys: list[int] = []
    values: list[int] = []
    block_sizes: set[int] = set()
    num_blocks: set[int] = set()
    devices: set[torch.device] = set()
    for layer in model.layers:
        attn = layer.self_attn.attn
        if not _qualified_rocm_attention(attn):
            return None
        kv = attn.kv_cache
        layer_binding = _gather_one_layer_binding(kv, num_kv_heads, head_dim)
        if layer_binding is None:
            return None
        (
            key_cache,
            value_cache,
            key_ptr,
            value_ptr,
            block_size,
            layer_num_blocks,
        ) = layer_binding
        key_caches.append(key_cache)
        value_caches.append(value_cache)
        keys.append(key_ptr)
        values.append(value_ptr)
        block_sizes.add(block_size)
        num_blocks.add(layer_num_blocks)
        devices.add(key_cache.device)
    if len(block_sizes) != 1 or len(num_blocks) != 1 or len(devices) != 1:
        return None
    return KVCacheBinding(
        key_caches=tuple(key_caches),
        value_caches=tuple(value_caches),
        key_ptrs=tuple(keys),
        value_ptrs=tuple(values),
        block_size=block_sizes.pop(),
        num_blocks=num_blocks.pop(),
    )
