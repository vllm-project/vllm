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
    rdna_kv: bool


def cache_backend(attn) -> str | None:
    backend = getattr(attn, "attn_backend", None)
    if (
        backend is None
        or getattr(attn, "kv_sharing_target_layer_name", None) is not None
    ):
        return None
    name = backend.get_name()
    if name == "ROCM_RDNA_ATTN":
        return name
    impl = getattr(attn, "impl", None)
    if (
        name == "ROCM_ATTN"
        and impl is not None
        and not getattr(impl, "_use_interleaved_v_cache", False)
    ):
        return name
    return None


def _gather_one_layer_binding(
    kv: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
    rdna_kv: bool,
) -> tuple[torch.Tensor, torch.Tensor, int, int, int, int] | None:
    if (
        not isinstance(kv, torch.Tensor)
        or kv.dtype != torch.bfloat16
        or kv.dim() != 4
        or not kv.numel()
        or kv.data_ptr() % 16
    ):
        return None
    if rdna_kv:
        page = 16
        width = 2 * head_dim
        if kv.shape[1:] != (num_kv_heads, page, width) or kv.stride() != (
            num_kv_heads * page * width,
            page * width,
            width,
            1,
        ):
            return None
        key_cache = kv[..., :head_dim]
        value_cache = kv[..., head_dim:]
        return (
            key_cache,
            value_cache,
            key_cache.data_ptr(),
            value_cache.data_ptr(),
            page,
            kv.shape[0],
        )

    width = num_kv_heads * head_dim
    block_size = kv.shape[2]
    stride = block_size * width
    if (
        kv.shape[1] != 2
        or kv.shape[3] != width
        or block_size < 16
        or block_size & (block_size - 1)
        or kv.stride() != (stride, kv.shape[0] * stride, width, 1)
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
    expected_device: torch.device | None = None,
) -> KVCacheBinding | None:
    key_caches: list[torch.Tensor] = []
    value_caches: list[torch.Tensor] = []
    keys: list[int] = []
    values: list[int] = []
    block_sizes: set[int] = set()
    num_blocks: set[int] = set()
    devices: set[torch.device] = set()
    backends: set[str] = set()
    for layer in model.layers:
        attn = layer.self_attn.attn
        backend = cache_backend(attn)
        if backend is None:
            return None
        backends.add(backend)
        kv = attn.kv_cache
        layer_binding = _gather_one_layer_binding(
            kv, num_kv_heads, head_dim, backend == "ROCM_RDNA_ATTN"
        )
        if layer_binding is None or (
            expected_device is not None and kv.device != expected_device
        ):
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
    if any(len(values) != 1 for values in (block_sizes, num_blocks, devices, backends)):
        return None
    return KVCacheBinding(
        key_caches=tuple(key_caches),
        value_caches=tuple(value_caches),
        key_ptrs=tuple(keys),
        value_ptrs=tuple(values),
        block_size=block_sizes.pop(),
        num_blocks=num_blocks.pop(),
        rdna_kv=backends.pop() == "ROCM_RDNA_ATTN",
    )
