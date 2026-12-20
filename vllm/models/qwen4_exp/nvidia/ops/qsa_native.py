# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Helpers for the FlashInfer native QSA backend."""

import functools

import torch

from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer_qsa_native
from vllm.utils.mem_utils import get_max_shared_memory_bytes

_NATIVE_QSA_BLOCK_DIM = 256
_NATIVE_QSA_MAX_GROUP_SIZE = 16
_NATIVE_QSA_INDEXER_HEAD_DIM = 128
_NATIVE_QSA_INDEXER_MAX_HEADS = 8
_LOW_PRECISION_DTYPES = (torch.float16, torch.bfloat16)
_FP8_DTYPES = (torch.float8_e4m3fn, torch.uint8)
# FlashInfer's native QSA kernels support compute capabilities 7.5 through 9.x.
# Capabilities from 10.x onward keep FlashInfer's dedicated QSA backends.
_NATIVE_QSA_MIN_CAPABILITY = (7, 5)
_NATIVE_QSA_MAX_MAJOR = 9
# FlashInfer's default QSA backend serves BF16 Q/gate/out on major 8 and 9;
# those calls keep vLLM's existing route, while other eligible calls use native.
_DEFAULT_QSA_MAJOR_VERSIONS = (8, 9)
_SMALL_SHARED_MEMORY_BYTES = 64 * 1024


def _native_qsa_capability() -> tuple[int, int] | None:
    if not has_flashinfer_qsa_native() or not current_platform.is_cuda():
        return None
    try:
        capability = current_platform.get_device_capability()
    except (RuntimeError, AssertionError):
        return None
    if capability is None:
        return None
    capability = (int(capability[0]), int(capability[1]))
    if not (
        capability >= _NATIVE_QSA_MIN_CAPABILITY
        and capability[0] <= _NATIVE_QSA_MAX_MAJOR
    ):
        return None
    return capability


@functools.cache
def _has_small_shared_memory(device_index: int) -> bool:
    return get_max_shared_memory_bytes(device_index) <= _SMALL_SHARED_MEMORY_BYTES


@functools.cache
def _flashinfer_qsa_pth_signature() -> bool:
    """Whether FlashInfer's public QSA entry accepts per-token-head scales."""
    try:
        import inspect

        from flashinfer import qsa_sparse_paged_attention
    except Exception:
        return False
    try:
        params = inspect.signature(qsa_sparse_paged_attention).parameters
    except (TypeError, ValueError):
        return False
    return "k_sf" in params and "v_sf" in params


def has_small_shared_memory() -> bool:
    """Whether the current CUDA device has the 64 KiB baseline shared memory."""
    if not current_platform.is_cuda():
        return False
    return _has_small_shared_memory(torch.accelerator.current_device_index())


def native_qsa_attention_routed(
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    out_dtype: torch.dtype,
    *,
    group_size: int,
    head_dim: int,
    per_token_head: bool = False,
) -> bool:
    """Whether vLLM should route this attention call to FlashInfer native QSA."""
    if head_dim != _NATIVE_QSA_BLOCK_DIM or not (
        1 <= group_size <= _NATIVE_QSA_MAX_GROUP_SIZE
    ):
        return False
    if out_dtype not in _LOW_PRECISION_DTYPES:
        return False
    if per_token_head:
        # Inline per-token-head FP8 caches are served only by the native path
        # and keep FP16/BF16 Q; the default major 8/9 BF16 preference does not
        # apply.
        if kv_dtype != torch.float8_e4m3fn or not (
            q_dtype == out_dtype and q_dtype in _LOW_PRECISION_DTYPES
        ):
            return False
        capability = _native_qsa_capability()
        if capability is None:
            return False
        if capability[0] < 8 and q_dtype == torch.bfloat16:
            return False
        return _flashinfer_qsa_pth_signature()
    if q_dtype == torch.float8_e4m3fn:
        if kv_dtype not in _FP8_DTYPES:
            return False
    elif q_dtype in _LOW_PRECISION_DTYPES and q_dtype == out_dtype:
        # FP16/BF16 Q runs over an FP8 cache on hardware without FP8 MMA.
        if kv_dtype not in _FP8_DTYPES and kv_dtype != q_dtype:
            return False
    else:
        return False
    capability = _native_qsa_capability()
    if capability is None:
        return False
    if capability[0] < 8 and torch.bfloat16 in (q_dtype, kv_dtype, out_dtype):
        return False
    return not (
        capability[0] in _DEFAULT_QSA_MAJOR_VERSIONS and q_dtype == torch.bfloat16
    )


def native_qsa_indexer_routed(
    cache_dtype: torch.dtype,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    cache_head_dim: int,
) -> bool:
    """Whether vLLM should route this indexer call to FlashInfer native QSA."""
    if head_dim != _NATIVE_QSA_INDEXER_HEAD_DIM or cache_head_dim != head_dim:
        return False
    if num_kv_heads != 1 or not 1 <= num_heads <= _NATIVE_QSA_INDEXER_MAX_HEADS:
        return False
    if cache_dtype not in _LOW_PRECISION_DTYPES:
        return False
    capability = _native_qsa_capability()
    if capability is None:
        return False
    return cache_dtype != torch.bfloat16 or capability[0] >= 8


def warmup_native_qsa() -> None:
    """Compile and load the native QSA module before device capture."""
    if _native_qsa_capability() is None:
        return
    import flashinfer

    flashinfer.warmup_qsa_native()


__all__ = [
    "has_small_shared_memory",
    "native_qsa_attention_routed",
    "native_qsa_indexer_routed",
    "warmup_native_qsa",
]
