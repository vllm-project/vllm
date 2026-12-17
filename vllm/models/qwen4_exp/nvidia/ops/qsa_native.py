# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Helpers for the FlashInfer native QSA backend."""

import torch

from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer_qsa_native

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


def _device_capability(device_index: int | None = None) -> tuple[int, int] | None:
    if not current_platform.is_cuda():
        return None
    try:
        capability = (
            current_platform.get_device_capability()
            if device_index is None
            else current_platform.get_device_capability(device_id=device_index)
        )
    except (RuntimeError, AssertionError):
        return None
    return None if capability is None else (int(capability[0]), int(capability[1]))


def _native_qsa_capability(
    device_index: int | None = None,
) -> tuple[int, int] | None:
    capability = _device_capability(device_index)
    if capability is None or not (
        capability >= _NATIVE_QSA_MIN_CAPABILITY
        and capability[0] <= _NATIVE_QSA_MAX_MAJOR
    ):
        return None
    return capability if has_flashinfer_qsa_native() else None


def has_small_shared_memory(device_index: int | None = None) -> bool:
    """Whether the device has only the 64 KiB baseline shared memory per block."""
    if not current_platform.is_cuda():
        return False
    try:
        device = (
            torch.accelerator.current_device_index()
            if device_index is None
            else device_index
        )
        props = torch.cuda.get_device_properties(device)
    except (RuntimeError, AssertionError):
        return False
    smem = getattr(props, "shared_memory_per_block_optin", None)
    if smem is None:
        smem = getattr(props, "shared_memory_per_block", None)
    return smem is not None and int(smem) <= _SMALL_SHARED_MEMORY_BYTES


def native_qsa_attention_routed(
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    out_dtype: torch.dtype,
    gate_dtype: torch.dtype,
    *,
    group_size: int,
    head_dim: int,
    device_index: int | None = None,
) -> bool:
    """Whether vLLM should route this attention call to FlashInfer native QSA."""
    if head_dim != _NATIVE_QSA_BLOCK_DIM or not (
        1 <= group_size <= _NATIVE_QSA_MAX_GROUP_SIZE
    ):
        return False
    if out_dtype not in _LOW_PRECISION_DTYPES or gate_dtype != out_dtype:
        return False
    if q_dtype == torch.float8_e4m3fn:
        if kv_dtype not in _FP8_DTYPES:
            return False
    elif q_dtype not in _LOW_PRECISION_DTYPES or not (kv_dtype == q_dtype == out_dtype):
        return False
    capability = _native_qsa_capability(device_index)
    if capability is None:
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
    cache_head_dim: int | None = None,
    device_index: int | None = None,
) -> bool:
    """Whether vLLM should route this indexer call to FlashInfer native QSA."""
    if head_dim != _NATIVE_QSA_INDEXER_HEAD_DIM or (
        cache_head_dim is not None and cache_head_dim != head_dim
    ):
        return False
    if num_kv_heads != 1 or not 1 <= num_heads <= _NATIVE_QSA_INDEXER_MAX_HEADS:
        return False
    if cache_dtype not in _LOW_PRECISION_DTYPES:
        return False
    return _native_qsa_capability(device_index) is not None


def warmup_native_qsa(device_index: int | None = None) -> None:
    """Compile and load the native QSA module before device capture."""
    if _native_qsa_capability(device_index) is None:
        return
    import flashinfer

    if device_index is None:
        flashinfer.warmup_qsa_native()
    else:
        with torch.accelerator.device_index(device_index):
            flashinfer.warmup_qsa_native()


__all__ = [
    "has_small_shared_memory",
    "native_qsa_attention_routed",
    "native_qsa_indexer_routed",
    "warmup_native_qsa",
]
