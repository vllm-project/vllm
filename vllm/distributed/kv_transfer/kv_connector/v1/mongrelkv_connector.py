# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM V1 KVConnector for Mindfall Approach 2 MongrelKV binary memory pages.

Supports BOTH injection (load) and extraction (capture) across three canonical
wire formats:
1. Sparse global-only (or arbitrary-scope) ``MKKV`` v1 / v2 pages with mixed
   per-layer BF16 / INT8-G32 / INT4-G32 quantization, RoPE position rebasing,
   and strict SWA-layer non-interference.
2. Qwen4 ``MHSP`` v1 / v2 hybrid state pages: QSA attention KV (F16 / Q8_0),
   QSA indexer raw circular ring + compressed pooled keys, GDN conv +
   disk-quantized recurrent state restored once to FP32, PLE short-conv state,
   and verified ``tok_hist`` prefix binding.
3. Cascade 3 ``CHSP`` v1 / v2 hybrid state pages: Mamba-2 conv + disk-quantized
   SSM state restored once to FP32, and pure-NoPE / RoPE attention KV.

Security invariants (all fail-closed):
- Disk loading is disabled unless ``allowed_page_dirs`` is explicitly
  configured; every file and sidecar is opened from a single descriptor-pinned
  parent ``dirfd`` with ``O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`` + ``S_ISREG``.
- Disk capture is disabled unless ``allowed_capture_dirs`` is explicitly
  configured; writes use confined ``O_NOFOLLOW`` temp-file + atomic replace.
- Inline base64 pages are disabled unless ``allow_inline_pages=True`` is
  explicitly configured, and are bounded by ``max_inline_bytes``.
- Every page is validated for magic, version, bounds, CRC32/SHA-256, closed
  25-field manifest schema & canonical HMAC-SHA256, ``system_prompt_sha256``,
  nested ``base_fingerprint``, model/tokenizer/adapter/prefix fingerprints,
  ``enable_thinking == 0``, finite values, and exact model geometry BEFORE any
  KV cache mutation, with atomic rollback on Phase-2 errors.
- Requests using MongrelKV receive a cryptographically isolated ``cache_salt``
  matching ``spec/SECURITY.md §5`` so injected pages never collide with
  standard text-prefix cache blocks or cross-tenant entries.
- Zero overhead when disabled: standard requests without ``mongrel_kv_*``
  parameters bypass page decoding completely.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import errno
import hashlib
import hmac
import json
import os
import secrets
import stat
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, TypeVar

import numpy as np
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_kernels import (
    StagingSlabPool,
    dequant_hybrid_f16_kv_batched,
    dequant_hybrid_int8_g32_recurrent_batched,
    dequant_hybrid_q8_0_kv_batched,
    dequant_mkkv_bf16_kv_batched,
    dequant_mkkv_int4_g32_kv_batched,
    dequant_mkkv_int8_g32_kv_batched,
    flush_validation_checks,
    scatter_kv_layers_batched,
    warmup_mongrelkv_kernels,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_page import (
    _INT4_BYTE_LUT_F32,
    BASE_FINGERPRINT_FILENAME,
    BOLT_GLOBAL_HEAD_DIM,
    BOLT_GLOBAL_ROPE_BASE,
    BOLT_GLOBAL_ROPE_DIM,
    CHSP_MAGIC,
    DEFAULT_CACHE_BYTES,
    DEFAULT_CACHE_ENTRIES,
    HARD_MAX_MONGREL_KV_BLOB_BYTES,
    HARD_MAX_MONGREL_KV_DECODED_BYTES,
    HYBRID_ENVELOPE_BYTES,
    LONG_CONTEXT_MAX_MONGREL_KV_BLOB_BYTES,
    LONG_CONTEXT_MAX_MONGREL_KV_DECODED_BYTES,
    MAX_HANDLE_LEN,
    MAX_MONGREL_KV_BLOB_BYTES,
    MAX_MONGREL_KV_DECODED_BYTES,
    MAX_MONGREL_KV_LAYERS,
    MAX_TENANT_LEN,
    MHSP_INDEXER_RING_ENTRIES,
    MHSP_LAYER_TYPE_GDN,
    MHSP_LAYER_TYPE_MTP,
    MHSP_LAYER_TYPE_QSA,
    MHSP_MAGIC,
    MHSP_PRESENCE_CONV,
    MHSP_PRESENCE_GDN,
    MHSP_PRESENCE_INDEXER,
    MHSP_PRESENCE_KV,
    MONGREL_KV_MAGIC,
    MONGRELKV_SALT_PREFIX,
    SCOPE_GENERIC_GLOBAL,
    SCOPE_LAYERS_MAP,
    SCOPE_TO_WIRE_ID,
    VLLM_MTP_SIDECAR_SUFFIX,
    CascadeAttnLayer,
    CascadeHeader,
    CascadeMambaLayer,
    CascadeStatePage,
    FileStatIdentity,
    HybridEnvelope,
    HybridKvType,
    HybridRecurrentQuant,
    KvQuantKind,
    MkkvLayerBlob,
    MkkvPage,
    MongrelKVCodecError,
    MongrelKVError,
    MongrelKVPageStore,
    MongrelKVSecurityError,
    PageSecurityPolicy,
    ParsedMongrelPage,
    Qwen4GdnState,
    Qwen4Header,
    Qwen4IndexerState,
    Qwen4LayerRow,
    Qwen4LayerState,
    Qwen4StatePage,
    VllmMtpSidecar,
    _compute_manifest_digest,
    _f16_scale_bytes_to_f32,
    _normalize_hex_digest,
    _validate_canonical_mkkv_int8_g32,
    _validate_hybrid_kv_bytes_finite,
    compute_combined_page_checksum,
    compute_crc32,
    compute_prefix_cache_isolation_salt,
    compute_sha256_hex,
    compute_system_prompt_sha256,
    decode_any_page,
    decode_any_page_metadata,
    decode_vllm_mtp_sidecar,
    dequantize_mkkv_tensor,
    encode_hybrid_kv_tensor,
    encode_mkkv_v1,
    encode_mkkv_v2,
    encode_vllm_mtp_sidecar,
    escape_standard_cache_salt,
    expected_mkkv_layer_lengths,
    format_crc32_hex,
    normalize_fingerprint_32,
    parse_crc32,
    read_base_fingerprint_file,
    read_confined_optional_sidecar_blob,
    read_confined_page_blob,
    read_confined_page_bundle,
    read_hmac_key_file,
    rebase_rope_keys_f32,
    sign_manifest_hmac,
    stat_confined_optional_sidecar_path,
    stat_confined_page_bundle,
    stat_confined_page_path,
    validate_safe_identifier,
    verify_page_security,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_page import (
    STANDARD_SALT_ESCAPE_PREFIX as STANDARD_SALT_ESCAPE_PREFIX,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.kv_cache_utils import BlockHash, resolve_kv_cache_block_sizes
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    DFlashSlidingWindowManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheSpec,
    KVQuantMode,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig, VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheViews
    from vllm.v1.request import Request

logger = init_logger(__name__)

_MONGREL_LOAD_PARAM_KEYS: frozenset[str] = frozenset(
    {
        "mongrel_kv_page",
        "mongrel_kv_pages",
        "mongrel_kv_handle",
        "mongrel_kv_b64",
    }
)
_MONGREL_CAPTURE_PARAM_KEY: str = "mongrel_kv_capture"
_MAX_WORKER_CAPTURE_HISTORY: int = 1024

# Thinking / reasoning parameters that MUST fail closed under MongrelKV.
_FORBIDDEN_THINKING_KEYS: tuple[str, ...] = (
    "enable_thinking",
    "thinking",
    "reasoning",
    "reasoning_effort",
    "effort",
    "thinking_budget",
    "max_thinking_tokens",
)

_FLOATING_CACHE_DTYPES: frozenset[torch.dtype] = frozenset(
    {torch.float32, torch.float16, torch.bfloat16}
)
_SUPPORTED_SPECULATIVE_METHODS: frozenset[str] = frozenset(
    {"mtp", "qwen4_exp_mtp", "dflash"}
)
_FORBIDDEN_DRAFT_ARCHITECTURES: frozenset[str] = frozenset(
    {
        "Gemma4MTPModel",
        "DFlash2RicursiveDraftModel",
    }
)
_FORBIDDEN_DRAFT_MODEL_TYPES: frozenset[str] = frozenset({"gemma4_mtp"})
_SUPPORTED_DRAFT_KV_CACHE_DTYPES: frozenset[str] = frozenset(
    {
        "auto",
        "float",
        "float32",
        "fp32",
        "half",
        "float16",
        "fp16",
        "bfloat16",
        "bf16",
    }
)
_INDEXER_COMPRESSED_DTYPES: frozenset[torch.dtype] = frozenset(
    {
        torch.float32,
        torch.float16,
        torch.bfloat16,
        *((torch.float8_e4m3fn,) if hasattr(torch, "float8_e4m3fn") else ()),
        *((torch.float8_e4m3fnuz,) if hasattr(torch, "float8_e4m3fnuz") else ()),
    }
)

_QSA_RAW_BF16_PER_INT64: int = 4
_QSA_RAW_MROPE_AXES: int = 3
_QSA_RAW_MROPE_TAIL_SLOTS: int = _QSA_RAW_BF16_PER_INT64 * _QSA_RAW_MROPE_AXES  # 12
_CPU_DEQUANT_CHUNK_TOKENS: int = 256
# Conservative FP16 scale thresholds below which |q * scale| < 65504 (max FP16):
# INT8/Q8_0 (|q| <= 128): 128 * 511 < 65504; INT4 (|q| <= 8): 8 * 8187 < 65504.
_FP16_SAFE_SCALE_INT8: float = 511.0
_FP16_SAFE_SCALE_INT4: float = 8187.0


def _compute_policy_digest(
    policy: PageSecurityPolicy,
    *,
    require_manifest: bool,
    strict_bolt_geometry: bool,
    allow_partial_global_scopes: bool,
    allowed_page_dirs: tuple[str, ...],
    max_page_bytes: int = MAX_MONGREL_KV_BLOB_BYTES,
    max_decoded_bytes: int = MAX_MONGREL_KV_DECODED_BYTES,
) -> str:
    """Compute a deterministic digest of the active connector security policy so
    workers can recognize scheduler-authenticated specs without exposing secrets."""
    h = hashlib.sha256()
    h.update(b"mongrelkv:policy_v1:")
    for item in (
        policy.expected_model_fingerprint,
        policy.expected_tokenizer_fingerprint,
        policy.expected_adapter_fingerprint,
        policy.expected_base_fingerprint,
        policy.expected_is_oscar_rv_folded,
        policy.expected_system_prompt_sha256,
        policy.expected_prefix_token_sha256,
        policy.expected_crc32,
        policy.expected_sha256,
        hashlib.sha256(policy.manifest_hmac_key).hexdigest()
        if policy.manifest_hmac_key is not None
        else None,
        policy.require_system_prompt_sha256,
        policy.require_base_fingerprint,
        policy.require_checksum,
        policy.require_complete_hybrid_contract,
        policy.expected_principal_scope,
        policy.min_policy_generation,
        policy.min_transaction_generation,
        policy.current_unix_ts,
        require_manifest,
        strict_bolt_geometry,
        allow_partial_global_scopes,
        allowed_page_dirs,
        max_page_bytes,
        max_decoded_bytes,
    ):
        h.update(repr(item).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def _safe_getattr(obj: Any, name: str, default: Any = None) -> Any:
    """Safely read an attribute from potentially heterogeneous HF configs
    (e.g., ``Gemma4TextConfig``, whose per-layer attributes raise
    ``AmbiguousGlobalPerLayerAttributeError`` on direct access)."""
    if obj is None:
        return default
    try:
        return getattr(obj, name, default)
    except Exception:
        return default


def _write_f32_chunk_to_cpu_slice(
    chunk_f32: np.ndarray,
    out_slice: torch.Tensor,
    target_dtype: torch.dtype,
    *,
    check_overflow: bool,
    what: str,
) -> None:
    """Write a contiguous FP32 NumPy chunk directly into a CPU tensor slice in
    ``bfloat16``, ``float16``, or ``float32`` (bit-exact IEEE-754 RNE, avoiding
    PyTorch CPU OpenMP overhead on strided slices)."""
    if target_dtype == torch.bfloat16:
        u32 = np.ascontiguousarray(chunk_f32, dtype=np.float32).view(np.uint32)
        bf16_u16 = (
            (u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1)))
            >> np.uint32(16)
        ).astype("<u2")
        if check_overflow and np.any(
            (bf16_u16 & np.uint16(0x7F80)) == np.uint16(0x7F80)
        ):
            raise MongrelKVCodecError(
                f"{what} cast to {target_dtype} produced non-finite value"
            )
        out_slice.view(torch.int16).numpy()[...] = bf16_u16.view("<i2")
        return
    if target_dtype == torch.float16:
        with np.errstate(over="ignore", under="ignore"):
            f16 = chunk_f32.astype("<f2")
        if check_overflow and np.any(
            (f16.view("<u2") & np.uint16(0x7C00)) == np.uint16(0x7C00)
        ):
            raise MongrelKVCodecError(
                f"{what} cast to {target_dtype} produced non-finite value"
            )
        out_slice.view(torch.int16).numpy()[...] = f16.view("<i2")
        return
    if target_dtype == torch.float32:
        if check_overflow and not np.all(np.isfinite(chunk_f32)):
            raise MongrelKVCodecError(
                f"{what} cast to {target_dtype} produced non-finite value"
            )
        out_slice.numpy()[...] = chunk_f32
        return
    chunk_t = torch.from_numpy(np.ascontiguousarray(chunk_f32)).to(dtype=target_dtype)
    if check_overflow and not bool(torch.all(torch.isfinite(chunk_t))):
        raise MongrelKVCodecError(
            f"{what} cast to {target_dtype} produced non-finite value"
        )
    out_slice.copy_(chunk_t)


def _dequant_mkkv_tensor_into(
    data: bytes | bytearray | memoryview,
    scales_f16: bytes | bytearray | memoryview,
    quant: KvQuantKind,
    shape: tuple[int, int, int],
    *,
    h0: int,
    h1: int,
    target_dtype: torch.dtype,
    target_device: torch.device,
    out_slice: torch.Tensor,
    what: str,
    token_start: int = 0,
    token_count: int | None = None,
) -> None:
    """Dequantize MKKV K or V directly into ``out_slice`` of shape
    ``(out_tokens, h1 - h0, head_dim)`` in ``target_dtype`` on ``target_device``
    without materializing full-layer FP32 buffers or ``np.concatenate`` copies."""
    n_tokens, page_heads, head_dim = shape
    exp_data, exp_scales = expected_mkkv_layer_lengths(
        quant, n_tokens, page_heads, head_dim
    )
    if len(data) != exp_data or len(scales_f16) != exp_scales:
        raise MongrelKVCodecError(
            f"{what} ({quant.value}) buffer length mismatch: "
            f"data={len(data)} (exp {exp_data}), "
            f"scales={len(scales_f16)} (exp {exp_scales})"
        )
    out_tokens = n_tokens - token_start if token_count is None else token_count
    if token_start < 0 or out_tokens <= 0 or token_start + out_tokens > n_tokens:
        raise MongrelKVCodecError(
            f"{what} token slice [{token_start}, {token_start + out_tokens}) "
            f"out of bounds for n_tokens={n_tokens}"
        )
    t_end = token_start + out_tokens
    local_heads = h1 - h0
    local_shape = (out_tokens, local_heads, head_dim)
    use_cuda = target_device.type == "cuda"

    if quant is KvQuantKind.BF16:
        u16_full = np.frombuffer(data, dtype="<u2")
        if np.any((u16_full & np.uint16(0x7F80)) == np.uint16(0x7F80)):
            raise MongrelKVCodecError(f"{what} contains non-finite BF16 value")
        u16_local = u16_full.reshape(shape)[token_start:t_end, h0:h1, :]
        if target_dtype == torch.float16 and np.any(
            (u16_local & np.uint16(0x7FFF)) >= np.uint16(0x4780)
        ):
            raise MongrelKVCodecError(
                f"{what} BF16 cast to {target_dtype} produced non-finite value"
            )
        i16_local = u16_local.view("<i2")
        if target_dtype == torch.bfloat16 and not out_slice.is_cuda:
            out_slice.view(torch.int16).numpy()[...] = i16_local
            return
        if use_cuda:
            pinned = torch.empty(local_shape, dtype=torch.bfloat16, pin_memory=True)
            pinned.view(torch.int16).numpy()[...] = i16_local
            dev_t = pinned.to(device=target_device, non_blocking=True)
            if target_dtype != torch.bfloat16:
                dev_t = dev_t.to(dtype=target_dtype)
            out_slice.copy_(dev_t)
            return
        # For CPU bfloat16/float16/float32 targets on BF16/F16 wire data, avoid
        # PyTorch CPU strided copy overhead as well.
        if target_dtype == torch.float32:
            out_slice.numpy()[...] = (
                u16_local.astype(np.uint32) << np.uint32(16)
            ).view(np.float32)
            return
        tmp_bf16 = torch.empty(local_shape, dtype=torch.bfloat16)
        tmp_bf16.view(torch.int16).numpy()[...] = i16_local
        out_slice.copy_(tmp_bf16.to(dtype=target_dtype))
        return

    n_groups_hd = head_dim // 32
    if quant is KvQuantKind.INT8_G32:
        q_full, scales_f32_full = _validate_canonical_mkkv_int8_g32(
            data, scales_f16, what
        )
        q_local = q_full.reshape(n_tokens, page_heads, n_groups_hd, 32)[
            token_start:t_end, h0:h1, :, :
        ]
        s_u16_local = np.frombuffer(scales_f16, dtype="<u2").reshape(
            n_tokens, page_heads, n_groups_hd
        )[token_start:t_end, h0:h1, :]
        s_f32_local = scales_f32_full.reshape(n_tokens, page_heads, n_groups_hd)[
            token_start:t_end, h0:h1, :
        ]
        need_fp16_check = (
            target_dtype == torch.float16
            and s_f32_local.size > 0
            and float(np.max(np.abs(s_f32_local))) > _FP16_SAFE_SCALE_INT8
        )
        if use_cuda:
            q_pin = torch.empty(
                (out_tokens, local_heads, n_groups_hd, 32),
                dtype=torch.int8,
                pin_memory=True,
            )
            q_pin.numpy()[...] = q_local
            s_pin = torch.empty(
                (out_tokens, local_heads, n_groups_hd),
                dtype=torch.float16,
                pin_memory=True,
            )
            s_pin.view(torch.int16).numpy()[...] = s_u16_local.view("<i2")
            q_dev = q_pin.to(device=target_device, non_blocking=True)
            s_dev = s_pin.to(device=target_device, non_blocking=True)
            res = (
                (q_dev.to(torch.float32) * s_dev.to(torch.float32).unsqueeze(-1))
                .reshape(local_shape)
                .to(dtype=target_dtype)
            )
            if need_fp16_check and not bool(torch.all(torch.isfinite(res))):
                raise MongrelKVCodecError(
                    f"{what} cast to {target_dtype} produced non-finite value"
                )
            out_slice.copy_(res)
            return
        for t0 in range(0, out_tokens, _CPU_DEQUANT_CHUNK_TOKENS):
            t1 = min(t0 + _CPU_DEQUANT_CHUNK_TOKENS, out_tokens)
            chunk = (
                q_local[t0:t1].astype(np.float32) * s_f32_local[t0:t1, :, :, None]
            ).reshape(t1 - t0, local_heads, head_dim)
            _write_f32_chunk_to_cpu_slice(
                chunk,
                out_slice[t0:t1],
                target_dtype,
                check_overflow=need_fp16_check,
                what=what,
            )
        return

    if quant is KvQuantKind.INT4_G32:
        s_u16_full, scales_f32_full = _f16_scale_bytes_to_f32(scales_f16, what=what)
        packed_local = np.frombuffer(data, dtype=np.uint8).reshape(
            n_tokens, page_heads, head_dim // 2
        )[token_start:t_end, h0:h1, :]
        s_u16_local = s_u16_full.reshape(n_tokens, page_heads, n_groups_hd)[
            token_start:t_end, h0:h1, :
        ]
        s_f32_local = scales_f32_full.reshape(n_tokens, page_heads, n_groups_hd)[
            token_start:t_end, h0:h1, :
        ]
        need_fp16_check = (
            target_dtype == torch.float16
            and s_f32_local.size > 0
            and float(np.max(np.abs(s_f32_local))) > _FP16_SAFE_SCALE_INT4
        )
        if use_cuda:
            p_pin = torch.empty(
                (out_tokens, local_heads, head_dim // 2),
                dtype=torch.int8,
                pin_memory=True,
            )
            p_pin.numpy()[...] = packed_local.view(np.int8)
            s_pin = torch.empty(
                (out_tokens, local_heads, n_groups_hd),
                dtype=torch.float16,
                pin_memory=True,
            )
            s_pin.view(torch.int16).numpy()[...] = s_u16_local.view("<i2")
            p_dev = p_pin.to(device=target_device, non_blocking=True)
            s_dev = s_pin.to(device=target_device, non_blocking=True)
            lo = (p_dev << 4) >> 4
            hi = p_dev >> 4
            q_f32 = (
                torch.stack((lo, hi), dim=-1)
                .reshape(out_tokens, local_heads, n_groups_hd, 32)
                .to(torch.float32)
            )
            res = (
                (q_f32 * s_dev.to(torch.float32).unsqueeze(-1))
                .reshape(local_shape)
                .to(dtype=target_dtype)
            )
            if need_fp16_check and not bool(torch.all(torch.isfinite(res))):
                raise MongrelKVCodecError(
                    f"{what} cast to {target_dtype} produced non-finite value"
                )
            out_slice.copy_(res)
            return
        for t0 in range(0, out_tokens, _CPU_DEQUANT_CHUNK_TOKENS):
            t1 = min(t0 + _CPU_DEQUANT_CHUNK_TOKENS, out_tokens)
            q_chunk = _INT4_BYTE_LUT_F32[packed_local[t0:t1]].reshape(
                t1 - t0, local_heads, n_groups_hd, 32
            )
            chunk = (q_chunk * s_f32_local[t0:t1, :, :, None]).reshape(
                t1 - t0, local_heads, head_dim
            )
            _write_f32_chunk_to_cpu_slice(
                chunk,
                out_slice[t0:t1],
                target_dtype,
                check_overflow=need_fp16_check,
                what=what,
            )
        return

    raise MongrelKVCodecError(f"Unsupported MKKV quant: {quant}")


def _dequant_hybrid_kv_into(
    raw: bytes | bytearray | memoryview,
    kv_type: HybridKvType,
    shape: tuple[int, int, int],
    *,
    h0: int,
    h1: int,
    target_dtype: torch.dtype,
    target_device: torch.device,
    out_slice: torch.Tensor,
    what: str,
) -> None:
    """Dequantize MHSP/CHSP F16 or Q8_0 K or V directly into ``out_slice`` of
    shape ``(n_pos, h1 - h0, head_dim)`` without full-layer FP32 expansion."""
    n_pos, page_heads, head_dim = shape
    head_bytes = kv_type.head_bytes(head_dim, family=what)
    exp_bytes = n_pos * page_heads * head_bytes
    if len(raw) != exp_bytes:
        raise MongrelKVCodecError(
            f"{what} byte length {len(raw)} != expected {exp_bytes}"
        )
    local_heads = h1 - h0
    local_shape = (n_pos, local_heads, head_dim)
    use_cuda = target_device.type == "cuda"

    if kv_type is HybridKvType.F16:
        u16_full = np.frombuffer(raw, dtype="<u2")
        if np.any((u16_full & np.uint16(0x7C00)) == np.uint16(0x7C00)):
            raise MongrelKVCodecError(f"{what} contains non-finite FP16 value")
        i16_local = u16_full.reshape(shape)[:, h0:h1, :].view("<i2")
        if target_dtype == torch.float16 and not out_slice.is_cuda:
            out_slice.view(torch.int16).numpy()[...] = i16_local
            return
        if use_cuda:
            pinned = torch.empty(local_shape, dtype=torch.float16, pin_memory=True)
            pinned.view(torch.int16).numpy()[...] = i16_local
            dev_t = pinned.to(device=target_device, non_blocking=True)
            if target_dtype != torch.float16:
                dev_t = dev_t.to(dtype=target_dtype)
            out_slice.copy_(dev_t)
            return
        if target_dtype == torch.float32:
            out_slice.numpy()[...] = (
                u16_full.reshape(shape)[:, h0:h1, :].view("<f2").astype(np.float32)
            )
            return
        if target_dtype == torch.bfloat16:
            f32_local = (
                u16_full.reshape(shape)[:, h0:h1, :].view("<f2").astype(np.float32)
            )
            _write_f32_chunk_to_cpu_slice(
                f32_local,
                out_slice,
                torch.bfloat16,
                check_overflow=False,
                what=what,
            )
            return
        tmp_f16 = torch.empty(local_shape, dtype=torch.float16)
        tmp_f16.view(torch.int16).numpy()[...] = i16_local
        out_slice.copy_(tmp_f16.to(dtype=target_dtype))
        return

    if kv_type is not HybridKvType.Q8_0:
        raise MongrelKVCodecError(f"Unsupported hybrid kv_type {kv_type!r}")

    n_groups_hd = head_dim // 32
    blocks_full = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    if np.any((blocks_full[:, 1] & np.uint8(0x7C)) == np.uint8(0x7C)):
        raise MongrelKVCodecError(f"{what} Q8_0 contains non-finite FP16 scale")
    blocks_local = blocks_full.reshape(n_pos, page_heads, n_groups_hd, 34)[
        :, h0:h1, :, :
    ]
    s_f16_local = (
        np.ascontiguousarray(blocks_local[..., :2])
        .view("<f2")
        .reshape(n_pos, local_heads, n_groups_hd)
    )
    need_fp16_check = (
        target_dtype == torch.float16
        and s_f16_local.size > 0
        and float(np.max(np.abs(s_f16_local.astype(np.float32))))
        > _FP16_SAFE_SCALE_INT8
    )
    if use_cuda:
        q_pin = torch.empty(
            (n_pos, local_heads, n_groups_hd, 32), dtype=torch.int8, pin_memory=True
        )
        q_pin.numpy()[...] = blocks_local[..., 2:].view(np.int8)
        s_pin = torch.empty(
            (n_pos, local_heads, n_groups_hd), dtype=torch.float16, pin_memory=True
        )
        s_pin.view(torch.int16).numpy()[...] = s_f16_local.view("<i2")
        q_dev = q_pin.to(device=target_device, non_blocking=True)
        s_dev = s_pin.to(device=target_device, non_blocking=True)
        res = (
            (q_dev.to(torch.float32) * s_dev.to(torch.float32).unsqueeze(-1))
            .reshape(local_shape)
            .to(dtype=target_dtype)
        )
        if need_fp16_check and not bool(torch.all(torch.isfinite(res))):
            raise MongrelKVCodecError(
                f"{what} Q8_0 cast to {target_dtype} produced non-finite value"
            )
        out_slice.copy_(res)
        return
    q_local = blocks_local[..., 2:].view(np.int8)
    for t0 in range(0, n_pos, _CPU_DEQUANT_CHUNK_TOKENS):
        t1 = min(t0 + _CPU_DEQUANT_CHUNK_TOKENS, n_pos)
        s_chunk = s_f16_local[t0:t1].astype(np.float32)
        chunk = (q_local[t0:t1].astype(np.float32) * s_chunk[..., None]).reshape(
            t1 - t0, local_heads, head_dim
        )
        _write_f32_chunk_to_cpu_slice(
            chunk,
            out_slice[t0:t1],
            target_dtype,
            check_overflow=need_fp16_check,
            what=f"{what} Q8_0",
        )


def _round_up(x: int, align: int) -> int:
    return ((x + align - 1) // align) * align


def _get_tp_rank_and_size() -> tuple[int, int]:
    """Safely return ``(tp_rank, tp_world_size)``, defaulting to ``(0, 1)``
    when distributed parallel state is not initialized (e.g. CPU unit tests)."""
    try:
        from vllm.distributed import parallel_state

        if parallel_state.model_parallel_is_initialized():
            return (
                parallel_state.get_tensor_model_parallel_rank(),
                parallel_state.get_tensor_model_parallel_world_size(),
            )
    except Exception:
        pass
    return 0, 1


def _tp_all_gather_numpy(local_arr: np.ndarray, *, tp_size: int) -> list[np.ndarray]:
    """Gather contiguous numpy arrays across all TP ranks in rank order.

    Synchronizes rank-local tensor staging errors across TP ranks before
    entering ``tp_group.all_gather`` so a device/staging failure on one rank
    cannot strand peers in the collective.
    """
    if tp_size <= 1:
        return [local_arr]
    try:
        from vllm.distributed import parallel_state

        if not parallel_state.model_parallel_is_initialized():
            raise MongrelKVCodecError(
                f"TP={tp_size} extraction requires initialized TP process group"
            )
        tp_group = parallel_state.get_tp_group()
        stage_err: Exception | None = None
        local_t: torch.Tensor | None = None
        try:
            local_t = torch.from_numpy(np.ascontiguousarray(local_arr))
            tp_dev = getattr(tp_group, "device", None)
            if tp_dev is not None and local_t.device != tp_dev:
                local_t = local_t.to(device=tp_dev)
            local_t = local_t.unsqueeze(0)
        except Exception as exc:
            stage_err = exc
        _tp_sync_local_error(
            stage_err,
            tp_size=tp_size,
            context="TP all_gather staging",
        )
        assert local_t is not None
        gathered = tp_group.all_gather(local_t, dim=0)
        copy_err: Exception | None = None
        shards: list[np.ndarray] | None = None
        try:
            gathered_cpu = gathered.detach().cpu().numpy()
            shards = [np.ascontiguousarray(gathered_cpu[r]) for r in range(tp_size)]
        except Exception as exc:
            copy_err = exc
        _tp_sync_local_error(
            copy_err,
            tp_size=tp_size,
            context="TP all_gather host copy",
        )
        assert shards is not None
        return shards
    except MongrelKVError:
        raise
    except Exception as exc:
        raise MongrelKVCodecError(
            f"TP={tp_size} all_gather failed during MongrelKV extraction: {exc}"
        ) from exc


def _tp_any_bool(flag: bool, *, tp_size: int) -> bool:
    """Return True iff ANY TP rank has ``flag=True``, using the TP CPU process
    group (never passing CPU tensors to a CUDA/NCCL communicator)."""
    if tp_size <= 1:
        return bool(flag)
    try:
        from vllm.distributed import parallel_state

        if not parallel_state.model_parallel_is_initialized():
            raise MongrelKVCodecError(
                f"TP={tp_size} failure agreement requires initialized TP process group"
            )
        tp_group = parallel_state.get_tp_group()
        cpu_group = getattr(tp_group, "cpu_group", None)
        if cpu_group is not None:
            gathered_flags: list[bool | None] = [None] * tp_size
            torch.distributed.all_gather_object(
                gathered_flags, bool(flag), group=cpu_group
            )
            return any(bool(v) for v in gathered_flags)
        tp_dev = getattr(tp_group, "device", torch.device("cpu"))
        local_t = torch.tensor([int(bool(flag))], dtype=torch.int32, device=tp_dev)
        gathered = tp_group.all_gather(local_t, dim=0)
        return bool(gathered.any().item())
    except MongrelKVError:
        raise
    except Exception as exc:
        raise MongrelKVCodecError(
            f"TP={tp_size} failure agreement failed during MongrelKV capture: {exc}"
        ) from exc


def _tp_sync_local_error(
    local_err: Exception | None,
    *,
    tp_size: int,
    context: str,
) -> None:
    """Synchronize rank-local extraction/validation errors across all TP ranks
    before entering a dependent TP collective so no rank deadlocks waiting in
    ``all_gather`` when a peer raised locally."""
    if tp_size <= 1:
        if local_err is not None:
            raise local_err
        return
    try:
        from vllm.distributed import parallel_state

        if not parallel_state.model_parallel_is_initialized():
            if local_err is not None:
                raise local_err
            raise MongrelKVCodecError(
                f"TP={tp_size} error sync requires initialized TP process group "
                f"({context})"
            )
        tp_group = parallel_state.get_tp_group()
        cpu_group = getattr(tp_group, "cpu_group", None)
        if cpu_group is not None:
            gathered: list[str | None] = [None] * tp_size
            torch.distributed.all_gather_object(
                gathered,
                str(local_err) if local_err is not None else None,
                group=cpu_group,
            )
            if local_err is not None:
                raise local_err
            peer_errs = [msg for msg in gathered if msg is not None]
            if peer_errs:
                raise MongrelKVCodecError(
                    f"TP={tp_size} capture aborted ({context}): peer rank failed: "
                    f"{peer_errs[0]}"
                )
            return
        any_err = _tp_any_bool(local_err is not None, tp_size=tp_size)
        if local_err is not None:
            raise local_err
        if any_err:
            raise MongrelKVCodecError(
                f"TP={tp_size} capture aborted ({context}): peer rank failed"
            )
    except MongrelKVError:
        raise
    except Exception as exc:
        if local_err is not None:
            raise local_err from exc
        raise MongrelKVCodecError(
            f"TP={tp_size} error sync failed ({context}): {exc}"
        ) from exc


def _try_extract_layer_index(layer_name: str) -> int | None:
    try:
        return extract_layer_index(layer_name)
    except Exception:
        return None


def _reject_thinking_params(params: Mapping[str, Any]) -> None:
    """Fail closed if any thinking / reasoning parameter is enabled or present."""
    for key in _FORBIDDEN_THINKING_KEYS:
        if key not in params:
            continue
        val = params[key]
        if key == "enable_thinking":
            if val is not None and (not isinstance(val, bool) or val is not False):
                raise MongrelKVSecurityError(
                    f"MongrelKV rejects enable_thinking={val!r} (must be False/absent)"
                )
        elif key in ("thinking", "reasoning"):
            if val is not None and val is not False:
                raise MongrelKVSecurityError(
                    f"MongrelKV rejects {key}={val!r} (thinking/reasoning disabled)"
                )
        elif val is not None:
            raise MongrelKVSecurityError(
                f"MongrelKV rejects {key}={val!r} (thinking/reasoning disabled)"
            )
    if "chat_template_kwargs" in params and params["chat_template_kwargs"] is not None:
        ctk = params["chat_template_kwargs"]
        if not isinstance(ctk, Mapping):
            raise MongrelKVSecurityError(
                "MongrelKV rejects non-mapping chat_template_kwargs"
            )
        _reject_thinking_params(ctk)


def _is_quantized_attn_spec(spec: AttentionSpec) -> bool:
    kv_quant_mode = getattr(spec, "kv_quant_mode", None)
    return kv_quant_mode is not None and kv_quant_mode != KVQuantMode.NONE


def _check_supported_attn_cache_dtype(
    binding: _LayerBinding, kv_cache: torch.Tensor
) -> None:
    spec = binding.spec
    assert isinstance(spec, AttentionSpec)
    if _is_quantized_attn_spec(spec):
        raise MongrelKVCodecError(
            f"Layer {binding.layer_name} uses packed "
            f"kv_quant_mode={getattr(spec, 'kv_quant_mode', None)!r}, "
            "which is unsupported for direct MongrelKV float hydration/extraction"
        )
    if kv_cache.dtype not in _FLOATING_CACHE_DTYPES:
        raise MongrelKVCodecError(
            f"Layer {binding.layer_name} has unsupported non-floating KV cache dtype "
            f"{kv_cache.dtype} (expected float32/float16/bfloat16)"
        )


def _check_supported_mamba_state_dtypes(
    binding: _LayerBinding,
    states: Sequence[torch.Tensor],
    *,
    expect_ssm: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, ...]]:
    """Validate MambaSpec split states and return ``(conv, ssm, replay_states)``.

    Supported layouts:
    - PLE SHORT_CONV: ``(conv,)``
    - Mamba-2 / GDN standard: ``(conv, ssm)``
    - Mamba-2 / GDN ReplaySSM: ``(conv, ssm, ring0, ring1, ring2, trackers)``

    Quantized 8-bit Mamba-2 SSM caches with per-row scale pages (3 or 7 states,
    or non-floating SSM dtype) fail closed cleanly.
    """
    n = len(states)
    if not expect_ssm:
        if n != 1:
            raise MongrelKVCodecError(
                f"PLE layer {binding.layer_name} expected 1 conv state, got {n}"
            )
        conv_view = states[0]
        if conv_view.dtype not in _FLOATING_CACHE_DTYPES:
            raise MongrelKVCodecError(
                f"PLE layer {binding.layer_name} has unsupported conv dtype "
                f"{conv_view.dtype}"
            )
        return conv_view, None, ()

    if n == 2:
        conv_view, ssm_view = states[0], states[1]
        replay_states: tuple[torch.Tensor, ...] = ()
    elif n == 6:
        conv_view, ssm_view = states[0], states[1]
        replay_states = tuple(states[2:6])
        if tuple(replay_states[-1].shape[1:]) != (2,):
            raise MongrelKVCodecError(
                f"Mamba/GDN layer {binding.layer_name} unexpected 6-state layout "
                f"(tracker shape {tuple(replay_states[-1].shape[1:])} != (2,))"
            )
    else:
        raise MongrelKVCodecError(
            f"Mamba/GDN layer {binding.layer_name} has unsupported state count {n} "
            "(quantized 8-bit SSM scale pages and exotic state layouts fail closed)"
        )

    if conv_view.dtype not in _FLOATING_CACHE_DTYPES:
        raise MongrelKVCodecError(
            f"Mamba/GDN layer {binding.layer_name} has unsupported conv dtype "
            f"{conv_view.dtype}"
        )
    if ssm_view.dtype not in _FLOATING_CACHE_DTYPES:
        raise MongrelKVCodecError(
            f"Mamba/GDN layer {binding.layer_name} has unsupported SSM dtype "
            f"{ssm_view.dtype} (quantized SSM cache fails closed)"
        )
    return conv_view, ssm_view, replay_states


def _adapt_conv_state_for_dst(
    conv_2d: np.ndarray,
    *,
    dst_shape: tuple[int, ...],
    num_spec: int,
    layer_name: str,
) -> np.ndarray:
    """Adapt logical ``(L, C)`` conv state to runtime ``dst_shape``.

    Under speculative decoding, Qwen4 GDN and PLE short-conv layers allocate
    runtime temporal capacity ``L + K`` (``K = num_speculative_tokens``) while
    logical history at neutral offset (``num_accepted_tokens=1``, ``slot_off=0``)
    lives in leading slots ``[0 : L]`` and speculative slots ``[L : L + K]``
    are zero-initialized. Exact ``{L}`` (when ``num_spec == 0``) or
    ``{L, L + num_spec}`` (when ``num_spec > 0``) is strictly enforced.
    """
    if len(dst_shape) != 2:
        raise MongrelKVCodecError(
            f"Expected 2D conv dst_shape on {layer_name}, got {dst_shape}"
        )
    logical_len, local_c = int(conv_2d.shape[0]), int(conv_2d.shape[1])
    allowed_lens = (
        {logical_len, logical_len + num_spec} if num_spec > 0 else {logical_len}
    )
    sd_match = dst_shape[1] == local_c and dst_shape[0] in allowed_lens
    ds_match = dst_shape[0] == local_c and dst_shape[1] in allowed_lens
    if not sd_match and not ds_match:
        raise MongrelKVCodecError(
            f"Conv shape {conv_2d.shape} incompatible with {layer_name} "
            f"dst_shape={dst_shape} (num_spec={num_spec})"
        )
    dim_first = is_conv_state_dim_first() if sd_match and ds_match else ds_match

    if not dim_first:
        dst_len = int(dst_shape[0])
        if dst_len == logical_len:
            return np.ascontiguousarray(conv_2d, dtype=np.float32)
        out = np.zeros((dst_len, local_c), dtype=np.float32)
        out[:logical_len, :] = conv_2d
        return out

    dst_len = int(dst_shape[1])
    if dst_len == logical_len:
        return np.ascontiguousarray(conv_2d.T, dtype=np.float32)
    out = np.zeros((local_c, dst_len), dtype=np.float32)
    out[:, :logical_len] = conv_2d.T
    return out


def _extract_logical_conv_state_sd(
    raw_conv: np.ndarray,
    *,
    conv_state_len: int,
    num_spec: int,
    layer_name: str,
    expected_local_conv_dim: int | None = None,
) -> np.ndarray:
    """Extract logical ``(conv_state_len, local_c)`` conv state from runtime
    2D storage of temporal length ``L`` or ``L + num_spec``."""
    if raw_conv.ndim != 2:
        raise MongrelKVCodecError(
            f"Expected 2D conv_state for {layer_name}, got shape {raw_conv.shape}"
        )
    allowed_lens = (
        {conv_state_len, conv_state_len + num_spec}
        if num_spec > 0
        else {conv_state_len}
    )
    sd_match = raw_conv.shape[0] in allowed_lens and (
        expected_local_conv_dim is None or raw_conv.shape[1] == expected_local_conv_dim
    )
    ds_match = raw_conv.shape[1] in allowed_lens and (
        expected_local_conv_dim is None or raw_conv.shape[0] == expected_local_conv_dim
    )
    if not sd_match and not ds_match:
        raise MongrelKVCodecError(
            f"Conv state shape {raw_conv.shape} on {layer_name} does not match "
            f"conv_state_len={conv_state_len} (num_spec={num_spec})"
        )
    dim_first = is_conv_state_dim_first() if sd_match and ds_match else ds_match

    if not dim_first:
        return np.ascontiguousarray(raw_conv[:conv_state_len, :], dtype=np.float32)
    return np.ascontiguousarray(raw_conv[:, :conv_state_len].T, dtype=np.float32)


def _infer_conv_dim_from_shape(
    shape: tuple[int, ...],
    *,
    logical_len: int,
    num_spec: int,
    layer_name: str,
) -> int:
    """Infer ``local_conv_dim`` from a 2D ``MambaSpec`` conv shape allowing
    exact temporal length ``L`` or (under spec decode) ``L + num_spec``."""
    if len(shape) != 2:
        raise MongrelKVCodecError(
            f"Expected 2D conv shape on {layer_name}, got {shape}"
        )
    allowed_lens = (
        {logical_len, logical_len + num_spec} if num_spec > 0 else {logical_len}
    )
    sd_match = shape[0] in allowed_lens
    ds_match = shape[1] in allowed_lens
    if not sd_match and not ds_match:
        raise MongrelKVCodecError(
            f"Conv spec shape {shape} on {layer_name} does not match "
            f"logical_len={logical_len} (num_spec={num_spec})"
        )
    if sd_match and ds_match:
        return int(shape[0]) if is_conv_state_dim_first() else int(shape[1])
    return int(shape[1]) if sd_match else int(shape[0])


@dataclass(frozen=True, slots=True)
class _LayerBinding:
    layer_name: str
    layer_idx: int | None
    group_id: int
    group_block_size: int
    spec: KVCacheSpec
    is_sliding_window: bool
    is_mamba: bool
    is_circular_buffer: bool = False
    indexer_kind: str | None = None  # "raw" | "compressed" | "unknown" | None
    is_draft: bool = False
    is_kv_sharing_alias: bool = False
    mamba_prefix_caching: bool = False


@dataclass(frozen=True, slots=True)
class MongrelKVPageLoadSpec:
    """Validated per-page load descriptor passed from scheduler to worker."""

    source_kind: str  # "file" | "bytes"
    token_offset: int
    n_tokens: int
    expected_sha256: str
    expected_crc32: int
    magic: bytes
    path: str | None = None
    manifest_path: str | None = None
    raw_path: str | None = None
    inline_blob: bytes | None = None
    manifest: dict[str, Any] | None = None
    raw_sidecar_bytes: bytes | None = None
    captured_token_origin: int = 0
    system_prompt_sha256: str | None = None
    base_fingerprint: str | None = None
    rope_style: str = "gemma4_proportional"
    rope_dim: int = BOLT_GLOBAL_ROPE_DIM
    rope_base: float = BOLT_GLOBAL_ROPE_BASE
    freq_scale: float = 1.0
    freq_factors: tuple[float, ...] | None = None
    has_k_norm_after_rope: bool = False
    ext_factor: float = 0.0
    gdn_state_transpose: bool | None = None
    scheduler_policy_digest: str | None = None
    source_token_start: int = 0
    load_token_count: int | None = None
    immutable_snapshot: bool = False
    expected_mtp_sidecar_sha256: str | None = None
    mtp_sidecar_sha256: str | None = None

    @property
    def effective_load_tokens(self) -> int:
        return self.n_tokens if self.load_token_count is None else self.load_token_count


@dataclass(frozen=True, slots=True)
class MongrelKVLoadTask:
    """One request's scheduled synchronous MongrelKV load task."""

    req_id: str
    start_token: int
    num_tokens: int
    block_ids_by_group: tuple[tuple[int, ...], ...]
    pages: tuple[MongrelKVPageLoadSpec, ...]
    loaded_group_ids: tuple[int, ...]
    tenant_id: str = "default"
    unpopulated_swa_group_ids: tuple[int, ...] = ()
    forced_error: str | None = None
    first_step_end_token: int | None = None


@dataclass(frozen=True, slots=True)
class MongrelKVCaptureTask:
    """One request's scheduled post-forward MongrelKV state capture task."""

    req_id: str
    page_format: str  # "mkkv" | "mhsp" | "chsp"
    start_token: int
    n_tokens: int
    block_ids_by_group: tuple[tuple[int, ...], ...]
    tenant_id: str = "default"
    handle: str | None = None
    output_path: str | None = None
    write_manifest: bool = False
    raw_source_bytes: bytes | None = None
    # MKKV options
    scope: str = "auto"
    mkkv_version: int = 2
    mkkv_quant: str = "int4_g32"
    mkkv_layer_quants: tuple[tuple[int, str], ...] = ()
    # Hybrid options
    kv_type: str = "q8_0"
    recurrent_quant: str = "int8_g32"
    tmax: int = 0
    tok_hist: tuple[int, ...] = ()
    prefix_token_sha256: bytes | None = None
    model_fingerprint: bytes = b"\x00" * 32
    tokenizer_fingerprint: bytes = b"\x00" * 32
    adapter_fingerprint: bytes = b"\x00" * 32
    position_contract: bytes = b""
    layer_pattern: bytes | None = None
    rope_dim: int | None = None
    # Optional explicit geometry overrides when hf_config is minimal
    hidden: int | None = None
    vocab: int | None = None
    n_heads: int | None = None
    hc: int | None = None
    ple_conv_k: int | None = None
    ple_ngram: int | None = None
    idx_hd: int | None = None
    idx_kpool: int | None = None
    gdn_nk: int | None = None
    gdn_nv: int | None = None
    gdn_dk: int | None = None
    gdn_dv: int | None = None
    gdn_dconv: int | None = None
    ssm_conv_kernel: int | None = None
    ssm_n_groups: int | None = None
    gdn_state_transpose: bool | None = None
    system_prompt_sha256: str | None = None
    capture_mtp: bool | None = None
    base_fingerprint_obj: dict[str, Any] | None = None
    manifest_model_fingerprint: str | None = None
    manifest_tokenizer_fingerprint: str | None = None
    manifest_adapter_fingerprint: str | None = None
    forced_error: str | None = None


@dataclass
class MongrelKVConnectorMetadata(KVConnectorMetadata):
    """Scheduler -> Worker step metadata for MongrelKV loads & captures."""

    loads: list[MongrelKVLoadTask] = field(default_factory=list)
    captures: list[MongrelKVCaptureTask] = field(default_factory=list)
    cleared_failed_load_req_ids: tuple[str, ...] = ()


@dataclass(slots=True)
class _PreparedRequestPlan:
    req_id: str
    tenant_id: str
    pos_offset: int
    total_tokens: int
    loaded_group_ids: tuple[int, ...]
    unpopulated_swa_group_ids: tuple[int, ...]
    pages: tuple[MongrelKVPageLoadSpec, ...]
    isolation_salt: str
    is_complete_pure_attention_mkkv: bool = False
    matched_start_token: int = 0
    matched_num_tokens: int = 0
    matched_pages: tuple[MongrelKVPageLoadSpec, ...] = ()
    deferred_error: str | None = None


_CacheKeyT = TypeVar("_CacheKeyT")
_CacheValT = TypeVar("_CacheValT")


class _BoundedLruCache(Generic[_CacheKeyT, _CacheValT]):
    """Thread-safe bounded LRU cache with strict entry-count and byte caps."""

    def __init__(self, *, max_entries: int, max_bytes: int) -> None:
        if max_entries < 0 or max_bytes < 0:
            raise ValueError("max_entries and max_bytes must be non-negative")
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._lock = threading.Lock()
        self._cur_bytes = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._entries: OrderedDict[_CacheKeyT, tuple[_CacheValT, int]] = OrderedDict()

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._cur_bytes

    @property
    def entry_count(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        with self._lock:
            return self._misses

    @property
    def evictions(self) -> int:
        with self._lock:
            return self._evictions

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "resident_bytes": self._cur_bytes,
                "max_entries": self._max_entries,
                "max_bytes": self._max_bytes,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
            }

    def contains(self, key: _CacheKeyT) -> bool:
        if self._max_entries == 0 or self._max_bytes == 0:
            return False
        with self._lock:
            return key in self._entries

    def lookup_hit_only(self, key: _CacheKeyT) -> _CacheValT | None:
        if self._max_entries == 0 or self._max_bytes == 0:
            return None
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                return None
            self._hits += 1
            self._entries.move_to_end(key)
            return item[0]

    def get(self, key: _CacheKeyT) -> _CacheValT | None:
        if self._max_entries == 0 or self._max_bytes == 0:
            with self._lock:
                self._misses += 1
            return None
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                self._misses += 1
                return None
            self._hits += 1
            self._entries.move_to_end(key)
            return item[0]

    def delete(self, key: _CacheKeyT) -> bool:
        with self._lock:
            prev = self._entries.pop(key, None)
            if prev is None:
                return False
            self._cur_bytes -= prev[1]
            return True

    def put(self, key: _CacheKeyT, value: _CacheValT, nbytes: int) -> bool:
        if (
            self._max_entries == 0
            or self._max_bytes == 0
            or nbytes < 0
            or nbytes > self._max_bytes
        ):
            return False
        with self._lock:
            prev = self._entries.pop(key, None)
            if prev is not None:
                self._cur_bytes -= prev[1]
            while self._entries and (
                len(self._entries) >= self._max_entries
                or self._cur_bytes + nbytes > self._max_bytes
            ):
                _, (_, ev_bytes) = self._entries.popitem(last=False)
                self._cur_bytes -= ev_bytes
                self._evictions += 1
            self._entries[key] = (value, nbytes)
            self._cur_bytes += nbytes
            return True

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._cur_bytes = 0


@dataclass(frozen=True, slots=True)
class _VerifiedPageSummary:
    """Compact validated scheduler metadata cached after digest + policy checks."""

    magic: bytes
    n_tokens: int
    mkkv_layer_ids: tuple[int, ...] | None
    mkkv_has_local_layers: bool
    is_complete_global_coverage: bool
    loaded_groups: frozenset[int]
    has_manifest: bool
    manifest_has_checksum: bool
    manifest_captured_token_origin: int
    manifest_system_prompt_sha256: str | None
    manifest_base_fingerprint: str | None
    manifest_principal_scope: tuple[int, int] | None
    manifest_policy_generation: int | None
    manifest_transaction_generation: int | None
    manifest_valid_from_ts: int | None
    manifest_valid_to_ts: int | None
    mhsp_tok_hist_le32: bytes | None
    estimated_bytes: int


# Guard against coarse POSIX filesystem timestamp ticks (e.g. Linux < 6.11
# CLOCK_REALTIME_COARSE jiffies of 1-10 ms): only trust a stat match when
# both mtime and ctime have aged past the coarse-tick window relative to
# wall clock, mirroring Git's racy-clean index rule.
_RACY_STAT_WINDOW_NS: int = 50_000_000  # 50 ms
DEFAULT_STAT_PATH_CACHE_MAX_ENTRIES: int = 1024
DEFAULT_STAT_PATH_CACHE_MAX_BYTES: int = 64 * 1024 * 1024


def _is_stat_identity_settled(
    file_id: FileStatIdentity, now_ns: int | None = None
) -> bool:
    cur_ns = time.time_ns() if now_ns is None else now_ns
    latest_ts = max(file_id[3], file_id[4])  # max(st_mtime_ns, st_ctime_ns)
    return (cur_ns - latest_ts) >= _RACY_STAT_WINDOW_NS


@dataclass(frozen=True, slots=True)
class _StatVerifiedPathMetadata:
    """Compact TOCTOU-safe stat-verified scheduler metadata cached under
    default ``immutable_page_cache=False``. Never retains raw page blobs."""

    resolved_path: str
    file_id: FileStatIdentity
    manifest_path: str | None
    manifest_file_id: FileStatIdentity | None
    raw_path: str | None
    raw_file_id: FileStatIdentity | None
    sha256: str
    crc32: int
    manifest_sha256: str
    raw_sha256: str
    summary: _VerifiedPageSummary
    estimated_bytes: int
    mtp_sidecar_checked: bool = False
    mtp_sidecar_file_id: FileStatIdentity | None = None
    mtp_sidecar_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class _WorkerStatPathMetadata:
    """Compact TOCTOU-safe stat-verified worker path metadata (never retains
    raw page blobs)."""

    resolved_path: str
    file_id: FileStatIdentity
    sha256: str
    crc32: int


@dataclass(frozen=True, slots=True)
class _ImmutablePathSnapshot:
    """Tenant-scoped immutable file snapshot metadata registered when
    ``immutable_page_cache=True`` is explicitly configured."""

    resolved_path: str
    manifest_path: str | None
    raw_path: str | None
    sha256: str
    crc32: int
    manifest_sha256: str
    raw_sha256: str
    summary: _VerifiedPageSummary
    estimated_bytes: int
    mtp_sidecar_checked: bool = False
    mtp_sidecar_sha256: str | None = None


def _parse_bool_extra(extra: Mapping[str, Any], key: str, default: bool) -> bool:
    raw = extra.get(key, default)
    if not isinstance(raw, bool):
        raise ValueError(f"{key} must be a bool, got {type(raw).__name__}")
    return raw


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    norm = raw.strip().lower()
    if norm in ("", "0", "false", "no", "off"):
        return False
    if norm in ("1", "true", "yes", "on"):
        return True
    raise ValueError(f"{name} must be a boolean env value, got {raw!r}")


def _parse_nonneg_int_extra(extra: Mapping[str, Any], key: str, default: int) -> int:
    raw = extra.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError(f"{key} must be a non-negative int, got {raw!r}")
    return raw


def _parse_pos_int_extra(
    extra: Mapping[str, Any],
    key: str,
    default: int,
    *,
    max_val: int | None = None,
) -> int:
    raw = extra.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise ValueError(f"{key} must be a positive int, got {raw!r}")
    if max_val is not None and raw > max_val:
        raise ValueError(f"{key} must be in [1, {max_val}], got {raw!r}")
    return raw


def _parse_bounded_byte_limit(
    extra: Mapping[str, Any],
    key: str,
    env_name: str,
    *,
    fallback_env_name: str | None = None,
    default: int,
    hard_max: int,
) -> int:
    if key in extra and extra[key] is not None:
        raw = extra[key]
        if (
            isinstance(raw, bool)
            or not isinstance(raw, int)
            or raw <= 0
            or raw > hard_max
        ):
            raise ValueError(f"{key} must be an int in [1, {hard_max}], got {raw!r}")
        return raw
    env_candidates = (
        (env_name, fallback_env_name) if fallback_env_name else (env_name,)
    )
    resolved_env: tuple[str, int] | None = None
    for cand_name in env_candidates:
        env_raw = os.environ.get(cand_name)
        if env_raw is None:
            continue
        if not env_raw.isascii() or not env_raw.isdigit():
            raise ValueError(
                f"{cand_name} must be a base-10 positive int in [1, {hard_max}], "
                f"got {env_raw!r}"
            )
        val = int(env_raw, 10)
        if val <= 0 or val > hard_max:
            raise ValueError(f"{cand_name} must be in [1, {hard_max}], got {val}")
        if resolved_env is not None and resolved_env[1] != val:
            raise ValueError(
                f"Conflicting byte limit env vars {resolved_env[0]}={resolved_env[1]} "
                f"and {cand_name}={val}"
            )
        resolved_env = (cand_name, val)
    if resolved_env is not None:
        return resolved_env[1]
    return default


@dataclass(frozen=True, slots=True)
class _HydratedPageEntry:
    """Immutable verified hydrated source tensors cached on the worker outside
    vLLM's KV pool. Never aliases destination KV blocks or staging slabs."""

    magic: bytes
    n_tokens: int
    mkkv_has_local_layers: bool
    # (layer_name, source_tensor, is_qsa_compressed_indexer)
    attn_sources: tuple[tuple[str, torch.Tensor, bool], ...]
    # (layer_name, kind, (tensor_0, ...))
    # kind in {"qsa_raw_indexer", "mamba_state"}
    block_sources: tuple[tuple[str, str, tuple[torch.Tensor | None, ...]], ...]
    total_bytes: int


DEFAULT_STAGING_SLAB_MAX_BYTES: int = 64 * 1024 * 1024
LONG_CONTEXT_STAGING_SLAB_MAX_BYTES: int = 320 * 1024 * 1024
_DEFAULT_READ_SCRATCH_MAX_BYTES: int = 64 * 1024 * 1024
_LONG_CONTEXT_READ_SCRATCH_MAX_BYTES: int = 512 * 1024 * 1024


class _ReadBufferLease:
    """Active lease over a pre-faulted host read scratch buffer."""

    __slots__ = ("buf", "adopted")

    def __init__(self, buf: bytearray | None) -> None:
        self.buf: bytearray | None = buf
        self.adopted: bytearray | None = None

    def record(self, blob: bytes | bytearray | memoryview | None) -> None:
        """Record a freshly allocated ``bytearray`` returned by ``readinto`` so
        the pool can adopt it as the pre-faulted buffer after views close."""
        if isinstance(blob, bytearray) and blob is not self.buf:
            self.adopted = blob


class _BoundedReadBufferPool:
    """Tenant-isolated, export-safe reusable pre-faulted ``bytearray`` pool.

    Eliminates repeated glibc ``mmap``/``munmap`` minor page-fault storms on
    large confined page reads while preserving strict fail-closed isolation:
    - Switching ``tenant_id`` discards the previous tenant's buffer (zero
      cross-tenant memory remanence).
    - Releasing a buffer checks ``ob_exports == 0`` in O(1) via ``pop``/``append``
      before returning it to the pool, so a leaked ``memoryview`` can never be
      corrupted by a subsequent read.
    """

    def __init__(self, *, max_bytes: int) -> None:
        self._max_bytes = max(0, int(max_bytes))
        self._lock = threading.Lock()
        self._buf: bytearray | None = None
        self._owner_tenant_id: str | None = None

    def clear(self) -> None:
        with self._lock:
            self._buf = None
            self._owner_tenant_id = None

    @contextlib.contextmanager
    def lease(self, tenant_id: str) -> Iterator[_ReadBufferLease]:
        if self._max_bytes <= 0:
            yield _ReadBufferLease(None)
            return

        with self._lock:
            if self._owner_tenant_id == tenant_id:
                buf = self._buf
                self._buf = None
            else:
                self._buf = None
                self._owner_tenant_id = None
                buf = None

        lease_obj = _ReadBufferLease(buf)
        try:
            yield lease_obj
        finally:
            candidate = lease_obj.adopted if lease_obj.adopted is not None else buf
            if candidate is not None and 0 < len(candidate) <= self._max_bytes:
                try:
                    candidate.pop()
                    candidate.append(0)
                    is_unexported = True
                except BufferError:
                    is_unexported = False
                if is_unexported:
                    with self._lock:
                        if self._buf is None or (
                            self._owner_tenant_id == tenant_id
                            and len(candidate) >= len(self._buf)
                        ):
                            self._buf = candidate
                            self._owner_tenant_id = tenant_id


DEFAULT_ASYNC_CAPTURE_WORKERS: int = 2
MAX_ASYNC_CAPTURE_WORKERS: int = 16
DEFAULT_ASYNC_CAPTURE_MAX_INFLIGHT_BYTES: int = 512 * 1024 * 1024
LONG_CONTEXT_ASYNC_CAPTURE_MAX_INFLIGHT_BYTES: int = 2 * 1024 * 1024 * 1024
DEFAULT_ASYNC_CAPTURE_MAX_INFLIGHT_TASKS: int = 16


@dataclass(frozen=True, slots=True)
class _CapturedHostSnapshot:
    """Detached host-memory snapshot extracted on the worker step thread for
    either synchronous or bounded background encoding + atomic disk publish."""

    task: MongrelKVCaptureTask
    tp_rank: int
    payload_kind: str  # "mkkv" | "mhsp" | "chsp"
    payload: dict[str, Any]
    mtp_payload: dict[str, Any] | None
    estimated_bytes: int


@dataclass(frozen=True, slots=True)
class MongrelKVConnectorConfig:
    """Strict typed configuration flags parsed from ``kv_connector_extra_config``."""

    allow_partial_global_scopes: bool = False
    immutable_page_cache: bool = False
    immutable_page_cache_max_entries: int = 256
    immutable_page_cache_max_bytes: int = 64 * 1024 * 1024
    strict_disk_reverify: bool = False
    stat_path_cache_max_entries: int = DEFAULT_STAT_PATH_CACHE_MAX_ENTRIES
    stat_path_cache_max_bytes: int = DEFAULT_STAT_PATH_CACHE_MAX_BYTES
    scheduler_digest_cache_max_entries: int = 512
    scheduler_digest_cache_max_bytes: int = 64 * 1024 * 1024
    worker_hydrated_cache_max_bytes: int = 2 * 1024 * 1024 * 1024
    worker_hydrated_cache_max_entries: int = 16
    staging_slab_max_bytes: int = DEFAULT_STAGING_SLAB_MAX_BYTES
    long_context: bool = False
    max_page_bytes: int = MAX_MONGREL_KV_BLOB_BYTES
    max_decoded_bytes: int = MAX_MONGREL_KV_DECODED_BYTES
    enable_mtp_sidecar: bool = True
    async_capture: bool = False
    async_capture_workers: int = DEFAULT_ASYNC_CAPTURE_WORKERS
    async_capture_max_inflight_bytes: int = DEFAULT_ASYNC_CAPTURE_MAX_INFLIGHT_BYTES
    async_capture_max_inflight_tasks: int = DEFAULT_ASYNC_CAPTURE_MAX_INFLIGHT_TASKS

    @classmethod
    def from_extra_config(cls, extra: Mapping[str, Any]) -> MongrelKVConnectorConfig:
        if "long_context" in extra and extra["long_context"] is not None:
            long_context = _parse_bool_extra(extra, "long_context", False)
        else:
            long_context = _parse_bool_env("VLLM_MONGRELKV_LONG_CONTEXT", False)
        base_blob = (
            LONG_CONTEXT_MAX_MONGREL_KV_BLOB_BYTES
            if long_context
            else MAX_MONGREL_KV_BLOB_BYTES
        )
        base_decoded = (
            LONG_CONTEXT_MAX_MONGREL_KV_DECODED_BYTES
            if long_context
            else MAX_MONGREL_KV_DECODED_BYTES
        )
        default_staging_slab = (
            LONG_CONTEXT_STAGING_SLAB_MAX_BYTES
            if long_context
            else DEFAULT_STAGING_SLAB_MAX_BYTES
        )
        default_async_inflight = (
            LONG_CONTEXT_ASYNC_CAPTURE_MAX_INFLIGHT_BYTES
            if long_context
            else DEFAULT_ASYNC_CAPTURE_MAX_INFLIGHT_BYTES
        )
        max_page_bytes = _parse_bounded_byte_limit(
            extra,
            "max_page_bytes",
            "VLLM_MONGRELKV_MAX_BLOB_BYTES",
            fallback_env_name="MONGRELKV_MAX_BLOB_BYTES",
            default=base_blob,
            hard_max=HARD_MAX_MONGREL_KV_BLOB_BYTES,
        )
        max_decoded_bytes = _parse_bounded_byte_limit(
            extra,
            "max_decoded_bytes",
            "VLLM_MONGRELKV_MAX_DECODED_BYTES",
            fallback_env_name="MONGRELKV_MAX_DECODED_BYTES",
            default=base_decoded,
            hard_max=HARD_MAX_MONGREL_KV_DECODED_BYTES,
        )
        return cls(
            allow_partial_global_scopes=_parse_bool_extra(
                extra, "allow_partial_global_scopes", False
            ),
            immutable_page_cache=_parse_bool_extra(
                extra, "immutable_page_cache", False
            ),
            immutable_page_cache_max_entries=_parse_nonneg_int_extra(
                extra, "immutable_page_cache_max_entries", 256
            ),
            immutable_page_cache_max_bytes=_parse_nonneg_int_extra(
                extra, "immutable_page_cache_max_bytes", 64 * 1024 * 1024
            ),
            strict_disk_reverify=_parse_bool_extra(
                extra, "strict_disk_reverify", False
            ),
            stat_path_cache_max_entries=_parse_nonneg_int_extra(
                extra,
                "stat_path_cache_max_entries",
                DEFAULT_STAT_PATH_CACHE_MAX_ENTRIES,
            ),
            stat_path_cache_max_bytes=_parse_nonneg_int_extra(
                extra,
                "stat_path_cache_max_bytes",
                DEFAULT_STAT_PATH_CACHE_MAX_BYTES,
            ),
            scheduler_digest_cache_max_entries=_parse_nonneg_int_extra(
                extra, "scheduler_digest_cache_max_entries", 512
            ),
            scheduler_digest_cache_max_bytes=_parse_nonneg_int_extra(
                extra, "scheduler_digest_cache_max_bytes", 64 * 1024 * 1024
            ),
            worker_hydrated_cache_max_bytes=_parse_nonneg_int_extra(
                extra, "worker_hydrated_cache_max_bytes", 2 * 1024 * 1024 * 1024
            ),
            worker_hydrated_cache_max_entries=_parse_nonneg_int_extra(
                extra, "worker_hydrated_cache_max_entries", 16
            ),
            staging_slab_max_bytes=_parse_nonneg_int_extra(
                extra, "staging_slab_max_bytes", default_staging_slab
            ),
            long_context=long_context,
            max_page_bytes=max_page_bytes,
            max_decoded_bytes=max_decoded_bytes,
            enable_mtp_sidecar=_parse_bool_extra(extra, "enable_mtp_sidecar", True),
            async_capture=_parse_bool_extra(extra, "async_capture", False),
            async_capture_workers=_parse_pos_int_extra(
                extra,
                "async_capture_workers",
                DEFAULT_ASYNC_CAPTURE_WORKERS,
                max_val=MAX_ASYNC_CAPTURE_WORKERS,
            ),
            async_capture_max_inflight_bytes=_parse_pos_int_extra(
                extra,
                "async_capture_max_inflight_bytes",
                default_async_inflight,
            ),
            async_capture_max_inflight_tasks=_parse_pos_int_extra(
                extra,
                "async_capture_max_inflight_tasks",
                DEFAULT_ASYNC_CAPTURE_MAX_INFLIGHT_TASKS,
            ),
        )


@dataclass(slots=True)
class _PreparedCapturePlan:
    req_id: str
    task_template: MongrelKVCaptureTask
    target_end_token: int
    scheduled: bool = False
    block_ids_by_group: tuple[tuple[int, ...], ...] = ()


class MongrelKVConnector(KVConnectorBase_V1, SupportsHMA):
    """vLLM V1 KVConnector for sparse ``MKKV`` and hybrid ``MHSP``/``CHSP`` pages."""

    _cache_hit_source = CacheHitSource.DISK

    @property
    def requires_kv_delivery(self) -> bool:
        return False

    @property
    def has_unordered_loads(self) -> bool:
        # Synchronous loads execute on-stream before the step's forward pass.
        return False

    @classmethod
    def only_restores_canonical_kv(cls, kv_transfer_config: KVTransferConfig) -> bool:
        return False

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,
            role=role,
            kv_cache_config=kv_cache_config,
        )
        extra = dict(self._kv_transfer_config.kv_connector_extra_config or {})

        raw_allowed = extra.get("allowed_page_dirs")
        if raw_allowed is None and extra.get("page_root_dir"):
            raw_allowed = [extra["page_root_dir"]]
        if raw_allowed is None:
            self._allowed_page_dirs: tuple[str, ...] = ()
        elif isinstance(raw_allowed, str):
            self._allowed_page_dirs = (raw_allowed,)
        elif isinstance(raw_allowed, Sequence):
            self._allowed_page_dirs = tuple(str(p) for p in raw_allowed if str(p))
        else:
            raise ValueError(
                "allowed_page_dirs must be a path string or sequence of paths"
            )

        raw_capture_dirs = extra.get("allowed_capture_dirs")
        if raw_capture_dirs is None:
            self._allowed_capture_dirs: tuple[str, ...] = ()
        elif isinstance(raw_capture_dirs, str):
            self._allowed_capture_dirs = (raw_capture_dirs,)
        elif isinstance(raw_capture_dirs, Sequence):
            self._allowed_capture_dirs = tuple(
                str(p) for p in raw_capture_dirs if str(p)
            )
        else:
            raise ValueError(
                "allowed_capture_dirs must be a path string or sequence of paths"
            )

        self._connector_config: MongrelKVConnectorConfig = (
            MongrelKVConnectorConfig.from_extra_config(extra)
        )
        self._max_page_bytes: int = self._connector_config.max_page_bytes
        self._max_decoded_bytes: int = self._connector_config.max_decoded_bytes
        self._enable_mtp_sidecar: bool = self._connector_config.enable_mtp_sidecar

        self._allow_inline_pages: bool = bool(extra.get("allow_inline_pages", False))
        default_inline_bytes = min(64 * 1024 * 1024, self._max_page_bytes)
        self._max_inline_bytes: int = int(
            extra.get("max_inline_bytes", default_inline_bytes)
        )
        if self._max_inline_bytes <= 0 or (
            self._max_inline_bytes > self._max_page_bytes
        ):
            raise ValueError(f"max_inline_bytes must be in (0, {self._max_page_bytes}]")

        self._allow_partial_global_scopes: bool = (
            self._connector_config.allow_partial_global_scopes
        )
        self._immutable_page_cache: bool = self._connector_config.immutable_page_cache
        self._strict_disk_reverify: bool = self._connector_config.strict_disk_reverify
        self._strict_bolt_geometry: bool = bool(
            extra.get("strict_bolt_geometry", False)
        )
        self._require_manifest: bool = bool(extra.get("require_manifest", False))
        self._require_tenant_id: bool = bool(extra.get("require_tenant_id", False))
        self._disable_prefix_reuse: bool = bool(
            extra.get("disable_local_prefix_cache_for_mongrelkv", False)
        )
        self._raise_on_worker_error: bool = bool(
            extra.get("raise_on_worker_error", False)
        )
        self._swa_unpopulated_policy: str = str(
            extra.get("swa_unpopulated_policy", "compact_skip")
        )
        if self._swa_unpopulated_policy not in ("compact_skip", "reject"):
            raise ValueError(
                "swa_unpopulated_policy must be 'compact_skip' or 'reject', "
                f"got {self._swa_unpopulated_policy!r}"
            )

        # Static layer metadata derived dynamically from KVCacheConfig BEFORE
        # inferring default RoPE parameters (no hardcoded Bolt assumptions).
        self._layer_bindings: dict[str, _LayerBinding] = {}
        self._draft_layer_bindings: dict[str, _LayerBinding] = {}
        self._bindings_by_index: dict[int, list[_LayerBinding]] = {}
        self._tensor_owned_layer_names: frozenset[str] = frozenset()
        self._hash_block_size: int = int(vllm_config.cache_config.block_size)
        self._scheduler_block_size: int = int(vllm_config.cache_config.block_size)
        self._build_layer_bindings(kv_cache_config)
        self._model_geometry_fingerprint: str = (
            self._compute_model_geometry_fingerprint()
        )

        # Dynamic model/RoPE discovery from hf_config + KVCacheConfig
        (
            disc_rope_style,
            disc_rope_dim,
            disc_rope_base,
        ) = self._discover_default_rope_params(vllm_config)
        self._default_rope_style: str = str(extra.get("rope_style", disc_rope_style))
        self._default_rope_dim: int = int(extra.get("rope_dim", disc_rope_dim))
        self._default_rope_base: float = float(extra.get("rope_base", disc_rope_base))
        self._default_freq_scale: float = float(extra.get("freq_scale", 1.0))
        self._default_has_k_norm_after_rope: bool = bool(
            extra.get("has_k_norm_after_rope", False)
        )
        self._default_ext_factor: float = float(extra.get("ext_factor", 0.0))
        self._default_gdn_state_transpose: bool | None = (
            bool(extra["gdn_state_transpose"])
            if "gdn_state_transpose" in extra
            and extra["gdn_state_transpose"] is not None
            else None
        )

        # Security policy from extra_config + explicit or auto-discovered
        # mindfall_base_fingerprint.json inside local model directory.
        expected_base_fp = extra.get("expected_base_fingerprint")
        expected_folded = extra.get("expected_is_oscar_rv_folded")
        bfp_path = extra.get("base_fingerprint_path")
        if not bfp_path:
            model_loc = getattr(vllm_config.model_config, "model", None)
            if isinstance(model_loc, (str, Path)) and str(model_loc):
                cand = Path(model_loc)
                if cand.is_dir():
                    bfp_cand = cand / BASE_FINGERPRINT_FILENAME
                    try:
                        os.lstat(bfp_cand)
                        bfp_path = bfp_cand
                    except FileNotFoundError:
                        pass
        if bfp_path:
            bfp_obj = read_base_fingerprint_file(bfp_path)
            if expected_base_fp is None:
                expected_base_fp = bfp_obj.get("vo_basis_sha256")
            if expected_folded is None and "is_oscar_rv_folded" in bfp_obj:
                expected_folded = bfp_obj["is_oscar_rv_folded"]

        hmac_key: bytes | None = None
        if "manifest_hmac_key" in extra and extra["manifest_hmac_key"] is not None:
            raise ValueError(
                "Use 'manifest_hmac_key_file' or 'manifest_hmac_key_hex' "
                "instead of 'manifest_hmac_key'"
            )
        if extra.get("manifest_hmac_key_file"):
            hmac_key = read_hmac_key_file(extra["manifest_hmac_key_file"])
        elif extra.get("manifest_hmac_key_hex"):
            try:
                hmac_key = bytes.fromhex(str(extra["manifest_hmac_key_hex"]))
            except ValueError as exc:
                raise ValueError("Invalid manifest_hmac_key_hex") from exc
            if not hmac_key:
                raise ValueError("manifest_hmac_key_hex must not be empty")

        raw_pscope = extra.get("expected_principal_scope")
        exp_pscope: tuple[int, int] | None = None
        if raw_pscope is not None:
            if not isinstance(raw_pscope, (list, tuple)) or len(raw_pscope) != 2:
                raise ValueError("expected_principal_scope must be a 2-tuple of ints")
            exp_pscope = (int(raw_pscope[0]), int(raw_pscope[1]))

        self._security_policy = PageSecurityPolicy(
            expected_model_fingerprint=extra.get("expected_model_fingerprint"),
            expected_tokenizer_fingerprint=extra.get("expected_tokenizer_fingerprint"),
            expected_adapter_fingerprint=extra.get("expected_adapter_fingerprint"),
            expected_base_fingerprint=str(expected_base_fp)
            if expected_base_fp is not None
            else None,
            expected_is_oscar_rv_folded=expected_folded
            if expected_folded is not None
            else None,
            expected_system_prompt_sha256=extra.get("expected_system_prompt_sha256"),
            expected_prefix_token_sha256=extra.get("expected_prefix_token_sha256"),
            expected_crc32=extra.get("expected_crc32"),
            expected_sha256=extra.get("expected_sha256"),
            manifest_hmac_key=hmac_key,
            require_system_prompt_sha256=bool(
                extra.get("require_system_prompt_sha256", False)
            ),
            require_base_fingerprint=bool(extra.get("require_base_fingerprint", False)),
            require_checksum=bool(extra.get("require_checksum", False)),
            require_complete_hybrid_contract=bool(
                extra.get("require_complete_hybrid_contract", False)
            ),
            expected_principal_scope=exp_pscope,
            min_policy_generation=int(extra["min_policy_generation"])
            if extra.get("min_policy_generation") is not None
            else None,
            min_transaction_generation=int(extra["min_transaction_generation"])
            if extra.get("min_transaction_generation") is not None
            else None,
        )
        self._policy_digest: str = _compute_policy_digest(
            self._security_policy,
            require_manifest=self._require_manifest,
            strict_bolt_geometry=self._strict_bolt_geometry,
            allow_partial_global_scopes=self._allow_partial_global_scopes,
            allowed_page_dirs=self._allowed_page_dirs,
            max_page_bytes=self._max_page_bytes,
            max_decoded_bytes=self._max_decoded_bytes,
        )

        cache_bytes = int(extra.get("page_store_max_bytes", DEFAULT_CACHE_BYTES))
        cache_entries = int(extra.get("page_store_max_entries", DEFAULT_CACHE_ENTRIES))
        self.page_store = MongrelKVPageStore(
            max_bytes=cache_bytes,
            max_entries=cache_entries,
            strict_bolt_geometry=self._strict_bolt_geometry,
            max_blob_bytes=self._max_page_bytes,
            max_decoded_bytes=self._max_decoded_bytes,
        )

        # Scheduler-side per-request state & bounded metadata caches
        self._prepared_plans: dict[str, _PreparedRequestPlan] = {}
        self._pending_loads: dict[str, MongrelKVLoadTask] = {}
        self._prepared_captures: dict[str, _PreparedCapturePlan] = {}
        self._rejected_requests: dict[str, str] = {}
        self._recompute_cleared_req_ids: set[str] = set()
        self._scheduler_digest_cache: _BoundedLruCache[
            tuple[Any, ...], _VerifiedPageSummary
        ] = _BoundedLruCache(
            max_entries=self._connector_config.scheduler_digest_cache_max_entries,
            max_bytes=self._connector_config.scheduler_digest_cache_max_bytes,
        )
        self._immutable_path_cache: _BoundedLruCache[
            tuple[Any, ...], _ImmutablePathSnapshot
        ] = _BoundedLruCache(
            max_entries=self._connector_config.immutable_page_cache_max_entries,
            max_bytes=self._connector_config.immutable_page_cache_max_bytes,
        )
        self._stat_path_cache: _BoundedLruCache[
            tuple[Any, ...], _StatVerifiedPathMetadata
        ] = _BoundedLruCache(
            max_entries=self._connector_config.stat_path_cache_max_entries,
            max_bytes=self._connector_config.stat_path_cache_max_bytes,
        )
        self._immutable_cache_generation: int = 0

        # Worker-side state, bounded hydrated-source cache & reusable staging slabs
        self._kv_caches: KVCacheViews | None = None
        self._kv_cache_geometry_signature: tuple[
            tuple[str, tuple[int, ...], str, str], ...
        ] = ()
        self._warmed_kernel_geometry_signatures: set[tuple[Any, ...]] = set()
        self._worker_cache_generation: int = 0
        self._worker_hydrated_cache: _BoundedLruCache[
            tuple[Any, ...], _HydratedPageEntry
        ] = _BoundedLruCache(
            max_entries=self._connector_config.worker_hydrated_cache_max_entries,
            max_bytes=self._connector_config.worker_hydrated_cache_max_bytes,
        )
        self._worker_stat_path_cache: _BoundedLruCache[
            tuple[Any, ...], _WorkerStatPathMetadata
        ] = _BoundedLruCache(
            max_entries=self._connector_config.stat_path_cache_max_entries,
            max_bytes=self._connector_config.stat_path_cache_max_bytes,
        )
        self._stat_telemetry_lock = threading.Lock()
        self._scheduler_stat_hits: int = 0
        self._scheduler_stat_misses: int = 0
        self._scheduler_stat_stale: int = 0
        self._worker_stat_hits: int = 0
        self._worker_stat_misses: int = 0
        self._worker_stat_stale: int = 0
        self._staging_pool: StagingSlabPool = StagingSlabPool(
            max_slab_bytes=self._connector_config.staging_slab_max_bytes
        )
        read_scratch_cap = min(
            self._max_page_bytes,
            _LONG_CONTEXT_READ_SCRATCH_MAX_BYTES
            if self._connector_config.long_context
            else _DEFAULT_READ_SCRATCH_MAX_BYTES,
        )
        self._read_buf_pool: _BoundedReadBufferPool = _BoundedReadBufferPool(
            max_bytes=read_scratch_cap
        )
        self._last_loaded_req_ids: set[str] = set()
        self._failed_load_req_ids: set[str] = set()
        self._failed_sync_recving: set[str] = set()
        self._loaded_layers_this_step: set[str] = set()
        self._captured_results: dict[str, dict[str, Any]] = {}
        self._failed_captures: dict[str, str] = {}
        self._capture_state_lock = threading.Lock()
        self._capture_io_lock = threading.Lock()
        self._async_capture: bool = self._connector_config.async_capture
        self._async_capture_workers: int = self._connector_config.async_capture_workers
        self._async_capture_max_inflight_bytes: int = (
            self._connector_config.async_capture_max_inflight_bytes
        )
        self._async_capture_max_inflight_tasks: int = (
            self._connector_config.async_capture_max_inflight_tasks
        )
        self._async_cond = threading.Condition()
        self._async_executor: ThreadPoolExecutor | None = None
        self._async_futures: set[Future[None]] = set()
        self._async_shutdown: bool = False
        self._async_inflight_tasks: int = 0
        self._async_inflight_bytes: int = 0
        self._async_peak_inflight_tasks: int = 0
        self._async_peak_inflight_bytes: int = 0
        self._async_submitted: int = 0
        self._async_completed: int = 0
        self._async_failed: int = 0
        self._async_sync_fallbacks: int = 0
        self._async_backpressure_waits: int = 0
        self._async_finished_captures: set[str] = set()

    def _get_hf_text_config(self) -> Any:
        mc = getattr(self._vllm_config, "model_config", None)
        if mc is None:
            return None
        cfg = getattr(mc, "hf_text_config", None) or getattr(mc, "hf_config", None)
        if cfg is not None and _safe_getattr(cfg, "text_config") is not None:
            return _safe_getattr(cfg, "text_config")
        return cfg

    @staticmethod
    def _infer_gemma4_per_layer_global_head_dim(hf_cfg: Any) -> int | None:
        """Read global full-attention ``head_dim`` from ``Gemma4TextConfig``
        ``per_layer_config`` without triggering heterogeneous attribute errors."""
        layer_types = _safe_getattr(hf_cfg, "layer_types")
        per_layer_cfg = _safe_getattr(hf_cfg, "per_layer_config")
        if isinstance(layer_types, Sequence) and isinstance(per_layer_cfg, Mapping):
            for idx, ltype in enumerate(layer_types):
                if ltype != "full_attention":
                    continue
                lcfg = per_layer_cfg.get(idx)
                if lcfg is None:
                    lcfg = per_layer_cfg.get(str(idx))
                if isinstance(lcfg, Mapping) and lcfg.get("head_dim") is not None:
                    return int(lcfg["head_dim"])
                lhd = _safe_getattr(lcfg, "head_dim")
                if lhd is not None:
                    return int(lhd)
        return None

    def _discover_default_rope_params(
        self, vllm_config: VllmConfig
    ) -> tuple[str, int, float]:
        """Dynamically infer default ``(rope_style, rope_dim, rope_base)`` from
        ``hf_config`` and ``KVCacheConfig`` without hardcoding Bolt assumptions."""
        hf_cfg = self._get_hf_text_config()
        model_type = str(_safe_getattr(hf_cfg, "model_type", "") or "").lower()
        raw_archs = _safe_getattr(hf_cfg, "architectures") or ()
        archs = [str(a).lower() for a in raw_archs]

        # 1. Explicit Gemma 4 / Bolt model config (E2B, E4B/Bolt, 26B-A4B, 31B)
        if "gemma4" in model_type or any("gemma4" in a for a in archs):
            rope_base = BOLT_GLOBAL_ROPE_BASE
            rope_dim = BOLT_GLOBAL_ROPE_DIM
            rp = _safe_getattr(hf_cfg, "rope_parameters")
            if isinstance(rp, Mapping):
                full_rp = rp.get("full_attention", rp)
                if isinstance(full_rp, Mapping):
                    if full_rp.get("rope_theta") is not None:
                        rope_base = float(full_rp["rope_theta"])
                    prf = full_rp.get("partial_rotary_factor")
                    ghd = (
                        _safe_getattr(hf_cfg, "global_head_dim")
                        or self._infer_global_attention_head_dim()
                        or self._infer_gemma4_per_layer_global_head_dim(hf_cfg)
                        or _safe_getattr(hf_cfg, "head_dim")
                    )
                    if prf is not None and ghd is not None:
                        cand = int(round(float(ghd) * float(prf)))
                        if cand > 0 and cand % 2 == 0:
                            rope_dim = cand
            elif _safe_getattr(hf_cfg, "rope_theta") is not None:
                rope_base = float(_safe_getattr(hf_cfg, "rope_theta"))
            return "gemma4_proportional", rope_dim, rope_base

        # 2. Nemotron-H / Cascade 3 hybrid is strictly pure NoPE regardless of
        # unused legacy `partial_rotary_factor` / `rope_theta` in HF config.json.
        if "nemotron_h" in model_type or any("nemotronh" in a for a in archs):
            return "none", 0, 10_000.0

        # 3. Generic RoPE models declaring rope_theta / rope_parameters
        rope_theta = _safe_getattr(hf_cfg, "rope_theta")
        rp = _safe_getattr(hf_cfg, "rope_parameters")
        if rope_theta is None and isinstance(rp, Mapping):
            rope_theta = rp.get("rope_theta")
        if rope_theta is not None:
            hd = _safe_getattr(hf_cfg, "head_dim")
            if hd is None and _safe_getattr(hf_cfg, "hidden_size") is not None:
                nh = int(_safe_getattr(hf_cfg, "num_attention_heads", 1) or 1)
                hd = int(_safe_getattr(hf_cfg, "hidden_size")) // max(1, nh)
            if hd is None:
                hd = self._infer_global_attention_head_dim() or BOLT_GLOBAL_ROPE_DIM
            prf = _safe_getattr(hf_cfg, "partial_rotary_factor")
            if prf is None and isinstance(rp, Mapping):
                prf = rp.get("partial_rotary_factor")
            rdim = int(round(int(hd) * float(prf))) if prf is not None else int(hd)
            return "neox", rdim, float(rope_theta)

        # 4. Fallback when hf_config has no RoPE metadata (e.g., unit-test mocks):
        # detect Bolt E4B 512-dim full-attention geometry from KVCacheConfig.
        global_hd = self._infer_global_attention_head_dim()
        if global_hd == BOLT_GLOBAL_HEAD_DIM:
            return "gemma4_proportional", BOLT_GLOBAL_ROPE_DIM, BOLT_GLOBAL_ROPE_BASE
        if global_hd is not None and global_hd % 2 == 0:
            return "neox", global_hd, 10_000.0
        return "gemma4_proportional", BOLT_GLOBAL_ROPE_DIM, BOLT_GLOBAL_ROPE_BASE

    def _infer_global_attention_head_dim(self) -> int | None:
        for b in self._layer_bindings.values():
            if (
                isinstance(b.spec, AttentionSpec)
                and not b.is_mamba
                and not b.is_sliding_window
                and b.indexer_kind is None
                and b.spec.head_size_v > 0
            ):
                return int(b.spec.head_size)
        return None

    def _build_layer_bindings(self, kv_cache_config: KVCacheConfig) -> None:
        self._layer_bindings.clear()
        self._draft_layer_bindings.clear()
        self._bindings_by_index.clear()
        self._tensor_owned_layer_names = frozenset(
            lname
            for tensor in (kv_cache_config.kv_cache_tensors or ())
            for lname in tensor.layers
        )
        if kv_cache_config.kv_cache_groups:
            (
                self._scheduler_block_size,
                self._hash_block_size,
            ) = resolve_kv_cache_block_sizes(kv_cache_config, self._vllm_config)
        comp_cfg = getattr(self._vllm_config, "compilation_config", None)
        static_fc = getattr(comp_cfg, "static_forward_context", None)
        for gid, group in enumerate(kv_cache_config.kv_cache_groups):
            is_dflash_mgr = issubclass(group.manager_cls, DFlashSlidingWindowManager)
            is_swa = issubclass(group.manager_cls, SlidingWindowManager)
            is_mamba = issubclass(group.manager_cls, MambaManager)
            is_circ = issubclass(group.manager_cls, CircularBufferManager)
            mamba_prefix_caching = bool(
                is_mamba
                and getattr(group.manager_config.params, "enable_prefix_caching", False)
            )
            group_draft_names = getattr(group, "draft_layer_names", None) or frozenset()
            for layer_name, spec in group.kv_cache_specs.items():
                lidx = _try_extract_layer_index(layer_name)
                spec_is_mamba = is_mamba or isinstance(spec, MambaSpec)
                indexer_kind: str | None = None
                if isinstance(spec, AttentionSpec) and not spec_is_mamba:
                    if isinstance(spec, MLAAttentionSpec) and (
                        spec.cache_role == SparseCacheRole.INDEXER
                        or (
                            isinstance(spec.tokens_per_state, int)
                            and spec.tokens_per_state > 1
                            and spec.head_size_v == 0
                        )
                    ):
                        indexer_kind = "compressed"
                    elif spec.head_size_v == 0:
                        if is_circ and spec.num_kv_heads == 1:
                            indexer_kind = "raw"
                        else:
                            indexer_kind = "unknown"
                fc_mod = (
                    static_fc.get(layer_name)
                    if isinstance(static_fc, Mapping)
                    else None
                )
                is_draft = bool(
                    layer_name in group_draft_names
                    or is_dflash_mgr
                    or getattr(fc_mod, "is_draft_layer", False)
                )
                is_kv_sharing_alias = bool(
                    getattr(fc_mod, "kv_sharing_target_layer_name", None)
                )
                binding = _LayerBinding(
                    layer_name=layer_name,
                    layer_idx=lidx,
                    group_id=gid,
                    group_block_size=group.block_size,
                    spec=spec,
                    is_sliding_window=is_swa,
                    is_mamba=spec_is_mamba,
                    is_circular_buffer=is_circ,
                    indexer_kind=indexer_kind,
                    is_draft=is_draft,
                    is_kv_sharing_alias=is_kv_sharing_alias,
                    mamba_prefix_caching=mamba_prefix_caching,
                )
                if is_draft:
                    self._draft_layer_bindings[layer_name] = binding
                else:
                    self._layer_bindings[layer_name] = binding
                    if lidx is not None:
                        self._bindings_by_index.setdefault(lidx, []).append(binding)

    def discovered_architecture_summary(self) -> dict[str, Any]:
        """Return dynamically discovered layer layout from ``KVCacheConfig``."""
        full_attn = sorted(
            b.layer_idx
            for b in self._layer_bindings.values()
            if isinstance(b.spec, AttentionSpec)
            and not b.is_mamba
            and not b.is_sliding_window
            and b.indexer_kind is None
            and b.layer_idx is not None
        )
        swa_attn = sorted(
            b.layer_idx
            for b in self._layer_bindings.values()
            if isinstance(b.spec, AttentionSpec)
            and not b.is_mamba
            and b.is_sliding_window
            and b.indexer_kind is None
            and b.layer_idx is not None
        )
        mamba_layers = sorted(
            b.layer_idx
            for b in self._layer_bindings.values()
            if isinstance(b.spec, MambaSpec)
            and b.spec.mamba_type != MambaAttentionBackendEnum.SHORT_CONV
            and b.layer_idx is not None
        )
        qsa_raw_idx = sorted(
            b.layer_idx
            for b in self._layer_bindings.values()
            if b.indexer_kind == "raw" and b.layer_idx is not None
        )
        qsa_comp_idx = sorted(
            b.layer_idx
            for b in self._layer_bindings.values()
            if b.indexer_kind == "compressed" and b.layer_idx is not None
        )
        ple_layers = sorted(
            b.layer_idx
            for b in self._layer_bindings.values()
            if isinstance(b.spec, MambaSpec)
            and b.spec.mamba_type == MambaAttentionBackendEnum.SHORT_CONV
            and b.layer_idx is not None
        )
        return {
            "full_attention_layers": full_attn,
            "swa_attention_layers": swa_attn,
            "mamba_or_gdn_layers": mamba_layers,
            "qsa_indexer_raw_layers": qsa_raw_idx,
            "qsa_indexer_compressed_layers": qsa_comp_idx,
            "ple_short_conv_layers": ple_layers,
            "default_rope_style": self._default_rope_style,
            "default_rope_dim": self._default_rope_dim,
            "default_rope_base": self._default_rope_base,
        }

    # -----------------------------------------------------------------------
    # Layer-binding lookup helpers
    # -----------------------------------------------------------------------

    def _resolve_attention_binding(self, layer_id: int) -> _LayerBinding | None:
        for b in self._bindings_by_index.get(layer_id, ()):
            if (
                isinstance(b.spec, AttentionSpec)
                and not b.is_mamba
                and b.indexer_kind is None
                and b.spec.head_size_v > 0
            ):
                return b
        return None

    def _resolve_qsa_indexer_bindings(
        self, layer_id: int
    ) -> tuple[_LayerBinding | None, _LayerBinding | None, list[_LayerBinding]]:
        raw_b: _LayerBinding | None = None
        comp_b: _LayerBinding | None = None
        unknown: list[_LayerBinding] = []
        for b in self._bindings_by_index.get(layer_id, ()):
            if b.indexer_kind == "raw":
                if raw_b is not None:
                    raise MongrelKVCodecError(
                        f"Duplicate QSA raw indexer caches on layer {layer_id}"
                    )
                raw_b = b
            elif b.indexer_kind == "compressed":
                if comp_b is not None:
                    raise MongrelKVCodecError(
                        f"Duplicate QSA compressed indexer caches on layer {layer_id}"
                    )
                comp_b = b
            elif b.indexer_kind == "unknown":
                unknown.append(b)
        return raw_b, comp_b, unknown

    def _resolve_mamba_binding(self, layer_id: int) -> _LayerBinding | None:
        for b in self._bindings_by_index.get(layer_id, ()):
            if (
                isinstance(b.spec, MambaSpec)
                and b.spec.mamba_type != MambaAttentionBackendEnum.SHORT_CONV
            ):
                return b
        return None

    def _resolve_ple_binding(self) -> _LayerBinding | None:
        matches = [
            b
            for b in self._layer_bindings.values()
            if isinstance(b.spec, MambaSpec)
            and b.spec.mamba_type == MambaAttentionBackendEnum.SHORT_CONV
        ]
        if not matches:
            return None
        if len(matches) > 1:
            raise MongrelKVCodecError(
                f"Expected at most 1 PLE SHORT_CONV layer, found "
                f"{[m.layer_name for m in matches]}"
            )
        return matches[0]

    def _all_full_attention_bindings(self) -> list[_LayerBinding]:
        return sorted(
            (
                b
                for b in self._layer_bindings.values()
                if isinstance(b.spec, AttentionSpec)
                and not b.is_mamba
                and not b.is_sliding_window
                and b.indexer_kind is None
                and b.spec.head_size_v > 0
            ),
            key=lambda b: (
                b.layer_idx if b.layer_idx is not None else -1,
                b.layer_name,
            ),
        )

    def _kv_owning_global_attention_bindings(self) -> list[_LayerBinding]:
        """Return KV-owning global full-attention bindings in ascending layer
        order, deduplicating cross-layer KV-sharing consumer layers (e.g., Bolt
        E4B layers 29/35/41 or Gemma 4 E2B layers 19/24/29/34)."""
        all_global = self._all_full_attention_bindings()
        if self._kv_caches is not None:
            owning: list[_LayerBinding] = []
            seen_cache_ids: set[int] = set()
            for b in all_global:
                kv_cache = self._kv_caches.get(b.layer_name)
                if kv_cache is not None:
                    cid = id(kv_cache)
                    if cid in seen_cache_ids:
                        continue
                    seen_cache_ids.add(cid)
                owning.append(b)
            return owning
        if self._tensor_owned_layer_names:
            filtered = [
                b for b in all_global if b.layer_name in self._tensor_owned_layer_names
            ]
            if filtered:
                return filtered
        return all_global

    def _find_missing_owning_global_layers(
        self,
        covered_layer_names: set[str],
        covered_cache_ids: set[int],
    ) -> list[int | str]:
        missing: list[int | str] = []
        for b in self._kv_owning_global_attention_bindings():
            if b.layer_name in covered_layer_names:
                continue
            if self._kv_caches is not None:
                kv_cache = self._kv_caches.get(b.layer_name)
                if kv_cache is not None and id(kv_cache) in covered_cache_ids:
                    continue
            missing.append(b.layer_idx if b.layer_idx is not None else b.layer_name)
        return missing

    def _check_mkkv_global_layer_coverage(
        self,
        page: MkkvPage,
        covered_layer_names: set[str],
        covered_cache_ids: set[int],
        *,
        require_complete: bool = False,
    ) -> None:
        """Fail closed if an MKKV page omits any KV-owning global attention
        layer of the loaded model (preventing silent higher-layer zeroing)
        unless ``allow_partial_global_scopes=True`` is explicitly enabled."""
        if self._allow_partial_global_scopes and not require_complete:
            return
        missing = self._find_missing_owning_global_layers(
            covered_layer_names, covered_cache_ids
        )
        if missing:
            raise MongrelKVCodecError(
                f"MKKV page scope {page.scope!r} (layers {list(page.layer_ids)}) "
                "does not cover all KV-owning global attention layers of the "
                f"loaded model; missing global layer IDs: {missing}. "
                "Refusing partial global injection to prevent silent higher-layer "
                "zeroing (use scope='generic_global' [scope_id=8] to capture and "
                "inject all model global layers, or explicitly set "
                "allow_partial_global_scopes=True for partial-global ablation)."
            )

    def _discover_owning_global_layer_ids(self) -> tuple[int, ...]:
        """Return strictly ascending integer layer IDs of all KV-owning global
        full-attention layers in this model."""
        owning = self._kv_owning_global_attention_bindings()
        if not owning:
            raise MongrelKVCodecError(
                "Model has no KV-owning global full-attention layers for MKKV scope"
            )
        layer_ids: list[int] = []
        for b in owning:
            if b.layer_idx is None:
                raise MongrelKVCodecError(
                    f"Global attention layer {b.layer_name!r} has no integer layer ID"
                )
            layer_ids.append(b.layer_idx)
        if len(set(layer_ids)) != len(layer_ids):
            raise MongrelKVCodecError(
                f"Duplicate global attention layer indices discovered: {layer_ids}"
            )
        if len(layer_ids) > MAX_MONGREL_KV_LAYERS:
            raise MongrelKVCodecError(
                f"Model has {len(layer_ids)} KV-owning global attention layers, "
                f"exceeding MAX_MONGREL_KV_LAYERS={MAX_MONGREL_KV_LAYERS}"
            )
        return tuple(layer_ids)

    def _resolve_default_capture_scope(self) -> str:
        """Select default MKKV capture scope for this model: keep
        ``'fa_5_11_17_23'`` when owning global layers equal ``(5, 11, 17, 23)``
        (Bolt E4B compatibility), otherwise use ``'generic_global'``."""
        global_ids = self._discover_owning_global_layer_ids()
        if global_ids == SCOPE_LAYERS_MAP["fa_5_11_17_23"]:
            return "fa_5_11_17_23"
        return SCOPE_GENERIC_GLOBAL

    def _all_mamba_bindings(self) -> list[_LayerBinding]:
        return sorted(
            (
                b
                for b in self._layer_bindings.values()
                if isinstance(b.spec, MambaSpec)
                and b.spec.mamba_type != MambaAttentionBackendEnum.SHORT_CONV
            ),
            key=lambda b: (
                b.layer_idx if b.layer_idx is not None else -1,
                b.layer_name,
            ),
        )

    def _resolve_cascade_bindings(
        self, page: CascadeStatePage
    ) -> tuple[list[_LayerBinding], list[_LayerBinding]]:
        """Map Cascade 3 Mamba and Attention layers onto model bindings.

        When ``page.header.layer_pattern`` is non-empty, every position in the
        pattern MUST match the configured model layer type (fail closed — never
        silently fall back to positional order).
        """
        mamba_all = self._all_mamba_bindings()
        attn_all = sorted(
            (
                b
                for b in self._layer_bindings.values()
                if isinstance(b.spec, AttentionSpec)
                and not b.is_mamba
                and b.indexer_kind is None
                and b.spec.head_size_v > 0
            ),
            key=lambda b: (
                b.layer_idx if b.layer_idx is not None else -1,
                b.layer_name,
            ),
        )

        if len(mamba_all) != page.header.n_mamba:
            raise MongrelKVCodecError(
                f"CHSP n_mamba={page.header.n_mamba} mismatches model "
                f"Mamba layer count ({len(mamba_all)})"
            )
        if len(attn_all) != page.header.n_attn:
            raise MongrelKVCodecError(
                f"CHSP n_attn={page.header.n_attn} mismatches model "
                f"Attention layer count ({len(attn_all)})"
            )

        pattern = page.header.layer_pattern
        if pattern:
            pat_mamba: list[_LayerBinding] = []
            pat_attn: list[_LayerBinding] = []
            for idx, ch in enumerate(pattern):
                if ch == ord("M"):
                    b = self._resolve_mamba_binding(idx)
                    if b is None:
                        raise MongrelKVCodecError(
                            f"CHSP layer_pattern expects Mamba at layer {idx}, "
                            "but model has no Mamba layer at that index"
                        )
                    pat_mamba.append(b)
                elif ch in (ord("A"), ord("*")):
                    b = self._resolve_attention_binding(idx)
                    if b is None:
                        raise MongrelKVCodecError(
                            f"CHSP layer_pattern expects Attention at layer {idx}, "
                            "but model has no Attention layer at that index"
                        )
                    pat_attn.append(b)
                elif ch in (ord("E"), ord("-")) and (
                    self._resolve_mamba_binding(idx) is not None
                    or self._resolve_attention_binding(idx) is not None
                ):
                    raise MongrelKVCodecError(
                        f"CHSP layer_pattern declares non-stateful layer "
                        f"{chr(ch)!r} at index {idx}, but model has a stateful "
                        "Mamba/Attention cache there"
                    )
            return pat_mamba, pat_attn

        return mamba_all, attn_all

    # -----------------------------------------------------------------------
    # Scheduler-side helpers: validation, security, and cache-salt isolation
    # -----------------------------------------------------------------------

    @staticmethod
    def _has_mongrel_load_params(params: Mapping[str, Any] | None) -> bool:
        if not params:
            return False
        return any(k in params for k in _MONGREL_LOAD_PARAM_KEYS)

    @staticmethod
    def _has_mongrel_capture_params(params: Mapping[str, Any] | None) -> bool:
        if not params:
            return False
        return _MONGREL_CAPTURE_PARAM_KEY in params and (
            params[_MONGREL_CAPTURE_PARAM_KEY] is not None
        )

    @staticmethod
    def _has_mongrel_params(params: Mapping[str, Any] | None) -> bool:
        return MongrelKVConnector._has_mongrel_load_params(
            params
        ) or MongrelKVConnector._has_mongrel_capture_params(params)

    @staticmethod
    def _validate_qsa_raw_spec(
        raw_b: _LayerBinding,
        *,
        idx_hd: int,
        idx_kpool: int,
        layer_id: int,
    ) -> tuple[int, bool, int]:
        """Validate ``QSARawKeyCache`` geometry.

        Returns ``(capacity, has_mrope_positions, rope_pos_offset)``.
        """
        spec = raw_b.spec
        assert isinstance(spec, AttentionSpec)
        if spec.num_kv_heads != 1 or spec.head_size_v != 0:
            raise MongrelKVCodecError(
                f"MHSP QSA layer {layer_id} raw indexer cache {raw_b.layer_name} "
                f"must have num_kv_heads=1, head_size_v=0"
            )
        if spec.dtype not in _FLOATING_CACHE_DTYPES:
            raise MongrelKVCodecError(
                f"MHSP QSA layer {layer_id} raw indexer cache dtype {spec.dtype} "
                "must be float32/float16/bfloat16"
            )
        capacity = int(spec.block_size)
        if capacity < idx_kpool:
            raise MongrelKVCodecError(
                f"MHSP QSA layer {layer_id} raw ring capacity ({capacity}) < "
                f"idx_kpool ({idx_kpool})"
            )
        if idx_kpool > MHSP_INDEXER_RING_ENTRIES:
            raise MongrelKVCodecError(
                f"MHSP QSA layer {layer_id} idx_kpool ({idx_kpool}) exceeds "
                f"MHSP wire ring capacity ({MHSP_INDEXER_RING_ENTRIES})"
            )
        rope_off = _round_up(idx_hd, _QSA_RAW_BF16_PER_INT64)
        if spec.head_size == idx_hd:
            return capacity, False, idx_hd
        if (
            spec.dtype == torch.bfloat16
            and spec.head_size == rope_off + _QSA_RAW_MROPE_TAIL_SLOTS
        ):
            return capacity, True, rope_off
        raise MongrelKVCodecError(
            f"MHSP QSA layer {layer_id} raw indexer head_size={spec.head_size} "
            f"incompatible with idx_hd={idx_hd}"
        )

    @staticmethod
    def _validate_qsa_compressed_spec(
        comp_b: _LayerBinding,
        *,
        idx_hd: int,
        idx_kpool: int,
        layer_id: int,
    ) -> int:
        """Validate ``QSACompressedKeyCache`` geometry and return ``num_states``."""
        spec = comp_b.spec
        assert isinstance(spec, MLAAttentionSpec)
        if spec.num_kv_heads != 1 or spec.head_size != idx_hd:
            raise MongrelKVCodecError(
                f"MHSP QSA layer {layer_id} compressed indexer cache "
                f"{comp_b.layer_name} mismatches (num_kv_heads={spec.num_kv_heads}, "
                f"head_size={spec.head_size}) vs expected (1, {idx_hd})"
            )
        if spec.tokens_per_state != idx_kpool:
            raise MongrelKVCodecError(
                f"MHSP QSA layer {layer_id} compressed indexer "
                f"tokens_per_state={spec.tokens_per_state} != "
                f"idx_kpool={idx_kpool}"
            )
        if spec.dtype not in _INDEXER_COMPRESSED_DTYPES:
            raise MongrelKVCodecError(
                f"MHSP QSA layer {layer_id} compressed indexer dtype "
                f"{spec.dtype} unsupported"
            )
        if spec.num_states <= 0:
            raise MongrelKVCodecError(
                f"MHSP QSA layer {layer_id} compressed indexer num_states <= 0"
            )
        return int(spec.num_states)

    def _validate_page_compatibility_with_config(
        self,
        page: ParsedMongrelPage,
        *,
        pos_offset: int,
    ) -> set[int]:
        """Verify page layers/geometry against ``KVCacheConfig`` and return the
        exact set of KV cache group IDs that this page populates."""
        if not self._layer_bindings:
            raise MongrelKVCodecError(
                "KVCacheConfig has no registered layers for MongrelKV injection"
            )
        _, dist_tp = _get_tp_rank_and_size()
        pc = getattr(self._vllm_config, "parallel_config", None)
        cfg_tp = int(getattr(pc, "tensor_parallel_size", 1) or 1)
        tp_size = max(dist_tp, cfg_tp)
        spec_enabled = self._is_speculative_decoding_enabled()
        num_spec = self._speculative_num_tokens()
        if spec_enabled and pos_offset != 0:
            raise MongrelKVCodecError(
                "MongrelKV speculative decoding requires pos_offset=0 "
                f"(got pos_offset={pos_offset}; fail closed)"
            )
        loaded_groups: set[int] = set()

        if isinstance(page, MkkvPage):
            if spec_enabled:
                hybrid_non_attn = sorted(
                    b.layer_name
                    for b in self._layer_bindings.values()
                    if b.is_mamba or b.indexer_kind is not None
                )
                if hybrid_non_attn:
                    raise MongrelKVCodecError(
                        "Speculative MKKV injection is unsupported on hybrid "
                        "targets with recurrent/indexer KV caches "
                        f"({hybrid_non_attn[:4]}); use MHSP or CHSP instead "
                        "(fail closed)"
                    )
            if pos_offset > 0 and page.has_local_layers:
                raise MongrelKVCodecError(
                    "Non-zero pos_offset is unsupported for MKKV scopes "
                    "containing local SWA layers"
                )
            if page.decoded_f32_bytes > self._max_decoded_bytes:
                raise MongrelKVCodecError(
                    f"MKKV decoded FP32 size {page.decoded_f32_bytes} exceeds "
                    f"{self._max_decoded_bytes} B budget"
                )
            covered_global_names: set[str] = set()
            covered_global_cache_ids: set[int] = set()
            for layer in page.layers:
                binding = self._resolve_attention_binding(layer.layer_id)
                if binding is None:
                    raise MongrelKVCodecError(
                        f"MKKV layer_id {layer.layer_id} out of range or not an "
                        "attention KV layer in configured model"
                    )
                model_is_global = not binding.is_sliding_window
                if model_is_global != layer.is_global:
                    raise MongrelKVCodecError(
                        f"MKKV layer {layer.layer_id} is_global={layer.is_global} "
                        f"mismatches model layer (is_global={model_is_global})"
                    )
                spec = binding.spec
                assert isinstance(spec, AttentionSpec)
                if _is_quantized_attn_spec(spec) or (
                    spec.dtype not in _FLOATING_CACHE_DTYPES
                ):
                    raise MongrelKVCodecError(
                        f"MKKV layer {layer.layer_id} targets unsupported "
                        f"KV cache dtype={spec.dtype} / "
                        f"quant={getattr(spec, 'kv_quant_mode', None)}"
                    )
                if page.n_kv_heads not in (
                    spec.num_kv_heads,
                    spec.num_kv_heads * tp_size,
                ):
                    raise MongrelKVCodecError(
                        f"MKKV layer {layer.layer_id} n_kv_heads={page.n_kv_heads} "
                        f"mismatches model num_kv_heads={spec.num_kv_heads} "
                        f"(tp_size={tp_size})"
                    )
                if layer.head_dim != spec.head_size or (
                    layer.head_dim != spec.head_size_v
                ):
                    raise MongrelKVCodecError(
                        f"MKKV layer {layer.layer_id} head_dim={layer.head_dim} "
                        f"mismatches model head_size=({spec.head_size}, "
                        f"{spec.head_size_v})"
                    )
                if model_is_global:
                    covered_global_names.add(binding.layer_name)
                    if self._kv_caches is not None:
                        c = self._kv_caches.get(binding.layer_name)
                        if c is not None:
                            covered_global_cache_ids.add(id(c))
                loaded_groups.add(binding.group_id)
            self._check_mkkv_global_layer_coverage(
                page,
                covered_global_names,
                covered_global_cache_ids,
                require_complete=spec_enabled,
            )
            return loaded_groups

        if isinstance(page, Qwen4StatePage):
            if pos_offset != 0:
                raise MongrelKVCodecError(
                    f"MHSP recurrent-state pages require pos_offset=0 "
                    f"(got pos_offset={pos_offset})"
                )
            hdr = page.header
            if spec_enabled and hdr.has_mtp != 0:
                raise MongrelKVCodecError(
                    "MHSP pages with explicit MTP payloads (has_mtp != 0) are "
                    "unsupported with speculative decoding (fail closed)"
                )
            covered_attn_names: set[str] = set()
            covered_gdn_names: set[str] = set()
            for layer_state in page.layers:
                row = layer_state.row
                if row.layer_type == MHSP_LAYER_TYPE_QSA:
                    if not (row.presence & MHSP_PRESENCE_KV):
                        raise MongrelKVCodecError(
                            f"MHSP QSA layer {row.layer_id} missing required "
                            "MHSP_PRESENCE_KV payload (fail closed)"
                        )
                    binding = self._resolve_attention_binding(row.layer_id)
                    if binding is None:
                        raise MongrelKVCodecError(
                            f"MHSP QSA layer_id {row.layer_id} not found in "
                            "attention KV cache groups"
                        )
                    spec = binding.spec
                    assert isinstance(spec, AttentionSpec)
                    if _is_quantized_attn_spec(spec) or (
                        spec.dtype not in _FLOATING_CACHE_DTYPES
                    ):
                        raise MongrelKVCodecError(
                            f"MHSP QSA layer {row.layer_id} targets unsupported "
                            f"KV cache dtype={spec.dtype}"
                        )
                    if hdr.n_kv_heads not in (
                        spec.num_kv_heads,
                        spec.num_kv_heads * tp_size,
                    ):
                        raise MongrelKVCodecError(
                            f"MHSP layer {row.layer_id} n_kv_heads mismatch"
                        )
                    if (
                        hdr.head_dim != spec.head_size
                        or hdr.head_dim != spec.head_size_v
                    ):
                        raise MongrelKVCodecError(
                            f"MHSP layer {row.layer_id} head_dim mismatch"
                        )
                    raw_idx_b, comp_idx_b, unknown_idx = (
                        self._resolve_qsa_indexer_bindings(row.layer_id)
                    )
                    if unknown_idx:
                        raise MongrelKVCodecError(
                            f"MHSP QSA layer {row.layer_id} model registers "
                            "unsupported out-of-band QSA indexer cache(s) "
                            f"{[b.layer_name for b in unknown_idx]} (fail closed)"
                        )
                    if raw_idx_b is not None or comp_idx_b is not None:
                        if not (row.presence & MHSP_PRESENCE_INDEXER) or (
                            page.tensors_decoded and layer_state.indexer is None
                        ):
                            raise MongrelKVCodecError(
                                f"MHSP QSA layer {row.layer_id} missing "
                                "MHSP_PRESENCE_INDEXER required by model "
                                "indexer cache (fail closed)"
                            )
                        if raw_idx_b is not None:
                            self._validate_qsa_raw_spec(
                                raw_idx_b,
                                idx_hd=hdr.idx_hd,
                                idx_kpool=hdr.idx_kpool,
                                layer_id=row.layer_id,
                            )
                            loaded_groups.add(raw_idx_b.group_id)
                        if comp_idx_b is not None:
                            self._validate_qsa_compressed_spec(
                                comp_idx_b,
                                idx_hd=hdr.idx_hd,
                                idx_kpool=hdr.idx_kpool,
                                layer_id=row.layer_id,
                            )
                            loaded_groups.add(comp_idx_b.group_id)
                    covered_attn_names.add(binding.layer_name)
                    loaded_groups.add(binding.group_id)
                elif row.layer_type == MHSP_LAYER_TYPE_GDN:
                    if not (row.presence & MHSP_PRESENCE_CONV) or not (
                        row.presence & MHSP_PRESENCE_GDN
                    ):
                        raise MongrelKVCodecError(
                            f"MHSP GDN layer {row.layer_id} missing required "
                            "CONV/GDN state presence flags (fail closed)"
                        )
                    binding = self._resolve_mamba_binding(row.layer_id)
                    if binding is None:
                        raise MongrelKVCodecError(
                            f"MHSP GDN layer_id {row.layer_id} not found in "
                            "Mamba/GDN cache groups"
                        )
                    mspec = binding.spec
                    assert isinstance(mspec, MambaSpec)
                    if len(mspec.shapes) not in (2, 6):
                        raise MongrelKVCodecError(
                            f"MHSP GDN layer {row.layer_id} unsupported MambaSpec "
                            f"state count {len(mspec.shapes)}"
                        )
                    if spec_enabled and len(mspec.shapes) == 6:
                        raise MongrelKVCodecError(
                            f"MHSP GDN layer {row.layer_id} ReplaySSM 6-state "
                            "layout is unsupported with speculative decoding "
                            "(fail closed)"
                        )
                    if (
                        mspec.dtypes[0] not in _FLOATING_CACHE_DTYPES
                        or mspec.dtypes[1] not in _FLOATING_CACHE_DTYPES
                    ):
                        raise MongrelKVCodecError(
                            f"MHSP GDN layer {row.layer_id} unsupported non-float "
                            f"MambaSpec dtypes={mspec.dtypes[:2]}"
                        )
                    gdn_state_len = hdr.gdn_dconv - 1
                    gdn_allowed_lens = (
                        {gdn_state_len, gdn_state_len + num_spec}
                        if num_spec > 0
                        else {gdn_state_len}
                    )
                    if tp_size > 1 and not getattr(mspec, "tp_replicated", False):
                        if hdr.gdn_c % tp_size != 0:
                            raise MongrelKVCodecError(
                                f"MHSP GDN layer {row.layer_id} gdn_c={hdr.gdn_c} "
                                f"not divisible by tp_size={tp_size}"
                            )
                        expected_local_c = hdr.gdn_c // tp_size
                    else:
                        expected_local_c = hdr.gdn_c
                    gdn_conv_sh = mspec.shapes[0]
                    if len(gdn_conv_sh) != 2 or not (
                        (
                            gdn_conv_sh[0] in gdn_allowed_lens
                            and gdn_conv_sh[1] == expected_local_c
                        )
                        or (
                            gdn_conv_sh[1] in gdn_allowed_lens
                            and gdn_conv_sh[0] == expected_local_c
                        )
                    ):
                        raise MongrelKVCodecError(
                            f"MHSP GDN layer {row.layer_id} conv shape "
                            f"({gdn_state_len}, {expected_local_c}) mismatches "
                            f"model MambaSpec shapes={mspec.shapes} "
                            f"(num_spec={num_spec})"
                        )
                    covered_gdn_names.add(binding.layer_name)
                    loaded_groups.add(binding.group_id)
                elif row.layer_type == MHSP_LAYER_TYPE_MTP:
                    if spec_enabled:
                        raise MongrelKVCodecError(
                            f"MHSP explicit MTP layer {row.layer_id} is "
                            "unsupported with speculative decoding (fail closed)"
                        )
                    # MTP layer row is optional in serving KVCacheConfig (spec §4.2.7).
                    mtp_b = self._resolve_attention_binding(row.layer_id)
                    if mtp_b is not None:
                        if not (row.presence & MHSP_PRESENCE_KV):
                            raise MongrelKVCodecError(
                                f"MHSP MTP layer {row.layer_id} missing KV payload"
                            )
                        covered_attn_names.add(mtp_b.layer_name)
                        loaded_groups.add(mtp_b.group_id)

            # Fail closed if the model has uncovered QSA or GDN layers!
            all_attn_names = {b.layer_name for b in self._all_full_attention_bindings()}
            all_gdn_names = {b.layer_name for b in self._all_mamba_bindings()}
            missing_attn = sorted(all_attn_names - covered_attn_names)
            missing_gdn = sorted(all_gdn_names - covered_gdn_names)
            if missing_attn or missing_gdn:
                raise MongrelKVCodecError(
                    f"MHSP page does not cover all model layers: "
                    f"uncovered attn={missing_attn}, uncovered gdn={missing_gdn}"
                )

            ple_binding = self._resolve_ple_binding()
            if ple_binding is not None:
                if (
                    ple_binding.layer_idx is not None
                    and ple_binding.layer_idx != hdr.ple_index
                ):
                    raise MongrelKVCodecError(
                        f"MHSP ple_index={hdr.ple_index} mismatches model "
                        f"PLE layer {ple_binding.layer_name} "
                        f"(index={ple_binding.layer_idx})"
                    )
                ple_spec = ple_binding.spec
                assert isinstance(ple_spec, MambaSpec)
                ple_state_len = (hdr.ple_conv_k - 1) * hdr.ple_ngram
                ple_dim = hdr.hc * hdr.hidden
                allowed_ple_lens = (
                    {ple_state_len, ple_state_len + num_spec}
                    if num_spec > 0
                    else {ple_state_len}
                )
                if (
                    not ple_spec.shapes
                    or len(ple_spec.shapes[0]) != 2
                    or not (
                        (
                            ple_spec.shapes[0][0] in allowed_ple_lens
                            and ple_spec.shapes[0][1] == ple_dim
                        )
                        or (
                            ple_spec.shapes[0][1] in allowed_ple_lens
                            and ple_spec.shapes[0][0] == ple_dim
                        )
                    )
                ):
                    raise MongrelKVCodecError(
                        f"MHSP ple_conv shape ({ple_state_len}, {ple_dim}) "
                        f"mismatches model PLE MambaSpec shapes={ple_spec.shapes} "
                        f"(num_spec={num_spec})"
                    )
                loaded_groups.add(ple_binding.group_id)
            return loaded_groups

        if isinstance(page, CascadeStatePage):
            if pos_offset != 0:
                raise MongrelKVCodecError(
                    f"CHSP recurrent-state pages require pos_offset=0 "
                    f"(got pos_offset={pos_offset})"
                )
            if self._default_rope_style == "none" and page.header.rope_dim != 0:
                raise MongrelKVCodecError(
                    f"CHSP rope_dim={page.header.rope_dim} rejected by pure-NoPE "
                    "model (expected rope_dim=0)"
                )
            mamba_bindings, attn_bindings = self._resolve_cascade_bindings(page)
            for b in mamba_bindings:
                mspec = b.spec
                assert isinstance(mspec, MambaSpec)
                if len(mspec.shapes) not in (2, 6):
                    raise MongrelKVCodecError(
                        f"CHSP Mamba layer {b.layer_name} unsupported state count "
                        f"{len(mspec.shapes)}"
                    )
                if spec_enabled and len(mspec.shapes) == 6:
                    raise MongrelKVCodecError(
                        f"CHSP Mamba layer {b.layer_name} ReplaySSM 6-state "
                        "layout is unsupported with speculative decoding (fail closed)"
                    )
                if (
                    mspec.dtypes[0] not in _FLOATING_CACHE_DTYPES
                    or mspec.dtypes[1] not in _FLOATING_CACHE_DTYPES
                ):
                    raise MongrelKVCodecError(
                        f"CHSP Mamba layer {b.layer_name} unsupported non-float "
                        f"dtypes={mspec.dtypes[:2]}"
                    )
                loaded_groups.add(b.group_id)
            for b in attn_bindings:
                spec = b.spec
                assert isinstance(spec, AttentionSpec)
                if _is_quantized_attn_spec(spec) or (
                    spec.dtype not in _FLOATING_CACHE_DTYPES
                ):
                    raise MongrelKVCodecError(
                        f"CHSP Attention layer {b.layer_name} unsupported KV dtype "
                        f"{spec.dtype}"
                    )
                if page.header.n_kv_heads not in (
                    spec.num_kv_heads,
                    spec.num_kv_heads * tp_size,
                ):
                    raise MongrelKVCodecError(
                        f"CHSP layer {b.layer_name} n_kv_heads mismatch"
                    )
                if (
                    page.header.head_dim != spec.head_size
                    or page.header.head_dim != spec.head_size_v
                ):
                    raise MongrelKVCodecError(
                        f"CHSP layer {b.layer_name} head_dim mismatch"
                    )
                loaded_groups.add(b.group_id)
            return loaded_groups

        raise MongrelKVCodecError(f"Unsupported parsed page type: {type(page)}")

    def _is_speculative_decoding_enabled(self) -> bool:
        return getattr(self._vllm_config, "speculative_config", None) is not None

    def _speculative_num_tokens(self) -> int:
        sc = getattr(self._vllm_config, "speculative_config", None)
        if sc is None:
            return 0
        raw = getattr(sc, "num_speculative_tokens", None)
        if type(raw) is int and raw > 0:
            return raw
        return 0

    def _validate_draft_layer_bindings(self) -> None:
        """Fail closed on unsupported or KV-sharing draft layer layouts."""
        for binding in self._draft_layer_bindings.values():
            if binding.layer_name in self._layer_bindings:
                raise MongrelKVCodecError(
                    f"Draft layer {binding.layer_name!r} conflicts with target "
                    "layer bindings (fail closed)"
                )
            if binding.is_kv_sharing_alias:
                raise MongrelKVCodecError(
                    f"Draft layer {binding.layer_name!r} shares KV cache with a "
                    "target layer, which is unsupported with MongrelKV (fail closed)"
                )
            if (
                self._tensor_owned_layer_names
                and binding.layer_name not in self._tensor_owned_layer_names
            ):
                raise MongrelKVCodecError(
                    f"Draft layer {binding.layer_name!r} does not own independent "
                    "KV cache tensor storage (fail closed)"
                )
            if binding.is_mamba or isinstance(binding.spec, MambaSpec):
                raise MongrelKVCodecError(
                    f"Draft layer {binding.layer_name!r} uses Mamba/recurrent "
                    "state, which is unsupported with MongrelKV (fail closed)"
                )
            if not isinstance(binding.spec, AttentionSpec):
                raise MongrelKVCodecError(
                    f"Draft layer {binding.layer_name!r} has unsupported spec "
                    f"{type(binding.spec).__name__} (fail closed)"
                )
            if binding.indexer_kind == "unknown":
                raise MongrelKVCodecError(
                    f"Draft layer {binding.layer_name!r} has unsupported unknown "
                    "indexer cache layout (fail closed)"
                )
            if _is_quantized_attn_spec(binding.spec):
                raise MongrelKVCodecError(
                    f"Draft layer {binding.layer_name!r} uses packed "
                    f"kv_quant_mode={getattr(binding.spec, 'kv_quant_mode', None)!r} "
                    "(fail closed)"
                )
            if binding.indexer_kind == "compressed":
                if (
                    not isinstance(binding.spec, MLAAttentionSpec)
                    or binding.spec.dtype not in _INDEXER_COMPRESSED_DTYPES
                ):
                    raise MongrelKVCodecError(
                        f"Draft compressed indexer {binding.layer_name!r} has "
                        f"unsupported spec/dtype {binding.spec.dtype} (fail closed)"
                    )
            elif binding.spec.dtype not in _FLOATING_CACHE_DTYPES:
                raise MongrelKVCodecError(
                    f"Draft layer {binding.layer_name!r} has unsupported "
                    f"non-floating KV cache dtype {binding.spec.dtype} (fail closed)"
                )

    def _resolve_draft_mtp_bindings(
        self,
    ) -> tuple[_LayerBinding, _LayerBinding | None, _LayerBinding | None] | None:
        """Return ``(attn_binding, raw_idx_binding, comp_idx_binding)`` for a
        single-module MTP draft model, or ``None`` for non-MTP / multi-layer
        draft topologies."""
        sc = getattr(self._vllm_config, "speculative_config", None)
        if sc is None or not self._draft_layer_bindings:
            return None
        method = str(getattr(sc, "method", "") or "").strip().lower()
        if method not in ("mtp", "qwen4_exp_mtp"):
            return None
        attn_bs: list[_LayerBinding] = []
        raw_bs: list[_LayerBinding] = []
        comp_bs: list[_LayerBinding] = []
        for b in self._draft_layer_bindings.values():
            if b.indexer_kind == "raw":
                raw_bs.append(b)
            elif b.indexer_kind == "compressed":
                comp_bs.append(b)
            elif (
                b.indexer_kind is None
                and isinstance(b.spec, AttentionSpec)
                and not b.is_sliding_window
            ):
                attn_bs.append(b)
            else:
                return None
        if len(attn_bs) != 1 or len(raw_bs) != len(comp_bs) or len(raw_bs) > 1:
            return None
        return (
            attn_bs[0],
            raw_bs[0] if raw_bs else None,
            comp_bs[0] if comp_bs else None,
        )

    def _check_supported_execution_topology(self) -> None:
        """Fail closed on unsupported speculative-decoding methods/layouts or
        context parallelism (DCP/PCP > 1).

        Verified speculative allowlist:
        - Single-module non-Gemma4 MTP (``method in ('mtp', 'qwen4_exp_mtp')``,
          exact ``MTPSpeculatorConfig`` when resolved).
        - DFlash / DFlash2 (``method == 'dflash'``, exact
          ``DFlashSpeculatorConfig`` or ``DFlash2SpeculatorConfig`` when
          resolved, validated trained ``block_size == num_query_tokens``).
        """
        pc = getattr(self._vllm_config, "parallel_config", None)
        target_tp = 1
        if pc is not None:
            dcp = int(getattr(pc, "decode_context_parallel_size", 1) or 1)
            pcp = int(getattr(pc, "prefill_context_parallel_size", 1) or 1)
            max_dcp = int(getattr(pc, "max_dcp_size", dcp) or dcp)
            target_tp = int(getattr(pc, "tensor_parallel_size", 1) or 1)
            if dcp > 1 or pcp > 1 or max_dcp > 1:
                raise MongrelKVCodecError(
                    "MongrelKV does not support context parallelism "
                    f"(dcp_size={dcp}, pcp_size={pcp}, max_dcp={max_dcp}; fail closed)"
                )

        sc = getattr(self._vllm_config, "speculative_config", None)
        if sc is None:
            return

        attn_cfg = getattr(self._vllm_config, "attention_config", None)
        if getattr(attn_cfg, "hisparse_config", None) is not None:
            raise MongrelKVCodecError(
                "MongrelKV does not support HiSparse with speculative decoding "
                "(fail closed)"
            )
        cache_cfg = getattr(self._vllm_config, "cache_config", None)
        if bool(getattr(cache_cfg, "use_replayssm", False)):
            raise MongrelKVCodecError(
                "MongrelKV does not support ReplaySSM with speculative decoding "
                "(fail closed)"
            )
        for b in self._layer_bindings.values():
            if isinstance(b.spec, MambaSpec) and len(b.spec.shapes) == 6:
                raise MongrelKVCodecError(
                    f"MongrelKV does not support ReplaySSM layer {b.layer_name!r} "
                    "with speculative decoding (fail closed)"
                )

        if getattr(sc, "custom_method", None):
            raise MongrelKVCodecError(
                "MongrelKV does not support custom speculative decoding method "
                f"{getattr(sc, 'custom_method', None)!r} (fail closed)"
            )

        raw_method = getattr(sc, "method", None)
        method = (
            str(raw_method).strip().lower() if isinstance(raw_method, str) else None
        )
        if method not in _SUPPORTED_SPECULATIVE_METHODS:
            raise MongrelKVCodecError(
                "MongrelKV does not support speculative decoding "
                f"method={raw_method!r} (verified allowlist: mtp, dflash; fail closed)"
            )

        num_spec = getattr(sc, "num_speculative_tokens", None)
        if type(num_spec) is not int or num_spec <= 0:
            raise MongrelKVCodecError(
                "MongrelKV speculative decoding requires a positive integer "
                f"num_speculative_tokens, got {num_spec!r} (fail closed)"
            )

        rej = getattr(sc, "rejection_sample_method", "standard")
        if rej is not None and str(rej).strip().lower() != "standard":
            raise MongrelKVCodecError(
                "MongrelKV speculative decoding requires "
                f"rejection_sample_method='standard', got {rej!r} (fail closed)"
            )

        if bool(getattr(sc, "prefill_context_kv_only", False)):
            raise MongrelKVCodecError(
                "MongrelKV does not support speculative prefill_context_kv_only=True "
                "(fail closed)"
            )
        if bool(getattr(sc, "prefill_skip_draft_verification", False)):
            raise MongrelKVCodecError(
                "MongrelKV does not support speculative "
                "prefill_skip_draft_verification=True (fail closed)"
            )
        if getattr(sc, "target_lm_head_quantization", None) is not None:
            raise MongrelKVCodecError(
                "MongrelKV does not support speculative target_lm_head_quantization "
                "(fail closed)"
            )

        draft_dcp = getattr(sc, "draft_decode_context_parallel_size", None)
        if draft_dcp is not None and int(draft_dcp) > 1:
            raise MongrelKVCodecError(
                "MongrelKV does not support draft context parallelism "
                f"(draft_dcp={draft_dcp}; fail closed)"
            )
        draft_tp = getattr(sc, "draft_tensor_parallel_size", None)
        if draft_tp is not None and int(draft_tp) != target_tp:
            raise MongrelKVCodecError(
                f"MongrelKV speculative decoding requires draft_tensor_parallel_size "
                f"({draft_tp}) == target tensor_parallel_size ({target_tp}; "
                "fail closed)"
            )

        draft_kv_dtype = getattr(sc, "kv_cache_dtype", None)
        if draft_kv_dtype is not None:
            if isinstance(draft_kv_dtype, torch.dtype):
                if draft_kv_dtype not in _FLOATING_CACHE_DTYPES:
                    raise MongrelKVCodecError(
                        "MongrelKV speculative decoding rejects non-floating draft "
                        f"kv_cache_dtype={draft_kv_dtype} (fail closed)"
                    )
            elif str(draft_kv_dtype).strip().lower() not in (
                _SUPPORTED_DRAFT_KV_CACHE_DTYPES
            ):
                raise MongrelKVCodecError(
                    "MongrelKV speculative decoding rejects quantized/unsupported "
                    f"draft kv_cache_dtype={draft_kv_dtype!r} (fail closed)"
                )

        draft_mc = getattr(sc, "draft_model_config", None)
        draft_hf = (
            getattr(draft_mc, "hf_config", None) if draft_mc is not None else None
        )
        draft_archs: set[str] = set()
        if draft_mc is not None:
            for a in getattr(draft_mc, "architectures", ()) or ():
                draft_archs.add(str(a))
        if draft_hf is not None:
            for a in getattr(draft_hf, "architectures", ()) or ():
                draft_archs.add(str(a))
        forbidden_archs = sorted(draft_archs & _FORBIDDEN_DRAFT_ARCHITECTURES)
        if forbidden_archs:
            raise MongrelKVCodecError(
                "MongrelKV does not support speculative draft architecture(s) "
                f"{forbidden_archs} (fail closed)"
            )
        draft_model_type = (
            str(getattr(draft_hf, "model_type", "") or "").strip().lower()
            if draft_hf is not None
            else ""
        )
        if draft_model_type in _FORBIDDEN_DRAFT_MODEL_TYPES:
            raise MongrelKVCodecError(
                "MongrelKV does not support speculative draft model_type="
                f"{draft_model_type!r} (fail closed)"
            )

        try:
            spec_cfg_obj = getattr(sc, "speculator_config", None)
        except Exception as exc:
            raise MongrelKVCodecError(
                "MongrelKV failed to resolve speculative speculator_config "
                f"(fail closed): {exc}"
            ) from exc
        if spec_cfg_obj is None:
            raise MongrelKVCodecError(
                "MongrelKV requires a resolved speculative speculator_config "
                "(got None; fail closed)"
            )

        from vllm.v1.worker.gpu.spec_decode.dflash.config import (
            DFlashSpeculatorConfig,
        )
        from vllm.v1.worker.gpu.spec_decode.dflash2.config import (
            DFlash2SpeculatorConfig,
        )
        from vllm.v1.worker.gpu.spec_decode.mtp.config import (
            MTPSpeculatorConfig,
        )

        if method in ("mtp", "qwen4_exp_mtp"):
            if any("gemma4" in a.lower() for a in draft_archs):
                raise MongrelKVCodecError(
                    "MongrelKV does not support Gemma4 MTP speculative decoding "
                    "(shared target KV aliases; fail closed)"
                )
            use_multi_fn = getattr(sc, "use_multi_module_mtp", None)
            if callable(use_multi_fn):
                try:
                    is_multi = bool(use_multi_fn())
                except Exception as exc:
                    raise MongrelKVCodecError(
                        "MongrelKV failed to evaluate speculative "
                        f"use_multi_module_mtp (fail closed): {exc}"
                    ) from exc
                if is_multi:
                    raise MongrelKVCodecError(
                        "MongrelKV does not support MultiModuleMTPSpeculator "
                        "(fail closed)"
                    )
            if type(spec_cfg_obj) is not MTPSpeculatorConfig:
                raise MongrelKVCodecError(
                    "MongrelKV does not support speculative MTP config "
                    f"{type(spec_cfg_obj)!r} (exact MTPSpeculatorConfig is "
                    "required; fail closed)"
                )
        elif method == "dflash":
            if type(spec_cfg_obj) not in (
                DFlashSpeculatorConfig,
                DFlash2SpeculatorConfig,
            ):
                raise MongrelKVCodecError(
                    "MongrelKV does not support derived/unsupported DFlash "
                    f"speculative config {type(spec_cfg_obj)!r} (exact "
                    "DFlashSpeculatorConfig or DFlash2SpeculatorConfig is "
                    "required; fail closed)"
                )
            if draft_hf is None:
                raise MongrelKVCodecError(
                    "DFlash speculative decoding requires a resolved "
                    "draft_model_config.hf_config with trained block_size "
                    "(fail closed)"
                )
            dflash_cfg = getattr(draft_hf, "dflash_config", None)
            trained_bs: Any = None
            if isinstance(dflash_cfg, Mapping):
                trained_bs = dflash_cfg.get("block_size")
            elif dflash_cfg is not None:
                trained_bs = getattr(dflash_cfg, "block_size", None)
            if trained_bs is None:
                trained_bs = getattr(draft_hf, "block_size", None)
            if (
                trained_bs is None
                or isinstance(trained_bs, bool)
                or not isinstance(trained_bs, int)
                or trained_bs <= 0
            ):
                raise MongrelKVCodecError(
                    "DFlash draft config missing or invalid trained "
                    f"block_size={trained_bs!r} (fail closed)"
                )
            try:
                num_query_tokens = int(spec_cfg_obj.num_query_tokens)
            except Exception as exc:
                raise MongrelKVCodecError(
                    "DFlash speculative config failed to resolve "
                    f"num_query_tokens (fail closed): {exc}"
                ) from exc
            if num_query_tokens != trained_bs:
                raise MongrelKVCodecError(
                    "DFlash speculative config mismatch: trained "
                    f"block_size={trained_bs} != num_query_tokens="
                    f"{num_query_tokens} (num_speculative_tokens={num_spec}; "
                    "fail closed)"
                )

        self._validate_draft_layer_bindings()

    def _compute_model_geometry_fingerprint(self) -> str:
        """Compute a compact deterministic fingerprint over model KV-cache
        layer geometry and connector scope rules for path-metadata keying."""
        rows: list[Any] = [
            ("strict_bolt_geometry", self._strict_bolt_geometry),
            ("allow_partial_global_scopes", self._allow_partial_global_scopes),
            ("hash_block_size", self._hash_block_size),
            ("num_spec", self._speculative_num_tokens()),
        ]
        for tag, mapping in (
            ("target", self._layer_bindings),
            ("draft", self._draft_layer_bindings),
        ):
            for lname in sorted(mapping.keys()):
                b = mapping[lname]
                spec = b.spec
                spec_desc: tuple[Any, ...]
                if isinstance(spec, AttentionSpec):
                    spec_desc = (
                        type(spec).__name__,
                        int(spec.num_kv_heads),
                        int(spec.head_size),
                        int(spec.head_size_v),
                        str(spec.dtype),
                    )
                elif isinstance(spec, MambaSpec):
                    spec_desc = (
                        type(spec).__name__,
                        tuple(tuple(int(d) for d in sh) for sh in spec.shapes),
                        tuple(str(dt) for dt in spec.dtypes),
                    )
                else:
                    spec_desc = (type(spec).__name__,)
                rows.append(
                    (
                        tag,
                        lname,
                        b.group_id,
                        b.layer_idx,
                        b.group_block_size,
                        b.is_sliding_window,
                        b.is_mamba,
                        b.indexer_kind,
                        spec_desc,
                    )
                )
        payload = json.dumps(rows, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:32]

    def invalidate_immutable_page_cache(self) -> None:
        """Invalidate all registered immutable and stat-verified path
        snapshots and bump the cache generation counter."""
        self._immutable_cache_generation += 1
        self._immutable_path_cache.clear()
        self._stat_path_cache.clear()
        self._scheduler_digest_cache.clear()

    def _build_verified_page_summary(
        self,
        page: ParsedMongrelPage,
        manifest: Mapping[str, Any] | None,
        loaded_groups: set[int],
    ) -> _VerifiedPageSummary:
        if isinstance(page, MkkvPage):
            magic = MONGREL_KV_MAGIC
            n_tokens = page.n_tokens
            mkkv_layer_ids: tuple[int, ...] | None = page.layer_ids
            mkkv_has_local = page.has_local_layers
            cov_names = {
                b.layer_name
                for layer in page.layers
                if (b := self._resolve_attention_binding(layer.layer_id)) is not None
                and not b.is_sliding_window
            }
            complete_global = not self._find_missing_owning_global_layers(
                cov_names, set()
            )
            tok_hist_le32: bytes | None = None
        elif isinstance(page, Qwen4StatePage):
            magic = page.envelope.magic
            n_tokens = page.envelope.n_pos
            mkkv_layer_ids = None
            mkkv_has_local = False
            complete_global = False
            tok_hist_le32 = np.ascontiguousarray(page.tok_hist, dtype="<i4").tobytes()
        else:
            magic = page.envelope.magic
            n_tokens = page.envelope.n_pos
            mkkv_layer_ids = None
            mkkv_has_local = False
            complete_global = False
            tok_hist_le32 = None

        m_origin = 0
        m_sys: str | None = None
        m_bfp: str | None = None
        m_pscope: tuple[int, int] | None = None
        m_pg: int | None = None
        m_tg: int | None = None
        m_vf: int | None = None
        m_vt: int | None = None
        m_has_chk = False
        if manifest is not None:
            orig_val = manifest.get("captured_token_origin")
            if orig_val is not None:
                if type(orig_val) is not int or orig_val < 0:
                    raise MongrelKVCodecError(
                        f"Invalid captured_token_origin={orig_val!r}"
                    )
                m_origin = orig_val
            raw_sys = manifest.get("system_prompt_sha256")
            if isinstance(raw_sys, str) and raw_sys.strip():
                m_sys = _normalize_hex_digest(raw_sys, "manifest.system_prompt_sha256")
            raw_bfp = manifest.get("base_fingerprint")
            if isinstance(raw_bfp, Mapping):
                vo = raw_bfp.get("vo_basis_sha256")
                if isinstance(vo, str) and vo.strip():
                    m_bfp = _normalize_hex_digest(
                        vo, "manifest.base_fingerprint.vo_basis_sha256"
                    )
            ps = manifest.get("principal_scope")
            if isinstance(ps, (list, tuple)) and len(ps) == 2:
                m_pscope = (int(ps[0]), int(ps[1]))
            if manifest.get("policy_generation") is not None:
                m_pg = int(manifest["policy_generation"])
            if manifest.get("transaction_generation") is not None:
                m_tg = int(manifest["transaction_generation"])
            if manifest.get("valid_from_ts") is not None:
                m_vf = int(manifest["valid_from_ts"])
            if manifest.get("valid_to_ts") is not None:
                m_vt = int(manifest["valid_to_ts"])
            chk = manifest.get("checksum", "")
            m_has_chk = isinstance(chk, str) and bool(chk.strip())

        est_bytes = 512 + (len(tok_hist_le32) if tok_hist_le32 else 0)
        return _VerifiedPageSummary(
            magic=magic,
            n_tokens=n_tokens,
            mkkv_layer_ids=mkkv_layer_ids,
            mkkv_has_local_layers=mkkv_has_local,
            is_complete_global_coverage=complete_global,
            loaded_groups=frozenset(loaded_groups),
            has_manifest=(manifest is not None),
            manifest_has_checksum=m_has_chk,
            manifest_captured_token_origin=m_origin,
            manifest_system_prompt_sha256=m_sys,
            manifest_base_fingerprint=m_bfp,
            manifest_principal_scope=m_pscope,
            manifest_policy_generation=m_pg,
            manifest_transaction_generation=m_tg,
            manifest_valid_from_ts=m_vf,
            manifest_valid_to_ts=m_vt,
            mhsp_tok_hist_le32=tok_hist_le32,
            estimated_bytes=est_bytes,
        )

    def _verify_summary_request_constraints(
        self,
        summary: _VerifiedPageSummary,
        *,
        blob_sha: str,
        blob_crc: int,
        request_system_prompt_sha256: str | None,
        request_base_fingerprint: str | None,
        request_crc32: int | str | None,
        request_sha256: str | None,
        effective_system_prompt: str | None,
    ) -> None:
        """Re-enforce all per-request cryptographic pins, provenance overrides,
        and authorization/temporal bounds on a cached ``_VerifiedPageSummary``."""
        policy = self._security_policy
        checked_any = (
            summary.manifest_has_checksum
            or policy.expected_crc32 is not None
            or policy.expected_sha256 is not None
        )
        if request_crc32 is not None:
            want_c = parse_crc32(request_crc32)
            if not hmac.compare_digest(
                format_crc32_hex(blob_crc), format_crc32_hex(want_c)
            ):
                raise MongrelKVSecurityError(
                    f"MongrelKV CRC32 mismatch: got 0x{blob_crc:08x}, "
                    f"expected 0x{want_c:08x}"
                )
            checked_any = True
        if request_sha256 is not None:
            want_s = _normalize_hex_digest(request_sha256, "request.sha256")
            if not hmac.compare_digest(blob_sha, want_s):
                raise MongrelKVSecurityError("MongrelKV request SHA-256 mismatch")
            checked_any = True
        if policy.require_checksum and not checked_any:
            raise MongrelKVSecurityError(
                "MongrelKV checksum/CRC32 verification required but none was provided"
            )

        # Re-check authorization & temporal validity on every admission.
        if policy.expected_principal_scope is not None and (
            not summary.has_manifest
            or summary.manifest_principal_scope
            != tuple(policy.expected_principal_scope)
        ):
            raise MongrelKVSecurityError(
                f"Manifest principal_scope {summary.manifest_principal_scope!r} "
                "does not match authorized scope "
                f"{policy.expected_principal_scope!r}"
            )
        if policy.min_policy_generation is not None and (
            not summary.has_manifest
            or summary.manifest_policy_generation is None
            or summary.manifest_policy_generation < policy.min_policy_generation
        ):
            raise MongrelKVSecurityError(
                f"Manifest policy_generation {summary.manifest_policy_generation} "
                f"< required {policy.min_policy_generation}"
            )
        if policy.min_transaction_generation is not None and (
            not summary.has_manifest
            or summary.manifest_transaction_generation is None
            or summary.manifest_transaction_generation
            < policy.min_transaction_generation
        ):
            raise MongrelKVSecurityError(
                "Manifest transaction_generation "
                f"{summary.manifest_transaction_generation} "
                f"< required {policy.min_transaction_generation}"
            )
        if policy.current_unix_ts is not None:
            if (
                not summary.has_manifest
                or summary.manifest_valid_from_ts is None
                or summary.manifest_valid_to_ts is None
            ):
                raise MongrelKVSecurityError(
                    "Manifest required for temporal validity check (fail closed)"
                )
            vf = summary.manifest_valid_from_ts
            vt = summary.manifest_valid_to_ts
            if policy.current_unix_ts < vf or (vt > 0 and policy.current_unix_ts > vt):
                raise MongrelKVSecurityError(
                    f"Manifest validity window [{vf}, {vt}] excludes timestamp "
                    f"{policy.current_unix_ts}"
                )

        pol_sys_norm = (
            _normalize_hex_digest(
                policy.expected_system_prompt_sha256,
                "policy.expected_system_prompt_sha256",
            )
            if policy.expected_system_prompt_sha256 is not None
            else None
        )
        req_sys_norm = (
            _normalize_hex_digest(
                request_system_prompt_sha256, "request.system_prompt_sha256"
            )
            if request_system_prompt_sha256 is not None
            else None
        )
        if (
            pol_sys_norm is not None
            or policy.require_system_prompt_sha256
            or req_sys_norm is not None
        ):
            if summary.manifest_system_prompt_sha256 is None:
                raise MongrelKVSecurityError(
                    "Missing required system_prompt_sha256 in page manifest "
                    "(fail closed)"
                )
            if pol_sys_norm is not None and not hmac.compare_digest(
                summary.manifest_system_prompt_sha256, pol_sys_norm
            ):
                raise MongrelKVSecurityError("MongrelKV system_prompt_sha256 mismatch")
            if req_sys_norm is not None and not hmac.compare_digest(
                summary.manifest_system_prompt_sha256, req_sys_norm
            ):
                raise MongrelKVSecurityError(
                    "Request system_prompt_sha256 conflicts with page manifest"
                )
        if effective_system_prompt is not None:
            eff_sha = compute_system_prompt_sha256(effective_system_prompt)
            if pol_sys_norm is not None and not hmac.compare_digest(
                eff_sha, pol_sys_norm
            ):
                raise MongrelKVSecurityError(
                    "Effective system prompt SHA-256 mismatches policy"
                )
            if (
                summary.manifest_system_prompt_sha256 is not None
                and not hmac.compare_digest(
                    eff_sha, summary.manifest_system_prompt_sha256
                )
            ):
                raise MongrelKVSecurityError(
                    "Effective system prompt SHA-256 mismatches page manifest"
                )

        pol_base_norm = (
            _normalize_hex_digest(
                policy.expected_base_fingerprint, "policy.expected_base_fingerprint"
            )
            if policy.expected_base_fingerprint is not None
            else None
        )
        req_base_norm = (
            _normalize_hex_digest(request_base_fingerprint, "request.base_fingerprint")
            if request_base_fingerprint is not None
            else None
        )
        if (
            pol_base_norm is not None
            or policy.require_base_fingerprint
            or req_base_norm is not None
        ):
            if summary.manifest_base_fingerprint is None:
                raise MongrelKVSecurityError(
                    "Missing required base_fingerprint in page manifest (fail closed)"
                )
            if pol_base_norm is not None and not hmac.compare_digest(
                summary.manifest_base_fingerprint, pol_base_norm
            ):
                raise MongrelKVSecurityError("MongrelKV base_fingerprint mismatch")
            if req_base_norm is not None and not hmac.compare_digest(
                summary.manifest_base_fingerprint, req_base_norm
            ):
                raise MongrelKVSecurityError(
                    "Request base_fingerprint conflicts with page manifest"
                )

    def _prepare_request_plan(self, request: Request) -> _PreparedRequestPlan:
        params = request.kv_transfer_params
        assert isinstance(params, Mapping)
        self._check_supported_execution_topology()
        _reject_thinking_params(params)
        if getattr(request, "mm_features", None):
            raise MongrelKVSecurityError(
                "MongrelKV rejects multimodal requests (text-only prefix contract)"
            )

        raw_tenant = params.get("tenant_id")
        if raw_tenant is None:
            if self._require_tenant_id:
                raise MongrelKVSecurityError(
                    "Missing required tenant_id in kv_transfer_params"
                )
            tenant_id = "default"
        else:
            tenant_id = validate_safe_identifier(
                str(raw_tenant), max_len=MAX_TENANT_LEN, label="tenant_id"
            )

        pos_offset = params.get("pos_offset", 0)
        if type(pos_offset) is not int or pos_offset < 0:
            raise MongrelKVCodecError(
                f"Invalid pos_offset={pos_offset!r}: must be a non-negative int"
            )
        spec_enabled = self._is_speculative_decoding_enabled()
        if spec_enabled and pos_offset != 0:
            raise MongrelKVCodecError(
                "MongrelKV speculative decoding requires pos_offset=0 "
                f"(got pos_offset={pos_offset}; fail closed)"
            )

        req_sys_sha = params.get("system_prompt_sha256")
        if req_sys_sha is not None and not isinstance(req_sys_sha, str):
            raise MongrelKVSecurityError("system_prompt_sha256 must be a string")
        req_base_fp = params.get("base_fingerprint")
        if req_base_fp is not None and not isinstance(req_base_fp, str):
            raise MongrelKVSecurityError("base_fingerprint must be a string")

        req_crc32 = params.get("crc32", params.get("expected_crc32"))
        req_sha256 = params.get("sha256", params.get("expected_sha256"))
        eff_sys_prompt = params.get("effective_system_prompt")
        if eff_sys_prompt is not None and not isinstance(eff_sys_prompt, str):
            raise MongrelKVSecurityError("effective_system_prompt must be a string")

        rope_style = str(params.get("rope_style", self._default_rope_style))
        rope_dim = int(params.get("rope_dim", self._default_rope_dim))
        rope_base = float(params.get("rope_base", self._default_rope_base))
        freq_scale = float(params.get("freq_scale", self._default_freq_scale))
        raw_ff = params.get("freq_factors")
        freq_factors = tuple(float(x) for x in raw_ff) if raw_ff is not None else None
        has_k_norm_after_rope = bool(
            params.get("has_k_norm_after_rope", self._default_has_k_norm_after_rope)
        )
        ext_factor = float(params.get("ext_factor", self._default_ext_factor))
        gdn_transpose = (
            bool(params["gdn_state_transpose"])
            if "gdn_state_transpose" in params
            and params["gdn_state_transpose"] is not None
            else self._default_gdn_state_transpose
        )

        # Normalize input specs into an ordered list of page entries.
        entries: list[dict[str, Any]] = []
        if "mongrel_kv_pages" in params:
            raw_list = params["mongrel_kv_pages"]
            if not isinstance(raw_list, list) or not raw_list:
                raise MongrelKVCodecError("mongrel_kv_pages must be a non-empty list")
            for item in raw_list:
                if isinstance(item, str):
                    entries.append({"path": item})
                elif isinstance(item, Mapping):
                    entries.append(dict(item))
                else:
                    raise MongrelKVCodecError(
                        "Each mongrel_kv_pages item must be a path string or dict"
                    )
        elif "mongrel_kv_page" in params:
            item = params["mongrel_kv_page"]
            if isinstance(item, str):
                entries.append({"path": item})
            elif isinstance(item, Mapping):
                entries.append(dict(item))
            else:
                raise MongrelKVCodecError(
                    "mongrel_kv_page must be a path string or dict"
                )
        elif "mongrel_kv_handle" in params:
            handle = params["mongrel_kv_handle"]
            if not isinstance(handle, str):
                raise MongrelKVCodecError("mongrel_kv_handle must be a string")
            entries.append({"handle": handle})
        elif "mongrel_kv_b64" in params:
            b64_val = params["mongrel_kv_b64"]
            if not isinstance(b64_val, str):
                raise MongrelKVCodecError("mongrel_kv_b64 must be a base64 string")
            entries.append({"b64": b64_val})
        else:
            raise MongrelKVCodecError("No MongrelKV page source specified")

        page_specs: list[MongrelKVPageLoadSpec] = []
        page_sha256s: list[str] = []
        loaded_groups: set[int] = set()
        cursor = pos_offset
        inline_total = 0
        seen_sys_sha: str | None = None
        seen_base_fp: str | None = None
        seen_mkkv_layer_ids: tuple[int, ...] | None = None
        all_pages_complete_pure_attn_mkkv = bool(self._layer_bindings) and not any(
            b.is_mamba
            or b.is_sliding_window
            or b.is_circular_buffer
            or b.indexer_kind is not None
            for b in self._layer_bindings.values()
        )

        for entry in entries:
            _reject_thinking_params(entry)
            entry_sys = entry.get("system_prompt_sha256", req_sys_sha)
            entry_bfp = entry.get("base_fingerprint", req_base_fp)
            entry_crc = entry.get("crc32", entry.get("expected_crc32", req_crc32))
            entry_sha = entry.get("sha256", entry.get("expected_sha256", req_sha256))

            manifest: dict[str, Any] | None = None
            manifest_path_str: str | None = None
            raw_sidecar: bytes | None = None
            raw_path_str: str | None = None
            source_kind: str
            file_path_str: str | None = None
            inline_blob: bytes | None = None
            blob_sha: str
            blob_crc: int
            summary: _VerifiedPageSummary | None = None
            use_immutable_snap = False
            imm_key: tuple[Any, ...] | None = None
            imm_snap: _ImmutablePathSnapshot | None = None
            stat_key: tuple[Any, ...] | None = None
            stat_meta: _StatVerifiedPathMetadata | None = None
            use_stat_cache = False

            if "path" in entry:
                source_kind = "file"
                raw_entry_path = str(entry["path"])
                exp_manifest_arg = entry.get("manifest_path")
                exp_raw_arg = entry.get("raw_path")
                if self._immutable_page_cache and not self._strict_disk_reverify:
                    use_immutable_snap = True
                    imm_key = (
                        tenant_id,
                        raw_entry_path,
                        str(exp_manifest_arg) if exp_manifest_arg is not None else None,
                        str(exp_raw_arg) if exp_raw_arg is not None else None,
                        self._policy_digest,
                        self._immutable_cache_generation,
                        cursor,
                    )
                    snap = self._immutable_path_cache.get(imm_key)
                    if snap is not None:
                        imm_snap = snap
                        file_path_str = snap.resolved_path
                        manifest_path_str = snap.manifest_path
                        raw_path_str = snap.raw_path
                        blob_sha = snap.sha256
                        blob_crc = snap.crc32
                        summary = snap.summary
                        self._verify_summary_request_constraints(
                            summary,
                            blob_sha=blob_sha,
                            blob_crc=blob_crc,
                            request_system_prompt_sha256=entry_sys,
                            request_base_fingerprint=entry_bfp,
                            request_crc32=entry_crc,
                            request_sha256=entry_sha,
                            effective_system_prompt=eff_sys_prompt,
                        )
                elif (
                    not self._immutable_page_cache
                    and not self._strict_disk_reverify
                    and self._connector_config.stat_path_cache_max_entries > 0
                    and self._connector_config.stat_path_cache_max_bytes > 0
                ):
                    use_stat_cache = True
                    (
                        cur_page_id,
                        cur_resolved_path,
                        cur_m_path,
                        cur_m_id,
                        cur_r_path,
                        cur_r_id,
                    ) = stat_confined_page_bundle(
                        entry["path"],
                        self._allowed_page_dirs,
                        explicit_manifest_path=exp_manifest_arg,
                        explicit_raw_path=exp_raw_arg,
                        max_page_bytes=self._max_page_bytes,
                    )
                    stat_key = (
                        tenant_id,
                        str(cur_resolved_path),
                        self._model_geometry_fingerprint,
                        str(exp_manifest_arg) if exp_manifest_arg is not None else None,
                        str(exp_raw_arg) if exp_raw_arg is not None else None,
                        self._policy_digest,
                        self._immutable_cache_generation,
                        cursor,
                    )
                    cand_meta = self._stat_path_cache.lookup_hit_only(stat_key)
                    if cand_meta is None:
                        with self._stat_telemetry_lock:
                            self._scheduler_stat_misses += 1
                    else:
                        bundle_matched = (
                            cand_meta.file_id == cur_page_id
                            and cand_meta.manifest_path == cur_m_path
                            and cand_meta.manifest_file_id == cur_m_id
                            and cand_meta.raw_path == cur_r_path
                            and cand_meta.raw_file_id == cur_r_id
                        )
                        if not bundle_matched:
                            self._stat_path_cache.delete(stat_key)
                            with self._stat_telemetry_lock:
                                self._scheduler_stat_stale += 1
                        else:
                            now_ns = time.time_ns()
                            settled = (
                                _is_stat_identity_settled(cur_page_id, now_ns)
                                and (
                                    cur_m_id is None
                                    or _is_stat_identity_settled(cur_m_id, now_ns)
                                )
                                and (
                                    cur_r_id is None
                                    or _is_stat_identity_settled(cur_r_id, now_ns)
                                )
                            )
                            if not settled:
                                self._stat_path_cache.delete(stat_key)
                                with self._stat_telemetry_lock:
                                    self._scheduler_stat_misses += 1
                            else:
                                with self._stat_telemetry_lock:
                                    self._scheduler_stat_hits += 1
                                stat_meta = cand_meta
                                file_path_str = cand_meta.resolved_path
                                manifest_path_str = cand_meta.manifest_path
                                raw_path_str = cand_meta.raw_path
                                blob_sha = cand_meta.sha256
                                blob_crc = cand_meta.crc32
                                summary = cand_meta.summary
                                self._verify_summary_request_constraints(
                                    summary,
                                    blob_sha=blob_sha,
                                    blob_crc=blob_crc,
                                    request_system_prompt_sha256=entry_sys,
                                    request_base_fingerprint=entry_bfp,
                                    request_crc32=entry_crc,
                                    request_sha256=entry_sha,
                                    effective_system_prompt=eff_sys_prompt,
                                )
                if summary is None:
                    bundle_stat_box: list[FileStatIdentity | None] = []
                    with self._read_buf_pool.lease(tenant_id) as read_lease:
                        blob_local: bytes | bytearray | memoryview | None = None
                        page_local: ParsedMongrelPage | None = None
                        try:
                            (
                                blob_local,
                                resolved_path,
                                manifest,
                                manifest_path_str,
                                raw_sidecar,
                                raw_path_str,
                            ) = read_confined_page_bundle(
                                entry["path"],
                                self._allowed_page_dirs,
                                explicit_manifest_path=exp_manifest_arg,
                                explicit_raw_path=exp_raw_arg,
                                max_page_bytes=self._max_page_bytes,
                                scratch_buf=read_lease.buf,
                                stat_out=bundle_stat_box if use_stat_cache else None,
                            )
                            read_lease.record(blob_local)
                            file_path_str = str(resolved_path)
                            if self._require_manifest and manifest is None:
                                raise MongrelKVSecurityError(
                                    "MongrelKV manifest required by policy but absent"
                                )
                            blob_sha = compute_sha256_hex(blob_local)
                            blob_crc = compute_crc32(blob_local)
                            manifest_sha = _compute_manifest_digest(manifest)
                            raw_sha = (
                                compute_sha256_hex(raw_sidecar)
                                if raw_sidecar is not None
                                else ""
                            )
                            digest_key = (
                                "digest",
                                blob_sha,
                                blob_crc,
                                manifest_sha,
                                raw_sha,
                                self._policy_digest,
                                self._strict_bolt_geometry,
                                self._allow_partial_global_scopes,
                                cursor,
                            )
                            cached_summary = self._scheduler_digest_cache.get(
                                digest_key
                            )
                            if cached_summary is not None:
                                summary = cached_summary
                                self._verify_summary_request_constraints(
                                    summary,
                                    blob_sha=blob_sha,
                                    blob_crc=blob_crc,
                                    request_system_prompt_sha256=entry_sys,
                                    request_base_fingerprint=entry_bfp,
                                    request_crc32=entry_crc,
                                    request_sha256=entry_sha,
                                    effective_system_prompt=eff_sys_prompt,
                                )
                            else:
                                # Header/framing/tok_hist-only decode: zero CPU
                                # FP32/int8 tensor dequantization on scheduler
                                # admission.
                                page_local = decode_any_page_metadata(
                                    blob_local,
                                    strict_bolt_geometry=self._strict_bolt_geometry,
                                    max_blob_bytes=self._max_page_bytes,
                                    max_decoded_bytes=self._max_decoded_bytes,
                                )
                                verify_page_security(
                                    blob_local,
                                    page_local,
                                    self._security_policy,
                                    manifest=manifest,
                                    raw_sidecar_bytes=raw_sidecar,
                                    request_system_prompt_sha256=entry_sys,
                                    request_base_fingerprint=entry_bfp,
                                    request_crc32=entry_crc,
                                    request_sha256=entry_sha,
                                    effective_system_prompt=eff_sys_prompt,
                                    precomputed_sha256=blob_sha,
                                    precomputed_crc32=blob_crc,
                                )
                                if (
                                    isinstance(page_local, MkkvPage)
                                    and seen_mkkv_layer_ids is not None
                                    and page_local.layer_ids != seen_mkkv_layer_ids
                                ):
                                    raise MongrelKVCodecError(
                                        "Multi-page MKKV request mixes mismatched "
                                        f"layer_ids ({page_local.layer_ids} != "
                                        f"{seen_mkkv_layer_ids})"
                                    )
                                page_groups = (
                                    self._validate_page_compatibility_with_config(
                                        page_local, pos_offset=cursor
                                    )
                                )
                                summary = self._build_verified_page_summary(
                                    page_local, manifest, page_groups
                                )
                                self._scheduler_digest_cache.put(
                                    digest_key, summary, summary.estimated_bytes
                                )
                        finally:
                            page_local = None
                            blob_local = None
                    if imm_key is not None:
                        snap_bytes = summary.estimated_bytes + 256
                        imm_snap = _ImmutablePathSnapshot(
                            resolved_path=file_path_str,
                            manifest_path=manifest_path_str,
                            raw_path=raw_path_str,
                            sha256=blob_sha,
                            crc32=blob_crc,
                            manifest_sha256=manifest_sha,
                            raw_sha256=raw_sha,
                            summary=summary,
                            estimated_bytes=snap_bytes,
                        )
                        self._immutable_path_cache.put(imm_key, imm_snap, snap_bytes)
                    elif use_stat_cache and stat_key is not None:
                        # Populate stat metadata ONLY when pre/post fstat
                        # confirmed zero concurrent mid-read modification.
                        st_page = (
                            bundle_stat_box[0] if len(bundle_stat_box) >= 1 else None
                        )
                        st_manifest = (
                            bundle_stat_box[1] if len(bundle_stat_box) >= 2 else None
                        )
                        st_raw = (
                            bundle_stat_box[2] if len(bundle_stat_box) >= 3 else None
                        )
                        bundle_stable = (
                            st_page is not None
                            and (manifest_path_str is None or st_manifest is not None)
                            and (raw_path_str is None or st_raw is not None)
                        )
                        if bundle_stable:
                            assert st_page is not None
                            meta_bytes = summary.estimated_bytes + 320
                            stat_meta = _StatVerifiedPathMetadata(
                                resolved_path=file_path_str,
                                file_id=st_page,
                                manifest_path=manifest_path_str,
                                manifest_file_id=st_manifest,
                                raw_path=raw_path_str,
                                raw_file_id=st_raw,
                                sha256=blob_sha,
                                crc32=blob_crc,
                                manifest_sha256=manifest_sha,
                                raw_sha256=raw_sha,
                                summary=summary,
                                estimated_bytes=meta_bytes,
                            )
                            self._stat_path_cache.put(stat_key, stat_meta, meta_bytes)
            elif "handle" in entry:
                stored = self.page_store.get(tenant_id, str(entry["handle"]))
                if stored is None:
                    raise MongrelKVSecurityError(
                        f"MongrelKV handle {entry['handle']!r} not found for "
                        f"tenant {tenant_id!r}"
                    )
                blob = stored.blob
                manifest = stored.manifest
                raw_sidecar = stored.raw_sidecar_bytes
                source_kind = "bytes"
                inline_blob = blob
                use_immutable_snap = True
                if self._require_manifest and manifest is None:
                    raise MongrelKVSecurityError(
                        "MongrelKV manifest required by policy but absent"
                    )
                blob_sha = stored.sha256
                blob_crc = stored.crc32
                handle_cache_key = (
                    "handle",
                    tenant_id,
                    blob_sha,
                    blob_crc,
                    stored.manifest_sha256,
                    stored.raw_sha256,
                    self._policy_digest,
                    self.page_store.generation,
                    cursor,
                )
                cached_summary = self._scheduler_digest_cache.get(handle_cache_key)
                if cached_summary is not None:
                    summary = cached_summary
                    self._verify_summary_request_constraints(
                        summary,
                        blob_sha=blob_sha,
                        blob_crc=blob_crc,
                        request_system_prompt_sha256=entry_sys,
                        request_base_fingerprint=entry_bfp,
                        request_crc32=entry_crc,
                        request_sha256=entry_sha,
                        effective_system_prompt=eff_sys_prompt,
                    )
                else:
                    verify_page_security(
                        blob,
                        stored.page,
                        self._security_policy,
                        manifest=manifest,
                        raw_sidecar_bytes=raw_sidecar,
                        request_system_prompt_sha256=entry_sys,
                        request_base_fingerprint=entry_bfp,
                        request_crc32=entry_crc,
                        request_sha256=entry_sha,
                        effective_system_prompt=eff_sys_prompt,
                        precomputed_sha256=blob_sha,
                        precomputed_crc32=blob_crc,
                    )
                    page_groups = self._validate_page_compatibility_with_config(
                        stored.page, pos_offset=cursor
                    )
                    summary = self._build_verified_page_summary(
                        stored.page, manifest, page_groups
                    )
                    self._scheduler_digest_cache.put(
                        handle_cache_key, summary, summary.estimated_bytes
                    )
            elif "b64" in entry:
                if not self._allow_inline_pages:
                    raise MongrelKVSecurityError(
                        "Inline mongrel_kv_b64 pages are disabled "
                        "(set allow_inline_pages=True to opt in)"
                    )
                try:
                    blob = base64.b64decode(str(entry["b64"]), validate=True)
                except (binascii.Error, ValueError) as exc:
                    raise MongrelKVCodecError(
                        f"Invalid base64 in mongrel_kv_b64: {exc}"
                    ) from exc
                inline_total += len(blob)
                if inline_total > self._max_inline_bytes:
                    raise MongrelKVSecurityError(
                        f"Inline MongrelKV payload {inline_total} B exceeds "
                        f"max_inline_bytes={self._max_inline_bytes}"
                    )
                if isinstance(entry.get("manifest"), Mapping):
                    manifest = dict(entry["manifest"])
                if entry.get("raw_b64") is not None:
                    try:
                        raw_sidecar = base64.b64decode(
                            str(entry["raw_b64"]), validate=True
                        )
                    except (binascii.Error, ValueError) as exc:
                        raise MongrelKVCodecError(
                            f"Invalid base64 in raw_b64: {exc}"
                        ) from exc
                source_kind = "bytes"
                inline_blob = blob
                if self._require_manifest and manifest is None:
                    raise MongrelKVSecurityError(
                        "MongrelKV manifest required by policy but absent"
                    )
                blob_sha = compute_sha256_hex(blob)
                blob_crc = compute_crc32(blob)
                manifest_sha = _compute_manifest_digest(manifest)
                raw_sha = (
                    compute_sha256_hex(raw_sidecar) if raw_sidecar is not None else ""
                )
                digest_key = (
                    "digest",
                    blob_sha,
                    blob_crc,
                    manifest_sha,
                    raw_sha,
                    self._policy_digest,
                    self._strict_bolt_geometry,
                    self._allow_partial_global_scopes,
                    cursor,
                )
                cached_summary = self._scheduler_digest_cache.get(digest_key)
                if cached_summary is not None:
                    summary = cached_summary
                    self._verify_summary_request_constraints(
                        summary,
                        blob_sha=blob_sha,
                        blob_crc=blob_crc,
                        request_system_prompt_sha256=entry_sys,
                        request_base_fingerprint=entry_bfp,
                        request_crc32=entry_crc,
                        request_sha256=entry_sha,
                        effective_system_prompt=eff_sys_prompt,
                    )
                else:
                    page = decode_any_page_metadata(
                        blob,
                        strict_bolt_geometry=self._strict_bolt_geometry,
                        max_blob_bytes=self._max_page_bytes,
                        max_decoded_bytes=self._max_decoded_bytes,
                    )
                    verify_page_security(
                        blob,
                        page,
                        self._security_policy,
                        manifest=manifest,
                        raw_sidecar_bytes=raw_sidecar,
                        request_system_prompt_sha256=entry_sys,
                        request_base_fingerprint=entry_bfp,
                        request_crc32=entry_crc,
                        request_sha256=entry_sha,
                        effective_system_prompt=eff_sys_prompt,
                        precomputed_sha256=blob_sha,
                        precomputed_crc32=blob_crc,
                    )
                    page_groups = self._validate_page_compatibility_with_config(
                        page, pos_offset=cursor
                    )
                    summary = self._build_verified_page_summary(
                        page, manifest, page_groups
                    )
                    self._scheduler_digest_cache.put(
                        digest_key, summary, summary.estimated_bytes
                    )
            else:
                raise MongrelKVCodecError(
                    "MongrelKV page entry must specify 'path', 'handle', or 'b64'"
                )

            assert summary is not None
            is_mkkv = summary.magic == MONGREL_KV_MAGIC
            if not is_mkkv and len(entries) > 1:
                raise MongrelKVCodecError(
                    "Multi-page concatenation is only supported for MKKV pages, "
                    "not hybrid recurrent-state MHSP/CHSP pages"
                )
            if is_mkkv:
                assert summary.mkkv_layer_ids is not None
                if (
                    seen_mkkv_layer_ids is not None
                    and summary.mkkv_layer_ids != seen_mkkv_layer_ids
                ):
                    raise MongrelKVCodecError(
                        "Multi-page MKKV request mixes mismatched layer_ids "
                        f"({summary.mkkv_layer_ids} != {seen_mkkv_layer_ids})"
                    )
                seen_mkkv_layer_ids = summary.mkkv_layer_ids
                if (
                    summary.mkkv_has_local_layers
                    or not summary.is_complete_global_coverage
                ):
                    all_pages_complete_pure_attn_mkkv = False
            else:
                all_pages_complete_pure_attn_mkkv = False

            loaded_groups.update(summary.loaded_groups)
            n_tokens = summary.n_tokens
            magic = summary.magic

            # For MHSP, verify request.prompt_token_ids[:n_pos] matches tok_hist so
            # Qwen4ExpModelState PLE n-gram hashing always sees the exact prefix.
            if summary.magic == MHSP_MAGIC:
                assert summary.mhsp_tok_hist_le32 is not None
                prompt_ids = getattr(request, "prompt_token_ids", None)
                if prompt_ids is None and spec_enabled:
                    raise MongrelKVSecurityError(
                        "MHSP speculative injection requires explicit "
                        "prompt_token_ids matching tok_hist (fail closed)"
                    )
                if prompt_ids is not None:
                    if len(prompt_ids) < n_tokens:
                        raise MongrelKVCodecError(
                            f"MHSP n_pos ({n_tokens}) exceeds request "
                            f"prompt_token_ids length ({len(prompt_ids)})"
                        )
                    expected_toks = np.frombuffer(
                        summary.mhsp_tok_hist_le32, dtype="<i4"
                    )
                    try:
                        prompt_prefix = np.asarray(
                            prompt_ids[:n_tokens], dtype=np.int64
                        )
                    except (OverflowError, TypeError, ValueError) as exc:
                        raise MongrelKVSecurityError(
                            "MHSP tok_hist does not match request "
                            "prompt_token_ids prefix (fail closed)"
                        ) from exc
                    if not np.array_equal(prompt_prefix, expected_toks):
                        raise MongrelKVSecurityError(
                            "MHSP tok_hist does not match request prompt_token_ids "
                            "prefix (fail closed)"
                        )

            captured_origin = summary.manifest_captured_token_origin
            if "captured_token_origin" in entry:
                orig_val = entry["captured_token_origin"]
                if type(orig_val) is not int or orig_val < 0:
                    raise MongrelKVCodecError(
                        f"Invalid captured_token_origin={orig_val!r}"
                    )
                captured_origin = orig_val
            if not is_mkkv and captured_origin != 0:
                raise MongrelKVCodecError(
                    "MHSP/CHSP recurrent-state pages require "
                    f"captured_token_origin=0 (got {captured_origin})"
                )

            page_sha256s.append(blob_sha)

            eff_sys = entry_sys or summary.manifest_system_prompt_sha256
            eff_bfp = entry_bfp or summary.manifest_base_fingerprint

            if eff_sys is not None:
                norm_sys = eff_sys.strip().lower()
                if seen_sys_sha is not None and seen_sys_sha != norm_sys:
                    raise MongrelKVSecurityError(
                        "Multi-page request mixes conflicting system_prompt_sha256"
                    )
                seen_sys_sha = norm_sys
            if eff_bfp is not None:
                norm_bfp = eff_bfp.strip().lower()
                if seen_base_fp is not None and seen_base_fp != norm_bfp:
                    raise MongrelKVSecurityError(
                        "Multi-page request mixes conflicting base_fingerprint"
                    )
                seen_base_fp = norm_bfp

            raw_exp_mtp = entry.get("mtp_sidecar_sha256")
            if raw_exp_mtp is None and len(entries) == 1:
                raw_exp_mtp = params.get("mtp_sidecar_sha256")
            expected_mtp_sha = (
                _normalize_hex_digest(raw_exp_mtp, "mtp_sidecar_sha256")
                if raw_exp_mtp is not None
                else None
            )
            resolved_mtp_sha: str | None = None
            if (
                self._enable_mtp_sidecar
                and spec_enabled
                and source_kind == "file"
                and file_path_str is not None
                and magic == MHSP_MAGIC
                and len(entries) == 1
                and pos_offset == 0
                and n_tokens >= 2
                and self._resolve_draft_mtp_bindings() is not None
            ):
                mtp_stat_hit = False
                if (
                    use_immutable_snap
                    and imm_snap is not None
                    and imm_snap.mtp_sidecar_checked
                ):
                    resolved_mtp_sha = imm_snap.mtp_sidecar_sha256
                    if expected_mtp_sha is not None:
                        if resolved_mtp_sha is None:
                            raise MongrelKVSecurityError(
                                "Requested mtp_sidecar_sha256 but .vllm_mtp "
                                "sidecar is missing (fail closed)"
                            )
                        if not hmac.compare_digest(resolved_mtp_sha, expected_mtp_sha):
                            raise MongrelKVSecurityError(
                                "MongrelKV MTP sidecar SHA-256 mismatch (fail closed)"
                            )
                    mtp_stat_hit = True
                elif (
                    use_stat_cache
                    and stat_meta is not None
                    and stat_meta.mtp_sidecar_checked
                ):
                    mtp_stat_res = stat_confined_optional_sidecar_path(
                        f"{file_path_str}{VLLM_MTP_SIDECAR_SUFFIX}",
                        self._allowed_page_dirs,
                        max_page_bytes=self._max_page_bytes,
                    )
                    cur_mtp_id = None if mtp_stat_res is None else mtp_stat_res[0]
                    if cur_mtp_id == stat_meta.mtp_sidecar_file_id and (
                        cur_mtp_id is None or _is_stat_identity_settled(cur_mtp_id)
                    ):
                        resolved_mtp_sha = stat_meta.mtp_sidecar_sha256
                        if expected_mtp_sha is not None:
                            if resolved_mtp_sha is None:
                                raise MongrelKVSecurityError(
                                    "Requested mtp_sidecar_sha256 but .vllm_mtp "
                                    "sidecar is missing (fail closed)"
                                )
                            if not hmac.compare_digest(
                                resolved_mtp_sha, expected_mtp_sha
                            ):
                                raise MongrelKVSecurityError(
                                    "MongrelKV MTP sidecar SHA-256 mismatch "
                                    "(fail closed)"
                                )
                        mtp_stat_hit = True
                    elif stat_key is not None:
                        self._stat_path_cache.delete(stat_key)
                        if cur_mtp_id != stat_meta.mtp_sidecar_file_id:
                            with self._stat_telemetry_lock:
                                self._scheduler_stat_stale += 1

                if not mtp_stat_hit:
                    mtp_stat_box: list[FileStatIdentity | None] = []
                    mtp_found = False
                    with self._read_buf_pool.lease(tenant_id) as mtp_lease:
                        mtp_opt: tuple[bytes | bytearray | memoryview, Path] | None = (
                            None
                        )
                        mtp_blob: bytes | bytearray | memoryview | None = None
                        try:
                            mtp_opt = read_confined_optional_sidecar_blob(
                                f"{file_path_str}{VLLM_MTP_SIDECAR_SUFFIX}",
                                self._allowed_page_dirs,
                                max_page_bytes=self._max_page_bytes,
                                scratch_buf=mtp_lease.buf,
                                stat_out=mtp_stat_box if use_stat_cache else None,
                            )
                            if mtp_opt is None:
                                if expected_mtp_sha is not None:
                                    raise MongrelKVSecurityError(
                                        "Requested mtp_sidecar_sha256 but "
                                        ".vllm_mtp sidecar is missing (fail closed)"
                                    )
                            else:
                                mtp_found = True
                                mtp_blob, _ = mtp_opt
                                mtp_lease.record(mtp_blob)
                                # Single-pass SHA-256 (body trailer + full blob)
                                # and zero payload copies on scheduler admission.
                                parsed_mtp = decode_vllm_mtp_sidecar(
                                    mtp_blob,
                                    validate_numeric=False,
                                    decode_tensors=False,
                                    max_blob_bytes=self._max_page_bytes,
                                    max_decoded_bytes=self._max_decoded_bytes,
                                )
                                assert parsed_mtp.blob_sha256_hex is not None
                                got_mtp_sha = parsed_mtp.blob_sha256_hex
                                if (
                                    expected_mtp_sha is not None
                                    and not hmac.compare_digest(
                                        got_mtp_sha, expected_mtp_sha
                                    )
                                ):
                                    raise MongrelKVSecurityError(
                                        "MongrelKV MTP sidecar SHA-256 mismatch "
                                        "(fail closed)"
                                    )
                                if not hmac.compare_digest(
                                    parsed_mtp.parent_mhsp_sha256,
                                    bytes.fromhex(blob_sha),
                                ):
                                    raise MongrelKVSecurityError(
                                        "MTP sidecar parent_mhsp_sha256 does not "
                                        "match parent MHSP page (fail closed)"
                                    )
                                if parsed_mtp.n_pos != n_tokens:
                                    raise MongrelKVCodecError(
                                        f"MTP sidecar n_pos={parsed_mtp.n_pos} != "
                                        f"parent MHSP n_pos={n_tokens}"
                                    )
                                resolved_mtp_sha = got_mtp_sha
                        finally:
                            mtp_blob = None
                            mtp_opt = None
                    if (
                        use_immutable_snap
                        and imm_key is not None
                        and imm_snap is not None
                    ):
                        updated_snap = _ImmutablePathSnapshot(
                            resolved_path=imm_snap.resolved_path,
                            manifest_path=imm_snap.manifest_path,
                            raw_path=imm_snap.raw_path,
                            sha256=imm_snap.sha256,
                            crc32=imm_snap.crc32,
                            manifest_sha256=imm_snap.manifest_sha256,
                            raw_sha256=imm_snap.raw_sha256,
                            summary=imm_snap.summary,
                            estimated_bytes=imm_snap.estimated_bytes,
                            mtp_sidecar_checked=True,
                            mtp_sidecar_sha256=resolved_mtp_sha,
                        )
                        self._immutable_path_cache.put(
                            imm_key, updated_snap, updated_snap.estimated_bytes
                        )
                    elif (
                        use_stat_cache
                        and stat_key is not None
                        and stat_meta is not None
                    ):
                        st_mtp = mtp_stat_box[0] if mtp_stat_box else None
                        if (not mtp_found) or st_mtp is not None:
                            updated_meta = replace(
                                stat_meta,
                                mtp_sidecar_checked=True,
                                mtp_sidecar_file_id=st_mtp,
                                mtp_sidecar_sha256=resolved_mtp_sha,
                            )
                            self._stat_path_cache.put(
                                stat_key, updated_meta, updated_meta.estimated_bytes
                            )
            elif expected_mtp_sha is not None:
                raise MongrelKVCodecError(
                    "mtp_sidecar_sha256 is only supported for single-page "
                    "zero-offset MHSP file loads with MTP speculative decoding"
                )

            page_specs.append(
                MongrelKVPageLoadSpec(
                    source_kind=source_kind,
                    token_offset=cursor,
                    n_tokens=n_tokens,
                    expected_sha256=blob_sha,
                    expected_crc32=blob_crc,
                    magic=magic,
                    path=file_path_str,
                    manifest_path=manifest_path_str,
                    raw_path=raw_path_str,
                    inline_blob=inline_blob,
                    manifest=manifest if source_kind == "bytes" else None,
                    raw_sidecar_bytes=raw_sidecar if source_kind == "bytes" else None,
                    captured_token_origin=captured_origin,
                    system_prompt_sha256=eff_sys,
                    base_fingerprint=eff_bfp,
                    rope_style=str(entry.get("rope_style", rope_style)),
                    rope_dim=int(entry.get("rope_dim", rope_dim)),
                    rope_base=float(entry.get("rope_base", rope_base)),
                    freq_scale=float(entry.get("freq_scale", freq_scale)),
                    freq_factors=tuple(float(x) for x in entry["freq_factors"])
                    if entry.get("freq_factors") is not None
                    else freq_factors,
                    has_k_norm_after_rope=bool(
                        entry.get("has_k_norm_after_rope", has_k_norm_after_rope)
                    ),
                    ext_factor=float(entry.get("ext_factor", ext_factor)),
                    gdn_state_transpose=bool(entry["gdn_state_transpose"])
                    if entry.get("gdn_state_transpose") is not None
                    else gdn_transpose,
                    scheduler_policy_digest=self._policy_digest,
                    immutable_snapshot=use_immutable_snap,
                    expected_mtp_sidecar_sha256=expected_mtp_sha,
                    mtp_sidecar_sha256=resolved_mtp_sha,
                )
            )
            cursor += n_tokens

        total_tokens = cursor - pos_offset
        if total_tokens <= 0:
            raise MongrelKVCodecError("MongrelKV plan resolved to 0 tokens")
        if pos_offset + total_tokens >= request.num_tokens:
            raise MongrelKVCodecError(
                f"MongrelKV page range [{pos_offset}, {pos_offset + total_tokens}) "
                f"requires at least 1 continuation prompt token "
                f"(request.num_tokens={request.num_tokens})"
            )

        unpopulated_swa = tuple(
            sorted(
                {
                    b.group_id
                    for b in self._layer_bindings.values()
                    if b.is_sliding_window and b.group_id not in loaded_groups
                }
            )
        )
        if unpopulated_swa and spec_enabled:
            raise MongrelKVCodecError(
                f"Sparse MongrelKV page leaves target SWA group(s) "
                f"{unpopulated_swa} unpopulated, which is unsupported with "
                "speculative decoding (fail closed)"
            )
        if unpopulated_swa and self._swa_unpopulated_policy == "reject":
            raise MongrelKVCodecError(
                f"Sparse MongrelKV page leaves SWA group(s) {unpopulated_swa} "
                "unpopulated and swa_unpopulated_policy='reject' is configured"
            )
        if pos_offset > 0 and pos_offset % self._hash_block_size != 0:
            raise MongrelKVCodecError(
                f"MongrelKV pos_offset ({pos_offset}) must be a "
                f"multiple of hash_block_size ({self._hash_block_size})"
            )
        if unpopulated_swa and pos_offset > 0:
            for gid in unpopulated_swa:
                swa_bs = next(
                    b.group_block_size
                    for b in self._layer_bindings.values()
                    if b.group_id == gid
                )
                if pos_offset % swa_bs != 0:
                    raise MongrelKVCodecError(
                        f"MongrelKV pos_offset ({pos_offset}) must be a "
                        f"multiple of unpopulated SWA group {gid} block_size "
                        f"({swa_bs})"
                    )

        # Normative spec/SECURITY.md §5 prefix-cache isolation salt.
        isolation_salt = compute_prefix_cache_isolation_salt(
            tenant_id,
            page_sha256s,
            system_prompt_sha256=seen_sys_sha,
            base_fingerprint=seen_base_fp,
            pos_offset=pos_offset,
        )
        # Disable local prefix-cache reuse under speculative decoding (worker
        # GPU hydrated-source cache still provides cross-request reuse while
        # avoiding partial-hit / circular-QSA / draft-tail reuse hazards).
        force_unique_salt = self._disable_prefix_reuse or spec_enabled
        if force_unique_salt or request.cache_salt:
            extra_h = hashlib.sha256()
            extra_h.update(isolation_salt.encode("utf-8"))
            if force_unique_salt:
                extra_h.update(b"\x00req:")
                extra_h.update(request.request_id.encode("utf-8"))
            if request.cache_salt:
                extra_h.update(b"\x00caller:")
                extra_h.update(request.cache_salt.encode("utf-8"))
            isolation_salt = MONGRELKV_SALT_PREFIX + extra_h.hexdigest()

        all_group_ids = {b.group_id for b in self._layer_bindings.values()}
        is_complete_pure_attention_mkkv = (
            all_pages_complete_pure_attn_mkkv
            and not unpopulated_swa
            and bool(page_specs)
            and loaded_groups == all_group_ids
        )
        pages_tuple = tuple(page_specs)

        return _PreparedRequestPlan(
            req_id=request.request_id,
            tenant_id=tenant_id,
            pos_offset=pos_offset,
            total_tokens=total_tokens,
            loaded_group_ids=tuple(sorted(loaded_groups)),
            unpopulated_swa_group_ids=unpopulated_swa,
            pages=pages_tuple,
            isolation_salt=isolation_salt,
            is_complete_pure_attention_mkkv=is_complete_pure_attention_mkkv,
            matched_start_token=pos_offset,
            matched_num_tokens=total_tokens,
            matched_pages=pages_tuple,
        )

    def _prepare_capture_plan(self, request: Request) -> _PreparedCapturePlan:
        params = request.kv_transfer_params
        assert isinstance(params, Mapping)
        self._check_supported_execution_topology()
        _reject_thinking_params(params)
        if getattr(request, "mm_features", None):
            raise MongrelKVSecurityError(
                "MongrelKV capture rejects multimodal requests"
            )
        raw_cap = params.get(_MONGREL_CAPTURE_PARAM_KEY)
        if not isinstance(raw_cap, Mapping):
            raise MongrelKVCodecError("mongrel_kv_capture must be a mapping")
        _reject_thinking_params(raw_cap)

        fmt = str(raw_cap.get("format", "mkkv")).strip().lower()
        if fmt not in ("mkkv", "mhsp", "chsp"):
            raise MongrelKVCodecError(
                f"Unsupported mongrel_kv_capture format {fmt!r} "
                "(expected 'mkkv', 'mhsp', or 'chsp')"
            )

        raw_tenant = raw_cap.get("tenant_id", params.get("tenant_id"))
        if raw_tenant is None:
            if self._require_tenant_id:
                raise MongrelKVSecurityError(
                    "Missing required tenant_id for mongrel_kv_capture"
                )
            tenant_id = "default"
        else:
            tenant_id = validate_safe_identifier(
                str(raw_tenant), max_len=MAX_TENANT_LEN, label="tenant_id"
            )

        start_token = raw_cap.get("start_token", raw_cap.get("pos_offset", 0))
        if type(start_token) is not int or start_token < 0:
            raise MongrelKVCodecError(
                f"Capture start_token must be non-negative int, got {start_token!r}"
            )
        if fmt in ("mhsp", "chsp") and start_token != 0:
            raise MongrelKVCodecError(
                f"Hybrid {fmt.upper()} capture requires pos_offset/start_token=0 "
                f"(got {start_token})"
            )

        n_tokens = raw_cap.get("n_tokens", request.num_tokens - start_token)
        if type(n_tokens) is not int or n_tokens <= 0:
            raise MongrelKVCodecError(
                f"Capture n_tokens must be positive int, got {n_tokens!r}"
            )
        if start_token + n_tokens > request.num_tokens:
            raise MongrelKVCodecError(
                f"Capture range [{start_token}, {start_token + n_tokens}) exceeds "
                f"request.num_tokens={request.num_tokens}"
            )
        if fmt in ("mhsp", "chsp") and n_tokens != request.num_tokens:
            raise MongrelKVCodecError(
                f"Recurrent {fmt.upper()} capture requires exact prompt-end "
                f"n_tokens == request.num_tokens ({request.num_tokens}), "
                f"got n_tokens={n_tokens} (fail closed)"
            )

        handle = raw_cap.get("handle")
        if handle is not None:
            handle = validate_safe_identifier(
                str(handle), max_len=MAX_HANDLE_LEN, label="handle"
            )
        output_path = raw_cap.get("output_path")
        if output_path is not None:
            if not self._allowed_capture_dirs:
                raise MongrelKVSecurityError(
                    "Disk capture is disabled: configure allowed_capture_dirs to opt in"
                )
            output_path = str(output_path)
            # Validate lexical path safety now (confined again via dirfd on write).
            self._validate_capture_output_rel(output_path)

        raw_scope = raw_cap.get("scope")
        if fmt == "mkkv":
            if raw_scope is None or str(raw_scope).strip().lower() == "auto":
                scope = self._resolve_default_capture_scope()
            else:
                scope = str(raw_scope)
                if scope not in SCOPE_TO_WIRE_ID:
                    raise MongrelKVCodecError(f"Unknown MKKV scope: {scope!r}")
            if self._strict_bolt_geometry and scope == SCOPE_GENERIC_GLOBAL:
                raise MongrelKVCodecError(
                    "MKKV scope_id=8 ('generic_global') is rejected under "
                    "strict_bolt_geometry=True"
                )
        else:
            scope = str(raw_scope) if raw_scope is not None else "fa_5_11_17_23"
        mkkv_version = int(raw_cap.get("version", 2))
        mkkv_quant = str(raw_cap.get("quant", "int4_g32"))
        raw_lq = raw_cap.get("layer_quants")
        mkkv_lq: tuple[tuple[int, str], ...] = ()
        if isinstance(raw_lq, Mapping):
            mkkv_lq = tuple((int(k), str(v)) for k, v in raw_lq.items())

        prompt_ids = list(getattr(request, "prompt_token_ids", ()) or ())
        tok_hist = tuple(int(t) for t in prompt_ids[:n_tokens]) if fmt == "mhsp" else ()
        if fmt == "mhsp" and len(tok_hist) != n_tokens:
            raise MongrelKVCodecError(
                f"MHSP capture requires {n_tokens} prompt_token_ids for tok_hist, "
                f"got {len(tok_hist)}"
            )

        prefix_sha: bytes | None = None
        if raw_cap.get("prefix_token_sha256") is not None:
            prefix_sha = normalize_fingerprint_32(
                raw_cap["prefix_token_sha256"], "capture.prefix_token_sha256"
            )
        elif fmt in ("mhsp", "chsp") and prompt_ids and len(prompt_ids) >= n_tokens:
            prefix_sha = hashlib.sha256(
                np.asarray(prompt_ids[:n_tokens], dtype="<u4").tobytes()
            ).digest()

        raw_model_fp = raw_cap.get(
            "model_fingerprint", self._security_policy.expected_model_fingerprint
        )
        raw_tok_fp = raw_cap.get(
            "tokenizer_fingerprint",
            self._security_policy.expected_tokenizer_fingerprint,
        )
        raw_adp_fp = raw_cap.get(
            "adapter_fingerprint", self._security_policy.expected_adapter_fingerprint
        )

        if fmt in ("mhsp", "chsp"):
            model_fp = (
                normalize_fingerprint_32(raw_model_fp, "capture.model_fingerprint")
                if raw_model_fp is not None
                else b"\x00" * 32
            )
            tok_fp = (
                normalize_fingerprint_32(raw_tok_fp, "capture.tokenizer_fingerprint")
                if raw_tok_fp is not None
                else b"\x00" * 32
            )
            adp_fp = (
                normalize_fingerprint_32(raw_adp_fp, "capture.adapter_fingerprint")
                if raw_adp_fp is not None
                else b"\x00" * 32
            )
            manifest_model_fp = model_fp.hex()
            manifest_tok_fp = tok_fp.hex()
            manifest_adp_fp = None if adp_fp == b"\x00" * 32 else adp_fp.hex()
        else:
            model_fp = b"\x00" * 32
            tok_fp = b"\x00" * 32
            adp_fp = b"\x00" * 32
            manifest_model_fp = (
                raw_model_fp.hex()
                if isinstance(raw_model_fp, (bytes, bytearray))
                else (str(raw_model_fp) if raw_model_fp is not None else "")
            )
            manifest_tok_fp = (
                raw_tok_fp.hex()
                if isinstance(raw_tok_fp, (bytes, bytearray))
                else (str(raw_tok_fp) if raw_tok_fp is not None else "")
            )
            manifest_adp_fp = (
                raw_adp_fp.hex()
                if isinstance(raw_adp_fp, (bytes, bytearray))
                else (str(raw_adp_fp) if raw_adp_fp is not None else None)
            )

        raw_lp = raw_cap.get("layer_pattern")
        layer_pattern = (
            raw_lp.encode("ascii")
            if isinstance(raw_lp, str)
            else bytes(raw_lp)
            if isinstance(raw_lp, (bytes, bytearray))
            else None
        )
        raw_pc = raw_cap.get("position_contract", b"")
        pos_contract = (
            raw_pc.encode("ascii") if isinstance(raw_pc, str) else bytes(raw_pc)
        )

        raw_src = raw_cap.get("raw_source_bytes")
        raw_source_bytes = (
            raw_src.encode("utf-8")
            if isinstance(raw_src, str)
            else bytes(raw_src)
            if isinstance(raw_src, (bytes, bytearray))
            else None
        )

        mc_max = int(getattr(self._vllm_config.model_config, "max_model_len", 0) or 0)
        tmax = int(raw_cap.get("tmax", max(mc_max, n_tokens)))

        raw_capture_mtp = raw_cap.get("capture_mtp")
        capture_mtp: bool | None = None
        if raw_capture_mtp is not None:
            if not isinstance(raw_capture_mtp, bool):
                raise MongrelKVCodecError(
                    f"capture_mtp must be a bool, got {type(raw_capture_mtp).__name__}"
                )
            capture_mtp = raw_capture_mtp
            if capture_mtp:
                if not self._enable_mtp_sidecar:
                    raise MongrelKVCodecError(
                        "capture_mtp=True rejected because enable_mtp_sidecar=False"
                    )
                if (
                    fmt != "mhsp"
                    or output_path is None
                    or start_token != 0
                    or n_tokens < 2
                    or not self._is_speculative_decoding_enabled()
                    or self._resolve_draft_mtp_bindings() is None
                ):
                    raise MongrelKVCodecError(
                        "capture_mtp=True requires a disk-backed zero-offset MHSP "
                        "capture with n_tokens >= 2 and active MTP speculative decoding"
                    )

        template = MongrelKVCaptureTask(
            req_id=request.request_id,
            page_format=fmt,
            start_token=start_token,
            n_tokens=n_tokens,
            block_ids_by_group=(),
            tenant_id=tenant_id,
            handle=handle,
            output_path=output_path,
            write_manifest=bool(raw_cap.get("write_manifest", False)),
            raw_source_bytes=raw_source_bytes,
            scope=scope,
            mkkv_version=mkkv_version,
            mkkv_quant=mkkv_quant,
            mkkv_layer_quants=mkkv_lq,
            kv_type=str(raw_cap.get("kv_type", "q8_0")),
            recurrent_quant=str(raw_cap.get("recurrent_quant", "int8_g32")),
            tmax=tmax,
            tok_hist=tok_hist,
            prefix_token_sha256=prefix_sha,
            model_fingerprint=model_fp,
            tokenizer_fingerprint=tok_fp,
            adapter_fingerprint=adp_fp,
            position_contract=pos_contract,
            layer_pattern=layer_pattern,
            rope_dim=int(raw_cap["rope_dim"])
            if raw_cap.get("rope_dim") is not None
            else None,
            hidden=int(raw_cap["hidden"])
            if raw_cap.get("hidden") is not None
            else None,
            vocab=int(raw_cap["vocab"]) if raw_cap.get("vocab") is not None else None,
            n_heads=int(raw_cap["n_heads"])
            if raw_cap.get("n_heads") is not None
            else None,
            hc=int(raw_cap["hc"]) if raw_cap.get("hc") is not None else None,
            ple_conv_k=int(raw_cap["ple_conv_k"])
            if raw_cap.get("ple_conv_k") is not None
            else None,
            ple_ngram=int(raw_cap["ple_ngram"])
            if raw_cap.get("ple_ngram") is not None
            else None,
            idx_hd=int(raw_cap["idx_hd"])
            if raw_cap.get("idx_hd") is not None
            else None,
            idx_kpool=int(raw_cap["idx_kpool"])
            if raw_cap.get("idx_kpool") is not None
            else None,
            gdn_nk=int(raw_cap["gdn_nk"])
            if raw_cap.get("gdn_nk") is not None
            else None,
            gdn_nv=int(raw_cap["gdn_nv"])
            if raw_cap.get("gdn_nv") is not None
            else None,
            gdn_dk=int(raw_cap["gdn_dk"])
            if raw_cap.get("gdn_dk") is not None
            else None,
            gdn_dv=int(raw_cap["gdn_dv"])
            if raw_cap.get("gdn_dv") is not None
            else None,
            gdn_dconv=int(raw_cap["gdn_dconv"])
            if raw_cap.get("gdn_dconv") is not None
            else None,
            ssm_conv_kernel=int(raw_cap["ssm_conv_kernel"])
            if raw_cap.get("ssm_conv_kernel") is not None
            else None,
            ssm_n_groups=int(raw_cap["ssm_n_groups"])
            if raw_cap.get("ssm_n_groups") is not None
            else None,
            gdn_state_transpose=bool(raw_cap["gdn_state_transpose"])
            if raw_cap.get("gdn_state_transpose") is not None
            else self._default_gdn_state_transpose,
            system_prompt_sha256=raw_cap.get(
                "system_prompt_sha256",
                self._security_policy.expected_system_prompt_sha256,
            ),
            capture_mtp=capture_mtp,
            base_fingerprint_obj=dict(raw_cap["base_fingerprint"])
            if isinstance(raw_cap.get("base_fingerprint"), Mapping)
            else None,
            manifest_model_fingerprint=manifest_model_fp,
            manifest_tokenizer_fingerprint=manifest_tok_fp,
            manifest_adapter_fingerprint=manifest_adp_fp,
        )
        return _PreparedCapturePlan(
            req_id=request.request_id,
            task_template=template,
            target_end_token=start_token + n_tokens,
        )

    def _validate_capture_output_rel(self, rel_path: str) -> tuple[str, ...]:
        if (
            not isinstance(rel_path, str)
            or not rel_path
            or "\x00" in rel_path
            or "\\" in rel_path
            or rel_path.startswith("/")
            or rel_path.startswith("~")
            or rel_path.endswith("/")
        ):
            raise MongrelKVSecurityError(
                f"Capture output_path must be a safe relative path: {rel_path!r}"
            )
        parts = tuple(rel_path.split("/"))
        if not parts or any(seg in ("", ".", "..") for seg in parts):
            raise MongrelKVSecurityError(
                f"Capture output_path traversal rejected: {rel_path!r}"
            )
        return parts

    # -----------------------------------------------------------------------
    # Scheduler-side KVConnectorBase_V1 / SupportsHMA interface
    # -----------------------------------------------------------------------

    def on_new_request(self, request: Request) -> None:
        has_load = self._has_mongrel_load_params(request.kv_transfer_params)
        has_capture = self._has_mongrel_capture_params(request.kv_transfer_params)
        if not has_load:
            # Prevent standard and capture-only requests from colliding with the
            # reserved MongrelKV cache_salt namespace.
            if has_capture:
                cap_plan = self._prepare_capture_plan(request)
                if request.cache_salt and request.cache_salt.startswith(
                    MONGRELKV_SALT_PREFIX
                ):
                    request.cache_salt = escape_standard_cache_salt(request.cache_salt)
                    request.block_hashes.clear()
                    request.update_block_hashes()
                self._prepared_captures[request.request_id] = cap_plan
                return
            if request.cache_salt and request.cache_salt.startswith(
                MONGRELKV_SALT_PREFIX
            ):
                request.cache_salt = escape_standard_cache_salt(request.cache_salt)
                request.block_hashes.clear()
                request.update_block_hashes()
            return

        # Validate both capture and load plans before mutating connector state so
        # a load validation failure never leaks an entry in _prepared_captures.
        cap_plan = self._prepare_capture_plan(request) if has_capture else None
        plan = self._prepare_request_plan(request)
        if plan.pos_offset != 0 and plan.pos_offset % self._hash_block_size != 0:
            raise MongrelKVCodecError(
                f"MongrelKV pos_offset ({plan.pos_offset}) must be a "
                f"multiple of hash_block_size ({self._hash_block_size})"
            )

        if cap_plan is not None:
            self._prepared_captures[request.request_id] = cap_plan
        self._prepared_plans[request.request_id] = plan

        # Configure per-group SWA prefix-skip so sparse global-only pages leave
        # unpopulated SWA groups cleanly compacted (zero recycled-block leakage
        # and zero phantom exp(0)=1 softmax denominator pollution).
        if plan.unpopulated_swa_group_ids:
            request.sparse_kv_group_skips = {
                gid: plan.total_tokens for gid in plan.unpopulated_swa_group_ids
            }

        if plan.pos_offset == 0:
            request.cache_salt = plan.isolation_salt
            request.block_hashes.clear()
            request.update_block_hashes()
            return

        # Preserve unsalted prefix hashes for [0, pos_offset) so a warmed
        # system-prompt prefix cache can match cleanly, while salting the
        # block hash chain starting at pos_offset.
        if request.cache_salt and request.cache_salt.startswith(MONGRELKV_SALT_PREFIX):
            request.cache_salt = escape_standard_cache_salt(request.cache_salt)
        prefix_blocks = plan.pos_offset // self._hash_block_size
        orig_hasher = request._block_hasher
        if orig_hasher is not None:
            salt_bytes = plan.isolation_salt.encode("utf-8")

            def _offset_salted_hasher(req: Request) -> list[BlockHash]:
                start_idx = len(req.block_hashes)
                new_hashes = orig_hasher(req)
                if not new_hashes:
                    return new_hashes
                if start_idx <= prefix_blocks < start_idx + len(new_hashes):
                    split = prefix_blocks - start_idx
                    before = new_hashes[:split]
                    salted = BlockHash(
                        hashlib.sha256(
                            b"mongrelkv:offset_v1:"
                            + new_hashes[split]
                            + b":"
                            + salt_bytes
                        ).digest()
                    )
                    if split + 1 == len(new_hashes):
                        return [*before, salted]
                    orig_len = len(req.block_hashes)
                    req.block_hashes.extend(before)
                    req.block_hashes.append(salted)
                    try:
                        after = orig_hasher(req)
                    finally:
                        del req.block_hashes[orig_len:]
                    return [*before, salted, *after]
                return new_hashes

            request._block_hasher = _offset_salted_hasher
        request.block_hashes.clear()
        request.update_block_hashes()

    def _reject_request(self, request_id: str, err_msg: str) -> None:
        self._rejected_requests[request_id] = err_msg
        self._pending_loads.pop(request_id, None)

    def validate_resolved_match(
        self,
        request: Request,
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> bool:
        if request.request_id in self._rejected_requests:
            request.sparse_kv_group_skips = None
            return False
        if (
            not self._has_mongrel_load_params(request.kv_transfer_params)
            or request.skip_reading_external_kv
        ):
            return True
        plan = self._prepared_plans.get(request.request_id)
        if plan is None:
            return True
        if self._is_speculative_decoding_enabled() and num_local_computed_tokens > 0:
            err_msg = (
                "MongrelKV speculative decoding disables local prefix-cache "
                f"reuse (got num_local_computed_tokens={num_local_computed_tokens} "
                f"for request {request.request_id}; fail closed)"
            )
            logger.error("%s", err_msg)
            plan.deferred_error = err_msg
            request.sparse_kv_group_skips = None
            self._reject_request(request.request_id, err_msg)
            return False
        if num_external_computed_tokens <= 0 and (
            plan.deferred_error is not None or plan.matched_num_tokens > 0
        ):
            err_msg = plan.deferred_error or (
                "MongrelKV external KV load was discarded by scheduler "
                f"(expected {plan.matched_num_tokens} external tokens, got "
                f"num_external_computed_tokens={num_external_computed_tokens}, "
                "e.g. local sub-block prefix-cache overlap; fail closed)"
            )
            logger.error("%s", err_msg)
            plan.deferred_error = err_msg
            request.sparse_kv_group_skips = None
            self._reject_request(request.request_id, err_msg)
            return False
        return True

    def is_request_rejected(self, request_id: str) -> bool:
        return request_id in self._rejected_requests

    def take_rejected_requests(self) -> dict[str, str]:
        if not self._rejected_requests:
            return {}
        rejected = dict(self._rejected_requests)
        self._rejected_requests.clear()
        return rejected

    def get_loaded_kv_cache_group_ids(self, request: Request) -> tuple[int, ...]:
        plan = self._prepared_plans.get(request.request_id)
        if plan is not None:
            return plan.loaded_group_ids
        return super().get_loaded_kv_cache_group_ids(request)

    def can_skip_mamba_prefill_checkpoints(self, request: Request) -> bool:
        """Skip redundant intermediate Mamba prefix-cache checkpoint splits
        when a validated recurrent MHSP/CHSP load can finish prefill in one
        step (MambaManager.prepare_prefill_checkpoint already guards mid-block
        input slots and skips null intermediate blocks)."""
        if request.request_id in self._rejected_requests:
            return False
        plan = self._prepared_plans.get(request.request_id)
        if (
            plan is None
            or plan.deferred_error is not None
            or plan.matched_num_tokens <= 0
            or not plan.matched_pages
        ):
            return False
        return any(
            page.magic in (MHSP_MAGIC, CHSP_MAGIC) for page in plan.matched_pages
        )

    def get_num_new_matched_tokens(
        self,
        request: Request,
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        if request.request_id in self._rejected_requests:
            request.sparse_kv_group_skips = None
            return None, False

        if not self._has_mongrel_load_params(request.kv_transfer_params):
            return 0, False

        if request.skip_reading_external_kv:
            request.sparse_kv_group_skips = None
            self._recompute_cleared_req_ids.add(request.request_id)
            cap_plan = self._prepared_captures.get(request.request_id)
            if cap_plan is not None:
                cap_plan.scheduled = False
                cap_plan.block_ids_by_group = ()
            return 0, False

        plan = self._prepared_plans.get(request.request_id)
        if plan is None:
            plan = self._prepare_request_plan(request)
            self._prepared_plans[request.request_id] = plan
            if plan.unpopulated_swa_group_ids:
                request.sparse_kv_group_skips = {
                    gid: plan.total_tokens for gid in plan.unpopulated_swa_group_ids
                }

        plan.deferred_error = None
        plan.matched_start_token = plan.pos_offset
        plan.matched_num_tokens = plan.total_tokens
        plan.matched_pages = plan.pages
        end_token = plan.pos_offset + plan.total_tokens
        spec_enabled = self._is_speculative_decoding_enabled()
        if spec_enabled and num_computed_tokens > 0:
            err_msg = (
                "MongrelKV speculative decoding disables local prefix-cache "
                f"reuse (got num_computed_tokens={num_computed_tokens} for "
                f"request {request.request_id}; fail closed)"
            )
            logger.error("%s", err_msg)
            plan.deferred_error = err_msg
            request.sparse_kv_group_skips = None
            self._reject_request(request.request_id, err_msg)
            return None, False
        if num_computed_tokens >= end_token:
            request.sparse_kv_group_skips = None
            plan.matched_start_token = num_computed_tokens
            plan.matched_num_tokens = 0
            plan.matched_pages = ()
            return 0, False
        if (
            plan.pos_offset < num_computed_tokens < end_token
            and plan.is_complete_pure_attention_mkkv
        ):
            remaining = end_token - num_computed_tokens
            request.sparse_kv_group_skips = None
            if remaining < self._scheduler_block_size:
                # HBM already holds aligned prefix blocks up to
                # num_computed_tokens (> pos_offset); let vLLM cheaply prefill
                # the < 1 block unaligned tail without re-injecting the page.
                plan.matched_start_token = num_computed_tokens
                plan.matched_num_tokens = 0
                plan.matched_pages = ()
                return 0, False
            # Arbitrary partial overlap (e.g. partial LRU eviction or multi-page
            # MKKV): slice-inject exact [num_computed_tokens, end_token) while
            # keeping original (token_offset, captured_token_origin) so RoPE
            # delta_pos is never double-shifted.
            sliced_pages: list[MongrelKVPageLoadSpec] = []
            for p in plan.pages:
                p_start = p.token_offset
                p_end = p.token_offset + p.n_tokens
                if p_end <= num_computed_tokens:
                    continue
                if p_start < num_computed_tokens:
                    src_start = num_computed_tokens - p_start
                    load_cnt = p_end - num_computed_tokens
                    sliced_pages.append(
                        replace(
                            p,
                            source_token_start=src_start,
                            load_token_count=load_cnt,
                        )
                    )
                else:
                    sliced_pages.append(
                        replace(
                            p,
                            source_token_start=0,
                            load_token_count=p.n_tokens,
                        )
                    )
            plan.matched_start_token = num_computed_tokens
            plan.matched_num_tokens = remaining
            plan.matched_pages = tuple(sliced_pages)
            return remaining, False
        if num_computed_tokens != plan.pos_offset:
            err_msg = (
                f"MongrelKV pos_offset ({plan.pos_offset}) does not align with "
                f"locally computed prefix ({num_computed_tokens}) for request "
                f"{request.request_id}"
            )
            logger.error("%s", err_msg)
            plan.deferred_error = err_msg
            request.sparse_kv_group_skips = None
            max_ext = request.num_tokens - 1 - num_computed_tokens
            if max_ext > 0:
                err_tokens = min(
                    max(
                        1,
                        end_token - num_computed_tokens,
                        self._scheduler_block_size,
                    ),
                    max_ext,
                )
                return err_tokens, False
            # At max local hit (num_computed_tokens >= num_tokens - 1), reject
            # only this request cleanly through the scheduler's FINISHED_ERROR
            # path instead of raising out of schedule() and killing EngineCore.
            self._reject_request(request.request_id, err_msg)
            return None, False
        request.sparse_kv_group_skips = (
            {gid: plan.total_tokens for gid in plan.unpopulated_swa_group_ids}
            if plan.unpopulated_swa_group_ids
            else None
        )
        return plan.total_tokens, False

    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ) -> None:
        cap_plan = self._prepared_captures.get(request.request_id)
        if cap_plan is not None:
            cap_plan.block_ids_by_group = tuple(
                tuple(g) for g in blocks.get_block_ids()
            )

        plan = self._prepared_plans.get(request.request_id)
        if num_external_tokens <= 0:
            if (
                plan is not None
                and not request.skip_reading_external_kv
                and (plan.deferred_error is not None or plan.matched_num_tokens > 0)
            ):
                err_msg = plan.deferred_error or (
                    "MongrelKV external KV load was discarded by scheduler "
                    f"(expected {plan.matched_num_tokens} external tokens, got "
                    f"num_external_tokens={num_external_tokens}, e.g. local "
                    "sub-block prefix-cache overlap; fail closed)"
                )
                logger.error("%s", err_msg)
                plan.deferred_error = err_msg
                request.sparse_kv_group_skips = None
                self._reject_request(request.request_id, err_msg)
            return
        if plan is None:
            return
        if plan.deferred_error is not None:
            self._pending_loads[request.request_id] = MongrelKVLoadTask(
                req_id=request.request_id,
                start_token=plan.pos_offset,
                num_tokens=num_external_tokens,
                block_ids_by_group=(),
                pages=(),
                loaded_group_ids=(),
                tenant_id=plan.tenant_id,
                forced_error=plan.deferred_error,
            )
            return
        if num_external_tokens != plan.matched_num_tokens:
            raise MongrelKVCodecError(
                f"Allocated num_external_tokens ({num_external_tokens}) != "
                f"MongrelKV plan tokens ({plan.matched_num_tokens})"
            )
        block_ids_by_group = tuple(tuple(g) for g in blocks.get_block_ids())
        self._pending_loads[request.request_id] = MongrelKVLoadTask(
            req_id=request.request_id,
            start_token=plan.matched_start_token,
            num_tokens=num_external_tokens,
            block_ids_by_group=block_ids_by_group,
            pages=plan.matched_pages,
            loaded_group_ids=plan.loaded_group_ids,
            tenant_id=plan.tenant_id,
            unpopulated_swa_group_ids=plan.unpopulated_swa_group_ids,
        )

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> MongrelKVConnectorMetadata:
        scheduled_new: dict[str, Any] = {
            req.req_id: req for req in scheduler_output.scheduled_new_reqs
        }
        scheduled_ids = set(scheduled_new.keys())
        scheduled_ids.update(scheduler_output.scheduled_cached_reqs.req_ids)
        loads: list[MongrelKVLoadTask] = []
        captures: list[MongrelKVCaptureTask] = []
        if not scheduled_ids:
            return MongrelKVConnectorMetadata(loads=loads, captures=captures)

        cleared_failed = tuple(
            sorted(
                rid for rid in scheduled_new if rid in self._recompute_cleared_req_ids
            )
        )
        for rid in cleared_failed:
            self._recompute_cleared_req_ids.discard(rid)

        num_sched_tok = getattr(scheduler_output, "num_scheduled_tokens", {}) or {}
        sched_spec = (
            getattr(scheduler_output, "scheduled_spec_decode_tokens", None) or {}
        )
        for req_id, task in list(self._pending_loads.items()):
            if req_id in scheduled_ids:
                first_step_end: int | None = None
                step_blks = task.block_ids_by_group
                sched_toks = int(num_sched_tok.get(req_id, 0))
                if req_id in scheduled_new:
                    nreq = scheduled_new[req_id]
                    first_step_end = int(nreq.num_computed_tokens) + sched_toks
                    if not step_blks and nreq.block_ids:
                        step_blks = tuple(tuple(g) for g in nreq.block_ids)
                else:
                    cached = scheduler_output.scheduled_cached_reqs
                    idx = cached.req_ids.index(req_id)
                    first_step_end = int(cached.num_computed_tokens[idx]) + sched_toks
                    new_blks = cached.new_block_ids[idx]
                    if new_blks is not None and step_blks:
                        step_blks = tuple(
                            (*existing, *added)
                            for existing, added in zip(step_blks, new_blks, strict=True)
                        )
                if task.forced_error is None and (
                    first_step_end is not None or step_blks != task.block_ids_by_group
                ):
                    task = replace(
                        task,
                        block_ids_by_group=step_blks,
                        first_step_end_token=first_step_end,
                    )
                loads.append(task)
                del self._pending_loads[req_id]

        for req_id, cap_plan in list(self._prepared_captures.items()):
            if cap_plan.scheduled or req_id not in scheduled_ids:
                continue
            if req_id in scheduled_new:
                nreq = scheduled_new[req_id]
                blks = tuple(tuple(g) for g in nreq.block_ids)
                if blks:
                    cap_plan.block_ids_by_group = blks
                computed_after = int(nreq.num_computed_tokens) + int(
                    num_sched_tok.get(req_id, 0)
                )
            else:
                cached = scheduler_output.scheduled_cached_reqs
                idx = cached.req_ids.index(req_id)
                new_blks = cached.new_block_ids[idx]
                if new_blks is not None and cap_plan.block_ids_by_group:
                    cap_plan.block_ids_by_group = tuple(
                        (*existing, *added)
                        for existing, added in zip(
                            cap_plan.block_ids_by_group, new_blks, strict=True
                        )
                    )
                computed_after = int(cached.num_computed_tokens[idx]) + int(
                    num_sched_tok.get(req_id, 0)
                )
            if (
                computed_after >= cap_plan.target_end_token
                and cap_plan.block_ids_by_group
            ):
                cap_forced_err: str | None = None
                if cap_plan.task_template.page_format in ("mhsp", "chsp"):
                    if computed_after > cap_plan.target_end_token:
                        cap_forced_err = (
                            f"Recurrent {cap_plan.task_template.page_format.upper()} "
                            f"capture overshot target_end_token="
                            f"{cap_plan.target_end_token} "
                            f"(computed_after={computed_after}; fail closed)"
                        )
                    elif bool(sched_spec.get(req_id)):
                        cap_forced_err = (
                            f"Recurrent {cap_plan.task_template.page_format.upper()} "
                            "capture rejected on speculative verification step "
                            f"(req_id={req_id}; fail closed)"
                        )
                captures.append(
                    replace(
                        cap_plan.task_template,
                        block_ids_by_group=cap_plan.block_ids_by_group,
                        forced_error=cap_forced_err,
                    )
                )
                cap_plan.scheduled = True

        return MongrelKVConnectorMetadata(
            loads=loads,
            captures=captures,
            cleared_failed_load_req_ids=cleared_failed,
        )

    def request_finished(
        self,
        request: Request,
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        self._prepared_plans.pop(request.request_id, None)
        self._pending_loads.pop(request.request_id, None)
        self._prepared_captures.pop(request.request_id, None)
        self._rejected_requests.pop(request.request_id, None)
        self._recompute_cleared_req_ids.discard(request.request_id)
        with self._capture_state_lock:
            cap_res = self._captured_results.pop(request.request_id, None)
            self._failed_captures.pop(request.request_id, None)
        return False, cap_res

    def request_finished_all_groups(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        self._prepared_plans.pop(request.request_id, None)
        self._pending_loads.pop(request.request_id, None)
        self._prepared_captures.pop(request.request_id, None)
        self._rejected_requests.pop(request.request_id, None)
        self._recompute_cleared_req_ids.discard(request.request_id)
        with self._capture_state_lock:
            cap_res = self._captured_results.pop(request.request_id, None)
            self._failed_captures.pop(request.request_id, None)
        return False, cap_res

    # -----------------------------------------------------------------------
    # Worker-side KVConnectorBase_V1 interface
    # -----------------------------------------------------------------------

    def register_kv_caches(self, kv_caches: KVCacheViews) -> None:
        self._kv_caches = kv_caches
        self._worker_cache_generation += 1
        self._worker_hydrated_cache.clear()
        self._worker_stat_path_cache.clear()
        self._staging_pool.clear()
        self._read_buf_pool.clear()
        self._failed_load_req_ids.clear()
        self._failed_sync_recving.clear()
        sig: list[tuple[str, tuple[int, ...], str, str]] = []
        warmup_sig: list[tuple[tuple[int, ...], tuple[int, ...], str, str]] = []
        for lname in sorted(kv_caches.keys()):
            t = kv_caches.get(lname)
            if isinstance(t, torch.Tensor):
                sig.append(
                    (
                        lname,
                        tuple(int(d) for d in t.shape[1:]),
                        str(t.dtype),
                        str(t.device),
                    )
                )
                warmup_sig.append(
                    (
                        tuple(int(d) for d in t.shape[1:]),
                        tuple(int(s) for s in t.stride()[1:]),
                        str(t.dtype),
                        str(t.device),
                    )
                )
        self._kv_cache_geometry_signature = tuple(sig)
        kernel_cfg = getattr(self._vllm_config, "kernel_config", None)
        enable_jit_warmup = getattr(kernel_cfg, "enable_jit_warmup", True)
        warmup_key = tuple(sorted(set(warmup_sig)))
        if (
            enable_jit_warmup
            and warmup_key
            and warmup_key not in self._warmed_kernel_geometry_signatures
        ):
            attn_names: set[str] | None = None
            if self._layer_bindings:
                attn_names = {
                    lname
                    for lname, b in self._layer_bindings.items()
                    if isinstance(b.spec, AttentionSpec)
                    and not b.is_mamba
                    and b.indexer_kind is None
                    and b.spec.head_size_v > 0
                }
            launched = warmup_mongrelkv_kernels(
                kv_caches,
                attn_layer_names=attn_names,
            )
            if launched > 0:
                self._warmed_kernel_geometry_signatures.add(warmup_key)

    def unregister_kv_caches(self) -> None:
        self._kv_caches = None
        self._kv_cache_geometry_signature = ()
        self._worker_cache_generation += 1
        self._worker_hydrated_cache.clear()
        self._worker_stat_path_cache.clear()
        self._staging_pool.clear()
        self._read_buf_pool.clear()
        self._failed_load_req_ids.clear()
        self._failed_sync_recving.clear()

    def invalidate_worker_hydrated_cache(self) -> None:
        """Clear all worker hydrated-source tensors and bump cache generation."""
        self._worker_cache_generation += 1
        self._worker_hydrated_cache.clear()
        self._worker_stat_path_cache.clear()

    def get_cache_stats(self) -> dict[str, dict[str, int]]:
        """Return bounded LRU hit/miss/eviction/byte telemetry for caches."""
        with self._stat_telemetry_lock:
            sched_stat_extra = {
                "stat_hits": self._scheduler_stat_hits,
                "stat_misses": self._scheduler_stat_misses,
                "stat_stale": self._scheduler_stat_stale,
            }
            worker_stat_extra = {
                "stat_hits": self._worker_stat_hits,
                "stat_misses": self._worker_stat_misses,
                "stat_stale": self._worker_stat_stale,
            }
        sched_stat = self._stat_path_cache.stats()
        sched_stat.update(sched_stat_extra)
        worker_stat = self._worker_stat_path_cache.stats()
        worker_stat.update(worker_stat_extra)
        with self._async_cond:
            async_stat = {
                "enabled": int(self._async_capture),
                "workers": self._async_capture_workers,
                "inflight_tasks": self._async_inflight_tasks,
                "inflight_bytes": self._async_inflight_bytes,
                "max_inflight_tasks": self._async_capture_max_inflight_tasks,
                "max_inflight_bytes": self._async_capture_max_inflight_bytes,
                "peak_inflight_tasks": self._async_peak_inflight_tasks,
                "peak_inflight_bytes": self._async_peak_inflight_bytes,
                "submitted": self._async_submitted,
                "completed": self._async_completed,
                "failed": self._async_failed,
                "sync_fallbacks": self._async_sync_fallbacks,
                "backpressure_waits": self._async_backpressure_waits,
            }
        return {
            "worker_hydrated_cache": self._worker_hydrated_cache.stats(),
            "immutable_path_cache": self._immutable_path_cache.stats(),
            "scheduler_digest_cache": self._scheduler_digest_cache.stats(),
            "scheduler_stat_path_cache": sched_stat,
            "worker_stat_path_cache": worker_stat,
            "async_capture": async_stat,
        }

    def stats(self) -> dict[str, dict[str, int]]:
        """Return connector cache and stat-verified fast-path telemetry."""
        return self.get_cache_stats()

    def _build_worker_hydrated_cache_key(
        self,
        *,
        tenant_id: str,
        spec: MongrelKVPageLoadSpec,
        tp_rank: int,
        tp_size: int,
    ) -> tuple[Any, ...]:
        delta_pos = spec.token_offset - spec.captured_token_origin
        rope_key: tuple[Any, ...] = (
            (
                delta_pos,
                spec.rope_style,
                spec.rope_dim,
                spec.rope_base,
                spec.freq_scale,
                spec.freq_factors,
                spec.has_k_norm_after_rope,
                spec.ext_factor,
            )
            if spec.magic == MONGREL_KV_MAGIC
            else ()
        )
        return (
            tenant_id,
            spec.expected_sha256.strip().lower(),
            parse_crc32(spec.expected_crc32),
            spec.magic,
            self._policy_digest,
            self._worker_cache_generation,
            tp_rank,
            tp_size,
            self._kv_cache_geometry_signature,
            rope_key,
            spec.gdn_state_transpose,
            self._strict_bolt_geometry,
            self._allow_partial_global_scopes,
            self._speculative_num_tokens(),
            self._enable_mtp_sidecar,
            spec.mtp_sidecar_sha256,
        )

    def _read_and_verify_page_on_worker(
        self,
        spec: MongrelKVPageLoadSpec,
        *,
        decode_recurrent_states: bool = True,
    ) -> ParsedMongrelPage:
        """Load raw bytes on the worker via pinned ``dirfd`` and re-verify
        cryptographic SHA-256 and IEEE CRC32 (closing TOCTOU windows) without
        redundant sidecar re-reads when scheduler policy matches."""
        policy_matched = (
            spec.scheduler_policy_digest is not None
            and self._security_policy.current_unix_ts is None
            and hmac.compare_digest(spec.scheduler_policy_digest, self._policy_digest)
        )
        if policy_matched:
            if spec.source_kind == "file":
                if not spec.path:
                    raise MongrelKVSecurityError("Missing file path in load spec")
                blob, _resolved = read_confined_page_blob(
                    spec.path,
                    self._allowed_page_dirs,
                    max_page_bytes=self._max_page_bytes,
                )
            elif spec.source_kind == "bytes":
                if spec.inline_blob is None:
                    raise MongrelKVCodecError("Missing inline_blob in bytes load spec")
                blob = spec.inline_blob
            else:
                raise MongrelKVCodecError(
                    f"Unknown load source_kind {spec.source_kind!r}"
                )
            got_sha = compute_sha256_hex(blob)
            want_sha = spec.expected_sha256.strip().lower()
            if not hmac.compare_digest(got_sha, want_sha):
                raise MongrelKVSecurityError("MongrelKV request SHA-256 mismatch")
            got_crc = compute_crc32(blob)
            want_crc = parse_crc32(spec.expected_crc32)
            if not hmac.compare_digest(
                format_crc32_hex(got_crc), format_crc32_hex(want_crc)
            ):
                raise MongrelKVSecurityError(
                    f"MongrelKV CRC32 mismatch: got 0x{got_crc:08x}, "
                    f"expected 0x{want_crc:08x}"
                )
            # Exact 256-bit SHA-256 + IEEE CRC32 match guarantees byte-identity
            # with the scheduler-verified page (spec/SECURITY.md §3.5);
            # hydration validates finiteness/canonical invariants on every layer.
            return decode_any_page(
                blob,
                strict_bolt_geometry=self._strict_bolt_geometry,
                validate_numeric=False,
                decode_recurrent_states=decode_recurrent_states,
                max_blob_bytes=self._max_page_bytes,
                max_decoded_bytes=self._max_decoded_bytes,
            )

        manifest = spec.manifest
        raw_sidecar = spec.raw_sidecar_bytes
        if spec.source_kind == "file":
            if not spec.path:
                raise MongrelKVSecurityError("Missing file path in load spec")
            (
                blob,
                _resolved,
                manifest,
                _mpath,
                raw_sidecar,
                _rpath,
            ) = read_confined_page_bundle(
                spec.path,
                self._allowed_page_dirs,
                explicit_manifest_path=spec.manifest_path,
                explicit_raw_path=spec.raw_path,
                max_page_bytes=self._max_page_bytes,
            )
        elif spec.source_kind == "bytes":
            if spec.inline_blob is None:
                raise MongrelKVCodecError("Missing inline_blob in bytes load spec")
            blob = spec.inline_blob
        else:
            raise MongrelKVCodecError(f"Unknown load source_kind {spec.source_kind!r}")

        got_sha = compute_sha256_hex(blob)
        got_crc = compute_crc32(blob)
        page = decode_any_page(
            blob,
            strict_bolt_geometry=self._strict_bolt_geometry,
            validate_numeric=True,
            decode_recurrent_states=decode_recurrent_states,
            max_blob_bytes=self._max_page_bytes,
            max_decoded_bytes=self._max_decoded_bytes,
        )
        verify_page_security(
            blob,
            page,
            self._security_policy,
            manifest=manifest,
            raw_sidecar_bytes=raw_sidecar,
            request_system_prompt_sha256=spec.system_prompt_sha256,
            request_base_fingerprint=spec.base_fingerprint,
            request_crc32=spec.expected_crc32,
            request_sha256=spec.expected_sha256,
            precomputed_sha256=got_sha,
            precomputed_crc32=got_crc,
        )
        return page

    def _compute_attn_slot_indices(
        self,
        group_block_ids: tuple[int, ...],
        group_block_size: int,
        kernel_block_size: int,
        start_token: int,
        n_tokens: int,
        num_kernel_blocks: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map logical positions ``[start_token, start_token + n_tokens)``
        into ``(kernel_block_ids, token_offsets)`` with strict bounds checks."""
        if group_block_size % kernel_block_size != 0:
            raise MongrelKVCodecError(
                f"kernel_block_size ({kernel_block_size}) does not divide "
                f"group_block_size ({group_block_size})"
            )
        blocks_per_page = group_block_size // kernel_block_size
        positions = np.arange(start_token, start_token + n_tokens, dtype=np.int64)
        logical_blk_indices = positions // group_block_size
        in_logical_offsets = positions % group_block_size

        max_logical = int(logical_blk_indices[-1])
        if max_logical >= len(group_block_ids):
            raise MongrelKVCodecError(
                f"Token range [{start_token}, {start_token + n_tokens}) requires "
                f"logical block {max_logical}, but only {len(group_block_ids)} "
                "blocks were allocated"
            )
        phys_ids = np.asarray(group_block_ids, dtype=np.int64)[logical_blk_indices]
        if np.any(phys_ids == NULL_BLOCK_ID) or np.any(phys_ids < 0):
            raise MongrelKVCodecError(
                "Allocated attention block table contains null/negative block ID "
                "inside MongrelKV range"
            )
        kernel_sub = in_logical_offsets // kernel_block_size
        slot_offsets = in_logical_offsets % kernel_block_size
        kernel_blk_ids = phys_ids * blocks_per_page + kernel_sub
        if kernel_blk_ids.size > 0 and int(kernel_blk_ids.max()) >= num_kernel_blocks:
            raise MongrelKVCodecError(
                f"Kernel block ID {int(kernel_blk_ids.max())} out of bounds "
                f"for cache with {num_kernel_blocks} blocks"
            )
        return (
            torch.from_numpy(kernel_blk_ids),
            torch.from_numpy(slot_offsets),
        )

    def _resolve_mamba_block_id(
        self,
        group_block_ids: tuple[int, ...],
        group_block_size: int,
        end_token: int,
        num_blocks: int,
        *,
        prefix_caching: bool = False,
    ) -> int:
        if not group_block_ids:
            raise MongrelKVCodecError("No Mamba blocks allocated for hybrid state")
        if prefix_caching:
            target_idx = (end_token - 1) // group_block_size if end_token > 0 else 0
            if target_idx < 0 or target_idx >= len(group_block_ids):
                raise MongrelKVCodecError(
                    f"Mamba prefix-cached block index {target_idx} out of range "
                    f"(allocated={len(group_block_ids)}, end_token={end_token}, "
                    f"block_size={group_block_size})"
                )
            block_id = int(group_block_ids[target_idx])
        else:
            # Without prefix caching, column 0 holds the live recurrent state;
            # subsequent entries may be speculative verification scratch blocks.
            block_id = int(group_block_ids[0])
        if block_id == NULL_BLOCK_ID or block_id < 0 or block_id >= num_blocks:
            raise MongrelKVCodecError(
                f"Invalid Mamba destination block_id={block_id} "
                f"(num_blocks={num_blocks}, prefix_caching={prefix_caching})"
            )
        return block_id

    def _resolve_mamba_block_ids_for_load(
        self,
        binding: _LayerBinding,
        task: MongrelKVLoadTask,
        end_token: int,
        num_blocks: int,
    ) -> tuple[int, ...]:
        """Resolve all physical Mamba/GDN/PLE destination block IDs for a load.

        In ``GPUModelRunner.execute_model()``, ``MambaHybridModelState``
        runs ``preprocess_state()`` BEFORE ``kv_connector.pre_forward()``
        (``start_load_kv()``). When ``enable_prefix_caching=True`` and the
        first scheduled forward step crosses a Mamba block boundary
        (``(end_token - 1) // B != (first_step_end - 1) // B``),
        ``preprocess_state()`` has already copied stale ``src_bid -> run_bid``
        and the model will read ``run_bid``. Hydrating both ``src_bid`` and
        ``run_bid`` ensures the first step and any cached prefix block both
        hold the exact injected recurrent state.
        """
        group_block_ids = task.block_ids_by_group[binding.group_id]
        src_bid = self._resolve_mamba_block_id(
            group_block_ids,
            binding.group_block_size,
            end_token,
            num_blocks,
            prefix_caching=binding.mamba_prefix_caching,
        )
        if not binding.mamba_prefix_caching:
            return (src_bid,)
        step_end = task.first_step_end_token
        if step_end is None or step_end <= end_token:
            return (src_bid,)
        src_idx = (end_token - 1) // binding.group_block_size if end_token > 0 else 0
        run_idx = (step_end - 1) // binding.group_block_size
        if run_idx == src_idx:
            return (src_bid,)
        run_bid = self._resolve_mamba_block_id(
            group_block_ids,
            binding.group_block_size,
            step_end,
            num_blocks,
            prefix_caching=True,
        )
        if run_bid == src_bid:
            return (src_bid,)
        return (src_bid, run_bid)

    # -----------------------------------------------------------------------
    # Worker-side Phase 1 staging helpers (Attention, QSA Indexer, Mamba/GDN/PLE)
    # -----------------------------------------------------------------------

    def _resolve_and_validate_attn_target(
        self,
        binding: _LayerBinding,
        *,
        page_heads: int,
        k_head_dim: int,
        v_head_dim: int,
        task: MongrelKVLoadTask,
        start_token: int,
        n_tokens: int,
        tp_rank: int,
        tp_size: int,
        slot_idx_cache: dict[
            tuple[int, int, int, int, int, int], tuple[torch.Tensor, torch.Tensor]
        ]
        | None = None,
    ) -> tuple[torch.Tensor, AttentionSpec, int, int, torch.Tensor, torch.Tensor]:
        assert self._kv_caches is not None
        kv_cache = self._kv_caches.get(binding.layer_name)
        if kv_cache is None:
            raise MongrelKVCodecError(
                f"Attention layer {binding.layer_name!r} missing from KVCacheViews"
            )
        _check_supported_attn_cache_dtype(binding, kv_cache)
        spec = binding.spec
        assert isinstance(spec, AttentionSpec)
        if kv_cache.ndim != 4:
            raise MongrelKVCodecError(
                f"Expected 4D [B, H, N, C] KV cache view for {binding.layer_name}, "
                f"got shape {tuple(kv_cache.shape)}"
            )
        num_kblocks, local_heads, kernel_bs, content_dim = kv_cache.shape
        if local_heads != spec.num_kv_heads or content_dim != (
            spec.head_size + spec.head_size_v
        ):
            raise MongrelKVCodecError(
                f"KV cache shape {tuple(kv_cache.shape)} mismatches AttentionSpec "
                f"(num_kv_heads={spec.num_kv_heads}, head_size={spec.head_size}, "
                f"head_size_v={spec.head_size_v})"
            )

        if page_heads == local_heads:
            h0, h1 = 0, local_heads
        elif tp_size > 1 and page_heads == local_heads * tp_size:
            h0 = tp_rank * local_heads
            h1 = h0 + local_heads
        else:
            raise MongrelKVCodecError(
                f"Layer {binding.layer_name} page n_kv_heads={page_heads} "
                f"mismatches local_heads={local_heads} (tp_size={tp_size})"
            )

        if k_head_dim != spec.head_size or v_head_dim != spec.head_size_v:
            raise MongrelKVCodecError(
                f"Layer {binding.layer_name} head_dim mismatch: "
                f"K={k_head_dim}/{spec.head_size}, "
                f"V={v_head_dim}/{spec.head_size_v}"
            )

        cache_key = (
            binding.group_id,
            binding.group_block_size,
            kernel_bs,
            start_token,
            n_tokens,
            num_kblocks,
        )
        cached = slot_idx_cache.get(cache_key) if slot_idx_cache is not None else None
        if cached is None:
            kblk_ids, slot_offs = self._compute_attn_slot_indices(
                task.block_ids_by_group[binding.group_id],
                binding.group_block_size,
                kernel_bs,
                start_token,
                n_tokens,
                num_kblocks,
            )
            if slot_idx_cache is not None:
                slot_idx_cache[cache_key] = (kblk_ids, slot_offs)
        else:
            kblk_ids, slot_offs = cached
        return kv_cache, spec, h0, h1, kblk_ids, slot_offs

    def _stage_attention_write(
        self,
        binding: _LayerBinding,
        k_f32: np.ndarray,
        v_f32: np.ndarray,
        *,
        task: MongrelKVLoadTask,
        start_token: int,
        n_tokens: int,
        tp_rank: int,
        tp_size: int,
        slot_idx_cache: dict[
            tuple[int, int, int, int, int, int], tuple[torch.Tensor, torch.Tensor]
        ]
        | None = None,
    ) -> tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        kv_cache, spec, h0, h1, kblk_ids, slot_offs = (
            self._resolve_and_validate_attn_target(
                binding,
                page_heads=int(k_f32.shape[1]),
                k_head_dim=int(k_f32.shape[2]),
                v_head_dim=int(v_f32.shape[2]),
                task=task,
                start_token=start_token,
                n_tokens=n_tokens,
                tp_rank=tp_rank,
                tp_size=tp_size,
                slot_idx_cache=slot_idx_cache,
            )
        )
        k_local = k_f32[:, h0:h1, :]
        v_local = v_f32[:, h0:h1, :]
        kv_tensor = torch.empty(
            (n_tokens, h1 - h0, spec.head_size + spec.head_size_v),
            dtype=kv_cache.dtype,
            pin_memory=kv_cache.is_cuda,
        )
        kv_tensor[:, :, : spec.head_size].copy_(
            torch.from_numpy(np.ascontiguousarray(k_local)).to(dtype=kv_cache.dtype)
        )
        kv_tensor[:, :, spec.head_size :].copy_(
            torch.from_numpy(np.ascontiguousarray(v_local)).to(dtype=kv_cache.dtype)
        )
        if not torch.all(torch.isfinite(kv_tensor)):
            raise MongrelKVCodecError(
                f"Layer {binding.layer_name} KV cast to {kv_cache.dtype} "
                "produced non-finite value"
            )
        return (binding.layer_name, kv_cache, kblk_ids, slot_offs, kv_tensor)

    def _stage_mkkv_layer_write(
        self,
        binding: _LayerBinding,
        page: MkkvPage,
        layer: MkkvLayerBlob,
        *,
        page_spec: MongrelKVPageLoadSpec,
        delta_pos: int,
        task: MongrelKVLoadTask,
        tp_rank: int,
        tp_size: int,
        slot_idx_cache: dict[
            tuple[int, int, int, int, int, int], tuple[torch.Tensor, torch.Tensor]
        ],
    ) -> tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stage one MKKV layer directly into target dtype (pinned CPU or GPU)
        avoiding full-layer FP32 expansion and ``np.concatenate`` copies."""
        src_start = page_spec.source_token_start
        load_tokens = page_spec.effective_load_tokens
        if (
            type(src_start) is not int
            or type(load_tokens) is not int
            or src_start < 0
            or load_tokens <= 0
            or src_start + load_tokens > page.n_tokens
        ):
            raise MongrelKVCodecError(
                f"Invalid MKKV slice [{src_start}, {src_start + load_tokens}) "
                f"for page n_tokens={page.n_tokens}"
            )
        dst_start_token = page_spec.token_offset + src_start
        kv_cache, spec, h0, h1, kblk_ids, slot_offs = (
            self._resolve_and_validate_attn_target(
                binding,
                page_heads=page.n_kv_heads,
                k_head_dim=layer.head_dim,
                v_head_dim=layer.head_dim,
                task=task,
                start_token=dst_start_token,
                n_tokens=load_tokens,
                tp_rank=tp_rank,
                tp_size=tp_size,
                slot_idx_cache=slot_idx_cache,
            )
        )
        shape = (page.n_tokens, page.n_kv_heads, layer.head_dim)
        # On CUDA, direct GPU dequantization stages directly on kv_cache.device
        # for quantized formats (INT8/INT4) and BF16 with delta_pos==0; when
        # BF16 matches kv_cache.dtype on CPU, copy directly into CPU buffer.
        stage_on_dev = kv_cache.is_cuda and (
            layer.quant is not KvQuantKind.BF16
            or kv_cache.dtype != torch.bfloat16
            or delta_pos != 0
        )
        stage_dev = kv_cache.device if stage_on_dev else torch.device("cpu")
        kv_tensor = torch.empty(
            (load_tokens, h1 - h0, spec.head_size + spec.head_size_v),
            dtype=kv_cache.dtype,
            device=stage_dev,
            pin_memory=(kv_cache.is_cuda and not stage_on_dev),
        )
        if delta_pos != 0:
            k_f32 = dequantize_mkkv_tensor(
                layer.k_data,
                layer.k_scales_f16,
                layer.quant,
                shape,
                layer_id=layer.layer_id,
            )
            k_slice = k_f32[src_start : src_start + load_tokens, h0:h1, :]
            k_slice = rebase_rope_keys_f32(
                k_slice,
                delta_pos=delta_pos,
                rope_dim=page_spec.rope_dim,
                rope_base=page_spec.rope_base,
                rope_style=page_spec.rope_style,
                freq_scale=page_spec.freq_scale,
                freq_factors=page_spec.freq_factors,
                has_k_norm_after_rope=page_spec.has_k_norm_after_rope,
                ext_factor=page_spec.ext_factor,
            )
            k_local_t = torch.from_numpy(np.ascontiguousarray(k_slice)).to(
                dtype=kv_cache.dtype
            )
            if not torch.all(torch.isfinite(k_local_t)):
                raise MongrelKVCodecError(
                    f"Layer {binding.layer_name} K cast to {kv_cache.dtype} "
                    "produced non-finite value"
                )
            if stage_on_dev:
                k_pin = torch.empty_like(k_local_t, pin_memory=True)
                k_pin.copy_(k_local_t)
                kv_tensor[:, :, : spec.head_size].copy_(
                    k_pin.to(device=stage_dev, non_blocking=True)
                )
            else:
                kv_tensor[:, :, : spec.head_size].copy_(k_local_t)
        else:
            _dequant_mkkv_tensor_into(
                layer.k_data,
                layer.k_scales_f16,
                layer.quant,
                shape,
                h0=h0,
                h1=h1,
                target_dtype=kv_cache.dtype,
                target_device=stage_dev,
                out_slice=kv_tensor[:, :, : spec.head_size],
                what=f"MKKV layer {layer.layer_id} K",
                token_start=src_start,
                token_count=load_tokens,
            )
        _dequant_mkkv_tensor_into(
            layer.v_data,
            layer.v_scales_f16,
            layer.quant,
            shape,
            h0=h0,
            h1=h1,
            target_dtype=kv_cache.dtype,
            target_device=stage_dev,
            out_slice=kv_tensor[:, :, spec.head_size :],
            what=f"MKKV layer {layer.layer_id} V",
            token_start=src_start,
            token_count=load_tokens,
        )
        return (binding.layer_name, kv_cache, kblk_ids, slot_offs, kv_tensor)

    def _stage_hybrid_kv_write(
        self,
        binding: _LayerBinding,
        k_raw: bytes | bytearray | memoryview,
        v_raw: bytes | bytearray | memoryview,
        *,
        kv_type: HybridKvType,
        n_pos: int,
        n_kv_heads: int,
        head_dim: int,
        task: MongrelKVLoadTask,
        tp_rank: int,
        tp_size: int,
        what_prefix: str,
        slot_idx_cache: dict[
            tuple[int, int, int, int, int, int], tuple[torch.Tensor, torch.Tensor]
        ],
    ) -> tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stage MHSP/CHSP F16 or Q8_0 attention KV directly into target dtype
        without full-layer FP32 expansion or ``np.concatenate`` copies."""
        kv_cache, spec, h0, h1, kblk_ids, slot_offs = (
            self._resolve_and_validate_attn_target(
                binding,
                page_heads=n_kv_heads,
                k_head_dim=head_dim,
                v_head_dim=head_dim,
                task=task,
                start_token=0,
                n_tokens=n_pos,
                tp_rank=tp_rank,
                tp_size=tp_size,
                slot_idx_cache=slot_idx_cache,
            )
        )
        shape = (n_pos, n_kv_heads, head_dim)
        stage_on_dev = kv_cache.is_cuda and (
            kv_type is not HybridKvType.F16 or kv_cache.dtype != torch.float16
        )
        stage_dev = kv_cache.device if stage_on_dev else torch.device("cpu")
        kv_tensor = torch.empty(
            (n_pos, h1 - h0, spec.head_size + spec.head_size_v),
            dtype=kv_cache.dtype,
            device=stage_dev,
            pin_memory=(kv_cache.is_cuda and not stage_on_dev),
        )
        _dequant_hybrid_kv_into(
            k_raw,
            kv_type,
            shape,
            h0=h0,
            h1=h1,
            target_dtype=kv_cache.dtype,
            target_device=stage_dev,
            out_slice=kv_tensor[:, :, : spec.head_size],
            what=f"{what_prefix} K",
        )
        _dequant_hybrid_kv_into(
            v_raw,
            kv_type,
            shape,
            h0=h0,
            h1=h1,
            target_dtype=kv_cache.dtype,
            target_device=stage_dev,
            out_slice=kv_tensor[:, :, spec.head_size :],
            what=f"{what_prefix} V",
        )
        return (binding.layer_name, kv_cache, kblk_ids, slot_offs, kv_tensor)

    def _stage_qsa_raw_indexer_write(
        self,
        binding: _LayerBinding,
        ring_f32: np.ndarray,
        *,
        task: MongrelKVLoadTask,
        n_pos: int,
        idx_hd: int,
        idx_kpool: int,
    ) -> tuple[str, list[tuple[torch.Tensor, int, torch.Tensor]]]:
        """Stage Qwen4 ``QSARawKeyCache`` circular ring hydration (1 block/req)."""
        assert self._kv_caches is not None
        kv_cache = self._kv_caches.get(binding.layer_name)
        if kv_cache is None:
            raise MongrelKVCodecError(
                f"QSA raw indexer layer {binding.layer_name!r} missing from "
                "KVCacheViews"
            )
        if kv_cache.ndim != 4 or kv_cache.shape[1] != 1:
            raise MongrelKVCodecError(
                f"QSA raw indexer {binding.layer_name} expected [B, 1, C, D], "
                f"got {tuple(kv_cache.shape)}"
            )
        capacity, has_mrope, rope_off = self._validate_qsa_raw_spec(
            binding,
            idx_hd=idx_hd,
            idx_kpool=idx_kpool,
            layer_id=binding.layer_idx if binding.layer_idx is not None else -1,
        )
        if kv_cache.shape[2] != capacity:
            raise MongrelKVCodecError(
                f"QSA raw indexer {binding.layer_name} cache capacity "
                f"{kv_cache.shape[2]} != spec block_size {capacity}"
            )
        group_blocks = task.block_ids_by_group[binding.group_id]
        if not group_blocks:
            raise MongrelKVCodecError(
                f"No circular-buffer block allocated for {binding.layer_name}"
            )
        block_id = int(group_blocks[0])
        if block_id <= 0 or block_id >= kv_cache.shape[0]:
            raise MongrelKVCodecError(
                f"Invalid QSA raw indexer block_id={block_id} "
                f"(must be in 1..{kv_cache.shape[0] - 1})"
            )

        ring_2d = ring_f32.reshape(MHSP_INDEXER_RING_ENTRIES, idx_hd)
        block_buf = torch.zeros((1, capacity, kv_cache.shape[3]), dtype=kv_cache.dtype)
        tail_count = min(n_pos, capacity, MHSP_INDEXER_RING_ENTRIES)
        start_p = n_pos - tail_count
        if tail_count > 0:
            positions = np.arange(start_p, n_pos, dtype=np.int64)
            src_slots = positions & (MHSP_INDEXER_RING_ENTRIES - 1)
            dst_slots = positions % capacity
            keys_t = torch.from_numpy(np.ascontiguousarray(ring_2d[src_slots])).to(
                dtype=kv_cache.dtype
            )
            if not torch.all(torch.isfinite(keys_t)):
                raise MongrelKVCodecError(
                    f"QSA raw indexer {binding.layer_name} key cast overflowed"
                )
            block_buf[0, torch.from_numpy(dst_slots), :idx_hd] = keys_t
            if has_mrope:
                # Pack 3-axis 1D-equivalent int64 MRoPE positions [p, p, p].
                pos_i64 = (
                    torch.from_numpy(positions)
                    .unsqueeze(1)
                    .expand(-1, _QSA_RAW_MROPE_AXES)
                    .contiguous()
                )
                pos_bf16 = pos_i64.view(torch.bfloat16)
                block_buf[0, torch.from_numpy(dst_slots), rope_off:] = pos_bf16

        return (binding.layer_name, [(kv_cache, block_id, block_buf)])

    def _stage_qsa_compressed_indexer_write(
        self,
        binding: _LayerBinding,
        pooled_f32: np.ndarray,
        *,
        task: MongrelKVLoadTask,
        n_pool: int,
        idx_hd: int,
        idx_kpool: int,
        slot_idx_cache: dict[
            tuple[int, int, int, int, int, int], tuple[torch.Tensor, torch.Tensor]
        ]
        | None = None,
    ) -> tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Stage Qwen4 ``QSACompressedKeyCache`` paged pooled-key hydration."""
        res = self._stage_qsa_compressed_indexers_batched(
            [(binding, pooled_f32, n_pool)],
            idx_hd=idx_hd,
            idx_kpool=idx_kpool,
            task=task,
            slot_idx_cache=slot_idx_cache,
        )
        return res[0] if res else None

    def _stage_qsa_compressed_indexers_batched(
        self,
        items: Sequence[tuple[_LayerBinding, np.ndarray, int]],
        *,
        idx_hd: int,
        idx_kpool: int,
        task: MongrelKVLoadTask,
        slot_idx_cache: dict[
            tuple[int, int, int, int, int, int], tuple[torch.Tensor, torch.Tensor]
        ]
        | None = None,
        out_checks: list[tuple[str, torch.Tensor]] | None = None,
    ) -> list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Batch-stage Qwen4 ``QSACompressedKeyCache`` layers in one pinned
        slab H2D + GPU cast (on CUDA/ROCm) with shared ``slot_idx_cache`` and
        zero duplicate H2D uploads. In Phase 2, 2-byte floating dtypes
        (BF16/FP16) with ``n_layers > 1`` and matching strides dispatch into
        a single batched Triton scatter launch, while FP32/FP8 fall back
        cleanly to per-layer device scatter."""
        assert self._kv_caches is not None
        if not items:
            return []

        resolved: list[
            tuple[
                int,
                _LayerBinding,
                np.ndarray,
                int,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
            ]
        ] = []
        groups: dict[tuple[torch.dtype, torch.device, int], list[int]] = {}
        for binding, pooled_f32, n_pool in items:
            kv_cache = self._kv_caches.get(binding.layer_name)
            if kv_cache is None:
                raise MongrelKVCodecError(
                    f"QSA compressed indexer layer {binding.layer_name!r} missing "
                    "from KVCacheViews"
                )
            if kv_cache.ndim != 4 or kv_cache.shape[1] != 1:
                raise MongrelKVCodecError(
                    f"QSA compressed indexer {binding.layer_name} expected "
                    f"[B, 1, S, D], got {tuple(kv_cache.shape)}"
                )
            num_states = self._validate_qsa_compressed_spec(
                binding,
                idx_hd=idx_hd,
                idx_kpool=idx_kpool,
                layer_id=binding.layer_idx if binding.layer_idx is not None else -1,
            )
            if kv_cache.shape[3] != idx_hd:
                raise MongrelKVCodecError(
                    f"QSA compressed indexer {binding.layer_name} dim "
                    f"{kv_cache.shape[3]} != idx_hd {idx_hd}"
                )
            if n_pool == 0:
                continue

            num_kblocks, _, kernel_states, _ = kv_cache.shape
            ckey = (
                binding.group_id,
                num_states,
                kernel_states,
                0,
                n_pool,
                num_kblocks,
            )
            cached_idx = (
                slot_idx_cache.get(ckey) if slot_idx_cache is not None else None
            )
            if cached_idx is None:
                cached_idx = self._compute_attn_slot_indices(
                    task.block_ids_by_group[binding.group_id],
                    num_states,
                    kernel_states,
                    0,
                    n_pool,
                    num_kblocks,
                )
                if slot_idx_cache is not None:
                    slot_idx_cache[ckey] = cached_idx
            kblk_ids, slot_offs = cached_idx
            r_idx = len(resolved)
            resolved.append(
                (r_idx, binding, pooled_f32, n_pool, kv_cache, kblk_ids, slot_offs)
            )
            groups.setdefault((kv_cache.dtype, kv_cache.device, n_pool), []).append(
                r_idx
            )

        if not resolved:
            return []

        local_checks: list[tuple[str, torch.Tensor]] = (
            out_checks if out_checks is not None else []
        )
        out_by_idx: list[
            tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
        ] = [None] * len(resolved)

        for (target_dtype, dev, n_pool), item_indices in groups.items():
            n_layers_g = len(item_indices)
            direct_isfinite = target_dtype in (
                torch.float32,
                torch.float16,
                torch.bfloat16,
            )
            if dev.type == "cuda":
                chunks = [
                    np.ascontiguousarray(
                        resolved[idx][2].reshape(n_pool, 1, idx_hd), dtype="<f4"
                    )
                    for idx in item_indices
                ]
                dev_u8, (span,) = self._staging_pool.copy_grouped_chunks_to_device(
                    [chunks], dev
                )
                f32_batched = (
                    dev_u8[span[0] : span[0] + span[1]]
                    .view(torch.float32)
                    .reshape(n_layers_g, n_pool, 1, idx_hd)
                )
                local_checks.append(
                    (
                        "QSA compressed indexer contains non-finite value",
                        ~torch.all(torch.isfinite(f32_batched)),
                    )
                )
                if target_dtype == torch.float32:
                    batched_out = f32_batched.clone()
                else:
                    batched_out = f32_batched.to(dtype=target_dtype)
                    check_t = batched_out if direct_isfinite else batched_out.float()
                    local_checks.append(
                        (
                            (
                                f"QSA compressed indexer cast to {target_dtype} "
                                "produced non-finite value"
                            ),
                            ~torch.all(torch.isfinite(check_t)),
                        )
                    )
                for g_i, idx in enumerate(item_indices):
                    _, binding, _, _, kv_cache, kblk_ids, slot_offs = resolved[idx]
                    out_by_idx[idx] = (
                        binding.layer_name,
                        kv_cache,
                        kblk_ids,
                        slot_offs,
                        batched_out[g_i],
                    )
            else:
                for idx in item_indices:
                    _, binding, pooled_f32, _, kv_cache, kblk_ids, slot_offs = resolved[
                        idx
                    ]
                    pooled_3d = np.ascontiguousarray(
                        pooled_f32.reshape(n_pool, 1, idx_hd), dtype=np.float32
                    )
                    src_t = torch.from_numpy(pooled_3d)
                    local_checks.append(
                        (
                            (
                                f"QSA compressed indexer {binding.layer_name} contains "
                                "non-finite value"
                            ),
                            ~torch.all(torch.isfinite(src_t)),
                        )
                    )
                    pooled_t = (
                        src_t.clone()
                        if target_dtype == torch.float32
                        else src_t.to(dtype=target_dtype)
                    )
                    if target_dtype != torch.float32:
                        check_t = pooled_t if direct_isfinite else pooled_t.float()
                        local_checks.append(
                            (
                                (
                                    f"QSA compressed indexer {binding.layer_name} cast "
                                    f"to {target_dtype} produced non-finite value"
                                ),
                                ~torch.all(torch.isfinite(check_t)),
                            )
                        )
                    out_by_idx[idx] = (
                        binding.layer_name,
                        kv_cache,
                        kblk_ids,
                        slot_offs,
                        pooled_t,
                    )

        if out_checks is None:
            flush_validation_checks(local_checks)
        return [item for item in out_by_idx if item is not None]

    def _stage_draft_qsa_raw_open_group_write(
        self,
        binding: _LayerBinding,
        open_raw_f32: np.ndarray,
        *,
        task: MongrelKVLoadTask,
        open_group_start: int,
        n_valid_tokens: int,
        idx_hd: int,
        idx_kpool: int,
    ) -> tuple[str, list[tuple[torch.Tensor, int, torch.Tensor]]]:
        """Stage Qwen4 MTP draft ``QSARawKeyCache`` restoration strictly for
        suffix-independent open-group rows ``[open_group_start .. n_valid_tokens-1]``,
        explicitly zeroing every other ring slot (including ``P-1``)."""
        assert self._kv_caches is not None
        kv_cache = self._kv_caches.get(binding.layer_name)
        if kv_cache is None:
            raise MongrelKVCodecError(
                f"Draft QSA raw indexer {binding.layer_name!r} missing from "
                "KVCacheViews"
            )
        if kv_cache.ndim != 4 or kv_cache.shape[1] != 1:
            raise MongrelKVCodecError(
                f"Draft QSA raw indexer {binding.layer_name} expected [B, 1, C, D], "
                f"got {tuple(kv_cache.shape)}"
            )
        capacity, has_mrope, rope_off = self._validate_qsa_raw_spec(
            binding,
            idx_hd=idx_hd,
            idx_kpool=idx_kpool,
            layer_id=binding.layer_idx if binding.layer_idx is not None else -1,
        )
        if kv_cache.shape[2] != capacity:
            raise MongrelKVCodecError(
                f"Draft QSA raw indexer {binding.layer_name} capacity "
                f"{kv_cache.shape[2]} != spec block_size {capacity}"
            )
        group_blocks = task.block_ids_by_group[binding.group_id]
        if not group_blocks:
            raise MongrelKVCodecError(
                f"No circular-buffer block allocated for {binding.layer_name}"
            )
        block_id = int(group_blocks[0])
        if block_id <= 0 or block_id >= kv_cache.shape[0]:
            raise MongrelKVCodecError(
                f"Invalid draft QSA raw indexer block_id={block_id}"
            )
        n_open = n_valid_tokens - open_group_start
        if n_open < 0 or n_open >= idx_kpool or n_open > capacity:
            raise MongrelKVCodecError(
                f"Invalid draft open-group count {n_open} "
                f"(idx_kpool={idx_kpool}, capacity={capacity})"
            )
        raw_2d = open_raw_f32.reshape(n_open, idx_hd)
        block_buf = torch.zeros((1, capacity, kv_cache.shape[3]), dtype=kv_cache.dtype)
        if n_open > 0:
            positions = np.arange(open_group_start, n_valid_tokens, dtype=np.int64)
            dst_slots = positions % capacity
            keys_t = torch.from_numpy(np.ascontiguousarray(raw_2d)).to(
                dtype=kv_cache.dtype
            )
            if not torch.all(torch.isfinite(keys_t)):
                raise MongrelKVCodecError(
                    f"Draft QSA raw indexer {binding.layer_name} key cast overflowed"
                )
            block_buf[0, torch.from_numpy(dst_slots), :idx_hd] = keys_t
            if has_mrope:
                pos_i64 = (
                    torch.from_numpy(positions)
                    .unsqueeze(1)
                    .expand(-1, _QSA_RAW_MROPE_AXES)
                    .contiguous()
                )
                block_buf[0, torch.from_numpy(dst_slots), rope_off:] = pos_i64.view(
                    torch.bfloat16
                )
        return (binding.layer_name, [(kv_cache, block_id, block_buf)])

    def _stage_optional_mtp_sidecar_load(
        self,
        page_spec: MongrelKVPageLoadSpec,
        page_envelope: HybridEnvelope,
        *,
        task: MongrelKVLoadTask,
        tp_rank: int,
        tp_size: int,
        slot_idx_cache: dict[
            tuple[int, int, int, int, int, int], tuple[torch.Tensor, torch.Tensor]
        ],
        out_checks: list[tuple[str, torch.Tensor]] | None = None,
    ) -> tuple[
        list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        list[tuple[str, list[tuple[torch.Tensor, int, torch.Tensor]]]],
        list[tuple[str, torch.Tensor, bool]],
        list[tuple[str, str, tuple[torch.Tensor | None, ...]]],
    ]:
        """Load and validate an optional ``.vllm_mtp`` sidecar on the worker,
        returning staged draft writes and immutable GPU cache entries."""
        if (
            not self._enable_mtp_sidecar
            or not self._is_speculative_decoding_enabled()
            or len(task.pages) != 1
            or task.start_token != 0
            or page_spec.source_kind != "file"
            or not page_spec.path
            or page_envelope.n_pos < 2
        ):
            return [], [], [], []
        mtp_bindings = self._resolve_draft_mtp_bindings()
        if mtp_bindings is None:
            return [], [], [], []
        attn_b, raw_idx_b, comp_idx_b = mtp_bindings

        def _decode_and_stage_mtp(
            mtp_lease: _ReadBufferLease,
        ) -> tuple[
            list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
            list[tuple[str, list[tuple[torch.Tensor, int, torch.Tensor]]]],
            list[tuple[str, torch.Tensor, bool]],
            list[tuple[str, str, tuple[torch.Tensor | None, ...]]],
        ]:
            mtp_opt = read_confined_optional_sidecar_blob(
                f"{page_spec.path}{VLLM_MTP_SIDECAR_SUFFIX}",
                self._allowed_page_dirs,
                max_page_bytes=self._max_page_bytes,
                scratch_buf=mtp_lease.buf,
            )
            if mtp_opt is None:
                if (
                    page_spec.expected_mtp_sidecar_sha256 is not None
                    or page_spec.mtp_sidecar_sha256 is not None
                ):
                    raise MongrelKVSecurityError(
                        "Expected .vllm_mtp sidecar disappeared before worker "
                        "read (fail closed)"
                    )
                return [], [], [], []

            mtp_blob, _ = mtp_opt
            mtp_lease.record(mtp_blob)

            # Single-pass SHA-256 (trailer + full blob). When tp_size == 1,
            # batched GPU dequant validates every KV byte before Phase-2;
            # when tp_size > 1, validate all heads on CPU too so out-of-shard
            # corrupt bytes still fail closed (spec/SECURITY.md §3.3).
            sidecar = decode_vllm_mtp_sidecar(
                mtp_blob,
                validate_numeric=(tp_size > 1),
                decode_tensors=True,
                max_blob_bytes=self._max_page_bytes,
                max_decoded_bytes=self._max_decoded_bytes,
            )
            assert sidecar.blob_sha256_hex is not None
            got_mtp_sha = sidecar.blob_sha256_hex
            if (
                page_spec.expected_mtp_sidecar_sha256 is not None
                and not hmac.compare_digest(
                    got_mtp_sha, page_spec.expected_mtp_sidecar_sha256
                )
            ):
                raise MongrelKVSecurityError(
                    "Worker MTP sidecar SHA-256 mismatch against requested digest"
                )
            if page_spec.mtp_sidecar_sha256 is not None and not hmac.compare_digest(
                got_mtp_sha, page_spec.mtp_sidecar_sha256
            ):
                raise MongrelKVSecurityError(
                    "Worker MTP sidecar SHA-256 changed since scheduler check (TOCTOU)"
                )

            want_parent_sha = bytes.fromhex(page_spec.expected_sha256.strip().lower())
            if not hmac.compare_digest(sidecar.parent_mhsp_sha256, want_parent_sha):
                raise MongrelKVSecurityError(
                    "MTP sidecar parent_mhsp_sha256 mismatch (fail closed)"
                )
            if not hmac.compare_digest(
                sidecar.prefix_token_sha256, page_envelope.prefix_token_sha256
            ):
                raise MongrelKVSecurityError(
                    "MTP sidecar prefix_token_sha256 mismatch (fail closed)"
                )
            if not hmac.compare_digest(
                sidecar.model_fingerprint, page_envelope.model_fingerprint
            ) or not hmac.compare_digest(
                sidecar.adapter_fingerprint, page_envelope.adapter_fingerprint
            ):
                raise MongrelKVSecurityError(
                    "MTP sidecar model/adapter fingerprint mismatch (fail closed)"
                )
            if sidecar.n_pos != page_envelope.n_pos or sidecar.n_valid_tokens != (
                page_envelope.n_pos - 1
            ):
                raise MongrelKVCodecError(
                    f"MTP sidecar token length mismatch (n_pos={sidecar.n_pos}, "
                    f"parent={page_envelope.n_pos})"
                )

            expect_idx = raw_idx_b is not None and comp_idx_b is not None
            if sidecar.has_indexer != expect_idx:
                raise MongrelKVCodecError(
                    f"MTP sidecar has_indexer={sidecar.has_indexer} mismatches "
                    f"draft QSA indexer presence={expect_idx} (fail closed)"
                )

            d_attn: list[
                tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            ] = []
            d_blocks: list[
                tuple[str, list[tuple[torch.Tensor, int, torch.Tensor]]]
            ] = []
            d_attn_srcs: list[tuple[str, torch.Tensor, bool]] = []
            d_block_srcs: list[tuple[str, str, tuple[torch.Tensor | None, ...]]] = []

            kv_staged = self._stage_hybrid_kv_layers_batched(
                [
                    (
                        attn_b,
                        sidecar.k_bytes,
                        sidecar.v_bytes,
                        f"VMTP {attn_b.layer_name}",
                    )
                ],
                kv_type=sidecar.kv_type,
                n_pos=sidecar.n_valid_tokens,
                n_kv_heads=sidecar.n_kv_heads,
                head_dim=sidecar.head_dim,
                task=task,
                tp_rank=tp_rank,
                tp_size=tp_size,
                slot_idx_cache=slot_idx_cache,
                out_checks=out_checks,
            )
            assert len(kv_staged) == 1
            kv_entry = kv_staged[0]
            d_attn.append(kv_entry)
            lname, kv_c, _kb, _so, kv_t = kv_entry
            assert kv_t.device == kv_c.device
            d_attn_srcs.append((lname, kv_t, False))

            if expect_idx:
                assert raw_idx_b is not None and comp_idx_b is not None
                assert (
                    sidecar.compressed_f32 is not None
                    and sidecar.open_raw_f32 is not None
                )
                comp_staged = self._stage_qsa_compressed_indexers_batched(
                    [
                        (
                            comp_idx_b,
                            sidecar.compressed_f32,
                            sidecar.n_complete_groups,
                        )
                    ],
                    idx_hd=sidecar.idx_hd,
                    idx_kpool=sidecar.idx_kpool,
                    task=task,
                    slot_idx_cache=slot_idx_cache,
                    out_checks=out_checks,
                )
                for comp_entry in comp_staged:
                    d_attn.append(comp_entry)
                    clname, ckv, _ckb, _cso, ct = comp_entry
                    assert ct.device == ckv.device
                    d_attn_srcs.append((clname, ct, True))
                open_start = sidecar.n_complete_groups * sidecar.idx_kpool
                raw_entry = self._stage_draft_qsa_raw_open_group_write(
                    raw_idx_b,
                    sidecar.open_raw_f32,
                    task=task,
                    open_group_start=open_start,
                    n_valid_tokens=sidecar.n_valid_tokens,
                    idx_hd=sidecar.idx_hd,
                    idx_kpool=sidecar.idx_kpool,
                )
                if raw_entry[1]:
                    rkv, rbid, rbuf = raw_entry[1][0]
                    rbuf_dev = (
                        rbuf
                        if rbuf.device == rkv.device
                        else rbuf.to(rkv.device, non_blocking=True)
                    )
                    d_blocks.append((raw_entry[0], [(rkv, rbid, rbuf_dev)]))
                    d_block_srcs.append(
                        (raw_idx_b.layer_name, "qsa_raw_indexer", (rbuf_dev,))
                    )
                else:
                    d_blocks.append(raw_entry)

            return d_attn, d_blocks, d_attn_srcs, d_block_srcs

        with self._read_buf_pool.lease(task.tenant_id) as mtp_lease:
            return _decode_and_stage_mtp(mtp_lease)

    @staticmethod
    def _shard_conv_state_for_tp(
        conv_2d: np.ndarray,
        *,
        tp_rank: int,
        tp_size: int,
        component_spec: tuple[str, tuple[int, ...]] | None,
        layer_name: str,
    ) -> np.ndarray:
        """Shard a 2D ``(state_len, full_conv_dim)`` conv state across TP ranks
        using per-component slicing matching vLLM's ``ConvComponentSpec`` and
        ``MambaMixer2`` weight layouts."""
        if tp_size <= 1:
            return conv_2d
        if component_spec is None:
            raise MongrelKVCodecError(
                f"Layer {layer_name} missing conv component layout for TP={tp_size}"
            )
        kind, dims = component_spec
        if kind == "replicated":
            return conv_2d
        if kind == "gdn":
            nk, nv, dk, dv = dims
            if nk % tp_size != 0 or nv % tp_size != 0:
                raise MongrelKVCodecError(
                    f"GDN layer {layer_name} (nk={nk}, nv={nv}) not divisible "
                    f"by tp_size={tp_size}"
                )
            q_dim = nk * dk
            k_dim = nk * dk
            v_dim = nv * dv
            if conv_2d.shape[1] != q_dim + k_dim + v_dim:
                raise MongrelKVCodecError(
                    f"GDN layer {layer_name} conv_dim={conv_2d.shape[1]} != "
                    f"{q_dim + k_dim + v_dim}"
                )
            q_loc = q_dim // tp_size
            k_loc = k_dim // tp_size
            v_loc = v_dim // tp_size
            q_shard = conv_2d[:, tp_rank * q_loc : (tp_rank + 1) * q_loc]
            k_off = q_dim
            k_shard = conv_2d[
                :, k_off + tp_rank * k_loc : k_off + (tp_rank + 1) * k_loc
            ]
            v_off = q_dim + k_dim
            v_shard = conv_2d[
                :, v_off + tp_rank * v_loc : v_off + (tp_rank + 1) * v_loc
            ]
            return np.concatenate([q_shard, k_shard, v_shard], axis=1)
        if kind == "mamba2":
            d_inner, n_groups, d_state = dims
            if d_inner % tp_size != 0:
                raise MongrelKVCodecError(
                    f"Mamba-2 layer {layer_name} d_inner={d_inner} not divisible "
                    f"by tp_size={tp_size}"
                )
            bc_dim = n_groups * d_state
            if conv_2d.shape[1] != d_inner + 2 * bc_dim:
                raise MongrelKVCodecError(
                    f"Mamba-2 layer {layer_name} conv_dim={conv_2d.shape[1]} != "
                    f"{d_inner + 2 * bc_dim}"
                )
            x_loc = d_inner // tp_size
            x_shard = conv_2d[:, tp_rank * x_loc : (tp_rank + 1) * x_loc]
            b_full = conv_2d[:, d_inner : d_inner + bc_dim]
            c_full = conv_2d[:, d_inner + bc_dim : d_inner + 2 * bc_dim]
            if n_groups % tp_size == 0:
                bc_loc = (n_groups // tp_size) * d_state
                b_shard = b_full[:, tp_rank * bc_loc : (tp_rank + 1) * bc_loc]
                c_shard = c_full[:, tp_rank * bc_loc : (tp_rank + 1) * bc_loc]
            elif n_groups == 1:
                b_shard = b_full
                c_shard = c_full
            else:
                raise MongrelKVCodecError(
                    f"Mamba-2 layer {layer_name} n_groups={n_groups} not "
                    f"divisible by tp_size={tp_size} and != 1 (unsupported TP "
                    "group replication)"
                )
            return np.concatenate([x_shard, b_shard, c_shard], axis=1)
        raise MongrelKVCodecError(
            f"Unknown conv component kind {kind!r} for {layer_name}"
        )

    @staticmethod
    def _unshard_conv_states_from_tp(
        shards: Sequence[np.ndarray],
        *,
        component_spec: tuple[str, tuple[int, ...]],
        layer_name: str,
    ) -> np.ndarray:
        """Inverse of ``_shard_conv_state_for_tp``: reassemble per-rank
        ``(state_len, local_conv_dim)`` conv shards into full conv_dim."""
        tp_size = len(shards)
        if tp_size == 1:
            return shards[0]
        kind, dims = component_spec
        if kind == "replicated":
            return shards[0]
        if kind == "gdn":
            nk, nv, dk, dv = dims
            if nk % tp_size != 0 or nv % tp_size != 0:
                raise MongrelKVCodecError(
                    f"GDN layer {layer_name} (nk={nk}, nv={nv}) not divisible "
                    f"by tp_size={tp_size}"
                )
            q_loc = (nk * dk) // tp_size
            k_loc = (nk * dk) // tp_size
            v_loc = (nv * dv) // tp_size
            q_parts = [s[:, :q_loc] for s in shards]
            k_parts = [s[:, q_loc : q_loc + k_loc] for s in shards]
            v_parts = [s[:, q_loc + k_loc : q_loc + k_loc + v_loc] for s in shards]
            return np.concatenate(
                [
                    np.concatenate(q_parts, axis=1),
                    np.concatenate(k_parts, axis=1),
                    np.concatenate(v_parts, axis=1),
                ],
                axis=1,
            )
        if kind == "mamba2":
            d_inner, n_groups, d_state = dims
            if d_inner % tp_size != 0:
                raise MongrelKVCodecError(
                    f"Mamba-2 layer {layer_name} d_inner={d_inner} not divisible "
                    f"by tp_size={tp_size}"
                )
            x_loc = d_inner // tp_size
            x_full = np.concatenate([s[:, :x_loc] for s in shards], axis=1)
            if n_groups % tp_size == 0:
                bc_loc = (n_groups // tp_size) * d_state
                b_full = np.concatenate(
                    [s[:, x_loc : x_loc + bc_loc] for s in shards], axis=1
                )
                c_full = np.concatenate(
                    [s[:, x_loc + bc_loc : x_loc + 2 * bc_loc] for s in shards],
                    axis=1,
                )
            elif n_groups == 1:
                bc_dim = d_state
                b_full = shards[0][:, x_loc : x_loc + bc_dim]
                c_full = shards[0][:, x_loc + bc_dim : x_loc + 2 * bc_dim]
            else:
                raise MongrelKVCodecError(
                    f"Mamba-2 layer {layer_name} n_groups={n_groups} unsupported "
                    f"for TP={tp_size} unsharding"
                )
            return np.concatenate([x_full, b_full, c_full], axis=1)
        raise MongrelKVCodecError(
            f"Unknown conv component kind {kind!r} for {layer_name}"
        )

    def _stage_mamba_write(
        self,
        binding: _LayerBinding,
        conv_f32: np.ndarray | None,
        conv_shape_sd: tuple[int, int] | None,
        ssm_f32: np.ndarray | None,
        ssm_shape_src: tuple[int, int, int] | None,
        *,
        task: MongrelKVLoadTask,
        end_token: int,
        tp_rank: int,
        tp_size: int,
        conv_component_spec: tuple[str, tuple[int, ...]] | None = None,
        allow_gdn_transpose: bool | None = None,
    ) -> tuple[str, list[tuple[torch.Tensor, int, torch.Tensor]]]:
        assert self._kv_caches is not None
        kv_cache = self._kv_caches.get(binding.layer_name)
        if kv_cache is None:
            raise MongrelKVCodecError(
                f"Mamba/GDN layer {binding.layer_name!r} missing from KVCacheViews"
            )
        spec = binding.spec
        assert isinstance(spec, MambaSpec)
        states = spec.split_states(kv_cache)
        conv_view, ssm_view, replay_states = _check_supported_mamba_state_dtypes(
            binding, states, expect_ssm=(ssm_f32 is not None)
        )
        block_ids = self._resolve_mamba_block_ids_for_load(
            binding, task, end_token, conv_view.shape[0]
        )
        num_spec = self._speculative_num_tokens()

        writes: list[tuple[torch.Tensor, int, torch.Tensor]] = []
        if conv_f32 is not None and conv_shape_sd is not None:
            d_conv_m1, full_conv_dim = conv_shape_sd
            conv_2d = conv_f32.reshape(d_conv_m1, full_conv_dim)
            if tp_size > 1 and not getattr(spec, "tp_replicated", False):
                conv_2d = self._shard_conv_state_for_tp(
                    conv_2d,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    component_spec=conv_component_spec,
                    layer_name=binding.layer_name,
                )
            dst_shape = tuple(conv_view.shape[1:])
            conv_ready = _adapt_conv_state_for_dst(
                conv_2d,
                dst_shape=dst_shape,
                num_spec=num_spec,
                layer_name=binding.layer_name,
            )
            conv_t = torch.from_numpy(np.ascontiguousarray(conv_ready)).to(
                dtype=conv_view.dtype
            )
            if not torch.all(torch.isfinite(conv_t)):
                raise MongrelKVCodecError(
                    f"Layer {binding.layer_name} conv cast to {conv_view.dtype} "
                    "produced non-finite value"
                )
            for bid in block_ids:
                writes.append((conv_view, bid, conv_t))

        if ssm_f32 is not None and ssm_shape_src is not None:
            assert ssm_view is not None
            n_heads, d1, d2 = ssm_shape_src
            ssm_3d = ssm_f32.reshape(n_heads, d1, d2)
            dst_shape = tuple(ssm_view.shape[1:])
            if tp_size > 1:
                if n_heads != dst_shape[0] * tp_size:
                    raise MongrelKVCodecError(
                        f"Recurrent state n_heads={n_heads} incompatible with "
                        f"{binding.layer_name} local heads={dst_shape[0]} "
                        f"(tp_size={tp_size})"
                    )
                h0 = tp_rank * dst_shape[0]
                ssm_3d = ssm_3d[h0 : h0 + dst_shape[0]]

            if allow_gdn_transpose is True or (
                allow_gdn_transpose is None
                and tuple(ssm_3d.shape) != dst_shape
                and (ssm_3d.shape[0], ssm_3d.shape[2], ssm_3d.shape[1]) == dst_shape
            ):
                ssm_3d = np.transpose(ssm_3d, (0, 2, 1))

            if tuple(ssm_3d.shape) != dst_shape:
                raise MongrelKVCodecError(
                    f"Recurrent state shape {tuple(ssm_3d.shape)} incompatible "
                    f"with {binding.layer_name} dst_shape={dst_shape}"
                )
            ssm_t = torch.from_numpy(np.ascontiguousarray(ssm_3d)).to(
                dtype=ssm_view.dtype
            )
            if not torch.all(torch.isfinite(ssm_t)):
                raise MongrelKVCodecError(
                    f"Layer {binding.layer_name} SSM cast to {ssm_view.dtype} "
                    "produced non-finite value"
                )
            for bid in block_ids:
                writes.append((ssm_view, bid, ssm_t))

        # Reset ReplaySSM ring buffers and (ring_start=0, num_committed=0) trackers
        # cleanly so no stale rollback state survives injection.
        for r_view in replay_states:
            z = torch.zeros(r_view.shape[1:], dtype=r_view.dtype)
            for bid in block_ids:
                writes.append((r_view, bid, z))

        return (binding.layer_name, writes)

    @staticmethod
    def _collect_backed_range_zero_plan(
        group_blocks: tuple[int, ...],
        group_block_size: int,
        start_token: int,
        end_token: int,
        num_kblocks: int,
        kernel_bs: int,
        *,
        allow_null_blocks: bool,
        layer_name: str,
    ) -> tuple[torch.Tensor | None, tuple[tuple[int, int, int], ...]]:
        """Compute exact whole kernel blocks and bounded ``(kb, lo, hi)``
        partial-block slot spans covering backed blocks in
        ``[start_token, end_token)``.

        Physical block ``0`` (``NULL_BLOCK_ID``) is NEVER returned. When
        ``allow_null_blocks=True`` (e.g. ``DFlashSlidingWindowManager``),
        unbacked leading blocks are skipped; otherwise null or missing blocks
        fail closed.
        """
        if end_token <= start_token:
            return None, ()
        if group_block_size <= 0 or kernel_bs <= 0 or group_block_size % kernel_bs != 0:
            raise MongrelKVCodecError(
                f"Layer {layer_name} invalid block geometry: "
                f"group_block_size={group_block_size}, kernel_bs={kernel_bs}"
            )
        blocks_per_page = group_block_size // kernel_bs
        first_lb = start_token // group_block_size
        last_lb = (end_token - 1) // group_block_size
        if last_lb >= len(group_blocks):
            raise MongrelKVCodecError(
                f"Draft layer {layer_name} range [{start_token}, {end_token}) "
                f"requires logical block {last_lb}, but only {len(group_blocks)} "
                "blocks were allocated"
            )
        whole_kbs: list[int] = []
        boundary_spans: list[tuple[int, int, int]] = []
        for lb in range(first_lb, last_lb + 1):
            phys_id = int(group_blocks[lb])
            if phys_id == NULL_BLOCK_ID:
                if allow_null_blocks:
                    continue
                raise MongrelKVCodecError(
                    f"Draft layer {layer_name} has null block ID at logical "
                    f"block {lb} inside [{start_token}, {end_token})"
                )
            if phys_id < 0:
                raise MongrelKVCodecError(
                    f"Draft layer {layer_name} has negative block_id={phys_id}"
                )
            blk_start = lb * group_block_size
            lo_in_blk = max(start_token, blk_start) - blk_start
            hi_in_blk = min(end_token, blk_start + group_block_size) - blk_start
            first_sub = lo_in_blk // kernel_bs
            last_sub = (hi_in_blk - 1) // kernel_bs
            for sub in range(first_sub, last_sub + 1):
                kb = phys_id * blocks_per_page + sub
                if kb <= 0 or kb >= num_kblocks:
                    raise MongrelKVCodecError(
                        f"Draft layer {layer_name} kernel block {kb} out of "
                        f"range (1..{num_kblocks - 1})"
                    )
                sub_start = sub * kernel_bs
                s_lo = max(lo_in_blk, sub_start) - sub_start
                s_hi = min(hi_in_blk, sub_start + kernel_bs) - sub_start
                if s_lo == 0 and s_hi == kernel_bs:
                    whole_kbs.append(kb)
                else:
                    boundary_spans.append((kb, s_lo, s_hi))
        whole_tensor = torch.tensor(whole_kbs, dtype=torch.int64) if whole_kbs else None
        return whole_tensor, tuple(boundary_spans)

    def _stage_draft_zero_ops(
        self, task: MongrelKVLoadTask
    ) -> list[
        tuple[torch.Tensor, torch.Tensor | None, tuple[tuple[int, int, int], ...]]
    ]:
        """Stage explicit zero-initialization for all readable draft KV caches
        covering ``[task.start_token, task.start_token + task.num_tokens)``
        (MTP attention + QSA compressed/raw-with-MRoPE + DFlash/DFlash2 backed
        tail), while verifying zero aliasing with any target KV cache."""
        if not self._draft_layer_bindings or task.num_tokens <= 0:
            return []
        assert self._kv_caches is not None
        self._validate_draft_layer_bindings()

        target_cache_ids: set[int] = set()
        target_caches_by_group: dict[int, list[torch.Tensor]] = {}
        for tb in self._layer_bindings.values():
            tc = self._kv_caches.get(tb.layer_name)
            if tc is not None:
                target_cache_ids.add(id(tc))
                target_caches_by_group.setdefault(tb.group_id, []).append(tc)

        end_token = task.start_token + task.num_tokens
        zero_ops: list[
            tuple[torch.Tensor, torch.Tensor | None, tuple[tuple[int, int, int], ...]]
        ] = []
        plan_cache: dict[
            tuple[int, int, int, int, int, int, bool],
            tuple[torch.Tensor | None, tuple[tuple[int, int, int], ...]],
        ] = {}

        for binding in self._draft_layer_bindings.values():
            kv_cache = self._kv_caches.get(binding.layer_name)
            if kv_cache is None:
                raise MongrelKVCodecError(
                    f"Draft KV layer {binding.layer_name!r} missing from KVCacheViews"
                )
            if id(kv_cache) in target_cache_ids:
                raise MongrelKVCodecError(
                    f"Draft layer {binding.layer_name!r} aliases a target KV "
                    "cache tensor (fail closed)"
                )
            # Check same-group block-0 byte-range overlap (catches KV-sharing
            # views without false-positives on HMA cross-group slab overlays or
            # BLNHC interleaved target/draft layers).
            if kv_cache.shape[0] > 0:
                d0 = int(kv_cache.data_ptr())
                d_len = int(kv_cache[0].numel()) * int(kv_cache.element_size())
                for tc in target_caches_by_group.get(binding.group_id, ()):
                    if tc.device == kv_cache.device and tc.shape[0] > 0:
                        t0 = int(tc.data_ptr())
                        t_len = int(tc[0].numel()) * int(tc.element_size())
                        if d0 < t0 + t_len and t0 < d0 + d_len:
                            raise MongrelKVCodecError(
                                f"Draft layer {binding.layer_name!r} overlaps "
                                f"target KV storage in group {binding.group_id} "
                                "(fail closed)"
                            )

            if binding.group_id >= len(task.block_ids_by_group):
                raise MongrelKVCodecError(
                    f"Draft layer {binding.layer_name!r} group_id="
                    f"{binding.group_id} out of range for block_ids_by_group "
                    f"(len={len(task.block_ids_by_group)})"
                )
            group_blocks = task.block_ids_by_group[binding.group_id]

            if binding.indexer_kind == "raw":
                spec = binding.spec
                assert isinstance(spec, AttentionSpec)
                if (
                    kv_cache.ndim != 4
                    or kv_cache.shape[1] != 1
                    or kv_cache.dtype not in _FLOATING_CACHE_DTYPES
                    or _is_quantized_attn_spec(spec)
                ):
                    raise MongrelKVCodecError(
                        f"Draft raw QSA indexer {binding.layer_name!r} has "
                        f"unsupported shape/dtype {tuple(kv_cache.shape)}/"
                        f"{kv_cache.dtype}"
                    )
                if not group_blocks:
                    raise MongrelKVCodecError(
                        f"No circular-buffer block allocated for draft raw "
                        f"indexer {binding.layer_name!r}"
                    )
                bid = int(group_blocks[0])
                if bid <= 0 or bid >= kv_cache.shape[0]:
                    raise MongrelKVCodecError(
                        f"Invalid draft raw indexer block_id={bid} for "
                        f"{binding.layer_name!r} (num_blocks={kv_cache.shape[0]})"
                    )
                # Zero the entire circular block (clears keys + any packed
                # int64 MRoPE position tail).
                zero_ops.append((kv_cache, torch.tensor([bid], dtype=torch.int64), ()))
                continue

            if binding.indexer_kind == "compressed":
                spec = binding.spec
                assert isinstance(spec, MLAAttentionSpec)
                if (
                    kv_cache.ndim != 4
                    or kv_cache.shape[1] != 1
                    or kv_cache.dtype not in _INDEXER_COMPRESSED_DTYPES
                    or _is_quantized_attn_spec(spec)
                ):
                    raise MongrelKVCodecError(
                        f"Draft compressed QSA indexer {binding.layer_name!r} "
                        f"has unsupported shape/dtype {tuple(kv_cache.shape)}/"
                        f"{kv_cache.dtype}"
                    )
                kpool = int(spec.tokens_per_state)
                num_states = int(spec.num_states)
                if kpool <= 0 or num_states <= 0:
                    raise MongrelKVCodecError(
                        f"Draft compressed QSA indexer {binding.layer_name!r} "
                        f"invalid kpool={kpool}, num_states={num_states}"
                    )
                p_start = task.start_token // kpool
                p_end = (end_token + kpool - 1) // kpool
                if p_end <= p_start:
                    continue
                num_kblocks = int(kv_cache.shape[0])
                kernel_states = int(kv_cache.shape[2])
                ckey = (
                    binding.group_id,
                    num_states,
                    p_start,
                    p_end,
                    num_kblocks,
                    kernel_states,
                    False,
                )
                cached = plan_cache.get(ckey)
                if cached is None:
                    cached = self._collect_backed_range_zero_plan(
                        group_blocks,
                        num_states,
                        p_start,
                        p_end,
                        num_kblocks,
                        kernel_states,
                        allow_null_blocks=False,
                        layer_name=binding.layer_name,
                    )
                    plan_cache[ckey] = cached
                whole_ids, bspans = cached
                if whole_ids is not None or bspans:
                    zero_ops.append((kv_cache, whole_ids, bspans))
                continue

            # Standard draft attention (MTP full attention or DFlash/DFlash2 SWA)
            _check_supported_attn_cache_dtype(binding, kv_cache)
            if kv_cache.ndim != 4:
                raise MongrelKVCodecError(
                    f"Draft attention layer {binding.layer_name!r} expected 4D "
                    f"[B, H, N, C] tensor, got {tuple(kv_cache.shape)}"
                )
            num_kblocks = int(kv_cache.shape[0])
            kernel_bs = int(kv_cache.shape[2])
            allow_null = binding.is_sliding_window
            ckey = (
                binding.group_id,
                binding.group_block_size,
                task.start_token,
                end_token,
                num_kblocks,
                kernel_bs,
                allow_null,
            )
            cached = plan_cache.get(ckey)
            if cached is None:
                cached = self._collect_backed_range_zero_plan(
                    group_blocks,
                    binding.group_block_size,
                    task.start_token,
                    end_token,
                    num_kblocks,
                    kernel_bs,
                    allow_null_blocks=allow_null,
                    layer_name=binding.layer_name,
                )
                plan_cache[ckey] = cached
            whole_ids, bspans = cached
            if whole_ids is not None or bspans:
                zero_ops.append((kv_cache, whole_ids, bspans))

        return zero_ops

    @staticmethod
    def _collect_unpopulated_zero_plan(
        group_blocks: tuple[int, ...],
        group_block_size: int,
        start_token: int,
        num_kblocks: int,
        kernel_bs: int,
    ) -> tuple[torch.Tensor | None, tuple[tuple[int, int], ...]]:
        """Vectorized computation of whole kernel block IDs plus any partial
        boundary ``(kb, slot_start)`` slice to zero for ``[start_token, ...)``."""
        prefix_blocks = start_token // group_block_size
        if prefix_blocks >= len(group_blocks):
            return None, ()
        boundary_off = start_token % group_block_size
        blocks_per_page = group_block_size // kernel_bs
        whole_parts: list[np.ndarray] = []
        boundary_spans: list[tuple[int, int]] = []

        full_start_idx = prefix_blocks
        if boundary_off > 0:
            full_start_idx = prefix_blocks + 1
            b0 = group_blocks[prefix_blocks]
            if b0 != NULL_BLOCK_ID and b0 >= 0:
                first_sub = boundary_off // kernel_bs
                first_slot = boundary_off % kernel_bs
                if first_slot > 0:
                    kb0 = b0 * blocks_per_page + first_sub
                    if 0 <= kb0 < num_kblocks:
                        boundary_spans.append((kb0, first_slot))
                    rem_start = first_sub + 1
                else:
                    rem_start = first_sub
                if rem_start < blocks_per_page:
                    tail_kbs = b0 * blocks_per_page + np.arange(
                        rem_start, blocks_per_page, dtype=np.int64
                    )
                    tail_kbs = tail_kbs[(tail_kbs >= 0) & (tail_kbs < num_kblocks)]
                    if tail_kbs.size > 0:
                        whole_parts.append(tail_kbs)

        if full_start_idx < len(group_blocks):
            blks = np.asarray(group_blocks[full_start_idx:], dtype=np.int64)
            valid = blks[(blks != NULL_BLOCK_ID) & (blks >= 0)]
            if valid.size > 0:
                if blocks_per_page == 1:
                    kbs = valid
                else:
                    kbs = (
                        valid[:, None] * blocks_per_page
                        + np.arange(blocks_per_page, dtype=np.int64)[None, :]
                    ).reshape(-1)
                kbs = kbs[(kbs >= 0) & (kbs < num_kblocks)]
                if kbs.size > 0:
                    whole_parts.append(kbs)

        if not whole_parts:
            return None, tuple(boundary_spans)
        whole_arr = (
            whole_parts[0]
            if len(whole_parts) == 1
            else np.concatenate(whole_parts, axis=0)
        )
        return torch.from_numpy(np.ascontiguousarray(whole_arr)), tuple(boundary_spans)

    def _stage_unpopulated_swa_zero_blocks(
        self, task: MongrelKVLoadTask
    ) -> list[
        tuple[torch.Tensor, torch.Tensor | None, tuple[tuple[int, int], ...]]
        | tuple[Any, list[tuple[int, int]]]
    ]:
        """Collect vectorized continuation SWA block zero plans
        ``(kv_cache, whole_blk_ids, boundary_spans)`` for unpopulated SWA groups
        so Phase 2 zeroes them in one vectorized op per layer while preserving
        warmed ``[0, start_token)`` prefix tokens."""
        assert self._kv_caches is not None
        zero_targets: list[
            tuple[torch.Tensor, torch.Tensor | None, tuple[tuple[int, int], ...]]
            | tuple[Any, list[tuple[int, int]]]
        ] = []
        if not task.unpopulated_swa_group_ids:
            return zero_targets
        unpop_set = set(task.unpopulated_swa_group_ids)
        plan_cache: dict[
            tuple[int, int, int],
            tuple[torch.Tensor | None, tuple[tuple[int, int], ...]],
        ] = {}
        for binding in self._layer_bindings.values():
            if binding.group_id not in unpop_set or not binding.is_sliding_window:
                continue
            kv_cache = self._kv_caches.get(binding.layer_name)
            if kv_cache is None:
                continue
            num_kblocks = kv_cache.shape[0]
            kernel_bs = kv_cache.shape[2]
            key = (binding.group_id, num_kblocks, kernel_bs)
            cached = plan_cache.get(key)
            if cached is None:
                cached = self._collect_unpopulated_zero_plan(
                    task.block_ids_by_group[binding.group_id],
                    binding.group_block_size,
                    task.start_token,
                    num_kblocks,
                    kernel_bs,
                )
                plan_cache[key] = cached
            whole_ids, boundary_spans = cached
            if whole_ids is not None or boundary_spans:
                zero_targets.append((kv_cache, whole_ids, boundary_spans))
        return zero_targets

    def _stage_unpopulated_partial_mkkv_zero_blocks(
        self,
        task: MongrelKVLoadTask,
        populated_cache_ids: set[int],
        already_zeroed_cache_ids: set[int],
    ) -> list[
        tuple[torch.Tensor, torch.Tensor | None, tuple[tuple[int, int], ...]]
        | tuple[Any, list[tuple[int, int]]]
    ]:
        """Zero allocated continuation blocks for attention layers not covered
        by a partial MKKV scope (e.g., ``fa_plus_22``, ``donor_23_only``) while
        never clobbering populated or shared-KV donor tensors."""
        assert self._kv_caches is not None
        zero_targets: list[
            tuple[torch.Tensor, torch.Tensor | None, tuple[tuple[int, int], ...]]
            | tuple[Any, list[tuple[int, int]]]
        ] = []
        seen_ids = set(populated_cache_ids) | set(already_zeroed_cache_ids)
        plan_cache: dict[
            tuple[int, int, int],
            tuple[torch.Tensor | None, tuple[tuple[int, int], ...]],
        ] = {}
        for binding in self._layer_bindings.values():
            if (
                not isinstance(binding.spec, AttentionSpec)
                or binding.is_mamba
                or binding.indexer_kind is not None
            ):
                continue
            if not binding.is_sliding_window and not self._allow_partial_global_scopes:
                continue
            kv_cache = self._kv_caches.get(binding.layer_name)
            if kv_cache is None or id(kv_cache) in seen_ids:
                continue
            seen_ids.add(id(kv_cache))
            num_kblocks = kv_cache.shape[0]
            kernel_bs = kv_cache.shape[2]
            key = (binding.group_id, num_kblocks, kernel_bs)
            cached = plan_cache.get(key)
            if cached is None:
                cached = self._collect_unpopulated_zero_plan(
                    task.block_ids_by_group[binding.group_id],
                    binding.group_block_size,
                    task.start_token,
                    num_kblocks,
                    kernel_bs,
                )
                plan_cache[key] = cached
            whole_ids, boundary_spans = cached
            if whole_ids is not None or boundary_spans:
                zero_targets.append((kv_cache, whole_ids, boundary_spans))
        return zero_targets

    def _try_load_verified_blob_fast(
        self,
        spec: MongrelKVPageLoadSpec,
        *,
        scratch_buf: bytearray | None = None,
        stat_out: list[FileStatIdentity | None] | None = None,
    ) -> tuple[bool, bytes | bytearray | memoryview]:
        """When scheduler policy matches, read and verify SHA-256 + CRC32 via
        confined ``dirfd`` without decoding tensors yet (allowing worker
        hydrated-cache hits on mutable files to skip parsing completely)."""
        policy_matched = (
            spec.scheduler_policy_digest is not None
            and self._security_policy.current_unix_ts is None
            and hmac.compare_digest(spec.scheduler_policy_digest, self._policy_digest)
        )
        if not policy_matched:
            return False, b""
        blob: bytes | bytearray | memoryview
        if spec.source_kind == "file":
            if not spec.path:
                raise MongrelKVSecurityError("Missing file path in load spec")
            blob, _resolved = read_confined_page_blob(
                spec.path,
                self._allowed_page_dirs,
                max_page_bytes=self._max_page_bytes,
                scratch_buf=scratch_buf,
                stat_out=stat_out,
            )
        elif spec.source_kind == "bytes":
            if spec.inline_blob is None:
                raise MongrelKVCodecError("Missing inline_blob in bytes load spec")
            blob = spec.inline_blob
        else:
            raise MongrelKVCodecError(f"Unknown load source_kind {spec.source_kind!r}")
        got_sha = compute_sha256_hex(blob)
        want_sha = spec.expected_sha256.strip().lower()
        if not hmac.compare_digest(got_sha, want_sha):
            raise MongrelKVSecurityError("MongrelKV request SHA-256 mismatch")
        got_crc = compute_crc32(blob)
        want_crc = parse_crc32(spec.expected_crc32)
        if not hmac.compare_digest(
            format_crc32_hex(got_crc), format_crc32_hex(want_crc)
        ):
            raise MongrelKVSecurityError(
                f"MongrelKV CRC32 mismatch: got 0x{got_crc:08x}, "
                f"expected 0x{want_crc:08x}"
            )
        return True, blob

    def _stage_mkkv_layers_batched(
        self,
        resolved_layers: Sequence[tuple[_LayerBinding, MkkvLayerBlob]],
        page: MkkvPage,
        *,
        page_spec: MongrelKVPageLoadSpec,
        delta_pos: int,
        task: MongrelKVLoadTask,
        tp_rank: int,
        tp_size: int,
        slot_idx_cache: dict[
            tuple[int, int, int, int, int, int], tuple[torch.Tensor, torch.Tensor]
        ],
        out_checks: list[tuple[str, torch.Tensor]] | None = None,
    ) -> list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Batch-stage MKKV layers via reusable pinned slabs + batched GPU
        dequantization (1 H2D transfer + 1 batched dequant per homogeneous
        quant/dtype group when ``delta_pos == 0``)."""
        if delta_pos != 0:
            return [
                self._stage_mkkv_layer_write(
                    binding,
                    page,
                    layer,
                    page_spec=page_spec,
                    delta_pos=delta_pos,
                    task=task,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    slot_idx_cache=slot_idx_cache,
                )
                for binding, layer in resolved_layers
            ]

        src_start = page_spec.source_token_start
        load_tokens = page_spec.effective_load_tokens
        if (
            type(src_start) is not int
            or type(load_tokens) is not int
            or src_start < 0
            or load_tokens <= 0
            or src_start + load_tokens > page.n_tokens
        ):
            raise MongrelKVCodecError(
                f"Invalid MKKV slice [{src_start}, {src_start + load_tokens}) "
                f"for page n_tokens={page.n_tokens}"
            )
        t_end = src_start + load_tokens
        dst_start_token = page_spec.token_offset + src_start

        # Resolve targets and group homogeneous layers for batched slab H2D + dequant.
        resolved_items: list[
            tuple[
                int,
                _LayerBinding,
                MkkvLayerBlob,
                torch.Tensor,
                int,
                int,
                torch.Tensor,
                torch.Tensor,
            ]
        ] = []
        groups: dict[
            tuple[KvQuantKind, int, torch.dtype, torch.device, int, int],
            list[int],
        ] = {}
        for idx, (binding, layer) in enumerate(resolved_layers):
            kv_cache, _spec, h0, h1, kblk_ids, slot_offs = (
                self._resolve_and_validate_attn_target(
                    binding,
                    page_heads=page.n_kv_heads,
                    k_head_dim=layer.head_dim,
                    v_head_dim=layer.head_dim,
                    task=task,
                    start_token=dst_start_token,
                    n_tokens=load_tokens,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    slot_idx_cache=slot_idx_cache,
                )
            )
            exp_data, exp_scales = expected_mkkv_layer_lengths(
                layer.quant, page.n_tokens, page.n_kv_heads, layer.head_dim
            )
            for side_name, d_buf, s_buf in (
                ("K", layer.k_data, layer.k_scales_f16),
                ("V", layer.v_data, layer.v_scales_f16),
            ):
                if len(d_buf) != exp_data or len(s_buf) != exp_scales:
                    raise MongrelKVCodecError(
                        f"MKKV layer {layer.layer_id} {side_name} "
                        f"({layer.quant.value}) buffer length mismatch: "
                        f"data={len(d_buf)} (exp {exp_data}), "
                        f"scales={len(s_buf)} (exp {exp_scales})"
                    )
            resolved_items.append(
                (idx, binding, layer, kv_cache, h0, h1, kblk_ids, slot_offs)
            )
            gkey = (
                layer.quant,
                layer.head_dim,
                kv_cache.dtype,
                kv_cache.device,
                h0,
                h1,
            )
            groups.setdefault(gkey, []).append(idx)

        out_by_idx: list[
            tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
        ] = [None] * len(resolved_items)

        for (
            quant,
            head_dim,
            target_dtype,
            dev,
            h0,
            h1,
        ), item_indices in groups.items():
            n_layers_g = len(item_indices)
            local_heads = h1 - h0
            n_groups_hd = head_dim // 32

            if quant is KvQuantKind.BF16:
                full_shape = (page.n_tokens, page.n_kv_heads, head_dim)
                k_chunks = [
                    np.frombuffer(resolved_items[idx][2].k_data, dtype="<u2").reshape(
                        full_shape
                    )[src_start:t_end, h0:h1, :]
                    for idx in item_indices
                ]
                v_chunks = [
                    np.frombuffer(resolved_items[idx][2].v_data, dtype="<u2").reshape(
                        full_shape
                    )[src_start:t_end, h0:h1, :]
                    for idx in item_indices
                ]
                dev_u8, (k_span, v_span) = (
                    self._staging_pool.copy_grouped_chunks_to_device(
                        [k_chunks, v_chunks], dev
                    )
                )
                k_batched = (
                    dev_u8[k_span[0] : k_span[0] + k_span[1]]
                    .view(torch.int16)
                    .reshape(n_layers_g, load_tokens, local_heads, head_dim)
                )
                v_batched = (
                    dev_u8[v_span[0] : v_span[0] + v_span[1]]
                    .view(torch.int16)
                    .reshape(n_layers_g, load_tokens, local_heads, head_dim)
                )
                batched_kv = dequant_mkkv_bf16_kv_batched(
                    k_batched,
                    v_batched,
                    target_dtype,
                    what="MKKV BF16",
                    out_checks=out_checks,
                )
            elif quant is KvQuantKind.INT8_G32:
                q_full_sh = (page.n_tokens, page.n_kv_heads, n_groups_hd, 32)
                s_full_sh = (page.n_tokens, page.n_kv_heads, n_groups_hd)
                kq_chunks = [
                    np.frombuffer(resolved_items[idx][2].k_data, dtype=np.int8).reshape(
                        q_full_sh
                    )[src_start:t_end, h0:h1, :, :]
                    for idx in item_indices
                ]
                ks_chunks = [
                    np.frombuffer(
                        resolved_items[idx][2].k_scales_f16, dtype="<i2"
                    ).reshape(s_full_sh)[src_start:t_end, h0:h1, :]
                    for idx in item_indices
                ]
                vq_chunks = [
                    np.frombuffer(resolved_items[idx][2].v_data, dtype=np.int8).reshape(
                        q_full_sh
                    )[src_start:t_end, h0:h1, :, :]
                    for idx in item_indices
                ]
                vs_chunks = [
                    np.frombuffer(
                        resolved_items[idx][2].v_scales_f16, dtype="<i2"
                    ).reshape(s_full_sh)[src_start:t_end, h0:h1, :]
                    for idx in item_indices
                ]
                dev_u8, (kq_sp, ks_sp, vq_sp, vs_sp) = (
                    self._staging_pool.copy_grouped_chunks_to_device(
                        [kq_chunks, ks_chunks, vq_chunks, vs_chunks], dev
                    )
                )
                kq_batched = (
                    dev_u8[kq_sp[0] : kq_sp[0] + kq_sp[1]]
                    .view(torch.int8)
                    .reshape(n_layers_g, load_tokens, local_heads, n_groups_hd, 32)
                )
                ks_batched = (
                    dev_u8[ks_sp[0] : ks_sp[0] + ks_sp[1]]
                    .view(torch.int16)
                    .reshape(n_layers_g, load_tokens, local_heads, n_groups_hd)
                )
                vq_batched = (
                    dev_u8[vq_sp[0] : vq_sp[0] + vq_sp[1]]
                    .view(torch.int8)
                    .reshape(n_layers_g, load_tokens, local_heads, n_groups_hd, 32)
                )
                vs_batched = (
                    dev_u8[vs_sp[0] : vs_sp[0] + vs_sp[1]]
                    .view(torch.int16)
                    .reshape(n_layers_g, load_tokens, local_heads, n_groups_hd)
                )
                batched_kv = dequant_mkkv_int8_g32_kv_batched(
                    kq_batched,
                    ks_batched,
                    vq_batched,
                    vs_batched,
                    target_dtype,
                    validate_canonical=True,
                    what="MKKV INT8_G32",
                    out_checks=out_checks,
                )
            elif quant is KvQuantKind.INT4_G32:
                p_full_sh = (page.n_tokens, page.n_kv_heads, head_dim // 2)
                s_full_sh = (page.n_tokens, page.n_kv_heads, n_groups_hd)
                kp_chunks = [
                    np.frombuffer(resolved_items[idx][2].k_data, dtype=np.int8).reshape(
                        p_full_sh
                    )[src_start:t_end, h0:h1, :]
                    for idx in item_indices
                ]
                ks_chunks = [
                    np.frombuffer(
                        resolved_items[idx][2].k_scales_f16, dtype="<i2"
                    ).reshape(s_full_sh)[src_start:t_end, h0:h1, :]
                    for idx in item_indices
                ]
                vp_chunks = [
                    np.frombuffer(resolved_items[idx][2].v_data, dtype=np.int8).reshape(
                        p_full_sh
                    )[src_start:t_end, h0:h1, :]
                    for idx in item_indices
                ]
                vs_chunks = [
                    np.frombuffer(
                        resolved_items[idx][2].v_scales_f16, dtype="<i2"
                    ).reshape(s_full_sh)[src_start:t_end, h0:h1, :]
                    for idx in item_indices
                ]
                dev_u8, (kp_sp, ks_sp, vp_sp, vs_sp) = (
                    self._staging_pool.copy_grouped_chunks_to_device(
                        [kp_chunks, ks_chunks, vp_chunks, vs_chunks], dev
                    )
                )
                kp_batched = (
                    dev_u8[kp_sp[0] : kp_sp[0] + kp_sp[1]]
                    .view(torch.int8)
                    .reshape(n_layers_g, load_tokens, local_heads, head_dim // 2)
                )
                ks_batched = (
                    dev_u8[ks_sp[0] : ks_sp[0] + ks_sp[1]]
                    .view(torch.int16)
                    .reshape(n_layers_g, load_tokens, local_heads, n_groups_hd)
                )
                vp_batched = (
                    dev_u8[vp_sp[0] : vp_sp[0] + vp_sp[1]]
                    .view(torch.int8)
                    .reshape(n_layers_g, load_tokens, local_heads, head_dim // 2)
                )
                vs_batched = (
                    dev_u8[vs_sp[0] : vs_sp[0] + vs_sp[1]]
                    .view(torch.int16)
                    .reshape(n_layers_g, load_tokens, local_heads, n_groups_hd)
                )
                batched_kv = dequant_mkkv_int4_g32_kv_batched(
                    kp_batched,
                    ks_batched,
                    vp_batched,
                    vs_batched,
                    target_dtype,
                    what="MKKV INT4_G32",
                    out_checks=out_checks,
                )
            else:
                raise MongrelKVCodecError(f"Unsupported MKKV quant: {quant}")

            for g_i, idx in enumerate(item_indices):
                _, binding, _layer, kv_cache, _h0, _h1, kblk_ids, slot_offs = (
                    resolved_items[idx]
                )
                out_by_idx[idx] = (
                    binding.layer_name,
                    kv_cache,
                    kblk_ids,
                    slot_offs,
                    batched_kv[g_i],
                )

        return [item for item in out_by_idx if item is not None]

    def _stage_hybrid_kv_layers_batched(
        self,
        items: Sequence[
            tuple[
                _LayerBinding,
                bytes | bytearray | memoryview,
                bytes | bytearray | memoryview,
                str,
            ]
        ],
        *,
        kv_type: HybridKvType,
        n_pos: int,
        n_kv_heads: int,
        head_dim: int,
        task: MongrelKVLoadTask,
        tp_rank: int,
        tp_size: int,
        slot_idx_cache: dict[
            tuple[int, int, int, int, int, int], tuple[torch.Tensor, torch.Tensor]
        ],
        out_checks: list[tuple[str, torch.Tensor]] | None = None,
    ) -> list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Batch-stage MHSP/CHSP F16 or Q8_0 attention layers in one slab H2D
        + one batched GPU dequant pass."""
        if not items:
            return []
        head_bytes = kv_type.head_bytes(head_dim, family="hybrid KV")
        exp_bytes = n_pos * n_kv_heads * head_bytes
        resolved: list[
            tuple[
                int,
                _LayerBinding,
                bytes | bytearray | memoryview,
                bytes | bytearray | memoryview,
                str,
                torch.Tensor,
                int,
                int,
                torch.Tensor,
                torch.Tensor,
            ]
        ] = []
        groups: dict[tuple[torch.dtype, torch.device, int, int], list[int]] = {}
        for idx, (binding, k_raw, v_raw, what_prefix) in enumerate(items):
            if len(k_raw) != exp_bytes or len(v_raw) != exp_bytes:
                raise MongrelKVCodecError(
                    f"{what_prefix} KV byte length mismatch: "
                    f"K={len(k_raw)}, V={len(v_raw)}, expected {exp_bytes}"
                )
            kv_cache, _spec, h0, h1, kblk_ids, slot_offs = (
                self._resolve_and_validate_attn_target(
                    binding,
                    page_heads=n_kv_heads,
                    k_head_dim=head_dim,
                    v_head_dim=head_dim,
                    task=task,
                    start_token=0,
                    n_tokens=n_pos,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    slot_idx_cache=slot_idx_cache,
                )
            )
            resolved.append(
                (
                    idx,
                    binding,
                    k_raw,
                    v_raw,
                    what_prefix,
                    kv_cache,
                    h0,
                    h1,
                    kblk_ids,
                    slot_offs,
                )
            )
            groups.setdefault((kv_cache.dtype, kv_cache.device, h0, h1), []).append(idx)

        out_by_idx: list[
            tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
        ] = [None] * len(resolved)
        n_groups_hd = head_dim // 32

        for (target_dtype, dev, h0, h1), item_indices in groups.items():
            n_layers_g = len(item_indices)
            local_heads = h1 - h0
            if kv_type is HybridKvType.F16:
                full_sh = (n_pos, n_kv_heads, head_dim)
                k_chunks = [
                    np.frombuffer(resolved[idx][2], dtype="<i2").reshape(full_sh)[
                        :, h0:h1, :
                    ]
                    for idx in item_indices
                ]
                v_chunks = [
                    np.frombuffer(resolved[idx][3], dtype="<i2").reshape(full_sh)[
                        :, h0:h1, :
                    ]
                    for idx in item_indices
                ]
                dev_u8, (k_span, v_span) = (
                    self._staging_pool.copy_grouped_chunks_to_device(
                        [k_chunks, v_chunks], dev
                    )
                )
                k_batched = (
                    dev_u8[k_span[0] : k_span[0] + k_span[1]]
                    .view(torch.int16)
                    .reshape(n_layers_g, n_pos, local_heads, head_dim)
                )
                v_batched = (
                    dev_u8[v_span[0] : v_span[0] + v_span[1]]
                    .view(torch.int16)
                    .reshape(n_layers_g, n_pos, local_heads, head_dim)
                )
                batched_kv = dequant_hybrid_f16_kv_batched(
                    k_batched,
                    v_batched,
                    target_dtype,
                    what="Hybrid F16 KV",
                    out_checks=out_checks,
                )
            elif kv_type is HybridKvType.Q8_0:
                blk_sh = (n_pos, n_kv_heads, n_groups_hd, 34)
                k_chunks = [
                    np.frombuffer(resolved[idx][2], dtype=np.uint8).reshape(blk_sh)[
                        :, h0:h1, :, :
                    ]
                    for idx in item_indices
                ]
                v_chunks = [
                    np.frombuffer(resolved[idx][3], dtype=np.uint8).reshape(blk_sh)[
                        :, h0:h1, :, :
                    ]
                    for idx in item_indices
                ]
                dev_u8, (k_span, v_span) = (
                    self._staging_pool.copy_grouped_chunks_to_device(
                        [k_chunks, v_chunks], dev
                    )
                )
                k_batched = dev_u8[k_span[0] : k_span[0] + k_span[1]].reshape(
                    n_layers_g, n_pos, local_heads, n_groups_hd, 34
                )
                v_batched = dev_u8[v_span[0] : v_span[0] + v_span[1]].reshape(
                    n_layers_g, n_pos, local_heads, n_groups_hd, 34
                )
                batched_kv = dequant_hybrid_q8_0_kv_batched(
                    k_batched,
                    v_batched,
                    target_dtype,
                    what="Hybrid Q8_0 KV",
                    out_checks=out_checks,
                )
            else:
                raise MongrelKVCodecError(f"Unsupported hybrid kv_type {kv_type!r}")

            for g_i, idx in enumerate(item_indices):
                _, binding, _, _, _, kv_cache, _, _, kblk_ids, slot_offs = resolved[idx]
                out_by_idx[idx] = (
                    binding.layer_name,
                    kv_cache,
                    kblk_ids,
                    slot_offs,
                    batched_kv[g_i],
                )

        return [item for item in out_by_idx if item is not None]

    def _stage_mamba_layers_batched(
        self,
        items: Sequence[
            tuple[
                _LayerBinding,
                np.ndarray | None,
                bytes | memoryview | None,
                np.ndarray | None,
            ]
        ],
        *,
        conv_shape_sd: tuple[int, int],
        ssm_shape_src: tuple[int, int, int],
        recurrent_quant: HybridRecurrentQuant,
        task: MongrelKVLoadTask,
        end_token: int,
        tp_rank: int,
        tp_size: int,
        conv_component_spec: tuple[str, tuple[int, ...]],
        allow_gdn_transpose: bool | None,
        out_checks: list[tuple[str, torch.Tensor]] | None = None,
    ) -> tuple[
        list[tuple[str, list[tuple[torch.Tensor, int, torch.Tensor]]]],
        list[tuple[str, str, tuple[torch.Tensor | None, ...]]],
    ]:
        """Batch-stage ALL Mamba/GDN layers (e.g. 30 Qwen4 GDN layers) in one
        reusable pinned slab H2D + one batched GPU canonical ``Int8Group32``
        dequantization (zero CPU ``decode_hybrid_int8_g32`` and zero unpinned
        per-layer bounce copies)."""
        assert self._kv_caches is not None
        if not items:
            return [], []

        d_conv_m1, full_conv_dim = conv_shape_sd
        n_heads, d1, d2 = ssm_shape_src
        state_el = n_heads * d1 * d2
        num_spec = self._speculative_num_tokens()

        # Phase A: Validate bindings & prepare conv arrays + raw SSM chunks.
        layer_meta: list[
            tuple[
                _LayerBinding,
                torch.Tensor,
                torch.Tensor,
                tuple[torch.Tensor, ...],
                tuple[int, ...],
                np.ndarray | None,
                bytes | memoryview | None,
                np.ndarray | None,
            ]
        ] = []
        for binding, conv_f32, raw_ssm_bytes, decoded_ssm_f32 in items:
            kv_cache = self._kv_caches.get(binding.layer_name)
            if kv_cache is None:
                raise MongrelKVCodecError(
                    f"Mamba/GDN layer {binding.layer_name!r} missing from KVCacheViews"
                )
            spec = binding.spec
            assert isinstance(spec, MambaSpec)
            states = spec.split_states(kv_cache)
            conv_view, ssm_view, replay_states = _check_supported_mamba_state_dtypes(
                binding, states, expect_ssm=True
            )
            assert ssm_view is not None
            block_ids = self._resolve_mamba_block_ids_for_load(
                binding, task, end_token, conv_view.shape[0]
            )
            conv_ready: np.ndarray | None = None
            if conv_f32 is not None:
                conv_2d = conv_f32.reshape(d_conv_m1, full_conv_dim)
                if tp_size > 1 and not getattr(spec, "tp_replicated", False):
                    conv_2d = self._shard_conv_state_for_tp(
                        conv_2d,
                        tp_rank=tp_rank,
                        tp_size=tp_size,
                        component_spec=conv_component_spec,
                        layer_name=binding.layer_name,
                    )
                dst_shape = tuple(conv_view.shape[1:])
                conv_ready = _adapt_conv_state_for_dst(
                    conv_2d,
                    dst_shape=dst_shape,
                    num_spec=num_spec,
                    layer_name=binding.layer_name,
                )
            layer_meta.append(
                (
                    binding,
                    conv_view,
                    ssm_view,
                    replay_states,
                    block_ids,
                    conv_ready,
                    raw_ssm_bytes,
                    decoded_ssm_f32,
                )
            )

        # Phase B: Pack ALL convs + raw SSM payloads per device into 1 slab H2D!
        dev = layer_meta[0][1].device
        expected_raw_ssm_bytes = recurrent_quant.encoded_byte_len(
            state_el, "Hybrid recurrent state"
        )
        all_same_dev = all(
            m[1].device == dev and m[2].device == dev for m in layer_meta
        )
        homogeneous_raw_int8 = (
            recurrent_quant is HybridRecurrentQuant.INT8_G32
            and all_same_dev
            and all(
                m[2].dtype == layer_meta[0][2].dtype and m[6] is not None
                for m in layer_meta
            )
        )
        chunk_groups: list[list[bytes | memoryview | np.ndarray]] = []
        conv_chunk_idx: list[int | None] = []
        ssm_chunk_idx: list[int] = []
        ssm_chunk_kind: list[str] = []
        ssm_batch_group_idx: int | None = None
        raw_int8_batch_chunks: list[bytes | memoryview | np.ndarray] = []

        for _b, _cv, _sv, _rs, _bid, conv_ready, raw_ssm, dec_ssm in layer_meta:
            if conv_ready is not None:
                conv_chunk_idx.append(len(chunk_groups))
                chunk_groups.append([conv_ready])
            else:
                conv_chunk_idx.append(None)
            if raw_ssm is not None:
                if len(raw_ssm) != expected_raw_ssm_bytes:
                    raise MongrelKVCodecError(
                        f"Hybrid recurrent state byte length {len(raw_ssm)} != "
                        f"expected {expected_raw_ssm_bytes}"
                    )
                if homogeneous_raw_int8:
                    raw_int8_batch_chunks.append(raw_ssm)
                    ssm_chunk_idx.append(-1)
                else:
                    ssm_chunk_idx.append(len(chunk_groups))
                    chunk_groups.append([raw_ssm])
                ssm_chunk_kind.append(f"raw_{recurrent_quant.value}")
            elif dec_ssm is not None:
                ssm_chunk_idx.append(len(chunk_groups))
                chunk_groups.append([np.ascontiguousarray(dec_ssm, dtype=np.float32)])
                ssm_chunk_kind.append("dec_f32")
            else:
                raise MongrelKVCodecError(
                    "Hybrid recurrent layer missing both raw and decoded SSM state"
                )

        if homogeneous_raw_int8:
            ssm_batch_group_idx = len(chunk_groups)
            chunk_groups.append(raw_int8_batch_chunks)

        dev_u8, spans = self._staging_pool.copy_grouped_chunks_to_device(
            chunk_groups, dev
        )

        # Aggregate ALL device validation flags (canonical INT8, conv/SSM
        # finiteness, narrowing casts) so the entire recurrent batch performs
        # at most ONE host synchronization on the happy path (or zero when
        # caller aggregates across the full page via ``out_checks``).
        nonfinite_checks: list[tuple[str, torch.Tensor]] = (
            out_checks if out_checks is not None else []
        )

        batched_ssm_flat: torch.Tensor | None = None
        if homogeneous_raw_int8:
            assert ssm_batch_group_idx is not None
            ssm_off, ssm_ln = spans[ssm_batch_group_idx]
            raw_batched = dev_u8[ssm_off : ssm_off + ssm_ln].reshape(
                len(layer_meta), expected_raw_ssm_bytes
            )
            batched_ssm_flat = dequant_hybrid_int8_g32_recurrent_batched(
                raw_batched,
                state_el,
                layer_meta[0][2].dtype,
                what="Hybrid recurrent state",
                out_checks=nonfinite_checks,
            )

        staged_copies: list[
            tuple[str, list[tuple[torch.Tensor, int, torch.Tensor]]]
        ] = []
        cache_sources: list[tuple[str, str, tuple[torch.Tensor | None, ...]]] = []

        for i, (
            binding,
            conv_view,
            ssm_view,
            replay_states,
            block_ids,
            conv_ready,
            _raw_s,
            _dec_s,
        ) in enumerate(layer_meta):
            writes: list[tuple[torch.Tensor, int, torch.Tensor]] = []
            conv_t_owned: torch.Tensor | None = None
            ci = conv_chunk_idx[i]
            if ci is not None and conv_ready is not None:
                off, ln = spans[ci]
                c_f32 = (
                    dev_u8[off : off + ln].view(torch.float32).reshape(conv_ready.shape)
                )
                nonfinite_checks.append(
                    (
                        (
                            f"Layer {binding.layer_name} conv state contains "
                            "non-finite value"
                        ),
                        ~torch.all(torch.isfinite(c_f32)),
                    )
                )
                if conv_view.dtype == torch.float32:
                    conv_t_owned = c_f32.clone()
                else:
                    conv_t_owned = c_f32.to(dtype=conv_view.dtype)
                    nonfinite_checks.append(
                        (
                            (
                                f"Layer {binding.layer_name} conv cast to "
                                f"{conv_view.dtype} produced non-finite value"
                            ),
                            ~torch.all(torch.isfinite(conv_t_owned)),
                        )
                    )
                if conv_t_owned.device != conv_view.device:
                    conv_t_owned = conv_t_owned.to(conv_view.device)
                for bid in block_ids:
                    writes.append((conv_view, bid, conv_t_owned))

            if batched_ssm_flat is not None:
                ssm_3d = batched_ssm_flat[i].reshape(n_heads, d1, d2)
            else:
                si = ssm_chunk_idx[i]
                off, ln = spans[si]
                kind = ssm_chunk_kind[i]
                if kind == "raw_int8_g32":
                    raw_row = dev_u8[off : off + ln].unsqueeze(0)
                    ssm_3d = dequant_hybrid_int8_g32_recurrent_batched(
                        raw_row,
                        state_el,
                        ssm_view.dtype,
                        what=f"Layer {binding.layer_name} recurrent state",
                        out_checks=nonfinite_checks,
                    )[0].reshape(n_heads, d1, d2)
                elif kind == "raw_bf16":
                    u16 = (
                        dev_u8[off : off + ln]
                        .view(torch.int16)
                        .reshape(n_heads, d1, d2)
                    )
                    nonfinite_checks.append(
                        (
                            (
                                f"Layer {binding.layer_name} BF16 SSM contains "
                                "non-finite value"
                            ),
                            torch.any((u16.to(torch.int32) & 0x7F80) == 0x7F80),
                        )
                    )
                    s_bf16 = u16.view(torch.bfloat16)
                    if ssm_view.dtype == torch.bfloat16:
                        ssm_3d = s_bf16.clone()
                    else:
                        ssm_3d = s_bf16.to(dtype=ssm_view.dtype)
                        nonfinite_checks.append(
                            (
                                (
                                    f"Layer {binding.layer_name} SSM cast to "
                                    f"{ssm_view.dtype} produced non-finite value"
                                ),
                                ~torch.all(torch.isfinite(ssm_3d)),
                            )
                        )
                else:
                    # "raw_fp32" or "dec_f32": little-endian float32 payload
                    s_f32 = (
                        dev_u8[off : off + ln]
                        .view(torch.float32)
                        .reshape(n_heads, d1, d2)
                    )
                    nonfinite_checks.append(
                        (
                            f"Layer {binding.layer_name} SSM contains non-finite value",
                            ~torch.all(torch.isfinite(s_f32)),
                        )
                    )
                    if ssm_view.dtype == torch.float32:
                        ssm_3d = s_f32.clone()
                    else:
                        ssm_3d = s_f32.to(dtype=ssm_view.dtype)
                        nonfinite_checks.append(
                            (
                                (
                                    f"Layer {binding.layer_name} SSM cast to "
                                    f"{ssm_view.dtype} produced non-finite value"
                                ),
                                ~torch.all(torch.isfinite(ssm_3d)),
                            )
                        )

            dst_shape = tuple(ssm_view.shape[1:])
            if tp_size > 1:
                if n_heads != dst_shape[0] * tp_size:
                    raise MongrelKVCodecError(
                        f"Recurrent state n_heads={n_heads} incompatible with "
                        f"{binding.layer_name} local heads={dst_shape[0]} "
                        f"(tp_size={tp_size})"
                    )
                h0 = tp_rank * dst_shape[0]
                ssm_3d = ssm_3d[h0 : h0 + dst_shape[0]]

            if allow_gdn_transpose is True or (
                allow_gdn_transpose is None
                and tuple(ssm_3d.shape) != dst_shape
                and (ssm_3d.shape[0], ssm_3d.shape[2], ssm_3d.shape[1]) == dst_shape
            ):
                ssm_3d = ssm_3d.permute(0, 2, 1)

            if tuple(ssm_3d.shape) != dst_shape:
                raise MongrelKVCodecError(
                    f"Recurrent state shape {tuple(ssm_3d.shape)} incompatible "
                    f"with {binding.layer_name} dst_shape={dst_shape}"
                )
            # Materialize an independently owned compact shard when TP-sliced
            # (or viewing a larger multi-head buffer) so cached TP shards never
            # retain full multi-rank allocations outside budget accounting.
            if tp_size > 1:
                ssm_t_owned = ssm_3d.clone(memory_format=torch.contiguous_format)
            else:
                ssm_t_owned = ssm_3d.contiguous()
            if ssm_t_owned.device != ssm_view.device:
                ssm_t_owned = ssm_t_owned.to(ssm_view.device)
            for bid in block_ids:
                writes.append((ssm_view, bid, ssm_t_owned))

            for r_view in replay_states:
                r_zero = torch.zeros(
                    r_view.shape[1:], dtype=r_view.dtype, device=r_view.device
                )
                for bid in block_ids:
                    writes.append((r_view, bid, r_zero))
            staged_copies.append((binding.layer_name, writes))
            cache_sources.append(
                (binding.layer_name, "mamba_state", (conv_t_owned, ssm_t_owned))
            )

        if out_checks is None and nonfinite_checks:
            flush_validation_checks(nonfinite_checks)

        return staged_copies, cache_sources

    def _materialize_hydrated_cache_hit(
        self,
        entry: _HydratedPageEntry,
        *,
        page_spec: MongrelKVPageLoadSpec,
        task: MongrelKVLoadTask,
        slot_idx_cache: dict[
            tuple[int, int, int, int, int, int], tuple[torch.Tensor, torch.Tensor]
        ],
    ) -> tuple[
        list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        list[tuple[str, list[tuple[torch.Tensor, int, torch.Tensor]]]],
    ]:
        """Bind immutable cached hydrated source tensors onto ``task``'s fresh
        destination blocks (never aliasing or mutating cached tensors)."""
        assert self._kv_caches is not None
        if entry.n_tokens != page_spec.n_tokens:
            raise MongrelKVCodecError(
                f"Hydrated cache n_tokens mismatch ({entry.n_tokens} != "
                f"{page_spec.n_tokens})"
            )
        src_start = page_spec.source_token_start
        load_tokens = page_spec.effective_load_tokens
        is_partial = src_start != 0 or load_tokens != entry.n_tokens
        if is_partial:
            if entry.magic != MONGREL_KV_MAGIC:
                raise MongrelKVCodecError(
                    "Partial-overlap slice-injection is unsupported for hybrid pages"
                )
            if entry.mkkv_has_local_layers or task.unpopulated_swa_group_ids:
                raise MongrelKVCodecError(
                    "Partial-overlap slice-injection is unsupported for "
                    "MKKV scopes with SWA / compact-skip groups"
                )
            if (
                type(src_start) is not int
                or type(load_tokens) is not int
                or src_start < 0
                or load_tokens <= 0
                or src_start + load_tokens > entry.n_tokens
            ):
                raise MongrelKVCodecError(
                    f"Invalid MKKV slice [{src_start}, {src_start + load_tokens}) "
                    f"for cached page n_tokens={entry.n_tokens}"
                )

        hit_attn: list[
            tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = []
        hit_blocks: list[tuple[str, list[tuple[torch.Tensor, int, torch.Tensor]]]] = []

        for layer_name, src_t, is_comp_idx in entry.attn_sources:
            binding = self._layer_bindings.get(
                layer_name
            ) or self._draft_layer_bindings.get(layer_name)
            kv_cache = self._kv_caches.get(layer_name)
            if binding is None or kv_cache is None:
                raise MongrelKVCodecError(
                    f"Cached layer {layer_name!r} missing from KVCacheViews"
                )
            if is_comp_idx:
                spec = binding.spec
                assert isinstance(spec, MLAAttentionSpec)
                n_pool = int(src_t.shape[0])
                num_states = int(spec.num_states)
                kernel_states = int(kv_cache.shape[2])
                num_kblocks = int(kv_cache.shape[0])
                ckey = (
                    binding.group_id,
                    num_states,
                    kernel_states,
                    0,
                    n_pool,
                    num_kblocks,
                )
                cached_idx = slot_idx_cache.get(ckey)
                if cached_idx is None:
                    cached_idx = self._compute_attn_slot_indices(
                        task.block_ids_by_group[binding.group_id],
                        num_states,
                        kernel_states,
                        0,
                        n_pool,
                        num_kblocks,
                    )
                    slot_idx_cache[ckey] = cached_idx
                kblk_ids, slot_offs = cached_idx
                hit_attn.append((layer_name, kv_cache, kblk_ids, slot_offs, src_t))
            else:
                dst_start = page_spec.token_offset + src_start
                use_src = (
                    src_t[src_start : src_start + load_tokens] if is_partial else src_t
                )
                dst_count = load_tokens if is_partial else int(use_src.shape[0])
                num_kblocks = int(kv_cache.shape[0])
                kernel_bs = int(kv_cache.shape[2])
                ckey = (
                    binding.group_id,
                    binding.group_block_size,
                    kernel_bs,
                    dst_start,
                    dst_count,
                    num_kblocks,
                )
                cached_idx = slot_idx_cache.get(ckey)
                if cached_idx is None:
                    cached_idx = self._compute_attn_slot_indices(
                        task.block_ids_by_group[binding.group_id],
                        binding.group_block_size,
                        kernel_bs,
                        dst_start,
                        dst_count,
                        num_kblocks,
                    )
                    slot_idx_cache[ckey] = cached_idx
                kblk_ids, slot_offs = cached_idx
                hit_attn.append((layer_name, kv_cache, kblk_ids, slot_offs, use_src))

        for layer_name, kind, state_tensors in entry.block_sources:
            binding = self._layer_bindings.get(
                layer_name
            ) or self._draft_layer_bindings.get(layer_name)
            kv_cache = self._kv_caches.get(layer_name)
            if binding is None or kv_cache is None:
                raise MongrelKVCodecError(
                    f"Cached state layer {layer_name!r} missing from KVCacheViews"
                )
            if kind == "qsa_raw_indexer":
                group_blocks = task.block_ids_by_group[binding.group_id]
                if not group_blocks:
                    raise MongrelKVCodecError(
                        f"No circular-buffer block allocated for {layer_name}"
                    )
                block_id = int(group_blocks[0])
                if block_id <= 0 or block_id >= kv_cache.shape[0]:
                    raise MongrelKVCodecError(
                        f"Invalid QSA raw indexer block_id={block_id}"
                    )
                assert state_tensors[0] is not None
                hit_blocks.append(
                    (layer_name, [(kv_cache, block_id, state_tensors[0])])
                )
            elif kind == "mamba_state":
                spec = binding.spec
                assert isinstance(spec, MambaSpec)
                conv_t, ssm_t = state_tensors[0], state_tensors[1]
                states = spec.split_states(kv_cache)
                conv_view, ssm_view, replay_states = (
                    _check_supported_mamba_state_dtypes(
                        binding, states, expect_ssm=(ssm_t is not None)
                    )
                )
                block_ids = self._resolve_mamba_block_ids_for_load(
                    binding, task, entry.n_tokens, conv_view.shape[0]
                )
                writes: list[tuple[torch.Tensor, int, torch.Tensor]] = []
                if conv_t is not None:
                    for bid in block_ids:
                        writes.append((conv_view, bid, conv_t))
                if ssm_t is not None:
                    assert ssm_view is not None
                    for bid in block_ids:
                        writes.append((ssm_view, bid, ssm_t))
                for r_view in replay_states:
                    r_zero = torch.zeros(
                        r_view.shape[1:],
                        dtype=r_view.dtype,
                        device=r_view.device,
                    )
                    for bid in block_ids:
                        writes.append((r_view, bid, r_zero))
                hit_blocks.append((layer_name, writes))
            else:
                raise MongrelKVCodecError(f"Unknown cached block kind {kind!r}")

        return hit_attn, hit_blocks

    def _execute_load_task(self, task: MongrelKVLoadTask) -> None:
        if task.forced_error is not None:
            raise MongrelKVCodecError(task.forced_error)
        self._check_supported_execution_topology()
        if self._kv_caches is None:
            raise MongrelKVError(
                "register_kv_caches must be called before start_load_kv"
            )
        tp_rank, tp_size = _get_tp_rank_and_size()

        # Phase 1: Stage and validate EVERY tensor before mutating live KV cache.
        staged_attn: list[
            tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = []
        staged_block_copies: list[
            tuple[str, list[tuple[torch.Tensor, int, torch.Tensor]]]
        ] = []
        staged_swa_zeros = self._stage_unpopulated_swa_zero_blocks(task)
        has_mkkv_page = False
        slot_idx_cache: dict[
            tuple[int, int, int, int, int, int], tuple[torch.Tensor, torch.Tensor]
        ] = {}
        custom_stage_mamba = "_stage_mamba_write" in self.__dict__
        custom_read_worker = "_read_and_verify_page_on_worker" in self.__dict__

        def _decode_and_stage_page(
            read_lease: _ReadBufferLease,
            page_spec: MongrelKVPageLoadSpec,
            cache_key: tuple[Any, ...],
            can_bypass_disk_on_hit: bool,
            can_try_stat_verified: bool,
            worker_stat_key: tuple[Any, ...] | None,
            worker_resolved_path: str | None,
            worker_page_stat_box: list[FileStatIdentity | None],
            page_checks: list[tuple[str, torch.Tensor]],
            page_attn_sources: list[tuple[str, torch.Tensor, bool]],
            page_block_sources: list[tuple[str, str, tuple[torch.Tensor | None, ...]]],
        ) -> tuple[bool, bool, bool, HybridEnvelope | None]:
            """Decode and stage one page in an isolated local frame so every
            decoded ``memoryview`` slice is released before ``read_lease``
            exits and returns the pre-faulted buffer to ``_read_buf_pool``."""
            assert self._kv_caches is not None
            local_cached_entry: _HydratedPageEntry | None = None
            verified_fast_blob: bytes | bytearray | memoryview | None = None
            if not custom_read_worker:
                matched_fast, fast_blob = self._try_load_verified_blob_fast(
                    page_spec,
                    scratch_buf=read_lease.buf,
                    stat_out=worker_page_stat_box if can_try_stat_verified else None,
                )
                if matched_fast:
                    read_lease.record(fast_blob)
                    verified_fast_blob = fast_blob
                    if not custom_stage_mamba and not can_bypass_disk_on_hit:
                        local_cached_entry = self._worker_hydrated_cache.get(cache_key)
                        if (
                            local_cached_entry is not None
                            and can_try_stat_verified
                            and worker_stat_key is not None
                            and worker_resolved_path is not None
                            and worker_page_stat_box
                            and worker_page_stat_box[0] is not None
                        ):
                            st_p = worker_page_stat_box[0]
                            assert st_p is not None
                            self._worker_stat_path_cache.put(
                                worker_stat_key,
                                _WorkerStatPathMetadata(
                                    resolved_path=worker_resolved_path,
                                    file_id=st_p,
                                    sha256=page_spec.expected_sha256.strip().lower(),
                                    crc32=parse_crc32(page_spec.expected_crc32),
                                ),
                                512,
                            )

            if local_cached_entry is not None:
                hit_mkkv = local_cached_entry.magic == MONGREL_KV_MAGIC
                hit_attn, hit_blocks = self._materialize_hydrated_cache_hit(
                    local_cached_entry,
                    page_spec=page_spec,
                    task=task,
                    slot_idx_cache=slot_idx_cache,
                )
                staged_attn.extend(hit_attn)
                staged_block_copies.extend(hit_blocks)
                return True, hit_mkkv, False, None

            use_raw_recurrent = not custom_stage_mamba and page_spec.magic in (
                MHSP_MAGIC,
                CHSP_MAGIC,
            )
            if verified_fast_blob is not None:
                page = decode_any_page(
                    verified_fast_blob,
                    strict_bolt_geometry=self._strict_bolt_geometry,
                    validate_numeric=False,
                    decode_recurrent_states=(not use_raw_recurrent),
                    max_blob_bytes=self._max_page_bytes,
                    max_decoded_bytes=self._max_decoded_bytes,
                )
            else:
                page = self._read_and_verify_page_on_worker(
                    page_spec,
                    decode_recurrent_states=(not use_raw_recurrent),
                )
            delta_pos = page_spec.token_offset - page_spec.captured_token_origin

            if isinstance(page, MkkvPage):
                if page.n_tokens != page_spec.n_tokens:
                    raise MongrelKVCodecError(
                        f"MKKV n_tokens changed ({page.n_tokens} != "
                        f"{page_spec.n_tokens})"
                    )
                is_partial_slice = (
                    page_spec.source_token_start != 0
                    or page_spec.effective_load_tokens != page.n_tokens
                )
                if is_partial_slice and (
                    page.has_local_layers or task.unpopulated_swa_group_ids
                ):
                    raise MongrelKVCodecError(
                        "Partial-overlap slice-injection is unsupported for "
                        "MKKV scopes with SWA / compact-skip groups"
                    )
                if delta_pos != 0 and page.has_local_layers:
                    raise MongrelKVCodecError(
                        "Non-zero RoPE delta is unsupported for MKKV scopes "
                        "containing local SWA layers"
                    )
                resolved_mkkv_layers: list[tuple[_LayerBinding, MkkvLayerBlob]] = []
                covered_global_names: set[str] = set()
                covered_global_cache_ids: set[int] = set()
                for layer in page.layers:
                    binding = self._resolve_attention_binding(layer.layer_id)
                    if binding is None:
                        raise MongrelKVCodecError(
                            f"MKKV layer {layer.layer_id} out of range for model"
                        )
                    if (not binding.is_sliding_window) != layer.is_global:
                        raise MongrelKVCodecError(
                            f"MKKV layer {layer.layer_id} global/SWA mismatch"
                        )
                    if not binding.is_sliding_window:
                        covered_global_names.add(binding.layer_name)
                        kv_c = self._kv_caches.get(binding.layer_name)
                        if kv_c is not None:
                            covered_global_cache_ids.add(id(kv_c))
                    resolved_mkkv_layers.append((binding, layer))
                self._check_mkkv_global_layer_coverage(
                    page, covered_global_names, covered_global_cache_ids
                )
                # On policy_matched fast-path, decode_any_page skips
                # full-blob CPU numeric scan because batched GPU dequant
                # checks every loaded byte; if only a slice or TP shard
                # is loaded, validate the full wire page so out-of-slice
                # or out-of-shard corrupt bytes still fail closed
                # (spec/SECURITY.md §3.3).
                if verified_fast_blob is not None and (is_partial_slice or tp_size > 1):
                    page.validate_numeric()
                mkkv_staged = self._stage_mkkv_layers_batched(
                    resolved_mkkv_layers,
                    page,
                    page_spec=page_spec,
                    delta_pos=delta_pos,
                    task=task,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    slot_idx_cache=slot_idx_cache,
                    out_checks=page_checks,
                )
                for lname, kv_c, kb, so, kv_t in mkkv_staged:
                    src_dev = (
                        kv_t
                        if kv_t.device == kv_c.device
                        else kv_t.to(kv_c.device, non_blocking=True)
                    )
                    staged_attn.append((lname, kv_c, kb, so, src_dev))
                    if not is_partial_slice:
                        page_attn_sources.append((lname, src_dev, False))
                return False, True, page.has_local_layers, None

            if isinstance(page, Qwen4StatePage):
                if page_spec.token_offset != 0 or page_spec.captured_token_origin != 0:
                    raise MongrelKVCodecError(
                        "MHSP recurrent-state pages require token_offset=0 "
                        "and captured_token_origin=0"
                    )
                n_pos = page.envelope.n_pos
                if n_pos != page_spec.n_tokens:
                    raise MongrelKVCodecError(
                        f"MHSP n_pos changed ({n_pos} != {page_spec.n_tokens})"
                    )
                if (
                    page_spec.source_token_start != 0
                    or page_spec.effective_load_tokens != n_pos
                ):
                    raise MongrelKVCodecError(
                        "Partial-overlap slice-injection is unsupported for "
                        "MHSP recurrent-state pages"
                    )
                hdr = page.header
                qsa_kv_items: list[
                    tuple[
                        _LayerBinding,
                        bytes | bytearray | memoryview,
                        bytes | bytearray | memoryview,
                        str,
                    ]
                ] = []
                qsa_comp_idx_items: list[tuple[_LayerBinding, np.ndarray, int]] = []
                gdn_batch_items: list[
                    tuple[
                        _LayerBinding,
                        np.ndarray | None,
                        bytes | memoryview | None,
                        np.ndarray | None,
                    ]
                ] = []

                if verified_fast_blob is not None:
                    if not np.all(np.isfinite(page.last_h_nextn)):
                        raise MongrelKVCodecError(
                            "MHSP last_h_nextn contains non-finite values"
                        )
                    if not np.all(np.isfinite(page.ple_conv)):
                        raise MongrelKVCodecError(
                            "MHSP PLE conv contains non-finite values"
                        )
                    if tp_size > 1:
                        for layer_state in page.layers:
                            if layer_state.gdn is not None and (
                                layer_state.gdn.conv_state is not None
                                and not np.all(np.isfinite(layer_state.gdn.conv_state))
                            ):
                                raise MongrelKVCodecError(
                                    f"MHSP layer {layer_state.row.layer_id} "
                                    "non-finite conv state"
                                )
                            if (
                                layer_state.k_bytes is not None
                                and layer_state.v_bytes is not None
                            ):
                                _validate_hybrid_kv_bytes_finite(
                                    layer_state.k_bytes,
                                    hdr.kv_type,
                                    f"MHSP layer {layer_state.row.layer_id} K",
                                )
                                _validate_hybrid_kv_bytes_finite(
                                    layer_state.v_bytes,
                                    hdr.kv_type,
                                    f"MHSP layer {layer_state.row.layer_id} V",
                                )

                for layer_state in page.layers:
                    row = layer_state.row
                    if row.layer_type == MHSP_LAYER_TYPE_QSA:
                        if not (row.presence & MHSP_PRESENCE_KV) or (
                            layer_state.k_bytes is None or layer_state.v_bytes is None
                        ):
                            raise MongrelKVCodecError(
                                f"MHSP QSA layer {row.layer_id} missing KV payload"
                            )
                        binding = self._resolve_attention_binding(row.layer_id)
                        if binding is None:
                            raise MongrelKVCodecError(
                                f"MHSP QSA layer {row.layer_id} not in KV caches"
                            )
                        qsa_kv_items.append(
                            (
                                binding,
                                layer_state.k_bytes,
                                layer_state.v_bytes,
                                f"MHSP layer {row.layer_id}",
                            )
                        )
                        raw_idx_b, comp_idx_b, unknown_idx = (
                            self._resolve_qsa_indexer_bindings(row.layer_id)
                        )
                        if unknown_idx:
                            raise MongrelKVCodecError(
                                f"MHSP QSA layer {row.layer_id} unsupported "
                                f"indexer cache(s) "
                                f"{[b.layer_name for b in unknown_idx]}"
                            )
                        if raw_idx_b is not None or comp_idx_b is not None:
                            if layer_state.indexer is None:
                                raise MongrelKVCodecError(
                                    f"MHSP QSA layer {row.layer_id} missing "
                                    "indexer payload"
                                )
                            if raw_idx_b is not None:
                                raw_staged = self._stage_qsa_raw_indexer_write(
                                    raw_idx_b,
                                    layer_state.indexer.ring,
                                    task=task,
                                    n_pos=n_pos,
                                    idx_hd=hdr.idx_hd,
                                    idx_kpool=hdr.idx_kpool,
                                )
                                dst_c, r_bid, buf_t = raw_staged[1][0]
                                buf_dev = (
                                    buf_t
                                    if buf_t.device == dst_c.device
                                    else buf_t.to(dst_c.device, non_blocking=True)
                                )
                                staged_block_copies.append(
                                    (raw_staged[0], [(dst_c, r_bid, buf_dev)])
                                )
                                page_block_sources.append(
                                    (
                                        raw_idx_b.layer_name,
                                        "qsa_raw_indexer",
                                        (buf_dev,),
                                    )
                                )
                            if comp_idx_b is not None:
                                qsa_comp_idx_items.append(
                                    (
                                        comp_idx_b,
                                        layer_state.indexer.pooled_keys,
                                        row.n_pool,
                                    )
                                )
                            if verified_fast_blob is not None and (
                                raw_idx_b is None or comp_idx_b is None
                            ):
                                if raw_idx_b is None and not np.all(
                                    np.isfinite(layer_state.indexer.ring)
                                ):
                                    raise MongrelKVCodecError(
                                        f"MHSP layer {row.layer_id} indexer "
                                        "ring contains non-finite value"
                                    )
                                if comp_idx_b is None and not np.all(
                                    np.isfinite(layer_state.indexer.pooled_keys)
                                ):
                                    raise MongrelKVCodecError(
                                        f"MHSP layer {row.layer_id} indexer "
                                        "pooled keys contain non-finite value"
                                    )
                        elif (
                            verified_fast_blob is not None
                            and layer_state.indexer is not None
                            and (
                                not np.all(np.isfinite(layer_state.indexer.ring))
                                or not np.all(
                                    np.isfinite(layer_state.indexer.pooled_keys)
                                )
                            )
                        ):
                            raise MongrelKVCodecError(
                                f"MHSP layer {row.layer_id} indexer contains "
                                "non-finite value"
                            )
                    elif row.layer_type == MHSP_LAYER_TYPE_GDN:
                        if (
                            layer_state.gdn is None
                            or layer_state.gdn.conv_state is None
                            or (
                                layer_state.gdn.state is None
                                and layer_state.gdn.raw_state_bytes is None
                            )
                        ):
                            raise MongrelKVCodecError(
                                f"MHSP GDN layer {row.layer_id} missing "
                                "conv_state or recurrent state"
                            )
                        binding = self._resolve_mamba_binding(row.layer_id)
                        if binding is None:
                            raise MongrelKVCodecError(
                                f"MHSP GDN layer {row.layer_id} not in KV caches"
                            )
                        if custom_stage_mamba:
                            assert layer_state.gdn.state is not None
                            staged_block_copies.append(
                                self._stage_mamba_write(
                                    binding,
                                    layer_state.gdn.conv_state,
                                    (hdr.gdn_dconv - 1, hdr.gdn_c),
                                    layer_state.gdn.state,
                                    (hdr.gdn_nv, hdr.gdn_dv, hdr.gdn_dk),
                                    task=task,
                                    end_token=n_pos,
                                    tp_rank=tp_rank,
                                    tp_size=tp_size,
                                    conv_component_spec=(
                                        "gdn",
                                        (
                                            hdr.gdn_nk,
                                            hdr.gdn_nv,
                                            hdr.gdn_dk,
                                            hdr.gdn_dv,
                                        ),
                                    ),
                                    allow_gdn_transpose=page_spec.gdn_state_transpose,
                                )
                            )
                        else:
                            gdn_batch_items.append(
                                (
                                    binding,
                                    layer_state.gdn.conv_state,
                                    layer_state.gdn.raw_state_bytes,
                                    layer_state.gdn.state,
                                )
                            )
                    elif row.layer_type == MHSP_LAYER_TYPE_MTP:
                        if self._is_speculative_decoding_enabled():
                            raise MongrelKVCodecError(
                                f"MHSP explicit MTP layer {row.layer_id} is "
                                "unsupported with speculative decoding "
                                "(fail closed)"
                            )
                        mtp_b = self._resolve_attention_binding(row.layer_id)
                        if mtp_b is not None and (
                            layer_state.k_bytes is not None
                            and layer_state.v_bytes is not None
                        ):
                            qsa_kv_items.append(
                                (
                                    mtp_b,
                                    layer_state.k_bytes,
                                    layer_state.v_bytes,
                                    f"MHSP MTP layer {row.layer_id}",
                                )
                            )
                        elif (
                            verified_fast_blob is not None
                            and layer_state.k_bytes is not None
                            and layer_state.v_bytes is not None
                        ):
                            _validate_hybrid_kv_bytes_finite(
                                layer_state.k_bytes,
                                hdr.kv_type,
                                f"MHSP MTP layer {row.layer_id} K",
                            )
                            _validate_hybrid_kv_bytes_finite(
                                layer_state.v_bytes,
                                hdr.kv_type,
                                f"MHSP MTP layer {row.layer_id} V",
                            )

                if qsa_kv_items:
                    qsa_staged = self._stage_hybrid_kv_layers_batched(
                        qsa_kv_items,
                        kv_type=hdr.kv_type,
                        n_pos=n_pos,
                        n_kv_heads=hdr.n_kv_heads,
                        head_dim=hdr.head_dim,
                        task=task,
                        tp_rank=tp_rank,
                        tp_size=tp_size,
                        slot_idx_cache=slot_idx_cache,
                        out_checks=page_checks,
                    )
                    for lname, kv_c, kb, so, kv_t in qsa_staged:
                        src_dev = (
                            kv_t
                            if kv_t.device == kv_c.device
                            else kv_t.to(kv_c.device, non_blocking=True)
                        )
                        staged_attn.append((lname, kv_c, kb, so, src_dev))
                        page_attn_sources.append((lname, src_dev, False))

                if qsa_comp_idx_items:
                    comp_staged = self._stage_qsa_compressed_indexers_batched(
                        qsa_comp_idx_items,
                        idx_hd=hdr.idx_hd,
                        idx_kpool=hdr.idx_kpool,
                        task=task,
                        slot_idx_cache=slot_idx_cache,
                        out_checks=page_checks,
                    )
                    for c_name, c_cache, c_kb, c_so, c_dev in comp_staged:
                        assert c_dev.device == c_cache.device
                        staged_attn.append((c_name, c_cache, c_kb, c_so, c_dev))
                        page_attn_sources.append((c_name, c_dev, True))

                if gdn_batch_items:
                    gdn_copies, gdn_cache_srcs = self._stage_mamba_layers_batched(
                        gdn_batch_items,
                        conv_shape_sd=(hdr.gdn_dconv - 1, hdr.gdn_c),
                        ssm_shape_src=(hdr.gdn_nv, hdr.gdn_dv, hdr.gdn_dk),
                        recurrent_quant=page.recurrent_quant,
                        task=task,
                        end_token=n_pos,
                        tp_rank=tp_rank,
                        tp_size=tp_size,
                        conv_component_spec=(
                            "gdn",
                            (hdr.gdn_nk, hdr.gdn_nv, hdr.gdn_dk, hdr.gdn_dv),
                        ),
                        allow_gdn_transpose=page_spec.gdn_state_transpose,
                        out_checks=page_checks,
                    )
                    staged_block_copies.extend(gdn_copies)
                    page_block_sources.extend(gdn_cache_srcs)

                ple_binding = self._resolve_ple_binding()
                if ple_binding is not None:
                    ple_state_len = (hdr.ple_conv_k - 1) * hdr.ple_ngram
                    ple_dim = hdr.hc * hdr.hidden
                    ple_staged = self._stage_mamba_write(
                        ple_binding,
                        page.ple_conv,
                        (ple_state_len, ple_dim),
                        None,
                        None,
                        task=task,
                        end_token=n_pos,
                        tp_rank=tp_rank,
                        tp_size=tp_size,
                        conv_component_spec=("replicated", ()),
                        allow_gdn_transpose=False,
                    )
                    if not custom_stage_mamba and ple_staged[1]:
                        pv, _bid, pt = ple_staged[1][0]
                        pt_dev = (
                            pt
                            if pt.device == pv.device
                            else pt.to(pv.device, non_blocking=True)
                        )
                        dev_writes = [
                            (sv, bid, pt_dev if src is pt else src)
                            for sv, bid, src in ple_staged[1]
                        ]
                        staged_block_copies.append((ple_staged[0], dev_writes))
                        page_block_sources.append(
                            (
                                ple_binding.layer_name,
                                "mamba_state",
                                (pt_dev, None),
                            )
                        )
                    else:
                        staged_block_copies.append(ple_staged)
                return False, False, False, page.envelope

            if isinstance(page, CascadeStatePage):
                if page_spec.token_offset != 0 or page_spec.captured_token_origin != 0:
                    raise MongrelKVCodecError(
                        "CHSP recurrent-state pages require token_offset=0 "
                        "and captured_token_origin=0"
                    )
                n_pos = page.envelope.n_pos
                if n_pos != page_spec.n_tokens:
                    raise MongrelKVCodecError(
                        f"CHSP n_pos changed ({n_pos} != {page_spec.n_tokens})"
                    )
                if (
                    page_spec.source_token_start != 0
                    or page_spec.effective_load_tokens != n_pos
                ):
                    raise MongrelKVCodecError(
                        "Partial-overlap slice-injection is unsupported for "
                        "CHSP recurrent-state pages"
                    )
                hdr = page.header
                if verified_fast_blob is not None and tp_size > 1:
                    for m_idx, mlayer in enumerate(page.mamba_layers):
                        if not np.all(np.isfinite(mlayer.conv_state)):
                            raise MongrelKVCodecError(
                                f"CHSP Mamba layer {m_idx} non-finite conv"
                            )
                    for a_idx, alayer in enumerate(page.attn_layers):
                        _validate_hybrid_kv_bytes_finite(
                            alayer.k_bytes,
                            hdr.kv_type,
                            f"CHSP layer {a_idx} K",
                        )
                        _validate_hybrid_kv_bytes_finite(
                            alayer.v_bytes,
                            hdr.kv_type,
                            f"CHSP layer {a_idx} V",
                        )
                mamba_bindings, attn_bindings = self._resolve_cascade_bindings(page)
                if custom_stage_mamba:
                    for binding, mlayer in zip(
                        mamba_bindings, page.mamba_layers, strict=True
                    ):
                        assert mlayer.ssm_state is not None
                        staged_block_copies.append(
                            self._stage_mamba_write(
                                binding,
                                mlayer.conv_state,
                                (hdr.ssm_conv_kernel - 1, hdr.conv_dim),
                                mlayer.ssm_state,
                                (
                                    hdr.ssm_n_heads,
                                    hdr.ssm_head_dim,
                                    hdr.ssm_state_size,
                                ),
                                task=task,
                                end_token=n_pos,
                                tp_rank=tp_rank,
                                tp_size=tp_size,
                                conv_component_spec=(
                                    "mamba2",
                                    (
                                        hdr.ssm_inner_size,
                                        hdr.ssm_n_groups,
                                        hdr.ssm_state_size,
                                    ),
                                ),
                                allow_gdn_transpose=False,
                            )
                        )
                elif mamba_bindings:
                    chsp_mamba_items = [
                        (
                            binding,
                            mlayer.conv_state,
                            mlayer.raw_state_bytes,
                            mlayer.ssm_state,
                        )
                        for binding, mlayer in zip(
                            mamba_bindings, page.mamba_layers, strict=True
                        )
                    ]
                    m_copies, m_cache_srcs = self._stage_mamba_layers_batched(
                        chsp_mamba_items,
                        conv_shape_sd=(hdr.ssm_conv_kernel - 1, hdr.conv_dim),
                        ssm_shape_src=(
                            hdr.ssm_n_heads,
                            hdr.ssm_head_dim,
                            hdr.ssm_state_size,
                        ),
                        recurrent_quant=page.recurrent_quant,
                        task=task,
                        end_token=n_pos,
                        tp_rank=tp_rank,
                        tp_size=tp_size,
                        conv_component_spec=(
                            "mamba2",
                            (
                                hdr.ssm_inner_size,
                                hdr.ssm_n_groups,
                                hdr.ssm_state_size,
                            ),
                        ),
                        allow_gdn_transpose=False,
                        out_checks=page_checks,
                    )
                    staged_block_copies.extend(m_copies)
                    page_block_sources.extend(m_cache_srcs)

                if attn_bindings:
                    chsp_kv_items = [
                        (
                            binding,
                            alayer.k_bytes,
                            alayer.v_bytes,
                            f"CHSP {binding.layer_name}",
                        )
                        for binding, alayer in zip(
                            attn_bindings, page.attn_layers, strict=True
                        )
                    ]
                    chsp_staged = self._stage_hybrid_kv_layers_batched(
                        chsp_kv_items,
                        kv_type=hdr.kv_type,
                        n_pos=n_pos,
                        n_kv_heads=hdr.n_kv_heads,
                        head_dim=hdr.head_dim,
                        task=task,
                        tp_rank=tp_rank,
                        tp_size=tp_size,
                        slot_idx_cache=slot_idx_cache,
                        out_checks=page_checks,
                    )
                    for lname, kv_c, kb, so, kv_t in chsp_staged:
                        src_dev = (
                            kv_t
                            if kv_t.device == kv_c.device
                            else kv_t.to(kv_c.device, non_blocking=True)
                        )
                        staged_attn.append((lname, kv_c, kb, so, src_dev))
                        page_attn_sources.append((lname, src_dev, False))
                return False, False, False, None

            raise MongrelKVCodecError(f"Unsupported page object: {type(page)}")

        for page_spec in task.pages:
            cache_key = self._build_worker_hydrated_cache_key(
                tenant_id=task.tenant_id,
                spec=page_spec,
                tp_rank=tp_rank,
                tp_size=tp_size,
            )
            policy_matched = (
                page_spec.scheduler_policy_digest is not None
                and self._security_policy.current_unix_ts is None
                and hmac.compare_digest(
                    page_spec.scheduler_policy_digest, self._policy_digest
                )
            )
            can_bypass_disk_on_hit = (
                not custom_stage_mamba
                and not custom_read_worker
                and not self._strict_disk_reverify
                and policy_matched
                and page_spec.source_kind == "file"
                and page_spec.immutable_snapshot
                and self._immutable_page_cache
            )
            can_try_stat_verified = (
                not custom_stage_mamba
                and not custom_read_worker
                and not self._strict_disk_reverify
                and not self._immutable_page_cache
                and policy_matched
                and page_spec.source_kind == "file"
                and bool(page_spec.path)
                and self._connector_config.stat_path_cache_max_entries > 0
                and self._connector_config.stat_path_cache_max_bytes > 0
            )

            cached_entry: _HydratedPageEntry | None = None
            worker_stat_key: tuple[Any, ...] | None = None
            worker_resolved_path: str | None = None
            worker_page_stat_box: list[FileStatIdentity | None] = []

            if can_bypass_disk_on_hit:
                cached_entry = self._worker_hydrated_cache.get(cache_key)
            elif can_try_stat_verified:
                assert page_spec.path is not None
                cur_w_id, cur_w_path = stat_confined_page_path(
                    page_spec.path,
                    self._allowed_page_dirs,
                    max_page_bytes=self._max_page_bytes,
                )
                worker_resolved_path = str(cur_w_path)
                worker_stat_key = (
                    task.tenant_id,
                    worker_resolved_path,
                    self._model_geometry_fingerprint,
                    self._kv_cache_geometry_signature,
                    self._policy_digest,
                    self._worker_cache_generation,
                )
                w_meta = self._worker_stat_path_cache.lookup_hit_only(worker_stat_key)
                if w_meta is None:
                    with self._stat_telemetry_lock:
                        self._worker_stat_misses += 1
                elif w_meta.file_id != cur_w_id:
                    self._worker_stat_path_cache.delete(worker_stat_key)
                    with self._stat_telemetry_lock:
                        self._worker_stat_stale += 1
                elif not _is_stat_identity_settled(cur_w_id):
                    self._worker_stat_path_cache.delete(worker_stat_key)
                    with self._stat_telemetry_lock:
                        self._worker_stat_misses += 1
                else:
                    # Verify caller digest pins in constant time BEFORE
                    # consulting hydrated cache (fail closed).
                    want_sha = page_spec.expected_sha256.strip().lower()
                    if not hmac.compare_digest(w_meta.sha256, want_sha):
                        raise MongrelKVSecurityError(
                            "MongrelKV request SHA-256 mismatch"
                        )
                    want_crc = parse_crc32(page_spec.expected_crc32)
                    if not hmac.compare_digest(
                        format_crc32_hex(w_meta.crc32),
                        format_crc32_hex(want_crc),
                    ):
                        raise MongrelKVSecurityError(
                            f"MongrelKV CRC32 mismatch: got "
                            f"0x{w_meta.crc32:08x}, "
                            f"expected 0x{want_crc:08x}"
                        )
                    hydrated_hit = self._worker_hydrated_cache.lookup_hit_only(
                        cache_key
                    )
                    if hydrated_hit is not None:
                        cached_entry = hydrated_hit
                        with self._stat_telemetry_lock:
                            self._worker_stat_hits += 1
                    else:
                        # Hydrated cache miss: evict stale metadata fail-closed
                        # and fall back to full disk read + SHA-256/CRC32.
                        self._worker_stat_path_cache.delete(worker_stat_key)
                        with self._stat_telemetry_lock:
                            self._worker_stat_misses += 1

            if cached_entry is not None:
                if cached_entry.magic == MONGREL_KV_MAGIC:
                    has_mkkv_page = True
                hit_attn, hit_blocks = self._materialize_hydrated_cache_hit(
                    cached_entry,
                    page_spec=page_spec,
                    task=task,
                    slot_idx_cache=slot_idx_cache,
                )
                staged_attn.extend(hit_attn)
                staged_block_copies.extend(hit_blocks)
                continue

            page_checks: list[tuple[str, torch.Tensor]] = []
            page_attn_sources: list[tuple[str, torch.Tensor, bool]] = []
            page_block_sources: list[
                tuple[str, str, tuple[torch.Tensor | None, ...]]
            ] = []

            with self._read_buf_pool.lease(task.tenant_id) as read_lease:
                (
                    was_cache_hit,
                    page_is_mkkv,
                    mkkv_has_local_layers,
                    mhsp_envelope,
                ) = _decode_and_stage_page(
                    read_lease,
                    page_spec,
                    cache_key,
                    can_bypass_disk_on_hit,
                    can_try_stat_verified,
                    worker_stat_key,
                    worker_resolved_path,
                    worker_page_stat_box,
                    page_checks,
                    page_attn_sources,
                    page_block_sources,
                )
            if page_is_mkkv:
                has_mkkv_page = True
            if was_cache_hit:
                continue

            if mhsp_envelope is not None:
                d_attn, d_blocks, d_attn_srcs, d_block_srcs = (
                    self._stage_optional_mtp_sidecar_load(
                        page_spec,
                        mhsp_envelope,
                        task=task,
                        tp_rank=tp_rank,
                        tp_size=tp_size,
                        slot_idx_cache=slot_idx_cache,
                        out_checks=page_checks,
                    )
                )
                staged_attn.extend(d_attn)
                staged_block_copies.extend(d_blocks)
                page_attn_sources.extend(d_attn_srcs)
                page_block_sources.extend(d_block_srcs)

            # Single aggregated Phase-1 validation sync BEFORE caching or any
            # Phase-2 live KV cache mutation (zero partial corruption on NaN/Inf).
            flush_validation_checks(page_checks)

            # Cache immutable verified hydrated source tensors (full pages only)
            # AFTER all layers of the page passed Phase-1 validation & finiteness.
            can_cache_page = (
                not custom_stage_mamba
                and not custom_read_worker
                and (page_attn_sources or page_block_sources)
                and page_spec.source_token_start == 0
                and page_spec.effective_load_tokens == page_spec.n_tokens
            )
            if can_cache_page:
                all_cached_tensors = [t for _, t, _ in page_attn_sources] + [
                    t for _, _, ts in page_block_sources for t in ts if t is not None
                ]
                logical_bytes = sum(
                    t.numel() * t.element_size() for t in all_cached_tensors
                )
                seen_storages: set[tuple[str, int]] = set()
                storage_bytes = 0
                for t in all_cached_tensors:
                    st = t.untyped_storage()
                    skey_st = (str(t.device), int(st.data_ptr()))
                    if skey_st not in seen_storages:
                        seen_storages.add(skey_st)
                        storage_bytes += int(st.nbytes())
                entry_bytes = max(logical_bytes, storage_bytes)
                entry_obj = _HydratedPageEntry(
                    magic=page_spec.magic,
                    n_tokens=page_spec.n_tokens,
                    mkkv_has_local_layers=mkkv_has_local_layers,
                    attn_sources=tuple(page_attn_sources),
                    block_sources=tuple(page_block_sources),
                    total_bytes=entry_bytes,
                )
                stored_in_hydrated = self._worker_hydrated_cache.put(
                    cache_key, entry_obj, entry_bytes
                )
                if (
                    stored_in_hydrated
                    and can_try_stat_verified
                    and worker_stat_key is not None
                    and worker_resolved_path is not None
                    and worker_page_stat_box
                    and worker_page_stat_box[0] is not None
                ):
                    st_p = worker_page_stat_box[0]
                    assert st_p is not None
                    self._worker_stat_path_cache.put(
                        worker_stat_key,
                        _WorkerStatPathMetadata(
                            resolved_path=worker_resolved_path,
                            file_id=st_p,
                            sha256=page_spec.expected_sha256.strip().lower(),
                            crc32=parse_crc32(page_spec.expected_crc32),
                        ),
                        512,
                    )

        if has_mkkv_page:
            populated_cache_ids = {id(kv_cache) for _, kv_cache, _, _, _ in staged_attn}
            already_zeroed_cache_ids = {id(entry[0]) for entry in staged_swa_zeros}
            staged_swa_zeros.extend(
                self._stage_unpopulated_partial_mkkv_zero_blocks(
                    task, populated_cache_ids, already_zeroed_cache_ids
                )
            )

        # Stage explicit draft KV zero-initialization for BOTH cold loads and
        # hydrated-cache hits so drafters never read stale recycled blocks in
        # the injected prefix range.
        staged_draft_zeros = self._stage_draft_zero_ops(task)

        # Phase 2.0: Zero-clone pre-commit validation of ALL staged writes so
        # any shape/bounds mismatch fails closed before touching live KV caches.
        for layer_name, kv_cache, kblk_ids, slot_offs, kv_tensor in staged_attn:
            if kv_cache.ndim != 4:
                raise MongrelKVCodecError(
                    f"Phase-2 attention cache {layer_name!r} expected 4D tensor"
                )
            if kblk_ids.shape != slot_offs.shape or tuple(kv_tensor.shape) != (
                kblk_ids.numel(),
                kv_cache.shape[1],
                kv_cache.shape[3],
            ):
                raise MongrelKVCodecError(
                    f"Phase-2 attention write shape mismatch on {layer_name!r}: "
                    f"kv={tuple(kv_tensor.shape)}, slots={kblk_ids.numel()}"
                )
        for layer_name, writes in staged_block_copies:
            for state_view, block_id, src_tensor in writes:
                if block_id < 0 or block_id >= state_view.shape[0]:
                    raise MongrelKVCodecError(
                        f"Phase-2 block_id {block_id} out of range for {layer_name!r}"
                    )
                if tuple(state_view.shape[1:]) != tuple(src_tensor.shape):
                    raise MongrelKVCodecError(
                        f"Phase-2 state copy shape mismatch on {layer_name!r}: "
                        f"dst={tuple(state_view.shape[1:])}, "
                        f"src={tuple(src_tensor.shape)}"
                    )
        for z_entry in (*staged_swa_zeros, *staged_draft_zeros):
            if len(z_entry) == 3:
                z_cache, z_whole, z_spans = z_entry
                if z_cache.ndim != 4:
                    raise MongrelKVCodecError(
                        f"Phase-2 zero target expected 4D tensor, got "
                        f"{tuple(z_cache.shape)}"
                    )
                z_nb = int(z_cache.shape[0])
                z_kbs = int(z_cache.shape[2])
                if z_whole is not None and z_whole.numel() > 0:
                    z_min = int(z_whole.min())
                    z_max = int(z_whole.max())
                    if z_min <= 0 or z_max >= z_nb:
                        raise MongrelKVCodecError(
                            f"Phase-2 whole zero block_id range [{z_min}, {z_max}] "
                            f"out of valid range (1..{z_nb - 1})"
                        )
                for span in z_spans:
                    if len(span) == 3:
                        kb, s_lo, s_hi = span
                        if (
                            kb <= 0
                            or kb >= z_nb
                            or s_lo < 0
                            or s_hi > z_kbs
                            or s_lo >= s_hi
                        ):
                            raise MongrelKVCodecError(
                                f"Phase-2 partial zero span ({kb}, {s_lo}, {s_hi}) "
                                f"out of range (blocks=1..{z_nb - 1}, slots=0..{z_kbs})"
                            )
                    else:
                        kb, s_start = span
                        if kb <= 0 or kb >= z_nb or s_start < 0 or s_start >= z_kbs:
                            raise MongrelKVCodecError(
                                f"Phase-2 partial zero span ({kb}, {s_start}) "
                                f"out of range (blocks=1..{z_nb - 1}, slots=0..{z_kbs})"
                            )

        # Phase 2.1: Commit into newly allocated request blocks with zero GPU
        # undo-backup clones; on unexpected runtime failure, scrub any newly
        # written blocks back to zero (never touching warmed [0, start_token)).
        written_attn: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        written_blocks: list[tuple[torch.Tensor, int]] = []
        loaded_layers: list[str] = []
        dev_slot_cache: dict[
            tuple[int, int, torch.device], tuple[torch.Tensor, torch.Tensor]
        ] = {}
        dev_zero_idx_cache: dict[tuple[int, torch.device], torch.Tensor] = {}
        try:
            # Scrub unpopulated SWA and draft regions FIRST so any restored
            # MTP sidecar slices ([0..P-2]) overwrite strictly valid positions
            # while boundary slot P-1 and unused ring entries remain zeroed.
            for entry in (*staged_swa_zeros, *staged_draft_zeros):
                if len(entry) == 3:
                    kv_cache, whole_blk_ids, boundary_spans = entry
                    if whole_blk_ids is not None and whole_blk_ids.numel() > 0:
                        dev = kv_cache.device
                        zkey = (id(whole_blk_ids), dev)
                        blk_dev = dev_zero_idx_cache.get(zkey)
                        if blk_dev is None:
                            blk_dev = whole_blk_ids.to(dev, non_blocking=True)
                            dev_zero_idx_cache[zkey] = blk_dev
                        kv_cache[blk_dev] = 0
                    for span in boundary_spans:
                        if len(span) == 3:
                            kb, slot_lo, slot_hi = span
                            kv_cache[kb, :, slot_lo:slot_hi, :].zero_()
                        else:
                            kb, slot_start = span
                            kv_cache[kb, :, slot_start:, :].zero_()
                else:
                    # Legacy 2-tuple (kv_cache, [(kb, slot_start), ...]) fallback
                    kv_cache, kblk_spans = entry
                    if isinstance(kv_cache, torch.Tensor):
                        whole = [kb for kb, ss in kblk_spans if ss == 0]
                        if whole:
                            blk_dev = torch.tensor(
                                whole, dtype=torch.int64, device=kv_cache.device
                            )
                            kv_cache[blk_dev] = 0
                        for kb, slot_start in kblk_spans:
                            if slot_start > 0:
                                kv_cache[kb, :, slot_start:, :].zero_()
                    else:
                        for kb, slot_start in kblk_spans:
                            if slot_start == 0:
                                kv_cache[kb].zero_()
                            else:
                                kv_cache[kb, :, slot_start:, :].zero_()

            attn_scatter_groups: dict[
                tuple[int, int, torch.device],
                list[tuple[str, torch.Tensor, torch.Tensor]],
            ] = {}
            for layer_name, kv_cache, kblk_ids, slot_offs, kv_tensor in staged_attn:
                dev = kv_cache.device
                skey = (id(kblk_ids), id(slot_offs), dev)
                if skey not in dev_slot_cache:
                    dev_slot_cache[skey] = (
                        kblk_ids.to(dev, non_blocking=True),
                        slot_offs.to(dev, non_blocking=True),
                    )
                attn_scatter_groups.setdefault(skey, []).append(
                    (layer_name, kv_cache, kv_tensor)
                )

            for skey, group_items in attn_scatter_groups.items():
                kb_dev, so_dev = dev_slot_cache[skey]
                group_caches = [kv_c for _, kv_c, _ in group_items]
                group_srcs = [kv_t for _, _, kv_t in group_items]
                scatter_kv_layers_batched(
                    group_caches,
                    group_srcs,
                    kb_dev,
                    so_dev,
                    rollback_journal=written_attn,
                )
                loaded_layers.extend(lname for lname, _, _ in group_items)

            for layer_name, writes in staged_block_copies:
                for state_view, block_id, src_tensor in writes:
                    src_dev = (
                        src_tensor
                        if src_tensor.device == state_view.device
                        else src_tensor.to(state_view.device, non_blocking=True)
                    )
                    state_view[block_id].copy_(src_dev)
                    written_blocks.append((state_view, block_id))
                loaded_layers.append(layer_name)
        except Exception:
            # Fail-safe zero-scrub of newly written request blocks without
            # allocating GPU undo clones (warmed prefix slots are untouched).
            for state_view, block_id in reversed(written_blocks):
                try:
                    state_view[block_id].zero_()
                except Exception:
                    logger.exception(
                        "Failed to scrub MongrelKV state block %d during rollback",
                        block_id,
                    )
            for dst_bn_hc, kb_dev, so_dev in reversed(written_attn):
                try:
                    dst_bn_hc[kb_dev, so_dev] = 0
                except Exception:
                    logger.exception(
                        "Failed to scrub MongrelKV attention slots during rollback"
                    )
            raise

        self._loaded_layers_this_step.update(loaded_layers)

    # -----------------------------------------------------------------------
    # Worker-side Extraction / Capture (MKKV v1/v2, MHSP v1/v2, CHSP v1/v2)
    # -----------------------------------------------------------------------

    def _read_attention_kv_f32(
        self,
        binding: _LayerBinding,
        block_ids_by_group: Sequence[Sequence[int]],
        *,
        start_token: int,
        n_tokens: int,
        tp_size: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self._kv_caches is not None
        local_err: Exception | None = None
        kv_local: np.ndarray | None = None
        head_size_k = 0
        try:
            kv_cache = self._kv_caches.get(binding.layer_name)
            if kv_cache is None:
                raise MongrelKVCodecError(
                    f"Attention layer {binding.layer_name!r} missing from KVCacheViews"
                )
            _check_supported_attn_cache_dtype(binding, kv_cache)
            spec = binding.spec
            assert isinstance(spec, AttentionSpec)
            head_size_k = spec.head_size
            if kv_cache.ndim != 4:
                raise MongrelKVCodecError(
                    f"Expected 4D [B, H, N, C] KV cache view for {binding.layer_name}"
                )
            num_kblocks, local_heads, kernel_bs, content_dim = kv_cache.shape
            if local_heads != spec.num_kv_heads or content_dim != (
                spec.head_size + spec.head_size_v
            ):
                raise MongrelKVCodecError(
                    f"KV cache shape {tuple(kv_cache.shape)} mismatches AttentionSpec"
                )
            kblk_ids, slot_offs = self._compute_attn_slot_indices(
                tuple(block_ids_by_group[binding.group_id]),
                binding.group_block_size,
                kernel_bs,
                start_token,
                n_tokens,
                num_kblocks,
            )
            dev = kv_cache.device
            src_bn_hc = kv_cache.transpose(1, 2)
            gathered = (
                src_bn_hc[kblk_ids.to(dev), slot_offs.to(dev)]
                .detach()
                .to(dtype=torch.float32, device="cpu")
                .numpy()
            )
            if not np.all(np.isfinite(gathered)):
                raise MongrelKVCodecError(
                    f"Extracted attention KV for {binding.layer_name} contains "
                    "non-finite values"
                )
            kv_local = np.ascontiguousarray(gathered)
        except Exception as exc:
            local_err = exc
        _tp_sync_local_error(
            local_err,
            tp_size=tp_size,
            context=f"attention KV {binding.layer_name}",
        )
        assert kv_local is not None
        if tp_size > 1:
            # Single combined KV collective prevents asymmetric failure between
            # separate K and V gathers and halves TP capture collective count.
            kv_shards = _tp_all_gather_numpy(kv_local, tp_size=tp_size)
            post_err: Exception | None = None
            k_full: np.ndarray | None = None
            v_full: np.ndarray | None = None
            try:
                kv_full = np.concatenate(kv_shards, axis=1)
                k_full = np.array(
                    kv_full[:, :, :head_size_k], dtype=np.float32, copy=True, order="C"
                )
                v_full = np.array(
                    kv_full[:, :, head_size_k:], dtype=np.float32, copy=True, order="C"
                )
            except Exception as exc:
                post_err = exc
            _tp_sync_local_error(
                post_err,
                tp_size=tp_size,
                context=f"attention KV post-gather {binding.layer_name}",
            )
            assert k_full is not None and v_full is not None
            return k_full, v_full
        k_full = np.array(
            kv_local[:, :, :head_size_k], dtype=np.float32, copy=True, order="C"
        )
        v_full = np.array(
            kv_local[:, :, head_size_k:], dtype=np.float32, copy=True, order="C"
        )
        return k_full, v_full

    def _read_qsa_indexer_f32(
        self,
        raw_b: _LayerBinding | None,
        comp_b: _LayerBinding | None,
        block_ids_by_group: Sequence[Sequence[int]],
        *,
        n_pos: int,
        idx_hd: int,
        idx_kpool: int,
        tp_size: int = 1,
    ) -> Qwen4IndexerState:
        assert self._kv_caches is not None
        ring: np.ndarray | None = None
        pooled: np.ndarray | None = None
        local_err: Exception | None = None
        try:
            n_pool = n_pos // idx_kpool
            ring = np.zeros((MHSP_INDEXER_RING_ENTRIES, idx_hd), dtype=np.float32)
            pooled = np.zeros((n_pool, idx_hd), dtype=np.float32)
            if raw_b is not None:
                raw_cache = self._kv_caches.get(raw_b.layer_name)
                if raw_cache is None:
                    raise MongrelKVCodecError(
                        f"QSA raw indexer layer {raw_b.layer_name!r} missing"
                    )
                capacity, _, _ = self._validate_qsa_raw_spec(
                    raw_b,
                    idx_hd=idx_hd,
                    idx_kpool=idx_kpool,
                    layer_id=raw_b.layer_idx if raw_b.layer_idx is not None else -1,
                )
                group_blocks = tuple(block_ids_by_group[raw_b.group_id])
                if not group_blocks:
                    raise MongrelKVCodecError(
                        f"No circular-buffer block allocated for {raw_b.layer_name}"
                    )
                block_id = int(group_blocks[0])
                if block_id <= 0 or block_id >= raw_cache.shape[0]:
                    raise MongrelKVCodecError(
                        f"Invalid QSA raw indexer block_id={block_id}"
                    )
                tail_count = min(n_pos, capacity, MHSP_INDEXER_RING_ENTRIES)
                if tail_count > 0:
                    positions = np.arange(n_pos - tail_count, n_pos, dtype=np.int64)
                    src_slots = positions % capacity
                    dst_slots = positions & (MHSP_INDEXER_RING_ENTRIES - 1)
                    raw_vals = (
                        raw_cache[
                            block_id,
                            0,
                            torch.from_numpy(src_slots).to(raw_cache.device),
                            :idx_hd,
                        ]
                        .detach()
                        .to(dtype=torch.float32, device="cpu")
                        .numpy()
                    )
                    if not np.all(np.isfinite(raw_vals)):
                        raise MongrelKVCodecError(
                            f"Extracted QSA raw indexer ring for {raw_b.layer_name} "
                            "contains non-finite values"
                        )
                    ring[dst_slots] = raw_vals

            if comp_b is not None and n_pool > 0:
                comp_cache = self._kv_caches.get(comp_b.layer_name)
                if comp_cache is None:
                    raise MongrelKVCodecError(
                        f"QSA compressed indexer layer {comp_b.layer_name!r} missing"
                    )
                num_states = self._validate_qsa_compressed_spec(
                    comp_b,
                    idx_hd=idx_hd,
                    idx_kpool=idx_kpool,
                    layer_id=comp_b.layer_idx if comp_b.layer_idx is not None else -1,
                )
                num_kblocks, _, kernel_states, _ = comp_cache.shape
                kblk_ids, slot_offs = self._compute_attn_slot_indices(
                    tuple(block_ids_by_group[comp_b.group_id]),
                    num_states,
                    kernel_states,
                    0,
                    n_pool,
                    num_kblocks,
                )
                dev = comp_cache.device
                src_bn_hc = comp_cache.transpose(1, 2)
                pooled_vals = (
                    src_bn_hc[kblk_ids.to(dev), slot_offs.to(dev)]
                    .detach()
                    .to(dtype=torch.float32, device="cpu")
                    .numpy()
                    .reshape(n_pool, idx_hd)
                )
                if not np.all(np.isfinite(pooled_vals)):
                    raise MongrelKVCodecError(
                        "Extracted QSA compressed indexer keys for "
                        f"{comp_b.layer_name} contain non-finite values"
                    )
                pooled = np.ascontiguousarray(pooled_vals)
        except Exception as exc:
            local_err = exc
        _tp_sync_local_error(
            local_err,
            tp_size=tp_size,
            context=(
                f"QSA indexer {(raw_b or comp_b).layer_name}"
                if (raw_b or comp_b) is not None
                else "QSA indexer"
            ),
        )
        assert ring is not None and pooled is not None
        return Qwen4IndexerState(ring=ring, pooled_keys=pooled)

    def _read_mamba_state_f32(
        self,
        binding: _LayerBinding,
        block_ids_by_group: Sequence[Sequence[int]],
        *,
        end_token: int,
        tp_size: int,
        expect_ssm: bool,
        conv_state_len: int,
        conv_component_spec: tuple[str, tuple[int, ...]] | None = None,
        allow_gdn_transpose: bool | None = None,
        expected_ssm_inner: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        assert self._kv_caches is not None
        spec = binding.spec
        assert isinstance(spec, MambaSpec)
        conv_err: Exception | None = None
        conv_sd: np.ndarray | None = None
        ssm_view: torch.Tensor | None = None
        block_id: int | None = None
        try:
            kv_cache = self._kv_caches.get(binding.layer_name)
            if kv_cache is None:
                raise MongrelKVCodecError(
                    f"Mamba/GDN layer {binding.layer_name!r} missing from KVCacheViews"
                )
            states = spec.split_states(kv_cache)
            conv_view, ssm_view, _ = _check_supported_mamba_state_dtypes(
                binding, states, expect_ssm=expect_ssm
            )
            block_id = self._resolve_mamba_block_id(
                tuple(block_ids_by_group[binding.group_id]),
                binding.group_block_size,
                end_token,
                conv_view.shape[0],
                prefix_caching=binding.mamba_prefix_caching,
            )

            raw_conv = (
                conv_view[block_id]
                .detach()
                .to(dtype=torch.float32, device="cpu")
                .numpy()
            )
            num_spec = self._speculative_num_tokens()
            conv_sd = _extract_logical_conv_state_sd(
                raw_conv,
                conv_state_len=conv_state_len,
                num_spec=num_spec,
                layer_name=binding.layer_name,
            )
            if not np.all(np.isfinite(conv_sd)):
                raise MongrelKVCodecError(
                    f"Extracted conv_state for {binding.layer_name} contains "
                    "non-finite values"
                )
            if (
                tp_size > 1
                and not getattr(spec, "tp_replicated", False)
                and conv_component_spec is None
            ):
                raise MongrelKVCodecError(
                    f"Missing conv component layout for TP={tp_size} extraction on "
                    f"{binding.layer_name}"
                )
        except Exception as exc:
            conv_err = exc
        _tp_sync_local_error(
            conv_err,
            tp_size=tp_size,
            context=f"Mamba conv {binding.layer_name}",
        )
        assert conv_sd is not None and block_id is not None
        conv_shards: list[np.ndarray] | None = None
        post_conv_err: Exception | None = None
        if tp_size > 1 and not getattr(spec, "tp_replicated", False):
            assert conv_component_spec is not None
            try:
                conv_shards = _tp_all_gather_numpy(conv_sd, tp_size=tp_size)
            except Exception as exc:
                if not expect_ssm:
                    raise
                post_conv_err = exc

        ssm_out: np.ndarray | None = None
        if expect_ssm:
            ssm_err: Exception | None = post_conv_err
            raw_ssm: np.ndarray | None = None
            if ssm_err is None:
                try:
                    assert ssm_view is not None
                    raw_ssm = (
                        ssm_view[block_id]
                        .detach()
                        .to(dtype=torch.float32, device="cpu")
                        .numpy()
                    )
                    if not np.all(np.isfinite(raw_ssm)):
                        raise MongrelKVCodecError(
                            f"Extracted SSM/GDN state for {binding.layer_name} "
                            "contains non-finite values"
                        )
                    if raw_ssm.ndim != 3:
                        raise MongrelKVCodecError(
                            f"Expected 3D SSM/GDN state for {binding.layer_name}, "
                            f"got shape {raw_ssm.shape}"
                        )
                except Exception as exc:
                    ssm_err = exc
            _tp_sync_local_error(
                ssm_err,
                tp_size=tp_size,
                context=f"Mamba SSM {binding.layer_name}",
            )
            assert raw_ssm is not None
            ssm_shards: list[np.ndarray] | None = None
            if tp_size > 1:
                ssm_shards = _tp_all_gather_numpy(raw_ssm, tp_size=tp_size)
        else:
            raw_ssm = None
            ssm_shards = None

        # Perform post-gather reconstruction (SSM concat/transpose + conv
        # unshard) and synchronize any rank-local reconstruction failure before
        # returning so subsequent layers' collectives can never deadlock.
        post_err: Exception | None = None
        conv_out: np.ndarray | None = None
        try:
            if expect_ssm:
                assert raw_ssm is not None
                if ssm_shards is not None:
                    raw_ssm = np.concatenate(ssm_shards, axis=0)
                if allow_gdn_transpose is True or (
                    allow_gdn_transpose is None
                    and expected_ssm_inner is not None
                    and raw_ssm.shape[1:] != expected_ssm_inner
                    and (raw_ssm.shape[2], raw_ssm.shape[1]) == expected_ssm_inner
                ):
                    raw_ssm = np.transpose(raw_ssm, (0, 2, 1))
                ssm_out = np.array(raw_ssm, dtype=np.float32, copy=True, order="C")
            if conv_shards is not None:
                assert conv_component_spec is not None
                conv_sd = self._unshard_conv_states_from_tp(
                    conv_shards,
                    component_spec=conv_component_spec,
                    layer_name=binding.layer_name,
                )
            conv_out = np.array(conv_sd, dtype=np.float32, copy=True, order="C")
        except Exception as exc:
            post_err = exc
        _tp_sync_local_error(
            post_err,
            tp_size=tp_size,
            context=f"Mamba post-gather {binding.layer_name}",
        )
        assert conv_out is not None
        return conv_out, ssm_out

    def _read_attention_kv_f32_batch_cuda(
        self,
        resolved_bindings: Sequence[tuple[int, _LayerBinding]],
        block_ids_by_group: Sequence[Sequence[int]],
        *,
        start_token: int,
        n_tokens: int,
    ) -> list[tuple[int, np.ndarray, np.ndarray]]:
        """Fast single-sync GPU->pinned-host D2H batch extraction for TP=1 CUDA
        attention layers, yielding bit-exact float32 parity with
        ``_read_attention_kv_f32``."""
        assert self._kv_caches is not None
        staged_pinned: list[tuple[int, str, int, torch.Tensor]] = []
        devices_to_sync: set[torch.device] = set()
        slot_cache: dict[
            tuple[int, int, int, int, torch.device], tuple[torch.Tensor, torch.Tensor]
        ] = {}
        for lid, binding in resolved_bindings:
            kv_cache = self._kv_caches.get(binding.layer_name)
            if kv_cache is None:
                raise MongrelKVCodecError(
                    f"Attention layer {binding.layer_name!r} missing from KVCacheViews"
                )
            _check_supported_attn_cache_dtype(binding, kv_cache)
            spec = binding.spec
            assert isinstance(spec, AttentionSpec)
            if kv_cache.ndim != 4:
                raise MongrelKVCodecError(
                    f"Expected 4D [B, H, N, C] KV cache view for {binding.layer_name}"
                )
            num_kblocks, local_heads, kernel_bs, content_dim = kv_cache.shape
            if local_heads != spec.num_kv_heads or content_dim != (
                spec.head_size + spec.head_size_v
            ):
                raise MongrelKVCodecError(
                    f"KV cache shape {tuple(kv_cache.shape)} mismatches AttentionSpec"
                )
            dev = kv_cache.device
            skey = (
                binding.group_id,
                binding.group_block_size,
                kernel_bs,
                num_kblocks,
                dev,
            )
            idx_pair = slot_cache.get(skey)
            if idx_pair is None:
                kb_cpu, so_cpu = self._compute_attn_slot_indices(
                    tuple(block_ids_by_group[binding.group_id]),
                    binding.group_block_size,
                    kernel_bs,
                    start_token,
                    n_tokens,
                    num_kblocks,
                )
                idx_pair = (
                    kb_cpu.to(dev, non_blocking=True),
                    so_cpu.to(dev, non_blocking=True),
                )
                slot_cache[skey] = idx_pair
            kblk_dev, slot_dev = idx_pair
            src_bn_hc = kv_cache.transpose(1, 2)
            gathered_gpu = (
                src_bn_hc[kblk_dev, slot_dev].detach().to(dtype=torch.float32)
            )
            host_t = torch.empty(
                gathered_gpu.shape, dtype=torch.float32, pin_memory=True
            )
            host_t.copy_(gathered_gpu, non_blocking=True)
            devices_to_sync.add(dev)
            staged_pinned.append((lid, binding.layer_name, spec.head_size, host_t))

        for dev in devices_to_sync:
            torch.cuda.current_stream(dev).synchronize()

        out: list[tuple[int, np.ndarray, np.ndarray]] = []
        for lid, _lname, head_size_k, host_t in staged_pinned:
            arr = host_t.numpy()
            k_full = np.array(
                arr[:, :, :head_size_k], dtype=np.float32, copy=True, order="C"
            )
            v_full = np.array(
                arr[:, :, head_size_k:], dtype=np.float32, copy=True, order="C"
            )
            out.append((lid, k_full, v_full))
        return out

    def _snapshot_mkkv_page(
        self,
        block_ids_by_group: Sequence[Sequence[int]],
        *,
        scope: str = "auto",
        n_tokens: int,
        version: int = 2,
        quant: KvQuantKind | str = KvQuantKind.INT4_G32,
        layer_quants: Mapping[int, KvQuantKind | str] | None = None,
        start_token: int = 0,
        rope_rebase_to_origin: int | None = None,
        rope_style: str | None = None,
        rope_dim: int | None = None,
        rope_base: float | None = None,
        freq_scale: float = 1.0,
        freq_factors: Sequence[float] | None = None,
        has_k_norm_after_rope: bool = False,
        ext_factor: float = 0.0,
        strict_bolt_geometry: bool = False,
        enable_thinking: bool = False,
    ) -> dict[str, Any]:
        """Stage A (worker step thread): validate bindings and extract detached
        host float32 KV arrays (including any TP collectives)."""
        self._check_supported_execution_topology()
        if not isinstance(enable_thinking, bool) or enable_thinking is not False:
            raise MongrelKVSecurityError(
                "MKKV extraction requires enable_thinking=False"
            )
        if self._kv_caches is None:
            raise MongrelKVError(
                "register_kv_caches must be called before extract_mkkv_page"
            )
        if scope == "auto":
            exp_layers = self._discover_owning_global_layer_ids()
            resolved_scope = (
                "fa_5_11_17_23"
                if exp_layers == SCOPE_LAYERS_MAP["fa_5_11_17_23"]
                else SCOPE_GENERIC_GLOBAL
            )
        elif scope == SCOPE_GENERIC_GLOBAL:
            exp_layers = self._discover_owning_global_layer_ids()
            resolved_scope = SCOPE_GENERIC_GLOBAL
        elif scope in SCOPE_LAYERS_MAP:
            exp_layers = SCOPE_LAYERS_MAP[scope]
            resolved_scope = scope
        else:
            raise MongrelKVCodecError(f"Unknown MKKV scope: {scope!r}")
        if type(start_token) is not int or start_token < 0:
            raise MongrelKVCodecError(f"Invalid start_token={start_token!r}")
        if type(n_tokens) is not int or n_tokens <= 0:
            raise MongrelKVCodecError(f"Invalid n_tokens={n_tokens!r}")
        if version not in (1, 2):
            raise MongrelKVCodecError(f"Unsupported MKKV version {version}")

        _, tp_size = _get_tp_rank_and_size()
        delta_pos = (
            rope_rebase_to_origin - start_token
            if rope_rebase_to_origin is not None
            else 0
        )

        # Phase 0: Validate all layer bindings before entering any TP collective.
        resolved_bindings: list[tuple[int, _LayerBinding]] = []
        all_cuda = True
        for lid in exp_layers:
            binding = self._resolve_attention_binding(lid)
            if binding is None:
                raise MongrelKVCodecError(
                    f"MKKV capture layer {lid} not found in KVCacheConfig"
                )
            if delta_pos != 0 and binding.is_sliding_window:
                raise MongrelKVCodecError(
                    "Non-zero RoPE rebase during extraction is unsupported for "
                    "scopes containing local SWA layers"
                )
            kv_c = self._kv_caches.get(binding.layer_name)
            if kv_c is None or kv_c.device.type != "cuda":
                all_cuda = False
            resolved_bindings.append((lid, binding))

        # Phase 1: Complete all GPU reads / TP collectives into owned CPU arrays.
        if (
            tp_size == 1
            and all_cuda
            and resolved_bindings
            and "_read_attention_kv_f32" not in self.__dict__
        ):
            raw_layers_kv = self._read_attention_kv_f32_batch_cuda(
                resolved_bindings,
                block_ids_by_group,
                start_token=start_token,
                n_tokens=n_tokens,
            )
        else:
            raw_layers_kv = [
                (
                    lid,
                    *self._read_attention_kv_f32(
                        binding,
                        block_ids_by_group,
                        start_token=start_token,
                        n_tokens=n_tokens,
                        tp_size=tp_size,
                    ),
                )
                for lid, binding in resolved_bindings
            ]

        est_bytes = sum(int(k.nbytes + v.nbytes) for _, k, v in raw_layers_kv)
        return {
            "resolved_scope": resolved_scope,
            "exp_layers": tuple(exp_layers),
            "n_tokens": n_tokens,
            "version": version,
            "quant": quant,
            "layer_quants": dict(layer_quants) if layer_quants is not None else None,
            "delta_pos": delta_pos,
            "rope_style": self._default_rope_style
            if rope_style is None
            else rope_style,
            "rope_dim": self._default_rope_dim if rope_dim is None else rope_dim,
            "rope_base": self._default_rope_base if rope_base is None else rope_base,
            "freq_scale": freq_scale,
            "freq_factors": tuple(freq_factors) if freq_factors is not None else None,
            "has_k_norm_after_rope": has_k_norm_after_rope,
            "ext_factor": ext_factor,
            "strict_bolt_geometry": strict_bolt_geometry,
            "raw_layers_kv": raw_layers_kv,
            "estimated_bytes": est_bytes,
        }

    def _encode_mkkv_snapshot(self, snap: dict[str, Any]) -> bytes:
        """Stage B (pure CPU, safe on background thread): validate finiteness,
        rebase RoPE if requested, and encode canonical MKKV v1/v2 bytes."""
        layers_kv: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        n_kv_heads: int | None = None
        delta_pos = int(snap["delta_pos"])
        for lid, k_f32, v_f32 in snap["raw_layers_kv"]:
            if not np.all(np.isfinite(k_f32)) or not np.all(np.isfinite(v_f32)):
                raise MongrelKVCodecError(
                    f"Extracted attention KV for layer {lid} contains non-finite values"
                )
            if delta_pos != 0:
                k_f32 = rebase_rope_keys_f32(
                    k_f32,
                    delta_pos=delta_pos,
                    rope_dim=snap["rope_dim"],
                    rope_base=snap["rope_base"],
                    rope_style=snap["rope_style"],
                    freq_scale=snap["freq_scale"],
                    freq_factors=snap["freq_factors"],
                    has_k_norm_after_rope=snap["has_k_norm_after_rope"],
                    ext_factor=snap["ext_factor"],
                )
            if n_kv_heads is None:
                n_kv_heads = int(k_f32.shape[1])
            elif n_kv_heads != int(k_f32.shape[1]):
                raise MongrelKVCodecError(
                    f"MKKV capture layer {lid} n_kv_heads {k_f32.shape[1]} != "
                    f"{n_kv_heads}"
                )
            layers_kv[lid] = (k_f32, v_f32)

        assert n_kv_heads is not None
        if snap["version"] == 1:
            return encode_mkkv_v1(
                scope=snap["resolved_scope"],
                quant=snap["quant"],
                n_tokens=snap["n_tokens"],
                layers_kv=layers_kv,
                n_kv_heads=n_kv_heads,
                strict_bolt_geometry=snap["strict_bolt_geometry"],
                max_blob_bytes=self._max_page_bytes,
                max_decoded_bytes=self._max_decoded_bytes,
            )
        if snap["layer_quants"] is None:
            resolved_lq: dict[int, KvQuantKind | str] = {
                lid: snap["quant"] for lid in snap["exp_layers"]
            }
        else:
            resolved_lq = dict(snap["layer_quants"])
        return encode_mkkv_v2(
            scope=snap["resolved_scope"],
            n_tokens=snap["n_tokens"],
            layers_kv=layers_kv,
            layer_quants=resolved_lq,
            n_kv_heads=n_kv_heads,
            strict_bolt_geometry=snap["strict_bolt_geometry"],
            max_blob_bytes=self._max_page_bytes,
            max_decoded_bytes=self._max_decoded_bytes,
        )

    def extract_mkkv_page(
        self,
        block_ids_by_group: Sequence[Sequence[int]],
        *,
        scope: str = "auto",
        n_tokens: int,
        version: int = 2,
        quant: KvQuantKind | str = KvQuantKind.INT4_G32,
        layer_quants: Mapping[int, KvQuantKind | str] | None = None,
        start_token: int = 0,
        rope_rebase_to_origin: int | None = None,
        rope_style: str | None = None,
        rope_dim: int | None = None,
        rope_base: float | None = None,
        freq_scale: float = 1.0,
        freq_factors: Sequence[float] | None = None,
        has_k_norm_after_rope: bool = False,
        ext_factor: float = 0.0,
        strict_bolt_geometry: bool = False,
        enable_thinking: bool = False,
    ) -> bytes:
        """Atomically extract live attention KV caches into canonical ``MKKV`` v1/v2."""
        snap = self._snapshot_mkkv_page(
            block_ids_by_group,
            scope=scope,
            n_tokens=n_tokens,
            version=version,
            quant=quant,
            layer_quants=layer_quants,
            start_token=start_token,
            rope_rebase_to_origin=rope_rebase_to_origin,
            rope_style=rope_style,
            rope_dim=rope_dim,
            rope_base=rope_base,
            freq_scale=freq_scale,
            freq_factors=freq_factors,
            has_k_norm_after_rope=has_k_norm_after_rope,
            ext_factor=ext_factor,
            strict_bolt_geometry=strict_bolt_geometry,
            enable_thinking=enable_thinking,
        )
        return self._encode_mkkv_snapshot(snap)

    def _snapshot_mhsp_page(
        self,
        block_ids_by_group: Sequence[Sequence[int]],
        *,
        n_pos: int,
        tmax: int,
        tok_hist: Sequence[int] | np.ndarray,
        model_fingerprint: bytes | str,
        tokenizer_fingerprint: bytes | str,
        adapter_fingerprint: bytes | str = b"\x00" * 32,
        kv_type: HybridKvType | str = HybridKvType.Q8_0,
        recurrent_quant: HybridRecurrentQuant | str = HybridRecurrentQuant.INT8_G32,
        last_h_nextn: np.ndarray | None = None,
        hidden: int | None = None,
        vocab: int | None = None,
        hc: int | None = None,
        ple_conv_k: int | None = None,
        ple_ngram: int | None = None,
        idx_hd: int | None = None,
        idx_kpool: int | None = None,
        gdn_nk: int | None = None,
        gdn_nv: int | None = None,
        gdn_dk: int | None = None,
        gdn_dv: int | None = None,
        gdn_dconv: int | None = None,
        gdn_state_transpose: bool | None = None,
        pos_offset: int = 0,
        enable_thinking: bool = False,
    ) -> dict[str, Any]:
        """Stage A (worker step thread): extract live Qwen4 QSA + Indexer +
        GDN + PLE caches into detached host arrays."""
        self._check_supported_execution_topology()
        if not isinstance(enable_thinking, bool) or enable_thinking is not False:
            raise MongrelKVSecurityError(
                "MHSP extraction requires enable_thinking=False"
            )
        if pos_offset != 0:
            raise MongrelKVCodecError(
                f"MHSP extraction requires pos_offset=0 (got {pos_offset})"
            )
        if self._kv_caches is None:
            raise MongrelKVError(
                "register_kv_caches must be called before extract_mhsp_page"
            )
        if (
            type(n_pos) is not int
            or n_pos <= 0
            or type(tmax) is not int
            or n_pos > tmax
        ):
            raise MongrelKVCodecError(
                f"Invalid MHSP extraction range n_pos={n_pos}, tmax={tmax}"
            )

        kv_t = (
            kv_type
            if isinstance(kv_type, HybridKvType)
            else HybridKvType.F16
            if str(kv_type).strip().lower() == "f16"
            else HybridKvType.Q8_0
            if str(kv_type).strip().lower() == "q8_0"
            else (_ for _ in ()).throw(
                MongrelKVCodecError(f"Unsupported MHSP kv_type {kv_type!r}")
            )
        )
        rq = (
            recurrent_quant
            if isinstance(recurrent_quant, HybridRecurrentQuant)
            else HybridRecurrentQuant(str(recurrent_quant).strip().lower())
        )
        tok_arr = np.asarray(tok_hist)
        if tok_arr.dtype == np.bool_ or not np.issubdtype(tok_arr.dtype, np.integer):
            raise MongrelKVCodecError("MHSP tok_hist must contain exact integers")
        tok_i32 = np.ascontiguousarray(tok_arr.reshape(-1), dtype=np.int32)
        if tok_i32.size != n_pos:
            raise MongrelKVCodecError(
                f"MHSP tok_hist length {tok_i32.size} != n_pos {n_pos}"
            )
        prefix_sha = hashlib.sha256(
            np.ascontiguousarray(tok_i32, dtype="<u4").tobytes()
        ).digest()

        _, tp_size = _get_tp_rank_and_size()
        hf_cfg = self._get_hf_text_config()

        qsa_bindings = self._all_full_attention_bindings()
        gdn_bindings = self._all_mamba_bindings()
        ple_binding = self._resolve_ple_binding()

        if not qsa_bindings and not gdn_bindings:
            raise MongrelKVCodecError(
                "No QSA or GDN layers discovered in KVCacheConfig for MHSP capture"
            )
        for b in (*qsa_bindings, *gdn_bindings):
            if b.layer_idx is None:
                raise MongrelKVCodecError(
                    f"Cannot determine layer index for {b.layer_name!r}"
                )

        # Infer QSA / GDN / PLE geometry dynamically from KVCacheConfig + hf_config.
        if qsa_bindings:
            first_qsa_spec = qsa_bindings[0].spec
            assert isinstance(first_qsa_spec, AttentionSpec)
            n_kv_heads = int(first_qsa_spec.num_kv_heads) * tp_size
            head_dim = int(first_qsa_spec.head_size)
        else:
            n_kv_heads = int(getattr(hf_cfg, "num_key_value_heads", 1) or 1)
            head_dim = int(getattr(hf_cfg, "head_dim", 64) or 64)

        num_spec = self._speculative_num_tokens()
        if gdn_bindings:
            first_gdn_spec = gdn_bindings[0].spec
            assert isinstance(first_gdn_spec, MambaSpec)
            conv_sh, ssm_sh = first_gdn_spec.shapes[0], first_gdn_spec.shapes[1]
            inferred_nv = int(ssm_sh[0]) * tp_size
            inferred_dv = int(ssm_sh[1])
            inferred_dk = int(ssm_sh[2])
            eff_nv = gdn_nv if gdn_nv is not None else inferred_nv
            eff_dv = (
                gdn_dv
                if gdn_dv is not None
                else int(
                    getattr(hf_cfg, "linear_value_head_dim", inferred_dv) or inferred_dv
                )
            )
            eff_dk = (
                gdn_dk
                if gdn_dk is not None
                else int(
                    getattr(hf_cfg, "linear_key_head_dim", inferred_dk) or inferred_dk
                )
            )
            if gdn_dconv is not None:
                eff_dconv = gdn_dconv
            elif getattr(hf_cfg, "linear_conv_kernel_dim", None):
                eff_dconv = int(hf_cfg.linear_conv_kernel_dim)
            elif num_spec > 0:
                raise MongrelKVCodecError(
                    "Under speculative decoding, MHSP capture requires explicit "
                    "gdn_dconv or hf_config.linear_conv_kernel_dim (cannot "
                    "unambiguously distinguish L vs L+K conv storage; fail closed)"
                )
            else:
                eff_dconv = int(min(conv_sh) + 1)
            inferred_local_c = _infer_conv_dim_from_shape(
                conv_sh,
                logical_len=eff_dconv - 1,
                num_spec=num_spec,
                layer_name=gdn_bindings[0].layer_name,
            )
            full_c = inferred_local_c * tp_size
            if gdn_nk is not None:
                eff_nk = gdn_nk
            elif getattr(hf_cfg, "linear_num_key_heads", None) is not None:
                eff_nk = int(hf_cfg.linear_num_key_heads)
            else:
                rem = full_c - eff_nv * eff_dv
                if rem <= 0 or rem % (2 * eff_dk) != 0:
                    raise MongrelKVCodecError(
                        f"Cannot infer gdn_nk from conv_dim={full_c}, "
                        f"nv={eff_nv}, dv={eff_dv}, dk={eff_dk}"
                    )
                eff_nk = rem // (2 * eff_dk)
        else:
            eff_nk = gdn_nk or 1
            eff_nv = gdn_nv or 1
            eff_dk = gdn_dk or 1
            eff_dv = gdn_dv or 1
            eff_dconv = gdn_dconv or 2

        # Detect QSA indexer parameters from registered indexer caches or hf_config
        eff_idx_hd = idx_hd
        eff_idx_kpool = idx_kpool
        for qb in qsa_bindings:
            assert qb.layer_idx is not None
            raw_b, comp_b, unknown_idx = self._resolve_qsa_indexer_bindings(
                qb.layer_idx
            )
            if unknown_idx:
                raise MongrelKVCodecError(
                    f"MHSP capture layer {qb.layer_idx} has unsupported indexer "
                    f"cache(s) {[b.layer_name for b in unknown_idx]}"
                )
            if comp_b is not None:
                cspec = comp_b.spec
                assert isinstance(cspec, MLAAttentionSpec)
                if eff_idx_hd is None:
                    eff_idx_hd = int(cspec.head_size)
                if eff_idx_kpool is None and isinstance(cspec.tokens_per_state, int):
                    eff_idx_kpool = int(cspec.tokens_per_state)
            elif raw_b is not None and eff_idx_hd is None:
                rspec = raw_b.spec
                assert isinstance(rspec, AttentionSpec)
                eff_idx_hd = int(rspec.head_size)
        if eff_idx_hd is None:
            eff_idx_hd = int(getattr(hf_cfg, "indexer_head_dim", 0) or 2)
        if eff_idx_kpool is None:
            eff_idx_kpool = int(getattr(hf_cfg, "indexer_compress_ratio", 0) or 1)

        eff_hc = hc if hc is not None else int(getattr(hf_cfg, "hc_count", 0) or 1)
        eff_hidden = (
            hidden
            if hidden is not None
            else int(getattr(hf_cfg, "hidden_size", 0) or 0)
        )
        eff_ple_conv_k = (
            ple_conv_k
            if ple_conv_k is not None
            else int(getattr(hf_cfg, "ple_conv_kernel_size", 0) or 2)
        )
        eff_ple_ngram = (
            ple_ngram
            if ple_ngram is not None
            else int(getattr(hf_cfg, "ngram_size", 0) or 1)
        )
        ple_index = 0
        if ple_binding is not None:
            ple_spec = ple_binding.spec
            assert isinstance(ple_spec, MambaSpec)
            if ple_binding.layer_idx is not None:
                ple_index = int(ple_binding.layer_idx)
            ple_state_len = (eff_ple_conv_k - 1) * eff_ple_ngram
            psh = ple_spec.shapes[0]
            ple_dim = _infer_conv_dim_from_shape(
                psh,
                logical_len=ple_state_len,
                num_spec=num_spec,
                layer_name=ple_binding.layer_name,
            )
            if eff_hidden <= 0:
                if ple_dim % eff_hc != 0:
                    raise MongrelKVCodecError(
                        f"Cannot infer hidden from ple_dim={ple_dim}, hc={eff_hc}"
                    )
                eff_hidden = ple_dim // eff_hc
        elif eff_hidden <= 0:
            eff_hidden = head_dim

        eff_vocab = (
            vocab
            if vocab is not None
            else int(getattr(hf_cfg, "vocab_size", 0) or (int(tok_i32.max()) + 1))
        )

        # Build ordered layer table sorted by layer_id.
        all_decoder_bindings = sorted(
            [("qsa", b) for b in qsa_bindings] + [("gdn", b) for b in gdn_bindings],
            key=lambda item: int(item[1].layer_idx or 0),
        )
        n_qsa = len(qsa_bindings)
        n_gdn = len(gdn_bindings)
        n_layers = n_qsa + n_gdn

        header = Qwen4Header(
            hidden=eff_hidden,
            n_layers=n_layers,
            n_qsa=n_qsa,
            n_gdn=n_gdn,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            idx_hd=eff_idx_hd,
            idx_kpool=eff_idx_kpool,
            ple_index=ple_index,
            hc=eff_hc,
            gdn_nk=eff_nk,
            gdn_nv=eff_nv,
            gdn_dk=eff_dk,
            gdn_dv=eff_dv,
            gdn_dconv=eff_dconv,
            ple_conv_k=eff_ple_conv_k,
            ple_ngram=eff_ple_ngram,
            vocab=eff_vocab,
            kv_type=kv_t,
            has_mtp=0,
            enable_thinking=0,
            reserved=0,
        )
        header.validate()

        # Phase 1: Execute all TP-synchronized reads across every QSA, Indexer,
        # GDN, and PLE layer BEFORE any caller-side CPU encoding so no
        # rank-local allocation/encode failure can strand a peer in a later
        # layer's collective.
        raw_decoder_items: list[tuple[Any, ...]] = []
        for kind, binding in all_decoder_bindings:
            assert binding.layer_idx is not None
            lid = int(binding.layer_idx)
            if kind == "qsa":
                k_f32, v_f32 = self._read_attention_kv_f32(
                    binding,
                    block_ids_by_group,
                    start_token=0,
                    n_tokens=n_pos,
                    tp_size=tp_size,
                )
                raw_b, comp_b, _ = self._resolve_qsa_indexer_bindings(lid)
                presence = MHSP_PRESENCE_KV
                indexer_state: Qwen4IndexerState | None = None
                pool_stride = 1
                if raw_b is not None or comp_b is not None:
                    presence |= MHSP_PRESENCE_INDEXER
                    pool_stride = eff_idx_kpool
                    indexer_state = self._read_qsa_indexer_f32(
                        raw_b,
                        comp_b,
                        block_ids_by_group,
                        n_pos=n_pos,
                        idx_hd=eff_idx_hd,
                        idx_kpool=eff_idx_kpool,
                        tp_size=tp_size,
                    )
                raw_decoder_items.append(
                    ("qsa", lid, presence, pool_stride, k_f32, v_f32, indexer_state)
                )
            else:
                conv_sd, ssm_3d = self._read_mamba_state_f32(
                    binding,
                    block_ids_by_group,
                    end_token=n_pos,
                    tp_size=tp_size,
                    expect_ssm=True,
                    conv_state_len=eff_dconv - 1,
                    conv_component_spec=("gdn", (eff_nk, eff_nv, eff_dk, eff_dv)),
                    allow_gdn_transpose=gdn_state_transpose,
                    expected_ssm_inner=(eff_dv, eff_dk),
                )
                assert ssm_3d is not None
                raw_decoder_items.append(("gdn", lid, conv_sd, ssm_3d))

        if ple_binding is not None:
            ple_state_len = (eff_ple_conv_k - 1) * eff_ple_ngram
            ple_conv_2d, _ = self._read_mamba_state_f32(
                ple_binding,
                block_ids_by_group,
                end_token=n_pos,
                tp_size=tp_size,
                expect_ssm=False,
                conv_state_len=ple_state_len,
                conv_component_spec=("replicated", ()),
            )
            ple_conv = ple_conv_2d.reshape(-1)
        else:
            ple_conv = np.zeros(header.ple_conv_elements(), dtype=np.float32)

        if last_h_nextn is not None:
            nextn_arr = np.ascontiguousarray(last_h_nextn, dtype=np.float32).reshape(-1)
            if nextn_arr.size != header.nextn_elements() or not np.all(
                np.isfinite(nextn_arr)
            ):
                raise MongrelKVCodecError("Invalid MHSP last_h_nextn shape or values")
        else:
            nextn_arr = np.zeros(header.nextn_elements(), dtype=np.float32)

        est_bytes = int(ple_conv.nbytes + tok_i32.nbytes + nextn_arr.nbytes)
        for item in raw_decoder_items:
            if item[0] == "qsa":
                est_bytes += int(item[4].nbytes + item[5].nbytes)
                if item[6] is not None:
                    est_bytes += int(item[6].ring.nbytes + item[6].pooled_keys.nbytes)
            else:
                est_bytes += int(item[2].nbytes + item[3].nbytes)

        return {
            "header": header,
            "kv_t": kv_t,
            "rq": rq,
            "n_pos": n_pos,
            "tmax": tmax,
            "tok_i32": tok_i32,
            "prefix_sha": prefix_sha,
            "model_fp": normalize_fingerprint_32(
                model_fingerprint, "model_fingerprint"
            ),
            "tokenizer_fp": normalize_fingerprint_32(
                tokenizer_fingerprint, "tokenizer_fingerprint"
            ),
            "adapter_fp": normalize_fingerprint_32(
                adapter_fingerprint, "adapter_fingerprint"
            ),
            "raw_decoder_items": raw_decoder_items,
            "ple_conv": ple_conv,
            "nextn_arr": nextn_arr,
            "estimated_bytes": est_bytes,
        }

    def _encode_mhsp_snapshot(self, snap: dict[str, Any]) -> bytes:
        """Stage B (pure CPU, safe on background thread): encode detached Qwen4
        host arrays into canonical ``MHSP`` v1 or v2 binary page bytes."""
        header: Qwen4Header = snap["header"]
        kv_t: HybridKvType = snap["kv_t"]
        rq: HybridRecurrentQuant = snap["rq"]
        n_pos: int = snap["n_pos"]
        layer_states: list[Qwen4LayerState] = []
        for item in snap["raw_decoder_items"]:
            if item[0] == "qsa":
                _, lid, presence, pool_stride, k_f32, v_f32, indexer_state = item
                k_bytes = encode_hybrid_kv_tensor(k_f32, kv_t)
                v_bytes = encode_hybrid_kv_tensor(v_f32, kv_t)
                layer_states.append(
                    Qwen4LayerState(
                        row=Qwen4LayerRow(
                            layer_id=lid,
                            layer_type=MHSP_LAYER_TYPE_QSA,
                            presence=presence,
                            pool_stride=pool_stride,
                            n_pool=n_pos // pool_stride,
                        ),
                        k_bytes=k_bytes,
                        v_bytes=v_bytes,
                        indexer=indexer_state,
                    )
                )
            else:
                _, lid, conv_sd, ssm_3d = item
                layer_states.append(
                    Qwen4LayerState(
                        row=Qwen4LayerRow(
                            layer_id=lid,
                            layer_type=MHSP_LAYER_TYPE_GDN,
                            presence=MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                            pool_stride=1,
                            n_pool=n_pos,
                        ),
                        gdn=Qwen4GdnState(
                            conv_state=conv_sd.reshape(-1),
                            state=ssm_3d.reshape(-1),
                        ),
                    )
                )

        page = Qwen4StatePage(
            envelope=HybridEnvelope(
                magic=MHSP_MAGIC,
                version=rq.wire_version,
                flags=rq.wire_flags,
                header_bytes=HYBRID_ENVELOPE_BYTES,
                payload_bytes=0,
                n_pos=n_pos,
                tmax=snap["tmax"],
                model_fingerprint=snap["model_fp"],
                tokenizer_fingerprint=snap["tokenizer_fp"],
                adapter_fingerprint=snap["adapter_fp"],
                prefix_token_sha256=snap["prefix_sha"],
            ),
            header=header,
            layers=tuple(layer_states),
            ple_conv=snap["ple_conv"],
            tok_hist=snap["tok_i32"],
            last_h_nextn=snap["nextn_arr"],
        )
        return page.encode(
            rq,
            max_blob_bytes=self._max_page_bytes,
            max_decoded_bytes=self._max_decoded_bytes,
        )

    def extract_mhsp_page(
        self,
        block_ids_by_group: Sequence[Sequence[int]],
        *,
        n_pos: int,
        tmax: int,
        tok_hist: Sequence[int] | np.ndarray,
        model_fingerprint: bytes | str,
        tokenizer_fingerprint: bytes | str,
        adapter_fingerprint: bytes | str = b"\x00" * 32,
        kv_type: HybridKvType | str = HybridKvType.Q8_0,
        recurrent_quant: HybridRecurrentQuant | str = HybridRecurrentQuant.INT8_G32,
        last_h_nextn: np.ndarray | None = None,
        hidden: int | None = None,
        vocab: int | None = None,
        hc: int | None = None,
        ple_conv_k: int | None = None,
        ple_ngram: int | None = None,
        idx_hd: int | None = None,
        idx_kpool: int | None = None,
        gdn_nk: int | None = None,
        gdn_nv: int | None = None,
        gdn_dk: int | None = None,
        gdn_dv: int | None = None,
        gdn_dconv: int | None = None,
        gdn_state_transpose: bool | None = None,
        pos_offset: int = 0,
        enable_thinking: bool = False,
    ) -> bytes:
        """Atomically extract live Qwen4 QSA + Indexer + GDN + PLE caches into
        canonical ``MHSP`` v1 or v2 binary page bytes."""
        snap = self._snapshot_mhsp_page(
            block_ids_by_group,
            n_pos=n_pos,
            tmax=tmax,
            tok_hist=tok_hist,
            model_fingerprint=model_fingerprint,
            tokenizer_fingerprint=tokenizer_fingerprint,
            adapter_fingerprint=adapter_fingerprint,
            kv_type=kv_type,
            recurrent_quant=recurrent_quant,
            last_h_nextn=last_h_nextn,
            hidden=hidden,
            vocab=vocab,
            hc=hc,
            ple_conv_k=ple_conv_k,
            ple_ngram=ple_ngram,
            idx_hd=idx_hd,
            idx_kpool=idx_kpool,
            gdn_nk=gdn_nk,
            gdn_nv=gdn_nv,
            gdn_dk=gdn_dk,
            gdn_dv=gdn_dv,
            gdn_dconv=gdn_dconv,
            gdn_state_transpose=gdn_state_transpose,
            pos_offset=pos_offset,
            enable_thinking=enable_thinking,
        )
        return self._encode_mhsp_snapshot(snap)

    def _snapshot_chsp_page(
        self,
        block_ids_by_group: Sequence[Sequence[int]],
        *,
        n_pos: int,
        tmax: int,
        prefix_token_sha256: bytes | str,
        model_fingerprint: bytes | str,
        tokenizer_fingerprint: bytes | str,
        adapter_fingerprint: bytes | str = b"\x00" * 32,
        kv_type: HybridKvType | str = HybridKvType.Q8_0,
        recurrent_quant: HybridRecurrentQuant | str = HybridRecurrentQuant.INT8_G32,
        last_hidden: np.ndarray | None = None,
        hidden: int | None = None,
        n_heads: int | None = None,
        rope_dim: int | None = None,
        position_contract: bytes | str | None = None,
        layer_pattern: bytes | str | None = None,
        ssm_conv_kernel: int | None = None,
        ssm_n_groups: int | None = None,
        pos_offset: int = 0,
        enable_thinking: bool = False,
    ) -> dict[str, Any]:
        """Stage A (worker step thread): extract live Cascade 3 / Nemotron-H
        Mamba-2 + Attention caches into detached host arrays."""
        self._check_supported_execution_topology()
        if not isinstance(enable_thinking, bool) or enable_thinking is not False:
            raise MongrelKVSecurityError(
                "CHSP extraction requires enable_thinking=False"
            )
        if pos_offset != 0:
            raise MongrelKVCodecError(
                f"CHSP extraction requires pos_offset=0 (got {pos_offset})"
            )
        if self._kv_caches is None:
            raise MongrelKVError(
                "register_kv_caches must be called before extract_chsp_page"
            )
        if (
            type(n_pos) is not int
            or n_pos <= 0
            or type(tmax) is not int
            or n_pos > tmax
        ):
            raise MongrelKVCodecError(
                f"Invalid CHSP extraction range n_pos={n_pos}, tmax={tmax}"
            )

        kv_t = (
            kv_type
            if isinstance(kv_type, HybridKvType)
            else HybridKvType.F16
            if str(kv_type).strip().lower() == "f16"
            else HybridKvType.Q8_0
            if str(kv_type).strip().lower() == "q8_0"
            else (_ for _ in ()).throw(
                MongrelKVCodecError(f"Unsupported CHSP kv_type {kv_type!r}")
            )
        )
        rq = (
            recurrent_quant
            if isinstance(recurrent_quant, HybridRecurrentQuant)
            else HybridRecurrentQuant(str(recurrent_quant).strip().lower())
        )
        _, tp_size = _get_tp_rank_and_size()
        hf_cfg = self._get_hf_text_config()

        mamba_bindings = self._all_mamba_bindings()
        attn_bindings = sorted(
            (
                b
                for b in self._layer_bindings.values()
                if isinstance(b.spec, AttentionSpec)
                and not b.is_mamba
                and b.indexer_kind is None
                and b.spec.head_size_v > 0
            ),
            key=lambda b: (
                b.layer_idx if b.layer_idx is not None else -1,
                b.layer_name,
            ),
        )
        if not mamba_bindings and not attn_bindings:
            raise MongrelKVCodecError(
                "No Mamba-2 or Attention layers discovered in KVCacheConfig "
                "for CHSP capture"
            )

        if attn_bindings:
            a_spec = attn_bindings[0].spec
            assert isinstance(a_spec, AttentionSpec)
            n_kv_heads = int(a_spec.num_kv_heads) * tp_size
            head_dim = int(a_spec.head_size)
        else:
            n_kv_heads = int(getattr(hf_cfg, "num_key_value_heads", 1) or 1)
            head_dim = int(getattr(hf_cfg, "head_dim", 128) or 128)

        num_spec = self._speculative_num_tokens()
        if mamba_bindings:
            m_spec = mamba_bindings[0].spec
            assert isinstance(m_spec, MambaSpec)
            conv_sh, ssm_sh = m_spec.shapes[0], m_spec.shapes[1]
            ssm_n_heads = int(ssm_sh[0]) * tp_size
            ssm_head_dim = int(ssm_sh[1])
            ssm_state_size = int(ssm_sh[2])
            ssm_inner_size = ssm_n_heads * ssm_head_dim
            if ssm_conv_kernel is not None:
                eff_conv_kernel = ssm_conv_kernel
            elif getattr(hf_cfg, "conv_kernel", None):
                eff_conv_kernel = int(hf_cfg.conv_kernel)
            elif num_spec > 0:
                raise MongrelKVCodecError(
                    "Under speculative decoding, CHSP capture requires explicit "
                    "ssm_conv_kernel or hf_config.conv_kernel (cannot unambiguously "
                    "distinguish L vs L+K conv storage; fail closed)"
                )
            else:
                eff_conv_kernel = int(min(conv_sh) + 1)
            local_c = _infer_conv_dim_from_shape(
                conv_sh,
                logical_len=eff_conv_kernel - 1,
                num_spec=num_spec,
                layer_name=mamba_bindings[0].layer_name,
            )
            if ssm_n_groups is not None:
                eff_n_groups = ssm_n_groups
            elif getattr(hf_cfg, "n_groups", None) is not None:
                eff_n_groups = int(hf_cfg.n_groups)
            else:
                local_x = ssm_inner_size // tp_size
                rem = local_c - local_x
                if rem < 0 or rem % (2 * ssm_state_size) != 0:
                    raise MongrelKVCodecError(
                        f"Cannot infer ssm_n_groups from local_c={local_c}, "
                        f"local_x={local_x}, d_state={ssm_state_size}"
                    )
                local_g = rem // (2 * ssm_state_size)
                eff_n_groups = (
                    local_g if (tp_size > 1 and local_g == 1) else local_g * tp_size
                )
        else:
            ssm_n_heads = 0
            ssm_head_dim = 0
            ssm_state_size = 0
            ssm_inner_size = 0
            eff_conv_kernel = 1
            eff_n_groups = 0

        eff_hidden = (
            hidden
            if hidden is not None
            else int(getattr(hf_cfg, "hidden_size", 0) or head_dim)
        )
        eff_n_heads = (
            n_heads
            if n_heads is not None
            else int(getattr(hf_cfg, "num_attention_heads", 0) or n_kv_heads)
        )
        eff_rope_dim = (
            rope_dim
            if rope_dim is not None
            else (0 if self._default_rope_style == "none" else self._default_rope_dim)
        )
        if position_contract is not None:
            eff_pos_contract = (
                position_contract.encode("ascii")
                if isinstance(position_contract, str)
                else bytes(position_contract)
            )
        else:
            eff_pos_contract = (
                b"pure_nope" if eff_rope_dim == 0 else b"engine_post_rope"
            )

        if layer_pattern is not None:
            eff_pattern = (
                layer_pattern.encode("ascii")
                if isinstance(layer_pattern, str)
                else bytes(layer_pattern)
            )
        elif getattr(hf_cfg, "hybrid_override_pattern", None):
            eff_pattern = str(hf_cfg.hybrid_override_pattern).encode("ascii")
        else:
            # Dynamically derive pattern from discovered layer indices when contiguous.
            m_idxs = {b.layer_idx for b in mamba_bindings if b.layer_idx is not None}
            a_idxs = {b.layer_idx for b in attn_bindings if b.layer_idx is not None}
            if len(m_idxs) == len(mamba_bindings) and len(a_idxs) == len(attn_bindings):
                max_idx = max(m_idxs | a_idxs)
                pat_chars = []
                for idx in range(max_idx + 1):
                    if idx in m_idxs:
                        pat_chars.append("M")
                    elif idx in a_idxs:
                        pat_chars.append("*")
                    else:
                        pat_chars.append("E")
                eff_pattern = "".join(pat_chars).encode("ascii")
            else:
                eff_pattern = b""

        header = CascadeHeader(
            hidden=eff_hidden,
            n_mamba=len(mamba_bindings),
            n_attn=len(attn_bindings),
            n_heads=eff_n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            rope_dim=eff_rope_dim,
            ssm_conv_kernel=eff_conv_kernel,
            ssm_inner_size=ssm_inner_size,
            ssm_n_groups=eff_n_groups,
            ssm_state_size=ssm_state_size,
            ssm_n_heads=ssm_n_heads,
            ssm_head_dim=ssm_head_dim,
            kv_type=kv_t,
            last_hidden_valid=1,
            position_contract=eff_pos_contract,
            layer_pattern=eff_pattern,
        )
        header.validate()

        # Phase 1: Complete all TP-synchronized reads across all Mamba and
        # attention layers BEFORE any CPU-side KV encoding so no rank-local
        # encode failure can strand a peer in a subsequent layer's collective.
        raw_mamba_states: list[tuple[np.ndarray, np.ndarray]] = []
        for mb in mamba_bindings:
            conv_sd, ssm_3d = self._read_mamba_state_f32(
                mb,
                block_ids_by_group,
                end_token=n_pos,
                tp_size=tp_size,
                expect_ssm=True,
                conv_state_len=eff_conv_kernel - 1,
                conv_component_spec=(
                    "mamba2",
                    (ssm_inner_size, eff_n_groups, ssm_state_size),
                ),
                allow_gdn_transpose=False,
            )
            assert ssm_3d is not None
            raw_mamba_states.append((conv_sd, ssm_3d))

        raw_attn_states: list[tuple[np.ndarray, np.ndarray]] = [
            self._read_attention_kv_f32(
                ab,
                block_ids_by_group,
                start_token=0,
                n_tokens=n_pos,
                tp_size=tp_size,
            )
            for ab in attn_bindings
        ]

        if last_hidden is not None:
            lh_arr = np.ascontiguousarray(last_hidden, dtype=np.float32).reshape(-1)
            if lh_arr.size != eff_hidden or not np.all(np.isfinite(lh_arr)):
                raise MongrelKVCodecError("Invalid CHSP last_hidden shape or values")
        else:
            lh_arr = np.zeros(eff_hidden, dtype=np.float32)

        est_bytes = (
            int(lh_arr.nbytes)
            + sum(int(c.nbytes + s.nbytes) for c, s in raw_mamba_states)
            + sum(int(k.nbytes + v.nbytes) for k, v in raw_attn_states)
        )
        return {
            "header": header,
            "kv_t": kv_t,
            "rq": rq,
            "n_pos": n_pos,
            "tmax": tmax,
            "model_fp": normalize_fingerprint_32(
                model_fingerprint, "model_fingerprint"
            ),
            "tokenizer_fp": normalize_fingerprint_32(
                tokenizer_fingerprint, "tokenizer_fingerprint"
            ),
            "adapter_fp": normalize_fingerprint_32(
                adapter_fingerprint, "adapter_fingerprint"
            ),
            "prefix_sha": normalize_fingerprint_32(
                prefix_token_sha256, "prefix_token_sha256"
            ),
            "raw_mamba_states": raw_mamba_states,
            "raw_attn_states": raw_attn_states,
            "lh_arr": lh_arr,
            "estimated_bytes": est_bytes,
        }

    def _encode_chsp_snapshot(self, snap: dict[str, Any]) -> bytes:
        """Stage B (pure CPU, safe on background thread): encode detached
        Cascade host arrays into canonical ``CHSP`` v1 or v2 bytes."""
        kv_t: HybridKvType = snap["kv_t"]
        rq: HybridRecurrentQuant = snap["rq"]
        mamba_layers: list[CascadeMambaLayer] = [
            CascadeMambaLayer(
                conv_state=conv_sd.reshape(-1),
                ssm_state=ssm_3d.reshape(-1),
            )
            for conv_sd, ssm_3d in snap["raw_mamba_states"]
        ]
        attn_layers: list[CascadeAttnLayer] = [
            CascadeAttnLayer(
                k_bytes=encode_hybrid_kv_tensor(k_f32, kv_t),
                v_bytes=encode_hybrid_kv_tensor(v_f32, kv_t),
            )
            for k_f32, v_f32 in snap["raw_attn_states"]
        ]
        page = CascadeStatePage(
            envelope=HybridEnvelope(
                magic=CHSP_MAGIC,
                version=rq.wire_version,
                flags=rq.wire_flags,
                header_bytes=HYBRID_ENVELOPE_BYTES,
                payload_bytes=0,
                n_pos=snap["n_pos"],
                tmax=snap["tmax"],
                model_fingerprint=snap["model_fp"],
                tokenizer_fingerprint=snap["tokenizer_fp"],
                adapter_fingerprint=snap["adapter_fp"],
                prefix_token_sha256=snap["prefix_sha"],
            ),
            header=snap["header"],
            mamba_layers=tuple(mamba_layers),
            attn_layers=tuple(attn_layers),
            last_hidden=snap["lh_arr"],
        )
        return page.encode(
            rq,
            max_blob_bytes=self._max_page_bytes,
            max_decoded_bytes=self._max_decoded_bytes,
        )

    def extract_chsp_page(
        self,
        block_ids_by_group: Sequence[Sequence[int]],
        *,
        n_pos: int,
        tmax: int,
        prefix_token_sha256: bytes | str,
        model_fingerprint: bytes | str,
        tokenizer_fingerprint: bytes | str,
        adapter_fingerprint: bytes | str = b"\x00" * 32,
        kv_type: HybridKvType | str = HybridKvType.Q8_0,
        recurrent_quant: HybridRecurrentQuant | str = HybridRecurrentQuant.INT8_G32,
        last_hidden: np.ndarray | None = None,
        hidden: int | None = None,
        n_heads: int | None = None,
        rope_dim: int | None = None,
        position_contract: bytes | str | None = None,
        layer_pattern: bytes | str | None = None,
        ssm_conv_kernel: int | None = None,
        ssm_n_groups: int | None = None,
        pos_offset: int = 0,
        enable_thinking: bool = False,
    ) -> bytes:
        """Atomically extract live Cascade 3 / Nemotron-H Mamba-2 + Attention
        caches into canonical ``CHSP`` v1 or v2 binary page bytes."""
        snap = self._snapshot_chsp_page(
            block_ids_by_group,
            n_pos=n_pos,
            tmax=tmax,
            prefix_token_sha256=prefix_token_sha256,
            model_fingerprint=model_fingerprint,
            tokenizer_fingerprint=tokenizer_fingerprint,
            adapter_fingerprint=adapter_fingerprint,
            kv_type=kv_type,
            recurrent_quant=recurrent_quant,
            last_hidden=last_hidden,
            hidden=hidden,
            n_heads=n_heads,
            rope_dim=rope_dim,
            position_contract=position_contract,
            layer_pattern=layer_pattern,
            ssm_conv_kernel=ssm_conv_kernel,
            ssm_n_groups=ssm_n_groups,
            pos_offset=pos_offset,
            enable_thinking=enable_thinking,
        )
        return self._encode_chsp_snapshot(snap)

    def _write_confined_file_atomic(self, rel_path: str, payload: bytes) -> Path:
        """Atomically write ``payload`` inside the first configured
        ``allowed_capture_dirs`` root via descriptor-pinned ``O_NOFOLLOW``."""
        if not self._allowed_capture_dirs:
            raise MongrelKVSecurityError(
                "Disk capture disabled: configure allowed_capture_dirs"
            )
        parts = self._validate_capture_output_rel(rel_path)
        root = os.path.realpath(self._allowed_capture_dirs[0])
        o_dir = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0)
        o_step = o_dir | os.O_NOFOLLOW
        dir_fd = os.open(root, o_dir)
        try:
            for comp in parts[:-1]:
                try:
                    next_fd = os.open(comp, o_step, dir_fd=dir_fd)
                except FileNotFoundError:
                    os.mkdir(comp, 0o700, dir_fd=dir_fd)
                    next_fd = os.open(comp, o_step, dir_fd=dir_fd)
                except OSError as exc:
                    if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                        raise MongrelKVSecurityError(
                            f"Refusing symlink directory in capture path: {rel_path!r}"
                        ) from exc
                    raise
                os.close(dir_fd)
                dir_fd = next_fd

            leaf = parts[-1]
            # Reject replacing an existing symlink.
            try:
                lst = os.lstat(leaf, dir_fd=dir_fd)
                if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
                    raise MongrelKVSecurityError(
                        f"Refusing to overwrite symlink/non-regular file: {rel_path!r}"
                    )
            except FileNotFoundError:
                pass

            tmp_name = f".{leaf}.tmp.{secrets.token_hex(8)}"
            w_flags = (
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | os.O_NOFOLLOW
                | getattr(os, "O_CLOEXEC", 0)
            )
            fd = os.open(tmp_name, w_flags, 0o600, dir_fd=dir_fd)
            try:
                view = memoryview(payload)
                written = 0
                while written < len(view):
                    n = os.write(fd, view[written:])
                    if n <= 0:
                        raise OSError("short write during MongrelKV capture")
                    written += n
                os.fsync(fd)
            except Exception:
                os.close(fd)
                with contextlib.suppress(OSError):
                    os.unlink(tmp_name, dir_fd=dir_fd)
                raise
            os.close(fd)
            os.replace(tmp_name, leaf, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
            return Path(root) / Path(*parts)
        finally:
            os.close(dir_fd)

    def _unlink_confined_file_if_exists(self, rel_path: str) -> bool:
        """Unlink a regular file inside the first ``allowed_capture_dirs`` root
        via descriptor-pinned ``O_NOFOLLOW``; refuses symlinks and returns
        ``False`` if absent."""
        if not self._allowed_capture_dirs:
            return False
        parts = self._validate_capture_output_rel(rel_path)
        root = os.path.realpath(self._allowed_capture_dirs[0])
        o_dir = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0)
        o_step = o_dir | os.O_NOFOLLOW
        dir_fd = os.open(root, o_dir)
        try:
            for comp in parts[:-1]:
                try:
                    next_fd = os.open(comp, o_step, dir_fd=dir_fd)
                except FileNotFoundError:
                    return False
                except OSError as exc:
                    if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                        raise MongrelKVSecurityError(
                            f"Refusing symlink directory in capture path: {rel_path!r}"
                        ) from exc
                    raise
                os.close(dir_fd)
                dir_fd = next_fd
            leaf = parts[-1]
            try:
                lst = os.lstat(leaf, dir_fd=dir_fd)
            except FileNotFoundError:
                return False
            if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
                raise MongrelKVSecurityError(
                    f"Refusing to unlink symlink/non-regular file: {rel_path!r}"
                )
            os.unlink(leaf, dir_fd=dir_fd)
            return True
        finally:
            os.close(dir_fd)

    def _build_capture_manifest(
        self,
        task: MongrelKVCaptureTask,
        blob: bytes,
        page: ParsedMongrelPage,
    ) -> tuple[dict[str, Any], bytes]:
        raw_bytes = task.raw_source_bytes if task.raw_source_bytes is not None else b""
        content_hash = compute_sha256_hex(raw_bytes)
        checksum = compute_combined_page_checksum(raw_bytes, blob)
        if isinstance(page, MkkvPage):
            rep_kind = "mongrel_kv"
            layer_set = list(page.layer_ids)
            shape = [len(page.layers), page.n_tokens, page.n_kv_heads]
            if page.is_mixed_v2:
                dtype_s, quant_s = "mixed_v2", "mixed_v2"
            elif page.page_quant is KvQuantKind.BF16:
                dtype_s, quant_s = "bf16", "none"
            elif page.page_quant is KvQuantKind.INT8_G32:
                dtype_s, quant_s = "int8", "int8_g32"
            else:
                dtype_s, quant_s = "int4", "int4_g32"
            family = None
            n_pos = None
            tmax = None
            prefix_hex = None
            pos_contract = self._default_rope_style
        elif isinstance(page, Qwen4StatePage):
            rep_kind = "qwen4_hybrid_state"
            layer_set = [int(ls.row.layer_id) for ls in page.layers]
            shape = [page.header.n_layers, page.envelope.n_pos, page.header.n_kv_heads]
            dtype_s = "f16" if page.header.kv_type is HybridKvType.F16 else "q8_0"
            quant_s = page.recurrent_quant.value
            family = "qwen4"
            n_pos = page.envelope.n_pos
            tmax = page.envelope.tmax
            prefix_hex = page.envelope.prefix_token_sha256.hex()
            pos_contract = "full_prefix_0"
        else:
            rep_kind = "cascade_hybrid_state"
            layer_set = []
            shape = [page.header.n_attn, page.envelope.n_pos, page.header.n_kv_heads]
            dtype_s = "f16" if page.header.kv_type is HybridKvType.F16 else "q8_0"
            quant_s = page.recurrent_quant.value
            family = "cascade"
            n_pos = page.envelope.n_pos
            tmax = page.envelope.tmax
            prefix_hex = page.envelope.prefix_token_sha256.hex()
            pos_contract = page.header.position_contract.decode("ascii")

        manifest: dict[str, Any] = {
            "memory_id": 0,
            "revision_id": 1,
            "parent_id": None,
            "lineage_id": 0,
            "principal_scope": [0, 0],
            "policy_generation": 0,
            "transaction_generation": 0,
            "valid_from_ts": 0,
            "valid_to_ts": 0,
            "content_hash": content_hash,
            "source_byte_ranges": [],
            "tokenizer_fingerprint": (
                task.manifest_tokenizer_fingerprint
                if task.manifest_tokenizer_fingerprint is not None
                else task.tokenizer_fingerprint.hex()
            ),
            "token_ids": list(task.tok_hist),
            "byte_token_map": [],
            "embedder_fingerprint": "",
            "representation_kind": rep_kind,
            "model_fingerprint": (
                task.manifest_model_fingerprint
                if task.manifest_model_fingerprint is not None
                else task.model_fingerprint.hex()
            ),
            "adapter_fingerprint": (
                task.manifest_adapter_fingerprint
                if task.manifest_adapter_fingerprint is not None
                else (
                    None
                    if task.adapter_fingerprint == b"\x00" * 32
                    else task.adapter_fingerprint.hex()
                )
            ),
            "layer_set": layer_set,
            "shape": shape,
            "dtype": dtype_s,
            "quantization": quant_s,
            "position_contract": pos_contract,
            "payload_reference": task.output_path or task.handle or "",
            "checksum": checksum,
            "enable_thinking": False,
            "captured_token_origin": task.start_token,
        }
        if family is not None:
            manifest["family"] = family
        if n_pos is not None:
            manifest["n_pos"] = n_pos
        if tmax is not None:
            manifest["tmax"] = tmax
        if prefix_hex is not None:
            manifest["prefix_token_sha256"] = prefix_hex
        if task.system_prompt_sha256 is not None:
            manifest["system_prompt_sha256"] = task.system_prompt_sha256
        if task.base_fingerprint_obj is not None:
            manifest["base_fingerprint"] = dict(task.base_fingerprint_obj)
        if self._security_policy.manifest_hmac_key is not None:
            manifest["manifest_hmac_hex"] = sign_manifest_hmac(
                manifest, self._security_policy.manifest_hmac_key
            )
        return manifest, raw_bytes

    def _snapshot_capture_task_on_worker(
        self, task: MongrelKVCaptureTask
    ) -> _CapturedHostSnapshot:
        """Stage A (worker step thread): extract detached host arrays for all
        layers (plus optional MTP draft state) before GPU blocks are reused."""
        if task.forced_error is not None:
            raise MongrelKVCodecError(task.forced_error)
        mtp_payload: dict[str, Any] | None = None
        if task.page_format == "mkkv":
            if task.capture_mtp is True:
                raise MongrelKVCodecError(
                    "capture_mtp=True is only supported for MHSP captures"
                )
            lq_map = dict(task.mkkv_layer_quants) if task.mkkv_layer_quants else None
            payload = self._snapshot_mkkv_page(
                task.block_ids_by_group,
                scope=task.scope,
                n_tokens=task.n_tokens,
                version=task.mkkv_version,
                quant=task.mkkv_quant,
                layer_quants=lq_map,
                start_token=task.start_token,
                strict_bolt_geometry=self._strict_bolt_geometry,
            )
        elif task.page_format == "mhsp":
            payload = self._snapshot_mhsp_page(
                task.block_ids_by_group,
                n_pos=task.n_tokens,
                tmax=task.tmax,
                tok_hist=task.tok_hist,
                model_fingerprint=task.model_fingerprint,
                tokenizer_fingerprint=task.tokenizer_fingerprint,
                adapter_fingerprint=task.adapter_fingerprint,
                kv_type=task.kv_type,
                recurrent_quant=task.recurrent_quant,
                hidden=task.hidden,
                vocab=task.vocab,
                hc=task.hc,
                ple_conv_k=task.ple_conv_k,
                ple_ngram=task.ple_ngram,
                idx_hd=task.idx_hd,
                idx_kpool=task.idx_kpool,
                gdn_nk=task.gdn_nk,
                gdn_nv=task.gdn_nv,
                gdn_dk=task.gdn_dk,
                gdn_dv=task.gdn_dv,
                gdn_dconv=task.gdn_dconv,
                gdn_state_transpose=task.gdn_state_transpose,
                pos_offset=task.start_token,
            )
            mtp_bindings = self._resolve_draft_mtp_bindings()
            eligible_mtp = (
                self._enable_mtp_sidecar
                and self._is_speculative_decoding_enabled()
                and task.output_path is not None
                and task.start_token == 0
                and task.n_tokens >= 2
                and mtp_bindings is not None
            )
            if task.capture_mtp is True and not eligible_mtp:
                raise MongrelKVCodecError(
                    "capture_mtp=True requires enable_mtp_sidecar=True, a "
                    "disk-backed zero-offset MHSP capture with n_tokens >= 2, "
                    "and active MTP speculative decoding"
                )
            want_mtp = eligible_mtp if task.capture_mtp is None else task.capture_mtp
            if want_mtp:
                mtp_payload = self._snapshot_mtp_sidecar(
                    task,
                    n_pos=int(payload["n_pos"]),
                    kv_type=payload["kv_t"],
                )
        elif task.page_format == "chsp":
            if task.capture_mtp is True:
                raise MongrelKVCodecError(
                    "capture_mtp=True is only supported for MHSP captures"
                )
            if task.prefix_token_sha256 is None:
                raise MongrelKVCodecError(
                    "CHSP capture requires prefix_token_sha256 or prompt_token_ids"
                )
            payload = self._snapshot_chsp_page(
                task.block_ids_by_group,
                n_pos=task.n_tokens,
                tmax=task.tmax,
                prefix_token_sha256=task.prefix_token_sha256,
                model_fingerprint=task.model_fingerprint,
                tokenizer_fingerprint=task.tokenizer_fingerprint,
                adapter_fingerprint=task.adapter_fingerprint,
                kv_type=task.kv_type,
                recurrent_quant=task.recurrent_quant,
                hidden=task.hidden,
                n_heads=task.n_heads,
                rope_dim=task.rope_dim,
                position_contract=task.position_contract or None,
                layer_pattern=task.layer_pattern,
                ssm_conv_kernel=task.ssm_conv_kernel,
                ssm_n_groups=task.ssm_n_groups,
                pos_offset=task.start_token,
            )
        else:
            raise MongrelKVCodecError(
                f"Unsupported capture format {task.page_format!r}"
            )

        tp_rank, _ = _get_tp_rank_and_size()
        est_bytes = int(payload.get("estimated_bytes", 0))
        if mtp_payload is not None:
            est_bytes += int(mtp_payload.get("estimated_bytes", 0))
        return _CapturedHostSnapshot(
            task=task,
            tp_rank=tp_rank,
            payload_kind=task.page_format,
            payload=payload,
            mtp_payload=mtp_payload,
            estimated_bytes=est_bytes,
        )

    def _finalize_captured_snapshot(
        self, snap: _CapturedHostSnapshot
    ) -> dict[str, Any]:
        """Stage B (pure CPU + atomic disk I/O, thread-safe): quantize, encode,
        validate, hash, build manifest, and atomically publish page bytes."""
        task = snap.task
        if snap.payload_kind == "mkkv":
            blob = self._encode_mkkv_snapshot(snap.payload)
        elif snap.payload_kind == "mhsp":
            blob = self._encode_mhsp_snapshot(snap.payload)
        elif snap.payload_kind == "chsp":
            blob = self._encode_chsp_snapshot(snap.payload)
        else:
            raise MongrelKVCodecError(
                f"Unsupported capture format {snap.payload_kind!r}"
            )

        page = decode_any_page(
            blob,
            strict_bolt_geometry=self._strict_bolt_geometry,
            validate_numeric=True,
            max_blob_bytes=self._max_page_bytes,
            max_decoded_bytes=self._max_decoded_bytes,
        )
        manifest: dict[str, Any] | None = None
        raw_bytes: bytes | None = None
        if task.write_manifest:
            manifest, raw_bytes = self._build_capture_manifest(task, blob, page)

        mtp_blob: bytes | None = None
        if snap.mtp_payload is not None:
            assert isinstance(page, Qwen4StatePage)
            mtp_blob = self._encode_mtp_sidecar_snapshot(
                snap.mtp_payload, parent_blob=blob, parent_page=page
            )

        stored_handle: str | None = None
        written_path: str | None = None
        mtp_written_path: str | None = None
        if task.handle is not None or task.output_path is None:
            stored = self.page_store.put(
                task.tenant_id,
                blob,
                handle=task.handle,
                manifest=manifest,
                raw_sidecar_bytes=raw_bytes,
            )
            stored_handle = stored.handle
        if task.output_path is not None and snap.tp_rank == 0:
            with self._capture_io_lock:
                written = self._write_confined_file_atomic(task.output_path, blob)
                written_path = str(written)
                if task.page_format == "mhsp":
                    sidecar_rel = f"{task.output_path}{VLLM_MTP_SIDECAR_SUFFIX}"
                    if mtp_blob is not None:
                        try:
                            mtp_written = self._write_confined_file_atomic(
                                sidecar_rel, mtp_blob
                            )
                            mtp_written_path = str(mtp_written)
                        except Exception:
                            with contextlib.suppress(Exception):
                                self._unlink_confined_file_if_exists(sidecar_rel)
                            raise
                    else:
                        # Overwriting an MHSP page without an MTP sidecar must not
                        # leave an obsolete sidecar whose parent_mhsp_sha256 would
                        # fail closed on subsequent enabled loads.
                        self._unlink_confined_file_if_exists(sidecar_rel)
                if manifest is not None and raw_bytes is not None:
                    rel_p = Path(task.output_path)
                    m_rel = str(rel_p.with_suffix(".manifest.json"))
                    r_rel = str(rel_p.with_suffix(".raw"))
                    self._write_confined_file_atomic(r_rel, raw_bytes)
                    self._write_confined_file_atomic(
                        m_rel,
                        json.dumps(
                            manifest, ensure_ascii=False, separators=(",", ":")
                        ).encode("utf-8"),
                    )

        out_meta: dict[str, Any] = {
            "format": task.page_format,
            "sha256": compute_sha256_hex(blob),
            "crc32": compute_crc32(blob),
            "byte_len": len(blob),
            "n_tokens": task.n_tokens,
            "handle": stored_handle,
            "output_path": written_path,
        }
        if mtp_blob is not None:
            out_meta["mtp_sidecar_sha256"] = compute_sha256_hex(mtp_blob)
            out_meta["mtp_sidecar_path"] = mtp_written_path
        return out_meta

    def _execute_capture_task(self, task: MongrelKVCaptureTask) -> dict[str, Any]:
        snap = self._snapshot_capture_task_on_worker(task)
        return self._finalize_captured_snapshot(snap)

    def _snapshot_mtp_sidecar(
        self,
        task: MongrelKVCaptureTask,
        *,
        n_pos: int,
        kv_type: HybridKvType,
    ) -> dict[str, Any]:
        """Stage A (worker step thread): extract suffix-independent MTP draft
        state ``[0 .. P-2]`` into detached host arrays."""
        if self._kv_caches is None:
            raise MongrelKVError("register_kv_caches must be called before capture")
        if task.start_token != 0 or task.n_tokens < 2:
            raise MongrelKVCodecError(
                "MTP sidecar capture requires start_token=0 and n_tokens>=2 "
                f"(got start_token={task.start_token}, n_tokens={task.n_tokens})"
            )
        mtp_bindings = self._resolve_draft_mtp_bindings()
        if mtp_bindings is None:
            raise MongrelKVCodecError(
                "MTP sidecar capture requires a single-module MTP draft model"
            )
        self._validate_draft_layer_bindings()
        attn_b, raw_idx_b, comp_idx_b = mtp_bindings
        _, tp_size = _get_tp_rank_and_size()

        n_valid = n_pos - 1

        k_f32, v_f32 = self._read_attention_kv_f32(
            attn_b,
            task.block_ids_by_group,
            start_token=0,
            n_tokens=n_valid,
            tp_size=tp_size,
        )
        n_kv_heads = int(k_f32.shape[1])
        head_dim = int(k_f32.shape[2])

        has_indexer = raw_idx_b is not None and comp_idx_b is not None
        idx_hd = 0
        idx_kpool = 0
        n_complete_groups = 0
        n_open_raw = 0
        compressed_f32: np.ndarray | None = None
        open_raw_f32: np.ndarray | None = None

        if has_indexer:
            assert raw_idx_b is not None and comp_idx_b is not None
            comp_spec = comp_idx_b.spec
            assert isinstance(comp_spec, MLAAttentionSpec)
            idx_hd = int(comp_spec.head_size)
            idx_kpool = int(comp_spec.tokens_per_state)
            if idx_hd < 1 or not (1 <= idx_kpool <= 64):
                raise MongrelKVCodecError(
                    f"Unsupported draft QSA indexer geometry idx_hd={idx_hd}, "
                    f"idx_kpool={idx_kpool}"
                )
            n_complete_groups = n_valid // idx_kpool
            open_start = n_complete_groups * idx_kpool
            n_open_raw = n_valid - open_start

            local_err: Exception | None = None
            try:
                comp_arr = np.zeros((n_complete_groups, idx_hd), dtype=np.float32)
                if n_complete_groups > 0:
                    comp_cache = self._kv_caches.get(comp_idx_b.layer_name)
                    if comp_cache is None:
                        raise MongrelKVCodecError(
                            f"Draft compressed indexer {comp_idx_b.layer_name!r} "
                            "missing"
                        )
                    num_states = self._validate_qsa_compressed_spec(
                        comp_idx_b,
                        idx_hd=idx_hd,
                        idx_kpool=idx_kpool,
                        layer_id=comp_idx_b.layer_idx
                        if comp_idx_b.layer_idx is not None
                        else -1,
                    )
                    num_kblocks, _, kernel_states, _ = comp_cache.shape
                    kblk_ids, slot_offs = self._compute_attn_slot_indices(
                        tuple(task.block_ids_by_group[comp_idx_b.group_id]),
                        num_states,
                        kernel_states,
                        0,
                        n_complete_groups,
                        num_kblocks,
                    )
                    dev = comp_cache.device
                    comp_vals = (
                        comp_cache.transpose(1, 2)[kblk_ids.to(dev), slot_offs.to(dev)]
                        .detach()
                        .to(dtype=torch.float32, device="cpu")
                        .numpy()
                        .reshape(n_complete_groups, idx_hd)
                    )
                    if not np.all(np.isfinite(comp_vals)):
                        raise MongrelKVCodecError(
                            "Draft QSA compressed indexer contains non-finite values"
                        )
                    comp_arr = np.ascontiguousarray(comp_vals)

                open_arr = np.zeros((n_open_raw, idx_hd), dtype=np.float32)
                if n_open_raw > 0:
                    raw_cache = self._kv_caches.get(raw_idx_b.layer_name)
                    if raw_cache is None:
                        raise MongrelKVCodecError(
                            f"Draft raw indexer {raw_idx_b.layer_name!r} missing"
                        )
                    capacity, _, _ = self._validate_qsa_raw_spec(
                        raw_idx_b,
                        idx_hd=idx_hd,
                        idx_kpool=idx_kpool,
                        layer_id=raw_idx_b.layer_idx
                        if raw_idx_b.layer_idx is not None
                        else -1,
                    )
                    if n_open_raw > capacity:
                        raise MongrelKVCodecError(
                            f"Draft raw indexer capacity {capacity} < n_open_raw "
                            f"{n_open_raw}"
                        )
                    group_blocks = tuple(task.block_ids_by_group[raw_idx_b.group_id])
                    if not group_blocks:
                        raise MongrelKVCodecError(
                            f"No circular block allocated for {raw_idx_b.layer_name}"
                        )
                    bid = int(group_blocks[0])
                    if bid <= 0 or bid >= raw_cache.shape[0]:
                        raise MongrelKVCodecError(
                            f"Invalid draft raw indexer block_id={bid}"
                        )
                    positions = np.arange(open_start, n_valid, dtype=np.int64)
                    src_slots = positions % capacity
                    raw_vals = (
                        raw_cache[
                            bid,
                            0,
                            torch.from_numpy(src_slots).to(raw_cache.device),
                            :idx_hd,
                        ]
                        .detach()
                        .to(dtype=torch.float32, device="cpu")
                        .numpy()
                        .reshape(n_open_raw, idx_hd)
                    )
                    if not np.all(np.isfinite(raw_vals)):
                        raise MongrelKVCodecError(
                            "Draft QSA raw indexer contains non-finite values"
                        )
                    open_arr = np.ascontiguousarray(raw_vals)
                compressed_f32 = comp_arr
                open_raw_f32 = open_arr
            except Exception as exc:
                local_err = exc
            _tp_sync_local_error(
                local_err,
                tp_size=tp_size,
                context=f"draft QSA indexer {raw_idx_b.layer_name}",
            )

        est_bytes = int(k_f32.nbytes + v_f32.nbytes)
        if compressed_f32 is not None:
            est_bytes += int(compressed_f32.nbytes)
        if open_raw_f32 is not None:
            est_bytes += int(open_raw_f32.nbytes)
        return {
            "n_pos": n_pos,
            "n_valid": n_valid,
            "n_kv_heads": n_kv_heads,
            "head_dim": head_dim,
            "kv_t": kv_type,
            "has_indexer": has_indexer,
            "idx_hd": idx_hd,
            "idx_kpool": idx_kpool,
            "n_complete_groups": n_complete_groups,
            "n_open_raw": n_open_raw,
            "k_f32": k_f32,
            "v_f32": v_f32,
            "compressed_f32": compressed_f32,
            "open_raw_f32": open_raw_f32,
            "estimated_bytes": est_bytes,
        }

    def _encode_mtp_sidecar_snapshot(
        self,
        snap: dict[str, Any],
        *,
        parent_blob: bytes,
        parent_page: Qwen4StatePage,
    ) -> bytes:
        """Stage B (pure CPU, safe on background thread): encode detached MTP
        draft arrays into canonical ``.vllm_mtp`` sidecar bytes."""
        kv_t: HybridKvType = snap["kv_t"]
        k_bytes = encode_hybrid_kv_tensor(snap["k_f32"], kv_t)
        v_bytes = encode_hybrid_kv_tensor(snap["v_f32"], kv_t)
        sidecar = VllmMtpSidecar(
            parent_mhsp_sha256=hashlib.sha256(parent_blob).digest(),
            prefix_token_sha256=parent_page.envelope.prefix_token_sha256,
            model_fingerprint=parent_page.envelope.model_fingerprint,
            adapter_fingerprint=parent_page.envelope.adapter_fingerprint,
            n_pos=snap["n_pos"],
            n_valid_tokens=snap["n_valid"],
            n_kv_heads=snap["n_kv_heads"],
            head_dim=snap["head_dim"],
            kv_type=kv_t,
            has_indexer=snap["has_indexer"],
            idx_hd=snap["idx_hd"],
            idx_kpool=snap["idx_kpool"],
            n_complete_groups=snap["n_complete_groups"],
            n_open_raw=snap["n_open_raw"],
            k_bytes=k_bytes,
            v_bytes=v_bytes,
            compressed_f32=snap["compressed_f32"],
            open_raw_f32=snap["open_raw_f32"],
        )
        return encode_vllm_mtp_sidecar(
            sidecar,
            max_blob_bytes=self._max_page_bytes,
            max_decoded_bytes=self._max_decoded_bytes,
        )

    def _extract_mtp_sidecar_bytes(
        self,
        task: MongrelKVCaptureTask,
        *,
        parent_blob: bytes,
        parent_page: Qwen4StatePage,
    ) -> bytes:
        """Extract strictly suffix-independent MTP draft state ``[0 .. P-2]``
        (KV + optional QSA compressed complete groups + open-group raw ring)
        bound cryptographically to ``parent_blob``."""
        snap = self._snapshot_mtp_sidecar(
            task,
            n_pos=parent_page.envelope.n_pos,
            kv_type=parent_page.header.kv_type,
        )
        return self._encode_mtp_sidecar_snapshot(
            snap, parent_blob=parent_blob, parent_page=parent_page
        )

    # -----------------------------------------------------------------------
    # Worker-side step hooks
    # -----------------------------------------------------------------------

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, MongrelKVConnectorMetadata)
        self._loaded_layers_this_step.clear()
        self._last_loaded_req_ids.clear()
        for rid in metadata.cleared_failed_load_req_ids:
            self._failed_load_req_ids.discard(rid)
            self._failed_sync_recving.discard(rid)
        if not metadata.loads:
            return

        for task in metadata.loads:
            try:
                self._execute_load_task(task)
                self._last_loaded_req_ids.add(task.req_id)
                self._failed_load_req_ids.discard(task.req_id)
            except Exception as exc:
                logger.error(
                    "MongrelKV synchronous load failed for request %s: %s",
                    task.req_id,
                    exc,
                )
                self._failed_sync_recving.add(task.req_id)
                self._failed_load_req_ids.add(task.req_id)
                if self._raise_on_worker_error:
                    raise

    def wait_for_layer_load(self, layer_name: str) -> None:
        # Synchronous loads complete in start_load_kv on the active compute stream.
        return

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs: Any,
    ) -> None:
        # Full multi-group atomic capture (Attention + Mamba/GDN + QSA Indexer +
        # PLE) runs once in wait_for_save() after all layers complete forward.
        return

    def _record_worker_capture_result(
        self, req_id: str, result: dict[str, Any]
    ) -> None:
        with self._capture_state_lock:
            self._captured_results.pop(req_id, None)
            self._captured_results[req_id] = result
            while len(self._captured_results) > _MAX_WORKER_CAPTURE_HISTORY:
                oldest = next(iter(self._captured_results))
                del self._captured_results[oldest]

    def _record_worker_capture_failure(self, req_id: str, err: str) -> None:
        with self._capture_state_lock:
            self._failed_captures.pop(req_id, None)
            self._failed_captures[req_id] = err
            while len(self._failed_captures) > _MAX_WORKER_CAPTURE_HISTORY:
                oldest = next(iter(self._failed_captures))
                del self._failed_captures[oldest]

    def _run_async_capture_finalize(
        self, snap: _CapturedHostSnapshot, reserved_bytes: int
    ) -> None:
        req_id = snap.task.req_id
        try:
            res = self._finalize_captured_snapshot(snap)
            self._record_worker_capture_result(req_id, res)
            with self._async_cond:
                self._async_completed += 1
            with self._capture_state_lock:
                self._async_finished_captures.add(req_id)
        except Exception as exc:
            logger.error(
                "MongrelKV async state capture failed for request %s: %s",
                req_id,
                exc,
            )
            self._record_worker_capture_failure(req_id, str(exc))
            with self._async_cond:
                self._async_failed += 1
        finally:
            with self._async_cond:
                self._async_inflight_tasks -= 1
                self._async_inflight_bytes -= reserved_bytes
                self._async_cond.notify_all()

    def _submit_async_capture_snapshot(self, snap: _CapturedHostSnapshot) -> None:
        nbytes = max(1, int(snap.estimated_bytes))
        req_id = snap.task.req_id
        run_inline = False
        with self._async_cond:
            if self._async_shutdown:
                raise MongrelKVError(
                    "MongrelKVConnector async capture executor is already shut down"
                )
            if nbytes > self._async_capture_max_inflight_bytes:
                while self._async_inflight_tasks > 0:
                    self._async_backpressure_waits += 1
                    self._async_cond.wait()
                self._async_sync_fallbacks += 1
                run_inline = True
            else:
                while (
                    self._async_inflight_tasks >= self._async_capture_max_inflight_tasks
                    or self._async_inflight_bytes + nbytes
                    > self._async_capture_max_inflight_bytes
                ):
                    self._async_backpressure_waits += 1
                    self._async_cond.wait()
                    if self._async_shutdown:
                        raise MongrelKVError(
                            "MongrelKVConnector shut down while waiting for "
                            "async capture backpressure budget"
                        )
                self._async_inflight_tasks += 1
                self._async_inflight_bytes += nbytes
                if self._async_inflight_tasks > self._async_peak_inflight_tasks:
                    self._async_peak_inflight_tasks = self._async_inflight_tasks
                if self._async_inflight_bytes > self._async_peak_inflight_bytes:
                    self._async_peak_inflight_bytes = self._async_inflight_bytes
                self._async_submitted += 1
                if self._async_executor is None:
                    self._async_executor = ThreadPoolExecutor(
                        max_workers=self._async_capture_workers,
                        thread_name_prefix="mongrelkv-capture",
                    )
                fut = self._async_executor.submit(
                    self._run_async_capture_finalize, snap, nbytes
                )
                self._async_futures.add(fut)
                fut.add_done_callback(self._on_async_future_done)

        if run_inline:
            try:
                res = self._finalize_captured_snapshot(snap)
                self._record_worker_capture_result(req_id, res)
                with self._async_cond:
                    self._async_completed += 1
                with self._capture_state_lock:
                    self._async_finished_captures.add(req_id)
            except Exception as exc:
                logger.error(
                    "MongrelKV async capture inline fallback failed for %s: %s",
                    req_id,
                    exc,
                )
                self._record_worker_capture_failure(req_id, str(exc))
                with self._async_cond:
                    self._async_failed += 1
                if self._raise_on_worker_error:
                    raise

    def _on_async_future_done(self, fut: Future[None]) -> None:
        with self._async_cond:
            self._async_futures.discard(fut)

    def wait_for_async_captures(self, timeout: float | None = None) -> bool:
        """Block until all currently submitted background captures finish.
        Returns ``True`` if drained, ``False`` if ``timeout`` elapsed."""
        deadline = None if timeout is None else (time.monotonic() + max(0.0, timeout))
        with self._async_cond:
            while self._async_inflight_tasks > 0:
                if deadline is None:
                    self._async_cond.wait()
                else:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        return False
                    self._async_cond.wait(timeout=rem)
            return True

    def shutdown(self) -> None:
        """Drain all in-flight background captures cleanly and release worker
        pools. Safe to invoke multiple times."""
        with self._async_cond:
            self._async_shutdown = True
            self._async_cond.notify_all()
            executor = self._async_executor
            self._async_executor = None
        if executor is not None:
            executor.shutdown(wait=True)
        self._staging_pool.clear()

    def wait_for_save(self) -> None:
        if not self.has_connector_metadata():
            return
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, MongrelKVConnectorMetadata):
            return
        for rid in metadata.cleared_failed_load_req_ids:
            self._failed_load_req_ids.discard(rid)
            self._failed_sync_recving.discard(rid)
        if not metadata.captures:
            return
        _, tp_size = _get_tp_rank_and_size()
        for task in metadata.captures:
            local_load_failed = (
                task.req_id in self._failed_load_req_ids
                or task.req_id in self._failed_sync_recving
            )
            any_load_failed = (
                _tp_any_bool(local_load_failed, tp_size=tp_size)
                if tp_size > 1
                else local_load_failed
            )
            if any_load_failed:
                err_msg = (
                    f"MongrelKV state capture aborted for request {task.req_id}: "
                    "synchronous load failed for this request (fail closed)"
                )
                logger.error("%s", err_msg)
                self._record_worker_capture_failure(task.req_id, err_msg)
                if self._raise_on_worker_error:
                    raise MongrelKVCodecError(err_msg)
                continue
            try:
                if self._async_capture:
                    snap = self._snapshot_capture_task_on_worker(task)
                    self._submit_async_capture_snapshot(snap)
                else:
                    res = self._execute_capture_task(task)
                    self._record_worker_capture_result(task.req_id, res)
            except Exception as exc:
                logger.error(
                    "MongrelKV state capture failed for request %s: %s",
                    task.req_id,
                    exc,
                )
                self._record_worker_capture_failure(task.req_id, str(exc))
                if self._raise_on_worker_error:
                    raise

    def get_captured_result(self, req_id: str) -> dict[str, Any] | None:
        """Return worker-side capture metadata for ``req_id``, if completed."""
        with self._capture_state_lock:
            return self._captured_results.get(req_id)

    def pop_captured_result(self, req_id: str) -> dict[str, Any] | None:
        """Pop worker-side capture metadata for ``req_id``, if present."""
        with self._capture_state_lock:
            return self._captured_results.pop(req_id, None)

    def get_capture_failure(self, req_id: str) -> str | None:
        """Return worker-side capture failure reason for ``req_id``, if any."""
        with self._capture_state_lock:
            return self._failed_captures.get(req_id)

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        for rid in finished_req_ids:
            self._failed_load_req_ids.discard(rid)
        if self._async_capture:
            with self._capture_state_lock:
                if self._async_finished_captures:
                    done = set(self._async_finished_captures)
                    self._async_finished_captures.clear()
                    return done, None
        return None, None

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        for rid in finished_req_ids:
            self._failed_load_req_ids.discard(rid)
        failed_sync = self._failed_sync_recving
        self._failed_sync_recving = set()
        # Both sync captures and async captures detach their host snapshot
        # inside wait_for_save() so request_finished*() returns
        # delay_free_blocks=False; finished_sending is reserved for transfers
        # whose GPU KV blocks are retained by the scheduler until completion.
        return KVConnectorTransferResults(
            finished_sending=set(),
            finished_recving=set(),
            failed_sync_recving=failed_sync,
        )

    def get_block_ids_with_load_errors(self) -> set[int]:
        return set()
