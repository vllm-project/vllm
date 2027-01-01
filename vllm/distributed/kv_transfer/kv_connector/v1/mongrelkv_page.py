# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fail-closed binary codecs, dequantizers, RoPE rebasing, and security checks
for Mindfall Approach 2 MongrelKV memory pages.

Supports three canonical Mindfall / MongrelKV wire formats byte-for-byte:
1. ``MKKV`` v1 / v2 (``spec/MKKV-v2.md``): sparse global-only or arbitrary-scope
   KV pages (e.g. Bolt E4B ``fa_5_11_17_23`` / ``fa_plus_22`` with mixed
   ``l23q8_restq4`` per-layer BF16 / INT8-G32 / INT4-G32 quantization).
2. ``MHSP`` v1 / v2 (``spec/MHSP-v2.md``): Qwen4 hybrid QSA + GDN + PLE state
   pages with v2 disk-only GDN recurrent quantization restored once to FP32.
3. ``CHSP`` v1 / v2 (``spec/CHSP-v2.md``): Cascade 3 hybrid Mamba-2 +
   Attention state pages with v2 disk-only SSM quantization restored to FP32.

Every bounds check, finiteness check, checksum/CRC32/HMAC check, closed-schema
manifest check, fingerprint check, and descriptor-pinned path-confinement check
fails closed before any tensor allocation or KV cache mutation.
"""

from __future__ import annotations

import enum
import errno
import hashlib
import hmac
import io
import json
import math
import os
import re
import stat
import struct
import threading
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Common limits & error taxonomy (spec/SECURITY.md §3)
# ---------------------------------------------------------------------------

MAX_MONGREL_KV_BLOB_BYTES: int = 1 * 1024 * 1024 * 1024
MAX_MONGREL_KV_DECODED_BYTES: int = 4 * 1024 * 1024 * 1024
LONG_CONTEXT_MAX_MONGREL_KV_BLOB_BYTES: int = 3 * 1024 * 1024 * 1024
LONG_CONTEXT_MAX_MONGREL_KV_DECODED_BYTES: int = 8 * 1024 * 1024 * 1024
HARD_MAX_MONGREL_KV_BLOB_BYTES: int = LONG_CONTEXT_MAX_MONGREL_KV_BLOB_BYTES
HARD_MAX_MONGREL_KV_DECODED_BYTES: int = LONG_CONTEXT_MAX_MONGREL_KV_DECODED_BYTES
MAX_MONGREL_KV_LAYERS: int = 64
MAX_MONGREL_KV_HEAD_DIM: int = 65535
MAX_MANIFEST_BYTES: int = 4 * 1024 * 1024
MAX_HANDLE_LEN: int = 128
MAX_TENANT_LEN: int = 128

MAX_ROPE_DELTA_POS: int = (1 << 53) - 1
_F32_MAX_F64: float = float(np.finfo(np.float32).max)

MONGRELKV_SALT_PREFIX: str = "mongrelkv:"
STANDARD_SALT_ESCAPE_PREFIX: str = "standard:"

DEFAULT_CACHE_BYTES: int = 512 * 1024 * 1024
DEFAULT_CACHE_ENTRIES: int = 128

_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_CRC32_HEX_RE = re.compile(r"^(?:0x|0X)?[0-9a-fA-F]{1,8}$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]+$")


class MongrelKVError(ValueError):
    """Base fail-closed error raised by MongrelKV parsing and validation."""


class MongrelKVSecurityError(MongrelKVError):
    """Raised on path traversal, checksum, signature, or fingerprint failure."""


class MongrelKVCodecError(MongrelKVError):
    """Raised on malformed, truncated, non-finite, or incompatible wire data."""


# ---------------------------------------------------------------------------
# MKKV v1 / v2 constants & enums (canonical parity with spec/MKKV-v2.md)
# ---------------------------------------------------------------------------

MONGREL_KV_MAGIC: bytes = b"MKKV"
MONGREL_KV_VERSION_V1: int = 1
MONGREL_KV_VERSION_V2: int = 2
MONGREL_KV_QUANT_MIXED_V2: int = 0xFF

MONGREL_KV_HEADER_FMT: str = "<4sHBBHHIHH"
MONGREL_KV_HEADER_BYTES: int = struct.calcsize(MONGREL_KV_HEADER_FMT)  # 20
MONGREL_KV_V1_DESC_FMT: str = "<HHBBIIII"
MONGREL_KV_V1_DESC_BYTES: int = struct.calcsize(MONGREL_KV_V1_DESC_FMT)  # 22
MONGREL_KV_V2_DESC_FMT: str = "<HHBBBBIIII"
MONGREL_KV_V2_DESC_BYTES: int = struct.calcsize(MONGREL_KV_V2_DESC_FMT)  # 24

BOLT_KV_HEADS: int = 2
BOLT_LOCAL_HEAD_DIM: int = 256
BOLT_GLOBAL_HEAD_DIM: int = 512
BOLT_GLOBAL_ROPE_DIM: int = 128
BOLT_GLOBAL_ROPE_BASE: float = 1_000_000.0

GLOBAL_LAYERS: frozenset[int] = frozenset({5, 11, 17, 23, 29, 35, 41})

SCOPE_GENERIC_GLOBAL: str = "generic_global"
SCOPE_ID_GENERIC_GLOBAL: int = 8

SCOPE_LAYERS_MAP: dict[str, tuple[int, ...]] = {
    "full_0_23": tuple(range(24)),
    "top_17_23": (17, 18, 19, 20, 21, 22, 23),
    "donor_22_23": (22, 23),
    "donor_23_only": (23,),
    "fa_5_11_17_23": (5, 11, 17, 23),
    "fa_plus_22": (5, 11, 17, 22, 23),
    "fa_plus_top17": (5, 11, 17, 18, 19, 20, 21, 22, 23),
    "top_11_23": tuple(range(11, 24)),
}

SCOPE_TO_WIRE_ID: dict[str, int] = {
    "full_0_23": 0,
    "top_17_23": 1,
    "donor_22_23": 2,
    "donor_23_only": 3,
    "fa_5_11_17_23": 4,
    "fa_plus_22": 5,
    "fa_plus_top17": 6,
    "top_11_23": 7,
    SCOPE_GENERIC_GLOBAL: SCOPE_ID_GENERIC_GLOBAL,
}
WIRE_ID_TO_SCOPE: dict[int, str] = {v: k for k, v in SCOPE_TO_WIRE_ID.items()}


def scope_has_local_layers(scope: str) -> bool:
    """Return True if a named MKKV scope contains any local SWA layers."""
    if scope == SCOPE_GENERIC_GLOBAL:
        return False
    if scope not in SCOPE_LAYERS_MAP:
        raise MongrelKVCodecError(f"Unknown MKKV scope: {scope!r}")
    return any(lid not in GLOBAL_LAYERS for lid in SCOPE_LAYERS_MAP[scope])


def _validate_generic_global_layer_ids(
    keys: Sequence[Any] | set[Any],
) -> tuple[int, ...]:
    """Validate and return strictly ascending uint16 layer IDs for scope_id=8."""
    for lid in keys:
        if type(lid) is not int or lid < 0 or lid > 0xFFFF:
            raise MongrelKVCodecError(
                f"MKKV generic_global layer_id must be uint16 int (0..=65535), "
                f"got {lid!r}"
            )
    sorted_ids = tuple(sorted(keys))
    if not sorted_ids or len(sorted_ids) > MAX_MONGREL_KV_LAYERS:
        raise MongrelKVCodecError(
            f"MKKV generic_global requires 1..={MAX_MONGREL_KV_LAYERS} layers, "
            f"got {len(sorted_ids)}"
        )
    return sorted_ids


class KvQuantKind(enum.Enum):
    """Per-page (v1) or per-layer (v2) quantization format for MKKV pages."""

    BF16 = "bf16"
    INT8_G32 = "int8_g32"
    INT4_G32 = "int4_g32"

    @property
    def v1_wire_id(self) -> int:
        if self is KvQuantKind.BF16:
            return 0
        if self is KvQuantKind.INT8_G32:
            return 1
        return 2

    @property
    def v2_wire_id(self) -> int:
        # Intentionally 1/2/3 in v2 so 0 always fails closed.
        if self is KvQuantKind.BF16:
            return 1
        if self is KvQuantKind.INT8_G32:
            return 2
        return 3

    @property
    def group_size(self) -> int:
        return 0 if self is KvQuantKind.BF16 else 32

    @classmethod
    def from_v1_u8(cls, raw: int) -> KvQuantKind:
        if raw == 0:
            return cls.BF16
        if raw == 1:
            return cls.INT8_G32
        if raw == 2:
            return cls.INT4_G32
        raise MongrelKVCodecError(f"Unknown MKKV v1 quant_id: {raw}")

    @classmethod
    def from_v2_u8(cls, raw: int) -> KvQuantKind:
        if raw == 1:
            return cls.BF16
        if raw == 2:
            return cls.INT8_G32
        if raw == 3:
            return cls.INT4_G32
        raise MongrelKVCodecError(
            f"Invalid MKKV v2 layer_quant_id {raw} "
            "(expected 1=bf16, 2=int8_g32, 3=int4_g32)"
        )

    @classmethod
    def from_name(cls, name: str) -> KvQuantKind:
        norm = name.strip().lower()
        for item in cls:
            if item.value == norm:
                return item
        raise MongrelKVCodecError(f"Unknown MKKV quantization name: {name!r}")


# ---------------------------------------------------------------------------
# Hybrid envelope / MHSP / CHSP constants (spec/MHSP-v2.md & spec/CHSP-v2.md)
# ---------------------------------------------------------------------------

CHSP_MAGIC: bytes = b"CHSP"
MHSP_MAGIC: bytes = b"MHSP"
HYBRID_STATE_PAGE_VERSION_V1: int = 1
HYBRID_STATE_PAGE_VERSION_V2: int = 2
MAX_HYBRID_PAGE_BYTES: int = 1 * 1024 * 1024 * 1024
HYBRID_ENVELOPE_FMT: str = "<4sHHIIII32s32s32s32s"
HYBRID_ENVELOPE_BYTES: int = struct.calcsize(HYBRID_ENVELOPE_FMT)  # 152
HYBRID_FINGERPRINT_BYTES: int = 32
HYBRID_RECURRENT_GROUP_SIZE: int = 32

HYBRID_FLAG_ENABLE_THINKING: int = 0x0001
HYBRID_FLAG_RECURRENT_QUANT_MASK: int = 0x000E
HYBRID_FLAG_RECURRENT_QUANT_INT8_G32: int = 0x0002
HYBRID_FLAG_RECURRENT_QUANT_BF16: int = 0x0004

# MHSP (Qwen4) constants
MHSP_KV_TYPE_F16: int = 0
MHSP_KV_TYPE_Q8_0: int = 1
MHSP_FIXED_HEADER_FMT: str = "<18I4B"
MHSP_FIXED_HEADER_BYTES: int = struct.calcsize(MHSP_FIXED_HEADER_FMT)  # 76
MHSP_LAYER_ROW_FMT: str = "<HBBIII"
MHSP_LAYER_ROW_BYTES: int = struct.calcsize(MHSP_LAYER_ROW_FMT)  # 16
MHSP_INDEXER_RING_ENTRIES: int = 64
MHSP_MAX_PLE_NGRAM: int = 64
MHSP_MAX_LAYERS_NO_MTP: int = 65536
MHSP_MAX_LAYERS_WITH_MTP: int = 65535

MHSP_PRESENCE_KV: int = 0b0001
MHSP_PRESENCE_INDEXER: int = 0b0010
MHSP_PRESENCE_GDN: int = 0b0100
MHSP_PRESENCE_CONV: int = 0b1000

MHSP_LAYER_TYPE_GDN: int = 1
MHSP_LAYER_TYPE_QSA: int = 2
MHSP_LAYER_TYPE_MTP: int = 3

# CHSP (Cascade 3) constants
CHSP_KV_TYPE_F16: int = 0
CHSP_KV_TYPE_Q8_0: int = 1
CHSP_KV_TYPE_F32_REJECTED: int = 2
CHSP_FIXED_HEADER_FMT: str = "<13IBBHH"
CHSP_FIXED_HEADER_BYTES: int = struct.calcsize(CHSP_FIXED_HEADER_FMT)  # 58
CHSP_MAX_LAYERS: int = 65536

# Mindfall base fingerprint schema versions
BASE_FINGERPRINT_FILENAME: str = "mindfall_base_fingerprint.json"
SUPPORTED_BASE_FINGERPRINT_SCHEMAS: frozenset[str] = frozenset(
    {
        "mindfall.base_vo_fingerprint.v1",
        "mindfall.base_vo_fingerprint.v2",
    }
)

# Closed MemoryPageManifest schema matching Mindfall Rust serde_json::to_vec
_MANIFEST_REQUIRED_FIELDS: tuple[tuple[str, Any], ...] = (
    ("memory_id", 0),
    ("revision_id", 0),
    ("parent_id", None),
    ("lineage_id", 0),
    ("principal_scope", [0, 0]),
    ("policy_generation", 0),
    ("transaction_generation", 0),
    ("valid_from_ts", 0),
    ("valid_to_ts", 0),
    ("content_hash", ""),
    ("source_byte_ranges", []),
    ("tokenizer_fingerprint", ""),
    ("token_ids", []),
    ("byte_token_map", []),
    ("embedder_fingerprint", ""),
    ("representation_kind", ""),
    ("model_fingerprint", ""),
    ("adapter_fingerprint", None),
    ("layer_set", []),
    ("shape", []),
    ("dtype", ""),
    ("quantization", ""),
    ("position_contract", ""),
    ("payload_reference", ""),
    ("checksum", ""),
)

_MANIFEST_OPTIONAL_FIELDS: tuple[tuple[str, str], ...] = (
    ("manifest_schema", "opt"),
    ("ordered_revisions", "ordered_revisions"),
    ("prefix_token_sha256", "opt"),
    ("n_pos", "opt"),
    ("tmax", "opt"),
    ("enable_thinking", "opt"),
    ("separator", "opt"),
    ("family", "opt"),
    ("question_sha256", "opt"),
    ("system_prompt_sha256", "opt"),
    ("chunk_spans", "chunk_spans"),
    ("rank0_chunk_id", "opt"),
    ("chunk_layout_unknown", "bool_true"),
    ("constituent_memory_ids", "nonempty_list"),
    ("captured_token_origin", "opt"),
    ("base_fingerprint", "base_fingerprint"),
)

_BASE_FINGERPRINT_KEYS: tuple[str, ...] = (
    "schema",
    "base_model_name_or_path",
    "vo_basis_sha256",
    "is_oscar_rv_folded",
    "rotation_kind",
    "rotation_layers",
    "rotation_sha256",
)

_ORDERED_REVISION_KEYS: tuple[str, ...] = (
    "memory_id",
    "revision_id",
    "lineage_id",
    "content_hash",
    "valid_from_ts",
    "valid_to_ts",
    "repo_id",
)

_CHUNK_SPAN_KEYS: tuple[str, ...] = ("id", "start", "end")

_MANIFEST_ALL_ALLOWED_KEYS: frozenset[str] = frozenset(
    {k for k, _ in _MANIFEST_REQUIRED_FIELDS}
    | {k for k, _ in _MANIFEST_OPTIONAL_FIELDS}
    | {"manifest_hmac_hex"}
)
_BASE_FINGERPRINT_ALLOWED_KEYS: frozenset[str] = frozenset(_BASE_FINGERPRINT_KEYS)
_ORDERED_REVISION_ALLOWED_KEYS: frozenset[str] = frozenset(_ORDERED_REVISION_KEYS)
_CHUNK_SPAN_ALLOWED_KEYS: frozenset[str] = frozenset(_CHUNK_SPAN_KEYS)


class HybridRecurrentQuant(enum.Enum):
    """Disk storage format for recurrent state matrices in MHSP / CHSP pages."""

    FP32 = "fp32"
    INT8_G32 = "int8_g32"
    BF16 = "bf16"

    @property
    def wire_version(self) -> int:
        return (
            HYBRID_STATE_PAGE_VERSION_V1
            if self is HybridRecurrentQuant.FP32
            else HYBRID_STATE_PAGE_VERSION_V2
        )

    @property
    def wire_flags(self) -> int:
        if self is HybridRecurrentQuant.FP32:
            return 0
        if self is HybridRecurrentQuant.INT8_G32:
            return HYBRID_FLAG_RECURRENT_QUANT_INT8_G32
        return HYBRID_FLAG_RECURRENT_QUANT_BF16

    def encoded_byte_len(
        self,
        n_elements: int,
        what: str = "recurrent",
        *,
        max_bytes: int = MAX_HYBRID_PAGE_BYTES,
    ) -> int:
        if n_elements < 0:
            raise MongrelKVCodecError(f"{what} element count must be >= 0")
        if self is HybridRecurrentQuant.FP32:
            return _checked_byte_len((n_elements, 4), what, max_bytes=max_bytes)
        if self is HybridRecurrentQuant.BF16:
            return _checked_byte_len((n_elements, 2), what, max_bytes=max_bytes)
        n_groups = (
            n_elements + HYBRID_RECURRENT_GROUP_SIZE - 1
        ) // HYBRID_RECURRENT_GROUP_SIZE
        total = n_groups * 2 + n_elements
        if total > max_bytes:
            raise MongrelKVCodecError(
                f"{what} byte size {total} exceeds {max_bytes} ceiling"
            )
        return total


class HybridKvType(enum.Enum):
    """Attention KV wire layout in MHSP (Qwen4) and CHSP (Cascade 3) pages."""

    F16 = 0
    Q8_0 = 1

    @classmethod
    def from_u8(cls, raw: int, *, family: str) -> HybridKvType:
        if raw == 0:
            return cls.F16
        if raw == 1:
            return cls.Q8_0
        if family == "CHSP" and raw == CHSP_KV_TYPE_F32_REJECTED:
            raise MongrelKVCodecError(
                "CHSP kv_type 2 (F32) is rejected; served Cascade KV is F16 or Q8_0"
            )
        raise MongrelKVCodecError(f"Unknown {family} kv_type {raw}")

    def head_bytes(
        self,
        head_dim: int,
        *,
        family: str,
        max_bytes: int = MAX_HYBRID_PAGE_BYTES,
    ) -> int:
        if head_dim <= 0:
            raise MongrelKVCodecError(f"{family} head_dim must be >= 1")
        if self is HybridKvType.F16:
            return _checked_byte_len(
                (head_dim, 2), f"{family} F16 head bytes", max_bytes=max_bytes
            )
        if head_dim % 32 != 0:
            raise MongrelKVCodecError(
                f"{family} Q8_0 head_dim ({head_dim}) must be a multiple of 32"
            )
        return _checked_byte_len(
            (head_dim // 32, 34), f"{family} Q8_0 head bytes", max_bytes=max_bytes
        )


def _blob_limit_override_hint(required_bytes: int) -> str:
    if required_bytes > HARD_MAX_MONGREL_KV_BLOB_BYTES:
        return f"exceeds hard maximum {HARD_MAX_MONGREL_KV_BLOB_BYTES} bytes"
    return (
        f"set MONGRELKV_MAX_BLOB_BYTES to at least {required_bytes} "
        f"or pass max_blob_bytes={required_bytes} to override"
    )


def _decoded_limit_override_hint(required_bytes: int) -> str:
    if required_bytes > HARD_MAX_MONGREL_KV_DECODED_BYTES:
        return f"exceeds hard maximum {HARD_MAX_MONGREL_KV_DECODED_BYTES} bytes"
    return (
        f"set MONGRELKV_MAX_DECODED_BYTES to at least {required_bytes} "
        f"or pass max_decoded_bytes={required_bytes} to override"
    )


def _validate_byte_limit(limit: int, hard_max: int, label: str) -> int:
    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit <= 0
        or limit > hard_max
    ):
        raise MongrelKVCodecError(
            f"{label} must be an int in [1, {hard_max}], got {limit!r}"
        )
    return limit


def _checked_byte_len(
    factors: Sequence[int],
    what: str,
    *,
    max_bytes: int = MAX_HYBRID_PAGE_BYTES,
) -> int:
    total = 1
    for factor in factors:
        if factor < 0:
            raise MongrelKVCodecError(f"{what} contains negative dimension {factor}")
        total *= int(factor)
        if total > max_bytes:
            raise MongrelKVCodecError(
                f"{what} byte size {total} exceeds {max_bytes} ceiling"
            )
    return total


# ---------------------------------------------------------------------------
# Security helpers: checksums, CRC32, fingerprints, strict JSON, dirfd IO
# ---------------------------------------------------------------------------


def compute_sha256_hex(data: bytes | bytearray | memoryview) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_system_prompt_sha256(system_prompt: str | None) -> str:
    return hashlib.sha256((system_prompt or "").encode("utf-8")).hexdigest()


def compute_crc32(data: bytes | bytearray | memoryview) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def format_crc32_hex(crc: int) -> str:
    return f"{crc & 0xFFFFFFFF:08x}"


def parse_crc32(value: int | str) -> int:
    if isinstance(value, bool):
        raise MongrelKVSecurityError("CRC32 must be an int or hex string, not bool")
    if isinstance(value, int):
        if value < 0 or value > 0xFFFFFFFF:
            raise MongrelKVSecurityError(f"CRC32 out of uint32 range: {value}")
        return value
    if isinstance(value, str):
        raw = value.strip()
        if not _CRC32_HEX_RE.match(raw):
            raise MongrelKVSecurityError(f"Malformed CRC32 hex value: {value!r}")
        return int(raw, 16) & 0xFFFFFFFF
    raise MongrelKVSecurityError(f"Unsupported CRC32 type: {type(value).__name__}")


def verify_crc32(
    data: bytes | bytearray | memoryview, expected_crc32: int | str
) -> None:
    expected = parse_crc32(expected_crc32)
    actual = compute_crc32(data)
    if not hmac.compare_digest(format_crc32_hex(actual), format_crc32_hex(expected)):
        raise MongrelKVSecurityError(
            f"MongrelKV CRC32 mismatch: got 0x{actual:08x}, expected 0x{expected:08x}"
        )


def verify_sha256_hex(data: bytes, expected_hex: str, *, label: str = "page") -> None:
    if not isinstance(expected_hex, str) or not _SHA256_HEX_RE.match(
        expected_hex.strip()
    ):
        raise MongrelKVSecurityError(
            f"Invalid {label} SHA-256 hex digest: {expected_hex!r}"
        )
    actual = compute_sha256_hex(data)
    if not hmac.compare_digest(actual, expected_hex.strip().lower()):
        raise MongrelKVSecurityError(f"MongrelKV {label} SHA-256 mismatch")


def compute_combined_page_checksum(raw_bytes: bytes, latent_blob: bytes | None) -> str:
    """Match Mindfall Rust ``compute_combined_checksum`` byte-for-byte."""
    h = hashlib.sha256()
    h.update(raw_bytes)
    if latent_blob is not None:
        h.update(b"\x01")
        h.update(latent_blob)
    else:
        h.update(b"\x00")
    return h.hexdigest()


def normalize_fingerprint_32(value: bytes | bytearray | str, label: str) -> bytes:
    """Normalize a 32-byte raw SHA-256 or 64-char hex fingerprint."""
    if isinstance(value, (bytes, bytearray)):
        if len(value) != HYBRID_FINGERPRINT_BYTES:
            raise MongrelKVSecurityError(
                f"{label} raw fingerprint must be {HYBRID_FINGERPRINT_BYTES} bytes, "
                f"got {len(value)}"
            )
        return bytes(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not _SHA256_HEX_RE.match(stripped):
            raise MongrelKVSecurityError(
                f"{label} fingerprint must be 64 hex chars, got {value!r}"
            )
        return bytes.fromhex(stripped)
    raise MongrelKVSecurityError(
        f"{label} fingerprint has unsupported type {type(value).__name__}"
    )


def _normalize_hex_digest(value: bytes | bytearray | str, label: str) -> str:
    return normalize_fingerprint_32(value, label).hex()


def validate_safe_identifier(value: str, *, max_len: int, label: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > max_len
        or value in (".", "..")
        or ".." in value
        or not _SAFE_ID_RE.match(value)
    ):
        raise MongrelKVSecurityError(f"Invalid {label}: {value!r}")
    return value


def compute_prefix_cache_isolation_salt(
    tenant_id: str,
    page_sha256s: Sequence[str],
    *,
    system_prompt_sha256: str | None = None,
    base_fingerprint: str | None = None,
    pos_offset: int = 0,
) -> str:
    """Compute the normative ``spec/SECURITY.md §5`` prefix-cache isolation salt."""
    if not isinstance(tenant_id, str) or "\x00" in tenant_id:
        raise MongrelKVSecurityError(
            "cache salt tenant_id must be a string without NUL bytes"
        )
    if (
        isinstance(pos_offset, bool)
        or not isinstance(pos_offset, int)
        or pos_offset < 0
        or pos_offset > 0xFFFFFFFF
    ):
        raise MongrelKVCodecError(
            f"cache salt pos_offset must be uint32 (0..=4294967295), got {pos_offset!r}"
        )
    norm_sys = ""
    if system_prompt_sha256 is not None:
        if not isinstance(system_prompt_sha256, str) or "\x00" in system_prompt_sha256:
            raise MongrelKVSecurityError(
                "cache salt system_prompt_sha256 must be a string without NUL bytes"
            )
        norm_sys = system_prompt_sha256.strip().lower()
    norm_bfp = ""
    if base_fingerprint is not None:
        if not isinstance(base_fingerprint, str) or "\x00" in base_fingerprint:
            raise MongrelKVSecurityError(
                "cache salt base_fingerprint must be a string without NUL bytes"
            )
        norm_bfp = base_fingerprint.strip().lower()
    h = hashlib.sha256()
    h.update(b"mongrelkv:salt_v1:")
    h.update(tenant_id.encode("utf-8"))
    h.update(b"\x00")
    h.update(struct.pack("<I", pos_offset))
    h.update(b"\x00")
    h.update(norm_sys.encode("utf-8"))
    h.update(b"\x00")
    h.update(norm_bfp.encode("utf-8"))
    for sha in page_sha256s:
        if not isinstance(sha, str) or "\x00" in sha:
            raise MongrelKVSecurityError(
                "cache salt page_sha256 must be a string without NUL bytes"
            )
        h.update(b"\x00")
        h.update(sha.strip().lower().encode("utf-8"))
    return f"{MONGRELKV_SALT_PREFIX}{h.hexdigest()}"


def escape_standard_cache_salt(salt: str | None) -> str | None:
    """Escape any standard request ``cache_salt`` attempting to spoof ``mongrelkv:``."""
    if salt is None:
        return None
    if salt.startswith(MONGRELKV_SALT_PREFIX):
        return f"{STANDARD_SALT_ESCAPE_PREFIX}{salt}"
    return salt


def _strict_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise MongrelKVSecurityError(f"Duplicate JSON object key {k!r}")
        out[k] = v
    return out


def parse_strict_json_object(
    raw: bytes | bytearray | memoryview, label: str = "JSON"
) -> dict[str, Any]:
    """Parse UTF-8 JSON object <= 4 MiB rejecting duplicate keys and NaN/Infinity."""
    if len(raw) > MAX_MANIFEST_BYTES:
        raise MongrelKVSecurityError(
            f"{label} size {len(raw)} exceeds MAX_MANIFEST_BYTES={MAX_MANIFEST_BYTES}"
        )
    try:
        raw_bytes = bytes(raw) if isinstance(raw, memoryview) else raw
        obj = json.loads(
            raw_bytes.decode("utf-8"),
            object_pairs_hook=_strict_object_pairs_hook,
            parse_constant=lambda c: (_ for _ in ()).throw(
                MongrelKVSecurityError(f"Non-standard JSON constant {c!r} in {label}")
            ),
        )
    except MongrelKVError:
        raise
    except Exception as exc:
        raise MongrelKVSecurityError(f"Malformed {label}: {exc}") from exc
    if not isinstance(obj, dict):
        raise MongrelKVSecurityError(f"{label} must be a JSON object")
    return obj


def _require_posix_confinement_flags() -> tuple[int, int, int]:
    o_nofollow = getattr(os, "O_NOFOLLOW", None)
    o_directory = getattr(os, "O_DIRECTORY", None)
    if o_nofollow is None or o_directory is None:
        raise MongrelKVSecurityError(
            "Descriptor-pinned O_NOFOLLOW/O_DIRECTORY confinement is unsupported "
            "on this platform"
        )
    o_cloexec = getattr(os, "O_CLOEXEC", 0)
    o_nonblock = getattr(os, "O_NONBLOCK", 0)
    return (
        os.O_RDONLY | o_directory | o_cloexec,
        os.O_RDONLY | o_nofollow | o_directory | o_cloexec,
        os.O_RDONLY | o_nofollow | o_nonblock | o_cloexec,
    )


def _validate_confined_rel_parts(raw_rel: str) -> tuple[str, ...]:
    if not isinstance(raw_rel, str) or not raw_rel or not raw_rel.strip():
        raise MongrelKVSecurityError("MongrelKV path must be a non-empty string")
    if (
        "\x00" in raw_rel
        or "\\" in raw_rel
        or raw_rel.startswith("~")
        or raw_rel.startswith("/")
        or raw_rel.endswith("/")
    ):
        raise MongrelKVSecurityError(
            f"MongrelKV path must be a safe relative path without '..': {raw_rel!r}"
        )
    parts = raw_rel.split("/")
    if not parts or any(seg in ("..", ".", "") for seg in parts):
        raise MongrelKVSecurityError(
            f"MongrelKV path traversal or empty segment rejected: {raw_rel!r}"
        )
    return tuple(parts)


def _extract_root_and_rel_parts(
    raw_path: str | Path,
    allowed_dirs: Sequence[str | Path],
) -> list[tuple[str, tuple[str, ...]]]:
    """Map an untrusted path to ``[(canonical_root, rel_parts), ...]``.

    Rejects NUL, backslashes, leading ``~``, trailing ``/``, empty segments,
    and ``.`` / ``..`` components. Absolute paths are accepted only when they
    lexically sit under a canonical allowed root (then traversed component-by-
    component via ``openat(O_NOFOLLOW)`` so symlinks never escape).
    """
    if not allowed_dirs:
        raise MongrelKVSecurityError(
            "MongrelKV file path loading is disabled: configure allowed_page_dirs "
            "in kv_connector_extra_config to allow loading pages from disk"
        )
    raw_str = str(raw_path)
    if (
        not raw_str
        or "\x00" in raw_str
        or "\\" in raw_str
        or raw_str.startswith("~")
        or raw_str.endswith("/")
    ):
        raise MongrelKVSecurityError(f"Invalid MongrelKV path: {raw_str!r}")
    if "//" in raw_str:
        raise MongrelKVSecurityError(
            f"Empty path segment rejected in MongrelKV path: {raw_str!r}"
        )
    if any(part in ("..", ".") for part in Path(raw_str).parts):
        raise MongrelKVSecurityError(f"MongrelKV path traversal rejected: {raw_str!r}")

    canonical_roots = [os.path.realpath(str(d)) for d in allowed_dirs if str(d)]
    if not canonical_roots:
        raise MongrelKVSecurityError("MongrelKV allowed_page_dirs has no valid roots")

    if os.path.isabs(raw_str):
        matches: list[tuple[str, tuple[str, ...]]] = []
        # Match against both lexical root and canonical root so symlinked
        # tmp roots (e.g. /var -> /private/var) map cleanly without realpathing
        # the untrusted tail!
        for raw_root, canon_root in zip(
            [str(d) for d in allowed_dirs if str(d)],
            canonical_roots,
            strict=True,
        ):
            for prefix in dict.fromkeys((canon_root.rstrip("/"), raw_root.rstrip("/"))):
                if raw_str.startswith(prefix + "/"):
                    rel = raw_str[len(prefix) + 1 :]
                    parts = _validate_confined_rel_parts(rel)
                    matches.append((canon_root, parts))
                    break
        if not matches:
            raise MongrelKVSecurityError(
                f"MongrelKV page path {raw_str!r} is outside allowed directories"
            )
        return matches

    rel_parts = _validate_confined_rel_parts(raw_str)
    return [(root, rel_parts) for root in canonical_roots]


FileStatIdentity = tuple[int, int, int, int, int]
"""POSIX regular-file stat identity:
``(st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns)``."""


def _stat_identity_from_stat(st: os.stat_result) -> FileStatIdentity:
    return (
        int(st.st_dev),
        int(st.st_ino),
        int(st.st_size),
        int(st.st_mtime_ns),
        int(st.st_ctime_ns),
    )


def _read_fd_bounded_regular_with_stat(
    fd: int,
    max_bytes: int,
    label: str,
    *,
    scratch_buf: bytearray | None = None,
) -> tuple[bytes | bytearray | memoryview, FileStatIdentity | None]:
    """Read a regular file descriptor into a single pre-allocated buffer via
    ``FileIO.readinto`` (zero chunk-list / ``b"".join`` amplification) with
    pre/post ``os.fstat(fd)`` verification.

    Enforces ``S_ISREG``, ``st_size <= max_bytes``, exact short-read
    truncation detection, and a 1-byte post-EOF growth probe fail-closed
    against concurrent file-size TOCTOU modifications. Returns
    ``(data, stable_stat_id)`` where ``stable_stat_id`` is ``None`` if the file
    changed mid-read (preventing torn reads from poisoning metadata caches).
    """
    try:
        st_pre = os.fstat(fd)
        if not stat.S_ISREG(st_pre.st_mode):
            raise MongrelKVSecurityError(
                f"MongrelKV page path {label} is not a regular file"
            )
        size = int(st_pre.st_size)
        if size < 0 or size > max_bytes:
            raise MongrelKVCodecError(
                f"MongrelKV file {label} ({size} B) exceeds {max_bytes} B limit"
            )
        id_pre = _stat_identity_from_stat(st_pre)
        data: bytes | bytearray | memoryview
        with io.FileIO(fd, mode="rb", closefd=False) as fh:
            if size == 0:
                extra = fh.read(1)
                if extra:
                    if max_bytes == 0 or os.fstat(fd).st_size > max_bytes:
                        raise MongrelKVCodecError(
                            f"MongrelKV file {label} exceeds {max_bytes} B limit"
                        )
                    raise MongrelKVSecurityError(
                        f"MongrelKV file {label} grew during read "
                        "(> 0 bytes; concurrent modification)"
                    )
                data = b""
            else:
                reuse_scratch = scratch_buf is not None and len(scratch_buf) >= size
                buf = scratch_buf if reuse_scratch else bytearray(size)
                assert buf is not None
                with memoryview(buf) as mv:
                    pos = 0
                    while pos < size:
                        n = fh.readinto(mv[pos:size])
                        if n is None:
                            raise MongrelKVSecurityError(
                                f"MongrelKV file {label} returned non-blocking EAGAIN"
                            )
                        if n == 0:
                            raise MongrelKVSecurityError(
                                f"MongrelKV file {label} truncated during read "
                                f"({pos} < {size} bytes; concurrent modification)"
                            )
                        pos += n
                    extra = fh.read(1)
                    if extra:
                        if (
                            size + len(extra) > max_bytes
                            or os.fstat(fd).st_size > max_bytes
                        ):
                            raise MongrelKVCodecError(
                                f"MongrelKV file {label} exceeds {max_bytes} B limit"
                            )
                        raise MongrelKVSecurityError(
                            f"MongrelKV file {label} grew during read "
                            f"(> {size} bytes; concurrent modification)"
                        )
                data = memoryview(buf)[:size].toreadonly() if reuse_scratch else buf
        st_post = os.fstat(fd)
        stable_id: FileStatIdentity | None = None
        if stat.S_ISREG(st_post.st_mode):
            id_post = _stat_identity_from_stat(st_post)
            if id_pre == id_post and len(data) == id_post[2]:
                stable_id = id_post
        return data, stable_id
    finally:
        os.close(fd)


def _read_fd_bounded_regular(
    fd: int,
    max_bytes: int,
    label: str,
    *,
    scratch_buf: bytearray | None = None,
) -> bytes | bytearray | memoryview:
    data, _ = _read_fd_bounded_regular_with_stat(
        fd, max_bytes, label, scratch_buf=scratch_buf
    )
    return data


def _open_confined_parent_dirfd(
    allowed_root: str,
    rel_parts: tuple[str, ...],
    raw_label: str,
) -> tuple[int, str, Path]:
    root_dir_flags, step_dir_flags, _ = _require_posix_confinement_flags()
    try:
        dir_fd = os.open(allowed_root, root_dir_flags)
    except OSError as exc:
        raise MongrelKVSecurityError(
            f"Allowed MongrelKV directory cannot be opened: {allowed_root}"
        ) from exc
    try:
        st_root = os.fstat(dir_fd)
        if not stat.S_ISDIR(st_root.st_mode):
            raise MongrelKVSecurityError(
                f"Allowed MongrelKV root is not a directory: {allowed_root}"
            )
        for comp in rel_parts[:-1]:
            try:
                next_fd = os.open(comp, step_dir_flags, dir_fd=dir_fd)
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.EACCES):
                    raise MongrelKVSecurityError(
                        f"Refusing symlink or non-directory component in path: "
                        f"{raw_label!r}"
                    ) from exc
                raise FileNotFoundError(raw_label) from exc
            os.close(dir_fd)
            dir_fd = next_fd
        display_path = Path(allowed_root) / Path(*rel_parts)
        out_fd = dir_fd
        dir_fd = -1
        return out_fd, rel_parts[-1], display_path
    finally:
        if dir_fd >= 0:
            os.close(dir_fd)


def _stat_confined_leaf(
    parent_fd: int,
    leaf_name: str,
    max_bytes: int,
    label: str,
    *,
    optional: bool = False,
) -> FileStatIdentity | None:
    try:
        st = os.stat(leaf_name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        if optional:
            return None
        raise
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise MongrelKVSecurityError(
                f"Refusing to open symlinked file: {label}"
            ) from exc
        if exc.errno in (errno.ENXIO, errno.EISDIR, errno.EACCES):
            raise MongrelKVSecurityError(
                f"Path is not a readable regular file: {label}"
            ) from exc
        raise MongrelKVSecurityError(f"Failed to stat {label}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise MongrelKVSecurityError(f"Refusing to open symlinked file: {label}")
    if not stat.S_ISREG(st.st_mode):
        raise MongrelKVSecurityError(
            f"MongrelKV page path {label} is not a regular file"
        )
    if st.st_size < 0 or st.st_size > max_bytes:
        raise MongrelKVCodecError(
            f"MongrelKV file {label} ({st.st_size} B) exceeds {max_bytes} B limit"
        )
    return _stat_identity_from_stat(st)


def _read_confined_leaf_with_stat(
    parent_fd: int,
    leaf_name: str,
    max_bytes: int,
    label: str,
    *,
    optional: bool = False,
    scratch_buf: bytearray | None = None,
) -> tuple[bytes | bytearray | memoryview, FileStatIdentity | None] | None:
    _, _, leaf_flags = _require_posix_confinement_flags()
    try:
        fd = os.open(leaf_name, leaf_flags, dir_fd=parent_fd)
    except FileNotFoundError:
        if optional:
            return None
        raise
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise MongrelKVSecurityError(
                f"Refusing to open symlinked file: {label}"
            ) from exc
        if exc.errno in (errno.ENXIO, errno.EISDIR, errno.EACCES):
            raise MongrelKVSecurityError(
                f"Path is not a readable regular file: {label}"
            ) from exc
        raise MongrelKVSecurityError(f"Failed to open {label}: {exc}") from exc
    return _read_fd_bounded_regular_with_stat(
        fd, max_bytes, label, scratch_buf=scratch_buf
    )


def _read_confined_leaf(
    parent_fd: int,
    leaf_name: str,
    max_bytes: int,
    label: str,
    *,
    optional: bool = False,
    scratch_buf: bytearray | None = None,
) -> bytes | bytearray | memoryview | None:
    res = _read_confined_leaf_with_stat(
        parent_fd,
        leaf_name,
        max_bytes,
        label,
        optional=optional,
        scratch_buf=scratch_buf,
    )
    return None if res is None else res[0]


def stat_confined_page_path(
    raw_path: str | Path,
    allowed_dirs: Sequence[str | Path],
    *,
    max_page_bytes: int = MAX_MONGREL_KV_BLOB_BYTES,
) -> tuple[FileStatIdentity, Path]:
    """Confine and ``fstatat(..., AT_SYMLINK_NOFOLLOW)`` a regular page file
    strictly inside ``allowed_dirs`` without reading its contents."""
    max_page_bytes = _validate_byte_limit(
        max_page_bytes, HARD_MAX_MONGREL_KV_BLOB_BYTES, "max_page_bytes"
    )
    candidates = _extract_root_and_rel_parts(raw_path, allowed_dirs)
    last_sec_err: MongrelKVSecurityError | None = None
    for root, parts in candidates:
        parent_fd = -1
        try:
            parent_fd, leaf, display_path = _open_confined_parent_dirfd(
                root, parts, str(raw_path)
            )
            try:
                file_id = _stat_confined_leaf(
                    parent_fd, leaf, max_page_bytes, str(raw_path), optional=False
                )
            except FileNotFoundError:
                continue
            assert file_id is not None
            return file_id, display_path
        except FileNotFoundError:
            continue
        except MongrelKVSecurityError as exc:
            last_sec_err = exc
            if "symlink" in str(exc).lower() or "regular file" in str(exc).lower():
                raise
            continue
        finally:
            if parent_fd >= 0:
                os.close(parent_fd)
    if last_sec_err is not None:
        raise last_sec_err
    raise MongrelKVSecurityError(
        f"MongrelKV page path {str(raw_path)!r} is outside allowed dirs or missing"
    )


def stat_confined_optional_sidecar_path(
    raw_path: str | Path,
    allowed_dirs: Sequence[str | Path],
    *,
    max_page_bytes: int = MAX_MONGREL_KV_BLOB_BYTES,
) -> tuple[FileStatIdentity, Path] | None:
    """Confine and ``fstatat(..., AT_SYMLINK_NOFOLLOW)`` an optional sidecar
    file inside ``allowed_dirs``. Returns ``None`` ONLY when absent; fails
    closed on path escape, symlinks, non-regular files, or oversize."""
    max_page_bytes = _validate_byte_limit(
        max_page_bytes, HARD_MAX_MONGREL_KV_BLOB_BYTES, "max_page_bytes"
    )
    candidates = _extract_root_and_rel_parts(raw_path, allowed_dirs)
    last_sec_err: MongrelKVSecurityError | None = None
    for root, parts in candidates:
        parent_fd = -1
        try:
            parent_fd, leaf, display_path = _open_confined_parent_dirfd(
                root, parts, str(raw_path)
            )
            file_id = _stat_confined_leaf(
                parent_fd, leaf, max_page_bytes, str(raw_path), optional=True
            )
            if file_id is None:
                continue
            return file_id, display_path
        except FileNotFoundError:
            continue
        except MongrelKVSecurityError as exc:
            last_sec_err = exc
            if "symlink" in str(exc).lower() or "regular file" in str(exc).lower():
                raise
            continue
        finally:
            if parent_fd >= 0:
                os.close(parent_fd)
    if last_sec_err is not None:
        raise last_sec_err
    return None


def _stat_confined_single_file(
    raw_path: str | Path,
    allowed_dirs: Sequence[str | Path],
    max_bytes: int,
) -> tuple[FileStatIdentity, Path]:
    candidates = _extract_root_and_rel_parts(raw_path, allowed_dirs)
    last_sec_err: MongrelKVSecurityError | None = None
    for root, parts in candidates:
        parent_fd = -1
        try:
            parent_fd, leaf, display_path = _open_confined_parent_dirfd(
                root, parts, str(raw_path)
            )
            file_id = _stat_confined_leaf(
                parent_fd, leaf, max_bytes, str(raw_path), optional=False
            )
            assert file_id is not None
            return file_id, display_path
        except FileNotFoundError:
            continue
        except MongrelKVSecurityError as exc:
            last_sec_err = exc
            if "symlink" in str(exc).lower() or "regular file" in str(exc).lower():
                raise
            continue
        finally:
            if parent_fd >= 0:
                os.close(parent_fd)
    if last_sec_err is not None:
        raise last_sec_err
    raise MongrelKVSecurityError(
        f"MongrelKV file path {str(raw_path)!r} is outside allowed dirs or missing"
    )


def stat_confined_page_bundle(
    raw_path: str | Path,
    allowed_dirs: Sequence[str | Path],
    *,
    explicit_manifest_path: str | Path | None = None,
    explicit_raw_path: str | Path | None = None,
    max_page_bytes: int = MAX_MONGREL_KV_BLOB_BYTES,
) -> tuple[
    FileStatIdentity,
    Path,
    str | None,
    FileStatIdentity | None,
    str | None,
    FileStatIdentity | None,
]:
    """Confine and ``fstatat(..., AT_SYMLINK_NOFOLLOW)`` a page blob plus
    optional sibling ``.manifest.json`` and ``.raw`` from one pinned parent
    ``dirfd`` without reading any file contents."""
    max_page_bytes = _validate_byte_limit(
        max_page_bytes, HARD_MAX_MONGREL_KV_BLOB_BYTES, "max_page_bytes"
    )
    candidates = _extract_root_and_rel_parts(raw_path, allowed_dirs)
    last_sec_err: MongrelKVSecurityError | None = None

    for root, parts in candidates:
        parent_fd = -1
        try:
            parent_fd, leaf, display_path = _open_confined_parent_dirfd(
                root, parts, str(raw_path)
            )
            try:
                page_id = _stat_confined_leaf(
                    parent_fd, leaf, max_page_bytes, str(raw_path), optional=False
                )
            except FileNotFoundError:
                continue
            assert page_id is not None

            manifest_path_str: str | None = None
            manifest_id: FileStatIdentity | None = None
            raw_path_str: str | None = None
            raw_id: FileStatIdentity | None = None
            stem = Path(leaf).stem

            if explicit_manifest_path is None:
                for m_leaf in (f"{stem}.manifest.json", f"{leaf}.manifest.json"):
                    m_id = _stat_confined_leaf(
                        parent_fd,
                        m_leaf,
                        MAX_MANIFEST_BYTES,
                        m_leaf,
                        optional=True,
                    )
                    if m_id is not None:
                        manifest_path_str = str(display_path.parent / m_leaf)
                        manifest_id = m_id
                        break

            if explicit_raw_path is None:
                for r_leaf in (f"{stem}.raw", f"{leaf}.raw"):
                    r_id = _stat_confined_leaf(
                        parent_fd,
                        r_leaf,
                        max_page_bytes,
                        r_leaf,
                        optional=True,
                    )
                    if r_id is not None:
                        raw_path_str = str(display_path.parent / r_leaf)
                        raw_id = r_id
                        break
        except FileNotFoundError:
            continue
        except MongrelKVSecurityError as exc:
            last_sec_err = exc
            if "symlink" in str(exc).lower() or "regular file" in str(exc).lower():
                raise
            continue
        finally:
            if parent_fd >= 0:
                os.close(parent_fd)

        if explicit_manifest_path is not None:
            m_id, m_disp = _stat_confined_single_file(
                explicit_manifest_path, allowed_dirs, MAX_MANIFEST_BYTES
            )
            manifest_path_str = str(m_disp)
            manifest_id = m_id

        if explicit_raw_path is not None:
            r_id, r_disp = _stat_confined_single_file(
                explicit_raw_path, allowed_dirs, max_page_bytes
            )
            raw_path_str = str(r_disp)
            raw_id = r_id

        return (
            page_id,
            display_path,
            manifest_path_str,
            manifest_id,
            raw_path_str,
            raw_id,
        )

    if last_sec_err is not None:
        raise last_sec_err
    raise MongrelKVSecurityError(
        f"MongrelKV page path {str(raw_path)!r} is outside allowed dirs or missing"
    )


def resolve_confined_page_path(
    raw_path: str | Path,
    allowed_dirs: Sequence[str | Path],
) -> Path:
    """Resolve and verify ``raw_path`` strictly inside ``allowed_dirs`` via
    descriptor-pinned ``openat(..., O_NOFOLLOW)`` + ``fstat(S_ISREG)``."""
    candidates = _extract_root_and_rel_parts(raw_path, allowed_dirs)
    _, _, leaf_flags = _require_posix_confinement_flags()
    last_sec_err: MongrelKVSecurityError | None = None
    for root, parts in candidates:
        parent_fd = -1
        fd = -1
        try:
            parent_fd, leaf, display_path = _open_confined_parent_dirfd(
                root, parts, str(raw_path)
            )
            try:
                fd = os.open(leaf, leaf_flags, dir_fd=parent_fd)
            except FileNotFoundError:
                continue
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise MongrelKVSecurityError(
                        f"Refusing symlink in MongrelKV page path: {raw_path!r}"
                    ) from exc
                raise MongrelKVSecurityError(
                    f"MongrelKV page path is not a readable regular file: {raw_path!r}"
                ) from exc
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise MongrelKVSecurityError(
                    f"MongrelKV page path {raw_path!r} is not a regular file"
                )
            return display_path
        except FileNotFoundError:
            continue
        except MongrelKVSecurityError as exc:
            last_sec_err = exc
            if "symlink" in str(exc).lower() or "regular file" in str(exc).lower():
                raise
        finally:
            if fd >= 0:
                os.close(fd)
            if parent_fd >= 0:
                os.close(parent_fd)
    if last_sec_err is not None:
        raise last_sec_err
    raise MongrelKVSecurityError(
        f"MongrelKV page path {str(raw_path)!r} is outside allowed dirs or missing"
    )


def read_confined_page_blob(
    raw_path: str | Path,
    allowed_dirs: Sequence[str | Path],
    *,
    max_page_bytes: int = MAX_MONGREL_KV_BLOB_BYTES,
    scratch_buf: bytearray | None = None,
    stat_out: list[FileStatIdentity | None] | None = None,
) -> tuple[bytes | bytearray | memoryview, Path]:
    """Read ONLY the page blob via descriptor-pinned ``O_NOFOLLOW`` inside
    ``allowed_dirs`` (used on worker TOCTOU re-verification when the scheduler
    has already authenticated sidecars under an identical policy)."""
    max_page_bytes = _validate_byte_limit(
        max_page_bytes, HARD_MAX_MONGREL_KV_BLOB_BYTES, "max_page_bytes"
    )
    candidates = _extract_root_and_rel_parts(raw_path, allowed_dirs)
    last_sec_err: MongrelKVSecurityError | None = None
    for root, parts in candidates:
        parent_fd = -1
        try:
            parent_fd, leaf, display_path = _open_confined_parent_dirfd(
                root, parts, str(raw_path)
            )
            try:
                res = _read_confined_leaf_with_stat(
                    parent_fd,
                    leaf,
                    max_page_bytes,
                    str(raw_path),
                    optional=False,
                    scratch_buf=scratch_buf,
                )
            except FileNotFoundError:
                continue
            assert res is not None
            page_bytes, page_stat = res
            if stat_out is not None:
                stat_out.append(page_stat)
            return page_bytes, display_path
        except FileNotFoundError:
            continue
        except MongrelKVSecurityError as exc:
            last_sec_err = exc
            msg = str(exc).lower()
            if (
                "symlink" in msg
                or "regular file" in msg
                or "concurrent modification" in msg
                or "eagain" in msg
            ):
                raise
            continue
        finally:
            if parent_fd >= 0:
                os.close(parent_fd)
    if last_sec_err is not None:
        raise last_sec_err
    raise MongrelKVSecurityError(
        f"MongrelKV page path {str(raw_path)!r} is outside allowed dirs or missing"
    )


def read_confined_optional_sidecar_blob(
    raw_path: str | Path,
    allowed_dirs: Sequence[str | Path],
    *,
    max_page_bytes: int = MAX_MONGREL_KV_BLOB_BYTES,
    scratch_buf: bytearray | None = None,
    stat_out: list[FileStatIdentity | None] | None = None,
) -> tuple[bytes | bytearray | memoryview, Path] | None:
    """Read an optional sidecar file via descriptor-pinned ``O_NOFOLLOW`` inside
    ``allowed_dirs``. Returns ``None`` ONLY when the sidecar does not exist;
    fails closed on path escape, symlinks, non-regular files, or oversize."""
    max_page_bytes = _validate_byte_limit(
        max_page_bytes, HARD_MAX_MONGREL_KV_BLOB_BYTES, "max_page_bytes"
    )
    candidates = _extract_root_and_rel_parts(raw_path, allowed_dirs)
    last_sec_err: MongrelKVSecurityError | None = None
    for root, parts in candidates:
        parent_fd = -1
        try:
            parent_fd, leaf, display_path = _open_confined_parent_dirfd(
                root, parts, str(raw_path)
            )
            res = _read_confined_leaf_with_stat(
                parent_fd,
                leaf,
                max_page_bytes,
                str(raw_path),
                optional=True,
                scratch_buf=scratch_buf,
            )
            if res is None:
                continue
            data, data_stat = res
            if stat_out is not None:
                stat_out.append(data_stat)
            return data, display_path
        except FileNotFoundError:
            continue
        except MongrelKVSecurityError as exc:
            last_sec_err = exc
            msg = str(exc).lower()
            if (
                "symlink" in msg
                or "regular file" in msg
                or "concurrent modification" in msg
                or "eagain" in msg
            ):
                raise
            continue
        finally:
            if parent_fd >= 0:
                os.close(parent_fd)
    if last_sec_err is not None:
        raise last_sec_err
    return None


def read_confined_page_bundle(
    raw_path: str | Path,
    allowed_dirs: Sequence[str | Path],
    *,
    explicit_manifest_path: str | Path | None = None,
    explicit_raw_path: str | Path | None = None,
    max_page_bytes: int = MAX_MONGREL_KV_BLOB_BYTES,
    scratch_buf: bytearray | None = None,
    stat_out: list[FileStatIdentity | None] | None = None,
) -> tuple[
    bytes | bytearray | memoryview,
    Path,
    dict[str, Any] | None,
    str | None,
    bytes | bytearray | None,
    str | None,
]:
    """Read a page blob plus optional sibling ``.manifest.json`` and ``.raw``
    from a single pinned parent ``dirfd`` (TOCTOU-free ``O_NOFOLLOW``).

    When ``stat_out`` is supplied, appends ``[page_stat, manifest_stat, raw_stat]``
    where each entry is a pre/post-``fstat``-verified ``FileStatIdentity`` (or
    ``None`` when the file is absent or modified mid-read).
    """
    max_page_bytes = _validate_byte_limit(
        max_page_bytes, HARD_MAX_MONGREL_KV_BLOB_BYTES, "max_page_bytes"
    )
    candidates = _extract_root_and_rel_parts(raw_path, allowed_dirs)
    last_sec_err: MongrelKVSecurityError | None = None

    for root, parts in candidates:
        parent_fd = -1
        try:
            parent_fd, leaf, display_path = _open_confined_parent_dirfd(
                root, parts, str(raw_path)
            )
            try:
                page_res = _read_confined_leaf_with_stat(
                    parent_fd,
                    leaf,
                    max_page_bytes,
                    str(raw_path),
                    optional=False,
                    scratch_buf=scratch_buf,
                )
            except FileNotFoundError:
                continue
            assert page_res is not None
            page_bytes, page_stat = page_res

            manifest_obj: dict[str, Any] | None = None
            manifest_path_str: str | None = None
            manifest_stat: FileStatIdentity | None = None
            raw_sidecar: bytes | bytearray | None = None
            raw_path_str: str | None = None
            raw_stat: FileStatIdentity | None = None
            stem = Path(leaf).stem

            if explicit_manifest_path is None:
                for m_leaf in (f"{stem}.manifest.json", f"{leaf}.manifest.json"):
                    m_res = _read_confined_leaf_with_stat(
                        parent_fd,
                        m_leaf,
                        MAX_MANIFEST_BYTES,
                        m_leaf,
                        optional=True,
                    )
                    if m_res is not None:
                        m_raw, manifest_stat = m_res
                        manifest_obj = parse_strict_json_object(m_raw, m_leaf)
                        manifest_path_str = str(display_path.parent / m_leaf)
                        break

            if explicit_raw_path is None:
                for r_leaf in (f"{stem}.raw", f"{leaf}.raw"):
                    r_res = _read_confined_leaf_with_stat(
                        parent_fd,
                        r_leaf,
                        max_page_bytes,
                        r_leaf,
                        optional=True,
                    )
                    if r_res is not None:
                        r_bytes, raw_stat = r_res
                        assert not isinstance(r_bytes, memoryview)
                        raw_sidecar = r_bytes
                        raw_path_str = str(display_path.parent / r_leaf)
                        break
        except FileNotFoundError:
            continue
        except MongrelKVSecurityError as exc:
            last_sec_err = exc
            msg = str(exc).lower()
            if (
                "symlink" in msg
                or "regular file" in msg
                or "concurrent modification" in msg
                or "eagain" in msg
            ):
                raise
            continue
        finally:
            if parent_fd >= 0:
                os.close(parent_fd)

        if explicit_manifest_path is not None:
            m_stat_box: list[FileStatIdentity | None] = []
            m_bytes, m_disp = _read_confined_single_file(
                explicit_manifest_path,
                allowed_dirs,
                MAX_MANIFEST_BYTES,
                stat_out=m_stat_box,
            )
            manifest_obj = parse_strict_json_object(m_bytes, str(m_disp))
            manifest_path_str = str(m_disp)
            manifest_stat = m_stat_box[0] if m_stat_box else None

        if explicit_raw_path is not None:
            r_stat_box: list[FileStatIdentity | None] = []
            r_bytes, r_disp = _read_confined_single_file(
                explicit_raw_path,
                allowed_dirs,
                max_page_bytes,
                stat_out=r_stat_box,
            )
            assert not isinstance(r_bytes, memoryview)
            raw_sidecar = r_bytes
            raw_path_str = str(r_disp)
            raw_stat = r_stat_box[0] if r_stat_box else None

        if stat_out is not None:
            stat_out.extend((page_stat, manifest_stat, raw_stat))

        return (
            page_bytes,
            display_path,
            manifest_obj,
            manifest_path_str,
            raw_sidecar,
            raw_path_str,
        )

    if last_sec_err is not None:
        raise last_sec_err
    raise MongrelKVSecurityError(
        f"MongrelKV page path {str(raw_path)!r} is outside allowed dirs or missing"
    )


def _read_confined_single_file(
    raw_path: str | Path,
    allowed_dirs: Sequence[str | Path],
    max_bytes: int,
    *,
    stat_out: list[FileStatIdentity | None] | None = None,
) -> tuple[bytes | bytearray | memoryview, Path]:
    candidates = _extract_root_and_rel_parts(raw_path, allowed_dirs)
    for root, parts in candidates:
        parent_fd = -1
        try:
            parent_fd, leaf, display_path = _open_confined_parent_dirfd(
                root, parts, str(raw_path)
            )
            res = _read_confined_leaf_with_stat(
                parent_fd, leaf, max_bytes, str(raw_path), optional=False
            )
            assert res is not None
            data, data_stat = res
            if stat_out is not None:
                stat_out.append(data_stat)
            return data, display_path
        except FileNotFoundError:
            continue
        finally:
            if parent_fd >= 0:
                os.close(parent_fd)
    raise MongrelKVSecurityError(
        f"MongrelKV file path {str(raw_path)!r} is outside allowed dirs or missing"
    )


def read_bounded_regular_file(
    path: Path,
    *,
    max_bytes: int = MAX_MONGREL_KV_BLOB_BYTES,
    allowed_dirs: Sequence[str | Path] | None = None,
) -> bytes | bytearray:
    """Read a regular file up to ``max_bytes`` with ``O_NOFOLLOW | O_NONBLOCK`` +
    ``fstat(S_ISREG)`` checks (via pinned ``dirfd`` when ``allowed_dirs`` is set)."""
    if allowed_dirs is not None:
        data, _ = _read_confined_single_file(path, allowed_dirs, max_bytes)
        assert not isinstance(data, memoryview)
        return data
    _, _, leaf_flags = _require_posix_confinement_flags()
    try:
        fd = os.open(os.fspath(path), leaf_flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise MongrelKVSecurityError(
                f"Refusing to open symlinked file {path}"
            ) from exc
        if exc.errno in (errno.ENXIO, errno.EISDIR, errno.EACCES):
            raise MongrelKVSecurityError(
                f"MongrelKV page path {path} is not a readable regular file"
            ) from exc
        raise MongrelKVSecurityError(
            f"Failed to open MongrelKV page file {path}: {exc}"
        ) from exc
    out = _read_fd_bounded_regular(fd, max_bytes, str(path))
    assert not isinstance(out, memoryview)
    return out


def read_hmac_key_file(path: str | Path) -> bytes:
    """Read a manifest HMAC key from a local file with strict ``0600`` mode checks."""
    _, _, leaf_flags = _require_posix_confinement_flags()
    try:
        fd = os.open(os.fspath(path), leaf_flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise MongrelKVSecurityError(
                f"Refusing symlinked HMAC key file: {path}"
            ) from exc
        raise MongrelKVSecurityError(
            f"Failed to open HMAC key file {path}: {exc}"
        ) from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise MongrelKVSecurityError(f"HMAC key path {path} is not a regular file")
        if (st.st_mode & 0o077) != 0:
            raise MongrelKVSecurityError(
                f"HMAC key file {path} permissions 0o{stat.S_IMODE(st.st_mode):04o} "
                "are too permissive (require 0600 or stricter)"
            )
        if st.st_size == 0 or st.st_size > 4096:
            raise MongrelKVSecurityError(
                f"HMAC key file {path} size {st.st_size} outside [1, 4096]"
            )
        raw = os.read(fd, 4097)
    finally:
        os.close(fd)
    key = raw.strip()
    if not key or len(raw) > 4096:
        raise MongrelKVSecurityError(f"HMAC key file {path} is empty or oversized")
    return key


def _validate_base_fingerprint_obj(
    obj: Any,
    source: str,
    *,
    require_schema: bool = True,
) -> dict[str, Any]:
    if not isinstance(obj, Mapping):
        raise MongrelKVSecurityError(f"{source} must be a JSON object")
    extra = sorted(set(obj.keys()) - _BASE_FINGERPRINT_ALLOWED_KEYS)
    if extra:
        raise MongrelKVSecurityError(f"{source} contains unknown field(s): {extra}")
    schema = obj.get("schema")
    if schema is None:
        if require_schema:
            raise MongrelKVSecurityError(f"{source} missing required schema field")
    elif schema not in SUPPORTED_BASE_FINGERPRINT_SCHEMAS:
        raise MongrelKVSecurityError(
            f"Unsupported or missing base fingerprint schema in {source}: {schema!r}"
        )
    if (
        "is_oscar_rv_folded" in obj
        and obj["is_oscar_rv_folded"] is not None
        and not isinstance(obj["is_oscar_rv_folded"], bool)
    ):
        raise MongrelKVSecurityError(
            f"Malformed {source}.is_oscar_rv_folded "
            f"(expected bool, got {type(obj['is_oscar_rv_folded']).__name__})"
        )
    for hf in ("vo_basis_sha256", "rotation_sha256"):
        if obj.get(hf) is not None:
            _normalize_hex_digest(obj[hf], f"{source}.{hf}")
    for sf in ("base_model_name_or_path", "rotation_kind"):
        if obj.get(sf) is not None and not isinstance(obj[sf], str):
            raise MongrelKVSecurityError(f"{source}.{sf} must be a string")
    if obj.get("rotation_layers") is not None:
        rl = obj["rotation_layers"]
        if not isinstance(rl, list) or any(
            isinstance(x, bool) or not isinstance(x, int) or x < 0 or x > 0xFFFFFFFF
            for x in rl
        ):
            raise MongrelKVSecurityError(
                f"{source}.rotation_layers must be a list of uint32"
            )
    return dict(obj)


def read_base_fingerprint_file(dir_or_file: str | Path) -> dict[str, Any]:
    """Load and strictly validate a Mindfall ``mindfall_base_fingerprint.json`` file."""
    p = Path(dir_or_file)
    if p.is_dir():
        p = p / BASE_FINGERPRINT_FILENAME
    raw = read_bounded_regular_file(p, max_bytes=MAX_MANIFEST_BYTES)
    obj = parse_strict_json_object(raw, str(p))
    return _validate_base_fingerprint_obj(obj, str(p), require_schema=True)


# ---------------------------------------------------------------------------
# Closed 25-field MemoryPageManifest validation & canonical HMAC-SHA256
# ---------------------------------------------------------------------------


def _check_int_range(val: Any, lo: int, hi: int, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < lo or val > hi:
        raise MongrelKVSecurityError(
            f"Manifest field {label} must be integer in [{lo}, {hi}], got {val!r}"
        )
    return val


def _check_i64(val: Any, label: str) -> int:
    return _check_int_range(val, -(1 << 63), (1 << 63) - 1, label)


def _check_u64(val: Any, label: str) -> int:
    return _check_int_range(val, 0, (1 << 64) - 1, label)


def _check_u32(val: Any, label: str) -> int:
    return _check_int_range(val, 0, 0xFFFFFFFF, label)


def _check_u16(val: Any, label: str) -> int:
    return _check_int_range(val, 0, 0xFFFF, label)


def validate_closed_manifest_schema(manifest: Mapping[str, Any]) -> None:
    """Strictly validate the closed 25-field ``MemoryPageManifest`` schema."""
    if not isinstance(manifest, Mapping):
        raise MongrelKVSecurityError("Manifest must be a JSON object")
    extra = sorted(set(manifest.keys()) - _MANIFEST_ALL_ALLOWED_KEYS)
    if extra:
        raise MongrelKVSecurityError(
            f"Manifest contains unknown / unsigned top-level field(s): {extra}"
        )
    missing = [name for name, _ in _MANIFEST_REQUIRED_FIELDS if name not in manifest]
    if missing:
        raise MongrelKVSecurityError(f"Manifest missing required field(s): {missing}")

    _check_i64(manifest["memory_id"], "memory_id")
    _check_i64(manifest["revision_id"], "revision_id")
    if manifest["parent_id"] is not None:
        _check_i64(manifest["parent_id"], "parent_id")
    _check_i64(manifest["lineage_id"], "lineage_id")

    ps = manifest["principal_scope"]
    if not isinstance(ps, (list, tuple)) or len(ps) != 2:
        raise MongrelKVSecurityError(
            f"Manifest field principal_scope must be [i64, i64], got {ps!r}"
        )
    _check_i64(ps[0], "principal_scope[0]")
    _check_i64(ps[1], "principal_scope[1]")

    _check_u64(manifest["policy_generation"], "policy_generation")
    _check_u64(manifest["transaction_generation"], "transaction_generation")
    _check_i64(manifest["valid_from_ts"], "valid_from_ts")
    _check_i64(manifest["valid_to_ts"], "valid_to_ts")

    for sfield in (
        "content_hash",
        "tokenizer_fingerprint",
        "embedder_fingerprint",
        "representation_kind",
        "model_fingerprint",
        "dtype",
        "quantization",
        "position_contract",
        "payload_reference",
        "checksum",
    ):
        if not isinstance(manifest[sfield], str):
            raise MongrelKVSecurityError(
                f"Manifest field {sfield} must be a string, got {manifest[sfield]!r}"
            )
    if manifest["adapter_fingerprint"] is not None and not isinstance(
        manifest["adapter_fingerprint"], str
    ):
        raise MongrelKVSecurityError(
            "Manifest field adapter_fingerprint must be string or null"
        )

    for pair_list_field in ("source_byte_ranges", "byte_token_map"):
        pl = manifest[pair_list_field]
        if not isinstance(pl, list):
            raise MongrelKVSecurityError(
                f"Manifest field {pair_list_field} must be a list of [u64, u64] pairs"
            )
        for idx, item in enumerate(pl):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise MongrelKVSecurityError(
                    f"Manifest field {pair_list_field}[{idx}] must be a 2-element pair"
                )
            _check_u64(item[0], f"{pair_list_field}[{idx}][0]")
            _check_u64(item[1], f"{pair_list_field}[{idx}][1]")

    tids = manifest["token_ids"]
    if not isinstance(tids, list):
        raise MongrelKVSecurityError("Manifest field token_ids must be a list of u32")
    for idx, tok in enumerate(tids):
        _check_u32(tok, f"token_ids[{idx}]")

    lset = manifest["layer_set"]
    if not isinstance(lset, list):
        raise MongrelKVSecurityError("Manifest field layer_set must be a list of u16")
    for idx, lid in enumerate(lset):
        _check_u16(lid, f"layer_set[{idx}]")

    shp = manifest["shape"]
    if not isinstance(shp, list):
        raise MongrelKVSecurityError("Manifest field shape must be a list of u64")
    for idx, dim in enumerate(shp):
        _check_u64(dim, f"shape[{idx}]")

    for u32_opt in ("manifest_schema", "n_pos", "tmax", "captured_token_origin"):
        if u32_opt in manifest and manifest[u32_opt] is not None:
            _check_u32(manifest[u32_opt], u32_opt)

    for str_opt in (
        "manifest_hmac_hex",
        "prefix_token_sha256",
        "separator",
        "family",
        "question_sha256",
        "system_prompt_sha256",
        "rank0_chunk_id",
    ):
        if (
            str_opt in manifest
            and manifest[str_opt] is not None
            and not isinstance(manifest[str_opt], str)
        ):
            raise MongrelKVSecurityError(
                f"Manifest field {str_opt} must be string or null"
            )

    for bool_opt in ("enable_thinking", "chunk_layout_unknown"):
        if (
            bool_opt in manifest
            and manifest[bool_opt] is not None
            and not isinstance(manifest[bool_opt], bool)
        ):
            raise MongrelKVSecurityError(
                f"Manifest field {bool_opt} must be boolean or null"
            )

    if (
        "constituent_memory_ids" in manifest
        and manifest["constituent_memory_ids"] is not None
    ):
        cmids = manifest["constituent_memory_ids"]
        if not isinstance(cmids, list):
            raise MongrelKVSecurityError(
                "Manifest field constituent_memory_ids must be a list of i64"
            )
        for idx, cid in enumerate(cmids):
            _check_i64(cid, f"constituent_memory_ids[{idx}]")

    if "ordered_revisions" in manifest and manifest["ordered_revisions"] is not None:
        orevs = manifest["ordered_revisions"]
        if not isinstance(orevs, list):
            raise MongrelKVSecurityError(
                "Manifest field ordered_revisions must be a list"
            )
        for idx, item in enumerate(orevs):
            if not isinstance(item, Mapping):
                raise MongrelKVSecurityError(
                    f"ordered_revisions[{idx}] must be a JSON object"
                )
            extra_r = sorted(set(item.keys()) - _ORDERED_REVISION_ALLOWED_KEYS)
            if extra_r:
                raise MongrelKVSecurityError(
                    f"ordered_revisions[{idx}] has unknown key(s): {extra_r}"
                )
            missing_r = [k for k in _ORDERED_REVISION_KEYS if k not in item]
            if missing_r:
                raise MongrelKVSecurityError(
                    f"ordered_revisions[{idx}] missing required key(s): {missing_r}"
                )
            for rf in (
                "memory_id",
                "revision_id",
                "lineage_id",
                "valid_from_ts",
                "valid_to_ts",
                "repo_id",
            ):
                _check_i64(item[rf], f"ordered_revisions[{idx}].{rf}")
            if not isinstance(item["content_hash"], str):
                raise MongrelKVSecurityError(
                    f"ordered_revisions[{idx}].content_hash must be a string"
                )

    if "chunk_spans" in manifest and manifest["chunk_spans"] is not None:
        cspans = manifest["chunk_spans"]
        if not isinstance(cspans, list):
            raise MongrelKVSecurityError("Manifest field chunk_spans must be a list")
        for idx, item in enumerate(cspans):
            if not isinstance(item, Mapping):
                raise MongrelKVSecurityError(
                    f"chunk_spans[{idx}] must be a JSON object"
                )
            extra_s = sorted(set(item.keys()) - _CHUNK_SPAN_ALLOWED_KEYS)
            if extra_s:
                raise MongrelKVSecurityError(
                    f"chunk_spans[{idx}] has unknown key(s): {extra_s}"
                )
            missing_s = [k for k in _CHUNK_SPAN_KEYS if k not in item]
            if missing_s:
                raise MongrelKVSecurityError(
                    f"chunk_spans[{idx}] missing required key(s): {missing_s}"
                )
            if not isinstance(item["id"], str):
                raise MongrelKVSecurityError(f"chunk_spans[{idx}].id must be a string")
            _check_u32(item["start"], f"chunk_spans[{idx}].start")
            _check_u32(item["end"], f"chunk_spans[{idx}].end")

    if "base_fingerprint" in manifest and manifest["base_fingerprint"] is not None:
        _validate_base_fingerprint_obj(
            manifest["base_fingerprint"],
            "manifest.base_fingerprint",
            require_schema=False,
        )


def canonical_manifest_signing_bytes(manifest: Mapping[str, Any]) -> bytes:
    """Serialize ``MemoryPageManifest`` matching Mindfall Rust ``serde_json::to_vec``
    byte-for-byte with ``manifest_hmac_hex`` omitted."""
    validate_closed_manifest_schema(manifest)
    ordered: dict[str, Any] = {}
    for name, default in _MANIFEST_REQUIRED_FIELDS:
        val = manifest.get(name, default)
        if name == "principal_scope" and isinstance(val, tuple):
            val = list(val)
        ordered[name] = val
    for name, mode in _MANIFEST_OPTIONAL_FIELDS:
        val = manifest.get(name)
        if mode == "opt":
            if val is not None:
                ordered[name] = val
        elif mode == "bool_true":
            if val is True:
                ordered[name] = True
            elif val not in (None, False):
                raise MongrelKVSecurityError(
                    f"Manifest field {name} must be boolean, got {val!r}"
                )
        elif mode == "nonempty_list":
            if val:
                ordered[name] = list(val)
        elif mode == "ordered_revisions":
            if val:
                ordered[name] = [
                    {k: item[k] for k in _ORDERED_REVISION_KEYS} for item in val
                ]
        elif mode == "chunk_spans":
            if val:
                ordered[name] = [{k: item[k] for k in _CHUNK_SPAN_KEYS} for item in val]
        elif mode == "base_fingerprint" and val is not None:
            bfp: dict[str, Any] = {}
            for k in _BASE_FINGERPRINT_KEYS:
                if k in val and val[k] is not None:
                    bfp[k] = val[k]
            ordered[name] = bfp
    return json.dumps(ordered, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )


def sign_manifest_hmac(manifest: Mapping[str, Any], key: bytes | str) -> str:
    """Compute canonical lowercase 64-hex HMAC-SHA256 matching Mindfall Rust."""
    key_bytes = key.encode("utf-8") if isinstance(key, str) else bytes(key)
    if not key_bytes:
        raise MongrelKVSecurityError("Manifest HMAC key must not be empty")
    msg = canonical_manifest_signing_bytes(manifest)
    return hmac.new(key_bytes, msg, hashlib.sha256).hexdigest()


def verify_manifest_hmac(manifest: Mapping[str, Any], key: bytes | str) -> str:
    """Verify ``manifest_hmac_hex`` in constant time over canonical signing bytes."""
    key_bytes = key.encode("utf-8") if isinstance(key, str) else bytes(key)
    if not key_bytes:
        raise MongrelKVSecurityError("Manifest HMAC key must not be empty")
    if not isinstance(manifest, Mapping):
        raise MongrelKVSecurityError("Manifest must be a JSON object")
    tag = manifest.get("manifest_hmac_hex")
    if not isinstance(tag, str) or not tag.strip():
        raise MongrelKVSecurityError(
            "Manifest missing required manifest_hmac_hex signature"
        )
    tag_norm = _normalize_hex_digest(tag, "manifest.manifest_hmac_hex")
    expected = sign_manifest_hmac(manifest, key_bytes)
    if not hmac.compare_digest(tag_norm, expected):
        raise MongrelKVSecurityError("Manifest HMAC-SHA256 verification failed")
    return expected


# ---------------------------------------------------------------------------
# IEEE-754 BF16 / FP16 helpers & MKKV dequantization / quantization
# ---------------------------------------------------------------------------


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 RNE FP32 -> BF16 uint16; rejects non-finite or overflow."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    if not np.all(np.isfinite(f32)):
        raise MongrelKVCodecError("BF16 encode input contains non-finite FP32 value")
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32 + rounding_bias) >> np.uint32(16)).astype("<u2")
    if np.any((bf16 & np.uint16(0x7F80)) == np.uint16(0x7F80)):
        raise MongrelKVCodecError("BF16 encode overflowed finite FP32 value to Inf/NaN")
    return bf16


def _build_int4_byte_lut_f32() -> np.ndarray:
    """256x2 FP32 lookup table mapping packed int4 byte -> (lo_s4, hi_s4)."""
    b = np.arange(256, dtype=np.int16)
    lo = b & 0x0F
    lo = np.where(lo >= 8, lo - 16, lo)
    hi = (b >> 4) & 0x0F
    hi = np.where(hi >= 8, hi - 16, hi)
    return np.stack((lo, hi), axis=1).astype(np.float32)


_INT4_BYTE_LUT_F32: np.ndarray = _build_int4_byte_lut_f32()
_INT4_BYTE_LUT_F32.setflags(write=False)


def _bf16_bytes_to_f32(
    data: bytes | bytearray | memoryview, shape: tuple[int, ...], what: str
) -> np.ndarray:
    u16 = np.frombuffer(data, dtype="<u2")
    if np.any((u16 & np.uint16(0x7F80)) == np.uint16(0x7F80)):
        raise MongrelKVCodecError(f"{what} contains non-finite BF16 value")
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(shape)


def _f16_scale_bytes_to_f32(
    scales_f16: bytes | bytearray | memoryview,
    *,
    what: str,
    reject_negative: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    s_u16 = np.frombuffer(scales_f16, dtype="<u2")
    if reject_negative and np.any((s_u16 & np.uint16(0x8000)) != 0):
        raise MongrelKVCodecError(f"{what} contains negative FP16 scale")
    if np.any((s_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
        raise MongrelKVCodecError(f"{what} contains non-finite FP16 scale")
    scales_f32 = s_u16.view("<f2").astype(np.float32)
    if not np.all(np.isfinite(scales_f32)):
        raise MongrelKVCodecError(f"{what} decoded non-finite FP16 scale")
    return s_u16, scales_f32


def expected_mkkv_layer_lengths(
    quant: KvQuantKind,
    n_tokens: int,
    n_kv_heads: int,
    head_dim: int,
) -> tuple[int, int]:
    """Return exact ``(data_bytes, scales_bytes)`` matching ``spec/MKKV-v2.md``."""
    if n_tokens <= 0:
        raise MongrelKVCodecError(f"MKKV n_tokens must be >= 1, got {n_tokens}")
    if n_kv_heads <= 0:
        raise MongrelKVCodecError(f"MKKV n_kv_heads must be >= 1, got {n_kv_heads}")
    if head_dim <= 0 or head_dim > MAX_MONGREL_KV_HEAD_DIM:
        raise MongrelKVCodecError(f"MKKV invalid head_dim={head_dim}")
    n_el = n_tokens * n_kv_heads * head_dim
    if quant is KvQuantKind.BF16:
        return n_el * 2, 0
    if head_dim % 32 != 0:
        raise MongrelKVCodecError(
            f"MKKV {quant.value} head_dim ({head_dim}) must be a multiple of 32"
        )
    scales_len = (n_el // 32) * 2
    if quant is KvQuantKind.INT8_G32:
        return n_el, scales_len
    if quant is KvQuantKind.INT4_G32:
        if n_el % 2 != 0:
            raise MongrelKVCodecError("MKKV int4_g32 element count must be even")
        return n_el // 2, scales_len
    raise MongrelKVCodecError(f"Unsupported MKKV quant: {quant}")


def quantize_mkkv_tensor(arr: np.ndarray, quant: KvQuantKind) -> tuple[bytes, bytes]:
    """Quantize a ``[n_tokens, n_kv_heads, head_dim]`` FP32 array matching
    ``spec/MKKV-v2.md §5`` bit-for-bit (including FP16 subnormal clamp ``0x0001``)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(f32)):
        raise MongrelKVCodecError("MKKV encode input contains non-finite value")
    if quant is KvQuantKind.BF16:
        return _f32_to_bf16_u16(f32).tobytes(), b""

    flat = f32.reshape(-1)
    if flat.size % 32 != 0:
        raise MongrelKVCodecError(
            f"MKKV {quant.value} element count {flat.size} not divisible by 32"
        )
    groups = flat.reshape(-1, 32)
    amax = np.max(np.abs(groups), axis=1)
    qmax = np.float32(127.0 if quant is KvQuantKind.INT8_G32 else 7.0)
    raw_scales = np.where(amax > 0.0, amax / qmax, np.float32(1.0)).astype(np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        scales_f16 = raw_scales.astype("<f2")
    s_u16 = scales_f16.view("<u2").copy()
    if np.any((s_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
        raise MongrelKVCodecError(f"MKKV {quant.value} scale overflowed FP16")
    # Subnormal clamp: tiny positive amax underflowing FP16 -> 0x0001 (2^-24).
    underflow = (amax > 0.0) & ((s_u16 & np.uint16(0x7FFF)) == 0)
    s_u16 = np.where(underflow, np.uint16(0x0001), s_u16).astype("<u2")
    scales_f16 = s_u16.view("<f2")
    eff_scales = scales_f16.astype(np.float32)
    eff_scales = np.where(eff_scales > 0.0, eff_scales, np.float32(1.0))
    scaled = np.rint(groups / eff_scales[:, None])
    if quant is KvQuantKind.INT8_G32:
        q_i8 = np.clip(scaled, -127.0, 127.0).astype(np.int8)
        return q_i8.tobytes(), scales_f16.tobytes()
    if quant is KvQuantKind.INT4_G32:
        q_i8 = np.clip(scaled, -8.0, 7.0).astype(np.int8).reshape(-1)
        even = q_i8[0::2].astype(np.uint8) & np.uint8(0x0F)
        odd = q_i8[1::2].astype(np.uint8) & np.uint8(0x0F)
        packed = (even | (odd << np.uint8(4))).astype(np.uint8)
        return packed.tobytes(), scales_f16.tobytes()
    raise MongrelKVCodecError(f"Unsupported MKKV quant: {quant}")


def _validate_canonical_mkkv_int8_g32(
    data: bytes | bytearray | memoryview,
    scales_f16: bytes | bytearray | memoryview,
    what: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate canonical ``int8_g32`` invariants (``spec/MKKV-v2.md §5.2``)."""
    s_u16, scales = _f16_scale_bytes_to_f32(
        scales_f16, what=f"{what} int8_g32", reject_negative=True
    )
    q_i8 = np.frombuffer(data, dtype=np.int8).reshape(-1, 32)
    if np.any(q_i8 == np.int8(-128)):
        raise MongrelKVCodecError(
            f"{what} int8_g32 contains non-canonical quantized value -128"
        )
    if np.any((s_u16 == 0)[:, None] & (q_i8 != 0)):
        raise MongrelKVCodecError(
            f"{what} int8_g32 has zero scale with non-zero quantized element"
        )
    return q_i8, scales


def dequantize_mkkv_tensor(
    data: bytes | bytearray | memoryview,
    scales_f16: bytes | bytearray | memoryview,
    quant: KvQuantKind,
    shape: tuple[int, int, int],
    *,
    layer_id: int = 0,
) -> np.ndarray:
    """Dequantize an MKKV K/V tensor to FP32 ``(n_tokens, n_kv_heads, head_dim)``."""
    n_tokens, n_kv_heads, head_dim = shape
    exp_data, exp_scales = expected_mkkv_layer_lengths(
        quant, n_tokens, n_kv_heads, head_dim
    )
    if len(data) != exp_data or len(scales_f16) != exp_scales:
        raise MongrelKVCodecError(
            f"MKKV layer {layer_id} ({quant.value}) buffer length mismatch: "
            f"data={len(data)} (exp {exp_data}), "
            f"scales={len(scales_f16)} (exp {exp_scales})"
        )
    what = f"MKKV layer {layer_id}"
    if quant is KvQuantKind.BF16:
        return _bf16_bytes_to_f32(data, shape, what)

    if quant is KvQuantKind.INT8_G32:
        q_i8, scales = _validate_canonical_mkkv_int8_g32(data, scales_f16, what)
        out = (q_i8.astype(np.float32) * scales[:, None]).reshape(shape)
    elif quant is KvQuantKind.INT4_G32:
        _, scales = _f16_scale_bytes_to_f32(scales_f16, what=what)
        packed = np.frombuffer(data, dtype=np.uint8)
        q = _INT4_BYTE_LUT_F32[packed].reshape(-1, 32)
        out = (q * scales[:, None]).reshape(shape)
    else:
        raise MongrelKVCodecError(f"Unsupported MKKV quant: {quant}")

    if not np.all(np.isfinite(out)):
        raise MongrelKVCodecError(f"{what} dequantized to non-finite FP32 values")
    return out


# ---------------------------------------------------------------------------
# MKKV v1 / v2 structured types & parser / encoder
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MkkvLayerBlob:
    layer_id: int
    head_dim: int
    is_global: bool
    quant: KvQuantKind
    k_data: bytes | memoryview
    v_data: bytes | memoryview
    k_scales_f16: bytes | memoryview
    v_scales_f16: bytes | memoryview


@dataclass(frozen=True, slots=True)
class MkkvPage:
    version: int
    is_mixed_v2: bool
    scope: str
    scope_id: int
    page_quant: KvQuantKind
    group_size: int
    n_kv_heads: int
    n_tokens: int
    layers: tuple[MkkvLayerBlob, ...]

    @property
    def layer_ids(self) -> tuple[int, ...]:
        return tuple(layer.layer_id for layer in self.layers)

    @property
    def has_local_layers(self) -> bool:
        return any(not layer.is_global for layer in self.layers)

    @property
    def effective_quant_str(self) -> str:
        return "mixed_v2" if self.is_mixed_v2 else self.page_quant.value

    @property
    def decoded_f32_bytes(self) -> int:
        return sum(
            self.n_tokens * self.n_kv_heads * layer.head_dim * 2 * 4
            for layer in self.layers
        )

    def dequantize_layer(self, layer: MkkvLayerBlob) -> tuple[np.ndarray, np.ndarray]:
        shape = (self.n_tokens, self.n_kv_heads, layer.head_dim)
        k = dequantize_mkkv_tensor(
            layer.k_data,
            layer.k_scales_f16,
            layer.quant,
            shape,
            layer_id=layer.layer_id,
        )
        v = dequantize_mkkv_tensor(
            layer.v_data,
            layer.v_scales_f16,
            layer.quant,
            shape,
            layer_id=layer.layer_id,
        )
        return k, v

    def validate_numeric(self) -> None:
        """Scan all BF16 payloads, FP16 scales, and canonical INT8_G32 invariants."""
        for layer in self.layers:
            what = f"MKKV layer {layer.layer_id}"
            if layer.quant is KvQuantKind.BF16:
                k_u16 = np.frombuffer(layer.k_data, dtype="<u2")
                v_u16 = np.frombuffer(layer.v_data, dtype="<u2")
                if np.any((k_u16 & np.uint16(0x7F80)) == np.uint16(0x7F80)) or np.any(
                    (v_u16 & np.uint16(0x7F80)) == np.uint16(0x7F80)
                ):
                    raise MongrelKVCodecError(f"{what} contains non-finite BF16 value")
            elif layer.quant is KvQuantKind.INT8_G32:
                _validate_canonical_mkkv_int8_g32(
                    layer.k_data, layer.k_scales_f16, f"{what} K"
                )
                _validate_canonical_mkkv_int8_g32(
                    layer.v_data, layer.v_scales_f16, f"{what} V"
                )
            else:
                _f16_scale_bytes_to_f32(layer.k_scales_f16, what=f"{what} K")
                _f16_scale_bytes_to_f32(layer.v_scales_f16, what=f"{what} V")


def decode_mkkv(
    blob: bytes | bytearray | memoryview,
    *,
    strict_bolt_geometry: bool = False,
    validate_numeric: bool = True,
    max_blob_bytes: int = MAX_MONGREL_KV_BLOB_BYTES,
    max_decoded_bytes: int = MAX_MONGREL_KV_DECODED_BYTES,
) -> MkkvPage:
    """Strictly parse and validate a canonical ``MKKV`` v1 or v2 binary page."""
    max_blob_bytes = _validate_byte_limit(
        max_blob_bytes, HARD_MAX_MONGREL_KV_BLOB_BYTES, "max_blob_bytes"
    )
    max_decoded_bytes = _validate_byte_limit(
        max_decoded_bytes, HARD_MAX_MONGREL_KV_DECODED_BYTES, "max_decoded_bytes"
    )
    raw = memoryview(blob).cast("B")
    total_len = len(raw)
    if total_len > max_blob_bytes:
        raise MongrelKVCodecError(
            f"MKKV blob length {total_len} exceeds {max_blob_bytes} B limit "
            f"({_blob_limit_override_hint(total_len)})"
        )
    if total_len < MONGREL_KV_HEADER_BYTES:
        raise MongrelKVCodecError(
            f"MKKV blob truncated: {total_len} < {MONGREL_KV_HEADER_BYTES}-byte header"
        )

    (
        magic,
        version,
        scope_id,
        quant_byte,
        group_size,
        n_kv_heads,
        n_tokens,
        n_layers,
        flags,
    ) = struct.unpack_from(MONGREL_KV_HEADER_FMT, raw, 0)

    if magic != MONGREL_KV_MAGIC:
        raise MongrelKVCodecError(
            f"MKKV magic mismatch: got {magic!r}, expected {MONGREL_KV_MAGIC!r}"
        )
    if flags != 0:
        raise MongrelKVCodecError(f"Unsupported non-zero MKKV flags 0x{flags:04x}")
    if scope_id not in WIRE_ID_TO_SCOPE:
        raise MongrelKVCodecError(f"Unknown MKKV scope_id {scope_id}")
    scope = WIRE_ID_TO_SCOPE[scope_id]
    is_generic_global = scope_id == SCOPE_ID_GENERIC_GLOBAL
    if is_generic_global:
        if strict_bolt_geometry:
            raise MongrelKVCodecError(
                "MKKV scope_id=8 ('generic_global') is rejected under "
                "strict_bolt_geometry=True"
            )
        if n_layers < 1 or n_layers > MAX_MONGREL_KV_LAYERS:
            raise MongrelKVCodecError(
                f"MKKV generic_global n_layers ({n_layers}) must be in "
                f"1..={MAX_MONGREL_KV_LAYERS}"
            )
        expected_layers: tuple[int, ...] | None = None
    else:
        expected_layers = SCOPE_LAYERS_MAP[scope]
        if n_layers != len(expected_layers) or n_layers > MAX_MONGREL_KV_LAYERS:
            raise MongrelKVCodecError(
                f"MKKV header n_layers ({n_layers}) != expected "
                f"{len(expected_layers)} for scope {scope}"
            )
    if n_tokens == 0:
        raise MongrelKVCodecError("MKKV n_tokens must be >= 1")
    if n_kv_heads == 0:
        raise MongrelKVCodecError("MKKV n_kv_heads must be >= 1")
    if strict_bolt_geometry and n_kv_heads != BOLT_KV_HEADS:
        raise MongrelKVCodecError(
            f"MKKV n_kv_heads ({n_kv_heads}) != Bolt E4B ({BOLT_KV_HEADS})"
        )

    if version == MONGREL_KV_VERSION_V1:
        is_mixed_v2 = False
        page_quant = KvQuantKind.from_v1_u8(quant_byte)
        if group_size != page_quant.group_size:
            raise MongrelKVCodecError(
                f"MKKV v1 group_size ({group_size}) != expected "
                f"{page_quant.group_size} for {page_quant.value}"
            )
    elif version == MONGREL_KV_VERSION_V2:
        is_mixed_v2 = True
        if quant_byte != MONGREL_KV_QUANT_MIXED_V2:
            raise MongrelKVCodecError(
                f"MKKV v2 header quant_id (0x{quant_byte:02x}) must be 0xFF"
            )
        if group_size != 0:
            raise MongrelKVCodecError(
                f"MKKV v2 header group_size ({group_size}) must be 0"
            )
        page_quant = KvQuantKind.BF16
    else:
        raise MongrelKVCodecError(
            f"Unsupported MKKV version {version} (expected 1 or 2)"
        )

    # Pass 1: validate ALL descriptors, lengths, trailing-byte boundary, and
    # aggregate decoded FP32 budget BEFORE slicing/allocating layer payloads.
    pos = MONGREL_KV_HEADER_BYTES
    specs: list[
        tuple[int, int, bool, KvQuantKind, int, int, int, int, int, int, int, int]
    ] = []
    decoded_f32_bytes = 0
    prev_layer_id: int | None = None

    for idx in range(n_layers):
        exp_lid = None if expected_layers is None else expected_layers[idx]
        exp_global = True if is_generic_global else (exp_lid in GLOBAL_LAYERS)
        if not is_mixed_v2:
            if pos + MONGREL_KV_V1_DESC_BYTES > total_len:
                raise MongrelKVCodecError(
                    f"MKKV v1 truncated layer descriptor at index {idx}"
                )
            (
                layer_id,
                head_dim,
                is_global_byte,
                reserved,
                k_len,
                v_len,
                ks_len,
                vs_len,
            ) = struct.unpack_from(MONGREL_KV_V1_DESC_FMT, raw, pos)
            pos += MONGREL_KV_V1_DESC_BYTES
            if is_global_byte not in (0, 1):
                raise MongrelKVCodecError(
                    f"MKKV v1 invalid is_global byte {is_global_byte}"
                )
            if reserved != 0:
                raise MongrelKVCodecError(
                    f"MKKV v1 non-zero reserved byte 0x{reserved:02x}"
                )
            if bool(is_global_byte) != exp_global:
                raise MongrelKVCodecError(
                    f"MKKV v1 layer {layer_id} is_global={bool(is_global_byte)} "
                    f"!= expected {exp_global}"
                )
            layer_quant = page_quant
        else:
            if pos + MONGREL_KV_V2_DESC_BYTES > total_len:
                raise MongrelKVCodecError(
                    f"MKKV v2 truncated layer descriptor at index {idx}"
                )
            (
                layer_id,
                head_dim,
                layer_quant_id,
                layer_group_size,
                reserved0,
                reserved1,
                k_len,
                v_len,
                ks_len,
                vs_len,
            ) = struct.unpack_from(MONGREL_KV_V2_DESC_FMT, raw, pos)
            pos += MONGREL_KV_V2_DESC_BYTES
            layer_quant = KvQuantKind.from_v2_u8(layer_quant_id)
            if layer_group_size != layer_quant.group_size:
                raise MongrelKVCodecError(
                    f"MKKV v2 layer {layer_id} layer_group_size ({layer_group_size}) "
                    f"!= expected {layer_quant.group_size} for {layer_quant.value}"
                )
            if reserved0 != 0 or reserved1 != 0:
                raise MongrelKVCodecError(
                    f"MKKV v2 layer {layer_id} non-zero reserved bytes "
                    f"(0x{reserved0:02x}, 0x{reserved1:02x})"
                )

        if is_generic_global:
            if prev_layer_id is not None and layer_id <= prev_layer_id:
                raise MongrelKVCodecError(
                    f"MKKV generic_global layer[{idx}] id ({layer_id}) must be "
                    f"strictly greater than previous layer id ({prev_layer_id})"
                )
            prev_layer_id = layer_id
        else:
            assert exp_lid is not None
            if layer_id != exp_lid:
                raise MongrelKVCodecError(
                    f"MKKV layer[{idx}] id ({layer_id}) != expected {exp_lid} "
                    f"for scope {scope}"
                )
            if strict_bolt_geometry:
                exp_hd = BOLT_GLOBAL_HEAD_DIM if exp_global else BOLT_LOCAL_HEAD_DIM
                if head_dim != exp_hd:
                    raise MongrelKVCodecError(
                        f"MKKV layer {layer_id} head_dim ({head_dim}) != "
                        f"expected {exp_hd}"
                    )

        exp_data_len, exp_scales_len = expected_mkkv_layer_lengths(
            layer_quant, n_tokens, n_kv_heads, head_dim
        )
        if k_len != exp_data_len or v_len != exp_data_len:
            raise MongrelKVCodecError(
                f"MKKV layer {layer_id} k/v data lengths ({k_len}/{v_len}) "
                f"!= expected {exp_data_len}"
            )
        if ks_len != exp_scales_len or vs_len != exp_scales_len:
            raise MongrelKVCodecError(
                f"MKKV layer {layer_id} k/v scale lengths ({ks_len}/{vs_len}) "
                f"!= expected {exp_scales_len}"
            )

        decoded_f32_bytes += n_tokens * n_kv_heads * head_dim * 2 * 4

        payload_len = k_len + v_len + ks_len + vs_len
        if pos + payload_len > total_len:
            raise MongrelKVCodecError(
                f"MKKV layer {layer_id} payload truncated at offset {pos}"
            )
        k_off = pos
        v_off = k_off + k_len
        ks_off = v_off + v_len
        vs_off = ks_off + ks_len
        pos = vs_off + vs_len
        specs.append(
            (
                layer_id,
                head_dim,
                exp_global,
                layer_quant,
                k_off,
                k_len,
                v_off,
                v_len,
                ks_off,
                ks_len,
                vs_off,
                vs_len,
            )
        )

    if pos != total_len:
        raise MongrelKVCodecError(
            f"MKKV trailing bytes after payload: {total_len - pos} unexpected byte(s)"
        )
    if decoded_f32_bytes > max_decoded_bytes:
        raise MongrelKVCodecError(
            f"MKKV decoded FP32 size {decoded_f32_bytes} exceeds "
            f"{max_decoded_bytes} B limit "
            f"({_decoded_limit_override_hint(decoded_f32_bytes)})"
        )

    # Pass 2: zero-copy memoryview slices over verified layer buffers.
    raw_mv = raw
    layers = tuple(
        MkkvLayerBlob(
            layer_id=lid,
            head_dim=hd,
            is_global=is_glob,
            quant=lq,
            k_data=raw_mv[k_off : k_off + k_len],
            v_data=raw_mv[v_off : v_off + v_len],
            k_scales_f16=raw_mv[ks_off : ks_off + ks_len],
            v_scales_f16=raw_mv[vs_off : vs_off + vs_len],
        )
        for (
            lid,
            hd,
            is_glob,
            lq,
            k_off,
            k_len,
            v_off,
            v_len,
            ks_off,
            ks_len,
            vs_off,
            vs_len,
        ) in specs
    )

    page = MkkvPage(
        version=version,
        is_mixed_v2=is_mixed_v2,
        scope=scope,
        scope_id=scope_id,
        page_quant=page_quant,
        group_size=group_size,
        n_kv_heads=n_kv_heads,
        n_tokens=n_tokens,
        layers=layers,
    )
    if validate_numeric:
        page.validate_numeric()
    return page


def encode_mkkv_v1(
    *,
    scope: str,
    quant: KvQuantKind | str,
    n_tokens: int,
    layers_kv: Mapping[int, tuple[np.ndarray, np.ndarray]],
    n_kv_heads: int = BOLT_KV_HEADS,
    strict_bolt_geometry: bool = False,
    max_blob_bytes: int = MAX_MONGREL_KV_BLOB_BYTES,
    max_decoded_bytes: int = MAX_MONGREL_KV_DECODED_BYTES,
) -> bytes:
    """Encode ``{layer_id: (k_f32, v_f32)}`` into canonical ``MKKV`` v1 bytes."""
    max_blob_bytes = _validate_byte_limit(
        max_blob_bytes, HARD_MAX_MONGREL_KV_BLOB_BYTES, "max_blob_bytes"
    )
    max_decoded_bytes = _validate_byte_limit(
        max_decoded_bytes, HARD_MAX_MONGREL_KV_DECODED_BYTES, "max_decoded_bytes"
    )
    if scope not in SCOPE_TO_WIRE_ID:
        raise MongrelKVCodecError(f"Unknown MKKV scope: {scope!r}")
    is_generic_global = scope == SCOPE_GENERIC_GLOBAL
    if is_generic_global and strict_bolt_geometry:
        raise MongrelKVCodecError(
            "MKKV scope_id=8 ('generic_global') is rejected under "
            "strict_bolt_geometry=True"
        )
    q = quant if isinstance(quant, KvQuantKind) else KvQuantKind.from_name(quant)
    if n_tokens <= 0 or n_kv_heads <= 0:
        raise MongrelKVCodecError("n_tokens and n_kv_heads must be >= 1")
    if strict_bolt_geometry and n_kv_heads != BOLT_KV_HEADS:
        raise MongrelKVCodecError(
            f"Bolt E4B requires n_kv_heads={BOLT_KV_HEADS}, got {n_kv_heads}"
        )
    if is_generic_global:
        exp_layers = _validate_generic_global_layer_ids(set(layers_kv.keys()))
    else:
        exp_layers = SCOPE_LAYERS_MAP[scope]
        extra = sorted(set(layers_kv.keys()) - set(exp_layers))
        if extra:
            raise MongrelKVCodecError(
                f"layers_kv contains layers outside scope {scope}: {extra}"
            )

    # Pass 1: validate geometry and wire/FP32 ceilings before quantizing.
    prepared: list[tuple[int, int, bool, np.ndarray, np.ndarray]] = []
    total_wire = MONGREL_KV_HEADER_BYTES
    total_decoded = 0
    for lid in exp_layers:
        if lid not in layers_kv:
            raise MongrelKVCodecError(f"Missing layer {lid} for scope {scope}")
        k_arr, v_arr = layers_kv[lid]
        k_f32 = np.ascontiguousarray(k_arr, dtype=np.float32)
        v_f32 = np.ascontiguousarray(v_arr, dtype=np.float32)
        if k_f32.ndim != 3 or v_f32.ndim != 3 or k_f32.shape != v_f32.shape:
            raise MongrelKVCodecError(
                f"Layer {lid} K/V shape mismatch: {k_f32.shape} vs {v_f32.shape}"
            )
        if k_f32.shape[0] != n_tokens or k_f32.shape[1] != n_kv_heads:
            raise MongrelKVCodecError(
                f"Layer {lid} shape {k_f32.shape} mismatches "
                f"(n_tokens={n_tokens}, n_kv_heads={n_kv_heads})"
            )
        head_dim = int(k_f32.shape[2])
        is_glob = True if is_generic_global else (lid in GLOBAL_LAYERS)
        if strict_bolt_geometry:
            exp_hd = BOLT_GLOBAL_HEAD_DIM if is_glob else BOLT_LOCAL_HEAD_DIM
            if head_dim != exp_hd:
                raise MongrelKVCodecError(
                    f"Bolt E4B layer {lid} head_dim {head_dim} != expected {exp_hd}"
                )
        dlen, slen = expected_mkkv_layer_lengths(q, n_tokens, n_kv_heads, head_dim)
        total_decoded += n_tokens * n_kv_heads * head_dim * 2 * 4
        total_wire += MONGREL_KV_V1_DESC_BYTES + 2 * dlen + 2 * slen
        prepared.append((lid, head_dim, is_glob, k_f32, v_f32))
    if total_decoded > max_decoded_bytes:
        raise MongrelKVCodecError(
            f"Encoded MKKV v1 decoded FP32 size {total_decoded} exceeds "
            f"{max_decoded_bytes} B limit "
            f"({_decoded_limit_override_hint(total_decoded)})"
        )
    if total_wire > max_blob_bytes:
        raise MongrelKVCodecError(
            f"Encoded MKKV v1 blob size {total_wire} exceeds {max_blob_bytes} B limit "
            f"({_blob_limit_override_hint(total_wire)})"
        )

    out = bytearray(
        struct.pack(
            MONGREL_KV_HEADER_FMT,
            MONGREL_KV_MAGIC,
            MONGREL_KV_VERSION_V1,
            SCOPE_TO_WIRE_ID[scope],
            q.v1_wire_id,
            q.group_size,
            n_kv_heads,
            n_tokens,
            len(exp_layers),
            0,
        )
    )
    for lid, head_dim, is_glob, k_f32, v_f32 in prepared:
        k_data, k_scales = quantize_mkkv_tensor(k_f32, q)
        v_data, v_scales = quantize_mkkv_tensor(v_f32, q)
        out.extend(
            struct.pack(
                MONGREL_KV_V1_DESC_FMT,
                lid,
                head_dim,
                1 if is_glob else 0,
                0,
                len(k_data),
                len(v_data),
                len(k_scales),
                len(v_scales),
            )
        )
        out.extend(k_data)
        out.extend(v_data)
        out.extend(k_scales)
        out.extend(v_scales)
    return bytes(out)


def encode_mkkv_v2(
    *,
    scope: str,
    n_tokens: int,
    layers_kv: Mapping[int, tuple[np.ndarray, np.ndarray]],
    layer_quants: Mapping[int, KvQuantKind | str],
    n_kv_heads: int = BOLT_KV_HEADS,
    strict_bolt_geometry: bool = False,
    max_blob_bytes: int = MAX_MONGREL_KV_BLOB_BYTES,
    max_decoded_bytes: int = MAX_MONGREL_KV_DECODED_BYTES,
) -> bytes:
    """Encode mixed per-layer precision KV into canonical ``MKKV`` v2 bytes."""
    max_blob_bytes = _validate_byte_limit(
        max_blob_bytes, HARD_MAX_MONGREL_KV_BLOB_BYTES, "max_blob_bytes"
    )
    max_decoded_bytes = _validate_byte_limit(
        max_decoded_bytes, HARD_MAX_MONGREL_KV_DECODED_BYTES, "max_decoded_bytes"
    )
    if scope not in SCOPE_TO_WIRE_ID:
        raise MongrelKVCodecError(f"Unknown MKKV scope: {scope!r}")
    is_generic_global = scope == SCOPE_GENERIC_GLOBAL
    if is_generic_global and strict_bolt_geometry:
        raise MongrelKVCodecError(
            "MKKV scope_id=8 ('generic_global') is rejected under "
            "strict_bolt_geometry=True"
        )
    if n_tokens <= 0 or n_kv_heads <= 0:
        raise MongrelKVCodecError("n_tokens and n_kv_heads must be >= 1")
    if strict_bolt_geometry and n_kv_heads != BOLT_KV_HEADS:
        raise MongrelKVCodecError(
            f"Bolt E4B requires n_kv_heads={BOLT_KV_HEADS}, got {n_kv_heads}"
        )
    if is_generic_global:
        exp_layers = _validate_generic_global_layer_ids(set(layers_kv.keys()))
        exp_set = set(exp_layers)
        extra_q = sorted(
            k for k in layer_quants if type(k) is not int or k not in exp_set
        )
        if extra_q:
            raise MongrelKVCodecError(
                f"MKKV v2 layer_quants contains layers absent from layers_kv "
                f"for scope {scope}: {extra_q}"
            )
    else:
        exp_layers = SCOPE_LAYERS_MAP[scope]
        exp_set = set(exp_layers)
        extra_q = sorted(set(layer_quants.keys()) - exp_set)
        extra_kv = sorted(set(layers_kv.keys()) - exp_set)
        if extra_q or extra_kv:
            raise MongrelKVCodecError(
                f"MKKV v2 layers outside scope {scope}: quants={extra_q}, kv={extra_kv}"
            )

    # Pass 1: validate geometry and wire/FP32 ceilings before quantizing.
    prepared: list[tuple[int, int, KvQuantKind, np.ndarray, np.ndarray]] = []
    total_wire = MONGREL_KV_HEADER_BYTES
    total_decoded = 0
    for lid in exp_layers:
        if lid not in layers_kv:
            raise MongrelKVCodecError(f"Missing layer {lid} KV for scope {scope}")
        if lid not in layer_quants:
            raise MongrelKVCodecError(f"Missing layer {lid} quant for scope {scope}")
        raw_q = layer_quants[lid]
        q = raw_q if isinstance(raw_q, KvQuantKind) else KvQuantKind.from_name(raw_q)
        k_arr, v_arr = layers_kv[lid]
        k_f32 = np.ascontiguousarray(k_arr, dtype=np.float32)
        v_f32 = np.ascontiguousarray(v_arr, dtype=np.float32)
        if k_f32.ndim != 3 or v_f32.ndim != 3 or k_f32.shape != v_f32.shape:
            raise MongrelKVCodecError(
                f"Layer {lid} K/V shape mismatch: {k_f32.shape} vs {v_f32.shape}"
            )
        if k_f32.shape[0] != n_tokens or k_f32.shape[1] != n_kv_heads:
            raise MongrelKVCodecError(
                f"Layer {lid} shape {k_f32.shape} mismatches "
                f"(n_tokens={n_tokens}, n_kv_heads={n_kv_heads})"
            )
        head_dim = int(k_f32.shape[2])
        is_glob = True if is_generic_global else (lid in GLOBAL_LAYERS)
        if strict_bolt_geometry:
            exp_hd = BOLT_GLOBAL_HEAD_DIM if is_glob else BOLT_LOCAL_HEAD_DIM
            if head_dim != exp_hd:
                raise MongrelKVCodecError(
                    f"Bolt E4B layer {lid} head_dim {head_dim} != expected {exp_hd}"
                )
        dlen, slen = expected_mkkv_layer_lengths(q, n_tokens, n_kv_heads, head_dim)
        total_decoded += n_tokens * n_kv_heads * head_dim * 2 * 4
        total_wire += MONGREL_KV_V2_DESC_BYTES + 2 * dlen + 2 * slen
        prepared.append((lid, head_dim, q, k_f32, v_f32))
    if total_decoded > max_decoded_bytes:
        raise MongrelKVCodecError(
            f"Encoded MKKV v2 decoded FP32 size {total_decoded} exceeds "
            f"{max_decoded_bytes} B limit "
            f"({_decoded_limit_override_hint(total_decoded)})"
        )
    if total_wire > max_blob_bytes:
        raise MongrelKVCodecError(
            f"Encoded MKKV v2 blob size {total_wire} exceeds {max_blob_bytes} B limit "
            f"({_blob_limit_override_hint(total_wire)})"
        )

    out = bytearray(
        struct.pack(
            MONGREL_KV_HEADER_FMT,
            MONGREL_KV_MAGIC,
            MONGREL_KV_VERSION_V2,
            SCOPE_TO_WIRE_ID[scope],
            MONGREL_KV_QUANT_MIXED_V2,
            0,
            n_kv_heads,
            n_tokens,
            len(exp_layers),
            0,
        )
    )
    for lid, head_dim, q, k_f32, v_f32 in prepared:
        k_data, k_scales = quantize_mkkv_tensor(k_f32, q)
        v_data, v_scales = quantize_mkkv_tensor(v_f32, q)
        out.extend(
            struct.pack(
                MONGREL_KV_V2_DESC_FMT,
                lid,
                head_dim,
                q.v2_wire_id,
                q.group_size,
                0,
                0,
                len(k_data),
                len(v_data),
                len(k_scales),
                len(v_scales),
            )
        )
        out.extend(k_data)
        out.extend(v_data)
        out.extend(k_scales)
        out.extend(v_scales)
    return bytes(out)


parse_mkkv = decode_mkkv


# ---------------------------------------------------------------------------
# RoPE position rebasing (canonical parity with spec/MKKV-v2.md §6)
# ---------------------------------------------------------------------------

_ROPE_STYLE_ALIASES: dict[str, str] = {
    "gemma4_proportional": "gemma4_proportional",
    "proportional": "gemma4_proportional",
    "neox": "neox",
    "norm": "norm",
    "traditional": "norm",
    "interleaved": "norm",
    "none": "none",
    "nope": "none",
}


def rebase_rope_keys_f32(
    keys: np.ndarray,
    *,
    delta_pos: int,
    rope_dim: int,
    rope_base: float,
    rope_style: str = "gemma4_proportional",
    freq_scale: float = 1.0,
    freq_factors: np.ndarray | Sequence[float] | None = None,
    has_k_norm_after_rope: bool = False,
    ext_factor: float = 0.0,
) -> np.ndarray:
    """Apply exact FP64 -> FP32 RoPE position shift by ``delta_pos`` to keys."""
    if isinstance(delta_pos, bool) or not isinstance(delta_pos, int):
        raise MongrelKVCodecError(f"delta_pos must be an int, got {delta_pos!r}")
    if abs(delta_pos) > MAX_ROPE_DELTA_POS:
        raise MongrelKVCodecError(
            f"delta_pos={delta_pos} exceeds exact FP64 integer bound "
            f"+/-{MAX_ROPE_DELTA_POS}"
        )
    if isinstance(rope_dim, bool) or not isinstance(rope_dim, int):
        raise MongrelKVCodecError(f"rope_dim must be an int, got {rope_dim!r}")
    if not isinstance(has_k_norm_after_rope, bool):
        raise MongrelKVCodecError("has_k_norm_after_rope must be a bool")
    if isinstance(ext_factor, bool) or not math.isfinite(float(ext_factor)):
        raise MongrelKVCodecError(f"Invalid ext_factor={ext_factor} for RoPE rebase")

    arr = np.ascontiguousarray(keys, dtype=np.float32)
    if arr.ndim < 1:
        raise MongrelKVCodecError("RoPE keys must have at least 1 dimension")
    head_dim = int(arr.shape[-1])
    if head_dim == 0 or head_dim % 2 != 0 or head_dim > MAX_MONGREL_KV_HEAD_DIM:
        raise MongrelKVCodecError(f"Invalid head_dim={head_dim} for RoPE rebase")
    if not np.all(np.isfinite(arr)):
        raise MongrelKVCodecError("RoPE rebase input keys contain non-finite values")
    if (
        isinstance(freq_scale, bool)
        or not math.isfinite(float(freq_scale))
        or (float(freq_scale) <= 0.0)
    ):
        raise MongrelKVCodecError(f"Invalid freq_scale={freq_scale} for RoPE rebase")
    if rope_dim < 0 or rope_dim % 2 != 0 or rope_dim > head_dim:
        raise MongrelKVCodecError(
            f"Invalid rope_dim={rope_dim} for head_dim={head_dim}"
        )
    if (
        isinstance(rope_base, bool)
        or not math.isfinite(float(rope_base))
        or (float(rope_base) <= 1.0)
    ):
        raise MongrelKVCodecError(f"Invalid rope_base={rope_base} for RoPE rebase")

    norm_style = _ROPE_STYLE_ALIASES.get(str(rope_style).strip().lower())
    if norm_style is None:
        raise MongrelKVCodecError(
            f"Unsupported rope_style={rope_style!r} for RoPE rebase"
        )

    pairs = rope_dim // 2
    active = np.ones(pairs, dtype=bool)
    ff_arr: np.ndarray | None = None
    if freq_factors is not None:
        ff_arr = np.asarray(freq_factors, dtype=np.float64).reshape(-1)
        if ff_arr.size < pairs:
            raise MongrelKVCodecError(
                f"freq_factors length {ff_arr.size} < rope_dim/2 ({pairs})"
            )
        ff_arr = ff_arr[:pairs]
        if not np.all(np.isfinite(ff_arr)) or np.any(ff_arr <= 0.0):
            raise MongrelKVCodecError(
                "RoPE freq_factors must be finite and strictly positive"
            )
        active = ff_arr < 1e20

    if delta_pos != 0 and has_k_norm_after_rope:
        raise MongrelKVCodecError(
            "Non-zero RoPE position rebase is unsupported when "
            "post-RoPE K-norm is active"
        )
    if delta_pos != 0 and float(ext_factor) != 0.0:
        raise MongrelKVCodecError(
            "Non-zero RoPE position rebase is unsupported when "
            "YaRN ext_factor is active"
        )

    if delta_pos == 0 or rope_dim == 0 or norm_style == "none" or arr.size == 0:
        return arr.copy()

    denom = float(head_dim if norm_style == "gemma4_proportional" else rope_dim)
    j = np.arange(pairs, dtype=np.float64)
    dp_scaled = float(delta_pos) * float(freq_scale)
    if not math.isfinite(dp_scaled):
        raise MongrelKVCodecError("RoPE delta_pos * freq_scale overflowed FP64")
    inv_freq = np.power(float(rope_base), -(2.0 * j) / denom)
    if ff_arr is not None:
        safe_ff = np.where(active, ff_arr, 1.0)
        theta = (dp_scaled * inv_freq) / safe_ff
    else:
        theta = dp_scaled * inv_freq
    if not np.all(np.isfinite(theta)):
        raise MongrelKVCodecError("RoPE angle theta is non-finite")

    cos_t = np.where(active, np.cos(theta), 1.0)
    sin_t = np.where(active, np.sin(theta), 0.0)
    if not (np.all(np.isfinite(cos_t)) and np.all(np.isfinite(sin_t))):
        raise MongrelKVCodecError("RoPE trig output is non-finite")

    out = arr.copy()
    flat = out.reshape(-1, head_dim)

    def _apply_rot(
        x0_f32: np.ndarray, x1_f32: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        x0 = x0_f32.astype(np.float64)
        x1 = x1_f32.astype(np.float64)
        y0 = x0 * cos_t - x1 * sin_t
        y1 = x0 * sin_t + x1 * cos_t
        if not (
            np.all(np.isfinite(y0))
            and np.all(np.isfinite(y1))
            and np.all(np.abs(y0) <= _F32_MAX_F64)
            and np.all(np.abs(y1) <= _F32_MAX_F64)
        ):
            raise MongrelKVCodecError(
                "RoPE rebase produced out-of-range or non-finite FP32 value"
            )
        r0 = np.where(active, y0.astype(np.float32), x0_f32)
        r1 = np.where(active, y1.astype(np.float32), x1_f32)
        return r0, r1

    if norm_style == "gemma4_proportional":
        half = head_dim // 2
        r0, r1 = _apply_rot(flat[:, :pairs], flat[:, half : half + pairs])
        flat[:, :pairs] = r0
        flat[:, half : half + pairs] = r1
    elif norm_style == "neox":
        r0, r1 = _apply_rot(flat[:, :pairs], flat[:, pairs : 2 * pairs])
        flat[:, :pairs] = r0
        flat[:, pairs : 2 * pairs] = r1
    else:  # "norm"
        r0, r1 = _apply_rot(flat[:, 0:rope_dim:2], flat[:, 1:rope_dim:2])
        flat[:, 0:rope_dim:2] = r0
        flat[:, 1:rope_dim:2] = r1
    return out


# ---------------------------------------------------------------------------
# Hybrid recurrent-state codec substrate (spec/MHSP-v2.md & spec/CHSP-v2.md)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HybridEnvelope:
    magic: bytes
    version: int
    flags: int
    header_bytes: int
    payload_bytes: int
    n_pos: int
    tmax: int
    model_fingerprint: bytes
    tokenizer_fingerprint: bytes
    adapter_fingerprint: bytes
    prefix_token_sha256: bytes

    @property
    def family(self) -> str:
        if self.magic == CHSP_MAGIC:
            return "cascade"
        if self.magic == MHSP_MAGIC:
            return "qwen4"
        raise MongrelKVCodecError(f"Unknown hybrid-state magic {self.magic!r}")

    @property
    def enable_thinking(self) -> bool:
        return bool(self.flags & HYBRID_FLAG_ENABLE_THINKING)

    @property
    def recurrent_quant(self) -> HybridRecurrentQuant:
        if self.enable_thinking:
            raise MongrelKVCodecError(
                "Hybrid-state flags bit 0 (enable_thinking) must be 0"
            )
        if self.version == HYBRID_STATE_PAGE_VERSION_V1:
            if self.flags != 0:
                raise MongrelKVCodecError(
                    f"Hybrid-state v1 reserved flag bits must be 0 "
                    f"(got 0x{self.flags:04x})"
                )
            return HybridRecurrentQuant.FP32
        if self.version == HYBRID_STATE_PAGE_VERSION_V2:
            allowed = HYBRID_FLAG_ENABLE_THINKING | HYBRID_FLAG_RECURRENT_QUANT_MASK
            if self.flags & ~allowed:
                raise MongrelKVCodecError(
                    f"Hybrid-state v2 reserved flag bits must be 0 "
                    f"(got 0x{self.flags:04x})"
                )
            qbits = self.flags & HYBRID_FLAG_RECURRENT_QUANT_MASK
            if qbits == HYBRID_FLAG_RECURRENT_QUANT_INT8_G32:
                return HybridRecurrentQuant.INT8_G32
            if qbits == HYBRID_FLAG_RECURRENT_QUANT_BF16:
                return HybridRecurrentQuant.BF16
            raise MongrelKVCodecError(
                f"Hybrid-state v2 invalid recurrent quant flag 0x{qbits:04x}"
            )
        raise MongrelKVCodecError(f"Unsupported hybrid-state version {self.version}")

    def validate(self, *, max_blob_bytes: int = MAX_HYBRID_PAGE_BYTES) -> None:
        max_blob_bytes = _validate_byte_limit(
            max_blob_bytes, HARD_MAX_MONGREL_KV_BLOB_BYTES, "max_blob_bytes"
        )
        _ = self.family
        _ = self.recurrent_quant
        if self.header_bytes < HYBRID_ENVELOPE_BYTES:
            raise MongrelKVCodecError(
                f"Hybrid header_bytes {self.header_bytes} < {HYBRID_ENVELOPE_BYTES}"
            )
        if self.n_pos == 0:
            raise MongrelKVCodecError("Hybrid n_pos must be >= 1")
        if self.tmax == 0:
            raise MongrelKVCodecError("Hybrid tmax must be >= 1")
        if self.n_pos > self.tmax:
            raise MongrelKVCodecError(
                f"Hybrid n_pos ({self.n_pos}) exceeds tmax ({self.tmax})"
            )
        total = self.header_bytes + self.payload_bytes
        if total > max_blob_bytes:
            raise MongrelKVCodecError(
                f"Hybrid page {total} bytes exceeds {max_blob_bytes} ceiling"
            )
        for label, fp in (
            ("model_fingerprint", self.model_fingerprint),
            ("tokenizer_fingerprint", self.tokenizer_fingerprint),
            ("adapter_fingerprint", self.adapter_fingerprint),
            ("prefix_token_sha256", self.prefix_token_sha256),
        ):
            if len(fp) != HYBRID_FINGERPRINT_BYTES:
                raise MongrelKVCodecError(
                    f"Hybrid {label} must be {HYBRID_FINGERPRINT_BYTES} bytes"
                )

    def verify_fingerprints(
        self,
        *,
        expected_model: bytes | str | None,
        expected_tokenizer: bytes | str | None,
        expected_adapter: bytes | str | None = None,
        expected_prefix_token_sha256: bytes | str | None = None,
    ) -> None:
        """Fail closed unless model/tokenizer (and optional adapter/prefix) match."""
        if expected_model is None:
            raise MongrelKVSecurityError(
                "Missing serving-contract model fingerprint for hybrid-state page"
            )
        if expected_tokenizer is None:
            raise MongrelKVSecurityError(
                "Missing serving-contract tokenizer fingerprint for hybrid-state page"
            )
        exp_m = normalize_fingerprint_32(expected_model, "expected_model")
        exp_t = normalize_fingerprint_32(expected_tokenizer, "expected_tokenizer")
        if not hmac.compare_digest(self.model_fingerprint, exp_m):
            raise MongrelKVSecurityError(
                "Hybrid-state page model_fingerprint does not match serving contract"
            )
        if not hmac.compare_digest(self.tokenizer_fingerprint, exp_t):
            raise MongrelKVSecurityError(
                "Hybrid-state page tokenizer_fingerprint does not match "
                "serving contract"
            )
        if expected_adapter is not None:
            exp_a = normalize_fingerprint_32(expected_adapter, "expected_adapter")
            if not hmac.compare_digest(self.adapter_fingerprint, exp_a):
                raise MongrelKVSecurityError(
                    "Hybrid-state page adapter_fingerprint does not match "
                    "loaded adapter"
                )
        if expected_prefix_token_sha256 is not None:
            exp_p = normalize_fingerprint_32(
                expected_prefix_token_sha256, "expected_prefix_token_sha256"
            )
            if not hmac.compare_digest(self.prefix_token_sha256, exp_p):
                raise MongrelKVSecurityError(
                    "Hybrid-state page prefix_token_sha256 does not match prompt prefix"
                )

    def encode(self, *, max_blob_bytes: int = MAX_HYBRID_PAGE_BYTES) -> bytes:
        self.validate(max_blob_bytes=max_blob_bytes)
        return struct.pack(
            HYBRID_ENVELOPE_FMT,
            self.magic,
            self.version,
            self.flags,
            self.header_bytes,
            self.payload_bytes,
            self.n_pos,
            self.tmax,
            self.model_fingerprint,
            self.tokenizer_fingerprint,
            self.adapter_fingerprint,
            self.prefix_token_sha256,
        )

    @classmethod
    def decode(
        cls,
        data: bytes | bytearray | memoryview,
        *,
        max_blob_bytes: int = MAX_HYBRID_PAGE_BYTES,
    ) -> HybridEnvelope:
        max_blob_bytes = _validate_byte_limit(
            max_blob_bytes, HARD_MAX_MONGREL_KV_BLOB_BYTES, "max_blob_bytes"
        )
        if len(data) < HYBRID_ENVELOPE_BYTES:
            raise MongrelKVCodecError(
                f"Hybrid-state page truncated: {len(data)} < {HYBRID_ENVELOPE_BYTES}"
            )
        if len(data) > max_blob_bytes:
            raise MongrelKVCodecError(
                f"Hybrid-state page {len(data)} exceeds {max_blob_bytes} ceiling"
            )
        fields = struct.unpack_from(HYBRID_ENVELOPE_FMT, data, 0)
        env = cls(*fields)
        env.validate(max_blob_bytes=max_blob_bytes)
        declared = env.header_bytes + env.payload_bytes
        if declared != len(data):
            raise MongrelKVCodecError(
                f"Hybrid-state page size mismatch: declared {declared}, got {len(data)}"
            )
        return env


class _HybridReader:
    """Bounds-checked little-endian binary reader matching Rust ``HybridReader``."""

    __slots__ = ("_buf", "_pos", "_max_bytes")

    def __init__(
        self,
        buf: bytes | bytearray | memoryview,
        *,
        max_bytes: int = MAX_HYBRID_PAGE_BYTES,
    ) -> None:
        self._buf = memoryview(buf)
        self._pos = 0
        self._max_bytes = max_bytes

    @property
    def remaining(self) -> int:
        return len(self._buf) - self._pos

    def take(self, n: int, what: str) -> memoryview:
        if n < 0 or self._pos + n > len(self._buf):
            raise MongrelKVCodecError(
                f"{what} truncated: need {n} bytes, {self.remaining} remain"
            )
        out = self._buf[self._pos : self._pos + n]
        self._pos += n
        return out

    def skip(self, n: int, what: str) -> None:
        if n < 0 or self._pos + n > len(self._buf):
            raise MongrelKVCodecError(
                f"{what} truncated: need {n} bytes, {self.remaining} remain"
            )
        self._pos += n

    def unpack(self, fmt: str, what: str) -> tuple[Any, ...]:
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, self.take(size, what))

    def f32_array(self, n: int, what: str) -> np.ndarray:
        raw = self.take(
            _checked_byte_len((n, 4), what, max_bytes=self._max_bytes), what
        )
        arr = np.frombuffer(raw, dtype="<f4").copy()
        if not np.all(np.isfinite(arr)):
            raise MongrelKVCodecError(f"{what} contains a non-finite FP32 value")
        return arr

    def recurrent_state_array(
        self, n: int, quant: HybridRecurrentQuant, what: str
    ) -> np.ndarray:
        """Restore v1 FP32 or v2 quantized recurrent state to finite FP32."""
        if quant is HybridRecurrentQuant.FP32:
            return self.f32_array(n, what)
        nbytes = quant.encoded_byte_len(n, what, max_bytes=self._max_bytes)
        raw = self.take(nbytes, what)
        if quant is HybridRecurrentQuant.BF16:
            return _bf16_bytes_to_f32(raw, (n,), what)
        return decode_hybrid_int8_g32(raw, n, what=what, max_bytes=self._max_bytes)

    def expect_end(self, what: str) -> None:
        if self.remaining != 0:
            raise MongrelKVCodecError(
                f"{what} has {self.remaining} trailing unparsed bytes"
            )


def encode_recurrent_state(
    values: np.ndarray,
    quant: HybridRecurrentQuant,
    *,
    what: str = "recurrent state",
) -> bytes:
    """Encode a 1D FP32 recurrent tensor matching Rust ``push_recurrent_state``."""
    arr = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    if not np.all(np.isfinite(arr)):
        raise MongrelKVCodecError(f"{what} contains a non-finite FP32 value")
    if quant is HybridRecurrentQuant.FP32:
        return arr.astype("<f4").tobytes()
    if quant is HybridRecurrentQuant.BF16:
        return _f32_to_bf16_u16(arr).tobytes()

    n = arr.size
    if n == 0:
        return b""
    out = bytearray()
    gs = HYBRID_RECURRENT_GROUP_SIZE
    full_groups = n // gs
    if full_groups > 0:
        groups = arr[: full_groups * gs].reshape(full_groups, gs)
        amax = np.max(np.abs(groups), axis=1)
        raw_scales = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(0.0))
        with np.errstate(over="ignore", invalid="ignore"):
            s_f16 = raw_scales.astype("<f2")
        s_u16 = s_f16.view("<u2").copy()
        if np.any((s_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
            raise MongrelKVCodecError(f"{what} Int8Group32 scale overflowed FP16")
        underflow = (amax > 0.0) & (s_u16 == 0)
        s_u16 = np.where(underflow, np.uint16(0x0001), s_u16)
        s_eff = s_u16.view("<f2").astype(np.float32)
        safe_s = np.where(s_eff > 0.0, s_eff, np.float32(1.0))
        q_i8 = np.where(
            (s_u16 != 0)[:, None],
            np.clip(np.rint(groups / safe_s[:, None]), -127.0, 127.0).astype(np.int8),
            np.int8(0),
        )
        all_zero = ~np.any(q_i8 != 0, axis=1)
        s_u16 = np.where(all_zero, np.uint16(0), s_u16)
        q_i8 = np.where(all_zero[:, None], np.int8(0), q_i8)
        packed = np.empty((full_groups, 2 + gs), dtype=np.uint8)
        packed[:, :2] = s_u16.view(np.uint8).reshape(full_groups, 2)
        packed[:, 2:] = q_i8.view(np.uint8)
        out.extend(packed.tobytes())

    rem = n - full_groups * gs
    if rem > 0:
        tail = arr[full_groups * gs :]
        amax_t = float(np.max(np.abs(tail)))
        if amax_t == 0.0:
            out.extend(b"\x00\x00" + bytes(rem))
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                s_arr = np.array([amax_t / 127.0], dtype=np.float32).astype("<f2")
            s_bits = int(s_arr.view("<u2")[0])
            if (s_bits & 0x7C00) == 0x7C00:
                raise MongrelKVCodecError(
                    f"{what} Int8Group32 tail scale overflowed FP16"
                )
            if s_bits == 0:
                s_bits = 0x0001
            s_eff_t = float(
                np.array([s_bits], dtype="<u2").view("<f2").astype(np.float32)[0]
            )
            q_tail = np.clip(np.rint(tail / np.float32(s_eff_t)), -127.0, 127.0).astype(
                np.int8
            )
            if not np.any(q_tail != 0):
                out.extend(b"\x00\x00" + bytes(rem))
            else:
                out.extend(struct.pack("<H", s_bits))
                out.extend(q_tail.tobytes())
    return bytes(out)


def decode_hybrid_int8_g32(
    raw: bytes | bytearray | memoryview,
    n_elements: int,
    *,
    what: str = "recurrent state",
    max_bytes: int = MAX_HYBRID_PAGE_BYTES,
) -> np.ndarray:
    """Decode v2 hybrid Int8Group32 bytes to finite FP32 matching Rust checks."""
    if n_elements == 0:
        if raw:
            raise MongrelKVCodecError(f"{what} unexpected bytes for 0 elements")
        return np.empty(0, dtype=np.float32)
    gs = HYBRID_RECURRENT_GROUP_SIZE
    exp_len = HybridRecurrentQuant.INT8_G32.encoded_byte_len(
        n_elements, what, max_bytes=max_bytes
    )
    if len(raw) != exp_len:
        raise MongrelKVCodecError(
            f"{what} Int8Group32 length {len(raw)} != expected {exp_len}"
        )

    out = np.empty(n_elements, dtype=np.float32)
    full_groups = n_elements // gs
    cursor = 0
    if full_groups > 0:
        full_bytes = full_groups * (2 + gs)
        view = np.frombuffer(raw[:full_bytes], dtype=np.uint8).reshape(
            full_groups, 2 + gs
        )
        s_u16 = view[:, :2].copy().view("<u2").reshape(full_groups)
        if np.any((s_u16 & np.uint16(0x8000)) != 0):
            raise MongrelKVCodecError(
                f"{what} Int8Group32 contains a negative FP16 scale"
            )
        if np.any((s_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
            raise MongrelKVCodecError(
                f"{what} Int8Group32 contains a non-finite FP16 scale"
            )
        q_i8 = view[:, 2:].view(np.int8)
        if np.any(q_i8 == np.int8(-128)):
            raise MongrelKVCodecError(
                f"{what} Int8Group32 contains non-canonical quantized value -128"
            )
        zero_scale_nonzero_q = (s_u16 == 0)[:, None] & (q_i8 != 0)
        if np.any(zero_scale_nonzero_q):
            raise MongrelKVCodecError(
                f"{what} Int8Group32 has zero scale with non-zero quantized element"
            )
        scales = s_u16.view("<f2").astype(np.float32)
        vals = q_i8.astype(np.float32) * scales[:, None]
        if not np.all(np.isfinite(vals)):
            raise MongrelKVCodecError(
                f"{what} Int8Group32 decoded a non-finite FP32 value"
            )
        out[: full_groups * gs] = vals.reshape(-1)
        cursor = full_bytes

    rem = n_elements - full_groups * gs
    if rem > 0:
        s_bits = struct.unpack_from("<H", raw, cursor)[0]
        cursor += 2
        if (s_bits & 0x8000) != 0:
            raise MongrelKVCodecError(
                f"{what} Int8Group32 contains a negative FP16 scale (0x{s_bits:04x})"
            )
        if (s_bits & 0x7C00) == 0x7C00:
            raise MongrelKVCodecError(
                f"{what} Int8Group32 contains a non-finite FP16 scale (0x{s_bits:04x})"
            )
        q_tail = np.frombuffer(raw[cursor : cursor + rem], dtype=np.int8)
        if np.any(q_tail == np.int8(-128)):
            raise MongrelKVCodecError(
                f"{what} Int8Group32 contains non-canonical quantized value -128"
            )
        if s_bits == 0 and np.any(q_tail != 0):
            raise MongrelKVCodecError(
                f"{what} Int8Group32 has zero scale with non-zero quantized element"
            )
        scale = float(np.array([s_bits], dtype="<u2").view("<f2").astype(np.float32)[0])
        tail_vals = q_tail.astype(np.float32) * np.float32(scale)
        if not np.all(np.isfinite(tail_vals)):
            raise MongrelKVCodecError(
                f"{what} Int8Group32 decoded a non-finite FP32 value"
            )
        out[full_groups * gs :] = tail_vals
    return out


def encode_hybrid_kv_tensor(arr: np.ndarray, kv_type: HybridKvType) -> bytes:
    """Encode ``[n_pos, n_kv_heads, head_dim]`` FP32 KV array into F16 or canonical
    GGML ``Q8_0`` bytes (exact direct FP32 division ``x / s_eff``, subnormal clamp
    ``0x0001``; ``spec/MHSP-v2.md §4.2``)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if f32.ndim != 3:
        raise MongrelKVCodecError(
            f"Hybrid KV tensor must be 3D [n_pos, n_kv_heads, head_dim], "
            f"got {f32.shape}"
        )
    if not np.all(np.isfinite(f32)):
        raise MongrelKVCodecError("Hybrid KV tensor contains non-finite FP32 value")
    head_dim = int(f32.shape[2])
    if kv_type is HybridKvType.F16:
        with np.errstate(over="ignore", invalid="ignore"):
            f16 = f32.astype("<f2")
        if np.any((f16.view("<u2") & np.uint16(0x7C00)) == np.uint16(0x7C00)):
            raise MongrelKVCodecError("Hybrid F16 KV encode overflowed to Inf/NaN")
        return f16.tobytes()
    if kv_type is not HybridKvType.Q8_0:
        raise MongrelKVCodecError(f"Unsupported hybrid kv_type {kv_type!r}")
    if head_dim % 32 != 0:
        raise MongrelKVCodecError(
            f"Hybrid Q8_0 KV head_dim ({head_dim}) must be a multiple of 32"
        )
    blocks = f32.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    scales_f32 = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(0.0)).astype(
        np.float32
    )
    with np.errstate(over="ignore", invalid="ignore"):
        scales_f16 = scales_f32.astype("<f2")
    scales_u16 = scales_f16.view("<u2").copy()
    if np.any((scales_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
        raise MongrelKVCodecError("Hybrid Q8_0 KV scale overflowed FP16")
    underflow = (amax > 0.0) & ((scales_u16 & np.uint16(0x7FFF)) == 0)
    scales_u16 = np.where(underflow, np.uint16(0x0001), scales_u16).astype("<u2")
    scales_eff = scales_u16.view("<f2").astype(np.float32)[:, None]
    scaled = np.zeros_like(blocks, dtype=np.float32)
    np.divide(blocks, scales_eff, out=scaled, where=scales_eff > 0.0)
    q_i8 = np.clip(np.rint(scaled), -127.0, 127.0).astype(np.int8)
    n_blocks = blocks.shape[0]
    out = np.empty((n_blocks, 34), dtype=np.uint8)
    out[:, :2] = scales_u16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:] = q_i8.view(np.uint8)
    return out.tobytes()


def dequantize_hybrid_kv_to_f32(
    raw: bytes | bytearray | memoryview,
    kv_type: HybridKvType,
    n_pos: int,
    n_kv_heads: int,
    head_dim: int,
    *,
    what: str = "hybrid KV",
) -> np.ndarray:
    """Dequantize MHSP / CHSP attention K or V bytes (F16 or Q8_0) to FP32
    ``(n_pos, n_kv_heads, head_dim)`` with strict finiteness checks."""
    head_bytes = kv_type.head_bytes(head_dim, family=what)
    exp_bytes = n_pos * n_kv_heads * head_bytes
    if len(raw) != exp_bytes:
        raise MongrelKVCodecError(
            f"{what} byte length {len(raw)} != expected {exp_bytes}"
        )
    shape = (n_pos, n_kv_heads, head_dim)
    if kv_type is HybridKvType.F16:
        u16 = np.frombuffer(raw, dtype="<u2")
        if np.any((u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
            raise MongrelKVCodecError(f"{what} contains non-finite FP16 value")
        return u16.view("<f2").astype(np.float32).reshape(shape)

    n_blocks = n_pos * n_kv_heads * (head_dim // 32)
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
    if np.any((blocks[:, 1] & np.uint8(0x7C)) == np.uint8(0x7C)):
        raise MongrelKVCodecError(f"{what} Q8_0 contains non-finite FP16 scale")
    scales = (
        np.ascontiguousarray(blocks[:, :2])
        .view("<f2")
        .reshape(n_blocks)
        .astype(np.float32)
    )
    qs = blocks[:, 2:].view(np.int8).astype(np.float32)
    out = (qs * scales[:, None]).reshape(shape)
    if not np.all(np.isfinite(out)):
        raise MongrelKVCodecError(f"{what} Q8_0 decoded non-finite FP32 value")
    return out


# ---------------------------------------------------------------------------
# Qwen4 MHSP v1 / v2 codec (canonical parity with spec/MHSP-v2.md)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Qwen4Header:
    hidden: int
    n_layers: int
    n_qsa: int
    n_gdn: int
    n_kv_heads: int
    head_dim: int
    idx_hd: int
    idx_kpool: int
    ple_index: int
    hc: int
    gdn_nk: int
    gdn_nv: int
    gdn_dk: int
    gdn_dv: int
    gdn_dconv: int
    ple_conv_k: int
    ple_ngram: int
    vocab: int
    kv_type: HybridKvType
    has_mtp: int
    enable_thinking: int = 0
    reserved: int = 0

    @property
    def gdn_c(self) -> int:
        return 2 * self.gdn_nk * self.gdn_dk + self.gdn_nv * self.gdn_dv

    def gdn_conv_elements(self, *, max_bytes: int = MAX_HYBRID_PAGE_BYTES) -> int:
        if self.gdn_dconv == 0:
            raise MongrelKVCodecError("MHSP gdn_dconv must be >= 1")
        return _checked_byte_len(
            (self.gdn_dconv - 1, self.gdn_c),
            "MHSP GDN conv elements",
            max_bytes=max_bytes,
        )

    def gdn_state_elements(self, *, max_bytes: int = MAX_HYBRID_PAGE_BYTES) -> int:
        return _checked_byte_len(
            (self.gdn_nv, self.gdn_dk, self.gdn_dv),
            "MHSP GDN state elements",
            max_bytes=max_bytes,
        )

    def ple_conv_elements(self, *, max_bytes: int = MAX_HYBRID_PAGE_BYTES) -> int:
        if self.ple_conv_k == 0:
            raise MongrelKVCodecError("MHSP ple_conv_k must be >= 1")
        return _checked_byte_len(
            (self.ple_conv_k - 1, self.ple_ngram, self.hc, self.hidden),
            "MHSP PLE conv elements",
            max_bytes=max_bytes,
        )

    def nextn_elements(self, *, max_bytes: int = MAX_HYBRID_PAGE_BYTES) -> int:
        return _checked_byte_len(
            (self.hc, self.hidden), "MHSP last_h_nextn", max_bytes=max_bytes
        )

    def kv_tensor_bytes(
        self, n_pos: int, *, max_bytes: int = MAX_HYBRID_PAGE_BYTES
    ) -> int:
        return _checked_byte_len(
            (
                n_pos,
                self.n_kv_heads,
                self.kv_type.head_bytes(
                    self.head_dim, family="MHSP", max_bytes=max_bytes
                ),
            ),
            "MHSP KV tensor bytes",
            max_bytes=max_bytes,
        )

    def kv_f32_bytes(
        self, n_pos: int, *, max_bytes: int = MAX_HYBRID_PAGE_BYTES
    ) -> int:
        return _checked_byte_len(
            (n_pos, self.n_kv_heads, self.head_dim, 4),
            "MHSP materialized FP32 KV bytes",
            max_bytes=max_bytes,
        )

    def indexer_ring_elements(self, *, max_bytes: int = MAX_HYBRID_PAGE_BYTES) -> int:
        return _checked_byte_len(
            (MHSP_INDEXER_RING_ENTRIES, self.idx_hd),
            "MHSP indexer ring elements",
            max_bytes=max_bytes,
        )

    def validate(self, *, max_bytes: int = MAX_HYBRID_PAGE_BYTES) -> None:
        if self.enable_thinking != 0:
            raise MongrelKVCodecError(
                f"MHSP enable_thinking must be 0 (got {self.enable_thinking})"
            )
        if self.reserved != 0:
            raise MongrelKVCodecError(
                f"MHSP header reserved byte must be 0 (got {self.reserved})"
            )
        if self.has_mtp not in (0, 1):
            raise MongrelKVCodecError(
                f"MHSP has_mtp must be 0 or 1 (got {self.has_mtp})"
            )
        max_layers = (
            MHSP_MAX_LAYERS_WITH_MTP if self.has_mtp == 1 else MHSP_MAX_LAYERS_NO_MTP
        )
        if self.n_layers < 0 or self.n_layers > max_layers:
            raise MongrelKVCodecError(
                f"MHSP n_layers {self.n_layers} exceeds limit {max_layers}"
            )
        if (
            self.n_qsa < 0
            or self.n_gdn < 0
            or (self.n_qsa + self.n_gdn) != self.n_layers
        ):
            raise MongrelKVCodecError(
                f"MHSP n_qsa ({self.n_qsa}) + n_gdn ({self.n_gdn}) != "
                f"n_layers ({self.n_layers})"
            )
        if self.n_layers > 0 and (
            self.ple_index < 0 or self.ple_index >= self.n_layers
        ):
            raise MongrelKVCodecError(
                f"MHSP ple_index ({self.ple_index}) out of range for "
                f"n_layers ({self.n_layers})"
            )
        if self.ple_ngram < 0 or self.ple_ngram > MHSP_MAX_PLE_NGRAM:
            raise MongrelKVCodecError(
                f"MHSP ple_ngram ({self.ple_ngram}) exceeds maximum "
                f"{MHSP_MAX_PLE_NGRAM}"
            )
        if (
            self.hidden == 0
            or self.head_dim == 0
            or self.n_kv_heads == 0
            or self.vocab == 0
        ):
            raise MongrelKVCodecError(
                "MHSP hidden, head_dim, n_kv_heads, and vocab must be >= 1"
            )
        self.kv_type.head_bytes(self.head_dim, family="MHSP", max_bytes=max_bytes)
        self.gdn_conv_elements(max_bytes=max_bytes)
        self.gdn_state_elements(max_bytes=max_bytes)
        self.ple_conv_elements(max_bytes=max_bytes)
        self.nextn_elements(max_bytes=max_bytes)

    def encode(self, *, max_bytes: int = MAX_HYBRID_PAGE_BYTES) -> bytes:
        self.validate(max_bytes=max_bytes)
        return struct.pack(
            MHSP_FIXED_HEADER_FMT,
            self.hidden,
            self.n_layers,
            self.n_qsa,
            self.n_gdn,
            self.n_kv_heads,
            self.head_dim,
            self.idx_hd,
            self.idx_kpool,
            self.ple_index,
            self.hc,
            self.gdn_nk,
            self.gdn_nv,
            self.gdn_dk,
            self.gdn_dv,
            self.gdn_dconv,
            self.ple_conv_k,
            self.ple_ngram,
            self.vocab,
            self.kv_type.value,
            self.has_mtp,
            self.enable_thinking,
            self.reserved,
        )

    @classmethod
    def decode(
        cls, data: bytes, *, max_bytes: int = MAX_HYBRID_PAGE_BYTES
    ) -> Qwen4Header:
        if len(data) != MHSP_FIXED_HEADER_BYTES:
            raise MongrelKVCodecError(
                f"MHSP family header must be {MHSP_FIXED_HEADER_BYTES} bytes, "
                f"got {len(data)}"
            )
        unpacked = struct.unpack(MHSP_FIXED_HEADER_FMT, data)
        kv_type = HybridKvType.from_u8(unpacked[18], family="MHSP")
        hdr = cls(
            hidden=unpacked[0],
            n_layers=unpacked[1],
            n_qsa=unpacked[2],
            n_gdn=unpacked[3],
            n_kv_heads=unpacked[4],
            head_dim=unpacked[5],
            idx_hd=unpacked[6],
            idx_kpool=unpacked[7],
            ple_index=unpacked[8],
            hc=unpacked[9],
            gdn_nk=unpacked[10],
            gdn_nv=unpacked[11],
            gdn_dk=unpacked[12],
            gdn_dv=unpacked[13],
            gdn_dconv=unpacked[14],
            ple_conv_k=unpacked[15],
            ple_ngram=unpacked[16],
            vocab=unpacked[17],
            kv_type=kv_type,
            has_mtp=unpacked[19],
            enable_thinking=unpacked[20],
            reserved=unpacked[21],
        )
        hdr.validate(max_bytes=max_bytes)
        return hdr


@dataclass(frozen=True, slots=True)
class Qwen4LayerRow:
    layer_id: int
    layer_type: int
    presence: int
    pool_stride: int
    n_pool: int
    reserved: int = 0

    def validate(self, n_pos: int) -> None:
        if self.layer_type not in (
            MHSP_LAYER_TYPE_GDN,
            MHSP_LAYER_TYPE_QSA,
            MHSP_LAYER_TYPE_MTP,
        ):
            raise MongrelKVCodecError(
                f"MHSP layer {self.layer_id} unknown layer_type {self.layer_type}"
            )
        if self.reserved != 0:
            raise MongrelKVCodecError(
                f"MHSP layer {self.layer_id} reserved field must be 0"
            )
        if self.presence & ~0b1111:
            raise MongrelKVCodecError(
                f"MHSP layer {self.layer_id} unknown presence bits "
                f"0x{self.presence:02x}"
            )
        allowed_presence = (
            (MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN)
            if self.layer_type == MHSP_LAYER_TYPE_GDN
            else (MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER)
            if self.layer_type == MHSP_LAYER_TYPE_QSA
            else MHSP_PRESENCE_KV
        )
        if self.presence & ~allowed_presence:
            raise MongrelKVCodecError(
                f"MHSP layer {self.layer_id} of type {self.layer_type} has "
                f"forbidden presence bits 0x{self.presence:02x}"
            )
        if self.pool_stride <= 0:
            raise MongrelKVCodecError(
                f"MHSP layer {self.layer_id} pool_stride must be >= 1"
            )
        if (
            self.presence & MHSP_PRESENCE_INDEXER
        ) and self.pool_stride > MHSP_INDEXER_RING_ENTRIES:
            raise MongrelKVCodecError(
                f"MHSP layer {self.layer_id} indexer pool_stride {self.pool_stride} "
                f"exceeds ring capacity {MHSP_INDEXER_RING_ENTRIES}"
            )
        exp_pool = n_pos // self.pool_stride
        if self.n_pool != exp_pool:
            raise MongrelKVCodecError(
                f"MHSP layer {self.layer_id} n_pool {self.n_pool} != "
                f"n_pos // pool_stride ({exp_pool})"
            )

    def encode(self) -> bytes:
        return struct.pack(
            MHSP_LAYER_ROW_FMT,
            self.layer_id,
            self.layer_type,
            self.presence,
            self.pool_stride,
            self.n_pool,
            self.reserved,
        )


@dataclass(frozen=True, slots=True)
class Qwen4IndexerState:
    ring: np.ndarray
    pooled_keys: np.ndarray


@dataclass(frozen=True, slots=True)
class Qwen4GdnState:
    conv_state: np.ndarray | None
    state: np.ndarray | None
    raw_state_bytes: bytes | memoryview | None = None


@dataclass(frozen=True, slots=True)
class Qwen4LayerState:
    row: Qwen4LayerRow
    k_bytes: bytes | memoryview | None = None
    v_bytes: bytes | memoryview | None = None
    indexer: Qwen4IndexerState | None = None
    gdn: Qwen4GdnState | None = None


@dataclass(frozen=True, slots=True)
class Qwen4StatePage:
    envelope: HybridEnvelope
    header: Qwen4Header
    layers: tuple[Qwen4LayerState, ...]
    ple_conv: np.ndarray
    tok_hist: np.ndarray
    last_h_nextn: np.ndarray
    tensors_decoded: bool = True

    @property
    def recurrent_quant(self) -> HybridRecurrentQuant:
        return self.envelope.recurrent_quant

    def validate(
        self,
        *,
        validate_kv_numeric: bool = True,
        _validate_arrays_finite: bool = True,
        max_blob_bytes: int = MAX_HYBRID_PAGE_BYTES,
        max_decoded_bytes: int = MAX_HYBRID_PAGE_BYTES,
    ) -> None:
        max_blob_bytes = _validate_byte_limit(
            max_blob_bytes, HARD_MAX_MONGREL_KV_BLOB_BYTES, "max_blob_bytes"
        )
        max_decoded_bytes = _validate_byte_limit(
            max_decoded_bytes, HARD_MAX_MONGREL_KV_DECODED_BYTES, "max_decoded_bytes"
        )
        max_elem_bytes = max(max_blob_bytes, max_decoded_bytes)
        self.envelope.validate(max_blob_bytes=max_blob_bytes)
        if self.envelope.magic != MHSP_MAGIC:
            raise MongrelKVCodecError("MHSP page envelope magic is not MHSP")
        self.header.validate(max_bytes=max_elem_bytes)
        expected_rows = self.header.n_layers + self.header.has_mtp
        if len(self.layers) != expected_rows:
            raise MongrelKVCodecError(
                f"MHSP per-layer table has {len(self.layers)} rows, "
                f"expected n_layers + has_mtp = {expected_rows}"
            )
        n_pos = self.envelope.n_pos
        kv_bytes = self.header.kv_tensor_bytes(n_pos, max_bytes=max_blob_bytes)
        ring_el = self.header.indexer_ring_elements(max_bytes=max_elem_bytes)
        conv_el = self.header.gdn_conv_elements(max_bytes=max_elem_bytes)
        state_el = self.header.gdn_state_elements(max_bytes=max_elem_bytes)
        check_tensors = self.tensors_decoded

        qsa_rows = 0
        gdn_rows = 0
        mtp_rows = 0
        seen_ids: set[int] = set()
        for layer in self.layers:
            row = layer.row
            row.validate(n_pos)
            p = row.presence
            if p & MHSP_PRESENCE_INDEXER:
                if self.header.idx_hd <= 0:
                    raise MongrelKVCodecError(
                        f"MHSP layer {row.layer_id} sets MHSP_PRESENCE_INDEXER "
                        f"but header idx_hd={self.header.idx_hd} < 1"
                    )
                if row.pool_stride != self.header.idx_kpool:
                    raise MongrelKVCodecError(
                        f"MHSP layer {row.layer_id} indexer pool_stride "
                        f"{row.pool_stride} != header idx_kpool {self.header.idx_kpool}"
                    )
            if check_tensors:
                if bool(p & MHSP_PRESENCE_KV) != (layer.k_bytes is not None) or bool(
                    p & MHSP_PRESENCE_KV
                ) != (layer.v_bytes is not None):
                    raise MongrelKVCodecError(
                        f"MHSP layer {row.layer_id} KV presence mismatch"
                    )
                if layer.k_bytes is not None and layer.v_bytes is not None:
                    if len(layer.k_bytes) != kv_bytes or len(layer.v_bytes) != kv_bytes:
                        raise MongrelKVCodecError(
                            f"MHSP layer {row.layer_id} K/V byte length mismatch"
                        )
                    if validate_kv_numeric:
                        _validate_hybrid_kv_bytes_finite(
                            layer.k_bytes,
                            self.header.kv_type,
                            f"MHSP layer {row.layer_id} K",
                        )
                        _validate_hybrid_kv_bytes_finite(
                            layer.v_bytes,
                            self.header.kv_type,
                            f"MHSP layer {row.layer_id} V",
                        )
                if bool(p & MHSP_PRESENCE_INDEXER) != (layer.indexer is not None):
                    raise MongrelKVCodecError(
                        f"MHSP layer {row.layer_id} indexer presence mismatch"
                    )
                if layer.indexer is not None:
                    pooled_el = _checked_byte_len(
                        (row.n_pool, self.header.idx_hd),
                        "MHSP pooled indexer keys",
                        max_bytes=max_elem_bytes,
                    )
                    if (
                        layer.indexer.ring.size != ring_el
                        or layer.indexer.pooled_keys.size != pooled_el
                    ):
                        raise MongrelKVCodecError(
                            f"MHSP layer {row.layer_id} indexer shape mismatch"
                        )
                    if _validate_arrays_finite and (
                        not np.all(np.isfinite(layer.indexer.ring))
                        or not np.all(np.isfinite(layer.indexer.pooled_keys))
                    ):
                        raise MongrelKVCodecError(
                            f"MHSP layer {row.layer_id} indexer contains "
                            "non-finite value"
                        )
                has_gdn_any = bool(p & (MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV))
                if has_gdn_any != (layer.gdn is not None):
                    raise MongrelKVCodecError(
                        f"MHSP layer {row.layer_id} GDN presence mismatch"
                    )
                if layer.gdn is not None:
                    if bool(p & MHSP_PRESENCE_CONV) != (
                        layer.gdn.conv_state is not None
                    ) or bool(p & MHSP_PRESENCE_GDN) != (
                        layer.gdn.state is not None
                        or layer.gdn.raw_state_bytes is not None
                    ):
                        raise MongrelKVCodecError(
                            f"MHSP layer {row.layer_id} conv/state presence mismatch"
                        )
                    if layer.gdn.conv_state is not None:
                        if layer.gdn.conv_state.size != conv_el:
                            raise MongrelKVCodecError(
                                f"MHSP layer {row.layer_id} conv length mismatch"
                            )
                        if _validate_arrays_finite and not np.all(
                            np.isfinite(layer.gdn.conv_state)
                        ):
                            raise MongrelKVCodecError(
                                f"MHSP layer {row.layer_id} non-finite conv state"
                            )
                    if layer.gdn.state is not None:
                        if layer.gdn.state.size != state_el:
                            raise MongrelKVCodecError(
                                f"MHSP layer {row.layer_id} state length mismatch"
                            )
                        if _validate_arrays_finite and not np.all(
                            np.isfinite(layer.gdn.state)
                        ):
                            raise MongrelKVCodecError(
                                f"MHSP layer {row.layer_id} non-finite GDN state"
                            )
            if row.layer_type == MHSP_LAYER_TYPE_QSA:
                qsa_rows += 1
            elif row.layer_type == MHSP_LAYER_TYPE_GDN:
                gdn_rows += 1
            elif row.layer_type == MHSP_LAYER_TYPE_MTP:
                mtp_rows += 1
            if row.layer_type in (MHSP_LAYER_TYPE_QSA, MHSP_LAYER_TYPE_GDN):
                if row.layer_id >= self.header.n_layers:
                    raise MongrelKVCodecError(
                        f"MHSP layer {row.layer_id} >= n_layers {self.header.n_layers}"
                    )
                if row.layer_id in seen_ids:
                    raise MongrelKVCodecError(f"MHSP duplicate layer_id {row.layer_id}")
                seen_ids.add(row.layer_id)
            elif row.layer_id != self.header.n_layers:
                raise MongrelKVCodecError(
                    f"MHSP MTP layer_id {row.layer_id} != "
                    f"n_layers {self.header.n_layers}"
                )

        if qsa_rows != self.header.n_qsa:
            raise MongrelKVCodecError(
                f"MHSP QSA row count {qsa_rows} != n_qsa {self.header.n_qsa}"
            )
        if gdn_rows != self.header.n_gdn:
            raise MongrelKVCodecError(
                f"MHSP GDN row count {gdn_rows} != n_gdn {self.header.n_gdn}"
            )
        if mtp_rows != self.header.has_mtp:
            raise MongrelKVCodecError(
                f"MHSP MTP row count {mtp_rows} != has_mtp {self.header.has_mtp}"
            )
        if check_tensors:
            if self.ple_conv.size != self.header.ple_conv_elements(
                max_bytes=max_elem_bytes
            ):
                raise MongrelKVCodecError("MHSP PLE conv length mismatch")
            if _validate_arrays_finite and not np.all(np.isfinite(self.ple_conv)):
                raise MongrelKVCodecError("MHSP PLE conv contains non-finite values")
        if not isinstance(self.tok_hist, np.ndarray):
            raise MongrelKVCodecError("MHSP tok_hist must be an integer numpy array")
        if self.tok_hist.size != n_pos:
            raise MongrelKVCodecError(
                f"MHSP tok_hist length {self.tok_hist.size} != n_pos {n_pos}"
            )
        if self.tok_hist.dtype == np.bool_ or not np.issubdtype(
            self.tok_hist.dtype, np.integer
        ):
            raise MongrelKVCodecError(
                f"MHSP tok_hist dtype must be exact integer, got {self.tok_hist.dtype}"
            )
        max_tok = min(int(self.header.vocab), 0x80000000)
        tok_i64 = self.tok_hist.reshape(-1).astype(np.int64, copy=False)
        if np.any(tok_i64 < 0) or np.any(tok_i64 >= max_tok):
            raise MongrelKVCodecError(
                f"MHSP tok_hist contains token outside [0, {max_tok})"
            )
        computed_prefix = hashlib.sha256(
            np.ascontiguousarray(tok_i64, dtype="<u4").tobytes()
        ).digest()
        if not hmac.compare_digest(computed_prefix, self.envelope.prefix_token_sha256):
            raise MongrelKVCodecError(
                "MHSP envelope prefix_token_sha256 does not match "
                "SHA-256(le32(tok_hist))"
            )
        if check_tensors:
            if self.last_h_nextn.size != self.header.nextn_elements(
                max_bytes=max_elem_bytes
            ):
                raise MongrelKVCodecError("MHSP last_h_nextn length mismatch")
            if _validate_arrays_finite and not np.all(np.isfinite(self.last_h_nextn)):
                raise MongrelKVCodecError(
                    "MHSP last_h_nextn contains non-finite values"
                )

    def encode(
        self,
        quant: HybridRecurrentQuant = HybridRecurrentQuant.FP32,
        *,
        max_blob_bytes: int = MAX_HYBRID_PAGE_BYTES,
        max_decoded_bytes: int = MAX_HYBRID_PAGE_BYTES,
    ) -> bytes:
        max_blob_bytes = _validate_byte_limit(
            max_blob_bytes, HARD_MAX_MONGREL_KV_BLOB_BYTES, "max_blob_bytes"
        )
        max_decoded_bytes = _validate_byte_limit(
            max_decoded_bytes, HARD_MAX_MONGREL_KV_DECODED_BYTES, "max_decoded_bytes"
        )
        max_elem_bytes = max(max_blob_bytes, max_decoded_bytes)
        self.validate(
            max_blob_bytes=max_blob_bytes, max_decoded_bytes=max_decoded_bytes
        )
        family_header = self.header.encode(max_bytes=max_elem_bytes)
        header_bytes = HYBRID_ENVELOPE_BYTES + len(family_header)

        # Pre-validate aggregate wire AND fully materialized FP32 budgets BEFORE
        # allocating payload buffers (spec/SECURITY.md §3.1).
        n_pos = self.envelope.n_pos
        kv_wire_pair = _checked_byte_len(
            (2, self.header.kv_tensor_bytes(n_pos, max_bytes=max_blob_bytes)),
            "MHSP KV wire pair",
            max_bytes=max_blob_bytes,
        )
        kv_fp32_pair = _checked_byte_len(
            (2, self.header.kv_f32_bytes(n_pos, max_bytes=max_decoded_bytes)),
            "MHSP KV FP32 pair",
            max_bytes=max_decoded_bytes,
        )
        ring_b = _checked_byte_len(
            (self.header.indexer_ring_elements(max_bytes=max_elem_bytes), 4),
            "MHSP indexer ring bytes",
            max_bytes=max_elem_bytes,
        )
        conv_b = _checked_byte_len(
            (self.header.gdn_conv_elements(max_bytes=max_elem_bytes), 4),
            "MHSP GDN conv bytes",
            max_bytes=max_elem_bytes,
        )
        state_el = self.header.gdn_state_elements(max_bytes=max_elem_bytes)
        wire_state_b = quant.encoded_byte_len(
            state_el, "MHSP GDN state", max_bytes=max_blob_bytes
        )
        fp32_state_b = _checked_byte_len(
            (state_el, 4),
            "MHSP expanded FP32 GDN state",
            max_bytes=max_decoded_bytes,
        )
        ple_b = _checked_byte_len(
            (self.header.ple_conv_elements(max_bytes=max_elem_bytes), 4),
            "MHSP PLE conv bytes",
            max_bytes=max_elem_bytes,
        )
        tok_b = _checked_byte_len(
            (n_pos, 4), "MHSP tok_hist bytes", max_bytes=max_elem_bytes
        )
        nextn_b = _checked_byte_len(
            (self.header.nextn_elements(max_bytes=max_elem_bytes), 4),
            "MHSP last_h_nextn bytes",
            max_bytes=max_elem_bytes,
        )
        row_table_b = _checked_byte_len(
            (len(self.layers), MHSP_LAYER_ROW_BYTES),
            "MHSP layer rows",
            max_bytes=max_elem_bytes,
        )
        wire_body = 0
        expanded_body = 0
        for layer in self.layers:
            p = layer.row.presence
            if p & MHSP_PRESENCE_KV:
                wire_body += kv_wire_pair
                expanded_body += kv_fp32_pair
            if p & MHSP_PRESENCE_INDEXER:
                pool_b = _checked_byte_len(
                    (layer.row.n_pool, self.header.idx_hd, 4),
                    "MHSP pooled indexer bytes",
                    max_bytes=max_elem_bytes,
                )
                wire_body += ring_b + pool_b
                expanded_body += ring_b + pool_b
            if p & MHSP_PRESENCE_CONV:
                wire_body += conv_b
                expanded_body += conv_b
            if p & MHSP_PRESENCE_GDN:
                wire_body += wire_state_b
                expanded_body += fp32_state_b
        tail_b = ple_b + tok_b + nextn_b
        total = header_bytes + row_table_b + wire_body + tail_b
        if total > max_blob_bytes:
            raise MongrelKVCodecError(
                f"MHSP page {total} bytes exceeds {max_blob_bytes} ceiling"
            )
        expanded_total = header_bytes + row_table_b + expanded_body + tail_b
        if expanded_total > max_decoded_bytes:
            raise MongrelKVCodecError(
                f"MHSP expanded FP32 size {expanded_total} exceeds "
                f"{max_decoded_bytes} ceiling"
            )

        payload = bytearray()
        for layer in self.layers:
            payload.extend(layer.row.encode())
        for layer in self.layers:
            if layer.k_bytes is not None and layer.v_bytes is not None:
                payload.extend(layer.k_bytes)
                payload.extend(layer.v_bytes)
        for layer in self.layers:
            if layer.indexer is not None:
                payload.extend(
                    np.ascontiguousarray(layer.indexer.ring, dtype="<f4").tobytes()
                )
                payload.extend(
                    np.ascontiguousarray(
                        layer.indexer.pooled_keys, dtype="<f4"
                    ).tobytes()
                )
        for layer in self.layers:
            if layer.gdn is not None:
                if layer.gdn.conv_state is not None:
                    payload.extend(
                        np.ascontiguousarray(
                            layer.gdn.conv_state, dtype="<f4"
                        ).tobytes()
                    )
                if layer.gdn.state is not None:
                    payload.extend(
                        encode_recurrent_state(
                            layer.gdn.state, quant, what="MHSP GDN state"
                        )
                    )
        payload.extend(np.ascontiguousarray(self.ple_conv, dtype="<f4").tobytes())
        payload.extend(np.ascontiguousarray(self.tok_hist, dtype="<i4").tobytes())
        payload.extend(np.ascontiguousarray(self.last_h_nextn, dtype="<f4").tobytes())

        env = HybridEnvelope(
            magic=MHSP_MAGIC,
            version=quant.wire_version,
            flags=quant.wire_flags,
            header_bytes=header_bytes,
            payload_bytes=len(payload),
            n_pos=self.envelope.n_pos,
            tmax=self.envelope.tmax,
            model_fingerprint=self.envelope.model_fingerprint,
            tokenizer_fingerprint=self.envelope.tokenizer_fingerprint,
            adapter_fingerprint=self.envelope.adapter_fingerprint,
            prefix_token_sha256=self.envelope.prefix_token_sha256,
        )
        return (
            env.encode(max_blob_bytes=max_blob_bytes) + family_header + bytes(payload)
        )


def _validate_hybrid_kv_bytes_finite(
    raw: bytes | bytearray | memoryview, kv_type: HybridKvType, what: str
) -> None:
    """Reject NaN/Inf in hybrid F16 or Q8_0 K/V byte buffers (zero-copy)."""
    if not raw:
        return
    if kv_type is HybridKvType.F16:
        if len(raw) % 2 != 0:
            raise MongrelKVCodecError(f"{what}: odd F16 byte length {len(raw)}")
        bits = np.frombuffer(raw, dtype="<u2")
        if np.any((bits & np.uint16(0x7C00)) == np.uint16(0x7C00)):
            raise MongrelKVCodecError(f"{what}: contains non-finite FP16 value")
    elif kv_type is HybridKvType.Q8_0:
        q8_block_bytes = 34
        if len(raw) % q8_block_bytes != 0:
            raise MongrelKVCodecError(
                f"{what}: Q8_0 byte length {len(raw)} not a multiple of "
                f"{q8_block_bytes}"
            )
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, q8_block_bytes)
        # In LE IEEE-754 binary16, exponent bits 0x7C00 live exclusively in byte 1.
        if np.any((blocks[:, 1] & np.uint8(0x7C)) == np.uint8(0x7C)):
            raise MongrelKVCodecError(
                f"{what}: contains non-finite FP16 scale in Q8_0 block"
            )
    else:
        raise MongrelKVCodecError(f"{what}: unsupported hybrid kv_type {kv_type!r}")


def decode_mhsp(
    data: bytes | bytearray | memoryview,
    *,
    validate_numeric: bool = True,
    decode_tensors: bool = True,
    decode_recurrent_states: bool = True,
    max_blob_bytes: int = MAX_HYBRID_PAGE_BYTES,
    max_decoded_bytes: int = MAX_HYBRID_PAGE_BYTES,
) -> Qwen4StatePage:
    """Decode and validate an ``MHSP`` v1 or v2 page.

    When ``decode_tensors=False`` (scheduler admission fast path), validates
    envelope, header, layer table, exact payload framing, expanded ceiling,
    and ``tok_hist`` SHA-256 without running CPU FP32/int8 tensor
    dequantization (``decode_hybrid_int8_g32``).
    When ``decode_recurrent_states=False`` (worker GPU fast path), preserves
    raw quantized GDN state byte slices in ``gdn.raw_state_bytes`` so the
    worker can transfer and dequantize all layers directly on GPU.
    """
    max_blob_bytes = _validate_byte_limit(
        max_blob_bytes, HARD_MAX_MONGREL_KV_BLOB_BYTES, "max_blob_bytes"
    )
    max_decoded_bytes = _validate_byte_limit(
        max_decoded_bytes, HARD_MAX_MONGREL_KV_DECODED_BYTES, "max_decoded_bytes"
    )
    max_elem_bytes = max(max_blob_bytes, max_decoded_bytes)
    raw_mv = memoryview(data).cast("B")
    if len(raw_mv) < 4 or bytes(raw_mv[:4]) != MHSP_MAGIC:
        raise MongrelKVCodecError(
            f"Expected MHSP magic {MHSP_MAGIC!r}, got {bytes(raw_mv[:4])!r}"
        )
    env = HybridEnvelope.decode(raw_mv, max_blob_bytes=max_blob_bytes)
    quant = env.recurrent_quant
    family_header = raw_mv[HYBRID_ENVELOPE_BYTES : env.header_bytes]
    payload = raw_mv[env.header_bytes :]
    header = Qwen4Header.decode(family_header, max_bytes=max_elem_bytes)

    n_pos = env.n_pos
    kv_bytes = header.kv_tensor_bytes(n_pos, max_bytes=max_blob_bytes)
    kv_f32_bytes = header.kv_f32_bytes(n_pos, max_bytes=max_decoded_bytes)
    ring_el = header.indexer_ring_elements(max_bytes=max_elem_bytes)
    conv_el = header.gdn_conv_elements(max_bytes=max_elem_bytes)
    state_el = header.gdn_state_elements(max_bytes=max_elem_bytes)

    r = _HybridReader(payload, max_bytes=max_elem_bytes)
    expected_rows = header.n_layers + header.has_mtp
    max_rows = r.remaining // MHSP_LAYER_ROW_BYTES
    if expected_rows > max_rows:
        raise MongrelKVCodecError(
            f"MHSP declares {expected_rows} rows but only {max_rows} fit in payload"
        )
    rows: list[Qwen4LayerRow] = []
    for _ in range(expected_rows):
        row = Qwen4LayerRow(*r.unpack(MHSP_LAYER_ROW_FMT, "MHSP layer row"))
        row.validate(n_pos)
        if row.presence & MHSP_PRESENCE_INDEXER:
            if header.idx_hd <= 0:
                raise MongrelKVCodecError(
                    f"MHSP layer {row.layer_id} sets MHSP_PRESENCE_INDEXER "
                    f"but header idx_hd={header.idx_hd} < 1"
                )
            if row.pool_stride != header.idx_kpool:
                raise MongrelKVCodecError(
                    f"MHSP layer {row.layer_id} indexer pool_stride {row.pool_stride} "
                    f"!= header idx_kpool {header.idx_kpool}"
                )
        rows.append(row)

    ple_bytes = _checked_byte_len(
        (header.ple_conv_elements(max_bytes=max_elem_bytes), 4),
        "MHSP PLE conv bytes",
        max_bytes=max_elem_bytes,
    )
    tok_hist_bytes = _checked_byte_len(
        (n_pos, 4), "MHSP tok_hist bytes", max_bytes=max_elem_bytes
    )
    nextn_bytes = _checked_byte_len(
        (header.nextn_elements(max_bytes=max_elem_bytes), 4),
        "MHSP last_h_nextn bytes",
        max_bytes=max_elem_bytes,
    )

    expected_body = 0
    expanded_body = 0
    for row in rows:
        if row.presence & MHSP_PRESENCE_KV:
            pair = _checked_byte_len(
                (2, kv_bytes), "MHSP KV pair bytes", max_bytes=max_blob_bytes
            )
            pair_f32 = _checked_byte_len(
                (2, kv_f32_bytes),
                "MHSP materialized FP32 KV pair bytes",
                max_bytes=max_decoded_bytes,
            )
            expected_body += pair
            expanded_body += pair_f32
        if row.presence & MHSP_PRESENCE_INDEXER:
            rb = _checked_byte_len(
                (ring_el, 4), "MHSP indexer ring bytes", max_bytes=max_elem_bytes
            )
            pb = _checked_byte_len(
                (row.n_pool, header.idx_hd, 4),
                "MHSP pooled indexer bytes",
                max_bytes=max_elem_bytes,
            )
            expected_body += rb + pb
            expanded_body += rb + pb
        if row.presence & MHSP_PRESENCE_CONV:
            cb = _checked_byte_len(
                (conv_el, 4), "MHSP GDN conv bytes", max_bytes=max_elem_bytes
            )
            expected_body += cb
            expanded_body += cb
        if row.presence & MHSP_PRESENCE_GDN:
            sb = quant.encoded_byte_len(
                state_el, "MHSP GDN state bytes", max_bytes=max_blob_bytes
            )
            fp32_sb = _checked_byte_len(
                (state_el, 4),
                "MHSP FP32 GDN state bytes",
                max_bytes=max_decoded_bytes,
            )
            expected_body += sb
            expanded_body += fp32_sb

    expected_body += ple_bytes + tok_hist_bytes + nextn_bytes
    if expected_body != r.remaining:
        raise MongrelKVCodecError(
            f"MHSP payload body length {r.remaining} != expected {expected_body}"
        )
    expanded_total = (
        env.header_bytes
        + expected_rows * MHSP_LAYER_ROW_BYTES
        + expanded_body
        + ple_bytes
        + tok_hist_bytes
        + nextn_bytes
    )
    if expanded_total > max_decoded_bytes:
        raise MongrelKVCodecError(
            f"MHSP expanded FP32 size {expanded_total} exceeds "
            f"{max_decoded_bytes} ceiling"
        )

    if not decode_tensors:
        # O(1) skip over KV, indexer, GDN, and PLE payloads; read only tok_hist
        # to enforce prefix_token_sha256 provenance without CPU dequantization.
        r.skip(expected_body - tok_hist_bytes - nextn_bytes, "MHSP tensor payload")
        tok_raw = r.take(tok_hist_bytes, "MHSP tok_hist")
        tok_hist = np.frombuffer(tok_raw, dtype="<i4").copy()
        max_tok = min(int(header.vocab), 0x80000000)
        if np.any(tok_hist < 0) or np.any(tok_hist >= max_tok):
            raise MongrelKVCodecError(f"MHSP tok_hist token outside [0, {max_tok})")
        r.skip(nextn_bytes, "MHSP last_h_nextn")
        r.expect_end("MHSP payload")
        layers = tuple(Qwen4LayerState(row=rows[i]) for i in range(expected_rows))
        page = Qwen4StatePage(
            envelope=env,
            header=header,
            layers=layers,
            ple_conv=np.empty(0, dtype=np.float32),
            tok_hist=tok_hist,
            last_h_nextn=np.empty(0, dtype=np.float32),
            tensors_decoded=False,
        )
        page.validate(
            validate_kv_numeric=False,
            _validate_arrays_finite=False,
            max_blob_bytes=max_blob_bytes,
            max_decoded_bytes=max_decoded_bytes,
        )
        return page

    k_list: list[bytes | memoryview | None] = [None] * expected_rows
    v_list: list[bytes | memoryview | None] = [None] * expected_rows
    idx_list: list[Qwen4IndexerState | None] = [None] * expected_rows
    gdn_list: list[Qwen4GdnState | None] = [None] * expected_rows

    for i, row in enumerate(rows):
        if row.presence & MHSP_PRESENCE_KV:
            k_raw = r.take(kv_bytes, f"MHSP layer {i} K")
            v_raw = r.take(kv_bytes, f"MHSP layer {i} V")
            if validate_numeric:
                _validate_hybrid_kv_bytes_finite(
                    k_raw, header.kv_type, f"MHSP layer {i} K"
                )
                _validate_hybrid_kv_bytes_finite(
                    v_raw, header.kv_type, f"MHSP layer {i} V"
                )
            k_list[i] = k_raw
            v_list[i] = v_raw
    for i, row in enumerate(rows):
        if row.presence & MHSP_PRESENCE_INDEXER:
            ring = r.f32_array(ring_el, f"MHSP layer {i} indexer ring")
            pooled_el = _checked_byte_len(
                (row.n_pool, header.idx_hd),
                "MHSP pooled indexer keys",
                max_bytes=max_elem_bytes,
            )
            pooled = r.f32_array(pooled_el, f"MHSP layer {i} pooled keys")
            idx_list[i] = Qwen4IndexerState(ring=ring, pooled_keys=pooled)
    for i, row in enumerate(rows):
        if row.presence & (MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV):
            conv = (
                r.f32_array(conv_el, f"MHSP layer {i} GDN conv")
                if (row.presence & MHSP_PRESENCE_CONV)
                else None
            )
            if row.presence & MHSP_PRESENCE_GDN:
                if decode_recurrent_states:
                    state = r.recurrent_state_array(
                        state_el, quant, f"MHSP layer {i} GDN state"
                    )
                    raw_state = None
                else:
                    state = None
                    raw_state = r.take(
                        quant.encoded_byte_len(
                            state_el,
                            f"MHSP layer {i} GDN state",
                            max_bytes=max_blob_bytes,
                        ),
                        f"MHSP layer {i} GDN state",
                    )
            else:
                state = None
                raw_state = None
            gdn_list[i] = Qwen4GdnState(
                conv_state=conv, state=state, raw_state_bytes=raw_state
            )

    ple_conv = r.f32_array(
        header.ple_conv_elements(max_bytes=max_elem_bytes), "MHSP PLE conv"
    )
    tok_raw = r.take(tok_hist_bytes, "MHSP tok_hist")
    tok_hist = np.frombuffer(tok_raw, dtype="<i4").copy()
    max_tok = min(int(header.vocab), 0x80000000)
    if np.any(tok_hist < 0) or np.any(tok_hist >= max_tok):
        raise MongrelKVCodecError(f"MHSP tok_hist token outside [0, {max_tok})")
    last_h_nextn = r.f32_array(
        header.nextn_elements(max_bytes=max_elem_bytes), "MHSP last_h_nextn"
    )
    r.expect_end("MHSP payload")

    layers = tuple(
        Qwen4LayerState(
            row=rows[i],
            k_bytes=k_list[i],
            v_bytes=v_list[i],
            indexer=idx_list[i],
            gdn=gdn_list[i],
        )
        for i in range(expected_rows)
    )
    page = Qwen4StatePage(
        envelope=env,
        header=header,
        layers=layers,
        ple_conv=ple_conv,
        tok_hist=tok_hist,
        last_h_nextn=last_h_nextn,
    )
    # KV bytes and FP32/recurrent arrays were already validated in-line above;
    # run structural, row-count, presence, and tok_hist SHA-256 checks once.
    page.validate(
        validate_kv_numeric=False,
        _validate_arrays_finite=False,
        max_blob_bytes=max_blob_bytes,
        max_decoded_bytes=max_decoded_bytes,
    )
    return page


# ---------------------------------------------------------------------------
# Cascade 3 CHSP v1 / v2 codec (canonical parity with spec/CHSP-v2.md)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CascadeHeader:
    hidden: int
    n_mamba: int
    n_attn: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    rope_dim: int
    ssm_conv_kernel: int
    ssm_inner_size: int
    ssm_n_groups: int
    ssm_state_size: int
    ssm_n_heads: int
    ssm_head_dim: int
    kv_type: HybridKvType
    last_hidden_valid: int
    position_contract: bytes
    layer_pattern: bytes

    @property
    def conv_dim(self) -> int:
        return self.ssm_inner_size + 2 * self.ssm_n_groups * self.ssm_state_size

    def conv_elements(self, *, max_bytes: int = MAX_HYBRID_PAGE_BYTES) -> int:
        if self.ssm_conv_kernel == 0:
            raise MongrelKVCodecError("CHSP ssm_conv_kernel must be >= 1")
        return _checked_byte_len(
            (self.ssm_conv_kernel - 1, self.conv_dim),
            "CHSP conv elements",
            max_bytes=max_bytes,
        )

    def ssm_elements(self, *, max_bytes: int = MAX_HYBRID_PAGE_BYTES) -> int:
        return _checked_byte_len(
            (self.ssm_n_heads, self.ssm_head_dim, self.ssm_state_size),
            "CHSP SSM elements",
            max_bytes=max_bytes,
        )

    def attn_tensor_bytes(
        self, n_pos: int, *, max_bytes: int = MAX_HYBRID_PAGE_BYTES
    ) -> int:
        return _checked_byte_len(
            (
                n_pos,
                self.n_kv_heads,
                self.kv_type.head_bytes(
                    self.head_dim, family="CHSP", max_bytes=max_bytes
                ),
            ),
            "CHSP attention tensor bytes",
            max_bytes=max_bytes,
        )

    def attn_f32_tensor_bytes(
        self, n_pos: int, *, max_bytes: int = MAX_HYBRID_PAGE_BYTES
    ) -> int:
        return _checked_byte_len(
            (n_pos, self.n_kv_heads, self.head_dim, 4),
            "CHSP materialized FP32 attention tensor bytes",
            max_bytes=max_bytes,
        )

    def validate(self, *, max_bytes: int = MAX_HYBRID_PAGE_BYTES) -> None:
        if self.last_hidden_valid != 1:
            raise MongrelKVCodecError(
                f"CHSP last_hidden_valid must be 1 (got {self.last_hidden_valid})"
            )
        if self.hidden == 0 or self.head_dim == 0 or self.n_kv_heads == 0:
            raise MongrelKVCodecError(
                "CHSP hidden, head_dim, and n_kv_heads must be >= 1"
            )
        if (
            self.n_mamba < 0
            or self.n_attn < 0
            or self.n_mamba > CHSP_MAX_LAYERS
            or self.n_attn > CHSP_MAX_LAYERS
        ):
            raise MongrelKVCodecError(
                f"CHSP layer counts (n_mamba={self.n_mamba}, n_attn={self.n_attn}) "
                f"exceed limit {CHSP_MAX_LAYERS}"
            )
        if self.rope_dim < 0 or (
            self.rope_dim != 0
            and (self.rope_dim % 2 != 0 or self.rope_dim > self.head_dim)
        ):
            raise MongrelKVCodecError(
                f"CHSP non-zero rope_dim ({self.rope_dim}) must be even and "
                f"<= head_dim ({self.head_dim})"
            )
        if self.n_mamba > 0:
            if (
                self.ssm_n_heads <= 0
                or self.ssm_head_dim <= 0
                or self.ssm_state_size <= 0
            ):
                raise MongrelKVCodecError(
                    "CHSP with n_mamba > 0 requires ssm_n_heads, ssm_head_dim, "
                    "and ssm_state_size >= 1"
                )
            if self.ssm_inner_size != self.ssm_n_heads * self.ssm_head_dim:
                raise MongrelKVCodecError(
                    f"CHSP ssm_inner_size ({self.ssm_inner_size}) != "
                    f"ssm_n_heads * ssm_head_dim "
                    f"({self.ssm_n_heads * self.ssm_head_dim})"
                )
        if len(self.position_contract) > 0xFFFF or len(self.layer_pattern) > 0xFFFF:
            raise MongrelKVCodecError(
                "CHSP position_contract or layer_pattern exceeds u16 length"
            )
        if any(b < 0x20 or b > 0x7E for b in self.position_contract):
            raise MongrelKVCodecError(
                "CHSP position_contract must contain printable ASCII bytes only"
            )
        if self.layer_pattern:
            pat_mamba = 0
            pat_attn = 0
            for b in self.layer_pattern:
                if b == ord("M"):
                    pat_mamba += 1
                elif b in (ord("A"), ord("*")):
                    pat_attn += 1
                elif b in (ord("E"), ord("-")):
                    continue
                else:
                    raise MongrelKVCodecError(
                        f"CHSP layer_pattern contains unsupported byte 0x{b:02x}"
                    )
            if pat_mamba != self.n_mamba or pat_attn != self.n_attn:
                raise MongrelKVCodecError(
                    f"CHSP layer_pattern declares ({pat_mamba} Mamba, {pat_attn} "
                    f"Attn) != header ({self.n_mamba}, {self.n_attn})"
                )
        self.kv_type.head_bytes(self.head_dim, family="CHSP", max_bytes=max_bytes)
        self.conv_elements(max_bytes=max_bytes)
        self.ssm_elements(max_bytes=max_bytes)

    def encode(self, *, max_bytes: int = MAX_HYBRID_PAGE_BYTES) -> bytes:
        self.validate(max_bytes=max_bytes)
        fixed = struct.pack(
            CHSP_FIXED_HEADER_FMT,
            self.hidden,
            self.n_mamba,
            self.n_attn,
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
            self.rope_dim,
            self.ssm_conv_kernel,
            self.ssm_inner_size,
            self.ssm_n_groups,
            self.ssm_state_size,
            self.ssm_n_heads,
            self.ssm_head_dim,
            self.kv_type.value,
            self.last_hidden_valid,
            len(self.position_contract),
            len(self.layer_pattern),
        )
        return fixed + self.position_contract + self.layer_pattern

    @classmethod
    def decode(
        cls,
        data: bytes | bytearray | memoryview,
        *,
        max_bytes: int = MAX_HYBRID_PAGE_BYTES,
    ) -> CascadeHeader:
        r = _HybridReader(data)
        unpacked = r.unpack(CHSP_FIXED_HEADER_FMT, "CHSP family header")
        kv_type = HybridKvType.from_u8(unpacked[13], family="CHSP")
        contract = bytes(r.take(unpacked[15], "CHSP position_contract"))
        pattern = bytes(r.take(unpacked[16], "CHSP layer_pattern"))
        r.expect_end("CHSP family header")
        hdr = cls(
            hidden=unpacked[0],
            n_mamba=unpacked[1],
            n_attn=unpacked[2],
            n_heads=unpacked[3],
            n_kv_heads=unpacked[4],
            head_dim=unpacked[5],
            rope_dim=unpacked[6],
            ssm_conv_kernel=unpacked[7],
            ssm_inner_size=unpacked[8],
            ssm_n_groups=unpacked[9],
            ssm_state_size=unpacked[10],
            ssm_n_heads=unpacked[11],
            ssm_head_dim=unpacked[12],
            kv_type=kv_type,
            last_hidden_valid=unpacked[14],
            position_contract=contract,
            layer_pattern=pattern,
        )
        hdr.validate(max_bytes=max_bytes)
        return hdr


@dataclass(frozen=True, slots=True)
class CascadeMambaLayer:
    conv_state: np.ndarray
    ssm_state: np.ndarray | None
    raw_state_bytes: bytes | memoryview | None = None


@dataclass(frozen=True, slots=True)
class CascadeAttnLayer:
    k_bytes: bytes | memoryview
    v_bytes: bytes | memoryview


@dataclass(frozen=True, slots=True)
class CascadeStatePage:
    envelope: HybridEnvelope
    header: CascadeHeader
    mamba_layers: tuple[CascadeMambaLayer, ...]
    attn_layers: tuple[CascadeAttnLayer, ...]
    last_hidden: np.ndarray
    tensors_decoded: bool = True

    @property
    def recurrent_quant(self) -> HybridRecurrentQuant:
        return self.envelope.recurrent_quant

    def validate(
        self,
        *,
        validate_kv_numeric: bool = True,
        _validate_arrays_finite: bool = True,
        max_blob_bytes: int = MAX_HYBRID_PAGE_BYTES,
        max_decoded_bytes: int = MAX_HYBRID_PAGE_BYTES,
    ) -> None:
        max_blob_bytes = _validate_byte_limit(
            max_blob_bytes, HARD_MAX_MONGREL_KV_BLOB_BYTES, "max_blob_bytes"
        )
        max_decoded_bytes = _validate_byte_limit(
            max_decoded_bytes, HARD_MAX_MONGREL_KV_DECODED_BYTES, "max_decoded_bytes"
        )
        max_elem_bytes = max(max_blob_bytes, max_decoded_bytes)
        self.envelope.validate(max_blob_bytes=max_blob_bytes)
        if self.envelope.magic != CHSP_MAGIC:
            raise MongrelKVCodecError("CHSP page envelope magic is not CHSP")
        self.header.validate(max_bytes=max_elem_bytes)
        if not self.tensors_decoded:
            return
        if len(self.mamba_layers) != self.header.n_mamba:
            raise MongrelKVCodecError(
                f"CHSP mamba layer count {len(self.mamba_layers)} "
                f"!= n_mamba {self.header.n_mamba}"
            )
        if len(self.attn_layers) != self.header.n_attn:
            raise MongrelKVCodecError(
                f"CHSP attn layer count {len(self.attn_layers)} "
                f"!= n_attn {self.header.n_attn}"
            )
        conv_el = self.header.conv_elements(max_bytes=max_elem_bytes)
        ssm_el = self.header.ssm_elements(max_bytes=max_elem_bytes)
        for idx, layer in enumerate(self.mamba_layers):
            if layer.conv_state.size != conv_el:
                raise MongrelKVCodecError(
                    f"CHSP mamba layer {idx} conv length mismatch"
                )
            if layer.ssm_state is not None:
                if layer.ssm_state.size != ssm_el:
                    raise MongrelKVCodecError(
                        f"CHSP mamba layer {idx} ssm length mismatch"
                    )
            elif layer.raw_state_bytes is None:
                raise MongrelKVCodecError(f"CHSP mamba layer {idx} missing ssm state")
            if _validate_arrays_finite and (
                not np.all(np.isfinite(layer.conv_state))
                or (
                    layer.ssm_state is not None
                    and not np.all(np.isfinite(layer.ssm_state))
                )
            ):
                raise MongrelKVCodecError(
                    f"CHSP mamba layer {idx} contains non-finite values"
                )
        tensor_bytes = self.header.attn_tensor_bytes(
            self.envelope.n_pos, max_bytes=max_blob_bytes
        )
        for idx, attn in enumerate(self.attn_layers):
            if len(attn.k_bytes) != tensor_bytes or len(attn.v_bytes) != tensor_bytes:
                raise MongrelKVCodecError(
                    f"CHSP attention layer {idx} K/V byte length mismatch"
                )
            if validate_kv_numeric:
                _validate_hybrid_kv_bytes_finite(
                    attn.k_bytes,
                    self.header.kv_type,
                    f"CHSP attn layer {idx} K",
                )
                _validate_hybrid_kv_bytes_finite(
                    attn.v_bytes,
                    self.header.kv_type,
                    f"CHSP attn layer {idx} V",
                )
        if self.last_hidden.size != self.header.hidden:
            raise MongrelKVCodecError("CHSP last_hidden length mismatch")
        if _validate_arrays_finite and not np.all(np.isfinite(self.last_hidden)):
            raise MongrelKVCodecError("CHSP last_hidden contains non-finite values")

    def encode(
        self,
        quant: HybridRecurrentQuant = HybridRecurrentQuant.FP32,
        *,
        max_blob_bytes: int = MAX_HYBRID_PAGE_BYTES,
        max_decoded_bytes: int = MAX_HYBRID_PAGE_BYTES,
    ) -> bytes:
        max_blob_bytes = _validate_byte_limit(
            max_blob_bytes, HARD_MAX_MONGREL_KV_BLOB_BYTES, "max_blob_bytes"
        )
        max_decoded_bytes = _validate_byte_limit(
            max_decoded_bytes, HARD_MAX_MONGREL_KV_DECODED_BYTES, "max_decoded_bytes"
        )
        max_elem_bytes = max(max_blob_bytes, max_decoded_bytes)
        self.validate(
            max_blob_bytes=max_blob_bytes, max_decoded_bytes=max_decoded_bytes
        )
        family_header = self.header.encode(max_bytes=max_elem_bytes)
        header_bytes = HYBRID_ENVELOPE_BYTES + len(family_header)

        # Pre-validate aggregate wire AND fully materialized FP32 budgets BEFORE
        # allocating payload buffers (spec/SECURITY.md §3.1).
        conv_el = self.header.conv_elements(max_bytes=max_elem_bytes)
        ssm_el = self.header.ssm_elements(max_bytes=max_elem_bytes)
        conv_bytes = _checked_byte_len(
            (conv_el, 4), "CHSP conv bytes", max_bytes=max_elem_bytes
        )
        ssm_bytes = quant.encoded_byte_len(
            ssm_el, "CHSP SSM state bytes", max_bytes=max_blob_bytes
        )
        total_mamba_wire = _checked_byte_len(
            (self.header.n_mamba, conv_bytes + ssm_bytes),
            "CHSP total mamba wire",
            max_bytes=max_blob_bytes,
        )
        total_attn_wire = _checked_byte_len(
            (
                self.header.n_attn,
                2,
                self.header.attn_tensor_bytes(
                    self.envelope.n_pos, max_bytes=max_blob_bytes
                ),
            ),
            "CHSP total attn wire",
            max_bytes=max_blob_bytes,
        )
        last_hidden_bytes = _checked_byte_len(
            (self.header.hidden, 4), "CHSP last_hidden", max_bytes=max_elem_bytes
        )
        total = header_bytes + total_mamba_wire + total_attn_wire + last_hidden_bytes
        if total > max_blob_bytes:
            raise MongrelKVCodecError(
                f"CHSP page {total} bytes exceeds {max_blob_bytes} ceiling"
            )
        expanded_mamba_layer = _checked_byte_len(
            (conv_el + ssm_el, 4),
            "CHSP expanded mamba layer",
            max_bytes=max_decoded_bytes,
        )
        expanded_total = (
            header_bytes
            + _checked_byte_len(
                (self.header.n_mamba, expanded_mamba_layer),
                "CHSP expanded mamba",
                max_bytes=max_decoded_bytes,
            )
            + _checked_byte_len(
                (
                    self.header.n_attn,
                    2,
                    self.header.attn_f32_tensor_bytes(
                        self.envelope.n_pos, max_bytes=max_decoded_bytes
                    ),
                ),
                "CHSP materialized FP32 attn",
                max_bytes=max_decoded_bytes,
            )
            + last_hidden_bytes
        )
        if expanded_total > max_decoded_bytes:
            raise MongrelKVCodecError(
                f"CHSP expanded FP32 size {expanded_total} exceeds "
                f"{max_decoded_bytes} ceiling"
            )

        payload = bytearray()
        for layer in self.mamba_layers:
            payload.extend(
                np.ascontiguousarray(layer.conv_state, dtype="<f4").tobytes()
            )
            payload.extend(
                encode_recurrent_state(layer.ssm_state, quant, what="CHSP SSM state")
            )
        for attn in self.attn_layers:
            payload.extend(attn.k_bytes)
            payload.extend(attn.v_bytes)
        payload.extend(np.ascontiguousarray(self.last_hidden, dtype="<f4").tobytes())

        env = HybridEnvelope(
            magic=CHSP_MAGIC,
            version=quant.wire_version,
            flags=quant.wire_flags,
            header_bytes=header_bytes,
            payload_bytes=len(payload),
            n_pos=self.envelope.n_pos,
            tmax=self.envelope.tmax,
            model_fingerprint=self.envelope.model_fingerprint,
            tokenizer_fingerprint=self.envelope.tokenizer_fingerprint,
            adapter_fingerprint=self.envelope.adapter_fingerprint,
            prefix_token_sha256=self.envelope.prefix_token_sha256,
        )
        return (
            env.encode(max_blob_bytes=max_blob_bytes) + family_header + bytes(payload)
        )


def decode_chsp(
    data: bytes | bytearray | memoryview,
    *,
    validate_numeric: bool = True,
    decode_tensors: bool = True,
    decode_recurrent_states: bool = True,
    max_blob_bytes: int = MAX_HYBRID_PAGE_BYTES,
    max_decoded_bytes: int = MAX_HYBRID_PAGE_BYTES,
) -> CascadeStatePage:
    """Decode and validate a ``CHSP`` v1 or v2 page.

    When ``decode_tensors=False`` (scheduler admission fast path), validates
    envelope, header, layer pattern, exact payload framing, and expanded
    ceiling without running CPU FP32/int8 tensor dequantization.
    When ``decode_recurrent_states=False`` (worker GPU fast path), preserves
    raw quantized SSM byte slices in ``raw_state_bytes`` for batched GPU
    dequantization.
    """
    max_blob_bytes = _validate_byte_limit(
        max_blob_bytes, HARD_MAX_MONGREL_KV_BLOB_BYTES, "max_blob_bytes"
    )
    max_decoded_bytes = _validate_byte_limit(
        max_decoded_bytes, HARD_MAX_MONGREL_KV_DECODED_BYTES, "max_decoded_bytes"
    )
    max_elem_bytes = max(max_blob_bytes, max_decoded_bytes)
    raw_mv = memoryview(data).cast("B")
    if len(raw_mv) < 4 or bytes(raw_mv[:4]) != CHSP_MAGIC:
        raise MongrelKVCodecError(
            f"Expected CHSP magic {CHSP_MAGIC!r}, got {bytes(raw_mv[:4])!r}"
        )
    env = HybridEnvelope.decode(raw_mv, max_blob_bytes=max_blob_bytes)
    quant = env.recurrent_quant
    family_header = raw_mv[HYBRID_ENVELOPE_BYTES : env.header_bytes]
    payload = raw_mv[env.header_bytes :]
    header = CascadeHeader.decode(family_header, max_bytes=max_elem_bytes)

    conv_el = header.conv_elements(max_bytes=max_elem_bytes)
    ssm_el = header.ssm_elements(max_bytes=max_elem_bytes)
    tensor_bytes = header.attn_tensor_bytes(env.n_pos, max_bytes=max_blob_bytes)

    conv_bytes = _checked_byte_len(
        (conv_el, 4), "CHSP conv bytes", max_bytes=max_elem_bytes
    )
    ssm_bytes = quant.encoded_byte_len(
        ssm_el, "CHSP SSM bytes", max_bytes=max_blob_bytes
    )
    mamba_layer_bytes = conv_bytes + ssm_bytes
    total_mamba_bytes = _checked_byte_len(
        (header.n_mamba, mamba_layer_bytes),
        "CHSP total mamba bytes",
        max_bytes=max_blob_bytes,
    )
    total_attn_bytes = _checked_byte_len(
        (header.n_attn, 2, tensor_bytes),
        "CHSP total attn bytes",
        max_bytes=max_blob_bytes,
    )
    last_hidden_bytes = _checked_byte_len(
        (header.hidden, 4), "CHSP last_hidden bytes", max_bytes=max_elem_bytes
    )
    expected_payload = total_mamba_bytes + total_attn_bytes + last_hidden_bytes
    if expected_payload != len(payload):
        raise MongrelKVCodecError(
            f"CHSP payload length {len(payload)} does not match header geometry "
            f"({expected_payload} bytes expected)"
        )

    expanded_mamba_layer = _checked_byte_len(
        (conv_el + ssm_el, 4),
        "CHSP expanded FP32 mamba layer",
        max_bytes=max_decoded_bytes,
    )
    expanded_attn_bytes = _checked_byte_len(
        (
            header.n_attn,
            2,
            header.attn_f32_tensor_bytes(env.n_pos, max_bytes=max_decoded_bytes),
        ),
        "CHSP materialized FP32 attn bytes",
        max_bytes=max_decoded_bytes,
    )
    expanded_total = (
        env.header_bytes
        + _checked_byte_len(
            (header.n_mamba, expanded_mamba_layer),
            "CHSP expanded FP32 mamba",
            max_bytes=max_decoded_bytes,
        )
        + expanded_attn_bytes
        + last_hidden_bytes
    )
    if expanded_total > max_decoded_bytes:
        raise MongrelKVCodecError(
            f"CHSP expanded FP32 size {expanded_total} exceeds "
            f"{max_decoded_bytes} ceiling"
        )

    if not decode_tensors:
        page = CascadeStatePage(
            envelope=env,
            header=header,
            mamba_layers=(),
            attn_layers=(),
            last_hidden=np.empty(0, dtype=np.float32),
            tensors_decoded=False,
        )
        page.validate(
            validate_kv_numeric=False,
            _validate_arrays_finite=False,
            max_blob_bytes=max_blob_bytes,
            max_decoded_bytes=max_decoded_bytes,
        )
        return page

    r = _HybridReader(payload, max_bytes=max_elem_bytes)
    mamba_layers: list[CascadeMambaLayer] = []
    for idx in range(header.n_mamba):
        conv_state = r.f32_array(conv_el, f"CHSP mamba layer {idx} conv")
        if decode_recurrent_states:
            ssm_state: np.ndarray | None = r.recurrent_state_array(
                ssm_el, quant, f"CHSP mamba layer {idx} ssm"
            )
            raw_ssm: bytes | memoryview | None = None
        else:
            ssm_state = None
            raw_ssm = r.take(ssm_bytes, f"CHSP mamba layer {idx} ssm")
        mamba_layers.append(
            CascadeMambaLayer(
                conv_state=conv_state, ssm_state=ssm_state, raw_state_bytes=raw_ssm
            )
        )
    attn_layers: list[CascadeAttnLayer] = []
    for idx in range(header.n_attn):
        k_bytes = r.take(tensor_bytes, f"CHSP attn layer {idx} K")
        v_bytes = r.take(tensor_bytes, f"CHSP attn layer {idx} V")
        if validate_numeric:
            _validate_hybrid_kv_bytes_finite(
                k_bytes, header.kv_type, f"CHSP attn layer {idx} K"
            )
            _validate_hybrid_kv_bytes_finite(
                v_bytes, header.kv_type, f"CHSP attn layer {idx} V"
            )
        attn_layers.append(CascadeAttnLayer(k_bytes=k_bytes, v_bytes=v_bytes))
    last_hidden = r.f32_array(header.hidden, "CHSP last_hidden")
    r.expect_end("CHSP payload")

    page = CascadeStatePage(
        envelope=env,
        header=header,
        mamba_layers=tuple(mamba_layers),
        attn_layers=tuple(attn_layers),
        last_hidden=last_hidden,
    )
    # KV bytes and FP32/recurrent arrays were already validated in-line above;
    # run structural checks once without repeating numeric scans.
    page.validate(
        validate_kv_numeric=False,
        _validate_arrays_finite=False,
        max_blob_bytes=max_blob_bytes,
        max_decoded_bytes=max_decoded_bytes,
    )
    return page


# ---------------------------------------------------------------------------
# Unified dispatch & manifest/security validation
# ---------------------------------------------------------------------------

ParsedMongrelPage = MkkvPage | Qwen4StatePage | CascadeStatePage


def detect_page_magic(data: bytes | bytearray | memoryview) -> bytes:
    if len(data) < 4:
        raise MongrelKVCodecError(
            f"MongrelKV page truncated before 4-byte magic ({len(data)} bytes)"
        )
    magic = bytes(data[:4])
    if magic not in (MONGREL_KV_MAGIC, MHSP_MAGIC, CHSP_MAGIC):
        raise MongrelKVCodecError(
            f"Unknown MongrelKV page magic {magic!r} (expected MKKV, MHSP, or CHSP)"
        )
    return magic


def decode_any_page(
    data: bytes | bytearray | memoryview,
    *,
    strict_bolt_geometry: bool = False,
    validate_numeric: bool = True,
    decode_tensors: bool = True,
    decode_recurrent_states: bool = True,
    max_blob_bytes: int = MAX_MONGREL_KV_BLOB_BYTES,
    max_decoded_bytes: int = MAX_MONGREL_KV_DECODED_BYTES,
) -> ParsedMongrelPage:
    """Dispatch and strictly decode an ``MKKV``, ``MHSP``, or ``CHSP`` binary page."""
    magic = detect_page_magic(data)
    if magic == MONGREL_KV_MAGIC:
        return decode_mkkv(
            data,
            strict_bolt_geometry=strict_bolt_geometry,
            validate_numeric=validate_numeric if decode_tensors else False,
            max_blob_bytes=max_blob_bytes,
            max_decoded_bytes=max_decoded_bytes,
        )
    if magic == MHSP_MAGIC:
        return decode_mhsp(
            data,
            validate_numeric=validate_numeric,
            decode_tensors=decode_tensors,
            decode_recurrent_states=decode_recurrent_states,
            max_blob_bytes=max_blob_bytes,
            max_decoded_bytes=max_decoded_bytes,
        )
    return decode_chsp(
        data,
        validate_numeric=validate_numeric,
        decode_tensors=decode_tensors,
        decode_recurrent_states=decode_recurrent_states,
        max_blob_bytes=max_blob_bytes,
        max_decoded_bytes=max_decoded_bytes,
    )


def decode_any_page_metadata(
    data: bytes | bytearray | memoryview,
    *,
    strict_bolt_geometry: bool = False,
    max_blob_bytes: int = MAX_MONGREL_KV_BLOB_BYTES,
    max_decoded_bytes: int = MAX_MONGREL_KV_DECODED_BYTES,
) -> ParsedMongrelPage:
    """Header/framing/tok_hist-only decode for scheduler admission (zero CPU
    FP32/int8 tensor dequantization)."""
    return decode_any_page(
        data,
        strict_bolt_geometry=strict_bolt_geometry,
        validate_numeric=False,
        decode_tensors=False,
        max_blob_bytes=max_blob_bytes,
        max_decoded_bytes=max_decoded_bytes,
    )


@dataclass(frozen=True, slots=True)
class PageSecurityPolicy:
    """Fail-closed verification policy applied to every loaded MongrelKV page."""

    expected_model_fingerprint: str | bytes | None = None
    expected_tokenizer_fingerprint: str | bytes | None = None
    expected_adapter_fingerprint: str | bytes | None = None
    expected_base_fingerprint: str | None = None
    expected_is_oscar_rv_folded: bool | None = None
    expected_system_prompt_sha256: str | None = None
    expected_prefix_token_sha256: str | bytes | None = None
    expected_crc32: int | str | None = None
    expected_sha256: str | None = None
    manifest_hmac_key: bytes | None = field(default=None, repr=False)
    require_system_prompt_sha256: bool = False
    require_base_fingerprint: bool = False
    require_checksum: bool = False
    require_complete_hybrid_contract: bool = False
    expected_principal_scope: tuple[int, int] | None = None
    min_policy_generation: int | None = None
    min_transaction_generation: int | None = None
    current_unix_ts: int | None = None


def verify_page_security(
    blob: bytes | bytearray | memoryview,
    page: ParsedMongrelPage,
    policy: PageSecurityPolicy,
    *,
    manifest: Mapping[str, Any] | None = None,
    raw_sidecar_bytes: bytes | bytearray | memoryview | None = None,
    request_system_prompt_sha256: str | None = None,
    request_base_fingerprint: str | None = None,
    request_crc32: int | str | None = None,
    request_sha256: str | None = None,
    effective_system_prompt: str | None = None,
    precomputed_sha256: str | None = None,
    precomputed_crc32: int | None = None,
) -> None:
    """Enforce checksums (CRC32/SHA-256), closed-schema manifest HMAC,
    ``system_prompt_sha256``, nested ``base_fingerprint``, authorization scope,
    and model/tokenizer/adapter/prefix fingerprints (``spec/SECURITY.md``)."""
    checked_any_integrity = False

    # 1. Explicit CRC32 checks (policy or request) — compute CRC32 at most once.
    actual_crc: int | None = precomputed_crc32
    for crc_val in (policy.expected_crc32, request_crc32):
        if crc_val is not None:
            expected_c = parse_crc32(crc_val)
            if actual_crc is None:
                actual_crc = compute_crc32(blob)
            if not hmac.compare_digest(
                format_crc32_hex(actual_crc), format_crc32_hex(expected_c)
            ):
                raise MongrelKVSecurityError(
                    f"MongrelKV CRC32 mismatch: got 0x{actual_crc:08x}, "
                    f"expected 0x{expected_c:08x}"
                )
            checked_any_integrity = True

    # 2. Explicit SHA-256 checks (policy or request) — compute SHA-256 at most once.
    actual_sha: str | None = precomputed_sha256
    for label, sha_val in (
        ("policy", policy.expected_sha256),
        ("request", request_sha256),
    ):
        if sha_val is not None:
            if not isinstance(sha_val, str) or not _SHA256_HEX_RE.match(
                sha_val.strip()
            ):
                raise MongrelKVSecurityError(
                    f"Invalid {label} SHA-256 hex digest: {sha_val!r}"
                )
            if actual_sha is None:
                actual_sha = compute_sha256_hex(blob)
            if not hmac.compare_digest(actual_sha, sha_val.strip().lower()):
                raise MongrelKVSecurityError(f"MongrelKV {label} SHA-256 mismatch")
            checked_any_integrity = True

    # 3. Manifest presence, closed-schema validation, HMAC, & combined checksum
    need_manifest_auth = (
        policy.manifest_hmac_key is not None
        or policy.expected_principal_scope is not None
        or policy.min_policy_generation is not None
        or policy.min_transaction_generation is not None
        or policy.current_unix_ts is not None
    )
    if need_manifest_auth and manifest is None:
        raise MongrelKVSecurityError(
            "Manifest required by security policy (HMAC / authorization) but "
            "absent (fail closed)"
        )

    if manifest is not None:
        validate_closed_manifest_schema(manifest)
        if policy.manifest_hmac_key is not None:
            verify_manifest_hmac(manifest, policy.manifest_hmac_key)

        et = manifest.get("enable_thinking")
        if et is not None and (not isinstance(et, bool) or et is not False):
            raise MongrelKVSecurityError(
                f"Manifest enable_thinking={et!r} is rejected (fail closed)"
            )

        content_hash = manifest.get("content_hash", "")
        combined_exp = manifest.get("checksum", "")
        has_ch = isinstance(content_hash, str) and bool(content_hash.strip())
        has_chk = isinstance(combined_exp, str) and bool(combined_exp.strip())

        if policy.manifest_hmac_key is not None and (not has_ch or not has_chk):
            raise MongrelKVSecurityError(
                "HMAC-authenticated manifest must bind non-empty content_hash "
                "and checksum (fail closed)"
            )
        if (
            policy.require_checksum
            and not checked_any_integrity
            and (not has_ch or not has_chk)
        ):
            raise MongrelKVSecurityError(
                "Checksum-required manifest must bind non-empty content_hash "
                "and checksum (fail closed)"
            )

        if has_ch or has_chk:
            if raw_sidecar_bytes is None:
                raise MongrelKVSecurityError(
                    "Manifest declares content_hash/checksum but .raw sidecar "
                    "is missing (fail closed)"
                )
            # Hash raw_sidecar_bytes once and clone the digest state for the
            # combined checksum SHA-256(raw || 0x01 || blob).
            h_raw = hashlib.sha256(raw_sidecar_bytes)
            if has_ch:
                want_raw = _normalize_hex_digest(content_hash, "manifest.content_hash")
                if not hmac.compare_digest(h_raw.hexdigest(), want_raw):
                    raise MongrelKVSecurityError(
                        "MongrelKV raw content SHA-256 mismatch"
                    )
            if has_chk:
                want_chk = _normalize_hex_digest(combined_exp, "manifest.checksum")
                h_comb = h_raw.copy()
                h_comb.update(b"\x01")
                h_comb.update(blob)
                if not hmac.compare_digest(h_comb.hexdigest(), want_chk):
                    raise MongrelKVSecurityError(
                        "Manifest combined_page_checksum mismatch"
                    )
                checked_any_integrity = True

        # Tenant / policy / temporal authorization checks (SECURITY.md §2.4)
        if policy.expected_principal_scope is not None:
            ps = manifest.get("principal_scope")
            if (
                not isinstance(ps, (list, tuple))
                or len(ps) != 2
                or tuple(ps) != tuple(policy.expected_principal_scope)
            ):
                raise MongrelKVSecurityError(
                    f"Manifest principal_scope {ps!r} does not match authorized "
                    f"scope {policy.expected_principal_scope!r}"
                )
        if policy.min_policy_generation is not None:
            pg = manifest["policy_generation"]
            if pg < policy.min_policy_generation:
                raise MongrelKVSecurityError(
                    f"Manifest policy_generation {pg} < required "
                    f"{policy.min_policy_generation}"
                )
        if policy.min_transaction_generation is not None:
            tg = manifest["transaction_generation"]
            if tg < policy.min_transaction_generation:
                raise MongrelKVSecurityError(
                    f"Manifest transaction_generation {tg} < required "
                    f"{policy.min_transaction_generation}"
                )
        if policy.current_unix_ts is not None:
            vf = manifest["valid_from_ts"]
            vt = manifest["valid_to_ts"]
            if policy.current_unix_ts < vf or (vt > 0 and policy.current_unix_ts > vt):
                raise MongrelKVSecurityError(
                    f"Manifest validity window [{vf}, {vt}] excludes timestamp "
                    f"{policy.current_unix_ts}"
                )

        if isinstance(page, MkkvPage):
            rep_k = manifest.get("representation_kind", "")
            if rep_k and rep_k != "mongrel_kv":
                raise MongrelKVSecurityError(
                    f"Manifest representation_kind {rep_k!r} != 'mongrel_kv'"
                )
            layer_set = manifest.get("layer_set")
            if layer_set and list(layer_set) != list(page.layer_ids):
                raise MongrelKVSecurityError(
                    f"Manifest layer_set {layer_set} != MKKV page layers "
                    f"{list(page.layer_ids)}"
                )
            if page.is_mixed_v2:
                exp_quants, exp_dtype = ("mixed_v2",), "mixed_v2"
            elif page.page_quant is KvQuantKind.BF16:
                exp_quants, exp_dtype = ("none", "bf16"), "bf16"
            elif page.page_quant is KvQuantKind.INT8_G32:
                exp_quants, exp_dtype = ("int8_g32",), "int8"
            else:
                exp_quants, exp_dtype = ("int4_g32",), "int4"
            m_quant = manifest.get("quantization", "")
            if m_quant and m_quant not in exp_quants:
                raise MongrelKVSecurityError(
                    f"Manifest quantization {m_quant!r} not in {exp_quants!r}"
                )
            m_dtype = manifest.get("dtype", "")
            if m_dtype and m_dtype != exp_dtype:
                raise MongrelKVSecurityError(
                    f"Manifest dtype {m_dtype!r} != MKKV header {exp_dtype!r}"
                )
            m_shape = manifest.get("shape")
            exp_shape = [len(page.layers), page.n_tokens, page.n_kv_heads]
            if m_shape and list(m_shape) != exp_shape:
                raise MongrelKVSecurityError(
                    f"Manifest shape {m_shape!r} != MKKV header {exp_shape!r}"
                )
        else:
            if manifest.get("captured_token_origin") not in (None, 0):
                raise MongrelKVSecurityError(
                    "Hybrid manifest captured_token_origin must be 0, got "
                    f"{manifest.get('captured_token_origin')!r}"
                )
            exp_family = "qwen4" if isinstance(page, Qwen4StatePage) else "cascade"
            exp_rep = (
                "qwen4_hybrid_state"
                if isinstance(page, Qwen4StatePage)
                else "cascade_hybrid_state"
            )
            m_family = manifest.get("family")
            if m_family is not None and m_family.strip().lower() != exp_family:
                raise MongrelKVSecurityError(
                    f"Manifest family {m_family!r} != hybrid page family {exp_family!r}"
                )
            rep_k = manifest.get("representation_kind", "")
            if rep_k and rep_k != exp_rep:
                raise MongrelKVSecurityError(
                    f"Manifest representation_kind {rep_k!r} != {exp_rep!r}"
                )
            m_npos = manifest.get("n_pos")
            if m_npos is not None and m_npos != page.envelope.n_pos:
                raise MongrelKVSecurityError(
                    f"Manifest n_pos {m_npos!r} != hybrid envelope "
                    f"{page.envelope.n_pos}"
                )
            m_tmax = manifest.get("tmax")
            if m_tmax is not None and m_tmax != page.envelope.tmax:
                raise MongrelKVSecurityError(
                    f"Manifest tmax {m_tmax!r} != hybrid envelope {page.envelope.tmax}"
                )
            m_prefix = manifest.get("prefix_token_sha256")
            if m_prefix is not None:
                exp_p = normalize_fingerprint_32(
                    m_prefix, "manifest prefix_token_sha256"
                )
                if not hmac.compare_digest(page.envelope.prefix_token_sha256, exp_p):
                    raise MongrelKVSecurityError(
                        "Manifest prefix_token_sha256 != hybrid envelope"
                    )

    if policy.require_checksum and not checked_any_integrity:
        raise MongrelKVSecurityError(
            "MongrelKV checksum/CRC32 verification required but none was provided"
        )

    # 4. system_prompt_sha256 enforcement (SECURITY.md §2.1):
    # Mandatory manifest provenance whenever policy OR request explicitly pins
    # system_prompt_sha256; manifest-less pages NEVER pass an explicit pin.
    manifest_sys = manifest.get("system_prompt_sha256") if manifest else None
    manifest_sys_norm = (
        _normalize_hex_digest(manifest_sys, "manifest.system_prompt_sha256")
        if manifest_sys is not None
        else None
    )
    req_sys_norm = (
        _normalize_hex_digest(
            request_system_prompt_sha256, "request.system_prompt_sha256"
        )
        if request_system_prompt_sha256 is not None
        else None
    )
    pol_sys_norm = (
        _normalize_hex_digest(
            policy.expected_system_prompt_sha256,
            "policy.expected_system_prompt_sha256",
        )
        if policy.expected_system_prompt_sha256 is not None
        else None
    )

    if (
        pol_sys_norm is not None
        or policy.require_system_prompt_sha256
        or req_sys_norm is not None
    ):
        if manifest_sys_norm is None:
            raise MongrelKVSecurityError(
                "Missing required system_prompt_sha256 in page manifest (fail closed)"
            )
        if pol_sys_norm is not None and not hmac.compare_digest(
            manifest_sys_norm, pol_sys_norm
        ):
            raise MongrelKVSecurityError("MongrelKV system_prompt_sha256 mismatch")
        if req_sys_norm is not None and not hmac.compare_digest(
            manifest_sys_norm, req_sys_norm
        ):
            raise MongrelKVSecurityError(
                "Request system_prompt_sha256 conflicts with page manifest"
            )
    if effective_system_prompt is not None:
        eff_sha = compute_system_prompt_sha256(effective_system_prompt)
        if pol_sys_norm is not None and not hmac.compare_digest(eff_sha, pol_sys_norm):
            raise MongrelKVSecurityError(
                "Effective system prompt SHA-256 mismatches policy"
            )
        if manifest_sys_norm is not None and not hmac.compare_digest(
            eff_sha, manifest_sys_norm
        ):
            raise MongrelKVSecurityError(
                "Effective system prompt SHA-256 mismatches page manifest"
            )

    # 5. Nested manifest.base_fingerprint enforcement (SECURITY.md §2.2):
    # NEVER falls back to top-level vo_basis_sha256 or hybrid model_fingerprint.
    manifest_base_norm: str | None = None
    manifest_folded: bool | None = None
    if manifest is not None and manifest.get("base_fingerprint") is not None:
        raw_bfp = manifest["base_fingerprint"]
        assert isinstance(raw_bfp, Mapping)
        if raw_bfp.get("vo_basis_sha256") is not None:
            manifest_base_norm = _normalize_hex_digest(
                raw_bfp["vo_basis_sha256"],
                "manifest.base_fingerprint.vo_basis_sha256",
            )
        if raw_bfp.get("is_oscar_rv_folded") is not None:
            manifest_folded = bool(raw_bfp["is_oscar_rv_folded"])

    req_base_norm = (
        _normalize_hex_digest(request_base_fingerprint, "request.base_fingerprint")
        if request_base_fingerprint is not None
        else None
    )
    pol_base_norm = (
        _normalize_hex_digest(
            policy.expected_base_fingerprint, "policy.expected_base_fingerprint"
        )
        if policy.expected_base_fingerprint is not None
        else None
    )

    if policy.expected_is_oscar_rv_folded is not None:
        if not isinstance(policy.expected_is_oscar_rv_folded, bool):
            raise MongrelKVSecurityError(
                "expected_is_oscar_rv_folded must be a boolean"
            )
        if manifest_folded is None:
            raise MongrelKVSecurityError(
                "Missing required base_fingerprint.is_oscar_rv_folded on page "
                "manifest (fail closed)"
            )
        if manifest_folded is not policy.expected_is_oscar_rv_folded:
            raise MongrelKVSecurityError(
                f"MongrelKV OSCAR folded base mismatch: page={manifest_folded}, "
                f"runtime={policy.expected_is_oscar_rv_folded}"
            )

    if (
        pol_base_norm is not None
        or policy.require_base_fingerprint
        or req_base_norm is not None
    ):
        if manifest_base_norm is None:
            raise MongrelKVSecurityError(
                "Missing required base_fingerprint in page manifest (fail closed)"
            )
        if pol_base_norm is not None and not hmac.compare_digest(
            manifest_base_norm, pol_base_norm
        ):
            raise MongrelKVSecurityError("MongrelKV base_fingerprint mismatch")
        if req_base_norm is not None and not hmac.compare_digest(
            manifest_base_norm, req_base_norm
        ):
            raise MongrelKVSecurityError(
                "Request base_fingerprint conflicts with page manifest"
            )

    # 6. Separate serving-contract verification (model/tokenizer/adapter/prefix)
    if isinstance(page, (Qwen4StatePage, CascadeStatePage)):
        if policy.require_complete_hybrid_contract and (
            policy.expected_model_fingerprint is None
            or policy.expected_tokenizer_fingerprint is None
            or policy.expected_adapter_fingerprint is None
            or policy.expected_prefix_token_sha256 is None
        ):
            raise MongrelKVSecurityError(
                "Complete hybrid serving contract requires expected model, "
                "tokenizer, adapter, and prefix_token_sha256"
            )
        if (
            policy.expected_model_fingerprint is not None
            or policy.expected_tokenizer_fingerprint is not None
        ):
            page.envelope.verify_fingerprints(
                expected_model=policy.expected_model_fingerprint,
                expected_tokenizer=policy.expected_tokenizer_fingerprint,
                expected_adapter=policy.expected_adapter_fingerprint,
                expected_prefix_token_sha256=policy.expected_prefix_token_sha256,
            )
        elif policy.expected_adapter_fingerprint is not None:
            exp_a = normalize_fingerprint_32(
                policy.expected_adapter_fingerprint, "expected_adapter"
            )
            if not hmac.compare_digest(page.envelope.adapter_fingerprint, exp_a):
                raise MongrelKVSecurityError(
                    "Hybrid-state page adapter_fingerprint mismatch"
                )
        if policy.expected_prefix_token_sha256 is not None:
            exp_p = normalize_fingerprint_32(
                policy.expected_prefix_token_sha256, "expected_prefix_token_sha256"
            )
            if not hmac.compare_digest(page.envelope.prefix_token_sha256, exp_p):
                raise MongrelKVSecurityError(
                    "Hybrid-state page prefix_token_sha256 mismatch"
                )
    else:
        for field_name, exp_val in (
            ("model_fingerprint", policy.expected_model_fingerprint),
            ("tokenizer_fingerprint", policy.expected_tokenizer_fingerprint),
            ("adapter_fingerprint", policy.expected_adapter_fingerprint),
        ):
            if exp_val is not None:
                got_fp = manifest.get(field_name) if manifest is not None else None
                exp_str = (
                    exp_val.hex()
                    if isinstance(exp_val, (bytes, bytearray))
                    else str(exp_val)
                )
                if (
                    not isinstance(got_fp, str)
                    or not got_fp.strip()
                    or not hmac.compare_digest(got_fp.strip(), exp_str.strip())
                ):
                    raise MongrelKVSecurityError(f"Manifest {field_name} mismatch")
        if policy.expected_prefix_token_sha256 is not None:
            got_pre = (
                manifest.get("prefix_token_sha256") if manifest is not None else None
            )
            want_pre = _normalize_hex_digest(
                policy.expected_prefix_token_sha256, "expected_prefix_token_sha256"
            )
            if not isinstance(got_pre, str) or not hmac.compare_digest(
                _normalize_hex_digest(got_pre, "manifest.prefix_token_sha256"),
                want_pre,
            ):
                raise MongrelKVSecurityError("Manifest prefix_token_sha256 mismatch")


# ---------------------------------------------------------------------------
# Bounded, tenant-isolated in-memory page store
# ---------------------------------------------------------------------------


def _estimate_parsed_page_expanded_bytes(page: ParsedMongrelPage) -> int:
    """Return extra heap bytes retained by decoded NumPy arrays on ``page``.

    ``MkkvPage`` layers reference ``blob`` via zero-copy ``memoryview`` slices
    (0 extra bytes); ``Qwen4StatePage`` and ``CascadeStatePage`` hold expanded
    FP32 recurrent / indexer / PLE arrays that MUST be accounted against memory
    budgets to prevent amplification.
    """
    if isinstance(page, MkkvPage):
        return 0
    if isinstance(page, Qwen4StatePage):
        total = (
            int(page.ple_conv.nbytes)
            + int(page.tok_hist.nbytes)
            + int(page.last_h_nextn.nbytes)
        )
        for layer in page.layers:
            if layer.indexer is not None:
                total += int(layer.indexer.ring.nbytes) + int(
                    layer.indexer.pooled_keys.nbytes
                )
            if layer.gdn is not None:
                if layer.gdn.conv_state is not None:
                    total += int(layer.gdn.conv_state.nbytes)
                if layer.gdn.state is not None:
                    total += int(layer.gdn.state.nbytes)
        return total
    total = int(page.last_hidden.nbytes)
    for ml in page.mamba_layers:
        total += int(ml.conv_state.nbytes) + (
            int(ml.ssm_state.nbytes) if ml.ssm_state is not None else 0
        )
    return total


def _compute_manifest_digest(manifest: Mapping[str, Any] | None) -> str:
    if manifest is None:
        return ""
    raw = json.dumps(
        manifest, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True, slots=True)
class StoredMongrelPage:
    tenant_id: str
    handle: str
    sha256: str
    crc32: int
    blob: bytes
    page: ParsedMongrelPage
    manifest: dict[str, Any] | None = None
    raw_sidecar_bytes: bytes | None = None
    expanded_bytes: int = 0
    manifest_sha256: str = ""
    raw_sha256: str = ""

    @property
    def memory_bytes(self) -> int:
        return (
            len(self.blob)
            + (len(self.raw_sidecar_bytes) if self.raw_sidecar_bytes is not None else 0)
            + self.expanded_bytes
        )


class MongrelKVPageStore:
    """Thread-safe, bounded, tenant-partitioned in-memory MongrelKV page store."""

    def __init__(
        self,
        max_bytes: int = DEFAULT_CACHE_BYTES,
        max_entries: int = DEFAULT_CACHE_ENTRIES,
        *,
        strict_bolt_geometry: bool = False,
        max_blob_bytes: int = MAX_MONGREL_KV_BLOB_BYTES,
        max_decoded_bytes: int = MAX_MONGREL_KV_DECODED_BYTES,
    ) -> None:
        if max_bytes <= 0 or max_entries <= 0:
            raise ValueError("max_bytes and max_entries must be positive")
        self._max_bytes = max_bytes
        self._max_entries = max_entries
        self._strict_bolt_geometry = strict_bolt_geometry
        self._max_blob_bytes = _validate_byte_limit(
            max_blob_bytes, HARD_MAX_MONGREL_KV_BLOB_BYTES, "max_blob_bytes"
        )
        self._max_decoded_bytes = _validate_byte_limit(
            max_decoded_bytes, HARD_MAX_MONGREL_KV_DECODED_BYTES, "max_decoded_bytes"
        )
        self._lock = threading.Lock()
        self._cur_bytes = 0
        self._generation = 0
        self._entries: dict[tuple[str, str], StoredMongrelPage] = {}

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._cur_bytes

    @property
    def entry_count(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def put(
        self,
        tenant_id: str,
        blob: bytes,
        *,
        handle: str | None = None,
        manifest: dict[str, Any] | None = None,
        raw_sidecar_bytes: bytes | None = None,
        policy: PageSecurityPolicy | None = None,
    ) -> StoredMongrelPage:
        validate_safe_identifier(tenant_id, max_len=MAX_TENANT_LEN, label="tenant_id")
        if handle is not None and handle != "":
            validate_safe_identifier(handle, max_len=MAX_HANDLE_LEN, label="handle")
        if not blob or len(blob) > self._max_blob_bytes:
            raise MongrelKVCodecError(
                f"Page blob empty or exceeds {self._max_blob_bytes} B limit"
            )
        raw_sidecar_copy: bytes | None = None
        if raw_sidecar_bytes is not None:
            raw_sidecar_copy = bytes(raw_sidecar_bytes)
            if len(raw_sidecar_copy) > self._max_blob_bytes:
                raise MongrelKVCodecError(
                    f"Raw sidecar exceeds {self._max_blob_bytes} B limit for page store"
                )

        page = decode_any_page(
            blob,
            strict_bolt_geometry=self._strict_bolt_geometry,
            validate_numeric=True,
            max_blob_bytes=self._max_blob_bytes,
            max_decoded_bytes=self._max_decoded_bytes,
        )
        sha = compute_sha256_hex(blob)
        crc = compute_crc32(blob)
        if policy is not None:
            verify_page_security(
                blob,
                page,
                policy,
                manifest=manifest,
                raw_sidecar_bytes=raw_sidecar_copy,
                precomputed_sha256=sha,
                precomputed_crc32=crc,
            )
        resolved_handle = handle if handle else f"mkkv_{sha[:32]}"
        key = (tenant_id, resolved_handle)
        expanded_bytes = _estimate_parsed_page_expanded_bytes(page)
        manifest_sha = _compute_manifest_digest(manifest)
        raw_sha = (
            compute_sha256_hex(raw_sidecar_copy) if raw_sidecar_copy is not None else ""
        )
        entry_bytes = (
            len(blob)
            + (len(raw_sidecar_copy) if raw_sidecar_copy is not None else 0)
            + expanded_bytes
        )

        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                if hmac.compare_digest(existing.sha256, sha):
                    return existing
                raise MongrelKVSecurityError(
                    f"Handle {resolved_handle!r} already exists for tenant "
                    f"{tenant_id!r} with different SHA-256"
                )
            if (
                len(self._entries) >= self._max_entries
                or entry_bytes > self._max_bytes
                or self._cur_bytes + entry_bytes > self._max_bytes
            ):
                raise MongrelKVError("MongrelKV page store capacity exceeded")

            stored = StoredMongrelPage(
                tenant_id=tenant_id,
                handle=resolved_handle,
                sha256=sha,
                crc32=crc,
                blob=bytes(blob),
                page=page,
                manifest=dict(manifest) if manifest is not None else None,
                raw_sidecar_bytes=raw_sidecar_copy,
                expanded_bytes=expanded_bytes,
                manifest_sha256=manifest_sha,
                raw_sha256=raw_sha,
            )
            self._entries[key] = stored
            self._cur_bytes += entry_bytes
            return stored

    def get(self, tenant_id: str, handle: str) -> StoredMongrelPage | None:
        validate_safe_identifier(tenant_id, max_len=MAX_TENANT_LEN, label="tenant_id")
        validate_safe_identifier(handle, max_len=MAX_HANDLE_LEN, label="handle")
        with self._lock:
            return self._entries.get((tenant_id, handle))

    def erase(self, tenant_id: str, handle: str) -> bool:
        validate_safe_identifier(tenant_id, max_len=MAX_TENANT_LEN, label="tenant_id")
        validate_safe_identifier(handle, max_len=MAX_HANDLE_LEN, label="handle")
        with self._lock:
            removed = self._entries.pop((tenant_id, handle), None)
            if removed is None:
                return False
            self._cur_bytes -= removed.memory_bytes
            self._generation += 1
            return True


# ---------------------------------------------------------------------------
# vLLM-specific optional MTP draft-state sidecar (VMTP v1)
# ---------------------------------------------------------------------------

VLLM_MTP_SIDECAR_MAGIC: bytes = b"VMTP"
VLLM_MTP_SIDECAR_VERSION: int = 1
VLLM_MTP_SIDECAR_SUFFIX: str = ".vllm_mtp"
VLLM_MTP_SIDECAR_FLAG_HAS_INDEXER: int = 0x01
_VLLM_MTP_HEADER_FMT: str = "<4sII32s32s32s32s9IQ"
_VLLM_MTP_HEADER_BYTES: int = struct.calcsize(_VLLM_MTP_HEADER_FMT)  # 184
_VLLM_MTP_TRAILER_BYTES: int = 32


@dataclass(frozen=True, slots=True)
class VllmMtpSidecar:
    """Cryptographically bound vLLM MTP draft-state sidecar paired with a
    normative ``has_mtp=0`` MHSP v2 page.

    Stores strictly suffix-independent draft state over ``[0 .. P-2]``:
    - Attention KV for positions ``0..n_valid_tokens-1`` (``n_pos - 1``)
    - Optional QSA compressed indexer complete groups ``0..n_complete_groups-1``
    - Optional QSA raw indexer open-group rows
      ``[n_complete_groups * idx_kpool .. n_valid_tokens - 1]``
    """

    parent_mhsp_sha256: bytes
    prefix_token_sha256: bytes
    model_fingerprint: bytes
    adapter_fingerprint: bytes
    n_pos: int
    n_valid_tokens: int
    n_kv_heads: int
    head_dim: int
    kv_type: HybridKvType
    has_indexer: bool
    idx_hd: int
    idx_kpool: int
    n_complete_groups: int
    n_open_raw: int
    k_bytes: bytes | memoryview
    v_bytes: bytes | memoryview
    compressed_f32: np.ndarray | None = None
    open_raw_f32: np.ndarray | None = None
    tensors_decoded: bool = True
    blob_sha256_hex: str | None = None


def encode_vllm_mtp_sidecar(
    sidecar: VllmMtpSidecar,
    *,
    max_blob_bytes: int = MAX_MONGREL_KV_BLOB_BYTES,
    max_decoded_bytes: int = MAX_MONGREL_KV_DECODED_BYTES,
) -> bytes:
    """Serialize a ``VllmMtpSidecar`` into a self-verifying ``VMTP`` v1 blob."""
    max_blob_bytes = _validate_byte_limit(
        max_blob_bytes, HARD_MAX_MONGREL_KV_BLOB_BYTES, "max_blob_bytes"
    )
    max_decoded_bytes = _validate_byte_limit(
        max_decoded_bytes, HARD_MAX_MONGREL_KV_DECODED_BYTES, "max_decoded_bytes"
    )
    for label, digest in (
        ("parent_mhsp_sha256", sidecar.parent_mhsp_sha256),
        ("prefix_token_sha256", sidecar.prefix_token_sha256),
        ("model_fingerprint", sidecar.model_fingerprint),
        ("adapter_fingerprint", sidecar.adapter_fingerprint),
    ):
        if not isinstance(digest, (bytes, bytearray)) or len(digest) != 32:
            raise MongrelKVCodecError(f"VMTP {label} must be 32 bytes")
    if sidecar.n_pos < 2 or sidecar.n_valid_tokens != sidecar.n_pos - 1:
        raise MongrelKVCodecError(
            f"VMTP requires n_pos>=2 and n_valid_tokens==n_pos-1 "
            f"(got n_pos={sidecar.n_pos}, n_valid_tokens={sidecar.n_valid_tokens})"
        )
    if sidecar.n_kv_heads < 1 or sidecar.head_dim < 1:
        raise MongrelKVCodecError("VMTP n_kv_heads and head_dim must be >= 1")
    kv_t = HybridKvType(sidecar.kv_type)
    kv_bytes = (
        sidecar.n_valid_tokens
        * sidecar.n_kv_heads
        * kv_t.head_bytes(sidecar.head_dim, family="VMTP KV")
    )
    if len(sidecar.k_bytes) != kv_bytes or len(sidecar.v_bytes) != kv_bytes:
        raise MongrelKVCodecError(
            f"VMTP K/V byte length mismatch (expected {kv_bytes}, "
            f"got K={len(sidecar.k_bytes)}, V={len(sidecar.v_bytes)})"
        )
    flags = 0
    comp_bytes = b""
    raw_bytes = b""
    if sidecar.has_indexer:
        flags |= VLLM_MTP_SIDECAR_FLAG_HAS_INDEXER
        if sidecar.idx_hd < 1 or not (1 <= sidecar.idx_kpool <= 64):
            raise MongrelKVCodecError(
                f"VMTP invalid indexer geometry idx_hd={sidecar.idx_hd}, "
                f"idx_kpool={sidecar.idx_kpool}"
            )
        exp_groups = sidecar.n_valid_tokens // sidecar.idx_kpool
        exp_open = sidecar.n_valid_tokens - exp_groups * sidecar.idx_kpool
        if sidecar.n_complete_groups != exp_groups or sidecar.n_open_raw != exp_open:
            raise MongrelKVCodecError(
                f"VMTP indexer counts mismatch (expected groups={exp_groups}, "
                f"open={exp_open}; got {sidecar.n_complete_groups}, "
                f"{sidecar.n_open_raw})"
            )
        if sidecar.compressed_f32 is None or sidecar.open_raw_f32 is None:
            raise MongrelKVCodecError("VMTP has_indexer requires compressed & open_raw")
        comp_arr = np.ascontiguousarray(sidecar.compressed_f32, dtype="<f4")
        raw_arr = np.ascontiguousarray(sidecar.open_raw_f32, dtype="<f4")
        if comp_arr.shape != (exp_groups, sidecar.idx_hd):
            raise MongrelKVCodecError(
                f"VMTP compressed_f32 shape mismatch: {comp_arr.shape}"
            )
        if raw_arr.shape != (exp_open, sidecar.idx_hd):
            raise MongrelKVCodecError(
                f"VMTP open_raw_f32 shape mismatch: {raw_arr.shape}"
            )
        if (comp_arr.size and not np.all(np.isfinite(comp_arr))) or (
            raw_arr.size and not np.all(np.isfinite(raw_arr))
        ):
            raise MongrelKVCodecError("VMTP indexer payload contains non-finite values")
        comp_bytes = comp_arr.tobytes()
        raw_bytes = raw_arr.tobytes()
    else:
        if (
            sidecar.idx_hd != 0
            or sidecar.idx_kpool != 0
            or sidecar.n_complete_groups != 0
            or sidecar.n_open_raw != 0
        ):
            raise MongrelKVCodecError(
                "VMTP without indexer must set idx_hd/idx_kpool/counts to 0"
            )

    payload_bytes = (
        len(sidecar.k_bytes) + len(sidecar.v_bytes) + len(comp_bytes) + len(raw_bytes)
    )
    total_bytes = _VLLM_MTP_HEADER_BYTES + payload_bytes + _VLLM_MTP_TRAILER_BYTES
    if total_bytes > max_blob_bytes:
        raise MongrelKVCodecError(
            f"VMTP sidecar wire size {total_bytes} exceeds limit {max_blob_bytes}"
        )
    materialized = (
        2 * sidecar.n_valid_tokens * sidecar.n_kv_heads * sidecar.head_dim * 4
        + len(comp_bytes)
        + len(raw_bytes)
    )
    if materialized > max_decoded_bytes:
        raise MongrelKVCodecError(
            f"VMTP sidecar decoded size {materialized} exceeds limit "
            f"{max_decoded_bytes}"
        )

    header = struct.pack(
        _VLLM_MTP_HEADER_FMT,
        VLLM_MTP_SIDECAR_MAGIC,
        VLLM_MTP_SIDECAR_VERSION,
        flags,
        bytes(sidecar.parent_mhsp_sha256),
        bytes(sidecar.prefix_token_sha256),
        bytes(sidecar.model_fingerprint),
        bytes(sidecar.adapter_fingerprint),
        sidecar.n_pos,
        sidecar.n_valid_tokens,
        sidecar.n_kv_heads,
        sidecar.head_dim,
        kv_t.value,
        sidecar.idx_hd,
        sidecar.idx_kpool,
        sidecar.n_complete_groups,
        sidecar.n_open_raw,
        payload_bytes,
    )
    body = b"".join((header, sidecar.k_bytes, sidecar.v_bytes, comp_bytes, raw_bytes))
    digest = hashlib.sha256(body).digest()
    return body + digest


def decode_vllm_mtp_sidecar(
    blob: bytes | bytearray | memoryview,
    *,
    validate_numeric: bool = True,
    decode_tensors: bool = True,
    max_blob_bytes: int = MAX_MONGREL_KV_BLOB_BYTES,
    max_decoded_bytes: int = MAX_MONGREL_KV_DECODED_BYTES,
) -> VllmMtpSidecar:
    """Decode and strictly validate a ``VMTP`` v1 sidecar blob (fail closed).

    Computes both the trailer integrity digest ``SHA256(body)`` and the full
    blob digest ``SHA256(body || trailer)`` (exposed on
    ``sidecar.blob_sha256_hex``) in a single pass over the wire bytes.
    When ``decode_tensors=False`` (scheduler admission fast path), validates
    integrity, header, exact framing, and expanded byte bounds without copying
    KV or indexer payloads.
    """
    max_blob_bytes = _validate_byte_limit(
        max_blob_bytes, HARD_MAX_MONGREL_KV_BLOB_BYTES, "max_blob_bytes"
    )
    max_decoded_bytes = _validate_byte_limit(
        max_decoded_bytes, HARD_MAX_MONGREL_KV_DECODED_BYTES, "max_decoded_bytes"
    )
    mv = memoryview(blob).cast("B")
    if len(mv) < _VLLM_MTP_HEADER_BYTES + _VLLM_MTP_TRAILER_BYTES:
        raise MongrelKVCodecError("VMTP sidecar truncated before header/trailer")
    if len(mv) > max_blob_bytes:
        raise MongrelKVCodecError(
            f"VMTP sidecar size {len(mv)} exceeds limit {max_blob_bytes}"
        )
    body_mv = mv[:-_VLLM_MTP_TRAILER_BYTES]
    trailer_mv = mv[-_VLLM_MTP_TRAILER_BYTES:]
    want_digest = bytes(trailer_mv)
    h = hashlib.sha256(body_mv)
    got_digest = h.digest()
    if not hmac.compare_digest(got_digest, want_digest):
        raise MongrelKVSecurityError("VMTP sidecar integrity SHA-256 mismatch")
    h.update(trailer_mv)
    full_blob_sha256_hex = h.hexdigest()

    (
        magic,
        version,
        flags,
        parent_sha,
        prefix_sha,
        model_fp,
        adapter_fp,
        n_pos,
        n_valid_tokens,
        n_kv_heads,
        head_dim,
        kv_type_raw,
        idx_hd,
        idx_kpool,
        n_complete_groups,
        n_open_raw,
        payload_bytes,
    ) = struct.unpack_from(_VLLM_MTP_HEADER_FMT, body_mv, 0)
    if magic != VLLM_MTP_SIDECAR_MAGIC:
        raise MongrelKVCodecError(f"VMTP bad magic: {magic!r}")
    if version != VLLM_MTP_SIDECAR_VERSION:
        raise MongrelKVCodecError(f"VMTP unsupported version: {version}")
    if flags & ~VLLM_MTP_SIDECAR_FLAG_HAS_INDEXER:
        raise MongrelKVCodecError(f"VMTP unknown flags: 0x{flags:x}")
    if n_pos < 2 or n_valid_tokens != n_pos - 1:
        raise MongrelKVCodecError(
            f"VMTP invalid token counts n_pos={n_pos}, n_valid_tokens={n_valid_tokens}"
        )
    if n_kv_heads < 1 or head_dim < 1:
        raise MongrelKVCodecError("VMTP invalid KV geometry")
    try:
        kv_t = HybridKvType(kv_type_raw)
    except ValueError as exc:
        raise MongrelKVCodecError(f"VMTP unsupported kv_type={kv_type_raw}") from exc

    has_indexer = bool(flags & VLLM_MTP_SIDECAR_FLAG_HAS_INDEXER)
    if has_indexer:
        if idx_hd < 1 or not (1 <= idx_kpool <= 64):
            raise MongrelKVCodecError(
                f"VMTP invalid indexer header idx_hd={idx_hd}, idx_kpool={idx_kpool}"
            )
        exp_groups = n_valid_tokens // idx_kpool
        exp_open = n_valid_tokens - exp_groups * idx_kpool
        if n_complete_groups != exp_groups or n_open_raw != exp_open:
            raise MongrelKVCodecError(
                f"VMTP indexer count mismatch: got ({n_complete_groups}, {n_open_raw})"
            )
    elif idx_hd != 0 or idx_kpool != 0 or n_complete_groups != 0 or n_open_raw != 0:
        raise MongrelKVCodecError("VMTP non-zero indexer fields without HAS_INDEXER")

    kv_tensor_bytes = (
        n_valid_tokens * n_kv_heads * kv_t.head_bytes(head_dim, family="VMTP KV")
    )
    comp_bytes = (n_complete_groups * idx_hd * 4) if has_indexer else 0
    open_raw_bytes = (n_open_raw * idx_hd * 4) if has_indexer else 0
    expected_payload = 2 * kv_tensor_bytes + comp_bytes + open_raw_bytes
    if payload_bytes != expected_payload:
        raise MongrelKVCodecError(
            f"VMTP payload_bytes {payload_bytes} != expected {expected_payload}"
        )
    if len(body_mv) != _VLLM_MTP_HEADER_BYTES + expected_payload:
        raise MongrelKVCodecError("VMTP length mismatch / unexpected trailing bytes")

    materialized = (
        2 * n_valid_tokens * n_kv_heads * head_dim * 4 + comp_bytes + open_raw_bytes
    )
    if materialized > max_decoded_bytes:
        raise MongrelKVCodecError(
            f"VMTP decoded size {materialized} exceeds limit {max_decoded_bytes}"
        )

    if not decode_tensors:
        return VllmMtpSidecar(
            parent_mhsp_sha256=parent_sha,
            prefix_token_sha256=prefix_sha,
            model_fingerprint=model_fp,
            adapter_fingerprint=adapter_fp,
            n_pos=n_pos,
            n_valid_tokens=n_valid_tokens,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            kv_type=kv_t,
            has_indexer=has_indexer,
            idx_hd=idx_hd,
            idx_kpool=idx_kpool,
            n_complete_groups=n_complete_groups,
            n_open_raw=n_open_raw,
            k_bytes=b"",
            v_bytes=b"",
            compressed_f32=None,
            open_raw_f32=None,
            tensors_decoded=False,
            blob_sha256_hex=full_blob_sha256_hex,
        )

    off = _VLLM_MTP_HEADER_BYTES
    k_bytes = body_mv[off : off + kv_tensor_bytes]
    off += kv_tensor_bytes
    v_bytes = body_mv[off : off + kv_tensor_bytes]
    off += kv_tensor_bytes
    if validate_numeric:
        _validate_hybrid_kv_bytes_finite(k_bytes, kv_t, "VMTP K")
        _validate_hybrid_kv_bytes_finite(v_bytes, kv_t, "VMTP V")

    compressed_f32: np.ndarray | None = None
    open_raw_f32: np.ndarray | None = None
    if has_indexer:
        compressed_f32 = (
            np.frombuffer(body_mv[off : off + comp_bytes], dtype="<f4")
            .copy()
            .reshape(n_complete_groups, idx_hd)
        )
        off += comp_bytes
        open_raw_f32 = (
            np.frombuffer(body_mv[off : off + open_raw_bytes], dtype="<f4")
            .copy()
            .reshape(n_open_raw, idx_hd)
        )
        off += open_raw_bytes
        if (compressed_f32.size and not np.all(np.isfinite(compressed_f32))) or (
            open_raw_f32.size and not np.all(np.isfinite(open_raw_f32))
        ):
            raise MongrelKVCodecError("VMTP indexer contains non-finite values")

    return VllmMtpSidecar(
        parent_mhsp_sha256=parent_sha,
        prefix_token_sha256=prefix_sha,
        model_fingerprint=model_fp,
        adapter_fingerprint=adapter_fp,
        n_pos=n_pos,
        n_valid_tokens=n_valid_tokens,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        kv_type=kv_t,
        has_indexer=has_indexer,
        idx_hd=idx_hd,
        idx_kpool=idx_kpool,
        n_complete_groups=n_complete_groups,
        n_open_raw=n_open_raw,
        k_bytes=k_bytes,
        v_bytes=v_bytes,
        compressed_f32=compressed_f32,
        open_raw_f32=open_raw_f32,
        tensors_decoded=True,
        blob_sha256_hex=full_blob_sha256_hex,
    )
