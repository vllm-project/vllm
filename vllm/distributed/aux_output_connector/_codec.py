# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-copy Safetensors framing, parsing, and checksums for AuxOutput objects."""

from __future__ import annotations

import json
import os
import zlib
from typing import Any

import numpy as np
from safetensors.numpy import load, save


class AuxObjectCorrupted(ValueError):
    """An object that does not parse or does not match its checksum."""


_NP_TO_SAFETENSORS_DTYPE: dict[np.dtype[Any], str] = {
    np.dtype("<i1"): "I8",
    np.dtype("<u1"): "U8",
    np.dtype("<i2"): "I16",
    np.dtype("<u2"): "U16",
    np.dtype("<i4"): "I32",
    np.dtype("<u4"): "U32",
    np.dtype("<i8"): "I64",
    np.dtype("<u8"): "U64",
    np.dtype("<f2"): "F16",
    np.dtype("<f4"): "F32",
    np.dtype("<f8"): "F64",
    np.dtype("?"): "BOOL",
}
_SAFETENSORS_TO_NP_DTYPE: dict[str, np.dtype[Any]] = {
    v: k for k, v in _NP_TO_SAFETENSORS_DTYPE.items()
}

_xxhash: Any = None
try:
    import xxhash as _xxhash_mod

    _xxhash = _xxhash_mod
except ImportError:
    pass

_google_crc32c: Any = None
try:
    import google_crc32c as _google_crc32c_mod

    _google_crc32c = _google_crc32c_mod
except ImportError:
    pass

_CHECKSUM_META_KEYS: tuple[str, ...] = ("xxh3_64", "crc32c", "crc32", "checksum")


def _resolve_checksum_algo(algo: str | None = None) -> str:
    name = (
        algo
        if algo is not None
        else os.environ.get("VLLM_AUX_OUTPUT_CHECKSUM", "crc32")
    ).lower()
    if name == "auto":
        return "xxh3_64" if _xxhash is not None else "crc32"
    if name in ("none", "crc32"):
        return name
    if name == "xxh3_64":
        if _xxhash is None:
            raise RuntimeError("checksum_algo='xxh3_64' requires the 'xxhash' package")
        return name
    if name == "crc32c":
        if _google_crc32c is None:
            raise RuntimeError(
                "checksum_algo='crc32c' requires the 'google_crc32c' package"
            )
        return name
    raise ValueError(
        f"Unsupported auxiliary-output checksum_algo {name!r}; "
        "expected 'crc32', 'crc32c', 'xxh3_64', 'none', or 'auto'."
    )


def _checksum(
    fields: dict[str, np.ndarray],
    metadata: dict[str, str],
    algo: str = "crc32",
) -> str:
    """Checksum of metadata (excluding checksum keys) and sorted field arrays."""
    rest = sorted((k, v) for k, v in metadata.items() if k not in _CHECKSUM_META_KEYS)
    chunks: list[bytes | memoryview] = [json.dumps(rest).encode()]
    for name in sorted(fields):
        array = np.ascontiguousarray(fields[name])
        chunks.append(f"{name}:{array.dtype.str}:{array.shape}".encode())
        chunks.append(memoryview(array).cast("B").toreadonly())
    if algo == "xxh3_64":
        assert _xxhash is not None
        h = _xxhash.xxh3_64()
        for c in chunks:
            h.update(c)
        return h.hexdigest()
    if algo == "crc32c":
        assert _google_crc32c is not None
        h_c = _google_crc32c.Checksum()
        for c in chunks:
            h_c.update(c.tobytes() if isinstance(c, memoryview) else c)
        return f"{int.from_bytes(h_c.digest(), 'big'):08x}"
    crc = 0
    for c in chunks:
        crc = zlib.crc32(c, crc)
    return f"{crc:08x}"


def _metadata_checksum_algo(metadata: dict[str, str]) -> str | None:
    if metadata.get("checksum") == "none":
        return "none"
    for key in ("xxh3_64", "crc32c", "crc32"):
        if key in metadata:
            return key
    return None


def _prepare_safetensors(
    fields: dict[str, np.ndarray],
    metadata: dict[str, str],
    *,
    checksum_algo: str = "crc32",
) -> tuple[bytes, int, list[np.ndarray]] | bytes:
    """Plan a standard little-endian Safetensors payload with checksum metadata.

    Returns `(header_bytes, total_size, ordered_arrays)` for zero-copy writing
    into any target buffer, or falls back to `safetensors.numpy.save` bytes for
    unsupported dtypes.
    """
    ready: dict[str, np.ndarray] = {}
    for name, a in fields.items():
        le_dtype = a.dtype.newbyteorder("<")
        ready[name] = (
            a
            if a.flags["C_CONTIGUOUS"] and a.dtype == le_dtype
            else np.ascontiguousarray(a, le_dtype)
        )
    algo = _resolve_checksum_algo(checksum_algo)
    full_meta = (
        {**metadata, "checksum": "none"}
        if algo == "none"
        else {**metadata, algo: _checksum(ready, metadata, algo)}
    )
    header: dict[str, Any] = {"__metadata__": full_meta}
    arrays: list[np.ndarray] = []
    offset = 0
    for name, a in ready.items():
        st_dtype = _NP_TO_SAFETENSORS_DTYPE.get(a.dtype)
        if st_dtype is None:
            return save(ready, metadata=full_meta)
        nbytes = a.nbytes
        header[name] = {
            "dtype": st_dtype,
            "shape": list(a.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
        arrays.append(a)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad
    return header_bytes, 8 + len(header_bytes) + offset, arrays


def _write_st_header(dst: np.ndarray, off: int, header_bytes: bytes) -> int:
    """Write 8-byte little-endian Safetensors header length + JSON at `dst[off:]`."""
    end = off + 8 + len(header_bytes)
    dst[off : off + 8] = np.frombuffer(
        len(header_bytes).to_bytes(8, "little"), dtype=np.uint8
    )
    dst[off + 8 : end] = np.frombuffer(header_bytes, dtype=np.uint8)
    return end


def _write_safetensors_into(
    dst: np.ndarray, header_bytes: bytes, arrays: list[np.ndarray]
) -> None:
    """Write a planned Safetensors payload into a contiguous uint8 slice."""
    pos = _write_st_header(dst, 0, header_bytes)
    for a in arrays:
        src = a.view(np.uint8).ravel()
        if src.size:
            np.copyto(dst[pos : pos + src.size], src)
            pos += src.size


def _fast_safetensors_load(
    data: bytes,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Zero-copy Safetensors decoder returning read-only NumPy views into `data`."""
    if len(data) < 8:
        raise ValueError("truncated safetensors header length")
    header_size = int.from_bytes(data[:8], "little")
    data_start = 8 + header_size
    if header_size == 0 or data_start > len(data):
        raise ValueError("invalid safetensors header size")
    header_raw = data[8:data_start]
    if not isinstance(header_raw, (bytes, bytearray)):
        header_raw = bytes(header_raw)
    header = json.loads(header_raw)
    if not isinstance(header, dict):
        raise ValueError("safetensors header must be a JSON object")
    raw_meta = header.get("__metadata__")
    metadata: dict[str, str] = raw_meta if isinstance(raw_meta, dict) else {}
    payload_len = len(data) - data_start
    fields: dict[str, np.ndarray] = {}
    max_end = 0
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise ValueError(f"invalid tensor header for {name!r}")
        np_dtype = _SAFETENSORS_TO_NP_DTYPE.get(info.get("dtype", ""))
        if np_dtype is None:
            raw_bytes = data if isinstance(data, bytes) else bytes(data)
            return load(raw_bytes), metadata
        shape = tuple(int(d) for d in info["shape"])
        start, end = info["data_offsets"]
        if not (isinstance(start, int) and isinstance(end, int)):
            raise ValueError(f"invalid data_offsets for {name!r}")
        count = 1
        for dim in shape:
            if dim < 0:
                raise ValueError(f"negative dimension in shape for {name!r}")
            count *= dim
        expected_nbytes = count * np_dtype.itemsize
        if not (0 <= start <= end <= payload_len) or (end - start) != expected_nbytes:
            raise ValueError(f"out-of-bounds tensor offsets for {name!r}")
        if end > max_end:
            max_end = end
        fields[name] = np.frombuffer(
            data, dtype=np_dtype, count=count, offset=data_start + start
        ).reshape(shape)
    if max_end != payload_len:
        raise ValueError("safetensors payload size does not match tensor offsets")
    return fields, metadata


def _load(key: str, data: bytes) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """The arrays and metadata of an object, checked against its checksum.
    Objects written without metadata or with explicit `checksum='none'` (for
    hardware-checksummed RoCEv2 RDMA fabrics) skip software hashing."""
    try:
        fields, metadata = _fast_safetensors_load(data)
    except Exception as e:
        raise AuxObjectCorrupted(
            f"auxiliary-output object {key!r} does not parse"
        ) from e
    if metadata:
        algo = _metadata_checksum_algo(metadata)
        if algo is None or (
            algo != "none" and metadata.get(algo) != _checksum(fields, metadata, algo)
        ):
            raise AuxObjectCorrupted(
                f"auxiliary-output object {key!r} does not match its checksum"
            )
    return fields, metadata


def _serialize_object_to_slice(
    fields: dict[str, np.ndarray],
    metadata: dict[str, str],
    dst_u8: np.ndarray,
    *,
    checksum_algo: str = "crc32",
) -> int | None:
    """Serialize one object directly into a pre-registered MR slab slice."""
    plan = _prepare_safetensors(fields, metadata, checksum_algo=checksum_algo)
    if isinstance(plan, bytes) or plan[1] > dst_u8.size:
        return None
    header_bytes, total_size, arrays = plan
    _write_safetensors_into(dst_u8[:total_size], header_bytes, arrays)
    return total_size


def _serialize_object_into(
    fields: dict[str, np.ndarray],
    metadata: dict[str, str],
    scratch: np.ndarray | None,
    *,
    checksum_algo: str = "crc32",
) -> tuple[np.ndarray | None, bytes | memoryview]:
    """Serialize one object into a reusable uint8 scratch buffer."""
    plan = _prepare_safetensors(fields, metadata, checksum_algo=checksum_algo)
    if isinstance(plan, bytes):
        return scratch, plan
    header_bytes, total_size, arrays = plan
    if scratch is None or scratch.size < total_size:
        scratch = np.empty(
            max(total_size, scratch.size * 2 if scratch is not None else 0),
            dtype=np.uint8,
        )
    _write_safetensors_into(scratch[:total_size], header_bytes, arrays)
    return scratch, memoryview(scratch[:total_size])


def _serialize_object(
    fields: dict[str, np.ndarray],
    metadata: dict[str, str],
    *,
    checksum_algo: str = "crc32",
) -> bytes:
    """Serialize one object's fields to safetensors bytes with checksum metadata."""
    plan = _prepare_safetensors(fields, metadata, checksum_algo=checksum_algo)
    if isinstance(plan, bytes):
        return plan
    header_bytes, total_size, arrays = plan
    buf = np.empty(total_size, dtype=np.uint8)
    _write_safetensors_into(buf, header_bytes, arrays)
    return buf.tobytes()
