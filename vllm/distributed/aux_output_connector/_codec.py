# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Safetensors framing, optional indexer compression and checksums for AuxOutput."""

from __future__ import annotations

import json
import math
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

_xxhash: Any
try:
    import xxhash as _xxhash
except ImportError:
    _xxhash = None

_CHECKSUM_META_KEYS: tuple[str, ...] = ("xxh3_64", "crc32", "checksum")


def _resolve_checksum_algo(algo: str | None = None) -> str:
    name = (
        algo if algo is not None else os.environ.get("VLLM_AUX_OUTPUT_CHECKSUM", "auto")
    ).lower()
    if name == "auto":
        return "xxh3_64" if _xxhash is not None else "crc32"
    if name in ("none", "crc32"):
        return name
    if name == "xxh3_64":
        if _xxhash is None:
            raise RuntimeError("checksum_algo='xxh3_64' requires the 'xxhash' package")
        return name
    raise ValueError(
        f"Unsupported auxiliary-output checksum_algo {name!r}; "
        "expected 'crc32', 'xxh3_64', 'none', or 'auto'."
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
        if array.size:
            chunks.append(memoryview(array).cast("B").toreadonly())
    if algo == "xxh3_64":
        assert _xxhash is not None
        h = _xxhash.xxh3_64()
        for c in chunks:
            h.update(c)
        return h.hexdigest()
    crc = 0
    for c in chunks:
        crc = zlib.crc32(c, crc)
    return f"{crc:08x}"


def _metadata_checksum_algo(metadata: dict[str, str]) -> str | None:
    if metadata.get("checksum") == "none":
        return "none"
    for key in ("xxh3_64", "crc32"):
        if key in metadata:
            return key
    return None


_INDEXER_ENCODING = "indexer_topk_delta_bitpack"


def _pack_indices(values: np.ndarray, width: int) -> np.ndarray:
    """Store complete byte planes first, then pack the remaining high bits."""
    octets = np.ascontiguousarray(values, dtype="<u4").view(np.uint8).reshape(-1, 4)
    whole, tail = divmod(width, 8)
    low = octets.T[:whole].ravel()
    if not tail:
        return low
    masks = (1 << np.arange(tail, dtype=np.uint8))[:, None]
    high = np.packbits(octets[:, whole] & masks, bitorder="little")
    return np.concatenate((low, high))


def _unpack_indices(data: np.ndarray, count: int, width: int) -> np.ndarray:
    whole, tail = divmod(width, 8)
    octets = np.zeros((count, 4), dtype=np.uint8)
    for plane in range(whole):
        octets[:, plane] = data[plane * count : (plane + 1) * count]
    if tail:
        high = np.unpackbits(
            data[count * whole :], count=count * tail, bitorder="little"
        )
        bits = high.reshape(tail, count)
        bits <<= np.arange(tail, dtype=np.uint8)[:, None]
        octets[:, whole] = np.bitwise_or.reduce(bits, axis=0)
    return octets.view("<u4").ravel()


def _encode_indexer_topk(indices: np.ndarray, axis: int) -> tuple[np.ndarray, str]:
    """Choose standalone packing or a previous-layer mask per layer.

    Strictly increasing rows (with trailing -1s) can reuse a set even when
    ranks shift. Other rows can only reuse matching positions without losing
    rank order or multiplicity. The mask always addresses the previous layer.
    """
    layers = indices.swapaxes(0, axis)
    modes: list[str] = []
    widths: list[int] = []
    chunks: list[np.ndarray] = []
    previous_keys = None
    offsets = np.arange(layers.shape[1], dtype=np.uint64)[:, None] << 32
    for i, layer in enumerate(layers):
        unsigned = layer.view("<u4")
        # Unsigned order places -1 after every valid index.
        ordered = np.all((unsigned[:, 1:] > unsigned[:, :-1]) | (layer[:, 1:] == -1))
        biased = unsigned + np.uint32(1)
        keys = None
        if ordered:
            values = np.diff(unsigned, axis=1, prepend=np.uint32(0xFFFFFFFF))
            values[layer == -1] = 0
            mode = "gap"
            # Include the token number so one search covers all rows.
            keys = (offsets | unsigned).ravel()
        else:
            values = biased
            mode = "plain"
        # Retain a one-bit validity map even for an all-padding layer.
        width = max(1, int(values.max()).bit_length())
        if i:
            if (
                keys is not None
                and previous_keys is not None
                and not np.array_equal(keys, previous_keys)
            ):
                pos = previous_keys.searchsorted(keys).clip(max=keys.size - 1)
                reused = (previous_keys[pos] == keys) & (layer.ravel() != -1)
                mask = np.zeros(layer.size, dtype=bool)
                mask[pos[reused]] = True
                residual = biased.ravel()[~reused]
                delta_mode = "set"
            else:
                mask = layer == layers[i - 1]
                residual = biased[~mask]
                delta_mode = "copy"
            delta_width = int(residual.max(initial=0)).bit_length()
            mask_bytes = (layer.size + 7) // 8
            delta_bytes = mask_bytes + (residual.size * delta_width + 7) // 8
            if delta_bytes < (layer.size * width + 7) // 8:
                chunks.append(np.packbits(mask, bitorder="little"))
                mode, values, width = delta_mode, residual, delta_width
        previous_keys = keys
        modes.append(mode)
        widths.append(width)
        chunks.append(_pack_indices(values, width))
    layout = {
        "encoding": _INDEXER_ENCODING,
        "codec_version": 1,
        "dtype": "int32",
        "shape": indices.shape,
        "layer_axis": axis,
        "bit_widths": widths,
        "modes": modes,
    }
    return np.concatenate(chunks), json.dumps(layout, separators=(",", ":"))


def _decode_indexer_topk(data: np.ndarray, description: str) -> np.ndarray:
    layout = json.loads(description)
    shape, axis = layout["shape"], layout["layer_axis"]
    widths, modes = layout["bit_widths"], layout["modes"]
    if (
        layout["encoding"] != _INDEXER_ENCODING
        or type(layout["codec_version"]) is not int
        or layout["codec_version"] != 1
        or layout["dtype"] != "int32"
        or data.ndim != 1
        or data.dtype != np.uint8
        or type(axis) is not int
        or axis not in (0, 1)
        or not isinstance(shape, list)
        or len(shape) != 3
        or any(type(d) is not int or d <= 0 for d in shape)
        or not isinstance(widths, list)
        or not isinstance(modes, list)
        or len(widths) != len(modes)
        or len(modes) != shape[axis]
        # Every layer stores at least one bit per index, including masks.
        or math.prod(shape) > data.size * 8
    ):
        raise ValueError("invalid indexer_topk layout")

    offset = 0

    def take(nbits: int) -> np.ndarray:
        nonlocal offset
        start = offset
        offset += (nbits + 7) // 8
        if offset > data.size:
            raise ValueError("truncated indexer_topk layer")
        return data[start:offset]

    output = np.empty(shape, dtype="<i4")
    layers = output.swapaxes(0, axis)
    for i, (mode, width) in enumerate(zip(modes, widths, strict=True)):
        layer = layers[i]
        if type(width) is not int or not 0 <= width <= 32:
            raise ValueError("invalid indexer_topk bit width")
        mask = None
        count = layer.size
        if i and mode in ("copy", "set"):
            mask = np.unpackbits(take(count), count=count, bitorder="little")
            mask = mask.view(bool).reshape(layer.shape)
            count -= np.count_nonzero(mask)
        elif mode not in ("plain", "gap") or not width:
            raise ValueError("invalid indexer_topk mode")
        values = _unpack_indices(take(count * width), count, width)
        if mode == "gap":
            gaps = values.reshape(layer.shape)
            values = gaps.cumsum(axis=1, dtype=np.uint64)
            values[gaps == 0] = 0
        if (width == 32 or mode == "gap") and values.max(initial=0) > 2**31:
            raise ValueError("out-of-range indexer_topk index")
        decoded = (values - 1).astype("<i4", copy=False)
        if mask is None:
            layer[:] = decoded.reshape(layer.shape)
        else:
            layer[:] = layers[i - 1]
            layer[~mask] = decoded
            if mode == "set":
                layer.view("<u4").sort(axis=1)
    if offset != data.size:
        raise ValueError("trailing indexer_topk data")
    output.flags.writeable = False
    return output


def _prepare_safetensors(
    fields: dict[str, np.ndarray],
    metadata: dict[str, str],
    *,
    checksum_algo: str = "auto",
) -> tuple[bytes, int, list[np.ndarray]] | bytes:
    """Plan a standard little-endian Safetensors payload with checksum metadata.

    Returns `(header_bytes, total_size, ordered_arrays)` for zero-copy writing
    into any target buffer, or falls back to `safetensors.numpy.save` bytes for
    unsupported dtypes.

    Set `indexer_topk_compression="delta_bitpack"` in the object metadata for
    int32 `[layers, tokens, topk]` indices. Token-major writers also set
    `indexer_topk_layer_axis="1"`. Keep raw data when framing costs more.
    """
    ready: dict[str, np.ndarray] = {}
    for name, a in fields.items():
        le_dtype = a.dtype.newbyteorder("<")
        ready[name] = (
            a
            if a.flags["C_CONTIGUOUS"] and a.dtype == le_dtype
            else np.ascontiguousarray(a, le_dtype)
        )
    if (
        "indexer_topk" in ready
        and metadata.get("indexer_topk_compression") == "delta_bitpack"
    ):
        metadata = metadata.copy()
        del metadata["indexer_topk_compression"]
        axis = int(metadata.pop("indexer_topk_layer_axis", "0"))
        indices = ready["indexer_topk"]
        if axis not in (0, 1):
            raise ValueError("indexer_topk_layer_axis must be 0 or 1")
        if (
            indices.ndim == 3
            and indices.dtype == np.dtype("<i4")
            and indices.size
            and indices.min() >= -1
        ):
            packed, layout = _encode_indexer_topk(indices, axis)
            extra = {"indexer_topk_codec": layout}
            # Include the escaped metadata and worst-case header alignment.
            if packed.nbytes + len(json.dumps(extra)) + 8 < indices.nbytes:
                ready["indexer_topk"] = packed
                metadata.update(extra)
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


def _write_safetensors_into(
    dst: np.ndarray, header_bytes: bytes, arrays: list[np.ndarray]
) -> None:
    """Write a planned Safetensors payload into a contiguous uint8 slice."""
    pos = 8 + len(header_bytes)
    dst[:8] = np.frombuffer(len(header_bytes).to_bytes(8, "little"), dtype=np.uint8)
    dst[8:pos] = np.frombuffer(header_bytes, dtype=np.uint8)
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
    header = json.loads(
        header_raw if isinstance(header_raw, (bytes, bytearray)) else bytes(header_raw)
    )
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
            return load(data if isinstance(data, bytes) else bytes(data)), metadata
        shape = tuple(int(d) for d in info["shape"])
        if any(dim < 0 for dim in shape):
            raise ValueError(f"negative dimension in shape for {name!r}")
        start, end = info["data_offsets"]
        if not (isinstance(start, int) and isinstance(end, int)):
            raise ValueError(f"invalid data_offsets for {name!r}")
        count = math.prod(shape)
        if (
            not (0 <= start <= end <= payload_len)
            or (end - start) != count * np_dtype.itemsize
        ):
            raise ValueError(f"out-of-bounds tensor offsets for {name!r}")
        max_end = max(max_end, end)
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
    if "indexer_topk_codec" in metadata:
        try:
            fields["indexer_topk"] = _decode_indexer_topk(
                fields["indexer_topk"], metadata["indexer_topk_codec"]
            )
        except (KeyError, TypeError, ValueError, OverflowError) as e:
            raise AuxObjectCorrupted(
                f"auxiliary-output object {key!r} has invalid indexer_topk data"
            ) from e
    return fields, metadata


def _serialize_object_to_slice(
    fields: dict[str, np.ndarray],
    metadata: dict[str, str],
    dst_u8: np.ndarray,
    *,
    checksum_algo: str = "auto",
) -> int | None:
    """Serialize one object directly into a pre-registered MR slab slice."""
    plan = _prepare_safetensors(fields, metadata, checksum_algo=checksum_algo)
    if isinstance(plan, bytes) or plan[1] > dst_u8.size:
        return None
    header_bytes, total_size, arrays = plan
    _write_safetensors_into(dst_u8[:total_size], header_bytes, arrays)
    return total_size


def _serialize_object(
    fields: dict[str, np.ndarray],
    metadata: dict[str, str],
    *,
    checksum_algo: str = "auto",
) -> bytes:
    """Serialize one object's fields to safetensors bytes with checksum metadata."""
    plan = _prepare_safetensors(fields, metadata, checksum_algo=checksum_algo)
    if isinstance(plan, bytes):
        return plan
    header_bytes, total_size, arrays = plan
    buf = np.empty(total_size, dtype=np.uint8)
    _write_safetensors_into(buf, header_bytes, arrays)
    return buf.tobytes()
