# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Helpers for weight shard seeding (manifest format and fingerprint)."""

from collections.abc import Mapping
from dataclasses import is_dataclass
from typing import Any, TypedDict, cast, get_type_hints

import torch
from pydantic import TypeAdapter

from vllm.preload.ipc_backends.base import TensorKind
from vllm.preload.protocol import WeightCacheKey

_WEIGHT_CACHE_KEY_ADAPTER = TypeAdapter(WeightCacheKey)


class WeightsSeedPayload(TypedDict):
    """What a source daemon's `weights` resolve sends to a peer loader."""

    cache_config: dict[str, Any]
    """`asdict(WeightCacheKey)` of the source's shard."""
    model: str
    manifest: dict[str, Any]
    """Storage manifest, as `build_manifest` produces."""
    aliases: dict[str, str]
    attrs: dict[str, bool]
    seed: dict[str, Any]
    """Mover-specific transfer seed; `seed["backend"]` picks the mover."""


def build_manifest(
    tensors: Mapping[str, torch.Tensor], kinds: Mapping[str, TensorKind]
) -> tuple[dict[str, Any], list[torch.UntypedStorage]]:
    """Describe `tensors` as views over their unique storages."""
    storages: list[torch.UntypedStorage] = []
    pinned: list[bool] = []
    index_by_storage: dict[tuple[torch.device, int], int] = {}
    views: dict[str, dict[str, Any]] = {}
    for name, tensor in tensors.items():
        storage = tensor.untyped_storage()
        index = index_by_storage.setdefault(
            (tensor.device, storage.data_ptr()), len(storages)
        )
        if index == len(storages):
            storages.append(storage)
            pinned.append(tensor.device.type == "cpu" and tensor.is_pinned())
        views[name] = {
            "storage": index,
            "offset": tensor.storage_offset(),
            "shape": list(tensor.shape),
            "stride": list(tensor.stride()),
            "dtype": str(tensor.dtype).removeprefix("torch."),
            "is_param": kinds[name] != "buffer",
            "deferrable": kinds[name] == "deferrable_param",
        }
    manifest = {
        "storages": [
            {
                "nbytes": storage.nbytes(),
                "device": storage.device.type,
                **({"pinned": True} if is_pinned else {}),
            }
            for storage, is_pinned in zip(storages, pinned, strict=True)
        ],
        "tensors": views,
    }
    return manifest, storages


def manifest_dtype(dtype_name: str) -> torch.dtype:
    dtype = getattr(torch, dtype_name, None)
    if not isinstance(dtype, torch.dtype):
        raise RuntimeError(
            f"Weight-cache seed manifest uses unsupported dtype {dtype_name!r}"
        )
    return dtype


def manifest_nbytes(manifest: Mapping[str, Any]) -> int:
    return sum(storage["nbytes"] for storage in manifest["storages"])


def _view_extent(view: Mapping[str, Any], itemsize: int) -> int:
    """Bytes from the start of its storage that a strided view reaches."""
    if 0 in view["shape"]:
        return 0
    last = view["offset"] + sum(
        (size - 1) * stride
        for size, stride in zip(view["shape"], view["stride"], strict=True)
    )
    return (last + 1) * itemsize


def rebuild_tensors(
    manifest: Mapping[str, Any], buffers: list[torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Recreate every manifest tensor on the mirror's copies; bounds-checked first."""
    tensors: dict[str, torch.Tensor] = {}
    for name, view in manifest["tensors"].items():
        index = view["storage"]
        if not isinstance(index, int) or not 0 <= index < len(buffers):
            raise RuntimeError(f"Seed manifest entry {name!r} names no storage")
        buffer = buffers[index]
        dtype = manifest_dtype(view["dtype"])
        if _view_extent(view, dtype.itemsize) > buffer.nbytes:
            raise RuntimeError(f"Seed manifest entry {name!r} overruns its storage")
        offset = view["offset"] + buffer.storage_offset() // dtype.itemsize
        tensors[name] = torch.empty(0, dtype=dtype, device=buffer.device).set_(
            buffer.untyped_storage(), offset, view["shape"], view["stride"]
        )
    return tensors


def allocate_storage(storage: Mapping[str, Any], device: torch.device) -> torch.Tensor:
    """A fresh byte buffer for one manifest storage, on the source's device type."""
    if storage["device"] == "cpu":
        return torch.empty(
            storage["nbytes"],
            dtype=torch.uint8,
            device="cpu",
            pin_memory=storage.get("pinned", False),
        )
    return torch.empty(storage["nbytes"], dtype=torch.uint8, device=device)


def _unknown_key_fields(
    cls: type, data: Mapping[str, Any], prefix: str = ""
) -> list[str]:
    hints = get_type_hints(cls)
    unknown: list[str] = []
    for name, value in data.items():
        path = f"{prefix}{name}"
        if name not in hints:
            unknown.append(path)
        elif is_dataclass(hints[name]) and isinstance(value, Mapping):
            unknown.extend(_unknown_key_fields(hints[name], value, f"{path}."))
    return unknown


def seed_mismatches(
    local: WeightCacheKey,
    source: WeightCacheKey,
    model: str,
    source_model: str | None,
) -> list[str]:
    """Fields on which a seed source's shard differs (model-path fallback)."""
    mismatched = local.mismatched_fields(source)
    if (
        "model.checkpoint" in mismatched
        and local.model.checkpoint == model == source_model
    ):
        mismatched.remove("model.checkpoint")
    return mismatched


def validate_weights_payload(
    payload: Any, expected_key: WeightCacheKey, model: str
) -> WeightsSeedPayload:
    """Structural checks plus the shard fingerprint against the expected key."""
    if not isinstance(payload, dict):
        raise ValueError("Seed daemon returned a malformed payload")
    source_model = payload.get("model")
    if source_model is not None and not isinstance(source_model, str):
        raise ValueError("Seed daemon returned a malformed model name")
    manifest = payload.get("manifest")
    if (
        not isinstance(manifest, dict)
        or not isinstance(manifest.get("storages"), list)
        or not isinstance(manifest.get("tensors"), dict)
    ):
        raise ValueError("Seed daemon returned a malformed manifest")
    seed = payload.get("seed")
    if not isinstance(seed, dict) or not isinstance(seed.get("backend"), str):
        raise ValueError("Seed daemon returned a malformed transfer seed")
    for key in ("aliases", "attrs"):
        if payload.get(key) is not None and not isinstance(payload[key], dict):
            raise ValueError(f"Seed daemon returned malformed {key}")
    cache_config = payload.get("cache_config")
    if not isinstance(cache_config, dict):
        raise ValueError("Seed daemon returned a malformed cache key")
    if unknown := _unknown_key_fields(WeightCacheKey, cache_config):
        raise ValueError(f"Unknown WeightCacheKey fields: {sorted(unknown)}")
    source_key = _WEIGHT_CACHE_KEY_ADAPTER.validate_python(cache_config)
    mismatched = seed_mismatches(expected_key, source_key, model, source_model)
    if mismatched:
        hint = (
            f"; no safetensors under {model} to fingerprint here, so the "
            "mirror needs the source's --model path or the checkpoint files"
            if mismatched == ["model.checkpoint"]
            and expected_key.model.checkpoint == model
            else ""
        )
        raise ValueError(
            f"Seed daemon cache differs on fields {mismatched}; refusing "
            f"to mirror a different weight shard{hint}"
        )
    return cast(WeightsSeedPayload, payload)
