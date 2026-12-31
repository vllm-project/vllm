# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Helpers for weight shard seeding (manifest format and fingerprint)."""

from collections.abc import Mapping
from dataclasses import fields
from typing import Any, TypedDict, cast

import torch
from pydantic import TypeAdapter

from vllm.preload.ipc_backends.base import TensorKind, storage_bytes
from vllm.preload.protocol import WeightCacheKey
from vllm.preload.utils import EXPORTED_MODEL_ATTRS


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


def _manifest_layout(
    manifest: Mapping[str, Any],
) -> tuple[list[tuple[int, str]], dict[str, tuple[Any, ...]]]:
    return (
        [(s["nbytes"], s["device"]) for s in manifest["storages"]],
        {
            name: (v["storage"], v["offset"], v["shape"], v["stride"], v["dtype"])
            for name, v in manifest["tensors"].items()
        },
    )


def resolve_inplace_buffers(
    tensors: Mapping[str, torch.Tensor],
    kinds: Mapping[str, TensorKind],
    target_aliases: Mapping[str, str],
    manifest: Mapping[str, Any],
    device: torch.device,
    aliases: Mapping[str, str] | None = None,
) -> list[torch.Tensor]:
    """Validate `manifest` matches the live model layout and return its buffers."""
    target_manifest, target_storages = build_manifest(tensors, kinds)
    if _manifest_layout(target_manifest) != _manifest_layout(
        manifest
    ) or target_aliases != (aliases or {}):
        raise RuntimeError("Peer weight manifest does not match live model layout")
    if any(
        s.nbytes() > 0 and s.device.type != "cpu" and s.device != device
        for s in target_storages
    ):
        raise RuntimeError(f"Live model storages are not on expected device {device}")
    return [storage_bytes(s) for s in target_storages]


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


def seed_mismatches(
    local: WeightCacheKey,
    source: WeightCacheKey,
    model: str,
    source_model: str | None,
) -> list[str]:
    """Fields on which a seed source's shard differs (model-path fallback)."""
    mismatched = local.mismatched_fields(source)
    if "checkpoint" in mismatched and local.checkpoint == model == source_model:
        mismatched.remove("checkpoint")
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
    attrs = payload.get("attrs")
    if attrs is not None:
        for attr_name, attr_val in attrs.items():
            if attr_name not in EXPORTED_MODEL_ATTRS or not isinstance(attr_val, bool):
                raise ValueError(
                    f"Seed daemon returned disallowed model attr {attr_name!r}"
                )
    cache_config = payload.get("cache_config")
    if not isinstance(cache_config, dict):
        raise ValueError("Seed daemon returned a malformed cache key")
    declared = {f.name for f in fields(WeightCacheKey)}
    if unknown := set(cache_config) - declared:
        raise ValueError(f"Unknown WeightCacheKey fields: {sorted(unknown)}")
    source_key = TypeAdapter(WeightCacheKey).validate_python(cache_config)
    mismatched = seed_mismatches(expected_key, source_key, model, source_model)
    if mismatched:
        hint = (
            f"; no safetensors under {model} to fingerprint here, so the "
            "mirror needs the source's --model path or the checkpoint files"
            if mismatched == ["checkpoint"] and expected_key.checkpoint == model
            else ""
        )
        raise ValueError(
            f"Seed daemon cache differs on fields {mismatched}; refusing "
            f"to mirror a different weight shard{hint}"
        )
    return cast(WeightsSeedPayload, payload)
