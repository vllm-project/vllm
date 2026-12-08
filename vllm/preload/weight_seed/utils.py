# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Helpers for weight shard seeding (manifest format, fingerprint, launcher logic)."""

import bisect
import socket
from collections.abc import Callable, Mapping, Sequence
from dataclasses import fields
from typing import Any, TypedDict, cast

import torch
from pydantic import TypeAdapter

from vllm.platforms import current_platform
from vllm.preload.ipc_backends.base import StorageRecord, TensorKind
from vllm.preload.ipc_backends.serial_utils import recv_msg, send_msg
from vllm.preload.protocol import (
    WeightCacheKey,
    parse_seed_address,
    verify_socket_owner,
)
from vllm.utils.math_utils import round_up

_CONNECT_TIMEOUT_S = 5.0
SLAB_MAX_BYTES = 64 << 20
SLAB_ALIGN = 4096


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
    index_by_storage: dict[tuple[torch.device, int], int] = {}
    views: dict[str, dict[str, Any]] = {}
    for name, tensor in tensors.items():
        storage = tensor.untyped_storage()
        index = index_by_storage.setdefault(
            (tensor.device, storage.data_ptr()), len(storages)
        )
        if index == len(storages):
            storages.append(storage)
        views[name] = {
            "storage": index,
            "offset": tensor.storage_offset(),
            "shape": list(tensor.shape),
            "stride": list(tensor.stride()),
            "dtype": str(tensor.dtype).removeprefix("torch."),
            "is_param": kinds[name] == "param",
        }
    manifest = {
        "storages": [
            {"nbytes": storage.nbytes(), "device": storage.device.type}
            for storage in storages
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


def _view_of(buffer: torch.Tensor, view: Mapping[str, Any], name: str) -> torch.Tensor:
    """Recreate a manifest tensor view inside `buffer` (which may be a slab slice)."""
    dtype = manifest_dtype(view["dtype"])
    start, rest = divmod(int(buffer.storage_offset()), dtype.itemsize)
    if rest:
        raise RuntimeError(f"{name}: buffer not aligned for {dtype}")
    if view["offset"] < 0 or _view_extent(view, dtype.itemsize) > buffer.nbytes:
        raise RuntimeError(f"Seed manifest entry {name!r} overruns its storage")
    return torch.empty(0, dtype=dtype, device=buffer.device).set_(
        buffer.untyped_storage(), view["offset"] + start, view["shape"], view["stride"]
    )


def rebuild_tensors(
    manifest: Mapping[str, Any], buffers: Sequence[torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Recreate every manifest tensor on the mirror's copies; bounds-checked first."""
    tensors: dict[str, torch.Tensor] = {}
    for name, view in manifest["tensors"].items():
        index = view["storage"]
        if not isinstance(index, int) or not 0 <= index < len(buffers):
            raise RuntimeError(f"Seed manifest entry {name!r} names no storage")
        tensors[name] = _view_of(buffers[index], view, name)
    return tensors


def allocate_storages(
    storages: Sequence[Mapping[str, Any]],
    device: torch.device,
    *,
    slab: bool = False,
    slab_max_bytes: int = SLAB_MAX_BYTES,
    slab_align: int = SLAB_ALIGN,
    preallocated: Mapping[int, torch.Tensor] | None = None,
    host_allocator: Callable[[int], torch.Tensor] | None = None,
) -> list[torch.Tensor]:
    """Allocate byte buffers for manifest storages, optionally packing small
    device storages into one `slab_align`-aligned allocation."""
    existing = preallocated or {}
    small = [
        i
        for i, s in enumerate(storages)
        if slab
        and s["device"] != "cpu"
        and 0 < s["nbytes"] < slab_max_bytes
        and i not in existing
    ]
    sliced: dict[int, torch.Tensor] = {}
    if len(small) > 1:
        starts: dict[int, int] = {}
        end = 0
        for i in small:
            starts[i] = end
            end += round_up(storages[i]["nbytes"], slab_align)
        slab_buf = torch.empty(end, dtype=torch.uint8, device=device)
        sliced = {
            i: slab_buf[starts[i] : starts[i] + storages[i]["nbytes"]] for i in small
        }
    buffers: list[torch.Tensor] = []
    for i, s in enumerate(storages):
        if i in existing:
            buffers.append(existing[i])
        elif i in sliced:
            buffers.append(sliced[i])
        elif s["device"] == "cpu":
            nbytes = s["nbytes"]
            if host_allocator is not None and nbytes:
                buffers.append(host_allocator(nbytes))
            else:
                buffers.append(torch.empty(nbytes, dtype=torch.uint8, device="cpu"))
        else:
            buffers.append(torch.empty(s["nbytes"], dtype=torch.uint8, device=device))
    return buffers


def as_storage_records(
    storages: Sequence[StorageRecord | torch.UntypedStorage],
) -> list[StorageRecord]:
    """Normalize raw storages or `StorageRecord`s into `StorageRecord`s."""
    return [
        s if isinstance(s, StorageRecord) else StorageRecord(owner=s, storage=s)
        for s in storages
    ]


def cumem_segments() -> list[tuple[int, int]]:
    """Sorted `(base_ptr, size)` segments of `CuMemAllocator`, if active."""
    try:
        from vllm.device_allocator.cumem import CuMemAllocator
    except ImportError:
        return []
    instance = CuMemAllocator.instance
    if instance is None:
        return []
    return sorted((d.handle[2], d.handle[1]) for d in instance.pointer_to_data.values())


def segment_of(segments: list[tuple[int, int]], ptr: int, nbytes: int) -> int:
    """Index of the cuMem segment enclosing `[ptr, ptr + nbytes)`, or `-1`."""
    i = bisect.bisect_right(segments, (ptr, float("inf"))) - 1
    if i >= 0:
        base, size = segments[i]
        if base <= ptr and ptr + nbytes <= base + size:
            return i
    return -1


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


SeedAddress = str | tuple[str, int]


def parse_seed_addresses(value: str | None) -> list[SeedAddress]:
    return [
        parse_seed_address(address)
        for address in (value or "").split(",")
        if address.strip()
    ]


def seed_address(
    addresses: list[SeedAddress],
    local_rank: int,
    global_rank: int,
    port_offset: int = 0,
    *,
    node_rank: int = 0,
    is_draft: bool = False,
) -> SeedAddress | None:
    """Resolve one daemon's rank-matched source socket or remote endpoint."""
    if not addresses:
        return None
    address = addresses[0]
    if isinstance(address, str):
        address = addresses[local_rank]
        assert isinstance(address, str)
        if is_draft:
            return f"{address.removesuffix('.sock')}_draft.sock"
        return address
    address = addresses[node_rank]
    assert not isinstance(address, str)
    host, port = address
    return host, port + port_offset + global_rank


def mirror_device_indices(addresses: list[SeedAddress], num_local: int) -> list[int]:
    """A same-host mirror's GPU indices: the free ones past the source's."""
    source_uuids = set()
    for path in addresses:
        # The launcher only calls this for the all-Unix-socket form.
        assert isinstance(path, str)
        verify_socket_owner(path, strict_perms=False)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(_CONNECT_TIMEOUT_S)
            sock.connect(path)
            send_msg(sock, {"cmd": "get_memory"})
            response = recv_msg(sock)
        gpu_uuid = response.get("gpu_uuid") if isinstance(response, dict) else None
        if not isinstance(gpu_uuid, str):
            raise ValueError(
                f"Source daemon at {path} did not report its GPU UUID; "
                "is it an up-to-date weight cache daemon?"
            )
        source_uuids.add(gpu_uuid)
    device_count = torch.accelerator.device_count()
    occupied = {
        index
        for index in range(device_count)
        if current_platform.get_device_uuid(index) in source_uuids
    }
    if len(occupied) != len(source_uuids):
        raise ValueError(
            "A --weight-cache-seed source socket belongs to a GPU that is "
            "not visible here; a same-host mirror must see every GPU"
        )
    free = [index for index in range(device_count) if index not in occupied]
    if len(free) < num_local:
        raise ValueError(
            f"Only {len(free)} GPU(s) are free of the source replica, but "
            f"{num_local} local daemon(s) each need one"
        )
    return free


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
