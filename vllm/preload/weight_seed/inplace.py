# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""In-place weight reload into an existing model's storages via `WeightMover`."""

import time
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.preload.ipc_backends.base import storage_bytes
from vllm.preload.weight_seed.core import WeightMover
from vllm.preload.weight_seed.utils import (
    _view_extent,
    manifest_dtype,
    manifest_nbytes,
)

logger = init_logger(__name__)


def _storage_key(tensor: torch.Tensor) -> tuple[torch.device, int]:
    storage = tensor.untyped_storage()
    return (storage.device, storage.data_ptr())


def _validate_views(
    views: Mapping[str, Mapping[str, Any]],
    storages: Sequence[Mapping[str, Any]],
    target_tensors: Mapping[str, torch.Tensor],
    device: torch.device,
) -> dict[int, list[str]]:
    tensors_by_storage: dict[int, list[str]] = {}
    for name, view in views.items():
        dst = target_tensors.get(name)
        if dst is None or dst.device.type == "meta":
            raise RuntimeError(f"Model is missing tensor {name!r} from peer manifest")
        storage_idx = view["storage"]
        if not isinstance(storage_idx, int) or not 0 <= storage_idx < len(storages):
            raise RuntimeError(f"Seed manifest entry {name!r} names no storage")
        storage = storages[storage_idx]
        dtype = manifest_dtype(view["dtype"])
        if dst.dtype != dtype:
            raise RuntimeError(
                f"Reload dtype mismatch for {name!r}: target={dst.dtype}, peer={dtype}"
            )
        if list(dst.shape) != view["shape"] or list(dst.stride()) != view["stride"]:
            raise RuntimeError(
                f"Reload layout mismatch for {name!r}: "
                f"target shape={list(dst.shape)} stride={list(dst.stride())}, "
                f"peer shape={view['shape']} stride={view['stride']}"
            )
        if _view_extent(view, dtype.itemsize) > storage["nbytes"]:
            raise RuntimeError(f"Seed manifest entry {name!r} overruns its storage")
        expected_dev = storage["device"]
        if dst.device.type != expected_dev or (
            expected_dev != "cpu"
            and (
                device.type != expected_dev
                or (device.index is not None and dst.device != device)
            )
        ):
            expected_desc = device if expected_dev != "cpu" else "cpu"
            raise RuntimeError(
                f"Reload device mismatch for {name!r}: "
                f"target={dst.device}, expected={expected_desc}"
            )
        tensors_by_storage.setdefault(storage_idx, []).append(name)
    return tensors_by_storage


def _validate_aliases(
    aliases: Mapping[str, str],
    views: Mapping[str, Mapping[str, Any]],
    target_tensors: Mapping[str, torch.Tensor],
) -> dict[str, list[str]]:
    aliases_by_canonical: dict[str, list[str]] = {}
    for alias_name, canonical_name in aliases.items():
        if canonical_name not in views:
            raise RuntimeError(
                f"Peer alias {alias_name!r} references missing canonical "
                f"tensor {canonical_name!r}"
            )
        alias_t = target_tensors.get(alias_name)
        if alias_t is None or alias_t.device.type == "meta":
            raise RuntimeError(
                f"Model is missing tied alias {alias_name!r} -> {canonical_name!r}"
            )
        canon_t = target_tensors[canonical_name]
        if alias_t is not canon_t and (
            alias_t.dtype != canon_t.dtype
            or alias_t.shape != canon_t.shape
            or alias_t.stride() != canon_t.stride()
            or alias_t.storage_offset() != canon_t.storage_offset()
            or (alias_t.numel() > 0 and _storage_key(alias_t) != _storage_key(canon_t))
        ):
            raise RuntimeError(
                f"Model alias {alias_name!r} does not share storage with "
                f"{canonical_name!r}"
            )
        aliases_by_canonical.setdefault(canonical_name, []).append(alias_name)
    return aliases_by_canonical


def _plan_inplace_buffers(
    manifest: Mapping[str, Any],
    target_tensors: Mapping[str, torch.Tensor],
    device: torch.device,
    required_names: Collection[str],
    aliases: Mapping[str, str],
) -> tuple[list[torch.Tensor], int]:
    """Validate peer manifest against `target_tensors` and build 1:1 buffers."""
    storages = manifest["storages"]
    views = manifest["tensors"]
    tensors_by_storage = _validate_views(views, storages, target_tensors, device)
    aliases_by_canonical = _validate_aliases(aliases, views, target_tensors)

    covered = set(views) | set(aliases)
    missing = sorted(set(required_names) - covered)
    if missing:
        preview = ", ".join(missing[:5])
        suffix = "..." if len(missing) > 5 else ""
        raise RuntimeError(
            f"Peer manifest is missing {len(missing)} required tensor(s): "
            f"{preview}{suffix}"
        )

    live_names_by_storage: dict[tuple[torch.device, int], set[str]] = {}
    for name, tensor in target_tensors.items():
        if tensor.device.type != "meta" and tensor.untyped_storage().nbytes():
            live_names_by_storage.setdefault(_storage_key(tensor), set()).add(name)

    buffers: list[torch.Tensor] = []
    used_live_storages: set[tuple[torch.device, int]] = set()
    non_empty_storages = 0

    for storage_idx, storage in enumerate(storages):
        names = tensors_by_storage.get(storage_idx, ())
        nbytes = storage["nbytes"]
        non_empty_names = [n for n in names if target_tensors[n].numel() > 0]
        if not nbytes or not non_empty_names:
            buffers.append(torch.empty(0, dtype=torch.uint8, device="cpu"))
            continue

        first_tensor = target_tensors[non_empty_names[0]]
        first_storage = first_tensor.untyped_storage()
        live_key = _storage_key(first_tensor)
        expected_names = set(names)
        for name in names:
            expected_names.update(aliases_by_canonical.get(name, ()))

        if live_key in used_live_storages:
            raise RuntimeError(
                f"In-place reload conflict: storage {storage_idx} "
                f"({non_empty_names[0]!r}) collides with an already-mapped target "
                "storage"
            )
        if first_storage.nbytes() != nbytes:
            raise RuntimeError(
                f"In-place reload storage size mismatch for {non_empty_names[0]!r}: "
                f"target={first_storage.nbytes()}, peer={nbytes}"
            )
        extra_live = live_names_by_storage.get(live_key, set()) - expected_names
        if extra_live:
            raise RuntimeError(
                f"In-place reload cannot overwrite storage {storage_idx} shared "
                f"with unrelated tensor(s): {sorted(extra_live)[:5]}"
            )
        for name in non_empty_names:
            t = target_tensors[name]
            if (
                _storage_key(t) != live_key
                or t.storage_offset() != views[name]["offset"]
            ):
                raise RuntimeError(
                    f"In-place reload storage layout mismatch for {name!r}"
                )

        used_live_storages.add(live_key)
        buffers.append(storage_bytes(first_storage))
        non_empty_storages += 1

    return buffers, non_empty_storages


def fill_into(
    mover: WeightMover,
    manifest: Mapping[str, Any],
    seed: Mapping[str, Any],
    target_tensors: Mapping[str, torch.Tensor],
    device: torch.device,
    *,
    required_names: Collection[str] = (),
    aliases: Mapping[str, str] | None = None,
) -> int:
    """Copy peer weights in place into `target_tensors`'s existing storages.

    `target_tensors` is the flat map of live target names (including tied
    aliases), while `aliases` is the peer's tied-alias map from the seed
    payload. Preserves every tensor's virtual address (`data_ptr()`) so
    captured CUDA graphs remain valid. Returns the number of non-empty
    storages copied.
    """
    started = time.perf_counter()
    buffers, non_empty_storages = _plan_inplace_buffers(
        manifest, target_tensors, device, required_names, aliases or {}
    )
    if non_empty_storages:
        for sync_dev in {
            b.device for b in buffers if b.nbytes and b.device.type != "cpu"
        }:
            torch.accelerator.synchronize(sync_dev)
        mover.copy_into(manifest["storages"], seed, buffers)
    elapsed = time.perf_counter() - started
    gib = manifest_nbytes(manifest) / (1 << 30)
    logger.info(
        "Reloaded %.2f GiB in place (%d storage(s)) over %s in %.2fs (%.1f GiB/s)",
        gib,
        non_empty_storages,
        mover.name,
        elapsed,
        gib / max(elapsed, 1e-6),
    )
    return non_empty_storages
