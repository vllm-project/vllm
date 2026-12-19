# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The `fabric_ipc` weight mover: copy VMM storages over NVLink/MNNVL Fabric."""

import binascii
from collections.abc import Mapping
from contextlib import suppress
from typing import TYPE_CHECKING, Any, TypeGuard

import pybase64 as base64
import torch

from vllm.distributed.device_communicators.nvlink_fabric import (
    _get_local_nvlink_fabric_key,
)
from vllm.platforms import current_platform
from vllm.preload.ipc_backends.base import storage_bytes
from vllm.preload.ipc_backends.memfd_storage import MemfdStorageEntry
from vllm.preload.ipc_backends.vmm_ipc import VmmAllocation
from vllm.preload.weight_seed.core import FABRIC_IPC_BACKEND, WeightMover
from vllm.utils.vmm_driver import FABRIC_HANDLE_SIZE, get_vmm_driver

if TYPE_CHECKING:
    from vllm.preload.ipc_backends.base import StorageRecord

_MAX_INLINE_CPU_BYTES = 16 << 20


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_fabric_key(value: Any) -> tuple[str, int] | None:
    """Validate a wire `[cluster_uuid, clique_id]` pair, or return None."""
    if (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and isinstance(value[0], str)
        and value[0]
        and _is_int(value[1])
    ):
        return (value[0], value[1])
    return None


def local_fabric_key(device_index: int | None = None) -> tuple[str, int] | None:
    """Return `(cluster_uuid, clique_id)` if `device_index` supports Fabric VMM."""
    if not current_platform.is_cuda() or torch.accelerator.device_count() == 0:
        return None
    idx = (
        torch.accelerator.current_device_index()
        if device_index is None
        else device_index
    )
    try:
        if not get_vmm_driver().supports_fabric(idx):
            return None
        with torch.accelerator.device_index(idx):
            return _get_local_nvlink_fabric_key()
    except Exception:
        return None


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _b64decode(raw: Any, expected_len: int, label: str) -> bytes:
    if not isinstance(raw, str):
        raise RuntimeError(f"Malformed {label}")
    try:
        data = base64.b64decode(raw.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error, ValueError) as e:
        raise RuntimeError(f"Invalid base64 in {label}") from e
    if len(data) != expected_len:
        raise RuntimeError(f"{label} size mismatch: {len(data)} != {expected_len}")
    return data


def _export_cuda_fabric_slabs(
    storages: list["StorageRecord"],
) -> tuple[list[tuple[bytes, int]], list[list[int] | None]]:
    """Export CUDA storages as deduplicated `(fabric_handle, size)` slabs."""
    slabs: list[tuple[bytes, int]] = []
    slab_indices: dict[bytes, int] = {}
    exported_by_base: dict[int, int] = {}
    entries: list[list[int] | None] = []
    ensured_devices: set[int] = set()
    driver = None

    for record in storages:
        storage = record.storage
        if not storage.is_cuda or not storage.nbytes():
            entries.append(None)
            continue
        owner = record.owner
        if isinstance(owner, VmmAllocation):
            if owner.fabric_handle is None:
                raise ValueError("Storages are not backed by Fabric VMM allocations")
            if not 0 <= record.byte_offset < owner.size:
                raise ValueError("Storage record overruns its VMM allocation")
            slab_idx = slab_indices.setdefault(owner.fabric_handle, len(slabs))
            if slab_idx == len(slabs):
                slabs.append((owner.fabric_handle, owner.size))
            entries.append([slab_idx, record.byte_offset])
            continue

        nbytes = storage.nbytes() - record.byte_offset
        if nbytes <= 0:
            entries.append(None)
            continue

        # Fall back to driver VMM introspection (e.g. CuMemAllocator segments).
        if driver is None:
            driver = get_vmm_driver()
        dev_idx = storage.device.index
        if dev_idx is not None and dev_idx not in ensured_devices:
            driver.ensure_context(dev_idx)
            ensured_devices.add(dev_idx)

        ptr = storage.data_ptr() + record.byte_offset
        try:
            base, size = driver.address_range(ptr)
            if ptr < base or ptr + nbytes > base + size:
                raise ValueError("Storage spans outside a single VMM allocation")
            slab_idx = exported_by_base.get(base)
            if slab_idx is None:
                handle = driver.retain_allocation_handle(base)
                try:
                    fabric_handle = driver.export_fabric(handle)
                finally:
                    driver.release(handle)
                slab_idx = slab_indices.setdefault(fabric_handle, len(slabs))
                if slab_idx == len(slabs):
                    slabs.append((fabric_handle, size))
                exported_by_base[base] = slab_idx
            entries.append([slab_idx, ptr - base])
        except RuntimeError as e:
            raise ValueError("Storages are not backed by Fabric VMM allocations") from e

    return slabs, entries


class FabricIpcMover(WeightMover):
    """Copy VMM storages over NVLink/MNNVL using 64-byte CUDA Fabric handles."""

    name = FABRIC_IPC_BACKEND
    supports_async = False

    def __init__(self, device_index: int | None = None):
        self._device_index = device_index

    def prepare_seed(self, storages: list["StorageRecord"]) -> dict[str, Any]:
        source_key = local_fabric_key(self._device_index)
        if source_key is None:
            raise ValueError("NVLink Fabric is not available on source device")

        cpu_data: dict[str, str] = {}
        total_cpu = 0
        for idx, rec in enumerate(storages):
            if isinstance(rec.owner, MemfdStorageEntry):
                raise ValueError("Memfd CPU storages cannot use Fabric seeding")
            st = rec.storage
            if st.is_cuda or not st.nbytes():
                continue
            nbytes = st.nbytes() - rec.byte_offset
            if nbytes <= 0:
                continue
            total_cpu += nbytes
            if total_cpu > _MAX_INLINE_CPU_BYTES:
                raise ValueError("CPU storages exceed Fabric inline limit")
            raw = (
                storage_bytes(st)[rec.byte_offset : rec.byte_offset + nbytes]
                .cpu()
                .numpy()
                .tobytes()
            )
            cpu_data[str(idx)] = _b64(raw)

        slabs, entries = _export_cuda_fabric_slabs(storages)
        return {
            "backend": self.name,
            "fabric_key": [source_key[0], source_key[1]],
            "slabs": [{"handle": _b64(h), "size": s} for h, s in slabs],
            "entries": entries,
            "cpu_data": cpu_data,
        }

    def copy_into(
        self,
        storages: list[Mapping[str, Any]],
        seed: Mapping[str, Any],
        buffers: list[torch.Tensor],
    ) -> None:
        if len(buffers) != len(storages):
            raise RuntimeError("Buffer count does not match manifest storages")
        source_key = parse_fabric_key(seed.get("fabric_key"))
        if source_key is None:
            raise RuntimeError("Malformed fabric_key")
        cuda_indices = {b.device.index for b in buffers if b.is_cuda and b.nbytes}
        if not cuda_indices:
            target = (
                torch.accelerator.current_device_index()
                if torch.accelerator.device_count() > 0
                else 0
            )
        elif len(cuda_indices) == 1:
            target = next(iter(cuda_indices))
        else:
            raise RuntimeError(f"Expected one target GPU, got {sorted(cuda_indices)}")
        local_key = local_fabric_key(target)
        if local_key is None or local_key != source_key:
            raise RuntimeError(
                f"NVLink Fabric clique mismatch: source={source_key}, local={local_key}"
            )

        raw_slabs = seed.get("slabs")
        entries = seed.get("entries")
        cpu_data = seed.get("cpu_data", {})
        if not (
            isinstance(raw_slabs, list)
            and isinstance(entries, list)
            and len(entries) == len(storages)
            and isinstance(cpu_data, dict)
        ):
            raise RuntimeError("Malformed Fabric seed payload")

        slabs: list[tuple[bytes, int]] = []
        for slab in raw_slabs:
            if (
                not isinstance(slab, Mapping)
                or not _is_int(size := slab.get("size"))
                or size <= 0
            ):
                raise RuntimeError("Malformed Fabric slab descriptor")
            handle = _b64decode(slab.get("handle"), FABRIC_HANDLE_SIZE, "Fabric handle")
            slabs.append((handle, size))

        cuda_ops: list[tuple[int, int, torch.Tensor]] = []
        cpu_ops: list[tuple[bytes, torch.Tensor]] = []
        total_cpu = 0
        for idx, (entry, buf) in enumerate(zip(entries, buffers, strict=True)):
            if not buf.nbytes:
                continue
            if buf.is_cuda:
                if (
                    not isinstance(entry, (list, tuple))
                    or len(entry) != 2
                    or not _is_int(entry[0])
                    or not _is_int(entry[1])
                    or not 0 <= entry[0] < len(slabs)
                    or entry[1] < 0
                    or entry[1] + buf.nbytes > slabs[entry[0]][1]
                ):
                    raise RuntimeError(f"Invalid Fabric entry for storage {idx}")
                cuda_ops.append((entry[0], entry[1], buf))
            else:
                total_cpu += buf.nbytes
                if total_cpu > _MAX_INLINE_CPU_BYTES:
                    raise RuntimeError("CPU payload exceeds Fabric inline limit")
                if (raw_cpu := cpu_data.get(str(idx))) is None:
                    raise RuntimeError(f"Missing CPU payload for storage {idx}")
                cpu_ops.append((_b64decode(raw_cpu, buf.nbytes, "CPU payload"), buf))

        for raw_bytes, buf in cpu_ops:
            buf.copy_(torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8))
        if not cuda_ops:
            return

        imported: dict[int, VmmAllocation] = {}
        slab_tensors: dict[int, torch.Tensor] = {}
        synced = False
        with torch.accelerator.device_index(target):
            try:
                for slab_idx in sorted({op[0] for op in cuda_ops}):
                    handle, slab_size = slabs[slab_idx]
                    alloc = VmmAllocation(slab_size, target, fabric_handle=handle)
                    imported[slab_idx] = alloc
                    slab_tensors[slab_idx] = alloc.tensor()
                for slab_idx, offset, buf in cuda_ops:
                    src = slab_tensors[slab_idx]
                    buf.copy_(src[offset : offset + buf.nbytes], non_blocking=True)
                torch.accelerator.synchronize(target)
                synced = True
            finally:
                if not synced:
                    with suppress(BaseException):
                        torch.accelerator.synchronize(target)
                slab_tensors.clear()
                for alloc in imported.values():
                    with suppress(BaseException):
                        alloc.close()
